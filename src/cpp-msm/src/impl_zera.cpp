#include <array>
#include <atomic>
#include <fstream>
#include <span>
#include <vector>

#include <fmt/core.h>
#include <nlohmann/json.hpp>

#include "elliptic_curve.h"
#include "field.h"
#include "impls.h"
#include "scan.h"
#include "split.h"

#ifdef KITSUNE_ENABLED
#if __has_include(<zera.h>)
#include <zera.h>
#define cilk_gpu_for [[zera::target("gpu"), zera::grain_size(1)]] parallel_for
#else
#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for
#endif
#define scanner kitcuda::scanner
#else
#define cilk_gpu_for cilk_for
#define scanner cilk::scanner
#endif

using json = nlohmann::json;

namespace {

constexpr size_t WINDOW_SIZE = 16;
constexpr size_t N_WINDOWS = (253 + WINDOW_SIZE - 1) / WINDOW_SIZE;

void id_projective(void *v) {
    // NOLINTNEXTLINE(*-reinterpret-cast)
    *reinterpret_cast<EdwardsProjective *>(v) = EdwardsProjective::zero();
}

void reduce_projective(void *left, void *right) {
    // NOLINTNEXTLINE(*-reinterpret-cast)
    *reinterpret_cast<EdwardsProjective *>(left) += *reinterpret_cast<EdwardsProjective *>(right);
}

} // namespace

void impl_zera(const std::filesystem::path &point_path, const std::filesystem::path &scalar_path,
               const std::filesystem::path &result_path) {
    using namespace std::chrono;

    auto start = high_resolution_clock::now();

    const auto point_path_bin = point_path.parent_path() / (point_path.stem().string() + ".bin");
    std::ifstream point_file{point_path_bin, std::ios::binary};
    std::vector<EdwardsProjective> points(std::filesystem::file_size(point_path_bin) /
                                          sizeof(EdwardsProjective));
    point_file.read(reinterpret_cast<char *>(points.data()), // NOLINT
                    static_cast<std::streamsize>(points.size() * sizeof(EdwardsProjective)));
    point_file.close();

    const auto scalar_path_bin = scalar_path.parent_path() / (scalar_path.stem().string() + ".bin");
    std::ifstream scalar_file{scalar_path_bin, std::ios::binary};
    std::vector<Scalar> scalars(std::filesystem::file_size(scalar_path_bin) / sizeof(Scalar));
    scalar_file.read(reinterpret_cast<char *>(scalars.data()), // NOLINT
                     static_cast<std::streamsize>(scalars.size() * sizeof(Scalar)));
    scalar_file.close();

    auto end = high_resolution_clock::now();
    fmt::println("Reading data took {} ms", duration_cast<milliseconds>(end - start).count());

    // Step 0: window split.
    start = high_resolution_clock::now();

    std::vector<uint32_t> split_scalars[N_WINDOWS];
    std::vector<std::span<uint32_t>> split_scalars_span(N_WINDOWS);

    cilk_for (size_t i = 0; i < N_WINDOWS; i++) {
        split_scalars[i].resize(scalars.size());
        split_scalars_span[i] = split_scalars[i];
    }
    cilk_gpu_for (size_t i = 0; i < scalars.size(); i++) {
        const auto s = split<256, WINDOW_SIZE>(scalars[i]);
        for (size_t w = 0; w < N_WINDOWS; w++)
            split_scalars_span[w][i] = s[w];
    }
    std::vector<EdwardsProjective> bucket_sums(N_WINDOWS);
    cilk_for (size_t w = 0; w < N_WINDOWS; w++) {
        std::span<uint32_t> bucket_idx = split_scalars_span[w];

        std::vector<int> bucket_size(1 << WINDOW_SIZE);
        cilk_gpu_for (size_t i = 0; i < scalars.size(); i++) {
            // Histogram
            std::atomic_ref(bucket_size[bucket_idx[i]]).fetch_add(1, std::memory_order_relaxed);
        }

        // The histogram loop has synchronized, so this phase only reads its counts.
        auto bucket_offset = std::make_unique_for_overwrite<int[]>(1 << WINDOW_SIZE);
        scanner<decltype(bucket_offset)> scan_bucket_offset(bucket_offset);
        cilk_gpu_for (size_t i = 0; i < (1 << WINDOW_SIZE); i++) {
            auto v = scan_bucket_offset.view(bucket_offset, i);
            *v += i ? bucket_size[i] : 0;
        }

        const size_t total_size = bucket_offset.get()[(1 << WINDOW_SIZE) - 1];

        // Each start offset has one writer. Reordering starts after this loop completes.
        std::vector<int> bucket_start(1 << WINDOW_SIZE);
        cilk_gpu_for (size_t i = 1; i < (1 << WINDOW_SIZE); i++) {
            bucket_start[i] = bucket_offset[i - 1];
        }

        auto reordered = std::make_unique_for_overwrite<size_t[]>(total_size);
        cilk_gpu_for (size_t i = 0; i < scalars.size(); i++) {
            if (const uint32_t key = bucket_idx[i]; key) {
                int idx = std::atomic_ref(bucket_start[key]).fetch_add(1, std::memory_order_relaxed);
                reordered[idx] = i;
            }
        }

        auto reordered_scan = std::make_unique_for_overwrite<EdwardsProjective[]>(total_size);
        scanner<decltype(reordered_scan), id_projective, reduce_projective> scan_bucket(
            reordered_scan);
        cilk_gpu_for (size_t i = 0; i < total_size; i++) {
            auto v = scan_bucket.view(reordered_scan, i);
            *v += points[reordered[total_size - 1 - i]];
        }

        EdwardsProjective cilk_reducer(id_projective, reduce_projective)
            sum{EdwardsProjective::zero()};
        cilk_gpu_for (size_t i = 0; i < (1 << WINDOW_SIZE) - 1; i++) {
            if (bucket_offset[i] < total_size) {
                sum += reordered_scan[total_size - 1 - bucket_offset[i]];
            }
        }

        fmt::println("Bucket sums[{}] is {}", w, sum.to_affine());
        bucket_sums[w] = sum;
    }

    auto sum = EdwardsProjective::zero();
    for (size_t i = N_WINDOWS; i-- > 0;) {
        for (size_t j = 0; j < WINDOW_SIZE; j++)
            sum += sum;
        sum += bucket_sums[i];
    }

    end = high_resolution_clock::now();
    fmt::println("Total time is {} ms", duration_cast<milliseconds>(end - start).count());
    fmt::println("sum = {}", sum.to_affine());

    check_result(result_path, fmt::format("{}", sum.to_affine()));
}
