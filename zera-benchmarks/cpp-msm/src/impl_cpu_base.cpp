//
// Created by Chengyuan Ma on 2024/5/21.
//

#include <array>
#include <fstream>
#include <span>
#include <vector>

#include <fmt/core.h>
#include <nlohmann/json.hpp>

#include "elliptic_curve.h"
#include "field.h"
#include "impls.h"
#include "split.h"

using json = nlohmann::json;

namespace {
constexpr size_t WINDOW_SIZE = 16;
constexpr size_t N_WINDOWS = (256 + WINDOW_SIZE - 1) / WINDOW_SIZE;
} // namespace

void impl_cpu_base(const std::filesystem::path &point_path,
                   const std::filesystem::path &scalar_path,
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
    auto total_start = high_resolution_clock::now();
    start = high_resolution_clock::now();
    std::vector<std::uint32_t> split_scalars[N_WINDOWS];
    for (auto &v : split_scalars) {
        v.reserve(scalars.size());
    }
    for (const auto &scalar : scalars) {
        const auto s = split<256, WINDOW_SIZE>(scalar);
        for (size_t i = 0; i < N_WINDOWS; i++) {
            split_scalars[i].push_back(s[i]);
        }
    }
    end = high_resolution_clock::now();
    fmt::println("Splitting scalars took {} ms", duration_cast<milliseconds>(end - start).count());

    // Step 1: intra-bucket reduction.
    start = high_resolution_clock::now();
    std::vector<EdwardsProjective> buckets[N_WINDOWS];
    // Get number of openmp workers

#pragma omp parallel for
    // use int because some compilers don't support size_t in omp
    for (int i = 0; i < static_cast<int>(N_WINDOWS); i++) {
        buckets[i].resize(1u << WINDOW_SIZE, EdwardsProjective::zero());
        for (size_t j = 0; j < points.size(); j++) {
            buckets[i][split_scalars[i][j]] += points[j];
        }
    }
    end = high_resolution_clock::now();
    fmt::println("Intra-bucket reduction took {} ms",
                 duration_cast<milliseconds>(end - start).count());

    // Step 2: inter-bucket reduction.
    start = high_resolution_clock::now();
    EdwardsProjective bucket_sums[N_WINDOWS];
#pragma omp parallel for
    for (int i = 0; i < static_cast<int>(N_WINDOWS); i++) {
        bucket_sums[i] = EdwardsProjective::zero();
        auto accumulator = EdwardsProjective::zero();
        for (size_t j = (1u << WINDOW_SIZE) - 1; j >= 1; j--) {
            accumulator += buckets[i][j];
            bucket_sums[i] += accumulator;
        }
        fmt::println("Bucket sums[{}] is {}", i, bucket_sums[i].to_affine());
    }
    end = high_resolution_clock::now();
    fmt::println("Inter-bucket reduction took {} ms",
                 duration_cast<milliseconds>(end - start).count());

    // Step 3: final addition.
    start = high_resolution_clock::now();
    auto sum = EdwardsProjective::zero();
    for (size_t i = N_WINDOWS; i-- > 0;) {
        for (size_t j = 0; j < WINDOW_SIZE; j++) {
            sum += sum;
        }
        sum += bucket_sums[i];
    }
    end = high_resolution_clock::now();
    fmt::println("Final addition took {} ms", duration_cast<milliseconds>(end - start).count());
    fmt::println("Total time is {} ms", duration_cast<milliseconds>(end - total_start).count());

    fmt::println("sum = {}", sum.to_affine());

    check_result(result_path, fmt::format("{}", sum.to_affine()));
}
