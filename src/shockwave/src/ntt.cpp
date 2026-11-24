#include "ntt.hpp"
#include "field.hpp"
#include "timer.hpp"

#include <mutex>
#include <random>
#include <unordered_map>

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
#include <fmt/ranges.h>
#include <spdlog/spdlog.h>

struct NTTPrecomputed {
    std::vector<Scalar> omega_br;
};

namespace {

auto get_precomputed(size_t n) -> const NTTPrecomputed & {
    EXPECT(is_power_of_two(n));
    static std::mutex cache_mutex;
    static std::vector<std::optional<NTTPrecomputed>> cache(4096);

    std::lock_guard<std::mutex> lock(cache_mutex);
    const size_t log_n = clog2(n);
    if (const auto &p = cache[log_n]; p) {
        return *p;
    }

    NTTPrecomputed p;
    const auto omega = Scalar::twiddle(n);
    p.omega_br.resize(n / 2);
    cilk_for (size_t i = 0; i < n / 2; i++) {
        p.omega_br[i] = omega.pow(bit_reverse(i, log_n - 1));
    }
    return (cache[log_n] = std::move(p)).value();
}

auto ntt_naive(std::span<Scalar> input) -> std::vector<Scalar> {
    EXPECT(is_power_of_two(input.size()));
    std::vector<Scalar> output(input.size());

    const auto omega = Scalar::twiddle(input.size());
    const size_t log_n = clog2(input.size());

    for (size_t i = 0; i < input.size(); ++i) {
        Scalar sum{0};
        for (size_t j = 0; j < input.size(); ++j) {
            sum += input[j] * omega.pow(j * i);
        }
        output[bit_reverse(i, log_n)] = sum;
    }

    return output;
}

} // namespace

auto ntt(std::span<const Scalar> input, size_t n) -> std::vector<Scalar> {
    EXPECT(is_power_of_two(n));
    std::vector<Scalar> output(n);
    ntt(input, n, output);
    sync_current_stream();
    return output;
}

void ntt(std::span<const Scalar> input, size_t n, std::span<Scalar> output) {
    EXPECT(is_power_of_two(n) && output.size() == n);
    std::copy(input.begin(), input.end(), output.begin());
    std::fill(output.begin() + static_cast<ssize_t>(input.size()), output.end(),
              Scalar::Consts::ZERO);
    const auto &omega_br = get_precomputed(n).omega_br;
    // size_t t = n / 2;
    // for (size_t m = 1; m < n; m *= 2, t /= 2) {
    //     cilk_for (size_t i = 0; i < m; i++) {
    //         const size_t j_start = 2 * i * t;
    //         const size_t j_end = j_start + t;
    //         cilk_for (size_t j = j_start; j < j_end; j++) {
    //             const auto tmp = output[j + t] * omega_br[i];
    //             output[j + t] = output[j] - tmp;
    //             output[j] = output[j] + tmp;
    //         }
    //     }
    // }
    size_t log_n = clog2(n);
    for (size_t log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
        const size_t t = 1 << log_t;
#ifdef NTT_DEFERRED_SYNC_ENABLED
        tapir_deferred_sync
#endif
            cilk_gpu_for (size_t ij = 0; ij < (n / 2); ij++) {
            const size_t i = ij >> log_t;
            const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
            const auto tmp = output[j + t] * omega_br[i];
            output[j + t] = output[j] - tmp;
            output[j] = output[j] + tmp;
        }
    }
}

// NOLINTBEGIN(*-magic-numbers)
TEST_CASE("Reflexive bit_reverse", "[ntt]") {
    const size_t log_n = 5;
    const size_t n = 1 << log_n;
    for (size_t i = 0; i < n; i++) {
        // Checks for reflexivity
        const size_t br = bit_reverse(bit_reverse(i, log_n), log_n);
        CHECK(br == i);
    }
}

TEST_CASE("NTT", "[ntt]") {
    constexpr size_t N = 16;

    std::vector<Scalar> input(N);
    std::mt19937_64 rng(42);

    for (size_t i = 0; i < N; ++i) {
        input[i] = Scalar::random(rng);
    }

    const auto output = ntt(input, N);
    const auto output_naive = ntt_naive(input);

    CHECK(output == output_naive);
}
// NOLINTEND(*-magic-numbers)
