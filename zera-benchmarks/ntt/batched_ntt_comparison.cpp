// Batched NTT Comparison: Zera vs Kitsune
// 
// Both use standard NTT with GPU inner loops (cilk_gpu_for for butterflies)
// Difference is in outer batch loop:
//   -DABLATION_KITSUNE : regular for loop (sequential batches)
//   default (Zera)     : cilk_for loop (multi-stream, concurrent batches)

#include "icicle/curves/params/bn254.h"
#include "icicle/backend/ntt_config.h"
#include "icicle/ntt.h"
#include <iostream>
#include <memory>
#include <bit>
#include <type_traits>
#include <span>
#include <mutex>
#include <ctimer.h>
#include "cilk.h"
#include <cstdlib>

using namespace bn254;

#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for

template <std::unsigned_integral T> constexpr auto clog2(T x) -> T {
    return x == 0 ? 0 : std::bit_width(x - 1);
}

scalar_t twiddle(uint64_t n) {
    scalar_t rou;
    get_root_of_unity<scalar_t>(n, &rou);
    return rou;
}

inline static auto bit_reverse(size_t x, size_t log_n) -> size_t {
    size_t res = 0;
    for (size_t i = 0; i < log_n; i++) {
        res = (res << 1) | (x & 1);
        x >>= 1;
    }
    return res;
}

struct NTTPrecomputed {
    std::vector<scalar_t> omega_br;
};

auto get_precomputed(size_t n) -> const NTTPrecomputed & {
    static std::mutex cache_mutex;
    static std::vector<std::optional<NTTPrecomputed>> cache(4096);

    std::lock_guard<std::mutex> lock(cache_mutex);
    const size_t log_n = clog2(n);
    if (const auto &p = cache[log_n]; p) {
        return *p;
    }

    NTTPrecomputed p;
    const auto omega = twiddle(n);
    p.omega_br.resize(n / 2);
    for (size_t i = 0; i < n / 2; i++) {
        p.omega_br[i] = omega.pow(bit_reverse(i, log_n - 1));
    }
    return (cache[log_n] = std::move(p)).value();
}

// Standard NTT kernel - same for both Zera and Kitsune
// Uses cilk_gpu_for for butterfly parallelism
inline void ntt_single(scalar_t *input, size_t n, std::span<scalar_t> output) {
    const auto &omega_br = get_precomputed(n).omega_br;
    size_t log_n = clog2(n);
    
    for (size_t log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
        const size_t t = 1 << log_t;
        cilk_gpu_for (size_t ij = 0; ij < (n / 2); ij++) {
            const size_t i = ij >> log_t;
            const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
            const auto tmp = (log_m == 0 ? input[j + t] : output[j + t]) * omega_br[i];
            output[j + t] = (log_m == 0 ? input[j] : output[j]) - tmp;
            output[j] = (log_m == 0 ? input[j] : output[j]) + tmp;
        }
    }
}

#if defined(ABLATION_KITSUNE)
// ============================================================================
// Kitsune: regular for loop on outer batch (sequential batch processing)
// ============================================================================

#define MODE_NAME "Kitsune"

auto ntt_batched(scalar_t *input, size_t n, int batch_size) -> std::vector<scalar_t> {
    auto output = std::vector<scalar_t>(n * batch_size);
    // Sequential: regular for loop - batches processed one after another
    for (int b = 0; b < batch_size; b++) {
        ntt_single(input + b * n, n, std::span{output}.subspan(b * n, n));
    }
    return output;
}

#else
// ============================================================================
// Zera: cilk_for on outer batch (multi-stream, concurrent batch processing)
// ============================================================================

#define MODE_NAME "Zera"

auto ntt_batched(scalar_t *input, size_t n, int batch_size) -> std::vector<scalar_t> {
    auto output = std::vector<scalar_t>(n * batch_size);
    // Multi-stream: cilk_for - batches can run concurrently on separate streams
    cilk_for (int b = 0; b < batch_size; b++) {
        ntt_single(input + b * n, n, std::span{output}.subspan(b * n, n));
    }
    return output;
}

#endif

void run_benchmark(int log_ntt_size, int batch_size, int trials) {
    size_t ntt_size = 1ULL << log_ntt_size;
    auto input = std::make_unique<scalar_t[]>(ntt_size * batch_size);
    scalar_t::rand_host_many(input.get(), ntt_size * batch_size);

    scalar_t basic_root = scalar_t::omega(log_ntt_size);
    auto ntt_init_domain_cfg = default_ntt_init_domain_config();
    ntt_init_domain(basic_root, ntt_init_domain_cfg);

    std::vector<scalar_t> output;

    // Warmup
    for (int i = 0; i < 5; i++) {
        output = ntt_batched(input.get(), ntt_size, batch_size);
    }
    icicle_stream_synchronize(nullptr);  // Ensure warmup completes

    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        output = ntt_batched(input.get(), ntt_size, batch_size);
    }
    icicle_stream_synchronize(nullptr);  // Wait for all GPU work to complete
    ctimer_stop(&t);
    ctimer_measure(&t);

    long ns = timespec_nsec(t.elapsed);
    double ms = ns / 1000000.0 / trials;

    // CSV output: mode,log_size,batch_size,time_ms
    std::cout << MODE_NAME << "," << log_ntt_size << "," << batch_size << "," << ms << std::endl;
    
    ntt_release_domain<scalar_t>();
}


int main(int argc, char *argv[]) {
    int trials = 20;
    int log_ntt_size = 16;
    int batch_size = 1;
    
    if (argc >= 2) log_ntt_size = std::atoi(argv[1]);
    if (argc >= 3) batch_size = std::atoi(argv[2]);
    if (argc >= 4) trials = std::atoi(argv[3]);
    
    run_benchmark(log_ntt_size, batch_size, trials);
    return 0;
}
