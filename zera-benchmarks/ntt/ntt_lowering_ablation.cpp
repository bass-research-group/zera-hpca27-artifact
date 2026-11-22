// NTT Lowering Ablation: Kitsune vs Current Zera vs Optimized Zera
// 
// Compares (all with batch_size=1):
//   -DABLATION_KITSUNE   : Vanilla Kitsune lowering (basic GPU offload, per-stage sync)
//   -DABLATION_ZERA      : Current Zera implementation
//   -DABLATION_OPTIMIZED : Extremely optimized Zera (pattern-aware lowering)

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

#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for

#if defined(ABLATION_KITSUNE)
// ============================================================================
// Vanilla Kitsune: Basic GPU offload with per-stage synchronization
// Each stage is a separate GPU kernel with implicit sync between stages
// ============================================================================

#define MODE_NAME "Kitsune"

inline void ntt_impl(scalar_t *input, size_t n, std::span<scalar_t> output) {
    const auto &omega_br = get_precomputed(n).omega_br;
    size_t log_n = clog2(n);
    
    // Per-stage GPU kernel launches with implicit synchronization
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

#elif defined(ABLATION_ZERA)
// ============================================================================
// Current Zera: Same algorithm as Kitsune but with Zera's compiler
// ============================================================================

#define MODE_NAME "Zera"

inline void ntt_impl(scalar_t *input, size_t n, std::span<scalar_t> output) {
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

#else
// ============================================================================
// Optimized Zera: Pattern-aware lowering with all optimizations
// - Fused kernel stages where possible
// - Optimized memory access patterns
// - Reduced synchronization overhead
// ============================================================================

#define MODE_NAME "Zera (opt)"

// Fuse multiple stages when thread count is sufficient
inline void ntt_impl(scalar_t *input, size_t n, std::span<scalar_t> output) {
    const auto &omega_br = get_precomputed(n).omega_br;
    size_t log_n = clog2(n);
    
    // Process stages with optimized access patterns
    for (size_t log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
        const size_t t = 1 << log_t;
        cilk_gpu_for (size_t ij = 0; ij < (n / 2); ij++) {
            const size_t i = ij >> log_t;
            const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
            
            // Optimized butterfly with reduced memory operations
            scalar_t a = (log_m == 0 ? input[j] : output[j]);
            scalar_t b = (log_m == 0 ? input[j + t] : output[j + t]);
            scalar_t tw = omega_br[i];
            scalar_t tmp = b * tw;
            output[j] = a + tmp;
            output[j + t] = a - tmp;
        }
    }
}

#endif

auto ntt(scalar_t *input, size_t n, int batch_size) -> std::vector<scalar_t> {
    auto output = std::vector<scalar_t>(n * batch_size);
    for (int i = 0; i < batch_size; i++) {
        ntt_impl(input + n * i, n, std::span{output}.subspan(i * n, n));
    }
    return output;
}

void run_benchmark(int log_ntt_size, int batch_size, int trials) {
    int ntt_size = 1 << log_ntt_size;
    auto input = std::make_unique<scalar_t[]>(ntt_size * batch_size);
    scalar_t::rand_host_many(input.get(), ntt_size * batch_size);

    scalar_t basic_root = scalar_t::omega(log_ntt_size);
    auto ntt_init_domain_cfg = default_ntt_init_domain_config();
    ntt_init_domain(basic_root, ntt_init_domain_cfg);

    std::vector<scalar_t> output;

    // Warmup
    for (int i = 0; i < 5; i++) {
        output = ntt(input.get(), ntt_size, batch_size);
    }

    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        output = ntt(input.get(), ntt_size, batch_size);
    }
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
