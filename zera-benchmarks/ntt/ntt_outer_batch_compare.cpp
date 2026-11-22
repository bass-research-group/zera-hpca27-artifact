// Compare outer batch loop: for vs cilk_for
// Inner NTT uses Per-stage approach (cilk_gpu_for for butterflies)

#include "icicle/curves/params/bn254.h"
#include "icicle/backend/ntt_config.h"
#include "icicle/ntt.h"
#include <iostream>
#include <memory>
#include <bit>
#include <span>
#include <mutex>
#include <ctimer.h>
#include <cuda_runtime.h>
#include "cilk.h"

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
    if (const auto &p = cache[log_n]; p) return *p;
    NTTPrecomputed p;
    const auto omega = twiddle(n);
    p.omega_br.resize(n / 2);
    for (size_t i = 0; i < n / 2; i++) {
        p.omega_br[i] = omega.pow(bit_reverse(i, log_n - 1));
    }
    return (cache[log_n] = std::move(p)).value();
}

// Per-stage NTT for a single batch - uses cilk_gpu_for for butterflies
inline void ntt_perstage_single(scalar_t *input, size_t n, std::span<scalar_t> output) {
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

// Sequential outer batch loop: for (batch)
void ntt_for_outer(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    for (int b = 0; b < batch_size; b++) {
        ntt_perstage_single(input + n * b, n, std::span{output + n * b, n});
    }
}

// Parallel outer batch loop: cilk_for (batch)
void ntt_cilkfor_outer(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    cilk_for (int b = 0; b < batch_size; b++) {
        ntt_perstage_single(input + n * b, n, std::span{output + n * b, n});
    }
}

int main(int argc, char* argv[]) {
    int log_n = argc >= 2 ? std::atoi(argv[1]) : 16;
    int batch_size = argc >= 3 ? std::atoi(argv[2]) : 1;
    int trials = argc >= 4 ? std::atoi(argv[3]) : 20;
    
    size_t n = 1ULL << log_n;
    
    scalar_t basic_root = scalar_t::omega(log_n);
    auto cfg = default_ntt_init_domain_config();
    ntt_init_domain(basic_root, cfg);
    
    auto input = std::make_unique<scalar_t[]>(n * batch_size);
    auto output = std::make_unique<scalar_t[]>(n * batch_size);
    scalar_t::rand_host_many(input.get(), n * batch_size);
    
    // Verify correctness
    auto out_for = std::make_unique<scalar_t[]>(n * batch_size);
    auto out_cilk = std::make_unique<scalar_t[]>(n * batch_size);
    
    ntt_for_outer(input.get(), n, batch_size, out_for.get());
    cudaDeviceSynchronize();
    ntt_cilkfor_outer(input.get(), n, batch_size, out_cilk.get());
    cudaDeviceSynchronize();
    
    bool match = true;
    for (size_t i = 0; i < n * batch_size && match; i++) {
        if (out_for[i] != out_cilk[i]) match = false;
    }
    std::cerr << "Correctness: " << (match ? "MATCH" : "MISMATCH") << std::endl;
    
    // Warmup
    for (int i = 0; i < 5; i++) {
        ntt_for_outer(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
        ntt_cilkfor_outer(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
    }
    
    // Benchmark for outer
    ctimer_t t1;
    ctimer_start(&t1);
    for (int i = 0; i < trials; i++) {
        ntt_for_outer(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t1);
    ctimer_measure(&t1);
    double for_ms = (timespec_nsec(t1.elapsed) / 1000000.0) / trials;
    
    // Benchmark cilk_for outer
    ctimer_t t2;
    ctimer_start(&t2);
    for (int i = 0; i < trials; i++) {
        ntt_cilkfor_outer(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t2);
    ctimer_measure(&t2);
    double cilk_ms = (timespec_nsec(t2.elapsed) / 1000000.0) / trials;
    
    std::cout << "for," << log_n << "," << batch_size << "," << for_ms << std::endl;
    std::cout << "cilk_for," << log_n << "," << batch_size << "," << cilk_ms << std::endl;
    
    ntt_release_domain<scalar_t>();
    return 0;
}
