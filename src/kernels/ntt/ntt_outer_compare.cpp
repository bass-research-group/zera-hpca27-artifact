// Compare sequential for vs cilk_for for outer batch loop
// Uses the exact same NTT core as zera_ntt.cpp

#include "icicle/curves/params/bn254.h"
#include "icicle/backend/ntt_config.h"
#include "icicle/ntt.h"
#include <iostream>
#include <memory>
#include <bit>
#include <span>
#include <mutex>
#include <ctimer.h>
#include "cilk.h"
#include <cuda_runtime.h>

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

// Single NTT - same as zera_ntt.cpp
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

// Sequential outer loop: for (batch)
void ntt_sequential(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    for (int b = 0; b < batch_size; b++) {
        const auto row = input + n * b;
        const auto out_span = std::span{output + n * b, n};
        ntt_single(row, n, out_span);
    }
}

// Parallel outer loop: cilk_for (batch)
void ntt_parallel(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    cilk_for (int b = 0; b < batch_size; b++) {
        const auto row = input + n * b;
        const auto out_span = std::span{output + n * b, n};
        ntt_single(row, n, out_span);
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
    
    // Correctness check: verify both produce same results
    auto output_seq = std::make_unique<scalar_t[]>(n * batch_size);
    auto output_par = std::make_unique<scalar_t[]>(n * batch_size);
    
    ntt_sequential(input.get(), n, batch_size, output_seq.get());
    cudaDeviceSynchronize();
    ntt_parallel(input.get(), n, batch_size, output_par.get());
    cudaDeviceSynchronize();
    
    bool match = true;
    for (size_t i = 0; i < n * batch_size && match; i++) {
        if (output_seq[i] != output_par[i]) {
            std::cerr << "MISMATCH at " << i << std::endl;
            match = false;
        }
    }
    std::cerr << "Correctness: " << (match ? "MATCH" : "MISMATCH") << std::endl;
    
    // Warmup with sync
    for (int i = 0; i < 5; i++) {
        ntt_sequential(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
        ntt_parallel(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
    }
    
    // Benchmark sequential with sync
    ctimer_t t1;
    ctimer_start(&t1);
    for (int i = 0; i < trials; i++) {
        ntt_sequential(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t1);
    ctimer_measure(&t1);
    double seq_ms = (timespec_nsec(t1.elapsed) / 1000000.0) / trials;
    
    // Benchmark parallel with sync
    ctimer_t t2;
    ctimer_start(&t2);
    for (int i = 0; i < trials; i++) {
        ntt_parallel(input.get(), n, batch_size, output.get());
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t2);
    ctimer_measure(&t2);
    double par_ms = (timespec_nsec(t2.elapsed) / 1000000.0) / trials;
    
    std::cout << "Sequential," << log_n << "," << batch_size << "," << seq_ms << std::endl;
    std::cout << "Parallel," << log_n << "," << batch_size << "," << par_ms << std::endl;
    
    ntt_release_domain<scalar_t>();
    return 0;
}
