// NTT Outer Loop Comparison
// Compares:
//   - Sequential outer loop: for (batch) + cilk_gpu_for (butterflies)
//   - Parallel outer loop: cilk_for (batch) + cilk_gpu_for (butterflies)

#include "icicle/curves/params/bn254.h"
#include "icicle/backend/ntt_config.h"
#include "icicle/ntt.h"
#include <iostream>
#include <memory>
#include <bit>
#include <span>
#include <mutex>
#include <ctimer.h>
#include <cstdlib>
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

// Single NTT helper - does one NTT with GPU butterflies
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

// ============ SEQUENTIAL OUTER: for (batch) + cilk_gpu_for (butterflies) ============
void ntt_sequential_outer(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    for (int b = 0; b < batch_size; b++) {
        const auto row = input + n * b;
        const auto out_span = std::span{output + n * b, n};
        ntt_single(row, n, out_span);
    }
}

// ============ PARALLEL OUTER: cilk_for (batch) + cilk_gpu_for (butterflies) ============
void ntt_parallel_outer(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    cilk_for (int b = 0; b < batch_size; b++) {
        const auto row = input + n * b;
        const auto out_span = std::span{output + n * b, n};
        ntt_single(row, n, out_span);
    }
}

double benchmark_sequential(scalar_t* input, scalar_t* output, size_t n, int batch_size, int trials) {
    for (int i = 0; i < 3; i++) {
        ntt_sequential_outer(input, n, batch_size, output);
        cudaDeviceSynchronize();
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        ntt_sequential_outer(input, n, batch_size, output);
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    return (timespec_nsec(t.elapsed) / 1000000.0) / trials;
}

double benchmark_parallel(scalar_t* input, scalar_t* output, size_t n, int batch_size, int trials) {
    for (int i = 0; i < 3; i++) {
        ntt_parallel_outer(input, n, batch_size, output);
        cudaDeviceSynchronize();
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        ntt_parallel_outer(input, n, batch_size, output);
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    return (timespec_nsec(t.elapsed) / 1000000.0) / trials;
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
    auto output_seq = std::make_unique<scalar_t[]>(n * batch_size);
    auto output_par = std::make_unique<scalar_t[]>(n * batch_size);
    
    ntt_sequential_outer(input.get(), n, batch_size, output_seq.get());
    ntt_parallel_outer(input.get(), n, batch_size, output_par.get());
    
    bool correct = true;
    for (size_t i = 0; i < n * batch_size && correct; i++) {
        if (output_seq[i] != output_par[i]) correct = false;
    }
    std::cerr << "Correctness: " << (correct ? "MATCH" : "MISMATCH") << std::endl;
    
    double seq_ms = benchmark_sequential(input.get(), output.get(), n, batch_size, trials);
    double par_ms = benchmark_parallel(input.get(), output.get(), n, batch_size, trials);
    
    // CSV output: mode,log_n,batch_size,time_ms
    std::cout << "Sequential," << log_n << "," << batch_size << "," << seq_ms << std::endl;
    std::cout << "Parallel," << log_n << "," << batch_size << "," << par_ms << std::endl;
    
    ntt_release_domain<scalar_t>();
    return 0;
}
