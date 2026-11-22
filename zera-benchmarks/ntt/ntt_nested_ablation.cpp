// NTT Nested Loop Strategy Comparison
// Compares:
//   - Zera (multi-stream): Nested cilk_for + cilk_gpu_for 
//   - Flattened: Single flat cilk_gpu_for over batch*butterflies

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

// ============ ZERA: Nested loops (cilk_for batch + cilk_gpu_for butterflies) ============
inline void ntt_nested_single(scalar_t *input, size_t n, std::span<scalar_t> output) {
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

void ntt_nested(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    cilk_for (int b = 0; b < batch_size; b++) {
        const auto row = input + n * b;
        const auto out_span = std::span{output + n * b, n};
        ntt_nested_single(row, n, out_span);
    }
}

// ============ FLATTENED PER-STAGE: One kernel per stage, all batches in each ============
// Still launches log_n kernels, but each handles all batches×butterflies
void ntt_flattened_per_stage(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    const auto &omega_br = get_precomputed(n).omega_br;
    size_t log_n = clog2(n);
    const size_t half_n = n / 2;
    const size_t total_butterflies = batch_size * half_n;
    
    for (size_t log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
        const size_t t = 1 << log_t;
        // Single flat GPU loop over ALL batches and ALL butterflies
        cilk_gpu_for (size_t idx = 0; idx < total_butterflies; idx++) {
            const size_t b = idx / half_n;           // batch index
            const size_t ij = idx - b * half_n;      // butterfly index within batch
            const size_t base = b * n;               // base offset for this batch
            
            const size_t i = ij >> log_t;
            const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
            
            scalar_t *in = input + base;
            scalar_t *out = output + base;
            
            const auto tmp = (log_m == 0 ? in[j + t] : out[j + t]) * omega_br[i];
            out[j + t] = (log_m == 0 ? in[j] : out[j]) - tmp;
            out[j] = (log_m == 0 ? in[j] : out[j]) + tmp;
        }
        cudaDeviceSynchronize(); // Sync after each stage
    }
}

// ============ FULLY FLATTENED: ONE kernel, each thread does complete NTT for its batch ============
// Only 1 kernel launch total - parallelizes across batches, sequential stages within each
void ntt_fully_flattened(scalar_t *input, size_t n, int batch_size, scalar_t* output) {
    const auto &omega_br = get_precomputed(n).omega_br;
    size_t log_n = clog2(n);
    
    // Single kernel launch: each iteration handles ONE complete NTT
    cilk_gpu_for (int b = 0; b < batch_size; b++) {
        scalar_t *in = input + b * n;
        scalar_t *out = output + b * n;
        
        // Each parallel unit does all stages sequentially for its batch
        for (size_t log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
            const size_t t = 1 << log_t;
            // Sequential butterfly loop within this batch
            for (size_t ij = 0; ij < (n / 2); ij++) {
                const size_t i = ij >> log_t;
                const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
                const auto tmp = (log_m == 0 ? in[j + t] : out[j + t]) * omega_br[i];
                out[j + t] = (log_m == 0 ? in[j] : out[j]) - tmp;
                out[j] = (log_m == 0 ? in[j] : out[j]) + tmp;
            }
        }
    }
}

double benchmark_nested(scalar_t* input, scalar_t* output, size_t n, int batch_size, int trials) {
    // Warmup
    for (int i = 0; i < 3; i++) {
        ntt_nested(input, n, batch_size, output);
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        ntt_nested(input, n, batch_size, output);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    return (timespec_nsec(t.elapsed) / 1000000.0) / trials;
}

double benchmark_flattened_per_stage(scalar_t* input, scalar_t* output, size_t n, int batch_size, int trials) {
    // Check GPU status
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    std::cerr << "GPU: " << prop.name << ", compute: " << prop.major << "." << prop.minor << std::endl;
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        ntt_flattened_per_stage(input, n, batch_size, output);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        }
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        ntt_flattened_per_stage(input, n, batch_size, output);
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    return (timespec_nsec(t.elapsed) / 1000000.0) / trials;
}

double benchmark_fully_flattened(scalar_t* input, scalar_t* output, size_t n, int batch_size, int trials) {
    // Warmup
    for (int i = 0; i < 3; i++) {
        ntt_fully_flattened(input, n, batch_size, output);
        cudaDeviceSynchronize();
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        ntt_fully_flattened(input, n, batch_size, output);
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
    
    // Initialize NTT domain
    scalar_t basic_root = scalar_t::omega(log_n);
    auto cfg = default_ntt_init_domain_config();
    ntt_init_domain(basic_root, cfg);
    
    // Allocate
    auto input = std::make_unique<scalar_t[]>(n * batch_size);
    auto output = std::make_unique<scalar_t[]>(n * batch_size);
    scalar_t::rand_host_many(input.get(), n * batch_size);
    
    // Verify correctness: compare all three versions
    auto output_nested = std::make_unique<scalar_t[]>(n * batch_size);
    auto output_per_stage = std::make_unique<scalar_t[]>(n * batch_size);
    auto output_fully_flat = std::make_unique<scalar_t[]>(n * batch_size);
    
    ntt_nested(input.get(), n, batch_size, output_nested.get());
    ntt_flattened_per_stage(input.get(), n, batch_size, output_per_stage.get());
    ntt_fully_flattened(input.get(), n, batch_size, output_fully_flat.get());
    
    bool correct_per_stage = true, correct_fully_flat = true;
    for (size_t i = 0; i < n * batch_size; i++) {
        if (output_nested[i] != output_per_stage[i]) correct_per_stage = false;
        if (output_nested[i] != output_fully_flat[i]) correct_fully_flat = false;
    }
    std::cerr << "Per-stage vs Nested: " << (correct_per_stage ? "MATCH" : "MISMATCH") << std::endl;
    std::cerr << "Fully-flat vs Nested: " << (correct_fully_flat ? "MATCH" : "MISMATCH") << std::endl;
    
    double nested_ms = benchmark_nested(input.get(), output.get(), n, batch_size, trials);
    double per_stage_ms = benchmark_flattened_per_stage(input.get(), output.get(), n, batch_size, trials);
    double fully_flat_ms = benchmark_fully_flattened(input.get(), output.get(), n, batch_size, trials);
    
    // CSV output: mode,log_n,batch_size,time_ms
    std::cout << "Multi-stream," << log_n << "," << batch_size << "," << nested_ms << std::endl;
    std::cout << "Per-stage," << log_n << "," << batch_size << "," << per_stage_ms << std::endl;
    std::cout << "Fully-flat," << log_n << "," << batch_size << "," << fully_flat_ms << std::endl;
    
    ntt_release_domain<scalar_t>();
    return 0;
}
