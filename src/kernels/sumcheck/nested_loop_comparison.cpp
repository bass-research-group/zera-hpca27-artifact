// Nested-loop strategy comparison for sumcheck
// Compares: Multi-stream (cilk_for outer) vs Flattened 1D (single cilk_gpu_for)
//
// Multi-stream:  cilk_for (inst) { cilk_gpu_for (j) { compute } }
// Flattened 1D:  cilk_gpu_for (inst * half + j) { compute }

#define FIELD_ID BN254
#define NDEBUG
#include "icicle/program/returning_value_program.h"
#include "icicle/hash/blake3.h"
#include "icicle/sumcheck/sumcheck.h"
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <cstdlib>
#include "icicle/sumcheck/sumcheck_transcript.h"
#include <ctimer.h>
#include <cuda_runtime.h>

#ifdef DEFERRED_SYNC_ENABLED
#define sync_current_stream() __kitcuda_sync_current_stream()
#define tapir_deferred_sync [[tapir::deferred_sync]]
#else
#define sync_current_stream()
#define tapir_deferred_sync
#endif

#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for

using namespace bn254;

static inline void zero_scalar(void *view) {
    *reinterpret_cast<scalar_t *>(view) = scalar_t::zero();
}

static inline void add_scalar(void *left, void *right) {
    auto *lhs = reinterpret_cast<scalar_t *>(left);
    auto *rhs = reinterpret_cast<scalar_t *>(right);
    *lhs = *lhs + *rhs;
}

using ScalarAddReducer = scalar_t cilk_reducer(zero_scalar, add_scalar);

// ============================================================================
// MULTI-STREAM: cilk_for outer loop, cilk_gpu_for inner loop
// Each instance dispatched to a potentially different stream
// ============================================================================

void compute_products_multistream(
    scalar_t** a_ptrs, scalar_t** b_ptrs, scalar_t** c_ptrs,
    scalar_t** t0_ptrs, scalar_t** t2_ptrs, scalar_t** t3_ptrs,
    size_t n_inst, size_t half)
{
    // Outer cilk_for: instances run on different streams
    cilk_for (size_t inst = 0; inst < n_inst; inst++) {
        const scalar_t* a = a_ptrs[inst];
        const scalar_t* b = b_ptrs[inst];
        const scalar_t* c = c_ptrs[inst];
        scalar_t* t0 = t0_ptrs[inst];
        scalar_t* t2 = t2_ptrs[inst];
        scalar_t* t3 = t3_ptrs[inst];
        
        // Inner cilk_gpu_for: GPU parallel over elements
        tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < half; j++) {
            t0[j] = a[j] * b[j] * c[j];
            const scalar_t a2 = a[j + half] + a[j + half] - a[j],
                         b2 = b[j + half] + b[j + half] - b[j],
                         c2 = c[j + half] + c[j + half] - c[j];
            t2[j] = a2 * b2 * c2;
            const scalar_t a3 = a2 + a[j + half] - a[j],
                         b3 = b2 + b[j + half] - b[j],
                         c3 = c2 + c[j + half] - c[j];
            t3[j] = a3 * b3 * c3;
        }
    }
}

void sum_products_multistream(
    scalar_t** t0_ptrs, scalar_t** t2_ptrs, scalar_t** t3_ptrs,
    scalar_t* p0_out, scalar_t* p2_out, scalar_t* p3_out,
    size_t n_inst, size_t half)
{
    // Outer cilk_for: instances run on different streams
    cilk_for (size_t inst = 0; inst < n_inst; inst++) {
        const scalar_t* t0 = t0_ptrs[inst];
        const scalar_t* t2 = t2_ptrs[inst];
        const scalar_t* t3 = t3_ptrs[inst];
        
        ScalarAddReducer lp0{0}, lp2{0}, lp3{0};
        cilk_gpu_for (size_t j = 0; j < half; j++) {
            lp0 = lp0 + t0[j];
            lp2 = lp2 + t2[j];
            lp3 = lp3 + t3[j];
        }
        p0_out[inst] = lp0;
        p2_out[inst] = lp2;
        p3_out[inst] = lp3;
    }
}

void bound_all_multistream(scalar_t** polys, size_t n_polys, size_t half, const scalar_t& r) {
    // Outer cilk_for: polynomials bound on different streams
    cilk_for (size_t p = 0; p < n_polys; p++) {
        scalar_t* evals = polys[p];
        tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < half; j++) {
            evals[j] = evals[j] + r * (evals[j + half] - evals[j]);
        }
    }
}

// ============================================================================
// FLATTENED 1D: Single cilk_gpu_for over all inst × j combinations
// One kernel launch for all work
// ============================================================================

void compute_products_flattened(
    scalar_t** a_ptrs, scalar_t** b_ptrs, scalar_t** c_ptrs,
    scalar_t** t0_ptrs, scalar_t** t2_ptrs, scalar_t** t3_ptrs,
    size_t n_inst, size_t half)
{
    const size_t total = n_inst * half;
    
    // Single cilk_gpu_for over all work
    tapir_deferred_sync cilk_gpu_for (size_t idx = 0; idx < total; idx++) {
        const size_t inst = idx / half;
        const size_t j = idx % half;
        
        const scalar_t* a = a_ptrs[inst];
        const scalar_t* b = b_ptrs[inst];
        const scalar_t* c = c_ptrs[inst];
        scalar_t* t0 = t0_ptrs[inst];
        scalar_t* t2 = t2_ptrs[inst];
        scalar_t* t3 = t3_ptrs[inst];
        
        t0[j] = a[j] * b[j] * c[j];
        const scalar_t a2 = a[j + half] + a[j + half] - a[j],
                     b2 = b[j + half] + b[j + half] - b[j],
                     c2 = c[j + half] + c[j + half] - c[j];
        t2[j] = a2 * b2 * c2;
        const scalar_t a3 = a2 + a[j + half] - a[j],
                     b3 = b2 + b[j + half] - b[j],
                     c3 = c2 + c[j + half] - c[j];
        t3[j] = a3 * b3 * c3;
    }
}

void sum_products_flattened(
    scalar_t** t0_ptrs, scalar_t** t2_ptrs, scalar_t** t3_ptrs,
    scalar_t* p0_out, scalar_t* p2_out, scalar_t* p3_out,
    size_t n_inst, size_t half)
{
    // For reduction, we need per-instance reducers
    // Flattened approach: reduce all into single values, then separate
    // This is trickier - we'll use a simpler approach: reduce each instance separately
    // but in a single kernel using atomic-style accumulation
    
    // Actually, for fair comparison, we'll do n_inst separate reductions
    // but launch them as one conceptual operation
    for (size_t inst = 0; inst < n_inst; inst++) {
        const scalar_t* t0 = t0_ptrs[inst];
        const scalar_t* t2 = t2_ptrs[inst];
        const scalar_t* t3 = t3_ptrs[inst];
        
        ScalarAddReducer lp0{0}, lp2{0}, lp3{0};
        cilk_gpu_for (size_t j = 0; j < half; j++) {
            lp0 = lp0 + t0[j];
            lp2 = lp2 + t2[j];
            lp3 = lp3 + t3[j];
        }
        p0_out[inst] = lp0;
        p2_out[inst] = lp2;
        p3_out[inst] = lp3;
    }
}

void bound_all_flattened(scalar_t** polys, size_t n_polys, size_t half, const scalar_t& r) {
    const size_t total = n_polys * half;
    
    // Single cilk_gpu_for over all polynomials × elements
    tapir_deferred_sync cilk_gpu_for (size_t idx = 0; idx < total; idx++) {
        const size_t p = idx / half;
        const size_t j = idx % half;
        scalar_t* evals = polys[p];
        evals[j] = evals[j] + r * (evals[j + half] - evals[j]);
    }
}

// ============================================================================
// Benchmark harness
// ============================================================================

double benchmark_multistream(size_t log_n, size_t n_inst, int trials) {
    const size_t n = 1 << log_n;
    const size_t half = n / 2;
    
    // Allocate polynomials
    std::vector<std::vector<scalar_t>> a_data(n_inst), b_data(n_inst), c_data(n_inst);
    std::vector<std::vector<scalar_t>> t0_data(n_inst), t2_data(n_inst), t3_data(n_inst);
    std::vector<scalar_t*> a_ptrs(n_inst), b_ptrs(n_inst), c_ptrs(n_inst);
    std::vector<scalar_t*> t0_ptrs(n_inst), t2_ptrs(n_inst), t3_ptrs(n_inst);
    
    for (size_t i = 0; i < n_inst; i++) {
        a_data[i].resize(n); b_data[i].resize(n); c_data[i].resize(n);
        t0_data[i].resize(half); t2_data[i].resize(half); t3_data[i].resize(half);
        scalar_t::rand_host_many(a_data[i].data(), n);
        scalar_t::rand_host_many(b_data[i].data(), n);
        scalar_t::rand_host_many(c_data[i].data(), n);
        a_ptrs[i] = a_data[i].data();
        b_ptrs[i] = b_data[i].data();
        c_ptrs[i] = c_data[i].data();
        t0_ptrs[i] = t0_data[i].data();
        t2_ptrs[i] = t2_data[i].data();
        t3_ptrs[i] = t3_data[i].data();
    }
    
    std::vector<scalar_t> p0_out(n_inst), p2_out(n_inst), p3_out(n_inst);
    scalar_t r = scalar_t::rand_host();
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        compute_products_multistream(a_ptrs.data(), b_ptrs.data(), c_ptrs.data(),
                                     t0_ptrs.data(), t2_ptrs.data(), t3_ptrs.data(),
                                     n_inst, half);
        cudaDeviceSynchronize();
    }
    
    // Timed runs
    ctimer_t t;
    ctimer_start(&t);
    for (int trial = 0; trial < trials; trial++) {
        compute_products_multistream(a_ptrs.data(), b_ptrs.data(), c_ptrs.data(),
                                     t0_ptrs.data(), t2_ptrs.data(), t3_ptrs.data(),
                                     n_inst, half);
        cudaDeviceSynchronize();
        
        sum_products_multistream(t0_ptrs.data(), t2_ptrs.data(), t3_ptrs.data(),
                                 p0_out.data(), p2_out.data(), p3_out.data(),
                                 n_inst, half);
        cudaDeviceSynchronize();
        
        // Collect bind polys
        std::vector<scalar_t*> bind_polys;
        for (size_t i = 0; i < n_inst; i++) {
            bind_polys.push_back(a_ptrs[i]);
            bind_polys.push_back(b_ptrs[i]);
            bind_polys.push_back(c_ptrs[i]);
        }
        bound_all_multistream(bind_polys.data(), bind_polys.size(), half, r);
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    return (timespec_nsec(t.elapsed) / 1000000.0) / trials;
}

double benchmark_flattened(size_t log_n, size_t n_inst, int trials) {
    const size_t n = 1 << log_n;
    const size_t half = n / 2;
    
    // Allocate polynomials
    std::vector<std::vector<scalar_t>> a_data(n_inst), b_data(n_inst), c_data(n_inst);
    std::vector<std::vector<scalar_t>> t0_data(n_inst), t2_data(n_inst), t3_data(n_inst);
    std::vector<scalar_t*> a_ptrs(n_inst), b_ptrs(n_inst), c_ptrs(n_inst);
    std::vector<scalar_t*> t0_ptrs(n_inst), t2_ptrs(n_inst), t3_ptrs(n_inst);
    
    for (size_t i = 0; i < n_inst; i++) {
        a_data[i].resize(n); b_data[i].resize(n); c_data[i].resize(n);
        t0_data[i].resize(half); t2_data[i].resize(half); t3_data[i].resize(half);
        scalar_t::rand_host_many(a_data[i].data(), n);
        scalar_t::rand_host_many(b_data[i].data(), n);
        scalar_t::rand_host_many(c_data[i].data(), n);
        a_ptrs[i] = a_data[i].data();
        b_ptrs[i] = b_data[i].data();
        c_ptrs[i] = c_data[i].data();
        t0_ptrs[i] = t0_data[i].data();
        t2_ptrs[i] = t2_data[i].data();
        t3_ptrs[i] = t3_data[i].data();
    }
    
    std::vector<scalar_t> p0_out(n_inst), p2_out(n_inst), p3_out(n_inst);
    scalar_t r = scalar_t::rand_host();
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        compute_products_flattened(a_ptrs.data(), b_ptrs.data(), c_ptrs.data(),
                                   t0_ptrs.data(), t2_ptrs.data(), t3_ptrs.data(),
                                   n_inst, half);
        cudaDeviceSynchronize();
    }
    
    // Timed runs
    ctimer_t t;
    ctimer_start(&t);
    for (int trial = 0; trial < trials; trial++) {
        compute_products_flattened(a_ptrs.data(), b_ptrs.data(), c_ptrs.data(),
                                   t0_ptrs.data(), t2_ptrs.data(), t3_ptrs.data(),
                                   n_inst, half);
        cudaDeviceSynchronize();
        
        sum_products_flattened(t0_ptrs.data(), t2_ptrs.data(), t3_ptrs.data(),
                               p0_out.data(), p2_out.data(), p3_out.data(),
                               n_inst, half);
        cudaDeviceSynchronize();
        
        // Collect bind polys
        std::vector<scalar_t*> bind_polys;
        for (size_t i = 0; i < n_inst; i++) {
            bind_polys.push_back(a_ptrs[i]);
            bind_polys.push_back(b_ptrs[i]);
            bind_polys.push_back(c_ptrs[i]);
        }
        bound_all_flattened(bind_polys.data(), bind_polys.size(), half, r);
        cudaDeviceSynchronize();
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    return (timespec_nsec(t.elapsed) / 1000000.0) / trials;
}

int main(int argc, char* argv[]) {
    icicle_load_backend_from_env_or_default();
    
    Device device_gpu = {"CUDA", 0};
    if (icicle_is_device_available("CUDA") != eIcicleError::SUCCESS) {
        std::cerr << "CUDA not available" << std::endl;
        return 1;
    }
    icicle_set_device(device_gpu);
    
    int log_n = 16;
    int n_inst = 8;
    int trials = 10;
    
    if (argc >= 2) log_n = std::atoi(argv[1]);
    if (argc >= 3) n_inst = std::atoi(argv[2]);
    if (argc >= 4) trials = std::atoi(argv[3]);
    
    std::cerr << "N=2^" << log_n << ", instances=" << n_inst << ", trials=" << trials << std::endl;
    
    double ms_time = benchmark_multistream(log_n, n_inst, trials);
    double flat_time = benchmark_flattened(log_n, n_inst, trials);
    
    // CSV output: mode,log_n,n_inst,time_ms
    std::cout << "multi-stream," << log_n << "," << n_inst << "," << ms_time << std::endl;
    std::cout << "flattened-1d," << log_n << "," << n_inst << "," << flat_time << std::endl;
    
    return 0;
}
