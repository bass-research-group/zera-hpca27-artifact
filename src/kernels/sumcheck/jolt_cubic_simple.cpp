// Jolt-style Cubic Sumcheck - Simple Zera Implementation
// Single reducer version to avoid compiler issues

#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <memory>
#include <ctimer.h>
#include "cilk.h"
#include <cstdlib>

using namespace bn254;

#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for

static inline void zero_scalar(void *view) {
    *reinterpret_cast<scalar_t *>(view) = scalar_t::zero();
}

static inline void add_scalar(void *left, void *right) {
    auto *lhs = reinterpret_cast<scalar_t *>(left);
    auto *rhs = reinterpret_cast<scalar_t *>(right);
    *lhs = *lhs + *rhs;
}

using ScalarAddReducer = scalar_t cilk_reducer(zero_scalar, add_scalar);

// Compute eval point 0: sum of eq_lo * (a_lo * b_lo - c_lo)
scalar_t compute_eval_0(
    const scalar_t* poly_A,
    const scalar_t* poly_B,
    const scalar_t* poly_C,
    const scalar_t* eq_poly,
    size_t n)
{
    const size_t half = n / 2;
    ScalarAddReducer result{0};
    
    cilk_gpu_for (size_t i = 0; i < half; i++) {
        scalar_t eq = eq_poly[i];
        scalar_t a = poly_A[i];
        scalar_t b = poly_B[i];
        scalar_t c = poly_C[i];
        result = result + eq * (a * b - c);
    }
    
    return result;
}

// Compute eval point 2
scalar_t compute_eval_2(
    const scalar_t* poly_A,
    const scalar_t* poly_B,
    const scalar_t* poly_C,
    const scalar_t* eq_poly,
    size_t n)
{
    const size_t half = n / 2;
    ScalarAddReducer result{0};
    
    cilk_gpu_for (size_t i = 0; i < half; i++) {
        scalar_t a_lo = poly_A[i], a_hi = poly_A[i + half];
        scalar_t b_lo = poly_B[i], b_hi = poly_B[i + half];
        scalar_t c_lo = poly_C[i], c_hi = poly_C[i + half];
        scalar_t eq_lo = eq_poly[i], eq_hi = eq_poly[i + half];
        
        // Extrapolate to point 2
        scalar_t a_2 = a_hi + (a_hi - a_lo);
        scalar_t b_2 = b_hi + (b_hi - b_lo);
        scalar_t c_2 = c_hi + (c_hi - c_lo);
        scalar_t eq_2 = eq_hi + (eq_hi - eq_lo);
        
        result = result + eq_2 * (a_2 * b_2 - c_2);
    }
    
    return result;
}

// Compute eval point 3
scalar_t compute_eval_3(
    const scalar_t* poly_A,
    const scalar_t* poly_B,
    const scalar_t* poly_C,
    const scalar_t* eq_poly,
    size_t n)
{
    const size_t half = n / 2;
    ScalarAddReducer result{0};
    
    cilk_gpu_for (size_t i = 0; i < half; i++) {
        scalar_t a_lo = poly_A[i], a_hi = poly_A[i + half];
        scalar_t b_lo = poly_B[i], b_hi = poly_B[i + half];
        scalar_t c_lo = poly_C[i], c_hi = poly_C[i + half];
        scalar_t eq_lo = eq_poly[i], eq_hi = eq_poly[i + half];
        
        scalar_t m_a = a_hi - a_lo;
        scalar_t m_b = b_hi - b_lo;
        scalar_t m_c = c_hi - c_lo;
        scalar_t m_eq = eq_hi - eq_lo;
        
        // Extrapolate to point 3
        scalar_t a_3 = a_hi + m_a + m_a;
        scalar_t b_3 = b_hi + m_b + m_b;
        scalar_t c_3 = c_hi + m_c + m_c;
        scalar_t eq_3 = eq_hi + m_eq + m_eq;
        
        result = result + eq_3 * (a_3 * b_3 - c_3);
    }
    
    return result;
}

void run_benchmark(int log_size, int trials) {
    size_t n = 1ULL << log_size;
    
    auto poly_A = std::make_unique<scalar_t[]>(n);
    auto poly_B = std::make_unique<scalar_t[]>(n);
    auto poly_C = std::make_unique<scalar_t[]>(n);
    auto eq_poly = std::make_unique<scalar_t[]>(n);
    
    scalar_t::rand_host_many(poly_A.get(), n);
    scalar_t::rand_host_many(poly_B.get(), n);
    scalar_t::rand_host_many(poly_C.get(), n);
    scalar_t::rand_host_many(eq_poly.get(), n);
    
    scalar_t e0, e2, e3;
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        e0 = compute_eval_0(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n);
        e2 = compute_eval_2(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n);
        e3 = compute_eval_3(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n);
    }
    
    // Benchmark all 3 eval points (unfused - 3 separate kernels)
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        e0 = compute_eval_0(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n);
        e2 = compute_eval_2(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n);
        e3 = compute_eval_3(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
    std::cout << "Zera," << log_size << "," << avg_ms << std::endl;
    
    // Prevent optimization
    volatile scalar_t sink = e0 + e2 + e3;
    (void)sink;
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    run_benchmark(log_size, trials);
    return 0;
}
