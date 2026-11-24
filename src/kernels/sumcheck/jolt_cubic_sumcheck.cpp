// Jolt-style Batched Cubic Sumcheck - Zera Implementation
// Simplified version to avoid compiler issues

#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <memory>
#include <ctimer.h>
#include "cilk.h"
#include <cstdlib>

using namespace bn254;

#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for

// Reducer infrastructure
static inline void zero_scalar(void *view) {
    *reinterpret_cast<scalar_t *>(view) = scalar_t::zero();
}

static inline void add_scalar(void *left, void *right) {
    auto *lhs = reinterpret_cast<scalar_t *>(left);
    auto *rhs = reinterpret_cast<scalar_t *>(right);
    *lhs = *lhs + *rhs;
}

using ScalarAddReducer = scalar_t cilk_reducer(zero_scalar, add_scalar);

// Compute single eval point with reduction
scalar_t compute_eval_point(
    const scalar_t* poly_A,
    const scalar_t* poly_B,
    const scalar_t* poly_C,
    const scalar_t* eq_poly,
    size_t n,
    int eval_idx)  // 0, 2, or 3
{
    const size_t half = n / 2;
    ScalarAddReducer result{0};
    
    cilk_gpu_for (size_t i = 0; i < half; i++) {
        scalar_t a_lo = poly_A[i];
        scalar_t a_hi = poly_A[i + half];
        scalar_t b_lo = poly_B[i];
        scalar_t b_hi = poly_B[i + half];
        scalar_t c_lo = poly_C[i];
        scalar_t c_hi = poly_C[i + half];
        scalar_t eq_lo = eq_poly[i];
        scalar_t eq_hi = eq_poly[i + half];
        
        scalar_t a_val, b_val, c_val, eq_val;
        
        if (eval_idx == 0) {
            a_val = a_lo;
            b_val = b_lo;
            c_val = c_lo;
            eq_val = eq_lo;
        } else {
            scalar_t m_a = a_hi - a_lo;
            scalar_t m_b = b_hi - b_lo;
            scalar_t m_c = c_hi - c_lo;
            scalar_t m_eq = eq_hi - eq_lo;
            
            if (eval_idx == 2) {
                a_val = a_hi + m_a;
                b_val = b_hi + m_b;
                c_val = c_hi + m_c;
                eq_val = eq_hi + m_eq;
            } else {  // eval_idx == 3
                a_val = a_hi + m_a + m_a;
                b_val = b_hi + m_b + m_b;
                c_val = c_hi + m_c + m_c;
                eq_val = eq_hi + m_eq + m_eq;
            }
        }
        
        // comb_func: eq * (a * b - c)
        result = result + eq_val * (a_val * b_val - c_val);
    }
    
    return result;
}

// Fused version: compute all 3 eval points together
void compute_cubic_evals_fused(
    const scalar_t* poly_A,
    const scalar_t* poly_B,
    const scalar_t* poly_C,
    const scalar_t* eq_poly,
    size_t n,
    scalar_t* eval_0,
    scalar_t* eval_2,
    scalar_t* eval_3)
{
    const size_t half = n / 2;
    ScalarAddReducer r0{0}, r2{0}, r3{0};
    
    cilk_gpu_for (size_t i = 0; i < half; i++) {
        scalar_t a_lo = poly_A[i];
        scalar_t a_hi = poly_A[i + half];
        scalar_t b_lo = poly_B[i];
        scalar_t b_hi = poly_B[i + half];
        scalar_t c_lo = poly_C[i];
        scalar_t c_hi = poly_C[i + half];
        scalar_t eq_lo = eq_poly[i];
        scalar_t eq_hi = eq_poly[i + half];
        
        // Eval 0
        r0 = r0 + eq_lo * (a_lo * b_lo - c_lo);
        
        // Slopes
        scalar_t m_a = a_hi - a_lo;
        scalar_t m_b = b_hi - b_lo;
        scalar_t m_c = c_hi - c_lo;
        scalar_t m_eq = eq_hi - eq_lo;
        
        // Eval 2
        scalar_t a_2 = a_hi + m_a;
        scalar_t b_2 = b_hi + m_b;
        scalar_t c_2 = c_hi + m_c;
        scalar_t eq_2 = eq_hi + m_eq;
        r2 = r2 + eq_2 * (a_2 * b_2 - c_2);
        
        // Eval 3
        scalar_t a_3 = a_2 + m_a;
        scalar_t b_3 = b_2 + m_b;
        scalar_t c_3 = c_2 + m_c;
        scalar_t eq_3 = eq_2 + m_eq;
        r3 = r3 + eq_3 * (a_3 * b_3 - c_3);
    }
    
    *eval_0 = r0;
    *eval_2 = r2;
    *eval_3 = r3;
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
        compute_cubic_evals_fused(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n, &e0, &e2, &e3);
    }
    
    // Benchmark
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        compute_cubic_evals_fused(poly_A.get(), poly_B.get(), poly_C.get(), eq_poly.get(), n, &e0, &e2, &e3);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
    std::cout << "Zera," << log_size << "," << avg_ms << std::endl;
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    run_benchmark(log_size, trials);
    return 0;
}
