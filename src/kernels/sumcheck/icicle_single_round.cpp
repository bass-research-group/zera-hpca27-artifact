// ICICLE - Single round computation (same as Jolt/Rayon)
// Computes eval points 0, 2, 3 for eq*(a*b-c) in ONE pass
#define FIELD_ID BN254
#define NDEBUG

#include "icicle/runtime.h"
#include "icicle/vec_ops.h"
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <ctimer.h>

using namespace bn254;

// Single-round eval points computation on CPU using ICICLE field ops
void compute_eval_points_cpu(
    const scalar_t* eq, const scalar_t* a, const scalar_t* b, const scalar_t* c,
    size_t n,
    scalar_t& sum_0, scalar_t& sum_2, scalar_t& sum_3)
{
    size_t half = n / 2;
    sum_0 = scalar_t::zero();
    sum_2 = scalar_t::zero();
    sum_3 = scalar_t::zero();
    
    for (size_t i = 0; i < half; i++) {
        scalar_t eq_lo = eq[i];
        scalar_t eq_hi = eq[i + half];
        scalar_t a_lo = a[i];
        scalar_t a_hi = a[i + half];
        scalar_t b_lo = b[i];
        scalar_t b_hi = b[i + half];
        scalar_t c_lo = c[i];
        scalar_t c_hi = c[i + half];
        
        // Eval 0: eq_lo * (a_lo * b_lo - c_lo)
        sum_0 = sum_0 + eq_lo * (a_lo * b_lo - c_lo);
        
        // Slopes
        scalar_t m_eq = eq_hi - eq_lo;
        scalar_t m_a = a_hi - a_lo;
        scalar_t m_b = b_hi - b_lo;
        scalar_t m_c = c_hi - c_lo;
        
        // Eval 2
        scalar_t eq_2 = eq_hi + m_eq;
        scalar_t a_2 = a_hi + m_a;
        scalar_t b_2 = b_hi + m_b;
        scalar_t c_2 = c_hi + m_c;
        sum_2 = sum_2 + eq_2 * (a_2 * b_2 - c_2);
        
        // Eval 3
        scalar_t eq_3 = eq_2 + m_eq;
        scalar_t a_3 = a_2 + m_a;
        scalar_t b_3 = b_2 + m_b;
        scalar_t c_3 = c_2 + m_c;
        sum_3 = sum_3 + eq_3 * (a_3 * b_3 - c_3);
    }
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    size_t n = 1ULL << log_size;
    
    icicle_load_backend_from_env_or_default();
    
    // Use CPU backend for ICICLE (fair comparison with Rayon)
    icicle_set_device({"CPU", 0});
    
    // Allocate arrays
    std::vector<scalar_t> eq(n), a(n), b(n), c(n);
    scalar_t::rand_host_many(eq.data(), n);
    scalar_t::rand_host_many(a.data(), n);
    scalar_t::rand_host_many(b.data(), n);
    scalar_t::rand_host_many(c.data(), n);
    
    scalar_t sum_0, sum_2, sum_3;
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        compute_eval_points_cpu(eq.data(), a.data(), b.data(), c.data(), n, sum_0, sum_2, sum_3);
    }
    
    // Benchmark
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        compute_eval_points_cpu(eq.data(), a.data(), b.data(), c.data(), n, sum_0, sum_2, sum_3);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    std::cout << "ICICLE CPU," << log_size << "," << avg_ms << std::endl;
    
    // Prevent optimization
    volatile scalar_t sink = sum_0 + sum_2 + sum_3;
    (void)sink;
    
    return 0;
}
