// ICICLE - Just the inner kernel computation (single round, no protocol)
// Computes: sum of eq[i] * (a[i]*b[i] - c[i]) for evaluation points 0, 2, 3
#define FIELD_ID BN254
#define NDEBUG

#include "icicle/runtime.h"
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <chrono>

using namespace bn254;

// ICICLE doesn't expose the inner kernel directly, so we manually implement
// the same computation using ICICLE's field operations on GPU

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    size_t n = 1ULL << log_size;
    size_t half = n / 2;
    
    icicle_load_backend_from_env_or_default();
    icicle_set_device({"CUDA", 0});
    
    // Allocate host arrays
    std::vector<scalar_t> h_eq(n), h_a(n), h_b(n), h_c(n);
    scalar_t::rand_host_many(h_eq.data(), n);
    scalar_t::rand_host_many(h_a.data(), n);
    scalar_t::rand_host_many(h_b.data(), n);
    scalar_t::rand_host_many(h_c.data(), n);
    
    // Allocate device arrays
    scalar_t *d_eq, *d_a, *d_b, *d_c;
    icicle_malloc((void**)&d_eq, sizeof(scalar_t) * n);
    icicle_malloc((void**)&d_a, sizeof(scalar_t) * n);
    icicle_malloc((void**)&d_b, sizeof(scalar_t) * n);
    icicle_malloc((void**)&d_c, sizeof(scalar_t) * n);
    
    icicle_copy(d_eq, h_eq.data(), sizeof(scalar_t) * n);
    icicle_copy(d_a, h_a.data(), sizeof(scalar_t) * n);
    icicle_copy(d_b, h_b.data(), sizeof(scalar_t) * n);
    icicle_copy(d_c, h_c.data(), sizeof(scalar_t) * n);
    
    // Compute on CPU for comparison (single round eval points)
    scalar_t sum_0 = scalar_t::zero();
    scalar_t sum_2 = scalar_t::zero();
    scalar_t sum_3 = scalar_t::zero();
    
    auto start = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < trials; t++) {
        sum_0 = scalar_t::zero();
        sum_2 = scalar_t::zero();
        sum_3 = scalar_t::zero();
        
        for (size_t i = 0; i < half; i++) {
            scalar_t eq_lo = h_eq[i];
            scalar_t eq_hi = h_eq[i + half];
            scalar_t a_lo = h_a[i];
            scalar_t a_hi = h_a[i + half];
            scalar_t b_lo = h_b[i];
            scalar_t b_hi = h_b[i + half];
            scalar_t c_lo = h_c[i];
            scalar_t c_hi = h_c[i + half];
            
            // Eval 0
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
    auto end = std::chrono::high_resolution_clock::now();
    
    double avg_ms = std::chrono::duration<double, std::milli>(end - start).count() / trials;
    std::cout << "ICICLE CPU," << log_size << "," << avg_ms << std::endl;
    
    // Cleanup
    icicle_free(d_eq);
    icicle_free(d_a);
    icicle_free(d_b);
    icicle_free(d_c);
    
    return 0;
}
