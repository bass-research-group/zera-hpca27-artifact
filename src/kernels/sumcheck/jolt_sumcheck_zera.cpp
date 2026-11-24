// Jolt-style Cubic Sumcheck - Zera CPU/GPU Implementation
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <ctimer.h>

#if defined(ZERA_SERIAL)
    #define parallel_for for
    #define MODE_NAME "C++ Serial"
#elif defined(ZERA_CPU)
    #define parallel_for cilk_for
    #define MODE_NAME "Zera CPU"
#else
    #define parallel_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for
    #define MODE_NAME "Zera GPU"
#endif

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

// Jolt-style cubic combination: eq * (az * bz - cz)
inline scalar_t comb_func_cubic(const scalar_t& eq, const scalar_t& az, 
                                 const scalar_t& bz, const scalar_t& cz) {
    return eq * (az * bz - cz);
}

// Compute 3 evaluation points (0, 2, 3) - same as Jolt
void compute_cubic_evals(
    const scalar_t* poly_a,
    const scalar_t* poly_b,
    const scalar_t* poly_c,
    const scalar_t* eq_poly,
    size_t n,
    scalar_t* eval_0_out,
    scalar_t* eval_2_out,
    scalar_t* eval_3_out)
{
    size_t half = n / 2;
    
    ScalarAddReducer sum_0{0}, sum_2{0}, sum_3{0};
    
    parallel_for (size_t i = 0; i < half; i++) {
        scalar_t a_lo = poly_a[i];
        scalar_t a_hi = poly_a[i + half];
        scalar_t b_lo = poly_b[i];
        scalar_t b_hi = poly_b[i + half];
        scalar_t c_lo = poly_c[i];
        scalar_t c_hi = poly_c[i + half];
        scalar_t eq_lo = eq_poly[i];
        scalar_t eq_hi = eq_poly[i + half];
        
        // Eval point 0
        scalar_t e0 = comb_func_cubic(eq_lo, a_lo, b_lo, c_lo);
        sum_0 = sum_0 + e0;
        
        // Compute slopes
        scalar_t m_a = a_hi - a_lo;
        scalar_t m_b = b_hi - b_lo;
        scalar_t m_c = c_hi - c_lo;
        scalar_t m_eq = eq_hi - eq_lo;
        
        // Eval point 2
        scalar_t a_2 = a_hi + m_a;
        scalar_t b_2 = b_hi + m_b;
        scalar_t c_2 = c_hi + m_c;
        scalar_t eq_2 = eq_hi + m_eq;
        scalar_t e2 = comb_func_cubic(eq_2, a_2, b_2, c_2);
        sum_2 = sum_2 + e2;
        
        // Eval point 3
        scalar_t a_3 = a_2 + m_a;
        scalar_t b_3 = b_2 + m_b;
        scalar_t c_3 = c_2 + m_c;
        scalar_t eq_3 = eq_2 + m_eq;
        scalar_t e3 = comb_func_cubic(eq_3, a_3, b_3, c_3);
        sum_3 = sum_3 + e3;
    }
    
    *eval_0_out = sum_0;
    *eval_2_out = sum_2;
    *eval_3_out = sum_3;
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    size_t n = 1ULL << log_size;
    
    // Allocate arrays
    std::vector<scalar_t> poly_a(n), poly_b(n), poly_c(n), eq_poly(n);
    scalar_t::rand_host_many(poly_a.data(), n);
    scalar_t::rand_host_many(poly_b.data(), n);
    scalar_t::rand_host_many(poly_c.data(), n);
    scalar_t::rand_host_many(eq_poly.data(), n);
    
    scalar_t eval_0, eval_2, eval_3;
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        compute_cubic_evals(poly_a.data(), poly_b.data(), poly_c.data(),
                           eq_poly.data(), n, &eval_0, &eval_2, &eval_3);
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        compute_cubic_evals(poly_a.data(), poly_b.data(), poly_c.data(),
                           eq_poly.data(), n, &eval_0, &eval_2, &eval_3);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
    std::cout << MODE_NAME << "," << log_size << "," << avg_ms << std::endl;
    
    // Prevent optimization
    volatile scalar_t sink = eval_0 + eval_2 + eval_3;
    (void)sink;
    
    return 0;
}
