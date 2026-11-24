// Micro-benchmark: isolate just the 3-reducer reduction
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <ctimer.h>

#define parallel_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for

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

// Just the reduction - no other operations
void reduce_3_arrays(
    const scalar_t* t0, const scalar_t* t1, const scalar_t* t2,
    size_t n,
    scalar_t& out0, scalar_t& out1, scalar_t& out2)
{
    ScalarAddReducer r0{0}, r1{0}, r2{0};
    parallel_for (size_t j = 0; j < n; j++) {
        r0 = r0 + t0[j];
        r1 = r1 + t1[j];
        r2 = r2 + t2[j];
    }
    out0 = r0;
    out1 = r1;
    out2 = r2;
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 100;
    
    size_t n = 1ULL << log_size;
    
    std::vector<scalar_t> t0(n), t1(n), t2(n);
    scalar_t::rand_host_many(t0.data(), n);
    scalar_t::rand_host_many(t1.data(), n);
    scalar_t::rand_host_many(t2.data(), n);
    
    scalar_t out0, out1, out2;
    
    // Warmup
    for (int i = 0; i < 5; i++) {
        reduce_3_arrays(t0.data(), t1.data(), t2.data(), n, out0, out1, out2);
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        reduce_3_arrays(t0.data(), t1.data(), t2.data(), n, out0, out1, out2);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
#if defined(ABLATION_NO_FUSION)
    std::cout << "No Fusion," << log_size << "," << avg_ms << std::endl;
#else
    std::cout << "Fused," << log_size << "," << avg_ms << std::endl;
#endif
    
    // Prevent optimization
    volatile scalar_t sink = out0 + out1 + out2;
    (void)sink;
    
    return 0;
}
