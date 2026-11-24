// Batched reduction benchmark - multiple instances with 3 reducers each
// Tests if fusion helps when we have many reducer operations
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

// Single instance reduction (3 reducers)
void reduce_instance(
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

// Batched reduction - 6 reducers in one loop (simulates 2 instances fused)
void reduce_batched_2(
    const scalar_t* a0, const scalar_t* a1, const scalar_t* a2,
    const scalar_t* b0, const scalar_t* b1, const scalar_t* b2,
    size_t n,
    scalar_t& outA0, scalar_t& outA1, scalar_t& outA2,
    scalar_t& outB0, scalar_t& outB1, scalar_t& outB2)
{
    ScalarAddReducer rA0{0}, rA1{0}, rA2{0}, rB0{0}, rB1{0}, rB2{0};
    parallel_for (size_t j = 0; j < n; j++) {
        rA0 = rA0 + a0[j];
        rA1 = rA1 + a1[j];
        rA2 = rA2 + a2[j];
        rB0 = rB0 + b0[j];
        rB1 = rB1 + b1[j];
        rB2 = rB2 + b2[j];
    }
    outA0 = rA0; outA1 = rA1; outA2 = rA2;
    outB0 = rB0; outB1 = rB1; outB2 = rB2;
}

// Batched reduction - 12 reducers in one loop (simulates 4 instances fused)
void reduce_batched_4(
    const scalar_t** arrays,  // 12 arrays
    size_t n,
    scalar_t* outputs)        // 12 outputs
{
    ScalarAddReducer r0{0}, r1{0}, r2{0}, r3{0}, r4{0}, r5{0};
    ScalarAddReducer r6{0}, r7{0}, r8{0}, r9{0}, r10{0}, r11{0};
    parallel_for (size_t j = 0; j < n; j++) {
        r0 = r0 + arrays[0][j];
        r1 = r1 + arrays[1][j];
        r2 = r2 + arrays[2][j];
        r3 = r3 + arrays[3][j];
        r4 = r4 + arrays[4][j];
        r5 = r5 + arrays[5][j];
        r6 = r6 + arrays[6][j];
        r7 = r7 + arrays[7][j];
        r8 = r8 + arrays[8][j];
        r9 = r9 + arrays[9][j];
        r10 = r10 + arrays[10][j];
        r11 = r11 + arrays[11][j];
    }
    outputs[0] = r0; outputs[1] = r1; outputs[2] = r2; outputs[3] = r3;
    outputs[4] = r4; outputs[5] = r5; outputs[6] = r6; outputs[7] = r7;
    outputs[8] = r8; outputs[9] = r9; outputs[10] = r10; outputs[11] = r11;
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    size_t n = 1ULL << log_size;
    
    // Allocate 12 arrays for the batched_4 test
    std::vector<std::vector<scalar_t>> data(12);
    std::vector<const scalar_t*> ptrs(12);
    for (int i = 0; i < 12; i++) {
        data[i].resize(n);
        scalar_t::rand_host_many(data[i].data(), n);
        ptrs[i] = data[i].data();
    }
    
    scalar_t outputs[12];
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        reduce_batched_4(ptrs.data(), n, outputs);
    }
    
    ctimer_t t;
    
    // Test batched_4 (12 reducers)
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        reduce_batched_4(ptrs.data(), n, outputs);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    double batched4_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
    // Test 4x separate instances (4 calls to 3-reducer function)
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        scalar_t o0, o1, o2;
        reduce_instance(data[0].data(), data[1].data(), data[2].data(), n, o0, o1, o2);
        reduce_instance(data[3].data(), data[4].data(), data[5].data(), n, o0, o1, o2);
        reduce_instance(data[6].data(), data[7].data(), data[8].data(), n, o0, o1, o2);
        reduce_instance(data[9].data(), data[10].data(), data[11].data(), n, o0, o1, o2);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    double separate_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
#if defined(ABLATION_NO_FUSION)
    std::cout << "No Fusion - Batched 12 reducers," << log_size << "," << batched4_ms << std::endl;
    std::cout << "No Fusion - 4x Separate 3 reducers," << log_size << "," << separate_ms << std::endl;
#else
    std::cout << "Fused - Batched 12 reducers," << log_size << "," << batched4_ms << std::endl;
    std::cout << "Fused - 4x Separate 3 reducers," << log_size << "," << separate_ms << std::endl;
#endif
    
    // Prevent optimization
    volatile scalar_t sink = outputs[0];
    (void)sink;
    
    return 0;
}
