// Fusion ablation benchmark - many reducers to show fusion benefit clearly
#include "icicle/curves/params/bn254.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <ctimer.h>
#include <zera.h>

#define NUM_REDUCERS 16

#if defined(ABLATION_TAPIR)
    #define reduce_for parallel_for
    #define MODE_NAME "Tapir (CPU)"
#else
    #define reduce_for [[zera::target("gpu"), zera::grain_size(1)]] parallel_for
    #if defined(ABLATION_NAIVE_ATOMICS)
        #define MODE_NAME "Naive Atomics"
    #elif defined(ABLATION_NO_FUSION)
        #define MODE_NAME "No Fusion"
    #else
        #define MODE_NAME "Fused"
    #endif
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

using ScalarAddReducer = scalar_t par_reducer(zero_scalar, add_scalar);

// Reduction with 16 reducers - this is where fusion should really help
void reduce_16(
    const scalar_t* const* arrays,
    size_t n,
    scalar_t* outputs)
{
    ScalarAddReducer r0{0}, r1{0}, r2{0}, r3{0};
    ScalarAddReducer r4{0}, r5{0}, r6{0}, r7{0};
    ScalarAddReducer r8{0}, r9{0}, r10{0}, r11{0};
    ScalarAddReducer r12{0}, r13{0}, r14{0}, r15{0};
    
    reduce_for (size_t j = 0; j < n; j++) {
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
        r12 = r12 + arrays[12][j];
        r13 = r13 + arrays[13][j];
        r14 = r14 + arrays[14][j];
        r15 = r15 + arrays[15][j];
    }
    
    outputs[0] = r0; outputs[1] = r1; outputs[2] = r2; outputs[3] = r3;
    outputs[4] = r4; outputs[5] = r5; outputs[6] = r6; outputs[7] = r7;
    outputs[8] = r8; outputs[9] = r9; outputs[10] = r10; outputs[11] = r11;
    outputs[12] = r12; outputs[13] = r13; outputs[14] = r14; outputs[15] = r15;
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    size_t n = 1ULL << log_size;
    
    // Allocate arrays
    std::vector<std::vector<scalar_t>> data(NUM_REDUCERS);
    std::vector<const scalar_t*> ptrs(NUM_REDUCERS);
    for (int i = 0; i < NUM_REDUCERS; i++) {
        data[i].resize(n);
        scalar_t::rand_host_many(data[i].data(), n);
        ptrs[i] = data[i].data();
    }
    
    scalar_t outputs[NUM_REDUCERS];
    const char *verify_env = std::getenv("ZERA_VERIFY_ONLY");
    if (verify_env && std::strcmp(verify_env, "1") == 0) {
        reduce_16(ptrs.data(), n, outputs);
        for (int i = 0; i < NUM_REDUCERS; ++i) {
            scalar_t expected = scalar_t::zero();
            for (const auto &value : data[i])
                expected = expected + value;
            if (outputs[i] != expected) {
                std::cerr << MODE_NAME << ": reducer " << i << " mismatch\n";
                return 1;
            }
        }
        std::cout << MODE_NAME << ": verified " << NUM_REDUCERS << " reductions\n";
        return 0;
    }
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        reduce_16(ptrs.data(), n, outputs);
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        reduce_16(ptrs.data(), n, outputs);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
    std::cout << MODE_NAME << "," << log_size << "," << avg_ms << std::endl;
    
    // Prevent optimization
    volatile scalar_t sink = outputs[0];
    (void)sink;
    
    return 0;
}
