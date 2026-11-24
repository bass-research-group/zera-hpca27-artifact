// Cubic sumcheck ablation - 3 reducers per loop (better for fusion test)
#define FIELD_ID BN254
#define NDEBUG
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <cstdlib>
#include <vector>
#include <memory>
#include <ctimer.h>

#ifdef DEFERRED_SYNC_ENABLED
#define sync_current_stream() __kitcuda_sync_current_stream()
#define tapir_deferred_sync [[tapir::deferred_sync]]
#else
#define sync_current_stream()
#define tapir_deferred_sync
#endif

#if defined(ABLATION_TAPIR)
    #define parallel_for cilk_for
    #define MODE_NAME "Tapir (CPU parallel)"
#else
    #define parallel_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for
    #if defined(ABLATION_NAIVE_ATOMICS)
        #define MODE_NAME "Naive Atomics"
    #elif defined(ABLATION_NO_FUSION)
        #define MODE_NAME "No Reducer Fusion"
    #else
        #define MODE_NAME "Zera (hierarchical + fused)"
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

using ScalarAddReducer = scalar_t cilk_reducer(zero_scalar, add_scalar);

// Compute products for cubic interpolation points
void compute_products(
    const scalar_t* a, const scalar_t* b, const scalar_t* c,
    size_t half,
    scalar_t* t0, scalar_t* t2, scalar_t* t3)
{
    tapir_deferred_sync parallel_for (size_t j = 0; j < half; j++) {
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

// Sum products with 3 reducers - this is where fusion matters!
void sum_products(
    const scalar_t* t0, const scalar_t* t2, const scalar_t* t3,
    size_t n,
    scalar_t& out_p0, scalar_t& out_p2, scalar_t& out_p3)
{
    ScalarAddReducer lp0{0}, lp2{0}, lp3{0};
    parallel_for (size_t j = 0; j < n; j++) {
        lp0 = lp0 + t0[j];
        lp2 = lp2 + t2[j];
        lp3 = lp3 + t3[j];
    }
    out_p0 = lp0;
    out_p2 = lp2;
    out_p3 = lp3;
}

void bound_top_var(scalar_t* evals, size_t half, const scalar_t& r) {
    tapir_deferred_sync parallel_for (size_t i = 0; i < half; i++) {
        evals[i] = evals[i] + r * (evals[i + half] - evals[i]);
    }
}

double run_benchmark_once(int log_size) {
    size_t n = 1ULL << log_size;
    size_t half = n / 2;
    
    // Allocate polynomials
    std::vector<scalar_t> a(n), b(n), c(n);
    std::vector<scalar_t> t0(half), t2(half), t3(half);
    
    scalar_t::rand_host_many(a.data(), n);
    scalar_t::rand_host_many(b.data(), n);
    scalar_t::rand_host_many(c.data(), n);
    
    scalar_t p0, p2, p3;
    scalar_t r = scalar_t::from(42);
    
    ctimer_t t;
    ctimer_start(&t);
    
    // Simulate one round of cubic sumcheck
    for (int round = 0; round < log_size; round++) {
        compute_products(a.data(), b.data(), c.data(), half, t0.data(), t2.data(), t3.data());
        sync_current_stream();
        
        // This is the key reduction with 3 fused reducers
        sum_products(t0.data(), t2.data(), t3.data(), half, p0, p2, p3);
        sync_current_stream();
        
        // Bind
        bound_top_var(a.data(), half, r);
        bound_top_var(b.data(), half, r);
        bound_top_var(c.data(), half, r);
        sync_current_stream();
        
        half /= 2;
    }
    
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    // Prevent optimization
    volatile scalar_t sink = p0 + p2 + p3;
    (void)sink;
    
    return timespec_nsec(t.elapsed) / 1000000.0;
}

void run_benchmark(int log_size, int trials) {
    // Warmup
    for (int i = 0; i < 3; i++) {
        run_benchmark_once(log_size);
    }

    double total_time = 0;
    for (int i = 0; i < trials; i++) {
        total_time += run_benchmark_once(log_size);
    }
    double avg_ms = total_time / trials;
    
    std::cout << MODE_NAME << "," << log_size << "," << avg_ms << std::endl;
}

int main(int argc, char* argv[]) {
    int log_size = 18;
    int trials = 10;
    
    if (argc >= 2) log_size = std::atoi(argv[1]);
    if (argc >= 3) trials = std::atoi(argv[2]);

    run_benchmark(log_size, trials);
    return 0;
}
