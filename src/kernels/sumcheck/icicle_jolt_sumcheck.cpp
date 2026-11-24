// Jolt-style Cubic Sumcheck using ICICLE GPU
// Combining function: eq * (a*b - c)
#include "icicle/runtime.h"
#include "icicle/sumcheck/sumcheck.h"
#include "icicle/program/returning_value_program.h"
#include "icicle/hash/blake3.h"
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <chrono>

using namespace bn254;
using namespace icicle;

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;
    
    size_t n = 1ULL << log_size;
    
    // Initialize ICICLE with CUDA backend
    icicle_set_device({"CUDA", 0});
    
    // Allocate polynomials (eq, A, B, C for eq*(A*B-C))
    std::vector<scalar_t> poly_eq(n), poly_a(n), poly_b(n), poly_c(n);
    
    // Random initialization
    scalar_t::rand_host_many(poly_eq.data(), n);
    scalar_t::rand_host_many(poly_a.data(), n);
    scalar_t::rand_host_many(poly_b.data(), n);
    scalar_t::rand_host_many(poly_c.data(), n);
    
    // Compute the claimed sum: sum over all i of eq[i] * (a[i]*b[i] - c[i])
    scalar_t claimed_sum = scalar_t::zero();
    for (size_t i = 0; i < n; i++) {
        claimed_sum = claimed_sum + poly_eq[i] * (poly_a[i] * poly_b[i] - poly_c[i]);
    }
    
    // Create sumcheck instance
    auto sumcheck = create_sumcheck<scalar_t>();
    
    // Use predefined EQ_X_AB_MINUS_C combining function: eq * (a*b - c)
    CombineFunction<scalar_t> combine_func(PreDefinedPrograms::EQ_X_AB_MINUS_C);
    
    // Setup transcript config with Blake3
    auto hasher = Blake3::create(0);
    SumcheckTranscriptConfig<scalar_t> transcript_config(
        std::move(hasher),
        "jolt_cubic_sumcheck",
        0,
        scalar_t::zero()
    );
    
    // Sumcheck config
    SumcheckConfig config;
    config.batch_size = 1;
    
    // MLE polynomials: order is [eq, A, B, C] for eq*(A*B-C)
    std::vector<scalar_t*> mle_polys = {poly_eq.data(), poly_a.data(), poly_b.data(), poly_c.data()};
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        SumcheckProof<scalar_t> proof;
        auto tx_config = SumcheckTranscriptConfig<scalar_t>(
            Blake3::create(0), "warmup", 0, scalar_t::zero());
        sumcheck.get_proof(mle_polys, n, claimed_sum, combine_func, 
                          std::move(tx_config), config, proof);
    }
    
    // Benchmark
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < trials; i++) {
        SumcheckProof<scalar_t> proof;
        auto tx_config = SumcheckTranscriptConfig<scalar_t>(
            Blake3::create(0), "bench", 0, scalar_t::zero());
        sumcheck.get_proof(mle_polys, n, claimed_sum, combine_func,
                          std::move(tx_config), config, proof);
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double avg_ms = total_ms / trials;
    
    std::cout << "ICICLE GPU," << log_size << "," << avg_ms << std::endl;
    
    return 0;
}
