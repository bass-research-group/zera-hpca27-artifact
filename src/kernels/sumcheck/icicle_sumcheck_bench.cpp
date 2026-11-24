#define FIELD_ID BN254
#define NDEBUG

#include "icicle/program/returning_value_program.h"
#include "icicle/hash/blake3.h"
#include "icicle/sumcheck/sumcheck.h"
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>
#include <ctimer.h>

using namespace bn254;

double run_benchmark(int log_size, int trials) {
    int n = 1 << log_size;
    int nof_mle_poly = 4;  // eq, A, B, C for eq*(A*B-C)

    // Allocate on host
    std::vector<scalar_t*> mle_polynomials(nof_mle_poly);
    for (int i = 0; i < nof_mle_poly; i++) {
        mle_polynomials[i] = new scalar_t[n];
        scalar_t::rand_host_many(mle_polynomials[i], n);
    }

    // Copy to device
    std::vector<scalar_t*> device_polys(nof_mle_poly);
    for (int i = 0; i < nof_mle_poly; i++) {
        icicle_malloc((void**)&device_polys[i], sizeof(scalar_t) * n);
        icicle_copy(device_polys[i], mle_polynomials[i], sizeof(scalar_t) * n);
    }

    // Compute claimed sum: sum of eq[i] * (a[i]*b[i] - c[i])
    scalar_t claimed_sum = scalar_t::zero();
    for (int i = 0; i < n; i++) {
        const scalar_t a = mle_polynomials[0][i];
        const scalar_t b = mle_polynomials[1][i];
        const scalar_t c = mle_polynomials[2][i];
        const scalar_t eq = mle_polynomials[3][i];
        claimed_sum = claimed_sum + (a * b - c) * eq;
    }

    // Setup sumcheck
    auto sumcheck = create_sumcheck<scalar_t>();
    CombineFunction<scalar_t> combine_func(EQ_X_AB_MINUS_C);
    
    SumcheckConfig config;
    config.are_inputs_on_device = true;

    Hash hasher = Blake3::create();
    
    // Warmup
    for (int i = 0; i < 3; i++) {
        SumcheckProof<scalar_t> proof;
        SumcheckTranscriptConfig<scalar_t> tx_config(
            hasher, "domain", "poly", "challenge", scalar_t::from(42), true);
        sumcheck.get_proof(device_polys, n, claimed_sum, combine_func,
                          std::move(tx_config), config, proof);
    }

    // Benchmark
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        SumcheckProof<scalar_t> proof;
        SumcheckTranscriptConfig<scalar_t> tx_config(
            hasher, "domain", "poly", "challenge", scalar_t::from(42), true);
        sumcheck.get_proof(device_polys, n, claimed_sum, combine_func,
                          std::move(tx_config), config, proof);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);

    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;

    // Cleanup
    for (int i = 0; i < nof_mle_poly; i++) {
        icicle_free(device_polys[i]);
        delete[] mle_polynomials[i];
    }

    return avg_ms;
}

int main(int argc, char* argv[]) {
    int log_size = argc >= 2 ? std::atoi(argv[1]) : 20;
    int trials = argc >= 3 ? std::atoi(argv[2]) : 50;

    icicle_load_backend_from_env_or_default();
    
    if (icicle_is_device_available("CUDA") != eIcicleError::SUCCESS) {
        std::cerr << "CUDA not available" << std::endl;
        return 1;
    }
    
    icicle_set_device({"CUDA", 0});
    
    double avg_ms = run_benchmark(log_size, trials);
    std::cout << "ICICLE GPU," << log_size << "," << avg_ms << std::endl;

    return 0;
}
