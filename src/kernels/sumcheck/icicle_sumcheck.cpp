#define FIELD_ID BLS12_381
#define NDEBUG

#include "icicle/program/returning_value_program.h"
#include "icicle/hash/blake3.h"
#include "icicle/sumcheck/sumcheck.h"
#include "icicle/curves/params/bls12_381.h"
#include <fstream>
#include <iostream>
#include <vector>
#include <ctimer.h>

using namespace bls12_381;

std::pair<double, double> run_benchmark_once(int log_mle_poly_size, bool inputs_on_device) {
    int mle_poly_size = 1 << log_mle_poly_size;
    int nof_mle_poly = 4;

    std::vector<scalar_t*> mle_polynomials(nof_mle_poly);
    for (int poly_i = 0; poly_i < nof_mle_poly; poly_i++) {
        mle_polynomials[poly_i] = new scalar_t[mle_poly_size];
        scalar_t::rand_host_many(mle_polynomials[poly_i], mle_poly_size);
    }

    std::vector<scalar_t*> device_mle_polynomials;
    std::vector<scalar_t*> proof_views = mle_polynomials;
    if (inputs_on_device) {
        device_mle_polynomials.resize(nof_mle_poly);
        for (int poly_i = 0; poly_i < nof_mle_poly; poly_i++) {
            icicle_malloc((void**)&device_mle_polynomials[poly_i], sizeof(scalar_t) * mle_poly_size);
            icicle_copy(device_mle_polynomials[poly_i], mle_polynomials[poly_i],
                        sizeof(scalar_t) * mle_poly_size);
        }
        proof_views = device_mle_polynomials;
    }

    scalar_t claimed_sum = scalar_t::zero();
    for (int element_i = 0; element_i < mle_poly_size; element_i++) {
        const scalar_t a = mle_polynomials[0][element_i];
        const scalar_t b = mle_polynomials[1][element_i];
        const scalar_t c = mle_polynomials[2][element_i];
        const scalar_t eq = mle_polynomials[3][element_i];
        claimed_sum = claimed_sum + (a * b - c) * eq;
    }

    Hash hasher = Blake3::create();
    const char* domain_label = "ingonyama";
    const char* poly_label = "poly_label";
    const char* challenge_label = "icicle";
    scalar_t seed = scalar_t::from(18);
    bool little_endian = true;

    auto prover_sumcheck = create_sumcheck<scalar_t>();
    CombineFunction<scalar_t> combine_func(EQ_X_AB_MINUS_C);

    SumcheckConfig sumcheck_config;
    sumcheck_config.are_inputs_on_device = inputs_on_device;

    SumcheckProof<scalar_t> sumcheck_proof;

    SumcheckTranscriptConfig<scalar_t> prover_transcript_config(
        hasher, domain_label, poly_label, challenge_label, seed, little_endian);

    ctimer_t t;
    ctimer_start(&t);
    prover_sumcheck.get_proof(proof_views, mle_poly_size, claimed_sum, combine_func,
                              std::move(prover_transcript_config), sumcheck_config,
                              sumcheck_proof);
    ctimer_stop(&t);
    ctimer_measure(&t);

    long ns = timespec_nsec(t.elapsed);
    double prover_time = ns / 1000000.0;

    auto verifier_sumcheck = create_sumcheck<scalar_t>();
    bool verification_pass = false;

    SumcheckTranscriptConfig<scalar_t> verifier_transcript_config(
        hasher, domain_label, poly_label, challenge_label, seed, little_endian);

    ctimer_start(&t);
    verifier_sumcheck.verify(sumcheck_proof, claimed_sum, std::move(verifier_transcript_config),
                             verification_pass);
    ctimer_stop(&t);
    ctimer_measure(&t);

    ns = timespec_nsec(t.elapsed);
    double verifier_time = ns / 1000000.0;

    if (!verification_pass) {
        std::cout << "ERROR: Verification mismatch" << std::endl;
    }

    if (inputs_on_device) {
        for (int poly_i = 0; poly_i < nof_mle_poly; poly_i++)
            icicle_free(device_mle_polynomials[poly_i]);
    }
    for (int poly_i = 0; poly_i < nof_mle_poly; poly_i++)
        delete[] mle_polynomials[poly_i];

    return {prover_time, verifier_time};
}

double benchmark_avg_prover_ms(int log_mle_poly_size, int trials, bool inputs_on_device) {
    for (int i = 0; i < 3; i++)
        run_benchmark_once(log_mle_poly_size, inputs_on_device);
    double prover_tot = 0;
    for (int i = 0; i < trials; i++) {
        auto [prover_time, verifier_time] = run_benchmark_once(log_mle_poly_size, inputs_on_device);
        (void)verifier_time;
        prover_tot += prover_time;
    }
    double avg = prover_tot / trials;
    std::cout << "log_n=" << log_mle_poly_size << " inputs_on_device=" << inputs_on_device
              << " prover_avg_ms=" << avg << std::endl;
    return avg;
}

int main(int argc, char* argv[]) {
    icicle_load_backend_from_env_or_default();

    Device device_cpu = {"CPU", 0};
    Device device_gpu = {"CUDA", 0};
    bool cuda_ok = (icicle_is_device_available("CUDA") == eIcicleError::SUCCESS);

    int sizes[] = {18, 19, 20, 21};
    const int n_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    int trials = 3;

    const char* csv_path = "../chengyuan_bench/data/icicle_sumcheck_hyrax.csv";
    if (argc > 1)
        csv_path = argv[1];

    std::vector<double> prover_gpu_s(n_sizes);

    if (!cuda_ok) {
        std::cerr << "CUDA not available\n";
        return 1;
    }
    icicle_set_device(device_gpu);
    for (int i = 0; i < n_sizes; i++)
        prover_gpu_s[i] = benchmark_avg_prover_ms(sizes[i], trials, true) / 1000.0;

    std::ofstream csv(csv_path);
    if (!csv) {
        std::cerr << "Could not open " << csv_path << " for write\n";
        return 1;
    }
    csv << "n,hyrax-icicle-gpu\n";
    for (int i = 0; i < n_sizes; i++)
        csv << sizes[i] << "," << prover_gpu_s[i] << "\n";
    csv.close();
    std::cout << "\nWrote " << csv_path << " (ICICLE sumcheck prover time, seconds)\n";

    return 0;
}
