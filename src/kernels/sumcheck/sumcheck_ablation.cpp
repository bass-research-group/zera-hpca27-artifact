// Sumcheck ablation benchmark
// Compile with different flags to select mode:
//   Default:                    Zera (hierarchical reduction + multi-reducer fusion)
//   --cuabi-naive-atomics:      Naive atomics (no hierarchical reduction)
//   --cuabi-dont-fuse-reducers: No reducer fusion (separate reduction trees)
//   -DABLATION_TAPIR:           Tapir (CPU multithreaded)

#define FIELD_ID BN254
#define NDEBUG
#include "icicle/program/returning_value_program.h"
#include "icicle/hash/blake3.h"
#include "icicle/sumcheck/sumcheck.h"
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <cstdlib>
#include "icicle/sumcheck/sumcheck_transcript.h"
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

void bound_top_var(scalar_t* evals, int size, const scalar_t &r) {
    const size_t half = size / 2;
    tapir_deferred_sync parallel_for (size_t i = 0; i < half; i++) {
        evals[i] = evals[i] + r * (evals[i + half] - evals[i]);
    }
}

auto prove_sumcheck(SumcheckTranscript<scalar_t> &pt, scalar_t* a, int log_mle_poly_size, scalar_t claim, SumcheckProof<scalar_t>& proof)
    -> std::vector<scalar_t> {
    proof.init(log_mle_poly_size, 1);

    std::vector<scalar_t> rs;
    size_t half = 1 << (log_mle_poly_size - 1);
    int remaining_log_poly_size = log_mle_poly_size;

    for (size_t round = 0; round < log_mle_poly_size; round++, half /= 2) {
        std::vector<scalar_t>& round_poly = proof.get_round_polynomial(round);

        ScalarAddReducer p0{0}, p1{0};

        parallel_for (size_t j = 0; j < half; j++) {
            p0 = p0 + a[j];
            p1 = p1 + a[j + half];
        }

        round_poly[0] = p0;
        round_poly[1] = p1;
        scalar_t r = pt.get_alpha(round_poly);
        rs.emplace_back(r);

        const auto r_ = std::make_unique<const scalar_t>(r);
        int size = 1 << remaining_log_poly_size;
        bound_top_var(a, size, *r_);
        remaining_log_poly_size--;
        sync_current_stream();

        claim = p0 + (p1 - p0) * r;
    }

    return rs;
}

double run_benchmark_once(int log_mle_poly_size) {
    int mle_poly_size = 1 << log_mle_poly_size;

    std::vector<scalar_t> mle_polynomial(mle_poly_size);
    scalar_t::rand_host_many(mle_polynomial.data(), mle_poly_size);

    scalar_t claimed_sum = scalar_t::zero();
    for (int i = 0; i < mle_poly_size; i++) {
        claimed_sum = claimed_sum + mle_polynomial[i];
    }

    Hash hasher = Blake3::create();
    const char* domain_label = "ingonyama";
    const char* poly_label = "poly_label";
    const char* challenge_label = "icicle";
    scalar_t seed = scalar_t::from(18);
    bool little_endian = true;

    SumcheckTranscriptConfig<scalar_t> prover_transcript_config(
        hasher, domain_label, poly_label, challenge_label, seed, little_endian);
    
    SumcheckTranscript<scalar_t> sumcheck_transcript(
        claimed_sum, log_mle_poly_size, 1, std::move(prover_transcript_config));
    
    SumcheckProof<scalar_t> sumcheck_proof;

    ctimer_t t;
    ctimer_start(&t);
    prove_sumcheck(sumcheck_transcript, mle_polynomial.data(), log_mle_poly_size, claimed_sum, sumcheck_proof);
    ctimer_stop(&t);
    ctimer_measure(&t);

    long ns = timespec_nsec(t.elapsed);
    return ns / 1000000.0;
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
    
    // CSV output: mode,log_size,time_ms
    std::cout << MODE_NAME << "," << log_size << "," << avg_ms << std::endl;
}

int main(int argc, char* argv[]) {
    icicle_load_backend_from_env_or_default();

    Device device_cpu = {"CPU", 0};
    Device device_gpu = {"CUDA", 0};
    bool cuda_ok = (icicle_is_device_available("CUDA") == eIcicleError::SUCCESS);
    
#if defined(ABLATION_TAPIR)
    icicle_set_device(device_cpu);
#else
    if (!cuda_ok) {
        std::cerr << "CUDA not available" << std::endl;
        return 1;
    }
    icicle_set_device(device_gpu);
#endif

    int log_size = 20;
    int trials = 10;
    
    if (argc >= 2) log_size = std::atoi(argv[1]);
    if (argc >= 3) trials = std::atoi(argv[2]);

    run_benchmark(log_size, trials);
    return 0;
}
