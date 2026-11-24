#ifdef ZERA_FIELD_BLS12_381
#define FIELD_ID BLS12_381
#else
#define FIELD_ID BN254
#endif
#define NDEBUG
#include "icicle/program/returning_value_program.h"
#include "icicle/hash/blake3.h"
#include "icicle/sumcheck/sumcheck.h"
#ifdef ZERA_FIELD_BLS12_381
#include "icicle/curves/params/bls12_381.h"
#else
#include "icicle/curves/params/bn254.h"
#endif
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#include "icicle/sumcheck/sumcheck_transcript.h"
#include <ctimer.h>

#ifdef DEFERRED_SYNC_ENABLED
#define sync_current_stream() __kitcuda_sync_current_stream()
#define tapir_deferred_sync [[tapir::deferred_sync]]
#else
#define sync_current_stream()
#define tapir_deferred_sync
#endif

#ifdef ZERA_SERIAL
#define cilk_gpu_for for
#elif defined(ZERA_CPU)
#define cilk_gpu_for cilk_for
#else
#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for
#endif

#ifdef ZERA_FIELD_BLS12_381
using namespace bls12_381;
#else
using namespace bn254;  // paper configuration
#endif

static inline void zero_scalar(void *view) {
    *reinterpret_cast<scalar_t *>(view) = scalar_t::zero();
}

static inline void add_scalar(void *left, void *right) {
    auto *lhs = reinterpret_cast<scalar_t *>(left);
    auto *rhs = reinterpret_cast<scalar_t *>(right);
    *lhs = *lhs + *rhs;
}

using ScalarAddReducer = scalar_t cilk_reducer(zero_scalar, add_scalar);

auto cubic_interpolate(const scalar_t &p0, const scalar_t &p1, const scalar_t &p2,
                       const scalar_t &p3, const scalar_t &x) -> scalar_t {
    scalar_t half = scalar_t{2}.inverse();
    scalar_t sixth = scalar_t{6}.inverse();
    const scalar_t d = p0;
    const scalar_t a = sixth * (p1 + p1 + p1 - p2 - p2 - p2 + p3 - p0);
    const scalar_t b =
        half * (p0 + p0 - p1 - p1 - p1 - p1 - p1 + p2 + p2 + p2 + p2 - p3);
    const scalar_t c = p1 - d - a - b;
    return d + x * (c + x * (b + x * a));
}


void compute_products(
    const scalar_t* a, const scalar_t* b, const scalar_t* c,
    size_t half,
    scalar_t* t0, scalar_t* t2, scalar_t* t3)
{
    tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < half; j++) {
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

void sum_products(
    const scalar_t* t0, const scalar_t* t2, const scalar_t* t3,
    size_t n,
    scalar_t& out_p0, scalar_t& out_p2, scalar_t& out_p3)
{
    ScalarAddReducer lp0{0}, lp2{0}, lp3{0};
    cilk_gpu_for (size_t j = 0; j < n; j++) {
        lp0 = lp0 + t0[j];
        lp2 = lp2 + t2[j];
        lp3 = lp3 + t3[j];
    }
    out_p0 = lp0;
    out_p2 = lp2;
    out_p3 = lp3;
}

void bound_all(scalar_t** polys, size_t n_polys, size_t half, const scalar_t& r) {
    const size_t total = n_polys * half;
    tapir_deferred_sync cilk_gpu_for (size_t idx = 0; idx < total; idx++) {
        const size_t p = idx / half;
        const size_t j = idx - p * half;
        scalar_t* evals = polys[p];
        evals[j] = evals[j] + r * (evals[j + half] - evals[j]);
    }
}

auto prove_sumcheck_cubic_batched(
    SumcheckTranscript<scalar_t> &pt, scalar_t claim,
    scalar_t** a_par, scalar_t** b_par,
    scalar_t* c_par, scalar_t** a_seq,
    scalar_t** b_seq, scalar_t** c_seq,
    size_t log_n_vars, size_t n_par, size_t n_seq,
    SumcheckProof<scalar_t>& proof) -> std::vector<scalar_t>
{
    const size_t n_inst = n_par + n_seq;
    proof.init(log_n_vars, 3);
    std::vector<scalar_t> rs;
    size_t remaining_poly_size = 1u << log_n_vars;
    const size_t max_half = remaining_poly_size / 2;

    const size_t n_bind_polys = 1 + 2 * n_par + 3 * n_seq;
    std::vector<scalar_t*> bind_polys(n_bind_polys);

    std::vector<scalar_t> tmp0_buf(max_half);
    std::vector<scalar_t> tmp2_buf(max_half);
    std::vector<scalar_t> tmp3_buf(max_half);

    for (size_t round = 0; round < log_n_vars; round++) {
        const size_t half = remaining_poly_size / 2;

        scalar_t p0 = scalar_t::zero(), p2 = scalar_t::zero(), p3 = scalar_t::zero();

        for (size_t inst = 0; inst < n_inst; inst++) {
            const scalar_t* a = (inst < n_par ? a_par[inst] : a_seq[inst - n_par]);
            const scalar_t* b = (inst < n_par ? b_par[inst] : b_seq[inst - n_par]);
            const scalar_t* c = (inst < n_par ? c_par : c_seq[inst - n_par]);

            compute_products(a, b, c, half,
                tmp0_buf.data(), tmp2_buf.data(), tmp3_buf.data());

            scalar_t lp0, lp2, lp3;
            sum_products(tmp0_buf.data(), tmp2_buf.data(), tmp3_buf.data(),
                half, lp0, lp2, lp3);

            p0 = p0 + lp0;
            p2 = p2 + lp2;
            p3 = p3 + lp3;
        }

        const scalar_t p1 = claim - p0;

        std::vector<scalar_t>& round_poly = proof.get_round_polynomial(round);
        round_poly[0] = p0;
        round_poly[1] = p1;
        round_poly[2] = p2;
        round_poly[3] = p3;
        const scalar_t r = pt.get_alpha(round_poly);
        rs.emplace_back(r);

        const auto r_ = std::make_unique<const scalar_t>(r);

        size_t bp = 0;
        bind_polys[bp++] = c_par;
        for (size_t i = 0; i < n_par; i++) {
            bind_polys[bp++] = a_par[i];
            bind_polys[bp++] = b_par[i];
        }
        for (size_t i = 0; i < n_seq; i++) {
            bind_polys[bp++] = a_seq[i];
            bind_polys[bp++] = b_seq[i];
            bind_polys[bp++] = c_seq[i];
        }

        bound_all(bind_polys.data(), n_bind_polys, half, *r_);

        remaining_poly_size /= 2;
        sync_current_stream();
        claim = cubic_interpolate(p0, p1, p2, p3, r);
    }
    return rs;
}

double run_benchmark_once(int log_mle_poly_size) {
    int mle_poly_size = 1 << log_mle_poly_size;
    size_t n_par = 1;
    size_t n_seq = 1;

    std::vector<std::vector<scalar_t>> a_par(n_par, std::vector<scalar_t>(mle_poly_size));
    std::vector<std::vector<scalar_t>> b_par(n_par, std::vector<scalar_t>(mle_poly_size));
    std::vector<std::vector<scalar_t>> a_seq(n_seq, std::vector<scalar_t>(mle_poly_size));
    std::vector<std::vector<scalar_t>> b_seq(n_seq, std::vector<scalar_t>(mle_poly_size));
    std::vector<std::vector<scalar_t>> c_seq(n_seq, std::vector<scalar_t>(mle_poly_size));
    std::vector<scalar_t> c_par(mle_poly_size);
    std::vector<scalar_t> coeffs(n_par + n_seq);

    for (size_t i = 0; i < n_par; i++) {
        scalar_t::rand_host_many(a_par[i].data(), mle_poly_size);
        scalar_t::rand_host_many(b_par[i].data(), mle_poly_size);
    }
    scalar_t::rand_host_many(c_par.data(), mle_poly_size);
    for (size_t i = 0; i < n_seq; i++) {
        scalar_t::rand_host_many(a_seq[i].data(), mle_poly_size);
        scalar_t::rand_host_many(b_seq[i].data(), mle_poly_size);
        scalar_t::rand_host_many(c_seq[i].data(), mle_poly_size);
    }
    scalar_t::rand_host_many(coeffs.data(), n_par + n_seq);

    for (size_t i = 0; i < n_par; i++)
        for (int x = 0; x < mle_poly_size; x++)
            a_par[i][x] = coeffs[i] * a_par[i][x];
    for (size_t i = 0; i < n_seq; i++)
        for (int x = 0; x < mle_poly_size; x++)
            a_seq[i][x] = coeffs[n_par + i] * a_seq[i][x];

    scalar_t claimed_sum = scalar_t::zero();
    for (size_t i = 0; i < n_par; i++)
        for (int x = 0; x < mle_poly_size; x++)
            claimed_sum = claimed_sum + a_par[i][x] * b_par[i][x] * c_par[x];
    for (size_t i = 0; i < n_seq; i++)
        for (int x = 0; x < mle_poly_size; x++)
            claimed_sum = claimed_sum + a_seq[i][x] * b_seq[i][x] * c_seq[i][x];

    Hash hasher = Blake3::create();
    const char* domain_label = "ingonyama";
    const char* poly_label = "poly_label";
    const char* challenge_label = "icicle";
    scalar_t seed = scalar_t::from(18);
    bool little_endian = true;

    SumcheckTranscriptConfig<scalar_t> prover_transcript_config(
        hasher, domain_label, poly_label, challenge_label, seed, little_endian);

    SumcheckTranscript<scalar_t> sumcheck_transcript(
        claimed_sum, log_mle_poly_size, 3, std::move(prover_transcript_config));

    SumcheckProof<scalar_t> sumcheck_proof;

    std::vector<scalar_t*> a_par_ptrs(n_par), b_par_ptrs(n_par);
    std::vector<scalar_t*> a_seq_ptrs(n_seq), b_seq_ptrs(n_seq), c_seq_ptrs(n_seq);
    for (size_t i = 0; i < n_par; i++) {
        a_par_ptrs[i] = a_par[i].data();
        b_par_ptrs[i] = b_par[i].data();
    }
    for (size_t i = 0; i < n_seq; i++) {
        a_seq_ptrs[i] = a_seq[i].data();
        b_seq_ptrs[i] = b_seq[i].data();
        c_seq_ptrs[i] = c_seq[i].data();
    }

    ctimer_t t;
    ctimer_start(&t);
    prove_sumcheck_cubic_batched(
        sumcheck_transcript, claimed_sum,
        a_par_ptrs.data(), b_par_ptrs.data(), c_par.data(),
        a_seq_ptrs.data(), b_seq_ptrs.data(), c_seq_ptrs.data(),
        log_mle_poly_size, n_par, n_seq, sumcheck_proof);
    ctimer_stop(&t);
    ctimer_measure(&t);

    double prover_time = timespec_nsec(t.elapsed) / 1000000.0;

    auto verifier_sumcheck = create_sumcheck<scalar_t>();
    bool verification_pass = false;
    SumcheckTranscriptConfig<scalar_t> verifier_transcript_config(
        hasher, domain_label, poly_label, challenge_label, seed, little_endian);

    verifier_sumcheck.verify(sumcheck_proof, claimed_sum, std::move(verifier_transcript_config),
                             verification_pass);

    if (!verification_pass)
        std::cout << "ERROR: Verification mismatch" << std::endl;

    return prover_time;
}

double benchmark_avg_prover_ms(int log_mle_poly_size, int trials) {
    for (int i = 0; i < 3; i++)
        run_benchmark_once(log_mle_poly_size);

    double total_time = 0;
    for (int i = 0; i < trials; i++)
        total_time += run_benchmark_once(log_mle_poly_size);

    double avg = total_time / trials;
    std::cout << "log_n=" << log_mle_poly_size
              << " prover_avg_ms=" << avg << std::endl;
    return avg;
}

int main(int argc, char* argv[]) {
    icicle_load_backend_from_env_or_default();

    Device device_cpu = {"CPU", 0};
    Device device_gpu = {"CUDA", 0};
    bool cuda_ok = (icicle_is_device_available("CUDA") == eIcicleError::SUCCESS);
    if (!cuda_ok)
        std::cout << "CUDA not available, using CPU only" << std::endl;

    // Usage: zera_sumcheck [out.csv] [log_size ...]   (default sizes 18..21)
    std::vector<int> sizes = {18, 19, 20, 21};
    if (argc > 2) { sizes.clear(); for (int a = 2; a < argc; a++) sizes.push_back(std::atoi(argv[a])); }
    const int n_sizes = (int)sizes.size();
    int trials = 3;

#ifdef ZERA_SERIAL
    const char* default_csv = "../chengyuan_bench/data/zera_sumcheck_serial_spartan.csv";
    const char* col_name = "spartan-zera-serial";
#elif defined(ZERA_CPU)
    const char* default_csv = "../chengyuan_bench/data/zera_sumcheck_cpu_spartan.csv";
    const char* col_name = "spartan-zera-cpu";
#else
    const char* default_csv = "../chengyuan_bench/data/zera_sumcheck_spartan.csv";
    const char* col_name = "spartan-zera-gpu";
#endif
    const char* csv_path = (argc > 1) ? argv[1] : default_csv;

    icicle_set_device(cuda_ok ? device_gpu : device_cpu);

    std::vector<double> prover_s(n_sizes);
    for (int i = 0; i < n_sizes; i++)
        prover_s[i] = benchmark_avg_prover_ms(sizes[i], trials) / 1000.0;

    std::ofstream csv(csv_path);
    if (!csv) {
        std::cerr << "Could not open " << csv_path << " for write\n";
        return 1;
    }
    csv << "n," << col_name << "\n";
    for (int i = 0; i < n_sizes; i++)
        csv << sizes[i] << "," << prover_s[i] << "\n";
    csv.close();

    std::cout << "\nWrote " << csv_path
              << " (Zera batched cubic sumcheck prover time, seconds)\n";
    return 0;
}
