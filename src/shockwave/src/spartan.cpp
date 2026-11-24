#include "spartan.hpp"

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "compression.hpp"
#include "field.hpp"
#include "ligero.hpp"
#include "spark.hpp"

#ifdef CUDA_ENABLED
auto prove_sumcheck_phase_one_cuda(ProverTranscript &pt,
                                   std::span<const Scalar> tau, DensePoly &Az,
                                   DensePoly &Bz, DensePoly &Cz,
                                   cudaStream_t stream = cudaStreamPerThread)
    -> std::vector<Scalar>;
#endif

auto prove_sumcheck_phase_one(ProverTranscript &pt, std::span<const Scalar> tau,
                              DensePoly &Az, DensePoly &Bz, DensePoly &Cz)
    -> std::vector<Scalar> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return prove_sumcheck_phase_one_cuda(pt, tau, Az, Bz, Cz);
    }
#endif

    NamedRegionTimer _timer{"prove_sumcheck_phase_one"};

    DensePoly eq_tau{EqPoly{tau}.evals()};
    EXPECT(eq_tau.n_vars() == Az.n_vars() && Az.n_vars() == Bz.n_vars() &&
           Bz.n_vars() == Cz.n_vars());
    const size_t n_vars = eq_tau.n_vars();
    std::vector<Scalar> rs;
    size_t half = 1 << (n_vars - 1);
    Scalar claim = Scalar::Consts::ZERO;
    for (size_t round = 0; round < n_vars; round++, half /= 2) {
        ScalarAddReducer p0{0}, p2{0}, p3{0};
        std::span<const Scalar> d = eq_tau.evals();
        std::span<const Scalar> a = Az.evals();
        std::span<const Scalar> b = Bz.evals();
        std::span<const Scalar> c = Cz.evals();
        cilk_gpu_for (size_t j = 0; j < half; j++) {
            p0 += d[j] * (a[j] * b[j] - c[j]); // x_round = 0
            const Scalar a2 = a[j + half] + a[j + half] - a[j],
                         b2 = b[j + half] + b[j + half] - b[j],
                         c2 = c[j + half] + c[j + half] - c[j],
                         d2 = d[j + half] + d[j + half] - d[j];
            p2 += d2 * (a2 * b2 - c2); // x_round = 2
            const Scalar a3 = a2 + a[j + half] - a[j],
                         b3 = b2 + b[j + half] - b[j],
                         c3 = c2 + c[j + half] - c[j],
                         d3 = d2 + d[j + half] - d[j];
            p3 += d3 * (a3 * b3 - c3); // x_round = 3
        }
        const Scalar p1 = claim - p0; // This follows by algebra
        pt.send_commit(
            fmt::format("sumcheck_p1_round_{}", round),
            Scalar::serialize_span(std::vector<Scalar>{p0, p1, p2, p3}));
        auto rng =
            pt.recv_challenge_rng(fmt::format("sumcheck_p1_round_{}", round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);
        const auto r_ = std::make_unique<const Scalar>(r);
        cilk_scope {
            cilk_spawn { eq_tau.bound_top_var(*r_); }
            cilk_spawn { Az.bound_top_var(*r_); }
            cilk_spawn { Bz.bound_top_var(*r_); }
            Cz.bound_top_var(*r_);
        }
        sync_current_stream();
        claim = cubic_interpolate(p0, p1, p2, p3, r);
    }
    return rs;
}

auto verify_sumcheck_phase_one(VerifierTranscript &vt, size_t n_vars)
    -> std::pair<std::vector<Scalar>, Scalar> {
    NamedRegionTimer _timer{"verify_sumcheck_phase_one"};
    std::vector<Scalar> rs;
    Scalar current_claim = Scalar::Consts::ZERO;
    for (size_t round = 0; round < n_vars; round++) {
        const std::vector<Scalar> p = Scalar::deserialize_span(
            vt.recv_commit(fmt::format("sumcheck_p1_round_{}", round)));
        VERIFIER_EXPECT(p[0] + p[1] == current_claim);
        auto rng =
            vt.send_challenge_rng(fmt::format("sumcheck_p1_round_{}", round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);
        current_claim = cubic_interpolate(p[0], p[1], p[2], p[3], r);
    }
    return std::make_pair(rs, current_claim);
}

#ifdef CUDA_ENABLED
auto specialize_on_x_cuda(const R1CS &r1cs, std::span<const Scalar> rx,
                          cudaStream_t stream = cudaStreamPerThread)
    -> std::tuple<DensePoly, DensePoly, DensePoly>;
#endif

auto specialize_on_x(const R1CS &r1cs, std::span<const Scalar> rx)
    -> std::tuple<DensePoly, DensePoly, DensePoly> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return specialize_on_x_cuda(r1cs, rx);
    }
#endif

    NamedRegionTimer _timer{"spartan_specialize_on_x"};

    const std::vector<Scalar> evals_rx = EqPoly{rx}.evals();
    const size_t n_cols = r1cs.A.n_cols;

    std::vector<Scalar> evals_A(n_cols), evals_B(n_cols), evals_C(n_cols);
    const auto accumulate = [&](const SparseMatPoly &mat,
                                std::vector<Scalar> &output) {
#ifdef BN254_ENABLED
        std::fill(output.begin(), output.end(), Scalar::Consts::ZERO);
        std::vector<std::atomic<uint32_t>> lock(n_cols);
        std::span<const SparseMatEntry> entries{mat.entries};
        std::span<Scalar> eval_span{output};
        std::span<std::atomic<uint32_t>> lock_span{lock};
        std::span<const Scalar> evals{evals_rx};

        cilk_gpu_for (size_t i = 0; i < entries.size(); i++) {
            const Scalar prod = entries[i].val * evals[entries[i].row];
            auto &lock = lock_span[entries[i].col];
            uint32_t expected{0};
            while (!lock.compare_exchange_strong(expected, 1,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire))
                ;
            std::atomic_thread_fence(std::memory_order_acquire);
            eval_span[entries[i].col] += prod;
            std::atomic_thread_fence(std::memory_order_release);
            lock = 0;
        }
#else
        std::vector<std::atomic<Scalar>> eval(n_cols);

        // Turn vectors into spans to hand-hold Kitsune from accidentally
        // introducing stack variables.
        std::span<const SparseMatEntry> entries{mat.entries};
        std::span<std::atomic<Scalar>> eval_span{eval};
        std::span<const Scalar> evals{evals_rx};

        cilk_gpu_for (size_t i = 0; i < entries.size(); i++) {
            const Scalar prod = entries[i].val * evals[entries[i].row];
            auto &t = eval_span[entries[i].col];
            // CUDA doesn't support atomic load so fake it with a redundant CAS.
            Scalar acc{0}; // = t.load(std::memory_order_acquire);
            while (!t.compare_exchange_strong(acc, acc + prod,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire))
                ;
        }
        std::span<Scalar> output_span{output};
        cilk_gpu_for (size_t i = 0; i < n_cols; i++) {
            // Fake atomic load with a redundant CAS.
            eval_span[i].compare_exchange_strong(output_span[i],
                                                 output_span[i]);
        }
#endif
    };
    cilk_scope {
        cilk_spawn accumulate(r1cs.A, evals_A);
        cilk_spawn accumulate(r1cs.B, evals_B);
        accumulate(r1cs.C, evals_C);
    }
    return {DensePoly{std::move(evals_A)}, DensePoly{std::move(evals_B)},
            DensePoly{std::move(evals_C)}};
}

#ifdef CUDA_ENABLED
auto prove_sumcheck_phase_two_cuda(ProverTranscript &pt, DensePoly &evals_ABC,
                                   DensePoly &z, const Scalar &claim_,
                                   cudaStream_t stream = cudaStreamPerThread)
    -> std::vector<Scalar>;
#endif

auto prove_sumcheck_phase_two(ProverTranscript &pt, DensePoly &evals_ABC,
                              DensePoly &z, const Scalar &claim_)
    -> std::vector<Scalar> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return prove_sumcheck_phase_two_cuda(pt, evals_ABC, z, claim_);
    }
#endif

    NamedRegionTimer _timer{"prove_sumcheck_phase_two"};

    EXPECT(evals_ABC.n_vars() == z.n_vars());
    const size_t n_vars = evals_ABC.n_vars();
    std::vector<Scalar> rs;
    size_t half = 1 << (n_vars - 1);
    Scalar claim = claim_;
    for (size_t round = 0; round < n_vars; round++, half /= 2) {
        ScalarAddReducer p0{0}, p2{0};
        std::span<const Scalar> a = evals_ABC.evals();
        std::span<const Scalar> b = z.evals();
        cilk_gpu_for (size_t j = 0; j < half; j++) {
            p0 += a[j] * b[j]; // x_round = 0
            const Scalar a2 = a[j + half] + a[j + half] - a[j],
                         b2 = b[j + half] + b[j + half] - b[j];
            p2 += a2 * b2; // x_round = 2
        }
        const Scalar p1 = claim - p0; // This follows by algebra
        pt.send_commit(fmt::format("sumcheck_p2_round_{}", round),
                       Scalar::serialize_span(std::vector<Scalar>{p0, p1, p2}));
        auto rng =
            pt.recv_challenge_rng(fmt::format("sumcheck_p2_round_{}", round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);
        const auto r_ = std::make_unique<const Scalar>(r);
        cilk_scope {
            cilk_spawn { evals_ABC.bound_top_var(*r_); }
            z.bound_top_var(*r_);
        }
        sync_current_stream();
        claim = quadratic_interpolate(p0, p1, p2, r);
    }
    return rs;
}

auto verify_sumcheck_phase_two(VerifierTranscript &vt, size_t n_vars,
                               const Scalar &claim_)
    -> std::pair<std::vector<Scalar>, Scalar> {
    NamedRegionTimer _timer{"verify_sumcheck_phase_two"};
    std::vector<Scalar> rs;
    Scalar current_claim = claim_;
    for (size_t round = 0; round < n_vars; round++) {
        const std::vector<Scalar> p = Scalar::deserialize_span(
            vt.recv_commit(fmt::format("sumcheck_p2_round_{}", round)));
        VERIFIER_EXPECT(p[0] + p[1] == current_claim);
        auto rng =
            vt.send_challenge_rng(fmt::format("sumcheck_p2_round_{}", round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);
        current_claim = quadratic_interpolate(p[0], p[1], p[2], r);
    }
    return std::make_pair(rs, current_claim);
}

#ifdef CUDA_ENABLED
auto compute_evals_ABC_cuda(const DensePoly &evals_A, const DensePoly &evals_B,
                            const DensePoly &evals_C, Scalar r_A, Scalar r_B,
                            Scalar r_C,
                            cudaStream_t stream = cudaStreamPerThread)
    -> DensePoly;
#endif

auto compute_evals_ABC(const DensePoly &evals_A, const DensePoly &evals_B,
                       const DensePoly &evals_C, Scalar r_A, Scalar r_B,
                       Scalar r_C) -> DensePoly {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return compute_evals_ABC_cuda(evals_A, evals_B, evals_C, r_A, r_B, r_C);
    }
#endif

    NamedRegionTimer _timer{"spartan_compute_evals_ABC"};
    const size_t n_evals = evals_A.evals().size();
    std::vector<Scalar> evals_ABC(n_evals);
    const auto A = evals_A.evals();
    const auto B = evals_B.evals();
    const auto C = evals_C.evals();
    const auto r_A_ = std::make_unique<const Scalar>(r_A);
    const auto r_B_ = std::make_unique<const Scalar>(r_B);
    const auto r_C_ = std::make_unique<const Scalar>(r_C);
    cilk_gpu_for (size_t i = 0; i < n_evals; i++) {
        evals_ABC[i] = A[i] * *r_A_ + B[i] * *r_B_ + C[i] * *r_C_;
    }
    return DensePoly{std::move(evals_ABC)};
}

#ifdef CUDA_ENABLED
auto compute_v_ABC_cuda(const DensePoly &evals_A, const DensePoly &evals_B,
                        const DensePoly &evals_C, std::span<const Scalar> ry,
                        cudaStream_t stream = cudaStreamPerThread)
    -> std::tuple<Scalar, Scalar, Scalar>;
#endif

auto compute_v_ABC(const DensePoly &evals_A, const DensePoly &evals_B,
                   const DensePoly &evals_C, std::span<const Scalar> ry)
    -> std::tuple<Scalar, Scalar, Scalar> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return compute_v_ABC_cuda(evals_A, evals_B, evals_C, ry);
    }
#endif

    NamedRegionTimer _timer{"spartan_compute_v_ABC"};
    const std::vector<Scalar> eq_ry = EqPoly{ry}.evals();
    ScalarAddReducer v_A{0}, v_B{0}, v_C{0};
    const size_t n_evals = evals_A.evals().size();
    const auto A = evals_A.evals();
    const auto B = evals_B.evals();
    const auto C = evals_C.evals();
    std::span<const Scalar> eq_ry_span{eq_ry};
    cilk_gpu_for (size_t i = 0; i < n_evals; i++) {
        v_A += A[i] * eq_ry_span[i];
        v_B += B[i] * eq_ry_span[i];
        v_C += C[i] * eq_ry_span[i];
    }
    return std::make_tuple(*&v_A, *&v_B, *&v_C); // *& to handle reducer
}

TEST_CASE("Spartan proof", "[spartan]") {
    using P = Ligero<1, 2>;
    using S = Spartan<P>;

    const uint32_t N =
        std::getenv("SPARTAN_N") ? std::stoul(std::getenv("SPARTAN_N")) : 20;

    spdlog::info("synthesizing R1CS with N = {}", N);
    const auto [r1cs, witness] = R1CS::synthesize(1 << N, 1 << N, 10);
    spdlog::info("synthesized R1CS");

    ProverTranscript pt{"spartan test"};
    const auto pp = S::setup();

    const auto [c_z, s_z] = S::commit(pt, pp, r1cs);

    try {
        S::prove(pt, pp, c_z, s_z, r1cs, witness);
    } catch (const std::exception &e) {
        const auto trace =
            boost::stacktrace::stacktrace::from_current_exception();
        std::cerr << e.what() << std::endl;
        std::cerr << "stacktrace: " << std::endl;
        std::cerr << trace << std::endl;
        throw;
    }
    spdlog::info("proved Spartan");

    const std::vector<uint8_t> transcript = pt.to_binary();
    {
        spdlog::info("transcript size: {}",
                     get_human_readable_size(transcript.size()));
        const auto compressed = gzip_compress(transcript);
        spdlog::info("compressed size: {}",
                     get_human_readable_size(compressed.size()));
    }

    VerifierTranscript vt{"spartan test", transcript};
    const auto c_z_ = S::read_commit(vt, pp);

    const auto pub_io = std::span{witness.z}.subspan(r1cs.n_vars);
    spdlog::info("pub_io size: {}", pub_io.size());

    try {
        S::verify(vt, pp, c_z_, r1cs, pub_io);
    } catch (const std::exception &e) {
        const auto trace =
            boost::stacktrace::stacktrace::from_current_exception();
        std::cerr << e.what() << std::endl;
        std::cerr << "stacktrace: " << std::endl;
        std::cerr << trace << std::endl;
        throw;
    }
}
