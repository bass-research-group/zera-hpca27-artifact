#pragma once

#include "poly_commit.hpp"
#include "proof_profile.hpp"
#include "spark.hpp"

template <PolyCommitScheme PC> struct Spartan {
    // Sparse matric polynomial commitment scheme
    using SMPC = Spark<PC, 3>;

    struct Params {
        typename PC::Params pp_poly_z;
        typename SMPC::Params pp_spark;
    };

    struct Commitment {
        typename SMPC::Commitment c_spark;
    };

    struct Secret {
        typename SMPC::Secret s_spark;
    };

    static auto setup() -> Params { return Params{PC::setup(), SMPC::setup()}; }

    static auto commit(ProverTranscript &pt, const Params &pp, const R1CS &r1cs)
        -> std::pair<Commitment, Secret> {
        auto [c_spark, s_spark] =
            SMPC::commit(pt, "ABC", pp.pp_spark, r1cs.A, r1cs.B, r1cs.C);
        return std::make_pair(Commitment{std::move(c_spark)},
                              Secret{std::move(s_spark)});
    }

    static auto read_commit(VerifierTranscript &vt, const Params &pp)
        -> Commitment {
        return Commitment{SMPC::read_commit(vt, "ABC", pp.pp_spark)};
    }

    static void prove(ProverTranscript &pt, const Params &pp,
                      const Commitment &c, const Secret &s, const R1CS &r1cs,
                      const R1CSWitness &witness);

    static void verify(VerifierTranscript &vt, const Params &pp,
                       const Commitment &c, const R1CS &r1cs,
                       std::span<const Scalar> pub_io);
};

/**
 * Proves the following sumcheck:
 *   sum_{x in {0, 1}^s} eq_tau(x) * (Az(x) * Bz(x) - Cz(x)) = 0
 * where 2^s = size of eq_tau, Az, Bz, Cz, and reduces to proving the evaluation
 * of eq_tau(rs) * (Az(rs) * Bz(rs) - Cz(rs))
 *
 * @param pt the prover transcript
 * @param eq_tau the polynomial eq_tau(x)
 * @param Az the polynomial Az(x)
 * @param Bz the polynomial Bz(x)
 * @param Cz the polynomial Cz(x)
 * @return the reduced valuation point rs
 */
auto prove_sumcheck_phase_one(ProverTranscript &pt, std::span<const Scalar> tau,
                              DensePoly &Az, DensePoly &Bz, DensePoly &Cz)
    -> std::vector<Scalar>;

/**
 * Verifies the following sumcheck:
 *   sum_{x in {0, 1}^s} eq_tau(x) * (Az(x) * Bz(x) - Cz(x)) = 0
 * where 2^s = size of eq_tau, Az, Bz, Cz, and reduces to proving the evaluation
 * of eq_tau(rs) * (Az(rs) * Bz(rs) - Cz(rs))
 *
 * @param vt the verifier transcript
 * @param n_vars the number of variables in the R1CS instance
 * @return the reduced valuation point rs and the claim
 */
auto verify_sumcheck_phase_one(VerifierTranscript &vt, size_t n_vars)
    -> std::pair<std::vector<Scalar>, Scalar>;

/**
 * Specializes the sparse multilinear polynomials A(x, y), B(x, y), and C(x, y)
 * on a given point x = rx and returns the three dense polynomials A_rx(y),
 * B_rx(y), and C_rx(y).
 *
 * As was pointed out in the Spartan paper, matrics A, B, and C in an R1CS
 * instances can be seen as sparse multilinear polynomials A(x, y), B(x, y), and
 * C(x, y), where x in {0,1}^log_2(n_cons) and y in {0,1}^log_2(n_vars) (recall
 * A, B, C have dimensions n_cons x n_vars).  If we specialize these polynomials
 * on point x = rx, we get three polynomials A_rx(y), B_rx(y), and C_rx(y),
 * whose dense representations have n_vars elements (assuming n_vars is a power
 * of two). This function computes the three dense representations and returns
 * them as a tuple.
 *
 * @param r1cs the R1CS instance
 * @param rx the point x
 * @return a tuple of the three dense polynomials A_rx(y), B_rx(y), and C_rx(y)
 */
auto specialize_on_x(const R1CS &r1cs, std::span<const Scalar> rx)
    -> std::tuple<DensePoly, DensePoly, DensePoly>;

auto compute_evals_ABC(const DensePoly &evals_A, const DensePoly &evals_B,
                       const DensePoly &evals_C, Scalar r_A, Scalar r_B,
                       Scalar r_C) -> DensePoly;

auto compute_v_ABC(const DensePoly &evals_A, const DensePoly &evals_B,
                   const DensePoly &evals_C, std::span<const Scalar> ry)
    -> std::tuple<Scalar, Scalar, Scalar>;

/**
 * Proves the following sumcheck:
 *   sum_{x in {0, 1}^s} evals_ABC(x) * z(x) = claim_
 * where 2^s = size of evals_ABC, z, and reduces to proving the evaluation of
 * evals_ABC(rs) * z(rs)
 *
 * @param pt the prover transcript
 * @param evals_ABC the polynomial evals_ABC(x)
 * @param z the polynomial z(x)
 * @param claim_ the claimed value of sum_{x in {0, 1}^s} evals_ABC(x) * z(x)
 * @return the reduced valuation point rs
 */
auto prove_sumcheck_phase_two(ProverTranscript &pt, DensePoly &evals_ABC,
                              DensePoly &z, const Scalar &claim_)
    -> std::vector<Scalar>;

/**
 * Verifies the following sumcheck:
 *   sum_{x in {0, 1}^s} evals_ABC(x) * z(x) = claim_
 * where 2^s = size of evals_ABC, z, and reduces to proving the evaluation of
 * evals_ABC(rs) * z(rs)
 *
 * @param vt the verifier transcript
 * @param n_vars the number of variables in the R1CS instance
 * @param claim_ the claimed value of sum_{x in {0, 1}^s} evals_ABC(x) * z(x)
 * @return the reduced valuation point rs and the claim
 */
auto verify_sumcheck_phase_two(VerifierTranscript &vt, size_t n_vars,
                               const Scalar &claim_)
    -> std::pair<std::vector<Scalar>, Scalar>;

template <PolyCommitScheme PC>
void Spartan<PC>::prove(ProverTranscript &pt, const Params &pp,
                        const Commitment &c, const Secret &s, const R1CS &r1cs,
                        const R1CSWitness &witness) {
    NamedRegionTimer _timer{"spartan_prove"};
    ProofProfile profile;
    profile.phase("phase:witness_commit");
    const std::vector<Scalar> &z = witness.z;

    // Commit to the private variables
    std::span<const Scalar> z_priv_vars = std::span{z}.subspan(0, r1cs.n_vars);
    // Create a dense polynomial from the private variable portion of z
    const DensePoly poly_z_priv{z_priv_vars};
    const auto [c_z, s_z] = PC::commit(pt, "z", pp.pp_poly_z, poly_z_priv);

    profile.phase("phase:witness_prepare_cpu");
    // Create an extended z
    const std::vector<Scalar> z_ext = [&] {
        std::vector<Scalar> z_ext = z;
        z_ext.resize(r1cs.n_vars + r1cs.n_vars, Scalar::Consts::ZERO);
        return z_ext;
    }();
    const std::vector<Scalar> tau = [&] {
        std::vector<Scalar> tau(clog2(r1cs.n_cons));
        auto rng = pt.recv_challenge_rng("tau");
        std::generate(tau.begin(), tau.end(),
                      [&] { return Scalar::random(rng); });
        return tau;
    }();
    profile.phase("phase:r1cs_products");
    auto [Az, Bz, Cz] = r1cs.compute_prods_as_polys(witness);
    // DensePoly eq_tau{EqPoly{tau}.evals()};
    profile.phase("phase:sumcheck_one");
    const auto rx = prove_sumcheck_phase_one(pt, tau, Az, Bz, Cz);
    EXPECT(Az.n_vars() == 0 && Bz.n_vars() == 0 && Cz.n_vars() == 0);

    profile.phase("phase:claims_cpu");
    const Scalar claim_Az = Az.evals()[0];
    const Scalar claim_Bz = Bz.evals()[0];
    const Scalar claim_Cz = Cz.evals()[0];
    pt.send_commit("claim_Az", claim_Az.serialize());
    pt.send_commit("claim_Bz", claim_Bz.serialize());
    pt.send_commit("claim_Cz", claim_Cz.serialize());

    auto rng = pt.recv_challenge_rng("challenge_ABC");
    const Scalar r_A = Scalar::random(rng);
    const Scalar r_B = Scalar::random(rng);
    const Scalar r_C = Scalar::random(rng);

    const Scalar claim_p2 = claim_Az * r_A + claim_Bz * r_B + claim_Cz * r_C;
    profile.phase("phase:specialize");
    const auto [evals_A, evals_B, evals_C] =
        specialize_on_x(r1cs, std::span{rx});
    profile.phase("phase:combine_abc");
    DensePoly evals_ABC =
        compute_evals_ABC(evals_A, evals_B, evals_C, r_A, r_B, r_C);
    DensePoly z_poly{std::move(z_ext)};
    profile.phase("phase:sumcheck_two");
    const auto ry = prove_sumcheck_phase_two(pt, evals_ABC, z_poly, claim_p2);

    EXPECT(ry.size() - 1 == poly_z_priv.n_vars());
    std::span<const Scalar> ry_priv = std::span{ry}.subspan(1);
#ifdef CUDA_ENABLED
    if (prefers_cuda())
        poly_z_priv.ensure_on_gpu();
#endif
    profile.phase("phase:witness_evaluate");
    const auto eval_z_priv = poly_z_priv.evaluate(ry_priv);
    pt.send_commit("eval_z_priv", eval_z_priv.serialize());

    profile.phase("phase:witness_open");
    PC::eval_prove(pt, "z", pp.pp_poly_z, c_z, s_z, ry_priv, eval_z_priv);

    profile.phase("phase:abc_evaluate");
    const auto [v_A, v_B, v_C] = compute_v_ABC(evals_A, evals_B, evals_C, ry);
    profile.phase("phase:abc_transcript_cpu");
    pt.send_commit("v_A", v_A.serialize());
    pt.send_commit("v_B", v_B.serialize());
    pt.send_commit("v_C", v_C.serialize());

    profile.phase("phase:spark_proof");
    SMPC::eval_prove(pt, "ABC", pp.pp_spark, c.c_spark, s.s_spark, rx, ry,
                     std::vector<Scalar>{v_A, v_B, v_C});
}

template <PolyCommitScheme PC>
void Spartan<PC>::verify(VerifierTranscript &vt, const Params &pp,
                         const Commitment &c, const R1CS &r1cs,
                         std::span<const Scalar> pub_io) {
    NamedRegionTimer _timer{"spartan_verify"};

    const auto c_z = PC::read_commit(vt, "z", pp.pp_poly_z);
    const std::vector<Scalar> tau = [&] {
        std::vector<Scalar> tau(clog2(r1cs.n_cons));
        auto rng = vt.send_challenge_rng("tau");
        std::generate(tau.begin(), tau.end(),
                      [&] { return Scalar::random(rng); });
        return tau;
    }();
    const auto [rx, claim_p1] = verify_sumcheck_phase_one(vt, tau.size());

    const Scalar claim_tau = EqPoly{tau}.evaluate(rx);
    const Scalar claim_Az = Scalar::deserialize(vt.recv_commit("claim_Az"));
    const Scalar claim_Bz = Scalar::deserialize(vt.recv_commit("claim_Bz"));
    const Scalar claim_Cz = Scalar::deserialize(vt.recv_commit("claim_Cz"));
    VERIFIER_EXPECT(claim_p1 == claim_tau * (claim_Az * claim_Bz - claim_Cz));

    auto rng = vt.send_challenge_rng("challenge_ABC");
    const Scalar r_A = Scalar::random(rng);
    const Scalar r_B = Scalar::random(rng);
    const Scalar r_C = Scalar::random(rng);

    const Scalar claim_p2_ = claim_Az * r_A + claim_Bz * r_B + claim_Cz * r_C;
    const auto [ry, claim_p2] =
        verify_sumcheck_phase_two(vt, clog2(r1cs.n_vars) + 1, claim_p2_);

    const auto eval_z_priv = Scalar::deserialize(vt.recv_commit("eval_z_priv"));
    std::span<const Scalar> ry_priv = std::span{ry}.subspan(1);
    PC::eval_verify(vt, "z", pp.pp_poly_z, c_z, ry_priv, eval_z_priv);
    const auto v_A = Scalar::deserialize(vt.recv_commit("v_A"));
    const auto v_B = Scalar::deserialize(vt.recv_commit("v_B"));
    const auto v_C = Scalar::deserialize(vt.recv_commit("v_C"));

    SMPC::eval_verify(vt, "ABC", pp.pp_spark, c.c_spark, rx, ry,
                      std::vector<Scalar>{v_A, v_B, v_C});
    const Scalar eval_z_pub_io = [&] {
        std::vector<Scalar> z_pub_io(r1cs.n_vars, Scalar{0});
        std::copy(pub_io.begin(), pub_io.end(), z_pub_io.begin());
        return DensePoly{std::move(z_pub_io)}.evaluate(ry_priv);
    }();
    const Scalar eval_z =
        (Scalar{1} - ry[0]) * eval_z_priv + ry[0] * eval_z_pub_io;
    VERIFIER_EXPECT(eval_z * (r_A * v_A + r_B * v_B + r_C * v_C) == claim_p2);
}
