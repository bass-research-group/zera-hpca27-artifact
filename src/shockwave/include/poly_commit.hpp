// Interface definition of an extractable polynomial commitment scheme

#pragma once

#include <spdlog/spdlog.h>
#include <stdexcept>
#include <utility>

#include "poly.hpp"
#include "transcript.hpp"

template <typename PC>
concept PolyCommitScheme = requires(
    const DensePoly &p, ProverTranscript &pt, VerifierTranscript &vt,
    const typename PC::Params &pp, const typename PC::Commitment &c,
    const typename PC::Secret &s, std::span<const Scalar> r, Scalar v,
    const std::string &label) {
    // Required subtypes
    typename PC::Params;     // Public parameters
    typename PC::Commitment; // Commitment
    typename PC::Secret;     // Secret opening hint

    { PC::setup() } -> std::same_as<typename PC::Params>;

    {
        // Commit to a polynomial with the given parameters. The commitment is
        // written to the transcript under the given label.
        PC::commit(pt, label, pp, p)
    } -> std::same_as<std::pair<typename PC::Commitment, typename PC::Secret>>;

    {
        // For the verifier, parses the commitment from the transcript
        PC::read_commit(vt, label, pp)
    } -> std::same_as<typename PC::Commitment>;

    {
        // The prover proves that the polynomial evaluates to v at point r and
        // writes the proof to the transcript
        PC::eval_prove(pt, label, pp, c, s, r, v)
    } -> std::same_as<void>;

    {
        // The verifier verifies the proof that the polynomial evaluates to v at
        // point r. Return void; Rejection is done by throwing an exception
        PC::eval_verify(vt, label, pp, c, r, v)
    } -> std::same_as<void>;
};

/**
 * Naive polynomial commitment scheme: just send the polynomial! Not
 * zero-knowledge at all. Just for debugging other parts of the program
 */
struct NaivePolyCommitScheme {
    struct Params {};
    using Commitment = DensePoly;
    struct Secret {};

    static auto setup() -> Params { return {}; }

    static auto commit(ProverTranscript &pt, const std::string &label,
                       const Params &pp,
                       const DensePoly &p) -> std::pair<Commitment, Secret> {
        pt.send_commit(label, p.serialize());
        return {p, Secret{}};
    }

    static auto read_commit(VerifierTranscript &vt, const std::string &label,
                            const Params &pp) -> Commitment {
        return DensePoly::deserialize(vt.recv_commit(label));
    }

    static void eval_prove(ProverTranscript &pt, const std::string &label,
                           const Params &pp, const Commitment &c,
                           const Secret &s, std::span<const Scalar> r,
                           Scalar v) {
        pt.send_commit(label, {});
        spdlog::info("naive eval proven v = {}", v);
    }

    static void eval_verify(VerifierTranscript &vt, const std::string &label,
                            const Params &pp, const Commitment &c,
                            std::span<const Scalar> r, Scalar v) {
        const auto commit = vt.recv_commit(label);
        if (!commit.empty()) {
            throw std::invalid_argument{
                "invalid proof: should be empty for naive commitment"};
        }
        if (c.evaluate(r) != v) {
            throw std::invalid_argument{"invalid proof: commitment does not "
                                        "evaluate to the expected value"};
        }
        spdlog::info("naive eval verified v = {}", v);
    }
};

static_assert(PolyCommitScheme<NaivePolyCommitScheme>);

/**
 * Do absolutely nothing. For benchmarking other parts of the program
 */
struct NoOpPolyCommitScheme {
    struct Params {};
    struct Commitment {};
    struct Secret {};

    static auto setup() -> Params { return {}; }

    static auto commit(ProverTranscript &pt, const std::string &label,
                       const Params &pp,
                       const DensePoly &p) -> std::pair<Commitment, Secret> {
        pt.send_commit(label, {});
        return {Commitment{}, Secret{}};
    }

    static auto read_commit(VerifierTranscript &vt, const std::string &label,
                            const Params &pp) -> Commitment {
        const auto commit = vt.recv_commit(label);
        if (!commit.empty()) {
            throw std::invalid_argument{
                "invalid proof: should be empty for no-op commitment"};
        }
        return {};
    }

    static void eval_prove(ProverTranscript &pt, const std::string &label,
                           const Params &pp, const Commitment &c,
                           const Secret &s, std::span<const Scalar> r,
                           Scalar v) {
        pt.send_commit(label, {});
        spdlog::info("no-op eval proven v = {}", v);
    }

    static void eval_verify(VerifierTranscript &vt, const std::string &label,
                            const Params &pp, const Commitment &c,
                            std::span<const Scalar> r, Scalar v) {
        const auto commit = vt.recv_commit(label);
        if (!commit.empty()) {
            throw std::invalid_argument{
                "invalid proof: should be empty for no-op commitment"};
        }
        spdlog::info("no-op eval verified v = {}", v);
    }
};