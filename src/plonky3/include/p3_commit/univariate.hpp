#pragma once

#include "domain.hpp"
#include "periodic.hpp"

#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace p3_commit {

template <class F> using OpenedValuesForPoint = std::vector<F>;
template <class F> using OpenedValuesForMatrix = std::vector<OpenedValuesForPoint<F>>;
template <class F> using OpenedValuesForRound = std::vector<OpenedValuesForMatrix<F>>;
template <class F> using OpenedValues = std::vector<OpenedValuesForRound<F>>;

template <class Pcs, class Challenge, class Challenger> struct pcs_traits;

template <class ProverData, class Challenge> struct ProverOpeningRound {
  const ProverData *data;
  std::vector<std::vector<Challenge>> points;
};

template <class Domain, class Commitment, class Challenge>
struct VerifierOpeningRound {
  Commitment commitment;
  std::vector<std::pair<Domain,
      std::vector<std::pair<Challenge, std::vector<Challenge>>>>> openings;
};

template <class P, class Challenge, class Challenger>
concept UnivariatePcs = requires(
    const P &pcs, Challenger &challenger,
    std::vector<std::pair<typename pcs_traits<P, Challenge, Challenger>::Domain,
                           p3_matrix::RowMajorMatrix<typename pcs_traits<
                               P, Challenge, Challenger>::Domain::value_type>>> evaluations,
    std::vector<ProverOpeningRound<
        typename pcs_traits<P, Challenge, Challenger>::ProverData, Challenge>> prover_rounds,
    std::vector<VerifierOpeningRound<
        typename pcs_traits<P, Challenge, Challenger>::Domain,
        typename pcs_traits<P, Challenge, Challenger>::Commitment,
        Challenge>> verifier_rounds,
    const typename pcs_traits<P, Challenge, Challenger>::ProverData &prover_data,
    typename pcs_traits<P, Challenge, Challenger>::Domain domain,
    const typename pcs_traits<P, Challenge, Challenger>::Proof &proof) {
  typename pcs_traits<P, Challenge, Challenger>::Domain;
  typename pcs_traits<P, Challenge, Challenger>::Commitment;
  typename pcs_traits<P, Challenge, Challenger>::ProverData;
  typename pcs_traits<P, Challenge, Challenger>::Proof;
  typename pcs_traits<P, Challenge, Challenger>::Error;
  requires PolynomialSpace<typename pcs_traits<P, Challenge, Challenger>::Domain>;
  requires p3_field::ExtensionField<Challenge,
      typename pcs_traits<P, Challenge, Challenger>::Domain::value_type>;
  { pcs.natural_domain_for_degree(std::size_t{}) } ->
      std::same_as<typename pcs_traits<P, Challenge, Challenger>::Domain>;
  { pcs.log_max_lde_height() } -> std::same_as<std::size_t>;
  { pcs.commit(std::move(evaluations)) } -> std::same_as<std::pair<
      typename pcs_traits<P, Challenge, Challenger>::Commitment,
      typename pcs_traits<P, Challenge, Challenger>::ProverData>>;
  { pcs.get_quotient_ldes(std::move(evaluations), std::size_t{}) } ->
      std::same_as<std::vector<p3_matrix::RowMajorMatrix<typename pcs_traits<
          P, Challenge, Challenger>::Domain::value_type>>>;
  { pcs.commit_ldes(std::vector<p3_matrix::RowMajorMatrix<typename pcs_traits<
          P, Challenge, Challenger>::Domain::value_type>>{}) } ->
      std::same_as<std::pair<
          typename pcs_traits<P, Challenge, Challenger>::Commitment,
          typename pcs_traits<P, Challenge, Challenger>::ProverData>>;
  { pcs.get_evaluations_on_domain(prover_data, std::size_t{}, domain) } ->
      std::same_as<typename pcs_traits<P, Challenge, Challenger>::EvaluationsOnDomain>;
  { pcs.open(std::move(prover_rounds), challenger) } -> std::same_as<std::pair<
      OpenedValues<Challenge>,
      typename pcs_traits<P, Challenge, Challenger>::Proof>>;
  { pcs.verify(std::move(verifier_rounds), proof, challenger) } ->
      std::same_as<std::expected<void,
          typename pcs_traits<P, Challenge, Challenger>::Error>>;
};

template <class P, class Challenge, class Challenger>
auto commit_preprocessing(
    const P &pcs,
    std::vector<std::pair<typename pcs_traits<P, Challenge, Challenger>::Domain,
        p3_matrix::RowMajorMatrix<typename pcs_traits<
            P, Challenge, Challenger>::Domain::value_type>>> evaluations) {
  if constexpr (requires { pcs.commit_preprocessing(std::move(evaluations)); })
    return pcs.commit_preprocessing(std::move(evaluations));
  else
    return pcs.commit(std::move(evaluations));
}

template <class P, class Challenge, class Challenger>
auto get_evaluations_on_domain_no_random(
    const P &pcs,
    const typename pcs_traits<P, Challenge, Challenger>::ProverData &data,
    std::size_t index,
    typename pcs_traits<P, Challenge, Challenger>::Domain domain) {
  if constexpr (requires {
                  pcs.get_evaluations_on_domain_no_random(data, index, domain);
                })
    return pcs.get_evaluations_on_domain_no_random(data, index, domain);
  else
    return pcs.get_evaluations_on_domain(data, index, domain);
}

template <class P, class Challenge, class Challenger>
auto open_with_preprocessing(
    const P &pcs,
    std::vector<ProverOpeningRound<
        typename pcs_traits<P, Challenge, Challenger>::ProverData, Challenge>> rounds,
    Challenger &challenger, bool is_preprocessing) {
  if constexpr (requires {
                  pcs.open_with_preprocessing(std::move(rounds), challenger,
                                               is_preprocessing);
                })
    return pcs.open_with_preprocessing(std::move(rounds), challenger,
                                       is_preprocessing);
  else {
    if constexpr (pcs_traits<P, Challenge, Challenger>::ZK)
      throw std::logic_error("ZK PCS must implement preprocessing-aware opening");
    static_cast<void>(is_preprocessing);
    return pcs.open(std::move(rounds), challenger);
  }
}

template <class P, class Challenge, class Challenger>
auto get_opt_randomization_poly_commitment(
    const P &pcs,
    std::vector<typename pcs_traits<P, Challenge, Challenger>::Domain> domains)
    -> std::optional<std::pair<
        typename pcs_traits<P, Challenge, Challenger>::Commitment,
        typename pcs_traits<P, Challenge, Challenger>::ProverData>> {
  if constexpr (requires {
                  pcs.template get_opt_randomization_poly_commitment<Challenge>(
                      std::move(domains));
                })
    return pcs.template get_opt_randomization_poly_commitment<Challenge>(
        std::move(domains));
  else
    return std::nullopt;
}

template <class P, class Challenge, class Challenger>
inline constexpr std::size_t trace_opening_index =
    pcs_traits<P, Challenge, Challenger>::ZK ? 1 : 0;
template <class P, class Challenge, class Challenger>
inline constexpr std::size_t quotient_opening_index =
    trace_opening_index<P, Challenge, Challenger> + 1;
template <class P, class Challenge, class Challenger>
inline constexpr std::size_t preprocessed_trace_opening_index =
    quotient_opening_index<P, Challenge, Challenger> + 1;

template <class P, class Challenge, class Challenger>
auto commit_quotient(
    const P &pcs,
    typename pcs_traits<P, Challenge, Challenger>::Domain quotient_domain,
    p3_matrix::RowMajorMatrix<typename pcs_traits<
        P, Challenge, Challenger>::Domain::value_type> quotient_evaluations,
    std::size_t num_chunks) {
  auto evaluations = split_evals(quotient_domain, num_chunks, quotient_evaluations);
  auto domains = split_domains(quotient_domain, num_chunks);
  std::vector<std::pair<decltype(quotient_domain),
                        decltype(quotient_evaluations)>> chunks;
  chunks.reserve(num_chunks);
  for (std::size_t i = 0; i < num_chunks; ++i)
    chunks.emplace_back(domains[i], std::move(evaluations[i]));
  auto ldes = pcs.get_quotient_ldes(std::move(chunks), num_chunks);
  return pcs.commit_ldes(std::move(ldes));
}

} // namespace p3_commit
