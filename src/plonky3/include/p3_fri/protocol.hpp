#pragma once

#include "p3_challenger.hpp"
#include "p3_dft.hpp"
#include "p3_fri/config.hpp"
#include "p3_fri/folding.hpp"
#include "p3_fri/proof.hpp"
#include "p3_util/expected.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_fri {

enum class FriErrorCode {
  ZeroQueries,
  InvalidInputShape,
  CommitPhaseOpeningCountMismatch,
  CommitPowWitnessCountMismatch,
  InvalidLogArity,
  QueryCountMismatch,
  SiblingCountMismatch,
  FinalPolynomialLengthMismatch,
  InvalidPowWitness,
  MissingReducedOpening,
  ReducedOpeningHeightMismatch,
  FinalFoldHeightMismatch,
  UnconsumedReducedOpening,
  CommitPhaseMmcsError,
  FinalPolynomialMismatch,
};

struct FriError {
  FriErrorCode code{};
  std::size_t round{};
  std::size_t expected{};
  std::size_t got{};
};

template <class EF>
using FriReducedOpenings =
    std::vector<std::vector<std::pair<std::size_t, EF>>>;

namespace detail {

template <class Challenger, class EF>
void observe_algebra_slice(Challenger &challenger,
                           std::span<const EF> values) {
  for (const EF &value : values)
    challenger.observe_algebra_element(value);
}

template <class F, class EF, class FriMmcs, class Challenger,
          class Folding, class Dft>
struct FriCommitPhaseResult {
  using Matrix = p3_matrix::RowMajorMatrix<EF>;
  using Traits = p3_commit::mmcs_traits<FriMmcs, EF>;
  using Data = typename Traits::template ProverData<Matrix>;
  using Commitment = typename Traits::Commitment;

  std::vector<Commitment> commitments;
  std::vector<Data> data;
  std::vector<std::size_t> log_arities;
  std::vector<F> witnesses;
  std::vector<EF> final_poly;
};

template <class F, class EF, class FriMmcs, class Challenger,
          class Folding, class Dft>
auto commit_phase(const Folding &folding,
                  const FriParameters<FriMmcs> &parameters,
                  std::vector<std::vector<EF>> inputs,
                  Challenger &challenger, const Dft &dft)
    -> FriCommitPhaseResult<F, EF, FriMmcs, Challenger, Folding, Dft> {
  using Result =
      FriCommitPhaseResult<F, EF, FriMmcs, Challenger, Folding, Dft>;
  using Matrix = typename Result::Matrix;
  if (inputs.empty())
    throw std::invalid_argument("FRI needs at least one input");
  for (const auto &input : inputs)
    if (!p3_util::log2_strict_usize(input.size()))
      throw std::invalid_argument(
          "FRI input lengths must be nonzero powers of two");
  for (std::size_t i = 1; i < inputs.size(); ++i)
    if (inputs[i - 1].size() < inputs[i].size())
      throw std::invalid_argument(
          "FRI inputs must be sorted by descending length");

  Result result;
  std::size_t next_input = 1;
  std::vector<EF> folded = std::move(inputs[0]);
  const std::size_t final_height =
      parameters.blowup() * parameters.final_poly_len();
  const std::size_t log_final_height =
      parameters.log_blowup + parameters.log_final_poly_len;
  while (folded.size() > final_height) {
    const std::size_t log_height =
        p3_util::log2_strict_usize_or_throw(folded.size());
    const std::optional<std::size_t> next_height =
        next_input < inputs.size()
            ? p3_util::log2_strict_usize_or_throw(
                  inputs[next_input].size())
            : std::optional<std::size_t>{};
    const std::size_t log_arity = compute_log_arity_for_round(
        log_height, next_height, log_final_height,
        parameters.max_log_arity);
    const std::size_t arity = std::size_t{1} << log_arity;
    Matrix leaves(std::move(folded), arity);
    auto [commitment, data] =
        parameters.mmcs.commit(std::vector<Matrix>{std::move(leaves)});
    challenger.observe(commitment);
    const F witness =
        challenger.grind(parameters.commit_proof_of_work_bits);
    const EF beta = challenger.template sample<EF>();
    const auto matrices = parameters.mmcs.get_matrices(data);
    folded = folding.fold_matrix(beta, log_arity, *matrices.at(0));
    result.commitments.push_back(std::move(commitment));
    result.data.push_back(std::move(data));
    result.log_arities.push_back(log_arity);
    result.witnesses.push_back(witness);

    if (next_input < inputs.size() &&
        inputs[next_input].size() == folded.size()) {
      const EF scale = p3_field::exp_power_of_2(beta, log_arity);
      for (std::size_t i = 0; i < folded.size(); ++i)
        folded[i] += scale * inputs[next_input][i];
      ++next_input;
    }
  }
  if (next_input != inputs.size())
    throw std::invalid_argument("FRI input height is below final height");
  folded.resize(parameters.final_poly_len());
  p3_util::reverse_slice_index_bits<EF>(folded);
  result.final_poly = dft.idft_algebra(std::move(folded));
  observe_algebra_slice(challenger,
                        std::span<const EF>(result.final_poly));
  return result;
}

template <class EF, class FriMmcs>
auto answer_queries(const FriParameters<FriMmcs> &parameters,
                    std::span<const std::size_t> log_arities,
                    const std::vector<typename p3_commit::mmcs_traits<
                        FriMmcs, EF>::template ProverData<
                        p3_matrix::RowMajorMatrix<EF>>> &data,
                    std::span<const std::size_t> start_indices)
    -> std::vector<CommitPhaseMultiStep<EF, FriMmcs>> {
  std::vector<std::size_t> indices(start_indices.begin(),
                                   start_indices.end());
  std::vector<CommitPhaseMultiStep<EF, FriMmcs>> result;
  result.reserve(data.size());
  for (std::size_t round = 0; round < data.size(); ++round) {
    const std::size_t log_arity = log_arities[round];
    const std::size_t arity = std::size_t{1} << log_arity;
    std::vector<std::size_t> groups;
    groups.reserve(indices.size());
    for (const std::size_t index : indices)
      groups.push_back(index >> log_arity);
    auto [opened, proof] =
        parameters.mmcs.open_multi_batch(groups, data[round]);
    std::vector<std::vector<EF>> siblings;
    siblings.reserve(indices.size());
    for (std::size_t query = 0; query < indices.size(); ++query) {
      const auto &row = opened[query].at(0);
      if (row.size() != arity)
        throw std::logic_error("FRI committed row has wrong arity");
      const std::size_t selected = indices[query] & (arity - 1);
      std::vector<EF> values;
      values.reserve(arity - 1);
      for (std::size_t i = 0; i < arity; ++i)
        if (i != selected)
          values.push_back(row[i]);
      siblings.push_back(std::move(values));
    }
    indices = std::move(groups);
    result.push_back({static_cast<std::uint8_t>(log_arity),
                      std::move(siblings), std::move(proof)});
  }
  return result;
}

} // namespace detail

template <p3_field::TwoAdicField F,
          p3_field::ExtensionField<F> EF, class FriMmcs,
          class Challenger, class Folding, class Dft, class OpenInputs>
auto prove_fri(const Folding &folding,
               const FriParameters<FriMmcs> &parameters,
               std::vector<std::vector<EF>> inputs,
               Challenger &challenger, std::size_t log_global_max_height,
               const Dft &dft, OpenInputs &&open_inputs) {
  if (parameters.num_queries == 0)
    throw std::invalid_argument("FRI needs at least one query");
  if (inputs.empty() ||
      p3_util::log2_strict_usize_or_throw(inputs.front().size()) !=
          log_global_max_height)
    throw std::invalid_argument("FRI global height mismatch");
  auto phase = detail::commit_phase<F, EF>(
      folding, parameters, std::move(inputs), challenger, dft);
  for (const std::size_t log_arity : phase.log_arities)
    challenger.observe(F::from_integer(log_arity));
  const F query_witness =
      challenger.grind(parameters.query_proof_of_work_bits);
  std::vector<std::size_t> indices;
  indices.reserve(parameters.num_queries);
  for (std::size_t i = 0; i < parameters.num_queries; ++i)
    indices.push_back(challenger.sample_bits(
        log_global_max_height + folding.extra_query_index_bits()));
  auto input_proof = std::forward<OpenInputs>(open_inputs)(indices);
  auto openings = detail::answer_queries<EF>(
      parameters, phase.log_arities, phase.data, indices);
  using InputProof = decltype(input_proof);
  return FriProof<EF, FriMmcs, F, InputProof>{
      std::move(phase.commitments), std::move(phase.witnesses),
      std::move(input_proof), std::move(openings),
      std::move(phase.final_poly), query_witness};
}

template <p3_field::TwoAdicField F,
          p3_field::ExtensionField<F> EF, class FriMmcs,
          class Challenger, class Folding, class InputProof,
          class VerifyInputs>
std::expected<void, FriError> verify_fri(
    const Folding &folding, const FriParameters<FriMmcs> &parameters,
    const FriProof<EF, FriMmcs, F, InputProof> &proof,
    Challenger &challenger, VerifyInputs &&verify_inputs) {
  if (parameters.num_queries == 0)
    return std::unexpected(FriError{FriErrorCode::ZeroQueries});
  const EF alpha = challenger.template sample<EF>();
  const std::size_t rounds = proof.commit_phase_commits.size();
  if (proof.commit_phase_openings.size() != rounds)
    return std::unexpected(FriError{
        FriErrorCode::CommitPhaseOpeningCountMismatch, 0, rounds,
        proof.commit_phase_openings.size()});
  if (proof.commit_pow_witnesses.size() != rounds)
    return std::unexpected(FriError{
        FriErrorCode::CommitPowWitnessCountMismatch, 0, rounds,
        proof.commit_pow_witnesses.size()});
  std::vector<std::size_t> log_arities;
  log_arities.reserve(rounds);
  for (std::size_t round = 0; round < rounds; ++round) {
    const auto checked = proof.commit_phase_openings[round]
                             .checked_log_arity(
                                 parameters.max_log_arity);
    if (!checked)
      return std::unexpected(FriError{
          FriErrorCode::InvalidLogArity, round,
          parameters.max_log_arity,
          proof.commit_phase_openings[round].log_arity});
    const std::size_t arity = std::size_t{1} << *checked;
    if (proof.commit_phase_openings[round].sibling_values.size() !=
        parameters.num_queries)
      return std::unexpected(FriError{
          FriErrorCode::QueryCountMismatch, round,
          parameters.num_queries,
          proof.commit_phase_openings[round].sibling_values.size()});
    for (const auto &siblings :
         proof.commit_phase_openings[round].sibling_values)
      if (siblings.size() != arity - 1)
        return std::unexpected(FriError{
            FriErrorCode::SiblingCountMismatch, round, arity - 1,
            siblings.size()});
    log_arities.push_back(*checked);
  }
  std::size_t log_global_height =
      parameters.log_blowup + parameters.log_final_poly_len;
  for (const std::size_t value : log_arities)
    log_global_height += value;
  if (log_global_height > p3_field::field_traits<F>::TWO_ADICITY)
    return std::unexpected(
        FriError{FriErrorCode::InvalidInputShape});

  std::vector<EF> betas;
  betas.reserve(rounds);
  for (std::size_t round = 0; round < rounds; ++round) {
    challenger.observe(proof.commit_phase_commits[round]);
    if (!challenger.check_witness(
            parameters.commit_proof_of_work_bits,
            proof.commit_pow_witnesses[round]))
      return std::unexpected(
          FriError{FriErrorCode::InvalidPowWitness, round});
    betas.push_back(challenger.template sample<EF>());
  }
  if (proof.final_poly.size() != parameters.final_poly_len())
    return std::unexpected(FriError{
        FriErrorCode::FinalPolynomialLengthMismatch, 0,
        parameters.final_poly_len(), proof.final_poly.size()});
  detail::observe_algebra_slice(
      challenger, std::span<const EF>(proof.final_poly));
  for (const std::size_t log_arity : log_arities)
    challenger.observe(F::from_integer(log_arity));
  if (!challenger.check_witness(parameters.query_proof_of_work_bits,
                                proof.query_pow_witness))
    return std::unexpected(
        FriError{FriErrorCode::InvalidPowWitness});
  std::vector<std::size_t> indices;
  indices.reserve(parameters.num_queries);
  for (std::size_t i = 0; i < parameters.num_queries; ++i)
    indices.push_back(challenger.sample_bits(
        log_global_height + folding.extra_query_index_bits()));
  auto reduced_result = std::forward<VerifyInputs>(verify_inputs)(
      indices, proof.input_openings, alpha, log_global_height);
  if (!reduced_result)
    return std::unexpected(reduced_result.error());
  auto reduced = std::move(*reduced_result);
  if (reduced.size() != parameters.num_queries)
    return std::unexpected(FriError{
        FriErrorCode::QueryCountMismatch, 0, parameters.num_queries,
        reduced.size()});

  std::vector<std::vector<std::size_t>> group_indices(rounds);
  std::vector<std::vector<std::vector<std::vector<EF>>>> rows(rounds);
  const std::size_t log_final_height =
      parameters.log_blowup + parameters.log_final_poly_len;
  for (std::size_t query = 0; query < indices.size(); ++query) {
    auto openings = std::move(reduced[query]);
    if (openings.empty())
      return std::unexpected(
          FriError{FriErrorCode::MissingReducedOpening});
    if (openings.front().first != log_global_height)
      return std::unexpected(FriError{
          FriErrorCode::ReducedOpeningHeightMismatch, 0,
          log_global_height, openings.front().first});
    EF folded = openings.front().second;
    std::size_t opening_cursor = 1;
    std::size_t index = indices[query] >>
                        folding.extra_query_index_bits();
    std::size_t log_height = log_global_height;
    for (std::size_t round = 0; round < rounds; ++round) {
      const std::size_t log_arity = log_arities[round];
      const std::size_t arity = std::size_t{1} << log_arity;
      const std::size_t selected = index & (arity - 1);
      std::vector<EF> evaluations(arity, p3_field::zero<EF>());
      evaluations[selected] = folded;
      std::size_t sibling = 0;
      for (std::size_t i = 0; i < arity; ++i)
        if (i != selected)
          evaluations[i] = proof.commit_phase_openings[round]
                               .sibling_values[query][sibling++];
      log_height -= log_arity;
      index >>= log_arity;
      folded = folding.fold_row(index, log_height, log_arity,
                                betas[round], evaluations);
      group_indices[round].push_back(index);
      rows[round].push_back({evaluations});
      if (opening_cursor < openings.size() &&
          openings[opening_cursor].first == log_height) {
        folded += p3_field::exp_power_of_2(betas[round], log_arity) *
                  openings[opening_cursor].second;
        ++opening_cursor;
      }
    }
    if (log_height != log_final_height)
      return std::unexpected(FriError{
          FriErrorCode::FinalFoldHeightMismatch, 0, log_final_height,
          log_height});
    if (opening_cursor != openings.size())
      return std::unexpected(
          FriError{FriErrorCode::UnconsumedReducedOpening});
    const F x =
        F::two_adic_generator(log_global_height)
            .pow(p3_util::reverse_bits_len(index, log_global_height));
    EF evaluation = p3_field::zero<EF>();
    for (auto coefficient = proof.final_poly.rbegin();
         coefficient != proof.final_poly.rend(); ++coefficient)
      evaluation = evaluation * x + *coefficient;
    if (evaluation != folded)
      return std::unexpected(
          FriError{FriErrorCode::FinalPolynomialMismatch});
  }
  std::size_t log_height = log_global_height;
  for (std::size_t round = 0; round < rounds; ++round) {
    const std::size_t arity = std::size_t{1} << log_arities[round];
    log_height -= log_arities[round];
    const std::array dimensions{
        p3_matrix::Dimensions{arity, std::size_t{1} << log_height}};
    const auto verified = parameters.mmcs.verify_multi_batch(
        proof.commit_phase_commits[round], dimensions,
        group_indices[round], rows[round],
        proof.commit_phase_openings[round].opening_proof);
    if (!verified)
      return std::unexpected(FriError{
          FriErrorCode::CommitPhaseMmcsError, round});
  }
  return {};
}

} // namespace p3_fri
