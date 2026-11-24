#pragma once

#include "p3_commit/mmcs.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace p3_fri {

template <class F, class Mmcs> struct CommitPhaseMultiStep {
  using MultiProof = typename p3_commit::mmcs_traits<Mmcs, F>::MultiProof;
  std::uint8_t log_arity{};
  std::vector<std::vector<F>> sibling_values;
  MultiProof opening_proof;

  [[nodiscard]] std::optional<std::size_t>
  checked_log_arity(std::size_t maximum) const {
    const std::size_t value = log_arity;
    return value >= 1 && value <= maximum
               ? std::optional<std::size_t>(value)
               : std::nullopt;
  }
};

template <class T, class Mmcs> struct BatchMultiOpening {
  using MultiProof = typename p3_commit::mmcs_traits<Mmcs, T>::MultiProof;
  std::vector<std::vector<std::vector<T>>> opened_values;
  MultiProof opening_proof;
};

template <class F, class Mmcs, class Witness, class InputProof>
struct FriProof {
  using Commitment = typename p3_commit::mmcs_traits<Mmcs, F>::Commitment;
  std::vector<Commitment> commit_phase_commits;
  std::vector<Witness> commit_pow_witnesses;
  InputProof input_openings;
  std::vector<CommitPhaseMultiStep<F, Mmcs>> commit_phase_openings;
  std::vector<F> final_poly;
  Witness query_pow_witness;
};

} // namespace p3_fri
