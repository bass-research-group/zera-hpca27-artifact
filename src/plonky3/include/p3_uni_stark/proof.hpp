#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace p3_uni_stark {

template <class Commitment> struct Commitments {
  Commitment trace;
  Commitment quotient_chunks;
  std::optional<Commitment> random{};
};

template <class Challenge> struct StarkOpenedValues {
  std::vector<Challenge> trace_local;
  std::optional<std::vector<Challenge>> trace_next;
  std::vector<std::vector<Challenge>> quotient_chunks;
  std::optional<std::vector<Challenge>> random{};
};

template <class Commitment, class Challenge, class OpeningProof> struct Proof {
  Commitments<Commitment> commitments;
  StarkOpenedValues<Challenge> opened_values;
  OpeningProof opening_proof;
  std::size_t degree_bits{};
};

enum class VerificationErrorCode {
  DegreeOutOfRange,
  PublicValuesLengthMismatch,
  OpenedValuesShapeMismatch,
  InvalidOpeningArgument,
  OodPointInDomain,
  OodEvaluationMismatch,
  InvalidAirMetadata,
};

struct VerificationError {
  VerificationErrorCode code{};
  std::size_t expected{};
  std::size_t got{};
};

} // namespace p3_uni_stark
