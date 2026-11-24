#pragma once

#include "p3_commit/univariate.hpp"

#include <cstddef>
#include <utility>

namespace p3_uni_stark {

template <class Pcs, class Challenge, class Challenger> class StarkConfig {
public:
  using PcsType = Pcs;
  using ChallengeType = Challenge;
  using ChallengerType = Challenger;

  StarkConfig(Pcs pcs, Challenger challenger)
      : pcs_(std::move(pcs)), challenger_(std::move(challenger)) {}

  [[nodiscard]] const Pcs &pcs() const noexcept { return pcs_; }
  [[nodiscard]] Challenger initialise_challenger() const { return challenger_; }
  [[nodiscard]] constexpr std::size_t is_zk() const noexcept {
    return p3_commit::pcs_traits<Pcs, Challenge, Challenger>::ZK ? 1 : 0;
  }

private:
  Pcs pcs_;
  Challenger challenger_;
};

} // namespace p3_uni_stark
