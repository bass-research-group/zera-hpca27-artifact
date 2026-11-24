#pragma once

#include "p3_field/random.hpp"
#include "p3_poseidon2_air/columns.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <random>
#include <span>
#include <stdexcept>

namespace p3_poseidon2_air {

template <class F> struct RoundConstants {
  std::array<std::array<F, WIDTH>, HALF_FULL_ROUNDS>
      beginning_full_round_constants{};
  std::array<F, PARTIAL_ROUNDS> partial_round_constants{};
  std::array<std::array<F, WIDTH>, HALF_FULL_ROUNDS>
      ending_full_round_constants{};

  template <std::uniform_random_bit_generator Rng>
  static RoundConstants from_rng(Rng &rng) {
    RoundConstants result;
    for (auto &round : result.beginning_full_round_constants)
      for (F &constant : round)
        constant = p3_field::sample_field<F>(rng);
    for (F &constant : result.partial_round_constants)
      constant = p3_field::sample_field<F>(rng);
    for (auto &round : result.ending_full_round_constants)
      for (F &constant : round)
        constant = p3_field::sample_field<F>(rng);
    return result;
  }

  static RoundConstants checked(
      std::span<const std::array<F, WIDTH>> beginning,
      std::span<const F> partial,
      std::span<const std::array<F, WIDTH>> ending) {
    if (beginning.size() != HALF_FULL_ROUNDS ||
        ending.size() != HALF_FULL_ROUNDS)
      throw std::invalid_argument(
          "Poseidon2 full-round constants have the wrong shape");
    if (partial.size() != PARTIAL_ROUNDS)
      throw std::invalid_argument(
          "Poseidon2 partial-round constants have the wrong shape");
    RoundConstants result;
    for (std::size_t i = 0; i < HALF_FULL_ROUNDS; ++i) {
      result.beginning_full_round_constants[i] = beginning[i];
      result.ending_full_round_constants[i] = ending[i];
    }
    for (std::size_t i = 0; i < PARTIAL_ROUNDS; ++i)
      result.partial_round_constants[i] = partial[i];
    return result;
  }

  friend bool operator==(const RoundConstants &,
                         const RoundConstants &) = default;
};

} // namespace p3_poseidon2_air
