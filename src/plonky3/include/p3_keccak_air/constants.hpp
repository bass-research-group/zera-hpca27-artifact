#pragma once

#include "p3_keccak/permutation.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace p3_keccak_air {

inline constexpr std::size_t NUM_ROUNDS = p3_keccak::NUM_ROUNDS;
inline constexpr std::size_t NUM_ROUNDS_MIN_1 = NUM_ROUNDS - 1;
inline constexpr std::size_t BITS_PER_LIMB = 16;
inline constexpr std::size_t U64_LIMBS = 64 / BITS_PER_LIMB;
inline constexpr std::size_t RATE_BITS = 1088;
inline constexpr std::size_t RATE_LIMBS = RATE_BITS / BITS_PER_LIMB;

inline constexpr auto R = p3_keccak::ROTATION_OFFSETS;
inline constexpr auto RC = p3_keccak::ROUND_CONSTANTS;

inline constexpr auto RC_BITS = [] {
  std::array<std::array<std::uint8_t, 64>, NUM_ROUNDS> bits{};
  for (std::size_t round = 0; round < NUM_ROUNDS; ++round)
    for (std::size_t bit = 0; bit < 64; ++bit)
      bits[round][bit] =
          static_cast<std::uint8_t>((RC[round] >> bit) & 1U);
  return bits;
}();

} // namespace p3_keccak_air
