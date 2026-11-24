#pragma once

#include "p3_keccak/permutation.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>

namespace p3_keccak {

struct Keccak256Hash {
  template <std::ranges::input_range R>
    requires std::convertible_to<std::ranges::range_reference_t<R>,
                                 std::uint8_t>
  std::array<std::uint8_t, 32> hash_iter(R &&input) const {
    constexpr std::size_t rate_bytes = 136;
    KeccakState state{};
    std::array<std::uint8_t, rate_bytes> block{};
    std::size_t used = 0;

    for (auto &&item : input) {
      block[used++] = static_cast<std::uint8_t>(item);
      if (used == rate_bytes) {
        absorb_block(state, block);
        keccak_f(state);
        block.fill(0);
        used = 0;
      }
    }

    block[used] ^= 0x01U;
    block[rate_bytes - 1] ^= 0x80U;
    absorb_block(state, block);
    keccak_f(state);

    std::array<std::uint8_t, 32> output{};
    for (std::size_t i = 0; i < output.size(); ++i)
      output[i] = static_cast<std::uint8_t>(
          state[i / 8] >> (8 * (i % 8)));
    return output;
  }

 private:
  static void absorb_block(
      KeccakState &state,
      const std::array<std::uint8_t, 136> &block) {
    for (std::size_t i = 0; i < block.size(); ++i)
      state[i / 8] ^=
          static_cast<std::uint64_t>(block[i]) << (8 * (i % 8));
  }
};

} // namespace p3_keccak
