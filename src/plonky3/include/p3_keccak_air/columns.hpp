#pragma once

#include "p3_keccak_air/constants.hpp"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace p3_keccak_air {

inline constexpr std::size_t STEP_FLAGS_OFFSET = 0;
inline constexpr std::size_t EXPORT_OFFSET = STEP_FLAGS_OFFSET + NUM_ROUNDS;
inline constexpr std::size_t PREIMAGE_OFFSET = EXPORT_OFFSET + 1;
inline constexpr std::size_t A_OFFSET = PREIMAGE_OFFSET + 25 * U64_LIMBS;
inline constexpr std::size_t C_OFFSET = A_OFFSET + 25 * U64_LIMBS;
inline constexpr std::size_t C_PRIME_OFFSET = C_OFFSET + 5 * 64;
inline constexpr std::size_t A_PRIME_OFFSET = C_PRIME_OFFSET + 5 * 64;
inline constexpr std::size_t A_PRIME_PRIME_OFFSET =
    A_PRIME_OFFSET + 25 * 64;
inline constexpr std::size_t A_PRIME_PRIME_0_0_BITS_OFFSET =
    A_PRIME_PRIME_OFFSET + 25 * U64_LIMBS;
inline constexpr std::size_t A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET =
    A_PRIME_PRIME_0_0_BITS_OFFSET + 64;
inline constexpr std::size_t NUM_KECCAK_COLS =
    A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET + U64_LIMBS;

static_assert(NUM_KECCAK_COLS == 2633);

template <class T> class KeccakColsView {
 public:
  explicit KeccakColsView(std::span<T> columns) : columns_(columns) {
    if (columns.size() != NUM_KECCAK_COLS)
      throw std::invalid_argument("Keccak row has the wrong width");
  }

  [[nodiscard]] std::span<T> step_flags() const {
    return columns_.subspan(STEP_FLAGS_OFFSET, NUM_ROUNDS);
  }
  [[nodiscard]] T &export_flag() const { return columns_[EXPORT_OFFSET]; }
  [[nodiscard]] T &preimage(std::size_t y, std::size_t x,
                            std::size_t limb) const {
    return columns_[PREIMAGE_OFFSET + word_limb_index(y, x, limb)];
  }
  [[nodiscard]] T &a(std::size_t y, std::size_t x,
                     std::size_t limb) const {
    return columns_[A_OFFSET + word_limb_index(y, x, limb)];
  }
  [[nodiscard]] T &c(std::size_t x, std::size_t bit) const {
    return columns_[C_OFFSET + bit_index(x, bit)];
  }
  [[nodiscard]] T &c_prime(std::size_t x, std::size_t bit) const {
    return columns_[C_PRIME_OFFSET + bit_index(x, bit)];
  }
  [[nodiscard]] T &a_prime(std::size_t y, std::size_t x,
                           std::size_t bit) const {
    check_xy(y, x);
    if (bit >= 64)
      throw std::out_of_range("Keccak bit index out of range");
    return columns_[A_PRIME_OFFSET + (y * 5 + x) * 64 + bit];
  }
  [[nodiscard]] T &a_prime_prime(std::size_t y, std::size_t x,
                                 std::size_t limb) const {
    return columns_[A_PRIME_PRIME_OFFSET + word_limb_index(y, x, limb)];
  }
  [[nodiscard]] T &a_prime_prime_0_0_bit(std::size_t bit) const {
    if (bit >= 64)
      throw std::out_of_range("Keccak bit index out of range");
    return columns_[A_PRIME_PRIME_0_0_BITS_OFFSET + bit];
  }
  [[nodiscard]] T &a_prime_prime_prime_0_0_limb(
      std::size_t limb) const {
    if (limb >= U64_LIMBS)
      throw std::out_of_range("Keccak limb index out of range");
    return columns_[A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET + limb];
  }

  [[nodiscard]] T &b(std::size_t x, std::size_t y,
                     std::size_t bit) const {
    check_xy(x, y);
    if (bit >= 64)
      throw std::out_of_range("Keccak bit index out of range");
    const std::size_t source_x = (x + 3 * y) % 5;
    const std::size_t source_y = x;
    const std::size_t rotation = R[source_x][source_y];
    return a_prime(source_y, source_x,
                   (bit + 64 - rotation) % 64);
  }

  [[nodiscard]] T &a_prime_prime_prime(std::size_t y, std::size_t x,
                                       std::size_t limb) const {
    return y == 0 && x == 0
               ? a_prime_prime_prime_0_0_limb(limb)
               : a_prime_prime(y, x, limb);
  }

 private:
  static void check_xy(std::size_t y, std::size_t x) {
    if (y >= 5 || x >= 5)
      throw std::out_of_range("Keccak lane index out of range");
  }
  static std::size_t word_limb_index(std::size_t y, std::size_t x,
                                     std::size_t limb) {
    check_xy(y, x);
    if (limb >= U64_LIMBS)
      throw std::out_of_range("Keccak limb index out of range");
    return (y * 5 + x) * U64_LIMBS + limb;
  }
  static std::size_t bit_index(std::size_t x, std::size_t bit) {
    if (x >= 5 || bit >= 64)
      throw std::out_of_range("Keccak bit index out of range");
    return x * 64 + bit;
  }

  std::span<T> columns_;
};

inline constexpr std::size_t input_limb(std::size_t index) {
  if (index >= RATE_LIMBS)
    throw std::out_of_range("Keccak rate limb index out of range");
  const std::size_t lane = index / U64_LIMBS;
  const std::size_t limb = index % U64_LIMBS;
  const std::size_t y = lane / 5;
  const std::size_t x = lane % 5;
  return PREIMAGE_OFFSET + (y * 5 + x) * U64_LIMBS + limb;
}

inline constexpr std::size_t output_limb(std::size_t index) {
  if (index >= RATE_LIMBS)
    throw std::out_of_range("Keccak rate limb index out of range");
  const std::size_t lane = index / U64_LIMBS;
  const std::size_t limb = index % U64_LIMBS;
  const std::size_t y = lane / 5;
  const std::size_t x = lane % 5;
  return y == 0 && x == 0
             ? A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET + limb
             : A_PRIME_PRIME_OFFSET + (y * 5 + x) * U64_LIMBS + limb;
}

} // namespace p3_keccak_air
