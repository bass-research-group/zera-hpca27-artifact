#pragma once

#include "p3_air/utils.hpp"
#include "p3_keccak_air/columns.hpp"
#include "p3_matrix/dense.hpp"
#include "p3_util/integer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <span>
#include <utility>
#include <vector>

namespace p3_keccak_air {

namespace detail {
inline std::size_t next_power_of_two(std::size_t value) {
  if (value <= 1)
    return 1;
  if (value > (std::size_t{1} <<
               (std::numeric_limits<std::size_t>::digits - 1)))
    throw std::overflow_error("Keccak trace row count overflow");
  return std::bit_ceil(value);
}
} // namespace detail

using KeccakState = p3_keccak::KeccakState;

inline void keccak_f_round(KeccakState &state, std::size_t round) {
  if (round >= NUM_ROUNDS)
    throw std::out_of_range("Keccak round index out of range");
  p3_keccak::keccak_f_round(state, round);
}

inline void keccak_f(KeccakState &state) {
  p3_keccak::keccak_f(state);
}

template <p3_field::PrimeField64 F>
void generate_trace_row_for_round(KeccakColsView<F> row,
                                  std::size_t round,
                                  KeccakState &state) {
  std::ranges::fill(row.step_flags(), p3_field::zero<F>());
  row.export_flag() = p3_field::zero<F>();
  row.step_flags()[round] = p3_field::one<F>();

  std::array<std::uint64_t, 5> parity{};
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      parity[x] ^= state[x + 5 * y];
  for (std::size_t x = 0; x < 5; ++x) {
    const auto bits = p3_air::u64_to_bits_le<F>(parity[x]);
    for (std::size_t bit = 0; bit < 64; ++bit)
      row.c(x, bit) = bits[bit];
  }

  std::array<std::uint64_t, 5> c_prime{};
  for (std::size_t x = 0; x < 5; ++x)
    c_prime[x] = parity[x] ^ parity[(x + 4) % 5] ^
                 std::rotl(parity[(x + 1) % 5], 1);
  for (std::size_t x = 0; x < 5; ++x) {
    const auto bits = p3_air::u64_to_bits_le<F>(c_prime[x]);
    for (std::size_t bit = 0; bit < 64; ++bit)
      row.c_prime(x, bit) = bits[bit];
  }

  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y) {
      state[x + 5 * y] ^= parity[x] ^ c_prime[x];
      const auto bits = p3_air::u64_to_bits_le<F>(state[x + 5 * y]);
      for (std::size_t bit = 0; bit < 64; ++bit)
        row.a_prime(y, x, bit) = bits[bit];
    }

  KeccakState rotated{};
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      rotated[y + 5 * ((2 * x + 3 * y) % 5)] =
          std::rotl(state[x + 5 * y],
                    static_cast<int>(R[x][y]));
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      state[x + 5 * y] =
          rotated[x + 5 * y] ^
          ((~rotated[(x + 1) % 5 + 5 * y]) &
           rotated[(x + 2) % 5 + 5 * y]);

  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y) {
      const auto limbs =
          p3_air::u64_to_16_bit_limbs<F>(state[x + 5 * y]);
      for (std::size_t limb = 0; limb < U64_LIMBS; ++limb)
        row.a_prime_prime(y, x, limb) = limbs[limb];
    }
  const auto lane_bits = p3_air::u64_to_bits_le<F>(state[0]);
  for (std::size_t bit = 0; bit < 64; ++bit)
    row.a_prime_prime_0_0_bit(bit) = lane_bits[bit];

  state[0] ^= RC[round];
  const auto output_limbs = p3_air::u64_to_16_bit_limbs<F>(state[0]);
  for (std::size_t limb = 0; limb < U64_LIMBS; ++limb)
    row.a_prime_prime_prime_0_0_limb(limb) = output_limbs[limb];
}

template <p3_field::PrimeField64 F>
void generate_trace_rows_for_perm(
    std::span<F> rows, const KeccakState &input) {
  if (rows.size() % NUM_KECCAK_COLS != 0)
    throw std::invalid_argument("Keccak trace block is not row aligned");
  const std::size_t row_count = rows.size() / NUM_KECCAK_COLS;
  if (row_count == 0 || row_count > NUM_ROUNDS)
    throw std::invalid_argument("Keccak permutation block needs 1..24 rows");

  KeccakState state = input;
  std::array<std::array<std::array<F, U64_LIMBS>, 5>, 5> initial{};
  for (std::size_t y = 0; y < 5; ++y)
    for (std::size_t x = 0; x < 5; ++x)
      initial[y][x] =
          p3_air::u64_to_16_bit_limbs<F>(state[x + 5 * y]);

  for (std::size_t round = 0; round < row_count; ++round) {
    KeccakColsView<F> row(rows.subspan(round * NUM_KECCAK_COLS,
                                       NUM_KECCAK_COLS));
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x)
        for (std::size_t limb = 0; limb < U64_LIMBS; ++limb) {
          row.preimage(y, x, limb) = initial[y][x][limb];
          if (round == 0)
            row.a(y, x, limb) = initial[y][x][limb];
          else {
            KeccakColsView<F> previous(rows.subspan(
                (round - 1) * NUM_KECCAK_COLS, NUM_KECCAK_COLS));
            row.a(y, x, limb) =
                previous.a_prime_prime_prime(y, x, limb);
          }
        }
    generate_trace_row_for_round(row, round, state);
  }
}

template <p3_field::PrimeField64 F>
p3_matrix::RowMajorMatrix<F>
generate_trace_rows(std::vector<KeccakState> inputs,
                    std::size_t extra_capacity_bits) {
  if (inputs.size() >
      std::numeric_limits<std::size_t>::max() / NUM_ROUNDS)
    throw std::overflow_error("Keccak trace row count overflow");
  const std::size_t real_rows = inputs.size() * NUM_ROUNDS;
  const std::size_t num_rows =
      real_rows == 0 ? 1 : detail::next_power_of_two(real_rows);
  if (num_rows >
      std::numeric_limits<std::size_t>::max() / NUM_KECCAK_COLS)
    throw std::overflow_error("Keccak trace allocation overflow");
  const std::size_t trace_length = num_rows * NUM_KECCAK_COLS;
  if (extra_capacity_bits >= std::numeric_limits<std::size_t>::digits ||
      trace_length >
          (std::numeric_limits<std::size_t>::max() >> extra_capacity_bits))
    throw std::overflow_error("Keccak trace LDE capacity overflow");

  p3_matrix::MatrixVector<F> values;
  values.reserve(trace_length << extra_capacity_bits);
  p3_matrix::resize_for_overwrite(values, trace_length);
  // This is the direct OpenCilk equivalent of Rust's parallel zip over
  // permutation-sized trace chunks. Each iteration owns a disjoint 24-row
  // block of `values`.
  cilk_for (std::size_t input = 0; input < inputs.size(); ++input) {
    generate_trace_rows_for_perm<F>(
        std::span<F>(values).subspan(
            input * NUM_ROUNDS * NUM_KECCAK_COLS,
            NUM_ROUNDS * NUM_KECCAK_COLS),
        inputs[input]);
  }

  if (real_rows < num_rows) {
    std::vector<F> zero_block(NUM_ROUNDS * NUM_KECCAK_COLS,
                              p3_field::zero<F>());
    generate_trace_rows_for_perm<F>(zero_block, KeccakState{});
    for (std::size_t row = real_rows; row < num_rows; ++row) {
      const std::size_t zero_round = (row - real_rows) % NUM_ROUNDS;
      std::ranges::copy(
          std::span<const F>(zero_block).subspan(
              zero_round * NUM_KECCAK_COLS, NUM_KECCAK_COLS),
          values.begin() +
              static_cast<std::ptrdiff_t>(row * NUM_KECCAK_COLS));
    }
  }
  return p3_matrix::RowMajorMatrix<F>(std::move(values),
                                       NUM_KECCAK_COLS);
}

} // namespace p3_keccak_air
