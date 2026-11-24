#pragma once

#include <cstddef>

namespace p3_poseidon2_air {

inline constexpr std::size_t WIDTH = 16;
inline constexpr std::size_t SBOX_REGISTERS = 1;
inline constexpr std::size_t HALF_FULL_ROUNDS = 4;
inline constexpr std::size_t PARTIAL_ROUNDS = 13;
inline constexpr std::size_t VECTOR_LEN = 8;

inline constexpr std::size_t INPUTS_OFFSET = 0;
inline constexpr std::size_t BEGINNING_FULL_ROUNDS_OFFSET = 16;
inline constexpr std::size_t FULL_ROUND_WIDTH =
    WIDTH * SBOX_REGISTERS + WIDTH;
inline constexpr std::size_t PARTIAL_ROUNDS_OFFSET =
    BEGINNING_FULL_ROUNDS_OFFSET +
    HALF_FULL_ROUNDS * FULL_ROUND_WIDTH;
inline constexpr std::size_t PARTIAL_ROUND_WIDTH =
    SBOX_REGISTERS + 1;
inline constexpr std::size_t ENDING_FULL_ROUNDS_OFFSET =
    PARTIAL_ROUNDS_OFFSET + PARTIAL_ROUNDS * PARTIAL_ROUND_WIDTH;
inline constexpr std::size_t NUM_POSEIDON2_COLS =
    ENDING_FULL_ROUNDS_OFFSET +
    HALF_FULL_ROUNDS * FULL_ROUND_WIDTH;
inline constexpr std::size_t NUM_VECTORIZED_POSEIDON2_COLS =
    NUM_POSEIDON2_COLS * VECTOR_LEN;

static_assert(NUM_POSEIDON2_COLS == 298);
static_assert(NUM_VECTORIZED_POSEIDON2_COLS == 2384);

constexpr std::size_t beginning_sbox(std::size_t round,
                                     std::size_t state) {
  return BEGINNING_FULL_ROUNDS_OFFSET +
         round * FULL_ROUND_WIDTH + state;
}
constexpr std::size_t beginning_post(std::size_t round,
                                    std::size_t state) {
  return BEGINNING_FULL_ROUNDS_OFFSET +
         round * FULL_ROUND_WIDTH + WIDTH + state;
}
constexpr std::size_t partial_sbox(std::size_t round) {
  return PARTIAL_ROUNDS_OFFSET + round * PARTIAL_ROUND_WIDTH;
}
constexpr std::size_t partial_post_sbox(std::size_t round) {
  return partial_sbox(round) + 1;
}
constexpr std::size_t ending_sbox(std::size_t round,
                                  std::size_t state) {
  return ENDING_FULL_ROUNDS_OFFSET +
         round * FULL_ROUND_WIDTH + state;
}
constexpr std::size_t ending_post(std::size_t round,
                                 std::size_t state) {
  return ENDING_FULL_ROUNDS_OFFSET +
         round * FULL_ROUND_WIDTH + WIDTH + state;
}

} // namespace p3_poseidon2_air
