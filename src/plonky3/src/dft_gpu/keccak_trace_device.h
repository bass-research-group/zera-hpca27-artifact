#pragma once

#include "babybear_device.h"

#include <cstddef>
#include <cstdint>

namespace gpu_keccak_trace {

static constexpr size_t NUM_ROUNDS = 24;
static constexpr size_t WIDTH = 2633;
static constexpr size_t STEP_FLAGS_OFFSET = 0;
static constexpr size_t EXPORT_OFFSET = 24;
static constexpr size_t PREIMAGE_OFFSET = 25;
static constexpr size_t A_OFFSET = 125;
static constexpr size_t C_OFFSET = 225;
static constexpr size_t C_PRIME_OFFSET = 545;
static constexpr size_t A_PRIME_OFFSET = 865;
static constexpr size_t A_PRIME_PRIME_OFFSET = 2465;
static constexpr size_t A_PRIME_PRIME_0_0_BITS_OFFSET = 2565;
static constexpr size_t A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET = 2629;

static constexpr uint8_t ROTATION[5][5] = {
    {0, 36, 3, 41, 18}, {1, 44, 10, 45, 2},
    {62, 6, 43, 15, 61}, {28, 55, 25, 21, 56},
    {27, 20, 39, 8, 14}};

static constexpr uint64_t ROUND_CONSTANTS[NUM_ROUNDS] = {
    0x0000000000000001ULL, 0x0000000000008082ULL,
    0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL,
    0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL,
    0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL,
    0x0000000080000001ULL, 0x8000000080008008ULL};

static inline uint64_t rotate_left(uint64_t value, size_t amount) {
  return amount == 0 ? value
                     : (value << amount) | (value >> (64 - amount));
}

static inline size_t word_limb(size_t y, size_t x, size_t limb) {
  return (y * 5 + x) * 4 + limb;
}

static inline void write_limbs(uint32_t *row, size_t offset, size_t y,
                               size_t x, uint64_t value,
                               const uint32_t *u16_monty) {
  for (size_t limb = 0; limb < 4; ++limb)
    row[offset + word_limb(y, x, limb)] =
        u16_monty[uint16_t(value >> (16 * limb))];
}

static inline void write_bits(uint32_t *destination, uint64_t value) {
  const uint32_t one = bb::to_monty(1);
  for (size_t bit = 0; bit < 64; ++bit)
    destination[bit] = ((value >> bit) & 1U) != 0 ? one : 0;
}

static inline void generate_block(const uint64_t *input,
                                  const uint32_t *u16_monty,
                                  uint32_t *rows, size_t row_count) {
  uint64_t initial[25];
  uint64_t state[25];
  for (size_t lane = 0; lane < 25; ++lane) {
    initial[lane] = input ? input[lane] : 0;
    state[lane] = initial[lane];
  }
  const uint32_t one = bb::to_monty(1);

  for (size_t round = 0; round < row_count; ++round) {
    uint32_t *row = rows + round * WIDTH;
    for (size_t flag = 0; flag < NUM_ROUNDS; ++flag)
      row[STEP_FLAGS_OFFSET + flag] = flag == round ? one : 0;
    row[EXPORT_OFFSET] = 0;
    for (size_t y = 0; y < 5; ++y)
      for (size_t x = 0; x < 5; ++x) {
        write_limbs(row, PREIMAGE_OFFSET, y, x, initial[x + 5 * y],
                    u16_monty);
        write_limbs(row, A_OFFSET, y, x, state[x + 5 * y],
                    u16_monty);
      }

    uint64_t parity[5]{};
    for (size_t x = 0; x < 5; ++x)
      for (size_t y = 0; y < 5; ++y)
        parity[x] ^= state[x + 5 * y];
    for (size_t x = 0; x < 5; ++x)
      write_bits(row + C_OFFSET + x * 64, parity[x]);

    uint64_t c_prime[5];
    for (size_t x = 0; x < 5; ++x)
      c_prime[x] =
          parity[x] ^ parity[(x + 4) % 5] ^
          rotate_left(parity[(x + 1) % 5], 1);
    for (size_t x = 0; x < 5; ++x)
      write_bits(row + C_PRIME_OFFSET + x * 64, c_prime[x]);

    for (size_t x = 0; x < 5; ++x)
      for (size_t y = 0; y < 5; ++y) {
        state[x + 5 * y] ^= parity[x] ^ c_prime[x];
        write_bits(row + A_PRIME_OFFSET + (y * 5 + x) * 64,
                   state[x + 5 * y]);
      }

    uint64_t rotated[25]{};
    for (size_t x = 0; x < 5; ++x)
      for (size_t y = 0; y < 5; ++y)
        rotated[y + 5 * ((2 * x + 3 * y) % 5)] =
            rotate_left(state[x + 5 * y], ROTATION[x][y]);
    for (size_t x = 0; x < 5; ++x)
      for (size_t y = 0; y < 5; ++y)
        state[x + 5 * y] =
            rotated[x + 5 * y] ^
            ((~rotated[(x + 1) % 5 + 5 * y]) &
             rotated[(x + 2) % 5 + 5 * y]);

    for (size_t x = 0; x < 5; ++x)
      for (size_t y = 0; y < 5; ++y)
        write_limbs(row, A_PRIME_PRIME_OFFSET, y, x,
                    state[x + 5 * y], u16_monty);
    write_bits(row + A_PRIME_PRIME_0_0_BITS_OFFSET, state[0]);
    state[0] ^= ROUND_CONSTANTS[round];
    for (size_t limb = 0; limb < 4; ++limb)
      row[A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET + limb] =
          u16_monty[uint16_t(state[0] >> (16 * limb))];
  }
}

} // namespace gpu_keccak_trace
