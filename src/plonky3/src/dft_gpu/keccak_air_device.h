#pragma once

#include "babybear_device.h"

#include <cstddef>
#include <cstdint>

namespace gpu_keccak_air {

static constexpr size_t NUM_ROUNDS = 24;
static constexpr size_t U64_LIMBS = 4;
static constexpr size_t BITS_PER_LIMB = 16;
static constexpr size_t WIDTH = 2633;
static constexpr size_t CONSTRAINTS = 3182;
static_assert(24 + 24 + 200 + 2 + 640 + 1700 + 320 + 100 + 64 + 4 + 4 +
                  100 ==
              CONSTRAINTS);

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

static inline uint32_t one() { return bb::to_monty(1); }
static inline uint32_t two() { return bb::fadd(one(), one()); }
static inline uint32_t four() { return bb::fadd(two(), two()); }

static inline uint32_t xor2(uint32_t left, uint32_t right) {
  const uint32_t product = bb::fmul(left, right);
  return bb::fsub(bb::fadd(left, right), bb::fadd(product, product));
}

static inline uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
  return xor2(xor2(a, b), c);
}

static inline uint32_t andn(uint32_t a, uint32_t b) {
  return bb::fmul(bb::fsub(one(), a), b);
}

static inline size_t word_limb(size_t y, size_t x, size_t limb) {
  return (y * 5 + x) * U64_LIMBS + limb;
}

static inline size_t bit_index(size_t x, size_t bit) {
  return x * 64 + bit;
}

static inline uint32_t preimage(const uint32_t *row, size_t y, size_t x,
                                size_t limb) {
  return row[PREIMAGE_OFFSET + word_limb(y, x, limb)];
}

static inline uint32_t a(const uint32_t *row, size_t y, size_t x,
                         size_t limb) {
  return row[A_OFFSET + word_limb(y, x, limb)];
}

static inline uint32_t c(const uint32_t *row, size_t x, size_t bit) {
  return row[C_OFFSET + bit_index(x, bit)];
}

static inline uint32_t c_prime(const uint32_t *row, size_t x, size_t bit) {
  return row[C_PRIME_OFFSET + bit_index(x, bit)];
}

static inline uint32_t a_prime(const uint32_t *row, size_t y, size_t x,
                               size_t bit) {
  return row[A_PRIME_OFFSET + (y * 5 + x) * 64 + bit];
}

static inline uint32_t a_prime_prime(const uint32_t *row, size_t y,
                                     size_t x, size_t limb) {
  return row[A_PRIME_PRIME_OFFSET + word_limb(y, x, limb)];
}

static inline uint32_t b(const uint32_t *row, size_t x, size_t y,
                         size_t bit) {
  const size_t source_x = (x + 3 * y) % 5;
  const size_t source_y = x;
  const size_t rotation = ROTATION[source_x][source_y];
  return a_prime(row, source_y, source_x, (bit + 64 - rotation) % 64);
}

static inline uint32_t a_prime_prime_prime(const uint32_t *row, size_t y,
                                           size_t x, size_t limb) {
  return y == 0 && x == 0
             ? row[A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET + limb]
             : a_prime_prime(row, y, x, limb);
}

struct Folder {
  const uint32_t *weights;
  uint32_t accumulators[4]{};
  size_t index = 0;

  inline void emit(uint32_t constraint) {
    for (size_t basis = 0; basis < 4; ++basis)
      accumulators[basis] =
          bb::fadd(accumulators[basis],
                   bb::fmul(constraint, weights[index * 4 + basis]));
    ++index;
  }
};

static inline void evaluate(const uint32_t *local, const uint32_t *next,
                            uint32_t is_first, uint32_t is_transition,
                            const uint32_t *weights, uint32_t *result) {
  Folder folder{weights};
  const uint32_t first_step = local[STEP_FLAGS_OFFSET];
  const uint32_t final_step =
      local[STEP_FLAGS_OFFSET + NUM_ROUNDS - 1];
  const uint32_t not_final_step = bb::fsub(one(), final_step);
  const uint32_t transition_and_not_final =
      bb::fmul(is_transition, not_final_step);

  folder.emit(bb::fmul(
      is_first, bb::fsub(local[STEP_FLAGS_OFFSET], one())));
  for (size_t round = 1; round < NUM_ROUNDS; ++round)
    folder.emit(
        bb::fmul(is_first, local[STEP_FLAGS_OFFSET + round]));

  for (size_t round = 0; round < NUM_ROUNDS; ++round)
    folder.emit(bb::fmul(
        is_transition,
        bb::fsub(local[STEP_FLAGS_OFFSET + round],
                 next[STEP_FLAGS_OFFSET + (round + 1) % NUM_ROUNDS])));

  for (size_t y = 0; y < 5; ++y)
    for (size_t x = 0; x < 5; ++x)
      for (size_t limb = 0; limb < U64_LIMBS; ++limb) {
        folder.emit(bb::fmul(
            first_step,
            bb::fsub(preimage(local, y, x, limb),
                     a(local, y, x, limb))));
        folder.emit(bb::fmul(
            transition_and_not_final,
            bb::fsub(preimage(local, y, x, limb),
                     preimage(next, y, x, limb))));
      }

  const uint32_t export_flag = local[EXPORT_OFFSET];
  folder.emit(bb::fmul(export_flag, bb::fsub(export_flag, one())));
  folder.emit(bb::fmul(not_final_step, export_flag));

  for (size_t x = 0; x < 5; ++x)
    for (size_t bit = 0; bit < 64; ++bit) {
      const uint32_t c_value = c(local, x, bit);
      folder.emit(bb::fmul(c_value, bb::fsub(c_value, one())));
      const uint32_t expected =
          xor3(c_value, c(local, (x + 4) % 5, bit),
               c(local, (x + 1) % 5, (bit + 63) % 64));
      folder.emit(bb::fsub(c_prime(local, x, bit), expected));
    }

  for (size_t x = 0; x < 5; ++x)
    for (size_t y = 0; y < 5; ++y) {
      for (size_t bit = 0; bit < 64; ++bit) {
        const uint32_t value = a_prime(local, y, x, bit);
        folder.emit(bb::fmul(value, bb::fsub(value, one())));
      }
      for (size_t limb = 0; limb < U64_LIMBS; ++limb) {
        uint32_t computed = 0;
        for (size_t bit = (limb + 1) * BITS_PER_LIMB;
             bit-- > limb * BITS_PER_LIMB;) {
          const uint32_t c_xor_c_prime =
              xor2(c(local, x, bit), c_prime(local, x, bit));
          computed =
              bb::fadd(bb::fadd(computed, computed),
                       xor2(a_prime(local, y, x, bit), c_xor_c_prime));
        }
        folder.emit(bb::fsub(computed, a(local, y, x, limb)));
      }
    }

  for (size_t x = 0; x < 5; ++x)
    for (size_t bit = 0; bit < 64; ++bit) {
      uint32_t sum = 0;
      for (size_t y = 0; y < 5; ++y)
        sum = bb::fadd(sum, a_prime(local, y, x, bit));
      const uint32_t diff = bb::fsub(sum, c_prime(local, x, bit));
      folder.emit(bb::fmul(
          bb::fmul(diff, bb::fsub(diff, two())),
          bb::fsub(diff, four())));
    }

  for (size_t y = 0; y < 5; ++y)
    for (size_t x = 0; x < 5; ++x)
      for (size_t limb = 0; limb < U64_LIMBS; ++limb) {
        uint32_t computed = 0;
        for (size_t bit = (limb + 1) * BITS_PER_LIMB;
             bit-- > limb * BITS_PER_LIMB;) {
          const uint32_t chi =
              xor2(b(local, x, y, bit),
                   andn(b(local, (x + 1) % 5, y, bit),
                        b(local, (x + 2) % 5, y, bit)));
          computed = bb::fadd(bb::fadd(computed, computed), chi);
        }
        folder.emit(
            bb::fsub(computed, a_prime_prime(local, y, x, limb)));
      }

  for (size_t bit = 0; bit < 64; ++bit) {
    const uint32_t value =
        local[A_PRIME_PRIME_0_0_BITS_OFFSET + bit];
    folder.emit(bb::fmul(value, bb::fsub(value, one())));
  }
  for (size_t limb = 0; limb < U64_LIMBS; ++limb) {
    uint32_t computed = 0;
    for (size_t bit = (limb + 1) * BITS_PER_LIMB;
         bit-- > limb * BITS_PER_LIMB;)
      computed = bb::fadd(
          bb::fadd(computed, computed),
          local[A_PRIME_PRIME_0_0_BITS_OFFSET + bit]);
    folder.emit(
        bb::fsub(computed, a_prime_prime(local, 0, 0, limb)));
  }

  for (size_t limb = 0; limb < U64_LIMBS; ++limb) {
    uint32_t computed = 0;
    for (size_t bit = (limb + 1) * BITS_PER_LIMB;
         bit-- > limb * BITS_PER_LIMB;) {
      uint32_t rc_bit = 0;
      for (size_t round = 0; round < NUM_ROUNDS; ++round)
        if (((ROUND_CONSTANTS[round] >> bit) & 1U) != 0)
          rc_bit =
              bb::fadd(rc_bit, local[STEP_FLAGS_OFFSET + round]);
      computed = bb::fadd(
          bb::fadd(computed, computed),
          xor2(rc_bit,
               local[A_PRIME_PRIME_0_0_BITS_OFFSET + bit]));
    }
    folder.emit(bb::fsub(
        computed,
        local[A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET + limb]));
  }

  for (size_t y = 0; y < 5; ++y)
    for (size_t x = 0; x < 5; ++x)
      for (size_t limb = 0; limb < U64_LIMBS; ++limb)
        folder.emit(bb::fmul(
            transition_and_not_final,
            bb::fsub(a_prime_prime_prime(local, y, x, limb),
                     a(next, y, x, limb))));

  for (size_t basis = 0; basis < 4; ++basis)
    result[basis] = folder.accumulators[basis];
}

} // namespace gpu_keccak_air
