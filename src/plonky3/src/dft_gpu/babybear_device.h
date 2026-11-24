#pragma once

// Plain BabyBear Montgomery arithmetic for Kitsune device TUs.
// Matches include/p3_baby_bear/baby_bear.hpp / MontyField31.

#include <cstddef>
#include <cstdint>

namespace bb {

inline constexpr uint32_t PRIME = 0x78000001u;
inline constexpr uint32_t MONTY_MU = 0x88000001u;
inline constexpr uint32_t TWO_ADIC_GEN[28] = {
    0x1,        0x78000000, 0x67055c21, 0x5ee99486, 0x0bb4c4e4, 0x2d4cc4da,
    0x669d6090, 0x17b56c64, 0x67456167, 0x688442f9, 0x145e952d, 0x4fe61226,
    0x4c734715, 0x11c33e2a, 0x62c3d2b1, 0x77cad399, 0x54c131f4, 0x4cabd6a6,
    0x5cf5713f, 0x3e9430e8, 0x0ba067a3, 0x18adc27d, 0x21fd55bc, 0x4b859b3d,
    0x3bd57996, 0x4483d85a, 0x3a26eef8, 0x1a427a41};

static inline __attribute__((always_inline)) uint32_t monty_reduce(uint64_t x) {
  const uint64_t t = uint32_t(x * MONTY_MU);
  const uint64_t u = t * PRIME;
  if (x >= u)
    return uint32_t((x - u) >> 32);
  return uint32_t((x - u) >> 32) + PRIME;
}

// Canonical -> Montgomery: (v * 2^32) mod p.  Do NOT use monty_reduce here;
// that implements the Montgomery REDC step used by multiplication.
static inline __attribute__((always_inline)) uint32_t to_monty(uint32_t v) {
  return static_cast<uint32_t>(
      (static_cast<unsigned __int128>(v % PRIME) << 32) % PRIME);
}

static inline __attribute__((always_inline)) uint32_t fadd(uint32_t a,
                                                          uint32_t b) {
  uint32_t s = a + b;
  if (s >= PRIME)
    s -= PRIME;
  return s;
}

static inline __attribute__((always_inline)) uint32_t fsub(uint32_t a,
                                                          uint32_t b) {
  return a >= b ? a - b : a + PRIME - b;
}

static inline __attribute__((always_inline)) uint32_t fmul(uint32_t a,
                                                          uint32_t b) {
  return monty_reduce((uint64_t)a * b);
}

static inline uint32_t fpow(uint32_t a, uint64_t e) {
  uint32_t p = to_monty(1);
  uint32_t c = a;
  while (e) {
    if (e & 1)
      p = fmul(p, c);
    c = fmul(c, c);
    e >>= 1;
  }
  return p;
}

static inline uint32_t finv(uint32_t a) { return fpow(a, PRIME - 2); }

static inline uint32_t exp_power_of_2(uint32_t x, size_t power_log) {
  while (power_log-- != 0)
    x = fmul(x, x);
  return x;
}

static inline size_t reverse_bits_len(size_t value, size_t bit_len) {
  if (bit_len == 0)
    return 0;
  size_t result = 0;
  for (size_t i = 0; i < bit_len; ++i) {
    result = (result << 1) | (value & 1);
    value >>= 1;
  }
  return result;
}

static inline void reverse_slice_index_bits(uint32_t *values, size_t n) {
  if (n <= 1)
    return;
  size_t log_n = 0;
  for (size_t t = n; t > 1; t >>= 1)
    ++log_n;
  for (size_t i = 0; i < n; ++i) {
    const size_t j = reverse_bits_len(i, log_n);
    if (i < j) {
      const uint32_t tmp = values[i];
      values[i] = values[j];
      values[j] = tmp;
    }
  }
}

} // namespace bb
