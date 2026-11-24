#pragma once

#include "babybear_device.h"

#include <cstddef>
#include <cstdint>

namespace gpu_sha256 {

inline constexpr uint32_t INITIAL[8] = {
    0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
    0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
};

inline constexpr uint32_t K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

static inline __attribute__((always_inline)) uint32_t rotr(uint32_t x,
                                                           unsigned n) {
  return (x >> n) | (x << (32U - n));
}

static inline __attribute__((always_inline)) void
compress(uint32_t state[8], uint32_t schedule[64]) {
  for (size_t i = 16; i < 64; ++i) {
    const uint32_t x = schedule[i - 15];
    const uint32_t y = schedule[i - 2];
    const uint32_t s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3U);
    const uint32_t s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10U);
    schedule[i] = schedule[i - 16] + s0 + schedule[i - 7] + s1;
  }

  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (size_t i = 0; i < 64; ++i) {
    const uint32_t sum1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const uint32_t choice = (e & f) ^ (~e & g);
    const uint32_t t1 = h + sum1 + choice + K[i] + schedule[i];
    const uint32_t sum0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = sum0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

static inline __attribute__((always_inline)) void store_digest(
    const uint32_t state[8], uint8_t *out) {
  for (size_t i = 0; i < 8; ++i) {
    out[4 * i] = uint8_t(state[i] >> 24U);
    out[4 * i + 1] = uint8_t(state[i] >> 16U);
    out[4 * i + 2] = uint8_t(state[i] >> 8U);
    out[4 * i + 3] = uint8_t(state[i]);
  }
}

static inline __attribute__((always_inline)) uint8_t padded_byte(
    const uint8_t *input, size_t input_len, size_t padded_len, size_t index) {
  if (index < input_len)
    return input[index];
  if (index == input_len)
    return 0x80U;
  if (index >= padded_len - 8) {
    const uint64_t bits = uint64_t(input_len) * 8U;
    return uint8_t(bits >> (8U * unsigned(padded_len - 1 - index)));
  }
  return 0;
}

static inline void hash_bytes(const uint8_t *input, size_t input_len,
                              uint8_t *out) {
  uint32_t state[8];
  for (size_t i = 0; i < 8; ++i)
    state[i] = INITIAL[i];
  const size_t padded_len = ((input_len + 9 + 63) / 64) * 64;
  for (size_t block = 0; block < padded_len; block += 64) {
    uint32_t schedule[64];
    for (size_t word = 0; word < 16; ++word) {
      uint32_t value = 0;
      for (size_t byte = 0; byte < 4; ++byte) {
        const size_t index = block + 4 * word + byte;
        value = (value << 8U) |
                padded_byte(input, input_len, padded_len, index);
      }
      schedule[word] = value;
    }
    compress(state, schedule);
  }
  store_digest(state, out);
}

// Hash Montgomery BabyBear values as their canonical four little-endian bytes.
static inline void hash_babybear_row(const uint32_t *row, size_t width,
                                     uint8_t *out) {
  const size_t input_len = width * 4;
  const size_t padded_len = ((input_len + 9 + 63) / 64) * 64;
  uint32_t state[8];
  for (size_t i = 0; i < 8; ++i)
    state[i] = INITIAL[i];

  for (size_t block = 0; block < padded_len; block += 64) {
    uint32_t schedule[64];
    for (size_t word = 0; word < 16; ++word) {
      uint32_t value = 0;
      for (size_t byte = 0; byte < 4; ++byte) {
        const size_t index = block + 4 * word + byte;
        uint8_t encoded;
        if (index < input_len) {
          const uint32_t canonical = bb::monty_reduce(row[index / 4]);
          encoded = uint8_t(canonical >> (8U * unsigned(index & 3U)));
        } else if (index == input_len) {
          encoded = 0x80U;
        } else if (index >= padded_len - 8) {
          const uint64_t bits = uint64_t(input_len) * 8U;
          encoded =
              uint8_t(bits >> (8U * unsigned(padded_len - 1 - index)));
        } else {
          encoded = 0;
        }
        value = (value << 8U) | encoded;
      }
      schedule[word] = value;
    }
    compress(state, schedule);
  }
  store_digest(state, out);
}

} // namespace gpu_sha256
