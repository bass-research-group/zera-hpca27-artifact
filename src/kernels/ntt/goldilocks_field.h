// 64-bit Goldilocks field for Zera NTT (p = 2^64 - 2^32 + 1).
// Arithmetic matches the kitsune Goldilocks test (no __int128).
#pragma once
#include <cstdint>
#include <cstdlib>

namespace goldilocks {
constexpr uint64_t MODULUS = 0xffffffff00000001ull;
constexpr uint64_t GENERATOR = 7ull; // standard multiplicative generator

struct scalar_t {
  uint64_t val;

  scalar_t() = default;
  explicit scalar_t(uint64_t v) : val(v) {}

  static scalar_t zero() { return scalar_t(0); }
  static scalar_t one() { return scalar_t(1); }

  scalar_t operator+(scalar_t o) const {
    const uint64_t sum = val + o.val;
    const uint64_t r =
        (sum < val || sum < o.val || sum >= MODULUS) ? sum - MODULUS : sum;
    return scalar_t(r);
  }
  scalar_t operator-(scalar_t o) const {
    const uint64_t diff = val - o.val;
    return scalar_t((diff > val) ? diff + MODULUS : diff);
  }
  scalar_t operator*(scalar_t o) const {
    const uint32_t a0 = (uint32_t)val, a1 = (uint32_t)(val >> 32);
    const uint32_t b0 = (uint32_t)o.val, b1 = (uint32_t)(o.val >> 32);
    const uint64_t p0 = (uint64_t)a0 * b0, p1 = (uint64_t)a0 * b1,
                   p2 = (uint64_t)a1 * b0, p3 = (uint64_t)a1 * b1;
    const uint32_t cy =
        (uint32_t)(((p0 >> 32) + (uint32_t)p1 + (uint32_t)p2) >> 32);
    const uint64_t x = p0 + (p1 << 32) + (p2 << 32);
    const uint64_t y = p3 + (p1 >> 32) + (p2 >> 32) + cy;
    const uint32_t c0 = (uint32_t)x, c1 = (uint32_t)(x >> 32), c2 = (uint32_t)y,
                   c3 = (uint32_t)(y >> 32);
    return (scalar_t(c0) - scalar_t(c2) - scalar_t(c3)) +
           (scalar_t((uint64_t)c1 << 32) + scalar_t((uint64_t)c2 << 32));
  }
  bool operator==(scalar_t o) const { return val == o.val; }
  bool operator!=(scalar_t o) const { return val != o.val; }

  scalar_t pow(int e) const {
    scalar_t b = *this, r = one();
    unsigned exp = e < 0 ? 0u : (unsigned)e;
    while (exp) {
      if (exp & 1u)
        r = r * b;
      b = b * b;
      exp >>= 1;
    }
    return r;
  }

  static scalar_t omega(int log_n) {
    // ω_{2^k} = g^{(p-1)/2^k}
    uint64_t exp = (MODULUS - 1ull) >> log_n;
    scalar_t b(GENERATOR), r = one();
    while (exp) {
      if (exp & 1ull)
        r = r * b;
      b = b * b;
      exp >>= 1;
    }
    return r;
  }

  static void rand_host_many(scalar_t *out, size_t n) {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; i++) {
      s = s * 6364136223846793005ull + 1;
      uint64_t v = s;
      if (v >= MODULUS)
        v -= MODULUS;
      out[i] = scalar_t(v);
    }
  }
};
} // namespace goldilocks
