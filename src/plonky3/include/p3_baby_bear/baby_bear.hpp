#pragma once

#include "p3_field/extension.hpp"
#include "p3_monty_31/monty_31.hpp"
#include <array>
#include <cstring>
#include <optional>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace p3_baby_bear {

struct BabyBearParameters {
  inline static constexpr std::uint32_t PRIME = 0x78000001;
  inline static constexpr std::uint32_t MONTY_BITS = 32;
  inline static constexpr std::uint32_t MONTY_MU = 0x88000001;
  inline static constexpr std::uint32_t GENERATOR = 31;
  inline static constexpr std::size_t TWO_ADICITY = 27;
  inline static constexpr std::array<std::uint32_t, 28> TWO_ADIC_GENERATORS = {
      0x1,        0x78000000, 0x67055c21, 0x5ee99486, 0x0bb4c4e4, 0x2d4cc4da,
      0x669d6090, 0x17b56c64, 0x67456167, 0x688442f9, 0x145e952d, 0x4fe61226,
      0x4c734715, 0x11c33e2a, 0x62c3d2b1, 0x77cad399, 0x54c131f4, 0x4cabd6a6,
      0x5cf5713f, 0x3e9430e8, 0x0ba067a3, 0x18adc27d, 0x21fd55bc, 0x4b859b3d,
      0x3bd57996, 0x4483d85a, 0x3a26eef8, 0x1a427a41};
  template <std::size_t D>
  inline static constexpr std::uint32_t W = D == 4 ? 11 : 0;
  template <std::size_t D>
  inline static constexpr std::uint32_t DTH_ROOT = D == 4 ? 1728404513 : 0;
  template <std::size_t D>
  inline static constexpr std::array<std::uint32_t, D> EXT_GENERATOR = [] {
    std::array<std::uint32_t, D> result{};
    if constexpr (D == 4)
      result = {8, 1, 0, 0};
    return result;
  }();
  template <std::size_t D>
  inline static constexpr std::size_t EXT_TWO_ADICITY = D == 4 ? 29 : 0;
  template <std::size_t D>
  inline static constexpr std::array<std::array<std::uint32_t, D>, 2>
      TWO_ADIC_EXTENSION_GENERATORS = [] {
        std::array<std::array<std::uint32_t, D>, 2> result{};
        if constexpr (D == 4)
          result = {{{0, 0, 1996171314, 0}, {0, 0, 0, 124907976}}};
        return result;
      }();
};

using BabyBear = p3_monty_31::MontyField31<BabyBearParameters>;

#if defined(__AVX2__)

class PackedBabyBearAVX2 {
public:
  using Value = BabyBear;
  static constexpr std::size_t WIDTH = 8;

  PackedBabyBearAVX2() noexcept : lanes_(_mm256_setzero_si256()) {}
  PackedBabyBearAVX2(BabyBear value) noexcept
      : lanes_(_mm256_set1_epi32(static_cast<int>(value.monty_value()))) {}

  static PackedBabyBearAVX2 broadcast(BabyBear value) noexcept {
    return PackedBabyBearAVX2(value);
  }

  template <class Fn> static PackedBabyBearAVX2 from_fn(Fn &&fn) {
    alignas(32) std::array<std::uint32_t, WIDTH> values;
    for (std::size_t lane = 0; lane < WIDTH; ++lane)
      values[lane] = fn(lane).monty_value();
    return from_vector(
        _mm256_load_si256(reinterpret_cast<const __m256i *>(values.data())));
  }

  BabyBear extract(std::size_t lane) const {
    if (lane >= WIDTH)
      throw std::out_of_range("packed BabyBear lane out of range");
    alignas(32) std::array<std::uint32_t, WIDTH> values;
    _mm256_store_si256(reinterpret_cast<__m256i *>(values.data()), lanes_);
    return BabyBear::from_monty_raw(values[lane]);
  }

  static PackedBabyBearAVX2 load_unaligned(const BabyBear *values) noexcept {
    __m256i lanes;
    std::memcpy(&lanes, values, sizeof(lanes));
    return from_vector(lanes);
  }

  void store_unaligned(BabyBear *values) const noexcept {
    std::memcpy(values, &lanes_, sizeof(lanes_));
  }

  PackedBabyBearAVX2 pow(std::uint64_t exponent) const {
    PackedBabyBearAVX2 product = one();
    PackedBabyBearAVX2 current = *this;
    while (exponent != 0) {
      if ((exponent & 1U) != 0)
        product *= current;
      current *= current;
      exponent >>= 1U;
    }
    return product;
  }

  std::optional<PackedBabyBearAVX2> try_inverse() const {
    for (std::size_t lane = 0; lane < WIDTH; ++lane)
      if (extract(lane) == BabyBear::zero())
        return std::nullopt;
    return pow(BabyBear::PRIME - 2);
  }

  PackedBabyBearAVX2 inverse() const {
    const auto result = try_inverse();
    if (!result)
      throw std::domain_error("cannot invert packed BabyBear containing zero");
    return *result;
  }

  static PackedBabyBearAVX2 zero() noexcept { return {}; }
  static PackedBabyBearAVX2 one() noexcept {
    return broadcast(BabyBear::one());
  }
  static PackedBabyBearAVX2 two() noexcept {
    return broadcast(BabyBear::two());
  }
  static PackedBabyBearAVX2 neg_one() noexcept {
    return broadcast(BabyBear::neg_one());
  }

  friend bool operator==(PackedBabyBearAVX2 a, PackedBabyBearAVX2 b) noexcept {
    const __m256i equal = _mm256_cmpeq_epi32(a.lanes_, b.lanes_);
    return _mm256_movemask_epi8(equal) == -1;
  }

  friend PackedBabyBearAVX2 operator+(PackedBabyBearAVX2 a,
                                      PackedBabyBearAVX2 b) noexcept {
    const __m256i sum = _mm256_add_epi32(a.lanes_, b.lanes_);
    const __m256i prime = packed_prime();
    return from_vector(_mm256_min_epu32(sum, _mm256_sub_epi32(sum, prime)));
  }

  friend PackedBabyBearAVX2 operator-(PackedBabyBearAVX2 a,
                                      PackedBabyBearAVX2 b) noexcept {
    const __m256i difference = _mm256_sub_epi32(a.lanes_, b.lanes_);
    const __m256i prime = packed_prime();
    return from_vector(
        _mm256_min_epu32(difference, _mm256_add_epi32(difference, prime)));
  }

  friend PackedBabyBearAVX2 operator-(PackedBabyBearAVX2 value) noexcept {
    const __m256i difference = _mm256_sub_epi32(packed_prime(), value.lanes_);
    return from_vector(_mm256_sign_epi32(difference, value.lanes_));
  }

  friend PackedBabyBearAVX2 operator*(PackedBabyBearAVX2 a,
                                      PackedBabyBearAVX2 b) noexcept {
    const __m256i a_odd = move_odd_to_even(a.lanes_);
    const __m256i b_odd = move_odd_to_even(b.lanes_);
    const __m256i reduced_even = monty_multiply_even(a.lanes_, b.lanes_);
    const __m256i reduced_odd = monty_multiply_even(a_odd, b_odd);
    const __m256i even_high = move_odd_to_even(reduced_even);
    const __m256i signed_result =
        _mm256_blend_epi32(even_high, reduced_odd, 0xaa);
    const __m256i corrected = _mm256_add_epi32(signed_result, packed_prime());
    return from_vector(_mm256_min_epu32(signed_result, corrected));
  }

  friend PackedBabyBearAVX2 operator/(PackedBabyBearAVX2 a,
                                      PackedBabyBearAVX2 b) {
    return a * b.inverse();
  }

  PackedBabyBearAVX2 &operator+=(PackedBabyBearAVX2 rhs) noexcept {
    return *this = *this + rhs;
  }
  PackedBabyBearAVX2 &operator-=(PackedBabyBearAVX2 rhs) noexcept {
    return *this = *this - rhs;
  }
  PackedBabyBearAVX2 &operator*=(PackedBabyBearAVX2 rhs) noexcept {
    return *this = *this * rhs;
  }
  PackedBabyBearAVX2 &operator/=(PackedBabyBearAVX2 rhs) {
    return *this = *this / rhs;
  }

private:
  struct RawTag {};
  explicit PackedBabyBearAVX2(__m256i lanes, RawTag) noexcept : lanes_(lanes) {}
  static PackedBabyBearAVX2 from_vector(__m256i lanes) noexcept {
    return PackedBabyBearAVX2(lanes, RawTag{});
  }
  static __m256i packed_prime() noexcept {
    return _mm256_set1_epi32(static_cast<int>(BabyBear::PRIME));
  }
  static __m256i packed_mu() noexcept {
    return _mm256_set1_epi32(static_cast<int>(BabyBearParameters::MONTY_MU));
  }
  static __m256i move_odd_to_even(__m256i value) noexcept {
    return _mm256_castps_si256(_mm256_movehdup_ps(_mm256_castsi256_ps(value)));
  }
  static __m256i monty_multiply_even(__m256i a, __m256i b) noexcept {
    const __m256i product = _mm256_mul_epu32(a, b);
    const __m256i quotient = _mm256_mul_epu32(product, packed_mu());
    const __m256i quotient_times_prime =
        _mm256_mul_epu32(quotient, packed_prime());
    return _mm256_sub_epi32(product, quotient_times_prime);
  }

  __m256i lanes_;
};

static_assert(p3_field::PackedValue<PackedBabyBearAVX2>);

#endif

} // namespace p3_baby_bear

namespace p3_field {
#if defined(__AVX2__)
template <> struct field_traits<p3_baby_bear::BabyBear> {
  using F = p3_baby_bear::BabyBear;
  using PrimeSubfield = F;
  inline static constexpr F ZERO = F::zero();
  inline static constexpr F ONE = F::one();
  inline static constexpr F TWO = F::two();
  inline static constexpr F NEG_ONE = F::neg_one();
  inline static constexpr std::uint64_t ORDER =
      p3_baby_bear::BabyBearParameters::PRIME;
  inline static constexpr std::uint32_t ORDER_U32 =
      p3_baby_bear::BabyBearParameters::PRIME;
  using Packing = p3_baby_bear::PackedBabyBearAVX2;
  inline static constexpr std::size_t TWO_ADICITY =
      p3_baby_bear::BabyBearParameters::TWO_ADICITY;
};

template <> struct field_traits<p3_baby_bear::PackedBabyBearAVX2> {
  using F = p3_baby_bear::PackedBabyBearAVX2;
  using PrimeSubfield = F;
  inline static const F ZERO = F::zero();
  inline static const F ONE = F::one();
  inline static const F TWO = F::two();
  inline static const F NEG_ONE = F::neg_one();
  inline static constexpr std::uint64_t ORDER =
      p3_baby_bear::BabyBearParameters::PRIME;
  inline static constexpr std::uint32_t ORDER_U32 =
      p3_baby_bear::BabyBearParameters::PRIME;
  using Packing = F;
  inline static constexpr std::size_t TWO_ADICITY =
      p3_baby_bear::BabyBearParameters::TWO_ADICITY;
};

template <>
struct binomial_extension_traits<p3_baby_bear::PackedBabyBearAVX2, 4> {
  using F = p3_baby_bear::PackedBabyBearAVX2;
  using E = BinomialExtensionField<F, 4>;
  inline static const F W =
      F::broadcast(p3_baby_bear::BabyBear::from_integer(11));
  inline static const F DTH_ROOT =
      F::broadcast(p3_baby_bear::BabyBear::from_integer(1728404513));
  inline static const std::array<F, 4> EXT_GENERATOR = {
      F::broadcast(p3_baby_bear::BabyBear::from_integer(8)), F::one(),
      F::zero(), F::zero()};
  inline static constexpr std::size_t TWO_ADICITY = 29;
  inline static const std::array<E, 2> TWO_ADIC_GENERATORS = {
      E(std::array<F, 4>{
          F::zero(), F::zero(),
          F::broadcast(p3_baby_bear::BabyBear::from_integer(1996171314)),
          F::zero()}),
      E(std::array<F, 4>{
          F::zero(), F::zero(), F::zero(),
          F::broadcast(p3_baby_bear::BabyBear::from_integer(124907976))})};
};

template <>
struct field_traits<
    BinomialExtensionField<p3_baby_bear::PackedBabyBearAVX2, 4>> {
  using E = BinomialExtensionField<p3_baby_bear::PackedBabyBearAVX2, 4>;
  using PrimeSubfield = p3_baby_bear::PackedBabyBearAVX2;
  inline static const E ZERO = E::zero();
  inline static const E ONE = E::one();
  inline static const E TWO = E::two();
  inline static const E NEG_ONE = E::neg_one();
  inline static constexpr std::size_t DIMENSION = 4;
  inline static constexpr std::size_t TWO_ADICITY = 29;
};

static_assert(PackedField<p3_baby_bear::PackedBabyBearAVX2>);

#endif

template <> struct binomial_extension_traits<p3_baby_bear::BabyBear, 4> {
  using F = p3_baby_bear::BabyBear;
  using E = BinomialExtensionField<F, 4>;
  inline static constexpr F W = F::from_integer(11);
  inline static constexpr F DTH_ROOT = F::from_integer(1728404513);
  inline static constexpr std::array<F, 4> EXT_GENERATOR = {
      F::from_integer(8), F::from_integer(1), F::zero(), F::zero()};
  inline static constexpr std::size_t TWO_ADICITY = 29;
  inline static constexpr std::array<E, 2> TWO_ADIC_GENERATORS = {
      E(std::array<F, 4>{F::zero(), F::zero(), F::from_integer(1996171314),
                         F::zero()}),
      E(std::array<F, 4>{F::zero(), F::zero(), F::zero(),
                         F::from_integer(124907976)})};
};
} // namespace p3_field

namespace p3_baby_bear {
using Challenge = p3_field::BinomialExtensionField<BabyBear, 4>;
static_assert(p3_monty_31::MontyParameters<BabyBearParameters>);
static_assert(p3_monty_31::FieldParameters<BabyBearParameters>);
static_assert(p3_monty_31::TwoAdicData<BabyBearParameters>);
static_assert(p3_monty_31::BinomialExtensionData<BabyBearParameters, 4>);
static_assert(p3_field::PrimeField32<BabyBear>);
static_assert(p3_field::ExtensionField<Challenge, BabyBear>);
static_assert(p3_field::TwoAdicField<BabyBear>);
static_assert(p3_field::TwoAdicField<Challenge>);
} // namespace p3_baby_bear
