#pragma once
#include "p3_field/field.hpp"
#include "p3_field/packed.hpp"
#include <array>
#include <compare>
#include <concepts>
#include <cstdint>
#include <ostream>

namespace p3_monty_31 {
template <class P> concept MontyParameters = requires {
  { P::PRIME } -> std::convertible_to<std::uint32_t>;
  { P::MONTY_BITS } -> std::convertible_to<std::uint32_t>;
  { P::MONTY_MU } -> std::convertible_to<std::uint32_t>;
};
template <class P> concept FieldParameters = MontyParameters<P> && requires {
  { P::GENERATOR } -> std::convertible_to<std::uint32_t>;
};
template <class P> concept TwoAdicData = FieldParameters<P> && requires {
  { P::TWO_ADICITY } -> std::convertible_to<std::size_t>;
  P::TWO_ADIC_GENERATORS;
};
template <class P, std::size_t D> concept BinomialExtensionData = FieldParameters<P> && requires {
  { P::template W<D> } -> std::convertible_to<std::uint32_t>;
  { P::template DTH_ROOT<D> } -> std::convertible_to<std::uint32_t>;
  P::template EXT_GENERATOR<D>;
  { P::template EXT_TWO_ADICITY<D> } -> std::convertible_to<std::size_t>;
  P::template TWO_ADIC_EXTENSION_GENERATORS<D>;
};

template <MontyParameters Parameters> class MontyField31 {
 public:
  using parameters = Parameters;
  static constexpr std::uint32_t PRIME = Parameters::PRIME;
  static_assert(PRIME < (std::uint32_t{1} << 31) && (PRIME & 1) == 1);
  static_assert(Parameters::MONTY_BITS == 32);
  static_assert(std::uint32_t(PRIME * Parameters::MONTY_MU) == 1);
  struct UninitializedTag {};
  constexpr MontyField31() noexcept : value_(0) {}
  explicit MontyField31(UninitializedTag) noexcept {}
  template <std::integral I> explicit constexpr MontyField31(I value) : value_(to_monty(value)) {}
  template <std::integral I> static constexpr MontyField31 from_integer(I value) {
    return from_monty_raw(to_monty(value));
  }
  static constexpr MontyField31 new_(std::uint32_t value) { return from_integer(value); }
  static constexpr MontyField31 from_u32(std::uint32_t value) { return from_integer(value); }
  static constexpr MontyField31 from_u64(std::uint64_t value) { return from_integer(value); }
  static constexpr MontyField31 from_i32(std::int32_t value) { return from_integer(value); }
  static constexpr MontyField31 from_i64(std::int64_t value) { return from_integer(value); }
  template <std::integral I> static constexpr std::optional<MontyField31> from_canonical_checked(I value) {
    if constexpr (std::signed_integral<I>) if (value < 0) return std::nullopt;
    using U = std::make_unsigned_t<I>;
    if (static_cast<U>(value) >= static_cast<U>(PRIME)) return std::nullopt;
    return from_integer(value);
  }
  static constexpr MontyField31 from_monty_raw(std::uint32_t value) {
    MontyField31 result; result.value_ = value; return result;
  }
  constexpr std::uint32_t monty_value() const { return value_; }
  constexpr std::uint32_t as_canonical_u32() const { return monty_reduce(value_); }
  constexpr std::uint64_t as_canonical_u64() const { return as_canonical_u32(); }
  constexpr std::array<std::uint8_t, 4> to_bytes_le() const {
    const auto x = as_canonical_u32();
    return {static_cast<std::uint8_t>(x), static_cast<std::uint8_t>(x >> 8),
            static_cast<std::uint8_t>(x >> 16), static_cast<std::uint8_t>(x >> 24)};
  }
  constexpr std::array<std::uint32_t, 1> to_u32_words_le() const { return {as_canonical_u32()}; }
  constexpr std::array<std::uint64_t, 1> to_u64_words_le() const { return {as_canonical_u64()}; }
  static constexpr std::optional<MontyField31> from_bytes_le(std::array<std::uint8_t, 4> b) {
    const std::uint32_t x = std::uint32_t(b[0]) | (std::uint32_t(b[1]) << 8) |
                            (std::uint32_t(b[2]) << 16) | (std::uint32_t(b[3]) << 24);
    return from_canonical_checked(x);
  }
  constexpr MontyField31 pow(std::uint64_t exponent) const {
    MontyField31 product = one(), current = *this;
    while (exponent != 0) {
      if ((exponent & 1) != 0) product *= current;
      current *= current; exponent >>= 1;
    }
    return product;
  }
  constexpr MontyField31 square() const { return *this * *this; }
  constexpr MontyField31 cube() const { return square() * *this; }
  constexpr MontyField31 double_() const { return *this + *this; }
  constexpr MontyField31 halve() const { return *this / from_integer(2); }
  constexpr std::optional<MontyField31> try_inverse() const {
    return *this == zero() ? std::nullopt : std::optional(pow(PRIME - 2));
  }
  constexpr MontyField31 inverse() const {
    auto result = try_inverse();
    if (!result) throw std::domain_error("cannot invert zero");
    return *result;
  }
  static constexpr MontyField31 zero() { return from_monty_raw(0); }
  static constexpr MontyField31 one() { return from_integer(1); }
  static constexpr MontyField31 two() { return from_integer(2); }
  static constexpr MontyField31 neg_one() { return from_integer(PRIME - 1); }
  static constexpr MontyField31 generator() requires FieldParameters<Parameters> {
    return from_integer(Parameters::GENERATOR);
  }
  static constexpr MontyField31 two_adic_generator(std::size_t bits) requires TwoAdicData<Parameters> {
    if (bits > Parameters::TWO_ADICITY) throw std::invalid_argument("two-adic order is unavailable");
    return from_integer(Parameters::TWO_ADIC_GENERATORS[bits]);
  }
  friend constexpr bool operator==(MontyField31, MontyField31) = default;
  friend constexpr auto operator<=>(MontyField31 a, MontyField31 b) {
    return a.as_canonical_u32() <=> b.as_canonical_u32();
  }
  friend constexpr MontyField31 operator+(MontyField31 a, MontyField31 b) {
    std::uint32_t sum = a.value_ + b.value_; if (sum >= PRIME) sum -= PRIME;
    return from_monty_raw(sum);
  }
  friend constexpr MontyField31 operator-(MontyField31 a, MontyField31 b) {
    return from_monty_raw(a.value_ >= b.value_ ? a.value_ - b.value_ : a.value_ + PRIME - b.value_);
  }
  friend constexpr MontyField31 operator-(MontyField31 a) {
    return a.value_ == 0 ? a : from_monty_raw(PRIME - a.value_);
  }
  friend constexpr MontyField31 operator*(MontyField31 a, MontyField31 b) {
    return from_monty_raw(monty_reduce(std::uint64_t(a.value_) * b.value_));
  }
  friend constexpr MontyField31 operator/(MontyField31 a, MontyField31 b) { return a * b.inverse(); }
  constexpr MontyField31 &operator+=(MontyField31 rhs) { return *this = *this + rhs; }
  constexpr MontyField31 &operator-=(MontyField31 rhs) { return *this = *this - rhs; }
  constexpr MontyField31 &operator*=(MontyField31 rhs) { return *this = *this * rhs; }
  constexpr MontyField31 &operator/=(MontyField31 rhs) { return *this = *this / rhs; }
 private:
  template <std::integral I> static constexpr std::uint32_t to_monty(I value) {
    if constexpr (std::signed_integral<I>) {
      __int128 reduced = static_cast<__int128>(value) % static_cast<__int128>(PRIME);
      if (reduced < 0) reduced += PRIME;
      return static_cast<std::uint32_t>((reduced << 32) % PRIME);
    } else {
      unsigned __int128 reduced = static_cast<unsigned __int128>(value) % PRIME;
      return static_cast<std::uint32_t>((reduced << 32) % PRIME);
    }
  }
  static constexpr std::uint32_t monty_reduce(std::uint64_t x) {
    const std::uint64_t t = std::uint32_t(x * Parameters::MONTY_MU);
    const std::uint64_t u = t * PRIME;
    if (x >= u) return static_cast<std::uint32_t>((x - u) >> 32);
    return static_cast<std::uint32_t>((x - u) >> 32) + PRIME;
  }
  std::uint32_t value_;
};
template <MontyParameters P> std::ostream &operator<<(std::ostream &out, MontyField31<P> value) {
  return out << value.as_canonical_u32();
}
}  // namespace p3_monty_31

namespace p3_field {
template <p3_monty_31::FieldParameters P> struct field_traits<p3_monty_31::MontyField31<P>> {
  using F = p3_monty_31::MontyField31<P>;
  using PrimeSubfield = F;
  inline static constexpr F ZERO = F::zero(), ONE = F::one(), TWO = F::two(), NEG_ONE = F::neg_one();
  inline static constexpr std::uint64_t ORDER = P::PRIME;
  inline static constexpr std::uint32_t ORDER_U32 = P::PRIME;
  using Packing = NoPacking<F>;
  inline static constexpr std::size_t TWO_ADICITY = [] {
    if constexpr (p3_monty_31::TwoAdicData<P>) return std::size_t(P::TWO_ADICITY);
    else return std::size_t(0);
  }();
};
}  // namespace p3_field
