#pragma once

#include "builder.hpp"
#include "p3_field.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>

namespace p3_air {

template <class R, std::ranges::input_range Bits>
R pack_bits_le(Bits &&bits) {
  R result = [] {
    if constexpr (p3_field::PrimeCharacteristicRing<R>)
      return p3_field::zero<R>();
    else
      return R::zero();
  }();
  R weight = [] {
    if constexpr (p3_field::PrimeCharacteristicRing<R>)
      return p3_field::one<R>();
    else
      return R::one();
  }();
  for (auto &&bit : bits) {
    result += R(bit) * weight;
    weight += weight;
  }
  return result;
}

template <p3_field::Field F>
F checked_xor(std::span<const F> values) {
  F result = p3_field::zero<F>();
  for (const F &value : values) {
    if (value != p3_field::zero<F>() && value != p3_field::one<F>())
      throw std::invalid_argument("checked_xor input is not boolean");
    result = result + value - (result * value + result * value);
  }
  return result;
}

template <p3_field::Field F> F checked_andn(F x, F y) {
  if ((x != p3_field::zero<F>() && x != p3_field::one<F>()) ||
      (y != p3_field::zero<F>() && y != p3_field::one<F>()))
    throw std::invalid_argument("checked_andn input is not boolean");
  return (p3_field::one<F>() - x) * y;
}

template <p3_field::PrimeCharacteristicRing R>
std::array<R, 32> u32_to_bits_le(std::uint32_t value) {
  std::array<R, 32> result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = p3_field::from_bool<R>(((value >> i) & 1U) != 0);
  return result;
}

template <p3_field::PrimeCharacteristicRing R>
std::array<R, 64> u64_to_bits_le(std::uint64_t value) {
  std::array<R, 64> result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = p3_field::from_bool<R>(((value >> i) & 1ULL) != 0);
  return result;
}

template <p3_field::PrimeCharacteristicRing R>
std::array<R, 4> u64_to_16_bit_limbs(std::uint64_t value) {
  std::array<R, 4> result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = p3_field::from_integer<R>(
        static_cast<std::uint16_t>(value >> (16 * i)));
  return result;
}

template <AirBuilder Builder>
void add2(Builder &builder, const std::array<typename Builder::Var, 2> &a,
          const std::array<typename Builder::Var, 2> &b,
          const std::array<typename Builder::Expr, 2> &c) {
  using Expr = typename Builder::Expr;
  using F = typename Builder::F;
  const Expr two16(p3_field::from_integer<F>(std::uint64_t{1} << 16));
  const Expr two32 = two16.square();
  const Expr acc16 = Expr(a[0]) - Expr(b[0]) - c[0];
  const Expr acc32 = Expr(a[1]) - Expr(b[1]) - c[1];
  const Expr acc = acc16 + acc32 * two16;
  builder.assert_zero(acc * (acc + two32));
  builder.assert_zero(acc16 * (acc16 + two16));
}

template <AirBuilder Builder>
void add3(Builder &builder, const std::array<typename Builder::Var, 2> &a,
          const std::array<typename Builder::Var, 2> &b,
          const std::array<typename Builder::Expr, 2> &c,
          const std::array<typename Builder::Expr, 2> &d) {
  using Expr = typename Builder::Expr;
  using F = typename Builder::F;
  const Expr two16(p3_field::from_integer<F>(std::uint64_t{1} << 16));
  const Expr two32 = two16.square();
  const Expr acc16 = Expr(a[0]) - Expr(b[0]) - c[0] - d[0];
  const Expr acc32 = Expr(a[1]) - Expr(b[1]) - c[1] - d[1];
  const Expr acc = acc16 + acc32 * two16;
  builder.assert_zero(acc * (acc + two32) * (acc + two32.double_()));
  builder.assert_zero(acc16 * (acc16 + two16) *
                      (acc16 + two16.double_()));
}

template <AirBuilder Builder>
void xor_32_shift(Builder &builder,
                  const std::array<typename Builder::Var, 2> &a,
                  const std::array<typename Builder::Var, 32> &b,
                  const std::array<typename Builder::Var, 32> &c,
                  std::size_t shift) {
  using Expr = typename Builder::Expr;
  builder.assert_bools(c);
  std::array<Expr, 16> low{};
  std::array<Expr, 16> high{};
  for (std::size_t i = 0; i < 16; ++i) {
    low[i] = Expr(b[i]).xor_(Expr(c[(32 + i - shift % 32) % 32]));
    high[i] = Expr(b[i + 16]).xor_(
        Expr(c[(32 + i + 16 - shift % 32) % 32]));
  }
  builder.assert_zero(Expr(a[0]) - pack_bits_le<Expr>(low));
  builder.assert_zero(Expr(a[1]) - pack_bits_le<Expr>(high));
}

} // namespace p3_air
