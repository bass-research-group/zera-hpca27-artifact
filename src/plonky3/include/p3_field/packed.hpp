#pragma once

#include "field.hpp"
#include <span>
#include <utility>

namespace p3_field {

template <class P>
concept PackedValue = requires(P p, std::size_t lane) {
  typename P::Value;
  { P::WIDTH } -> std::convertible_to<std::size_t>;
  { P::broadcast(std::declval<typename P::Value>()) } -> std::same_as<P>;
  { p.extract(lane) } -> std::same_as<typename P::Value>;
};

template <class P>
concept PackedField = PackedValue<P> && Field<typename P::Value> && Field<P>;

template <class F> class NoPacking {
 public:
  using Value = F;
  static constexpr std::size_t WIDTH = 1;
  constexpr NoPacking() = default;
  constexpr NoPacking(F value) : value_(value) {}
  constexpr operator F() const { return value_; }
  static constexpr NoPacking broadcast(F value) { return value; }
  template <class Fn> static constexpr NoPacking from_fn(Fn &&fn) { return fn(0); }
  constexpr F extract(std::size_t lane) const {
    if (lane != 0) throw std::out_of_range("packed lane out of range");
    return value_;
  }
  constexpr std::span<const F, 1> as_slice() const { return {&value_, 1}; }
  constexpr std::span<F, 1> as_slice() { return {&value_, 1}; }
  static std::span<const NoPacking> pack_slice(std::span<const F> values) {
    return {reinterpret_cast<const NoPacking *>(values.data()), values.size()};
  }
  static std::span<NoPacking> pack_slice(std::span<F> values) {
    return {reinterpret_cast<NoPacking *>(values.data()), values.size()};
  }
  static auto pack_slice_with_suffix(std::span<const F> values) {
    return std::pair{pack_slice(values), std::span<const F>{}};
  }
  static auto pack_slice_with_suffix(std::span<F> values) {
    return std::pair{pack_slice(values), std::span<F>{}};
  }
  friend constexpr bool operator==(NoPacking, NoPacking) = default;
  friend constexpr NoPacking operator+(NoPacking a, NoPacking b) { return a.value_ + b.value_; }
  friend constexpr NoPacking operator-(NoPacking a, NoPacking b) { return a.value_ - b.value_; }
  friend constexpr NoPacking operator*(NoPacking a, NoPacking b) { return a.value_ * b.value_; }
  friend constexpr NoPacking operator/(NoPacking a, NoPacking b) { return a.value_ / b.value_; }
  constexpr NoPacking operator-() const { return -value_; }
  constexpr NoPacking &operator+=(NoPacking rhs) { value_ += rhs.value_; return *this; }
  constexpr NoPacking &operator-=(NoPacking rhs) { value_ -= rhs.value_; return *this; }
  constexpr NoPacking &operator*=(NoPacking rhs) { value_ *= rhs.value_; return *this; }
  constexpr NoPacking &operator/=(NoPacking rhs) { value_ /= rhs.value_; return *this; }
  constexpr NoPacking pow(std::uint64_t n) const { return NoPacking(value_.pow(n)); }
  constexpr std::optional<NoPacking> try_inverse() const {
    auto inv = value_.try_inverse();
    return inv ? std::optional<NoPacking>(*inv) : std::nullopt;
  }
  constexpr NoPacking inverse() const { return NoPacking(value_.inverse()); }
 private:
  F value_{};
};

template <Field F> struct field_traits<NoPacking<F>> {
  using PrimeSubfield = typename field_traits<F>::PrimeSubfield;
  inline static constexpr NoPacking<F> ZERO{field_traits<F>::ZERO};
  inline static constexpr NoPacking<F> ONE{field_traits<F>::ONE};
  inline static constexpr NoPacking<F> TWO{field_traits<F>::TWO};
  inline static constexpr NoPacking<F> NEG_ONE{field_traits<F>::NEG_ONE};
};

}  // namespace p3_field
