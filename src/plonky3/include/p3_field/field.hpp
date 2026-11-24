#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace p3_field {

template <class T> struct field_traits;

template <class T>
concept PrimeCharacteristicRing = std::regular<T> && requires(T a, T b, std::uint64_t n) {
  typename field_traits<T>::PrimeSubfield;
  { field_traits<T>::ZERO } -> std::convertible_to<T>;
  { field_traits<T>::ONE } -> std::convertible_to<T>;
  { field_traits<T>::TWO } -> std::convertible_to<T>;
  { field_traits<T>::NEG_ONE } -> std::convertible_to<T>;
  { a + b } -> std::same_as<T>;
  { a - b } -> std::same_as<T>;
  { a * b } -> std::same_as<T>;
  { -a } -> std::same_as<T>;
  { a.pow(n) } -> std::same_as<T>;
};

template <class T>
concept Field = PrimeCharacteristicRing<T> && requires(T a, T b) {
  { a.try_inverse() } -> std::same_as<std::optional<T>>;
  { a.inverse() } -> std::same_as<T>;
  { a / b } -> std::same_as<T>;
};

template <class T>
concept PrimeField = Field<T> && std::same_as<typename field_traits<T>::PrimeSubfield, T> &&
    requires(T a) { { field_traits<T>::ORDER } -> std::convertible_to<std::uint64_t>; };

template <class T>
concept PrimeField64 = PrimeField<T> && requires(T a) {
  { a.as_canonical_u64() } -> std::same_as<std::uint64_t>;
};

template <class T>
concept PrimeField32 = PrimeField64<T> && requires(T a) {
  { a.as_canonical_u32() } -> std::same_as<std::uint32_t>;
};

template <class A, class F>
concept Algebra = PrimeCharacteristicRing<A> && PrimeField<F> && requires(A a, F f) {
  { a * f } -> std::same_as<A>;
  { a + f } -> std::same_as<A>;
};

template <class T, class F>
concept BasedVectorSpace = requires(T x, std::size_t i) {
  { field_traits<T>::DIMENSION } -> std::convertible_to<std::size_t>;
  { x.as_basis_coefficients() };
  { T::basis(i) } -> std::same_as<T>;
};

template <class T, class F>
concept ExtensionField = Field<T> && Algebra<T, F> && BasedVectorSpace<T, F> &&
    requires(T x) { { x.as_base() } -> std::same_as<std::optional<F>>; };

// Rust's ExtensionField<F> is also implemented by F itself. Use this concept
// for algorithms which accept either the base field or a proper extension.
template <class T, class F>
concept ExtensionFieldOrBase = std::same_as<T, F> || ExtensionField<T, F>;

template <class T>
concept TwoAdicField = Field<T> && requires(std::size_t bits) {
  { field_traits<T>::TWO_ADICITY } -> std::convertible_to<std::size_t>;
  { T::two_adic_generator(bits) } -> std::same_as<T>;
};

template <PrimeCharacteristicRing R> constexpr R zero() { return field_traits<R>::ZERO; }
template <PrimeCharacteristicRing R> constexpr R one() { return field_traits<R>::ONE; }
template <PrimeCharacteristicRing R> constexpr R two() { return field_traits<R>::TWO; }
template <PrimeCharacteristicRing R> constexpr R neg_one() { return field_traits<R>::NEG_ONE; }

template <PrimeCharacteristicRing R> constexpr R from_bool(bool value) {
  return value ? one<R>() : zero<R>();
}

template <PrimeCharacteristicRing R> constexpr R square(const R &x) { return x * x; }
template <PrimeCharacteristicRing R> constexpr R cube(const R &x) { return x * x * x; }
template <PrimeCharacteristicRing R> constexpr R double_value(const R &x) { return x + x; }
template <Field R> constexpr R halve(const R &x) { return x / two<R>(); }

template <PrimeCharacteristicRing R> constexpr R exp_power_of_2(R x, std::size_t power_log) {
  while (power_log-- != 0) x = x * x;
  return x;
}

template <PrimeCharacteristicRing R> class PowersView : public std::ranges::view_interface<PowersView<R>> {
 public:
  class iterator {
   public:
    using value_type = R;
    using difference_type = std::ptrdiff_t;
    using iterator_concept = std::input_iterator_tag;
    constexpr R operator*() const { return current_; }
    constexpr iterator &operator++() { current_ *= base_; return *this; }
    constexpr void operator++(int) { ++*this; }
    friend constexpr bool operator==(const iterator &, std::unreachable_sentinel_t) { return false; }
   private:
    friend class PowersView;
    constexpr iterator(R base, R current) : base_(base), current_(current) {}
    R base_, current_;
  };
  constexpr PowersView(R base, R start = one<R>()) : base_(base), start_(start) {}
  constexpr iterator begin() const { return iterator(base_, start_); }
  constexpr std::unreachable_sentinel_t end() const { return {}; }
 private:
  R base_, start_;
};

template <PrimeCharacteristicRing R> constexpr auto powers(R base) { return PowersView<R>(base); }
template <PrimeCharacteristicRing R> constexpr auto shifted_powers(R base, R start) {
  return PowersView<R>(base, start);
}

template <PrimeCharacteristicRing R, std::ranges::input_range A, std::ranges::input_range B>
requires std::same_as<std::ranges::range_value_t<A>, R> && std::same_as<std::ranges::range_value_t<B>, R>
constexpr R dot_product(A &&a, B &&b) {
  auto ai = std::ranges::begin(a), ae = std::ranges::end(a);
  auto bi = std::ranges::begin(b), be = std::ranges::end(b);
  R result = zero<R>();
  for (; ai != ae && bi != be; ++ai, ++bi) result += *ai * *bi;
  if (ai != ae || bi != be) throw std::invalid_argument("dot product lengths differ");
  return result;
}

template <PrimeCharacteristicRing R, std::ranges::input_range Coefficients,
          std::ranges::input_range Values>
constexpr R batched_linear_combination(Coefficients &&coefficients, Values &&values) {
  return dot_product<R>(std::forward<Coefficients>(coefficients), std::forward<Values>(values));
}

}  // namespace p3_field
