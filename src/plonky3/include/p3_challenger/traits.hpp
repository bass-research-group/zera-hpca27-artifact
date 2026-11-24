#pragma once

#include "p3_field/field.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace p3_challenger {

template <class C, class T>
concept CanObserve = requires(C &challenger, const T &value) {
  challenger.observe(value);
};

template <class C, class T>
concept CanSample = requires(C &challenger) {
  { challenger.template sample<T>() } -> std::same_as<T>;
};

template <class C>
concept CanSampleBits = requires(C &challenger, std::size_t bits) {
  { challenger.sample_bits(bits) } -> std::same_as<std::size_t>;
};

template <class C, class F>
concept FieldChallenger = p3_field::Field<F> && CanObserve<C, F> &&
    CanSample<C, F> && CanSampleBits<C> && std::copy_constructible<C>;

template <class C, class F>
concept GrindingChallenger = FieldChallenger<C, F> &&
    requires(C &challenger, std::size_t bits, F witness) {
      { challenger.grind(bits) } -> std::same_as<F>;
      { challenger.check_witness(bits, witness) } -> std::same_as<bool>;
    };

template <class C>
concept CanFinalizeDigest = requires(C challenger) {
  std::move(challenger).finalize();
};

template <class C, class T>
  requires CanObserve<C, T>
void observe_slice(C &challenger, std::span<const T> values) {
  for (const T &value : values)
    challenger.observe(value);
}

template <class T, class C>
  requires CanSample<C, T>
T sample(C &challenger) {
  return challenger.template sample<T>();
}

template <class T, std::size_t N, class C>
  requires CanSample<C, T>
std::array<T, N> sample_array(C &challenger) {
  std::array<T, N> result{};
  for (T &value : result)
    value = challenger.template sample<T>();
  return result;
}

template <class T, class C>
  requires CanSample<C, T>
std::vector<T> sample_vec(C &challenger, std::size_t size) {
  std::vector<T> result;
  result.reserve(size);
  while (result.size() < size)
    result.push_back(challenger.template sample<T>());
  return result;
}

template <class A, class F, class C>
  requires p3_field::BasedVectorSpace<A, F> && CanObserve<C, F>
void observe_algebra_element(C &challenger, const A &value) {
  const auto &coefficients = value.as_basis_coefficients();
  observe_slice(challenger, std::span<const F>(coefficients));
}

template <class A, class F, class C>
  requires p3_field::BasedVectorSpace<A, F> && CanSample<C, F>
A sample_algebra_element(C &challenger) {
  A result = p3_field::zero<A>();
  for (std::size_t i = 0; i < p3_field::field_traits<A>::DIMENSION; ++i)
    result += A::basis(i) * challenger.template sample<F>();
  return result;
}

} // namespace p3_challenger
