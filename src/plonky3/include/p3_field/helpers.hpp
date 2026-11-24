#pragma once

#include "field.hpp"
#include "p3_util/integer.hpp"
#include <span>

namespace p3_field {

template <PrimeCharacteristicRing R> void scale_slice_in_place(std::span<R> values, R scale) {
  for (R &value : values) value *= scale;
}

template <PrimeCharacteristicRing R>
void add_scaled_slice_in_place(std::span<R> values, std::span<const R> other, R scale) {
  if (values.size() != other.size()) throw std::invalid_argument("slice lengths differ");
  for (std::size_t i = 0; i < values.size(); ++i) values[i] += other[i] * scale;
}

template <PrimeCharacteristicRing R> R dot_product(std::span<const R> a, std::span<const R> b) {
  if (a.size() != b.size()) throw std::invalid_argument("dot product lengths differ");
  R result = zero<R>();
  for (std::size_t i = 0; i < a.size(); ++i) result += a[i] * b[i];
  return result;
}

using p3_util::log2_strict_usize;
using p3_util::log2_strict_usize_or_throw;

}  // namespace p3_field
