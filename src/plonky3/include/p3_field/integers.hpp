#pragma once

#include <concepts>
#include <cstdint>
#include <optional>

namespace p3_field {

template <class F, std::integral I> constexpr F from_integer(I value) { return F::from_integer(value); }
template <class F, std::integral I> constexpr std::optional<F> from_canonical_checked(I value) {
  return F::from_canonical_checked(value);
}

}  // namespace p3_field
