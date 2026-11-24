#pragma once

#include <concepts>

namespace p3_symmetric {

template <class P, class T>
concept Permutation =
    std::copy_constructible<P> &&
    requires(const P &permutation, T &value) {
      { permutation.permute_mut(value) } -> std::same_as<void>;
    };

template <class P, class T>
concept CryptographicPermutation = Permutation<P, T>;

} // namespace p3_symmetric
