#pragma once

#include "p3_symmetric/hasher.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <span>
#include <utility>

namespace p3_symmetric {

template <class C, class T, std::size_t N>
concept PseudoCompressionFunction =
    std::copy_constructible<C> &&
    requires(const C &compressor, std::array<T, N> input) {
      { compressor.compress(std::move(input)) } -> std::same_as<T>;
    };

template <class C, class T, std::size_t N>
concept CompressionFunction = PseudoCompressionFunction<C, T, N>;

template <class Hasher, std::size_t N, std::size_t Chunk>
class CompressionFunctionFromHasher {
 public:
  explicit constexpr CompressionFunctionFromHasher(Hasher hasher)
      : hasher_(std::move(hasher)) {}

  template <class T>
    requires CryptographicHasher<Hasher, T, std::array<T, Chunk>>
  constexpr std::array<T, Chunk>
  compress(std::array<std::array<T, Chunk>, N> input) const {
    std::array<T, N * Chunk> words;
    for (std::size_t i = 0; i < N; ++i)
      std::copy(input[i].begin(), input[i].end(),
                words.begin() + static_cast<std::ptrdiff_t>(i * Chunk));
    return hasher_.hash_iter(std::span<const T>(words));
  }

 private:
  Hasher hasher_;
};

} // namespace p3_symmetric
