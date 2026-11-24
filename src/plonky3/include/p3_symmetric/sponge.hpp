#pragma once

#include "p3_symmetric/permutation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace p3_symmetric {

template <class P, std::size_t Width, std::size_t Rate,
          std::size_t Output>
class PaddingFreeSponge {
  static_assert(Rate > 0);
  static_assert(Rate < Width);
  static_assert(Output > 0);
  static_assert(Output <= Rate);

 public:
  explicit constexpr PaddingFreeSponge(P permutation)
      : permutation_(std::move(permutation)) {}

  template <std::ranges::input_range R>
    requires std::default_initializable<
                 std::ranges::range_value_t<R>> &&
             std::copy_constructible<std::ranges::range_value_t<R>> &&
             CryptographicPermutation<
                 P, std::array<std::ranges::range_value_t<R>, Width>>
  constexpr auto hash_iter(R &&input) const
      -> std::array<std::ranges::range_value_t<R>, Output> {
    using T = std::ranges::range_value_t<R>;
    std::array<T, Width> state{};
    auto iterator = std::ranges::begin(input);
    const auto end = std::ranges::end(input);

    while (true) {
      std::size_t absorbed = 0;
      for (; absorbed < Rate && iterator != end;
           ++absorbed, ++iterator)
        state[absorbed] = static_cast<T>(*iterator);
      if (absorbed == Rate) {
        permutation_.permute_mut(state);
        continue;
      }
      if (absorbed != 0)
        permutation_.permute_mut(state);
      break;
    }

    std::array<T, Output> output{};
    for (std::size_t i = 0; i < Output; ++i)
      output[i] = state[i];
    return output;
  }

  template <class T, std::size_t Lanes>
    requires std::default_initializable<T> &&
             std::copy_constructible<T> &&
             CryptographicPermutation<
                 P, std::array<std::array<T, Lanes>, Width>>
  constexpr auto hash_iter_batch(
      const std::array<std::span<const T>, Lanes> &inputs) const
      -> std::array<std::array<T, Output>, Lanes> {
    const std::size_t size = inputs.front().size();
    for (const auto input : inputs)
      if (input.size() != size)
        throw std::invalid_argument(
            "batched sponge inputs must have equal lengths");

    std::array<std::array<T, Lanes>, Width> state{};
    std::size_t position = 0;
    while (position < size) {
      const std::size_t absorbed =
          std::min(Rate, size - position);
      for (std::size_t i = 0; i < absorbed; ++i)
        for (std::size_t lane = 0; lane < Lanes; ++lane)
          state[i][lane] = inputs[lane][position + i];
      position += absorbed;
      permutation_.permute_mut(state);
    }

    std::array<std::array<T, Output>, Lanes> output{};
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      for (std::size_t i = 0; i < Output; ++i)
        output[lane][i] = state[i][lane];
    return output;
  }

  // Fast path for fields whose canonical u64 serialization is one word. It
  // feeds the packed sponge directly instead of allocating and filling one
  // temporary word vector per lane for every Merkle leaf batch.
  template <class F, std::size_t Lanes>
    requires requires(const F &value) {
      { value.to_u64_words_le() };
      requires std::tuple_size_v<
                   decltype(value.to_u64_words_le())> == 1;
      requires CryptographicPermutation<
          P, std::array<std::array<std::uint64_t, Lanes>, Width>>;
    }
  auto hash_iter_batch_u64_one_word(
      const std::array<std::span<const F>, Lanes> &inputs) const
      -> std::array<std::array<std::uint64_t, Output>, Lanes> {
    const std::size_t size = inputs.front().size();
    for (const auto input : inputs)
      if (input.size() != size)
        throw std::invalid_argument(
            "batched sponge inputs must have equal lengths");

    std::array<std::array<std::uint64_t, Lanes>, Width> state{};
    std::size_t position = 0;
    while (position < size) {
      const std::size_t absorbed = std::min(Rate, size - position);
      for (std::size_t i = 0; i < absorbed; ++i)
        for (std::size_t lane = 0; lane < Lanes; ++lane)
          state[i][lane] =
              inputs[lane][position + i].to_u64_words_le()[0];
      position += absorbed;
      permutation_.permute_mut(state);
    }

    std::array<std::array<std::uint64_t, Output>, Lanes> output{};
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      for (std::size_t i = 0; i < Output; ++i)
        output[lane][i] = state[i][lane];
    return output;
  }

 private:
  P permutation_;
};

} // namespace p3_symmetric
