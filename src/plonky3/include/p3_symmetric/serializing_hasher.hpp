#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_symmetric {

template <class F>
concept CanonicallySerializableField = requires(const F &value) {
  { value.to_bytes_le() } -> std::ranges::input_range;
  { value.to_u32_words_le() } -> std::ranges::input_range;
  { value.to_u64_words_le() } -> std::ranges::input_range;
};

template <class F>
concept CanonicallyByteSerializableField =
    CanonicallySerializableField<F> && requires(const F &value) {
      requires std::same_as<std::ranges::range_value_t<
                                decltype(value.to_bytes_le())>,
                            std::uint8_t>;
    };

template <class Inner, class Word = std::uint8_t> class SerializingHasher {
  static_assert(std::same_as<Word, std::uint8_t> ||
                std::same_as<Word, std::uint32_t> ||
                std::same_as<Word, std::uint64_t>);
 public:
  explicit constexpr SerializingHasher(Inner inner)
      : inner_(std::move(inner)) {}

  template <std::ranges::input_range R>
    requires CanonicallySerializableField<std::ranges::range_value_t<R>>
  constexpr decltype(auto) hash_iter(R &&input) const {
    using F = std::ranges::range_value_t<R>;
    using Serialized = std::remove_cvref_t<
        decltype(std::declval<const F &>().to_bytes_le())>;
    if constexpr (std::same_as<Word, std::uint8_t> &&
                  std::ranges::contiguous_range<R> &&
                  std::ranges::sized_range<R> &&
                  requires { std::tuple_size_v<Serialized>; }) {
      constexpr std::size_t words_per_value =
          std::tuple_size_v<Serialized>;
      std::vector<Word> words(
          std::ranges::size(input) * words_per_value);
      Word *destination = words.data();
      for (const F &value : input) {
        const auto encoded = value.to_bytes_le();
        std::copy(encoded.begin(), encoded.end(), destination);
        destination += words_per_value;
      }
      return inner_.hash_iter(std::span<const Word>(words));
    }
    auto serialized =
        std::views::all(std::forward<R>(input)) |
        std::views::transform([](const auto &value) {
          if constexpr (std::same_as<Word, std::uint8_t>)
            return value.to_bytes_le();
          else if constexpr (std::same_as<Word, std::uint32_t>)
            return value.to_u32_words_le();
          else
            return value.to_u64_words_le();
        }) |
        std::views::join;
    return inner_.hash_iter(serialized);
  }

  template <CanonicallySerializableField F, std::size_t Lanes>
    requires requires(
        const Inner &inner,
        const std::array<std::span<const Word>, Lanes> &spans) {
      inner.hash_iter_batch(spans);
    }
  auto hash_iter_batch(
      const std::array<std::span<const F>, Lanes> &inputs) const {
    if constexpr (std::same_as<Word, std::uint64_t> &&
                  requires {
                    inner_.hash_iter_batch_u64_one_word(inputs);
                  }) {
      return inner_.hash_iter_batch_u64_one_word(inputs);
    }
    std::array<std::vector<Word>, Lanes> serialized;
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      serialized[lane].reserve(inputs[lane].size());
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      for (const F &value : inputs[lane]) {
        const auto words = [&] {
          if constexpr (std::same_as<Word, std::uint8_t>)
            return value.to_bytes_le();
          else if constexpr (std::same_as<Word, std::uint32_t>)
            return value.to_u32_words_le();
          else
            return value.to_u64_words_le();
        }();
        serialized[lane].insert(serialized[lane].end(),
                                words.begin(), words.end());
      }
    std::array<std::span<const Word>, Lanes> spans;
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      spans[lane] = std::span<const Word>(serialized[lane]);
    return inner_.hash_iter_batch(spans);
  }

 private:
  Inner inner_;
};

} // namespace p3_symmetric
