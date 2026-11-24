#pragma once

#include <concepts>
#include <ranges>
#include <span>
#include <utility>

namespace p3_symmetric {

template <class H, class Item, class Output>
concept CryptographicHasher =
    std::copy_constructible<H> &&
    requires(const H &hasher, std::span<const Item> input) {
      { hasher.hash_iter(input) } -> std::same_as<Output>;
    };

template <class H, std::ranges::input_range Slices>
  requires std::ranges::input_range<std::ranges::range_reference_t<Slices>>
constexpr decltype(auto) hash_iter_slices(const H &hasher, Slices &&input) {
  auto flattened =
      std::views::all(std::forward<Slices>(input)) | std::views::join;
  return hasher.hash_iter(flattened);
}

template <class H, std::ranges::input_range R>
constexpr decltype(auto) hash_slice(const H &hasher, R &&input) {
  return hasher.hash_iter(std::views::all(std::forward<R>(input)));
}

template <class H, class Item>
constexpr decltype(auto) hash_item(const H &hasher, Item input) {
  return hasher.hash_iter(std::views::single(std::move(input)));
}

} // namespace p3_symmetric
