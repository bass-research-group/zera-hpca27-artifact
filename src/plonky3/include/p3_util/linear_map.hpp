#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_util {

template <class K, class V> class LinearMap {
public:
  using value_type = std::pair<K, V>;
  using storage_type = std::vector<value_type>;
  using iterator = typename storage_type::iterator;
  using const_iterator = typename storage_type::const_iterator;

  LinearMap() = default;
  explicit LinearMap(std::size_t capacity) { entries_.reserve(capacity); }

  static LinearMap with_capacity(std::size_t capacity) {
    return LinearMap(capacity);
  }

  [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
  [[nodiscard]] std::size_t capacity() const noexcept {
    return entries_.capacity();
  }

  V *get(const K &key) {
    const auto index = index_of(key);
    return index ? &entries_[*index].second : nullptr;
  }
  const V *get(const K &key) const {
    const auto index = index_of(key);
    return index ? &entries_[*index].second : nullptr;
  }

  V &at(const K &key) {
    if (auto *value = get(key))
      return *value;
    throw std::out_of_range("LinearMap key not found");
  }
  const V &at(const K &key) const {
    if (const auto *value = get(key))
      return *value;
    throw std::out_of_range("LinearMap key not found");
  }

  V &operator[](const K &key) { return at(key); }
  const V &operator[](const K &key) const { return at(key); }

  std::optional<V> insert(K key, V value) {
    if (auto *old = get(key)) {
      std::optional<V> replaced(std::move(*old));
      *old = std::move(value);
      return replaced;
    }
    entries_.emplace_back(std::move(key), std::move(value));
    return std::nullopt;
  }

  template <class Factory>
  V &get_or_insert_with(K key, Factory &&factory) {
    if (auto *value = get(key))
      return *value;
    entries_.emplace_back(std::move(key),
                          std::invoke(std::forward<Factory>(factory)));
    return entries_.back().second;
  }

  iterator begin() noexcept { return entries_.begin(); }
  iterator end() noexcept { return entries_.end(); }
  const_iterator begin() const noexcept { return entries_.begin(); }
  const_iterator end() const noexcept { return entries_.end(); }
  const_iterator cbegin() const noexcept { return entries_.cbegin(); }
  const_iterator cend() const noexcept { return entries_.cend(); }

  auto keys() {
    return entries_ | std::views::transform(
                          [](value_type &entry) -> K & { return entry.first; });
  }
  auto keys() const {
    return entries_ | std::views::transform(
                          [](const value_type &entry) -> const K & {
                            return entry.first;
                          });
  }
  auto values() {
    return entries_ | std::views::transform(
                          [](value_type &entry) -> V & { return entry.second; });
  }
  auto values() const {
    return entries_ | std::views::transform(
                          [](const value_type &entry) -> const V & {
                            return entry.second;
                          });
  }

private:
  std::optional<std::size_t> index_of(const K &key) const {
    for (std::size_t i = 0; i < entries_.size(); ++i)
      if (entries_[i].first == key)
        return i;
    return std::nullopt;
  }

  storage_type entries_;
};

} // namespace p3_util
