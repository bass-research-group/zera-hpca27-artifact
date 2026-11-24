#pragma once

#include "p3_challenger/traits.hpp"
#include "p3_symmetric/hash.hpp"
#include "p3_symmetric/hasher.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_challenger {

template <class T, class Hasher, std::size_t OutputLength>
  requires p3_symmetric::CryptographicHasher<
      Hasher, T, std::array<T, OutputLength>>
class HashChallenger {
  static_assert(OutputLength > 0,
                "a hash challenger needs a nonempty digest");

 public:
  using value_type = T;
  using digest_type = std::array<T, OutputLength>;

  explicit HashChallenger(std::vector<T> initial_state, Hasher hasher)
      : input_buffer_(std::move(initial_state)), hasher_(std::move(hasher)) {}

  void observe(const T &value) {
    output_buffer_.clear();
    input_buffer_.push_back(value);
  }

  template <std::size_t N>
  void observe(const std::array<T, N> &values) {
    output_buffer_.clear();
    input_buffer_.insert(input_buffer_.end(), values.begin(), values.end());
  }

  template <class FieldTag, std::size_t N>
  void observe(const p3_symmetric::Hash<FieldTag, T, N> &hash) {
    observe(hash.digest());
  }

  template <class FieldTag, std::size_t N>
  void observe(
      const p3_symmetric::MerkleCap<FieldTag, std::array<T, N>> &cap) {
    output_buffer_.clear();
    for (const auto &digest : cap.roots())
      input_buffer_.insert(input_buffer_.end(), digest.begin(), digest.end());
  }

  void observe(const std::vector<std::vector<T>> &values) {
    output_buffer_.clear();
    for (const auto &row : values)
      input_buffer_.insert(input_buffer_.end(), row.begin(), row.end());
  }

  template <class U>
    requires std::same_as<U, T>
  T sample() {
    if (output_buffer_.empty())
      flush();
    T result = std::move(output_buffer_.back());
    output_buffer_.pop_back();
    return result;
  }

  [[nodiscard]] digest_type finalize() && {
    flush();
    digest_type result{};
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = output_buffer_[i];
    return result;
  }

  void flush() {
    const digest_type output = hasher_.hash_iter(
        std::span<const T>(input_buffer_.data(), input_buffer_.size()));
    input_buffer_.assign(output.begin(), output.end());
    output_buffer_.assign(output.begin(), output.end());
  }

  [[nodiscard]] const std::vector<T> &input_buffer() const noexcept {
    return input_buffer_;
  }
  [[nodiscard]] const std::vector<T> &output_buffer() const noexcept {
    return output_buffer_;
  }

 private:
  std::vector<T> input_buffer_;
  std::vector<T> output_buffer_;
  Hasher hasher_;
};

} // namespace p3_challenger
