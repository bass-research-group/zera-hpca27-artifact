#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace p3_util {

constexpr std::size_t log2_ceil_usize(std::size_t value) {
  return value == 0 ? 0
                    : static_cast<std::size_t>(std::bit_width(value - 1));
}

constexpr std::size_t log2_floor_usize(std::size_t value) {
  return value == 0 ? 0
                    : static_cast<std::size_t>(std::bit_width(value) - 1);
}

constexpr std::uint64_t log2_ceil_u64(std::uint64_t value) {
  return value == 0 ? 0
                    : static_cast<std::uint64_t>(std::bit_width(value - 1));
}

constexpr std::optional<std::size_t> checked_pow2(std::size_t log_degree) {
  if (log_degree >= std::numeric_limits<std::size_t>::digits)
    return std::nullopt;
  return std::size_t{1} << log_degree;
}

constexpr std::optional<std::pair<std::size_t, std::size_t>>
checked_log_size_sum(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    return std::nullopt;
  const std::size_t sum = a + b;
  const auto size = checked_pow2(sum);
  if (!size)
    return std::nullopt;
  return std::pair{sum, *size};
}

constexpr std::optional<std::size_t> log2_strict_usize(std::size_t value) {
  if (value == 0 || !std::has_single_bit(value))
    return std::nullopt;
  return std::countr_zero(value);
}

constexpr std::size_t log2_strict_usize_or_throw(std::size_t value) {
  const auto result = log2_strict_usize(value);
  if (!result)
    throw std::invalid_argument("value is not a nonzero power of two");
  return *result;
}

template <std::size_t N> constexpr std::array<std::size_t, N> indices_arr() {
  std::array<std::size_t, N> indices{};
  for (std::size_t i = 0; i < N; ++i)
    indices[i] = i;
  return indices;
}

} // namespace p3_util
