#pragma once

#include "p3_util/integer.hpp"
#include "p3_util/linear_map.hpp"
#include "p3_util/zip_eq.hpp"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

namespace p3_util {

namespace detail {
template <class T>
void transpose_swap(T *a, T *b, std::size_t stride, std::size_t rows, std::size_t cols) {
  if (rows * cols < 64) {
    for (std::size_t i = 0; i < rows; ++i)
      for (std::size_t j = 0; j < cols; ++j)
        std::swap(a[i * stride + j], b[j * stride + i]);
    return;
  }
  if (rows > cols) {
    const auto top = rows / 2;
    transpose_swap(a, b, stride, top, cols);
    transpose_swap(a + top * stride, b + top, stride, rows - top, cols);
  } else {
    const auto left = cols / 2;
    transpose_swap(a, b, stride, rows, left);
    transpose_swap(a + left, b + left * stride, stride, rows, cols - left);
  }
}

template <class T>
void transpose_square(T *values, std::size_t log_stride, std::size_t log_size, std::size_t offset = 0) {
  if (log_size <= 3) {
    const auto end = offset + (std::size_t{1} << log_size);
    for (std::size_t i = offset + 1; i < end; ++i)
      for (std::size_t j = offset; j < i; ++j)
        std::swap(values[i + (j << log_stride)], values[(i << log_stride) + j]);
    return;
  }
  const auto half = std::size_t{1} << (log_size - 1);
  const auto stride = std::size_t{1} << log_stride;
  transpose_square(values, log_stride, log_size - 1, offset);
  transpose_swap(values + (offset << log_stride) + offset + half,
                 values + ((offset + half) << log_stride) + offset,
                 stride, half, half);
  transpose_square(values, log_stride, log_size - 1, offset + half);
}
} // namespace detail

constexpr std::size_t reverse_bits_len(std::size_t value, std::size_t bit_len) {
  if (bit_len > std::numeric_limits<std::size_t>::digits)
    throw std::invalid_argument("bit length exceeds size_t width");
  if (bit_len == 0) return 0;
#if defined(__clang__)
  if constexpr (sizeof(std::size_t) == 8)
    return static_cast<std::size_t>(__builtin_bitreverse64(value)) >> (64 - bit_len);
  else
    return static_cast<std::size_t>(__builtin_bitreverse32(value)) >> (32 - bit_len);
#else
  std::size_t result = 0;
  for (std::size_t i = 0; i < bit_len; ++i) { result = (result << 1) | (value & 1); value >>= 1; }
  return result;
#endif
}

constexpr std::size_t reverse_bits(std::size_t value, std::size_t length) {
  if (length == 0 || (length & (length - 1)) != 0)
    throw std::invalid_argument("length is not a nonzero power of two");
  return reverse_bits_len(value,
                          static_cast<std::size_t>(std::countr_zero(length)));
}

template <class T> void reverse_slice_index_bits(std::span<T> values) {
  if (values.empty()) return;
  const auto log_size = log2_strict_usize_or_throw(values.size());
  if (sizeof(T) * values.size() <= (std::size_t{1} << 16)) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto j = reverse_bits_len(i, log_size);
      if (i < j) std::swap(values[i], values[j]);
    }
    return;
  }
  const auto log_chunks = log_size / 2;
  const auto log_chunk_size = log_size - log_chunks;
  const auto chunk_size = std::size_t{1} << log_chunk_size;
  const auto reverse_chunks = [&](std::span<T> data) {
    for (std::size_t i = 0; i < (std::size_t{1} << log_chunks); ++i) {
      const auto j = reverse_bits_len(i, log_chunks);
      if (i < j) std::swap_ranges(data.begin() + static_cast<std::ptrdiff_t>(i * chunk_size),
                                  data.begin() + static_cast<std::ptrdiff_t>((i + 1) * chunk_size),
                                  data.begin() + static_cast<std::ptrdiff_t>(j * chunk_size));
    }
  };
  reverse_chunks(values);
  detail::transpose_square(values.data(), log_chunk_size, log_chunks);
  if (log_chunks != log_chunk_size)
    detail::transpose_square(values.data() + (std::size_t{1} << log_chunks),
                             log_chunk_size, log_chunks);
  reverse_chunks(values);
}

template <class T> std::vector<std::span<T>> bounded_chunks(std::span<T> values,
                                                           std::size_t chunk_size) {
  if (chunk_size == 0) throw std::invalid_argument("chunk size must be nonzero");
  std::vector<std::span<T>> chunks;
  chunks.reserve(values.size() / chunk_size + (values.size() % chunk_size != 0));
  for (std::size_t offset = 0; offset < values.size(); offset += chunk_size)
    chunks.emplace_back(values.subspan(offset, std::min(chunk_size, values.size() - offset)));
  return chunks;
}

template <std::size_t BufferLen, std::ranges::input_range Input, class Callback>
  requires std::convertible_to<std::ranges::range_reference_t<Input>, std::uint8_t> &&
           std::invocable<Callback &, std::span<const std::uint8_t>>
void apply_to_chunks(Input &&input, Callback &&callback) {
  if constexpr (BufferLen == 0) {
    return;
  } else {
    std::array<std::uint8_t, BufferLen> buffer{};
    std::size_t used = 0;
    for (auto &&byte : input) {
      buffer[used++] = static_cast<std::uint8_t>(byte);
      if (used == BufferLen) {
        std::invoke(callback,
                    std::span<const std::uint8_t>(buffer.data(), used));
        used = 0;
      }
    }
    if (used != 0)
      std::invoke(callback,
                  std::span<const std::uint8_t>(buffer.data(), used));
  }
}
}  // namespace p3_util
