#pragma once

#include "p3_merkle_tree/error.hpp"
#include "p3_matrix/matrix.hpp"
#include "p3_util/expected.hpp"
#include "p3_util/integer.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace p3_merkle_tree {

struct ArityAndPositions {
  std::vector<std::size_t> arity_schedule;
  std::vector<std::size_t> query_positions;
  friend bool operator==(const ArityAndPositions &,
                         const ArityAndPositions &) = default;
};

inline std::expected<std::size_t, MerkleTreeError>
validate_commit_reachable_heights(std::span<const std::size_t> heights) {
  if (heights.empty())
    return std::unexpected(
        MerkleTreeError{.code = MerkleTreeErrorCode::EmptyBatch});
  const std::size_t max_height =
      *std::ranges::max_element(heights);
  if (max_height == 0)
    return std::unexpected(
        MerkleTreeError{.code = MerkleTreeErrorCode::EmptyBatch});

  const std::size_t log_max_height =
      p3_util::log2_ceil_usize(max_height);
  for (const std::size_t height : heights) {
    const std::size_t log_height = p3_util::log2_ceil_usize(height);
    const std::size_t bits_reduced = log_max_height - log_height;
    const std::size_t expected_height =
        ((max_height - 1) >> bits_reduced) + 1;
    if (height != expected_height) {
      return std::unexpected(MerkleTreeError{
          .code = MerkleTreeErrorCode::IncompatibleHeights,
          .expected = expected_height,
          .height = height,
          .max_height = max_height,
          .bits_reduced = bits_reduced,
      });
    }
  }
  return max_height;
}

inline std::size_t
validate_commit_reachable_heights_or_throw(
    std::span<const std::size_t> heights) {
  const auto result = validate_commit_reachable_heights(heights);
  if (!result)
    throw std::invalid_argument(result.error().message());
  return *result;
}

inline constexpr std::size_t padded_len(std::size_t raw_len,
                                        std::size_t arity = 2) {
  if (arity < 2 || !std::has_single_bit(arity))
    throw std::invalid_argument("Merkle arity must be a power of two");
  if (raw_len <= 1)
    return raw_len;
  if (raw_len > std::numeric_limits<std::size_t>::max() - (arity - 1))
    throw std::overflow_error("Merkle layer padding overflow");
  if (raw_len < arity)
    return arity;
  return ((raw_len + arity - 1) / arity) * arity;
}

inline std::size_t next_power_of_two(std::size_t value) {
  if (value == 0)
    return 1;
  const auto result =
      p3_util::checked_pow2(p3_util::log2_ceil_usize(value));
  if (!result)
    throw std::overflow_error("Merkle height power-of-two overflow");
  return *result;
}

template <class T>
std::expected<void, MerkleTreeError>
check_widths(std::span<const p3_matrix::Dimensions> dimensions,
             std::span<const std::vector<T>> opened_values) {
  for (std::size_t matrix = 0; matrix < dimensions.size(); ++matrix) {
    if (opened_values[matrix].size() != dimensions[matrix].width) {
      return std::unexpected(MerkleTreeError{
          .code = MerkleTreeErrorCode::WrongWidth,
          .matrix = matrix,
          .expected = dimensions[matrix].width,
          .got = opened_values[matrix].size(),
      });
    }
  }
  return {};
}

} // namespace p3_merkle_tree
