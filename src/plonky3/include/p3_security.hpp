#pragma once

#include <cstddef>

namespace p3_security {

struct FriRegime {
  std::size_t log_blowup{};
  std::size_t num_queries{};
  std::size_t log_final_poly_len{};
  std::size_t max_log_arity{};
  std::size_t commit_pow_bits{};
  std::size_t query_pow_bits{};

  friend constexpr bool operator==(FriRegime, FriRegime) = default;
};

} // namespace p3_security
