#pragma once

#include "p3_security.hpp"
#include "p3_util/integer.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace p3_fri {

template <class M> struct FriParameters {
  std::size_t log_blowup{};
  std::size_t log_final_poly_len{};
  std::size_t max_log_arity{};
  std::size_t num_queries{};
  std::size_t commit_proof_of_work_bits{};
  std::size_t query_proof_of_work_bits{};
  M mmcs;

  [[nodiscard]] std::size_t blowup() const {
    return checked_power(log_blowup);
  }
  [[nodiscard]] std::size_t final_poly_len() const {
    return checked_power(log_final_poly_len);
  }
  [[nodiscard]] std::size_t max_arity() const {
    return checked_power(max_log_arity);
  }
  [[nodiscard]] std::size_t conjectured_soundness_bits() const {
    if (num_queries != 0 &&
        log_blowup >
            (std::numeric_limits<std::size_t>::max() -
             query_proof_of_work_bits) /
                num_queries)
      throw std::overflow_error("FRI soundness bit count overflow");
    return log_blowup * num_queries + query_proof_of_work_bits;
  }
  [[nodiscard]] constexpr p3_security::FriRegime security_regime() const {
    return {.log_blowup = log_blowup,
            .num_queries = num_queries,
            .log_final_poly_len = log_final_poly_len,
            .max_log_arity = max_log_arity,
            .commit_pow_bits = commit_proof_of_work_bits,
            .query_pow_bits = query_proof_of_work_bits};
  }

  static FriParameters new_testing(M mmcs,
                                   std::size_t log_final_poly_len) {
    return {2, log_final_poly_len, 1, 2, 1, 1, std::move(mmcs)};
  }
  static FriParameters new_benchmark(M mmcs) {
    return {1, 0, 1, 100, 0, 16, std::move(mmcs)};
  }
  static FriParameters new_testing_zk(
      M mmcs, std::size_t log_final_poly_len) {
    return {2, log_final_poly_len, 1, 2, 1, 1, std::move(mmcs)};
  }
  static FriParameters new_benchmark_zk(M mmcs) {
    return {2, 0, 1, 100, 0, 16, std::move(mmcs)};
  }

 private:
  static std::size_t checked_power(std::size_t exponent) {
    const auto value = p3_util::checked_pow2(exponent);
    if (!value)
      throw std::overflow_error("FRI power-of-two parameter overflow");
    return *value;
  }
};

inline std::size_t compute_log_arity_for_round(
    std::size_t log_current_height,
    std::optional<std::size_t> next_input_log_height,
    std::size_t log_final_height, std::size_t max_log_arity) {
  if (max_log_arity == 0)
    throw std::invalid_argument("FRI max log arity must be nonzero");
  if (log_current_height <= log_final_height)
    throw std::invalid_argument("FRI round is already at final height");
  std::size_t max_fold = log_current_height - log_final_height;
  if (next_input_log_height) {
    if (*next_input_log_height >= log_current_height)
      throw std::invalid_argument(
          "next FRI input height must be strictly smaller");
    max_fold = std::min(max_fold,
                        log_current_height - *next_input_log_height);
  }
  return std::min(max_fold, max_log_arity);
}

} // namespace p3_fri
