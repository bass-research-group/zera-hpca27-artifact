#pragma once

#include "p3_baby_bear.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace p3_dft {

class GpuKeccakTrace {
public:
  using value_type = p3_baby_bear::BabyBear;
  static constexpr std::size_t WIDTH = 2633;
  static constexpr std::size_t ROUNDS = 24;
  static constexpr std::size_t STATE_WORDS = 25;

  explicit GpuKeccakTrace(
      std::span<const std::array<std::uint64_t, STATE_WORDS>> inputs) {
    if (inputs.size() >
        std::numeric_limits<std::size_t>::max() / ROUNDS)
      throw std::overflow_error("GPU Keccak trace row count overflow");
    const std::size_t rows = inputs.size() * ROUNDS;
    height_ = rows == 0 ? 1 : std::bit_ceil(rows);
    inputs_.reserve(inputs.size() * STATE_WORDS);
    for (const auto &state : inputs)
      inputs_.insert(inputs_.end(), state.begin(), state.end());
  }

  [[nodiscard]] constexpr std::size_t width() const noexcept {
    return WIDTH;
  }
  [[nodiscard]] std::size_t height() const noexcept { return height_; }
  [[nodiscard]] std::size_t num_inputs() const noexcept {
    return inputs_.size() / STATE_WORDS;
  }
  [[nodiscard]] std::span<const std::uint64_t> inputs() const noexcept {
    return inputs_;
  }

private:
  std::vector<std::uint64_t> inputs_;
  std::size_t height_ = 1;
};

} // namespace p3_dft
