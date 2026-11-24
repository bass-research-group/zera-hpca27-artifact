#pragma once

#include <array>
#include <cstddef>

namespace p3_poseidon2 {

template <class R>
void apply_mat4(std::array<R, 4> &x) {
  const R t01 = x[0] + x[1];
  const R t23 = x[2] + x[3];
  const R t0123 = t01 + t23;
  const R t01123 = t0123 + x[1];
  const R t01233 = t0123 + x[3];
  x[3] = t01233 + x[0] + x[0];
  x[1] = t01123 + x[2] + x[2];
  x[0] = t01123 + t01;
  x[2] = t01233 + t23;
}

template <class R>
void mds_light_permutation(std::array<R, 16> &state) {
  for (std::size_t chunk = 0; chunk < 4; ++chunk) {
    std::array<R, 4> values{};
    for (std::size_t i = 0; i < 4; ++i)
      values[i] = state[4 * chunk + i];
    apply_mat4(values);
    for (std::size_t i = 0; i < 4; ++i)
      state[4 * chunk + i] = values[i];
  }

  std::array<R, 4> sums{state[0], state[1], state[2], state[3]};
  for (std::size_t chunk = 1; chunk < 4; ++chunk)
    for (std::size_t i = 0; i < 4; ++i)
      sums[i] = sums[i] + state[4 * chunk + i];
  for (std::size_t i = 0; i < 16; ++i)
    state[i] = state[i] + sums[i % 4];
}

template <class F, class R>
void internal_1_plus_diag(
    std::array<R, 16> &state,
    const std::array<F, 16> &diagonal) {
  R sum = state[0];
  for (std::size_t i = 1; i < state.size(); ++i)
    sum = sum + state[i];
  for (std::size_t i = 0; i < state.size(); ++i)
    state[i] = sum + state[i] * R(diagonal[i]);
}

} // namespace p3_poseidon2
