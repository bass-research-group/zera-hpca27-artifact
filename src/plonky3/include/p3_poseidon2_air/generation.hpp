#pragma once

#include "p3_field.hpp"
#include "p3_field/random.hpp"
#include "p3_matrix.hpp"
#include "p3_poseidon2_air/columns.hpp"
#include "p3_poseidon2_air/constants.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_poseidon2_air {

namespace detail {

template <class F> void generate_sbox(F &x, F &register_x3) {
  register_x3 = p3_field::cube(x);
  x = register_x3 * register_x3 * x;
}

template <class F, class LinearLayers>
void generate_full_round(std::span<F> row, std::array<F, WIDTH> &state,
                         const std::array<F, WIDTH> &round_constants,
                         std::size_t round, bool ending) {
  for (std::size_t i = 0; i < WIDTH; ++i) {
    state[i] += round_constants[i];
    F &register_x3 =
        row[ending ? ending_sbox(round, i) : beginning_sbox(round, i)];
    generate_sbox(state[i], register_x3);
  }
  LinearLayers::external_linear_layer(state);
  for (std::size_t i = 0; i < WIDTH; ++i)
    row[ending ? ending_post(round, i) : beginning_post(round, i)] = state[i];
}

template <class F, class LinearLayers>
void generate_row(std::span<F> row, const std::array<F, WIDTH> &input,
                  const RoundConstants<F> &constants) {
  if (row.size() != NUM_POSEIDON2_COLS)
    throw std::invalid_argument("Poseidon2 witness row has the wrong width");
  std::array<F, WIDTH> state = input;
  for (std::size_t i = 0; i < WIDTH; ++i)
    row[INPUTS_OFFSET + i] = input[i];

  LinearLayers::external_linear_layer(state);
  for (std::size_t round = 0; round < HALF_FULL_ROUNDS; ++round)
    generate_full_round<F, LinearLayers>(
        row, state, constants.beginning_full_round_constants[round], round,
        false);
  for (std::size_t round = 0; round < PARTIAL_ROUNDS; ++round) {
    state[0] += constants.partial_round_constants[round];
    generate_sbox(state[0], row[partial_sbox(round)]);
    row[partial_post_sbox(round)] = state[0];
    LinearLayers::internal_linear_layer(state);
  }
  for (std::size_t round = 0; round < HALF_FULL_ROUNDS; ++round)
    generate_full_round<F, LinearLayers>(
        row, state, constants.ending_full_round_constants[round], round, true);
}

template <class F, class LinearLayers, class PackedF>
void generate_vectorized_row_packed(
    std::span<F> row, std::span<const std::array<F, WIDTH>> inputs,
    const RoundConstants<F> &constants) {
  if (row.size() != NUM_VECTORIZED_POSEIDON2_COLS ||
      inputs.size() != PackedF::WIDTH)
    throw std::invalid_argument(
        "packed Poseidon2 witness row has the wrong shape");

  std::array<PackedF, WIDTH> state;
  for (std::size_t column = 0; column < WIDTH; ++column) {
    state[column] = PackedF::from_fn(
        [&](std::size_t lane) { return inputs[lane][column]; });
    for (std::size_t lane = 0; lane < PackedF::WIDTH; ++lane)
      row[lane * NUM_POSEIDON2_COLS + INPUTS_OFFSET + column] =
          inputs[lane][column];
  }

  LinearLayers::external_linear_layer(state);
  const auto full_round = [&](const std::array<F, WIDTH> &round_constants,
                              std::size_t round, bool ending) {
    std::array<PackedF, WIDTH> registers;
    for (std::size_t column = 0; column < WIDTH; ++column) {
      state[column] += PackedF::broadcast(round_constants[column]);
      registers[column] = p3_field::cube(state[column]);
      state[column] = registers[column] * registers[column] * state[column];
    }
    LinearLayers::external_linear_layer(state);
    for (std::size_t lane = 0; lane < PackedF::WIDTH; ++lane) {
      const std::size_t lane_offset = lane * NUM_POSEIDON2_COLS;
      for (std::size_t column = 0; column < WIDTH; ++column) {
        row[lane_offset + (ending ? ending_sbox(round, column)
                                  : beginning_sbox(round, column))] =
            registers[column].extract(lane);
        row[lane_offset + (ending ? ending_post(round, column)
                                  : beginning_post(round, column))] =
            state[column].extract(lane);
      }
    }
  };

  for (std::size_t round = 0; round < HALF_FULL_ROUNDS; ++round)
    full_round(constants.beginning_full_round_constants[round], round, false);
  for (std::size_t round = 0; round < PARTIAL_ROUNDS; ++round) {
    state[0] += PackedF::broadcast(constants.partial_round_constants[round]);
    const PackedF register_x3 = p3_field::cube(state[0]);
    state[0] = register_x3 * register_x3 * state[0];
    for (std::size_t lane = 0; lane < PackedF::WIDTH; ++lane) {
      const std::size_t lane_offset = lane * NUM_POSEIDON2_COLS;
      row[lane_offset + partial_sbox(round)] = register_x3.extract(lane);
      row[lane_offset + partial_post_sbox(round)] = state[0].extract(lane);
    }
    LinearLayers::internal_linear_layer(state);
  }
  for (std::size_t round = 0; round < HALF_FULL_ROUNDS; ++round)
    full_round(constants.ending_full_round_constants[round], round, true);
}

inline std::size_t checked_capacity(std::size_t elements,
                                    std::size_t extra_capacity_bits) {
  if (extra_capacity_bits >= std::numeric_limits<std::size_t>::digits ||
      elements >
          (std::numeric_limits<std::size_t>::max() >> extra_capacity_bits))
    throw std::overflow_error("Poseidon2 witness capacity overflow");
  return elements << extra_capacity_bits;
}

} // namespace detail

template <p3_field::Field F, class LinearLayers>
p3_matrix::RowMajorMatrix<F>
generate_trace_rows(std::vector<std::array<F, WIDTH>> inputs,
                    const RoundConstants<F> &constants,
                    std::size_t extra_capacity_bits = 0) {
  if (inputs.empty() || !std::has_single_bit(inputs.size()))
    throw std::invalid_argument(
        "Poseidon2 scalar input count must be a power of two");
  const std::size_t elements = inputs.size() * NUM_POSEIDON2_COLS;
  std::vector<F> values;
  values.reserve(detail::checked_capacity(elements, extra_capacity_bits));
  values.resize(elements);
  for (std::size_t row = 0; row < inputs.size(); ++row)
    detail::generate_row<F, LinearLayers>(
        std::span<F>(values).subspan(row * NUM_POSEIDON2_COLS,
                                     NUM_POSEIDON2_COLS),
        inputs[row], constants);
  return p3_matrix::RowMajorMatrix<F>(std::move(values), NUM_POSEIDON2_COLS);
}

template <p3_field::Field F, class LinearLayers>
p3_matrix::RowMajorMatrix<F>
generate_vectorized_trace_rows(std::vector<std::array<F, WIDTH>> inputs,
                               const RoundConstants<F> &constants,
                               std::size_t extra_capacity_bits = 0) {
  if (inputs.size() % VECTOR_LEN != 0 ||
      !std::has_single_bit(inputs.size() / VECTOR_LEN))
    throw std::invalid_argument(
        "Poseidon2 vectorized input count must be eight times a power of two");
  const std::size_t rows = inputs.size() / VECTOR_LEN;
  const std::size_t elements = rows * NUM_VECTORIZED_POSEIDON2_COLS;
  p3_matrix::MatrixVector<F> values;
  values.reserve(detail::checked_capacity(elements, extra_capacity_bits));
  p3_matrix::resize_for_overwrite(values, elements);
  using PackedF = typename p3_field::field_traits<F>::Packing;
  if constexpr (PackedF::WIDTH == VECTOR_LEN) {
    cilk_for(std::size_t row = 0; row < rows; ++row) {
      detail::generate_vectorized_row_packed<F, LinearLayers, PackedF>(
          std::span<F>(values).subspan(row * NUM_VECTORIZED_POSEIDON2_COLS,
                                       NUM_VECTORIZED_POSEIDON2_COLS),
          std::span<const std::array<F, WIDTH>>(inputs).subspan(
              row * VECTOR_LEN, VECTOR_LEN),
          constants);
    }
  } else {
    cilk_for(std::size_t row = 0; row < rows;
             ++row) for (std::size_t lane = 0; lane < VECTOR_LEN; ++lane)
        detail::generate_row<F, LinearLayers>(
            std::span<F>(values).subspan(row * NUM_VECTORIZED_POSEIDON2_COLS +
                                             lane * NUM_POSEIDON2_COLS,
                                         NUM_POSEIDON2_COLS),
            inputs[row * VECTOR_LEN + lane], constants);
  }
  return p3_matrix::RowMajorMatrix<F>(std::move(values),
                                      NUM_VECTORIZED_POSEIDON2_COLS);
}

template <class F, std::uniform_random_bit_generator Rng>
std::vector<std::array<F, WIDTH>> random_inputs(std::size_t count, Rng &rng) {
  std::vector<std::array<F, WIDTH>> inputs(count);
  for (auto &input : inputs)
    for (F &value : input)
      value = p3_field::sample_field<F>(rng);
  return inputs;
}

} // namespace p3_poseidon2_air
