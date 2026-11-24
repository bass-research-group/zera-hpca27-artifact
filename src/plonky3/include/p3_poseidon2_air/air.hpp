#pragma once

#include "p3_air.hpp"
#include "p3_poseidon2_air/columns.hpp"
#include "p3_poseidon2_air/constants.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace p3_poseidon2_air {

template <class F, class LinearLayers> class Poseidon2Air {
 public:
  explicit Poseidon2Air(RoundConstants<F> constants)
      : constants_(std::move(constants)) {}

  [[nodiscard]] constexpr std::size_t width() const {
    return NUM_POSEIDON2_COLS;
  }
  [[nodiscard]] constexpr std::size_t num_constraints() const {
    return 282;
  }
  [[nodiscard]] constexpr std::size_t max_constraint_degree() const {
    return 3;
  }
  [[nodiscard]] std::vector<std::size_t>
  main_next_row_columns() const {
    return {};
  }
  [[nodiscard]] const RoundConstants<F> &constants() const {
    return constants_;
  }

  template <class Builder> void eval(Builder &builder) const {
    eval_one(builder, builder.main().current_slice());
  }

  template <class Builder>
  void eval_one(Builder &builder,
                std::span<const typename Builder::Var> row) const {
    using Expr = typename Builder::Expr;
    std::array<Expr, WIDTH> state{};
    for (std::size_t i = 0; i < WIDTH; ++i)
      state[i] = Expr(row[INPUTS_OFFSET + i]);

    LinearLayers::external_linear_layer(state);
    for (std::size_t round = 0; round < HALF_FULL_ROUNDS; ++round)
      eval_full_round(builder, row, state, round, false);
    for (std::size_t round = 0; round < PARTIAL_ROUNDS; ++round)
      eval_partial_round(builder, row, state, round);
    for (std::size_t round = 0; round < HALF_FULL_ROUNDS; ++round)
      eval_full_round(builder, row, state, round, true);
  }

 private:
  template <class Builder>
  void eval_full_round(
      Builder &builder, std::span<const typename Builder::Var> row,
      std::array<typename Builder::Expr, WIDTH> &state,
      std::size_t round, bool ending) const {
    using Expr = typename Builder::Expr;
    const auto &round_constants =
        ending ? constants_.ending_full_round_constants[round]
               : constants_.beginning_full_round_constants[round];
    for (std::size_t i = 0; i < WIDTH; ++i) {
      const std::size_t register_column =
          ending ? ending_sbox(round, i)
                 : beginning_sbox(round, i);
      const Expr x = state[i] + Expr(round_constants[i]);
      const Expr committed_x3(row[register_column]);
      builder.assert_eq(committed_x3, x * x * x);
      state[i] = committed_x3 * committed_x3 * x;
    }
    LinearLayers::external_linear_layer(state);
    for (std::size_t i = 0; i < WIDTH; ++i) {
      const std::size_t post_column =
          ending ? ending_post(round, i)
                 : beginning_post(round, i);
      const Expr post(row[post_column]);
      builder.assert_eq(state[i], post);
      state[i] = post;
    }
  }

  template <class Builder>
  void eval_partial_round(
      Builder &builder, std::span<const typename Builder::Var> row,
      std::array<typename Builder::Expr, WIDTH> &state,
      std::size_t round) const {
    using Expr = typename Builder::Expr;
    const Expr x =
        state[0] + Expr(constants_.partial_round_constants[round]);
    const Expr committed_x3(row[partial_sbox(round)]);
    builder.assert_eq(committed_x3, x * x * x);
    const Expr x7 = committed_x3 * committed_x3 * x;
    const Expr post(row[partial_post_sbox(round)]);
    builder.assert_eq(x7, post);
    state[0] = post;
    LinearLayers::internal_linear_layer(state);
  }

  RoundConstants<F> constants_;
};

template <class F, class LinearLayers>
class VectorizedPoseidon2Air {
 public:
  explicit VectorizedPoseidon2Air(RoundConstants<F> constants)
      : air_(std::move(constants)) {}

  [[nodiscard]] constexpr std::size_t width() const {
    return NUM_VECTORIZED_POSEIDON2_COLS;
  }
  [[nodiscard]] constexpr std::size_t num_constraints() const {
    return 2256;
  }
  [[nodiscard]] constexpr std::size_t max_constraint_degree() const {
    return 3;
  }
  [[nodiscard]] std::vector<std::size_t>
  main_next_row_columns() const {
    return {};
  }
  [[nodiscard]] const RoundConstants<F> &constants() const {
    return air_.constants();
  }

  template <class Builder> void eval(Builder &builder) const {
    const auto row = builder.main().current_slice();
    for (std::size_t lane = 0; lane < VECTOR_LEN; ++lane)
      air_.eval_one(
          builder, row.subspan(lane * NUM_POSEIDON2_COLS,
                               NUM_POSEIDON2_COLS));
  }

 private:
  Poseidon2Air<F, LinearLayers> air_;
};

} // namespace p3_poseidon2_air
