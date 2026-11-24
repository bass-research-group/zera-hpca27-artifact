#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_poseidon2_air.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

using p3_baby_bear::BabyBear;
using p3_baby_bear::GenericPoseidon2LinearLayersBabyBear;
using namespace p3_poseidon2_air;

namespace {

class EvalBuilder : public p3_air::AirBuilderMixin<EvalBuilder> {
 public:
  using F = BabyBear;
  using Expr = BabyBear;
  using Var = BabyBear;
  using EF = BabyBear;
  using ExprEF = BabyBear;
  using VarEF = BabyBear;

  explicit EvalBuilder(std::span<const BabyBear> row)
      : main_(row, row), empty_({}, {}) {}

  p3_air::RowWindow<BabyBear> main() const { return main_; }
  p3_air::RowWindow<BabyBear> preprocessed() const {
    return empty_;
  }
  BabyBear is_first_row() const { return BabyBear::zero(); }
  BabyBear is_last_row() const { return BabyBear::zero(); }
  BabyBear is_transition() const { return BabyBear::zero(); }
  void assert_zero(BabyBear value) {
    constraints.push_back(value);
  }
  void assert_zero_ext(BabyBear value) {
    constraints.push_back(value);
  }
  std::span<const BabyBear> public_values() const { return {}; }
  std::span<const BabyBear> periodic_values() const { return {}; }

  std::vector<BabyBear> constraints;

 private:
  p3_air::RowWindow<BabyBear> main_;
  p3_air::RowWindow<BabyBear> empty_;
};

using ScalarAir =
    Poseidon2Air<BabyBear,
                  GenericPoseidon2LinearLayersBabyBear>;
using VectorAir =
    VectorizedPoseidon2Air<
        BabyBear, GenericPoseidon2LinearLayersBabyBear>;

RoundConstants<BabyBear> constants() {
  std::mt19937_64 rng(1);
  return RoundConstants<BabyBear>::from_rng(rng);
}

std::size_t nonzero_constraints(const ScalarAir &air,
                                std::span<const BabyBear> row) {
  EvalBuilder builder(row);
  air.eval(builder);
  return static_cast<std::size_t>(std::ranges::count_if(
      builder.constraints,
      [](BabyBear value) { return value != BabyBear::zero(); }));
}

} // namespace

static_assert(p3_air::BaseAir<ScalarAir>);
static_assert(p3_air::Air<
              ScalarAir, p3_air::SymbolicAirBuilder<BabyBear>>);
static_assert(p3_air::BaseAir<VectorAir>);
static_assert(p3_air::Air<
              VectorAir, p3_air::SymbolicAirBuilder<BabyBear>>);

TEST_CASE("Poseidon2 width-16 linear layers match direct matrices") {
  std::array<BabyBear, WIDTH> input{};
  for (std::size_t i = 0; i < WIDTH; ++i)
    input[i] = BabyBear::from_u32(
        static_cast<std::uint32_t>(i + 1));

  auto expected_external = input;
  constexpr std::array<std::array<std::uint32_t, 4>, 4> mat{{
      {{2, 3, 1, 1}}, {{1, 2, 3, 1}},
      {{1, 1, 2, 3}}, {{3, 1, 1, 2}},
  }};
  for (std::size_t chunk = 0; chunk < 4; ++chunk) {
    std::array<BabyBear, 4> transformed{};
    for (std::size_t row = 0; row < 4; ++row)
      for (std::size_t column = 0; column < 4; ++column)
        transformed[row] +=
            expected_external[4 * chunk + column] *
            BabyBear::from_u32(mat[row][column]);
    for (std::size_t row = 0; row < 4; ++row)
      expected_external[4 * chunk + row] = transformed[row];
  }
  std::array<BabyBear, 4> sums{};
  for (std::size_t i = 0; i < WIDTH; ++i)
    sums[i % 4] += expected_external[i];
  for (std::size_t i = 0; i < WIDTH; ++i)
    expected_external[i] += sums[i % 4];

  auto actual_external = input;
  GenericPoseidon2LinearLayersBabyBear::
      external_linear_layer(actual_external);
  REQUIRE(actual_external == expected_external);

  BabyBear sum = BabyBear::zero();
  for (BabyBear value : input)
    sum += value;
  auto expected_internal = input;
  for (std::size_t i = 0; i < WIDTH; ++i)
    expected_internal[i] =
        sum + input[i] *
                  p3_baby_bear::
                      BABYBEAR_POSEIDON2_INTERNAL_DIAGONAL_16[i];
  auto actual_internal = input;
  GenericPoseidon2LinearLayersBabyBear::
      internal_linear_layer(actual_internal);
  REQUIRE(actual_internal == expected_internal);
}

TEST_CASE("Poseidon2 constants validate shape and seeded generation") {
  std::mt19937_64 rng_a(7);
  std::mt19937_64 rng_b(7);
  REQUIRE(RoundConstants<BabyBear>::from_rng(rng_a) ==
          RoundConstants<BabyBear>::from_rng(rng_b));

  const auto generated = constants();
  REQUIRE(RoundConstants<BabyBear>::checked(
              generated.beginning_full_round_constants,
              generated.partial_round_constants,
              generated.ending_full_round_constants) == generated);
  REQUIRE_THROWS_AS(
      RoundConstants<BabyBear>::checked(
          std::span(generated.beginning_full_round_constants).first(3),
          generated.partial_round_constants,
          generated.ending_full_round_constants),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      RoundConstants<BabyBear>::checked(
          generated.beginning_full_round_constants,
          std::span(generated.partial_round_constants).first(12),
          generated.ending_full_round_constants),
      std::invalid_argument);
}

TEST_CASE("Poseidon2 scalar trace satisfies AIR and corruption fails") {
  const auto round_constants = constants();
  const ScalarAir air(round_constants);
  std::mt19937_64 rng(11);
  auto trace =
      generate_trace_rows<
          BabyBear, GenericPoseidon2LinearLayersBabyBear>(
          random_inputs<BabyBear>(1, rng), round_constants);
  REQUIRE(trace.dimensions() ==
          p3_matrix::Dimensions{NUM_POSEIDON2_COLS, 1});
  REQUIRE(nonzero_constraints(air, trace.row_slice(0)) == 0);

  const std::array corrupt_columns{
      INPUTS_OFFSET, beginning_sbox(0, 0),
      partial_post_sbox(0), ending_post(0, 0)};
  for (const std::size_t column : corrupt_columns) {
    auto corrupted = trace;
    corrupted.at(0, column) += BabyBear::one();
    REQUIRE(nonzero_constraints(air, corrupted.row_slice(0)) > 0);
  }
}

TEST_CASE("Poseidon2 vectorized shape and AIR metadata are exact") {
  const auto round_constants = constants();
  const ScalarAir scalar(round_constants);
  const VectorAir vectorized(round_constants);
  REQUIRE(scalar.width() == 298);
  REQUIRE(vectorized.width() == 2384);
  REQUIRE(vectorized.num_constraints() == 2256);
  REQUIRE(vectorized.max_constraint_degree() == 3);
  REQUIRE(vectorized.main_next_row_columns().empty());

  const auto layout = p3_air::layout_from_air(vectorized);
  const auto constraints =
      p3_air::get_symbolic_constraints<BabyBear>(
          vectorized, layout);
  REQUIRE(constraints.size() == 2256);
  REQUIRE(p3_air::get_max_constraint_degree<BabyBear>(
              vectorized, layout, 2) == 3);

  std::mt19937_64 rng(19);
  auto trace = generate_vectorized_trace_rows<
      BabyBear, GenericPoseidon2LinearLayersBabyBear>(
      random_inputs<BabyBear>(8, rng), round_constants);
  REQUIRE(trace.dimensions() ==
          p3_matrix::Dimensions{
              NUM_VECTORIZED_POSEIDON2_COLS, 1});
  EvalBuilder builder(trace.row_slice(0));
  vectorized.eval(builder);
  REQUIRE(builder.constraints.size() == 2256);
  REQUIRE(std::ranges::all_of(
      builder.constraints,
      [](BabyBear value) { return value == BabyBear::zero(); }));

  REQUIRE_THROWS_AS(
      (generate_vectorized_trace_rows<
          BabyBear, GenericPoseidon2LinearLayersBabyBear>(
          random_inputs<BabyBear>(7, rng), round_constants)),
      std::invalid_argument);
}
