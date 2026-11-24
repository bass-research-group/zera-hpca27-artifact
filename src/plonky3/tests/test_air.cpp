#include "catch_amalgamated.hpp"
#include "p3_air.hpp"
#include "p3_baby_bear.hpp"
#include "p3_uni_stark/folder.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

using p3_air::AirLayout;
using p3_air::RowWindow;
using p3_air::SelectorKind;
using p3_air::SymbolicAirBuilder;
using p3_air::SymbolicExpression;
using p3_air::SymbolicVariable;
using p3_air::VariableKind;
using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;

namespace {

struct SmallAir {
  std::size_t width() const { return 2; }
  std::size_t num_public_values() const { return 1; }

  template <class Builder> void eval(Builder &builder) const {
    using Expr = typename Builder::Expr;
    const auto main = builder.main();
    const Expr x(main.current_slice()[0]);
    const Expr y(main.current_slice()[1]);
    const Expr next_x(main.next_slice()[0]);
    builder.when_first_row().assert_one(x);
    builder.when_transition().assert_eq(next_x, x + Expr::one());
    builder.assert_zero(y - x.square());
    builder.assert_zero(Expr(builder.public_values()[0]) - y);
  }
};

struct ExtensionDegreeAir {
  std::size_t width() const { return 1; }
  template <class Builder> void eval(Builder &builder) const {
    using ExprEF = typename Builder::ExprEF;
    const ExprEF x(builder.permutation().current_slice()[0]);
    builder.assert_zero_ext(x * x * x);
  }
};

struct PeriodicProductAir {
  std::size_t width() const { return 1; }
  std::size_t num_periodic_columns() const { return 2; }
  std::vector<std::vector<BabyBear>> periodic_columns() const {
    return {{BabyBear::one(), BabyBear::zero()},
            {BabyBear::zero(), BabyBear::one()}};
  }
  template <class Builder> void eval(Builder &builder) const {
    using Expr = typename Builder::Expr;
    builder.assert_zero(Expr(builder.periodic_values()[0]) *
                        Expr(builder.periodic_values()[1]));
  }
};

class EvalBuilder : public p3_air::AirBuilderMixin<EvalBuilder> {
public:
  using F = BabyBear;
  using Expr = BabyBear;
  using Var = BabyBear;
  using EF = BabyBear;
  using ExprEF = BabyBear;
  using VarEF = BabyBear;

  EvalBuilder(std::span<const BabyBear> current,
              std::span<const BabyBear> next)
      : main_(current, next), empty_({}, {}) {}

  RowWindow<BabyBear> main() const { return main_; }
  RowWindow<BabyBear> preprocessed() const { return empty_; }
  BabyBear is_first_row() const { return first_; }
  BabyBear is_last_row() const { return last_; }
  BabyBear is_transition() const { return transition_; }
  void assert_zero(BabyBear value) { constraints.push_back(value); }
  void assert_zero_ext(BabyBear value) { constraints.push_back(value); }
  std::span<const BabyBear> public_values() const { return public_; }
  std::span<const BabyBear> periodic_values() const { return periodic_; }

  BabyBear first_ = BabyBear::zero();
  BabyBear last_ = BabyBear::zero();
  BabyBear transition_ = BabyBear::one();
  std::vector<BabyBear> public_;
  std::vector<BabyBear> periodic_;
  std::vector<BabyBear> constraints;

private:
  RowWindow<BabyBear> main_;
  RowWindow<BabyBear> empty_;
};

} // namespace

static_assert(p3_air::BaseAir<SmallAir>);
static_assert(p3_air::Air<SmallAir, SymbolicAirBuilder<BabyBear>>);
static_assert(p3_air::AirBuilder<EvalBuilder>);

TEST_CASE("RowWindow exposes checked current and next rows") {
  const std::array<int, 2> current{1, 2};
  const std::array<int, 2> next{3, 4};
  RowWindow<int> window{std::span<const int>(current),
                        std::span<const int>(next)};
  REQUIRE(window.width() == 2);
  REQUIRE(window.current(1) == 2);
  REQUIRE(window.next(0) == 3);
  REQUIRE_FALSE(window.current(2));

  const std::array<int, 1> short_row{5};
  REQUIRE_THROWS_AS(
      (RowWindow(std::span<const int>(current),
                 std::span<const int>(short_row))),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      RowWindow<int>::from_view(
          p3_matrix::RowMajorMatrix<int>({1, 2, 3}, 1)),
      std::invalid_argument);
}

TEST_CASE("AIR integer utilities preserve little-endian conventions") {
  const auto bits32 = p3_air::u32_to_bits_le<BabyBear>(0x80000005U);
  REQUIRE(bits32[0] == BabyBear::one());
  REQUIRE(bits32[1] == BabyBear::zero());
  REQUIRE(bits32[2] == BabyBear::one());
  REQUIRE(bits32[31] == BabyBear::one());

  const auto bits64 = p3_air::u64_to_bits_le<BabyBear>(std::uint64_t{1} << 63);
  REQUIRE(bits64[63] == BabyBear::one());
  REQUIRE(bits64[0] == BabyBear::zero());

  const auto limbs =
      p3_air::u64_to_16_bit_limbs<BabyBear>(0x1234abcd9876fedcULL);
  REQUIRE(limbs[0] == BabyBear::from_u32(0xfedc));
  REQUIRE(limbs[1] == BabyBear::from_u32(0x9876));
  REQUIRE(limbs[2] == BabyBear::from_u32(0xabcd));
  REQUIRE(limbs[3] == BabyBear::from_u32(0x1234));

  const std::array<BabyBear, 4> pattern{
      BabyBear::one(), BabyBear::one(), BabyBear::zero(), BabyBear::one()};
  REQUIRE(p3_air::pack_bits_le<BabyBear>(pattern) == BabyBear::from_u32(11));
  REQUIRE(p3_air::checked_xor<BabyBear>(pattern) == BabyBear::one());
  REQUIRE(p3_air::checked_andn(BabyBear::zero(), BabyBear::one()) ==
          BabyBear::one());
  const std::array invalid_bits{BabyBear::from_u32(2)};
  REQUIRE_THROWS_AS(p3_air::checked_xor<BabyBear>(invalid_bits),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(
      p3_air::checked_andn(BabyBear::from_u32(2), BabyBear::one()),
      std::invalid_argument);
}

TEST_CASE("symbolic expressions fold constants and track AIR degrees") {
  using Expr = SymbolicExpression<BabyBear>;
  const SymbolicVariable<BabyBear> main{VariableKind::Main, 0, 0};
  const SymbolicVariable<BabyBear> public_value{VariableKind::Public, 0, 0};
  const Expr x(main);
  const Expr p(public_value);

  REQUIRE(Expr(BabyBear::from_u32(2)).square().constant() ==
          BabyBear::from_u32(4));
  REQUIRE(x.degree_multiple() == 1);
  REQUIRE(p.degree_multiple() == 0);
  REQUIRE((x * x + p).degree_multiple() == 2);
  REQUIRE((x * Expr::zero()).degree_multiple() == 0);
  REQUIRE(Expr::selector(SelectorKind::FirstRow).poly_degree(16) == 15);
  REQUIRE(Expr::selector(SelectorKind::Transition).poly_degree(16) == 1);

  const SymbolicVariable<BabyBear> periodic{VariableKind::Periodic, 0, 0};
  const std::array<std::size_t, 1> periods{4};
  REQUIRE(Expr(periodic).poly_degree(16, periods) == 12);
  REQUIRE((x.xor_(p)).degree_multiple() == 1);
  REQUIRE((x.andn(p)).degree_multiple() == 1);
  const auto evaluated = (x.square() + p).evaluate(
      [](SymbolicVariable<BabyBear> variable) {
        return variable.kind == VariableKind::Main ? BabyBear::from_u32(3)
                                                   : BabyBear::from_u32(5);
      },
      [](SelectorKind) { return BabyBear::zero(); });
  REQUIRE(evaluated == BabyBear::from_u32(14));

  Expr dag = x;
  for (std::size_t i = 0; i < 24; ++i) dag *= dag;
  REQUIRE(dag.poly_degree(16) == (std::size_t{15} << 24));
}

TEST_CASE("symbolic builder records filtered AIR constraints and metadata") {
  const SmallAir air;
  const AirLayout layout = p3_air::layout_from_air(air);
  REQUIRE(layout.main_width == 2);
  REQUIRE(layout.num_public_values == 1);
  const auto constraints =
      p3_air::get_symbolic_constraints<BabyBear>(air, layout);
  REQUIRE(constraints.size() == 4);
  REQUIRE(p3_air::get_max_constraint_degree<BabyBear>(air, layout, 16) == 2);
  REQUIRE_THROWS_AS(
      p3_air::get_symbolic_constraints<BabyBear>(
          air, AirLayout{.main_width = 3, .num_public_values = 1}),
      std::invalid_argument);
}

TEST_CASE("symbolic builder keeps base and extension constraints separate") {
  SymbolicAirBuilder<BabyBear, Challenge> builder(
      AirLayout{.main_width = 1});
  const auto main = builder.main();
  builder.assert_zero(SymbolicExpression<BabyBear>(main.current_slice()[0]));
  builder.assert_zero_ext(SymbolicExpression<Challenge>(Challenge::basis(1)));
  builder.when_first_row().assert_zero_ext(
      SymbolicExpression<Challenge>(Challenge::basis(2)));
  REQUIRE(builder.base_constraints().size() == 1);
  REQUIRE(builder.extension_constraints().size() == 2);
  REQUIRE(builder.constraint_emission_order() ==
          std::vector<bool>{false, true, true});
  const auto layout = builder.constraint_layout();
  REQUIRE(layout.base_indices == std::vector<std::size_t>{0});
  REQUIRE(layout.extension_indices == std::vector<std::size_t>{1, 2});
  REQUIRE(layout.total_constraints() == 3);
  const auto [base_powers, extension_powers] =
      layout.decompose_alpha<BabyBear, 4>(Challenge::generator());
  REQUIRE(base_powers.size() == 4);
  REQUIRE(base_powers[0].size() == 1);
  REQUIRE(extension_powers.size() == 2);

  REQUIRE(p3_air::get_max_constraint_degree_extension<BabyBear, Challenge>(
              ExtensionDegreeAir{},
              AirLayout{.main_width = 1, .permutation_width = 1}, 16) == 3);
  REQUIRE_THROWS_AS(builder.is_transition_window(3), std::invalid_argument);
}

TEST_CASE("prover constraint folding preserves mixed emission order") {
  p3_air::ConstraintLayout layout{
      .base_indices = {0, 2}, .extension_indices = {1}};
  const Challenge alpha = Challenge::generator();
  const auto [base_powers, extension_powers] =
      layout.decompose_alpha<BabyBear, 4>(alpha);

  const std::array current{BabyBear::zero()};
  std::vector<BabyBear> base_constraints;
  std::vector<Challenge> extension_constraints;
  p3_uni_stark::ProverConstraintFolder<BabyBear, Challenge> folder(
      current, current, {}, {}, BabyBear::zero(), BabyBear::zero(),
      BabyBear::one(), base_constraints, extension_constraints);

  const BabyBear first = BabyBear::from_u32(3);
  const Challenge second = Challenge::basis(1) + BabyBear::from_u32(5);
  const BabyBear third = BabyBear::from_u32(7);
  folder.assert_zero(first);
  folder.assert_zero_ext(second);
  folder.assert_zero(third);

  const Challenge expected =
      Challenge(first) * alpha * alpha + second * alpha + Challenge(third);
  REQUIRE(folder.finalize(base_powers, extension_powers) == expected);
}

TEST_CASE("symbolic expressions resolve through checked builder access") {
  const std::array<BabyBear, 2> current{BabyBear::from_u32(3), BabyBear::from_u32(4)};
  const std::array<BabyBear, 2> next{BabyBear::from_u32(5), BabyBear::from_u32(6)};
  EvalBuilder builder(current, next);
  builder.first_ = BabyBear::one();
  builder.public_ = {BabyBear::from_u32(7)};
  using Expr = SymbolicExpression<BabyBear>;
  const Expr expression = Expr(SymbolicVariable<BabyBear>{VariableKind::Main, 0, 1}) +
      Expr(SymbolicVariable<BabyBear>{VariableKind::Public, 0, 0}) *
          Expr::selector(SelectorKind::FirstRow);
  REQUIRE(expression.resolve(builder) == BabyBear::from_u32(12));
  REQUIRE_THROWS_AS(
      Expr(SymbolicVariable<BabyBear>{VariableKind::Main, 0, 2}).resolve(builder),
      std::out_of_range);
  REQUIRE_THROWS_AS(
      Expr(SymbolicVariable<BabyBear>{VariableKind::Public, 1, 0}).resolve(builder),
      std::out_of_range);
}

TEST_CASE("AIR periodic metadata defaults and reduced degrees match Rust") {
  const PeriodicProductAir air;
  const auto values = p3_air::periodic_values<BabyBear>(air, 3);
  REQUIRE(values == std::vector<BabyBear>{BabyBear::zero(), BabyBear::one()});
  const auto matrix = p3_air::periodic_columns_matrix<BabyBear>(air);
  REQUIRE(matrix);
  REQUIRE(matrix->dimensions() == p3_matrix::Dimensions{2, 2});
  REQUIRE(p3_air::get_max_constraint_degree<BabyBear>(
              air, AirLayout{.main_width = 1, .num_periodic_columns = 2}, 8) == 1);
  REQUIRE_FALSE(p3_air::preprocessed_trace<BabyBear>(air));
  REQUIRE_FALSE(p3_air::num_constraints(air));
  REQUIRE_FALSE(p3_air::max_constraint_degree_hint(air));
}

TEST_CASE("AIR arithmetic helpers accept valid 32-bit limb relations") {
  const std::array<BabyBear, 2> rows{BabyBear::zero(), BabyBear::zero()};
  EvalBuilder builder(rows, rows);
  const std::array<BabyBear, 2> a{BabyBear::from_u32(16), BabyBear::zero()};
  const std::array<BabyBear, 2> b{BabyBear::from_u32(7), BabyBear::zero()};
  const std::array<BabyBear, 2> c{BabyBear::from_u32(9), BabyBear::zero()};
  p3_air::add2(builder, a, b, c);
  REQUIRE(builder.constraints.size() == 2);
  REQUIRE(std::ranges::all_of(builder.constraints,
                              [](BabyBear x) { return x == BabyBear::zero(); }));

  builder.constraints.clear();
  const std::array<BabyBear, 2> d{BabyBear::from_u32(3), BabyBear::zero()};
  const std::array<BabyBear, 2> a3{BabyBear::from_u32(19), BabyBear::zero()};
  p3_air::add3(builder, a3, b, c, d);
  REQUIRE(builder.constraints.size() == 2);
  REQUIRE(std::ranges::all_of(builder.constraints,
                              [](BabyBear x) { return x == BabyBear::zero(); }));
}
