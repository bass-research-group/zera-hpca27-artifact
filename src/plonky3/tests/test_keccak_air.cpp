#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_keccak_air.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

using p3_baby_bear::BabyBear;
using p3_keccak_air::KeccakAir;
using p3_keccak_air::KeccakColsView;
using p3_keccak_air::KeccakState;

namespace {

class KeccakEvalBuilder
    : public p3_air::AirBuilderMixin<KeccakEvalBuilder> {
 public:
  using F = BabyBear;
  using Expr = BabyBear;
  using Var = BabyBear;
  using EF = BabyBear;
  using ExprEF = BabyBear;
  using VarEF = BabyBear;

  KeccakEvalBuilder(std::span<const BabyBear> current,
                    std::span<const BabyBear> next)
      : main_(current, next), empty_({}, {}) {}

  p3_air::RowWindow<BabyBear> main() const { return main_; }
  p3_air::RowWindow<BabyBear> preprocessed() const { return empty_; }
  BabyBear is_first_row() const { return first; }
  BabyBear is_last_row() const { return last; }
  BabyBear is_transition() const { return transition; }
  void assert_zero(BabyBear value) { constraints.push_back(value); }
  void assert_zero_ext(BabyBear value) { constraints.push_back(value); }
  std::span<const BabyBear> public_values() const { return {}; }
  std::span<const BabyBear> periodic_values() const { return {}; }

  BabyBear first = BabyBear::zero();
  BabyBear last = BabyBear::zero();
  BabyBear transition = BabyBear::one();
  std::vector<BabyBear> constraints;

 private:
  p3_air::RowWindow<BabyBear> main_;
  p3_air::RowWindow<BabyBear> empty_;
};

std::uint64_t limbs_to_u64(const KeccakColsView<const BabyBear> &row,
                           std::size_t y, std::size_t x,
                           bool output) {
  std::uint64_t value = 0;
  for (std::size_t limb = 0; limb < p3_keccak_air::U64_LIMBS; ++limb) {
    const BabyBear field_value =
        output ? row.a_prime_prime_prime(y, x, limb)
               : row.preimage(y, x, limb);
    value |= static_cast<std::uint64_t>(field_value.as_canonical_u32())
             << (limb * p3_keccak_air::BITS_PER_LIMB);
  }
  return value;
}

std::size_t nonzero_constraints(
    const p3_matrix::RowMajorMatrix<BabyBear> &trace) {
  std::size_t nonzero = 0;
  const KeccakAir air;
  for (std::size_t row = 0; row < trace.height(); ++row) {
    const std::size_t next_row = (row + 1) % trace.height();
    KeccakEvalBuilder builder(trace.row_slice(row),
                              trace.row_slice(next_row));
    builder.first = row == 0 ? BabyBear::one() : BabyBear::zero();
    builder.last = row + 1 == trace.height() ? BabyBear::one()
                                             : BabyBear::zero();
    builder.transition = row + 1 < trace.height() ? BabyBear::one()
                                                   : BabyBear::zero();
    air.eval(builder);
    for (const BabyBear value : builder.constraints)
      nonzero += value != BabyBear::zero();
  }
  return nonzero;
}

} // namespace

static_assert(p3_air::BaseAir<KeccakAir>);
static_assert(p3_air::Air<KeccakAir,
                          p3_air::SymbolicAirBuilder<BabyBear>>);
static_assert(p3_air::AirBuilder<KeccakEvalBuilder>);

TEST_CASE("Keccak-f matches the standard zero-state permutation vector") {
  KeccakState state{};
  p3_keccak_air::keccak_f(state);
  constexpr KeccakState expected{
      0xf1258f7940e1dde7ULL, 0x84d5ccf933c0478aULL,
      0xd598261ea65aa9eeULL, 0xbd1547306f80494dULL,
      0x8b284e056253d057ULL, 0xff97a42d7f8e6fd4ULL,
      0x90fee5a0a44647c4ULL, 0x8c5bda0cd6192e76ULL,
      0xad30a6f71b19059cULL, 0x30935ab7d08ffc64ULL,
      0xeb5aa93f2317d635ULL, 0xa9a6e6260d712103ULL,
      0x81a57c16dbcf555fULL, 0x43b831cd0347c826ULL,
      0x01f22f1a11a5569fULL, 0x05e5635a21d9ae61ULL,
      0x64befef28cc970f2ULL, 0x613670957bc46611ULL,
      0xb87c5a554fd00ecbULL, 0x8c3ee88a1ccf32c8ULL,
      0x940c7922ae3a2614ULL, 0x1841f924a2c509e4ULL,
      0x16f53526e70465c2ULL, 0x75f644e97f30a13bULL,
      0xeaf1ff7b5ceca249ULL};
  REQUIRE(state == expected);
  REQUIRE_THROWS_AS(p3_keccak_air::keccak_f_round(state, 24),
                    std::out_of_range);
}

TEST_CASE("Keccak trace records rounds inputs outputs and padding") {
  KeccakState input{};
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = 0x0102030405060708ULL * (i + 1);
  KeccakState output = input;
  p3_keccak_air::keccak_f(output);

  const auto trace =
      p3_keccak_air::generate_trace_rows<BabyBear>({input}, 3);
  REQUIRE(trace.width() == p3_keccak_air::NUM_KECCAK_COLS);
  REQUIRE(trace.height() == 32);
  for (std::size_t round = 0; round < p3_keccak_air::NUM_ROUNDS;
       ++round) {
    const KeccakColsView<const BabyBear> row(trace.row_slice(round));
    for (std::size_t flag = 0; flag < p3_keccak_air::NUM_ROUNDS;
         ++flag)
      REQUIRE(row.step_flags()[flag] ==
              (flag == round ? BabyBear::one() : BabyBear::zero()));
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x)
        REQUIRE(limbs_to_u64(row, y, x, false) == input[x + 5 * y]);
  }
  const KeccakColsView<const BabyBear> final_row(trace.row_slice(23));
  for (std::size_t y = 0; y < 5; ++y)
    for (std::size_t x = 0; x < 5; ++x)
      REQUIRE(limbs_to_u64(final_row, y, x, true) == output[x + 5 * y]);

  const auto zero_trace =
      p3_keccak_air::generate_trace_rows<BabyBear>({KeccakState{}}, 0);
  for (std::size_t row = 24; row < trace.height(); ++row)
    REQUIRE(std::ranges::equal(trace.row_slice(row),
                               zero_trace.row_slice(row - 24)));
}

TEST_CASE("Keccak traces preserve independent permutation boundaries") {
  KeccakState first{};
  KeccakState second{};
  first[0] = 7;
  second[0] = 11;
  second[24] = 0xfeedfacecafebeefULL;
  const auto trace = p3_keccak_air::generate_trace_rows<BabyBear>(
      {first, second}, 0);
  REQUIRE(trace.height() == 64);
  REQUIRE(limbs_to_u64(KeccakColsView<const BabyBear>(trace.row_slice(0)),
                       0, 0, false) == 7);
  REQUIRE(limbs_to_u64(KeccakColsView<const BabyBear>(trace.row_slice(24)),
                       0, 0, false) == 11);
  REQUIRE(limbs_to_u64(KeccakColsView<const BabyBear>(trace.row_slice(24)),
                       4, 4, false) == second[24]);
}

TEST_CASE("Keccak rate mappings and views use the Rust column layout") {
  REQUIRE(p3_keccak_air::NUM_KECCAK_COLS == 2633);
  REQUIRE(p3_keccak_air::input_limb(0) ==
          p3_keccak_air::PREIMAGE_OFFSET);
  REQUIRE(p3_keccak_air::output_limb(0) ==
          p3_keccak_air::A_PRIME_PRIME_PRIME_0_0_LIMBS_OFFSET);
  REQUIRE(p3_keccak_air::input_limb(67) ==
          p3_keccak_air::PREIMAGE_OFFSET + 67);
  REQUIRE(p3_keccak_air::output_limb(67) ==
          p3_keccak_air::A_PRIME_PRIME_OFFSET + 67);
  REQUIRE_THROWS_AS(p3_keccak_air::input_limb(68), std::out_of_range);
  REQUIRE_THROWS_AS(p3_keccak_air::output_limb(68), std::out_of_range);
  std::array<BabyBear, 1> short_row{};
  REQUIRE_THROWS_AS(KeccakColsView<BabyBear>(short_row),
                    std::invalid_argument);
}

TEST_CASE("Keccak AIR accepts generated traces and rejects corruption") {
  KeccakState input{};
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = 0x9e3779b97f4a7c15ULL * (i + 3);
  auto trace = p3_keccak_air::generate_trace_rows<BabyBear>({input}, 0);
  REQUIRE(nonzero_constraints(trace) == 0);

  trace.at(4, p3_keccak_air::C_OFFSET + 9) += BabyBear::one();
  REQUIRE(nonzero_constraints(trace) > 0);

  auto boundary_trace = p3_keccak_air::generate_trace_rows<BabyBear>(
      {input, KeccakState{}}, 0);
  boundary_trace.at(24, p3_keccak_air::A_OFFSET) += BabyBear::one();
  REQUIRE(nonzero_constraints(boundary_trace) > 0);
}

TEST_CASE("Keccak AIR symbolic metadata has the expected cubic degree") {
  const KeccakAir air;
  const auto layout = p3_air::layout_from_air(air);
  const auto constraints =
      p3_air::get_symbolic_constraints<BabyBear>(air, layout);
  REQUIRE(constraints.size() == 3182);
  REQUIRE(p3_air::get_max_constraint_degree<BabyBear>(air, layout, 32) == 3);
}

TEST_CASE("Keccak trace generation validates degenerate inputs") {
  const auto empty =
      p3_keccak_air::generate_trace_rows<BabyBear>({}, 0);
  REQUIRE(empty.height() == 1);
  REQUIRE(empty.width() == p3_keccak_air::NUM_KECCAK_COLS);
  std::vector<BabyBear> misaligned(3);
  REQUIRE_THROWS_AS(
      p3_keccak_air::generate_trace_rows_for_perm<BabyBear>(misaligned,
                                                            KeccakState{}),
      std::invalid_argument);
}
