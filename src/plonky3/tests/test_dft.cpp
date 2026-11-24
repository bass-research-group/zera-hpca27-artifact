#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_dft.hpp"

#include <array>
#include <cstddef>
#include <ranges>
#include <span>
#include <vector>

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using p3_dft::DifButterfly;
using p3_dft::DitButterfly;
using p3_dft::Layout;
using p3_dft::Radix2Bowers;
using p3_dft::TwiddleFreeButterfly;
using p3_matrix::RowMajorMatrix;

static_assert(p3_dft::TwoAdicSubgroupDft<Radix2Bowers, BabyBear>);

namespace {

BabyBear evaluate(std::span<const BabyBear> coefficients, BabyBear point) {
  BabyBear result = BabyBear::zero();
  for (auto it = coefficients.rbegin(); it != coefficients.rend(); ++it)
    result = result * point + *it;
  return result;
}

std::vector<BabyBear> subgroup_evaluations(
    std::span<const BabyBear> coefficients, std::size_t log_height,
    BabyBear shift = BabyBear::one()) {
  const std::size_t height = std::size_t{1} << log_height;
  const BabyBear generator = BabyBear::two_adic_generator(log_height);
  std::vector<BabyBear> result;
  result.reserve(height);
  BabyBear point = shift;
  for (std::size_t i = 0; i < height; ++i) {
    result.push_back(evaluate(coefficients, point));
    point *= generator;
  }
  return result;
}

} // namespace

TEST_CASE("DFT butterflies match their defining formulas") {
  const BabyBear x1 = BabyBear::from_u32(9);
  const BabyBear x2 = BabyBear::from_u32(4);
  const BabyBear twiddle = BabyBear::from_u32(7);

  const auto [dif1, dif2] = DifButterfly(twiddle).apply(x1, x2);
  REQUIRE(dif1 == x1 + x2);
  REQUIRE(dif2 == (x1 - x2) * twiddle);

  const auto [dit1, dit2] = DitButterfly(twiddle).apply(x1, x2);
  REQUIRE(dit1 == x1 + x2 * twiddle);
  REQUIRE(dit2 == x1 - x2 * twiddle);

  const auto [plain1, plain2] =
      TwiddleFreeButterfly{}.apply<BabyBear>(x1, x2);
  REQUIRE(plain1 == x1 + x2);
  REQUIRE(plain2 == x1 - x2);

  std::array<BabyBear, 2> row1{x1, x2};
  std::array<BabyBear, 2> row2{x2, x1};
  DifButterfly(twiddle).apply_to_rows(row1, row2);
  REQUIRE(row1[0] == x1 + x2);
  REQUIRE(row2[0] == (x1 - x2) * twiddle);

  std::array<BabyBear, 1> short_row{x1};
  REQUIRE_THROWS_AS(
      DifButterfly(twiddle).apply_to_rows(row1, short_row),
      std::invalid_argument);
}

TEST_CASE("Radix2Bowers agrees with direct BabyBear polynomial evaluation") {
  const std::vector<BabyBear> coefficients{
      BabyBear::from_u32(3), BabyBear::from_u32(1),
      BabyBear::from_u32(4), BabyBear::from_u32(1),
      BabyBear::from_u32(5), BabyBear::from_u32(9),
      BabyBear::from_u32(2), BabyBear::from_u32(6)};
  const auto expected = subgroup_evaluations(coefficients, 3);
  const auto actual = Radix2Bowers{}.dft(coefficients);
  REQUIRE(actual == expected);
  const std::array<std::uint32_t, 8> rust_golden{
      31, 1738858868, 1158681699, 980435797,
      2013265918, 1148227338, 854584226, 159009831};
  for (std::size_t i = 0; i < actual.size(); ++i)
    REQUIRE(actual[i].as_canonical_u32() == rust_golden[i]);
  REQUIRE(Radix2Bowers{}.idft(actual) == coefficients);
}

TEST_CASE("Radix2Bowers transforms every matrix column independently") {
  const std::vector<BabyBear> first{
      BabyBear::from_u32(1), BabyBear::from_u32(2),
      BabyBear::from_u32(3), BabyBear::from_u32(4)};
  const std::vector<BabyBear> second{
      BabyBear::from_u32(8), BabyBear::from_u32(6),
      BabyBear::from_u32(7), BabyBear::from_u32(5)};
  std::vector<BabyBear> values;
  for (std::size_t row = 0; row < first.size(); ++row) {
    values.push_back(first[row]);
    values.push_back(second[row]);
  }

  const auto transformed =
      Radix2Bowers{}.dft_batch(RowMajorMatrix<BabyBear>(values, 2));
  const auto expected_first = subgroup_evaluations(first, 2);
  const auto expected_second = subgroup_evaluations(second, 2);
  for (std::size_t row = 0; row < first.size(); ++row) {
    REQUIRE(transformed.at(row, 0) == expected_first[row]);
    REQUIRE(transformed.at(row, 1) == expected_second[row]);
  }
  const auto restored = Radix2Bowers{}.idft_batch(transformed.to_owned());
  REQUIRE(std::ranges::equal(restored.values(), values));
}

TEST_CASE("coset transforms and low degree extensions match direct evaluation") {
  const std::vector<BabyBear> coefficients{
      BabyBear::from_u32(2), BabyBear::from_u32(7),
      BabyBear::from_u32(1), BabyBear::from_u32(8)};
  const BabyBear shift = BabyBear::generator();
  const auto subgroup_values = subgroup_evaluations(coefficients, 2);
  const auto coset_values = Radix2Bowers{}.coset_dft(coefficients, shift);
  REQUIRE(coset_values == subgroup_evaluations(coefficients, 2, shift));
  REQUIRE(Radix2Bowers{}.coset_idft(coset_values, shift) == coefficients);

  const auto lde = Radix2Bowers{}.lde(subgroup_values, 2);
  REQUIRE(lde == subgroup_evaluations(coefficients, 4));

  const auto coset_lde =
      Radix2Bowers{}.coset_lde(subgroup_values, 2, shift);
  REQUIRE(coset_lde == subgroup_evaluations(coefficients, 4, shift));
}

TEST_CASE("coset LDE transform callback sees bit-reversed coefficients") {
  const std::vector<BabyBear> coefficients{
      BabyBear::from_u32(4), BabyBear::from_u32(3),
      BabyBear::from_u32(2), BabyBear::from_u32(1)};
  auto evaluations = subgroup_evaluations(coefficients, 2);
  bool called = false;
  Layout observed = Layout::Natural;
  auto result = Radix2Bowers{}.coset_lde_batch_with_transform(
      RowMajorMatrix<BabyBear>::column(std::move(evaluations)), 1,
      BabyBear::generator(),
      [&](p3_matrix::RowMajorMatrixViewMut<BabyBear> matrix, Layout layout) {
        called = true;
        observed = layout;
        REQUIRE(matrix.height() == 4);
        REQUIRE(matrix.width() == 1);
      });
  REQUIRE(called);
  REQUIRE(observed == Layout::BitReversed);
  REQUIRE(result.height() == 8);
}

TEST_CASE("Radix2Bowers validates transform domains and coset shifts") {
  Radix2Bowers dft;
  REQUIRE_THROWS_AS(
      dft.dft_batch(RowMajorMatrix<BabyBear>({}, 0)),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      dft.dft_batch(RowMajorMatrix<BabyBear>(
          {BabyBear::one(), BabyBear::two(), BabyBear::from_u32(3)}, 1)),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      dft.coset_dft(std::vector{BabyBear::one(), BabyBear::two()},
                    BabyBear::zero()),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      dft.lde(std::vector{BabyBear::one(), BabyBear::two()}, 27),
      std::invalid_argument);

  const std::vector<BabyBear> singleton{BabyBear::from_u32(42)};
  REQUIRE(dft.dft(singleton) == singleton);
  REQUIRE(dft.idft(singleton) == singleton);
}

TEST_CASE("algebra-valued transforms act coefficientwise over the base field") {
  const std::vector<Challenge> coefficients{
      Challenge(std::array<BabyBear, 4>{BabyBear::from_u32(1), BabyBear::from_u32(2),
          BabyBear::from_u32(3), BabyBear::from_u32(4)}),
      Challenge(std::array<BabyBear, 4>{BabyBear::from_u32(5), BabyBear::from_u32(6),
          BabyBear::from_u32(7), BabyBear::from_u32(8)}),
      Challenge::basis(1), Challenge::from_base(BabyBear::from_u32(9))};
  auto evaluate_extension = [&](BabyBear point) {
    Challenge result = Challenge::zero();
    for (auto it = coefficients.rbegin(); it != coefficients.rend(); ++it)
      result = result * point + *it;
    return result;
  };
  const BabyBear root = BabyBear::two_adic_generator(2);
  std::vector<Challenge> expected;
  BabyBear point = BabyBear::one();
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    expected.push_back(evaluate_extension(point));
    point *= root;
  }

  Radix2Bowers dft;
  const auto transformed = dft.dft_algebra<BabyBear, 4>(coefficients);
  REQUIRE(transformed == expected);
  REQUIRE(dft.idft_algebra<BabyBear, 4>(transformed) == coefficients);

  const BabyBear shift = BabyBear::generator();
  const auto coset = dft.coset_dft_algebra<BabyBear, 4>(coefficients, shift);
  REQUIRE(dft.coset_idft_algebra<BabyBear, 4>(coset, shift) == coefficients);
  const auto subgroup_values = transformed;
  REQUIRE(dft.lde_algebra<BabyBear, 4>(subgroup_values, 1).size() == 8);
  REQUIRE(dft.coset_lde_algebra<BabyBear, 4>(subgroup_values, 1, shift).size() == 8);
}
