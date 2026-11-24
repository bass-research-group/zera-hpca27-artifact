#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_matrix.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using namespace p3_field;
using namespace p3_matrix;

static_assert(Matrix<RowMajorMatrix<int>>);
static_assert(Matrix<RowMajorMatrixView<int>>);
static_assert(Matrix<RowMajorMatrixViewMut<int>>);

TEST_CASE("dense matrices validate dimensions and provide checked access") {
  RowMajorMatrix<int> matrix({1, 2, 3, 4, 5, 6}, 3);
  REQUIRE(matrix.dimensions() == Dimensions{3, 2});
  REQUIRE(dimensions(matrix) == Dimensions{3, 2});
  REQUIRE(matrix.at(1, 2) == 6);
  REQUIRE(get(matrix, 0, 1) == 2);
  REQUIRE_FALSE(get(matrix, 2, 0));
  REQUIRE(row(matrix, 1) == std::vector{4, 5, 6});
  REQUIRE_THROWS_AS(matrix.at(2, 0), std::out_of_range);
  REQUIRE_THROWS_AS(row(matrix, 2), std::out_of_range);

  RowMajorMatrix<int> empty({}, 0);
  REQUIRE(empty.dimensions() == Dimensions{0, 0});
  RowMajorMatrix<int> empty_with_width({}, 3);
  REQUIRE(empty_with_width.dimensions() == Dimensions{3, 0});
  REQUIRE_THROWS_AS((RowMajorMatrix<int>({1}, 0)), std::invalid_argument);
  REQUIRE_THROWS_AS((RowMajorMatrix<int>({1, 2, 3}, 2)), std::invalid_argument);
}

TEST_CASE("dense views splitting scaling chunks and materialization preserve "
          "row major layout") {
  RowMajorMatrix<BabyBear> matrix(
      {BabyBear::from_u32(1), BabyBear::from_u32(2), BabyBear::from_u32(3),
       BabyBear::from_u32(4), BabyBear::from_u32(5), BabyBear::from_u32(6)},
      2);
  auto view = matrix.as_view();
  REQUIRE(std::ranges::equal(
      view.row_slice(1),
      std::span<const BabyBear>(matrix.values()).subspan(2, 2)));

  auto mutable_view = matrix.as_view_mut();
  mutable_view.at(0, 1) = BabyBear::from_u32(20);
  mutable_view.scale_row(1, BabyBear::from_u32(2));
  REQUIRE(matrix.at(0, 1) == BabyBear::from_u32(20));
  REQUIRE(row(matrix, 1) ==
          std::vector{BabyBear::from_u32(6), BabyBear::from_u32(8)});

  auto [top, bottom] = matrix.split_rows(1);
  REQUIRE(row(top, 0) ==
          std::vector{BabyBear::from_u32(1), BabyBear::from_u32(20)});
  REQUIRE(bottom.height() == 2);
  REQUIRE_THROWS_AS(matrix.split_rows(4), std::out_of_range);

  auto chunks = matrix.row_chunks(2);
  REQUIRE(chunks.size() == 2);
  REQUIRE(chunks[0].height() == 2);
  REQUIRE(chunks[1].height() == 1);
  REQUIRE_THROWS_AS(matrix.row_chunks(0), std::invalid_argument);

  auto copy = materialize(view);
  REQUIRE(std::ranges::equal(copy.values(), matrix.values()));

  std::vector<int> borrowed_values{1, 2, 3, 4};
  RowMajorMatrixCow<int> borrowed(
      CowStorage<int>(std::span<const int>(borrowed_values)), 2);
  RowMajorMatrixCow<int> owned(CowStorage<int>(std::vector{5, 6, 7, 8}), 2);
  REQUIRE(borrowed.at(1, 0) == 3);
  REQUIRE(owned.at(0, 1) == 6);
}

TEST_CASE(
    "extension flattening uses coefficient-major order within each element") {
  const Challenge a(std::array{BabyBear::from_u32(1), BabyBear::from_u32(2),
                               BabyBear::from_u32(3), BabyBear::from_u32(4)});
  const Challenge b(std::array{BabyBear::from_u32(5), BabyBear::from_u32(6),
                               BabyBear::from_u32(7), BabyBear::from_u32(8)});
  RowMajorMatrix<Challenge> extensions({a, b}, 2);

  auto dense_flat = extensions.flatten_to_base<BabyBear, 4>();
  REQUIRE(dense_flat.dimensions() == Dimensions{8, 1});
  for (std::size_t i = 0; i < 8; ++i)
    REQUIRE(dense_flat.at(0, i) ==
            BabyBear::from_u32(static_cast<std::uint32_t>(i + 1)));

  FlatMatrixView<BabyBear, Challenge, decltype(extensions.as_view())> flat(
      extensions.as_view());
  REQUIRE(flat.dimensions() == Dimensions{8, 1});
  REQUIRE(flat.at(0, 0) == BabyBear::from_u32(1));
  REQUIRE(flat.at(0, 4) == BabyBear::from_u32(5));
  REQUIRE(std::ranges::equal(materialize(flat).values(), dense_flat.values()));
  REQUIRE_THROWS_AS(flat.at(0, 8), std::out_of_range);
}

TEST_CASE(
    "row mapping vertical pairs and borrowing views validate their shapes") {
  struct ReverseMap {
    std::size_t count;
    std::size_t height() const { return count; }
    std::size_t map_row_index(std::size_t r) const { return count - 1 - r; }
  };

  RowMajorMatrix<int> matrix({1, 2, 3, 4, 5, 6}, 2);
  RowIndexMappedView mapped(ReverseMap{3}, matrix.as_view());
  REQUIRE(row(mapped, 0) == std::vector{5, 6});
  REQUIRE(row(mapped, 2) == std::vector{1, 2});

  auto [top, bottom] = matrix.split_rows(1);
  ViewPair<int> pair(top, bottom);
  REQUIRE(pair.dimensions() == Dimensions{2, 3});
  REQUIRE(row(pair, 0) == std::vector{1, 2});
  REQUIRE(row(pair, 2) == std::vector{5, 6});
  REQUIRE_THROWS_AS(
      (VerticalPair(top, RowMajorMatrix<int>({1, 2, 3}, 3).as_view())),
      std::invalid_argument);
}

TEST_CASE(
    "bit reversal helpers views and in-place permutation are involutions") {
  REQUIRE(p3_util::reverse_bits_len(0b01011, 5) == 0b11010);
  REQUIRE_THROWS_AS(p3_util::reverse_bits_len(
                        0, std::numeric_limits<std::size_t>::digits + 1),
                    std::invalid_argument);

  std::vector<int> values{0, 1, 2, 3, 4, 5, 6, 7};
  p3_util::reverse_slice_index_bits<int>(values);
  REQUIRE(values == std::vector{0, 4, 2, 6, 1, 5, 3, 7});
  p3_util::reverse_slice_index_bits<int>(values);
  REQUIRE(values == std::vector{0, 1, 2, 3, 4, 5, 6, 7});
  std::vector<int> empty;
  p3_util::reverse_slice_index_bits<int>(empty);

  RowMajorMatrix<int> matrix({0, 1, 2, 3, 4, 5, 6, 7}, 1);
  auto reversed = bit_reverse_rows(matrix);
  REQUIRE(std::ranges::equal(materialize(reversed).values(),
                             std::vector{0, 4, 2, 6, 1, 5, 3, 7}));
  auto restored = bit_reverse_rows(std::move(reversed));
  REQUIRE(std::ranges::equal(restored.values(), matrix.values()));

  reverse_matrix_index_bits(matrix);
  REQUIRE(
      std::ranges::equal(matrix.values(), std::vector{0, 4, 2, 6, 1, 5, 3, 7}));
  reverse_matrix_index_bits(matrix);
  REQUIRE(
      std::ranges::equal(matrix.values(), std::vector{0, 1, 2, 3, 4, 5, 6, 7}));
  swap_rows(matrix, 1, 6);
  REQUIRE(matrix.at(1, 0) == 6);
  REQUIRE(matrix.at(6, 0) == 1);
  REQUIRE_THROWS_AS(swap_rows(matrix, 0, 8), std::out_of_range);
  REQUIRE_THROWS_AS((BitReversalPerm(3)), std::invalid_argument);
}

TEST_CASE("bit-reversed zero padding interleaves zero rows") {
  RowMajorMatrix<BabyBear> matrix({BabyBear::from_u32(1), BabyBear::from_u32(2),
                                   BabyBear::from_u32(3),
                                   BabyBear::from_u32(4)},
                                  2);
  auto padded = matrix.bit_reversed_zero_pad(2);
  REQUIRE(padded.dimensions() == Dimensions{2, 8});
  for (std::size_t r = 0; r < padded.height(); ++r) {
    const bool populated = r == 0 || r == 4;
    for (std::size_t c = 0; c < padded.width(); ++c) {
      if (populated)
        REQUIRE(padded.at(r, c) == matrix.at(r / 4, c));
      else
        REQUIRE(padded.at(r, c) == BabyBear::zero());
    }
  }
  REQUIRE(std::ranges::equal(matrix.bit_reversed_zero_pad(0).values(),
                             matrix.values()));
}

TEST_CASE("scalar packing and matrix dot products match direct loops") {
  RowMajorMatrix<BabyBear> matrix(
      {BabyBear::from_u32(1), BabyBear::from_u32(2), BabyBear::from_u32(3),
       BabyBear::from_u32(4), BabyBear::from_u32(5), BabyBear::from_u32(6)},
      2);

  const auto packed = vertically_packed_row<NoPacking<BabyBear>>(matrix, 2);
  REQUIRE(packed.size() == 2);
  REQUIRE(packed[0].extract(0) == BabyBear::from_u32(5));
  REQUIRE(packed[1].extract(0) == BabyBear::from_u32(6));

  const std::vector<Challenge> weights{
      Challenge(BabyBear::from_u32(2)), Challenge::basis(1),
      Challenge(std::array{BabyBear::from_u32(3), BabyBear::from_u32(4),
                           BabyBear::zero(), BabyBear::zero()})};
  const auto columns = columnwise_dot_product<BabyBear, Challenge>(
      matrix, std::span<const Challenge>(weights));
  std::vector<Challenge> expected_columns(2, Challenge::zero());
  for (std::size_t r = 0; r < matrix.height(); ++r)
    for (std::size_t c = 0; c < matrix.width(); ++c)
      expected_columns[c] += weights[r] * matrix.at(r, c);
  REQUIRE(columns == expected_columns);
  REQUIRE_THROWS_AS((columnwise_dot_product<BabyBear, Challenge>(
                        matrix, std::span<const Challenge>(weights).first(2))),
                    std::invalid_argument);

  const std::vector<NoPacking<Challenge>> vector{
      NoPacking<Challenge>(Challenge::basis(1)),
      NoPacking<Challenge>(Challenge(BabyBear::from_u32(7)))};
  const auto rows = rowwise_packed_dot_product<BabyBear, Challenge>(
      matrix, std::span<const NoPacking<Challenge>>(vector));
  for (std::size_t r = 0; r < matrix.height(); ++r)
    REQUIRE(rows[r] == vector[0].extract(0) * matrix.at(r, 0) +
                           vector[1].extract(0) * matrix.at(r, 1));
}

static BabyBear eval_base(std::span<const BabyBear> coefficients,
                          BabyBear point) {
  BabyBear result = BabyBear::zero();
  for (auto it = coefficients.rbegin(); it != coefficients.rend(); ++it)
    result = result * point + *it;
  return result;
}

static Challenge eval_extension(std::span<const BabyBear> coefficients,
                                Challenge point) {
  Challenge result = Challenge::zero();
  for (auto it = coefficients.rbegin(); it != coefficients.rend(); ++it)
    result = result * point + *it;
  return result;
}

static RowMajorMatrix<BabyBear>
polynomial_evaluations(BabyBear shift, std::span<const BabyBear> first,
                       std::span<const BabyBear> second) {
  constexpr std::size_t log_height = 3;
  const auto coset =
      *TwoAdicMultiplicativeCoset<BabyBear>::new_(shift, log_height);
  std::vector<BabyBear> values;
  for (const BabyBear point : coset.elements()) {
    values.push_back(eval_base(first, point));
    values.push_back(eval_base(second, point));
  }
  return RowMajorMatrix<BabyBear>(std::move(values), 2);
}

TEST_CASE("subgroup interpolation handles extension points on-domain points "
          "and multiple columns") {
  const std::array first{BabyBear::from_u32(3), BabyBear::from_u32(5),
                         BabyBear::from_u32(7), BabyBear::from_u32(11)};
  const std::array second{BabyBear::from_u32(2), BabyBear::from_u32(4),
                          BabyBear::from_u32(8), BabyBear::from_u32(16),
                          BabyBear::from_u32(32)};
  const auto matrix = polynomial_evaluations(BabyBear::one(), first, second);
  const Challenge point(std::array{BabyBear::from_u32(9), BabyBear::from_u32(2),
                                   BabyBear::from_u32(1), BabyBear::zero()});
  const auto result = interpolate_subgroup<BabyBear, Challenge>(matrix, point);
  REQUIRE(result == std::vector{eval_extension(first, point),
                                eval_extension(second, point)});

  const auto domain =
      TwoAdicMultiplicativeCoset<BabyBear>::new_(BabyBear::one(), 3)
          ->elements();
  const std::size_t selected = 5;
  const auto on_domain = interpolate_subgroup<BabyBear, Challenge>(
      matrix, Challenge(domain[selected]));
  REQUIRE(on_domain == std::vector{Challenge(matrix.at(selected, 0)),
                                   Challenge(matrix.at(selected, 1))});
}

TEST_CASE("shifted-coset interpolation precomputation matches direct "
          "polynomial evaluation") {
  const std::array first{BabyBear::from_u32(6), BabyBear::from_u32(1),
                         BabyBear::from_u32(9), BabyBear::from_u32(2)};
  const std::array second{BabyBear::from_u32(10), BabyBear::from_u32(3),
                          BabyBear::from_u32(5),  BabyBear::from_u32(7),
                          BabyBear::from_u32(12), BabyBear::from_u32(4)};
  const BabyBear shift = BabyBear::from_u32(7);
  const auto matrix = polynomial_evaluations(shift, first, second);
  const Challenge point(std::array{BabyBear::from_u32(13),
                                   BabyBear::from_u32(3), BabyBear::from_u32(2),
                                   BabyBear::from_u32(1)});

  const auto expected =
      std::vector{eval_extension(first, point), eval_extension(second, point)};
  REQUIRE(interpolate_coset<BabyBear, Challenge>(matrix, shift, point) ==
          expected);

  const auto domain =
      TwoAdicMultiplicativeCoset<BabyBear>::new_(shift, 3)->elements();
  std::vector<Challenge> differences;
  for (const BabyBear x : domain)
    differences.push_back(point - x);
  const auto inverses = batch_multiplicative_inverse<Challenge>(
      std::span<const Challenge>(differences));
  const auto adjusted =
      compute_adjusted_weights(point, std::span<const Challenge>(inverses));
  REQUIRE(interpolate_coset_with_precomputation<BabyBear, Challenge>(
              matrix, shift, point, std::span<const Challenge>(adjusted)) ==
          expected);
  REQUIRE_THROWS_AS(
      (interpolate_coset_with_precomputation<BabyBear, Challenge>(
          matrix, shift, point, std::span<const Challenge>(adjusted).first(7))),
      std::invalid_argument);
}
