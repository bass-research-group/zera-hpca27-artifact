#pragma once

#include "p3_field/extension.hpp"
#include "p3_field/packed.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_matrix {

struct Dimensions {
  std::size_t width{};
  std::size_t height{};
  friend constexpr bool operator==(Dimensions, Dimensions) = default;
};

template <class M>
concept Matrix =
    requires(const M &matrix, std::size_t row, std::size_t column) {
      typename M::value_type;
      { matrix.width() } -> std::same_as<std::size_t>;
      { matrix.height() } -> std::same_as<std::size_t>;
      { matrix.at(row, column) } -> std::convertible_to<typename M::value_type>;
    };

template <Matrix Left, Matrix Right>
  requires std::same_as<typename Left::value_type,
                        typename Right::value_type>
class HorizontalPair {
 public:
  using value_type = typename Left::value_type;

  HorizontalPair(Left left, Right right)
      : left_(std::move(left)), right_(std::move(right)) {
    if (left_.height() != right_.height())
      throw std::invalid_argument(
          "horizontal matrix pair heights must match");
  }

  [[nodiscard]] std::size_t width() const noexcept {
    return left_.width() + right_.width();
  }
  [[nodiscard]] std::size_t height() const noexcept {
    return left_.height();
  }
  [[nodiscard]] value_type at(std::size_t row,
                              std::size_t column) const {
    return column < left_.width()
               ? left_.at(row, column)
               : right_.at(row, column - left_.width());
  }
  [[nodiscard]] const Left &left() const noexcept { return left_; }
  [[nodiscard]] const Right &right() const noexcept { return right_; }

 private:
  Left left_;
  Right right_;
};

template <Matrix M> using matrix_value_t = typename M::value_type;

template <Matrix M> constexpr Dimensions dimensions(const M &matrix) {
  return {matrix.width(), matrix.height()};
}

template <Matrix M>
std::optional<matrix_value_t<M>> get(const M &matrix, std::size_t row,
                                     std::size_t column) {
  if (row >= matrix.height() || column >= matrix.width())
    return std::nullopt;
  return matrix.at(row, column);
}

template <Matrix M>
std::vector<matrix_value_t<M>> row(const M &matrix, std::size_t row_index) {
  if (row_index >= matrix.height())
    throw std::out_of_range("matrix row out of range");
  std::vector<matrix_value_t<M>> result;
  result.reserve(matrix.width());
  for (std::size_t column = 0; column < matrix.width(); ++column)
    result.push_back(matrix.at(row_index, column));
  return result;
}

template <p3_field::PackedValue P, Matrix M>
  requires std::same_as<typename P::Value, matrix_value_t<M>>
std::vector<P> vertically_packed_row(const M &matrix, std::size_t first_row) {
  if (matrix.height() == 0)
    throw std::invalid_argument("cannot pack an empty matrix");
  std::vector<P> result;
  result.reserve(matrix.width());
  for (std::size_t column = 0; column < matrix.width(); ++column)
    result.push_back(P::from_fn([&](std::size_t lane) {
      return matrix.at((first_row + lane) % matrix.height(), column);
    }));
  return result;
}

template <p3_field::Field F, p3_field::ExtensionFieldOrBase<F> EF, Matrix M>
  requires std::same_as<matrix_value_t<M>, F>
std::vector<EF> columnwise_dot_product(const M &matrix,
                                       std::span<const EF> weights) {
  if (weights.size() != matrix.height())
    throw std::invalid_argument("columnwise dot product height mismatch");
  if constexpr (requires(const M &m, const EF &value) {
                  m.row_slice(std::size_t{});
                  value.as_basis_coefficients();
                }) {
    constexpr auto degree = p3_field::field_traits<EF>::DIMENSION;
    using Accumulators = std::array<std::vector<F>, degree>;
    Accumulators accumulators;
    for (auto &accumulator : accumulators)
      accumulator.assign(matrix.width(), p3_field::zero<F>());

    if (matrix.height() != 0) {
      constexpr std::size_t rows_per_task = 64;
      const std::size_t task_count =
          (matrix.height() + rows_per_task - 1) / rows_per_task;
      std::vector<Accumulators> partials(task_count);
      Accumulators *const partial_data = partials.data();
      cilk_for (std::ptrdiff_t task_index = 0;
                task_index != static_cast<std::ptrdiff_t>(task_count);
                ++task_index) {
        const std::size_t task = static_cast<std::size_t>(task_index);
        auto &partial = partial_data[task];
        for (auto &accumulator : partial)
          accumulator.assign(matrix.width(), p3_field::zero<F>());
        const std::size_t begin = task * rows_per_task;
        const std::size_t end =
            std::min(begin + rows_per_task, matrix.height());
        for (std::size_t r = begin; r < end; ++r) {
          const auto row = matrix.row_slice(r);
          const auto &scale = weights[r].as_basis_coefficients();
          for (std::size_t d = 0; d < degree; ++d) {
            auto &accumulator = partial[d];
            const F coefficient = scale[d];
            for (std::size_t c = 0; c < matrix.width(); ++c)
              accumulator[c] += coefficient * row[c];
          }
        }
      }
      for (const auto &partial : partials)
        for (std::size_t d = 0; d < degree; ++d)
          for (std::size_t c = 0; c < matrix.width(); ++c)
            accumulators[d][c] += partial[d][c];
    }

    std::vector<EF> result(matrix.width());
    EF *const result_data = result.data();
    cilk_for (std::ptrdiff_t column = 0;
              column != static_cast<std::ptrdiff_t>(matrix.width());
              ++column) {
      const std::size_t c = static_cast<std::size_t>(column);
      std::array<F, degree> coefficients;
      for (std::size_t d = 0; d < degree; ++d)
        coefficients[d] = accumulators[d][c];
      result_data[c] = EF(coefficients);
    }
    return result;
  }
  std::vector<EF> result(matrix.width(), p3_field::zero<EF>());
  for (std::size_t r = 0; r < matrix.height(); ++r)
    for (std::size_t c = 0; c < matrix.width(); ++c)
      result[c] += weights[r] * matrix.at(r, c);
  return result;
}

template <p3_field::Field F, p3_field::ExtensionFieldOrBase<F> EF, Matrix M>
  requires std::same_as<matrix_value_t<M>, F>
std::vector<EF> rowwise_packed_dot_product(
    const M &matrix, std::span<const p3_field::NoPacking<EF>> packed_values) {
  if (packed_values.size() < matrix.width())
    throw std::invalid_argument("rowwise dot product vector is too short");
  std::vector<EF> result(matrix.height());
  EF *const result_data = result.data();
  cilk_for (std::ptrdiff_t row_index = 0;
            row_index != static_cast<std::ptrdiff_t>(matrix.height());
            ++row_index) {
    const std::size_t row = static_cast<std::size_t>(row_index);
    EF accumulator = p3_field::zero<EF>();
    for (std::size_t column = 0; column < matrix.width(); ++column)
      accumulator += packed_values[column].extract(0) *
                     matrix.at(row, column);
    result_data[row] = accumulator;
  }
  return result;
}

template <p3_field::Field F,
          p3_field::ExtensionFieldOrBase<F> EF, Matrix M,
          p3_field::PackedValue PackedF>
  requires std::same_as<matrix_value_t<M>, F> &&
           std::same_as<typename PackedF::Value, F>
std::vector<EF> rowwise_packed_dot_product(
    const M &matrix,
    std::span<const p3_field::BinomialExtensionField<
        PackedF, p3_field::field_traits<EF>::DIMENSION>> packed_values) {
  constexpr std::size_t degree =
      p3_field::field_traits<EF>::DIMENSION;
  const std::size_t packed_width =
      (matrix.width() + PackedF::WIDTH - 1) / PackedF::WIDTH;
  if (packed_values.size() < packed_width)
    throw std::invalid_argument("rowwise packed dot product vector is too short");

  std::vector<EF> result(matrix.height());
  EF *const result_data = result.data();
  cilk_for (std::ptrdiff_t row_index = 0;
            row_index != static_cast<std::ptrdiff_t>(matrix.height());
            ++row_index) {
    const std::size_t row = static_cast<std::size_t>(row_index);
    std::array<PackedF, degree> accumulators{};
    if constexpr (requires(const M &m) { m.row_slice(row); }) {
      const auto row_values = matrix.row_slice(row);
      for (std::size_t group = 0; group < packed_width; ++group) {
        const std::size_t first_column = group * PackedF::WIDTH;
        const PackedF packed_row =
            PackedF::from_fn([&](std::size_t lane) {
              const std::size_t column = first_column + lane;
              return column < row_values.size()
                         ? row_values[column]
                         : p3_field::zero<F>();
            });
        const auto &coefficients =
            packed_values[group].as_basis_coefficients();
        for (std::size_t basis = 0; basis < degree; ++basis)
          accumulators[basis] += coefficients[basis] * packed_row;
      }
    } else {
      for (std::size_t group = 0; group < packed_width; ++group) {
        const std::size_t first_column = group * PackedF::WIDTH;
        const PackedF packed_row =
            PackedF::from_fn([&](std::size_t lane) {
              const std::size_t column = first_column + lane;
              return column < matrix.width()
                         ? matrix.at(row, column)
                         : p3_field::zero<F>();
            });
        const auto &coefficients =
            packed_values[group].as_basis_coefficients();
        for (std::size_t basis = 0; basis < degree; ++basis)
          accumulators[basis] += coefficients[basis] * packed_row;
      }
    }
    std::array<F, degree> coefficients{};
    for (std::size_t basis = 0; basis < degree; ++basis)
      for (std::size_t lane = 0; lane < PackedF::WIDTH; ++lane)
        coefficients[basis] += accumulators[basis].extract(lane);
    result_data[row] = EF(coefficients);
  }
  return result;
}

} // namespace p3_matrix
