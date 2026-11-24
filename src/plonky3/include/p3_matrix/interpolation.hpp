#pragma once

#include "dense.hpp"
#include "p3_field/batch_inverse.hpp"
#include "p3_field/coset.hpp"
#include "p3_field/helpers.hpp"

namespace p3_matrix {

template <p3_field::Field EF>
std::vector<EF> compute_adjusted_weights(EF point,
                                         std::span<const EF> diff_inverses) {
  const EF point_inverse = point.inverse();
  std::vector<EF> result(diff_inverses.size());
  EF *const result_data = result.data();
  cilk_for (std::ptrdiff_t index = 0;
            index != static_cast<std::ptrdiff_t>(diff_inverses.size());
            ++index) {
    const std::size_t i = static_cast<std::size_t>(index);
    result_data[i] = diff_inverses[i] - point_inverse;
  }
  return result;
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF, Matrix M>
  requires std::same_as<matrix_value_t<M>, F>
std::vector<EF>
interpolate_coset_with_precomputation(const M &matrix, F shift, EF point,
                                      std::span<const EF> adjusted_weights) {
  if (adjusted_weights.size() != matrix.height())
    throw std::invalid_argument("interpolation weight height mismatch");
  const std::size_t log_height =
      p3_field::log2_strict_usize_or_throw(matrix.height());
  if (shift == p3_field::zero<F>())
    throw std::invalid_argument("coset shift cannot be zero");

  const EF z_pow_n = p3_field::exp_power_of_2(point, log_height);
  const F g_pow_n = p3_field::exp_power_of_2(shift, log_height);
  F n = p3_field::one<F>();
  for (std::size_t i = 0; i < log_height; ++i)
    n += n;
  const F denominator_inverse = (g_pow_n * n).inverse();
  const EF scaling_factor = point * (z_pow_n - g_pow_n) * denominator_inverse;

  auto evaluations = columnwise_dot_product<F, EF>(matrix, adjusted_weights);
  for (EF &evaluation : evaluations)
    evaluation *= scaling_factor;
  return evaluations;
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF, Matrix M>
  requires std::same_as<matrix_value_t<M>, F>
std::vector<EF> interpolate_coset(const M &matrix, F shift, EF point) {
  const std::size_t log_height =
      p3_field::log2_strict_usize_or_throw(matrix.height());
  const auto maybe_coset =
      p3_field::TwoAdicMultiplicativeCoset<F>::new_(shift, log_height);
  if (!maybe_coset)
    throw std::invalid_argument("invalid two-adic coset");

  const auto points = maybe_coset->elements();
  std::vector<EF> differences;
  differences.reserve(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const EF difference = point - points[i];
    if (difference == p3_field::zero<EF>()) {
      std::vector<EF> result;
      result.reserve(matrix.width());
      for (std::size_t c = 0; c < matrix.width(); ++c)
        result.emplace_back(matrix.at(i, c));
      return result;
    }
    differences.push_back(difference);
  }

  const auto difference_inverses = p3_field::batch_multiplicative_inverse<EF>(
      std::span<const EF>(differences));
  const auto adjusted =
      compute_adjusted_weights(point, std::span<const EF>(difference_inverses));
  return interpolate_coset_with_precomputation<F, EF>(
      matrix, shift, point, std::span<const EF>(adjusted));
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF, Matrix M>
  requires std::same_as<matrix_value_t<M>, F>
std::vector<EF> interpolate_subgroup(const M &matrix, EF point) {
  return interpolate_coset<F, EF>(matrix, p3_field::one<F>(), point);
}

} // namespace p3_matrix
