#pragma once

#include "p3_field.hpp"
#include "p3_matrix.hpp"
#include "p3_util.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace p3_fri {

template <p3_field::TwoAdicField F,
          p3_field::ExtensionFieldOrBase<F> EF>
EF lagrange_interpolate_at(std::span<const F> xs,
                           std::span<const EF> ys, EF point) {
  if (xs.size() != ys.size())
    throw std::invalid_argument("FRI interpolation lengths differ");
  if (xs.empty())
    return p3_field::zero<EF>();
  for (std::size_t i = 0; i < xs.size(); ++i)
    if (point == EF(xs[i]))
      return ys[i];

  const std::size_t log_n =
      p3_util::log2_strict_usize_or_throw(xs.size());
  const F coset_power = p3_field::exp_power_of_2(xs[0], log_n);
  const F weight_scale =
      (F::from_integer(xs.size()) * coset_power).inverse();
  std::vector<EF> differences;
  differences.reserve(xs.size());
  EF vanishing = p3_field::one<EF>();
  for (const F x : xs) {
    differences.push_back(point - EF(x));
    vanishing *= differences.back();
  }
  const auto inverses =
      p3_field::batch_multiplicative_inverse<EF>(differences);
  EF result = p3_field::zero<EF>();
  for (std::size_t i = 0; i < xs.size(); ++i)
    result += ys[i] * (xs[i] * weight_scale) * inverses[i];
  return result * vanishing;
}

template <p3_field::TwoAdicField F,
          p3_field::ExtensionFieldOrBase<F> EF>
class TwoAdicFriFolding {
 public:
  [[nodiscard]] constexpr std::size_t extra_query_index_bits() const {
    return 0;
  }

  EF fold_row(std::size_t index, std::size_t log_height,
              std::size_t log_arity, EF beta,
              std::span<const EF> evaluations) const {
    const auto arity_value = p3_util::checked_pow2(log_arity);
    if (!arity_value || evaluations.size() != *arity_value)
      throw std::invalid_argument("FRI row has the wrong folding arity");
    if (log_height >
        p3_field::field_traits<F>::TWO_ADICITY - log_arity)
      throw std::invalid_argument("FRI fold exceeds field two-adicity");
    const std::size_t arity = *arity_value;
    const F subgroup_start =
        F::two_adic_generator(log_height + log_arity)
            .pow(p3_util::reverse_bits_len(index, log_height));
    const F arity_generator = F::two_adic_generator(log_arity);
    std::vector<F> points;
    points.reserve(arity);
    F point = subgroup_start;
    for (std::size_t i = 0; i < arity; ++i) {
      points.push_back(point);
      point *= arity_generator;
    }
    p3_util::reverse_slice_index_bits<F>(points);
    return lagrange_interpolate_at<F, EF>(points, evaluations, beta);
  }

  template <p3_matrix::Matrix M>
    requires std::same_as<p3_matrix::matrix_value_t<M>, EF>
  std::vector<EF> fold_matrix(EF beta, std::size_t log_arity,
                              const M &matrix) const {
    const auto arity_value = p3_util::checked_pow2(log_arity);
    if (!arity_value || log_arity == 0 || matrix.width() != *arity_value)
      throw std::invalid_argument("FRI matrix has the wrong folding arity");
    if (matrix.height() == 0 ||
        !p3_util::log2_strict_usize(matrix.height()))
      throw std::invalid_argument(
          "FRI matrix height must be a nonzero power of two");

    if (log_arity == 1)
      return fold_binary(beta, matrix);

    std::vector<EF> data;
    data.reserve(matrix.height() * matrix.width());
    for (std::size_t row = 0; row < matrix.height(); ++row)
      data.insert(data.end(), matrix.row_slice(row).begin(),
                  matrix.row_slice(row).end());
    const std::size_t initial_height = data.size() / 2;
    const F generator_inverse =
        F::two_adic_generator(
             p3_util::log2_strict_usize_or_throw(initial_height) + 1)
            .inverse();
    std::vector<F> half_inverse_powers(initial_height);
    F power = p3_field::halve(p3_field::one<F>());
    for (F &value : half_inverse_powers) {
      value = power;
      power *= generator_inverse;
    }
    p3_util::reverse_slice_index_bits<F>(half_inverse_powers);

    EF current_beta = beta;
    for (std::size_t step = 0; step < log_arity; ++step) {
      const std::size_t height = data.size() / 2;
      if (step != 0)
        for (std::size_t i = 0; i < height; ++i)
          half_inverse_powers[i] =
              p3_field::two<F>() *
              p3_field::square(half_inverse_powers[i * 2]);
      std::vector<EF> next(height);
      for (std::size_t i = 0; i < height; ++i) {
        const EF lo = data[2 * i];
        const EF hi = data[2 * i + 1];
        next[i] = p3_field::halve(lo + hi) +
                  (lo - hi) * current_beta * half_inverse_powers[i];
      }
      data = std::move(next);
      current_beta = p3_field::square(current_beta);
    }
    return data;
  }

 private:
  template <p3_matrix::Matrix M>
  std::vector<EF> fold_binary(EF beta, const M &matrix) const {
    const F generator_inverse =
        F::two_adic_generator(
             p3_util::log2_strict_usize_or_throw(matrix.height()) + 1)
            .inverse();
    std::vector<F> half_inverse_powers(matrix.height());
    F power = p3_field::halve(p3_field::one<F>());
    for (F &value : half_inverse_powers) {
      value = power;
      power *= generator_inverse;
    }
    p3_util::reverse_slice_index_bits<F>(half_inverse_powers);
    std::vector<EF> result(matrix.height());
    for (std::size_t row = 0; row < matrix.height(); ++row) {
      const auto values = matrix.row_slice(row);
      result[row] = p3_field::halve(values[0] + values[1]) +
                    (values[0] - values[1]) * beta *
                        half_inverse_powers[row];
    }
    return result;
  }
};

} // namespace p3_fri
