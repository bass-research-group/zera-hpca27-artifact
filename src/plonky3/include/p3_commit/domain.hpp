#pragma once

#include "p3_field/batch_inverse.hpp"
#include "p3_field/coset.hpp"
#include "p3_matrix/interpolation.hpp"
#include "p3_util/integer.hpp"

#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace p3_commit {

template <class T> struct LagrangeSelectors {
  T is_first_row;
  T is_last_row;
  T is_transition;
  T inv_vanishing;
};

template <p3_field::TwoAdicField F>
std::size_t domain_size(const p3_field::TwoAdicMultiplicativeCoset<F> &domain) {
  return domain.size();
}

template <p3_field::TwoAdicField F>
F first_point(const p3_field::TwoAdicMultiplicativeCoset<F> &domain) {
  return domain.shift();
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF>
std::optional<EF> next_point(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain, EF point) {
  return point * domain.subgroup_generator();
}

template <p3_field::TwoAdicField F>
std::optional<p3_field::TwoAdicMultiplicativeCoset<F>>
try_create_disjoint_domain(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    std::size_t min_size) {
  const auto log_size = p3_util::log2_ceil_usize(min_size);
  if (log_size > p3_field::field_traits<F>::TWO_ADICITY)
    return std::nullopt;
  return p3_field::TwoAdicMultiplicativeCoset<F>::new_(
      domain.shift() * F::generator(), log_size);
}

template <p3_field::TwoAdicField F>
p3_field::TwoAdicMultiplicativeCoset<F> create_disjoint_domain(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    std::size_t min_size) {
  auto result = try_create_disjoint_domain(domain, min_size);
  if (!result)
    throw std::invalid_argument("cannot construct a disjoint domain of requested size");
  return *result;
}

template <p3_field::TwoAdicField F>
std::vector<p3_field::TwoAdicMultiplicativeCoset<F>> split_domains(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    std::size_t num_chunks) {
  const auto log_chunks = p3_util::log2_strict_usize_or_throw(num_chunks);
  if (log_chunks > domain.log_size())
    throw std::invalid_argument("too many chunks for domain");
  std::vector<p3_field::TwoAdicMultiplicativeCoset<F>> result;
  result.reserve(num_chunks);
  const F generator = domain.subgroup_generator();
  for (std::size_t i = 0; i < num_chunks; ++i) {
    auto chunk = p3_field::TwoAdicMultiplicativeCoset<F>::new_(
        domain.shift() * generator.pow(i), domain.log_size() - log_chunks);
    result.push_back(*chunk);
  }
  return result;
}

template <p3_field::TwoAdicField F>
std::vector<p3_matrix::RowMajorMatrix<F>> split_evals(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    std::size_t num_chunks, const p3_matrix::RowMajorMatrix<F> &evals) {
  const auto log_chunks = p3_util::log2_strict_usize_or_throw(num_chunks);
  if (evals.height() != domain.size() || log_chunks > domain.log_size())
    throw std::invalid_argument("evaluation matrix does not match domain split");
  const std::size_t rows_per_chunk = evals.height() / num_chunks;
  std::vector<std::vector<F>> values(
      num_chunks, std::vector<F>(rows_per_chunk * evals.width(), p3_field::zero<F>()));
  for (std::size_t row = 0; row < rows_per_chunk; ++row)
    for (std::size_t chunk = 0; chunk < num_chunks; ++chunk) {
      const auto source = evals.row_slice(row * num_chunks + chunk);
      std::copy(source.begin(), source.end(),
                values[chunk].begin() + static_cast<std::ptrdiff_t>(row * evals.width()));
    }
  std::vector<p3_matrix::RowMajorMatrix<F>> result;
  result.reserve(num_chunks);
  for (auto &chunk : values)
    result.emplace_back(std::move(chunk), evals.width());
  return result;
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF>
EF vanishing_poly_at_point(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain, EF point) {
  return p3_field::exp_power_of_2(point * domain.shift_inverse(),
                                  domain.log_size()) - p3_field::one<EF>();
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF>
LagrangeSelectors<EF> selectors_at_point(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain, EF point) {
  const EF unshifted = point * domain.shift_inverse();
  const EF z = p3_field::exp_power_of_2(unshifted, domain.log_size()) -
               p3_field::one<EF>();
  const F last = domain.subgroup_generator().inverse();
  return {z / (unshifted - p3_field::one<EF>()),
          z / (unshifted - last), unshifted - last, z.inverse()};
}

template <p3_field::TwoAdicField F>
LagrangeSelectors<std::vector<F>> selectors_on_coset(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    const p3_field::TwoAdicMultiplicativeCoset<F> &coset) {
  if (domain.shift() != p3_field::one<F>() ||
      coset.shift() == p3_field::one<F>() ||
      coset.log_size() < domain.log_size())
    throw std::invalid_argument("selectors_on_coset requires a disjoint extension of the subgroup");
  const std::size_t rate_bits = coset.log_size() - domain.log_size();
  const std::size_t rate = std::size_t{1} << rate_bits;
  const F shift_n = p3_field::exp_power_of_2(coset.shift(), domain.log_size());
  std::vector<F> z_values;
  z_values.reserve(rate);
  F root = p3_field::one<F>();
  const F rate_generator = F::two_adic_generator(rate_bits);
  for (std::size_t i = 0; i < rate; ++i) {
    z_values.push_back(shift_n * root - p3_field::one<F>());
    root *= rate_generator;
  }
  const auto xs = coset.elements();
  auto single_point = [&](F selected) {
    std::vector<F> denominators;
    denominators.reserve(xs.size());
    for (F x : xs) denominators.push_back(x - selected);
    auto inverses = p3_field::batch_multiplicative_inverse<F>(denominators);
    for (std::size_t i = 0; i < inverses.size(); ++i)
      inverses[i] *= z_values[i & (rate - 1)];
    return inverses;
  };
  const F last = domain.subgroup_generator().inverse();
  std::vector<F> transition;
  transition.reserve(xs.size());
  for (F x : xs) transition.push_back(x - last);
  auto inv_z = p3_field::batch_multiplicative_inverse<F>(z_values);
  std::vector<F> inv_vanishing;
  inv_vanishing.reserve(xs.size());
  for (std::size_t i = 0; i < xs.size(); ++i)
    inv_vanishing.push_back(inv_z[i & (rate - 1)]);
  return {single_point(p3_field::one<F>()), single_point(last),
          std::move(transition), std::move(inv_vanishing)};
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF>
EF evaluate_polynomial_at(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    std::span<const F> evaluations, EF point) {
  if (evaluations.size() != domain.size())
    throw std::invalid_argument("evaluation count does not match domain");
  const p3_matrix::RowMajorMatrixView<F> matrix(evaluations, 1);
  return p3_matrix::interpolate_coset<F, EF>(matrix, domain.shift(), point)[0];
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF>
EF evaluate_periodic_column_at(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    std::span<const F> column, EF point) {
  const auto log_period = p3_util::log2_strict_usize_or_throw(column.size());
  if (log_period > domain.log_size())
    throw std::invalid_argument("period exceeds domain size");
  const std::size_t folds = domain.log_size() - log_period;
  auto subdomain = p3_field::TwoAdicMultiplicativeCoset<F>::new_(
      p3_field::exp_power_of_2(domain.shift(), folds), log_period);
  return evaluate_polynomial_at(*subdomain, column,
      p3_field::exp_power_of_2(point, folds));
}

template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF>
std::vector<EF> evaluate_periodic_columns_at(
    const p3_field::TwoAdicMultiplicativeCoset<F> &domain,
    std::span<const std::vector<F>> columns, EF point) {
  std::map<std::size_t, std::vector<std::size_t>> grouped;
  for (std::size_t i = 0; i < columns.size(); ++i)
    grouped[columns[i].size()].push_back(i);
  std::vector<EF> result(columns.size(), p3_field::zero<EF>());
  for (const auto &[period, indices] : grouped) {
    const auto log_period = p3_util::log2_strict_usize_or_throw(period);
    if (log_period > domain.log_size())
      throw std::invalid_argument("period exceeds domain size");
    const std::size_t folds = domain.log_size() - log_period;
    std::vector<F> interleaved(period * indices.size());
    for (std::size_t c = 0; c < indices.size(); ++c)
      for (std::size_t r = 0; r < period; ++r)
        interleaved[r * indices.size() + c] = columns[indices[c]][r];
    p3_matrix::RowMajorMatrix<F> matrix(std::move(interleaved), indices.size());
    auto evals = p3_matrix::interpolate_coset<F, EF>(
        matrix, p3_field::exp_power_of_2(domain.shift(), folds),
        p3_field::exp_power_of_2(point, folds));
    for (std::size_t c = 0; c < indices.size(); ++c)
      result[indices[c]] = evals[c];
  }
  return result;
}

template <class D>
concept PolynomialSpace = std::copyable<D> && requires(
    const D &domain, typename D::value_type point,
    std::span<const typename D::value_type> evaluations,
    p3_matrix::RowMajorMatrix<typename D::value_type> matrix) {
  typename D::value_type;
  requires p3_field::Field<typename D::value_type>;
  { p3_commit::domain_size(domain) } -> std::same_as<std::size_t>;
  { p3_commit::first_point(domain) } -> std::same_as<typename D::value_type>;
  { p3_commit::next_point(domain, point) } ->
      std::same_as<std::optional<typename D::value_type>>;
  { p3_commit::try_create_disjoint_domain(domain, std::size_t{}) } ->
      std::same_as<std::optional<D>>;
  { p3_commit::split_domains(domain, std::size_t{1}) } ->
      std::same_as<std::vector<D>>;
  { p3_commit::split_evals(domain, std::size_t{1}, matrix) } ->
      std::same_as<std::vector<p3_matrix::RowMajorMatrix<typename D::value_type>>>;
  { p3_commit::vanishing_poly_at_point(domain, point) } ->
      std::same_as<typename D::value_type>;
  { p3_commit::selectors_at_point(domain, point) } ->
      std::same_as<LagrangeSelectors<typename D::value_type>>;
  { p3_commit::selectors_on_coset(domain, domain) } ->
      std::same_as<LagrangeSelectors<std::vector<typename D::value_type>>>;
  { p3_commit::evaluate_polynomial_at(domain, evaluations, point) } ->
      std::same_as<typename D::value_type>;
};

} // namespace p3_commit
