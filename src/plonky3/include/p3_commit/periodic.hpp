#pragma once

#include "domain.hpp"

namespace p3_commit {

template <class F> class PeriodicLdeTable {
public:
  explicit PeriodicLdeTable(p3_matrix::RowMajorMatrix<F> values)
      : values_(std::move(values)), height_(values_.height()) {
    if (height_ != 0 && !std::has_single_bit(height_))
      throw std::invalid_argument("periodic LDE table height must be a power of two");
  }

  static PeriodicLdeTable empty() {
    return PeriodicLdeTable(p3_matrix::RowMajorMatrix<F>({}, 0));
  }
  bool empty_table() const { return values_.values().empty(); }
  bool is_empty() const { return empty_table(); }
  std::size_t width() const { return values_.width(); }
  std::size_t height() const { return height_; }
  const F &get(std::size_t lde_index, std::size_t column_index) const {
    if (height_ == 0 || column_index >= width())
      throw std::out_of_range("periodic LDE table index out of range");
    return values_.at(lde_index & (height_ - 1), column_index);
  }
  const p3_matrix::RowMajorMatrix<F> &values() const { return values_; }

private:
  p3_matrix::RowMajorMatrix<F> values_;
  std::size_t height_;
};

template <PolynomialSpace D>
PeriodicLdeTable<typename D::value_type> build_periodic_lde_table(
    std::span<const std::vector<typename D::value_type>> periodic_columns,
    const D &trace_domain, const D &lde_domain) {
  using F = typename D::value_type;
  if (periodic_columns.empty()) return PeriodicLdeTable<F>::empty();
  const std::size_t trace_size = domain_size(trace_domain);
  const std::size_t lde_size = domain_size(lde_domain);
  if (lde_size < trace_size || lde_size % trace_size != 0)
    throw std::invalid_argument("LDE domain must be a multiple of trace domain");
  std::size_t max_period = 0;
  for (const auto &column : periodic_columns) {
    if (column.empty() || !std::has_single_bit(column.size()) ||
        trace_size % column.size() != 0)
      throw std::invalid_argument("period must be a nonzero power of two dividing trace size");
    max_period = std::max(max_period, column.size());
  }
  const std::size_t blowup = lde_size / trace_size;
  if (max_period > std::numeric_limits<std::size_t>::max() / blowup)
    throw std::overflow_error("periodic LDE height overflow");
  const std::size_t height = max_period * blowup;
  std::vector<std::vector<F>> padded;
  padded.reserve(periodic_columns.size());
  for (const auto &column : periodic_columns) {
    std::vector<F> values;
    values.reserve(max_period);
    for (std::size_t i = 0; i < max_period; ++i)
      values.push_back(column[i % column.size()]);
    padded.push_back(std::move(values));
  }
  std::vector<F> row_major;
  row_major.reserve(height * periodic_columns.size());
  F point = first_point(lde_domain);
  for (std::size_t row = 0; row < height; ++row) {
    for (const auto &column : padded)
      row_major.push_back(evaluate_periodic_column_at(
          trace_domain, std::span<const F>(column), point));
    const auto next = next_point(lde_domain, point);
    if (!next) throw std::invalid_argument("LDE domain has no successor operation");
    point = *next;
  }
  return PeriodicLdeTable<F>(
      p3_matrix::RowMajorMatrix<F>(std::move(row_major), periodic_columns.size()));
}

struct TwoAdicPeriodicEvaluator {
  template <p3_field::TwoAdicField F>
  static PeriodicLdeTable<F> eval_on_lde(
      std::span<const std::vector<F>> periodic_columns,
      const p3_field::TwoAdicMultiplicativeCoset<F> &trace_domain,
      const p3_field::TwoAdicMultiplicativeCoset<F> &lde_domain) {
    return build_periodic_lde_table(periodic_columns, trace_domain, lde_domain);
  }

  template <p3_field::TwoAdicField F, p3_field::ExtensionFieldOrBase<F> EF>
  static std::vector<EF> eval_at_point(
      std::span<const std::vector<F>> periodic_columns,
      const p3_field::TwoAdicMultiplicativeCoset<F> &trace_domain, EF point) {
    return evaluate_periodic_columns_at(trace_domain, periodic_columns, point);
  }
};

struct NoPeriodicEvaluator {
  template <PolynomialSpace D>
  static PeriodicLdeTable<typename D::value_type> eval_on_lde(
      std::span<const std::vector<typename D::value_type>> columns,
      const D &, const D &) {
    if (!columns.empty())
      throw std::invalid_argument("periodic columns require a periodic evaluator");
    return PeriodicLdeTable<typename D::value_type>::empty();
  }

  template <PolynomialSpace D, class EF>
  static std::vector<EF> eval_at_point(
      std::span<const std::vector<typename D::value_type>> columns,
      const D &, EF) {
    if (!columns.empty())
      throw std::invalid_argument("periodic columns require a periodic evaluator");
    return {};
  }
};

} // namespace p3_commit
