#pragma once

#include "builder.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_air {

template <class A>
concept BaseAir = requires(const A &air) {
  { air.width() } -> std::same_as<std::size_t>;
};

template <class A, class Builder>
concept Air = BaseAir<A> && AirBuilder<Builder> &&
              requires(const A &air, Builder &builder) { air.eval(builder); };

template <BaseAir A> std::size_t preprocessed_width(const A &air) {
  if constexpr (requires { air.preprocessed_width(); })
    return air.preprocessed_width();
  return 0;
}
template <BaseAir A> std::size_t num_public_values(const A &air) {
  if constexpr (requires { air.num_public_values(); })
    return air.num_public_values();
  return 0;
}
template <BaseAir A> std::size_t num_periodic_columns(const A &air) {
  if constexpr (requires { air.num_periodic_columns(); })
    return air.num_periodic_columns();
  return 0;
}
template <p3_field::Field F, BaseAir A>
std::optional<p3_matrix::RowMajorMatrix<F>> preprocessed_trace(const A &air) {
  if constexpr (requires { air.preprocessed_trace(); })
    return air.preprocessed_trace();
  return std::nullopt;
}
template <p3_field::Field F, BaseAir A>
std::vector<std::vector<F>> periodic_columns(const A &air) {
  if constexpr (requires { air.periodic_columns(); }) {
    const auto columns = air.periodic_columns();
    return {columns.begin(), columns.end()};
  }
  return {};
}
template <p3_field::Field F, BaseAir A>
std::vector<F> periodic_values(const A &air, std::size_t row_index) {
  std::vector<F> result;
  for (const auto &column : periodic_columns<F>(air)) {
    if (column.empty())
      throw std::invalid_argument("periodic AIR column cannot be empty");
    result.push_back(column[row_index % column.size()]);
  }
  return result;
}
template <p3_field::Field F, BaseAir A>
std::optional<p3_matrix::RowMajorMatrix<F>> periodic_columns_matrix(const A &air) {
  const auto columns = periodic_columns<F>(air);
  if (columns.empty()) return std::nullopt;
  std::size_t max_period = 0;
  for (const auto &column : columns) {
    if (column.empty())
      throw std::invalid_argument("periodic AIR column cannot be empty");
    max_period = std::max(max_period, column.size());
  }
  std::vector<F> values;
  values.reserve(max_period * columns.size());
  for (std::size_t row = 0; row < max_period; ++row)
    for (const auto &column : columns)
      values.push_back(column[row % column.size()]);
  return p3_matrix::RowMajorMatrix<F>(std::move(values), columns.size());
}
template <BaseAir A> std::optional<std::size_t> num_constraints(const A &air) {
  if constexpr (requires { air.num_constraints(); })
    return air.num_constraints();
  return std::nullopt;
}
template <BaseAir A>
std::optional<std::size_t> max_constraint_degree_hint(const A &air) {
  if constexpr (requires { air.max_constraint_degree(); })
    return air.max_constraint_degree();
  return std::nullopt;
}
template <BaseAir A>
std::vector<std::size_t> main_next_row_columns(const A &air) {
  if constexpr (requires { air.main_next_row_columns(); })
    return air.main_next_row_columns();
  std::vector<std::size_t> result(air.width());
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = i;
  return result;
}
template <BaseAir A>
std::vector<std::size_t> preprocessed_next_row_columns(const A &air) {
  if constexpr (requires { air.preprocessed_next_row_columns(); })
    return air.preprocessed_next_row_columns();
  std::vector<std::size_t> result(preprocessed_width(air));
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = i;
  return result;
}

template <BaseAir A> AirLayout layout_from_air(const A &air) {
  return AirLayout{.preprocessed_width = preprocessed_width(air),
                   .main_width = air.width(),
                   .num_public_values = num_public_values(air),
                   .num_periodic_columns = num_periodic_columns(air)};
}

template <BaseAir A>
void validate_layout(const A &air, const AirLayout &layout) {
  if (layout.main_width != air.width() ||
      layout.num_public_values != num_public_values(air) ||
      layout.num_periodic_columns != num_periodic_columns(air))
    throw std::invalid_argument("AIR layout does not match AIR metadata");
}

constexpr std::size_t constraint_degree_from_poly_degree(
    std::size_t poly_degree, std::size_t trace_len) {
  if (poly_degree == 0)
    return 0;
  const std::size_t denominator = trace_len > 1 ? trace_len - 1 : 1;
  return (poly_degree - 1 + denominator - 1) / denominator;
}

template <p3_field::Field F, BaseAir A>
  requires Air<A, SymbolicAirBuilder<F>>
std::vector<SymbolicExpression<F>>
get_symbolic_constraints(const A &air, AirLayout layout) {
  validate_layout(air, layout);
  SymbolicAirBuilder<F> builder(layout);
  air.eval(builder);
  return builder.base_constraints();
}

template <p3_field::Field F, p3_field::Field EF, BaseAir A>
  requires Air<A, SymbolicAirBuilder<F, EF>>
auto get_all_symbolic_constraints(const A &air, AirLayout layout) {
  validate_layout(air, layout);
  SymbolicAirBuilder<F, EF> builder(layout);
  air.eval(builder);
  return std::pair{builder.base_constraints(),
                   builder.extension_constraints()};
}

template <p3_field::Field F, BaseAir A>
  requires Air<A, SymbolicAirBuilder<F>>
std::size_t get_max_constraint_degree(const A &air, AirLayout layout,
                                      std::size_t trace_len) {
  const auto constraints = get_all_symbolic_constraints<F, F>(air, layout);
  if (layout.num_periodic_columns == 0) {
    std::size_t result = 0;
    for (const auto &constraint : constraints.first)
      result = std::max(result, constraint.degree_multiple());
    for (const auto &constraint : constraints.second)
      result = std::max(result, constraint.degree_multiple());
    return result;
  }

  std::vector<std::size_t> periods;
  if constexpr (requires { air.periodic_columns(); })
    for (const auto &column : air.periodic_columns())
      periods.push_back(column.size());
  std::size_t poly_degree = 0;
  for (const auto &constraint : constraints.first)
    poly_degree = std::max(
        poly_degree, constraint.poly_degree(trace_len, periods));
  for (const auto &constraint : constraints.second)
    poly_degree = std::max(
        poly_degree, constraint.poly_degree(trace_len, periods));
  return constraint_degree_from_poly_degree(poly_degree, trace_len);
}

template <p3_field::Field F, p3_field::ExtensionField<F> EF, BaseAir A>
  requires Air<A, SymbolicAirBuilder<F, EF>>
std::size_t get_max_constraint_degree_extension(
    const A &air, AirLayout layout, std::size_t trace_len) {
  const auto constraints = get_all_symbolic_constraints<F, EF>(air, layout);
  if (layout.num_periodic_columns == 0) {
    std::size_t result = 0;
    for (const auto &constraint : constraints.first)
      result = std::max(result, constraint.degree_multiple());
    for (const auto &constraint : constraints.second)
      result = std::max(result, constraint.degree_multiple());
    return result;
  }
  std::vector<std::size_t> periods;
  if constexpr (requires { air.periodic_columns(); })
    for (const auto &column : air.periodic_columns()) periods.push_back(column.size());
  std::size_t poly_degree = 0;
  for (const auto &constraint : constraints.first)
    poly_degree = std::max(poly_degree,
        constraint.poly_degree(trace_len, periods));
  for (const auto &constraint : constraints.second)
    poly_degree = std::max(poly_degree,
        constraint.poly_degree(trace_len, periods));
  return constraint_degree_from_poly_degree(poly_degree, trace_len);
}

template <p3_field::Field F, p3_field::Field EF, BaseAir A>
  requires Air<A, SymbolicAirBuilder<F, EF>>
auto get_constraint_layout(const A &air, AirLayout layout) {
  validate_layout(air, layout);
  SymbolicAirBuilder<F, EF> builder(layout);
  air.eval(builder);
  return builder.constraint_layout();
}

} // namespace p3_air
