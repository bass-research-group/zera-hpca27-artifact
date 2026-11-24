#pragma once

#include "symbolic.hpp"
#include "window.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_air {

template <class Builder> class FilteredAirBuilder;

template <class Derived> class AirBuilderMixin {
public:
  template <class Condition> auto when(Condition &&condition) {
    using Expr = typename Derived::Expr;
    return FilteredAirBuilder<Derived>(derived(),
                                       Expr(std::forward<Condition>(condition)));
  }
  auto when_first_row() { return when(derived().is_first_row()); }
  auto when_last_row() { return when(derived().is_last_row()); }
  auto when_transition() { return when(derived().is_transition()); }
  template <class Left, class Right> auto when_ne(Left &&left, Right &&right) {
    using Expr = typename Derived::Expr;
    return when(Expr(std::forward<Left>(left)) - Expr(std::forward<Right>(right)));
  }
  auto when_transition_window(std::size_t size) {
    return when(derived().is_transition_window(size));
  }

  template <class Value> void assert_one(Value &&value) {
    using Expr = typename Derived::Expr;
    derived().assert_zero(Expr(std::forward<Value>(value)) - one<Expr>());
  }
  template <class Left, class Right>
  void assert_eq(Left &&left, Right &&right) {
    using Expr = typename Derived::Expr;
    derived().assert_zero(Expr(std::forward<Left>(left)) -
                          Expr(std::forward<Right>(right)));
  }
  template <class Value> void assert_bool(Value &&value) {
    using Expr = typename Derived::Expr;
    const Expr expression(std::forward<Value>(value));
    derived().assert_zero(expression * (expression - one<Expr>()));
  }
  template <class Range> void assert_zeros(Range &&values) {
    for (auto &&value : values)
      derived().assert_zero(std::forward<decltype(value)>(value));
  }
  template <class Range> void assert_bools(Range &&values) {
    for (auto &&value : values)
      assert_bool(std::forward<decltype(value)>(value));
  }

private:
  template <class Expr> static Expr one() {
    if constexpr (p3_field::PrimeCharacteristicRing<Expr>)
      return p3_field::one<Expr>();
    else
      return Expr::one();
  }
  Derived &derived() { return static_cast<Derived &>(*this); }
};

template <class B>
concept AirBuilder = requires(B &builder, typename B::Expr expression) {
  typename B::F;
  typename B::Expr;
  typename B::Var;
  { builder.main() };
  { builder.preprocessed() };
  { builder.is_first_row() } -> std::same_as<typename B::Expr>;
  { builder.is_last_row() } -> std::same_as<typename B::Expr>;
  { builder.is_transition() } -> std::same_as<typename B::Expr>;
  builder.assert_zero(expression);
};

template <class B>
concept ExtensionBuilder = AirBuilder<B> && requires(
    B &builder, typename B::ExprEF expression) {
  typename B::EF;
  typename B::ExprEF;
  typename B::VarEF;
  builder.assert_zero_ext(expression);
};

template <class Builder>
class FilteredAirBuilder
    : public AirBuilderMixin<FilteredAirBuilder<Builder>> {
public:
  using F = typename Builder::F;
  using Expr = typename Builder::Expr;
  using Var = typename Builder::Var;
  using EF = typename Builder::EF;
  using ExprEF = typename Builder::ExprEF;
  using VarEF = typename Builder::VarEF;

  FilteredAirBuilder(Builder &inner, Expr condition)
      : inner_(inner), condition_(std::move(condition)) {}

  auto main() const { return inner_.main(); }
  auto preprocessed() const { return inner_.preprocessed(); }
  Expr is_first_row() const { return inner_.is_first_row(); }
  Expr is_last_row() const { return inner_.is_last_row(); }
  Expr is_transition() const { return inner_.is_transition(); }
  auto public_values() const { return inner_.public_values(); }
  auto periodic_values() const { return inner_.periodic_values(); }
  Expr is_transition_window(std::size_t size) const {
    return inner_.is_transition_window(size);
  }

  template <class Value> void assert_zero(Value &&value) {
    inner_.assert_zero(condition_ * Expr(std::forward<Value>(value)));
  }

  template <class Value>
    requires ExtensionBuilder<Builder>
  void assert_zero_ext(Value &&value) {
    if constexpr (requires { condition_.template lift<EF>(); })
      inner_.assert_zero_ext(condition_.template lift<EF>() *
                             ExprEF(std::forward<Value>(value)));
    else
      inner_.assert_zero_ext(ExprEF(condition_) *
                             ExprEF(std::forward<Value>(value)));
  }

private:
  Builder &inner_;
  Expr condition_;
};

struct AirLayout {
  std::size_t preprocessed_width{};
  std::size_t main_width{};
  std::size_t num_public_values{};
  std::size_t permutation_width{};
  std::size_t num_permutation_challenges{};
  std::size_t num_permutation_values{};
  std::size_t num_periodic_columns{};
  friend constexpr bool operator==(AirLayout, AirLayout) = default;
};

struct ConstraintLayout {
  std::vector<std::size_t> base_indices;
  std::vector<std::size_t> extension_indices;

  std::size_t total_constraints() const {
    return base_indices.size() + extension_indices.size();
  }

  template <p3_field::Field F, std::size_t D>
  auto decompose_alpha(p3_field::BinomialExtensionField<F, D> alpha) const {
    using EF = p3_field::BinomialExtensionField<F, D>;
    std::vector<EF> powers(total_constraints(), p3_field::one<EF>());
    for (std::size_t i = 1; i < powers.size(); ++i)
      powers[i] = powers[i - 1] * alpha;
    std::ranges::reverse(powers);

    std::vector<std::vector<F>> base_powers(
        D, std::vector<F>(base_indices.size(), p3_field::zero<F>()));
    for (std::size_t column = 0; column < base_indices.size(); ++column) {
      const auto &coefficients = powers.at(base_indices[column]).as_basis_coefficients();
      for (std::size_t basis = 0; basis < D; ++basis)
        base_powers[basis][column] = coefficients[basis];
    }
    std::vector<EF> extension_powers;
    extension_powers.reserve(extension_indices.size());
    for (std::size_t index : extension_indices)
      extension_powers.push_back(powers.at(index));
    return std::pair{std::move(base_powers), std::move(extension_powers)};
  }
};

template <p3_field::Field Base, p3_field::Field Ext = Base>
class SymbolicAirBuilder
    : public AirBuilderMixin<SymbolicAirBuilder<Base, Ext>> {
public:
  using F = Base;
  using Expr = SymbolicExpression<Base>;
  using Var = SymbolicVariable<Base>;
  using EF = Ext;
  using ExprEF = SymbolicExpression<Ext>;
  using VarEF = SymbolicVariable<Ext>;

  explicit SymbolicAirBuilder(AirLayout layout) : layout_(layout) {
    main_ = make_window(VariableKind::Main, layout.main_width);
    preprocessed_ =
        make_window(VariableKind::Preprocessed, layout.preprocessed_width);
    for (std::size_t i = 0; i < layout.num_public_values; ++i)
      public_.push_back({VariableKind::Public, i, 0});
    for (std::size_t i = 0; i < layout.num_periodic_columns; ++i)
      periodic_.push_back({VariableKind::Periodic, i, 0});
    permutation_ = make_ext_window(VariableKind::Permutation,
                                   layout.permutation_width);
    for (std::size_t i = 0; i < layout.num_permutation_challenges; ++i)
      challenges_.push_back({VariableKind::Challenge, i, 0});
    for (std::size_t i = 0; i < layout.num_permutation_values; ++i)
      permutation_values_.push_back(
          {VariableKind::PermutationValue, i, 0});
  }

  RowWindow<Var> main() const {
    return window(main_, layout_.main_width);
  }
  RowWindow<Var> preprocessed() const {
    return window(preprocessed_, layout_.preprocessed_width);
  }
  RowWindow<VarEF> permutation() const {
    return ext_window(permutation_, layout_.permutation_width);
  }
  Expr is_first_row() const {
    return Expr::selector(SelectorKind::FirstRow);
  }
  Expr is_last_row() const {
    return Expr::selector(SelectorKind::LastRow);
  }
  Expr is_transition() const {
    return Expr::selector(SelectorKind::Transition);
  }
  Expr is_transition_window(std::size_t size) const {
    if (size > 2)
      throw std::invalid_argument("AIR transition window exceeds two rows");
    return is_transition();
  }

  void assert_zero(Expr expression) {
    base_constraints_.push_back(std::move(expression));
    emission_order_.push_back(false);
  }
  void assert_zero_ext(ExprEF expression) {
    extension_constraints_.push_back(std::move(expression));
    emission_order_.push_back(true);
  }

  std::span<const Var> public_values() const { return public_; }
  std::span<const Var> periodic_values() const { return periodic_; }
  std::span<const VarEF> permutation_challenges() const {
    return challenges_;
  }
  std::span<const VarEF> permutation_values() const {
    return permutation_values_;
  }
  const std::vector<Expr> &base_constraints() const {
    return base_constraints_;
  }
  const std::vector<ExprEF> &extension_constraints() const {
    return extension_constraints_;
  }
  const std::vector<bool> &constraint_emission_order() const {
    return emission_order_;
  }

  ConstraintLayout constraint_layout() const {
    ConstraintLayout result;
    for (std::size_t i = 0; i < emission_order_.size(); ++i) {
      if (emission_order_[i]) result.extension_indices.push_back(i);
      else result.base_indices.push_back(i);
    }
    return result;
  }

private:
  static std::vector<Var> make_window(VariableKind kind, std::size_t width) {
    std::vector<Var> result;
    result.reserve(width * 2);
    for (std::size_t offset = 0; offset < 2; ++offset)
      for (std::size_t index = 0; index < width; ++index)
        result.push_back({kind, index, offset});
    return result;
  }
  static std::vector<VarEF> make_ext_window(VariableKind kind,
                                            std::size_t width) {
    std::vector<VarEF> result;
    result.reserve(width * 2);
    for (std::size_t offset = 0; offset < 2; ++offset)
      for (std::size_t index = 0; index < width; ++index)
        result.push_back({kind, index, offset});
    return result;
  }
  static RowWindow<Var> window(const std::vector<Var> &values,
                               std::size_t width) {
    return RowWindow<Var>(std::span<const Var>(values).first(width),
                          std::span<const Var>(values).subspan(width));
  }
  static RowWindow<VarEF> ext_window(const std::vector<VarEF> &values,
                                     std::size_t width) {
    return RowWindow<VarEF>(std::span<const VarEF>(values).first(width),
                            std::span<const VarEF>(values).subspan(width));
  }

  AirLayout layout_;
  std::vector<Var> main_;
  std::vector<Var> preprocessed_;
  std::vector<Var> public_;
  std::vector<Var> periodic_;
  std::vector<Expr> base_constraints_;
  std::vector<VarEF> permutation_;
  std::vector<VarEF> challenges_;
  std::vector<VarEF> permutation_values_;
  std::vector<ExprEF> extension_constraints_;
  std::vector<bool> emission_order_;
};

} // namespace p3_air
