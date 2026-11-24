#pragma once

#include "p3_air.hpp"
#include "p3_field.hpp"

#include <span>
#include <stdexcept>
#include <vector>

namespace p3_uni_stark {

template <class Base, class Extension>
class ProverConstraintFolder
    : public p3_air::AirBuilderMixin<
          ProverConstraintFolder<Base, Extension>> {
public:
  using F = Base;
  using Expr = Base;
  using Var = Base;
  using EF = Extension;
  using ExprEF = Extension;
  using VarEF = Extension;

  ProverConstraintFolder(
      std::span<const Base> current, std::span<const Base> next,
      std::span<const Base> public_values,
      std::span<const Base> periodic_values, Base first, Base last,
      Base transition, std::vector<Base> &base_constraints,
      std::vector<Extension> &extension_constraints)
      : main_(current, next), empty_({}, {}),
        public_values_(public_values), periodic_values_(periodic_values),
        first_(first), last_(last), transition_(transition),
        base_constraints_(base_constraints),
        extension_constraints_(extension_constraints) {}

  p3_air::RowWindow<Base> main() const { return main_; }
  p3_air::RowWindow<Base> preprocessed() const { return empty_; }
  Base is_first_row() const { return first_; }
  Base is_last_row() const { return last_; }
  Base is_transition() const { return transition_; }
  std::span<const Base> public_values() const { return public_values_; }
  std::span<const Base> periodic_values() const {
    return periodic_values_;
  }
  void assert_zero(Base value) { base_constraints_.push_back(value); }
  void assert_zero_ext(Extension value) {
    extension_constraints_.push_back(value);
  }

  [[nodiscard]] Extension finalize(
      std::span<const std::vector<Base>> base_alpha_powers,
      std::span<const Extension> extension_alpha_powers) const {
    constexpr std::size_t degree =
        p3_field::field_traits<Extension>::DIMENSION;
    if (base_alpha_powers.size() != degree ||
        (!base_alpha_powers.empty() &&
         base_alpha_powers.front().size() != base_constraints_.size()) ||
        extension_alpha_powers.size() != extension_constraints_.size())
      throw std::logic_error("constraint layout does not match AIR evaluation");

    Extension result = p3_field::zero<Extension>();
    for (std::size_t basis = 0; basis < degree; ++basis) {
      const Base coefficient = p3_field::dot_product<Base>(
          base_constraints_, base_alpha_powers[basis]);
      result += Extension::basis(basis) * coefficient;
    }
    result += p3_field::dot_product<Extension>(
        extension_constraints_, extension_alpha_powers);
    return result;
  }

private:
  p3_air::RowWindow<Base> main_;
  p3_air::RowWindow<Base> empty_;
  std::span<const Base> public_values_;
  std::span<const Base> periodic_values_;
  Base first_;
  Base last_;
  Base transition_;
  std::vector<Base> &base_constraints_;
  std::vector<Extension> &extension_constraints_;
};

template <class Base, class Extension, class Variable, class Expression>
class ConstraintFolder
    : public p3_air::AirBuilderMixin<
          ConstraintFolder<Base, Extension, Variable, Expression>> {
public:
  using F = Base;
  using Expr = Expression;
  using Var = Variable;
  using EF = Extension;
  using ExprEF = Extension;
  using VarEF = Extension;

  using FType = Base;
  using ExprType = Expression;
  using VarType = Variable;
  using EFType = Extension;

  ConstraintFolder(std::span<const VarType> current,
                   std::span<const VarType> next,
                   std::span<const FType> public_values,
                   std::span<const VarType> periodic_values, ExprType first,
                   ExprType last, ExprType transition, EFType alpha)
      : main_(current, next), empty_({}, {}), public_values_(public_values),
        periodic_values_(periodic_values), first_(first), last_(last),
        transition_(transition), alpha_(alpha) {}

  p3_air::RowWindow<VarType> main() const { return main_; }
  p3_air::RowWindow<VarType> preprocessed() const { return empty_; }
  ExprType is_first_row() const { return first_; }
  ExprType is_last_row() const { return last_; }
  ExprType is_transition() const { return transition_; }
  std::span<const FType> public_values() const { return public_values_; }
  std::span<const VarType> periodic_values() const { return periodic_values_; }
  void assert_zero(ExprType value) {
    accumulator_ = accumulator_ * alpha_ + EFType(value);
    ++constraint_count_;
  }
  void assert_zero_ext(EFType value) {
    accumulator_ = accumulator_ * alpha_ + value;
    ++constraint_count_;
  }
  [[nodiscard]] EFType accumulator() const { return accumulator_; }
  [[nodiscard]] std::size_t constraint_count() const {
    return constraint_count_;
  }

private:
  p3_air::RowWindow<VarType> main_;
  p3_air::RowWindow<VarType> empty_;
  std::span<const FType> public_values_;
  std::span<const VarType> periodic_values_;
  ExprType first_;
  ExprType last_;
  ExprType transition_;
  EFType alpha_;
  EFType accumulator_ = p3_field::zero<EFType>();
  std::size_t constraint_count_ = 0;
};

} // namespace p3_uni_stark
