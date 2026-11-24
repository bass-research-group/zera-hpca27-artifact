#pragma once

#include "p3_field.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace p3_air {

enum class VariableKind {
  Preprocessed,
  Main,
  Periodic,
  Public,
  Permutation,
  Challenge,
  PermutationValue
};

enum class SelectorKind { FirstRow, LastRow, Transition };

template <class F> struct SymbolicVariable {
  VariableKind kind{VariableKind::Main};
  std::size_t index{};
  std::size_t offset{};

  constexpr std::size_t degree_multiple() const {
    switch (kind) {
    case VariableKind::Public:
    case VariableKind::Challenge:
    case VariableKind::PermutationValue:
      return 0;
    default:
      return 1;
    }
  }

  std::size_t poly_degree(std::size_t trace_len,
                          std::span<const std::size_t> periods = {}) const {
    switch (kind) {
    case VariableKind::Public:
    case VariableKind::Challenge:
    case VariableKind::PermutationValue:
      return 0;
    case VariableKind::Periodic: {
      const std::size_t period =
          index < periods.size() ? std::min(periods[index], trace_len)
                                 : trace_len;
      return period == 0 ? trace_len - (trace_len != 0)
                         : trace_len - trace_len / period;
    }
    default:
      return trace_len - (trace_len != 0);
    }
  }

  friend constexpr bool operator==(SymbolicVariable, SymbolicVariable) =
      default;
};

template <p3_field::Field F> class SymbolicExpression {
  struct Node;
  using NodePtr = std::shared_ptr<const Node>;
  struct Binary {
    NodePtr left;
    NodePtr right;
  };
  struct Unary {
    NodePtr value;
  };
  struct Selector {
    SelectorKind kind;
  };
  enum class Kind { Constant, Variable, Selector, Add, Sub, Neg, Mul };

  struct Node {
    Kind kind;
    std::variant<F, SymbolicVariable<F>, Selector, Binary, Unary> value;
    std::size_t degree;
  };

public:
  SymbolicExpression() : SymbolicExpression(p3_field::zero<F>()) {}
  SymbolicExpression(F constant)
      : node_(std::make_shared<Node>(
            Node{Kind::Constant, std::move(constant), 0})) {}
  SymbolicExpression(SymbolicVariable<F> variable)
      : node_(std::make_shared<Node>(Node{Kind::Variable, variable,
                                          variable.degree_multiple()})) {}

  static SymbolicExpression selector(SelectorKind kind) {
    const std::size_t degree =
        kind == SelectorKind::Transition ? 0 : 1;
    return SymbolicExpression(
        std::make_shared<Node>(Node{Kind::Selector, Selector{kind}, degree}));
  }
  static SymbolicExpression zero() { return SymbolicExpression(p3_field::zero<F>()); }
  static SymbolicExpression one() { return SymbolicExpression(p3_field::one<F>()); }
  static SymbolicExpression two() { return SymbolicExpression(p3_field::two<F>()); }

  std::size_t degree_multiple() const { return node_->degree; }

  std::size_t poly_degree(
      std::size_t trace_len,
      std::span<const std::size_t> periodic_periods = {}) const {
    std::unordered_map<const Node *, std::size_t> memo;
    return poly_degree_node(node_, trace_len, periodic_periods, memo);
  }

  template <class VariableLookup, class SelectorLookup>
  F evaluate(VariableLookup &&variable_lookup,
             SelectorLookup &&selector_lookup) const {
    return evaluate_node(node_, variable_lookup, selector_lookup);
  }

  template <class Builder>
    requires std::same_as<typename Builder::F, F>
  typename Builder::Expr resolve(const Builder &builder) const {
    return resolve_node<Builder>(node_, builder);
  }

  std::optional<F> constant() const {
    if (node_->kind != Kind::Constant)
      return std::nullopt;
    return std::get<F>(node_->value);
  }

  template <p3_field::Field G>
    requires std::constructible_from<G, F>
  SymbolicExpression<G> lift() const {
    switch (node_->kind) {
    case Kind::Constant:
      return SymbolicExpression<G>(G(std::get<F>(node_->value)));
    case Kind::Variable: {
      const auto variable = std::get<SymbolicVariable<F>>(node_->value);
      return SymbolicExpression<G>(
          SymbolicVariable<G>{variable.kind, variable.index, variable.offset});
    }
    case Kind::Selector:
      return SymbolicExpression<G>::selector(
          std::get<Selector>(node_->value).kind);
    case Kind::Add: {
      const auto &binary = std::get<Binary>(node_->value);
      return SymbolicExpression(binary.left).template lift<G>() +
             SymbolicExpression(binary.right).template lift<G>();
    }
    case Kind::Sub: {
      const auto &binary = std::get<Binary>(node_->value);
      return SymbolicExpression(binary.left).template lift<G>() -
             SymbolicExpression(binary.right).template lift<G>();
    }
    case Kind::Neg:
      return -SymbolicExpression(std::get<Unary>(node_->value).value)
                  .template lift<G>();
    case Kind::Mul: {
      const auto &binary = std::get<Binary>(node_->value);
      return SymbolicExpression(binary.left).template lift<G>() *
             SymbolicExpression(binary.right).template lift<G>();
    }
    }
    throw std::logic_error("unknown symbolic expression node");
  }

private:
  static std::size_t poly_degree_node(
      const NodePtr &node, std::size_t trace_len,
      std::span<const std::size_t> periodic_periods,
      std::unordered_map<const Node *, std::size_t> &memo) {
    if (const auto found = memo.find(node.get()); found != memo.end())
      return found->second;
    std::size_t result = 0;
    switch (node->kind) {
    case Kind::Constant:
      result = 0; break;
    case Kind::Variable:
      result = std::get<SymbolicVariable<F>>(node->value)
          .poly_degree(trace_len, periodic_periods);
      break;
    case Kind::Selector: {
      const auto kind = std::get<Selector>(node->value).kind;
      result = kind == SelectorKind::Transition
                 ? 1
                 : trace_len - (trace_len != 0);
      break;
    }
    case Kind::Add:
    case Kind::Sub: {
      const auto &binary = std::get<Binary>(node->value);
      result = std::max(poly_degree_node(binary.left, trace_len,
                                         periodic_periods, memo),
                        poly_degree_node(binary.right, trace_len,
                                         periodic_periods, memo));
      break;
    }
    case Kind::Neg:
      result = poly_degree_node(std::get<Unary>(node->value).value, trace_len,
                                periodic_periods, memo);
      break;
    case Kind::Mul: {
      const auto &binary = std::get<Binary>(node->value);
      result = poly_degree_node(binary.left, trace_len, periodic_periods, memo) +
               poly_degree_node(binary.right, trace_len, periodic_periods, memo);
      break;
    }
    }
    memo.emplace(node.get(), result);
    return result;
  }

  template <class VariableLookup, class SelectorLookup>
  static F evaluate_node(const NodePtr &node, VariableLookup &variable_lookup,
                         SelectorLookup &selector_lookup) {
    switch (node->kind) {
    case Kind::Constant:
      return std::get<F>(node->value);
    case Kind::Variable:
      return variable_lookup(std::get<SymbolicVariable<F>>(node->value));
    case Kind::Selector:
      return selector_lookup(std::get<Selector>(node->value).kind);
    case Kind::Add: {
      const auto &binary = std::get<Binary>(node->value);
      return evaluate_node(binary.left, variable_lookup, selector_lookup) +
             evaluate_node(binary.right, variable_lookup, selector_lookup);
    }
    case Kind::Sub: {
      const auto &binary = std::get<Binary>(node->value);
      return evaluate_node(binary.left, variable_lookup, selector_lookup) -
             evaluate_node(binary.right, variable_lookup, selector_lookup);
    }
    case Kind::Neg:
      return -evaluate_node(std::get<Unary>(node->value).value,
                            variable_lookup, selector_lookup);
    case Kind::Mul: {
      const auto &binary = std::get<Binary>(node->value);
      return evaluate_node(binary.left, variable_lookup, selector_lookup) *
             evaluate_node(binary.right, variable_lookup, selector_lookup);
    }
    }
    throw std::logic_error("unknown symbolic expression node");
  }

  template <class Builder>
  static typename Builder::Expr resolve_node(const NodePtr &node,
                                             const Builder &builder) {
    using Expr = typename Builder::Expr;
    switch (node->kind) {
    case Kind::Constant:
      return Expr(std::get<F>(node->value));
    case Kind::Variable: {
      const auto variable = std::get<SymbolicVariable<F>>(node->value);
      auto window_value = [&](const auto &window) -> Expr {
        if (variable.offset > 1)
          throw std::out_of_range("symbolic expression spans more than two rows");
        const auto value = variable.offset == 0
                               ? window.current(variable.index)
                               : window.next(variable.index);
        if (!value)
          throw std::out_of_range("symbolic trace column index out of range");
        return Expr(*value);
      };
      switch (variable.kind) {
      case VariableKind::Main:
        return window_value(builder.main());
      case VariableKind::Preprocessed:
        return window_value(builder.preprocessed());
      case VariableKind::Public: {
        const auto values = builder.public_values();
        if (variable.index >= values.size())
          throw std::out_of_range("symbolic public value index out of range");
        return Expr(values[variable.index]);
      }
      case VariableKind::Periodic: {
        const auto values = builder.periodic_values();
        if (variable.index >= values.size())
          throw std::out_of_range("symbolic periodic value index out of range");
        return Expr(values[variable.index]);
      }
      default:
        throw std::invalid_argument("extension variable cannot resolve as a base expression");
      }
    }
    case Kind::Selector: {
      switch (std::get<Selector>(node->value).kind) {
      case SelectorKind::FirstRow: return builder.is_first_row();
      case SelectorKind::LastRow: return builder.is_last_row();
      case SelectorKind::Transition: return builder.is_transition();
      }
      throw std::logic_error("unknown AIR selector");
    }
    case Kind::Add: {
      const auto &binary = std::get<Binary>(node->value);
      return resolve_node<Builder>(binary.left, builder) +
             resolve_node<Builder>(binary.right, builder);
    }
    case Kind::Sub: {
      const auto &binary = std::get<Binary>(node->value);
      return resolve_node<Builder>(binary.left, builder) -
             resolve_node<Builder>(binary.right, builder);
    }
    case Kind::Neg:
      return -resolve_node<Builder>(std::get<Unary>(node->value).value, builder);
    case Kind::Mul: {
      const auto &binary = std::get<Binary>(node->value);
      return resolve_node<Builder>(binary.left, builder) *
             resolve_node<Builder>(binary.right, builder);
    }
    }
    throw std::logic_error("unknown symbolic expression node");
  }

public:

  SymbolicExpression double_() const { return *this + *this; }
  SymbolicExpression square() const { return *this * *this; }
  SymbolicExpression bool_check() const { return *this * (*this - one()); }
  SymbolicExpression xor_(const SymbolicExpression &other) const {
    return *this + other - ((*this * other).double_());
  }
  SymbolicExpression xor3(const SymbolicExpression &b,
                          const SymbolicExpression &c) const {
    return xor_(b).xor_(c);
  }
  SymbolicExpression andn(const SymbolicExpression &other) const {
    return (one() - *this) * other;
  }

  friend SymbolicExpression operator+(const SymbolicExpression &left,
                                      const SymbolicExpression &right) {
    if (const auto a = left.constant(), b = right.constant(); a && b)
      return SymbolicExpression(*a + *b);
    if (left.is_zero())
      return right;
    if (right.is_zero())
      return left;
    return binary(Kind::Add, left, right,
                  std::max(left.degree_multiple(), right.degree_multiple()));
  }
  friend SymbolicExpression operator-(const SymbolicExpression &left,
                                      const SymbolicExpression &right) {
    if (const auto a = left.constant(), b = right.constant(); a && b)
      return SymbolicExpression(*a - *b);
    if (right.is_zero())
      return left;
    if (left.is_zero())
      return -right;
    return binary(Kind::Sub, left, right,
                  std::max(left.degree_multiple(), right.degree_multiple()));
  }
  friend SymbolicExpression operator-(const SymbolicExpression &value) {
    if (const auto constant = value.constant())
      return SymbolicExpression(-*constant);
    return SymbolicExpression(std::make_shared<Node>(Node{
        Kind::Neg, Unary{value.node_}, value.degree_multiple()}));
  }
  friend SymbolicExpression operator*(const SymbolicExpression &left,
                                      const SymbolicExpression &right) {
    if (const auto a = left.constant(), b = right.constant(); a && b)
      return SymbolicExpression(*a * *b);
    if (left.is_zero() || right.is_zero())
      return zero();
    if (left.is_one())
      return right;
    if (right.is_one())
      return left;
    return binary(Kind::Mul, left, right,
                  left.degree_multiple() + right.degree_multiple());
  }

  SymbolicExpression &operator+=(const SymbolicExpression &rhs) {
    return *this = *this + rhs;
  }
  SymbolicExpression &operator-=(const SymbolicExpression &rhs) {
    return *this = *this - rhs;
  }
  SymbolicExpression &operator*=(const SymbolicExpression &rhs) {
    return *this = *this * rhs;
  }

private:
  explicit SymbolicExpression(NodePtr node) : node_(std::move(node)) {}

  bool is_zero() const {
    const auto value = constant();
    return value && *value == p3_field::zero<F>();
  }
  bool is_one() const {
    const auto value = constant();
    return value && *value == p3_field::one<F>();
  }
  static SymbolicExpression binary(Kind kind,
                                   const SymbolicExpression &left,
                                   const SymbolicExpression &right,
                                   std::size_t degree) {
    return SymbolicExpression(std::make_shared<Node>(
        Node{kind, Binary{left.node_, right.node_}, degree}));
  }

  NodePtr node_;
};

template <p3_field::Field F>
SymbolicExpression<F> operator+(SymbolicVariable<F> left,
                                SymbolicVariable<F> right) {
  return SymbolicExpression<F>(left) + SymbolicExpression<F>(right);
}
template <p3_field::Field F>
SymbolicExpression<F> operator-(SymbolicVariable<F> left,
                                SymbolicVariable<F> right) {
  return SymbolicExpression<F>(left) - SymbolicExpression<F>(right);
}
template <p3_field::Field F>
SymbolicExpression<F> operator*(SymbolicVariable<F> left,
                                SymbolicVariable<F> right) {
  return SymbolicExpression<F>(left) * SymbolicExpression<F>(right);
}
template <p3_field::Field F>
SymbolicExpression<F> operator-(SymbolicVariable<F> value) {
  return -SymbolicExpression<F>(value);
}
template <p3_field::Field F>
SymbolicExpression<F> operator+(SymbolicVariable<F> left,
                                SymbolicExpression<F> right) {
  return SymbolicExpression<F>(left) + right;
}
template <p3_field::Field F>
SymbolicExpression<F> operator+(SymbolicExpression<F> left,
                                SymbolicVariable<F> right) {
  return left + SymbolicExpression<F>(right);
}
template <p3_field::Field F>
SymbolicExpression<F> operator-(SymbolicVariable<F> left,
                                SymbolicExpression<F> right) {
  return SymbolicExpression<F>(left) - right;
}
template <p3_field::Field F>
SymbolicExpression<F> operator-(SymbolicExpression<F> left,
                                SymbolicVariable<F> right) {
  return left - SymbolicExpression<F>(right);
}
template <p3_field::Field F>
SymbolicExpression<F> operator*(SymbolicVariable<F> left,
                                SymbolicExpression<F> right) {
  return SymbolicExpression<F>(left) * right;
}
template <p3_field::Field F>
SymbolicExpression<F> operator*(SymbolicExpression<F> left,
                                SymbolicVariable<F> right) {
  return left * SymbolicExpression<F>(right);
}

} // namespace p3_air
