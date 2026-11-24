#pragma once

#include "field.hpp"
#include <algorithm>
#include <array>
#include <span>

namespace p3_field {

template <class F, std::size_t D> struct binomial_extension_traits;

template <Field F, std::size_t D> class BinomialExtensionField {
  static_assert(D > 1);
 public:
  using BaseField = F;
  static constexpr std::size_t DEGREE = D;
  constexpr BinomialExtensionField() = default;
  constexpr explicit BinomialExtensionField(std::array<F, D> coefficients) : value_(coefficients) {}
  constexpr BinomialExtensionField(F value) { value_[0] = value; }
  static constexpr BinomialExtensionField from_base(F value) { return BinomialExtensionField(value); }
  static constexpr BinomialExtensionField basis(std::size_t index) {
    if (index >= D) throw std::out_of_range("extension basis index out of range");
    std::array<F, D> result{};
    result[index] = p3_field::one<F>();
    return BinomialExtensionField(result);
  }
  constexpr const std::array<F, D> &as_basis_coefficients() const { return value_; }
  constexpr std::array<F, D> &as_basis_coefficients() { return value_; }
  constexpr const F &operator[](std::size_t i) const { return value_.at(i); }
  constexpr F &operator[](std::size_t i) { return value_.at(i); }
  constexpr bool is_in_basefield() const {
    for (std::size_t i = 1; i < D; ++i) if (value_[i] != p3_field::zero<F>()) return false;
    return true;
  }
  constexpr std::optional<F> as_base() const {
    return is_in_basefield() ? std::optional(value_[0]) : std::nullopt;
  }
  static constexpr BinomialExtensionField zero() { return {}; }
  static constexpr BinomialExtensionField one() { return from_base(p3_field::one<F>()); }
  static constexpr BinomialExtensionField two() { return from_base(p3_field::two<F>()); }
  static constexpr BinomialExtensionField neg_one() { return from_base(p3_field::neg_one<F>()); }
  static constexpr BinomialExtensionField generator() {
    return BinomialExtensionField(binomial_extension_traits<F, D>::EXT_GENERATOR);
  }
  constexpr BinomialExtensionField pow(std::uint64_t exponent) const {
    auto product = one(), current = *this;
    while (exponent != 0) {
      if ((exponent & 1) != 0) product *= current;
      current = current.square(); exponent >>= 1;
    }
    return product;
  }
  constexpr BinomialExtensionField square() const { return *this * *this; }
  constexpr BinomialExtensionField cube() const { return square() * *this; }
  constexpr BinomialExtensionField frobenius() const {
    BinomialExtensionField result;
    F power = p3_field::one<F>();
    for (std::size_t i = 0; i < D; ++i) {
      result.value_[i] = value_[i] * power;
      power *= binomial_extension_traits<F, D>::DTH_ROOT;
    }
    return result;
  }
  constexpr std::optional<BinomialExtensionField> try_inverse() const {
    if (*this == zero()) return std::nullopt;
    auto prod_conj = frobenius();
    for (std::size_t i = 2; i < D; ++i) prod_conj = (prod_conj * *this).frobenius();
    const auto norm = (*this * prod_conj).value_[0];
    auto norm_inverse = norm.try_inverse();
    if (!norm_inverse) return std::nullopt;
    return prod_conj * *norm_inverse;
  }
  constexpr BinomialExtensionField inverse() const {
    auto result = try_inverse();
    if (!result) throw std::domain_error("cannot invert zero");
    return *result;
  }
  static constexpr BinomialExtensionField two_adic_generator(std::size_t bits) {
    if (bits > binomial_extension_traits<F, D>::TWO_ADICITY)
      throw std::invalid_argument("two-adic order is unavailable");
    if (bits <= field_traits<F>::TWO_ADICITY) return from_base(F::two_adic_generator(bits));
    return binomial_extension_traits<F, D>::TWO_ADIC_GENERATORS[
        bits - field_traits<F>::TWO_ADICITY - 1];
  }
  friend constexpr bool operator==(const BinomialExtensionField &, const BinomialExtensionField &) = default;
  friend constexpr BinomialExtensionField operator+(BinomialExtensionField a,
                                                     const BinomialExtensionField &b) {
    for (std::size_t i = 0; i < D; ++i) a.value_[i] += b.value_[i];
    return a;
  }
  friend constexpr BinomialExtensionField operator-(BinomialExtensionField a,
                                                     const BinomialExtensionField &b) {
    for (std::size_t i = 0; i < D; ++i) a.value_[i] -= b.value_[i];
    return a;
  }
  friend constexpr BinomialExtensionField operator-(BinomialExtensionField a) {
    for (F &x : a.value_) x = -x;
    return a;
  }
  friend constexpr BinomialExtensionField operator*(const BinomialExtensionField &a,
                                                     const BinomialExtensionField &b) {
    std::array<F, 2 * D - 1> product{};
    for (std::size_t i = 0; i < D; ++i)
      for (std::size_t j = 0; j < D; ++j) product[i + j] += a.value_[i] * b.value_[j];
    for (std::size_t i = 2 * D - 2; i >= D; --i)
      product[i - D] += product[i] * binomial_extension_traits<F, D>::W;
    std::array<F, D> result{};
    std::copy_n(product.begin(), D, result.begin());
    return BinomialExtensionField(result);
  }
  friend constexpr BinomialExtensionField operator/(BinomialExtensionField a,
                                                     const BinomialExtensionField &b) {
    return a * b.inverse();
  }
  friend constexpr BinomialExtensionField operator+(BinomialExtensionField a, F b) { a.value_[0] += b; return a; }
  friend constexpr BinomialExtensionField operator+(F a, BinomialExtensionField b) { return b + a; }
  friend constexpr BinomialExtensionField operator-(BinomialExtensionField a, F b) { a.value_[0] -= b; return a; }
  friend constexpr BinomialExtensionField operator-(F a, BinomialExtensionField b) { return from_base(a) - b; }
  friend constexpr BinomialExtensionField operator*(BinomialExtensionField a, F b) {
    for (F &x : a.value_) x *= b;
    return a;
  }
  friend constexpr BinomialExtensionField operator*(F a, BinomialExtensionField b) { return b * a; }
  friend constexpr BinomialExtensionField operator/(BinomialExtensionField a, F b) { return a * b.inverse(); }
  constexpr BinomialExtensionField &operator+=(const BinomialExtensionField &b) { return *this = *this + b; }
  constexpr BinomialExtensionField &operator-=(const BinomialExtensionField &b) { return *this = *this - b; }
  constexpr BinomialExtensionField &operator*=(const BinomialExtensionField &b) { return *this = *this * b; }
  constexpr BinomialExtensionField &operator/=(const BinomialExtensionField &b) { return *this = *this / b; }
 private:
  std::array<F, D> value_{};
};

template <Field F, std::size_t D> struct field_traits<BinomialExtensionField<F, D>> {
  using E = BinomialExtensionField<F, D>;
  using PrimeSubfield = typename field_traits<F>::PrimeSubfield;
  inline static constexpr E ZERO = E::zero(), ONE = E::one(), TWO = E::two(), NEG_ONE = E::neg_one();
  inline static constexpr std::size_t DIMENSION = D;
  inline static constexpr std::size_t TWO_ADICITY = binomial_extension_traits<F, D>::TWO_ADICITY;
};

template <Field F, std::size_t D>
std::vector<F> flatten_to_base(std::span<const BinomialExtensionField<F, D>> values) {
  std::vector<F> result;
  result.reserve(values.size() * D);
  for (const auto &value : values) {
    const auto &coefficients = value.as_basis_coefficients();
    result.insert(result.end(), coefficients.begin(), coefficients.end());
  }
  return result;
}

template <Field F, std::size_t D>
std::vector<BinomialExtensionField<F, D>> reconstitute_from_base(std::span<const F> values) {
  if (values.size() % D != 0) throw std::invalid_argument("base vector length is not divisible by extension degree");
  std::vector<BinomialExtensionField<F, D>> result;
  result.reserve(values.size() / D);
  for (std::size_t offset = 0; offset < values.size(); offset += D) {
    std::array<F, D> coefficients{};
    std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(offset), D, coefficients.begin());
    result.emplace_back(coefficients);
  }
  return result;
}

template <Field F, std::size_t D>
using ExtField = BinomialExtensionField<F, D>;

}  // namespace p3_field
