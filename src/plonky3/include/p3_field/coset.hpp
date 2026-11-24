#pragma once

#include "field.hpp"
#include <limits>

namespace p3_field {

template <TwoAdicField F> class TwoAdicMultiplicativeCoset {
 public:
  using value_type = F;
  static std::optional<TwoAdicMultiplicativeCoset> new_(F shift, std::size_t log_size) {
    if (shift == zero<F>() || log_size > field_traits<F>::TWO_ADICITY ||
        log_size >= std::numeric_limits<std::size_t>::digits) return std::nullopt;
    return TwoAdicMultiplicativeCoset(shift, log_size);
  }
  F subgroup_generator() const { return F::two_adic_generator(log_size_); }
  constexpr F shift() const { return shift_; }
  constexpr F shift_inverse() const { return shift_inverse_; }
  constexpr std::size_t log_size() const { return log_size_; }
  constexpr std::size_t size() const { return std::size_t{1} << log_size_; }
  std::optional<TwoAdicMultiplicativeCoset> shrink_coset(std::size_t log_scale_factor) const {
    if (log_scale_factor > log_size_) return std::nullopt;
    return TwoAdicMultiplicativeCoset(shift_, log_size_ - log_scale_factor);
  }
  std::optional<TwoAdicMultiplicativeCoset> exp_power_of_2(std::size_t log_scale_factor) const {
    if (log_scale_factor > log_size_) return std::nullopt;
    return TwoAdicMultiplicativeCoset(p3_field::exp_power_of_2(shift_, log_scale_factor),
                                     log_size_ - log_scale_factor);
  }
  TwoAdicMultiplicativeCoset shift_by(F scale) const {
    if (scale == zero<F>()) throw std::invalid_argument("coset shift cannot be zero");
    return TwoAdicMultiplicativeCoset(shift_ * scale, log_size_);
  }
  TwoAdicMultiplicativeCoset set_shift(F shift) const {
    if (shift == zero<F>()) throw std::invalid_argument("coset shift cannot be zero");
    return TwoAdicMultiplicativeCoset(shift, log_size_);
  }
  bool contains(F element) const {
    F shift = shift_, candidate = element;
    for (std::size_t i = 0; i < log_size_; ++i) {
      if (candidate == shift) return true;
      candidate *= candidate; shift *= shift;
    }
    return candidate == shift;
  }
  F element(std::size_t index) const { return shift_ * subgroup_generator().pow(index & (size() - 1)); }
  std::vector<F> elements() const {
    std::vector<F> result;
    result.reserve(size());
    F current = shift_, generator = subgroup_generator();
    for (std::size_t i = 0; i < size(); ++i) { result.push_back(current); current *= generator; }
    return result;
  }
  auto begin() const { cache_ = elements(); return cache_.begin(); }
  auto end() const { return cache_.end(); }
 private:
  TwoAdicMultiplicativeCoset(F shift, std::size_t log_size)
      : shift_(shift), shift_inverse_(shift.inverse()), log_size_(log_size) {}
  F shift_, shift_inverse_;
  std::size_t log_size_;
  mutable std::vector<F> cache_;
};

}  // namespace p3_field
