#pragma once

#include "p3_challenger/hash_challenger.hpp"
#include "p3_field/field.hpp"
#include "p3_symmetric/hash.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_challenger {

template <class F>
concept SerializablePrimeField32 = p3_field::PrimeField32<F> &&
    requires(std::uint32_t value) {
      { F::from_canonical_checked(value) } -> std::same_as<std::optional<F>>;
    };

template <SerializablePrimeField32 F, class Inner>
  requires CanObserve<Inner, std::uint8_t> &&
      CanSample<Inner, std::uint8_t> && std::copy_constructible<Inner>
class SerializingChallenger32 {
 public:
  using field_type = F;
  using inner_type = Inner;

  explicit SerializingChallenger32(Inner inner) : inner_(std::move(inner)) {}

  template <class Hasher>
    requires std::same_as<Inner, HashChallenger<std::uint8_t, Hasher, 32>>
  static SerializingChallenger32 from_hasher(
      std::vector<std::uint8_t> initial_state, Hasher hasher) {
    return SerializingChallenger32(
        Inner(std::move(initial_state), std::move(hasher)));
  }

  void observe(const F &value) {
    const std::uint32_t canonical = value.as_canonical_u32();
    for (std::size_t i = 0; i < 4; ++i)
      inner_.observe(static_cast<std::uint8_t>(canonical >> (8U * i)));
  }

  template <std::size_t N>
  void observe(const p3_symmetric::Hash<F, std::uint8_t, N> &hash) {
    for (const std::uint8_t byte : hash)
      inner_.observe(byte);
  }

  template <std::size_t N>
  void observe(
      const p3_symmetric::MerkleCap<F, std::array<std::uint8_t, N>> &cap) {
    for (const auto &digest : cap.roots())
      for (const std::uint8_t byte : digest)
        inner_.observe(byte);
  }

  template <std::unsigned_integral Word, std::size_t N>
    requires(!std::same_as<Word, std::uint8_t>)
  void observe(
      const p3_symmetric::MerkleCap<F, std::array<Word, N>> &cap) {
    for (const auto &digest : cap.roots()) {
      for (const Word word : digest) {
        for (std::size_t i = 0; i < sizeof(Word); ++i) {
          inner_.observe(static_cast<std::uint8_t>(
              word >> (std::numeric_limits<std::uint8_t>::digits * i)));
        }
      }
    }
  }

  template <class A>
    requires p3_field::BasedVectorSpace<A, F>
  void observe_algebra_element(const A &value) {
    for (const F &coefficient : value.as_basis_coefficients())
      observe(coefficient);
  }

  template <class A>
    requires p3_field::BasedVectorSpace<A, F>
  void observe_algebra_slice(std::span<const A> values) {
    for (const A &value : values)
      observe_algebra_element(value);
  }

  template <class A>
    requires std::same_as<A, F> || p3_field::BasedVectorSpace<A, F>
  A sample() {
    if constexpr (std::same_as<A, F>) {
      return sample_base();
    } else {
      A result = p3_field::zero<A>();
      for (std::size_t i = 0;
           i < p3_field::field_traits<A>::DIMENSION; ++i)
        result += A::basis(i) * sample_base();
      return result;
    }
  }

  std::size_t sample_bits(std::size_t bits) {
    validate_bits(bits);
    const std::uint32_t random = sample_u32();
    const std::uint64_t mask = (std::uint64_t{1} << bits) - 1U;
    return static_cast<std::size_t>(random & mask);
  }

  std::size_t sample_uniform_bits(std::size_t bits) {
    return sample_bits(bits);
  }

  bool check_witness(std::size_t bits, F witness) {
    validate_bits(bits);
    if (bits == 0)
      return true;
    observe(witness);
    return sample_bits(bits) == 0;
  }

  F grind(std::size_t bits) {
    validate_bits(bits);
    if (bits == 0)
      return p3_field::zero<F>();

    const std::uint64_t order = p3_field::field_traits<F>::ORDER;
    for (std::uint64_t candidate = 0; candidate < order; ++candidate) {
      const auto witness = F::from_canonical_checked(
          static_cast<std::uint32_t>(candidate));
      if (!witness)
        throw std::logic_error("field rejected an in-range witness");
      auto trial = *this;
      if (trial.check_witness(bits, *witness)) {
        if (!check_witness(bits, *witness))
          throw std::logic_error("grinding result was not reproducible");
        return *witness;
      }
    }
    throw std::runtime_error("failed to find proof-of-work witness");
  }

  [[nodiscard]] decltype(auto) finalize() &&
    requires CanFinalizeDigest<Inner>
  {
    return std::move(inner_).finalize();
  }

  [[nodiscard]] Inner &inner() noexcept { return inner_; }
  [[nodiscard]] const Inner &inner() const noexcept { return inner_; }

 private:
  std::uint32_t sample_u32() {
    std::uint32_t result = 0;
    for (std::size_t i = 0; i < 4; ++i)
      result |= static_cast<std::uint32_t>(
                    inner_.template sample<std::uint8_t>())
                << (8U * i);
    return result;
  }

  F sample_base() {
    const std::uint64_t order = p3_field::field_traits<F>::ORDER;
    const unsigned log_order = std::bit_width(order - 1U);
    const std::uint64_t mask = (std::uint64_t{1} << log_order) - 1U;
    for (;;) {
      const std::uint32_t candidate =
          static_cast<std::uint32_t>(sample_u32() & mask);
      if (candidate < order) {
        const auto value = F::from_canonical_checked(candidate);
        if (!value)
          throw std::logic_error("field rejected an in-range challenge");
        return *value;
      }
    }
  }

  static void validate_bits(std::size_t bits) {
    if (bits >= std::numeric_limits<std::size_t>::digits ||
        bits >= std::numeric_limits<std::uint64_t>::digits)
      throw std::invalid_argument("requested bit count exceeds integer width");
    const std::uint64_t bound = std::uint64_t{1} << bits;
    if (bound >= p3_field::field_traits<F>::ORDER)
      throw std::invalid_argument(
          "requested bit count must fit within the field order");
  }

  Inner inner_;
};

} // namespace p3_challenger
