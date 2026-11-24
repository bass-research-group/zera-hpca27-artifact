#pragma once

#include "p3_air.hpp"
#include "p3_keccak_air/columns.hpp"
#include "p3_keccak_air/constants.hpp"

#include <cstddef>

namespace p3_keccak_air {

class KeccakAir {
 public:
  static constexpr bool GPU_KECCAK_QUOTIENT = true;

  [[nodiscard]] constexpr std::size_t width() const {
    return NUM_KECCAK_COLS;
  }

  template <class Builder> void eval(Builder &builder) const {
    using Expr = typename Builder::Expr;
    using Var = typename Builder::Var;

    const auto main = builder.main();
    const KeccakColsView<const Var> local(main.current_slice());
    const KeccakColsView<const Var> next(main.next_slice());

    builder.when_first_row().assert_one(local.step_flags()[0]);
    for (std::size_t round = 1; round < NUM_ROUNDS; ++round)
      builder.when_first_row().assert_zero(Expr(local.step_flags()[round]));
    for (std::size_t round = 0; round < NUM_ROUNDS; ++round)
      builder.when_transition().assert_zero(
          Expr(local.step_flags()[round]) -
          Expr(next.step_flags()[(round + 1) % NUM_ROUNDS]));

    const Expr first_step(local.step_flags()[0]);
    const Expr final_step(local.step_flags()[NUM_ROUNDS_MIN_1]);
    const Expr not_final_step = one<Expr>() - final_step;
    const Expr transition_and_not_final =
        builder.is_transition() * not_final_step;

    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x)
        for (std::size_t limb = 0; limb < U64_LIMBS; ++limb) {
          builder.when(first_step).assert_zero(
              Expr(local.preimage(y, x, limb)) -
              Expr(local.a(y, x, limb)));
          builder.when(transition_and_not_final).assert_zero(
              Expr(local.preimage(y, x, limb)) -
              Expr(next.preimage(y, x, limb)));
        }

    builder.assert_bool(local.export_flag());
    builder.when(not_final_step).assert_zero(local.export_flag());

    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t bit = 0; bit < 64; ++bit) {
        builder.assert_bool(local.c(x, bit));
        const Expr expected = xor3(
            Expr(local.c(x, bit)), Expr(local.c((x + 4) % 5, bit)),
            Expr(local.c((x + 1) % 5, (bit + 63) % 64)));
        builder.assert_zero(Expr(local.c_prime(x, bit)) - expected);
      }

    for (std::size_t x = 0; x < 5; ++x) {
      for (std::size_t y = 0; y < 5; ++y) {
        for (std::size_t bit = 0; bit < 64; ++bit)
          builder.assert_bool(local.a_prime(y, x, bit));
        for (std::size_t limb = 0; limb < U64_LIMBS; ++limb) {
          Expr computed = zero<Expr>();
          for (std::size_t bit = (limb + 1) * BITS_PER_LIMB;
               bit-- > limb * BITS_PER_LIMB;) {
            const Expr c_xor_c_prime =
                xor2(Expr(local.c(x, bit)), Expr(local.c_prime(x, bit)));
            computed = computed + computed +
                       xor2(Expr(local.a_prime(y, x, bit)),
                            c_xor_c_prime);
          }
          builder.assert_zero(computed - Expr(local.a(y, x, limb)));
        }
      }
    }

    const Expr two_value = one<Expr>() + one<Expr>();
    const Expr four_value = two_value + two_value;
    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t bit = 0; bit < 64; ++bit) {
        Expr sum = zero<Expr>();
        for (std::size_t y = 0; y < 5; ++y)
          sum = sum + Expr(local.a_prime(y, x, bit));
        const Expr diff = sum - Expr(local.c_prime(x, bit));
        builder.assert_zero(diff * (diff - two_value) *
                            (diff - four_value));
      }

    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x)
        for (std::size_t limb = 0; limb < U64_LIMBS; ++limb) {
          Expr computed = zero<Expr>();
          for (std::size_t bit = (limb + 1) * BITS_PER_LIMB;
               bit-- > limb * BITS_PER_LIMB;) {
            const Expr chi = xor2(
                Expr(local.b(x, y, bit)),
                andn(Expr(local.b((x + 1) % 5, y, bit)),
                     Expr(local.b((x + 2) % 5, y, bit))));
            computed = computed + computed + chi;
          }
          builder.assert_zero(
              computed - Expr(local.a_prime_prime(y, x, limb)));
        }

    for (std::size_t bit = 0; bit < 64; ++bit)
      builder.assert_bool(local.a_prime_prime_0_0_bit(bit));
    for (std::size_t limb = 0; limb < U64_LIMBS; ++limb) {
      Expr computed = zero<Expr>();
      for (std::size_t bit = (limb + 1) * BITS_PER_LIMB;
           bit-- > limb * BITS_PER_LIMB;)
        computed = computed + computed +
                   Expr(local.a_prime_prime_0_0_bit(bit));
      builder.assert_zero(computed -
                          Expr(local.a_prime_prime(0, 0, limb)));
    }

    for (std::size_t limb = 0; limb < U64_LIMBS; ++limb) {
      Expr computed = zero<Expr>();
      for (std::size_t bit = (limb + 1) * BITS_PER_LIMB;
           bit-- > limb * BITS_PER_LIMB;) {
        Expr rc_bit = zero<Expr>();
        for (std::size_t round = 0; round < NUM_ROUNDS; ++round)
          if (RC_BITS[round][bit] != 0)
            rc_bit = rc_bit + Expr(local.step_flags()[round]);
        computed = computed + computed +
                   xor2(rc_bit, Expr(local.a_prime_prime_0_0_bit(bit)));
      }
      builder.assert_zero(
          computed - Expr(local.a_prime_prime_prime_0_0_limb(limb)));
    }

    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t x = 0; x < 5; ++x)
        for (std::size_t limb = 0; limb < U64_LIMBS; ++limb)
          builder.when(transition_and_not_final).assert_zero(
              Expr(local.a_prime_prime_prime(y, x, limb)) -
              Expr(next.a(y, x, limb)));
  }

 private:
  template <class Expr> static Expr zero() {
    if constexpr (p3_field::PrimeCharacteristicRing<Expr>)
      return p3_field::zero<Expr>();
    else
      return Expr::zero();
  }
  template <class Expr> static Expr one() {
    if constexpr (p3_field::PrimeCharacteristicRing<Expr>)
      return p3_field::one<Expr>();
    else
      return Expr::one();
  }
  template <class Expr> static Expr xor2(const Expr &left,
                                         const Expr &right) {
    return left + right - (left * right + left * right);
  }
  template <class Expr>
  static Expr xor3(const Expr &a, const Expr &b, const Expr &c) {
    return xor2(xor2(a, b), c);
  }
  template <class Expr> static Expr andn(const Expr &a, const Expr &b) {
    return (one<Expr>() - a) * b;
  }
};

} // namespace p3_keccak_air
