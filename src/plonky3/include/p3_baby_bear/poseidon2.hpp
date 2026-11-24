#pragma once

#include "p3_baby_bear/baby_bear.hpp"
#include "p3_poseidon2.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace p3_baby_bear {

inline constexpr std::size_t BABYBEAR_POSEIDON2_WIDTH = 16;
inline constexpr std::uint64_t BABYBEAR_S_BOX_DEGREE = 7;
inline constexpr std::size_t BABYBEAR_POSEIDON2_HALF_FULL_ROUNDS = 4;
inline constexpr std::size_t BABYBEAR_POSEIDON2_PARTIAL_ROUNDS_16 = 13;

inline constexpr std::array<BabyBear, 16>
    BABYBEAR_POSEIDON2_INTERNAL_DIAGONAL_16 = [] {
      const BabyBear two = BabyBear::two();
      const BabyBear inv2 = two.inverse();
      const BabyBear inv2_2 = inv2.square();
      const BabyBear inv2_3 = inv2_2 * inv2;
      const BabyBear inv2_4 = inv2_2.square();
      const BabyBear inv2_8 = inv2_4.square();
      const BabyBear inv2_27 = inv2.pow(27);
      return std::array<BabyBear, 16>{
          -two, BabyBear::one(), two, inv2,
          BabyBear::from_u32(3), BabyBear::from_u32(4), -inv2,
          -BabyBear::from_u32(3), -BabyBear::from_u32(4), inv2_8,
          inv2_2, inv2_3, inv2_27, -inv2_8, -inv2_4, -inv2_27};
    }();

struct GenericPoseidon2LinearLayersBabyBear {
  template <class R>
  static void external_linear_layer(std::array<R, 16> &state) {
    p3_poseidon2::mds_light_permutation(state);
  }

  template <class R>
  static void internal_linear_layer(std::array<R, 16> &state) {
    p3_poseidon2::internal_1_plus_diag(
        state, BABYBEAR_POSEIDON2_INTERNAL_DIAGONAL_16);
  }
};

} // namespace p3_baby_bear
