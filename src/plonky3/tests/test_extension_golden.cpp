#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"

#include <array>
#include <cstdint>
#include <random>

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;

TEST_CASE("quartic multiplication matches the canonical coefficient vector") {
  const Challenge a(std::array{BabyBear::from_u32(1), BabyBear::from_u32(2),
                               BabyBear::from_u32(3), BabyBear::from_u32(4)});
  const Challenge b(std::array{BabyBear::from_u32(5), BabyBear::from_u32(6),
                               BabyBear::from_u32(7), BabyBear::from_u32(8)});
  const Challenge expected(std::array{BabyBear::from_u32(676), BabyBear::from_u32(588),
                                      BabyBear::from_u32(386), BabyBear::from_u32(60)});
  REQUIRE(a * b == expected);
}

TEST_CASE("quartic inversion holds on a deterministic random sample") {
  std::mt19937 rng(0x45585434);
  for (std::size_t sample = 0; sample < 500; ++sample) {
    std::array<BabyBear, 4> coefficients{};
    for (auto &coefficient : coefficients)
      coefficient = BabyBear::from_u32(static_cast<std::uint32_t>(rng()));
    const Challenge value(coefficients);
    if (value != Challenge::zero()) REQUIRE(value * value.inverse() == Challenge::one());
  }
}
