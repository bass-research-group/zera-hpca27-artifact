#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_symmetric.hpp"

#include <array>
#include <concepts>
#include <cstdint>
#include <ranges>
#include <vector>

using p3_baby_bear::BabyBear;
using p3_symmetric::SerializingHasher;

namespace {

struct CollectingU64Hasher {
  template <std::ranges::input_range R>
    requires std::convertible_to<std::ranges::range_reference_t<R>,
                                 std::uint64_t>
  std::vector<std::uint64_t> hash_iter(R &&input) const {
    std::vector<std::uint64_t> result;
    for (auto &&item : input)
      result.push_back(static_cast<std::uint64_t>(item));
    return result;
  }
};

} // namespace

TEST_CASE("SerializingHasher streams canonical BabyBear u64 words") {
  const SerializingHasher<CollectingU64Hasher, std::uint64_t> hasher(
      CollectingU64Hasher{});
  const std::array values{BabyBear::zero(), BabyBear::from_u32(1),
                          BabyBear::from_u32(0x34167c58),
                          BabyBear::from_u32(BabyBear::PRIME - 1)};
  REQUIRE(hasher.hash_iter(values) ==
          std::vector<std::uint64_t>{0, 1, 0x34167c58,
                                     BabyBear::PRIME - 1});
}
