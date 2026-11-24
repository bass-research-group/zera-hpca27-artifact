#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_symmetric.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

using p3_baby_bear::BabyBear;
using namespace p3_symmetric;

namespace {

template <class T> struct CollectingHasher {
  template <std::ranges::input_range R>
    requires std::convertible_to<std::ranges::range_reference_t<R>, T>
  std::vector<T> hash_iter(R &&input) const {
    std::vector<T> result;
    for (auto &&item : input)
      result.push_back(static_cast<T>(item));
    return result;
  }
};

struct WrongOutputHasher {
  int hash_iter(std::span<const int>) const { return 0; }
};

struct MissingHasher {};

template <std::size_t Chunk> struct PositionalHasher {
  template <std::ranges::input_range R>
    requires std::convertible_to<std::ranges::range_reference_t<R>,
                                 std::uint64_t>
  std::array<std::uint64_t, Chunk> hash_iter(R &&input) const {
    std::array<std::uint64_t, Chunk> result{};
    std::size_t index = 0;
    for (auto &&word : input) {
      result[index % Chunk] =
          result[index % Chunk] * 100 + static_cast<std::uint64_t>(word);
      ++index;
    }
    return result;
  }
};

struct GoodCompressor {
  std::array<int, 2> compress(
      std::array<std::array<int, 2>, 2> input) const {
    return {input[0][0] + input[1][0], input[0][1] + input[1][1]};
  }
};

struct WrongCompressor {
  int compress(std::array<std::array<int, 2>, 2>) const { return 0; }
};

using IntDigest = std::vector<int>;
static_assert(CryptographicHasher<CollectingHasher<int>, int, IntDigest>);
static_assert(!CryptographicHasher<WrongOutputHasher, int, IntDigest>);
static_assert(!CryptographicHasher<MissingHasher, int, IntDigest>);
static_assert(PseudoCompressionFunction<GoodCompressor, std::array<int, 2>,
                                        2>);
static_assert(CompressionFunction<GoodCompressor, std::array<int, 2>, 2>);
static_assert(!PseudoCompressionFunction<WrongCompressor, std::array<int, 2>,
                                         2>);
static_assert(CompressionFunction<
              CompressionFunctionFromHasher<PositionalHasher<2>, 2, 2>,
              std::array<std::uint64_t, 2>, 2>);

struct OtherFieldTag {};
using TaggedHash = Hash<BabyBear, std::uint8_t, 4>;
using OtherTaggedHash = Hash<OtherFieldTag, std::uint8_t, 4>;
static_assert(!std::same_as<TaggedHash, OtherTaggedHash>);
static_assert(sizeof(TaggedHash) == sizeof(std::array<std::uint8_t, 4>));

} // namespace

TEST_CASE("hasher helpers preserve item and slice concatenation order") {
  const CollectingHasher<int> hasher;
  const std::array<int, 4> values{1, 2, 3, 4};
  REQUIRE(hash_slice(hasher, values) == std::vector{1, 2, 3, 4});
  REQUIRE(hash_item(hasher, 7) == std::vector{7});

  const std::array<int, 2> first{1, 2};
  const std::array<int, 3> second{3, 4, 5};
  const std::array<std::span<const int>, 2> slices{first, second};
  REQUIRE(hash_iter_slices(hasher, slices) == std::vector{1, 2, 3, 4, 5});

  const std::array<std::span<const int>, 0> no_slices{};
  REQUIRE(hash_iter_slices(hasher, no_slices).empty());
  const std::array<int, 0> no_items{};
  REQUIRE(hash_slice(hasher, no_items).empty());
}

TEST_CASE("Hash wraps a field-tagged digest and supports owned extraction") {
  TaggedHash hash(std::array<std::uint8_t, 4>{1, 2, 3, 4});
  REQUIRE(hash == std::array<std::uint8_t, 4>{1, 2, 3, 4});
  REQUIRE(std::array<std::uint8_t, 4>{1, 2, 3, 4} == hash);

  hash.digest()[1] = 9;
  for (auto &word : hash)
    ++word;
  REQUIRE(hash.digest() == std::array<std::uint8_t, 4>{2, 10, 4, 5});

  const TaggedHash copy = hash;
  REQUIRE(std::ranges::equal(copy, hash));
  auto digest = std::move(hash).into_digest();
  REQUIRE(digest == std::array<std::uint8_t, 4>{2, 10, 4, 5});
}

TEST_CASE("MerkleCap validates powers of two and exposes checked roots") {
  using Digest = std::array<std::uint8_t, 4>;
  using Cap = MerkleCap<BabyBear, Digest>;

  Cap one(std::vector<Digest>{{1, 2, 3, 4}});
  REQUIRE(one.num_roots() == 1);
  REQUIRE(one.height() == 0);
  REQUIRE(one.roots()[0] == Digest{1, 2, 3, 4});

  Cap two(std::vector<Digest>(2, Digest{5, 6, 7, 8}));
  REQUIRE(two.num_roots() == 2);
  REQUIRE(two.height() == 1);
  REQUIRE(std::ranges::distance(two) == 2);

  Cap eight(std::vector<Digest>(8, Digest{9, 10, 11, 12}));
  REQUIRE(eight.num_roots() == 8);
  REQUIRE(eight.height() == 3);
  REQUIRE_THROWS_AS(eight[8], std::out_of_range);

  Cap from_hash(TaggedHash(Digest{13, 14, 15, 16}));
  REQUIRE(from_hash.num_roots() == 1);
  REQUIRE(from_hash[0] == Digest{13, 14, 15, 16});
  auto roots = std::move(from_hash).into_roots();
  REQUIRE(roots == std::vector<Digest>{{13, 14, 15, 16}});

  REQUIRE_THROWS_AS(Cap(std::vector<Digest>{}), std::invalid_argument);
  REQUIRE_THROWS_AS(Cap(std::vector<Digest>(3)), std::invalid_argument);
}

TEST_CASE("CompressionFunctionFromHasher concatenates children in array order") {
  using Compressor =
      CompressionFunctionFromHasher<PositionalHasher<4>, 2, 4>;
  const Compressor compressor(PositionalHasher<4>{});
  const std::array<std::array<std::uint64_t, 4>, 2> input{
      std::array<std::uint64_t, 4>{1, 2, 3, 4},
      std::array<std::uint64_t, 4>{5, 6, 7, 8}};
  REQUIRE(compressor.compress(input) ==
          std::array<std::uint64_t, 4>{105, 206, 307, 408});
}

TEST_CASE("SerializingHasher streams canonical BabyBear bytes") {
  const SerializingHasher hasher(CollectingHasher<std::uint8_t>{});

  const std::array values{BabyBear::zero(), BabyBear::from_u32(1),
                          BabyBear::from_u32(0x34167c58),
                          BabyBear::from_u32(BabyBear::PRIME - 1)};
  const std::vector<std::uint8_t> expected{
      0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
      0x58, 0x7c, 0x16, 0x34, 0x00, 0x00, 0x00, 0x78};
  REQUIRE(hash_slice(hasher, values) == expected);
  REQUIRE(hash_item(hasher, BabyBear::from_u32(0x01020304)) ==
          std::vector<std::uint8_t>{0x04, 0x03, 0x02, 0x01});

  const std::array<BabyBear, 2> first{values[0], values[1]};
  const std::array<BabyBear, 2> second{values[2], values[3]};
  const std::array<std::span<const BabyBear>, 2> slices{first, second};
  REQUIRE(hash_iter_slices(hasher, slices) == expected);

  const std::array<BabyBear, 0> empty{};
  REQUIRE(hash_slice(hasher, empty).empty());
}
