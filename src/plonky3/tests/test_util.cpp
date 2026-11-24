#include "catch_amalgamated.hpp"
#include "p3_field/helpers.hpp"
#include "p3_util.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

using namespace p3_util;

static_assert(log2_ceil_usize(0) == 0);
static_assert(log2_ceil_usize(1) == 0);
static_assert(log2_ceil_usize(3) == 2);
static_assert(log2_floor_usize(0) == 0);
static_assert(log2_floor_usize(7) == 2);
static_assert(log2_ceil_u64(std::numeric_limits<std::uint64_t>::max()) == 64);
static_assert(checked_pow2(0) == 1);
static_assert(indices_arr<0>().empty());
static_assert(indices_arr<5>() == std::array<std::size_t, 5>{0, 1, 2, 3, 4});

TEST_CASE("integer utilities preserve boundary behavior") {
  constexpr auto bits = std::numeric_limits<std::size_t>::digits;
  REQUIRE(log2_ceil_usize(std::size_t{1} << (bits - 1)) == bits - 1);
  REQUIRE(log2_ceil_usize((std::size_t{1} << (bits - 1)) + 1) == bits);
  REQUIRE(log2_floor_usize(std::numeric_limits<std::size_t>::max()) == bits - 1);
  REQUIRE(checked_pow2(bits - 1) == (std::size_t{1} << (bits - 1)));
  REQUIRE_FALSE(checked_pow2(bits));
  REQUIRE(checked_log_size_sum(10, 2) ==
          std::pair<std::size_t, std::size_t>{12, 4096});
  REQUIRE_FALSE(checked_log_size_sum(bits - 1, 1));
  REQUIRE_FALSE(checked_log_size_sum(std::numeric_limits<std::size_t>::max(), 1));

  REQUIRE(p3_field::log2_strict_usize(8) == 3);
  REQUIRE_FALSE(p3_field::log2_strict_usize(0));
  REQUIRE_FALSE(p3_field::log2_strict_usize(6));
}

TEST_CASE("chunk application emits full chunks then one remainder") {
  const std::vector<std::uint8_t> input{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<std::vector<std::uint8_t>> chunks;
  apply_to_chunks<4>(input, [&](std::span<const std::uint8_t> chunk) {
    chunks.emplace_back(chunk.begin(), chunk.end());
  });
  REQUIRE(chunks == std::vector<std::vector<std::uint8_t>>{
                        {0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9}});

  chunks.clear();
  apply_to_chunks<5>(input, [&](auto chunk) {
    chunks.emplace_back(chunk.begin(), chunk.end());
  });
  REQUIRE(chunks.size() == 2);
  REQUIRE(chunks[1] == std::vector<std::uint8_t>{5, 6, 7, 8, 9});

  chunks.clear();
  apply_to_chunks<20>(input, [&](auto chunk) {
    chunks.emplace_back(chunk.begin(), chunk.end());
  });
  REQUIRE(chunks == std::vector<std::vector<std::uint8_t>>{input});

  chunks.clear();
  apply_to_chunks<4>(std::vector<std::uint8_t>{}, [&](auto chunk) {
    chunks.emplace_back(chunk.begin(), chunk.end());
  });
  apply_to_chunks<0>(input, [&](auto chunk) {
    chunks.emplace_back(chunk.begin(), chunk.end());
  });
  REQUIRE(chunks.empty());

  std::vector<std::uint8_t> large(10003);
  std::iota(large.begin(), large.end(), std::uint8_t{0});
  std::size_t total = 0;
  std::size_t calls = 0;
  apply_to_chunks<257>(large, [&](auto chunk) {
    total += chunk.size();
    ++calls;
  });
  REQUIRE(total == large.size());
  REQUIRE(calls == 39);
}

TEST_CASE("bit reversal and bounded chunks handle edge cases") {
  constexpr auto bits = std::numeric_limits<std::size_t>::digits;
  REQUIRE(reverse_bits_len(1, bits) == (std::size_t{1} << (bits - 1)));
  REQUIRE(reverse_bits_len(std::size_t{1} << (bits - 1), bits) == 1);
  REQUIRE(reverse_bits(0b011, 8) == 0b110);
  REQUIRE_THROWS_AS(reverse_bits_len(0, bits + 1), std::invalid_argument);
  REQUIRE_THROWS_AS(reverse_bits(0, 3), std::invalid_argument);

  std::vector<int> empty;
  reverse_slice_index_bits<int>(empty);
  std::vector<int> values{0, 1, 2, 3, 4, 5, 6, 7};
  reverse_slice_index_bits<int>(values);
  REQUIRE(values == std::vector<int>{0, 4, 2, 6, 1, 5, 3, 7});
  reverse_slice_index_bits<int>(values);
  REQUIRE(values == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});

  std::vector<std::uint32_t> large(std::size_t{1} << 15);
  std::iota(large.begin(), large.end(), std::uint32_t{0});
  reverse_slice_index_bits<std::uint32_t>(large);
  for (std::size_t i = 0; i < large.size(); ++i)
    REQUIRE(large[i] == reverse_bits_len(i, 15));
  reverse_slice_index_bits<std::uint32_t>(large);
  for (std::size_t i = 0; i < large.size(); ++i)
    REQUIRE(large[i] == i);

  std::vector<int> invalid{1, 2, 3};
  REQUIRE_THROWS_AS(reverse_slice_index_bits<int>(invalid), std::invalid_argument);
  REQUIRE_THROWS_AS(bounded_chunks<int>(values, 0), std::invalid_argument);
  REQUIRE(bounded_chunks<int>(values, 3).size() == 3);
}

TEST_CASE("LinearMap preserves insertion order and lazily inserts") {
  auto map = LinearMap<std::string, int>::with_capacity(8);
  REQUIRE(map.capacity() >= 8);
  REQUIRE_FALSE(map.insert("first", 1));
  REQUIRE_FALSE(map.insert("second", 2));
  const auto replaced = map.insert("first", 10);
  REQUIRE(replaced == 1);
  REQUIRE(map.size() == 2);
  REQUIRE(map.begin()->first == "first");
  REQUIRE(map.begin()->second == 10);

  REQUIRE(map.get("first") != nullptr);
  *map.get("first") = 11;
  REQUIRE(map.at("first") == 11);
  REQUIRE(map.get("missing") == nullptr);
  REQUIRE_THROWS_AS(map.at("missing"), std::out_of_range);

  bool called = false;
  REQUIRE(map.get_or_insert_with("first", [&] {
            called = true;
            return 99;
          }) == 11);
  REQUIRE_FALSE(called);
  REQUIRE(map.get_or_insert_with("third", [&] {
            called = true;
            return 3;
          }) == 3);
  REQUIRE(called);

  std::vector<std::string> keys;
  for (const auto &key : map.keys())
    keys.push_back(key);
  REQUIRE(keys == std::vector<std::string>{"first", "second", "third"});
  std::vector<int> values;
  for (const int value : std::as_const(map).values())
    values.push_back(value);
  REQUIRE(values == std::vector<int>{11, 2, 3});
}

TEST_CASE("zip_eq validates sizes and preserves references") {
  std::vector<int> a{1, 2, 3};
  std::array<int, 3> b{10, 20, 30};
  auto result = zip_eq(a, b, std::string("length mismatch"));
  REQUIRE(result.has_value());
  REQUIRE(result->size() == 3);
  for (auto [left, right] : *result) {
    left += right;
    right = -right;
  }
  REQUIRE(a == std::vector<int>{11, 22, 33});
  REQUIRE(b == std::array<int, 3>{-10, -20, -30});

  std::vector<int> empty_a;
  std::vector<int> empty_b;
  auto empty = zip_eq(empty_a, empty_b, 7);
  REQUIRE(empty.has_value());
  REQUIRE(empty->begin() == empty->end());

  auto mismatch = zip_eq(a, empty_b, std::string("wrong size"));
  REQUIRE_FALSE(mismatch.has_value());
  REQUIRE(mismatch.error() == "wrong size");
}
