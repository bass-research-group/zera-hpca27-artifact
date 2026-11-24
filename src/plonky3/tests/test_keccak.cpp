#include "catch_amalgamated.hpp"
#include "p3_keccak.hpp"
#include "p3_symmetric.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

using namespace p3_keccak;
using namespace p3_symmetric;

namespace {

template <std::size_t N>
std::array<std::uint8_t, N> from_hex(std::string_view hex) {
  REQUIRE(hex.size() == 2 * N);
  std::array<std::uint8_t, N> result{};
  const auto nibble = [](char c) -> std::uint8_t {
    if (c >= '0' && c <= '9')
      return static_cast<std::uint8_t>(c - '0');
    return static_cast<std::uint8_t>(10 + c - 'a');
  };
  for (std::size_t i = 0; i < N; ++i)
    result[i] = static_cast<std::uint8_t>(
        (nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
  return result;
}

struct IncrementPermutation {
  template <class T, std::size_t N>
  void permute_mut(std::array<T, N> &state) const {
    for (T &value : state)
      ++value;
  }
};

} // namespace

TEST_CASE("shared Keccak-f matches the zero-state vector") {
  KeccakState state{};
  KeccakF{}.permute_mut(state);
  REQUIRE(state == KeccakState{
      0xf1258f7940e1dde7ULL, 0x84d5ccf933c0478aULL,
      0xd598261ea65aa9eeULL, 0xbd1547306f80494dULL,
      0x8b284e056253d057ULL, 0xff97a42d7f8e6fd4ULL,
      0x90fee5a0a44647c4ULL, 0x8c5bda0cd6192e76ULL,
      0xad30a6f71b19059cULL, 0x30935ab7d08ffc64ULL,
      0xeb5aa93f2317d635ULL, 0xa9a6e6260d712103ULL,
      0x81a57c16dbcf555fULL, 0x43b831cd0347c826ULL,
      0x01f22f1a11a5569fULL, 0x05e5635a21d9ae61ULL,
      0x64befef28cc970f2ULL, 0x613670957bc46611ULL,
      0xb87c5a554fd00ecbULL, 0x8c3ee88a1ccf32c8ULL,
      0x940c7922ae3a2614ULL, 0x1841f924a2c509e4ULL,
      0x16f53526e70465c2ULL, 0x75f644e97f30a13bULL,
      0xeaf1ff7b5ceca249ULL});
}

TEST_CASE("four-lane Keccak matches independent scalar permutations") {
  PackedKeccakState<4> packed{};
  std::array<KeccakState, 4> scalar{};
  for (std::size_t word = 0; word < 25; ++word)
    for (std::size_t lane = 0; lane < 4; ++lane) {
      const std::uint64_t value =
          0x9e3779b97f4a7c15ULL * (word + 1) + lane;
      packed[word][lane] = value;
      scalar[lane][word] = value;
    }
  KeccakF{}.permute_mut(packed);
  for (auto &state : scalar)
    KeccakF{}.permute_mut(state);
  for (std::size_t word = 0; word < 25; ++word)
    for (std::size_t lane = 0; lane < 4; ++lane)
      REQUIRE(packed[word][lane] == scalar[lane][word]);
}

TEST_CASE("Keccak-256 uses Keccak rather than SHA3 padding") {
  const Keccak256Hash hasher;
  const std::array<std::uint8_t, 0> empty{};
  REQUIRE(hasher.hash_iter(empty) == from_hex<32>(
      "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b"
      "7bfad8045d85a470"));

  constexpr std::string_view abc = "abc";
  REQUIRE(hasher.hash_iter(abc) == from_hex<32>(
      "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a03"
      "6ec44f58fa12d6c45"));
}

TEST_CASE("PaddingFreeSponge follows overwrite-mode block semantics") {
  const PaddingFreeSponge<IncrementPermutation, 5, 3, 2> sponge(
      IncrementPermutation{});
  const std::array<int, 0> empty{};
  REQUIRE(sponge.hash_iter(empty) == std::array{0, 0});
  REQUIRE(sponge.hash_iter(std::array{5, 6}) == std::array{6, 7});
  REQUIRE(sponge.hash_iter(std::array{5, 6, 7}) ==
          std::array{6, 7});
  REQUIRE(sponge.hash_iter(std::array{5, 6, 7, 8}) ==
          std::array{9, 8});
}
