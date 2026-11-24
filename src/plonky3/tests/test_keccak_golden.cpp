#include "catch_amalgamated.hpp"
#include "p3_keccak.hpp"
#include "p3_symmetric.hpp"

#include <array>
#include <cstdint>

TEST_CASE("Keccak padding-free sponge matches Rust-exported vector") {
  const p3_symmetric::PaddingFreeSponge<
      p3_keccak::KeccakF, 25, 17, 4>
      sponge(p3_keccak::KeccakF{});
  std::array<std::uint64_t, 18> input{};
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = static_cast<std::uint64_t>(i + 1);

  REQUIRE(sponge.hash_iter(input) ==
          std::array<std::uint64_t, 4>{
              9140074690536502880ULL,
              13365647215884694834ULL,
              9597404187338479822ULL,
              673133681217311964ULL});
}
