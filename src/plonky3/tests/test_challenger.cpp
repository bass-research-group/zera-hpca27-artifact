#include "p3_baby_bear.hpp"
#include "p3_challenger.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"

#include <catch_amalgamated.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using p3_challenger::HashChallenger;
using p3_sha256::Sha256;

struct SumLengthHasher {
  std::array<int, 2> hash_iter(std::span<const int> input) const {
    int sum = 0;
    for (const int value : input)
      sum += value;
    return {sum, static_cast<int>(input.size())};
  }
};

using ToyChallenger = HashChallenger<int, SumLengthHasher, 2>;
using ByteChallenger = HashChallenger<std::uint8_t, Sha256, 32>;
using Challenger =
    p3_challenger::SerializingChallenger32<BabyBear, ByteChallenger>;

static_assert(p3_challenger::CanObserve<ToyChallenger, int>);
static_assert(p3_challenger::CanSample<ToyChallenger, int>);
static_assert(p3_challenger::FieldChallenger<Challenger, BabyBear>);
static_assert(p3_challenger::GrindingChallenger<Challenger, BabyBear>);
static_assert(p3_challenger::CanSample<Challenger, Challenge>);
static_assert(p3_challenger::CanFinalizeDigest<Challenger>);

struct ScriptedBytes {
  std::vector<std::uint8_t> samples;
  std::size_t cursor = 0;
  std::vector<std::uint8_t> observations;

  void observe(const std::uint8_t &value) {
    observations.push_back(value);
  }

  template <class T>
    requires std::same_as<T, std::uint8_t>
  std::uint8_t sample() {
    if (cursor == samples.size())
      throw std::out_of_range("scripted challenger exhausted");
    return samples[cursor++];
  }
};

using ScriptedChallenger =
    p3_challenger::SerializingChallenger32<BabyBear, ScriptedBytes>;

TEST_CASE("hash challenger ports upstream buffer and sampling semantics",
          "[challenger]") {
  ToyChallenger challenger({1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                           SumLengthHasher{});
  CHECK(challenger.input_buffer() ==
        std::vector{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  CHECK(challenger.output_buffer().empty());

  CHECK(challenger.sample<int>() == 10);
  CHECK(challenger.input_buffer() == std::vector{55, 10});
  CHECK(challenger.output_buffer() == std::vector{55});
  CHECK(challenger.sample<int>() == 55);
  CHECK(challenger.output_buffer().empty());

  challenger.observe(11);
  CHECK(challenger.input_buffer() == std::vector{55, 10, 11});
  CHECK(challenger.sample<int>() == 3);
  CHECK(challenger.output_buffer() == std::vector{76});
}

TEST_CASE("hash challenger observations flatten proof objects in order",
          "[challenger]") {
  using TaggedHash = p3_symmetric::Hash<BabyBear, int, 3>;
  using Cap = p3_symmetric::MerkleCap<BabyBear, std::array<int, 2>>;
  ToyChallenger challenger({}, SumLengthHasher{});

  challenger.observe(TaggedHash(std::array{1, 2, 3}));
  challenger.observe(Cap(std::vector<std::array<int, 2>>{{4, 5}, {6, 7}}));
  challenger.observe(std::vector<std::vector<int>>{{8, 9}, {10}});
  CHECK(challenger.input_buffer() ==
        std::vector{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  CHECK(challenger.sample<int>() == 10);
  CHECK(challenger.sample<int>() == 55);
}

TEST_CASE("every observation invalidates buffered hash output",
          "[challenger]") {
  ToyChallenger challenger({1, 2}, SumLengthHasher{});
  CHECK(challenger.sample<int>() == 2);
  REQUIRE(challenger.output_buffer() == std::vector{3});

  challenger.observe(std::array<int, 0>{});
  CHECK(challenger.output_buffer().empty());
  CHECK(challenger.input_buffer() == std::vector{3, 2});
  CHECK(challenger.sample<int>() == 2);
  CHECK(challenger.output_buffer() == std::vector{5});
}

TEST_CASE("hash challenger finalization tracks hash-triggering samples",
          "[challenger]") {
  const auto digest_after = [](std::size_t samples) {
    ToyChallenger challenger({1, 2}, SumLengthHasher{});
    challenger.observe(42);
    for (std::size_t i = 0; i < samples; ++i)
      static_cast<void>(challenger.sample<int>());
    return std::move(challenger).finalize();
  };

  CHECK(digest_after(0) != digest_after(1));
  CHECK(digest_after(1) == digest_after(2));
  CHECK(digest_after(2) != digest_after(3));
  CHECK(digest_after(3) == digest_after(4));
}

TEST_CASE("serializing challenger observes canonical field bytes",
          "[challenger]") {
  ScriptedChallenger challenger(ScriptedBytes{});
  challenger.observe(BabyBear::from_u32(1));
  challenger.observe(BabyBear::from_u32(0x34167c58));

  CHECK(challenger.inner().observations ==
        std::vector<std::uint8_t>{0x01, 0x00, 0x00, 0x00,
                                  0x58, 0x7c, 0x16, 0x34});
}

TEST_CASE("serializing challenger observes hashes and caps byte-for-byte",
          "[challenger]") {
  using Hash = p3_symmetric::Hash<BabyBear, std::uint8_t, 4>;
  using Cap =
      p3_symmetric::MerkleCap<BabyBear, std::array<std::uint8_t, 2>>;
  ScriptedChallenger challenger(ScriptedBytes{});

  challenger.observe(Hash(std::array<std::uint8_t, 4>{1, 2, 3, 4}));
  challenger.observe(
      Cap(std::vector<std::array<std::uint8_t, 2>>{{5, 6}, {7, 8}}));
  CHECK(challenger.inner().observations ==
        std::vector<std::uint8_t>{1, 2, 3, 4, 5, 6, 7, 8});
}

TEST_CASE("field sampling rejects masked values outside BabyBear",
          "[challenger]") {
  ScriptedChallenger challenger(ScriptedBytes{
      // 0x78000001 is exactly the modulus and must be rejected.
      {0x01, 0x00, 0x00, 0x78,
       // The next candidate is canonical seven.
       0x07, 0x00, 0x00, 0x00},
      0,
      {}});

  CHECK(challenger.sample<BabyBear>() == BabyBear::from_u32(7));
  CHECK(challenger.inner().cursor == 8);
}

TEST_CASE("SHA-256 BabyBear challenge stream has stable Rust ordering",
          "[challenger]") {
  Challenger challenger = Challenger::from_hasher({}, Sha256{});
  constexpr std::array<std::uint32_t, 8> expected{
      613783835U, 1687917388U, 665731556U, 426752292U,
      452719816U, 419175444U, 1672528962U, 1565299798U};

  for (const std::uint32_t value : expected)
    CHECK(challenger.sample<BabyBear>().as_canonical_u32() == value);
}

TEST_CASE("extension challenges use basis coefficient order",
          "[challenger]") {
  Challenger challenger = Challenger::from_hasher({}, Sha256{});
  const Challenge challenge = challenger.sample<Challenge>();
  const auto &coefficients = challenge.as_basis_coefficients();

  CHECK(coefficients[0].as_canonical_u32() == 613783835U);
  CHECK(coefficients[1].as_canonical_u32() == 1687917388U);
  CHECK(coefficients[2].as_canonical_u32() == 665731556U);
  CHECK(coefficients[3].as_canonical_u32() == 426752292U);
}

TEST_CASE("extension observations flatten basis coefficients", "[challenger]") {
  ScriptedChallenger challenger(ScriptedBytes{});
  const Challenge value(std::array{
      BabyBear::from_u32(1), BabyBear::from_u32(0x0203),
      BabyBear::from_u32(0x040506), BabyBear::from_u32(0x0708090a)});

  challenger.observe_algebra_element(value);
  CHECK(challenger.inner().observations ==
        std::vector<std::uint8_t>{
            0x01, 0x00, 0x00, 0x00, 0x03, 0x02, 0x00, 0x00,
            0x06, 0x05, 0x04, 0x00, 0x0a, 0x09, 0x08, 0x07});
}

TEST_CASE("observed fields bind the SHA-256 transcript", "[challenger]") {
  Challenger challenger = Challenger::from_hasher({}, Sha256{});
  challenger.observe(BabyBear::from_u32(1));
  challenger.observe(BabyBear::from_u32(0x34167c58));
  constexpr std::array<std::uint32_t, 4> expected{
      24657413U, 586964667U, 1436933563U, 1611576825U};

  for (const std::uint32_t value : expected)
    CHECK(challenger.sample<BabyBear>().as_canonical_u32() == value);
}

TEST_CASE("byte-backed bit sampling is masked and bounds checked",
          "[challenger]") {
  Challenger challenger = Challenger::from_hasher({}, Sha256{});
  CHECK(challenger.sample_bits(16) == 0xb855U);

  Challenger zero = Challenger::from_hasher({}, Sha256{});
  CHECK(zero.sample_bits(0) == 0);
  CHECK_THROWS_AS(zero.sample_bits(31), std::invalid_argument);
  CHECK_THROWS_AS(zero.sample_bits(32), std::invalid_argument);
}

TEST_CASE("sequential grinding matches the SHA-256 transcript witness",
          "[challenger]") {
  Challenger challenger = Challenger::from_hasher({}, Sha256{});
  challenger.observe(BabyBear::from_u32(42));
  Challenger verifier = challenger;

  const BabyBear witness = challenger.grind(8);
  CHECK(witness.as_canonical_u32() == 870U);
  CHECK(verifier.check_witness(8, witness));
  CHECK(challenger.inner().sample<std::uint8_t>() ==
        verifier.inner().sample<std::uint8_t>());

  Challenger zero_bits = Challenger::from_hasher({1, 2, 3}, Sha256{});
  Challenger shadow = zero_bits;
  CHECK(zero_bits.grind(0) == BabyBear::zero());
  CHECK(zero_bits.inner().sample<std::uint8_t>() ==
        shadow.inner().sample<std::uint8_t>());
  CHECK_THROWS_AS(zero_bits.grind(31), std::invalid_argument);
}

} // namespace
