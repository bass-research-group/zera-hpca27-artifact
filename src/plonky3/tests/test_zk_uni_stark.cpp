#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_challenger.hpp"
#include "p3_fri.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_poseidon2_air.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"
#include "p3_uni_stark.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace {

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using ByteHash = p3_sha256::Sha256;
using FieldHash =
    p3_symmetric::SerializingHasher<ByteHash>;
using Compress =
    p3_symmetric::CompressionFunctionFromHasher<
        ByteHash, 2, 32>;
using PlainMmcs = p3_merkle_tree::MerkleTreeMmcs<
    BabyBear, std::uint8_t, FieldHash, Compress, 2, 32>;
using ValMmcs =
    p3_merkle_tree::MerkleTreeHidingMmcs<
        BabyBear, PlainMmcs, std::mt19937_64, 4>;
using ChallengeMmcs =
    p3_commit::ExtensionMmcs<BabyBear, 4, ValMmcs>;
using Pcs = p3_fri::HidingFriPcs<
    BabyBear, p3_dft::Radix2Bowers, ValMmcs,
    ChallengeMmcs, std::mt19937_64>;
using ByteChallenger =
    p3_challenger::HashChallenger<
        std::uint8_t, ByteHash, 32>;
using Challenger =
    p3_challenger::SerializingChallenger32<
        BabyBear, ByteChallenger>;
using Config =
    p3_uni_stark::StarkConfig<
        Pcs, Challenge, Challenger>;

PlainMmcs plain_mmcs() {
  return PlainMmcs(
      FieldHash(ByteHash{}), Compress(ByteHash{}), 0);
}

ValMmcs hiding_mmcs(std::uint64_t seed) {
  return ValMmcs(plain_mmcs(), std::mt19937_64(seed));
}

Config config() {
  ValMmcs values = hiding_mmcs(2);
  ChallengeMmcs challenges(hiding_mmcs(3));
  auto fri =
      p3_fri::FriParameters<ChallengeMmcs>::
          new_testing_zk(challenges, 0);
  Pcs pcs(
      p3_dft::Radix2Bowers{}, std::move(values),
      std::move(fri), 4, std::mt19937_64(1));
  return Config(
      std::move(pcs),
      Challenger::from_hasher({}, ByteHash{}));
}

struct FibonacciAir {
  std::size_t width() const { return 2; }
  std::size_t num_public_values() const { return 1; }

  template <class Builder> void eval(Builder &builder) const {
    using Expr = typename Builder::Expr;
    const auto main = builder.main();
    const Expr a(main.current_slice()[0]);
    const Expr b(main.current_slice()[1]);
    const Expr next_a(main.next_slice()[0]);
    const Expr next_b(main.next_slice()[1]);
    builder.when_first_row().assert_zero(a);
    builder.when_first_row().assert_one(b);
    builder.when_transition().assert_zero(next_a - b);
    builder.when_transition().assert_zero(next_b - a - b);
    builder.when_last_row().assert_zero(
        b - Expr(builder.public_values()[0]));
  }
};

p3_matrix::RowMajorMatrix<BabyBear>
fibonacci_trace(std::size_t height) {
  std::vector<BabyBear> values;
  BabyBear a = BabyBear::zero();
  BabyBear b = BabyBear::one();
  for (std::size_t row = 0; row < height; ++row) {
    values.push_back(a);
    values.push_back(b);
    const BabyBear next = a + b;
    a = b;
    b = next;
  }
  return p3_matrix::RowMajorMatrix<BabyBear>(
      std::move(values), 2);
}

} // namespace

TEST_CASE("ZK uni-stark proves Fibonacci and binds randomization") {
  const Config cfg = config();
  const FibonacciAir air;
  const auto trace = fibonacci_trace(8);
  const std::array public_values{trace.at(7, 1)};
  const auto proof = p3_uni_stark::prove(
      cfg, air, trace,
      std::span<const BabyBear>(public_values));
  REQUIRE(cfg.is_zk() == 1);
  REQUIRE(proof.degree_bits == 4);
  REQUIRE(proof.commitments.random);
  REQUIRE(proof.opened_values.random);
  REQUIRE(proof.opened_values.trace_next);
  REQUIRE(p3_uni_stark::verify(
      cfg, air, proof,
      std::span<const BabyBear>(public_values)));

  auto missing_commitment = proof;
  missing_commitment.commitments.random.reset();
  REQUIRE_FALSE(p3_uni_stark::verify(
      cfg, air, missing_commitment,
      std::span<const BabyBear>(public_values)));

  auto missing_opening = proof;
  missing_opening.opened_values.random.reset();
  REQUIRE_FALSE(p3_uni_stark::verify(
      cfg, air, missing_opening,
      std::span<const BabyBear>(public_values)));

  auto altered_opening = proof;
  altered_opening.opened_values.random->at(0) +=
      Challenge::one();
  REQUIRE_FALSE(p3_uni_stark::verify(
      cfg, air, altered_opening,
      std::span<const BabyBear>(public_values)));

  auto altered_commitment = proof;
  (*altered_commitment.commitments.random)[0][0] ^= 1;
  REQUIRE_FALSE(p3_uni_stark::verify(
      cfg, air, altered_commitment,
      std::span<const BabyBear>(public_values)));

  auto invalid_degree = proof;
  invalid_degree.degree_bits = 0;
  const auto degree_result = p3_uni_stark::verify(
      cfg, air, invalid_degree,
      std::span<const BabyBear>(public_values));
  REQUIRE_FALSE(degree_result);
  REQUIRE(degree_result.error().code ==
          p3_uni_stark::VerificationErrorCode::
              DegreeOutOfRange);
}

TEST_CASE("ZK vectorized Poseidon2 proof omits next-row opening") {
  std::mt19937_64 rng(9);
  const auto constants =
      p3_poseidon2_air::RoundConstants<BabyBear>::
          from_rng(rng);
  using Air = p3_poseidon2_air::VectorizedPoseidon2Air<
      BabyBear,
      p3_baby_bear::
          GenericPoseidon2LinearLayersBabyBear>;
  const Air air(constants);
  auto trace =
      p3_poseidon2_air::generate_vectorized_trace_rows<
          BabyBear,
          p3_baby_bear::
              GenericPoseidon2LinearLayersBabyBear>(
          p3_poseidon2_air::random_inputs<BabyBear>(
              16, rng),
          constants, 2);
  const Config cfg = config();
  const auto proof =
      p3_uni_stark::prove(cfg, air, std::move(trace));
  REQUIRE_FALSE(proof.opened_values.trace_next);
  REQUIRE(proof.opened_values.trace_local.size() ==
          p3_poseidon2_air::
              NUM_VECTORIZED_POSEIDON2_COLS);
  REQUIRE(p3_uni_stark::verify(cfg, air, proof));

  auto extra_next = proof;
  extra_next.opened_values.trace_next =
      std::vector<Challenge>(
          air.width(), Challenge::zero());
  REQUIRE_FALSE(
      p3_uni_stark::verify(cfg, air, extra_next));
}
