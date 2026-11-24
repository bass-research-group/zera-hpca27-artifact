#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_challenger.hpp"
#include "p3_fri.hpp"
#include "p3_keccak_air.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"
#include "p3_uni_stark.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace {

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using FieldHash = p3_symmetric::SerializingHasher<p3_sha256::Sha256>;
using Compress =
    p3_symmetric::CompressionFunctionFromHasher<p3_sha256::Sha256, 2, 32>;
using InputMmcs = p3_merkle_tree::MerkleTreeMmcs<BabyBear, std::uint8_t,
                                                 FieldHash, Compress, 2, 32>;
using FriMmcs = p3_commit::ExtensionMmcs<BabyBear, 4, InputMmcs>;
using Pcs =
    p3_fri::TwoAdicFriPcs<BabyBear, p3_dft::Radix2Bowers, InputMmcs, FriMmcs>;
using ByteChallenger =
    p3_challenger::HashChallenger<std::uint8_t, p3_sha256::Sha256, 32>;
using Challenger =
    p3_challenger::SerializingChallenger32<BabyBear, ByteChallenger>;
using Config = p3_uni_stark::StarkConfig<Pcs, Challenge, Challenger>;

InputMmcs make_mmcs() {
  return InputMmcs(FieldHash(p3_sha256::Sha256{}),
                   Compress(p3_sha256::Sha256{}), 0);
}

Config make_config() {
  const InputMmcs input = make_mmcs();
  const FriMmcs fri(make_mmcs());
  const Pcs pcs(p3_dft::Radix2Bowers{}, input,
                p3_fri::FriParameters<FriMmcs>::new_testing(fri, 0));
  return Config(pcs, Challenger::from_hasher({}, p3_sha256::Sha256{}));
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
    builder.when_last_row().assert_zero(b - Expr(builder.public_values()[0]));
  }
};

p3_matrix::RowMajorMatrix<BabyBear> fibonacci_trace(std::size_t height) {
  std::vector<BabyBear> values;
  values.reserve(2 * height);
  BabyBear a = BabyBear::zero();
  BabyBear b = BabyBear::one();
  for (std::size_t row = 0; row < height; ++row) {
    values.push_back(a);
    values.push_back(b);
    const BabyBear next = a + b;
    a = b;
    b = next;
  }
  return p3_matrix::RowMajorMatrix<BabyBear>(std::move(values), 2);
}

} // namespace

static_assert(p3_air::Air<FibonacciAir, p3_air::SymbolicAirBuilder<BabyBear>>);

TEST_CASE("uni-stark proves and verifies a Fibonacci AIR") {
  const Config config = make_config();
  const FibonacciAir air;
  const auto trace = fibonacci_trace(8);
  const std::array public_values{trace.at(7, 1)};
  const auto proof = p3_uni_stark::prove(
      config, air, trace, std::span<const BabyBear>(public_values));
  REQUIRE(proof.degree_bits == 3);
  REQUIRE(proof.opened_values.trace_local.size() == 2);
  REQUIRE(p3_uni_stark::verify(config, air, proof,
                               std::span<const BabyBear>(public_values))
              .has_value());

  auto bad_opening = proof;
  bad_opening.opened_values.trace_local[0] += Challenge::one();
  const auto rejected_opening = p3_uni_stark::verify(
      config, air, bad_opening, std::span<const BabyBear>(public_values));
  REQUIRE_FALSE(rejected_opening);

  auto wrong_public = public_values;
  wrong_public[0] += BabyBear::one();
  const auto rejected_public = p3_uni_stark::verify(
      config, air, proof, std::span<const BabyBear>(wrong_public));
  REQUIRE_FALSE(rejected_public);
}

TEST_CASE("uni-stark rejects malformed trace and proof shapes") {
  const Config config = make_config();
  const FibonacciAir air;
  REQUIRE_THROWS_AS(p3_uni_stark::prove(config, air, fibonacci_trace(8)),
                    std::invalid_argument);
  const std::array public_values{fibonacci_trace(8).at(7, 1)};
  auto proof = p3_uni_stark::prove(config, air, fibonacci_trace(8),
                                   std::span<const BabyBear>(public_values));
  proof.opened_values.quotient_chunks.clear();
  const auto result = p3_uni_stark::verify(
      config, air, proof, std::span<const BabyBear>(public_values));
  REQUIRE_FALSE(result);
  REQUIRE(result.error().code ==
          p3_uni_stark::VerificationErrorCode::OpenedValuesShapeMismatch);
}

TEST_CASE("uni-stark proves and verifies the Keccak AIR") {
  const Config config = make_config();
  const p3_keccak_air::KeccakAir air;
  p3_keccak_air::KeccakState input{};
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = UINT64_C(0x0102030405060708) * (i + 1);
  const auto trace = p3_keccak_air::generate_trace_rows<BabyBear>({input}, 0);
  const auto proof = p3_uni_stark::prove(config, air, trace);
  REQUIRE(proof.degree_bits == 5);
  REQUIRE(proof.opened_values.trace_local.size() ==
          p3_keccak_air::NUM_KECCAK_COLS);
  REQUIRE(p3_uni_stark::verify(config, air, proof).has_value());

  auto tampered = proof;
  tampered.opened_values.trace_next->at(0) += Challenge::one();
  REQUIRE_FALSE(p3_uni_stark::verify(config, air, tampered));
}
