#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_challenger.hpp"
#include "p3_fri.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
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

PlainMmcs plain_mmcs() {
  return PlainMmcs(
      FieldHash(ByteHash{}), Compress(ByteHash{}), 0);
}

ValMmcs val_mmcs(std::uint64_t seed) {
  return ValMmcs(plain_mmcs(), std::mt19937_64(seed));
}

Pcs make_pcs(std::uint64_t seed) {
  ValMmcs input = val_mmcs(seed + 1);
  ChallengeMmcs challenge(val_mmcs(seed + 2));
  auto params =
      p3_fri::FriParameters<ChallengeMmcs>::
          new_testing_zk(challenge, 0);
  return Pcs(
      p3_dft::Radix2Bowers{}, std::move(input),
      std::move(params), 2, std::mt19937_64(seed));
}

Challenger challenger() {
  return Challenger::from_hasher({}, ByteHash{});
}

template <class T>
T polynomial(T x, std::size_t column) {
  return T(BabyBear::from_u32(
               static_cast<std::uint32_t>(3 + column))) +
         x * BabyBear::from_u32(
                 static_cast<std::uint32_t>(5 + column)) +
         x * x * BabyBear::from_u32(
                     static_cast<std::uint32_t>(7 + column));
}

p3_matrix::RowMajorMatrix<BabyBear> evaluations(
    const Pcs::Domain &domain, std::size_t width) {
  std::vector<BabyBear> values;
  for (const BabyBear point : domain.elements())
    for (std::size_t column = 0; column < width; ++column)
      values.push_back(polynomial(point, column));
  return p3_matrix::RowMajorMatrix<BabyBear>(
      std::move(values), width);
}

} // namespace

static_assert(p3_commit::UnivariatePcs<
              Pcs, Challenge, Challenger>);
static_assert(p3_commit::pcs_traits<
                  Pcs, Challenge, Challenger>::ZK);

TEST_CASE("ZK FRI presets use the hiding security regime") {
  const auto testing =
      p3_fri::FriParameters<int>::new_testing_zk(3, 0);
  REQUIRE(testing.log_blowup == 2);
  const auto benchmark =
      p3_fri::FriParameters<int>::new_benchmark_zk(4);
  REQUIRE(benchmark.log_blowup == 2);
  REQUIRE(benchmark.num_queries == 100);
  REQUIRE(benchmark.query_proof_of_work_bits == 16);
}

TEST_CASE("HidingFriPcs randomizes traces and truncates hidden columns") {
  auto pcs = make_pcs(5);
  const auto extended_domain =
      pcs.natural_domain_for_degree(16);
  const auto base_domain =
      pcs.natural_domain_for_degree(8);
  const auto source = evaluations(base_domain, 3);
  auto [commitment, data] =
      pcs.commit({{extended_domain, source}});
  static_cast<void>(commitment);

  const auto full =
      pcs.get_evaluations_on_domain_no_random(
          data, 0, extended_domain);
  const auto visible =
      pcs.get_evaluations_on_domain(
          data, 0, extended_domain);
  REQUIRE(full.width() == 5);
  REQUIRE(visible.width() == 3);
  REQUIRE(full.height() == extended_domain.size());
  for (std::size_t row = 0; row < source.height(); ++row)
    for (std::size_t column = 0; column < source.width();
         ++column)
      REQUIRE(visible.at(2 * row, column) ==
              source.at(row, column));

  auto same_pcs = make_pcs(5);
  auto [same, same_data] =
      same_pcs.commit({{extended_domain, source}});
  static_cast<void>(same_data);
  REQUIRE(same == commitment);
  auto different_pcs = make_pcs(6);
  auto [different, different_data] =
      different_pcs.commit({{extended_domain, source}});
  static_cast<void>(different_data);
  REQUIRE_FALSE(different == commitment);
}

TEST_CASE("HidingFriPcs opening proof carries hidden codeword values") {
  auto pcs = make_pcs(12);
  const auto domain = pcs.natural_domain_for_degree(16);
  const auto base_domain = pcs.natural_domain_for_degree(8);
  auto [commitment, data] =
      pcs.commit({{domain, evaluations(base_domain, 2)}});
  const Challenge point = Challenge::generator();

  auto prover = challenger();
  prover.observe(commitment);
  auto [opened, proof] = pcs.open<Challenge>(
      {p3_commit::ProverOpeningRound<
          Pcs::ProverData, Challenge>{
          &data, {{point}}}},
      prover);
  REQUIRE(opened[0][0][0].size() == 2);
  REQUIRE(proof.random_opened_values[0][0][0].size() == 2);

  p3_commit::VerifierOpeningRound<
      Pcs::Domain, Pcs::Commitment, Challenge>
      claim{commitment,
            {{domain, {{point, opened[0][0][0]}}}}};
  auto verifier = challenger();
  verifier.observe(commitment);
  REQUIRE(pcs.verify<Challenge>(
      {claim}, proof, verifier));

  auto missing_round = proof;
  missing_round.random_opened_values.clear();
  auto verifier_missing = challenger();
  verifier_missing.observe(commitment);
  REQUIRE_FALSE(pcs.verify<Challenge>(
      {claim}, missing_round, verifier_missing));

  auto missing_matrix = proof;
  missing_matrix.random_opened_values[0].clear();
  auto verifier_matrix = challenger();
  verifier_matrix.observe(commitment);
  REQUIRE_FALSE(pcs.verify<Challenge>(
      {claim}, missing_matrix, verifier_matrix));

  auto missing_point = proof;
  missing_point.random_opened_values[0][0].clear();
  auto verifier_point = challenger();
  verifier_point.observe(commitment);
  REQUIRE_FALSE(pcs.verify<Challenge>(
      {claim}, missing_point, verifier_point));

  auto wrong_width = proof;
  wrong_width.random_opened_values[0][0][0].pop_back();
  auto verifier_width = challenger();
  verifier_width.observe(commitment);
  REQUIRE_FALSE(pcs.verify<Challenge>(
      {claim}, wrong_width, verifier_width));
}

TEST_CASE("HidingFriPcs randomizes quotient LDEs and random polynomial") {
  auto pcs = make_pcs(21);
  const auto quotient_domain =
      pcs.natural_domain_for_degree(16);
  const auto domains =
      p3_commit::split_domains(quotient_domain, 2);
  std::vector<std::pair<
      Pcs::Domain, p3_matrix::RowMajorMatrix<BabyBear>>>
      chunks;
  for (const auto &domain : domains)
    chunks.emplace_back(domain, evaluations(domain, 4));
  auto ldes = pcs.get_quotient_ldes(chunks, 2);
  REQUIRE(ldes.size() == 2);
  REQUIRE(ldes[0].width() == 6);
  REQUIRE(ldes[0].height() == 64);
  REQUIRE_THROWS_AS(pcs.get_quotient_ldes(chunks, 1),
                    std::invalid_argument);

  const auto random =
      pcs.get_opt_randomization_poly_commitment<Challenge>(
          {pcs.natural_domain_for_degree(16)});
  REQUIRE(random);
  const auto matrices =
      pcs.inner().mmcs().get_matrices(random->second);
  REQUIRE(matrices.size() == 1);
  REQUIRE(matrices[0]->width() == 6);
}
