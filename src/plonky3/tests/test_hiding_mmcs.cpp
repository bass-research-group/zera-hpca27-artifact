#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_commit.hpp"
#include "p3_keccak.hpp"
#include "p3_matrix.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_symmetric.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace {

using p3_baby_bear::BabyBear;
using p3_matrix::Dimensions;
using p3_matrix::RowMajorMatrix;
using U64Hash =
    p3_symmetric::PaddingFreeSponge<
        p3_keccak::KeccakF, 25, 17, 4>;
using FieldHash =
    p3_symmetric::SerializingHasher<U64Hash, std::uint64_t>;
using Compress =
    p3_symmetric::CompressionFunctionFromHasher<
        U64Hash, 2, 4>;
using InnerMmcs = p3_merkle_tree::MerkleTreeMmcs<
    BabyBear, std::uint64_t, FieldHash, Compress, 2, 4>;
using HidingMmcs =
    p3_merkle_tree::MerkleTreeHidingMmcs<
        BabyBear, InnerMmcs, std::mt19937_64, 4>;

InnerMmcs make_inner() {
  const U64Hash hasher(p3_keccak::KeccakF{});
  return InnerMmcs(
      FieldHash(hasher), Compress(hasher), 0);
}

HidingMmcs make_hiding(std::uint64_t seed) {
  return HidingMmcs(make_inner(), std::mt19937_64(seed));
}

RowMajorMatrix<BabyBear>
matrix(std::size_t height, std::size_t width,
       std::uint32_t start) {
  std::vector<BabyBear> values;
  for (std::size_t i = 0; i < height * width; ++i)
    values.push_back(BabyBear::from_u32(
        start + static_cast<std::uint32_t>(i)));
  return RowMajorMatrix<BabyBear>(
      std::move(values), width);
}

std::vector<Dimensions> dimensions(
    std::span<const RowMajorMatrix<BabyBear>> matrices) {
  std::vector<Dimensions> result;
  for (const auto &item : matrices)
    result.push_back(item.dimensions());
  return result;
}

} // namespace

static_assert(p3_commit::MmcsFor<
              HidingMmcs, BabyBear,
              RowMajorMatrix<BabyBear>>);

TEST_CASE("hiding MMCS single openings retain and authenticate salts") {
  std::vector<RowMajorMatrix<BabyBear>> matrices{
      matrix(8, 2, 10), matrix(4, 3, 100)};
  const auto dims = dimensions(matrices);
  auto mmcs = make_hiding(1);
  auto [commitment, data] = mmcs.commit(matrices);
  auto opening = mmcs.open_batch(5, data);
  REQUIRE(opening.opened_values[0] ==
          p3_matrix::row(matrices[0], 5));
  REQUIRE(opening.opened_values[1] ==
          p3_matrix::row(matrices[1], 2));
  REQUIRE(opening.opening_proof.salts.size() == 2);
  REQUIRE(opening.opening_proof.salts[0].size() == 4);
  REQUIRE(mmcs.verify_batch(
              commitment, dims, 5,
              p3_commit::BatchOpeningRef<
                  BabyBear, HidingMmcs>(opening)));

  auto bad_salt = opening;
  bad_salt.opening_proof.salts[0][0] += BabyBear::one();
  REQUIRE_FALSE(mmcs.verify_batch(
      commitment, dims, 5,
      p3_commit::BatchOpeningRef<
          BabyBear, HidingMmcs>(bad_salt)));

  auto malformed_salt = opening;
  malformed_salt.opening_proof.salts[0].pop_back();
  const auto salt_result = mmcs.verify_batch(
      commitment, dims, 5,
      p3_commit::BatchOpeningRef<
          BabyBear, HidingMmcs>(malformed_salt));
  REQUIRE_FALSE(salt_result);
  REQUIRE(salt_result.error().code ==
          p3_merkle_tree::MerkleTreeErrorCode::WrongWidth);

  auto wrong_width = opening;
  wrong_width.opened_values[0].push_back(BabyBear::one());
  REQUIRE_FALSE(mmcs.verify_batch(
      commitment, dims, 5,
      p3_commit::BatchOpeningRef<
          BabyBear, HidingMmcs>(wrong_width)));

  auto bad_path = opening;
  bad_path.opening_proof.inner[0][0] ^= 1;
  REQUIRE_FALSE(mmcs.verify_batch(
      commitment, dims, 5,
      p3_commit::BatchOpeningRef<
          BabyBear, HidingMmcs>(bad_path)));
}

TEST_CASE("hiding MMCS multi-openings validate every salt shape") {
  std::vector<RowMajorMatrix<BabyBear>> matrices{
      matrix(8, 2, 20), matrix(4, 1, 200)};
  const auto dims = dimensions(matrices);
  auto mmcs = make_hiding(3);
  auto [commitment, data] = mmcs.commit(matrices);
  const std::vector<std::size_t> indices{1, 4, 7};
  auto [opened, proof] =
      mmcs.open_multi_batch(indices, data);
  REQUIRE(proof.salts.size() == indices.size());
  REQUIRE(mmcs.verify_multi_batch(
      commitment, dims, indices, opened, proof));

  auto malformed = proof;
  malformed.salts[1][0].pop_back();
  REQUIRE_FALSE(mmcs.verify_multi_batch(
      commitment, dims, indices, opened, malformed));

  auto corrupt = proof;
  corrupt.salts[2][1][0] += BabyBear::one();
  REQUIRE_FALSE(mmcs.verify_multi_batch(
      commitment, dims, indices, opened, corrupt));
}

TEST_CASE("hiding MMCS seeded commitments are reproducible and salted") {
  std::vector<RowMajorMatrix<BabyBear>> matrices{
      matrix(8, 2, 30)};
  auto [same_a, data_a] = make_hiding(9).commit(matrices);
  auto [same_b, data_b] = make_hiding(9).commit(matrices);
  auto [different, data_c] = make_hiding(10).commit(matrices);
  static_cast<void>(data_a);
  static_cast<void>(data_b);
  static_cast<void>(data_c);
  REQUIRE(same_a == same_b);
  REQUIRE_FALSE(same_a == different);

  auto [unsalted, inner_data] = make_inner().commit(matrices);
  static_cast<void>(inner_data);
  REQUIRE_FALSE(same_a == unsalted);
}
