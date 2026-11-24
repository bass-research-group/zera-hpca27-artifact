#include "p3_baby_bear.hpp"
#include "p3_commit.hpp"
#include "p3_matrix.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"

#include <catch_amalgamated.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using p3_matrix::Dimensions;
using p3_matrix::RowMajorMatrix;
using p3_merkle_tree::MerkleTreeErrorCode;
using p3_sha256::Digest;
using p3_sha256::Sha256;

using FieldHash = p3_symmetric::SerializingHasher<Sha256>;
using Compress =
    p3_symmetric::CompressionFunctionFromHasher<Sha256, 2, 32>;
using Mmcs = p3_merkle_tree::MerkleTreeMmcs<
    BabyBear, std::uint8_t, FieldHash, Compress, 2, 32>;
using ExtensionMmcs = p3_commit::ExtensionMmcs<BabyBear, 4, Mmcs>;

static_assert(p3_commit::MmcsFor<Mmcs, BabyBear,
                                 RowMajorMatrix<BabyBear>>);
static_assert(p3_commit::MmcsFor<ExtensionMmcs, Challenge,
                                 RowMajorMatrix<Challenge>>);

Mmcs make_mmcs(std::size_t cap_height = 0) {
  return Mmcs(FieldHash(Sha256{}), Compress(Sha256{}), cap_height);
}

constexpr std::uint8_t hex_nibble(char digit) {
  if (digit >= '0' && digit <= '9')
    return static_cast<std::uint8_t>(digit - '0');
  return static_cast<std::uint8_t>(digit - 'a' + 10);
}

constexpr Digest digest_from_hex(std::string_view hex) {
  Digest digest{};
  for (std::size_t i = 0; i < digest.size(); ++i)
    digest[i] = static_cast<std::uint8_t>(
        (hex_nibble(hex[2 * i]) << 4U) | hex_nibble(hex[2 * i + 1]));
  return digest;
}

std::vector<Dimensions>
dimensions_of(std::span<const RowMajorMatrix<BabyBear>> matrices) {
  std::vector<Dimensions> result;
  result.reserve(matrices.size());
  for (const auto &matrix : matrices)
    result.push_back(matrix.dimensions());
  return result;
}

RowMajorMatrix<BabyBear> sequential_matrix(std::size_t height,
                                           std::size_t width,
                                           std::uint32_t start = 0) {
  std::vector<BabyBear> values;
  values.reserve(height * width);
  for (std::size_t i = 0; i < height * width; ++i)
    values.push_back(BabyBear::from_u32(
        start + static_cast<std::uint32_t>(i)));
  return RowMajorMatrix<BabyBear>(std::move(values), width);
}

TEST_CASE("Merkle height geometry follows the ceil-halving ladder",
          "[merkle]") {
  using p3_merkle_tree::validate_commit_reachable_heights;
  CHECK(validate_commit_reachable_heights(
            std::array<std::size_t, 4>{7, 4, 2, 1}) == 7);
  CHECK(validate_commit_reachable_heights(
            std::array<std::size_t, 3>{7, 4, 4}) == 7);
  CHECK(validate_commit_reachable_heights(
            std::array<std::size_t, 1>{5}) == 5);

  const auto empty =
      validate_commit_reachable_heights(std::span<const std::size_t>{});
  REQUIRE_FALSE(empty);
  CHECK(empty.error().code == MerkleTreeErrorCode::EmptyBatch);

  const auto zero = validate_commit_reachable_heights(
      std::array<std::size_t, 2>{0, 0});
  REQUIRE_FALSE(zero);
  CHECK(zero.error().code == MerkleTreeErrorCode::EmptyBatch);

  const auto invalid = validate_commit_reachable_heights(
      std::array<std::size_t, 2>{7, 3});
  REQUIRE_FALSE(invalid);
  CHECK(invalid.error().code == MerkleTreeErrorCode::IncompatibleHeights);
  CHECK(invalid.error().height == 3);
  CHECK(invalid.error().expected == 4);
  CHECK(invalid.error().bits_reduced == 1);
}

TEST_CASE("binary Merkle padding matches upstream layer geometry",
          "[merkle]") {
  using p3_merkle_tree::padded_len;
  CHECK(padded_len(0) == 0);
  CHECK(padded_len(1) == 1);
  CHECK(padded_len(2) == 2);
  CHECK(padded_len(3) == 4);
  CHECK(padded_len(5) == 6);
  CHECK(padded_len(7) == 8);
  CHECK(padded_len(9) == 10);
}

TEST_CASE("SHA-256 Merkle commitment matches an independent golden root",
          "[merkle]") {
  std::vector<BabyBear> values;
  for (std::uint32_t i = 0; i < 8; ++i)
    values.push_back(BabyBear::from_u32(i));
  auto matrix = RowMajorMatrix<BabyBear>::column(std::move(values));

  auto [commitment, tree] = make_mmcs().commit(
      std::vector<RowMajorMatrix<BabyBear>>{matrix});
  CHECK(commitment.num_roots() == 1);
  CHECK(commitment[0] == digest_from_hex(
      "a77a15bf01fec129090e59ce36308237"
      "8f66f7ed8d67fcac40fb1e4006265a7e"));
  CHECK(tree.num_layers() == 4);
  CHECK(tree.arity_schedule() == std::vector<std::size_t>{2, 2, 2});
}

TEST_CASE("single openings round-trip every row and bind the index",
          "[merkle]") {
  const auto matrix = sequential_matrix(8, 3, 10);
  const std::vector<Dimensions> dimensions{matrix.dimensions()};
  auto [commitment, tree] = make_mmcs().commit(
      std::vector<RowMajorMatrix<BabyBear>>{matrix});

  for (std::size_t index = 0; index < matrix.height(); ++index) {
    auto opening = make_mmcs().open_batch(index, tree);
    CHECK(opening.opened_values[0] == p3_matrix::row(matrix, index));
    CHECK(opening.opening_proof.size() == 3);
    CHECK(make_mmcs().verify_batch(
              commitment, dimensions, index,
              p3_commit::BatchOpeningRef<BabyBear, Mmcs>(opening))
              .has_value());

    const std::size_t substituted = (index + 1) % matrix.height();
    const auto bad_index = make_mmcs().verify_batch(
        commitment, dimensions, substituted,
        p3_commit::BatchOpeningRef<BabyBear, Mmcs>(opening));
    CHECK_FALSE(bad_index.has_value());
  }
}

TEST_CASE("non-power-of-two and mixed-height matrices inject correctly",
          "[merkle]") {
  std::vector<RowMajorMatrix<BabyBear>> matrices;
  matrices.push_back(sequential_matrix(7, 2, 100));
  matrices.push_back(sequential_matrix(4, 3, 200));
  matrices.push_back(sequential_matrix(2, 1, 300));
  matrices.push_back(sequential_matrix(1, 2, 400));
  const auto dimensions = dimensions_of(matrices);
  auto [commitment, tree] = make_mmcs().commit(matrices);
  CHECK(commitment[0] == digest_from_hex(
      "53320941e5823ff073f7ca213724c1a7"
      "7fd0fa3c1e6c0d8ae026f08285b2d140"));

  for (std::size_t index = 0; index < 7; ++index) {
    auto opening = make_mmcs().open_batch(index, tree);
    CHECK(opening.opened_values[0] == p3_matrix::row(matrices[0], index));
    CHECK(opening.opened_values[1] ==
          p3_matrix::row(matrices[1], index >> 1));
    CHECK(opening.opened_values[2] ==
          p3_matrix::row(matrices[2], index >> 2));
    CHECK(opening.opened_values[3] == p3_matrix::row(matrices[3], 0));
    CHECK(make_mmcs().verify_batch(
              commitment, dimensions, index,
              p3_commit::BatchOpeningRef<BabyBear, Mmcs>(opening))
              .has_value());
  }

  const std::vector<std::size_t> indices{0, 1, 6};
  auto [multi_values, multi_proof] =
      make_mmcs().open_multi_batch(indices, tree);
  CHECK(make_mmcs().verify_multi_batch(
            commitment, dimensions, indices, multi_values, multi_proof)
            .has_value());

  multi_values[1][1][0] += BabyBear::one();
  const auto inconsistent = make_mmcs().verify_multi_batch(
      commitment, dimensions, indices, multi_values, multi_proof);
  REQUIRE_FALSE(inconsistent);
  CHECK(inconsistent.error().code ==
        MerkleTreeErrorCode::InconsistentGroupOpening);
}

TEST_CASE("Merkle caps shorten proofs and preserve cap positions",
          "[merkle]") {
  const auto matrix = sequential_matrix(8, 2);
  const std::vector<Dimensions> dimensions{matrix.dimensions()};
  const Mmcs mmcs = make_mmcs(2);
  auto [commitment, tree] = mmcs.commit(
      std::vector<RowMajorMatrix<BabyBear>>{matrix});

  CHECK(commitment.num_roots() == 4);
  CHECK(commitment.height() == 2);
  for (std::size_t index = 0; index < 8; ++index) {
    auto opening = mmcs.open_batch(index, tree);
    CHECK(opening.opening_proof.size() == 1);
    CHECK(mmcs.verify_batch(
              commitment, dimensions, index,
              p3_commit::BatchOpeningRef<BabyBear, Mmcs>(opening))
              .has_value());
  }
}

TEST_CASE("single-opening verifier rejects every malformed shape",
          "[merkle]") {
  const auto matrix = sequential_matrix(5, 2);
  const std::vector<Dimensions> dimensions{matrix.dimensions()};
  const Mmcs mmcs = make_mmcs();
  auto [commitment, tree] = mmcs.commit(
      std::vector<RowMajorMatrix<BabyBear>>{matrix});
  auto opening = mmcs.open_batch(4, tree);

  auto wrong_width = opening;
  wrong_width.opened_values[0].pop_back();
  auto result = mmcs.verify_batch(
      commitment, dimensions, 4,
      p3_commit::BatchOpeningRef<BabyBear, Mmcs>(wrong_width));
  REQUIRE_FALSE(result);
  CHECK(result.error().code == MerkleTreeErrorCode::WrongWidth);

  auto wrong_height = opening;
  wrong_height.opening_proof.pop_back();
  result = mmcs.verify_batch(
      commitment, dimensions, 4,
      p3_commit::BatchOpeningRef<BabyBear, Mmcs>(wrong_height));
  REQUIRE_FALSE(result);
  CHECK(result.error().code == MerkleTreeErrorCode::WrongHeight);

  auto wrong_value = opening;
  wrong_value.opened_values[0][0] += BabyBear::one();
  result = mmcs.verify_batch(
      commitment, dimensions, 4,
      p3_commit::BatchOpeningRef<BabyBear, Mmcs>(wrong_value));
  REQUIRE_FALSE(result);
  CHECK(result.error().code == MerkleTreeErrorCode::CapMismatch);

  result = mmcs.verify_batch(
      commitment, dimensions, 5,
      p3_commit::BatchOpeningRef<BabyBear, Mmcs>(opening));
  REQUIRE_FALSE(result);
  CHECK(result.error().code == MerkleTreeErrorCode::IndexOutOfBounds);

  const std::vector<Dimensions> impossible{{2, 5}, {1, 2}};
  result = mmcs.verify_batch(
      commitment, impossible, 4,
      p3_commit::BatchOpeningRef<BabyBear, Mmcs>(opening));
  REQUIRE_FALSE(result);
  CHECK(result.error().code == MerkleTreeErrorCode::WrongBatchSize);
}

TEST_CASE("arity replay is verifier-derived and rejects wrong lengths",
          "[merkle]") {
  const std::vector<Dimensions> dimensions{{4, 32}};
  const Mmcs mmcs = make_mmcs(1);
  const auto replay = mmcs.replay_arity_and_positions(dimensions, 21, 4);
  REQUIRE(replay);
  CHECK(replay->arity_schedule ==
        std::vector<std::size_t>{2, 2, 2, 2});
  CHECK(replay->query_positions ==
        std::vector<std::size_t>{1, 0, 1, 0});

  const auto wrong = mmcs.replay_arity_and_positions(dimensions, 21, 5);
  REQUIRE_FALSE(wrong);
  CHECK(wrong.error().code == MerkleTreeErrorCode::WrongHeight);
}

TEST_CASE("frontier-pruned multi-openings verify and deduplicate siblings",
          "[merkle]") {
  const auto matrix = sequential_matrix(16, 3, 50);
  const std::vector<Dimensions> dimensions{matrix.dimensions()};
  const Mmcs mmcs = make_mmcs();
  auto [commitment, tree] = mmcs.commit(
      std::vector<RowMajorMatrix<BabyBear>>{matrix});
  const std::vector<std::size_t> indices{0, 1, 2, 5, 5, 14, 15};
  auto [values, proof] = mmcs.open_multi_batch(indices, tree);

  CHECK(proof.sibling_hashes.size() < indices.size() * 4);
  CHECK(mmcs.verify_multi_batch(commitment, dimensions, indices, values,
                                proof)
            .has_value());

  auto duplicate_mismatch = values;
  duplicate_mismatch[4][0][0] += BabyBear::one();
  auto result = mmcs.verify_multi_batch(
      commitment, dimensions, indices, duplicate_mismatch, proof);
  REQUIRE_FALSE(result);
  CHECK(result.error().code ==
        MerkleTreeErrorCode::InconsistentDuplicateOpenings);

  auto extra = proof;
  extra.sibling_hashes.push_back(Digest{});
  result = mmcs.verify_multi_batch(commitment, dimensions, indices, values,
                                   extra);
  REQUIRE_FALSE(result);
  CHECK(result.error().code ==
        MerkleTreeErrorCode::PrunedSiblingCountMismatch);

  auto corrupted = proof;
  REQUIRE_FALSE(corrupted.sibling_hashes.empty());
  corrupted.sibling_hashes[0][0] ^= 1U;
  result = mmcs.verify_multi_batch(commitment, dimensions, indices, values,
                                   corrupted);
  REQUIRE_FALSE(result);
  CHECK(result.error().code == MerkleTreeErrorCode::CapMismatch);

  const std::vector<std::size_t> no_indices;
  auto [no_values, no_proof] = mmcs.open_multi_batch(no_indices, tree);
  CHECK(no_values.empty());
  CHECK(no_proof.sibling_hashes.empty());
  CHECK(mmcs.verify_multi_batch(commitment, dimensions, no_indices,
                                no_values, no_proof)
            .has_value());
}

TEST_CASE("all small binary tree heights and indices round-trip",
          "[merkle]") {
  const Mmcs mmcs = make_mmcs();
  for (std::size_t height = 1; height <= 33; ++height) {
    INFO("height = " << height);
    const auto matrix = sequential_matrix(height, 2, 700);
    const std::vector<Dimensions> dimensions{matrix.dimensions()};
    auto [commitment, tree] = mmcs.commit(
        std::vector<RowMajorMatrix<BabyBear>>{matrix});
    for (std::size_t index = 0; index < height; ++index) {
      auto opening = mmcs.open_batch(index, tree);
      REQUIRE(mmcs.verify_batch(
                  commitment, dimensions, index,
                  p3_commit::BatchOpeningRef<BabyBear, Mmcs>(opening))
                  .has_value());
    }

    std::vector<std::size_t> indices{0, height / 2, height - 1};
    auto [values, proof] = mmcs.open_multi_batch(indices, tree);
    REQUIRE(mmcs.verify_multi_batch(commitment, dimensions, indices,
                                    values, proof)
                .has_value());
  }
}

TEST_CASE("pruned paths restore boundary siblings in frontier order",
          "[merkle]") {
  using SmallDigest = std::array<std::uint32_t, 1>;
  const std::vector<std::size_t> schedule{2, 2, 2};
  const std::vector<p3_merkle_tree::MerkleAuthPath<SmallDigest>> paths{
      {1, {{{10}}, {{11}}, {{12}}}},
      {2, {{{20}}, {{21}}, {{22}}}},
      {5, {{{50}}, {{51}}, {{52}}}},
  };
  const auto pruned = p3_merkle_tree::prune_paths<SmallDigest>(schedule, paths);
  CHECK(pruned.sibling_hashes.size() == 4);
  const std::vector<std::size_t> sorted{1, 2, 5};
  const auto restored = p3_merkle_tree::restore_paths(
      pruned, sorted, schedule, SmallDigest{});
  REQUIRE(restored);
  CHECK(restored->size() == 3);

  auto short_proof = pruned;
  short_proof.sibling_hashes.pop_back();
  const auto rejected = p3_merkle_tree::restore_paths(
      short_proof, sorted, schedule, SmallDigest{});
  REQUIRE_FALSE(rejected);
  CHECK(rejected.error().code ==
        MerkleTreeErrorCode::PrunedSiblingCountMismatch);
}

TEST_CASE("ExtensionMmcs composes with the concrete Merkle implementation",
          "[merkle]") {
  const ExtensionMmcs extension_mmcs(make_mmcs());
  std::vector<Challenge> values;
  for (std::uint32_t i = 0; i < 8; ++i) {
    values.emplace_back(std::array{
        BabyBear::from_u32(i), BabyBear::from_u32(i + 10),
        BabyBear::from_u32(i + 20), BabyBear::from_u32(i + 30)});
  }
  const RowMajorMatrix<Challenge> matrix(std::move(values), 2);
  const std::vector<Dimensions> dimensions{matrix.dimensions()};
  auto [commitment, data] = extension_mmcs.commit(
      std::vector<RowMajorMatrix<Challenge>>{matrix});
  auto opening = extension_mmcs.open_batch(3, data);

  CHECK(extension_mmcs.verify_batch(
            commitment, dimensions, 3,
            p3_commit::BatchOpeningRef<Challenge, ExtensionMmcs>(opening))
            .has_value());
}

} // namespace
