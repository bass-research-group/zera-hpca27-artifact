#pragma once

#include "p3_commit/mmcs.hpp"
#include "p3_merkle_tree/geometry.hpp"
#include "p3_merkle_tree/merkle_tree.hpp"
#include "p3_merkle_tree/pruning.hpp"
#include "p3_symmetric/compression.hpp"
#include "p3_symmetric/hasher.hpp"
#include "p3_util/expected.hpp"
#include "p3_util/integer.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_merkle_tree {

template <class F, class Word, class Hasher, class Compressor,
          std::size_t Arity, std::size_t DigestElements>
class MerkleTreeMmcs;

template <class F, class Word, std::size_t DigestElements>
using MerkleDigest = std::array<Word, DigestElements>;

template <class F, class Word, class Hasher, class Compressor,
          std::size_t Arity, std::size_t DigestElements>
class MerkleTreeMmcs {
  static_assert(Arity == 2,
                "the selected proof path uses binary Merkle compression");

 public:
  using Value = F;
  using Digest = MerkleDigest<F, Word, DigestElements>;
  using Commitment = p3_symmetric::MerkleCap<F, Digest>;
  using Proof = std::vector<Digest>;
  using MultiProof = PrunedMerklePaths<Digest>;
  using Error = MerkleTreeError;

  MerkleTreeMmcs(Hasher hasher, Compressor compressor,
                 std::size_t cap_height)
      : hasher_(std::move(hasher)), compressor_(std::move(compressor)),
        cap_height_(cap_height) {}

  [[nodiscard]] std::size_t cap_height() const noexcept {
    return cap_height_;
  }

  template <p3_matrix::Matrix M>
    requires std::same_as<p3_matrix::matrix_value_t<M>, F>
  auto commit(std::vector<M> inputs) const
      -> std::pair<Commitment,
                   MerkleTree<F, Word, M, Hasher, Compressor, Arity,
                              DigestElements>> {
    using Tree = MerkleTree<F, Word, M, Hasher, Compressor, Arity,
                            DigestElements>;
    Tree tree(hasher_, compressor_, std::move(inputs));
    const std::size_t effective_cap =
        std::min(cap_height_, tree.num_layers() - 1);
    Commitment commitment = tree.cap(effective_cap);
    return {std::move(commitment), std::move(tree)};
  }

  template <p3_matrix::Matrix M>
  p3_commit::BatchOpening<F, MerkleTreeMmcs>
  open_batch(std::size_t index,
             const MerkleTree<F, Word, M, Hasher, Compressor, Arity,
                              DigestElements> &tree) const {
    const std::size_t max_height = max_tree_height(tree);
    if (index >= max_height)
      throw std::out_of_range("Merkle opening index out of bounds");
    auto opened_values = open_rows(index, tree);
    const std::size_t proof_levels = proof_level_count(tree.num_layers());
    Proof proof;
    proof.reserve(proof_levels);
    std::size_t node = index;
    for (std::size_t level = 0; level < proof_levels; ++level) {
      proof.push_back(tree.digest_layers()[level][node ^ 1U]);
      node /= 2;
    }
    return {std::move(opened_values), std::move(proof)};
  }

  template <p3_matrix::Matrix M>
  std::vector<const M *> get_matrices(
      const MerkleTree<F, Word, M, Hasher, Compressor, Arity,
                       DigestElements> &tree) const {
    std::vector<const M *> result;
    result.reserve(tree.leaves().size());
    for (const M &matrix : tree.leaves())
      result.push_back(&matrix);
    return result;
  }

  std::expected<void, Error> verify_batch(
      const Commitment &commitment,
      std::span<const p3_matrix::Dimensions> dimensions, std::size_t index,
      p3_commit::BatchOpeningRef<F, MerkleTreeMmcs> opening) const {
    if (dimensions.size() != opening.opened_values.size())
      return std::unexpected(
          Error{.code = MerkleTreeErrorCode::WrongBatchSize});
    std::vector<std::size_t> heights;
    heights.reserve(dimensions.size());
    for (const auto dimension : dimensions)
      heights.push_back(dimension.height);
    const auto max_height_result =
        validate_commit_reachable_heights(heights);
    if (!max_height_result)
      return std::unexpected(max_height_result.error());
    const std::size_t max_height = *max_height_result;
    if (index >= max_height)
      return std::unexpected(Error{
          .code = MerkleTreeErrorCode::IndexOutOfBounds,
          .max_height = max_height,
          .index = index,
      });
    const auto width_result = check_widths<F>(dimensions, opening.opened_values);
    if (!width_result)
      return std::unexpected(width_result.error());

    const auto schedule = proof_arity_schedule(dimensions);
    if (!schedule)
      return std::unexpected(schedule.error());
    if (opening.opening_proof.size() != schedule->size())
      return std::unexpected(Error{
          .code = MerkleTreeErrorCode::WrongHeight,
          .expected = schedule->size(),
          .got = opening.opening_proof.size(),
      });

    auto sorted = sorted_matrix_indices(dimensions);
    std::size_t consumed = 0;
    const std::size_t leaf_power = next_power_of_two(max_height);
    std::vector<std::size_t> leaf_matrices;
    while (consumed < sorted.size() &&
           next_power_of_two(dimensions[sorted[consumed]].height) == leaf_power)
      leaf_matrices.push_back(sorted[consumed++]);
    Digest digest = hash_opened_rows(opening.opened_values, leaf_matrices);
    std::size_t current_padded = padded_len(max_height, Arity);
    std::size_t node = index;

    for (std::size_t level = 0; level < schedule->size(); ++level) {
      const Digest &sibling = opening.opening_proof[level];
      digest = (node & 1U) == 0
                   ? compressor_.compress(std::array<Digest, 2>{digest, sibling})
                   : compressor_.compress(std::array<Digest, 2>{sibling, digest});
      node /= 2;
      const std::size_t logical_next = current_padded / 2;
      current_padded = padded_len(logical_next, Arity);
      const std::size_t target_power = next_power_of_two(logical_next);
      std::vector<std::size_t> injected;
      while (consumed < sorted.size() &&
             next_power_of_two(dimensions[sorted[consumed]].height) ==
                 target_power)
        injected.push_back(sorted[consumed++]);
      if (!injected.empty()) {
        const Digest rows =
            hash_opened_rows(opening.opened_values, injected);
        digest = compressor_.compress(std::array<Digest, 2>{digest, rows});
      }
    }
    if (node >= commitment.num_roots() || commitment[node] != digest)
      return std::unexpected(
          Error{.code = MerkleTreeErrorCode::CapMismatch});
    return {};
  }

  template <p3_matrix::Matrix M>
  auto open_multi_batch(
      std::span<const std::size_t> indices,
      const MerkleTree<F, Word, M, Hasher, Compressor, Arity,
                       DigestElements> &tree) const
      -> std::pair<std::vector<std::vector<std::vector<F>>>, MultiProof> {
    const std::size_t max_height = max_tree_height(tree);
    const std::size_t log_max =
        p3_util::log2_ceil_usize(max_height);
    std::vector<std::vector<std::vector<F>>> values(indices.size());
    for (auto &opening : values)
      opening.reserve(tree.leaves().size());
    for (const M &matrix : tree.leaves()) {
      const std::size_t reduction =
          log_max - p3_util::log2_ceil_usize(matrix.height());
      std::vector<std::size_t> reduced_indices;
      reduced_indices.reserve(indices.size());
      for (const std::size_t index : indices) {
        if (index >= max_height)
          throw std::out_of_range(
              "Merkle opening index out of bounds");
        reduced_indices.push_back(index >> reduction);
      }
      if constexpr (requires {
                      matrix.read_rows(
                          std::span<const std::size_t>{});
                    }) {
        auto rows = matrix.read_rows(reduced_indices);
        for (std::size_t i = 0; i < rows.size(); ++i)
          values[i].push_back(std::move(rows[i]));
      } else {
        for (std::size_t i = 0; i < reduced_indices.size(); ++i)
          values[i].push_back(
              p3_matrix::row(matrix, reduced_indices[i]));
      }
    }
    std::vector<MerkleAuthPath<Digest>> paths;
    paths.reserve(indices.size());
    for (const std::size_t index : indices) {
      const std::size_t proof_levels =
          proof_level_count(tree.num_layers());
      Proof proof;
      proof.reserve(proof_levels);
      std::size_t node = index;
      for (std::size_t level = 0; level < proof_levels; ++level) {
        proof.push_back(tree.digest_layers()[level][node ^ 1U]);
        node /= 2;
      }
      paths.push_back({index, std::move(proof)});
    }
    const std::size_t levels = proof_level_count(tree.num_layers());
    const std::vector<std::size_t> schedule(levels, Arity);
    return {std::move(values), prune_paths<Digest>(schedule, paths)};
  }

  std::expected<void, Error> verify_multi_batch(
      const Commitment &commitment,
      std::span<const p3_matrix::Dimensions> dimensions,
      std::span<const std::size_t> indices,
      std::span<const std::vector<std::vector<F>>> opened_values,
      const MultiProof &proof) const {
    if (indices.size() != opened_values.size())
      return std::unexpected(
          Error{.code = MerkleTreeErrorCode::WrongBatchSize});
    const auto schedule_result = proof_arity_schedule(dimensions);
    if (!schedule_result)
      return std::unexpected(schedule_result.error());
    const auto &schedule = *schedule_result;

    if (indices.empty()) {
      if (proof.sibling_hashes.empty())
        return {};
      return std::unexpected(Error{
          .code = MerkleTreeErrorCode::PrunedSiblingCountMismatch,
          .expected = 0,
          .got = proof.sibling_hashes.size(),
      });
    }

    std::vector<std::size_t> heights;
    for (const auto dimension : dimensions)
      heights.push_back(dimension.height);
    const auto max_result = validate_commit_reachable_heights(heights);
    if (!max_result)
      return std::unexpected(max_result.error());
    const std::size_t max_height = *max_result;

    std::vector<std::size_t> sorted_unique(indices.begin(), indices.end());
    std::ranges::sort(sorted_unique);
    sorted_unique.erase(
        std::unique(sorted_unique.begin(), sorted_unique.end()),
        sorted_unique.end());
    if (sorted_unique.back() >= max_height)
      return std::unexpected(Error{
          .code = MerkleTreeErrorCode::IndexOutOfBounds,
          .max_height = max_height,
          .index = sorted_unique.back(),
      });

    std::vector<std::size_t> representatives(sorted_unique.size());
    std::vector<bool> assigned(sorted_unique.size(), false);
    for (std::size_t original = 0; original < indices.size(); ++original) {
      const auto position = std::lower_bound(sorted_unique.begin(),
                                             sorted_unique.end(),
                                             indices[original]);
      const std::size_t slot =
          static_cast<std::size_t>(position - sorted_unique.begin());
      if (!assigned[slot]) {
        representatives[slot] = original;
        assigned[slot] = true;
      } else if (opened_values[representatives[slot]] !=
                 opened_values[original]) {
        return std::unexpected(Error{
            .code = MerkleTreeErrorCode::InconsistentDuplicateOpenings,
            .slot = slot,
        });
      }
    }
    for (const std::size_t representative : representatives) {
      if (opened_values[representative].size() != dimensions.size())
        return std::unexpected(
            Error{.code = MerkleTreeErrorCode::WrongBatchSize});
      const auto width = check_widths<F>(dimensions,
                                        opened_values[representative]);
      if (!width)
        return std::unexpected(width.error());
    }

    const auto restored = restore_paths(
        proof, sorted_unique, schedule, Digest{});
    if (!restored)
      return std::unexpected(restored.error());

    auto sorted_matrices = sorted_matrix_indices(dimensions);
    std::size_t consumed = 0;
    const std::size_t leaf_power = next_power_of_two(max_height);
    std::vector<std::size_t> leaf_matrices;
    while (consumed < sorted_matrices.size() &&
           next_power_of_two(dimensions[sorted_matrices[consumed]].height) ==
               leaf_power)
      leaf_matrices.push_back(sorted_matrices[consumed++]);

    struct Node {
      std::size_t index;
      Digest digest;
      std::size_t lead;
      std::vector<std::size_t> members;
      std::size_t sibling_cursor;
    };
    std::vector<Node> nodes;
    nodes.reserve(sorted_unique.size());
    for (std::size_t slot = 0; slot < sorted_unique.size(); ++slot) {
      nodes.push_back(Node{
          sorted_unique[slot],
          hash_opened_rows(opened_values[representatives[slot]],
                           leaf_matrices),
          slot,
          {slot},
          0,
      });
    }

    std::size_t current_padded = padded_len(max_height, Arity);
    for (std::size_t level = 0; level < schedule.size(); ++level) {
      std::vector<Node> parents;
      std::size_t i = 0;
      while (i < nodes.size()) {
        const std::size_t parent_index = nodes[i].index / 2;
        const std::size_t lead = nodes[i].lead;
        const std::size_t lead_pos = nodes[i].index & 1U;
        const std::size_t cursor = nodes[i].sibling_cursor;
        std::array<Digest, 2> children{};
        std::vector<std::size_t> members;
        children[lead_pos] = nodes[i].digest;
        members.insert(members.end(), nodes[i].members.begin(),
                       nodes[i].members.end());
        std::size_t j = i + 1;
        if (j < nodes.size() && nodes[j].index / 2 == parent_index) {
          children[nodes[j].index & 1U] = nodes[j].digest;
          members.insert(members.end(), nodes[j].members.begin(),
                         nodes[j].members.end());
          ++j;
        } else {
          children[lead_pos ^ 1U] = restored->at(lead).siblings.at(cursor);
        }
        parents.push_back(Node{
            parent_index,
            compressor_.compress(children),
            lead,
            std::move(members),
            cursor + 1,
        });
        i = j;
      }
      nodes = std::move(parents);

      const std::size_t logical_next = current_padded / 2;
      current_padded = padded_len(logical_next, Arity);
      const std::size_t target_power = next_power_of_two(logical_next);
      std::vector<std::size_t> injected;
      while (consumed < sorted_matrices.size() &&
             next_power_of_two(
                 dimensions[sorted_matrices[consumed]].height) == target_power)
        injected.push_back(sorted_matrices[consumed++]);
      if (!injected.empty()) {
        for (Node &node : nodes) {
          const auto &lead_rows = opened_values[representatives[node.lead]];
          for (const std::size_t member : node.members) {
            const auto &member_rows = opened_values[representatives[member]];
            for (const std::size_t matrix : injected) {
              if (member_rows[matrix] != lead_rows[matrix])
                return std::unexpected(Error{
                    .code = MerkleTreeErrorCode::InconsistentGroupOpening,
                    .matrix = matrix,
                    .slot = member,
                });
            }
          }
          const Digest rows = hash_opened_rows(lead_rows, injected);
          node.digest = compressor_.compress(
              std::array<Digest, 2>{node.digest, rows});
        }
      }
    }

    for (const Node &node : nodes) {
      if (node.index >= commitment.num_roots() ||
          commitment[node.index] != node.digest)
        return std::unexpected(
            Error{.code = MerkleTreeErrorCode::CapMismatch});
    }
    return {};
  }

  std::expected<std::vector<std::size_t>, Error>
  proof_arity_schedule(
      std::span<const p3_matrix::Dimensions> dimensions) const {
    std::vector<std::size_t> heights;
    heights.reserve(dimensions.size());
    for (const auto dimension : dimensions)
      heights.push_back(dimension.height);
    const auto max_result = validate_commit_reachable_heights(heights);
    if (!max_result)
      return std::unexpected(max_result.error());
    std::size_t layer_size = padded_len(*max_result, Arity);
    std::vector<std::size_t> schedule;
    while (layer_size > 1) {
      schedule.push_back(Arity);
      layer_size = padded_len(layer_size / Arity, Arity);
    }
    const std::size_t effective_cap =
        std::min(cap_height_, schedule.size());
    schedule.resize(schedule.size() - effective_cap);
    return schedule;
  }

  std::expected<ArityAndPositions, Error>
  replay_arity_and_positions(
      std::span<const p3_matrix::Dimensions> dimensions,
      std::size_t index, std::size_t proof_length) const {
    const auto schedule = proof_arity_schedule(dimensions);
    if (!schedule)
      return std::unexpected(schedule.error());
    std::vector<std::size_t> heights;
    for (const auto dimension : dimensions)
      heights.push_back(dimension.height);
    const auto max_result = validate_commit_reachable_heights(heights);
    if (!max_result)
      return std::unexpected(max_result.error());
    if (index >= *max_result)
      return std::unexpected(Error{
          .code = MerkleTreeErrorCode::IndexOutOfBounds,
          .max_height = *max_result,
          .index = index,
      });
    if (proof_length != schedule->size())
      return std::unexpected(Error{
          .code = MerkleTreeErrorCode::WrongHeight,
          .expected = schedule->size(),
          .got = proof_length,
      });
    ArityAndPositions result{*schedule, {}};
    result.query_positions.reserve(schedule->size());
    for (const std::size_t arity : *schedule) {
      result.query_positions.push_back(index % arity);
      index /= arity;
    }
    return result;
  }

 private:
  template <p3_matrix::Matrix M>
  std::size_t max_tree_height(
      const MerkleTree<F, Word, M, Hasher, Compressor, Arity,
                       DigestElements> &tree) const {
    std::size_t result = 0;
    for (const M &matrix : tree.leaves())
      result = std::max(result, matrix.height());
    return result;
  }

  std::size_t proof_level_count(std::size_t tree_layers) const {
    const std::size_t total = tree_layers - 1;
    return total - std::min(cap_height_, total);
  }

  template <p3_matrix::Matrix M>
  std::vector<std::vector<F>> open_rows(
      std::size_t index,
      const MerkleTree<F, Word, M, Hasher, Compressor, Arity,
                       DigestElements> &tree) const {
    const std::size_t max_height = max_tree_height(tree);
    const std::size_t log_max = p3_util::log2_ceil_usize(max_height);
    std::vector<std::vector<F>> result;
    result.reserve(tree.leaves().size());
    for (const M &matrix : tree.leaves()) {
      const std::size_t reduced =
          index >> (log_max - p3_util::log2_ceil_usize(matrix.height()));
      if constexpr (requires {
                      matrix.read_rows(
                          std::span<const std::size_t>{});
                    }) {
        const std::array<std::size_t, 1> indices{reduced};
        auto rows = matrix.read_rows(indices);
        result.push_back(std::move(rows.front()));
      } else {
        result.push_back(p3_matrix::row(matrix, reduced));
      }
    }
    return result;
  }

  static std::vector<std::size_t> sorted_matrix_indices(
      std::span<const p3_matrix::Dimensions> dimensions) {
    std::vector<std::size_t> result(dimensions.size());
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = i;
    std::stable_sort(result.begin(), result.end(),
                     [&](std::size_t a, std::size_t b) {
      return dimensions[a].height > dimensions[b].height;
    });
    return result;
  }

  template <class Rows>
  Digest hash_opened_rows(const Rows &rows,
                          std::span<const std::size_t> matrices) const {
    std::vector<F> values;
    for (const std::size_t matrix : matrices)
      values.insert(values.end(), rows[matrix].begin(), rows[matrix].end());
    return hasher_.hash_iter(std::span<const F>(values));
  }

  Hasher hasher_;
  Compressor compressor_;
  std::size_t cap_height_;
};

} // namespace p3_merkle_tree

namespace p3_commit {

template <class F, class Word, class Hasher, class Compressor,
          std::size_t Arity, std::size_t DigestElements>
struct mmcs_traits<
    p3_merkle_tree::MerkleTreeMmcs<F, Word, Hasher, Compressor, Arity,
                                   DigestElements>,
    F> {
  using Scheme = p3_merkle_tree::MerkleTreeMmcs<
      F, Word, Hasher, Compressor, Arity, DigestElements>;
  using Commitment = typename Scheme::Commitment;
  using Proof = typename Scheme::Proof;
  using MultiProof = typename Scheme::MultiProof;
  using Error = typename Scheme::Error;
  template <class M>
  using ProverData = p3_merkle_tree::MerkleTree<
      F, Word, M, Hasher, Compressor, Arity, DigestElements>;
};

} // namespace p3_commit
