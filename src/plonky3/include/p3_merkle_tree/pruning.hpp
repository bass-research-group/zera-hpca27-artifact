#pragma once

#include "p3_merkle_tree/error.hpp"
#include "p3_util/expected.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace p3_merkle_tree {

template <class Digest> struct MerkleAuthPath {
  std::size_t leaf_index{};
  std::vector<Digest> siblings;
  friend bool operator==(const MerkleAuthPath &,
                         const MerkleAuthPath &) = default;
};

template <class Digest> struct PrunedMerklePaths {
  std::vector<Digest> sibling_hashes;
  friend bool operator==(const PrunedMerklePaths &,
                         const PrunedMerklePaths &) = default;
};

namespace detail {

struct FrontierNode {
  std::size_t index;
  std::size_t lead;
};

template <class Visitor>
void walk_frontier(std::span<const std::size_t> sorted_unique,
                   std::span<const std::size_t> arity_schedule,
                   Visitor &&visit) {
  if (sorted_unique.empty())
    return;
  std::vector<FrontierNode> nodes;
  nodes.reserve(sorted_unique.size());
  for (std::size_t slot = 0; slot < sorted_unique.size(); ++slot)
    nodes.push_back({sorted_unique[slot], slot});
  std::vector<FrontierNode> parents;
  parents.reserve(nodes.size());

  for (std::size_t level = 0; level < arity_schedule.size(); ++level) {
    const std::size_t arity = arity_schedule[level];
    parents.clear();
    std::size_t i = 0;
    while (i < nodes.size()) {
      const std::size_t group = nodes[i].index / arity;
      const std::size_t group_start = group * arity;
      const std::size_t lead = nodes[i].lead;
      const std::size_t lead_pos = nodes[i].index - group_start;
      std::size_t member = i;
      for (std::size_t child = 0; child < arity; ++child) {
        if (member < nodes.size() &&
            nodes[member].index == group_start + child) {
          ++member;
        } else {
          visit(level, lead, lead_pos, child);
        }
      }
      parents.push_back({group, lead});
      i = member;
    }
    nodes.swap(parents);
  }
}

inline std::size_t sibling_offset(std::size_t child,
                                  std::size_t lead_pos) {
  return child < lead_pos ? child : child - 1;
}

inline std::vector<std::size_t>
chunk_bases(std::span<const std::size_t> schedule) {
  std::vector<std::size_t> bases(schedule.size() + 1, 0);
  for (std::size_t i = 0; i < schedule.size(); ++i)
    bases[i + 1] = bases[i] + schedule[i] - 1;
  return bases;
}

} // namespace detail

template <class Digest>
PrunedMerklePaths<Digest>
prune_paths(std::span<const std::size_t> arity_schedule,
            std::span<const MerkleAuthPath<Digest>> paths) {
  std::vector<std::size_t> order(paths.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  std::ranges::sort(order, {}, [&](std::size_t i) {
    return paths[i].leaf_index;
  });
  order.erase(std::unique(order.begin(), order.end(),
                          [&](std::size_t a, std::size_t b) {
                            return paths[a].leaf_index == paths[b].leaf_index;
                          }),
              order.end());

  std::vector<std::size_t> sorted_unique;
  sorted_unique.reserve(order.size());
  for (const std::size_t path : order)
    sorted_unique.push_back(paths[path].leaf_index);
  const auto bases = detail::chunk_bases(arity_schedule);

  PrunedMerklePaths<Digest> result;
  detail::walk_frontier(sorted_unique, arity_schedule,
                        [&](std::size_t level, std::size_t lead,
                            std::size_t lead_pos, std::size_t child) {
    const auto &siblings = paths[order[lead]].siblings;
    result.sibling_hashes.push_back(
        siblings.at(bases[level] +
                    detail::sibling_offset(child, lead_pos)));
  });
  return result;
}

template <class Digest>
std::expected<std::vector<MerkleAuthPath<Digest>>, MerkleTreeError>
restore_paths(const PrunedMerklePaths<Digest> &pruned,
              std::span<const std::size_t> sorted_unique,
              std::span<const std::size_t> arity_schedule,
              Digest default_digest = {}) {
  const auto bases = detail::chunk_bases(arity_schedule);
  const std::size_t full_sibling_count = bases.back();
  std::vector<MerkleAuthPath<Digest>> restored;
  restored.reserve(sorted_unique.size());
  for (const std::size_t index : sorted_unique)
    restored.push_back(
        {index, std::vector<Digest>(full_sibling_count, default_digest)});

  std::size_t cursor = 0;
  bool short_proof = false;
  detail::walk_frontier(sorted_unique, arity_schedule,
                        [&](std::size_t level, std::size_t lead,
                            std::size_t lead_pos, std::size_t child) {
    if (cursor < pruned.sibling_hashes.size()) {
      restored[lead].siblings[
          bases[level] + detail::sibling_offset(child, lead_pos)] =
          pruned.sibling_hashes[cursor];
    } else {
      short_proof = true;
    }
    ++cursor;
  });
  if (short_proof || cursor != pruned.sibling_hashes.size()) {
    return std::unexpected(MerkleTreeError{
        .code = MerkleTreeErrorCode::PrunedSiblingCountMismatch,
        .expected = cursor,
        .got = pruned.sibling_hashes.size(),
    });
  }
  return restored;
}

} // namespace p3_merkle_tree
