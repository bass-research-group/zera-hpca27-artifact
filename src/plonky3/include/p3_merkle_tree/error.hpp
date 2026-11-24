#pragma once

#include <cstddef>
#include <string>

namespace p3_merkle_tree {

enum class MerkleTreeErrorCode {
  WrongBatchSize,
  WrongWidth,
  WrongHeight,
  IncompatibleHeights,
  IndexOutOfBounds,
  EmptyBatch,
  CapMismatch,
  PrunedSiblingCountMismatch,
  InconsistentDuplicateOpenings,
  InconsistentGroupOpening,
};

struct MerkleTreeError {
  MerkleTreeErrorCode code{};
  std::size_t matrix{};
  std::size_t expected{};
  std::size_t got{};
  std::size_t height{};
  std::size_t max_height{};
  std::size_t bits_reduced{};
  std::size_t index{};
  std::size_t slot{};

  [[nodiscard]] std::string message() const {
    switch (code) {
    case MerkleTreeErrorCode::WrongBatchSize:
      return "wrong batch size";
    case MerkleTreeErrorCode::WrongWidth:
      return "wrong opened row width";
    case MerkleTreeErrorCode::WrongHeight:
      return "wrong Merkle authentication path height";
    case MerkleTreeErrorCode::IncompatibleHeights:
      return "matrix height is not reachable from the tallest matrix";
    case MerkleTreeErrorCode::IndexOutOfBounds:
      return "Merkle leaf index is out of bounds";
    case MerkleTreeErrorCode::EmptyBatch:
      return "cannot commit to an empty matrix batch";
    case MerkleTreeErrorCode::CapMismatch:
      return "computed digest does not match the Merkle cap";
    case MerkleTreeErrorCode::PrunedSiblingCountMismatch:
      return "pruned Merkle proof has the wrong number of siblings";
    case MerkleTreeErrorCode::InconsistentDuplicateOpenings:
      return "duplicate Merkle queries disagree on opened rows";
    case MerkleTreeErrorCode::InconsistentGroupOpening:
      return "merged Merkle queries disagree on an injected row";
    }
    return "unknown Merkle tree error";
  }

  friend bool operator==(const MerkleTreeError &,
                         const MerkleTreeError &) = default;
};

} // namespace p3_merkle_tree
