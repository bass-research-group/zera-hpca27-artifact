#pragma once

#include "p3_commit/mmcs.hpp"
#include "p3_field/random.hpp"
#include "p3_merkle_tree/error.hpp"

#include <concepts>
#include <cstddef>
#include <expected>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_merkle_tree {

template <class F, class InnerMmcs, class Rng,
          std::size_t SaltElements = 4>
class MerkleTreeHidingMmcs;

template <class F, class InnerProof> struct HidingProof {
  std::vector<std::vector<F>> salts;
  InnerProof inner;
  friend bool operator==(const HidingProof &,
                         const HidingProof &) = default;
};

template <class F, class InnerMultiProof> struct HidingMultiProof {
  std::vector<std::vector<std::vector<F>>> salts;
  InnerMultiProof inner;
  friend bool operator==(const HidingMultiProof &,
                         const HidingMultiProof &) = default;
};

template <p3_matrix::Matrix M, class InnerData>
struct HidingProverData {
  InnerData inner;
};

template <class F, class InnerMmcs, class Rng,
          std::size_t SaltElements>
class MerkleTreeHidingMmcs {
 public:
  using Traits =
      p3_commit::mmcs_traits<MerkleTreeHidingMmcs, F>;
  using Error = typename Traits::Error;

  MerkleTreeHidingMmcs(InnerMmcs inner, Rng rng)
      : inner_(std::move(inner)), rng_(std::move(rng)) {}

  const InnerMmcs &inner() const { return inner_; }

  template <p3_matrix::Matrix M>
    requires std::same_as<p3_matrix::matrix_value_t<M>, F>
  auto commit(std::vector<M> inputs) const
      -> std::pair<typename Traits::Commitment,
                   typename Traits::template ProverData<M>> {
    using SaltMatrix = p3_matrix::RowMajorMatrix<F>;
    using SaltedMatrix = p3_matrix::HorizontalPair<M, SaltMatrix>;
    std::vector<SaltedMatrix> salted;
    salted.reserve(inputs.size());
    for (M &matrix : inputs) {
      std::vector<F> salts(matrix.height() * SaltElements);
      for (F &salt : salts)
        salt = p3_field::sample_field<F>(rng_);
      const std::size_t height = matrix.height();
      salted.emplace_back(
          std::move(matrix),
          SaltMatrix(std::move(salts), SaltElements));
      if (salted.back().height() != height)
        throw std::logic_error("salt matrix height mismatch");
    }
    auto [commitment, inner_data] =
        inner_.commit(std::move(salted));
    return {
        std::move(commitment),
        typename Traits::template ProverData<M>{
            std::move(inner_data)}};
  }

  template <p3_matrix::Matrix M>
  p3_commit::BatchOpening<F, MerkleTreeHidingMmcs>
  open_batch(
      std::size_t index,
      const typename Traits::template ProverData<M> &data) const {
    auto opening = inner_.open_batch(index, data.inner);
    typename Traits::Proof proof;
    proof.inner = std::move(opening.opening_proof);
    proof.salts.reserve(opening.opened_values.size());
    for (auto &row : opening.opened_values) {
      if (row.size() < SaltElements)
        throw std::logic_error(
            "salted Merkle row is shorter than its salt");
      auto split = row.end() -
          static_cast<std::ptrdiff_t>(SaltElements);
      proof.salts.emplace_back(split, row.end());
      row.erase(split, row.end());
    }
    return {std::move(opening.opened_values), std::move(proof)};
  }

  template <p3_matrix::Matrix M>
  std::vector<const M *> get_matrices(
      const typename Traits::template ProverData<M> &data) const {
    std::vector<const M *> result;
    const auto salted = inner_.get_matrices(data.inner);
    result.reserve(salted.size());
    for (const auto *matrix : salted)
      result.push_back(&matrix->left());
    return result;
  }

  std::expected<void, Error> verify_batch(
      const typename Traits::Commitment &commitment,
      std::span<const p3_matrix::Dimensions> dimensions,
      std::size_t index,
      p3_commit::BatchOpeningRef<F, MerkleTreeHidingMmcs>
          opening) const {
    if (dimensions.size() != opening.opened_values.size() ||
        dimensions.size() != opening.opening_proof.salts.size())
      return wrong_batch();
    std::vector<std::vector<F>> salted;
    salted.reserve(dimensions.size());
    std::vector<p3_matrix::Dimensions> salted_dimensions;
    salted_dimensions.reserve(dimensions.size());
    for (std::size_t matrix = 0; matrix < dimensions.size();
         ++matrix) {
      if (opening.opened_values[matrix].size() !=
          dimensions[matrix].width)
        return wrong_width(
            matrix, dimensions[matrix].width,
            opening.opened_values[matrix].size());
      if (opening.opening_proof.salts[matrix].size() !=
          SaltElements)
        return wrong_width(
            matrix, SaltElements,
            opening.opening_proof.salts[matrix].size());
      salted.push_back(opening.opened_values[matrix]);
      salted.back().insert(
          salted.back().end(),
          opening.opening_proof.salts[matrix].begin(),
          opening.opening_proof.salts[matrix].end());
      salted_dimensions.push_back(
          {dimensions[matrix].width + SaltElements,
           dimensions[matrix].height});
    }
    return inner_.verify_batch(
        commitment, salted_dimensions, index,
        p3_commit::BatchOpeningRef<F, InnerMmcs>(
            salted, opening.opening_proof.inner));
  }

  template <p3_matrix::Matrix M>
  auto open_multi_batch(
      std::span<const std::size_t> indices,
      const typename Traits::template ProverData<M> &data) const
      -> std::pair<
          std::vector<std::vector<std::vector<F>>>,
          typename Traits::MultiProof> {
    auto [values, inner_proof] =
        inner_.open_multi_batch(indices, data.inner);
    typename Traits::MultiProof proof;
    proof.inner = std::move(inner_proof);
    proof.salts.resize(values.size());
    for (std::size_t query = 0; query < values.size(); ++query) {
      proof.salts[query].reserve(values[query].size());
      for (auto &row : values[query]) {
        if (row.size() < SaltElements)
          throw std::logic_error(
              "salted Merkle row is shorter than its salt");
        auto split = row.end() -
            static_cast<std::ptrdiff_t>(SaltElements);
        proof.salts[query].emplace_back(split, row.end());
        row.erase(split, row.end());
      }
    }
    return {std::move(values), std::move(proof)};
  }

  std::expected<void, Error> verify_multi_batch(
      const typename Traits::Commitment &commitment,
      std::span<const p3_matrix::Dimensions> dimensions,
      std::span<const std::size_t> indices,
      std::span<const std::vector<std::vector<F>>> opened_values,
      const typename Traits::MultiProof &proof) const {
    if (opened_values.size() != indices.size() ||
        proof.salts.size() != indices.size())
      return wrong_batch();
    std::vector<std::vector<std::vector<F>>> salted;
    salted.reserve(opened_values.size());
    for (std::size_t query = 0; query < opened_values.size();
         ++query) {
      if (opened_values[query].size() != dimensions.size() ||
          proof.salts[query].size() != dimensions.size())
        return wrong_batch();
      std::vector<std::vector<F>> rows;
      rows.reserve(dimensions.size());
      for (std::size_t matrix = 0; matrix < dimensions.size();
           ++matrix) {
        if (opened_values[query][matrix].size() !=
            dimensions[matrix].width)
          return wrong_width(
              matrix, dimensions[matrix].width,
              opened_values[query][matrix].size());
        if (proof.salts[query][matrix].size() != SaltElements)
          return wrong_width(
              matrix, SaltElements,
              proof.salts[query][matrix].size());
        rows.push_back(opened_values[query][matrix]);
        rows.back().insert(
            rows.back().end(),
            proof.salts[query][matrix].begin(),
            proof.salts[query][matrix].end());
      }
      salted.push_back(std::move(rows));
    }
    std::vector<p3_matrix::Dimensions> salted_dimensions;
    for (const auto dimension : dimensions)
      salted_dimensions.push_back(
          {dimension.width + SaltElements, dimension.height});
    return inner_.verify_multi_batch(
        commitment, salted_dimensions, indices, salted,
        proof.inner);
  }

 private:
  static std::expected<void, Error> wrong_batch() {
    return std::unexpected(Error{
        .code = MerkleTreeErrorCode::WrongBatchSize});
  }
  static std::expected<void, Error>
  wrong_width(std::size_t matrix, std::size_t expected,
              std::size_t got) {
    return std::unexpected(Error{
        .code = MerkleTreeErrorCode::WrongWidth,
        .matrix = matrix,
        .expected = expected,
        .got = got});
  }

  InnerMmcs inner_;
  mutable Rng rng_;
};

} // namespace p3_merkle_tree

namespace p3_commit {

template <class F, class InnerMmcs, class Rng,
          std::size_t SaltElements>
struct mmcs_traits<
    p3_merkle_tree::MerkleTreeHidingMmcs<
        F, InnerMmcs, Rng, SaltElements>,
    F> {
  using Scheme = p3_merkle_tree::MerkleTreeHidingMmcs<
      F, InnerMmcs, Rng, SaltElements>;
  using InnerTraits = mmcs_traits<InnerMmcs, F>;
  using Commitment = typename InnerTraits::Commitment;
  struct Proof
      : p3_merkle_tree::HidingProof<
            F, typename InnerTraits::Proof> {
    using inner_type = typename InnerTraits::Proof;
  };
  struct MultiProof
      : p3_merkle_tree::HidingMultiProof<
            F, typename InnerTraits::MultiProof> {};
  using Error = typename InnerTraits::Error;
  template <class M>
  using ProverData = p3_merkle_tree::HidingProverData<
      M, typename InnerTraits::template ProverData<
             p3_matrix::HorizontalPair<
                 M, p3_matrix::RowMajorMatrix<F>>>>;
};

} // namespace p3_commit
