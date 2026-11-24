#pragma once

#include "p3_merkle_tree/geometry.hpp"
#include "p3_matrix/matrix.hpp"
#include "p3_symmetric/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_merkle_tree {

template <class F, class Word, p3_matrix::Matrix M, class Hasher,
          class Compressor, std::size_t Arity, std::size_t DigestElements>
  requires std::same_as<p3_matrix::matrix_value_t<M>, F>
class MerkleTree {
 public:
  using Digest = std::array<Word, DigestElements>;

  MerkleTree(const Hasher &hasher, const Compressor &compressor,
             std::vector<M> leaves)
      : leaves_(std::move(leaves)) {
    static_assert(Arity == 2,
                  "the selected proof path uses binary Merkle compression");
    std::vector<std::size_t> heights;
    heights.reserve(leaves_.size());
    for (const M &matrix : leaves_)
      heights.push_back(matrix.height());
    const std::size_t max_height =
        validate_commit_reachable_heights_or_throw(heights);

    if constexpr (requires {
                    hasher.take_precomputed_digest_layers(leaves_);
                    Hasher::template
                        supports_precomputed_compressor<Compressor>();
                  }) {
      if constexpr (Hasher::template
                        supports_precomputed_compressor<Compressor>()) {
        auto precomputed =
            hasher.take_precomputed_digest_layers(leaves_);
        if (precomputed) {
          digest_layers_ = std::move(*precomputed);
          arity_schedule_.assign(digest_layers_.size() - 1, Arity);
          return;
        }
      }
    }

    std::vector<std::size_t> remaining(leaves_.size());
    for (std::size_t i = 0; i < remaining.size(); ++i)
      remaining[i] = i;
    std::stable_sort(remaining.begin(), remaining.end(),
                     [&](std::size_t a, std::size_t b) {
      return leaves_[a].height() > leaves_[b].height();
    });

    std::size_t consumed = 0;
    while (consumed < remaining.size() &&
           leaves_[remaining[consumed]].height() == max_height)
      ++consumed;
    std::vector<std::size_t> tallest(remaining.begin(),
                                     remaining.begin() +
                                         static_cast<std::ptrdiff_t>(consumed));

    std::vector<Digest> first(padded_len(max_height, Arity), Digest{});
    constexpr std::size_t hash_lanes =
#if defined(__AVX2__)
        4;
#else
        2;
#endif
    std::size_t leftover_start = 0;
    if constexpr (requires(
                      const Hasher &batch_hasher,
                      const std::array<std::span<const F>, hash_lanes>
                          &batch_inputs) {
                    { batch_hasher.hash_iter_batch(batch_inputs) }
                        -> std::same_as<
                            std::array<Digest, hash_lanes>>;
                  }) {
      const std::size_t batches = max_height / hash_lanes;
      leftover_start = batches * hash_lanes;
      hash_rows_batch_parallel<hash_lanes>(
          hasher, tallest, first.data(), batches);
    }
    hash_rows_parallel(hasher, tallest, first.data(), leftover_start,
                       max_height - leftover_start);
    digest_layers_.push_back(std::move(first));

    while (digest_layers_.back().size() > 1) {
      const auto &previous = digest_layers_.back();
      const std::size_t raw_next = previous.size() / Arity;
      const std::size_t target_power = next_power_of_two(raw_next);
      std::vector<std::size_t> injected;
      while (consumed < remaining.size() &&
             next_power_of_two(leaves_[remaining[consumed]].height()) ==
                 target_power) {
        injected.push_back(remaining[consumed++]);
      }

      std::vector<Digest> next(padded_len(raw_next, Arity), Digest{});
      // Compression groups are independent within a layer. The helper
      // synchronizes before the next layer consumes these digests.
      compress_layer_parallel(hasher, compressor, previous, injected,
                              next.data(), raw_next);
      arity_schedule_.push_back(Arity);
      digest_layers_.push_back(std::move(next));
    }
    if (consumed != remaining.size())
      throw std::logic_error("not all matrices were injected into Merkle tree");
  }

  [[nodiscard]] p3_symmetric::Hash<F, Word, DigestElements> root() const {
    return p3_symmetric::Hash<F, Word, DigestElements>(
        digest_layers_.back().front());
  }

  [[nodiscard]] p3_symmetric::MerkleCap<F, Digest>
  cap(std::size_t cap_height) const {
    if (cap_height >= digest_layers_.size())
      throw std::out_of_range("Merkle cap height exceeds tree depth");
    const std::size_t layer_index =
        digest_layers_.size() - 1 - cap_height;
    const std::size_t cap_length = std::min(
        std::size_t{1} << cap_height,
        digest_layers_[layer_index].size());
    return p3_symmetric::MerkleCap<F, Digest>(std::vector<Digest>(
        digest_layers_[layer_index].begin(),
        digest_layers_[layer_index].begin() +
            static_cast<std::ptrdiff_t>(cap_length)));
  }

  [[nodiscard]] std::size_t num_layers() const noexcept {
    return digest_layers_.size();
  }
  [[nodiscard]] const std::vector<M> &leaves() const noexcept {
    return leaves_;
  }
  [[nodiscard]] const std::vector<std::vector<Digest>> &
  digest_layers() const noexcept {
    return digest_layers_;
  }
  [[nodiscard]] const std::vector<std::size_t> &
  arity_schedule() const noexcept {
    return arity_schedule_;
  }

 private:
  template <std::size_t Lanes>
  void hash_rows_batch_parallel(
      const Hasher &hasher, const std::vector<std::size_t> &matrices,
      Digest *output, std::size_t batch_count) const {
    cilk_for (std::ptrdiff_t batch_index = 0;
              batch_index != static_cast<std::ptrdiff_t>(batch_count);
              ++batch_index) {
      const std::size_t batch =
          static_cast<std::size_t>(batch_index);
      const std::size_t first_row = batch * Lanes;
      const auto digests =
          hash_rows_batch<Lanes>(hasher, matrices, first_row);
      for (std::size_t lane = 0; lane < Lanes; ++lane)
        output[first_row + lane] = digests[lane];
    }
  }

  void compress_layer_parallel(
      const Hasher &hasher, const Compressor &compressor,
      const std::vector<Digest> &previous,
      const std::vector<std::size_t> &injected, Digest *output,
      std::size_t node_count) const {
    cilk_for (std::ptrdiff_t node = 0;
              node != static_cast<std::ptrdiff_t>(node_count); ++node) {
      const std::size_t i = static_cast<std::size_t>(node);
      Digest digest = compressor.compress(
          std::array<Digest, 2>{previous[2 * i], previous[2 * i + 1]});
      if (!injected.empty()) {
        Digest rows_digest{};
        if (i < leaves_[injected.front()].height())
          rows_digest = hash_rows(hasher, injected, i);
        digest = compressor.compress(
            std::array<Digest, 2>{digest, rows_digest});
      }
      output[i] = digest;
    }
  }

  void hash_rows_parallel(
      const Hasher &hasher, const std::vector<std::size_t> &matrices,
      Digest *output, std::size_t first_row, std::size_t row_count) {
    constexpr std::size_t rows_per_task = 32;
    if (row_count <= rows_per_task) {
      for (std::size_t offset = 0; offset < row_count; ++offset) {
        const std::size_t row = first_row + offset;
        output[row] = hash_rows(hasher, matrices, row);
      }
      return;
    }
    const std::size_t left_count = row_count / 2;
    cilk_scope {
      cilk_spawn hash_rows_parallel(
          hasher, matrices, output, first_row, left_count);
      hash_rows_parallel(hasher, matrices, output,
                         first_row + left_count,
                         row_count - left_count);
    }
  }

  template <class Matrix>
  static void append_matrix_row(std::vector<F> &values,
                                const Matrix &matrix,
                                std::size_t row_index) {
    if constexpr (requires { matrix.row_slice(row_index); }) {
      const auto row = matrix.row_slice(row_index);
      values.insert(values.end(), row.begin(), row.end());
    } else if constexpr (requires { matrix.left(); matrix.right(); }) {
      append_matrix_row(values, matrix.left(), row_index);
      append_matrix_row(values, matrix.right(), row_index);
    } else {
      for (std::size_t column = 0; column < matrix.width(); ++column)
        values.push_back(matrix.at(row_index, column));
    }
  }

  void append_row(std::vector<F> &values, std::size_t matrix,
                  std::size_t row_index) const {
    append_matrix_row(values, leaves_[matrix], row_index);
  }

  template <std::size_t Lanes>
  std::array<Digest, Lanes> hash_rows_batch(
      const Hasher &hasher, std::span<const std::size_t> matrices,
      std::size_t first_row) const {
    if (matrices.size() == 1) {
      std::array<std::span<const F>, Lanes> inputs;
      for (std::size_t lane = 0; lane < Lanes; ++lane) {
        if constexpr (requires(const M &m) {
                        m.row_slice(first_row + lane);
                      }) {
          inputs[lane] =
              leaves_[matrices.front()].row_slice(first_row + lane);
        }
      }
      if constexpr (requires(const M &m) { m.row_slice(first_row); })
        return hasher.hash_iter_batch(inputs);
    }
    std::array<std::vector<F>, Lanes> values;
    std::size_t width = 0;
    for (const std::size_t matrix : matrices)
      width += leaves_[matrix].width();
    for (auto &lane_values : values)
      lane_values.reserve(width);
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      for (const std::size_t matrix : matrices)
        append_row(values[lane], matrix, first_row + lane);
    std::array<std::span<const F>, Lanes> inputs;
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      inputs[lane] = std::span<const F>(values[lane]);
    return hasher.hash_iter_batch(inputs);
  }

  Digest hash_rows(const Hasher &hasher,
                   std::span<const std::size_t> matrices,
                   std::size_t row_index) const {
    if (matrices.size() == 1) {
      if constexpr (requires(const M &m) { m.row_slice(row_index); })
        return hasher.hash_iter(
            leaves_[matrices.front()].row_slice(row_index));
    }
    std::vector<F> values;
    std::size_t width = 0;
    for (const std::size_t matrix : matrices)
      width += leaves_[matrix].width();
    values.reserve(width);
    for (const std::size_t matrix : matrices)
      append_row(values, matrix, row_index);
    return hasher.hash_iter(std::span<const F>(values));
  }

  std::vector<M> leaves_;
  std::vector<std::vector<Digest>> digest_layers_;
  std::vector<std::size_t> arity_schedule_;
};

} // namespace p3_merkle_tree
