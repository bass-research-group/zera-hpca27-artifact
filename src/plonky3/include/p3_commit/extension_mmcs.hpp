#pragma once

#include "mmcs.hpp"
#include "p3_field/extension.hpp"

namespace p3_commit {

template <p3_field::Field F, std::size_t D, class InnerMmcs>
class ExtensionMmcs;

template <p3_matrix::Matrix M, class InnerData> struct ExtensionProverData {
  std::vector<M> matrices;
  InnerData inner;
};

template <p3_field::Field F, std::size_t D, class InnerMmcs>
struct mmcs_traits<ExtensionMmcs<F, D, InnerMmcs>,
                   p3_field::BinomialExtensionField<F, D>> {
  using EF = p3_field::BinomialExtensionField<F, D>;
  using InnerTraits = mmcs_traits<InnerMmcs, F>;
  using Commitment = typename InnerTraits::Commitment;
  using Proof = typename InnerTraits::Proof;
  using MultiProof = typename InnerTraits::MultiProof;
  using Error = typename InnerTraits::Error;
  template <class M>
  using ProverData = ExtensionProverData<
      M, typename InnerTraits::template ProverData<p3_matrix::RowMajorMatrix<F>>>;
};

template <p3_field::Field F, std::size_t D, class InnerMmcs>
class ExtensionMmcs {
public:
  using EF = p3_field::BinomialExtensionField<F, D>;
  using Traits = mmcs_traits<ExtensionMmcs, EF>;

  explicit ExtensionMmcs(InnerMmcs inner) : inner_(std::move(inner)) {}
  const InnerMmcs &inner() const { return inner_; }

  template <p3_matrix::Matrix M>
    requires std::same_as<p3_matrix::matrix_value_t<M>, EF>
  auto commit(std::vector<M> inputs) const
      -> std::pair<typename Traits::Commitment,
                   typename Traits::template ProverData<M>> {
    std::vector<p3_matrix::RowMajorMatrix<F>> flattened;
    flattened.reserve(inputs.size());
    for (const M &matrix : inputs) {
      std::vector<EF> extension_values;
      extension_values.reserve(matrix.height() * matrix.width());
      for (std::size_t r = 0; r < matrix.height(); ++r)
        for (std::size_t c = 0; c < matrix.width(); ++c)
          extension_values.push_back(matrix.at(r, c));
      flattened.emplace_back(p3_field::flatten_to_base<F, D>(extension_values),
                             matrix.width() * D);
    }
    auto [commitment, inner_data] = inner_.commit(std::move(flattened));
    return {std::move(commitment),
            typename Traits::template ProverData<M>{std::move(inputs),
                                                     std::move(inner_data)}};
  }

  template <p3_matrix::Matrix M>
  BatchOpening<EF, ExtensionMmcs> open_batch(
      std::size_t index,
      const typename Traits::template ProverData<M> &data) const {
    auto inner_opening = inner_.open_batch(index, data.inner);
    std::vector<std::vector<EF>> values;
    values.reserve(inner_opening.opened_values.size());
    for (const auto &row : inner_opening.opened_values)
      values.push_back(p3_field::reconstitute_from_base<F, D>(row));
    return {std::move(values), std::move(inner_opening.opening_proof)};
  }

  template <p3_matrix::Matrix M>
  std::vector<const M *> get_matrices(
      const typename Traits::template ProverData<M> &data) const {
    std::vector<const M *> result;
    result.reserve(data.matrices.size());
    for (const M &matrix : data.matrices) result.push_back(&matrix);
    return result;
  }

  std::expected<void, typename Traits::Error> verify_batch(
      const typename Traits::Commitment &commitment,
      std::span<const p3_matrix::Dimensions> dimensions, std::size_t index,
      BatchOpeningRef<EF, ExtensionMmcs> opening) const {
    std::vector<std::vector<F>> base_values;
    base_values.reserve(opening.opened_values.size());
    for (const auto &row : opening.opened_values)
      base_values.push_back(p3_field::flatten_to_base<F, D>(row));
    auto base_dimensions = flatten_dimensions(dimensions);
    return inner_.verify_batch(
        commitment, std::span<const p3_matrix::Dimensions>(base_dimensions), index,
        BatchOpeningRef<F, InnerMmcs>(base_values, opening.opening_proof));
  }

  template <p3_matrix::Matrix M>
  auto open_multi_batch(
      std::span<const std::size_t> indices,
      const typename Traits::template ProverData<M> &data) const
      -> std::pair<std::vector<std::vector<std::vector<EF>>>,
                   typename Traits::MultiProof> {
    auto [base_values, proof] = inner_.open_multi_batch(indices, data.inner);
    std::vector<std::vector<std::vector<EF>>> values;
    values.reserve(base_values.size());
    for (const auto &query : base_values) {
      std::vector<std::vector<EF>> rows;
      rows.reserve(query.size());
      for (const auto &row : query)
        rows.push_back(p3_field::reconstitute_from_base<F, D>(row));
      values.push_back(std::move(rows));
    }
    return {std::move(values), std::move(proof)};
  }

  std::expected<void, typename Traits::Error> verify_multi_batch(
      const typename Traits::Commitment &commitment,
      std::span<const p3_matrix::Dimensions> dimensions,
      std::span<const std::size_t> indices,
      std::span<const std::vector<std::vector<EF>>> opened_values,
      const typename Traits::MultiProof &proof) const {
    std::vector<std::vector<std::vector<F>>> base_values;
    base_values.reserve(opened_values.size());
    for (const auto &query : opened_values) {
      std::vector<std::vector<F>> rows;
      rows.reserve(query.size());
      for (const auto &row : query)
        rows.push_back(p3_field::flatten_to_base<F, D>(row));
      base_values.push_back(std::move(rows));
    }
    auto base_dimensions = flatten_dimensions(dimensions);
    return inner_.verify_multi_batch(
        commitment, std::span<const p3_matrix::Dimensions>(base_dimensions), indices,
        std::span<const std::vector<std::vector<F>>>(base_values), proof);
  }

private:
  static std::vector<p3_matrix::Dimensions> flatten_dimensions(
      std::span<const p3_matrix::Dimensions> dimensions) {
    std::vector<p3_matrix::Dimensions> result;
    result.reserve(dimensions.size());
    for (auto dim : dimensions) result.push_back({dim.width * D, dim.height});
    return result;
  }

  InnerMmcs inner_;
};

} // namespace p3_commit
