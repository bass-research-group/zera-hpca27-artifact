#pragma once

#include "p3_matrix/dense.hpp"

#include <concepts>
#include <expected>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_commit {

template <class Scheme, class T> struct mmcs_traits;

template <class T, class Scheme> struct BatchOpening {
  using Proof = typename mmcs_traits<Scheme, T>::Proof;
  std::vector<std::vector<T>> opened_values;
  Proof opening_proof;

  auto unpack() && {
    return std::pair{std::move(opened_values), std::move(opening_proof)};
  }
};

template <class T, class Scheme> struct BatchOpeningRef {
  using Proof = typename mmcs_traits<Scheme, T>::Proof;
  std::span<const std::vector<T>> opened_values;
  const Proof &opening_proof;

  BatchOpeningRef(const BatchOpening<T, Scheme> &opening)
      : opened_values(opening.opened_values), opening_proof(opening.opening_proof) {}
  BatchOpeningRef(std::span<const std::vector<T>> values, const Proof &proof)
      : opened_values(values), opening_proof(proof) {}
};

template <class Scheme, class T, class M>
concept MmcsFor = p3_matrix::Matrix<M> &&
    std::same_as<p3_matrix::matrix_value_t<M>, T> &&
    requires(const Scheme &scheme, std::vector<M> matrices,
             const typename mmcs_traits<Scheme, T>::template ProverData<M> &data,
             const typename mmcs_traits<Scheme, T>::Commitment &commitment,
             const typename mmcs_traits<Scheme, T>::MultiProof &multi_proof,
             std::span<const p3_matrix::Dimensions> dimensions,
             std::span<const std::size_t> indices,
             std::span<const std::vector<std::vector<T>>> multi_values,
             BatchOpeningRef<T, Scheme> opening) {
      typename mmcs_traits<Scheme, T>::Commitment;
      typename mmcs_traits<Scheme, T>::Proof;
      typename mmcs_traits<Scheme, T>::MultiProof;
      typename mmcs_traits<Scheme, T>::Error;
      { scheme.commit(std::move(matrices)) } -> std::same_as<std::pair<
          typename mmcs_traits<Scheme, T>::Commitment,
          typename mmcs_traits<Scheme, T>::template ProverData<M>>>;
      { scheme.open_batch(std::size_t{}, data) } ->
          std::same_as<BatchOpening<T, Scheme>>;
      { scheme.get_matrices(data) } -> std::same_as<std::vector<const M *>>;
      { scheme.verify_batch(commitment, dimensions, std::size_t{}, opening) } ->
          std::same_as<std::expected<void, typename mmcs_traits<Scheme, T>::Error>>;
      { scheme.open_multi_batch(indices, data) } -> std::same_as<std::pair<
          std::vector<std::vector<std::vector<T>>>,
          typename mmcs_traits<Scheme, T>::MultiProof>>;
      { scheme.verify_multi_batch(commitment, dimensions, indices, multi_values,
                                  multi_proof) } ->
          std::same_as<std::expected<void, typename mmcs_traits<Scheme, T>::Error>>;
    };

template <class Scheme, class T, p3_matrix::Matrix M>
auto commit_matrix(const Scheme &scheme, M matrix) {
  return scheme.commit(std::vector<M>{std::move(matrix)});
}

template <class Scheme, class T>
auto commit_vector(const Scheme &scheme, std::vector<T> values) {
  return commit_matrix<Scheme, T>(
      scheme, p3_matrix::RowMajorMatrix<T>::column(std::move(values)));
}

template <class Scheme, class T, p3_matrix::Matrix M>
std::vector<std::size_t> get_matrix_heights(
    const Scheme &scheme,
    const typename mmcs_traits<Scheme, T>::template ProverData<M> &data) {
  std::vector<std::size_t> result;
  for (const M *matrix : scheme.get_matrices(data))
    result.push_back(matrix->height());
  return result;
}

template <class Scheme, class T, p3_matrix::Matrix M>
std::size_t get_max_height(
    const Scheme &scheme,
    const typename mmcs_traits<Scheme, T>::template ProverData<M> &data) {
  const auto heights = get_matrix_heights<Scheme, T>(scheme, data);
  if (heights.empty()) throw std::invalid_argument("no committed matrices");
  return *std::ranges::max_element(heights);
}

} // namespace p3_commit
