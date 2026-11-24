#pragma once

#include "p3_field.hpp"
#include "p3_matrix.hpp"

#include <concepts>
#include <type_traits>
#include <vector>

namespace p3_dft {

enum class Layout { Natural, BitReversed };

template <class Dft, class F, class = void> struct LdeMatrixFor {
  using type = p3_matrix::RowMajorMatrix<F>;
};

template <class Dft, class F>
struct LdeMatrixFor<
    Dft, F, std::void_t<typename Dft::template LdeMatrix<F>>> {
  using type = typename Dft::template LdeMatrix<F>;
};

template <class Dft, class F>
using LdeMatrixForT = typename LdeMatrixFor<Dft, F>::type;

template <class Dft, class F>
concept TwoAdicSubgroupDft =
    p3_field::TwoAdicField<F> && std::copy_constructible<Dft> &&
    std::default_initializable<Dft> &&
    requires(const Dft &dft, p3_matrix::RowMajorMatrix<F> matrix, F shift,
             std::size_t added_bits) {
      { dft.dft_batch(std::move(matrix)) }
          -> std::same_as<p3_matrix::RowMajorMatrix<F>>;
      { dft.idft_batch(std::move(matrix)) }
          -> std::same_as<p3_matrix::RowMajorMatrix<F>>;
      { dft.coset_lde_batch(std::move(matrix), added_bits, shift) }
          -> std::same_as<p3_matrix::RowMajorMatrix<F>>;
    };

} // namespace p3_dft
