#pragma once

#include "butterflies.hpp"
#include "p3_parallel.hpp"
#include "p3_util.hpp"
#include "traits.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_dft {

namespace detail {

template <p3_field::Field F, class Storage>
void divide_by_height(p3_matrix::DenseMatrix<F, Storage> &matrix)
  requires requires(Storage &storage) {
    p3_matrix::detail::mutable_span<F>(storage);
  }
{
  const std::size_t log_height =
      p3_util::log2_strict_usize_or_throw(matrix.height());
  F height = p3_field::one<F>();
  for (std::size_t i = 0; i < log_height; ++i)
    height += height;
  matrix.scale(height.inverse());
}

template <p3_field::Field F>
void coset_shift_cols(p3_matrix::RowMajorMatrix<F> &matrix, F shift) {
  F weight = p3_field::one<F>();
  for (std::size_t row = 0; row < matrix.height(); ++row) {
    for (F &value : matrix.row_mut(row))
      value *= weight;
    weight *= shift;
  }
}

template <p3_field::TwoAdicField F, class Storage>
void validate_transform_shape(
    const p3_matrix::DenseMatrix<F, Storage> &matrix) {
  if (matrix.width() == 0 || matrix.height() == 0)
    throw std::invalid_argument("DFT matrix must be nonempty");
  const std::size_t log_height =
      p3_util::log2_strict_usize_or_throw(matrix.height());
  if (log_height > p3_field::field_traits<F>::TWO_ADICITY)
    throw std::invalid_argument("DFT height exceeds field two-adicity");
}

template <p3_field::TwoAdicField F>
std::vector<F> reversed_twiddles(std::size_t log_height, bool inverse) {
  const std::size_t height = std::size_t{1} << log_height;
  F root = F::two_adic_generator(log_height);
  if (inverse)
    root = root.inverse();
  std::vector<F> twiddles;
  twiddles.reserve(height / 2);
  F current = p3_field::one<F>();
  for (std::size_t i = 0; i < height / 2; ++i) {
    twiddles.push_back(current);
    current *= root;
  }
  p3_util::reverse_slice_index_bits<F>(twiddles);
  return twiddles;
}

template <p3_field::TwoAdicField F, class Storage>
void bowers_g(p3_matrix::DenseMatrix<F, Storage> &matrix)
  requires requires(Storage &storage) {
    p3_matrix::detail::mutable_span<F>(storage);
  }
{
  validate_transform_shape(matrix);
  const std::size_t log_height =
      p3_util::log2_strict_usize_or_throw(matrix.height());
  const auto twiddles = reversed_twiddles<F>(log_height, false);
  F *const values = matrix.values_mut().data();
  const std::size_t width = matrix.width();
  const std::size_t height = matrix.height();
  const std::size_t mid = (log_height + 1) / 2;
  const std::size_t chunk_rows = std::size_t{1} << mid;
  const std::size_t chunks = height / chunk_rows;

  // Fuse the lower half of the network inside independent row chunks. This
  // is the cache-local half-network strategy used by Rust's parallel DIT,
  // while retaining the existing Bowers ordering and output layout.
  p3_parallel_for(std::ptrdiff_t chunk_index = 0;
                  chunk_index != static_cast<std::ptrdiff_t>(chunks);
                  ++chunk_index) {
    const std::size_t chunk = static_cast<std::size_t>(chunk_index);
    const std::size_t chunk_start = chunk * chunk_rows;
    for (std::size_t log_half = 0; log_half < mid; ++log_half) {
      const std::size_t half = std::size_t{1} << log_half;
      const std::size_t block_size = half * 2;
      const std::size_t blocks_per_chunk = chunk_rows / block_size;
      for (std::size_t local_block = 0; local_block < blocks_per_chunk;
           ++local_block) {
        const std::size_t block = chunk * blocks_per_chunk + local_block;
        const std::size_t start = chunk_start + local_block * block_size;
        for (std::size_t offset = 0; offset < half; ++offset) {
          std::span<F> high(values + (start + offset) * width, width);
          std::span<F> low(values + (start + half + offset) * width, width);
          if (block == 0)
            TwiddleFreeButterfly{}.apply_to_rows<F>(high, low);
          else
            DifButterfly<F>(twiddles[block]).apply_to_rows(high, low);
        }
      }
    }
  }

  for (std::size_t log_half = mid; log_half < log_height; ++log_half) {
    const std::size_t half = std::size_t{1} << log_half;
    const std::size_t block_size = half * 2;
    const std::size_t pairs = height / 2;
    p3_parallel_for(std::ptrdiff_t pair_index = 0;
                    pair_index != static_cast<std::ptrdiff_t>(pairs);
                    ++pair_index) {
      const std::size_t pair = static_cast<std::size_t>(pair_index);
      const std::size_t block = pair / half;
      const std::size_t offset = pair % half;
      const std::size_t start = block * block_size;
      std::span<F> high(values + (start + offset) * width, width);
      std::span<F> low(values + (start + half + offset) * width, width);
      if (block == 0)
        TwiddleFreeButterfly{}.apply_to_rows<F>(high, low);
      else
        DifButterfly<F>(twiddles[block]).apply_to_rows(high, low);
    }
  }
}

template <p3_field::TwoAdicField F, class Storage>
void bowers_g_t(p3_matrix::DenseMatrix<F, Storage> &matrix)
  requires requires(Storage &storage) {
    p3_matrix::detail::mutable_span<F>(storage);
  }
{
  validate_transform_shape(matrix);
  const std::size_t log_height =
      p3_util::log2_strict_usize_or_throw(matrix.height());
  const auto twiddles = reversed_twiddles<F>(log_height, true);
  F *const values = matrix.values_mut().data();
  const std::size_t width = matrix.width();
  const std::size_t height = matrix.height();
  const std::size_t mid = (log_height + 1) / 2;

  // The upper layers cross cache chunks and retain a layer barrier. Once
  // the block size reaches the midpoint, the remaining inverse layers are
  // independent within each chunk and can be fused there.
  for (std::size_t log_half = log_height; log_half-- > mid;) {
    const std::size_t half = std::size_t{1} << log_half;
    const std::size_t block_size = half * 2;
    const std::size_t pairs = height / 2;
    p3_parallel_for(std::ptrdiff_t pair_index = 0;
             pair_index != static_cast<std::ptrdiff_t>(pairs); ++pair_index) {
      const std::size_t pair = static_cast<std::size_t>(pair_index);
      const std::size_t block = pair / half;
      const std::size_t offset = pair % half;
      const std::size_t start = block * block_size;
      std::span<F> high(values + (start + offset) * width, width);
      std::span<F> low(values + (start + half + offset) * width, width);
      if (block == 0)
        TwiddleFreeButterfly{}.apply_to_rows<F>(high, low);
      else
        DitButterfly<F>(twiddles[block]).apply_to_rows(high, low);
    }
  }

  const std::size_t chunk_rows = std::size_t{1} << mid;
  const std::size_t chunks = height / chunk_rows;
  p3_parallel_for(std::ptrdiff_t chunk_index = 0;
           chunk_index != static_cast<std::ptrdiff_t>(chunks); ++chunk_index) {
    const std::size_t chunk = static_cast<std::size_t>(chunk_index);
    const std::size_t chunk_start = chunk * chunk_rows;
    for (std::size_t log_half = mid; log_half-- > 0;) {
      const std::size_t half = std::size_t{1} << log_half;
      const std::size_t block_size = half * 2;
      const std::size_t blocks_per_chunk = chunk_rows / block_size;
      for (std::size_t local_block = 0; local_block < blocks_per_chunk;
           ++local_block) {
        const std::size_t block = chunk * blocks_per_chunk + local_block;
        const std::size_t start = chunk_start + local_block * block_size;
        for (std::size_t offset = 0; offset < half; ++offset) {
          std::span<F> high(values + (start + offset) * width, width);
          std::span<F> low(values + (start + half + offset) * width, width);
          if (block == 0)
            TwiddleFreeButterfly{}.apply_to_rows<F>(high, low);
          else
            DitButterfly<F>(twiddles[block]).apply_to_rows(high, low);
        }
      }
    }
  }
}

// Cache-local DIT with coset powers baked into the layer twiddles. Input is
// bit-reversed coefficients and output is bit-reversed evaluations.
template <p3_field::TwoAdicField F, class Storage>
void coset_dit_parallel_bit_reversed(p3_matrix::DenseMatrix<F, Storage> &matrix,
                                     F shift, std::size_t first_layer = 0)
  requires requires(Storage &storage) {
    p3_matrix::detail::mutable_span<F>(storage);
  }
{
  validate_transform_shape(matrix);
  const std::size_t log_height =
      p3_util::log2_strict_usize_or_throw(matrix.height());
  const std::size_t height = matrix.height();
  const std::size_t width = matrix.width();
  const std::size_t mid = (log_height + 1) / 2;
  const F root = F::two_adic_generator(log_height);

  std::vector<std::vector<F>> twiddles(log_height);
  for (std::size_t twiddle_layer = 0; twiddle_layer < log_height;
       ++twiddle_layer) {
    const std::size_t layer_rev = log_height - 1 - twiddle_layer;
    const F base = p3_field::exp_power_of_2(root, twiddle_layer);
    F current = p3_field::exp_power_of_2(shift, twiddle_layer);
    auto &layer_twiddles = twiddles[twiddle_layer];
    layer_twiddles.reserve(height >> (twiddle_layer + 1));
    for (std::size_t i = 0; i < (height >> (twiddle_layer + 1)); ++i) {
      layer_twiddles.push_back(current);
      current *= base;
    }
    if (layer_rev >= mid)
      p3_util::reverse_slice_index_bits<F>(layer_twiddles);
  }

  F *const values = matrix.values_mut().data();
  const std::size_t first_chunk_rows = std::size_t{1} << mid;
  const std::size_t first_chunks = height / first_chunk_rows;
  p3_parallel_for(std::ptrdiff_t chunk_index = 0;
           chunk_index != static_cast<std::ptrdiff_t>(first_chunks);
           ++chunk_index) {
    const std::size_t chunk = static_cast<std::size_t>(chunk_index);
    const std::size_t chunk_start = chunk * first_chunk_rows;
    for (std::size_t layer = first_layer; layer < mid; ++layer) {
      const std::size_t half = std::size_t{1} << layer;
      const std::size_t block_size = half * 2;
      const std::size_t blocks = first_chunk_rows / block_size;
      const auto &layer_twiddles = twiddles[log_height - 1 - layer];
      for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t start = chunk_start + block * block_size;
        for (std::size_t offset = 0; offset < half; ++offset) {
          std::span<F> low(values + (start + offset) * width, width);
          std::span<F> high(values + (start + half + offset) * width, width);
          DitButterfly<F>(layer_twiddles[offset]).apply_to_rows(low, high);
        }
      }
    }
  }

  p3_matrix::reverse_matrix_index_bits(matrix);

  const std::size_t second_chunk_rows = std::size_t{1} << (log_height - mid);
  const std::size_t second_chunks = height / second_chunk_rows;
  p3_parallel_for(std::ptrdiff_t chunk_index = 0;
           chunk_index != static_cast<std::ptrdiff_t>(second_chunks);
           ++chunk_index) {
    const std::size_t chunk = static_cast<std::size_t>(chunk_index);
    const std::size_t chunk_start = chunk * second_chunk_rows;
    for (std::size_t layer = mid; layer < log_height; ++layer) {
      const std::size_t layer_rev = log_height - 1 - layer;
      const std::size_t half = std::size_t{1} << layer_rev;
      const std::size_t block_size = half * 2;
      const std::size_t blocks = second_chunk_rows / block_size;
      const std::size_t first_twiddle = chunk << (layer - mid);
      const auto &layer_twiddles = twiddles[layer_rev];
      for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t start = chunk_start + block * block_size;
        std::span<F> low(values + start * width, half * width);
        std::span<F> high(values + (start + half) * width, half * width);
        DitButterfly<F>(layer_twiddles[first_twiddle + block])
            .apply_to_rows(low, high);
      }
    }
  }
}

// Compute layer zero out of place so an additional coset can be created
// directly in reserved output storage without first copying all coefficients.
template <p3_field::TwoAdicField F, class SourceStorage,
          class DestinationStorage>
void coset_dit_first_layer_out_of_place(
    const p3_matrix::DenseMatrix<F, SourceStorage> &source,
    p3_matrix::DenseMatrix<F, DestinationStorage> &destination, F shift)
  requires requires(DestinationStorage &storage) {
    p3_matrix::detail::mutable_span<F>(storage);
  }
{
  validate_transform_shape(source);
  if (source.dimensions() != destination.dimensions())
    throw std::invalid_argument("out-of-place DIT dimensions differ");
  const std::size_t height = source.height();
  const std::size_t width = source.width();
  if (height == 1) {
    for (std::size_t column = 0; column < width; ++column)
      destination.at(0, column) = source.at(0, column);
    return;
  }
  const std::size_t log_height = p3_util::log2_strict_usize_or_throw(height);
  const F twiddle = p3_field::exp_power_of_2(shift, log_height - 1);
  const F *const input = source.values().data();
  F *const output = destination.values_mut().data();
  p3_parallel_for(std::ptrdiff_t pair_index = 0;
           pair_index != static_cast<std::ptrdiff_t>(height / 2);
           ++pair_index) {
    const std::size_t pair = static_cast<std::size_t>(pair_index);
    const F *const low = input + (2 * pair) * width;
    const F *const high = low + width;
    F *const output_low = output + (2 * pair) * width;
    F *const output_high = output_low + width;
    DitButterfly<F>(twiddle).apply_to_rows_out_of_place(
        std::span<const F>(low, width), std::span<const F>(high, width),
        std::span<F>(output_low, width), std::span<F>(output_high, width));
  }
}

// Inverse DIT counterpart: natural-order evaluations become normalized
// bit-reversed coefficients, with 1/height fused into the first second-half
// butterfly layer.
template <p3_field::TwoAdicField F>
void idft_dit_parallel_bit_reversed(p3_matrix::RowMajorMatrix<F> &matrix) {
  validate_transform_shape(matrix);
  const std::size_t log_height =
      p3_util::log2_strict_usize_or_throw(matrix.height());
  const std::size_t height = matrix.height();
  const std::size_t width = matrix.width();
  const std::size_t mid = (log_height + 1) / 2;
  const F root_inverse = F::two_adic_generator(log_height).inverse();
  std::vector<F> twiddles;
  twiddles.reserve(height / 2);
  F current = p3_field::one<F>();
  for (std::size_t i = 0; i < height / 2; ++i) {
    twiddles.push_back(current);
    current *= root_inverse;
  }
  auto bit_reversed_twiddles = twiddles;
  p3_util::reverse_slice_index_bits<F>(bit_reversed_twiddles);

  p3_matrix::reverse_matrix_index_bits(matrix);
  F *const values = matrix.values_mut().data();
  const std::size_t first_chunk_rows = std::size_t{1} << mid;
  const std::size_t first_chunks = height / first_chunk_rows;
  p3_parallel_for(std::ptrdiff_t chunk_index = 0;
           chunk_index != static_cast<std::ptrdiff_t>(first_chunks);
           ++chunk_index) {
    const std::size_t chunk = static_cast<std::size_t>(chunk_index);
    const std::size_t chunk_start = chunk * first_chunk_rows;
    for (std::size_t layer = 0; layer < mid; ++layer) {
      const std::size_t half = std::size_t{1} << layer;
      const std::size_t block_size = half * 2;
      const std::size_t blocks = first_chunk_rows / block_size;
      const std::size_t twiddle_step = std::size_t{1}
                                       << (log_height - 1 - layer);
      for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t start = chunk_start + block * block_size;
        for (std::size_t offset = 0; offset < half; ++offset) {
          std::span<F> low(values + (start + offset) * width, width);
          std::span<F> high(values + (start + half + offset) * width, width);
          if (offset == 0)
            TwiddleFreeButterfly{}.apply_to_rows<F>(low, high);
          else
            DitButterfly<F>(twiddles[offset * twiddle_step])
                .apply_to_rows(low, high);
        }
      }
    }
  }

  p3_matrix::reverse_matrix_index_bits(matrix);
  F height_value = p3_field::one<F>();
  for (std::size_t i = 0; i < log_height; ++i)
    height_value += height_value;
  const F scale = height_value.inverse();
  const std::size_t second_chunk_rows = std::size_t{1} << (log_height - mid);
  const std::size_t second_chunks = height / second_chunk_rows;
  p3_parallel_for(std::ptrdiff_t chunk_index = 0;
           chunk_index != static_cast<std::ptrdiff_t>(second_chunks);
           ++chunk_index) {
    const std::size_t chunk = static_cast<std::size_t>(chunk_index);
    const std::size_t chunk_start = chunk * second_chunk_rows;
    for (std::size_t layer = mid; layer < log_height; ++layer) {
      const std::size_t layer_rev = log_height - 1 - layer;
      const std::size_t half = std::size_t{1} << layer_rev;
      const std::size_t block_size = half * 2;
      const std::size_t blocks = second_chunk_rows / block_size;
      const std::size_t first_twiddle = chunk << (layer - mid);
      for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t start = chunk_start + block * block_size;
        const F twiddle = bit_reversed_twiddles[first_twiddle + block];
        F *const low = values + start * width;
        F *const high = values + (start + half) * width;
        const std::size_t elements = half * width;
        if (layer == mid) {
          const F scaled_twiddle = twiddle * scale;
          for (std::size_t i = 0; i < elements; ++i) {
            const F scaled_low = low[i] * scale;
            const F scaled_high = high[i] * scaled_twiddle;
            low[i] = scaled_low + scaled_high;
            high[i] = scaled_low - scaled_high;
          }
        } else {
          DitButterfly<F>(twiddle).apply_to_rows(std::span<F>(low, elements),
                                                 std::span<F>(high, elements));
        }
      }
    }
  }
  if (mid == log_height)
    matrix.scale(scale);
}

template <p3_field::TwoAdicField F>
void validate_added_bits(const p3_matrix::RowMajorMatrix<F> &matrix,
                         std::size_t added_bits) {
  validate_transform_shape(matrix);
  const std::size_t log_height =
      p3_util::log2_strict_usize_or_throw(matrix.height());
  if (added_bits > p3_field::field_traits<F>::TWO_ADICITY - log_height)
    throw std::invalid_argument("LDE height exceeds field two-adicity");
  if (added_bits >= std::numeric_limits<std::size_t>::digits ||
      matrix.height() > (std::numeric_limits<std::size_t>::max() >> added_bits))
    throw std::overflow_error("LDE height overflow");
}

} // namespace detail

class Radix2Bowers {
public:
  template <p3_field::TwoAdicField F>
  p3_matrix::RowMajorMatrix<F>
  dft_batch(p3_matrix::RowMajorMatrix<F> matrix) const {
    detail::validate_transform_shape(matrix);
    p3_matrix::reverse_matrix_index_bits(matrix);
    detail::bowers_g(matrix);
    return matrix;
  }

  template <p3_field::TwoAdicField F>
  p3_matrix::RowMajorMatrix<F>
  idft_batch(p3_matrix::RowMajorMatrix<F> matrix) const {
    detail::validate_transform_shape(matrix);
    detail::bowers_g_t(matrix);
    detail::divide_by_height(matrix);
    p3_matrix::reverse_matrix_index_bits(matrix);
    return matrix;
  }

  template <p3_field::TwoAdicField F>
  p3_matrix::RowMajorMatrix<F>
  coset_dft_batch(p3_matrix::RowMajorMatrix<F> matrix, F shift) const {
    if (shift == p3_field::zero<F>())
      throw std::invalid_argument("coset shift cannot be zero");
    detail::coset_shift_cols(matrix, shift);
    return dft_batch(std::move(matrix));
  }

  template <p3_field::TwoAdicField F>
  p3_matrix::RowMajorMatrix<F>
  coset_idft_batch(p3_matrix::RowMajorMatrix<F> matrix, F shift) const {
    if (shift == p3_field::zero<F>())
      throw std::invalid_argument("coset shift cannot be zero");
    matrix = idft_batch(std::move(matrix));
    detail::coset_shift_cols(matrix, shift.inverse());
    return matrix;
  }

  template <p3_field::TwoAdicField F>
  p3_matrix::RowMajorMatrix<F> lde_batch(p3_matrix::RowMajorMatrix<F> matrix,
                                         std::size_t added_bits) const {
    detail::validate_added_bits(matrix, added_bits);
    detail::bowers_g_t(matrix);
    detail::divide_by_height(matrix);
    matrix = matrix.bit_reversed_zero_pad(added_bits);
    detail::bowers_g(matrix);
    return matrix;
  }

  template <p3_field::TwoAdicField F>
  p3_matrix::RowMajorMatrix<F>
  coset_lde_batch(p3_matrix::RowMajorMatrix<F> matrix, std::size_t added_bits,
                  F shift) const {
    return coset_lde_batch_with_transform(
        std::move(matrix), added_bits, shift,
        [](p3_matrix::RowMajorMatrixViewMut<F>, Layout) {});
  }

  // Compute the same LDE directly in the bit-reversed physical layout used
  // by FRI commitments. Splitting the enlarged domain into base-height
  // cosets keeps every forward transform cache-local and avoids the global
  // padded transform used by the serial-compatible API above.
  template <p3_field::TwoAdicField F>
  p3_matrix::RowMajorMatrix<F>
  coset_lde_batch_bit_reversed(p3_matrix::RowMajorMatrix<F> matrix,
                               std::size_t added_bits, F shift) const {
    if (shift == p3_field::zero<F>())
      throw std::invalid_argument("coset shift cannot be zero");
    detail::validate_added_bits(matrix, added_bits);
    const bool profile = std::getenv("P3_PROFILE") != nullptr;
    auto profile_start = std::chrono::steady_clock::now();
    detail::idft_dit_parallel_bit_reversed(matrix);
    const double inverse_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      profile_start)
            .count();

    const std::size_t height = matrix.height();
    const std::size_t width = matrix.width();
    const std::size_t cosets = std::size_t{1} << added_bits;
    const std::size_t log_height = p3_util::log2_strict_usize_or_throw(height);
    const F enlarged_root = F::two_adic_generator(log_height + added_bits);

    profile_start = std::chrono::steady_clock::now();
    auto result_values = std::move(matrix).into_storage();
    const std::size_t block_elements = result_values.size();
    p3_matrix::resize_for_overwrite(result_values, block_elements * cosets);
    p3_matrix::RowMajorMatrix<F> result(std::move(result_values), width);
    auto result_storage = result.values_mut();
    p3_matrix::RowMajorMatrixView<F> source(
        std::span<const F>(result_storage.data(), block_elements), width);
    for (std::size_t physical_coset = 1; physical_coset < cosets;
         ++physical_coset) {
      const std::size_t coset =
          p3_util::reverse_bits_len(physical_coset, added_bits);
      const F total_shift =
          shift * enlarged_root.pow(static_cast<std::uint64_t>(coset));
      p3_matrix::RowMajorMatrixViewMut<F> destination(
          result_storage.subspan(physical_coset * block_elements,
                                 block_elements),
          width);
      detail::coset_dit_first_layer_out_of_place(source, destination,
                                                 total_shift);
    }
    const double distribute_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      profile_start)
            .count();

    profile_start = std::chrono::steady_clock::now();
    p3_parallel_for(std::ptrdiff_t coset_index = 0;
             coset_index != static_cast<std::ptrdiff_t>(cosets);
             ++coset_index) {
      const std::size_t physical_coset = static_cast<std::size_t>(coset_index);
      const std::size_t coset =
          p3_util::reverse_bits_len(physical_coset, added_bits);
      const F total_shift =
          shift * enlarged_root.pow(static_cast<std::uint64_t>(coset));
      p3_matrix::RowMajorMatrixViewMut<F> block(
          result_storage.subspan(physical_coset * block_elements,
                                 block_elements),
          width);
      detail::coset_dit_parallel_bit_reversed(block, total_shift,
                                              physical_coset == 0 ? 0 : 1);
    }
    if (profile)
      std::cerr << "profile LDE inverse: " << inverse_seconds
                << " s\nprofile LDE distribute: " << distribute_seconds
                << " s\nprofile LDE forward cosets: "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - profile_start)
                       .count()
                << " s\n";
    return result;
  }

  template <p3_field::TwoAdicField F, class Transform>
  p3_matrix::RowMajorMatrix<F>
  coset_lde_batch_with_transform(p3_matrix::RowMajorMatrix<F> matrix,
                                 std::size_t added_bits, F shift,
                                 Transform &&transform) const {
    if (shift == p3_field::zero<F>())
      throw std::invalid_argument("coset shift cannot be zero");
    detail::validate_added_bits(matrix, added_bits);
    detail::bowers_g_t(matrix);
    detail::divide_by_height(matrix);
    std::forward<Transform>(transform)(matrix.as_view_mut(),
                                       Layout::BitReversed);

    std::vector<F> weights;
    weights.reserve(matrix.height());
    F weight = p3_field::one<F>();
    for (std::size_t i = 0; i < matrix.height(); ++i) {
      weights.push_back(weight);
      weight *= shift;
    }
    p3_util::reverse_slice_index_bits<F>(weights);
    for (std::size_t row = 0; row < matrix.height(); ++row)
      for (F &value : matrix.row_mut(row))
        value *= weights[row];

    matrix = matrix.bit_reversed_zero_pad(added_bits);
    detail::bowers_g(matrix);
    return matrix;
  }

  template <p3_field::TwoAdicField F>
  std::vector<F> dft(std::vector<F> values) const {
    return copy_values(
        dft_batch(p3_matrix::RowMajorMatrix<F>::column(std::move(values))));
  }

  template <p3_field::TwoAdicField F>
  std::vector<F> idft(std::vector<F> values) const {
    return copy_values(
        idft_batch(p3_matrix::RowMajorMatrix<F>::column(std::move(values))));
  }

  template <p3_field::TwoAdicField F>
  std::vector<F> coset_dft(std::vector<F> values, F shift) const {
    return copy_values(coset_dft_batch(
        p3_matrix::RowMajorMatrix<F>::column(std::move(values)), shift));
  }

  template <p3_field::TwoAdicField F>
  std::vector<F> coset_idft(std::vector<F> values, F shift) const {
    return copy_values(coset_idft_batch(
        p3_matrix::RowMajorMatrix<F>::column(std::move(values)), shift));
  }

  template <p3_field::TwoAdicField F>
  std::vector<F> lde(std::vector<F> values, std::size_t added_bits) const {
    return copy_values(lde_batch(
        p3_matrix::RowMajorMatrix<F>::column(std::move(values)), added_bits));
  }

  template <p3_field::TwoAdicField F>
  std::vector<F> coset_lde(std::vector<F> values, std::size_t added_bits,
                           F shift) const {
    return copy_values(
        coset_lde_batch(p3_matrix::RowMajorMatrix<F>::column(std::move(values)),
                        added_bits, shift));
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>
  dft_algebra_batch(
      p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>> matrix)
      const {
    return algebra_from_base<F, D>(
        dft_batch(matrix.template flatten_to_base<F, D>()), matrix.width());
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>
  coset_dft_algebra_batch(
      p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>> matrix,
      F shift) const {
    return algebra_from_base<F, D>(
        coset_dft_batch(matrix.template flatten_to_base<F, D>(), shift),
        matrix.width());
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>
  idft_algebra_batch(
      p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>> matrix)
      const {
    return algebra_from_base<F, D>(
        idft_batch(matrix.template flatten_to_base<F, D>()), matrix.width());
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>
  coset_idft_algebra_batch(
      p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>> matrix,
      F shift) const {
    return algebra_from_base<F, D>(
        coset_idft_batch(matrix.template flatten_to_base<F, D>(), shift),
        matrix.width());
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>
  lde_algebra_batch(
      p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>> matrix,
      std::size_t added_bits) const {
    return algebra_from_base<F, D>(
        lde_batch(matrix.template flatten_to_base<F, D>(), added_bits),
        matrix.width());
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>
  coset_lde_algebra_batch(
      p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>> matrix,
      std::size_t added_bits, F shift) const {
    return algebra_from_base<F, D>(
        coset_lde_batch(matrix.template flatten_to_base<F, D>(), added_bits,
                        shift),
        matrix.width());
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  std::vector<p3_field::BinomialExtensionField<F, D>> dft_algebra(
      std::vector<p3_field::BinomialExtensionField<F, D>> values) const {
    return copy_values(dft_algebra_batch(
        p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>::
            column(std::move(values))));
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  std::vector<p3_field::BinomialExtensionField<F, D>>
  coset_dft_algebra(std::vector<p3_field::BinomialExtensionField<F, D>> values,
                    F shift) const {
    return copy_values(coset_dft_algebra_batch(
        p3_matrix::RowMajorMatrix<
            p3_field::BinomialExtensionField<F, D>>::column(std::move(values)),
        shift));
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  std::vector<p3_field::BinomialExtensionField<F, D>> idft_algebra(
      std::vector<p3_field::BinomialExtensionField<F, D>> values) const {
    return copy_values(idft_algebra_batch(
        p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>::
            column(std::move(values))));
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  std::vector<p3_field::BinomialExtensionField<F, D>>
  coset_idft_algebra(std::vector<p3_field::BinomialExtensionField<F, D>> values,
                     F shift) const {
    return copy_values(coset_idft_algebra_batch(
        p3_matrix::RowMajorMatrix<
            p3_field::BinomialExtensionField<F, D>>::column(std::move(values)),
        shift));
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  std::vector<p3_field::BinomialExtensionField<F, D>>
  lde_algebra(std::vector<p3_field::BinomialExtensionField<F, D>> values,
              std::size_t added_bits) const {
    return copy_values(lde_algebra_batch(
        p3_matrix::RowMajorMatrix<
            p3_field::BinomialExtensionField<F, D>>::column(std::move(values)),
        added_bits));
  }

  template <p3_field::TwoAdicField F, std::size_t D>
  std::vector<p3_field::BinomialExtensionField<F, D>>
  coset_lde_algebra(std::vector<p3_field::BinomialExtensionField<F, D>> values,
                    std::size_t added_bits, F shift) const {
    return copy_values(coset_lde_algebra_batch(
        p3_matrix::RowMajorMatrix<
            p3_field::BinomialExtensionField<F, D>>::column(std::move(values)),
        added_bits, shift));
  }

private:
  template <p3_field::Field F, std::size_t D>
  static p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>
  algebra_from_base(const p3_matrix::RowMajorMatrix<F> &matrix,
                    std::size_t extension_width) {
    auto values = p3_field::reconstitute_from_base<F, D>(matrix.values());
    return p3_matrix::RowMajorMatrix<p3_field::BinomialExtensionField<F, D>>(
        std::move(values), extension_width);
  }

  template <class F>
  static std::vector<F>
  copy_values(const p3_matrix::RowMajorMatrix<F> &matrix) {
    return {matrix.values().begin(), matrix.values().end()};
  }
};

} // namespace p3_dft
