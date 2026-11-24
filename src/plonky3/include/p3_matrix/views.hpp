#pragma once

#include "dense.hpp"

#include <utility>

namespace p3_matrix {

template <class IndexMap, Matrix Inner> class RowIndexMappedView {
public:
  using value_type = matrix_value_t<Inner>;

  RowIndexMappedView(IndexMap index_map, Inner inner)
      : index_map_(std::move(index_map)), inner_(std::move(inner)) {}

  std::size_t width() const { return inner_.width(); }
  std::size_t height() const { return index_map_.height(); }
  Dimensions dimensions() const { return {width(), height()}; }
  value_type at(std::size_t r, std::size_t c) const {
    if (r >= height() || c >= width())
      throw std::out_of_range("matrix element out of range");
    const auto mapped = index_map_.map_row_index(r);
    if (mapped >= inner_.height())
      throw std::out_of_range("mapped row is out of range");
    return inner_.at(mapped, c);
  }
  auto row_slice(std::size_t r) const
    requires requires(const Inner &inner) { inner.row_slice(r); }
  {
    if (r >= height())
      throw std::out_of_range("matrix row out of range");
    return inner_.row_slice(index_map_.map_row_index(r));
  }
  const IndexMap &index_map() const { return index_map_; }
  const Inner &inner() const { return inner_; }
  Inner &&into_inner() && { return std::move(inner_); }

private:
  IndexMap index_map_;
  Inner inner_;
};

class BitReversalPerm {
public:
  explicit BitReversalPerm(std::size_t height)
      : log_height_(p3_field::log2_strict_usize_or_throw(height)) {}

  static BitReversalPerm from_log_height(std::size_t log_height) {
    if (log_height >= std::numeric_limits<std::size_t>::digits)
      throw std::invalid_argument("bit reversal height overflows");
    return BitReversalPerm(log_height, PrivateTag{});
  }
  std::size_t height() const { return std::size_t{1} << log_height_; }
  std::size_t map_row_index(std::size_t row) const {
    if (row >= height())
      throw std::out_of_range("bit reversal row out of range");
    return p3_util::reverse_bits_len(row, log_height_);
  }
  std::size_t log_height() const { return log_height_; }

private:
  struct PrivateTag {};
  BitReversalPerm(std::size_t log_height, PrivateTag)
      : log_height_(log_height) {}
  std::size_t log_height_;
};

template <Matrix Inner>
using BitReversedMatrixView = RowIndexMappedView<BitReversalPerm, Inner>;

template <Matrix Inner> auto bit_reversed_view(Inner inner) {
  auto perm = BitReversalPerm(inner.height());
  return BitReversedMatrixView<Inner>(perm, std::move(inner));
}

template <class T, class S> auto bit_reverse_rows(DenseMatrix<T, S> matrix) {
  return bit_reversed_view(std::move(matrix));
}

template <Matrix Inner>
auto bit_reverse_rows(BitReversedMatrixView<Inner> matrix) {
  return std::move(matrix).into_inner();
}

template <p3_field::Field F, p3_field::ExtensionField<F> EF, Matrix Inner>
  requires std::same_as<matrix_value_t<Inner>, EF>
class FlatMatrixView {
public:
  using value_type = F;

  explicit FlatMatrixView(Inner inner) : inner_(std::move(inner)) {}
  std::size_t width() const {
    return inner_.width() * p3_field::field_traits<EF>::DIMENSION;
  }
  Dimensions dimensions() const { return {width(), height()}; }
  std::size_t height() const { return inner_.height(); }
  F at(std::size_t r, std::size_t c) const {
    if (r >= height() || c >= width())
      throw std::out_of_range("matrix element out of range");
    constexpr auto degree = p3_field::field_traits<EF>::DIMENSION;
    const EF value = inner_.at(r, c / degree);
    return value.as_basis_coefficients()[c % degree];
  }
  const Inner &inner() const { return inner_; }

private:
  Inner inner_;
};

template <Matrix Top, Matrix Bottom>
  requires std::same_as<matrix_value_t<Top>, matrix_value_t<Bottom>>
class VerticalPair {
public:
  using value_type = matrix_value_t<Top>;

  VerticalPair(Top top, Bottom bottom)
      : top_(std::move(top)), bottom_(std::move(bottom)) {
    if (top_.width() != bottom_.width())
      throw std::invalid_argument("vertical pair widths differ");
  }
  Dimensions dimensions() const { return {width(), height()}; }
  std::size_t width() const { return top_.width(); }
  std::size_t height() const { return top_.height() + bottom_.height(); }
  value_type at(std::size_t r, std::size_t c) const {
    if (r >= height() || c >= width())
      throw std::out_of_range("matrix element out of range");
    if (r < top_.height())
      return top_.at(r, c);
    return bottom_.at(r - top_.height(), c);
  }
  const Top &top() const { return top_; }
  const Bottom &bottom() const { return bottom_; }

private:
  Top top_;
  Bottom bottom_;
};

template <Matrix Inner> class HorizontallyTruncatedView {
 public:
  using value_type = matrix_value_t<Inner>;

  HorizontallyTruncatedView(Inner inner, std::size_t width)
      : inner_(std::move(inner)), width_(width) {
    if (width_ > inner_.width())
      throw std::invalid_argument(
          "truncated width exceeds inner matrix width");
  }
  std::size_t width() const { return width_; }
  std::size_t height() const { return inner_.height(); }
  Dimensions dimensions() const { return {width(), height()}; }
  value_type at(std::size_t r, std::size_t c) const {
    if (r >= height() || c >= width_)
      throw std::out_of_range("matrix element out of range");
    return inner_.at(r, c);
  }
  auto row_slice(std::size_t r) const
    requires requires(const Inner &inner) { inner.row_slice(r); }
  {
    return inner_.row_slice(r).first(width_);
  }
  const Inner &inner() const { return inner_; }

 private:
  Inner inner_;
  std::size_t width_;
};

template <Matrix Inner>
auto horizontally_truncated_view(Inner inner, std::size_t width) {
  return HorizontallyTruncatedView<Inner>(std::move(inner), width);
}

template <class T>
using ViewPair = VerticalPair<RowMajorMatrixView<T>, RowMajorMatrixView<T>>;

} // namespace p3_matrix
