#pragma once

#include "matrix.hpp"
#include "p3_field/helpers.hpp"
#include "p3_util.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

namespace p3_matrix {

namespace detail {
inline thread_local bool construct_matrix_elements_for_overwrite = false;

class MatrixOverwriteConstructionGuard {
public:
  MatrixOverwriteConstructionGuard()
      : previous_(construct_matrix_elements_for_overwrite) {
    construct_matrix_elements_for_overwrite = true;
  }
  ~MatrixOverwriteConstructionGuard() {
    construct_matrix_elements_for_overwrite = previous_;
  }

  MatrixOverwriteConstructionGuard(
      const MatrixOverwriteConstructionGuard &) = delete;
  MatrixOverwriteConstructionGuard &operator=(
      const MatrixOverwriteConstructionGuard &) = delete;

private:
  bool previous_;
};
} // namespace detail

// std::vector normally value-initializes every element added by resize. Large
// LDE buffers overwrite that storage immediately, so MatrixAllocator supports
// an explicit overwrite mode for field types that expose UninitializedTag.
// Normal construction, including vector(size), retains zero initialization.
template <class T> class MatrixAllocator {
public:
  using value_type = T;
  using is_always_equal = std::true_type;

  constexpr MatrixAllocator() noexcept = default;
  template <class U>
  constexpr MatrixAllocator(const MatrixAllocator<U> &) noexcept {}

  [[nodiscard]] T *allocate(std::size_t count) {
    return std::allocator<T>{}.allocate(count);
  }
  void deallocate(T *pointer, std::size_t count) noexcept {
    std::allocator<T>{}.deallocate(pointer, count);
  }

  template <class U, class... Args>
  void construct(U *pointer, Args &&...args) {
    if constexpr (sizeof...(Args) == 0 &&
                  requires { typename U::UninitializedTag; }) {
      if (detail::construct_matrix_elements_for_overwrite) {
        std::construct_at(pointer, typename U::UninitializedTag{});
        return;
      }
    }
    std::construct_at(pointer, std::forward<Args>(args)...);
  }

  template <class U> struct rebind { using other = MatrixAllocator<U>; };
};

template <class T, class U>
constexpr bool operator==(MatrixAllocator<T>, MatrixAllocator<U>) noexcept {
  return true;
}

template <class T>
using MatrixVector = std::vector<T, MatrixAllocator<T>>;

template <class T>
void resize_for_overwrite(MatrixVector<T> &values, std::size_t size) {
  detail::MatrixOverwriteConstructionGuard guard;
  values.resize(size);
}

template <class T> class CowStorage {
public:
  CowStorage(std::span<const T> borrowed) : storage_(borrowed) {}
  CowStorage(std::vector<T> owned) : storage_(std::move(owned)) {}

  std::span<const T> span() const {
    return std::visit(
        [](const auto &value) { return std::span<const T>(value); }, storage_);
  }
  std::vector<T> into_owned() && {
    if (auto *owned = std::get_if<std::vector<T>>(&storage_))
      return std::move(*owned);
    const auto borrowed = std::get<std::span<const T>>(storage_);
    return {borrowed.begin(), borrowed.end()};
  }
  bool is_borrowed() const {
    return std::holds_alternative<std::span<const T>>(storage_);
  }

private:
  std::variant<std::span<const T>, std::vector<T>> storage_;
};

namespace detail {
template <class T, class S> std::span<const T> const_span(const S &storage) {
  if constexpr (requires { storage.span(); })
    return storage.span();
  else
    return std::span<const T>(storage);
}

template <class T, class S>
  requires requires(S &storage) { std::span<T>(storage); }
std::span<T> mutable_span(S &storage) {
  return std::span<T>(storage);
}
} // namespace detail

template <class T, class Storage = MatrixVector<T>> class DenseMatrix {
public:
  using value_type = T;
  using storage_type = Storage;

  explicit DenseMatrix(Storage values, std::size_t width)
      : values_(std::move(values)), width_(width) {
    validate();
  }

  template <class OtherStorage>
    requires (!std::same_as<std::remove_cvref_t<OtherStorage>, Storage> &&
              requires(OtherStorage &values) {
                values.begin();
                values.end();
              })
  explicit DenseMatrix(OtherStorage values, std::size_t width)
      : values_(std::make_move_iterator(values.begin()),
                std::make_move_iterator(values.end())),
        width_(width) {
    validate();
  }

  static DenseMatrix row(Storage values) {
    const auto width = detail::const_span<T>(values).size();
    return DenseMatrix(std::move(values), width);
  }
  template <class OtherStorage>
    requires (!std::same_as<std::remove_cvref_t<OtherStorage>, Storage>)
  static DenseMatrix row(OtherStorage values) {
    const auto width = values.size();
    return DenseMatrix(std::move(values), width);
  }
  static DenseMatrix column(Storage values) {
    return DenseMatrix(std::move(values), 1);
  }
  template <class OtherStorage>
    requires (!std::same_as<std::remove_cvref_t<OtherStorage>, Storage>)
  static DenseMatrix column(OtherStorage values) {
    return DenseMatrix(std::move(values), 1);
  }

  std::size_t width() const { return width_; }
  std::size_t height() const {
    const auto size = values().size();
    return width_ == 0 ? 0 : size / width_;
  }
  Dimensions dimensions() const { return {width(), height()}; }

  const T &at(std::size_t r, std::size_t c) const {
    if (r >= height() || c >= width_)
      throw std::out_of_range("matrix element out of range");
    return values()[r * width_ + c];
  }
  std::span<const T> values() const { return detail::const_span<T>(values_); }
  std::span<const T> row_slice(std::size_t r) const {
    if (r >= height())
      throw std::out_of_range("matrix row out of range");
    return values().subspan(r * width_, width_);
  }

  std::span<T> values_mut()
    requires requires(Storage &storage) { detail::mutable_span<T>(storage); }
  {
    return detail::mutable_span<T>(values_);
  }
  T &at(std::size_t r, std::size_t c)
    requires requires(Storage &storage) { detail::mutable_span<T>(storage); }
  {
    if (r >= height() || c >= width_)
      throw std::out_of_range("matrix element out of range");
    return values_mut()[r * width_ + c];
  }
  std::span<T> row_mut(std::size_t r)
    requires requires(Storage &storage) { detail::mutable_span<T>(storage); }
  {
    if (r >= height())
      throw std::out_of_range("matrix row out of range");
    return values_mut().subspan(r * width_, width_);
  }

  auto as_view() const {
    return DenseMatrix<T, std::span<const T>>(values(), width_);
  }
  auto as_view_mut()
    requires requires(Storage &storage) { detail::mutable_span<T>(storage); }
  {
    return DenseMatrix<T, std::span<T>>(values_mut(), width_);
  }

  auto split_rows(std::size_t r) const {
    if (r > height())
      throw std::out_of_range("matrix split row out of range");
    const auto split = r * width_;
    return std::pair{
        DenseMatrix<T, std::span<const T>>(values().first(split), width_),
        DenseMatrix<T, std::span<const T>>(values().subspan(split), width_)};
  }
  auto split_rows_mut(std::size_t r)
    requires requires(Storage &storage) { detail::mutable_span<T>(storage); }
  {
    if (r > height())
      throw std::out_of_range("matrix split row out of range");
    auto all = values_mut();
    const auto split = r * width_;
    return std::pair{DenseMatrix<T, std::span<T>>(all.first(split), width_),
                     DenseMatrix<T, std::span<T>>(all.subspan(split), width_)};
  }

  Storage into_storage() && { return std::move(values_); }

  std::vector<DenseMatrix<T, std::span<const T>>>
  row_chunks(std::size_t chunk_rows) const {
    if (chunk_rows == 0)
      throw std::invalid_argument("row chunk size must be nonzero");
    std::vector<DenseMatrix<T, std::span<const T>>> result;
    for (std::size_t r = 0; r < height(); r += chunk_rows) {
      const auto count = std::min(chunk_rows, height() - r);
      result.emplace_back(values().subspan(r * width_, count * width_), width_);
    }
    return result;
  }

  void scale_row(std::size_t r, T factor)
    requires requires(Storage &storage) { detail::mutable_span<T>(storage); }
  {
    for (T &value : row_mut(r))
      value *= factor;
  }
  void scale(T factor)
    requires requires(Storage &storage) { detail::mutable_span<T>(storage); }
  {
    auto values = values_mut();
    T *const data = values.data();
    cilk_for (std::size_t i = 0; i < values.size(); ++i)
      data[i] *= factor;
  }

  template <p3_field::Field F, std::size_t D>
  auto flatten_to_base() const
    requires std::same_as<T, p3_field::BinomialExtensionField<F, D>>
  {
    auto flat = p3_field::flatten_to_base<F, D>(values());
    return DenseMatrix<F>(std::move(flat), width_ * D);
  }

  DenseMatrix<T> to_owned() const {
    return DenseMatrix<T>(std::vector<T>(values().begin(), values().end()),
                          width_);
  }

  DenseMatrix<T> bit_reversed_zero_pad(std::size_t added_bits) const
    requires p3_field::PrimeCharacteristicRing<T>
  {
    if (added_bits >= std::numeric_limits<std::size_t>::digits ||
        values().size() >
            (std::numeric_limits<std::size_t>::max() >> added_bits))
      throw std::overflow_error("matrix padding size overflow");
    if (added_bits == 0)
      return to_owned();
    std::vector<T> padded(values().size() << added_bits, p3_field::zero<T>());
    const auto source = values();
    const std::size_t row_stride = std::size_t{1} << added_bits;
    T *const destination = padded.data();
    const std::ptrdiff_t row_count =
        static_cast<std::ptrdiff_t>(height());
    cilk_for (std::ptrdiff_t row = 0; row != row_count; ++row) {
      const std::size_t r = static_cast<std::size_t>(row);
      std::copy_n(source.data() + r * width_, width_,
                  destination + r * row_stride * width_);
    }
    return DenseMatrix<T>(std::move(padded), width_);
  }

private:
  void validate() const {
    const auto size = detail::const_span<T>(values_).size();
    if (width_ == 0) {
      if (size != 0)
        throw std::invalid_argument("nonempty matrix cannot have zero width");
      return;
    }
    if (size % width_ != 0)
      throw std::invalid_argument("matrix storage is not row aligned");
  }

  Storage values_;
  std::size_t width_;
};

template <class T> using RowMajorMatrix = DenseMatrix<T, MatrixVector<T>>;
template <class T>
using RowMajorMatrixView = DenseMatrix<T, std::span<const T>>;
template <class T> using RowMajorMatrixViewMut = DenseMatrix<T, std::span<T>>;
template <class T> using RowMajorMatrixCow = DenseMatrix<T, CowStorage<T>>;

template <class T, class S>
void swap_rows(DenseMatrix<T, S> &matrix, std::size_t i, std::size_t j)
  requires requires(S &storage) { detail::mutable_span<T>(storage); }
{
  if (i >= matrix.height() || j >= matrix.height())
    throw std::out_of_range("swap row out of range");
  if (i == j)
    return;
  auto a = matrix.row_mut(i);
  auto b = matrix.row_mut(j);
  std::swap_ranges(a.begin(), a.end(), b.begin());
}

template <class T, class S>
void reverse_matrix_index_bits(DenseMatrix<T, S> &matrix)
  requires requires(S &storage) { detail::mutable_span<T>(storage); }
{
  const std::size_t height = matrix.height();
  const std::size_t width = matrix.width();
  const auto bits = p3_field::log2_strict_usize_or_throw(height);
  T *const values = matrix.values_mut().data();
  // The i < j guard assigns each bit-reversal pair to exactly one iteration,
  // so no two iterations access the same row.
  cilk_for (std::size_t i = 0; i < height; ++i) {
    const auto j = p3_util::reverse_bits_len(i, bits);
    if (i < j) {
      T *const first = values + i * width;
      T *const second = values + j * width;
      std::swap_ranges(first, first + width, second);
    }
  }
}

template <Matrix M> auto materialize(const M &matrix) {
  using T = matrix_value_t<M>;
  std::vector<T> values;
  values.reserve(matrix.width() * matrix.height());
  for (std::size_t r = 0; r < matrix.height(); ++r)
    for (std::size_t c = 0; c < matrix.width(); ++c)
      values.push_back(matrix.at(r, c));
  return RowMajorMatrix<T>(std::move(values), matrix.width());
}

} // namespace p3_matrix
