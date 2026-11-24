#pragma once

#include "p3_matrix.hpp"

#include <optional>
#include <span>
#include <stdexcept>

namespace p3_air {

template <class T> class RowWindow {
public:
  RowWindow(std::span<const T> current, std::span<const T> next)
      : current_(current), next_(next) {
    if (current.size() != next.size())
      throw std::invalid_argument("AIR window row widths differ");
  }

  template <class Storage>
  static RowWindow from_view(
      const p3_matrix::DenseMatrix<T, Storage> &view) {
    if (view.height() != 2)
      throw std::invalid_argument("AIR window requires exactly two rows");
    return RowWindow(view.row_slice(0), view.row_slice(1));
  }

  std::span<const T> current_slice() const { return current_; }
  std::span<const T> next_slice() const { return next_; }

  std::optional<T> current(std::size_t index) const {
    if (index >= current_.size())
      return std::nullopt;
    return current_[index];
  }
  std::optional<T> next(std::size_t index) const {
    if (index >= next_.size())
      return std::nullopt;
    return next_[index];
  }
  std::size_t width() const { return current_.size(); }

private:
  std::span<const T> current_;
  std::span<const T> next_;
};

template <class Window, class T>
concept WindowAccess = requires(const Window &window, std::size_t index) {
  { window.current_slice() } -> std::same_as<std::span<const T>>;
  { window.next_slice() } -> std::same_as<std::span<const T>>;
  { window.current(index) } -> std::same_as<std::optional<T>>;
  { window.next(index) } -> std::same_as<std::optional<T>>;
};

} // namespace p3_air
