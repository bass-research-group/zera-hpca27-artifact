#pragma once

#include "lde_abi.h"
#include "p3_baby_bear.hpp"
#include "p3_matrix.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <concepts>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_dft {

template <class F> class GpuLdeMatrix {
public:
  using value_type = F;
  using Digest = std::array<std::uint8_t, 32>;

  class PinnedRowPairs {
  public:
    PinnedRowPairs(void *data, std::size_t next_offset,
                   std::size_t width)
        : data_(data), next_offset_(next_offset), width_(width) {}

    std::span<const F> current(std::size_t row) const {
      return {values() + row * width_, width_};
    }
    std::span<const F> next(std::size_t row) const {
      return {values() + (next_offset_ + row) * width_, width_};
    }

  private:
    const F *values() const { return static_cast<const F *>(data_); }
    void *data_;
    std::size_t next_offset_;
    std::size_t width_;
  };

  GpuLdeMatrix(p3_matrix::RowMajorMatrix<F> host)
      : host_(std::make_unique<p3_matrix::RowMajorMatrix<F>>(
            std::move(host))) {}

  GpuLdeMatrix(void *device, std::size_t height, std::size_t width,
               std::vector<std::uint8_t> raw_tree)
    requires std::same_as<F, p3_baby_bear::BabyBear>
      : device_(device), height_(height), width_(width),
        digest_layers_(decode_tree(height, std::move(raw_tree))) {
    static_assert(sizeof(F) == sizeof(std::uint32_t));
    static_assert(std::is_trivially_copyable_v<F>);
    if (!device_)
      throw std::runtime_error("GPU LDE allocation failed");
  }

  GpuLdeMatrix(GpuLdeMatrix &&other) noexcept = default;
  GpuLdeMatrix &operator=(GpuLdeMatrix &&other) noexcept = default;
  GpuLdeMatrix(const GpuLdeMatrix &) = delete;
  GpuLdeMatrix &operator=(const GpuLdeMatrix &) = delete;

  [[nodiscard]] std::size_t width() const {
    return host_ ? host_->width() : width_;
  }
  [[nodiscard]] std::size_t height() const {
    return host_ ? host_->height() : height_;
  }
  [[nodiscard]] bool is_device_backed() const noexcept {
    return device_ != nullptr;
  }
  [[nodiscard]] const void *device_handle() const noexcept {
    return device_.get();
  }

  F at(std::size_t row, std::size_t column) const {
    if (row >= height() || column >= width())
      throw std::out_of_range("GPU LDE matrix index out of bounds");
    ensure_host_materialized();
    return host_->at(row, column);
  }

  std::span<const F> row_slice(std::size_t row) const {
    ensure_host_materialized();
    return host_->row_slice(row);
  }

  std::span<const F> values() const {
    ensure_host_materialized();
    return host_->values();
  }

  [[nodiscard]] const p3_matrix::RowMajorMatrix<F> *host_matrix() const {
    return host_.get();
  }

  std::vector<std::vector<F>>
  read_rows(std::span<const std::size_t> indices) const {
    std::vector<std::vector<F>> result(
        indices.size(), std::vector<F>(width()));
    if (host_) {
      for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto row = host_->row_slice(indices[i]);
        std::copy(row.begin(), row.end(), result[i].begin());
      }
      return result;
    }
    std::vector<F> flat(indices.size() * width());
    p3_gpu_lde_copy_rows(device_.get(), indices.data(), indices.size(), width(),
                         reinterpret_cast<std::uint32_t *>(flat.data()));
    for (std::size_t i = 0; i < indices.size(); ++i)
      std::copy_n(flat.begin() + static_cast<std::ptrdiff_t>(i * width()),
                  width(), result[i].begin());
    return result;
  }

  PinnedRowPairs read_logical_row_pairs(std::size_t begin,
                                        std::size_t count,
                                        std::size_t next_step) const {
    if (!device_)
      throw std::logic_error("row-pair staging requires a device LDE");
    const std::size_t bytes =
        (count + next_step) * width() * sizeof(F);
    ensure_pinned_buffer(0, bytes);
    p3_gpu_lde_copy_logical_range(
        device_.get(), begin, count, next_step,
        reinterpret_cast<std::uint32_t *>(pinned_pairs_[0].get()));
    return PinnedRowPairs(pinned_pairs_[0].get(), next_step, width());
  }

  void start_logical_row_pairs(std::size_t slot, std::size_t begin,
                               std::size_t count,
                               std::size_t next_step) const {
    if (!device_ || slot >= pinned_pairs_.size())
      throw std::invalid_argument("invalid async row-pair staging request");
    const std::size_t bytes =
        (count + next_step) * width() * sizeof(F);
    ensure_pinned_buffer(slot, bytes);
    p3_gpu_lde_copy_logical_range_async(
        device_.get(), begin, count, next_step,
        reinterpret_cast<std::uint32_t *>(pinned_pairs_[slot].get()));
  }

  PinnedRowPairs finish_logical_row_pairs(
      std::size_t slot, std::size_t next_step) const {
    if (!device_ || slot >= pinned_pairs_.size() ||
        !pinned_pairs_[slot])
      throw std::invalid_argument("invalid async row-pair completion");
    p3_gpu_lde_wait_logical_copy(device_.get());
    return PinnedRowPairs(pinned_pairs_[slot].get(), next_step,
                          width());
  }

  template <class EF>
    requires (p3_field::field_traits<EF>::DIMENSION == 4)
  std::vector<EF> interpolate_ext4(
      std::span<const EF> weights, std::size_t rows) const {
    if (!device_ || rows > height() || weights.size() < rows)
      throw std::invalid_argument("invalid device interpolation");
    std::vector<std::uint32_t> raw_weights(rows * 4);
    for (std::size_t row = 0; row < rows; ++row) {
      const auto &coefficients = weights[row].as_basis_coefficients();
      for (std::size_t basis = 0; basis < 4; ++basis)
        std::memcpy(&raw_weights[row * 4 + basis],
                    &coefficients[basis], sizeof(std::uint32_t));
    }
    std::vector<std::uint32_t> raw_output(width() * 4);
    p3_gpu_lde_interpolate_ext4(device_.get(), raw_weights.data(),
                                rows, raw_output.data());
    return decode_ext4<EF>(raw_output, width());
  }

  template <class EF>
    requires (p3_field::field_traits<EF>::DIMENSION == 4)
  std::vector<EF> compress_ext4(
      std::span<const EF> powers) const {
    if (!device_ || powers.size() < width())
      throw std::invalid_argument("invalid device compression");
    std::vector<std::uint32_t> raw_powers(width() * 4);
    for (std::size_t column = 0; column < width(); ++column) {
      const auto &coefficients =
          powers[column].as_basis_coefficients();
      for (std::size_t basis = 0; basis < 4; ++basis)
        std::memcpy(&raw_powers[column * 4 + basis],
                    &coefficients[basis], sizeof(std::uint32_t));
    }
    std::vector<std::uint32_t> raw_output(height() * 4);
    p3_gpu_lde_compress_ext4(device_.get(), raw_powers.data(),
                             raw_output.data());
    return decode_ext4<EF>(raw_output, height());
  }

  template <class EF>
    requires (std::same_as<F, p3_baby_bear::BabyBear> &&
              p3_field::field_traits<EF>::DIMENSION == 4)
  std::vector<EF> keccak_quotient_ext4(
      const std::vector<std::vector<F>> &alpha_weights,
      std::span<const F> is_first, std::span<const F> is_transition,
      std::span<const F> inverse_vanishing,
      std::size_t next_step) const {
    constexpr std::size_t keccak_width = 2633;
    constexpr std::size_t keccak_constraints = 3182;
    if (!device_ || width() != keccak_width ||
        alpha_weights.size() != 4 ||
        is_first.size() != height() ||
        is_transition.size() != height() ||
        inverse_vanishing.size() != height() ||
        next_step >= height())
      throw std::invalid_argument("invalid device Keccak quotient");
    std::vector<std::uint32_t> raw_weights(4 * keccak_constraints);
    for (std::size_t basis = 0; basis < 4; ++basis) {
      if (alpha_weights[basis].size() != keccak_constraints)
        throw std::invalid_argument(
            "invalid device Keccak constraint layout");
      for (std::size_t constraint = 0;
           constraint < keccak_constraints; ++constraint)
        std::memcpy(&raw_weights[constraint * 4 + basis],
                    &alpha_weights[basis][constraint],
                    sizeof(std::uint32_t));
    }
    std::vector<std::uint32_t> raw_first(height());
    std::vector<std::uint32_t> raw_transition(height());
    std::vector<std::uint32_t> raw_inverse(height());
    std::memcpy(raw_first.data(), is_first.data(),
                height() * sizeof(std::uint32_t));
    std::memcpy(raw_transition.data(), is_transition.data(),
                height() * sizeof(std::uint32_t));
    std::memcpy(raw_inverse.data(), inverse_vanishing.data(),
                height() * sizeof(std::uint32_t));
    std::vector<std::uint32_t> raw_output(height() * 4);
    p3_gpu_lde_keccak_quotient_ext4(
        device_.get(), next_step, raw_weights.data(), raw_first.data(),
        raw_transition.data(), raw_inverse.data(), raw_output.data());
    return decode_ext4<EF>(raw_output, height());
  }

  p3_matrix::RowMajorMatrix<F> into_host() && {
    if (!host_)
      throw std::logic_error("device-backed LDE is not host materialized");
    return std::move(*host_);
  }

  p3_matrix::RowMajorMatrix<F> materialize_host() const {
    if (host_) {
      p3_matrix::MatrixVector<F> copy(host_->values().begin(),
                                      host_->values().end());
      return p3_matrix::RowMajorMatrix<F>(std::move(copy), width());
    }
    p3_matrix::MatrixVector<F> values;
    p3_matrix::resize_for_overwrite(values, height() * width());
    p3_gpu_lde_copy_all(
        device_.get(), reinterpret_cast<std::uint32_t *>(values.data()));
    return p3_matrix::RowMajorMatrix<F>(std::move(values), width());
  }

  void ensure_host_materialized() const {
    std::lock_guard lock(*host_mutex_);
    if (!host_)
      host_ = std::make_unique<p3_matrix::RowMajorMatrix<F>>(
          materialize_host());
  }

  GpuLdeMatrix into_materialized_host() && {
    ensure_host_materialized();
    return GpuLdeMatrix(std::move(*host_));
  }

  std::optional<std::vector<std::vector<Digest>>>
  take_precomputed_digest_layers() const {
    if (!digest_layers_)
      return std::nullopt;
    auto result = std::move(*digest_layers_);
    digest_layers_.reset();
    return result;
  }

private:
  struct DeviceDeleter {
    void operator()(void *pointer) const { p3_gpu_lde_free(pointer); }
  };
  struct PinnedDeleter {
    void operator()(void *pointer) const { p3_gpu_host_free(pointer); }
  };

  void ensure_pinned_buffer(std::size_t slot,
                            std::size_t bytes) const {
    if (bytes <= pinned_pairs_capacity_[slot])
      return;
    pinned_pairs_[slot].reset(p3_gpu_host_alloc(bytes));
    if (!pinned_pairs_[slot])
      throw std::bad_alloc();
    pinned_pairs_capacity_[slot] = bytes;
  }

  static std::optional<std::vector<std::vector<Digest>>>
  decode_tree(std::size_t height, std::vector<std::uint8_t> raw) {
    if (!std::has_single_bit(height) ||
        raw.size() != (2 * height - 1) * Digest{}.size())
      return std::nullopt;
    std::vector<std::vector<Digest>> layers;
    std::size_t count = height;
    std::size_t offset = 0;
    while (count != 0) {
      std::vector<Digest> layer(count);
      std::memcpy(layer.data(), raw.data() + offset * Digest{}.size(),
                  count * Digest{}.size());
      layers.push_back(std::move(layer));
      offset += count;
      if (count == 1)
        break;
      count /= 2;
    }
    return layers;
  }

  template <class EF>
  static std::vector<EF>
  decode_ext4(std::span<const std::uint32_t> raw,
              std::size_t count) {
    std::vector<EF> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      std::array<F, 4> coefficients;
      for (std::size_t basis = 0; basis < 4; ++basis)
        std::memcpy(&coefficients[basis],
                    &raw[i * 4 + basis], sizeof(std::uint32_t));
      result.emplace_back(coefficients);
    }
    return result;
  }

  mutable std::unique_ptr<p3_matrix::RowMajorMatrix<F>> host_;
  mutable std::unique_ptr<std::mutex> host_mutex_ =
      std::make_unique<std::mutex>();
  mutable std::array<std::unique_ptr<void, PinnedDeleter>, 2>
      pinned_pairs_;
  mutable std::array<std::size_t, 2> pinned_pairs_capacity_{};
  // Destroy the device handle first so its copy stream is synchronized before
  // either pinned destination buffer is released.
  std::unique_ptr<void, DeviceDeleter> device_;
  std::size_t height_ = 0;
  std::size_t width_ = 0;
  mutable std::optional<std::vector<std::vector<Digest>>> digest_layers_;
};

} // namespace p3_dft
