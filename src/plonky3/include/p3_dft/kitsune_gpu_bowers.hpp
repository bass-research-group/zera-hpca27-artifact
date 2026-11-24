#pragma once

#include "p3_baby_bear.hpp"
#include "p3_dft/gpu_keccak_trace.hpp"
#include "p3_dft/gpu_lde_matrix.hpp"
#include "p3_dft/radix_2_bowers.hpp"
#include "p3_dft/traits.hpp"
#include "p3_dft/gpu_sha256_merkle.hpp"
#include "p3_matrix.hpp"
#include "lde_abi.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_dft {

// DFT backend: GPU coset LDE (Kitsune/Zera); all other APIs inherit from
// Radix2Bowers (OpenCilk CPU).
class KitsuneGpuBowers : public Radix2Bowers {
public:
  using Radix2Bowers::Radix2Bowers;
  template <class F> using LdeMatrix = GpuLdeMatrix<F>;

  template <p3_field::TwoAdicField F>
  GpuLdeMatrix<F>
  coset_lde_batch_bit_reversed(p3_matrix::RowMajorMatrix<F> matrix,
                               std::size_t added_bits, F shift) const {
    if constexpr (!std::is_same_v<F, p3_baby_bear::BabyBear>) {
      return GpuLdeMatrix<F>(
          Radix2Bowers::coset_lde_batch_bit_reversed(
              std::move(matrix), added_bits, shift));
    } else {
      if (shift == p3_field::zero<F>())
        throw std::invalid_argument("coset shift cannot be zero");
      detail::validate_added_bits(matrix, added_bits);

      const bool profile = std::getenv("P3_PROFILE") != nullptr;
      const auto start = std::chrono::steady_clock::now();

      const std::size_t height = matrix.height();
      const std::size_t width = matrix.width();
      const std::size_t out_height = height << added_bits;

      const auto *in =
          reinterpret_cast<const std::uint32_t *>(matrix.values().data());
      if (gpu_sha256_merkle_enabled(width)) {
        std::vector<std::uint8_t> tree((2 * out_height - 1) * 32);
        void *device = p3_bb_coset_lde_bitrev_device_sha256_u32(
            in, tree.data(), height, width, added_bits,
            shift.monty_value());
        if (profile)
          std::cerr << "profile LDE gpu coset_lde_bitrev: "
                    << std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count()
                    << " s\n";
        return GpuLdeMatrix<F>(device, out_height, width,
                               std::move(tree));
      }

      auto host = Radix2Bowers::coset_lde_batch_bit_reversed(
          std::move(matrix), added_bits, shift);
      if (profile)
        std::cerr << "profile LDE gpu coset_lde_bitrev: "
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start)
                         .count()
                  << " s\n";

      return GpuLdeMatrix<F>(std::move(host));
    }
  }

  GpuLdeMatrix<p3_baby_bear::BabyBear>
  coset_lde_batch_bit_reversed(GpuKeccakTrace trace,
                               std::size_t added_bits,
                               p3_baby_bear::BabyBear shift) const {
    if (shift == p3_field::zero<p3_baby_bear::BabyBear>())
      throw std::invalid_argument("coset shift cannot be zero");
    if (added_bits >= std::numeric_limits<std::size_t>::digits ||
        trace.height() >
            (std::numeric_limits<std::size_t>::max() >> added_bits))
      throw std::invalid_argument("invalid GPU Keccak LDE size");
    if (!gpu_sha256_merkle_enabled(trace.width()))
      throw std::logic_error("GPU Keccak trace path is disabled");
    const std::size_t output_height = trace.height() << added_bits;
    std::vector<std::uint8_t> tree((2 * output_height - 1) * 32);
    void *device = p3_bb_keccak_trace_lde_device_sha256_u64(
        trace.inputs().data(), trace.num_inputs(), trace.height(),
        tree.data(), added_bits, shift.monty_value());
    return GpuLdeMatrix<p3_baby_bear::BabyBear>(
        device, output_height, trace.width(), std::move(tree));
  }
};

static_assert(TwoAdicSubgroupDft<KitsuneGpuBowers, p3_baby_bear::BabyBear>);

} // namespace p3_dft
