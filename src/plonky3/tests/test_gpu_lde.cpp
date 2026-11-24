// Golden test: Kitsune GPU coset LDE vs Radix2Bowers.
// Built by the hybrid dft-gpu Makefile target (not the Catch2 suite).

#include "p3_baby_bear.hpp"
#include "p3_commit.hpp"
#include "p3_dft.hpp"
#include "p3_dft/gpu_keccak_trace.hpp"
#include "p3_dft/gpu_sha256_merkle.hpp"
#include "p3_dft/kitsune_gpu_bowers.hpp"
#include "p3_dft/lde_abi.h"
#include "p3_keccak_air.hpp"
#include "p3_matrix.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"
#include "p3_uni_stark.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using BabyBear = p3_baby_bear::BabyBear;
using Challenge = p3_baby_bear::Challenge;
using FieldHash = p3_symmetric::SerializingHasher<p3_sha256::Sha256>;
using Compress =
    p3_symmetric::CompressionFunctionFromHasher<p3_sha256::Sha256, 2, 32>;
using Mmcs = p3_merkle_tree::MerkleTreeMmcs<BabyBear, std::uint8_t, FieldHash,
                                            Compress, 2, 32>;

static int compare_lde(int log_n, int width, int added_bits) {
  const std::size_t n = std::size_t{1} << log_n;
  std::vector<BabyBear> values(n * std::size_t(width));
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = BabyBear::from_u32(static_cast<std::uint32_t>(i * 17u + 5u));

  const BabyBear shift = BabyBear::generator();
  p3_dft::Radix2Bowers cpu;
  p3_dft::KitsuneGpuBowers gpu;

  auto cpu_in = values;
  auto gpu_in = values;
  auto cpu_out = cpu.coset_lde_batch_bit_reversed(
      p3_matrix::RowMajorMatrix<BabyBear>(std::move(cpu_in),
                                          static_cast<std::size_t>(width)),
      static_cast<std::size_t>(added_bits), shift);
  auto gpu_out = gpu.coset_lde_batch_bit_reversed(
      p3_matrix::RowMajorMatrix<BabyBear>(std::move(gpu_in),
                                          static_cast<std::size_t>(width)),
      static_cast<std::size_t>(added_bits), shift);

  if (cpu_out.height() != gpu_out.height() ||
      cpu_out.width() != gpu_out.width()) {
    std::printf("DIM mismatch log=%d w=%d add=%d\n", log_n, width, added_bits);
    return 1;
  }
  std::size_t mism = 0;
  for (std::size_t i = 0; i < cpu_out.values().size(); ++i)
    if (cpu_out.values()[i] != gpu_out.values()[i])
      ++mism;
  std::printf("log=%d width=%d added=%d mismatches=%zu / %zu\n", log_n, width,
              added_bits, mism, cpu_out.values().size());
  return mism == 0 ? 0 : 1;
}

static int compare_gpu_sha256_merkle() {
  constexpr std::size_t n = 16;
  constexpr std::size_t width = 64;
  constexpr std::size_t added_bits = 1;
  constexpr std::size_t output_height = n << added_bits;
  std::vector<BabyBear> input(n * width);
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = BabyBear::from_u32(static_cast<std::uint32_t>(i * 29 + 7));

  std::vector<BabyBear> output(output_height * width);
  std::vector<std::uint8_t> tree((2 * output_height - 1) * 32);
  p3_bb_coset_lde_bitrev_sha256_u32(
      reinterpret_cast<const std::uint32_t *>(input.data()),
      reinterpret_cast<std::uint32_t *>(output.data()), tree.data(), n, width,
      added_bits, BabyBear::generator().monty_value());

  auto expected_lde = p3_dft::Radix2Bowers{}.coset_lde_batch_bit_reversed(
      p3_matrix::RowMajorMatrix<BabyBear>(std::move(input), width), added_bits,
      BabyBear::generator());
  Mmcs mmcs(FieldHash(p3_sha256::Sha256{}),
            Compress(p3_sha256::Sha256{}), 0);
  auto [commitment, ignored] =
      mmcs.commit(std::vector<p3_matrix::RowMajorMatrix<BabyBear>>{
          std::move(expected_lde)});
  const bool matches = std::equal(tree.end() - 32, tree.end(),
                                  commitment[0].begin());
  std::printf("GPU SHA-256 Merkle root %s\n", matches ? "OK" : "MISMATCH");
  return matches ? 0 : 1;
}

static int compare_device_resident_ops() {
  constexpr std::size_t n = 16;
  constexpr std::size_t width = 64;
  constexpr std::size_t added_bits = 1;
  constexpr std::size_t output_height = n << added_bits;
  std::vector<BabyBear> input(n * width);
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = BabyBear::from_u32(
        static_cast<std::uint32_t>(i * 31 + 11));
  auto expected = p3_dft::Radix2Bowers{}
                      .coset_lde_batch_bit_reversed(
                          p3_matrix::RowMajorMatrix<BabyBear>(
                              input, width),
                          added_bits, BabyBear::generator());
  std::vector<std::uint8_t> tree(
      (2 * output_height - 1) * 32);
  void *handle = p3_bb_coset_lde_bitrev_device_sha256_u32(
      reinterpret_cast<const std::uint32_t *>(input.data()),
      tree.data(), n, width, added_bits,
      BabyBear::generator().monty_value());
  if (!handle)
    return 1;

  const std::array<std::size_t, 3> indices{0, 7,
                                           output_height - 1};
  std::vector<BabyBear> rows(indices.size() * width);
  p3_gpu_lde_copy_rows(
      handle, indices.data(), indices.size(), width,
      reinterpret_cast<std::uint32_t *>(rows.data()));
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < indices.size(); ++i)
    for (std::size_t column = 0; column < width; ++column)
      mismatches +=
          rows[i * width + column] !=
          expected.at(indices[i], column);

  constexpr std::size_t logical_begin = output_height - 3;
  constexpr std::size_t logical_count = 3;
  constexpr std::size_t logical_extra = 2;
  std::vector<BabyBear> logical(
      (logical_count + logical_extra) * width);
  p3_gpu_lde_copy_logical_range(
      handle, logical_begin, logical_count, logical_extra,
      reinterpret_cast<std::uint32_t *>(logical.data()));
  const auto reverse_bits = [](std::size_t value) {
    std::size_t result = 0;
    for (std::size_t bit = 0; bit < 5; ++bit) {
      result = (result << 1) | (value & 1);
      value >>= 1;
    }
    return result;
  };
  for (std::size_t i = 0; i < logical_count + logical_extra; ++i) {
    const std::size_t logical_row =
        (logical_begin + i) % output_height;
    const std::size_t physical_row = reverse_bits(logical_row);
    for (std::size_t column = 0; column < width; ++column)
      mismatches +=
          logical[i * width + column] !=
          expected.at(physical_row, column);
  }

  constexpr std::size_t interpolation_rows = n;
  std::vector<std::uint32_t> weights(interpolation_rows * 4);
  for (std::size_t i = 0; i < weights.size(); ++i)
    weights[i] =
        BabyBear::from_u32(static_cast<std::uint32_t>(i + 3))
            .monty_value();
  std::vector<std::uint32_t> interpolated(width * 4);
  p3_gpu_lde_interpolate_ext4(handle, weights.data(),
                              interpolation_rows,
                              interpolated.data());
  for (std::size_t column = 0; column < width; ++column)
    for (std::size_t basis = 0; basis < 4; ++basis) {
      BabyBear sum = p3_field::zero<BabyBear>();
      for (std::size_t row = 0; row < interpolation_rows; ++row)
        sum += expected.at(row, column) *
               BabyBear::from_monty_raw(weights[row * 4 + basis]);
      mismatches +=
          sum.monty_value() != interpolated[column * 4 + basis];
    }

  std::vector<std::uint32_t> powers(width * 4);
  for (std::size_t i = 0; i < powers.size(); ++i)
    powers[i] =
        BabyBear::from_u32(static_cast<std::uint32_t>(i + 5))
            .monty_value();
  std::vector<std::uint32_t> compressed(output_height * 4);
  p3_gpu_lde_compress_ext4(handle, powers.data(), compressed.data());
  for (std::size_t row = 0; row < output_height; ++row)
    for (std::size_t basis = 0; basis < 4; ++basis) {
      BabyBear sum = p3_field::zero<BabyBear>();
      for (std::size_t column = 0; column < width; ++column)
        sum += expected.at(row, column) *
               BabyBear::from_monty_raw(powers[column * 4 + basis]);
      mismatches +=
          sum.monty_value() != compressed[row * 4 + basis];
    }
  p3_gpu_lde_free(handle);
  std::printf("GPU device-resident operations %s\n",
              mismatches == 0 ? "OK" : "MISMATCH");
  return mismatches == 0 ? 0 : 1;
}

static int compare_keccak_quotient() {
  const p3_dft::GpuSha256FieldHash enable_device_lde;
  static_cast<void>(enable_device_lde);
  using Domain = p3_field::TwoAdicMultiplicativeCoset<BabyBear>;
  p3_keccak_air::KeccakState first{};
  p3_keccak_air::KeccakState second{};
  for (std::size_t i = 0; i < first.size(); ++i) {
    first[i] = UINT64_C(0x0102030405060708) * (i + 1);
    second[i] = UINT64_C(0x9e3779b97f4a7c15) * (i + 3);
  }
  const std::array<p3_keccak_air::KeccakState, 2> inputs{first, second};
  const auto trace = p3_keccak_air::generate_trace_rows<BabyBear>(
      std::vector<p3_keccak_air::KeccakState>(
          inputs.begin(), inputs.end()),
      0);
  const Domain trace_domain =
      *Domain::new_(BabyBear::one(), 6);
  const Domain quotient_domain =
      p3_commit::create_disjoint_domain(trace_domain, 256);
  constexpr std::size_t added_bits = 2;
  p3_dft::Radix2Bowers cpu_dft;
  p3_dft::KitsuneGpuBowers gpu_dft;
  auto cpu_lde = cpu_dft.coset_lde_batch_bit_reversed(
      trace, added_bits, quotient_domain.shift());
  auto gpu_lde = gpu_dft.coset_lde_batch_bit_reversed(
      trace, added_bits, quotient_domain.shift());
  auto generated_gpu_lde = gpu_dft.coset_lde_batch_bit_reversed(
      p3_dft::GpuKeccakTrace(inputs), added_bits,
      quotient_domain.shift());
  const auto generated = generated_gpu_lde.materialize_host();
  std::size_t trace_mismatches = 0;
  for (std::size_t i = 0; i < generated.values().size(); ++i)
    trace_mismatches += generated.values()[i] != cpu_lde.values()[i];
  std::printf("GPU-generated Keccak trace LDE %s (%zu mismatches)\n",
              trace_mismatches == 0 ? "OK" : "MISMATCH",
              trace_mismatches);
  p3_matrix::reverse_matrix_index_bits(cpu_lde);

  std::vector<std::uint32_t> isolated_weights(4 * 3182);
  isolated_weights[3181 * 4] = BabyBear::one().monty_value();
  std::vector<std::uint32_t> zero_selector(256);
  std::vector<std::uint32_t> one_selector(
      256, BabyBear::one().monty_value());
  std::vector<std::uint32_t> isolated_output(256 * 4);
  p3_gpu_lde_keccak_quotient_ext4(
      gpu_lde.device_handle(), 4, isolated_weights.data(),
      zero_selector.data(), one_selector.data(), one_selector.data(),
      isolated_output.data());
  std::size_t isolated_mismatches = 0;
  for (std::size_t row = 0; row < 256; ++row) {
    const std::size_t next = (row + 4) % 256;
    const BabyBear expected =
        (BabyBear::one() - cpu_lde.at(row, 23)) *
        (cpu_lde.at(row, 2564) - cpu_lde.at(next, 224));
    isolated_mismatches +=
        isolated_output[row * 4] != expected.monty_value();
    for (std::size_t basis = 1; basis < 4; ++basis)
      isolated_mismatches += isolated_output[row * 4 + basis] != 0;
  }
  std::printf("  isolated last constraint mismatches=%zu\n",
              isolated_mismatches);

  const std::array<Challenge, 4> alphas{
      Challenge::zero(),
      Challenge::generator(),
      Challenge(std::array<BabyBear, 4>{
          BabyBear::from_u32(3), BabyBear::from_u32(5),
          BabyBear::from_u32(7), BabyBear::from_u32(11)}),
      Challenge(std::array<BabyBear, 4>{
          BabyBear::from_u32(1234567), BabyBear::from_u32(7654321),
          BabyBear::from_u32(42), BabyBear::from_u32(99)})};
  std::size_t mismatches = trace_mismatches + isolated_mismatches;
  for (const Challenge alpha : alphas) {
    const auto expected = p3_uni_stark::quotient_values<BabyBear, Challenge>(
        p3_keccak_air::KeccakAir{}, std::span<const BabyBear>{},
        trace_domain, quotient_domain, cpu_lde, alpha);
    const auto actual = p3_uni_stark::quotient_values<BabyBear, Challenge>(
        p3_keccak_air::KeccakAir{}, std::span<const BabyBear>{},
        trace_domain, quotient_domain, gpu_lde, alpha);
    for (std::size_t row = 0; row < actual.size(); ++row)
      for (std::size_t basis = 0; basis < 4; ++basis)
      {
        const bool differs =
            actual[row].as_basis_coefficients()[basis] !=
            expected[row].as_basis_coefficients()[basis];
        mismatches += differs;
      }
  }
  std::printf("GPU Keccak quotient %s (%zu coefficient mismatches)\n",
              mismatches == 0 ? "OK" : "MISMATCH", mismatches);
  return mismatches == 0 ? 0 : 1;
}

int main() {
  int rc = 0;
  rc |= compare_lde(4, 1, 1);
  rc |= compare_lde(6, 3, 1);
  rc |= compare_lde(8, 4, 1);
  rc |= compare_lde(10, 8, 1);
  rc |= compare_lde(8, 2, 2);
  rc |= compare_gpu_sha256_merkle();
  rc |= compare_device_resident_ops();
  rc |= compare_keccak_quotient();
  if (rc)
    std::printf("GPU LDE GOLDEN FAILED\n");
  else
    std::printf("GPU LDE GOLDEN OK\n");
  return rc;
}
