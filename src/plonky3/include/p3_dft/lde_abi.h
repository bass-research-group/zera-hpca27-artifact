#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// BabyBear Montgomery u32 coset LDE in FRI bit-reversed physical layout.
//
// Input:  `in` has height * width elements (natural-order evaluations).
// Output: `out` must hold (height << added_bits) * width elements.
// `shift_monty` is the coset shift in Montgomery form.
//
// Semantically matches Radix2Bowers::coset_lde_batch_bit_reversed.
void p3_bb_coset_lde_bitrev_u32(const uint32_t *in, uint32_t *out,
                                size_t height, size_t width, size_t added_bits,
                                uint32_t shift_monty);

// LDE plus a complete binary SHA-256 Merkle tree over the output rows.
// `tree_out` holds (2 * output_height - 1) consecutive 32-byte digests,
// ordered from the leaf layer through the root layer.
void p3_bb_coset_lde_bitrev_sha256_u32(
    const uint32_t *in, uint32_t *out, uint8_t *tree_out, size_t height,
    size_t width, size_t added_bits, uint32_t shift_monty);

// Device-resident variant. The returned opaque handle owns the bit-reversed
// output until p3_gpu_lde_free is called. `tree_out` has the same layout as
// above. Returns null on failure.
void *p3_bb_coset_lde_bitrev_device_sha256_u32(
    const uint32_t *in, uint8_t *tree_out, size_t height, size_t width,
    size_t added_bits, uint32_t shift_monty);
void *p3_bb_keccak_trace_lde_device_sha256_u64(
    const uint64_t *inputs, size_t num_inputs, size_t trace_height,
    uint8_t *tree_out, size_t added_bits, uint32_t shift_monty);

void p3_gpu_lde_free(void *handle);

// Copy physical bit-reversed rows listed in `indices` into contiguous host
// storage. `out` must hold count * width Montgomery u32 values.
void p3_gpu_lde_copy_rows(const void *handle, const size_t *indices,
                          size_t count, size_t width, uint32_t *out);
void p3_gpu_lde_copy_all(const void *handle, uint32_t *out);
void p3_gpu_lde_copy_logical_range(void *handle, size_t begin, size_t count,
                                   size_t extra, uint32_t *out);
void p3_gpu_lde_copy_logical_range_async(void *handle, size_t begin,
                                         size_t count, size_t extra,
                                         uint32_t *out);
void p3_gpu_lde_wait_logical_copy(void *handle);
void p3_gpu_lde_interpolate_ext4(const void *handle, const uint32_t *weights,
                                 size_t rows, uint32_t *out);
void p3_gpu_lde_compress_ext4(const void *handle,
                              const uint32_t *alpha_powers,
                              uint32_t *out);
void p3_gpu_lde_keccak_quotient_ext4(
    const void *handle, size_t next_step, const uint32_t *alpha_weights,
    const uint32_t *is_first, const uint32_t *is_transition,
    const uint32_t *inverse_vanishing, uint32_t *out);
void *p3_gpu_host_alloc(size_t bytes);
void p3_gpu_host_free(void *pointer);

// Optional sync for timing harnesses.
void p3_bb_gpu_sync(void);

#ifdef __cplusplus
}
#endif
