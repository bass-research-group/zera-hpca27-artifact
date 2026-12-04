// Kitsune GPU BabyBear coset LDE matching Radix2Bowers::coset_lde_batch_bit_reversed.
//
// Optimizations:
//   1. Fuse first-half / second-half DIT (CPU-style cache-local chunks).
//   2. Batch FRI cosets into the same fused kernels.
//   3. Persistent managed workspace + GPU/host prefetch.
//   4. 4-wide column vectorization for ILP on wide matrices (e.g. width=2633).

#include "babybear_device.h"
#include "keccak_air_device.h"
#include "keccak_trace_device.h"
#include "lde_abi.h"
#include "sha256_device.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <mutex>
#include <zera.h>

#define cilk_gpu_for [[zera::target("gpu"), zera::grain_size(1)]] parallel_for

using bb::exp_power_of_2;
using bb::fadd;
using bb::finv;
using bb::fmul;
using bb::fpow;
using bb::fsub;
using bb::reverse_bits_len;
using bb::reverse_slice_index_bits;
using bb::to_monty;
using bb::TWO_ADIC_GEN;

extern "C" void __kitcuda_sync_current_stream();
extern "C" void *__kitcuda_mem_gpu_prefetch(void *ptr, void *opaque_stream);
extern "C" void *__kitcuda_mem_host_prefetch(void *ptr, void *opaque_stream);

static inline int clog2(size_t n) {
  return n <= 1 ? 0 : int(std::bit_width(n - 1));
}

static inline uint32_t one_m() { return to_monty(1); }
static constexpr size_t COLS_PER_THREAD = 4;

// ---- workspace --------------------------------------------------------------

struct Workspace {
  uint32_t *buf = nullptr;
  size_t buf_cap = 0;
  uint32_t *tw = nullptr;
  size_t tw_cap = 0;
  size_t *offs = nullptr;
  size_t offs_cap = 0;
  uint32_t *host_tw = nullptr;
  size_t host_tw_cap = 0;
  size_t *host_offs = nullptr;
  size_t host_offs_cap = 0;
  uint8_t *hashes = nullptr;
  size_t hashes_cap = 0;
};
static Workspace g_ws;
static std::mutex g_gpu_mutex;

static void cuda_check(cudaError_t error, const char *operation) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s failed: %s\n", operation,
                 cudaGetErrorString(error));
    std::abort();
  }
}

template <class T>
static T *ws_grow_host(T *&ptr, size_t &cap, size_t n) {
  if (n > cap) {
    void *grown = std::realloc(ptr, n * sizeof(T));
    if (!grown) {
      std::fprintf(stderr, "host workspace allocation failed for %zu bytes\n",
                   n * sizeof(T));
      std::abort();
    }
    ptr = static_cast<T *>(grown);
    cap = n;
  }
  return ptr;
}
template <class T>
static T *ws_grow_device(T *&ptr, size_t &cap, size_t n) {
  if (n > cap) {
    if (ptr)
      cudaFree(ptr);
    T *p = nullptr;
    const cudaError_t err =
        cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T));
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaMalloc failed for %zu bytes: %s\n",
                   n * sizeof(T),
                   cudaGetErrorString(err));
      std::abort();
    }
    ptr = p;
    cap = n;
  }
  return ptr;
}
static uint32_t *ws_buf(size_t n) {
  // The host never dereferences the LDE workspace. Device-only allocation
  // prevents Kitsune's GPU-loop prefetch policy from bouncing ownership
  // between CPU and GPU while host code prepares scalar launch parameters.
  return ws_grow_device(g_ws.buf, g_ws.buf_cap, n);
}
static uint32_t *ws_tw(size_t n) {
  return ws_grow_device(g_ws.tw, g_ws.tw_cap, n);
}
static size_t *ws_offs(size_t n) {
  return ws_grow_device(g_ws.offs, g_ws.offs_cap, n);
}
static uint32_t *ws_host_tw(size_t n) {
  return ws_grow_host(g_ws.host_tw, g_ws.host_tw_cap, n);
}
static size_t *ws_host_offs(size_t n) {
  return ws_grow_host(g_ws.host_offs, g_ws.host_offs_cap, n);
}
static uint8_t *ws_hashes(size_t n) {
  return ws_grow_device(g_ws.hashes, g_ws.hashes_cap, n);
}

static bool lde_profile() { return std::getenv("P3_LDE_PROFILE") != nullptr; }

static double now_s() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// ---- bit-reversal -----------------------------------------------------------

__attribute__((noinline)) static void reverse_rows_batched(uint32_t *values,
                                                           size_t height,
                                                           size_t width,
                                                           int log_height,
                                                           int batch) {
  const size_t stride = height * width;
  const size_t work = size_t(batch) * height * width;
  cilk_gpu_for (size_t idx = 0; idx < work; ++idx) {
    const size_t col = idx % width;
    size_t rest = idx / width;
    const size_t i = rest % height;
    const size_t b = rest / height;
    const size_t j = reverse_bits_len(i, size_t(log_height));
    if (i < j) {
      uint32_t *base = values + b * stride;
      const size_t a = i * width + col;
      const size_t c = j * width + col;
      const uint32_t tmp = base[a];
      base[a] = base[c];
      base[c] = tmp;
    }
  }
}

// ---- dit butterfly helper on up to 4 columns --------------------------------

static inline __attribute__((always_inline)) void
bfly4(uint32_t *base, size_t lo_row, size_t hi_row, size_t width, size_t col,
      size_t ncol, uint32_t tw) {
  for (size_t k = 0; k < ncol; ++k) {
    const size_t lo = lo_row * width + (col + k);
    const size_t hi = hi_row * width + (col + k);
    const uint32_t scaled = fmul(base[hi], tw);
    const uint32_t lv = base[lo];
    base[lo] = fadd(lv, scaled);
    base[hi] = fsub(lv, scaled);
  }
}

static inline __attribute__((always_inline)) void
bfly4_scaled(uint32_t *low, uint32_t *high, size_t width, size_t col,
             size_t ncol, size_t half, uint32_t tw, uint32_t scale,
             int apply_scale) {
  if (apply_scale) {
    const uint32_t scaled_tw = fmul(tw, scale);
    for (size_t r = 0; r < half; ++r) {
      for (size_t k = 0; k < ncol; ++k) {
        const size_t e = r * width + (col + k);
        const uint32_t scaled_low = fmul(low[e], scale);
        const uint32_t scaled_high = fmul(high[e], scaled_tw);
        low[e] = fadd(scaled_low, scaled_high);
        high[e] = fsub(scaled_low, scaled_high);
      }
    }
  } else {
    for (size_t r = 0; r < half; ++r) {
      for (size_t k = 0; k < ncol; ++k) {
        const size_t e = r * width + (col + k);
        const uint32_t scaled = fmul(high[e], tw);
        const uint32_t lv = low[e];
        low[e] = fadd(lv, scaled);
        high[e] = fsub(lv, scaled);
      }
    }
  }
}

// ---- fused IDFT halves ------------------------------------------------------

__attribute__((noinline)) static void
idft_first_half_fused(uint32_t *values, const uint32_t *twiddles, size_t height,
                      size_t width, int mid, int log_height) {
  const size_t first_chunk_rows = size_t{1} << mid;
  const size_t chunks = height / first_chunk_rows;
  const size_t col_groups =
      (width + COLS_PER_THREAD - 1) / COLS_PER_THREAD;
  const size_t work = chunks * col_groups;

  cilk_gpu_for (size_t idx = 0; idx < work; ++idx) {
    const size_t cg = idx % col_groups;
    const size_t chunk = idx / col_groups;
    const size_t col = cg * COLS_PER_THREAD;
    const size_t ncol = (col + COLS_PER_THREAD <= width)
                            ? COLS_PER_THREAD
                            : (width - col);
    const size_t chunk_start = chunk * first_chunk_rows;

    for (int layer = 0; layer < mid; ++layer) {
      const size_t half = size_t{1} << layer;
      const size_t block_size = half * 2;
      const size_t blocks = first_chunk_rows / block_size;
      const size_t step = size_t{1} << (log_height - 1 - layer);
      for (size_t block = 0; block < blocks; ++block) {
        const size_t start = chunk_start + block * block_size;
        for (size_t offset = 0; offset < half; ++offset) {
          const uint32_t tw =
              (offset == 0) ? one_m() : twiddles[offset * step];
          bfly4(values, start + offset, start + half + offset, width, col, ncol,
                tw);
        }
      }
    }
  }
}

__attribute__((noinline)) static void
idft_second_half_fused(uint32_t *values, const uint32_t *twiddles_br,
                       size_t height, size_t width, int mid, int log_height,
                       uint32_t scale) {
  const size_t second_chunk_rows = size_t{1} << (log_height - mid);
  const size_t chunks = height / second_chunk_rows;
  const size_t col_groups =
      (width + COLS_PER_THREAD - 1) / COLS_PER_THREAD;
  const size_t work = chunks * col_groups;

  cilk_gpu_for (size_t idx = 0; idx < work; ++idx) {
    const size_t cg = idx % col_groups;
    const size_t chunk = idx / col_groups;
    const size_t col = cg * COLS_PER_THREAD;
    const size_t ncol = (col + COLS_PER_THREAD <= width)
                            ? COLS_PER_THREAD
                            : (width - col);
    const size_t chunk_start = chunk * second_chunk_rows;

    for (int layer = mid; layer < log_height; ++layer) {
      const int layer_rev = log_height - 1 - layer;
      const size_t half = size_t{1} << layer_rev;
      const size_t block_size = half * 2;
      const size_t blocks = second_chunk_rows / block_size;
      const size_t first_twiddle = chunk << (layer - mid);
      const int scale_here = (layer == mid) ? 1 : 0;
      for (size_t block = 0; block < blocks; ++block) {
        const size_t start = chunk_start + block * block_size;
        const uint32_t tw = twiddles_br[first_twiddle + block];
        bfly4_scaled(values + start * width, values + (start + half) * width,
                     width, col, ncol, half, tw, scale, scale_here);
      }
    }
  }
}

// ---- fused coset DIT (batched) ----------------------------------------------

__attribute__((noinline)) static void
coset_first_half_fused(uint32_t *values, const uint32_t *packed_tw,
                       size_t packed_per, const size_t *layer_offs,
                       size_t height, size_t width, int mid, int log_height,
                       int first_layer, int batch) {
  const size_t first_chunk_rows = size_t{1} << mid;
  const size_t chunks = height / first_chunk_rows;
  const size_t col_groups =
      (width + COLS_PER_THREAD - 1) / COLS_PER_THREAD;
  const size_t stride = height * width;
  const size_t work = size_t(batch) * chunks * col_groups;

  cilk_gpu_for (size_t idx = 0; idx < work; ++idx) {
    const size_t cg = idx % col_groups;
    size_t rest = idx / col_groups;
    const size_t chunk = rest % chunks;
    const size_t b = rest / chunks;
    const size_t col = cg * COLS_PER_THREAD;
    const size_t ncol = (col + COLS_PER_THREAD <= width)
                            ? COLS_PER_THREAD
                            : (width - col);
    uint32_t *base = values + b * stride;
    const uint32_t *packed = packed_tw + b * packed_per;
    const size_t chunk_start = chunk * first_chunk_rows;
    const int start_layer =
        first_layer < 0 ? (b == 0 ? 0 : 1) : first_layer;

    for (int layer = start_layer; layer < mid; ++layer) {
      const size_t half = size_t{1} << layer;
      const size_t block_size = half * 2;
      const size_t blocks = first_chunk_rows / block_size;
      const uint32_t *layer_tw = packed + layer_offs[log_height - 1 - layer];
      for (size_t block = 0; block < blocks; ++block) {
        const size_t start = chunk_start + block * block_size;
        for (size_t offset = 0; offset < half; ++offset)
          bfly4(base, start + offset, start + half + offset, width, col, ncol,
                layer_tw[offset]);
      }
    }
  }
}

__attribute__((noinline)) static void
coset_second_half_fused(uint32_t *values, const uint32_t *packed_tw,
                        size_t packed_per, const size_t *layer_offs,
                        size_t height, size_t width, int mid, int log_height,
                        int batch) {
  const size_t second_chunk_rows = size_t{1} << (log_height - mid);
  const size_t chunks = height / second_chunk_rows;
  const size_t col_groups =
      (width + COLS_PER_THREAD - 1) / COLS_PER_THREAD;
  const size_t stride = height * width;
  const size_t work = size_t(batch) * chunks * col_groups;

  cilk_gpu_for (size_t idx = 0; idx < work; ++idx) {
    const size_t cg = idx % col_groups;
    size_t rest = idx / col_groups;
    const size_t chunk = rest % chunks;
    const size_t b = rest / chunks;
    const size_t col = cg * COLS_PER_THREAD;
    const size_t ncol = (col + COLS_PER_THREAD <= width)
                            ? COLS_PER_THREAD
                            : (width - col);
    uint32_t *base = values + b * stride;
    const uint32_t *packed = packed_tw + b * packed_per;
    const size_t chunk_start = chunk * second_chunk_rows;

    for (int layer = mid; layer < log_height; ++layer) {
      const int layer_rev = log_height - 1 - layer;
      const size_t half = size_t{1} << layer_rev;
      const size_t block_size = half * 2;
      const size_t blocks = second_chunk_rows / block_size;
      const size_t first_twiddle = chunk << (layer - mid);
      const uint32_t *layer_tw = packed + layer_offs[layer_rev];
      for (size_t block = 0; block < blocks; ++block) {
        const size_t start = chunk_start + block * block_size;
        bfly4_scaled(base + start * width, base + (start + half) * width, width,
                     col, ncol, half, layer_tw[first_twiddle + block], one_m(),
                     /*apply_scale=*/0);
      }
    }
  }
}

// ---- distribute -------------------------------------------------------------

__attribute__((noinline)) static void
coset_distribute(const uint32_t *src, uint32_t *all, size_t height,
                 size_t width, size_t cosets, const uint32_t *pair_twiddles) {
  const size_t pairs = height / 2;
  const size_t block = height * width;
  const size_t col_groups =
      (width + COLS_PER_THREAD - 1) / COLS_PER_THREAD;
  const size_t work = (cosets - 1) * pairs * col_groups;
  cilk_gpu_for (size_t idx = 0; idx < work; ++idx) {
    const size_t cg = idx % col_groups;
    size_t rest = idx / col_groups;
    const size_t pair = rest % pairs;
    const size_t pc = rest / pairs + 1;
    const size_t col = cg * COLS_PER_THREAD;
    const size_t ncol = (col + COLS_PER_THREAD <= width)
                            ? COLS_PER_THREAD
                            : (width - col);
    const uint32_t tw = pair_twiddles[pc];
    uint32_t *out = all + pc * block;
    for (size_t k = 0; k < ncol; ++k) {
      const size_t lo = (2 * pair) * width + (col + k);
      const size_t hi = lo + width;
      const uint32_t scaled = fmul(src[hi], tw);
      const uint32_t lv = src[lo];
      out[lo] = fadd(lv, scaled);
      out[hi] = fsub(lv, scaled);
    }
  }
}

__attribute__((noinline)) static void copy_n(const uint32_t *in, uint32_t *out,
                                             size_t n) {
  cilk_gpu_for (size_t i = 0; i < n; ++i) out[i] = in[i];
}

__attribute__((noinline)) static void
gather_rows(const uint32_t *in, const size_t *indices, uint32_t *out,
            size_t count, size_t width) {
  const size_t elements = count * width;
  cilk_gpu_for (size_t i = 0; i < elements; ++i) {
    const size_t row = i / width;
    const size_t column = i - row * width;
    out[i] = in[indices[row] * width + column];
  }
}

__attribute__((noinline)) static void
materialize_natural_rows(const uint32_t *bit_reversed, uint32_t *natural,
                         size_t height, size_t width, int log_height) {
  const size_t elements = height * width;
  cilk_gpu_for (size_t i = 0; i < elements; ++i) {
    const size_t row = i / width;
    const size_t column = i - row * width;
    const size_t physical = reverse_bits_len(row, log_height);
    natural[i] = bit_reversed[physical * width + column];
  }
}

__attribute__((noinline)) static void
interpolate_ext4(const uint32_t *values, const uint32_t *weights,
                 uint32_t *out, size_t rows, size_t width) {
  const size_t outputs = width * 4;
  cilk_gpu_for (size_t i = 0; i < outputs; ++i) {
    const size_t column = i / 4;
    const size_t basis = i & 3;
    uint32_t sum = 0;
    for (size_t row = 0; row < rows; ++row)
      sum = fadd(sum, fmul(values[row * width + column],
                           weights[row * 4 + basis]));
    out[i] = sum;
  }
}

__attribute__((noinline)) static void
compress_rows_ext4(const uint32_t *values, const uint32_t *powers,
                   uint32_t *out, size_t height, size_t width) {
  const size_t outputs = height * 4;
  cilk_gpu_for (size_t i = 0; i < outputs; ++i) {
    const size_t row = i / 4;
    const size_t basis = i & 3;
    uint32_t sum = 0;
    for (size_t column = 0; column < width; ++column)
      sum = fadd(sum, fmul(values[row * width + column],
                           powers[column * 4 + basis]));
    out[i] = sum;
  }
}

__attribute__((noinline)) static void
keccak_quotient_ext4(const uint32_t *values, const uint32_t *weights,
                     const uint32_t *is_first,
                     const uint32_t *is_transition,
                     const uint32_t *inverse_vanishing, uint32_t *out,
                     size_t height, size_t width, size_t next_step,
                     int log_height) {
  cilk_gpu_for (size_t row = 0; row < height; ++row) {
    const size_t next_row = (row + next_step) & (height - 1);
    const size_t physical = reverse_bits_len(row, size_t(log_height));
    const size_t next_physical =
        reverse_bits_len(next_row, size_t(log_height));
    uint32_t folded[4];
    gpu_keccak_air::evaluate(values + physical * width,
                             values + next_physical * width,
                             is_first[row], is_transition[row], weights,
                             folded);
    for (size_t basis = 0; basis < 4; ++basis)
      out[row * 4 + basis] =
          fmul(folded[basis], inverse_vanishing[row]);
  }
}

__attribute__((noinline)) static void
generate_keccak_trace(const uint64_t *inputs, size_t num_inputs,
                      const uint32_t *u16_monty, uint32_t *trace,
                      size_t height) {
  const size_t blocks =
      (height + gpu_keccak_trace::NUM_ROUNDS - 1) /
      gpu_keccak_trace::NUM_ROUNDS;
  cilk_gpu_for (size_t block = 0; block < blocks; ++block) {
    const size_t first_row = block * gpu_keccak_trace::NUM_ROUNDS;
    const size_t row_count =
        (height - first_row < gpu_keccak_trace::NUM_ROUNDS)
            ? height - first_row
            : gpu_keccak_trace::NUM_ROUNDS;
    const uint64_t *input =
        block < num_inputs ? inputs + block * 25 : nullptr;
    gpu_keccak_trace::generate_block(
        input, u16_monty,
        trace + first_row * gpu_keccak_trace::WIDTH, row_count);
  }
}

// ---- twiddles ---------------------------------------------------------------

static size_t coset_packed_len(size_t height, int log_height) {
  size_t total = 0;
  for (int t = 0; t < log_height; ++t)
    total += height >> (t + 1);
  return total;
}

static void pack_coset_twiddles(uint32_t *packed, size_t *layer_offs,
                                size_t height, int log_height, uint32_t shift) {
  const int mid = log_height / 2;
  const uint32_t root = to_monty(TWO_ADIC_GEN[log_height]);
  size_t cursor = 0;
  for (int twiddle_layer = 0; twiddle_layer < log_height; ++twiddle_layer) {
    const int layer_rev = log_height - 1 - twiddle_layer;
    const size_t count = height >> (twiddle_layer + 1);
    layer_offs[twiddle_layer] = cursor;
    const uint32_t base = exp_power_of_2(root, size_t(twiddle_layer));
    uint32_t current = exp_power_of_2(shift, size_t(twiddle_layer));
    for (size_t i = 0; i < count; ++i) {
      packed[cursor + i] = current;
      current = fmul(current, base);
    }
    if (layer_rev >= mid)
      reverse_slice_index_bits(packed + cursor, count);
    cursor += count;
  }
}

static void fill_idft_twiddles(uint32_t *twiddles, uint32_t *twiddles_br,
                               size_t height, int log_height) {
  const uint32_t root_inv = finv(to_monty(TWO_ADIC_GEN[log_height]));
  uint32_t current = one_m();
  for (size_t i = 0; i < height / 2; ++i) {
    twiddles[i] = current;
    current = fmul(current, root_inv);
  }
  std::memcpy(twiddles_br, twiddles, (height / 2) * sizeof(uint32_t));
  reverse_slice_index_bits(twiddles_br, height / 2);
}

static void idft_dit_bitrev(uint32_t *values, size_t height, size_t width) {
  const int log_height = clog2(height);
  if (log_height == 0)
    return;
  const int mid = log_height / 2;
  uint32_t *tw_mem = ws_tw(height);
  uint32_t *host_tw = ws_host_tw(height);
  fill_idft_twiddles(host_tw, host_tw + height / 2, height, log_height);
  cuda_check(cudaMemcpy(tw_mem, host_tw,
                        height * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "IDFT twiddle upload");
  uint32_t height_value = one_m();
  for (int i = 0; i < log_height; ++i)
    height_value = fadd(height_value, height_value);
  const uint32_t scale = finv(height_value);

  reverse_rows_batched(values, height, width, log_height, 1);
  idft_first_half_fused(values, tw_mem, height, width, mid, log_height);
  reverse_rows_batched(values, height, width, log_height, 1);
  idft_second_half_fused(values, tw_mem + height / 2, height, width, mid,
                         log_height, scale);
}

static void coset_dit_batched(uint32_t *values, size_t height, size_t width,
                              int batch, const uint32_t *shifts,
                              int first_layer) {
  const int log_height = clog2(height);
  if (log_height == 0)
    return;
  const int mid = log_height / 2;
  const size_t packed_per = coset_packed_len(height, log_height);
  uint32_t *host_tw = ws_host_tw(packed_per * size_t(batch));
  size_t *host_offs = ws_host_offs(32);
  for (int b = 0; b < batch; ++b)
    pack_coset_twiddles(host_tw + size_t(b) * packed_per, host_offs, height,
                        log_height, shifts[b]);
  // Device workspaces may still be read by the prior GPU phase.
  __kitcuda_sync_current_stream();
  uint32_t *tw_mem = ws_tw(packed_per * size_t(batch));
  size_t *layer_offs = ws_offs(32);
  cuda_check(cudaMemcpy(
                 tw_mem, host_tw,
                 packed_per * size_t(batch) * sizeof(uint32_t),
                 cudaMemcpyHostToDevice),
             "coset twiddle upload");
  cuda_check(cudaMemcpy(layer_offs, host_offs,
                        32 * sizeof(size_t),
                        cudaMemcpyHostToDevice),
             "coset layer-offset upload");

  coset_first_half_fused(values, tw_mem, packed_per, layer_offs, height, width,
                         mid, log_height, first_layer, batch);
  reverse_rows_batched(values, height, width, log_height, batch);
  coset_second_half_fused(values, tw_mem, packed_per, layer_offs, height, width,
                          mid, log_height, batch);
}

// ---- SHA-256 Merkle tree ----------------------------------------------------

__attribute__((noinline)) static void
sha256_rows(const uint32_t *values, uint8_t *digests, size_t height,
            size_t width) {
  cilk_gpu_for (size_t row = 0; row < height; ++row) {
    gpu_sha256::hash_babybear_row(values + row * width, width,
                                  digests + row * 32);
  }
}

__attribute__((noinline)) static void
sha256_parent_layer(const uint8_t *children, uint8_t *parents,
                    size_t parent_count) {
  cilk_gpu_for (size_t parent = 0; parent < parent_count; ++parent) {
    gpu_sha256::hash_bytes(children + parent * 64, 64,
                          parents + parent * 32);
  }
}

static uint8_t *launch_sha256_merkle_tree(const uint32_t *values,
                                          size_t height, size_t width) {
  const size_t digest_count = 2 * height - 1;
  uint8_t *tree = ws_hashes(digest_count * 32);
  sha256_rows(values, tree, height, width);
  size_t current_count = height;
  size_t current_offset = 0;
  size_t next_offset = height;
  while (current_count > 1) {
    const size_t parent_count = current_count / 2;
    sha256_parent_layer(tree + current_offset * 32, tree + next_offset * 32,
                        parent_count);
    current_offset = next_offset;
    next_offset += parent_count;
    current_count = parent_count;
  }
  return tree;
}

static void copy_sha256_merkle_tree(uint8_t *host_tree,
                                    const uint8_t *device_tree,
                                    size_t height) {
  const size_t digest_count = 2 * height - 1;
  const cudaError_t err =
      cudaMemcpy(host_tree, device_tree, digest_count * 32,
                 cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "Merkle D2H cudaMemcpy failed: %s\n",
                 cudaGetErrorString(err));
    std::abort();
  }
}

static void sha256_merkle_tree(const uint32_t *values, size_t height,
                               size_t width, uint8_t *host_tree) {
  uint8_t *device_tree =
      launch_sha256_merkle_tree(values, height, width);
  __kitcuda_sync_current_stream();
  copy_sha256_merkle_tree(host_tree, device_tree, height);
}

// ---- ABI --------------------------------------------------------------------

extern "C" void p3_bb_gpu_sync(void) {
  std::lock_guard lock(g_gpu_mutex);
  __kitcuda_sync_current_stream();
}

static void dma_h2d(void *dst_managed, const void *src_host, size_t n_u32) {
  const size_t bytes = n_u32 * sizeof(uint32_t);
  // Registering and unregistering these 300+ MiB vectors costs more than the
  // transfer. Let CUDA stage the pageable host allocation instead.
  const cudaError_t err =
      cudaMemcpy(dst_managed, src_host, bytes, cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "lde H2D cudaMemcpy failed: %s\n",
                 cudaGetErrorString(err));
    std::abort();
  }
}

static void dma_d2h(void *dst_host, void *src_device, size_t n_u32) {
  const size_t bytes = n_u32 * sizeof(uint32_t);
  const bool profile = lde_profile();
  const double start = profile ? now_s() : 0;
  const bool registered =
      cudaHostRegister(dst_host, bytes, cudaHostRegisterDefault) ==
          cudaSuccess;
  const double registered_at = profile ? now_s() : 0;
  __kitcuda_sync_current_stream();
  const double synced_at = profile ? now_s() : 0;
  const cudaError_t err =
      cudaMemcpy(dst_host, src_device, bytes, cudaMemcpyDeviceToHost);
  const double copied_at = profile ? now_s() : 0;
  if (err != cudaSuccess) {
    std::fprintf(stderr, "lde D2H cudaMemcpy failed: %s\n",
                 cudaGetErrorString(err));
    std::abort();
  }
  if (registered)
    cudaHostUnregister(dst_host);
  if (profile) {
    const double done = now_s();
    std::fprintf(stderr,
                 "lde_d2h register=%.4f sync=%.4f copy=%.4f unregister=%.4f "
                 "registered=%d bytes=%zu\n",
                 registered_at - start, synced_at - registered_at,
                 copied_at - synced_at, done - copied_at, int(registered),
                 bytes);
  }
}

static uint32_t *coset_lde_impl(const uint32_t *in, uint32_t *out,
                                uint8_t *tree_out, size_t height, size_t width,
                                size_t added_bits, uint32_t shift_monty,
                                bool retain_device = false,
                                bool input_preloaded = false) {
  if (shift_monty == 0) {
    std::fprintf(stderr, "p3_bb_coset_lde_bitrev_u32: zero shift\n");
    std::abort();
  }
  const bool profile = lde_profile();
  double t0 = 0, t_copy_in = 0, t_idft = 0, t_dist = 0, t_fwd = 0;
  double t_hash = 0, t_copy_out = 0;
  if (profile)
    t0 = now_s();

  const size_t block = height * width;
  const size_t cosets = size_t{1} << added_bits;
  const int log_height = clog2(height);
  uint32_t *buf = ws_buf(block * cosets);
  if (!input_preloaded)
    dma_h2d(buf, in, block);
  if (profile) {
    __kitcuda_sync_current_stream();
    t_copy_in = now_s() - t0;
    t0 = now_s();
  }

  idft_dit_bitrev(buf, height, width);
  if (profile) {
    __kitcuda_sync_current_stream();
    t_idft = now_s() - t0;
    t0 = now_s();
  }

  if (cosets == 1) {
    uint32_t shifts[1] = {shift_monty};
    coset_dit_batched(buf, height, width, 1, shifts, 0);
    if (profile) {
      __kitcuda_sync_current_stream();
      t_fwd = now_s() - t0;
      t0 = now_s();
    }
  } else {
    const uint32_t enlarged_root =
        to_monty(TWO_ADIC_GEN[log_height + int(added_bits)]);
    uint32_t shifts[64];
    if (cosets > 64) {
      std::fprintf(stderr, "cosets > 64 not supported\n");
      std::abort();
    }
    // Build scalar metadata on the host, then transfer once. Never host-touch
    // a device allocation between forall launches.
    uint32_t *pair_tw = ws_tw(64);
    uint32_t host_pair_tw[64];
    for (size_t pc = 0; pc < cosets; ++pc) {
      const size_t coset = reverse_bits_len(pc, added_bits);
      shifts[pc] = fmul(shift_monty, fpow(enlarged_root, uint64_t(coset)));
      host_pair_tw[pc] =
          (pc == 0 || height == 1)
              ? one_m()
              : exp_power_of_2(shifts[pc], size_t(log_height - 1));
    }
    __kitcuda_sync_current_stream();
    cuda_check(cudaMemcpy(pair_tw, host_pair_tw,
                          cosets * sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
               "coset pair-twiddle upload");
    if (height == 1) {
      for (size_t pc = 1; pc < cosets; ++pc)
        copy_n(buf, buf + pc * block, block);
    } else {
      coset_distribute(buf, buf, height, width, cosets, pair_tw);
    }
    if (profile) {
      __kitcuda_sync_current_stream();
      t_dist = now_s() - t0;
      t0 = now_s();
    }

    // Keep the entire forward phase on the GPU. A single transfer follows;
    // interleaving pageable D2H with kernels serializes in the CUDA runtime.
    // Process every coset in one batch. Coset 0 includes layer zero; the
    // distributed cosets start at layer one.
    coset_dit_batched(buf, height, width, int(cosets), shifts, -1);
    if (profile) {
      __kitcuda_sync_current_stream();
      t_fwd = now_s() - t0;
      t0 = now_s();
    }
  }
  if (tree_out) {
    sha256_merkle_tree(buf, height * cosets, width, tree_out);
    if (profile) {
      t_hash = now_s() - t0;
      t0 = now_s();
    }
  }
  if (!retain_device)
    dma_d2h(out, buf, block * cosets);
  if (profile) {
    t_copy_out = now_s() - t0;
    std::fprintf(stderr,
                 "lde_profile copy_in=%.4f idft=%.4f dist=%.4f fwd=%.4f "
                 "hash=%.4f copy_out=%.4f (h=%zu w=%zu cosets=%zu)\n",
                 t_copy_in, t_idft, t_dist, t_fwd, t_hash, t_copy_out, height,
                 width, cosets);
  }
  if (retain_device) {
    g_ws.buf = nullptr;
    g_ws.buf_cap = 0;
    return buf;
  }
  return nullptr;
}

extern "C" void p3_bb_coset_lde_bitrev_u32(const uint32_t *in, uint32_t *out,
                                           size_t height, size_t width,
                                           size_t added_bits,
                                           uint32_t shift_monty) {
  std::lock_guard lock(g_gpu_mutex);
  coset_lde_impl(in, out, nullptr, height, width, added_bits, shift_monty);
}

extern "C" void p3_bb_coset_lde_bitrev_sha256_u32(
    const uint32_t *in, uint32_t *out, uint8_t *tree_out, size_t height,
    size_t width, size_t added_bits, uint32_t shift_monty) {
  std::lock_guard lock(g_gpu_mutex);
  coset_lde_impl(in, out, tree_out, height, width, added_bits, shift_monty);
}

struct GpuLdeHandle {
  uint32_t *data;
  uint32_t *natural;
  cudaStream_t copy_stream;
  size_t height;
  size_t width;
};

extern "C" void *p3_bb_coset_lde_bitrev_device_sha256_u32(
    const uint32_t *in, uint8_t *tree_out, size_t height, size_t width,
    size_t added_bits, uint32_t shift_monty) {
  std::lock_guard lock(g_gpu_mutex);
  const size_t output_height = height << added_bits;
  uint32_t *data = coset_lde_impl(in, nullptr, tree_out, height, width,
                                  added_bits, shift_monty, true);
  return new GpuLdeHandle{data, nullptr, nullptr, output_height, width};
}

extern "C" void *p3_bb_keccak_trace_lde_device_sha256_u64(
    const uint64_t *inputs, size_t num_inputs, size_t trace_height,
    uint8_t *tree_out, size_t added_bits, uint32_t shift_monty) {
  std::lock_guard lock(g_gpu_mutex);
  if (!std::has_single_bit(trace_height) ||
      num_inputs > trace_height / gpu_keccak_trace::NUM_ROUNDS) {
    std::fprintf(stderr, "invalid GPU Keccak trace request\n");
    std::abort();
  }
  const bool profile = lde_profile();
  const double started = profile ? now_s() : 0;
  constexpr size_t table_words = size_t{1} << 16;
  const size_t input_words = num_inputs * 25 * 2;
  uint32_t *scratch = ws_tw(table_words + input_words);
  uint32_t *host_table = ws_host_tw(table_words);
  // The shared host twiddle workspace is overwritten by the subsequent LDE,
  // so rebuild this compact conversion table for every trace.
  for (size_t value = 0; value < table_words; ++value)
    host_table[value] = to_monty(uint32_t(value));
  cuda_check(cudaMemcpy(scratch, host_table,
                        table_words * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "GPU Keccak u16 table upload");
  auto *device_inputs =
      reinterpret_cast<uint64_t *>(scratch + table_words);
  if (input_words != 0)
    cuda_check(cudaMemcpy(device_inputs, inputs,
                          input_words * sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
               "GPU Keccak input upload");
  const size_t cosets = size_t{1} << added_bits;
  uint32_t *trace =
      ws_buf(trace_height * gpu_keccak_trace::WIDTH * cosets);
  generate_keccak_trace(device_inputs, num_inputs, scratch, trace,
                        trace_height);
  __kitcuda_sync_current_stream();
  if (profile)
    std::fprintf(stderr, "profile GPU Keccak trace generation: %.6f s\n",
                 now_s() - started);
  uint32_t *data = coset_lde_impl(
      trace, nullptr, tree_out, trace_height, gpu_keccak_trace::WIDTH,
      added_bits, shift_monty, true, true);
  return new GpuLdeHandle{
      data, nullptr, nullptr, trace_height << added_bits,
      gpu_keccak_trace::WIDTH};
}

extern "C" void p3_gpu_lde_free(void *opaque) {
  std::lock_guard lock(g_gpu_mutex);
  if (!opaque)
    return;
  auto *handle = static_cast<GpuLdeHandle *>(opaque);
  if (handle->copy_stream) {
    cudaStreamSynchronize(handle->copy_stream);
    cudaStreamDestroy(handle->copy_stream);
  }
  cudaFree(handle->data);
  if (handle->natural)
    cudaFree(handle->natural);
  delete handle;
}

extern "C" void *p3_gpu_host_alloc(size_t bytes) {
  void *pointer = nullptr;
  const cudaError_t err =
      cudaHostAlloc(&pointer, bytes, cudaHostAllocDefault);
  return err == cudaSuccess ? pointer : nullptr;
}

extern "C" void p3_gpu_host_free(void *pointer) {
  if (pointer)
    cudaFreeHost(pointer);
}

extern "C" void p3_gpu_lde_copy_rows(const void *opaque,
                                      const size_t *indices, size_t count,
                                      size_t width, uint32_t *out) {
  std::lock_guard lock(g_gpu_mutex);
  const auto *handle = static_cast<const GpuLdeHandle *>(opaque);
  if (!handle || width != handle->width) {
    std::fprintf(stderr, "invalid GPU LDE row-copy request\n");
    std::abort();
  }
  size_t *device_indices = ws_offs(count);
  uint32_t *device_rows = ws_tw(count * width);
  __kitcuda_sync_current_stream();
  cuda_check(cudaMemcpy(device_indices, indices, count * sizeof(size_t),
                        cudaMemcpyHostToDevice),
             "GPU LDE index upload");
  gather_rows(handle->data, device_indices, device_rows, count, width);
  __kitcuda_sync_current_stream();
  const cudaError_t err =
      cudaMemcpy(out, device_rows, count * width * sizeof(uint32_t),
                 cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "GPU LDE row copy failed: %s\n",
                 cudaGetErrorString(err));
    std::abort();
  }
}

extern "C" void p3_gpu_lde_copy_all(const void *opaque, uint32_t *out) {
  std::lock_guard lock(g_gpu_mutex);
  const auto *handle = static_cast<const GpuLdeHandle *>(opaque);
  if (!handle) {
    std::fprintf(stderr, "invalid GPU LDE full-copy request\n");
    std::abort();
  }
  constexpr size_t staging_bytes = size_t{64} << 20;
  void *staging = nullptr;
  const cudaError_t alloc =
      cudaHostAlloc(&staging, staging_bytes, cudaHostAllocDefault);
  if (alloc != cudaSuccess) {
    std::fprintf(stderr, "GPU LDE staging allocation failed: %s\n",
                 cudaGetErrorString(alloc));
    std::abort();
  }
  const size_t total_bytes =
      handle->height * handle->width * sizeof(uint32_t);
  const auto *source = reinterpret_cast<const uint8_t *>(handle->data);
  auto *destination = reinterpret_cast<uint8_t *>(out);
  for (size_t offset = 0; offset < total_bytes; offset += staging_bytes) {
    const size_t bytes = std::min(staging_bytes, total_bytes - offset);
    const cudaError_t err =
        cudaMemcpy(staging, source + offset, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
      std::fprintf(stderr, "GPU LDE staged copy failed: %s\n",
                   cudaGetErrorString(err));
      std::abort();
    }
    std::memcpy(destination + offset, staging, bytes);
  }
  cudaFreeHost(staging);
}

extern "C" void p3_gpu_lde_copy_logical_range(
    void *opaque, size_t begin, size_t count, size_t extra,
    uint32_t *out) {
  std::lock_guard lock(g_gpu_mutex);
  auto *handle = static_cast<GpuLdeHandle *>(opaque);
  if (!handle || begin + count > handle->height ||
      extra > handle->height) {
    std::fprintf(stderr, "invalid GPU LDE logical-range request\n");
    std::abort();
  }
  if (!handle->natural) {
    const size_t elements = handle->height * handle->width;
    const cudaError_t alloc = cudaMalloc(
        reinterpret_cast<void **>(&handle->natural),
        elements * sizeof(uint32_t));
    if (alloc != cudaSuccess) {
      std::fprintf(stderr, "GPU LDE natural allocation failed: %s\n",
                   cudaGetErrorString(alloc));
      std::abort();
    }
    materialize_natural_rows(handle->data, handle->natural,
                             handle->height, handle->width,
                             clog2(handle->height));
    __kitcuda_sync_current_stream();
  }
  const size_t width_bytes = handle->width * sizeof(uint32_t);
  const size_t first_rows =
      std::min(count + extra, handle->height - begin);
  cuda_check(cudaMemcpy(out, handle->natural + begin * handle->width,
                        first_rows * width_bytes,
                        cudaMemcpyDeviceToHost),
             "GPU LDE logical-range copy");
  const size_t wrapped = count + extra - first_rows;
  if (wrapped)
    cuda_check(cudaMemcpy(out + first_rows * handle->width,
                          handle->natural, wrapped * width_bytes,
                          cudaMemcpyDeviceToHost),
               "GPU LDE wrapped logical-range copy");
}

extern "C" void p3_gpu_lde_copy_logical_range_async(
    void *opaque, size_t begin, size_t count, size_t extra,
    uint32_t *out) {
  std::lock_guard lock(g_gpu_mutex);
  auto *handle = static_cast<GpuLdeHandle *>(opaque);
  if (!handle || begin + count > handle->height ||
      extra > handle->height) {
    std::fprintf(stderr,
                 "invalid GPU LDE async logical-range request\n");
    std::abort();
  }
  if (!handle->natural) {
    const size_t elements = handle->height * handle->width;
    cuda_check(cudaMalloc(
                   reinterpret_cast<void **>(&handle->natural),
                   elements * sizeof(uint32_t)),
               "GPU LDE natural allocation");
    materialize_natural_rows(handle->data, handle->natural,
                             handle->height, handle->width,
                             clog2(handle->height));
    __kitcuda_sync_current_stream();
  }
  if (!handle->copy_stream)
    cuda_check(cudaStreamCreateWithFlags(
                   &handle->copy_stream, cudaStreamNonBlocking),
               "GPU LDE copy-stream creation");
  const size_t width_bytes = handle->width * sizeof(uint32_t);
  const size_t first_rows =
      std::min(count + extra, handle->height - begin);
  cuda_check(cudaMemcpyAsync(
                 out, handle->natural + begin * handle->width,
                 first_rows * width_bytes, cudaMemcpyDeviceToHost,
                 handle->copy_stream),
             "GPU LDE async logical-range copy");
  const size_t wrapped = count + extra - first_rows;
  if (wrapped)
    cuda_check(cudaMemcpyAsync(
                   out + first_rows * handle->width, handle->natural,
                   wrapped * width_bytes, cudaMemcpyDeviceToHost,
                   handle->copy_stream),
               "GPU LDE async wrapped logical-range copy");
}

extern "C" void p3_gpu_lde_wait_logical_copy(void *opaque) {
  std::lock_guard lock(g_gpu_mutex);
  auto *handle = static_cast<GpuLdeHandle *>(opaque);
  if (!handle || !handle->copy_stream) {
    std::fprintf(stderr, "invalid GPU LDE copy wait\n");
    std::abort();
  }
  cuda_check(cudaStreamSynchronize(handle->copy_stream),
             "GPU LDE async logical-range wait");
}

extern "C" void p3_gpu_lde_interpolate_ext4(
    const void *opaque, const uint32_t *weights, size_t rows,
    uint32_t *out) {
  std::lock_guard lock(g_gpu_mutex);
  const auto *handle = static_cast<const GpuLdeHandle *>(opaque);
  if (!handle || rows > handle->height) {
    std::fprintf(stderr, "invalid GPU LDE interpolation request\n");
    std::abort();
  }
  __kitcuda_sync_current_stream();
  const size_t weight_words = rows * 4;
  const size_t output_words = handle->width * 4;
  uint32_t *scratch = ws_tw(weight_words + output_words);
  uint32_t *device_out = scratch + weight_words;
  cuda_check(cudaMemcpy(scratch, weights,
                        weight_words * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "GPU LDE interpolation weight upload");
  interpolate_ext4(handle->data, scratch, device_out, rows,
                   handle->width);
  __kitcuda_sync_current_stream();
  cuda_check(cudaMemcpy(out, device_out,
                        output_words * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost),
             "GPU LDE interpolation result copy");
}

extern "C" void p3_gpu_lde_compress_ext4(
    const void *opaque, const uint32_t *alpha_powers,
    uint32_t *out) {
  std::lock_guard lock(g_gpu_mutex);
  const auto *handle = static_cast<const GpuLdeHandle *>(opaque);
  if (!handle) {
    std::fprintf(stderr, "invalid GPU LDE compression request\n");
    std::abort();
  }
  __kitcuda_sync_current_stream();
  const size_t power_words = handle->width * 4;
  const size_t output_words = handle->height * 4;
  uint32_t *scratch = ws_tw(power_words + output_words);
  uint32_t *device_out = scratch + power_words;
  cuda_check(cudaMemcpy(scratch, alpha_powers,
                        power_words * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "GPU LDE compression power upload");
  compress_rows_ext4(handle->data, scratch, device_out, handle->height,
                     handle->width);
  __kitcuda_sync_current_stream();
  cuda_check(cudaMemcpy(out, device_out,
                        output_words * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost),
             "GPU LDE compression result copy");
}

extern "C" void p3_gpu_lde_keccak_quotient_ext4(
    const void *opaque, size_t next_step, const uint32_t *alpha_weights,
    const uint32_t *is_first, const uint32_t *is_transition,
    const uint32_t *inverse_vanishing, uint32_t *out) {
  std::lock_guard lock(g_gpu_mutex);
  const auto *handle = static_cast<const GpuLdeHandle *>(opaque);
  if (!handle || handle->width != gpu_keccak_air::WIDTH ||
      !std::has_single_bit(handle->height) || next_step >= handle->height) {
    std::fprintf(stderr, "invalid GPU Keccak quotient request\n");
    std::abort();
  }
  const bool profile = lde_profile();
  const double start = profile ? now_s() : 0;
  __kitcuda_sync_current_stream();
  const size_t weight_words = 4 * gpu_keccak_air::CONSTRAINTS;
  const size_t selector_words = 3 * handle->height;
  const size_t output_words = 4 * handle->height;
  uint32_t *scratch =
      ws_tw(weight_words + selector_words + output_words);
  uint32_t *device_first = scratch + weight_words;
  uint32_t *device_transition = device_first + handle->height;
  uint32_t *device_inverse = device_transition + handle->height;
  uint32_t *device_out = device_inverse + handle->height;
  cuda_check(cudaMemcpy(scratch, alpha_weights,
                        weight_words * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "GPU Keccak quotient alpha upload");
  cuda_check(cudaMemcpy(device_first, is_first,
                        handle->height * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "GPU Keccak quotient first-selector upload");
  cuda_check(cudaMemcpy(device_transition, is_transition,
                        handle->height * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "GPU Keccak quotient transition-selector upload");
  cuda_check(cudaMemcpy(device_inverse, inverse_vanishing,
                        handle->height * sizeof(uint32_t),
                        cudaMemcpyHostToDevice),
             "GPU Keccak quotient inverse-vanishing upload");
  const double uploaded_at = profile ? now_s() : 0;
  keccak_quotient_ext4(
      handle->data, scratch, device_first, device_transition,
      device_inverse, device_out, handle->height, handle->width, next_step,
      clog2(handle->height));
  __kitcuda_sync_current_stream();
  const double kernel_at = profile ? now_s() : 0;
  cuda_check(cudaMemcpy(out, device_out,
                        output_words * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost),
             "GPU Keccak quotient result copy");
  if (profile)
    std::fprintf(stderr,
                 "profile GPU Keccak quotient upload=%.6f kernel=%.6f "
                 "copy_out=%.6f s\n",
                 uploaded_at - start, kernel_at - uploaded_at,
                 now_s() - kernel_at);
}
