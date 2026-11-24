// BabyBear radix-2 DFT stages for Kitsune.
//
// Same source is compiled with either:
//   -ftapir=opencilk  -> CPU workers (CILK_NWORKERS)
//   -ftapir=cuda      -> GPU kernels (one launch per stage)
//
// Layout matches Plonky3 RowMajorMatrix: values[row * width + col].
// `batch` independent transforms of height `n` and shared `width`.

#include "babybear_field.h"

#include <bit>
#include <kitsune.h>

using bb::fadd;
using bb::fmul;
using bb::fsub;

// One Cooley–Tukey DIT stage = one parallel region / GPU kernel.
// Kept noinline so CudaABI outlines a clean top-level kernel (same pattern as
// zera-icicle-benchmarks/ntt/ntt_radix2.cpp).
__attribute__((noinline)) static void
stage(uint32_t *x, const uint32_t *omega_br, size_t n, size_t width, int log_t,
      int batch) {
  const size_t half = n >> 1;
  const size_t t = size_t{1} << log_t;
  const size_t tmask = t - 1;
  const size_t transform_stride = n * width;
  const size_t work = size_t(batch) * half * width;

  forall(size_t idx = 0; idx < work; idx++) {
    const size_t col = idx % width;
    const size_t tmp = idx / width;
    const size_t b = tmp / half;
    const size_t ij = tmp - b * half;
    uint32_t *xb = x + b * transform_stride;
    const size_t i = ij >> log_t;
    const size_t j = (i << (log_t + 1)) + (ij & tmask);
    const size_t lo = j * width + col;
    const size_t hi = (j + t) * width + col;
    const uint32_t twiddled =
        (i == 0) ? xb[hi] : fmul(xb[hi], omega_br[i]);
    xb[hi] = fsub(xb[lo], twiddled);
    xb[lo] = fadd(xb[lo], twiddled);
  }
}

void run_dft_device(uint32_t *x, const uint32_t *omega_br, size_t n,
                    size_t width, int batch) {
  const int log_n = n <= 1 ? 0 : int(std::bit_width(n - 1));
  for (int log_m = 0, log_t = log_n - 1; log_m < log_n; ++log_m, --log_t)
    stage(x, omega_br, n, width, log_t, batch);
}
