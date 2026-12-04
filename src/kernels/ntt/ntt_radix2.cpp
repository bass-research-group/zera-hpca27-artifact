// Ablation point #2: radix-2, one GPU kernel per NTT stage.
//
// The classic Cooley-Tukey out-of-place-in-shared? No -- this is the most naive
// GPU mapping: every outer stage of the NTT (log_n of them) is a single forall
// kernel over all batch*(n/2) butterflies, reading and writing GLOBAL memory.
// No shared-memory staging, no stage fusion. Each butterfly touches global
// memory 2x read + 2x write, so total global traffic is O(log_n * n) per
// transform -- this is the memory-bound baseline the later variants improve on.
//
// Field arithmetic is the shared zptx Barrett multiply (field_mul.h), identical
// to the radix-64 and 2-level ablation points, so the ONLY variable here is the
// parallelization strategy.

#include "field_mul.h"
#include <bit>
#include <kitsune.h>

#define ntt_gpu_for [[zera::target("gpu")]] forall

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }

// One radix-2 stage = one kernel launch. Kept in its own noinline function so
// the forall region is a clean top-level kernel for the CudaABI outliner (a
// forall placed directly inside a surrounding host loop trips a codegen bug).
__attribute__((noinline))
static void stage(scalar_t *x, const scalar_t *omega_br,
                  size_t n, int log_n, int log_t, int batch) {
    const size_t half  = n >> 1;
    const size_t t     = (size_t)1 << log_t;
    const size_t tmask = t - 1;
    ntt_gpu_for (size_t bij = 0; bij < (size_t)batch * half; bij++) {
        const size_t b  = bij / half;
        const size_t ij = bij - b * half;
        scalar_t *xb = x + b * n;
        const size_t i = ij >> log_t;
        const size_t j = (i << (log_t + 1)) + (ij & tmask);
        const scalar_t tmp = BFLY_TWMUL(xb[j + t], i, omega_br);
        xb[j + t] = xb[j] - tmp;
        xb[j]     = xb[j] + tmp;
    }
}

void run_ntt_device(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
    for (int log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--)
        stage(x, omega_br, n, log_n, log_t, batch);
}
