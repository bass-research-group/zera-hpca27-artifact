// Ablation: radix-2, one GPU kernel per NTT stage, SINGLE-STREAM batching.
//
// Same butterflies / field math as ntt_radix2.cpp. The batch dimension is a
// plain host for-loop *inside each stage*, so we still run stage-major order
// (stage 0 for every transform, then stage 1, ...) but each kernel covers only
// one transform (forall trip count = n/2).
//
// Contrast with ntt_radix2.cpp, which folds batch into one flat forall
// (trip count = batch*(n/2)) per stage — same stage-major order, fewer launches.

#include "field_mul.h"
#include <bit>
#include <kitsune.h>

#define ntt_gpu_for [[zera::target("gpu")]] forall

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }

__attribute__((noinline))
static void stage(scalar_t *x, const scalar_t *omega_br,
                  size_t n, int log_n, int log_t) {
    const size_t half  = n >> 1;
    const size_t t     = (size_t)1 << log_t;
    const size_t tmask = t - 1;
    ntt_gpu_for (size_t ij = 0; ij < half; ij++) {
        const size_t i = ij >> log_t;
        const size_t j = (i << (log_t + 1)) + (ij & tmask);
        const scalar_t tmp = BFLY_TWMUL(x[j + t], i, omega_br);
        x[j + t] = x[j] - tmp;
        x[j]     = x[j] + tmp;
    }
}

void run_ntt_device(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
    for (int log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
        // Serial over batch: one kernel launch per (stage, transform).
        for (int b = 0; b < batch; b++)
            stage(x + (size_t)b * n, omega_br, n, log_n, log_t);
    }
}
