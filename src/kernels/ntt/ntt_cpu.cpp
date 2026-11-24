// Ablation point #1: CPU baseline.
//
// A straight single-threaded in-place iterative NTT running on the host. Field
// arithmetic is Icicle's portable scalar_t::operator* (host_math, __uint128_t
// limb math) -- the zptx / cuda_math PTX paths only exist on the GPU. This is
// the reference "no GPU" datapoint the GPU variants are measured against.
//
// Compiled WITHOUT -ftapir (no forall); exposes the same run_ntt_device entry
// so it links against the shared ntt_host.cpp timing harness. The input buffer
// is Kitsune managed memory, directly addressable from the host.

#include "icicle/curves/params/bn254.h"
#include <bit>
#include <cstddef>

using namespace bn254;

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }

void run_ntt_device(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
    for (int b = 0; b < batch; b++) {
        scalar_t *xb = x + (size_t)b * n;
        for (int log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
            const size_t t = (size_t)1 << log_t;
            for (size_t ij = 0; ij < n / 2; ij++) {
                const size_t i = ij >> log_t;
                const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
                const scalar_t tmp = xb[j + t] * omega_br[i];
                xb[j + t] = xb[j] - tmp;
                xb[j]     = xb[j] + tmp;
            }
        }
    }
}
