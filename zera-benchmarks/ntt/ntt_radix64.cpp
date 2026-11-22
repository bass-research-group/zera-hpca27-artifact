// Ablation point #3: radix-64 shared-memory super-stages.
//
// The transform is split into strict 6-bit chunks: each kernel launch loads a
// 64-point sub-problem into block-shared memory, runs 6 radix-2 stages entirely
// in shared memory, then writes the 64 points back to global. This replaces the
// naive radix-2 variant's per-stage global round-trips (log_n launches, global
// traffic O(log_n*n)) with ceil(log_n/6) launches and global traffic O(n) per
// six stages -- the first big memory-traffic win.
//
// This is structurally the champion's superstage_shared_b kernel, but fixed at
// radix-64 (B=6) with strict chunking and PLAIN scalar copies (no 128-bit
// vector copy, no cuda_math): the "shared-memory, one radix per kernel" step in
// the ablation. Field arithmetic is the shared zptx multiply (field_mul.h).

#include "field_mul.h"
#include <bit>
#include <kitsune.h>

extern "C" void *__kitcuda_block_shared(unsigned long nbytes);
template <class T>
static inline __attribute__((always_inline)) T *block_shared(unsigned long n) {
    return (T *)__kitcuda_block_shared(n * sizeof(T));
}

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }

template <int B>
__attribute__((noinline))
static void superstage_b(scalar_t *x, const scalar_t *omega_br,
                         size_t n, int log_n, int s0, int batch) {
    constexpr size_t R = (size_t)1 << B;
    const size_t B0      = n >> s0;
    const size_t step    = B0 >> B;
    const size_t inner   = step;
    const size_t ngroups = n >> B;
    const size_t half    = R >> 1;

    forall (size_t bg = 0; bg < (size_t)batch * ngroups; bg++) {
        const size_t b = bg / ngroups;
        const size_t g = bg - b * ngroups;
        scalar_t *xb = x + b * n;
        const size_t i0   = g / inner;
        const size_t l    = g - i0 * inner;
        const size_t base = i0 * B0 + l;
        scalar_t *sh = block_shared<scalar_t>(R);
        forall (size_t h = 0; h < R; h++) sh[h] = xb[base + h * step];
        for (int p = 0; p < B; p++) {
            const size_t shift = (size_t)(log_n - (s0 + p));
            const size_t dh    = R >> (p + 1);
            forall (size_t k = 0; k < half; k++) {
                const size_t grp = k / dh;
                const size_t off = k - grp * dh;
                const size_t hl  = grp * (dh << 1) + off;
                const size_t hh  = hl + dh;
                const size_t i   = (base + hl * step) >> shift;
                const scalar_t tmp = BFLY_TWMUL(sh[hh], i, omega_br);
                sh[hh] = sh[hl] - tmp;
                sh[hl] = sh[hl] + tmp;
            }
        }
        forall (size_t h = 0; h < R; h++) xb[base + h * step] = sh[h];
    }
}

static void superstage(scalar_t *x, const scalar_t *omega_br,
                       size_t n, int log_n, int s0, int b, int batch) {
    if      (b == 1) superstage_b<1>(x, omega_br, n, log_n, s0, batch);
    else if (b == 2) superstage_b<2>(x, omega_br, n, log_n, s0, batch);
    else if (b == 3) superstage_b<3>(x, omega_br, n, log_n, s0, batch);
    else if (b == 4) superstage_b<4>(x, omega_br, n, log_n, s0, batch);
    else if (b == 5) superstage_b<5>(x, omega_br, n, log_n, s0, batch);
    else             superstage_b<6>(x, omega_br, n, log_n, s0, batch);
}

void run_ntt_device(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
    for (int s0 = 0; s0 < log_n; ) {
        const int b = (log_n - s0 >= 6) ? 6 : (log_n - s0);
        superstage(x, omega_br, n, log_n, s0, b, batch);
        s0 += b;
    }
}
