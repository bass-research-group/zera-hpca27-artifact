// CPU-only comparison: parallel radix-2 vs nested two-level NTT.
// Both use OpenCilk cilk_for (no GPU). Two-level mirrors the GPU schedule:
//   outer cilk_for over groups, local tile buffer, fused stages with
//   inner cilk_for over butterflies (nested CPU parallelism).
//
// Usage: ./ntt_cpu_parallel_compare [log_lo] [log_hi] [batch] [trials]
// Default: 12 19 1 10

#include "icicle/curves/params/bn254.h"
#include <cilk/cilk.h>
#include <ctimer.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace bn254;

#ifndef MTILE
#define MTILE 10
#endif

#define BFLY_TWMUL(src, tw_i, omega) ((tw_i) == 0 ? (src) : ((src) * (omega)[tw_i]))

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }

static size_t bit_reverse(size_t x, int log_n) {
    size_t r = 0;
    for (int i = 0; i < log_n; i++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

static void fill_twiddles(scalar_t *omega_br, size_t n) {
    const int log_n = clog2_i(n);
    const scalar_t omega = scalar_t::omega(log_n);
    for (size_t i = 0; i < n / 2; i++)
        omega_br[i] = scalar_t::pow(omega, (int)bit_reverse(i, log_n - 1));
}

// ----- Parallel radix-2: one cilk_for of butterflies per stage -----
static void ntt_radix2_cpu(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
    for (int b = 0; b < batch; b++) {
        scalar_t *xb = x + (size_t)b * n;
        for (int log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
            const size_t t = (size_t)1 << log_t;
            const size_t half = n / 2;
            cilk_for (size_t ij = 0; ij < half; ij++) {
                const size_t i = ij >> log_t;
                const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
                const scalar_t tmp = BFLY_TWMUL(xb[j + t], i, omega_br);
                xb[j + t] = xb[j] - tmp;
                xb[j]     = xb[j] + tmp;
            }
        }
    }
}

// ----- Two-level CPU: nested cilk_for, fused super-stages (MTILE bits) -----
static void superstage_cpu(scalar_t *x, const scalar_t *omega_br,
                           size_t n, int log_n, int s0, int bbits, int batch) {
    const size_t R = (size_t)1 << bbits;
    const size_t B0 = n >> s0;
    const size_t step = B0 >> bbits;
    const size_t inner = step;
    const size_t ngroups = n >> bbits;
    const size_t half = R >> 1;

    cilk_for (size_t bg = 0; bg < (size_t)batch * ngroups; bg++) {
        const size_t bb = bg / ngroups;
        const size_t g = bg - bb * ngroups;
        scalar_t *xb = x + bb * n;
        const size_t i0 = g / inner;
        const size_t l = g - i0 * inner;
        const size_t base = i0 * B0 + l;

        // Per-group local tile (CPU stand-in for block shared memory).
        // Cap MTILE<=10 ⇒ R<=1024; stack avoids per-group heap traffic.
        scalar_t sh[1024];
        for (size_t h = 0; h < R; h++) sh[h] = xb[base + h * step];

        for (int p = 0; p < bbits; p++) {
            const size_t shift = (size_t)(log_n - (s0 + p));
            const size_t dh = R >> (p + 1);
            // Nested CPU parallelism over butterflies in this fused stage.
            cilk_for (size_t k = 0; k < half; k++) {
                const size_t grp = k / dh;
                const size_t off = k - grp * dh;
                const size_t hl = grp * (dh << 1) + off;
                const size_t hh = hl + dh;
                const size_t i = (base + hl * step) >> shift;
                const scalar_t tmp = BFLY_TWMUL(sh[hh], i, omega_br);
                sh[hh] = sh[hl] - tmp;
                sh[hl] = sh[hl] + tmp;
            }
        }

        for (size_t h = 0; h < R; h++) xb[base + h * step] = sh[h];
    }
}

static void ntt_twolevel_cpu(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
    const int nlaunch = (log_n + MTILE - 1) / MTILE;
    const int base_b = log_n / nlaunch;
    const int extra = log_n % nlaunch;
    int s0 = 0;
    for (int c = 0; c < nlaunch; c++) {
        const int b = base_b + (c < extra ? 1 : 0);
        superstage_cpu(x, omega_br, n, log_n, s0, b, batch);
        s0 += b;
    }
}

template <class F>
static double timed_ms(F &&f, int warmup, int trials) {
    for (int i = 0; i < warmup; i++) f();
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) f();
    ctimer_stop(&t);
    ctimer_measure(&t);
    return (timespec_nsec(t.elapsed) / 1e6) / trials;
}

static bool same_buf(const scalar_t *a, const scalar_t *b, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (a[i] != b[i]) return false;
    return true;
}

int main(int argc, char **argv) {
    int log_lo = 12, log_hi = 19, batch = 1, trials = 10;
    if (argc >= 2) log_lo = std::atoi(argv[1]);
    if (argc >= 3) log_hi = std::atoi(argv[2]);
    if (argc >= 4) batch = std::atoi(argv[3]);
    if (argc >= 5) trials = std::atoi(argv[4]);

    std::fprintf(stderr,
                 "CPU parallel NTT: radix-2 vs two-level (nested cilk_for), "
                 "batch=%d trials=%d MTILE=%d\n",
                 batch, trials, MTILE);

    std::printf("log_n,N,radix2_ms,twolevel_ms,speedup_r2_over_2lvl\n");

    for (int lg = log_lo; lg <= log_hi; lg++) {
        const size_t n = (size_t)1 << lg;
        const size_t elems = n * (size_t)batch;

        auto input = std::make_unique<scalar_t[]>(elems);
        auto x_r2 = std::make_unique<scalar_t[]>(elems);
        auto x_2l = std::make_unique<scalar_t[]>(elems);
        auto omega_br = std::make_unique<scalar_t[]>(n / 2 + 1);

        scalar_t::rand_host_many(input.get(), elems);
        fill_twiddles(omega_br.get(), n);

        if (lg <= 16) {
            std::memcpy(x_r2.get(), input.get(), elems * sizeof(scalar_t));
            std::memcpy(x_2l.get(), input.get(), elems * sizeof(scalar_t));
            ntt_radix2_cpu(x_r2.get(), omega_br.get(), n, batch);
            ntt_twolevel_cpu(x_2l.get(), omega_br.get(), n, batch);
            if (!same_buf(x_r2.get(), x_2l.get(), elems)) {
                std::fprintf(stderr, "MISMATCH at log_n=%d\n", lg);
                return 1;
            }
            std::fprintf(stderr, "  log_n=%d OK\n", lg);
        }

        auto run_r2 = [&] {
            std::memcpy(x_r2.get(), input.get(), elems * sizeof(scalar_t));
            ntt_radix2_cpu(x_r2.get(), omega_br.get(), n, batch);
        };
        auto run_2l = [&] {
            std::memcpy(x_2l.get(), input.get(), elems * sizeof(scalar_t));
            ntt_twolevel_cpu(x_2l.get(), omega_br.get(), n, batch);
        };

        const int warm = (lg <= 14) ? 3 : 2;
        const double r2 = timed_ms(run_r2, warm, trials);
        const double tl = timed_ms(run_2l, warm, trials);
        const double sp = tl > 0 ? r2 / tl : 0.0;

        std::printf("%d,%zu,%.6f,%.6f,%.3f\n", lg, n, r2, tl, sp);
        std::fflush(stdout);
        std::fprintf(stderr, "  log_n=%d  radix2=%.3f ms  twolevel=%.3f ms  (r2/2lvl=%.2fx)\n",
                     lg, r2, tl, sp);
    }
    return 0;
}
