// Batched NTT in Zera -- champion kernels (shared-memory super-stages + W-tiled
// coalescing + fused-PTX fmul + twiddle-1 skip) with the BATCH dimension folded
// into the block grid. One launch processes all `batch` transforms.
//
// SMEM_OPT: user-side shared-memory-traffic fix. When 1 (default) the butterfly
// loads each shared operand exactly once into a register (a = sh[hl]) instead of
// re-reading sh[hl] for both the subtract and the add. This removes the
// redundant ld.shared that Kitsune's forall lowering does not CSE away.
//
// Build/run: run_zera_batched.sh   (kitsune_mario clang++, -ftapir=cuda, sm_80).

#ifdef ZERA_FIELD_MOMA252
#include "moma252_field.h"
using namespace moma252;
#elif defined(ZERA_FIELD_GOLDILOCKS)
#include "goldilocks_field.h"
using namespace goldilocks;
#elif defined(ZERA_FIELD_BN254)
#include "icicle/curves/params/bn254.h"
using namespace bn254;
#else
#include "icicle/curves/params/bls12_381.h"
using namespace bls12_381;
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>
#include <vector>
#include <ctimer.h>
#include <kitsune.h>

extern "C" void __kitcuda_sync_current_stream();
extern "C" void *__kitcuda_block_shared(unsigned long nbytes);
template <class T>
static inline __attribute__((always_inline)) T *block_shared(unsigned long n) {
    return (T *)__kitcuda_block_shared(n * sizeof(T));
}

#ifndef SMEM_OPT
#define SMEM_OPT 1
#endif

// ===== fused-PTX field multiply (256-bit SNARK fields only) ==================
#if !defined(ZERA_FIELD_GOLDILOCKS)
namespace zptx {
#define ZP_ASM2(op)                                                            \
    uint32_t r;                                                                \
    asm volatile(op " %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));                \
    return r;
#define ZP_ASM3(op)                                                            \
    uint32_t r;                                                                \
    asm volatile(op " %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));    \
    return r;
static inline __attribute__((always_inline)) uint32_t mul_lo(uint32_t a, uint32_t b)                { ZP_ASM2("mul.lo.u32") }
static inline __attribute__((always_inline)) uint32_t addc(uint32_t a, uint32_t b)                  { ZP_ASM2("addc.u32") }
static inline __attribute__((always_inline)) uint32_t mad_lo_cc(uint32_t a, uint32_t b, uint32_t c) { ZP_ASM3("mad.lo.cc.u32") }
static inline __attribute__((always_inline)) uint32_t madc_lo_cc(uint32_t a, uint32_t b, uint32_t c){ ZP_ASM3("madc.lo.cc.u32") }
static inline __attribute__((always_inline)) uint32_t mad_hi_cc(uint32_t a, uint32_t b, uint32_t c) { ZP_ASM3("mad.hi.cc.u32") }
static inline __attribute__((always_inline)) uint32_t madc_hi_cc(uint32_t a, uint32_t b, uint32_t c){ ZP_ASM3("madc.hi.cc.u32") }
#undef ZP_ASM2
#undef ZP_ASM3

static inline __attribute__((always_inline))
void mul_wide_8(const uint32_t *a, const uint32_t *b, uint32_t *r) {
#pragma unroll
    for (int k = 0; k < 16; k++) r[k] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        r[i + 0] = mad_lo_cc(a[0], b[i], r[i + 0]);
#pragma unroll
        for (int j = 1; j < 8; j++) r[i + j] = madc_lo_cc(a[j], b[i], r[i + j]);
        r[i + 8] = addc(r[i + 8], 0);
        r[i + 1] = mad_hi_cc(a[0], b[i], r[i + 1]);
#pragma unroll
        for (int j = 1; j < 8; j++) r[i + 1 + j] = madc_hi_cc(a[j], b[i], r[i + 1 + j]);
        if (i < 7) r[i + 9] = addc(r[i + 9], 0);
    }
}
static inline __attribute__((always_inline))
void mul_lo_8(const uint32_t *a, const uint32_t *b, uint32_t *r) {
#pragma unroll
    for (int k = 0; k < 8; k++) r[k] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        r[i + 0] = mad_lo_cc(a[0], b[i], r[i + 0]);
#pragma unroll
        for (int j = 1; j < 8 - i; j++) r[i + j] = madc_lo_cc(a[j], b[i], r[i + j]);
        if (i < 7) {
            r[i + 1] = mad_hi_cc(a[0], b[i], r[i + 1]);
#pragma unroll
            for (int j = 1; j < 7 - i; j++) r[i + 1 + j] = madc_hi_cc(a[j], b[i], r[i + 1 + j]);
        }
    }
}
} // namespace zptx

static inline __attribute__((always_inline))
scalar_t freduce(const typename scalar_t::Wide &xs) {
    using cfg = fp_config;
    constexpr unsigned N     = 8;
    constexpr unsigned SLACK = 32u * N - cfg::modulus_bit_count;
    const storage<N> ms   = cfg::m;
    const storage<N> mod1 = cfg::modulus;
    const storage<N> mod2 = cfg::modulus_2;
    const storage<N> neg  = cfg::neg_modulus;

    storage<N> xs_hi{};
    host_math::template get_higher_with_slack<N, SLACK>(xs.limbs_storage, xs_hi);
    storage<2 * N> l{};
    zptx::mul_wide_8(xs_hi.limbs, ms.limbs, l.limbs);
    const storage<N> &l_hi  = host_math::template get_higher_view<N>(l);
    const storage<N> &xs_lo = host_math::template get_lower_view<N>(xs.limbs_storage);

    storage<N> prod_lo{};
    zptx::mul_lo_8(l_hi.limbs, neg.limbs, prod_lo.limbs);
    storage<N> r{};
    host_math::template add_sub_limbs<N, false, false>(xs_lo, prod_lo, r);

    scalar_t out{};
    if (cfg::num_of_reductions == 2) {
        storage<N> rr{};
        uint32_t borrow = host_math::template add_sub_limbs<N, true, true>(r, mod2, rr);
        if (!borrow) { out.limbs_storage = rr; return out; }
    }
    storage<N> rr{};
    uint32_t borrow = host_math::template add_sub_limbs<N, true, true>(r, mod1, rr);
    out.limbs_storage = borrow ? r : rr;
    return out;
}
static inline __attribute__((always_inline))
scalar_t fmul(const scalar_t &a, const scalar_t &b) {
    typename scalar_t::Wide w{};
    zptx::mul_wide_8(a.limbs_storage.limbs, b.limbs_storage.limbs, w.limbs_storage.limbs);
    return freduce(w);
}
#ifndef USE_ZPTX_MUL
#define USE_ZPTX_MUL 1
#endif
#if USE_ZPTX_MUL
#define FMUL(a, b) fmul((a), (b))
#else
#define FMUL(a, b) ((a) * (b))     // portable icicle-snark operator*
#endif
#else
#define USE_ZPTX_MUL 0
#define FMUL(a, b) ((a) * (b))
#endif
#define BFLY_TWMUL(src, tw_i, omega) ((tw_i) == 0 ? (src) : FMUL((src), (omega)[tw_i]))

#ifndef MTILE
#define MTILE 10
#endif

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }
static size_t bit_reverse(size_t x, int log_n) {
    size_t r = 0;
    for (int i = 0; i < log_n; i++) { r = (r << 1) | (x & 1); x >>= 1; }
    return r;
}
static void fill_twiddles(scalar_t *omega_br, size_t n) {
#ifdef ZERA_FIELD_MOMA252
    // MoMA's 252-bit prime has 2-adicity 2, so there is no ω_{2^k} for k>2.
    // Use random twiddles so we still time the same field arithmetic.
    scalar_t::rand_host_many(omega_br, n / 2);
    (void)n;
#else
    const int log_n = clog2_i(n);
    const scalar_t omega = scalar_t::omega(log_n);
    for (size_t i = 0; i < n / 2; i++)
        omega_br[i] = omega.pow((int)bit_reverse(i, log_n - 1));
#endif
}
static void ntt_ref_inplace(scalar_t *x, const scalar_t *omega_br, size_t n) {
    const int log_n = clog2_i(n);
    for (int log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
        const size_t t = (size_t)1 << log_t;
        for (size_t ij = 0; ij < n / 2; ij++) {
            const size_t i = ij >> log_t;
            const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
            const scalar_t tmp = x[j + t] * omega_br[i];
            x[j + t] = x[j] - tmp;
            x[j]     = x[j] + tmp;
        }
    }
}

// ===== batched kernels: BATCH folded into the outer forall (the block grid) ===

template <int B>
__attribute__((noinline))
static void superstage_shared_b(scalar_t *x, const scalar_t *omega_br,
                                size_t n, int log_n, int s0, int batch) {
    constexpr size_t R = (size_t)1 << B;
    const size_t B0     = n >> s0;
    const size_t step   = B0 >> B;
    const size_t inner  = step;
    const size_t ngroups = n >> B;
    const size_t half   = R >> 1;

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
#if SMEM_OPT
                const scalar_t a   = sh[hl];                       // single load of low
                const scalar_t tmp = BFLY_TWMUL(sh[hh], i, omega_br);
                sh[hh] = a - tmp;
                sh[hl] = a + tmp;
#else
                const scalar_t tmp = BFLY_TWMUL(sh[hh], i, omega_br);
                sh[hh] = sh[hl] - tmp;                             // sh[hl] read twice
                sh[hl] = sh[hl] + tmp;
#endif
            }
        }
        forall (size_t h = 0; h < R; h++) xb[base + h * step] = sh[h];
    }
}
static void superstage_contig_b(scalar_t *x, const scalar_t *omega_br,
                                size_t n, int log_n, int s0, int b, int batch) {
    if      (b == 1) superstage_shared_b<1>(x, omega_br, n, log_n, s0, batch);
    else if (b == 2) superstage_shared_b<2>(x, omega_br, n, log_n, s0, batch);
    else if (b == 3) superstage_shared_b<3>(x, omega_br, n, log_n, s0, batch);
    else if (b == 4) superstage_shared_b<4>(x, omega_br, n, log_n, s0, batch);
    else if (b == 5) superstage_shared_b<5>(x, omega_br, n, log_n, s0, batch);
    else if (b == 6) superstage_shared_b<6>(x, omega_br, n, log_n, s0, batch);
    else if (b == 7) superstage_shared_b<7>(x, omega_br, n, log_n, s0, batch);
    else if (b == 8) superstage_shared_b<8>(x, omega_br, n, log_n, s0, batch);
    else if (b == 9) superstage_shared_b<9>(x, omega_br, n, log_n, s0, batch);
    else             superstage_shared_b<10>(x, omega_br, n, log_n, s0, batch);
}

template <int WL>
__attribute__((noinline))
static void superstage_tiled_b(scalar_t *x, const scalar_t *omega_br,
                               size_t n, int log_n, int s0, int batch) {
    constexpr int    B  = MTILE - WL;
    constexpr size_t R  = (size_t)1 << B;
    constexpr size_t W  = (size_t)1 << WL;
    constexpr size_t Wm = W - 1;
    constexpr size_t M  = R * W;
    constexpr size_t half = R >> 1;

    const size_t B0    = n >> s0;
    const size_t step  = B0 >> B;
    const size_t inner = step;
    const size_t gps   = inner / W;
    const size_t nblocks = (n >> B) / W;

    forall (size_t bblk = 0; bblk < (size_t)batch * nblocks; bblk++) {
        const size_t b   = bblk / nblocks;
        const size_t blk = bblk - b * nblocks;
        scalar_t *xb = x + b * n;
        const size_t i0    = blk / gps;
        const size_t wblk  = blk - i0 * gps;
        const size_t l0    = wblk * W;
        const size_t gbase = i0 * B0 + l0;

        scalar_t *sh = block_shared<scalar_t>(M);
        forall (size_t tid = 0; tid < M; tid++) {
            const size_t w = tid & Wm;
            const size_t h = tid >> WL;
            sh[tid] = xb[gbase + w + h * step];
        }
        for (int p = 0; p < B; p++) {
            const size_t shift = (size_t)(log_n - (s0 + p));
            const size_t dh    = R >> (p + 1);
            forall (size_t tid = 0; tid < half * W; tid++) {
                const size_t w   = tid & Wm;
                const size_t k   = tid >> WL;
                const size_t grp = k / dh;
                const size_t off = k - grp * dh;
                const size_t hl  = grp * (dh << 1) + off;
                const size_t hh  = hl + dh;
                const size_t i   = (gbase + w + hl * step) >> shift;
                const size_t hlw = hl * W + w;
                const size_t hhw = hh * W + w;
#if SMEM_OPT
                const scalar_t a   = sh[hlw];
                const scalar_t tmp = BFLY_TWMUL(sh[hhw], i, omega_br);
                sh[hhw] = a - tmp;
                sh[hlw] = a + tmp;
#else
                const scalar_t src = sh[hhw];
                const scalar_t tmp = BFLY_TWMUL(src, i, omega_br);
                sh[hhw] = sh[hlw] - tmp;
                sh[hlw] = sh[hlw] + tmp;
#endif
            }
        }
        forall (size_t tid = 0; tid < M; tid++) {
            const size_t w = tid & Wm;
            const size_t h = tid >> WL;
            xb[gbase + w + h * step] = sh[tid];
        }
    }
}

// Match the launch block size to the kernel's real per-block work. Kitsune's
// nested-forall launch otherwise takes the occupancy heuristic's pick (512),
// which over-provisions for these super-stages and costs ~10-18%. The runtime
// honors KITCUDA_NESTED_TPB (kitsune_mario). Best is ~min(256, R/2).
static void set_stage_tpb(int b) {
    if (getenv("KZ_NO_AUTO_TPB")) return;
    long tpb = (1L << b) >> 1;
    if (tpb > 256) tpb = 256;
    if (tpb < 32)  tpb = 32;
    char buf[16]; snprintf(buf, sizeof buf, "%ld", tpb);
    setenv("KITCUDA_NESTED_TPB", buf, 1);
}
static void ntt_balanced_b(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n  = clog2_i(n);
    const int nlaunch = (log_n + MTILE - 1) / MTILE;
    const int base_b  = log_n / nlaunch;
    const int extra   = log_n % nlaunch;
    int s0 = 0;
    for (int c = 0; c < nlaunch; c++) {
        const int b = base_b + (c < extra ? 1 : 0);
        set_stage_tpb(b);
        superstage_contig_b(x, omega_br, n, log_n, s0, b, batch);
        s0 += b;
    }
}
static void ntt_tiled_b(scalar_t *x, const scalar_t *omega_br, size_t n, int WL, int batch) {
    const int log_n = clog2_i(n);
    const int B = MTILE - WL;
    int s0 = 0;
    while (log_n - s0 >= B + WL) {
        set_stage_tpb(B + WL - 1);
        if      (WL == 3) superstage_tiled_b<3>(x, omega_br, n, log_n, s0, batch);
        else if (WL == 5) superstage_tiled_b<5>(x, omega_br, n, log_n, s0, batch);
        else              superstage_tiled_b<4>(x, omega_br, n, log_n, s0, batch);
        s0 += B;
    }
    const int rem = log_n - s0;
    if (rem > 0) { set_stage_tpb(rem); superstage_contig_b(x, omega_br, n, log_n, s0, rem, batch); }
}
static void ntt_auto_b(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
    if (log_n >= 21) ntt_tiled_b(x, omega_br, n, /*WL=*/4, batch);
    else             ntt_balanced_b(x, omega_br, n, batch);
}

// ===== harness ===============================================================
static bool verify_batch(const scalar_t *ref, const scalar_t *got,
                         size_t n, int batch, const char *name) {
    for (int b = 0; b < batch; b++)
        for (size_t i = 0; i < n; i++)
            if (ref[b * n + i] != got[b * n + i]) {
                fprintf(stderr, "  [%s] MISMATCH batch %d idx %zu\n", name, b, i);
                return false;
            }
    fprintf(stderr, "  [%s] OK (%d transforms)\n", name, batch);
    return true;
}
template <class F> static double timed(F &&f, int warmup, int trials) {
    for (int i = 0; i < warmup; i++) f();
    __kitcuda_sync_current_stream();
    ctimer_t t; ctimer_start(&t);
    for (int i = 0; i < trials; i++) f();
    __kitcuda_sync_current_stream();
    ctimer_stop(&t); ctimer_measure(&t);
    return (timespec_nsec(t.elapsed) / 1e6) / trials;
}

static void run(int log_n, int batch, int trials, bool check) {
    const size_t n = (size_t)1 << log_n;
    scalar_t *x       = alloc<scalar_t>(n * (size_t)batch);
    scalar_t *omega_br = alloc<scalar_t>(n / 2 + 1);
    scalar_t *input   = (scalar_t *)malloc(n * (size_t)batch * sizeof(scalar_t));
    scalar_t::rand_host_many(input, n * (size_t)batch);
    fill_twiddles(omega_br, n);

    const char *verify_env = std::getenv("ZERA_VERIFY_ONLY");
    const bool verify_only = verify_env && std::strcmp(verify_env, "1") == 0;
    if (check || verify_only) {
        std::vector<scalar_t> ref(n * (size_t)batch);
        std::memcpy(ref.data(), input, n * (size_t)batch * sizeof(scalar_t));
        for (int b = 0; b < batch; b++) ntt_ref_inplace(ref.data() + b * n, omega_br, n);
        std::memcpy(x, input, n * (size_t)batch * sizeof(scalar_t));
        ntt_auto_b(x, omega_br, n, batch);
        __kitcuda_sync_current_stream();
        if (!verify_batch(ref.data(), x, n, batch, "batched"))
            std::exit(1);
    }

    if (verify_only) {
        free(input);
        dealloc(x);
        dealloc(omega_br);
        return;
    }

    std::memcpy(x, input, n * (size_t)batch * sizeof(scalar_t));
    double ms = timed([&]{ ntt_auto_b(x, omega_br, n, batch); }, 5, trials);
    printf("zera,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);
    fflush(stdout);

    free(input); dealloc(x); dealloc(omega_br);
}

int main(int argc, char **argv) {
#if defined(ZERA_FIELD_MOMA252)
    fprintf(stderr, "field=MoMA252 bits=%u mod0=%08x\n",
            fp_config::modulus_bit_count, fp_config::modulus.limbs[0]);
#elif defined(ZERA_FIELD_GOLDILOCKS)
    fprintf(stderr, "field=Goldilocks p=2^64-2^32+1 sizeof=%zu\n", sizeof(scalar_t));
#elif defined(ZERA_FIELD_BN254)
    fprintf(stderr, "field=BN254_Fr bits=%u mod0=%08x (expect f0000001)\n",
            fp_config::modulus_bit_count, fp_config::modulus.limbs[0]);
#else
    fprintf(stderr, "field=BLS12-381_Fr bits=%u mod0=%08x (expect 00000001)\n",
            fp_config::modulus_bit_count, fp_config::modulus.limbs[0]);
#endif
    if (argc >= 3) {                       // single point: log_n batch [trials]
        int lg = atoi(argv[1]), bt = atoi(argv[2]);
        int tr = argc >= 4 ? atoi(argv[3]) : 20;
        printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
        run(lg, bt, tr, /*check=*/(lg <= 16 && bt <= 16));
        return 0;
    }
    printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
    const int logs[]    = {12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    const int batches[] = {1, 16, 64, 256};
    const size_t cap = (size_t)1 << 26;
    for (int lg : logs) {
        const size_t n = (size_t)1 << lg;
        for (int bt : batches) {
            if (n * (size_t)bt > cap) continue;
            run(lg, bt, 20, (lg <= 16 && bt <= 16));
        }
    }
    return 0;
}
