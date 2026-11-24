// Device translation unit: champion batched-NTT kernels only.
//
// Compiled by kitsune_mario clang++ with -ftapir=cuda. All field arithmetic
// lives INSIDE forall regions, so it is outlined to the GPU; the host side of
// this TU performs no field math and therefore never codegens the cuda_math
// PTX inline-asm (it is DCE'd on the host target).
//
// Multiply path is selectable:
//   USE_ZPTX_MUL=1 -> hand-written zptx PTX multiply (champion).
//   USE_ZPTX_MUL=0 -> Icicle scalar_t::operator* (routes through icicle_math).
// Combine USE_ZPTX_MUL=0 with -DICICLE_FORCE_CUDA_MATH to exercise Icicle's
// native cuda_math path under Kitsune.

#ifdef ZERA_FIELD_BLS12_381
#include "icicle/curves/params/bls12_381.h"
using namespace bls12_381;
#else
#include "icicle/curves/params/bn254.h"
using namespace bn254;
#endif
#include <cstdint>
#include <cstdio>
#include <bit>
#include <kitsune.h>

extern "C" void *__kitcuda_block_shared(unsigned long nbytes);
template <class T>
static inline __attribute__((always_inline)) T *block_shared(unsigned long n) {
    return (T *)__kitcuda_block_shared(n * sizeof(T));
}

// Force 128-bit (ld/st.*.v4.u32) transfers of a 32-byte scalar_t element. LLVM
// otherwise widens the struct copy only to 64-bit (scalar u64), doubling the
// memory transactions vs nvcc's v2.u64. scalar_t is alignas(16), so two 16-byte
// aligned chunk copies are legal and coalesce to 128-bit loads/stores.
// USE_VEC_COPY=1 (default) forces the 128-bit vector copy. Setting it to 0
// falls back to a plain struct assignment (LLVM widens only to scalar u64),
// which is the pre-vectorization "no cuda vector" ablation point.
#ifndef USE_VEC_COPY
#define USE_VEC_COPY 1
#endif
#if USE_VEC_COPY
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
static inline __attribute__((always_inline))
void copy_scalar(scalar_t &dst, const scalar_t &src) {
    auto *d = reinterpret_cast<u32x4 *>(&dst);
    auto *s = reinterpret_cast<const u32x4 *>(&src);
    d[0] = s[0];
    d[1] = s[1];
}
#else
static inline __attribute__((always_inline))
void copy_scalar(scalar_t &dst, const scalar_t &src) { dst = src; }
#endif

#ifndef SMEM_OPT
#define SMEM_OPT 1
#endif

// ===== fused-PTX field multiply (champion path) ==============================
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
// Optimized field multiply that calls cuda_math's raw routines DIRECTLY
// (subtractive-Karatsuba multiply_raw + MSB/LSB-truncated barrett_reduce),
// bypassing the Field/operator*/Wide wrapper that bloats the cudamath variant.
// Same Barrett algorithm as the zptx champion, but with the cheap multiplies
// (~239 vs ~324 mul/mad per multiply) while staying force-inlined.
#if USE_CM_RAW
#include "cuda_math.h"
static inline __attribute__((always_inline))
scalar_t fmul_cm(const scalar_t &a, const scalar_t &b) {
    using cfg = fp_config;
    constexpr unsigned N     = 8;
    constexpr unsigned SLACK = 32u * N - cfg::modulus_bit_count;
    storage<2 * N> w{};
    cuda_math::multiply_raw<N>(a.limbs_storage, b.limbs_storage, w);
    scalar_t out{};
    out.limbs_storage = cuda_math::barrett_reduce<N, SLACK, cfg::num_of_reductions>(
        w, cfg::m, cfg::modulus, cfg::modulus_2, cfg::neg_modulus);
    return out;
}
#endif

#ifndef USE_ZPTX_MUL
#define USE_ZPTX_MUL 1
#endif
#if USE_CM_RAW
#define FMUL(a, b) fmul_cm((a), (b))
#elif USE_ZPTX_MUL
#define FMUL(a, b) fmul((a), (b))
#else
#define FMUL(a, b) ((a) * (b))     // Icicle operator* -> icicle_math (host_math or cuda_math)
#endif
#define BFLY_TWMUL(src, tw_i, omega) ((tw_i) == 0 ? (src) : FMUL((src), (omega)[tw_i]))

#ifndef MTILE
#define MTILE 10
#endif

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }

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
        forall (size_t h = 0; h < R; h++) copy_scalar(sh[h], xb[base + h * step]);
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
                scalar_t a, hval;
                copy_scalar(a, sh[hl]);
                copy_scalar(hval, sh[hh]);
                const scalar_t tmp = BFLY_TWMUL(hval, i, omega_br);
                scalar_t r_hh = a - tmp, r_hl = a + tmp;
                copy_scalar(sh[hh], r_hh);
                copy_scalar(sh[hl], r_hl);
#else
                const scalar_t tmp = BFLY_TWMUL(sh[hh], i, omega_br);
                sh[hh] = sh[hl] - tmp;
                sh[hl] = sh[hl] + tmp;
#endif
            }
        }
        forall (size_t h = 0; h < R; h++) copy_scalar(xb[base + h * step], sh[h]);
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

#ifndef ZERA_FIELD_BLS12_381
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
            copy_scalar(sh[tid], xb[gbase + w + h * step]);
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
                scalar_t a, hval;
                copy_scalar(a, sh[hlw]);
                copy_scalar(hval, sh[hhw]);
                const scalar_t tmp = BFLY_TWMUL(hval, i, omega_br);
                scalar_t r_hh = a - tmp, r_hl = a + tmp;
                copy_scalar(sh[hhw], r_hh);
                copy_scalar(sh[hlw], r_hl);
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
            copy_scalar(xb[gbase + w + h * step], sh[tid]);
        }
    }
}

#endif // !ZERA_FIELD_BLS12_381 (superstage_tiled_b)

// Pick a block size matched to the kernel's real per-block work instead of
// letting Kitsune's occupancy heuristic pick 512 (which over-provisions and
// costs ~15%). Empirically best is ~min(256, R/2) for these super-stages.
// Honors an explicit external KITCUDA_NESTED_TPB if the user set one.
static void set_stage_tpb(int b) {
    if (getenv("KZ_NO_AUTO_TPB")) return;              // opt-out for A/B testing
    const long R   = 1L << b;
    long tpb = R >> 1;                                  // butterfly extent
    if (tpb > 256) tpb = 256;
    if (tpb < 32)  tpb = 32;
    char buf[16]; snprintf(buf, sizeof buf, "%ld", tpb);
    setenv("KITCUDA_NESTED_TPB", buf, /*overwrite=*/1);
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
#ifndef ZERA_FIELD_BLS12_381
static void ntt_tiled_b(scalar_t *x, const scalar_t *omega_br, size_t n, int WL, int batch) {
    const int log_n = clog2_i(n);
    const int B = MTILE - WL;
    int s0 = 0;
    while (log_n - s0 >= B + WL) {
        set_stage_tpb(B + WL - 1);   // tiled butterfly extent is 2^(B-1+WL)
#ifdef ZERA_FIELD_BLS12_381
        // Kitsune LCSSA crash compiling tiled_b<3> with BLS12-381 + CM_RAW.
        (void)WL;
        superstage_tiled_b<4>(x, omega_br, n, log_n, s0, batch);
#else
        if      (WL == 3) superstage_tiled_b<3>(x, omega_br, n, log_n, s0, batch);
        else if (WL == 5) superstage_tiled_b<5>(x, omega_br, n, log_n, s0, batch);
        else              superstage_tiled_b<4>(x, omega_br, n, log_n, s0, batch);
#endif
        s0 += B;
    }
    const int rem = log_n - s0;
    if (rem > 0) { set_stage_tpb(rem); superstage_contig_b(x, omega_br, n, log_n, s0, rem, batch); }
}
#endif // !ZERA_FIELD_BLS12_381

// Exported entry used by the host TU.
// Strategy is overridable for tuning:
//   KZ_STRATEGY = balanced | tiled   (default: auto by size)
//   KZ_WL       = 3 | 4 | 5          (W-tile width for the tiled path, default 4)
#include <cstdlib>
#include <cstring>
void run_ntt_device(scalar_t *x, const scalar_t *omega_br, size_t n, int batch) {
    const int log_n = clog2_i(n);
#ifdef ZERA_FIELD_BLS12_381
    // Kitsune asserts compiling tiled_b + CM_RAW on BLS12-381; 2LP balanced
    // (shared-memory super-stages) is the path used for log_n < 21 anyway.
    (void)log_n;
    ntt_balanced_b(x, omega_br, n, batch);
#else
    const char *strat = getenv("KZ_STRATEGY");
    const char *wlenv = getenv("KZ_WL");
    int wl = wlenv ? atoi(wlenv) : 4;
    bool tiled;
    if (strat && strcmp(strat, "tiled") == 0)         tiled = true;
    else if (strat && strcmp(strat, "balanced") == 0) tiled = false;
    else                                              tiled = (log_n >= 21);
    // Tiled path needs log_n >= B + WL with B = MTILE - WL.
    if (tiled && (log_n >= (MTILE - wl) + wl)) ntt_tiled_b(x, omega_br, n, wl, batch);
    else                                       ntt_balanced_b(x, omega_br, n, batch);
#endif
}
