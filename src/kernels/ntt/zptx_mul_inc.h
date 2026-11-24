using scalar_t = bn254::scalar_t;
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
__device__ static inline __attribute__((always_inline)) uint32_t mul_lo(uint32_t a, uint32_t b)                { ZP_ASM2("mul.lo.u32") }
__device__ static inline __attribute__((always_inline)) uint32_t addc(uint32_t a, uint32_t b)                  { ZP_ASM2("addc.u32") }
__device__ static inline __attribute__((always_inline)) uint32_t mad_lo_cc(uint32_t a, uint32_t b, uint32_t c) { ZP_ASM3("mad.lo.cc.u32") }
__device__ static inline __attribute__((always_inline)) uint32_t madc_lo_cc(uint32_t a, uint32_t b, uint32_t c){ ZP_ASM3("madc.lo.cc.u32") }
__device__ static inline __attribute__((always_inline)) uint32_t mad_hi_cc(uint32_t a, uint32_t b, uint32_t c) { ZP_ASM3("mad.hi.cc.u32") }
__device__ static inline __attribute__((always_inline)) uint32_t madc_hi_cc(uint32_t a, uint32_t b, uint32_t c){ ZP_ASM3("madc.hi.cc.u32") }
#undef ZP_ASM2
#undef ZP_ASM3

__device__ static inline __attribute__((always_inline))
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
__device__ static inline __attribute__((always_inline))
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

__device__ static inline __attribute__((always_inline))
scalar_t freduce(const typename scalar_t::Wide &xs) {
    using cfg = bn254::fp_config;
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
__device__ static inline __attribute__((always_inline))
scalar_t fmul(const scalar_t &a, const scalar_t &b) {
    typename scalar_t::Wide w{};
    zptx::mul_wide_8(a.limbs_storage.limbs, b.limbs_storage.limbs, w.limbs_storage.limbs);
    return freduce(w);
}
