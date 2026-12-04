// Zera GPU Orion (GKR + RS + Merkle + VPO + FRI): the version that produced the
// paper's "Zera GPU" Orion line (run 2026-03-31, sizes 2^16..2^21).
// Recovered from Cursor local history (zera_gkr.cpp snapshot 2026-03-31 21:33,
// kept verbatim in zera_gkr_gpu_2026-03-31.orig.cpp); zera_gkr.cpp was rewritten on
// 2026-04-07 to a different Orion variant (expander + code switching).
// The original used ICICLE for device selection. The native Zera runtime
// selects the CUDA device and launches Orion's GPU loops.
#define NDEBUG
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <ctimer.h>
#include <zera.h>

#include "benchmark_options.hpp"

#ifdef DEFERRED_SYNC_ENABLED
extern "C" void __kitcuda_sync_current_stream();   // Kitsune runtime (as include/cilk.h)
#define sync_current_stream() __kitcuda_sync_current_stream()
#define tapir_deferred_sync [[zera::deferred_sync]]
#else
#define sync_current_stream()
#define tapir_deferred_sync
#endif

#define cilk_gpu_for [[zera::target("gpu"), zera::grain_size(1)]] parallel_for

static const uint64_t MOD = (1ULL << 61) - 1;

struct Fp {
    uint64_t v;
    Fp() : v(0) {}
    Fp(uint64_t x) : v(x % MOD) {}
    static Fp from(uint64_t x) { Fp r; r.v = x % MOD; return r; }
    static Fp zero() { return Fp(); }
    static Fp one() { Fp r; r.v = 1; return r; }
    static Fp random() { return from(((uint64_t)rand() << 32) ^ (uint64_t)rand()); }
    static void rand_many(Fp* dst, int n) { for (int i = 0; i < n; i++) dst[i] = random(); }

    Fp operator+(Fp b) const {
        Fp r; r.v = v + b.v;
        if (r.v >= MOD) r.v -= MOD;
        return r;
    }
    Fp operator-(Fp b) const {
        Fp r; r.v = (v >= b.v) ? v - b.v : v + MOD - b.v;
        return r;
    }
    Fp operator*(Fp b) const {
        __uint128_t p = (__uint128_t)v * b.v;
        uint64_t lo = (uint64_t)(p & MOD);
        uint64_t hi = (uint64_t)(p >> 61);
        Fp r; r.v = lo + hi;
        if (r.v >= MOD) r.v -= MOD;
        return r;
    }
};

// CAS-based atomic modular addition for Fp
static inline void atomic_fp_add(uint64_t *addr, uint64_t val) {
    uint64_t old_val = *addr;
    for (;;) {
        uint64_t new_val = old_val + val;
        if (new_val >= MOD) new_val -= MOD;
        uint64_t prev = __sync_val_compare_and_swap(addr, old_val, new_val);
        if (prev == old_val) return;
        old_val = prev;
    }
}

struct LP { Fp a, b; };
struct QP { Fp a, b, c; };

static inline void zero_scalar(void *view) {
    *reinterpret_cast<Fp *>(view) = Fp::zero();
}
static inline void add_scalar(void *left, void *right) {
    auto *lhs = reinterpret_cast<Fp *>(left);
    auto *rhs = reinterpret_cast<Fp *>(right);
    *lhs = *lhs + *rhs;
}
using ScalarAddReducer = Fp par_reducer(zero_scalar, add_scalar);

struct Gate { int ty, u, v; };

void build_beta(Fp* fh, Fp* sh, const Fp* r, const Fp* omr, int len, Fp init) {
    int f = len >> 1, s = len - f;
    fh[0] = init;
    sh[0] = Fp::one();
    for (int i = 0; i < f; i++)
        for (int j = (1 << i) - 1; j >= 0; j--) {
            fh[j | (1 << i)] = fh[j] * r[i];
            fh[j] = fh[j] * omr[i];
        }
    for (int i = 0; i < s; i++)
        for (int j = (1 << i) - 1; j >= 0; j--) {
            sh[j | (1 << i)] = sh[j] * r[i + f];
            sh[j] = sh[j] * omr[i + f];
        }
}

void gpu_zero_init(LP *Vm, LP *Av, LP *Ms, const Fp *prev_vals, int n) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)n; i++) {
        Fp z = Fp::zero();
        Vm[i] = {z, prev_vals[i]};
        Av[i] = {z, z};
        Ms[i] = {z, z};
    }
}

void gpu_p1_compute_scatter(LP *Av, LP *Ms,
                            const Fp *prev_vals, const Gate *gates,
                            const Fp *bgr0f, const Fp *bgr0s,
                            const Fp *bgr1f, const Fp *bgr1s,
                            int fh, int mfh, int ng) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)ng; i++) {
        int ty = gates[i].ty;
        if (ty == 2 || ty == 3 || ty == 5 || ty == 12) {
        } else {
            Fp bg = bgr0f[i & mfh] * bgr0s[i >> fh]
                 + bgr1f[i & mfh] * bgr1s[i >> fh];
            int u_idx = gates[i].u;
            int v_idx = gates[i].v;
            if (ty == 0) {
                Fp val0 = prev_vals[v_idx] * bg;
                atomic_fp_add(&Av[u_idx].b.v, val0.v);
                atomic_fp_add(&Ms[u_idx].b.v, bg.v);
            } else if (ty == 1) {
                Fp val0 = prev_vals[v_idx] * bg;
                atomic_fp_add(&Ms[u_idx].b.v, val0.v);
            } else if (ty == 4 || ty == 10) {
                atomic_fp_add(&Ms[u_idx].b.v, bg.v);
            } else if (ty == 6) {
                Fp neg_bg = Fp::zero() - bg;
                atomic_fp_add(&Ms[u_idx].b.v, neg_bg.v);
                atomic_fp_add(&Av[u_idx].b.v, bg.v);
            } else if (ty == 7) {
                Fp vbg = prev_vals[v_idx] * bg;
                Fp neg_vbg = Fp::zero() - vbg;
                atomic_fp_add(&Av[u_idx].b.v, neg_vbg.v);
                atomic_fp_add(&Ms[u_idx].b.v, bg.v);
            } else if (ty == 8) {
                Fp vbg = prev_vals[v_idx] * bg;
                atomic_fp_add(&Av[u_idx].b.v, vbg.v);
                Fp ms = bg - vbg - vbg;
                atomic_fp_add(&Ms[u_idx].b.v, ms.v);
            } else if (ty == 9) {
                Fp vbg = prev_vals[v_idx] * bg;
                atomic_fp_add(&Av[u_idx].b.v, vbg.v);
                Fp neg_vbg = Fp::zero() - vbg;
                atomic_fp_add(&Ms[u_idx].b.v, neg_vbg.v);
            } else if (ty == 13) {
                Fp vbg = prev_vals[v_idx] * bg;
                Fp contrib = bg - vbg;
                atomic_fp_add(&Ms[u_idx].b.v, contrib.v);
            }
        }
    }
}

void gpu_p2_compute_scatter(LP *Av, LP *Ms,
                            const Gate *gates, const Fp *buf, const Fp *bus,
                            const Fp *bgr0f, const Fp *bgr0s,
                            const Fp *bgr1f, const Fp *bgr1s,
                            const Fp &vu_val,
                            int fhu, int mfhu, int fhg, int mfhg, int ng) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)ng; i++) {
        int ty = gates[i].ty;
        if (ty == 2 || ty == 3 || ty == 4 || ty == 5 || ty == 12) {
        } else {
            int u = gates[i].u;
            int v_idx = gates[i].v;
            Fp tu = buf[u & mfhu] * bus[u >> fhu];
            Fp tg = bgr0f[i & mfhg] * bgr0s[i >> fhg]
                 + bgr1f[i & mfhg] * bgr1s[i >> fhg];
            Fp tgu = tg * tu;
            if (ty == 0) {
                atomic_fp_add(&Ms[v_idx].b.v, tgu.v);
                Fp av = tgu * vu_val;
                atomic_fp_add(&Av[v_idx].b.v, av.v);
            } else if (ty == 1) {
                Fp mv = tgu * vu_val;
                atomic_fp_add(&Ms[v_idx].b.v, mv.v);
            } else if (ty == 6) {
                Fp av = tgu - tgu * vu_val;
                atomic_fp_add(&Av[v_idx].b.v, av.v);
            } else if (ty == 7) {
                Fp neg_tgu = Fp::zero() - tgu;
                atomic_fp_add(&Ms[v_idx].b.v, neg_tgu.v);
                Fp av = tgu * vu_val;
                atomic_fp_add(&Av[v_idx].b.v, av.v);
            } else if (ty == 8) {
                Fp tvu = tgu * vu_val;
                Fp ms = tgu - tvu - tvu;
                atomic_fp_add(&Ms[v_idx].b.v, ms.v);
                atomic_fp_add(&Av[v_idx].b.v, tvu.v);
            } else if (ty == 9) {
                Fp ms = tgu - tgu * vu_val;
                atomic_fp_add(&Ms[v_idx].b.v, ms.v);
            } else if (ty == 10) {
                Fp av = tgu * vu_val;
                atomic_fp_add(&Av[v_idx].b.v, av.v);
            } else if (ty == 13) {
                Fp tvu = tgu * vu_val;
                Fp neg_tvu = Fp::zero() - tvu;
                atomic_fp_add(&Ms[v_idx].b.v, neg_tvu.v);
                atomic_fp_add(&Av[v_idx].b.v, tvu.v);
            }
        }
    }
}

// Fused fold + reduce in a single kernel
void gpu_fold_reduce(LP *Vm2, LP *Av2, LP *Ms2,
                     Fp *out_a, Fp *out_b, Fp *out_c,
                     const LP *Vm, const LP *Av, const LP *Ms,
                     const Fp &prev, int bit, int half) {
    ScalarAddReducer ra{0}, rb{0}, rc{0};
    cilk_gpu_for (size_t i = 0; i < (size_t)half; i++) {
        size_t z = i << 1, o = z | 1;
        Fp lva, lvb, laa, lab, lma, lmb;
        if (bit == 0) {
            lvb = Vm[z].b;   lva = Vm[o].b - lvb;
            lab = Av[z].b;   laa = Av[o].b - lab;
            lmb = Ms[z].b;   lma = Ms[o].b - lmb;
        } else {
            lvb = Vm[z].a * prev + Vm[z].b;
            lva = Vm[o].a * prev + Vm[o].b - lvb;
            lab = Av[z].a * prev + Av[z].b;
            laa = Av[o].a * prev + Av[o].b - lab;
            lmb = Ms[z].a * prev + Ms[z].b;
            lma = Ms[o].a * prev + Ms[o].b - lmb;
        }
        Vm2[i] = {lva, lvb};
        Av2[i] = {laa, lab};
        Ms2[i] = {lma, lmb};
        ra = ra + lma * lva;
        rb = rb + lma * lvb + lmb * lva + laa;
        rc = rc + lmb * lvb + lab;
    }
    *out_a = ra; *out_b = rb; *out_c = rc;
}

struct GKR {
    int depth, *bl;
    Gate **gates;
    Fp **vals;

    LP *Vm, *Av, *Ms, *Vm2, *Av2, *Ms2;
    Fp *bgr0f, *bgr0s, *bgr1f, *bgr1s, *buf, *bus;
    int total_uv, lg, lu, lv, cur_layer;
    Fp alpha, beta, vu, vv;
    Fp *r0, *r1, *omr0, *omr1;

    void alloc(int mbl) {
        int h = (mbl >> 1) + 1, n = 1 << mbl;
        bgr0f = new Fp[1 << h]; bgr0s = new Fp[1 << h];
        bgr1f = new Fp[1 << h]; bgr1s = new Fp[1 << h];
        buf = new Fp[1 << h];   bus = new Fp[1 << h];
        Vm = new LP[n]; Av = new LP[n]; Ms = new LP[n];
        Vm2 = new LP[n]; Av2 = new LP[n]; Ms2 = new LP[n];
    }

    void gen(int d, int logn) {
        depth = d;
        bl = new int[d];
        gates = new Gate*[d];
        vals = new Fp*[d];
        int n = 1 << logn;
        for (int i = 0; i < d; i++) {
            bl[i] = logn;
            gates[i] = new Gate[n];
        }
        for (int i = 0; i < n; i++)
            gates[0][i] = {3, i, 0};
        for (int l = 1; l < d; l++)
            for (int i = 0; i < n; i++)
                gates[l][i] = {i & 1, i, (i + n / 2) % n};
        vals[0] = new Fp[n];
        Fp::rand_many(vals[0], n);
    }

    void eval() {
        for (int l = 1; l < depth; l++) {
            int n = 1 << bl[l];
            vals[l] = new Fp[n];
            for (int g = 0; g < n; g++) {
                int ty = gates[l][g].ty, u = gates[l][g].u, v = gates[l][g].v;
                Fp *pv = vals[l - 1];
                switch (ty) {
                    case 0: vals[l][g] = pv[u] + pv[v]; break;
                    case 1: vals[l][g] = pv[u] * pv[v]; break;
                    case 2: vals[l][g] = Fp::zero(); break;
                    case 3: vals[l][g] = Fp::from(u); break;
                    case 4: case 10: vals[l][g] = pv[u]; break;
                    case 5: {
                        Fp s = Fp::zero();
                        for (int k = u; k < v; k++) s = s + pv[k];
                        vals[l][g] = s; break;
                    }
                    case 6: vals[l][g] = Fp::one() - pv[u]; break;
                    case 7: vals[l][g] = pv[u] - pv[v]; break;
                    case 8: {
                        Fp x = pv[u], y = pv[v];
                        vals[l][g] = x + y - Fp::from(2) * x * y; break;
                    }
                    case 9: vals[l][g] = pv[v] - pv[u] * pv[v]; break;
                    case 12: {
                        Fp s = Fp::zero(), w = Fp::one();
                        for (int k = u; k <= v; k++) { s = s + pv[k] * w; w = w + w; }
                        vals[l][g] = s; break;
                    }
                    case 13: vals[l][g] = pv[u] * (Fp::one() - pv[v]); break;
                    default: vals[l][g] = Fp::zero(); break;
                }
            }
        }
    }

    void sc_init(int layer, int blg, int blu, int blv,
                 Fp a, Fp b, Fp* R0, Fp* R1, Fp* O0, Fp* O1) {
        cur_layer = layer; lg = blg; lu = blu; lv = blv;
        alpha = a; beta = b;
        r0 = R0; r1 = R1; omr0 = O0; omr1 = O1;
    }

    void p1_init() {
        int n = 1 << bl[cur_layer - 1];
        total_uv = n;

        gpu_zero_init(Vm, Av, Ms, vals[cur_layer - 1], n);
        build_beta(bgr0f, bgr0s, r0, omr0, lg, alpha);
        build_beta(bgr1f, bgr1s, r1, omr1, lg, beta);
        sync_current_stream();

        int fh = lg >> 1, mfh = (1 << fh) - 1;
        int ng = 1 << bl[cur_layer];

        gpu_p1_compute_scatter(Av, Ms, vals[cur_layer - 1], gates[cur_layer],
                               bgr0f, bgr0s, bgr1f, bgr1s, fh, mfh, ng);
        sync_current_stream();

        for (int i = 0; i < ng; i++) {
            int ty = gates[cur_layer][i].ty;
            if (ty == 5) {
                int u_idx = gates[cur_layer][i].u, v_idx = gates[cur_layer][i].v;
                Fp bg = bgr0f[i & mfh] * bgr0s[i >> fh]
                      + bgr1f[i & mfh] * bgr1s[i >> fh];
                for (int k = u_idx; k < v_idx; k++)
                    Ms[k].b = Ms[k].b + bg;
            } else if (ty == 12) {
                int u_idx = gates[cur_layer][i].u, v_idx = gates[cur_layer][i].v;
                Fp bg = bgr0f[i & mfh] * bgr0s[i >> fh]
                      + bgr1f[i & mfh] * bgr1s[i >> fh];
                Fp tmp = bg;
                for (int k = u_idx; k <= v_idx; k++) {
                    Ms[k].b = Ms[k].b + tmp;
                    tmp = tmp + tmp;
                }
            }
        }
    }

    QP sc_update(Fp prev, int bit) {
        int half = total_uv >> 1;

        Fp ra, rb, rc;
        gpu_fold_reduce(Vm2, Av2, Ms2, &ra, &rb, &rc,
                        Vm, Av, Ms, prev, bit, half);

        std::swap(Vm, Vm2); std::swap(Av, Av2); std::swap(Ms, Ms2);
        total_uv >>= 1;
        return {ra, rb, rc};
    }

    void p2_init(Fp prev, Fp* ru, Fp* omru) {
        vu = Vm[0].a * prev + Vm[0].b;

        int n = 1 << bl[cur_layer - 1];
        int ng = 1 << bl[cur_layer];
        total_uv = n;

        gpu_zero_init(Vm, Av, Ms, vals[cur_layer - 1], n);
        build_beta(buf, bus, ru, omru, lu, Fp::one());
        sync_current_stream();

        int fhu = lu >> 1, mfhu = (1 << fhu) - 1;
        int fhg = lg >> 1, mfhg = (1 << fhg) - 1;

        gpu_p2_compute_scatter(Av, Ms, gates[cur_layer], buf, bus,
                               bgr0f, bgr0s, bgr1f, bgr1s,
                               vu, fhu, mfhu, fhg, mfhg, ng);
        sync_current_stream();

        for (int i = 0; i < ng; i++) {
            int ty = gates[cur_layer][i].ty;
            if (ty == 5) {
                int u_idx = gates[cur_layer][i].u, v_idx = gates[cur_layer][i].v;
                Fp tg = bgr0f[i & mfhg] * bgr0s[i >> fhg]
                      + bgr1f[i & mfhg] * bgr1s[i >> fhg];
                Fp contrib = tg * vu;
                for (int k = u_idx; k < v_idx; k++) {
                    Fp tk = buf[k & mfhu] * bus[k >> fhu];
                    Av[0].b = Av[0].b + contrib * tk;
                }
            } else if (ty == 12) {
                int u_idx = gates[cur_layer][i].u, v_idx = gates[cur_layer][i].v;
                Fp tg = bgr0f[i & mfhg] * bgr0s[i >> fhg]
                      + bgr1f[i & mfhg] * bgr1s[i >> fhg];
                Fp tmp = tg * vu;
                for (int k = u_idx; k <= v_idx; k++) {
                    Fp tk = buf[k & mfhu] * bus[k >> fhu];
                    Av[0].b = Av[0].b + tmp * tk;
                    tmp = tmp + tmp;
                }
            }
        }
    }

    void finalize(Fp prev) {
        vv = Vm[0].a * prev + Vm[0].b;
    }

    void gen_mixed(int d, int logn) {
        depth = d;
        bl = new int[d];
        gates = new Gate*[d];
        vals = new Fp*[d];
        int n = 1 << logn;
        for (int i = 0; i < d; i++) {
            bl[i] = logn;
            gates[i] = new Gate[n];
        }
        for (int i = 0; i < n; i++)
            gates[0][i] = {3, i, 0};
        for (int l = 1; l < d; l++)
            for (int i = 0; i < n; i++) {
                int u = i, v = (i + n / 2) % n;
                switch (i % 8) {
                    case 0: gates[l][i] = {0, u, v}; break;
                    case 1: gates[l][i] = {1, u, v}; break;
                    case 2: gates[l][i] = {6, u, 0}; break;
                    case 3: gates[l][i] = {7, u, v}; break;
                    case 4: gates[l][i] = {8, u, v}; break;
                    case 5: gates[l][i] = {9, u, v}; break;
                    case 6: gates[l][i] = {10, u, 0}; break;
                    case 7: gates[l][i] = {13, u, v}; break;
                }
            }
        vals[0] = new Fp[n];
        Fp::rand_many(vals[0], n);
    }

    void read_circuit(const char* path) {
        FILE* f = fopen(path, "r");
        if (!f) { fprintf(stderr, "Cannot open circuit: %s\n", path); exit(1); }
        int d;
        fscanf(f, "%d", &d);
        depth = d + 1;
        bl = new int[depth];
        gates = new Gate*[depth];
        vals = new Fp*[depth];
        int max_input = 0;
        for (int i = 1; i < depth; i++) {
            int n;
            fscanf(f, "%d", &n);
            int logn = 0;
            while ((1 << logn) < n) logn++;
            bl[i] = logn;
            int padded = 1 << logn;
            gates[i] = new Gate[padded];
            for (int j = 0; j < n; j++) {
                int ty, g; long long u, v;
                fscanf(f, "%d%d%lld%lld", &ty, &g, &u, &v);
                gates[i][g] = {ty, (int)u, (int)v};
                if (i == 1) {
                    if ((int)u + 1 > max_input) max_input = (int)u + 1;
                    if (ty != 5 && ty != 12 && (int)v + 1 > max_input) max_input = (int)v + 1;
                }
            }
            for (int j = n; j < padded; j++)
                gates[i][j] = {2, 0, 0};
        }
        int logn0 = 1;
        while ((1 << logn0) < max_input) logn0++;
        bl[0] = logn0;
        int padded0 = 1 << logn0;
        gates[0] = new Gate[padded0];
        for (int j = 0; j < padded0; j++)
            gates[0][j] = {3, j, 0};
        vals[0] = new Fp[padded0];
        Fp::rand_many(vals[0], padded0);
        fclose(f);
    }

    void write_circuit(const char* path) {
        FILE* f = fopen(path, "w");
        fprintf(f, "%d\n", depth - 1);
        for (int i = 1; i < depth; i++) {
            int n = 1 << bl[i];
            fprintf(f, "%d\n", n);
            for (int j = 0; j < n; j++)
                fprintf(f, "%d %d %d %d\n", gates[i][j].ty, j, gates[i][j].u, gates[i][j].v);
        }
        fclose(f);
    }

    void cleanup() {
        for (int i = 0; i < depth; i++) {
            delete[] gates[i];
            delete[] vals[i];
        }
        delete[] bl; delete[] gates; delete[] vals;
        delete[] bgr0f; delete[] bgr0s;
        delete[] bgr1f; delete[] bgr1s;
        delete[] buf; delete[] bus;
        delete[] Vm; delete[] Av; delete[] Ms;
        delete[] Vm2; delete[] Av2; delete[] Ms2;
    }
};

Fp V_res(const Fp* vals, const Fp* r, const Fp* omr, int logn) {
    int n = 1 << logn;
    Fp* tmp = new Fp[n];
    for (int i = 0; i < n; i++) tmp[i] = vals[i];
    for (int i = 0; i < logn; i++) {
        int half = n >> (i + 1);
        for (int j = 0; j < half; j++)
            tmp[j] = tmp[j * 2] * omr[i] + tmp[j * 2 + 1] * r[i];
    }
    Fp result = tmp[0];
    delete[] tmp;
    return result;
}

Fp direct_relay_fn(int layer, const Gate* gates, int ng,
                   const Fp* r_g, const Fp* r_u, int lg) {
    bool has_dr = false;
    for (int i = 0; i < ng; i++)
        if (gates[i].ty == 4) { has_dr = true; break; }
    if (!has_dr) return Fp::zero();
    Fp ret = Fp::one();
    for (int i = 0; i < lg; i++)
        ret = ret * (Fp::one() - r_g[i] - r_u[i] + Fp::from(2) * r_g[i] * r_u[i]);
    return ret;
}

void compute_predicates(const Gate* gates, int ng, int lg, int lu, int lv,
                        const Fp* r_g0, const Fp* omr_g0,
                        const Fp* r_g1, const Fp* omr_g1,
                        const Fp* r_u, const Fp* omr_u,
                        const Fp* r_v, const Fp* omr_v,
                        Fp alpha, Fp beta, Fp* pred) {
    int fhg = lg >> 1, mfhg = (1 << fhg) - 1;
    int fhu = lu >> 1, mfhu = (1 << fhu) - 1;
    int fhv = lv >> 1, mfhv = (1 << fhv) - 1;
    int hg = (lg >> 1) + 1, hu = (lu >> 1) + 1, hv = (lv >> 1) + 1;
    Fp *bg0f = new Fp[1<<hg], *bg0s = new Fp[1<<hg];
    Fp *bg1f = new Fp[1<<hg], *bg1s = new Fp[1<<hg];
    Fp *buf = new Fp[1<<hu], *bus = new Fp[1<<hu];
    Fp *bvf = new Fp[1<<hv], *bvs = new Fp[1<<hv];
    build_beta(bg0f, bg0s, r_g0, omr_g0, lg, alpha);
    build_beta(bg1f, bg1s, r_g1, omr_g1, lg, beta);
    build_beta(buf, bus, r_u, omr_u, lu, Fp::one());
    build_beta(bvf, bvs, r_v, omr_v, lv, Fp::one());
    for (int i = 0; i < 15; i++) pred[i] = Fp::zero();
    Fp zero_v = bvf[0] * bvs[0];
    for (int i = 0; i < ng; i++) {
        int ty = gates[i].ty;
        if (ty == 2 || ty == 3 || ty == 4) continue;
        int u_idx = gates[i].u, v_idx = gates[i].v;
        Fp bg = bg0f[i & mfhg] * bg0s[i >> fhg]
              + bg1f[i & mfhg] * bg1s[i >> fhg];
        if (ty == 5) {
            for (int k = u_idx; k < v_idx; k++) {
                Fp bk = buf[k & mfhu] * bus[k >> fhu];
                pred[5] = pred[5] + bg * zero_v * bk;
            }
        } else if (ty == 12) {
            Fp w = zero_v;
            for (int k = u_idx; k <= v_idx; k++) {
                Fp bk = buf[k & mfhu] * bus[k >> fhu];
                pred[12] = pred[12] + bg * w * bk;
                w = w + w;
            }
        } else if (ty == 10) {
            Fp bu = buf[u_idx & mfhu] * bus[u_idx >> fhu];
            pred[10] = pred[10] + bg * bu;
        } else {
            Fp bu = buf[u_idx & mfhu] * bus[u_idx >> fhu];
            Fp bv = bvf[v_idx & mfhv] * bvs[v_idx >> fhv];
            pred[ty] = pred[ty] + bg * bu * bv;
        }
    }
    pred[10] = pred[10] * zero_v;
    delete[] bg0f; delete[] bg0s; delete[] bg1f; delete[] bg1s;
    delete[] buf; delete[] bus; delete[] bvf; delete[] bvs;
}

bool verify_gkr(GKR& g) {
    Fp one = Fp::one();
    int max_bl = 0;
    for (int i = 0; i < g.depth; i++)
        if (g.bl[i] > max_bl) max_bl = g.bl[i];

    Fp *r0 = new Fp[max_bl], *r1 = new Fp[max_bl];
    Fp *o0 = new Fp[max_bl], *o1 = new Fp[max_bl];
    Fp::rand_many(r0, g.bl[g.depth-1]);
    Fp::rand_many(r1, g.bl[g.depth-1]);
    for (int i = 0; i < g.bl[g.depth-1]; i++) {
        o0[i] = one - r0[i]; o1[i] = one - r1[i];
    }

    Fp alpha = one, beta = Fp::zero();
    Fp abs = alpha * V_res(g.vals[g.depth-1], r0, o0, g.bl[g.depth-1]);

    for (int layer = g.depth - 1; layer >= 1; layer--) {
        int lg = g.bl[layer], lu = g.bl[layer-1], lv = lu;
        g.sc_init(layer, lg, lu, lv, alpha, beta, r0, r1, o0, o1);
        g.p1_init();

        Fp *ru = new Fp[lu], *omru = new Fp[lu];
        Fp::rand_many(ru, lu);
        for (int j = 0; j < lu; j++) omru[j] = one - ru[j];

        Fp prev = Fp::zero();
        for (int j = 0; j < lu; j++) {
            QP qp = g.sc_update(prev, j);
            Fp sum = qp.c + qp.a + qp.b + qp.c;
            if (sum.v != abs.v) {
                fprintf(stderr, "FAIL P1 L%d R%d\n", layer, j);
                return false;
            }
            abs = qp.a * ru[j] * ru[j] + qp.b * ru[j] + qp.c;
            prev = ru[j];
        }

        g.p2_init(prev, ru, omru);
        Fp vu = g.vu;
        int ng = 1 << lg;
        Fp dr = alpha * direct_relay_fn(layer, g.gates[layer], ng, r0, ru, lg)
              + beta * direct_relay_fn(layer, g.gates[layer], ng, r1, ru, lg);

        Fp *rv = new Fp[lv], *omrv = new Fp[lv];
        Fp::rand_many(rv, lv);
        for (int j = 0; j < lv; j++) omrv[j] = one - rv[j];

        prev = Fp::zero();
        for (int j = 0; j < lv; j++) {
            QP qp = g.sc_update(prev, j);
            Fp sum = qp.c + qp.a + qp.b + qp.c + dr * vu;
            if (sum.v != abs.v) {
                fprintf(stderr, "FAIL P2 L%d R%d\n", layer, j);
                return false;
            }
            abs = qp.a * rv[j] * rv[j] + qp.b * rv[j] + qp.c + dr * vu;
            prev = rv[j];
        }
        g.finalize(prev);
        Fp vv = g.vv;

        Fp pred[15];
        compute_predicates(g.gates[layer], ng, lg, lu, lv,
                           r0, o0, r1, o1, ru, omru, rv, omrv,
                           alpha, beta, pred);
        Fp check = pred[0] * (vu + vv)
                 + pred[1] * vu * vv
                 + pred[6] * (one - vu)
                 + pred[7] * (vu - vv)
                 + pred[8] * (vu + vv - Fp::from(2) * vu * vv)
                 + pred[9] * (vv - vu * vv)
                 + pred[5] * vu
                 + pred[10] * vu
                 + pred[12] * vu
                 + pred[13] * (one - vv) * vu
                 + dr * vu;
        if (check.v != abs.v) {
            fprintf(stderr, "FAIL pred L%d\n", layer);
            return false;
        }

        Fp tmp[2]; Fp::rand_many(tmp, 2);
        alpha = tmp[0]; beta = tmp[1];
        abs = alpha * vu + beta * vv;

        delete[] r0; delete[] r1; delete[] o0; delete[] o1;
        r0 = ru; r1 = rv; o0 = omru; o1 = omrv;
    }

    Fp v0 = V_res(g.vals[0], r0, o0, g.bl[0]);
    Fp v1 = V_res(g.vals[0], r1, o1, g.bl[0]);
    bool ok = (alpha * v0 + beta * v1).v == abs.v;
    if (!ok) fprintf(stderr, "FAIL input check\n");
    delete[] r0; delete[] r1; delete[] o0; delete[] o1;
    return ok;
}

struct Fp2 {
    Fp real, img;
    Fp2() {}
    Fp2(Fp r, Fp i) : real(r), img(i) {}
    static Fp2 from_real(uint64_t x) { return {Fp::from(x), Fp::zero()}; }
    static Fp2 one() { return {Fp::one(), Fp::zero()}; }
    static Fp2 zero() { return {Fp::zero(), Fp::zero()}; }
    Fp2 operator+(Fp2 b) const { return {real + b.real, img + b.img}; }
    Fp2 operator-(Fp2 b) const { return {real - b.real, img - b.img}; }
    Fp2 operator*(Fp2 b) const {
        Fp ac = real * b.real, bd = img * b.img;
        Fp ad_bc = (real + img) * (b.real + b.img) - ac - bd;
        return {ac - bd, ad_bc};
    }
    bool operator==(Fp2 b) const { return real.v == b.real.v && img.v == b.img.v; }
};

Fp2 fp2_pow(Fp2 x, __uint128_t p) {
    Fp2 ret = Fp2::one(), tmp = x;
    while (p) {
        if (p & 1) ret = ret * tmp;
        tmp = tmp * tmp;
        p >>= 1;
    }
    return ret;
}

Fp2 fp2_inv(Fp2 x) {
    return fp2_pow(x, (__uint128_t)MOD * MOD - 2);
}

Fp2 get_root_of_unity(int log_order) {
    Fp2 rou = {Fp::from(2147483648ULL), Fp::from(1033321771269002680ULL)};
    for (int i = 0; i < 62 - log_order; i++)
        rou = rou * rou;
    return rou;
}

void fft(Fp2* a, int n, bool inverse) {
    int log_n = 0;
    while ((1 << log_n) < n) log_n++;
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int s = 1; s <= log_n; s++) {
        int len = 1 << s;
        Fp2 wn = get_root_of_unity(s);
        if (inverse) wn = fp2_inv(wn);
        int num_groups = n / len;
        parallel_for (int g = 0; g < num_groups; g++) {
            int k = g * len;
            Fp2 w = Fp2::one();
            for (int j = 0; j < len / 2; j++) {
                Fp2 u = a[k + j], v = a[k + j + len / 2] * w;
                a[k + j] = u + v;
                a[k + j + len / 2] = u - v;
                w = w * wn;
            }
        }
    }
    if (inverse) {
        Fp2 inv_n = fp2_inv(Fp2::from_real(n));
        parallel_for (int i = 0; i < n; i++) a[i] = a[i] * inv_n;
    }
}

// --- GPU FFT Infrastructure ---

struct FFTContext {
    Fp2 *fwd_tw, *inv_tw, *scratch;
    int max_log;

    void init(int max_log_n) {
        max_log = max_log_n;
        int full = 1 << max_log_n;
        fwd_tw = new Fp2[full];
        inv_tw = new Fp2[full];
        scratch = new Fp2[full];
        Fp2 rou = get_root_of_unity(max_log_n);
        Fp2 inv_rou = fp2_inv(rou);
        fwd_tw[0] = inv_tw[0] = Fp2::one();
        for (int i = 1; i < full; i++) {
            fwd_tw[i] = fwd_tw[i - 1] * rou;
            inv_tw[i] = inv_tw[i - 1] * inv_rou;
        }
    }

    void cleanup() {
        delete[] fwd_tw; delete[] inv_tw; delete[] scratch;
    }
};

static FFTContext g_fft_ctx;

void gpu_fft_bitrev(Fp2* dst, const Fp2* src, int n, int log_n) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)n; i++) {
        size_t rev = 0, x = i;
        for (int b = 0; b < log_n; b++) { rev = (rev << 1) | (x & 1); x >>= 1; }
        dst[rev] = src[i];
    }
}

void gpu_fft_copy(Fp2* dst, const Fp2* src, int n) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)n; i++) {
        dst[i] = src[i];
    }
}

void gpu_fft_butterfly(Fp2* a, const Fp2* tw, int num_bf, int s, int max_log) {
    int half = 1 << (s - 1);
    int len = 1 << s;
    int shift = max_log - s;
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)num_bf; i++) {
        int g = (int)(i / half);
        int j = (int)(i % half);
        int k = g * len + j;
        Fp2 t = tw[(size_t)j << shift];
        Fp2 u = a[k], v = a[k + half] * t;
        a[k] = u + v;
        a[k + half] = u - v;
    }
}

void gpu_fft_scale(Fp2* a, Fp2 factor, int n) {
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)n; i++) {
        a[i] = a[i] * factor;
    }
}

void gpu_fft(Fp2* a, Fp2* scratch, const Fp2* fwd_tw, const Fp2* inv_tw,
             int n, int max_log, bool inverse) {
    int log_n = 0;
    while ((1 << log_n) < n) log_n++;

    gpu_fft_bitrev(scratch, a, n, log_n);
    gpu_fft_copy(a, scratch, n);

    const Fp2* tw = inverse ? inv_tw : fwd_tw;
    int num_bf = n >> 1;
    for (int s = 1; s <= log_n; s++)
        gpu_fft_butterfly(a, tw, num_bf, s, max_log);

    if (inverse) {
        Fp2 inv_n = fp2_inv(Fp2::from_real(n));
        gpu_fft_scale(a, inv_n, n);
    }
    sync_current_stream();
}

static const int RS_CODE_RATE = 5;
static const int LOG_SLICE_NUM = 6;
static const int SLICE_NUM = 1 << LOG_SLICE_NUM;

struct RSEncoder {
    Fp2 *l_eval;
    int slice_size, codeword_size;

    void encode(const Fp* witness, int log_length) {
        int n = 1 << log_length;
        int log_slice = log_length - LOG_SLICE_NUM;
        slice_size = 1 << log_slice;
        codeword_size = slice_size << RS_CODE_RATE;
        l_eval = new Fp2[(size_t)codeword_size * SLICE_NUM];

        for (int s = 0; s < SLICE_NUM; s++) {
            Fp2 *dst = l_eval + (size_t)s * codeword_size;
            int ss = slice_size, cw = codeword_size;
            const Fp* wsrc = witness + s * ss;
            tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)cw; i++) {
                dst[i] = ((int)i < ss) ? Fp2{wsrc[i], Fp::zero()} : Fp2::zero();
            }
            gpu_fft(dst, g_fft_ctx.scratch, g_fft_ctx.fwd_tw, g_fft_ctx.inv_tw,
                    ss, g_fft_ctx.max_log, true);
            gpu_fft(dst, g_fft_ctx.scratch, g_fft_ctx.fwd_tw, g_fft_ctx.inv_tw,
                    cw, g_fft_ctx.max_log, false);
        }
    }

    void cleanup() { delete[] l_eval; l_eval = nullptr; }
};

// --- SHA-256 (single-block compression, matching Orion's sha256_update_shani) ---

struct Hash256 {
    uint32_t w[8];
    bool operator==(const Hash256& b) const { return memcmp(w, b.w, 32) == 0; }
};

static const uint32_t SHA256_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static inline uint32_t sha_rotr(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }

void sha256_compress_block(const uint8_t* block, uint32_t* state) noexcept {
    uint32_t ww[64];
    for (int i = 0; i < 16; i++)
        ww[i] = ((uint32_t)block[4*i] << 24) | ((uint32_t)block[4*i+1] << 16) |
                ((uint32_t)block[4*i+2] << 8) | (uint32_t)block[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(ww[i-15], 7) ^ sha_rotr(ww[i-15], 18) ^ (ww[i-15] >> 3);
        uint32_t s1 = sha_rotr(ww[i-2], 17) ^ sha_rotr(ww[i-2], 19) ^ (ww[i-2] >> 10);
        ww[i] = ww[i-16] + s0 + ww[i-7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + ww[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha256_one_block(const void* data, void* out) noexcept {
    uint32_t state[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    sha256_compress_block((const uint8_t*)data, state);
    memcpy(out, state, 32);
}

// --- Merkle Tree ---

struct MerkleTree {
    Hash256 *nodes;
    int padded_size;

    void build(Hash256* leaves, int n) {
        padded_size = 1;
        while (padded_size < n) padded_size *= 2;
        nodes = new Hash256[2 * padded_size];
        memset(nodes, 0, sizeof(Hash256) * 2 * padded_size);

        Hash256 zero_leaf;
        uint8_t zb[64] = {};
        sha256_one_block(zb, &zero_leaf);

        tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)padded_size; i++)
            nodes[padded_size + (int)i] = ((int)i < n) ? leaves[i] : zero_leaf;

        for (int half = padded_size / 2; half >= 1; half /= 2) {
            tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)half; i++) {
                uint8_t buf[64];
                memcpy(buf, &nodes[2 * (half + (int)i)], 32);
                memcpy(buf + 32, &nodes[2 * (half + (int)i) + 1], 32);
                sha256_one_block(buf, &nodes[half + (int)i]);
            }
        }
        sync_current_stream();
    }

    Hash256 root() const { return nodes[1]; }

    std::vector<Hash256> get_proof(int pos) const {
        std::vector<Hash256> proof;
        int idx = pos + padded_size;
        while (idx > 1) {
            proof.push_back(nodes[idx ^ 1]);
            idx /= 2;
        }
        return proof;
    }

    static bool verify_proof(Hash256 rt, Hash256 leaf, const std::vector<Hash256>& siblings, int pos, int n) {
        int idx = pos + n;
        Hash256 h = leaf;
        for (int i = 0; i < (int)siblings.size(); i++) {
            uint8_t buf[64];
            if (idx & 1) {
                memcpy(buf, &siblings[i], 32);
                memcpy(buf + 32, &h, 32);
            } else {
                memcpy(buf, &h, 32);
                memcpy(buf + 32, &siblings[i], 32);
            }
            sha256_one_block(buf, &h);
            idx /= 2;
        }
        return h == rt;
    }

    void cleanup() { delete[] nodes; nodes = nullptr; }
};

Hash256 hash_fp2_pair(Fp2 a, Fp2 b, Hash256 prev) noexcept {
    uint8_t buf[64];
    memcpy(buf, &prev, 32);
    Fp2 vals[2] = {a, b};
    memcpy(buf + 32, vals, 32);
    Hash256 out;
    sha256_one_block(buf, &out);
    return out;
}

void build_merkle_from_rs(const RSEncoder& enc, MerkleTree& mt) {
    int nleaves = enc.codeword_size;
    Hash256* leaves = new Hash256[nleaves];
    Hash256 zero_h;
    memset(&zero_h, 0, sizeof(Hash256));

    const Fp2* l_ev = enc.l_eval;
    int cw = enc.codeword_size;
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)nleaves; i++) {
        Hash256 h = zero_h;
        for (int s = 0; s < SLICE_NUM; s += 2) {
            h = hash_fp2_pair(
                l_ev[(size_t)s * cw + i],
                l_ev[(size_t)(s + 1) * cw + i], h);
        }
        leaves[i] = h;
    }
    sync_current_stream();
    mt.build(leaves, nleaves);
    delete[] leaves;
}

// --- FRI (Fast Reed-Solomon IOP) ---

struct FRI {
    static const int MAX_ROUNDS = 64;

    Fp2 *round_evals[MAX_ROUNDS];
    MerkleTree round_trees[MAX_ROUNDS];
    int round_sizes[MAX_ROUNDS];
    int num_rounds;
    Fp2 inv_2_fp2;
    Fp2 *L_group;
    int log_group_size;

    void commit_phase(const Fp2* init_evals, int init_cw_size, int log_length) {
        int log_ps = log_length - LOG_SLICE_NUM + RS_CODE_RATE;
        log_group_size = log_ps;
        int gs = 1 << log_group_size;

        L_group = new Fp2[gs];
        Fp2 w = get_root_of_unity(log_group_size);
        L_group[0] = Fp2::one();
        for (int i = 1; i < gs; i++) L_group[i] = L_group[i-1] * w;

        inv_2_fp2 = fp2_inv(Fp2::from_real(2));
        num_rounds = 0;
        memset(round_evals, 0, sizeof(round_evals));

        int cw = init_cw_size;
        const Fp2* prev = init_evals;
        while (cw > (1 << RS_CODE_RATE)) {
            Fp2 r = {Fp::from(rand() % MOD), Fp::from(rand() % MOD)};
            fold_and_commit(prev, cw, r);
            prev = round_evals[num_rounds - 1];
            cw /= 2;
        }
    }

    void fold_and_commit(const Fp2* prev, int prev_sz, Fp2 r) {
        int nxt = prev_sz / 2;
        round_sizes[num_rounds] = nxt;
        round_evals[num_rounds] = new Fp2[(size_t)SLICE_NUM * nxt];
        int N = 1 << log_group_size;

        Fp2* re = round_evals[num_rounds];
        const Fp2* lg = L_group;
        Fp2 inv2 = inv_2_fp2;
        tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)nxt; i++) {
            Fp2 inv_mu = lg[(N - (int)i) & (N - 1)];
            for (int s = 0; s < SLICE_NUM; s++) {
                Fp2 f0 = prev[(size_t)s * prev_sz + i];
                Fp2 f1 = prev[(size_t)s * prev_sz + i + prev_sz / 2];
                re[(size_t)s * nxt + i] =
                    inv2 * ((f0 + f1) + inv_mu * r * (f0 - f1));
            }
        }
        sync_current_stream();

        for (int i = 0; i < nxt; i++) L_group[i] = L_group[i * 2];
        log_group_size--;

        int nl = nxt / 2;
        Hash256* leaves = new Hash256[nl];
        Hash256 zh; memset(&zh, 0, sizeof(Hash256));

        tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < (size_t)nl; i++) {
            Hash256 h = zh;
            for (int s = 0; s < SLICE_NUM; s++)
                h = hash_fp2_pair(
                    re[(size_t)s * nxt + i],
                    re[(size_t)s * nxt + i + nxt / 2], h);
            leaves[i] = h;
        }
        sync_current_stream();
        round_trees[num_rounds].build(leaves, nl);
        delete[] leaves;
        num_rounds++;
    }

    void cleanup() {
        for (int i = 0; i < num_rounds; i++) {
            if (round_evals[i]) { delete[] round_evals[i]; round_evals[i] = nullptr; }
            round_trees[i].cleanup();
        }
        if (L_group) { delete[] L_group; L_group = nullptr; }
    }
};

// --- Polynomial Commitment (VPD + FRI) ---

struct PolyCommitProver {
    RSEncoder l_enc, q_enc;
    MerkleTree l_tree;
    Fp2 *virt_oracle;
    int virt_size;
    FRI fri;

    void prove(const Fp* witness, int log_length) {
        int n = 1 << log_length;

        l_enc.encode(witness, log_length);
        build_merkle_from_rs(l_enc, l_tree);

        Fp *q_arr = new Fp[n];
        for (int i = 0; i < n; i++) q_arr[i] = Fp::from(rand() % MOD);
        q_enc.encode(q_arr, log_length);
        delete[] q_arr;

        int src = 1 << (log_length - LOG_SLICE_NUM);
        int ss = l_enc.codeword_size;
        int log_ss = log_length - LOG_SLICE_NUM + RS_CODE_RATE;
        virt_size = ss;
        virt_oracle = new Fp2[(size_t)SLICE_NUM * ss];

        int stride = ss / (2 * src);
        int wn_shift = g_fft_ctx.max_log - RS_CODE_RATE;
        int inv_w_shift = g_fft_ctx.max_log - log_ss;

        Fp2 *lq_buf = new Fp2[2 * src];
        Fp2 *h_buf = new Fp2[ss];
        const Fp2* le = l_enc.l_eval;
        const Fp2* qe = q_enc.l_eval;
        const Fp2* ftw = g_fft_ctx.fwd_tw;
        const Fp2* itw = g_fft_ctx.inv_tw;
        Fp2 src_fp2 = Fp2::from_real(src);

        for (int si = 0; si < SLICE_NUM; si++) {
            int lq_size = 2 * src;
            tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < (size_t)lq_size; j++) {
                lq_buf[j] = le[(size_t)si * ss + j * stride] *
                             qe[(size_t)si * ss + j * stride];
            }
            gpu_fft(lq_buf, g_fft_ctx.scratch, ftw, itw,
                    lq_size, g_fft_ctx.max_log, true);

            Fp2 cs = Fp2::zero() - (lq_buf[0] + lq_buf[src]);

            tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < (size_t)ss; j++) {
                h_buf[j] = ((int)j < src) ? lq_buf[j + src] : Fp2::zero();
            }
            gpu_fft(h_buf, g_fft_ctx.scratch, ftw, itw,
                    ss, g_fft_ctx.max_log, false);

            Fp2* vo = virt_oracle + (size_t)si * ss;
            const Fp2* le_si = le + (size_t)si * ss;
            const Fp2* qe_si = qe + (size_t)si * ss;
            tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < (size_t)ss; j++) {
                Fp2 wn_j = ftw[((size_t)(j & 31)) << wn_shift];
                Fp2 inv_w_j = src_fp2 * itw[j << inv_w_shift];
                Fp2 gg = le_si[j] * qe_si[j] - (wn_j - Fp2::one()) * h_buf[j];
                vo[j] = (gg + cs) * inv_w_j;
            }
            sync_current_stream();
        }
        delete[] lq_buf; delete[] h_buf;

        fri.commit_phase(virt_oracle, ss, log_length);
    }

    void cleanup() {
        l_enc.cleanup(); q_enc.cleanup();
        l_tree.cleanup();
        if (virt_oracle) { delete[] virt_oracle; virt_oracle = nullptr; }
        fri.cleanup();
    }
};

struct BenchResult {
    double gkr_ms, rs_ms, merkle_ms, vpo_ms, fri_ms, total_ms;
};

BenchResult run_full(int logn) {
    const int D = 3;
    GKR g;
    g.gen(D, logn);
    g.alloc(logn);
    g.eval();

    int n = logn;
    Fp one = Fp::one();
    Fp *r0 = new Fp[n], *r1 = new Fp[n];
    Fp *o0 = new Fp[n], *o1 = new Fp[n];
    Fp::rand_many(r0, n);
    Fp::rand_many(r1, n);
    for (int i = 0; i < n; i++) { o0[i] = one - r0[i]; o1[i] = one - r1[i]; }

    Fp alpha = one, beta = Fp::zero();

    ctimer_t t;
    ctimer_start(&t);

    for (int layer = D - 1; layer >= 1; layer--) {
        g.sc_init(layer, g.bl[layer], g.bl[layer-1], g.bl[layer-1],
                  alpha, beta, r0, r1, o0, o1);
        g.p1_init();

        Fp *ru = new Fp[n], *omru = new Fp[n];
        Fp::rand_many(ru, n);
        for (int j = 0; j < n; j++) omru[j] = one - ru[j];

        Fp prev = Fp::zero();
        for (int j = 0; j < n; j++) {
            g.sc_update(prev, j);
            prev = ru[j];
        }

        g.p2_init(prev, ru, omru);

        Fp *rv = new Fp[n], *omrv = new Fp[n];
        Fp::rand_many(rv, n);
        for (int j = 0; j < n; j++) omrv[j] = one - rv[j];

        prev = Fp::zero();
        for (int j = 0; j < n; j++) {
            g.sc_update(prev, j);
            prev = rv[j];
        }
        g.finalize(prev);

        Fp tmp[2];
        Fp::rand_many(tmp, 2);
        alpha = tmp[0]; beta = tmp[1];

        delete[] r0; delete[] r1; delete[] o0; delete[] o1;
        r0 = ru; r1 = rv; o0 = omru; o1 = omrv;
    }

    ctimer_stop(&t);
    ctimer_measure(&t);
    double gkr_ms = timespec_nsec(t.elapsed) / 1e6;

    delete[] r0; delete[] r1; delete[] o0; delete[] o1;

    int input_logn = logn;
    int input_n = 1 << input_logn;

    ctimer_t t2;

    ctimer_start(&t2);
    RSEncoder l_enc;
    l_enc.encode(g.vals[0], input_logn);
    ctimer_stop(&t2); ctimer_measure(&t2);
    double rs_ms = timespec_nsec(t2.elapsed) / 1e6;

    ctimer_start(&t2);
    MerkleTree l_tree;
    build_merkle_from_rs(l_enc, l_tree);
    ctimer_stop(&t2); ctimer_measure(&t2);
    double merkle_ms = timespec_nsec(t2.elapsed) / 1e6;

    Fp *q_arr = new Fp[input_n];
    for (int i = 0; i < input_n; i++) q_arr[i] = Fp::from(rand() % MOD);
    RSEncoder q_enc;

    ctimer_start(&t2);
    q_enc.encode(q_arr, input_logn);
    ctimer_stop(&t2); ctimer_measure(&t2);
    rs_ms += timespec_nsec(t2.elapsed) / 1e6;

    int src = 1 << (input_logn - LOG_SLICE_NUM);
    int ss = l_enc.codeword_size;
    int log_ss = input_logn - LOG_SLICE_NUM + RS_CODE_RATE;
    Fp2 *virt_oracle = new Fp2[(size_t)SLICE_NUM * ss];
    int stride_v = ss / (2 * src);
    int wn_shift = g_fft_ctx.max_log - RS_CODE_RATE;
    int inv_w_shift = g_fft_ctx.max_log - log_ss;

    ctimer_start(&t2);
    {
        Fp2 *lq_buf = new Fp2[2 * src];
        Fp2 *h_buf = new Fp2[ss];
        const Fp2* le = l_enc.l_eval;
        const Fp2* qe = q_enc.l_eval;
        const Fp2* ftw = g_fft_ctx.fwd_tw;
        const Fp2* itw = g_fft_ctx.inv_tw;
        Fp2 src_fp2 = Fp2::from_real(src);

        for (int si = 0; si < SLICE_NUM; si++) {
            int lq_size = 2 * src;
            tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < (size_t)lq_size; j++) {
                lq_buf[j] = le[(size_t)si * ss + j * stride_v] *
                             qe[(size_t)si * ss + j * stride_v];
            }
            gpu_fft(lq_buf, g_fft_ctx.scratch, ftw, itw,
                    lq_size, g_fft_ctx.max_log, true);

            Fp2 cs = Fp2::zero() - (lq_buf[0] + lq_buf[src]);

            tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < (size_t)ss; j++) {
                h_buf[j] = ((int)j < src) ? lq_buf[j + src] : Fp2::zero();
            }
            gpu_fft(h_buf, g_fft_ctx.scratch, ftw, itw,
                    ss, g_fft_ctx.max_log, false);

            Fp2* vo = virt_oracle + (size_t)si * ss;
            const Fp2* le_si = le + (size_t)si * ss;
            const Fp2* qe_si = qe + (size_t)si * ss;
            tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < (size_t)ss; j++) {
                Fp2 wn_j = ftw[((size_t)(j & 31)) << wn_shift];
                Fp2 inv_w_j = src_fp2 * itw[j << inv_w_shift];
                Fp2 gg = le_si[j] * qe_si[j] - (wn_j - Fp2::one()) * h_buf[j];
                vo[j] = (gg + cs) * inv_w_j;
            }
            sync_current_stream();
        }
        delete[] lq_buf; delete[] h_buf;
    }
    ctimer_stop(&t2); ctimer_measure(&t2);
    double vpo_ms = timespec_nsec(t2.elapsed) / 1e6;

    ctimer_start(&t2);
    FRI fri;
    fri.commit_phase(virt_oracle, ss, input_logn);
    ctimer_stop(&t2); ctimer_measure(&t2);
    double fri_ms = timespec_nsec(t2.elapsed) / 1e6;

    double total_ms = gkr_ms + rs_ms + merkle_ms + vpo_ms + fri_ms;

    delete[] q_arr; delete[] virt_oracle;
    l_enc.cleanup(); q_enc.cleanup(); l_tree.cleanup(); fri.cleanup();
    g.cleanup();

    return {gkr_ms, rs_ms, merkle_ms, vpo_ms, fri_ms, total_ms};
}

void run_bench(int logn, int trials) {
    printf("\n=== Zera Full Protocol, logn=%d ===\n", logn);
    for (int i = 0; i < 2; i++) run_full(logn);

    BenchResult sum = {};
    for (int i = 0; i < trials; i++) {
        auto r = run_full(logn);
        sum.gkr_ms += r.gkr_ms; sum.rs_ms += r.rs_ms;
        sum.merkle_ms += r.merkle_ms; sum.vpo_ms += r.vpo_ms;
        sum.fri_ms += r.fri_ms; sum.total_ms += r.total_ms;
    }
    printf("  GKR:    %8.2f ms\n", sum.gkr_ms / trials);
    printf("  RS:     %8.2f ms\n", sum.rs_ms / trials);
    printf("  Merkle: %8.2f ms\n", sum.merkle_ms / trials);
    printf("  VPO:    %8.2f ms\n", sum.vpo_ms / trials);
    printf("  FRI:    %8.2f ms\n", sum.fri_ms / trials);
    printf("  Total:  %8.2f ms\n", sum.total_ms / trials);
    fflush(stdout);
}

void verify(int logn) {
    srand(42);
    const int D = 3;
    GKR g;
    g.gen(D, logn);
    g.alloc(logn);
    g.eval();

    std::cout << "=== Verify logn=" << logn << " ===" << std::endl;
    std::cout << "vals[0][0]=" << g.vals[0][0].v << std::endl;
    std::cout << "vals[0][1]=" << g.vals[0][1].v << std::endl;
    int nv = 1 << logn;
    std::cout << "vals[2][0]=" << g.vals[2][0].v << std::endl;
    std::cout << "vals[2][1]=" << g.vals[2][1].v << std::endl;

    int n = logn;
    Fp one = Fp::one();
    Fp *r0 = new Fp[n], *r1 = new Fp[n];
    Fp *o0 = new Fp[n], *o1 = new Fp[n];
    Fp::rand_many(r0, n);
    Fp::rand_many(r1, n);
    for (int i = 0; i < n; i++) { o0[i] = one - r0[i]; o1[i] = one - r1[i]; }

    Fp alpha = one, beta = Fp::zero();

    for (int layer = D - 1; layer >= 1; layer--) {
        g.sc_init(layer, g.bl[layer], g.bl[layer-1], g.bl[layer-1],
                  alpha, beta, r0, r1, o0, o1);
        g.p1_init();

        Fp *ru = new Fp[n], *omru = new Fp[n];
        Fp::rand_many(ru, n);
        for (int j = 0; j < n; j++) omru[j] = one - ru[j];

        Fp prev = Fp::zero();
        for (int j = 0; j < n; j++) {
            QP qp = g.sc_update(prev, j);
            if (j == 0 || j == n - 1)
                std::cout << "L" << layer << " P1 sc[" << j << "]: "
                          << qp.a.v << " " << qp.b.v << " " << qp.c.v << std::endl;
            prev = ru[j];
        }

        g.p2_init(prev, ru, omru);
        std::cout << "L" << layer << " vu=" << g.vu.v << std::endl;

        Fp *rv = new Fp[n], *omrv = new Fp[n];
        Fp::rand_many(rv, n);
        for (int j = 0; j < n; j++) omrv[j] = one - rv[j];

        prev = Fp::zero();
        for (int j = 0; j < n; j++) {
            QP qp = g.sc_update(prev, j);
            if (j == 0 || j == n - 1)
                std::cout << "L" << layer << " P2 sc[" << j << "]: "
                          << qp.a.v << " " << qp.b.v << " " << qp.c.v << std::endl;
            prev = rv[j];
        }
        g.finalize(prev);
        std::cout << "L" << layer << " vv=" << g.vv.v << std::endl;

        Fp tmp[2];
        Fp::rand_many(tmp, 2);
        alpha = tmp[0]; beta = tmp[1];

        delete[] r0; delete[] r1; delete[] o0; delete[] o1;
        r0 = ru; r1 = rv; o0 = omru; o1 = omrv;
    }

    delete[] r0; delete[] r1; delete[] o0; delete[] o1;
    g.cleanup();
}

int main(int argc, char **argv) {

    int max_fft_log = 22 - LOG_SLICE_NUM + RS_CODE_RATE;
    g_fft_ctx.init(max_fft_log);

    if (argc > 1 && std::string(argv[1]) == "--verify") {
        verify(12);
        _Exit(0);
    }
    if (argc > 1 && std::string(argv[1]) == "--verify-polycommit") {
        srand(42);
        bool all_ok = true;
        for (int log_length = LOG_SLICE_NUM + 2; log_length <= LOG_SLICE_NUM + 6; log_length++) {
            int n = 1 << log_length;
            Fp *witness = new Fp[n];
            for (int i = 0; i < n; i++) witness[i] = Fp::from(rand() % MOD);

            PolyCommitProver pc;
            pc.prove(witness, log_length);

            bool ok = true;
            Hash256 rt = pc.l_tree.root();
            int pos = rand() % pc.l_enc.codeword_size;
            Hash256 zh; memset(&zh, 0, sizeof(Hash256));
            Hash256 lh = zh;
            for (int s = 0; s < SLICE_NUM; s += 2)
                lh = hash_fp2_pair(
                    pc.l_enc.l_eval[(size_t)s * pc.l_enc.codeword_size + pos],
                    pc.l_enc.l_eval[(size_t)(s+1) * pc.l_enc.codeword_size + pos], lh);
            auto proof = pc.l_tree.get_proof(pos);
            if (!MerkleTree::verify_proof(rt, lh, proof, pos, pc.l_tree.padded_size))
                ok = false;

            if (ok && pc.fri.num_rounds > 0) {
                int nxt = pc.fri.round_sizes[0];
                int fpos = rand() % (nxt / 2);
                Hash256 frt = pc.fri.round_trees[0].root();
                Hash256 flh = zh;
                for (int s = 0; s < SLICE_NUM; s++)
                    flh = hash_fp2_pair(
                        pc.fri.round_evals[0][(size_t)s * nxt + fpos],
                        pc.fri.round_evals[0][(size_t)s * nxt + fpos + nxt / 2], flh);
                auto fproof = pc.fri.round_trees[0].get_proof(fpos);
                if (!MerkleTree::verify_proof(frt, flh, fproof, fpos, pc.fri.round_trees[0].padded_size))
                    ok = false;
            }

            printf("PolyCommit log_length=%d fri_rounds=%d: %s\n",
                log_length, pc.fri.num_rounds, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
            delete[] witness;
            pc.cleanup();
        }
        printf("Overall: %s\n", all_ok ? "ALL PASS" : "SOME FAILED");
        fflush(stdout);
        _Exit(all_ok ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    if (argc > 1 && std::string(argv[1]) == "--verify-fri") {
        srand(42);
        bool all_ok = true;
        for (int log_length = LOG_SLICE_NUM + 2; log_length <= LOG_SLICE_NUM + 6; log_length++) {
            int n = 1 << log_length;
            Fp *witness = new Fp[n];
            for (int i = 0; i < n; i++) witness[i] = Fp::from(rand() % MOD);

            RSEncoder enc;
            enc.encode(witness, log_length);

            FRI fri;
            fri.commit_phase(enc.l_eval, enc.codeword_size, log_length);

            int expected_rounds = log_length - LOG_SLICE_NUM;
            bool ok = (fri.num_rounds == expected_rounds);
            if (ok) {
                int final_sz = fri.round_sizes[fri.num_rounds - 1];
                if (final_sz != (1 << RS_CODE_RATE)) ok = false;
            }
            for (int r = 0; r < fri.num_rounds && ok; r++) {
                Hash256 rt = fri.round_trees[r].root();
                Hash256 zh; memset(&zh, 0, sizeof(Hash256));
                int nxt = fri.round_sizes[r];
                int pos = rand() % (nxt / 2);
                Hash256 lh = zh;
                for (int s = 0; s < SLICE_NUM; s++)
                    lh = hash_fp2_pair(
                        fri.round_evals[r][(size_t)s * nxt + pos],
                        fri.round_evals[r][(size_t)s * nxt + pos + nxt / 2], lh);
                auto proof = fri.round_trees[r].get_proof(pos);
                if (!MerkleTree::verify_proof(rt, lh, proof, pos, fri.round_trees[r].padded_size))
                    ok = false;
            }
            printf("FRI log_length=%d rounds=%d final_sz=%d: %s\n",
                log_length, fri.num_rounds,
                fri.num_rounds > 0 ? fri.round_sizes[fri.num_rounds-1] : -1,
                ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
            delete[] witness;
            enc.cleanup();
            fri.cleanup();
        }
        printf("Overall: %s\n", all_ok ? "ALL PASS" : "SOME FAILED");
        fflush(stdout);
        _Exit(all_ok ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    if (argc > 1 && std::string(argv[1]) == "--verify-merkle") {
        srand(42);
        bool all_ok = true;
        for (int log_length = LOG_SLICE_NUM + 2; log_length <= LOG_SLICE_NUM + 6; log_length++) {
            int n = 1 << log_length;
            Fp *witness = new Fp[n];
            for (int i = 0; i < n; i++) witness[i] = Fp::from(rand() % MOD);

            RSEncoder enc;
            enc.encode(witness, log_length);

            MerkleTree mt;
            build_merkle_from_rs(enc, mt);
            Hash256 rt = mt.root();

            bool ok = true;
            for (int t = 0; t < 20; t++) {
                int pos = rand() % enc.codeword_size;
                Hash256 zero_h;
                memset(&zero_h, 0, sizeof(Hash256));
                Hash256 lh = zero_h;
                for (int s = 0; s < SLICE_NUM; s += 2)
                    lh = hash_fp2_pair(
                        enc.l_eval[(size_t)s * enc.codeword_size + pos],
                        enc.l_eval[(size_t)(s+1) * enc.codeword_size + pos], lh);
                auto proof = mt.get_proof(pos);
                if (!MerkleTree::verify_proof(rt, lh, proof, pos, mt.padded_size)) {
                    ok = false; break;
                }
            }
            printf("Merkle verify log_length=%d: %s\n", log_length, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
            delete[] witness;
            enc.cleanup();
            mt.cleanup();
        }
        printf("Overall: %s\n", all_ok ? "ALL PASS" : "SOME FAILED");
        fflush(stdout);
        _Exit(all_ok ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    if (argc > 1 && std::string(argv[1]) == "--verify-rs") {
        srand(42);
        bool all_ok = true;

        for (int log_n = 4; log_n <= 14; log_n++) {
            int n = 1 << log_n;
            Fp2 *a = new Fp2[n], *orig = new Fp2[n];
            for (int i = 0; i < n; i++) {
                a[i] = orig[i] = {Fp::from(rand() % MOD), Fp::from(rand() % MOD)};
            }
            fft(a, n, false);
            fft(a, n, true);
            bool ok = true;
            for (int i = 0; i < n; i++)
                if (!(a[i] == orig[i])) { ok = false; break; }
            printf("FFT roundtrip log_n=%d: %s\n", log_n, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
            delete[] a; delete[] orig;
        }

        for (int log_length = LOG_SLICE_NUM + 2; log_length <= LOG_SLICE_NUM + 8; log_length++) {
            int n = 1 << log_length;
            Fp *witness = new Fp[n];
            for (int i = 0; i < n; i++) witness[i] = Fp::from(rand() % MOD);

            RSEncoder enc;
            enc.encode(witness, log_length);

            int ss = enc.slice_size;
            Fp2 *coeffs = new Fp2[ss];
            for (int i = 0; i < ss; i++)
                coeffs[i] = {witness[i], Fp::zero()};
            fft(coeffs, ss, true);

            Fp2 root = get_root_of_unity(log_length - LOG_SLICE_NUM + RS_CODE_RATE);
            bool ok = true;
            for (int j = 0; j < std::min(8, enc.codeword_size); j++) {
                Fp2 pt = fp2_pow(root, j);
                Fp2 val = Fp2::zero();
                Fp2 pw = Fp2::one();
                for (int k = 0; k < ss; k++) {
                    val = val + coeffs[k] * pw;
                    pw = pw * pt;
                }
                if (!(val == enc.l_eval[j])) { ok = false; break; }
            }
            printf("RS encode log_length=%d: %s\n", log_length, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
            delete[] witness; delete[] coeffs;
            enc.cleanup();
        }

        printf("Overall: %s\n", all_ok ? "ALL PASS" : "SOME FAILED");
        fflush(stdout);
        _Exit(all_ok ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    if (argc > 1 && std::string(argv[1]) == "--verify-gkr") {
        srand(42);
        bool all_ok = true;
        for (int logn = 8; logn <= 16; logn++) {
            GKR g; g.gen(3, logn); g.alloc(logn); g.eval();
            bool ok = verify_gkr(g);
            all_ok &= ok;
            printf("logn=%d gen: %s\n", logn, ok ? "PASS" : "FAIL");
            g.cleanup();
        }
        for (int logn = 8; logn <= 16; logn++) {
            GKR g; g.gen_mixed(3, logn); g.alloc(logn); g.eval();
            bool ok = verify_gkr(g);
            all_ok &= ok;
            printf("logn=%d mixed: %s\n", logn, ok ? "PASS" : "FAIL");
            g.cleanup();
        }
        printf("Overall: %s\n", all_ok ? "ALL PASS" : "SOME FAILED");
        fflush(stdout);
        _Exit(all_ok ? EXIT_SUCCESS : EXIT_FAILURE);
    }

    srand(time(NULL));

    const auto sizes = benchmark_sizes(LOG_SLICE_NUM + 2, 22);
    if (sizes.empty()) {
        std::fprintf(stderr, "ORION_SIZES must contain sizes %d through 22\n",
                     LOG_SLICE_NUM + 2);
        return EXIT_FAILURE;
    }
    int trials = 3;
    for (int s : sizes) run_bench(s, trials);

    fflush(stdout);
    _Exit(0);
}
