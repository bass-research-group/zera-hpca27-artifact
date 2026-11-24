#ifndef __ZERA_CILK_H
#define __ZERA_CILK_H

#include "linear_gkr/prime_field.h"
#include <ctimer.h>
#include <cstring>

#ifdef DEFERRED_SYNC_ENABLED
#define sync_current_stream() __kitcuda_sync_current_stream()
#define tapir_deferred_sync [[tapir::deferred_sync]]
#else
#define sync_current_stream()
#define tapir_deferred_sync
#endif

#ifdef ZERA_ORION_GPU
#include "cilk.h"   // src/kernels/include: cilk_gpu_for -> [[tapir::target("cuda")]] cilk_for
#else
#define cilk_gpu_for cilk_for
#endif

static inline void atomic_component_add(unsigned long long *addr, unsigned long long val) {
    unsigned long long old_val = *addr;
    for (;;) {
        unsigned long long new_val = old_val + val;
        if (new_val >= prime_field::mod) new_val -= prime_field::mod;
        unsigned long long prev = __sync_val_compare_and_swap(addr, old_val, new_val);
        if (prev == old_val) return;
        old_val = prev;
    }
}

static inline void atomic_fp_add(prime_field::field_element *dst, const prime_field::field_element &val) {
    atomic_component_add(&dst->real, val.real);
    atomic_component_add(&dst->img, val.img);
}

static inline void zero_fe(void *view) {
    auto *fe = reinterpret_cast<prime_field::field_element*>(view);
    fe->real = 0;
    fe->img = 0;
}
static inline void add_fe(void *left, void *right) {
    auto *l = reinterpret_cast<prime_field::field_element*>(left);
    auto *r = reinterpret_cast<prime_field::field_element*>(right);
    *l = *l + *r;
}
using FEReducer = prime_field::field_element cilk_reducer(zero_fe, add_fe);

enum TimeCat { TC_MAP_REDUCE, TC_MAP, TC_MERKLE, TC_NTT, TC_OTHER, TC_COUNT };
extern double g_cat_ms[TC_COUNT];

static inline void cat_reset() { memset(g_cat_ms, 0, sizeof(g_cat_ms)); }
static inline void cat_accum(int cat, ctimer_t &ct) {
    ctimer_stop(&ct); ctimer_measure(&ct);
    g_cat_ms[cat] += timespec_nsec(ct.elapsed) / 1e6;
}

#endif
