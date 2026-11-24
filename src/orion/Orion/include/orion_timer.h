#ifndef __ORION_TIMER_H
#define __ORION_TIMER_H

#include <chrono>
#include <cstring>
#include <cstdio>

enum TimeCat { TC_MAP_REDUCE, TC_MAP, TC_MERKLE, TC_NTT, TC_OTHER, TC_COUNT };

extern double g_cat_ms[TC_COUNT];
extern bool g_prover_active;

static inline void cat_reset() { memset(g_cat_ms, 0, sizeof(g_cat_ms)); }

using _ot_clock = std::chrono::high_resolution_clock;
using _ot_tp    = std::chrono::high_resolution_clock::time_point;

static inline _ot_tp ot_now() { return _ot_clock::now(); }

static inline double ot_elapsed_ms(_ot_tp start, _ot_tp end) {
    return std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count() * 1000.0;
}

static inline void ot_accum(int cat, _ot_tp start, _ot_tp end) {
    if (g_prover_active)
        g_cat_ms[cat] += ot_elapsed_ms(start, end);
}

struct ProverGuard {
    ProverGuard() { g_prover_active = true; }
    ~ProverGuard() { g_prover_active = false; }
};

static inline void cat_print() {
    double total = 0;
    const char* names[] = {"map/zip-reduce", "map/zip (no reduce)", "Merkle tree", "NTT", "Other"};
    for (int i = 0; i < TC_COUNT; i++) total += g_cat_ms[i];
    printf("\n--- Execution Time Breakdown ---\n");
    for (int i = 0; i < TC_COUNT; i++) {
        printf("  %-22s %8.2f ms  (%5.1f%%)\n", names[i], g_cat_ms[i],
               total > 0 ? g_cat_ms[i] / total * 100.0 : 0.0);
    }
    printf("  %-22s %8.2f ms\n", "Total instrumented", total);
}

#endif
