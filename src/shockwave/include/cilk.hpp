// Stub for opencilk primitives
#pragma once

#include <utility>

#if defined(CILK_ENABLED) && !defined(CLANGD) && !defined(__CUDACC__)
#include <cilk/cilk.h>
#include <cilk/cilkscale.h>
// ZERA_CPU_ONLY (artifact): Kitsune lowering and runtime, but GPU loops stay on
// the CPU -- the Zera-CPU configuration (BUILD_WITH_KITSUNE_GPU=OFF in July).
#if defined(KITSUNE_ENABLED) && !defined(ZERA_CPU_ONLY)
#if __has_include(<zera.h>)
#include <zera.h>
#define cilk_gpu_for [[zera::target("gpu"), zera::grain_size(1)]] parallel_for
#else
#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for
#endif
// #define cilk_gpu_for cilk_for
#else
#define cilk_gpu_for cilk_for
#endif
#else
#include <cstdint>
#define cilk_for for
#define cilk_gpu_for for
#define cilk_spawn
#define cilk_sync
#define cilk_scope
#define cilk_reducer(zero_fn, add_fn)

struct wsp_t {
    uint64_t work;
    uint64_t span;
    uint64_t bspan;
};

static inline auto wsp_getworkspan() -> wsp_t {
    return {.work = 0, .span = 0, .bspan = 0};
}
static inline auto wsp_sub(wsp_t a, wsp_t b) -> wsp_t {
    return {.work = a.work - b.work,
            .span = a.span - b.span,
            .bspan = a.bspan - b.bspan};
}
static inline void wsp_dump(wsp_t, const char *) {}
#endif

struct Workspan {
    const char *name;
    wsp_t start;
    Workspan(const char *name) : name(name), start(wsp_getworkspan()) {}
    Workspan(const Workspan &) = delete;
    Workspan(Workspan &&) = delete;
    auto operator=(const Workspan &) = delete;
    auto operator=(Workspan &&) = delete;
    ~Workspan() { wsp_dump(wsp_sub(wsp_getworkspan(), start), name); }
};

template <typename F> auto wsp_analyze(const char *name, F &&thunk) {
    Workspan ws(name);
    if constexpr (std::is_same_v<std::invoke_result_t<F>, void>) {
        std::forward<F>(thunk)();
    } else {
        return std::forward<F>(thunk)();
    }
}

#ifdef KITSUNE_ENABLED
extern "C" {
void *__kitcuda_mem_host_prefetch(const void *ptr, void *stream);

void __kitcuda_sync_current_stream();
}

#define prefetch_to_host(val)                                                  \
    __kitcuda_mem_host_prefetch(reinterpret_cast<const void *>(val), nullptr)
#ifdef DEFERRED_SYNC_ENABLED
#define sync_current_stream() __kitcuda_sync_current_stream()
#if __has_include(<zera.h>)
#define tapir_deferred_sync [[zera::deferred_sync]]
#else
#define tapir_deferred_sync [[tapir::deferred_sync]]
#endif
#else
#define sync_current_stream()
#define tapir_deferred_sync
#endif
#else
#define prefetch_to_host(val)
#define sync_current_stream()
#define tapir_deferred_sync
#endif