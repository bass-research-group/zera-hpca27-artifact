#if __has_include(<zera.h>)
#include <zera.h>
#endif

extern "C" {
void *__kitcuda_mem_host_prefetch(const void *ptr, void *stream);

void __kitcuda_sync_current_stream();
}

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

#if __has_include(<zera.h>)
#define cilk_gpu_for [[zera::target("gpu"), zera::grain_size(1)]] parallel_for
#else
#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for
#endif
