// Host stand-ins for the Kitsune managed-memory calls used by the MSM sources (CPU build).
#include <cstdlib>
extern "C" {
void *__kitcuda_mem_host_prefetch(const void *ptr, void *) { return const_cast<void *>(ptr); }
void *__kitcuda_mem_alloc_managed(size_t n) {
  if (n == 0)
    n = 1;
  void *p = aligned_alloc(64, (n + 63) & ~size_t(63));
  return p ? p : malloc(n);
}
void __kitcuda_mem_free(void *ptr) { free(ptr); }
}
