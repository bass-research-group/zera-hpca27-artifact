#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
static __device__ __forceinline__ cudaError_t cuzk_sm90_sync_noop() { return cudaSuccess; }
#define cudaDeviceSynchronize() cuzk_sm90_sync_noop()
#endif
