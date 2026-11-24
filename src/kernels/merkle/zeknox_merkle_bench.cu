#include "merkle/merkle.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

static void ck(cudaError_t e, const char *w) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
    std::exit(1);
  }
}

static void print_root(const uint64_t cap[4]) {
  printf("root: ");
  const auto *b = reinterpret_cast<const uint8_t *>(cap);
  for (int i = 0; i < 32; i++)
    printf("%02x", b[i]);
  printf("\n");
}

// cap_height = 0 (one tree). Blake3 uses 128 BLS12-381 scalars/leaf = 512 u64s.
static void run_one(uint64_t n_leaves, int trials, int hash_type, uint64_t leaf_size,
                    const char *hash_name) {
  const uint64_t cap_h = 0;
  const uint64_t n_caps = 1ull << cap_h;
  const uint64_t n_digests = 2 * (n_leaves - n_caps);

  std::vector<uint64_t> leaves(n_leaves * leaf_size);
  for (size_t i = 0; i < leaves.size(); i++)
    leaves[i] = 0x9E3779B97F4A7C15ull * (i + 1);

  uint64_t *d_leaves = nullptr, *d_digests = nullptr, *d_caps = nullptr;
  ck(cudaMalloc(&d_leaves, leaves.size() * 8), "leaves");
  ck(cudaMalloc(&d_digests, n_digests * HASH_SIZE_U64 * 8), "digests");
  ck(cudaMalloc(&d_caps, n_caps * HASH_SIZE_U64 * 8), "caps");
  ck(cudaMemcpy(d_leaves, leaves.data(), leaves.size() * 8, cudaMemcpyHostToDevice), "H2D");

  auto launch = [&] {
    fill_digests_buf_linear_gpu_with_gpu_ptr(
        d_digests, d_caps, d_leaves, n_digests, n_caps, n_leaves, leaf_size,
        cap_h, (uint64_t)hash_type, 0);
  };

  for (int i = 0; i < 3; i++)
    launch();
  ck(cudaDeviceSynchronize(), "warmup");

  cudaEvent_t a, b;
  ck(cudaEventCreate(&a), "ev0");
  ck(cudaEventCreate(&b), "ev1");
  ck(cudaEventRecord(a), "rec0");
  for (int i = 0; i < trials; i++)
    launch();
  ck(cudaEventRecord(b), "rec1");
  ck(cudaEventSynchronize(b), "sync");
  float ms = 0;
  ck(cudaEventElapsedTime(&ms, a, b), "elapsed");

  uint64_t cap[4] = {};
  ck(cudaMemcpy(cap, d_caps, 32, cudaMemcpyDeviceToHost), "D2H cap");
  printf("zeknox,%s,%llu,%.6f,", hash_name, (unsigned long long)n_leaves, ms / trials);
  print_root(cap);

  cudaEventDestroy(a);
  cudaEventDestroy(b);
  cudaFree(d_leaves);
  cudaFree(d_digests);
  cudaFree(d_caps);
}

int main() {
  cudaDeviceProp p{};
  ck(cudaGetDeviceProperties(&p, 0), "props");
  printf("gpu,%s\n", p.name);

  const uint64_t sizes[] = {1ull << 18, 1ull << 19, 1ull << 20, 1ull << 21};
  const int trials = 3;
  for (uint64_t n : sizes)
    run_one(n, trials, HashBlake3, 512, "blake3");
  return 0;
}
