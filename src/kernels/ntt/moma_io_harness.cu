#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "ctimer.h"

#ifndef N
#error "define N"
#endif
#ifndef NBATCH
#define NBATCH 2
#endif
#ifndef INR
#define INR 4
#endif

typedef unsigned __int128 uint128_t;
void nttmpcuda(uint64_t *Y, uint64_t *X, uint64_t *modulus, uint64_t *twiddles, uint64_t *mu);

static const uint64_t HMOD[4] = {1119584142725373099ull, 17437661732209204557ull,
                                 11699887188515191472ull, 110284433727701733ull};
static const uint64_t HMU[4] = {9498012306956848941ull, 2990247830844199288ull,
                                4314885762678104894ull, 15397401887660510208ull};

static void ck(cudaError_t e, const char *w) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
    std::exit(1);
  }
}

static bool read_u64(const char *path, uint64_t *d, size_t n) {
  FILE *f = fopen(path, "rb");
  if (!f) return false;
  const bool ok = fread(d, 8, n, f) == n;
  fclose(f);
  return ok;
}

int main(int argc, char **argv) {
  cudaDeviceProp p{};
  ck(cudaGetDeviceProperties(&p, 0), "props");
  printf("gpu,%s\n", p.name);

  const char *xpath = argc > 1 ? argv[1] : "x.bin";
  const char *tpath = argc > 2 ? argv[2] : "tw.bin";
  const char *ypath = argc > 3 ? argv[3] : "y_moma.bin";
  const int trials = argc > 4 ? atoi(argv[4]) : 20;

  const size_t ne = (size_t)N * INR * (size_t)NBATCH;
  std::vector<uint64_t> hx(ne), ht(ne), hy(ne);
  if (!read_u64(xpath, hx.data(), ne) || !read_u64(tpath, ht.data(), ne)) {
    fprintf(stderr, "failed to read inputs\n");
    return 1;
  }

  uint64_t *dx, *dy, *dt, *dm, *dmu;
  ck(cudaMalloc(&dx, ne * 8), "x");
  ck(cudaMalloc(&dy, ne * 8), "y");
  ck(cudaMalloc(&dt, ne * 8), "t");
  ck(cudaMalloc(&dm, 32), "m");
  ck(cudaMalloc(&dmu, 32), "mu");
  ck(cudaMemcpy(dx, hx.data(), ne * 8, cudaMemcpyHostToDevice), "hx");
  ck(cudaMemcpy(dt, ht.data(), ne * 8, cudaMemcpyHostToDevice), "ht");
  ck(cudaMemcpy(dm, HMOD, 32, cudaMemcpyHostToDevice), "hm");
  ck(cudaMemcpy(dmu, HMU, 32, cudaMemcpyHostToDevice), "hmu");

  auto launch = [&] { nttmpcuda(dy, dx, dm, dt, dmu); };
  for (int i = 0; i < 5; i++)
    launch();
  ck(cudaDeviceSynchronize(), "warmup");

  cudaEvent_t ev0, ev1;
  ck(cudaEventCreate(&ev0), "ev0");
  ck(cudaEventCreate(&ev1), "ev1");
  ck(cudaEventRecord(ev0), "rec0");
  for (int i = 0; i < trials; i++)
    launch();
  ck(cudaEventRecord(ev1), "rec1");
  ck(cudaEventSynchronize(ev1), "timed");
  float gpu_ms = 0;
  ck(cudaEventElapsedTime(&gpu_ms, ev0, ev1), "elapsed");
  const double ms = (double)gpu_ms / trials;
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  const int log_n = 31 - __builtin_clz(N);
  printf("moma,%d,%d,%.6f,%.6f\n", log_n, NBATCH, ms, ms / NBATCH);

  ck(cudaMemcpy(hy.data(), dy, ne * 8, cudaMemcpyDeviceToHost), "hy");
  FILE *f = fopen(ypath, "wb");
  if (!f || fwrite(hy.data(), 8, ne, f) != ne) {
    fprintf(stderr, "failed to write %s\n", ypath);
    return 1;
  }
  fclose(f);
  return 0;
}
