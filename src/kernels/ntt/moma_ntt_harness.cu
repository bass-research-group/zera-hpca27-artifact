// Timing harness for SPIRAL-generated MoMA NTT kernels (Barrett, 256-bit storage).
// The included kernel file must define nttmpcuda().
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "ctimer.h"

#ifndef N
#error "define N"
#endif
#ifndef NBATCH
#error "define NBATCH"
#endif
#ifndef INR
#define INR 4
#endif

typedef unsigned __int128 uint128_t;

void nttmpcuda(uint64_t *Y, uint64_t *X, uint64_t *modulus, uint64_t *twiddles, uint64_t *mu);

static void ck(cudaError_t e, const char *what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

int main() {
  const size_t ne = (size_t)N * INR * (size_t)NBATCH;
  const int trials = 20;

  // MoMA 252-bit p and Barrett mu, stored high-word-first as in mxpntt.cu.
  uint64_t hmod[4] = {1119584142725373099ull, 17437661732209204557ull,
                      11699887188515191472ull, 110284433727701733ull};
  uint64_t hmu[4] = {9498012306956848941ull, 2990247830844199288ull,
                     4314885762678104894ull, 15397401887660510208ull};

  std::vector<uint64_t> hx(ne), ht(ne);
  for (size_t i = 0; i < ne; i++) {
    hx[i] = (uint64_t)rand() * 6364136223846793005ull + 1;
    ht[i] = (uint64_t)rand() * 1442695040888963407ull + 1;
  }

  uint64_t *d_x = nullptr, *d_y = nullptr, *d_t = nullptr, *d_mod = nullptr, *d_mu = nullptr;
  ck(cudaMalloc(&d_x, ne * sizeof(uint64_t)), "malloc x");
  ck(cudaMalloc(&d_y, ne * sizeof(uint64_t)), "malloc y");
  ck(cudaMalloc(&d_t, ne * sizeof(uint64_t)), "malloc twd");
  ck(cudaMalloc(&d_mod, 4 * sizeof(uint64_t)), "malloc mod");
  ck(cudaMalloc(&d_mu, 4 * sizeof(uint64_t)), "malloc mu");
  ck(cudaMemcpy(d_x, hx.data(), ne * sizeof(uint64_t), cudaMemcpyHostToDevice), "HtoD x");
  ck(cudaMemcpy(d_t, ht.data(), ne * sizeof(uint64_t), cudaMemcpyHostToDevice), "HtoD t");
  ck(cudaMemcpy(d_mod, hmod, 4 * sizeof(uint64_t), cudaMemcpyHostToDevice), "HtoD mod");
  ck(cudaMemcpy(d_mu, hmu, 4 * sizeof(uint64_t), cudaMemcpyHostToDevice), "HtoD mu");

  auto launch = [&] { nttmpcuda(d_y, d_x, d_mod, d_t, d_mu); };
  for (int i = 0; i < 5; i++)
    launch();
  ck(cudaDeviceSynchronize(), "warmup sync");

  ctimer_t t;
  ctimer_start(&t);
  for (int i = 0; i < trials; i++)
    launch();
  ck(cudaDeviceSynchronize(), "timed sync");
  ctimer_stop(&t);
  ctimer_measure(&t);

  const int log_n = 31 - __builtin_clz(N);
  const double ms = (timespec_nsec(t.elapsed) / 1e6) / trials;
  printf("moma,%d,%d,%.6f,%.6f\n", log_n, NBATCH, ms, ms / NBATCH);
  fflush(stdout);
  return 0;
}
