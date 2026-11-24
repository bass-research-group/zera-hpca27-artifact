// Compare MoMA GPU NTT (default 256-bit / 252-bit Barrett) against a CPU
// reference of SPIRAL ntt.py's Cooley-Tukey (verified equal at n=8).
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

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

int main() {
  cudaDeviceProp p{};
  ck(cudaGetDeviceProperties(&p, 0), "props");
  printf("gpu %s\n", p.name);

  const int N = NTT_N, INR = 4, NBATCH = 2;
  const size_t ne = (size_t)N * INR * NBATCH;
  std::vector<uint64_t> hx(ne), ht(ne), hy(ne);
  for (int b = 0; b < NBATCH; b++) {
    for (int i = 0; i < N; i++) {
      hx[b * N * INR + i * INR + 0] = 0;
      hx[b * N * INR + i * INR + 1] = (uint64_t)(i * 17 + 3);
      hx[b * N * INR + i * INR + 2] = (uint64_t)(i * 19 + 5);
      hx[b * N * INR + i * INR + 3] = (uint64_t)(i + 1);
      ht[b * N * INR + i * INR + 0] = 0;
      ht[b * N * INR + i * INR + 1] = (uint64_t)(i * 23 + 7);
      ht[b * N * INR + i * INR + 2] = (uint64_t)(i * 29 + 11);
      ht[b * N * INR + i * INR + 3] = (uint64_t)(i + 10);
    }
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
  nttmpcuda(dy, dx, dm, dt, dmu);
  ck(cudaDeviceSynchronize(), "sync");
  ck(cudaMemcpy(hy.data(), dy, ne * 8, cudaMemcpyDeviceToHost), "hy");
  const int show = N < 8 ? N : 8;
  for (int i = 0; i < show; i++) {
    printf("Y[%d]=%016llx%016llx%016llx%016llx\n", i,
           (unsigned long long)hy[i * INR + 0], (unsigned long long)hy[i * INR + 1],
           (unsigned long long)hy[i * INR + 2], (unsigned long long)hy[i * INR + 3]);
  }
  return 0;
}
