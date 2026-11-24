// Run MoMA's generated n=8 GPU NTT (256-bit limbs, 252-bit default p) and
// print packed outputs so we can match against SPIRAL ntt.py.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

typedef unsigned __int128 uint128_t;
#include "../third_party/MoMA/cuda/cuda-test/ntt.cu"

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
  int ndev = 0;
  ck(cudaGetDeviceCount(&ndev), "count");
  if (ndev < 1) {
    fprintf(stderr, "no GPU\n");
    return 1;
  }
  cudaDeviceProp p{};
  ck(cudaGetDeviceProperties(&p, 0), "props");
  printf("gpu,%s,cc%d.%d\n", p.name, p.major, p.minor);

  const int N = 8, INR = 4, NBATCH = 2;
  const int ne = N * INR * NBATCH;
  uint64_t hx[ne], ht[ne], hy[ne];
  for (int b = 0; b < NBATCH; b++) {
    for (int i = 0; i < N; i++) {
      uint64_t v = (uint64_t)(i + 1);
      hx[b * N * INR + i * INR + 0] = 0;
      hx[b * N * INR + i * INR + 1] = 0;
      hx[b * N * INR + i * INR + 2] = 0;
      hx[b * N * INR + i * INR + 3] = v;
      uint64_t t = (uint64_t)(i + 10);
      ht[b * N * INR + i * INR + 0] = 0;
      ht[b * N * INR + i * INR + 1] = 0;
      ht[b * N * INR + i * INR + 2] = 0;
      ht[b * N * INR + i * INR + 3] = t;
    }
  }
  uint64_t *dx, *dy, *dt, *dm, *dmu;
  ck(cudaMalloc(&dx, ne * 8), "x");
  ck(cudaMalloc(&dy, ne * 8), "y");
  ck(cudaMalloc(&dt, ne * 8), "t");
  ck(cudaMalloc(&dm, 4 * 8), "m");
  ck(cudaMalloc(&dmu, 4 * 8), "mu");
  ck(cudaMemcpy(dx, hx, ne * 8, cudaMemcpyHostToDevice), "hx");
  ck(cudaMemcpy(dt, ht, ne * 8, cudaMemcpyHostToDevice), "ht");
  ck(cudaMemcpy(dm, HMOD, 32, cudaMemcpyHostToDevice), "hm");
  ck(cudaMemcpy(dmu, HMU, 32, cudaMemcpyHostToDevice), "hmu");
  nttmpcuda(dy, dx, dm, dt, dmu);
  ck(cudaDeviceSynchronize(), "sync");
  ck(cudaMemcpy(hy, dy, ne * 8, cudaMemcpyDeviceToHost), "hy");
  for (int i = 0; i < N; i++) {
    printf("Y[%d]=%016llx%016llx%016llx%016llx\n", i,
           (unsigned long long)hy[i * INR + 0],
           (unsigned long long)hy[i * INR + 1],
           (unsigned long long)hy[i * INR + 2],
           (unsigned long long)hy[i * INR + 3]);
  }
  return 0;
}
