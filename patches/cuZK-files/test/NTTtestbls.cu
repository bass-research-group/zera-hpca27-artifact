// Host-driven cuZK libfqfft (ppFFT_host) on BLS12-381 Fr.
// Batch = B independent length-2^log_n FFTs, data on device, warmup excluded.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "../depends/libstl-cuda/memory.cuh"
#include "../depends/libstl-cuda/vector.cuh"
#include "../depends/libstl-cuda/utility.cuh"

#include "../depends/libff-cuda/fields/bigint_host.cuh"
#include "../depends/libff-cuda/fields/fp_host.cuh"
#include "../depends/libff-cuda/curves/bls12_381/bls12_381_init_host.cuh"
#include "../depends/libff-cuda/curves/bls12_381/bls12_381_pp_host.cuh"
#include "../depends/libff-cuda/curves/bls12_381/bls12_381_init.cuh"
#include "../depends/libff-cuda/curves/bls12_381/bls12_381_pp.cuh"

#include "../depends/libfqfft-cuda/libfqfft/evaluation_domain/domains/basic_radix2_domain.cuh"

using namespace libff;
using namespace libfqfft;

struct instance_params {
  bls12_381_Fr instance;
};

__global__ void init_params() {
  gmp_init_allocator_();
  bls12_381_pp::init_public_params();
}

__global__ void instance_init(instance_params *ip) {
  ip->instance = bls12_381_Fr(&bls12_381_fp_params_r);
}

int main(int argc, char **argv) {
  const int log_n = argc >= 2 ? atoi(argv[1]) : 18;
  const int batch = argc >= 3 ? atoi(argv[2]) : 16;
  const int trials = argc >= 4 ? atoi(argv[3]) : 20;
  const size_t n = (size_t)1 << log_n;
  const size_t num = 512ull * 32ull; // same launch width as cuZK MSM host path

  fprintf(stderr, "[cuzk-ntt] BLS12-381 Fr  n=2^%d=%zu  batch=%d  trials=%d\n",
          log_n, n, batch, trials);

  cudaSetDevice(0);
  bls12_381_pp_host::init_public_params();

  void *pool = nullptr;
  const size_t init_size = 1024ull * 1024 * 1024 * 8;
  if (cudaMalloc(&pool, init_size) != cudaSuccess) {
    printf("device malloc error\n");
    return 1;
  }
  libstl::initAllocator(pool, init_size);
  init_params<<<1, 1>>>();
  cudaDeviceSynchronize();

  instance_params *ip = nullptr;
  cudaMalloc((void **)&ip, sizeof(instance_params));
  instance_init<<<1, 1>>>(ip);
  cudaDeviceSynchronize();

  libstl::vector<bls12_381_Fr> *vf = nullptr;
  cudaMalloc((void **)&vf, sizeof(*vf));
  libstl::launch<<<1, 1>>>([=] __device__() { new ((void *)vf) libstl::vector<bls12_381_Fr>(); });
  cudaStreamSynchronize(0);
  vf->presize_host(n, 512, 32);

  basic_radix2_domain<bls12_381_Fr> *domain = nullptr;
  cudaMalloc((void **)&domain, sizeof(*domain));
  libstl::launch<<<1, 1>>>([=] __device__() {
    new ((void *)domain) basic_radix2_domain<bls12_381_Fr>(n, &ip->instance);
  });
  cudaStreamSynchronize(0);

  libstl::launch<<<512, 32>>>([=] __device__() {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tnum = blockDim.x * gridDim.x;
    bls12_381_Fr f = ip->instance.random_element();
    f ^= idx;
    while (idx < n) {
      (*vf)[idx] = f;
      f = f + f;
      idx += tnum;
    }
  });
  cudaStreamSynchronize(0);

  size_t lockMem;
  libstl::lock_host(lockMem);

  auto launch_batch = [&] {
    for (int b = 0; b < batch; b++)
      domain->ppFFT_host(*vf, num);
  };

  for (int i = 0; i < 3; i++) {
    launch_batch();
    cudaDeviceSynchronize();
  }

  cudaEvent_t t0, t1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  cudaEventRecord(t0, 0);
  cudaEventSynchronize(t0);
  for (int i = 0; i < trials; i++) {
    launch_batch();
    cudaDeviceSynchronize();
  }
  cudaEventRecord(t1, 0);
  cudaEventSynchronize(t1);
  float ms_all = 0;
  cudaEventElapsedTime(&ms_all, t0, t1);
  const double ms = ms_all / trials;
  printf("cuzk,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);
  fflush(stdout);

  libstl::resetlock_host(lockMem);
  return 0;
}
