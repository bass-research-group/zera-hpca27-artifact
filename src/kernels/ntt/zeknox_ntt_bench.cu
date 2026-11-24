// Zeknox batched Goldilocks NTT (device data, warmup + cuda sync).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <ctimer.h>
#include "lib.h"
#include "ntt/ntt.h"

static void ck(cudaError_t e, const char *w) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
    std::exit(1);
  }
}

static void run(int log_n, int batch, int trials) {
  const size_t n = (size_t)1 << log_n;
  const size_t nelems = n * (size_t)batch;
  std::vector<uint64_t> host(nelems);
  for (size_t i = 0; i < nelems; i++)
    host[i] = (0x9e3779b97f4a7c15ull * (i + 1)) % 0xffffffff00000001ull;

  uint64_t *d = nullptr;
  ck(cudaMalloc(&d, nelems * sizeof(uint64_t)), "cudaMalloc");
  ck(cudaMemcpy(d, host.data(), nelems * sizeof(uint64_t), cudaMemcpyHostToDevice),
     "HtoD");

  RustError err = init_twiddle_factors(0, (size_t)log_n);
  if (err.code) {
    fprintf(stderr, "init_twiddle_factors: %s\n", err.message ? err.message : "");
    std::exit(1);
  }

  NTT_Config cfg{};
  cfg.batches = (uint32_t)batch;
  cfg.order = NR;
  cfg.ntt_type = standard;
  cfg.extension_rate_bits = 0;
  cfg.are_inputs_on_device = true;
  cfg.are_outputs_on_device = true;
  cfg.with_coset = false;
  cfg.is_multi_gpu = false;
  cfg.salt_size = 0;

  auto launch = [&] {
    RustError e = compute_batched_ntt(0, d, (uint32_t)log_n, forward, cfg);
    if (e.code) {
      fprintf(stderr, "ntt: %s\n", e.message ? e.message : "");
      std::exit(1);
    }
  };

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

  const double ms = (timespec_nsec(t.elapsed) / 1e6) / trials;
  printf("zeknox,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);
  fflush(stdout);
  cudaFree(d);
}

int main(int argc, char **argv) {
  fprintf(stderr, "field=Goldilocks zeknox GPU NTT\n");
  init_cuda();
  const int lg = argc >= 2 ? atoi(argv[1]) : 18;
  const int bt = argc >= 3 ? atoi(argv[2]) : 16;
  const int tr = argc >= 4 ? atoi(argv[3]) : 20;
  printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
  run(lg, bt, tr);
  return 0;
}
