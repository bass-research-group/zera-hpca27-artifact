// ICICLE batched Goldilocks NTT (device buffers, warmup excluded).
#include "icicle/fields/stark_fields/goldilocks.h"
#include "icicle/backend/ntt_config.h"
#include "icicle/ntt.h"
#include "icicle/runtime.h"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <ctimer.h>

using namespace goldilocks;

static void run_benchmark(int log_ntt_size, int batch_size, int trials) {
  const long long ntt_size = 1LL << log_ntt_size;
  auto inputs = std::make_unique<scalar_t[]>(ntt_size * batch_size);
  scalar_t::rand_host_many(inputs.get(), ntt_size * batch_size);

  scalar_t basic_root = scalar_t::omega(log_ntt_size);
  auto ntt_init_domain_cfg = default_ntt_init_domain_config();
  ConfigExtension backend_cfg_ext;
  backend_cfg_ext.set(CudaBackendConfig::CUDA_NTT_FAST_TWIDDLES_MODE, true);
  ntt_init_domain_cfg.ext = &backend_cfg_ext;
  ntt_init_domain(basic_root, ntt_init_domain_cfg);

  NTTConfig<scalar_t> config = default_ntt_config<scalar_t>();
  config.ordering = Ordering::kNR;
  config.are_inputs_on_device = true;
  config.are_outputs_on_device = true;
  config.batch_size = batch_size;

  scalar_t *inputs_d = nullptr, *outputs_d = nullptr;
  icicle_malloc((void **)&inputs_d, sizeof(scalar_t) * ntt_size * batch_size);
  icicle_malloc((void **)&outputs_d, sizeof(scalar_t) * ntt_size * batch_size);
  icicle_copy(inputs_d, inputs.get(), sizeof(scalar_t) * ntt_size * batch_size);

  for (int i = 0; i < 5; i++)
    ntt(inputs_d, (int)ntt_size, NTTDir::kForward, config, outputs_d);

  ctimer_t t;
  ctimer_start(&t);
  for (int i = 0; i < trials; i++)
    ntt(inputs_d, (int)ntt_size, NTTDir::kForward, config, outputs_d);
  ctimer_stop(&t);
  ctimer_measure(&t);

  const double ms = (timespec_nsec(t.elapsed) / 1e6) / trials;
  printf("icicle,%d,%d,%.6f,%.6f\n", log_ntt_size, batch_size, ms, ms / batch_size);
  fflush(stdout);

  icicle_free(inputs_d);
  icicle_free(outputs_d);
  ntt_release_domain<scalar_t>();
}

int main(int argc, char **argv) {
  fprintf(stderr, "field=Goldilocks ICICLE\n");
  icicle_load_backend_from_env_or_default();
  Device device_gpu = {"CUDA", 0};
  if (icicle_set_device(device_gpu) != eIcicleError::SUCCESS) {
    fprintf(stderr, "CUDA device unavailable\n");
    return 1;
  }
  int lg = argc >= 2 ? atoi(argv[1]) : 18;
  int bt = argc >= 3 ? atoi(argv[2]) : 16;
  int tr = argc >= 4 ? atoi(argv[3]) : 20;
  printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
  run_benchmark(lg, bt, tr);
  return 0;
}
