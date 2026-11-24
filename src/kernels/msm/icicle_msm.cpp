#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <ctimer.h>

#include "icicle/runtime.h"
#include "icicle/msm.h"
#include "icicle/curves/params/bls12_377.h"
using namespace bls12_377;

void run_benchmark(int msm_size, int trials) {
  std::cout << "\n=== ICICLE CUDA msm, size=" << msm_size << " ===" << std::endl;

  auto scalars = std::make_unique<scalar_t[]>(msm_size);
  auto proj_tmp = std::make_unique<projective_t[]>(msm_size);
  auto points = std::make_unique<affine_t[]>(msm_size);
  scalar_t::rand_host_many(scalars.get(), msm_size);
  projective_t::rand_host_many(proj_tmp.get(), msm_size);
  for (int i = 0; i < msm_size; i++)
    points[i] = proj_tmp[i].to_affine();

  auto config = default_msm_config();
  config.batch_size = 1;
  config.are_results_on_device = true;
  config.are_scalars_on_device = true;
  config.are_points_on_device = true;

  scalar_t *scalars_d;
  affine_t *points_d;
  projective_t *result_d;
  icicle_malloc((void **)&scalars_d, sizeof(scalar_t) * msm_size);
  icicle_malloc((void **)&points_d, sizeof(affine_t) * msm_size);
  icicle_malloc((void **)&result_d, sizeof(projective_t));
  icicle_copy(scalars_d, scalars.get(), sizeof(scalar_t) * msm_size);
  icicle_copy(points_d, points.get(), sizeof(affine_t) * msm_size);

  for (int i = 0; i < 3; i++)
    msm(scalars_d, points_d, msm_size, config, result_d);

  ctimer_t t;
  ctimer_start(&t);
  for (int i = 0; i < trials; i++)
    msm(scalars_d, points_d, msm_size, config, result_d);
  ctimer_stop(&t);
  ctimer_measure(&t);

  long ns = timespec_nsec(t.elapsed);
  double ms = ns / 1000000.0 / trials;

  projective_t result;
  icicle_copy(&result, result_d, sizeof(projective_t));
  std::cout << "avg time: " << ms << " ms" << std::endl;
  printf("icicle,%d,1,%.6f,%.6f\n", 31 - __builtin_clz(msm_size), ms, ms);

  icicle_free(scalars_d);
  icicle_free(points_d);
  icicle_free(result_d);
}

int main(int argc, char **argv) {
  icicle_load_backend_from_env_or_default();
  Device device_gpu = {"CUDA", 0};
  if (icicle_is_device_available("CUDA") != eIcicleError::SUCCESS) {
    std::cerr << "CUDA not available\n";
    return 1;
  }
  if (icicle_set_device(device_gpu) != eIcicleError::SUCCESS) {
    std::cerr << "failed to set CUDA device (license?)\n";
    return 1;
  }
  std::cout << "device CUDA:0" << std::endl;

  int trials = argc > 1 ? atoi(argv[1]) : 3;
  const int logs[] = {18, 19, 20, 21};
  for (int lg : logs)
    run_benchmark(1 << lg, trials);
  return 0;
}
