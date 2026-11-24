// ICICLE batched-NTT benchmark for comparison against Zera.
//
// Icicle has no separate batch_ntt() entry point: batching is the same
// ntt() frontend with NTTConfig::batch_size > 1 (see icicle/ntt.h and
// examples/c++/ntt/example.cpp). This harness:
//   1. Sets config.batch_size and passes the single-transform length as `size`
//   2. Issues ONE ntt() call per trial over the full batch buffer
//   3. Optionally verifies every batch lane against a batch_size=1 ntt()

#include "icicle/curves/params/bls12_381.h"
#include "icicle/backend/ntt_config.h"
#include "icicle/ntt.h"
#include "icicle/errors.h"
#include <iostream>
#include <memory>
#include <ctimer.h>
#include <cstdlib>
#include <cstring>

using namespace bls12_381;

// Prove the batched call actually transforms every lane: compare each slice of
// a batch_size=B ntt() against an independent batch_size=1 ntt() on that slice.
static bool verify_batched_matches_singles(int log_ntt_size, int batch_size) {
    const long long ntt_size = 1LL << log_ntt_size;
    auto host_in  = std::make_unique<scalar_t[]>(ntt_size * batch_size);
    auto host_bat = std::make_unique<scalar_t[]>(ntt_size * batch_size);
    auto host_one = std::make_unique<scalar_t[]>(ntt_size);
    scalar_t::rand_host_many(host_in.get(), ntt_size * batch_size);

    scalar_t *in_d = nullptr, *out_d = nullptr, *one_in_d = nullptr, *one_out_d = nullptr;
    ICICLE_CHECK(icicle_malloc((void**)&in_d, sizeof(scalar_t) * ntt_size * batch_size));
    ICICLE_CHECK(icicle_malloc((void**)&out_d, sizeof(scalar_t) * ntt_size * batch_size));
    ICICLE_CHECK(icicle_malloc((void**)&one_in_d, sizeof(scalar_t) * ntt_size));
    ICICLE_CHECK(icicle_malloc((void**)&one_out_d, sizeof(scalar_t) * ntt_size));
    ICICLE_CHECK(icicle_copy(in_d, host_in.get(), sizeof(scalar_t) * ntt_size * batch_size));

    NTTConfig<scalar_t> cfg_batch = default_ntt_config<scalar_t>();
    cfg_batch.ordering = Ordering::kNR;
    cfg_batch.are_inputs_on_device = true;
    cfg_batch.are_outputs_on_device = true;
    cfg_batch.batch_size = batch_size; // <-- batched NTT
    cfg_batch.columns_batch = false;   // row-major: [NTT_0 | NTT_1 | ... | NTT_{B-1}]

    // Single call covering the whole batch.
    ICICLE_CHECK(ntt(in_d, (int)ntt_size, NTTDir::kForward, cfg_batch, out_d));
    ICICLE_CHECK(icicle_copy(host_bat.get(), out_d, sizeof(scalar_t) * ntt_size * batch_size));

    NTTConfig<scalar_t> cfg_one = cfg_batch;
    cfg_one.batch_size = 1;

    for (int b = 0; b < batch_size; b++) {
        ICICLE_CHECK(icicle_copy(one_in_d, host_in.get() + b * ntt_size, sizeof(scalar_t) * ntt_size));
        ICICLE_CHECK(ntt(one_in_d, (int)ntt_size, NTTDir::kForward, cfg_one, one_out_d));
        ICICLE_CHECK(icicle_copy(host_one.get(), one_out_d, sizeof(scalar_t) * ntt_size));
        for (long long i = 0; i < ntt_size; i++) {
            if (host_bat[b * ntt_size + i] != host_one[i]) {
                std::cerr << "  [icicle batched] MISMATCH lane " << b << " idx " << i
                          << " (batch_size=" << batch_size << " vs singles)\n";
                icicle_free(in_d); icicle_free(out_d);
                icicle_free(one_in_d); icicle_free(one_out_d);
                return false;
            }
        }
    }

    std::cerr << "  [icicle batched] OK — " << batch_size
              << " lanes match independent batch_size=1 ntt() calls\n";
    icicle_free(in_d); icicle_free(out_d);
    icicle_free(one_in_d); icicle_free(one_out_d);
    return true;
}

void run_benchmark(int log_ntt_size, int batch_size, int trials, bool check) {
    long long ntt_size = 1LL << log_ntt_size;
    auto inputs = std::make_unique<scalar_t[]>(ntt_size * batch_size);
    auto outputs = std::make_unique<scalar_t[]>(ntt_size * batch_size);
    scalar_t::rand_host_many(inputs.get(), ntt_size * batch_size);

    scalar_t basic_root = scalar_t::omega(log_ntt_size);
    auto ntt_init_domain_cfg = default_ntt_init_domain_config();
    ConfigExtension backend_cfg_ext;
    backend_cfg_ext.set(CudaBackendConfig::CUDA_NTT_FAST_TWIDDLES_MODE, true);
    ntt_init_domain_cfg.ext = &backend_cfg_ext;
    ICICLE_CHECK(ntt_init_domain(basic_root, ntt_init_domain_cfg));

    // Icicle batched NTT = one ntt() with config.batch_size = B.
    NTTConfig<scalar_t> config = default_ntt_config<scalar_t>();
    ConfigExtension ntt_cfg_ext;
    config.ordering = Ordering::kNR;
    config.are_inputs_on_device = true;
    config.are_outputs_on_device = true;
    config.batch_size = batch_size;
    config.columns_batch = false;
    config.is_async = false;
    config.ext = &ntt_cfg_ext;

    if (check && batch_size > 1 && log_ntt_size <= 14) {
        if (!verify_batched_matches_singles(log_ntt_size, batch_size)) {
            ntt_release_domain<scalar_t>();
            std::exit(1);
        }
    }

    scalar_t* inputs_d;
    scalar_t* outputs_d;
    ICICLE_CHECK(icicle_malloc((void**)&inputs_d, sizeof(scalar_t) * ntt_size * batch_size));
    ICICLE_CHECK(icicle_malloc((void**)&outputs_d, sizeof(scalar_t) * ntt_size * batch_size));
    ICICLE_CHECK(icicle_copy(inputs_d, inputs.get(), sizeof(scalar_t) * ntt_size * batch_size));

    // Warmup: still a single batched call (not a host loop over lanes).
    for (int i = 0; i < 5; i++) {
        ICICLE_CHECK(ntt(inputs_d, (int)ntt_size, NTTDir::kForward, config, outputs_d));
    }

    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        // ONE device call transforms all `batch_size` NTTs of length ntt_size.
        ICICLE_CHECK(ntt(inputs_d, (int)ntt_size, NTTDir::kForward, config, outputs_d));
    }
    ctimer_stop(&t);
    ctimer_measure(&t);

    long ns = timespec_nsec(t.elapsed);
    double ms = ns / 1000000.0 / trials;

    std::cout << "ICICLE," << log_ntt_size << "," << batch_size << "," << ms << std::endl;

    icicle_free(inputs_d);
    icicle_free(outputs_d);
    ntt_release_domain<scalar_t>();
}

int main(int argc, char *argv[]) {
    ICICLE_CHECK(icicle_load_backend_from_env_or_default());

    Device device_gpu = {"CUDA", 0};
    Device device_cpu = {"CPU", 0};
    if (icicle_set_device(device_gpu) != eIcicleError::SUCCESS) {
        std::cerr << "CUDA license/device unavailable; falling back to CPU\n";
        ICICLE_CHECK(icicle_set_device(device_cpu));
    }

    int trials = 20;
    int log_ntt_size = 16;
    int batch_size = 1;

    if (argc >= 2) log_ntt_size = std::atoi(argv[1]);
    if (argc >= 3) batch_size = std::atoi(argv[2]);
    if (argc >= 4) trials = std::atoi(argv[3]);

    const bool check = (batch_size > 1 && log_ntt_size <= 14);
    run_benchmark(log_ntt_size, batch_size, trials, check);
    return 0;
}
