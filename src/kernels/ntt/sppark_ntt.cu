// Device-side sppark NTT benchmark, matched to Zera/ICICLE:
//   field     : BLS12-381 Fr (default) or BN254 Fr (-DFEATURE_BN254)
//   direction : forward
//   ordering  : NR (Gentleman-Sande, natural in / bit-reversed out)
//   timing    : data already on device; warmup + cuda sync around trials
//
// sppark has no fused batched-NTT API. A batch of B length-N transforms is
// B independent NTT::Base_dev_ptr calls on contiguous slices (same work as
// Zera's batch=B).

#define TAKE_RESPONSIBILITY_FOR_ERROR_MESSAGE
#if defined(FEATURE_BN254)
#include <ff/alt_bn128.hpp>
#elif defined(FEATURE_GOLDILOCKS)
#include <ff/goldilocks.hpp>
#elif defined(FEATURE_BLS12_381)
#include <ff/bls12-381.hpp>
#else
#define FEATURE_BLS12_381
#include <ff/bls12-381.hpp>
#endif
#include <ntt/ntt.cuh>

#include "util/all_gpus.cpp"

#include <ctimer.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <stdexcept>

static void fill_random(fr_t *h, size_t n) {
    auto *w = reinterpret_cast<uint64_t *>(h);
    const size_t n64 = n * (sizeof(fr_t) / sizeof(uint64_t));
    for (size_t i = 0; i < n64; i++) {
        w[i] = (uint64_t)rand() ^ ((uint64_t)rand() << 21) ^ ((uint64_t)rand() << 42);
    }
}

static void ntt_batch_dev(stream_t &stream, fr_t *d, uint32_t lg, int batch) {
    const size_t n = (size_t)1 << lg;
    for (int b = 0; b < batch; b++) {
        NTT::Base_dev_ptr(stream, d + b * n, lg, NTT::InputOutputOrder::NR,
                          NTT::Direction::forward, NTT::Type::standard);
    }
}

static void run(int log_n, int batch, int trials) {
    const size_t n = (size_t)1 << log_n;
    const size_t nelems = n * (size_t)batch;

    auto &gpu = select_gpu(0);
    gpu.select();

    std::vector<fr_t> host(nelems);
    fill_random(host.data(), nelems);

    fr_t *d = nullptr;
    CUDA_OK(cudaMalloc(&d, nelems * sizeof(fr_t)));
    gpu.HtoD(d, host.data(), nelems);

    // Force twiddle-table init outside the timed region.
    (void)NTTParameters::all(false);
    gpu.sync();

    auto launch = [&] { ntt_batch_dev(gpu, d, (uint32_t)log_n, batch); };

    for (int i = 0; i < 5; i++)
        launch();
    gpu.sync();

    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++)
        launch();
    gpu.sync();
    ctimer_stop(&t);
    ctimer_measure(&t);

    const double ms = (timespec_nsec(t.elapsed) / 1e6) / trials;
    printf("sppark,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);
    fflush(stdout);

    CUDA_OK(cudaFree(d));
}

int main(int argc, char **argv) {
#if defined(FEATURE_BN254)
    fprintf(stderr, "field=BN254_Fr sizeof(fr_t)=%zu\n", sizeof(fr_t));
#elif defined(FEATURE_GOLDILOCKS)
    fprintf(stderr, "field=Goldilocks_gl64 sizeof(fr_t)=%zu\n", sizeof(fr_t));
#else
    fprintf(stderr, "field=BLS12-381_Fr sizeof(fr_t)=%zu\n", sizeof(fr_t));
#endif
    try {
        if (argc >= 3) {
            const int lg = atoi(argv[1]);
            const int bt = atoi(argv[2]);
            const int tr = argc >= 4 ? atoi(argv[3]) : 20;
            printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
            run(lg, bt, tr);
            return 0;
        }
        printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
        const int logs[] = {18, 19, 20, 21};
        const int batches[] = {1, 12};
        for (int lg : logs)
            for (int bt : batches)
                run(lg, bt, 20);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "sppark ntt failed: %s\n", e.what());
        return 1;
    }
}
