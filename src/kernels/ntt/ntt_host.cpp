// Host translation unit: twiddle generation, CPU reference, verification and
// the timing harness. Compiled WITHOUT ICICLE_FORCE_CUDA_MATH, so all host-side
// field arithmetic uses the portable host_math path. The GPU kernels live in
// ntt_kernels.cpp (compiled with the forced cuda_math path when requested).

#ifdef ZERA_FIELD_BLS12_381
#include "icicle/curves/params/bls12_381.h"
using namespace bls12_381;
#else
#include "icicle/curves/params/bn254.h"
using namespace bn254;
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>
#include <vector>
#include <ctimer.h>
#include <kitsune.h>

extern "C" void __kitcuda_sync_current_stream();

// Defined in ntt_kernels.cpp (device TU). scalar_t layout is identical across
// both TUs (storage<8>, __align__ inert without __CUDA_ARCH__).
void run_ntt_device(scalar_t *x, const scalar_t *omega_br, size_t n, int batch);

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }
static size_t bit_reverse(size_t x, int log_n) {
    size_t r = 0;
    for (int i = 0; i < log_n; i++) { r = (r << 1) | (x & 1); x >>= 1; }
    return r;
}
static void fill_twiddles(scalar_t *omega_br, size_t n) {
    const int log_n = clog2_i(n);
    const scalar_t omega = scalar_t::omega(log_n);
    for (size_t i = 0; i < n / 2; i++)
        omega_br[i] = scalar_t::pow(omega, (int)bit_reverse(i, log_n - 1));
}
static void ntt_ref_inplace(scalar_t *x, const scalar_t *omega_br, size_t n) {
    const int log_n = clog2_i(n);
    for (int log_m = 0, log_t = log_n - 1; log_m < log_n; log_m++, log_t--) {
        const size_t t = (size_t)1 << log_t;
        for (size_t ij = 0; ij < n / 2; ij++) {
            const size_t i = ij >> log_t;
            const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
            const scalar_t tmp = x[j + t] * omega_br[i];
            x[j + t] = x[j] - tmp;
            x[j]     = x[j] + tmp;
        }
    }
}

static bool verify_batch(const scalar_t *ref, const scalar_t *got,
                         size_t n, int batch, const char *name) {
    for (int b = 0; b < batch; b++)
        for (size_t i = 0; i < n; i++)
            if (ref[b * n + i] != got[b * n + i]) {
                fprintf(stderr, "  [%s] MISMATCH batch %d idx %zu\n", name, b, i);
                return false;
            }
    fprintf(stderr, "  [%s] OK (%d transforms)\n", name, batch);
    return true;
}
template <class F> static double timed(F &&f, int warmup, int trials) {
    for (int i = 0; i < warmup; i++) f();
    __kitcuda_sync_current_stream();
    ctimer_t t; ctimer_start(&t);
    for (int i = 0; i < trials; i++) f();
    __kitcuda_sync_current_stream();
    ctimer_stop(&t); ctimer_measure(&t);
    return (timespec_nsec(t.elapsed) / 1e6) / trials;
}

static void run(int log_n, int batch, int trials, bool check) {
    const size_t n = (size_t)1 << log_n;
    scalar_t *x       = alloc<scalar_t>(n * (size_t)batch);
    scalar_t *omega_br = alloc<scalar_t>(n / 2 + 1);
    scalar_t *input   = (scalar_t *)malloc(n * (size_t)batch * sizeof(scalar_t));
    scalar_t::rand_host_many(input, n * (size_t)batch);
    fill_twiddles(omega_br, n);

    const char *verify_env = std::getenv("ZERA_VERIFY_ONLY");
    const bool verify_only = verify_env && std::strcmp(verify_env, "1") == 0;
    if (check || verify_only) {
        std::vector<scalar_t> ref(n * (size_t)batch);
        std::memcpy(ref.data(), input, n * (size_t)batch * sizeof(scalar_t));
        for (int b = 0; b < batch; b++) ntt_ref_inplace(ref.data() + b * n, omega_br, n);
        std::memcpy(x, input, n * (size_t)batch * sizeof(scalar_t));
        run_ntt_device(x, omega_br, n, batch);
        __kitcuda_sync_current_stream();
        if (!verify_batch(ref.data(), x, n, batch, "batched"))
            std::exit(1);
    }

    if (verify_only) {
        free(input);
        dealloc(x);
        dealloc(omega_br);
        return;
    }

    std::memcpy(x, input, n * (size_t)batch * sizeof(scalar_t));
    double ms = timed([&]{ run_ntt_device(x, omega_br, n, batch); }, 5, trials);
    printf("zera,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);
    fflush(stdout);

    free(input); dealloc(x); dealloc(omega_br);
}

int main(int argc, char **argv) {
#ifdef ZERA_FIELD_BLS12_381
    fprintf(stderr, "field=BLS12-381_Fr bits=%u mod0=%08x\n",
            fp_config::modulus_bit_count, fp_config::modulus.limbs[0]);
#else
    fprintf(stderr, "field=BN254_Fr bits=%u mod0=%08x\n",
            fp_config::modulus_bit_count, fp_config::modulus.limbs[0]);
#endif
    if (argc >= 3) {
        int lg = atoi(argv[1]), bt = atoi(argv[2]);
        int tr = argc >= 4 ? atoi(argv[3]) : 20;
        printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
        // Skip CPU ref-check on large cases — the host reference is O(n log n)
        // and dominates wall time for log_n>=17 or large batches.
        run(lg, bt, tr, /*check=*/(lg <= 16 && bt <= 16));
        return 0;
    }
    printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
    const int logs[]    = {12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    const int batches[] = {1, 16, 64, 256};
    const size_t cap = (size_t)1 << 26;
    for (int lg : logs) {
        const size_t n = (size_t)1 << lg;
        for (int bt : batches) {
            if (n * (size_t)bt > cap) continue;
            run(lg, bt, 20, (lg <= 16 && bt <= 16));
        }
    }
    return 0;
}
