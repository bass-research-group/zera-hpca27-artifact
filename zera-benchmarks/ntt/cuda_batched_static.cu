// Static-shared-memory variant of cuda_batched.cu's fusion kernel, built with
// nvcc. Everything else (algorithm, field ops, launch config) is identical to
// the dynamic version. Comparing this vs cuda_batched under the SAME compiler
// isolates the effect of static vs dynamic shared memory on occupancy/time --
// the de-risking experiment for the Kitsune dynamic-shared-memory change.

#include "icicle/fields/snark_fields/bn254_scalar.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>

using namespace bn254;

#define CUCHECK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(_e), __FILE__, __LINE__);               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static int clog2_i(size_t x) { int l = 0; while (((size_t)1 << l) < x) l++; return l; }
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

__device__ __forceinline__ void bfly(scalar_t &lo, scalar_t &hi,
                                     const scalar_t *__restrict__ om, size_t i) {
    scalar_t tmp = hi * om[i];
    const scalar_t l = lo;
    hi = l - tmp;
    lo = l + tmp;
}

// Static shared memory: size is a compile-time constant via the B template.
template <int B>
__global__ void k_shared_static(scalar_t *x, const scalar_t *__restrict__ om,
                                size_t n, int log_n, int s0) {
    __shared__ scalar_t sh[(size_t)1 << B];
    const size_t R = (size_t)1 << B, half = R >> 1;
    const size_t B0 = n >> s0, step = B0 >> B, inner = step;
    const size_t ngroups = n >> B;
    const size_t gid = blockIdx.x;
    const size_t bt  = gid / ngroups;
    const size_t g   = gid - bt * ngroups;
    scalar_t *xb = x + bt * n;
    const size_t i0 = g / inner, l = g - i0 * inner;
    const size_t base = i0 * B0 + l;

    for (size_t h = threadIdx.x; h < R; h += blockDim.x) sh[h] = xb[base + h * step];
    __syncthreads();
    for (int p = 0; p < B; p++) {
        const size_t shift = (size_t)(log_n - (s0 + p));
        const size_t dh = R >> (p + 1);
        for (size_t k = threadIdx.x; k < half; k += blockDim.x) {
            const size_t grp = k / dh, off = k - grp * dh;
            const size_t hl = grp * (dh << 1) + off, hh = hl + dh;
            const size_t i = (base + hl * step) >> shift;
            bfly(sh[hl], sh[hh], om, i);
        }
        __syncthreads();
    }
    for (size_t h = threadIdx.x; h < R; h += blockDim.x) xb[base + h * step] = sh[h];
}

static int g_force_tpb = 0;

static void launch_static(scalar_t *x, const scalar_t *om, size_t n,
                          int log_n, int s0, int b, size_t grid) {
    const size_t R = (size_t)1 << b;
    const int tpb = g_force_tpb > 0
        ? g_force_tpb
        : (int)std::min<size_t>(512, std::max<size_t>(32, R / 2));
    switch (b) {
        case 1:  k_shared_static<1><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 2:  k_shared_static<2><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 3:  k_shared_static<3><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 4:  k_shared_static<4><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 5:  k_shared_static<5><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 6:  k_shared_static<6><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 7:  k_shared_static<7><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 8:  k_shared_static<8><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        case 9:  k_shared_static<9><<<grid, tpb>>>(x, om, n, log_n, s0); break;
        default: k_shared_static<10><<<grid, tpb>>>(x, om, n, log_n, s0); break;
    }
}

static void ntt_fusion_b(scalar_t *x, const scalar_t *om, size_t n, int batch) {
    const int log_n = clog2_i(n);
    const int nlaunch = (log_n + 9) / 10;
    const int base_b = log_n / nlaunch, extra = log_n % nlaunch;
    int s0 = 0;
    for (int c = 0; c < nlaunch; c++) {
        const int b = base_b + (c < extra ? 1 : 0);
        const size_t ngroups = n >> b;
        launch_static(x, om, n, log_n, s0, b, (size_t)batch * ngroups);
        s0 += b;
    }
}

template <class F>
static double timed_ms(F &&f, int warmup, int trials) {
    for (int i = 0; i < warmup; i++) f();
    CUCHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < trials; i++) f();
    CUCHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / trials;
}

static void run(int log_n, int batch, int trials, bool check) {
    const size_t n = (size_t)1 << log_n;
    const size_t tot = n * (size_t)batch;
    std::vector<scalar_t> input(tot), omega_br(n / 2 + 1);
    scalar_t::rand_host_many(input.data(), tot);
    fill_twiddles(omega_br.data(), n);

    scalar_t *d_x, *d_om;
    CUCHECK(cudaMalloc(&d_x, tot * sizeof(scalar_t)));
    CUCHECK(cudaMalloc(&d_om, (n / 2 + 1) * sizeof(scalar_t)));
    CUCHECK(cudaMemcpy(d_om, omega_br.data(), (n / 2 + 1) * sizeof(scalar_t),
                       cudaMemcpyHostToDevice));
    auto reset = [&] {
        CUCHECK(cudaMemcpy(d_x, input.data(), tot * sizeof(scalar_t),
                           cudaMemcpyHostToDevice));
    };

    if (check) {
        std::vector<scalar_t> ref(tot), out(tot);
        ref = input;
        for (int b = 0; b < batch; b++) ntt_ref_inplace(ref.data() + b * n, omega_br.data(), n);
        reset();
        ntt_fusion_b(d_x, d_om, n, batch);
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(out.data(), d_x, tot * sizeof(scalar_t), cudaMemcpyDeviceToHost));
        const bool ok = std::memcmp(ref.data(), out.data(), tot * sizeof(scalar_t)) == 0;
        fprintf(stderr, "  [cuda-static log%d b%d] %s\n", log_n, batch, ok ? "OK" : "MISMATCH");
    }

    reset();
    double ms = timed_ms([&] { ntt_fusion_b(d_x, d_om, n, batch); }, 5, trials);
    printf("cuda_static,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);
    fflush(stdout);

    CUCHECK(cudaFree(d_x));
    CUCHECK(cudaFree(d_om));
}

int main(int argc, char **argv) {
    if (const char *e = getenv("FORCE_TPB")) g_force_tpb = atoi(e);
    printf("mode,log_n,batch,ms_per_call,ms_per_transform\n");
    if (argc >= 3) {
        int lg = atoi(argv[1]), bt = atoi(argv[2]);
        int tr = argc >= 4 ? atoi(argv[3]) : 20;
        run(lg, bt, tr, /*check=*/true);
        return 0;
    }
    const int logs[] = {14, 16, 18, 20};
    for (int lg : logs) run(lg, 1, 20, lg <= 16);
    return 0;
}
