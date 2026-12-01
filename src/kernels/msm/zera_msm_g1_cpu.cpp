// Zera Weierstrass MSM on CPU (OpenCilk cilk_for; same source as the GPU MSM with
// cilk_gpu_for -> cilk_for, window size chosen at run time, W=14 for the paper).
// Recovered from the 2026-10-11 Cursor session that produced the paper's
// "BLS12-377 WS CPU / Zera" column (replayed by build/recovered/replay_cpu_msm.py).
// Corrections applied (same as zera_msm_g1.cpp): digits are taken from the scalar
// as stored (standard form), MSM_LOAD_RAW points are converted from Montgomery form,
// and the result is printed in standard form.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <ctimer.h>

#include "icicle/curves/params/bls12_377.h"
using namespace bls12_377;

#include <cilk/cilk.h>
#ifdef sync
#undef sync
#endif

template <size_t N, size_t W>
auto split(const scalar_t &scalar) -> std::array<uint32_t, (N + W - 1) / W> {
    static_assert(W <= 32, "Window size must fit into 32 bits");
    constexpr size_t N_WINDOWS = (N + W - 1) / W;

    std::array<uint32_t, N_WINDOWS> result{};

    for (size_t i = 0; i < N_WINDOWS; i++) {
        const unsigned width = std::min<unsigned>(W, N - i * W);
        result[i] = scalar.get_scalar_digit(i, width);
    }

    return result;
}

#define cilk_gpu_for cilk_for

namespace {
constexpr size_t ACTUAL_BITS = 253;
} // namespace

__attribute__((noinline))
void gpu_zero_ints(int *data, int n) {
    cilk_gpu_for (int i = 0; i < n; i++) {
        data[i] = 0;
    }
}

__attribute__((noinline))
void gpu_split(const scalar_t *scalars, uint32_t *split_ptr, int size, int n_windows, int window_size) {
    cilk_gpu_for (int i = 0; i < size; i++) {
        for (int w = 0; w < n_windows; w++) {
            // Bit offset is digit_num * digit_width; always pass full W (not leftover bits).
            split_ptr[w * size + i] =
                scalars[i].get_scalar_digit((unsigned)w, (unsigned)window_size);
        }
    }
}

__attribute__((noinline))
void gpu_histogram_all(const uint32_t *split_flat, int *bucket_size,
                       int size, int n_buckets, int n_windows) {
    int total = n_windows * size;
    cilk_gpu_for (int idx = 0; idx < total; idx++) {
        int w = idx / size;
        uint32_t bucket = split_flat[idx];
        auto *atom = reinterpret_cast<std::atomic<int>*>(
            &bucket_size[w * n_buckets + bucket]);
        atom->fetch_add(1, std::memory_order_relaxed);
    }
}

__attribute__((noinline))
void gpu_prefix_sum_all(int *bucket_offset, const int *bucket_size,
                        int n_buckets, int n_windows) {
    cilk_gpu_for (int w = 0; w < n_windows; w++) {
        int base = w * n_buckets;
        int sum = 0;
        for (int i = 0; i < n_buckets; i++) {
            sum += (i > 0) ? bucket_size[base + i] : 0;
            bucket_offset[base + i] = sum;
        }
    }
}

__attribute__((noinline))
void gpu_init_bucket_start_all(int *bucket_start, const int *bucket_offset,
                               int n_buckets, int n_windows, int size) {
    int total = n_windows * n_buckets;
    cilk_gpu_for (int idx = 0; idx < total; idx++) {
        int w = idx / n_buckets;
        int k = idx % n_buckets;
        int val = w * size;
        if (k > 0)
            val += bucket_offset[w * n_buckets + k - 1];
        auto *atom = reinterpret_cast<std::atomic<int>*>(&bucket_start[idx]);
        atom->store(val, std::memory_order_relaxed);
    }
}

__attribute__((noinline))
void gpu_scatter_all(const uint32_t *split_flat, int *bucket_start,
                     int *reordered, int size, int n_buckets, int n_windows) {
    int total = n_windows * size;
    cilk_gpu_for (int idx = 0; idx < total; idx++) {
        int w = idx / size;
        uint32_t key = split_flat[idx];
        if (key) {
            auto *atom = reinterpret_cast<std::atomic<int>*>(
                &bucket_start[w * n_buckets + key]);
            int pos = atom->fetch_add(1, std::memory_order_relaxed);
            reordered[pos] = idx % size;
        }
    }
}

__attribute__((noinline))
void gpu_bucket_reduce_all(projective_t *bucket_sums,
                           const int *reordered,
                           const affine_t *points,
                           const int *bucket_offset,
                           int n_buckets, int n_windows, int size) {
    int K = n_buckets - 1;
    int total = K * n_windows;
    cilk_gpu_for (int idx = 0; idx < total; idx++) {
        int w = idx / K;
        int k = idx % K + 1;
        int off_base = w * n_buckets;
        int re_base = w * size;
        int start = re_base + bucket_offset[off_base + k - 1];
        int end = re_base + bucket_offset[off_base + k];
        projective_t sum = projective_t::zero();
        for (int i = start; i < end; i++)
            sum = sum + points[reordered[i]];
        bucket_sums[idx] = sum;
    }
}

__attribute__((noinline))
void gpu_suffix_step_all(projective_t *out, const projective_t *in,
                         int stride, int K, int n_windows) {
    int total = K * n_windows;
    cilk_gpu_for (int idx = 0; idx < total; idx++) {
        int w = idx / K;
        int i = idx % K;
        int base = w * K;
        if (i + stride < K)
            out[base + i] = in[base + i] + in[base + i + stride];
        else
            out[base + i] = in[base + i];
    }
}

__attribute__((noinline))
void gpu_tree_reduce_all(projective_t *data, int stride, int K, int n_windows) {
    int count_per = (K + 2 * stride - 1) / (2 * stride);
    int total = count_per * n_windows;
    cilk_gpu_for (int idx = 0; idx < total; idx++) {
        int w = idx / count_per;
        int i = idx % count_per;
        int base = w * K;
        int local_idx = i * 2 * stride;
        if (local_idx + stride < K)
            data[base + local_idx] = data[base + local_idx] + data[base + local_idx + stride];
    }
}

extern "C" void *__kitcuda_mem_host_prefetch(const void *ptr, void *stream);
extern "C" void *__kitcuda_mem_alloc_managed(size_t n);
extern "C" void __kitcuda_mem_free(void *ptr);

template <size_t WINDOW_SIZE, size_t N_WINDOWS = (ACTUAL_BITS + WINDOW_SIZE - 1) / WINDOW_SIZE>
projective_t zera_msm(const scalar_t *scalars, const affine_t *points, int size) {
    constexpr int n_buckets = 1 << WINDOW_SIZE;
    constexpr int NW = static_cast<int>(N_WINDOWS);

    auto *split_flat = static_cast<uint32_t *>(
        __kitcuda_mem_alloc_managed(sizeof(uint32_t) * (size_t)NW * (size_t)size));
    gpu_split(scalars, split_flat, size, NW, (int)WINDOW_SIZE);

    auto *window_sum = static_cast<projective_t *>(
        __kitcuda_mem_alloc_managed(sizeof(projective_t) * (size_t)NW));
    cilk_gpu_for (int w = 0; w < NW; w++) {
        std::vector<projective_t> B(n_buckets, projective_t::zero());
        const uint32_t *digits = split_flat + (size_t)w * size;
        for (int i = 0; i < size; i++) {
            uint32_t d = digits[i];
            if (d)
                B[d] = B[d] + points[i];
        }
        projective_t running = projective_t::zero();
        projective_t acc = projective_t::zero();
        for (int k = n_buckets - 1; k >= 1; k--) {
            running = running + B[k];
            acc = acc + running;
        }
        window_sum[w] = acc;
    }

    auto sum = projective_t::zero();
    for (int i = NW; i-- > 0;) {
        for (size_t j = 0; j < WINDOW_SIZE; j++)
            sum = sum + sum;
        sum = sum + window_sum[i];
    }
    __kitcuda_mem_free(window_sum);
    __kitcuda_mem_free(split_flat);
    return sum;
}

static void hex_affine(const affine_t &a_mont, char *out) {
    auto a = a_mont;   // already in standard form
    int n = 0;
    const uint32_t *xl = a.x.limbs_storage.limbs;
    const uint32_t *yl = a.y.limbs_storage.limbs;
    for (int i = 0; i < 6; i++) {
        uint64_t v = (uint64_t)xl[2 * i] | ((uint64_t)xl[2 * i + 1] << 32);
        n += snprintf(out + n, 32, "%016llx", (unsigned long long)v);
    }
    out[n++] = '_';
    for (int i = 0; i < 6; i++) {
        uint64_t v = (uint64_t)yl[2 * i] | ((uint64_t)yl[2 * i + 1] << 32);
        n += snprintf(out + n, 32, "%016llx", (unsigned long long)v);
    }
}

template <size_t WINDOW_SIZE>
void run_benchmark(int size, int trials, bool check) {
    std::cout << "\n=== Zera MSM BLS12-377 G1, W=" << WINDOW_SIZE
              << ", size=" << size << " ===" << std::endl;
    auto scalars = std::make_unique<scalar_t[]>(size);
    auto points = std::make_unique<affine_t[]>(size);
    char expected_hex[256] = {};
    if (const char *prefix = std::getenv("MSM_LOAD_RAW")) {
        char ppath[512], spath[512], epath[512];
        snprintf(ppath, sizeof(ppath), "%s.points", prefix);
        snprintf(spath, sizeof(spath), "%s.scalars", prefix);
        snprintf(epath, sizeof(epath), "%s.expected", prefix);
        FILE *pf = fopen(ppath, "rb");
        FILE *sf = fopen(spath, "rb");
        FILE *ef = fopen(epath, "r");
        if (!pf || !sf || !ef) {
            fprintf(stderr, "MSM_LOAD_RAW missing files under %s\n", prefix);
            std::exit(1);
        }
        if (fread(points.get(), sizeof(affine_t), (size_t)size, pf) != (size_t)size)
            std::exit(1);
        if (fread(scalars.get(), sizeof(scalar_t), (size_t)size, sf) != (size_t)size)
            std::exit(1);
        if (!fgets(expected_hex, (int)sizeof(expected_hex), ef))
            std::exit(1);
        for (char *p = expected_hex; *p; p++)
            if (*p == '\n')
                *p = 0;
        fclose(pf);
        fclose(sf);
        fclose(ef);
        // the dump stores affine coordinates in Montgomery form (arkworks); convert
        for (int i = 0; i < size; i++)
            points[i] = affine_t{points[i].x.from_montgomery(), points[i].y.from_montgomery()};
    } else {
        if (const char *verify = std::getenv("ZERA_VERIFY_ONLY"); verify && std::strcmp(verify, "1") == 0)
            seed_rand_generator(42);
        scalar_t::rand_host_many(scalars.get(), size);
        auto proj_tmp = std::make_unique<projective_t[]>(size);
        projective_t::rand_host_many(proj_tmp.get(), size);
        for (int i = 0; i < size; ++i)
            points[i] = proj_tmp[i].to_affine();
    }

    projective_t sum;
    sum = zera_msm<WINDOW_SIZE>(scalars.get(), points.get(), size);

    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
        sum = zera_msm<WINDOW_SIZE>(scalars.get(), points.get(), size);
    }
    ctimer_stop(&t);
    ctimer_measure(&t);

    long ns = timespec_nsec(t.elapsed);
    double ms = ns / 1000000.0 / trials;

    std::cout << "avg time: " << ms << " ms" << std::endl;
    auto zera_aff = sum.to_affine();
    std::cout << "zera sum = " << zera_aff << std::endl;
    char zera_hex[256] = {};
    hex_affine(zera_aff, zera_hex);
    std::cout << "result " << zera_hex << std::endl;
    printf("zera,%d,1,%.6f,%.6f\n", 31 - __builtin_clz(size), ms, ms);

    if (check && expected_hex[0]) {
        const bool match = std::strcmp(zera_hex, expected_hex) == 0;
        std::cout << "Match dump " << match << std::endl;
        if (!match) {
            std::cerr << "expected " << expected_hex << std::endl;
            std::exit(1);
        }
    }
}

int main(int argc, char **argv) {
    int log_n = argc > 1 ? atoi(argv[1]) : 16;
    int trials = argc > 2 ? atoi(argv[2]) : 3;
    int window = argc > 3 ? atoi(argv[3]) : 8;
    bool check = false;
    if (const char *e = std::getenv("CHECK"))
        check = std::string(e) != "0";
    auto run = [&](auto wtag) {
        run_benchmark<decltype(wtag)::value>(1 << log_n, trials, check);
    };
    switch (window) {
    case 6: run(std::integral_constant<size_t, 6>{}); break;
    case 8: run(std::integral_constant<size_t, 8>{}); break;
    case 10: run(std::integral_constant<size_t, 10>{}); break;
    case 12: run(std::integral_constant<size_t, 12>{}); break;
    case 14: run(std::integral_constant<size_t, 14>{}); break;
    case 16: run(std::integral_constant<size_t, 16>{}); break;
    default:
        fprintf(stderr, "unsupported window %d (use 6,8,10,12,14,16)\n", window);
        return 1;
    }
    return 0;
}
