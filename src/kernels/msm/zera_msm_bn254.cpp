#include <array>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <ctimer.h>

#include "icicle/curves/params/bn254.h"
using namespace bn254;

#include <kitsune.h>
#ifdef sync
#undef sync
#endif

#define cilk_gpu_for forall

namespace {
constexpr size_t ACTUAL_BITS = 254;
} // namespace

__attribute__((noinline))
void gpu_zero_ints(int *data, int n) {
    cilk_gpu_for (int i = 0; i < n; i++) {
        data[i] = 0;
    }
}

__attribute__((noinline))
void gpu_split_w16(const scalar_t *scalars, uint32_t *split_ptr, int size, int n_windows) {
    cilk_gpu_for (int i = 0; i < size; i++) {
        for (int w = 0; w < n_windows; w++) {
            const unsigned width =
                (unsigned)std::min<int>(16, (int)ACTUAL_BITS - w * 16);
            split_ptr[w * size + i] = scalars[i].get_scalar_digit((unsigned)w, width);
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
        auto *atom = reinterpret_cast<std::atomic<int> *>(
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
        auto *atom = reinterpret_cast<std::atomic<int> *>(&bucket_start[idx]);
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
            auto *atom = reinterpret_cast<std::atomic<int> *>(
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
    constexpr int K = n_buckets - 1;
    constexpr int NW = static_cast<int>(N_WINDOWS);

    auto *split_flat = static_cast<uint32_t *>(
        __kitcuda_mem_alloc_managed(sizeof(uint32_t) * (size_t)NW * (size_t)size));
    auto *bucket_size_buf = static_cast<int *>(
        __kitcuda_mem_alloc_managed(sizeof(int) * (size_t)NW * n_buckets));
    auto *bucket_start_buf = static_cast<int *>(
        __kitcuda_mem_alloc_managed(sizeof(int) * (size_t)NW * n_buckets));
    auto *bucket_offset = static_cast<int *>(
        __kitcuda_mem_alloc_managed(sizeof(int) * (size_t)NW * n_buckets));
    auto *reordered = static_cast<int *>(
        __kitcuda_mem_alloc_managed(sizeof(int) * (size_t)NW * (size_t)size));
    auto *buf_a = static_cast<projective_t *>(
        __kitcuda_mem_alloc_managed(sizeof(projective_t) * (size_t)NW * K));
    auto *buf_b = static_cast<projective_t *>(
        __kitcuda_mem_alloc_managed(sizeof(projective_t) * (size_t)NW * K));

    gpu_split_w16(scalars, split_flat, size, NW);
    gpu_zero_ints(bucket_size_buf, NW * n_buckets);
    gpu_histogram_all(split_flat, bucket_size_buf, size, n_buckets, NW);
    gpu_prefix_sum_all(bucket_offset, bucket_size_buf, n_buckets, NW);
    gpu_init_bucket_start_all(bucket_start_buf, bucket_offset, n_buckets, NW, size);
    gpu_scatter_all(split_flat, bucket_start_buf, reordered, size, n_buckets, NW);
    gpu_bucket_reduce_all(buf_a, reordered, points, bucket_offset, n_buckets, NW, size);

    projective_t *a_ptr = buf_a;
    projective_t *b_ptr = buf_b;
    for (int stride = 1; stride < K; stride *= 2) {
        gpu_suffix_step_all(b_ptr, a_ptr, stride, K, NW);
        auto *tmp = a_ptr;
        a_ptr = b_ptr;
        b_ptr = tmp;
    }
    for (int stride = 1; stride < K; stride *= 2)
        gpu_tree_reduce_all(a_ptr, stride, K, NW);

    __kitcuda_mem_host_prefetch(a_ptr, nullptr);
    auto sum = projective_t::zero();
    for (int i = NW; i-- > 0;) {
        for (size_t j = 0; j < WINDOW_SIZE; j++)
            sum = sum + sum;
        sum = sum + a_ptr[i * K];
    }
    __kitcuda_mem_free(split_flat);
    __kitcuda_mem_free(bucket_size_buf);
    __kitcuda_mem_free(bucket_start_buf);
    __kitcuda_mem_free(bucket_offset);
    __kitcuda_mem_free(reordered);
    __kitcuda_mem_free(buf_a);
    __kitcuda_mem_free(buf_b);
    return sum;
}

template <size_t WINDOW_SIZE>
void run_benchmark(int size, int trials) {
    std::cout << "\n=== Zera MSM BN254 G1, W=" << WINDOW_SIZE
              << ", size=" << size << " ===" << std::endl;
    auto scalars = std::make_unique<scalar_t[]>(size);
    auto points = std::make_unique<affine_t[]>(size);
    scalar_t::rand_host_many(scalars.get(), size);
    auto proj_tmp = std::make_unique<projective_t[]>(size);
    projective_t::rand_host_many(proj_tmp.get(), size);
    for (int i = 0; i < size; ++i)
        points[i] = proj_tmp[i].to_affine();

    projective_t sum = zera_msm<WINDOW_SIZE>(scalars.get(), points.get(), size);

    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++)
        sum = zera_msm<WINDOW_SIZE>(scalars.get(), points.get(), size);
    ctimer_stop(&t);
    ctimer_measure(&t);
    double ms = timespec_nsec(t.elapsed) / 1000000.0 / trials;
    std::cout << "avg time: " << ms << " ms" << std::endl;
    std::cout << "zera sum = " << sum.to_affine() << std::endl;
    printf("zera,%d,1,%.6f,%.6f\n", 31 - __builtin_clz(size), ms, ms);
}

int main(int argc, char **argv) {
    int log_n = argc > 1 ? atoi(argv[1]) : 16;
    int trials = argc > 2 ? atoi(argv[2]) : 3;
    run_benchmark<16>(1 << log_n, trials);
    return 0;
}
