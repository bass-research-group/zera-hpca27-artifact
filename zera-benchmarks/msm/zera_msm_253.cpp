#include <array>
#include <atomic>
#include <iostream>
#include <memory>
#include <ctimer.h>

#include <cilk/cilk.h>

#include "ed_on_bls12_377.h"
using namespace ed_on_bls12_377;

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

#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for
// #define cilk_gpu_for cilk_for
// #define cilk_gpu_for for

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

template <size_t WINDOW_SIZE, size_t N_WINDOWS = (ACTUAL_BITS + WINDOW_SIZE - 1) / WINDOW_SIZE>
projective_t zera_msm(const scalar_t *scalars, const affine_t *points, int size) {
    constexpr size_t N = N_WINDOWS * WINDOW_SIZE;
    constexpr int n_buckets = 1 << WINDOW_SIZE;
    constexpr int K = n_buckets - 1;
    constexpr int NW = static_cast<int>(N_WINDOWS);

    auto split_flat = std::make_unique_for_overwrite<uint32_t[]>(NW * size);
    uint32_t *split_ptr = split_flat.get();
    cilk_gpu_for (int i = 0; i < size; i++) {
        const auto s = split<N, WINDOW_SIZE>(scalars[i]);
        for (int w = 0; w < NW; w++)
            split_ptr[w * size + i] = s[w];
    }

    auto bucket_size_buf  = std::make_unique_for_overwrite<int[]>(NW * n_buckets);
    auto bucket_start_buf = std::make_unique_for_overwrite<int[]>(NW * n_buckets);
    auto bucket_offset    = std::make_unique_for_overwrite<int[]>(NW * n_buckets);
    auto reordered        = std::make_unique_for_overwrite<int[]>(NW * size);
    auto buf_a = std::make_unique_for_overwrite<projective_t[]>(NW * K);
    auto buf_b = std::make_unique_for_overwrite<projective_t[]>(NW * K);

    gpu_zero_ints(bucket_size_buf.get(), NW * n_buckets);
    gpu_histogram_all(split_ptr, bucket_size_buf.get(), size, n_buckets, NW);

    gpu_prefix_sum_all(bucket_offset.get(), bucket_size_buf.get(), n_buckets, NW);

    gpu_init_bucket_start_all(bucket_start_buf.get(), bucket_offset.get(),
                              n_buckets, NW, size);
    gpu_scatter_all(split_ptr, bucket_start_buf.get(), reordered.get(),
                    size, n_buckets, NW);

    gpu_bucket_reduce_all(buf_a.get(), reordered.get(), points,
                          bucket_offset.get(), n_buckets, NW, size);

    projective_t *a_ptr = buf_a.get();
    projective_t *b_ptr = buf_b.get();
    for (int stride = 1; stride < K; stride *= 2) {
        gpu_suffix_step_all(b_ptr, a_ptr, stride, K, NW);
        auto *tmp = a_ptr;
        a_ptr = b_ptr;
        b_ptr = tmp;
    }
    for (int stride = 1; stride < K; stride *= 2) {
        gpu_tree_reduce_all(a_ptr, stride, K, NW);
    }

    __kitcuda_mem_host_prefetch(a_ptr, nullptr);
    auto sum = projective_t::zero();
    for (int i = NW; i-- > 0;) {
        for (size_t j = 0; j < WINDOW_SIZE; j++)
            sum = sum + sum;
        sum = sum + a_ptr[i * K];
    }
    return sum;
}

template <size_t WINDOW_SIZE>
void run_benchmark(int size, int trials) {
    std::cout << "\n=== Zera msm (253-bit), W=" << WINDOW_SIZE << ", size=" << size << " ===" << std::endl;
    auto scalars = std::make_unique<scalar_t[]>(size);
    scalar_t::rand_host_many(scalars.get(), size);
    auto proj_tmp = std::make_unique<projective_t[]>(size);
    projective_t::rand_host_many(proj_tmp.get(), size);
    auto points = std::make_unique<affine_t[]>(size);
    for (int i = 0; i < size; ++i) points[i] = proj_tmp[i].to_affine();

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
    std::cout << "zera sum = " << sum.to_affine() << std::endl;
}

int main() {
    int trials = 5;
    run_benchmark<16>(1 << 20, trials);  // 2^20 = 1M points, window size 16
    return 0;
}
