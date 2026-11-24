#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "field.hpp"

#ifndef BN254_ENABLED

namespace {
constexpr int BENCHMARK_ITER = 1 << 10;

template <typename Op>
__device__ __forceinline__ void bench_field_op(Op op, Scalar *a, Scalar *b,
                                               Scalar *c, size_t n) {
    // Run for many iterations to amortize the cost of the kernel launch and
    // memory access
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    Scalar x = a[idx], y = b[idx];
    for (int i = 0; i < BENCHMARK_ITER; i++) {
        const Scalar z = op(x, y);
        x = y;
        y = z;
    }
    c[idx] = y;
}

__global__ void bench_field_add_naive(Scalar *a, Scalar *b, Scalar *c,
                                      size_t n) {
    bench_field_op(goldilock_add_naive, a, b, c, n);
}

__global__ void bench_field_add(Scalar *a, Scalar *b, Scalar *c, size_t n) {
    bench_field_op([](Scalar a, Scalar b) { return a + b; }, a, b, c, n);
}

__global__ void bench_field_sub_naive(Scalar *a, Scalar *b, Scalar *c,
                                      size_t n) {
    bench_field_op(goldilock_sub_naive, a, b, c, n);
}

__global__ void bench_field_sub(Scalar *a, Scalar *b, Scalar *c, size_t n) {
    bench_field_op([](Scalar a, Scalar b) { return a - b; }, a, b, c, n);
}

__global__ void bench_field_mul_naive(Scalar *a, Scalar *b, Scalar *c,
                                      size_t n) {
    bench_field_op(goldilock_mul_naive, a, b, c, n);
}

__global__ void bench_field_mul(Scalar *a, Scalar *b, Scalar *c, size_t n) {
    bench_field_op([](Scalar a, Scalar b) { return a * b; }, a, b, c, n);
}
} // namespace

template <typename A, typename B> constexpr auto cdiv(A a, B b) {
    return (a + b - 1) / b;
}

// NOLINTBEGIN(*-avoid-magic-numbers)

TEST_CASE("Benchmark Goldilock field ops", "[field][!benchmark]") {
    // Run with:
    // ncu -o benchmark -f build/cu-zksnark test [bench] --benchmark-samples 1
    // --benchmark-resamples 1 --benchmark-warmup-time 0
    constexpr size_t N = 1 << 10;
    constexpr size_t B = 256;
    constexpr size_t G = cdiv(N, B);
    constexpr size_t ITERS = 1;

    std::mt19937_64 rng{42};

    std::vector<Scalar> a(N), b(N);
    for (size_t i = 0; i < N; i++) {
        a[i] = Scalar::random(rng);
        b[i] = Scalar::random(rng);
    }

    Scalar *a_gpu{}, *b_gpu{}, *c_gpu{};
    CUDA_CHECK(cudaMalloc(&a_gpu, N * sizeof(Scalar)));
    CUDA_CHECK(cudaMalloc(&b_gpu, N * sizeof(Scalar)));
    CUDA_CHECK(cudaMalloc(&c_gpu, N * sizeof(Scalar)));
    CUDA_CHECK(cudaMemcpy(a_gpu, a.data(), N * sizeof(Scalar),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b_gpu, b.data(), N * sizeof(Scalar),
                          cudaMemcpyHostToDevice));

    BENCHMARK("field_add_naive") {
        for (int i = 0; i < ITERS; i++)
            bench_field_add_naive<<<G, B>>>(a_gpu, b_gpu, c_gpu, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    BENCHMARK("field_add") {
        for (int i = 0; i < ITERS; i++)
            bench_field_add<<<G, B>>>(a_gpu, b_gpu, c_gpu, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    BENCHMARK("field_sub_naive") {
        for (int i = 0; i < ITERS; i++)
            bench_field_sub_naive<<<G, B>>>(a_gpu, b_gpu, c_gpu, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    BENCHMARK("field_sub") {
        for (int i = 0; i < ITERS; i++)
            bench_field_sub<<<G, B>>>(a_gpu, b_gpu, c_gpu, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    BENCHMARK("field_mul_naive") {
        for (int i = 0; i < ITERS; i++)
            bench_field_mul_naive<<<G, B>>>(a_gpu, b_gpu, c_gpu, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    BENCHMARK("field_mul") {
        for (int i = 0; i < ITERS; i++)
            bench_field_mul<<<G, B>>>(a_gpu, b_gpu, c_gpu, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    };
}

#endif
// NOLINTEND(*-avoid-magic-numbers)