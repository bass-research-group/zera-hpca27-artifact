#include "poly.hpp"

#include <cub/block/block_reduce.cuh>

#include "utils.cuh"

namespace {

__global__ void kernel_eq_poly_evals(const Scalar *cur, Scalar *next, Scalar r,
                                     size_t prev_size) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < prev_size) {
        const Scalar prev = cur[idx];
        next[2 * idx + 1] = r * prev;
        next[2 * idx] = prev - next[2 * idx + 1];
    }
}
template <size_t N_THREADS>
__launch_bounds__(N_THREADS) __global__
    void kernel_poly_evaluate(const Scalar *eq_evals, const Scalar *evals,
                              Scalar *result_global, size_t n) {
    // NOLINTBEGIN(*-reinterpret-cast, *-avoid-c-arrays)
    using BlockReduce = cub::BlockReduce<Scalar, N_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    Scalar result = Scalar::Consts::ZERO;
    if (idx < n) {
        result += eq_evals[idx] * evals[idx];
    }
    Scalar block_sum = BlockReduce(temp_storage).Sum(result);

    if (threadIdx.x == 0) {
        atomic_scalar_add(result_global, block_sum);
    }
    // NOLINTEND(*-reinterpret-cast, *-avoid-c-arrays)
}

} // namespace

auto EqPoly::evals_gpu(std::span<const Scalar> r, cudaStream_t stream)
    -> Scalar * {
    const size_t n_evals = 1ULL << r.size();
    Scalar *cur_dev = nullptr, *next_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&cur_dev, n_evals * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMallocAsync(&next_dev, n_evals * sizeof(Scalar), stream));
    Scalar one{1};
    CUDA_CHECK(cudaMemcpyAsync(cur_dev, &one, sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream));

    for (size_t j = 0; j < r.size(); j++) {
        const ssize_t prev_size = 1LL << j;
        constexpr size_t N_THREADS = 256;
        kernel_eq_poly_evals<<<cdiv(prev_size, N_THREADS), N_THREADS, 0,
                               stream>>>(cur_dev, next_dev, r[j], prev_size);
        std::swap(cur_dev, next_dev);
    }
    CUDA_CHECK(cudaFreeAsync(next_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return cur_dev;
}

void DensePoly::reduce_to_scalar(Scalar scalar) {
    _n_vars = 0;
    _evals.resize(1);
    _evals[0] = scalar;
    _evals_gpu.reset();
}

void DensePoly::ensure_on_cpu(cudaStream_t stream) const {
    if (!_evals_gpu || _evals.size() == (1 << _n_vars)) {
        // If we don't have a GPU copy, or if the size is already correct, do
        // nothing
        return;
    }
    _evals.resize(1 << _n_vars);
    CUDA_CHECK(cudaMemcpyAsync(_evals.data(), _evals_gpu.get(),
                               _evals.size() * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
}

void DensePoly::ensure_on_gpu(cudaStream_t stream) const {
    if (_evals_gpu) {
        // If we already have a GPU copy, do nothing
        return;
    }
    Scalar *evals_gpu = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&evals_gpu, _evals.size() * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMemcpyAsync(evals_gpu, _evals.data(),
                               _evals.size() * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream));
    _evals_gpu = std::shared_ptr<Scalar[]>{
        evals_gpu, [](Scalar *ptr) {
            // Use cudaStreamPerThread not stream because deleter is called in
            // the indefinite future
            CUDA_CHECK(cudaFreeAsync(ptr, cudaStreamPerThread));
        }};
}

auto DensePoly::from_gpu_raw(Scalar *evals, size_t n_vars) -> DensePoly {
    DensePoly poly;
    poly._evals_gpu = std::shared_ptr<Scalar[]>{
        evals, [](Scalar *ptr) {
            CUDA_CHECK(cudaFreeAsync(ptr, cudaStreamPerThread));
        }};
    poly._evals.clear();
    poly._n_vars = n_vars;
    return poly;
}

auto DensePoly::evaluate_cuda(std::span<const Scalar> x,
                              cudaStream_t stream) const -> Scalar {
    const size_t n_vars = x.size();
    Scalar *evals_dev = EqPoly::evals_gpu(x, stream);
    Scalar *result_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&result_dev, REDUCER_SIZE, stream));
    CUDA_CHECK(cudaMemsetAsync(result_dev, 0, REDUCER_SIZE, stream));
    constexpr size_t N_THREADS = 1024;
    kernel_poly_evaluate<N_THREADS>
        <<<cdiv(_evals.size(), N_THREADS), N_THREADS, 0, stream>>>(
            evals_dev, evals_gpu(), result_dev, _evals.size());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFreeAsync(evals_dev, stream));
    Scalar result;
    CUDA_CHECK(cudaMemcpyAsync(&result, result_dev, sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(result_dev, stream));
    return result;
}
