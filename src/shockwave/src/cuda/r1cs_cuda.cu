#include "r1cs.hpp"
#include "timer.hpp"

#include "utils.cuh"

namespace {

#ifdef BN254_ENABLED
__global__ void kernel_compute_spmv(const SparseMatEntry *mat, const Scalar *z,
                                    Scalar *result, size_t n, uint32_t *locks) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const Scalar prod = mat[idx].val * z[mat[idx].col];
        uint32_t *lock = locks + mat[idx].row;
        while (atomicCAS(lock, 0, 1) != 0)
            ;
        __threadfence();
        result[mat[idx].row] += prod;
        __threadfence();
        *lock = 0;
    }
}
#else
__global__ void kernel_compute_spmv(const SparseMatEntry *mat, const Scalar *z,
                                    Scalar *result, size_t n) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const Scalar prod = mat[idx].val * z[mat[idx].col];
        atomic_scalar_add(&result[mat[idx].row], prod);
    }
}
#endif

} // namespace

void SparseMatPoly::ensure_on_gpu(cudaStream_t stream) const {
    if (_entries_gpu) {
        // If we already have a GPU copy, do nothing
        return;
    }
    SparseMatEntry *entries_gpu = nullptr;
    CUDA_CHECK(cudaMallocAsync(
        &entries_gpu, entries.size() * sizeof(SparseMatEntry), stream));
    CUDA_CHECK(cudaMemcpyAsync(entries_gpu, entries.data(),
                               entries.size() * sizeof(SparseMatEntry),
                               cudaMemcpyHostToDevice, stream));
    _entries_gpu = std::shared_ptr<SparseMatEntry[]>{
        entries_gpu, [](SparseMatEntry *ptr) {
            // Use cudaStreamPerThread not stream because deleter is called in
            // the indefinite future
            CUDA_CHECK(cudaFreeAsync(ptr, cudaStreamPerThread));
        }};
}

auto compute_prods_as_polys_cuda(const R1CS &r1cs, const R1CSWitness &witness,
                                 cudaStream_t stream)
    -> std::tuple<DensePoly, DensePoly, DensePoly> {
    NamedRegionTimer _timer{"compute_prods_as_polys_cuda"};
    Scalar *Az_dev = nullptr, *Bz_dev = nullptr, *Cz_dev = nullptr,
           *z_dev = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&z_dev, witness.z.size() * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMemcpyAsync(z_dev, witness.z.data(),
                               witness.z.size() * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaStream_t stream_A = nullptr, stream_B = nullptr, stream_C = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream_A));
    CUDA_CHECK(cudaStreamCreate(&stream_B));
    CUDA_CHECK(cudaStreamCreate(&stream_C));
    CUDA_CHECK(
        cudaMallocAsync(&Az_dev, r1cs.A.n_rows * sizeof(Scalar), stream_A));
    CUDA_CHECK(
        cudaMallocAsync(&Bz_dev, r1cs.B.n_rows * sizeof(Scalar), stream_B));
    CUDA_CHECK(
        cudaMallocAsync(&Cz_dev, r1cs.C.n_rows * sizeof(Scalar), stream_C));
#ifdef BN254_ENABLED
    uint32_t *locks_A = nullptr, *locks_B = nullptr, *locks_C = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&locks_A, r1cs.A.n_rows * sizeof(uint32_t), stream_A));
    CUDA_CHECK(
        cudaMallocAsync(&locks_B, r1cs.B.n_rows * sizeof(uint32_t), stream_B));
    CUDA_CHECK(
        cudaMallocAsync(&locks_C, r1cs.C.n_rows * sizeof(uint32_t), stream_C));
    CUDA_CHECK(cudaMemsetAsync(locks_A, 0, r1cs.A.n_rows * sizeof(uint32_t),
                               stream_A));
    CUDA_CHECK(cudaMemsetAsync(locks_B, 0, r1cs.B.n_rows * sizeof(uint32_t),
                               stream_B));
    CUDA_CHECK(cudaMemsetAsync(locks_C, 0, r1cs.C.n_rows * sizeof(uint32_t),
                               stream_C));
#define LOCK_ARG(x) , x
#else
#define LOCK_ARG(x)
#endif

    constexpr size_t N_THREADS = 256;
    r1cs.A.ensure_on_gpu(stream_A);
    {
        CUDA_CHECK(cudaMemsetAsync(Az_dev, 0, r1cs.A.n_rows * sizeof(Scalar),
                                   stream_A));
        kernel_compute_spmv<<<cdiv(r1cs.A.entries.size(), N_THREADS), N_THREADS,
                              0, stream_A>>>(
            r1cs.A._entries_gpu.get(), z_dev, Az_dev,
            r1cs.A.entries.size() LOCK_ARG(locks_A));
    }
    r1cs.B.ensure_on_gpu(stream_B);
    {
        CUDA_CHECK(cudaMemsetAsync(Bz_dev, 0, r1cs.B.n_rows * sizeof(Scalar),
                                   stream_B));
        kernel_compute_spmv<<<cdiv(r1cs.B.entries.size(), N_THREADS), N_THREADS,
                              0, stream_B>>>(
            r1cs.B._entries_gpu.get(), z_dev, Bz_dev,
            r1cs.B.entries.size() LOCK_ARG(locks_B));
    }
    r1cs.C.ensure_on_gpu(stream_C);
    {
        CUDA_CHECK(cudaMemsetAsync(Cz_dev, 0, r1cs.C.n_rows * sizeof(Scalar),
                                   stream_C));
        kernel_compute_spmv<<<cdiv(r1cs.C.entries.size(), N_THREADS), N_THREADS,
                              0, stream_C>>>(
            r1cs.C._entries_gpu.get(), z_dev, Cz_dev,
            r1cs.C.entries.size() LOCK_ARG(locks_C));
    }
#undef LOCK_ARG
#ifdef BN254_ENABLED
    CUDA_CHECK(cudaFreeAsync(locks_A, stream_A));
    CUDA_CHECK(cudaFreeAsync(locks_B, stream_B));
    CUDA_CHECK(cudaFreeAsync(locks_C, stream_C));
#endif
    CUDA_CHECK(cudaStreamSynchronize(stream_A));
    CUDA_CHECK(cudaStreamSynchronize(stream_B));
    CUDA_CHECK(cudaStreamSynchronize(stream_C));
    CUDA_CHECK(cudaStreamDestroy(stream_A));
    CUDA_CHECK(cudaStreamDestroy(stream_B));
    CUDA_CHECK(cudaStreamDestroy(stream_C));
    CUDA_CHECK(cudaFreeAsync(z_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return {DensePoly::from_gpu_raw(Az_dev, r1cs.A.n_vars_row()),
            DensePoly::from_gpu_raw(Bz_dev, r1cs.B.n_vars_row()),
            DensePoly::from_gpu_raw(Cz_dev, r1cs.C.n_vars_row())};
}
