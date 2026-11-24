#include "ligero.hpp"

#include <bit>
#include <random>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/spdlog.h>

#include <cub/block/block_reduce.cuh>

#include "ntt.hpp"
#include "utils.cuh"

namespace {

#ifdef BN254_ENABLED
__forceinline__ __device__ auto shfl_xor_scalar(Scalar x, int lane) -> Scalar {
    Scalar res;
    res.limbs[0] = __shfl_xor_sync(0xffffffff, x.limbs[0], lane);
    res.limbs[1] = __shfl_xor_sync(0xffffffff, x.limbs[1], lane);
    res.limbs[2] = __shfl_xor_sync(0xffffffff, x.limbs[2], lane);
    res.limbs[3] = __shfl_xor_sync(0xffffffff, x.limbs[3], lane);
    return res;
}
#else
__forceinline__ __device__ auto shfl_xor_scalar(Scalar x, int lane) -> Scalar {
    return Scalar{static_cast<uint64_t>(
        __shfl_xor_sync(0xffffffff, scalar_to_ulli(x), lane))};
}
#endif

/**
 * Fast batched NTT using CUDA.
 *
 * Idea: GPU has max shared memory of 96KB per block, enough to host 8K of
 * Scalars. So let's first have some block kernel that does 8K NTT.
 */

constexpr size_t MAX_SHMEM_SIZE = 96L * 1024; // 96KB
#ifdef BN254_ENABLED
constexpr size_t MAX_SCALARS_PER_BLOCK = 2048;
#else
constexpr size_t MAX_SCALARS_PER_BLOCK = 8192;
#endif
static_assert(MAX_SCALARS_PER_BLOCK <= MAX_SHMEM_SIZE / sizeof(Scalar));

__forceinline__ __device__ void butterfly_ct(Scalar &x, Scalar &y,
                                             Scalar omega) {
    const auto tmp = y * omega;
    y = x - tmp;
    x = x + tmp;
}

template <size_t N_THREADS>
__launch_bounds__(N_THREADS) __global__
    void kernel_ntt_cuda(Scalar *__restrict__ x_, Scalar *__restrict__ omega_br,
                         size_t n) {

    // NOLINTBEGIN(*-avoid-c-arrays, *-reinterpret-cast)
    const size_t tid = threadIdx.x;

    size_t t = n / 2; // Stride of a butterfly operations
    size_t m = 1;     // Number of butterflies

    extern __shared__ Scalar shared[]; // NOLINT

    Scalar *__restrict__ x = x_ + blockIdx.x * n;

    // For large butterflies, do it in blocks over global memory
    for (; t >= MAX_SCALARS_PER_BLOCK; t /= 2, m *= 2) {
        for (size_t i = 0; i < m; i++) {
            const Scalar omega = omega_br[i];
            const size_t j_start = 2 * i * t, j_end = j_start + t;
            for (size_t j = j_start + tid; j < j_end; j += N_THREADS) {
                butterfly_ct(x[j], x[j + t], omega);
            }
        }
        __syncthreads();
    }

    // For butterflies in smaller strides, do it in shared memory in batches
    const size_t n_batches = m;
    m = 1; // Start with 1 butterfly per block
    const size_t batch_size = 2 * t;
    __syncthreads();

    for (size_t batch_i = 0; batch_i < n_batches;
         batch_i++, m = 1, t = MAX_SCALARS_PER_BLOCK / 2) {
        // Copy to shared memory
        for (size_t i = tid; i < batch_size; i += N_THREADS) {
            if (const size_t j = batch_i * batch_size + i; j < n) {
                shared[i] = x[j];
            }
        }
        __syncthreads();

        // Butterfly stride is larger than block size, so we do one butterfly at
        // a time in steps.
        for (; t >= N_THREADS; t /= 2, m *= 2) {
            for (size_t i = 0; i < m; i++) {
                const Scalar omega = omega_br[batch_i * m + i];
                const size_t j_start = 2 * i * t, j_end = j_start + t;
                for (size_t j = j_start + tid; j < j_end; j += N_THREADS) {
                    butterfly_ct(shared[j], shared[j + t], omega);
                }
            }
            __syncthreads();
        }
        // Butterfly stride is smaller than block size but still larger than
        // warp size. Do N_THREADS / t butterflies at a time in lock step.
        for (; t >= WARP_SIZE; t /= 2, m *= 2) {
            for (size_t i = tid / t; i < m; i += N_THREADS / t) {
                const Scalar omega = omega_br[batch_i * m + i];
                const size_t j = 2 * i * t + tid % t;
                butterfly_ct(shared[j], shared[j + t], omega);
            }
            __syncthreads();
        }

        // Butterfly is now smaller than warp size. Each warp does one or more
        // butterflies individually using warp shuffle instructions.
        for (size_t block_offset = 0, m_backup = m; block_offset < batch_size;
             block_offset += N_THREADS, m = m_backup, t = WARP_SIZE / 2) {
            Scalar local = shared[block_offset + tid];
            const auto sub_warp_butterfly_ct = [&]<size_t T>() {
                if (t == T) {
                    const Scalar omega =
                        omega_br[batch_i * m + (block_offset + tid) / (T * 2)];
                    const Scalar other = shfl_xor_scalar(local, T);
                    const bool lower = tid % (T * 2) < T;
                    const Scalar product = (lower ? other : local) * omega;
                    local = lower ? local + product : other - product;
                    t /= 2, m *= 2;
                }
            };
            sub_warp_butterfly_ct.template operator()<16>();
            sub_warp_butterfly_ct.template operator()<8>();
            sub_warp_butterfly_ct.template operator()<4>();
            sub_warp_butterfly_ct.template operator()<2>();
            sub_warp_butterfly_ct.template operator()<1>();
            __syncwarp();
            shared[block_offset + tid] = local;
        }

        __syncthreads();
        // Write back to global memory
        for (size_t i = tid; i < batch_size; i += N_THREADS) {
            if (const size_t j = batch_i * batch_size + i; j < n) {
                x[j] = shared[i];
            }
        }
    }
    // NOLINTEND(*-avoid-c-arrays, *-reinterpret-cast)
}

__global__ void kernel_fill_omega_br(Scalar *__restrict__ omega_br, size_t n) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) {
        const size_t log_n = 63 - __clzll(static_cast<long long>(n));
#ifdef BN254_ENABLED
        DEFINE_Q;
        BN254 x{BN254::GENERATOR}, y{1};
        _Pragma("unroll") for (size_t i = 0; i < N_WORDS; i++) {
            Word b = Q[i];
            size_t iters = N_BITS;
            if (i == 0) {
                b = (b - 1) >> log_n;
                iters -= log_n;
            }
            for (size_t j = 0; j < iters; j++) {
                if (b & 1) {
                    y *= x;
                }
                x *= x;
                b >>= 1;
            }
        }
        omega_br[idx] = y.pow(bit_reverse(idx, log_n - 1));
#else
        omega_br[idx] = Scalar::twiddle(n).pow(bit_reverse(idx, log_n - 1));
#endif
    }
}

/**
 * Fill omega_br on the GPU, caller is responsible for allocating memory.
 * @param n - size of the NTT
 * @param omega_br_device - pointer to the device memory
 */
void fill_omega_br(size_t n, Scalar *omega_br_dev,
                   cudaStream_t stream = cudaStreamPerThread) {
    constexpr size_t BLOCK_SIZE = 256;

    const size_t n_blocks = cdiv(n / 2, BLOCK_SIZE);
    kernel_fill_omega_br<<<n_blocks, BLOCK_SIZE, 0, stream>>>(omega_br_dev, n);
}

/**
 * Reference implementation of omega_br
 * @param n - size of the NTT
 * @return vector of size n/2
 */
auto fill_omega_br_cpu(size_t n) -> std::vector<Scalar> {
    const size_t log_n = clog2(n);
    const auto omega = Scalar::twiddle(n);
    std::vector<Scalar> omega_br(n / 2);
    for (size_t i = 0; i < n / 2; i++) {
        omega_br[i] = omega.pow(bit_reverse(i, log_n - 1));
    }
    return omega_br;
}

// From https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/
template <size_t TILE_DIM, size_t BLOCK_ROWS>
__global__
__launch_bounds__(TILE_DIM *BLOCK_ROWS) void kernel_transpose_scalars(
    const Scalar *__restrict__ in, Scalar *__restrict__ out, size_t n_rows,
    size_t n_cols) {
    __shared__ Scalar tile[TILE_DIM][TILE_DIM + 1]; // NOLINT

    size_t x = blockIdx.x * TILE_DIM + threadIdx.x;
    size_t y = blockIdx.y * TILE_DIM + threadIdx.y;
    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < n_cols && y + j < n_rows) {
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * n_cols + x];
        }
    }
    __syncthreads();
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;
    for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < n_rows && y + j < n_cols) {
            out[(y + j) * n_rows + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

#define COMBINE_ROWS_BLOCK_REDUCE

#ifdef COMBINE_ROWS_BLOCK_REDUCE
template <size_t N_THREADS>
__global__ __launch_bounds__(N_THREADS) void kernel_combine_rows(
    const Scalar *__restrict__ evals_transposed, const Scalar *__restrict__ x,
    Scalar *__restrict__ out, size_t n_rows) {
    // Every block works on a column.
    // TODO: every block can work on multiple columns for max reuse of shared x
    // vector.

    using BlockReduce = cub::BlockReduce<Scalar, N_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const Scalar *__restrict__ col = evals_transposed + blockIdx.x * n_rows;
    Scalar sum = Scalar::Consts::ZERO;
    for (size_t i = threadIdx.x; i < n_rows; i += N_THREADS) {
        sum += col[i] * x[i];
    }

    Scalar result = BlockReduce{temp_storage}.Sum(sum);
    if (threadIdx.x == 0) {
        out[blockIdx.x] = result;
    }
}
#else
__global__ void kernel_combine_rows_simple(
    const Scalar *__restrict__ evals_transposed, const Scalar *__restrict__ x,
    Scalar *__restrict__ out, size_t n_rows, size_t n_per_row) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_per_row) {
        Scalar sum = Scalar::Consts::ZERO;
        for (size_t i = 0; i < n_rows; i++) {
            sum += evals_transposed[idx * n_rows + i] * x[i];
        }
        out[idx] = sum;
    }
}
#endif

template <size_t N_THREADS>
__global__ __launch_bounds__(N_THREADS) void kernel_merkle_open_columns(
    const Scalar *__restrict__ evals_encoded_transposed,
    const uint8_t *__restrict__ hashes, const size_t *__restrict__ cols,
    uint8_t *__restrict__ output, size_t n_rows, size_t log2_n_cols) {
    // Each block is responsible for one column

    const size_t col_idx = cols[blockIdx.x];
    const size_t n_bytes_per_col =
        n_rows * sizeof(Scalar) + log2_n_cols * sizeof(Hash);
    // First, copy over the select encoded column
    uint8_t *out_col = output + blockIdx.x * n_bytes_per_col;
    for (size_t i = threadIdx.x; i < n_rows; i += N_THREADS) {
        reinterpret_cast<Scalar *>(out_col)[i] =
            evals_encoded_transposed[col_idx * n_rows + i];
    }
    // Next, copy over the hashes
    if (threadIdx.x >= sizeof(Hash)) {
        // One warp is more than enough for copying hashes
        // TODO: make this more efficient lol
        return;
    }
    size_t hash_idx = col_idx;
    const uint8_t *cur_layer = hashes;
    size_t cur_layer_size = 1 << log2_n_cols;
    uint8_t *out_hash = out_col + n_rows * sizeof(Scalar);
    while (cur_layer_size >= 2) {
        out_hash[threadIdx.x] =
            cur_layer[sizeof(Hash) * (hash_idx ^ 1) + threadIdx.x];
        cur_layer += sizeof(Hash) * cur_layer_size;
        cur_layer_size /= 2;
        hash_idx /= 2;
        out_hash += sizeof(Hash);
    }
}
} // namespace

// From blake3_cuda.cu

void blake3_hash_64_cuda(const uint8_t *msg_dev, uint8_t *out_dev, size_t n,
                         cudaStream_t stream);

void blake3_hash_multi_cuda(const uint8_t *msg_dev, uint8_t *out_dev, size_t n,
                            size_t m, cudaStream_t stream);

auto batch_encode_and_merklize_cuda(const LigeroSize &size,
                                    LigeroSecret &secret, const DensePoly &p,
                                    cudaStream_t stream) -> std::vector<Hash> {
    NamedRegionTimer timer{"batch_encode_and_merklize_cuda"};

    // const auto evals = p.evals();
    // secret.evals.resize(size.n_rows * size.n_per_row);
    // std::copy(evals.begin(), evals.end(), secret.evals.begin());
    // std::fill(secret.evals.begin() + static_cast<ssize_t>(evals.size()),
    //           secret.evals.end(), Scalar{0});
    const size_t n_evals = 1 << p.n_vars();
    constexpr size_t N_NTT_THREADS = 1024;
    constexpr size_t TILE_DIM = 32;
    constexpr size_t BLOCK_ROWS = 8;
    constexpr size_t MAX_SHARED_MEM = MAX_SCALARS_PER_BLOCK * sizeof(Scalar);

    Scalar *p_evals_padded_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&p_evals_padded_dev,
                               size.n_rows * size.n_per_row * sizeof(Scalar),
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(
        p_evals_padded_dev,
        p.has_gpu_evals() ? p.evals_gpu() : p.evals().data(),
        n_evals * sizeof(Scalar),
        p.has_gpu_evals() ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
        stream));
    CUDA_CHECK(cudaMemsetAsync(
        p_evals_padded_dev + n_evals, 0,
        (size.n_rows * size.n_per_row - n_evals) * sizeof(Scalar), stream));
    Scalar *omega_br_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&omega_br_dev, size.n_cols / 2 * sizeof(Scalar),
                               stream));
    fill_omega_br(size.n_cols, omega_br_dev, stream);
    Scalar *evals_encoded_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&evals_encoded_dev,
                               size.n_rows * size.n_cols * sizeof(Scalar),
                               stream));
    Scalar *evals_encoded_transposed_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&evals_encoded_transposed_dev,
                               size.n_rows * size.n_cols * sizeof(Scalar),
                               stream));
    CUDA_CHECK(cudaMemsetAsync(evals_encoded_dev, 0,
                               size.n_rows * size.n_cols * sizeof(Scalar),
                               stream));
    CUDA_CHECK(cudaMemcpy2DAsync(
        evals_encoded_dev, size.n_cols * sizeof(Scalar), p_evals_padded_dev,
        size.n_per_row * sizeof(Scalar), size.n_per_row * sizeof(Scalar),
        size.n_rows, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaFreeAsync(p_evals_padded_dev, stream));
    uint8_t *hashes_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&hashes_dev,
                               (2 * size.n_cols - 1) * sizeof(Hash), stream));
    Scalar *evals_transposed_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&evals_transposed_dev,
                               size.n_per_row * size.n_rows * sizeof(Scalar),
                               stream));
    // Transpose the evals -- just for combine_rows down the line
    {
        const dim3 grid(cdiv(size.n_per_row, TILE_DIM),
                        cdiv(size.n_rows, TILE_DIM));
        const dim3 block{TILE_DIM, BLOCK_ROWS};
        // By launching grid with n_per_row / TILE_DIM but launching
        // kernel_transpose_scalars with n_cols = n_cols, we are implicitly
        // transposing the left n_per_row columns in evals_encoded_dev ---
        // precisely what we've copied in from evals above.
        kernel_transpose_scalars<TILE_DIM, BLOCK_ROWS>
            <<<grid, block, 0, stream>>>(evals_encoded_dev,
                                         evals_transposed_dev, size.n_rows,
                                         size.n_cols);
    }
    // Perform NTT on each row
    CUDA_CHECK(cudaFuncSetAttribute(kernel_ntt_cuda<N_NTT_THREADS>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    MAX_SHARED_MEM));
    char stream_timer[sizeof(NamedRegionTimer)];
    cudaLaunchHostFunc(
        stream,
        [](void *data) {
            auto t = static_cast<NamedRegionTimer *>(data);
            new (t) NamedRegionTimer{"batch_encode"};
        },
        (void *)stream_timer);
    kernel_ntt_cuda<N_NTT_THREADS>
        <<<size.n_rows, N_NTT_THREADS, MAX_SHARED_MEM, stream>>>(
            evals_encoded_dev, omega_br_dev, size.n_cols);
    cudaLaunchHostFunc(
        stream,
        [](void *data) {
            auto t = static_cast<NamedRegionTimer *>(data);
            t->~NamedRegionTimer();
        },
        (void *)stream_timer);
    // Transpose the NTT results
    {
        const dim3 grid(cdiv(size.n_cols, TILE_DIM),
                        cdiv(size.n_rows, TILE_DIM));
        const dim3 block{TILE_DIM, BLOCK_ROWS};
        kernel_transpose_scalars<TILE_DIM, BLOCK_ROWS>
            <<<grid, block, 0, stream>>>(evals_encoded_dev,
                                         evals_encoded_transposed_dev,
                                         size.n_rows, size.n_cols);
    }
    cudaLaunchHostFunc(
        stream,
        [](void *data) {
            auto t = static_cast<NamedRegionTimer *>(data);
            new (t) NamedRegionTimer{"batch_merklize"};
        },
        (void *)stream_timer);
    // Compute hashes
    blake3_hash_multi_cuda(
        reinterpret_cast<uint8_t *>(evals_encoded_transposed_dev), hashes_dev,
        size.n_cols, size.n_rows * sizeof(Scalar), stream);
    size_t n_to_hash = size.n_cols;
    uint8_t *next_hashes_dev = hashes_dev;
    while (n_to_hash > 1) {
        uint8_t *tmp_hashes_dev = next_hashes_dev;
        next_hashes_dev += n_to_hash * sizeof(Hash);
        n_to_hash /= 2;
        blake3_hash_64_cuda(tmp_hashes_dev, next_hashes_dev, n_to_hash, stream);
    }
    cudaLaunchHostFunc(
        stream,
        [](void *data) {
            auto t = static_cast<NamedRegionTimer *>(data);
            t->~NamedRegionTimer();
        },
        (void *)stream_timer);
    std::vector<Hash> hashes(2 * size.n_cols - 1);
    CUDA_CHECK(cudaMemcpyAsync(hashes.data(), hashes_dev,
                               (2 * size.n_cols - 1) * sizeof(Hash),
                               cudaMemcpyDeviceToHost, stream));
    // secret.evals_encoded.resize(size.n_rows * size.n_cols);
    // CUDA_CHECK(cudaMemcpyAsync(secret.evals_encoded.data(),
    // evals_encoded_dev,
    //                            size.n_rows * size.n_cols * sizeof(Scalar),
    //                            cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(omega_br_dev, stream));
    CUDA_CHECK(cudaFreeAsync(evals_encoded_dev, stream));
    secret.evals_transposed_dev = std::shared_ptr<Scalar[]>{
        evals_transposed_dev,
        [](Scalar *p) { CUDA_CHECK(cudaFreeAsync(p, cudaStreamPerThread)); }};
    secret.evals_encoded_transposed_dev = std::shared_ptr<Scalar[]>{
        evals_encoded_transposed_dev,
        [](Scalar *p) { CUDA_CHECK(cudaFreeAsync(p, cudaStreamPerThread)); }};
    secret.hashes_dev = std::shared_ptr<uint8_t[]>{
        hashes_dev,
        [](uint8_t *p) { CUDA_CHECK(cudaFreeAsync(p, cudaStreamPerThread)); }};
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return hashes;
}

auto combine_rows_cuda(const LigeroSize &size, const LigeroSecret &secret,
                       std::span<const Scalar> x, cudaStream_t stream)
    -> std::vector<Scalar> {
    NamedRegionTimer timer{"combine_rows_cuda"};

    constexpr size_t N_THREADS = 256;

    char stream_timer[sizeof(NamedRegionTimer)];
    cudaLaunchHostFunc(
        stream,
        [](void *data) {
            auto t = static_cast<NamedRegionTimer *>(data);
            new (t) NamedRegionTimer{"ligero_combine_rows"};
        },
        (void *)stream_timer);
    Scalar *x_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&x_dev, size.n_rows * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMemcpyAsync(x_dev, x.data(), size.n_rows * sizeof(Scalar),
                               cudaMemcpyHostToDevice, stream));
    Scalar *out_dev = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&out_dev, size.n_per_row * sizeof(Scalar), stream));
#ifdef COMBINE_ROWS_BLOCK_REDUCE
    const size_t n_blocks = size.n_per_row;
    kernel_combine_rows<N_THREADS><<<n_blocks, N_THREADS, 0, stream>>>(
        secret.evals_transposed_dev.get(), x_dev, out_dev, size.n_rows);
#else
    const size_t n_blocks = cdiv(size.n_per_row, N_THREADS);
    kernel_combine_rows_simple<<<n_blocks, N_THREADS, 0, stream>>>(
        secret.evals_transposed_dev.get(), x_dev, out_dev, size.n_rows,
        size.n_per_row);
#endif
    std::vector<Scalar> out(size.n_per_row);
    cudaLaunchHostFunc(
        stream,
        [](void *data) {
            auto t = static_cast<NamedRegionTimer *>(data);
            t->~NamedRegionTimer();
        },
        (void *)stream_timer);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), out_dev,
                               size.n_per_row * sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(x_dev, stream));
    CUDA_CHECK(cudaFreeAsync(out_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

void prove_merkle_open_columns_cuda(ProverTranscript &pt, std::string label,
                                    const LigeroSize &size,
                                    const LigeroSecret &secret,
                                    std::span<const size_t> cols,
                                    cudaStream_t stream) {
    NamedRegionTimer timer{"prove_merkle_open_columns_cuda"};
    constexpr size_t N_THREADS = 256;

    size_t *cols_dev = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&cols_dev, cols.size() * sizeof(size_t), stream));
    CUDA_CHECK(cudaMemcpyAsync(cols_dev, cols.data(),
                               cols.size() * sizeof(size_t),
                               cudaMemcpyHostToDevice, stream));
    const size_t log2_n_cols = clog2(size.n_cols);
    const size_t n_bytes_per_col =
        size.n_rows * sizeof(Scalar) + log2_n_cols * sizeof(Hash);
    uint8_t *output_dev = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&output_dev, cols.size() * n_bytes_per_col, stream));
    kernel_merkle_open_columns<N_THREADS>
        <<<cols.size(), N_THREADS, 0, stream>>>(
            secret.evals_encoded_transposed_dev.get(), secret.hashes_dev.get(),
            cols_dev, output_dev, size.n_rows, log2_n_cols);
    std::vector<uint8_t> output(cols.size() * n_bytes_per_col);
    CUDA_CHECK(cudaMemcpyAsync(output.data(), output_dev,
                               cols.size() * n_bytes_per_col,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(output_dev, stream));
    CUDA_CHECK(cudaFreeAsync(cols_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::span<const uint8_t> output_span{output};

    for (size_t i_col = 0; i_col < cols.size(); i_col++) {
        const auto col = cols[i_col];
        const auto col_vals = output_span.subspan(i_col * n_bytes_per_col,
                                                  size.n_rows * sizeof(Scalar));
        const auto hash_bytes = output_span.subspan(
            i_col * n_bytes_per_col + size.n_rows * sizeof(Scalar),
            log2_n_cols * sizeof(Hash));
        pt.send_commit(fmt::format("{}_merkle_open_col_{}", label, col),
                       std::vector<uint8_t>(col_vals.begin(), col_vals.end()));
        pt.send_commit(
            fmt::format("{}_merkle_open_col_{}_hash", label, col),
            std::vector<uint8_t>(hash_bytes.begin(), hash_bytes.end()));
    }
}

TEST_CASE("Prefill omega_br", "[ntt-cuda]") {
    const size_t log_n = 4;
    const size_t n = 1 << log_n;

    std::vector<Scalar> omega_br_cpu = fill_omega_br_cpu(n);
    std::vector<Scalar> omega_br_gpu(n / 2);
    Scalar *omega_br_gpu_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&omega_br_gpu_dev, n / 2 * sizeof(Scalar)));
    fill_omega_br(n, omega_br_gpu_dev);
    CUDA_CHECK(cudaMemcpy(omega_br_gpu.data(), omega_br_gpu_dev,
                          n / 2 * sizeof(Scalar), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(omega_br_gpu_dev));
    CHECK(omega_br_cpu == omega_br_gpu);
}

TEST_CASE("NTT on CUDA", "[ntt-cuda]") {
    for (size_t n = 1; n <= 4 * MAX_SCALARS_PER_BLOCK; n *= 2) {
        std::mt19937 gen{42};
        std::vector<Scalar> input(n);
        std::vector<Scalar> output(n);
        std::generate(input.begin(), input.end(),
                      [&]() { return Scalar::random(gen); });
        ntt(input, n, output);

        Scalar *x_device = nullptr;
        CUDA_CHECK(cudaMalloc(&x_device, n * sizeof(Scalar)));
        CUDA_CHECK(cudaMemcpy(x_device, input.data(), n * sizeof(Scalar),
                              cudaMemcpyHostToDevice));
        Scalar *omega_br_device = nullptr;
        CUDA_CHECK(cudaMalloc(&omega_br_device, n / 2 * sizeof(Scalar)));
        fill_omega_br(n, omega_br_device);

        constexpr size_t N_THREADS = 1024;
        constexpr size_t MAX_SHARED_MEM =
            MAX_SCALARS_PER_BLOCK * sizeof(Scalar);

        CUDA_CHECK(cudaFuncSetAttribute(
            kernel_ntt_cuda<N_THREADS>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_SHARED_MEM));
        kernel_ntt_cuda<N_THREADS>
            <<<1, N_THREADS, MAX_SHARED_MEM>>>(x_device, omega_br_device, n);
        std::vector<Scalar> output_gpu(n);
        CUDA_CHECK(cudaMemcpy(output_gpu.data(), x_device, n * sizeof(Scalar),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(x_device));
        CUDA_CHECK(cudaFree(omega_br_device));
        CHECK(output == output_gpu);
    }
}

TEST_CASE("Batch encode and merklize on CUDA", "[ntt-cuda]") {
    const LigeroSize size{
        .n_rows = 1 << 8, .n_per_row = 1 << 15, .n_cols = 1 << 16};
    std::mt19937 gen{42};
    // LigeroSecret secret;
    std::vector<Scalar> p_evals(size.n_rows * size.n_per_row);
    std::generate(p_evals.begin(), p_evals.end(),
                  [&]() { return Scalar::random(gen); });
    const DensePoly p{std::move(p_evals)};
    LigeroSecret secret;

    const auto hashes_cpu = [&] {
        NamedRegionTimer timer{"batch_encode_and_merklize_cpu"};
        return batch_encode_and_merklize(size, secret, p);
    }();
    const auto hashes_gpu = [&] {
        NamedRegionTimer timer{"batch_encode_and_merklize_cuda"};
        return batch_encode_and_merklize_cuda(size, secret, p,
                                              cudaStreamPerThread);
    }();
    CHECK(hashes_cpu == hashes_gpu);
}

TEST_CASE("Transpose scalars", "[ntt-cuda]") {
    constexpr size_t TILE_DIM = 32;
    constexpr size_t BLOCK_ROWS = 8;

    const size_t n_rows = 1 << 10;
    const size_t n_cols = 1 << 17;

    std::mt19937 gen{42};
    std::vector<Scalar> input(n_rows * n_cols);
    std::vector<Scalar> output(n_rows * n_cols);
    std::generate(input.begin(), input.end(),
                  [&]() { return Scalar::random(gen); });
    // CPU transpose
    for (size_t i = 0; i < n_rows; i++) {
        for (size_t j = 0; j < n_cols; j++) {
            output[j * n_rows + i] = input[i * n_cols + j];
        }
    }
    // CUDA transpose
    Scalar *input_dev = nullptr;
    Scalar *output_dev = nullptr;
    std::vector<Scalar> output_gpu(n_rows * n_cols);

    CUDA_CHECK(cudaMalloc(&input_dev, n_rows * n_cols * sizeof(Scalar)));
    CUDA_CHECK(cudaMalloc(&output_dev, n_rows * n_cols * sizeof(Scalar)));
    CUDA_CHECK(cudaMemcpy(input_dev, input.data(),
                          n_rows * n_cols * sizeof(Scalar),
                          cudaMemcpyHostToDevice));
    const dim3 grid{cdiv(n_cols, TILE_DIM), cdiv(n_rows, TILE_DIM)};
    const dim3 block{TILE_DIM, BLOCK_ROWS};
    kernel_transpose_scalars<TILE_DIM, BLOCK_ROWS>
        <<<grid, block>>>(input_dev, output_dev, n_rows, n_cols);
    CUDA_CHECK(cudaMemcpy(output_gpu.data(), output_dev,
                          n_rows * n_cols * sizeof(Scalar),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(input_dev));
    CUDA_CHECK(cudaFree(output_dev));
    CHECK(output == output_gpu);
}
