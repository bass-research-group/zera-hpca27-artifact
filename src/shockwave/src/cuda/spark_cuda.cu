#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda_profiler_api.h>

#include "field.hpp"
#include "poly.hpp"
#include "spark.hpp"
#include "utils.cuh"

// Defined in spark.cpp
auto cubic_interpolate(const Scalar &p0, const Scalar &p1, const Scalar &p2,
                       const Scalar &p3, const Scalar &x) -> Scalar;

namespace {

template <typename T, typename D, typename... Ts>
void append_vectors_to(D &dest, T first, Ts... rest) {
    dest.insert(dest.end(), first.begin(), first.end());
    if constexpr (sizeof...(rest) > 0) {
        append_vectors_to(dest, rest...);
    }
}

template <typename T, typename... Ts>
auto join_vectors(T first, Ts... rest) -> std::vector<typename T::value_type> {
    std::vector<typename T::value_type> result;
    result.reserve(first.size() + (... + rest.size()));
    append_vectors_to(result, first, rest...);
    return result;
}

struct CubicReductionKernelCtx {
    const Scalar *a;
    const Scalar *b;
    const Scalar *c;
    Scalar lp0;
#ifdef BN254_ENABLED
    uint32_t lock_lp0;
#endif
    Scalar lp2;
#ifdef BN254_ENABLED
    uint32_t lock_lp2;
#endif
    Scalar lp3;
#ifdef BN254_ENABLED
    uint32_t lock_lp3;
#endif
};

template <size_t N_WARPS>
__launch_bounds__(N_WARPS *WARP_SIZE) __global__
    void kernel_cubic_reduce(size_t half, CubicReductionKernelCtx *ctxs) {
    // NOLINTBEGIN(*-reinterpret-cast, *-avoid-c-arrays)

    struct LP023 {
        Scalar lp0, lp2, lp3;
    };
    const auto reduce_op = [](const LP023 &a, const LP023 &b) {
        return LP023{a.lp0 + b.lp0, a.lp2 + b.lp2, a.lp3 + b.lp3};
    };

    using BlockReduce = cub::BlockReduce<LP023, N_WARPS * WARP_SIZE>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    CubicReductionKernelCtx *ctx = ctxs + blockIdx.y;
    const Scalar *a = ctx->a;
    const Scalar *b = ctx->b;
    const Scalar *c = ctx->c;
    LP023 lp023{Scalar{0}, Scalar{0}, Scalar{0}};
    if (idx < half) {
        lp023.lp0 = a[idx] * b[idx] * c[idx];
        const Scalar a2 = a[idx + half] + a[idx + half] - a[idx],
                     b2 = b[idx + half] + b[idx + half] - b[idx],
                     c2 = c[idx + half] + c[idx + half] - c[idx];
        lp023.lp2 = a2 * b2 * c2;
        const Scalar a3 = a2 + a[idx + half] - a[idx],
                     b3 = b2 + b[idx + half] - b[idx],
                     c3 = c2 + c[idx + half] - c[idx];
        lp023.lp3 = a3 * b3 * c3;
    }
    LP023 block_sum = BlockReduce(temp_storage).Reduce(lp023, reduce_op);

    if (threadIdx.x == 0) {
        atomic_scalar_add(&ctx->lp0, block_sum.lp0);
        atomic_scalar_add(&ctx->lp2, block_sum.lp2);
        atomic_scalar_add(&ctx->lp3, block_sum.lp3);
    }
    // NOLINTEND(*-reinterpret-cast, *-avoid-c-arrays)
}

__global__ void kernel_hash_init_audit_ts(Scalar gamma_1, Scalar gamma_2,
                                          const Scalar *__restrict__ mem,
                                          const uint64_t *__restrict__ audit_ts,
                                          Scalar *__restrict__ init_ts_evals,
                                          Scalar *__restrict__ audit_ts_evals,
                                          size_t n_memcheck_cells) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_memcheck_cells) {
        const auto hash = [&](auto a, auto b, auto c) {
            return (a * gamma_1 + b) * gamma_1 + c - gamma_2;
        };
        init_ts_evals[idx] = hash(Scalar{idx}, mem[idx], Scalar{0});
        audit_ts_evals[idx] =
            hash(Scalar{idx}, mem[idx], Scalar{audit_ts[idx]});
    }
}

__global__ void kernel_hash_read_write_ts(Scalar gamma_1, Scalar gamma_2,
                                          const uint64_t *__restrict__ op_addrs,
                                          const uint64_t *__restrict__ read_ts,
                                          const Scalar *__restrict__ e,
                                          Scalar *__restrict__ read_ts_evals,
                                          Scalar *__restrict__ write_ts_evals,
                                          size_t n_memcheck_ops) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_memcheck_ops) {
        const auto hash = [&](auto a, auto b, auto c) {
            return (a * gamma_1 + b) * gamma_1 + c - gamma_2;
        };
        read_ts_evals[idx] =
            hash(Scalar{op_addrs[idx]}, e[idx], Scalar{read_ts[idx]});
        write_ts_evals[idx] =
            hash(Scalar{op_addrs[idx]}, e[idx], Scalar{read_ts[idx] + 1});
    }
}

__global__ void kernel_product_circuit(const Scalar *__restrict__ lhs,
                                       const Scalar *__restrict__ rhs,
                                       Scalar *__restrict__ new_lhs,
                                       Scalar *__restrict__ new_rhs,
                                       size_t half) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < half) {
        new_lhs[idx] = lhs[idx] * rhs[idx];
        new_rhs[idx] = lhs[idx + half] * rhs[idx + half];
    }
}

template <size_t N_THREADS>
__launch_bounds__(N_THREADS) __global__
    void kernel_evaluate_dot_product_circuit(const Scalar *eq_row_evals,
                                             const Scalar *eq_col_evals,
                                             const Scalar *val_evals,
                                             Scalar *result_global, size_t n) {
    // NOLINTBEGIN(*-reinterpret-cast, *-avoid-c-arrays)
    using BlockReduce = cub::BlockReduce<Scalar, N_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    Scalar result{0};
    if (idx < n) {
        result += eq_row_evals[idx] * eq_col_evals[idx] * val_evals[idx];
    }
    Scalar block_sum = BlockReduce(temp_storage).Sum(result);

    if (threadIdx.x == 0) {
        atomic_scalar_add(result_global, block_sum);
    }
    // NOLINTEND(*-reinterpret-cast, *-avoid-c-arrays)
}

__global__ void kernel_lookup(const Scalar *lookup, const uint64_t *index,
                              Scalar *output, size_t n) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = lookup[index[idx]];
    }
}

template <size_t N_THREADS, typename T>
__launch_bounds__(N_THREADS) __global__
    void kernel_reduce_scalar_scalar(const Scalar *a, const T *b,
                                     Scalar *result_global, size_t n) {
    // NOLINTBEGIN(*-reinterpret-cast, *-avoid-c-arrays)
    using BlockReduce = cub::BlockReduce<Scalar, N_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    Scalar result{0};
    if (idx < n) {
        result += a[idx] * Scalar{b[idx]};
    }
    Scalar block_sum = BlockReduce(temp_storage).Sum(result);
    if (threadIdx.x == 0) {
        atomic_scalar_add(result_global, block_sum);
    }
    // NOLINTEND(*-reinterpret-cast, *-avoid-c-arrays)
}

} // namespace

__global__ void kernel_bound_top_var(size_t half, Scalar **evalss, Scalar r) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    Scalar *evals = evalss[blockIdx.y];
    if (idx < half) {
        evals[idx] += r * (evals[idx + half] - evals[idx]);
    }
}

void build_dot_product_circuit_cuda(
    std::vector<DotProductCircuit> &dot_prods,
    std::span<const DensePoly> e_rows, std::span<const DensePoly> e_cols,
    std::span<const std::vector<Scalar>> mc_vals, std::span<const Scalar> v,
    size_t n_memcheck_ops, cudaStream_t stream) {

    const size_t batch_size = e_rows.size();

    dot_prods.resize(batch_size * 2);
    cilk_for (size_t i = 0; i < batch_size; i++) {
        const Scalar *e_row = e_rows[i].evals_gpu();
        const Scalar *e_col = e_cols[i].evals_gpu();
        const Scalar *val = mc_vals[i].data();
        const size_t half = n_memcheck_ops / 2;
        const size_t n_vars = clog2(half);
        const auto copy_half = [&](const Scalar *src,
                                   cudaMemcpyKind kind =
                                       cudaMemcpyDeviceToDevice) {
            Scalar *dst_dev = nullptr;
            CUDA_CHECK(
                cudaMallocAsync(&dst_dev, half * sizeof(Scalar), stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_dev, src, half * sizeof(Scalar),
                                       kind, stream));
            return dst_dev;
        };
        DotProductCircuit &l = dot_prods[2 * i], &r = dot_prods[2 * i + 1];
        l.e_col = DensePoly::from_gpu_raw(copy_half(e_col), n_vars);
        l.e_row = DensePoly::from_gpu_raw(copy_half(e_row), n_vars);
        l.val = DensePoly::from_gpu_raw(copy_half(val, cudaMemcpyHostToDevice),
                                        n_vars);
        r.e_row = DensePoly::from_gpu_raw(copy_half(e_row + half), n_vars);
        r.e_col = DensePoly::from_gpu_raw(copy_half(e_col + half), n_vars);
        r.val = DensePoly::from_gpu_raw(
            copy_half(val + half, cudaMemcpyHostToDevice), n_vars);
        // EXPECT(l.evaluate() + r.evaluate() == v[i]);
    }
}

void construct_hash_circuit_batched_cuda(
    HashCircuitBatched &hash_circuit, const HashParams &hash,
    const BatchedMemcheck &mc, // Memory check time stamps
    const DensePoly &mem,      // Memory cell values at the time
    const std::vector<DensePoly> &e,
    cudaStream_t stream = cudaStreamPerThread) {

    const size_t n_memcheck_cells = 1ULL << mem.n_vars();
    const size_t n_vars_init_audit_ts = clog2(n_memcheck_cells);
    const size_t n_memcheck_ops = mc.op_addrs[0].size();
    const size_t n_vars_read_write_ts = clog2(n_memcheck_ops);
    const size_t batch_size = e.size();
    hash_circuit.read_ts.resize(batch_size);
    hash_circuit.write_ts.resize(batch_size);

    uint64_t *audit_ts_dev = nullptr;
    Scalar *init_ts_evals_dev = nullptr;
    Scalar *audit_ts_evals_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&audit_ts_dev,
                               mc.audit_ts.size() * sizeof(uint64_t), stream));
    CUDA_CHECK(cudaMallocAsync(&init_ts_evals_dev,
                               n_memcheck_cells * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMallocAsync(&audit_ts_evals_dev,
                               n_memcheck_cells * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMemcpyAsync(audit_ts_dev, mc.audit_ts.data(),
                               mc.audit_ts.size() * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, stream));
    {
        constexpr size_t N_THREADS = 256;
        kernel_hash_init_audit_ts<<<cdiv(n_memcheck_cells, N_THREADS),
                                    N_THREADS, 0, stream>>>(
            hash.gamma_1, hash.gamma_2, mem.evals_gpu(), audit_ts_dev,
            init_ts_evals_dev, audit_ts_evals_dev, n_memcheck_cells);
        hash_circuit.init_ts =
            DensePoly::from_gpu_raw(init_ts_evals_dev, n_vars_init_audit_ts);
        hash_circuit.audit_ts =
            DensePoly::from_gpu_raw(audit_ts_evals_dev, n_vars_init_audit_ts);
    }
    std::vector<cudaStream_t> streams(batch_size);
    for (size_t i = 0; i < batch_size; i++) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }
    std::vector<uint64_t *> op_addrs_dev(batch_size);
    std::vector<uint64_t *> op_read_ts_dev(batch_size);
    // std::vector<Scalar *> e_dev(batch_size);
    for (size_t b = 0; b < batch_size; b++) {
        Scalar *read_ts_evals_dev = nullptr;
        Scalar *write_ts_evals_dev = nullptr;
        CUDA_CHECK(cudaMallocAsync(
            &read_ts_evals_dev, n_memcheck_ops * sizeof(Scalar), streams[b]));
        CUDA_CHECK(cudaMallocAsync(
            &write_ts_evals_dev, n_memcheck_ops * sizeof(Scalar), streams[b]));
        CUDA_CHECK(cudaMallocAsync(&op_addrs_dev[b],
                                   mc.op_addrs[b].size() * sizeof(uint64_t),
                                   streams[b]));
        CUDA_CHECK(cudaMallocAsync(&op_read_ts_dev[b],
                                   mc.read_ts[b].size() * sizeof(uint64_t),
                                   streams[b]));
        CUDA_CHECK(cudaMemcpyAsync(op_addrs_dev[b], mc.op_addrs[b].data(),
                                   mc.op_addrs[b].size() * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, streams[b]));
        CUDA_CHECK(cudaMemcpyAsync(op_read_ts_dev[b], mc.read_ts[b].data(),
                                   mc.read_ts[b].size() * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, streams[b]));
        e[b].ensure_on_gpu(streams[b]);
        {
            constexpr size_t N_THREADS = 256;
            kernel_hash_read_write_ts<<<cdiv(n_memcheck_ops, N_THREADS),
                                        N_THREADS, 0, streams[b]>>>(
                hash.gamma_1, hash.gamma_2, op_addrs_dev[b], op_read_ts_dev[b],
                e[b].evals_gpu(), read_ts_evals_dev, write_ts_evals_dev,
                n_memcheck_ops);
        }
        hash_circuit.read_ts[b] =
            DensePoly::from_gpu_raw(read_ts_evals_dev, n_vars_read_write_ts);
        hash_circuit.write_ts[b] =
            DensePoly::from_gpu_raw(write_ts_evals_dev, n_vars_read_write_ts);
    }
    for (size_t i = 0; i < batch_size; i++) {
        CUDA_CHECK(cudaFreeAsync(op_addrs_dev[i], streams[i]));
        CUDA_CHECK(cudaFreeAsync(op_read_ts_dev[i], streams[i]));
        CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    CUDA_CHECK(cudaFreeAsync(audit_ts_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void construct_product_circuit_cuda(ProductCircuit &pc, const DensePoly &vals,
                                    cudaStream_t stream = cudaStreamPerThread) {
    Scalar *vals_evals_dev = vals.evals_gpu();
    size_t n_vars = vals.n_vars() - 1;
    size_t half = 1 << n_vars;
    Scalar *lhs_evals_dev = nullptr, *rhs_evals_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&lhs_evals_dev, half * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMallocAsync(&rhs_evals_dev, half * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMemcpyAsync(lhs_evals_dev, vals_evals_dev,
                               half * sizeof(Scalar), cudaMemcpyDeviceToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(rhs_evals_dev, vals_evals_dev + half,
                               half * sizeof(Scalar), cudaMemcpyDeviceToDevice,
                               stream));
    pc.lhs.emplace_back(DensePoly::from_gpu_raw(lhs_evals_dev, n_vars));
    pc.rhs.emplace_back(DensePoly::from_gpu_raw(rhs_evals_dev, n_vars));
    while (half > 1) {
        half /= 2;
        n_vars--;
        Scalar *new_lhs_evals_dev = nullptr, *new_rhs_evals_dev = nullptr;
        CUDA_CHECK(
            cudaMallocAsync(&new_lhs_evals_dev, half * sizeof(Scalar), stream));
        CUDA_CHECK(
            cudaMallocAsync(&new_rhs_evals_dev, half * sizeof(Scalar), stream));
        {
            constexpr size_t N_THREADS = 256;
            kernel_product_circuit<<<cdiv(half, N_THREADS), N_THREADS, 0,
                                     stream>>>(lhs_evals_dev, rhs_evals_dev,
                                               new_lhs_evals_dev,
                                               new_rhs_evals_dev, half);
        }
        pc.lhs.emplace_back(DensePoly::from_gpu_raw(new_lhs_evals_dev, n_vars));
        pc.rhs.emplace_back(DensePoly::from_gpu_raw(new_rhs_evals_dev, n_vars));
        lhs_evals_dev = new_lhs_evals_dev;
        rhs_evals_dev = new_rhs_evals_dev;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

auto evaluate_dot_product_circuit_cuda(const DotProductCircuit &dpc,
                                       cudaStream_t stream) -> Scalar {
    Scalar *result_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&result_dev, REDUCER_SIZE, stream));
    CUDA_CHECK(cudaMemsetAsync(result_dev, 0, REDUCER_SIZE, stream));
    {
        constexpr size_t N_THREADS = 1024;
        const size_t n = 1ULL << dpc.e_row.n_vars();
        kernel_evaluate_dot_product_circuit<N_THREADS>
            <<<cdiv(n, N_THREADS), N_THREADS, 0, stream>>>(
                dpc.e_row.evals_gpu(), dpc.e_col.evals_gpu(),
                dpc.val.evals_gpu(), result_dev, n);
    }
    Scalar result;
    CUDA_CHECK(cudaMemcpyAsync(&result, result_dev, sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(result_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return result;
}

auto fill_poly_lookup_cuda(size_t batch_size,
                           std::span<uint64_t *const> op_addrs_dev,
                           const DensePoly &eq_r_evals, size_t n_memcheck_ops,
                           Scalar *poly_lookup_dev, cudaStream_t stream)
    -> std::vector<DensePoly> {
    std::vector<DensePoly> es(batch_size);
    for (size_t i = 0; i < batch_size; i++) {
        Scalar *e_dev = nullptr;
        CUDA_CHECK(
            cudaMallocAsync(&e_dev, n_memcheck_ops * sizeof(Scalar), stream));
        {
            constexpr size_t N_THREADS = 256;
            kernel_lookup<<<cdiv(n_memcheck_ops, N_THREADS), N_THREADS, 0,
                            stream>>>(eq_r_evals.evals_gpu(), op_addrs_dev[i],
                                      e_dev, n_memcheck_ops);
        }
        CUDA_CHECK(cudaMemcpyAsync(poly_lookup_dev + i * n_memcheck_ops, e_dev,
                                   n_memcheck_ops * sizeof(Scalar),
                                   cudaMemcpyDeviceToDevice, stream));
        es[i] = DensePoly::from_gpu_raw(e_dev, clog2(n_memcheck_ops));
    }
    return es;
}

auto build_poly_lookup_cuda(std::span<const std::vector<uint64_t>> row_op_addrs,
                            std::span<const std::vector<uint64_t>> col_op_addrs,
                            const DensePoly &eq_rx_evals,
                            const DensePoly &eq_ry_evals, size_t n_memcheck_ops,
                            size_t batch_size,
                            cudaStream_t stream = cudaStreamPerThread)
    -> std::tuple<DensePoly, std::vector<DensePoly>, std::vector<DensePoly>> {
    NamedRegionTimer timer{"spark_build_poly_lookup_cuda"};
    Scalar *poly_lookup_dev = nullptr;
    const size_t n_merged_terms = 2 * batch_size * n_memcheck_ops;
    const size_t n_poly_lookup_terms = next_power_of_two(n_merged_terms);
    CUDA_CHECK(cudaMallocAsync(&poly_lookup_dev,
                               n_poly_lookup_terms * sizeof(Scalar), stream));
    CUDA_CHECK(cudaMemsetAsync(poly_lookup_dev, 0,
                               n_poly_lookup_terms * sizeof(Scalar), stream));
    std::vector<uint64_t *> row_op_addrs_dev(batch_size);
    std::vector<uint64_t *> col_op_addrs_dev(batch_size);
    for (size_t b = 0; b < batch_size; b++) {
        CUDA_CHECK(cudaMallocAsync(&row_op_addrs_dev[b],
                                   row_op_addrs[b].size() * sizeof(uint64_t),
                                   stream));
        CUDA_CHECK(cudaMallocAsync(&col_op_addrs_dev[b],
                                   col_op_addrs[b].size() * sizeof(uint64_t),
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(row_op_addrs_dev[b], row_op_addrs[b].data(),
                                   row_op_addrs[b].size() * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(col_op_addrs_dev[b], col_op_addrs[b].data(),
                                   col_op_addrs[b].size() * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    const auto e_rows =
        fill_poly_lookup_cuda(batch_size, row_op_addrs_dev, eq_rx_evals,
                              n_memcheck_ops, poly_lookup_dev, stream);
    const auto e_cols = fill_poly_lookup_cuda(
        batch_size, col_op_addrs_dev, eq_ry_evals, n_memcheck_ops,
        poly_lookup_dev + n_memcheck_ops * batch_size, stream);
    // Clean up
    for (size_t b = 0; b < batch_size; b++) {
        CUDA_CHECK(cudaFreeAsync(row_op_addrs_dev[b], stream));
        CUDA_CHECK(cudaFreeAsync(col_op_addrs_dev[b], stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return {
        DensePoly::from_gpu_raw(poly_lookup_dev, clog2(n_poly_lookup_terms)),
        std::move(e_rows), std::move(e_cols)};
}

auto prove_sumcheck_cubic_batched_cuda(
    ProverTranscript &pt, const std::string &label, Scalar claim,
    std::span<DensePoly *> a_par, std::span<DensePoly *> b_par,
    DensePoly &c_par, std::span<DensePoly *> a_seq,
    std::span<DensePoly *> b_seq, std::span<DensePoly *> c_seq,
    std::span<const Scalar> coeffs, cudaStream_t stream)
    -> std::vector<Scalar> {

    // Used for filtering in ncu
    static size_t n_invocations = 0;

    const size_t n_vars = c_par.n_vars();

    // Sanity check
    EXPECT(a_par.size() == b_par.size());
    EXPECT(a_seq.size() == b_seq.size() && b_seq.size() == c_seq.size());

    const size_t n_polys = a_par.size() + b_par.size() + a_seq.size() +
                           b_seq.size() + c_seq.size() + 1 /* c_par */;
    // Scalar *polys_dev = nullptr;
    size_t n_terms = 1 << n_vars;
    // CUDA_CHECK(cudaMallocAsync(&polys_dev, n_polys * n_terms *
    // sizeof(Scalar),
    //                            stream));

    std::vector<Scalar *> a_par_dev, b_par_dev, a_seq_dev, b_seq_dev, c_seq_dev;
    Scalar *c_par_dev = nullptr;
    const auto copy_poly_to_dev = [&](DensePoly *p, Scalar *&dst) {
        p->ensure_on_gpu(stream);
        dst = p->evals_gpu();
    };
    const auto copy_polys_to_dev = [&](std::span<DensePoly *> &polys,
                                       std::vector<Scalar *> &dsts) {
        dsts.resize(polys.size());
        for (size_t i = 0; i < polys.size(); i++) {
            EXPECT(polys[i]->n_vars() == n_vars);
            copy_poly_to_dev(polys[i], dsts[i]);
        }
    };
    copy_polys_to_dev(a_par, a_par_dev);
    copy_polys_to_dev(b_par, b_par_dev);
    copy_polys_to_dev(a_seq, a_seq_dev);
    copy_polys_to_dev(b_seq, b_seq_dev);
    copy_polys_to_dev(c_seq, c_seq_dev);
    copy_poly_to_dev(&c_par, c_par_dev);

    EXPECT(coeffs.size() == a_par.size() + a_seq.size());
    const size_t n_par = a_par.size(), n_seq = a_seq.size();

    std::vector<CubicReductionKernelCtx> cubic_reduction_ctxs(n_par + n_seq);
    CubicReductionKernelCtx *cubic_reduction_ctxs_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(
        &cubic_reduction_ctxs_dev,
        (n_par + n_seq) * sizeof(CubicReductionKernelCtx), stream));

    std::vector<Scalar *> evalss{2 * n_par + 3 * n_seq + 1 /* c_par */};
    Scalar **evalss_dev = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&evalss_dev, evalss.size() * sizeof(Scalar *), stream));
    for (size_t i = 0; i < n_par; i++) {
        evalss[0 * n_par + i] = a_par_dev[i];
        evalss[1 * n_par + i] = b_par_dev[i];
    }
    for (size_t i = 0; i < n_seq; i++) {
        evalss[2 * n_par + 0 * n_seq + i] = a_seq_dev[i];
        evalss[2 * n_par + 1 * n_seq + i] = b_seq_dev[i];
        evalss[2 * n_par + 2 * n_seq + i] = c_seq_dev[i];
    }
    evalss[2 * n_par + 3 * n_seq] = c_par_dev;
    CUDA_CHECK(cudaMemcpyAsync(
        static_cast<void *>(evalss_dev), static_cast<void *>(evalss.data()),
        evalss.size() * sizeof(Scalar *), cudaMemcpyHostToDevice, stream));

    // The random vector the verifier has given us so far
    std::vector<Scalar> rs;
    for (size_t round = 0; round < n_vars; round++) {

        // Compute the univariate polynomial
        //   p(x_round) = sum_{x in {0,1}^{n_vars-round-1}} f(rs, x_round,
        //   x)
        // where f(x) = sum_{i=0}^{n_par-1} coeff[i]
        //                 * a_par[i](x) * b_bar[i](x) * c_par(x)
        //            + sum_{i=0}^{n_seq-1} coeff[n_par + i]
        //                 * a_seq[i](x) * b_seq[i](x) * c_seq[i](x)

        Scalar p0{0}, p2{0}, p3{0};
        const size_t half = n_terms / 2;

        for (size_t i = 0; i < n_par + n_seq; i++) {
            CubicReductionKernelCtx &ctx = cubic_reduction_ctxs[i];
            ctx.a = (i < n_par ? a_par_dev[i] : a_seq_dev[i - n_par]);
            ctx.b = (i < n_par ? b_par_dev[i] : b_seq_dev[i - n_par]);
            ctx.c = (i < n_par ? c_par_dev : c_seq_dev[i - n_par]);
            ctx.lp0 = Scalar{0};
            ctx.lp2 = Scalar{0};
            ctx.lp3 = Scalar{0};
#ifdef BN254_ENABLED
            ctx.lock_lp0 = 0;
            ctx.lock_lp2 = 0;
            ctx.lock_lp3 = 0;
#endif
        }

        CUDA_CHECK(cudaMemcpyAsync(
            cubic_reduction_ctxs_dev, cubic_reduction_ctxs.data(),
            (n_par + n_seq) * sizeof(CubicReductionKernelCtx),
            cudaMemcpyHostToDevice, stream));
        {
            constexpr size_t N_THREADS = 1024;
            constexpr size_t N_WARPS = cdiv(N_THREADS, WARP_SIZE);

            const size_t n_blocks = cdiv(half, N_THREADS);
            kernel_cubic_reduce<N_WARPS>
                <<<dim3(n_blocks, n_par + n_seq), dim3(N_THREADS), 0, stream>>>(
                    half, cubic_reduction_ctxs_dev);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            cubic_reduction_ctxs.data(), cubic_reduction_ctxs_dev,
            (n_par + n_seq) * sizeof(CubicReductionKernelCtx),
            cudaMemcpyDeviceToHost, stream));

        for (size_t i = 0; i < n_par + n_seq; i++) {
            p0 += cubic_reduction_ctxs[i].lp0 * coeffs[i];
            p2 += cubic_reduction_ctxs[i].lp2 * coeffs[i];
            p3 += cubic_reduction_ctxs[i].lp3 * coeffs[i];
        }

        const Scalar p1 = claim - p0; // This follows by algebra

        spdlog::debug("sumcheck round {}: p0 = {}, p1 = {}, p2 = {}, p3 = {} "
                      "(inv = {}, half = {})",
                      round, p0, p1, p2, p3, ++n_invocations, half);

        pt.send_commit(
            fmt::format("{}_sumcheck_round_{}_p", label, round),
            Scalar::serialize_span(std::vector<Scalar>{p0, p1, p2, p3}));
        auto rng = pt.recv_challenge_rng(
            fmt::format("{}_sumcheck_round_{}", label, round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);

        {
            constexpr size_t N_THREADS = 256;

            const size_t n_blocks = cdiv(half, N_THREADS);
            kernel_bound_top_var<<<dim3(n_blocks, evalss.size()),
                                   dim3(N_THREADS), 0, stream>>>(half,
                                                                 evalss_dev, r);
        }

        claim = cubic_interpolate(p0, p1, p2, p3, r);
        n_terms = half;
    }

    const auto copy_dev_to_poly = [&](DensePoly *p, Scalar *src) {
        Scalar evals;
        CUDA_CHECK(cudaMemcpyAsync(&evals, src, sizeof(Scalar),
                                   cudaMemcpyDeviceToHost, stream));
        p->reduce_to_scalar(evals);
    };
    const auto copy_dev_to_polys = [&](std::span<DensePoly *> &polys,
                                       const std::vector<Scalar *> &srcs) {
        for (size_t i = 0; i < polys.size(); i++) {
            copy_dev_to_poly(polys[i], srcs[i]);
        }
    };
    copy_dev_to_polys(a_par, a_par_dev);
    copy_dev_to_polys(b_par, b_par_dev);
    copy_dev_to_polys(a_seq, a_seq_dev);
    copy_dev_to_polys(b_seq, b_seq_dev);
    copy_dev_to_polys(c_seq, c_seq_dev);
    copy_dev_to_poly(&c_par, c_par_dev);

    CUDA_CHECK(cudaFreeAsync(cubic_reduction_ctxs_dev, stream));
    CUDA_CHECK(cudaFreeAsync(static_cast<void *>(evalss_dev), stream));
    return rs;
}

auto prove_e_row_e_col_evals_cuda(ProverTranscript &pt,
                                  const std::string &label,
                                  std::span<const DensePoly> e_rows,
                                  std::span<const DensePoly> e_cols,
                                  std::span<const Scalar> rs_mem_ops,
                                  cudaStream_t stream) -> std::vector<Scalar> {
    Scalar *eq_rs_mem_ops_evals_dev = EqPoly::evals_gpu(rs_mem_ops, stream);
    Scalar *result_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&result_dev, REDUCER_SIZE, stream));
    const auto eval_vecs = [&](std::span<const DensePoly> &vecs) {
        std::vector<Scalar> eval_vecs;
        eval_vecs.resize(vecs.size());
        for (size_t i = 0; i < vecs.size(); i++) {
            size_t n = 1ULL << vecs[i].n_vars();
            constexpr size_t N_THREADS = 1024;
            CUDA_CHECK(cudaMemsetAsync(result_dev, 0, REDUCER_SIZE, stream));
            kernel_reduce_scalar_scalar<N_THREADS, Scalar>
                <<<cdiv(n, N_THREADS), N_THREADS, 0, stream>>>(
                    eq_rs_mem_ops_evals_dev, vecs[i].evals_gpu(), result_dev,
                    n);
            CUDA_CHECK(cudaMemcpyAsync(&eval_vecs[i], result_dev,
                                       sizeof(Scalar), cudaMemcpyDeviceToHost,
                                       stream));
        }
        return eval_vecs;
    };
    std::vector<Scalar> eval_e_row = eval_vecs(e_rows);
    std::vector<Scalar> eval_e_col = eval_vecs(e_cols);
    CUDA_CHECK(cudaFreeAsync(result_dev, stream));
    CUDA_CHECK(cudaFreeAsync(eq_rs_mem_ops_evals_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    pt.send_commit(label + "_eval_e_row", Scalar::serialize_span(eval_e_row));
    pt.send_commit(label + "_eval_e_col", Scalar::serialize_span(eval_e_col));

    return join_vectors(eval_e_row, eval_e_col);
}

auto prove_memcheck_evals_except_audit_cuda(
    ProverTranscript &pt, const std::string &label,
    const BatchedMemcheck &mc_row, const BatchedMemcheck &mc_col,
    std::span<const std::vector<Scalar>> mc_vals,
    std::span<const Scalar> rs_mem_ops, cudaStream_t stream)
    -> std::vector<Scalar> {
    // const std::vector<Scalar> eq_rs_mem_ops_evals =
    // EqPoly{rs_mem_ops}.evals();
    Scalar *eq_rs_mem_ops_evals_dev = EqPoly::evals_gpu(rs_mem_ops, stream);
    Scalar *result_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&result_dev, REDUCER_SIZE, stream));

    const auto eval_u64_vecs_at_rs_mem_ops =
        [&](std::span<const std::vector<uint64_t>> p) {
            std::vector<Scalar> eval_at_rs_mem_ops;
            eval_at_rs_mem_ops.resize(p.size());
            std::vector<uint64_t *> p_dev;
            p_dev.resize(p.size());
            for (size_t i = 0; i < p.size(); i++) {
                CUDA_CHECK(cudaMallocAsync(
                    &p_dev[i], p[i].size() * sizeof(uint64_t), stream));
                CUDA_CHECK(cudaMemcpyAsync(p_dev[i], p[i].data(),
                                           p[i].size() * sizeof(uint64_t),
                                           cudaMemcpyHostToDevice, stream));
            }
            for (size_t i = 0; i < p.size(); i++) {
                constexpr size_t N_THREADS = 1024;
                CUDA_CHECK(
                    cudaMemsetAsync(result_dev, 0, REDUCER_SIZE, stream));
                kernel_reduce_scalar_scalar<N_THREADS, uint64_t>
                    <<<cdiv(p[i].size(), N_THREADS), N_THREADS, 0, stream>>>(
                        eq_rs_mem_ops_evals_dev, p_dev[i], result_dev,
                        p[i].size());
                CUDA_CHECK(cudaMemcpyAsync(&eval_at_rs_mem_ops[i], result_dev,
                                           sizeof(Scalar),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaFreeAsync(p_dev[i], stream));
            }
            return eval_at_rs_mem_ops;
        };

    std::vector<Scalar> eval_row_op_addrs =
        eval_u64_vecs_at_rs_mem_ops(mc_row.op_addrs);
    std::vector<Scalar> eval_row_read_ts =
        eval_u64_vecs_at_rs_mem_ops(mc_row.read_ts);
    std::vector<Scalar> eval_col_op_addrs =
        eval_u64_vecs_at_rs_mem_ops(mc_col.op_addrs);
    std::vector<Scalar> eval_col_read_ts =
        eval_u64_vecs_at_rs_mem_ops(mc_col.read_ts);

    std::vector<Scalar> eval_vals;
    {
        std::vector<Scalar *> mc_vals_dev;
        mc_vals_dev.resize(mc_vals.size());
        for (size_t i = 0; i < mc_vals.size(); i++) {
            CUDA_CHECK(cudaMallocAsync(
                &mc_vals_dev[i], mc_vals[i].size() * sizeof(Scalar), stream));
            CUDA_CHECK(cudaMemcpyAsync(mc_vals_dev[i], mc_vals[i].data(),
                                       mc_vals[i].size() * sizeof(Scalar),
                                       cudaMemcpyHostToDevice, stream));
        }
        eval_vals.resize(mc_vals.size());
        for (size_t i = 0; i < mc_vals.size(); i++) {
            constexpr size_t N_THREADS = 1024;
            CUDA_CHECK(cudaMemsetAsync(result_dev, 0, REDUCER_SIZE, stream));
            kernel_reduce_scalar_scalar<N_THREADS, Scalar>
                <<<cdiv(mc_vals[i].size(), N_THREADS), N_THREADS, 0, stream>>>(
                    eq_rs_mem_ops_evals_dev, mc_vals_dev[i], result_dev,
                    mc_vals[i].size());
            CUDA_CHECK(cudaMemcpyAsync(&eval_vals[i], result_dev,
                                       sizeof(Scalar), cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaFreeAsync(mc_vals_dev[i], stream));
        }
    }

    CUDA_CHECK(cudaFreeAsync(eq_rs_mem_ops_evals_dev, stream));
    CUDA_CHECK(cudaFreeAsync(result_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    pt.send_commit(label + "_eval_row_op_addrs",
                   Scalar::serialize_span(eval_row_op_addrs));
    pt.send_commit(label + "_eval_row_read_ts",
                   Scalar::serialize_span(eval_row_read_ts));
    pt.send_commit(label + "_eval_col_op_addrs",
                   Scalar::serialize_span(eval_col_op_addrs));
    pt.send_commit(label + "_eval_col_read_ts",
                   Scalar::serialize_span(eval_col_read_ts));

    pt.send_commit(label + "_eval_vals", Scalar::serialize_span(eval_vals));

    return join_vectors(eval_row_op_addrs, eval_row_read_ts, eval_col_op_addrs,
                        eval_col_read_ts, eval_vals);
}

auto prove_memcheck_evals_audit_cuda(ProverTranscript &pt,
                                     const std::string &label,
                                     const BatchedMemcheck &mc_row,
                                     const BatchedMemcheck &mc_col,
                                     std::span<const Scalar> rs_mem_cells,
                                     cudaStream_t stream)
    -> std::vector<Scalar> {

    Scalar *eq_rs_mem_cells_evals_dev = EqPoly::evals_gpu(rs_mem_cells, stream);
    Scalar *result_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&result_dev, REDUCER_SIZE, stream));

    const auto eval_at_rs_mem_cells = [&](const std::vector<uint64_t> &p) {
        constexpr size_t N_THREADS = 1024;
        uint64_t *p_dev = nullptr;
        CUDA_CHECK(
            cudaMallocAsync(&p_dev, p.size() * sizeof(uint64_t), stream));
        CUDA_CHECK(cudaMemcpyAsync(p_dev, p.data(), p.size() * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(result_dev, 0, REDUCER_SIZE, stream));
        kernel_reduce_scalar_scalar<N_THREADS, uint64_t>
            <<<cdiv(p.size(), N_THREADS), N_THREADS, 0, stream>>>(
                eq_rs_mem_cells_evals_dev, p_dev, result_dev, p.size());
        Scalar eval;
        CUDA_CHECK(cudaMemcpyAsync(&eval, result_dev, sizeof(Scalar),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaFreeAsync(p_dev, stream));
        return eval;
    };

    Scalar eval_row_audit = eval_at_rs_mem_cells(mc_row.audit_ts);
    Scalar eval_col_audit = eval_at_rs_mem_cells(mc_col.audit_ts);

    pt.send_commit(label + "_eval_row_audit", eval_row_audit.serialize());
    pt.send_commit(label + "_eval_col_audit", eval_col_audit.serialize());

    return std::vector<Scalar>{eval_row_audit, eval_col_audit};
}

TEST_CASE("Product circuit on CUDA", "[cuda]") {
    const size_t n_vars = 10;
    const size_t n_terms = 1 << n_vars;

    std::mt19937 rng{42};
    std::vector<Scalar> evals(n_terms);
    std::generate(evals.begin(), evals.end(),
                  [&]() { return Scalar::random(rng); });
    DensePoly vals(evals);
    ProductCircuit pc_cpu(vals);
    ProductCircuit pc_gpu;
    construct_product_circuit_cuda(pc_gpu, vals);
    REQUIRE(pc_cpu.evaluate() == pc_gpu.evaluate());
}
