#include "spartan.hpp"

#include <cub/block/block_reduce.cuh>

#include "utils.cuh"

namespace {

struct CubicReducePhaseOneResult {
    Scalar p0;
#ifdef BN254_ENABLED
    uint32_t lock_lp0;
#endif
    Scalar p2;
#ifdef BN254_ENABLED
    uint32_t lock_lp2;
#endif
    Scalar p3;
#ifdef BN254_ENABLED
    uint32_t lock_lp3;
#endif
};

template <size_t N_THREADS>
__launch_bounds__(N_THREADS) __global__
    void kernel_cubic_reduce_phase_one(const Scalar *a, const Scalar *b,
                                       const Scalar *c, const Scalar *d,
                                       CubicReducePhaseOneResult *p023_global,
                                       size_t half) {
    // NOLINTBEGIN(*-reinterpret-cast, *-avoid-c-arrays)

    struct P023 {
        Scalar lp0, lp2, lp3;
    };
    const auto reduce_op = [](const P023 &a, const P023 &b) {
        return P023{a.lp0 + b.lp0, a.lp2 + b.lp2, a.lp3 + b.lp3};
    };

    using BlockReduce = cub::BlockReduce<P023, N_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    P023 p023{Scalar{0}, Scalar{0}, Scalar{0}};
    if (idx < half) {
        p023.lp0 = d[idx] * (a[idx] * b[idx] - c[idx]);
        const Scalar a2 = a[idx + half] + a[idx + half] - a[idx],
                     b2 = b[idx + half] + b[idx + half] - b[idx],
                     c2 = c[idx + half] + c[idx + half] - c[idx],
                     d2 = d[idx + half] + d[idx + half] - d[idx];
        p023.lp2 = d2 * (a2 * b2 - c2);
        const Scalar a3 = a2 + a[idx + half] - a[idx],
                     b3 = b2 + b[idx + half] - b[idx],
                     c3 = c2 + c[idx + half] - c[idx],
                     d3 = d2 + d[idx + half] - d[idx];
        p023.lp3 = d3 * (a3 * b3 - c3);
    }
    P023 block_sum = BlockReduce(temp_storage).Reduce(p023, reduce_op);

    if (threadIdx.x == 0) {
        atomic_scalar_add(&p023_global->p0, block_sum.lp0);
        atomic_scalar_add(&p023_global->p2, block_sum.lp2);
        atomic_scalar_add(&p023_global->p3, block_sum.lp3);
    }
    // NOLINTEND(*-reinterpret-cast, *-avoid-c-arrays)
}

struct QuadraticReducePhaseTwoResult {
    Scalar p0;
#ifdef BN254_ENABLED
    uint32_t lock_p0;
#endif
    Scalar p2;
#ifdef BN254_ENABLED
    uint32_t lock_p2;
#endif
};

template <size_t N_THREADS>
__launch_bounds__(N_THREADS) __global__ void kernel_quadratic_reduce_phase_two(
    const Scalar *a, const Scalar *b, QuadraticReducePhaseTwoResult *p02_global,
    size_t half) {
    // NOLINTBEGIN(*-reinterpret-cast, *-avoid-c-arrays)
    struct P02 {
        Scalar lp0, lp2;
    };
    const auto reduce_op = [](const P02 &a, const P02 &b) {
        return P02{a.lp0 + b.lp0, a.lp2 + b.lp2};
    };

    using BlockReduce = cub::BlockReduce<P02, N_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    P02 p02{Scalar{0}, Scalar{0}};

    if (idx < half) {
        p02.lp0 = a[idx] * b[idx];
        const Scalar a2 = a[idx + half] + a[idx + half] - a[idx],
                     b2 = b[idx + half] + b[idx + half] - b[idx];
        p02.lp2 = a2 * b2;
    }
    P02 block_sum = BlockReduce(temp_storage).Reduce(p02, reduce_op);

    if (threadIdx.x == 0) {
        atomic_scalar_add(&p02_global->p0, block_sum.lp0);
        atomic_scalar_add(&p02_global->p2, block_sum.lp2);
    }
    // NOLINTEND(*-reinterpret-cast, *-avoid-c-arrays)
}

#ifdef BN254_ENABLED
__global__ void kernel_specialize_on_x(const SparseMatEntry *mat,
                                       const Scalar *evals_rx, Scalar *result,
                                       size_t n, uint32_t *locks) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const Scalar prod = mat[idx].val * evals_rx[mat[idx].row];
        uint32_t *lock = &locks[mat[idx].col];
        while (atomicCAS(lock, 0, 1) != 0)
            ;
        __threadfence();
        result[mat[idx].col] += prod;
        __threadfence();
        *lock = 0;
    }
}
#else
__global__ void kernel_specialize_on_x(const SparseMatEntry *mat,
                                       const Scalar *evals_rx, Scalar *result,
                                       size_t n) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const Scalar prod = mat[idx].val * evals_rx[mat[idx].row];
        atomic_scalar_add(&result[mat[idx].col], prod);
    }
}
#endif

__global__ void kernel_compute_evals_ABC(const Scalar *evals_A,
                                         const Scalar *evals_B,
                                         const Scalar *evals_C,
                                         Scalar *evals_ABC, Scalar r_A,
                                         Scalar r_B, Scalar r_C, size_t n) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        evals_ABC[idx] =
            evals_A[idx] * r_A + evals_B[idx] * r_B + evals_C[idx] * r_C;
    }
}

struct VABC {
    Scalar v_A;
#ifdef BN254_ENABLED
    uint32_t lock_v_A;
#endif
    Scalar v_B;
#ifdef BN254_ENABLED
    uint32_t lock_v_B;
#endif
    Scalar v_C;
#ifdef BN254_ENABLED
    uint32_t lock_v_C;
#endif
};

template <size_t N_THREADS>
__launch_bounds__(N_THREADS) __global__
    void kernel_compute_v_ABC(const Scalar *evals_A, const Scalar *evals_B,
                              const Scalar *evals_C, const Scalar *eq_ry,
                              VABC *v_ABC_global, size_t n) {
    struct ABC {
        Scalar v_A, v_B, v_C;
    };
    const auto reduce_op = [](const ABC &a, const ABC &b) {
        return ABC{a.v_A + b.v_A, a.v_B + b.v_B, a.v_C + b.v_C};
    };

    using BlockReduce = cub::BlockReduce<ABC, N_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    ABC v_ABC{Scalar{0}, Scalar{0}, Scalar{0}};

    if (idx < n) {
        v_ABC.v_A = evals_A[idx] * eq_ry[idx];
        v_ABC.v_B = evals_B[idx] * eq_ry[idx];
        v_ABC.v_C = evals_C[idx] * eq_ry[idx];
    }
    ABC block_sum = BlockReduce(temp_storage).Reduce(v_ABC, reduce_op);

    if (threadIdx.x == 0) {
        atomic_scalar_add(&v_ABC_global->v_A, block_sum.v_A);
        atomic_scalar_add(&v_ABC_global->v_B, block_sum.v_B);
        atomic_scalar_add(&v_ABC_global->v_C, block_sum.v_C);
    }
    // NOLINTEND(*-reinterpret-cast, *-avoid-c-arrays)
}

} // namespace

__global__ void kernel_bound_top_var(size_t half, Scalar **evalss, Scalar r);

auto prove_sumcheck_phase_one_cuda(ProverTranscript &pt,
                                   std::span<const Scalar> tau, DensePoly &Az,
                                   DensePoly &Bz, DensePoly &Cz,
                                   cudaStream_t stream) -> std::vector<Scalar> {
    NamedRegionTimer _timer{"prove_sumcheck_phase_one_cuda"};

    EXPECT(Az.n_vars() == Bz.n_vars() && Bz.n_vars() == Cz.n_vars());
    const size_t n_vars = Az.n_vars();
    std::vector<Scalar> rs;
    size_t half = 1 << (n_vars - 1);
    Scalar claim = Scalar::Consts::ZERO;

    CubicReducePhaseOneResult p023;
    CubicReducePhaseOneResult *p023_dev = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&p023_dev, sizeof(CubicReducePhaseOneResult), stream));

    Scalar *eq_tau_dev = EqPoly::evals_gpu(tau, stream);

    std::array<Scalar *, 4> evalss{Az.evals_gpu(), Bz.evals_gpu(),
                                   Cz.evals_gpu(), eq_tau_dev};
    Scalar **evalss_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&evalss_dev, 4 * sizeof(Scalar *), stream));
    CUDA_CHECK(cudaMemcpyAsync(evalss_dev, evalss.data(), 4 * sizeof(Scalar *),
                               cudaMemcpyHostToDevice, stream));

    for (size_t round = 0; round < n_vars; round++, half /= 2) {
        CUDA_CHECK(cudaMemsetAsync(p023_dev, 0,
                                   sizeof(CubicReducePhaseOneResult), stream));
        {
            constexpr size_t N_THREADS = 1024;
            kernel_cubic_reduce_phase_one<N_THREADS>
                <<<cdiv(half, N_THREADS), N_THREADS, 0, stream>>>(
                    Az.evals_gpu(), Bz.evals_gpu(), Cz.evals_gpu(), eq_tau_dev,
                    p023_dev, half);
        }
        CUDA_CHECK(cudaMemcpyAsync(&p023, p023_dev,
                                   sizeof(CubicReducePhaseOneResult),
                                   cudaMemcpyDeviceToHost, stream));
        const Scalar p0 = p023.p0;
        const Scalar p2 = p023.p2;
        const Scalar p3 = p023.p3;
        const Scalar p1 = claim - p0; // This follows by algebra
        pt.send_commit(
            fmt::format("sumcheck_p1_round_{}", round),
            Scalar::serialize_span(std::vector<Scalar>{p0, p1, p2, p3}));
        auto rng =
            pt.recv_challenge_rng(fmt::format("sumcheck_p1_round_{}", round));

        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);

        {
            constexpr size_t N_THREADS = 256;
            kernel_bound_top_var<<<dim3(cdiv(half, N_THREADS), 4), N_THREADS, 0,
                                   stream>>>(half, evalss_dev, r);
        }
        claim = cubic_interpolate(p0, p1, p2, p3, r);
    }
    Scalar evals{0};
    CUDA_CHECK(cudaMemcpyAsync(&evals, Az.evals_gpu(), sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    Az.reduce_to_scalar(evals);
    CUDA_CHECK(cudaMemcpyAsync(&evals, Bz.evals_gpu(), sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    Bz.reduce_to_scalar(evals);
    CUDA_CHECK(cudaMemcpyAsync(&evals, Cz.evals_gpu(), sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    Cz.reduce_to_scalar(evals);

    CUDA_CHECK(cudaFreeAsync(eq_tau_dev, stream));
    CUDA_CHECK(cudaFreeAsync(p023_dev, stream));
    CUDA_CHECK(cudaFreeAsync(evalss_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return rs;
}

auto prove_sumcheck_phase_two_cuda(ProverTranscript &pt, DensePoly &evals_ABC,
                                   DensePoly &z, const Scalar &claim_,
                                   cudaStream_t stream) -> std::vector<Scalar> {
    NamedRegionTimer _timer{"prove_sumcheck_phase_two_cuda"};

    EXPECT(evals_ABC.n_vars() == z.n_vars());
    const size_t n_vars = evals_ABC.n_vars();
    std::vector<Scalar> rs;
    size_t half = 1 << (n_vars - 1);
    Scalar claim = claim_;

    QuadraticReducePhaseTwoResult p02;
    QuadraticReducePhaseTwoResult *p02_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&p02_dev, sizeof(QuadraticReducePhaseTwoResult),
                               stream));

    std::array<Scalar *, 2> evalss{evals_ABC.evals_gpu(), z.evals_gpu()};
    Scalar **evalss_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&evalss_dev, 2 * sizeof(Scalar *), stream));
    CUDA_CHECK(cudaMemcpyAsync(evalss_dev, evalss.data(), 2 * sizeof(Scalar *),
                               cudaMemcpyHostToDevice, stream));

    for (size_t round = 0; round < n_vars; round++, half /= 2) {
        CUDA_CHECK(cudaMemsetAsync(
            p02_dev, 0, sizeof(QuadraticReducePhaseTwoResult), stream));
        {
            constexpr size_t N_THREADS = 1024;
            kernel_quadratic_reduce_phase_two<N_THREADS>
                <<<cdiv(half, N_THREADS), N_THREADS, 0, stream>>>(
                    evals_ABC.evals_gpu(), z.evals_gpu(), p02_dev, half);
        }
        CUDA_CHECK(cudaMemcpyAsync(&p02, p02_dev,
                                   sizeof(QuadraticReducePhaseTwoResult),
                                   cudaMemcpyDeviceToHost, stream));
        const Scalar p0 = p02.p0;
        const Scalar p2 = p02.p2;
        const Scalar p1 = claim - p0; // This follows by algebra
        pt.send_commit(fmt::format("sumcheck_p2_round_{}", round),
                       Scalar::serialize_span(std::vector<Scalar>{p0, p1, p2}));
        auto rng =
            pt.recv_challenge_rng(fmt::format("sumcheck_p2_round_{}", round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);
        {
            constexpr size_t N_THREADS = 256;
            kernel_bound_top_var<<<dim3(cdiv(half, N_THREADS), 2), N_THREADS, 0,
                                   stream>>>(half, evalss_dev, r);
        }
        claim = quadratic_interpolate(p0, p1, p2, r);
    }
    Scalar evals{0};
    CUDA_CHECK(cudaMemcpyAsync(&evals, evals_ABC.evals_gpu(), sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    evals_ABC.reduce_to_scalar(evals);
    CUDA_CHECK(cudaMemcpyAsync(&evals, z.evals_gpu(), sizeof(Scalar),
                               cudaMemcpyDeviceToHost, stream));
    z.reduce_to_scalar(evals);

    CUDA_CHECK(cudaFreeAsync(p02_dev, stream));
    CUDA_CHECK(cudaFreeAsync(evalss_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return rs;
}

auto specialize_on_x_cuda(const R1CS &r1cs, std::span<const Scalar> rx,
                          cudaStream_t stream)
    -> std::tuple<DensePoly, DensePoly, DensePoly> {
    NamedRegionTimer _timer{"specialize_on_x_cuda"};
    // const std::vector<Scalar> evals_rx = EqPoly{rx}.evals();
    Scalar *evals_rx_dev = EqPoly::evals_gpu(rx, stream);
    Scalar *rxA_dev = nullptr, *rxB_dev = nullptr, *rxC_dev = nullptr;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaStream_t stream_A = nullptr, stream_B = nullptr, stream_C = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream_A));
    CUDA_CHECK(cudaStreamCreate(&stream_B));
    CUDA_CHECK(cudaStreamCreate(&stream_C));
    CUDA_CHECK(
        cudaMallocAsync(&rxA_dev, r1cs.A.n_cols * sizeof(Scalar), stream_A));
    CUDA_CHECK(
        cudaMallocAsync(&rxB_dev, r1cs.B.n_cols * sizeof(Scalar), stream_B));
    CUDA_CHECK(
        cudaMallocAsync(&rxC_dev, r1cs.C.n_cols * sizeof(Scalar), stream_C));
#ifdef BN254_ENABLED
    uint32_t *lock_rxA_dev = nullptr, *lock_rxB_dev = nullptr,
             *lock_rxC_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&lock_rxA_dev, r1cs.A.n_cols * sizeof(uint32_t),
                               stream_A));
    CUDA_CHECK(cudaMallocAsync(&lock_rxB_dev, r1cs.B.n_cols * sizeof(uint32_t),
                               stream_B));
    CUDA_CHECK(cudaMallocAsync(&lock_rxC_dev, r1cs.C.n_cols * sizeof(uint32_t),
                               stream_C));
    CUDA_CHECK(cudaMemsetAsync(lock_rxA_dev, 0,
                               r1cs.A.n_cols * sizeof(uint32_t), stream_A));
    CUDA_CHECK(cudaMemsetAsync(lock_rxB_dev, 0,
                               r1cs.B.n_cols * sizeof(uint32_t), stream_B));
    CUDA_CHECK(cudaMemsetAsync(lock_rxC_dev, 0,
                               r1cs.C.n_cols * sizeof(uint32_t), stream_C));
#define LOCK_ARG(x) , x
#else
#define LOCK_ARG(x)
#endif

    constexpr size_t N_THREADS = 256;
    r1cs.A.ensure_on_gpu(stream_A);
    {
        CUDA_CHECK(cudaMemsetAsync(rxA_dev, 0, r1cs.A.n_cols * sizeof(Scalar),
                                   stream_A));
        kernel_specialize_on_x<<<cdiv(r1cs.A.entries.size(), N_THREADS),
                                 N_THREADS, 0, stream_A>>>(
            r1cs.A._entries_gpu.get(), evals_rx_dev, rxA_dev,
            r1cs.A.entries.size() LOCK_ARG(lock_rxA_dev));
    }
    r1cs.B.ensure_on_gpu(stream_B);
    {
        CUDA_CHECK(cudaMemsetAsync(rxB_dev, 0, r1cs.B.n_cols * sizeof(Scalar),
                                   stream_B));
        kernel_specialize_on_x<<<cdiv(r1cs.B.entries.size(), N_THREADS),
                                 N_THREADS, 0, stream_B>>>(
            r1cs.B._entries_gpu.get(), evals_rx_dev, rxB_dev,
            r1cs.B.entries.size() LOCK_ARG(lock_rxB_dev));
    }
    r1cs.C.ensure_on_gpu(stream_C);
    {
        CUDA_CHECK(cudaMemsetAsync(rxC_dev, 0, r1cs.C.n_cols * sizeof(Scalar),
                                   stream_C));
        kernel_specialize_on_x<<<cdiv(r1cs.C.entries.size(), N_THREADS),
                                 N_THREADS, 0, stream_C>>>(
            r1cs.C._entries_gpu.get(), evals_rx_dev, rxC_dev,
            r1cs.C.entries.size() LOCK_ARG(lock_rxC_dev));
    }
#ifdef BN254_ENABLED
    CUDA_CHECK(cudaFreeAsync(lock_rxA_dev, stream_A));
    CUDA_CHECK(cudaFreeAsync(lock_rxB_dev, stream_B));
    CUDA_CHECK(cudaFreeAsync(lock_rxC_dev, stream_C));
#endif
#undef LOCK_ARG
    CUDA_CHECK(cudaStreamSynchronize(stream_A));
    CUDA_CHECK(cudaStreamSynchronize(stream_B));
    CUDA_CHECK(cudaStreamSynchronize(stream_C));
    CUDA_CHECK(cudaStreamDestroy(stream_A));
    CUDA_CHECK(cudaStreamDestroy(stream_B));
    CUDA_CHECK(cudaStreamDestroy(stream_C));
    CUDA_CHECK(cudaFreeAsync(evals_rx_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return {DensePoly::from_gpu_raw(rxA_dev, r1cs.A.n_vars_col()),
            DensePoly::from_gpu_raw(rxB_dev, r1cs.B.n_vars_col()),
            DensePoly::from_gpu_raw(rxC_dev, r1cs.C.n_vars_col())};
}

auto compute_evals_ABC_cuda(const DensePoly &evals_A, const DensePoly &evals_B,
                            const DensePoly &evals_C, Scalar r_A, Scalar r_B,
                            Scalar r_C, cudaStream_t stream) -> DensePoly {
    NamedRegionTimer _timer{"compute_evals_ABC_cuda"};
    const size_t n_evals = (1 << evals_A.n_vars());
    Scalar *evals_ABC_dev = nullptr;
    CUDA_CHECK(
        cudaMallocAsync(&evals_ABC_dev, n_evals * sizeof(Scalar), stream));
    constexpr size_t N_THREADS = 256;
    kernel_compute_evals_ABC<<<cdiv(n_evals, N_THREADS), N_THREADS, 0,
                               stream>>>(
        evals_A.evals_gpu(), evals_B.evals_gpu(), evals_C.evals_gpu(),
        evals_ABC_dev, r_A, r_B, r_C, n_evals);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return DensePoly::from_gpu_raw(evals_ABC_dev, evals_A.n_vars());
}

auto compute_v_ABC_cuda(const DensePoly &evals_A, const DensePoly &evals_B,
                        const DensePoly &evals_C, std::span<const Scalar> ry,
                        cudaStream_t stream)
    -> std::tuple<Scalar, Scalar, Scalar> {
    NamedRegionTimer _timer{"spartan_compute_v_ABC_cuda"};
    Scalar *eq_ry_dev = EqPoly::evals_gpu(ry, stream);
    VABC *v_ABC_dev = nullptr;
    CUDA_CHECK(cudaMallocAsync(&v_ABC_dev, sizeof(VABC), stream));
    CUDA_CHECK(cudaMemsetAsync(v_ABC_dev, 0, sizeof(VABC), stream));
    constexpr size_t N_THREADS = 1024;
    const size_t n_evals = 1 << evals_A.n_vars();
    kernel_compute_v_ABC<N_THREADS>
        <<<cdiv(n_evals, N_THREADS), N_THREADS, 0, stream>>>(
            evals_A.evals_gpu(), evals_B.evals_gpu(), evals_C.evals_gpu(),
            eq_ry_dev, v_ABC_dev, n_evals);
    VABC v_ABC;
    CUDA_CHECK(cudaMemcpyAsync(&v_ABC, v_ABC_dev, sizeof(VABC),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(v_ABC_dev, stream));
    CUDA_CHECK(cudaFreeAsync(eq_ry_dev, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return std::make_tuple(v_ABC.v_A, v_ABC.v_B, v_ABC.v_C);
}