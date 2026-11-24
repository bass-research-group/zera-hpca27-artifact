// Standalone batched cubic sumcheck benchmark using GPU kernels
// modeled after zksnarks/src/cuda/spark_cuda.cu prove_sumcheck_cubic_batched_cuda

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <random>
#include <cstring>
#include <ctimer.h>
#include "cuda_transcript.h"

#define CUDA_CHECK(call)                                                       \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__        \
                      << " - " << cudaGetErrorString(err) << std::endl;         \
            std::abort();                                                       \
        }                                                                       \
    } while (0)

// =========================================================================
// BN254 scalar field — copied from zksnarks/include/bn254.hpp
// =========================================================================

using Word = uint64_t;
using DoubleWord = __uint128_t;
constexpr size_t N_WORDS = 4;
constexpr size_t N_BITS = CHAR_BIT * sizeof(Word);

#define DEFINE_Q                                                               \
    constexpr Word Q[N_WORDS] = {                                              \
        4891460686036598785ULL, 2896914383306846353ULL,                         \
        13281191951274694749ULL, 3486998266802970665ULL}

constexpr Word Q_PRIME = 14042775128853446655ULL;

constexpr __host__ __device__ __forceinline__
auto adc(Word a, Word b, Word &carry) -> Word {
    const auto sum = static_cast<DoubleWord>(a) + b + carry;
    carry = sum >> N_BITS;
    return static_cast<Word>(sum);
}

constexpr __host__ __device__ __forceinline__
auto sbb(Word a, Word b, Word &borrow) -> Word {
    const auto diff = static_cast<DoubleWord>(a) -
                      (static_cast<DoubleWord>(b) + (borrow >> (N_BITS - 1)));
    borrow = diff >> N_BITS;
    return static_cast<Word>(diff);
}

constexpr __host__ __device__ __forceinline__
auto mac(Word a, Word b, Word c, Word &carry) -> Word {
    const auto prod =
        static_cast<DoubleWord>(a) + static_cast<DoubleWord>(b) * c + carry;
    carry = prod >> N_BITS;
    return static_cast<Word>(prod);
}

constexpr __host__ __device__ __forceinline__
void bigint_add(Word *r, const Word *a, const Word *b) {
    Word carry = 0;
    #pragma unroll
    for (size_t i = 0; i < N_WORDS; i++)
        r[i] = adc(a[i], b[i], carry);
}

constexpr __host__ __device__ __forceinline__
void bigint_sub(Word *r, const Word *a, const Word *b) {
    Word borrow = 0;
    #pragma unroll
    for (size_t i = 0; i < N_WORDS; i++)
        r[i] = sbb(a[i], b[i], borrow);
}

constexpr __host__ __device__ __forceinline__
auto bigint_geq(const Word *a, const Word *b) -> bool {
    #pragma unroll
    for (size_t i = N_WORDS; i--;) {
        if (a[i] != b[i])
            return a[i] > b[i];
    }
    return true;
}

struct BN254 {
    Word limbs[N_WORDS];

    // NOLINTNEXTLINE(*-type-member-init, *-use-equals-default)
    constexpr __host__ __device__ BN254() noexcept {}

    explicit constexpr __host__ __device__ BN254(uint64_t x) noexcept {
        constexpr Word R_SQUARED[N_WORDS] = {
            1997599621687373223ULL, 6052339484930628067ULL,
            10108755138030829701ULL, 150537098327114917ULL};
        Word carry = 0;
        const Word r0 = mac(0, x, R_SQUARED[0], carry);
        const Word r1 = mac(0, x, R_SQUARED[1], carry);
        const Word r2 = mac(0, x, R_SQUARED[2], carry);
        const Word r3 = mac(0, x, R_SQUARED[3], carry);
        mont_reduce(r0, r1, r2, r3, carry, 0, 0, 0);
    }

    constexpr __host__ __device__ __forceinline__
    void mont_reduce(Word r0, Word r1, Word r2, Word r3,
                     Word r4, Word r5, Word r6, Word r7) {
        DEFINE_Q;
        Word carry2 = 0;
        {
            Word carry = 0;
            const Word m = r0 * Q_PRIME;
            mac(r0, m, Q[0], carry);
            r1 = mac(r1, m, Q[1], carry);
            r2 = mac(r2, m, Q[2], carry);
            r3 = mac(r3, m, Q[3], carry);
            r4 = adc(r4, carry, carry2);
        }
        {
            Word carry = 0;
            const Word m = r1 * Q_PRIME;
            mac(r1, m, Q[0], carry);
            r2 = mac(r2, m, Q[1], carry);
            r3 = mac(r3, m, Q[2], carry);
            r4 = mac(r4, m, Q[3], carry);
            r5 = adc(r5, carry, carry2);
        }
        {
            Word carry = 0;
            const Word m = r2 * Q_PRIME;
            mac(r2, m, Q[0], carry);
            r3 = mac(r3, m, Q[1], carry);
            r4 = mac(r4, m, Q[2], carry);
            r5 = mac(r5, m, Q[3], carry);
            r6 = adc(r6, carry, carry2);
        }
        {
            Word carry = 0;
            const Word m = r3 * Q_PRIME;
            mac(r3, m, Q[0], carry);
            r4 = mac(r4, m, Q[1], carry);
            r5 = mac(r5, m, Q[2], carry);
            r6 = mac(r6, m, Q[3], carry);
            r7 = adc(r7, carry, carry2);
        }
        limbs[0] = r4;
        limbs[1] = r5;
        limbs[2] = r6;
        limbs[3] = r7;
        reduce();
    }

    constexpr __host__ __device__ __forceinline__
    auto reduce() -> void {
        DEFINE_Q;
        if (bigint_geq(limbs, Q))
            bigint_sub(limbs, limbs, Q);
    }

    constexpr __host__ __device__
    auto operator+(const BN254 &other) const noexcept -> BN254 {
        BN254 result = *this;
        return result += other;
    }

    constexpr __host__ __device__
    auto operator-(const BN254 &other) const noexcept -> BN254 {
        BN254 result = *this;
        return result -= other;
    }

    constexpr __host__ __device__
    auto operator*(const BN254 &other) const noexcept -> BN254 {
        BN254 result = *this;
        return result *= other;
    }

    constexpr __host__ __device__
    auto operator+=(const BN254 &other) noexcept -> BN254 & {
        bigint_add(limbs, limbs, other.limbs);
        reduce();
        return *this;
    }

    constexpr __host__ __device__
    auto operator-=(const BN254 &other) noexcept -> BN254 & {
        if (!bigint_geq(limbs, other.limbs)) {
            DEFINE_Q;
            bigint_add(limbs, limbs, Q);
        }
        bigint_sub(limbs, limbs, other.limbs);
        return *this;
    }

    constexpr __host__ __device__
    auto operator*=(const BN254 &other) noexcept -> BN254 & {
        Word carry, r0, r1, r2, r3, r4, r5, r6, r7;
        carry = 0;
        r0 = mac(0, limbs[0], other.limbs[0], carry);
        r1 = mac(0, limbs[0], other.limbs[1], carry);
        r2 = mac(0, limbs[0], other.limbs[2], carry);
        r3 = mac(0, limbs[0], other.limbs[3], carry);
        r4 = carry;
        carry = 0;
        r1 = mac(r1, limbs[1], other.limbs[0], carry);
        r2 = mac(r2, limbs[1], other.limbs[1], carry);
        r3 = mac(r3, limbs[1], other.limbs[2], carry);
        r4 = mac(r4, limbs[1], other.limbs[3], carry);
        r5 = carry;
        carry = 0;
        r2 = mac(r2, limbs[2], other.limbs[0], carry);
        r3 = mac(r3, limbs[2], other.limbs[1], carry);
        r4 = mac(r4, limbs[2], other.limbs[2], carry);
        r5 = mac(r5, limbs[2], other.limbs[3], carry);
        r6 = carry;
        carry = 0;
        r3 = mac(r3, limbs[3], other.limbs[0], carry);
        r4 = mac(r4, limbs[3], other.limbs[1], carry);
        r5 = mac(r5, limbs[3], other.limbs[2], carry);
        r6 = mac(r6, limbs[3], other.limbs[3], carry);
        r7 = carry;
        mont_reduce(r0, r1, r2, r3, r4, r5, r6, r7);
        return *this;
    }

    template <typename RNG>
    inline static auto random(RNG &rng) -> BN254 {
        DEFINE_Q;
        static std::uniform_int_distribution<uint64_t> dist_msd(0, Q[N_WORDS - 1]);
        static std::uniform_int_distribution<uint64_t> dist_rest(
            0, std::numeric_limits<Word>::max());
        BN254 result;
        do {
            for (size_t i = 0; i < N_WORDS - 1; i++)
                result.limbs[i] = dist_rest(rng);
            result.limbs[N_WORDS - 1] = dist_msd(rng);
        } while (bigint_geq(result.limbs, Q));
        return result;
    }

    constexpr __host__ __device__
    auto inverse() const -> BN254 {
        DEFINE_Q;
        BN254 x = *this, y{1};
        for (size_t i = 0; i < N_WORDS; i++) {
            Word b = i == 0 ? Q[i] - 2 : Q[i];
            for (size_t j = 0; j < N_BITS; j++) {
                if (b & 1)
                    y *= x;
                x *= x;
                b >>= 1;
            }
        }
        return y;
    }
};

using Scalar = BN254;

// =========================================================================
// Atomic add — copied from zksnarks/src/cuda/utils.cuh (BN254 path)
// =========================================================================

__forceinline__ __device__
void atomic_scalar_add(Scalar *dst, Scalar src) {
    // NOLINTNEXTLINE(*-reinterpret-cast)
    auto *lock = reinterpret_cast<uint32_t *>(reinterpret_cast<char *>(dst) +
                                              sizeof(BN254));
    while (atomicCAS(lock, 0, 1) != 0)
        ;
    __threadfence();
    *dst += src;
    __threadfence();
    *lock = 0;
}

// =========================================================================
// GPU kernels — modeled after zksnarks/src/cuda/spark_cuda.cu
// =========================================================================

struct CubicReductionKernelCtx {
    const Scalar *a;
    const Scalar *b;
    const Scalar *c;
    Scalar lp0;
    uint32_t lock_lp0;
    Scalar lp2;
    uint32_t lock_lp2;
    Scalar lp3;
    uint32_t lock_lp3;
};

template <size_t N_THREADS>
__launch_bounds__(N_THREADS) __global__
    void kernel_cubic_reduce(size_t half, CubicReductionKernelCtx *ctxs) {
    struct LP023 {
        Scalar lp0, lp2, lp3;
    };
    const auto reduce_op = [](const LP023 &a, const LP023 &b) {
        return LP023{a.lp0 + b.lp0, a.lp2 + b.lp2, a.lp3 + b.lp3};
    };

    using BlockReduce = cub::BlockReduce<LP023, N_THREADS>;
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
}

// =========================================================================
// kernel_bound_top_var — copied from zksnarks/src/cuda/spark_cuda.cu
// =========================================================================

__global__
void kernel_bound_top_var(size_t half, Scalar **evalss, Scalar r) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    Scalar *evals = evalss[blockIdx.y];
    if (idx < half) {
        evals[idx] += r * (evals[idx + half] - evals[idx]);
    }
}

// =========================================================================
// Host helpers
// =========================================================================

template <typename A, typename B>
__device__ __host__ constexpr auto cdiv(A a, B b) {
    return (a + b - 1) / b;
}

static auto cubic_interpolate(const Scalar &p0, const Scalar &p1,
                               const Scalar &p2, const Scalar &p3,
                               const Scalar &x) -> Scalar {
    Scalar half = Scalar{2}.inverse();
    Scalar sixth = Scalar{6}.inverse();
    Scalar d = p0;
    Scalar aa = sixth * (p1 + p1 + p1 - p2 - p2 - p2 + p3 - p0);
    Scalar bb = half * (p0 + p0 - p1 - p1 - p1 - p1 - p1 + p2 + p2 + p2 + p2 - p3);
    Scalar cc = p1 - d - aa - bb;
    return d + x * (cc + x * (bb + x * aa));
}

// =========================================================================
// Benchmark harness — batched cubic sumcheck
// =========================================================================

static constexpr size_t N_PAR = 20;
static constexpr size_t N_SEQ = 1;
static constexpr size_t N_BATCH = N_PAR + N_SEQ;

static double run_sumcheck_cuda(int log_n) {
    const size_t n = 1u << log_n;

    std::mt19937_64 rng(42 + log_n);

    std::vector<std::vector<Scalar>> h_a_par(N_PAR, std::vector<Scalar>(n));
    std::vector<std::vector<Scalar>> h_b_par(N_PAR, std::vector<Scalar>(n));
    std::vector<Scalar> h_c_par(n);
    std::vector<std::vector<Scalar>> h_a_seq(N_SEQ, std::vector<Scalar>(n));
    std::vector<std::vector<Scalar>> h_b_seq(N_SEQ, std::vector<Scalar>(n));
    std::vector<std::vector<Scalar>> h_c_seq(N_SEQ, std::vector<Scalar>(n));
    std::vector<Scalar> coeffs(N_BATCH);

    for (size_t i = 0; i < N_PAR; i++)
        for (size_t j = 0; j < n; j++) {
            h_a_par[i][j] = Scalar::random(rng);
            h_b_par[i][j] = Scalar::random(rng);
        }
    for (size_t j = 0; j < n; j++)
        h_c_par[j] = Scalar::random(rng);
    for (size_t i = 0; i < N_SEQ; i++)
        for (size_t j = 0; j < n; j++) {
            h_a_seq[i][j] = Scalar::random(rng);
            h_b_seq[i][j] = Scalar::random(rng);
            h_c_seq[i][j] = Scalar::random(rng);
        }
    for (size_t i = 0; i < N_BATCH; i++)
        coeffs[i] = Scalar::random(rng);

    Scalar claim{0};
    for (size_t i = 0; i < N_PAR; i++)
        for (size_t j = 0; j < n; j++)
            claim += coeffs[i] * h_a_par[i][j] * h_b_par[i][j] * h_c_par[j];
    for (size_t i = 0; i < N_SEQ; i++)
        for (size_t j = 0; j < n; j++)
            claim += coeffs[N_PAR + i] * h_a_seq[i][j] * h_b_seq[i][j] * h_c_seq[i][j];

    const size_t sz = sizeof(Scalar) * n;

    // Allocate device memory for all polynomials
    // Parallel: a_par[i], b_par[i] (each N_PAR), c_par (shared)
    // Sequential: a_seq[i], b_seq[i], c_seq[i] (each N_SEQ)
    std::vector<Scalar*> d_a_par(N_PAR), d_b_par(N_PAR);
    Scalar *d_c_par;
    std::vector<Scalar*> d_a_seq(N_SEQ), d_b_seq(N_SEQ), d_c_seq(N_SEQ);

    for (size_t i = 0; i < N_PAR; i++) {
        CUDA_CHECK(cudaMalloc(&d_a_par[i], sz));
        CUDA_CHECK(cudaMalloc(&d_b_par[i], sz));
        CUDA_CHECK(cudaMemcpy(d_a_par[i], h_a_par[i].data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b_par[i], h_b_par[i].data(), sz, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_c_par, sz));
    CUDA_CHECK(cudaMemcpy(d_c_par, h_c_par.data(), sz, cudaMemcpyHostToDevice));
    for (size_t i = 0; i < N_SEQ; i++) {
        CUDA_CHECK(cudaMalloc(&d_a_seq[i], sz));
        CUDA_CHECK(cudaMalloc(&d_b_seq[i], sz));
        CUDA_CHECK(cudaMalloc(&d_c_seq[i], sz));
        CUDA_CHECK(cudaMemcpy(d_a_seq[i], h_a_seq[i].data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b_seq[i], h_b_seq[i].data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_c_seq[i], h_c_seq[i].data(), sz, cudaMemcpyHostToDevice));
    }

    // Build the evalss array for kernel_bound_top_var:
    // [a_par[0..N_PAR), b_par[0..N_PAR), a_seq[0..N_SEQ), b_seq[0..N_SEQ), c_seq[0..N_SEQ), c_par]
    const size_t n_polys = 2 * N_PAR + 3 * N_SEQ + 1;
    std::vector<Scalar*> evalss(n_polys);
    size_t idx = 0;
    for (size_t i = 0; i < N_PAR; i++) evalss[idx++] = d_a_par[i];
    for (size_t i = 0; i < N_PAR; i++) evalss[idx++] = d_b_par[i];
    for (size_t i = 0; i < N_SEQ; i++) evalss[idx++] = d_a_seq[i];
    for (size_t i = 0; i < N_SEQ; i++) evalss[idx++] = d_b_seq[i];
    for (size_t i = 0; i < N_SEQ; i++) evalss[idx++] = d_c_seq[i];
    evalss[idx++] = d_c_par;

    Scalar **evalss_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&evalss_dev, n_polys * sizeof(Scalar *)));
    CUDA_CHECK(cudaMemcpy(evalss_dev, evalss.data(), n_polys * sizeof(Scalar *),
                          cudaMemcpyHostToDevice));

    // Cubic reduction contexts (one per batch element)
    std::vector<CubicReductionKernelCtx> ctxs(N_BATCH);
    CubicReductionKernelCtx *ctxs_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&ctxs_dev, N_BATCH * sizeof(CubicReductionKernelCtx)));

    CUDA_CHECK(cudaDeviceSynchronize());

    TranscriptHandle *transcript = transcript_create(&claim, log_n, 3);

    ctimer_t t;
    ctimer_start(&t);

    size_t half = 1u << (log_n - 1);

    for (int round = 0; round < log_n; round++, half /= 2) {
        // Set up reduction contexts
        for (size_t i = 0; i < N_BATCH; i++) {
            ctxs[i].a = (i < N_PAR ? d_a_par[i] : d_a_seq[i - N_PAR]);
            ctxs[i].b = (i < N_PAR ? d_b_par[i] : d_b_seq[i - N_PAR]);
            ctxs[i].c = (i < N_PAR ? d_c_par : d_c_seq[i - N_PAR]);
            ctxs[i].lp0 = Scalar{0};
            ctxs[i].lp2 = Scalar{0};
            ctxs[i].lp3 = Scalar{0};
            ctxs[i].lock_lp0 = 0;
            ctxs[i].lock_lp2 = 0;
            ctxs[i].lock_lp3 = 0;
        }
        CUDA_CHECK(cudaMemcpy(ctxs_dev, ctxs.data(),
                               N_BATCH * sizeof(CubicReductionKernelCtx),
                               cudaMemcpyHostToDevice));

        {
            constexpr size_t N_THREADS = 1024;
            kernel_cubic_reduce<N_THREADS>
                <<<dim3(cdiv(half, N_THREADS), N_BATCH), N_THREADS>>>(
                    half, ctxs_dev);
        }

        CUDA_CHECK(cudaMemcpy(ctxs.data(), ctxs_dev,
                               N_BATCH * sizeof(CubicReductionKernelCtx),
                               cudaMemcpyDeviceToHost));

        Scalar p0{0}, p2{0}, p3{0};
        for (size_t i = 0; i < N_BATCH; i++) {
            p0 += coeffs[i] * ctxs[i].lp0;
            p2 += coeffs[i] * ctxs[i].lp2;
            p3 += coeffs[i] * ctxs[i].lp3;
        }
        const Scalar p1 = claim - p0;

        Scalar round_poly[4] = {p0, p1, p2, p3};
        Scalar r;
        transcript_get_alpha(transcript, round_poly, 4, &r);

        {
            constexpr size_t N_THREADS = 256;
            kernel_bound_top_var<<<dim3(cdiv(half, N_THREADS), n_polys), N_THREADS>>>(
                half, evalss_dev, r);
        }

        claim = cubic_interpolate(p0, p1, p2, p3, r);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    ctimer_stop(&t);
    ctimer_measure(&t);

    double ms = timespec_nsec(t.elapsed) / 1000000.0;

    transcript_destroy(transcript);

    for (size_t i = 0; i < N_PAR; i++) {
        CUDA_CHECK(cudaFree(d_a_par[i]));
        CUDA_CHECK(cudaFree(d_b_par[i]));
    }
    CUDA_CHECK(cudaFree(d_c_par));
    for (size_t i = 0; i < N_SEQ; i++) {
        CUDA_CHECK(cudaFree(d_a_seq[i]));
        CUDA_CHECK(cudaFree(d_b_seq[i]));
        CUDA_CHECK(cudaFree(d_c_seq[i]));
    }
    CUDA_CHECK(cudaFree(ctxs_dev));
    CUDA_CHECK(cudaFree(evalss_dev));

    return ms;
}

static double benchmark_avg_ms(int log_n, int trials) {
    for (int i = 0; i < 3; i++)
        run_sumcheck_cuda(log_n);

    double total = 0;
    for (int i = 0; i < trials; i++)
        total += run_sumcheck_cuda(log_n);

    double avg = total / trials;
    std::cout << "log_n=" << log_n
              << " prover_avg_ms=" << avg << std::endl;
    return avg;
}

int main(int argc, char *argv[]) {
    icicle_init_backend_once();

    int sizes[] = {16, 17, 18, 19, 20, 21};
    int n_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    int trials = 10;

    const char *csv_path = "../chengyuan_bench/data/cuda_sumcheck_spartan.csv";
    if (argc > 1) csv_path = argv[1];

    std::vector<double> prover_s(n_sizes);
    for (int i = 0; i < n_sizes; i++)
        prover_s[i] = benchmark_avg_ms(sizes[i], trials) / 1000.0;

    std::ofstream csv(csv_path);
    if (!csv) {
        std::cerr << "Could not open " << csv_path << " for write\n";
        return 1;
    }
    csv << "n,spartan-cuda-gpu\n";
    for (int i = 0; i < n_sizes; i++)
        csv << sizes[i] << "," << prover_s[i] << "\n";
    csv.close();

    std::cout << "\nWrote " << csv_path
              << " (CUDA batched cubic sumcheck prover time, seconds)\n";
    return 0;
}
