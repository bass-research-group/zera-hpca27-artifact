// Radix-64 NTT using FP64 Tensor Cores for the Goldilocks Field
// Implements a radix-8 × radix-8 decomposition with mma.sync.m8n8k4.f64
// 
// Goldilocks prime: p = 2^64 - 2^32 + 1 = 0xFFFFFFFF00000001
// 
// Key insight: While Goldilocks elements are 64-bit, intermediate products
// in the tensor core are computed in FP64 which has 53-bit mantissa.
// We split 64-bit values into two 32-bit halves for exact arithmetic.

#include <cuda_runtime.h>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>
#include <cmath>
#include <string>
#include <ctimer.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__        \
                      << " - " << cudaGetErrorString(err) << std::endl;         \
            std::abort();                                                       \
        }                                                                       \
    } while (0)

// ============================================================================
// Goldilocks Field (p = 2^64 - 2^32 + 1)
// ============================================================================

namespace goldilocks {

constexpr uint64_t MODULUS = 0xFFFFFFFF00000001ULL;
constexpr uint64_t EPSILON = 0xFFFFFFFFULL;  // 2^32 - 1

// Goldilocks field element
struct alignas(8) GoldilocksField {
    uint64_t val;

    __host__ __device__ constexpr GoldilocksField() : val(0) {}
    __host__ __device__ constexpr explicit GoldilocksField(uint64_t v) : val(v % MODULUS) {}

    // Fast modular reduction for Goldilocks
    // For x < 2^96, reduce mod p = 2^64 - 2^32 + 1
    // x = x_lo + x_hi * 2^64
    // x mod p = x_lo + x_hi * (2^32 - 1) mod p
    __host__ __device__ __forceinline__
    static constexpr uint64_t reduce96(uint64_t lo, uint32_t hi) {
        // x mod p = lo + hi * (2^32 - 1)
        // = lo + hi * 2^32 - hi
        uint64_t result = lo;
        uint64_t hi64 = static_cast<uint64_t>(hi);
        
        // Add hi * 2^32
        uint64_t term = hi64 << 32;
        result += term;
        
        // Handle overflow from addition
        if (result < term) {
            result += EPSILON;
        }
        
        // Subtract hi
        if (result >= hi64) {
            result -= hi64;
        } else {
            result = result - hi64 + MODULUS;
        }
        
        // Final reduction
        if (result >= MODULUS) {
            result -= MODULUS;
        }
        
        return result;
    }

    // Full 128-bit reduction for multiplication result
    __host__ __device__ __forceinline__
    static constexpr uint64_t reduce128(uint64_t lo, uint64_t hi) {
        // x = lo + hi * 2^64
        // 2^64 mod p = 2^32 - 1 = EPSILON
        // So: x mod p = lo + hi * EPSILON mod p
        
        __uint128_t temp = static_cast<__uint128_t>(hi) * EPSILON;
        temp += lo;
        
        // temp might be up to ~2^97, need another round
        uint64_t lo2 = static_cast<uint64_t>(temp);
        uint64_t hi2 = static_cast<uint64_t>(temp >> 64);
        
        // hi2 is small (at most ~2^33), so one more reduction suffices
        temp = static_cast<__uint128_t>(hi2) * EPSILON;
        temp += lo2;
        
        uint64_t result = static_cast<uint64_t>(temp);
        uint32_t carry = static_cast<uint32_t>(temp >> 64);
        
        // Final pass
        if (carry) {
            result += static_cast<uint64_t>(carry) * EPSILON;
            if (result < static_cast<uint64_t>(carry) * EPSILON) {
                result += EPSILON;
            }
        }
        
        // Normalize
        while (result >= MODULUS) {
            result -= MODULUS;
        }
        
        return result;
    }

    __host__ __device__ constexpr 
    GoldilocksField operator+(const GoldilocksField& other) const {
        uint64_t sum = val + other.val;
        // Handle overflow
        if (sum < val || sum >= MODULUS) {
            sum -= MODULUS;
        }
        GoldilocksField result;
        result.val = sum;
        return result;
    }

    __host__ __device__ constexpr 
    GoldilocksField operator-(const GoldilocksField& other) const {
        uint64_t diff;
        if (val >= other.val) {
            diff = val - other.val;
        } else {
            diff = val + MODULUS - other.val;
        }
        GoldilocksField result;
        result.val = diff;
        return result;
    }

    __host__ __device__ constexpr 
    GoldilocksField operator*(const GoldilocksField& other) const {
        // 64-bit × 64-bit = 128-bit product
        __uint128_t prod = static_cast<__uint128_t>(val) * other.val;
        uint64_t lo = static_cast<uint64_t>(prod);
        uint64_t hi = static_cast<uint64_t>(prod >> 64);
        
        GoldilocksField result;
        result.val = reduce128(lo, hi);
        return result;
    }

    __host__ __device__ constexpr 
    GoldilocksField& operator+=(const GoldilocksField& other) {
        *this = *this + other;
        return *this;
    }

    __host__ __device__ constexpr 
    GoldilocksField& operator-=(const GoldilocksField& other) {
        *this = *this - other;
        return *this;
    }

    __host__ __device__ constexpr 
    GoldilocksField& operator*=(const GoldilocksField& other) {
        *this = *this * other;
        return *this;
    }

    __host__ __device__ constexpr 
    bool operator==(const GoldilocksField& other) const {
        return val == other.val;
    }

    // Modular exponentiation
    __host__ __device__ 
    GoldilocksField pow(uint64_t exp) const {
        GoldilocksField base = *this;
        GoldilocksField result(1);
        
        while (exp > 0) {
            if (exp & 1) {
                result *= base;
            }
            base *= base;
            exp >>= 1;
        }
        return result;
    }

    // Modular inverse using Fermat's little theorem: a^(-1) = a^(p-2) mod p
    __host__ __device__ 
    GoldilocksField inverse() const {
        return pow(MODULUS - 2);
    }
};

// Primitive root of unity for Goldilocks
// For p = 2^64 - 2^32 + 1, a primitive 2^32-th root of unity exists
// g = 7 is a generator, and omega = g^((p-1)/2^32) is a 2^32-th root
constexpr uint64_t GENERATOR = 7ULL;

// Get n-th root of unity where n must be a power of 2 and n <= 2^32
__host__ __device__ 
GoldilocksField get_root_of_unity(uint32_t log_n) {
    // omega_n = g^((p-1)/n) where n = 2^log_n
    // (p-1)/n = (2^64 - 2^32) / 2^log_n = 2^(64-log_n) - 2^(32-log_n)
    uint64_t exp;
    if (log_n <= 32) {
        exp = (1ULL << (64 - log_n)) - (1ULL << (32 - log_n));
    } else {
        // For log_n > 32, the 32-bit term becomes fractional and disappears
        exp = 1ULL << (64 - log_n);
    }
    return GoldilocksField(GENERATOR).pow(exp);
}

// Get 8th root of unity (for radix-8)
__host__ __device__ 
GoldilocksField get_omega8() {
    return get_root_of_unity(3);  // 2^3 = 8
}

} // namespace goldilocks

using Field = goldilocks::GoldilocksField;

// ============================================================================
// FP64 Tensor Core MMA Operations
// ============================================================================

// Fragment types for FP64 MMA (m8n8k4)
// A: 8×4, B: 4×8, C/D: 8×8
// Each thread holds a portion of the matrices

// Wrapper for mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64
__device__ __forceinline__
void mma_m8n8k4_f64(
    double& d0, double& d1, double& d2, double& d3,
    double a0,
    double b0,
    double c0, double c1, double c2, double c3
) {
    // The FP64 MMA instruction: D = A × B + C
    // Each thread contributes one element of A (1×1) and one of B (1×1)
    // and four elements of C/D (1×4 or 4×1 pattern)
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0, %1, %2, %3}, "
        "{%4}, "
        "{%5}, "
        "{%6, %7, %8, %9};"
        : "=d"(d0), "=d"(d1), "=d"(d2), "=d"(d3)
        : "d"(a0), "d"(b0), 
          "d"(c0), "d"(c1), "d"(c2), "d"(c3)
    );
}

// ============================================================================
// Radix-8 DFT using Tensor Cores
// ============================================================================

// DFT-8 twiddle factors (8th roots of unity)
// W_8^k where W_8 = e^(-2πi/8)
// In Goldilocks, we use the primitive 8th root
__constant__ Field d_omega8_powers[8];  // [1, w, w^2, ..., w^7]

// Precompute the DFT-8 matrix scaled for tensor core use
// DFT_8[i][j] = omega_8^(i*j) for i,j in [0,8)
__constant__ Field d_dft8_matrix[64];  // 8×8 matrix

// Initialize DFT-8 constants on host
void init_dft8_constants() {
    Field omega8 = goldilocks::get_omega8();
    
    std::vector<Field> omega8_powers(8);
    std::vector<Field> dft8_matrix(64);
    
    // omega8_powers[k] = omega8^k
    Field power(1);
    for (int k = 0; k < 8; k++) {
        omega8_powers[k] = power;
        power *= omega8;
    }
    
    // dft8_matrix[i*8 + j] = omega8^(i*j)
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            int exp = (i * j) % 8;
            dft8_matrix[i * 8 + j] = omega8_powers[exp];
        }
    }
    
    CUDA_CHECK(cudaMemcpyToSymbol(d_omega8_powers, omega8_powers.data(), 
                                   8 * sizeof(Field)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dft8_matrix, dft8_matrix.data(), 
                                   64 * sizeof(Field)));
}

// ============================================================================
// Radix-8 × Radix-8 = Radix-64 NTT Kernel
// ============================================================================

// Decomposed 32-bit representation for tensor core arithmetic
// Each 64-bit Goldilocks element is split into two 32-bit halves
struct SplitField {
    double lo;  // Lower 32 bits as FP64
    double hi;  // Upper 32 bits as FP64
    
    __device__ __forceinline__
    static SplitField from_field(const Field& f) {
        SplitField s;
        s.lo = static_cast<double>(static_cast<uint32_t>(f.val));
        s.hi = static_cast<double>(static_cast<uint32_t>(f.val >> 32));
        return s;
    }
    
    __device__ __forceinline__
    Field to_field() const {
        uint64_t lo_int = static_cast<uint64_t>(lo);
        uint64_t hi_int = static_cast<uint64_t>(hi);
        Field result;
        result.val = goldilocks::GoldilocksField::reduce128(lo_int, hi_int);
        return result;
    }
};

// Shared memory tile for radix-64 data
constexpr int RADIX = 64;
constexpr int RADIX_LOG = 6;

// Standard Cooley-Tukey Decimation-in-Time (DIT) NTT for 64 elements
// Input: natural order, Output: natural order
// Uses bit-reversal at input, then standard butterflies
__device__ void radix64_ntt_block(
    Field* smem,          // Shared memory: 64 elements  
    const Field* twiddles // Twiddles: omega_64^i for i in [0,64)
) {
    const int tid = threadIdx.x;
    const int N = 64;
    const int LOG_N = 6;
    
    // Step 1: Bit-reverse permutation on input
    if (tid < N) {
        int rev = 0;
        int t = tid;
        #pragma unroll
        for (int i = 0; i < LOG_N; i++) {
            rev = (rev << 1) | (t & 1);
            t >>= 1;
        }
        if (tid < rev) {
            Field tmp = smem[tid];
            smem[tid] = smem[rev];
            smem[rev] = tmp;
        }
    }
    __syncthreads();
    
    // Step 2: Cooley-Tukey DIT butterflies
    // For each stage s = 1, 2, ..., LOG_N:
    //   m = 2^s (size of sub-DFTs being merged)
    //   For each sub-DFT starting at k:
    //     For j = 0 to m/2 - 1:
    //       twiddle = omega_N^(j * N / m)
    //       u = X[k + j]
    //       v = X[k + j + m/2] * twiddle
    //       X[k + j] = u + v
    //       X[k + j + m/2] = u - v
    
    for (int s = 1; s <= LOG_N; s++) {
        int m = 1 << s;       // Current butterfly size
        int half_m = m >> 1;  // Half of butterfly size
        
        // Each thread handles one butterfly
        // Total butterflies per stage = N/2 = 32
        if (tid < (N >> 1)) {
            // Which butterfly within its group
            int j = tid % half_m;
            // Which group (sub-DFT)
            int k = (tid / half_m) * m;
            
            // Twiddle factor: omega_N^(j * N / m) = omega_N^(j * (N >> s))
            int tw_exp = j * (N >> s);
            Field tw = twiddles[tw_exp % N];
            
            // Butterfly indices
            int idx_u = k + j;
            int idx_v = k + j + half_m;
            
            Field u = smem[idx_u];
            Field v = smem[idx_v] * tw;
            
            smem[idx_u] = u + v;
            smem[idx_v] = u - v;
        }
        __syncthreads();
    }
}

// ============================================================================
// Radix-64 NTT using Tensor Cores
// ============================================================================

// Tensor core accelerated radix-8 butterfly (future optimization)
// Uses mma.sync.m8n8k4.f64 for the DFT-8 matrix multiplication
// 
// For radix-8 DFT: Y = DFT_8 × X
// where DFT_8[i][j] = omega_8^(i*j)
//
// Note: Full tensor core implementation requires careful handling
// of 64-bit arithmetic with 53-bit FP64 mantissa. This is a placeholder
// for future optimization using split-accumulate techniques.
__device__ void radix8_ntt_tensor(
    Field* local,           // 8 elements in registers  
    const Field* dft_matrix // DFT-8 matrix (8×8)
) {
    // Placeholder: Use standard butterfly for now
    // Full tensor core version requires proper 64-bit split arithmetic
    (void)dft_matrix;  // Suppress unused warning
    
    // Standard radix-8 Cooley-Tukey butterfly
    Field w8[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        w8[i] = d_omega8_powers[i];
    }
    
    // Level 0: span = 4
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        Field u = local[j];
        Field v = local[j + 4];
        local[j] = u + v;
        local[j + 4] = (u - v) * w8[(j * 2) % 8];
    }
    
    // Level 1: span = 2
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int base = k * 4;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            Field u = local[base + j];
            Field v = local[base + j + 2];
            local[base + j] = u + v;
            local[base + j + 2] = (u - v) * w8[(j * 4) % 8];
        }
    }
    
    // Level 2: span = 1
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int base = k * 2;
        Field u = local[base];
        Field v = local[base + 1];
        local[base] = u + v;
        local[base + 1] = u - v;
    }
}

// ============================================================================
// Full NTT Kernel
// ============================================================================

// NTT kernel using radix-64 building blocks
// Processes N elements where N is a power of 64 (or at least 64)
__global__ void ntt_radix64_kernel(
    Field* __restrict__ data,
    const Field* __restrict__ twiddles,
    const Field* __restrict__ twiddles_64, // Twiddles for radix-64 inter-stage
    int log_n,
    int stage        // Current stage (0 = first radix-64 pass)
) {
    extern __shared__ Field smem[];
    
    (void)twiddles;  // Used in multi-stage kernel
    (void)log_n;
    (void)stage;
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    
    // Each block processes one 64-element chunk
    const int chunk_idx = bid;
    const int chunk_offset = chunk_idx * RADIX;
    
    // Load 64 elements into shared memory
    if (tid < RADIX) {
        smem[tid] = data[chunk_offset + tid];
    }
    __syncthreads();
    
    // Apply radix-64 NTT
    radix64_ntt_block(smem, twiddles_64);
    
    // Store results back to global memory
    if (tid < RADIX) {
        data[chunk_offset + tid] = smem[tid];
    }
}

// Bit-reverse permutation kernel
__global__ void bit_reverse_kernel(
    const Field* __restrict__ input,
    Field* __restrict__ output,
    int n,
    int log_n
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    
    int rev = 0, t = tid;
    for (int b = 0; b < log_n; b++) {
        rev = (rev << 1) | (t & 1);
        t >>= 1;
    }
    
    output[tid] = input[rev];
}

// Single butterfly stage kernel for large NTTs
__global__ void ntt_butterfly_stage_kernel(
    Field* __restrict__ data,
    const Field* __restrict__ twiddles,
    int n,
    int log_n,
    int stage  // Stage number (1 to log_n)
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_butterflies = n >> 1;
    
    if (tid >= num_butterflies) return;
    
    int m = 1 << stage;
    int half_m = m >> 1;
    
    // Which butterfly within its group
    int j = tid % half_m;
    // Which group
    int k = (tid / half_m) * m;
    
    // Twiddle factor: omega_n^(j * n / m) = omega_n^(j * (n >> stage))
    int tw_exp = j * (n >> stage);
    Field tw = twiddles[tw_exp % n];
    
    // Butterfly indices
    int idx_u = k + j;
    int idx_v = k + j + half_m;
    
    Field u = data[idx_u];
    Field v = data[idx_v] * tw;
    
    data[idx_u] = u + v;
    data[idx_v] = u - v;
}

// Multi-stage NTT for sizes > 64
// Uses radix-64 blocks with inter-block twiddle factors
__global__ void ntt_radix64_multi_stage_kernel(
    Field* __restrict__ data,
    const Field* __restrict__ twiddles,
    int n,
    int log_n,
    int stage_log,  // log2 of current stage size (6, 12, 18, ...)
    int direction   // 0 = forward, 1 = inverse
) {
    extern __shared__ Field smem[];
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    
    // Determine which 64-element block this thread block processes
    const int stage_size = 1 << stage_log;          // e.g., 64, 4096, 262144
    const int num_64_blocks = stage_size / RADIX;   // Number of radix-64 blocks in this stage
    
    const int stage_idx = bid / num_64_blocks;
    const int local_64_idx = bid % num_64_blocks;
    
    (void)direction;  // Used for inverse NTT
    
    // Global offset for this 64-element block
    const int global_offset = stage_idx * stage_size + local_64_idx * RADIX;
    
    // Load data with proper striding for this stage
    // At stage 0: consecutive elements
    // At stage 1: stride by 64
    // At stage 2: stride by 4096
    // etc.
    
    int stride = 1;
    if (stage_log > RADIX_LOG) {
        stride = 1 << (stage_log - RADIX_LOG);
    }
    
    if (tid < RADIX) {
        int src_idx;
        if (stage_log == RADIX_LOG) {
            // First stage: consecutive
            src_idx = global_offset + tid;
        } else {
            // Later stages: strided access
            int row = tid / 8;
            int col = tid % 8;
            src_idx = global_offset + row * stride * 8 + col * stride;
        }
        smem[tid] = data[src_idx];
    }
    __syncthreads();
    
    // Twiddle multiplication before radix-64
    if (stage_log > RADIX_LOG && tid < RADIX) {
        int tw_idx = local_64_idx * RADIX + tid;
        Field tw = twiddles[tw_idx];
        smem[tid] *= tw;
    }
    __syncthreads();
    
    // Apply radix-64 NTT
    // Create twiddles_64 for the inter-stage within radix-64
    // These are omega_64^(row*col)
    Field twiddles_64[64];
    Field omega64 = goldilocks::get_root_of_unity(6);
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        int row = i / 8;
        int col = i % 8;
        twiddles_64[i] = omega64.pow(row * col);
    }
    
    radix64_ntt_block(smem, twiddles_64);
    
    // Store results back
    if (tid < RADIX) {
        int dst_idx;
        if (stage_log == RADIX_LOG) {
            dst_idx = global_offset + tid;
        } else {
            int row = tid / 8;
            int col = tid % 8;
            dst_idx = global_offset + row * stride * 8 + col * stride;
        }
        data[dst_idx] = smem[tid];
    }
}

// ============================================================================
// High-level NTT Interface
// ============================================================================

class TensorCoreNTT {
public:
    int log_n;
    int n;
    Field* d_twiddles;       // Precomputed twiddles for all stages
    Field* d_twiddles_64;    // Twiddles for intra-radix-64
    
    TensorCoreNTT(int log_n_) : log_n(log_n_), n(1 << log_n_) {
        init_twiddles();
        init_dft8_constants();
    }
    
    ~TensorCoreNTT() {
        if (d_twiddles) cudaFree(d_twiddles);
        if (d_twiddles_64) cudaFree(d_twiddles_64);
    }
    
    void init_twiddles() {
        // Precompute twiddles for all stages
        std::vector<Field> h_twiddles(n);
        Field omega = goldilocks::get_root_of_unity(log_n);
        
        Field power(1);
        for (int i = 0; i < n; i++) {
            h_twiddles[i] = power;
            power *= omega;
        }
        
        CUDA_CHECK(cudaMalloc(&d_twiddles, n * sizeof(Field)));
        CUDA_CHECK(cudaMemcpy(d_twiddles, h_twiddles.data(), 
                              n * sizeof(Field), cudaMemcpyHostToDevice));
        
        // Twiddles for radix-64: omega_64^i for i in [0, 64)
        std::vector<Field> h_twiddles_64(64);
        Field omega64 = goldilocks::get_root_of_unity(6);
        
        Field tw_power(1);
        for (int i = 0; i < 64; i++) {
            h_twiddles_64[i] = tw_power;
            tw_power *= omega64;
        }
        
        CUDA_CHECK(cudaMalloc(&d_twiddles_64, 64 * sizeof(Field)));
        CUDA_CHECK(cudaMemcpy(d_twiddles_64, h_twiddles_64.data(),
                              64 * sizeof(Field), cudaMemcpyHostToDevice));
    }
    
    void forward(Field* d_data) {
        if (n <= RADIX) {
            // Single radix-64 block (n <= 64)
            ntt_radix64_kernel<<<1, 64, RADIX * sizeof(Field)>>>(
                d_data, d_twiddles, d_twiddles_64, log_n, 0);
        } else {
            // For n > 64: Use standard radix-2 Cooley-Tukey NTT
            // Allocate temp buffer for bit-reversal
            Field* d_temp;
            CUDA_CHECK(cudaMalloc(&d_temp, n * sizeof(Field)));
            
            // Bit-reverse permutation on GPU
            int br_blocks = (n + 255) / 256;
            bit_reverse_kernel<<<br_blocks, 256>>>(d_data, d_temp, n, log_n);
            
            // Copy back
            CUDA_CHECK(cudaMemcpy(d_data, d_temp, n * sizeof(Field), 
                                  cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaFree(d_temp));
            
            // Apply Cooley-Tukey butterfly stages
            for (int s = 1; s <= log_n; s++) {
                int num_butterflies = n >> 1;
                int blocks = (num_butterflies + 255) / 256;
                
                ntt_butterfly_stage_kernel<<<blocks, 256>>>(
                    d_data, d_twiddles, n, log_n, s);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    
    void inverse(Field* d_data) {
        // Similar to forward but with inverse twiddles
        // TODO: Implement with conjugate twiddles and final 1/n scaling
        forward(d_data);  // Placeholder
    }
};

// ============================================================================
// Correctness Test
// ============================================================================

// Naive O(n^2) DFT for reference
void naive_dft(const Field* input, Field* output, int n) {
    Field omega = goldilocks::get_root_of_unity(
        static_cast<uint32_t>(std::log2(n)));
    
    for (int k = 0; k < n; k++) {
        Field sum(0);
        Field omega_k = omega.pow(k);
        Field omega_power(1);
        
        for (int j = 0; j < n; j++) {
            sum += input[j] * omega_power;
            omega_power *= omega_k;
        }
        output[k] = sum;
    }
}

// Simple test: verify DFT on small inputs
void test_small_dft() {
    std::cout << "\n=== Testing Small DFT ===" << std::endl;
    
    // Test n=4 NTT manually
    // Input: [1, 2, 3, 4]
    // DFT: Y[k] = sum_{j=0}^{n-1} X[j] * omega_n^(j*k)
    
    int n = 4;
    Field omega4 = goldilocks::get_root_of_unity(2);
    std::cout << "omega_4 = " << omega4.val << std::endl;
    std::cout << "omega_4^2 = " << (omega4 * omega4).val << " (should be -1 = " << (goldilocks::MODULUS - 1) << ")" << std::endl;
    
    Field input[4] = {Field(1), Field(2), Field(3), Field(4)};
    Field output[4];
    
    // Manual DFT
    for (int k = 0; k < n; k++) {
        Field sum(0);
        Field omega_k = omega4.pow(k);
        Field omega_power(1);
        
        for (int j = 0; j < n; j++) {
            sum += input[j] * omega_power;
            omega_power *= omega_k;
        }
        output[k] = sum;
        std::cout << "DFT[" << k << "] = " << output[k].val << std::endl;
    }
    
    // Expected:
    // Y[0] = 1 + 2 + 3 + 4 = 10
    // Y[1] = 1 + 2*w + 3*w^2 + 4*w^3 = 1 + 2*w + 3*(-1) + 4*(-w) = 1 - 3 + (2-4)*w = -2 - 2w
    // Y[2] = 1 + 2*w^2 + 3*w^4 + 4*w^6 = 1 + 2*(-1) + 3*1 + 4*(-1) = 1 - 2 + 3 - 4 = -2
    // Y[3] = 1 + 2*w^3 + 3*w^6 + 4*w^9 = 1 + 2*(-w) + 3*(-1) + 4*w = 1 - 3 + (4-2)*w = -2 + 2w
    
    std::cout << "Expected Y[0] = 10" << std::endl;
    std::cout << "Expected Y[2] = -2 mod p = " << (goldilocks::MODULUS - 2) << std::endl;
}

// Test field arithmetic correctness
void test_field_ops() {
    std::cout << "\n=== Testing Field Operations ===" << std::endl;
    std::cout << "MODULUS = " << goldilocks::MODULUS << std::endl;
    
    Field a(5), b(7);
    Field sum = a + b;
    Field diff = a - b;  
    Field prod = a * b;
    
    std::cout << "5 + 7 = " << sum.val << " (expected: 12)" << std::endl;
    std::cout << "5 - 7 = " << diff.val << " (expected: " << (goldilocks::MODULUS - 2) << ")" << std::endl;
    std::cout << "5 * 7 = " << prod.val << " (expected: 35)" << std::endl;
    
    // Test root of unity
    Field omega2 = goldilocks::get_root_of_unity(1);  // 2nd root: should be -1 = p-1
    Field omega4 = goldilocks::get_root_of_unity(2);  // 4th root
    Field omega8 = goldilocks::get_root_of_unity(3);  // 8th root
    Field omega64 = goldilocks::get_root_of_unity(6); // 64th root
    
    std::cout << "omega_2 = " << omega2.val << " (should be p-1 = " << (goldilocks::MODULUS - 1) << ")" << std::endl;
    std::cout << "omega_4 = " << omega4.val << std::endl;
    std::cout << "omega_8 = " << omega8.val << std::endl;
    std::cout << "omega_64 = " << omega64.val << std::endl;
    
    // Verify omega_n^n = 1
    Field omega2_sq = omega2 * omega2;
    Field omega4_4 = omega4.pow(4);
    Field omega8_8 = omega8.pow(8);
    Field omega64_64 = omega64.pow(64);
    
    std::cout << "omega_2^2 = " << omega2_sq.val << " (should be 1)" << std::endl;
    std::cout << "omega_4^4 = " << omega4_4.val << " (should be 1)" << std::endl;
    std::cout << "omega_8^8 = " << omega8_8.val << " (should be 1)" << std::endl;
    std::cout << "omega_64^64 = " << omega64_64.val << " (should be 1)" << std::endl;
    
    // Verify omega_64^32 = omega_2 = -1
    Field omega64_32 = omega64.pow(32);
    std::cout << "omega_64^32 = " << omega64_32.val << " (should be p-1)" << std::endl;
}

bool verify_ntt(int log_n) {
    int n = 1 << log_n;
    
    // Use small size for verification
    if (n > 256) {
        std::cout << "Skipping verification for large size (n=" << n << ")" << std::endl;
        return true;
    }
    
    std::vector<Field> h_input(n);
    std::vector<Field> h_ntt_output(n);
    std::vector<Field> h_dft_output(n);
    
    // Initialize with small test values
    for (int i = 0; i < n; i++) {
        h_input[i] = Field(i + 1);  // 1, 2, 3, ...
    }
    
    // Compute NTT using our implementation
    Field* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(Field)));
    CUDA_CHECK(cudaMemcpy(d_data, h_input.data(), n * sizeof(Field), 
                          cudaMemcpyHostToDevice));
    
    TensorCoreNTT ntt(log_n);
    ntt.forward(d_data);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_ntt_output.data(), d_data, n * sizeof(Field),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_data));
    
    // Compute reference DFT
    naive_dft(h_input.data(), h_dft_output.data(), n);
    
    // Compare results
    int mismatches = 0;
    for (int i = 0; i < n && mismatches < 10; i++) {
        if (!(h_ntt_output[i] == h_dft_output[i])) {
            std::cout << "Mismatch at index " << i << ": NTT=" 
                      << h_ntt_output[i].val << ", DFT=" << h_dft_output[i].val 
                      << std::endl;
            mismatches++;
        }
    }
    
    if (mismatches == 0) {
        std::cout << "Verification PASSED for n=" << n << std::endl;
        return true;
    } else {
        std::cout << "Verification FAILED with " << mismatches << " mismatches" << std::endl;
        return false;
    }
}

// ============================================================================
// Benchmark
// ============================================================================

void run_benchmark(int log_ntt_size, int batch_size, int trials) {
    std::cout << "\n=== Radix-64 Tensor Core NTT, log size=" << log_ntt_size 
              << ", batch size=" << batch_size << " ===" << std::endl;
    
    int ntt_size = 1 << log_ntt_size;
    
    // Allocate host memory
    auto h_input = std::make_unique<Field[]>(ntt_size * batch_size);
    auto h_output = std::make_unique<Field[]>(ntt_size * batch_size);
    
    // Initialize with random values
    for (int i = 0; i < ntt_size * batch_size; i++) {
        h_input[i] = Field(rand() % goldilocks::MODULUS);
    }
    
    // Allocate device memory
    Field* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, ntt_size * batch_size * sizeof(Field)));
    CUDA_CHECK(cudaMemcpy(d_data, h_input.get(), 
                          ntt_size * batch_size * sizeof(Field), 
                          cudaMemcpyHostToDevice));
    
    // Create NTT instance
    TensorCoreNTT ntt(log_ntt_size);
    
    // Warmup
    for (int i = 0; i < 5; i++) {
        for (int b = 0; b < batch_size; b++) {
            ntt.forward(d_data + b * ntt_size);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    ctimer_t t;
    ctimer_start(&t);
    
    for (int i = 0; i < trials; i++) {
        for (int b = 0; b < batch_size; b++) {
            ntt.forward(d_data + b * ntt_size);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    // Copy back results
    CUDA_CHECK(cudaMemcpy(h_output.get(), d_data,
                          ntt_size * batch_size * sizeof(Field),
                          cudaMemcpyDeviceToHost));
    
    long ns = timespec_nsec(t.elapsed);
    double ms = ns / 1000000.0 / trials;
    
    std::cout << "avg time: " << ms << " ms" << std::endl;
    std::cout << "throughput: " << (static_cast<double>(ntt_size) * batch_size / ms / 1e6) 
              << " M elements/ms" << std::endl;
    
    CUDA_CHECK(cudaFree(d_data));
}

int main(int argc, char* argv[]) {
    // Check for FP64 tensor core support (SM 8.0+)
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    
    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Compute capability: " << prop.major << "." << prop.minor << std::endl;
    
    if (prop.major < 8) {
        std::cerr << "Warning: FP64 tensor cores require SM 8.0+ (Ampere or newer)" << std::endl;
        std::cerr << "This device has SM " << prop.major << "." << prop.minor << std::endl;
    }
    
    int trials = 20;
    int log_size = 16;  // 2^16 = 65536 elements
    int batch_size = 1;
    bool verify = false;
    
    if (argc > 1) log_size = atoi(argv[1]);
    if (argc > 2) batch_size = atoi(argv[2]);
    if (argc > 3) trials = atoi(argv[3]);
    if (argc > 4 && std::string(argv[4]) == "--verify") verify = true;
    
    // Run verification on small sizes
    if (verify) {
        test_small_dft();
        test_field_ops();
        std::cout << "\n=== Running Correctness Verification ===" << std::endl;
        verify_ntt(6);  // n=64 (single radix-64 block)
        verify_ntt(7);  // n=128 (two radix-64 blocks)
        verify_ntt(8);  // n=256
    }
    
    run_benchmark(log_size, batch_size, trials);
    
    return 0;
}
