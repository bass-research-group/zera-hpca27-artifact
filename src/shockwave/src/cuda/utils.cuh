#pragma once

#include "field.hpp"

// This is better than #pragma unroll because the formatter doesn't always push
// it to the start of the line
#define unroll _Pragma("unroll")

constexpr size_t WARP_SIZE = 32;

template <typename A, typename B>
__device__ __host__ constexpr auto cdiv(A a, B b) {
    return (a + b - 1) / b;
}

namespace {

#ifdef BN254_ENABLED
constexpr size_t REDUCER_SIZE =
    sizeof(BN254) + sizeof(uint32_t) /* space for lock */;

__forceinline__ __device__ void atomic_scalar_add(Scalar *dst, Scalar src) {
    // Acquire lock first
    // NOLINTNEXTLINE(*-reinterpret-cast)
    auto *lock = reinterpret_cast<uint32_t *>(reinterpret_cast<char *>(dst) +
                                              sizeof(BN254));
    while (atomicCAS(lock, 0, 1) != 0)
        ;
    __threadfence();
    *dst += src;
    __threadfence();
    *lock = 0; // Release lock
}

#else
constexpr size_t REDUCER_SIZE = sizeof(Scalar);

static_assert(std::is_same_v<Scalar, Scalar>, "Scalar must be GoldilockField");

__forceinline__ __device__ auto scalar_to_ulli(Scalar x)
    -> unsigned long long int {
    // On Linux uint64_t is unsigned long int, not unsigned long long int, this
    // causes CUDA to complain because atomic functions are only defined for int
    // and long long int (not long int)!
    static_assert(sizeof(uint64_t) == sizeof(unsigned long long int));
    static_assert(sizeof(uint64_t) == sizeof(Scalar));
    return static_cast<unsigned long long int>(static_cast<uint64_t>(x));
}

__forceinline__ __device__ void atomic_scalar_add(Scalar *dst, Scalar src) {
    Scalar sum, read, next_read = *dst;
    do {
        read = next_read;
        sum = read + src;
        next_read =
            // NOLINTNEXTLINE(*-reinterpret-cast)
            Scalar{atomicCAS(reinterpret_cast<unsigned long long int *>(dst),
                             scalar_to_ulli(read), scalar_to_ulli(sum))};
    } while (next_read != read);
}

#endif

} // namespace