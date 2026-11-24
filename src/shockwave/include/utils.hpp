#pragma once

#include <bit>
#include <climits>
#include <concepts>
#include <iostream>
#include <type_traits>

#include <boost/stacktrace.hpp>

// Some assertion macros. They are used for debugging and testing purposes.
// Think of them as assert!() in Rust.
#ifdef CLANGD // Enable assertion for clangd so it can check for errors
#ifdef __CUDA_ARCH__
#define EXPECT(X)                                                              \
    ([&, val = X] {                                                            \
        if (!val) {                                                            \
            printf("Expectation failed at %s:%d\n", __FILE__, __LINE__);       \
            printf("Expected: %s\n", #X);                                      \
            printf("Actual: %d\n", val);                                       \
            asm("trap;");                                                      \
        }                                                                      \
    }())
#else
#define EXPECT(X)                                                              \
    ([&, val = X] {                                                            \
        if (!val) {                                                            \
            std::cerr << "Expectation failed at " << __FILE__ << ":"           \
                      << __LINE__ << std::endl;                                \
            std::cerr << "Expected: " << #X << std::endl;                      \
            std::cerr << "Actual: " << val << std::endl;                       \
            std::cerr << boost::stacktrace::stacktrace() << std::endl;         \
            std::exit(1);                                                      \
        }                                                                      \
    }())
#endif
#else
#define EXPECT(X)
#endif

#ifdef DEBUG
#define DEBUG_EXPECT(X) EXPECT(X)
#else
#define DEBUG_EXPECT(X)
#endif

#ifdef CUDA_ENABLED
#define CUDA_CHECK(X)                                                          \
    ([&]() {                                                                   \
        const cudaError_t err = X;                                             \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << ": " << cudaGetErrorString(err) << std::endl;         \
            std::exit(1);                                                      \
        }                                                                      \
    }())
#endif

#ifdef __CUDACC__
#define DEVICE_HOST __device__ __host__
#else
#define DEVICE_HOST
#endif

// Some bithacks utilities

template <std::unsigned_integral T>
constexpr auto is_power_of_two(T x) -> bool {
    return x && ((x & (x - 1)) == 0);
}

template <std::unsigned_integral T> constexpr auto next_power_of_two(T x) -> T {
    return std::bit_ceil(x);
}

/**
 * Returns the least number of bits needed to represent x.
 */
template <std::unsigned_integral T> constexpr DEVICE_HOST auto clog2(T x) -> T {
    return x == 0 ? 0 : std::bit_width(x - 1);
}

#ifdef CUDA_ENABLED
auto prefers_cuda() -> bool;
#endif

struct VerifierError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// NOLINTNEXTLINE(*-macro-usage)
#define VERIFIER_EXPECT(X)                                                     \
    [&, val = (X)]() {                                                         \
        if (!val) {                                                            \
            throw VerifierError{__FILE__ ":" + std::to_string(__LINE__) +      \
                                ":" + std::string(__func__) + ": " + #X};      \
        }                                                                      \
    }()
