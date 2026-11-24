#pragma once
#define unroll _Pragma("unroll")
template <typename A, typename B>
__device__ __host__ constexpr auto cdiv(A a, B b) {
    return (a + b - 1) / b;
}
