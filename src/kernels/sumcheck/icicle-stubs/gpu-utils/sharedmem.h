#pragma once

template <typename T>
struct SharedMemory {
    __device__ T* getPointer() {
        extern __shared__ T s_generic_[];
        return s_generic_;
    }
};
