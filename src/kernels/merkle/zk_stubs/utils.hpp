#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CUDA_CHECK(X)                                                          \
    do {                                                                       \
        cudaError_t _e = (X);                                                  \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(_e));                                   \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)
