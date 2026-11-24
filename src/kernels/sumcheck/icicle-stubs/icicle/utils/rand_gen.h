#pragma once
#include <cstddef>
#include <random>

#ifdef __CUDACC__
__host__
#endif
inline std::mt19937& get_rand_generator() {
    static std::mt19937 gen{std::random_device{}()};
    return gen;
}

#ifndef __CUDA_ARCH__
inline std::mt19937 rand_generator = std::mt19937{std::random_device{}()};
#else
__device__ inline int rand_generator = 0;
#endif

#ifdef __CUDACC__
__host__
#endif
static void seed_rand_generator(unsigned seed) { rand_generator.seed(seed); }

#ifdef __CUDACC__
__host__
#endif
static uint32_t rand_uint_32b(uint32_t min = 0, uint32_t max = UINT32_MAX)
{
  std::uniform_int_distribution<uint32_t> dist(min, max);
  return dist(rand_generator);
}

#ifdef __CUDACC__
__host__
#endif
static size_t rand_size_t(size_t min = 0, size_t max = SIZE_MAX)
{
  std::uniform_int_distribution<size_t> dist(min, max);
  return dist(rand_generator);
}
