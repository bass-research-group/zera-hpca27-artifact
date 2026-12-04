#pragma once

// Parallel-loop abstraction for switching OpenCilk CPU workers and Kitsune
// Tapir GPU offload without rewriting call sites.
//
// Default (OpenCilk clang++ -fopencilk):
//   p3_parallel_for  -> cilk_for
//
// Kitsune GPU (kitsune_mario clang++ -ftapir=cuda), device TUs only:
//   -DP3_PARALLEL_FORALL   -> forall
//
// Kitsune / OpenCilk hybrid attribute offload (see zera-icicle-benchmarks):
//   -DP3_PARALLEL_CUDA_CILK -> [[zera::target("gpu"), zera::grain_size(1)]] parallel_for
//
// Complex C++ in loop bodies (std::span, virtuals, cross-TU calls) is not
// Kitsune-CUDA friendly. Prefer a separate device TU with plain field arithmetic
// (benchmarks/dft_kitsune) for GPU kernels.

#if defined(P3_PARALLEL_FORALL)
#include <kitsune.h>
#define p3_parallel_for forall
#define p3_parallel_spawn spawn
#define p3_parallel_scope /* serial host scope */
#elif defined(P3_PARALLEL_CUDA_CILK)
#include <zera.h>
#define p3_parallel_for                                                        \
  [[zera::target("gpu"), zera::grain_size(1)]] parallel_for
#define p3_parallel_spawn cilk_spawn
#define p3_parallel_scope cilk_scope
#else
#define p3_parallel_for cilk_for
#define p3_parallel_spawn cilk_spawn
#define p3_parallel_scope cilk_scope
#endif
