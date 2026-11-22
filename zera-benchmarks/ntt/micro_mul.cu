// Micro-isolation of ONE field multiply's instruction count. A dependent chain
// of multiplies (acc = acc * b) forces the compiler to emit exactly one
// multiply per iteration with no vectorization/CSE across iterations, so the
// PTX loop body == the cost of a single multiply. Compile to PTX and count the
// mad/mul ops in the loop body.
#include "icicle/fields/snark_fields/bn254_scalar.h"
using namespace bn254;

extern "C" __global__ void chain_cuda_math(scalar_t *out, scalar_t a, scalar_t b, int reps) {
    scalar_t acc = a;
#pragma unroll 1
    for (int i = 0; i < reps; i++) acc = acc * b;   // Icicle operator* (Montgomery)
    *out = acc;
}
