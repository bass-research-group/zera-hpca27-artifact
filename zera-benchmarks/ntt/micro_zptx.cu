// Micro-isolation of the champion's zptx (Barrett) multiply, mirroring
// micro_mul.cu. Dependent chain -> one multiply per loop iteration.
#include "icicle/curves/params/bn254.h"
#include <cstdint>
using namespace bn254;

#include "zptx_mul_inc.h"   // zptx namespace + freduce + fmul (generated)

extern "C" __global__ void chain_zptx(scalar_t *out, scalar_t a, scalar_t b, int reps) {
    scalar_t acc = a;
#pragma unroll 1
    for (int i = 0; i < reps; i++) acc = fmul(acc, b);
    *out = acc;
}
