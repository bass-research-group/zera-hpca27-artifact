// zptx multiply isolation via the REAL champion compile path (-ftapir=cuda).
// A forall over a tiny range, each doing a dependent chain of fmul, so the
// outlined GPU kernel body contains exactly `reps` multiplies. Build like the
// champion, cuobjdump the embedded PTX, count mad ops / reps.
#include "icicle/curves/params/bn254.h"
#include <cstdint>
#include <kitsune.h>
using namespace bn254;
using scalar_t = bn254::scalar_t;

#include "zptx_mul_inc_ftapir.h"   // zptx namespace + freduce + fmul

extern "C" void run_chain(scalar_t *out, const scalar_t *in, int m, int reps) {
    forall (int t = 0; t < m; t++) {
        scalar_t acc = in[t];
        const scalar_t b = in[t + 1];
        for (int i = 0; i < reps; i++) acc = fmul(acc, b);
        out[t] = acc;
    }
}

int main() { return 0; }
