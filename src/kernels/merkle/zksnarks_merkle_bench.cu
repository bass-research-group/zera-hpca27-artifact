#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "ctimer.h"

void blake3_hash_64_cuda(const uint8_t *msg_dev, uint8_t *out_dev, size_t n,
                         cudaStream_t stream);
void blake3_hash_multi_cuda(const uint8_t *msg_dev, uint8_t *out_dev, size_t n,
                            size_t m, cudaStream_t stream);

static void ck(cudaError_t e, const char *w) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

static void merklize(uint8_t *leaves, uint8_t *hashes, int n_cols, size_t leaf_bytes) {
    blake3_hash_multi_cuda(leaves, hashes, (size_t)n_cols, leaf_bytes, 0);
    size_t n_to_hash = (size_t)n_cols;
    uint8_t *next = hashes;
    while (n_to_hash > 1) {
        uint8_t *tmp = next;
        next += n_to_hash * 32;
        n_to_hash /= 2;
        blake3_hash_64_cuda(tmp, next, n_to_hash, 0);
    }
    ck(cudaDeviceSynchronize(), "sync");
}

int main(int argc, char **argv) {
    const int n_rows = 128;
    const size_t leaf_bytes = (size_t)n_rows * 32; // BN254 Scalar, same as zksnarks
    int trials = argc > 1 ? atoi(argv[1]) : 3;
    const int logs[] = {18, 19, 20, 21};

    printf("zksnarks CUDA BLAKE3 merkle (ligero), BN254 Scalar, n_rows=%d\n",
           n_rows);

    for (int lg : logs) {
        const int n_cols = 1 << lg;
        const size_t n_scalars = (size_t)n_cols * (size_t)n_rows;
        const size_t leaf_bytes_total = n_scalars * 32;
        const size_t hash_bytes = (size_t)(2 * n_cols - 1) * 32;

        std::vector<uint64_t> host(n_scalars * 4);
        for (size_t i = 0; i < host.size(); i++)
            host[i] = 0x9E3779B97F4A7C15ull * (i + 1);

        uint8_t *leaves = nullptr;
        uint8_t *hashes = nullptr;
        ck(cudaMalloc(&leaves, leaf_bytes_total), "leaves");
        ck(cudaMalloc(&hashes, hash_bytes), "hashes");
        ck(cudaMemcpy(leaves, host.data(), leaf_bytes_total, cudaMemcpyHostToDevice),
           "h2d");

        for (int i = 0; i < 3; i++)
            merklize(leaves, hashes, n_cols, leaf_bytes);

        ctimer_t t;
        ctimer_start(&t);
        for (int i = 0; i < trials; i++)
            merklize(leaves, hashes, n_cols, leaf_bytes);
        ctimer_stop(&t);
        ctimer_measure(&t);
        double ms = timespec_nsec(t.elapsed) / 1000000.0 / trials;

        uint8_t root[32];
        ck(cudaMemcpy(root, hashes + hash_bytes - 32, 32, cudaMemcpyDeviceToHost),
           "root");
        printf("\n=== zksnarks CUDA merkle blake3, size=%d ===\n", n_cols);
        printf("avg time: %.6f ms\n", ms);
        printf("zksnarks,blake3,%d,%.6f,", n_cols, ms);
        for (int i = 0; i < 32; i++)
            printf("%02x", root[i]);
        printf("\n");

        cudaFree(leaves);
        cudaFree(hashes);
    }
    return 0;
}
