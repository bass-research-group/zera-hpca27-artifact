#include "common.hpp"
#include "merkle/merkle.h"

int main(int argc, char** argv) {
    Options o(argc, argv);
    size_t n = size_t(1) << o.logn;
    CUDA_CHECK(cudaSetDevice(0));
    uint64_t *input, *digests, *root;
    CUDA_CHECK(cudaMallocManaged(&input, n * o.leaf_words * 8));
    CUDA_CHECK(cudaMallocManaged(&digests, (2 * n - 2) * 32));
    CUDA_CHECK(cudaMallocManaged(&root, 32));
    initialize(input, n * o.leaf_words);
    CUDA_CHECK(cudaMemPrefetchAsync(input, n * o.leaf_words * 8, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(digests, (2 * n - 2) * 32, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(root, 32, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto construct = [&] {
        fill_digests_buf_linear_gpu_with_gpu_ptr(digests, root, input,
            2 * n - 2, 1, n, o.leaf_words, 0, HashPoseidonBN128, 0);
    };
    for (int i = 0; i < o.warmups; ++i) {
        construct();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<double> times(o.trials);
    for (int i = 0; i < o.trials; ++i) {
        CUDA_CHECK(cudaDeviceSynchronize());
        auto start = Clock::now();
        construct();
        CUDA_CHECK(cudaDeviceSynchronize());
        times[i] = elapsed_ms(start);
        CUDA_CHECK(cudaGetLastError());
    }
    output("zeknox", o, times, root);
    if (o.dump) {
        FILE* f = std::fopen(o.dump, "wb");
        if (!f) { std::perror("open tree"); return 1; }
        // Normalize Zeknox's root-first layout to Zera's leaf-first layers.
        for (size_t width = n; width >= 2; width /= 2)
            write_words(f, digests + (width - 2) * 4, width * 4);
        write_words(f, root, 4);
        std::fclose(f);
    }
    CUDA_CHECK(cudaFree(root));
    CUDA_CHECK(cudaFree(digests));
    CUDA_CHECK(cudaFree(input));
}
