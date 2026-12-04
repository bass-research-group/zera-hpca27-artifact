// Zera's level-wise GPU Merkle construction, adapted to Zeknox's
// original Poseidon BN128 hash. Upstream hash sources are included unchanged.
#include "common.hpp"
#include <zera.h>
#include "poseidon/element_bn128.cu"
#include "poseidon/poseidon.cpp"
#include "poseidon/poseidon_bn128.cu"

extern "C" void __kitcuda_sync_current_stream();

// Equivalent to upstream cpu_hash_one, with stack storage instead of per-leaf
// heap allocation so that the function can be compiled for a GPU work item.
inline void hash_leaf(uint64_t* input, size_t words, uint64_t* output) {
    PoseidonPermutationBN128 perm;
    for (size_t off = 0; off < words; off += 8) {
        GoldilocksField chunk[8];
        size_t count = words - off < 8 ? words - off : 8;
        for (size_t j = 0; j < count; ++j) chunk[j] = GoldilocksField(input[off + j]);
        perm.set_from_slice(chunk, count, 0);
        perm.permute();
    }
    uint64_t state[12];
    perm.get_state_as_canonical_u64(state);
    for (int j = 0; j < 4; ++j) output[j] = state[j];
}

void construct(uint64_t* input, uint64_t* tree, size_t n, size_t leaf_words) {
    [[zera::deferred_sync, zera::target("gpu"), zera::grain_size(1)]]
    parallel_for (size_t i = 0; i < n; ++i) {
        hash_leaf(input + i * leaf_words, leaf_words, tree + i * 4);
    }
    size_t offset = 0;
    while (n > 1) {
        uint64_t* prev = tree + offset * 4;
        uint64_t* next = prev + n * 4;
        [[zera::deferred_sync, zera::target("gpu"), zera::grain_size(1)]]
        parallel_for (size_t i = 0; i < n / 2; ++i) {
            PoseidonBN128Hasher::cpu_hash_two(prev + i * 8, prev + i * 8 + 4, next + i * 4);
        }
        offset += n;
        n /= 2;
    }
    __kitcuda_sync_current_stream();
}

int main(int argc, char** argv) {
    Options o(argc, argv);
    size_t n = size_t(1) << o.logn;
    CUDA_CHECK(cudaSetDevice(0));
    // The native Zera compiler maps new[] to Kitsune's managed allocator.
    auto* input = new uint64_t[n * o.leaf_words];
    auto* tree = new uint64_t[(2 * n - 1) * 4];
    initialize(input, n * o.leaf_words);
    CUDA_CHECK(cudaMemPrefetchAsync(input, n * o.leaf_words * 8, 0));
    CUDA_CHECK(cudaMemPrefetchAsync(tree, (2 * n - 1) * 32, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < o.warmups; ++i) {
        construct(input, tree, n, o.leaf_words);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<double> times(o.trials);
    for (int i = 0; i < o.trials; ++i) {
        CUDA_CHECK(cudaDeviceSynchronize());
        auto start = Clock::now();
        construct(input, tree, n, o.leaf_words);
        CUDA_CHECK(cudaDeviceSynchronize());
        times[i] = elapsed_ms(start);
        CUDA_CHECK(cudaGetLastError());
    }
    output("zera", o, times, tree + (2 * n - 2) * 4);
    if (o.dump) {
        FILE* f = std::fopen(o.dump, "wb");
        if (!f) { std::perror("open tree"); return 1; }
        write_words(f, tree, (2 * n - 1) * 4);
        std::fclose(f);
    }
    delete[] tree;
    delete[] input;
}
