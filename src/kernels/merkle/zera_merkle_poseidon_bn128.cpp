#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include <ctimer.h>

#ifdef ZERA_GPU
#include "cilk.h"
#define PAR_FOR tapir_deferred_sync cilk_gpu_for
#else
#include <cilk/cilk.h>
#define PAR_FOR cilk_for
#define sync_current_stream()
#endif

#include "poseidon/element_bn128.cu"
#include "poseidon_bn128_hash.hpp"

static void merklize(u64 *leaves, u64 *digests, u64 *cap, int n, int leaf_u64) {
    const int D = 2 * n - 2;
    u64 *digests_curr = digests + (D - n) * HASH_SIZE_U64_BN128;

    PAR_FOR (int i = 0; i < n; i++) {
        poseidon_bn128_hash_one(leaves + (u64)i * leaf_u64, (u64)leaf_u64,
                                digests_curr + (u64)i * HASH_SIZE_U64_BN128);
    }

    u32 r = (u32)std::log2((double)n) - 1;
    u32 last_index = (u32)(D - n);
    for (; r > 0; r--) {
        last_index -= (1u << r);
        u64 *base = digests + (u64)last_index * HASH_SIZE_U64_BN128;
        const int round = 1 << r;
        PAR_FOR (int idx = 0; idx < round; idx++) {
            u32 left_idx = 2 * (idx + 1) + last_index;
            u32 right_idx = left_idx + 1;
            poseidon_bn128_hash_two(base + (u64)left_idx * HASH_SIZE_U64_BN128,
                                    base + (u64)right_idx * HASH_SIZE_U64_BN128,
                                    base + (u64)idx * HASH_SIZE_U64_BN128);
        }
    }
    poseidon_bn128_hash_two(digests, digests + HASH_SIZE_U64_BN128, cap);
    sync_current_stream();
}

static void fill_leaves(u64 *leaves, size_t n) {
    for (size_t i = 0; i < n; i++)
        leaves[i] = 0x9E3779B97F4A7C15ull * (i + 1);
}

static void print_root(const u64 cap[4]) {
    const auto *b = reinterpret_cast<const uint8_t *>(cap);
    for (int i = 0; i < 32; i++)
        printf("%02x", b[i]);
}

void run_benchmark(int log_n, int trials, int leaf_u64) {
    const int n = 1 << log_n;
    const int D = 2 * n - 2;
    auto leaves = std::make_unique<u64[]>((size_t)n * leaf_u64);
    auto digests = std::make_unique<u64[]>((size_t)D * HASH_SIZE_U64_BN128);
    u64 cap[4] = {};
    fill_leaves(leaves.get(), (size_t)n * leaf_u64);

    std::cout << "\n=== Zera merkle PoseidonBN128, leaves=2^" << log_n
              << " leaf_u64=" << leaf_u64 << " ===" << std::endl;

    for (int i = 0; i < 3; i++)
        merklize(leaves.get(), digests.get(), cap, n, leaf_u64);

    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++)
        merklize(leaves.get(), digests.get(), cap, n, leaf_u64);
    ctimer_stop(&t);
    ctimer_measure(&t);
    double ms = timespec_nsec(t.elapsed) / 1000000.0 / trials;
    std::cout << "avg time: " << ms << " ms" << std::endl;
    printf("zera,poseidon_bn128,%d,%.6f,root: ", n, ms);
    print_root(cap);
    printf("\n");
}

int main(int argc, char **argv) {
    int leaf = argc > 1 ? atoi(argv[1]) : 4;
    if (argc > 2 && std::strcmp(argv[2], "--verify") == 0) {
        constexpr int n = 1 << 8;
        auto leaves = std::make_unique<u64[]>((size_t)n * leaf);
        auto digests = std::make_unique<u64[]>((2 * n - 2) * HASH_SIZE_U64_BN128);
        u64 cap[4] = {};
        fill_leaves(leaves.get(), (size_t)n * leaf);
        merklize(leaves.get(), digests.get(), cap, n, leaf);
        printf("root: ");
        print_root(cap);
        printf("\n");
        return 0;
    }
    const int sizes[] = {18, 19, 20, 21};
    for (int log_n : sizes)
        run_benchmark(log_n, 3, leaf);
    return 0;
}
