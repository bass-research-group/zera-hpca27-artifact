#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <omp.h>

#include "merkle/merkle.h"
#include "poseidon/poseidon_bn128.hpp"

template <class H>
static void merklize(u64 *leaves, u64 *digests, u64 *cap, int n, int leaf_u64) {
    const int D = 2 * n - 2;
    u64 *digests_curr = digests + (D - n) * HASH_SIZE_U64;
#pragma omp parallel for
    for (int i = 0; i < n; i++)
        H::cpu_hash_one(leaves + (u64)i * leaf_u64, (u64)leaf_u64,
                        digests_curr + (u64)i * HASH_SIZE_U64);

    u32 r = (u32)log2((double)n) - 1;
    u32 last_index = (u32)(D - n);
    for (; r > 0; r--) {
        last_index -= (1u << r);
        u64 *base = digests + (u64)last_index * HASH_SIZE_U64;
        const int round = 1 << r;
#pragma omp parallel for
        for (int idx = 0; idx < round; idx++) {
            u32 left_idx = 2 * (idx + 1) + last_index;
            u32 right_idx = left_idx + 1;
            H::cpu_hash_two(base + (u64)left_idx * HASH_SIZE_U64,
                            base + (u64)right_idx * HASH_SIZE_U64,
                            base + (u64)idx * HASH_SIZE_U64);
        }
    }
    H::cpu_hash_two(digests, digests + HASH_SIZE_U64, cap);
}

static void print_root(const u64 cap[4]) {
    const auto *b = reinterpret_cast<const uint8_t *>(cap);
    for (int i = 0; i < 32; i++)
        printf("%02x", b[i]);
}

int main(int argc, char **argv) {
    int leaf = argc > 1 ? atoi(argv[1]) : 4;
    int trials = 3;
    omp_set_num_threads(20);
    printf("zeknox cpu PoseidonBN128 OMP=%d leaf_u64=%d\n", omp_get_max_threads(),
           leaf);

    const bool verify = argc > 2 && std::strcmp(argv[2], "--verify") == 0;
    const int logs[] = {verify ? 8 : 18, 19, 20, 21};
    for (int log_n : logs) {
        const int n = 1 << log_n;
        const int D = 2 * n - 2;
        std::vector<u64> leaves((size_t)n * leaf);
        std::vector<u64> digests((size_t)D * HASH_SIZE_U64);
        u64 cap[4] = {};
        for (size_t i = 0; i < leaves.size(); i++)
            leaves[i] = 0x9E3779B97F4A7C15ull * (i + 1);

        auto run = [&] {
            merklize<PoseidonBN128Hasher>(leaves.data(), digests.data(), cap, n,
                                          leaf);
        };
        if (verify) {
            run();
            printf("root: ");
            print_root(cap);
            printf("\n");
            return 0;
        }
        for (int i = 0; i < 3; i++)
            run();
        double total = 0;
        for (int i = 0; i < trials; i++) {
            auto t0 = std::chrono::steady_clock::now();
            run();
            auto t1 = std::chrono::steady_clock::now();
            total += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        printf("zeknox,poseidon_bn128,cpu,%d,%.6f,root: ", n, total / trials);
        print_root(cap);
        printf("\n");
        fflush(stdout);
    }
    return 0;
}
