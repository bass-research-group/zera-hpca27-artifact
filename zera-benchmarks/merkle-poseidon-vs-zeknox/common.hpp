#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

inline void cuda_check(cudaError_t e, const char* file, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s:%d: %s\n", file, line, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CUDA_CHECK(x) cuda_check((x), __FILE__, __LINE__)
using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
inline void initialize(uint64_t* input, size_t words) {
    uint64_t seed = 0x5a45524120261004ULL;
    for (size_t i = 0; i < words; ++i) {
        uint64_t x = splitmix64(seed);
        // Canonical words for Zeknox's Goldilocks-facing BN128 wrapper.
        input[i] = x >= 0xffffffff00000001ULL ? x - 0xffffffff00000001ULL : x;
    }
}
struct Options {
    int logn = 18, trials = 10, warmups = 3;
    size_t leaf_words = 8;
    const char* dump = nullptr;
    Options(int argc, char** argv) {
        if (argc > 1) logn = std::atoi(argv[1]);
        if (argc > 2) trials = std::atoi(argv[2]);
        if (argc > 3) warmups = std::atoi(argv[3]);
        if (argc > 4) leaf_words = std::strtoul(argv[4], nullptr, 10);
        if (argc > 5) dump = argv[5];
        if (logn < 1 || logn > 21 || trials < 1 || warmups < 1 || leaf_words < 5 || leaf_words > 512) {
            std::fprintf(stderr, "usage: binary log2_leaves[1..21] trials warmups leaf_words[5..512] [tree_dump]\n");
            std::exit(2);
        }
    }
};
inline void output(const char* impl, const Options& o, const std::vector<double>& times, const uint64_t* root) {
    std::printf("implementation,log2_leaves,leaves,leaf_words,trial,wall_ms,root\n");
    for (size_t i = 0; i < times.size(); ++i) {
        std::printf("%s,%d,%zu,%zu,%zu,%.9f,", impl, o.logn, size_t(1) << o.logn, o.leaf_words, i, times[i]);
        for (int j = 0; j < 4; ++j) std::printf("%016llx", (unsigned long long)root[j]);
        std::printf("\n");
    }
}
inline void write_words(FILE* f, const uint64_t* p, size_t words) {
    if (std::fwrite(p, sizeof(uint64_t), words, f) != words) {
        std::perror("write tree"); std::exit(1);
    }
}
