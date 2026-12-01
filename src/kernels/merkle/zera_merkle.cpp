#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <span>
#include <string_view>
#include <vector>

#include "blake3.hpp"
#include "cilk.h"
#include <ctimer.h>

#include "blake3_merkle_verify.hpp"

#ifndef BLAKE3_OUT_LEN
#define BLAKE3_OUT_LEN 32
#endif

// Match ../zksnarks: Scalar = BN254 (4×u64), BlakeHash = 32-byte BLAKE3.
using Scalar = std::array<uint64_t, 4>;
using BlakeHash = std::array<uint8_t, BLAKE3_OUT_LEN>;

static_assert(sizeof(Scalar) == 32);

std::string bytes_to_hex(const BlakeHash &hash) {
    std::ostringstream ss;
    ss << std::hex << std::setfill('0');
    for (uint8_t byte : hash)
        ss << std::setw(2) << static_cast<int>(byte);
    return ss.str();
}

template <typename T> auto next_half(std::span<T> span) -> std::span<T> {
    return std::span<T>{span.data() + span.size(), span.size() / 2};
}

// Same algorithm as zksnarks ligero::merklize with USE_IN_HOUSE_BLAKE3.
// Input is column-major (CUDA's layout after transpose): leaf i is
// input[i * n_rows + 0 .. n_rows).
double merklize(size_t n_rows, size_t n_cols, const Scalar *input,
                BlakeHash *root_out = nullptr) {
    ctimer_t t;
    ctimer_start(&t);

    std::vector<BlakeHash> hashes(2 * n_cols - 1);

    tapir_deferred_sync cilk_gpu_for (int i = 0; i < (int)n_cols; i++) {
        size_t j = 0;
        const auto next_data = [&](uint32_t *msg_block) {
            auto *msg_block_64 = reinterpret_cast<Scalar *>(msg_block);
            _Pragma("unroll") for (size_t k = 0;
                                   k < blake3::BLOCK_SIZE / sizeof(Scalar);
                                   k++, j++) {
                msg_block_64[k] = input[(size_t)i * n_rows + j];
            }
        };
        blake3::hash_multi(hashes[(size_t)i].data(), n_rows * sizeof(Scalar),
                           next_data);
    }

    std::span<BlakeHash> prev_layer{hashes.data(), n_cols};
    std::span<BlakeHash> cur_layer = next_half(prev_layer);
    while (cur_layer.size() >= 1) {
        tapir_deferred_sync cilk_gpu_for (int i = 0; i < (int)cur_layer.size();
                                          i++) {
            blake3::hash_64(prev_layer[2 * (size_t)i].data(),
                            cur_layer[(size_t)i].data());
        }
        prev_layer = cur_layer;
        cur_layer = next_half(prev_layer);
    }
    sync_current_stream();
    if (root_out)
        *root_out = hashes[2 * n_cols - 2];
    ctimer_stop(&t);
    ctimer_measure(&t);
    return timespec_nsec(t.elapsed) / 1000000.0;
}

void fill_leaves(Scalar *input, size_t n_scalars) {
    auto *u = reinterpret_cast<uint64_t *>(input);
    for (size_t i = 0; i < n_scalars * 4; i++)
        u[i] = 0x9E3779B97F4A7C15ull * (i + 1);
}

void run_benchmark(int n_cols, int trials) {
    constexpr int n_rows = 128;
    std::cout << "\n=== Zera merkle BLAKE3 (zksnarks), BN254, n_rows=" << n_rows
              << " n_cols=" << n_cols << " ===" << std::endl;
    auto input = std::make_unique<Scalar[]>((size_t)n_rows * (size_t)n_cols);
    fill_leaves(input.get(), (size_t)n_rows * (size_t)n_cols);

    for (int i = 0; i < 3; i++)
        merklize(n_rows, (size_t)n_cols, input.get());

    double total = 0;
    BlakeHash root{};
    for (int i = 0; i < trials; i++)
        total += merklize(n_rows, (size_t)n_cols, input.get(), &root);
    double ms = total / trials;
    std::cout << "avg time: " << ms << " ms" << std::endl;
    std::cout << "root: " << bytes_to_hex(root) << std::endl;
    printf("zera,blake3,%d,%.6f,%s\n", n_cols, ms, bytes_to_hex(root).c_str());
}

int main(int argc, char **argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--verify") {
        using namespace blake3_merkle_verify;
        static_assert(sizeof(Scalar) == scalar_bytes);
        auto input = std::make_unique<Scalar[]>(rows * leaves);
        fill_leaves(input.get(), rows * leaves);
        if (!write_inputs(argv[2], input.get())) {
            std::cerr << "Cannot write BLAKE3 verification inputs to " << argv[2] << "\n";
            return 1;
        }
        BlakeHash root{};
        merklize(rows, leaves, input.get(), &root);
        std::cout << "root: " << bytes_to_hex(root) << "\n";
        return 0;
    }
    const int sizes[] = {1 << 18, 1 << 19, 1 << 20, 1 << 21};
    for (int n : sizes)
        run_benchmark(n, 3);
    return 0;
}
