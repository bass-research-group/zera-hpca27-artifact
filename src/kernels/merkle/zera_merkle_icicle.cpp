// Zera BLAKE3 Merkle tree over BN254 (ICICLE field types): the version that produced
// the published Zera BLAKE3 numbers (Cursor local history, 2026-10-04 13:13,
// recompiled for BN254). Same workload as icicle_merkle.cpp: 2^k leaves x 128 elements.
#include "icicle/merkle/merkle_tree.h"
#include "icicle/hash/blake3.h"
#include "icicle/curves/params/bn254.h"
#include <span>
#include <string_view>
#include "cilk.h"
#include "blake3.hpp"
#include <ctimer.h>

#include "blake3_merkle_verify.hpp"
using namespace bn254;

using BlakeHash = std::array<uint8_t, BLAKE3_OUT_LEN>;

std::string bytes_to_hex(const BlakeHash& hash) {
    std::ostringstream ss;
    ss << std::hex << std::setfill('0');
    for (uint8_t byte : hash) {
        ss << std::setw(2) << static_cast<int>(byte);
    }
    return ss.str();
}

template <typename T> auto next_half(std::span<T> span) -> std::span<T> {
    return std::span<T>{span.data() + span.size(), span.size() / 2};
}

double merklize(size_t n_rows, size_t n_cols, scalar_t* input,
                BlakeHash *root = nullptr) {
	ctimer_t t;
	ctimer_start(&t);	

	int input_size = n_rows * n_cols;

    auto hashes = std::make_unique<BlakeHash[]>(2 * n_cols - 1);

    // Start by hashing every column
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < n_cols; i++) {
		size_t j = 0;
        const auto next_data = [&](uint32_t *msg_block) {
            auto *msg_block_64 = reinterpret_cast<scalar_t *>(msg_block);
            // Now if you omit this pragma, kitsune will miscompile.
            // WTF???
            _Pragma("unroll") for (size_t k = 0;
                                   k < blake3::BLOCK_SIZE / sizeof(scalar_t);
                                   k++, j++) {
                // const auto raw = static_cast<uint64_t>(
                //     secret.evals_encoded[j * size.n_cols + i]);
                msg_block_64[k] = input[i * n_rows + j];
            }
        };
        // whoops
        blake3::hash_multi(hashes[i].data(), n_rows * sizeof(scalar_t),
                           next_data);
    }
	
    std::span<BlakeHash> prev_layer{hashes.get(), n_cols};
    std::span<BlakeHash> cur_layer = next_half(prev_layer);
    while (cur_layer.size() >= 1) {
        tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < cur_layer.size();
                                          i++) {
			blake3::hash_64(prev_layer[2 * i].data(), cur_layer[i].data());
        }
        prev_layer = cur_layer;
        cur_layer = next_half(prev_layer);
    }
    sync_current_stream();
	ctimer_stop(&t);
    if (root) *root = hashes[2 * n_cols - 2];

	ctimer_measure(&t);
	long ns = timespec_nsec(t.elapsed);
	return ns / 1000000.0;
}

void run_benchmark(int num_leaves, int trials) {
	std::cout << "\n=== Zera merkle tree, size=" << num_leaves << " ===" << std::endl;
	int n_rows = 128;
	int input_size = n_rows * num_leaves; 
	auto input = std::make_unique<scalar_t[]>(input_size);
	scalar_t::rand_host_many(input.get(), input_size);

	for (int i = 0; i < 3; i++) {
		merklize(n_rows, num_leaves, input.get());
	}

	double total_time = 0;	
	for (int i = 0; i < trials; i++) {
		total_time += merklize(n_rows, num_leaves, input.get());
	}

	double ms = total_time / trials;

    std::cout << "avg time: "
              << ms
              << " ms" << std::endl;
}

int main(int argc, char **argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--verify") {
        using namespace blake3_merkle_verify;
        static_assert(sizeof(scalar_t) == scalar_bytes);
        auto input = std::make_unique<scalar_t[]>(rows * leaves);
        scalar_t::rand_host_many(input.get(), rows * leaves);
        if (!write_inputs(argv[2], input.get())) {
            std::cerr << "Cannot write BLAKE3 verification inputs to " << argv[2] << "\n";
            return 1;
        }
        BlakeHash root{};
        merklize(rows, leaves, input.get(), &root);
        std::cout << "root: " << bytes_to_hex(root) << "\n";
        return 0;
    }
	int sizes[] = {1 << 18, 1 << 19, 1 << 20, 1 << 21};
    int trials = 3;

	for (int size : sizes) {
		run_benchmark(size, trials);
	}
}
