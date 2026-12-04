// Independent BLAKE3 CPU computation in a process without the Zera allocator.
#include "blake3_merkle_verify.hpp"

#include "icicle/hash/blake3.h"
#include "icicle/runtime.h"

#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 1;

    using namespace blake3_merkle_verify;
    std::ifstream file(argv[1], std::ios::binary);
    std::vector<uint8_t> input(rows * leaves * scalar_bytes);
    if (!file.read(reinterpret_cast<char *>(input.data()), input.size())) {
        std::cerr << "Cannot read BLAKE3 verification inputs from " << argv[1] << '\n';
        return 1;
    }

    ICICLE_CHECK(icicle_set_device({"CPU", 0}));
    const auto hasher = icicle::Blake3::create();
    const auto cfg = icicle::default_hash_config();
    using Digest = std::array<uint8_t, 32>;
    std::vector<Digest> level(leaves);
    for (std::size_t i = 0; i < leaves; ++i)
        ICICLE_CHECK(hasher.hash(input.data() + i * rows * scalar_bytes, rows * scalar_bytes, cfg, level[i].data()));
    for (std::size_t count = leaves / 2; count > 0; count /= 2) {
        for (std::size_t i = 0; i < count; ++i) {
            Digest result;
            ICICLE_CHECK(hasher.hash(level[2 * i].data(), 2 * sizeof(Digest), cfg, result.data()));
            level[i] = result;
        }
    }

    std::cout << "root: " << std::hex << std::setfill('0');
    for (uint8_t byte : level[0])
        std::cout << std::setw(2) << static_cast<unsigned>(byte);
    std::cout << '\n';
    return 0;
}
