// Untimed correctness oracle using Zeknox's original CPU hash implementation.
#include "common.hpp"
#include "poseidon/element_bn128.cu"
#include "poseidon/poseidon.cpp"
#include "poseidon/poseidon_bn128.cu"

int main(int argc, char** argv) {
    Options o(argc, argv);
    uint64_t input_vector[12] = {8917524657281059100ULL, 13029010200779371910ULL,
        16138660518493481604ULL, 17277322750214136960ULL, 1441151880423231822ULL};
    uint64_t expected[4] = {2163910501769503938ULL, 9976732063159483418ULL,
        662985512748194034ULL, 3626198389901409849ULL};
    uint64_t got[4];
    PoseidonBN128Hasher::cpu_hash_one(input_vector, 12, got);
    if (std::memcmp(expected, got, sizeof(got))) {
        std::fprintf(stderr, "FAIL: upstream Poseidon BN128 known-answer vector\n"); return 1;
    }
    size_t n = size_t(1) << o.logn;
    std::vector<uint64_t> input(n * o.leaf_words), tree((2 * n - 1) * 4);
    initialize(input.data(), input.size());
    for (size_t i = 0; i < n; ++i)
        PoseidonBN128Hasher::cpu_hash_one(input.data() + i * o.leaf_words, o.leaf_words, tree.data() + i * 4);
    size_t offset = 0;
    for (size_t width = n; width > 1; width /= 2) {
        for (size_t i = 0; i < width / 2; ++i)
            PoseidonBN128Hasher::cpu_hash_two(tree.data() + (offset + 2 * i) * 4,
                tree.data() + (offset + 2 * i + 1) * 4, tree.data() + (offset + width + i) * 4);
        offset += width;
    }
    output("cpu_reference", o, {0.0}, tree.data() + (2 * n - 2) * 4);
    if (o.dump) {
        FILE* f = std::fopen(o.dump, "wb");
        if (!f) { std::perror("open tree"); return 1; }
        write_words(f, tree.data(), tree.size());
        std::fclose(f);
    }
}
