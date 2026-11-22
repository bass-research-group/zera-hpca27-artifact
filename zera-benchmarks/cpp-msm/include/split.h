#pragma once

#include <span>

#include "field.h"

template <size_t N, size_t W>
auto split(std::span<const Word> x) -> std::array<std::uint32_t, (N + W - 1) / W> {
    static_assert(W <= 32); // So the split windows fit into uint32_t
    constexpr size_t N_WINDOWS = (N + W - 1) / W;
    constexpr size_t N_WORDS = (N + N_BITS - 1) / N_BITS;

    std::array<std::uint32_t, N_WINDOWS> result{};

    // Force the compiler to unroll the loop. This will then trigger aggressive constant propagation
    // and inner loop unrolling and results in much of the code below being optimized away at
    // compile time.
#pragma clang unroll 256
    for (size_t i = 0; i < N_WINDOWS; i++) {
        const auto bit_start = i * W;
        const auto limb_start = bit_start / N_BITS;
        const auto bit_end = (i + 1) * W;
        const auto limb_end = std::min((bit_end - 1) / N_BITS, N_WORDS - 1);
        size_t window = 0;
        for (auto j = limb_start; j <= limb_end; j++) {
            // The least significant `unused_part` bits of the `j`-th limb are not used to construct
            // the ith window.
            const auto unused_part = j == limb_start ? bit_start - j * N_BITS : 0;
            // The least significant `used_part` bits, excluding the unused part above, are used to
            // construct the ith window.
            const auto used_part = j == limb_end ? std::min(N_BITS, bit_end - j * N_BITS) : N_BITS;
            // Shift out the unused part on the right
            const auto shifted = x[j] >> unused_part;
            // Mask out the unused part on the left
            const auto masked =
                used_part == N_BITS ? shifted : shifted & ((1u << (used_part - unused_part)) - 1);
            const auto left_shift = j * N_BITS + unused_part - bit_start;
            window |= masked << left_shift;
        }
        result[i] = window;
    }
    return result;
}