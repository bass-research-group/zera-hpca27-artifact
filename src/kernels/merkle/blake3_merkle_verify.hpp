#pragma once

#include <cstddef>
#include <fstream>

namespace blake3_merkle_verify {
inline constexpr std::size_t rows = 128;
inline constexpr std::size_t leaves = 256;
inline constexpr std::size_t scalar_bytes = 32;

inline bool write_inputs(const char *path, const void *input) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char *>(input), rows * leaves * scalar_bytes);
    file.close();
    return static_cast<bool>(file);
}
}
