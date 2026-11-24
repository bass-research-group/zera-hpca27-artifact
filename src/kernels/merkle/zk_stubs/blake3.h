#pragma once
#include <cstdint>
#include <cstddef>
#define BLAKE3_OUT_LEN 32
struct blake3_hasher {
    int unused;
};
inline void blake3_hasher_init(blake3_hasher *) {}
inline void blake3_hasher_update(blake3_hasher *, const void *, size_t) {}
inline void blake3_hasher_finalize(blake3_hasher *, uint8_t *, size_t) {}
