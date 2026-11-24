#include "icicle/curves/params/bls12_377.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
using namespace bls12_377;

static void read_exact(FILE *f, void *dst, size_t n) {
    if (fread(dst, 1, n, f) != n) {
        fprintf(stderr, "MSM dump read failed\n");
        std::exit(1);
    }
}

extern "C" void affine_to_can_hex(const affine_t *a_mont, char *out, int cap) {
    auto a = a_mont->from_montgomery();
    int n = 0;
    const uint32_t *xl = a.x.limbs_storage.limbs;
    const uint32_t *yl = a.y.limbs_storage.limbs;
    for (int i = 0; i < 6; i++) {
        uint64_t v = (uint64_t)xl[2 * i] | ((uint64_t)xl[2 * i + 1] << 32);
        n += snprintf(out + n, (size_t)(cap - n), "%016llx", (unsigned long long)v);
    }
    n += snprintf(out + n, (size_t)(cap - n), "_");
    for (int i = 0; i < 6; i++) {
        uint64_t v = (uint64_t)yl[2 * i] | ((uint64_t)yl[2 * i + 1] << 32);
        n += snprintf(out + n, (size_t)(cap - n), "%016llx", (unsigned long long)v);
    }
}

extern "C" int load_bls377_msm_dump(const char *path, int size, scalar_t *scalars, affine_t *points,
                                    char *expected_hex, int hex_cap) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open MSM_LOAD %s\n", path);
        return 1;
    }
    char mag[8];
    read_exact(f, mag, 8);
    if (std::memcmp(mag, "B377MSM1", 8) != 0) {
        fprintf(stderr, "bad MSM dump magic\n");
        return 1;
    }
    uint64_t n = 0;
    read_exact(f, &n, 8);
    if ((int)n != size) {
        fprintf(stderr, "MSM dump size mismatch got %llu want %d\n", (unsigned long long)n, size);
        return 1;
    }
    uint8_t xy[48];
    for (int i = 0; i < size; i++) {
        read_exact(f, xy, 48);
        points[i].x = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
        read_exact(f, xy, 48);
        points[i].y = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
    }
    uint8_t sc[32];
    for (int i = 0; i < size; i++) {
        read_exact(f, sc, 32);
        scalars[i] = scalar_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(sc)).to_montgomery();
    }
    affine_t exp;
    read_exact(f, xy, 48);
    exp.x = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
    read_exact(f, xy, 48);
    exp.y = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
    fclose(f);
    affine_to_can_hex(&exp, expected_hex, hex_cap);
    return 0;
}
