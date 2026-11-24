#include "icicle/curves/params/bls12_377.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
using namespace bls12_377;

static void die(const char *m) {
    fprintf(stderr, "%s\n", m);
    std::exit(1);
}

static void read_exact(FILE *f, void *dst, size_t n) {
    if (fread(dst, 1, n, f) != n)
        die("read failed");
}

static void write_exact(FILE *f, const void *src, size_t n) {
    if (fwrite(src, 1, n, f) != n)
        die("write failed");
}

static void affine_to_can_hex(const affine_t *a_mont, char *out, int cap) {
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

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s dump.bin out_prefix\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f)
        die("open dump");
    char mag[8];
    read_exact(f, mag, 8);
    if (memcmp(mag, "B377MSM1", 8) != 0)
        die("magic");
    uint64_t n = 0;
    read_exact(f, &n, 8);
    auto *points = new affine_t[n];
    auto *scalars = new scalar_t[n];
    uint8_t xy[48];
    for (uint64_t i = 0; i < n; i++) {
        read_exact(f, xy, 48);
        points[i].x = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
        read_exact(f, xy, 48);
        points[i].y = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
    }
    uint8_t sc[32];
    for (uint64_t i = 0; i < n; i++) {
        read_exact(f, sc, 32);
        scalars[i] = scalar_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(sc)).to_montgomery();
    }
    affine_t exp;
    read_exact(f, xy, 48);
    exp.x = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
    read_exact(f, xy, 48);
    exp.y = point_field_t::reduce_from_bytes(reinterpret_cast<const std::byte *>(xy)).to_montgomery();
    fclose(f);

    char ppath[512], spath[512], epath[512];
    snprintf(ppath, sizeof(ppath), "%s.points", argv[2]);
    snprintf(spath, sizeof(spath), "%s.scalars", argv[2]);
    snprintf(epath, sizeof(epath), "%s.expected", argv[2]);
    FILE *pf = fopen(ppath, "wb");
    FILE *sf = fopen(spath, "wb");
    FILE *ef = fopen(epath, "w");
    if (!pf || !sf || !ef)
        die("open out");
    write_exact(pf, points, n * sizeof(affine_t));
    write_exact(sf, scalars, n * sizeof(scalar_t));
    char hex[256];
    affine_to_can_hex(&exp, hex, (int)sizeof(hex));
    fprintf(ef, "%s\n", hex);
    fclose(pf);
    fclose(sf);
    fclose(ef);
    printf("wrote %llu points to %s.*\n", (unsigned long long)n, argv[2]);
    printf("expected %s\n", hex);
    delete[] points;
    delete[] scalars;
    return 0;
}
