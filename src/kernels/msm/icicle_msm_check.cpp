#include "icicle/runtime.h"
#include "icicle/msm.h"
#include "icicle/curves/params/bls12_377.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
using namespace bls12_377;

static void hex_affine(const affine_t &a_mont, char *out) {
    auto a = a_mont.from_montgomery();
    int n = 0;
    const uint32_t *xl = a.x.limbs_storage.limbs;
    const uint32_t *yl = a.y.limbs_storage.limbs;
    for (int i = 0; i < 6; i++) {
        uint64_t v = (uint64_t)xl[2 * i] | ((uint64_t)xl[2 * i + 1] << 32);
        n += snprintf(out + n, 32, "%016llx", (unsigned long long)v);
    }
    out[n++] = '_';
    for (int i = 0; i < 6; i++) {
        uint64_t v = (uint64_t)yl[2 * i] | ((uint64_t)yl[2 * i + 1] << 32);
        n += snprintf(out + n, 32, "%016llx", (unsigned long long)v);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s log_n prefix\n", argv[0]);
        return 1;
    }
    int log_n = atoi(argv[1]);
    int size = 1 << log_n;
    char ppath[512], spath[512], epath[512];
    snprintf(ppath, sizeof(ppath), "%s.points", argv[2]);
    snprintf(spath, sizeof(spath), "%s.scalars", argv[2]);
    snprintf(epath, sizeof(epath), "%s.expected", argv[2]);
    auto points = std::make_unique<affine_t[]>(size);
    auto scalars = std::make_unique<scalar_t[]>(size);
    FILE *pf = fopen(ppath, "rb");
    FILE *sf = fopen(spath, "rb");
    FILE *ef = fopen(epath, "r");
    if (!pf || !sf || !ef) {
        fprintf(stderr, "missing raw files\n");
        return 1;
    }
    if (fread(points.get(), sizeof(affine_t), (size_t)size, pf) != (size_t)size)
        return 1;
    if (fread(scalars.get(), sizeof(scalar_t), (size_t)size, sf) != (size_t)size)
        return 1;
    char expected[256] = {};
    if (!fgets(expected, sizeof(expected), ef))
        return 1;
    for (char *p = expected; *p; p++)
        if (*p == '\n')
            *p = 0;
    fclose(pf);
    fclose(sf);
    fclose(ef);

    icicle_load_backend_from_env_or_default();
    icicle_set_device({"CUDA", 0});
    auto config = default_msm_config();
    config.batch_size = 1;
    config.are_results_on_device = true;
    config.are_scalars_on_device = true;
    config.are_points_on_device = true;
    scalar_t *scalars_d;
    affine_t *points_d;
    projective_t *result_d;
    icicle_malloc((void **)&scalars_d, sizeof(scalar_t) * size);
    icicle_malloc((void **)&points_d, sizeof(affine_t) * size);
    icicle_malloc((void **)&result_d, sizeof(projective_t));
    icicle_copy(scalars_d, scalars.get(), sizeof(scalar_t) * size);
    icicle_copy(points_d, points.get(), sizeof(affine_t) * size);
    msm(scalars_d, points_d, size, config, result_d);
    projective_t sum;
    icicle_copy(&sum, result_d, sizeof(projective_t));
    icicle_free(scalars_d);
    icicle_free(points_d);
    icicle_free(result_d);
    char got[256] = {};
    hex_affine(sum.to_affine(), got);
    printf("result %s\n", got);
    if (strcmp(got, expected) != 0) {
        fprintf(stderr, "ICICLE_MISMATCH expected %s\n", expected);
        return 1;
    }
    printf("icicle_vs_expected,OK\n");
    return 0;
}
