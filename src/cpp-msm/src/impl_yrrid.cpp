//
// Created by Chengyuan Ma on 2024/5/21.
//

#include <fstream>
#include <vector>

#include <nlohmann/json.hpp>

#include "elliptic_curve.h"
#include "impls.h"

using json = nlohmann::json;

extern "C" void yrrid_msm(int count, int bits, const uint64_t *points, const uint64_t *scalars,
                          uint64_t *result);

void impl_yrrid(const std::filesystem::path &point_path, const std::filesystem::path &scalar_path,
                const std::filesystem::path &result_path) {
    using namespace std::chrono;

    auto start = high_resolution_clock::now();
    const auto point_path_bin = point_path.parent_path() / (point_path.stem().string() + ".bin");
    std::ifstream point_file{point_path_bin, std::ios::binary};
    const size_t count = std::filesystem::file_size(point_path_bin) / sizeof(EdwardsProjective);
    std::vector<EdwardsProjective> points(count);
    point_file.read(reinterpret_cast<char *>(points.data()), // NOLINT
                    static_cast<std::streamsize>(points.size() * sizeof(EdwardsProjective)));
    point_file.close();

    const auto scalar_path_bin = scalar_path.parent_path() / (scalar_path.stem().string() + ".bin");
    std::ifstream scalar_file{scalar_path_bin, std::ios::binary};
    std::vector<Scalar> scalars(std::filesystem::file_size(scalar_path_bin) / sizeof(Scalar));
    scalar_file.read(reinterpret_cast<char *>(scalars.data()), // NOLINT
                     static_cast<std::streamsize>(scalars.size() * sizeof(Scalar)));
    scalar_file.close();

    std::vector<uint64_t> points_xy(count * 8);
    for (size_t i = 0; i < count; i++) {
        const FqElem &x = points[i].x;
        const FqElem &y = points[i].y;
        FqElem t;
        t.mont_reduce(x.limbs[0], x.limbs[1], x.limbs[2], x.limbs[3], 0, 0, 0, 0);
        std::copy(t.limbs, t.limbs + 4, points_xy.data() + i * 8);
        t.mont_reduce(y.limbs[0], y.limbs[1], y.limbs[2], y.limbs[3], 0, 0, 0, 0);
        std::copy(t.limbs, t.limbs + 4, points_xy.data() + i * 8 + 4);
    }
    auto end = high_resolution_clock::now();
    fmt::println("Reading data took {} ms", duration_cast<milliseconds>(end - start).count());

    uint64_t result[8];
    yrrid_msm(count, 14, points_xy.data(), reinterpret_cast<uint64_t *>(scalars.data()), result);
    Scalar x, y;
    std::copy(result, result + 4, x.data());
    std::copy(result + 4, result + 8, y.data());
    fmt::println("sum = ({}, {})", x, y);

    check_result(result_path, fmt::format("({}, {})", x, y));
}
