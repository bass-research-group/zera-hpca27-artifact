#include <filesystem>
#include <fstream>
#include <vector>

#include <nlohmann/json.hpp>

#include "elliptic_curve.h"
#include "field.h"
#include "impls.h"

using json = nlohmann::json;

void impl_convert(const std::filesystem::path &point_path,
                  const std::filesystem::path &scalar_path) {

    std::ifstream point_file{point_path};
    std::string line;
    std::vector<EdwardsProjective> points;
    while (std::getline(point_file, line)) {
        const json j = json::parse(line);
        const EdwardsProjective point{
            .x = FqElem{j["x"].get<std::string>()},
            .y = FqElem{j["y"].get<std::string>()},
            .t = FqElem{j["t"].get<std::string>()},
            .z = FqElem{j["z"].get<std::string>()},
        };
        points.emplace_back(point);
    }

    std::ifstream scalar_file{scalar_path};
    std::vector<Scalar> scalars;
    while (std::getline(scalar_file, line)) {
        line.erase(std::remove(line.begin(), line.end(), '\n'), line.end());
        scalars.emplace_back();
        bigint_from_string<SCALAR_N_WORDS>(scalars.back().data(), line);
    }

    const auto point_output_path = point_path.parent_path() / (point_path.stem().string() + ".bin");
    std::ofstream point_output_file{point_output_path, std::ios::binary};
    point_output_file.write(
        reinterpret_cast<const char *>(points.data()), // NOLINT
        static_cast<std::streamsize>(points.size() * sizeof(EdwardsProjective)));
    point_output_file.close();

    const auto scalar_output_path =
        scalar_path.parent_path() / (scalar_path.stem().string() + ".bin");
    std::ofstream scalar_output_file{scalar_output_path, std::ios::binary};
    scalar_output_file.write(reinterpret_cast<const char *>(scalars.data()), // NOLINT
                             static_cast<std::streamsize>(scalars.size() * sizeof(Scalar)));
    scalar_output_file.close();
}