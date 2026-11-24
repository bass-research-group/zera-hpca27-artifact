#include <filesystem>
#include <string>

#include <fmt/core.h>

#include <argparse/argparse.hpp>

#include "impls.h"

int main(int argc, char **argv) {
    argparse::ArgumentParser program{"msm"};

    program.add_argument("-d", "--test-dir")
        .help("the directory containing the test data")
        .required();
    program.add_argument("-p", "--power-of-two")
        .help("the size of the test data in power of two")
        .required()
        .scan<'i', int>();
    program.add_argument("--impl")
        .help("the implementation to use")
        .default_value<std::string>("cpu-base");

    try {
        program.parse_args(argc, argv);
    } catch (const std::exception &err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        std::exit(1);
    }

    const std::filesystem::path root_path{program.get<std::string>("--test-dir")};
    const auto power_of_two = program.get<int>("--power-of-two");
    const auto point_path = root_path / "points" / fmt::format("{}-power-points.txt", power_of_two);
    const auto scalar_path =
        root_path / "scalars" / fmt::format("{}-power-scalars.txt", power_of_two);
    const auto result_path =
        root_path / "outputs" / fmt::format("{}-power-output.txt", power_of_two);
    for (const auto &path : {point_path, scalar_path, result_path}) {
        if (!std::filesystem::exists(path)) {
            fmt::print(stderr, "File {} does not exist\n", path.string());
            std::exit(1);
        }
    }

    const auto impl = program.get<std::string>("--impl");

    if (impl == "cpu-base") {
        impl_cpu_base(point_path, scalar_path, result_path);
    } else if (impl == "yrrid") {
        impl_yrrid(point_path, scalar_path, result_path);
    } else if (impl == "zera") {
        impl_zera(point_path, scalar_path, result_path);
    } else if (impl == "convert") {
        impl_convert(point_path, scalar_path);
    } else {
        fmt::print(stderr, "Unknown implementation: {}\n", impl);
        std::exit(1);
    }
    return 0;
}
