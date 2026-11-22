//
// Created by Chengyuan Ma on 2024/5/21.
//

#include <fstream>

#include <fmt/core.h>

#include "impls.h"

void check_result(const std::filesystem::path &result_path, const std::string &result) {
    std::ifstream result_file{result_path};
    std::string result_line;
    std::getline(result_file, result_line);
    if (result_line != result) {
        fmt::print("Wrong output. Expected: {}\n", result_line);
    } else {
        fmt::print("Correct output\n");
    }
}
