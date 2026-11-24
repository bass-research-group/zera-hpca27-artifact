#pragma once

#include <filesystem>

/**
 * @brief Baseline CPU implementation
 */
void impl_cpu_base(const std::filesystem::path &point_path,
                   const std::filesystem::path &scalar_path,
                   const std::filesystem::path &result_path);

/**
 * @brief Yrrid software's implementation
 */
void impl_yrrid(const std::filesystem::path &point_path, const std::filesystem::path &scalar_path,
                const std::filesystem::path &result_path);

/**
 * @brief Zera implementation
 */
void impl_zera(const std::filesystem::path &point_path, const std::filesystem::path &scalar_path,
               const std::filesystem::path &result_path);

/**
 * @brief Convert input jsons into a binary format for better performance reading
 */
void impl_convert(const std::filesystem::path &point_path,
                  const std::filesystem::path &scalar_path);

/**
 * @brief Check if the result is correct
 * @param result_path The path to the result file
 * @param result The expected result, in the form of "(x, y)"
 */
void check_result(const std::filesystem::path &result_path, const std::string &result);
