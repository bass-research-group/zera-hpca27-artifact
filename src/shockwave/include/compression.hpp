// Some utilities for compressing and decompressing data
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

/**
 * Returns a human-readable size string.
 *
 * @param bytes the size in bytes
 * @return a human-readable size string
 */
auto get_human_readable_size(size_t bytes) -> std::string;

/**
 * Compresses the given data using gzip.
 *
 * @param data the data to compress
 * @return the compressed data
 */
auto gzip_compress(std::span<const uint8_t> data) -> std::vector<uint8_t>;