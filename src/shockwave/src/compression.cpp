#include "compression.hpp"

#include <stdexcept>

#include <fmt/format.h>
#include <zlib-ng.h>

auto get_human_readable_size(size_t bytes) -> std::string {
    const std::vector<std::string> units = {"B", "KB", "MB", "GB", "TB"};
    const size_t unit_size = 1024;
    size_t unit = 0;
    auto size = static_cast<double>(bytes);
    while (size >= unit_size && unit < units.size() - 1) {
        size /= unit_size;
        unit++;
    }
    return fmt::format("{:.2f} {}", size, units[unit]);
}

auto gzip_compress(std::span<const uint8_t> data) -> std::vector<uint8_t> {
    // Initialize zlib stream
    zng_stream strm;
    strm.zalloc = Z_NULL;
    strm.zfree = Z_NULL;
    strm.opaque = Z_NULL;

    // Initialize for gzip compression
    if (zng_deflateInit2(
            &strm, Z_DEFAULT_COMPRESSION, Z_DEFLATED,
            31, // 15|16 for gzip (31) = 15 (max window) + 16 (gzip)
            8,  // Default memory level
            Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("Failed to initialize zlib");
    }

    // Set up input
    strm.next_in = const_cast<Bytef *>(data.data()); // NOLINT
    strm.avail_in = data.size();

    // Prepare output buffer - compressed data is usually smaller
    std::vector<uint8_t> out_buffer;
    out_buffer.resize(data.size());
    strm.next_out = out_buffer.data();
    strm.avail_out = out_buffer.size();

    // Compress data
    std::vector<uint8_t> compressed;
    do {
        int ret = zng_deflate(&strm, Z_FINISH);
        if (ret == Z_STREAM_ERROR) {
            zng_deflateEnd(&strm);
            throw std::runtime_error("Compression error");
        }

        // If output buffer is full, append to result and continue
        if (strm.avail_out == 0) {
            compressed.insert(compressed.end(), out_buffer.begin(),
                              out_buffer.end());
            strm.next_out = out_buffer.data();
            strm.avail_out = out_buffer.size();
        }
    } while (strm.avail_out == 0);

    // Append remaining compressed data
    compressed.insert(
        compressed.end(), out_buffer.begin(),
        out_buffer.begin() +
            static_cast<ssize_t>(out_buffer.size() - strm.avail_out));

    // Clean up
    zng_deflateEnd(&strm);
    return compressed;
}