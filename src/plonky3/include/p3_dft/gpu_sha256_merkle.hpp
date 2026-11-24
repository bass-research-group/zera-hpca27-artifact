#pragma once

#include "p3_sha256.hpp"
#include "p3_symmetric/compression.hpp"
#include "p3_symmetric/serializing_hasher.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace p3_dft {

using GpuSha256Digest = std::array<std::uint8_t, 32>;

namespace detail {

struct CachedGpuSha256Tree {
  std::size_t height;
  std::vector<std::uint8_t> digests;
};

inline std::mutex gpu_sha256_cache_mutex;
inline std::unordered_map<const void *, CachedGpuSha256Tree>
    gpu_sha256_cache;
inline std::atomic<bool> gpu_sha256_enabled = false;

} // namespace detail

inline void cache_gpu_sha256_tree(const void *matrix_data, std::size_t height,
                                  std::vector<std::uint8_t> digests) {
  std::lock_guard lock(detail::gpu_sha256_cache_mutex);
  detail::gpu_sha256_cache.insert_or_assign(
      matrix_data,
      detail::CachedGpuSha256Tree{height, std::move(digests)});
}

inline void discard_gpu_sha256_tree(const void *matrix_data) {
  std::lock_guard lock(detail::gpu_sha256_cache_mutex);
  detail::gpu_sha256_cache.erase(matrix_data);
}

inline bool gpu_sha256_merkle_enabled(std::size_t matrix_width) {
  // Tiny quotient matrices are faster on CPU and are commonly committed as a
  // multi-matrix batch that cannot reuse independently hashed row digests.
  return detail::gpu_sha256_enabled.load(std::memory_order_relaxed) &&
         std::getenv("P3_GPU_SHA256_DISABLE") == nullptr &&
         matrix_width >= 64;
}

// Drop-in replacement for SerializingHasher<Sha256>. Verification and cache
// misses use the ordinary CPU implementation; a single-matrix Merkle commit
// can consume digest layers produced beside the GPU LDE.
class GpuSha256FieldHash {
public:
  GpuSha256FieldHash()
      : fallback_(p3_sha256::Sha256{}) {
    detail::gpu_sha256_enabled.store(true, std::memory_order_relaxed);
  }

  template <class R>
  decltype(auto) hash_iter(R &&input) const {
    return fallback_.hash_iter(std::forward<R>(input));
  }

  template <class Compressor>
  static constexpr bool
  supports_precomputed_compressor() {
    using Expected =
        p3_symmetric::CompressionFunctionFromHasher<
            p3_sha256::Sha256, 2, 32>;
    return std::same_as<std::remove_cvref_t<Compressor>,
                        Expected>;
  }

  template <class M>
  std::optional<std::vector<std::vector<GpuSha256Digest>>>
  take_precomputed_digest_layers(const std::vector<M> &leaves) const {
    if (leaves.size() != 1 || !std::has_single_bit(leaves[0].height())) {
      if constexpr (requires(const M &leaf) {
                      leaf.ensure_host_materialized();
                    })
        for (const auto &leaf : leaves)
          leaf.ensure_host_materialized();
      if constexpr (requires(const M &leaf) { leaf.values().data(); })
        for (const auto &leaf : leaves)
          discard_gpu_sha256_tree(leaf.values().data());
      return std::nullopt;
    }

    if constexpr (requires(const M &leaf) {
                    leaf.take_precomputed_digest_layers();
                  }) {
      return leaves[0].take_precomputed_digest_layers();
    }

    if constexpr (!requires(const M &leaf) { leaf.values().data(); }) {
      return std::nullopt;
    } else {
    const void *key = leaves[0].values().data();
    detail::CachedGpuSha256Tree cached;
    {
      std::lock_guard lock(detail::gpu_sha256_cache_mutex);
      const auto found = detail::gpu_sha256_cache.find(key);
      if (found == detail::gpu_sha256_cache.end())
        return std::nullopt;
      cached = std::move(found->second);
      detail::gpu_sha256_cache.erase(found);
    }

    if (cached.height != leaves[0].height() ||
        cached.digests.size() != (2 * cached.height - 1) * 32)
      return std::nullopt;

    std::vector<std::vector<GpuSha256Digest>> layers;
    std::size_t count = cached.height;
    std::size_t digest_offset = 0;
    while (count != 0) {
      std::vector<GpuSha256Digest> layer(count);
      for (std::size_t i = 0; i < count; ++i)
        for (std::size_t byte = 0; byte < 32; ++byte)
          layer[i][byte] =
              cached.digests[(digest_offset + i) * 32 + byte];
      layers.push_back(std::move(layer));
      digest_offset += count;
      if (count == 1)
        break;
      count /= 2;
    }
    return layers;
    }
  }

private:
  p3_symmetric::SerializingHasher<p3_sha256::Sha256> fallback_;
};

} // namespace p3_dft
