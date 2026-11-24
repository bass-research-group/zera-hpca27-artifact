#pragma once

#include "p3_symmetric/compression.hpp"
#include "p3_symmetric/hasher.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>

#if defined(__SHA__) && defined(__SSSE3__) && defined(__SSE4_1__)
#include <immintrin.h>
#endif

namespace p3_sha256 {

using Digest = std::array<std::uint8_t, 32>;

inline constexpr std::array<std::uint32_t, 8> H256_256{
    0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
    0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
};

namespace detail {

inline constexpr std::array<std::uint32_t, 64> ROUND_CONSTANTS{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

constexpr std::uint32_t load_be_u32(const std::uint8_t *bytes) noexcept {
  return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
         (static_cast<std::uint32_t>(bytes[1]) << 16U) |
         (static_cast<std::uint32_t>(bytes[2]) << 8U) |
         static_cast<std::uint32_t>(bytes[3]);
}

constexpr void store_be_u32(std::uint8_t *bytes,
                            std::uint32_t word) noexcept {
  bytes[0] = static_cast<std::uint8_t>(word >> 24U);
  bytes[1] = static_cast<std::uint8_t>(word >> 16U);
  bytes[2] = static_cast<std::uint8_t>(word >> 8U);
  bytes[3] = static_cast<std::uint8_t>(word);
}

constexpr void compress_block_portable(std::array<std::uint32_t, 8> &state,
                                       const std::uint8_t *block) noexcept {
  std::array<std::uint32_t, 64> schedule{};
  for (std::size_t i = 0; i < 16; ++i)
    schedule[i] = load_be_u32(block + 4 * i);

  for (std::size_t i = 16; i < schedule.size(); ++i) {
    const std::uint32_t x = schedule[i - 15];
    const std::uint32_t y = schedule[i - 2];
    const std::uint32_t sigma0 =
        std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3U);
    const std::uint32_t sigma1 =
        std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10U);
    schedule[i] =
        schedule[i - 16] + sigma0 + schedule[i - 7] + sigma1;
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];
  std::uint32_t e = state[4];
  std::uint32_t f = state[5];
  std::uint32_t g = state[6];
  std::uint32_t h = state[7];

  for (std::size_t i = 0; i < schedule.size(); ++i) {
    const std::uint32_t sum1 =
        std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
    const std::uint32_t choice = (e & f) ^ (~e & g);
    const std::uint32_t temp1 =
        h + sum1 + choice + ROUND_CONSTANTS[i] + schedule[i];
    const std::uint32_t sum0 =
        std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
    const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temp2 = sum0 + majority;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

#if defined(__SHA__) && defined(__SSSE3__) && defined(__SSE4_1__)

inline void sha256_rounds4(__m128i &state0, __m128i &state1,
                           __m128i message) noexcept {
  state1 = _mm_sha256rnds2_epu32(state1, state0, message);
  message = _mm_shuffle_epi32(message, 0x0e);
  state0 = _mm_sha256rnds2_epu32(state0, state1, message);
}

inline void compress_blocks_sha_ni(std::array<std::uint32_t, 8> &state,
                                   const std::uint8_t *blocks,
                                   std::size_t block_count) noexcept {
  const __m128i byte_swap = _mm_set_epi64x(
      static_cast<long long>(0x0c0d0e0f08090a0bULL),
      static_cast<long long>(0x0405060700010203ULL));
  __m128i tmp = _mm_loadu_si128(
      reinterpret_cast<const __m128i *>(state.data()));
  __m128i state1 = _mm_loadu_si128(
      reinterpret_cast<const __m128i *>(state.data() + 4));
  tmp = _mm_shuffle_epi32(tmp, 0xb1);
  state1 = _mm_shuffle_epi32(state1, 0x1b);
  __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
  state1 = _mm_blend_epi16(state1, tmp, 0xf0);

  for (std::size_t block_index = 0; block_index < block_count;
       ++block_index) {
    const std::uint8_t *block = blocks + block_index * 64;
    const __m128i saved0 = state0;
    const __m128i saved1 = state1;
    std::array<__m128i, 4> messages;
    for (std::size_t i = 0; i < messages.size(); ++i) {
      messages[i] = _mm_shuffle_epi8(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(block + 16 * i)),
          byte_swap);
    }

    for (std::size_t group = 0; group < 16; ++group) {
      const std::size_t slot = group & 3U;
      if (group >= 4) {
        messages[slot] =
            _mm_sha256msg1_epu32(messages[slot], messages[(slot + 1) & 3U]);
        const __m128i aligned = _mm_alignr_epi8(
            messages[(slot + 3) & 3U], messages[(slot + 2) & 3U], 4);
        messages[slot] = _mm_add_epi32(messages[slot], aligned);
        messages[slot] =
            _mm_sha256msg2_epu32(messages[slot], messages[(slot + 3) & 3U]);
      }
      const __m128i constants = _mm_loadu_si128(
          reinterpret_cast<const __m128i *>(ROUND_CONSTANTS.data() +
                                             group * 4));
      sha256_rounds4(state0, state1,
                     _mm_add_epi32(messages[slot], constants));
    }
    state0 = _mm_add_epi32(state0, saved0);
    state1 = _mm_add_epi32(state1, saved1);
  }

  tmp = _mm_shuffle_epi32(state0, 0x1b);
  state1 = _mm_shuffle_epi32(state1, 0xb1);
  state0 = _mm_blend_epi16(tmp, state1, 0xf0);
  state1 = _mm_alignr_epi8(state1, tmp, 8);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(state.data()), state0);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(state.data() + 4), state1);
}

#endif

inline void compress_blocks(std::array<std::uint32_t, 8> &state,
                            const std::uint8_t *blocks,
                            std::size_t block_count) noexcept {
#if defined(__SHA__) && defined(__SSSE3__) && defined(__SSE4_1__)
  compress_blocks_sha_ni(state, blocks, block_count);
#else
  for (std::size_t i = 0; i < block_count; ++i)
    compress_block_portable(state, blocks + i * 64);
#endif
}

inline void compress_block(std::array<std::uint32_t, 8> &state,
                           const std::uint8_t *block) noexcept {
  compress_blocks(state, block, 1);
}

class Sha256State {
 public:
  void update(std::span<const std::uint8_t> input) {
    constexpr std::uint64_t max_bytes =
        std::numeric_limits<std::uint64_t>::max() / 8U;
    if (input.size() > max_bytes - total_bytes_)
      throw std::length_error("SHA-256 input bit length exceeds uint64_t");
    total_bytes_ += static_cast<std::uint64_t>(input.size());

    std::size_t offset = 0;
    if (buffer_size_ != 0) {
      const std::size_t take =
          std::min(input.size(), block_.size() - buffer_size_);
      for (std::size_t i = 0; i < take; ++i)
        block_[buffer_size_ + i] = input[i];
      buffer_size_ += take;
      offset += take;
      if (buffer_size_ == block_.size()) {
        compress_block(state_, block_.data());
        buffer_size_ = 0;
      }
    }

    const std::size_t full_blocks =
        (input.size() - offset) / block_.size();
    if (full_blocks != 0) {
      compress_blocks(state_, input.data() + offset, full_blocks);
      offset += full_blocks * block_.size();
    }

    while (offset < input.size())
      block_[buffer_size_++] = input[offset++];
  }

  void update_byte(std::uint8_t byte) {
    constexpr std::uint64_t max_bytes =
        std::numeric_limits<std::uint64_t>::max() / 8U;
    if (total_bytes_ == max_bytes)
      throw std::length_error("SHA-256 input bit length exceeds uint64_t");
    ++total_bytes_;
    block_[buffer_size_++] = byte;
    if (buffer_size_ == block_.size()) {
      compress_block(state_, block_.data());
      buffer_size_ = 0;
    }
  }

  [[nodiscard]] Digest finalize() {
    const std::uint64_t bit_length = total_bytes_ * 8U;
    block_[buffer_size_++] = 0x80U;

    if (buffer_size_ > 56) {
      while (buffer_size_ < block_.size())
        block_[buffer_size_++] = 0;
      compress_block(state_, block_.data());
      buffer_size_ = 0;
    }

    while (buffer_size_ < 56)
      block_[buffer_size_++] = 0;
    for (std::size_t i = 0; i < 8; ++i) {
      const auto shift = static_cast<unsigned>((7 - i) * 8);
      block_[56 + i] = static_cast<std::uint8_t>(bit_length >> shift);
    }
    compress_block(state_, block_.data());

    Digest output{};
    for (std::size_t i = 0; i < state_.size(); ++i)
      store_be_u32(output.data() + 4 * i, state_[i]);
    return output;
  }

 private:
  std::array<std::uint32_t, 8> state_ = H256_256;
  std::array<std::uint8_t, 64> block_{};
  std::uint64_t total_bytes_ = 0;
  std::size_t buffer_size_ = 0;
};

template <class T>
concept ByteLike =
    std::same_as<std::remove_cv_t<T>, std::uint8_t> ||
    std::same_as<std::remove_cv_t<T>, char>;

} // namespace detail

class Sha256 {
 public:
  [[nodiscard]] Digest
  hash_iter(std::span<const std::uint8_t> input) const {
    // Merkle inner nodes are exactly two 32-byte digests. Compress their data
    // and padding blocks together so SHA-NI keeps the working state in
    // registers across both blocks.
    if (input.size() == 64) {
      std::array<std::uint8_t, 128> blocks{};
      std::copy(input.begin(), input.end(), blocks.begin());
      blocks[64] = 0x80U;
      blocks[126] = 0x02U; // 64 bytes = 512 bits.
      std::array<std::uint32_t, 8> state = H256_256;
      detail::compress_blocks(state, blocks.data(), 2);

      Digest output{};
      for (std::size_t i = 0; i < state.size(); ++i)
        detail::store_be_u32(output.data() + 4 * i, state[i]);
      return output;
    }
    detail::Sha256State state;
    state.update(input);
    return state.finalize();
  }

  template <std::ranges::input_range R>
    requires detail::ByteLike<std::ranges::range_value_t<R>>
  [[nodiscard]] Digest hash_iter(R &&input) const {
    if constexpr (std::ranges::contiguous_range<R> &&
                  std::ranges::sized_range<R> &&
                  std::same_as<std::remove_cv_t<
                                   std::ranges::range_value_t<R>>,
                               std::uint8_t>) {
      return hash_iter(std::span<const std::uint8_t>(
          std::ranges::data(input), std::ranges::size(input)));
    } else {
      detail::Sha256State state;
      for (const auto byte : input)
        state.update_byte(static_cast<std::uint8_t>(byte));
      return state.finalize();
    }
  }
};

class Sha256Compress {
 public:
  [[nodiscard]] constexpr Digest
  compress(std::array<Digest, 2> input) const noexcept {
    std::array<std::uint32_t, 8> state = H256_256;
    std::array<std::uint8_t, 64> block{};
    for (std::size_t half = 0; half < input.size(); ++half)
      for (std::size_t i = 0; i < input[half].size(); ++i)
        block[half * input[half].size() + i] = input[half][i];
    detail::compress_block(state, block.data());

    Digest output{};
    for (std::size_t i = 0; i < state.size(); ++i)
      detail::store_be_u32(output.data() + 4 * i, state[i]);
    return output;
  }
};

static_assert(
    p3_symmetric::CryptographicHasher<Sha256, std::uint8_t, Digest>);
static_assert(
    p3_symmetric::CompressionFunction<Sha256Compress, Digest, 2>);

} // namespace p3_sha256
