#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace p3_keccak {

inline constexpr std::size_t NUM_ROUNDS = 24;
inline constexpr std::size_t VECTOR_LEN = 1;
using KeccakState = std::array<std::uint64_t, 25>;

inline constexpr std::array<std::array<std::uint8_t, 5>, 5>
    ROTATION_OFFSETS{{
        {{0, 36, 3, 41, 18}},
        {{1, 44, 10, 45, 2}},
        {{62, 6, 43, 15, 61}},
        {{28, 55, 25, 21, 56}},
        {{27, 20, 39, 8, 14}},
    }};

inline constexpr std::array<std::uint64_t, NUM_ROUNDS>
    ROUND_CONSTANTS{
        0x0000000000000001ULL, 0x0000000000008082ULL,
        0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL,
        0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL,
        0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL,
        0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL,
        0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL,
        0x0000000080000001ULL, 0x8000000080008008ULL,
    };

inline void keccak_f_round(KeccakState &state, std::size_t round) {
  if (round >= NUM_ROUNDS)
    throw std::out_of_range("Keccak round index out of range");
  std::array<std::uint64_t, 5> parity{};
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      parity[x] ^= state[x + 5 * y];

  std::array<std::uint64_t, 5> d{};
  for (std::size_t x = 0; x < 5; ++x)
    d[x] = parity[(x + 4) % 5] ^
           std::rotl(parity[(x + 1) % 5], 1);
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      state[x + 5 * y] ^= d[x];

  KeccakState rotated{};
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      rotated[y + 5 * ((2 * x + 3 * y) % 5)] =
          std::rotl(state[x + 5 * y],
                    static_cast<int>(ROTATION_OFFSETS[x][y]));

  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      state[x + 5 * y] =
          rotated[x + 5 * y] ^
          ((~rotated[(x + 1) % 5 + 5 * y]) &
           rotated[(x + 2) % 5 + 5 * y]);
  state[0] ^= ROUND_CONSTANTS[round];
}

inline void keccak_f(KeccakState &state) {
  for (std::size_t round = 0; round < NUM_ROUNDS; ++round)
    keccak_f_round(state, round);
}

template <std::size_t Lanes>
using PackedKeccakState =
    std::array<std::array<std::uint64_t, Lanes>, 25>;

template <std::size_t Lanes>
inline void keccak_f_round(PackedKeccakState<Lanes> &state,
                           std::size_t round) {
  if (round >= NUM_ROUNDS)
    throw std::out_of_range("Keccak round index out of range");
  std::array<std::array<std::uint64_t, Lanes>, 5> parity{};
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t lane = 0; lane < Lanes; ++lane)
        parity[x][lane] ^= state[x + 5 * y][lane];

  std::array<std::array<std::uint64_t, Lanes>, 5> d{};
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t lane = 0; lane < Lanes; ++lane)
      d[x][lane] = parity[(x + 4) % 5][lane] ^
          std::rotl(parity[(x + 1) % 5][lane], 1);
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t lane = 0; lane < Lanes; ++lane)
        state[x + 5 * y][lane] ^= d[x][lane];

  PackedKeccakState<Lanes> rotated{};
  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t lane = 0; lane < Lanes; ++lane)
        rotated[y + 5 * ((2 * x + 3 * y) % 5)][lane] =
            std::rotl(state[x + 5 * y][lane],
                      static_cast<int>(ROTATION_OFFSETS[x][y]));

  for (std::size_t x = 0; x < 5; ++x)
    for (std::size_t y = 0; y < 5; ++y)
      for (std::size_t lane = 0; lane < Lanes; ++lane)
        state[x + 5 * y][lane] =
            rotated[x + 5 * y][lane] ^
            ((~rotated[(x + 1) % 5 + 5 * y][lane]) &
             rotated[(x + 2) % 5 + 5 * y][lane]);
  for (std::size_t lane = 0; lane < Lanes; ++lane)
    state[0][lane] ^= ROUND_CONSTANTS[round];
}

template <std::size_t Lanes>
inline void keccak_f(PackedKeccakState<Lanes> &state) {
  for (std::size_t round = 0; round < NUM_ROUNDS; ++round)
    keccak_f_round(state, round);
}

#if defined(__x86_64__) || defined(_M_X64)
inline __m128i rotate_left_64(__m128i value, int shift) {
  if (shift == 0)
    return value;
  const __m128i left_count = _mm_cvtsi32_si128(shift);
  const __m128i right_count = _mm_cvtsi32_si128(64 - shift);
  return _mm_or_si128(_mm_sll_epi64(value, left_count),
                      _mm_srl_epi64(value, right_count));
}

inline void keccak_f(PackedKeccakState<2> &state) {
  std::array<__m128i, 25> packed;
  for (std::size_t i = 0; i < packed.size(); ++i)
    packed[i] = reinterpret_cast<const __m128i_u *>(
                    state[i].data())[0];

  for (std::size_t round = 0; round < NUM_ROUNDS; ++round) {
    std::array<__m128i, 5> parity{};
    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t y = 0; y < 5; ++y)
        parity[x] = _mm_xor_si128(parity[x], packed[x + 5 * y]);

    std::array<__m128i, 5> d{};
    for (std::size_t x = 0; x < 5; ++x)
      d[x] = _mm_xor_si128(
          parity[(x + 4) % 5],
          rotate_left_64(parity[(x + 1) % 5], 1));
    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t y = 0; y < 5; ++y)
        packed[x + 5 * y] =
            _mm_xor_si128(packed[x + 5 * y], d[x]);

    std::array<__m128i, 25> rotated{};
    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t y = 0; y < 5; ++y)
        rotated[y + 5 * ((2 * x + 3 * y) % 5)] =
            rotate_left_64(
                packed[x + 5 * y],
                static_cast<int>(ROTATION_OFFSETS[x][y]));

    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t y = 0; y < 5; ++y)
        packed[x + 5 * y] = _mm_xor_si128(
            rotated[x + 5 * y],
            _mm_andnot_si128(
                rotated[(x + 1) % 5 + 5 * y],
                rotated[(x + 2) % 5 + 5 * y]));
    packed[0] = _mm_xor_si128(
        packed[0],
        _mm_set1_epi64x(
            static_cast<std::int64_t>(ROUND_CONSTANTS[round])));
  }

  for (std::size_t i = 0; i < packed.size(); ++i)
    reinterpret_cast<__m128i_u *>(state[i].data())[0] = packed[i];
}

#if defined(__GNUC__) || defined(__clang__)
#define P3_AVX2_TARGET __attribute__((target("avx2")))
#else
#define P3_AVX2_TARGET
#endif

template <int Shift>
P3_AVX2_TARGET inline __m256i rotate_left_64_const(__m256i value) {
  if constexpr (Shift == 0)
    return value;
  else if constexpr (Shift == 1)
    return _mm256_or_si256(_mm256_add_epi64(value, value),
                           _mm256_srli_epi64(value, 63));
  else
    return _mm256_or_si256(_mm256_slli_epi64(value, Shift),
                           _mm256_srli_epi64(value, 64 - Shift));
}

template <std::size_t I>
P3_AVX2_TARGET inline void rho_pi_one(
    const std::array<__m256i, 25> &state,
    std::array<__m256i, 25> &rotated) {
  constexpr std::size_t x = I % 5;
  constexpr std::size_t y = I / 5;
  constexpr std::size_t destination =
      y + 5 * ((2 * x + 3 * y) % 5);
  rotated[destination] =
      rotate_left_64_const<ROTATION_OFFSETS[x][y]>(state[I]);
}

template <std::size_t... I>
P3_AVX2_TARGET inline void rho_pi(
    const std::array<__m256i, 25> &state,
    std::array<__m256i, 25> &rotated,
    std::index_sequence<I...>) {
  (rho_pi_one<I>(state, rotated), ...);
}

P3_AVX2_TARGET inline void keccak_f_avx2(
    PackedKeccakState<4> &state) {
  std::array<__m256i, 25> packed;
  for (std::size_t i = 0; i < packed.size(); ++i)
    packed[i] = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(state[i].data()));

  for (std::size_t round = 0; round < NUM_ROUNDS; ++round) {
    std::array<__m256i, 5> parity{};
    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t y = 0; y < 5; ++y)
        parity[x] = _mm256_xor_si256(
            parity[x], packed[x + 5 * y]);

    std::array<__m256i, 5> d{};
    for (std::size_t x = 0; x < 5; ++x)
      d[x] = _mm256_xor_si256(
          parity[(x + 4) % 5],
          rotate_left_64_const<1>(parity[(x + 1) % 5]));
    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t y = 0; y < 5; ++y)
        packed[x + 5 * y] =
            _mm256_xor_si256(packed[x + 5 * y], d[x]);

    std::array<__m256i, 25> rotated{};
    rho_pi(packed, rotated, std::make_index_sequence<25>{});

    for (std::size_t x = 0; x < 5; ++x)
      for (std::size_t y = 0; y < 5; ++y)
        packed[x + 5 * y] = _mm256_xor_si256(
            rotated[x + 5 * y],
            _mm256_andnot_si256(
                rotated[(x + 1) % 5 + 5 * y],
                rotated[(x + 2) % 5 + 5 * y]));
    packed[0] = _mm256_xor_si256(
        packed[0],
        _mm256_set1_epi64x(
            static_cast<std::int64_t>(ROUND_CONSTANTS[round])));
  }

  for (std::size_t i = 0; i < packed.size(); ++i)
    _mm256_storeu_si256(
        reinterpret_cast<__m256i *>(state[i].data()), packed[i]);
}

inline void keccak_f(PackedKeccakState<4> &state) {
#if defined(__GNUC__) || defined(__clang__)
  if (__builtin_cpu_supports("avx2")) {
    keccak_f_avx2(state);
    return;
  }
#endif
  for (std::size_t round = 0; round < NUM_ROUNDS; ++round)
    keccak_f_round<4>(state, round);
}

#undef P3_AVX2_TARGET
#endif

struct KeccakF {
  constexpr KeccakF() = default;
  void permute_mut(KeccakState &state) const { keccak_f(state); }
  template <std::size_t Lanes>
  void permute_mut(PackedKeccakState<Lanes> &state) const {
    keccak_f(state);
  }
};

} // namespace p3_keccak
