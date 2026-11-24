// Reasonably efficient implementation of BN254 field arithmetic

#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>

#include <fmt/format.h>

#include "utils.hpp"

// NOLINTBEGIN(*-constant-array-index, *-array-to-pointer-decay)

#define BN254_USE_UINT128

#define BUILTIN(x) __builtin_##x##l
using Word = uint64_t;
using DoubleWord = __uint128_t;

constexpr size_t N_WORDS = 4;
// Little endian representation of BN254 prime
// This is a macro so it can be defined locally
// Otherwise CUDA complains constexpr global array can't be used in device code
#define DEFINE_Q                                                               \
    constexpr Word Q[N_WORDS] = {                                              \
        4891460686036598785ULL, 2896914383306846353ULL,                        \
        13281191951274694749ULL, 3486998266802970665ULL}
// Q * Q_PRIME === -1 mod 2^64
constexpr Word Q_PRIME = 14042775128853446655ULL;
// Largest power of 10 that fits into a Word
constexpr Word LIMB_DECIMAL = 10'000'000'000'000'000'000ull;
constexpr size_t LIMB_DECIMAL_DIGITS = 19;

constexpr size_t N_BITS = CHAR_BIT * sizeof(Word);

#define ALWAYS_INLINE __attribute__((always_inline))
namespace {

#define unroll _Pragma("unroll")

constexpr ALWAYS_INLINE DEVICE_HOST auto adc(Word a, Word b, Word &carry)
    -> Word {
    const auto sum = static_cast<DoubleWord>(a) + b + carry;
    carry = sum >> N_BITS;
    return static_cast<Word>(sum);
    // return BUILTIN(addc)(a, b, carry, &carry);
}

constexpr ALWAYS_INLINE DEVICE_HOST auto sbb(Word a, Word b, Word &borrow)
    -> Word {
    const auto diff = static_cast<DoubleWord>(a) -
                      (static_cast<DoubleWord>(b) + (borrow >> (N_BITS - 1)));
    borrow = diff >> N_BITS;
    return static_cast<Word>(diff);
    // return BUILTIN(subc)(a, b, borrow, &borrow);
}

constexpr ALWAYS_INLINE DEVICE_HOST auto mac(Word a, Word b, Word c,
                                             Word &carry) -> Word {
    const auto prod =
        static_cast<DoubleWord>(a) + static_cast<DoubleWord>(b) * c + carry;
    // hi = static_cast<Word>(prod >> (CHAR_BIT * sizeof(Word)));
    carry = prod >> N_BITS;
    return static_cast<Word>(prod);
}

constexpr ALWAYS_INLINE DEVICE_HOST void bigint_add(Word *r, const Word *a,
                                                    const Word *b) {
    Word carry = 0;
    unroll for (size_t i = 0; i < N_WORDS; i++) {
        r[i] = adc(a[i], b[i], carry);
    }
}

constexpr ALWAYS_INLINE DEVICE_HOST void bigint_sub(Word *r, const Word *a,
                                                    const Word *b) {
    Word borrow = 0;
    unroll for (size_t i = 0; i < N_WORDS; i++) {
        r[i] = sbb(a[i], b[i], borrow);
    }
}

constexpr ALWAYS_INLINE DEVICE_HOST auto bigint_geq(const Word *a,
                                                    const Word *b) -> bool {
    unroll for (size_t i = N_WORDS; i--;) {
        if (a[i] != b[i]) {
            return a[i] > b[i];
        }
    }
    return true;
}

auto bigint_to_string(const Word *a) -> std::string {
    std::string result;
    Word t[N_WORDS];
    unroll for (size_t i = 0; i < N_WORDS; i++) { t[i] = a[i]; }
    while (true) {
        // Divide by LIMB_DECIMAL
        Word rem = 0;
        for (size_t i = N_WORDS; i--;) {
            const auto div = (static_cast<DoubleWord>(rem) << N_BITS) | t[i];
            t[i] = div / LIMB_DECIMAL;
            rem = div % LIMB_DECIMAL;
        }
        const auto last =
            std::all_of(t, t + N_WORDS, [](Word x) { return x == 0; });
        auto segment = std::to_string(rem);
        if (!last) {
            // Prepend leading zeros
            result.insert(0, LIMB_DECIMAL_DIGITS - segment.size(), '0');
        }
        result.insert(0, segment);
        if (last)
            break;
    }
    return result;
}

#undef unroll

}; // namespace

struct BN254 {
    // Stores the montgomery representation of the number
    Word limbs[N_WORDS];

    constexpr static size_t LOG_F = 253;

    constexpr static uint64_t GENERATOR = 5;

    // PRIME - 1 has MULTIPLICITY_2 powers of 2
    constexpr static uint64_t MULTIPLICITY_2 = 28;

    struct Consts;

    // NOLINTNEXTLINE(*-type-member-init, *-use-equals-default)
    constexpr DEVICE_HOST BN254() noexcept {}

    explicit constexpr DEVICE_HOST BN254(uint64_t x) noexcept {
        constexpr Word R_SQUARED[N_WORDS] = {
            1997599621687373223ULL, 6052339484930628067ULL,
            10108755138030829701ULL, 150537098327114917ULL};
        Word carry = 0;
        const Word r0 = mac(0, x, R_SQUARED[0], carry);
        const Word r1 = mac(0, x, R_SQUARED[1], carry);
        const Word r2 = mac(0, x, R_SQUARED[2], carry);
        const Word r3 = mac(0, x, R_SQUARED[3], carry);
        mont_reduce(r0, r1, r2, r3, carry, 0, 0, 0);
    }

    constexpr ALWAYS_INLINE DEVICE_HOST void mont_reduce(Word r0, Word r1,
                                                         Word r2, Word r3,
                                                         Word r4, Word r5,
                                                         Word r6, Word r7) {
        DEFINE_Q;
        Word carry2 = 0;
        {
            Word carry = 0;
            const Word m = r0 * Q_PRIME;
            mac(r0, m, Q[0], carry);
            r1 = mac(r1, m, Q[1], carry);
            r2 = mac(r2, m, Q[2], carry);
            r3 = mac(r3, m, Q[3], carry);
            r4 = adc(r4, carry, carry2);
        }
        {
            Word carry = 0;
            const Word m = r1 * Q_PRIME;
            mac(r1, m, Q[0], carry);
            r2 = mac(r2, m, Q[1], carry);
            r3 = mac(r3, m, Q[2], carry);
            r4 = mac(r4, m, Q[3], carry);
            r5 = adc(r5, carry, carry2);
        }
        {
            Word carry = 0;
            const Word m = r2 * Q_PRIME;
            mac(r2, m, Q[0], carry);
            r3 = mac(r3, m, Q[1], carry);
            r4 = mac(r4, m, Q[2], carry);
            r5 = mac(r5, m, Q[3], carry);
            r6 = adc(r6, carry, carry2);
        }
        {
            Word carry = 0;
            const Word m = r3 * Q_PRIME;
            mac(r3, m, Q[0], carry);
            r4 = mac(r4, m, Q[1], carry);
            r5 = mac(r5, m, Q[2], carry);
            r6 = mac(r6, m, Q[3], carry);
            r7 = adc(r7, carry, carry2);
        }
        limbs[0] = r4;
        limbs[1] = r5;
        limbs[2] = r6;
        limbs[3] = r7;
        reduce();
    }

    constexpr DEVICE_HOST auto operator*=(const BN254 &other) noexcept
        -> BN254 & {
        Word carry, r0, r1, r2, r3, r4, r5, r6, r7;
        carry = 0;
        r0 = mac(0, limbs[0], other.limbs[0], carry);
        r1 = mac(0, limbs[0], other.limbs[1], carry);
        r2 = mac(0, limbs[0], other.limbs[2], carry);
        r3 = mac(0, limbs[0], other.limbs[3], carry);
        r4 = carry;
        carry = 0;
        r1 = mac(r1, limbs[1], other.limbs[0], carry);
        r2 = mac(r2, limbs[1], other.limbs[1], carry);
        r3 = mac(r3, limbs[1], other.limbs[2], carry);
        r4 = mac(r4, limbs[1], other.limbs[3], carry);
        r5 = carry;
        carry = 0;
        r2 = mac(r2, limbs[2], other.limbs[0], carry);
        r3 = mac(r3, limbs[2], other.limbs[1], carry);
        r4 = mac(r4, limbs[2], other.limbs[2], carry);
        r5 = mac(r5, limbs[2], other.limbs[3], carry);
        r6 = carry;
        carry = 0;
        r3 = mac(r3, limbs[3], other.limbs[0], carry);
        r4 = mac(r4, limbs[3], other.limbs[1], carry);
        r5 = mac(r5, limbs[3], other.limbs[2], carry);
        r6 = mac(r6, limbs[3], other.limbs[3], carry);
        r7 = carry;
        mont_reduce(r0, r1, r2, r3, r4, r5, r6, r7);
        return *this;
    }

    constexpr DEVICE_HOST auto operator+(const BN254 &other) const noexcept
        -> BN254 {
        BN254 result = *this;
        return result += other;
    }

    constexpr DEVICE_HOST auto operator-(const BN254 &other) const noexcept
        -> BN254 {
        BN254 result = *this;
        return result -= other;
    }

    constexpr DEVICE_HOST auto operator*(const BN254 &other) const noexcept
        -> BN254 {
        BN254 result = *this;
        return result *= other;
    }

    constexpr ALWAYS_INLINE DEVICE_HOST auto reduce() -> void {
        DEFINE_Q;
        if (bigint_geq(limbs, Q)) {
            bigint_sub(limbs, limbs, Q);
        }
    }

    constexpr DEVICE_HOST auto operator==(const BN254 &other) const noexcept
        -> bool {
        return std::equal(limbs, limbs + N_WORDS, other.limbs);
    }

    constexpr DEVICE_HOST auto operator!=(const BN254 &other) const noexcept
        -> bool {
        return !(*this == other);
    }

    constexpr DEVICE_HOST auto operator+=(const BN254 &other) noexcept
        -> BN254 & {
        bigint_add(limbs, limbs, other.limbs);
        reduce();
        return *this;
    }

    constexpr DEVICE_HOST auto operator-=(const BN254 &other) noexcept
        -> BN254 & {
        if (!bigint_geq(limbs, other.limbs)) {
            DEFINE_Q;
            bigint_add(limbs, limbs, Q);
        }
        bigint_sub(limbs, limbs, other.limbs);
        return *this;
    }

    template <typename RNG> inline static auto random(RNG &rng) -> BN254 {
        DEFINE_Q;
        static std::uniform_int_distribution<uint64_t> dist_msd(0,
                                                                Q[N_WORDS - 1]);
        static std::uniform_int_distribution<uint64_t> dist_rest(
            0, std::numeric_limits<Word>::max());
        BN254 result;
        do {
            for (size_t i = 0; i < N_WORDS - 1; i++)
                result.limbs[i] = dist_rest(rng);
            result.limbs[N_WORDS - 1] = dist_msd(rng);
        } while (bigint_geq(result.limbs, Q));
        return result;
    }

    void serialize(std::span<uint8_t> buffer) const;

    auto serialize() const -> std::vector<uint8_t> {
        std::vector<uint8_t> buffer(sizeof(Word) * N_WORDS);
        serialize(buffer);
        return buffer;
    }

    static auto deserialize(std::span<const uint8_t> buffer) -> BN254;

    static auto serialize_span(std::span<const BN254> span)
        -> std::vector<uint8_t>;

    static auto deserialize_span(std::span<const uint8_t> buffer)
        -> std::vector<BN254>;

    constexpr DEVICE_HOST auto inverse() const -> BN254 {
        DEFINE_Q;
        // Use fermat's little theorem;
        BN254 x = *this, y{1};
        for (size_t i = 0; i < N_WORDS; i++) {
            Word b = i == 0 ? Q[i] - 2 : Q[i];
            for (size_t j = 0; j < N_BITS; j++) {
                if (b & 1)
                    y *= x;
                x *= x;
                b >>= 1;
            }
        }
        return y;
    }

    constexpr DEVICE_HOST auto pow(uint64_t exp) const -> BN254 {
        // Exponentiation by squaring
        BN254 res{1}, base{*this};
        while (exp > 0) {
            if (exp & 1) {
                res *= base;
            }
            base *= base;
            exp >>= 1;
        }
        return res;
    }

    constexpr DEVICE_HOST static auto twiddle(size_t n) -> BN254 {
        DEFINE_Q;
        BN254 x{GENERATOR}, y{1};
        const size_t log_n = clog2(n);
        for (size_t i = 0; i < N_WORDS; i++) {
            Word b = Q[i];
            size_t iters = N_BITS;
            if (i == 0) {
                b = (b - 1) >> log_n;
                iters -= log_n;
            }
            for (size_t j = 0; j < iters; j++) {
                if (b & 1) {
                    y *= x;
                }
                x *= x;
                b >>= 1;
            }
        }
        return y;
    }

    auto to_string() const -> std::string {
        BN254 t;
        t.mont_reduce(limbs[0], limbs[1], limbs[2], limbs[3], 0, 0, 0, 0);
        return bigint_to_string(t.limbs);
    }
};

#undef ALWAYS_INLINE
struct BN254::Consts {
    static constexpr BN254 ONE{1};
    static constexpr BN254 ZERO{0};
};

static inline auto operator<<(std::ostream &os, const BN254 &s)
    -> std::ostream & {
    return os << s.to_string();
}

template <> struct fmt::formatter<BN254> : fmt::formatter<uint64_t> {
    template <typename FormatContext>
    auto format(BN254 t, FormatContext &ctx) const {
        return fmt::format_to(ctx.out(), "{}", t.to_string());
    }
};

// NOLINTEND(*-constant-array-index, *-array-to-pointer-decay)