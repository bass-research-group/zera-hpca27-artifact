#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#include <fmt/format.h>

// NOLINTBEGIN(*-constant-array-index, *-array-to-pointer-decay)

#define BUILTIN(x) __builtin_##x##l
using Word = uint64_t;
using DoubleWord = __uint128_t;
constexpr Word LIMB_DECIMAL = 10000000000000000000ULL;
constexpr size_t LIMB_DECIMAL_DIGITS = 19;
constexpr size_t N_BITS = CHAR_BIT * sizeof(Word);

#define DEFINE_Q                                                                                   \
    constexpr Word Q[N_WORDS] = {725501752471715841ULL, 6461107452199829505ULL,                    \
                                 6968279316240510977ULL, 1345280370688173398ULL}
constexpr Word Q_PRIME = 725501752471715839ULL;

#define DEFINE_R_SQUARED                                                                           \
    constexpr Word R_SQUARED[N_WORDS] = {2726216793283724667ULL, 14712177743343147295ULL,          \
                                         12091039717619697043ULL, 81024008013859129ULL}

#define ALWAYS_INLINE __attribute__((always_inline))
namespace {

#define unroll _Pragma("unroll")

constexpr ALWAYS_INLINE auto adc(Word a, Word b, Word &carry) -> Word {
    const auto sum = static_cast<DoubleWord>(a) + b + carry;
    carry = sum >> N_BITS;
    return static_cast<Word>(sum);
    // return BUILTIN(addc)(a, b, carry, &carry);
}

constexpr ALWAYS_INLINE auto sbb(Word a, Word b, Word &borrow) -> Word {
    const auto diff =
        static_cast<DoubleWord>(a) - (static_cast<DoubleWord>(b) + (borrow >> (N_BITS - 1)));
    borrow = diff >> N_BITS;
    return static_cast<Word>(diff);
    // return BUILTIN(subc)(a, b, borrow, &borrow);
}

constexpr ALWAYS_INLINE auto mac(Word a, Word b, Word c, Word &carry) -> Word {
    const auto prod = static_cast<DoubleWord>(a) + static_cast<DoubleWord>(b) * c + carry;
    // hi = static_cast<Word>(prod >> (CHAR_BIT * sizeof(Word)));
    carry = prod >> N_BITS;
    return static_cast<Word>(prod);
}

template <size_t N> constexpr ALWAYS_INLINE void bigint_add(Word *r, const Word *a, const Word *b) {
    Word carry = 0;
    unroll for (size_t i = 0; i < N; i++) { r[i] = adc(a[i], b[i], carry); }
}

template <size_t N> constexpr ALWAYS_INLINE void bigint_sub(Word *r, const Word *a, const Word *b) {
    Word borrow = 0;
    unroll for (size_t i = 0; i < N; i++) { r[i] = sbb(a[i], b[i], borrow); }
}

template <size_t N> constexpr ALWAYS_INLINE auto bigint_geq(const Word *a, const Word *b) -> bool {
    unroll for (size_t i = N; i--;) {
        if (a[i] != b[i]) {
            return a[i] > b[i];
        }
    }
    return true;
}

template <size_t N> auto bigint_to_string(const Word *a) -> std::string {
    std::string result;
    Word t[N];
    unroll for (size_t i = 0; i < N; i++) { t[i] = a[i]; }
    while (true) {
        // Divide by LIMB_DECIMAL
        Word rem = 0;
        for (size_t i = N; i--;) {
            const auto div = (static_cast<DoubleWord>(rem) << N_BITS) | t[i];
            t[i] = div / LIMB_DECIMAL;
            rem = div % LIMB_DECIMAL;
        }
        const auto last = std::all_of(t, t + N, [](Word x) { return x == 0; });
        auto segment = std::to_string(rem);
        result.insert(0, segment);
        if (!last) {
            // Prepend leading zeros
            result.insert(0, LIMB_DECIMAL_DIGITS - segment.size(), '0');
        }
        if (last)
            break;
    }
    return result;
}

template <size_t N> void bigint_from_string(Word *limbs, const char *s, size_t length) {
    for (size_t i = 0; i < N; i++)
        limbs[i] = 0;
    for (size_t start = 0, end = 0; start < length; start = end) {
        const auto increment = start == 0 && length % LIMB_DECIMAL_DIGITS != 0
                                   ? length % LIMB_DECIMAL_DIGITS
                                   : LIMB_DECIMAL_DIGITS;
        end = std::min(start + increment, length);
        // Not using std::stoull because that's not constexpr
        Word limb = 0;
        for (std::size_t i = start; i < end; i++) {
            assert(s[i] >= '0' && s[i] <= '9');
            limb = 10 * limb + (s[i] - '0');
        }
        Word carry = 0;
        for (size_t i = 0; i < N; i++)
            limbs[i] = mac(i == 0 ? limb : 0, limbs[i], LIMB_DECIMAL, carry);
    }
}

template <size_t N> void bigint_from_string(Word *limbs, const std::string &s) {
    bigint_from_string<N>(limbs, s.c_str(), s.size());
}

#undef unroll
}; // namespace

struct EdBLS12_377 {
    constexpr static size_t N_WORDS = 4;

    // Stores the montgomery representation of the number
    Word limbs[N_WORDS];

    constexpr static size_t LOG_F = 253;

    struct Consts;

    // NOLINTNEXTLINE(*-type-member-init, *-use-equals-default)
    constexpr EdBLS12_377() noexcept {}

    explicit constexpr EdBLS12_377(uint64_t x) noexcept {
        DEFINE_R_SQUARED;
        Word carry = 0;
        const Word r0 = mac(0, x, R_SQUARED[0], carry);
        const Word r1 = mac(0, x, R_SQUARED[1], carry);
        const Word r2 = mac(0, x, R_SQUARED[2], carry);
        const Word r3 = mac(0, x, R_SQUARED[3], carry);
        mont_reduce(r0, r1, r2, r3, carry, 0, 0, 0);
    }

    EdBLS12_377(const std::string &s) {
        DEFINE_R_SQUARED;
        EdBLS12_377 t;
        for (size_t i = 0; i < N_WORDS; i++)
            t.limbs[i] = R_SQUARED[i];
        bigint_from_string<N_WORDS>(limbs, s.c_str(), s.size());
        *this *= t;
    }

    constexpr ALWAYS_INLINE void mont_reduce(Word r0, Word r1, Word r2, Word r3, Word r4, Word r5,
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

    constexpr auto operator*=(const EdBLS12_377 &other) noexcept -> EdBLS12_377 & {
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

    constexpr auto operator+(const EdBLS12_377 &other) const noexcept -> EdBLS12_377 {
        EdBLS12_377 result = *this;
        return result += other;
    }

    constexpr auto operator-(const EdBLS12_377 &other) const noexcept -> EdBLS12_377 {
        EdBLS12_377 result = *this;
        return result -= other;
    }

    constexpr auto operator*(const EdBLS12_377 &other) const noexcept -> EdBLS12_377 {
        EdBLS12_377 result = *this;
        return result *= other;
    }

    constexpr auto operator-() const noexcept -> EdBLS12_377 {
        DEFINE_Q;
        EdBLS12_377 result = *this;
        bigint_sub<N_WORDS>(result.limbs, Q, result.limbs);
        return result;
    }

    constexpr ALWAYS_INLINE auto reduce() -> void {
        DEFINE_Q;
        if (bigint_geq<N_WORDS>(limbs, Q)) {
            bigint_sub<N_WORDS>(limbs, limbs, Q);
        }
    }

    constexpr auto operator==(const EdBLS12_377 &other) const noexcept -> bool {
        return std::equal(limbs, limbs + N_WORDS, other.limbs);
    }

    constexpr auto operator!=(const EdBLS12_377 &other) const noexcept -> bool {
        return !(*this == other);
    }

    constexpr auto operator+=(const EdBLS12_377 &other) noexcept -> EdBLS12_377 & {
        bigint_add<N_WORDS>(limbs, limbs, other.limbs);
        reduce();
        return *this;
    }

    constexpr auto operator-=(const EdBLS12_377 &other) noexcept -> EdBLS12_377 & {
        if (!bigint_geq<N_WORDS>(limbs, other.limbs)) {
            DEFINE_Q;
            bigint_add<N_WORDS>(limbs, limbs, Q);
        }
        bigint_sub<N_WORDS>(limbs, limbs, other.limbs);
        return *this;
    }

    template <typename RNG> inline static auto random(RNG &rng) -> EdBLS12_377 {
        DEFINE_Q;
        static std::uniform_int_distribution<uint64_t> dist_msd(0, Q[N_WORDS - 1]);
        static std::uniform_int_distribution<uint64_t> dist_rest(0,
                                                                 std::numeric_limits<Word>::max());
        EdBLS12_377 result;
        do {
            for (size_t i = 0; i < N_WORDS - 1; i++)
                result.limbs[i] = dist_rest(rng);
            result.limbs[N_WORDS - 1] = dist_msd(rng);
        } while (bigint_geq<N_WORDS>(result.limbs, Q));
        return result;
    }

    constexpr auto inverse() const -> EdBLS12_377 {
        DEFINE_Q;
        // Use fermat's little theorem;
        EdBLS12_377 x = *this, y{1};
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

    constexpr auto pow(uint64_t exp) const -> EdBLS12_377 {
        // Exponentiation by squaring
        EdBLS12_377 res{1}, base{*this};
        while (exp > 0) {
            if (exp & 1) {
                res *= base;
            }
            base *= base;
            exp >>= 1;
        }
        return res;
    }

    auto to_string() const -> std::string {
        EdBLS12_377 t;
        t.mont_reduce(limbs[0], limbs[1], limbs[2], limbs[3], 0, 0, 0, 0);
        return bigint_to_string<N_WORDS>(t.limbs);
    }
};

struct EdBLS12_377::Consts {
    static constexpr EdBLS12_377 ONE{1};
    static constexpr EdBLS12_377 ZERO{0};
};

// NOLINTEND(*-constant-array-index, *-array-to-pointer-decay)

template <> struct fmt::formatter<EdBLS12_377> : fmt::formatter<uint64_t> {
    template <typename FormatContext> auto format(const EdBLS12_377 &t, FormatContext &ctx) const {
        return fmt::format_to(ctx.out(), "{}", t.to_string());
    }
};

constexpr size_t SCALAR_N_WORDS = 4;
using Scalar = std::array<Word, SCALAR_N_WORDS>;

template <> struct fmt::formatter<Scalar> : fmt::formatter<uint64_t> {
    template <typename FormatContext> auto format(const Scalar &t, FormatContext &ctx) const {
        return fmt::format_to(ctx.out(), "{}", bigint_to_string<SCALAR_N_WORDS>(t.data()));
    }
};
