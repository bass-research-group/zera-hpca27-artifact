// Finite field arithmetic for Goldilocks scalar field

#pragma once

#include <cstdint>
#include <random>
#include <span>

#include <fmt/format.h>

#include "bn254.hpp"
#include "cilk.hpp"
#include "utils.hpp"

struct GoldilockField {
    constexpr static uint64_t PRIME = 0xffffffff00000001ull;

    // See https://xn--2-umb.com/22/goldilocks/#a-lucky-binary-base
    constexpr static uint64_t GENERATOR = 2717;

    // PRIME - 1 has MULTIPLICITY_2 powers of 2
    constexpr static uint64_t MULTIPLICITY_2 = 32;

    constexpr static size_t LOG_F = clog2(PRIME) - 1;

    struct Consts;

    // NOLINTNEXTLINE(*-type-member-init, *-use-equals-default)
    constexpr DEVICE_HOST GoldilockField() { /* Deliberately skip initialization
                          of _raw to allow more aggresive optimization */
    }

    explicit constexpr DEVICE_HOST GoldilockField(uint64_t raw) : _raw{raw} {}

    explicit DEVICE_HOST operator uint64_t() const { return _raw; }

    constexpr DEVICE_HOST auto operator+(GoldilockField other) const
        -> GoldilockField {
        DEBUG_EXPECT(this->is_valid());
        DEBUG_EXPECT(other.is_valid());

        const uint64_t sum = _raw + other._raw;
        const GoldilockField ret{
            sum < _raw || sum < other._raw || sum >= PRIME ? sum - PRIME : sum};

        DEBUG_EXPECT(ret.is_valid());
        return ret;
    }

    constexpr DEVICE_HOST auto operator-(GoldilockField other) const
        -> GoldilockField {
        DEBUG_EXPECT(this->is_valid());
        DEBUG_EXPECT(other.is_valid());

        const uint64_t diff = _raw - other._raw;
        const GoldilockField ret{(diff > _raw) ? diff + PRIME : diff};

        DEBUG_EXPECT(ret.is_valid());
        return ret;
    }

    constexpr DEVICE_HOST auto operator*(GoldilockField other) const
        -> GoldilockField {
        DEBUG_EXPECT(this->is_valid());
        DEBUG_EXPECT(other.is_valid());

        // Start by carrying out an ordinary 64x64->128 bit multiplication
        const uint32_t a0 = _raw, a1 = _raw >> 32;
        const uint32_t b0 = other._raw, b1 = other._raw >> 32;
        const uint64_t p0 = static_cast<uint64_t>(a0) * b0,
                       p1 = static_cast<uint64_t>(a0) * b1,
                       p2 = static_cast<uint64_t>(a1) * b0,
                       p3 = static_cast<uint64_t>(a1) * b1;
        const uint32_t cy = ((p0 >> 32) + static_cast<uint32_t>(p1) +
                             static_cast<uint32_t>(p2)) >>
                            32;
        const uint64_t x = p0 + (p1 << 32) + (p2 << 32),
                       y = p3 + (p1 >> 32) + (p2 >> 32) + cy;
        // Store result in 4 32-bit words
        const uint32_t c0 = x, c1 = x >> 32, c2 = y, c3 = y >> 32;

        // Now perform reduction: modulus is phi^2 - phi + 1 where phi = 2^32
        //   ab = c0 + c1*phi + c2*phi^2 + c3*phi^3
        // Exploit phi^2 = phi-1 and phi^3 = phi * (phi-1) = (phi-1) - phi = -1
        //   ab = c0 + c1*phi + c2*(phi-1) - c3
        //      = (c0-c2-c3) + (c1+c2)*phi
        const GoldilockField ret =
            (GoldilockField(c0) - GoldilockField(c2) - GoldilockField(c3)) +
            (GoldilockField(static_cast<uint64_t>(c1) << 32) +
             GoldilockField(static_cast<uint64_t>(c2) << 32));
        DEBUG_EXPECT(ret.is_valid());
        return ret;
    }

    constexpr DEVICE_HOST auto operator==(GoldilockField other) const -> bool {
        return _raw == other._raw;
    }

    constexpr DEVICE_HOST auto operator!=(GoldilockField other) const -> bool {
        return _raw != other._raw;
    }

    // No comparison operators as they make no sense for finite fields

    constexpr DEVICE_HOST auto operator+=(GoldilockField other)
        -> GoldilockField & {
        return *this = *this + other;
    }

    constexpr DEVICE_HOST auto operator-=(GoldilockField other)
        -> GoldilockField & {
        return *this = *this - other;
    }

    constexpr DEVICE_HOST auto operator*=(GoldilockField other)
        -> GoldilockField & {
        return *this = *this * other;
    }

    template <typename RNG>
    inline static auto random(RNG &rng) -> GoldilockField {
        static std::uniform_int_distribution<uint64_t> dist(0, PRIME - 1);
        return GoldilockField{dist(rng)};
    }

    DEVICE_HOST auto is_valid() const -> bool { return _raw < PRIME; }

    void serialize(std::span<uint8_t> buffer) const;

    auto serialize() const -> std::vector<uint8_t> {
        std::vector<uint8_t> buffer(sizeof(uint64_t));
        serialize(buffer);
        return buffer;
    }

    static auto deserialize(std::span<const uint8_t> buffer) -> GoldilockField;

    static auto serialize_span(std::span<const GoldilockField> span)
        -> std::vector<uint8_t>;

    static auto deserialize_span(std::span<const uint8_t> buffer)
        -> std::vector<GoldilockField>;

    // The functions below are not used in the core zkSNARK algorithm but are
    // handy for testing.

    constexpr DEVICE_HOST auto pow(uint64_t exp) const -> GoldilockField {
        // Exponentiation by squaring
        GoldilockField res{1}, base{*this};
        while (exp > 0) {
            if (exp & 1) {
                res *= base;
            }
            base *= base;
            exp >>= 1;
        }
        return res;
    }

    constexpr DEVICE_HOST auto inverse() const -> GoldilockField {
        return pow(PRIME - 2);
    }

    // Generate the twiddle factor for n, a given power of 2
    constexpr DEVICE_HOST static auto twiddle(size_t n) -> GoldilockField {
        return GoldilockField{GENERATOR}.pow((PRIME - 1) / n);
    }

  private:
    uint64_t _raw;
};

template <> struct fmt::formatter<GoldilockField> : fmt::formatter<uint64_t> {
    template <typename FormatContext>
    auto format(GoldilockField t, FormatContext &ctx) const {
        return fmt::formatter<uint64_t>::format(static_cast<uint64_t>(t), ctx);
    }
};

struct GoldilockField::Consts {
    static constexpr GoldilockField ONE{1};
    static constexpr GoldilockField ZERO{0};
};

static inline auto operator<<(std::ostream &os, const GoldilockField &s)
    -> std::ostream & {
    return os << static_cast<uint64_t>(s);
}

// Test functions to help with correctness checking
DEVICE_HOST inline auto goldilock_add_naive(GoldilockField a, GoldilockField b)
    -> GoldilockField {
    const auto a_ = static_cast<uint64_t>(a), b_ = static_cast<uint64_t>(b);
    return GoldilockField{static_cast<uint64_t>(
        (static_cast<__int128_t>(a_) + b_) % GoldilockField::PRIME)};
}

DEVICE_HOST inline auto goldilock_sub_naive(GoldilockField a, GoldilockField b)
    -> GoldilockField {
    const auto a_ = static_cast<uint64_t>(a), b_ = static_cast<uint64_t>(b);
    return GoldilockField{static_cast<uint64_t>(
        (static_cast<__int128_t>(a_) + GoldilockField::PRIME - b_) %
        GoldilockField::PRIME)};
}

DEVICE_HOST inline auto goldilock_mul_naive(GoldilockField a, GoldilockField b)
    -> GoldilockField {
    const auto a_ = static_cast<uint64_t>(a), b_ = static_cast<uint64_t>(b);
#ifndef __CUDA_ARCH__
    return GoldilockField{static_cast<uint64_t>(
        (static_cast<__uint128_t>(a_) * b_) % GoldilockField::PRIME)};
    // return (static_cast<__uint128_t>(a) * b) % GOLDILOCK_PRIME;
#else
    // THIS IS INCORRECT, should really be __uint128_t, but CUDA 11.5+ only
    // supports __int128_t. Should have similar latency to a __uint128_t version
    // though.
    return GoldilockField{static_cast<uint64_t>(
        (static_cast<__int128_t>(a_) * b_) % GoldilockField::PRIME)};
#endif
}

#define BN254_ENABLED

#ifdef BN254_ENABLED
using Scalar = BN254;
#else
using Scalar = GoldilockField;
#endif

// Reduction operators for Cilk

// NOLINTBEGIN(*-reinterpret-cast)

static inline void zero_scalar(void *view) {
    *reinterpret_cast<Scalar *>(view) = Scalar{0};
}

static inline void add_scalar(void *left, void *right) {
    *reinterpret_cast<Scalar *>(left) += *reinterpret_cast<Scalar *>(right);
}

static inline void one_scalar(void *view) {
    *reinterpret_cast<Scalar *>(view) = Scalar{1};
}

static inline void mul_scalar(void *left, void *right) {
    *reinterpret_cast<Scalar *>(left) *= *reinterpret_cast<Scalar *>(right);
}

// NOLINTEND(*-reinterpret-cast)

using ScalarAddReducer = Scalar cilk_reducer(zero_scalar, add_scalar);
using ScalarMulReducer = Scalar cilk_reducer(one_scalar, mul_scalar);

// Functions for cubic and quadratic interpolation over the scalar field

auto cubic_interpolate(const Scalar &p0, const Scalar &p1, const Scalar &p2,
                       const Scalar &p3, const Scalar &x) -> Scalar;

auto quadratic_interpolate(const Scalar &p0, const Scalar &p1, const Scalar &p2,
                           const Scalar &x) -> Scalar;