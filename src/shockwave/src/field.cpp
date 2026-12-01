// Unit testing and benchmarking code for field operations

#include <cstddef>
#include <random>

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>

#include "field.hpp"
#include "proof_profile.hpp"

void GoldilockField::serialize(std::span<uint8_t> buffer) const {
    DEBUG_EXPECT(buffer.size() >= sizeof(_raw));
    std::memcpy(buffer.data(), &_raw, sizeof(_raw));
}

auto GoldilockField::deserialize(std::span<const uint8_t> buffer)
    -> GoldilockField {
    DEBUG_EXPECT(buffer.size() >= sizeof(uint64_t));
    uint64_t raw{};
    std::memcpy(&raw, buffer.data(), sizeof(uint64_t));
    return GoldilockField{raw};
}

void BN254::serialize(std::span<uint8_t> buffer) const {
    DEBUG_EXPECT(buffer.size() >= sizeof(Word) * N_WORDS);
    // NOLINTNEXTLINE(*-array-to-pointer-decay)
    std::memcpy(buffer.data(), limbs, sizeof(Word) * N_WORDS);
}

auto BN254::deserialize(std::span<const uint8_t> buffer) -> BN254 {
    DEBUG_EXPECT(buffer.size() >= sizeof(Word) * N_WORDS);
    BN254 result;
    // NOLINTNEXTLINE(*-array-to-pointer-decay)
    std::memcpy(result.limbs, buffer.data(), sizeof(Word) * N_WORDS);
    return result;
}

auto Scalar::serialize_span(std::span<const Scalar> span)
    -> std::vector<uint8_t> {
    ProofProfileRegion profile{"cpu:serialize_scalars"};
    std::vector<uint8_t> buffer(sizeof(Scalar) * span.size());
    std::span<uint8_t> buf_span{buffer};
    for (size_t i = 0; i < span.size(); i++) {
        span[i].serialize(buf_span.subspan(i * sizeof(Scalar), sizeof(Scalar)));
    }
    return buffer;
}

auto Scalar::deserialize_span(std::span<const uint8_t> buffer)
    -> std::vector<Scalar> {
    EXPECT(buffer.size() % sizeof(Scalar) == 0);
    std::vector<Scalar> scalars(buffer.size() / sizeof(Scalar));
    std::span<const uint8_t> buf_span{buffer};
    for (size_t i = 0; i < scalars.size(); i++) {
        scalars[i] = Scalar::deserialize(
            buf_span.subspan(i * sizeof(Scalar), sizeof(Scalar)));
    }
    return scalars;
}

auto quadratic_interpolate(const Scalar &p0, const Scalar &p1, const Scalar &p2,
                           const Scalar &x) -> Scalar {
    // Let p(x) = ax^2 + bx + c.
    // Simple linear equation solving here:
    //   p[x_] := a x^2 + b x + c;
    //   Solve[{p[0] == p0, p[1] == p1, p[2] == p2}, {a, b, c}]
    constexpr static Scalar half = Scalar{2}.inverse();
    const Scalar c = p0;
    const Scalar a = half * (p2 + p0) - p1;
    const Scalar b = p1 - a - c;
    return c + x * (b + x * a);
}

auto cubic_interpolate(const Scalar &p0, const Scalar &p1, const Scalar &p2,
                       const Scalar &p3, const Scalar &x) -> Scalar {
    // Let p(x) = ax^3 + bx^2 + cx + d.
    // Simple linear equation solving here:
    //   p[x_] := a x^3 + b x^2 + c x + d;
    //   Solve[{p[0] == p0, p[1] == p1, p[2] == p2, p[3] == p3}, {a, b, c, d}]
    constexpr static Scalar half = Scalar{2}.inverse();
    constexpr static Scalar sixth = Scalar{6}.inverse();
    const Scalar d = p0;
    const Scalar a = sixth * (p1 + p1 + p1 - p2 - p2 - p2 + p3 - p0);
    const Scalar b =
        half * (p0 + p0 - p1 - p1 - p1 - p1 - p1 + p2 + p2 + p2 + p2 - p3);
    const Scalar c = p1 - d - a - b;
    return d + x * (c + x * (b + x * a));
}

// NOLINTBEGIN(*-avoid-magic-numbers)

constexpr size_t RANDOM_TEST_ITERS = 1 << 10;

TEST_CASE("Correct Goldilock addition", "[field]") {
    std::mt19937_64 rng{42};

    for (size_t i = 0; i < RANDOM_TEST_ITERS; i++) {
        const auto a = GoldilockField::random(rng);
        const auto b = GoldilockField::random(rng);
        const auto c = a + b;
        INFO(fmt::format("a: {}, b: {}", a, b));
        REQUIRE(c == goldilock_add_naive(a, b));
    }

    REQUIRE(GoldilockField{GoldilockField::PRIME - 1} + GoldilockField{1} ==
            GoldilockField{0});
}

TEST_CASE("Correct Goldilock subtraction", "[field]") {
    std::mt19937_64 rng{42};

    for (size_t i = 0; i < RANDOM_TEST_ITERS; i++) {
        const auto a = GoldilockField::random(rng);
        const auto b = GoldilockField::random(rng);
        const auto c = a - b;
        INFO(fmt::format("a: {}, b: {}", a, b));
        REQUIRE(c == goldilock_sub_naive(a, b));
    }
}

TEST_CASE("Correct Goldilock multiplication", "[field]") {
    std::mt19937_64 rng{42};

    for (size_t i = 0; i < RANDOM_TEST_ITERS; i++) {
        const auto a = GoldilockField::random(rng);
        const auto b = GoldilockField::random(rng);
        const auto c = a * b;
        INFO(fmt::format("a: {}, b: {}", a, b));
        REQUIRE(c == goldilock_mul_naive(a, b));
    }
}

TEST_CASE("Correct Goldilock power", "[field]") {
    std::mt19937_64 rng{42};

    for (size_t i = 0; i < RANDOM_TEST_ITERS; i++) {
        const GoldilockField x = GoldilockField::random(rng);
        GoldilockField p{1};
        for (size_t j = 0; j < 100; j++) {
            REQUIRE(p == x.pow(j));
            p *= x;
        }
    }
}

TEST_CASE("Correct Goldilock inverse", "[field]") {
    std::mt19937_64 rng{42};

    for (size_t i = 0; i < RANDOM_TEST_ITERS; i++) {
        const GoldilockField x = GoldilockField::random(rng);
        const GoldilockField inv = x.inverse();
        REQUIRE(x * inv == GoldilockField{1});
    }
}

TEST_CASE("Quadratic interpolate", "[field]") {
    std::mt19937 rng{std::random_device{}()};
    const Scalar p0 = Scalar::random(rng);
    const Scalar p1 = Scalar::random(rng);
    const Scalar p2 = Scalar::random(rng);
    REQUIRE(p0 == quadratic_interpolate(p0, p1, p2, Scalar{0}));
    REQUIRE(p1 == quadratic_interpolate(p0, p1, p2, Scalar{1}));
    REQUIRE(p2 == quadratic_interpolate(p0, p1, p2, Scalar{2}));
}

TEST_CASE("Cubic interpolate", "[field]") {
    std::mt19937 rng{std::random_device{}()};
    const Scalar p0 = Scalar::random(rng);
    const Scalar p1 = Scalar::random(rng);
    const Scalar p2 = Scalar::random(rng);
    const Scalar p3 = Scalar::random(rng);
    REQUIRE(p0 == cubic_interpolate(p0, p1, p2, p3, Scalar{0}));
    REQUIRE(p1 == cubic_interpolate(p0, p1, p2, p3, Scalar{1}));
    REQUIRE(p2 == cubic_interpolate(p0, p1, p2, p3, Scalar{2}));
    REQUIRE(p3 == cubic_interpolate(p0, p1, p2, p3, Scalar{3}));
}

// NOLINTEND(*-avoid-magic-numbers)