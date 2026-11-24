#pragma once

#include <fmt/format.h>

#include "field.h"

/// Specification for an elliptic curve.

using FqElem = EdBLS12_377;

constexpr FqElem D{3021};

struct EdwardsProjective;

struct EdwardsAffine {
    FqElem x;
    FqElem y;

    constexpr static inline auto zero() -> EdwardsAffine {
        return {.x = FqElem::Consts::ZERO, .y = FqElem::Consts::ONE};
    }

    constexpr inline auto to_projective() const -> EdwardsProjective;

    constexpr auto operator==(const EdwardsAffine &p) const -> bool = default;

    constexpr auto operator!=(const EdwardsAffine &p) const -> bool = default;
};

template <> struct fmt::formatter<EdwardsAffine> : fmt::formatter<std::string> {
    auto format(const EdwardsAffine &p, fmt::format_context &ctx) const {
        return fmt::formatter<std::string>::format(fmt::format("({}, {})", p.x, p.y), ctx);
    }
};

struct EdwardsProjective {
    FqElem x;
    FqElem y;
    FqElem t;
    FqElem z;

    constexpr static inline auto zero() -> EdwardsProjective {
        return {.x = FqElem::Consts::ZERO,
                .y = FqElem::Consts::ONE,
                .t = FqElem::Consts::ZERO,
                .z = FqElem::Consts::ONE};
    }

    constexpr inline auto to_affine() const -> EdwardsAffine {
        const auto z_inv = z.inverse();
        return {.x = x * z_inv, .y = y * z_inv};
    }

    constexpr auto operator+(const EdwardsProjective &p) const -> EdwardsProjective {
        const auto a = x * p.x;
        const auto b = y * p.y;
        const auto c = D * t * p.t;
        const auto d = z * p.z;
        const auto h = a + b;
        const auto e = (x + y) * (p.x + p.y) - h;
        const auto f = d - c;
        const auto g = d + c;
        return {.x = e * f, .y = g * h, .t = e * h, .z = f * g};
    }

    constexpr auto operator+=(const EdwardsProjective &p) -> EdwardsProjective & {
        return *this = *this + p;
    }

    constexpr auto operator-() const -> EdwardsProjective {
        return {.x = -x, .y = y, .t = -t, .z = z};
    }

    constexpr auto operator-(const EdwardsProjective &p) const -> EdwardsProjective {
        return *this + (-p);
    }

    constexpr auto operator-=(const EdwardsProjective &p) -> EdwardsProjective & {
        return *this = *this - p;
    }

    constexpr auto operator==(const EdwardsProjective &p) const -> bool {
        return to_affine() == p.to_affine();
    }

    constexpr auto operator!=(const EdwardsProjective &p) const -> bool { return !(*this == p); }
};

constexpr inline auto EdwardsAffine::to_projective() const -> EdwardsProjective {
    return {.x = x, .y = y, .t = x * y, .z = FqElem::Consts::ONE};
}

template <> struct fmt::formatter<EdwardsProjective> : fmt::formatter<std::string> {
    auto format(const EdwardsProjective &p, fmt::format_context &ctx) const {
        return fmt::formatter<std::string>::format(
            fmt::format("({}, {}, {}, {})", p.x, p.y, p.t, p.z), ctx);
    }
};
