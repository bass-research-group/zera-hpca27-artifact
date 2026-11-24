#include "poly.hpp"

#include <iomanip>
#include <random>

#include <blake3.h>
#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>
#include <fmt/ranges.h>

#include "cilk.hpp"
#include "field.hpp"
#include "timer.hpp"

auto EqPoly::evals() const -> std::vector<Scalar> {
    std::vector<Scalar> cur(1ULL << r.size()), next(1ULL << r.size());

    cur[0] = Scalar::Consts::ONE;
    // Recall,
    //   eq(x_0, ..., x_{n-1}) = prod_k (r_k * x_k + (1 - r_k) * (1 - x_k))
    // Below is an algorithm with linear complexity in the result size.
    // The idea is that suppose we have
    //   t_j[(x_0...x_{j-1})_2 = i]
    //      = prod_{k<j} (r_k * x_k + (1 - r_k) * (1 - x_k))
    // Then
    //   t_{j+1}[(x_0...x_{j-1}0)_2 = 2*i]
    //      = prod_{k<j+1} (r_k * x_k + (1 - r_k) * (1 - x_k))
    //      = prod_{k<j+1} (r_k * x_k + (1 - r_k) * (1 - x_k))
    //          * (r_j * 0 + (1 - r_j) * 1)
    //      = t_j[i] * (1 - r_j)
    // And the same goes with t_{j+1}[2*i + 1] = t_j[i] * r_j.
    // Now collapse t_js into result and do everything in-place.
    // And compute t[2*i + 1] first and then t[2*i] through subtraction, saving
    // one multiplication.
    for (size_t j = 0; j < r.size(); j++) {
        const ssize_t prev_size = 1LL << j;
        std::span<Scalar> cur_span{cur};
        std::span<Scalar> next_span{next};
        std::span<const Scalar> r_span{r};
        tapir_deferred_sync cilk_gpu_for (ssize_t i = prev_size - 1; i >= 0;
                                          i--) {
            const Scalar prev = cur_span[i];
            next_span[2 * i + 1] = r_span[j] * prev;
            next_span[2 * i] = prev - next_span[2 * i + 1];
        }
        std::swap(cur, next);
    }
    sync_current_stream();
    return cur;
}

auto EqPoly::evaluate(std::span<const Scalar> x) const -> Scalar {
    EXPECT(x.size() == n_vars());

    ScalarMulReducer result{1};
    cilk_for (size_t k = 0; k < r.size(); k++) {
        result *= r[k] * x[k] +
                  (Scalar::Consts::ONE - r[k]) * (Scalar::Consts::ONE - x[k]);
    }
    return result;
}

auto DensePoly::evaluate(std::span<const Scalar> x) const -> Scalar {
    EXPECT(x.size() == n_vars());
#ifdef CUDA_ENABLED
    if (prefers_cuda() && _evals_gpu) {
        return evaluate_cuda(x);
    }
#endif

    // Note that the original dense poly (in its MLE) can be expressed as
    //   P(r) = sum_{x \in \{0,1\}^n} eq(x, r) * evals[x]
    // So we can use EqPoly::evals() to quickly get evaluations of eq(_, r) at
    // all points, leaving us with a simple dot product.

    const std::vector<Scalar> eq_evals = EqPoly{x}.evals();
    std::span<const Scalar> evals_span{_evals};
    ScalarAddReducer result{0};
    cilk_gpu_for (size_t i = 0; i < _evals.size(); i++) {
        result += evals_span[i] * eq_evals[i];
    }
    return result;
}

auto DensePoly::serialize() const -> std::vector<uint8_t> {
    return Scalar::serialize_span(_evals);
}

auto DensePoly::deserialize(std::span<const uint8_t> buffer) -> DensePoly {
    return DensePoly{Scalar::deserialize_span(buffer)};
}

auto hash_scalars(std::span<const Scalar> scalars) -> std::string {
    const auto serialized = Scalar::serialize_span(scalars);
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, serialized.data(), serialized.size());
    uint8_t hash[BLAKE3_OUT_LEN];
    blake3_hasher_finalize(&hasher, hash, BLAKE3_OUT_LEN);
    std::stringstream ss;
    ss << std::hex << std::setfill('0');
    for (size_t i = 0; i < BLAKE3_OUT_LEN; i++) {
        ss << std::setw(2) << static_cast<uint32_t>(hash[i]);
    }
    return ss.str();
}

auto DensePoly::hash() const -> std::string { return hash_scalars(_evals); }

// NOLINTBEGIN(*-avoid-magic-numbers)

TEST_CASE("EqPoly::evals and evaluate", "[poly]") {
    constexpr size_t N_VARS = 3;
    constexpr size_t N_ITERS = 100;

    std::mt19937_64 rng{42};

    for (int it = 0; it < N_ITERS; it++) {
        std::vector<Scalar> r(N_VARS);
        for (size_t j = 0; j < N_VARS; j++) {
            r[j] = Scalar::random(rng);
        }
        const EqPoly poly{r};

        const auto evals = poly.evals();
        // INFO(fmt::format("r = {}", r));
        REQUIRE(evals.size() == (1ULL << N_VARS));

        for (size_t j = 0; j < evals.size(); j++) {
            std::vector<Scalar> x(N_VARS);
            for (size_t k = 0; k < N_VARS; k++) {
                x[k] = Scalar{j >> (N_VARS - k - 1) & 1};
            }
            REQUIRE(evals[j] == poly.evaluate(x));
        }
    }
}

TEST_CASE("DensePoly::evaluate", "[poly]") {
    constexpr size_t N_VARS = 3;
    constexpr size_t N_ITERS = 100;

    std::mt19937_64 rng{42};

    for (int it = 0; it < N_ITERS; it++) {
        std::vector<Scalar> evals(1ULL << N_VARS);
        for (Scalar &eval : evals) {
            eval = Scalar::random(rng);
        }
        const DensePoly poly{evals};
        for (size_t i = 0; i < evals.size(); i++) {
            std::vector<Scalar> x(N_VARS);
            for (size_t k = 0; k < N_VARS; k++) {
                x[k] = Scalar{i >> (N_VARS - k - 1) & 1};
            }
            REQUIRE(evals[i] == poly.evaluate(x));
        }
    }
}

TEST_CASE("DensePoly::(de)serialize round trip", "[poly]") {
    constexpr size_t N_VARS = 3;

    const DensePoly poly = []() {
        std::mt19937_64 rng{42};
        std::vector<Scalar> evals(1ULL << N_VARS);
        for (Scalar &eval : evals) {
            eval = Scalar::random(rng);
        }
        return DensePoly{evals};
    }();

    const std::vector<uint8_t> buffer = poly.serialize();
    const DensePoly deserialized = DensePoly::deserialize(buffer);

    REQUIRE(std::equal(poly.evals().begin(), poly.evals().end(),
                       deserialized.evals().begin()));
}

// NOLINTEND(*-avoid-magic-numbers)