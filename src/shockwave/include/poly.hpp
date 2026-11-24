// Multilinear polynomials

#pragma once

#include <span>
#include <vector>

#ifdef CUDA_ENABLED
#include <memory>

#include <cuda_runtime.h>
#endif

#include "field.hpp"
#include "utils.hpp"

/**
 * An n-variate multilinear polynomial, parameterized on an n-vector r, such
 * that eq(x, r) = 1 iff x = r for all binary n-vectors r and x.
 *
 * In other words,
 *     eq(x_0, ..., x_{n-1}) = prod_i (r_i * x_i + (1 - r_i) * (1 - x_i))
 *
 * Here r does not need to be binary.
 */
struct EqPoly {
    explicit EqPoly(std::span<const Scalar> r) : r{r.begin(), r.end()} {}

#ifdef CUDA_ENABLED
    static auto evals_gpu(std::span<const Scalar> r,
                          cudaStream_t stream = cudaStreamPerThread)
        -> Scalar *; // Caller must free
#endif

    auto n_vars() const -> size_t { return r.size(); }

    /**
     * Computes the evaluations of the polynomial on the n-dimensional hypercube
     * {0, 1}^n.
     *
     * @returns The returned vector will have 2^n elements, the ith element
     * being eq(x_0, ..., x_{n-1}) where i = (x_0...x_{n-1})_2. That is, x_{n-1}
     * is the fastest varying bit.
     */
    auto evals() const -> std::vector<Scalar>;

    /**
     * Evaluates the polynomial at a given point.
     */
    auto evaluate(std::span<const Scalar> x) const -> Scalar;

  private:
    std::vector<Scalar> r;
};

/**
 * An n-variate dense multilinear polynomial represented by its 2^n evaluations
 * on the n-dimensional hypercube {0, 1}^n.
 */
struct DensePoly {

    explicit DensePoly(std::vector<Scalar> evals) : _evals{std::move(evals)} {
        // The compiler will be able to optimize this to a single instruction
        EXPECT(is_power_of_two(_evals.size()));
        while (1ULL << _n_vars < _evals.size()) {
            ++_n_vars;
        }
    }

    explicit DensePoly(std::span<const Scalar> evals)
        : DensePoly(std::vector<Scalar>{evals.begin(), evals.end()}) {}

    DensePoly() : _evals{1} {}

    auto n_vars() const -> size_t { return _n_vars; };

    /**
     * Returns the evaluations of the polynomial on the n-dimensional hypercube.
     *
     * \see EqPoly::evals() for the format of the returned vector.
     */
    auto evals() const -> std::span<const Scalar> {
        ensure_on_cpu();
        return _evals;
    }

    /**
     * Mutates the polynomial by binding the first variable to a constant.
     */
    void bound_top_var(const Scalar &r);

    /**
     * Evaluates the polynomial at a given point.
     */
    auto evaluate(std::span<const Scalar> x) const -> Scalar;

    auto serialize() const -> std::vector<uint8_t>;

    static auto deserialize(std::span<const uint8_t> buffer) -> DensePoly;

#ifdef CUDA_ENABLED
    static auto from_gpu_raw(Scalar *evals, size_t n_vars) -> DensePoly;

    /**
     * Collapse the polynomial into a single scalar (used by accelerated
     * sumcheck)
     */
    void reduce_to_scalar(Scalar scalar);

    auto evals_gpu() const -> Scalar * {
        ensure_on_gpu();
        return _evals_gpu.get();
    }

    void ensure_on_cpu(cudaStream_t stream = cudaStreamPerThread) const;

    void ensure_on_gpu(cudaStream_t stream = cudaStreamPerThread) const;

    auto has_gpu_evals() const -> bool { return _evals_gpu != nullptr; }
#else

    void ensure_on_cpu() const {}

    auto has_gpu_evals() const -> bool { return false; }
#endif

    // For debugging
    auto hash() const -> std::string;

  private:
    // These variables are mutable because we need to modify them when shuffling
    // data between CPU and GPU. But conceptually the polynomial is not changed.
    mutable std::vector<Scalar> _evals;

#ifdef CUDA_ENABLED
    /*
     * If not nullptr, this is a pointer to the evaluations stored on the GPU.
     */
    mutable std::shared_ptr<Scalar[]> _evals_gpu = nullptr;

    auto evaluate_cuda(std::span<const Scalar> x,
                       cudaStream_t stream = cudaStreamPerThread) const
        -> Scalar;
#endif

    size_t _n_vars{};
};