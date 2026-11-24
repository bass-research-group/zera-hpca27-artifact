#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "field.hpp"
#include "poly.hpp"

/**
 * A sparse matrix (polynomial) entry
 */
struct SparseMatEntry {
    uint32_t row{};
    uint32_t col{};
    Scalar val;
};

/**
 * Represents a sparse matrix (polynomial) in COO format.
 */
struct SparseMatPoly {
    uint32_t n_rows;
    uint32_t n_cols;
    std::vector<SparseMatEntry> entries;

    /**
     * Returns the number of binary variables needed to represent the row
     * indices.
     */
    auto n_vars_row() const -> uint32_t { return clog2(n_rows); }

    /**
     * Returns the number of binary variables needed to represent the column
     * indices.
     */
    auto n_vars_col() const -> uint32_t { return clog2(n_cols); }

#ifdef CUDA_ENABLED
    /*
     * If not nullptr, this is a pointer to the evaluations stored on the GPU.
     */
    mutable std::shared_ptr<SparseMatEntry[]> _entries_gpu = nullptr;

    void ensure_on_gpu(cudaStream_t stream = cudaStreamPerThread) const;
#endif
};

struct R1CSWitness;

/**
 * An R1CS satisfiability circuit.
 *
 * Assumes the following witness layout: [vars, 1]
 */
struct R1CS {
    /// Number of constraints
    uint32_t n_cons{};
    /// Number of private inputs & wire values
    uint32_t n_vars{};
    /// Number of public inputs & outputs
    uint32_t n_pub_io{};

    SparseMatPoly A;
    SparseMatPoly B;
    SparseMatPoly C;

    auto n_wires() const -> uint32_t { return n_vars + 1 + n_pub_io; }

    /**
     * Load an R1CS circuit from a R1CS binary file
     */
    static auto from_file(const std::filesystem::path &path) -> R1CS;

    /**
     * Synthesizes an R1CS circuit following the same logic in the Rust Spartan
     * impl.
     */
    static auto synthesize(uint32_t n_cons, uint32_t n_priv_vars,
                           uint32_t n_pub_io) -> std::pair<R1CS, R1CSWitness>;

    /**
     * Is the given witness valid for this R1CS instance? This is just for
     * testing and debugging.
     */
    auto is_valid_witness(const R1CSWitness &witness) const -> bool;

    /**
     * Computes A*z, B*z, and C*z.
     */
    auto compute_prods_as_polys(const R1CSWitness &witness) const
        -> std::tuple<DensePoly, DensePoly, DensePoly>;
};

struct R1CSWitness {
    std::vector<Scalar> z;

    /**
     * Load an R1CS witness from a R1CS binary file
     */
    static auto from_file(const std::filesystem::path &path,
                          const R1CS &instance) -> R1CSWitness;
};