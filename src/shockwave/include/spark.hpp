// The SPARK compiler: compiles a poly commitment scheme for dense polynomials
// to one for sparse matrix polynomials
//
// The implementation here adopts an optimization where multiple sparse
// polynomials can be committed to in a single commitment

#pragma once

#include <catch2/catch_message.hpp>
#include <fmt/core.h>
#include <fmt/ranges.h>
#include <optional>
#include <spdlog/spdlog.h>
#include <stdexcept>

#include "cilk.hpp"
#include "field.hpp"
#include "poly.hpp"
#include "poly_commit.hpp"
#include "r1cs.hpp"
#include "timer.hpp"
#include "transcript.hpp"
#include "utils.hpp"

/**
 * Batched offline memory checking data, referred to as "MemoryInTheHead" in the
 * Spartan paper. See section 7.2.1.
 */
struct BatchedMemcheck {
    std::vector<std::vector<uint64_t>> op_addrs;
    std::vector<std::vector<uint64_t>> read_ts;
    // We don't need explicit storage of write_ts because write_ts[op] =
    // read_ts[op] + 1 in our settings. See bullet point 3, section 7.2.3 of the
    // Spartan paper.
    std::vector<uint64_t> audit_ts;

    BatchedMemcheck(size_t n_cells)
        : op_addrs{}, read_ts{}, audit_ts(n_cells) {}
};

template <PolyCommitScheme PC, size_t BatchSize> struct Spark {
    static_assert(BatchSize > 0, "must commit to at least one polynomial");

    struct Params {
        typename PC::Params pp_poly_mc_ops;
        typename PC::Params pp_poly_mc_audit_ts;
        typename PC::Params pp_poly_lookup;
    };

    struct Commitment {
        size_t n_memcheck_ops;
        size_t n_memcheck_cells;
        typename PC::Commitment c_poly_mc_ops;
        typename PC::Commitment c_poly_mc_audit_ts;
    };

    struct Secret {
        BatchedMemcheck mc_row;
        BatchedMemcheck mc_col;
        typename PC::Secret s_poly_mc_ops;
        typename PC::Secret s_poly_mc_audit_ts;
        std::vector<std::vector<Scalar>> mc_vals;
    };

    static auto setup() -> Params;

    /**
     * Commit to a batch of sparse polynomials.
     *
     * @param pt the prover transcript
     * @param label the label for the commitment
     * @param pp the parameters for the commitment scheme
     * @param polys the sparse polynomials to commit to
     * @return a pair of the commitment and the secret
     */
    template <typename... P>
    static auto commit(ProverTranscript &pt, const std::string &label,
                       const Params &pp, const P &...polys)
        -> std::pair<Commitment, Secret>;

    /**
     * Parse the commitment from the transcript.
     *
     * @param vt the verifier transcript
     * @param label the label for the commitment
     * @param pp the parameters for the commitment scheme
     * @return the commitment
     */
    static auto read_commit(VerifierTranscript &vt, const std::string &label,
                            const Params &pp) -> Commitment {
        const auto size_t_from_bytes = [](std::span<const uint8_t> bytes) {
            // NOLINTNEXTLINE(*-reinterpret-cast)
            return *reinterpret_cast<const size_t *>(bytes.data());
        };
        const auto n_memcheck_ops =
            size_t_from_bytes(vt.recv_commit(label + "_n_memcheck_ops"));
        const auto n_memcheck_cells =
            size_t_from_bytes(vt.recv_commit(label + "_n_memcheck_cells"));
        const auto c_poly_mc_ops =
            PC::read_commit(vt, label + "_poly_mc_ops", pp.pp_poly_mc_ops);
        const auto c_poly_mc_audit_ts = PC::read_commit(
            vt, label + "_poly_mc_audit_ts", pp.pp_poly_mc_audit_ts);
        return {n_memcheck_ops, n_memcheck_cells, c_poly_mc_ops,
                c_poly_mc_audit_ts};
    }

    /**
     * Prove the evaluation of a batch of sparse polynomials.
     *
     * @param pt the prover transcript
     * @param label the label for the commitment
     * @param pp the parameters for the commitment scheme
     * @param c the commitment
     * @param s the secret
     * @param rx the row indices
     * @param ry the column indices
     * @param v the values of the committed polynomials at the given indices
     */
    static auto eval_prove(ProverTranscript &pt, const std::string &label,
                           const Params &pp, const Commitment &c,
                           const Secret &s, std::span<const Scalar> rx,
                           std::span<const Scalar> ry,
                           std::span<const Scalar> v) -> void;

    /**
     * Verify the evaluation of a batch of sparse polynomials.
     *
     * @param vt the verifier transcript
     * @param label the label for the commitment
     * @param pp the parameters for the commitment scheme
     * @param c the commitment
     * @param rx the row indices
     * @param ry the column indices
     * @param v the claimed values of the committed polynomials at the given
     * indices
     */
    static auto eval_verify(VerifierTranscript &vt, const std::string &label,
                            const Params &pp, const Commitment &c,
                            std::span<const Scalar> rx,
                            std::span<const Scalar> ry,
                            std::span<const Scalar> v) -> void;
};

/**
 * Ensures that we have BatchSize polynomials of the same power-of-2 shape
 */
template <size_t BatchSize, typename... P>
auto pre_commit_sanity_check(const P &...polys)
    -> std::array<std::reference_wrapper<const SparseMatPoly>, BatchSize>;

template <PolyCommitScheme PC, size_t BatchSize>
auto Spark<PC, BatchSize>::setup() -> Params {
    return Params{PC::setup(), PC::setup(), PC::setup()};
}

template <PolyCommitScheme PC, size_t BatchSize>
template <typename... P>
auto Spark<PC, BatchSize>::commit(ProverTranscript &pt,
                                  const std::string &label, const Params &pp,
                                  const P &...polys_)
    -> std::pair<Commitment, Secret> {
    NamedRegionTimer _timer{"spark_commit"};
    const auto polys = pre_commit_sanity_check<BatchSize>(polys_...);

    const size_t n_memcheck_ops = [&]() {
        size_t ret = 0;
        for (const SparseMatPoly &poly : polys) {
            ret = std::max(ret, poly.entries.size());
        }
        return next_power_of_two(ret);
    }();

    const size_t n_memcheck_cells =
        std::max(polys[0].get().n_rows, polys[0].get().n_cols);

    BatchedMemcheck mc_row{n_memcheck_cells}, mc_col{n_memcheck_cells};
    std::vector<std::vector<Scalar>> mc_vals;

    for (const SparseMatPoly &poly : polys) {
        std::vector<uint64_t> row_read_ts(n_memcheck_ops),
            row_op_addrs(n_memcheck_ops), col_read_ts(n_memcheck_ops),
            col_op_addrs(n_memcheck_ops);
        std::vector<Scalar> vals(n_memcheck_ops);

        for (size_t i = 0; i < poly.entries.size(); i++) {
            const auto &entry = poly.entries[i];
            vals[i] = entry.val;

            row_op_addrs[i] = entry.row;
            row_read_ts[i] = mc_row.audit_ts[entry.row];
            mc_row.audit_ts[entry.row] += 1;

            col_op_addrs[i] = entry.col;
            col_read_ts[i] = mc_col.audit_ts[entry.col];
            mc_col.audit_ts[entry.col] += 1;
        }

        mc_row.op_addrs.push_back(std::move(row_op_addrs));
        mc_row.read_ts.push_back(std::move(row_read_ts));
        mc_col.op_addrs.push_back(std::move(col_op_addrs));
        mc_col.read_ts.push_back(std::move(col_read_ts));
        mc_vals.push_back(std::move(vals));
    }

    const auto to_scalar = [](uint64_t addr) { return Scalar{addr}; };
    const DensePoly poly_mc_ops = [&] {
        // Merge op_addrs, read_ts of mc_row and mc_col and vals into a single
        // Scalar dense polynomial. That's 2*2*BatchSize + BatchSize =
        // 5*BatchSize vectors each of size n_memcheck_ops (which is a power of
        // two here)
        const size_t n_merged_terms =
            next_power_of_two((2 * 2 + 1) * BatchSize * n_memcheck_ops);
        std::vector<Scalar> merged_poly;
        merged_poly.reserve(n_merged_terms);
        for (const auto &mc : {mc_row, mc_col}) {
            for (const auto &op_addr : mc.op_addrs) {
                std::transform(op_addr.begin(), op_addr.end(),
                               std::back_inserter(merged_poly), to_scalar);
            }
            for (const auto &read_ts : mc.read_ts) {
                std::transform(read_ts.begin(), read_ts.end(),
                               std::back_inserter(merged_poly), to_scalar);
            }
        }
        for (auto &vals : mc_vals) {
            merged_poly.insert(merged_poly.end(), vals.begin(), vals.end());
        }
        merged_poly.resize(n_merged_terms, Scalar{0});
        EXPECT(merged_poly.size() == n_merged_terms);
        return DensePoly{std::move(merged_poly)};
    }();
    const DensePoly poly_mc_audit_ts = [&] {
        // Merge audit_ts of mc_row and mc_col into a single Scalar dense
        // polynomial.
        const size_t n_merged_terms = 2 * n_memcheck_cells;
        std::vector<Scalar> merged_poly;
        merged_poly.reserve(n_merged_terms);
        for (const auto &mc : {mc_row, mc_col}) {
            std::transform(mc.audit_ts.begin(), mc.audit_ts.end(),
                           std::back_inserter(merged_poly), to_scalar);
        }
        EXPECT(merged_poly.size() == n_merged_terms);
        return DensePoly{std::move(merged_poly)};
    }();
    auto size_t_to_bytes = [](size_t val) {
        // NOLINTBEGIN(*-reinterpret-cast)
        return std::vector<uint8_t>(reinterpret_cast<uint8_t *>(&val),
                                    reinterpret_cast<uint8_t *>(&val) +
                                        sizeof(size_t));
        // NOLINTEND(*-reinterpret-cast)
    };
    pt.send_commit(label + "_n_memcheck_ops", size_t_to_bytes(n_memcheck_ops));
    pt.send_commit(label + "_n_memcheck_cells",
                   size_t_to_bytes(n_memcheck_cells));
    auto [c_poly_mc_ops, s_poly_mc_ops] =
        PC::commit(pt, label + "_poly_mc_ops", pp.pp_poly_mc_ops, poly_mc_ops);
    auto [c_poly_mc_audit_ts, s_poly_mc_audit_ts] =
        PC::commit(pt, label + "_poly_mc_audit_ts", pp.pp_poly_mc_audit_ts,
                   poly_mc_audit_ts);
    Commitment c{
        n_memcheck_ops,
        n_memcheck_cells,
        std::move(c_poly_mc_ops),
        std::move(c_poly_mc_audit_ts),
    };
    Secret s{
        std::move(mc_row),        std::move(mc_col),
        std::move(s_poly_mc_ops), std::move(s_poly_mc_audit_ts),
        std::move(mc_vals),
    };
    return {std::move(c), std::move(s)};
}

template <size_t BatchSize, size_t I, typename First, typename... P>
auto pre_commit_sanity_check_helper(size_t n_rows, size_t n_cols,
                                    const First &first, const P &...polys) {
    if constexpr (I < BatchSize) {
        if constexpr (I == 0) {
            if (!is_power_of_two(first.n_rows) ||
                !is_power_of_two(first.n_cols)) {
                throw std::invalid_argument{fmt::format(
                    "can't commit with SPARK: polynomial dimensions "
                    "must be powers of 2, found {} x {}",
                    first.n_rows, first.n_cols)};
            }
        } else {
            if (first.n_rows != n_rows || first.n_cols != n_cols) {
                throw std::invalid_argument{
                    "can't commit with SPARK: polynomials "
                    "must have the same shape"};
            }
        }
        if constexpr (I < BatchSize - 1) {
            pre_commit_sanity_check_helper<BatchSize, I + 1>(
                first.n_rows, first.n_cols, polys...);
        }
    }
}

template <size_t BatchSize, typename... P>
auto pre_commit_sanity_check(const P &...polys)
    -> std::array<std::reference_wrapper<const SparseMatPoly>, BatchSize> {
    static_assert(sizeof...(P) == BatchSize,
                  "expected exactly BatchSize sparse polynomials");
    pre_commit_sanity_check_helper<BatchSize, 0>(0, 0, polys...);
    return {std::cref(polys)...};
}

/**
 * Parameters for the two hash functions used in Circuit_{eval-opt}. (See
 * section 7.2.1 of the Spartan paper.)
 */
struct HashParams {
    // H_{gamma_1}(a, b, c) = a * gamma_1^2 + b * gamma_1 + c
    Scalar gamma_1;
    // H_{gamma_2}(multiset S) = prod_{s in S} (s - gamma_2)
    Scalar gamma_2;

    // Merging the two together:
    __attribute__((always_inline)) auto
    operator()(const Scalar &a, const Scalar &b, const Scalar &c) const noexcept
        -> Scalar {
        return (a * gamma_1 + b) * gamma_1 + c - gamma_2;
    }
};

/**
 * Vectors of hashed values for the batched memory check. See section 7.2.1 of
 * the Spartan paper. Memory checking passing requires that the product of
 * init_ts and write_ts equals to the product of read_ts and audit_ts.
 */
struct HashCircuitBatched {
    DensePoly init_ts;
    std::vector<DensePoly> read_ts;
    std::vector<DensePoly> write_ts;
    DensePoly audit_ts;

    explicit HashCircuitBatched(
        const HashParams &hash,
        const BatchedMemcheck &mc,      // Memory check time stamps
        const DensePoly &mem,           // Memory cell values at the time
        const std::vector<DensePoly> &e // (Batched) memory lookups
    );

    HashCircuitBatched() = default;
};

/**
 * A product tree circuit for a power-of-two-length vector of Scalars vals.
 *
 * Holds layers of values. lhs/rhs.front() is the first layer, each having half
 * of vals. lhs/rhs.back() is the last layer, each having just one value.
 *
 * lhs of each layer is the product of the first half of the previous layers,
 * and rhs is the product of the second half.
 */
struct ProductCircuit {
    // Represent each layer as a dense polynomial.
    std::vector<DensePoly> lhs;
    std::vector<DensePoly> rhs;

    explicit ProductCircuit(const DensePoly &vals);

    ProductCircuit() = default;

    /**
     * Returns the value (the product of all elements in vals), which is simply
     * the product of elements in the last layer (one each).
     */
    auto evaluate() const -> Scalar {
        EXPECT(lhs.size() == rhs.size() && lhs.size() > 0 &&
               lhs.back().n_vars() == 0 && rhs.back().n_vars() == 0);
        return lhs.back().evals()[0] * rhs.back().evals()[0];
    }

    auto n_layers() const -> size_t { return lhs.size(); }
};

/**
 * Now putting a product circuit on top of the hash circuit.
 */
struct HashProductCircuitBatched {
    ProductCircuit init_ts;
    std::vector<ProductCircuit> read_ts;
    std::vector<ProductCircuit> write_ts;
    ProductCircuit audit_ts;

    explicit HashProductCircuitBatched(const HashCircuitBatched &hash_vals);

    HashProductCircuitBatched() = default;
};

/**
 * Putting everything together: the memory check circuit for a batch of inputs.
 */
struct MemcheckCircuitBatched {
    HashCircuitBatched hash_vals;
    HashProductCircuitBatched hash_prod;

    Scalar prod_init_ts;
    std::vector<Scalar> prod_read_ts;
    std::vector<Scalar> prod_write_ts;
    Scalar prod_audit_ts;

    explicit MemcheckCircuitBatched(
        const HashParams &hash,
        const BatchedMemcheck &mc,      // Memory check time stamps
        const DensePoly &mem,           // Memory cell values at the time
        const std::vector<DensePoly> &e // (Batched) memory lookups
    );

    MemcheckCircuitBatched() = default;
};

/**
 * A ternary dot product circuit that computes e_row * e_col * v.
 */
struct DotProductCircuit {
    // NOLINTBEGIN(*-non-private-member-variables-in-classes)
    DensePoly e_row;
    DensePoly e_col;
    DensePoly val;
    // NOLINTEND(*-non-private-member-variables-in-classes)

    auto evaluate() const -> Scalar;

  private:
    mutable std::optional<Scalar> _cached_eval;
};

auto build_poly_lookup(std::span<const std::vector<uint64_t>> row_op_addrs,
                       std::span<const std::vector<uint64_t>> col_op_addrs,
                       const DensePoly &eq_rx_evals,
                       const DensePoly &eq_ry_evals, size_t n_memcheck_ops,
                       size_t batch_size)
    -> std::tuple<DensePoly, std::vector<DensePoly>, std::vector<DensePoly>>;

void build_dot_product_circuit(std::vector<DotProductCircuit> &dot_prods,
                               std::span<const DensePoly> e_rows,
                               std::span<const DensePoly> e_cols,
                               std::span<const std::vector<Scalar>> mc_vals,
                               std::span<const Scalar> v,
                               size_t n_memcheck_ops);

/**
 * Given a set of product trees (of the same depth) and a few dot product
 * circuits, reduce proving their evaluations to proving the MLE evaluations of
 * the inputs (leafs of the product tree for products, and terms for dot
 * products). dot_prods have even number of dot products and each is half the
 * size of the product tree (so if the product tree multiplies 2^n terms, dot
 * products have 2^n/2 terms). Returns a n-length vector at which to evaluate /
 * prove the evaluation of the product trees inputs / dot product terms.
 */
auto prove_circuit_eval_opt(ProverTranscript &pt, const std::string &label,
                            std::vector<ProductCircuit *> prods,
                            std::span<DotProductCircuit> dot_prods)
    -> std::vector<Scalar>;

/**
 * Given e_row and e_col vectors, and rs_mem_ops (of size log(|e_row|)), reduce
 * proving their MLE evaluations on rs_mem_ops to a claim on the MLE evaluation
 * of poly_lookup (which is e_rows and e_cols merged).
 */
auto prove_e_row_e_col_evals(ProverTranscript &pt, const std::string &label,
                             std::span<const DensePoly> e_rows,
                             std::span<const DensePoly> e_cols,
                             std::span<const Scalar> rs_mem_ops)
    -> std::pair<std::vector<Scalar>, Scalar>;

/**
 * Given a memory check circuit, reduce proving the MLE evaluations of the
 * memory check except the audit_ts on rs_mem_ops to proving the MLE evaluation
 * of poly_mc_ops.
 */
auto prove_memcheck_evals_except_audit(
    ProverTranscript &pt, const std::string &label,
    const BatchedMemcheck &mc_row, const BatchedMemcheck &mc_col,
    std::span<const std::vector<Scalar>> mc_vals,
    std::span<const Scalar> rs_mem_ops)
    -> std::pair<std::vector<Scalar>, Scalar>;

/**
 * Given a memory check circuit, reduce proving the MLE evaluations of the
 * memory check audit_ts on rs_mem_cells to proving the MLE evaluation
 * of poly_mc_cells.
 */
auto prove_memcheck_evals_audit(ProverTranscript &pt, const std::string &label,
                                const BatchedMemcheck &mc_row,
                                const BatchedMemcheck &mc_col,
                                std::span<const Scalar> rs_mem_cells)
    -> std::pair<std::vector<Scalar>, Scalar>;

/**
 * Implements section 7.2.2 of the Spartan paper, for the Eval part, prover
 * side.
 */
template <PolyCommitScheme PC, size_t BatchSize>
auto Spark<PC, BatchSize>::eval_prove(
    ProverTranscript &pt, const std::string &label, const Params &pp,
    const Commitment &c, const Secret &s, std::span<const Scalar> rx,
    std::span<const Scalar> ry, std::span<const Scalar> v) -> void {
    NamedRegionTimer _timer{"spark_eval_prove"};

    std::unique_ptr<NamedRegionTimer> current_phase_timer =
        std::make_unique<NamedRegionTimer>("spark_build_circuit");

    EXPECT(v.size() == BatchSize && s.mc_row.op_addrs.size() == BatchSize);

    // Equalize rx and ry to same size, padding 0s in front of the shorter
    // vector, before computing the "dense representation" of their eq
    // polynomials. Equalizing allows us to combine lookup polynomials derived
    // from them (which will then have the same size) into one. Reducing
    // commitment overhead.
    const auto [eq_rx_evals, eq_ry_evals] = [&] {
        NamedRegionTimer timer{"spark_eq_rx_ry_evals"};
        const auto max_size = std::max(rx.size(), ry.size());
        std::vector<Scalar> rx_(max_size, Scalar{0}), ry_(max_size, Scalar{0});
        std::copy(rx.begin(), rx.end(),
                  rx_.begin() + static_cast<ssize_t>(max_size - rx.size()));
        std::copy(ry.begin(), ry.end(),
                  ry_.begin() + static_cast<ssize_t>(max_size - ry.size()));
#ifdef CUDA_ENABLED
        if (prefers_cuda()) {
            Scalar *evals_rx_dev = EqPoly::evals_gpu(rx_);
            Scalar *evals_ry_dev = EqPoly::evals_gpu(ry_);
            return std::make_pair<DensePoly, DensePoly>(
                DensePoly::from_gpu_raw(evals_rx_dev, rx_.size()),
                DensePoly::from_gpu_raw(evals_ry_dev, ry_.size()));
        }
#endif
        // TODO: parallelize this
        return std::make_pair<DensePoly, DensePoly>(
            DensePoly{EqPoly{rx_}.evals()}, DensePoly{EqPoly{ry_}.evals()});
    }();

    const size_t n_memcheck_ops = c.n_memcheck_ops;
    const size_t n_memcheck_cells = c.n_memcheck_cells;
    EXPECT(is_power_of_two(n_memcheck_ops));

    // Combine lookups into eq_rx_evals and eq_ry_evals into a single dense
    // polynomial and commit it. Original wording in Spartan paper:

    // "Compute e_row and e_col with 2n lookups over a table of size... m =
    // 2^{\mu/2}. That is, e_row = [eq(row(0), r_x), ... eq(row(n-1), r_x]; let
    // e_col = [eq(col(0), r_y), ... eq(col(n-1), r_y)]."

    // We here combine e_row and e_col of all batch elements into one polynomial
    // for the sake of efficiency.
    const auto [poly_lookup, e_rows, e_cols] =
        build_poly_lookup(s.mc_row.op_addrs, s.mc_col.op_addrs, eq_rx_evals,
                          eq_ry_evals, n_memcheck_ops, BatchSize);
    // Commit the two polynomials and send the commitment to V.
    const auto [c_poly_lookup, s_poly_lookup] =
        PC::commit(pt, label + "_poly_lookup", pp.pp_poly_lookup, poly_lookup);

    // Now time V will send us two values, gamma_1 and gamma_2, which
    // parameterized the hash function.
    const HashParams hash = [&] {
        auto rng = pt.recv_challenge_rng(label + "_gamma");
        return HashParams{.gamma_1 = Scalar::random(rng),
                          .gamma_2 = Scalar::random(rng)};
    }();

    // Now move on to the complex part: use Hyrax to prove Circuit_{eval-opt}.

    // Let's first build the circuit! The circuit has two conceptual parts:
    // 1. A ternary dot product e_row * e_col * v

    // 2. Memory checking to prove that the dot product uses the correct
    // lookups. There are two identical memory checks for e_row and e_col,
    // respectively.

    MemcheckCircuitBatched row, col;
    std::vector<DotProductCircuit> dot_prods;
    cilk_scope {
        NamedRegionTimer timer{"spark_build_memcheck_circuits"};
        cilk_spawn {
            row = MemcheckCircuitBatched{hash, s.mc_row, eq_rx_evals, e_rows};
        }
        cilk_spawn {
            col = MemcheckCircuitBatched{hash, s.mc_col, eq_ry_evals, e_cols};
        }
        build_dot_product_circuit(dot_prods, e_rows, e_cols, s.mc_vals, v,
                                  n_memcheck_ops);
    }

    current_phase_timer = nullptr;

    pt.send_commit(label + "_claim_row_eval_init",
                   row.prod_init_ts.serialize());
    pt.send_commit(label + "_claim_row_eval_read",
                   Scalar::serialize_span(row.prod_read_ts));
    pt.send_commit(label + "_claim_row_eval_write",
                   Scalar::serialize_span(row.prod_write_ts));
    pt.send_commit(label + "_claim_row_eval_audit",
                   row.prod_audit_ts.serialize());

    // Now for columns
    pt.send_commit(label + "_claim_col_eval_init",
                   col.prod_init_ts.serialize());
    pt.send_commit(label + "_claim_col_eval_read",
                   Scalar::serialize_span(col.prod_read_ts));
    pt.send_commit(label + "_claim_col_eval_write",
                   Scalar::serialize_span(col.prod_write_ts));
    pt.send_commit(label + "_claim_col_eval_audit",
                   col.prod_audit_ts.serialize());

    // Not the most efficient way, but let's follow Spartan
    for (size_t i = 0; i < BatchSize; i++) {
        pt.send_commit(label + "_claim_eval_dotp_left",
                       dot_prods[2 * i].evaluate().serialize());
        pt.send_commit(label + "_claim_eval_dotp_right",
                       dot_prods[2 * i + 1].evaluate().serialize());
    }

    std::vector<ProductCircuit *> prods_mem_ops;
    for (size_t i = 0; i < BatchSize; i++) {
        prods_mem_ops.emplace_back(&row.hash_prod.read_ts[i]);
    }
    for (size_t i = 0; i < BatchSize; i++) {
        prods_mem_ops.emplace_back(&row.hash_prod.write_ts[i]);
    }
    for (size_t i = 0; i < BatchSize; i++) {
        prods_mem_ops.emplace_back(&col.hash_prod.read_ts[i]);
    }
    for (size_t i = 0; i < BatchSize; i++) {
        prods_mem_ops.emplace_back(&col.hash_prod.write_ts[i]);
    }

    current_phase_timer = std::make_unique<NamedRegionTimer>("spark_hyrax");

    const auto rs_mem_ops = prove_circuit_eval_opt(pt, label + "_mem_ops",
                                                   prods_mem_ops, dot_prods);
    const auto rs_mem_cells = prove_circuit_eval_opt(
        pt, label + "_mem_cells",
        std::vector{&row.hash_prod.init_ts, &row.hash_prod.audit_ts,
                    &col.hash_prod.init_ts, &col.hash_prod.audit_ts},
        {});

    current_phase_timer = nullptr;
    current_phase_timer = std::make_unique<NamedRegionTimer>("spark_prove_pc");

    {
        // Prove evaluation of MLEs of e_row and e_col at rs_mem_ops. e_row and
        // e_col are merged together and commited as poly_lookup.
        const auto [rs_joint, eval_joint] = prove_e_row_e_col_evals(
            pt, label + "_e_row_e_col_evals", e_rows, e_cols, rs_mem_ops);
        EXPECT(eval_joint == poly_lookup.evaluate(rs_joint));
        PC::eval_prove(pt, label + "_e_row_e_col_evals", pp.pp_poly_lookup,
                       c_poly_lookup, s_poly_lookup, rs_joint, eval_joint);
    }

    {
        const auto [rs_joint, eval_joint] = prove_memcheck_evals_except_audit(
            pt, label + "_mc_ops", s.mc_row, s.mc_col, s.mc_vals, rs_mem_ops);
        PC::eval_prove(pt, label + "_mc_ops", pp.pp_poly_mc_ops,
                       c.c_poly_mc_ops, s.s_poly_mc_ops, rs_joint, eval_joint);
    }

    {
        const auto [rs_joint, eval_joint] = prove_memcheck_evals_audit(
            pt, label + "_mc_audit", s.mc_row, s.mc_col, rs_mem_cells);
        PC::eval_prove(pt, label + "_mc_audit", pp.pp_poly_mc_audit_ts,
                       c.c_poly_mc_audit_ts, s.s_poly_mc_audit_ts, rs_joint,
                       eval_joint);
    }
}

/**
 * Similar to prove_circuit_eval_opt, but for the verifier side.
 * Returns three vectors: the point at which to evaluate the MLEs, the claimed
 * MLE evaluations for product tree leafs, and the claimed MLE evaluations for
 * dot product terms.
 */
auto verify_circuit_eval_opt(VerifierTranscript &vt, const std::string &label,
                             size_t n_layers,
                             std::span<const Scalar> prod_claims,
                             std::span<const Scalar> dot_claims)
    -> std::tuple<std::vector<Scalar>, std::vector<Scalar>,
                  std::vector<Scalar>>;

/**
 * Similar to prove_e_row_e_col_evals, but for the verifier side.
 * Returns the point at which to evaluate the MLEs, the claimed MLE evaluation
 * of poly_lookup, and the claimed MLE evaluations of e_row vectors and e_col
 * vectors.
 */
auto verify_e_row_e_col_evals(VerifierTranscript &vt, const std::string &label,
                              std::span<const Scalar> rs_mem_ops)
    -> std::tuple<std::vector<Scalar>, Scalar, std::vector<Scalar>,
                  std::vector<Scalar>>;

auto verify_memcheck_evals_except_audit(VerifierTranscript &vt,
                                        const std::string &label,
                                        std::span<const Scalar> rs_mem_ops)
    -> std::tuple<std::vector<Scalar>,
                  Scalar, // TODO: this return type is criminally bad
                  std::vector<Scalar>, std::vector<Scalar>, std::vector<Scalar>,
                  std::vector<Scalar>, std::vector<Scalar>>;

auto verify_memcheck_evals_audit(VerifierTranscript &vt,
                                 const std::string &label,
                                 std::span<const Scalar> rs_mem_cells)
    -> std::tuple<std::vector<Scalar>, Scalar, Scalar,
                  Scalar>; // TODO: maybe this too

template <PolyCommitScheme PC, size_t BatchSize>
auto Spark<PC, BatchSize>::eval_verify(VerifierTranscript &vt,
                                       const std::string &label,
                                       const Params &pp, const Commitment &c,
                                       std::span<const Scalar> rx,
                                       std::span<const Scalar> ry,
                                       std::span<const Scalar> v) -> void {
    NamedRegionTimer _timer{"spark_eval_verify"};
    const auto [eq_rx_evals, eq_ry_evals, eq_rx, eq_ry] = [&] {
        const auto max_size = std::max(rx.size(), ry.size());
        std::vector<Scalar> eq_rx(max_size, Scalar{0}),
            eq_ry(max_size, Scalar{0});
        std::copy(rx.begin(), rx.end(),
                  eq_rx.begin() + static_cast<ssize_t>(max_size - rx.size()));
        std::copy(ry.begin(), ry.end(),
                  eq_ry.begin() + static_cast<ssize_t>(max_size - ry.size()));
        return std::make_tuple(EqPoly{eq_rx}.evals(), EqPoly{eq_ry}.evals(),
                               eq_rx, eq_ry);
    }();

    const size_t n_memcheck_ops = c.n_memcheck_ops;
    const size_t n_memcheck_cells = c.n_memcheck_cells;
    EXPECT(is_power_of_two(n_memcheck_ops));

    const auto c_poly_lookup =
        PC::read_commit(vt, label + "_poly_lookup", pp.pp_poly_lookup);

    const HashParams hash = [&] {
        auto rng = vt.send_challenge_rng(label + "_gamma");
        return HashParams{.gamma_1 = Scalar::random(rng),
                          .gamma_2 = Scalar::random(rng)};
    }();

    const Scalar claim_row_eval_init =
        Scalar::deserialize(vt.recv_commit(label + "_claim_row_eval_init"));
    const std::vector<Scalar> claim_row_eval_read = Scalar::deserialize_span(
        vt.recv_commit(label + "_claim_row_eval_read"));
    const std::vector<Scalar> claim_row_eval_write = Scalar::deserialize_span(
        vt.recv_commit(label + "_claim_row_eval_write"));
    const Scalar claim_row_eval_audit =
        Scalar::deserialize(vt.recv_commit(label + "_claim_row_eval_audit"));

    const Scalar claim_col_eval_init =
        Scalar::deserialize(vt.recv_commit(label + "_claim_col_eval_init"));
    const std::vector<Scalar> claim_col_eval_read = Scalar::deserialize_span(
        vt.recv_commit(label + "_claim_col_eval_read"));
    const std::vector<Scalar> claim_col_eval_write = Scalar::deserialize_span(
        vt.recv_commit(label + "_claim_col_eval_write"));
    const Scalar claim_col_eval_audit =
        Scalar::deserialize(vt.recv_commit(label + "_claim_col_eval_audit"));

    const auto check_initxwrite_readxaudit =
        [&](Scalar init, const std::vector<Scalar> &read,
            const std::vector<Scalar> &write, Scalar audit) {
            Scalar claim_initxwrite = init;
            for (const Scalar &w : write)
                claim_initxwrite *= w;
            Scalar claim_readxaudit = audit;
            for (const Scalar &r : read)
                claim_readxaudit *= r;
            VERIFIER_EXPECT(claim_initxwrite == claim_readxaudit);
        };

    check_initxwrite_readxaudit(claim_row_eval_init, claim_row_eval_read,
                                claim_row_eval_write, claim_row_eval_audit);
    check_initxwrite_readxaudit(claim_col_eval_init, claim_col_eval_read,
                                claim_col_eval_write, claim_col_eval_audit);

    std::vector<Scalar> dotp_claims;
    dotp_claims.reserve(BatchSize * 2);

    for (size_t i = 0; i < BatchSize; i++) {
        const auto claim_eval_dotp_left = Scalar::deserialize(
            vt.recv_commit(label + "_claim_eval_dotp_left"));
        const auto claim_eval_dotp_right = Scalar::deserialize(
            vt.recv_commit(label + "_claim_eval_dotp_right"));
        VERIFIER_EXPECT(claim_eval_dotp_left + claim_eval_dotp_right == v[i]);
        dotp_claims.emplace_back(claim_eval_dotp_left);
        dotp_claims.emplace_back(claim_eval_dotp_right);
    }

    std::vector<Scalar> prod_claims;
    prod_claims.reserve(BatchSize * 4);
    std::copy(claim_row_eval_read.begin(), claim_row_eval_read.end(),
              std::back_inserter(prod_claims));
    std::copy(claim_row_eval_write.begin(), claim_row_eval_write.end(),
              std::back_inserter(prod_claims));
    std::copy(claim_col_eval_read.begin(), claim_col_eval_read.end(),
              std::back_inserter(prod_claims));
    std::copy(claim_col_eval_write.begin(), claim_col_eval_write.end(),
              std::back_inserter(prod_claims));

    const auto [rs_mem_ops, claims_mem_ops, claims_dotp_mem_ops] =
        verify_circuit_eval_opt(vt, label + "_mem_ops",
                                /* n_layers = */ clog2(n_memcheck_ops),
                                prod_claims, dotp_claims);
    const auto [rs_mem_cells, claims_mem_cells, _claims_dotp_mem_cells] =
        verify_circuit_eval_opt(
            vt, label + "_mem_cells", /* n_layers = */ clog2(n_memcheck_cells),
            std::vector<Scalar>{claim_row_eval_init, claim_row_eval_audit,
                                claim_col_eval_init, claim_col_eval_audit},
            {});

    std::vector<Scalar> rs_joint;
    Scalar eval_joint;

    std::vector<Scalar> eval_e_row, eval_e_col;
    {
        std::tie(rs_joint, eval_joint, eval_e_row, eval_e_col) =
            verify_e_row_e_col_evals(vt, label + "_e_row_e_col_evals",
                                     rs_mem_ops);
        PC::eval_verify(vt, label + "_e_row_e_col_evals", pp.pp_poly_lookup,
                        c_poly_lookup, rs_joint, eval_joint);
    }

    std::vector<Scalar> eval_row_op_addrs, eval_row_read_ts, eval_col_op_addrs,
        eval_col_read_ts, eval_vals;
    {
        std::tie(rs_joint, eval_joint, eval_row_op_addrs, eval_row_read_ts,
                 eval_col_op_addrs, eval_col_read_ts, eval_vals) =
            verify_memcheck_evals_except_audit(vt, label + "_mc_ops",
                                               rs_mem_ops);
        PC::eval_verify(vt, label + "_mc_ops", pp.pp_poly_mc_ops,
                        c.c_poly_mc_ops, rs_joint, eval_joint);
    }

    Scalar eval_row_audit, eval_col_audit;
    {
        std::tie(rs_joint, eval_joint, eval_row_audit, eval_col_audit) =
            verify_memcheck_evals_audit(vt, label + "_mc_audit", rs_mem_cells);
        PC::eval_verify(vt, label + "_mc_audit", pp.pp_poly_mc_audit_ts,
                        c.c_poly_mc_audit_ts, rs_joint, eval_joint);
    }

    // Verify the hash part
    const auto eq_rs_mem_cells = EqPoly{rs_mem_cells}.evals();
    const auto eq_rs_mem_ops = EqPoly{rs_mem_ops}.evals();
    ScalarAddReducer eval_0_up_to_m{0};
    cilk_for (uint64_t i = 0; i < n_memcheck_cells; i++) {
        eval_0_up_to_m += Scalar{i} * eq_rs_mem_cells[i];
    }
    const Scalar eval_eq_rx_on_rs_mem_cells =
        EqPoly{eq_rx}.evaluate(rs_mem_cells);
    const Scalar eval_eq_ry_on_rs_mem_cells =
        EqPoly{eq_ry}.evaluate(rs_mem_cells);
    const std::vector<Scalar> expected_mem_cells = {
        hash(eval_0_up_to_m, eval_eq_rx_on_rs_mem_cells, Scalar{0}),
        hash(eval_0_up_to_m, eval_eq_rx_on_rs_mem_cells, eval_row_audit),
        hash(eval_0_up_to_m, eval_eq_ry_on_rs_mem_cells, Scalar{0}),
        hash(eval_0_up_to_m, eval_eq_ry_on_rs_mem_cells, eval_col_audit)};
    VERIFIER_EXPECT(claims_mem_cells == expected_mem_cells);

    std::vector<Scalar> expected_mem_ops{};
    expected_mem_ops.reserve(claims_mem_ops.size());
    for (size_t i = 0; i < eval_row_read_ts.size(); i++) {
        expected_mem_ops.emplace_back(
            hash(eval_row_op_addrs[i], eval_e_row[i], eval_row_read_ts[i]));
    }
    for (size_t i = 0; i < eval_row_read_ts.size(); i++) {
        expected_mem_ops.emplace_back(hash(eval_row_op_addrs[i], eval_e_row[i],
                                           eval_row_read_ts[i] + Scalar{1}));
    }
    for (size_t i = 0; i < eval_col_read_ts.size(); i++) {
        expected_mem_ops.emplace_back(
            hash(eval_col_op_addrs[i], eval_e_col[i], eval_col_read_ts[i]));
    }
    for (size_t i = 0; i < eval_col_read_ts.size(); i++) {
        expected_mem_ops.emplace_back(hash(eval_col_op_addrs[i], eval_e_col[i],
                                           eval_col_read_ts[i] + Scalar{1}));
    }
    VERIFIER_EXPECT(claims_mem_ops == expected_mem_ops);
    // Verify the dot product part
    VERIFIER_EXPECT(eval_e_row.size() == eval_e_col.size() &&
                    eval_e_col.size() == eval_vals.size());
    VERIFIER_EXPECT(claims_dotp_mem_ops.size() == eval_e_row.size() * 3);
    std::vector<Scalar> expected_dotp_mem_ops;
    expected_dotp_mem_ops.reserve(eval_e_row.size() * 3);
    for (size_t i = 0; i < eval_e_row.size(); i++) {
        expected_dotp_mem_ops.emplace_back(eval_e_row[i]);
        expected_dotp_mem_ops.emplace_back(eval_e_col[i]);
        expected_dotp_mem_ops.emplace_back(eval_vals[i]);
    }
    VERIFIER_EXPECT(claims_dotp_mem_ops == expected_dotp_mem_ops);
}
