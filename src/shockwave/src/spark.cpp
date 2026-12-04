#include "spark.hpp"

#include <tuple>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/fmt/ranges.h>
#include <spdlog/spdlog.h>

#include "cilk.hpp"
#include "compression.hpp"
#include "field.hpp"
#include "ligero.hpp"
#include "poly.hpp"
#include "poly_commit.hpp"
#include "r1cs.hpp"
#include "timer.hpp"
#include "transcript.hpp"

namespace {

auto evaluate_sparse(const SparseMatPoly &poly,
                     std::span<const Scalar> eq_rx_evals,
                     std::span<const Scalar> eq_ry_evals) -> Scalar {
    Scalar cilk_reducer(zero_scalar, add_scalar) result{0};
    cilk_for (size_t i = 0; i < poly.entries.size(); i++) {
        const auto &entry = poly.entries[i];
        result += eq_rx_evals[entry.row] * eq_ry_evals[entry.col] * entry.val;
    }
    return result;
}

auto evaluate_r1cs(const R1CS &r1cs, std::span<const Scalar> rx,
                   std::span<const Scalar> ry)
    -> std::tuple<Scalar, Scalar, Scalar> {
    EXPECT(1ULL << rx.size() == r1cs.A.n_rows);
    EXPECT(1ULL << ry.size() == r1cs.A.n_cols);

    const std::vector<Scalar> eq_rx_evals = EqPoly{rx}.evals();
    const std::vector<Scalar> eq_ry_evals = EqPoly{ry}.evals();

    Scalar A, B, C;
    cilk_scope {
        A = cilk_spawn evaluate_sparse(r1cs.A, eq_rx_evals, eq_ry_evals);
        B = cilk_spawn evaluate_sparse(r1cs.B, eq_rx_evals, eq_ry_evals);
        C = evaluate_sparse(r1cs.C, eq_rx_evals, eq_ry_evals);
    }
    return {A, B, C};
}

template <typename PVT>
auto merge_evals(PVT &t, const std::string &label,
                 std::span<const Scalar> rs_base, std::vector<Scalar> evals)
    -> std::pair<std::vector<Scalar>, Scalar> {
    static_assert(std::is_same_v<PVT, ProverTranscript> ||
                  std::is_same_v<PVT, VerifierTranscript>);
    const size_t padded_length = next_power_of_two(evals.size());
    evals.resize(padded_length, Scalar::Consts::ZERO);

    std::vector<Scalar> rs_joint;
    rs_joint.resize(clog2(evals.size()));
    if constexpr (std::is_same_v<PVT, ProverTranscript>) {
        auto rng = t.recv_challenge_rng(label + "_r_joint");
        std::generate(rs_joint.begin(), rs_joint.end(),
                      [&]() { return Scalar::random(rng); });
    } else {
        auto rng = t.send_challenge_rng(label + "_r_joint");
        std::generate(rs_joint.begin(), rs_joint.end(),
                      [&]() { return Scalar::random(rng); });
    }
    const auto eval_joint = DensePoly{evals}.evaluate(rs_joint);

    rs_joint.insert(rs_joint.end(), rs_base.begin(), rs_base.end());
    return std::make_pair(rs_joint, eval_joint);
}

template <typename T, typename D, typename... Ts>
void append_vectors_to(D &dest, T first, Ts... rest) {
    dest.insert(dest.end(), first.begin(), first.end());
    if constexpr (sizeof...(rest) > 0) {
        append_vectors_to(dest, rest...);
    }
}

template <typename T, typename... Ts>
auto join_vectors(T first, Ts... rest) -> std::vector<typename T::value_type> {
    std::vector<typename T::value_type> result;
    result.reserve(first.size() + (... + rest.size()));
    append_vectors_to(result, first, rest...);
    return result;
}

template <typename T, typename Compare = std::less<T>>
auto parallel_sort(std::span<T> span, Compare cmp = {}) -> void {
    if (span.size() <= 1) {
        return;
    }
    // Choose pivot as median of first, middle and last elements
    size_t mid = span.size() / 2;
    T pivot = cmp(span[0], span[mid])
                  ? (cmp(span[mid], span[span.size() - 1])
                         ? span[mid]
                         : (cmp(span[0], span[span.size() - 1])
                                ? span[span.size() - 1]
                                : span[0]))
                  : (cmp(span[0], span[span.size() - 1])
                         ? span[0]
                         : (cmp(span[mid], span[span.size() - 1])
                                ? span[span.size() - 1]
                                : span[mid]));

    // Partition around pivot
    size_t i = 0;
    size_t j = span.size() - 1;
    while (i <= j) {
        while (cmp(span[i], pivot)) {
            i++;
        }
        while (cmp(pivot, span[j])) {
            j--;
        }
        if (i <= j) {
            std::swap(span[i], span[j]);
            i++;
            j--;
        }
    }

    // Recursively sort partitions in parallel
    cilk_scope {
        if (j > 0) {
            cilk_spawn parallel_sort(span.subspan(0, j + 1), cmp);
        }
        if (i < span.size()) {
            parallel_sort(span.subspan(i), cmp);
        }
    }
}

} // namespace

#ifdef CUDA_ENABLED
void construct_hash_circuit_batched_cuda(
    HashCircuitBatched &hash_circuit, const HashParams &hash,
    const BatchedMemcheck &mc,       // Memory check time stamps
    const DensePoly &mem,            // Memory cell values at the time
    const std::vector<DensePoly> &e, // (Batched) memory lookups
    cudaStream_t stream = cudaStreamPerThread);
#endif

HashCircuitBatched::HashCircuitBatched(
    const HashParams &hash,
    const BatchedMemcheck &mc,       // Memory check time stamps
    const DensePoly &mem_,           // Memory cell values at the time
    const std::vector<DensePoly> &e) // (Batched) memory lookups
    : init_ts{}, read_ts{}, write_ts{}, audit_ts{} {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        construct_hash_circuit_batched_cuda(*this, hash, mc, mem_, e);
        return;
    }
#endif

    std::span<const Scalar> mem = mem_.evals();
    const size_t n_memcheck_cells = mem.size();
    std::vector<Scalar> init_ts_evals(n_memcheck_cells);
    std::vector<Scalar> audit_ts_evals(n_memcheck_cells);
    const size_t n_memcheck_ops = mc.op_addrs[0].size();
    const size_t batch_size = e.size();
    read_ts.resize(batch_size);
    write_ts.resize(batch_size);
    const auto h = std::make_unique<HashParams>(hash);
    cilk_scope {
        cilk_spawn {
            std::span<Scalar> init_ts_evals_span{init_ts_evals};
            std::span<Scalar> audit_ts_evals_span{audit_ts_evals};
            std::span<const Scalar> mem_span{mem};
            std::span<const uint64_t> audit_ts_span{mc.audit_ts};
            cilk_gpu_for (size_t i = 0; i < n_memcheck_cells; i++) {
                init_ts_evals_span[i] =
                    (*h)(Scalar{i}, mem_span[i], Scalar::Consts::ZERO);
                audit_ts_evals_span[i] =
                    (*h)(Scalar{i}, mem_span[i], Scalar{audit_ts_span[i]});
            }
            init_ts = DensePoly{std::move(init_ts_evals)};
            audit_ts = DensePoly{std::move(audit_ts_evals)};
        }
        cilk_for (size_t b = 0; b < batch_size; b++) {
            std::vector<Scalar> read_ts_evals(n_memcheck_ops);
            std::vector<Scalar> write_ts_evals(n_memcheck_ops);

            std::span<const Scalar> e_evals = e[b].evals();
            std::span<Scalar> read_ts_evals_span{read_ts_evals};
            std::span<Scalar> write_ts_evals_span{write_ts_evals};
            std::span<const uint64_t> op_addrs_span{mc.op_addrs[b]};
            std::span<const uint64_t> read_ts_span{mc.read_ts[b]};
            cilk_gpu_for (size_t i = 0; i < n_memcheck_ops; i++) {
                read_ts_evals_span[i] =
                    (*h)(Scalar{op_addrs_span[i]}, e_evals[i],
                         Scalar{read_ts_span[i]});
                write_ts_evals_span[i] =
                    (*h)(Scalar{op_addrs_span[i]}, e_evals[i],
                         Scalar{read_ts_span[i] + 1});
            }
            read_ts[b] = DensePoly{std::move(read_ts_evals)};
            write_ts[b] = DensePoly{std::move(write_ts_evals)};
        }
    }
}

#ifdef CUDA_ENABLED
void construct_product_circuit_cuda(ProductCircuit &pc, const DensePoly &vals,
                                    cudaStream_t stream = cudaStreamPerThread);
#endif

ProductCircuit::ProductCircuit(const DensePoly &vals) : lhs{}, rhs{} {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        construct_product_circuit_cuda(*this, vals);
        return;
    }
#endif

    EXPECT(is_power_of_two(vals.evals().size()));

    auto half = static_cast<ssize_t>(vals.evals().size()) / 2;
    this->lhs.emplace_back(
        std::vector(vals.evals().begin(), vals.evals().begin() + half));
    this->rhs.emplace_back(
        std::vector(vals.evals().begin() + half, vals.evals().end()));

    std::span<const Scalar> lhs = this->lhs.back().evals(),
                            rhs = this->rhs.back().evals();
    while (lhs.size() > 1) {
        EXPECT(lhs.size() == rhs.size() && is_power_of_two(lhs.size()));
        const size_t half = lhs.size() / 2;
        std::vector<Scalar> new_lhs(half), new_rhs(half);

        std::span<const Scalar> lhs_span{lhs};
        std::span<const Scalar> rhs_span{rhs};
        std::span<Scalar> new_lhs_span{new_lhs};
        std::span<Scalar> new_rhs_span{new_rhs};
        cilk_gpu_for (size_t i = 0; i < half; i++) {
            new_lhs_span[i] = lhs_span[i] * rhs_span[i];
            new_rhs_span[i] = lhs_span[i + half] * rhs_span[i + half];
        }

        this->lhs.emplace_back(std::move(new_lhs));
        this->rhs.emplace_back(std::move(new_rhs));
        lhs = this->lhs.back().evals();
        rhs = this->rhs.back().evals();
    }
}

HashProductCircuitBatched::HashProductCircuitBatched(
    const HashCircuitBatched &hash_vals)
    : init_ts{}, read_ts{}, write_ts{}, audit_ts{} {

    EXPECT(hash_vals.read_ts.size() == hash_vals.write_ts.size());
    const size_t batch_size = hash_vals.read_ts.size();
    this->read_ts.resize(batch_size);
    this->write_ts.resize(batch_size);

    // Rejoice infinite parallelism go brrr
    cilk_scope {
        cilk_spawn { this->init_ts = ProductCircuit{hash_vals.init_ts}; }
        cilk_spawn { this->audit_ts = ProductCircuit{hash_vals.audit_ts}; }
        cilk_spawn {
            cilk_for (size_t i = 0; i < batch_size; i++) {
                this->read_ts[i] = ProductCircuit{hash_vals.read_ts[i]};
            }
        }
        cilk_for (size_t i = 0; i < batch_size; i++) {
            this->write_ts[i] = ProductCircuit{hash_vals.write_ts[i]};
        }
    }
}

MemcheckCircuitBatched::MemcheckCircuitBatched(
    const HashParams &hash,
    const BatchedMemcheck &mc,       // Memory check time stamps
    const DensePoly &mem,            // Memory cell values at the time
    const std::vector<DensePoly> &e) // (Batched) memory lookups
    : hash_vals{hash, mc, mem, e}, hash_prod{hash_vals},
      prod_init_ts{hash_prod.init_ts.evaluate()}, prod_read_ts{},
      prod_write_ts{}, prod_audit_ts{hash_prod.audit_ts.evaluate()} {

    Scalar prod_read_ts_total{1}, prod_write_ts_total{1};
    const size_t batch_size = mc.read_ts.size();
    prod_read_ts.resize(batch_size);
    prod_write_ts.resize(batch_size);
    // This loop is parallel, but ProductCircuit::evaluate() is very cheap
    // (one field mul), so not necessarily worth it.
    for (size_t i = 0; i < batch_size; i++) {
        prod_read_ts[i] = hash_prod.read_ts[i].evaluate();
        prod_read_ts_total *= prod_read_ts[i];
        prod_write_ts[i] = hash_prod.write_ts[i].evaluate();
        prod_write_ts_total *= prod_write_ts[i];
    }
    EXPECT(prod_audit_ts * prod_read_ts_total ==
           prod_init_ts * prod_write_ts_total);
}

#ifdef CUDA_ENABLED
auto evaluate_dot_product_circuit_cuda(
    const DotProductCircuit &dpc, cudaStream_t stream = cudaStreamPerThread)
    -> Scalar;
#endif

auto DotProductCircuit::evaluate() const -> Scalar {
    if (_cached_eval) {
        return *_cached_eval;
    }

#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        Scalar result = evaluate_dot_product_circuit_cuda(*this);
        _cached_eval = result;
        return result;
    }
#endif

    ScalarAddReducer dot_prod{0};
    std::span<const Scalar> e_row_evals = e_row.evals();
    std::span<const Scalar> e_col_evals = e_col.evals();
    std::span<const Scalar> val_evals = val.evals();
    cilk_gpu_for (size_t i = 0; i < e_row_evals.size(); i++) {
        dot_prod += e_row_evals[i] * e_col_evals[i] * val_evals[i];
    }
    _cached_eval = dot_prod;
    return dot_prod;
}

#ifdef CUDA_ENABLED
auto prove_sumcheck_cubic_batched_cuda(
    ProverTranscript &pt, const std::string &label, Scalar claim,
    std::span<DensePoly *> a_par, std::span<DensePoly *> b_par,
    DensePoly &c_par, std::span<DensePoly *> a_seq,
    std::span<DensePoly *> b_seq, std::span<DensePoly *> c_seq,
    std::span<const Scalar> coeffs, cudaStream_t stream = cudaStreamPerThread)
    -> std::vector<Scalar>;
#endif

/**
 * Prove, via sumcheck, the following claim:
 *   claim == (sum_{i=0}^{n_par-1} coeff[i] *
 *             sum_{x in {0,1}^n} a_par[i](x) * b_bar[i](x) * c_par(x))
 *          + (sum_{i=0}^{n_seq-1} coeff[n_par + i] *
 *             sum_{x in {0,1}^n} a_seq[i](x) * b_seq[i](x) * c_seq[i](x))
 * where a_par, b_par, c_par, a_seq, b_seq, c_seq are all n-variate multilinear
 * dense polynomials.
 */
auto prove_sumcheck_cubic_batched(
    ProverTranscript &pt, const std::string &label, Scalar claim,
    std::span<DensePoly *> a_par, std::span<DensePoly *> b_par,
    DensePoly &c_par, std::span<DensePoly *> a_seq,
    std::span<DensePoly *> b_seq, std::span<DensePoly *> c_seq,
    std::span<const Scalar> coeffs) -> std::vector<Scalar> {

#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return prove_sumcheck_cubic_batched_cuda(
            pt, label, claim, a_par, b_par, c_par, a_seq, b_seq, c_seq, coeffs);
    }
#endif

    const size_t n_vars = c_par.n_vars();
    // Sanity check
    EXPECT(a_par.size() == b_par.size());
    EXPECT(a_seq.size() == b_seq.size() && b_seq.size() == c_seq.size());
    for (const auto &ps : std::vector{a_par, b_par, a_seq, b_seq, c_seq}) {
        for (const auto p : ps) {
            EXPECT(p->n_vars() == n_vars);
        }
    }
    EXPECT(coeffs.size() == a_par.size() + a_seq.size());

    const size_t n_par = a_par.size(), n_seq = a_seq.size();

    // The random vector the verifier has given us so far
    std::vector<Scalar> rs;
    for (size_t round = 0; round < n_vars; round++) {
        // Compute the univariate polynomial
        //   p(x_round) = sum_{x in {0,1}^{n_vars-round-1}} f(rs, x_round, x)
        // where f(x) = sum_{i=0}^{n_par-1} coeff[i]
        //                 * a_par[i](x) * b_bar[i](x) * c_par(x)
        //            + sum_{i=0}^{n_seq-1} coeff[n_par + i]
        //                 * a_seq[i](x) * b_seq[i](x) * c_seq[i](x)

        ScalarAddReducer p0{0}, p2{0}, p3{0};
        cilk_for (size_t i = 0; i < n_par + n_seq; i++) {
            // Obtain dense representations of the polynomials
            const std::span<const Scalar> a =
                (i < n_par ? a_par[i] : a_seq[i - n_par])->evals();
            const std::span<const Scalar> b =
                (i < n_par ? b_par[i] : b_seq[i - n_par])->evals();
            const std::span<const Scalar> c =
                (i < n_par ? &c_par : c_seq[i - n_par])->evals();

            const size_t half = a.size() / 2;

            // Now compute
            //   sum_{x in {0,1}^{n_vars-round-1}}
            //       a(rs, x_round, x) * b(rs, x_round, x) * c(rs, x_round, x)
            // Let's zoom in on a as an example. Induction hypothesis: the array
            // a here stores the dense representation of a(rs, x_, x) as a
            // (n_vars-round)-degree polynomial. In other words, a is a
            // 2^(n_vars-round)-long array storing a(rs, x_, x) for x_||x in
            // {0,1}^{n_vars-round}. By MLE construction,
            //     a(rs, x_, x) = (1-x_)*a(rs, 0, x) + x_*a(rs, 1, x).
            // where a(rs, 0, x) is the first half of the vector, while a(rs, 1,
            // x) is the second half.
            ScalarAddReducer lp0{0}, lp2{0}, lp3{0};
            cilk_gpu_for (size_t j = 0; j < half; j++) {
                lp0 += a[j] * b[j] * c[j]; // x_round = 0
                const Scalar a2 = a[j + half] + a[j + half] - a[j],
                             b2 = b[j + half] + b[j + half] - b[j],
                             c2 = c[j + half] + c[j + half] - c[j];
                lp2 += a2 * b2 * c2; // x_round = 2
                const Scalar a3 = a2 + a[j + half] - a[j],
                             b3 = b2 + b[j + half] - b[j],
                             c3 = c2 + c[j + half] - c[j];
                lp3 += a3 * b3 * c3; // x_round = 3
            }

            p0 += coeffs[i] * lp0;
            p2 += coeffs[i] * lp2;
            p3 += coeffs[i] * lp3;
        }
        const Scalar p1 = claim - p0; // This follows by algebra

        spdlog::debug("sumcheck round {}: p0 = {}, p1 = {}, p2 = {}, p3 = {}",
                      round, *&p0, *&p1, *&p2, *&p3);

        pt.send_commit(
            fmt::format("{}_sumcheck_round_{}_p", label, round),
            Scalar::serialize_span(std::vector<Scalar>{p0, p1, p2, p3}));
        auto rng = pt.recv_challenge_rng(
            fmt::format("{}_sumcheck_round_{}", label, round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);

        const auto r_ = std::make_unique<const Scalar>(r);
        cilk_scope {
            cilk_spawn { c_par.bound_top_var(*r_); }
            cilk_spawn {
                cilk_for (size_t i = 0; i < n_par; i++) {
                    cilk_scope {
                        cilk_spawn { a_par[i]->bound_top_var(*r_); }
                        b_par[i]->bound_top_var(*r_);
                    }
                }
            }
            cilk_for (size_t i = 0; i < n_seq; i++) {
                cilk_scope {
                    cilk_spawn { a_seq[i]->bound_top_var(*r_); }
                    cilk_spawn { b_seq[i]->bound_top_var(*r_); }
                    c_seq[i]->bound_top_var(*r_);
                }
            }
        }
        sync_current_stream();
        claim = cubic_interpolate(p0, p1, p2, p3, r);
    }
    // for (size_t i = 0; i < n_par; i++) {
    //     prefetch_to_host(a_par[i]->evals()[0]);
    //     prefetch_to_host(b_par[i]->evals()[0]);
    // }
    // prefetch_to_host(c_par.evals()[0]);
    // for (size_t i = 0; i < n_seq; i++) {
    //     prefetch_to_host(a_seq[i]->evals()[0]);
    //     prefetch_to_host(b_seq[i]->evals()[0]);
    //     prefetch_to_host(c_seq[i]->evals()[0]);
    // }
    return rs;
}

void DensePoly::bound_top_var(const Scalar &r) {
    EXPECT(_n_vars > 0);
    const size_t half = _evals.size() / 2;
    std::span<Scalar> evals_span{_evals};
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < half; i++) {
        evals_span[i] += r * (evals_span[i + half] - evals_span[i]);
    }
    _evals.resize(half);
    _n_vars--;
}

auto verify_sumcheck_cubic_batched(VerifierTranscript &vt,
                                   const std::string &label, size_t n_vars,
                                   const Scalar &claim)
    -> std::pair<std::vector<Scalar>, Scalar> {
    std::vector<Scalar> rs;
    Scalar current_claim = claim;

    for (size_t round = 0; round < n_vars; round++) {
        const std::vector<Scalar> p = Scalar::deserialize_span(vt.recv_commit(
            fmt::format("{}_sumcheck_round_{}_p", label, round)));
        VERIFIER_EXPECT(p[0] + p[1] == current_claim);
        auto rng = vt.send_challenge_rng(
            fmt::format("{}_sumcheck_round_{}", label, round));
        const Scalar r = Scalar::random(rng);
        rs.emplace_back(r);
        current_claim = cubic_interpolate(p[0], p[1], p[2], p[3], r);
    }

    return std::make_pair(rs, current_claim);
}

auto prove_circuit_eval_opt(ProverTranscript &pt, const std::string &label,
                            std::vector<ProductCircuit *> prods,
                            std::span<DotProductCircuit> dot_prods)
    -> std::vector<Scalar> {
    NamedRegionTimer timer("prove_circuit_eval_opt");
    // Now prove all circuits with Hyrax. We now have at hand a bunch of product
    // tree circuits, each computing the product of n_memcheck_ops elements, and
    // a bunch of dot product circuits, each computing a ternary dot product of
    // three n_memcheck_ops/2-sized vectors.

    // Refer to the Hyrax paper for the details. But here's a high-level
    // depiction of the idea.
    // Let layer -k be the kth layer from the top (1-indexed), we have
    //     output = lhs[-1][0] * rhs[-1][0]
    // We can see that lhs and rhs at layer -k should each have 2^{k-1}
    // elements. Define the following function P_k(x_0, x_{1,...,k-1}) on the
    // boolean hypercube {0,1}^k:
    //     P_k(x_{0,...,k-1}) = lhs[-k][(x_1...x_{k-1})_2] if x_0 = 0
    //                     or = rhs[-k][(x_1...x_{k-1})_2] if x_0 = 1
    // One can easily construct an MLE of P that is defined over F^k as shown
    // below. Observe that the following holds under the boolean hypercube:
    //     P_k(x_{0,...,k-1})
    //         = lhs[-k][(x_0...x_{k-1})_2] * rhs[-k][(x_0...x_{k-1})_2]
    //         = P_{k+1}(0,x_{0,...,k-1}) * P_{k+1}(1,x_{0,...,k-1})
    // We adopt the standard eq-technique to construct an MLE:
    //     P_k(x_{0,...,k-1})
    //         = sum_{y in {0,1}^k} eq(x,y) * P_{k+1}(0,y) * P_{k+1}(1,y)
    // (note that the initial claim, output, can be written as P_0())
    // With sumcheck, we can reduce a claim about P_k(x) to a
    // claim about eq(x,r) * P_{k+1}(0,r) * P_{k+1}(1,r) for some r in F^k.

    EXPECT(!prods.empty());
    const auto n_layers = static_cast<ssize_t>(prods[0]->n_layers());
    for (size_t i = 1; i < prods.size(); i++) {
        // Ensure all product circuits have the same number of layers, which is
        // necessary for them to be batched.
        EXPECT(prods[i]->n_layers() == n_layers);
    }

    std::vector<Scalar> rs;
    std::vector<Scalar> claims;
    std::transform(prods.begin(), prods.end(), std::back_inserter(claims),
                   [](ProductCircuit *prod) { return prod->evaluate(); });
    for (ssize_t layer = n_layers - 1; layer >= 0; layer--) {
        DensePoly prod_c{EqPoly{rs}.evals()};
        std::vector<DensePoly *> prod_a(prods.size()), prod_b(prods.size());
        for (size_t i = 0; i < prods.size(); i++) {
            prod_a[i] = &prods[i]->lhs[layer];
            prod_b[i] = &prods[i]->rhs[layer];
        }
        const size_t dot_size = layer == 0 ? dot_prods.size() : 0;
        std::vector<DensePoly *> dot_a(dot_size), dot_b(dot_size),
            dot_c(dot_size);
        if (dot_size > 0) {
            const size_t claim_base = claims.size();
            claims.resize(claim_base + dot_size);
            cilk_for (size_t i = 0; i < dot_size; i++) {
                claims[claim_base + i] = dot_prods[i].evaluate();
                dot_a[i] = &dot_prods[i].e_row;
                dot_b[i] = &dot_prods[i].e_col;
                dot_c[i] = &dot_prods[i].val;
            }
        }
        const std::string layer_label =
            fmt::format("{}_layer_{}", label, layer);
        auto rng = pt.recv_challenge_rng(layer_label);
        std::vector<Scalar> coeffs;
        Scalar claim = Scalar::Consts::ZERO;
        for (auto sub_claim : claims) {
            coeffs.emplace_back(Scalar::random(rng));
            claim += coeffs.back() * sub_claim;
        }
        rs =
            prove_sumcheck_cubic_batched(pt, layer_label, claim, prod_a, prod_b,
                                         prod_c, dot_a, dot_b, dot_c, coeffs);
        std::vector<Scalar> reduced_claims_lhs, reduced_claims_rhs;
        for (auto &prod : prods) {
            EXPECT(prod->lhs[layer].n_vars() == 0);
            EXPECT(prod->rhs[layer].n_vars() == 0);
            reduced_claims_lhs.emplace_back(prod->lhs[layer].evals()[0]);
            reduced_claims_rhs.emplace_back(prod->rhs[layer].evals()[0]);
        }
        pt.send_commit(layer_label + "_claim_prod_left",
                       Scalar::serialize_span(reduced_claims_lhs));
        pt.send_commit(layer_label + "_claim_prod_right",
                       Scalar::serialize_span(reduced_claims_rhs));
        if (layer == 0 && !dot_prods.empty()) {
            std::vector<Scalar> reduced_claim_e_row, reduced_claim_e_col,
                reduced_claim_val;
            for (auto &dot_prod : dot_prods) {
                EXPECT(dot_prod.e_row.n_vars() == 0);
                EXPECT(dot_prod.e_col.n_vars() == 0);
                EXPECT(dot_prod.val.n_vars() == 0);
                reduced_claim_e_row.emplace_back(dot_prod.e_row.evals()[0]);
                reduced_claim_e_col.emplace_back(dot_prod.e_col.evals()[0]);
                reduced_claim_val.emplace_back(dot_prod.val.evals()[0]);
            }
            pt.send_commit(layer_label + "_claim_dot_e_row",
                           Scalar::serialize_span(reduced_claim_e_row));
            pt.send_commit(layer_label + "_claim_dot_e_col",
                           Scalar::serialize_span(reduced_claim_e_col));
            pt.send_commit(layer_label + "_claim_dot_val",
                           Scalar::serialize_span(reduced_claim_val));
        }
        rng = pt.recv_challenge_rng(layer_label + "_final");
        const Scalar r = Scalar::random(rng);
        rs.insert(rs.begin(), r);
        for (size_t i = 0; i < prods.size(); i++) {
            claims[i] = reduced_claims_lhs[i] +
                        r * (reduced_claims_rhs[i] - reduced_claims_lhs[i]);
        }
    }
    return rs;
}

namespace {
void lookup(std::span<const Scalar> lookup, std::span<const uint64_t> index,
            std::span<Scalar> output) {
    cilk_gpu_for (size_t i = 0; i < index.size(); i++) {
        output[i] = lookup[index[i]];
    }
    // struct IndexValue {
    //     size_t index;
    //     uint64_t value;
    // };
    // std::vector<IndexValue> index_values;
    // index_values.resize(index.size());
    // cilk_for (size_t i = 0; i < index.size(); i++) {
    //     index_values[i] = IndexValue{.index = i, .value = index[i]};
    // }
    // parallel_sort(
    //     std::span{index_values.begin(), index_values.end()},
    //     [](const auto &a, const auto &b) { return a.value < b.value; });

    // cilk_for (size_t i = 0; i < index.size(); i++) {
    //     output[index_values[i].index] = lookup[index_values[i].value];
    // }

    // cilk_for (size_t i = 0; i < index.size(); i++) {
    //     index_values[i].value =
    //         static_cast<uint64_t>(lookup[index_values[i].value]);
    // }
    // parallel_sort(
    //     std::span{index_values.begin(), index_values.end()},
    //     [](const auto &a, const auto &b) { return a.index < b.index; });
    // cilk_for (size_t i = 0; i < index.size(); i++) {
    //     output[i] = Scalar{index_values[i].value};
    // }
}
} // namespace

auto fill_poly_lookup(std::span<const std::vector<uint64_t>> op_addrs,
                      const DensePoly &eq_r_evals, size_t n_memcheck_ops,
                      std::span<Scalar> poly_lookup) -> std::vector<DensePoly> {

    std::vector<DensePoly> es(op_addrs.size());

    cilk_for (size_t i = 0; i < op_addrs.size(); i++) {
        const auto &op_addr = op_addrs[i];
        EXPECT(op_addr.size() == n_memcheck_ops);
        std::vector<Scalar> es_vec(op_addr.size());
        lookup(eq_r_evals.evals(), op_addr, es_vec);
        cilk_gpu_for (size_t j = 0; j < op_addr.size(); j++) {
            poly_lookup[i * n_memcheck_ops + j] = es_vec[j];
        }
        es[i] = DensePoly{std::move(es_vec)};
    }

    return es;
}

#ifdef CUDA_ENABLED

auto build_poly_lookup_cuda(std::span<const std::vector<uint64_t>> row_op_addrs,
                            std::span<const std::vector<uint64_t>> col_op_addrs,
                            const DensePoly &eq_rx_evals,
                            const DensePoly &eq_ry_evals, size_t n_memcheck_ops,
                            size_t batch_size,
                            cudaStream_t stream = cudaStreamPerThread)
    -> std::tuple<DensePoly, std::vector<DensePoly>, std::vector<DensePoly>>;
#endif

auto build_poly_lookup(std::span<const std::vector<uint64_t>> row_op_addrs,
                       std::span<const std::vector<uint64_t>> col_op_addrs,
                       const DensePoly &eq_rx_evals,
                       const DensePoly &eq_ry_evals, size_t n_memcheck_ops,
                       size_t batch_size)
    -> std::tuple<DensePoly, std::vector<DensePoly>, std::vector<DensePoly>> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return build_poly_lookup_cuda(row_op_addrs, col_op_addrs, eq_rx_evals,
                                      eq_ry_evals, n_memcheck_ops, batch_size);
    }
#endif

    NamedRegionTimer timer{"spark_build_poly_lookup"};
    const size_t n_merged_terms = 2 * batch_size * n_memcheck_ops;
    std::vector<Scalar> poly_lookup(next_power_of_two(n_merged_terms),
                                    Scalar::Consts::ZERO);
    std::span<Scalar> poly_lookup_span =
        std::span<Scalar>(poly_lookup.data(), poly_lookup.size());
    std::vector<DensePoly> e_rows = fill_poly_lookup(
        row_op_addrs, eq_rx_evals, n_memcheck_ops, poly_lookup_span);
    std::vector<DensePoly> e_cols =
        fill_poly_lookup(col_op_addrs, eq_ry_evals, n_memcheck_ops,
                         poly_lookup_span.subspan(n_memcheck_ops * batch_size));
    return {DensePoly{std::move(poly_lookup)}, std::move(e_rows),
            std::move(e_cols)};
}

#ifdef CUDA_ENABLED
void build_dot_product_circuit_cuda(
    std::vector<DotProductCircuit> &dot_prods,
    std::span<const DensePoly> e_rows, std::span<const DensePoly> e_cols,
    std::span<const std::vector<Scalar>> mc_vals, std::span<const Scalar> v,
    size_t n_memcheck_ops, cudaStream_t stream = cudaStreamPerThread);
#endif

void build_dot_product_circuit(std::vector<DotProductCircuit> &dot_prods,
                               std::span<const DensePoly> e_rows,
                               std::span<const DensePoly> e_cols,
                               std::span<const std::vector<Scalar>> mc_vals,
                               std::span<const Scalar> v,
                               size_t n_memcheck_ops) {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        build_dot_product_circuit_cuda(dot_prods, e_rows, e_cols, mc_vals, v,
                                       n_memcheck_ops);
        return;
    }
#endif

    const size_t batch_size = e_rows.size();

    dot_prods.resize(batch_size * 2);
    cilk_for (size_t i = 0; i < batch_size; i++) {
        const std::span<const Scalar> e_row = e_rows[i].evals();
        const std::span<const Scalar> e_col = e_cols[i].evals();
        const std::span<const Scalar> val = mc_vals[i];
        // Recall: |e_row| = |e_col| = n_memcheck_ops
        EXPECT(e_row.size() == n_memcheck_ops &&
               e_col.size() == n_memcheck_ops && val.size() == n_memcheck_ops);
        // We build two dot product circuits for each half of the sparse
        // polynomial evaluation in the batch so the size of each half
        // matches the first layer of the product tree (n_memcheck_ops/2
        // mult gates to fold the input vector in half). This, in turn,
        // enables us to batch the proof of the dot product circuits with
        // the proof of memory checking circuits. This is explained in more
        // detail below.
        DotProductCircuit &l = dot_prods[2 * i], &r = dot_prods[2 * i + 1];
        const ssize_t half = n_memcheck_ops / 2;
        // TODO: these are parallelizable memcpys. When parallelism sucks,
        // see if parallelizing this helps.
        l.e_col = DensePoly{e_col.subspan(0, half)};
        l.e_row = DensePoly{e_row.subspan(0, half)};
        l.val = DensePoly{val.subspan(0, half)};
        r.e_row = DensePoly{e_row.subspan(half)};
        r.e_col = DensePoly{e_col.subspan(half)};
        r.val = DensePoly{val.subspan(half)};

        EXPECT(l.evaluate() + r.evaluate() == v[i]);
    }
}

#ifdef CUDA_ENABLED
auto prove_e_row_e_col_evals_cuda(ProverTranscript &pt,
                                  const std::string &label,
                                  std::span<const DensePoly> e_rows,
                                  std::span<const DensePoly> e_cols,
                                  std::span<const Scalar> rs_mem_ops,
                                  cudaStream_t stream = cudaStreamPerThread)
    -> std::vector<Scalar>;
#endif

auto prove_e_row_e_col_evals(ProverTranscript &pt, const std::string &label,
                             std::span<const DensePoly> e_rows,
                             std::span<const DensePoly> e_cols,
                             std::span<const Scalar> rs_mem_ops)
    -> std::pair<std::vector<Scalar>, Scalar> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        NamedRegionTimer timer{"spark_prove_e_row_e_col_evals_cuda"};
        const auto eval_e_row_e_col =
            prove_e_row_e_col_evals_cuda(pt, label, e_rows, e_cols, rs_mem_ops);
        return merge_evals(pt, label, rs_mem_ops, eval_e_row_e_col);
    }
#endif

    NamedRegionTimer timer("spark_prove_e_row_e_col_evals");

    const std::vector<Scalar> eq_rs_mem_ops_evals = EqPoly{rs_mem_ops}.evals();
    const auto eval_vecs = [&](std::span<const DensePoly> &vecs) {
        std::vector<Scalar> eval_vecs;
        eval_vecs.resize(vecs.size());
        cilk_for (size_t i = 0; i < vecs.size(); i++) {
            ScalarAddReducer result{0};
            std::span<const Scalar> e_evals = vecs[i].evals();
            std::span<const Scalar> eq_rs_mem_ops_evals_span{
                eq_rs_mem_ops_evals};
            cilk_gpu_for (size_t j = 0; j < e_evals.size(); j++) {
                result += eq_rs_mem_ops_evals_span[j] * e_evals[j];
            }
            eval_vecs[i] = result;
        }
        return eval_vecs;
    };

    std::vector<Scalar> eval_e_row, eval_e_col;

    cilk_scope {
        cilk_spawn { eval_e_row = eval_vecs(e_rows); }
        eval_e_col = eval_vecs(e_cols);
    }

    pt.send_commit(label + "_eval_e_row", Scalar::serialize_span(eval_e_row));
    pt.send_commit(label + "_eval_e_col", Scalar::serialize_span(eval_e_col));

    return merge_evals(pt, label, rs_mem_ops,
                       join_vectors(eval_e_row, eval_e_col));
}

#ifdef CUDA_ENABLED

auto prove_memcheck_evals_except_audit_cuda(
    ProverTranscript &pt, const std::string &label,
    const BatchedMemcheck &mc_row, const BatchedMemcheck &mc_col,
    std::span<const std::vector<Scalar>> mc_vals,
    std::span<const Scalar> rs_mem_ops,
    cudaStream_t stream = cudaStreamPerThread) -> std::vector<Scalar>;
#endif

auto prove_memcheck_evals_except_audit(
    ProverTranscript &pt, const std::string &label,
    const BatchedMemcheck &mc_row, const BatchedMemcheck &mc_col,
    std::span<const std::vector<Scalar>> mc_vals,
    std::span<const Scalar> rs_mem_ops)
    -> std::pair<std::vector<Scalar>, Scalar> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        NamedRegionTimer timer{"spark_prove_memcheck_evals_except_audit_cuda"};
        const auto eval_merged = prove_memcheck_evals_except_audit_cuda(
            pt, label, mc_row, mc_col, mc_vals, rs_mem_ops);
        return merge_evals(pt, label, rs_mem_ops, eval_merged);
    }
#endif

    NamedRegionTimer timer("spark_prove_memcheck_evals_except_audit");

    const std::vector<Scalar> eq_rs_mem_ops_evals = EqPoly{rs_mem_ops}.evals();

    const auto eval_u64_vecs_at_rs_mem_ops =
        [&](std::span<const std::vector<uint64_t>> p) {
            std::vector<Scalar> eval_at_rs_mem_ops;
            eval_at_rs_mem_ops.resize(p.size());
            cilk_for (size_t i = 0; i < p.size(); i++) {
                ScalarAddReducer result{0};
                std::span<const Scalar> eq_rs_mem_ops_evals_span{
                    eq_rs_mem_ops_evals};
                std::span<const uint64_t> p_span{p[i]};
                cilk_gpu_for (size_t j = 0; j < p[i].size(); j++) {
                    result += eq_rs_mem_ops_evals_span[j] * Scalar{p_span[j]};
                }
                eval_at_rs_mem_ops[i] = result;
            }
            return eval_at_rs_mem_ops;
        };

    std::vector<Scalar> eval_row_op_addrs, eval_row_read_ts, eval_col_op_addrs,
        eval_col_read_ts, eval_vals;

    cilk_scope {
        cilk_spawn {
            eval_row_op_addrs = eval_u64_vecs_at_rs_mem_ops(mc_row.op_addrs);
        }
        cilk_spawn {
            eval_row_read_ts = eval_u64_vecs_at_rs_mem_ops(mc_row.read_ts);
        }
        cilk_spawn {
            eval_col_op_addrs = eval_u64_vecs_at_rs_mem_ops(mc_col.op_addrs);
        }
        cilk_spawn {
            eval_col_read_ts = eval_u64_vecs_at_rs_mem_ops(mc_col.read_ts);
        }
        {
            eval_vals.resize(mc_vals.size());
            cilk_for (size_t i = 0; i < mc_vals.size(); i++) {
                ScalarAddReducer result{0};
                std::span<const Scalar> eq_rs_mem_ops_evals_span{
                    eq_rs_mem_ops_evals};
                std::span<const Scalar> mc_vals_span{mc_vals[i]};
                cilk_gpu_for (size_t j = 0; j < mc_vals[i].size(); j++) {
                    result += eq_rs_mem_ops_evals_span[j] * mc_vals_span[j];
                }
                eval_vals[i] = result;
            }
        }
    }

    pt.send_commit(label + "_eval_row_op_addrs",
                   Scalar::serialize_span(eval_row_op_addrs));
    pt.send_commit(label + "_eval_row_read_ts",
                   Scalar::serialize_span(eval_row_read_ts));
    pt.send_commit(label + "_eval_col_op_addrs",
                   Scalar::serialize_span(eval_col_op_addrs));
    pt.send_commit(label + "_eval_col_read_ts",
                   Scalar::serialize_span(eval_col_read_ts));

    pt.send_commit(label + "_eval_vals", Scalar::serialize_span(eval_vals));

    const auto eval_merged =
        join_vectors(eval_row_op_addrs, eval_row_read_ts, eval_col_op_addrs,
                     eval_col_read_ts, eval_vals);
    return merge_evals(pt, label, rs_mem_ops, eval_merged);
}

#ifdef CUDA_ENABLED
auto prove_memcheck_evals_audit_cuda(ProverTranscript &pt,
                                     const std::string &label,
                                     const BatchedMemcheck &mc_row,
                                     const BatchedMemcheck &mc_col,
                                     std::span<const Scalar> rs_mem_cells,
                                     cudaStream_t stream = cudaStreamPerThread)
    -> std::vector<Scalar>;
#endif

auto prove_memcheck_evals_audit(ProverTranscript &pt, const std::string &label,
                                const BatchedMemcheck &mc_row,
                                const BatchedMemcheck &mc_col,
                                std::span<const Scalar> rs_mem_cells)
    -> std::pair<std::vector<Scalar>, Scalar> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        NamedRegionTimer timer{"spark_prove_memcheck_evals_audit_cuda"};
        const auto eval_merged = prove_memcheck_evals_audit_cuda(
            pt, label, mc_row, mc_col, rs_mem_cells);
        return merge_evals(pt, label, rs_mem_cells, eval_merged);
    }
#endif

    NamedRegionTimer timer("spark_prove_memcheck_evals_audit");

    const std::vector<Scalar> eq_rs_mem_cells_evals =
        EqPoly{rs_mem_cells}.evals();

    Scalar eval_row_audit = Scalar::Consts::ZERO;
    Scalar eval_col_audit = Scalar::Consts::ZERO;
    const auto eval_at_rs_mem_cells = [&](const std::vector<uint64_t> &p) {
        ScalarAddReducer result{0};
        std::span<const Scalar> eq_rs_mem_cells_evals_span{
            eq_rs_mem_cells_evals};
        std::span<const uint64_t> p_span{p};
        cilk_gpu_for (size_t i = 0; i < p.size(); i++) {
            result += eq_rs_mem_cells_evals_span[i] * Scalar{p_span[i]};
        }
        return result;
    };
    cilk_scope {
        cilk_spawn { eval_row_audit = eval_at_rs_mem_cells(mc_row.audit_ts); }
        eval_col_audit = eval_at_rs_mem_cells(mc_col.audit_ts);
    }

    pt.send_commit(label + "_eval_row_audit", eval_row_audit.serialize());
    pt.send_commit(label + "_eval_col_audit", eval_col_audit.serialize());

    return merge_evals(pt, label, rs_mem_cells,
                       std::vector<Scalar>{eval_row_audit, eval_col_audit});
}

auto verify_circuit_eval_opt(VerifierTranscript &vt, const std::string &label,
                             size_t n_layers,
                             std::span<const Scalar> prod_claims,
                             std::span<const Scalar> dot_claims)
    -> std::tuple<std::vector<Scalar>, std::vector<Scalar>,
                  std::vector<Scalar>> {
    std::vector<Scalar> rs;
    std::vector<Scalar> claims{prod_claims.begin(), prod_claims.end()};
    std::vector<Scalar> claims_dotp;

    for (ssize_t layer = static_cast<ssize_t>(n_layers) - 1; layer >= 0;
         layer--) {
        if (layer == 0 && !dot_claims.empty()) {
            claims.reserve(claims.size() + dot_claims.size());
            claims.insert(claims.end(), dot_claims.begin(), dot_claims.end());
        }
        const std::string layer_label =
            fmt::format("{}_layer_{}", label, layer);
        auto rng = vt.send_challenge_rng(layer_label);
        std::vector<Scalar> coeffs;
        Scalar claim = Scalar::Consts::ZERO;
        for (auto sub_claim : claims) {
            coeffs.emplace_back(Scalar::random(rng));
            claim += coeffs.back() * sub_claim;
        }
        Scalar reduced_claim;

        EqPoly eq_poly{rs};
        std::tie(rs, reduced_claim) = verify_sumcheck_cubic_batched(
            vt, layer_label, eq_poly.n_vars(), claim);
        VERIFIER_EXPECT(eq_poly.n_vars() == rs.size());
        const Scalar eq_value = eq_poly.evaluate(rs);

        const std::vector<Scalar> reduced_claim_lhs = Scalar::deserialize_span(
            vt.recv_commit(fmt::format("{}_claim_prod_left", layer_label)));
        const std::vector<Scalar> reduced_claim_rhs = Scalar::deserialize_span(
            vt.recv_commit(fmt::format("{}_claim_prod_right", layer_label)));
        Scalar expected_reduced_claim = Scalar::Consts::ZERO;

        VERIFIER_EXPECT(reduced_claim_lhs.size() == prod_claims.size());
        VERIFIER_EXPECT(reduced_claim_rhs.size() == prod_claims.size());

        for (size_t i = 0; i < prod_claims.size(); i++) {
            expected_reduced_claim += coeffs[i] * eq_value *
                                      reduced_claim_lhs[i] *
                                      reduced_claim_rhs[i];
        }
        std::vector<Scalar> reduced_claim_e_row;
        std::vector<Scalar> reduced_claim_e_col;
        std::vector<Scalar> reduced_claim_val;
        if (layer == 0 && !dot_claims.empty()) {
            reduced_claim_e_row = Scalar::deserialize_span(
                vt.recv_commit(fmt::format("{}_claim_dot_e_row", layer_label)));
            reduced_claim_e_col = Scalar::deserialize_span(
                vt.recv_commit(fmt::format("{}_claim_dot_e_col", layer_label)));
            reduced_claim_val = Scalar::deserialize_span(
                vt.recv_commit(fmt::format("{}_claim_dot_val", layer_label)));
            VERIFIER_EXPECT(reduced_claim_e_row.size() == dot_claims.size());
            VERIFIER_EXPECT(reduced_claim_e_col.size() == dot_claims.size());
            VERIFIER_EXPECT(reduced_claim_val.size() == dot_claims.size());
            for (size_t i = 0; i < dot_claims.size(); i++) {
                expected_reduced_claim +=
                    coeffs[prod_claims.size() + i] * reduced_claim_e_row[i] *
                    reduced_claim_e_col[i] * reduced_claim_val[i];
            }
        }
        VERIFIER_EXPECT(expected_reduced_claim == reduced_claim);

        rng = vt.send_challenge_rng(layer_label + "_final");
        const Scalar r = Scalar::random(rng);
        rs.insert(rs.begin(), r);
        for (size_t i = 0; i < prod_claims.size(); i++) {
            claims[i] = reduced_claim_lhs[i] +
                        r * (reduced_claim_rhs[i] - reduced_claim_lhs[i]);
        }
        if (layer == 0 && !dot_claims.empty()) {
            claims_dotp.reserve(dot_claims.size() / 2 * 3);
            for (size_t i = 0; i < dot_claims.size() / 2; i++) {
                claims_dotp.emplace_back(reduced_claim_e_row[2 * i] +
                                         r * (reduced_claim_e_row[2 * i + 1] -
                                              reduced_claim_e_row[2 * i]));
                claims_dotp.emplace_back(reduced_claim_e_col[2 * i] +
                                         r * (reduced_claim_e_col[2 * i + 1] -
                                              reduced_claim_e_col[2 * i]));
                claims_dotp.emplace_back(reduced_claim_val[2 * i] +
                                         r * (reduced_claim_val[2 * i + 1] -
                                              reduced_claim_val[2 * i]));
            }
        }
    }
    claims.resize(prod_claims.size());
    return std::make_tuple(rs, claims, claims_dotp);
}

auto verify_e_row_e_col_evals(VerifierTranscript &vt, const std::string &label,
                              std::span<const Scalar> rs_mem_ops)
    -> std::tuple<std::vector<Scalar>, Scalar, std::vector<Scalar>,
                  std::vector<Scalar>> {
    const std::vector<Scalar> eval_e_row = Scalar::deserialize_span(
        vt.recv_commit(fmt::format("{}_eval_e_row", label)));
    const std::vector<Scalar> eval_e_col = Scalar::deserialize_span(
        vt.recv_commit(fmt::format("{}_eval_e_col", label)));
    VERIFIER_EXPECT(eval_e_row.size() == eval_e_col.size());

    const auto [rs_joint, eval_joint] = merge_evals(
        vt, label, rs_mem_ops, join_vectors(eval_e_row, eval_e_col));
    return std::make_tuple(rs_joint, eval_joint, eval_e_row, eval_e_col);
}

auto verify_memcheck_evals_except_audit(VerifierTranscript &vt,
                                        const std::string &label,
                                        std::span<const Scalar> rs_mem_ops)
    -> std::tuple<std::vector<Scalar>, Scalar, //
                  std::vector<Scalar>, std::vector<Scalar>, std::vector<Scalar>,
                  std::vector<Scalar>, std::vector<Scalar>> {
    const std::vector<Scalar> eval_row_op_addrs = Scalar::deserialize_span(
        vt.recv_commit(fmt::format("{}_eval_row_op_addrs", label)));
    const std::vector<Scalar> eval_row_read_ts = Scalar::deserialize_span(
        vt.recv_commit(fmt::format("{}_eval_row_read_ts", label)));
    const std::vector<Scalar> eval_col_op_addrs = Scalar::deserialize_span(
        vt.recv_commit(fmt::format("{}_eval_col_op_addrs", label)));
    const std::vector<Scalar> eval_col_read_ts = Scalar::deserialize_span(
        vt.recv_commit(fmt::format("{}_eval_col_read_ts", label)));
    const std::vector<Scalar> eval_vals = Scalar::deserialize_span(
        vt.recv_commit(fmt::format("{}_eval_vals", label)));
    const auto [rs_joint, eval_joint] = merge_evals(
        vt, label, rs_mem_ops,
        join_vectors(eval_row_op_addrs, eval_row_read_ts, eval_col_op_addrs,
                     eval_col_read_ts, eval_vals));
    return std::make_tuple(rs_joint, eval_joint, eval_row_op_addrs,
                           eval_row_read_ts, eval_col_op_addrs,
                           eval_col_read_ts, eval_vals);
}

auto verify_memcheck_evals_audit(VerifierTranscript &vt,
                                 const std::string &label,
                                 std::span<const Scalar> rs_mem_cells)
    -> std::tuple<std::vector<Scalar>, Scalar, Scalar, Scalar> {
    const Scalar eval_row_audit = Scalar::deserialize(
        vt.recv_commit(fmt::format("{}_eval_row_audit", label)));
    const Scalar eval_col_audit = Scalar::deserialize(
        vt.recv_commit(fmt::format("{}_eval_col_audit", label)));
    const auto [rs_joint, eval_joint] =
        merge_evals(vt, label, rs_mem_cells,
                    std::vector<Scalar>{eval_row_audit, eval_col_audit});
    return std::make_tuple(rs_joint, eval_joint, eval_row_audit,
                           eval_col_audit);
}

// NOLINTBEGIN(*-avoid-magic-numbers)

// Test sumcheck in isolation
TEST_CASE("Hyrax", "[hyrax]") {}

TEST_CASE("Spark commit", "[spark]") {
    using S = Spark<NaivePolyCommitScheme, 3>;
    const uint32_t N =
        std::getenv("SPARK_N") ? std::stoul(std::getenv("SPARK_N")) : 20;
    const auto [r1cs, witness] = R1CS::synthesize(1 << N, 1 << N, 10);
    ProverTranscript pt{"spark test"};

    const auto pp = S::setup();
    const auto [c, s] = S::commit(pt, "", pp, r1cs.A, r1cs.B, r1cs.C);
}

TEST_CASE("Spark eval proof", "[spark]") {
    using P = Ligero<1, 2>;
    using S = Spark<P, 3>;

    const uint32_t N =
        std::getenv("SPARK_N") ? std::stoul(std::getenv("SPARK_N")) : 20;

    spdlog::info("synthesizing R1CS with N = {}", N);
    const auto [r1cs, witness] = R1CS::synthesize(1 << N, 1 << N, 10);
    spdlog::info("synthesized R1CS");

    std::mt19937_64 rng{42};
    std::vector<Scalar> rx(N), ry(N + 1);
    for (auto &x : rx) {
        x = Scalar::random(rng);
    }
    for (auto &y : ry) {
        y = Scalar::random(rng);
    }
    const auto [A, B, C] = evaluate_r1cs(r1cs, rx, ry);
    spdlog::info("evaluated R1CS: A = {}, B = {}, C = {}", A, B, C);

    ProverTranscript pt{"spark test"};
    const auto pp = S::setup();
    const auto [c, s] = S::commit(pt, "", pp, r1cs.A, r1cs.B, r1cs.C);

    spdlog::info("committed R1CS");

    try {
        Workspan ws("eval_proof");
        S::eval_prove(pt, "", pp, c, s, rx, ry, std::vector<Scalar>{A, B, C});
    } catch (const std::exception &e) {
        const auto trace =
            boost::stacktrace::stacktrace::from_current_exception();
        std::cerr << e.what() << std::endl;
        std::cerr << "stacktrace: " << std::endl;
        std::cerr << trace << std::endl;
        throw;
    }
    spdlog::info("proved R1CS");

    try {
        const std::vector<uint8_t> transcript = pt.to_binary();
        {
            spdlog::info("transcript size: {}",
                         get_human_readable_size(transcript.size()));
            const auto compressed = gzip_compress(transcript);
            spdlog::info("compressed size: {}",
                         get_human_readable_size(compressed.size()));
        }
        VerifierTranscript vt{"spark test", transcript};
        const auto c = S::read_commit(vt, "", pp);
        S::eval_verify(vt, "", pp, c, rx, ry, std::vector<Scalar>{A, B, C});
    } catch (const std::exception &e) {
        const auto trace =
            boost::stacktrace::stacktrace::from_current_exception();
        std::cerr << e.what() << std::endl;
        std::cerr << "stacktrace: " << std::endl;
        std::cerr << trace << std::endl;
        throw;
    }
}

// NOLINTEND(*-avoid-magic-numbers)