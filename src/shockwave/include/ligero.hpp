#pragma once

#include <array>
#include <cmath>

#include "field.hpp"
#include "poly_commit.hpp"
#include "timer.hpp"

/**
 * The Ligero polynomial commitment scheme using a linear code with rate
 * rho = Rn / Rd.
 */

struct LigeroSize {
    // Naming is slightly confusing, but this is made to be consistent with
    // lcpc reference Rust impl.

    size_t n_rows;    // Number of rows in the matrix
    size_t n_per_row; // Number of columns per row before encoding
    size_t n_cols;    // Number of columns in the matrix, after encoding

    void serialize(std::span<uint8_t> bytes) const {
        EXPECT(bytes.size() >=
               sizeof(n_rows) + sizeof(n_per_row) + sizeof(n_cols));
        std::memcpy(bytes.data(), &n_rows, sizeof(n_rows));
        std::memcpy(bytes.data() + sizeof(n_rows), &n_per_row,
                    sizeof(n_per_row));
        std::memcpy(bytes.data() + sizeof(n_rows) + sizeof(n_per_row), &n_cols,
                    sizeof(n_cols));
    }

    static auto deserialize(std::span<const uint8_t> bytes) -> LigeroSize {
        EXPECT(bytes.size() >=
               sizeof(n_rows) + sizeof(n_per_row) + sizeof(n_cols));
        LigeroSize size{};
        std::memcpy(&size.n_rows, bytes.data(), sizeof(n_rows));
        std::memcpy(&size.n_per_row, bytes.data() + sizeof(n_rows),
                    sizeof(n_per_row));
        std::memcpy(&size.n_cols,
                    bytes.data() + sizeof(n_rows) + sizeof(n_per_row),
                    sizeof(n_cols));
        return size;
    }
};

using Hash = std::array<uint8_t, 32>;

struct LigeroSecret {
    std::vector<Scalar> evals;
    /**
     * Cached transposed evals for combine_rows.
     * Not populated by CUDA kernels.
     */
    mutable std::optional<std::vector<Scalar>> evals_transposed;
    /**
     * Encoded evals, of size n_rows * n_cols.
     * Not populated by CUDA kernels.
     */
    std::vector<Scalar> evals_encoded;
    /**
     * A merkle tree of the encoded evals.
     * Populated by CUDA kernels.
     */
    std::vector<Hash> hashes;

    LigeroSecret() = default;

    LigeroSecret(const LigeroSecret &) = delete;
    LigeroSecret &operator=(const LigeroSecret &) = delete;

    LigeroSecret(LigeroSecret &&other) = default;
    LigeroSecret &operator=(LigeroSecret &&other) = default;

#ifdef CUDA_ENABLED
    /**
     * Device memory for transposed evals.
     */
    std::shared_ptr<Scalar[]> evals_transposed_dev;
    /**
     * Device memory for encoded evals.
     */
    std::shared_ptr<Scalar[]> evals_encoded_transposed_dev;
    /**
     * Device memory for hashes.
     */
    std::shared_ptr<uint8_t[]> hashes_dev;
#endif
};

// Some helper functions used by Ligero

/**
 * Encode every row in evals using a linear code (Reed-Solomon code here),
 * and hash every column in the encoded matrix, builds a Merkle tree, and
 * returns a vector of hashes.
 *
 * @param size the size of the matrix
 * @param evals the evaluations of the polynomial, of size n_rows * n_per_row
 * @param evals_encoded the evaluations of the polynomial after encoding, of
 * size n_rows * n_cols
 * @returns The vector of hashes, where the first n_cols hashes are the column
 * hashes, and the next n_cols / 2 hashes are the layer hashes immediately above
 * the columns, the next n_cols / 4 hashes are the layer hashes immediately
 * above the previous layer, and so on.
 *
 * TODO: explore other codes in the future
 */
auto batch_encode_and_merklize(const LigeroSize &size, LigeroSecret &secret,
                               const DensePoly &p) -> std::vector<Hash>;

/**
 * Compute x^T * evals, where x is a vector of size n_rows and evals a matrix of
 * size n_rows * n_cols.
 *
 * @param size the size of the matrix
 * @param evals the evaluations of the polynomial, of size n_rows * n_per_row
 * @param x the vector of size n_rows
 * @returns The result of the matrix-vector multiplication, of size n_cols
 */
auto combine_rows(const LigeroSize &size, const LigeroSecret &secret,
                  std::span<const Scalar> x) -> std::vector<Scalar>;

/**
 * Prove the Merkle tree opening of selected columns from evals_encoded matrix.
 *
 * @param pt the prover transcript
 * @param label the label for the proof
 * @param size the size of the matrix
 * @param cols the indices of the columns to open
 * @param evals_encoded the evaluations of the polynomial after encoding, of
 * size n_rows * n_cols
 * @param hashes the Merkle tree hashes, @see merklize
 */
void prove_merkle_open_columns(ProverTranscript &pt, std::string label,
                               const LigeroSize &size,
                               const LigeroSecret &secret,
                               std::span<const size_t> cols);

/**
 * Verify the Merkle tree opening of selected columns from evals_encoded matrix
 * (not visible by the prover).
 *
 * @param vt the verifier transcript
 * @param label the label for the proof
 * @param size the size of the matrix
 * @param cols the indices of the columns to open
 * @param root_hash the root hash of the Merkle tree
 * @returns The values of the opened columns
 */
auto verify_merkle_open_columns(VerifierTranscript &vt, std::string label,
                                const LigeroSize &size,
                                std::span<const size_t> cols,
                                const Hash &root_hash)
    -> std::vector<std::vector<Scalar>>;

/**
 * Verify the row combinations of the test vectors and the consistency test
 * result.
 *
 * @param size the size of the matrix
 * @param test_xs the test vectors
 * @param test_results the results of the row combinations in the pre-encoded
 * matrix
 * @param cols the indices of the columns to open
 * @param col_vals the values of the opened columns in the encoded matrix
 */
void verify_row_combinations(const LigeroSize &size,
                             std::span<const std::vector<Scalar>> test_xs,
                             std::span<std::vector<Scalar>> test_results,
                             std::span<const size_t> cols,
                             std::span<const std::vector<Scalar>> col_vals);

template <int Rn, int Rd> struct Ligero {
    // Aim to achieve a 128-bit security level
    constexpr static int LAMBDA = 128;

    constexpr static double RHO =
        static_cast<double>(Rn) / static_cast<double>(Rd);

    // In other words, rho < 1.
    static_assert(Rn < Rd, "rate cannot be greater than 1");

    struct Params {};

    struct Commitment {
        LigeroSize size;
        Hash root_hash;

        auto serialize() const -> std::vector<uint8_t> {
            std::vector<uint8_t> bytes(sizeof(size) + sizeof(root_hash));
            size.serialize(bytes);
            std::memcpy(bytes.data() + sizeof(size), root_hash.data(),
                        sizeof(root_hash));
            return bytes;
        }

        static auto deserialize(std::span<const uint8_t> bytes) -> Commitment {
            EXPECT(bytes.size() >= sizeof(size) + sizeof(root_hash));
            Commitment commitment;
            commitment.size = LigeroSize::deserialize(bytes);
            std::memcpy(commitment.root_hash.data(),
                        bytes.data() + sizeof(size), sizeof(root_hash));
            return commitment;
        }
    };

    using Secret = LigeroSecret;

    // The following results are based on Lemma 4.6 in
    // https://eprint.iacr.org/2022/1608.pdf: Let L = RS_{F, n, k, eta} be a
    // Reed-Solomon code with rate rho = k/n, minimal distance d = n - k + 1,
    // and e a positive integer such that e < d / 2. Suppose d(U', L^m) > e.
    // Then, for a random w^* in the [row]-span of U', we have
    //   Pr[d(w^*, L^m) <= e] <= n / |F|
    // Let e = (n - k) / 2 < d.

    /**
     * How many columns should we open to catch a cheating prover with
     * probability at least 1 - 1/2^lambda?
     *
     * TODO: Make this constexpr with gcem?
     */
    static auto n_col_opens() -> size_t {
        // Let's assume that a cheating prover sent us an encoded message that's
        // e-far from a codeword in L. Then opening one column will miss it with
        // probability 1-e/n = 1-(n-k)/2n = (n+k)/2n = (1+k/n)/2 = (1+rho)/2.
        const auto den = std::log2((1.0 + RHO) / 2);
        return static_cast<size_t>(
            std::ceil(-static_cast<double>(LAMBDA) / den));
    }

    /**
     * How many proximity tests should we run to catch a cheating prover with
     * probability at least 1 - 1/2^lambda?
     */
    static auto n_proximity_tests(size_t n) -> size_t {
        constexpr size_t LOG_F = Scalar::LOG_F;
        // Lower-bound log2(|F|/n), or upper-bound log2(n/|F|)
        const size_t LOG_F_OVER_N = LOG_F - clog2(n);
        return (LAMBDA + LOG_F_OVER_N - 1) / LOG_F_OVER_N;
    }

    static auto get_dims(size_t len) -> LigeroSize {
        // We want to find the size that "minimizes" the cost of proving.
        // The cost has two terms:
        // 1. #number of columns to open * number of rows
        //    => proportional to the communication required to do merkle proofs
        //    and proximity tests.
        // 2. #(1 + number of proximity tests) * number of elements per row
        //    => prover needs to send a (number of elements per row)-sized
        //    message for each of the proximity test and the final consistency
        //    test.
        // The algorithm below (taken from the lcpc reference Rust impl) is
        // somewhat a hack that finds the sweet spot. It does so by choosing the
        // optimal n_cols, i.e., the length of codewords, or n in short. The
        // length of the message (n_per_row) is then n*rho. And the number of
        // rows is ceil(len/n_per_row). Hence the cost looks like
        //   minimize nco * ceil(len/(n*rho)) + (1+n_proximity_tests(n))*n*rho.
        // One term divides by n*rho and the other multiplies it, so it looks
        // very amenable to AM-GM inequality. To make things cleaner:
        //   minimize (nco*len) / (n*rho) + n_proximity_tests(n) * (n*rho)
        // The optimal n*rho is obviously sqrt(nco*len/n_proximity_tests(n)) --
        // only if n_proximity_tests(n) is a constant!

        const size_t nco = n_col_opens();
        const double lncf = nco * len;
        // While n_proximity_tests(n) is not a constant, we can approximate it
        // by its value at n = sqrt(nco*len) / rho, i.e., when n*rho =
        // sqrt(nco*len), which minimizes (nco*len) / (n*rho) + n*rho.
        const double npt = n_proximity_tests(std::ceil(std::sqrt(lncf) / RHO));

        constexpr size_t MIN_N_COLS = 2 * Rn / Rd;

        // Assuming n_proximity_tests takes the constant value npt, the optimal
        // value for n*rho is sqrt(nco*len/npt) = sqrt(lncf/npt), and divide by
        // rho to get n. Also remember that n_cols_1 must be a power of two (for
        // convenience in NTT and Merkle tree)
        const size_t n_cols_1 =
            std::max(MIN_N_COLS, next_power_of_two(static_cast<size_t>(
                                     std::ceil(std::sqrt(lncf / npt) / RHO))));
        if (n_cols_1 > (1ull << Scalar::MULTIPLICITY_2)) {
            // NTT would be impossible for these larger n_cols
            throw std::runtime_error("n_cols_1 is too large");
        }

        const size_t n_per_row_1 = n_cols_1 * Rn / Rd;
        const size_t n_rows_1 = (len + n_per_row_1 - 1) / n_per_row_1;
        const size_t n_proximity_tests_1 = n_proximity_tests(n_cols_1);

        // The previous n_cols_1 might be an overestimate given we use ceil. So
        // also examine the smaller option.
        const size_t n_cols_2 = n_cols_1 / 2;
        const size_t n_per_row_2 = n_per_row_1 / 2;
        const size_t n_rows_2 = (len + n_per_row_2 - 1) / n_per_row_2;
        const size_t n_proximity_tests_2 = n_proximity_tests(n_cols_2);

        // Now, actually compare the costs to determine which is better
        const size_t cost_1 =
            nco * n_rows_1 + (1 + n_proximity_tests_1) * n_per_row_1;
        const size_t cost_2 =
            nco * n_rows_2 + (1 + n_proximity_tests_2) * n_per_row_2;
        if (cost_1 < cost_2) {
            return {.n_rows = n_rows_1,
                    .n_per_row = n_per_row_1,
                    .n_cols = n_cols_1};
        } else {
            return {.n_rows = n_rows_2,
                    .n_per_row = n_per_row_2,
                    .n_cols = n_cols_2};
        }
    }

    static auto setup() -> Params { return {}; }

    static auto commit(ProverTranscript &pt, const std::string &label,
                       const Params &pp, const DensePoly &p)
        -> std::pair<Commitment, Secret> {
        NamedRegionTimer timer("ligero_commit");

        const size_t n_evals = 1 << p.n_vars();
        const auto size = get_dims(n_evals);
        EXPECT(size.n_rows * size.n_per_row >= n_evals);
        EXPECT((size.n_rows - 1) * size.n_per_row < n_evals);

        spdlog::info("ligero size: 2^{} -> {}x{} message {}x{} codeword",
                     clog2(n_evals), size.n_rows, size.n_per_row, size.n_rows,
                     size.n_cols);

        Secret secret;
        const auto hashes = batch_encode_and_merklize(size, secret, p);
        const auto root_hash = hashes.back();
        const Commitment commitment{size, root_hash};
        pt.send_commit(label + "_ligero_commit", commitment.serialize());
        secret.hashes = std::move(hashes);

        return {commitment, std::move(secret)};
    };

    static auto read_commit(VerifierTranscript &vt, const std::string &label,
                            const Params &pp) -> Commitment {
        std::span<const uint8_t> bytes =
            vt.recv_commit(label + "_ligero_commit");
        return Commitment::deserialize(bytes);
    }

    static void eval_prove(ProverTranscript &pt, const std::string &label,
                           const Params &pp, const Commitment &c,
                           const Secret &s, std::span<const Scalar> r,
                           Scalar v) {
        NamedRegionTimer timer("ligero_eval_prove");

        const auto n_proximity_tests =
            Ligero<Rn, Rd>::n_proximity_tests(c.size.n_cols);
        for (size_t i = 0; i < n_proximity_tests; i++) {
            auto rng = pt.recv_challenge_rng(
                fmt::format("{}_ligero_proximity_test_{}_rng", label, i));
            std::vector<Scalar> x;
            x.reserve(c.size.n_rows);
            for (size_t j = 0; j < c.size.n_rows; j++) {
                x.emplace_back(Scalar::random(rng));
            }
            auto combined = combine_rows(c.size, s, x);
            pt.send_commit(
                fmt::format("{}_ligero_proximity_test_{}_result", label, i),
                Scalar::serialize_span(combined));
        }
        // Now for the consistency test
        const EqPoly eq_r{r.subspan(0, clog2(c.size.n_rows))};
        const auto eq_r_evals = eq_r.evals();
        EXPECT(eq_r_evals.size() == c.size.n_rows);
        const auto combined = combine_rows(c.size, s, eq_r_evals);
        pt.send_commit(fmt::format("{}_ligero_consistency_test_result", label),
                       Scalar::serialize_span(combined));

        auto rng =
            pt.recv_challenge_rng(fmt::format("{}_ligero_col_open_rng", label));
        std::vector<size_t> cols(n_col_opens());
        std::uniform_int_distribution<size_t> dist(0, c.size.n_cols - 1);
        std::generate(cols.begin(), cols.end(), [&]() { return dist(rng); });
        prove_merkle_open_columns(pt, label, c.size, s, cols);
    }

    static void eval_verify(VerifierTranscript &vt, const std::string &label,
                            const Params &pp, const Commitment &c,
                            std::span<const Scalar> r, Scalar v) {
        NamedRegionTimer timer("ligero_eval_verify");

        const auto n_proximity_tests =
            Ligero<Rn, Rd>::n_proximity_tests(c.size.n_cols);
        std::vector<std::vector<Scalar>> test_xs(n_proximity_tests);
        std::vector<std::vector<Scalar>> test_results(n_proximity_tests);
        for (size_t i = 0; i < n_proximity_tests; i++) {
            auto rng = vt.send_challenge_rng(
                fmt::format("{}_ligero_proximity_test_{}_rng", label, i));
            std::vector<Scalar> x;
            x.reserve(c.size.n_rows);
            for (size_t j = 0; j < c.size.n_rows; j++) {
                x.emplace_back(Scalar::random(rng));
            }
            test_xs[i] = std::move(x);
            test_results[i] = Scalar::deserialize_span(vt.recv_commit(
                fmt::format("{}_ligero_proximity_test_{}_result", label, i)));
        }
        const EqPoly eq_rx{r.subspan(0, clog2(c.size.n_rows))};
        const auto eq_rx_evals = eq_rx.evals();
        EXPECT(eq_rx_evals.size() == c.size.n_rows);

        test_xs.push_back(eq_rx_evals);
        test_results.push_back(Scalar::deserialize_span(vt.recv_commit(
            fmt::format("{}_ligero_consistency_test_result", label))));

        auto rng =
            vt.send_challenge_rng(fmt::format("{}_ligero_col_open_rng", label));
        std::vector<size_t> cols(n_col_opens());
        std::uniform_int_distribution<size_t> dist(0, c.size.n_cols - 1);
        std::generate(cols.begin(), cols.end(), [&]() { return dist(rng); });
        const auto col_vals =
            verify_merkle_open_columns(vt, label, c.size, cols, c.root_hash);
        verify_row_combinations(c.size, test_xs, test_results, cols, col_vals);

        const EqPoly eq_ry{
            r.subspan(clog2(c.size.n_rows), clog2(c.size.n_per_row))};
        const auto eq_ry_evals = eq_ry.evals();
        EXPECT(eq_ry_evals.size() == c.size.n_per_row);
        const auto &consistency_test_result = test_results.back();

        Scalar sum{0};
        for (size_t i = 0; i < c.size.n_per_row; i++) { // TODO: use Cilk?
            sum += consistency_test_result[i] * eq_ry_evals[i];
        }
        VERIFIER_EXPECT(sum == v);
    }
};

static_assert(PolyCommitScheme<Ligero<1, 2>>);
