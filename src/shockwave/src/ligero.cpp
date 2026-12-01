#include "ligero.hpp"
#include "proof_profile.hpp"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <fmt/ranges.h>
#include <spdlog/spdlog.h>

#include "cilk.hpp"
#include "ntt.hpp"

#define USE_IN_HOUSE_BLAKE3

#ifdef USE_IN_HOUSE_BLAKE3
#include "blake3.hpp"
#else
#include <blake3.h>
#endif

namespace {

/**
 * Tiled parallel transpose.
 *
 * This is a simple parallel transpose algorithm that uses a tiled approach to
 * improve cache performance.
 */

template <typename T>
void parallel_transpose(const T *in, T *out, size_t M, size_t N) {
    NamedRegionTimer timer{"parallel_transpose"};
    const size_t block_size = 32;
    cilk_for (size_t i = 0; i < M; i += block_size) {
        tapir_deferred_sync cilk_gpu_for (size_t j = 0; j < N;
                                          j += block_size) {
            size_t i_max = std::min(i + block_size, M);
            size_t j_max = std::min(j + block_size, N);
            for (size_t i_block = i; i_block < i_max; i_block++) {
                for (size_t j_block = j; j_block < j_max; j_block++) {
                    out[j_block * M + i_block] = in[i_block * N + j_block];
                }
            }
        }
    }
    sync_current_stream();
}

template <typename T>
auto random_scalars(size_t n, T &rng) -> std::vector<Scalar> {
    std::vector<Scalar> result;
    result.reserve(n);
    for (size_t i = 0; i < n; i++) {
        result.emplace_back(Scalar::random(rng));
    }
    return result;
}

auto to_hexstring(const Hash &hash) -> std::string {
    std::stringstream ss;
    ss << std::hex << std::setfill('0');
    for (size_t i = 0; i < BLAKE3_OUT_LEN; i++) {
        ss << std::setw(2) << static_cast<uint32_t>(hash.at(i));
    }
    return ss.str();
}

/**
 * Get a span that comes immediately after the given span and has half the size.
 */
template <typename T> auto next_half(std::span<T> span) -> std::span<T> {
    return std::span<T>{span.data() + span.size(), span.size() / 2};
}

} // namespace

void batch_encode(const LigeroSize &size, LigeroSecret &secret) {
    EXPECT(secret.evals.size() == size.n_rows * size.n_per_row);
    secret.evals_encoded.resize(size.n_rows * size.n_cols);
    NamedRegionTimer timer{"ligero_batch_encode"};

    cilk_for (size_t i = 0; i < size.n_rows; i++) {
        const auto row =
            std::span{secret.evals}.subspan(i * size.n_per_row, size.n_per_row);
        const auto row_encoded = std::span{secret.evals_encoded}.subspan(
            i * size.n_cols, size.n_cols);
        ntt(row, size.n_cols, row_encoded);
    }
#ifdef NTT_DEFERRED_SYNC_ENABLED
    sync_current_stream();
#endif
}

auto merklize(const LigeroSize &size, LigeroSecret &secret)
    -> std::vector<Hash> {
    EXPECT(is_power_of_two(size.n_cols));
    EXPECT(secret.evals_encoded.size() == size.n_rows * size.n_cols);
    NamedRegionTimer timer{"ligero_merklize"};

    std::vector<Hash> hashes(2 * size.n_cols - 1);

    // Start by hashing every column
    tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < size.n_cols; i++) {
#ifdef USE_IN_HOUSE_BLAKE3
        size_t j = 0;
        const auto next_data = [&](uint32_t *msg_block) {
            auto *msg_block_64 = reinterpret_cast<Scalar *>(msg_block);
            // Now if you omit this pragma, kitsune will miscompile.
            // WTF???
            _Pragma("unroll") for (size_t k = 0;
                                   k < blake3::BLOCK_SIZE / sizeof(Scalar);
                                   k++, j++) {
                // const auto raw = static_cast<uint64_t>(
                //     secret.evals_encoded[j * size.n_cols + i]);
                msg_block_64[k] = secret.evals_encoded[j * size.n_cols + i];
            }
        };
        // whoops
        blake3::hash_multi(hashes[i].data(), size.n_rows * sizeof(Scalar),
                           next_data);
#else
        blake3_hasher hasher;
        blake3_hasher_init(&hasher);
        for (size_t j = 0; j < size.n_rows; j++) {
            const auto raw = static_cast<uint64_t>(
                secret.evals_encoded[j * size.n_cols + i]);
            blake3_hasher_update(&hasher, &raw, sizeof(raw));
        }
        blake3_hasher_finalize(&hasher, hashes[i].data(), BLAKE3_OUT_LEN);
#endif
    }

    std::span<Hash> prev_layer{hashes.data(), size.n_cols};
    std::span<Hash> cur_layer = next_half(prev_layer);
    while (cur_layer.size() >= 1) {
        tapir_deferred_sync cilk_gpu_for (size_t i = 0; i < cur_layer.size();
                                          i++) {
#ifdef USE_IN_HOUSE_BLAKE3
            blake3::hash_64(prev_layer[2 * i].data(), cur_layer[i].data());
#else
            blake3_hasher hasher;
            blake3_hasher_init(&hasher);
            blake3_hasher_update(&hasher, prev_layer[2 * i].data(),
                                 BLAKE3_OUT_LEN);
            blake3_hasher_update(&hasher, prev_layer[2 * i + 1].data(),
                                 BLAKE3_OUT_LEN);
            blake3_hasher_finalize(&hasher, cur_layer[i].data(),
                                   BLAKE3_OUT_LEN);
#endif
        }
        prev_layer = cur_layer;
        cur_layer = next_half(prev_layer);
    }
    sync_current_stream();
    return hashes;
}

#ifdef CUDA_ENABLED
auto batch_encode_and_merklize_cuda(const LigeroSize &size,
                                    LigeroSecret &secret, const DensePoly &p,
                                    cudaStream_t stream = cudaStreamPerThread)
    -> std::vector<Hash>;
#endif

auto batch_encode_and_merklize(const LigeroSize &size, LigeroSecret &secret,
                               const DensePoly &p) -> std::vector<Hash> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return batch_encode_and_merklize_cuda(size, secret, p);
    }
#endif

    const auto evals = p.evals();
    secret.evals.resize(size.n_rows * size.n_per_row);
    std::copy(evals.begin(), evals.end(), secret.evals.begin());
    std::fill(secret.evals.begin() + static_cast<ssize_t>(evals.size()),
              secret.evals.end(), Scalar{0});
    batch_encode(size, secret);
    return merklize(size, secret);
}

#ifdef CUDA_ENABLED
auto combine_rows_cuda(const LigeroSize &size, const LigeroSecret &secret,
                       std::span<const Scalar> x, cudaStream_t stream)
    -> std::vector<Scalar>;
#endif

auto combine_rows(const LigeroSize &size, const LigeroSecret &secret,
                  std::span<const Scalar> x) -> std::vector<Scalar> {
    EXPECT(secret.evals.size() == size.n_rows * size.n_per_row);
    EXPECT(x.size() == size.n_rows);

#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return combine_rows_cuda(size, secret, x, cudaStreamPerThread);
    }
#endif

    if (!secret.evals_transposed) {
        secret.evals_transposed =
            std::vector<Scalar>(size.n_per_row * size.n_rows);
        parallel_transpose(secret.evals.data(), secret.evals_transposed->data(),
                           size.n_rows, size.n_per_row);
    }
    NamedRegionTimer timer{"ligero_combine_rows"};
    const auto &evals_transposed = *secret.evals_transposed;
    std::vector<Scalar> result(size.n_per_row);
    std::span<const Scalar> evals_transposed_span{evals_transposed};
    std::span<Scalar> result_span{result};
    size_t n_rows = size.n_rows;
    cilk_gpu_for (size_t i = 0; i < size.n_per_row; i++) {
        Scalar sum = Scalar::Consts::ZERO;
        for (size_t j = 0; j < n_rows; j++) {
            sum += x[j] * evals_transposed_span[i * n_rows + j];
        }
        result_span[i] = sum;
    }
    return result;
}

#ifdef CUDA_ENABLED
void prove_merkle_open_columns_cuda(ProverTranscript &pt, std::string label,
                                    const LigeroSize &size,
                                    const LigeroSecret &secret,
                                    std::span<const size_t> cols,
                                    cudaStream_t stream = cudaStreamPerThread);
#endif

void prove_merkle_open_columns(ProverTranscript &pt, std::string label,
                               const LigeroSize &size,
                               const LigeroSecret &secret,
                               std::span<const size_t> cols) {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        prove_merkle_open_columns_cuda(pt, label, size, secret, cols);
        return;
    }
#endif

    NamedRegionTimer timer{"ligero_prove_merkle_open_columns"};

    size_t n_hash_bytes_per_col = BLAKE3_OUT_LEN * clog2(size.n_cols);
    std::vector<Scalar> msg_col_vals(cols.size() * size.n_rows);
    std::vector<uint8_t> msg_hash_bytes(cols.size() * n_hash_bytes_per_col);

    std::span<const Scalar> evals_encoded{secret.evals_encoded};
    std::span<const Hash> hashes{secret.hashes};
    const auto n_cols = size.n_cols;
    const auto n_rows = size.n_rows;

    cilk_gpu_for (size_t i_col = 0; i_col < cols.size(); i_col++) {
        const auto col = cols[i_col];
        std::span<Scalar> col_vals =
            std::span{msg_col_vals}.subspan(i_col * n_rows, n_rows);
        for (size_t i = 0; i < n_rows; i++) {
            col_vals[i] = evals_encoded[i * n_cols + col];
        }
        std::span<uint8_t> hash_bytes = std::span{msg_hash_bytes}.subspan(
            i_col * n_hash_bytes_per_col, n_hash_bytes_per_col);
        std::span<const Hash> cur_layer = std::span{hashes}.subspan(0, n_cols);
        size_t idx = col;
        ssize_t hash_bytes_idx = 0;
        for (size_t idx = col; cur_layer.size() >= 2; idx /= 2) {
            const Hash &sibling = cur_layer[idx ^ 1];
            std::copy(sibling.begin(), sibling.end(),
                      hash_bytes.begin() + hash_bytes_idx);
            hash_bytes_idx += BLAKE3_OUT_LEN;
            cur_layer = next_half(cur_layer);
        }
    }

    ProofProfileRegion host_profile{"cpu:merkle_serialize_and_transcript"};
    // prefetch_to_host(msg_col_vals.data());
    // prefetch_to_host(msg_hash_bytes.data());
    // sync_current_stream()
    for (size_t i_col = 0; i_col < cols.size(); i_col++) {
        const auto col = cols[i_col];
        std::span<Scalar> col_vals =
            std::span{msg_col_vals}.subspan(i_col * n_rows, n_rows);
        std::span<uint8_t> hash_bytes = std::span{msg_hash_bytes}.subspan(
            i_col * n_hash_bytes_per_col, n_hash_bytes_per_col);
        pt.send_commit(fmt::format("{}_merkle_open_col_{}", label, col),
                       Scalar::serialize_span(col_vals));
        pt.send_commit(
            fmt::format("{}_merkle_open_col_{}_hash", label, col),
            std::vector<uint8_t>(hash_bytes.begin(), hash_bytes.end()));
    }
}

auto verify_merkle_open_columns(VerifierTranscript &vt, std::string label,
                                const LigeroSize &size,
                                std::span<const size_t> cols,
                                const Hash &root_hash)
    -> std::vector<std::vector<Scalar>> {
    std::vector<std::vector<Scalar>> result;
    result.reserve(cols.size());

    for (const auto col : cols) {
        const auto col_vals = Scalar::deserialize_span(
            vt.recv_commit(fmt::format("{}_merkle_open_col_{}", label, col)));
        const std::span<const uint8_t> hash_bytes = vt.recv_commit(
            fmt::format("{}_merkle_open_col_{}_hash", label, col));
        VERIFIER_EXPECT(hash_bytes.size() == sizeof(Hash) * clog2(size.n_cols));
        std::vector<Hash> hashes(clog2(size.n_cols));
        for (size_t i = 0; i < hash_bytes.size(); i += sizeof(Hash)) {
            const auto span = hash_bytes.subspan(i, sizeof(Hash));
            std::copy(span.begin(), span.end(),
                      hashes[i / sizeof(Hash)].begin());
        }

        Hash prev_hash;
        {
#ifdef USE_IN_HOUSE_BLAKE3
            size_t j = 0;
            const auto next_data = [&](uint32_t *msg_block) {
                auto *msg_block_64 = reinterpret_cast<Scalar *>(msg_block);
                for (size_t k = 0; k < blake3::BLOCK_SIZE / sizeof(Scalar);
                     k++, j++) {
                    msg_block_64[k] = col_vals[j];
                }
            };
            blake3::hash_multi(prev_hash.data(),
                               col_vals.size() * sizeof(Scalar), next_data);
#else
            blake3_hasher hasher;
            blake3_hasher_init(&hasher);
            for (const auto &val : col_vals) {
                const auto raw = static_cast<uint64_t>(val);
                blake3_hasher_update(&hasher, &raw, sizeof(raw));
            }
            blake3_hasher_finalize(&hasher, prev_hash.data(), BLAKE3_OUT_LEN);
#endif
        }

        for (size_t i = 0, idx = col; i < hashes.size(); i++, idx /= 2) {
            const auto &sibling = hashes[i];
#ifdef USE_IN_HOUSE_BLAKE3
            std::array<uint8_t, 64> buf{};
            if (idx & 1) {
                memcpy(buf.data(), sibling.data(), sizeof(Hash));
                memcpy(buf.data() + sizeof(Hash), prev_hash.data(),
                       sizeof(Hash));
            } else {
                memcpy(buf.data(), prev_hash.data(), sizeof(Hash));
                memcpy(buf.data() + sizeof(Hash), sibling.data(), sizeof(Hash));
            }
            blake3::hash_64(buf.data(), prev_hash.data());
#else
            blake3_hasher hasher;
            blake3_hasher_init(&hasher);
            if (idx & 1) {
                // sibling then prev_hash
                blake3_hasher_update(&hasher, sibling.data(), sizeof(Hash));
                blake3_hasher_update(&hasher, prev_hash.data(), sizeof(Hash));
            } else {
                // prev_hash then sibling
                blake3_hasher_update(&hasher, prev_hash.data(), sizeof(Hash));
                blake3_hasher_update(&hasher, sibling.data(), sizeof(Hash));
            }
            blake3_hasher_finalize(&hasher, prev_hash.data(), sizeof(Hash));
#endif
        }

        VERIFIER_EXPECT(prev_hash == root_hash);
        result.emplace_back(std::move(col_vals));
    }
    return result;
}

void verify_row_combinations(const LigeroSize &size,
                             std::span<const std::vector<Scalar>> test_xs,
                             std::span<std::vector<Scalar>> test_results,
                             std::span<const size_t> cols,
                             std::span<const std::vector<Scalar>> col_vals) {
    VERIFIER_EXPECT(test_xs.size() == test_results.size());
    VERIFIER_EXPECT(cols.size() == col_vals.size());

    for (size_t i = 0; i < test_xs.size(); i++) {
        const auto &x = test_xs[i];
        VERIFIER_EXPECT(x.size() == size.n_rows);
        VERIFIER_EXPECT(test_results[i].size() == size.n_per_row);
        const auto test_results_encoded = ntt(test_results[i], size.n_cols);
        VERIFIER_EXPECT(test_results_encoded.size() == size.n_cols);

        for (size_t j = 0; j < cols.size(); j++) {
            Scalar sum = Scalar::Consts::ZERO;
            for (size_t k = 0; k < size.n_rows; k++) {
                sum += x[k] * col_vals[j][k];
            }
            VERIFIER_EXPECT(sum == test_results_encoded[cols[j]]);
        }
    }
}

// NOLINTBEGIN(*-magic-numbers)
TEST_CASE("Ligero size", "[ligero]") {
    using L = Ligero<1, 2>;
    const LigeroSize sz = L::get_dims(1 << 20);
    spdlog::info("Ligero size: {} {} {}", sz.n_rows, sz.n_cols, sz.n_per_row);
}

TEST_CASE("Ligero commitment", "[ligero]") {
    using L = Ligero<1, 2>;

    const uint32_t N =
        std::getenv("LIGERO_N") ? std::stoul(std::getenv("LIGERO_N")) : 20;

    ProverTranscript pt{"test"};
    std::mt19937_64 rng{42};
    std::vector<Scalar> evals = random_scalars(1 << N, rng);
    const DensePoly poly{std::move(evals)};

    const auto params = L::setup();
    spdlog::info("Ligero commitment");
    const auto [commitment, secret] = L::commit(pt, "test", params, poly);
    spdlog::info("Ligero commitment done, root hash = {}",
                 to_hexstring(commitment.root_hash));
}

TEST_CASE("Ligero proof", "[ligero]") {
    using L = Ligero<1, 2>;

    const uint32_t N =
        std::getenv("LIGERO_N") ? std::stoul(std::getenv("LIGERO_N")) : 20;

    ProverTranscript pt{"test"};
    std::mt19937_64 rng{42};

    const std::vector<Scalar> evals = random_scalars(1 << N, rng);
    const std::vector<Scalar> x = random_scalars(N, rng);

    const DensePoly poly{std::move(evals)};
    const Scalar v = poly.evaluate(x);

    const auto params = L::setup();
    spdlog::info("Ligero commitment");
    const auto [commitment, secret] = L::commit(pt, "test", params, poly);
    spdlog::info("Ligero commitment done, root hash = {}",
                 to_hexstring(commitment.root_hash));

    try {
        const auto start = std::chrono::high_resolution_clock::now();
        L::eval_prove(pt, "test", params, commitment, secret, x, v);
        const auto end = std::chrono::high_resolution_clock::now();
        spdlog::info(
            "eval_prove took {} ms",
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
                .count());
    } catch (const std::exception &e) {
        const auto trace =
            boost::stacktrace::stacktrace::from_current_exception();
        std::cerr << e.what() << std::endl;
        std::cerr << "stacktrace: " << std::endl;
        std::cerr << trace << std::endl;
        throw;
    }

    try {
        VerifierTranscript vt{"test", pt.to_binary()};
        const auto comm = L::read_commit(vt, "test", params);
        const auto start = std::chrono::high_resolution_clock::now();
        L::eval_verify(vt, "test", params, commitment, x, v);
        const auto end = std::chrono::high_resolution_clock::now();
        spdlog::info(
            "eval_verify took {} ms",
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
                .count());
    } catch (const std::exception &e) {
        const auto trace =
            boost::stacktrace::stacktrace::from_current_exception();
        std::cerr << e.what() << std::endl;
        std::cerr << "stacktrace: " << std::endl;
        std::cerr << trace << std::endl;
        throw;
    }
}
// NOLINTEND(*-magic-numbers)
