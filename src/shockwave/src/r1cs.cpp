#include <atomic>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>
#include <spdlog/spdlog.h>

#include "cilk.hpp"
#include "field.hpp"
#include "r1cs.hpp"
#include "utils.hpp"

namespace {

template <typename T> auto read_le(std::string_view &view) -> T {
    // THIS ONLY WORKS ON LITTLE ENDIAN MACHINES
    if (view.length() < sizeof(T)) {
        throw std::invalid_argument{
            "invalid R1CS file: unexpected EOF while reading data"};
    }
    T value;
    std::memcpy(&value, view.data(), sizeof(T));
    view = view.substr(sizeof(T));
    return value;
}

/**
 * @brief Read a binary file and check the magic number and version
 * @param path The path to the file
 * @param format The expected magic number, also double as format name
                 (as is the case for r1cs and wtns)
 * @param version The expected version number
 * @returns The header section and the content section
 */
auto read_binary_file(const std::filesystem::path &path,
                      const std::string format, const uint32_t version)
    -> std::pair<std::string, std::string> {

    std::ifstream file{path};
    const std::string content{std::istreambuf_iterator<char>{file}, {}};

    std::string_view view{content};

    // Magic number check
    const auto magic_number_ = view.substr(0, 4);
    view = view.substr(4);
    if (magic_number_ != format) {
        throw std::invalid_argument{
            fmt::format("invalid {} file: magic number mismatch, found {}",
                        format, magic_number_)};
    }

    const auto version_ = read_le<uint32_t>(view);
    if (version_ != version) {
        throw std::invalid_argument{fmt::format(
            "invalid {} file: unsupported version {}", format, version_)};
    }

    const auto n_sections = read_le<uint32_t>(view);
    spdlog::debug("{} file version {}, {} sections", format, version,
                  n_sections);

    std::string_view header_section, content_section;

    for (uint32_t i = 0; i < n_sections; i++) {
        const auto section_type = read_le<uint32_t>(view);
        const auto section_size = read_le<uint64_t>(view);
        spdlog::debug("section {} type {} size {}", i, section_type,
                      section_size);
        switch (section_type) {
        case 1:
            header_section = view.substr(0, section_size);
            break;
        case 2:
            content_section = view.substr(0, section_size);
            break;
        default:
            // Ignore other sections
            ;
        }
        view = view.substr(section_size);
    }

    if (header_section.empty() || content.empty()) {
        throw std::invalid_argument{fmt::format(
            "invalid {} file: missing header / content section", format)};
    }
    return {std::string{header_section}, std::string{content_section}};
}

void check_header_prime(std::string_view &header_section,
                        const std::string &format) {
    const auto fs = read_le<uint32_t>(header_section);
    if (fs != sizeof(Scalar)) {
        throw std::invalid_argument{fmt::format(
            "invalid {} file: unsupported field size {}", format, fs)};
    }
    // Note for future self
    if constexpr (std::is_same_v<Scalar, GoldilockField>) {
        const auto prime = read_le<uint64_t>(header_section);
        if (prime != GoldilockField::PRIME) {
            throw std::invalid_argument{fmt::format(
                "invalid {} file: unsupported prime {}", format, prime)};
        }
    } else {
        // TODO: Checks;
        [[maybe_unused]] const auto prime = read_le<Scalar>(header_section);
    }
}

/**
 * Remaps column index / repermutes column.
 *
 * R1CS file format assumes the following ordering of variables:
 *     1, public outputs, public inputs, private inputs, wire values.
 *
 * Whereas the Spartan paper assumes the following ordering:
 *     var, 1, io
 * where var includes private inputs + wire values, and io includes public
 * inputs and outputs.
 */
auto remap_col(uint32_t col, const R1CS &instance) -> uint32_t {
    if (col <= instance.n_pub_io) {
        return col + instance.n_vars;
    } else {
        return col - instance.n_pub_io - 1;
    }
}

auto compute_spmv(const SparseMatPoly &mat, const std::vector<Scalar> &z)
    -> std::vector<Scalar> {
#ifdef BN254_ENABLED
    std::vector<Scalar> result(mat.n_rows, Scalar::Consts::ZERO);
    std::vector<std::atomic<uint32_t>> lock(mat.n_rows);

    std::span<const SparseMatEntry> entries{mat.entries};
    std::span<Scalar> result_span{result};
    std::span<std::atomic<uint32_t>> lock_span{lock};
    std::span<const Scalar> z_span{z};

    cilk_gpu_for (size_t i = 0; i < entries.size(); i++) {
        const Scalar prod = entries[i].val * z_span[entries[i].col];
        // Acquire lock
        auto &lock = lock_span[entries[i].row];
        uint32_t expected{0};
        while (!lock.compare_exchange_strong(
            expected, 1, std::memory_order_acq_rel, std::memory_order_acquire))
            ;
        std::atomic_thread_fence(std::memory_order_acquire);
        result_span[entries[i].row] += prod;
        std::atomic_thread_fence(std::memory_order_release);
        lock = 0;
    }
#else
    std::vector<std::atomic<Scalar>> temp(mat.n_rows);

    // Turn vectors into spans to hand-hold Kitsune from accidentally
    // introducing stack variables.
    std::span<const SparseMatEntry> entries{mat.entries};
    std::span<std::atomic<Scalar>> temp_span{temp};
    std::span<const Scalar> z_span{z};

    cilk_gpu_for (size_t i = 0; i < entries.size(); i++) {
        const Scalar prod = entries[i].val * z_span[entries[i].col];
        auto &t = temp_span[entries[i].row];
        // CUDA doesn't support atomic load so fake it with a redundant CAS.
        Scalar acc{0}; // = t.load(std::memory_order_acquire);
        while (!t.compare_exchange_strong(acc, acc + prod,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire))
            ;
    }
    std::vector<Scalar> result(mat.n_rows);

    std::span<Scalar> result_span{result};
    cilk_gpu_for (size_t i = 0; i < mat.n_rows; i++) {
        // Fake atomic load with a redundant CAS.
        temp_span[i].compare_exchange_strong(result_span[i], result_span[i]);
    }
#endif
    return result;
}

auto compute_spmvs(const R1CS &r1cs, const R1CSWitness &witness)
    -> std::tuple<std::vector<Scalar>, std::vector<Scalar>,
                  std::vector<Scalar>> {

    std::vector<Scalar> Az, Bz, Cz;

    cilk_scope {
        cilk_spawn { Az = compute_spmv(r1cs.A, witness.z); }
        cilk_spawn { Bz = compute_spmv(r1cs.B, witness.z); }
        Cz = compute_spmv(r1cs.C, witness.z);
    }

    return {std::move(Az), std::move(Bz), std::move(Cz)};
}

} // namespace

auto R1CS::from_file(const std::filesystem::path &path) -> R1CS {
    // Reference:
    // https://github.com/iden3/r1csfile/blob/master/doc/r1cs_bin_format.md

    const auto [header_section_, constr_section_] =
        read_binary_file(path, "r1cs", 1);
    std::string_view header_section{header_section_};
    std::string_view constr_section{constr_section_};

    check_header_prime(header_section, "r1cs");
    const auto n_wires = read_le<uint32_t>(header_section);
    const auto n_pub_out = read_le<uint32_t>(header_section);
    const auto n_pub_in = read_le<uint32_t>(header_section);
    const auto n_prv_in = read_le<uint32_t>(header_section);
    const auto n_labels = read_le<uint64_t>(header_section);
    const auto m_constraints = read_le<uint32_t>(header_section);
    spdlog::info("n_wires {} n_pub_out {} n_pub_in {} "
                 "n_prv_in {} n_labels {} m_constraints {}",
                 n_wires, n_pub_out, n_pub_in, n_prv_in, n_labels,
                 m_constraints);

    R1CS r1cs;
    r1cs.A.n_rows = m_constraints;
    r1cs.A.n_cols = n_wires;
    r1cs.B.n_rows = m_constraints;
    r1cs.B.n_cols = n_wires;
    r1cs.C.n_rows = m_constraints;
    r1cs.C.n_cols = n_wires;
    r1cs.n_pub_io = n_pub_out + n_pub_in;
    r1cs.n_vars = n_wires - r1cs.n_pub_io - 1;
    r1cs.n_cons = m_constraints;

    for (uint32_t row = 0; row < m_constraints; row++) {
        const auto n_A = read_le<uint32_t>(constr_section);
        for (uint32_t i = 0; i < n_A; i++) {
            const auto col = read_le<uint32_t>(constr_section);
            const auto val = read_le<Scalar>(constr_section);
            r1cs.A.entries.push_back({row, remap_col(col, r1cs), val});
        }
        const auto n_B = read_le<uint32_t>(constr_section);
        for (uint32_t i = 0; i < n_B; i++) {
            const auto col = read_le<uint32_t>(constr_section);
            const auto val = read_le<Scalar>(constr_section);
            r1cs.B.entries.push_back({row, remap_col(col, r1cs), val});
        }
        const auto n_C = read_le<uint32_t>(constr_section);
        for (uint32_t i = 0; i < n_C; i++) {
            const auto col = read_le<uint32_t>(constr_section);
            const auto val = read_le<Scalar>(constr_section);
            r1cs.C.entries.push_back({row, remap_col(col, r1cs), val});
        }
    }

    return r1cs;
}

auto R1CSWitness::from_file(const std::filesystem::path &path,
                            const R1CS &instance) -> R1CSWitness {
    // Reference: https://github.com/iden3/snarkjs/blob/master/src/wtns_utils.js

    const auto [header_section_, witness_section_] =
        read_binary_file(path, "wtns", 2);
    std::string_view header_section{header_section_};
    std::string_view witness_section{witness_section_};

    check_header_prime(header_section, "wtns");
    const auto n_witness = read_le<uint32_t>(header_section);

    if (n_witness != instance.n_wires()) {
        throw std::invalid_argument{fmt::format(
            "invalid wtns file: witness size mismatch, expected {} got {}",
            instance.n_vars, n_witness)};
    }

    R1CSWitness witness;
    witness.z.resize(n_witness);
    for (uint32_t i = 0; i < n_witness; i++) {
        const auto val = read_le<Scalar>(witness_section);
        witness.z[remap_col(i, instance)] = val;
    }
    spdlog::info("n_witness {}", n_witness);

    return witness;
}

auto R1CS::synthesize(uint32_t n_cons, uint32_t n_vars, uint32_t n_pub_io)
    -> std::pair<R1CS, R1CSWitness> {
    EXPECT(is_power_of_two(n_cons) && is_power_of_two(n_vars));
    EXPECT(n_pub_io + 1 <= n_vars);

    const uint32_t n_wires = n_vars + 1 + n_pub_io;
    R1CSWitness witness;
    const Scalar one{1}, zero{0};

    std::vector<Scalar> &z = witness.z;
    std::mt19937_64 rng{42};
    z.resize(n_wires);
    for (size_t i = 0; i < n_wires; i++) {
        z[i] = i == n_vars ? one : Scalar::random(rng);
    }

    const auto n_cols = next_power_of_two(n_wires);
    SparseMatPoly A{.n_rows = n_cons,
                    .n_cols = n_cols,
                    .entries = std::vector<SparseMatEntry>(n_cons)},
        B{.n_rows = n_cons,
          .n_cols = n_cols,
          .entries = std::vector<SparseMatEntry>(n_cons)},
        C{.n_rows = n_cons,
          .n_cols = n_cols,
          .entries = std::vector<SparseMatEntry>(n_cons)};
    cilk_for (uint32_t i = 0; i < n_cons; i++) {
        const uint32_t A_idx = i % n_wires;
        const uint32_t B_idx = (i + 2) % n_wires;
        const uint32_t C_idx = (i + 3) % n_wires;
        A.entries[i] = {.row = i, .col = A_idx, .val = one};
        B.entries[i] = {.row = i, .col = B_idx, .val = one};
        const Scalar Az_Bz = z[A_idx] * z[B_idx];
        const Scalar Cz = z[C_idx];
        // Fill in C such that Az_Bz = Cz
        C.entries[i] =
            Cz != zero ? SparseMatEntry{.row = i,
                                        .col = C_idx,
                                        .val = Az_Bz * Cz.inverse()}
                       // Recall z[n_vars] = 1, so Cz = Az_Bz * 1 = Az_Bz
                       : SparseMatEntry{.row = i, .col = n_vars, .val = Az_Bz};
    }
    return {R1CS{.n_cons = n_cons,
                 .n_vars = n_vars,
                 .n_pub_io = n_pub_io,
                 .A = A,
                 .B = B,
                 .C = C},
            witness};
}

auto R1CS::is_valid_witness(const R1CSWitness &witness) const -> bool {
    if (witness.z.size() != n_wires()) {
        return false;
    }
    const auto [Az, Bz, Cz] = compute_spmvs(*this, witness);
    for (size_t i = 0; i < n_cons; i++) {
        if (Az[i] * Bz[i] != Cz[i]) {
            return false;
        }
    }
    return true;
}

#ifdef CUDA_ENABLED
auto compute_prods_as_polys_cuda(const R1CS &r1cs, const R1CSWitness &witness,
                                 cudaStream_t stream = cudaStreamPerThread)
    -> std::tuple<DensePoly, DensePoly, DensePoly>;
#endif

auto R1CS::compute_prods_as_polys(const R1CSWitness &witness) const
    -> std::tuple<DensePoly, DensePoly, DensePoly> {
#ifdef CUDA_ENABLED
    if (prefers_cuda()) {
        return compute_prods_as_polys_cuda(*this, witness);
    }
#endif

    auto [Az, Bz, Cz] = compute_spmvs(*this, witness);
    return {DensePoly{std::move(Az)}, DensePoly{std::move(Bz)},
            DensePoly{std::move(Cz)}};
}

// NOLINTBEGIN(*-avoid-magic-numbers)

// TODO: adapt the test cases to work with BN254 too
#ifndef BN254_ENABLED

TEST_CASE("Correctly parses R1CS", "[r1cs]") {
    const auto r1cs = R1CS::from_file("circuits/sha256.r1cs");

    REQUIRE(r1cs.n_cons == 93792);
    REQUIRE(r1cs.n_wires() == 93881);
    for (const auto &mat : {r1cs.A, r1cs.B, r1cs.C}) {
        REQUIRE(mat.n_rows == r1cs.n_cons);
        REQUIRE(mat.n_cols == r1cs.n_wires());
    }
}

TEST_CASE("Correctly parses witness file", "[r1cs]") {
    const auto r1cs = R1CS::from_file("circuits/sha256.r1cs");
    const auto witness = R1CSWitness::from_file("circuits/sha256.wtns", r1cs);

    std::stringstream ss;
    for (uint32_t i = 1, t = 0; i <= 256; i++) {
        t = (t << 1) | static_cast<uint64_t>(witness.z[remap_col(i, r1cs)]) & 1;
        if (i % 8 == 0) {
            ss << fmt::format("{:02x}", t);
            t = 0;
        }
    }

    REQUIRE(ss.str() ==
            "9fe3d5be1b9747932d3190bbea2470fbdaeb6eef83dc227912087e55c2e7f062");
}

TEST_CASE("Parsed R1CS and witness satisfies R1CS semantics", "[r1cs]") {
    const auto r1cs = R1CS::from_file("circuits/sha256.r1cs");
    const auto witness = R1CSWitness::from_file("circuits/sha256.wtns", r1cs);

    const auto [Az, Bz, Cz] = compute_spmvs(r1cs, witness);
    for (size_t i = 0; i < r1cs.n_cons; i++) {
        INFO(fmt::format("Az[{}] * Bz[{}] = {} * {} = {} =?= {} = Cz[{}]", i, i,
                         Az[i], Bz[i], Az[i] * Bz[i], Cz[i], i));
        REQUIRE(Az[i] * Bz[i] == Cz[i]);
    }
}

#endif // BN254_ENABLED

TEST_CASE("Synthesized R1CS and witness satisfies R1CS semantics", "[r1cs]") {
    const auto [r1cs, witness] = R1CS::synthesize(1 << 20, 1 << 20, 10);
    const auto [Az, Bz, Cz] = compute_spmvs(r1cs, witness);

    // ...
    for (size_t i = 0; i < r1cs.n_cons; i++) {
        INFO(fmt::format("Az[{}] * Bz[{}] = {} * {} = {} =?= {} = Cz[{}]", i, i,
                         Az[i], Bz[i], Az[i] * Bz[i], Cz[i], i));
        REQUIRE(Az[i] * Bz[i] == Cz[i]);
    }
}

// NOLINTEND(*-avoid-magic-numbers)