#include "p3_baby_bear.hpp"
#include "p3_challenger.hpp"
#include "p3_fri.hpp"
#include "p3_keccak_air.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"
#include "p3_uni_stark.hpp"

#if defined(P3_DFT_GPU)
#include "p3_dft/kitsune_gpu_bowers.hpp"
#include "p3_dft/gpu_sha256_merkle.hpp"
#endif

#ifdef P3_CILKSCALE
#include <cilk/cilkscale.h>
#endif

#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
#if defined(P3_DFT_GPU)
using FieldHash = p3_dft::GpuSha256FieldHash;
#else
using FieldHash = p3_symmetric::SerializingHasher<p3_sha256::Sha256>;
#endif
using Compress =
    p3_symmetric::CompressionFunctionFromHasher<p3_sha256::Sha256, 2, 32>;
using ValMmcs = p3_merkle_tree::MerkleTreeMmcs<BabyBear, std::uint8_t,
                                               FieldHash, Compress, 2, 32>;
using ChallengeMmcs = p3_commit::ExtensionMmcs<BabyBear, 4, ValMmcs>;
#if defined(P3_DFT_GPU)
using Dft = p3_dft::KitsuneGpuBowers;
#else
using Dft = p3_dft::Radix2Bowers;
#endif
using Pcs = p3_fri::TwoAdicFriPcs<BabyBear, Dft, ValMmcs, ChallengeMmcs>;
using ByteChallenger =
    p3_challenger::HashChallenger<std::uint8_t, p3_sha256::Sha256, 32>;
using Challenger =
    p3_challenger::SerializingChallenger32<BabyBear, ByteChallenger>;
using Config = p3_uni_stark::StarkConfig<Pcs, Challenge, Challenger>;

constexpr std::size_t BENCHMARK_NUM_HASHES = 1'365;

struct Options {
  std::size_t num_hashes = BENCHMARK_NUM_HASHES;
  bool testing_parameters = false;
};

std::size_t parse_size(std::string_view value) {
  std::size_t result = 0;
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc{} || end != value.data() + value.size() || result == 0)
    throw std::invalid_argument("num-hashes must be a positive integer");
  return result;
}

Options parse_options(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument(argv[i]);
    if (argument == "--testing") {
      options.testing_parameters = true;
    } else if (argument == "--num-hashes") {
      if (++i == argc)
        throw std::invalid_argument("--num-hashes requires a value");
      options.num_hashes = parse_size(argv[i]);
    } else if (argument.starts_with("--num-hashes=")) {
      options.num_hashes =
          parse_size(argument.substr(std::string_view("--num-hashes=").size()));
    } else {
      throw std::invalid_argument("unknown argument");
    }
  }
  return options;
}

ValMmcs make_mmcs() {
#if defined(P3_DFT_GPU)
  return ValMmcs(FieldHash{}, Compress(p3_sha256::Sha256{}), 3);
#else
  return ValMmcs(FieldHash(p3_sha256::Sha256{}), Compress(p3_sha256::Sha256{}),
                 3);
#endif
}

Config make_config(bool testing_parameters) {
  const ValMmcs values = make_mmcs();
  const ChallengeMmcs challenges(make_mmcs());
  auto fri =
      testing_parameters
          ? p3_fri::FriParameters<ChallengeMmcs>::new_testing(challenges, 0)
          : p3_fri::FriParameters<ChallengeMmcs>::new_benchmark(challenges);
  return Config(Pcs(Dft{}, values, std::move(fri)),
                Challenger::from_hasher({}, p3_sha256::Sha256{}));
}

std::vector<p3_keccak_air::KeccakState> make_inputs(std::size_t num_hashes) {
  // The Rust example's random inputs are witness data, not transcript state.
  // A fixed C++ generator preserves reproducibility without coupling this port
  // to rand::rngs::SmallRng's implementation.
  std::mt19937_64 rng(1);
  std::vector<p3_keccak_air::KeccakState> inputs(num_hashes);
  for (auto &state : inputs)
    for (std::uint64_t &word : state)
      word = rng();
  return inputs;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = parse_options(argc, argv);
    const Config config = make_config(options.testing_parameters);
    const auto inputs = make_inputs(options.num_hashes);
    const auto trace_and_prove_start = std::chrono::steady_clock::now();
#ifdef P3_CILKSCALE
    const wsp_t trace_wsp_start = wsp_getworkspan();
#endif
    const auto proof = [&] {
#if defined(P3_DFT_GPU)
      if (std::getenv("P3_GPU_KECCAK_TRACE_DISABLE") == nullptr &&
          std::getenv("P3_GPU_SHA256_DISABLE") == nullptr) {
        const auto trace_start = std::chrono::steady_clock::now();
        p3_dft::GpuKeccakTrace trace(inputs);
        std::cout << "trace: " << trace.height() << " x " << trace.width()
                  << " (" << seconds_since(trace_start)
                  << " s, GPU descriptor)\n";
        const auto prove_start = std::chrono::steady_clock::now();
        auto result = p3_uni_stark::prove(
            config, p3_keccak_air::KeccakAir{}, std::move(trace));
        std::cout << "prove: " << seconds_since(prove_start) << " s\n";
        return result;
      }
#endif
      const auto trace_start = std::chrono::steady_clock::now();
      auto trace = p3_keccak_air::generate_trace_rows<BabyBear>(
          inputs, config.pcs().fri().log_blowup);
      std::cout << "trace: " << trace.height() << " x " << trace.width()
                << " (" << seconds_since(trace_start) << " s)\n";
      const auto prove_start = std::chrono::steady_clock::now();
      auto result = p3_uni_stark::prove(
          config, p3_keccak_air::KeccakAir{}, std::move(trace));
      std::cout << "prove: " << seconds_since(prove_start) << " s\n";
      return result;
    }();
#ifdef P3_CILKSCALE
    wsp_dump(wsp_getworkspan() - trace_wsp_start, "trace-and-prove");
#endif
    std::cout << "trace+prove: " << seconds_since(trace_and_prove_start)
              << " s\n";

#ifdef P3_CILKSCALE
    const wsp_t verify_wsp_start = wsp_getworkspan();
#endif
    const auto verify_start = std::chrono::steady_clock::now();
    const auto result =
        p3_uni_stark::verify(config, p3_keccak_air::KeccakAir{}, proof);
#ifdef P3_CILKSCALE
    wsp_dump(wsp_getworkspan() - verify_wsp_start, "verify");
#endif
    std::cout << "verify: " << seconds_since(verify_start) << " s\n";
    if (!result) {
      std::cerr << "verification failed (code "
                << static_cast<int>(result.error().code) << ")\n";
      return 1;
    }
    std::cout << "verified " << options.num_hashes
              << " Keccak-f permutation(s) with "
              << (options.testing_parameters ? "testing" : "benchmark")
              << " FRI parameters"
#if defined(P3_DFT_GPU)
              << " [DFT=KitsuneGpuBowers]"
#else
              << " [DFT=Radix2Bowers]"
#endif
              << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
