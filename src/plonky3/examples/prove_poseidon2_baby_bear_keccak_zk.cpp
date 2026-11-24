#include "p3_baby_bear.hpp"
#include "p3_challenger.hpp"
#include "p3_fri.hpp"
#include "p3_keccak.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_poseidon2_air.hpp"
#include "p3_symmetric.hpp"
#include "p3_uni_stark.hpp"

#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;

// A compact dependency-free generator for deterministic example data. Like
// Rust SmallRng, this is fast but is not suitable for production hiding.
class Xoshiro256PlusPlus {
public:
  using result_type = std::uint64_t;

  explicit Xoshiro256PlusPlus(std::uint64_t seed) {
    for (auto &word : state_)
      word = splitmix64(seed);
  }

  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return UINT64_MAX; }

  Xoshiro256PlusPlus fork() { return Xoshiro256PlusPlus((*this)()); }

  result_type operator()() {
    const result_type result = std::rotl(state_[0] + state_[3], 23) + state_[0];
    const result_type shifted = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= shifted;
    state_[3] = std::rotl(state_[3], 45);
    return result;
  }

private:
  static result_type splitmix64(result_type &state) {
    result_type value = (state += UINT64_C(0x9e3779b97f4a7c15));
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
  }

  std::array<result_type, 4> state_{};
};

using U64Hash = p3_symmetric::PaddingFreeSponge<p3_keccak::KeccakF, 25, 17, 4>;
using FieldHash = p3_symmetric::SerializingHasher<U64Hash, std::uint64_t>;
using Compress = p3_symmetric::CompressionFunctionFromHasher<U64Hash, 2, 4>;
using PlainMmcs = p3_merkle_tree::MerkleTreeMmcs<BabyBear, std::uint64_t,
                                                 FieldHash, Compress, 2, 4>;
using Rng = Xoshiro256PlusPlus;
using ValMmcs =
    p3_merkle_tree::MerkleTreeHidingMmcs<BabyBear, PlainMmcs, Rng, 4>;
using ChallengeMmcs = p3_commit::ExtensionMmcs<BabyBear, 4, ValMmcs>;
using Pcs = p3_fri::HidingFriPcs<BabyBear, p3_dft::Radix2Bowers, ValMmcs,
                                 ChallengeMmcs, Rng>;
using ByteHash = p3_keccak::Keccak256Hash;
using ByteChallenger =
    p3_challenger::HashChallenger<std::uint8_t, ByteHash, 32>;
using Challenger =
    p3_challenger::SerializingChallenger32<BabyBear, ByteChallenger>;
using Config = p3_uni_stark::StarkConfig<Pcs, Challenge, Challenger>;
using Air = p3_poseidon2_air::VectorizedPoseidon2Air<
    BabyBear, p3_baby_bear::GenericPoseidon2LinearLayersBabyBear>;

constexpr std::size_t BENCHMARK_ROWS = std::size_t{1} << 16;

struct Options {
  std::size_t rows = BENCHMARK_ROWS;
  bool testing = false;
  std::uint64_t seed = 1;
};

template <class T>
T parse_integer(std::string_view value, std::string_view name) {
  T result{};
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc{} || end != value.data() + value.size())
    throw std::invalid_argument(std::string(name) + " must be an integer");
  return result;
}

Options parse_options(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument(argv[i]);
    if (argument == "--testing") {
      options.testing = true;
    } else if (argument == "--rows" || argument == "--seed") {
      if (++i == argc)
        throw std::invalid_argument(std::string(argument) +
                                    " requires a value");
      if (argument == "--rows")
        options.rows = parse_integer<std::size_t>(argv[i], "rows");
      else
        options.seed = parse_integer<std::uint64_t>(argv[i], "seed");
    } else if (argument.starts_with("--rows=")) {
      options.rows = parse_integer<std::size_t>(argument.substr(7), "rows");
    } else if (argument.starts_with("--seed=")) {
      options.seed = parse_integer<std::uint64_t>(argument.substr(7), "seed");
    } else {
      throw std::invalid_argument("unknown argument");
    }
  }
  if (!std::has_single_bit(options.rows))
    throw std::invalid_argument(
        "rows must be a nonzero power of two so permutations are "
        "VECTOR_LEN times a power of two");
  return options;
}

PlainMmcs plain_mmcs() {
  const U64Hash hasher(p3_keccak::KeccakF{});
  return PlainMmcs(FieldHash(hasher), Compress(hasher), 0);
}

ValMmcs hiding_mmcs(std::uint64_t seed) {
  return ValMmcs(plain_mmcs(), Rng(seed));
}

Config make_config(const Options &options) {
  ValMmcs values = hiding_mmcs(options.seed);
  ChallengeMmcs challenges(
      hiding_mmcs(options.seed ^ UINT64_C(0x9e3779b97f4a7c15)));
  auto fri =
      options.testing
          ? p3_fri::FriParameters<ChallengeMmcs>::new_testing_zk(challenges, 0)
          : p3_fri::FriParameters<ChallengeMmcs>::new_benchmark_zk(challenges);
  Pcs pcs(p3_dft::Radix2Bowers{}, std::move(values), std::move(fri), 4,
          Rng(options.seed));
  return Config(std::move(pcs), Challenger::from_hasher({}, ByteHash{}));
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = parse_options(argc, argv);
    Config config = make_config(options);
    Rng witness_rng(options.seed);
    const auto constants =
        p3_poseidon2_air::RoundConstants<BabyBear>::from_rng(witness_rng);
    const Air air(constants);
    const std::size_t permutations =
        options.rows * p3_poseidon2_air::VECTOR_LEN;

    const auto trace_start = std::chrono::steady_clock::now();
    auto trace = p3_poseidon2_air::generate_vectorized_trace_rows<
        BabyBear, p3_baby_bear::GenericPoseidon2LinearLayersBabyBear>(
        p3_poseidon2_air::random_inputs<BabyBear>(permutations, witness_rng),
        constants, config.pcs().inner().fri().log_blowup);
    std::cout << "permutations: " << permutations << '\n';
    std::cout << "trace: " << trace.height() << " x " << trace.width() << " ("
              << seconds_since(trace_start) << " s)\n";

    const auto prove_start = std::chrono::steady_clock::now();
    const auto proof = p3_uni_stark::prove(config, air, std::move(trace));
    std::cout << "prove: " << seconds_since(prove_start) << " s\n";

    const auto verify_start = std::chrono::steady_clock::now();
    const auto result = p3_uni_stark::verify(config, air, proof);
    std::cout << "verify: " << seconds_since(verify_start) << " s\n";
    if (!result) {
      std::cerr << "verification failed (code "
                << static_cast<int>(result.error().code) << ")\n";
      return 1;
    }
    std::cout << "verified hiding BabyBear/Poseidon2 proof with "
              << (options.testing ? "testing" : "benchmark")
              << " FRI parameters; deterministic seed " << options.seed
              << " is for tests/examples only, not production privacy\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
