#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_fri.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_sha256.hpp"
#include "p3_symmetric.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;

namespace {

using FieldHash = p3_symmetric::SerializingHasher<p3_sha256::Sha256>;
using Compress = p3_symmetric::CompressionFunctionFromHasher<
    p3_sha256::Sha256, 2, 32>;
using InputMmcs = p3_merkle_tree::MerkleTreeMmcs<
    BabyBear, std::uint8_t, FieldHash, Compress, 2, 32>;
using FriMmcs = p3_commit::ExtensionMmcs<BabyBear, 4, InputMmcs>;
using Pcs = p3_fri::TwoAdicFriPcs<BabyBear, p3_dft::Radix2Bowers,
                                  InputMmcs, FriMmcs>;
using ByteChallenger = p3_challenger::HashChallenger<
    std::uint8_t, p3_sha256::Sha256, 32>;
using Challenger =
    p3_challenger::SerializingChallenger32<BabyBear, ByteChallenger>;

static_assert(p3_commit::UnivariatePcs<Pcs, Challenge, Challenger>);

InputMmcs make_mmcs() {
  return InputMmcs(FieldHash(p3_sha256::Sha256{}),
                   Compress(p3_sha256::Sha256{}), 0);
}

Challenger make_challenger() {
  return Challenger::from_hasher({}, p3_sha256::Sha256{});
}

template <class T> T base_polynomial(T x, std::size_t column) {
  return T(BabyBear::from_integer(3 + column)) +
         x * BabyBear::from_integer(5 + 2 * column) +
         x * x * BabyBear::from_integer(7 + 3 * column);
}

p3_matrix::RowMajorMatrix<BabyBear> evaluations_on(
    const p3_field::TwoAdicMultiplicativeCoset<BabyBear> &domain,
    std::size_t width) {
  std::vector<BabyBear> values;
  values.reserve(domain.size() * width);
  for (const BabyBear point : domain.elements())
    for (std::size_t column = 0; column < width; ++column)
      values.push_back(base_polynomial(point, column));
  return p3_matrix::RowMajorMatrix<BabyBear>(std::move(values), width);
}

Challenge polynomial(Challenge x) {
  return Challenge::from_base(BabyBear::from_u32(3)) +
         x * BabyBear::from_u32(5) +
         x * x * BabyBear::from_u32(7) +
         x * x * x * BabyBear::from_u32(11);
}

std::vector<Challenge> bit_reversed_polynomial_evaluations(
    std::size_t log_size) {
  const std::size_t size = std::size_t{1} << log_size;
  const BabyBear generator = BabyBear::two_adic_generator(log_size);
  std::vector<Challenge> values;
  values.reserve(size);
  BabyBear point = BabyBear::one();
  for (std::size_t i = 0; i < size; ++i) {
    values.push_back(polynomial(Challenge::from_base(point)));
    point *= generator;
  }
  p3_util::reverse_slice_index_bits<Challenge>(values);
  return values;
}

} // namespace

TEST_CASE("FRI parameters mirror the security regime") {
  const p3_fri::FriParameters<int> parameters{
      .log_blowup = 1,
      .log_final_poly_len = 2,
      .max_log_arity = 3,
      .num_queries = 4,
      .commit_proof_of_work_bits = 5,
      .query_proof_of_work_bits = 6,
      .mmcs = 9};
  REQUIRE(parameters.blowup() == 2);
  REQUIRE(parameters.final_poly_len() == 4);
  REQUIRE(parameters.max_arity() == 8);
  REQUIRE(parameters.conjectured_soundness_bits() == 10);
  REQUIRE(parameters.security_regime() == p3_security::FriRegime{
      .log_blowup = 1,
      .num_queries = 4,
      .log_final_poly_len = 2,
      .max_log_arity = 3,
      .commit_pow_bits = 5,
      .query_pow_bits = 6});

  const auto benchmark = p3_fri::FriParameters<int>::new_benchmark(7);
  REQUIRE(benchmark.log_blowup == 1);
  REQUIRE(benchmark.num_queries == 100);
  REQUIRE(benchmark.query_proof_of_work_bits == 16);
  REQUIRE(benchmark.mmcs == 7);
}

TEST_CASE("FRI round arity stops at inputs targets and maximums") {
  REQUIRE(p3_fri::compute_log_arity_for_round(10, std::nullopt, 2, 3) == 3);
  REQUIRE(p3_fri::compute_log_arity_for_round(10, 8, 2, 3) == 2);
  REQUIRE(p3_fri::compute_log_arity_for_round(4, std::nullopt, 2, 3) == 2);
  REQUIRE_THROWS_AS(
      p3_fri::compute_log_arity_for_round(4, std::nullopt, 2, 0),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      p3_fri::compute_log_arity_for_round(2, std::nullopt, 2, 1),
      std::invalid_argument);
  REQUIRE_THROWS_AS(p3_fri::compute_log_arity_for_round(4, 4, 2, 1),
                    std::invalid_argument);
}

TEST_CASE("FRI barycentric interpolation reproduces a polynomial") {
  constexpr std::size_t log_size = 2;
  const BabyBear generator = BabyBear::two_adic_generator(log_size);
  std::array<BabyBear, 4> points{};
  std::array<Challenge, 4> values{};
  points[0] = BabyBear::one();
  for (std::size_t i = 1; i < points.size(); ++i)
    points[i] = points[i - 1] * generator;
  for (std::size_t i = 0; i < points.size(); ++i)
    values[i] = polynomial(Challenge::from_base(points[i]));

  const Challenge z = Challenge::generator();
  REQUIRE(p3_fri::lagrange_interpolate_at<BabyBear, Challenge>(
              points, values, z) == polynomial(z));
  REQUIRE(p3_fri::lagrange_interpolate_at<BabyBear, Challenge>(
              points, values, Challenge::from_base(points[2])) == values[2]);
  REQUIRE_THROWS_AS(
      (p3_fri::lagrange_interpolate_at<BabyBear, Challenge>(
          std::span<const BabyBear>(points).first(3), values, z)),
      std::invalid_argument);
}

TEST_CASE("binary FRI matrix folding agrees with row interpolation") {
  auto evaluations = bit_reversed_polynomial_evaluations(4);
  const p3_matrix::RowMajorMatrix<Challenge> matrix(std::move(evaluations), 2);
  const Challenge beta = Challenge::generator();
  const p3_fri::TwoAdicFriFolding<BabyBear, Challenge> folding;
  const auto folded = folding.fold_matrix(beta, 1, matrix);
  REQUIRE(folded.size() == matrix.height());
  for (std::size_t row = 0; row < matrix.height(); ++row)
    REQUIRE(folded[row] ==
            folding.fold_row(row, 3, 1, beta, matrix.row_slice(row)));
}

TEST_CASE("higher-arity FRI folding agrees with direct interpolation") {
  auto evaluations = bit_reversed_polynomial_evaluations(5);
  const p3_matrix::RowMajorMatrix<Challenge> matrix(std::move(evaluations), 4);
  const Challenge beta = Challenge::generator();
  const p3_fri::TwoAdicFriFolding<BabyBear, Challenge> folding;
  const auto folded = folding.fold_matrix(beta, 2, matrix);
  REQUIRE(folded.size() == matrix.height());
  for (std::size_t row = 0; row < matrix.height(); ++row)
    REQUIRE(folded[row] ==
            folding.fold_row(row, 3, 2, beta, matrix.row_slice(row)));
  REQUIRE_THROWS_AS(folding.fold_matrix(beta, 1, matrix),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(folding.fold_row(0, 3, 1, beta,
                                     std::span<const Challenge>{}),
                    std::invalid_argument);
}

TEST_CASE("TwoAdicFriPcs commits bit-reversed LDEs and recovers domains") {
  const InputMmcs input_mmcs = make_mmcs();
  const FriMmcs fri_mmcs(make_mmcs());
  const auto fri_parameters =
      p3_fri::FriParameters<FriMmcs>::new_testing(fri_mmcs, 0);
  const Pcs pcs(p3_dft::Radix2Bowers{}, input_mmcs, fri_parameters);
  const auto trace_domain = pcs.natural_domain_for_degree(8);
  auto source = evaluations_on(trace_domain, 2);
  auto [commitment, data] = pcs.commit({{trace_domain, source}});
  REQUIRE(commitment.num_roots() == 1);
  REQUIRE(p3_commit::get_max_height<InputMmcs, BabyBear>(input_mmcs,
                                                         data) == 32);

  const auto full_domain =
      *p3_field::TwoAdicMultiplicativeCoset<BabyBear>::new_(
          BabyBear::generator(), 5);
  const auto recovered_full =
      pcs.get_evaluations_on_domain(data, 0, full_domain);
  const auto expected_full = evaluations_on(full_domain, 2);
  REQUIRE(std::ranges::equal(p3_matrix::materialize(recovered_full).values(),
                             expected_full.values()));

  const auto small_domain =
      *p3_field::TwoAdicMultiplicativeCoset<BabyBear>::new_(
          BabyBear::generator(), 3);
  const auto recovered_small =
      pcs.get_evaluations_on_domain(data, 0, small_domain);
  REQUIRE(std::ranges::equal(p3_matrix::materialize(recovered_small).values(),
                             evaluations_on(small_domain, 2).values()));

  const auto shifted_domain =
      *p3_field::TwoAdicMultiplicativeCoset<BabyBear>::new_(
          BabyBear::from_u32(7), 3);
  const auto recovered_shifted =
      pcs.get_evaluations_on_domain(data, 0, shifted_domain);
  REQUIRE(std::ranges::equal(
      p3_matrix::materialize(recovered_shifted).values(),
      evaluations_on(shifted_domain, 2).values()));
  REQUIRE_THROWS_AS(pcs.get_evaluations_on_domain(data, 1, trace_domain),
                    std::out_of_range);
}

TEST_CASE("TwoAdicFriPcs validates committed LDE geometry") {
  const InputMmcs input_mmcs = make_mmcs();
  const FriMmcs fri_mmcs(make_mmcs());
  const Pcs pcs(p3_dft::Radix2Bowers{}, input_mmcs,
                p3_fri::FriParameters<FriMmcs>::new_testing(fri_mmcs, 0));
  REQUIRE_THROWS_AS(
      pcs.commit_ldes({p3_matrix::RowMajorMatrix<BabyBear>::column(
          {BabyBear::one(), BabyBear::one()})}),
      std::invalid_argument);
  REQUIRE_THROWS_AS(pcs.natural_domain_for_degree(3),
                    std::invalid_argument);
}

TEST_CASE("FRI commit and query phases prove a low-degree codeword") {
  const FriMmcs fri_mmcs(make_mmcs());
  auto parameters =
      p3_fri::FriParameters<FriMmcs>::new_testing(fri_mmcs, 0);
  const p3_fri::TwoAdicFriFolding<BabyBear, Challenge> folding;
  auto input = bit_reversed_polynomial_evaluations(4);
  auto [input_commitment, input_data] = fri_mmcs.commit(
      std::vector<p3_matrix::RowMajorMatrix<Challenge>>{
          p3_matrix::RowMajorMatrix<Challenge>::column(input)});

  auto prover_challenger = make_challenger();
  prover_challenger.observe(input_commitment);
  static_cast<void>(prover_challenger.sample<Challenge>());
  auto proof = p3_fri::prove_fri<BabyBear, Challenge>(
      folding, parameters, {input}, prover_challenger, 4,
      p3_dft::Radix2Bowers{},
      [&](std::span<const std::size_t> indices) {
        auto [values, opening] =
            fri_mmcs.open_multi_batch(indices, input_data);
        return p3_fri::BatchMultiOpening<Challenge, FriMmcs>{
            std::move(values), std::move(opening)};
      });
  REQUIRE(proof.commit_phase_commits.size() == 2);
  REQUIRE(proof.commit_phase_openings.size() == 2);
  REQUIRE(proof.final_poly.size() == 1);

  auto verify = [&](const auto &candidate) {
    auto verifier_challenger = make_challenger();
    verifier_challenger.observe(input_commitment);
    return p3_fri::verify_fri<BabyBear, Challenge>(
        folding, parameters, candidate, verifier_challenger,
        [&](std::span<const std::size_t> indices,
            const p3_fri::BatchMultiOpening<Challenge, FriMmcs> &opening,
            Challenge, std::size_t log_height)
            -> std::expected<p3_fri::FriReducedOpenings<Challenge>,
                             p3_fri::FriError> {
          const std::array dimensions{
              p3_matrix::Dimensions{1, std::size_t{1} << log_height}};
          const auto authenticated = fri_mmcs.verify_multi_batch(
              input_commitment, dimensions, indices,
              opening.opened_values, opening.opening_proof);
          if (!authenticated)
            return std::unexpected(p3_fri::FriError{
                p3_fri::FriErrorCode::InvalidInputShape});
          p3_fri::FriReducedOpenings<Challenge> reduced;
          reduced.reserve(indices.size());
          for (const auto &query : opening.opened_values)
            reduced.push_back({{log_height, query.at(0).at(0)}});
          return reduced;
        });
  };
  REQUIRE(verify(proof).has_value());

  auto bad_sibling = proof;
  bad_sibling.commit_phase_openings[0].sibling_values[0][0] +=
      Challenge::one();
  const auto bad_sibling_result = verify(bad_sibling);
  REQUIRE_FALSE(bad_sibling_result);
  REQUIRE((bad_sibling_result.error().code ==
               p3_fri::FriErrorCode::FinalPolynomialMismatch ||
           bad_sibling_result.error().code ==
               p3_fri::FriErrorCode::CommitPhaseMmcsError));

  auto bad_arity = proof;
  bad_arity.commit_phase_openings[0].log_arity = 0;
  const auto bad_arity_result = verify(bad_arity);
  REQUIRE_FALSE(bad_arity_result);
  REQUIRE(bad_arity_result.error().code ==
          p3_fri::FriErrorCode::InvalidLogArity);
}

TEST_CASE("TwoAdicFriPcs opens and verifies multiple polynomial values") {
  const InputMmcs input_mmcs = make_mmcs();
  const FriMmcs fri_mmcs(make_mmcs());
  const Pcs pcs(p3_dft::Radix2Bowers{}, input_mmcs,
                p3_fri::FriParameters<FriMmcs>::new_testing(fri_mmcs, 0));
  const auto domain = pcs.natural_domain_for_degree(8);
  auto [commitment, data] =
      pcs.commit({{domain, evaluations_on(domain, 2)}});
  const Challenge first = Challenge::generator();
  const Challenge second = first + BabyBear::one();

  auto prover_challenger = make_challenger();
  prover_challenger.observe(commitment);
  auto [opened, proof] = pcs.open<Challenge>(
      {p3_commit::ProverOpeningRound<Pcs::ProverData, Challenge>{
          &data, {{first, second}}}},
      prover_challenger);
  REQUIRE(opened.size() == 1);
  REQUIRE(opened[0].size() == 1);
  REQUIRE(opened[0][0].size() == 2);
  REQUIRE(opened[0][0][0] ==
          std::vector<Challenge>{base_polynomial(first, 0),
                                 base_polynomial(first, 1)});
  REQUIRE(opened[0][0][1] ==
          std::vector<Challenge>{base_polynomial(second, 0),
                                 base_polynomial(second, 1)});

  p3_commit::VerifierOpeningRound<Pcs::Domain, Pcs::Commitment,
                                  Challenge>
      claim{commitment,
            {{domain,
              {{first, opened[0][0][0]},
               {second, opened[0][0][1]}}}}};
  auto verifier_challenger = make_challenger();
  verifier_challenger.observe(commitment);
  REQUIRE(pcs.verify<Challenge>({claim}, proof, verifier_challenger)
              .has_value());

  claim.openings[0].second[0].second[0] += Challenge::one();
  auto bad_challenger = make_challenger();
  bad_challenger.observe(commitment);
  const auto rejected =
      pcs.verify<Challenge>({claim}, proof, bad_challenger);
  REQUIRE_FALSE(rejected);
}

TEST_CASE("TwoAdicFriPcs rolls mixed-height batches into one FRI proof") {
  const InputMmcs input_mmcs = make_mmcs();
  const FriMmcs fri_mmcs(make_mmcs());
  const Pcs pcs(p3_dft::Radix2Bowers{}, input_mmcs,
                p3_fri::FriParameters<FriMmcs>::new_testing(fri_mmcs, 0));
  const auto large_domain = pcs.natural_domain_for_degree(8);
  const auto small_domain = pcs.natural_domain_for_degree(4);
  auto [commitment, data] = pcs.commit(
      {{large_domain, evaluations_on(large_domain, 2)},
       {small_domain, evaluations_on(small_domain, 1)}});
  const Challenge first = Challenge::generator();
  const Challenge second = first + BabyBear::from_u32(9);

  auto prover_challenger = make_challenger();
  prover_challenger.observe(commitment);
  auto [opened, proof] = pcs.open<Challenge>(
      {p3_commit::ProverOpeningRound<Pcs::ProverData, Challenge>{
          &data, {{first}, {second}}}},
      prover_challenger);
  REQUIRE(proof.commit_phase_commits.size() == 3);

  p3_commit::VerifierOpeningRound<Pcs::Domain, Pcs::Commitment,
                                  Challenge>
      claim{commitment,
            {{large_domain, {{first, opened[0][0][0]}}},
             {small_domain, {{second, opened[0][1][0]}}}}};
  auto verifier_challenger = make_challenger();
  verifier_challenger.observe(commitment);
  REQUIRE(pcs.verify<Challenge>({claim}, proof, verifier_challenger)
              .has_value());
}
