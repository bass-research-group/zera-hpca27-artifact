#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_commit.hpp"

#include <expected>
#include <string>

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using Domain = p3_field::TwoAdicMultiplicativeCoset<BabyBear>;

namespace {

struct MockMmcs {};

template <class M> struct MockData { std::vector<M> matrices; };

std::size_t effective_row(std::size_t index, std::size_t max_height,
                          std::size_t height) {
  const auto max_bits = p3_util::log2_ceil_usize(max_height);
  const auto bits = p3_util::log2_ceil_usize(height);
  return index >> (max_bits - bits);
}

struct DummyChallenger {};
struct MockPcs {};
struct MockMmcsApi;

} // namespace

namespace p3_commit {

template <> struct mmcs_traits<MockMmcs, BabyBear> {
  template <class M> using ProverData = MockData<M>;
  using Commitment = std::size_t;
  using Proof = std::size_t;
  using MultiProof = std::vector<std::size_t>;
  using Error = std::string;
};

template <> struct mmcs_traits<MockMmcsApi, BabyBear>
    : mmcs_traits<MockMmcs, BabyBear> {};

template <> struct pcs_traits<MockPcs, Challenge, DummyChallenger> {
  using Domain = ::Domain;
  using Commitment = std::size_t;
  using ProverData = std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<BabyBear>>>;
  using EvaluationsOnDomain = p3_matrix::RowMajorMatrixView<BabyBear>;
  using Proof = std::size_t;
  using Error = std::string;
  inline static constexpr bool ZK = false;
};

} // namespace p3_commit

namespace {

template <p3_matrix::Matrix M>
auto mock_commit(std::vector<M> matrices) {
  std::size_t count = 0;
  for (const auto &matrix : matrices) count += matrix.width() * matrix.height();
  return std::pair{count, MockData<M>{std::move(matrices)}};
}

} // namespace

template <p3_matrix::Matrix M>
  requires std::same_as<p3_matrix::matrix_value_t<M>, BabyBear>
auto commit_impl(const MockMmcs &, std::vector<M> matrices) {
  return mock_commit(std::move(matrices));
}

// The mock uses members to exercise the same API concrete MMCS implementations use.
namespace {
struct MockMmcsApi : MockMmcs {
  template <p3_matrix::Matrix M>
  auto commit(std::vector<M> matrices) const { return mock_commit(std::move(matrices)); }

  template <p3_matrix::Matrix M>
  p3_commit::BatchOpening<BabyBear, MockMmcsApi> open_batch(
      std::size_t index, const MockData<M> &data) const {
    std::size_t max_height = 0;
    for (const auto &matrix : data.matrices)
      max_height = std::max(max_height, matrix.height());
    std::vector<std::vector<BabyBear>> rows;
    for (const auto &matrix : data.matrices)
      rows.push_back(p3_matrix::row(
          matrix, effective_row(index, max_height, matrix.height())));
    return {std::move(rows), index};
  }

  template <p3_matrix::Matrix M>
  std::vector<const M *> get_matrices(const MockData<M> &data) const {
    std::vector<const M *> result;
    for (const auto &matrix : data.matrices) result.push_back(&matrix);
    return result;
  }

  std::expected<void, std::string> verify_batch(
      const std::size_t &, std::span<const p3_matrix::Dimensions> dimensions,
      std::size_t index,
      p3_commit::BatchOpeningRef<BabyBear, MockMmcsApi> opening) const {
    if (opening.opening_proof != index ||
        opening.opened_values.size() != dimensions.size())
      return std::unexpected("bad opening");
    for (std::size_t i = 0; i < dimensions.size(); ++i)
      if (opening.opened_values[i].size() != dimensions[i].width)
        return std::unexpected("bad width");
    return {};
  }

  template <p3_matrix::Matrix M>
  auto open_multi_batch(std::span<const std::size_t> indices,
                        const MockData<M> &data) const {
    std::vector<std::vector<std::vector<BabyBear>>> values;
    for (std::size_t index : indices)
      values.push_back(open_batch(index, data).opened_values);
    return std::pair{std::move(values),
                     std::vector<std::size_t>(indices.begin(), indices.end())};
  }

  std::expected<void, std::string> verify_multi_batch(
      const std::size_t &commitment,
      std::span<const p3_matrix::Dimensions> dimensions,
      std::span<const std::size_t> indices,
      std::span<const std::vector<std::vector<BabyBear>>> values,
      const std::vector<std::size_t> &proof) const {
    if (!std::ranges::equal(indices, proof) || values.size() != indices.size())
      return std::unexpected("bad multi proof");
    for (std::size_t i = 0; i < indices.size(); ++i) {
      p3_commit::BatchOpening<BabyBear, MockMmcsApi> opening{values[i], indices[i]};
      auto result = verify_batch(commitment, dimensions, indices[i], opening);
      if (!result) return result;
    }
    return {};
  }
};
} // namespace

namespace {

using PcsTraits = p3_commit::pcs_traits<MockPcs, Challenge, DummyChallenger>;

struct MockPcsApi : MockPcs {
  Domain natural_domain_for_degree(std::size_t degree) const {
    return *Domain::new_(BabyBear::one(), p3_util::log2_ceil_usize(degree));
  }
  std::size_t log_max_lde_height() const { return 27; }
  auto commit(std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<BabyBear>>> evals) const {
    std::size_t count = 0;
    for (const auto &[domain, matrix] : evals) count += domain.size() * matrix.width();
    return std::pair{count, std::move(evals)};
  }
  auto get_quotient_ldes(
      std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<BabyBear>>> evals,
      std::size_t) const {
    std::vector<p3_matrix::RowMajorMatrix<BabyBear>> result;
    for (auto &[domain, matrix] : evals) {
      static_cast<void>(domain);
      result.push_back(std::move(matrix));
    }
    return result;
  }
  auto commit_ldes(std::vector<p3_matrix::RowMajorMatrix<BabyBear>> ldes) const {
    std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<BabyBear>>> evals;
    for (auto &matrix : ldes)
      evals.emplace_back(natural_domain_for_degree(matrix.height()), std::move(matrix));
    return commit(std::move(evals));
  }
  p3_matrix::RowMajorMatrixView<BabyBear> get_evaluations_on_domain(
      const PcsTraits::ProverData &data, std::size_t index, Domain) const {
    return data.at(index).second.as_view();
  }
  auto open(std::vector<p3_commit::ProverOpeningRound<PcsTraits::ProverData, Challenge>> rounds,
            DummyChallenger &) const {
    return std::pair{p3_commit::OpenedValues<Challenge>(rounds.size()), std::size_t{7}};
  }
  std::expected<void, std::string> verify(
      std::vector<p3_commit::VerifierOpeningRound<Domain, std::size_t, Challenge>>,
      const std::size_t &proof, DummyChallenger &) const {
    if (proof != 7) return std::unexpected("bad PCS proof");
    return {};
  }
};

} // namespace

namespace p3_commit {
template <> struct pcs_traits<MockPcsApi, Challenge, DummyChallenger>
    : pcs_traits<MockPcs, Challenge, DummyChallenger> {};
} // namespace p3_commit

static_assert(p3_commit::PolynomialSpace<Domain>);
static_assert(p3_commit::MmcsFor<MockMmcsApi, BabyBear,
              p3_matrix::RowMajorMatrix<BabyBear>>);
static_assert(p3_commit::MmcsFor<
              p3_commit::ExtensionMmcs<BabyBear, 4, MockMmcsApi>, Challenge,
              p3_matrix::RowMajorMatrix<Challenge>>);
static_assert(p3_commit::UnivariatePcs<MockPcsApi, Challenge, DummyChallenger>);

TEST_CASE("two-adic polynomial spaces split domains and interleaved evaluations") {
  const Domain domain = *Domain::new_(BabyBear::one(), 3);
  auto chunks = p3_commit::split_domains(domain, 2);
  REQUIRE(chunks.size() == 2);
  REQUIRE(chunks[0].size() == 4);
  REQUIRE(chunks[0].element(0) == domain.element(0));
  REQUIRE(chunks[1].element(0) == domain.element(1));

  std::vector<BabyBear> values;
  for (std::uint32_t i = 0; i < 16; ++i)
    values.push_back(BabyBear::from_u32(i));
  const p3_matrix::RowMajorMatrix<BabyBear> matrix(std::move(values), 2);
  auto split = p3_commit::split_evals(domain, 2, matrix);
  REQUIRE(std::ranges::equal(split[0].row_slice(1), matrix.row_slice(2)));
  REQUIRE(std::ranges::equal(split[1].row_slice(2), matrix.row_slice(5)));
  REQUIRE(p3_commit::first_point(domain) == BabyBear::one());
  REQUIRE(*p3_commit::next_point(domain, BabyBear::one()) ==
          domain.subgroup_generator());
  REQUIRE_FALSE(p3_commit::try_create_disjoint_domain(
      domain, (std::size_t{1} << 27) + 1));
}

TEST_CASE("two-adic selectors and interpolation match their defining identities") {
  const Domain subgroup = *Domain::new_(BabyBear::one(), 3);
  const BabyBear point = BabyBear::from_u32(12345);
  const auto selectors = p3_commit::selectors_at_point(subgroup, point);
  const BabyBear z = p3_commit::vanishing_poly_at_point(subgroup, point);
  REQUIRE(selectors.inv_vanishing * z == BabyBear::one());
  REQUIRE(selectors.is_first_row * (point - BabyBear::one()) == z);
  REQUIRE(selectors.is_last_row *
              (point - subgroup.subgroup_generator().inverse()) == z);

  std::vector<BabyBear> evals;
  for (BabyBear x : subgroup.elements()) evals.push_back(x.square() + BabyBear::from_u32(3));
  REQUIRE(p3_commit::evaluate_polynomial_at(
              subgroup, std::span<const BabyBear>(evals), point) ==
          point.square() + BabyBear::from_u32(3));
  REQUIRE(p3_commit::evaluate_polynomial_at(
              subgroup, std::span<const BabyBear>(evals), subgroup.element(5)) ==
          evals[5]);

  const Domain coset = p3_commit::create_disjoint_domain(subgroup, 16);
  const auto on_coset = p3_commit::selectors_on_coset(subgroup, coset);
  REQUIRE(on_coset.is_first_row.size() == coset.size());
  for (std::size_t i = 0; i < coset.size(); ++i) {
    const BabyBear x = coset.element(i);
    REQUIRE(on_coset.inv_vanishing[i] *
                p3_commit::vanishing_poly_at_point(subgroup, x) == BabyBear::one());
  }
}

TEST_CASE("periodic columns batch evaluation and compact LDE indexing agree") {
  const Domain trace = *Domain::new_(BabyBear::one(), 3);
  const Domain lde = *Domain::new_(BabyBear::generator(), 4);
  const std::vector<std::vector<BabyBear>> columns{
      {BabyBear::from_u32(1), BabyBear::from_u32(2)},
      {BabyBear::from_u32(3), BabyBear::from_u32(4),
       BabyBear::from_u32(5), BabyBear::from_u32(6)}};
  const BabyBear point = BabyBear::from_u32(17);
  auto batch = p3_commit::TwoAdicPeriodicEvaluator::eval_at_point(
      std::span<const std::vector<BabyBear>>(columns), trace, point);
  for (std::size_t i = 0; i < columns.size(); ++i)
    REQUIRE(batch[i] == p3_commit::evaluate_periodic_column_at(
        trace, std::span<const BabyBear>(columns[i]), point));

  auto table = p3_commit::TwoAdicPeriodicEvaluator::eval_on_lde(
      std::span<const std::vector<BabyBear>>(columns), trace, lde);
  REQUIRE(table.width() == 2);
  REQUIRE(table.height() == 8);
  REQUIRE_FALSE(table.is_empty());
  REQUIRE(table.get(1, 0) == table.get(9, 0));
  REQUIRE_THROWS_AS(p3_commit::NoPeriodicEvaluator::eval_on_lde(
      std::span<const std::vector<BabyBear>>(columns), trace, lde),
      std::invalid_argument);
  const std::vector<std::vector<BabyBear>> invalid{{BabyBear::one(),
      BabyBear::from_u32(2), BabyBear::from_u32(3)}};
  REQUIRE_THROWS_AS(p3_commit::TwoAdicPeriodicEvaluator::eval_on_lde(
      std::span<const std::vector<BabyBear>>(invalid), trace, lde),
      std::invalid_argument);
}

TEST_CASE("MMCS batch semantics enforce verifier-known widths") {
  MockMmcsApi scheme;
  std::vector<p3_matrix::RowMajorMatrix<BabyBear>> matrices;
  matrices.emplace_back(std::vector<BabyBear>{BabyBear::from_u32(1), BabyBear::from_u32(2),
      BabyBear::from_u32(3), BabyBear::from_u32(4)}, 1);
  matrices.emplace_back(std::vector<BabyBear>{BabyBear::from_u32(10), BabyBear::from_u32(11),
      BabyBear::from_u32(12), BabyBear::from_u32(13)}, 2);
  auto [commitment, data] = scheme.commit(std::move(matrices));
  auto opening = scheme.open_batch(3, data);
  REQUIRE(opening.opened_values[0][0] == BabyBear::from_u32(4));
  REQUIRE(opening.opened_values[1] ==
          std::vector<BabyBear>{BabyBear::from_u32(12), BabyBear::from_u32(13)});
  const std::array dimensions{p3_matrix::Dimensions{1, 4},
                              p3_matrix::Dimensions{2, 2}};
  REQUIRE(scheme.verify_batch(commitment, dimensions, 3, opening));
  opening.opened_values[1].pop_back();
  REQUIRE_FALSE(scheme.verify_batch(commitment, dimensions, 3, opening));

  const std::array<std::size_t, 2> indices{0, 3};
  auto [values, proof] = scheme.open_multi_batch(indices, data);
  REQUIRE(scheme.verify_multi_batch(commitment, dimensions, indices, values, proof));
  proof[1] = 2;
  REQUIRE_FALSE(scheme.verify_multi_batch(commitment, dimensions, indices, values, proof));
}

TEST_CASE("extension MMCS flattens widths and reconstructs opened rows") {
  p3_commit::ExtensionMmcs<BabyBear, 4, MockMmcsApi> scheme(MockMmcsApi{});
  const Challenge a(std::array<BabyBear, 4>{BabyBear::from_u32(1), BabyBear::from_u32(2),
      BabyBear::from_u32(3), BabyBear::from_u32(4)});
  const Challenge b(std::array<BabyBear, 4>{BabyBear::from_u32(5), BabyBear::from_u32(6),
      BabyBear::from_u32(7), BabyBear::from_u32(8)});
  std::vector<p3_matrix::RowMajorMatrix<Challenge>> matrices;
  matrices.emplace_back(std::vector<Challenge>{a, b}, 1);
  auto [commitment, data] = scheme.commit(std::move(matrices));
  REQUIRE(commitment == 8);
  auto opening = scheme.open_batch(1, data);
  REQUIRE(opening.opened_values == std::vector<std::vector<Challenge>>{{b}});
  const std::array dimensions{p3_matrix::Dimensions{1, 2}};
  REQUIRE(scheme.verify_batch(commitment, dimensions, 1, opening));
  const std::array wrong_dimensions{p3_matrix::Dimensions{2, 2}};
  REQUIRE_FALSE(scheme.verify_batch(commitment, wrong_dimensions, 1, opening));
  const std::array<std::size_t, 2> indices{0, 1};
  auto [multi_values, multi_proof] = scheme.open_multi_batch(indices, data);
  REQUIRE(multi_values[0] == std::vector<std::vector<Challenge>>{{a}});
  REQUIRE(multi_values[1] == std::vector<std::vector<Challenge>>{{b}});
  REQUIRE(scheme.verify_multi_batch(commitment, dimensions, indices,
                                    multi_values, multi_proof));
}

TEST_CASE("univariate PCS indices and quotient splitting preserve Rust ordering") {
  REQUIRE(p3_commit::trace_opening_index<MockPcsApi, Challenge, DummyChallenger> == 0);
  REQUIRE(p3_commit::quotient_opening_index<MockPcsApi, Challenge, DummyChallenger> == 1);
  MockPcsApi pcs;
  const Domain domain = *Domain::new_(BabyBear::one(), 2);
  p3_matrix::RowMajorMatrix<BabyBear> evaluations(
      {BabyBear::from_u32(1), BabyBear::from_u32(2),
       BabyBear::from_u32(3), BabyBear::from_u32(4)}, 1);
  auto [commitment, data] = p3_commit::commit_quotient<
      MockPcsApi, Challenge, DummyChallenger>(pcs, domain, evaluations, 2);
  REQUIRE(commitment == 4);
  REQUIRE(data.size() == 2);
  const std::array expected{BabyBear::from_u32(1), BabyBear::from_u32(3)};
  REQUIRE(std::ranges::equal(data[0].second.values(), expected));
  const auto domain_view = pcs.get_evaluations_on_domain(data, 0, data[0].first);
  REQUIRE(std::ranges::equal(domain_view.values(), expected));

  DummyChallenger challenger;
  std::vector<p3_commit::ProverOpeningRound<PcsTraits::ProverData, Challenge>> rounds{
      {&data, {{Challenge::from_base(BabyBear::from_u32(9))}}}};
  auto [opened, proof] = p3_commit::open_with_preprocessing<
      MockPcsApi, Challenge, DummyChallenger>(pcs, std::move(rounds), challenger,
                                              false);
  REQUIRE(opened.size() == 1);
  std::vector<p3_commit::VerifierOpeningRound<Domain, std::size_t, Challenge>> verify_rounds;
  REQUIRE(pcs.verify(std::move(verify_rounds), proof, challenger));
  proof = 8;
  REQUIRE_FALSE(pcs.verify({}, proof, challenger));
  REQUIRE_FALSE(p3_commit::get_opt_randomization_poly_commitment<
      MockPcsApi, Challenge, DummyChallenger>(pcs, {domain}));
}
