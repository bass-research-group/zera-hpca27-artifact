#pragma once

#include "p3_commit.hpp"
#include "p3_dft.hpp"
#include "p3_fri/config.hpp"
#include "p3_fri/protocol.hpp"
#include "p3_matrix.hpp"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace p3_fri {

template <p3_field::TwoAdicField Val, class Dft, class InputMmcs,
          class FriMmcs>
class TwoAdicFriPcs {
 public:
  using Domain = p3_field::TwoAdicMultiplicativeCoset<Val>;
  using InputTraits = p3_commit::mmcs_traits<InputMmcs, Val>;
  using Commitment = typename InputTraits::Commitment;
  using LdeMatrix = p3_dft::LdeMatrixForT<Dft, Val>;
  using ProverData = typename InputTraits::template ProverData<
      LdeMatrix>;

  TwoAdicFriPcs(Dft dft, InputMmcs mmcs, FriParameters<FriMmcs> fri)
      : dft_(std::move(dft)), mmcs_(std::move(mmcs)),
        fri_(std::move(fri)) {}

  [[nodiscard]] Domain natural_domain_for_degree(std::size_t degree) const {
    const auto domain = Domain::new_(
        p3_field::one<Val>(),
        p3_util::log2_strict_usize_or_throw(degree));
    if (!domain)
      throw std::invalid_argument("degree exceeds field two-adicity");
    return *domain;
  }
  [[nodiscard]] constexpr std::size_t log_max_lde_height() const {
    return p3_field::field_traits<Val>::TWO_ADICITY;
  }

  auto commit(std::vector<std::pair<Domain,
                                    p3_matrix::RowMajorMatrix<Val>>>
                  evaluations) const
      -> std::pair<Commitment, ProverData> {
    const bool profile = std::getenv("P3_PROFILE") != nullptr;
    double lde_seconds = 0;
    double bit_reverse_seconds = 0;
    std::vector<LdeMatrix> ldes;
    ldes.reserve(evaluations.size());
    for (auto &[domain, matrix] : evaluations) {
      if (domain.size() != matrix.height())
        throw std::invalid_argument(
            "FRI evaluation matrix does not match its domain");
      const Val shift = Val::generator() / domain.shift();
      auto start = std::chrono::steady_clock::now();
      auto lde = dft_.coset_lde_batch_bit_reversed(
          std::move(matrix), fri_.log_blowup, shift);
      lde_seconds += std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start)
                         .count();
      start = std::chrono::steady_clock::now();
      ldes.push_back(std::move(lde));
      bit_reverse_seconds += std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
    }
    const auto mmcs_start = std::chrono::steady_clock::now();
    auto result = mmcs_.commit(std::move(ldes));
    if (profile)
      std::cerr << "profile inner commit LDE: " << lde_seconds
                << " s\nprofile inner commit bit reverse: "
                << bit_reverse_seconds << " s\nprofile inner commit MMCS: "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - mmcs_start)
                       .count()
                << " s\n";
    return result;
  }

  template <class Matrix>
  auto commit_one(Domain domain, Matrix matrix) const
      -> std::pair<Commitment, ProverData>
    requires requires(Dft dft, Matrix value) {
      value.height();
      value.width();
      dft.coset_lde_batch_bit_reversed(
          std::move(value), std::size_t{}, Val{});
    }
  {
    if (domain.size() != matrix.height())
      throw std::invalid_argument(
          "FRI evaluation matrix does not match its domain");
    const bool profile = std::getenv("P3_PROFILE") != nullptr;
    const auto lde_start = std::chrono::steady_clock::now();
    auto lde = dft_.coset_lde_batch_bit_reversed(
        std::move(matrix), fri_.log_blowup,
        Val::generator() / domain.shift());
    const double lde_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - lde_start)
            .count();
    std::vector<LdeMatrix> ldes;
    ldes.push_back(std::move(lde));
    const auto mmcs_start = std::chrono::steady_clock::now();
    auto result = mmcs_.commit(std::move(ldes));
    if (profile)
      std::cerr << "profile inner commit LDE: " << lde_seconds
                << " s\nprofile inner commit bit reverse: 0 s\n"
                   "profile inner commit MMCS: "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - mmcs_start)
                       .count()
                << " s\n";
    return result;
  }

  auto commit_ldes(
      std::vector<p3_matrix::RowMajorMatrix<Val>> ldes) const
      -> std::pair<Commitment, ProverData> {
    const std::size_t minimum = fri_.blowup();
    for (const auto &lde : ldes)
      if (lde.height() < minimum ||
          !p3_util::log2_strict_usize(lde.height()))
        throw std::invalid_argument(
            "FRI LDE height must be a power of two at least the blowup");
    if constexpr (std::same_as<LdeMatrix,
                               p3_matrix::RowMajorMatrix<Val>>) {
      return mmcs_.commit(std::move(ldes));
    } else {
      std::vector<LdeMatrix> wrapped;
      wrapped.reserve(ldes.size());
      for (auto &lde : ldes)
        wrapped.emplace_back(std::move(lde));
      return mmcs_.commit(std::move(wrapped));
    }
  }

  std::vector<p3_matrix::RowMajorMatrix<Val>> get_quotient_ldes(
      std::vector<std::pair<Domain,
                            p3_matrix::RowMajorMatrix<Val>>>
          evaluations,
      std::size_t) const {
    std::vector<p3_matrix::RowMajorMatrix<Val>> result;
    result.reserve(evaluations.size());
    for (auto &[domain, matrix] : evaluations) {
      if (domain.size() != matrix.height())
        throw std::invalid_argument(
            "FRI quotient matrix does not match its domain");
      const Val shift = Val::generator() / domain.shift();
      auto lde = dft_.coset_lde_batch_bit_reversed(
          std::move(matrix), fri_.log_blowup, shift);
      if constexpr (std::same_as<decltype(lde),
                                 p3_matrix::RowMajorMatrix<Val>>)
        result.push_back(std::move(lde));
      else
        result.push_back(
            std::move(lde).into_materialized_host().into_host());
    }
    return result;
  }

  p3_matrix::BitReversedMatrixView<
      p3_matrix::RowMajorMatrixCow<Val>>
  get_evaluations_on_domain(
      const ProverData &data, std::size_t index, Domain domain) const {
    const auto matrices = mmcs_.get_matrices(data);
    if (index >= matrices.size())
      throw std::out_of_range("FRI committed matrix index out of range");
    const auto &stored_lde = *matrices[index];
    const p3_matrix::RowMajorMatrix<Val> *host_lde = nullptr;
    if constexpr (requires { stored_lde.host_matrix(); }) {
      host_lde = stored_lde.host_matrix();
      if (!host_lde) {
        auto materialized = stored_lde.materialize_host();
        if (domain.shift() != Val::generator() ||
            materialized.height() < domain.size())
          throw std::logic_error(
              "shifted device LDE materialization is unsupported");
        const auto prefix = materialized.values().first(
            domain.size() * materialized.width());
        return p3_matrix::bit_reverse_rows(
            p3_matrix::RowMajorMatrixCow<Val>(
                p3_matrix::CowStorage<Val>(
                    std::vector<Val>(prefix.begin(), prefix.end())),
                materialized.width()));
      }
    } else {
      host_lde = &stored_lde;
    }
    const auto &lde = *host_lde;
    if (domain.shift() == Val::generator() &&
        lde.height() >= domain.size()) {
      const auto prefix = lde.values().first(
          domain.size() * lde.width());
      return p3_matrix::bit_reverse_rows(
          p3_matrix::RowMajorMatrixCow<Val>(
              p3_matrix::CowStorage<Val>(prefix), lde.width()));
    }

    auto natural_lde = bit_reverse_materialized(lde);
    auto coefficients = dft_.coset_idft_batch(
        std::move(natural_lde), Val::generator());
    const std::size_t polynomial_height =
        lde.height() >> fri_.log_blowup;
    const std::size_t width = coefficients.width();
    auto values = std::vector<Val>(coefficients.values().begin(),
                                   coefficients.values().begin() +
                                       static_cast<std::ptrdiff_t>(
                                           polynomial_height * width));
    values.resize(domain.size() * width, p3_field::zero<Val>());
    auto result = dft_.coset_dft_batch(
        p3_matrix::RowMajorMatrix<Val>(std::move(values), width),
        domain.shift());
    // Keep one return type for borrowed and owned paths: store the fallback
    // result physically bit-reversed, then expose it through the same logical
    // natural-order view.
    p3_matrix::reverse_matrix_index_bits(result);
    return p3_matrix::bit_reverse_rows(
        p3_matrix::RowMajorMatrixCow<Val>(
            p3_matrix::CowStorage<Val>(
                std::vector<Val>(result.values().begin(),
                                 result.values().end())),
            width));
  }

  const LdeMatrix &get_device_lde_matrix(
      const ProverData &data, std::size_t index,
      Domain domain) const
    requires requires(const LdeMatrix &matrix) {
      matrix.is_device_backed();
      matrix.read_logical_row_pairs(
          std::size_t{}, std::size_t{}, std::size_t{});
    }
  {
    const auto matrices = mmcs_.get_matrices(data);
    if (index >= matrices.size())
      throw std::out_of_range("FRI committed matrix index out of range");
    const auto &matrix = *matrices[index];
    if (!matrix.is_device_backed() ||
        domain.shift() != Val::generator() ||
        matrix.height() != domain.size())
      throw std::logic_error(
          "device quotient domain is not the committed LDE domain");
    return matrix;
  }

  bool can_use_device_lde_matrix(
      const ProverData &data, std::size_t index,
      Domain domain) const
    requires requires(const LdeMatrix &matrix) {
      matrix.is_device_backed();
    }
  {
    const auto matrices = mmcs_.get_matrices(data);
    return index < matrices.size() &&
           matrices[index]->is_device_backed() &&
           domain.shift() == Val::generator() &&
           matrices[index]->height() == domain.size();
  }

  template <p3_field::ExtensionField<Val> Challenge, class Challenger>
  auto open(
      std::vector<p3_commit::ProverOpeningRound<ProverData, Challenge>>
          rounds,
      Challenger &challenger) const {
    using InputOpening = BatchMultiOpening<Val, InputMmcs>;
    using Proof = FriProof<Challenge, FriMmcs, Val,
                           std::vector<InputOpening>>;
    const bool profile = std::getenv("P3_PROFILE") != nullptr;
    auto stage_start = std::chrono::steady_clock::now();
    const auto profile_stage = [&](const char *name) {
      if (profile)
        std::cerr << "profile PCS " << name << ": "
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - stage_start)
                         .count()
                  << " s\n";
      stage_start = std::chrono::steady_clock::now();
    };
    std::vector<std::vector<const LdeMatrix *>> matrices;
    matrices.reserve(rounds.size());
    std::size_t global_height = 0;
    for (const auto &round : rounds) {
      if (round.data == nullptr)
        throw std::invalid_argument("FRI opening has null prover data");
      auto batch = mmcs_.get_matrices(*round.data);
      if (batch.size() != round.points.size())
        throw std::invalid_argument(
            "FRI opening points do not match committed matrices");
      for (const auto *matrix : batch)
        global_height = std::max(global_height, matrix->height());
      matrices.push_back(std::move(batch));
    }
    if (global_height == 0)
      throw std::invalid_argument("FRI opening needs a committed matrix");
    std::unordered_map<const LdeMatrix *,
                       std::unique_ptr<p3_matrix::RowMajorMatrix<Val>>>
        materialized;
    const auto cpu_matrix = [&](const LdeMatrix *matrix)
        -> const p3_matrix::RowMajorMatrix<Val> & {
      if constexpr (requires { matrix->host_matrix(); }) {
        if (const auto *host = matrix->host_matrix())
          return *host;
        auto [entry, inserted] = materialized.try_emplace(matrix);
        if (inserted)
          entry->second = std::make_unique<p3_matrix::RowMajorMatrix<Val>>(
              matrix->materialize_host());
        return *entry->second;
      } else {
        return *matrix;
      }
    };
    const std::size_t log_global_height =
        p3_util::log2_strict_usize_or_throw(global_height);

    const auto global_coset =
        Domain::new_(Val::generator(), log_global_height);
    if (!global_coset)
      throw std::logic_error("FRI opening coset is invalid");
    auto coset = global_coset->elements();
    p3_util::reverse_slice_index_bits<Val>(coset);
    profile_stage("setup");

    p3_util::LinearMap<Challenge, std::vector<Challenge>>
        inverse_denominators;
    for (std::size_t batch = 0; batch < rounds.size(); ++batch)
      for (std::size_t matrix_index = 0;
           matrix_index < matrices[batch].size(); ++matrix_index)
        for (const Challenge point :
             rounds[batch].points[matrix_index]) {
          if (inverse_denominators.get(point) != nullptr)
            continue;
          std::vector<Challenge> differences;
          differences.reserve(coset.size());
          for (const Val x : coset)
            differences.push_back(point - x);
          inverse_denominators.insert(
              point, p3_field::batch_multiplicative_inverse<Challenge>(
                         std::span<const Challenge>(differences)));
        }
    profile_stage("inverse denominators");

    p3_util::LinearMap<Challenge, std::vector<Challenge>>
        adjusted_weights;
    for (const auto &[point, inverses] : inverse_denominators)
      adjusted_weights.insert(
          point, p3_matrix::compute_adjusted_weights(
                     point, std::span<const Challenge>(inverses)));
    profile_stage("adjusted weights");

    p3_commit::OpenedValues<Challenge> opened;
    opened.reserve(rounds.size());
    for (std::size_t batch = 0; batch < rounds.size(); ++batch) {
      p3_commit::OpenedValuesForRound<Challenge> opened_batch;
      opened_batch.reserve(matrices[batch].size());
      for (std::size_t matrix_index = 0;
           matrix_index < matrices[batch].size(); ++matrix_index) {
        const auto *stored = matrices[batch][matrix_index];
        const std::size_t polynomial_height =
            stored->height() >> fri_.log_blowup;
        if (polynomial_height == 0)
          throw std::invalid_argument(
              "FRI committed matrix is shorter than its blowup");
        p3_commit::OpenedValuesForMatrix<Challenge> opened_matrix;
        for (const Challenge point : rounds[batch].points[matrix_index]) {
          const auto &weights = adjusted_weights.at(point);
          std::vector<Challenge> values;
          if constexpr (requires {
                          stored->template interpolate_ext4<Challenge>(
                              std::span<const Challenge>{},
                              std::size_t{});
                          stored->is_device_backed();
                        }) {
            if (stored->is_device_backed()) {
              values = stored->template interpolate_ext4<Challenge>(
                  std::span<const Challenge>(weights).first(
                      polynomial_height),
                  polynomial_height);
              const std::size_t log_height =
                  p3_field::log2_strict_usize_or_throw(
                      polynomial_height);
              const Challenge z_pow_n =
                  p3_field::exp_power_of_2(point, log_height);
              const Val shift = Val::generator();
              const Val g_pow_n =
                  p3_field::exp_power_of_2(shift, log_height);
              Val n = p3_field::one<Val>();
              for (std::size_t i = 0; i < log_height; ++i)
                n += n;
              const Challenge scale =
                  point * (z_pow_n - g_pow_n) *
                  (g_pow_n * n).inverse();
              for (Challenge &value : values)
                value *= scale;
            } else {
              const auto &matrix = cpu_matrix(stored);
              auto [low_coset, unused_high_coset] =
                  matrix.split_rows(polynomial_height);
              static_cast<void>(unused_high_coset);
              values =
                  p3_matrix::interpolate_coset_with_precomputation<
                      Val, Challenge>(
                      low_coset, Val::generator(), point,
                      std::span<const Challenge>(weights).first(
                          polynomial_height));
            }
          } else {
            const auto &matrix = cpu_matrix(stored);
            auto [low_coset, unused_high_coset] =
                matrix.split_rows(polynomial_height);
            static_cast<void>(unused_high_coset);
            values =
                p3_matrix::interpolate_coset_with_precomputation<
                    Val, Challenge>(
                    low_coset, Val::generator(), point,
                    std::span<const Challenge>(weights).first(
                        polynomial_height));
          }
          challenger.observe_algebra_slice(
              std::span<const Challenge>(values));
          opened_matrix.push_back(std::move(values));
        }
        opened_batch.push_back(std::move(opened_matrix));
      }
      opened.push_back(std::move(opened_batch));
    }
    profile_stage("point interpolation");

    const Challenge alpha = challenger.template sample<Challenge>();
    using PackedVal = typename p3_field::field_traits<Val>::Packing;
    constexpr std::size_t challenge_degree =
        p3_field::field_traits<Challenge>::DIMENSION;
    using PackedChallenge = p3_field::BinomialExtensionField<
        PackedVal, challenge_degree>;
    std::vector<PackedChallenge> packed_alpha_powers;
    if constexpr (PackedVal::WIDTH > 1) {
      std::size_t maximum_width = 0;
      for (const auto &batch : matrices)
        for (const auto *matrix : batch)
          maximum_width = std::max(maximum_width, matrix->width());
      const std::size_t packed_width =
          (maximum_width + PackedVal::WIDTH - 1) / PackedVal::WIDTH;
      packed_alpha_powers.reserve(packed_width);
      Challenge scalar_power = p3_field::one<Challenge>();
      for (std::size_t group = 0; group < packed_width; ++group) {
        std::array<Challenge, PackedVal::WIDTH> lane_powers;
        for (Challenge &lane_power : lane_powers) {
          lane_power = scalar_power;
          scalar_power *= alpha;
        }
        std::array<PackedVal, challenge_degree> coefficients;
        for (std::size_t basis = 0; basis < challenge_degree; ++basis)
          coefficients[basis] =
              PackedVal::from_fn([&](std::size_t lane) {
                return lane_powers[lane].as_basis_coefficients()[basis];
              });
        packed_alpha_powers.emplace_back(coefficients);
      }
    }
    std::map<std::size_t, std::vector<Challenge>, std::greater<>>
        reduced;
    std::map<std::size_t, Challenge> alpha_power;
    for (std::size_t batch = 0; batch < rounds.size(); ++batch)
      for (std::size_t matrix_index = 0;
           matrix_index < matrices[batch].size(); ++matrix_index) {
        const auto *stored = matrices[batch][matrix_index];
        const std::size_t log_height =
            p3_util::log2_strict_usize_or_throw(stored->height());
        auto &[height, accumulator] = *reduced.try_emplace(
            log_height, stored->height(),
            p3_field::zero<Challenge>()).first;
        static_cast<void>(height);
        Challenge &power = alpha_power.try_emplace(
            log_height, p3_field::one<Challenge>()).first->second;

        const Challenge alpha_width_power =
            alpha.pow(stored->width());
        const auto compressed = [&] {
          if constexpr (requires {
                          stored->template compress_ext4<Challenge>(
                              std::span<const Challenge>{});
                          stored->is_device_backed();
                        }) {
            if (stored->is_device_backed()) {
              std::vector<Challenge> scalar_powers;
              scalar_powers.reserve(stored->width());
              Challenge scalar_power =
                  p3_field::one<Challenge>();
              for (std::size_t column = 0;
                   column < stored->width(); ++column) {
                scalar_powers.push_back(scalar_power);
                scalar_power *= alpha;
              }
              return stored->template compress_ext4<Challenge>(
                  scalar_powers);
            }
          }
          const auto &matrix = cpu_matrix(stored);
          if constexpr (PackedVal::WIDTH > 1) {
            const std::size_t packed_width =
                (matrix.width() + PackedVal::WIDTH - 1) /
                PackedVal::WIDTH;
            return p3_matrix::rowwise_packed_dot_product<
                Val, Challenge>(
                matrix, std::span<const PackedChallenge>(
                            packed_alpha_powers)
                            .first(packed_width));
          } else {
            std::vector<p3_field::NoPacking<Challenge>> alpha_powers;
            alpha_powers.reserve(matrix.width());
            Challenge scalar_power = p3_field::one<Challenge>();
            for (std::size_t column = 0; column < matrix.width();
                 ++column) {
              alpha_powers.emplace_back(scalar_power);
              scalar_power *= alpha;
            }
            return p3_matrix::rowwise_packed_dot_product<
                Val, Challenge>(
                matrix,
                std::span<const p3_field::NoPacking<Challenge>>(
                    alpha_powers));
          }
        }();

        for (std::size_t point_index = 0;
             point_index < rounds[batch].points[matrix_index].size();
             ++point_index) {
          const Challenge point =
              rounds[batch].points[matrix_index][point_index];
          const auto &claims = opened[batch][matrix_index][point_index];
          Challenge reduced_claim = p3_field::zero<Challenge>();
          Challenge claim_power = p3_field::one<Challenge>();
          for (const Challenge claim : claims) {
            reduced_claim += claim_power * claim;
            claim_power *= alpha;
          }
          const auto &inverses = inverse_denominators.at(point);
          accumulate_reduction_parallel<Challenge>(
              accumulator, compressed, inverses, power, reduced_claim);
          power *= alpha_width_power;
        }
      }
    std::vector<std::vector<Challenge>> fri_inputs;
    fri_inputs.reserve(reduced.size());
    for (auto &[_, values] : reduced)
      fri_inputs.push_back(std::move(values));
    profile_stage("row reduction");

    const TwoAdicFriFolding<Val, Challenge> folding;
    Proof proof = prove_fri<Val, Challenge>(
        folding, fri_, std::move(fri_inputs), challenger,
        log_global_height, dft_,
        [&](std::span<const std::size_t> indices) {
          std::vector<InputOpening> input_openings;
          input_openings.reserve(rounds.size());
          for (const auto &round : rounds) {
            const std::size_t batch_height =
                p3_commit::get_max_height<InputMmcs, Val>(mmcs_,
                                                          *round.data);
            const std::size_t bits_reduced =
                log_global_height -
                p3_util::log2_strict_usize_or_throw(batch_height);
            std::vector<std::size_t> reduced_indices;
            reduced_indices.reserve(indices.size());
            for (const std::size_t index : indices)
              reduced_indices.push_back(index >> bits_reduced);
            auto [values, opening_proof] = mmcs_.open_multi_batch(
                reduced_indices, *round.data);
            input_openings.push_back(
                {std::move(values), std::move(opening_proof)});
          }
          return input_openings;
        });
    profile_stage("FRI proof and queries");
    return std::pair{std::move(opened), std::move(proof)};
  }

  template <p3_field::ExtensionField<Val> Challenge, class Challenger>
  std::expected<void, FriError> verify(
      std::vector<p3_commit::VerifierOpeningRound<
          Domain, Commitment, Challenge>> rounds,
      const FriProof<Challenge, FriMmcs, Val,
                     std::vector<BatchMultiOpening<Val, InputMmcs>>> &proof,
      Challenger &challenger) const {
    for (const auto &round : rounds)
      for (const auto &[_, matrix] : round.openings)
        for (const auto &[__, values] : matrix) {
          static_cast<void>(__);
          challenger.observe_algebra_slice(
              std::span<const Challenge>(values));
        }
    const TwoAdicFriFolding<Val, Challenge> folding;
    return verify_fri<Val, Challenge>(
        folding, fri_, proof, challenger,
        [&](std::span<const std::size_t> indices,
            const std::vector<BatchMultiOpening<Val, InputMmcs>>
                &input_openings,
            Challenge alpha, std::size_t log_global_height)
            -> std::expected<FriReducedOpenings<Challenge>, FriError> {
          if (input_openings.size() != rounds.size())
            return std::unexpected(
                FriError{FriErrorCode::InvalidInputShape});
          for (std::size_t batch = 0; batch < rounds.size(); ++batch) {
            std::vector<p3_matrix::Dimensions> dimensions;
            std::size_t batch_max_height = 0;
            for (const auto &[domain, points] : rounds[batch].openings) {
              if (points.empty())
                return std::unexpected(
                    FriError{FriErrorCode::InvalidInputShape});
              const std::size_t width = points.front().second.size();
              for (const auto &[_, values] : points)
                if (values.size() != width)
                  return std::unexpected(
                      FriError{FriErrorCode::InvalidInputShape});
              const std::size_t height =
                  domain.size() << fri_.log_blowup;
              dimensions.push_back({width, height});
              batch_max_height = std::max(batch_max_height, height);
            }
            const std::size_t bits_reduced =
                log_global_height -
                p3_util::log2_strict_usize_or_throw(batch_max_height);
            std::vector<std::size_t> reduced_indices;
            for (const std::size_t index : indices)
              reduced_indices.push_back(index >> bits_reduced);
            const auto authenticated = mmcs_.verify_multi_batch(
                rounds[batch].commitment, dimensions, reduced_indices,
                input_openings[batch].opened_values,
                input_openings[batch].opening_proof);
            if (!authenticated)
              return std::unexpected(
                  FriError{FriErrorCode::InvalidInputShape});
          }

          FriReducedOpenings<Challenge> result(indices.size());
          for (std::size_t query = 0; query < indices.size(); ++query) {
            std::map<std::size_t, std::pair<Challenge, Challenge>,
                     std::greater<>> reduced_values;
            for (std::size_t batch = 0; batch < rounds.size(); ++batch)
              for (std::size_t matrix_index = 0;
                   matrix_index < rounds[batch].openings.size();
                   ++matrix_index) {
                const auto &[domain, points] =
                    rounds[batch].openings[matrix_index];
                const std::size_t log_height =
                    domain.log_size() + fri_.log_blowup;
                const std::size_t bits_reduced =
                    log_global_height - log_height;
                const std::size_t reduced_index =
                    indices[query] >> bits_reduced;
                const Val x =
                    Val::generator() *
                    Val::two_adic_generator(log_height).pow(
                        p3_util::reverse_bits_len(reduced_index,
                                                  log_height));
                const auto &opened_row =
                    input_openings[batch].opened_values[query]
                                                  [matrix_index];
                auto &[power, value] = reduced_values.try_emplace(
                    log_height, p3_field::one<Challenge>(),
                    p3_field::zero<Challenge>()).first->second;
                for (const auto &[point, claims] : points) {
                  if (claims.size() != opened_row.size() || point == x)
                    return std::unexpected(
                        FriError{FriErrorCode::InvalidInputShape});
                  const Challenge inverse = (point - x).inverse();
                  for (std::size_t column = 0;
                       column < claims.size(); ++column) {
                    value += power *
                             (claims[column] - opened_row[column]) *
                             inverse;
                    power *= alpha;
                  }
                }
              }
            for (const auto &[height, pair] : reduced_values)
              result[query].push_back({height, pair.second});
          }
          return result;
        });
  }

  [[nodiscard]] const Dft &dft() const noexcept { return dft_; }
  [[nodiscard]] const InputMmcs &mmcs() const noexcept { return mmcs_; }
  [[nodiscard]] const FriParameters<FriMmcs> &fri() const noexcept {
    return fri_;
  }

 private:
  template <class Challenge>
  static void accumulate_reduction_parallel(
      std::vector<Challenge> &accumulator,
      std::span<const Challenge> compressed,
      std::span<const Challenge> inverses, Challenge power,
      Challenge reduced_claim) {
    if (compressed.size() > accumulator.size() ||
        compressed.size() > inverses.size())
      throw std::invalid_argument("FRI reduction lengths differ");
    Challenge *const accumulator_data = accumulator.data();
    cilk_for (std::ptrdiff_t row_index = 0;
              row_index !=
                  static_cast<std::ptrdiff_t>(compressed.size());
              ++row_index) {
      const std::size_t row = static_cast<std::size_t>(row_index);
      accumulator_data[row] +=
          power * (reduced_claim - compressed[row]) * inverses[row];
    }
  }

  template <p3_matrix::Matrix M>
    requires std::same_as<p3_matrix::matrix_value_t<M>, Val>
  static p3_matrix::RowMajorMatrix<Val>
  bit_reverse_materialized(const M &matrix) {
    const std::size_t log_height =
        p3_util::log2_strict_usize_or_throw(matrix.height());
    std::vector<Val> values;
    values.reserve(matrix.height() * matrix.width());
    for (std::size_t row = 0; row < matrix.height(); ++row) {
      const std::size_t source =
          p3_util::reverse_bits_len(row, log_height);
      for (std::size_t column = 0; column < matrix.width(); ++column)
        values.push_back(matrix.at(source, column));
    }
    return p3_matrix::RowMajorMatrix<Val>(std::move(values),
                                           matrix.width());
  }

  Dft dft_;
  InputMmcs mmcs_;
  FriParameters<FriMmcs> fri_;
};

} // namespace p3_fri

namespace p3_commit {

template <p3_field::TwoAdicField Val, class Dft, class InputMmcs,
          class FriMmcs, p3_field::ExtensionField<Val> Challenge,
          class Challenger>
struct pcs_traits<p3_fri::TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs>,
                  Challenge, Challenger> {
  using Pcs = p3_fri::TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs>;
  using Domain = typename Pcs::Domain;
  using Commitment = typename Pcs::Commitment;
  using ProverData = typename Pcs::ProverData;
  using EvaluationsOnDomain = p3_matrix::BitReversedMatrixView<
      p3_matrix::RowMajorMatrixCow<Val>>;
  using Proof = p3_fri::FriProof<
      Challenge, FriMmcs, Val,
      std::vector<p3_fri::BatchMultiOpening<Val, InputMmcs>>>;
  using Error = p3_fri::FriError;
  inline static constexpr bool ZK = false;
};

} // namespace p3_commit
