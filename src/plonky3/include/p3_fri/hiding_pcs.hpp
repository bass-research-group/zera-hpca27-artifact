#pragma once

#include "p3_commit.hpp"
#include "p3_field/random.hpp"
#include "p3_fri/two_adic_pcs.hpp"
#include "p3_matrix.hpp"
#include "p3_util.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_fri {

template <class Challenge, class InnerProof> struct HidingFriProof {
  p3_commit::OpenedValues<Challenge> random_opened_values;
  InnerProof inner;
};

template <p3_field::TwoAdicField Val, class Dft, class InputMmcs, class FriMmcs,
          class Rng>
class HidingFriPcs {
public:
  using Inner = TwoAdicFriPcs<Val, Dft, InputMmcs, FriMmcs>;
  using Domain = typename Inner::Domain;
  using Commitment = typename Inner::Commitment;
  using ProverData = typename Inner::ProverData;

  HidingFriPcs(Dft dft, InputMmcs mmcs, FriParameters<FriMmcs> fri,
               std::size_t num_random_codewords, Rng rng)
      : inner_(std::move(dft), std::move(mmcs), std::move(fri)),
        num_random_codewords_(num_random_codewords), rng_(std::move(rng)) {
    if (num_random_codewords_ == 0)
      throw std::invalid_argument(
          "hiding PCS needs at least one random codeword");
  }

  [[nodiscard]] Domain natural_domain_for_degree(std::size_t degree) const {
    return inner_.natural_domain_for_degree(degree);
  }
  [[nodiscard]] constexpr std::size_t log_max_lde_height() const {
    return inner_.log_max_lde_height();
  }
  [[nodiscard]] std::size_t num_random_codewords() const {
    return num_random_codewords_;
  }

  auto commit(std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<Val>>>
                  evaluations) const -> std::pair<Commitment, ProverData> {
    std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<Val>>> randomized;
    randomized.reserve(evaluations.size());
    for (auto &[domain, matrix] : evaluations) {
      if (domain.size() != 2 * matrix.height())
        throw std::invalid_argument(
            "hiding PCS trace domain must be twice the witness height");
      const std::size_t original_width = matrix.width();
      const std::size_t randomized_width =
          original_width + num_random_codewords_;
      const std::size_t height = matrix.height();
      p3_matrix::MatrixVector<Val> values;
      p3_matrix::resize_for_overwrite(values, 2 * height * randomized_width);
      Val *const output = values.data();
      // Parallel sampling is opt-in: secure generators without fork() keep
      // their original sequential stream and execution path.
      if constexpr (requires(Rng &generator) {
                      { generator.fork() } -> std::same_as<Rng>;
                    }) {
        std::vector<Rng> row_rngs;
        row_rngs.reserve(height);
        for (std::size_t row = 0; row < height; ++row)
          row_rngs.push_back(rng_.fork());
        Rng *const generators = row_rngs.data();
        cilk_for(std::ptrdiff_t row_index = 0;
                 row_index != static_cast<std::ptrdiff_t>(height);
                 ++row_index) {
          const std::size_t row = static_cast<std::size_t>(row_index);
          const auto original = matrix.row_slice(row);
          Val *const visible = output + 2 * row * randomized_width;
          std::copy(original.begin(), original.end(), visible);
          Rng &row_rng = generators[row];
          for (std::size_t i = 0; i < num_random_codewords_; ++i)
            visible[original_width + i] = p3_field::sample_field<Val>(row_rng);
          Val *const random_row = visible + randomized_width;
          for (std::size_t i = 0; i < randomized_width; ++i)
            random_row[i] = p3_field::sample_field<Val>(row_rng);
        }
      } else {
        cilk_for(std::ptrdiff_t row_index = 0;
                 row_index != static_cast<std::ptrdiff_t>(height);
                 ++row_index) {
          const std::size_t row = static_cast<std::size_t>(row_index);
          const auto original = matrix.row_slice(row);
          std::copy(original.begin(), original.end(),
                    output + 2 * row * randomized_width);
        }
        for (std::size_t row = 0; row < height; ++row) {
          Val *const visible_random =
              output + 2 * row * randomized_width + original_width;
          for (std::size_t i = 0; i < num_random_codewords_; ++i)
            visible_random[i] = p3_field::sample_field<Val>(rng_);
          Val *const random_row = output + (2 * row + 1) * randomized_width;
          for (std::size_t i = 0; i < randomized_width; ++i)
            random_row[i] = p3_field::sample_field<Val>(rng_);
        }
      }
      randomized.emplace_back(domain, p3_matrix::RowMajorMatrix<Val>(
                                          std::move(values), randomized_width));
    }
    return inner_.commit(std::move(randomized));
  }

  auto commit_preprocessing(
      std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<Val>>>
          evaluations) const -> std::pair<Commitment, ProverData> {
    std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<Val>>> padded;
    for (auto &[domain, matrix] : evaluations) {
      if (domain.size() != 2 * matrix.height())
        throw std::invalid_argument(
            "hiding PCS preprocessing domain has wrong size");
      std::vector<Val> values;
      values.reserve(2 * matrix.height() * matrix.width());
      for (std::size_t row = 0; row < matrix.height(); ++row) {
        const auto original = matrix.row_slice(row);
        values.insert(values.end(), original.begin(), original.end());
        values.insert(values.end(), matrix.width(), p3_field::zero<Val>());
      }
      padded.emplace_back(domain, p3_matrix::RowMajorMatrix<Val>(
                                      std::move(values), matrix.width()));
    }
    return inner_.commit(std::move(padded));
  }

  std::vector<p3_matrix::RowMajorMatrix<Val>> get_quotient_ldes(
      std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<Val>>>
          evaluations,
      std::size_t num_chunks) const {
    if (num_chunks <= 1 || evaluations.size() != num_chunks)
      throw std::invalid_argument("hiding quotient needs more than one chunk");
    if (evaluations.empty())
      throw std::invalid_argument("hiding quotient needs evaluations");
    const std::size_t height = evaluations.front().second.height();
    const std::size_t original_width = evaluations.front().second.width();
    const std::size_t width = original_width + num_random_codewords_;
    for (const auto &[domain, matrix] : evaluations)
      if (matrix.height() != height || matrix.width() != original_width ||
          domain.size() != height)
        throw std::invalid_argument(
            "hiding quotient chunks have inconsistent shapes");

    std::vector<Val> normalizers(num_chunks);
    for (std::size_t i = 0; i < num_chunks; ++i) {
      Val product = p3_field::one<Val>();
      for (std::size_t j = 0; j < num_chunks; ++j)
        if (i != j)
          product *= p3_commit::vanishing_poly_at_point(
              evaluations[j].first,
              p3_commit::first_point(evaluations[i].first));
      normalizers[i] = product.inverse();
    }
    const Val last_inverse = normalizers.back().inverse();

    std::vector<std::vector<Val>> masks(
        num_chunks, std::vector<Val>(height * width, p3_field::zero<Val>()));
    for (std::size_t chunk = 0; chunk + 1 < num_chunks; ++chunk)
      for (Val &value : masks[chunk])
        value = p3_field::sample_field<Val>(rng_);
    for (std::size_t chunk = 0; chunk + 1 < num_chunks; ++chunk) {
      const Val scale = normalizers[chunk] * last_inverse;
      for (std::size_t i = 0; i < height * width; ++i)
        masks.back()[i] -= masks[chunk][i] * scale;
    }

    std::vector<p3_matrix::RowMajorMatrix<Val>> result;
    result.reserve(num_chunks);
    for (std::size_t chunk = 0; chunk < num_chunks; ++chunk) {
      auto &[domain, matrix] = evaluations[chunk];
      std::vector<Val> widened;
      widened.reserve(height * width);
      for (std::size_t row = 0; row < height; ++row) {
        const auto values = matrix.row_slice(row);
        widened.insert(widened.end(), values.begin(), values.end());
        for (std::size_t random = 0; random < num_random_codewords_; ++random)
          widened.push_back(p3_field::sample_field<Val>(rng_));
      }
      const Val shift = Val::generator() / domain.shift();
      auto lde = inner_.dft().coset_lde_batch(
          p3_matrix::RowMajorMatrix<Val>(std::move(widened), width),
          inner_.fri().log_blowup + 1, shift);

      const std::size_t lde_height = lde.height();
      std::vector<Val> coefficients(lde_height * width, p3_field::zero<Val>());
      const Val p = shift.pow(height);
      Val generator_power = p3_field::one<Val>();
      for (std::size_t row = 0; row < height; ++row) {
        for (std::size_t column = 0; column < width; ++column) {
          const Val term = generator_power * masks[chunk][row * width + column];
          coefficients[row * width + column] -= term;
          coefficients[(height + row) * width + column] = p * term;
        }
        generator_power *= Val::generator();
      }
      const auto random_eval = inner_.dft().dft_batch(
          p3_matrix::RowMajorMatrix<Val>(std::move(coefficients), width));
      for (std::size_t i = 0; i < lde.values().size(); ++i)
        lde.values_mut()[i] += random_eval.values()[i];
      result.push_back(bit_reverse_materialized(lde));
    }
    return result;
  }

  auto commit_ldes(std::vector<p3_matrix::RowMajorMatrix<Val>> ldes) const
      -> std::pair<Commitment, ProverData> {
    return inner_.commit_ldes(std::move(ldes));
  }

  auto get_evaluations_on_domain(const ProverData &data, std::size_t index,
                                 Domain domain) const {
    auto result = inner_.get_evaluations_on_domain(data, index, domain);
    if (result.width() < num_random_codewords_)
      throw std::invalid_argument("hiding PCS committed matrix is too narrow");
    const std::size_t visible_width = result.width() - num_random_codewords_;
    return p3_matrix::horizontally_truncated_view(std::move(result),
                                                  visible_width);
  }

  auto get_evaluations_on_domain_no_random(const ProverData &data,
                                           std::size_t index,
                                           Domain domain) const {
    return inner_.get_evaluations_on_domain(data, index, domain);
  }

  template <p3_field::ExtensionField<Val> Challenge, class Challenger>
  auto
  open(std::vector<p3_commit::ProverOpeningRound<ProverData, Challenge>> rounds,
       Challenger &challenger) const {
    return open_with_preprocessing<Challenge>(std::move(rounds), challenger,
                                              false);
  }

  template <p3_field::ExtensionField<Val> Challenge, class Challenger>
  auto open_with_preprocessing(
      std::vector<p3_commit::ProverOpeningRound<ProverData, Challenge>> rounds,
      Challenger &challenger, bool is_preprocessing) const {
    auto [opened, inner_proof] =
        inner_.template open<Challenge>(std::move(rounds), challenger);
    p3_commit::OpenedValues<Challenge> hidden;
    hidden.resize(opened.size());
    for (std::size_t round = 0; round < opened.size(); ++round) {
      hidden[round].resize(opened[round].size());
      for (std::size_t matrix = 0; matrix < opened[round].size(); ++matrix) {
        hidden[round][matrix].resize(opened[round][matrix].size());
        for (std::size_t point = 0; point < opened[round][matrix].size();
             ++point) {
          std::size_t random_width = num_random_codewords_;
          if (is_preprocessing &&
              round == p3_commit::preprocessed_trace_opening_index<
                           HidingFriPcs, Challenge, Challenger>)
            random_width = 0;
          auto &values = opened[round][matrix][point];
          if (values.size() < random_width)
            throw std::logic_error(
                "hiding PCS opening is narrower than random columns");
          auto split = values.end() - static_cast<std::ptrdiff_t>(random_width);
          hidden[round][matrix][point].assign(split, values.end());
          values.erase(split, values.end());
        }
      }
    }
    using InnerProof = decltype(inner_proof);
    return std::pair{std::move(opened),
                     HidingFriProof<Challenge, InnerProof>{
                         std::move(hidden), std::move(inner_proof)}};
  }

  template <p3_field::ExtensionField<Val> Challenge, class Challenger>
  std::expected<void, FriError>
  verify(std::vector<
             p3_commit::VerifierOpeningRound<Domain, Commitment, Challenge>>
             rounds,
         const HidingFriProof<Challenge,
                              typename p3_commit::pcs_traits<
                                  Inner, Challenge, Challenger>::Proof> &proof,
         Challenger &challenger) const {
    if (proof.random_opened_values.size() != rounds.size())
      return invalid_shape();
    for (std::size_t round = 0; round < rounds.size(); ++round) {
      if (proof.random_opened_values[round].size() !=
          rounds[round].openings.size())
        return invalid_shape();
      for (std::size_t matrix = 0; matrix < rounds[round].openings.size();
           ++matrix) {
        auto &points = rounds[round].openings[matrix].second;
        const auto &hidden = proof.random_opened_values[round][matrix];
        if (hidden.size() != points.size())
          return invalid_shape();
        for (std::size_t point = 0; point < points.size(); ++point) {
          if (hidden[point].size() != num_random_codewords_)
            return invalid_shape();
          points[point].second.insert(points[point].second.end(),
                                      hidden[point].begin(),
                                      hidden[point].end());
        }
      }
    }
    return inner_.template verify<Challenge>(std::move(rounds), proof.inner,
                                             challenger);
  }

  template <p3_field::ExtensionField<Val> Challenge>
  auto get_opt_randomization_poly_commitment(std::vector<Domain> domains) const
      -> std::optional<std::pair<Commitment, ProverData>> {
    std::vector<std::pair<Domain, p3_matrix::RowMajorMatrix<Val>>> inputs;
    inputs.reserve(domains.size());
    for (const Domain domain : domains) {
      const std::size_t width =
          num_random_codewords_ + p3_field::field_traits<Challenge>::DIMENSION;
      std::vector<Val> values(domain.size() * width);
      for (Val &value : values)
        value = p3_field::sample_field<Val>(rng_);
      inputs.emplace_back(
          domain, p3_matrix::RowMajorMatrix<Val>(std::move(values), width));
    }
    return inner_.commit(std::move(inputs));
  }

  [[nodiscard]] const Inner &inner() const { return inner_; }

private:
  static std::expected<void, FriError> invalid_shape() {
    return std::unexpected(FriError{FriErrorCode::InvalidInputShape});
  }

  template <p3_matrix::Matrix M>
  static p3_matrix::RowMajorMatrix<Val>
  bit_reverse_materialized(const M &matrix) {
    const std::size_t log_height =
        p3_util::log2_strict_usize_or_throw(matrix.height());
    std::vector<Val> values;
    values.reserve(matrix.height() * matrix.width());
    for (std::size_t row = 0; row < matrix.height(); ++row) {
      const std::size_t source = p3_util::reverse_bits_len(row, log_height);
      const auto source_row = matrix.row_slice(source);
      values.insert(values.end(), source_row.begin(), source_row.end());
    }
    return p3_matrix::RowMajorMatrix<Val>(std::move(values), matrix.width());
  }

  static p3_matrix::RowMajorMatrix<Val>
  truncate_columns(const p3_matrix::RowMajorMatrix<Val> &matrix,
                   std::size_t width) {
    std::vector<Val> values;
    values.reserve(matrix.height() * width);
    for (std::size_t row = 0; row < matrix.height(); ++row)
      for (std::size_t column = 0; column < width; ++column)
        values.push_back(matrix.at(row, column));
    return p3_matrix::RowMajorMatrix<Val>(std::move(values), width);
  }

  Inner inner_;
  std::size_t num_random_codewords_;
  mutable Rng rng_;
};

} // namespace p3_fri

namespace p3_commit {

template <p3_field::TwoAdicField Val, class Dft, class InputMmcs, class FriMmcs,
          class Rng, p3_field::ExtensionField<Val> Challenge, class Challenger>
struct pcs_traits<p3_fri::HidingFriPcs<Val, Dft, InputMmcs, FriMmcs, Rng>,
                  Challenge, Challenger> {
  using Pcs = p3_fri::HidingFriPcs<Val, Dft, InputMmcs, FriMmcs, Rng>;
  using Inner = typename Pcs::Inner;
  using InnerTraits = pcs_traits<Inner, Challenge, Challenger>;
  using Domain = typename Pcs::Domain;
  using Commitment = typename Pcs::Commitment;
  using ProverData = typename Pcs::ProverData;
  using EvaluationsOnDomain = p3_matrix::HorizontallyTruncatedView<
      typename InnerTraits::EvaluationsOnDomain>;
  using Proof = p3_fri::HidingFriProof<Challenge, typename InnerTraits::Proof>;
  using Error = p3_fri::FriError;
  inline static constexpr bool ZK = true;
};

} // namespace p3_commit
