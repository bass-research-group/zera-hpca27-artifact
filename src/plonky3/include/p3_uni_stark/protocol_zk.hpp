#pragma once

#include "p3_air.hpp"
#include "p3_commit.hpp"
#include "p3_uni_stark/config.hpp"
#include "p3_uni_stark/folder.hpp"
#include "p3_uni_stark/proof.hpp"
#include "p3_util/expected.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace p3_uni_stark {

template <class Config> using PcsOf = typename Config::PcsType;
template <class Config> using ChallengeOf = typename Config::ChallengeType;
template <class Config> using ChallengerOf = typename Config::ChallengerType;
template <class Config>
using PcsTraits = p3_commit::pcs_traits<
    PcsOf<Config>, ChallengeOf<Config>, ChallengerOf<Config>>;
template <class Config>
using DomainOf = typename PcsTraits<Config>::Domain;
template <class Config>
using ValOf = typename DomainOf<Config>::value_type;
template <class Config>
using StarkProof = Proof<
    typename PcsTraits<Config>::Commitment,
    ChallengeOf<Config>, typename PcsTraits<Config>::Proof>;

template <class F, class EF, class Air>
std::size_t log_num_quotient_chunks(
    const Air &air, p3_air::AirLayout layout,
    std::size_t trace_length, std::size_t is_zk = 0) {
  if (is_zk > 1)
    throw std::invalid_argument("is_zk must be zero or one");
  const std::size_t constraint_degree = std::max<std::size_t>(
      2, p3_air::get_max_constraint_degree_extension<F, EF>(
             air, layout, trace_length) +
             is_zk);
  return p3_util::log2_ceil_usize(constraint_degree - 1);
}

template <class F, class EF, class Air, p3_matrix::Matrix Matrix>
  requires std::same_as<p3_matrix::matrix_value_t<Matrix>, F>
std::vector<EF> quotient_values(
    const Air &air, std::span<const F> public_values,
    const p3_field::TwoAdicMultiplicativeCoset<F> &trace_domain,
    const p3_field::TwoAdicMultiplicativeCoset<F> &quotient_domain,
    const Matrix &trace, EF alpha) {
  if (trace.height() != quotient_domain.size() ||
      trace.width() != air.width())
    throw std::invalid_argument(
        "quotient trace dimensions mismatch");
  const auto selectors =
      p3_commit::selectors_on_coset(trace_domain, quotient_domain);
  const std::size_t next_step =
      quotient_domain.size() / trace_domain.size();
  const auto periodic_columns =
      p3_air::periodic_columns<F>(air);
  const auto constraint_layout =
      p3_air::get_constraint_layout<F, EF>(
          air, p3_air::layout_from_air(air));
  auto [base_alpha_powers, extension_alpha_powers] =
      constraint_layout.decompose_alpha(alpha);
  std::vector<EF> quotient(quotient_domain.size());
  EF *const quotient_data = quotient.data();

  if constexpr (requires { Air::GPU_KECCAK_QUOTIENT; }) {
    if constexpr (Air::GPU_KECCAK_QUOTIENT &&
                  p3_field::field_traits<EF>::DIMENSION == 4 &&
                  requires(const Matrix &matrix) {
                    matrix.is_device_backed();
                    matrix.template keccak_quotient_ext4<EF>(
                        base_alpha_powers,
                        std::span<const F>{}, std::span<const F>{},
                        std::span<const F>{}, std::size_t{});
                  }) {
      if (trace.is_device_backed() && periodic_columns.empty() &&
          public_values.empty() && extension_alpha_powers.empty() &&
          constraint_layout.base_indices.size() == 3182 &&
          std::has_single_bit(quotient_domain.size()) &&
          quotient_domain.size() % trace_domain.size() == 0 &&
          std::getenv("P3_DISABLE_GPU_KECCAK_QUOTIENT") == nullptr)
        return trace.template keccak_quotient_ext4<EF>(
            base_alpha_powers, selectors.is_first_row,
            selectors.is_transition, selectors.inv_vanishing, next_step);
    }
  }

  using PackedF = typename p3_field::field_traits<F>::Packing;
  if constexpr (PackedF::WIDTH > 1 &&
                requires(const Matrix &matrix) {
                  matrix.is_device_backed();
                  matrix.read_logical_row_pairs(
                      std::size_t{}, std::size_t{}, std::size_t{});
                  matrix.start_logical_row_pairs(
                      std::size_t{}, std::size_t{}, std::size_t{},
                      std::size_t{});
                  matrix.finish_logical_row_pairs(
                      std::size_t{}, std::size_t{});
                }) {
    if (trace.is_device_backed() && periodic_columns.empty()) {
      constexpr std::size_t degree =
          p3_field::field_traits<EF>::DIMENSION;
      using PackedEF =
          p3_field::BinomialExtensionField<PackedF, degree>;
      const auto pack_extension = [](const EF &value) {
        std::array<PackedF, degree> coefficients;
        for (std::size_t i = 0; i < degree; ++i)
          coefficients[i] = PackedF::broadcast(
              value.as_basis_coefficients()[i]);
        return PackedEF(coefficients);
      };
      std::vector<std::vector<PackedF>> packed_base_alpha_powers(
          degree);
      for (std::size_t basis = 0; basis < degree; ++basis)
        for (const F power : base_alpha_powers[basis])
          packed_base_alpha_powers[basis].push_back(
              PackedF::broadcast(power));
      std::vector<PackedEF> packed_extension_alpha_powers;
      for (const EF &power : extension_alpha_powers)
        packed_extension_alpha_powers.push_back(
            pack_extension(power));
      std::vector<PackedF> packed_public_values;
      for (const F value : public_values)
        packed_public_values.push_back(PackedF::broadcast(value));

      constexpr std::size_t target_bytes = std::size_t{64} << 20;
      std::size_t rows_per_batch =
          std::max<std::size_t>(
              PackedF::WIDTH,
              target_bytes /
                  (2 * trace.width() * sizeof(F)));
      rows_per_batch -= rows_per_batch % PackedF::WIDTH;
      constexpr std::size_t groups_per_task = 16;
      std::size_t batch_begin = 0;
      std::size_t slot = 0;
      trace.start_logical_row_pairs(
          slot, batch_begin,
          std::min(rows_per_batch, quotient.size()), next_step);
      while (batch_begin < quotient.size()) {
        const std::size_t batch_rows =
            std::min(rows_per_batch,
                     quotient.size() - batch_begin);
        auto rows =
            trace.finish_logical_row_pairs(slot, next_step);
        const std::size_t next_begin = batch_begin + batch_rows;
        const std::size_t next_slot = slot ^ 1U;
        if (next_begin < quotient.size())
          trace.start_logical_row_pairs(
              next_slot, next_begin,
              std::min(rows_per_batch,
                       quotient.size() - next_begin),
              next_step);
        const std::size_t group_count =
            (batch_rows + PackedF::WIDTH - 1) / PackedF::WIDTH;
        const std::size_t task_count =
            (group_count + groups_per_task - 1) /
            groups_per_task;
        cilk_for (std::ptrdiff_t task_index = 0;
                  task_index <
                      static_cast<std::ptrdiff_t>(task_count);
                  ++task_index) {
          const std::size_t first_group =
              static_cast<std::size_t>(task_index) *
              groups_per_task;
          const std::size_t last_group =
              std::min(first_group + groups_per_task,
                       group_count);
          std::vector<PackedF> current(trace.width());
          std::vector<PackedF> next(trace.width());
          std::vector<PackedF> base_constraints;
          base_constraints.reserve(
              constraint_layout.base_indices.size());
          std::vector<PackedEF> extension_constraints;
          extension_constraints.reserve(
              constraint_layout.extension_indices.size());
          for (std::size_t group = first_group;
               group < last_group; ++group) {
            const std::size_t local_first =
                group * PackedF::WIDTH;
            for (std::size_t column = 0;
                 column < trace.width(); ++column) {
              current[column] = PackedF::from_fn(
                  [&](std::size_t lane) {
                    const std::size_t local =
                        local_first + lane;
                    return local < batch_rows
                               ? rows.current(local)[column]
                               : p3_field::zero<F>();
                  });
              next[column] = PackedF::from_fn(
                  [&](std::size_t lane) {
                    const std::size_t local =
                        local_first + lane;
                    return local < batch_rows
                               ? rows.next(local)[column]
                               : p3_field::zero<F>();
                  });
            }
            const auto selector = [&](const auto &values) {
              return PackedF::from_fn(
                  [&](std::size_t lane) {
                    const std::size_t local =
                        local_first + lane;
                    return local < batch_rows
                               ? values[batch_begin + local]
                               : p3_field::zero<F>();
                  });
            };
            base_constraints.clear();
            extension_constraints.clear();
            ProverConstraintFolder<PackedF, PackedEF> folder(
                current, next, packed_public_values,
                std::span<const PackedF>{},
                selector(selectors.is_first_row),
                selector(selectors.is_last_row),
                selector(selectors.is_transition),
                base_constraints, extension_constraints);
            air.eval(folder);
            const PackedEF finalized =
                folder.finalize(packed_base_alpha_powers,
                                packed_extension_alpha_powers) *
                selector(selectors.inv_vanishing);
            const auto &coefficients =
                finalized.as_basis_coefficients();
            for (std::size_t lane = 0;
                 lane < PackedF::WIDTH; ++lane) {
              const std::size_t local =
                  local_first + lane;
              if (local >= batch_rows)
                break;
              std::array<F, degree> scalar{};
              for (std::size_t basis = 0; basis < degree;
                   ++basis)
                scalar[basis] =
                    coefficients[basis].extract(lane);
              quotient_data[batch_begin + local] =
                  EF(scalar);
            }
          }
        }
        batch_begin = next_begin;
        slot = next_slot;
      }
      return quotient;
    }
  }
  if constexpr (PackedF::WIDTH > 1) {
    if (periodic_columns.empty()) {
      constexpr std::size_t degree =
          p3_field::field_traits<EF>::DIMENSION;
      using PackedEF =
          p3_field::BinomialExtensionField<PackedF, degree>;
      const auto pack_extension = [](const EF &value) {
        std::array<PackedF, degree> coefficients;
        for (std::size_t i = 0; i < degree; ++i)
          coefficients[i] = PackedF::broadcast(
              value.as_basis_coefficients()[i]);
        return PackedEF(coefficients);
      };

      std::vector<std::vector<PackedF>> packed_base_alpha_powers(
          degree);
      for (std::size_t basis = 0; basis < degree; ++basis) {
        packed_base_alpha_powers[basis].reserve(
            base_alpha_powers[basis].size());
        for (const F power : base_alpha_powers[basis])
          packed_base_alpha_powers[basis].push_back(
              PackedF::broadcast(power));
      }
      std::vector<PackedEF> packed_extension_alpha_powers;
      packed_extension_alpha_powers.reserve(
          extension_alpha_powers.size());
      for (const EF &power : extension_alpha_powers)
        packed_extension_alpha_powers.push_back(pack_extension(power));
      std::vector<PackedF> packed_public_values;
      packed_public_values.reserve(public_values.size());
      for (const F value : public_values)
        packed_public_values.push_back(PackedF::broadcast(value));

      constexpr std::size_t groups_per_task = 8;
      const std::size_t group_count =
          (quotient.size() + PackedF::WIDTH - 1) / PackedF::WIDTH;
      const std::size_t packed_task_count =
          (group_count + groups_per_task - 1) / groups_per_task;
      cilk_for (std::ptrdiff_t task_index = 0;
                task_index <
                    static_cast<std::ptrdiff_t>(packed_task_count);
                ++task_index) {
        const std::size_t first_group =
            static_cast<std::size_t>(task_index) * groups_per_task;
        const std::size_t last_group =
            std::min(first_group + groups_per_task, group_count);
        std::vector<PackedF> current(trace.width());
        std::vector<PackedF> next(trace.width());
        std::vector<PackedF> base_constraints;
        base_constraints.reserve(constraint_layout.base_indices.size());
        std::vector<PackedEF> extension_constraints;
        extension_constraints.reserve(
            constraint_layout.extension_indices.size());

        for (std::size_t group = first_group; group < last_group;
             ++group) {
          const std::size_t first_row = group * PackedF::WIDTH;
          std::array<std::span<const F>, PackedF::WIDTH> current_rows;
          std::array<std::span<const F>, PackedF::WIDTH> next_rows;
          for (std::size_t lane = 0; lane < PackedF::WIDTH; ++lane) {
            const std::size_t row = first_row + lane;
            if (row < quotient.size()) {
              current_rows[lane] = trace.row_slice(row);
              next_rows[lane] =
                  trace.row_slice((row + next_step) % quotient.size());
            }
          }
          for (std::size_t column = 0; column < trace.width();
               ++column) {
            current[column] = PackedF::from_fn([&](std::size_t lane) {
              const std::size_t row = first_row + lane;
              return row < quotient.size()
                         ? current_rows[lane][column]
                         : p3_field::zero<F>();
            });
            next[column] = PackedF::from_fn([&](std::size_t lane) {
              const std::size_t row = first_row + lane;
              return row < quotient.size()
                         ? next_rows[lane][column]
                         : p3_field::zero<F>();
            });
          }
          const PackedF first = PackedF::from_fn([&](std::size_t lane) {
            const std::size_t row = first_row + lane;
            return row < quotient.size()
                       ? selectors.is_first_row[row]
                       : p3_field::zero<F>();
          });
          const PackedF last = PackedF::from_fn([&](std::size_t lane) {
            const std::size_t row = first_row + lane;
            return row < quotient.size()
                       ? selectors.is_last_row[row]
                       : p3_field::zero<F>();
          });
          const PackedF transition =
              PackedF::from_fn([&](std::size_t lane) {
                const std::size_t row = first_row + lane;
                return row < quotient.size()
                           ? selectors.is_transition[row]
                           : p3_field::zero<F>();
              });
          const PackedF inverse_vanishing =
              PackedF::from_fn([&](std::size_t lane) {
                const std::size_t row = first_row + lane;
                return row < quotient.size()
                           ? selectors.inv_vanishing[row]
                           : p3_field::zero<F>();
              });

          base_constraints.clear();
          extension_constraints.clear();
          ProverConstraintFolder<PackedF, PackedEF> folder(
              current, next, packed_public_values,
              std::span<const PackedF>{}, first, last, transition,
              base_constraints, extension_constraints);
          air.eval(folder);
          const PackedEF packed_quotient =
              folder.finalize(packed_base_alpha_powers,
                              packed_extension_alpha_powers) *
              inverse_vanishing;
          const auto &packed_coefficients =
              packed_quotient.as_basis_coefficients();
          for (std::size_t lane = 0; lane < PackedF::WIDTH; ++lane) {
            const std::size_t row = first_row + lane;
            if (row >= quotient.size())
              break;
            std::array<F, degree> coefficients;
            for (std::size_t basis = 0; basis < degree; ++basis)
              coefficients[basis] =
                  packed_coefficients[basis].extract(lane);
            quotient_data[row] = EF(coefficients);
          }
        }
      }
      return quotient;
    }
  }

  constexpr std::size_t rows_per_task = 64;
  const std::size_t task_count =
      (quotient.size() + rows_per_task - 1) / rows_per_task;
  // Rayon reuses scratch vectors per worker with for_each_init. Coarse Cilk
  // tasks provide the same property: each task owns its buffers and writes a
  // disjoint quotient range, while amortizing allocation across 64 AIR rows.
  cilk_for (std::ptrdiff_t task_index = 0;
            task_index < static_cast<std::ptrdiff_t>(task_count);
            ++task_index) {
    const std::size_t begin =
        static_cast<std::size_t>(task_index) * rows_per_task;
    const std::size_t end =
        std::min(begin + rows_per_task, quotient.size());
    std::vector<F> base_constraints;
    base_constraints.reserve(constraint_layout.base_indices.size());
    std::vector<EF> extension_constraints;
    extension_constraints.reserve(
        constraint_layout.extension_indices.size());
    for (std::size_t row = begin; row < end; ++row) {
      const std::size_t next =
          (row + next_step) % quotient_domain.size();
      std::vector<F> periodic;
      if (!periodic_columns.empty())
        periodic =
            p3_commit::evaluate_periodic_columns_at<F, F>(
                trace_domain, periodic_columns,
                quotient_domain.element(row));
      base_constraints.clear();
      extension_constraints.clear();
      ProverConstraintFolder<F, EF> folder(
          trace.row_slice(row), trace.row_slice(next),
          public_values, periodic, selectors.is_first_row[row],
          selectors.is_last_row[row],
          selectors.is_transition[row], base_constraints,
          extension_constraints);
      air.eval(folder);
      quotient_data[row] =
          folder.finalize(base_alpha_powers, extension_alpha_powers) *
          selectors.inv_vanishing[row];
    }
  }
  return quotient;
}

template <class F, class EF>
EF recompose_quotient(
    std::span<const p3_field::TwoAdicMultiplicativeCoset<F>>
        domains,
    std::span<const std::vector<EF>> chunks, EF point) {
  if (domains.size() != chunks.size())
    throw std::invalid_argument(
        "quotient chunk count mismatch");
  EF result = p3_field::zero<EF>();
  for (std::size_t i = 0; i < domains.size(); ++i) {
    EF weight = p3_field::one<EF>();
    for (std::size_t j = 0; j < domains.size(); ++j)
      if (i != j)
        weight *=
            p3_commit::vanishing_poly_at_point(
                domains[j], point) /
            p3_commit::vanishing_poly_at_point(
                domains[j], EF(domains[i].shift()));
    if (chunks[i].size() !=
        p3_field::field_traits<EF>::DIMENSION)
      throw std::invalid_argument(
          "quotient chunk width mismatch");
    EF chunk = p3_field::zero<EF>();
    for (std::size_t coefficient = 0;
         coefficient < chunks[i].size(); ++coefficient)
      chunk += EF::basis(coefficient) *
               chunks[i][coefficient];
    result += weight * chunk;
  }
  return result;
}

template <class Air>
bool valid_next_row_metadata(const Air &air) {
  const auto columns = p3_air::main_next_row_columns(air);
  return std::ranges::all_of(
      columns, [&](std::size_t column) {
        return column < air.width();
      });
}

template <class Config, class Air, class Trace>
StarkProof<Config> prove(
    const Config &config, const Air &air,
    Trace trace,
    std::span<const ValOf<Config>> public_values = {}) {
  using F = ValOf<Config>;
  using EF = ChallengeOf<Config>;
  using Traits = PcsTraits<Config>;
  using Domain = DomainOf<Config>;
  const auto &pcs = config.pcs();
  const bool profile = std::getenv("P3_PROFILE") != nullptr;
  auto profile_start = std::chrono::steady_clock::now();
  const auto profile_begin = [&] {
    profile_start = std::chrono::steady_clock::now();
  };
  const auto profile_end = [&](const char *stage) {
    if (profile)
      std::cerr << "profile " << stage << ": "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - profile_start)
                       .count()
                << " s\n";
  };
  const std::size_t is_zk = config.is_zk();
  if (trace.width() != air.width() || trace.height() == 0 ||
      !p3_util::log2_strict_usize(trace.height()))
    throw std::invalid_argument(
        "STARK trace must match AIR width and have power-of-two height");
  if (public_values.size() !=
      p3_air::num_public_values(air))
    throw std::invalid_argument(
        "STARK public value count mismatch");
  if (p3_air::preprocessed_width(air) != 0)
    throw std::invalid_argument(
        "selected STARK path does not include preprocessing");
  if (!valid_next_row_metadata(air))
    throw std::invalid_argument("invalid AIR next-row metadata");

  const std::size_t base_degree = trace.height();
  const std::size_t base_degree_bits =
      p3_util::log2_strict_usize_or_throw(base_degree);
  const std::size_t degree_bits =
      base_degree_bits + is_zk;
  const std::size_t extended_degree =
      base_degree << is_zk;
  const auto layout = p3_air::layout_from_air(air);
  const std::size_t log_chunks =
      log_num_quotient_chunks<F, EF>(
          air, layout, base_degree, is_zk);
  const std::size_t num_chunks =
      std::size_t{1} << (log_chunks + is_zk);
  const Domain trace_domain =
      pcs.natural_domain_for_degree(base_degree);
  const Domain extended_trace_domain =
      pcs.natural_domain_for_degree(extended_degree);
  profile_begin();
  auto [trace_commitment, trace_data] = [&] {
    if constexpr (requires {
                    pcs.commit_one(extended_trace_domain,
                                   std::move(trace));
                  }) {
      return pcs.commit_one(extended_trace_domain, std::move(trace));
    } else {
      std::vector<std::pair<
          Domain, p3_matrix::RowMajorMatrix<F>>> trace_evaluations;
      trace_evaluations.emplace_back(extended_trace_domain,
                                     std::move(trace));
      return pcs.commit(std::move(trace_evaluations));
    }
  }();
  profile_end("trace commitment");

  auto challenger = config.initialise_challenger();
  challenger.observe(F::from_integer(degree_bits));
  challenger.observe(F::from_integer(base_degree_bits));
  challenger.observe(F::from_integer(0));
  challenger.observe(trace_commitment);
  for (const F value : public_values)
    challenger.observe(value);
  const EF alpha = challenger.template sample<EF>();

  const Domain quotient_domain =
      p3_commit::create_disjoint_domain(
          extended_trace_domain,
          extended_degree * (std::size_t{1} << log_chunks));
  profile_begin();
  std::vector<EF> quotient;
  if constexpr (requires {
                  pcs.can_use_device_lde_matrix(
                      trace_data, std::size_t{}, quotient_domain);
                  pcs.get_device_lde_matrix(
                      trace_data, std::size_t{}, quotient_domain);
                }) {
    if (pcs.can_use_device_lde_matrix(
            trace_data, 0, quotient_domain)) {
      const auto &trace_on_quotient =
          pcs.get_device_lde_matrix(
              trace_data, 0, quotient_domain);
      profile_end("trace evaluations on quotient domain");
      profile_begin();
      quotient = quotient_values<F, EF>(
          air, public_values, trace_domain, quotient_domain,
          trace_on_quotient, alpha);
    } else {
      const auto trace_on_quotient =
          pcs.get_evaluations_on_domain(
              trace_data, 0, quotient_domain);
      profile_end("trace evaluations on quotient domain");
      profile_begin();
      quotient = quotient_values<F, EF>(
          air, public_values, trace_domain, quotient_domain,
          trace_on_quotient, alpha);
    }
  } else {
    const auto trace_on_quotient =
        pcs.get_evaluations_on_domain(
            trace_data, 0, quotient_domain);
    profile_end("trace evaluations on quotient domain");
    profile_begin();
    quotient = quotient_values<F, EF>(
        air, public_values, trace_domain, quotient_domain,
        trace_on_quotient, alpha);
  }
  profile_end("quotient constraint evaluation");
  constexpr std::size_t extension_degree =
      p3_field::field_traits<EF>::DIMENSION;
  std::vector<F> flat;
  flat.reserve(quotient.size() * extension_degree);
  for (const EF &value : quotient) {
    const auto &coefficients = value.as_basis_coefficients();
    flat.insert(flat.end(), coefficients.begin(),
                coefficients.end());
  }
  profile_begin();
  auto [quotient_commitment, quotient_data] =
      p3_commit::commit_quotient<
          PcsOf<Config>, EF, ChallengerOf<Config>>(
          pcs, quotient_domain,
          p3_matrix::RowMajorMatrix<F>(
              std::move(flat), extension_degree),
          num_chunks);
  profile_end("quotient commitment");
  challenger.observe(quotient_commitment);

  profile_begin();
  auto random_pair =
      p3_commit::get_opt_randomization_poly_commitment<
          PcsOf<Config>, EF, ChallengerOf<Config>>(
          pcs, {extended_trace_domain});
  profile_end("randomization commitment");
  if ((random_pair.has_value() ? 1U : 0U) != is_zk)
    throw std::logic_error(
        "PCS randomization commitment does not match ZK mode");
  std::optional<typename Traits::Commitment> random_commitment;
  if (random_pair) {
    random_commitment = random_pair->first;
    challenger.observe(*random_commitment);
  }

  const EF zeta = challenger.template sample<EF>();
  const EF zeta_next =
      zeta * trace_domain.subgroup_generator();
  const bool main_next =
      !p3_air::main_next_row_columns(air).empty();

  std::vector<p3_commit::ProverOpeningRound<
      typename Traits::ProverData, EF>> rounds;
  if (random_pair)
    rounds.push_back({&random_pair->second, {{zeta}}});
  std::vector<EF> trace_points{zeta};
  if (main_next)
    trace_points.push_back(zeta_next);
  rounds.push_back({&trace_data, {std::move(trace_points)}});
  rounds.push_back(
      {&quotient_data,
       std::vector<std::vector<EF>>(num_chunks, {zeta})});
  profile_begin();
  auto [opened, opening_proof] =
      p3_commit::open_with_preprocessing<
          PcsOf<Config>, EF, ChallengerOf<Config>>(
          pcs, std::move(rounds), challenger, false);
  profile_end("PCS opening");
  const std::size_t trace_index =
      p3_commit::trace_opening_index<
          PcsOf<Config>, EF, ChallengerOf<Config>>;
  const std::size_t quotient_index =
      p3_commit::quotient_opening_index<
          PcsOf<Config>, EF, ChallengerOf<Config>>;
  StarkOpenedValues<EF> values;
  values.trace_local = opened.at(trace_index).at(0).at(0);
  if (main_next)
    values.trace_next = opened.at(trace_index).at(0).at(1);
  values.quotient_chunks.reserve(num_chunks);
  for (std::size_t chunk = 0; chunk < num_chunks; ++chunk)
    values.quotient_chunks.push_back(
        opened.at(quotient_index).at(chunk).at(0));
  if (random_pair)
    values.random = opened.at(0).at(0).at(0);

  return {
      {std::move(trace_commitment),
       std::move(quotient_commitment),
       std::move(random_commitment)},
      std::move(values), std::move(opening_proof),
      degree_bits};
}

template <class Config, class Air>
std::expected<void, VerificationError> verify(
    const Config &config, const Air &air,
    const StarkProof<Config> &proof,
    std::span<const ValOf<Config>> public_values = {}) {
  using F = ValOf<Config>;
  using EF = ChallengeOf<Config>;
  using Traits = PcsTraits<Config>;
  using Domain = DomainOf<Config>;
  const auto &pcs = config.pcs();
  const std::size_t is_zk = config.is_zk();
  const bool profile = std::getenv("P3_PROFILE") != nullptr;
  auto verify_profile_start = std::chrono::steady_clock::now();
  const auto verify_profile_mark = [&](const char *stage) {
    if (profile)
      std::cerr << "profile verify " << stage << ": "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() -
                       verify_profile_start)
                       .count()
                << " s\n";
    verify_profile_start = std::chrono::steady_clock::now();
  };
  if (proof.degree_bits < is_zk ||
      proof.degree_bits > pcs.log_max_lde_height())
    return std::unexpected(VerificationError{
        VerificationErrorCode::DegreeOutOfRange});
  const auto extended_degree_value =
      p3_util::checked_pow2(proof.degree_bits);
  if (!extended_degree_value)
    return std::unexpected(VerificationError{
        VerificationErrorCode::DegreeOutOfRange});
  if (public_values.size() !=
      p3_air::num_public_values(air))
    return std::unexpected(VerificationError{
        VerificationErrorCode::PublicValuesLengthMismatch,
        p3_air::num_public_values(air), public_values.size()});
  if (!valid_next_row_metadata(air))
    return std::unexpected(VerificationError{
        VerificationErrorCode::InvalidAirMetadata});

  const std::size_t extended_degree =
      *extended_degree_value;
  const std::size_t base_degree =
      extended_degree >> is_zk;
  const std::size_t base_degree_bits =
      proof.degree_bits - is_zk;
  const auto layout = p3_air::layout_from_air(air);
  const std::size_t log_chunks =
      log_num_quotient_chunks<F, EF>(
          air, layout, base_degree, is_zk);
  const std::size_t num_chunks =
      std::size_t{1} << (log_chunks + is_zk);
  const bool main_next =
      !p3_air::main_next_row_columns(air).empty();
  const bool trace_next_shape =
      main_next
          ? proof.opened_values.trace_next.has_value() &&
                proof.opened_values.trace_next->size() ==
                    air.width()
          : !proof.opened_values.trace_next.has_value();
  const bool random_presence =
      proof.commitments.random.has_value() ==
          (is_zk != 0) &&
      proof.opened_values.random.has_value() ==
          (is_zk != 0);
  if (!random_presence ||
      proof.opened_values.trace_local.size() != air.width() ||
      !trace_next_shape ||
      proof.opened_values.quotient_chunks.size() !=
          num_chunks ||
      (proof.opened_values.random &&
       proof.opened_values.random->size() !=
           p3_field::field_traits<EF>::DIMENSION))
    return std::unexpected(VerificationError{
        VerificationErrorCode::OpenedValuesShapeMismatch});
  for (const auto &chunk :
       proof.opened_values.quotient_chunks)
    if (chunk.size() !=
        p3_field::field_traits<EF>::DIMENSION)
      return std::unexpected(VerificationError{
          VerificationErrorCode::OpenedValuesShapeMismatch});

  const Domain trace_domain =
      pcs.natural_domain_for_degree(base_degree);
  const Domain extended_trace_domain =
      pcs.natural_domain_for_degree(extended_degree);
  const Domain quotient_domain =
      p3_commit::create_disjoint_domain(
          extended_trace_domain,
          extended_degree *
              (std::size_t{1} << log_chunks));
  const auto chunk_domains =
      p3_commit::split_domains(
          quotient_domain, num_chunks);
  std::vector<Domain> randomized_chunk_domains;
  randomized_chunk_domains.reserve(num_chunks);
  for (const Domain domain : chunk_domains)
    randomized_chunk_domains.push_back(
        pcs.natural_domain_for_degree(
            domain.size() << is_zk));

  auto challenger = config.initialise_challenger();
  challenger.observe(F::from_integer(proof.degree_bits));
  challenger.observe(F::from_integer(base_degree_bits));
  challenger.observe(F::from_integer(0));
  challenger.observe(proof.commitments.trace);
  for (const F value : public_values)
    challenger.observe(value);
  const EF alpha = challenger.template sample<EF>();
  challenger.observe(proof.commitments.quotient_chunks);
  if (proof.commitments.random)
    challenger.observe(*proof.commitments.random);
  const EF zeta = challenger.template sample<EF>();
  if (p3_commit::vanishing_poly_at_point(
          trace_domain, zeta) == p3_field::zero<EF>())
    return std::unexpected(VerificationError{
        VerificationErrorCode::OodPointInDomain});
  const EF zeta_next =
      zeta * trace_domain.subgroup_generator();

  std::vector<p3_commit::VerifierOpeningRound<
      Domain, typename Traits::Commitment, EF>> rounds;
  if (proof.commitments.random)
    rounds.push_back(
        {*proof.commitments.random,
         {{extended_trace_domain,
           {{zeta, *proof.opened_values.random}}}}});
  std::vector<std::pair<EF, std::vector<EF>>> trace_points{
      {zeta, proof.opened_values.trace_local}};
  if (main_next)
    trace_points.push_back(
        {zeta_next, *proof.opened_values.trace_next});
  rounds.push_back(
      {proof.commitments.trace,
       {{extended_trace_domain, std::move(trace_points)}}});
  std::vector<std::pair<
      Domain,
      std::vector<std::pair<EF, std::vector<EF>>>>>
      quotient_claims;
  quotient_claims.reserve(num_chunks);
  for (std::size_t chunk = 0; chunk < num_chunks; ++chunk)
    quotient_claims.push_back(
        {randomized_chunk_domains[chunk],
         {{zeta,
           proof.opened_values.quotient_chunks[chunk]}}});
  rounds.push_back(
      {proof.commitments.quotient_chunks,
       std::move(quotient_claims)});
  verify_profile_mark("setup");
  const auto pcs_result = pcs.template verify<EF>(
      std::move(rounds), proof.opening_proof, challenger);
  verify_profile_mark("PCS");
  if (!pcs_result)
    return std::unexpected(VerificationError{
        VerificationErrorCode::InvalidOpeningArgument});

  const EF quotient = recompose_quotient<F, EF>(
      chunk_domains, proof.opened_values.quotient_chunks,
      zeta);
  const auto selectors =
      p3_commit::selectors_at_point(trace_domain, zeta);
  const auto periodic_columns =
      p3_air::periodic_columns<F>(air);
  std::vector<EF> periodic;
  if (!periodic_columns.empty())
    periodic =
        p3_commit::evaluate_periodic_columns_at<F, EF>(
            trace_domain, periodic_columns, zeta);
  std::vector<EF> zero_next(
      air.width(), p3_field::zero<EF>());
  const std::span<const EF> trace_next =
      proof.opened_values.trace_next
          ? std::span<const EF>(
                *proof.opened_values.trace_next)
          : std::span<const EF>(zero_next);
  ConstraintFolder<F, EF, EF, EF> folder(
      proof.opened_values.trace_local, trace_next,
      public_values, periodic, selectors.is_first_row,
      selectors.is_last_row, selectors.is_transition,
      alpha);
  air.eval(folder);
  verify_profile_mark("constraints");
  if (folder.accumulator() * selectors.inv_vanishing !=
      quotient)
    return std::unexpected(VerificationError{
        VerificationErrorCode::OodEvaluationMismatch});
  return {};
}

} // namespace p3_uni_stark
