#include "p3_baby_bear.hpp"
#include "p3_field.hpp"
#include "p3_matrix.hpp"
#include "p3_util.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>
namespace {
using BabyBear = p3_baby_bear::BabyBear;
using Challenge = p3_baby_bear::Challenge;
using Clock = std::chrono::steady_clock;
constexpr auto target = std::chrono::milliseconds(100);
constexpr std::size_t samples = 7;
template <class T> inline void black_box(const T &value) { asm volatile("" : : "g"(&value) : "memory"); }
template <class F> auto timed(std::uint64_t n, F &function) {
  const auto start = Clock::now(); std::uint64_t sum = 0;
  for (std::uint64_t i = 0; i < n; ++i) sum ^= function();
  black_box(sum); return std::pair{Clock::now() - start, sum};
}
template <class F> void bench(std::string_view name, std::uint64_t ops, F function) {
  black_box(function()); std::uint64_t n = 1;
  while (true) {
    const auto [elapsed, sum] = timed(n, function); black_box(sum);
    if (elapsed >= target || n >= (std::uint64_t{1} << 30)) break;
    const auto elapsed_ns = std::max<std::int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    const auto target_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(target).count();
    n *= std::clamp<std::uint64_t>(static_cast<std::uint64_t>(target_ns / elapsed_ns), 2, 16);
  }
  std::vector<double> times; std::uint64_t sum = 0;
  for (std::size_t i = 0; i < samples; ++i) {
    const auto [elapsed, value] = timed(n, function); sum ^= value;
    times.push_back(std::chrono::duration<double, std::nano>(elapsed).count() / static_cast<double>(n * ops));
  }
  std::ranges::sort(times);
  std::cout << name << ',' << std::fixed << std::setprecision(6) << times[samples / 2] << ',' << sum << '\n';
}
std::vector<BabyBear> fields(std::size_t n, std::uint64_t offset) {
  std::vector<BabyBear> result; result.reserve(n);
  for (std::size_t i = 0; i < n; ++i) result.push_back(BabyBear::from_u64((static_cast<std::uint64_t>(i) * 1'664'525 + offset) % 2'013'265'921));
  return result;
}
}
int main() {
  std::cout << "benchmark,ns_per_logical_op,checksum\n";
  constexpr std::size_t n = std::size_t{1} << 16;
  const auto a = fields(n, 1'013'904'223), b = fields(n, 97'531); std::vector<BabyBear> out(n);
  bench("p3_baby_bear/add", n, [&] { for (std::size_t i = 0; i < n; ++i) out[i] = a[i] + b[i]; black_box(out); return out[n/2].as_canonical_u64(); });
  bench("p3_monty_31/mul", n, [&] { for (std::size_t i = 0; i < n; ++i) out[i] = a[i] * b[i]; black_box(out); return out[n/2].as_canonical_u64(); });
  auto value = BabyBear::from_u64(1'234'567);
  bench("p3_monty_31/inverse", 256, [&] { for (std::size_t i = 0; i < 256; ++i) value = value.inverse() + BabyBear::one(); return value.as_canonical_u64(); });
  std::vector<Challenge> ea, eb; ea.reserve(n/4); eb.reserve(n/4);
  for (std::size_t i = 0; i < n/4; ++i) {
    ea.emplace_back(std::array{a[4*i], a[4*i+1], a[4*i+2], a[4*i+3]});
    eb.emplace_back(std::array{b[4*i], b[4*i+1], b[4*i+2], b[4*i+3]});
  }
  std::vector<Challenge> eo(n/4);
  bench("p3_field/extension_mul", n/4, [&] { for (std::size_t i = 0; i < n/4; ++i) eo[i] = ea[i] * eb[i]; black_box(eo); return eo[n/8].as_basis_coefficients()[0].as_canonical_u64(); });
  auto inverse_input = fields(n, 7); for (auto &x : inverse_input) x += BabyBear::one();
  bench("p3_field/batch_inverse", n, [&] { auto result = p3_field::batch_multiplicative_inverse<BabyBear>(inverse_input); black_box(result); return result[n/2].as_canonical_u64(); });
  constexpr std::size_t w = 64, h = std::size_t{1} << 14;
  auto matrix_values = fields(w*h, 19); p3_matrix::RowMajorMatrix<BabyBear> scale(matrix_values, w);
  bench("p3_matrix/scale", w*h, [&] { scale.scale(BabyBear::from_u64(31)); black_box(scale); return scale.values()[w*h/2].as_canonical_u64(); });
  p3_matrix::RowMajorMatrix<BabyBear> reverse(std::move(matrix_values), w);
  bench("p3_matrix/reverse_rows", w*h, [&] { p3_matrix::reverse_matrix_index_bits(reverse); black_box(reverse); return reverse.values()[w*h/3].as_canonical_u64(); });
  constexpr std::size_t dh = 4096; p3_matrix::RowMajorMatrix<BabyBear> dot(fields(w*dh, 29), w); const auto base_weights = fields(dh, 43); std::vector<Challenge> weights; weights.reserve(dh); for (auto x : base_weights) weights.emplace_back(x);
  bench("p3_matrix/columnwise_dot_product", w*dh, [&] { auto result = p3_matrix::columnwise_dot_product<BabyBear, Challenge>(dot, weights); black_box(result); return result[w/2].as_basis_coefficients()[0].as_canonical_u64(); });
  std::size_t acc = 0;
  bench("p3_util/reverse_bits_len", n, [&] { for (std::size_t i = 0; i < n; ++i) acc ^= p3_util::reverse_bits_len(i, 16); return static_cast<std::uint64_t>(acc); });
  std::vector<std::uint32_t> slice(std::size_t{1} << 20); for (std::size_t i = 0; i < slice.size(); ++i) slice[i] = static_cast<std::uint32_t>(i);
  bench("p3_util/reverse_slice_index_bits", slice.size(), [&] { p3_util::reverse_slice_index_bits<std::uint32_t>(slice); black_box(slice); return static_cast<std::uint64_t>(slice[slice.size()/3]); });
}
