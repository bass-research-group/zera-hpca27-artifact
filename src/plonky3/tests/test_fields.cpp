#include "catch_amalgamated.hpp"
#include "p3_baby_bear.hpp"
#include "p3_field.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;
using namespace p3_field;

struct NotAField {};
static_assert(PrimeField32<BabyBear>);
static_assert(ExtensionField<Challenge, BabyBear>);
static_assert(PackedValue<NoPacking<BabyBear>>);
static_assert(PackedField<NoPacking<BabyBear>>);
static_assert(!PrimeCharacteristicRing<NotAField>);
static_assert(!Field<NotAField>);

TEST_CASE("BabyBear canonical construction and Rust golden vectors") {
  constexpr std::uint32_t p = 0x78000001;
  STATIC_REQUIRE(BabyBear::from_u32(100).as_canonical_u32() == 100);
  STATIC_REQUIRE(BabyBear::from_u64(p).as_canonical_u32() == 0);
  STATIC_REQUIRE(BabyBear::from_i64(-1).as_canonical_u32() == p - 1);
  STATIC_REQUIRE(BabyBear::from_u32(0x34167c58) * BabyBear::from_u32(0x61f3207b) ==
                 BabyBear::from_u32(0x1b5c8046));
  REQUIRE_FALSE(BabyBear::from_canonical_checked(p));
  REQUIRE_FALSE(BabyBear::from_canonical_checked(-1));
  REQUIRE(BabyBear::from_canonical_checked(p - 1).has_value());

  const auto bytes = BabyBear::from_u32(0x34167c58).to_bytes_le();
  REQUIRE(bytes == std::array<std::uint8_t, 4>{0x58, 0x7c, 0x16, 0x34});
  REQUIRE(BabyBear::from_bytes_le(bytes) == BabyBear::from_u32(0x34167c58));
  REQUIRE(BabyBear::from_u32(17).to_u32_words_le() == std::array<std::uint32_t, 1>{17});
  REQUIRE(BabyBear::from_u32(17).to_u64_words_le() == std::array<std::uint64_t, 1>{17});
}

TEST_CASE("BabyBear arithmetic is a field on boundary and deterministic random values") {
  constexpr std::uint32_t p = BabyBear::PRIME;
  const std::array<std::uint32_t, 8> boundary = {0, 1, 2, 3, p / 2, p - 3, p - 2, p - 1};
  for (auto x_raw : boundary) {
    const auto x = BabyBear::from_u32(x_raw);
    REQUIRE(x + zero<BabyBear>() == x);
    REQUIRE(x * one<BabyBear>() == x);
    REQUIRE(x + (-x) == zero<BabyBear>());
    REQUIRE(x.square() == x * x);
    if (x_raw != 0) REQUIRE(x * x.inverse() == one<BabyBear>());
  }
  REQUIRE_THROWS_AS(BabyBear::zero().inverse(), std::domain_error);
  REQUIRE_FALSE(BabyBear::zero().try_inverse());

  std::mt19937 rng(0x50334649);
  for (std::size_t i = 0; i < 2000; ++i) {
    auto a = BabyBear::from_u32(static_cast<std::uint32_t>(rng()));
    auto b = BabyBear::from_u32(static_cast<std::uint32_t>(rng()));
    auto c = BabyBear::from_u32(static_cast<std::uint32_t>(rng()));
    REQUIRE((a + b) + c == a + (b + c));
    REQUIRE((a * b) * c == a * (b * c));
    REQUIRE(a * (b + c) == a * b + a * c);
    REQUIRE(a.pow(0) == one<BabyBear>());
    REQUIRE(a.pow(7) == a.square().square() * a.square() * a);
    if (b != zero<BabyBear>()) REQUIRE((a / b) * b == a);
  }
}

#if defined(__AVX2__)
TEST_CASE("packed AVX2 BabyBear matches scalar arithmetic") {
  using Packed = p3_baby_bear::PackedBabyBearAVX2;
  std::mt19937 rng(0x41565832);
  for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
    std::array<BabyBear, Packed::WIDTH> a_values;
    std::array<BabyBear, Packed::WIDTH> b_values;
    for (std::size_t lane = 0; lane < Packed::WIDTH; ++lane) {
      a_values[lane] = BabyBear::from_u32(
          static_cast<std::uint32_t>(rng()));
      do {
        b_values[lane] = BabyBear::from_u32(
            static_cast<std::uint32_t>(rng()));
      } while (b_values[lane] == BabyBear::zero());
    }
    const Packed a = Packed::from_fn(
        [&](std::size_t lane) { return a_values[lane]; });
    const Packed b = Packed::from_fn(
        [&](std::size_t lane) { return b_values[lane]; });
    const Packed sum = a + b;
    const Packed difference = a - b;
    const Packed product = a * b;
    const Packed quotient = a / b;
    const Packed negative = -a;
    const Packed seventh = a.pow(7);
    for (std::size_t lane = 0; lane < Packed::WIDTH; ++lane) {
      REQUIRE(sum.extract(lane) == a_values[lane] + b_values[lane]);
      REQUIRE(difference.extract(lane) ==
              a_values[lane] - b_values[lane]);
      REQUIRE(product.extract(lane) == a_values[lane] * b_values[lane]);
      REQUIRE(quotient.extract(lane) == a_values[lane] / b_values[lane]);
      REQUIRE(negative.extract(lane) == -a_values[lane]);
      REQUIRE(seventh.extract(lane) == a_values[lane].pow(7));
    }
  }
  REQUIRE_THROWS_AS(Packed::zero().inverse(), std::domain_error);
  REQUIRE_THROWS_AS(Packed::zero().extract(Packed::WIDTH),
                    std::out_of_range);
}
#endif

TEST_CASE("BabyBear two-adic table has exact documented orders") {
  REQUIRE(BabyBear::two_adic_generator(27) == BabyBear::from_u32(0x1a427a41));
  for (std::size_t bits = 0; bits <= 27; ++bits) {
    const auto generator = BabyBear::two_adic_generator(bits);
    REQUIRE(exp_power_of_2(generator, bits) == one<BabyBear>());
    if (bits != 0) REQUIRE(exp_power_of_2(generator, bits - 1) != one<BabyBear>());
    if (bits != 0) REQUIRE(generator.square() == BabyBear::two_adic_generator(bits - 1));
  }
  REQUIRE_THROWS_AS(BabyBear::two_adic_generator(28), std::invalid_argument);
}

TEST_CASE("quartic extension basis, relation, arithmetic, and inversion") {
  const Challenge x = Challenge::basis(1);
  REQUIRE(x.square().square() == Challenge(BabyBear::from_u32(11)));
  REQUIRE(Challenge::basis(0) == Challenge::one());
  REQUIRE(Challenge(BabyBear::from_u32(9)).as_base() == BabyBear::from_u32(9));
  REQUIRE_FALSE((Challenge::one() + x).as_base());

  Challenge a{std::array{BabyBear::from_u32(1), BabyBear::from_u32(2),
                         BabyBear::from_u32(3), BabyBear::from_u32(4)}};
  Challenge b{std::array{BabyBear::from_u32(5), BabyBear::from_u32(6),
                         BabyBear::from_u32(7), BabyBear::from_u32(8)}};
  REQUIRE(a.square() == a * a);
  REQUIRE((a * b) * b.inverse() == a);
  REQUIRE((a + BabyBear::from_u32(3)) - BabyBear::from_u32(3) == a);
  REQUIRE(a * BabyBear::from_u32(7) == BabyBear::from_u32(7) * a);
  REQUIRE(a * a.inverse() == Challenge::one());
  REQUIRE_FALSE(Challenge::zero().try_inverse());
  REQUIRE_THROWS_AS(Challenge::zero().inverse(), std::domain_error);
}

TEST_CASE("quartic flattening, reconstruction, and two-adicity") {
  std::vector<Challenge> extensions = {
      Challenge::one(), Challenge(std::array{BabyBear::from_u32(2), BabyBear::from_u32(3),
                                             BabyBear::from_u32(5), BabyBear::from_u32(7)})};
  auto flat = flatten_to_base<BabyBear, 4>(extensions);
  REQUIRE(flat.size() == 8);
  REQUIRE(reconstitute_from_base<BabyBear, 4>(flat) == extensions);
  flat.push_back(BabyBear::zero());
  REQUIRE_THROWS_AS((reconstitute_from_base<BabyBear, 4>(flat)), std::invalid_argument);

  for (std::size_t bits = 0; bits <= 29; ++bits) {
    const auto generator = Challenge::two_adic_generator(bits);
    REQUIRE(exp_power_of_2(generator, bits) == Challenge::one());
    if (bits != 0) REQUIRE(exp_power_of_2(generator, bits - 1) != Challenge::one());
  }
  REQUIRE(Challenge::two_adic_generator(28).as_basis_coefficients()[2] ==
          BabyBear::from_u32(1996171314));
  REQUIRE(Challenge::two_adic_generator(29).as_basis_coefficients()[3] ==
          BabyBear::from_u32(124907976));
}

TEST_CASE("powers, packed scalar, helpers, and batch inversion") {
  auto view = powers(BabyBear::from_u32(3));
  auto it = view.begin();
  REQUIRE(*it == BabyBear::one()); ++it;
  REQUIRE(*it == BabyBear::from_u32(3)); ++it;
  REQUIRE(*it == BabyBear::from_u32(9));

  auto packed = NoPacking<BabyBear>::broadcast(BabyBear::from_u32(12));
  REQUIRE(packed.extract(0) == BabyBear::from_u32(12));
  REQUIRE_THROWS_AS(packed.extract(1), std::out_of_range);
  std::vector<BabyBear> scalars = {BabyBear::from_u32(2), BabyBear::from_u32(3)};
  auto [packed_slice, suffix] = NoPacking<BabyBear>::pack_slice_with_suffix(
      std::span<const BabyBear>(scalars));
  REQUIRE(packed_slice.size() == 2);
  REQUIRE(suffix.empty());

  auto inverses = batch_multiplicative_inverse<BabyBear>(scalars);
  REQUIRE(inverses.size() == scalars.size());
  REQUIRE(inverses[0] * scalars[0] == BabyBear::one());
  REQUIRE(inverses[1] * scalars[1] == BabyBear::one());
  REQUIRE(batch_multiplicative_inverse<BabyBear>({}).empty());
  std::vector<BabyBear> with_zero = {BabyBear::one(), BabyBear::zero()};
  REQUIRE_THROWS_AS(batch_multiplicative_inverse<BabyBear>(with_zero), std::domain_error);

  std::vector<BabyBear> large_batch(5000);
  for (std::size_t i = 0; i < large_batch.size(); ++i)
    large_batch[i] = BabyBear::from_u64(i + 1);
  const auto large_inverses =
      batch_multiplicative_inverse<BabyBear>(large_batch);
  for (std::size_t i = 0; i < large_batch.size(); ++i)
    REQUIRE(large_inverses[i] * large_batch[i] == BabyBear::one());

  scale_slice_in_place<BabyBear>(scalars, BabyBear::from_u32(2));
  REQUIRE(scalars == std::vector{BabyBear::from_u32(4), BabyBear::from_u32(6)});
  const std::vector<BabyBear> other = {BabyBear::one(), BabyBear::from_u32(2)};
  add_scaled_slice_in_place<BabyBear>(scalars, other, BabyBear::from_u32(3));
  REQUIRE(scalars == std::vector{BabyBear::from_u32(7), BabyBear::from_u32(12)});
  REQUIRE(dot_product<BabyBear>(std::span<const BabyBear>(scalars), other) == BabyBear::from_u32(31));
}

TEST_CASE("two-adic multiplicative cosets validate and enumerate") {
  using Coset = TwoAdicMultiplicativeCoset<BabyBear>;
  REQUIRE_FALSE(Coset::new_(BabyBear::zero(), 3));
  REQUIRE_FALSE(Coset::new_(BabyBear::one(), 28));
  auto maybe_coset = Coset::new_(BabyBear::from_u32(7), 3);
  REQUIRE(maybe_coset);
  auto coset = *maybe_coset;
  REQUIRE(coset.size() == 8);
  REQUIRE(coset.element(4) == coset.shift() * coset.subgroup_generator().pow(4));
  auto elements = coset.elements();
  REQUIRE(elements.size() == 8);
  for (const auto element : elements) REQUIRE(coset.contains(element));
  REQUIRE_FALSE(coset.contains(BabyBear::zero()));
  REQUIRE(coset.element(9) == coset.element(1));
  REQUIRE(coset.shrink_coset(2)->size() == 2);
  REQUIRE_FALSE(coset.shrink_coset(4));
  REQUIRE(coset.exp_power_of_2(2)->shift() == exp_power_of_2(coset.shift(), 2));
}
