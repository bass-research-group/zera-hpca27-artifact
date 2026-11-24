#pragma once

#include <concepts>
#include <cstdint>
#include <random>

namespace p3_field {

template <class F, std::uniform_random_bit_generator Rng>
F sample_field(Rng &rng) {
  std::uniform_int_distribution<std::uint32_t> distribution(
      0, F::PRIME - 1);
  return F::from_u32(distribution(rng));
}

} // namespace p3_field
