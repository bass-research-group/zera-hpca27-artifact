#pragma once

#include "field.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <vector>

namespace p3_field {

template <PrimeCharacteristicRing R, class Inverse>
void batch_multiplicative_inverse_general(std::span<const R> input, std::span<R> output,
                                          Inverse inverse) {
  if (input.size() != output.size()) throw std::invalid_argument("batch inverse lengths differ");
  if (input.empty()) return;
  constexpr std::size_t parallel_threshold = 4096;
  constexpr std::size_t block_size = 1024;
  if (input.size() >= parallel_threshold &&
      std::getenv("P3_PARALLEL_BATCH_INVERSE_DISABLE") == nullptr) {
    const std::size_t block_count =
        (input.size() + block_size - 1) / block_size;
    std::vector<R> block_products(block_count);
    std::vector<R> block_inverses(block_count);

    cilk_for (std::ptrdiff_t signed_block = 0;
              signed_block < static_cast<std::ptrdiff_t>(block_count);
              ++signed_block) {
      const std::size_t block = static_cast<std::size_t>(signed_block);
      const std::size_t begin = block * block_size;
      const std::size_t end = std::min(begin + block_size, input.size());
      R product = one<R>();
      for (std::size_t i = begin; i < end; ++i) {
        output[i] = product;
        product *= input[i];
      }
      block_products[block] = product;
    }

    block_inverses[0] = one<R>();
    for (std::size_t block = 1; block < block_count; ++block)
      block_inverses[block] =
          block_inverses[block - 1] * block_products[block - 1];
    R product_inverse =
        inverse(block_inverses.back() * block_products.back());
    for (std::size_t block = block_count; block-- != 0;) {
      block_inverses[block] *= product_inverse;
      product_inverse *= block_products[block];
    }

    cilk_for (std::ptrdiff_t signed_block = 0;
              signed_block < static_cast<std::ptrdiff_t>(block_count);
              ++signed_block) {
      const std::size_t block = static_cast<std::size_t>(signed_block);
      const std::size_t begin = block * block_size;
      const std::size_t end = std::min(begin + block_size, input.size());
      R inverse_product = block_inverses[block];
      for (std::size_t i = end; i-- != begin;) {
        output[i] *= inverse_product;
        inverse_product *= input[i];
      }
    }
    return;
  }
  output[0] = one<R>();
  for (std::size_t i = 1; i < input.size(); ++i) output[i] = output[i - 1] * input[i - 1];
  R product_inverse = inverse(output.back() * input.back());
  for (std::size_t i = input.size(); i-- != 0;) {
    output[i] *= product_inverse;
    product_inverse *= input[i];
  }
}

template <Field F> std::vector<F> batch_multiplicative_inverse(std::span<const F> input) {
  std::vector<F> output(input.size());
  batch_multiplicative_inverse_general<F>(input, output, [](F value) { return value.inverse(); });
  return output;
}

template <Field F> std::vector<std::optional<F>> batch_multiplicative_inverse_allowing_zero(
    std::span<const F> input) {
  std::vector<std::optional<F>> output;
  output.reserve(input.size());
  for (F value : input) output.push_back(value.try_inverse());
  return output;
}

}  // namespace p3_field
