#pragma once

#include "p3_field.hpp"

#include <span>
#include <stdexcept>
#include <utility>

namespace p3_dft {

template <p3_field::Field F> class DifButterfly {
public:
  explicit constexpr DifButterfly(F twiddle) : twiddle_(twiddle) {}

  constexpr std::pair<F, F> apply(F x1, F x2) const {
    return {x1 + x2, (x1 - x2) * twiddle_};
  }

  void apply_to_rows(std::span<F> row1, std::span<F> row2) const {
    if (row1.size() != row2.size())
      throw std::invalid_argument("butterfly row widths differ");
    using PackedF = typename p3_field::field_traits<F>::Packing;
    std::size_t i = 0;
    if constexpr (PackedF::WIDTH > 1 &&
                  requires(const F *source, F *destination, PackedF packed) {
                    {
                      PackedF::load_unaligned(source)
                    } -> std::same_as<PackedF>;
                    packed.store_unaligned(destination);
                  }) {
      const PackedF twiddle = PackedF::broadcast(twiddle_);
      for (; i + PackedF::WIDTH <= row1.size(); i += PackedF::WIDTH) {
        const PackedF x1 = PackedF::load_unaligned(row1.data() + i);
        const PackedF x2 = PackedF::load_unaligned(row2.data() + i);
        (x1 + x2).store_unaligned(row1.data() + i);
        ((x1 - x2) * twiddle).store_unaligned(row2.data() + i);
      }
    }
    for (; i < row1.size(); ++i) {
      const auto [y1, y2] = apply(row1[i], row2[i]);
      row1[i] = y1;
      row2[i] = y2;
    }
  }

  constexpr F twiddle() const { return twiddle_; }

private:
  F twiddle_;
};

template <p3_field::Field F> class DitButterfly {
public:
  explicit constexpr DitButterfly(F twiddle) : twiddle_(twiddle) {}

  constexpr std::pair<F, F> apply(F x1, F x2) const {
    const F scaled = x2 * twiddle_;
    return {x1 + scaled, x1 - scaled};
  }

  void apply_to_rows(std::span<F> row1, std::span<F> row2) const {
    if (row1.size() != row2.size())
      throw std::invalid_argument("butterfly row widths differ");
    using PackedF = typename p3_field::field_traits<F>::Packing;
    std::size_t i = 0;
    if constexpr (PackedF::WIDTH > 1 &&
                  requires(const F *source, F *destination, PackedF packed) {
                    {
                      PackedF::load_unaligned(source)
                    } -> std::same_as<PackedF>;
                    packed.store_unaligned(destination);
                  }) {
      const PackedF twiddle = PackedF::broadcast(twiddle_);
      constexpr std::size_t step = 4 * PackedF::WIDTH;
      for (; i + step <= row1.size(); i += step) {
        const PackedF a1 = PackedF::load_unaligned(row1.data() + i);
        const PackedF b1 =
            PackedF::load_unaligned(row1.data() + i + PackedF::WIDTH);
        const PackedF c1 =
            PackedF::load_unaligned(row1.data() + i + 2 * PackedF::WIDTH);
        const PackedF d1 =
            PackedF::load_unaligned(row1.data() + i + 3 * PackedF::WIDTH);
        const PackedF a2 = PackedF::load_unaligned(row2.data() + i);
        const PackedF b2 =
            PackedF::load_unaligned(row2.data() + i + PackedF::WIDTH);
        const PackedF c2 =
            PackedF::load_unaligned(row2.data() + i + 2 * PackedF::WIDTH);
        const PackedF d2 =
            PackedF::load_unaligned(row2.data() + i + 3 * PackedF::WIDTH);
        const PackedF a2t = a2 * twiddle;
        const PackedF b2t = b2 * twiddle;
        const PackedF c2t = c2 * twiddle;
        const PackedF d2t = d2 * twiddle;
        (a1 + a2t).store_unaligned(row1.data() + i);
        (a1 - a2t).store_unaligned(row2.data() + i);
        (b1 + b2t).store_unaligned(row1.data() + i + PackedF::WIDTH);
        (b1 - b2t).store_unaligned(row2.data() + i + PackedF::WIDTH);
        (c1 + c2t).store_unaligned(row1.data() + i + 2 * PackedF::WIDTH);
        (c1 - c2t).store_unaligned(row2.data() + i + 2 * PackedF::WIDTH);
        (d1 + d2t).store_unaligned(row1.data() + i + 3 * PackedF::WIDTH);
        (d1 - d2t).store_unaligned(row2.data() + i + 3 * PackedF::WIDTH);
      }
      for (; i + PackedF::WIDTH <= row1.size(); i += PackedF::WIDTH) {
        const PackedF x1 = PackedF::load_unaligned(row1.data() + i);
        const PackedF x2 = PackedF::load_unaligned(row2.data() + i);
        const PackedF scaled = x2 * twiddle;
        (x1 + scaled).store_unaligned(row1.data() + i);
        (x1 - scaled).store_unaligned(row2.data() + i);
      }
    }
    for (; i < row1.size(); ++i) {
      const auto [y1, y2] = apply(row1[i], row2[i]);
      row1[i] = y1;
      row2[i] = y2;
    }
  }

  void apply_to_rows_out_of_place(std::span<const F> source1,
                                  std::span<const F> source2,
                                  std::span<F> destination1,
                                  std::span<F> destination2) const {
    if (source1.size() != source2.size() ||
        source1.size() != destination1.size() ||
        source1.size() != destination2.size())
      throw std::invalid_argument("butterfly row widths differ");
    using PackedF = typename p3_field::field_traits<F>::Packing;
    std::size_t i = 0;
    if constexpr (PackedF::WIDTH > 1 &&
                  requires(const F *source, F *destination, PackedF packed) {
                    {
                      PackedF::load_unaligned(source)
                    } -> std::same_as<PackedF>;
                    packed.store_unaligned(destination);
                  }) {
      const PackedF twiddle = PackedF::broadcast(twiddle_);
      constexpr std::size_t step = 4 * PackedF::WIDTH;
      for (; i + step <= source1.size(); i += step) {
        const PackedF a1 = PackedF::load_unaligned(source1.data() + i);
        const PackedF b1 =
            PackedF::load_unaligned(source1.data() + i + PackedF::WIDTH);
        const PackedF c1 =
            PackedF::load_unaligned(source1.data() + i + 2 * PackedF::WIDTH);
        const PackedF d1 =
            PackedF::load_unaligned(source1.data() + i + 3 * PackedF::WIDTH);
        const PackedF a2 = PackedF::load_unaligned(source2.data() + i);
        const PackedF b2 =
            PackedF::load_unaligned(source2.data() + i + PackedF::WIDTH);
        const PackedF c2 =
            PackedF::load_unaligned(source2.data() + i + 2 * PackedF::WIDTH);
        const PackedF d2 =
            PackedF::load_unaligned(source2.data() + i + 3 * PackedF::WIDTH);
        const PackedF a2t = a2 * twiddle;
        const PackedF b2t = b2 * twiddle;
        const PackedF c2t = c2 * twiddle;
        const PackedF d2t = d2 * twiddle;
        (a1 + a2t).store_unaligned(destination1.data() + i);
        (a1 - a2t).store_unaligned(destination2.data() + i);
        (b1 + b2t).store_unaligned(destination1.data() + i + PackedF::WIDTH);
        (b1 - b2t).store_unaligned(destination2.data() + i + PackedF::WIDTH);
        (c1 + c2t).store_unaligned(destination1.data() + i +
                                   2 * PackedF::WIDTH);
        (c1 - c2t).store_unaligned(destination2.data() + i +
                                   2 * PackedF::WIDTH);
        (d1 + d2t).store_unaligned(destination1.data() + i +
                                   3 * PackedF::WIDTH);
        (d1 - d2t).store_unaligned(destination2.data() + i +
                                   3 * PackedF::WIDTH);
      }
      for (; i + PackedF::WIDTH <= source1.size(); i += PackedF::WIDTH) {
        const PackedF x1 = PackedF::load_unaligned(source1.data() + i);
        const PackedF x2 = PackedF::load_unaligned(source2.data() + i);
        const PackedF scaled = x2 * twiddle;
        (x1 + scaled).store_unaligned(destination1.data() + i);
        (x1 - scaled).store_unaligned(destination2.data() + i);
      }
    }
    for (; i < source1.size(); ++i) {
      const auto [y1, y2] = apply(source1[i], source2[i]);
      destination1[i] = y1;
      destination2[i] = y2;
    }
  }

  constexpr F twiddle() const { return twiddle_; }

private:
  F twiddle_;
};

class TwiddleFreeButterfly {
public:
  template <p3_field::Field F>
  constexpr std::pair<F, F> apply(F x1, F x2) const {
    return {x1 + x2, x1 - x2};
  }

  template <p3_field::Field F>
  void apply_to_rows(std::span<F> row1, std::span<F> row2) const {
    if (row1.size() != row2.size())
      throw std::invalid_argument("butterfly row widths differ");
    using PackedF = typename p3_field::field_traits<F>::Packing;
    std::size_t i = 0;
    if constexpr (PackedF::WIDTH > 1 &&
                  requires(const F *source, F *destination, PackedF packed) {
                    {
                      PackedF::load_unaligned(source)
                    } -> std::same_as<PackedF>;
                    packed.store_unaligned(destination);
                  }) {
      for (; i + PackedF::WIDTH <= row1.size(); i += PackedF::WIDTH) {
        const PackedF x1 = PackedF::load_unaligned(row1.data() + i);
        const PackedF x2 = PackedF::load_unaligned(row2.data() + i);
        (x1 + x2).store_unaligned(row1.data() + i);
        (x1 - x2).store_unaligned(row2.data() + i);
      }
    }
    for (; i < row1.size(); ++i) {
      const auto [y1, y2] = apply(row1[i], row2[i]);
      row1[i] = y1;
      row2[i] = y2;
    }
  }
};

} // namespace p3_dft
