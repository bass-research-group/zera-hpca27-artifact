#pragma once

#include <concepts>
#include <iterator>
#include <ranges>
#include "p3_util/expected.hpp"

#include <type_traits>
#include <utility>

namespace p3_util {

template <std::ranges::view A, std::ranges::view B>
  requires std::ranges::input_range<A> && std::ranges::input_range<B>
class ZipEqView : public std::ranges::view_interface<ZipEqView<A, B>> {
  template <bool Const> class Iterator;
  template <bool Const> class Sentinel;

public:
  ZipEqView() requires std::default_initializable<A> &&
                           std::default_initializable<B> = default;
  constexpr ZipEqView(A a, B b) : a_(std::move(a)), b_(std::move(b)) {}

  constexpr auto begin() {
    return Iterator<false>(std::ranges::begin(a_), std::ranges::begin(b_));
  }
  constexpr auto end() { return Sentinel<false>(std::ranges::end(a_)); }

  constexpr auto begin() const
    requires std::ranges::range<const A> && std::ranges::range<const B>
  {
    return Iterator<true>(std::ranges::begin(a_), std::ranges::begin(b_));
  }
  constexpr auto end() const
    requires std::ranges::range<const A> && std::ranges::range<const B>
  {
    return Sentinel<true>(std::ranges::end(a_));
  }

  constexpr auto size()
    requires std::ranges::sized_range<A>
  {
    return std::ranges::size(a_);
  }
  constexpr auto size() const
    requires std::ranges::sized_range<const A>
  {
    return std::ranges::size(a_);
  }

private:
  template <bool Const> class Iterator {
    using AV = std::conditional_t<Const, const A, A>;
    using BV = std::conditional_t<Const, const B, B>;
    using AI = std::ranges::iterator_t<AV>;
    using BI = std::ranges::iterator_t<BV>;

  public:
    using iterator_concept = std::input_iterator_tag;
    using difference_type = std::common_type_t<std::ranges::range_difference_t<AV>,
                                               std::ranges::range_difference_t<BV>>;
    using value_type =
        std::pair<std::ranges::range_value_t<AV>, std::ranges::range_value_t<BV>>;

    Iterator() requires std::default_initializable<AI> &&
                            std::default_initializable<BI> = default;
    constexpr Iterator(AI a, BI b) : a_(std::move(a)), b_(std::move(b)) {}

    constexpr auto operator*() const {
      return std::pair<std::ranges::range_reference_t<AV>,
                       std::ranges::range_reference_t<BV>>(*a_, *b_);
    }
    constexpr Iterator &operator++() {
      ++a_;
      ++b_;
      return *this;
    }
    constexpr void operator++(int) { ++*this; }

  private:
    friend class Sentinel<Const>;
    AI a_;
    BI b_;
  };

  template <bool Const> class Sentinel {
    using AV = std::conditional_t<Const, const A, A>;
    using AS = std::ranges::sentinel_t<AV>;

  public:
    Sentinel() requires std::default_initializable<AS> = default;
    constexpr explicit Sentinel(AS end) : end_(std::move(end)) {}

    friend constexpr bool operator==(const Iterator<Const> &it,
                                     const Sentinel &sentinel) {
      return it.a_ == sentinel.end_;
    }

  private:
    AS end_;
  };

  A a_;
  B b_;
};

template <std::ranges::viewable_range A, std::ranges::viewable_range B,
          class Error>
  requires std::ranges::sized_range<A> && std::ranges::sized_range<B>
constexpr auto zip_eq(A &&a, B &&b, Error &&error) {
  using AV = std::views::all_t<A>;
  using BV = std::views::all_t<B>;
  using E = std::decay_t<Error>;
  using Result = std::expected<ZipEqView<AV, BV>, E>;
  if (std::ranges::size(a) != std::ranges::size(b))
    return Result(std::unexpected<E>(std::forward<Error>(error)));
  return Result(std::in_place, std::views::all(std::forward<A>(a)),
                std::views::all(std::forward<B>(b)));
}

} // namespace p3_util
