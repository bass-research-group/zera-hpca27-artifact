#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace p3_symmetric {

template <class FieldTag, class Word, std::size_t DigestElems> class Hash {
 public:
  using field_tag = FieldTag;
  using word_type = Word;
  using digest_type = std::array<Word, DigestElems>;

  explicit constexpr Hash(digest_type digest) : digest_(std::move(digest)) {}

  constexpr digest_type &digest() & noexcept { return digest_; }
  constexpr const digest_type &digest() const & noexcept { return digest_; }
  constexpr digest_type into_digest() && noexcept(
      std::is_nothrow_move_constructible_v<digest_type>) {
    return std::move(digest_);
  }

  constexpr auto begin() noexcept { return digest_.begin(); }
  constexpr auto end() noexcept { return digest_.end(); }
  constexpr auto begin() const noexcept { return digest_.begin(); }
  constexpr auto end() const noexcept { return digest_.end(); }
  constexpr auto cbegin() const noexcept { return digest_.cbegin(); }
  constexpr auto cend() const noexcept { return digest_.cend(); }

  friend constexpr bool operator==(const Hash &, const Hash &) = default;
  friend constexpr bool operator==(const Hash &hash,
                                   const digest_type &digest) {
    return hash.digest_ == digest;
  }
  friend constexpr bool operator==(const digest_type &digest,
                                   const Hash &hash) {
    return hash == digest;
  }

 private:
  digest_type digest_;
};

template <class FieldTag, class Digest> class MerkleCap {
 public:
  using field_tag = FieldTag;
  using digest_type = Digest;

  explicit MerkleCap(std::vector<Digest> roots) : roots_(std::move(roots)) {
    if (roots_.empty() || !std::has_single_bit(roots_.size()))
      throw std::invalid_argument(
          "Merkle cap must contain a power-of-two number of roots");
  }

  template <class Word, std::size_t N>
    requires std::same_as<Digest, std::array<Word, N>>
  explicit MerkleCap(Hash<FieldTag, Word, N> hash)
      : roots_{std::move(hash).into_digest()} {}

  [[nodiscard]] constexpr std::size_t num_roots() const noexcept {
    return roots_.size();
  }

  [[nodiscard]] constexpr std::size_t height() const noexcept {
    return static_cast<std::size_t>(std::countr_zero(num_roots()));
  }

  [[nodiscard]] constexpr std::span<const Digest> roots() const noexcept {
    return roots_;
  }

  constexpr Digest &operator[](std::size_t index) { return roots_.at(index); }
  constexpr const Digest &operator[](std::size_t index) const {
    return roots_.at(index);
  }
  constexpr Digest &at(std::size_t index) { return roots_.at(index); }
  constexpr const Digest &at(std::size_t index) const {
    return roots_.at(index);
  }

  constexpr auto begin() noexcept { return roots_.begin(); }
  constexpr auto end() noexcept { return roots_.end(); }
  constexpr auto begin() const noexcept { return roots_.begin(); }
  constexpr auto end() const noexcept { return roots_.end(); }
  constexpr auto cbegin() const noexcept { return roots_.cbegin(); }
  constexpr auto cend() const noexcept { return roots_.cend(); }

  std::vector<Digest> into_roots() && noexcept(
      std::is_nothrow_move_constructible_v<std::vector<Digest>>) {
    return std::move(roots_);
  }

  friend bool operator==(const MerkleCap &, const MerkleCap &) = default;

 private:
  std::vector<Digest> roots_;
};

} // namespace p3_symmetric
