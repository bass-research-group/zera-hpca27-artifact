#include "p3_sha256.hpp"

#include <catch_amalgamated.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using p3_sha256::Digest;
using p3_sha256::Sha256;
using p3_sha256::Sha256Compress;

constexpr std::uint8_t hex_nibble(char digit) {
  if (digit >= '0' && digit <= '9')
    return static_cast<std::uint8_t>(digit - '0');
  if (digit >= 'a' && digit <= 'f')
    return static_cast<std::uint8_t>(digit - 'a' + 10);
  throw "invalid hexadecimal digit";
}

constexpr Digest digest_from_hex(std::string_view hex) {
  if (hex.size() != 64)
    throw "SHA-256 digest must have 64 hexadecimal digits";
  Digest digest{};
  for (std::size_t i = 0; i < digest.size(); ++i)
    digest[i] = static_cast<std::uint8_t>(
        (hex_nibble(hex[2 * i]) << 4U) | hex_nibble(hex[2 * i + 1]));
  return digest;
}

std::vector<std::uint8_t> bytes(std::string_view string) {
  return {string.begin(), string.end()};
}

TEST_CASE("SHA-256 matches standard short-message vectors", "[sha256]") {
  const Sha256 sha256;

  CHECK(sha256.hash_iter(std::span<const std::uint8_t>{}) ==
        digest_from_hex(
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855"));
  CHECK(sha256.hash_iter(bytes("abc")) ==
        digest_from_hex(
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad"));
  CHECK(sha256.hash_iter(bytes("hello world")) ==
        digest_from_hex(
            "b94d27b9934d3e08a52e52d7da7dabf"
            "ac484efe37a5380ee9088f7ace2efcde9"));
  CHECK(sha256.hash_iter(bytes(
            "abcdbcdecdefdefgefghfghighijhijk"
            "ijkljklmklmnlmnomnopnopq")) ==
        digest_from_hex(
            "248d6a61d20638b8e5c026930c3e6039"
            "a33ce45964ff2167f6ecedd419db06c1"));
}

TEST_CASE("SHA-256 padding boundaries match independent vectors",
          "[sha256]") {
  struct Vector {
    std::size_t length;
    std::string_view digest;
  };
  constexpr std::array vectors{
      Vector{55,
             "9f4390f8d30c2dd92ec9f095b65e2b9"
             "ae9b0a925a5258e241c9f1e910f734318"},
      Vector{56,
             "b35439a4ac6f0948b6d6f9e3c6af0f5"
             "f590ce20f1bde7090ef7970686ec6738a"},
      Vector{63,
             "7d3e74a05d7db15bce4ad9ec0658ea98"
             "e3f06eeecf16b4c6fff2da457ddc2f34"},
      Vector{64,
             "ffe054fe7ae0cb6dc65c3af9b61d5209"
             "f439851db43d0ba5997337df154668eb"},
      Vector{65,
             "635361c48bb9eab14198e76ea8ab7f1a"
             "41685d6ad62aa9146d301d4f17eb0ae0"},
  };

  const Sha256 sha256;
  for (const auto &[length, expected] : vectors) {
    INFO("message length = " << length);
    CHECK(sha256.hash_iter(std::vector<std::uint8_t>(length, 'a')) ==
          digest_from_hex(expected));
  }
}

TEST_CASE("SHA-256 handles the million-a FIPS vector", "[sha256]") {
  const std::vector<std::uint8_t> input(1'000'000, 'a');
  CHECK(Sha256{}.hash_iter(input) ==
        digest_from_hex(
            "cdc76e5c9914fb9281a1c7e284d73e67"
            "f1809a48a497200e046d39ccc7112cd0"));
}

TEST_CASE("SHA-256 generic input ranges preserve byte order", "[sha256]") {
  const auto contiguous = bytes("range-backed SHA-256");
  const std::list<std::uint8_t> non_contiguous(contiguous.begin(),
                                                contiguous.end());
  const Sha256 sha256;

  const auto expected = sha256.hash_iter(
      std::span<const std::uint8_t>(contiguous.data(), contiguous.size()));
  CHECK(sha256.hash_iter(contiguous) == expected);
  CHECK(sha256.hash_iter(non_contiguous) == expected);
  CHECK(sha256.hash_iter(contiguous) == expected);
}

TEST_CASE("SHA-256 two-to-one compression omits preprocessing", "[sha256]") {
  Digest left{};
  Digest right{};
  right[0] = 0x80U;
  right[30] = 1U;

  CHECK(Sha256Compress{}.compress({left, right}) ==
        Sha256{}.hash_iter(left));
}

TEST_CASE("SHA-256 compression has stable upstream-compatible bytes",
          "[sha256]") {
  std::array<Digest, 2> input{};
  for (std::size_t i = 0; i < 64; ++i)
    input[i / 32][i % 32] = static_cast<std::uint8_t>(i);

  CHECK(Sha256Compress{}.compress(input) ==
        digest_from_hex(
            "fc99a2df88f42a7a7bb9d18033cdc6a2"
            "0256755f9d5b9a5044a9cc315abe84a7"));
}

} // namespace
