#include "transcript.hpp"
#include "proof_profile.hpp"

#include <stdexcept>

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>
#include <fmt/ranges.h>

// Useful for debugging nondeterminism-related bugs
// #define LOG_MESSAGE_HASHES

#ifdef LOG_MESSAGE_HASHES
#include <spdlog/spdlog.h>
#include <xxhash.h>
#endif

#include "timer.hpp"

// TODO: Reduce size of proof via compression

// Disable lints about reinterpret_cast, because we are interfacing with C code
// NOLINTBEGIN(*-reinterpret-cast)

ProverTranscript::ProverTranscript(std::string_view label) : _mctx{} {
    merlin_transcript_init(
        &_mctx, reinterpret_cast<const uint8_t *>(label.data()), label.size());
}

void ProverTranscript::send_commit(std::string label,
                                   std::vector<uint8_t> message) {
    ProofProfileRegion profile{"cpu:transcript_commit"};
#ifdef LOG_MESSAGE_HASHES
    const XXH64_hash_t hash = XXH3_64bits(message.data(), message.size());
    spdlog::debug("commited hash {:#x} with label {}", hash, label);
#endif

    merlin_transcript_commit_bytes(
        &_mctx, reinterpret_cast<const uint8_t *>(label.data()), label.size(),
        message.data(), message.size());
    _messages.emplace_back(MessageType::Commit, std::move(label),
                           std::move(message));
}

auto ProverTranscript::recv_challenge(std::string label, size_t size)
    -> std::span<const uint8_t> {
    ProofProfileRegion profile{"cpu:transcript_challenge"};
    std::vector<uint8_t> buffer(size);
    merlin_transcript_challenge_bytes(
        &_mctx, reinterpret_cast<const uint8_t *>(label.data()), label.size(),
        buffer.data(), buffer.size());
    _messages.emplace_back(MessageType::Challenge, std::move(label),
                           std::move(buffer));
    return _messages.back().message;
}

auto ProverTranscript::to_binary() const -> std::vector<uint8_t> {
    using namespace nlohmann;
    return json::to_cbor(_messages);
}

VerifierTranscript::VerifierTranscript(std::string_view label,
                                       std::span<const uint8_t> data)
    : _mctx{} {
    using namespace nlohmann;
    merlin_transcript_init(
        &_mctx, reinterpret_cast<const uint8_t *>(label.data()), label.size());
    _messages = json::from_cbor(data).get<std::vector<Message>>();
}

auto VerifierTranscript::recv_commit(std::string label)
    -> std::span<const uint8_t> {
    const auto &msg = next_message();
    if (msg.type != MessageType::Commit || msg.label != label) {
        throw std::runtime_error{
            fmt::format("unexpected message type or label: {} (found {})",
                        label, msg.label)};
    }
    merlin_transcript_commit_bytes(
        &_mctx, reinterpret_cast<const uint8_t *>(label.data()), label.size(),
        msg.message.data(), msg.message.size());
    return {msg.message};
}

auto VerifierTranscript::send_challenge(std::string label, size_t size)
    -> std::span<const uint8_t> {
    const auto &msg = next_message();
    if (msg.type != MessageType::Challenge || msg.label != label ||
        msg.message.size() != size) {
        throw std::runtime_error{
            fmt::format("unexpected message type or label: {} (found {})",
                        label, msg.label)};
    }
    std::vector<uint8_t> expected(size);
    merlin_transcript_challenge_bytes(
        &_mctx, reinterpret_cast<const uint8_t *>(label.data()), label.size(),
        expected.data(), expected.size());
    if (msg.message != expected) {
        throw std::runtime_error("unexpected challenge");
    }
    return {msg.message};
}

auto VerifierTranscript::next_message() -> const Message & {
    if (_cur_idx >= _messages.size()) {
        throw std::runtime_error("no more messages to receive");
    }
    return _messages[_cur_idx++];
}

// NOLINTEND(*-reinterpret-cast)

TEST_CASE("Transcript serializes and deserializes as expected",
          "[transcript]") {
    const std::string label{"test"};

    const auto span_equals = [](const auto &a, const auto &b) {
        return a.size() == b.size() &&
               std::equal(a.begin(), a.end(), b.begin());
    };

    ProverTranscript prover{label};
    {
        prover.send_commit("commit1", {0x01, 0x02, 0x03});
        const auto challenge = prover.recv_challenge("challenge1", 3);
        REQUIRE(challenge.size() == 3);
        prover.send_commit("commit2", std::vector<uint8_t>{challenge.begin(),
                                                           challenge.end()});
    }

    const auto binary = prover.to_binary();

    {
        VerifierTranscript verifier{label, binary};
        const auto commit1 = verifier.recv_commit("commit1");
        REQUIRE(commit1.size() == 3);
        REQUIRE(span_equals(commit1, std::vector<uint8_t>{0x01, 0x02, 0x03}));
        const auto challenge1 = verifier.send_challenge("challenge1", 3);
        REQUIRE(challenge1.size() == 3);
        const auto commit2 = verifier.recv_commit("commit2");
        REQUIRE(span_equals(commit2, challenge1));
    }
}

struct TranscriptTestUtils {
    static auto garble_next_message(VerifierTranscript &v) {
        if (v._cur_idx >= v._messages.size()) {
            throw std::runtime_error("no more messages to garble");
        }
        auto &msg = v._messages[v._cur_idx];
        if (msg.message.empty()) {
            throw std::runtime_error("cannot garble empty message");
        }
        msg.message[0] ^= 0x01;
    }
};

TEST_CASE("Invalid transcript w/ unexpected commit labels", "[transcript]") {
    ProverTranscript prover{"test"};
    prover.send_commit("commit1", {0x01, 0x02, 0x03});

    VerifierTranscript verifier{"test", prover.to_binary()};
    REQUIRE_THROWS(verifier.recv_commit("commit2"));
}

TEST_CASE("Invalid transcript w/ unexpected challenge bytes", "[transcript]") {
    ProverTranscript prover{"test"};
    prover.send_commit("commit1", {0x01, 0x02, 0x03});
    prover.recv_challenge("challenge1", 3);

    VerifierTranscript verifier{"test", prover.to_binary()};
    verifier.recv_commit("commit1");
    TranscriptTestUtils::garble_next_message(verifier);
    REQUIRE_THROWS(verifier.send_challenge("challenge1", 3));
}

TEST_CASE("Invalid transcript w/ unexpected challenge size", "[transcript]") {
    ProverTranscript prover{"test"};
    prover.send_commit("commit1", {0x01, 0x02, 0x03});
    prover.recv_challenge("challenge1", 3);

    VerifierTranscript verifier{"test", prover.to_binary()};
    verifier.recv_commit("commit1");
    REQUIRE_THROWS(verifier.send_challenge("challenge1", 4));
}