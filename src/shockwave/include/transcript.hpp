// A thin wrapper over libmerlin to provide automatic Fiat-Shamir transform.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <merlin.h>
#include <nlohmann/json.hpp>

#include "chacha.hpp"

enum class MessageType { Commit, Challenge };

// NOLINTNEXTLINE
NLOHMANN_JSON_SERIALIZE_ENUM(MessageType,
                             {{MessageType::Commit, "commit"},
                              {MessageType::Challenge, "challenge"}})

/**
 * Represents a single message in the transcript.
 */
struct Message {
    MessageType type;
    std::string label;
    std::vector<uint8_t> message;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Message, type, label, message)

struct ProverTranscript {
    explicit ProverTranscript(std::string_view label);

    /**
     * Commit a message to the transcript. Conceptually, this message is sent to
     * the verifier.
     */
    void send_commit(std::string label, std::vector<uint8_t> message);

    /**
     * Receives a challenge from the verifier based on interactions so far.
     */
    auto recv_challenge(std::string label,
                        size_t size) -> std::span<const uint8_t>;

    /**
     * Seeds an RNG with a challenge from the verifier.
     */
    auto recv_challenge_rng(std::string label) -> ChaCha20 {
        return ChaCha20{recv_challenge(label, ChaCha20::SEED_SIZE_BYTES)};
    }

    /**
     * Serializes the transcript to a binary format.
     */
    auto to_binary() const -> std::vector<uint8_t>;

  private:
    std::vector<Message> _messages;
    merlin_transcript _mctx;
};

struct TranscriptTestUtils;

struct VerifierTranscript {
    explicit VerifierTranscript(std::string_view label,
                                std::span<const uint8_t> data);

    /**
     * Receives a commitment from the prover with an expected label.
     */
    auto recv_commit(std::string label) -> std::span<const uint8_t>;

    /**
     * Sends a challenge to the prover with an expected label and size. The call
     * will reconcile the challenge in the transcript with the one generated
     * on-the-fly with merlin.
     */
    auto send_challenge(std::string label,
                        size_t size) -> std::span<const uint8_t>;

    auto send_challenge_rng(std::string label) -> ChaCha20 {
        return ChaCha20{send_challenge(label, ChaCha20::SEED_SIZE_BYTES)};
    }

    friend TranscriptTestUtils;

  private:
    auto next_message() -> const Message &;

    std::vector<Message> _messages;
    size_t _cur_idx = 0;
    merlin_transcript _mctx;
};

// NOLINTEND(*-reinterpret-cast)