#define FIELD_ID BN254

#include "icicle/hash/blake3.h"
#include "icicle/sumcheck/sumcheck.h"
#include "icicle/sumcheck/sumcheck_transcript.h"
#include "icicle/curves/params/bn254.h"
#include "cuda_transcript.h"
#include <cstring>

using namespace icicle;
using scalar_t = bn254::scalar_t;

struct TranscriptHandle {
    SumcheckTranscript<scalar_t>* transcript;
    SumcheckProof<scalar_t>* proof;
    int current_round;
};

void icicle_init_backend_once() {
    icicle_load_backend_from_env_or_default();
}

TranscriptHandle* transcript_create(
    const void* claim_bytes, int nof_rounds, int poly_degree)
{
    scalar_t claim;
    std::memcpy(&claim, claim_bytes, sizeof(scalar_t));

    Hash hasher = Blake3::create();
    SumcheckTranscriptConfig<scalar_t> config(
        hasher, "ingonyama", "poly_label", "icicle",
        scalar_t::from(18), true);

    auto* h = new TranscriptHandle();
    h->transcript = new SumcheckTranscript<scalar_t>(
        claim, nof_rounds, poly_degree, std::move(config));
    h->proof = new SumcheckProof<scalar_t>();
    h->proof->init(nof_rounds, poly_degree);
    h->current_round = 0;
    return h;
}

void transcript_get_alpha(
    TranscriptHandle* h, const void* round_poly_bytes,
    int poly_size, void* out_alpha)
{
    auto& rp = h->proof->get_round_polynomial(h->current_round);
    std::memcpy(rp.data(), round_poly_bytes, poly_size * sizeof(scalar_t));
    scalar_t alpha = h->transcript->get_alpha(rp);
    std::memcpy(out_alpha, &alpha, sizeof(scalar_t));
    h->current_round++;
}

void transcript_destroy(TranscriptHandle* h) {
    delete h->transcript;
    delete h->proof;
    delete h;
}
