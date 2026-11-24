#pragma once
#include <cstddef>

struct TranscriptHandle;

void icicle_init_backend_once();

TranscriptHandle* transcript_create(
    const void* claim_bytes, int nof_rounds, int poly_degree);

void transcript_get_alpha(
    TranscriptHandle* h, const void* round_poly_bytes,
    int poly_size, void* out_alpha);

void transcript_destroy(TranscriptHandle* h);
