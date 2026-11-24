#pragma once

// Zeknox HashPoseidonBN128: pack 12 Goldilocks u64s into 4 BN254 limbs,
// Poseidon t=5, squeeze 4 u64s. Same permute_fn as native/poseidon/poseidon_bn128.cu.

#include "types/int_types.h"
#include "utils/cuda_utils.cuh"
#include "poseidon/element_bn128.cuh"
#include "poseidon/poseidon_bn128_constants.h"

#define NROUNDSF 8
static CONST u32 NROUNDSP[16] = {56, 57, 56, 60, 60, 63, 64, 63,
                                 60, 66, 60, 65, 70, 60, 64, 68};

static constexpr u64 POSEIDON_BN128_GL = 0xFFFFFFFF00000001ull;
static constexpr int HASH_SIZE_U64_BN128 = 4;

DEVICE INLINE static void pbn128_exp5(FFE *a) { a->Exp5(); }

DEVICE INLINE static void pbn128_exp5state(FFE *state, u32 size) {
    for (u32 i = 0; i < size; i++)
        pbn128_exp5(&state[i]);
}

DEVICE INLINE static void pbn128_ark(FFE *state, u32 size, const u64 c[100][4],
                                     u32 it) {
    for (u32 i = 0; i < size; i++) {
        FFE cc = FFE(c[it + i]);
        state[i].Add(state[i], cc);
    }
}

DEVICE INLINE static void pbn128_mix(FFE *state, u32 size, u32 t,
                                     const u64 m[5][5][4], FFE *newState) {
    FFE mul;
    for (u32 i = 0; i < size; i++) {
        newState[i].SetUint64(0);
        for (u32 j = 0; j < size; j++) {
            FFE mm = FFE(m[j][i]);
            mul.Mul(mm, state[j]);
            newState[i].Add(newState[i], mul);
        }
    }
    for (u32 i = 0; i < size; i++)
        state[i] = newState[i];
}

DEVICE INLINE static void pbn128_permute_fn(u64 *in, u64 *out) {
    FFE inp[4];
    for (u32 i = 0; i < 4; i++) {
        inp[i].z[0] = in[i * 3 + 2];
        inp[i].z[1] = in[i * 3 + 1];
        inp[i].z[2] = in[i * 3 + 0];
        inp[i].z[3] = 0;
        inp[i].ToMont();
    }

    const u32 t = 5;
    u32 nRoundsF = NROUNDSF;
    u32 nRoundsP = NROUNDSP[t - 2];

    FFE state[5];
    state[1] = inp[0];
    state[2] = inp[1];
    state[3] = inp[2];
    state[4] = inp[3];
    pbn128_ark(state, t, C, 0);

    FFE newState[5];
    for (u32 i = 0; i < nRoundsF / 2 - 1; i++) {
        pbn128_exp5state(state, t);
        pbn128_ark(state, t, C, (i + 1) * t);
        pbn128_mix(state, t, t, M, newState);
    }

    pbn128_exp5state(state, t);
    pbn128_ark(state, t, C, (nRoundsF / 2) * t);
    pbn128_mix(state, t, t, P, newState);

    for (u32 i = 0; i < nRoundsP; i++) {
        pbn128_exp5(&state[0]);
        state[0].Add(state[0], C[(nRoundsF / 2 + 1) * t + i]);

        FFE mul;
        FFE newState0;
        mul.SetZero();
        newState0.SetZero();
        for (u32 j = 0; j < t; j++) {
            mul.Mul(S[(t * 2 - 1) * i + j], state[j]);
            newState0.Add(newState0, mul);
        }
        for (u32 k = 1; k < t; k++) {
            mul.SetZero();
            mul.Mul(state[0], S[(t * 2 - 1) * i + t + k - 1]);
            state[k].Add(state[k], mul);
        }
        state[0] = newState0;
    }

    for (u32 i = 0; i < nRoundsF / 2 - 1; i++) {
        pbn128_exp5state(state, t);
        pbn128_ark(state, t, C, (nRoundsF / 2 + 1) * t + nRoundsP + i * t);
        pbn128_mix(state, t, t, M, newState);
    }
    pbn128_exp5state(state, t);
    pbn128_mix(state, t, t, M, newState);

    for (u32 i = 0; i < 4; i++) {
        state[i].FromMont();
        out[i * 3] = state[i].z[2];
        out[i * 3 + 1] = state[i].z[1];
        out[i * 3 + 2] = state[i].z[0];
    }
}

DEVICE INLINE static void poseidon_bn128_hash_one(const u64 *input, u64 n,
                                                  u64 *digest) {
    u32 i = 0;
    for (; i < n && i < HASH_SIZE_U64_BN128; i++)
        digest[i] = input[i];
    for (; i < HASH_SIZE_U64_BN128; i++)
        digest[i] = 0;
}

DEVICE INLINE static void poseidon_bn128_hash_two(const u64 *left,
                                                  const u64 *right, u64 *digest) {
    u64 st[12] = {};
    for (int i = 0; i < 4; i++) {
        st[i] = left[i];
        st[4 + i] = right[i];
    }
    u64 out[12];
    pbn128_permute_fn(st, out);
    for (int i = 0; i < 12; i++) {
        if (out[i] >= POSEIDON_BN128_GL)
            out[i] -= POSEIDON_BN128_GL;
    }
    for (int i = 0; i < 4; i++)
        digest[i] = out[i];
}
