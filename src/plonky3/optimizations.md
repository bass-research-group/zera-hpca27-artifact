# C++ proof-generation optimizations

This file records each optimization, its targeted module-level effect, and its
effect on the full 65,536-row BabyBear/Poseidon2/Keccak ZK proof workload.

## Baselines

- C++ merge baseline: `f4de389572ff55e7c63356b735003e2d94f93ad9`
- Latest serial Rust baseline: `c838a4cd116d1feb7a9e0d7ac54f5672a97235f4`
- Median wall times before further optimization: C++ 357.01 s, Rust 39.21 s

## 1. Precomputed-denominator, compressed PCS opening reduction

Date: 2026-07-23

### Change

Reworked `p3_fri::TwoAdicFriPcs::open` to precompute the bit-reversed coset and
one batch of inverse denominators per unique opening point. Each matrix is now
compressed across its columns once using powers of the batching challenge.
Opening claims are compressed identically, after which reduction is a single
linear pass over rows using the cached denominators.

Specifically, this removes a two-adic exponentiation and an extension-field
division from the old row-by-column inner loop. The same cached denominators
also provide adjusted barycentric weights for opening-value interpolation, so
the new path avoids repeated batch inversions, prefix copies, and materialized
bit reversals.

This matches Rust's high-level opening architecture while retaining C++'s
scalar field representation for now.

### Measured result

| Scope | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| PCS opening, 4,096-row profile | 16.5047 s | 0.4003 s | **41.23x** |
| Proof generation, 4,096 rows | 20.8447 s | 4.8183 s | **4.33x** |
| Full proof wall time, 65,536 rows | 357.01 s | 78.98 s median | **4.52x** |

The full-workload measured range was 78.44--79.07 s after one warm-up. The
latest serial Rust median remains 39.21 s, leaving C++ 2.01x slower. The 1.5x
target therefore requires a C++ wall time no greater than 58.82 s on this host.

### Validation

- All 119 C++ test cases passed (81,154 assertions).
- One full-size warm-up and three measured full-size proofs all verified.
- Median optimized full-proof generation time was 78.1986 s; median external
  wall time, including trace generation and verification, was 78.98 s.

## 2. Two-lane SSE2 Keccak for Merkle leaf hashing

Date: 2026-07-23

### Change

Added a two-lane packed Keccak-f state and an explicit SSE2 implementation,
matching the instruction set and Keccak packing width used by the latest serial
Rust baseline on x86-64. The padding-free sponge and serializing hasher now
accept equal-length batches, and Merkle construction hashes pairs of leaf rows
in lockstep. Hashers without batch support continue to use the scalar path.

The Merkle row collector now reads dense row spans directly, and serialization
buffers reserve their final size up front. These changes remove temporary row
allocations and repeated vector growth from the leaf loop. Internal-node
compression remains scalar because wide leaf hashing dominates this workload.

### Measured result

| Scope | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| MMCS commit, 4,096-row profile | 1.5899 s | 0.8726 s | **1.82x** |
| Full trace commitment | 43.0793 s | 31.1338 s | **1.38x** |
| Full proof wall time | 78.98 s | 66.43 s median | **1.19x** |

The full-workload measured range was 66.33--66.50 s after one warm-up. This is
5.37x faster than the original 357.01 s C++ baseline. Latest serial Rust remains
at 39.21 s, so C++ is now 1.69x slower and still above the 1.5x target.

### Validation

- All 119 C++ test cases passed (81,154 assertions).
- Existing Merkle, Keccak, FRI, and end-to-end proof tests exercise scalar and
  batched hashing compatibility.
- One full-size warm-up and three measured full-size proofs all verified.

## 3. Decomposed-alpha base-constraint folding

Date: 2026-07-23

### Change

Replaced the quotient prover's per-constraint extension-field Horner fold with
Rust's split base/extension architecture. The AIR's symbolic constraint layout
is computed once, powers of the batching challenge are precomputed in emission
order, and powers for base-field constraints are decomposed into their four
BabyBear basis coefficients. Each row now evaluates the AIR into reused base
and extension buffers, folds base constraints with four base-field dot
products, and reserves extension-field multiplication for actual extension
constraints.

For the vectorized Poseidon2 AIR, all 2,256 constraints are base-field
constraints. This removes an extension-field multiplication from every
constraint emission while preserving mixed base/extension ordering for generic
AIRs.

### Measured result

| Scope | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Quotient evaluation, 4,096-row profile | 1.2454 s | 0.4260 s | **2.92x** |
| Proof generation, 4,096 rows | 4.0240 s | 3.2098 s | **1.25x** |
| Full quotient evaluation, 65,536 rows | 19.9272 s | 6.8189 s median | **2.92x** |
| Full proof wall time | 66.43 s | 53.24 s median | **1.25x** |

The full-workload measured range was 53.22--53.26 s after one warm-up. This is
6.71x faster than the original 357.01 s C++ baseline. Against the latest
serial Rust median of 39.21 s, optimized C++ is now 1.36x slower, satisfying
the target of no more than 1.5x Rust serial time (58.82 s).

### Validation

- All 120 C++ test cases passed (81,155 assertions).
- The focused regression test checks that interleaved base and extension
  constraints retain the original Horner-fold emission order.
- One full-size warm-up and three measured full-size proofs all verified.

## 4. Four-lane AVX2 Keccak and direct packed serialization

Date: 2026-07-25

### Change

Widened Merkle leaf hashing from two SSE2 lanes to four AVX2 lanes on AVX2
builds, with runtime dispatch and a scalar four-lane fallback in the permutation.
The rho/pi rotations use compile-time immediate shifts. The serializing hasher
now feeds one-u64 field encodings directly into the packed sponge instead of
allocating one serialized word vector per lane, and dense single-matrix rows
are passed to the hasher as spans. Non-AVX2 builds retain the two-lane path.

The release benchmark now uses `-march=native`, allowing Clang to use the same
host SIMD ISA in field/DFT loops as well as the explicit AVX2 Keccak path. This
is still one OS thread; all full runs reported 99% CPU utilization.

### Validation

A focused test compares a four-lane packed permutation against four independent
scalar Keccak-f permutations. The existing Merkle and end-to-end proof tests
also cover packed leaf hashing.

## 5. Zero-copy hiding salts and in-place LDE bit reversal

Date: 2026-07-25

### Change

Added an owning horizontal matrix pair and changed the hiding MMCS to retain
the original LDE beside a narrow salt matrix. Previously C++ copied every LDE
element into a second, salt-appended dense matrix; Rust already uses a
horizontal matrix view for this purpose. Merkle row collection recursively
streams both halves in the same `row || salt` order, so commitment and opening
semantics are unchanged.

Dense LDEs are now bit-reversed in place and moved into the MMCS. The previous
path allocated another dense matrix and copied rows in bit-reversed order. On
the full trace commitment, measured bit reversal fell from 2.7023 s to a
0.2425 s median.

Together with the borrowed evaluation view below, peak C++ RSS fell from the
intermediate 14.03 GiB measurement to 7.00 GiB.

## 6. Borrowed quotient-domain evaluation views

Date: 2026-07-25

### Change

Added row-slice support to bit-reversed views plus a horizontally truncated
view. When the quotient domain is the generator-coset prefix of the committed
LDE, `TwoAdicFriPcs::get_evaluations_on_domain` now returns a borrowed
bit-reversed prefix and the hiding wrapper hides random columns through a view.
This matches the borrowed Rust `RowMajorMatrixCow` path.

The old C++ path copied and reordered the full trace LDE and then copied it
again to remove random columns. On the 65,536-row workload, this stage fell
from 7.3310 s to approximately 1 microsecond. Shifted-domain fallbacks remain
owned and are tested for the same logical row order.

### Final measured result

One warm-up and three measured full-size C++ runs produced external wall times
of 37.34 s, 37.36 s, and 37.28 s: a **37.34 s median** and 37.28--37.36 s
range. Median internally reported proving time was 36.613 s. All runs verified
and used 99% CPU.

A contemporaneous rebuild of serial Rust at
`c838a4cd116d1feb7a9e0d7ac54f5672a97235f4`, with parallel features disabled
and `RAYON_NUM_THREADS=1`, produced 39.21 s, 39.25 s, and 39.13 s: a
**39.21 s median**. C++ is therefore **1.05x faster** overall (4.8% lower wall
time). It is 1.43x faster than the prior 53.24 s optimized C++ result and
9.56x faster than the original 357.01 s C++ baseline.

### Validation

- All 121 C++ test cases passed (81,255 assertions).
- One full-size warm-up and three measured C++ proofs all verified.
- One full-size warm-up and three measured serial Rust proofs completed; the
  Rust example verifier succeeded in every run.
- C++ and Rust both reported 99% CPU on every full run, confirming serial
  execution.
