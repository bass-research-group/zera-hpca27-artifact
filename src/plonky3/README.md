# cpp-Plonky3

This repository contains a C++23 port of the Plonky3 functionality reachable from
<code>Plonky3/keccak-air/examples/prove_baby_bear_sha256.rs</code> and
<code>Plonky3/poseidon2-air/examples/prove_poseidon2_baby_bear_keccak_zk.rs</code>.
It intentionally translates only these concrete BabyBear proving paths rather than
all upstream crate features.

## Translation status

| Area | Status | Proof-path coverage |
| --- | --- | --- |
| <code>p3_field</code> | Complete | Field concepts and helpers, integer construction, scalar packing, powers, batch inversion, two-adic cosets, and degree-four binomial extensions |
| <code>p3_monty_31</code> | Complete | Scalar Montgomery arithmetic, canonical conversion and serialization, parameter contracts, and two-adic support |
| <code>p3_baby_bear</code> | Complete | BabyBear parameters and the quartic <code>Challenge</code> extension with <code>x^4 = 11</code> |
| <code>p3_matrix</code> | Complete | Sequential row-major matrices and views, extension flattening, scalar packing, bit reversal, dot products, and two-adic subgroup/coset interpolation |
| <code>p3_symmetric</code> | Complete | Proof-reachable permutations, padding-free sponges, hash/compression concepts, tagged digests, Merkle caps, and canonical BabyBear serialization to byte and 64-bit streams |
| <code>p3_dft</code> | Complete | Sequential <code>Radix2Bowers</code>, butterflies, scalar/algebra inverse and coset transforms, and low-degree extension |
| <code>p3_air</code> | Complete | AIR/builder concepts and metadata, row windows, arithmetic helpers, symbolic resolution, degree inference, and constraint layout |
| <code>p3_commit</code> | Complete | Two-adic polynomial spaces, MMCS/PCS contracts, extension MMCS adaptation, and periodic-column evaluation |
| <code>p3_sha256</code> | Complete | Portable SHA-256 hashing and the padding-free two-to-one compression primitive |
| <code>p3_challenger</code> | Complete | SHA-256 hash transcript, canonical BabyBear serialization, base/extension challenge sampling, bits, and sequential grinding |
| <code>p3_merkle_tree</code> | Complete | Binary Merkle MMCS, mixed-height injection, caps, single/pruned multi-openings, and four-element hiding salts |
| <code>p3_keccak</code> / <code>p3_keccak_air</code> | Complete | Scalar Keccak-f[1600], Keccak-256, and proof-path witness generation, padding rows, and AIR constraints |
| <code>p3_poseidon2</code> / <code>p3_poseidon2_air</code> | Complete | Width-16 BabyBear linear layers, random round constants, scalar/eight-way witnesses, and degree-3 AIR constraints |
| <code>p3_fri</code> / <code>p3_security</code> | Complete | FRI parameters and regime, folding, commit/query proofs, non-hiding PCS, and hiding trace/quotient/random-polynomial commitments |
| <code>p3_uni_stark</code> | Complete | Non-ZK and ZK proving/verification, quotient chunking, optional next-row openings, transcript ordering, shape validation, and PCS integration |
| <code>prove_baby_bear_sha256</code> | Complete | Deterministic SHA-256/Keccak-AIR example with upstream benchmark and small CI modes |
| <code>prove_poseidon2_baby_bear_keccak_zk</code> | Complete | Hiding BabyBear/Poseidon2/Keccak example with the 2^19-permutation release workload and small deterministic CI mode |

“Complete” means the proof-reachable subset selected by this repository is translated and
tested. It does not mean the corresponding upstream Rust crate has been ported in full.

The public headers currently provide:

- generic field concepts and helpers;
- Montgomery-31 arithmetic;
- the BabyBear prime field and its degree-four challenge extension;
- sequential dense matrices, borrowed and owning views, row mappings, bit reversal,
  extension flattening, packing and dot-product helpers, and structured interpolation;
- proof-reachable permutation, sponge, hasher, and compression abstractions, tagged hashes
  and Merkle caps, and canonical scalar-field serialization to byte and 64-bit hashers;
- sequential two-adic DFT, inverse/coset transforms, and low-degree extension;
- AIR and builder contracts, checked row windows, arithmetic helpers, and symbolic constraints;
- two-adic polynomial domains, MMCS and univariate PCS contracts, extension flattening,
  and compact periodic-column LDE tables;
- portable SHA-256, scalar Keccak-f[1600], Keccak-256, and padding-free sponge hashing;
- byte-hash Fiat-Shamir transcripts with canonical BabyBear observation, extension
  challenge sampling, and proof-of-work grinding;
- binary Merkle commitments over one or more matrices, including caps, mixed-height
  injection, pruned queries, and authenticated four-element hiding salts;
- the complete proof-reachable Keccak AIR and width-16, eight-way vectorized Poseidon2
  AIR with random round constants and degree-3 constraints;
- non-hiding and hiding two-adic FRI PCS paths, including randomized traces and
  quotients, a randomization polynomial, shared queries, and strict proof-shape checks;
- non-ZK and ZK uni-STARK proving and verification, including optional next-row
  openings, transcript ordering, quotient chunking, and random-opening validation.

The umbrella headers are:

~~~cpp
#include "p3_baby_bear.hpp"
#include "p3_matrix.hpp"
#include "p3_symmetric.hpp"
#include "p3_dft.hpp"
#include "p3_air.hpp"
#include "p3_commit.hpp"
#include "p3_sha256.hpp"
#include "p3_challenger.hpp"
#include "p3_merkle_tree.hpp"
#include "p3_keccak.hpp"
#include "p3_keccak_air.hpp"
#include "p3_poseidon2.hpp"
#include "p3_poseidon2_air.hpp"
#include "p3_fri.hpp"
#include "p3_security.hpp"
#include "p3_uni_stark.hpp"
~~~

For example:

~~~cpp
#include "p3_baby_bear.hpp"

using p3_baby_bear::BabyBear;
using p3_baby_bear::Challenge;

auto x = BabyBear::from_u32(7);
auto y = Challenge::basis(1); // y^4 = 11
~~~

Build and test with Clang:

~~~sh
make
make test
make BUILD=release
make test-sanitize
~~~

Build and run the translated SHA-256/Keccak-AIR example on one permutation with
lightweight FRI parameters:

~~~sh
make run-example-small
~~~

Build and run the hiding Poseidon2 example on 16 permutations with lightweight FRI
parameters:

~~~sh
make run-poseidon2-zk-small
~~~

Its full release target uses 65,536 AIR rows (524,288 Poseidon2 permutations):

~~~sh
make run-poseidon2-zk-benchmark
~~~

The ZK example accepts <code>--rows</code>, <code>--testing</code>, and
<code>--seed</code>. A fixed seed is useful for reproducible tests, but applications
requiring privacy must inject a cryptographically secure RNG and must not reuse it.

A full scalar reference run completed successfully with a 65,536 × 2,384 trace:
trace generation took 0.745 s, proving 359.508 s, and verification 0.022 s. Timings
are machine-dependent; the trace dimensions and successful verification are the
portable validation results.

Run the exact upstream workload size and benchmark FRI regime:

~~~sh
make BUILD=release run-example-benchmark
~~~

The benchmark target proves 1,365 Keccak-f permutations and is intentionally
resource intensive. To exercise the same benchmark FRI regime at a smaller
size, run for example:

~~~sh
make BUILD=release example
build/release/prove_baby_bear_sha256 --num-hashes 1
~~~

The C++ executable uses a fixed `std::mt19937_64` seed for deterministic witness
inputs. Its byte stream intentionally need not match Rust `SmallRng`: witness
randomness is not part of the proof-system configuration or transcript.

The test dependency is vendored under <code>third_party/catch2</code> for offline builds.
Field serialization uses canonical little-endian values and never exposes object memory
as a protocol representation.
