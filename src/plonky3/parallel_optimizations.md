# OpenCilk parallelization notes

## Scope and result

These changes optimize the C++ path reachable from
`examples/prove_baby_bear_sha256.cpp`. They retain the translated C++
interfaces and proof format, use OpenCilk for coarse parallelism, and add
dependency-free native acceleration with scalar fallbacks. No OpenSSL or other
cryptographic library is linked.

On the benchmark machine, the final 20-worker C++ run is about 13% faster than
the matching 20-thread Rust run end to end:

| Implementation | Threads/workers | Trace | Prove | Verify | Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| C++ before this work | 1 | 159.9 ms | 6.755 s | 37.7 ms | 6.95 s |
| C++ portable-scalar milestone | 1 | 92.5 ms | 4.996 s | 34.3 ms | 5.11 s |
| C++ final | 1 | 90.3 ms | 2.159 s | 31.0 ms | 2.28 s |
| C++ final | 20 | 16.6 ms | 355.2 ms | 33.0 ms | 0.40 s |
| Rust/Rayon | 20 | 12.1 ms representative | 440 ms representative | 15.9 ms representative | 0.46 s |

C++ figures are medians of warmed runs: five runs at 20 workers and three runs
at one worker. Rust wall time is the median of five matching runs; its phase
figures come from a representative tracing run. The final C++ prover is about
19% faster than the representative Rust prover phase and 13% faster end to
end. OpenCilk gives the final C++ prover a 6.08x speedup from one to 20 workers
and a 5.70x end-to-end speedup. Relative to the original C++ binary, proving
improved by about 19.0x and wall time by about 17.4x. Peak RSS is approximately
714 MB.

## Benchmark setup

- Date: 2026-07-25
- CPU: Intel Core Ultra 7 265F, 20 physical cores, AVX2 and Intel SHA extensions
- C++ base revision: `251a73977ad9544d3147e786233771ec2c68ff5e`
- Rust revision: `c838a4cd116d1feb7a9e0d7ac54f5672a97235f4`
- OpenCilk compiler: Clang 19.1.7, OpenCilk revision
  `b644df12986682b8dda843542a65839916798245`
- Rust toolchain: rustc/cargo 1.95.0
- C++ release flags: `-O3 -DNDEBUG -march=native -fopencilk`
- Rust build:

  ```sh
  cargo +1.95 build --release -p p3-keccak-air \
    --features parallel --example prove_baby_bear_sha256
  ```

- C++ build:

  ```sh
  make -B BUILD=release example
  ```

- Timed commands:

  ```sh
  CILK_NWORKERS=20 /usr/bin/time -f \
    'wall=%e user=%U sys=%S cpu=%P rss=%MKB' \
    build/release/prove_baby_bear_sha256

  RAYON_NUM_THREADS=20 RUST_LOG=error /usr/bin/time -f \
    'wall=%e user=%U sys=%S cpu=%P rss=%MKB' \
    ../Plonky3/target/release/examples/prove_baby_bear_sha256
  ```

The five final C++ 20-worker proof measurements were 355.2, 359.9, 356.9,
353.1, and 352.5 ms; wall time was 0.40, 0.41, 0.40, 0.40, and 0.40 seconds.
Five matching Rust runs were all 0.46 seconds. A representative C++ run used
about 14.3 cores and 714,496 KB peak RSS according to `/usr/bin/time`.

## Implemented optimizations

### Build and tooling

- Added `-fopencilk` to compilation and linking.
- Added reproducible `test-cilksan` and `analyze-cilkscale` targets.
- Added optional Cilkscale library probes around trace generation, proving,
  and verification in the SHA-256 example.

### Keccak trace generation

- Replaced the independent permutation loop with `cilk_for`. Each task owns a
  disjoint 24-row trace block.
- Reserved the future LDE capacity during trace allocation so the trace can be
  moved into the commitment without a later reallocation.
- Avoided zeroing all 86 million field elements before generation. The
  generator now explicitly initializes the step flags and export flag, writes
  every other column, and uses a scoped overwrite construction mode for the
  backing matrix vector.
- Trace generation dropped from 159.9 ms originally, and 126 ms after reserve
  alone, to a 15.9 ms median.

### DFT and LDE

- Reworked Bowers/DIT transforms into the same cache-local two-half network
  used by Rust's `Radix2DitParallel`:
  - independent first-half row chunks run in parallel;
  - the matrix is row-bit-reversed;
  - independent second-half chunks run in parallel.
- Added a parallel inverse DIT that produces normalized bit-reversed
  coefficients. The `1 / height` scale is fused into its first second-half
  butterfly, removing a full matrix pass.
- Added a PCS-specific coset LDE that directly produces the bit-reversed
  physical layout required by FRI, avoiding a global padded transform and a
  later global row reversal.
- Split the enlarged domain into base-height cosets and transforms the cosets
  concurrently.
- Constructed the additional coset out of place. Its first butterfly layer is
  computed directly from the original coefficients rather than copying the
  entire coefficient matrix first.
- Added scoped `resize_for_overwrite` matrix storage. BabyBear objects still
  have their ordinary zero-valued default constructor; overwrite mode uses a
  separate constructor that starts object lifetime without initializing the
  raw word. Every such element is assigned by the trace generator or first DIT
  layer before any read. Ordinary matrix allocations retain their prior zero
  semantics.

For the large trace commitment, the final LDE profile is approximately:

| LDE subphase | Final C++ |
| --- | ---: |
| Inverse DIT and fused scale | 69.9 ms |
| Output expansion plus useful first layer | 15.8 ms |
| Remaining forward coset layers | 115.5 ms |
| Total | 201.2 ms |

Rust's representative LDE was about 188 ms. Before the final out-of-place and
overwrite changes, C++ LDE took about 416 ms; the initial translated LDE was
over 1.2 seconds.

### Merkle tree and SHA-256

- Parallelized leaf hashing and every independent compression group in a
  Merkle layer. Layer boundaries remain synchronization points. These are the
  main parallel callers of SHA-256 on the selected proof path.
- Added a direct single-matrix row-slice path, avoiding temporary row vectors.
- Added SIMD batch hashing where the hasher provides it and a recursive Cilk
  fallback for scalar row hashes.
- Flattened fixed compression inputs into contiguous byte spans.
- Retained the self-contained scalar SHA-256 compression function as the
  portable fallback. It is the implementation introduced with the original C++
  translation, follows the standard SHA-256 schedule and round function, and is
  not copied from the Rust `sha2` crate.
- Added an internal Intel SHA-extension backend selected at compile time by
  `-march=native`. It batches full blocks while keeping the hash state in SIMD
  registers. Other targets continue to compile the scalar fallback.
- Specialized the common 64-byte Merkle inner-node message so its data and
  padding blocks are compressed in one backend call.
- Kept SHA-256 self-contained. The final executable has no OpenSSL or other
  external cryptographic-library dependency, as confirmed with `ldd`.

Trace MMCS construction fell from about 2.64 seconds before parallel leaf
hashing to 78 ms with the scalar portable implementation and 18.5 ms in the
final dependency-free profile. Rust representative MMCS time was about 30 ms.
The internal SHA-extension path alone reduced median proving time from 529.9 to
465.0 ms and wall time from 0.58 to 0.51 seconds.

### Quotient evaluation and PCS opening

- Evaluated AIR constraints in coarse Cilk tasks with private reusable
  constraint buffers, mirroring the Rayon worker-local scratch strategy.
- Closed a major Rust/C++ architecture gap by adding an eight-lane AVX2
  BabyBear field implementation, including Montgomery add, subtract, multiply,
  divide, and quartic extension support. Non-AVX2 targets retain scalar
  `NoPacking`.
- Evaluated eight quotient rows together in packed base and extension fields.
- Cached each current and next trace row once per SIMD group. Previously every
  column and lane called `RowIndexMappedView::at`, repeatedly recomputing the
  same bit-reversal mapping; this was the largest remaining quotient overhead.
- Closed a second Rust/C++ gap in PCS opening: the C++ code previously passed
  `NoPacking<Challenge>` to a function named `rowwise_packed_dot_product`. The
  final path horizontally packs eight matrix columns, accumulates four packed
  extension coefficients, and reduces lanes only once per output row.
- Precomputed packed alpha powers once for all PCS matrices and replaced a
  linear alpha-power loop with exponentiation for each matrix-width offset.
- Parallelized interpolation weights, FRI reductions, matrix scaling,
  bit-reversal swaps, and zero-pad copies where those operations are large on
  the selected path. Coarse partial reductions use deterministic serial
  combines rather than shared accumulators.

Quotient constraint evaluation dropped from about 1.57 seconds originally, to
120 ms after coarse OpenCilk parallelism, and to 34.7 ms in the final profile.
PCS opening dropped from about 766 ms originally, to 95 ms after parallelism,
and to 64.4 ms after packed horizontal reduction and SHA improvements.

### Avoided ownership copies

The initial trace commitment used an initializer-list expression that copied
the 32768 x 2633 trace and discarded its reserved LDE capacity. It now builds
the evaluation vector explicitly and moves the matrix. Together with direct
LDE output construction, this reduced peak memory from about 1.35 GB to about
715 MB.

## Portability and GPU implications

The final SHA implementation has two compile-time backends in one header: a
standard scalar fallback and an Intel SHA-extension backend. There is no
dynamic dispatch and no library ABI at the call boundary. This keeps host-side
builds portable while allowing native CPU acceleration.

The Merkle commitment builder supplies most parallel SHA work: independent
leaf hashes and independent nodes within each tree layer execute concurrently.
The transcript challenger also uses SHA-256, but its absorb and sample sequence
is protocol-dependent and remains serial. SHA compression itself does not
spawn OpenCilk work.

For a CUDA port, neither CPU backend can be called directly from device code:
the Intel intrinsics are host-only, while the scalar code uses ordinary C++
types and functions that are not currently annotated `__device__`. The SHA
round structure and constants are self-contained, however, so they can be
ported to a CUDA device function without an OpenSSL boundary. Unrelated field,
DFT, quotient, and PCS kernels are independent of the SHA backend.

## Experiments not retained

- Parallel trace generation alone improved 160 ms to about 141 ms, but proof
  execution remained serial and dominated total time.
- A first generic parallel Bowers transform improved LDE from about 1.28 s to
  0.81 s, but lacked the cache-local Rayon decomposition.
- Creating coset blocks separately and appending them increased distribution
  and forward-transform time due to extra allocations and copies.
- Pre-sizing a second block and parallel-copying coefficients was slower than
  a normal vector copy.
- Running the two coset transforms sequentially was slightly slower than
  allowing their nested Cilk tasks to execute concurrently.
- An OpenSSL hybrid using SHA-NI only for contiguous messages of at least 256
  bytes reduced the 20-worker median prover time from 529.9 to 492.7 ms, a
  7.6% speedup, and wall time from 0.58 to 0.54 seconds, a 7.4% speedup when
  measured as old time divided by new time. It was removed to avoid the
  external dependency. The retained internal SHA-extension backend is faster
  than that hybrid and keeps the scalar portable fallback. Sending short
  64-byte Merkle messages through the OpenSSL API was slower than local code.
- Baked coset twiddle decomposition before the cache-local DIT produced only a
  small improvement by itself.

## Correctness and parallel-safety validation

Release tests with `-O3 -march=native`:

```text
All tests passed (129257 assertions in 122 test cases)
```

The added release-only AVX2 test performs 48,000 lane-by-lane comparisons of
packed and scalar field operations. The SHA suite includes independent vectors
at the 55, 56, 63, 64, and 65-byte padding boundaries, directly covering the
specialized Merkle-message path.

AddressSanitizer and UndefinedBehaviorSanitizer:

```sh
make test-sanitize
```

The full scalar-fallback 121-test suite passed under ASan/UBSan. A
sanitizer-built end-to-end proof with `--num-hashes 1 --testing` also verified
successfully. The sanitizer configuration intentionally omits `-march=native`;
the native SIMD path is covered by the release suite.

Cilksan:

```sh
make test-cilksan
```

The instrumented end-to-end proof reports:

```text
Cilksan detected 0 distinct races.
Cilksan suppressed 0 duplicate race reports.
```

During development all project test translation units were also compiled with
Cilksan. The combined Catch2 runner cannot be used as the stable target because
instrumenting its debug trap produces an unresolved `__csan_llvm_debugtrap`,
and mixing an uninstrumented runner with instrumented tests triggers a Cilksan
runtime bookkeeping assertion. The standalone proof avoids this third-party
runner limitation and directly exercises the requested path.

A release diagnostic build with `-Rpass-analysis=loop-spawning` produced no
failed-loop-spawning remarks for the example, confirming that the production
loops are transformed at `-O3`.

## Cilkscale

The Cilkscale build uses the library API with region probes around trace
generation, proving, and verification. The full benchmark was measured with:

```sh
make -B BUILD=cilkscale \
  CXXFLAGS_cilkscale="-O3 -g -DNDEBUG -march=native \
    -fcilktool=cilkscale -DP3_CILKSCALE" \
  LDFLAGS="-fcilktool=cilkscale" example
CILK_NWORKERS=1 build/cilkscale/prove_baby_bear_sha256
```

For the full 1,365-hash benchmark, the region probes reported:

| Region | Work | Span | Parallelism | Burdened parallelism |
| --- | ---: | ---: | ---: | ---: |
| Trace | 0.0920 s | 0.0140 s | 6.55 | 6.54 |
| Prove | 2.1642 s | 0.2493 s | 8.68 | 8.56 |
| Verify | 0.0317 s | 0.0317 s | 1.00 | 1.00 |
| Whole program | 2.2878 s | 0.2950 s | 7.75 | 7.66 |

The measured 6.08x prover speedup is consistent with the 8.56 burdened
parallelism estimate. Remaining span is chiefly memory bandwidth and cache
behavior in the DFT, sequential transcript-dependent protocol steps, and
verification.


## Poseidon2 BabyBear Keccak ZK example

### Scope and result

The same optimization pass was applied to
`examples/prove_poseidon2_baby_bear_keccak_zk.cpp`, using the exact full
workload from the Rust `p3-poseidon2-air` example: 524,288 Poseidon2
permutations, a 65,536 x 2,384 trace, hiding commitments, and benchmark FRI
parameters.

On the benchmark machine, the final 20-worker C++ wall-time median is 4.08
seconds, versus 4.30 seconds for Rust with 20 Rayon threads. The C++ path is
therefore about 5.4% faster end to end (Rust time divided by C++ time is
1.054x). It is also 1.49x as fast as the initial 6.09-second C++ baseline.

| Implementation | Workers/threads | Trace | Prove | Verify | Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| C++ before Poseidon2 work | 20 | 884.7 ms | 5.166 s | 26.3 ms | 6.09 s |
| C++ final | 20 | 54.0 ms | 3.980 s | 25.8 ms | 4.08 s |
| Rust/Rayon | 20 | 37.9 ms representative | 4.14 s representative | 9.5 ms representative | 4.30 s |

The final figures are medians of five interleaved C++ and Rust runs. C++ wall
times were 4.05, 4.08, 4.05, 4.09, and 4.45 seconds. Rust wall times were
4.25, 4.30, 4.30, 4.99, and 5.03 seconds; the last two pairs experienced the
same system-wide slowdown, so interleaving preserves a fair comparison. Peak
RSS was about 5.55 GB for C++ and 5.33 GB for Rust.

Build and measurement commands:

```sh
make -B BUILD=release poseidon2-zk-example
CILK_NWORKERS=20 /usr/bin/time -f \
  "wall=%e user=%U sys=%S cpu=%P rss=%MKB" \
  build/release/prove_poseidon2_baby_bear_keccak_zk \
  --rows 65536 --seed 1

cargo +1.95 build --release -p p3-poseidon2-air \
  --features parallel \
  --example prove_poseidon2_baby_bear_keccak_zk
RAYON_NUM_THREADS=20 RUST_LOG=error /usr/bin/time -f \
  "wall=%e user=%U sys=%S cpu=%P rss=%MKB" \
  ../Plonky3/target/release/examples/prove_poseidon2_baby_bear_keccak_zk
```

### Poseidon2 trace generation

- Added an eight-lane AVX2 trace generator that evaluates eight independent
  Poseidon2 permutations together and scatters the packed state directly into
  the final scalar trace layout.
- Parallelized packed trace rows with OpenCilk.
- Allocated the matrix with overwrite construction instead of zeroing roughly
  156 million field elements that the generator immediately replaces.

Trace generation fell from an 884.7 ms median to 54.0 ms. The scalar fallback
remains available when the field packing width does not match the eight-lane
trace layout.

### Hiding allocation and randomization

- Constructed the widened hiding matrix directly in `MatrixVector` storage,
  eliminating a roughly 1.25 GB allocator-conversion copy.
- Copied visible rows in parallel into their final interleaved positions.
- Replaced `std::mt19937_64` in this explicitly deterministic example with a
  self-contained xoshiro256++ generator, the same class of fast,
  non-cryptographic generator selected by the Rust example.
- Added an opt-in `fork()` path to `HidingFriPcs`. A generator that explicitly
  supplies this operation creates one independent stream per row, allowing
  random row construction to run in parallel and deterministically. Generic
  RNGs without this operation retain the original serial sampling order. This
  does not silently parallelize or weaken a production secure RNG.

The warning that this example RNG is not suitable for production hiding is
retained in source and in program output.

### Packed DFT

- Added unaligned packed BabyBear loads and stores implemented with `memcpy`,
  avoiding alignment and aliasing assumptions while compiling to native SIMD
  memory operations.
- Applied packed DIF, DIT, and twiddle-free butterflies to matrix rows.
- Unrolled DIT packed multiplication four ways to expose independent
  Montgomery multiplication chains, following the Rust implementation.
- Applied the same packed, unrolled butterfly to the out-of-place first coset
  layer so expansion writes useful transformed data rather than copying it.

For the large trace commitment, the final representative LDE profile was
about 0.35 seconds for the inverse transform, 0.62 seconds for expansion and
the three out-of-place first layers, and 1.31 seconds for the remaining
forward coset layers. Total LDE time was about 2.28 seconds.

### Dependencies and validation

No OpenSSL or other external cryptographic dependency was introduced. `ldd`
shows only the OpenCilk runtime and standard C/C++ runtime libraries. Keccak
continues to use the dependency-free four-lane AVX2 implementation with its
portable fallback.

The complete native release suite passed:

```text
All tests passed (129257 assertions in 122 test cases)
```

The scalar-fallback ASan/UBSan suite passed 81,255 assertions in 121 test
cases, and a correctly instrumented end-to-end Poseidon2 proof with
`--rows 16 --testing` verified successfully with no sanitizer report. The
repository supported Cilksan proof target also reported zero races after the
shared DFT changes.

Directly instrumenting the much larger Poseidon2 example translation unit is
currently blocked by an assertion in this OpenCilk 19.1.7 Cilksan compiler
pass at O0, O1, and O2 (`L.isLoopSimplifyForm()` at O1/O2). This is a toolchain
compile-time failure rather than a reported race. The new hiding loop assigns
one RNG object and two disjoint output rows per iteration, and its completion
is synchronized by `cilk_for` before either vector is destroyed or consumed.
