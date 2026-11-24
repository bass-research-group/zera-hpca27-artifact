# Poseidon2 ZK Benchmark Comparison

This benchmark compares the full BabyBear/Poseidon2/Keccak ZK workload:

- 65,536 AIR rows;
- eight Poseidon2 permutations per row;
- 524,288 Poseidon2 permutations total;
- benchmark ZK FRI parameters;
- deterministic seed 1.

## Source revisions

- C++ repository `HEAD`: `abb8c26d4a38acbe1242fffb7224977d91bfd0a0`
- Rust repository `HEAD`: `cba9013860a790af8b6ca76dd2558fb4a2132fb3`

## Results

| Phase | Rust parallel | Rust serial | C++ serial |
| --- | ---: | ---: | ---: |
| Trace generation | 37.2 ms | 536 ms | 744.6 ms |
| Proving | 4.25 s | 38.5 s | 359.51 s |
| Verification | 9.33 ms | 9.66 ms | 21.64 ms |
| Total wall time | **4.32 s** | **39.05 s** | **approximately 360.27 s** |

The total C++ value is the sum of its internally reported phases. The Rust
totals were measured externally with `/usr/bin/time -v`, excluding compilation.

Serial Rust was approximately 9.2 times faster than serial C++ overall and 9.3
times faster during proving. Disabling Rust parallelism made it approximately
9 times slower than parallel Rust.

Additional observations:

- Parallel Rust averaged 1,490% CPU utilization, or approximately 15 cores.
- Serial Rust used 99% CPU, confirming single-core execution.
- Serial Rust retained the existing packed/SIMD field implementation.
- Serial Rust peak resident memory was approximately 5.06 GiB.
- C++ was intentionally scalar and sequential and was observed at approximately
  15 GiB resident memory during the full run.
- Every run completed proof verification successfully.

## Benchmark environment

- CPU: Intel Core Ultra 7 265F
- Logical CPUs: 20
- Threads per core: 1
- C++ compiler: Ubuntu Clang 18.1.3
- Rust compiler: `rustc 1.95.0 (59807616e 2026-04-14)`
- C++ release flags for the final optimized rerun: `-std=c++23 -O3 -DNDEBUG -march=native`
- Rust release profile: optimized, thin LTO, one codegen unit

Compilation time is excluded from every runtime measurement.

## Running the C++ benchmark

From `cpp-Plonky3`:

```sh
make run-poseidon2-zk-benchmark
```

The target builds the release executable and runs:

```sh
build/release/prove_poseidon2_baby_bear_keccak_zk --rows 65536 --seed 1
```

The executable reports trace dimensions and separate trace-generation,
proving, and verification times. To record independent wall-clock and memory
measurements, build first and then run:

```sh
make BUILD=release poseidon2-zk-example
/usr/bin/time -v \
  build/release/prove_poseidon2_baby_bear_keccak_zk \
  --rows 65536 --seed 1
```

## Running parallel Rust

From `Plonky3`, first build the existing example with configurable parallelism
enabled:

```sh
cargo +1.95 build --release \
  -p p3-poseidon2-air \
  --features parallel \
  --example prove_poseidon2_baby_bear_keccak_zk
```

Then time the already-built executable so compilation is excluded:

```sh
/usr/bin/time -v \
  target/release/examples/prove_poseidon2_baby_bear_keccak_zk
```

## Running serial Rust

Build in a separate target directory with the `parallel` feature disabled.
`p3-maybe-rayon` then uses its serial fallback; this does not disable packed or
SIMD field arithmetic:

```sh
cargo +1.95 build --release --no-default-features \
  -p p3-poseidon2-air \
  --example prove_poseidon2_baby_bear_keccak_zk \
  --target-dir target-serial
```

Run with a one-thread Rayon limit as an additional safeguard:

```sh
RAYON_NUM_THREADS=1 /usr/bin/time -v \
  target-serial/release/examples/prove_poseidon2_baby_bear_keccak_zk
```

Confirm that the run reports approximately 100% CPU utilization. The temporary
`target-serial` directory can be removed after recording the result.

## Suggested rerun procedure

1. Record `git rev-parse HEAD` and `git status --short` in both repositories.
2. Build each executable before starting timing.
3. Run the full workload at least three times after one untimed warm-up.
4. Record every sample rather than only the fastest result.
5. Report median wall time and the range across samples.
6. Keep the machine otherwise idle and record any changes to CPU, compiler,
   release flags, feature flags, and thread count.
7. Confirm successful verification for every measured run.

## Post-optimization merge rerun

Rerun on 2026-07-23 after merging `cpp-Plonky3-profile` into C++ `main`:

- C++ repository `HEAD`: `f4de389572ff55e7c63356b735003e2d94f93ad9`
- Rust repository `HEAD`: `c838a4cd116d1feb7a9e0d7ac54f5672a97235f4`

The Rust checkout was fast-forwarded to the latest `origin/main` before the
rerun. Each executable received one untimed warm-up followed by three measured
runs. The table reports medians; the speedup columns are C++ time divided by
Rust time, so values greater than 1 mean Rust was faster.

| Phase | Latest Rust parallel | Latest Rust serial | C++ serial | Parallel Rust speedup | Serial Rust speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace generation | 40.8 ms | 533 ms | 756.3 ms | **18.54x** | **1.42x** |
| Proving | 4.22 s | 38.6 s | 356.23 s | **84.41x** | **9.23x** |
| Verification | 9.94 ms | 9.42 ms | 20.88 ms | **2.10x** | **2.22x** |
| Total wall time | 4.29 s | 39.21 s | 357.01 s | **83.22x** | **9.11x** |

Measured wall-time ranges were 4.29--4.30 s for parallel Rust, 39.18--39.23 s
for serial Rust, and 356.40--357.58 s for serial C++. Peak resident memory was
approximately 5.08 GiB for parallel Rust, 5.06 GiB for serial Rust, and
18.70 GiB for C++. Parallel Rust averaged approximately 1,502% CPU utilization;
both serial implementations averaged 99%. Every warm-up and measured run
completed proof verification successfully.

Compilation was excluded. The rerun used the same CPU, workload, release
settings, feature configuration, deterministic seed, Clang 18.1.3, and Rust
1.95.0 described above.

## Optimized C++ rerun against latest Rust

Rerun on 2026-07-23 after the PCS-opening, two-lane SSE2 Keccak, and
decomposed-alpha constraint-folding optimizations. The latest Rust `main`
revision remained
`c838a4cd116d1feb7a9e0d7ac54f5672a97235f4`, so its measurements from the
post-merge rerun remain directly comparable. Each C++ result below is the
median after one untimed warm-up and three measured runs.

| Measurement | Latest Rust parallel | Latest Rust serial | Optimized C++ serial | Parallel Rust speedup | Serial Rust speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace generation | 40.8 ms | 533 ms | 756.3 ms | **18.54x** | **1.42x** |
| Proving | 4.22 s | 38.6 s | 52.46 s | **12.43x** | **1.36x** |
| Total wall time | 4.29 s | 39.21 s | 53.24 s | **12.41x** | **1.36x** |

The speedup columns are optimized C++ time divided by Rust time, so values
greater than 1 mean Rust was faster. Optimized C++ wall time ranged from
53.22--53.26 s. Relative to the pre-optimization C++ median of 357.01 s, the
new C++ result is **6.71x faster**, while retaining successful proof
verification in every warm-up and measured run.

## Final serial C++ versus serial Rust rerun

Rerun on 2026-07-25 after four-lane AVX2 Keccak, direct packed
serialization, zero-copy hiding salts, in-place LDE bit reversal, and borrowed
quotient-domain evaluation views.

- C++ working tree base: `73f1aa9` (the optimization changes described here
  were uncommitted at measurement time)
- Rust repository `HEAD`: `c838a4cd116d1feb7a9e0d7ac54f5672a97235f4`
- C++ flags: `-std=c++23 -O3 -DNDEBUG -march=native`
- Rust build: `--release --no-default-features`, no `parallel` feature
- Runtime safeguard: `RAYON_NUM_THREADS=1` for Rust

Both executables received one warm-up followed by three measured runs.
Compilation was excluded. The table reports medians.

| Measurement | Serial Rust | Optimized C++ serial | C++ / Rust |
| --- | ---: | ---: | ---: |
| Trace generation | 538 ms | 698.8 ms | 1.30x |
| Proving | approximately 38.6 s | 36.613 s | approximately 0.95x |
| Verification | 9.43 ms | 22.31 ms | 2.37x |
| Total wall time | **39.21 s** | **37.34 s** | **0.952x** |

C++ wall-time samples were 37.34 s, 37.36 s, and 37.28 s (median 37.34 s;
range 37.28--37.36 s). Rust samples were 39.21 s, 39.25 s, and 39.13 s
(median 39.21 s; range 39.13--39.25 s). Thus serial C++ is **1.05x faster**
than serial Rust overall, or 4.8% lower in wall time.

Every run reported 99% CPU utilization, confirming that neither measurement
used multi-core parallelism. Every C++ proof verified successfully; every Rust
run completed its verifier successfully. Median peak resident memory was about
7.00 GiB for C++ and 5.06 GiB for Rust. The workload, seed, CPU, compilers, and
FRI parameters were otherwise unchanged from the prior reruns.

## OpenCilk compiler rerun

Rerun on 2026-07-25 after changing the Makefile's default C++ compiler from
Ubuntu Clang 18.1.3 to `../../opencilk-project/build/bin/clang++`. The new
compiler identifies itself as OpenCilk Clang 19.1.7 at revision
`b644df12986682b8dda843542a65839916798245` (`+assertions`).

- C++ working tree base: `29d9274f78214adb49bb09ac818a9be8cef8ec3f`
- C++ flags: `-std=c++23 -O3 -DNDEBUG -march=native`
- Workload: 65,536 rows, deterministic seed 1, one OS thread
- Profiling: `P3_PROFILE=1`, one warm-up followed by three measured runs

Compilation was excluded. The table compares medians with the immediately
preceding Ubuntu Clang 18.1.3 measurements.

| Measurement | Ubuntu Clang 18.1.3 | OpenCilk Clang 19.1.7 | Change |
| --- | ---: | ---: | ---: |
| Trace generation | 698.8 ms | 699.2 ms | 0.1% slower |
| Proving | 36.613 s | 33.477 s | **8.6% faster** |
| Verification | 22.31 ms | 24.90 ms | 11.6% slower |
| Total wall time | **37.34 s** | **34.21 s** | **8.4% faster (1.09x speedup)** |

The OpenCilk wall-time samples were 35.14 s, 33.52 s, and 34.21 s (median
34.21 s; range 33.52--35.14 s). Median profiled phases included 19.2858 s for
the trace commitment, 7.7084 s for quotient constraint evaluation, 1.0483 s
for the quotient commitment, 0.2862 s for the randomization commitment, and
4.7680 s for the PCS opening. The trace-commitment variation was concentrated
in its MMCS stage, whose measured samples were 8.2692 s, 6.7452 s, and
6.9644 s.

All three measured proofs verified successfully and used 99% CPU. Median peak
resident memory remained approximately 7.00 GiB. A forced release rebuild with
the new compiler also passed all 121 tests (81,255 assertions).
