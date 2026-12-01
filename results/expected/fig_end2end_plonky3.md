# BabyBear Keccak trace + prove benchmark

Measured on 2026-07-30. The workload is the BabyBear Keccak AIR with SHA-256
commitments and benchmark FRI parameters. The measured interval begins after
configuration and deterministic input creation, includes trace generation and
proof generation, and ends when `prove` returns. Verification and process/CUDA
startup are excluded. Every timed proof that completed was verified.

Each implementation received one untimed warm-up at `num_hashes = 2^9`, then
three measured runs at each size. Runs were sequential on an otherwise idle
machine. The table reports medians; the CSV beside this report contains every
sample and its range.

## Results

| log2(num_hashes) | num_hashes | log2(trace rows) | C++ serial | C++ OpenCilk (20) | Rust serial | Rust parallel (20) | C++ GPU | GPU speedup vs C++ parallel | GPU speedup vs Rust parallel |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 512 | 14 | 0.775 s | 0.184 s | 1.007 s | 0.159 s | **0.082 s** | **2.248x** | **1.945x** |
| 10 | 1,024 | 15 | 1.566 s | 0.441 s | 2.053 s | 0.344 s | **0.163 s** | **2.707x** | **2.111x** |
| 11 | 2,048 | 16 | 3.213 s | 0.977 s | 4.210 s | 0.763 s | **0.360 s** | **2.715x** | **2.121x** |
| 12 | 4,096 | 17 | 6.603 s | 2.293 s | 8.610 s | 1.864 s | **0.679 s** | **3.376x** | **2.745x** |
| 13 | 8,192 | 18 | 13.498 s | 4.861 s | 17.756 s | 4.099 s | **1.363 s** | **3.565x** | **3.006x** |
| 14 | 16,384 | 19 | 27.841 s | 10.733 s | 35.639 s | 9.376 s | **2.860 s** | **3.753x** | **3.279x** |

GPU was the fastest configuration throughout the retained 2^9 through 2^14
range. It was 1.94x to 3.28x faster than the fastest CPU result at each size.

Raw results: [keccak_trace_prove_2026-07-30.csv](keccak_trace_prove_2026-07-30.csv)

## Commands

The C++ example already accepted `--num-hashes`; a `trace+prove` timer was added.
The Rust `p3-keccak-air` example was updated to accept both
`--num-hashes N` and `--num-hashes=N`, retain 1,365 as its default, and print
the same trace, prove, trace+prove, and verify phases.

For these historical commands, set `KITSUNE_BUILD` and `OPENCILK_BUILD` to the absolute build directories for the original compilers. The C++ binaries were built from the Plonky3 source directory.

```bash
make BUILD=release KITBUILD="$KITSUNE_BUILD" example example-gpu
```

Representative C++ runs for each `N` in `512 1024 2048 4096 8192 16384`:

```bash
LD_LIBRARY_PATH=$OPENCILK_BUILD/lib/clang/19/lib/x86_64-unknown-linux-gnu \
  CILK_NWORKERS=1 build/release/prove_baby_bear_sha256 --num-hashes N

LD_LIBRARY_PATH=$OPENCILK_BUILD/lib/clang/19/lib/x86_64-unknown-linux-gnu \
  CILK_NWORKERS=20 build/release/prove_baby_bear_sha256 --num-hashes N

LD_LIBRARY_PATH=$KITSUNE_BUILD/lib/clang/19/lib:$KITSUNE_BUILD/lib/clang/19/lib/x86_64-unknown-linux-gnu:/usr/local/cuda/lib64 \
  CILK_NWORKERS=20 build/gpu/prove_baby_bear_sha256 --num-hashes N
```

From `Plonky3`, separate serial and parallel Rust binaries were built with:

```bash
CARGO_TARGET_DIR=target/bench-serial RUSTFLAGS='-C target-cpu=native' \
  cargo +1.95 build --release --no-default-features \
  -p p3-keccak-air --example prove_baby_bear_sha256

CARGO_TARGET_DIR=target/bench-parallel RUSTFLAGS='-C target-cpu=native' \
  cargo +1.95 build --release --features parallel \
  -p p3-keccak-air --example prove_baby_bear_sha256
```

Representative Rust runs were:

```bash
RUST_LOG=error RAYON_NUM_THREADS=1 \
  target/bench-serial/release/examples/prove_baby_bear_sha256 --num-hashes N

RUST_LOG=error RAYON_NUM_THREADS=20 \
  target/bench-parallel/release/examples/prove_baby_bear_sha256 --num-hashes N
```

## Environment

- CPU: Intel Core Ultra 7 265F, 20 physical cores, one thread per core
- Memory: 62 GiB RAM and 8 GiB swap
- GPU: NVIDIA GeForce RTX 5080, 16,303 MiB, driver 580.82.07
- C++ revision: `27a561d3647d4b91921305f70b6c617fb4ec3cc2`, plus the uncommitted timing change
- Rust revision: `c838a4cd116d1feb7a9e0d7ac54f5672a97235f4`, plus the uncommitted CLI/timing change
- C++ compiler: OpenCilk Clang 19.1.7 (`b644df1`)
- GPU compiler: Kitsune Clang 19.1.2 (`a48ec5d`), CUDA 12.9, `sm_80` PTX
- Rust compiler: `rustc 1.95.0 (59807616e 2026-04-14)`
- Release flags: C++ `-O3 -DNDEBUG -march=native`; Rust release plus `-C target-cpu=native`

The Rust checkout contained unrelated pre-existing working-tree changes; they
were not modified or included in this benchmark setup.
