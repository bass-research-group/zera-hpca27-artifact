# Zera versus Zeknox: original Poseidon BN254 Merkle construction

This benchmark adapts Zera's level-wise GPU Cilk Merkle construction to the
**exact `HashPoseidonBN128` semantics in the supplied Zeknox checkout**.
It measures complete binary trees with 2^18, 2^19, 2^20, and 2^21 leaves.
The paper reference [summary](../../reference-results/merkle-poseidon-vs-zeknox/summary.csv)
and [run metadata](../../reference-results/merkle-poseidon-vs-zeknox/metadata.json)
are included in the repository. A new run saves individual trials in its
results directory.

## Results on NVIDIA GeForce RTX 5080

Median synchronized construction latency, 60 trials per cell:

| Leaves | Zera (ms) | Zeknox (ms) | Zera speedup |
| --- | ---: | ---: | ---: |
| 2^18 | 45.05 | 70.88 | 1.57x |
| 2^19 | 72.31 | 124.95 | 1.73x |
| 2^20 | 127.25 | 230.76 | 1.81x |
| 2^21 | 235.07 | 459.30 | 1.95x |

GPU: RTX 5080, 16 GB; driver 580.82.07; NVCC 12.9.86. CPU: Intel Core
Ultra 7 265F. Across the measured processes, sampled GPU temperature
ranged from 41 to 75 degrees C and SM clock from 2805 to 2880 MHz.
Zera's sample standard deviations were 0.16, 0.34, 0.42, and 0.75 ms;
Zeknox's were 0.14, 0.23, 0.38, and 0.37 ms, respectively.
The artifact's Table VIII includes both GPU columns. [Table VIII](../../tables/expected/tab_merkle.tex)

## Hash and workload definition

- Original Poseidon (not Poseidon2), BN254 scalar field, state width 5,
  x^5 S-box, 8 full rounds and 60 partial rounds, with Zeknox's original
  optimized round constants and dense/sparse matrices.
- Each leaf contains **8 canonical 64-bit words (64 bytes)**. This is one
  permutation per leaf; each internal node also uses one permutation.
  There are N leaf hashes and N-1 internal hashes, with no Merkle cap
  beyond the single root (Zeknox `cap_height=0`).
- Important encoding detail: Zeknox's BN128 wrapper exposes a 12-word
  Goldilocks-facing sponge, absorbs 8 words at a time, packs triples of
  words into four 192-bit BN254 inputs, and prepends a zero element for
  the width-5 permutation. It extracts three limbs from each of the first
  four output elements, reduces the extracted words modulo Goldilocks,
  and returns the first four words as the 32-byte digest. Thus this is
  **Zeknox-compatible BN254 Poseidon**, not a conventional two-full-BN254-
  elements-to-one-BN254-element compression function. No encoding or
  truncation changes have been made to the baseline.
- Deterministic SplitMix64 input, seed `0x5a45524120261004`, shared by all
  implementations. The input words are canonical modulo Goldilocks.
- Both implementations retain every node. Zera stores layers from leaves
  to root; Zeknox stores its original root-first linear digest array plus
  a separate root. Validation normalizes these layouts before comparison.

## Implementations

`zeknox_poseidon1.cu` calls the original GPU API
`fill_digests_buf_linear_gpu_with_gpu_ptr` with `HashPoseidonBN128`.
The Poseidon tree kernels, 64-thread block policy, hash code, and field
arithmetic come from Zeknox. The native Table VIII setup uses the pinned
Zeknox worktree, which adds a separate BLAKE3 variant. The standalone
build compiles the Merkle sources and their hash dependencies.
CUDA uses separate compilation, as in the upstream CMake configuration;
device LTO is not enabled.

`zera_poseidon1.cpp` follows the original Zera leaf loop and successive
level loops using `parallel_for` and `[[zera::target("gpu")]]`. It includes
Zeknox's CPU field and Poseidon sources unchanged so the Zera compiler can offload
the arithmetic. Its leaf wrapper replaces the CPU hasher's per-leaf heap
allocation with a stack chunk. Deferred synchronization is enabled, with
an explicit final stream synchronization. CUDA synchronization also
guards the measurement boundary.

Both builds use `-O3 -DNDEBUG`. The reference configuration uses native
`sm_120` for Zeknox and `sm_80` with embedded PTX for Zera. The RTX 5080 driver
JIT-compiles the PTX. The warmups exclude JIT startup from reported timings.

## Timing protocol

The primary metric is **GPU-resident construction latency, measured by
synchronized host wall time** (`std::chrono::steady_clock`). It includes
leaf hashing, all internal levels, launch/runtime overhead, and completion
synchronization. It is not the sum of kernel execution times.

Allocation, deterministic input generation, initial host-to-device
prefetch, warmup, output verification, and deallocation are excluded.
Both implementations use managed allocations prefetched to the first visible GPU; Zera
uses its normal Kitsune allocator and generated prefetch calls. Buffers
are reused across trials, and the host does not read the tree during the
timed series. Output-root retrieval is outside the timer.

For each implementation and size, run three fresh processes, each with
five warmups and twenty recorded trials (60 observations total). Rotate
size order and alternate implementation order; execute GPU jobs serially.
Report medians and ratios of medians. Mean, sample standard deviation,
minimum, and maximum are also retained. Consecutive trials are not treated
as independent experiments for statistical significance claims.

No clocks are locked and no power settings are changed. Device state,
compiler versions, commit IDs, working-tree status, and relevant runtime
environment are in `results/metadata.json`. GPU temperature, clocks,
power, and utilization are sampled every 500 ms in `gpu_telemetry.csv`.

## Correctness and reproduction

`cpu_reference.cpp` first checks the known-answer vector from Zeknox's
`poseidonbn128_test1`, then constructs an untimed tree with the unmodified
CPU hash methods. Validation compares SHA-256 digests of the complete
normalized tree output, not just roots:

- CPU, Zera GPU, and Zeknox GPU: 2, 4, 8, and 256 leaves, for each of
  5, 8, 12, and 16 words per leaf; also 8 leaves with 512 words per leaf.
- Both GPUs: every requested size, using 8 words per leaf.
- Each measured process's final root is checked against its validated root.

`results/validation.json` records roots and whole-tree SHA-256 values.
Timing binaries check CUDA errors and use a final device synchronization.

Separate Compute Sanitizer memcheck runs passed with zero errors for
both implementations (8 leaves, 12 words per leaf). Separate Nsight
Systems traces at 2^18 leaves confirmed 19 GPU kernels per construction
for each implementation: one leaf kernel and 18 internal levels,
including the root. Profiling and sanitizer timings are excluded from
the reported samples.

Run `./run_all.sh tab_merkle` from the artifact root to collect both GPU
columns together with the other Table VIII measurements. Prepare the
baselines with `scripts/setup_full.sh --no-inputs`. [Compiler setup](../../REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi)

To run only this comparison, prepare the compiler and baseline submodules
using the same setup commands. From this directory:

```sh
mkdir -p build results
bash build.sh > build/build.log 2>&1
python3 run.py > results/run.log 2>&1
```

Set `ZERA_PREFIX` to the absolute compiler install prefix when it differs
from the artifact default. Select the toolkit with `CUDA_HOME`, the Zeknox
target with `CUDA_ARCH`, and Zera's PTX target with `CUDAABI_TARGET`. The
defaults are CUDA 12.9, `sm_120`, and `sm_80`, respectively. Set
`ZERA_QUICK=1` for one short timing session at 2¹⁸ leaves.

The standalone binaries accept:

```text
binary log2_leaves trials warmups leaf_words [normalized_tree_dump]
```

The primary results use 64-byte leaves. They must not be compared directly
to the original BLAKE3 Zera benchmark's 128-BN254-element leaves (4096
bytes), or to a benchmark in which the exponent denotes total field
elements rather than leaf count.
