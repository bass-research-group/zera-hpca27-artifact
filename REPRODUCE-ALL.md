# Zera: Scalable Zero-knowledge Proof Made Easy — full reproduction (all tables and figures)

> **Status: work in progress.** Every measured table and figure in scope has a script
> that regenerates its numbers. Most reproduce on the reference machine (see
> [Paper results -> scripts](#paper-results---scripts)). Remaining work is listed under [Open items](#open-items).

## Requirements

- NVIDIA GPU; paper results: **RTX 5080 (16 GB)**, CUDA 12.9, driver ≥ 575
- x86-64 CPU; paper: Intel Core Ultra 7 265F (**20 cores**), 64 GB RAM
- Linux, cmake ≥ 3.20, ninja, python3 ≥ 3.10, git-lfs
- Rust via rustup: rustc **1.95** for the Rust Plonky3 baseline
  (`rustup toolchain install 1.95`), stable for the other Rust harnesses
- Space for the compiler source, build, install and workload dependencies. The clean native compiler build on the reference host occupied about 6 GB including source and installed files.
- **A quiet machine.** Timings need an otherwise idle GPU *and* CPU. Other jobs on the
  CPU slow down the CPU baselines and also the Zera-GPU host side (pinned to cores 0-5).
  `scripts/wait_quiet.sh [seconds] [max-load]` waits until there are no GPU processes and
  the 1-minute load average is below a threshold.

## Native compiler and Shockwave Table XI

Run these commands in Bash at the artifact repository root. This experiment builds its own inputs and uses the C++ prover in `src/shockwave/`. The compiler fetch uses Git over SSH. Use a GitHub account with read access to `bass-research-group/zera-compiler` and `bass-research-group/zera-hpca27-artifact`.

Install a host C/C++ toolchain with C++20 libstdc++ headers, CMake and Ninja, Python 3.10+, Git, Linux `taskset`, and the CUDA 12.9 toolkit including the driver development library. The reference build used Ubuntu 24.04, host Clang 18, and LLD 19. Allow network access to GitHub for compiler, runtime and prover dependencies. The compiler install is the expensive step and is reusable across Shockwave experiments.

On Ubuntu 24.04 with CUDA 12.9 already installed, the rehearsal used these system packages.

```bash
sudo apt-get update
sudo apt-get install clang-18 lld-19 libomp-18-dev g++ make cmake ninja-build git git-lfs \
  python3 python3-venv pkg-config libgmp-dev libssl-dev zlib1g-dev libzstd-dev curl ca-certificates
```

```bash
export CC=clang-18 CXX=clang++-18 CUDA_HOME=/usr/local/cuda-12.9
export JOBS=4                      # parallel compiler build jobs; tune for available RAM
export LLVM_USE_LINKER=lld-19      # optional, if LLD 19 is installed
scripts/fetch_compilers.sh
scripts/build_compilers.sh
scripts/smoke_compiler.sh --cpu
scripts/smoke_compiler.sh          # GPU launches, reducers, tiled batched NTT
./run_quick.sh tab_shockwave_gpus
./run_all.sh tab_shockwave_gpus
```

The compiler installs to `deps/zera`. An existing install of the same pin can be selected by exporting its absolute path as `ZERA_PREFIX`. The GPU smoke uses the batched NTT under `zera-benchmarks/` and fetches the pinned Icicle headers. Table XI itself needs neither the Icicle libraries nor the Python plotting packages. On a rented Linux container, size `JOBS` for the allocated CPU quota and memory limit. The CPU count reported by `nproc` can exceed the quota.

On the reference RTX 5080, the full timing sweep takes about three minutes after the first build. It verifies a traced GPU proof, warms up with three proofs at 2²⁰, and measures ten verified proofs at each of 2¹⁸ through 2²¹ constraints. It reports the arithmetic mean of the `spartan_prove` timer in seconds. The quick run checks execution with a single measured size. Select a quiet GPU and the host CPU cores with `SHOCKWAVE_GPU`, `SHOCKWAVE_CPU_AFFINITY`, and `SHOCKWAVE_WORKERS` (defaults on this host are `0`, `0-7`, and `8`).

Read `results/run/tab_shockwave_gpus.csv` for the measured column and `results/run/comparison.txt` for the paper comparison. Each invocation retains its proof logs, samples, summary and environment metadata under `tab_shockwave_gpus_runs/` inside the results directory. Quick runs write under `results/quick/`. The other Table XI columns require their respective devices. The paper values for all four devices and the 40 raw samples from the RTX 5080 reference rehearsal are included. [Paper Table XI](results/expected/tab_shockwave_gpus.csv) · [Reference samples and test machine](reference-results/shockwave-rtx5080/README.md)

Figure 4(a) uses a separate build of the same per-row Ligero prover. Its published Zera GPU series used a batched-NTT projection. A direct run of the figure script uses NTT deferred synchronization, six workers and a minimum over trials. At 2²¹ the plotted point is 0.7177 s. Table XI uses the preset with NTT deferred synchronization disabled, eight workers and a mean over trials. Its published RTX 5080 value at 2²¹ is 0.904 s. Figure 5 reads the Hyrax timer from the figure runs and Figure 8 reuses the Figure 4 binary for its memory ablations.

## Check the other workloads

Build the native compiler once as above, then prepare the benchmark dependencies. The bounded checks run on a CUDA GPU and compare results or verify proofs. They can be run on a shared machine. Use a quiet machine for the timing commands in the next section.

```bash
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
rustup toolchain install 1.95
scripts/setup_full.sh --no-inputs
scripts/verify_workloads.sh
# Run one workload again:
scripts/verify_workloads.sh merkle
```

The command accepts `orion`, `plonky3`, `ntt`, `merkle`, `sumcheck` and `msm`. It writes logs to `results/verify/`, exits on the first failing experiment, and leaves the timing CSVs in `results/run/` alone. It uses the same experiment scripts and compiler modes as the figure and table runs. The MSM correctness inputs are small and deterministic. The full Table IX timing run uses the larger inputs from `scripts/setup_full.sh`. The Plonky3 control uses the patched Rust checkout prepared during setup. GPU counter collection requires Nsight Compute and a separate profiling run.

## Quick start

Set up the baselines and inputs:

```sh
scripts/setup_full.sh             # submodules, patched baseline checkouts in deps/third_party,
                                  # ICICLE (BN254, BLS12-377, BLS12-381) and Zeknox builds,
                                  # MSM inputs (generated) and cpp-msm inputs (artifact Git LFS, 924 MB at default sizes)
python3 -m venv .venv && .venv/bin/pip install pandas matplotlib numpy
```

`setup_full.sh` uses the same `baselines/` submodules as the Tables VII-IX harness
but never modifies them: each patched baseline is a git worktree at the commit in
`third_party/versions.lock`, with `patches/<name>.patch` and `patches/<name>-files/`
applied. `CPP_MSM_SRC=/path/to/cpp-msm` copies the cpp-msm inputs from an existing
checkout instead of downloading them.

Build the native compiler as above and select its install with `ZERA_PREFIX` if it is outside `deps/zera`. Then run the experiments:

```sh
./run_quick.sh                    # kick-the-tires: all experiments, small sizes  -> results/quick/
./run_all.sh                      # full reproduction                            -> results/run/
./run_all.sh tab_ntt fig_sumcheck # selected experiments
./scripts/plot_all.sh results/expected figures/expected      # re-draw the paper figures
.venv/bin/python scripts/make_tables.py compare results/run  # run / paper ratios
```

`run_all.sh` runs every experiment, then plots (`figures/`), writes the run/paper
comparison (`results/run/comparison.txt`) and LaTeX tables (`results/run/tables/`).
A failing experiment is reported and the others continue.

## Layout

```
env.sh                  compiler prefix, CUDA toolkit, benchmark inputs and results directories
run_all.sh, run_quick.sh
experiments/            one script per paper figure/table          -> results/run/*.csv
plots/                  plots/<fig>.py <in.csv> <out-stem>
scripts/                setup, make_tables.py (compare / latex), run_shockwave.py, wait_quiet.sh
results/expected/       data behind the paper figures/tables (the reference for compare)
figures/expected/       paper figures re-drawn from results/expected
src/kernels/            NTT / MSM / Merkle / sumcheck kernels and baseline harnesses
  msm/                  Zera WS MSM: GPU (zera_msm_g1.cpp, zera_msm_bls381.cpp) and CPU (*_cpu.cpp)
  bellperson/{ntt,msm}  bellperson (ec-gpu-gen) harnesses
src/shockwave/          Shockwave prover (6d6471d snapshot + native preset and f2f4556 source updates)
src/orion/standalone/   Orion: C++ vanilla (orion_gkr.cpp), Zera CPU (zera_gkr_cpu.cpp),
                        Zera GPU (zera_gkr_gpu.cpp)
src/plonky3/            vendored Plonky3 C++ translation (source revision b4c045b)
src/cpp-msm/            vendored twisted-Edwards CPU MSM (source revision 05f4194 + local patch)
src/kernels/msm/inputs/ generator / converter for the shared MSM inputs
baselines/              submodules (shared with the Tables VII-IX harness)
third_party/versions.lock   pinned commits of compilers and patched baselines
patches/                local changes on top of those commits (+ *-files/: added harnesses)
```

## Toolchain

All Zera workloads use the same Clang 19.1.2 install, built from `bass-research-group/zera-compiler` at the `kitsune-native` revision in `third_party/versions.lock`. Its compiler and runtime sources match the measured `fd534b8fc8dc` revision. The reference CUDA toolkit is 12.9. The driver JITs the embedded `sm_80` PTX on the RTX 5080.

| Compiler mode | Workloads |
| --- | --- |
| `clang++ -fzera` | Shockwave, Orion, Plonky3, Merkle, SumCheck and twisted-Edwards MSM use explicit GPU targets. The paper's loop and reducer spellings are provided by `<zera.h>`. |
| `clang++ -fopencilk` | CPU Cilk implementations and the C++ side of the handwritten Shockwave CUDA control. |
| `clang++ -ftapir=cuda` | Short-Weierstrass MSM uses GPU-targeted `parallel_for` loops. The NTT table and ablation use GPU-targeted Kitsune `forall` loops for nested GPU lowering and `tile_alloc` for shared memory. The `scripts/zera-cuda-cxx` helper selects the installed bitcode and libraries. Set `CUDA_HOME` to the toolkit used to build this compiler. |

The group compiler repository also contains the original OpenCilk and Kitsune commits. `scripts/fetch_compilers.sh legacy` checks out the three historical toolchains and the standalone OpenCilk runtimes pinned in `third_party/versions.lock`.

The standalone launchers in `zera-benchmarks/` use `env.legacy.sh` for their toolchain defaults. Set `OPENCILK_PATH`, `KITSUNE_PATH`, or `KITBUILD` to point to existing compiler builds. Set `ICICLE_INCLUDE_DIR` and `ICICLE_LIB_DIR` if you use a separate ICICLE installation. The archived Shockwave and C++ MSM Python drivers use `ZERA_BENCHMARK_LABEL` for the optional machine label in output filenames.

## Paper results -> scripts

The figure and kernel ratios below come from the November 22–23 rehearsal using the earlier toolchains. The Table XI reference comes from the November 26 rehearsal with the native compiler.

| Paper | Experiment | Plot | Status |
|---|---|---|---|
| Tab. XI Shockwave across GPUs | `tab_shockwave_gpus.sh` | — | Full RTX 5080 column, ten verified proofs per size. See the [reference samples](reference-results/shockwave-rtx5080/README.md). |
| Fig. perf-end2end (a) Shockwave | `fig_end2end_shockwave.sh` | `fig_end2end.py` | CUDA 0.99-1.02x, Zera CPU 0.98-1.02x (0.82x at 2^19), Zera GPU 0.97-1.22x, Rust 0.98-1.01x, Rust serial 1.12-1.14x, serial 1.00x |
| Fig. perf-end2end (b) Orion | `fig_end2end_orion.sh` | `fig_end2end.py` | Orion single-thread 0.88-0.98x, Orion 20 threads 0.94-1.12x, Zera CPU single-thread 0.88-0.97x, Zera CPU 20 workers 0.95-1.00x; Zera GPU built as described under Sources. All `--verify-*` checks pass |
| Fig. perf-end2end (c) Plonky3 | `fig_end2end_plonky3.sh` | `fig_end2end.py` | C++ serial 0.99-1.02x, C++ parallel 0.85-1.01x, C++ GPU 0.90-0.98x, Rust serial 0.99-1.00x, Rust parallel 0.82-0.97x |
| Fig. hyrax-perf (sumcheck) | `fig_sumcheck.sh` | `fig_sumcheck.py` | `spark_hyrax` phase of the Shockwave runs: CUDA 0.90-0.99x, Zera CPU 0.75-1.03x, Zera GPU 0.70-0.85x; serial series not regenerated |
| Fig. NTT-ablation | `fig_ntt_ablation.sh` | `fig_ntt_ablation.py` | 0.97-1.08x |
| Fig. hw-util | `fig_hw_util.sh` | `fig_hw_util.py` | 0.92-1.12x (Nsight Compute) |
| Fig. memory-opt | `fig_memory.sh` | `fig_memory.py` | same trend; slowdowns 0.05-0.3 larger (faster baseline) |
| Tab. ntt-perf | `tab_ntt.sh` | — | Zera 0.98-1.06x |
| Tab. merkle-perf | `tab_merkle.sh` | — | GPU 0.98-1.01x, CPU 1.00-1.03x except two single points (noise in the original data); roots identical across implementations |
| Tab. msm-gpu (+ TE MSM table) | `tab_msm.sh` | — | Zera WS GPU 0.95-0.97x, Zera TE CPU 0.94-0.96x, Zera WS CPU 0.97-0.98x, sppark CPU 0.95-1.01x. All implementations return the same point on the shared BLS12-377 inputs |
| Tab. ablation-lowering | `tab_sumcheck_lowering.sh` | — | about 1.0x (naive times out above 2^18, as in the paper) |
| Tab. dev_effort | `tab_loc.sh` | — | counts lines of code; effort hours are self-reported |

Baseline columns (sppark, Yrrid, cuZK, Zeknox, bellperson) are generated by the same
scripts. Their run/paper ratios are in `results/run/comparison.txt`.

### Not reproduced / out of scope

- **ICICLE columns** (NTT, Merkle BLAKE3, sumcheck, NTT ablation): ICICLE's CUDA backend
  needs a licence server that no longer exists. The scripts still try to run ICICLE, detect
  the licence error, and use the paper's values (marked `*` in the comparison).
- **Other Table XI GPU columns** require the respective hardware. The reference rehearsal covers the RTX 5080.
- **Lines-of-code figure** and **pattern-distribution table**: characterization of
  other codebases, not reproduced.
- **Developer-effort hours** (tab. dev_effort): self-reported.

## Where the numbers come from

Recovered or confirmed sources, so each result has a script that produces it:

- **Shockwave Rust reference** uses the artifact’s `baseline-history/shockwave-rs` branch. Its benchmark source is Spartan `e8f9021`
  (Spartan + Ligero PCS over BN254, lcpc submodule @ `02900c1`). Profiler `snark`, timer
  `SNARK::prove`, built with `--features "profile multicore"`. "Rust serial" sets
  `RAYON_NUM_THREADS=1`. Fetched as `shockwave-rs`.
- **Plonky3 Rust reference**: Plonky3 @ `c838a4cd` + `patches/Plonky3.patch` (adds
  `--num-hashes` and phase timers; timed interval = trace generation + proving), rustc 1.95.0.
- **Sumcheck figure**: the `spark_hyrax` phase timer of full Shockwave proofs, recorded by
  `fig_end2end_shockwave.sh`, not a standalone sumcheck benchmark.
- **Orion Zera-GPU** uses the recovered March 31 source in `src/orion/standalone/`. The script builds it with `-fzera -DDEFERRED_SYNC_ENABLED`. Its GKR, Reed–Solomon, Merkle, FRI and polynomial commitment checks run before the timing sweep.
- **Memory-opt figure**: Shockwave Zera-GPU with `KITCUDA_BIG_BLOCK_THRESHOLD=0` (no
  small-allocation pooling) and/or `KITCUDA_MEMOPS_THRESHOLD=2^40` (no memory-ops
  specialization), mean of 10 runs.
- **MSM table**:
  - Zera WS GPU fixes: last-window digit offset in `get_scalar_digit`, shared inputs
    converted from Montgomery form, result printed in standard form.
  - Zera WS CPU (`zera_msm_g1_cpu.cpp`): window 14, `cilk_for`.
  - "sppark CPU": arkworks ark-ec 0.3 parallel `VariableBaseMSM`, the CPU reference in
    sppark's harness (`sppark_msm_cpu.rs`).
  - bellperson NTT and MSM: ec-gpu-gen harnesses in `src/kernels/bellperson`.

## Knobs

| Variable | Default | Effect |
|---|---|---|
| `ZERA_QUICK=1` | 0 | fewer sizes and trials (set by `run_quick.sh`) |
| `SHOCKWAVE_VARIANTS` | `serial zera_cpu cuda zera_gpu rust rust-serial` | subset of Shockwave variants; results merge into the existing CSV |
| `ZERA_GPU_WORKERS`, `ZERA_GPU_CPUS` | 6, `0-5` | Cilk workers / CPU pinning for Figure 4(a) and Figure 8 |
| `CILK_NWORKERS` | 20 | workers for Zera-CPU runs |
| `ORION_SIZES` | `16 17 18 19 20 21` | sizes swept by the Orion Zera-GPU binary |
| `PLONKY3_RS`, `PLONKY3_RUST_TOOLCHAIN` | `$THIRD_PARTY/Plonky3`, `1.95` | Rust Plonky3 checkout / toolchain |
| `SHOCKWAVE_RS` | `$THIRD_PARTY/shockwave-rs` | Rust Shockwave checkout |
| `MSM_INPUTS`, `CPP_MSM_INPUTS` | see `env.sh` | shared MSM inputs (`msm_n<k>_unique.*`), cpp-msm test data |
| `SKIP_BUILD=1` | — | reuse existing binaries |

## Approximate run times (full mode, RTX 5080 / 20 cores)

| Experiment | Time |
|---|---|
| tab_shockwave_gpus (full, one GPU) | ~3 min after build |
| fig_end2end_shockwave (all variants) | ~1 h (Rust ~40 min, C++ serial ~20 min) |
| fig_memory | ~17 min |
| fig_end2end_orion | ~15 min |
| fig_end2end_plonky3 (incl. Rust) | ~10 min |
| tab_merkle, tab_msm | ~6 min each |
| tab_ntt, fig_sumcheck | ~2 min / seconds (sumcheck reuses the Shockwave run) |

## Open items

1. Rerun the native workload performance comparisons on a quiet RTX 5080 host.
2. Sumcheck **serial** series: not regenerated yet.
