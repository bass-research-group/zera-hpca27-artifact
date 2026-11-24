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
- ~150 GB of disk to build the compilers from source (not needed on nezha)
- **A quiet machine.** Timings need an otherwise idle GPU *and* CPU. Other jobs on the
  CPU slow down the CPU baselines and also the Zera-GPU host side (pinned to cores 0-5).
  `scripts/wait_quiet.sh [seconds] [max-load]` waits until there are no GPU processes and
  the 1-minute load average is below a threshold.

## Quick start

Set up the baselines and inputs (any machine, nezha included):

```sh
scripts/setup_full.sh             # submodules, patched baseline checkouts in deps/third_party,
                                  # ICICLE (BN254, BLS12-377, BLS12-381) and Zeknox builds,
                                  # MSM inputs (generated) and cpp-msm inputs (Git LFS, ~2 GB)
python3 -m venv .venv && .venv/bin/pip install pandas matplotlib numpy
```

`setup_full.sh` uses the same `baselines/` submodules as the Tables VII-IX harness
but never modifies them: each patched baseline is a git worktree at the commit in
`third_party/versions.lock`, with `patches/<name>.patch` and `patches/<name>-files/`
applied. `CPP_MSM_SRC=/path/to/cpp-msm` copies the cpp-msm inputs from an existing
checkout instead of downloading them.

On **nezha** the Zera compilers are prebuilt; `env.sh` sources `env.nezha.sh`
automatically. Then:

```sh
./run_quick.sh                    # kick-the-tires: all experiments, small sizes  -> results/quick/
./run_all.sh                      # full reproduction                            -> results/run/
./run_all.sh tab_ntt fig_sumcheck # selected experiments
./scripts/plot_all.sh results/expected figures/expected      # re-draw the paper figures
.venv/bin/python scripts/make_tables.py compare results/run  # run / paper ratios
```

On a new machine, also build the Zera compilers (not yet verified, see Open items):

```sh
scripts/fetch_compilers.sh        # OpenCilk + 2 Kitsune sources at the pinned commits
scripts/build_compilers.sh        # OpenCilk + 2 Kitsune builds (hours)
```

`run_all.sh` runs every experiment, then plots (`figures/`), writes the run/paper
comparison (`results/run/comparison.txt`) and LaTeX tables (`results/run/tables/`).
A failing experiment is reported and the others continue.

## Layout

```
env.sh / env.nezha.sh   all paths and knobs; experiments never hard-code paths
run_all.sh, run_quick.sh
experiments/            one script per paper figure/table          -> results/run/*.csv
plots/                  plots/<fig>.py <in.csv> <out-stem>
scripts/                setup, make_tables.py (compare / latex), run_shockwave.py, wait_quiet.sh
results/expected/       data behind the paper figures/tables (the reference for compare)
figures/expected/       paper figures re-drawn from results/expected
src/kernels/            NTT / MSM / Merkle / sumcheck kernels and baseline harnesses, ock++.py
  msm/                  Zera WS MSM: GPU (zera_msm_g1.cpp, zera_msm_bls381.cpp) and CPU (*_cpu.cpp)
  bellperson/{ntt,msm}  bellperson (ec-gpu-gen) harnesses
src/shockwave/          Shockwave prover (MMRROOO/zera-shockwave @ 6d6471d)
src/orion/standalone/   Orion: C++ vanilla (orion_gkr.cpp), Zera CPU (zera_gkr_cpu.cpp),
                        Zera GPU (zera_gkr_gpu.cpp)
src/plonky3/            Plonky3 C++ translation (MMRROOO/zera-plonky3 @ b4c045b)
src/cpp-msm/            twisted-Edwards CPU MSM (ma-chengyuan/cpp-msm @ 05f4194 + local patch)
src/kernels/msm/inputs/ generator / converter for the shared MSM inputs
baselines/              submodules (shared with the Tables VII-IX harness)
third_party/versions.lock   pinned commits of compilers and patched baselines
patches/                local changes on top of those commits (+ *-files/: added harnesses)
```

## Toolchain

| Component | Pinned source | Used for |
|---|---|---|
| OpenCilk 19.1.7 | ma-chengyuan/opencilk-project @ `b644df1` | frontend for code with Cilk reducers (via `ock++.py`), all Zera-CPU builds |
| Kitsune (CMA) | ma-chengyuan/kitsune @ `049800b` + `patches/kitsune-cma-naive-atomics.patch` | CUDA lowering behind `ock++.py`: sumcheck, Merkle; Orion Zera-GPU fallback |
| Kitsune (NTT) | MMRROOO/kitsune @ `85ae825` (= CMA + two-level GPU, TLP) | NTT kernels and GPU MSM, compiled directly with `clang++ -ftapir=cuda` |
| Kitsune (Shockwave GPU) | external build, `SHOCKWAVE_KITSUNE` / `SHOCKWAVE_OCK` in `env.nezha.sh` | Shockwave and Orion Zera-GPU (fastest setup). **Not yet part of the artifact.** |
| CUDA | 12.9, PTX for `sm_80` JIT-compiled to `sm_120` | all GPU code |

Kitsune's own clang has no OpenCilk frontend (it rejects `-fopencilk` and `cilk_reducer`).
Code with reducers or scanners therefore goes through `src/kernels/ock++.py`: OpenCilk
clang emits Tapir IR and Kitsune lowers it. Binaries built by OpenCilk and by Kitsune each
need their own `libopencilk` first on the library path. The experiment scripts set this per
binary.

## Paper results -> scripts

Measured on nezha on 2026-11-22/23 (quiet machine), shown as run / paper.

| Paper | Experiment | Plot | Status |
|---|---|---|---|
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
- **Shockwave across GPUs** (tab. shockwave_gpus): needs other GPU models.
- **Lines-of-code figure** and **pattern-distribution table**: characterization of
  other codebases, not reproduced.
- **Developer-effort hours** (tab. dev_effort): self-reported.

## Where the numbers come from

Recovered or confirmed sources, so each result has a script that produces it:

- **Shockwave Rust reference**: ma-chengyuan/Spartan branch `shockwave-bn254` @ `e8f9021`
  (Spartan + Ligero PCS over BN254, lcpc submodule @ `02900c1`). Profiler `snark`, timer
  `SNARK::prove`, built with `--features "profile multicore"`. "Rust serial" sets
  `RAYON_NUM_THREADS=1`. Fetched as `shockwave-rs`.
- **Plonky3 Rust reference**: Plonky3 @ `c838a4cd` + `patches/Plonky3.patch` (adds
  `--num-hashes` and phase timers; timed interval = trace generation + proving), rustc 1.95.0.
- **Sumcheck figure**: the `spark_hyrax` phase timer of full Shockwave proofs, recorded by
  `fig_end2end_shockwave.sh`, not a standalone sumcheck benchmark.
- **Orion Zera-GPU**: `zera_gkr_gpu.cpp`, the version run on 2026-03-31, recovered from
  editor history (the verbatim copy is `zera_gkr_gpu_2026-03-31.orig.cpp`). The only change
  removes an ICICLE device check that needs the dead licence, plus the declaration of the
  Kitsune runtime's `__kitcuda_sync_current_stream`. Default sizes are 2^16-2^21 as in the
  paper run; override with `ORION_SIZES="a b c"`.
  - Build: the external Shockwave Kitsune (`SHOCKWAVE_KITSUNE` / `SHOCKWAVE_OCK`, as for
    Shockwave Zera-GPU) with `-DDEFERRED_SYNC_ENABLED`, which turns on the source's
    `[[tapir::deferred_sync]]` kernels. Without those variables the script falls back to
    the CMA Kitsune via `ock++.py`, also with `-DDEFERRED_SYNC_ENABLED`.
  - The binary runs with the matching Kitsune `libopencilk` first on `LD_LIBRARY_PATH`.
  - Before timing, the script runs `--verify-{gkr,rs,merkle,fri,polycommit}`; the result
    is in `results/run/fig_end2end_orion_verify.txt`.
- **Memory-opt figure**: Shockwave Zera-GPU with `KITCUDA_BIG_BLOCK_THRESHOLD=0` (no
  small-allocation pooling) and/or `KITCUDA_MEMOPS_THRESHOLD=2^40` (no memory-ops
  specialization), mean of 10 runs (`chengyuan_bench/benchmark_ablation.py`).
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
| `ZERA_GPU_WORKERS`, `ZERA_GPU_CPUS` | 6, `0-5` | Cilk workers / CPU pinning for Shockwave Zera-GPU |
| `CILK_NWORKERS` | 20 | workers for Zera-CPU runs |
| `ORION_SIZES` | `16 17 18 19 20 21` | sizes swept by the Orion Zera-GPU binary |
| `PLONKY3_RS`, `PLONKY3_RUST_TOOLCHAIN` | `$THIRD_PARTY/Plonky3`, `1.95` | Rust Plonky3 checkout / toolchain |
| `SHOCKWAVE_RS` | `$THIRD_PARTY/shockwave-rs` | Rust Shockwave checkout |
| `MSM_INPUTS`, `CPP_MSM_INPUTS` | see `env.sh` | shared MSM inputs (`msm_n<k>_unique.*`), cpp-msm test data |
| `SKIP_BUILD=1` | — | reuse existing binaries |

## Approximate run times (full mode, RTX 5080 / 20 cores)

| Experiment | Time |
|---|---|
| fig_end2end_shockwave (all variants) | ~1 h (Rust ~40 min, C++ serial ~20 min) |
| fig_memory | ~17 min |
| fig_end2end_orion | ~15 min |
| fig_end2end_plonky3 (incl. Rust) | ~10 min |
| tab_merkle, tab_msm | ~6 min each |
| tab_ntt, fig_sumcheck | ~2 min / seconds (sumcheck reuses the Shockwave run) |

## Open items

1. **Zera compilers.** Baselines and inputs now come from the artifact
   (`scripts/setup_full.sh`). The compilers do not yet: on nezha, `env.nezha.sh` points
   at `~/kitsune`, `~/kitsune_mario`, `~/opencilk-project` and an external Kitsune build
   (Shockwave and Orion Zera-GPU), and `scripts/build_compilers.sh` is unverified.
2. Sumcheck **serial** series: not regenerated yet.
