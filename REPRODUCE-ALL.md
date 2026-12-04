# Zera workload reproduction

The artifact provides a pinned compiler build, bounded correctness tests, and
scripts for timing the paper workloads. Use the same GPU, CPU, power limits,
CUDA toolkit, and run protocol when comparing absolute timings with the paper.

## Requirements

- A Linux x86-64 host with an NVIDIA GPU, CUDA 12.9, and a compatible driver.
  The mixed CPU/GPU programs require CUDA managed-memory advice and prefetch.
  The tested WSL RTX 5080 environment failed those operations. The native
  Linux RTX 5080 rehearsal passed the compiler and workload checks.
- The paper reference workstation used an RTX 5080 with 16 GB, a 20-core
  Intel Core Ultra 7 265F, and 64 GB RAM. Use an idle CPU and GPU for timing.
- CMake, Ninja, a host C++20 toolchain, Python 3.10+, Git LFS, and Rust via
  rustup. Install Rust 1.95 for the Plonky3 baseline.
- Read access to the artifact and compiler repositories. The scripts fetch
  compiler, runtime, and baseline dependencies from GitHub.

## Native compiler and Shockwave Table XI

Run the commands from the artifact root on `main`. The compiler revision is
pinned in [`third_party/versions.lock`](third_party/versions.lock). On Ubuntu
24.04 with the CUDA toolkit and driver installed, the rehearsal used these
system packages. In containers running as root, run `apt-get` directly.

```bash
sudo apt-get update
sudo apt-get install clang-18 lld-19 libomp-18-dev g++ make cmake ninja-build git git-lfs \
  python3 python3-venv pkg-config libgmp-dev libssl-dev zlib1g-dev libzstd-dev curl ca-certificates
```

```bash
export CC=clang-18 CXX=clang++-18 CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export JOBS=4
export LLVM_USE_LINKER=lld-19
scripts/fetch_compilers.sh
scripts/build_compilers.sh
scripts/smoke_compiler.sh --cpu
scripts/smoke_compiler.sh
./run_quick.sh tab_shockwave_gpus
./run_all.sh tab_shockwave_gpus
```

Omit `LLVM_USE_LINKER` to use the host compiler's default linker. Set `JOBS`
according to the CPU quota and available RAM. A container can expose more CPUs
through `nproc` than it can use concurrently. The default install is
`deps/zera`. To reuse a build of the pinned compiler, set `ZERA_PREFIX` to its
absolute prefix. The smoke suite still needs the compiler checkout for its
fixtures. It fetches the pinned ICICLE headers for batched NTT. Table XI uses
the C++ prover and needs neither ICICLE libraries nor plotting packages.

The full Table XI command checks a traced CUDA launch, warms up with three
proofs at 2²⁰ constraints, and measures ten verified proofs per size at 2¹⁸
through 2²¹. It reports the arithmetic mean of the `spartan_prove` timer in
seconds. The quick command verifies one timed proof at 2¹⁸. Choose the GPU,
CPU affinity and number of Cilk workers with `SHOCKWAVE_GPU`,
`SHOCKWAVE_CPU_AFFINITY` and `SHOCKWAVE_WORKERS`. The defaults are GPU 0, CPUs
0–7 and eight workers.

Read `results/run/tab_shockwave_gpus.csv` and `results/run/comparison.txt`.
Each invocation retains the individual samples, proof logs, and metadata
under `tab_shockwave_gpus_runs/` in its results directory. Quick runs use
`results/quick/`. The guide's thorough RTX 5080 run can be repeated with a
single GPU. Each of the three other published columns needs its named device.
[Paper Table XI](results/expected/tab_shockwave_gpus.csv) ·
[RTX 5080 reference samples](reference-results/shockwave-rtx5080/README.md)

## Check the other workloads

```bash
rustup toolchain install 1.95
scripts/setup_full.sh --no-inputs
scripts/verify_workloads.sh
scripts/verify_workloads.sh merkle
```

The bounded gate checks Orion, Plonky3, NTT, Merkle, SumCheck, and both forms
of MSM. It validates results against references and checks CUDA launches. Its
logs are in `results/verify/`. It stops on the first failure. The MSM gate
uses small deterministic inputs. The full table uses the larger inputs
prepared below.

## Run the workload experiments

```bash
scripts/setup_full.sh
python3 -m venv .venv
.venv/bin/pip install pandas matplotlib numpy
./run_quick.sh
./run_all.sh
./run_all.sh tab_ntt fig_memory
```

`setup_full.sh` fetches the pinned baselines, builds ICICLE's open-source CPU
backend and Zeknox, and prepares the MSM inputs. Baseline patches are applied
to separate worktrees under `deps/third_party/`. Set `CPP_MSM_SRC` to copy
twisted-Edwards vectors from a hydrated cpp-msm checkout. To use previously
fetched vectors, set `CPP_MSM_INPUTS` to the directory printed by
`scripts/fetch_msm_inputs.sh`.

`run_all.sh` writes CSVs, per-experiment logs, a paper comparison, and LaTeX
tables under `results/run/`. It renders figures when their inputs are
available. It returns a failing status if a selected experiment or an
applicable plot fails. `run_quick.sh` uses smaller sweeps or fewer trials
where supported and writes under `results/quick/`. Shockwave's end-to-end
figure retains its full-size warmups even in quick mode. `fig_memory` can
build its own prover.

The baseline CUDA builds use the requested `CUDA_ARCH` where supported. The
default for Bellperson and the standalone Poseidon GPU comparison is
`sm_120`. Set it for the installed GPU when running on a different
architecture. The pinned compiler separately uses `CUDAABI_TARGET` for
embedded PTX, defaulting to `sm_80`. Some third-party baselines have their
own architecture constraints.

Render the available figures from the published CSVs with
`scripts/plot_all.sh results/expected figures/expected`. To render the GPU
utilization figure from new measurements, run
`./run_all.sh fig_ntt_ablation fig_hw_util`. This optional run requires Nsight
Compute and GPU performance-counter access. The chart uses SM throughput as
a percentage of peak and DRAM bandwidth in GB/s.

## Measurement and validation scope

| Result | Command | Protocol and validation |
| --- | --- | --- |
| Shockwave Table XI | `./run_all.sh tab_shockwave_gpus` | Mean of ten verified proofs per size. The RTX 5080 reference and a full Linux rental run are available. |
| End-to-end Shockwave | `./run_all.sh fig_end2end_shockwave` | The direct per-row Ligero runner emits minimum and mean CSVs. The figure uses the minimum. This preset enables NTT deferred synchronization and defaults to six Cilk workers. A quick sweep ran on the Linux rental. |
| End-to-end Orion | `./run_all.sh fig_end2end_orion` | The runner records one timing per size and variant. It checks GKR, Reed–Solomon, Merkle, FRI, and polynomial commitments. A quick sweep ran on the Linux rental. |
| End-to-end Plonky3 | `./run_all.sh fig_end2end_plonky3` | Median of three trace-generation plus proving measurements. A quick sweep ran on the Linux rental. |
| Hyrax SumCheck | `./run_all.sh fig_sumcheck` | Minimum of the `spark_hyrax` phase from the Shockwave runs. The rental quick sweep includes serial values at 2¹⁶ and 2¹⁸. |
| NTT and NTT ablation | `./run_all.sh tab_ntt fig_ntt_ablation` | Full Table VII and a quick ablation ran on the Linux rental. The ablation uses BN254 with batch 20. |
| Merkle | `./run_all.sh tab_merkle` | The GPU Poseidon columns use eight 64-bit words per leaf. The original benchmark recorded a median of 60 trials per cell. The earlier rental used a four-word GPU driver. Its measured GPU Poseidon values describe that earlier protocol. |
| MSM and lowering ablation | `./run_all.sh tab_msm tab_sumcheck_lowering` | Full tables ran on the Linux rental. Table IX timings include the published CPU twisted-Edwards columns. The correctness gate also covers its GPU implementation. |
| GPU utilization and memory optimizations | `./run_all.sh fig_hw_util fig_memory` | The utilization figure uses hardware counters. The memory figure uses the mean `spartan_prove` timer and the end-to-end Shockwave preset. These figures were outside the Linux rental timing sweep. |

The paper values in `results/expected/` are the published comparison data.
The figure commands describe the measurements produced by this checkout.
The published Shockwave GPU series in Figure 4(a) used a batched-NTT
projection. The artifact measures the direct per-row prover.
In particular, the direct Shockwave figure and the Table XI sweep use
different presets and summary statistics. Table XI disables NTT deferred
synchronization and defaults to eight workers.

The ICICLE CPU SumCheck series is recorded. The GPU baselines require the
separately distributed CUDA backend. The Linux rental could not use that
backend, so the scripts used the recorded paper values. Generated CSVs label
the source of each fallback value, and the plots and comparisons distinguish
recorded values from live measurements. Developer-effort hours and the
paper's codebase characterizations are reporting artifacts. The optional
`./run_all.sh tab_loc` command provides a rough source inventory.

## Compiler modes and knobs

| Mode | Use |
| --- | --- |
| `clang++ -fzera` | Mixed CPU/GPU Shockwave, Orion, Plonky3, Merkle, SumCheck, and twisted-Edwards MSM correctness checks. Include `<zera.h>` for the paper loop and reducer spellings. |
| `clang++ -fopencilk` | CPU Cilk implementations and the C++ side of the handwritten Shockwave CUDA control. |
| `clang++ -ftapir=cuda` | Short-Weierstrass MSM and NTT. The NTT uses GPU-targeted `forall` for nested lowering and `tile_alloc` for shared memory. The `scripts/zera-cuda-cxx` helper selects the installed runtime and the build toolkit. |

| Setting | Effect |
| --- | --- |
| `ZERA_GPU_WORKERS`, `ZERA_GPU_CPUS` | End-to-end and memory-figure GPU placement. Defaults are six workers on CPUs 0–5. |
| `SHOCKWAVE_VARIANTS` | Run a subset of the end-to-end Shockwave variants. |
| `ORION_SIZES` | Override the Orion size list. |
| `MSM_INPUTS`, `CPP_MSM_INPUTS` | Weierstrass input directory and twisted-Edwards test-data directory. |
| `SKIP_BUILD=1` | Reuse existing experiment binaries. |

The archived launchers under `zera-benchmarks/` use `env.legacy.sh`. The
compiler checkout documents the separate historical OpenCilk reference.
