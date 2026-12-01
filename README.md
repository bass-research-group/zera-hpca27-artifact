# zera-hpca27-artifact

Artifact for our HPCA'27 paper, *Scalable Zero-knowledge Proof Made Easy*. This
part reproduces the library comparisons in Tables VII (NTT), VIII (Merkle tree)
and IX (MSM).

The paper's numbers were measured on nezha: an RTX 5080 (sm_120, 16 GB), an
Intel Core Ultra 7 265F (20 cores) and CUDA 12.9.

## Layout

| Path | Contents |
|---|---|
| `baselines/` | The baseline libraries as submodules, pinned to the commits we measured: cuZK, bellperson, ICICLE, sppark, Zeknox, and Yrrid (GPU MSM and twisted-Edwards CPU MSM) |
| `patches/` | Benchmark drivers and build fixes added to the baselines (applied by `scripts/setup_baselines.sh`) |
| `zera-benchmarks/` | The Zera drivers and the ICICLE comparison drivers (see `zera-benchmarks/PROVENANCE.md`), plus the Poseidon Merkle tree comparison and the `cpp-msm` MSM harness |
| `harness/` | One script per table, and `collect.py`, which prints the results next to the paper's values |
| `reference-results/` | Raw logs from the paper's runs, where we have them |
| `scripts/` | Setup: baselines and patches, the ICICLE build, the MSM inputs |

## Shockwave and the native Zera compiler

For Table XI, build the pinned Clang 19 compiler and run the vendored prover on one NVIDIA GPU. The guide includes the commands for a fresh checkout, a quick verified proof, the full RTX 5080 sweep and the test machine specifications. [Shockwave quick start](REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi)

## Full reproduction: every table and figure

`REPRODUCE-ALL.md` describes a second set of scripts that regenerates every
measured table and figure in the paper, including the end-to-end Shockwave,
Orion and Plonky3 figures, the sumcheck, NTT-ablation, hardware-utilization
and memory-optimization figures, and the columns of Tables VII–IX marked
*missing* below (cuZK/bellperson/Zera BLS12-381 NTT, Zera Goldilocks NTT,
Zera Poseidon CPU, Yrrid GPU MSM, Zera WS GPU/CPU MSM).

```bash
scripts/setup_full.sh             # baselines (from baselines/), ICICLE, MSM inputs
scripts/fetch_compilers.sh && scripts/build_compilers.sh  # native Shockwave compiler
# See REPRODUCE-ALL.md for the legacy compiler setup used by the other experiments.
./run_all.sh                      # all experiments, then plots and run/paper ratios
./run_all.sh tab_ntt fig_memory   # a subset; see experiments/
```

Its experiments live in `experiments/`, sources in `src/`, recorded paper values
in `results/expected/`, and the configuration in `env.sh`.

## Reproducing Tables VII, VIII and IX

### 1. Requirements

- **GPU and drivers:** an NVIDIA GPU with CUDA 12.x. The paper used an RTX 5080
  (sm_120) with CUDA 12.9 and driver 580. Some baselines don't build or run on
  pre-Volta GPUs.
- **CPU and memory:** a multicore x86-64 CPU (the paper used 20 cores), and
  about 16 GB of free host memory. The largest inputs are 2^21 points.
- **Build tools:** CMake, g++ 11+, clang++, Python 3, `git-lfs`, and Rust via
  rustup. The scripts build with `cargo +1.93.1`, so run
  `rustup toolchain install 1.93.1` first.
- **The Zera compiler,** needed for the Zera columns. This is the OpenCilk
  front end (`ma-chengyuan/opencilk-project`) plus the Kitsune/Zera back end
  (`ma-chengyuan/kitsune`) and its `ock++.py` driver; see
  `bass-research-group/zera-compiler`. Zera's CPU columns need this front end,
  not stock OpenCilk. Stock OpenCilk 19.1.7 builds `cpp-msm --impl zera`, but
  the binary crashes, because its scan reducer spawns inside a reduce callback.

### 2. Get the code and the baselines

```bash
git clone git@github.com:bass-research-group/zera-hpca27-artifact.git
cd zera-hpca27-artifact
scripts/setup_baselines.sh   # submodules at the pinned commits, benchmark patches, Cargo.lock files
scripts/build_icicle.sh      # ICICLE's open-source part (BN254), used by the Zera BN254 drivers
scripts/fetch_msm_inputs.sh  # Table IX twisted-Edwards test vectors (Git LFS, about 2 GB)
```

`setup_baselines.sh` is safe to rerun. If you already have a `cpp-msm`
checkout with its LFS data, use `scripts/fetch_msm_inputs.sh /path/to/cpp-msm`
to copy the inputs instead of downloading them.

### 3. Configure

```bash
cp harness/env.example.sh harness/env.sh
```

Edit `harness/env.sh`:

| Variable | Meaning |
|---|---|
| `CUDA_HOME`, `CUDA_ARCH` | CUDA toolkit and target GPU (e.g. `sm_120`) |
| `OPENCILK_PATH`, `KITSUNE_PATH`, `ZERA_OCK` | Zera compiler: OpenCilk front-end build, Kitsune build, `ock++.py` |
| `KITBUILD_NTT`, `ZERA_NTT_PTX_ARCH` | Kitsune build and PTX target for the Zera NTT driver (`-ftapir=cuda`) |
| `ICICLE_ROOT`, `ICICLE_BUILD` | ICICLE sources and build (defaults match `scripts/build_icicle.sh`) |
| `CPP_MSM_INPUTS` | Printed by `scripts/fetch_msm_inputs.sh` |
| `RUST_TOOLCHAIN`, `NUM_THREADS` | Rust toolchain; CPU threads for the CPU columns (paper: 20) |

### 4. Run

Run each table on an otherwise idle machine, because the timings are wall-clock.

```bash
export RUN_ID=$(hostname -s)-$(date +%Y%m%d)
harness/table7_ntt.sh      # Table VII: NTT, GPU, 2^18..2^21
harness/table8_merkle.sh   # Table VIII: Merkle trees, BN254, 2^18..2^21
harness/table9_msm.sh      # Table IX: MSM, 2^18..2^20
harness/collect.py results/$RUN_ID --csv results/$RUN_ID/summary.csv
```

The first run of each column compiles its baseline, which takes a while
(bellperson and cuZK compile CUDA kernels). Later runs reuse the builds in
`work/`.

You can narrow a run in three ways:

- **Columns:** `COLUMNS=` takes a comma-separated list of the column IDs below.
- **Sizes:** `SIZES="18 19"` limits the input sizes (log2).
- **Repeats:** `TRIALS`, `REPEATS` and `WARMUP_LOG` adjust repeat counts where
  a driver supports them.

```bash
COLUMNS=bn254_b1.sppark,bn254_b1.zera SIZES=18 harness/table7_ntt.sh
```

### 5. Read the results

Each table script writes the following under `results/<run id>/<table>/`:

- `rows.csv`, one row per column and size: `table,column,log_n,ms,status,source`;
- one `<column>.log` per column (the build and run output);
- `<column>.raw` where a driver's output is parsed.

`collect.py` prints every table in the paper's layout. Each cell shows the
paper's value, the measured value and the ratio of measured to paper. Columns
without a measurement show their status:

| Status | Meaning |
|---|---|
| `ok` | measured |
| `failed` | the build or run failed; the log path is given |
| `missing` | the paper's driver for this column was not found (see Column status) |
| `skipped` | left out on purpose (the ICICLE baselines, below) |

`reference-results/` holds raw logs from the paper's runs for the columns
where we have them.

**ICICLE baseline columns** (Table VII BN254 ICICLE, Table VIII BLAKE3 ICICLE)
are skipped by default. They need ICICLE's CUDA backend, which Ingonyama
distributes separately from the open-source repository. To run them, install
the backend, set `ICICLE_BACKEND_INSTALL_DIR`, and pass `WITH_ICICLE=1`.

### Column IDs

| Table | Column IDs |
|---|---|
| VII | `bn254_b1.{sppark,icicle,zera}`, `bn254_b16.{sppark,icicle,zera}`, `bls12_381_b16.{sppark,cuzk,bellperson,zera}`, `goldilocks_b16.{sppark,zeknox,zera}` |
| VIII | `blake3_gpu.{icicle,zera}`, `poseidon_gpu.{zeknox,zera}`, `poseidon_cpu.{zeknox,zera}` |
| IX | `bls12_377_gpu.{yrrid,cuzk,sppark,zera}`, `bls12_381_gpu.{cuzk,bellperson,sppark,zera}`, `bls12_377_cpu.{sppark,zera}`, `bls12_377_te_cpu.{yrrid,zera}` |

## Column status

- **traced**: the paper's driver and settings were found and are what the
  harness runs. The reference logs match the paper.
- **partial**: the driver was found, but either a setting is inferred or the
  paper's raw output was not found.
- **missing**: the driver for the paper's number was not found. The harness
  records the column as missing.

### Table VII (NTT, GPU)

| Column | Status | Driver |
|---|---|---|
| BN254 b1: sppark | traced | `sppark/poc/ntt-cuda` bench `ntt`, `NTT/kernel/2**k` |
| BN254 b1/b16: Zera | partial | `ntt/zera_ntt_batched.cpp`. Values match the paper's source table; the raw logs were not found. Zera was built with a separate Kitsune build (`KITBUILD_NTT`). |
| BN254 b1/b16: ICICLE | partial, skipped by default | `ntt/ntt_icicle_bench.cpp`; needs ICICLE's CUDA backend |
| BN254 b16, BLS12-381 b16: sppark | partial | `ntt_batch` bench, 16 transforms, 1 stream |
| Goldilocks b16: sppark | traced | `ntt_batch` bench, `gl64` |
| Goldilocks b16: Zeknox | partial | `wrappers/rust/examples/ntt_bench.rs --batches 16`, `device_med_ms` |
| BLS12-381 b16: cuZK, bellperson, Zera; Goldilocks b16: Zera | missing | |

### Table VIII (Merkle tree, BN254)

| Column | Status | Driver |
|---|---|---|
| Poseidon GPU: Zeknox, Zera | traced | `merkle-poseidon-vs-zeknox` (`build.sh`, `run.py`). The reference summary matches the paper. |
| BLAKE3 GPU: ICICLE | partial, skipped by default | Needs ICICLE's CUDA backend. `merkle/icicle_merkle.cpp` with its size set to 2^k leaves of 128 elements. The leaf mapping is inferred from the paper's linear scaling. |
| BLAKE3 GPU: Zera | partial | `merkle/zera_merkle_paper.cpp`. Each row is the sum of two tree builds, and how they map to the paper's input sizes is not confirmed. |
| Poseidon CPU: Zeknox | partial | `native/tests/bench_merkle_cpu.cpp --hash poseidon_bn128`, with 8-word leaves (inferred) |
| Poseidon CPU: Zera | missing | |

### Table IX (MSM)

| Column | Status | Driver |
|---|---|---|
| BLS12-381 WS GPU: bellperson | traced | `bellperson` `examples/msm_bench.rs` (patch), median of 50 |
| BLS12-377 WS CPU: sppark | traced | `sppark/poc/msm-cpu` (patch), 20 threads, median. The reference log reproduces the paper exactly. |
| BLS12-377 TE CPU: Yrrid, Zera | traced | `cpp-msm --impl yrrid` (g++/OpenMP) and `--impl zera` (OpenCilk), mean of 10 |
| BLS12-381 WS GPU: sppark | partial | `poc/msm-cuda` bench `msm`, Criterion lower bound. Only 2^20 and 2^21 were confirmed. |
| BLS12-377 WS GPU: cuZK | traced | `test/BLS377/run_msm_bench.sh` (patch), median of 10. The reference medians (30.4, 25.8, 21.4 ms) are within 3% of the paper. |
| BLS12-377 WS GPU: sppark | partial | same bench with `bls12_377`; the paper's run was not found |
| BLS12-381 WS GPU: cuZK | n/a | fails on sm_90+ GPUs (× in the paper) |
| BLS12-377 WS GPU: Yrrid | missing | the source is `baselines/yrrid-msm-gpu` (unverified); no run setup was found |
| WS GPU and WS CPU: Zera | missing | |
