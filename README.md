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

## Setup

```bash
git clone <this repo> && cd zera-hpca27-artifact
scripts/setup_baselines.sh       # submodules + patches
scripts/fetch_msm_inputs.sh      # Table IX TE inputs (Git LFS, ~2 GB)
cp harness/env.example.sh harness/env.sh   # then edit the paths
```

`harness/env.sh` sets the CUDA toolkit and GPU architecture, the Zera compiler
(OpenCilk front end, Kitsune build and the `ock++.py` driver), the ICICLE build,
the Rust toolchain, the MSM inputs and the CPU thread count.

You also need:

- **The Zera compiler.** This is the OpenCilk front end
  (`ma-chengyuan/opencilk-project`) plus the Kitsune/Zera back end
  (`ma-chengyuan/kitsune`). See `bass-research-group/zera-compiler`.
- **ICICLE for the ICICLE and Zera BN254 columns.** Build `baselines/icicle`
  with `cmake -S icicle -B build -DCURVE=bn254 -DHASH=ON`. You also need
  ICICLE's CUDA backend, which Ingonyama distributes separately from the open
  source repository. Point `ICICLE_BACKEND_INSTALL_DIR` at it. The Zera drivers
  use ICICLE only for its BN254 field type and its random inputs.
- **Rust (rustup) and CMake.** `scripts/setup_baselines.sh` installs the
  `Cargo.lock` files from the paper's runs.
- **The Zera OpenCilk front end for Zera's CPU columns.** Stock OpenCilk
  (19.1.7) builds `cpp-msm --impl zera`, but the binary crashes. Its scan
  reducer spawns inside a reduce callback, which needs the Zera fork.

## Running

```bash
harness/table7_ntt.sh
harness/table8_merkle.sh
harness/table9_msm.sh
harness/collect.py results/<run id>
```

- **Where results go.** Each script writes `results/<run id>/<table>/rows.csv`
  and keeps one log per column. Set `RUN_ID` to collect several tables under
  one id.
- **Running some columns.** `COLUMNS=bn254_b1.sppark,bn254_b1.zera` runs only
  those columns.
- **Failures.** A column that fails to build or run is recorded as `failed`,
  with its log, and the script moves on to the next column.
- **Columns with no source.** These are recorded as `missing`, with the
  reason.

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
| BN254 b1/b16: ICICLE, Zera | partial | `ntt/ntt_icicle_bench.cpp`, `ntt/zera_ntt_batched.cpp`. Values match the paper's source table; the raw logs were not found. Zera was built with a separate Kitsune build (`KITBUILD_NTT`). |
| BN254 b16, BLS12-381 b16: sppark | partial | `ntt_batch` bench, 16 transforms, 1 stream |
| Goldilocks b16: sppark | traced | `ntt_batch` bench, `gl64` |
| Goldilocks b16: Zeknox | partial | `wrappers/rust/examples/ntt_bench.rs --batches 16`, `device_med_ms` |
| BLS12-381 b16: cuZK, bellperson, Zera; Goldilocks b16: Zera | missing | |

### Table VIII (Merkle tree, BN254)

| Column | Status | Driver |
|---|---|---|
| Poseidon GPU: Zeknox, Zera | traced | `merkle-poseidon-vs-zeknox` (`build.sh`, `run.py`). The reference summary matches the paper. |
| BLAKE3 GPU: ICICLE | partial | `merkle/icicle_merkle.cpp` with its size set to 2^k leaves of 128 elements. The leaf mapping is inferred from the paper's linear scaling. |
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
