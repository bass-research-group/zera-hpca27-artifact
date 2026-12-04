# Zera artifact evaluation

This workflow builds Zera, checks the installed compiler, and reproduces the
Shockwave Table XI timing protocol on one NVIDIA GPU. The additional
workload steps cover NTT, Merkle construction, MSM, and Plonky3. The
Shockwave prover generates its BN254 R1CS instances at run time. The runner verifies every timed proof.

## Access and requirements

Use the workload checkout identified in the evaluation submission. To obtain
it from GitHub, use the repository read access provided for evaluation. The
workload lockfile selects the compiler revision for the build.

```bash
git clone --branch main git@github.com:bass-research-group/zera-hpca27-artifact.git
cd zera-hpca27-artifact
git rev-parse HEAD
```

| Item | Requirement |
| --- | --- |
| Operating system | x86-64 native Linux. The reference workflow uses Ubuntu 24.04. |
| GPU | One NVIDIA RTX 5080 with 16 GiB for the reference run. The NVIDIA driver must support CUDA managed-memory advice and prefetch. |
| CPU and memory | Eight available CPU cores for the reference proof runs. The reference workstation used an Intel Core Ultra 7 265F and 64 GB RAM. |
| Disk | Allow 30 GB of free space for source, build directories, sources fetched during the build, and outputs. |
| Software | CUDA 12.9, Clang 18, CMake, Ninja, Git, Python 3.10 or later, and `taskset`. |
| Network | GitHub SSH read access to the workload and compiler repositories. HTTPS access to GitHub and its release-asset hosts for pinned build dependencies. |
| Timing environment | Run on an idle GPU and use a fixed CPU affinity. Record the GPU model, driver, and configured power limit. |

A clean Linux build of the native compiler took about 18 minutes with 20
parallel jobs in a previous rehearsal. Allow more time with fewer jobs. The
first Shockwave command also builds the prover. After builds, allow about
two minutes for the quick check and about three to seven minutes for the full
sweep on the rehearsed RTX 5080 systems.

[Compiler pin](third_party/versions.lock) ·
[Reference hardware and software](reference-results/shockwave-rtx5080/README.md)

## Native compiler and Shockwave Table XI

Run the commands from the workload repository root in Bash. On Ubuntu 24.04,
after installing the NVIDIA driver and CUDA toolkit, install the host packages
below. In a root container, run `apt-get` directly.

```bash
sudo apt-get update
sudo apt-get install clang-18 lld-19 libomp-18-dev g++ make cmake ninja-build \
  git python3 pkg-config libgmp-dev libssl-dev zlib1g-dev libzstd-dev curl \
  ca-certificates util-linux
```

Set `CUDA_HOME` to the CUDA 12.9 installation. Choose `JOBS` to fit the
machine's CPU quota and memory. The build installs Clang and its runtimes
under `deps/zera`.

```bash
export CC=clang-18 CXX=clang++-18 CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export LLVM_USE_LINKER=lld-19 JOBS=4
nvcc --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total,power.limit --format=csv
taskset -pc "$$"

scripts/fetch_compilers.sh
scripts/build_compilers.sh
deps/zera/bin/clang++ --version
deps/zera/bin/clang++ -print-resource-dir
```

Set `ZERA_PREFIX` to the absolute install path to use an existing build of
the pinned compiler. Keep the pinned compiler checkout available for the
smoke test fixtures.

### Check the installation

```bash
scripts/smoke_compiler.sh --cpu
scripts/smoke_compiler.sh
```

The CPU check prints `Reducer smoke test passed`. The CUDA suite checks
launch traces and includes a batched BN254 NTT check against a reference
implementation. The NTT check downloads pinned headers. The smoke commands
print their log directories under `deps/compiler-smoke/smoke/`.

### Run one verified Shockwave proof

The reference settings use GPU 0 and eight workers pinned to CPUs 0–7. If
the affinity reported above differs, set `SHOCKWAVE_CPU_AFFINITY` to eight
available core IDs. Set `SHOCKWAVE_GPU` to the selected GPU index or UUID.

```bash
set -o pipefail
mkdir -p results
quick_results=$(mktemp -d "$PWD/results/table-xi-quick.XXXXXX")
RESULTS="$quick_results" ZERA_PY=python3 ZERA_QUICK=1 \
  experiments/tab_shockwave_gpus.sh 2>&1 | tee "$quick_results/run.log"
cat "$quick_results/tab_shockwave_gpus.csv"
```

Expect one row with `log2_constraints=18`, `runs=1`, and `mode=quick`. The
runner checks a separate CUDA launch trace and verifies the timed proof.

### Measure Table XI

```bash
set -o pipefail
mkdir -p results
table_results=$(mktemp -d "$PWD/results/table-xi.XXXXXX")
RESULTS="$table_results" ZERA_PY=python3 ZERA_QUICK=0 \
  experiments/tab_shockwave_gpus.sh 2>&1 | tee "$table_results/run.log"
cat "$table_results/tab_shockwave_gpus.csv"
```

The full run checks a CUDA launch, warms up with three proofs at 2²⁰
constraints, and starts ten fresh prover processes at each of 2¹⁸ through
2²¹. The output is the arithmetic mean time in seconds inside
`spartan_prove` for each size. The verifier runs separately for each
proof. The runner checks that the runtime libraries resolve under the
selected compiler prefix.

### Expected results

| Constraints | Paper RTX 5080 mean (s) | Reference rehearsal mean (s) |
| ---: | ---: | ---: |
| 2¹⁸ | 0.301 | 0.2739 |
| 2¹⁹ | 0.406 | 0.3741 |
| 2²⁰ | 0.576 | 0.5647 |
| 2²¹ | 0.904 | 0.9112 |

Expect four rows with `runs=10` and `mode=full`, with one mean for the
selected GPU at each size. Absolute timings vary with the host CPU, GPU
power limit, software versions, and Cilk worker placement. Use the paper
column for your GPU model and compare the size trend. Repeat the sweep on each named GPU to collect all Table XI columns. The reference rehearsal records its compiler
revision, hardware, and per-proof samples.

The run folder under `tab_shockwave_gpus_runs/` contains `metadata.json`,
`samples.csv`, `summary.json`, the launch trace, and all proof logs. For
a repeat run, create a fresh results directory using the command above.

[Published Table XI](results/expected/tab_shockwave_gpus.csv) ·
[Reference measurements](reference-results/shockwave-rtx5080/README.md) ·
[Compiler build and checks](https://github.com/bass-research-group/zera-compiler/blob/main/cilk-kitsune/ARTIFACT.md)

## Additional workload evaluation

Run these steps from the artifact root after installing the pinned compiler.
Install Rust through rustup for the Plonky3 Rust executable. Setup downloads
pinned baseline source and builds the host reference libraries. The bounded
checks generate their inputs locally.

```bash
rustup toolchain install 1.95
scripts/setup_full.sh --no-inputs
```

### Check workload correctness

```bash
mkdir -p results
check_results=$(mktemp -d "$PWD/results/workload-checks.XXXXXX")
RESULTS="$check_results" scripts/verify_workloads.sh ntt merkle msm plonky3
```

Expect `PASS ntt`, `PASS merkle`, `PASS msm`, and `PASS plonky3`.
The logs in the results directory record the reference comparisons and
kernel-launch checks.

| Workload | Validated output |
| --- | --- |
| NTT | BN254, BLS12-381, and Goldilocks transforms against a CPU reference |
| Merkle | BLAKE3 and Poseidon roots against CPU references |
| MSM | Short-Weierstrass and twisted-Edwards results against reference points |
| Plonky3 | Verified BabyBear Keccak AIR proofs and a GPU low-degree extension reference check |

### Measure Zera NTT timings for Table VII

The correctness step builds the native NTT binaries under
`build/tab_ntt_native/`. Time those binaries at the four Table VII sizes.
The results are milliseconds per batched call.

```bash
set -o pipefail
mkdir -p results
ntt_results=$(mktemp -d "$PWD/results/ntt-zera.XXXXXX")
RESULTS="$ntt_results" ZERA_PY=python3 ZERA_QUICK=0 SKIP_BUILD=1 \
  experiments/tab_ntt.sh --zera-only 2>&1 | tee "$ntt_results/run.log"
cat "$ntt_results/tab_ntt_raw.csv"
```

Expect 16 rows for sizes 2¹⁸ through 2²¹. Each size has BN254 with batches
1 and 16, BLS12-381 with batch 16, and Goldilocks with batch 16. Each row
reports the mean of 20 calls. For example, at 2¹⁸ the published Zera
means are 0.11, 1.36, 1.82, and 0.31 ms, respectively. The Linux RTX 5080
rehearsal measured 0.117, 1.423, 2.034, and 0.303 ms for those cases.
[Table VII reference values](results/expected/tab_ntt.csv)

### Time verified Plonky3 proofs

The benchmark measures trace generation plus proof generation for the
BabyBear Keccak AIR with SHA-256 commitments. It verifies each timed proof
after collecting the time. The quick configuration uses 512 and 2,048
Keccak-f permutations. The parallel configurations use 20 workers. Run on
an idle host with 20 available CPU cores for comparison with the reference
configuration. The output includes three individual samples and their
median for each C++ and Rust configuration.

```bash
set -o pipefail
mkdir -p results
plonky_results=$(mktemp -d "$PWD/results/plonky3.XXXXXX")
RESULTS="$plonky_results" ZERA_PY=python3 ZERA_QUICK=1 \
  experiments/fig_end2end_plonky3.sh 2>&1 | tee "$plonky_results/run.log"
cat "$plonky_results/fig_end2end_plonky3.csv"
```

Expect ten rows across the two sizes and five configurations. The proof
and timing log is `fig_end2end_plonky3.log` in the same directory.
For the full sweep from 512 through 16,384 permutations, create a fresh
results directory and set `ZERA_QUICK=0`. The GPU executes the CUDA
trace, transform, and commitment paths.
[Reference protocol and timings](results/expected/fig_end2end_plonky3.md)
