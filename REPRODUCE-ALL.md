# Zera artifact evaluation

This workflow builds and checks Zera, runs the three Figure 4 benchmarks
and Table XI, and evaluates NTT, Merkle construction, and MSM. Shockwave
and Plonky3 verify every timed proof. The standalone Orion benchmark
times computation through FRI commitments and checks components separately.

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
| CPU and memory | Eight available CPU cores for Table XI and 20 available logical CPUs for the Figure 4 multicore configurations. The reference workstation used an Intel Core Ultra 7 265F and 64 GB RAM. |
| Disk | Allow 30 GB of free space for source, build directories, sources fetched during the build, and outputs. |
| Software | CUDA 12.9, Clang 18, GCC 13 for handwritten CUDA, CMake, Ninja, Git, Python 3.10 or later, and `taskset`. Rust is installed with rustup for Figure 4(a) and Plonky3. |
| Network | GitHub SSH read access to the workload and compiler repositories. HTTPS access to GitHub, its release-asset hosts, the Rust toolchain distribution server, and crates.io. |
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
[Compiler build and checks](https://github.com/bass-research-group/zera-compiler/blob/850a544384cbbcbfdf5ce7537528e1daaefba9b9/cilk-kitsune/ARTIFACT.md)

## Shockwave Figure 4(a)

From the workload root, after installing the pinned compiler, initialize
the Rust Shockwave BN254 reference and its LCPC submodule. Install the Rust
nightly used for the reference build. The runner uses the recovered Cargo
lockfile with `--locked`.

```bash
git submodule update --init --recursive --depth 1 baselines/shockwave-rs
rustup toolchain install nightly-2025-04-28 --profile minimal
```

Choose six available CPU IDs for `ZERA_GPU_CPUS` if CPUs 0–5 are outside
your allowed affinity. Choose the GPU with `CUDA_VISIBLE_DEVICES` if the
host has more than one. Run on an idle host. The default CPU and Rust
parallel configurations use 20 OpenCilk workers and 20 Rayon threads,
respectively. The two serial configurations use one worker each.

```bash
set -o pipefail
mkdir -p results
figure_results=$(mktemp -d "$PWD/results/fig4a.XXXXXX")
RESULTS="$figure_results" ZERA_PY=python3 ZERA_QUICK=0 \
  experiments/fig_end2end_shockwave.sh 2>&1 | tee "$figure_results/run.log"
cat "$figure_results/fig_end2end_shockwave.csv"
```

The full run measures C++ serial, Zera CPU, handwritten CUDA, Zera GPU,
Rust serial, and Rust multicore. Each configuration runs three warm-up
proofs at 2²⁰ and ten fresh processes at each of 2¹⁶ through 2²¹.
The timer covers proof generation. Setup, circuit commitment, and
verification run separately. Each process verifies its proof, and the
runner checks for a verification timing and successful exit before
recording the sample.

Expect six rows in `fig_end2end_shockwave.csv` and 360 individual
samples in `fig_end2end_shockwave_raw.csv`. The main CSV reports the
minimum per configuration and size, and `fig_end2end_shockwave_mean.csv`
reports the means. All output comes from direct measurements. Compare
the curves with the published values and account for differences in
CPU speed, worker placement, and GPU power limit. Allow about 90 minutes
for the full sweep after compiler installation on a comparable system.

For a shorter check, use a fresh results directory and set
`ZERA_QUICK=1` to measure two proofs each at 2¹⁶ and 2¹⁸ after the same
warm-ups. To select configurations, set `SHOCKWAVE_VARIANTS` to a
space-separated list using `serial`, `zera_cpu`, `cuda`, `zera_gpu`,
`rust`, and `rust-serial`.

[Published Figure 4(a) values](results/expected/fig_end2end_shockwave.csv) ·
[RTX 5080 Figure 4(a) rehearsal](reference-results/shockwave-rtx5080/README.md#figure-4a-rtx-5080-rehearsal) ·
[Rust and LCPC pins](third_party/versions.lock) ·
[Recovered Rust dependency lock](patches/locks/shockwave-rs/Cargo.lock)

## Orion Figure 4(b)

Run this benchmark after installing the pinned compiler. It measures five
phases of the standalone Orion drivers on synthetic layered circuits.
The phases are GKR, Reed–Solomon encoding, Merkle commitment, virtual
polynomial oracle evaluation, and FRI folding and commitments. The
timed path ends at the FRI commitments. Separate component checks run
before the sweep and include a CUDA kernel launch check.

Each configuration reports the mean of three timed repetitions per size
after two warm-up repetitions. The full run covers six circuit widths
from 2¹⁶ to 2²¹. Allow about 45 minutes on the rehearsed RTX 5080 system.
Serial times depend strongly on core placement on hybrid CPUs.

```bash
set -o pipefail
mkdir -p results
orion_results=$(mktemp -d "$PWD/results/orion.XXXXXX")
RESULTS="$orion_results" ZERA_QUICK=0 \
  experiments/fig_end2end_orion.sh 2>&1 | tee "$orion_results/run.log"
cat "$orion_results/fig_end2end_orion.csv"
```

Expect six CSV rows with timings in seconds for the OpenMP and Zera CPU
drivers at one and 20 workers and the Zera GPU driver at 20 workers. The
runner records the phase breakdowns in `fig_end2end_orion.log` and the 11
component check results in `fig_end2end_orion_verify.txt`. At 2²¹, the RTX
5080 rehearsal measured 0.559 s on the GPU, 28.4× faster than OpenMP and
10.9× faster than Zera CPU, both with 20 workers.
[Published Figure 4(b) values](results/expected/fig_end2end_orion.csv) ·
[RTX 5080 rehearsal](reference-results/figure4bc-rtx5080/README.md)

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

### Plonky3 Figure 4(c)

The benchmark measures trace generation plus proof generation for the
BabyBear Keccak AIR with SHA-256 commitments. It verifies each timed proof
after collecting the time. The full sweep covers 512 through 16,384 Keccak-f
permutations, corresponding to 2¹⁴ through 2¹⁹ padded AIR trace rows in
Figure 4(c). The parallel configurations use 20 workers. Allow about
30 minutes after building the executables on the rehearsed RTX 5080
system. Core placement and CUDA cache state affect the timings.

```bash
set -o pipefail
mkdir -p results
plonky_results=$(mktemp -d "$PWD/results/plonky3.XXXXXX")
RESULTS="$plonky_results" ZERA_QUICK=0 \
  experiments/fig_end2end_plonky3.sh 2>&1 | tee "$plonky_results/run.log"
cat "$plonky_results/fig_end2end_plonky3.csv"
```

Expect 30 rows across six sizes and five configurations. Each row records
three verified samples and their median, for 90 timed proofs in total.
The proof and timing log is `fig_end2end_plonky3.log` in the same directory.
Set `ZERA_QUICK=1` in a fresh results directory for the two-size check
at 512 and 2,048 permutations. The runner checks that the GPU launches
the CUDA trace generation, coset FFT, and SHA-256 kernels.

The GPU executable uses explicit CUDA allocations for device buffers
and the standard C++ allocator for host data. The RTX 5080 rehearsal
measured a largest-size GPU median of 3.63 s, compared with 2.86 s in the
paper. The GPU led both multicore CPU baselines at all six sizes, with
speedups of 1.85× to 2.85× over the faster baseline.
[Reference protocol and timings](results/expected/fig_end2end_plonky3.md) ·
[RTX 5080 rehearsal](reference-results/figure4bc-rtx5080/README.md)
