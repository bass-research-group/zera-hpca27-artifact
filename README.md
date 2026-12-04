# Zera HPCA'27 artifact

This repository contains the workloads and evaluation scripts for *Scalable
Zero-knowledge Proof Made Easy*. Use the pinned Zera compiler to verify the
workloads, collect new timings, and compare results with the paper. [Reproduction
guide](REPRODUCE-ALL.md)

```bash
git clone --branch main git@github.com:bass-research-group/zera-hpca27-artifact.git
cd zera-hpca27-artifact
```

Start with [the compiler build and Shockwave Table XI](REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi),
then follow the [workload verification](REPRODUCE-ALL.md#check-the-other-workloads)
and [timing runs](REPRODUCE-ALL.md#run-the-workload-experiments) sections.

The primary scripts are `run_quick.sh`, `run_all.sh`, and the experiment drivers
in `experiments/`. The paper values are in `results/expected/`. The raw
reference samples and measurement configurations are in `reference-results/`.
The original benchmark drivers and their provenance are described under
[`zera-benchmarks/`](zera-benchmarks/README.md).

## Earlier per-column harness

The `harness/` scripts provide an alternate per-column interface for parts of
Tables VII–IX. The [main evaluation guide](REPRODUCE-ALL.md) describes the
supported workload suite and its current validation.

To use the per-column interface, build the native compiler first. It uses Rust
1.93.1 for its Rust baselines. From the artifact root, prepare the baseline
submodules and inputs.

```bash
rustup toolchain install 1.93.1
scripts/setup_baselines.sh
scripts/build_icicle.sh
scripts/fetch_msm_inputs.sh
cp harness/env.example.sh harness/env.sh
```

Set `CPP_MSM_INPUTS` in `harness/env.sh` to the directory printed by the input
fetcher. Set `ZERA_PREFIX` if you installed the compiler outside `deps/zera`.
Run a subset with `COLUMNS` and `SIZES`, or run the corresponding table script
in full.

```bash
export RUN_ID="harness-$(date +%Y%m%d-%H%M%S)"
COLUMNS=bn254_b1.sppark,bn254_b1.zera SIZES=18 harness/table7_ntt.sh
harness/collect.py "results/$RUN_ID" --csv "results/$RUN_ID/summary.csv"
```

The scripts write a status for each column. ICICLE GPU columns in this
interface are disabled by default and require the separately distributed CUDA
backend and `WITH_ICICLE=1`. Use `scripts/fetch_msm_inputs.sh /path/to/cpp-msm`
to copy the vectors from a hydrated checkout.
