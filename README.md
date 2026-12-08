# Zera HPCA 2027 artifact

This artifact accompanies *Scalable Zero-knowledge Proof Made Easy*. It
builds the pinned Zera compiler, checks CPU and CUDA execution, and runs
Shockwave, Orion, Plonky3, and NTT measurements.

[Start the artifact evaluation](REPRODUCE-ALL.md)

Use an x86-64 Linux machine with an NVIDIA GPU and the CUDA 12.9 toolkit.
One RTX 5080 with 16 GiB is sufficient for the reference workflow. The guide
gives the setup commands, approximate run times, expected output, and reference
data.

| Evaluation step | Expected output |
| --- | --- |
| Build the pinned compiler | Zera Clang, OpenCilk, and the CUDA runtime in `deps/zera` |
| Run the compiler smoke tests | Passing CPU reducer and CUDA execution checks |
| Run the quick Shockwave check | One timed and verified proof at 2¹⁸ constraints |
| Run the Shockwave Table XI sweep | Four mean proof times, backed by 40 verified proofs and their logs |
| Run the Shockwave Figure 4(a) comparison | Six direct timing curves and 360 verified prover samples |
| Run the Orion Figure 4(b) comparison | Five timed configurations through FRI commitments and 11 separate component checks |
| Run the Plonky3 Figure 4(c) comparison | Five timing curves backed by 90 verified proofs |
| Check workload correctness | Reference checks for NTT, Merkle construction, MSM, and Plonky3 |
| Time the Zera NTT kernels | 16 live timings for the Zera columns in Table VII |

[Workload checks and timings](REPRODUCE-ALL.md#additional-workload-evaluation) ·
[Compiler revision](third_party/versions.lock) ·
[Table XI values](results/expected/tab_shockwave_gpus.csv) ·
[RTX 5080 sample data](reference-results/shockwave-rtx5080/README.md) ·
[License](LICENSE)
