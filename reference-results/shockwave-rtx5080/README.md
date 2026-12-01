# Table XI RTX 5080 rehearsal

The November 26, 2026 rehearsal recorded 40 verified proofs. The runner confirmed a CUDA kernel launch in a separate traced proof, warmed up three times at 2²⁰ constraints, then ran ten independent processes at each measured size. Each process generated and verified a BN254 Shockwave proof for a synthetic R1CS instance. The table uses the arithmetic mean of `proof_s`, the time inside `spartan_prove`. The CSV also includes the first `spark_hyrax` phase timer from each process. [Per-proof timings](rtx5080-table-xi.csv)

The rehearsal built Shockwave at `f2f455642bbbed4bdc63968c8863bc8058c2f0b4` with Zera Clang 19.1.2 from Kitsune at `fd534b8fc8dcaabc3c2cf04ebe9ffefdf4b347a2`. The build used the per-row Ligero NTT, fused reducers and deferred synchronization, with NTT deferred synchronization disabled. It used `RelWithDebInfo` (`-O2`) and embedded `sm_80` PTX for the driver to JIT. [Rehearsal guide](https://github.com/ma-chengyuan/zksnarks/blob/1b7de0f8de37a32320de9a38aaf254f3ec856056/benchmarks/ARTIFACT.md)

| Component | Rehearsal configuration |
| --- | --- |
| Host | Alienware Aurora ACT1250, x86-64 |
| CPU | Intel Core Ultra 7 265F, 20 cores and 20 threads. The prover used 8 Cilk workers pinned to performance cores 0–7. |
| Memory and storage | 64 GB DDR5, 4 TB WD_BLACK SN850X NVMe SSD, ext4 |
| GPU | NVIDIA GeForce RTX 5080, 16 GB GDDR7 (16,303 MiB reported), compute capability 12.0, 360 W power limit |
| OS | Ubuntu 24.04.2 LTS, Linux 6.11.0-28-generic, glibc 2.39 |
| CUDA | Driver 595.71.05, CUDA toolkit 12.9 (NVCC V12.9.86) |
| Build tools | Host Clang 18.1.3, LLD 19.1.7, GCC 14.3 libstdc++ headers, CMake 3.28.3, Ninja 1.11.1, Python 3.12.3 |

| Constraints | Paper (s) | Rehearsal mean (s) | Sample SD (s) | Change from paper |
| ---: | ---: | ---: | ---: | ---: |
| 2¹⁸ | 0.301 | 0.2739 | 0.0176 | −9.0% |
| 2¹⁹ | 0.406 | 0.3741 | 0.0064 | −7.9% |
| 2²⁰ | 0.576 | 0.5647 | 0.0062 | −2.0% |
| 2²¹ | 0.904 | 0.9112 | 0.0097 | +0.8% |

Table XI reports speedups as the geometric mean across the four sizes relative to the RTX 3080 Mobile. [Published timings and speedups](../../results/expected/tab_shockwave_gpus.csv)
