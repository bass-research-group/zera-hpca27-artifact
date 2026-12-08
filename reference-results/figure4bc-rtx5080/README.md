# Figures 4(b) and 4(c) on an RTX 5080

The rehearsal used Ubuntu 24.04 on an Intel Core i9-14900KF with
64 GB RAM and a GeForce RTX 5080 with 16 GiB of VRAM. It used CUDA
12.9.1, NVIDIA driver 595.99.02, and a 300 W GPU power limit.
The parallel configurations requested 20 workers.

## Orion

The standalone benchmark runs through FRI folding and commitments.
Eleven separate component checks passed before timing. In an untimed
check with the same seeded inputs, the implementations agreed across
all six widths on the circuit values, GKR messages, encodings, virtual
oracle, and FRI folds and roots.

At width 2²¹, the 20-thread OpenMP, 20-worker Zera CPU, and Zera GPU
times were 15.91, 6.07, and 0.559 s. The corresponding paper values
were 8.08, 4.38, and 0.276 s. Hardware, worker placement, and the FFT
implementation affect the absolute times.

[Rehearsal timings](fig_end2end_orion.csv) ·
[Paper values](../../results/expected/fig_end2end_orion.csv)

## Plonky3

The table combines four CPU sweeps and the GPU sweep with the standard
host allocator from the same rehearsal host. Each of the 90 timed
proofs verified. The GPU was faster than both multicore CPU baselines
at all six sizes. At 16,384 Keccak-f permutations, the GPU took 3.63 s
and the fastest multicore CPU implementation took 10.35 s. The paper
reports 2.86 s and 9.38 s for those configurations on its reference host.

[Rehearsal samples and medians](fig_end2end_plonky3.csv) ·
[Paper values](../../results/expected/fig_end2end_plonky3.csv)
