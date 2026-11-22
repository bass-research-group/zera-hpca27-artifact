# Zera paper benchmarks

Benchmark and ablation code for NTT, MSM, Merkle tree construction, and GKR, used for the paper results.

## Layout

- `ntt/` — NTT benchmarks (Zera / Icicle / CUDA ablations) and plotting scripts
- `msm/` — MSM benchmarks
- `merkle/` — Merkle tree construction benchmarks
- `gkr/` — GKR / Orion benchmarks (`Orion/`, `zera_orion/`)
- `include/` — shared headers (`ctimer.h`, etc.)

## Notes

Run scripts assume local paths for Kitsune/OpenCilk, CUDA, and Icicle. Adjust those paths before building.
