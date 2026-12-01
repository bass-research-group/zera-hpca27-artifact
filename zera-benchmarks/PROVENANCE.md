# Provenance

The Zera and ICICLE benchmark drivers in this directory (`ntt/`, `msm/`,
`merkle/`, `include/`) are vendored from the paper benchmark repository
`zera-paper-benchmarks` (Mario Mrowka), commit
`224660e8e24d125d5f0f80c6a0e8c616f8f1bc7c` ("Initial import of paper benchmark
sources", 2026-08-09), as checked out on nezha at
`/mnt/ssd4t/macy404/zera-paper-benchmarks`.

Excluded: the `gkr/` tree (Orion end-to-end benchmarks, not part of Tables
VII-IX) and generated outputs (`*.png`, `*.pdf`, `*.csv`, `*.json`, build
directories). The artifact's native-compiler changes include support for both pinned
ICICLE field APIs in the batched NTT, explicit GPU-backend checks in the ICICLE
Merkle baseline, and build/run updates for the Poseidon comparison. The original
benchmark revision above identifies the upstream source.
