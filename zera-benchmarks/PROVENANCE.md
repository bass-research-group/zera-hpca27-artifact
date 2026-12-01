# Provenance

The Zera and ICICLE benchmark drivers in this directory (`ntt/`, `msm/`,
`merkle/`, `include/`) are vendored from Mario Mrowka’s paper benchmark sources at commit
`224660e8e24d125d5f0f80c6a0e8c616f8f1bc7c` (August 9, 2026).

Excluded: the `gkr/` tree (Orion end-to-end benchmarks, not part of Tables
VII-IX) and generated outputs (`*.png`, `*.pdf`, `*.csv`, `*.json`, build
directories). The artifact's native-compiler changes include support for both pinned
ICICLE field APIs in the batched NTT, explicit GPU-backend checks in the ICICLE
Merkle baseline, and build/run updates for the Poseidon comparison. The original
benchmark revision above identifies the upstream source.
