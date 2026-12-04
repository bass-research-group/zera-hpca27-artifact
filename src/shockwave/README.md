# Shockwave prover

This directory contains the C++ Shockwave prover used by the artifact. The
artifact guide gives the pinned native Zera compiler build, a quick verified
proof, and the full Table XI sweep. [Reproduction guide](../../REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi)

From the artifact root, with the compiler installed and CUDA configured:

```bash
./run_quick.sh tab_shockwave_gpus
./run_all.sh tab_shockwave_gpus
```

The runner sets `SPARTAN_N` to the log base two of the number of R1CS
constraints. It verifies each proof and records the time inside
`spartan_prove`. The end-to-end and memory-optimization experiments share
the `artifact-zera` build preset and enable NTT deferred synchronization
through their own scripts.
