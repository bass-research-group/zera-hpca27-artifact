# Zera benchmark sources

The artifact uses selected NTT, MSM, and Merkle drivers from this directory.
The primary entry points are described in the [reproduction guide](../REPRODUCE-ALL.md).
See [PROVENANCE.md](PROVENANCE.md) for the source revisions.

- `ntt/` contains the archived NTT benchmarks and the batched compiler smoke fixture.
- `msm/` and `cpp-msm/` contain archived MSM sources.
- `merkle/` contains the comparison drivers used by the earlier per-column harness.
- `merkle-poseidon-vs-zeknox/` contains the eight-word Poseidon GPU comparison used for the published table.
- `include/` contains shared headers.

The archived launchers take toolchain and library paths from `env.legacy.sh`.
The active Orion drivers are under `src/orion/standalone/`.
