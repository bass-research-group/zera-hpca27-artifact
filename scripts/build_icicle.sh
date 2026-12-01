#!/usr/bin/env bash
# Build the open-source part of ICICLE (baselines/icicle) for BN254, with its
# CPU backend. The Zera BN254 NTT and BLAKE3 Merkle drivers use it for ICICLE's
# BN254 field type and random inputs. The ICICLE baseline columns additionally
# need ICICLE's CUDA backend, which is distributed separately (WITH_ICICLE=1).
#
#   scripts/build_icicle.sh        # -> baselines/icicle/build (ICICLE_BUILD)
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
src="${ICICLE_ROOT:-$root/baselines/icicle}"
cmake -S "$src/icicle" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DCURVE=bn254 -DHASH=ON
cmake --build "$src/build" -j "${JOBS:-$(nproc)}"
ls "$src/build"/libicicle_*.so
