#!/usr/bin/env bash
# Build the baseline libraries that experiments link against.
# Usage: scripts/build_baselines.sh [icicle|zeknox|blst|cuzk|all]
# Rust baselines (sppark, Yrrid, cuZK-BLS377 harness) are built by
# experiments/tab_msm.sh with cargo. Not needed on nezha.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

icicle() {  # ICICLE v4 (front-end libs and field/curve types; the CUDA backend needs a licence)
  for f in bn254 bls12_377 bls12_381; do
    cmake -S "$ICICLE_ROOT/icicle" -B "$ICICLE_ROOT/build_$f" -DCMAKE_BUILD_TYPE=Release -DCURVE=$f
    cmake --build "$ICICLE_ROOT/build_$f" -j
  done
  ln -sfn "$ICICLE_ROOT/build_bn254" "$ICICLE_ROOT/build"
}
zeknox() { make -C "$THIRD_PARTY/zeknox/native" lib; }
blst()   { ( cd "$THIRD_PARTY/blst" && ./build.sh ); }
cuzk()   { make -C "$THIRD_PARTY/cuZK/test" nttb NVCC="$NVCC"; }

case "${1:-all}" in
  icicle|zeknox|blst|cuzk) "$1" ;;
  all) icicle; zeknox; blst; cuzk ;;
  *) die "usage: $0 [icicle|zeknox|blst|cuzk|all]" ;;
esac
# NOTE (unverified): build targets above follow each project's README; check them
# against the existing builds on nezha before relying on this script.
