#!/usr/bin/env bash
# Fetch the baseline libraries at the pinned commits and apply the benchmark
# patches used for Tables VII-IX. Safe to rerun.
#
#   scripts/setup_baselines.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

git submodule sync -- baselines/shockwave-rs
git submodule update --init

# Zeknox: only its blst dependency is needed (its other nested submodule,
# okx/goldilocks, is no longer public and is not used by the benchmarks). The
# paper's Zeknox build used blst at this commit, newer than the one Zeknox pins.
git -C baselines/zeknox submodule update --init native/depends/blst
blst=baselines/zeknox/native/depends/blst
git -C "$blst" fetch -q origin 4f72b303888fd02d402a786eeb3d35ac38263ac2 2>/dev/null || true
git -C "$blst" checkout -q 4f72b303888fd02d402a786eeb3d35ac38263ac2

# patch file -> submodule it applies to
apply() {
  local patch="$root/patches/$1" dir="$root/baselines/$2"
  if git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
    echo "already applied: $1"
  else
    git -C "$dir" apply "$patch"
    echo "applied: $1 -> baselines/$2"
  fi
}
apply cuZK-msm-bls12-377.patch cuZK
apply cuZK-tests-sm120.patch cuZK
apply bellperson-msm.patch bellperson
apply sppark-msm-cpu.patch sppark
apply yrrid-twisted-edwards-cpp-msm.patch yrrid-wasm-twisted-edwards

# Cargo.lock files from the paper's runs, so builds resolve the same crates.
lock() { cp "$root/patches/locks/$1" "$root/baselines/$2/Cargo.lock"; echo "lock: $2/Cargo.lock"; }
lock cuZK-test-BLS377.Cargo.lock cuZK/test/BLS377
lock sppark-poc-msm-cpu.Cargo.lock sppark/poc/msm-cpu
lock bellperson.Cargo.lock bellperson
