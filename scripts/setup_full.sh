#!/usr/bin/env bash
# Set up the baselines and inputs that the full-reproduction scripts
# (run_all.sh, experiments/) use, from the baselines/ submodules. Safe to rerun.
#
#   scripts/setup_full.sh                     # everything
#   scripts/setup_full.sh --no-inputs         # skip generating/fetching MSM inputs
#   CPP_MSM_SRC=/path/to/cpp-msm scripts/setup_full.sh   # copy from a hydrated checkout
#
# What it does:
#  1. Initializes the submodules these scripts use.
#  2. Creates a git worktree of each patched baseline under $THIRD_PARTY, at the
#     commit in third_party/versions.lock, and applies patches/<name>.patch and
#     patches/<name>-files/. The submodules themselves stay as they are, so the
#     Tables VII-IX harness (harness/, scripts/setup_baselines.sh) can patch them
#     independently.
#  3. Builds ICICLE's open-source part for BN254 (scripts/build_icicle.sh),
#     BLS12-377 and BLS12-381 (field types and CPU reference for the Zera drivers),
#     and the Zeknox library. The other baselines are built by the experiments.
#  4. Generates the shared BLS12-377 MSM inputs (deterministic) into $MSM_INPUTS
#     and fetches the cpp-msm twisted-Edwards inputs (scripts/fetch_msm_inputs.sh).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
source ./env.sh; source ./scripts/common.sh

inputs=1
[ "${1:-}" = "--no-inputs" ] && inputs=0
jobs="${JOBS:-$(nproc)}"
https=(-c url."https://github.com/".insteadOf="git@github.com:")

# --- 1. submodules -------------------------------------------------------------
log "submodules"
git "${https[@]}" submodule update --init baselines/cuZK baselines/icicle baselines/sppark \
  baselines/zeknox baselines/yrrid-msm-gpu baselines/Plonky3 baselines/icicle-snark
# Use the artifact clone's authenticated origin for the Spartan and LCPC mirrors.
git submodule sync -- baselines/shockwave-rs
git submodule update --init baselines/shockwave-rs
# blst comes from Zeknox's nested submodule, at the commit the paper's builds used.
git -C baselines/zeknox submodule update --init native/depends/blst

# --- 2. patched worktrees ------------------------------------------------------
src_of() {
  case "$1" in
    blst) echo baselines/zeknox/native/depends/blst ;;
    *)    echo "baselines/$1" ;;
  esac
}

worktree() {  # worktree <name> <commit>
  local name=$1 commit=$2 src d p
  src=$(src_of "$name"); d="$THIRD_PARTY/$name"
  if [ ! -e "$d/.git" ]; then
    git -C "$src" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$src" fetch -q origin "$commit"
    git -C "$src" worktree add -q --detach "$d" "$commit"
    log "worktree $name @ ${commit:0:7} -> $d"
  elif [ "$name" = shockwave-rs ] && [ "$(git -C "$d" rev-parse HEAD)" != "$commit" ]; then
    git -C "$d" cat-file -e "$commit^{commit}" 2>/dev/null ||
      git -C "$d" fetch -q "$root/$src" "$commit"
    git -C "$d" checkout -q --detach "$commit"
    log "worktree $name @ ${commit:0:7} -> $d"
  fi
  p="patches/$name.patch"
  if [ -f "$p" ]; then
    # Zeknox's patch also bumps its blst submodule; that is handled below.
    if git -C "$d" apply --reverse --check --exclude=native/depends/blst "$root/$p" 2>/dev/null; then
      log "  already applied: $p"
    else
      git -C "$d" apply --exclude=native/depends/blst "$root/$p"; log "  applied: $p"
    fi
  fi
  if [ -d "patches/$name-files" ]; then
    cp -r "patches/$name-files/." "$d/"; log "  added files: patches/$name-files"
  fi
}

mkdir -p "$THIRD_PARTY"
grep -vE '^\s*(#|$)' third_party/versions.lock | while read -r name kind _url commit; do
  if [ "$kind" = baseline ]; then worktree "$name" "$commit"; fi
done

# Nested submodules of the worktrees.
git -C "$THIRD_PARTY/zeknox" submodule update --init -q native/depends/blst
blst_commit=$(awk '$1=="blst"{print $4}' third_party/versions.lock)
git -C "$THIRD_PARTY/zeknox/native/depends/blst" cat-file -e "$blst_commit^{commit}" 2>/dev/null \
  || git -C "$THIRD_PARTY/zeknox/native/depends/blst" fetch -q origin "$blst_commit"
git -C "$THIRD_PARTY/zeknox/native/depends/blst" checkout -q "$blst_commit"
git -C "$THIRD_PARTY/shockwave-rs" submodule sync -- lcpc
git -C "$THIRD_PARTY/shockwave-rs" submodule update --init -q lcpc

# The MSM benchmark binaries include these from <THIRD_PARTY>/../msm/.
mkdir -p "$(dirname "$THIRD_PARTY")/msm"
cp src/kernels/msm/inputs/bls377_msm_io.rs src/kernels/msm/inputs/bls381_msm_io.rs "$(dirname "$THIRD_PARTY")/msm/"

# --- 3. ICICLE (open-source part, CPU backend) -----------------------------------
icicle_build() {  # icicle_build <build dir> <curve>
  if ls "$1"/libicicle_curve_"$2".so >/dev/null 2>&1; then return; fi
  log "ICICLE $2 -> $1"
  cmake -S "$ICICLE_ROOT/icicle" -B "$1" -DCMAKE_BUILD_TYPE=Release -DCURVE="$2" -DHASH=ON >/dev/null
  cmake --build "$1" -j "$jobs" >/dev/null
}
if ! ls "$ICICLE_ROOT"/build/libicicle_curve_bn254.so >/dev/null 2>&1; then
  ICICLE_ROOT="$ICICLE_ROOT" scripts/build_icicle.sh
fi
icicle_build "$ICICLE_ROOT/build_bls12_377" bls12_377
icicle_build "$ICICLE_ROOT/build_bls12_381" bls12_381

# Zeknox library (Goldilocks NTT, Poseidon Merkle), configured as for the paper runs.
zek="$THIRD_PARTY/zeknox/native"
if [ ! -f "$zek/build/libzeknox.a" ]; then
  log "Zeknox -> $zek/build"
  cmake -S "$zek" -B "$zek/build" -DBUILD_MSM=OFF -DBUILD_TESTS=OFF \
    -DCMAKE_CUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" -DCMAKE_CUDA_COMPILER="$NVCC" >/dev/null
  cmake --build "$zek/build" -j "$jobs" >/dev/null
fi

# --- 4. inputs -------------------------------------------------------------------
if [ "$inputs" = 1 ]; then
  sizes=${MSM_SIZES:-"16 18 19 20"}
  mkdir -p "$MSM_INPUTS"
  missing=""
  for k in $sizes; do [ -f "$MSM_INPUTS/msm_n${k}_unique.points" ] || missing+=" $k"; done
  if [ -n "$missing" ]; then
    log "MSM inputs (BLS12-377, fixed seed):$missing -> $MSM_INPUTS"
    ( cd "$THIRD_PARTY/sppark/poc/msm-cuda" && cargo build -q --release --features bls12_377 --bin msm_gen_inputs )
    conv="$root/build/msm_dump_to_icicle"
    mkdir -p "$root/build"
    "${CXX:-g++}" -std=c++17 -O2 -I"$ICICLE_ROOT/icicle/include" src/kernels/msm/inputs/msm_dump_to_icicle.cpp -o "$conv"
    for k in $missing; do
      "$THIRD_PARTY/sppark/poc/msm-cuda/target/release/msm_gen_inputs" "$MSM_INPUTS" "$k"
      "$conv" "$MSM_INPUTS/msm_n${k}_unique.bin" "$MSM_INPUTS/msm_n${k}_unique"
    done
  fi
  if [[ -n ${CPP_MSM_SRC:-} || $CPP_MSM_INPUTS == "$root/inputs/cpp-msm" ||
        ! -d "$CPP_MSM_INPUTS/test-data/points" ]]; then
    log "cpp-msm inputs -> $CPP_MSM_INPUTS"
    scripts/fetch_msm_inputs.sh --dest "$CPP_MSM_INPUTS/test-data" ${CPP_MSM_SRC:+"$CPP_MSM_SRC"}
  fi
fi
log "done. Zera compilers are not built here: see REPRODUCE-ALL.md (Toolchain)."
