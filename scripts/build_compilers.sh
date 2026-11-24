#!/usr/bin/env bash
# Build the three compiler trees used by the artifact (each is a full LLVM 19
# build: allow several hours and ~150 GB of disk in total).
#   opencilk-project : OpenCilk 19.1.7 frontend + runtime (used by ock++.py)
#   kitsune          : Kitsune CUDA lowering + naive-atomics ablation patch
#   kitsune-ntt      : Kitsune with the two-level/TLP NTT lowering
# Requires: cmake >= 3.20, ninja, a host clang/gcc, CUDA 12.9.
# Run scripts/fetch_third_party.sh opencilk kitsune-cma kitsune-ntt first.
# Not needed on nezha (env.nezha.sh points at the existing builds).
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"
JOBS="${JOBS:-$(nproc)}"

build_opencilk() {
  local s="$ZERA_DEPS/opencilk-project"
  log "OpenCilk -> $s/build"
  cmake -S "$s/llvm" -B "$s/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_PROJECTS="clang" -DLLVM_ENABLE_RUNTIMES="cheetah;cilktools" \
    -DLLVM_TARGETS_TO_BUILD="X86" -DLLVM_ENABLE_ASSERTIONS=OFF
  ninja -C "$s/build" -j "$JOBS"
}

build_kitsune() {  # build_kitsune <src dir>
  local s="$1"
  log "Kitsune -> $s/build"
  # Kitsune ships its own build script; it configures LLVM with clang, the
  # Kitsune runtime (kitrt), Cheetah and the NVPTX backend.
  if [ -x "$s/build.sh" ]; then
    ( cd "$s" && CUDA_HOME="$CUDA_HOME" ./build.sh )
  else
    cmake -S "$s/llvm" -B "$s/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -C "$s/kitsune/cmake/caches/kitsune-dev.cmake" \
      -DCUDAToolkit_ROOT="$CUDA_HOME" -DLLVM_TARGETS_TO_BUILD="X86;NVPTX"
    ninja -C "$s/build" -j "$JOBS"
  fi
}

case "${1:-all}" in
  opencilk)    build_opencilk ;;
  kitsune)     build_kitsune "$ZERA_DEPS/kitsune" ;;
  kitsune-ntt) build_kitsune "$ZERA_DEPS/kitsune-ntt" ;;
  all)         build_opencilk; build_kitsune "$ZERA_DEPS/kitsune"; build_kitsune "$ZERA_DEPS/kitsune-ntt" ;;
  *) die "usage: $0 [opencilk|kitsune|kitsune-ntt|all]" ;;
esac
# NOTE (unverified): the exact CMake configuration of the nezha builds has not been
# re-derived yet; compare with $ZERA_CC_ROOT/CMakeCache.txt on nezha before relying on this.
