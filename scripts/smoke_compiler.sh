#!/usr/bin/env bash
# Check the installed native Zera compiler using the pinned compiler fixtures.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$ZERA_ROOT/scripts/common.sh"

usage() {
  echo "Usage: $0 [--cpu]"
  echo "The default runs the GPU suite and the vendored batched NTT fixture."
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  ""|--cpu)  ;;
  *)         usage >&2; exit 2 ;;
esac
if (($# > 1)); then
  usage >&2
  exit 2
fi

fixtures="$ZERA_COMPILER_SOURCE/cilk-kitsune"
clangxx="$ZERA_PREFIX/bin/clang++"
[[ -x "$fixtures/smoke-artifact.sh" ]] ||
  die "Compiler fixtures missing at $fixtures. Run scripts/fetch_compilers.sh first."
[[ -x "$clangxx" ]] ||
  die "Compiler missing at $clangxx. Run scripts/build_compilers.sh or set ZERA_PREFIX."

unset OPENCILK_SOURCE OPENCILK_PATH
export CILK_NWORKERS="${CILK_NWORKERS:-2}"
export KITSUNE_PATH="$ZERA_PREFIX"
export CUDA_ARCH="${CUDA_ARCH:-$CUDAABI_TARGET}"
export BUILD_DIR="${ZERA_SMOKE_DIR:-$ZERA_DEPS/compiler-smoke}"

if [[ ${1:-} == --cpu ]]; then
  mkdir -p "$BUILD_DIR/smoke"
  out=$(mktemp -d "$BUILD_DIR/smoke/cpu.XXXXXX")
  log "CPU reducer smoke outputs -> $out"
  "$clangxx" -std=c++17 -O2 -fopencilk "$fixtures/test_reducer_smoke.cpp" -o "$out/cpu-reducer"
  "$out/cpu-reducer" | tee "$out/cpu-reducer.log"
  exit 0
fi

# Fetch just the headers' source revision. The NTT fixture builds without
# installing ICICLE libraries or initializing the baseline submodules.
icicle="$BUILD_DIR/icicle-snark"
patch="$fixtures/icicle-snark-bf00385-headers.patch"
read -r url commit < <(awk '$1 == "icicle-snark" && $2 == "baseline" { print $3, $4 }' \
  "$ZERA_ROOT/third_party/versions.lock") || die "No source pin for icicle-snark"
if [[ ! -e "$icicle/.git" ]]; then
  git init -q "$icicle"
fi
if ! git -C "$icicle" cat-file -e "$commit^{commit}" 2>/dev/null; then
  git -C "$icicle" fetch -q --depth=1 "$url" "$commit"
fi
git -C "$icicle" switch -q --detach "$commit"
if ! git -C "$icicle" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$icicle" apply "$patch"
fi

export ZERA_BENCHMARKS="$ZERA_ROOT/zera-benchmarks"
export ICICLE_INCLUDE="$(realpath -- "$icicle/icicle/include")"
exec "$fixtures/smoke-artifact.sh"
