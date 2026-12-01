#!/usr/bin/env bash
# Build and install the native Zera compiler by default. Run fetch_compilers.sh first.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$ZERA_ROOT/scripts/common.sh"

usage() {
  echo "Usage: $0 [kitsune-native|kitsune-cma|kitsune-ntt|opencilk|legacy|all ...]"
}

build_native() (
  local pin clangxx
  pin=$(awk '$1 == "kitsune-native" && $2 == "compiler" { print $4 }' "$ZERA_ROOT/third_party/versions.lock")
  [[ -x "$ZERA_COMPILER_SOURCE/cilk-kitsune/build-artifact.sh" ]] ||
    die "Compiler source missing at $ZERA_COMPILER_SOURCE. Run scripts/fetch_compilers.sh first."
  [[ $(git -C "$ZERA_COMPILER_SOURCE" rev-parse HEAD) == "$pin" ]] ||
    die "Compiler source must be at $pin. Run scripts/fetch_compilers.sh first."

  unset OPENCILK_SOURCE OPENCILK_PATH
  export BUILD_DIR="$ZERA_COMPILER_BUILD"
  export KITSUNE_PATH="$ZERA_COMPILER_BUILD"
  export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-${JOBS:-4}}"
  export CC="${CC:-clang}" CXX="${CXX:-clang++}"
  command -v "$CC" >/dev/null || die "Host C compiler not found: $CC"
  command -v "$CXX" >/dev/null || die "Host C++ compiler not found: $CXX"

  log "build native Zera -> $ZERA_COMPILER_BUILD"
  "$ZERA_COMPILER_SOURCE/cilk-kitsune/build-artifact.sh"
  cmake --build "$ZERA_COMPILER_BUILD"
  log "install native Zera -> $ZERA_PREFIX"
  cmake --install "$ZERA_COMPILER_BUILD" --prefix "$ZERA_PREFIX"
  clangxx="$ZERA_PREFIX/bin/clang++"
  "$clangxx" --version
  "$clangxx" -print-resource-dir
)

build_opencilk() {
  local s="$ZERA_DEPS/opencilk-project"
  log "OpenCilk -> $s/build"
  cmake -S "$s/llvm" -B "$s/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_PROJECTS="clang" -DLLVM_ENABLE_RUNTIMES="cheetah;cilktools" \
    -DLLVM_TARGETS_TO_BUILD="X86" -DLLVM_ENABLE_ASSERTIONS=OFF
  ninja -C "$s/build" -j "${JOBS:-$(nproc)}"
}

build_kitsune() {
  local s=$1
  log "Kitsune -> $s/build"
  if [[ -x "$s/build.sh" ]]; then
    (cd "$s" && CUDA_HOME="$CUDA_HOME" ./build.sh)
  else
    cmake -S "$s/llvm" -B "$s/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -C "$s/kitsune/cmake/caches/kitsune-dev.cmake" \
      -DCUDAToolkit_ROOT="$CUDA_HOME" -DLLVM_TARGETS_TO_BUILD="X86;NVPTX"
    ninja -C "$s/build" -j "${JOBS:-$(nproc)}"
  fi
}

build_legacy() {
  build_opencilk
  build_kitsune "$ZERA_DEPS/kitsune"
  build_kitsune "$ZERA_DEPS/kitsune-ntt"
}

if (($# == 0)); then
  set -- kitsune-native
fi
for target in "$@"; do
  case "$target" in
    kitsune-native)     build_native ;;
    kitsune|kitsune-cma) build_kitsune "$ZERA_DEPS/kitsune" ;;
    kitsune-ntt)        build_kitsune "$ZERA_DEPS/kitsune-ntt" ;;
    opencilk)           build_opencilk ;;
    legacy)             build_legacy ;;
    all)                build_native; build_legacy ;;
    -h|--help)          usage; exit 0 ;;
    *)                  usage >&2; die "Unknown compiler target: $target" ;;
  esac
done
