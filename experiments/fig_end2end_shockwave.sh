#!/usr/bin/env bash
# Fig. "perf-end2end" (a): Shockwave end-to-end proof time (s, `spartan_prove`
# timer), BN254, 2^16..2^21 constraints, 3 warm-ups then N_RUNS runs.
# Builds mirror the April-2025 runs the paper's numbers come from
# (chengyuan_bench/benchmark.py, machine act1250):
#   build "cilk" (OpenCilk + CUDA, like benchmark.py's `build`):
#     serial   : CILK_NWORKERS=1
#     zera_cpu : CILK_NWORKERS=20                         (paper column "opencilk")
#     cuda     : SPARTAN_CUDA=1 (hand-written CUDA)
#   build "zera" (installed Zera compiler, native -fzera):
#     zera_gpu                                            (paper column "kitsune")
#   rust / rust-serial : Rust reference = ma-chengyuan/Spartan @ shockwave-bn254 (e8f9021,
#                        "introduce SPARTAN_N env var", 2025-04-09; lcpc submodule 02900c1),
#                        profiler `snark` built with --features "profile multicore";
#                        rust-serial = RAYON_NUM_THREADS=1 (as benchmark.py). Fetched by
#                        scripts/setup_full.sh.
# The paper's table took the MINIMUM over 10 runs (plot.ipynb: groupby("n").min());
# both min and mean are written. Source commits used for the paper:
#   Shockwave 3d53704d/8559d1a5/f420e48a (src/shockwave is 6d6471d, the next commit)
#   OpenCilk 0eba0512, Kitsune 3759b1ad/91fe7248/ddfc8a98.
# Output: $RESULTS/fig_end2end_shockwave.csv (min), *_mean.csv, *_raw.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/shockwave"
BC=$(build_dir shockwave_native_control)   # serial / zera_cpu / handwritten CUDA
BK=$(build_dir shockwave_native_fig4)      # zera_gpu, NTT deferred sync enabled
N_RUNS=$(pick 2 10)
NS=$(pick "16 18" "16 17 18 19 20 21")
export PATH="$CUDA_HOME/bin:$PATH"
unset KITCUDA_BIG_BLOCK_THRESHOLD KITCUDA_MEMOPS_THRESHOLD SPARTAN_CUDA SHOCKWAVE_PROFILE
variants=${SHOCKWAVE_VARIANTS:-"serial zera_cpu cuda zera_gpu rust rust-serial"}
need_control=false
need_gpu=false
need_rust=false
for variant in $variants; do
  case "$variant" in
    serial|zera_cpu|cuda) need_control=true ;;
    zera_gpu) need_gpu=true ;;
    rust|rust-serial) need_rust=true ;;
    *) die "unknown Shockwave variant: $variant" ;;
  esac
done

build() {
  local d=$1
  shift
  log "configure and build $d/cu-zksnark"
  (cd "$SRC" && cmake "$@" -B "$d" -DCMAKE_CXX_COMPILER="$ZERA_PREFIX/bin/clang++") \
    >"$d/configure.log" 2>&1 || die "Shockwave configure failed: $d/configure.log"
  cmake --build "$d" --target cu-zksnark --parallel "${JOBS:-4}" \
    >"$d/build.log" 2>&1 || die "Shockwave build failed: $d/build.log"
}

if [ -z "${SKIP_BUILD:-}" ]; then
  if "$need_control"; then
    build "$BC" --preset release -DBUILD_SHARED_LIBS=OFF -DBUILD_WITH_BACKTRACE=OFF \
      -DBUILD_WITH_CILK=ON -DBUILD_WITH_CUDA=ON -DBUILD_WITH_KITSUNE=OFF \
      -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="${CUDAHOSTCXX:-g++-13}" \
      -DCMAKE_CUDA_ARCHITECTURES="${SHOCKWAVE_CUDA_ARCH:-86}"
  fi
  if "$need_gpu"; then
    build "$BK" --preset artifact-zera -DBUILD_WITH_NTT_DEFERRED_SYNC=ON
  fi
fi

# Rust reference (CPU only)
RS_DIR="${SHOCKWAVE_RS:-$THIRD_PARTY/shockwave-rs}"
RS_BIN="$(build_dir shockwave_rust)/release/snark"
if "$need_rust" && [ -z "${SKIP_BUILD:-}" ]; then
  [ -f "$RS_DIR/Cargo.toml" ] || die "missing Rust reference: run scripts/setup_full.sh or set SHOCKWAVE_RS"
  log "build: Rust Shockwave reference (Spartan shockwave-bn254, profile+multicore)"
  ( export PATH="$HOME/.cargo/bin:$PATH"; cd "$RS_DIR" && CARGO_TARGET_DIR="$(build_dir shockwave_rust)" \
      RUSTFLAGS="-C target_cpu=native" cargo build --release --features "profile multicore" --bin snark \
      > "$(build_dir shockwave_rust)/build.log" 2>&1 ) || die "  Rust build failed (see build/shockwave_rust/build.log)"
fi

gpu_check
OUT="$RESULTS/fig_end2end_shockwave.csv"
# Native C++ builds resolve their runtime libraries from the installed compiler.
# SHOCKWAVE_VARIANTS selects a subset, e.g. SHOCKWAVE_VARIANTS="zera_cpu cuda zera_gpu"
declare -A V=(
  [serial]="serial:$BC/cu-zksnark:CILK_NWORKERS=1,SPARTAN_CUDA=0"
  [zera_cpu]="zera_cpu:$BC/cu-zksnark:CILK_NWORKERS=${CILK_NWORKERS:-20},SPARTAN_CUDA=0"
  [cuda]="cuda:$BC/cu-zksnark:SPARTAN_CUDA=1"
  [zera_gpu]="zera_gpu:$BK/cu-zksnark:CILK_NWORKERS=${ZERA_GPU_WORKERS:-6},TASKSET=${ZERA_GPU_CPUS:-0-5}"
  [rust]="rust:$RS_BIN:RUST=1"
  [rust-serial]="rust-serial:$RS_BIN:RUST=1,RAYON_NUM_THREADS=1"
)
ARGS=()
for v in $variants; do
  [ -n "${V[$v]:-}" ] || die "unknown variant $v"
  ARGS+=(--variant "${V[$v]}")
done
# --merge: a run of a subset of variants keeps the other columns already in $OUT
"$ZERA_PY" "$ZERA_ROOT/scripts/run_shockwave.py" --merge --out "$OUT" --ns $NS --runs "$N_RUNS" "${ARGS[@]}"
log "wrote $OUT"
