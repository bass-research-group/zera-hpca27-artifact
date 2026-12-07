#!/usr/bin/env bash
# Fig. "perf-end2end" (a): Shockwave end-to-end proof time (s, `spartan_prove`
# timer), BN254, 2^16..2^21 constraints, 3 warm-ups then N_RUNS runs.
# The control build supplies the serial, Zera CPU, and handwritten CUDA
# variants. The native Zera GPU build enables NTT deferred synchronization.
# The pinned Rust baseline runs with one or 20 Rayon threads by default.
# The figure uses the minimum of the direct per-row runs.
# Output: $RESULTS/fig_end2end_shockwave.csv (min), *_mean.csv, *_raw.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

BC=$(build_dir shockwave_native_control)   # serial / zera_cpu / handwritten CUDA
BK=$(build_dir shockwave_native_fig4)      # zera_gpu, NTT deferred sync enabled
N_RUNS=$(pick 2 10)
NS=$(pick "16 18" "16 17 18 19 20 21")
export PATH="$CUDA_HOME/bin:$PATH"
unset KITCUDA_BIG_BLOCK_THRESHOLD KITCUDA_MEMOPS_THRESHOLD SPARTAN_CUDA SHOCKWAVE_PROFILE
variants=${SHOCKWAVE_VARIANTS:-"serial zera_cpu cuda zera_gpu rust rust-serial"}
need_control=false
need_cuda=false
need_gpu=false
need_rust=false
for variant in $variants; do
  case "$variant" in
    serial|zera_cpu) need_control=true ;;
    cuda) need_control=true; need_cuda=true ;;
    zera_gpu) need_gpu=true ;;
    rust|rust-serial) need_rust=true ;;
    *) die "unknown Shockwave variant: $variant" ;;
  esac
done

if [ -z "${SKIP_BUILD:-}" ]; then
  if "$need_control"; then
    build_shockwave "$BC" --preset release -DBUILD_SHARED_LIBS=OFF -DBUILD_WITH_BACKTRACE=OFF \
      -DBUILD_WITH_CILK=ON -DBUILD_WITH_CUDA=ON -DBUILD_WITH_KITSUNE=OFF \
      -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="${CUDAHOSTCXX:-g++-13}" \
      -DCMAKE_CUDA_ARCHITECTURES="${SHOCKWAVE_CUDA_ARCH:-86}"
  fi
  if "$need_gpu"; then
    build_shockwave "$BK" --preset artifact-zera -DBUILD_WITH_NTT_DEFERRED_SYNC=ON
  fi
fi

# Rust reference (CPU only)
RS_DIR="$ZERA_ROOT/baselines/shockwave-rs"
if [ ! -f "$RS_DIR/lcpc/lcpc-2d/Cargo.toml" ]; then
  RS_DIR="$THIRD_PARTY/shockwave-rs"
fi
RS_DIR="${SHOCKWAVE_RS:-$RS_DIR}"
RS_BUILD=$(build_dir shockwave_rust)
RS_BIN="$RS_BUILD/release/snark"
if "$need_rust" && [ -z "${SKIP_BUILD:-}" ]; then
  [ -f "$RS_DIR/lcpc/lcpc-2d/Cargo.toml" ] ||
    die "missing Rust reference or LCPC: git submodule update --init --recursive baselines/shockwave-rs"
  log "build: Rust Shockwave reference (Spartan shockwave-bn254, nightly-2025-04-28)"
  ( export PATH="$HOME/.cargo/bin:$PATH"; cd "$RS_DIR" && CARGO_TARGET_DIR="$RS_BUILD" \
      RUSTFLAGS="-C target_cpu=native" cargo +nightly-2025-04-28 -Z unstable-options build \
        --locked --lockfile-path "$ZERA_ROOT/patches/locks/shockwave-rs/Cargo.lock" \
        --release --features "profile multicore" --bin snark \
      > "$RS_BUILD/build.log" 2>&1 ) || die "Rust build failed (see $RS_BUILD/build.log)"
fi

if "$need_cuda" || "$need_gpu"; then
  gpu_check
fi
OUT="$RESULTS/fig_end2end_shockwave.csv"
# Native C++ builds resolve their runtime libraries from the installed compiler.
# SHOCKWAVE_VARIANTS selects a subset, e.g. SHOCKWAVE_VARIANTS="zera_cpu cuda zera_gpu"
declare -A V=(
  [serial]="serial:$BC/cu-zksnark:CILK_NWORKERS=1,SPARTAN_CUDA=0"
  [zera_cpu]="zera_cpu:$BC/cu-zksnark:CILK_NWORKERS=${CILK_NWORKERS:-20},SPARTAN_CUDA=0"
  [cuda]="cuda:$BC/cu-zksnark:SPARTAN_CUDA=1"
  [zera_gpu]="zera_gpu:$BK/cu-zksnark:CILK_NWORKERS=${ZERA_GPU_WORKERS:-6},TASKSET=${ZERA_GPU_CPUS:-0-5}"
  [rust]="rust:$RS_BIN:RUST=1,RAYON_NUM_THREADS=${SHOCKWAVE_RUST_WORKERS:-20}"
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
