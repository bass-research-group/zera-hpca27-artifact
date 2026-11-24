#!/usr/bin/env bash
# Fig. "perf-end2end" (a): Shockwave end-to-end proof time (s, `spartan_prove`
# timer), BN254, 2^16..2^21 constraints, 3 warm-ups then N_RUNS runs.
# Builds mirror the April-2025 runs the paper's numbers come from
# (chengyuan_bench/benchmark.py, machine act1250):
#   build "cilk" (OpenCilk + CUDA, like benchmark.py's `build`):
#     serial   : CILK_NWORKERS=1
#     zera_cpu : CILK_NWORKERS=20                         (paper column "opencilk")
#     cuda     : SPARTAN_CUDA=1 (hand-written CUDA)
#   build "kitsune" (OpenCilk frontend + Kitsune CUDA lowering via ock++):
#     zera_gpu                                            (paper column "kitsune")
#   rust / rust-serial : Rust reference = ma-chengyuan/Spartan @ shockwave-bn254 (e8f9021,
#                        "introduce SPARTAN_N env var", 2025-04-09; lcpc submodule 02900c1),
#                        profiler `snark` built with --features "profile multicore";
#                        rust-serial = RAYON_NUM_THREADS=1 (as benchmark.py). Fetched by
#                        scripts/fetch_third_party.sh shockwave-rs.
# The paper's table took the MINIMUM over 10 runs (plot.ipynb: groupby("n").min());
# both min and mean are written. Source commits used for the paper:
#   Shockwave 3d53704d/8559d1a5/f420e48a (src/shockwave is 6d6471d, the next commit)
#   OpenCilk 0eba0512, Kitsune 3759b1ad/91fe7248/ddfc8a98.
# Output: $RESULTS/fig_end2end_shockwave.csv (min), *_mean.csv, *_raw.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/shockwave"
OCK="$ZERA_ROOT/src/kernels/ock++.py"
BC=$(build_dir shockwave_cilk)      # serial / zera_cpu / cuda
BK=$(build_dir shockwave_kitsune)   # zera_gpu
N_RUNS=$(pick 2 10)
NS=$(pick "16 18" "16 17 18 19 20 21")
CUDA_ARCH="${SHOCKWAVE_CUDA_ARCH:-86}"
export PATH="$CUDA_HOME/bin:$PATH"
# Zera-GPU compiler: an EXTERNAL Kitsune build (outside this folder) that includes
# the recovered CUDA lowering and kitrt's managed-memory prefetch policy. Set
# SHOCKWAVE_KITSUNE (build dir) and SHOCKWAVE_OCK (its ock++.py); env.nezha.sh
# points them at the build on nezha. Fallback: ZERA_CC_ROOT (CMA Kitsune, ~1.5x slower).
# Fastest setup found: NTT deferred sync ON, 6 Cilk workers pinned to CPUs 0-5
# (20 workers ~1.4x slower; threads-per-block 128/256/512 within 2%).
SW_KIT="${SHOCKWAVE_KITSUNE:-$ZERA_CC_ROOT}"
KIT_LIB="$SW_KIT/lib/clang/19/lib"
LAUNCH="env;OPENCILK_PATH=$OPENCILK_ROOT;KITSUNE_PATH=$SW_KIT;CUDA_HOME=$CUDA_HOME;python3;${SHOCKWAVE_OCK:-$OCK}"
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_WITH_BACKTRACE=OFF
        -DCMAKE_C_COMPILER="$OPENCILK_ROOT/bin/clang" -DCMAKE_CXX_COMPILER="$OPENCILK_ROOT/bin/clang++"
        -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")

build() {  # build <dir> <name> <cmake args...>
  local d=$1 name=$2; shift 2
  log "configure+build: $name"
  if cmake -S "$SRC" -B "$d" "${COMMON[@]}" "$@" >"$d/configure.log" 2>&1 \
     && cmake --build "$d" --target cu-zksnark -j >"$d/build.log" 2>&1; then
    log "  ok: $d/cu-zksnark"
  else
    log "  FAILED: see $d/configure.log and $d/build.log"
  fi
}

if [ -z "${SKIP_BUILD:-}" ]; then
  build "$BC" "OpenCilk + CUDA (serial, Zera-CPU, hand-written CUDA)" \
    -DBUILD_WITH_CILK=ON -DBUILD_WITH_CUDA=ON -DBUILD_WITH_KITSUNE=OFF \
    -DCMAKE_CXX_COMPILER="$OPENCILK_CXX"
  build "$BK" "Zera-GPU (ock++, Kitsune lowering)" \
    -DBUILD_WITH_CILK=ON -DBUILD_WITH_CUDA=OFF -DBUILD_WITH_KITSUNE=ON -DBUILD_WITH_NTT_DEFERRED_SYNC=ON \
    "-DCMAKE_CXX_COMPILER_LAUNCHER=$LAUNCH" "-DCMAKE_CXX_LINKER_LAUNCHER=$LAUNCH" \
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$KIT_LIB:$KIT_LIB/x86_64-unknown-linux-gnu:$CUDA_HOME/lib64"
fi

# Rust reference (CPU only)
RS_DIR="${SHOCKWAVE_RS:-$THIRD_PARTY/shockwave-rs}"
RS_BIN="$(build_dir shockwave_rust)/release/snark"
if [ -z "${SKIP_BUILD:-}" ] && [ -f "$RS_DIR/Cargo.toml" ]; then
  log "build: Rust Shockwave reference (Spartan shockwave-bn254, profile+multicore)"
  ( export PATH="$HOME/.cargo/bin:$PATH"; cd "$RS_DIR" && CARGO_TARGET_DIR="$(build_dir shockwave_rust)" \
      RUSTFLAGS="-C target_cpu=native" cargo build --release --features "profile multicore" --bin snark \
      > "$(build_dir shockwave_rust)/build.log" 2>&1 ) || log "  Rust build failed (see build/shockwave_rust/build.log)"
fi

gpu_check
OUT="$RESULTS/fig_end2end_shockwave.csv"
# each build carries its own runtime rpath (OpenCilk wrapper / kitsune_mario)
# SHOCKWAVE_VARIANTS selects a subset, e.g. SHOCKWAVE_VARIANTS="zera_cpu cuda zera_gpu"
declare -A V=(
  [serial]="serial:$BC/cu-zksnark:CILK_NWORKERS=1"
  [zera_cpu]="zera_cpu:$BC/cu-zksnark:CILK_NWORKERS=${CILK_NWORKERS:-20}"
  [cuda]="cuda:$BC/cu-zksnark:SPARTAN_CUDA=1"
  [zera_gpu]="zera_gpu:$BK/cu-zksnark:CILK_NWORKERS=${ZERA_GPU_WORKERS:-6},TASKSET=${ZERA_GPU_CPUS:-0-5}"
  [rust]="rust:$RS_BIN:RUST=1"
  [rust-serial]="rust-serial:$RS_BIN:RUST=1,RAYON_NUM_THREADS=1"
)
ARGS=()
for v in ${SHOCKWAVE_VARIANTS:-serial zera_cpu cuda zera_gpu rust rust-serial}; do
  [ -n "${V[$v]:-}" ] || die "unknown variant $v"
  ARGS+=(--variant "${V[$v]}")
done
# --merge: a run of a subset of variants keeps the other columns already in $OUT
"$ZERA_PY" "$ZERA_ROOT/scripts/run_shockwave.py" --merge --out "$OUT" --ns $NS --runs "$N_RUNS" "${ARGS[@]}"
log "wrote $OUT"
