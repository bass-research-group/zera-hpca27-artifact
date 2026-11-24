#!/usr/bin/env bash
# Fig. "perf-end2end" (c): Plonky3 BabyBear Keccak trace+prove time (s),
# num_hashes = 2^9..2^14, median of 3 runs after one warm-up at 2^9.
#   cpp_serial / cpp_parallel (20 workers) : C++ translation (OpenCilk)
#   cpp_gpu                                : Zera-GPU (Kitsune LDE + OpenCilk rest)
#   rust_serial / rust_parallel            : upstream Plonky3 @ c838a4cd + patches/Plonky3.patch
#       (--num-hashes, trace/prove timers); fetched by scripts/fetch_third_party.sh Plonky3,
#       built with rustc 1.95 (PLONKY3_RS / PLONKY3_RUST_TOOLCHAIN in env.sh)
# Output: $RESULTS/fig_end2end_plonky3.csv (same columns as the 2026-07-30 report)
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/plonky3"
OCILK_LIB="$OPENCILK_ROOT/lib/clang/19/lib/x86_64-unknown-linux-gnu"
EXPS=$(pick "9 11" "9 10 11 12 13 14")
RUNS=3

# The GPU example links Kitsune's runtime (kitrt) against host code compiled by
# the OpenCilk frontend. On nezha neither Kitsune build ships a Cilk runtime with
# the OpenCilk ABI symbols the host code needs (__cilkrts_tls, ...), so the GPU
# link fails; the published GPU numbers were built with a different Kitsune
# (/home/ubuntu/kitsune). The CPU columns still build and run.
KITBUILD="${PLONKY3_KITBUILD:-$ZERA_NTT_CC_ROOT}"
KIT_LIB="$KITBUILD/lib/clang/19/lib"
if [ -z "${SKIP_BUILD:-}" ]; then
  MK=(make -C "$SRC" BUILD=release OPENCILK_CXX="$OPENCILK_ROOT/bin/clang++" OC_OCILK_DIR="$OCILK_LIB" KITBUILD="$KITBUILD" CUDA_HOME="$CUDA_HOME")
  log "build: C++ (OpenCilk) example"
  "${MK[@]}" example >"$(build_dir plonky3)/build.log" 2>&1 || die "Plonky3 CPU build failed, see build/plonky3/build.log"
  log "build: GPU (Kitsune) example"
  # GPU host objects are compiled by OpenCilk against Kitsune's Cilk runtime
  # (OPENCILK_RT_FLAGS) so they link with kitrt; see env.sh.
  make -C "$SRC" BUILD=release OPENCILK_CXX="$OPENCILK_CXX" OC_OCILK_DIR="$OPENCILK_RT_LIB" \
    KITBUILD="$KITBUILD" CUDA_HOME="$CUDA_HOME" example-gpu >"$(build_dir plonky3)/build_gpu.log" 2>&1 \
    || log "  GPU build failed (see build/plonky3/build_gpu.log); cpp_gpu column will be missing"
  if [ -n "${PLONKY3_RS:-}" ]; then
    log "build: Rust Plonky3 (serial / parallel)"
    ( cd "$PLONKY3_RS"
      CARGO_TARGET_DIR=target/bench-serial RUSTFLAGS='-C target-cpu=native' cargo "+$PLONKY3_RUST_TOOLCHAIN" build --release --no-default-features -p p3-keccak-air --example prove_baby_bear_sha256
      CARGO_TARGET_DIR=target/bench-parallel RUSTFLAGS='-C target-cpu=native' cargo "+$PLONKY3_RUST_TOOLCHAIN" build --release --features parallel -p p3-keccak-air --example prove_baby_bear_sha256 )
  fi
fi

gpu_check
LOG="$RESULTS/fig_end2end_plonky3.log"; : > "$LOG"
OUT="$RESULTS/fig_end2end_plonky3.csv"
echo "log_num_hashes,num_hashes,implementation,workers,run_1_seconds,run_2_seconds,run_3_seconds,median_seconds" > "$OUT"
# All binaries print a "trace+prove" phase time in seconds.
tp() { local o; o=$("$@" 2>&1) || true; echo "$o" >> "$LOG"; grep -iE "trace\+prove" <<<"$o" | grep -oE "[0-9]+\.[0-9]+" | head -1; }
measure() {  # measure <impl> <workers> <cmd...>   (num hashes appended)
  local impl=$1 w=$2; shift 2
  tp "$@" --num-hashes 512 >/dev/null    # warm-up
  for e in $EXPS; do
    local n=$((1 << e)) ts=()
    for _ in $(seq $RUNS); do ts+=("$(tp "$@" --num-hashes $n)"); done
    local med; med=$(printf "%s\n" "${ts[@]}" | sort -g | sed -n 2p)
    echo "$e,$n,$impl,$w,${ts[0]},${ts[1]},${ts[2]},$med" | tee -a "$OUT"
  done
}
cd "$SRC"
LD_LIBRARY_PATH="$OCILK_LIB:$LD_LIBRARY_PATH" CILK_NWORKERS=1  measure cpp_serial 1 build/release/prove_baby_bear_sha256
LD_LIBRARY_PATH="$OCILK_LIB:$LD_LIBRARY_PATH" CILK_NWORKERS=20 measure cpp_parallel 20 build/release/prove_baby_bear_sha256
if [ -x build/gpu/prove_baby_bear_sha256 ]; then
  LD_LIBRARY_PATH="$KIT_LIB:$KIT_LIB/x86_64-unknown-linux-gnu:$CUDA_HOME/lib64:$LD_LIBRARY_PATH" CILK_NWORKERS=20 \
    measure cpp_gpu 20 build/gpu/prove_baby_bear_sha256
else
  log "cpp_gpu skipped: GPU binary not built"
fi
if [ -n "${PLONKY3_RS:-}" ]; then
  RUST_LOG=error RAYON_NUM_THREADS=1  measure rust_serial 1 "$PLONKY3_RS/target/bench-serial/release/examples/prove_baby_bear_sha256"
  RUST_LOG=error RAYON_NUM_THREADS=20 measure rust_parallel 20 "$PLONKY3_RS/target/bench-parallel/release/examples/prove_baby_bear_sha256"
else
  log "PLONKY3_RS not set: Rust columns skipped (recorded values in results/expected/)"
fi
log "wrote $OUT"
