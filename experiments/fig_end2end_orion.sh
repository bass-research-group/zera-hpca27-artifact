#!/usr/bin/env bash
# Figure 4(b): standalone Orion prover computation through FRI commitments
# across OpenMP, OpenCilk, and Zera GPU. Component checks run separately.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/orion/standalone"
B=$(build_dir orion)
CXX="$ZERA_PREFIX/bin/clang++"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"

if [[ -z "${SKIP_BUILD:-}" ]]; then
  [[ -x "$CXX" ]] || die "native Zera compiler not found at $CXX"
  log "build: Orion OpenMP, OpenCilk, and Zera GPU"
  g++ -O2 -march=native -fopenmp -o "$B/orion_gkr" "$SRC/orion_gkr.cpp" -I"$ZERA_INC"
  "$CXX" -std=c++20 -O2 -fopencilk -march=native -o "$B/zera_gkr_cpu" "$SRC/zera_gkr_cpu.cpp" -I"$ZERA_INC"
  "$CXX" -std=c++20 -O2 -fzera --cuda-path="$CUDA_HOME" --cuabi-arch="$CUDAABI_TARGET" \
    -DDEFERRED_SYNC_ENABLED -o "$B/zera_gkr_gpu" "$SRC/zera_gkr_gpu.cpp" -I"$ZERA_INC" \
    >"$B/zera_gkr_gpu.build.log" 2>&1 || die "Orion GPU build failed, see $B/zera_gkr_gpu.build.log"
fi

gpu_check
LOG="$RESULTS/fig_end2end_orion.log"
VER="$RESULTS/fig_end2end_orion_verify.txt"
: >"$LOG"
: >"$VER"
scratch=$(mktemp -d "$B/figure4.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

verify() {
  local binary=$1 mode=$2 workers=$3 timeout_s=$4 trace=$5
  local output="$scratch/verify.log"
  printf '### %s --verify-%s\n' "$binary" "$mode" >>"$LOG"
  local status=0
  env CILK_NWORKERS="$workers" OMP_NUM_THREADS="$workers" KITRT_VERBOSE="$trace" \
    timeout "$timeout_s" "$B/$binary" "--verify-$mode" >"$output" 2>&1 || status=$?
  cat "$output" >>"$LOG"
  [[ "$status" -eq 0 ]] || die "$binary --verify-$mode exited $status, see $LOG"
  grep -Fxq 'Overall: ALL PASS' "$output" || die "$binary --verify-$mode did not verify, see $LOG"
  if [[ "$trace" == 1 ]]; then
    grep -Eq "^kitcuda: (nested )?kernel '_cuabi_kern_[^']+' launch parameters:$" "$output" \
      || die "$binary --verify-$mode did not launch a CUDA kernel, see $LOG"
  fi
  printf '%s --verify-%s (%s workers): ALL PASS\n' "$binary" "$mode" "$workers" | tee -a "$VER"
}

for mode in gkr rs merkle fri polycommit; do
  verify zera_gkr_cpu "$mode" 20 600 0
done
verify zera_gkr_gpu gkr 20 900 1
for mode in rs merkle fri polycommit; do
  verify zera_gkr_gpu "$mode" 20 900 0
done
verify orion_gkr polycommit 20 600 0
if [[ "${ZERA_VERIFY_ONLY:-0}" == 1 ]]; then
  exit 0
fi

read -r -a sizes <<<"${ORION_SIZES:-$(pick "16 18" "16 17 18 19 20 21")}"
sweep() {
  local variant=$1
  shift
  log "measure Orion $variant"
  printf '### %s\n' "$variant" >>"$LOG"
  local output="$scratch/$variant.log" status=0
  env ORION_SIZES="${sizes[*]}" KITRT_VERBOSE=0 "$@" >"$output" 2>&1 || status=$?
  cat "$output" >>"$LOG"
  [[ "$status" -eq 0 ]] || die "$variant exited $status, see $LOG"
  awk -v sizes="${sizes[*]}" '
    BEGIN { count = split(sizes, expected, " ") }
    /^=== .*logn=/ {
      match($0, /logn=[0-9]+/)
      n = substr($0, RSTART + 5, RLENGTH - 5)
    }
    $1 == "Total:" {
      if (++rows > count || n != expected[rows] || $2 !~ /^[0-9]+\.[0-9]+$/ || $3 != "ms")
        exit 1
      printf "%.5f\n", $2 / 1000
      n = ""
    }
    END { if (rows != count) exit 1 }
  ' "$output" >"$scratch/$variant.csv" || die "missing or invalid timings for $variant, see $LOG"
}

sweep orion_1t OMP_NUM_THREADS=1 "$B/orion_gkr"
sweep orion_20t OMP_NUM_THREADS=20 "$B/orion_gkr"
sweep zera_cpu_1t CILK_NWORKERS=1 "$B/zera_gkr_cpu"
sweep zera_cpu_20t CILK_NWORKERS=20 "$B/zera_gkr_cpu"
sweep zera_gpu CILK_NWORKERS=20 "$B/zera_gkr_gpu"

OUT="$RESULTS/fig_end2end_orion.csv"
{
  printf 'logn,orion_1t,orion_20t,zera_cpu_1t,zera_cpu_20t,zera_gpu\n'
  paste -d, <(printf '%s\n' "${sizes[@]}") "$scratch"/{orion_1t,orion_20t,zera_cpu_1t,zera_cpu_20t,zera_gpu}.csv
} >"$OUT"
log "wrote $OUT"
