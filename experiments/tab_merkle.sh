#!/usr/bin/env bash
# Tab. "merkle-perf": Merkle tree construction time (ms), BN254, 2^18..2^21 leaves.
#   BLAKE3   GPU : Zera                     (ICICLE: recorded only)
#   Poseidon GPU : Zeknox, Zera
#   Poseidon CPU : Zeknox (OpenMP), Zera (OpenCilk), 20 workers
# BLAKE3 uses the ICICLE field types and 128 BN254 elements per leaf.
# Poseidon uses the same Zeknox arithmetic on both sides and eight words per leaf.
# Output: $RESULTS/tab_merkle_raw.csv, $RESULTS/tab_merkle.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/merkle"
verify_only=${ZERA_VERIFY_ONLY:-0}
if [[ "$verify_only" == 1 ]]; then
  B=$(build_dir tab_merkle_verify)
else
  B=$(build_dir tab_merkle_native)
fi
ZEK="$THIRD_PARTY/zeknox/native"
POSEIDON="$ZERA_ROOT/zera-benchmarks/merkle-poseidon-vs-zeknox"
export CILK_NWORKERS="${CILK_NWORKERS:-20}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-20}"

if [ -z "${SKIP_BUILD:-}" ]; then
  CLANG="$ZERA_PREFIX/bin/clang++"
  [[ -x "$CLANG" ]] || die "Zera compiler not found at $CLANG"
  export PATH="$CUDA_HOME/bin:$PATH"
  GPU_FLAGS=(-std=c++20 -O2 -fzera "--cuda-path=$CUDA_HOME" "--cuabi-arch=$CUDAABI_TARGET")
  cd "$SRC"
  log "build: Zera BLAKE3 Merkle (GPU), paper version (ICICLE field types)"
  "$CLANG" "${GPU_FLAGS[@]}" -o "$B/zera_merkle_blake3" zera_merkle_icicle.cpp \
    -I"$ZERA_INC" -I"$ICICLE_ROOT/icicle/include"
  log "build: Zera Poseidon Merkle (CPU)"
  "$CLANG" -O3 -fopencilk -std=c++20 -DNDEBUG -I"$ZERA_INC" -I"$SRC" -I"$ZEK" \
    zera_merkle_poseidon_bn128.cpp -o "$B/zera_merkle_poseidon_cpu"
  if [[ "$verify_only" == 1 ]]; then
    "$CLANG" "${GPU_FLAGS[@]}" -o "$B/zera_merkle_blake3_sw" zera_merkle.cpp -I"$ZERA_INC"
    "$CLANG" "${GPU_FLAGS[@]}" -DNDEBUG -DZERA_GPU -o "$B/zera_merkle_poseidon_gpu" \
      zera_merkle_poseidon_bn128.cpp -I"$ZERA_INC" -I"$SRC" -I"$ZEK"
    log "build: independent BLAKE3 CPU reference"
    icicle_build "$B/blake3_merkle_verify" blake3_merkle_verify.cpp
  else
    log "build: ICICLE BLAKE3 Merkle"
    icicle_build "$B/icicle_merkle" icicle_merkle.cpp
    log "build: Zeknox Poseidon Merkle (GPU)"
    ZEKNOX_ROOT="$THIRD_PARTY/zeknox" POSEIDON_BUILD_DIR="$B/poseidon" bash "$POSEIDON/build.sh"
  fi
  log "build: Zeknox Poseidon Merkle (CPU)"
  g++ -O3 -fopenmp -std=c++17 -DNDEBUG -I"$ZEK" \
    -x c++ "$ZEK/poseidon/element_bn128.cu" -x c++ "$ZEK/poseidon/poseidon_bn128.cu" -x none \
    "$ZEK/poseidon/poseidon.cpp" zeknox_merkle_poseidon_cpu.cpp -o "$B/zeknox_merkle_poseidon_cpu"
fi

gpu_check
cd "$B"
if [[ "$verify_only" == 1 ]]; then
  verify_dir="$RESULTS/tab_merkle_verify"
  mkdir -p "$verify_dir"
  launch="^kitcuda: (nested )?kernel '_cuabi_kern_[^']+' launch parameters:$"
  for bin in zera_merkle_blake3 zera_merkle_blake3_sw; do
    verify_log="$verify_dir/$bin.log"
    inputs="$verify_dir/$bin.bin"
    cpu_log="$verify_dir/$bin-cpu.log"
    KITRT_VERBOSE=1 "./$bin" --verify "$inputs" >"$verify_log" 2>&1 || die "BLAKE3 verification failed. See $verify_log"
    ./blake3_merkle_verify "$inputs" >"$cpu_log" 2>&1 || die "BLAKE3 CPU reference failed. See $cpu_log"
    reference=$(sed -n 's/^root: //p' "$cpu_log")
    actual=$(sed -n 's/^root: //p' "$verify_log")
    [[ "$reference" =~ ^[0-9a-f]{64}$ && "$actual" == "$reference" ]] ||
      die "BLAKE3 root mismatch. See $verify_log and $cpu_log"
    grep -Eq "$launch" "$verify_log" || die "Missing BLAKE3 GPU launch. See $verify_log"
    log "verified $bin root against ICICLE CPU BLAKE3"
  done
  for bin in zera_merkle_poseidon_gpu zera_merkle_poseidon_cpu zeknox_merkle_poseidon_cpu; do
    KITRT_VERBOSE=1 "./$bin" 4 --verify >"$verify_dir/$bin.log" 2>&1 ||
      die "Poseidon verification failed. See $verify_dir/$bin.log"
  done
  reference=$(sed -n 's/^root: //p' "$verify_dir/zeknox_merkle_poseidon_cpu.log")
  [[ "$reference" =~ ^[0-9a-f]{64}$ ]] || die "Missing Zeknox CPU reference root in $verify_dir"
  for bin in zera_merkle_poseidon_gpu zera_merkle_poseidon_cpu; do
    actual=$(sed -n 's/^root: //p' "$verify_dir/$bin.log")
    [[ "$actual" == "$reference" ]] || die "Poseidon root mismatch. See $verify_dir/$bin.log"
  done
  grep -Eq "$launch" "$verify_dir/zera_merkle_poseidon_gpu.log" || die "Missing Poseidon GPU launch. See $verify_dir"
  log "verified Zera Poseidon CPU and GPU roots against Zeknox CPU at 2^8 leaves"
  exit 0
fi
LOG="$RESULTS/tab_merkle.log"; : > "$LOG"
RAW="$RESULTS/tab_merkle_raw.csv"
echo "impl,hash,device,leaves,ms" > "$RAW"
# Each harness sweeps 2^18..2^21 itself and prints CSV-like result lines;
# The separate GPU Poseidon harness uses eight words per leaf and reports medians.
log "ICICLE BLAKE3 GPU"
if ic=$(icicle_try ./icicle_merkle); then
  awk '/size=/{split($0,a,"size="); n=a[2]+0} /^avg time:/{print "icicle,blake3,gpu,"n","$3; rows++} END {exit rows!=4}' \
    <<<"$ic" >> "$RAW" || die "Missing ICICLE Merkle timings. See $RESULTS/icicle_runs.log"
else
  [[ $? == 3 ]] || die "ICICLE Merkle failed. See $RESULTS/icicle_runs.log"
  for n in 262144 524288 1048576 2097152; do echo "icicle,blake3,gpu,$n,LICENSE" >> "$RAW"; done
fi

measure() {
  local bin=$1 parser=$2; shift 2
  [[ -x "./$bin" ]] || die "Merkle binary missing: $B/$bin"
  "./$bin" "$@" 2>>"$LOG" | tee -a "$LOG" | awk -F, "$parser"' END {exit rows!=4}' >> "$RAW" \
    || die "Merkle run failed or emitted incomplete timings for $bin. See $LOG"
}
log "Zera BLAKE3 GPU (paper version)"
measure zera_merkle_blake3 '/size=/{split($0,a,"size="); n=a[2]+0} /^avg time:/{split($0,t,/ /); print "zera,blake3,gpu,"n","t[3]; rows++}'
log "Poseidon GPU (Zera and Zeknox, eight words per leaf)"
ZEKNOX_ROOT="$THIRD_PARTY/zeknox" POSEIDON_BUILD_DIR="$B/poseidon" \
  POSEIDON_RESULTS="$RESULTS/tab_merkle_poseidon_gpu" \
  "$ZERA_PY" "$POSEIDON/run.py"
"$ZERA_PY" - "$RESULTS/tab_merkle_poseidon_gpu/summary.csv" >>"$RAW" <<'PY'
import csv
import sys

with open(sys.argv[1]) as stream:
    for row in csv.DictReader(stream):
        for implementation in ("zera", "zeknox"):
            print(f"{implementation},poseidon,gpu,{row['leaves']},{row[f'{implementation}_median_ms']}")
PY
log "Zera Poseidon CPU"
measure zera_merkle_poseidon_cpu '$1=="zera"{print "zera,poseidon,cpu,"$3","$4; rows++}' 8
log "Zeknox Poseidon CPU"
measure zeknox_merkle_poseidon_cpu '$1=="zeknox"{print "zeknox,poseidon,cpu,"$4","$5; rows++}' 8
# The GPU harness validates the full tree and checks every timed root.
grep -E "root" "$LOG" > "$RESULTS/tab_merkle_roots.txt" || true

"$ZERA_PY" "$ZERA_ROOT/scripts/make_tables.py" merkle "$RAW" "$RESULTS/tab_merkle.csv"
log "wrote $RESULTS/tab_merkle.csv"
