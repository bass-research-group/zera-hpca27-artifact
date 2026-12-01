#!/usr/bin/env bash
# Fig. "NTT-ablation": ablation of Zera optimizations on batched NTT
# (batch = 20, BN254), sizes 2^14 .. 2^21.
#   cpu        : serial host arithmetic
#   radix2_ss  : 1 kernel per radix-2 stage, single stream
#   radix2     : + concurrent streams across the batch          (TLP)
#   radix64    : + shared-memory radix-64 super-stages          (CHP, shallow)
#   twolevel   : + 2-level fused structure (MTILE=10)           (CHP)
#   vecmem     : + 128-bit vectorized memory access             (VMA)
#   vec_cumath : + CUDA-math raw Montgomery multiply
#   cuda       : hand-written nvcc reference, same algorithm
#   icicle     : ICICLE; its licence is no longer supported, so on the licence
#                error the paper's recorded value is used (see icicle_license.txt)
# Output: $RESULTS/batched_ntt_ablation_b20.csv
# Set NTT_BUILD_ONLY=1 to prepare the binaries for Nsight Compute.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/ntt"
B=$(build_dir ntt_ablation_native)

BATCH=20
LOGS=$(pick "14 16 18" "14 15 16 17 18 19 20 21")
TRIALS=$(pick 5 20)
verify_only=${ZERA_VERIFY_ONLY:-0}

if [ -z "${SKIP_BUILD:-}" ]; then
  NTT_CXX="$ZERA_ROOT/scripts/zera-cuda-cxx"
  NTT_INCLUDES=(-I"$ZERA_INC" -I"$ICICLE_SNARK_ROOT/icicle/include"
    -I"$ICICLE_SNARK_ROOT/icicle/backend/cuda/include")
  log "building NTT ablation variants in $B"
  cd "$B"
  "$NTT_CXX" -std=c++20 -O2 "${NTT_INCLUDES[@]}" -c "$SRC/ntt_host.cpp" -o ntt_host.o
  dev() {  # dev <name> <src> [defs...]
    local name=$1 src=$2; shift 2
    log "  zera_abl_$name"
    "$NTT_CXX" -std=c++20 -O2 "$@" "${NTT_INCLUDES[@]}" -c "$SRC/$src" -o "abl_$name.o"
    "$NTT_CXX" "abl_$name.o" ntt_host.o -o "zera_abl_$name"
  }
  log "  zera_abl_cpu"
  "$ZERA_PREFIX/bin/clang++" -std=c++20 -O2 "${NTT_INCLUDES[@]}" -c "$SRC/ntt_cpu.cpp" -o abl_cpu.o
  "$NTT_CXX" abl_cpu.o ntt_host.o -o zera_abl_cpu
  dev radix2_ss  ntt_radix2_singlestream.cpp
  dev radix2     ntt_radix2.cpp
  dev radix64    ntt_kernels.cpp -DMTILE=6  -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=0
  dev twolevel   ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=0
  dev vecmem     ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=1 -DUSE_CM_RAW=0
  dev optimized  ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=0 -DUSE_CM_RAW=1 -DUSE_VEC_COPY=1
  log "  cuda_batched (nvcc)"
  "$NVCC" -O3 -std=c++17 -arch=native --expt-relaxed-constexpr "${NTT_INCLUDES[@]}" "$SRC/cuda_batched.cu" -o cuda_batched
  if [[ "$verify_only" != 1 ]]; then
    log "  abl_icicle (ICICLE NTT)"
    icicle_build abl_icicle "$ZERA_ROOT/zera-benchmarks/ntt/ntt_icicle_bench.cpp"
  fi
fi
if [[ ${NTT_BUILD_ONLY:-0} == 1 ]]; then exit 0; fi

gpu_check
if [[ "$verify_only" == 1 ]]; then
  source "$ZERA_ROOT/scripts/ntt_verify.sh"
  verify_dir="$RESULTS/fig_ntt_ablation_verify"
  mkdir -p "$verify_dir"
  verify_ntt "$B/zera_abl_cpu" 12 2 'OK (2 transforms)' '' "$verify_dir/cpu.log"
  for name in radix2_ss radix2 radix64 twolevel vecmem optimized; do
    KZ_STRATEGY=balanced verify_ntt "$B/zera_abl_$name" 12 2 'OK (2 transforms)' _cuabi_kern_ "$verify_dir/$name.log"
  done
  verify_ntt "$B/cuda_batched" 12 2 '[cuda log12 b2] OK' '' "$verify_dir/cuda.log"
  exit 0
fi
cd "$B"
EXPECTED="$ZERA_ROOT/results/expected/batched_ntt_ablation_b20.csv"
OUT="$RESULTS/batched_ntt_ablation_b20.csv"
RUNLOG="$RESULTS/batched_ntt_ablation_b20.log"
: > "$RUNLOG"
ms() {
  local bin=$1 lg=$2 timing
  [[ -x "./$bin" ]] || die "NTT ablation binary missing: $B/$bin"
  timing=$("./$bin" "$lg" "$BATCH" "$TRIALS" 2>>"$RUNLOG" \
    | awk -F, -v n="$lg" -v b="$BATCH" '($1=="zera"||$1=="cuda") && $2==n && $3==b && !found++ {print $4}') \
    || die "NTT ablation failed for $bin at size 2^$lg. See $RUNLOG"
  [[ "$timing" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "Missing NTT timing from $bin at size 2^$lg. See $RUNLOG"
  echo "$timing"
}

echo "log_n,cpu_ms,radix2_ss_ms,radix2_ms,radix64_ms,twolevel_ms,vecmem_ms,vec_cumath_ms,cuda_ms,icicle_ms" > "$OUT"
for lg in $LOGS; do
  log "log_n=$lg"
  row="$lg"
  for bin in zera_abl_cpu zera_abl_radix2_ss zera_abl_radix2 zera_abl_radix64 zera_abl_twolevel \
             zera_abl_vecmem zera_abl_optimized cuda_batched; do
    timing=$(ms "$bin" "$lg")
    row+=",$timing"
  done
  if ic=$(icicle_try ./abl_icicle "$lg" "$BATCH" "$TRIALS"); then
    timing=$(awk -F, 'tolower($1)=="icicle"{print $4; exit}' <<<"$ic")
    [[ "$timing" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "Missing ICICLE NTT ablation timing at size 2^$lg"
  else
    [[ $? == 3 ]] || die "ICICLE NTT ablation failed at size 2^$lg. See $RESULTS/icicle_runs.log"
    timing=$(expected_col "$EXPECTED" "$lg" icicle_ms)
  fi
  row+=",$timing"
  echo "$row" | tee -a "$OUT"
done

if grep -q MISMATCH "$RUNLOG"; then die "correctness check FAILED, see $RUNLOG"; fi
log "correctness: $(grep -c ' OK' "$RUNLOG" || true) OK checks, 0 mismatches"
log "wrote $OUT"
