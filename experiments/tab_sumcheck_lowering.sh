#!/usr/bin/env bash
# Tab. "ablation-lowering": pattern-aware lowering of the SumCheck reduction.
# Harness: src/kernels/sumcheck/fusion_ablation.cpp (as run_pattern_ablation.sh,
# which produced the published numbers on 2026-06-16).
#   naive atomics          : --cuabi-naive-atomics
#   hierarchical reducer   : --cuabi-dont-fuse-reducers
#   hierarchical + fusion  : default Zera lowering
# Naive atomics only runs up to NAIVE_MAX_LOG (default 18). Larger sizes are
# marked NA in a fresh run and recorded as timeouts in the paper data.
# Output: $RESULTS/tab_sumcheck_lowering.csv (ms)
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/sumcheck"
B=$(build_dir tab_sumcheck_lowering_native)
LOGS=$(pick "18" "18 19 20 21")
TRIALS=$(pick 5 20)
NAIVE_MAX_LOG="${NAIVE_MAX_LOG:-18}"

if [ -z "${SKIP_BUILD:-}" ]; then
  CLANG="$ZERA_PREFIX/bin/clang++"
  [[ -x "$CLANG" ]] || die "Zera compiler not found at $CLANG"
  export PATH="$CUDA_HOME/bin:$PATH"
  FLAGS=(-std=c++20 -O2 -fzera "--cuda-path=$CUDA_HOME" "--cuabi-arch=$CUDAABI_TARGET"
    -I"$ZERA_INC" -I"$ICICLE_ROOT/icicle/include")
  cd "$SRC"
  log "build: hierarchical + fusion (default)"
  "$CLANG" "${FLAGS[@]}" -o "$B/sc_fused" fusion_ablation.cpp
  log "build: hierarchical only"
  "$CLANG" "${FLAGS[@]}" --cuabi-dont-fuse-reducers -DABLATION_NO_FUSION -o "$B/sc_hier" fusion_ablation.cpp
  log "build: naive atomics"
  "$CLANG" "${FLAGS[@]}" --cuabi-naive-atomics -DABLATION_NAIVE_ATOMICS -o "$B/sc_naive" fusion_ablation.cpp
fi

gpu_check
if [[ ${ZERA_VERIFY_ONLY:-0} == 1 ]]; then
  verify_dir="$RESULTS/tab_sumcheck_lowering_verify"
  mkdir -p "$verify_dir"
  for mode in naive hier fused; do
    verify_log="$verify_dir/$mode.log"
    KITRT_VERBOSE=1 ZERA_VERIFY_ONLY=1 "$B/sc_$mode" 12 >"$verify_log" 2>&1 ||
      die "SumCheck verification failed for $mode. See $verify_log"
    grep -Fq 'verified 16 reductions' "$verify_log" || die "Missing SumCheck verification result. See $verify_log"
    grep -Eq "^kitcuda: (nested )?kernel '_cuabi_kern_[^']+' launch parameters:$" "$verify_log" ||
      die "Missing SumCheck GPU launch. See $verify_log"
    log "verified SumCheck $mode at size 2^12"
  done
  exit 0
fi
cd "$B"
OUT="$RESULTS/tab_sumcheck_lowering.csv"; LOG="$RESULTS/tab_sumcheck_lowering.log"; : > "$LOG"
echo "log_n,naive_atomics_ms,hierarchical_ms,hierarchical_fused_ms" > "$OUT"
# Binaries print "<mode name>,<log>,<avg ms>".
ms() {
  local bin=$1 lg=$2 mode=$3 output timing
  [[ -x "./$bin" ]] || die "Sumcheck binary missing: $B/$bin"
  output=$("./$bin" "$lg" "$TRIALS" 2>>"$LOG") || die "Sumcheck failed for $bin at size 2^$lg. See $LOG"
  timing=$(awk -F, -v l="$lg" -v m="$mode" '$1==m && $2==l {print $3; exit}' <<<"$output")
  [[ "$timing" =~ ^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]] || die "Missing sumcheck timing from $bin at size 2^$lg. See $LOG"
  echo "$timing"
}
for lg in $LOGS; do
  log "log_n=$lg"
  if [ "$lg" -le "$NAIVE_MAX_LOG" ]; then n=$(ms sc_naive "$lg" "Naive Atomics"); else n=NA; fi
  hier=$(ms sc_hier "$lg" "No Fusion")
  fused=$(ms sc_fused "$lg" Fused)
  echo "$lg,$n,$hier,$fused" | tee -a "$OUT"
done
log "wrote $OUT"
