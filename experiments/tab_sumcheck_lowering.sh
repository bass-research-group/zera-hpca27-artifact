#!/usr/bin/env bash
# Tab. "ablation-lowering": pattern-aware lowering of the SumCheck reduction.
# Harness: src/kernels/sumcheck/fusion_ablation.cpp (as run_pattern_ablation.sh,
# which produced the published numbers on 2026-06-16).
#   naive atomics          : --cuabi-naive-atomics (needs patches/kitsune-cma-naive-atomics.patch)
#   hierarchical reducer   : --cuabi-dont-fuse-reducers
#   hierarchical + fusion  : default Zera lowering
# Naive atomics only runs up to NAIVE_MAX_LOG (default 18); the paper reports
# larger sizes as "Time-out".
# Output: $RESULTS/tab_sumcheck_lowering.csv (ms)
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/sumcheck"
OCK="$ZERA_ROOT/src/kernels/ock++.py"
B=$(build_dir tab_sumcheck_lowering)
KIT_LIB="$ZERA_CC_ROOT/lib/clang/19/lib"
export LD_LIBRARY_PATH="$KIT_LIB:$KIT_LIB/x86_64-unknown-linux-gnu:$LD_LIBRARY_PATH"
FLAGS="-std=c++20 -O2 -I$ZERA_INC -I$ICICLE_ROOT/icicle/include -L$ICICLE_ROOT/build -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 -Wl,-rpath,$ICICLE_ROOT/build"
LOGS=$(pick "18" "18 19 20 21")
TRIALS=$(pick 5 20)
NAIVE_MAX_LOG="${NAIVE_MAX_LOG:-18}"

if [ -z "${SKIP_BUILD:-}" ]; then
  cd "$SRC"
  log "build: hierarchical + fusion (default)"
  python3 "$OCK" $FLAGS -o "$B/sc_fused" fusion_ablation.cpp
  log "build: hierarchical only"
  python3 "$OCK" $FLAGS --cuabi-dont-fuse-reducers -DABLATION_NO_FUSION -o "$B/sc_hier" fusion_ablation.cpp
  log "build: naive atomics"
  python3 "$OCK" $FLAGS --cuabi-naive-atomics -DABLATION_NAIVE_ATOMICS -o "$B/sc_naive" fusion_ablation.cpp \
    || log "  naive-atomics build failed: is patches/kitsune-cma-naive-atomics.patch applied to ZERA_CC_ROOT?"
fi

gpu_check
cd "$B"
OUT="$RESULTS/tab_sumcheck_lowering.csv"; LOG="$RESULTS/tab_sumcheck_lowering.log"; : > "$LOG"
echo "log_n,naive_atomics_ms,hierarchical_ms,hierarchical_fused_ms" > "$OUT"
# binaries print "<mode name>,<log>,<avg ms>" (and may segfault at exit afterwards)
ms() {
  [ -x "./$1" ] || { echo NA; return; }
  local o; o=$("./$1" "$2" "$TRIALS" 2>>"$LOG") || true
  awk -F, -v l="$2" '$2==l {print $3; exit}' <<<"$o"
}
for lg in $LOGS; do
  log "log_n=$lg"
  if [ "$lg" -le "$NAIVE_MAX_LOG" ]; then n=$(ms sc_naive "$lg"); else n=TIMEOUT; fi
  echo "$lg,${n:-NA},$(ms sc_hier "$lg"),$(ms sc_fused "$lg")" | tee -a "$OUT"
done
log "wrote $OUT"
