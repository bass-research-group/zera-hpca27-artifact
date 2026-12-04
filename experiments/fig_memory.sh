#!/usr/bin/env bash
# Fig. "memory-opt": effect of Zera GPU memory optimizations on Shockwave
# (slowdown of the `spartan_prove` time relative to Zera GPU with both on).
# Uses the reference experiment settings that produced the
# published figure (data 20250429-111330-ablation-*.csv, mean of 10 runs):
#   kitsune   : Zera GPU, defaults
#   no-malloc : KITCUDA_BIG_BLOCK_THRESHOLD=0        (small-allocation pooling off)
#   no-memops : KITCUDA_MEMOPS_THRESHOLD=2^40        (mem{cpy,set} offload off)
#   neither   : both off
# Shares the Zera-GPU Shockwave build with experiments/fig_end2end_shockwave.sh.
# Output: $RESULTS/fig_memory.csv (mean, as the paper), *_raw.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

BK=$(build_dir shockwave_native_fig4)
if [[ -z ${SKIP_BUILD:-} ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
  build_shockwave "$BK" --preset artifact-zera -DBUILD_WITH_NTT_DEFERRED_SYNC=ON
fi
[[ -x "$BK/cu-zksnark" ]] || die "missing Shockwave binary in $BK. Rerun without SKIP_BUILD."
gpu_check
NS=$(pick "16 18" "16 17 18 19 20 21")
N_RUNS=$(pick 2 10)
W="CILK_NWORKERS=${ZERA_GPU_WORKERS:-6},TASKSET=${ZERA_GPU_CPUS:-0-5}"
OUT="$RESULTS/fig_memory.csv"
unset KITCUDA_BIG_BLOCK_THRESHOLD KITCUDA_MEMOPS_THRESHOLD SPARTAN_CUDA SHOCKWAVE_PROFILE
"$ZERA_PY" "$ZERA_ROOT/scripts/run_shockwave.py" --out "$OUT" --ns $NS --runs "$N_RUNS" \
  --variant "kitsune:$BK/cu-zksnark:$W" \
  --variant "no-malloc:$BK/cu-zksnark:$W,KITCUDA_BIG_BLOCK_THRESHOLD=0" \
  --variant "no-memops:$BK/cu-zksnark:$W,KITCUDA_MEMOPS_THRESHOLD=1099511627776" \
  --variant "neither:$BK/cu-zksnark:$W,KITCUDA_BIG_BLOCK_THRESHOLD=0,KITCUDA_MEMOPS_THRESHOLD=1099511627776"
# the paper plots the MEAN over runs
cp "${OUT%.csv}_mean.csv" "$OUT"
log "wrote $OUT (mean); plot: plots/fig_memory.py $OUT figures/ablation-memory"
