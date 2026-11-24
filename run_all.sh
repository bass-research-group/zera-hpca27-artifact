#!/usr/bin/env bash
# Reproduce all paper results: run every experiment, then plot and compare.
# Usage: ./run_all.sh [experiment ...]      e.g. ./run_all.sh fig_ntt_ablation tab_ntt
# A failing experiment is reported and the others continue.
# Requires an otherwise idle GPU; see REPRODUCE-ALL.md for expected run times.
set -uo pipefail
cd "$(dirname "$0")"
source ./env.sh; source ./scripts/common.sh

ALL=(tab_loc fig_ntt_ablation fig_hw_util tab_ntt tab_merkle tab_msm
     tab_sumcheck_lowering fig_end2end_shockwave fig_sumcheck fig_end2end_orion
     fig_end2end_plonky3 fig_memory)
SEL=("${@:-${ALL[@]}}")

gpu_check
declare -A status
for e in "${SEL[@]}"; do
  log "===== $e ====="
  start=$(date +%s)
  if "./experiments/$e.sh" > "$RESULTS/$e.stdout" 2>&1; then status[$e]="ok"
  else status[$e]="FAILED (rc=$?, see $RESULTS/$e.stdout)"; fi
  status[$e]+=" [$(( $(date +%s) - start ))s]"
  log "$e: ${status[$e]}"
done

./scripts/plot_all.sh "$RESULTS" figures
"$ZERA_PY" scripts/make_tables.py compare "$RESULTS" | tee "$RESULTS/comparison.txt"
"$ZERA_PY" scripts/make_tables.py latex "$RESULTS" "$RESULTS/tables"

echo; echo "Summary:"
for e in "${SEL[@]}"; do printf "  %-24s %s\n" "$e" "${status[$e]}"; done
