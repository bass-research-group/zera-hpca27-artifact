#!/usr/bin/env bash
# Build and verify the paper's Zera workloads with the installed compiler.
set -euo pipefail
cd "$(dirname "$0")/.."
export RESULTS="${RESULTS:-$PWD/results/verify}"
export ZERA_PY="${ZERA_PY:-python3}"
export ZERA_VERIFY_ONLY=1
source ./env.sh
unset NTT_BUILD_ONLY SKIP_BUILD
if [[ $ZERA_PY == "$ZERA_ROOT/.venv/bin/python" && ! -x $ZERA_PY ]]; then
  export ZERA_PY=python3
fi
if (($# == 0)); then
  set -- orion plonky3 ntt merkle sumcheck msm
fi
for workload in "$@"; do
  case "$workload" in
    orion|plonky3) scripts=("fig_end2end_$workload") ;;
    ntt) scripts=(tab_ntt fig_ntt_ablation) ;;
    merkle|msm) scripts=("tab_$workload") ;;
    sumcheck) scripts=(tab_sumcheck_lowering) ;;
    *) echo "Usage: $0 [orion|plonky3|ntt|merkle|sumcheck|msm ...]" >&2; exit 2 ;;
  esac
  for experiment in "${scripts[@]}"; do
    log="$RESULTS/$experiment.verify.log"
    printf 'Checking %s (log %s)\n' "$experiment" "$log"
    if ! "experiments/$experiment.sh" >"$log" 2>&1; then
      tail -n 30 "$log" >&2
      exit 1
    fi
  done
  printf 'PASS %s\n' "$workload"
done
