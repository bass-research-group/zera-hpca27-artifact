#!/usr/bin/env bash
# Render every figure from a results directory.
# Usage: scripts/plot_all.sh <results dir> <figures dir>
#   scripts/plot_all.sh results/expected figures/expected   # published data
#   scripts/plot_all.sh results/run figures                  # your run
set -uo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
R="${1:-results/run}"; F="${2:-figures}"; mkdir -p "$F"
status=0
plot() {
  local figure=$1 input
  local -a inputs=()
  shift
  for input in "$@"; do
    [[ -f "$R/$input" ]] || return 0
    inputs+=("$R/$input")
  done
  if ! "$ZERA_PY" "plots/$figure.py" "${inputs[@]}" "$F/$figure" 2>&1 | sed '/findfont/d'; then
    printf 'Plot failed: %s\n' "$figure" >&2
    status=1
  fi
}
plot fig_ntt_ablation batched_ntt_ablation_b20.csv
plot fig_hw_util ablation_smutil_membw_2p16_b20.csv
plot fig_sumcheck fig_sumcheck.csv
plot fig_memory fig_memory.csv
plot fig_end2end fig_end2end_shockwave.csv fig_end2end_orion.csv fig_end2end_plonky3.csv
exit "$status"
