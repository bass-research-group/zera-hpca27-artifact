#!/usr/bin/env bash
# Render every figure from a results directory.
# Usage: scripts/plot_all.sh <results dir> <figures dir>
#   scripts/plot_all.sh results/expected figures/expected   # published data
#   scripts/plot_all.sh results/run figures                  # your run
set -uo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
R="${1:-results/run}"; F="${2:-figures}"; mkdir -p "$F"
py() { "$ZERA_PY" "$@" 2>&1 | grep -v findfont; }
[ -f "$R/batched_ntt_ablation_b20.csv" ]       && py plots/fig_ntt_ablation.py "$R/batched_ntt_ablation_b20.csv" "$F/fig_ntt_ablation"
[ -f "$R/ablation_smutil_membw_2p16_b20.csv" ] && py plots/fig_hw_util.py "$R/ablation_smutil_membw_2p16_b20.csv" "$F/fig_hw_util"
[ -f "$R/fig_sumcheck.csv" ]                    && py plots/fig_sumcheck.py "$R/fig_sumcheck.csv" "$F/fig_sumcheck"
[ -f "$R/fig_memory.csv" ]                      && py plots/fig_memory.py "$R/fig_memory.csv" "$F/fig_memory"
py plots/fig_end2end.py "$R/fig_end2end_shockwave.csv" "$R/fig_end2end_orion.csv" "$R/fig_end2end_plonky3.csv" "$F/fig_end2end"
true
