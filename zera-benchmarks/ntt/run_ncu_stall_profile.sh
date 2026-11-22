#!/usr/bin/env bash
# Profile ICICLE and Zera NTT with Nsight Compute stall + L1 load metrics.
# Build binaries first (e.g. ./run_icicle.sh and ./run_zera.sh), then run from anywhere:
#   bash ntt/run_ncu_stall_profile.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ICICLE_BIN="${ICICLE_NTT_BIN:-$SCRIPT_DIR/icicle_ntt}"
ZERA_BIN="${ZERA_NTT_BIN:-$SCRIPT_DIR/zera_ntt}"
NCU="${NCU:-ncu}"

# All warp state metrics (should sum to 100%)
METRICS="\
smsp__warp_issue_stalled_barrier_per_warp_active.pct,\
smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct,\
smsp__warp_issue_stalled_dispatch_stall_per_warp_active.pct,\
smsp__warp_issue_stalled_drain_per_warp_active.pct,\
smsp__warp_issue_stalled_imc_miss_per_warp_active.pct,\
smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_membar_per_warp_active.pct,\
smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_misc_per_warp_active.pct,\
smsp__warp_issue_stalled_no_instruction_per_warp_active.pct,\
smsp__warp_issue_stalled_not_selected_per_warp_active.pct,\
smsp__warp_issue_stalled_selected_per_warp_active.pct,\
smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_sleeping_per_warp_active.pct,\
smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_wait_per_warp_active.pct"

run_one() {
  local label="$1"
  local binary="$2"
  local out_csv="$3"
  if [[ ! -f "$binary" ]]; then
    echo "error: binary not found: $binary" >&2
    echo "  Build it first (see ntt/run_icicle.sh or ntt/run_zera.sh), or set ICICLE_NTT_BIN / ZERA_NTT_BIN." >&2
    exit 1
  fi
  if [[ ! -x "$binary" ]]; then
    echo "error: not executable: $binary" >&2
    exit 1
  fi
  echo "== NCU ($label) -> $out_csv =="
  "$NCU" --metrics "$METRICS" --csv -o "$out_csv" --force-overwrite "$binary"
}

run_one "icicle NTT" "$ICICLE_BIN" "$SCRIPT_DIR/stall_profile_icicle_ntt.csv"
run_one "zera NTT"   "$ZERA_BIN"   "$SCRIPT_DIR/stall_profile_zera_ntt.csv"

echo
echo "Wrote:"
echo "  $SCRIPT_DIR/stall_profile_icicle_ntt.csv"
echo "  $SCRIPT_DIR/stall_profile_zera_ntt.csv"
echo "Plot with: python3 ncu_graph.py"
