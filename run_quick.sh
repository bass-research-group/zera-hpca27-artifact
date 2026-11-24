#!/usr/bin/env bash
# "Kick the tires" run: every experiment with reduced sizes and trial counts.
# Checks that everything builds, runs and verifies; timings are not comparable
# to the paper. Results go to results/quick/.
set -euo pipefail
cd "$(dirname "$0")"
export ZERA_QUICK=1 RESULTS="$PWD/results/quick"
exec ./run_all.sh "$@"
