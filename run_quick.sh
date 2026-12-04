#!/usr/bin/env bash
# Run the workload suite with reduced sizes or trial counts where supported.
# Results go to results/quick/.
set -euo pipefail
cd "$(dirname "$0")"
export ZERA_QUICK=1 RESULTS="$PWD/results/quick"
exec ./run_all.sh "$@"
