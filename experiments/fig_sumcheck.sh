#!/usr/bin/env bash
# Fig. "hyrax-perf": batched cubic sumcheck (Hyrax step of SPARK in Shockwave),
# 2^16..2^21, seconds. The published series are the `spark_hyrax` phase timer
# of full Shockwave proofs (min over runs), e.g. hand-written CUDA at 2^16:
# figure 0.017306 s vs April run 0.017260 s; Zera CPU identical to the April
# opencilk run. They are therefore taken from experiments/fig_end2end_shockwave.sh,
# which records spark_hyrax for every proof ($RESULTS/fig_end2end_shockwave_spark_hyrax.csv).
#   spartan-zera-serial / -zera-cpu / -zera-gpu / -cuda : Shockwave variants
#   spartan-icicle-cpu / -icicle-gpu : ICICLE (licence no longer supported -> recorded)
# Output: $RESULTS/fig_sumcheck.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SW="$RESULTS/fig_end2end_shockwave_spark_hyrax.csv"
if [ ! -f "$SW" ]; then
  log "no $SW yet: running experiments/fig_end2end_shockwave.sh first"
  "$ZERA_ROOT/experiments/fig_end2end_shockwave.sh"
fi

# ICICLE sumcheck (GPU): try it, fall back to the recorded values on licence failure
SRC="$ZERA_ROOT/src/kernels/sumcheck"; B=$(build_dir fig_sumcheck)
D="$RESULTS/fig_sumcheck_parts"; rm -rf "$D"; mkdir -p "$D"   # no stale parts from earlier runs
[ -n "${SKIP_BUILD:-}" ] || icicle_build "$B/icicle_sumcheck" "$SRC/icicle_sumcheck.cpp" bls12_381
if ic=$(icicle_try "$B/icicle_sumcheck" "$D/icicle.raw.csv"); then
  printf '%s\n' "$ic" >>"$RESULTS/fig_sumcheck.log"
  if [[ "$ic" == *"Verification mismatch"* ]]; then die "ICICLE SumCheck verification failed. See $RESULTS/fig_sumcheck.log"; fi
  [[ -s "$D/icicle.raw.csv" ]] || die "ICICLE SumCheck did not write timings. See $RESULTS/fig_sumcheck.log"
  sed '1s/.*/n,spartan-icicle-gpu/' "$D/icicle.raw.csv" > "$D/icicle.csv"
else
  [[ $? == 3 ]] || die "ICICLE SumCheck failed. See $RESULTS/icicle_runs.log"
fi

# Shockwave spark_hyrax -> figure columns
"$ZERA_PY" - "$SW" "$D/shockwave.csv" <<'PY'
import csv, sys
src, dst = sys.argv[1:3]
m = {"time-serial": "spartan-zera-serial", "time-zera_cpu": "spartan-zera-cpu",
     "time-zera_gpu": "spartan-zera-gpu", "time-cuda": "spartan-cuda-gpu"}
rows = list(csv.DictReader(open(src)))
cols = [c for c in m if c in rows[0]]
with open(dst, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["n"] + [m[c] for c in cols])
    for r in rows: w.writerow([r["n"]] + [r[c] for c in cols])
PY
"$ZERA_PY" "$ZERA_ROOT/scripts/make_tables.py" sumcheck "$D" "$RESULTS/fig_sumcheck.csv"
log "wrote $RESULTS/fig_sumcheck.csv"
