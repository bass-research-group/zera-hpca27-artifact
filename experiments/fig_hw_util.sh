#!/usr/bin/env bash
# Fig. "hw-util": per-variant GPU utilization of the batched NTT ablation
# (Nsight Compute: SM throughput and DRAM bandwidth), default 2^16, batch=20.
# Requires the binaries from experiments/fig_ntt_ablation.sh and access to GPU
# performance counters (RmProfilingAdminOnly=0, or run as root).
# Usage: fig_hw_util.sh [log_n=16] [batch=20]
# Output: $RESULTS/ablation_smutil_membw_2p<log_n>_b<batch>.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"
B=$(build_dir ntt_ablation_native)
[ -x "$B/zera_abl_optimized" ] || SKIP_BUILD= NTT_BUILD_ONLY=1 "$ZERA_ROOT/experiments/fig_ntt_ablation.sh"
gpu_check
cd "$B"
LOG_N=${1:-16}
BATCH=${2:-20}
TRIALS=1
WARMUP=5
# Balanced fusion launches: ceil(log_n / MTILE). MTILE=10 for 2LP/VEC/CUDA; 6 for radix-64.
FUSED_LAUNCHES=$(( (LOG_N + 9) / 10 ))
R64_LAUNCHES=$(( (LOG_N + 5) / 6 ))
OUT=$RESULTS/ablation_smutil_membw_2p${LOG_N}_b${BATCH}.csv
RAWDIR=$RESULTS/ncu_raw/ncu_abl_smutil_2p${LOG_N}_b${BATCH}
mkdir -p "$RAWDIR"
echo "Profiling log_n=$LOG_N batch=$BATCH → $OUT (fused launches=$FUSED_LAUNCHES, r64=$R64_LAUNCHES)" >&2

METRICS='sm__cycles_active.avg.pct_of_peak_sustained_elapsed'
METRICS+=',sm__warps_active.avg.pct_of_peak_sustained_active'
METRICS+=',smsp__issue_active.avg.pct_of_peak_sustained_active'
METRICS+=',sm__throughput.avg.pct_of_peak_sustained_elapsed'
METRICS+=',dram__bytes.sum.per_second'
METRICS+=',gpu__time_duration.avg'
METRICS+=',launch__grid_size'
METRICS+=',launch__block_size'

echo "variant,sm_busy_pct,occupancy_pct,issue_pct,sm_tput_pct,dram_gbps,min_grid,kernels,total_duration_ns" > "$OUT"

JOBS=(
  "Radix-2 single stream|zera_abl_radix2_ss|$((WARMUP * LOG_N * BATCH))|$((LOG_N * BATCH))|"
  "1LP Radix-2|zera_abl_radix2|$((WARMUP * LOG_N))|$LOG_N|"
  "Radix-64|zera_abl_radix64|$((WARMUP * R64_LAUNCHES))|$R64_LAUNCHES|"
  "2LP|zera_abl_twolevel|$((WARMUP * FUSED_LAUNCHES))|$FUSED_LAUNCHES|"
  "VEC_MEM|zera_abl_vecmem|$((WARMUP * FUSED_LAUNCHES))|$FUSED_LAUNCHES|"
  "VEC_MEM-CUMATH|zera_abl_optimized|$((WARMUP * FUSED_LAUNCHES))|$FUSED_LAUNCHES|"
  "CUDA|cuda_batched|$(((WARMUP + 1) * FUSED_LAUNCHES))|$FUSED_LAUNCHES|"
)

aggregate() {
  local label=$1 raw=$2 count=$3
  "$ZERA_PY" - "$label" "$raw" "$OUT" "$count" <<'PY'
import csv, sys
from io import StringIO
label, raw, out, count = sys.argv[1:5]
text = open(raw, errors="replace").read()
idx = text.find('"ID"')
if idx < 0:
    open(out, "a").write(f"{label},NA,NA,NA,NA,NA,NA,0,0\n")
    sys.exit(f"{label}: no Nsight Compute metric data in {raw}")
by = {}
for r in csv.DictReader(StringIO(text[idx:])):
    by.setdefault(r["ID"], {})[(r.get("Metric Name") or "").strip()] = \
        (r.get("Metric Value") or "").replace(",", "").strip()

def f(x):
    try: return float(x)
    except: return None

KEYS = {
    "busy": "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "occ":  "sm__warps_active.avg.pct_of_peak_sustained_active",
    "iss":  "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "tput": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "bw":   "dram__bytes.sum.per_second",
}
acc = {k: 0.0 for k in KEYS}
tot = 0.0
n = 0
grids = []
for m in by.values():
    dur = f(m.get("gpu__time_duration.avg"))
    vals = {k: f(m.get(v)) for k, v in KEYS.items()}
    if dur is None or any(v is None for v in vals.values()):
        continue
    for k, v in vals.items():
        acc[k] += v * dur
    g = f(m.get("launch__grid_size"))
    if g is not None:
        grids.append(int(g))
    tot += dur
    n += 1
if tot <= 0:
    line = f"{label},NA,NA,NA,NA,NA,NA,0,0"
else:
    line = (f"{label},{acc['busy']/tot:.2f},{acc['occ']/tot:.2f},{acc['iss']/tot:.2f},"
            f"{acc['tput']/tot:.2f},{acc['bw']/tot/1e9:.1f},{min(grids) if grids else 'NA'},"
            f"{n},{int(tot)}")
open(out, "a").write(line + "\n")
print(line)
if n != int(count) or tot <= 0:
    sys.exit(f"{label}: expected {count} kernels with utilization metrics, got {n} in {raw}")
PY
}

status=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r label bin skip count kregex <<<"$job"
  echo "==== $label ($bin) skip=$skip count=$count ====" >&2
  if [[ ! -x ./$bin ]]; then
    log "NTT profiling binary missing: $B/$bin"
    echo "$label,NA,NA,NA,NA,NA,NA,0,0" >> "$OUT"
    status=1
    continue
  fi
  raw="$RAWDIR/${label// /_}.csv"
  args=(--target-processes all --metrics "$METRICS" --csv --kernel-name-base demangled
        --launch-skip "$skip" --launch-count "$count")
  if [[ -n "$kregex" ]]; then
    args+=(--kernel-name "$kregex")
  fi
  "$NCU" "${args[@]}" "./$bin" "$LOG_N" "$BATCH" "$TRIALS" >"$raw" 2>"$RAWDIR/${label// /_}.err" || {
    echo "ncu failed: $label" >&2
    tail -5 "$RAWDIR/${label// /_}.err" >&2 || true
    echo "$label,NA,NA,NA,NA,NA,NA,0,0" >> "$OUT"
    status=1
    continue
  }
  aggregate "$label" "$raw" "$count" || status=1
done

echo >&2
echo ">>> $OUT" >&2
cat "$OUT"
# ICICLE: profiled only if its licence works (it does not any more; the paper's
# row was NA as well).
if icicle_try ./abl_icicle "$LOG_N" "$BATCH" 1 >/dev/null; then
  raw="$RAWDIR/ICICLE.csv"
  "$NCU" --target-processes all --metrics "$METRICS" --csv --kernel-name-base demangled \
    --launch-skip $((WARMUP * 5)) --launch-count 5 --kernel-name "regex:ntt[0-9]" \
    ./abl_icicle "$LOG_N" "$BATCH" "$TRIALS" >"$raw" 2>"$RAWDIR/ICICLE.err" || \
    die "ICICLE profiling failed. See $RAWDIR/ICICLE.err"
  aggregate ICICLE "$raw" 5 || status=1
else
  [[ $? == 3 ]] || die "ICICLE NTT check failed. See $RESULTS/icicle_runs.log"
  echo "ICICLE,NA,NA,NA,NA,NA,NA,0,0" >> "$OUT"
fi
[[ $status == 0 ]] || die "NTT profiling failed. See $RAWDIR"
