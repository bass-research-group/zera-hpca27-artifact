#!/usr/bin/env bash
# Per-kernel GPU utilization for the batched NTT ablation (default 2^21, batch=20).
# Usage: ./run_ablation_smutil_membw_ncu.sh [log_n] [batch]
# Example: ./run_ablation_smutil_membw_ncu.sh 16 20
#
# Reports four different notions of "SM utilization" because they answer
# different questions:
#   sm_busy_pct   sm__cycles_active   -- fraction of elapsed cycles with >=1 warp
#                                        resident. Saturates at ~100% whenever the
#                                        grid covers all SMs, so it does NOT
#                                        discriminate between these variants.
#   occupancy_pct sm__warps_active    -- achieved occupancy: resident warps vs the
#                                        hardware maximum.
#   issue_pct     smsp__issue_active  -- issue-slot utilization (warp scheduler
#                                        actually issued an instruction).
#   sm_tput_pct   sm__throughput      -- SM pipe throughput ("Compute (SM)
#                                        Throughput" in Nsight's SpeedOfLight).
# Memory is the absolute DRAM traffic rate (GB/s), not a percent of peak.
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_HOME=/usr/local/cuda-12.9
KITBUILD=/home/mrowkam/kitsune_mario/build
OCILK_DIR=$KITBUILD/lib/clang/19/lib/x86_64-unknown-linux-gnu
export LD_LIBRARY_PATH=$KITBUILD/lib/clang/19/lib:$OCILK_DIR:$CUDA_HOME/lib64:/home/mrowkam/icicle/build
export CUDAABI_TARGET=sm_80
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend
NCU=/usr/local/cuda-12.9/bin/ncu
PY=/home/mrowkam/zera-icicle-benchmarks/chengyuan_bench/.venv/bin/python
LOG_N=${1:-21}
BATCH=${2:-20}
TRIALS=1
WARMUP=5
# Balanced fusion launches: ceil(log_n / MTILE). MTILE=10 for 2LP/VEC/CUDA; 6 for radix-64.
FUSED_LAUNCHES=$(( (LOG_N + 9) / 10 ))
R64_LAUNCHES=$(( (LOG_N + 5) / 6 ))
OUT=ablation_smutil_membw_2p${LOG_N}_b${BATCH}.csv
RAWDIR=/tmp/ncu_abl_smutil_2p${LOG_N}_b${BATCH}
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
  "ICICLE|abl_icicle|$((WARMUP * 5))|5|regex:ntt[0-9]|reorder"
)

aggregate() {
  local label="$1" raw="$2"
  env -i PATH=/usr/bin:/bin HOME=/tmp PYTHONNOUSERSITE=1 "$PY" - "$label" "$raw" "$OUT" <<'PY'
import csv, sys
from io import StringIO
label, raw, out = sys.argv[1:4]
text = open(raw, errors="replace").read()
idx = text.find('"ID"')
if idx < 0:
    open(out, "a").write(f"{label},NA,NA,NA,NA,NA,NA,0,0\n")
    print(f"{label}: NO DATA")
    raise SystemExit(0)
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
PY
}

for job in "${JOBS[@]}"; do
  IFS='|' read -r label bin skip count kregex <<<"$job"
  echo "==== $label ($bin) skip=$skip count=$count ====" >&2
  if [[ ! -x ./$bin ]]; then
    echo "$label,NA,NA,NA,NA,NA,NA,0,0" >> "$OUT"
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
    continue
  }
  aggregate "$label" "$raw"
done

echo >&2
echo ">>> $OUT" >&2
cat "$OUT"
