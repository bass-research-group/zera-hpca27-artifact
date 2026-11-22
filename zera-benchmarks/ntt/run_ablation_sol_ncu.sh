#!/usr/bin/env bash
# Duration-weighted SM / memory throughput (NCU SpeedOfLight) at 2^21 batch=20.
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
LOG_N=21
BATCH=20
TRIALS=1
WARMUP=5
OUT=ablation_sol_2p21_b20.csv
RAWDIR=/tmp/ncu_abl_sol
mkdir -p "$RAWDIR"
echo "variant,sm_throughput_pct,mem_throughput_pct,dram_throughput_pct,kernels,total_duration_ns" > "$OUT"

# label|binary|launch_skip|launch_count|[optional kernel-name regex]
# skip = warmup * kernels_per_call (+ icicle twiddle init)
JOBS=(
  "Radix-2 single stream|zera_abl_radix2_ss|$((WARMUP * LOG_N * BATCH))|$((LOG_N * BATCH))|"
  "1LP Radix-2|zera_abl_radix2|$((WARMUP * LOG_N))|$LOG_N|"
  "Radix-64|zera_abl_radix64|$((WARMUP * 4))|4|"
  "2LP|zera_abl_twolevel|$((WARMUP * 3))|3|"
  "VEC_MEM|zera_abl_vecmem|$((WARMUP * 3))|3|"
  "VEC_MEM-CUMATH|zera_abl_optimized|$((WARMUP * 3))|3|"
  "CUDA|cuda_batched|$((WARMUP * 3))|3|"
  # icicle: filter to NTT kernels only; 5 kernels/call × 5 warmups
  "ICICLE|abl_icicle|$((WARMUP * 5))|5|regex:ntt[0-9]|reorder"
)

aggregate() {
  local label="$1" raw="$2"
  env -i PATH=/usr/bin:/bin HOME=/tmp PYTHONNOUSERSITE=1 MPLBACKEND=Agg "$PY" - "$label" "$raw" "$OUT" <<'PY'
import csv, sys
from io import StringIO
label, raw, out = sys.argv[1:4]
text = open(raw, errors="replace").read()
idx = text.find('"ID"')
if idx < 0:
    open(out, "a").write(f"{label},NA,NA,NA,0,0\n")
    print(f"{label}: NO DATA")
    raise SystemExit(0)
rows = list(csv.DictReader(StringIO(text[idx:])))
by = {}
for r in rows:
    sec = r.get("Section Name") or ""
    if "Speed Of Light" not in sec:
        continue
    by.setdefault(r["ID"], {})[(r.get("Metric Name") or "").strip()] = (r.get("Metric Value") or "").replace(",", "")

def f(x):
    try: return float(x)
    except: return None

w_sm = w_mem = w_dram = tot = 0.0
n = 0
for m in by.values():
    dur, sm, mem, dram = f(m.get("Duration")), f(m.get("Compute (SM) Throughput")), f(m.get("Memory Throughput")), f(m.get("DRAM Throughput"))
    if None in (dur, sm, mem):
        continue
    w_sm += sm * dur; w_mem += mem * dur
    if dram is not None: w_dram += dram * dur
    tot += dur; n += 1
if tot <= 0:
    line = f"{label},NA,NA,NA,0,0"
else:
    line = f"{label},{w_sm/tot:.2f},{w_mem/tot:.2f},{w_dram/tot:.2f},{n},{int(tot)}"
open(out, "a").write(line + "\n")
print(line)
PY
}

for job in "${JOBS[@]}"; do
  IFS='|' read -r label bin skip count kregex <<<"$job"
  echo "==== $label ($bin) skip=$skip count=$count ====" >&2
  if [[ ! -x ./$bin ]]; then
    echo "$label,NA,NA,NA,0,0" >> "$OUT"
    echo "missing $bin" >&2
    continue
  fi
  raw="$RAWDIR/${label// /_}.csv"
  args=(--target-processes all --section SpeedOfLight --csv --kernel-name-base demangled
        --launch-skip "$skip" --launch-count "$count")
  if [[ -n "$kregex" ]]; then
    args+=(--kernel-name "$kregex")
  fi
  "$NCU" "${args[@]}" "./$bin" "$LOG_N" "$BATCH" "$TRIALS" >"$raw" 2>"$RAWDIR/${label// /_}.err" || {
    echo "ncu failed: $label" >&2
    tail -8 "$RAWDIR/${label// /_}.err" >&2 || true
    echo "$label,NA,NA,NA,0,0" >> "$OUT"
    continue
  }
  aggregate "$label" "$raw"
done

echo >&2
echo ">>> $OUT" >&2
cat "$OUT"
