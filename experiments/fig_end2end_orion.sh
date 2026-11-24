#!/usr/bin/env bash
# Fig. "perf-end2end" (b): Orion (GKR + RS/FRI polynomial commitment) end-to-end
# proof time, 2^16..2^21. The published numbers come from the STANDALONE
# implementations in src/orion/standalone (gkr/ on nezha):
#   orion_1t / orion_20t       : orion_gkr.cpp     (C++ "vanilla", OpenMP), 1 / 20 threads
#   zera_cpu_1t / zera_cpu_20t : zera_gkr_cpu.cpp  (Zera-annotated, OpenCilk), 1 / 20 workers
#   zera_gpu                   : zera_gkr_gpu.cpp  (same protocol, cilk_gpu_for -> Kitsune via ock++)
# Both CPU programs sweep 2^16..2^21 internally and print "Total: <ms>" per size;
# zera_gkr_gpu sweeps 2^16..2^21 (ORION_SIZES overrides). --verify-* modes check GKR, RS, Merkle, FRI and
# the polynomial commitment.
#
# zera_gkr_gpu.cpp is the version that produced the published Zera-GPU line
# (2026-03-31), recovered from editor history; zera_gkr.cpp was later rewritten into
# a different Orion variant (expander + code switching) and is NOT used. The Zera
# port of the original Orion repository (src/orion/zera_orion) is also not used.
# Output: $RESULTS/fig_end2end_orion.csv (seconds), $RESULTS/fig_end2end_orion_verify.txt
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/orion/standalone"
B=$(build_dir orion)
OCILK_LIB="$OPENCILK_ROOT/lib/clang/19/lib/x86_64-unknown-linux-gnu"

if [ -z "${SKIP_BUILD:-}" ]; then
  log "build: orion_gkr (g++ -fopenmp)"
  g++ -O2 -march=native -fopenmp -o "$B/orion_gkr" "$SRC/orion_gkr.cpp" -I"$ZERA_INC"
  log "build: zera_gkr_cpu (OpenCilk)"
  "$OPENCILK_ROOT/bin/clang++" -std=c++20 -O2 -fopencilk -march=native -o "$B/zera_gkr_cpu" "$SRC/zera_gkr_cpu.cpp" \
    -I"$ZERA_INC" -Wl,-rpath,"$OCILK_LIB"
  # Fastest verified setup: the external Shockwave Kitsune (SHOCKWAVE_KITSUNE/SHOCKWAVE_OCK,
  # as fig_end2end_shockwave.sh) with deferred sync, i.e. the [[tapir::deferred_sync]]
  # annotations in the source take effect. Falls back to the CMA Kitsune via ock++.py.
  if [ -n "${SHOCKWAVE_OCK:-}" ] && [ -d "${SHOCKWAVE_KITSUNE:-/nonexistent}" ]; then
    log "build: zera_gkr_gpu (external Kitsune, deferred sync)"
    ( export OPENCILK_PATH="$OPENCILK_ROOT" KITSUNE_PATH="$SHOCKWAVE_KITSUNE" CUDA_HOME="$CUDA_HOME"
      python3 "$SHOCKWAVE_OCK" -std=c++20 -O2 -DDEFERRED_SYNC_ENABLED -o "$B/zera_gkr_gpu" "$SRC/zera_gkr_gpu.cpp" -I"$ZERA_INC" ) \
      > "$B/zera_gkr_gpu.build.log" 2>&1 || die "zera_gkr_gpu build failed (see $B/zera_gkr_gpu.build.log)"
  else
    log "build: zera_gkr_gpu (CMA Kitsune via ock++, deferred sync)"
    python3 "$ZERA_ROOT/src/kernels/ock++.py" -std=c++20 -O2 -DDEFERRED_SYNC_ENABLED -o "$B/zera_gkr_gpu" "$SRC/zera_gkr_gpu.cpp" -I"$ZERA_INC" \
      > "$B/zera_gkr_gpu.build.log" 2>&1 || die "zera_gkr_gpu build failed (see $B/zera_gkr_gpu.build.log)"
  fi
fi
if [ -n "${SHOCKWAVE_OCK:-}" ] && [ -d "${SHOCKWAVE_KITSUNE:-/nonexistent}" ]; then
  KIT_LIB="$SHOCKWAVE_KITSUNE/lib/clang/19/lib"
else
  KIT_LIB="$ZERA_CC_ROOT/lib/clang/19/lib"
fi

gpu_check
cd "$B"
export LD_LIBRARY_PATH="$OCILK_LIB:$LD_LIBRARY_PATH"
# zera_gkr_gpu is built by Kitsune and must load Kitsune's libopencilk (it has __cilkrts_tls_worker)
KIT_LIBPATH="$KIT_LIB:$KIT_LIB/x86_64-unknown-linux-gnu:$LD_LIBRARY_PATH"
LOG="$RESULTS/fig_end2end_orion.log"; : > "$LOG"
VER="$RESULTS/fig_end2end_orion_verify.txt"; : > "$VER"
for m in gkr rs merkle fri polycommit; do
  echo "zera_gkr_cpu --verify-$m (20 workers): $(CILK_NWORKERS=20 timeout 600 ./zera_gkr_cpu --verify-$m 2>&1 | grep -iE "overall|pass|fail" | tail -1)" | tee -a "$VER"
done
for m in gkr rs merkle fri polycommit; do
  echo "zera_gkr_gpu --verify-$m: $(env LD_LIBRARY_PATH="$KIT_LIBPATH" timeout 900 ./zera_gkr_gpu --verify-$m 2>&1 | grep -iE "overall|pass|fail" | tail -1)" | tee -a "$VER"
done
echo "orion_gkr --verify-polycommit (20 threads): $(OMP_NUM_THREADS=20 timeout 600 ./orion_gkr --verify-polycommit 2>&1 | grep -iE "overall" | tail -1)" | tee -a "$VER"

sweep() {  # sweep <name> <env...> -- <binary> : prints "logn,seconds" lines
  local name=$1; shift
  local o; o=$(env "$@" 2>&1) || true
  { echo "### $name"; echo "$o"; } >> "$LOG"
  awk '/logn=/{match($0,/logn=[0-9]+/); n=substr($0,RSTART+5,RLENGTH-5)} /^ *Total: /{printf "%s,%.5f\n", n, $2/1000}' <<<"$o"
}
log "orion_gkr 1 thread";    sweep orion_1t     OMP_NUM_THREADS=1  ./orion_gkr    > o1.csv
log "orion_gkr 20 threads";  sweep orion_20t    OMP_NUM_THREADS=20 ./orion_gkr    > o20.csv
log "zera_gkr_cpu 1 worker"; sweep zera_cpu_1t  CILK_NWORKERS=1    ./zera_gkr_cpu > z1.csv
log "zera_gkr_cpu 20 workers"; sweep zera_cpu_20t CILK_NWORKERS=20 ./zera_gkr_cpu > z20.csv
log "zera_gkr_gpu";            sweep zera_gpu     LD_LIBRARY_PATH="$KIT_LIBPATH" CILK_NWORKERS=20 ./zera_gkr_gpu > zg.csv

OUT="$RESULTS/fig_end2end_orion.csv"
echo "logn,orion_1t,orion_20t,zera_cpu_1t,zera_cpu_20t,zera_gpu" > "$OUT"
for lg in 16 17 18 19 20 21; do
  g() { awk -F, -v l="$lg" '$1==l{print $2}' "$1" | head -1; }
  echo "$lg,$(g o1.csv),$(g o20.csv),$(g z1.csv),$(g z20.csv),$(g zg.csv)" | tee -a "$OUT"
done
log "wrote $OUT"
