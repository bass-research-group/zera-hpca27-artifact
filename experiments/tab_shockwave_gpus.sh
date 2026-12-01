#!/usr/bin/env bash
# Table XI: verified Shockwave proof times for the selected NVIDIA GPU.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$ZERA_ROOT/scripts/common.sh"
if [[ "$ZERA_PY" == "$ZERA_ROOT/.venv/bin/python" && ! -x "$ZERA_PY" ]]; then
  ZERA_PY=python3
fi

: "${ZERA_PREFIX:?Set ZERA_PREFIX to the installed native Zera compiler prefix}"
compiler="$ZERA_PREFIX/bin/clang++"
[[ -x "$compiler" ]] || die "Zera compiler not found at $compiler"

src="$ZERA_ROOT/src/shockwave"
build="${SHOCKWAVE_BUILD_DIR:-$ZERA_ROOT/build/shockwave_native}"
output="$RESULTS/tab_shockwave_gpus_runs"
table="$RESULTS/tab_shockwave_gpus.csv"
export PATH="$CUDA_HOME/bin:$PATH"
# Use the defaults from the Table XI run. The standalone runner accepts tuning overrides.
unset CXXFLAGS CUDAABI_TARGET CUDA_LAUNCH_BLOCKING LD_LIBRARY_PATH
unset KITCUDA_BIG_BLOCK_THRESHOLD KITCUDA_MEMOPS_THRESHOLD KITCUDA_DEVICE_ID
unset KITCUDA_THREADS_PER_BLOCK KITCUDA_NESTED_TPB KITCUDA_USE_OCCUPANCY_LAUNCH
unset KITCUDA_REFINE_OCCUPANCY_LAUNCH SHOCKWAVE_PROFILE SPARTAN_CUDA

if [[ -z "${SKIP_BUILD:-}" ]]; then
  log "configure and build Shockwave with $compiler"
  cmake -S "$src" --preset artifact-zera -B "$build" -DCMAKE_CXX_COMPILER="$compiler"
  cmake --build "$build" --target cu-zksnark --parallel "${JOBS:-4}"
fi

gpu_check
mode=$(pick quick full)
runs=$(pick 1 10)
warmups=$(pick 1 3)
if [[ "$mode" == quick ]]; then
  sizes=(18)
else
  sizes=(18 19 20 21)
fi

run_dir="$output/$mode-$(date -u +%Y%m%dT%H%M%S%NZ)-$$"
log "write proof logs and timings to $run_dir"
"$ZERA_PY" "$ZERA_ROOT/scripts/table_xi.py" "$build/cu-zksnark" "$run_dir" \
  --gpu "${SHOCKWAVE_GPU:-0}" --cpu-affinity "${SHOCKWAVE_CPU_AFFINITY:-0-7}" \
  --workers "${SHOCKWAVE_WORKERS:-8}" --zera-prefix "$ZERA_PREFIX" --library-path "$CUDA_HOME/lib64" \
  --sizes "${sizes[@]}" --runs "$runs" --warmups "$warmups" --mode "$mode" --table-csv "$table"
log "wrote $table"
