#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"
# NTT Ablation Sweep: Run all modes across multiple sizes
#
# Zera:    Scanner/reducer with 2-level parallelism (GPU + batch)
# Kitsune: Single-level GPU parallelism (no batch parallelism)
# Tapir:   CPU multithreaded only (no GPU)

set -e

export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

INCLUDE_FLAGS=("-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR")
LINK_FLAGS=("-L$ICICLE_LIB_DIR" -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 "-Wl,-rpath,$ICICLE_LIB_DIR")

# Build all versions
echo "Building ablation binaries..." >&2

echo "  Building Zera (2-level parallelism)..." >&2
python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 \
  -o ntt_ablation_zera zera_ntt_ablation.cpp \
  -DABLATION_ZERA \
  "${INCLUDE_FLAGS[@]}" "${LINK_FLAGS[@]}"

echo "  Building Kitsune (single-level GPU)..." >&2
python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 \
  -o ntt_ablation_kitsune zera_ntt_ablation.cpp \
  -DABLATION_KITSUNE \
  "${INCLUDE_FLAGS[@]}" "${LINK_FLAGS[@]}"

echo "  Building Tapir (CPU multithreaded)..." >&2
"$OPENCILK_PATH/bin/clang++" -std=c++20 -O2 -fopencilk \
  -o ntt_ablation_tapir zera_ntt_ablation.cpp \
  -DABLATION_TAPIR \
  "${INCLUDE_FLAGS[@]}" "${LINK_FLAGS[@]}"

echo "" >&2
echo "Running ablation sweep..." >&2

# Output CSV header
echo "mode,log_size,batch_size,time_ms"

# Sweep parameters
LOG_SIZES="12 14 16 18 20"
BATCH_SIZES="1 4 16"
TRIALS=20

for log_size in $LOG_SIZES; do
    for batch_size in $BATCH_SIZES; do
        echo "  log_size=$log_size, batch_size=$batch_size" >&2
        ./ntt_ablation_zera $log_size $batch_size $TRIALS
        ./ntt_ablation_kitsune $log_size $batch_size $TRIALS
        ./ntt_ablation_tapir $log_size $batch_size $TRIALS
    done
done

echo "" >&2
echo "Ablation sweep complete!" >&2
