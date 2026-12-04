#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"
# NTT Nested Loop Strategy Ablation
# Compares Zera (nested multi-stream) vs Flattened (single kernel)

set -e

export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

INCLUDE_FLAGS=("-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR")
LINK_FLAGS=("-L$ICICLE_LIB_DIR" -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 "-Wl,-rpath,$ICICLE_LIB_DIR")

echo "Building NTT nested ablation..." >&2
python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 \
  -o ntt_nested_ablation ntt_nested_ablation.cpp \
  "${INCLUDE_FLAGS[@]}" "${LINK_FLAGS[@]}" 2>&1 | grep -v "^ptxas\|^libdevice\|^fatbinary" >&2

echo "" >&2
echo "Running nested loop ablation..." >&2

# CSV header
echo "mode,log_n,batch_size,time_ms"

TRIALS=20

run_and_capture() {
    local log_n=$1
    local batch=$2
    ./ntt_nested_ablation $log_n $batch $TRIALS 2>/dev/null || true
}

# Test various N×M shapes
# Small N, varying batch
echo "  Small N (2^12), varying batch..." >&2
for batch in 1 4 16 64 256; do
    run_and_capture 12 $batch
done

# Medium N, varying batch  
echo "  Medium N (2^16), varying batch..." >&2
for batch in 1 4 16 64; do
    run_and_capture 16 $batch
done

# Large N, small batch
echo "  Large N (2^20), small batch..." >&2
for batch in 1 4 8; do
    run_and_capture 20 $batch
done

echo "" >&2
echo "Nested ablation complete!" >&2
