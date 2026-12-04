#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"
# NTT Ablation Experiments: Zera vs Kitsune vs Tapir
#
# Zera:    Scanner/reducer with 2-level parallelism (GPU + batch)
# Kitsune: Single-level GPU parallelism (no batch parallelism)
# Tapir:   CPU multithreaded only (no GPU)

set -e

export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "========================================"
echo "NTT Ablation Experiments"
echo "========================================"
echo ""

# Build all versions
echo "Building Zera (2-level parallelism)..."
python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 \
  -o zera_ntt zera_ntt.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" \
  "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR"

echo "Building Kitsune (single-level GPU)..."
python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 \
  -o zera_ntt_kitsune zera_ntt_kitsune.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" \
  "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR"

echo "Building Tapir (CPU multithreaded)..."
"$OPENCILK_PATH/bin/clang++" -std=c++20 -O2 -fopencilk \
  -o zera_ntt_tapir zera_ntt_tapir.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" \
  "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR"

echo ""
echo "========================================"
echo "Running experiments..."
echo "========================================"
echo ""

echo "--- ZERA (2-level parallelism: GPU + batch) ---"
./zera_ntt

echo ""
echo "--- KITSUNE (single-level GPU) ---"
./zera_ntt_kitsune

echo ""
echo "--- TAPIR (CPU multithreaded) ---"
./zera_ntt_tapir

echo ""
echo "========================================"
echo "Ablation complete"
echo "========================================"
