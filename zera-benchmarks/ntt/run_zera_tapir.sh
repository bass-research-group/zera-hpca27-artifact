#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"
# Tapir ablation: CPU multithreaded only (no GPU)
# Uses OpenCilk compiler directly (no Kitsune GPU lowering)


export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# CPU-only: Use OpenCilk compiler without Kitsune GPU lowering
"$OPENCILK_PATH/bin/clang++" -std=c++20 -O2 -fopencilk \
  -o zera_ntt_tapir zera_ntt_tapir.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" \
  "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" \
  -licicle_device \
  -licicle_hash \
  -licicle_field_bn254 \
  -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR"

./zera_ntt_tapir
