#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"
# Kitsune ablation: Single-level GPU parallelism (no batch-level parallelism)


export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 \
  -o zera_ntt_kitsune zera_ntt_kitsune.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" \
  "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" \
  -licicle_device \
  -licicle_hash \
  -licicle_field_bn254 \
  -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR"

./zera_ntt_kitsune
