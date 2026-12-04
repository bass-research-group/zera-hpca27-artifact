#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 \
  -o zera_msm_253 zera_msm_253.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" \
  "-I$ICICLE_INCLUDE_DIR" \
  "-Wl,-rpath,$ICICLE_LIB_DIR"

./zera_msm_253
