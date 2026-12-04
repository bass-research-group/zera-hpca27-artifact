#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

python3 "$ZERA_LEGACY_WRAPPER" --debug -std=c++20 -O2 -o zera_merkle_profiling zera_merkle_profiling.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR" "-I$CUDA_HOME/include" \
  "-L$ICICLE_LIB_DIR" -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR/"

"$CUDA_HOME/bin/nsys" profile -o zera_merkle_profile --force-overwrite true ./zera_merkle_profiling

"$CUDA_HOME/bin/ncu" -f -o zera_merkle_profile ./zera_merkle_profiling
