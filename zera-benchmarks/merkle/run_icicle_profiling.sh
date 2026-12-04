#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

clang++ -O2 -o icicle_merkle_profiling icicle_merkle_profiling.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR" "-I$CUDA_HOME/include" \
  "-L$ICICLE_LIB_DIR" -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR/"

"$CUDA_HOME/bin/nsys" profile -o icicle_merkle_profile --force-overwrite true ./icicle_merkle_profiling

"$CUDA_HOME/bin/ncu" -f -o icicle_merkle_profile ./icicle_merkle_profiling
