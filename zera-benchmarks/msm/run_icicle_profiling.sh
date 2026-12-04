#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

clang++ -O2 -o icicle_msm_profiling icicle_msm_profiling.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" -licicle_device -licicle_hash -licicle_field_bls12_377 -licicle_curve_bls12_377 \
  "-Wl,-rpath,$ICICLE_LIB_DIR/"

"$CUDA_HOME/bin/nsys" profile -o icicle_msm_profile --force-overwrite true ./icicle_msm_profiling

"$CUDA_HOME/bin/ncu" -f -o icicle_msm_profile ./icicle_msm_profiling
