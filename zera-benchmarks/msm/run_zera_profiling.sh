#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

python3 "$ZERA_LEGACY_WRAPPER" -std=c++20 -O2 -o zera_msm_profiling zera_msm_profiling.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR" "-I$CUDA_HOME/include" \
  "-L$ICICLE_LIB_DIR" -licicle_device -licicle_hash -licicle_field_bls12_377 -licicle_curve_bls12_377 \
  "-Wl,-rpath,$ICICLE_LIB_DIR/"

CUDA_MODULE_LOADING=EAGER "$CUDA_HOME/bin/nsys" profile -o zera_msm_profile_eager --force-overwrite true ./zera_msm_profiling

CUDA_MODULE_LOADING=EAGER "$CUDA_HOME/bin/ncu" -f -o zera_msm_profile_eager ./zera_msm_profiling
