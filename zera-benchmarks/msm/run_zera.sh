#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

python3 "$ZERA_LEGACY_WRAPPER" --debug -std=c++20 -O2 -o zera_msm zera_msm.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" -licicle_device -licicle_field_bls12_377 -licicle_curve_bls12_377 \
  "-Wl,-rpath,$ICICLE_LIB_DIR/"

./zera_msm
