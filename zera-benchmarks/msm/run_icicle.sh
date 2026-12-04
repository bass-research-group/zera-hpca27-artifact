#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

clang++ -O2 -o icicle_msm icicle_msm.cpp "-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR" "-L$ICICLE_LIB_DIR" -licicle_device -licicle_field_bls12_377 -licicle_curve_bls12_377 "-Wl,-rpath,$ICICLE_LIB_DIR"/

./icicle_msm
