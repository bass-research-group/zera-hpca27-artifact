#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

python3 "$ZERA_LEGACY_WRAPPER" --debug -std=c++20 -O2 -o check_zera_merkle check_zera_merkle.cpp \
  "-I$ZERA_BENCHMARK_DIR/include" "-I$ICICLE_INCLUDE_DIR" \
  "-L$ICICLE_LIB_DIR" -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  "-Wl,-rpath,$ICICLE_LIB_DIR/"

./check_zera_merkle
