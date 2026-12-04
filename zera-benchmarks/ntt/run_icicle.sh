#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

clang++ -O2 -o icicle_ntt icicle_ntt.cpp \
  -I"$REPO_ROOT/include" \
  -I"$ICICLE_INCLUDE_DIR" \
  -L"$ICICLE_LIB_DIR" \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  -Wl,-rpath,"$ICICLE_LIB_DIR"

./icicle_ntt
