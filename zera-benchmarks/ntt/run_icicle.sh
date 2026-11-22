#!/bin/bash

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR="${ICICLE_BACKEND_INSTALL_DIR:-/home/mrowkam/icicle/lib/backend}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ICICLE_ROOT="${ICICLE_ROOT:-/home/mrowkam/icicle}"

clang++ -O2 -o icicle_ntt icicle_ntt.cpp \
  -I"$REPO_ROOT/include" \
  -I"$ICICLE_ROOT/icicle/include" \
  -L"$ICICLE_ROOT/build" \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  -Wl,-rpath,"$ICICLE_ROOT/build"

./icicle_ntt
