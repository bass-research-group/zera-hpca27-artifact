#!/bin/bash
# Tapir ablation: CPU multithreaded only (no GPU)
# Uses OpenCilk compiler directly (no Kitsune GPU lowering)

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build

export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

# CPU-only: Use OpenCilk compiler without Kitsune GPU lowering
$OPENCILK_PATH/bin/clang++ -std=c++20 -O2 -fopencilk \
  -o zera_ntt_tapir zera_ntt_tapir.cpp \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/icicle/icicle/include \
  -L/home/mrowkam/icicle/build \
  -licicle_device \
  -licicle_hash \
  -licicle_field_bn254 \
  -licicle_curve_bn254 \
  -Wl,-rpath,/home/mrowkam/icicle/build 

./zera_ntt_tapir
