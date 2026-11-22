#!/bin/bash
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend
export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
clang++ -O2 \
  -o icicle_merkle icicle_merkle.cpp \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/icicle/icicle/include \
  -L/home/mrowkam/icicle/build \
  -licicle_device \
  -licicle_hash \
  -licicle_field_bn254 \
  -licicle_curve_bn254 \
  -Wl,-rpath,/home/mrowkam/icicle/build
./icicle_merkle 
