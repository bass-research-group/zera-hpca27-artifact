#!/bin/bash

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build

export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH

python3 ../ock++.py -std=c++20 -O2 \
  -o zera_msm_253 zera_msm_253.cpp \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/icicle/icicle/include \
  -Wl,-rpath,/home/mrowkam/icicle/build

./zera_msm_253
