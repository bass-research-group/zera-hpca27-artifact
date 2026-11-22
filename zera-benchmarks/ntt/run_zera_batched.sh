#!/bin/bash
set -e
# Batched champion NTT in Zera, compiled with kitsune_mario (Tapir->CUDA).
# Extra args after the script are passed to the binary (e.g. log_n batch trials).
export CUDA_HOME=/usr/local/cuda-12.9
KITBUILD=/home/mrowkam/kitsune_mario/build
OCILK_DIR=$KITBUILD/lib/clang/19/lib/x86_64-unknown-linux-gnu
export LD_LIBRARY_PATH=$KITBUILD/lib/clang/19/lib:$OCILK_DIR:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
CLANG=$KITBUILD/bin/clang++
KITCUDA_BC=$KITBUILD/lib/clang/19/lib/kitcuda.bc
export CUDAABI_TARGET="${ARCH:-sm_80}"

OUT="${OUT:-zera_ntt_batched}"
EXTRA_DEFS="${EXTRA_DEFS:-}"

$CLANG -std=c++20 -O2 -ftapir=cuda \
  -mllvm -kitcuda-runtime-bc-path=$KITCUDA_BC \
  -mllvm -cuabi-embed-ptx $EXTRA_DEFS \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/zera-icicle-benchmarks/icicle-snark/icicle/include \
  zera_ntt_batched.cpp -o "$OUT" \
  -L$OCILK_DIR -Wl,-rpath,$OCILK_DIR -lopencilk -lopencilk-personality-cpp

"./$OUT" "$@"
