#!/bin/bash
set -e
# Split-TU batched NTT: device kernels (ntt_kernels.cpp) + host harness
# (ntt_host.cpp). Builds three variants that differ only in the device
# multiply path:
#   zptx     -> hand PTX multiply (champion)
#   hostmath -> Icicle operator* on the slow host_math path (Kitsune default)
#   cudamath -> Icicle operator* forced onto the fast cuda_math path
export CUDA_HOME=/usr/local/cuda-12.9
KITBUILD=/home/mrowkam/kitsune_mario/build
OCILK_DIR=$KITBUILD/lib/clang/19/lib/x86_64-unknown-linux-gnu
export LD_LIBRARY_PATH=$KITBUILD/lib/clang/19/lib:$OCILK_DIR:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
CLANG=$KITBUILD/bin/clang++
KITCUDA_BC=$KITBUILD/lib/clang/19/lib/kitcuda.bc
export CUDAABI_TARGET="${ARCH:-sm_80}"

INC="-I/home/mrowkam/zera-icicle-benchmarks/include \
 -I/home/mrowkam/zera-icicle-benchmarks/icicle-snark/icicle/include \
 -I/home/mrowkam/zera-icicle-benchmarks/icicle-snark/icicle/backend/cuda/include"
DEVFLAGS="-std=c++20 -O2 -ftapir=cuda -mllvm -kitcuda-runtime-bc-path=$KITCUDA_BC -mllvm -cuabi-embed-ptx"
LINK="-L$OCILK_DIR -Wl,-rpath,$OCILK_DIR -lopencilk -lopencilk-personality-cpp"

build() { # name  extra_device_defs
  local name="$1"; shift
  local defs="$*"
  echo ">>> building $name  ($defs)"
  $CLANG $DEVFLAGS $defs $INC -c ntt_kernels.cpp -o ntt_kernels_$name.o 2>/tmp/dev_$name.log \
    || { echo "device compile FAILED for $name"; tail -5 /tmp/dev_$name.log; return 1; }
  $CLANG -std=c++20 -O2 -ftapir=cuda $INC -c ntt_host.cpp -o ntt_host.o 2>/dev/null
  $CLANG $DEVFLAGS ntt_kernels_$name.o ntt_host.o -o zera_split_$name $LINK 2>/dev/null
}

build zptx     -DUSE_ZPTX_MUL=1
build hostmath -DUSE_ZPTX_MUL=0
build cudamath -DUSE_ZPTX_MUL=0 -DICICLE_FORCE_CUDA_MATH
# New champion: same Barrett algorithm as zptx but calling cuda_math's cheap
# Karatsuba/MSB/LSB raw multiplies directly (bypassing the Field/operator*
# wrapper). ~1.75x fewer executed instructions than zptx, ~10% faster.
# Requires the getKernelInstructionMix crash fix in kitsune_mario.
build cmraw    -DUSE_ZPTX_MUL=0 -DUSE_CM_RAW=1

echo "built: zera_split_zptx zera_split_hostmath zera_split_cudamath zera_split_cmraw"
