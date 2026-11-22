#!/bin/bash
# NTT Lowering Ablation: Kitsune vs Zera vs ICICLE (hand-optimized)
# Sweeps from 2^16 to 2^21, batch_size=1

set -e

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

INCLUDE_FLAGS="-I/home/mrowkam/zera-icicle-benchmarks/include -I/home/mrowkam/icicle/icicle/include"
LINK_FLAGS="-L/home/mrowkam/icicle/build -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 -Wl,-rpath,/home/mrowkam/icicle/build"

echo "Building ablation binaries..." >&2

echo "  Building Kitsune (vanilla lowering)..." >&2
python3 ../ock++.py -std=c++20 -O2 \
  -o ntt_lowering_kitsune ntt_lowering_ablation.cpp \
  -DABLATION_KITSUNE \
  $INCLUDE_FLAGS $LINK_FLAGS

echo "  Building Zera (current)..." >&2
python3 ../ock++.py -std=c++20 -O2 \
  -o ntt_lowering_zera ntt_lowering_ablation.cpp \
  -DABLATION_ZERA \
  $INCLUDE_FLAGS $LINK_FLAGS

echo "  Building ICICLE (hand-optimized)..." >&2
g++ -std=c++20 -O2 \
  -o ntt_icicle_bench ntt_icicle_bench.cpp \
  $INCLUDE_FLAGS $LINK_FLAGS

echo "" >&2
echo "Running ablation sweep (2^16 to 2^21, batch=1)..." >&2

# Output CSV header
echo "mode,log_size,batch_size,time_ms"

# Sweep parameters
LOG_SIZES="16 17 18 19 20 21"
BATCH_SIZE=1
TRIALS=20

for log_size in $LOG_SIZES; do
    echo "  log_size=$log_size" >&2
    ./ntt_lowering_kitsune $log_size $BATCH_SIZE $TRIALS 2>/dev/null || true
    ./ntt_lowering_zera $log_size $BATCH_SIZE $TRIALS 2>/dev/null || true
    ./ntt_icicle_bench $log_size $BATCH_SIZE $TRIALS 2>/dev/null || true
done

echo "" >&2
echo "Ablation sweep complete!" >&2
