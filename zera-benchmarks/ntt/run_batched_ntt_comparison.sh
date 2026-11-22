#!/bin/bash
# Batched NTT Comparison: Zera (multi-stream) vs Kitsune (sequential)
# Sweeps NTT sizes 2^16 to 2^21 and batch sizes 1, 4, 16, 64

set -e

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

INCLUDE_FLAGS="-I/home/mrowkam/zera-icicle-benchmarks/include -I/home/mrowkam/icicle/icicle/include"
LINK_FLAGS="-L/home/mrowkam/icicle/build -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 -Wl,-rpath,/home/mrowkam/icicle/build"

echo "Building batched NTT comparison binaries..." >&2

echo "  Building Kitsune (sequential batches)..." >&2
python3 ../ock++.py -std=c++20 -O2 \
  -o batched_ntt_kitsune batched_ntt_comparison.cpp \
  -DABLATION_KITSUNE \
  $INCLUDE_FLAGS $LINK_FLAGS 2>&1 | grep -v "^ptxas\|^libdevice\|^fatbinary" >&2

echo "  Building Zera (multi-stream batches)..." >&2
python3 ../ock++.py -std=c++20 -O2 \
  -o batched_ntt_zera batched_ntt_comparison.cpp \
  $INCLUDE_FLAGS $LINK_FLAGS 2>&1 | grep -v "^ptxas\|^libdevice\|^fatbinary" >&2

echo "" >&2
echo "Running batched NTT comparison sweep..." >&2

# Output CSV header
echo "mode,log_size,batch_size,time_ms"

# Sweep parameters
LOG_SIZES="16 17 18 19 20 21"
BATCH_SIZES="1 4 16 64"
TRIALS=20

for log_size in $LOG_SIZES; do
    for batch_size in $BATCH_SIZES; do
        # Skip very large combinations that would OOM
        total_elements=$((1 << log_size))
        total_elements=$((total_elements * batch_size))
        if [ $total_elements -gt $((1 << 28)) ]; then
            echo "  Skipping log_size=$log_size, batch_size=$batch_size (too large)" >&2
            continue
        fi
        
        echo "  log_size=$log_size, batch_size=$batch_size" >&2
        ./batched_ntt_kitsune $log_size $batch_size $TRIALS 2>/dev/null || true
        ./batched_ntt_zera $log_size $batch_size $TRIALS 2>/dev/null || true
    done
done

echo "" >&2
echo "Batched NTT comparison complete!" >&2
