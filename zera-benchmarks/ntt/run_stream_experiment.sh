#!/bin/bash
# Stream multiplexing overhead measurement
# Varies CUDA_DEVICE_MAX_CONNECTIONS to measure impact of stream pool size

set -e

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

echo "=== Building benchmark ===" >&2
python3 ../ock++.py -std=c++20 -O2 \
  -o ntt_outer_batch_compare ntt_outer_batch_compare.cpp \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/icicle/icicle/include \
  -I$CUDA_HOME/include \
  -L/home/mrowkam/icicle/build \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  -L$CUDA_HOME/lib64 -lcudart \
  -Wl,-rpath,/home/mrowkam/icicle/build 2>&1 | grep -v "^ptxas\|^libdevice\|^fatbinary" >&2

echo "" >&2
echo "=== Stream Multiplexing Experiment ===" >&2
echo "Testing impact of CUDA_DEVICE_MAX_CONNECTIONS on multi-stream NTT" >&2
echo "" >&2

# CSV header
echo "max_connections,mode,log_n,batch_size,time_ms"

LOG_N=16
TRIALS=15

# Test different stream pool sizes
for MAX_CONN in 1 2 4 8 16 32; do
    export CUDA_DEVICE_MAX_CONNECTIONS=$MAX_CONN
    echo "  Testing MAX_CONNECTIONS=$MAX_CONN..." >&2
    
    # Test with different batch sizes (more batches = more potential streams)
    for BATCH in 1 4 16 64; do
        # Run benchmark and capture output
        OUTPUT=$(./ntt_outer_batch_compare $LOG_N $BATCH $TRIALS 2>/dev/null || true)
        
        # Parse and output with max_connections prefix
        echo "$OUTPUT" | while read line; do
            echo "$MAX_CONN,$line"
        done
    done
done

echo "" >&2
echo "Experiment complete!" >&2
