#!/bin/bash
# NTT Ablation Sweep: Run all modes across multiple sizes
# Tolerates segfaults during cleanup (captures data before crash)

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

INCLUDE_FLAGS="-I/home/mrowkam/zera-icicle-benchmarks/include -I/home/mrowkam/icicle/icicle/include"
LINK_FLAGS="-L/home/mrowkam/icicle/build -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 -Wl,-rpath,/home/mrowkam/icicle/build"

# Build all versions
echo "Building ablation binaries..." >&2

echo "  Building Zera (2-level parallelism)..." >&2
python3 ../ock++.py -std=c++20 -O2 \
  -o ntt_ablation_zera zera_ntt_ablation.cpp \
  -DABLATION_ZERA \
  $INCLUDE_FLAGS $LINK_FLAGS 2>&1 | grep -v "^ptxas\|^libdevice\|^fatbinary" >&2

echo "  Building Kitsune (single-level GPU)..." >&2
python3 ../ock++.py -std=c++20 -O2 \
  -o ntt_ablation_kitsune zera_ntt_ablation.cpp \
  -DABLATION_KITSUNE \
  $INCLUDE_FLAGS $LINK_FLAGS 2>&1 | grep -v "^ptxas\|^libdevice\|^fatbinary" >&2

echo "  Building Tapir (CPU multithreaded)..." >&2
$OPENCILK_PATH/bin/clang++ -std=c++20 -O2 -fopencilk \
  -o ntt_ablation_tapir zera_ntt_ablation.cpp \
  -DABLATION_TAPIR \
  $INCLUDE_FLAGS $LINK_FLAGS 2>&1 >&2

echo "" >&2
echo "Running ablation sweep..." >&2

# Output CSV header
echo "mode,log_size,batch_size,time_ms"

# Sweep parameters
LOG_SIZES="12 14 16 18 20 22"
BATCH_SIZES="1"
TRIALS=10

run_and_capture() {
    local binary=$1
    local log_size=$2
    local batch_size=$3
    local trials=$4
    
    # Run and capture stdout (the CSV line), ignore stderr and exit code
    output=$(./$binary $log_size $batch_size $trials 2>/dev/null || true)
    # Extract just the CSV line (mode,log_size,batch_size,time_ms format)
    echo "$output" | grep -E "^(Zera|Kitsune|Tapir)" || true
}

for log_size in $LOG_SIZES; do
    for batch_size in $BATCH_SIZES; do
        echo "  log_size=$log_size, batch_size=$batch_size" >&2
        run_and_capture ntt_ablation_zera $log_size $batch_size $TRIALS
        run_and_capture ntt_ablation_kitsune $log_size $batch_size $TRIALS
        run_and_capture ntt_ablation_tapir $log_size $batch_size $TRIALS
    done
done

echo "" >&2
echo "Ablation sweep complete!" >&2
