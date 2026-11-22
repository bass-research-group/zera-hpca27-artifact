#!/bin/bash
# NTT Ablation with multiple batch sizes

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

# Output CSV header
echo "mode,log_size,batch_size,time_ms"

LOG_SIZES="16 18 20"
BATCH_SIZES="1 4 8 16"
TRIALS=10

run_and_capture() {
    local binary=$1
    local log_size=$2
    local batch_size=$3
    local trials=$4
    output=$(./$binary $log_size $batch_size $trials 2>/dev/null || true)
    echo "$output" | grep -E "^(Zera|Kitsune|Tapir)" || true
}

for log_size in $LOG_SIZES; do
    for batch_size in $BATCH_SIZES; do
        echo "  log_size=$log_size, batch_size=$batch_size" >&2
        run_and_capture ntt_ablation_zera $log_size $batch_size $TRIALS
        run_and_capture ntt_ablation_kitsune $log_size $batch_size $TRIALS
        # Skip Tapir for large batches (too slow)
        if [ $batch_size -le 4 ]; then
            run_and_capture ntt_ablation_tapir $log_size $batch_size $TRIALS
        fi
    done
done

echo "Batch sweep complete!" >&2
