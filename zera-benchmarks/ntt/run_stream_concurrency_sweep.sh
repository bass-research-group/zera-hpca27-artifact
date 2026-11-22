#!/bin/bash
# Comprehensive stream concurrency measurement
# Profiles actual concurrent streams vs MAX_CONNECTIONS limit

set -e

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

LOG_N=16
BATCH=64
TRIALS=3

echo "=== Stream Concurrency Sweep ===" >&2
echo "N=2^$LOG_N, batch=$BATCH, trials=$TRIALS" >&2

# CSV header
echo "max_conn,unique_streams,max_concurrent,avg_concurrent,cilk_for_time_ms"

for MAX_CONN in 1 2 4 8 16 32; do
    export CUDA_DEVICE_MAX_CONNECTIONS=$MAX_CONN
    
    echo "  Profiling MAX_CONNECTIONS=$MAX_CONN..." >&2
    
    # Profile the cilk_for case only (multi-stream)
    PROFILE_FILE="stream_sweep_$MAX_CONN"
    
    # Run nsys profile
    nsys profile --stats=false --force-overwrite=true \
        -o $PROFILE_FILE \
        ./ntt_outer_batch_compare $LOG_N $BATCH $TRIALS 2>/dev/null || true
    
    # Wait for profile to be ready
    sleep 1
    
    # Analyze the profile
    if [ -f "${PROFILE_FILE}.sqlite" ]; then
        ANALYSIS=$(python3 << EOF
import sqlite3
conn = sqlite3.connect('${PROFILE_FILE}.sqlite')
cur = conn.cursor()

# Get metrics
cur.execute("SELECT COUNT(DISTINCT streamId) FROM CUPTI_ACTIVITY_KIND_KERNEL")
unique = cur.fetchone()[0]

cur.execute("SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
kernels = cur.fetchall()

if kernels:
    events = []
    for start, end, stream in kernels:
        events.append((start, 1))
        events.append((end, -1))
    events.sort()
    
    max_conc = 0
    conc = 0
    total_time = 0
    weighted_sum = 0
    last_time = events[0][0]
    
    for time, delta in events:
        if conc > 0:
            dt = time - last_time
            total_time += dt
            weighted_sum += conc * dt
        conc += delta
        max_conc = max(max_conc, conc)
        last_time = time
    
    avg_conc = weighted_sum / total_time if total_time > 0 else 0
else:
    max_conc = 0
    avg_conc = 0

print(f"{unique},{max_conc},{avg_conc:.2f}")
conn.close()
EOF
)
        # Get time from the output
        TIME=$(./ntt_outer_batch_compare $LOG_N $BATCH 5 2>/dev/null | grep cilk_for | tail -1 | cut -d',' -f4)
        
        echo "$MAX_CONN,$ANALYSIS,$TIME"
    fi
done

echo "Done!" >&2
