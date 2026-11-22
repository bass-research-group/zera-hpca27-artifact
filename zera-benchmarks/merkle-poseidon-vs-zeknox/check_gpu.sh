#!/usr/bin/env bash
# Run separately from timing collection, so checks cannot contend for the GPU.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/nsys_tmp results
export TMPDIR="$PWD/build/nsys_tmp"
for impl in zeknox zera; do
    compute-sanitizer --tool memcheck --error-exitcode 99 \
        "build/${impl}_poseidon1" 3 1 1 12 > "results/memcheck_${impl}.log" 2>&1
    nsys profile --trace=cuda --sample=none --cpuctxsw=none \
        --cuda-event-trace=false --force-overwrite=true \
        -o "results/profile_${impl}" "build/${impl}_poseidon1" 18 1 1 8 \
        > "results/profile_${impl}.log" 2>&1
    nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv \
        "results/profile_${impl}.nsys-rep" > "results/profile_${impl}_stats.csv" \
        2> "results/profile_${impl}_stats.log"
done
