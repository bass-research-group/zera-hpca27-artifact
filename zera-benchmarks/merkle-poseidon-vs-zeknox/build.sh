#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENCILK_PATH="${OPENCILK_PATH:-/home/ubuntu/opencilk-project/build}"
export KITSUNE_PATH="${KITSUNE_PATH:-/home/ubuntu/kitsune/build}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
OCK="${OCK:-/home/ubuntu/kitsune/cilk-kitsune/ock++.py}"
mkdir -p build
native="$(realpath ../../zeknox/native)"
nvcc="$CUDA_HOME/bin/nvcc"
g++ -std=c++17 -O3 -DNDEBUG -I"$native" -I"$CUDA_HOME/include" cpu_reference.cpp -o build/cpu_reference
# Build the original GPU Merkle API and its hash dependencies unchanged,
# without the unrelated NTT/MSM targets and their missing git submodules.
sources=(poseidon/element_bn128.cu poseidon/poseidon.cu poseidon/poseidon_bn128.cu poseidon2/poseidon2.cu keccak/keccak.cu monolith/monolith.cu merkle/merkle.cu)
objects=()
for source in "${sources[@]}"; do
    object="build/$(basename "${source%.cu}").o"
    "$nvcc" -std=c++17 -O3 -DNDEBUG -DUSE_CUDA -arch=sm_120 -I"$native" -dc "$native/$source" -o "$object"
    objects+=("$object")
done
"$nvcc" -std=c++17 -O3 -DNDEBUG -arch=sm_120 -I"$native" zeknox_poseidon1.cu "${objects[@]}" -o build/zeknox_poseidon1
python3 "$OCK" -std=c++20 -O3 -DNDEBUG -DDEFERRED_SYNC_ENABLED \
    -I"$native" -I../../zera-icicle-benchmarks-pub/include -I"$CUDA_HOME/include" \
    -save-temps=build/zera_ir zera_poseidon1.cpp -o build/zera_poseidon1
