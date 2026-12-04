#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../.. && pwd)
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="$CUDA_HOME/bin:$PATH"
cuda_arch="${CUDA_ARCH:-sm_120}"
compiler="${ZERA_PREFIX:-${ZERA_DEPS:-$root/deps}/zera}/bin/clang++"
build="${POSEIDON_BUILD_DIR:-$PWD/build}"
mkdir -p "$build"
native="${ZEKNOX_ROOT:-$root/baselines/zeknox}/native"
benchmarks="${ZERA_BENCHMARKS:-$root/zera-benchmarks}"
nvcc="$CUDA_HOME/bin/nvcc"
g++ -std=c++17 -O3 -DNDEBUG -I"$native" -I"$CUDA_HOME/include" cpu_reference.cpp -o "$build/cpu_reference"
# Build the original GPU Merkle API and its hash dependencies unchanged,
# without the unrelated NTT/MSM targets and their missing git submodules.
sources=(poseidon/element_bn128.cu poseidon/poseidon.cu poseidon/poseidon_bn128.cu poseidon2/poseidon2.cu keccak/keccak.cu monolith/monolith.cu merkle/merkle.cu)
objects=()
for source in "${sources[@]}"; do
    object="$build/$(basename "${source%.cu}").o"
    "$nvcc" -std=c++17 -O3 -DNDEBUG -DUSE_CUDA "-arch=$cuda_arch" -I"$native" -dc "$native/$source" -o "$object"
    objects+=("$object")
done
"$nvcc" -std=c++17 -O3 -DNDEBUG "-arch=$cuda_arch" -I"$native" zeknox_poseidon1.cu "${objects[@]}" -o "$build/zeknox_poseidon1"
"$compiler" -std=c++20 -O3 -fzera --cuda-path="$CUDA_HOME" "--cuabi-arch=${CUDAABI_TARGET:-sm_80}" -DNDEBUG \
    -I"$native" -I"$benchmarks/include" -I"$CUDA_HOME/include" \
    zera_poseidon1.cpp -o "$build/zera_poseidon1"
