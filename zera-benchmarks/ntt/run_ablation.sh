#!/bin/bash
# NTT Ablation Experiments: Zera vs Kitsune vs Tapir
#
# Zera:    Scanner/reducer with 2-level parallelism (GPU + batch)
# Kitsune: Single-level GPU parallelism (no batch parallelism)
# Tapir:   CPU multithreaded only (no GPU)

set -e

export OPENCILK_PATH=~/opencilk-project/build
export KITSUNE_PATH=~/kitsune/build
export CUDA_HOME=/usr/local/cuda-12.9
export LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/mrowkam/icicle/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR=/home/mrowkam/icicle/lib/backend

echo "========================================"
echo "NTT Ablation Experiments"
echo "========================================"
echo ""

# Build all versions
echo "Building Zera (2-level parallelism)..."
python3 ../ock++.py -std=c++20 -O2 \
  -o zera_ntt zera_ntt.cpp \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/icicle/icicle/include \
  -L/home/mrowkam/icicle/build \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  -Wl,-rpath,/home/mrowkam/icicle/build

echo "Building Kitsune (single-level GPU)..."
python3 ../ock++.py -std=c++20 -O2 \
  -o zera_ntt_kitsune zera_ntt_kitsune.cpp \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/icicle/icicle/include \
  -L/home/mrowkam/icicle/build \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  -Wl,-rpath,/home/mrowkam/icicle/build

echo "Building Tapir (CPU multithreaded)..."
$OPENCILK_PATH/bin/clang++ -std=c++20 -O2 -fopencilk \
  -o zera_ntt_tapir zera_ntt_tapir.cpp \
  -I/home/mrowkam/zera-icicle-benchmarks/include \
  -I/home/mrowkam/icicle/icicle/include \
  -L/home/mrowkam/icicle/build \
  -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 \
  -Wl,-rpath,/home/mrowkam/icicle/build

echo ""
echo "========================================"
echo "Running experiments..."
echo "========================================"
echo ""

echo "--- ZERA (2-level parallelism: GPU + batch) ---"
./zera_ntt

echo ""
echo "--- KITSUNE (single-level GPU) ---"
./zera_ntt_kitsune

echo ""
echo "--- TAPIR (CPU multithreaded) ---"
./zera_ntt_tapir

echo ""
echo "========================================"
echo "Ablation complete"
echo "========================================"
