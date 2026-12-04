#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../legacy-env.sh"

export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Compile the radix-64 tensor core NTT
# Requires SM 8.0+ for FP64 tensor cores (Ampere: A100, A30, A10)
# Use -arch=sm_80 for A100, -arch=sm_86 for RTX 3000 series

ARCH=sm_80  # A100 / A30
# ARCH=sm_86  # RTX 3080/3090
# ARCH=sm_89  # RTX 4090
# ARCH=sm_90  # H100

nvcc -std=c++20 -O3 \
  -arch=$ARCH \
  --use_fast_math \
  "-I$ZERA_BENCHMARK_DIR/include" \
  -o zera_ntt_radix64_tensor \
  zera_ntt_radix64_tensor.cu

if [ $? -eq 0 ]; then
    echo "Build successful!"
    echo ""
    echo "Running benchmark..."
    ./zera_ntt_radix64_tensor "$@"
else
    echo "Build failed!"
    exit 1
fi
