# Prebuilt toolchains on the evaluation machine (nezha.csail.mit.edu).
# Sourced automatically by env.sh on host "nezha". Set ZERA_NO_HOST_ENV=1 to
# ignore it and use ./deps instead.
export CUDA_HOME=/usr/local/cuda-12.9
export ZERA_CC_ROOT=/home/mrowkam/kitsune/build
export ZERA_NTT_CC_ROOT=/home/mrowkam/kitsune_mario/build
export OPENCILK_ROOT=/home/mrowkam/opencilk-project/build
export ICICLE_ROOT=/home/mrowkam/icicle
export ICICLE_SNARK_ROOT=/home/mrowkam/zera-icicle-benchmarks/icicle-snark
export THIRD_PARTY=/home/mrowkam/zera-icicle-benchmarks/third_party
export MSM_INPUTS=/home/mrowkam/zera-icicle-benchmarks/msm
export CPP_MSM_INPUTS=/home/mrowkam/zera-icicle-benchmarks/cpp-msm/inputs
# Rust toolchain (cargo) for the MSM baselines
export PATH="$HOME/.cargo/bin:$PATH"
# Zera-GPU Shockwave compiler: external Kitsune build (outside the artifact folder)
export SHOCKWAVE_KITSUNE=/mnt/ssd4t/macy404/zera-compiler-stage2/build/kitsune
export SHOCKWAVE_OCK=/mnt/ssd4t/macy404/zera-compiler-stage2/cilk-kitsune/ock++.py
