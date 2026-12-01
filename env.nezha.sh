# Prebuilt legacy Zera compilers on the evaluation machine (nezha.csail.mit.edu).
# Sourced automatically by env.sh on host "nezha". Set ZERA_NO_HOST_ENV=1 to
# ignore it and use ./deps instead. Baselines and inputs come from
# scripts/setup_full.sh, as on any other machine.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export ZERA_CC_ROOT="${ZERA_CC_ROOT:-/home/mrowkam/kitsune/build}"
export ZERA_NTT_CC_ROOT="${ZERA_NTT_CC_ROOT:-/home/mrowkam/kitsune_mario/build}"
export OPENCILK_ROOT="${OPENCILK_ROOT:-/home/mrowkam/opencilk-project/build}"
# Rust toolchain (cargo)
export PATH="$HOME/.cargo/bin:$PATH"
# Orion's launcher also uses these legacy paths.
export SHOCKWAVE_KITSUNE="${SHOCKWAVE_KITSUNE:-/mnt/ssd4t/macy404/zera-compiler-stage2/build/kitsune}"
export SHOCKWAVE_OCK="${SHOCKWAVE_OCK:-/mnt/ssd4t/macy404/zera-compiler-stage2/cilk-kitsune/ock++.py}"
