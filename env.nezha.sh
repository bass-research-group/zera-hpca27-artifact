# Prebuilt legacy Zera compilers on the evaluation machine (nezha.csail.mit.edu).
# Historical settings for manually comparing the original compilers. The artifact
# experiments now obtain their toolchain from ZERA_PREFIX on every host.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export ZERA_CC_ROOT="${ZERA_CC_ROOT:-/home/mrowkam/kitsune/build}"
export ZERA_NTT_CC_ROOT="${ZERA_NTT_CC_ROOT:-/home/mrowkam/kitsune_mario/build}"
export OPENCILK_ROOT="${OPENCILK_ROOT:-/home/mrowkam/opencilk-project/build}"
# Rust toolchain (cargo)
export PATH="$HOME/.cargo/bin:$PATH"
# Orion's launcher also uses these legacy paths.
export SHOCKWAVE_KITSUNE="${SHOCKWAVE_KITSUNE:-/mnt/ssd4t/macy404/zera-compiler-stage2/build/kitsune}"
export SHOCKWAVE_OCK="${SHOCKWAVE_OCK:-/mnt/ssd4t/macy404/zera-compiler-stage2/cilk-kitsune/ock++.py}"
