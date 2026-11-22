# Toolchain locations for the Table VII-IX harness. Copy to harness/env.sh and
# edit; every harness script sources it. Values below are the paper's setup on
# nezha (RTX 5080, sm_120; Intel Core Ultra 7 265F, 20 cores; CUDA 12.9).

# CUDA toolkit and the architecture baselines are compiled for.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
export CUDA_ARCH=${CUDA_ARCH:-sm_120}

# Zera: OpenCilk front end (ma-chengyuan/opencilk-project @b644df1) and the
# Kitsune/Zera build (ma-chengyuan/kitsune @a48ec5d), plus Zera's driver.
export OPENCILK_PATH=${OPENCILK_PATH:-/home/ubuntu/opencilk-project/build}
export KITSUNE_PATH=${KITSUNE_PATH:-/home/ubuntu/kitsune/build}
export ZERA_OCK=${ZERA_OCK:-/home/ubuntu/kitsune/cilk-kitsune/ock++.py}

# Zera's batched NTT was built with Kitsune's own clang (-ftapir=cuda); the
# paper used a separate Kitsune build for it (see README, "Missing sources").
export KITBUILD_NTT=${KITBUILD_NTT:-$KITSUNE_PATH}
export ZERA_NTT_PTX_ARCH=${ZERA_NTT_PTX_ARCH:-sm_80}

# ICICLE: scripts/build_icicle.sh builds baselines/icicle (open-source part),
# which the Zera BN254 drivers need. The ICICLE baseline columns also need
# ICICLE's CUDA backend, distributed separately by Ingonyama; they are skipped
# unless WITH_ICICLE=1.
export ICICLE_ROOT=${ICICLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/baselines/icicle}
export ICICLE_BUILD=${ICICLE_BUILD:-$ICICLE_ROOT/build}
export ICICLE_BACKEND_INSTALL_DIR=${ICICLE_BACKEND_INSTALL_DIR:-$ICICLE_ROOT/lib/backend}

# Rust toolchains (installed with rustup).
export RUST_TOOLCHAIN=${RUST_TOOLCHAIN:-1.93.1}

# cpp-msm test data (ZPrize format: points/, scalars/, outputs/), from the
# Git LFS data of ma-chengyuan/cpp-msm; see scripts/fetch_msm_inputs.sh.
export CPP_MSM_INPUTS=${CPP_MSM_INPUTS:-}

# CPU threads for CPU columns (the paper used all 20 cores).
export NUM_THREADS=${NUM_THREADS:-20}
