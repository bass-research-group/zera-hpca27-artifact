# Zera artifact environment. Source this file; every experiment script does.
#
# Defaults point at ./deps (populated by scripts/fetch_third_party.sh and
# scripts/build_compilers.sh). On the evaluation machine (nezha) the prebuilt
# toolchains are used instead: env.nezha.sh is sourced automatically when present
# and the host name matches.

export ZERA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ZERA_DEPS="${ZERA_DEPS:-$ZERA_ROOT/deps}"

if [ "$(hostname -s)" = "nezha" ] && [ -f "$ZERA_ROOT/env.nezha.sh" ] && [ -z "${ZERA_NO_HOST_ENV:-}" ]; then
  source "$ZERA_ROOT/env.nezha.sh"
fi

# --- CUDA ---------------------------------------------------------------
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
export NCU="${NCU:-$CUDA_HOME/bin/ncu}"
# Kitsune's CudaABI target. The paper results were generated with sm_80 PTX
# JIT-compiled by the driver for the RTX 5080 (sm_120).
export CUDAABI_TARGET="${CUDAABI_TARGET:-sm_80}"

# --- Zera compilers (two builds, see REPRODUCE-ALL.md "Toolchain") -----------------
# ZERA_CC_ROOT : Kitsune+OpenCilk (ma-chengyuan/kitsune @ cma/opencilk-integration
#                + patches/kitsune-cma-naive-atomics.patch). Protocols, sumcheck,
#                MSM, Merkle.
# ZERA_NTT_CC_ROOT : Kitsune with the NTT lowering work (MMRROOO/kitsune @ main).
#                NTT kernels / ablation.
export ZERA_CC_ROOT="${ZERA_CC_ROOT:-$ZERA_DEPS/kitsune/build}"
export ZERA_NTT_CC_ROOT="${ZERA_NTT_CC_ROOT:-$ZERA_DEPS/kitsune-ntt/build}"
export OPENCILK_ROOT="${OPENCILK_ROOT:-$ZERA_DEPS/opencilk-project/build}"
# names expected by src/kernels/ock++.py
export KITSUNE_PATH="$ZERA_CC_ROOT"
export OPENCILK_PATH="$OPENCILK_ROOT"

# OpenCilk runtime: the runtime built in OPENCILK_ROOT does not match the ABI its
# frontend emits (__cilkrts_reducer_lookup/register_64). Plain OpenCilk builds
# therefore use the Cilk runtime + ABI bitcode shipped with Kitsune, which do
# match (and are the ones ock++/Kitsune link). See REPRODUCE-ALL.md "Toolchain".
# Only the Cilk headers and libs are taken from Kitsune: pointing
# --opencilk-resource-dir at Kitsune's whole clang resource dir would put its
# builtin headers ahead of libstdc++ and break <cstdint>.
export OPENCILK_RT_DIR="${OPENCILK_RT_DIR:-$ZERA_ROOT/build/opencilk-rt}"
if [ ! -e "$OPENCILK_RT_DIR/lib" ]; then
  mkdir -p "$OPENCILK_RT_DIR/include"
  ln -sfn "$ZERA_CC_ROOT/lib/clang/19/include/cilk" "$OPENCILK_RT_DIR/include/cilk"
  ln -sfn "$ZERA_CC_ROOT/lib/clang/19/lib" "$OPENCILK_RT_DIR/lib"
fi
export OPENCILK_RT_FLAGS="--opencilk-resource-dir=$OPENCILK_RT_DIR"
export OPENCILK_RT_LIB="$ZERA_CC_ROOT/lib/clang/19/lib/x86_64-unknown-linux-gnu"
export OPENCILK_CXX="$ZERA_ROOT/scripts/opencilk-cxx"

# --- Baselines -----------------------------------------------------------
export ICICLE_ROOT="${ICICLE_ROOT:-$ZERA_DEPS/icicle}"
export ICICLE_SNARK_ROOT="${ICICLE_SNARK_ROOT:-$ZERA_DEPS/icicle-snark}"
export ICICLE_BACKEND_INSTALL_DIR="${ICICLE_BACKEND_INSTALL_DIR:-$ICICLE_ROOT/lib/backend}"
export THIRD_PARTY="${THIRD_PARTY:-$ZERA_DEPS/third_party}"
# Shared MSM inputs (msm_n<log>_unique.*) and cpp-msm Git-LFS test data.
export MSM_INPUTS="${MSM_INPUTS:-$ZERA_DEPS/msm-inputs}"
export CPP_MSM_INPUTS="${CPP_MSM_INPUTS:-$ZERA_DEPS/cpp-msm-inputs}"

# --- Python (plots) ------------------------------------------------------
export ZERA_PY="${ZERA_PY:-$ZERA_ROOT/.venv/bin/python}"

# --- Derived ---------------------------------------------------------------
export ZERA_INC="$ZERA_ROOT/src/kernels/include"
export LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_ROOT/build${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$ICICLE_ROOT/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RESULTS="${RESULTS:-$ZERA_ROOT/results/run}"
mkdir -p "$RESULTS"

# Quick mode (run_quick.sh) shrinks sweeps and trial counts.
export ZERA_QUICK="${ZERA_QUICK:-0}"
# Rust Plonky3 baseline (scripts/fetch_third_party.sh Plonky3); used by fig_end2end_plonky3.sh
if [ -z "${PLONKY3_RS:-}" ] && [ -d "$THIRD_PARTY/Plonky3/keccak-air" ]; then export PLONKY3_RS="$THIRD_PARTY/Plonky3"; fi
export PLONKY3_RUST_TOOLCHAIN="${PLONKY3_RUST_TOOLCHAIN:-1.95}"   # rustc 1.95.0 (59807616e), as the paper
