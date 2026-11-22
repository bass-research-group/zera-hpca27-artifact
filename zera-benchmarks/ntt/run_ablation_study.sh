#!/bin/bash
# NTT ablation study (batch=1, sizes log14..log21)
#
# Progression of Zera implementations, holding field arithmetic constant
# (shared zptx multiply) until the final optimized point:
#   radix2    : 1 GPU kernel per stage, global memory, radix-2
#   radix64   : shared-memory 64-pt super-stages (one radix-64 kernel / 6 bits)
#   twolevel  : current 2-level fused structure, zptx multiply, NO 128-bit vector
#   optimized : 2-level + cuda_math raw multiply + 128-bit vector copies
#   cuda      : nvcc reference (same algorithm, native toolchain)
#   icicle    : production Icicle CUDA NTT library
cd "$(dirname "$0")"

export CUDA_HOME=/usr/local/cuda-12.9
KITBUILD=/home/mrowkam/kitsune_mario/build
OCILK_DIR=$KITBUILD/lib/clang/19/lib/x86_64-unknown-linux-gnu
export LD_LIBRARY_PATH=$KITBUILD/lib/clang/19/lib:$OCILK_DIR:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
CLANG=$KITBUILD/bin/clang++
NVCC=$CUDA_HOME/bin/nvcc
KITCUDA_BC=$KITBUILD/lib/clang/19/lib/kitcuda.bc
export CUDAABI_TARGET="${ARCH:-sm_80}"

INC="-I/home/mrowkam/zera-icicle-benchmarks/include \
 -I/home/mrowkam/zera-icicle-benchmarks/icicle-snark/icicle/include \
 -I/home/mrowkam/zera-icicle-benchmarks/icicle-snark/icicle/backend/cuda/include"
DEVFLAGS="-std=c++20 -O2 -ftapir=cuda -mllvm -kitcuda-runtime-bc-path=$KITCUDA_BC -mllvm -cuabi-embed-ptx"
LINK="-L$OCILK_DIR -Wl,-rpath,$OCILK_DIR -lopencilk -lopencilk-personality-cpp"

# Full Icicle install (CUDA backend NTT), distinct from the header-only
# icicle-snark field math used by the Zera kernels above.
ICICLE_ROOT="${ICICLE_ROOT:-/home/mrowkam/icicle}"
export LIBRARY_PATH=$CUDA_HOME/lib64:$ICICLE_ROOT/build${LIBRARY_PATH:+:$LIBRARY_PATH}
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$ICICLE_ROOT/build:$LD_LIBRARY_PATH
export ICICLE_BACKEND_INSTALL_DIR="${ICICLE_BACKEND_INSTALL_DIR:-$ICICLE_ROOT/lib/backend}"
ICICLE_INC="-I/home/mrowkam/zera-icicle-benchmarks/include -I$ICICLE_ROOT/icicle/include"
ICICLE_LINK="-L$ICICLE_ROOT/build -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 -Wl,-rpath,$ICICLE_ROOT/build"

echo ">>> compiling shared host harness" >&2
$CLANG -std=c++20 -O2 -ftapir=cuda $INC -c ntt_host.cpp -o ntt_host.o 2>/dev/null

# build_dev <name> <src> <extra_defs...>   (kitsune -ftapir kernels)
build_dev() {
  local name="$1" src="$2"; shift 2; local defs="$*"
  echo ">>> building $name ($src $defs)" >&2
  $CLANG $DEVFLAGS $defs $INC -c "$src" -o "abl_$name.o" 2>/tmp/abl_$name.log \
    || { echo "  compile FAILED ($name):"; tail -8 /tmp/abl_$name.log; return 1; }
  $CLANG $DEVFLAGS "abl_$name.o" ntt_host.o -o "zera_abl_$name" $LINK 2>/dev/null
}

build_dev radix2    ntt_radix2.cpp
# radix-64: balanced ~6-bit shared-memory super-stages (MTILE=6). Uses the same
# proven kernel path as twolevel but with a small radix, so the only difference
# from twolevel is fusion depth (radix ~32-64 vs ~1024). Balanced chunking
# avoids the degenerate tiny-remainder stage that strict 6-bit chunking hits.
build_dev radix64   ntt_kernels.cpp -DMTILE=6  -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=0
build_dev twolevel  ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=0
build_dev optimized ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=0 -DUSE_CM_RAW=1 -DUSE_VEC_COPY=1

echo ">>> building cuda (nvcc reference)" >&2
$NVCC -O3 -std=c++17 -arch=native --expt-relaxed-constexpr $INC \
  cuda_batched.cu -o cuda_batched 2>/tmp/abl_cuda.log \
  || { echo "  cuda compile FAILED"; tail -8 /tmp/abl_cuda.log; }

echo ">>> building icicle (production CUDA NTT)" >&2
clang++ -O2 -std=c++17 $ICICLE_INC ntt_icicle_bench.cpp -o abl_icicle \
  $ICICLE_LINK 2>/tmp/abl_icicle.log \
  || { echo "  icicle compile FAILED"; tail -8 /tmp/abl_icicle.log; }

echo "" >&2
echo ">>> running sweep (batch=1, log 14..21)" >&2

LOGS="14 15 16 17 18 19 20 21"
OUT=ablation_results.csv
echo "log_n,radix2_ms,radix64_ms,twolevel_ms,optimized_ms,cuda_ms,icicle_ms" > "$OUT"

# ms_of <binary> <log> <batch> <trials>  -> prints ms_per_call (col 4 of data row)
ms_of() {
  local bin="$1" lg="$2" bt="$3" tr="$4"
  [ -x "./$bin" ] || { echo "NA"; return; }
  ./"$bin" "$lg" "$bt" "$tr" 2>>/tmp/abl_run.log \
    | awk -F, '$1=="zera"||$1=="cuda"||$1=="ICICLE"||$1=="icicle"{print $4; exit}'
}

: > /tmp/abl_run.log
for lg in $LOGS; do
  echo "  log_n=$lg" >&2
  r2=$(ms_of  zera_abl_radix2    "$lg" 1 20)
  r64=$(ms_of zera_abl_radix64   "$lg" 1 20)
  tl=$(ms_of  zera_abl_twolevel  "$lg" 1 20)
  op=$(ms_of  zera_abl_optimized "$lg" 1 20)
  cu=$(ms_of  cuda_batched       "$lg" 1 20)
  ic=$(ms_of  abl_icicle         "$lg" 1 20)
  echo "$lg,$r2,$r64,$tl,$op,$cu,$ic" | tee -a "$OUT"
done

echo "" >&2
echo ">>> correctness (stderr OK/MISMATCH markers):" >&2
grep -iE "OK|MISMATCH" /tmp/abl_run.log | sort | uniq -c >&2 || true
echo ">>> results written to $OUT" >&2
