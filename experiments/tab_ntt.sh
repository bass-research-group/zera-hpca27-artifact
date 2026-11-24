#!/usr/bin/env bash
# Tab. "ntt-perf": NTT GPU time (ms per batched call), sizes 2^18..2^21.
#   BN254       batch 1 and 16 : sppark, Zera            (ICICLE: recorded only)
#   BLS12-381   batch 16       : sppark, cuZK, bellperson, Zera
#     bellperson = ec-gpu-gen radix_fft_many (src/kernels/bellperson/ntt); like cuZK it copies
#     host<->device inside the timed call, which is how that library's API works
#   Goldilocks  batch 16       : sppark, Zeknox, Zera
# Output: $RESULTS/tab_ntt_raw.csv (impl,field,log_n,batch,ms_per_call)
#         $RESULTS/tab_ntt.csv     (same layout as results/expected/tab_ntt.csv)
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/ntt"
B=$(build_dir tab_ntt)
KB="$ZERA_NTT_CC_ROOT"
OCILK_DIR="$KB/lib/clang/19/lib/x86_64-unknown-linux-gnu"
export LD_LIBRARY_PATH="$KB/lib/clang/19/lib:$OCILK_DIR:$LD_LIBRARY_PATH"
SPPARK="$THIRD_PARTY/sppark"; BLST="$THIRD_PARTY/blst"; ZEK="$THIRD_PARTY/zeknox/native"; CUZK="$THIRD_PARTY/cuZK"
ARCH="${ARCH:-native}"
TRIALS=$(pick 5 20)
LOGS=$(pick "18 20" "18 19 20 21")

bellperson_bin() {  # bellperson_bin <ntt|msm> <dest> : ec-gpu-gen CUDA harness (recovered, 2026-10-11)
  local which=$1 dest=$2
  ( export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH" CARGO_TARGET_DIR="$(build_dir bellperson)/target-$which"
    export BELLMAN_CUDA_NVCC_ARGS="--fatbin --gpu-architecture=sm_120 --generate-code=arch=compute_120,code=sm_120"
    cd "$ZERA_ROOT/src/kernels/bellperson/$which" && cargo build --release -q ) \
    && cp "$(build_dir bellperson)/target-$which/release/bellperson_$which" "$dest"
}
zera_cc() {  # zera_cc <out> <defs...>
  local out=$1; shift
  "$KB/bin/clang++" -std=c++20 -O2 -ftapir=cuda \
    -mllvm -kitcuda-runtime-bc-path="$KB/lib/clang/19/lib/kitcuda.bc" -mllvm -cuabi-embed-ptx \
    "$@" -I"$ZERA_INC" -I"$SRC" -I"$ICICLE_ROOT/icicle/include" \
    "$SRC/zera_ntt_batched.cpp" -o "$out" \
    -L"$OCILK_DIR" -Wl,-rpath,"$OCILK_DIR" -lopencilk -lopencilk-personality-cpp
}
sppark_cc() {  # sppark_cc <out> <defs...>
  local out=$1; shift
  "$NVCC" -O2 -std=c++17 -arch="$ARCH" -Xcompiler -Wno-unused-function "$@" \
    -I"$SPPARK" -I"$BLST/src" -I"$ZERA_INC" "$SRC/sppark_ntt.cu" -o "$out" -lpthread
}

if [ -z "${SKIP_BUILD:-}" ]; then
  cd "$B"
  # BN254 / BLS12-381: the tiled two-level kernel from the ablation
  # (ntt_kernels.cpp). BN254 uses the fully optimized configuration
  # (vector copies + CUDA-math multiply); the CUDA-math multiply is BN254-only,
  # so BLS12-381 uses vector copies + zptx multiply. Goldilocks uses the
  # generic batched kernel (zera_ntt_batched.cpp).
  KINC="-I$ZERA_INC -I$ICICLE_SNARK_ROOT/icicle/include -I$ICICLE_SNARK_ROOT/icicle/backend/cuda/include"
  KDEV="-std=c++20 -O2 -ftapir=cuda -mllvm -kitcuda-runtime-bc-path=$KB/lib/clang/19/lib/kitcuda.bc -mllvm -cuabi-embed-ptx"
  KLINK="-L$OCILK_DIR -Wl,-rpath,$OCILK_DIR -lopencilk -lopencilk-personality-cpp"
  tiled() {  # tiled <out> <defs...>
    local out=$1; shift
    "$KB/bin/clang++" -std=c++20 -O2 -ftapir=cuda "$@" $KINC -c "$SRC/ntt_host.cpp" -o "$out.host.o"
    "$KB/bin/clang++" $KDEV "$@" $KINC -c "$SRC/ntt_kernels.cpp" -o "$out.o"
    "$KB/bin/clang++" $KDEV "$out.o" "$out.host.o" -o "$out" $KLINK
  }
  log "build: Zera NTT BN254 (tiled, optimized)"
  tiled zera_ntt_bn254 -DMTILE=10 -DUSE_ZPTX_MUL=0 -DUSE_CM_RAW=1 -DUSE_VEC_COPY=1
  log "build: Zera NTT BLS12-381 (tiled, vector copies)"
  tiled zera_ntt_bls381 -DZERA_FIELD_BLS12_381 -DMTILE=10 -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=1
  log "build: Zera NTT Goldilocks (batched)"
  zera_cc zera_ntt_gl -DZERA_FIELD_GOLDILOCKS
  log "build: ICICLE NTT (BN254)"
  icicle_build icicle_ntt_bn254 "$SRC/ntt_icicle_bench.cpp"
  log "build: sppark NTT"
  sppark_cc sppark_ntt_bn254 -DFEATURE_BN254
  sppark_cc sppark_ntt_bls381
  sppark_cc sppark_ntt_gl -DFEATURE_GOLDILOCKS
  log "build: Zeknox NTT (Goldilocks)"
  [ -f "$ZEK/build/libzeknox.a" ] || die "build Zeknox first: scripts/build_baselines.sh zeknox"
  "$NVCC" -O2 -std=c++17 -arch="$ARCH" -I"$ZEK" -I"$ZERA_INC" "$SRC/zeknox_ntt_bench.cu" \
    -o zeknox_ntt_gl "$ZEK/build/libzeknox.a" -lcudart -lstdc++
  log "build: cuZK NTT (BLS12-381)"
  ( cd "$CUZK/test" && make nttb NVCC="$NVCC" >/dev/null ) && cp "$CUZK/test/ntttestb" cuzk_ntt_bls381 \
    || log "  cuZK build failed; column will be NA"
  log "build: bellperson NTT (BLS12-381, ec-gpu-gen)"
  bellperson_bin ntt "$B/bellperson_ntt_bls381" || log "  bellperson build failed; column will be NA"
fi

gpu_check
cd "$B"
RAW="$RESULTS/tab_ntt_raw.csv"
echo "impl,field,log_n,batch,ms_per_call" > "$RAW"
run() {  # run <impl> <field> <bin> <log> <batch>
  local impl=$1 field=$2 bin=$3 lg=$4 bt=$5 ms
  if [ ! -x "./$bin" ]; then ms=NA; else
    ms=$(timeout 600 "./$bin" "$lg" "$bt" "$TRIALS" 2>>"$RESULTS/tab_ntt.log" \
         | awk -F, -v i="$impl" 'tolower($1)==i {print $4; exit}')
    [ -n "$ms" ] || ms=NA
  fi
  echo "$impl,$field,$lg,$bt,$ms" | tee -a "$RAW"
}
: > "$RESULTS/tab_ntt.log"
for lg in $LOGS; do
  for bt in 1 16; do
    if ic=$(icicle_try ./icicle_ntt_bn254 "$lg" "$bt" "$TRIALS"); then
      echo "icicle,bn254,$lg,$bt,$(awk -F, 'tolower($1)=="icicle"{print $4; exit}' <<<"$ic")" | tee -a "$RAW"
    else
      echo "icicle,bn254,$lg,$bt,LICENSE" | tee -a "$RAW"   # recorded value used in the table
    fi
    run sppark bn254 sppark_ntt_bn254 "$lg" "$bt"
    run zera   bn254 zera_ntt_bn254   "$lg" "$bt"
  done
  run sppark bls381 sppark_ntt_bls381 "$lg" 16
  run cuzk   bls381 cuzk_ntt_bls381   "$lg" 16
  run bellperson bls381 bellperson_ntt_bls381 "$lg" 16
  run zera   bls381 zera_ntt_bls381   "$lg" 16
  run sppark gl     sppark_ntt_gl     "$lg" 16
  run zeknox gl     zeknox_ntt_gl     "$lg" 16
  run zera   gl     zera_ntt_gl       "$lg" 16
done

"$ZERA_PY" "$ZERA_ROOT/scripts/make_tables.py" ntt "$RAW" "$RESULTS/tab_ntt.csv"
log "wrote $RESULTS/tab_ntt.csv"
