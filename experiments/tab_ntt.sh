#!/usr/bin/env bash
# Tab. "ntt-perf": NTT GPU time (ms per batched call), sizes 2^18..2^21.
#   BN254       batch 1 and 16 : sppark, Zera            (ICICLE: recorded only)
#   BLS12-381   batch 16       : sppark, cuZK, bellperson, Zera
#     bellperson = ec-gpu-gen radix_fft_many (src/kernels/bellperson/ntt); like cuZK it copies
#     host<->device inside the timed call, which is how that library's API works
#   Goldilocks  batch 16       : sppark, Zeknox, Zera
# Output: $RESULTS/tab_ntt_raw.csv (impl,field,log_n,batch,ms_per_call)
#         $RESULTS/tab_ntt.csv     (same layout as results/expected/tab_ntt.csv)
# Pass --zera-only to build and measure just the four Zera series in the raw CSV.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

zera_only=0
if (($#)); then
  [[ $# == 1 && $1 == --zera-only ]] || die "Usage: $0 [--zera-only]"
  zera_only=1
fi

SRC="$ZERA_ROOT/src/kernels/ntt"
B=$(build_dir tab_ntt_native)
SPPARK="$THIRD_PARTY/sppark"; BLST="$THIRD_PARTY/blst"; ZEK="$THIRD_PARTY/zeknox/native"; CUZK="$THIRD_PARTY/cuZK"
ARCH="${ARCH:-native}"
TRIALS=$(pick 5 20)
LOGS=$(pick "18 20" "18 19 20 21")
verify_only=${ZERA_VERIFY_ONLY:-0}

bellperson_bin() {  # bellperson_bin <ntt|msm> <dest> : ec-gpu-gen CUDA harness (recovered, 2026-10-11)
  local which=$1 dest=$2
  ( export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH" CARGO_TARGET_DIR="$(build_dir bellperson)/target-$which"
    arch="${CUDA_ARCH:-sm_120}"
    export EC_GPU_CUDA_NVCC_ARGS="--fatbin --gpu-architecture=$arch --generate-code=arch=compute_${arch#sm_},code=$arch"
    cd "$ZERA_ROOT/src/kernels/bellperson/$which" && cargo build --release -q ) \
    && cp "$(build_dir bellperson)/target-$which/release/bellperson_$which" "$dest"
}
sppark_cc() {  # sppark_cc <out> <defs...>
  local out=$1; shift
  "$NVCC" -O2 -std=c++17 -arch="$ARCH" -Xcompiler -Wno-unused-function "$@" \
    -I"$SPPARK" -I"$BLST/src" -I"$ZERA_INC" "$SRC/sppark_ntt.cu" -o "$out" -lpthread
}

if [ -z "${SKIP_BUILD:-}" ]; then
  NTT_CXX="$ZERA_ROOT/scripts/zera-cuda-cxx"
  NTT_INCLUDES=(-I"$ZERA_INC" -I"$ICICLE_SNARK_ROOT/icicle/include"
    -I"$ICICLE_SNARK_ROOT/icicle/backend/cuda/include")
  cd "$B"
  # BN254 / BLS12-381: the tiled two-level kernel from the ablation
  # (ntt_kernels.cpp). BN254 uses the fully optimized configuration
  # (vector copies + CUDA-math multiply); the CUDA-math multiply is BN254-only,
  # so BLS12-381 uses vector copies + zptx multiply. Goldilocks uses the
  # generic batched kernel (zera_ntt_batched.cpp).
  tiled() {  # tiled <out> <defs...>
    local out=$1; shift
    "$NTT_CXX" -std=c++20 -O2 "$@" "${NTT_INCLUDES[@]}" -c "$SRC/ntt_host.cpp" -o "$out.host.o"
    "$NTT_CXX" -std=c++20 -O2 "$@" "${NTT_INCLUDES[@]}" -c "$SRC/ntt_kernels.cpp" -o "$out.o"
    "$NTT_CXX" "$out.o" "$out.host.o" -o "$out"
  }
  log "build: Zera NTT BN254 (tiled, optimized)"
  tiled zera_ntt_bn254 -DMTILE=10 -DUSE_ZPTX_MUL=0 -DUSE_CM_RAW=1 -DUSE_VEC_COPY=1
  log "build: Zera NTT BLS12-381 (tiled, vector copies)"
  tiled zera_ntt_bls381 -DZERA_FIELD_BLS12_381 -DMTILE=10 -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=1
  log "build: Zera NTT Goldilocks (batched)"
  "$NTT_CXX" -std=c++20 -O2 -I"$ZERA_INC" -DZERA_FIELD_GOLDILOCKS \
    "$SRC/zera_ntt_batched.cpp" -o zera_ntt_gl
  if [[ "$verify_only" != 1 && "$zera_only" == 0 ]]; then
    log "build: ICICLE NTT (BN254)"
    icicle_build icicle_ntt_bn254 "$ZERA_ROOT/zera-benchmarks/ntt/ntt_icicle_bench.cpp"
    log "build: sppark NTT"
    sppark_cc sppark_ntt_bn254 -DFEATURE_BN254
    sppark_cc sppark_ntt_bls381
    sppark_cc sppark_ntt_gl -DFEATURE_GOLDILOCKS
    log "build: Zeknox NTT (Goldilocks)"
    [ -f "$ZEK/build/libzeknox.a" ] || die "run scripts/setup_full.sh first (builds Zeknox)"
    "$NVCC" -O2 -std=c++17 -arch="$ARCH" -I"$ZEK" -I"$ZERA_INC" "$SRC/zeknox_ntt_bench.cu" \
      -o zeknox_ntt_gl "$ZEK/build/libzeknox.a" -lcudart -lstdc++
    log "build: cuZK NTT (BLS12-381)"
    ( cd "$CUZK/test" && make nttb NVCC="$NVCC" >/dev/null )
    cp "$CUZK/test/ntttestb" cuzk_ntt_bls381
    log "build: bellperson NTT (BLS12-381, ec-gpu-gen)"
    bellperson_bin ntt "$B/bellperson_ntt_bls381"
  fi
fi

gpu_check
if [[ "$verify_only" == 1 ]]; then
  source "$ZERA_ROOT/scripts/ntt_verify.sh"
  verify_dir="$RESULTS/tab_ntt_verify"
  mkdir -p "$verify_dir"
  KZ_STRATEGY=balanced verify_ntt "$B/zera_ntt_bn254" 12 2 'OK (2 transforms)' _cuabi_kern_ "$verify_dir/bn254.log"
  KZ_STRATEGY=tiled verify_ntt "$B/zera_ntt_bn254" 12 2 'OK (2 transforms)' superstage_tiled "$verify_dir/bn254-tiled.log"
  verify_ntt "$B/zera_ntt_bls381" 12 2 'OK (2 transforms)' _cuabi_kern_ "$verify_dir/bls381.log"
  verify_ntt "$B/zera_ntt_gl" 12 2 'OK (2 transforms)' _cuabi_kern_ "$verify_dir/goldilocks.log"
  verify_ntt "$B/zera_ntt_gl" 21 1 'OK (1 transforms)' superstage_tiled "$verify_dir/goldilocks-tiled.log"
  exit 0
fi
cd "$B"
RAW="$RESULTS/tab_ntt_raw.csv"
RUNLOG="$RESULTS/tab_ntt.log"
echo "impl,field,log_n,batch,ms_per_call" > "$RAW"
run() {  # run <impl> <field> <bin> <log> <batch>
  local impl=$1 field=$2 bin=$3 lg=$4 bt=$5 ms
  [[ -x "./$bin" ]] || die "NTT binary missing: $B/$bin"
  ms=$(timeout 600 "./$bin" "$lg" "$bt" "$TRIALS" 2>>"$RUNLOG" \
    | awk -F, -v i="$impl" -v n="$lg" -v b="$bt" 'tolower($1)==i && $2==n && $3==b && !found++ {print $4}') \
    || die "NTT run failed for $bin at size 2^$lg, batch $bt. See $RUNLOG"
  [[ "$ms" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "Missing NTT timing from $bin at size 2^$lg, batch $bt. See $RUNLOG"
  echo "$impl,$field,$lg,$bt,$ms" | tee -a "$RAW"
}
: > "$RUNLOG"
for lg in $LOGS; do
  for bt in 1 16; do
    if [[ "$zera_only" == 0 ]]; then
      if ic=$(icicle_try ./icicle_ntt_bn254 "$lg" "$bt" "$TRIALS"); then
        ms=$(awk -F, 'tolower($1)=="icicle"{print $4; exit}' <<<"$ic")
        [[ "$ms" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "Missing ICICLE NTT timing at size 2^$lg, batch $bt"
        echo "icicle,bn254,$lg,$bt,$ms" | tee -a "$RAW"
      else
        [[ $? == 3 ]] || die "ICICLE NTT failed at size 2^$lg, batch $bt. See $RESULTS/icicle_runs.log"
        echo "icicle,bn254,$lg,$bt,LICENSE" | tee -a "$RAW"
      fi
      run sppark bn254 sppark_ntt_bn254 "$lg" "$bt"
    fi
    run zera   bn254 zera_ntt_bn254   "$lg" "$bt"
  done
  if [[ "$zera_only" == 0 ]]; then
    run sppark bls381 sppark_ntt_bls381 "$lg" 16
    run cuzk   bls381 cuzk_ntt_bls381   "$lg" 16
    run bellperson bls381 bellperson_ntt_bls381 "$lg" 16
  fi
  run zera   bls381 zera_ntt_bls381   "$lg" 16
  if [[ "$zera_only" == 0 ]]; then
    run sppark gl     sppark_ntt_gl     "$lg" 16
    run zeknox gl     zeknox_ntt_gl     "$lg" 16
  fi
  run zera   gl     zera_ntt_gl       "$lg" 16
done
if grep -q MISMATCH "$RUNLOG"; then die "NTT correctness check failed. See $RUNLOG"; fi

if [[ "$zera_only" == 1 ]]; then
  log "wrote $RAW"
  exit 0
fi
"$ZERA_PY" "$ZERA_ROOT/scripts/make_tables.py" ntt "$RAW" "$RESULTS/tab_ntt.csv"
log "wrote $RESULTS/tab_ntt.csv"
