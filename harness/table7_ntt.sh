#!/usr/bin/env bash
# Table VII: NTT GPU time (ms) for 2^18..2^21-point transforms.
#   harness/table7_ntt.sh                      # every column
#   COLUMNS=bn254_b1.sppark,goldilocks_b16.zeknox harness/table7_ntt.sh
TABLE=table7 SIZES=${SIZES:-"18 19 20 21"}
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

SPPARK_NTT=$ROOT/baselines/sppark/poc/ntt-cuda
NTT_SRC=$ROOT/zera-benchmarks/ntt
ICICLE_LIBS="-licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254"
TRIALS=${TRIALS:-20}

# ---- sppark: Criterion benches in poc/ntt-cuda --------------------------------
# One Cargo target dir per field, so Criterion results of different fields
# (which share benchmark ids) do not overwrite each other.
sppark_bench() { # FEATURE BENCH
  (cd "$SPPARK_NTT" && CARGO_TARGET_DIR="$WORK/sppark-$1" BENCH_NPOW=$COMMA_SIZES \
     BENCH_BATCH=16 BENCH_STREAMS=1 cargo +"$RUST_TOOLCHAIN" bench --features="$1,quiet" --bench "$2")
}
sppark_single() { # FEATURE COLUMN
  sppark_bench "$1" ntt
  criterion "$WORK/sppark-$1/criterion" 'NTT/kernel_2__{k}' | record "$2" "sppark ntt bench, NTT/kernel/2**k"
}
sppark_batch() { # FEATURE COLUMN
  sppark_bench "$1" ntt_batch
  criterion "$WORK/sppark-$1/criterion" 'NTT-batch/kernel_16x2__{k}_streams=1' |
    record "$2" "sppark ntt_batch bench, 16 transforms, 1 stream"
}
c_bn254_b1_sppark()  { sppark_single bn254 bn254_b1.sppark; }
c_bn254_b16_sppark() { sppark_batch bn254 bn254_b16.sppark; }
c_bls_b16_sppark()   { sppark_batch bls12_381 bls12_381_b16.sppark; }
c_gl_b16_sppark()    { sppark_batch gl64 goldilocks_b16.sppark; }

# ---- ICICLE (BN254 only): zera-benchmarks/ntt/ntt_icicle_bench.cpp -----------
icicle_bin() {
  need "$ICICLE_BUILD/libicicle_field_bn254.so" "build baselines/icicle with -DCURVE=bn254; see README"
  need "$ICICLE_BACKEND_INSTALL_DIR" "ICICLE CUDA backend; see README"
  [ -x "$WORK/ntt_icicle_bench" ] ||
    clang++ -std=c++20 -O2 -o "$WORK/ntt_icicle_bench" "$NTT_SRC/ntt_icicle_bench.cpp" \
      -I"$ROOT/zera-benchmarks/include" -I"$ICICLE_ROOT/icicle/include" \
      -L"$ICICLE_BUILD" $ICICLE_LIBS -Wl,-rpath,"$ICICLE_BUILD"
}
icicle_ntt() { # BATCH COLUMN
  icicle_bin
  local raw="$OUT/$2.raw" k
  : > "$raw"
  for k in $SIZES; do "$WORK/ntt_icicle_bench" "$k" "$1" "$TRIALS" | tee -a "$raw"; done
  extract regex "$raw" "^ICICLE,(?P<k>\d+),$1,(?P<ms>[\d.]+)" |
    record "$2" "ntt_icicle_bench LOG $1 $TRIALS (ms per call)"
}
c_bn254_b1_icicle()  { icicle_ntt 1 bn254_b1.icicle; }
c_bn254_b16_icicle() { icicle_ntt 16 bn254_b16.icicle; }

# ---- Zera (BN254): zera-benchmarks/ntt/zera_ntt_batched.cpp ------------------
# Built as in ntt/run_zera_batched.sh: Kitsune's clang with -ftapir=cuda.
zera_bin() {
  local lib=$KITBUILD_NTT/lib/clang/19/lib ocilk=$KITBUILD_NTT/lib/clang/19/lib/x86_64-unknown-linux-gnu
  need "$KITBUILD_NTT/bin/clang++" "KITBUILD_NTT in harness/env.sh"
  [ -x "$WORK/zera_ntt_batched" ] ||
    CUDAABI_TARGET=$ZERA_NTT_PTX_ARCH "$KITBUILD_NTT/bin/clang++" -std=c++20 -O2 -ftapir=cuda \
      -mllvm -kitcuda-runtime-bc-path="$lib/kitcuda.bc" -mllvm -cuabi-embed-ptx \
      -I"$ROOT/zera-benchmarks/include" -I"$ICICLE_ROOT/icicle/include" \
      "$NTT_SRC/zera_ntt_batched.cpp" -o "$WORK/zera_ntt_batched" \
      -L"$ocilk" -Wl,-rpath,"$ocilk" -lopencilk -lopencilk-personality-cpp
  export LD_LIBRARY_PATH=$lib:$ocilk:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
}
zera_ntt() { # BATCH COLUMN
  zera_bin
  local raw="$OUT/$2.raw" k
  : > "$raw"
  for k in $SIZES; do "$WORK/zera_ntt_batched" "$k" "$1" "$TRIALS" | tee -a "$raw"; done
  extract regex "$raw" "^zera,(?P<k>\d+),$1,(?P<ms>[\d.]+)," |
    record "$2" "zera_ntt_batched LOG $1 $TRIALS (ms per call)"
}
c_bn254_b1_zera()  { zera_ntt 1 bn254_b1.zera; }
c_bn254_b16_zera() { zera_ntt 16 bn254_b16.zera; }

# ---- Zeknox (Goldilocks only): wrappers/rust/examples/ntt_bench.rs -----------
c_gl_b16_zeknox() {
  local z=$ROOT/baselines/zeknox
  # Zeknox's build.rs links native/build/libzeknox.a, building it (for sm_86/89/90)
  # if absent; build it here for this GPU instead.
  if [ ! -f "$z/native/build/libzeknox.a" ]; then
    cmake -S "$z/native" -B "$z/native/build" -DCUDA_ARCH="${CUDA_ARCH#sm_}" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$z/native/build" -j
  fi
  (cd "$z/wrappers/rust" && cargo +"$RUST_TOOLCHAIN" run --release --features=gl64 --example ntt_bench -- \
     --batches 16 --log-min "${SIZES%% *}" --log-max "${SIZES##* }") | tee "$OUT/goldilocks_b16.zeknox.raw"
  extract ws "$OUT/goldilocks_b16.zeknox.raw" log_n device_med_ms |
    record goldilocks_b16.zeknox "zeknox ntt_bench --batches 16 (device_med_ms)"
}

column bn254_b1.sppark      c_bn254_b1_sppark
icicle_column bn254_b1.icicle      c_bn254_b1_icicle
column bn254_b1.zera        c_bn254_b1_zera
column bn254_b16.sppark     c_bn254_b16_sppark
icicle_column bn254_b16.icicle     c_bn254_b16_icicle
column bn254_b16.zera       c_bn254_b16_zera
column bls12_381_b16.sppark c_bls_b16_sppark
missing bls12_381_b16.cuzk       "cuZK NTT benchmark setup not found"
missing bls12_381_b16.bellperson "bellperson NTT benchmark setup not found"
missing bls12_381_b16.zera       "Zera BLS12-381 NTT source not found"
column goldilocks_b16.sppark c_gl_b16_sppark
column goldilocks_b16.zeknox c_gl_b16_zeknox
missing goldilocks_b16.zera "Zera Goldilocks NTT source not found"
say "rows in $ROWS"
