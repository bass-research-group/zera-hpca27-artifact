#!/usr/bin/env bash
# Table IX: MSM time (ms), inputs 2^18..2^20.
#   harness/table9_msm.sh
#   COLUMNS=bls12_381_gpu.bellperson harness/table9_msm.sh
TABLE=table9 SIZES=${SIZES:-"18 19 20"}
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

SPPARK=$ROOT/baselines/sppark
NVCC_SM=${CUDA_ARCH#sm_}

# ---- cuZK, BLS12-377 G1 (patched in test/BLS377, see patches/) ---------------
c_cuzk_377() {
  local d="$OUT/cuzk-bls12-377"
  (cd "$ROOT/baselines/cuZK" && CUDA_ARCH=$CUDA_ARCH bash test/BLS377/run_msm_bench.sh "$d")
  cat "$d"/bls12-377-*.log > "$OUT/bls12_377_gpu.cuzk.raw"
  extract samples "$OUT/bls12_377_gpu.cuzk.raw" |
    record bls12_377_gpu.cuzk "cuZK test/BLS377/run_msm_bench.sh (median of 10)"
}

# ---- sppark GPU MSM (poc/msm-cuda Criterion bench) ---------------------------
# The bench takes one size per run (BENCH_NPOW); the paper reports Criterion's
# lower confidence bound for these columns.
sppark_gpu() { # FEATURE COLUMN
  local k tgt="$WORK/sppark-msm-$1"
  for k in $SIZES; do
    (cd "$SPPARK/poc/msm-cuda" && CARGO_TARGET_DIR=$tgt BENCH_NPOW=$k \
       cargo +"$RUST_TOOLCHAIN" bench --features="$1,quiet" --bench msm)
  done
  criterion "$tgt/criterion" 'CUDA/2__{k}' | awk '{print $1, $3}' |
    record "$2" "sppark poc/msm-cuda bench (Criterion lower bound)"
}
c_sppark_377_gpu() { sppark_gpu bls12_377 bls12_377_gpu.sppark; }
c_sppark_381_gpu() { sppark_gpu bls12_381 bls12_381_gpu.sppark; }

# ---- bellperson GPU MSM, BLS12-381 G1 (patched examples/msm_bench.rs) --------
c_bellperson() {
  (cd "$ROOT/baselines/bellperson" &&
   EC_GPU_CUDA_NVCC_ARGS="--fatbin --gpu-architecture=$CUDA_ARCH --generate-code=arch=compute_$NVCC_SM,code=$CUDA_ARCH" \
   EC_GPU_NUM_THREADS=$NUM_THREADS RAYON_NUM_THREADS=$NUM_THREADS BELLMAN_CPU_UTILIZATION=0.05 \
   MSM_BENCH_GROUP=g1 MSM_BENCH_MIN_LOG_N="${SIZES%% *}" MSM_BENCH_MAX_LOG_N="${SIZES##* }" \
   MSM_BENCH_WARMUPS=5 MSM_BENCH_SAMPLES=50 \
   cargo +"$RUST_TOOLCHAIN" run --release --no-default-features --features cuda --example msm-bench) |
    tee "$OUT/bls12_381_gpu.bellperson.raw"
  extract csv "$OUT/bls12_381_gpu.bellperson.raw" log_n median_ms group=g1 |
    record bls12_381_gpu.bellperson "bellperson examples/msm_bench.rs (median of 50)"
}

# ---- sppark CPU MSM, BLS12-377 (patched poc/msm-cpu) -------------------------
c_sppark_377_cpu() {
  (cd "$SPPARK" && CARGO_TARGET_DIR="$WORK/sppark-msm-cpu" \
     cargo +"$RUST_TOOLCHAIN" build --release --locked --manifest-path poc/msm-cpu/Cargo.toml)
  MSM_BENCH_CURVE=377 MSM_BENCH_THREADS=$NUM_THREADS \
    MSM_BENCH_MIN_LOG_N="${SIZES%% *}" MSM_BENCH_MAX_LOG_N="${SIZES##* }" \
    "$WORK/sppark-msm-cpu/release/msm-cpu" | tee "$OUT/bls12_377_cpu.sppark.raw"
  extract csv "$OUT/bls12_377_cpu.sppark.raw" log_n median_ms curve=bls12-377-g1 |
    record bls12_377_cpu.sppark "sppark poc/msm-cpu, $NUM_THREADS threads (median)"
}

# ---- Twisted Edwards on CPU: Yrrid vs Zera (src/cpp-msm) --------------------
# Yrrid is built with g++/OpenMP and Zera with the native compiler in OpenCilk
# mode. Inputs are the ZPrize test vectors (CPP_MSM_INPUTS).
cpp_msm_build() { # DIR CMAKE_ARGS...
  local dir=$1; shift
  [ -x "$dir/cpp-msm" ] || {
    cmake -S "$ROOT/src/cpp-msm" -B "$dir" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DBUILD_WITH_CUDA=OFF -DBUILD_WITH_KITSUNE=OFF "$@"
    cmake --build "$dir"
  }
}
cpp_msm() { # IMPL BUILD_DIR COLUMN
  need "$CPP_MSM_INPUTS/points" "CPP_MSM_INPUTS (scripts/fetch_msm_inputs.sh)"
  local raw="$OUT/$3.raw" k i output
  : > "$raw"
  for i in 1 2 3; do "$2/cpp-msm" -d "$CPP_MSM_INPUTS" -p "${WARMUP_LOG:-20}" --impl "$1" > /dev/null; done  # warm-up
  for k in $SIZES; do
    for i in $(seq 10); do
      output=$("$2/cpp-msm" -d "$CPP_MSM_INPUTS" -p "$k" --impl "$1")
      sed "s/^/log_n=$k /" <<<"$output" | tee -a "$raw"
      if ! grep -Fxq "Correct output" <<<"$output"; then
        echo "cpp-msm $1 result differs at 2^$k" >&2
        return 1
      fi
    done
  done
  extract regex "$raw" '^log_n=(?P<k>\d+) .*Total time is (?P<ms>[\d.]+) ms' |
    record "$3" "cpp-msm --impl $1 (mean of 10)"
}
c_te_yrrid() {
  cpp_msm_build "$WORK/cpp-msm-omp" -DBUILD_WITH_CILK=OFF -DCMAKE_CXX_COMPILER=g++
  cpp_msm yrrid "$WORK/cpp-msm-omp" bls12_377_te_cpu.yrrid
}
c_te_zera() {
  need "$ZERA_CXX" "run scripts/build_compilers.sh or set ZERA_PREFIX in harness/env.sh"
  cpp_msm_build "$WORK/cpp-msm-cilk-native" -DCMAKE_CXX_COMPILER="$ZERA_CXX"
  CILK_NWORKERS=$NUM_THREADS cpp_msm zera "$WORK/cpp-msm-cilk-native" bls12_377_te_cpu.zera
}

missing bls12_377_gpu.yrrid "Yrrid GPU MSM run setup not found (source: baselines/yrrid-msm-gpu, unverified)"
column  bls12_377_gpu.cuzk   c_cuzk_377
column  bls12_377_gpu.sppark c_sppark_377_gpu
missing bls12_377_gpu.zera   "Zera Weierstrass GPU MSM source not found"
missing bls12_381_gpu.cuzk   "fails on sm_90+ (legacy device-side cudaDeviceSynchronize); x in the paper"
column  bls12_381_gpu.bellperson c_bellperson
column  bls12_381_gpu.sppark c_sppark_381_gpu
missing bls12_381_gpu.zera   "Zera Weierstrass GPU MSM source not found"
column  bls12_377_cpu.sppark c_sppark_377_cpu
missing bls12_377_cpu.zera   "Zera Weierstrass CPU MSM source not found"
column  bls12_377_te_cpu.yrrid c_te_yrrid
column  bls12_377_te_cpu.zera  c_te_zera
say "rows in $ROWS"
