#!/usr/bin/env bash
# Table VIII: Merkle tree construction time (ms) over BN254, inputs 2^18..2^21.
#   harness/table8_merkle.sh
#   COLUMNS=poseidon_gpu.zera,poseidon_gpu.zeknox harness/table8_merkle.sh
TABLE=table8 SIZES=${SIZES:-"18 19 20 21"}
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

MERKLE_SRC=$ROOT/zera-benchmarks/merkle
ICICLE_LIBS="-licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254"
REPEATS=${REPEATS:-5}

# ---- BLAKE3 on GPU: ICICLE (merkle/icicle_merkle.cpp) -------------------------
# The driver hard-codes one size (int sizes[] = {1 << 20}); build one copy per
# size. Each leaf is a 128-element row, so 2^k leaves hash 2^k x 128 scalars.
c_blake3_icicle() {
  need "$ICICLE_BUILD/libicicle_hash.so" "build baselines/icicle with -DCURVE=bn254 -DHASH=ON; see README"
  need "$ICICLE_BACKEND_INSTALL_DIR" "ICICLE CUDA backend; see README"
  local raw="$OUT/blake3_gpu.icicle.raw" k i
  : > "$raw"
  for k in $SIZES; do
    sed "s/int sizes\[\] = {1 << 20};/int sizes[] = {1 << $k};/" "$MERKLE_SRC/icicle_merkle.cpp" > "$WORK/icicle_merkle_$k.cpp"
    grep -q "{1 << $k}" "$WORK/icicle_merkle_$k.cpp"
    [ -x "$WORK/icicle_merkle_$k" ] ||
      clang++ -std=c++20 -O2 -o "$WORK/icicle_merkle_$k" "$WORK/icicle_merkle_$k.cpp" \
        -I"$ROOT/zera-benchmarks/include" -I"$ICICLE_ROOT/icicle/include" \
        -L"$ICICLE_BUILD" $ICICLE_LIBS -Wl,-rpath,"$ICICLE_BUILD"
    for i in $(seq "$REPEATS"); do "$WORK/icicle_merkle_$k" | tee -a "$raw"; done
  done
  extract regex "$raw" 'size=(?P<n>\d+) ===[\s\S]*?^avg time: (?P<ms>[\d.]+) ms' |
    record blake3_gpu.icicle "icicle_merkle.cpp, sizes={1<<k}, mean of $REPEATS runs"
}

# ---- BLAKE3 on GPU: Zera (merkle/zera_merkle_paper.cpp) ----------------------
# The paper driver times four configurations, each the sum of two matrix
# commitments, and labels each by its first matrix's size (2^18..2^21).
c_blake3_zera() {
  need "$ZERA_OCK" "ZERA_OCK in harness/env.sh"
  need "$ICICLE_BUILD/libicicle_field_bn254.so" "the driver uses ICICLE's BN254 field type"
  [ -x "$WORK/zera_merkle_paper" ] ||
    OPENCILK_PATH=$OPENCILK_PATH KITSUNE_PATH=$KITSUNE_PATH python3 "$ZERA_OCK" -std=c++20 -O2 \
      -o "$WORK/zera_merkle_paper" "$MERKLE_SRC/zera_merkle_paper.cpp" \
      -I"$ROOT/zera-benchmarks/include" -I"$ICICLE_ROOT/icicle/include" \
      -L"$ICICLE_BUILD" $ICICLE_LIBS -Wl,-rpath,"$ICICLE_BUILD"
  "$WORK/zera_merkle_paper" | tee "$OUT/blake3_gpu.zera.raw"
  extract regex "$OUT/blake3_gpu.zera.raw" 'size=(?P<n>\d+) ===[\s\S]*?^avg time: (?P<ms>[\d.]+) ms' |
    record blake3_gpu.zera "zera_merkle_paper.cpp (sum of the configuration's two trees)"
}

# ---- Poseidon on GPU: Zera vs Zeknox (merkle-poseidon-vs-zeknox) -------------
# build.sh/run.py expect ../../zeknox and ../../zera-icicle-benchmarks-pub next
# to the benchmark directory; recreate that layout under work/.
poseidon_gpu() {
  local p=$WORK/poseidon
  if [ ! -f "$p/results/summary.csv" ]; then
    mkdir -p "$p/bench"
    ln -sfn "$ROOT/baselines/zeknox" "$p/zeknox"
    ln -sfn "$ROOT/zera-benchmarks" "$p/zera-icicle-benchmarks-pub"
    rm -rf "$p/bench/poseidon1"
    cp -r "$ROOT/zera-benchmarks/merkle-poseidon-vs-zeknox" "$p/bench/poseidon1"
    sed -i "s/-arch=sm_120/-arch=$CUDA_ARCH/g" "$p/bench/poseidon1/build.sh"
    (cd "$p/bench/poseidon1" && OCK=$ZERA_OCK ./build.sh && python3 run.py)
    cp "$p/bench/poseidon1/results/summary.csv" "$p/bench/poseidon1/results/samples.csv" "$OUT/"
    mkdir -p "$p/results" && cp "$p/bench/poseidon1/results/summary.csv" "$p/results/"
  fi
}
c_poseidon_zera()   { poseidon_gpu; extract csv "$WORK/poseidon/results/summary.csv" log2_leaves zera_median_ms | record poseidon_gpu.zera "merkle-poseidon-vs-zeknox run.py (median)"; }
c_poseidon_zeknox() { poseidon_gpu; extract csv "$WORK/poseidon/results/summary.csv" log2_leaves zeknox_median_ms | record poseidon_gpu.zeknox "merkle-poseidon-vs-zeknox run.py (median)"; }

# ---- Poseidon on CPU: Zeknox (native/tests/bench_merkle_cpu.cpp) -------------
# CPU-only Zeknox build with its OpenMP Merkle benchmark, BN254 Poseidon,
# 64-byte (8-word) leaves as in the GPU comparison.
c_poseidon_cpu_zeknox() {
  local b=$WORK/zeknox-cpu
  [ -x "$b/bench_merkle_cpu.exe" ] || {
    cmake -S "$ROOT/baselines/zeknox/native" -B "$b" -DUSE_CUDA=OFF -DBUILD_BENCH=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build "$b" -j --target bench_merkle_cpu.exe
  }
  "$b/bench_merkle_cpu.exe" --hash poseidon_bn128 --log-min "${SIZES%% *}" --log-max "${SIZES##* }" \
    --leaf-size 8 --threads "$NUM_THREADS" | tee "$OUT/poseidon_cpu.zeknox.raw"
  extract ws "$OUT/poseidon_cpu.zeknox.raw" log_n median_ms |
    record poseidon_cpu.zeknox "bench_merkle_cpu --hash poseidon_bn128 --leaf-size 8 (median)"
}

icicle_column blake3_gpu.icicle   c_blake3_icicle
column blake3_gpu.zera     c_blake3_zera
column poseidon_gpu.zeknox c_poseidon_zeknox
column poseidon_gpu.zera   c_poseidon_zera
column poseidon_cpu.zeknox c_poseidon_cpu_zeknox
missing poseidon_cpu.zera "Zera CPU Poseidon Merkle source not found"
say "rows in $ROWS"
