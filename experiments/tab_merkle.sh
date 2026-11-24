#!/usr/bin/env bash
# Tab. "merkle-perf": Merkle tree construction time (ms), BN254, 2^18..2^21 leaves.
#   BLAKE3   GPU : Zera                     (ICICLE: recorded only)
#   Poseidon GPU : Zeknox, Zera
#   Poseidon CPU : Zeknox (OpenMP), Zera (OpenCilk), 20 workers
# NOTE: "blake3 gpu zera" uses zera_merkle_icicle.cpp -- the 2026-10-04 13:13
# version (ICICLE field types) that produced the published numbers; same workload
# as ICICLE (2^k leaves x 128 BN254 elements). zera_merkle.cpp is a later rewrite
# on Shockwave's field/hasher types (same roots, ~2.8x slower); reported as
# blake3_gpu_zerasw for reference.
# Zera's Poseidon kernels reuse Zeknox's BN254 field/Poseidon round code
# (poseidon/element_bn128.cu), so both sides share the same arithmetic.
# Output: $RESULTS/tab_merkle_raw.csv, $RESULTS/tab_merkle.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/merkle"
OCK="$ZERA_ROOT/src/kernels/ock++.py"
B=$(build_dir tab_merkle)
ZEK="$THIRD_PARTY/zeknox/native"
OCILK_LIB="$OPENCILK_ROOT/lib/clang/19/lib/x86_64-unknown-linux-gnu"
KIT_LIB="$ZERA_CC_ROOT/lib/clang/19/lib"
export LD_LIBRARY_PATH="$KIT_LIB:$KIT_LIB/x86_64-unknown-linux-gnu:$OCILK_LIB:$LD_LIBRARY_PATH"
export CILK_NWORKERS="${CILK_NWORKERS:-20}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-20}"
ICI="-I$ICICLE_ROOT/icicle/include -L$ICICLE_ROOT/build -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 -Wl,-rpath,$ICICLE_ROOT/build"

if [ -z "${SKIP_BUILD:-}" ]; then
  cd "$SRC"
  log "build: Zera BLAKE3 Merkle (GPU), paper version (ICICLE field types)"
  python3 "$OCK" -std=c++20 -O2 -o "$B/zera_merkle_blake3" zera_merkle_icicle.cpp -I"$ZERA_INC" $ICI
  log "build: Zera BLAKE3 Merkle (GPU), Shockwave field/hasher types (later rewrite)"
  python3 "$OCK" -std=c++20 -O2 -o "$B/zera_merkle_blake3_sw" zera_merkle.cpp -I"$ZERA_INC" $ICI
  log "build: ICICLE BLAKE3 Merkle"
  icicle_build "$B/icicle_merkle" icicle_merkle.cpp
  log "build: Zera Poseidon Merkle (GPU / CPU)"
  python3 "$OCK" -std=c++20 -O2 -DNDEBUG -DZERA_GPU -o "$B/zera_merkle_poseidon_gpu" \
    zera_merkle_poseidon_bn128.cpp -I"$ZERA_INC" -I"$SRC" -I"$ZEK"
  "$OPENCILK_ROOT/bin/clang++" -O3 -fopencilk -std=c++20 -DNDEBUG -I"$ZERA_INC" -I"$SRC" -I"$ZEK" \
    zera_merkle_poseidon_bn128.cpp -o "$B/zera_merkle_poseidon_cpu"
  log "build: Zeknox Poseidon Merkle (GPU / CPU)"
  [ -f "$ZEK/build/libzeknox.a" ] || die "build Zeknox first: scripts/build_baselines.sh zeknox"
  "$NVCC" -O3 -std=c++17 -I"$ZEK" zeknox_merkle_poseidon_bn128.cu -L"$ZEK/build" -lzeknox \
    -Xcompiler -fopenmp -o "$B/zeknox_merkle_poseidon_gpu"
  g++ -O3 -fopenmp -std=c++17 -DNDEBUG -I"$ZEK" \
    -x c++ "$ZEK/poseidon/element_bn128.cu" -x c++ "$ZEK/poseidon/poseidon_bn128.cu" -x none \
    "$ZEK/poseidon/poseidon.cpp" zeknox_merkle_poseidon_cpu.cpp -o "$B/zeknox_merkle_poseidon_cpu"
fi

gpu_check
cd "$B"
LOG="$RESULTS/tab_merkle.log"; : > "$LOG"
RAW="$RESULTS/tab_merkle_raw.csv"
echo "impl,hash,device,leaves,ms" > "$RAW"
# Each harness sweeps 2^18..2^21 itself and prints CSV-like result lines;
# leaf width 4 u64 (one BN254 element) as in the paper.
log "ICICLE BLAKE3 GPU"
if ic=$(icicle_try ./icicle_merkle); then
  awk '/size=/{split($0,a,"size="); n=a[2]+0} /^avg time:/{print "icicle,blake3,gpu,"n","$3}' <<<"$ic" >> "$RAW"
else
  for n in 262144 524288 1048576 2097152; do echo "icicle,blake3,gpu,$n,LICENSE" >> "$RAW"; done
fi
log "Zera BLAKE3 GPU (paper version)"
./zera_merkle_blake3 2>>"$LOG" | tee -a "$LOG" | awk '/size=/{split($0,a,"size="); n=a[2]+0} /^avg time:/{print "zera,blake3,gpu,"n","$3}' >> "$RAW" || true
log "Zera BLAKE3 GPU (Shockwave types)"
./zera_merkle_blake3_sw 2>>"$LOG" | tee -a "$LOG" | awk -F, '$1=="zera"&&$2=="blake3"{print "zerasw,blake3,gpu,"$3","$4}' >> "$RAW" || true
log "Zera Poseidon GPU"; ./zera_merkle_poseidon_gpu 4 2>>"$LOG" | tee -a "$LOG" | awk -F, '$1=="zera"{print "zera,poseidon,gpu,"$3","$4}' >> "$RAW" || true
log "Zera Poseidon CPU"; LD_LIBRARY_PATH="$OCILK_LIB:$LD_LIBRARY_PATH" ./zera_merkle_poseidon_cpu 4 2>>"$LOG" | tee -a "$LOG" | awk -F, '$1=="zera"{print "zera,poseidon,cpu,"$3","$4}' >> "$RAW" || true
log "Zeknox Poseidon GPU"; ./zeknox_merkle_poseidon_gpu 4 2>>"$LOG" | tee -a "$LOG" | awk -F, '$1=="zeknox"{print "zeknox,poseidon,gpu,"$4","$5}' >> "$RAW" || true
log "Zeknox Poseidon CPU"; ./zeknox_merkle_poseidon_cpu 4 2>>"$LOG" | tee -a "$LOG" | awk -F, '$1=="zeknox"{print "zeknox,poseidon,cpu,"$4","$5}' >> "$RAW" || true
# Roots are printed next to each timing; Zera and Zeknox Poseidon roots must match.
grep -E "root" "$LOG" > "$RESULTS/tab_merkle_roots.txt" || true

"$ZERA_PY" "$ZERA_ROOT/scripts/make_tables.py" merkle "$RAW" "$RESULTS/tab_merkle.csv"
log "wrote $RESULTS/tab_merkle.csv"
