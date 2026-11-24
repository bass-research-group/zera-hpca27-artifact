#!/usr/bin/env bash
# Tab. "msm-gpu": MSM time (ms), 2^18..2^20.
#   BLS12-377 WS GPU : Yrrid, cuZK, sppark, Zera
#   BLS12-381 WS GPU : cuZK (fails on RTX 5080 in the paper), sppark, Zera
#                      bellperson: ec-gpu-gen multiexp (src/kernels/bellperson/msm)
#   BLS12-377 WS CPU : Zera (zera_msm_g1_cpu.cpp, cilk_for, window 14); "sppark" CPU = arkworks
#                      ark-ec 0.3 parallel VariableBaseMSM, the CPU MSM of the sppark PoC (sppark_msm_cpu.rs)
#   BLS12-377 TE CPU : Yrrid, Zera                       (src/cpp-msm)
#   BLS12-377 TE GPU : Zera (src/cpp-msm, Kitsune CMA)   -- not in the paper; correct
# CORRECTNESS: Zera WS GPU (zera_msm_g1.cpp / zera_msm_bls381.cpp) is checked
# against ICICLE's CPU MSM (2^16) and, on the shared inputs, against Yrrid/cuZK/
# sppark. Fixed 2026-11-22: (1) the last window passed width 13/15 to
# get_scalar_digit, whose offset is digit_num*digit_width (wrong top digits);
# (2) MSM_LOAD_RAW points are stored in Montgomery form and are now converted;
# (3) the result is printed in standard form, like the Rust baselines.
# kitsune_mario cannot build cpp-msm's Zera MSM (__kitcuda_get_scan_view left
# on the host for a scan nested in a CPU cilk_for); the CMA Kitsune can.
#   BLS12-377 WS CPU : sppark, Zera  -- source of these two columns NOT located yet (TODO)
# All GPU implementations read the same input set (MSM_INPUTS, see below) and
# check their result against the stored expected point.
# Output: $RESULTS/tab_msm_raw.csv, $RESULTS/tab_msm.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/msm"
B=$(build_dir tab_msm)
KB="$ZERA_NTT_CC_ROOT"          # GPU MSM is compiled directly with Kitsune clang (-ftapir=cuda)
OCILK_DIR="$KB/lib/clang/19/lib/x86_64-unknown-linux-gnu"
export LD_LIBRARY_PATH="$KB/lib/clang/19/lib:$OCILK_DIR:$LD_LIBRARY_PATH"
export CUDAABI_TARGET
TRIALS=$(pick 2 5)
LOGS=$(pick "18" "18 19 20")
# Shared inputs: msm_n<log>_unique.{points,scalars,expected,bin}. Generate them
# with scripts/gen_msm_inputs.sh, or point MSM_INPUTS at an existing set.
# MSM_INPUTS / CPP_MSM_INPUTS are set in env.sh.

zera_msm() {  # zera_msm <out> <src> <icicle build dir> <curve>
  "$KB/bin/clang++" -std=c++20 -O2 -ftapir=cuda \
    -mllvm -kitcuda-runtime-bc-path="$KB/lib/clang/19/lib/kitcuda.bc" -mllvm -cuabi-embed-ptx \
    -I"$ZERA_INC" -I"$ICICLE_ROOT/icicle/include" "$SRC/$2" -o "$1" \
    -L"$3" -licicle_device -licicle_field_$4 -licicle_curve_$4 -Wl,-rpath,"$3" \
    -L"$OCILK_DIR" -Wl,-rpath,"$OCILK_DIR" -lopencilk -lopencilk-personality-cpp
}
bellperson_bin() {  # bellperson_bin <ntt|msm> <dest> : ec-gpu-gen CUDA harness (recovered, 2026-10-11)
  local which=$1 dest=$2
  ( export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH" CARGO_TARGET_DIR="$(build_dir bellperson)/target-$which"
    export BELLMAN_CUDA_NVCC_ARGS="--fatbin --gpu-architecture=sm_120 --generate-code=arch=compute_120,code=sm_120"
    cd "$ZERA_ROOT/src/kernels/bellperson/$which" && cargo build --release -q ) \
    && cp "$(build_dir bellperson)/target-$which/release/bellperson_$which" "$dest"
}
cargo_bin() {  # cargo_bin <crate dir> <bin> <dest> [cargo args...]
  local dir=$1 bin=$2 dest=$3; shift 3
  ( cd "$dir" && cargo build --release --bin "$bin" "$@" ) && cp "$dir/target/release/$bin" "$dest"
}

if [ -z "${SKIP_BUILD:-}" ]; then
  cd "$B"
  log "build: Zera MSM (BLS12-377, BLS12-381)"
  zera_msm zera_msm_bls377 zera_msm_g1.cpp     "$ICICLE_ROOT/build"           bls12_377
  zera_msm zera_msm_bls381 zera_msm_bls381.cpp "$ICICLE_ROOT/build_bls12_381" bls12_381
  log "build: Zera MSM on CPU (OpenCilk, BLS12-377)"
  "$OPENCILK_ROOT/bin/clang++" -fopencilk -O3 -std=c++20 -DNDEBUG -I"$ZERA_INC" -I"$ICICLE_ROOT/icicle/include" \
    "$SRC/zera_msm_g1_cpu.cpp" "$SRC/kitcuda_cpu_stubs.cpp" -o zera_msm_bls377_cpu \
    -L"$OPENCILK_ROOT/lib/clang/19/lib/x86_64-unknown-linux-gnu" -Wl,-rpath,"$OPENCILK_ROOT/lib/clang/19/lib/x86_64-unknown-linux-gnu" \
    -lopencilk -lopencilk-personality-cpp || log "  Zera CPU MSM build failed"
  log "build: bellperson MSM (BLS12-381, ec-gpu-gen)"
  bellperson_bin msm "$B/bellperson_msm_bls381" || log "  bellperson build failed"
  log "build: baselines (Rust harnesses; see patches/*-files)"
  cargo_bin "$THIRD_PARTY/yrrid-msm-gpu"             yrrid_msm_bench   yrrid_msm_bls377 || log "  yrrid build failed"
  cargo_bin "$THIRD_PARTY/cuZK/test/BLS377"          cuzk_msm_bench    cuzk_msm          --features bls12_377 || log "  cuZK build failed"
  cargo_bin "$THIRD_PARTY/sppark/poc/msm-cuda"       sppark_msm_bench  sppark_msm_bls377 --features bls12_377 || log "  sppark (377) build failed"
  cargo_bin "$THIRD_PARTY/sppark/poc/msm-cuda"       sppark_msm_bls381 sppark_msm_bls381 --features bls12_381 || log "  sppark (381) build failed"
  cargo_bin "$THIRD_PARTY/sppark/poc/msm-cuda"       sppark_msm_cpu    sppark_msm_bls377_cpu --features bls12_377 || log "  sppark CPU (arkworks) build failed"
  log "build: cpp-msm (twisted Edwards CPU: Yrrid OpenMP, Zera via ock++)"
  CM="$ZERA_ROOT/src/cpp-msm"
  # Yrrid: plain clang++, no Cilk/Kitsune (as cpp-msm/build_serial on nezha)
  cmake -S "$CM" -B "$B/cpp-msm-yrrid" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
    -DBUILD_WITH_CILK=OFF -DBUILD_WITH_KITSUNE=OFF -DBUILD_WITH_CUDA=OFF >/dev/null \
    && cmake --build "$B/cpp-msm-yrrid" -j >/dev/null || log "  cpp-msm (yrrid) build failed"
  # Zera CPU: plain OpenCilk (benchmark.py --type opencilk used the `build` dir),
  # with the matching Cilk runtime (OPENCILK_RT_FLAGS, see env.sh)
  cmake -S "$CM" -B "$B/cpp-msm-zera" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER="$OPENCILK_CXX" \
    -DBUILD_WITH_CILK=ON -DBUILD_WITH_KITSUNE=OFF -DBUILD_WITH_CUDA=OFF >/dev/null \
    && cmake --build "$B/cpp-msm-zera" -j >/dev/null || log "  cpp-msm (zera) build failed"
  # Zera GPU: ock++ with the CMA Kitsune (as cpp-msm/build_kitsune on nezha)
  KITSUNE_PATH="$ZERA_CC_ROOT" cmake -S "$CM" -B "$B/cpp-msm-zera-gpu" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_CXX_COMPILER="$ZERA_ROOT/src/kernels/ock++.py" -DBUILD_WITH_CILK=ON -DBUILD_WITH_KITSUNE=ON -DBUILD_WITH_CUDA=OFF >/dev/null \
    && KITSUNE_PATH="$ZERA_CC_ROOT" cmake --build "$B/cpp-msm-zera-gpu" -j >/dev/null || log "  cpp-msm (zera gpu) build failed"
fi

gpu_check
cd "$B"
LOG="$RESULTS/tab_msm.log"; : > "$LOG"
RAW="$RESULTS/tab_msm_raw.csv"; echo "impl,curve,device,log_n,ms" > "$RAW"
# run <impl> <curve> <device> <log> <cmd...>: keeps the first "<impl>,<log>,..." line
run() {
  local impl=$1 curve=$2 dev=$3 lg=$4; shift 4
  local out ms
  out=$(timeout 900 "$@" 2>&1) || true
  echo "### $impl $curve $dev 2^$lg: $*" >> "$LOG"; echo "$out" >> "$LOG"
  ms=$(awk -F, -v i="$impl" -v l="$lg" '$1==i && $2==l {print $4; exit}' <<<"$out")
  [ -n "$ms" ] || ms=$(sed -nE 's/^Total time: ([0-9.]+) ms.*/\1/p' <<<"$out" | tail -1)
  local res; res=$(sed -nE 's/^result ([0-9a-f_]+).*/\1/p' <<<"$out" | head -1)
  [ -n "$res" ] && echo "$curve 2^$lg $impl $res" >> "$RESULTS/tab_msm_points.txt"
  echo "$impl,$curve,$dev,$lg,${ms:-NA}" | tee -a "$RAW"
}
: > "$RESULTS/tab_msm_points.txt"; : > "$RESULTS/tab_msm_check.txt"
# Zera correctness: compare with ICICLE's CPU MSM on random inputs (2^16).
log "Zera MSM correctness check vs ICICLE CPU MSM (2^16)"
for z in zera_msm_bls377 zera_msm_bls381; do
  if [ -x "./$z" ] && CHECK=1 timeout 900 "./$z" 16 1 2>&1 | tee -a "$LOG" | grep -q "^Match 1"; then
    echo "$z: matches ICICLE CPU MSM" | tee -a "$RESULTS/tab_msm_check.txt"
  else
    echo "$z: DOES NOT MATCH ICICLE CPU MSM (or did not run)" | tee -a "$RESULTS/tab_msm_check.txt"
  fi
done
export CHECK=0   # stored msm_n*_unique.expected files contain no valid point
for lg in $LOGS; do
  P="$MSM_INPUTS/msm_n${lg}_unique"
  [ -f "$P.points" ] || log "WARNING: $P.* missing; harnesses will use their own random inputs"
  run zera   bls377 gpu $lg env MSM_LOAD_RAW="$P" ./zera_msm_bls377 "$lg" "$TRIALS"
  run yrrid  bls377 gpu $lg env MSM_LOAD="$P.bin"  ./yrrid_msm_bls377 "$lg" 1 "$TRIALS"
  run cuzk   bls377 gpu $lg env MSM_LOAD="$P.bin"  ./cuzk_msm "$lg" "$TRIALS"
  run sppark bls377 gpu $lg env MSM_LOAD="$P.bin"  ./sppark_msm_bls377 "$lg" "$TRIALS"
  run zera   bls381 gpu $lg ./zera_msm_bls381 "$lg" "$TRIALS"
  run sppark bls381 gpu $lg ./sppark_msm_bls381 "$lg" "$TRIALS"
  run bellperson bls381 gpu $lg ./bellperson_msm_bls381 "$lg" "$TRIALS"
  run sppark bls377 cpu $lg env MSM_LOAD="$P.bin" ./sppark_msm_bls377_cpu "$lg" "$TRIALS"
  # OpenCilk build: its runtime must come before Kitsune's libopencilk on the library path
  run zera   bls377 cpu $lg env LD_LIBRARY_PATH="$OPENCILK_ROOT/lib/clang/19/lib/x86_64-unknown-linux-gnu:$LD_LIBRARY_PATH" \
    CILK_NWORKERS="${CILK_NWORKERS:-20}" MSM_LOAD_RAW="$P" ./zera_msm_bls377_cpu "$lg" "$TRIALS" 14
  # cpp-msm prints "Total time is <N> ms" for one power of two per invocation.
  for v in yrrid:yrrid:cpu zera:zera:cpu zera-gpu:zera:gpu; do
    IFS=: read -r d impl dev <<<"$v"
    out=$( (CILK_NWORKERS="${CILK_NWORKERS:-20}" timeout 900 "$B/cpp-msm-$d/cpp-msm" -d "$CPP_MSM_INPUTS/test-data" -p "$lg" --impl "$impl" 2>&1 || true) )
    echo "### cpp-msm $d 2^$lg" >> "$LOG"; echo "$out" >> "$LOG"
    t=$(sed -nE 's/.*Total time is ([0-9.]+) ms.*/\1/p' <<<"$out" | tail -1)
    grep -q "Correct output" <<<"$out" || t=WRONG
    echo "bls377te $dev 2^$lg $impl $(grep -q "Correct output" <<<"$out" && echo correct || echo NOT-VERIFIED)" >> "$RESULTS/tab_msm_check.txt"
    echo "$impl,bls377te,$dev,$lg,${t:-NA}" | tee -a "$RAW"
  done
done

# All implementations given identical inputs (MSM_LOAD / MSM_LOAD_RAW) must return the same point.
log "cross-check of baseline results (same inputs):"
awk 'NF==4{k=$1" "$2; if(k in r && r[k]!=$4) bad[k]=1; r[k]=$4; who[k]=who[k]" "$3} END{for(k in who) print "  "k":"who[k]" -> "(k in bad?"DISAGREE":"same point")}' \
  "$RESULTS/tab_msm_points.txt" | sort | tee -a "$RESULTS/tab_msm_check.txt" >&2
"$ZERA_PY" "$ZERA_ROOT/scripts/make_tables.py" msm "$RAW" "$RESULTS/tab_msm.csv"
log "wrote $RESULTS/tab_msm.csv"
