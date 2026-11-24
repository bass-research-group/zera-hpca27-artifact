#!/usr/bin/env bash
# Fig. "NTT-ablation": ablation of Zera optimizations on batched NTT
# (batch = 20, BN254), sizes 2^14 .. 2^21.
#   cpu        : Zera-CPU (OpenCilk)
#   radix2_ss  : 1 kernel per radix-2 stage, single stream
#   radix2     : + concurrent streams across the batch          (TLP)
#   radix64    : + shared-memory radix-64 super-stages          (CHP, shallow)
#   twolevel   : + 2-level fused structure (MTILE=10)           (CHP)
#   vecmem     : + 128-bit vectorized memory access             (VMA)
#   vec_cumath : + CUDA-math raw Montgomery multiply
#   cuda       : hand-written nvcc reference, same algorithm
#   icicle     : ICICLE; its licence is no longer supported, so on the licence
#                error the paper's recorded value is used (see icicle_license.txt)
# Output: $RESULTS/batched_ntt_ablation_b20.csv
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/kernels/ntt"
B=$(build_dir ntt_ablation)
KB="$ZERA_NTT_CC_ROOT"
OCILK_DIR="$KB/lib/clang/19/lib/x86_64-unknown-linux-gnu"
export LD_LIBRARY_PATH="$KB/lib/clang/19/lib:$OCILK_DIR:$LD_LIBRARY_PATH"
CLANG="$KB/bin/clang++"
[ -x "$CLANG" ] || die "Zera NTT compiler not found at $CLANG (see scripts/build_compilers.sh)"

INC="-I$ZERA_INC -I$ICICLE_SNARK_ROOT/icicle/include -I$ICICLE_SNARK_ROOT/icicle/backend/cuda/include"
DEVFLAGS="-std=c++20 -O2 -ftapir=cuda -mllvm -kitcuda-runtime-bc-path=$KB/lib/clang/19/lib/kitcuda.bc -mllvm -cuabi-embed-ptx"
LINK="-L$OCILK_DIR -Wl,-rpath,$OCILK_DIR -lopencilk -lopencilk-personality-cpp"

BATCH=20
LOGS=$(pick "14 16 18" "14 15 16 17 18 19 20 21")
TRIALS=$(pick 5 20)

if [ -z "${SKIP_BUILD:-}" ]; then
  log "building NTT ablation variants in $B"
  cd "$B"
  $CLANG -std=c++20 -O2 -ftapir=cuda $INC -c "$SRC/ntt_host.cpp" -o ntt_host.o
  dev() {  # dev <name> <src> [defs...]
    local name=$1 src=$2; shift 2
    log "  zera_abl_$name"
    $CLANG $DEVFLAGS "$@" $INC -c "$SRC/$src" -o "abl_$name.o"
    $CLANG $DEVFLAGS "abl_$name.o" ntt_host.o -o "zera_abl_$name" $LINK
  }
  log "  zera_abl_cpu"
  $CLANG -std=c++20 -O2 $INC -c "$SRC/ntt_cpu.cpp" -o abl_cpu.o
  $CLANG $DEVFLAGS abl_cpu.o ntt_host.o -o zera_abl_cpu $LINK
  dev radix2_ss  ntt_radix2_singlestream.cpp
  dev radix2     ntt_radix2.cpp
  dev radix64    ntt_kernels.cpp -DMTILE=6  -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=0
  dev twolevel   ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=0
  dev vecmem     ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=1 -DUSE_VEC_COPY=1 -DUSE_CM_RAW=0
  dev optimized  ntt_kernels.cpp -DMTILE=10 -DUSE_ZPTX_MUL=0 -DUSE_CM_RAW=1 -DUSE_VEC_COPY=1
  log "  cuda_batched (nvcc)"
  "$NVCC" -O3 -std=c++17 -arch=native --expt-relaxed-constexpr $INC "$SRC/cuda_batched.cu" -o cuda_batched
  log "  abl_icicle (ICICLE NTT)"
  icicle_build abl_icicle "$SRC/ntt_icicle_bench.cpp"
fi

gpu_check
cd "$B"
EXPECTED="$ZERA_ROOT/results/expected/batched_ntt_ablation_b20.csv"
OUT="$RESULTS/batched_ntt_ablation_b20.csv"
RUNLOG="$RESULTS/batched_ntt_ablation_b20.log"
: > "$RUNLOG"
ms() { ./"$1" "$2" "$BATCH" "$TRIALS" 2>>"$RUNLOG" | awk -F, '$1=="zera"||$1=="cuda"{print $4; exit}'; }

echo "log_n,cpu_ms,radix2_ss_ms,radix2_ms,radix64_ms,twolevel_ms,vecmem_ms,vec_cumath_ms,cuda_ms,icicle_ms" > "$OUT"
for lg in $LOGS; do
  log "log_n=$lg"
  row="$lg"
  for bin in zera_abl_cpu zera_abl_radix2_ss zera_abl_radix2 zera_abl_radix64 zera_abl_twolevel \
             zera_abl_vecmem zera_abl_optimized cuda_batched; do
    row+=",$(ms $bin $lg)"
  done
  if ic=$(icicle_try ./abl_icicle "$lg" "$BATCH" "$TRIALS"); then
    row+=",$(awk -F, 'tolower($1)=="icicle"{print $4; exit}' <<<"$ic")"
  else
    row+=",$(expected_col "$EXPECTED" "$lg" icicle_ms)"   # recorded value (licence unavailable)
  fi
  echo "$row" | tee -a "$OUT"
done

if grep -q MISMATCH "$RUNLOG"; then die "correctness check FAILED, see $RUNLOG"; fi
log "correctness: $(grep -c ' OK' "$RUNLOG") OK checks, 0 mismatches"
log "wrote $OUT"
