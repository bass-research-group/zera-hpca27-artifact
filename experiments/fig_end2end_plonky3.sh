#!/usr/bin/env bash
# Figure 4(c): median of three verified BabyBear Keccak trace+prove times
# across the C++ OpenCilk, Zera GPU, and Rust implementations.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
source "$(dirname "$0")/../env.sh"
source "$ZERA_ROOT/scripts/common.sh"

SRC="$ZERA_ROOT/src/plonky3"
B=$(build_dir plonky3)
CXX="$ZERA_PREFIX/bin/clang++"
CPP_CPU="$B/cpu/prove_baby_bear_sha256"
CPP_GPU="$B/gpu/prove_baby_bear_sha256"
CPP_GPU_TEST="$B/gpu/test_gpu_lde"
EXPS=$(pick "9 11" "9 10 11 12 13 14")
export LD_LIBRARY_PATH="$CUDA_HOME/lib64" KITRT_VERBOSE=0
unset P3_PROFILE P3_LDE_PROFILE P3_GPU_KECCAK_TRACE_DISABLE P3_GPU_SHA256_DISABLE
unset P3_PARALLEL_BATCH_INVERSE_DISABLE P3_DISABLE_GPU_KECCAK_QUOTIENT

if [[ -z "${SKIP_BUILD:-}" ]]; then
  [[ -x "$CXX" ]] || die "native Zera compiler not found at $CXX"
  log "build: Plonky3 OpenCilk and Zera GPU"
  mk=(make -C "$SRC" BUILD=release CXX="$CXX" BUILD_DIR="$B/cpu" GPU_BUILD_DIR="$B/gpu")
  targets=(example example-gpu)
  if [[ "${ZERA_VERIFY_ONLY:-0}" == 1 ]]; then
    targets+=("$CPP_GPU_TEST")
  fi
  "${mk[@]}" "${targets[@]}" >"$B/build.log" 2>&1 \
    || die "Plonky3 C++ build failed, see $B/build.log"
  if [[ -n "${PLONKY3_RS:-}" ]]; then
    log "build: Rust Plonky3 (serial / parallel)"
    (
      cd "$PLONKY3_RS"
      export RUSTFLAGS='-C target-cpu=native'
      cargo=(cargo "+$PLONKY3_RUST_TOOLCHAIN" build --release -p p3-keccak-air --example prove_baby_bear_sha256)
      CARGO_TARGET_DIR=target/bench-serial "${cargo[@]}" --no-default-features &&
        CARGO_TARGET_DIR=target/bench-parallel "${cargo[@]}" --features parallel
    ) >"$B/build_rust.log" 2>&1 || die "Plonky3 Rust build failed, see $B/build_rust.log"
  fi
fi

gpu_check
LOG="$RESULTS/fig_end2end_plonky3.log"
OUT="$RESULTS/fig_end2end_plonky3.csv"
: >"$LOG"
sample_log=$(mktemp "$B/proof.XXXXXX")
output_tmp=
trap 'rm -f -- "$sample_log" "${output_tmp:-}"' EXIT

# A timing is valid only after the process verifies its proof and exits successfully.
proof_time() {
  local implementation=$1 hashes=$2 parameters=$3
  shift 3
  local -a args=(--num-hashes "$hashes")
  if [[ "$parameters" == testing ]]; then
    args+=(--testing)
  fi
  printf '### %s, %s hashes\n' "$implementation" "$hashes" >>"$LOG"
  local status=0
  "$@" "${args[@]}" >"$sample_log" 2>&1 || status=$?
  cat "$sample_log" >>"$LOG"
  [[ "$status" -eq 0 ]] || die "$implementation exited $status, see $LOG"
  case "$implementation" in
    cpp_gpu)
      grep -Fxq "verified $hashes Keccak-f permutation(s) with $parameters FRI parameters [DFT=KitsuneGpuBowers]" "$sample_log" \
        && grep -Eq '^trace: .*GPU descriptor\)$' "$sample_log" \
        || die "expected a verified GPU trace and proof, see $LOG"
      ;;
    cpp_serial|cpp_parallel)
      grep -Fxq "verified $hashes Keccak-f permutation(s) with $parameters FRI parameters [DFT=Radix2Bowers]" "$sample_log" \
        || die "expected a verified CPU proof from $implementation, see $LOG"
      ;;
    rust_serial|rust_parallel)
      grep -Fxq "num_hashes: $hashes" "$sample_log" \
        || die "expected $hashes hashes from the patched Rust example, see $LOG"
      ;;
  esac
  awk '
    /^trace\+prove:/ {
      if (++count != 1 || $2 !~ /^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/ || $2 + 0 <= 0 || $3 != "s")
        exit 1
      value = $2
    }
    END { if (count != 1 || value == "") exit 1; print value }
  ' "$sample_log" || die "missing or invalid trace+prove time from $implementation, see $LOG"
}

CILK_NWORKERS=1 proof_time cpp_serial 1 testing "$CPP_CPU" >/dev/null
CILK_NWORKERS=20 proof_time cpp_parallel 1 testing "$CPP_CPU" >/dev/null
CILK_NWORKERS=20 KITRT_VERBOSE=1 proof_time cpp_gpu 1 testing "$CPP_GPU" >/dev/null
for kernel in generate_keccak_trace coset_first_half_fused sha256_rows; do
  grep -Eq "^kitcuda: (nested )?kernel '_cuabi_kern_.*$kernel[^']*' launch parameters:$" "$sample_log" \
    || die "Plonky3 did not launch the $kernel CUDA kernel, see $LOG"
done
if [[ -n "${PLONKY3_RS:-}" ]]; then
  RUST_SERIAL="$PLONKY3_RS/target/bench-serial/release/examples/prove_baby_bear_sha256"
  RUST_PARALLEL="$PLONKY3_RS/target/bench-parallel/release/examples/prove_baby_bear_sha256"
  RUST_LOG=error RAYON_NUM_THREADS=1 proof_time rust_serial 1 benchmark "$RUST_SERIAL" >/dev/null
  RUST_LOG=error RAYON_NUM_THREADS=20 proof_time rust_parallel 1 benchmark "$RUST_PARALLEL" >/dev/null
else
  log "PLONKY3_RS is unset, so only the C++ variants will run"
fi
if [[ "${ZERA_VERIFY_ONLY:-0}" == 1 ]]; then
  printf '### Plonky3 GPU golden checks\n' >>"$LOG"
  CILK_NWORKERS=20 "$CPP_GPU_TEST" >>"$LOG" 2>&1 \
    || die "Plonky3 GPU golden checks failed, see $LOG"
  grep -Fxq 'GPU LDE GOLDEN OK' "$LOG" || die "missing GPU golden result, see $LOG"
  log "Plonky3 verification passed, see $LOG"
  exit 0
fi

measure() {
  local implementation=$1 workers=$2
  shift 2
  log "measure Plonky3 $implementation"
  proof_time "$implementation" 512 benchmark "$@" >/dev/null
  local e hashes time_s median
  local -a samples
  for e in $EXPS; do
    hashes=$((1 << e))
    samples=()
    for _ in 1 2 3; do
      time_s=$(proof_time "$implementation" "$hashes" benchmark "$@")
      samples+=("$time_s")
    done
    median=$(printf '%s\n' "${samples[@]}" | sort -g | sed -n '2p')
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
      "$e" "$hashes" "$implementation" "$workers" "${samples[@]}" "$median" | tee -a "$output_tmp"
  done
}

output_tmp=$(mktemp "$RESULTS/.fig_end2end_plonky3.csv.XXXXXX")
printf 'log_num_hashes,num_hashes,implementation,workers,run_1_seconds,run_2_seconds,run_3_seconds,median_seconds\n' >"$output_tmp"
CILK_NWORKERS=1 measure cpp_serial 1 "$CPP_CPU"
CILK_NWORKERS=20 measure cpp_parallel 20 "$CPP_CPU"
CILK_NWORKERS=20 measure cpp_gpu 20 "$CPP_GPU"
if [[ -n "${PLONKY3_RS:-}" ]]; then
  RUST_LOG=error RAYON_NUM_THREADS=1 measure rust_serial 1 "$RUST_SERIAL"
  RUST_LOG=error RAYON_NUM_THREADS=20 measure rust_parallel 20 "$RUST_PARALLEL"
fi
mv -- "$output_tmp" "$OUT"
log "wrote $OUT"
