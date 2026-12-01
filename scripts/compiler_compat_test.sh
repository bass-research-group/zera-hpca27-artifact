#!/usr/bin/env bash
# Historical comparison. For the native artifact, use verify_workloads.sh.
# Build and run the non-NTT Zera kernels with both Kitsune builds, to check
# whether a single compiler (kitsune_mario) can build everything.
# Usage: scripts/compiler_compat_test.sh [target ...]
set -uo pipefail
source "$(dirname "$0")/../env.sh"
K="$ZERA_ROOT/src/kernels"
OUTROOT="$ZERA_ROOT/build/compiler_compat"
ICI="-I$ZERA_INC -I$ICICLE_ROOT/icicle/include -L$ICICLE_ROOT/build -licicle_device -licicle_hash -Wl,-rpath,$ICICLE_ROOT/build"

# name | dir | source | extra libs | run args
TARGETS=(
  "merkle|merkle|zera_merkle.cpp|-licicle_curve_bn254|"
  "merkle_paper|merkle|zera_merkle_paper.cpp|-licicle_field_bn254 -licicle_curve_bn254|"
  "msm|msm|zera_msm.cpp|-licicle_field_bls12_377 -licicle_curve_bls12_377|"
  "sumcheck|sumcheck|zera_sumcheck.cpp|-licicle_field_bn254 -licicle_curve_bn254|"
  "sumcheck_cubic|sumcheck|zera_sumcheck_cubic.cpp|-licicle_field_bn254 -licicle_curve_bn254|"
  "sumcheck_ablation|sumcheck|sumcheck_ablation.cpp|-licicle_field_bn254 -licicle_curve_bn254|"
)
SEL=("$@")

export OPENCILK_PATH="${OPENCILK_PATH:-$ZERA_DEPS/opencilk-project/build}"
for cc in "cma:${ZERA_CC_ROOT:-$ZERA_DEPS/kitsune/build}" "mario:${ZERA_NTT_CC_ROOT:-$ZERA_DEPS/kitsune-ntt/build}"; do
  name=${cc%%:*}; export KITSUNE_PATH=${cc#*:}
  OCD=$KITSUNE_PATH/lib/clang/19/lib/x86_64-unknown-linux-gnu
  for t in "${TARGETS[@]}"; do
    IFS='|' read -r tn dir src libs args <<<"$t"
    if [ ${#SEL[@]} -gt 0 ] && [[ ! " ${SEL[*]} " == *" $tn "* ]]; then continue; fi
    o="$OUTROOT/$name/$tn"; mkdir -p "$o"; cd "$K/$dir"
    if python3 "$K/ock++.py" -std=c++20 -O2 -o "$o/bin" "$src" $ICI $libs >"$o/build.log" 2>&1; then
      ( export LD_LIBRARY_PATH=$KITSUNE_PATH/lib/clang/19/lib:$OCD:$LD_LIBRARY_PATH
        cd "$o"; timeout 300 ./bin $args >"$o/run.log" 2>&1; echo $? >"$o/rc" )
      printf "%-6s %-18s build=OK   run_rc=%s\n" "$name" "$tn" "$(cat "$o/rc")"
    else
      printf "%-6s %-18s build=FAIL (%s)\n" "$name" "$tn" "$(grep -m1 -iE "error|Assertion|LLVM ERROR" "$o/build.log" | cut -c1-140)"
    fi
  done
done
