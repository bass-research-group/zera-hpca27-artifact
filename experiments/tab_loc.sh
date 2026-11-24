#!/usr/bin/env bash
# Tab. "dev_effort": lines of code of each Shockwave / Orion implementation.
# The paper reports rounded numbers (and hand-recorded effort hours, which
# cannot be reproduced). This script counts what can be counted:
#   - total non-blank, non-comment C++ lines of the prover sources
#   - lines carrying Zera annotations (cilk_for / cilk_gpu_for / cilk_reducer /
#     cilk_scope / tapir attributes / scanner) = the Zera-CPU + Zera-GPU delta
#   - Orion: lines that differ between the original and the Zera-annotated tree
# No GPU needed.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"
OUT="$RESULTS/tab_loc.txt"

sloc() { cat "$@" 2>/dev/null | sed -E 's#//.*##' | grep -cvE '^\s*$'; }
ann='cilk_(gpu_)?for|cilk_reducer|cilk_scope|cilk_spawn|cilk_sync|tapir::|tapir_deferred_sync|scanner<'
{
  echo "== Shockwave (src/shockwave)"
  mapfile -t SW < <(find "$ZERA_ROOT/src/shockwave/src" "$ZERA_ROOT/src/shockwave/include" -name '*.cpp' -o -name '*.h' -o -name '*.hpp')
  mapfile -t CU < <(find "$ZERA_ROOT/src/shockwave/src" "$ZERA_ROOT/src/shockwave/include" -name '*.cu' -o -name '*.cuh')
  echo "  C++ prover SLOC (serial + annotations): $(sloc "${SW[@]}")"
  echo "  lines with Zera annotations:            $(cat "${SW[@]}" | grep -cE "$ann")"
  echo "  hand-written CUDA SLOC (.cu/.cuh):      $(sloc "${CU[@]}")"
  echo
  echo "== Orion (src/orion)"
  echo "  original C++ SLOC:                      $(sloc $(find "$ZERA_ROOT/src/orion/Orion/src" -name '*.cpp' -o -name '*.h'))"
  echo "  lines changed for Zera (diff -u, +/-):  $(diff -ru "$ZERA_ROOT/src/orion/Orion/src" "$ZERA_ROOT/src/orion/zera_orion/src" | grep -cE '^[+-][^+-]')"
  echo "  lines with Zera annotations:            $(cat $(find "$ZERA_ROOT/src/orion/zera_orion/src" -name '*.cpp' -o -name '*.h') | grep -cE "$ann")"
} | tee "$OUT"
log "wrote $OUT (compare with Table dev_effort; effort hours are not reproducible)"
