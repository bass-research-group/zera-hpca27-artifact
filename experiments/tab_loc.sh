#!/usr/bin/env bash
# Optional source inventory for the Shockwave and Orion trees.
# Counts nonblank lines after removing line comments, annotation matches,
# and line differences between the two archived Orion source trees.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"
OUT="$RESULTS/tab_loc.txt"

sloc() { cat "$@" 2>/dev/null | sed -E 's#//.*##' | grep -cvE '^\s*$'; }
ann='parallel_for|par_reducer|zera::|cilk_(gpu_)?for|cilk_reducer|cilk_scope|cilk_spawn|cilk_sync|tapir::|tapir_deferred_sync|scanner<'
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
log "wrote $OUT (source inventory)"
