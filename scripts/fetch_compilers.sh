#!/usr/bin/env bash
# Clone the Zera compiler sources pinned in third_party/versions.lock (kind
# "compiler") into $ZERA_DEPS and apply the local patch to the CMA Kitsune.
# Then build them with scripts/build_compilers.sh.
# Usage: scripts/fetch_compilers.sh [kitsune-cma|kitsune-ntt|opencilk ...]   (default: all)
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"
mkdir -p "$ZERA_DEPS"

dest() {
  case "$1" in
    kitsune-cma) echo "$ZERA_DEPS/kitsune" ;;
    kitsune-ntt) echo "$ZERA_DEPS/kitsune-ntt" ;;
    opencilk)    echo "$ZERA_DEPS/opencilk-project" ;;
  esac
}

want=("$@")
grep -vE '^\s*(#|$)' "$ZERA_ROOT/third_party/versions.lock" | while read -r name kind url commit; do
  [ "$kind" = compiler ] || continue
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " == *" $name "* ]]; then continue; fi
  d=$(dest "$name")
  if [ ! -d "$d/.git" ]; then
    log "clone $name -> $d"
    git clone --filter=blob:none "$url" "$d"
  fi
  git -C "$d" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$d" checkout -q "$commit"
  if [ "$name" = kitsune-cma ]; then
    p="$ZERA_ROOT/patches/kitsune-cma-naive-atomics.patch"
    if git -C "$d" apply --check "$p" 2>/dev/null; then git -C "$d" apply "$p"; log "  applied $(basename "$p")"
    else log "  $(basename "$p") already applied or does not apply cleanly"; fi
  fi
done
log "done"
