#!/usr/bin/env bash
# Clone every pinned dependency from third_party/versions.lock into $ZERA_DEPS,
# check out the recorded commit, and apply the local modifications in patches/.
# Usage: scripts/fetch_third_party.sh [name ...]      (default: all)
# Not needed on nezha, where env.nezha.sh points at the existing checkouts.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; source "$ZERA_ROOT/scripts/common.sh"
mkdir -p "$ZERA_DEPS" "$THIRD_PARTY"

# lock name -> checkout directory
dest() {
  case "$1" in
    kitsune-cma) echo "$ZERA_DEPS/kitsune" ;;
    kitsune-ntt) echo "$ZERA_DEPS/kitsune-ntt" ;;
    opencilk)    echo "$ZERA_DEPS/opencilk-project" ;;
    icicle|icicle-snark) echo "$ZERA_DEPS/$1" ;;
    *)           echo "$THIRD_PARTY/$1" ;;
  esac
}

want=("$@")
grep -vE '^\s*(#|$)' "$ZERA_ROOT/third_party/versions.lock" | while read -r name url commit; do
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " == *" $name "* ]]; then continue; fi
  d=$(dest "$name")
  if [ ! -d "$d/.git" ]; then
    log "clone $name -> $d"
    git clone --filter=blob:none "$url" "$d"
  fi
  git -C "$d" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$d" checkout -q "$commit"
  p="$ZERA_ROOT/patches/$name.patch"
  [ "$name" = kitsune-cma ] && p="$ZERA_ROOT/patches/kitsune-cma-naive-atomics.patch"
  if [ -f "$p" ]; then
    if git -C "$d" apply --check "$p" 2>/dev/null; then git -C "$d" apply "$p"; log "  applied $(basename "$p")"
    else log "  $(basename "$p") already applied or does not apply cleanly"; fi
  fi
  if [ -d "$ZERA_ROOT/patches/$name-files" ]; then
    cp -r "$ZERA_ROOT/patches/$name-files/." "$d/"; log "  added harness files from patches/$name-files"
  fi
  git -C "$d" -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive -q 2>/dev/null || true
done

# cpp-msm test inputs (Git LFS, ~1 GB) for the twisted-Edwards CPU MSM.
if [ ${#want[@]} -eq 0 ] || [[ " ${want[*]} " == *" cpp-msm-inputs "* ]]; then
  if [ ! -d "$ZERA_DEPS/cpp-msm-inputs/test-data" ]; then
    log "fetch cpp-msm inputs (git lfs)"
    git clone https://github.com/ma-chengyuan/cpp-msm.git "$ZERA_DEPS/cpp-msm-lfs"
    git -C "$ZERA_DEPS/cpp-msm-lfs" lfs pull
    ln -sfn "$ZERA_DEPS/cpp-msm-lfs/inputs" "$ZERA_DEPS/cpp-msm-inputs"
  fi
fi
log "done"
