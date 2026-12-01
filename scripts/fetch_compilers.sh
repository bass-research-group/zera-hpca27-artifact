#!/usr/bin/env bash
# Fetch the pinned native Zera source by default, or select legacy toolchains.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$ZERA_ROOT/scripts/common.sh"

usage() {
  echo "Usage: $0 [kitsune-native|kitsune-cma|kitsune-ntt|opencilk|legacy|all ...]"
}

fetch_compiler() {
  local name=$1 dest=$2 url commit patch
  read -r url commit < <(awk -v name="$name" '$1 == name && $2 == "compiler" { print $3, $4 }' \
    "$ZERA_ROOT/third_party/versions.lock") || die "No compiler pin for $name"

  if [[ ! -e "$dest/.git" ]]; then
    log "fetch $name -> $dest"
    if [[ "$name" == kitsune-native ]]; then
      git init -q "$dest"
      git -C "$dest" remote add origin "$url"
    else
      git clone --filter=blob:none --no-checkout "$url" "$dest"
    fi
  fi
  if ! git -C "$dest" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$dest" fetch -q --depth=1 "$url" "$commit"
  fi
  git -C "$dest" switch -q --detach "$commit"
  log "$name @ $commit -> $dest"

  if [[ "$name" == kitsune-cma ]]; then
    patch="$ZERA_ROOT/patches/kitsune-cma-naive-atomics.patch"
    if ! git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
      git -C "$dest" apply "$patch"
      log "applied $(basename "$patch")"
    fi
  fi
}

fetch_legacy() {
  fetch_compiler kitsune-cma "$ZERA_DEPS/kitsune"
  fetch_compiler kitsune-ntt "$ZERA_DEPS/kitsune-ntt"
  fetch_compiler opencilk "$ZERA_DEPS/opencilk-project"
}

if (($# == 0)); then
  set -- kitsune-native
fi
mkdir -p "$ZERA_DEPS"
for target in "$@"; do
  case "$target" in
    kitsune-native) fetch_compiler kitsune-native "$ZERA_COMPILER_SOURCE" ;;
    kitsune-cma)    fetch_compiler kitsune-cma "$ZERA_DEPS/kitsune" ;;
    kitsune-ntt)    fetch_compiler kitsune-ntt "$ZERA_DEPS/kitsune-ntt" ;;
    opencilk)       fetch_compiler opencilk "$ZERA_DEPS/opencilk-project" ;;
    legacy)         fetch_legacy ;;
    all)            fetch_compiler kitsune-native "$ZERA_COMPILER_SOURCE"; fetch_legacy ;;
    -h|--help)      usage; exit 0 ;;
    *)              usage >&2; die "Unknown compiler target: $target" ;;
  esac
done
