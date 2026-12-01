#!/usr/bin/env bash
# Fetch the ZPrize BLS12-377 twisted-Edwards MSM vectors used by Table IX.
# The group artifact hosts the original LFS objects for powers 16 through 20.
#
#   scripts/fetch_msm_inputs.sh                 # fetch powers 18, 19 and 20
#   SIZES="16 17" scripts/fetch_msm_inputs.sh   # fetch other available powers
#   scripts/fetch_msm_inputs.sh /path/to/cpp-msm # copy from a hydrated checkout
#
# Pass --dest DIR before the optional checkout to change the output directory.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/inputs/cpp-msm/test-data"

die() {
  printf 'cpp-msm inputs: %s\n' "$*" >&2
  exit 1
}

if [[ ${1:-} == --dest ]]; then
  [[ -n ${2:-} ]] || die "--dest needs an output directory"
  dest=$2
  [[ $dest == /* ]] || dest="$PWD/$dest"
  shift 2
fi
[[ $# -le 1 ]] || die "usage: $0 [--dest DIR] [CPP_MSM_CHECKOUT]"

requested=${SIZES:-"18 19 20"}
read -r -a sizes <<<"${requested//$'\n'/ }"
[[ ${#sizes[@]} -gt 0 ]] || die "set SIZES to one or more powers from 16 to 20"
include=""
for size in "${sizes[@]}"; do
  [[ $size =~ ^(16|17|18|19|20)$ ]] || die "unsupported power '$size' (available: 16 through 20)"
  include+="inputs/test-data/*/$size-power-*,"
done
checksums=$(awk -v sizes="${sizes[*]}" '
  BEGIN {
    split(sizes, requested)
    for (i in requested) wanted[requested[i]] = 1
  }
  { split($2, path, "[/-]"); if (path[2] in wanted) print }
' "$root/scripts/msm_te_inputs.sha256")
[[ -n $checksums ]] || die "missing checksums for the requested powers"

verify() {
  (cd "$1" && sha256sum --check --strict "$2" <<<"$checksums")
}

if [[ -d $dest ]] && verify "$dest" --status 2>/dev/null; then
  printf 'CPP_MSM_INPUTS=%s\n' "$dest"
  exit 0
fi

parent=$(dirname -- "$dest")
mkdir -p -- "$parent"
stage=$(mktemp -d "$parent/.cpp-msm.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
data="$stage/inputs/test-data"

if [[ $# == 1 ]]; then
  source_data="$1/inputs/test-data"
  mkdir -p "$data"/{points,scalars,outputs}
  while read -r _ file; do
    cp --reflink=auto -- "$source_data/$file" "$data/$file"
  done <<<"$checksums"
else
  command -v git-lfs >/dev/null || die "install Git LFS or provide a hydrated cpp-msm checkout"
  read -r repo commit < <(awk '$1 == "cpp-msm-inputs" && $2 == "input" { print $3, $4 }' "$root/third_party/versions.lock") ||
    die "missing cpp-msm-inputs pin in third_party/versions.lock"
  git init -q "$stage"
  git -C "$stage" lfs install --local >/dev/null
  git -C "$stage" remote add origin "${CPP_MSM_REPO:-$repo}"
  git -C "$stage" fetch -q --depth=1 --no-tags origin "$commit"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$stage" checkout -q --detach FETCH_HEAD
  git -C "$stage" lfs pull --include "${include%,}" --exclude "" origin
fi

verify "$data" --quiet
mkdir -p "$dest"/{points,scalars,outputs}
while read -r _ file; do
  mv -fT -- "$data/$file" "$dest/$file"
done <<<"$checksums"
printf 'CPP_MSM_INPUTS=%s\n' "$dest"
