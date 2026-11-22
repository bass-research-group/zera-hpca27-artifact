#!/usr/bin/env bash
# Fetch the ZPrize BLS12-377 twisted-Edwards MSM test vectors (2^16..2^21
# points, scalars and expected outputs; about 2 GB) used by the Table IX
# Yrrid/Zera CPU columns. They live in Git LFS in ma-chengyuan/cpp-msm.
#
#   scripts/fetch_msm_inputs.sh                 # clone + git lfs pull
#   scripts/fetch_msm_inputs.sh /path/to/cpp-msm  # copy from an existing checkout
#
# Then set CPP_MSM_INPUTS=$PWD/inputs/cpp-msm/test-data in harness/env.sh.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/inputs/cpp-msm"
repo=${CPP_MSM_REPO:-git@github.com:ma-chengyuan/cpp-msm.git}
sizes=${SIZES:-"18 19 20"}
mkdir -p "$dest"
if [ $# -ge 1 ]; then
  src="$1/inputs/test-data"
  for d in points scalars outputs; do mkdir -p "$dest/test-data/$d"; done
  for k in $sizes; do
    cp -v "$src"/points/$k-power-points.{txt,bin} "$dest/test-data/points/"
    cp -v "$src"/scalars/$k-power-scalars.* "$dest/test-data/scalars/"
    cp -v "$src"/outputs/$k-power-output.txt "$dest/test-data/outputs/"
  done
else
  command -v git-lfs >/dev/null || { echo "git-lfs is required" >&2; exit 1; }
  [ -d "$dest/repo/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone "$repo" "$dest/repo"
  include=$(for k in $sizes; do printf 'inputs/test-data/*/%s-power-*,' "$k"; done)
  git -C "$dest/repo" lfs pull --include "${include%,}"
  ln -sfn repo/inputs/test-data "$dest/test-data"
fi
echo "CPP_MSM_INPUTS=$dest/test-data"
