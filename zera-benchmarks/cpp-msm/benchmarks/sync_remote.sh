#!/bin/bash
set -euo pipefail

remote_benchmarks="${1:?Usage: sync_remote.sh <host:path-to-benchmarks>}"
remote_benchmarks="${remote_benchmarks%/}"
benchmarks="$(cd "$(dirname "$0")" && pwd)"

rsync -auv --delete --exclude='__pycache__/' --exclude='plots/' --exclude='data/' --exclude='traces/' \
    -- "$benchmarks/" "$remote_benchmarks/"
rsync -auv -- "$remote_benchmarks/data/" "$benchmarks/data/"
