#!/bin/bash

script_dir=$(dirname "$0")
repo_dir=$(realpath "$script_dir/..")

rsync -auv --delete --exclude='__pycache__/' --exclude='plots/' --exclude='data/' --exclude='traces/' \
    "$repo_dir/benchmarks/" alienware:/home/ubuntu/cpp-msm/benchmarks/
rsync -auv alienware:/home/ubuntu/cpp-msm/benchmarks/data/ "$repo_dir/benchmarks/data/" 