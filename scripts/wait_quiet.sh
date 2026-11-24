#!/bin/bash
# wait until the GPU has no compute processes AND 1-min load < $2 (default 2), for $1 s (default 120)
need=${1:-120}; maxload=${2:-2}; quiet=0
while [ $quiet -lt $need ]; do
  l=$(cut -d" " -f1 /proc/loadavg)
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && awk -v l="$l" -v m="$maxload" "BEGIN{exit !(l<m)}"; then quiet=$((quiet+5)); else quiet=0; fi
  sleep 5
done
