# Shared runner for correctness-only NTT checks.
verify_ntt() {
  local bin=$1 size=$2 batch=$3 marker=$4 launch=$5 log_file=$6
  KITRT_VERBOSE=1 ZERA_VERIFY_ONLY=1 "$bin" "$size" "$batch" >"$log_file" 2>&1 ||
    die "NTT verification failed for $bin. See $log_file"
  grep -Fq "$marker" "$log_file" || die "Missing NTT verification result for $bin. See $log_file"
  if [[ -n "$launch" ]]; then
    grep -Eq "^kitcuda: (nested )?kernel '[^']*$launch[^']*' launch parameters:$" "$log_file" ||
      die "Missing NTT kernel launch for $bin. See $log_file"
  fi
  log "verified $(basename "$bin") at size 2^$size, batch $batch"
}
