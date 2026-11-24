# Shared helpers for experiments/*.sh. Source after env.sh.

log() { echo "[$(date +%H:%M:%S)] $*" >&2; }
die() { echo "ERROR: $*" >&2; exit 1; }

# Warn when other processes are on the GPU: timings are only meaningful on an
# otherwise idle GPU. Set ZERA_IGNORE_GPU_BUSY=1 to continue silently.
gpu_check() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
  local others
  others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v "^$$," || true)
  if [ -n "$others" ] && [ -z "${ZERA_IGNORE_GPU_BUSY:-}" ]; then
    echo "WARNING: other processes are using the GPU; timings will be inflated:" >&2
    echo "$others" | sed 's/^/    /' >&2
    echo "  (set ZERA_IGNORE_GPU_BUSY=1 to silence)" >&2
  fi
}

# Pick a value depending on quick/full mode: pick <quick> <full>
pick() { if [ "$ZERA_QUICK" = 1 ]; then echo "$1"; else echo "$2"; fi; }

# Build directory for an experiment (outside the source tree).
build_dir() { local d="$ZERA_ROOT/build/$1"; mkdir -p "$d"; echo "$d"; }

# Copy a value column from the paper's recorded results for baselines that can
# no longer be re-run (ICICLE: license server unavailable).
# expected_col <csv> <key_col_value> <col_name>
expected_col() {
  "$ZERA_PY" - "$@" <<'PY'
import csv, sys
path, key, col = sys.argv[1:4]
for r in csv.DictReader(open(path)):
    if list(r.values())[0] == key:
        print(r.get(col, "NA")); break
else:
    print("NA")
PY
}

# --- ICICLE ------------------------------------------------------------------
# ICICLE's CUDA backend needs a licence from Ingonyama's licence server
# (5053@license.icicle.ingonyama.com), which is no longer reachable/supported.
# Without it ICICLE prints a licence error and SILENTLY FALLS BACK TO THE CPU,
# so its timings would be wrong. Every ICICLE run goes through icicle_try,
# which detects the licence failure; experiments then use the paper's
# recorded value (marked * in the comparison and LaTeX tables).
ICICLE_LICENSE_RE='LICENSE_CHECK_ERROR|License checkout failed|Failed to checkout license|License health check failed'
ICICLE_LIBS_BN254="-L$ICICLE_ROOT/build -licicle_device -licicle_hash -licicle_field_bn254 -licicle_curve_bn254 -Wl,-rpath,$ICICLE_ROOT/build"

icicle_build() {  # icicle_build <out> <src> : build an ICICLE (BN254) harness with clang++
  clang++ -O2 -std=c++17 -I"$ZERA_INC" -I"$ICICLE_ROOT/icicle/include" "$2" -o "$1" $ICICLE_LIBS_BN254 \
    || log "  ICICLE harness $2 failed to build"
}

icicle_license_note() {
  local f="$RESULTS/icicle_license.txt"
  if [ ! -s "$f" ]; then
    cat > "$f" <<'EOF'
ICICLE could not be re-run: its CUDA backend requires a licence from Ingonyama's
licence server (5053@license.icicle.ingonyama.com), and that licence is no longer
supported/available (error: LICENSE_CHECK_ERROR / "License checkout failed").
Without it ICICLE falls back to the CPU, so its timings are not valid.
All ICICLE values in the results are the numbers recorded for the paper (marked *).
EOF
  fi
  log "ICICLE: licence no longer supported (LICENSE_CHECK_ERROR); using the recorded value"
}

icicle_try() {  # icicle_try <cmd...> : run an ICICLE benchmark; prints its output, returns 3 on licence failure
  local out rc
  [ -x "$1" ] || { log "ICICLE binary $1 not built"; return 2; }
  out=$("$@" 2>&1); rc=$?
  echo "### icicle: $*" >> "$RESULTS/icicle_runs.log"; echo "$out" >> "$RESULTS/icicle_runs.log"
  if grep -qE "$ICICLE_LICENSE_RE" <<<"$out"; then icicle_license_note; return 3; fi
  printf '%s\n' "$out"; return $rc
}
