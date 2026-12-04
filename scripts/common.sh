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

build_shockwave() {
  local build=$1
  shift
  local source="$ZERA_ROOT/src/shockwave"
  log "configure and build $build/cu-zksnark"
  (cd "$source" && cmake "$@" -B "$build" -DCMAKE_CXX_COMPILER="$ZERA_PREFIX/bin/clang++") \
    >"$build/configure.log" 2>&1 || die "Shockwave configure failed: $build/configure.log"
  cmake --build "$build" --target cu-zksnark --parallel "${JOBS:-4}" \
    >"$build/build.log" 2>&1 || die "Shockwave build failed: $build/build.log"
}

# Read a baseline value from the paper data when a live run is unavailable.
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
# ICICLE can fall back to CPU after reporting a CUDA backend or licence error.
# On those diagnostics, experiments use and label the paper's recorded value.
ICICLE_UNAVAILABLE_RE='LICENSE_CHECK_ERROR|License checkout failed|Failed to checkout license|License health check failed|CUDA license/device unavailable|CUDA not available|Failed to load backend from any known directory'

icicle_build() {
  local out=$1 src=$2 curve=${3:-bn254} lib="$ICICLE_ROOT/build"
  [[ $curve == bn254 ]] || lib="$ICICLE_ROOT/build_$curve"
  "${CXX:-clang++}" -O2 -std=c++17 -I"$ZERA_INC" -I"$ICICLE_ROOT/icicle/include" "$src" -o "$out" \
    -L"$lib" -licicle_device -licicle_hash "-licicle_field_$curve" "-licicle_curve_$curve" "-Wl,-rpath,$lib"
}

icicle_try() {  # Exit 3 identifies an explicitly unavailable ICICLE CUDA backend.
  local out rc=0
  [[ -x "$1" ]] || { log "missing ICICLE binary: $1"; return 2; }
  out=$("$@" 2>&1) || rc=$?
  printf '### icicle: %s\n%s\n' "$*" "$out" >>"$RESULTS/icicle_runs.log"
  if grep -qE "$ICICLE_UNAVAILABLE_RE" <<<"$out"; then
    printf '%s\n' 'ICICLE CUDA backend unavailable. See icicle_runs.log for the diagnostic; the annotated comparison uses the paper value.' >"$RESULTS/icicle_license.txt"
    log "ICICLE CUDA unavailable; see $RESULTS/icicle_runs.log"
    return 3
  fi
  printf '%s\n' "$out"
  (( rc == 3 )) && return 1  # Preserve the reserved status for known fallback only.
  return "$rc"
}
