# Shared helpers for the table scripts. Source after setting TABLE and SIZES
# (the log2 input sizes the paper's table reports).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARNESS="$ROOT/harness"
if [ -f "$HARNESS/env.sh" ]; then source "$HARNESS/env.sh"; else source "$HARNESS/env.example.sh"; fi
export PATH="$CUDA_HOME/bin:$PATH"
export ZERA_PREFIX="${ZERA_PREFIX:-${ZERA_DEPS:-$ROOT/deps}/zera}"
ZERA_CXX="$ZERA_PREFIX/bin/clang++"

RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)-$(hostname -s)}
OUT="$ROOT/results/$RUN_ID/$TABLE"
WORK="$ROOT/work/$TABLE"
mkdir -p "$OUT" "$WORK"
ROWS="$OUT/rows.csv"
[ -f "$ROWS" ] || echo "table,column,log_n,ms,status,source" > "$ROWS"

# Which columns to run: all by default, or a comma-separated list in COLUMNS.
want() { [ -z "${COLUMNS:-}" ] || [[ ",$COLUMNS," == *",$1,"* ]]; }
COMMA_SIZES=$(echo $SIZES | tr ' ' ,)

say() { echo "[$TABLE] $*" >&2; }

# row COLUMN LOG_N MS SOURCE
row() { echo "$TABLE,$1,$2,$3,ok,\"${4//\"/\'}\"" >> "$ROWS"; }

# missing COLUMN REASON: a column whose source code or run setup was not found.
missing() {
  want "$1" || return 0
  say "MISSING $1: $2"
  echo "$TABLE,$1,,,missing,\"$2\"" >> "$ROWS"
}

# skipped COLUMN REASON: a column left out of this run on purpose.
skipped() {
  want "$1" || return 0
  say "SKIPPED $1: $2"
  echo "$TABLE,$1,,,skipped,\"$2\"" >> "$ROWS"
}

# icicle_column NAME FUNCTION: ICICLE baseline columns need ICICLE's CUDA
# backend (distributed separately by Ingonyama); run them only with WITH_ICICLE=1.
icicle_column() {
  if [ "${WITH_ICICLE:-0}" = 1 ]; then column "$1" "$2"
  else skipped "$1" "ICICLE baseline; set WITH_ICICLE=1 with the ICICLE CUDA backend installed"; fi
}

# failed COLUMN LOG: a column whose build or run failed; keep going.
failed() {
  say "FAILED $1 (see $2)"
  echo "$TABLE,$1,,,failed,\"$2\"" >> "$ROWS"
}

# column NAME FUNCTION: run FUNCTION for column NAME, logging to $OUT/NAME.log.
column() {
  local name=$1 fn=$2
  want "$name" || return 0
  say "running $name"
  # Run in a subshell with errexit on (it is ignored inside "if !").
  set +e
  ( set -e; "$fn" ) > "$OUT/$name.log" 2>&1
  local rc=$?
  set -e
  [ $rc -eq 0 ] || failed "$name" "$OUT/$name.log"
}

# record COLUMN SOURCE: read "log_n ms ..." lines on stdin; keep sizes in SIZES.
record() {
  local k ms rest n=0
  while read -r k ms rest; do
    [[ " $SIZES " == *" $k "* ]] || continue
    row "$1" "$k" "$ms" "$2"; n=$((n + 1))
  done
  [ $n -gt 0 ] || { echo "no results for $1" >&2; return 1; }
}

# extract MODE FILE ARGS...: see extract.py.
extract() { python3 "$HARNESS/extract.py" "$@"; }

# Fail early with a clear message when a prerequisite is absent.
need() { [ -e "$1" ] || { echo "missing prerequisite: $1 ($2)" >&2; return 1; }; }

# criterion DIR ID_PATTERN: print "log_n ms" for criterion benchmark ids
# matching ID_PATTERN (with {k} for log2 size), using the slope estimate when
# present (Criterion's headline number), else the mean.
criterion() {
  python3 "$HARNESS/criterion_estimate.py" "$1" "$2"
}
