# Shared paths for the standalone historical benchmark launchers.
ZERA_BENCHMARK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ZERA_BENCHMARK_DIR/../env.legacy.sh"

KITBUILD="${KITBUILD:-$ZERA_NTT_CC_ROOT}"
ZERA_LEGACY_WRAPPER="${ZERA_LEGACY_WRAPPER:-$SHOCKWAVE_OCK}"
ICICLE_ROOT="${ICICLE_ROOT:-$ZERA_ROOT/baselines/icicle}"
ICICLE_INCLUDE_DIR="${ICICLE_INCLUDE_DIR:-$ICICLE_ROOT/icicle/include}"
ICICLE_LIB_DIR="${ICICLE_LIB_DIR:-$ICICLE_ROOT/build}"
ICICLE_SNARK_ROOT="${ICICLE_SNARK_ROOT:-${THIRD_PARTY:-$ZERA_DEPS/third_party}/icicle-snark}"
export ICICLE_BACKEND_INSTALL_DIR="${ICICLE_BACKEND_INSTALL_DIR:-$ICICLE_ROOT/lib/backend}"
