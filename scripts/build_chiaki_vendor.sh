#!/bin/zsh
set -euo pipefail

# Build libchiaki static library (vendor/lib/libchiaki_all.a) for PS5 AI Studio on macOS Apple Silicon.
# Usage:
#   ./scripts/build_chiaki_vendor.sh          # skip if already built
#   ./scripts/build_chiaki_vendor.sh --force  # force clean rebuild

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENDOR_DIR="$PROJECT_DIR/vendor"
CHIAKI_SRC="$VENDOR_DIR/chiaki-ng"
CHIAKI_BUILD="$VENDOR_DIR/chiaki-build"
CHIAKI_LIB="$VENDOR_DIR/lib/libchiaki_all.a"
CHIAKI_COMMIT="43728af2e639fecb8a7af1cd68c29820a40de973"

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
  FORCE=1
fi

if [[ -f "$CHIAKI_LIB" && -d "$CHIAKI_SRC/lib/include" && -d "$CHIAKI_BUILD/lib/include" && "$FORCE" -eq 0 ]]; then
  echo "✅ libchiaki already built at $CHIAKI_LIB (pass --force to rebuild)"
  exit 0
fi

echo "━━━ [1/4] Checking Homebrew dependencies ━━━"
if ! command -v brew >/dev/null 2>&1; then
  echo "❌ Homebrew not found. Install it from https://brew.sh first."
  exit 1
fi

BREW_PKGS=(cmake openssl@3 json-c miniupnpc libnghttp2 libevent opus python3)
MISSING_PKGS=()
for pkg in "${BREW_PKGS[@]}"; do
  if ! brew list "$pkg" >/dev/null 2>&1; then
    MISSING_PKGS+=("$pkg")
  fi
done
if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
  echo "📦 Installing missing Homebrew packages: ${MISSING_PKGS[*]}"
  brew install "${MISSING_PKGS[@]}"
else
  echo "✅ All Homebrew dependencies installed"
fi

echo "━━━ [2/4] Fetching chiaki-ng source ($CHIAKI_COMMIT) ━━━"
mkdir -p "$VENDOR_DIR/lib"
if [[ ! -d "$CHIAKI_SRC/.git" ]]; then
  git clone --recursive https://github.com/streetpea/chiaki-ng.git "$CHIAKI_SRC"
fi
(
  cd "$CHIAKI_SRC"
  git fetch --all --tags --quiet || true
  git checkout "$CHIAKI_COMMIT"
  git submodule update --init --recursive
)

echo "━━━ [3/4] Setting up nanopb Python venv & building libchiaki via CMake ━━━"
PB_VENV="$VENDOR_DIR/.pb-venv"
PB_PYTHON="python3"
if [[ -x "/opt/homebrew/bin/python3" ]]; then
  PB_PYTHON="/opt/homebrew/bin/python3"
fi
if [[ ! -x "$PB_VENV/bin/python" ]]; then
  "$PB_PYTHON" -m venv "$PB_VENV"
fi
if ! "$PB_VENV/bin/python" -c "import google.protobuf" >/dev/null 2>&1; then
  "$PB_VENV/bin/pip" install --quiet protobuf
fi

if [[ "$FORCE" -eq 1 && -d "$CHIAKI_BUILD" ]]; then
  rm -rf "$CHIAKI_BUILD"
fi

OPENSSL_ROOT="$(brew --prefix openssl@3)"
PKG_CONFIG_PATH_EXTRA="$(brew --prefix openssl@3)/lib/pkgconfig:$(brew --prefix json-c)/lib/pkgconfig:$(brew --prefix miniupnpc)/lib/pkgconfig:$(brew --prefix libnghttp2)/lib/pkgconfig:$(brew --prefix libevent)/lib/pkgconfig:$(brew --prefix opus)/lib/pkgconfig"

PKG_CONFIG_PATH="${PKG_CONFIG_PATH_EXTRA}:${PKG_CONFIG_PATH:-}" \
cmake -S "$CHIAKI_SRC" -B "$CHIAKI_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENSSL_ROOT_DIR="$OPENSSL_ROOT" \
  -DPYTHON_EXECUTABLE="$PB_VENV/bin/python" \
  -DPython_EXECUTABLE="$PB_VENV/bin/python" \
  -DPython3_EXECUTABLE="$PB_VENV/bin/python" \
  -DCHIAKI_ENABLE_GUI=OFF \
  -DCHIAKI_ENABLE_CLI=OFF \
  -DCHIAKI_ENABLE_TESTS=OFF \
  -DCHIAKI_ENABLE_FFMPEG_DECODER=OFF \
  -DCHIAKI_ENABLE_ANDROID=OFF \
  -DCHIAKI_ENABLE_BOREALIS=OFF \
  -DCHIAKI_ENABLE_SETSU=OFF \
  -DCHIAKI_ENABLE_SPEEX=OFF \
  -DCHIAKI_ENABLE_STEAMDECK_NATIVE=OFF \
  -DCHIAKI_ENABLE_STEAM_SHORTCUT=OFF

CPU_COUNT="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
cmake --build "$CHIAKI_BUILD" --parallel "$CPU_COUNT"

echo "━━━ [4/4] Packaging static archive -> $CHIAKI_LIB ━━━"
STATIC_LIBS=($(find "$CHIAKI_BUILD" -name "*.a" | sort))
if [[ ${#STATIC_LIBS[@]} -eq 0 ]]; then
  echo "❌ No static libraries (.a) produced in $CHIAKI_BUILD"
  exit 1
fi
echo "Merging ${#STATIC_LIBS[@]} static archives:"
printf '  - %s\n' "${STATIC_LIBS[@]}"
libtool -static -o "$CHIAKI_LIB" "${STATIC_LIBS[@]}"
echo "✅ Built $CHIAKI_LIB ($(du -h "$CHIAKI_LIB" | awk '{print $1}'))"
