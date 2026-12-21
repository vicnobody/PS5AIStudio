#!/bin/zsh
set -euo pipefail

# One-Command Setup for PS5 AI Studio (New User Bootstrap)
# Installs Homebrew deps, builds libchiaki, downloads all CoreML + MLX AI models,
# compiles Release binary, packages dist/PS5 AI Studio.app, and runs diagnostics.
#
# Usage:
#   ./scripts/setup.sh                 # Full setup (all models + Release build)
#   ./scripts/setup.sh --coreml-only   # CoreML models only (skip ~500MB MLX VLM)
#   ./scripts/setup.sh --skip-models   # Build app only (no model downloads)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODE="${1:-full}"

echo "============================================================================"
echo "  PS5 AI Studio — One-Command Setup (Apple Silicon)"
echo "============================================================================"

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "⚠️  Warning: Non-Apple-Silicon architecture detected ($(uname -m)). ANE/MLX acceleration requires Apple Silicon."
fi

if ! xcode-select -p >/dev/null 2>&1; then
  echo "❌ Xcode Command Line Tools not installed. Run: xcode-select --install"
  exit 1
fi

echo ""
echo "[1/5] Preparing libchiaki vendor dependencies..."
"$SCRIPT_DIR/build_chiaki_vendor.sh"

echo ""
echo "[2/5] Checking .env configuration..."
if [[ ! -f "$PROJECT_DIR/.env" && -f "$PROJECT_DIR/.env.example" ]]; then
  cp "$PROJECT_DIR/.env.example" "$PROJECT_DIR/.env"
  echo "📝 Created .env from .env.example — remember to set GEMINI_API_KEY in .env for Cloud Gemini."
else
  echo "✅ .env already exists"
fi

echo ""
echo "[3/5] Installing AI models (mode: $MODE)..."
case "$MODE" in
  --skip-models)
    echo "⏭️  Skipping model installation (--skip-models)"
    ;;
  --coreml-only)
    "$SCRIPT_DIR/install_models.sh" coreml
    ;;
  *)
    "$SCRIPT_DIR/install_models.sh" all
    ;;
esac

echo ""
echo "[4/5] Building Release binary & packaging PS5 AI Studio.app..."
(
  cd "$PROJECT_DIR"
  swift build -c release --disable-sandbox
)
"$SCRIPT_DIR/deploy_app.sh"

echo ""
echo "[5/5] Running environment & model diagnostics..."
"$SCRIPT_DIR/doctor.sh"

echo ""
echo "============================================================================"
echo "🎉 Setup Complete!"
echo "   Launch App : open \"$PROJECT_DIR/dist/PS5 AI Studio.app\""
echo "   Web UI     : http://127.0.0.1:8766"
echo "   Diagnostics: ./scripts/doctor.sh"
echo "============================================================================"
