#!/bin/zsh
set -euo pipefail

# PS5 AI Studio Environment, Model & Runtime Doctor (Self-Diagnostics & Debugging)
# Usage:
#   ./scripts/doctor.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PASS=0
WARN=0
FAIL=0

ok()   { echo "  [OK]   $1"; PASS=$((PASS + 1)); }
warn() { echo "  [WARN] $1"; WARN=$((WARN + 1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL + 1)); }

echo "============================================================================"
echo "  PS5 AI Studio — Doctor & Debug Check"
echo "============================================================================"

echo ""
echo "1. System & Toolchain"
ARCH="$(uname -m)"
OS_VER="$(sw_vers -productVersion 2>/dev/null || echo unknown)"
SWIFT_VER="$(swift --version 2>/dev/null | head -n 1 || echo missing)"
[[ "$ARCH" == "arm64" ]] && ok "Apple Silicon ($ARCH), macOS $OS_VER" || warn "Architecture $ARCH (Apple Silicon recommended)"
[[ "$SWIFT_VER" != "missing" ]] && ok "$SWIFT_VER" || fail "Swift toolchain missing (run: xcode-select --install)"

echo ""
echo "2. Homebrew Libraries & libchiaki"
for pkg in openssl@3 json-c miniupnpc libnghttp2 libevent opus; do
  if [[ -d "/opt/homebrew/opt/$pkg/lib" ]]; then
    ok "Homebrew $pkg"
  else
    fail "Missing Homebrew $pkg (run: brew install $pkg)"
  fi
done
if [[ -f "$PROJECT_DIR/vendor/lib/libchiaki_all.a" ]]; then
  ok "vendor/lib/libchiaki_all.a ($(du -h "$PROJECT_DIR/vendor/lib/libchiaki_all.a" | awk '{print $1}'))"
else
  fail "Missing vendor/lib/libchiaki_all.a (run: ./scripts/build_chiaki_vendor.sh)"
fi

echo ""
echo "3. Credentials & Config"
if [[ -f "$PROJECT_DIR/.env" ]] && grep -qE '^GEMINI_API_KEY=.+' "$PROJECT_DIR/.env" && ! grep -q "your-gemini-api-key-here" "$PROJECT_DIR/.env"; then
  ok ".env GEMINI_API_KEY configured"
elif [[ -n "${GEMINI_API_KEY:-}" ]]; then
  ok "Environment GEMINI_API_KEY set"
else
  warn "GEMINI_API_KEY not configured (required for Cloud Gemini; set in .env)"
fi

if [[ -f "$HOME/Library/Preferences/com.chiaki.Chiaki.plist" || -f "$HOME/Library/Application Support/Chiaki/Chiaki.conf" ]]; then
  ok "Chiaki PS5 pairing config found"
else
  warn "No Chiaki PS5 pairing config found (pair your PS5 once using chiaki-ng)"
fi

[[ -f "$PROJECT_DIR/scripts/ps5_web_gateway.py" ]] && ok "scripts/ps5_web_gateway.py present" || fail "Missing scripts/ps5_web_gateway.py"
[[ -f "$PROJECT_DIR/config/bev_tuning.json" ]] && ok "config/bev_tuning.json present" || warn "config/bev_tuning.json missing (defaults will be used)"

echo ""
echo "4. Local AI Models (CoreML ANE/GPU & MLX VLM)"
check_model() {
  local label="$1"
  shift
  for p in "$@"; do
    if [[ -e "$PROJECT_DIR/models/$p" ]]; then
      ok "$label ($p)"
      return 0
    fi
  done
  warn "$label missing (run: ./scripts/install_models.sh all)"
  return 0
}

check_model "DepthAnythingV2 (3D Depth)" "DepthAnythingV2SmallF16.mlmodelc" "DepthAnythingV2SmallF16.mlpackage"
check_model "YOLO Detector (Objects)" "yolo26n.mlmodelc" "yolo11n.mlmodelc" "yolo11n.mlpackage"
check_model "FastViT-T8 (Vehicle Subtype)" "FastViTT8F16.mlmodelc" "FastViTT8F16.mlpackage"
check_model "MobileCLIP-S0 (Semantic Tiles)" "mobileclip_s0_image.mlmodelc" "mobileclip_s0_image.mlpackage"
check_model "MobileCLIP Prompt Embeddings" "mobileclip_s0_gta6_prompts.json"

if [[ -x "$PROJECT_DIR/local_d1/.venv/bin/python" && -f "$PROJECT_DIR/local_d1/installed_model.json" ]]; then
  ok "Local MLX VLM installed ($(python3 -c "import json; print(json.load(open('$PROJECT_DIR/local_d1/installed_model.json')).get('model_id','unknown'))" 2>/dev/null || echo installed))"
else
  warn "Local MLX VLM not installed (optional; run: ./scripts/install_models.sh jev)"
fi

echo ""
echo "5. App Bundle & Live Health"
if [[ -x "$PROJECT_DIR/dist/PS5 AI Studio.app/Contents/MacOS/PS5GeminiAgent" ]]; then
  ok "dist/PS5 AI Studio.app built & ready"
else
  warn "dist/PS5 AI Studio.app not built yet (run: swift build -c release --disable-sandbox && ./scripts/deploy_app.sh)"
fi

if curl -sf --max-time 2 http://127.0.0.1:8766/api/status >/dev/null 2>&1; then
  ok "Live Web Server reachable at http://127.0.0.1:8766"
  SELFTEST_SUMMARY="$(curl -sf --max-time 5 http://127.0.0.1:8766/api/perception_selftest | python3 -c "import sys,json; d=json.load(sys.stdin); p=sum(1 for v in d.values() if isinstance(v,dict) and v.get('passed')); print(f'{p}/{len(d)} passed')" 2>/dev/null || echo 'error')"
  ok "Live /api/perception_selftest: $SELFTEST_SUMMARY"
else
  warn "PS5 AI Studio app is not currently running (start with: open \"$PROJECT_DIR/dist/PS5 AI Studio.app\")"
fi

LATEST_CRASH="$(ls -t "$HOME/Library/Logs/DiagnosticReports"/PS5GeminiAgent-*.ips 2>/dev/null | head -n 1 || true)"
if [[ -n "$LATEST_CRASH" ]]; then
  warn "Latest macOS crash report on disk: $LATEST_CRASH"
else
  ok "No PS5GeminiAgent crash reports in ~/Library/Logs/DiagnosticReports"
fi

echo ""
echo "============================================================================"
echo "  Summary: $PASS OK | $WARN WARN | $FAIL FAIL"
echo "============================================================================"
if [[ "$FAIL" -gt 0 ]]; then
  echo "❌ Fix the FAIL items above (or run ./scripts/setup.sh)."
  exit 1
fi
exit 0
