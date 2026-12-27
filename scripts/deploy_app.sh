#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_BUNDLE="${1:-$PROJECT_DIR/dist/PS5 AI Studio.app}"
RELEASE_BIN="$PROJECT_DIR/.build/arm64-apple-macosx/release/PS5GeminiAgent"
DEBUG_BIN="$PROJECT_DIR/.build/arm64-apple-macosx/debug/PS5GeminiAgent"
if [[ -x "$RELEASE_BIN" && -x "$DEBUG_BIN" ]]; then
  if [[ "$RELEASE_BIN" -nt "$DEBUG_BIN" ]]; then
    BIN_PATH="$RELEASE_BIN"
  else
    BIN_PATH="$DEBUG_BIN"
  fi
elif [[ -x "$RELEASE_BIN" ]]; then
  BIN_PATH="$RELEASE_BIN"
else
  BIN_PATH="$DEBUG_BIN"
fi
echo "📦 Using binary: $BIN_PATH"

if [[ ! -x "$BIN_PATH" ]]; then
  echo "❌ Binary not found at $BIN_PATH. Run: swift build --disable-sandbox"
  exit 1
fi

mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

rm -f "$APP_BUNDLE/Contents/MacOS/PS5AIStudioLauncher" "$APP_BUNDLE/Contents/MacOS/PS5GeminiAgent"
find "$APP_BUNDLE/Contents/MacOS" -maxdepth 1 -name '*.cstemp' -delete
cp "$BIN_PATH" "$APP_BUNDLE/Contents/MacOS/PS5GeminiAgent"
if [[ -f "$PROJECT_DIR/assets/AppIcon.icns" ]]; then
  cp "$PROJECT_DIR/assets/AppIcon.icns" "$APP_BUNDLE/Contents/Resources/AppIcon.icns"
fi
rm -rf "$APP_BUNDLE/Contents/Resources/web"

BUILD_VER="${PS5_BUILD_VERSION:-v4.0-gpu}"
BUILD_TS="$(date '+%Y-%m-%d %H:%M')"

cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_TW</string>
    <key>CFBundleExecutable</key>
    <string>PS5GeminiAgent</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.hsucw.ps5aistudio</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>PS5 AI Studio</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$BUILD_VER</string>
    <key>CFBundleVersion</key>
    <string>$BUILD_TS</string>
    <key>PS5BuildVersion</key>
    <string>$BUILD_VER</string>
    <key>PS5BuildTimestamp</key>
    <string>$BUILD_TS</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSLocalNetworkUsageDescription</key>
    <string>PS5 AI Studio 需要存取區域網路以自動偵測、喚醒並直連您的 PS5 主機。</string>
    <key>GCSupportsControllerUserInteraction</key>
    <true/>
    <key>GCSupportedGameControllers</key>
    <array>
        <dict>
            <key>ProfileName</key>
            <string>ExtendedGamepad</string>
        </dict>
    </array>
    <key>PS5StudioProjectDir</key>
    <string>$PROJECT_DIR</string>
</dict>
</plist>
EOF

SIGN_ID="-"
TRUSTED_HASH="$(security find-identity -v -p codesigning 2>/dev/null | awk '/"PS5StudioLocalSign"/{h=$2} END{print h}')"
if [[ -n "$TRUSTED_HASH" ]]; then
  SIGN_ID="$TRUSTED_HASH"
else
  LOCAL_HASH="$(security find-identity -p codesigning 2>/dev/null | awk '/"PS5StudioLocalSign"/{h=$2} END{print h}')"
  if [[ -n "$LOCAL_HASH" ]]; then
    SIGN_ID="$LOCAL_HASH"
  fi
fi

codesign --force --deep --sign "$SIGN_ID" --identifier com.hsucw.ps5aistudio "$APP_BUNDLE"
codesign --verify --deep --strict "$APP_BUNDLE"
echo "✅ Deployed & signed $APP_BUNDLE (identity: $SIGN_ID)"
