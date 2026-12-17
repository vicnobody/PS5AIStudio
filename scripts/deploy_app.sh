#!/bin/zsh
set -e
PROJECT_DIR="/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent"
APP_BUNDLE="/Users/hsucw/Desktop/PS5 AI Studio.app"

cp "$PROJECT_DIR/.build/arm64-apple-macosx/debug/PS5GeminiAgent" "$APP_BUNDLE/Contents/MacOS/PS5GeminiAgent"
codesign --force --deep --sign "PS5StudioLocalSign" --identifier com.hsucw.ps5aistudio "$APP_BUNDLE"
codesign --verify --deep --strict "$APP_BUNDLE"
echo "✅ Deployed & signed PS5 AI Studio.app with PS5StudioLocalSign"
