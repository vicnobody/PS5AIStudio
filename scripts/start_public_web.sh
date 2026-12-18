#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8766}"
LOG_FILE="/tmp/ps5_ai_studio_tunnel.log"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "❌ cloudflared not found. Install with: brew install cloudflared"
  exit 1
fi

echo "🌐 Starting Cloudflare Quick Tunnel for http://127.0.0.1:${PORT} ..."
echo "   (Make sure 'PS5 AI Studio.app' is running so port ${PORT} is active)"
echo "   Logs: ${LOG_FILE}"

exec cloudflared tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate 2>&1 | tee "${LOG_FILE}"
