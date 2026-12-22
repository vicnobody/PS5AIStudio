#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCAL_D1_DIR="$PROJECT_DIR/local_d1"
VENV_DIR="$LOCAL_D1_DIR/.venv"
MODEL_ID="${1:-LiquidAI/d1-omni-600M-MLX-8bit}"
SAFE_NAME="${MODEL_ID//\//__}"
MODEL_DIR="$LOCAL_D1_DIR/models/$SAFE_NAME"
MANIFEST_PATH="$LOCAL_D1_DIR/installed_model.json"

echo "[1/4] 檢查 Python 虛擬環境: $VENV_DIR"
PYTHON_BIN=""
for cand in /opt/homebrew/opt/python@3.11/bin/python3.11 /opt/homebrew/opt/python@3.12/bin/python3.12 /opt/homebrew/opt/python@3.13/bin/python3.13 /opt/homebrew/opt/python@3.14/bin/python3.14 /opt/homebrew/bin/python3 python3; do
  if [[ -x "$cand" ]] || command -v "$cand" >/dev/null 2>&1; then
    PYTHON_BIN="$cand"
    break
  fi
done
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

echo "[2/4] 安裝 Apple Silicon MLX / VLM 套件 (mlx-vlm, fastapi, uvicorn, huggingface_hub)..."
"$VENV_DIR/bin/pip" install --upgrade pip --quiet
"$VENV_DIR/bin/pip" install --upgrade mlx-vlm fastapi uvicorn pillow pydantic huggingface_hub

echo "[3/4] 從 HuggingFace 下載本地模型: $MODEL_ID ..."
mkdir -p "$MODEL_DIR"
"$VENV_DIR/bin/python" - "$MODEL_ID" "$MODEL_DIR" "$MANIFEST_PATH" <<'PY'
import json
import sys
import time
from pathlib import Path
from huggingface_hub import snapshot_download

model_id = sys.argv[1]
model_dir = Path(sys.argv[2])
manifest_path = Path(sys.argv[3])

print(f"Downloading {model_id} -> {model_dir}", flush=True)
local_path = snapshot_download(
    repo_id=model_id,
    local_dir=str(model_dir),
)
manifest = {
    "model_id": model_id,
    "local_path": str(local_path),
    "installed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved manifest -> {manifest_path}", flush=True)
PY

echo "[4/4] ✅ 本地模型安裝完成：$MODEL_ID"
