#!/bin/zsh
set -euo pipefail

# Unified Local Model Installer for PS5 AI Studio
# Usage:
#   ./scripts/install_models.sh all [jev_model_id]
#   ./scripts/install_models.sh depth
#   ./scripts/install_models.sh yolo
#   ./scripts/install_models.sh jev [jev_model_id]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="$PROJECT_DIR/models"
LOCAL_D1_DIR="$PROJECT_DIR/local_d1"
VENV_DIR="$LOCAL_D1_DIR/.venv"
POLICY_VENV_PY="$PROJECT_DIR/policy_studio/.venv/bin/python"

TARGET="${1:-all}"
JEV_MODEL_ID="${2:-LiquidAI/d1-omni-600M-MLX-8bit}"

mkdir -p "$MODELS_DIR"

ensure_hf_python() {
  local py="$POLICY_VENV_PY"
  if [[ ! -x "$py" ]]; then
    py="$VENV_DIR/bin/python"
    if [[ ! -x "$py" ]]; then
      local sys_py="$(command -v python3 || echo /opt/homebrew/bin/python3)"
      "$sys_py" -m venv "$VENV_DIR"
    fi
  fi
  if ! "$py" -c "import huggingface_hub" >/dev/null 2>&1; then
    echo "📦 安裝 huggingface_hub..."
    "$(dirname "$py")/pip" install --quiet huggingface_hub
  fi
  echo "$py"
}

install_depth() {
  echo "━━━ [DepthAnythingV2] 下載 Apple 官方 CoreML 3D 深度模型 (~50MB) ━━━"
  local py
  py="$(ensure_hf_python)"
  "$py" - "$MODELS_DIR" <<'PY'
import shutil
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

models_dir = Path(sys.argv[1])
dest_pkg = models_dir / "DepthAnythingV2SmallF16.mlpackage"
tmp_dir = models_dir / "_dl_depth"

print("⬇️ Downloading apple/coreml-depth-anything-v2-small ...", flush=True)
snapshot_download(
    repo_id="apple/coreml-depth-anything-v2-small",
    allow_patterns=["DepthAnythingV2SmallF16.mlpackage/*"],
    local_dir=str(tmp_dir),
)
src_pkg = tmp_dir / "DepthAnythingV2SmallF16.mlpackage"
if not src_pkg.exists():
    raise RuntimeError(f"Expected {src_pkg} not found after download")

if dest_pkg.exists():
    shutil.rmtree(dest_pkg)
shutil.move(str(src_pkg), str(dest_pkg))
shutil.rmtree(tmp_dir, ignore_errors=True)
# Remove stale compiled cache so CoreML recompiles cleanly
compiled = models_dir / "DepthAnythingV2SmallF16.mlmodelc"
if compiled.exists():
    shutil.rmtree(compiled, ignore_errors=True)
print(f"✅ DepthAnythingV2SmallF16.mlpackage 就緒: {dest_pkg}", flush=True)
PY
}

install_yolo() {
  echo "━━━ [YOLO11n] 準備 CoreML ANE 80 類物件偵測模型 (~6MB) ━━━"
  local py
  py="$(ensure_hf_python)"
  "$py" - "$MODELS_DIR" <<'PY'
import shutil
import subprocess
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

models_dir = Path(sys.argv[1])
dest_pkg = models_dir / "yolo11n.mlpackage"
tmp_dir = models_dir / "_dl_yolo"

# Pre-built CoreML package from HuggingFace (fast ~6MB download, no PyTorch/coremltools needed)
hf_repos = [
    ("riddhimanrana/yolo11n-coreml", ["yolo11n.mlpackage/*"]),
    ("coreml-community/yolo11n", ["yolo11n.mlpackage/*", "*.mlpackage/*"]),
]
downloaded = False
for repo_id, patterns in hf_repos:
    try:
        print(f"⬇️ Checking pre-built CoreML {repo_id} ...", flush=True)
        snapshot_download(repo_id=repo_id, allow_patterns=patterns, local_dir=str(tmp_dir))
        found = list(tmp_dir.glob("*.mlpackage"))
        if found:
            if dest_pkg.exists():
                shutil.rmtree(dest_pkg)
            shutil.move(str(found[0]), str(dest_pkg))
            shutil.rmtree(tmp_dir, ignore_errors=True)
            downloaded = True
            break
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)

if not downloaded:
    print("⚙️ 使用 ultralytics + coremltools 匯出 yolo11n.mlpackage (僅首次需要)...", flush=True)
    import os
    os.chdir(str(models_dir))
    pip_bin = str(Path(sys.executable).parent / "pip")
    subprocess.check_call([pip_bin, "install", "--quiet", "ultralytics", "coremltools"])
    from ultralytics import YOLO
    pt_file = models_dir / "yolo11n.pt"
    model = YOLO(str(pt_file))
    exported = Path(model.export(format="coreml", nms=True))
    if dest_pkg.exists():
        shutil.rmtree(dest_pkg)
    shutil.move(str(exported), str(dest_pkg))
    if pt_file.exists():
        pt_file.unlink()

compiled = models_dir / "yolo11n.mlmodelc"
if compiled.exists():
    shutil.rmtree(compiled, ignore_errors=True)
print(f"✅ yolo11n.mlpackage 就緒: {dest_pkg}", flush=True)
PY
}

install_jev() {
  echo "━━━ [Local Jev] 安裝 Apple Silicon MLX $JEV_MODEL_ID ━━━"
  "$SCRIPT_DIR/install_local_model.sh" "$JEV_MODEL_ID"
}

case "$TARGET" in
  depth)
    install_depth
    ;;
  yolo)
    install_yolo
    ;;
  jev)
    install_jev
    ;;
  all)
    install_depth
    install_yolo
    install_jev
    echo "🎉 所有本機模型（DepthAnythingV2 + YOLO11n + Local Jev）全部安裝完成！"
    ;;
  *)
    echo "❌ Unknown target: $TARGET (expected: all | depth | yolo | jev)"
    exit 1
    ;;
esac
