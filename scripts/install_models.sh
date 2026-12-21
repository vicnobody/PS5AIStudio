#!/bin/zsh
set -euo pipefail

# Unified Local AI Model Installer for PS5 AI Studio (macOS Apple Silicon ANE / GPU / MLX)
# Usage:
#   ./scripts/install_models.sh all [jev_model_id]       # Install ALL CoreML + MLX models
#   ./scripts/install_models.sh coreml                   # Install all CoreML models (Depth + YOLO + FastViT + MobileCLIP)
#   ./scripts/install_models.sh depth                    # DepthAnythingV2SmallF16 (~48MB)
#   ./scripts/install_models.sh yolo                     # YOLO11n CoreML (~6MB)
#   ./scripts/install_models.sh fastvit                  # FastViT-T8 F16 (~8MB)
#   ./scripts/install_models.sh mobileclip               # MobileCLIP-S0 Image Encoder (~22MB)
#   ./scripts/install_models.sh jev [jev_model_id]       # Local MLX VLM (default: LiquidAI/d1-omni-600M-MLX-8bit)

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
    echo "📦 Installing huggingface_hub..." >&2
    "$(dirname "$py")/pip" install --quiet huggingface_hub
  fi
  echo "$py"
}

compile_mlpackage() {
  local pkg_path="$1"
  local base_name="$(basename "$pkg_path" .mlpackage)"
  local compiled_path="$MODELS_DIR/${base_name}.mlmodelc"
  if xcrun --find coremlcompiler >/dev/null 2>&1; then
    echo "⚙️  Compiling $(basename "$pkg_path") -> ${base_name}.mlmodelc ..."
    rm -rf "$compiled_path"
    xcrun coremlcompiler compile "$pkg_path" "$MODELS_DIR" >/dev/null
    echo "✅ Compiled: $compiled_path"
  else
    echo "ℹ️  coremlcompiler not found (Xcode not installed); PS5 AI Studio will compile $(basename "$pkg_path") automatically on first launch."
  fi
}

install_depth() {
  echo "━━━ [DepthAnythingV2] Downloading Apple Official CoreML 3D Depth Model (~48MB) ━━━"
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
print(f"✅ DepthAnythingV2SmallF16.mlpackage ready: {dest_pkg}", flush=True)
PY
  compile_mlpackage "$MODELS_DIR/DepthAnythingV2SmallF16.mlpackage"
}

install_yolo() {
  echo "━━━ [YOLO11n] Preparing CoreML 80-Class Object Detector (~6MB) ━━━"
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
    print("⚙️ Exporting yolo11n.mlpackage via ultralytics + coremltools (first time only)...", flush=True)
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

print(f"✅ yolo11n.mlpackage ready: {dest_pkg}", flush=True)
PY
  compile_mlpackage "$MODELS_DIR/yolo11n.mlpackage"
}

install_fastvit() {
  echo "━━━ [FastViT-T8] Downloading Apple Official CoreML Vehicle Subtype Classifier (~8MB) ━━━"
  local py
  py="$(ensure_hf_python)"
  "$py" - "$MODELS_DIR" <<'PY'
import shutil
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

models_dir = Path(sys.argv[1])
dest_pkg = models_dir / "FastViTT8F16.mlpackage"
tmp_dir = models_dir / "_dl_fastvit"

print("⬇️ Downloading apple/coreml-fastvit-t8 ...", flush=True)
snapshot_download(
    repo_id="apple/coreml-fastvit-t8",
    allow_patterns=["FastViTT8F16.mlpackage/*", "*.mlpackage/*"],
    local_dir=str(tmp_dir),
)
found = list(tmp_dir.glob("*.mlpackage"))
if not found:
    raise RuntimeError("No .mlpackage found in apple/coreml-fastvit-t8")

if dest_pkg.exists():
    shutil.rmtree(dest_pkg)
shutil.move(str(found[0]), str(dest_pkg))
shutil.rmtree(tmp_dir, ignore_errors=True)
print(f"✅ FastViTT8F16.mlpackage ready: {dest_pkg}", flush=True)
PY
  compile_mlpackage "$MODELS_DIR/FastViTT8F16.mlpackage"
}

install_mobileclip() {
  echo "━━━ [MobileCLIP-S0] Downloading Apple Official CoreML Vision Encoder (~22MB) ━━━"
  local py
  py="$(ensure_hf_python)"
  "$py" - "$MODELS_DIR" <<'PY'
import shutil
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

models_dir = Path(sys.argv[1])
dest_pkg = models_dir / "mobileclip_s0_image.mlpackage"
tmp_dir = models_dir / "_dl_mobileclip"

print("⬇️ Downloading apple/coreml-mobileclip (mobileclip_s0_image.mlpackage) ...", flush=True)
snapshot_download(
    repo_id="apple/coreml-mobileclip",
    allow_patterns=["mobileclip_s0_image.mlpackage/*", "*s0*image*.mlpackage/*"],
    local_dir=str(tmp_dir),
)
found = list(tmp_dir.rglob("*s0*image*.mlpackage"))
if not found:
    raise RuntimeError("mobileclip_s0_image.mlpackage not found in apple/coreml-mobileclip")

if dest_pkg.exists():
    shutil.rmtree(dest_pkg)
shutil.move(str(found[0]), str(dest_pkg))
shutil.rmtree(tmp_dir, ignore_errors=True)
print(f"✅ mobileclip_s0_image.mlpackage ready: {dest_pkg}", flush=True)
PY
  compile_mlpackage "$MODELS_DIR/mobileclip_s0_image.mlpackage"
  if [[ -f "$MODELS_DIR/mobileclip_s0_gta6_prompts.json" ]]; then
    echo "✅ Fixed keyword prompt embeddings present: $MODELS_DIR/mobileclip_s0_gta6_prompts.json"
  else
    echo "⚠️  models/mobileclip_s0_gta6_prompts.json missing (restore from git checkout)"
  fi
}

install_jev() {
  echo "━━━ [Local MLX VLM] Installing $JEV_MODEL_ID ━━━"
  "$SCRIPT_DIR/install_local_model.sh" "$JEV_MODEL_ID"
}

case "$TARGET" in
  depth)
    install_depth
    ;;
  yolo)
    install_yolo
    ;;
  fastvit)
    install_fastvit
    ;;
  mobileclip)
    install_mobileclip
    ;;
  coreml)
    install_depth
    install_yolo
    install_fastvit
    install_mobileclip
    echo "🎉 All CoreML ANE/GPU models installed!"
    ;;
  jev)
    install_jev
    ;;
  all)
    install_depth
    install_yolo
    install_fastvit
    install_mobileclip
    install_jev
    echo "🎉 All local AI models (DepthAnythingV2 + YOLO11n + FastViT-T8 + MobileCLIP-S0 + Local MLX VLM) installed!"
    ;;
  *)
    echo "❌ Unknown target: $TARGET (expected: all | coreml | depth | yolo | fastvit | mobileclip | jev)"
    exit 1
    ;;
esac
