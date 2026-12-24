#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# GTA 6 V3 World Model — Full End-to-End GCP L4 (24GB) Training Orchestrator
# =============================================================================
# Stages:
#   0a. Install Python deps (preserving DLVM CUDA PyTorch) & restore 97K RGB + 97K Teachers
#   0b. Stage 0: Incremental 4-Teacher Extraction on ~28K audited demos + Unified 125K Cache
#   1.  Stage 1: VisionV3_ConvNeXtFemto + NO-SKIP SharedLatentDecoderV3 (>=30dB) + Water + CamPose
#   2.  Stage 2: WorldModelV3_EgoMemory_RoPE (32-Slot Ego Memory + Continuous RoPE + Pixel-Manifold + Counterfactual)
#   3.  Stage 3: Held-Out Val/Test Visual & Video Proofs (Counterfactual, 32-Slot Radar, CamPose + Anti-Bailout)
#
# CRITICAL COST SAFETY:
#   - `trap cleanup_and_shutdown EXIT` ALWAYS syncs logs, previews, checkpoints, and status JSON
#     to GCS and executes `sudo poweroff` on BOTH normal completion AND fatal error (unless AUTO_SHUTDOWN=0).
# =============================================================================

export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

WORK_DIR="${WORK_DIR:-$HOME/v3_work}"
GCS_OUT="${GCS_OUT:-gs://gta-agent-train-2026-bucket/v3_run1}"
GCS_BUNDLE_TAR="${GCS_BUNDLE_TAR:-gs://gta-agent-train-2026-bucket/v2_f1_run1/gcp_v2_bundle.tar}"
GCS_V21_OVERLAY="${GCS_V21_OVERLAY:-gs://gta-agent-train-2026-bucket/v2_1_30db_run2/overlay}"
GCS_OLD_TEACHERS="${GCS_OLD_TEACHERS:-gs://gta-agent-train-2026-bucket/v2_1_teacher_cache_97k}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

LOG_FILE="${WORK_DIR}/train_v3_master.log"
CURRENT_STAGE="init"
ALL_DONE=0
LOG_SYNC_PID=""

gcs_cp() {
  gcloud storage cp "$@" || gsutil -q cp "$@" || true
}

write_status_json() {
  local rc="$1"
  cat > "${WORK_DIR}/v3_run_status.json" <<EOF
{
  "stage": "${CURRENT_STAGE}",
  "all_done": ${ALL_DONE},
  "exit_code": ${rc},
  "hostname": "$(hostname)",
  "updated_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  gcs_cp "${WORK_DIR}/v3_run_status.json" "${GCS_OUT}/logs/v3_run_status.json"
}

sync_outputs() {
  echo "=== [SYNC] Uploading logs, previews, checkpoints & proofs to ${GCS_OUT} at $(date -u) ==="
  if [[ -f "${LOG_FILE}" ]]; then
    gcs_cp "${LOG_FILE}" "${GCS_OUT}/logs/train_v3_master.log"
  fi
  if [[ -f "${WORK_DIR}/v3_cache/v3_step0_water_campose_audit.jpg" ]]; then
    gcs_cp "${WORK_DIR}/v3_cache/v3_step0_water_campose_audit.jpg" "${GCS_OUT}/previews/v3_step0_water_campose_audit.jpg"
  fi
  if [[ -d "${WORK_DIR}/v3_checkpoints" ]]; then
    local ckpts=() jsons=() imgs=() vids=()
    while IFS= read -r -d '' f; do ckpts+=("$f"); done < <(find "${WORK_DIR}/v3_checkpoints" -type f -name '*.pt' -print0)
    while IFS= read -r -d '' f; do jsons+=("$f"); done < <(find "${WORK_DIR}/v3_checkpoints" -type f -name '*.json' -print0)
    while IFS= read -r -d '' f; do imgs+=("$f"); done < <(find "${WORK_DIR}/v3_checkpoints" -type f \( -name '*.jpg' -o -name '*.png' \) -print0)
    while IFS= read -r -d '' f; do vids+=("$f"); done < <(find "${WORK_DIR}/v3_checkpoints" -type f -name '*.mp4' -print0)
    (( ${#ckpts[@]} > 0 )) && gcs_cp "${ckpts[@]}" "${GCS_OUT}/checkpoints/"
    (( ${#jsons[@]} > 0 )) && gcs_cp "${jsons[@]}" "${GCS_OUT}/logs/"
    (( ${#imgs[@]} > 0 ))  && gcs_cp "${imgs[@]}" "${GCS_OUT}/previews/"
    (( ${#vids[@]} > 0 ))  && gcs_cp "${vids[@]}" "${GCS_OUT}/videos/"
  fi
  write_status_json 0
}

sync_new_teachers_cache() {
  local tmp_dir="${WORK_DIR}/v3_cache/_new_teachers_tmp"
  if [[ -d "${tmp_dir}" ]]; then
    echo "=== [SYNC] Archiving Stage 0 incremental teacher cache (~4GB, excluding raw RGB memmap) to GCS ==="
    shopt -s nullglob
    local tfiles=(
      "${tmp_dir}"/new_sem_*.u8
      "${tmp_dir}"/new_depth_*.f16
      "${tmp_dir}"/new_det_*.f16
      "${tmp_dir}"/new_clip_*.f16
      "${tmp_dir}"/new_obj_boxes_*.f32
      "${tmp_dir}"/new_road_cx.f32
      "${tmp_dir}"/new_has_road.u8
      "${tmp_dir}"/new_water_frac.f32
      "${tmp_dir}"/_teachers_new_done.json
    )
    shopt -u nullglob
    (( ${#tfiles[@]} > 0 )) && gcs_cp "${tfiles[@]}" "${GCS_OUT}/new_teachers_cache/"
    if [[ -f "${WORK_DIR}/v3_cache/v3_meta.npz" ]]; then
      gcs_cp "${WORK_DIR}/v3_cache/v3_meta.npz" "${GCS_OUT}/new_teachers_cache/v3_meta.npz"
    fi
  fi
}

cleanup_and_shutdown() {
  local rc=$?
  set +e
  if [[ -n "${LOG_SYNC_PID}" ]]; then
    kill "${LOG_SYNC_PID}" 2>/dev/null || true
  fi
  echo "=== [FINISHING V3] stage=${CURRENT_STAGE} exit_code=${rc} ALL_DONE=${ALL_DONE} at $(date -u) ==="
  sync_outputs
  write_status_json "${rc}"
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "=== [COST SAFETY] AUTO_SHUTDOWN=1 (rc=${rc}, ALL_DONE=${ALL_DONE}): Powering off VM in 20s to prevent idle GPU billing! ==="
    gcs_cp "${LOG_FILE}" "${GCS_OUT}/logs/train_v3_master.log"
    sleep 20
    sudo poweroff || sudo shutdown -h now || true
  else
    echo "=== AUTO_SHUTDOWN=0: Keeping VM alive for interactive debugging (rc=${rc}) ==="
  fi
}
trap cleanup_and_shutdown EXIT

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================================="
echo "=== [V3 MASTER START] $(date -u) | Host=$(hostname)"
echo "=== GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo 'no-gpu')"
echo "=== Disk: $(df -h "${WORK_DIR}" | tail -n 1)"
echo "============================================================================="

# Background periodic log heartbeat every 120s so macOS can monitor live via GCS
(
  while true; do
    sleep 120
    gcloud storage cp "${LOG_FILE}" "${GCS_OUT}/logs/train_v3_master.log" >/dev/null 2>&1 || true
  done
) &
LOG_SYNC_PID=$!

# -----------------------------------------------------------------------------
# [0a/5] Dependencies & Code Sync
# -----------------------------------------------------------------------------
CURRENT_STAGE="0a_setup_deps"
write_status_json 0
echo "=== [0a/5] Installing Python dependencies & ffmpeg (keeping preinstalled CUDA PyTorch) ==="
command -v ffmpeg >/dev/null 2>&1 || (sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg) || true
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
pip install -q --no-cache-dir \
  "transformers>=4.49.0,<5.0.0" \
  "accelerate>=0.34.0" \
  "huggingface-hub>=0.25.0" \
  "timm>=1.0.0" \
  "ultralytics>=8.3.0" \
  "open-clip-torch>=2.26.0" \
  "opencv-python-headless>=4.10.0" \
  "pillow>=10.0.0" \
  "pyarrow>=16.0.0" \
  "pandas>=2.2.0" \
  "scipy>=1.13.0" \
  "tqdm>=4.66.0"

# Remove unused preinstalled torchaudio whose .so ABI breaks transformers.audio_utils on DLVM
sudo pip uninstall -y torchaudio >/dev/null 2>&1 || pip uninstall -y torchaudio >/dev/null 2>&1 || true

# Fail-fast import verification BEFORE spending GPU time!
python3 -c "
import torch, timm, cv2, open_clip
from transformers import SegformerForSemanticSegmentation, AutoModelForDepthEstimation
from ultralytics import YOLO
assert torch.cuda.is_available(), 'CUDA not available!'
print('[0a] ALL IMPORTS VERIFIED OK:', torch.__version__, torch.cuda.get_device_name(0), flush=True)
"

mkdir -p "${WORK_DIR}/v3_code" "${WORK_DIR}/v3_new_pack" "${WORK_DIR}/old_cache_97k" "${WORK_DIR}/v3_cache" "${WORK_DIR}/v3_checkpoints"

echo "=== Downloading finalized V3 scripts & new demo pack from ${GCS_OUT} ==="
gcloud storage cp "${GCS_OUT}/code/*" "${WORK_DIR}/v3_code/"
if [[ ! -f "${WORK_DIR}/v3_new_pack/v3_new_demos_288x512.mp4" ]]; then
  gcloud storage cp "${GCS_OUT}/v3_new_pack/*" "${WORK_DIR}/v3_new_pack/"
fi

# -----------------------------------------------------------------------------
# [0b/5] Restore 97K RGB Frames + Existing 97K Teachers (ZERO teacher re-compute!)
# -----------------------------------------------------------------------------
CURRENT_STAGE="0b_restore_97k"
write_status_json 0
if [[ ! -f "${WORK_DIR}/v3_cache/v3_meta.npz" ]]; then
  if [[ ! -d "${WORK_DIR}/gcp_v2_bundle" ]]; then
    echo "=== Downloading & extracting gcp_v2_bundle.tar (1.84 GiB) ==="
    gcloud storage cp "${GCS_BUNDLE_TAR}" "${WORK_DIR}/gcp_v2_bundle.tar"
    tar -xf "${WORK_DIR}/gcp_v2_bundle.tar" -C "${WORK_DIR}"
    rm -f "${WORK_DIR}/gcp_v2_bundle.tar"
  fi

  echo "=== Applying proven V2.1 overlay files (models_v2_1_30db.py, gcp_v21_step1_teachers.py, labels) ==="
  gcloud storage cp \
    "${GCS_V21_OVERLAY}/models_v2_1_30db.py" \
    "${GCS_V21_OVERLAY}/gcp_v21_step1_teachers.py" \
    "${GCS_V21_OVERLAY}/ps5_v2_labels.npz" \
    "${GCS_V21_OVERLAY}/bonus_v2_labels.npz" \
    "${WORK_DIR}/gcp_v2_bundle/"

  cp -f "${WORK_DIR}/gcp_v2_bundle/models_v2_1_30db.py" "${WORK_DIR}/v3_code/models_v2_1_30db.py"
  export PYTHONPATH="${WORK_DIR}/v3_code:${WORK_DIR}/gcp_v2_bundle:${PYTHONPATH:-}"

  if [[ ! -f "${WORK_DIR}/old_cache_97k/frames_288x512_rgb.u8" ]]; then
    echo "=== Decoding 97,036 RGB frames (288x512) from gcp_v2_bundle in exact V2.1 order ==="
    python3 -u -c '
import sys
sys.path.insert(0, "gcp_v2_bundle")
from gcp_v21_step1_teachers import extract_frames_memmap
n = extract_frames_memmap("gcp_v2_bundle", "old_cache_97k", include_84k_stride=3)
print(f"[Restore97K] Decoded frames_288x512_rgb.u8 total_n={n}", flush=True)
'
  fi

  if [[ ! -f "${WORK_DIR}/old_cache_97k/teacher_depth_144x256.f16" ]]; then
    echo "=== Downloading precomputed 97K teachers (13.42 GiB) from ${GCS_OLD_TEACHERS} ==="
    gcloud storage cp "${GCS_OLD_TEACHERS}/*" "${WORK_DIR}/old_cache_97k/"
  fi

  echo "=== Verifying 97K RGB memmap byte-size matches authoritative v2_meta.npz ==="
  python3 -u -c '
import os, numpy as np
meta = np.load("old_cache_97k/v2_meta.npz")
n = int(meta["total_n"])
expected = n * 288 * 512 * 3
actual = os.path.getsize("old_cache_97k/frames_288x512_rgb.u8")
assert actual == expected, f"97K frame size mismatch: actual={actual} vs expected={expected} (n={n})"
print(f"[Restore97K] VERIFIED exact byte match: {n:,} frames ({actual / 1e9:.2f} GB)", flush=True)
'
else
  echo "=== Unified v3_cache/v3_meta.npz already present; ensuring models_v2_1_30db.py & intent_bank are ready ==="
  gcloud storage cp "${GCS_V21_OVERLAY}/models_v2_1_30db.py" "${WORK_DIR}/v3_code/models_v2_1_30db.py"
  export PYTHONPATH="${WORK_DIR}/v3_code:${WORK_DIR}/gcp_v2_bundle:${PYTHONPATH:-}"
fi

# -----------------------------------------------------------------------------
# [1/5] Stage 0: Incremental 4-Teacher Extraction (~28K new) + Unified 125K V3 Cache
# -----------------------------------------------------------------------------
CURRENT_STAGE="stage0_incremental_teachers"
write_status_json 0
if [[ ! -f "${WORK_DIR}/v3_cache/v3_meta.npz" ]]; then
  echo "=== [1/5] Stage 0: Incremental Teachers (ADE20K Water + Depth-L + YOLO11n + MobileCLIP-S1) + Unified 125K Cache ==="
  python3 -u "${WORK_DIR}/v3_code/gcp_v3_step0_incremental_teachers.py" \
    --old-cache "${WORK_DIR}/old_cache_97k" \
    --new-pack "${WORK_DIR}/v3_new_pack" \
    --unified-dir "${WORK_DIR}/v3_cache" \
    --batch-size 48
else
  echo "=== [1/5] Stage 0 already completed (v3_cache/v3_meta.npz found), skipping ==="
fi

sync_outputs
sync_new_teachers_cache

# Reclaim ~57 GB disk space immediately after Stage 0 unified cache is verified!
if [[ -f "${WORK_DIR}/v3_cache/v3_meta.npz" && -f "${WORK_DIR}/v3_cache/frames_288x512_rgb.u8" ]]; then
  echo "=== Reclaiming intermediate 97K/temp RGB files to keep SSD headroom high ==="
  rm -rf "${WORK_DIR}/old_cache_97k"
  rm -f "${WORK_DIR}/v3_cache/_new_teachers_tmp/new_frames_288x512_rgb.u8"
  rm -rf "${WORK_DIR}/gcp_v2_bundle/ps5_episodes" "${WORK_DIR}/gcp_v2_bundle/bonus_hist_clips" "${WORK_DIR}/gcp_v2_bundle/gta6_driving_84k"
  df -h "${WORK_DIR}"
fi

# -----------------------------------------------------------------------------
# [2/5] Stage 1: VisionV3_ConvNeXtFemto + NO-SKIP SharedLatentDecoderV3 (>=30 dB)
# -----------------------------------------------------------------------------
CURRENT_STAGE="stage1_vision"
write_status_json 0
if [[ ! -f "${WORK_DIR}/v3_checkpoints/vision_v3_best.pt" ]]; then
  STAGE1_EXTRA_ARGS=(--epochs-a 14 --lr 6e-4)
  if [[ -f "${WORK_DIR}/v3_checkpoints/vision_v3_stageA_warm.pt" ]]; then
    echo "=== [2/5] Stage 1: Warm-Start Option A from vision_v3_stageA_warm.pt (8ep StageA @ lr=2.5e-4, V2.2 3D-Depth + HFlip/Jitter -> 5ep StageB) ==="
    STAGE1_EXTRA_ARGS=(--resume-stageA "${WORK_DIR}/v3_checkpoints/vision_v3_stageA_warm.pt" --epochs-a 8 --lr 2.5e-4)
  else
    echo "=== [2/5] Stage 1: VisionV3_ConvNeXtFemto (Stage A 14ep Dual-30dB + Water + CamPose + Matryoshka -> Stage B 5ep) ==="
  fi
  python3 -u "${WORK_DIR}/v3_code/gcp_v3_step1_vision.py" \
    --cache-dir "${WORK_DIR}/v3_cache" \
    --out-dir "${WORK_DIR}/v3_checkpoints" \
    --gcs-dir "${GCS_OUT}" \
    --pretrained \
    "${STAGE1_EXTRA_ARGS[@]}" \
    --epochs-b 5 \
    --samples-a 48000 \
    --samples-b 36000 \
    --batch-size 48
else
  echo "=== [2/5] Stage 1 already completed (vision_v3_best.pt found), skipping ==="
fi
sync_outputs

# -----------------------------------------------------------------------------
# [3/5] Stage 2: WorldModelV3_EgoMemory_RoPE (32-Slot Memory + RoPE + Pixel-Manifold + Counterfactual)
# -----------------------------------------------------------------------------
CURRENT_STAGE="stage2_world_model"
write_status_json 0
if [[ ! -f "${WORK_DIR}/v3_checkpoints/world_model_v3_best.pt" ]]; then
  echo "=== [3/5] Stage 2: WorldModelV3_EgoMemory_RoPE Training ==="
  python3 -u "${WORK_DIR}/v3_code/gcp_v3_step2_world_model.py" \
    --bundle-dir "${WORK_DIR}/gcp_v2_bundle" \
    --cache-dir "${WORK_DIR}/v3_cache" \
    --ckpt-dir "${WORK_DIR}/v3_checkpoints" \
    --gcs-dir "${GCS_OUT}"
else
  echo "=== [3/5] Stage 2 already completed (world_model_v3_best.pt found), skipping ==="
fi
sync_outputs

# -----------------------------------------------------------------------------
# [4/5] Stage 3: Unseen Val/Test Irrefutable Visual & Video Proofs
# -----------------------------------------------------------------------------
CURRENT_STAGE="stage3_eval_proofs"
write_status_json 0
echo "=== [4/5] Stage 3: Generating Counterfactual, 32-Slot Memory Radar & CamPose/Anti-Bailout Proofs ==="
python3 -u "${WORK_DIR}/v3_code/gcp_v3_step3_eval_proofs.py" \
  --bundle-dir "${WORK_DIR}/gcp_v2_bundle" \
  --cache-dir "${WORK_DIR}/v3_cache" \
  --ckpt-dir "${WORK_DIR}/v3_checkpoints" \
  --gcs-dir "${GCS_OUT}"

ALL_DONE=1
CURRENT_STAGE="completed"
echo "============================================================================="
echo "=== [5/5] V3 FULL PIPELINE COMPLETED CLEANLY AT $(date -u)!"
echo "============================================================================="
ls -lh "${WORK_DIR}/v3_checkpoints/"
