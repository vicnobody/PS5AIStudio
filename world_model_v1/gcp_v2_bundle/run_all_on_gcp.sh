#!/usr/bin/env bash
set -euo pipefail
# GCP L4 / A100 一鍵論文級訓練＋全量指標評估＋自動上傳 GCS＋自動關機防呆腳本！
# 環境變數：
#   GCS_OUT="gs://gta-agent-train-2026-bucket/v2_f1_run1"
#   GPU_VLM_BATCH=2        (L4 24GB 推薦 2 防 OOM；A100 40GB 可設 8)
#   SKIP_OPENMOSS=0        (預設抓取 150 支 OpenMOSS 720p 強化泛化與過場/室內)
#   AUTO_SHUTDOWN=1        (跑完上傳後自動關機，絕不浪費錢！)

GCS_OUT="${GCS_OUT:-gs://gta-agent-train-2026-bucket/v2_f1_run1}"
GPU_VLM_BATCH="${GPU_VLM_BATCH:-2}"
OPENMOSS_CLIPS="${OPENMOSS_CLIPS:-150}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
LOG_FILE="./train_master.log"

sync_outputs() {
  echo "=== Syncing logs, checkpoints & paper metrics to ${GCS_OUT} ===" | tee -a "${LOG_FILE}"
  gcloud storage cp "${LOG_FILE}" "${GCS_OUT}/logs/train_master.log" || true
  if [[ -d ./v2_checkpoints ]]; then
    gcloud storage cp ./v2_checkpoints/* "${GCS_OUT}/checkpoints/" || true
  fi
  if [[ -f ./vlm_gold_cache_12.jsonl ]]; then
    gcloud storage cp ./vlm_gold_cache_12.jsonl "${GCS_OUT}/logs/" || true
  fi
  if [[ -f ./manifest.json ]]; then
    gcloud storage cp ./manifest.json "${GCS_OUT}/logs/" || true
  fi
  if [[ -f ./openmoss_manifest.json ]]; then
    gcloud storage cp ./openmoss_manifest.json "${GCS_OUT}/logs/" || true
  fi
}

cleanup_and_shutdown() {
  local rc=$?
  echo "=== [FINISHING] Exit code=${rc} at $(date -u) ===" | tee -a "${LOG_FILE}"
  sync_outputs
  if [[ "${AUTO_SHUTDOWN}" == "1" && "${rc}" == "0" ]]; then
    echo "=== AUTO_SHUTDOWN=1 (rc=0): Powering off VM in 15s to save billing! ===" | tee -a "${LOG_FILE}"
    sleep 15
    sudo shutdown -h now || true
  else
    echo "=== Keeping VM alive for inspection (rc=${rc}) ===" | tee -a "${LOG_FILE}"
  fi
}
trap cleanup_and_shutdown EXIT

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [START] $(date -u) | Host=$(hostname) | GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ==="

echo "=== [0/5] Installing Python dependencies ==="
pip install -q -r requirements_gcp.txt

if [[ "${SKIP_OPENMOSS:-0}" != "1" ]]; then
  echo "=== [0a/5] Fetching curated OpenMOSS-Team/GTAVI-preview (${OPENMOSS_CLIPS} clips) ==="
  python3 -u gcp_step0_fetch_openmoss.py --bundle-dir . --max-clips "${OPENMOSS_CLIPS}" --stride 2 || echo "[WARN] Step 0a failed; continuing with PS5 + Bonus + 84K!"
else
  echo "=== [0a/5] Skipping OpenMOSS (SKIP_OPENMOSS=1) ==="
fi
sync_outputs

echo "=== [0b/5] GPU Qwen2.5-VL-7B 13-State Gold Labeling (reusing 1,030 pre-cached keyframes, gpu-batch=${GPU_VLM_BATCH}) ==="
python3 -u gcp_step0b_gpu_vlm_label.py --bundle-dir . --gpu-batch "${GPU_VLM_BATCH}"
sync_outputs

echo "=== [1/5] Extracting 288x512 Frames + 4 High-Res Teachers (Sem/Depth 144x256, Det 36x64, CLIP 512) ==="
python3 -u gcp_step1_extract_teachers.py --bundle-dir . --cache-dir ./v2_cache --aux-84k-stride 3 --batch-size 64
sync_outputs

echo "=== [2/5] Training VisionV2F1Unified (18 epochs, BF16, Upgrade A Det36x64 + UI s1_peak + GameState13 + S0 16D) ==="
python3 -u gcp_step2_train_vision_v2.py --cache-dir ./v2_cache --out-dir ./v2_checkpoints --epochs 18 --batch-size 48
sync_outputs

echo "=== [3/5] Training WorldModelV2F1 (20 epochs, BF16, Polar Sticks + 10-Button Masked + 576-Cell Spatial Cross-Attn + 0.5s Safety) ==="
python3 -u gcp_step3_train_world_model_v2.py --bundle-dir . --cache-dir ./v2_cache --ckpt-dir ./v2_checkpoints --epochs 20 --batch-size 64
sync_outputs

echo "=== [4/5] Running Held-Out Test-Set Paper Metrics & Qualitative Figures ==="
python3 -u gcp_step4_eval_paper_metrics.py --bundle-dir . --cache-dir ./v2_cache --ckpt-dir ./v2_checkpoints

echo "=== [5/5] ALL STEPS COMPLETED SUCCESSFULLY AT $(date -u)! ==="
ls -lh ./v2_checkpoints/
