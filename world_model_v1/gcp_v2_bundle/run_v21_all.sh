#!/usr/bin/env bash
set -euo pipefail
GCS_OUT="gs://gta-agent-train-2026-bucket/v2_1_30db_run2"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
LOG_FILE="./train_v21_master.log"
ALL_DONE=0

sync_outputs() {
  echo "=== Syncing V2.1 logs, visual previews & checkpoints to ${GCS_OUT} ===" | tee -a "${LOG_FILE}"
  gcloud storage cp "${LOG_FILE}" "${GCS_OUT}/logs/train_v21_master.log" || true
  if [[ -d ./v21_checkpoints ]]; then
    gcloud storage cp ./v21_checkpoints/* "${GCS_OUT}/checkpoints/" || true
  fi
}

cleanup_and_shutdown() {
  local rc=$?
  echo "=== [FINISHING V2.1] Exit code=${rc} ALL_DONE=${ALL_DONE} at $(date -u) ===" | tee -a "${LOG_FILE}"
  sync_outputs
  if [[ "${AUTO_SHUTDOWN}" == "1" && "${ALL_DONE}" == "1" && "${rc}" == "0" ]]; then
    echo "=== AUTO_SHUTDOWN=1 (ALL_DONE=1): Powering off VM in 15s to save billing! ===" | tee -a "${LOG_FILE}"
    sleep 15
    sudo shutdown -h now || true
  else
    echo "=== Keeping VM alive for inspection (rc=${rc}, ALL_DONE=${ALL_DONE}) ===" | tee -a "${LOG_FILE}"
  fi
}
trap cleanup_and_shutdown EXIT

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== [V2.1 START] $(date -u) | GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ==="

echo "=== [1/4] Step 1: Stratified Split + DepthAnythingV2-Large (Per-Frame p2-p98) + 2D Gaussian YOLO + SegFormer + MobileCLIP-S1 ==="
python3 -u gcp_v21_step1_teachers.py --bundle-dir . --cache-dir ./v21_cache --ckpt-dir ./v21_checkpoints --aux-84k-stride 3 --batch-size 64
sync_outputs

echo "=== [2/4] Step 2: Two-Stage VisionV2_1Unified (Stage A 12ep Dual-30dB -> Stage B 5ep Frozen-Backbone State13/QTE/S0) ==="
python3 -u gcp_v21_step2_vision.py --cache-dir ./v21_cache --out-dir ./v21_checkpoints --stageA-epochs 12 --stageB-epochs 5 --stageA-samples 44000 --stageB-samples 36000 --batch-size 64 --workers 6
sync_outputs

echo "=== [3/4] Step 3: 100% Leak-Free Causal WorldModelV2_1 (20ep, Looming-Motion Spatial Risk + Weighted 10-Btn) ==="
python3 -u gcp_v21_step3_wm.py --bundle-dir . --cache-dir ./v21_cache --ckpt-dir ./v21_checkpoints --epochs 20 --batch-size 64 --workers 6
sync_outputs

echo "=== [4/4] Step 4: Leak-Free Held-Out Test & Val Evaluation + Qualitative Grid ==="
python3 -u gcp_v21_step4_eval.py --bundle-dir . --cache-dir ./v21_cache --ckpt-dir ./v21_checkpoints

ALL_DONE=1
echo "=== [V2.1 ALL DONE!] Completed cleanly at $(date -u)! ==="
ls -lh ./v21_checkpoints/
