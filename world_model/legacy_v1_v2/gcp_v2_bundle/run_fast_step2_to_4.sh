#!/usr/bin/env bash
set -euo pipefail
GCS_OUT="gs://gta-agent-train-2026-bucket/v2_f1_run1"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
LOG_FILE="./train_master.log"
ALL_DONE=0

sync_outputs() {
  echo "=== Syncing logs, checkpoints & paper metrics to ${GCS_OUT} ===" | tee -a "${LOG_FILE}"
  gcloud storage cp "${LOG_FILE}" "${GCS_OUT}/logs/train_master.log" || true
  if [[ -d ./v2_checkpoints ]]; then
    gcloud storage cp ./v2_checkpoints/* "${GCS_OUT}/checkpoints/" || true
  fi
}

cleanup_and_shutdown() {
  local rc=$?
  echo "=== [FINISHING FAST] Exit code=${rc} ALL_DONE=${ALL_DONE} at $(date -u) ===" | tee -a "${LOG_FILE}"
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

echo "=== [FAST 2/4] Resuming VisionV2F1Unified from Ep1 (9 more epochs x 36k balanced, core_val ckpt + stop-grad o2 + cudnn.benchmark) ==="
python3 -u gcp_step2_train_vision_v2.py \
  --cache-dir ./v2_cache \
  --out-dir ./v2_checkpoints \
  --resume-ckpt ./v2_checkpoints/vision_v2_f1_best.pt \
  --epochs 9 \
  --samples-per-epoch 36000 \
  --batch-size 64 \
  --lr 1.0e-3 \
  --workers 6
sync_outputs

echo "=== [FAST 3/4] Training WorldModelV2F1 (20 epochs, BF16, Polar 16D + 576-Cell Spatial Attn) ==="
python3 -u gcp_step3_train_world_model_v2.py --bundle-dir . --cache-dir ./v2_cache --ckpt-dir ./v2_checkpoints --epochs 20 --batch-size 64 --workers 6
sync_outputs

echo "=== [FAST 4/4] Running Held-Out Test-Set Paper Metrics & Qualitative Figures ==="
python3 -u gcp_step4_eval_paper_metrics.py --bundle-dir . --cache-dir ./v2_cache --ckpt-dir ./v2_checkpoints

ALL_DONE=1
echo "=== [ALL DONE!] Completed cleanly at $(date -u)! ==="
ls -lh ./v2_checkpoints/
