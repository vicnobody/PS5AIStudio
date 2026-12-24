#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GCS_OUT="gs://gta-agent-train-2026-bucket/v2_1_30db_run2"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
LOG_FILE="./train_v21_step2to4.log"
ALL_DONE=0

sync_outputs() {
  echo "=== Syncing V2.1 Step 2-4 logs, visual previews & checkpoints to ${GCS_OUT} ===" | tee -a "${LOG_FILE}"
  gcloud storage cp "${LOG_FILE}" "${GCS_OUT}/logs/train_v21_step2to4.log" || true
  if [[ -d ./v21_checkpoints ]]; then
    gcloud storage cp ./v21_checkpoints/* "${GCS_OUT}/checkpoints/" || true
  fi
}

cleanup_and_shutdown() {
  local rc=$?
  echo "=== [FINISHING V2.1 STEP 2-4] Exit code=${rc} ALL_DONE=${ALL_DONE} at $(date -u) ===" | tee -a "${LOG_FILE}"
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

echo "=== [V2.1 STEP 2-4 RESUME] $(date -u) | GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ==="

echo "=== [2/4] Step 2: V2.2 Pretrained ConvNeXt-Femto (Resuming from Ep02 40.7dB ckpt with safe 2.5e-4 log-floor + boosted Depth3D, 10ep StageA -> 5ep StageB) ==="
python3 -u gcp_v21_step2_vision.py --cache-dir ./v21_cache --out-dir ./v21_checkpoints --resume-stageA ./v21_checkpoints/vision_v21_stageA_best.pt --stageA-epochs 10 --stageB-epochs 5 --stageA-samples 44000 --stageB-samples 36000 --batch-size 48 --workers 6
sync_outputs

echo "=== [3/4] Step 3: 100% Leak-Free Causal WorldModelV2_1 (20ep, Looming-Motion Spatial Risk + Weighted 10-Btn) ==="
python3 -u gcp_v21_step3_wm.py --bundle-dir . --cache-dir ./v21_cache --ckpt-dir ./v21_checkpoints --epochs 20 --batch-size 64 --workers 6
sync_outputs

echo "=== [4/4] Step 4: Leak-Free Held-Out Test & Val Evaluation + Qualitative Grid ==="
python3 -u gcp_v21_step4_eval.py --bundle-dir . --cache-dir ./v21_cache --ckpt-dir ./v21_checkpoints

ALL_DONE=1
echo "=== [V2.1 ALL DONE!] Completed cleanly at $(date -u)! ==="
ls -lh ./v21_checkpoints/
