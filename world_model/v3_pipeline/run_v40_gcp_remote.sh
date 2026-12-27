#!/usr/bin/env bash
# run_v40_gcp_remote.sh
# One-command remote GCP 1x L4 (`gta-v3-l4-run1`, `us-central1-a`, project `gta-agent-train-2026`)
# orchestrator for WorldModel V4.0 remote packing + Two-Phase Training + Gate E Proofs!
#
# CRITICAL COST & MAC SSD SAFETY:
#   - NEVER unpacks 100+ GB RGB memmaps on Mac mini (40 GB free)!
#   - Stages ONLY compressed MP4+JSONL via `gs://gta-agent-train-2026-bucket/v40_raw_staging/`
#     and runs `gcp_v40_prepare_data.py pack` DIRECTLY on the L4 VM (`180 GB` free SSD).
#   - Mandatory `AUTO_SHUTDOWN=1` EXIT trap powers off `gta-v3-l4-run1` immediately on BOTH
#     completion and error after syncing checkpoints, logs & Gate E MP4 proofs to GCS!
#
# Usage:
#   ./world_model/v3_pipeline/run_v40_gcp_remote.sh preflight
#   ./world_model/v3_pipeline/run_v40_gcp_remote.sh sync_code
#   ./world_model/v3_pipeline/run_v40_gcp_remote.sh pack_remote
#   AUTO_SHUTDOWN=1 ./world_model/v3_pipeline/run_v40_gcp_remote.sh launch_train
#   ./world_model/v3_pipeline/run_v40_gcp_remote.sh tail_logs
#   ./world_model/v3_pipeline/run_v40_gcp_remote.sh pull_artifacts

set -euo pipefail

CMD="${1:-help}"
SHIFT_ARG="${2:-}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

GCP_PROJECT="${GCP_PROJECT:-gta-agent-train-2026}"
GCP_VM_NAME="${GCP_VM_NAME:-gta-v40-l4-run1}"
GCP_ZONE="${GCP_ZONE:-us-central1-b}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/gcp_v40_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-~/v40_train_workspace}"
REMOTE_BASE_125K="${REMOTE_BASE_125K:-~/v3_work/v3_cache}"
REMOTE_VISION_CKPT="${REMOTE_VISION_CKPT:-~/v3_work/v31_checkpoints/vision_v31_best.pt}"
REMOTE_BUNDLE_DIR="${REMOTE_BUNDLE_DIR:-~/v3_work/gcp_v2_bundle}"
GCS_BUCKET="${GCS_BUCKET:-gs://gta-agent-train-2026-bucket}"
GCS_RAW_STAGING="${GCS_RAW_STAGING:-$GCS_BUCKET/v40_raw_staging}"
GCS_OUT_DIR="${GCS_OUT_DIR:-$GCS_BUCKET/v40_run1}"
ARCH_PRESET="${ARCH_PRESET:-17m}"
EPOCHS="${EPOCHS:-16}"
PHASE_A_EPOCHS="${PHASE_A_EPOCHS:-8}"
PHASE_B_HUMAN_WEIGHT="${PHASE_B_HUMAN_WEIGHT:-3.5}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-4500}"
RISK_LR="${RISK_LR:-1.5e-3}"
RESUME_CKPT="${RESUME_CKPT:-}"
START_EPOCH="${START_EPOCH:-0}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

# Resolve `gcloud` even in non-interactive shells where Homebrew SDK isn't in PATH
GCLOUD_BIN="$(command -v gcloud || true)"
if [[ -z "$GCLOUD_BIN" && -x "/opt/homebrew/share/google-cloud-sdk/bin/gcloud" ]]; then
  GCLOUD_BIN="/opt/homebrew/share/google-cloud-sdk/bin/gcloud"
fi
if [[ -z "$GCLOUD_BIN" && -x "/usr/local/share/google-cloud-sdk/bin/gcloud" ]]; then
  GCLOUD_BIN="/usr/local/share/google-cloud-sdk/bin/gcloud"
fi

run_ssh() {
  if [[ -n "${GCP_HOST:-}" ]]; then
    ssh -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new "$GCP_HOST" "$@"
  else
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute ssh "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet --ssh-flag="-o StrictHostKeyChecking=accept-new" --command "$*"
  fi
}

run_rsync_to_remote() {
  local src="$1"
  local dst="$2"
  if [[ -n "${GCP_HOST:-}" ]]; then
    rsync -avz --progress --exclude '__pycache__' --exclude 'coreml_v40_bench' \
      -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new" "$src" "$GCP_HOST:$dst"
  else
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute scp --recurse --quiet --project="$GCP_PROJECT" --zone="$GCP_ZONE" "$src" "$GCP_VM_NAME:$dst"
  fi
}

run_rsync_from_remote() {
  local src="$1"
  local dst="$2"
  if [[ -n "${GCP_HOST:-}" ]]; then
    rsync -avz --progress -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new" "$GCP_HOST:$src" "$dst"
  else
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute scp --recurse --quiet --project="$GCP_PROJECT" --zone="$GCP_ZONE" "$GCP_VM_NAME:$src" "$dst"
  fi
}

case "$CMD" in
  vm_status)
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute instances describe "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" \
      --format='value(name,status,machineType.basename(),networkInterfaces[0].accessConfigs[0].natIP)'
    ;;
  vm_start)
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute instances start "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE"
    ;;
  vm_stop)
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute instances stop "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE"
    ;;
  preflight)
    echo "[V4.0 Remote] Checking GPU, disk, PyTorch, 125K base cache & GCS access on $GCP_VM_NAME..."
    run_ssh "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && \
      df -h / && \
      ls -lh $REMOTE_BASE_125K/frames_288x512_rgb.u8 $REMOTE_BASE_125K/z_wm_v3_64x18x32.f16 $REMOTE_VISION_CKPT 2>/dev/null || true && \
      python3 -c 'import torch, cv2; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\", \"cv2:\", cv2.__version__)'"
    ;;
  sync_code)
    echo "[V4.0 Remote] Syncing world_model/v3_pipeline + V4.0 manifests to $REMOTE_DIR..."
    run_ssh "mkdir -p $REMOTE_DIR/v3_pipeline $REMOTE_DIR/manifests $REMOTE_DIR/raw_staging $REMOTE_DIR/shards $REMOTE_DIR/out_v40"
    # Stage lightweight clean code bundle via tar over ssh/scp to avoid copying __pycache__ or .mlmodelc
    TMP_TAR="$(mktemp /tmp/v40_code_sync_XXXXXX.tar.gz)"
    trap 'rm -f "$TMP_TAR"' EXIT
    tar -czf "$TMP_TAR" \
      --exclude='__pycache__' \
      --exclude='*.pyc' \
      --exclude='coreml_v40_bench' \
      -C "$REPO_ROOT/world_model" v3_pipeline
    run_rsync_to_remote "$TMP_TAR" "$REMOTE_DIR/v40_code.tar.gz"
    run_rsync_to_remote "$REPO_ROOT/world_model/v3_live_audit/v40_sprint_dataset/sprint_dataset_manifest.json" "$REMOTE_DIR/manifests/"
    run_rsync_to_remote "$REPO_ROOT/world_model/v3_live_audit/v40_sprint_dataset/human_masterclass_20261227_manifest.json" "$REMOTE_DIR/manifests/"
    run_ssh "tar -xzf $REMOTE_DIR/v40_code.tar.gz -C $REMOTE_DIR && rm -f $REMOTE_DIR/v40_code.tar.gz"
    ;;
  pack_remote)
    echo "[V4.0 Remote] Syncing code and unpacking compressed GCS staging directly on $GCP_VM_NAME SSD..."
    "$0" sync_code
    run_ssh "bash -lc '
      set -euo pipefail
      export PYTHONUNBUFFERED=1
      cd $REMOTE_DIR
      python3 -u v3_pipeline/gcp_v40_prepare_data.py pack \
        --sprint-manifest $REMOTE_DIR/manifests/sprint_dataset_manifest.json \
        --human-manifest $REMOTE_DIR/manifests/human_masterclass_20261227_manifest.json \
        --gcs-staging-uri $GCS_RAW_STAGING \
        --gcp-project $GCP_PROJECT \
        --raw-dir $REMOTE_DIR/raw_staging \
        --shard-out-dir $REMOTE_DIR/shards \
        --max-gb 115.0 \
        --workers 6 \
        --target-fps 25.0 \
        --ensure-vision-ckpt \
        2>&1 | tee $REMOTE_DIR/out_v40/pack_v40_remote.log
    '"
    ;;
  launch_train)
    echo "[V4.0 Remote] Syncing code and launching V4.0 Two-Phase Training ($ARCH_PRESET, Ep=$EPOCHS, PhA=$PHASE_A_EPOCHS, AUTO_SHUTDOWN=$AUTO_SHUTDOWN)..."
    "$0" sync_code
    run_ssh "nohup bash -lc '
      set -euo pipefail
      export PYTORCH_ALLOC_CONF=expandable_segments:True
      export PYTHONUNBUFFERED=1
      REMOTE_RAW=\"$REMOTE_DIR\"
      REMOTE_ABS=\"\${REMOTE_RAW/#\~/\$HOME}\"
      BASE_125K_RAW=\"$REMOTE_BASE_125K\"
      BASE_125K_ABS=\"\${BASE_125K_RAW/#\~/\$HOME}\"
      BUNDLE_RAW=\"$REMOTE_BUNDLE_DIR\"
      BUNDLE_ABS=\"\${BUNDLE_RAW/#\~/\$HOME}\"
      LOG_FILE=\"\${REMOTE_ABS}/out_v40/train_v40_master.log\"
      HIST_FILE=\"\${REMOTE_ABS}/out_v40/stage2_v40_history.json\"
      STATUS_FILE=\"\${REMOTE_ABS}/out_v40/v40_run_status.json\"
      HEARTBEAT_PID=\"\"
      CLEANUP_DONE=0
      write_status() {
        local st=\"\$1\"
        local rc=\"\$2\"
        mkdir -p \"\${REMOTE_ABS}/out_v40\" 2>/dev/null || true
        cat > \"\$STATUS_FILE\" <<EOF
{
  \"stage\": \"\$st\",
  \"exit_code\": \$rc,
  \"arch_preset\": \"$ARCH_PRESET\",
  \"hostname\": \"\$(hostname)\",
  \"updated_utc\": \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\"
}
EOF
      }
      sync_gcs() {
        if command -v gcloud >/dev/null 2>&1; then
          gcloud storage rsync --recursive --project=$GCP_PROJECT \"\${REMOTE_ABS}/out_v40\" \"$GCS_OUT_DIR/\" >/dev/null 2>&1 || true
        elif command -v gsutil >/dev/null 2>&1; then
          gsutil -m rsync -r \"\${REMOTE_ABS}/out_v40\" \"$GCS_OUT_DIR/\" >/dev/null 2>&1 || true
        fi
      }
      cleanup() {
        local rc=\$?
        if [[ \"\$CLEANUP_DONE\" == \"1\" ]]; then return; fi
        CLEANUP_DONE=1
        set +e
        if [[ -n \"\$HEARTBEAT_PID\" ]]; then kill \"\$HEARTBEAT_PID\" 2>/dev/null || true; fi
        mkdir -p \"\${REMOTE_ABS}/out_v40\" 2>/dev/null || true
        echo \"[V4.0 Remote] Finished exit_code=\$rc at \$(date -u +%FT%TZ)\" | tee -a \"\$LOG_FILE\"
        write_status \"\$([[ \$rc -eq 0 ]] && echo completed || echo failed)\" \"\$rc\"
        sync_gcs
        if [[ \"$AUTO_SHUTDOWN\" == \"1\" ]]; then
          echo \"[V4.0 Remote] AUTO_SHUTDOWN=1 -> powering off VM in 30s to prevent idle L4 GPU billing!\" | tee -a \"\$LOG_FILE\"
          sync_gcs
          sleep 30
          sudo poweroff || sudo shutdown -h now || true
        fi
      }
      trap \"exit 143\" TERM
      trap \"exit 130\" INT
      trap cleanup EXIT
      mkdir -p \"\${REMOTE_ABS}/out_v40\"
      write_status \"starting\" 0
      # Periodic 120s GCS heartbeat so red-team auditor can inspect live logs & history JSON!
      (
        while true; do
          sleep 120
          if command -v gcloud >/dev/null 2>&1; then
            [[ -f \"\$LOG_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$LOG_FILE\" \"$GCS_OUT_DIR/train_v40_master.log\" >/dev/null 2>&1 || true
            [[ -f \"\$HIST_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$HIST_FILE\" \"$GCS_OUT_DIR/stage2_v40_history.json\" >/dev/null 2>&1 || true
            [[ -f \"\$STATUS_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$STATUS_FILE\" \"$GCS_OUT_DIR/v40_run_status.json\" >/dev/null 2>&1 || true
          fi
        done
      ) &
      HEARTBEAT_PID=\$!
      cd \"\${REMOTE_ABS}\"
      # Pack remote shards automatically if not yet packed
      if [[ ! -f \"\${REMOTE_ABS}/shards/v40_meta.npz\" ]]; then
        write_status \"packing_shards\" 0
        python3 -u v3_pipeline/gcp_v40_prepare_data.py pack \
          --sprint-manifest \"\${REMOTE_ABS}/manifests/sprint_dataset_manifest.json\" \
          --human-manifest \"\${REMOTE_ABS}/manifests/human_masterclass_20261227_manifest.json\" \
          --gcs-staging-uri \"$GCS_RAW_STAGING\" \
          --gcp-project \"$GCP_PROJECT\" \
          --raw-dir \"\${REMOTE_ABS}/raw_staging\" \
          --shard-out-dir \"\${REMOTE_ABS}/shards\" \
          --max-gb 115.0 \
          --workers 6 \
          --target-fps 25.0 \
          --ensure-vision-ckpt \
          2>&1 | tee -a \"\$LOG_FILE\"
      fi
      write_status \"training_v40\" 0
      # Resolve VisionV31 frozen checkpoint
      VIS_CKPT=\"\"
      for vc in \"\${HOME}/v3_work/v31_checkpoints/vision_v31_best.pt\" $REMOTE_VISION_CKPT \"\${REMOTE_ABS}/vision_v31_best.pt\"; do
        if [[ -f \"\$vc\" ]]; then VIS_CKPT=\"\$vc\"; break; fi
      done
      EXTRA_RESUME_ARGS=()
      if [[ -n \"$RESUME_CKPT\" ]]; then
        RESUME_RAW=\"$RESUME_CKPT\"
        RESUME_ABS=\"\${RESUME_RAW/#\~/\$HOME}\"
        EXTRA_RESUME_ARGS+=(--resume-ckpt \"\$RESUME_ABS\")
      fi
      if [[ \"$START_EPOCH\" != \"0\" && -n \"$START_EPOCH\" ]]; then
        EXTRA_RESUME_ARGS+=(--start-epoch \"$START_EPOCH\")
      fi
      python3 -u v3_pipeline/gcp_v40_step2_world_model.py \
        --arch-preset \"$ARCH_PRESET\" \
        --cache-dir \"\${BASE_125K_ABS}\" \
        --extra-shard-dir \"\${REMOTE_ABS}/shards\" \
        --out-dir \"\${REMOTE_ABS}/out_v40\" \
        --vision-ckpt \"\$VIS_CKPT\" \
        --bundle-dir \"\${BUNDLE_ABS}\" \
        --gcs-dir \"$GCS_OUT_DIR\" \
        --epochs \"$EPOCHS\" \
        --phase-a-epochs \"$PHASE_A_EPOCHS\" \
        --phase-b-human-weight \"$PHASE_B_HUMAN_WEIGHT\" \
        --val-max-samples \"$VAL_MAX_SAMPLES\" \
        --risk-lr \"$RISK_LR\" \
        --rollout-max-k 5 \
        --batch-size 32 \
        --workers 6 \
        --flow-workers 6 \
        \${EXTRA_RESUME_ARGS[@]+\"\${EXTRA_RESUME_ARGS[@]}\"} \
        2>&1 | tee -a \"\$LOG_FILE\"
      # Stage 4 Automated Visual & Cross-Dream Matrix Proof BEFORE sync_gcs + AUTO_SHUTDOWN=1!
      if [[ -f \"\${REMOTE_ABS}/out_v40/wm_v40_best.pt\" ]]; then
        write_status \"stage4_eval\" 0
        VAL50_MAN=\"\"
        for cand_m in \"\${REMOTE_ABS}/out_v40/previews_stage2a/v40_val50_manifest.json\" \"\${REMOTE_ABS}/out_v40/v40_val50_manifest.json\"; do
          if [[ -f \"\$cand_m\" ]]; then VAL50_MAN=\"\$cand_m\"; break; fi
        done
        if [[ -z \"\$VAL50_MAN\" ]] && command -v gcloud >/dev/null 2>&1; then
          gcloud storage cp --project=$GCP_PROJECT --quiet \"$GCS_OUT_DIR/previews_stage2a/v40_val50_manifest.json\" \"\${REMOTE_ABS}/out_v40/v40_val50_manifest.json\" >/dev/null 2>&1 || true
          [[ -f \"\${REMOTE_ABS}/out_v40/v40_val50_manifest.json\" ]] && VAL50_MAN=\"\${REMOTE_ABS}/out_v40/v40_val50_manifest.json\"
        fi
        VAL50_MAN_ARGS=()
        [[ -n \"\$VAL50_MAN\" ]] && VAL50_MAN_ARGS=(--manifest \"\$VAL50_MAN\")
        mkdir -p \"\${REMOTE_ABS}/out_v40/stage4_ep16/val50\" \"\${REMOTE_ABS}/out_v40/stage4_ep16/dream_matrix\"
        python3 -u v3_pipeline/gcp_v40_eval_50_panel.py \
          --mode v40_worldmodel \
          --cache-dir \"\${BASE_125K_ABS}\" \
          --extra-shard-dir \"\${REMOTE_ABS}/shards\" \
          --vision-ckpt \"\$VIS_CKPT\" \
          --wm-ckpt \"\${REMOTE_ABS}/out_v40/wm_v40_best.pt\" \
          \${VAL50_MAN_ARGS[@]+\"\${VAL50_MAN_ARGS[@]}\"} \
          --out-dir \"\${REMOTE_ABS}/out_v40/stage4_ep16/val50\" \
          --device cuda \
          2>&1 | tee -a \"\$LOG_FILE\" || echo \"[V4.0 Remote][WARN] Stage 4 val50 eval returned non-zero\" | tee -a \"\$LOG_FILE\"
        python3 -u v3_pipeline/gcp_v40_stage4_dream_matrix.py \
          --base-shard \"\${BASE_125K_ABS}\" \
          --extra-shard \"\${REMOTE_ABS}/shards\" \
          --vision-ckpt \"\$VIS_CKPT\" \
          --wm-ckpt \"\${REMOTE_ABS}/out_v40/wm_v40_best.pt\" \
          --out-dir \"\${REMOTE_ABS}/out_v40/stage4_ep16/dream_matrix\" \
          --device cuda \
          2>&1 | tee -a \"\$LOG_FILE\" || echo \"[V4.0 Remote][WARN] Stage 4 dream matrix eval returned non-zero\" | tee -a \"\$LOG_FILE\"
      fi
    ' </dev/null >/dev/null 2>&1 & echo \"Launched V4.0 remote training PID=\$!\""
    ;;
  tail_logs)
    run_ssh "tail -n 80 -f $REMOTE_DIR/out_v40/train_v40_master.log"
    ;;
  pull_artifacts)
    LOCAL_OUT="${SHIFT_ARG:-$REPO_ROOT/world_model/v40_trained}"
    mkdir -p "$LOCAL_OUT"
    if [[ -n "$GCLOUD_BIN" ]]; then
      "$GCLOUD_BIN" storage rsync --recursive --project="$GCP_PROJECT" "$GCS_OUT_DIR/" "$LOCAL_OUT/" || \
        run_rsync_from_remote "$REMOTE_DIR/out_v40/" "$LOCAL_OUT/"
    else
      run_rsync_from_remote "$REMOTE_DIR/out_v40/" "$LOCAL_OUT/"
    fi
    echo "[V4.0 Remote] Pulled artifacts into $LOCAL_OUT"
    ;;
  *)
    echo "Commands: vm_status | vm_start | vm_stop | preflight | sync_code | pack_remote | launch_train | tail_logs | pull_artifacts"
    ;;
esac
