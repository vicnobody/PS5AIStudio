#!/usr/bin/env bash
# run_v40_gcp_remote.sh
# One-command remote GCP GPU VM orchestrator for WorldModel V4.0 training.
# Supports either direct SSH (`GCP_HOST=user@ip`) using ~/.ssh/gcp_v40_ed25519
# or `gcloud compute ssh` (`GCP_VM_NAME=... GCP_ZONE=...`), with mandatory
# AUTO_SHUTDOWN=1 billing safety trap on the remote GPU VM!
#
# Usage examples:
#   GCP_HOST=ubuntu@34.80.xx.xx ./world_model/v3_pipeline/run_v40_gcp_remote.sh preflight
#   GCP_HOST=ubuntu@34.80.xx.xx ./world_model/v3_pipeline/run_v40_gcp_remote.sh upload_shards world_model/v3_live_audit/v40_packed_shards
#   GCP_HOST=ubuntu@34.80.xx.xx AUTO_SHUTDOWN=1 ./world_model/v3_pipeline/run_v40_gcp_remote.sh launch_train
#   GCP_HOST=ubuntu@34.80.xx.xx ./world_model/v3_pipeline/run_v40_gcp_remote.sh tail_logs
#   GCP_HOST=ubuntu@34.80.xx.xx ./world_model/v3_pipeline/run_v40_gcp_remote.sh pull_artifacts

set -euo pipefail

CMD="${1:-help}"
SHIFT_ARG="${2:-}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/gcp_v40_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-~/v40_train_workspace}"
GCS_BUCKET="${GCS_BUCKET:-gs://gta-agent-train-2026-bucket}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

run_ssh() {
  if [[ -n "${GCP_HOST:-}" ]]; then
    ssh -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new "$GCP_HOST" "$@"
  elif [[ -n "${GCP_VM_NAME:-}" ]]; then
    gcloud compute ssh "$GCP_VM_NAME" ${GCP_ZONE:+--zone="$GCP_ZONE"} --command "$*"
  else
    echo "ERROR: Set either GCP_HOST=user@<vm-ip> or GCP_VM_NAME=<vm-name> [GCP_ZONE=...]" >&2
    exit 2
  fi
}

run_rsync_to_remote() {
  local src="$1"
  local dst="$2"
  if [[ -n "${GCP_HOST:-}" ]]; then
    rsync -avz --progress -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new" "$src" "$GCP_HOST:$dst"
  elif [[ -n "${GCP_VM_NAME:-}" ]]; then
    gcloud compute scp --recurse ${GCP_ZONE:+--zone="$GCP_ZONE"} "$src" "$GCP_VM_NAME:$dst"
  else
    echo "ERROR: Set GCP_HOST or GCP_VM_NAME" >&2
    exit 2
  fi
}

run_rsync_from_remote() {
  local src="$1"
  local dst="$2"
  if [[ -n "${GCP_HOST:-}" ]]; then
    rsync -avz --progress -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new" "$GCP_HOST:$src" "$dst"
  elif [[ -n "${GCP_VM_NAME:-}" ]]; then
    gcloud compute scp --recurse ${GCP_ZONE:+--zone="$GCP_ZONE"} "$GCP_VM_NAME:$src" "$dst"
  else
    echo "ERROR: Set GCP_HOST or GCP_VM_NAME" >&2
    exit 2
  fi
}

case "$CMD" in
  preflight)
    echo "[V4.0 Remote] Checking GPU, disk, PyTorch, and GCS bucket access on remote VM..."
    run_ssh "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && df -h / && python3 -c 'import torch; print(\"CUDA available:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\")'"
    ;;
  sync_code)
    echo "[V4.0 Remote] Syncing world_model/v3_pipeline to $REMOTE_DIR/v3_pipeline..."
    run_ssh "mkdir -p $REMOTE_DIR/v3_pipeline $REMOTE_DIR/shards $REMOTE_DIR/out_v40"
    run_rsync_to_remote "$REPO_ROOT/world_model/v3_pipeline/" "$REMOTE_DIR/v3_pipeline/"
    ;;
  upload_shards)
    SHARD_DIR="${SHIFT_ARG:-$REPO_ROOT/world_model/v3_live_audit/v40_packed_shards}"
    if [[ ! -d "$SHARD_DIR" ]]; then
      echo "ERROR: Local verified shard directory not found: $SHARD_DIR" >&2
      exit 1
    fi
    echo "[V4.0 Remote] Uploading verified V4.0 shards from $SHARD_DIR..."
    run_ssh "mkdir -p $REMOTE_DIR/shards"
    run_rsync_to_remote "$SHARD_DIR/" "$REMOTE_DIR/shards/"
    ;;
  launch_train)
    echo "[V4.0 Remote] Syncing code and launching V4.0 Two-Phase Training (AUTO_SHUTDOWN=$AUTO_SHUTDOWN)..."
    "$0" sync_code
    run_ssh "nohup bash -lc '
      set -euo pipefail
      cleanup() {
        rc=\$?
        echo \"[V4.0 Remote] Finished with exit_code=\$rc at \$(date -u +%FT%TZ)\"
        if command -v gsutil >/dev/null 2>&1; then
          gsutil -m rsync -r $REMOTE_DIR/out_v40 $GCS_BUCKET/v40_run1/ || true
        fi
        if [[ \"$AUTO_SHUTDOWN\" == \"1\" ]]; then
          echo \"[V4.0 Remote] AUTO_SHUTDOWN=1 -> shutting down VM in 60s to prevent idle GPU billing!\"
          sudo shutdown -h +1 || true
        fi
      }
      trap cleanup EXIT
      cd $REMOTE_DIR
      python3 -u v3_pipeline/gcp_v40_step2_world_model.py \
        --extra-shard-dir $REMOTE_DIR/shards \
        --out-dir $REMOTE_DIR/out_v40 \
        2>&1 | tee $REMOTE_DIR/out_v40/train_v40_master.log
    ' >/dev/null 2>&1 & echo \"Launched remote PID=\$!\""
    ;;
  tail_logs)
    run_ssh "tail -n 60 -f $REMOTE_DIR/out_v40/train_v40_master.log"
    ;;
  pull_artifacts)
    LOCAL_OUT="$REPO_ROOT/world_model/v40_trained"
    mkdir -p "$LOCAL_OUT"
    run_rsync_from_remote "$REMOTE_DIR/out_v40/" "$LOCAL_OUT/"
    echo "[V4.0 Remote] Pulled artifacts into $LOCAL_OUT"
    ;;
  *)
    echo "Commands: preflight | sync_code | upload_shards [dir] | launch_train | tail_logs | pull_artifacts"
    ;;
esac
