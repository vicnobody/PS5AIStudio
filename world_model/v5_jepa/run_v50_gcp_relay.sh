#!/usr/bin/env bash
# run_v50_gcp_relay.sh — Turn-key V5.0 (V-JEPA 2 Distillation) Relay Launcher on `gta-v40-l4-run1`
# Reuses V4.0's 357,452-frame RGB memmaps strictly READ-ONLY in-place (`0 GB` RGB copy!)
# and writes isolated V5.0 cold caches (`~11.7 GB`) + distilled checkpoints under `~/v50_train_workspace/`!
#
# Usage (ONLY after V4.0 finishes!):
#   ./world_model/v5_jepa/run_v50_gcp_relay.sh sync_code
#   ./world_model/v5_jepa/run_v50_gcp_relay.sh bench_l4
#   AUTO_SHUTDOWN=1 ./world_model/v5_jepa/run_v50_gcp_relay.sh launch_relay

set -euo pipefail

CMD="${1:-help}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GCP_PROJECT="${GCP_PROJECT:-gta-agent-train-2026}"
GCP_VM_NAME="${GCP_VM_NAME:-gta-v40-l4-run1}"
GCP_ZONE="${GCP_ZONE:-us-central1-b}"
REMOTE_V5_DIR="${REMOTE_V5_DIR:-~/v50_train_workspace}"
REMOTE_BASE_125K="${REMOTE_BASE_125K:-~/v3_work/v3_cache}"
REMOTE_SHARD_232K="${REMOTE_SHARD_232K:-~/v40_train_workspace/shards}"
GCS_V5_OUT="${GCS_V5_OUT:-gs://gta-agent-train-2026-bucket/v50_run1}"
ARCH_PRESET="${ARCH_PRESET:-10m}"
EPOCHS="${EPOCHS:-10}"
CLIP_LEN="${CLIP_LEN:-16}"
STRIDE="${STRIDE:-12}"
EXTRACT_BS="${EXTRACT_BS:-12}"
DISTILL_BS="${DISTILL_BS:-48}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-48000}"
BLOCK_LEN="${BLOCK_LEN:-8}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-2000}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

GCLOUD_BIN="$(command -v gcloud || true)"
if [[ -z "$GCLOUD_BIN" && -x "/opt/homebrew/share/google-cloud-sdk/bin/gcloud" ]]; then
  GCLOUD_BIN="/opt/homebrew/share/google-cloud-sdk/bin/gcloud"
fi

run_ssh() {
  [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
  "$GCLOUD_BIN" compute ssh "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet \
    --ssh-flag="-o StrictHostKeyChecking=accept-new" --command "$*"
}

case "$CMD" in
  sync_code)
    run_ssh "mkdir -p $REMOTE_V5_DIR/v5_jepa $REMOTE_V5_DIR/jepa_cache/base_125k $REMOTE_V5_DIR/jepa_cache/shard_232k $REMOTE_V5_DIR/out_v50"
    TMP_TAR="$(mktemp /tmp/v50_code_sync_XXXXXX.tar.gz)"
    trap 'rm -f "$TMP_TAR"' EXIT
    tar -czf "$TMP_TAR" --exclude='__pycache__' --exclude='*.pyc' --exclude='coreml_v50_bench' \
      -C "$REPO_ROOT/world_model" v5_jepa
    "$GCLOUD_BIN" compute scp --quiet --project="$GCP_PROJECT" --zone="$GCP_ZONE" "$TMP_TAR" "$GCP_VM_NAME:$REMOTE_V5_DIR/v50_code.tar.gz"
    run_ssh "tar -xzf $REMOTE_V5_DIR/v50_code.tar.gz -C $REMOTE_V5_DIR && rm -f $REMOTE_V5_DIR/v50_code.tar.gz"
    ;;
  bench_l4)
    "$0" sync_code
    run_ssh "bash -lc '
      set -euo pipefail
      python3 -c \"import transformers, einops, timm, safetensors, accelerate; assert hasattr(transformers, '\''VJEPA2Model'\'')\" 2>/dev/null || pip install -q -U transformers accelerate safetensors einops timm
      cd $REMOTE_V5_DIR
      python3 -u v5_jepa/v50_jepa_extract_teacher.py \
        --shard-dir $REMOTE_BASE_125K \
        --shard-dir $REMOTE_SHARD_232K \
        --out-dir $REMOTE_V5_DIR/jepa_cache/base_125k \
        --out-dir $REMOTE_V5_DIR/jepa_cache/shard_232k \
        --backend auto --clip-len $CLIP_LEN --stride $STRIDE --batch-size $EXTRACT_BS --benchmark-only
    '"
    ;;
  launch_relay)
    "$0" sync_code
    run_ssh "nohup bash -lc '
      set -euo pipefail
      export PYTORCH_ALLOC_CONF=expandable_segments:True
      export PYTHONUNBUFFERED=1
      V5_ABS=\"\${HOME}/v50_train_workspace\"
      LOG_FILE=\"\${V5_ABS}/out_v50/train_v50_relay.log\"
      STATUS_FILE=\"\${V5_ABS}/out_v50/v50_run_status.json\"
      HEARTBEAT_PID=\"\"
      CLEANUP_DONE=0
      write_status() {
        mkdir -p \"\${V5_ABS}/out_v50\" 2>/dev/null || true
        printf \"{\\\"stage\\\":\\\"%s\\\",\\\"exit_code\\\":%s,\\\"updated_utc\\\":\\\"%s\\\"}\n\" \"\$1\" \"\$2\" \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" > \"\$STATUS_FILE\"
      }
      sync_gcs() {
        gcloud storage rsync --recursive --project=$GCP_PROJECT \"\${V5_ABS}/out_v50\" \"$GCS_V5_OUT/\" >/dev/null 2>&1 || true
      }
      cleanup() {
        local rc=\$?
        if [[ \"\$CLEANUP_DONE\" == \"1\" ]]; then return; fi
        CLEANUP_DONE=1
        set +e
        [[ -n \"\$HEARTBEAT_PID\" ]] && kill \"\$HEARTBEAT_PID\" 2>/dev/null || true
        echo \"[V5.0 Relay] Finished exit_code=\$rc at \$(date -u +%FT%TZ)\" | tee -a \"\$LOG_FILE\"
        write_status \"\$([[ \$rc -eq 0 ]] && echo completed || echo failed)\" \"\$rc\"
        sync_gcs
        if [[ \"$AUTO_SHUTDOWN\" == \"1\" ]]; then
          echo \"[V5.0 Relay] AUTO_SHUTDOWN=1 -> powering off VM in 30s!\" | tee -a \"\$LOG_FILE\"
          sync_gcs
          sleep 30
          sudo poweroff || sudo shutdown -h now || true
        fi
      }
      trap \"exit 143\" TERM
      trap \"exit 130\" INT
      trap cleanup EXIT
      mkdir -p \"\${V5_ABS}/out_v50\" \"\${V5_ABS}/jepa_cache/base_125k\" \"\${V5_ABS}/jepa_cache/shard_232k\"
      write_status \"installing_deps\" 0
      (
        while true; do
          sleep 120
          [[ -f \"\$LOG_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$LOG_FILE\" \"$GCS_V5_OUT/train_v50_relay.log\" >/dev/null 2>&1 || true
          [[ -f \"\$STATUS_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$STATUS_FILE\" \"$GCS_V5_OUT/v50_run_status.json\" >/dev/null 2>&1 || true
        done
      ) &
      HEARTBEAT_PID=\$!
      python3 -c \"import transformers, einops, timm, safetensors, accelerate; assert hasattr(transformers, '\''VJEPA2Model'\'')\" 2>/dev/null || pip install -q -U transformers accelerate safetensors einops timm
      cd \"\${V5_ABS}\"
      write_status \"extracting_vjepa2_teacher\" 0
      python3 -u v5_jepa/v50_jepa_extract_teacher.py \
        --shard-dir \"\${HOME}/v3_work/v3_cache\" \
        --shard-dir \"\${HOME}/v40_train_workspace/shards\" \
        --out-dir \"\${V5_ABS}/jepa_cache/base_125k\" \
        --out-dir \"\${V5_ABS}/jepa_cache/shard_232k\" \
        --pca-out-dir \"\${V5_ABS}/jepa_cache\" \
        --backend auto --clip-len \"$CLIP_LEN\" --stride \"$STRIDE\" --batch-size \"$EXTRACT_BS\" \
        2>&1 | tee -a \"\$LOG_FILE\"
      write_status \"distilling_vision_v50\" 0
      python3 -u v5_jepa/v50_distill_student.py \
        --shard-dir \"\${HOME}/v3_work/v3_cache\" \
        --shard-dir \"\${HOME}/v40_train_workspace/shards\" \
        --cache-dir \"\${V5_ABS}/jepa_cache/base_125k\" \
        --cache-dir \"\${V5_ABS}/jepa_cache/shard_232k\" \
        --depth-teacher-shards 0 \
        --out-dir \"\${V5_ABS}/out_v50\" \
        --arch-preset \"$ARCH_PRESET\" --epochs \"$EPOCHS\" --batch-size \"$DISTILL_BS\" \
        --block-len \"$BLOCK_LEN\" --samples-per-epoch \"$SAMPLES_PER_EPOCH\" --val-max-samples \"$VAL_MAX_SAMPLES\" --workers 6 \
        2>&1 | tee -a \"\$LOG_FILE\"
      write_status \"benchmarking_v50_vs_v31_gate\" 0
      VAL50_MAN=\"\"
      for cand_m in \"\${HOME}/v40_train_workspace/out_v40/previews_stage2a/v40_val50_manifest.json\" \"\${HOME}/v40_train_workspace/out_v40/v40_val50_manifest.json\"; do
        if [[ -f \"\$cand_m\" ]]; then VAL50_MAN=\"\$cand_m\"; break; fi
      done
      VAL50_MAN_ARGS=()
      [[ -n \"\$VAL50_MAN\" ]] && VAL50_MAN_ARGS=(--manifest \"\$VAL50_MAN\")
      python3 -u v5_jepa/v50_eval_jepa_vs_v31.py \
        --base-shard \"\${HOME}/v3_work/v3_cache\" \
        --extra-shard \"\${HOME}/v40_train_workspace/shards\" \
        --v31-ckpt \"\${HOME}/v3_work/v31_checkpoints/vision_v31_best.pt\" \
        --v50-ckpt \"\${V5_ABS}/out_v50/vision_v50_best.pt\" \
        \${VAL50_MAN_ARGS[@]+\"\${VAL50_MAN_ARGS[@]}\"} \
        --matched-decoder-steps 600 \
        --matched-decoder-bs 32 \
        --out-dir \"\${V5_ABS}/out_v50/benchmark_v50_vs_v31\" \
        2>&1 | tee -a \"\$LOG_FILE\"
    ' </dev/null >/dev/null 2>&1 & echo \"Launched V5.0 Relay PID=\$!\""
    ;;
  *)
    echo "Commands: sync_code | bench_l4 | launch_relay"
    ;;
esac
