#!/usr/bin/env bash
# run_v41_gcp_remote.sh
# One-command remote GCP 1x L4 (`gta-v40-l4-run1`, `us-central1-b`, project `gta-agent-train-2026`)
# orchestrator for WorldModel V4.1 Phase-B Streaming Delta-40 Extraction + Frozen-Physics Training!
#
# CRITICAL COST & DISK SAFETY:
#   - 0 GB RGB memmaps written on disk for `v41_delta40` (`extract_v41_delta40.py` streams clip-by-clip
#     through frozen `VisionV31` -> ~4.5 GB total disk vs ~29 GB naive packing, keeping >=25 GB free!).
#   - Strictly READ-ONLY on `~/v3_work/v3_cache/` (`125K`) and `~/v40_train_workspace/` (`232K` + V4.0 ckpts!).
#   - Mandatory `AUTO_SHUTDOWN=1` EXIT trap powers off `gta-v40-l4-run1` immediately on BOTH
#     completion and error after syncing checkpoints, logs & Nav-CF report to GCS!
#
# Usage:
#   ./world_model/v3_pipeline/run_v41_gcp_remote.sh vm_status
#   ./world_model/v3_pipeline/run_v41_gcp_remote.sh sync_code
#   AUTO_SHUTDOWN=1 ./world_model/v3_pipeline/run_v41_gcp_remote.sh launch_v41
#   ./world_model/v3_pipeline/run_v41_gcp_remote.sh tail_logs
#   ./world_model/v3_pipeline/run_v41_gcp_remote.sh pull_artifacts

set -euo pipefail

CMD="${1:-help}"
SHIFT_ARG="${2:-}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

GCP_PROJECT="${GCP_PROJECT:-gta-agent-train-2026}"
GCP_VM_NAME="${GCP_VM_NAME:-gta-v40-l4-run1}"
GCP_ZONE="${GCP_ZONE:-us-central1-b}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/gcp_v40_ed25519}"

REMOTE_V41_DIR="${REMOTE_V41_DIR:-~/v41_train_workspace}"
REMOTE_V40_DIR="${REMOTE_V40_DIR:-~/v40_train_workspace}"
REMOTE_BASE_125K="${REMOTE_BASE_125K:-~/v3_work/v3_cache}"
REMOTE_VISION_CKPT="${REMOTE_VISION_CKPT:-~/v3_work/v31_checkpoints/vision_v31_best.pt}"
REMOTE_BUNDLE_DIR="${REMOTE_BUNDLE_DIR:-~/v3_work/gcp_v2_bundle}"

GCS_BUCKET="${GCS_BUCKET:-gs://gta-agent-train-2026-bucket}"
GCS_DELTA40_URI="${GCS_DELTA40_URI:-$GCS_BUCKET/v41_delta40}"
GCS_V40_RAW_AI_GOLD="${GCS_V40_RAW_AI_GOLD:-$GCS_BUCKET/v40_raw_staging/ai_gold}"
GCS_V40_RUN_DIR="${GCS_V40_RUN_DIR:-$GCS_BUCKET/v40_run1}"
GCS_OUT_DIR="${GCS_OUT_DIR:-$GCS_BUCKET/v41_run1}"

ARCH_PRESET="${ARCH_PRESET:-17m}"
EPOCHS="${EPOCHS:-12}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-56000}"
BATCH_SIZE="${BATCH_SIZE:-48}"
HUMAN_WEIGHT="${HUMAN_WEIGHT:-4.5}"
LR="${LR:-3.0e-4}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-4500}"
NAV_CF_SAMPLES="${NAV_CF_SAMPLES:-512}"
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
    "$GCLOUD_BIN" compute ssh "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet \
      --ssh-flag="-o StrictHostKeyChecking=accept-new" --command "$*"
  fi
}

run_scp_to_remote() {
  local src="$1"
  local dst="$2"
  if [[ -n "${GCP_HOST:-}" ]]; then
    rsync -avz --progress -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new" "$src" "$GCP_HOST:$dst"
  else
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute scp --recurse --quiet --project="$GCP_PROJECT" --zone="$GCP_ZONE" "$src" "$GCP_VM_NAME:$dst"
  fi
}

case "$CMD" in
  vm_status)
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute instances describe "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet \
      --format='value(name,status,machineType.basename(),networkInterfaces[0].accessConfigs[0].natIP)'
    ;;
  vm_start)
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute instances start "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet
    ;;
  vm_stop)
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" compute instances stop "$GCP_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet
    ;;
  preflight)
    echo "[V4.1 Remote] Checking GPU, disk, PyTorch, 125K + 232K shards & V4.0 Phase-A checkpoint on $GCP_VM_NAME..."
    run_ssh "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && \
      df -h / && \
      ls -lh $REMOTE_BASE_125K/z_wm_v3_64x18x32.f16 $REMOTE_V40_DIR/shards/z_wm_v3_64x18x32.f16 \
        $REMOTE_V40_DIR/out_v40/wm_v40_phase_a_physrisk_best.pt $REMOTE_V40_DIR/out_v40/wm_v40_best.pt \
        $REMOTE_VISION_CKPT 2>/dev/null || true && \
      python3 -c 'import torch, cv2; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\", \"cv2:\", cv2.__version__)'"
    ;;
  sync_code)
    echo "[V4.1 Remote] Syncing world_model/v3_pipeline + V4.1 manifest to $REMOTE_V41_DIR..."
    run_ssh "mkdir -p $REMOTE_V41_DIR/v3_pipeline $REMOTE_V41_DIR/manifests $REMOTE_V41_DIR/aux $REMOTE_V41_DIR/shards_delta40 $REMOTE_V41_DIR/out_v41"
    TMP_TAR="$(mktemp /tmp/v41_code_sync_XXXXXX.tar.gz)"
    trap 'rm -f "$TMP_TAR"' EXIT
    tar -czf "$TMP_TAR" \
      --exclude='__pycache__' \
      --exclude='*.pyc' \
      --exclude='coreml_v40_bench' \
      --exclude='coreml_v41_bench' \
      -C "$REPO_ROOT/world_model" v3_pipeline
    run_scp_to_remote "$TMP_TAR" "$REMOTE_V41_DIR/v41_code.tar.gz"
    if [[ -f "$REPO_ROOT/world_model/v3_live_audit/v40_sprint_dataset/v41_delta40_manifest.json" ]]; then
      run_scp_to_remote "$REPO_ROOT/world_model/v3_live_audit/v40_sprint_dataset/v41_delta40_manifest.json" "$REMOTE_V41_DIR/manifests/"
    fi
    run_ssh "tar -xzf $REMOTE_V41_DIR/v41_code.tar.gz -C $REMOTE_V41_DIR && rm -f $REMOTE_V41_DIR/v41_code.tar.gz"
    ;;
  launch_v41)
    echo "[V4.1 Remote] Syncing code and launching V4.1 Phase-B ($ARCH_PRESET, Ep=$EPOCHS, BS=$BATCH_SIZE, Human=${HUMAN_WEIGHT}x, AUTO_SHUTDOWN=$AUTO_SHUTDOWN)..."
    "$0" sync_code
    run_ssh "nohup bash -lc '
      set -euo pipefail
      export PYTORCH_ALLOC_CONF=expandable_segments:True
      export PYTHONUNBUFFERED=1

      V41_RAW=\"$REMOTE_V41_DIR\"
      V41_ABS=\"\${V41_RAW/#\~/\$HOME}\"
      V40_RAW=\"$REMOTE_V40_DIR\"
      V40_ABS=\"\${V40_RAW/#\~/\$HOME}\"
      BASE_125K_RAW=\"$REMOTE_BASE_125K\"
      BASE_125K_ABS=\"\${BASE_125K_RAW/#\~/\$HOME}\"
      BUNDLE_RAW=\"$REMOTE_BUNDLE_DIR\"
      BUNDLE_ABS=\"\${BUNDLE_RAW/#\~/\$HOME}\"

      OUT_DIR=\"\${V41_ABS}/out_v41\"
      LOG_FILE=\"\${OUT_DIR}/train_v41_master.log\"
      HIST_FILE=\"\${OUT_DIR}/stage2_v41_history.json\"
      NAV_CF_FILE=\"\${OUT_DIR}/v41_nav_counterfactual_report.json\"
      STATUS_FILE=\"\${OUT_DIR}/v41_run_status.json\"
      HEARTBEAT_PID=\"\"
      CLEANUP_DONE=0

      write_status() {
        local st=\"\$1\"
        local rc=\"\$2\"
        mkdir -p \"\$OUT_DIR\" 2>/dev/null || true
        cat > \"\$STATUS_FILE\" <<EOF
{
  \"stage\": \"\$st\",
  \"exit_code\": \$rc,
  \"arch_preset\": \"$ARCH_PRESET\",
  \"epochs\": $EPOCHS,
  \"hostname\": \"\$(hostname)\",
  \"updated_utc\": \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\"
}
EOF
      }

      sync_gcs() {
        if command -v gcloud >/dev/null 2>&1; then
          gcloud storage rsync --recursive --project=$GCP_PROJECT --quiet \"\$OUT_DIR\" \"$GCS_OUT_DIR/\" >/dev/null 2>&1 || true
        elif command -v gsutil >/dev/null 2>&1; then
          gsutil -m rsync -r \"\$OUT_DIR\" \"$GCS_OUT_DIR/\" >/dev/null 2>&1 || true
        fi
      }

      cleanup() {
        local rc=\$?
        if [[ \"\$CLEANUP_DONE\" == \"1\" ]]; then return; fi
        CLEANUP_DONE=1
        set +e
        if [[ -n \"\$HEARTBEAT_PID\" ]]; then kill \"\$HEARTBEAT_PID\" 2>/dev/null || true; fi
        mkdir -p \"\$OUT_DIR\" 2>/dev/null || true
        echo \"[V4.1 Remote] Finished exit_code=\$rc at \$(date -u +%FT%TZ)\" | tee -a \"\$LOG_FILE\"
        df -h / | tee -a \"\$LOG_FILE\"
        write_status \"\$([[ \$rc -eq 0 ]] && echo completed || echo failed)\" \"\$rc\"
        sync_gcs
        if [[ \"$AUTO_SHUTDOWN\" == \"1\" ]]; then
          echo \"[V4.1 Remote] AUTO_SHUTDOWN=1 -> powering off VM in 30s to prevent idle L4 GPU billing!\" | tee -a \"\$LOG_FILE\"
          sync_gcs
          sleep 30
          sudo poweroff || sudo shutdown -h now || true
        fi
      }

      trap \"exit 143\" TERM
      trap \"exit 130\" INT
      trap cleanup EXIT

      mkdir -p \"\$OUT_DIR\" \"\${V41_ABS}/aux\" \"\${V41_ABS}/shards_delta40\"
      write_status \"starting\" 0
      echo \"[V4.1 Remote] Starting at \$(date -u +%FT%TZ)\" | tee -a \"\$LOG_FILE\"
      df -h / | tee -a \"\$LOG_FILE\"

      # Periodic 120s GCS heartbeat so coordinator & red-team auditor can inspect live logs & history JSON!
      (
        while true; do
          sleep 120
          if command -v gcloud >/dev/null 2>&1; then
            [[ -f \"\$LOG_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$LOG_FILE\" \"$GCS_OUT_DIR/train_v41_master.log\" >/dev/null 2>&1 || true
            [[ -f \"\$HIST_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$HIST_FILE\" \"$GCS_OUT_DIR/stage2_v41_history.json\" >/dev/null 2>&1 || true
            [[ -f \"\$NAV_CF_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$NAV_CF_FILE\" \"$GCS_OUT_DIR/v41_nav_counterfactual_report.json\" >/dev/null 2>&1 || true
            [[ -f \"\$STATUS_FILE\" ]] && gcloud storage cp --project=$GCP_PROJECT --quiet \"\$STATUS_FILE\" \"$GCS_OUT_DIR/v41_run_status.json\" >/dev/null 2>&1 || true
          fi
        done
      ) &
      HEARTBEAT_PID=\$!

      cd \"\${V41_ABS}\"

      # Resolve VisionV31 & V4.0 Phase-A / Phase-B checkpoints (fallback fetch from GCS if absent locally)
      VIS_CKPT=\"\"
      for vc in \"\${HOME}/v3_work/v31_checkpoints/vision_v31_best.pt\" \"\${HOME}/v3_work/v3_checkpoints/vision_v31_best.pt\" \"\${V40_ABS}/vision_v31_best.pt\"; do
        if [[ -f \"\$vc\" ]]; then VIS_CKPT=\"\$vc\"; break; fi
      done
      if [[ -z \"\$VIS_CKPT\" ]]; then
        echo \"ERROR: VisionV31 checkpoint missing on VM!\" | tee -a \"\$LOG_FILE\"
        exit 3
      fi

      PHASE_A_CKPT=\"\${V40_ABS}/out_v40/wm_v40_phase_a_physrisk_best.pt\"
      if [[ ! -f \"\$PHASE_A_CKPT\" ]]; then
        mkdir -p \"\${V41_ABS}/v40_ckpts\"
        PHASE_A_CKPT=\"\${V41_ABS}/v40_ckpts/wm_v40_phase_a_physrisk_best.pt\"
        gcloud storage cp --project=$GCP_PROJECT --quiet \"$GCS_V40_RUN_DIR/wm_v40_phase_a_physrisk_best.pt\" \"\$PHASE_A_CKPT\" || \
          gcloud storage cp --project=$GCP_PROJECT --quiet \"$GCS_V40_RUN_DIR/checkpoints/wm_v40_phase_a_physrisk_best.pt\" \"\$PHASE_A_CKPT\"
      fi

      WARMSTART_PB_CKPT=\"\${V40_ABS}/out_v40/wm_v40_best.pt\"
      if [[ ! -f \"\$WARMSTART_PB_CKPT\" ]]; then
        mkdir -p \"\${V41_ABS}/v40_ckpts\"
        WARMSTART_PB_CKPT=\"\${V41_ABS}/v40_ckpts/wm_v40_best.pt\"
        gcloud storage cp --project=$GCP_PROJECT --quiet \"$GCS_V40_RUN_DIR/wm_v40_best.pt\" \"\$WARMSTART_PB_CKPT\" || \
          gcloud storage cp --project=$GCP_PROJECT --quiet \"$GCS_V40_RUN_DIR/checkpoints/wm_v40_best.pt\" \"\$WARMSTART_PB_CKPT\" || true
      fi

      # Stage 1: Streaming `v41_delta40` VisionV31 Extraction (0 GB RGB!) + Read-Only 357K `nav_cond8` Backfill
      if [[ ! -f \"\${V41_ABS}/shards_delta40/v40_meta.npz\" || ! -f \"\${V41_ABS}/aux/shard_232k_v41_aux.npz\" || ! -f \"\${V41_ABS}/aux/base_125k_v41_aux.npz\" ]]; then
        write_status \"extracting_delta40_and_backfill\" 0
        RAW_D40=\"\${V41_ABS}/raw_delta40\"
        mkdir -p \"\$RAW_D40\"
        gcloud storage rsync --recursive --project=$GCP_PROJECT --quiet \"$GCS_DELTA40_URI\" \"\$RAW_D40\" 2>&1 | tee -a \"\$LOG_FILE\"

        MANIFEST_P=\"\${RAW_D40}/v41_delta40_manifest.json\"
        if [[ ! -f \"\$MANIFEST_P\" && -f \"\${V41_ABS}/manifests/v41_delta40_manifest.json\" ]]; then
          MANIFEST_P=\"\${V41_ABS}/manifests/v41_delta40_manifest.json\"
        fi

        # Locate raw V4.0 `.actions.jsonl` files for 8D backfill of `shard_232k` (JSONL-only ~250 MB fetch if needed!)
        RAW_JSONL_DIR=\"\${V40_ABS}/raw_staging/ai_gold\"
        CLEANUP_TMP_JSONL=0
        if [[ ! -d \"\$RAW_JSONL_DIR\" ]] || ! find \"\$RAW_JSONL_DIR\" -name \"*.actions.jsonl\" -print -quit | grep -q .; then
          RAW_JSONL_DIR=\"\${V41_ABS}/tmp_v40_jsonls\"
          mkdir -p \"\$RAW_JSONL_DIR\"
          echo \"[V4.1 Remote] Fetching JSONL-only V4.0 telemetry (~250 MB) for 8D nav_cond backfill...\" | tee -a \"\$LOG_FILE\"
          gcloud storage cp --project=$GCP_PROJECT --quiet \"$GCS_V40_RAW_AI_GOLD/**/*.actions.jsonl\" \"\$RAW_JSONL_DIR/\" 2>&1 | tee -a \"\$LOG_FILE\" || true
          CLEANUP_TMP_JSONL=1
        fi

        EXTRACT_ARGS=(
          --vision-ckpt \"\$VIS_CKPT\"
          --batch-size 96
          --decode-workers 2
          --backfill-shard-dir \"\${BASE_125K_ABS}\"
          --backfill-out-npz \"\${V41_ABS}/aux/base_125k_v41_aux.npz\"
          --backfill-shard-dir \"\${V40_ABS}/shards\"
          --backfill-out-npz \"\${V41_ABS}/aux/shard_232k_v41_aux.npz\"
          --backfill-raw-dir \"\$RAW_JSONL_DIR\"
        )
        if [[ ! -f \"\${V41_ABS}/shards_delta40/v40_meta.npz\" ]]; then
          EXTRACT_ARGS+=(
            --raw-dir \"\$RAW_D40\"
            --manifest \"\$MANIFEST_P\"
            --out-dir \"\${V41_ABS}/shards_delta40\"
            --existing-v40-summary \"\${V40_ABS}/shards/pack_v40_summary.json\"
          )
        fi
        python3 -u v3_pipeline/extract_v41_delta40.py \"\${EXTRACT_ARGS[@]}\" 2>&1 | tee -a \"\$LOG_FILE\"

        [[ -f \"\${V41_ABS}/shards_delta40/extract_v41_delta40_summary.json\" ]] && \
          cp \"\${V41_ABS}/shards_delta40/extract_v41_delta40_summary.json\" \"\$OUT_DIR/\"
        # Reclaim staged raw MP4s + temp JSONLs (~1.3 GB) immediately since GCS holds canonical copies!
        rm -rf \"\$RAW_D40\"
        if [[ \"\$CLEANUP_TMP_JSONL\" == \"1\" ]]; then rm -rf \"\$RAW_JSONL_DIR\"; fi
        df -h / | tee -a \"\$LOG_FILE\"
      fi

      # Stage 2: V4.1 Phase-B Frozen-Physics Training (12 Ep, BS=48, 4.5x Human, 9-Bucket Sampler!)
      write_status \"training_v41_phaseb\" 0
      python3 -u v3_pipeline/train_v41_phaseb.py \
        --arch-preset \"$ARCH_PRESET\" \
        --shard \"\${BASE_125K_ABS}::\${V41_ABS}/aux/base_125k_v41_aux.npz\" \
        --shard \"\${V40_ABS}/shards::\${V41_ABS}/aux/shard_232k_v41_aux.npz\" \
        --shard \"\${V41_ABS}/shards_delta40\" \
        --phase-a-ckpt \"\$PHASE_A_CKPT\" \
        --warmstart-phase-b-ckpt \"\$WARMSTART_PB_CKPT\" \
        --out-dir \"\$OUT_DIR\" \
        --bundle-dir \"\${BUNDLE_ABS}\" \
        --gcs-dir \"$GCS_OUT_DIR\" \
        --epochs \"$EPOCHS\" \
        --samples-per-epoch \"$SAMPLES_PER_EPOCH\" \
        --val-max-samples \"$VAL_MAX_SAMPLES\" \
        --nav-cf-samples \"$NAV_CF_SAMPLES\" \
        --batch-size \"$BATCH_SIZE\" \
        --human-weight \"$HUMAN_WEIGHT\" \
        --lr \"$LR\" \
        --workers 6 \
        2>&1 | tee -a \"\$LOG_FILE\"

      # Stage 3: Optional Linux `.mlpackage` export if `coremltools` is installed (Mac M4 compiles final `.mlmodelc` + ANE bench!)
      if [[ -f \"\${OUT_DIR}/wm_v41_best.pt\" ]] && python3 -c \"import coremltools\" >/dev/null 2>&1; then
        write_status \"exporting_mlpackage\" 0
        python3 -u v3_pipeline/export_v41_coreml.py \
          --ckpt \"\${OUT_DIR}/wm_v41_best.pt\" \
          --arch-preset \"$ARCH_PRESET\" \
          --out-dir \"\${OUT_DIR}/coreml_v41\" \
          --skip-ane-bench \
          2>&1 | tee -a \"\$LOG_FILE\" || echo \"[V4.1 Remote][WARN] Linux mlpackage export skipped; Mac M4 will export cleanly.\" | tee -a \"\$LOG_FILE\"
      fi
    ' </dev/null >/dev/null 2>&1 & echo \"Launched V4.1 remote training PID=\$!\""
    ;;
  tail_logs)
    run_ssh "tail -n 80 -f $REMOTE_V41_DIR/out_v41/train_v41_master.log"
    ;;
  pull_artifacts)
    LOCAL_OUT="${SHIFT_ARG:-$REPO_ROOT/world_model/v41_trained}"
    mkdir -p "$LOCAL_OUT"
    [[ -n "$GCLOUD_BIN" ]] || { echo "ERROR: gcloud CLI not found!" >&2; exit 2; }
    "$GCLOUD_BIN" storage rsync --recursive --project="$GCP_PROJECT" --quiet "$GCS_OUT_DIR/" "$LOCAL_OUT/"
    echo "[V4.1 Remote] Pulled V4.1 artifacts into $LOCAL_OUT"
    ;;
  *)
    echo "Commands: vm_status | vm_start | vm_stop | preflight | sync_code | launch_v41 | tail_logs | pull_artifacts"
    ;;
esac
