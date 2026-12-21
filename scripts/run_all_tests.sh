#!/usr/bin/env bash
# Single-command pre-commit & pre-deploy verification suite for PS5 AI Studio.
# Runs ALL 5 production-linked Swift deterministic test suites + Python syntax validation.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${ROOT}/local_d1/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

echo "============================================================================"
echo "PS5 AI Studio — Full Pre-Commit Automated Test Suite"
echo "============================================================================"

echo "[1/7] Python syntax check (local_d1/server.py & scripts)..."
"$PY" -m py_compile "${ROOT}/local_d1/server.py" \
  "${ROOT}/scripts/verification/test_unified_s0_fsm.py" \
  "${ROOT}/scripts/verification/test_two_layer_intent.py" \
  "${ROOT}/scripts/verification/test_vlm_menu_catalog.py" \
  "${ROOT}/scripts/verification/test_spin_and_driving.py" \
  "${ROOT}/scripts/verification/test_guardian_and_robbery.py" \
  "${ROOT}/scripts/verification/test_golden_frame_replay.py" \
  "${ROOT}/scripts/verification/sim_driving_and_lockpick.py" \
  "${ROOT}/scripts/verification/test_swift_s0_100_tracks.py" \
  "${ROOT}/scripts/verification/sim_env_map_walk_and_drive.py" \
  "${ROOT}/scripts/verification/replay_past_gta6_env_map.py" \
  "${ROOT}/scripts/verification/sim_grid25cm_interact_and_edge.py" \
  "${ROOT}/scripts/verification/replay_past_videos_grid25cm.py"
echo "✅ Python syntax OK"

echo "[2/9] U1-U4 Lockpick / Obstacle / Wanted / Highway..."
"$PY" "${ROOT}/scripts/verification/test_unified_s0_fsm.py"

echo "[3/9] T1-T6 + 200 Scenarios Two-Layer Intent Architecture & 3-Bar HP..."
"$PY" "${ROOT}/scripts/verification/test_two_layer_intent.py"

echo "[4/9] M1-M4 VLM Menu Catalog & Slow Map Search..."
"$PY" "${ROOT}/scripts/verification/test_vlm_menu_catalog.py"

echo "[5/9] S1-S16 Spin-in-Place / Survival / Safe Driving / Police Escape Car..."
"$PY" "${ROOT}/scripts/verification/test_spin_and_driving.py"

echo "[6/9] G1-G40 + C1-C24 PS5 Session Guardian / CleanSellCar Regressions..."
"$PY" "${ROOT}/scripts/verification/test_guardian_and_robbery.py"

echo "[7/9] R1-R8 Real PS5 GTA 6 Screenshot Golden-Frame Shadow Replay (Production Swift)..."
"$PY" "${ROOT}/scripts/verification/test_golden_frame_replay.py"

echo "[8/9] SIM_LP (100 Trials) + SIM_D1..D4 Closed-Loop 2D Driving & Lockpick Physics Simulator..."
"$PY" "${ROOT}/scripts/verification/sim_driving_and_lockpick.py"

echo "[9/10] SIM_S0_100 Production Swift S0 100-Random-Track Verification (60Hz Inertia + 15Hz Lag + 1s Sightline + ±3.2m)..."
"$PY" "${ROOT}/scripts/verification/test_swift_s0_100_tracks.py"

echo "[10/11] SIM_ENV_100 Unified Semantic Environment Map + Walking & Driving S0 (50+50 Benchmark)..."
"$PY" "${ROOT}/scripts/verification/sim_env_map_walk_and_drive.py" --no-video

echo "[11/12] SIM_GRID_25CM 25cm Dual-Freq Cell Grid + 4-Pillar Physical Self-Scoring (30/30 Benchmark)..."
"$PY" "${ROOT}/scripts/verification/sim_grid25cm_interact_and_edge.py" --no-video

echo "[12/12] PhysicalWaterReferee Production Swift Verification (Dry/GPS/BlueWall/Bridge vs Real Harbor)..."
"$PY" "${ROOT}/scripts/verification/test_physical_water_referee.py"

echo "============================================================================"
echo "🎉 ALL 11 AUTOMATED VERIFICATION SUITES PASSED!"
echo "============================================================================"
