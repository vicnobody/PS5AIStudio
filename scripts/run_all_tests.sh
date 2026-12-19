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

echo "[1/6] Python syntax check (local_d1/server.py & scripts)..."
"$PY" -m py_compile "${ROOT}/local_d1/server.py" \
  "${ROOT}/scripts/verification/test_unified_s0_fsm.py" \
  "${ROOT}/scripts/verification/test_two_layer_intent.py" \
  "${ROOT}/scripts/verification/test_vlm_menu_catalog.py" \
  "${ROOT}/scripts/verification/test_spin_and_driving.py" \
  "${ROOT}/scripts/verification/test_guardian_and_robbery.py"
echo "✅ Python syntax OK"

echo "[2/6] U1-U4 Lockpick / Obstacle / Wanted / Highway..."
"$PY" "${ROOT}/scripts/verification/test_unified_s0_fsm.py"

echo "[3/6] T1-T6 + 200 Scenarios Two-Layer Intent Architecture & 3-Bar HP..."
"$PY" "${ROOT}/scripts/verification/test_two_layer_intent.py"

echo "[4/6] M1-M4 VLM Menu Catalog & Slow Map Search..."
"$PY" "${ROOT}/scripts/verification/test_vlm_menu_catalog.py"

echo "[5/6] S1-S10 Spin-in-Place / Survival / Safe Driving / Police Escape Car..."
"$PY" "${ROOT}/scripts/verification/test_spin_and_driving.py"

echo "[6/6] G1-G9 PS5 Session Guardian / Strict Cash OCR / VLM Map Regressions..."
"$PY" "${ROOT}/scripts/verification/test_guardian_and_robbery.py"

echo "============================================================================"
echo "🎉 ALL 6 AUTOMATED VERIFICATION SUITES PASSED!"
echo "============================================================================"
