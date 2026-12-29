#!/usr/bin/env bash
# offline_safety_lint.sh — Unified Fast Offline Safety Lint Gate for PS5AIStudio
# ==============================================================================
# Runs offline before ANY commit, FSM hotload, or PS5 deploy (zero PS5 needed!):
#   Layer 1 (FSM):
#     - `node --check config/fsm/*.js`
#     - `config/fsm/static_guards.js` untouched check (override: `--allow-static-guards`)
#     - `node config/fsm/verify_all_fsm_rules.mjs` (606+ FSM invariant unit tests)
#     - `node config/fsm/crash_regression_gate.mjs` (real PS5 crash/stall blacklist replay)
#   Layer 2 (Swift / Metal / Real-Frame BEV / Audio / UI Hygiene):
#     - Static grep: `0` `.pickerStyle(.segmented)` in executable `Sources/PS5GeminiAgent/`
#     - Incremental debug test build + `ps5_run_offline_lint_tests()` (18 targeted real-frame
#       BEV V3.5b + Metal benchmark + Audio V3.4 + UI hygiene tests in ~8-12s; or `--full-swift`
#       to execute all 65+ tests via `ps5_run_all_tests()`).
#
# Usage:
#   ./scripts/offline_safety_lint.sh                  # --all (FSM + fast Swift/Metal lint)
#   ./scripts/offline_safety_lint.sh --fsm-only       # FSM syntax + rules + crash blacklist only
#   ./scripts/offline_safety_lint.sh --swift-only     # UI hygiene + real-frame BEV + Metal/Audio
#   ./scripts/offline_safety_lint.sh --full-swift     # Run full 65-test Swift suite instead of fast 18
#   ./scripts/offline_safety_lint.sh --allow-static-guards

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

RUN_FSM=1
RUN_SWIFT=1
FULL_SWIFT=0
ALLOW_STATIC_GUARDS=0

for arg in "$@"; do
  case "${arg}" in
    --all)
      RUN_FSM=1
      RUN_SWIFT=1
      ;;
    --fsm-only)
      RUN_FSM=1
      RUN_SWIFT=0
      ;;
    --swift-only)
      RUN_FSM=0
      RUN_SWIFT=1
      ;;
    --full-swift)
      FULL_SWIFT=1
      ;;
    --allow-static-guards)
      ALLOW_STATIC_GUARDS=1
      ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown flag '${arg}'. Use --all, --fsm-only, --swift-only, --full-swift, or --allow-static-guards." >&2
      exit 2
      ;;
  esac
done

START_EPOCH=$(python3 -c 'import time; print(f"{time.time():.3f}")')
PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
SUMMARY_ROWS=()

record_check() {
  local name="$1"
  local status="$2"
  local detail="$3"
  SUMMARY_ROWS+=("${status}|${name}|${detail}")
  case "${status}" in
    PASS) PASS_COUNT=$((PASS_COUNT + 1)) ;;
    FAIL) FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
    SKIP) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
  esac
}

run_step() {
  local name="$1"
  shift
  local t0
  t0=$(python3 -c 'import time; print(f"{time.time():.3f}")')
  echo ""
  echo ">>> [${name}]"
  if "$@"; then
    local dt
    dt=$(python3 -c "import time; print(f'{time.time() - ${t0}:.2f}s')")
    echo "✅ PASS [${name}] (${dt})"
    record_check "${name}" "PASS" "${dt}"
    return 0
  else
    local rc=$?
    local dt
    dt=$(python3 -c "import time; print(f'{time.time() - ${t0}:.2f}s')")
    echo "❌ FAIL [${name}] (exit=${rc}, ${dt})"
    record_check "${name}" "FAIL" "exit=${rc} (${dt})"
    return 1
  fi
}

echo "======================================================================"
echo " PS5AIStudio Offline Safety Lint Gate"
echo " Repo: ${REPO_ROOT}"
echo " Mode: FSM=${RUN_FSM} SWIFT=${RUN_SWIFT} FULL_SWIFT=${FULL_SWIFT}"
echo "======================================================================"

# ----------------------------------------------------------------------
# Layer 1: FSM Static & Real-Crash Blacklist Gate
# ----------------------------------------------------------------------
if [[ "${RUN_FSM}" -eq 1 ]]; then
  run_step "FSM JS Syntax (node --check)" bash -c '
    for f in config/fsm/*.js; do
      node --check "$f" || exit 1
    done
    echo "Checked $(ls -1 config/fsm/*.js | wc -l | tr -d " ") FSM JS files."
  ' || true

  if [[ "${ALLOW_STATIC_GUARDS}" -eq 1 ]]; then
    echo ""
    echo ">>> [Static Guards Untouched]"
    echo "⏭️ SKIP (--allow-static-guards override set)"
    record_check "Static Guards Untouched" "SKIP" "--allow-static-guards"
  else
    run_step "Static Guards Untouched (config/fsm/static_guards.js)" bash -c '
      if ! git diff --quiet HEAD -- config/fsm/static_guards.js; then
        echo "ERROR: config/fsm/static_guards.js has uncommitted modifications! Pass --allow-static-guards only for audited K6/r2+l2 guard changes." >&2
        git diff --stat HEAD -- config/fsm/static_guards.js >&2
        exit 1
      fi
      echo "config/fsm/static_guards.js clean (0 diffs vs HEAD)."
    ' || true
  fi

  run_step "FSM Unit Invariants (verify_all_fsm_rules.mjs)" node config/fsm/verify_all_fsm_rules.mjs || true

  if [[ -f "config/fsm/crash_regression_gate.mjs" ]]; then
    run_step "FSM Real-Crash Blacklist (crash_regression_gate.mjs)" node config/fsm/crash_regression_gate.mjs || true
  else
    echo ""
    echo ">>> [FSM Real-Crash Blacklist (crash_regression_gate.mjs)]"
    echo "⚠️  SKIP: config/fsm/crash_regression_gate.mjs not present yet (Layer 1 pending)."
    record_check "FSM Real-Crash Blacklist" "SKIP" "file not yet present"
  fi
fi

# ----------------------------------------------------------------------
# Layer 2: Swift / Metal / Real-Frame BEV / Audio / UI Hygiene Gate
# ----------------------------------------------------------------------
if [[ "${RUN_SWIFT}" -eq 1 ]]; then
  run_step "UI Hygiene (0 .pickerStyle(.segmented) in Sources/)" python3 - << 'PYEOF'
import os, re, sys

root = "Sources/PS5GeminiAgent"
violations = []
scanned = 0
for dp, _, fns in os.walk(root):
    for fn in sorted(fns):
        if not fn.endswith(".swift"):
            continue
        scanned += 1
        path = os.path.join(dp, fn)
        txt = open(path, encoding="utf-8").read()
        # Strip /* ... */ block comments preserving line counts
        def _blank_block(m):
            return "\n" * m.group(0).count("\n")
        txt_nc = re.sub(r"/\*.*?\*/", _blank_block, txt, flags=re.S)
        for lineno, line in enumerate(txt_nc.splitlines(), 1):
            code = line.split("//", 1)[0]
            if ".pickerStyle(.segmented)" in code:
                violations.append(f"{path}:{lineno}: {line.strip()}")

print(f"Scanned {scanned} Swift files under {root}; violations={len(violations)}")
if violations:
    for v in violations:
        print("  VIOLATION:", v, file=sys.stderr)
    sys.exit(1)
PYEOF
  if [[ $? -ne 0 ]]; then :; fi

  run_step "Swift Debug Test Build (nice -n 15 -j 4)" nice -n 15 swift build --build-tests --disable-sandbox -j 4 || true

  TEST_BIN=".build/debug/PS5GeminiAgentPackageTests.xctest/Contents/MacOS/PS5GeminiAgentPackageTests"
  if [[ -f "${TEST_BIN}" ]]; then
    if [[ "${FULL_SWIFT}" -eq 1 ]]; then
      SWIFT_SYM="ps5_run_all_tests"
      SWIFT_LABEL="Swift Full Test Suite (ps5_run_all_tests)"
    else
      SWIFT_SYM="ps5_run_offline_lint_tests"
      SWIFT_LABEL="Swift Real-Frame BEV + Metal + Audio Lint (ps5_run_offline_lint_tests)"
    fi
    run_step "${SWIFT_LABEL}" python3 -c "
import ctypes, sys
lib = ctypes.CDLL('${TEST_BIN}')
fn = getattr(lib, '${SWIFT_SYM}')
fn.restype = ctypes.c_int32
rc = fn()
sys.exit(int(rc))
" || true
  else
    echo "❌ FAIL: Test binary missing at ${TEST_BIN}"
    record_check "Swift Test Execution" "FAIL" "binary missing"
  fi
fi

# ----------------------------------------------------------------------
# Final Summary Table
# ----------------------------------------------------------------------
TOTAL_DT=$(python3 -c "import time; print(f'{time.time() - ${START_EPOCH}:.2f}s')")
echo ""
echo "======================================================================"
printf " %-6s | %-52s | %s\n" "STATUS" "GATE CHECK" "DETAIL"
echo "----------------------------------------------------------------------"
for row in "${SUMMARY_ROWS[@]}"; do
  IFS='|' read -r st nm dt <<< "${row}"
  case "${st}" in
    PASS) icon="✅ PASS" ;;
    FAIL) icon="❌ FAIL" ;;
    SKIP) icon="⏭️ SKIP" ;;
    *)    icon="${st}" ;;
  esac
  printf " %-6s | %-52s | %s\n" "${icon}" "${nm}" "${dt}"
done
echo "----------------------------------------------------------------------"
echo " TOTAL: ${PASS_COUNT} passed, ${FAIL_COUNT} failed, ${SKIP_COUNT} skipped | Elapsed: ${TOTAL_DT}"
echo "======================================================================"

if [[ "${FAIL_COUNT}" -gt 0 ]]; then
  exit 1
fi
exit 0
