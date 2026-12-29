# PS5AIStudio Permanent Offline Safety Lint Gate

This project enforces four binding, non-negotiable engineering gates on every FSM, BEV, Audio, Vision, and SwiftUI change before any commit, hot-reload, or PS5 live deployment.

## Gate 1 — Single Choke Point (Zero Safety Bypasses)
- **Hard Hardware Safety (`config/fsm/static_guards.js`)**: Every emitted controller action MUST pass through `static_guards.js` guaranteeing **`0.0000%` simultaneous `r2 + l2`**, strict **`K6` context button mask**, and **`0` NaN/Inf**. Never modify `static_guards.js` without an explicit audited requirement.
- **Final-Stage BEV Safety CBF (`computeFinalBevSafetyCBF`)**: Every forward driving and getaway skill (`opt_a_toggle_shield.js`, `steal_and_sell_car.js` `pos:steal_getaway`, etc.) MUST route its final action through `computeFinalBevSafetyCBF` so no fallback or cruise-floor rule can ever re-inject throttle into a blocked obstacle (`blk < 5.5m & r2 >= 0.45` = `0`, `blk < 2.25m & r2 > 0.01` = `0`).

## Gate 2 — Mandatory Offline Safety Lint (`./scripts/offline_safety_lint.sh`)
- Before **ANY** commit, FSM hotload, or PS5 live deploy, run:
  ```bash
  ./scripts/offline_safety_lint.sh
  ```
  (Use `--fsm-only` for pure `config/fsm/` edits, `--swift-only` for pure Swift/Metal edits, and `--full-swift` before Release builds.)
- Exit code **MUST be `0` (`0` failures)** across:
  1. `node --check config/fsm/*.js` + `static_guards.js` untouched check.
  2. `node config/fsm/verify_all_fsm_rules.mjs` (all FSM invariant unit tests).
  3. `node config/fsm/crash_regression_gate.mjs` (all version-controlled real-PS5 crash/stall blacklist fixtures).
  4. Static UI hygiene check: **`0` `.pickerStyle(.segmented)`** in executable `Sources/PS5GeminiAgent/` (prevents macOS Tahoe `NSSegmentedControl` crash).
  5. `RealFrameOfflineLintTests` + Metal BEV V3.5b + Audio V3.4 offline tests (real PS5 720p JPGs -> CoreML `VisionV31` DepthV2 -> Metal `BEV V3.5b`, verifying `bevGpuMs <= 2.5 ms`, `0` NaN, strict `highSpeedVeto`, `0` stationary parallax flood, clean open-road clearance, and real 2-frame `Plane + Parallax` fence/wall detection).

## Gate 3 — Post-Epoch Pit Stop Iron-Gate Loop (Every Real Failure Becomes a Permanent Fixture)
- After **EVERY** live PS5 epoch's Pit Stop audit, if **ANY** new real driving crash, wall-corner/enclosed-lot trap, or BEV/audio false positive occurred:
  1. **STOP — Do NOT launch the next epoch yet.**
  2. Extract its compact real telemetry slice into `config/fsm/fixtures/real_crash_blacklist/` (`.jsonl.gz`) and/or its compact real 720p frame slice into `Tests/PS5GeminiAgentTests/Fixtures/real_bev_frames/`.
  3. Add a failing regression assertion to `config/fsm/crash_regression_gate.mjs` or `RealFrameOfflineLintTests.swift` so `./scripts/offline_safety_lint.sh` reproduces the failure offline.
  4. Fix the root cause until `./scripts/offline_safety_lint.sh` returns **`0` (ALL GREEN)** and passes independent Red-Team audit.
  5. **ONLY THEN** deploy and start the next live PS5 epoch.

## Gate 4 — No Blind Looping + Mandatory Dual-Deploy
- Always inspect the 1st live epoch honestly (visual `3×2` frame grids + telemetry) before running additional epochs; if a systemic issue appears, stop and lock a fixture + fix into Gate 3 first.
- After every Release build (`nice -n 15 swift build -c release --disable-sandbox -j 4`), **ALWAYS dual-deploy** to BOTH app bundles and verify identical executable SHA-256:
  ```bash
  ./scripts/deploy_app.sh
  ./scripts/deploy_app.sh "/Applications/PS5 AI Studio.app"
  ```
