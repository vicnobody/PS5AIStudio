# PS5 AI Studio — Overnight `/goal` Experiment Log (`偷車 → 開車 → 賣車`)

> Live multi-trial exploration log maintained by `mission-rule-tuner` with independent zero-hallucination visual + telemetry audits from `strict-video-auditor` and live PS5 execution by `explorer-driver` / `live-ps5-driver-2`.
>
> **Safety invariants**: `vlmAssistEnabled: false`, 0% AI HUD native Swift `V3LiveClipRecorder` H.264 (`clips_native/`), User Protected Saves (Load Slot 1 autosave + Load Slots 7..13 `26/12/22 14:42` and older) 100% untouched.

## Verified Pre-Overnight Baseline Trials (Steps 1–4)

| Trial | Clip ID | Duration / FPS | Stages Reached | Visual Outcome | Root Cause(s) | JS Fix Applied | Training Value |
|---|---|---|---|---|---|---|---|
| B1 | `20261224_192415_step1_native_recorder_smoke` | 4.90s / 10 FPS (50f) | Step 1 smoke | Clean 0%-HUD H.264 native capture, `on_foot` night walk, `stepMode` stopped AI cleanly (`aiRunning=false`) | Baseline recorder verification PASS | Aligned `replay_telemetry_rules.mjs` & `golden_save_ab_runner.py` `.finalizing` guard | **LOW** (50f smoke baseline) |
| B2 | `20261224_201428_step4_steal_black_suv_and_drive_native` | 22.0s / 10 FPS (220f) | Stage 1 approach | Jason walked backward away from SUV when `mlAct` near zero | `steal_and_sell_car.js` hardcoded `act.ly = +0.65` (inverted stick polarity) | Fixed `act.ly = -0.65` (negative = forward) + unit test | **MEDIUM** (on-foot approach polarity regression sample) |
| B3 | `20261224_202410_step4_steal_and_drive_11p8s_native` | 30.0s / 10 FPS (300f) | Stage 1–2 | Sunlit manhole false-triggered `qte_lockpick` (`weakScore=0.58`), spinning camera | `weakScore=0.58` too low on sunlit asphalt; no multi-frame confirmation | Raised `weakScore: 0.66`, `fineScore: 0.74` + `confirmFrames: 2` in `qte_lockpick.js`; `settle_sec: 27.0` | **HIGH** (hard negative specular asphalt + 180f Option A replay divergence) |
| B4 | `20261224_211349_step2_steal_truck_live_native` | 16.1s / 10 FPS (161f) | Stage 2 truck door | Locked Express Cargo truck had disabled `△ 複製鑰匙` + active `□ 破窗`; `steal_car` waited 12s in `qte_lockpick` | No `□ 破窗` fallback or `○` circle-mash hotwire QTE | Added `breakWindowFallback` (`square` 1.4s) + fast `circle` mash (`0.08s/0.06s`) in `k3_hotwire` + `steal_cancel_lockpick` | **HIGH** (locked truck prompt + break-window discovery) |
| B5 | `20261224_214020_step2_steal_coupe_patched_native` | 24.0s / 10 FPS (241f) | Stage 2 -> `in_vehicle` | Daylight `(R)` lockpick completed on locked `亞班尼 V-STR` (0 stars), boarded cleanly at `t=9.99s` | Brief stationary S1 `on_foot` flicker at `f=191..230` (40f) while seated | Exported `f=191..230` as `s1_flicker_anomaly` (`groundTruthS1Hint: "in_vehicle"`) | **HIGH** (65f daylight lockpick QTE + 40f exact S1 flicker) |
| B6 | `20261224_224535` / `224628` (`step3_opt_a_toggle_ab_native`) | 12.0s × 2 / 30 FPS (361f / 360f) | Step 3 same-save reload A/B | Identical Slot 2 reload; ON `div=33` (`pos:upper_hood_brake/pullout/ood_caution`) vs OFF `div=0` | GTA VI respawns Jason `on_foot` on manual save reload | Confirmed toggle ON/OFF parity; needed moving `in_vehicle` pair | **MEDIUM** (paired 30 FPS same-spawn ON/OFF baseline) |
| B7 | `20261224_231611` / `231624` (`step3_verified_moving_ab_native`) | 12.0s × 2 / 30 FPS (361f / 360f) | Step 3 moving `in_vehicle` A/B | Sage-green Pfister Astron visibly driving SW 5th Ave in BOTH clips (0 stars); ON `div=210` (`pos:drop_phantom_l2=130`, `pos:ood_caution=117`, `pos:cruise_floor=11`, `pos:crash_cut_brake=6`) vs OFF `div=0` | Clean moving A/B **PASS** (`mot p50=7.75` ON / `6.70` OFF) | Verified Option A 5 rules live at 30 FPS | **HIGH** (210f live DAgger corrections + 360f clean 30 FPS moving driving) |
| B8 | `20261224_232537_step4_e2e_blacksuv_steal_and_drive_30fps` | 30.0s / 30 FPS (900f) | Stage 2 pure-red lockpick -> Stage 3 | `LOCKPICK_HOT_RED_SIG` (`hold_peak=99f`) silently unlocked black `威皮 峻嶺` at `00:03` (0 stars), handed off to Stage 3 at `f=259` | `(R)` ignition icon stayed on roof; 25 `on_foot` flicker frames exited Stage 3 at `f=287` | Added `exitOnFootFrames` debounce (`25` default, configurable) in `opt_a_toggle_shield.js` & `steal_and_sell_car.js` | **HIGH** (99f pure-red lockpick hold + Stage 2->3 transition) |
| B9 | `20261224_234432_step4_white_pfister_steal_and_sell_full20s_30fps` | 20.0s / 30 FPS (601f) | Stage 3 continuous 20s drive | White Pfister Astron drove multi-block to `I-97 / Downtown`; **`fsmActive=601/601` (100%)**, `div=306/601` (`pos:drop_phantom_l2=264`) | Survived 106 `on_foot` S1 flicker frames; 1 wanted star active; did not enter Pay 'n' Spray yet | Proved `driveExitOnFootFrames` completely eliminates premature Stage 3 aborts | **HIGH** (306f DAgger corrections + 106f high-speed S1 flicker stress data) |

---

## Overnight Multi-Trial Exploration Runs (`explorer-driver` 30 FPS Loop)

| Trial # | Clip ID | Duration / FPS | Stages Reached | Visual Outcome | Root Cause(s) | JS Fix Applied | Training Value |
|---|---|---|---|---|---|---|---|
| *(awaiting Trial #1 from `explorer-driver` + `strict-video-auditor`)* | — | — | — | — | — | — | — |

---

## Golden Save Audit Status

- **Golden Save #1 (`ai_locked_car_door`)**: Load Slot 2 -> shifted to Slot 3 (`26/12/24 21:12`, overwrote AI Slot 6 `26/12/22 14:52`) — **PASS** (`save_audit/save1_pre_hud_2112.jpg`, `save1_list_2112.jpg`).
- **Golden Save #2 (`ai_in_vehicle_fixture`)**: Load Slot 2 (`26/12/24 22:44`, overwrote AI Slot 6 `26/12/22 14:53`) — **PASS** (`save_audit/save2_pre_hud_2243.jpg`, `save2_pre_confirm_row5_2243.jpg`, `save2_list_2244.jpg`).
- **Golden Save #3 (`ai_paynspray_entrance`)**: Pending overnight `explorer-driver` discovery (next writable AI slot: Row 5 / Load Slot 6 `26/12/22 14:54`).
- **User Protected Saves (Load Slot 1 autosave + Load Slots 7..13 `26/12/22 14:42` and older)**: **100% UNTOUCHED**.
