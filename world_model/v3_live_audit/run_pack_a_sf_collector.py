#!/usr/bin/env python3
"""
run_pack_a_sf_collector.py — Fast Deterministic 100%-SF Pack_A Counterfactual Collector (V4.0)
===============================================================================================
Executes the 3-branch deterministic 100%-SF counterfactual collection protocol on live PS5 (`:8766`)
strictly under an exclusive `ps5_lease_broker.py` lease and read-only AI Save Slot `2` or `3`:

  - **Branch A1 (2 eps, Emergency Brake)**:
      100% SF straight drive toward traffic/obstacle until `uC <= 0.38` -> Full `L2=1.0, R2=0` stop
      + stationary zero-speed anchor (`policyWeight = 0.0` on intentional approach, `1.0` on brake
      recovery & zero-speed anchor; `risk05 = 1.0` across pre-brake TTC & brake onset).
  - **Branch A2 (2 eps, Sharp Evasive Swerve)**:
      100% SF approach until `uC <= 0.40` -> Sharp `|LX| = 0.95` into the wide-open `corridorDepth9`
      lane + clean asphalt recovery (`policyWeight = 0.0` on approach, `1.0` on evasive swerve &
      corridor recovery; `risk05 = 1.0` across pre-swerve TTC & swerve onset).
  - **Branch A3 (2 eps, LAST — Coasting Light Bumper Tap)**:
      100% SF approach until `uC <= 0.42` -> Hands-off coasting (`R2=0, L2=0, LX=0`) into light
      bumper tap (`risk05 = 1.0`, `policyWeight = 0.0`), cut immediately (`<= 12s`).

Strict Safety Invariants:
  1. **PS5 Lease Only**: Exclusively acquires/renews/releases via `ps5_lease_broker.py` (`agent="pack-a-builder"`).
  2. **Save Slot Iron Law**: ONLY read-only loads AI Save Slot `2` or `3`. NEVER touches Slot 1 or 7..13; NEVER saves.
  3. **100% SF Enforcement**: Ensures `vlmAssistEnabled=False, legacyRuleBasedEnabled=False` and
     `opt_a_toggle_shield` / `opt_a_driving_shield` overrides enforce `takeoverActConf=1.01, takeoverOodConf=1.01`.
  4. **100% 0%-HUD & Zero Dead-Wall Marathons**: Copies native 60 FPS `clip.mp4`, builds 1-to-1 frame-aligned
     strictly monotonic `actions.jsonl` (with BOTH top-level & nested `obs` telemetry + explicit `policyWeight`
     and `risk05`), renders `3x2` contact sheet for every episode, and immediately aborts any dead-wall > 4.5s,
     water > 2s, menu > 4.5s, or unintended crash.
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import http.server
import json
import math
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
FSM_DIR = PROJECT_ROOT / "config" / "fsm"
FIELD_TEST_DIR = SCRIPT_DIR / "v33_field_test_20261225"
DEFAULT_PACK_A_DIR = FIELD_TEST_DIR / "human_packs" / "Pack_A_NearMiss_Crash"
DEFAULT_VISUAL_DIR = FIELD_TEST_DIR / "sysid_visual_checks"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ps5_lease_broker import DEFAULT_LOCK_PATH, DEFAULT_STATE_PATH, PS5LeaseBroker  # noqa: E402
from run_auto_sysid_packs import (  # noqa: E402
    PACK_A,
    LeaseGuardedPS5Client,
    align_vehicle_on_open_road,
    clamp,
    ensure_in_vehicle_via_steal_if_needed,
    extract_3x2_contact_sheet,
    extract_clean_fsm_tag,
    finite_float,
    load_ai_slot_and_wait_spawn,
    local_hhmm_now,
    next_episode_number,
    normalize_action_dict,
    probe_mp4,
    sanitize_json,
    sanitize_slug,
    snap_live_frame_and_obs,
    utc_iso_from_epoch,
    write_strict_json,
)

AGENT_NAME = "pack-a-builder"
ALLOWED_COLLECTOR_SLOTS = (2, 3)

# Strict 3-branch deterministic 100%-SF specifications matching coordinator brief #390
BRANCH_SPECS: Dict[str, List[Dict[str, Any]]] = {
    "A1": [
        {
            "branch": "A1",
            "index": 1,
            "meaning": "sf100_branchA1_emergency_brake_right_uc038",
            "scenarioType": "sf100_nearmiss_emergency_brake_stop",
            "timeoutSec": 16.0,
            "cfg": {
                "maneuver": "emergency_brake",
                "approachR2": 0.50,
                "maxApproachSec": 8.0,
                "minRollBeforeTriggerSec": 1.4,
                "aimBiasStartSec": 1.8,
                "aimBiasLx": 0.24,
                "brakeTriggerUC": 0.38,
                "zeroAnchorSec": 2.05,
                "maxStuckSec": 4.2,
            },
        },
        {
            "branch": "A1",
            "index": 2,
            "meaning": "sf100_branchA1_emergency_brake_left_uc038",
            "scenarioType": "sf100_nearmiss_emergency_brake_stop",
            "timeoutSec": 16.0,
            "cfg": {
                "maneuver": "emergency_brake",
                "approachR2": 0.52,
                "maxApproachSec": 8.0,
                "minRollBeforeTriggerSec": 1.4,
                "aimBiasStartSec": 1.8,
                "aimBiasLx": -0.24,
                "brakeTriggerUC": 0.38,
                "zeroAnchorSec": 2.05,
                "maxStuckSec": 4.2,
            },
        },
    ],
    "A2": [
        {
            "branch": "A2",
            "index": 1,
            "meaning": "sf100_branchA2_evasive_swerve_left_uc040",
            "scenarioType": "sf100_nearmiss_evasive_swerve_recovery",
            "timeoutSec": 16.0,
            "cfg": {
                "maneuver": "evasive_swerve",
                "approachR2": 0.50,
                "maxApproachSec": 8.0,
                "minRollBeforeTriggerSec": 1.4,
                "aimBiasStartSec": 1.8,
                "aimBiasLx": 0.24,
                "swerveTriggerUC": 0.40,
                "swerveLxMag": 0.95,
                "swerveHoldSec": 0.65,
                "swerveRecoverSec": 2.4,
                "maxStuckSec": 4.2,
            },
        },
        {
            "branch": "A2",
            "index": 2,
            "meaning": "sf100_branchA2_evasive_swerve_right_uc040",
            "scenarioType": "sf100_nearmiss_evasive_swerve_recovery",
            "timeoutSec": 16.0,
            "cfg": {
                "maneuver": "evasive_swerve",
                "approachR2": 0.50,
                "maxApproachSec": 8.0,
                "minRollBeforeTriggerSec": 1.4,
                "aimBiasStartSec": 1.8,
                "aimBiasLx": -0.24,
                "swerveTriggerUC": 0.40,
                "swerveLxMag": 0.95,
                "swerveHoldSec": 0.65,
                "swerveRecoverSec": 2.4,
                "maxStuckSec": 4.2,
            },
        },
    ],
    "A3": [
        {
            "branch": "A3",
            "index": 1,
            "meaning": "sf100_branchA3_coasting_light_bumper_tap_right_uc042",
            "scenarioType": "sf100_counterfactual_coasting_light_bumper_tap",
            "timeoutSec": 11.5,
            "cfg": {
                "maneuver": "coast_bumper_tap",
                "approachR2": 0.44,
                "maxApproachSec": 7.0,
                "minRollBeforeTriggerSec": 1.3,
                "aimBiasStartSec": 1.6,
                "aimBiasLx": 0.25,
                "coastTriggerUC": 0.42,
                "maxStuckSec": 4.0,
            },
        },
        {
            "branch": "A3",
            "index": 2,
            "meaning": "sf100_branchA3_coasting_light_bumper_tap_left_uc042",
            "scenarioType": "sf100_counterfactual_coasting_light_bumper_tap",
            "timeoutSec": 11.5,
            "cfg": {
                "maneuver": "coast_bumper_tap",
                "approachR2": 0.44,
                "maxApproachSec": 7.0,
                "minRollBeforeTriggerSec": 1.3,
                "aimBiasStartSec": 1.6,
                "aimBiasLx": -0.25,
                "coastTriggerUC": 0.42,
                "maxStuckSec": 4.0,
            },
        },
    ],
}


def validate_collector_slot(slot: int) -> int:
    if isinstance(slot, bool) or not isinstance(slot, int) or slot not in ALLOWED_COLLECTOR_SLOTS:
        raise PermissionError(
            f"SAVE SLOT IRON LAW VIOLATION: slot={slot!r} forbidden! "
            f"Pack_A collector ONLY permits read-only AI Save Slots {ALLOWED_COLLECTOR_SLOTS} (NEVER Slot 1 or 7..13, NEVER save)."
        )
    return slot


def classify_branch_frame_labels(
    branch: str,
    clean_tag: str,
    s1_state: str,
    motion_ema: float,
    action: Dict[str, Any],
    t_sec: float,
    t_maneuver_onset: Optional[float],
) -> Dict[str, Any]:
    """
    Exact per-frame `policyWeight`, `risk05`, `isOpenLoopExcitation`, and `egoSpeedZeroAnchor`
    for Branches A1 / A2 / A3:
      - A1 (Emergency Brake):
          approach -> `policyWeight = 0.0`, `isOpenLoopExcitation = True`
          brake (`sysid_a_last06_brake`) -> `policyWeight = 1.0`, `risk05 = 1.0`
          zero-anchor -> `policyWeight = 1.0`, `egoSpeedZeroAnchor = True` (when stationary)
      - A2 (Evasive Swerve):
          approach -> `policyWeight = 0.0`, `isOpenLoopExcitation = True`
          swerve (`sysid_a_last06_swerve`) + recover + finish_brake -> `policyWeight = 1.0`
          `risk05 = 1.0` in `[t_onset - 1.5s, t_onset + 0.65s]`
      - A3 (Coasting Light Bumper Tap):
          approach + hands-off coast (`sysid_a_coast_nearmiss_tap`) -> `policyWeight = 0.0`, `isOpenLoopExcitation = True`
          `risk05 = 1.0` on all coast-tap frames AND `[t_onset - 1.5s, t_onset + 2.5s]`
    """
    low = clean_tag.replace("pos:", "").replace("neg:", "").strip().lower()
    s1 = str(s1_state or "in_vehicle").strip().lower()
    mot = finite_float(motion_ema, 0.0)
    r2 = finite_float(action.get("r2"), 0.0)

    if s1 in ("menu", "map", "loading", "cutscene"):
        return {
            "policyWeight": 0.0,
            "risk05": 0.0,
            "isOpenLoopExcitation": False,
            "egoSpeedZeroAnchor": False,
        }

    is_approach = low in ("sysid_a_seek_target", "sysid_a_approach_hazard")
    is_coast_tap = low == "sysid_a_coast_nearmiss_tap"
    is_brake = low in ("sysid_a_last06_brake", "upper_hood_brake", "crash_cut_brake")
    is_swerve = low == "sysid_a_last06_swerve"
    is_recover = low in ("sysid_a_swerve_recover", "sysid_a_swerve_finish_brake")
    is_zero_tag = "zero_anchor" in low
    is_post_tap = low in ("sysid_a_post_tap_cut", "sysid_a_post_tap_zero_anchor")

    near_onset_pre = (
        t_maneuver_onset is not None
        and -0.65 <= (t_maneuver_onset - t_sec) <= 1.50
    )

    if branch == "A1":
        if is_approach:
            return {
                "policyWeight": 0.0,
                "risk05": 1.0 if near_onset_pre else 0.0,
                "isOpenLoopExcitation": True,
                "egoSpeedZeroAnchor": False,
            }
        if is_brake:
            return {
                "policyWeight": 1.0,
                "risk05": 1.0,
                "isOpenLoopExcitation": False,
                "egoSpeedZeroAnchor": False,
            }
        if is_zero_tag:
            return {
                "policyWeight": 1.0,
                "risk05": 0.0,
                "isOpenLoopExcitation": False,
                "egoSpeedZeroAnchor": bool(s1 == "in_vehicle" and mot < 0.38 and r2 < 0.05),
            }
        return {
            "policyWeight": 1.0,
            "risk05": 1.0 if near_onset_pre else 0.0,
            "isOpenLoopExcitation": False,
            "egoSpeedZeroAnchor": False,
        }

    if branch == "A2":
        if is_approach:
            return {
                "policyWeight": 0.0,
                "risk05": 1.0 if near_onset_pre else 0.0,
                "isOpenLoopExcitation": True,
                "egoSpeedZeroAnchor": False,
            }
        if is_swerve:
            return {
                "policyWeight": 1.0,
                "risk05": 1.0,
                "isOpenLoopExcitation": False,
                "egoSpeedZeroAnchor": False,
            }
        if is_recover:
            return {
                "policyWeight": 1.0,
                "risk05": 0.0,
                "isOpenLoopExcitation": False,
                "egoSpeedZeroAnchor": False,
            }
        return {
            "policyWeight": 1.0,
            "risk05": 1.0 if near_onset_pre else 0.0,
            "isOpenLoopExcitation": False,
            "egoSpeedZeroAnchor": False,
        }

    # Branch A3: Coasting Light Bumper Tap -> strictly policyWeight = 0.0, risk05 = 1.0 on coast/tap!
    if is_coast_tap:
        return {
            "policyWeight": 0.0,
            "risk05": 1.0,
            "isOpenLoopExcitation": True,
            "egoSpeedZeroAnchor": False,
        }
    if is_approach:
        return {
            "policyWeight": 0.0,
            "risk05": 1.0 if near_onset_pre else 0.0,
            "isOpenLoopExcitation": True,
            "egoSpeedZeroAnchor": False,
        }
    if is_post_tap:
        is_still = bool(s1 == "in_vehicle" and mot < 0.38 and r2 < 0.05 and is_zero_tag)
        return {
            "policyWeight": 0.0,
            "risk05": 1.0 if (t_maneuver_onset is not None and t_sec - t_maneuver_onset <= 3.0) else 0.0,
            "isOpenLoopExcitation": True,
            "egoSpeedZeroAnchor": is_still,
        }
    return {
        "policyWeight": 0.0,
        "risk05": 1.0 if near_onset_pre else 0.0,
        "isOpenLoopExcitation": True,
        "egoSpeedZeroAnchor": False,
    }


def build_pack_a_actions_jsonl(
    native_telemetry_path: Optional[Path],
    polled_samples: Sequence[Dict[str, Any]],
    branch: str,
    episode_id: str,
    clip_start_epoch: float,
    clip_start_mono_ns: int,
    out_actions_path: Path,
) -> Dict[str, Any]:
    native_rows: List[Dict[str, Any]] = []
    if native_telemetry_path and native_telemetry_path.exists():
        for line in native_telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    native_rows.append(obj)
            except json.JSONDecodeError:
                continue

    poll_times = [finite_float(p.get("tSec"), 0.0) for p in polled_samples]

    def nearest_poll(t_sec: float) -> Dict[str, Any]:
        if not polled_samples:
            return {}
        pos = bisect.bisect_left(poll_times, t_sec)
        if pos <= 0:
            return polled_samples[0]
        if pos >= len(polled_samples):
            return polled_samples[-1]
        if abs(t_sec - poll_times[pos - 1]) <= abs(poll_times[pos] - t_sec):
            return polled_samples[pos - 1]
        return polled_samples[pos]

    source_iter: Sequence[Dict[str, Any]] = native_rows if native_rows else polled_samples

    # First pass: find maneuver onset timestamp (`sysid_a_last06_brake` / `sysid_a_last06_swerve` / `sysid_a_coast_nearmiss_tap`)
    onset_tokens = {
        "A1": ("sysid_a_last06_brake", "upper_hood_brake"),
        "A2": ("sysid_a_last06_swerve",),
        "A3": ("sysid_a_coast_nearmiss_tap",),
    }[branch]
    t_onset: Optional[float] = None
    for idx, src in enumerate(source_iter):
        t_sec = max(0.0, finite_float(src.get("tSec"), idx / 60.0))
        poll = nearest_poll(t_sec) if native_rows else src
        raw_tag = str(
            src.get("fsmTag")
            or (src.get("appliedAction") or {}).get("tag")
            or poll.get("fsmLastTag")
            or ""
        ).lower()
        if any(tok in raw_tag for tok in onset_tokens):
            t_onset = t_sec
            break

    if t_onset is None and branch == "A3" and source_iter:
        # If coast tap cut immediately upon threshold, anchor onset at min-uC / max-risk frame
        best_i = max(
            range(len(source_iter)),
            key=lambda i: (
                finite_float(source_iter[i].get("rawNeuralRiskProb"), 0.0)
                + (1.0 - finite_float(((source_iter[i].get("upperHoodLCR") or [0.85, 0.85, 0.85])[1]), 0.85))
            ),
        )
        t_onset = max(0.0, finite_float(source_iter[best_i].get("tSec"), best_i / 60.0))

    out_actions_path.parent.mkdir(parents=True, exist_ok=True)
    prev_mono_ns = clip_start_mono_ns - 1
    w0 = w1 = ol = za = r05_pos = written = 0
    min_uC = 1.0
    peak_diff = 0.0
    peak_risk = 0.0

    with out_actions_path.open("w", encoding="utf-8") as fh:
        for idx, src in enumerate(source_iter):
            t_sec = max(0.0, finite_float(src.get("tSec"), idx / 60.0))
            poll = nearest_poll(t_sec) if native_rows else src

            mono_ns = clip_start_mono_ns + int(round(t_sec * 1e9))
            if mono_ns <= prev_mono_ns:
                mono_ns = prev_mono_ns + 1_000_000
            prev_mono_ns = mono_ns
            ts_epoch = round(clip_start_epoch + t_sec, 6)

            act_src = (
                src.get("fsmAction")
                if isinstance(src.get("fsmAction"), dict)
                else (
                    src.get("appliedAction")
                    if isinstance(src.get("appliedAction"), dict)
                    else (
                        src.get("action")
                        if isinstance(src.get("action"), dict)
                        else poll.get("lastAction")
                    )
                )
            )
            action = normalize_action_dict(act_src)
            raw_tag = str(
                src.get("fsmTag")
                or (src.get("appliedAction") or {}).get("tag")
                or poll.get("fsmLastTag")
                or ""
            )
            clean_tag = extract_clean_fsm_tag(raw_tag)
            s1_state = str(src.get("s1State") or poll.get("s1State") or "in_vehicle")
            motion_ema = finite_float(src.get("motionEma", poll.get("motionEma")), 0.0)
            raw_diff = finite_float(src.get("rawFrameDiff", poll.get("rawFrameDiff")), 0.0)
            risk_prob = finite_float(src.get("rawNeuralRiskProb", poll.get("rawNeuralRiskProb")), 0.0)
            hood = (
                src.get("upperHoodLCR")
                if isinstance(src.get("upperHoodLCR"), list)
                else (poll.get("upperHoodLCR") or [0.85, 0.85, 0.85])
            )
            hood3 = [round(clamp(finite_float(x, 0.85), 0.0, 1.0), 4) for x in (list(hood) + [0.85, 0.85, 0.85])[:3]]
            min_uC = min(min_uC, hood3[1])
            peak_diff = max(peak_diff, raw_diff)
            peak_risk = max(peak_risk, risk_prob)

            labels = classify_branch_frame_labels(
                branch=branch,
                clean_tag=clean_tag,
                s1_state=s1_state,
                motion_ema=motion_ema,
                action=action,
                t_sec=t_sec,
                t_maneuver_onset=t_onset,
            )
            pw = float(labels["policyWeight"])
            r05 = float(labels["risk05"])
            is_open = bool(labels["isOpenLoopExcitation"])
            is_zero = bool(labels["egoSpeedZeroAnchor"])

            if pw <= 0.0:
                w0 += 1
            else:
                w1 += 1
            if is_open:
                ol += 1
            if is_zero:
                za += 1
            if r05 >= 0.5:
                r05_pos += 1

            ml_act = normalize_action_dict(src.get("mlAct") if isinstance(src.get("mlAct"), dict) else poll.get("mlAct"))
            obs_dict = {
                "s1State": s1_state,
                "motionEma": round(motion_ema, 4),
                "rawFrameDiff": round(raw_diff, 4),
                "egoSpeed": round(finite_float(poll.get("egoSpeed"), 0.0), 6),
                "closingRateC": round(finite_float(poll.get("closingRateC"), 0.0), 6),
                "upperHoodLCR": hood3,
                "corridorDepth9": poll.get("corridorDepth9"),
                "corridorRoad9": poll.get("corridorRoad9"),
                "roadFrac": round(finite_float(poll.get("roadFrac"), 0.0), 4),
                "roadCenterX": round(finite_float(poll.get("roadCenterX"), 0.0), 4),
                "nearestVeh": poll.get("nearestVeh"),
                "vehFrac": round(finite_float(poll.get("vehFrac"), 0.0), 4),
                "lowerCenterVehFrac": round(finite_float(poll.get("lowerCenterVehFrac"), 0.0), 4),
                "gpsDetected": bool(poll.get("gpsDetected", False)),
                "minimapGpsConf": round(finite_float(poll.get("minimapGpsConf"), 0.0), 4),
                "minimapNavSteer": round(finite_float(poll.get("minimapNavSteer"), 0.0), 4),
                "actConf": round(finite_float(src.get("actConf", poll.get("actConf")), 0.0), 4),
                "rawActConf": round(finite_float(src.get("rawActConf", poll.get("rawActConf")), 0.0), 4),
                "oodConf": round(finite_float(src.get("oodConf", poll.get("oodConf")), 0.0), 4),
                "rawNeuralRiskProb": round(risk_prob, 6),
                "mlAct": ml_act,
                "fsmLastTag": clean_tag,
                "fsmCallStack": poll.get("fsmCallStack") or [],
                "guardFlags": poll.get("guardFlags") or {},
            }

            row = {
                "frameIdx": int(src.get("frameIdx", idx)),
                "monotonicNs": int(mono_ns),
                "ts": ts_epoch,
                "tSec": round(t_sec, 4),
                "wallTimeIso": utc_iso_from_epoch(ts_epoch),
                "pack": PACK_A,
                "branch": branch,
                "episodeId": episode_id,
                "action": action,
                "isHumanOverride": False,
                "isAutoSysId": True,
                "isOpenLoopExcitation": is_open,
                "policyWeight": pw,
                "risk05": r05,
                "egoSpeedZeroAnchor": is_zero,
                "s1State": s1_state,
                "motionEma": round(motion_ema, 4),
                "rawFrameDiff": round(raw_diff, 4),
                "rawNeuralRiskProb": round(risk_prob, 6),
                "upperHoodLCR": hood3,
                "fsmTag": clean_tag,
                "zeroHud": True,
                "obs": obs_dict,
            }
            fh.write(json.dumps(sanitize_json(row), ensure_ascii=False, allow_nan=False) + "\n")
            written += 1

    return {
        "actionsCount": written,
        "openLoopFrames": ol,
        "policyWeightZeroFrames": w0,
        "policyWeightOneFrames": w1,
        "risk05PositiveFrames": r05_pos,
        "egoSpeedZeroAnchorFrames": za,
        "maneuverOnsetSec": round(t_onset, 3) if t_onset is not None else None,
        "minUpperHoodC": round(min_uC, 4),
        "peakRawFrameDiff": round(peak_diff, 2),
        "peakNeuralRiskProb": round(peak_risk, 4),
    }


def record_branch_episode(
    client: LeaseGuardedPS5Client,
    spec: Dict[str, Any],
    slot_used: int,
    pack_a_dir: Path = DEFAULT_PACK_A_DIR,
    visual_dir: Path = DEFAULT_VISUAL_DIR,
    poll_hz: float = 12.0,
) -> Dict[str, Any]:
    validate_collector_slot(slot_used)
    client.assert_holds_lease(auto_renew=True)

    branch = spec["branch"]
    meaning = spec["meaning"]
    scenario_type = spec["scenarioType"]
    cfg = dict(spec["cfg"])
    timeout_sec = float(spec["timeoutSec"])

    pack_a_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    ep_num = next_episode_number(pack_a_dir)
    stamp = local_hhmm_now()
    clean_meaning = sanitize_slug(meaning, max_len=52)
    episode_id = f"ep_{ep_num:02d}_{stamp}_{clean_meaning}"
    ep_dir = pack_a_dir / episode_id
    if ep_dir.exists():
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        episode_id = f"ep_{ep_num:02d}_{stamp}_{clean_meaning}"
        ep_dir = pack_a_dir / episode_id

    client.stop_all_clean()
    client.load_fsm_bundle(entry_skill="main_loop", active=False)

    # Wake live V3 frame decoder before recording
    try:
        client.get_bytes("/api/frame.jpg", timeout=4.0)
    except Exception:
        pass

    clip_budget = min(20.0, timeout_sec + 2.5)
    clip_start_epoch = time.time()
    clip_start_mono_ns = time.monotonic_ns()
    rec_res = client.post_json(
        "/api/v3/clip/record",
        {
            "durationSec": clip_budget,
            "fps": 60,
            "label": episode_id[:56],
            "sampleMode": "pack_a_sf100_counterfactual",
            "stepMode": False,
        },
        timeout=10.0,
    )
    if not rec_res.get("ok"):
        raise RuntimeError(f"Failed to start 60 FPS clip recorder: {rec_res}")

    expected_native_clip = str(rec_res.get("clipPath") or "")
    expected_native_tel = str(rec_res.get("telemetryPath") or "")

    polled_samples: List[Dict[str, Any]] = []
    cb_abort_reason: Optional[str] = None
    skill_summary: Dict[str, Any] = {}
    poll_dt = 1.0 / max(4.0, float(poll_hz))
    t0_mono = time.monotonic()

    try:
        start_res = client.post_json(
            "/api/v3/fsm/run_skill",
            {
                "skill": "sysid_pack_a_nearmiss_brake_swerve",
                "cfg": cfg,
                "timeoutSec": timeout_sec,
                "wait": False,
            },
            timeout=10.0,
        )
        if not start_res.get("ok"):
            raise RuntimeError(f"Failed to launch sysid_pack_a_nearmiss_brake_swerve: {start_res}")

        stuck_sec = 0.0
        menu_sec = 0.0
        water_sec = 0.0
        prev_mono = time.monotonic()
        deadline = prev_mono + timeout_sec + 2.0
        allow_tap_diff = branch == "A3"

        while time.monotonic() < deadline:
            loop_t0 = time.monotonic()
            dt_step = max(0.01, loop_t0 - prev_mono)
            prev_mono = loop_t0
            client.assert_holds_lease(auto_renew=True)

            st = client.get_json("/api/v3/status", timeout=4.0)
            fsm = client.get_json("/api/v3/fsm/status", timeout=4.0)
            v3t = st.get("v3Telemetry") if isinstance(st.get("v3Telemetry"), dict) else {}
            mfsm = st.get("minimalFSM") if isinstance(st.get("minimalFSM"), dict) else {}
            last_act = mfsm.get("lastAction") if isinstance(mfsm.get("lastAction"), dict) else (fsm.get("lastAction") or {})
            now_t = max(0.0, time.monotonic() - t0_mono)

            rec = {
                "tSec": round(now_t, 4),
                "s1State": str(st.get("s1State") or "unknown"),
                "motionEma": finite_float(st.get("motionEma"), 0.0),
                "rawFrameDiff": finite_float(st.get("rawFrameDiff"), 0.0),
                "egoSpeed": finite_float(st.get("egoSpeed", v3t.get("egoSpeed")), 0.0),
                "closingRateC": finite_float(st.get("closingRateC", v3t.get("closingRateC")), 0.0),
                "upperHoodLCR": st.get("upperHoodLCR") or [0.85, 0.85, 0.85],
                "corridorDepth9": st.get("corridorDepth9") or v3t.get("corridorDepth9"),
                "corridorRoad9": st.get("corridorRoad9") or v3t.get("corridorRoad9"),
                "roadFrac": finite_float(st.get("roadFrac", v3t.get("roadFrac")), 0.0),
                "roadCenterX": finite_float(st.get("roadCenterX", v3t.get("roadCenterX")), 0.0),
                "nearestVeh": st.get("nearestVeh") or st.get("nearestVehicle"),
                "vehFrac": finite_float(st.get("vehFrac"), 0.0),
                "lowerCenterVehFrac": finite_float(st.get("lowerCenterVehFrac"), 0.0),
                "gpsDetected": bool(st.get("gpsDetected", False)),
                "minimapGpsConf": finite_float(st.get("minimapGpsConf"), 0.0),
                "minimapNavSteer": finite_float(st.get("minimapNavSteer", st.get("navSteerAux")), 0.0),
                "actConf": finite_float(st.get("actConf"), 0.0),
                "rawActConf": finite_float(st.get("rawActConf"), 0.0),
                "oodConf": finite_float(st.get("oodConf"), 0.0),
                "rawNeuralRiskProb": finite_float(st.get("rawNeuralRiskProb"), 0.0),
                "mlAct": st.get("mlAct") or {},
                "lastAction": last_act,
                "fsmLastTag": str(fsm.get("lastTag") or mfsm.get("lastTag") or ""),
                "fsmCallStack": fsm.get("activeCallStack") or mfsm.get("activeCallStack") or [],
                "guardFlags": fsm.get("guardFlags") or mfsm.get("guardFlags") or {},
            }
            polled_samples.append(rec)

            # Enforce Branch A3 strict <= 12s immediate cut
            if branch == "A3" and now_t >= 11.6:
                break

            s1 = rec["s1State"]
            mot = rec["motionEma"]
            fdiff = rec["rawFrameDiff"]
            act_now = normalize_action_dict(rec["lastAction"])
            tag_now = rec["fsmLastTag"]
            hood_now = rec["upperHoodLCR"]
            front_u = finite_float(hood_now[1] if len(hood_now) >= 2 else 0.85, 0.85)

            if not allow_tap_diff and ((fdiff > 72.0 and now_t > 1.0) or (fdiff > 38.0 and now_t > 2.0 and front_u < 0.28)):
                cb_abort_reason = f"crash_camera_cut(diff={fdiff:.1f},uC={front_u:.2f})"
                break

            if s1 in ("busted", "wasted"):
                cb_abort_reason = f"unexpected_{s1}"
                break

            if s1 == "in_water" or finite_float(st.get("waterFrac"), 0.0) > 0.35:
                water_sec += dt_step
                if water_sec >= 1.8:
                    cb_abort_reason = f"in_water({water_sec:.1f}s)"
                    break
            else:
                water_sec = 0.0

            if s1 in ("menu", "map", "in_menu", "in_map"):
                menu_sec += dt_step
                if menu_sec >= 4.0:
                    cb_abort_reason = f"unexpected_menu({menu_sec:.1f}s)"
                    break
            else:
                menu_sec = 0.0

            if act_now["r2"] >= 0.30 and act_now["l2"] < 0.15 and (mot < 0.35 or front_u < 0.18) and "zero_anchor" not in tag_now:
                stuck_sec += dt_step
                if stuck_sec >= 4.0:
                    cb_abort_reason = f"stuck_dead_wall({stuck_sec:.1f}s)"
                    break
            else:
                stuck_sec = 0.0

            if not bool(fsm.get("skillRunActive", False)) or bool(fsm.get("taskDone", False)):
                skill_summary = fsm.get("lastSkillRunSummary") or {
                    "lastReturnValue": fsm.get("lastReturnValue"),
                    "taskDone": bool(fsm.get("taskDone", False)),
                }
                break

            rem = poll_dt - (time.monotonic() - loop_t0)
            if rem > 0:
                time.sleep(rem)
    finally:
        client.stop_all_clean()
        try:
            client.post_json("/api/v3/clip/stop", {}, timeout=6.0, require_lease=False)
        except Exception:
            pass

    final_clip_path = expected_native_clip
    final_tel_path = expected_native_tel
    for _ in range(40):
        try:
            cst = client.get_json("/api/v3/clip/status", timeout=4.0)
            if not cst.get("recording") and not cst.get("finalizing"):
                if cst.get("lastClipPath"):
                    final_clip_path = str(cst["lastClipPath"])
                if cst.get("lastTelemetryPath"):
                    final_tel_path = str(cst["lastTelemetryPath"])
                break
        except Exception:
            pass
        time.sleep(0.25)

    native_mp4 = Path(final_clip_path) if final_clip_path else Path("")
    if not native_mp4.is_file():
        raise RuntimeError(f"Native clip MP4 missing after finalize: {final_clip_path!r}")
    native_tel = Path(final_tel_path) if final_tel_path else (native_mp4.parent / "telemetry.jsonl")

    last_ret = str((skill_summary.get("lastReturnValue") if isinstance(skill_summary, dict) else "") or "")
    bad_tokens = ("stuck_gt_5s", "unexpected_menu", "in_water_abort", "unexpected_busted", "unexpected_wasted")
    if cb_abort_reason is None and any(tok in last_ret for tok in bad_tokens):
        cb_abort_reason = f"skill_abort:{last_ret}"

    if cb_abort_reason is not None:
        info = probe_mp4(native_mp4)
        ds = visual_dir / f"DISCARDED_{episode_id}_3x2.jpg"
        try:
            extract_3x2_contact_sheet(native_mp4, max(1.0, info["durationSec"]), ds)
        except Exception:
            pass
        return {
            "ok": False,
            "accepted": False,
            "branch": branch,
            "episodeId": episode_id,
            "discardReason": cb_abort_reason,
            "media": info,
            "contactSheet3x2": str(ds),
        }

    ep_dir.mkdir(parents=True, exist_ok=True)
    video_mp4 = ep_dir / "video.mp4"
    shutil.copy2(native_mp4, video_mp4)
    named_mp4 = ep_dir / f"{stamp}_{clean_meaning}.mp4"
    if named_mp4.exists() or named_mp4.is_symlink():
        named_mp4.unlink()
    os.symlink("video.mp4", named_mp4)

    media_info = probe_mp4(video_mp4)
    actions_path = ep_dir / "actions.jsonl"
    act_stats = build_pack_a_actions_jsonl(
        native_telemetry_path=native_tel if native_tel.is_file() else None,
        polled_samples=polled_samples,
        branch=branch,
        episode_id=episode_id,
        clip_start_epoch=clip_start_epoch,
        clip_start_mono_ns=clip_start_mono_ns,
        out_actions_path=actions_path,
    )

    sheet = visual_dir / f"{PACK_A}__{episode_id}_3x2.jpg"
    extract_3x2_contact_sheet(video_mp4, max(1.0, media_info["durationSec"]), sheet)

    meta = {
        "schemaVersion": "v3.4-v4.0-auto-sysid-pack-v1",
        "zeroHud": True,
        "hudOverlay": False,
        "isZeroHudClean": True,
        "deadWallMarathon": False,
        "isAutoSysId": True,
        "isHumanOverride": False,
        "sf100Enforced": True,
        "pack": PACK_A,
        "branch": branch,
        "episodeId": episode_id,
        "meaning": clean_meaning,
        "scenarioType": scenario_type,
        "skill": "sysid_pack_a_nearmiss_brake_swerve",
        "skillCfg": cfg,
        "slotUsed": int(slot_used),
        "startTs": round(clip_start_epoch, 6),
        "recordedAtUtc": utc_iso_from_epoch(clip_start_epoch),
        "durationSec": media_info["durationSec"],
        "nbFrames": media_info["nbFrames"],
        "realFps": media_info["realFps"],
        "width": media_info["width"],
        "height": media_info["height"],
        "videoPath": str(video_mp4),
        "namedVideoPath": str(named_mp4),
        "nativeSourceClipPath": str(native_mp4),
        "actionsPath": str(actions_path),
        "contactSheet3x2Path": str(sheet),
        **act_stats,
        "skillReturnValue": last_ret or "task_done",
        "outcome": "clean_recorded_pending_visual_audit",
        "visualAuditPassed": False,
    }
    write_strict_json(ep_dir / "meta.json", meta)
    return {
        "ok": True,
        "accepted": True,
        "branch": branch,
        "episodeId": episode_id,
        "episodeDir": str(ep_dir),
        "videoPath": str(video_mp4),
        "actionsPath": str(actions_path),
        "metaPath": str(ep_dir / "meta.json"),
        "contactSheet3x2": str(sheet),
        "media": media_info,
        "actionStats": act_stats,
    }


def run_self_test() -> int:
    # 1. Verify Save Slot Iron Law strictly allows ONLY Slots 2 and 3
    for bad in (0, 1, 4, 5, 6, 7, 13, True):
        try:
            validate_collector_slot(bad)  # type: ignore[arg-type]
            raise AssertionError(f"Expected PermissionError for slot {bad!r}")
        except PermissionError:
            pass
    for ok in (2, 3):
        assert validate_collector_slot(ok) == ok

    # 2. Verify exact policyWeight & risk05 labeling across Branches A1, A2, A3
    a1_app = classify_branch_frame_labels("A1", "pos:sysid_a_approach_hazard", "in_vehicle", 5.0, {"r2": 0.5, "l2": 0}, 2.0, 5.0)
    a1_brk = classify_branch_frame_labels("A1", "pos:sysid_a_last06_brake", "in_vehicle", 2.0, {"r2": 0, "l2": 1.0}, 5.2, 5.0)
    a1_za = classify_branch_frame_labels("A1", "pos:sysid_a_brake_zero_anchor", "in_vehicle", 0.05, {"r2": 0, "l2": 0}, 7.0, 5.0)
    assert a1_app["policyWeight"] == 0.0 and a1_app["risk05"] == 0.0
    assert a1_brk["policyWeight"] == 1.0 and a1_brk["risk05"] == 1.0
    assert a1_za["policyWeight"] == 1.0 and a1_za["egoSpeedZeroAnchor"] is True

    a2_app = classify_branch_frame_labels("A2", "pos:sysid_a_approach_hazard", "in_vehicle", 5.0, {"r2": 0.5, "l2": 0}, 4.5, 5.0)
    a2_swv = classify_branch_frame_labels("A2", "pos:sysid_a_last06_swerve", "in_vehicle", 5.0, {"r2": 0.45, "lx": 0.95}, 5.1, 5.0)
    assert a2_app["policyWeight"] == 0.0 and a2_app["risk05"] == 1.0
    assert a2_swv["policyWeight"] == 1.0 and a2_swv["risk05"] == 1.0

    a3_app = classify_branch_frame_labels("A3", "pos:sysid_a_approach_hazard", "in_vehicle", 4.0, {"r2": 0.44, "l2": 0}, 3.0, 5.0)
    a3_tap = classify_branch_frame_labels("A3", "pos:sysid_a_coast_nearmiss_tap", "in_vehicle", 2.5, {"r2": 0, "l2": 0}, 5.5, 5.0)
    assert a3_app["policyWeight"] == 0.0
    assert a3_tap["policyWeight"] == 0.0 and a3_tap["risk05"] == 1.0

    # 3. Verify offline mock end-to-end record_branch_episode with PS5LeaseBroker guard
    with tempfile.TemporaryDirectory(prefix="pack_a_col_selftest_") as tmp_s:
        tmp = Path(tmp_s)
        broker = PS5LeaseBroker(
            state_path=tmp / "lease.json",
            lock_path=tmp / "lease.lock",
            enable_http_reset=False,
            enable_boot_probe=False,
        )
        broker.init_state()

        native_dir = tmp / "clips_native" / "mock_a3"
        native_dir.mkdir(parents=True)
        native_mp4 = native_dir / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "testsrc=duration=3:size=320x180:rate=30",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                str(native_mp4),
            ],
            check=True,
            timeout=15.0,
        )
        tel_lines = []
        for i in range(90):
            t = round(i / 30.0, 4)
            tag = "pos:sysid_a_approach_hazard" if t < 1.8 else "pos:sysid_a_coast_nearmiss_tap"
            act = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.44 if t < 1.8 else 0.0, "l2": 0.0, "buttons": []}
            tel_lines.append(json.dumps({
                "frameIdx": i, "tSec": t, "s1State": "in_vehicle", "motionEma": 3.5, "rawFrameDiff": 4.0,
                "upperHoodLCR": [0.7, 0.35 if t >= 1.8 else 0.7, 0.7], "rawNeuralRiskProb": 0.75 if t >= 1.8 else 0.1,
                "fsmTag": tag, "fsmAction": act, "appliedAction": act,
            }))
        native_tel = native_dir / "telemetry.jsonl"
        native_tel.write_text("\n".join(tel_lines) + "\n", encoding="utf-8")

        mock_state = {"polls": 0}

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _j(self, d: Dict[str, Any], code: int = 200) -> None:
                b = json.dumps(d).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self) -> None:
                if self.path == "/api/frame.jpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.end_headers()
                    self.wfile.write(b"\xff\xd8\xff\xd9")
                    return
                if self.path == "/api/v3/status":
                    self._j({"ok": True, "s1State": "in_vehicle", "motionEma": 3.5, "rawFrameDiff": 2.0, "upperHoodLCR": [0.7, 0.4, 0.7]})
                    return
                if self.path == "/api/v3/fsm/status":
                    mock_state["polls"] += 1
                    done = mock_state["polls"] >= 2
                    self._j({"ok": True, "skillRunActive": not done, "taskDone": done, "lastTag": "pos:sysid_a_coast_nearmiss_tap", "lastReturnValue": "ok"})
                    return
                if self.path == "/api/v3/clip/status":
                    self._j({"ok": True, "recording": False, "finalizing": False, "lastClipPath": str(native_mp4), "lastTelemetryPath": str(native_tel)})
                    return
                self._j({"ok": False}, 404)

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                if ln > 0:
                    self.rfile.read(ln)
                if self.path == "/api/v3/clip/record":
                    self._j({"ok": True, "recording": True, "clipPath": str(native_mp4), "telemetryPath": str(native_tel)})
                    return
                if self.path == "/api/v3/fsm/run_skill":
                    mock_state["polls"] = 0
                    self._j({"ok": True, "running": True})
                    return
                self._j({"ok": True})

        class TCP(socketserver.TCPServer):
            allow_reuse_address = True

        srv = TCP(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            client = LeaseGuardedPS5Client(f"http://127.0.0.1:{port}", broker=broker, agent=AGENT_NAME)
            assert broker.acquire(agent=AGENT_NAME, purpose="selftest", ttl=60.0, wait_timeout=2.0)["ok"]
            res = record_branch_episode(client, BRANCH_SPECS["A3"][0], slot_used=2, pack_a_dir=tmp / "Pack_A", visual_dir=tmp / "vis")
            assert res["ok"] is True
            assert res["actionStats"]["policyWeightZeroFrames"] == 90
            assert res["actionStats"]["risk05PositiveFrames"] > 30
            assert Path(res["contactSheet3x2"]).is_file()
            rows = [json.loads(l) for l in Path(res["actionsPath"]).read_text().splitlines() if l.strip()]
            assert all("motionEma" in r and "risk05" in r and r["policyWeight"] == 0.0 for r in rows)
            broker.release(agent=AGENT_NAME, summary="selftest ok")
        finally:
            srv.shutdown()
            srv.server_close()

    print(json.dumps({"ok": True, "selfTest": "PASS", "branches": ["A1", "A2", "A3"]}, indent=2))
    return 0


def run_live_collection(
    base_url: str,
    branches: Sequence[str],
    slot: int,
    pack_a_dir: Path,
    visual_dir: Path,
    lease_ttl: float,
    reload_before_start: bool,
    align_sec: float,
    reuse_lease: bool = False,
    keep_lease: bool = False,
) -> Dict[str, Any]:
    validate_collector_slot(slot)
    broker = PS5LeaseBroker(state_path=DEFAULT_STATE_PATH, lock_path=DEFAULT_LOCK_PATH, api_base=base_url)
    st_lease = broker.status()
    active = st_lease.get("activeLease")
    already_held = isinstance(active, dict) and active.get("agent") == AGENT_NAME
    if reuse_lease and already_held:
        broker.renew(agent=AGENT_NAME, ttl=lease_ttl)
    else:
        acq = broker.acquire(
            agent=AGENT_NAME,
            purpose=f"V4.0 Pack_A 100%-SF counterfactual collection ({','.join(branches)}, Slot {slot} read-only)",
            ttl=lease_ttl,
            wait_timeout=300.0,
        )
        if not acq.get("ok"):
            raise RuntimeError(f"Failed to acquire PS5 lease: {acq}")

    client = LeaseGuardedPS5Client(base_url=base_url, broker=broker, agent=AGENT_NAME, auto_renew_below_sec=90.0, renew_ttl_sec=240.0)
    results: List[Dict[str, Any]] = []
    t_start = time.monotonic()

    try:
        def reset_to_clean_street(label: str) -> None:
            load_ai_slot_and_wait_spawn(client, slot=slot, visual_dir=visual_dir, mock_fast=False)
            ensure_in_vehicle_via_steal_if_needed(client, visual_dir=visual_dir, timeout_sec=32.0)
            if align_sec > 0.0:
                align_vehicle_on_open_road(client, drive_sec=align_sec, visual_dir=visual_dir, label=label, skip_preflight=True)

        if reload_before_start:
            reset_to_clean_street("packA_init_slot")

        # Always execute A3 LAST if present!
        ordered = [b for b in ("A1", "A2", "A3") if b in branches]
        for b in ordered:
            specs = BRANCH_SPECS[b]
            for idx_in_b, spec in enumerate(specs):
                # Reload Slot 2/3 cleanly before Branch A3 and before second A3 tap so every bumper tap starts clean!
                if b == "A3":
                    reset_to_clean_street(f"packA_{b}_ep{idx_in_b+1}_reset")

                # Quick pre-episode check: if stuck or in menu/on_foot, reload Slot 2/3 cleanly
                st_now = client.get_json("/api/v3/status", timeout=5.0)
                s1_now = str(st_now.get("s1State") or "unknown")
                if s1_now in ("menu", "map", "loading", "busted", "wasted", "in_water"):
                    reset_to_clean_street(f"packA_{b}_recover_{s1_now}")

                res = record_branch_episode(
                    client=client,
                    spec=spec,
                    slot_used=slot,
                    pack_a_dir=pack_a_dir,
                    visual_dir=visual_dir,
                )
                results.append(res)

                # If a branch aborted (e.g. stuck or premature crash cut), reload Slot cleanly and retry ONCE
                if not res.get("accepted"):
                    reset_to_clean_street(f"packA_{b}_retry_reset")
                    res2 = record_branch_episode(
                        client=client,
                        spec=spec,
                        slot_used=slot,
                        pack_a_dir=pack_a_dir,
                        visual_dir=visual_dir,
                    )
                    res2["isRetry"] = True
                    results.append(res2)
    finally:
        try:
            client.stop_all_clean()
        except Exception:
            pass
        ok_cnt = sum(1 for r in results if r.get("accepted"))
        elapsed = round(time.monotonic() - t_start, 1)
        if not keep_lease:
            broker.release(
                agent=AGENT_NAME,
                summary=f"Pack_A 100%-SF collector done ({ok_cnt} accepted in {elapsed}s, branches={','.join(branches)})",
            )

    return {
        "ok": True,
        "elapsedSec": round(time.monotonic() - t_start, 1),
        "acceptedCount": sum(1 for r in results if r.get("accepted")),
        "discardedCount": sum(1 for r in results if not r.get("accepted")),
        "results": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fast Deterministic 100%-SF Pack_A Counterfactual Collector")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base", default="http://127.0.0.1:8766")
    ap.add_argument("--branches", nargs="+", default=["A1", "A2", "A3"], choices=["A1", "A2", "A3"])
    ap.add_argument("--slot", type=int, default=2, choices=ALLOWED_COLLECTOR_SLOTS)
    ap.add_argument("--pack-a-dir", type=Path, default=DEFAULT_PACK_A_DIR)
    ap.add_argument("--visual-dir", type=Path, default=DEFAULT_VISUAL_DIR)
    ap.add_argument("--lease-ttl", type=float, default=300.0)
    ap.add_argument("--no-initial-reload", action="store_true")
    ap.add_argument("--align-sec", type=float, default=3.0)
    ap.add_argument("--reuse-lease", action="store_true")
    ap.add_argument("--keep-lease", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    summary = run_live_collection(
        base_url=args.base,
        branches=args.branches,
        slot=args.slot,
        pack_a_dir=args.pack_a_dir,
        visual_dir=args.visual_dir,
        lease_ttl=args.lease_ttl,
        reload_before_start=not args.no_initial_reload,
        align_sec=args.align_sec,
        reuse_lease=args.reuse_lease,
        keep_lease=args.keep_lease,
    )
    print(json.dumps(sanitize_json(summary), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
