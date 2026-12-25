#!/usr/bin/env python3
"""
PS5 AI Studio — Next-Gen V3.4 Training Data Harvester (`harvest_v34_training_data.py`)
======================================================================================
Pure Python stdlib CLI (0 external pip dependencies; optional `ffmpeg` clip slicing) that
scans 30-second sliding-window dumps (`debug_windows/*`) and optional live trial folders
(`live_trials_20261225/*`) to classify, filter, and slice high-value V3.4 training data
into 5 ready-to-train JSONL shards:

  1. `k6_contrastive_dpo`:
     Frames where `rawAct` (V3.3 raw neural proposal) differed dangerously from `actCont`
     / GF K6 (`lastMaskedInputs` non-empty, stage-mask violations such as `triangle`
     bailout / `rx` spin / `square` brawl / phantom `l2`, or SF emergency reverse/brake
     against raw neural throttle) -> exports `(state, action_pos_sf, action_neg_neural,
     masked_inputs)` for Advantage-Weighted BC / DPO preference training.

  2. `corridor_dagger_distill`:
     Low-confidence (`actConf < 0.80` or `oodConf < 0.78`, or implicit `pos:corridor_sf_drive`
     low-conf takeover) driving spans (`>= 2.0s`) where `pos:corridor_sf_drive` maintained
     smooth progress (`motion >= 1.8`, `rawFrameDiff < 25`, `0` crashes) -> distills 3-in-1
     `Depth x Road x Nav` SF geometry directly into V3.4 neural weights.

  3. `pre_crash_and_stuck_10s`:
     Pre-failure 10-second windows leading up to `rawFrameDiff > 35` (crash camera cut),
     `upper_hood_brake`, or `ego_stuck_rev` -> solves the 125K dataset's severe crash
     scarcity (only 15 crashes) for `11D PhysRisk` (`risk_prob_cal`) & counterfactual flow.

  4. `ego_speed_zero_calibration`:
     Stationary in-vehicle spans (`s1State == "in_vehicle"`, `motion < 0.25`, `r2 == 0`
     or unignited/wrong-seat/curb-deadstop) where V3.3 outputs biased `egoSpeed`
     (typically `0.14-0.28`) -> auto-labels `target_ego_speed = 0.0` to fix V3.4's
     speedometer zero-point bias.

  5. `hierarchical_skill_transitions`:
     Micro-skill episodes & call/return boundaries (`switch_seat`, `qte_lockpick`,
     `k3_hotwire`, `door_prompt_triangle`, `set_paynspray_waypoint`, `sell_car_menu`,
     `qte_mash_square`) annotated with `activeCallStack` & `stage_done_target` (`1.0` in
     the final `0.5s` before `return`, `0.0` otherwise) so V3.4 learns subgoal termination
     (`stage_done_prob`) and hierarchical skill routing.

Quality Gates:
  - Strictly rejects 0%-HUD violations (`hud_review` / `hudOverlay: true` / `zeroHud: false`).
  - Strictly rejects `> 10.0s` dead-wall marathons (active throttle/walk with zero motion).
  - Respects `training_exclude_clips.json` quarantined clip IDs.
  - Strictly finite JSON (`allow_nan=False`, 0 NaN/Inf).

Usage:
  python3 world_model/v3_live_audit/harvest_v34_training_data.py --self-test
  python3 world_model/v3_live_audit/harvest_v34_training_data.py \\
      --output-dir world_model/v3_live_audit/v34_harvested_preview
"""

from __future__ import annotations

import argparse
import bisect
import datetime
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = pathlib.Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
AUDIT_ROOT = PROJECT_ROOT / "world_model" / "v3_live_audit"
DEFAULT_DEBUG_WINDOWS_DIR = AUDIT_ROOT / "debug_windows"
DEFAULT_LIVE_TRIALS_DIR = AUDIT_ROOT / "live_trials_20261225"
DEFAULT_SPECIALIST_DIRS: Tuple[pathlib.Path, ...] = (
    AUDIT_ROOT / "menu_atlas",
    AUDIT_ROOT / "target_approach",
    AUDIT_ROOT / "minimap_sync",
    AUDIT_ROOT / "v33_field_test_20261225" / "human_packs",
)
DEFAULT_EXCLUDE_FILE = AUDIT_ROOT / "training_exclude_clips.json"
DEFAULT_VIDEO_CATALOG_FILE = AUDIT_ROOT / "video_value_catalog.json"
DEFAULT_OUTPUT_DIR = AUDIT_ROOT / "v34_harvested_preview"

CAT_K6_DPO = "k6_contrastive_dpo"
CAT_CORRIDOR_DAGGER = "corridor_dagger_distill"
CAT_PRE_CRASH_10S = "pre_crash_and_stuck_10s"
CAT_EGO_ZERO_CAL = "ego_speed_zero_calibration"
CAT_SKILL_TRANSITIONS = "hierarchical_skill_transitions"

ALL_CATEGORIES: Tuple[str, ...] = (
    CAT_K6_DPO,
    CAT_CORRIDOR_DAGGER,
    CAT_PRE_CRASH_10S,
    CAT_EGO_ZERO_CAL,
    CAT_SKILL_TRANSITIONS,
)

# Canonical 16-dim action layout aligned with de0591a / export_hard_examples.py:
# [0:lx, 1:ly, 2:rx, 3:ry, 4:r2, 5:l2,
#  6:cross, 7:circle, 8:square, 9:triangle,
#  10:r1, 11:l1, 12:dpad_up, 13:dpad_down, 14:dpad_left, 15:dpad_right]
ACT16_BUTTON_INDEX: Dict[str, int] = {
    "cross": 6,
    "x": 6,
    "circle": 7,
    "o": 7,
    "square": 8,
    "triangle": 9,
    "r1": 10,
    "l1": 11,
    "dpad_up": 12,
    "up": 12,
    "dpad_down": 13,
    "down": 13,
    "dpad_left": 14,
    "left": 14,
    "dpad_right": 15,
    "right": 15,
}

# Exact GF K6 stage allow-lists mirroring `config/fsm/static_guards.js`
K6_STAGE_ACTION_MASKS: Dict[str, Dict[str, Any]] = {
    "door_prompt_triangle": {"allowAxes": set(), "allowButtons": {"triangle"}, "axisLimits": {}},
    "qte_lockpick": {"allowAxes": {"rx", "ry"}, "allowButtons": set(), "axisLimits": {}},
    "qte_mash_circle": {"allowAxes": set(), "allowButtons": {"circle"}, "axisLimits": {}},
    "qte_mash_square": {"allowAxes": set(), "allowButtons": {"square"}, "axisLimits": {}},
    "switch_seat": {"allowAxes": set(), "allowButtons": {"dpad_left", "dpad_right"}, "axisLimits": {}},
    "driving": {"allowAxes": {"lx", "r2", "l2"}, "allowButtons": set(), "axisLimits": {}},
    "map_waypoint": {
        "allowAxes": set(),
        "allowButtons": {
            "touchpad",
            "options",
            "dpad_down",
            "dpad_up",
            "dpad_left",
            "dpad_right",
            "cross",
            "circle",
        },
        "axisLimits": {},
    },
    "sell_car_menu": {
        "allowAxes": set(),
        "allowButtons": {"dpad_down", "dpad_up", "cross", "circle"},
        "axisLimits": {},
    },
    "on_foot": {
        "allowAxes": {"lx", "ly", "rx"},
        "allowButtons": {"cross"},
        "axisLimits": {"rx": (-0.45, 0.45)},
    },
}

TARGET_MICRO_SKILLS: Set[str] = {
    "switch_seat",
    "qte_lockpick",
    "k3_hotwire",
    "door_prompt_triangle",
    "set_paynspray_waypoint",
    "sell_car_menu",
    "qte_mash_square",
    "navigate_menu_atlas",
    "lock_and_approach_target",
}


# ---------------------------------------------------------------------------
# Strict Numeric & JSON Sanitization Helpers
# ---------------------------------------------------------------------------


def _finite_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _optional_finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats so `json.dumps(..., allow_nan=False)` always succeeds."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def strip_tag_prefix(tag: str) -> str:
    t = str(tag or "").strip()
    if t.startswith("pos:") or t.startswith("neg:"):
        return t[4:]
    return t


def metric_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    ordered = sorted(values)
    n = len(ordered)
    p50 = ordered[n // 2]
    p95 = ordered[min(n - 1, int(math.floor(0.95 * (n - 1))))]
    return {
        "count": n,
        "min": round(ordered[0], 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "max": round(ordered[-1], 4),
        "mean": round(sum(ordered) / n, 4),
    }


# ---------------------------------------------------------------------------
# Action Normalization (Supports Int16/UInt8 `actCont` & Float `mlAct`/`rawAct`)
# ---------------------------------------------------------------------------


def normalize_action_dict(raw: Any) -> Dict[str, Any]:
    """
    Normalize any PS5 AI Studio action representation into canonical normalized ranges:
      - `lx, ly, rx, ry` in `[-1.0, 1.0]`
      - `r2, l2` in `[0.0, 1.0]`
      - `buttons`: sorted unique lowercase button names
    Handles both:
      1. `V3SlidingWindowBuffer` `actCont` (`Int16` sticks `-32768..32767`, `UInt8` triggers `0..255`,
         `activeKeys: [String]`, `buttons: Int` bitmask).
      2. Normalized float dicts (`rawAct`, `mlAct`, `fsmAction`, `appliedAction`, `lastAction`).
    """
    if not isinstance(raw, dict):
        return {
            "lx": 0.0,
            "ly": 0.0,
            "rx": 0.0,
            "ry": 0.0,
            "r2": 0.0,
            "l2": 0.0,
            "buttons": [],
        }

    axes_raw = {k: raw.get(k, 0.0) for k in ("lx", "ly", "rx", "ry", "r2", "l2")}
    axes_num = {k: _finite_float(v, 0.0) for k, v in axes_raw.items()}

    has_active_keys = "activeKeys" in raw
    buttons_field = raw.get("buttons")
    buttons_is_int_mask = isinstance(buttons_field, int) and not isinstance(buttons_field, bool)
    any_exceeds_unit = any(abs(v) > 1.05 for v in axes_num.values())
    all_int_types = all(
        (v is None or (isinstance(v, int) and not isinstance(v, bool)))
        for v in axes_raw.values()
    )

    is_raw_dualsense_packet = any_exceeds_unit or (
        (has_active_keys or buttons_is_int_mask) and all_int_types
    )

    if is_raw_dualsense_packet:
        lx = _clamp(axes_num["lx"] / 32767.0, -1.0, 1.0)
        ly = _clamp(axes_num["ly"] / 32767.0, -1.0, 1.0)
        rx = _clamp(axes_num["rx"] / 32767.0, -1.0, 1.0)
        ry = _clamp(axes_num["ry"] / 32767.0, -1.0, 1.0)
        r2 = _clamp(axes_num["r2"] / 255.0, 0.0, 1.0)
        l2 = _clamp(axes_num["l2"] / 255.0, 0.0, 1.0)
    else:
        lx = _clamp(axes_num["lx"], -1.0, 1.0)
        ly = _clamp(axes_num["ly"], -1.0, 1.0)
        rx = _clamp(axes_num["rx"], -1.0, 1.0)
        ry = _clamp(axes_num["ry"], -1.0, 1.0)
        r2 = _clamp(axes_num["r2"], 0.0, 1.0)
        l2 = _clamp(axes_num["l2"], 0.0, 1.0)

    btns: Set[str] = set()
    if isinstance(raw.get("activeKeys"), list):
        for b in raw["activeKeys"]:
            s = str(b or "").strip().lower()
            if s:
                btns.add(s)
    if isinstance(buttons_field, list):
        for b in buttons_field:
            s = str(b or "").strip().lower()
            if s:
                btns.add(s)

    return {
        "lx": round(lx, 4),
        "ly": round(ly, 4),
        "rx": round(rx, 4),
        "ry": round(ry, 4),
        "r2": round(r2, 4),
        "l2": round(l2, 4),
        "buttons": sorted(btns),
    }


def action_to_act16(act: Dict[str, Any]) -> List[float]:
    vec = [0.0] * 16
    vec[0] = round(_clamp(_finite_float(act.get("lx"), 0.0), -1.0, 1.0), 4)
    vec[1] = round(_clamp(_finite_float(act.get("ly"), 0.0), -1.0, 1.0), 4)
    vec[2] = round(_clamp(_finite_float(act.get("rx"), 0.0), -1.0, 1.0), 4)
    vec[3] = round(_clamp(_finite_float(act.get("ry"), 0.0), -1.0, 1.0), 4)
    vec[4] = round(_clamp(_finite_float(act.get("r2"), 0.0), 0.0, 1.0), 4)
    vec[5] = round(_clamp(_finite_float(act.get("l2"), 0.0), 0.0, 1.0), 4)
    for b in act.get("buttons") or []:
        idx = ACT16_BUTTON_INDEX.get(str(b).strip().lower())
        if idx is not None:
            vec[idx] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Unified Telemetry Row Normalization & Nearest Frame Lookup
# ---------------------------------------------------------------------------


def infer_k6_stage(s1_state: str, fsm_tag: str, explicit_stage: str) -> str:
    if explicit_stage and explicit_stage in K6_STAGE_ACTION_MASKS:
        return explicit_stage
    clean = strip_tag_prefix(fsm_tag).lower()
    if clean:
        if "k3_hotwire" in clean or "hotwire" in clean or "mash_circle" in clean:
            return "qte_mash_circle"
        if clean.startswith("lockpick_") or "qte_lockpick" in clean:
            return "qte_lockpick"
        if "mash_square" in clean or clean.startswith("steal_break_window") or "qte_hold_square" in clean:
            return "qte_mash_square"
        if (
            clean.startswith("steal_hold_tri")
            or clean.startswith("steal_wake_cam")
            or "door_prompt" in clean
            or "qte_hold_tri" in clean
        ):
            return "door_prompt_triangle"
        if "switch_seat" in clean:
            return "switch_seat"
        if "paynspray" in clean or "map_waypoint" in clean or "set_waypoint" in clean:
            return "map_waypoint"
        if "sell_car" in clean or "sell_menu" in clean or clean == "opt_a_pass_menu":
            return "sell_car_menu"
        if (
            clean.startswith("opt_a_pass_on_foot")
            or "scan_" in clean
            or "move_to_car" in clean
            or clean.startswith("steal_wait_seated")
        ):
            return "on_foot"
        if (
            clean.startswith("opt_a_")
            or "corridor_sf" in clean
            or clean in (
                "crash_cut_brake",
                "upper_hood_brake",
                "upper_hood_pullout",
                "drop_phantom_l2",
                "ood_caution",
                "cruise_floor",
                "ego_stuck_rev",
                "bumper_unstuck",
                "highspeed_steer",
                "block_bailout",
                "drive",
            )
        ):
            return "driving"
    if s1_state == "menu":
        return "sell_car_menu"
    if s1_state == "in_vehicle":
        return "driving"
    if s1_state in ("on_foot", "in_water"):
        return "on_foot"
    return "none"


def normalize_telemetry_row(raw: Dict[str, Any], index: int, base_ts: float) -> Dict[str, Any]:
    """Normalize a raw JSONL telemetry row from `V3SlidingWindowBuffer`, `V3ClipFrameTelemetry`, or `actions.jsonl`."""
    # Unpack nested `obs` from `actions.jsonl` (`human_packs` / `auto_sysid_packs`) without overwriting top-level keys
    if isinstance(raw.get("obs"), dict):
        merged = dict(raw["obs"])
        merged.update(raw)
        raw = merged

    if "ts" in raw and raw.get("ts") is not None:
        ts = _finite_float(raw.get("ts"), base_ts + index * 0.1)
    elif "tSec" in raw and raw.get("tSec") is not None:
        ts = base_ts + _finite_float(raw.get("tSec"), index / 15.0)
    elif "monotonicNs" in raw and raw.get("monotonicNs") is not None:
        ts = base_ts + _finite_float(raw.get("monotonicNs"), 0.0) * 1e-9
    else:
        ts = base_ts + index * 0.1

    s1_state = str(raw.get("s1State") or raw.get("s1") or "unknown").strip()
    fsm_obj = raw.get("minimalFSM") if isinstance(raw.get("minimalFSM"), dict) else {}

    fsm_tag = str(
        raw.get("fsmLastTag")
        or raw.get("fsmTag")
        or raw.get("lastTag")
        or fsm_obj.get("lastTag")
        or ""
    ).strip()

    call_stack_raw = (
        raw.get("fsmCallStack")
        if isinstance(raw.get("fsmCallStack"), list)
        else (
            raw.get("activeCallStack")
            if isinstance(raw.get("activeCallStack"), list)
            else (fsm_obj.get("activeCallStack") if isinstance(fsm_obj.get("activeCallStack"), list) else [])
        )
    )
    call_stack = [str(s).strip() for s in call_stack_raw if str(s).strip()]

    guard_flags = (
        raw.get("guardFlags")
        if isinstance(raw.get("guardFlags"), dict)
        else (fsm_obj.get("guardFlags") if isinstance(fsm_obj.get("guardFlags"), dict) else {})
    )

    last_masked_raw = (
        guard_flags.get("lastMaskedInputs")
        if isinstance(guard_flags.get("lastMaskedInputs"), list)
        else raw.get("maskedInputs")
    )
    last_masked = (
        [str(x).strip() for x in last_masked_raw if str(x).strip()]
        if isinstance(last_masked_raw, list)
        else []
    )

    explicit_stage = str(guard_flags.get("actionMaskStage") or "").strip()
    stage = infer_k6_stage(s1_state, fsm_tag, explicit_stage)

    # Raw neural proposal (`rawAct` in sliding window, `mlAct` in clip telemetry)
    raw_neural_src = raw.get("rawAct") if isinstance(raw.get("rawAct"), dict) else raw.get("mlAct")
    act_neg_neural = normalize_action_dict(raw_neural_src)
    # Merge neural buttons if separately provided on raw row
    if isinstance(raw.get("rawActButtons"), list) and not act_neg_neural["buttons"]:
        act_neg_neural["buttons"] = sorted(
            {str(b).strip().lower() for b in raw["rawActButtons"] if str(b).strip()}
        )

    # Executed SF / K6 / SysID action (`actCont`, `fsmAction`, `action` in actions.jsonl, `lastAct`, `lastAction`, `appliedAction`)
    pos_src = (
        raw.get("actCont")
        if isinstance(raw.get("actCont"), dict)
        else (
            raw.get("fsmAction")
            if isinstance(raw.get("fsmAction"), dict)
            else (
                raw.get("action")
                if isinstance(raw.get("action"), dict)
                else (
                    raw.get("lastAct")
                    if isinstance(raw.get("lastAct"), dict)
                    else (
                        raw.get("lastAction")
                        if isinstance(raw.get("lastAction"), dict)
                        else raw.get("appliedAction")
                    )
                )
            )
        )
    )
    act_pos_sf = normalize_action_dict(pos_src)

    applied_tag = ""
    if isinstance(raw.get("appliedAction"), dict):
        applied_tag = str(raw["appliedAction"].get("tag") or "")

    act_conf_opt = _optional_finite_float(raw.get("actConf"))
    ood_conf_opt = _optional_finite_float(raw.get("oodConf"))

    return {
        "idx": index,
        "ts": ts,
        "s1State": s1_state,
        "activeIntentNode": str(raw.get("activeIntentNode") or ""),
        "motionEma": _finite_float(raw.get("motionEma", raw.get("motion")), 0.0),
        "rawFrameDiff": _finite_float(raw.get("rawFrameDiff"), 0.0),
        "egoSpeed": _finite_float(raw.get("egoSpeed"), 0.0),
        "hasEgoSpeedField": ("egoSpeed" in raw and raw.get("egoSpeed") is not None),
        "closingRateC": _finite_float(raw.get("closingRateC"), 0.0),
        "rawNeuralRiskProb": _finite_float(raw.get("rawNeuralRiskProb", raw.get("riskProb")), 0.0),
        "stuckProb": _finite_float(raw.get("stuckProb", raw.get("visionStuckProb")), 0.0),
        "gpsDetected": bool(
            raw.get("gpsDetected", False)
            or (_finite_float(raw.get("minimapGpsConf"), 0.0) >= 0.25)
        ),
        "minimapGpsConf": _optional_finite_float(raw.get("minimapGpsConf")),
        "actConf": act_conf_opt,
        "oodConf": ood_conf_opt,
        "fsmActive": bool(raw.get("fsmActive", fsm_obj.get("active", True))),
        "fsmDryRun": bool(raw.get("fsmDryRun", fsm_obj.get("dryRun", False))),
        "fsmEntrySkill": str(raw.get("fsmEntrySkill") or fsm_obj.get("entrySkill") or ""),
        "fsmLastTag": fsm_tag,
        "cleanTag": strip_tag_prefix(fsm_tag),
        "fsmCallStack": call_stack,
        "actionMaskStage": stage,
        "lastMaskedInputs": last_masked,
        "forceCorridorSF": bool(guard_flags.get("forceCorridorSF", False)),
        "k3NeedsHotwire": bool(guard_flags.get("k3NeedsHotwire", False)),
        "actionPosSF": act_pos_sf,
        "actionNegNeural": act_neg_neural,
        "appliedTag": applied_tag,
        "corridorDepth9": raw.get("corridorDepth9") if isinstance(raw.get("corridorDepth9"), list) else None,
        "corridorRoad9": raw.get("corridorRoad9") if isinstance(raw.get("corridorRoad9"), list) else None,
        "upperHoodLCR": raw.get("upperHoodLCR") if isinstance(raw.get("upperHoodLCR"), list) else None,
        "minimapNavSteer": _optional_finite_float(raw.get("minimapNavSteer")),
        "hudViolation": bool(raw.get("hudViolation", False) or raw.get("hasHudOverlay", False)),
        "policyWeight": _finite_float(raw.get("policyWeight"), 1.0),
        "isAutoSysId": bool(raw.get("isAutoSysId", False)),
        "isOpenLoopExcitation": bool(raw.get("isOpenLoopExcitation", False)),
        "egoSpeedZeroAnchor": bool(raw.get("egoSpeedZeroAnchor", False)),
        "risk05": _finite_float(raw.get("risk05"), 0.0),
    }


class FrameIndex:
    """Fast nearest-neighbor lookup mapping telemetry timestamp -> `frames/frame_XXXX.jpg`."""

    def __init__(self, entries: Sequence[Tuple[float, str]]) -> None:
        ordered = sorted(entries, key=lambda x: x[0])
        self.timestamps = [e[0] for e in ordered]
        self.paths = [e[1] for e in ordered]

    @classmethod
    def from_window_dir(cls, folder: pathlib.Path, summary_doc: Dict[str, Any]) -> "FrameIndex":
        entries: List[Tuple[float, str]] = []
        frames_list = summary_doc.get("frames")
        if isinstance(frames_list, list):
            for item in frames_list:
                if not isinstance(item, dict):
                    continue
                rel = str(item.get("relativePath") or item.get("filename") or "").strip()
                ts = _optional_finite_float(item.get("ts"))
                if rel and ts is not None:
                    full = folder / rel
                    entries.append((ts, str(full if full.exists() else pathlib.Path(rel))))
        if not entries:
            frames_dir = folder / "frames"
            if frames_dir.is_dir():
                for idx, jpg in enumerate(sorted(frames_dir.glob("*.jpg"))):
                    entries.append((float(idx) * 0.5, str(jpg)))
        return cls(entries)

    def nearest(self, ts: float, max_dt_sec: float = 1.25) -> Tuple[Optional[str], Optional[float]]:
        if not self.timestamps:
            return None, None
        pos = bisect.bisect_left(self.timestamps, ts)
        best_idx = -1
        best_dt = float("inf")
        for cand in (pos - 1, pos):
            if 0 <= cand < len(self.timestamps):
                dt = abs(self.timestamps[cand] - ts)
                if dt < best_dt:
                    best_dt = dt
                    best_idx = cand
        if best_idx >= 0 and best_dt <= max_dt_sec:
            return self.paths[best_idx], round(best_dt * 1000.0, 1)
        return None, None


# ---------------------------------------------------------------------------
# Quality Gates: 0%-HUD Violation & >10s Dead-Wall Marathon Filtering
# ---------------------------------------------------------------------------

HUD_VIOLATION_NAME_RE = re.compile(r"(?:^|[_\-/])(hud_review|with_hud|hud_overlay|burnin_hud)(?:$|[_\-/.])", re.I)
ZERO_HUD_SAFE_RE = re.compile(r"(?:zero_hud|0pct_hud|0hud|no_hud|clean_0hud)", re.I)


def check_source_hud_violation(
    source_dir: pathlib.Path,
    meta_doc: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
) -> Optional[str]:
    """Return a non-empty rejection reason if the source violates the 100% 0%-HUD rule."""
    path_str = str(source_dir)
    if not ZERO_HUD_SAFE_RE.search(path_str) and HUD_VIOLATION_NAME_RE.search(path_str):
        return f"path_indicates_hud_burnin:{source_dir.name}"

    if meta_doc.get("hudOverlay") is True or meta_doc.get("hud") is True or meta_doc.get("hasHud") is True:
        return "metadata_hud_flag_true"
    if meta_doc.get("zeroHud") is False or meta_doc.get("cleanZeroHud") is False:
        return "metadata_zero_hud_false"

    hud_flagged_rows = sum(1 for r in rows if r.get("hudViolation"))
    if hud_flagged_rows > 0:
        return f"telemetry_hud_violation_rows:{hud_flagged_rows}"
    return None


def detect_dead_wall_marathons(
    rows: Sequence[Dict[str, Any]],
    max_dead_wall_sec: float = 10.0,
) -> Tuple[Set[int], List[Dict[str, Any]]]:
    """
    Identify contiguous spans > `max_dead_wall_sec` where an active movement command
    (`r2 >= 0.25` or `|ly| >= 0.35`) produces zero visual progress (`motionEma < 0.35`
    and `rawFrameDiff < 1.2`).
    Returns `(quarantined_row_indices, rejected_span_records)`.
    """
    quarantined: Set[int] = set()
    spans: List[Dict[str, Any]] = []
    if not rows:
        return quarantined, spans

    start_i: Optional[int] = None
    for i, r in enumerate(rows):
        pos_act = r["actionPosSF"]
        active_push = pos_act["r2"] >= 0.25 or abs(pos_act["ly"]) >= 0.35
        zero_progress = r["motionEma"] < 0.35 and r["rawFrameDiff"] < 1.2
        is_dead_wall_tick = active_push and zero_progress

        if is_dead_wall_tick:
            if start_i is None:
                start_i = i
        else:
            if start_i is not None:
                dur = rows[i - 1]["ts"] - rows[start_i]["ts"]
                if dur > max_dead_wall_sec:
                    for k in range(start_i, i):
                        quarantined.add(k)
                    spans.append(
                        {
                            "start_idx": start_i,
                            "end_idx": i - 1,
                            "start_ts": round(rows[start_i]["ts"], 3),
                            "end_ts": round(rows[i - 1]["ts"], 3),
                            "duration_sec": round(dur, 3),
                            "reason": f"dead_wall_marathon_gt_{max_dead_wall_sec:.1f}s",
                        }
                    )
                start_i = None

    if start_i is not None:
        dur = rows[-1]["ts"] - rows[start_i]["ts"]
        if dur > max_dead_wall_sec:
            for k in range(start_i, len(rows)):
                quarantined.add(k)
            spans.append(
                {
                    "start_idx": start_i,
                    "end_idx": len(rows) - 1,
                    "start_ts": round(rows[start_i]["ts"], 3),
                    "end_ts": round(rows[-1]["ts"], 3),
                    "duration_sec": round(dur, 3),
                    "reason": f"dead_wall_marathon_gt_{max_dead_wall_sec:.1f}s",
                }
            )

    return quarantined, spans


# ---------------------------------------------------------------------------
# Compact State Snapshot Builder for JSONL Training Shards
# ---------------------------------------------------------------------------


def build_state_dict(r: Dict[str, Any]) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "s1_state": r["s1State"],
        "active_intent_node": r["activeIntentNode"],
        "ego_speed": round(r["egoSpeed"], 4),
        "motion_ema": round(r["motionEma"], 4),
        "raw_frame_diff": round(r["rawFrameDiff"], 4),
        "raw_neural_risk_prob": round(r["rawNeuralRiskProb"], 4),
        "stuck_prob": round(r["stuckProb"], 4),
        "closing_rate_c": round(r["closingRateC"], 4),
        "gps_detected": r["gpsDetected"],
        "act_conf": round(r["actConf"], 4) if r["actConf"] is not None else None,
        "ood_conf": round(r["oodConf"], 4) if r["oodConf"] is not None else None,
        "action_mask_stage": r["actionMaskStage"],
        "fsm_tag": r["fsmLastTag"],
        "active_call_stack": list(r["fsmCallStack"]),
    }
    if r["corridorDepth9"] is not None:
        state["corridor_depth9"] = [round(_finite_float(x, 0.85), 4) for x in r["corridorDepth9"][:9]]
    if r["corridorRoad9"] is not None:
        state["corridor_road9"] = [round(_finite_float(x, 0.50), 4) for x in r["corridorRoad9"][:9]]
    if r["upperHoodLCR"] is not None:
        state["upper_hood_lcr"] = [round(_finite_float(x, 0.85), 4) for x in r["upperHoodLCR"][:3]]
    if r["minimapNavSteer"] is not None:
        state["minimap_nav_steer"] = round(r["minimapNavSteer"], 4)
    return state


# ---------------------------------------------------------------------------
# Category 1: `k6_contrastive_dpo`
# ---------------------------------------------------------------------------


def evaluate_k6_violations_on_neural(stage: str, neg_act: Dict[str, Any], deadzone: float = 0.08) -> List[str]:
    """Check which axes/buttons proposed by `rawAct` would be blocked by GF K6 for `stage`."""
    spec = K6_STAGE_ACTION_MASKS.get(stage)
    if not spec:
        return []
    allow_axes: Set[str] = spec["allowAxes"]
    allow_btns: Set[str] = spec["allowButtons"]
    limits: Dict[str, Tuple[float, float]] = spec["axisLimits"]
    masked: List[str] = []

    for ax in ("lx", "ly", "rx", "ry", "l2", "r2"):
        val = _finite_float(neg_act.get(ax), 0.0)
        if ax not in allow_axes:
            if abs(val) >= deadzone:
                masked.append(f"axis:{ax}")
        elif ax in limits:
            lo, hi = limits[ax]
            if val < lo - 1e-4 or val > hi + 1e-4:
                masked.append(f"axis:{ax}")

    for btn in neg_act.get("buttons") or []:
        b = str(btn).strip().lower()
        if b and b not in allow_btns:
            masked.append(f"btn:{b}")
    return masked


def extract_k6_contrastive_dpo(
    source_id: str,
    rows: Sequence[Dict[str, Any]],
    frame_index: FrameIndex,
    quarantined: Set[int],
) -> Tuple[List[Dict[str, Any]], int, Dict[str, int]]:
    """
    Extract DPO / Advantage-Weighted BC contrastive pairs `(state, action_pos_sf, action_neg_neural, masked_inputs)`.
    """
    samples: List[Dict[str, Any]] = []
    reason_counts: Dict[str, int] = {}
    span_count = 0
    in_span = False

    for i, r in enumerate(rows):
        if i in quarantined:
            in_span = False
            continue
        # Skip human/external Web API override ticks or `policyWeight == 0.0` open-loop SysID weave ticks
        # so `action_pos_sf` never teaches imitation policy heads to weave drunkenly or coast into hazards.
        if "Web Control API" in r["appliedTag"] or r.get("policyWeight", 1.0) <= 0.0:
            in_span = False
            continue

        pos_act = r["actionPosSF"]
        neg_act = r["actionNegNeural"]
        stage = r["actionMaskStage"]
        clean_tag = r["cleanTag"]

        # Stage-S1 consistency & S1-false-onfoot guard:
        # 1) Never treat a `driving` SF action emitted while `on_foot` as a positive DPO teacher.
        # 2) Never penalize raw neural `r2` vehicle throttle (`r2 >= 0.20, |ly| < 0.15`) under `stage == "on_foot"`
        #    when S1 misclassified a stationary cargo van on light cobblestone as `on_foot` (#379 R7 finding).
        if stage == "driving" and r["s1State"] == "on_foot":
            in_span = False
            continue
        if (
            stage == "on_foot"
            and r["s1State"] == "on_foot"
            and neg_act["r2"] >= 0.20
            and abs(neg_act["ly"]) < 0.15
            and not neg_act["buttons"]
        ):
            in_span = False
            continue

        explicit_masked = list(r["lastMaskedInputs"])
        virtual_masked = evaluate_k6_violations_on_neural(stage, neg_act, deadzone=0.08)
        merged_masked = sorted(set(explicit_masked) | set(virtual_masked))

        reasons: List[str] = []
        if explicit_masked:
            reasons.append("k6_last_masked_inputs")
        if "btn:triangle" in merged_masked or clean_tag == "block_bailout":
            reasons.append("blocked_triangle_bailout")
        if "axis:rx" in merged_masked and abs(neg_act["rx"]) >= 0.08:
            reasons.append("blocked_rx_spin")
        if "btn:square" in merged_masked:
            reasons.append("blocked_square_brawl")
        if "axis:ly" in merged_masked and abs(neg_act["ly"]) >= 0.12:
            reasons.append("blocked_illegal_ly_axis")
        if clean_tag in ("drop_phantom_l2", "opt_a_drop_phantom_l2") and neg_act["l2"] >= 0.10 and pos_act["l2"] <= 0.02:
            reasons.append("blocked_phantom_l2_brake")
            if "axis:l2_phantom" not in merged_masked:
                merged_masked.append("axis:l2_phantom")
        if (
            clean_tag in ("ego_stuck_rev", "bumper_unstuck", "upper_hood_brake", "crash_cut_brake", "opt_a_crash_cut_brake")
            and neg_act["r2"] >= 0.40
            and pos_act["l2"] >= 0.40
            and pos_act["r2"] <= 0.05
        ):
            reasons.append("sf_emergency_brake_or_rev_vs_neural_throttle")
        if (
            r["fsmLastTag"].startswith("pos:")
            and stage == "driving"
            and (pos_act["lx"] * neg_act["lx"] < -0.02)
            and abs(pos_act["lx"] - neg_act["lx"]) >= 0.65
        ):
            reasons.append("sf_opposite_steer_hazard_override")

        if not reasons:
            in_span = False
            continue

        if not in_span:
            span_count += 1
            in_span = True

        act16_pos = action_to_act16(pos_act)
        act16_neg = action_to_act16(neg_act)
        l1_margin = round(sum(abs(a - b) for a, b in zip(act16_pos, act16_neg)), 4)
        # Filter out sub-deadzone FP16 residual noise (e.g. `ry=0.003, r2=0.03` triggering `1e-6` K6 mask)
        if l1_margin < 0.08:
            continue

        for rsn in reasons:
            reason_counts[rsn] = reason_counts.get(rsn, 0) + 1

        frame_path, frame_dt_ms = frame_index.nearest(r["ts"])
        samples.append(
            {
                "sample_id": f"{source_id}__k6dpo_{i:04d}",
                "category": CAT_K6_DPO,
                "source_id": source_id,
                "row_idx": i,
                "ts": round(r["ts"], 4),
                "nearest_frame_path": frame_path,
                "nearest_frame_dt_ms": frame_dt_ms,
                "state": build_state_dict(r),
                "action_pos_sf": pos_act,
                "action_neg_neural": neg_act,
                "act16_pos_sf": act16_pos,
                "act16_neg_neural": act16_neg,
                "masked_inputs": merged_masked,
                "violation_reasons": reasons,
                "dpo_l1_margin": l1_margin,
            }
        )

    return samples, span_count, reason_counts


# ---------------------------------------------------------------------------
# Category 2: `corridor_dagger_distill`
# ---------------------------------------------------------------------------


def _is_corridor_low_conf_row(r: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Check whether row `r` satisfies the `corridor_dagger_distill` frame criteria:
      - `policyWeight > 0.0` (never distill open-loop SysID S-curve weave excitations into BC policy!)
      - `s1State == "in_vehicle"`
      - `fsmLastTag == "pos:corridor_sf_drive"` (or `corridor_sf_drive` / `sysid_pack_c_curb_parallel` intervention)
      - Low neural confidence: `actConf < 0.80` or `oodConf < 0.78`
        (When `V3SlidingWindowBuffer` omits `actConf`/`oodConf` fields and `forceCorridorSF == False`,
        `pos:corridor_sf_drive` only triggers inside `opt_a_toggle_shield` on `actConf < 0.80 || oodConf < 0.78`.)
      - Smooth progress: `motionEma >= 1.8`, `rawFrameDiff < 25.0`
    """
    if r.get("policyWeight", 1.0) <= 0.0:
        return False, ""
    if r["s1State"] != "in_vehicle":
        return False, ""
    if (
        r["fsmLastTag"] != "pos:corridor_sf_drive"
        and "curb_parallel" not in r["cleanTag"]
        and "curb_keepout" not in r["cleanTag"]
    ):
        return False, ""
    if r["motionEma"] < 1.8 or r["rawFrameDiff"] >= 25.0:
        return False, ""

    act_c = r["actConf"]
    ood_c = r["oodConf"]
    if act_c is not None or ood_c is not None:
        is_low = (act_c is not None and act_c < 0.80) or (ood_c is not None and ood_c < 0.78)
        return (is_low, "explicit_low_conf" if is_low else "")

    if not r["forceCorridorSF"]:
        return True, "implicit_sf_low_conf_takeover"
    return False, ""


def extract_corridor_dagger_distill(
    source_id: str,
    rows: Sequence[Dict[str, Any]],
    frame_index: FrameIndex,
    quarantined: Set[int],
    min_span_sec: float = 2.0,
) -> Tuple[List[Dict[str, Any]], int, float]:
    """
    Extract `>= 2.0s` smooth low-confidence `pos:corridor_sf_drive` spans with 0 crashes.
    """
    samples: List[Dict[str, Any]] = []
    span_count = 0
    total_dur_sec = 0.0

    cur_indices: List[int] = []
    cur_modes: List[str] = []

    def flush_span() -> None:
        nonlocal span_count, total_dur_sec
        if len(cur_indices) < 2:
            return
        i0, i1 = cur_indices[0], cur_indices[-1]
        dur = rows[i1]["ts"] - rows[i0]["ts"]
        if dur + 1e-6 < min_span_sec:
            return
        # Confirm 0 crash cuts (`rawFrameDiff >= 25`) anywhere inside `[i0, i1]`
        if any(rows[k]["rawFrameDiff"] >= 25.0 for k in range(i0, i1 + 1)):
            return

        span_id = f"{source_id}__corridor_span_{span_count:03d}"
        span_count += 1
        total_dur_sec += dur
        mean_motion = sum(rows[k]["motionEma"] for k in cur_indices) / len(cur_indices)

        for k, mode in zip(cur_indices, cur_modes):
            rk = rows[k]
            frame_path, frame_dt_ms = frame_index.nearest(rk["ts"])
            samples.append(
                {
                    "sample_id": f"{source_id}__corridor_{k:04d}",
                    "category": CAT_CORRIDOR_DAGGER,
                    "source_id": source_id,
                    "span_id": span_id,
                    "span_duration_sec": round(dur, 3),
                    "span_mean_motion": round(mean_motion, 3),
                    "low_conf_trigger": mode,
                    "row_idx": k,
                    "ts": round(rk["ts"], 4),
                    "nearest_frame_path": frame_path,
                    "nearest_frame_dt_ms": frame_dt_ms,
                    "state": build_state_dict(rk),
                    "target_action_corridor_sf": rk["actionPosSF"],
                    "act16_target_corridor_sf": action_to_act16(rk["actionPosSF"]),
                    "raw_neural_proposal": rk["actionNegNeural"],
                }
            )

    for i, r in enumerate(rows):
        if i in quarantined:
            flush_span()
            cur_indices = []
            cur_modes = []
            continue
        ok, mode = _is_corridor_low_conf_row(r)
        if ok:
            if cur_indices and (r["ts"] - rows[cur_indices[-1]]["ts"]) > 1.50:
                flush_span()
                cur_indices = []
                cur_modes = []
            cur_indices.append(i)
            cur_modes.append(mode)
        else:
            flush_span()
            cur_indices = []
            cur_modes = []

    flush_span()
    return samples, span_count, round(total_dur_sec, 3)


# ---------------------------------------------------------------------------
# Category 3: `pre_crash_and_stuck_10s`
# ---------------------------------------------------------------------------


def _classify_failure_trigger(r: Dict[str, Any]) -> Optional[str]:
    clean = r["cleanTag"].lower()
    if (
        clean in ("upper_hood_brake", "opt_a_upper_hood_brake")
        or "nearmiss" in clean
        or "last06_brake" in clean
        or "last06_swerve" in clean
        or "emergency_brake" in clean
        or "evasive_swerve" in clean
        or "sysid_a_brake" in clean
        or "sysid_a_swerve" in clean
    ):
        return "upper_hood_brake"
    if (
        r["rawFrameDiff"] > 35.0
        or clean in ("crash_cut_brake", "opt_a_crash_cut_brake")
        or "bumper_tap" in clean
        or "coasting_tap" in clean
        or "post_tap" in clean
        or r.get("risk05", 0.0) >= 0.5
    ):
        return "crash_camera_cut_gt35"
    if clean in ("ego_stuck_rev", "bumper_unstuck"):
        return "ego_stuck_rev"
    return None


def _maybe_slice_mp4_clip(
    mp4_path: Optional[pathlib.Path],
    clip_start_offset_sec: float,
    clip_dur_sec: float,
    out_mp4: pathlib.Path,
) -> bool:
    if mp4_path is None or not mp4_path.is_file():
        return False
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, clip_start_offset_sec):.3f}",
        "-i",
        str(mp4_path),
        "-t",
        f"{max(0.5, clip_dur_sec):.3f}",
        "-c",
        "copy",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    return res.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 0


def extract_pre_crash_and_stuck_10s(
    source_id: str,
    rows: Sequence[Dict[str, Any]],
    frame_index: FrameIndex,
    quarantined: Set[int],
    lookback_sec: float = 10.0,
    onset_cooldown_sec: float = 3.5,
    sibling_mp4: Optional[pathlib.Path] = None,
    clips_out_dir: Optional[pathlib.Path] = None,
) -> Tuple[List[Dict[str, Any]], int, Dict[str, int], int]:
    """
    Detect failure onsets (`rawFrameDiff > 35`, `upper_hood_brake`, `ego_stuck_rev`) and slice
    up to `10.0s` of pre-event context annotated with `time_to_failure_sec` & `target_risk_soft`.
    """
    samples: List[Dict[str, Any]] = []
    trigger_counts: Dict[str, int] = {}
    span_count = 0
    sliced_clips = 0
    if not rows:
        return samples, 0, trigger_counts, 0

    t0_source = rows[0]["ts"]
    last_event_ts_by_kind: Dict[str, float] = {}
    prev_kind: Optional[str] = None

    for i, r in enumerate(rows):
        kind = _classify_failure_trigger(r)
        is_rising_edge = (kind is not None) and (kind != prev_kind)
        prev_kind = kind
        if not is_rising_edge or kind is None:
            continue

        t_event = r["ts"]
        last_ts = last_event_ts_by_kind.get(kind, -1e18)
        if (t_event - last_ts) < onset_cooldown_sec:
            continue

        win_start_ts = t_event - lookback_sec
        window_indices = [
            k
            for k in range(0, i + 1)
            if rows[k]["ts"] >= win_start_ts - 1e-6 and k not in quarantined
        ]
        # Require meaningful pre-failure lead-in (>= 0.8s and >= 4 samples)
        if len(window_indices) < 4 or (t_event - rows[window_indices[0]]["ts"]) < 0.8:
            continue
        # Vehicle failure triggers require predominantly in-vehicle context (>= 50%),
        # preventing on-foot S1-flicker false triggers from polluting 11D PhysRisk driving targets.
        in_veh_count = sum(1 for k in window_indices if rows[k]["s1State"] == "in_vehicle")
        if (in_veh_count / len(window_indices)) < 0.50:
            continue

        last_event_ts_by_kind[kind] = t_event
        trigger_counts[kind] = trigger_counts.get(kind, 0) + 1
        event_id = f"{source_id}__prefail_{span_count:03d}_{kind}"
        span_count += 1

        sliced_clip_rel: Optional[str] = None
        if clips_out_dir is not None and sibling_mp4 is not None:
            clip_start_off = max(0.0, rows[window_indices[0]]["ts"] - t0_source)
            clip_dur = max(1.0, t_event - rows[window_indices[0]]["ts"])
            out_mp4 = clips_out_dir / f"{event_id}.mp4"
            if _maybe_slice_mp4_clip(sibling_mp4, clip_start_off, clip_dur, out_mp4):
                sliced_clips += 1
                sliced_clip_rel = str(out_mp4)

        for k in window_indices:
            rk = rows[k]
            ttf = max(0.0, t_event - rk["ts"])
            # Exponential soft risk ramp (tau = 2.5s) + 1.5s hard binary horizon matching V3.3 PhysRisk
            risk_soft = round(math.exp(-ttf / 2.5), 4)
            risk_hard_1p5s = 1 if ttf <= 1.5 else 0
            frame_path, frame_dt_ms = frame_index.nearest(rk["ts"])
            samples.append(
                {
                    "sample_id": f"{event_id}__f{k:04d}",
                    "category": CAT_PRE_CRASH_10S,
                    "source_id": source_id,
                    "event_id": event_id,
                    "failure_trigger": kind,
                    "event_ts": round(t_event, 4),
                    "row_idx": k,
                    "ts": round(rk["ts"], 4),
                    "time_to_failure_sec": round(ttf, 3),
                    "target_risk_soft": risk_soft,
                    "target_risk_hard_1p5s": risk_hard_1p5s,
                    "nearest_frame_path": frame_path,
                    "nearest_frame_dt_ms": frame_dt_ms,
                    "sliced_clip_path": sliced_clip_rel,
                    "state": build_state_dict(rk),
                    "executed_action": rk["actionPosSF"],
                    "raw_neural_proposal": rk["actionNegNeural"],
                }
            )

    return samples, span_count, trigger_counts, sliced_clips


# ---------------------------------------------------------------------------
# Category 4: `ego_speed_zero_calibration`
# ---------------------------------------------------------------------------


def _stationary_vehicle_reason(r: Dict[str, Any], window_reason: str) -> Optional[str]:
    if r["s1State"] != "in_vehicle":
        return None
    if not r["hasEgoSpeedField"]:
        return None
    if r["motionEma"] >= 0.25 or r["rawFrameDiff"] >= 2.0:
        return None
    if r.get("egoSpeedZeroAnchor"):
        return "explicit_sysid_ego_zero_anchor"

    pos_act = r["actionPosSF"]
    call_stack_lower = " ".join(r["fsmCallStack"]).lower()
    win_reason_lower = window_reason.lower()

    if pos_act["r2"] <= 0.02 and pos_act["l2"] <= 0.05:
        return "r2_zero_parked_or_coasting_stop"
    if r["k3NeedsHotwire"] or "hotwire" in r["cleanTag"].lower() or "k3_hotwire" in call_stack_lower:
        return "unignited_k3_vehicle"
    if (
        "switch_seat" in win_reason_lower
        or "switch_seat" in r["cleanTag"].lower()
        or "switch_seat" in call_stack_lower
    ):
        return "wrong_seat_stationary"
    if pos_act["r2"] >= 0.30 and pos_act["l2"] <= 0.02:
        return "throttled_zero_motion_curb_or_unignited"
    return None


def extract_ego_speed_zero_calibration(
    source_id: str,
    rows: Sequence[Dict[str, Any]],
    frame_index: FrameIndex,
    window_reason: str = "",
    min_span_sec: float = 0.4,
    min_biased_ego_speed: float = 0.08,
) -> Tuple[List[Dict[str, Any]], int, List[float]]:
    """
    Extract stationary `in_vehicle` spans (`motion < 0.25`, `r2 == 0` or unignited/wrong-seat)
    where V3.3 outputs biased non-zero `egoSpeed` (`>= 0.08`, typically `0.14-0.28`),
    auto-labeling `target_ego_speed = 0.0`.
    """
    samples: List[Dict[str, Any]] = []
    measured_speeds: List[float] = []
    span_count = 0

    cur_span: List[Tuple[int, str]] = []

    def flush_span() -> None:
        nonlocal span_count
        if len(cur_span) < 3:
            return
        i0, i1 = cur_span[0][0], cur_span[-1][0]
        dur = rows[i1]["ts"] - rows[i0]["ts"]
        if dur + 1e-6 < min_span_sec:
            return
        biased_entries = [
            (idx, rsn)
            for (idx, rsn) in cur_span
            if rows[idx]["egoSpeed"] >= min_biased_ego_speed or rows[idx].get("egoSpeedZeroAnchor")
        ]
        if not biased_entries:
            return

        span_id = f"{source_id}__egozero_span_{span_count:03d}"
        span_count += 1
        for idx, rsn in biased_entries:
            rk = rows[idx]
            spd = round(rk["egoSpeed"], 4)
            measured_speeds.append(spd)
            frame_path, frame_dt_ms = frame_index.nearest(rk["ts"])
            samples.append(
                {
                    "sample_id": f"{source_id}__egozero_{idx:04d}",
                    "category": CAT_EGO_ZERO_CAL,
                    "source_id": source_id,
                    "span_id": span_id,
                    "span_duration_sec": round(dur, 3),
                    "stationary_reason": rsn,
                    "row_idx": idx,
                    "ts": round(rk["ts"], 4),
                    "measured_ego_speed": spd,
                    "target_ego_speed": 0.0,
                    "ego_speed_bias_error": spd,
                    "nearest_frame_path": frame_path,
                    "nearest_frame_dt_ms": frame_dt_ms,
                    "state": build_state_dict(rk),
                    "executed_action": rk["actionPosSF"],
                }
            )

    for i, r in enumerate(rows):
        rsn = _stationary_vehicle_reason(r, window_reason)
        if rsn is not None:
            if cur_span and (r["ts"] - rows[cur_span[-1][0]]["ts"]) > 1.50:
                flush_span()
                cur_span = []
            cur_span.append((i, rsn))
        else:
            flush_span()
            cur_span = []

    flush_span()
    return samples, span_count, measured_speeds


# ---------------------------------------------------------------------------
# Category 5: `hierarchical_skill_transitions`
# ---------------------------------------------------------------------------


def detect_active_micro_skill(r: Dict[str, Any]) -> Optional[str]:
    """Resolve the active micro-skill from `fsmCallStack`, `actionMaskStage`, or `fsmLastTag`."""
    # 1. Innermost target skill on `fsmCallStack`
    for node in reversed(r["fsmCallStack"]):
        if node in TARGET_MICRO_SKILLS:
            return node

    # 2. Explicit K6 stage or tag-based micro-skill (e.g. inline `door_prompt_triangle` inside `steal_car`)
    stage = r["actionMaskStage"]
    clean = r["cleanTag"].lower()
    if stage == "switch_seat" or "switch_seat" in clean:
        return "switch_seat"
    if stage == "qte_lockpick" or clean.startswith("lockpick_") or "qte_lockpick" in clean:
        return "qte_lockpick"
    if "k3_hotwire" in clean or "hotwire" in clean:
        return "k3_hotwire"
    if (
        stage == "door_prompt_triangle"
        or clean.startswith("steal_hold_tri")
        or clean.startswith("steal_wake_cam")
        or "door_prompt" in clean
    ):
        return "door_prompt_triangle"
    if stage == "map_waypoint" or "paynspray" in clean or "waypoint" in clean:
        return "set_paynspray_waypoint"
    if stage == "sell_car_menu" or clean.startswith("sell_menu"):
        return "sell_car_menu"
    if stage == "qte_mash_square" or clean.startswith("steal_break_window") or "mash_square" in clean:
        return "qte_mash_square"
    if "menu_atlas" in clean or "navigate_menu" in clean:
        return "navigate_menu_atlas"
    if "lock_and_approach" in clean or clean in ("acquire_target", "approach_flank", "dock_at_door"):
        return "lock_and_approach_target"
    return None


def synthesize_call_stack(r: Dict[str, Any], micro_skill: str) -> List[str]:
    stack = list(r["fsmCallStack"])
    if not stack:
        entry = r["fsmEntrySkill"] or "main_loop"
        stack = [entry]
    if micro_skill not in stack:
        stack.append(micro_skill)
    return stack


def extract_hierarchical_skill_transitions(
    source_id: str,
    rows: Sequence[Dict[str, Any]],
    frame_index: FrameIndex,
    quarantined: Set[int],
    done_horizon_sec: float = 0.50,
) -> Tuple[List[Dict[str, Any]], int, int, int, Dict[str, int]]:
    """
    Extract micro-skill episodes & call/return boundaries annotated with `activeCallStack`
    and `stage_done_target` (`1.0` in the final `0.5s` before `return`, `0.0` earlier or if
    truncated at window end without returning).
    """
    samples: List[Dict[str, Any]] = []
    skill_breakdown: Dict[str, int] = {}
    episode_count = 0
    completed_returns = 0
    stage_done_pos_count = 0
    if not rows:
        return samples, 0, 0, 0, skill_breakdown

    row_skills = [None if i in quarantined else detect_active_micro_skill(r) for i, r in enumerate(rows)]

    i = 0
    n = len(rows)
    while i < n:
        sk = row_skills[i]
        if sk is None:
            i += 1
            continue
        j = i
        while j + 1 < n and row_skills[j + 1] == sk:
            j += 1

        # Episode spans `[i, j]` inclusive
        returned = (j + 1) < n and row_skills[j + 1] != sk
        # Verify post-return subgoal completion: e.g. `door_prompt_triangle` must not be marked
        # `stage_done_target = 1.0` if it aborted on a 1-frame `in_vehicle` false-positive flicker
        # that immediately reverted to `on_foot`.
        verified_return_success = returned
        if returned and sk == "door_prompt_triangle":
            lookahead = rows[j + 1 : min(n, j + 5)]
            next_sk = row_skills[j + 1]
            in_veh_after = sum(1 for rx in lookahead if rx["s1State"] == "in_vehicle")
            entered_veh_subskill = next_sk in ("qte_lockpick", "switch_seat", "k3_hotwire")
            if not entered_veh_subskill and in_veh_after < 2:
                verified_return_success = False
        elif returned and sk == "set_paynspray_waypoint":
            # Closed-loop purple GPS verification: if >= 1.2s of post-exit in_vehicle observations
            # exist and GPS route never lit up, treat as failed waypoint attempt (stage_done_target = 0.0).
            lookahead = rows[j + 1 : min(n, j + 25)]
            in_veh_follow = [rx for rx in lookahead if rx["s1State"] == "in_vehicle"]
            if len(in_veh_follow) >= 4:
                follow_span = in_veh_follow[-1]["ts"] - in_veh_follow[0]["ts"]
                any_gps = any(rx["gpsDetected"] for rx in lookahead)
                if follow_span >= 1.2 and not any_gps:
                    verified_return_success = False

        ep_id = f"{source_id}__skill_{episode_count:03d}_{sk}"
        episode_count += 1
        if verified_return_success:
            completed_returns += 1
        skill_breakdown[sk] = skill_breakdown.get(sk, 0) + 1

        caller_stack = list(rows[i - 1]["fsmCallStack"]) if i > 0 else list(rows[i]["fsmCallStack"])
        caller_skill = caller_stack[-1] if caller_stack and caller_stack[-1] != sk else (
            caller_stack[-2] if len(caller_stack) >= 2 else (rows[i]["fsmEntrySkill"] or "main_loop")
        )
        next_after_return = (
            (row_skills[j + 1] or rows[j + 1]["cleanTag"] or rows[j + 1]["actionMaskStage"])
            if returned
            else "window_end_truncated"
        )
        t_return_boundary = rows[j]["ts"]

        # Include `[i, j]` plus optional 1 post-return boundary routing anchor `j + 1`
        export_range = list(range(i, j + 1))
        if returned and (j + 1) not in quarantined:
            export_range.append(j + 1)

        for k in export_range:
            rk = rows[k]
            is_post_return = k == (j + 1)
            if is_post_return:
                boundary_event = "return_to_caller"
                stage_done_target = 0.0
                time_to_return: Optional[float] = 0.0
                active_stack = list(rk["fsmCallStack"]) or [caller_skill]
            else:
                active_stack = synthesize_call_stack(rk, sk)
                if verified_return_success:
                    ttr = max(0.0, t_return_boundary - rk["ts"])
                    time_to_return = round(ttr, 3)
                    is_final_half_sec = (ttr <= done_horizon_sec + 1e-6) or (k == j)
                    stage_done_target = 1.0 if is_final_half_sec else 0.0
                else:
                    time_to_return = round(max(0.0, t_return_boundary - rk["ts"]), 3) if returned else None
                    stage_done_target = 0.0

                if k == i and stage_done_target == 1.0:
                    boundary_event = "call_and_pre_return_0p5s"
                elif k == i:
                    boundary_event = "call_entry"
                elif stage_done_target == 1.0:
                    boundary_event = "pre_return_0p5s"
                else:
                    boundary_event = "in_skill"

            if stage_done_target == 1.0:
                stage_done_pos_count += 1

            frame_path, frame_dt_ms = frame_index.nearest(rk["ts"])
            samples.append(
                {
                    "sample_id": f"{ep_id}__f{k:04d}",
                    "category": CAT_SKILL_TRANSITIONS,
                    "source_id": source_id,
                    "episode_id": ep_id,
                    "micro_skill": sk,
                    "caller_skill": caller_skill,
                    "next_on_return": next_after_return,
                    "terminated_by_return": returned,
                    "verified_subgoal_success": verified_return_success,
                    "boundary_event": boundary_event,
                    "activeCallStack": active_stack,
                    "time_to_return_sec": time_to_return,
                    "stage_done_target": stage_done_target,
                    "row_idx": k,
                    "ts": round(rk["ts"], 4),
                    "nearest_frame_path": frame_path,
                    "nearest_frame_dt_ms": frame_dt_ms,
                    "state": build_state_dict(rk),
                    "target_action_sf": rk["actionPosSF"],
                    "act16_target_sf": action_to_act16(rk["actionPosSF"]),
                }
            )

        i = j + 1

    return samples, episode_count, completed_returns, stage_done_pos_count, skill_breakdown


# ---------------------------------------------------------------------------
# Source Discovery & Full Harvest Pipeline
# ---------------------------------------------------------------------------


def load_excluded_clip_ids(exclude_file: Optional[pathlib.Path]) -> Set[str]:
    if exclude_file is None or not exclude_file.is_file():
        return set()
    try:
        doc = json.loads(exclude_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    out: Set[str] = set()
    for entry in doc.get("excludedClips") or []:
        if isinstance(entry, dict) and entry.get("clipId"):
            out.add(str(entry["clipId"]).strip())
        elif isinstance(entry, str) and entry.strip():
            out.add(entry.strip())
    return out


def discover_telemetry_sources(roots: Sequence[pathlib.Path]) -> List[Tuple[str, pathlib.Path, pathlib.Path]]:
    """
    Discover `(source_type, source_dir, data_path)` across `debug_windows/*` and trial folders.
    Supports:
      - `<dir>/telemetry_window.jsonl` (`debug_window`)
      - `<dir>/telemetry.jsonl` (`live_trial`)
      - `<dir>/*trial*_telemetry.json` (`live_trial_json` — non-overlapping pre-window trial prefix)
    """
    found: List[Tuple[str, pathlib.Path, pathlib.Path]] = []
    seen_paths: Set[pathlib.Path] = set()

    for root in roots:
        if not root.exists():
            continue
        candidates: List[Tuple[str, pathlib.Path, pathlib.Path]] = []
        if root.is_file():
            if root.name == "telemetry_window.jsonl":
                candidates.append(("debug_window", root.parent, root))
            elif root.name == "telemetry.jsonl":
                candidates.append(("live_trial", root.parent, root))
            elif root.name == "actions.jsonl":
                candidates.append(("sysid_pack_episode", root.parent, root))
            elif root.name.endswith("_telemetry.json"):
                candidates.append(("live_trial_json", root.parent, root))
        elif root.is_dir():
            for name in ("telemetry_window.jsonl", "telemetry.jsonl", "actions.jsonl"):
                stype = (
                    "debug_window"
                    if name == "telemetry_window.jsonl"
                    else ("sysid_pack_episode" if name == "actions.jsonl" else "live_trial")
                )
                direct = root / name
                if direct.is_file():
                    candidates.append((stype, direct.parent, direct))
                for p in sorted(root.glob(f"*/{name}")):
                    candidates.append((stype, p.parent, p))
                for p in sorted(root.glob(f"*/*/{name}")):
                    candidates.append((stype, p.parent, p))
            for p in sorted(root.glob("*_telemetry.json")):
                if p.is_file():
                    candidates.append(("live_trial_json", p.parent, p))

        for stype, sdir, dpath in candidates:
            resolved = dpath.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            found.append((stype, sdir, dpath))

    found.sort(key=lambda item: (0 if item[0] == "debug_window" else 1, item[2].stem, str(item[2])))
    return found


def load_trial_json_rows(
    trial_json_path: pathlib.Path,
    known_window_folders: Set[str],
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], FrameIndex, Optional[pathlib.Path]]:
    """
    Load a `trial*_telemetry.json` artifact produced by live trials, fusing its linked 0%-HUD
    `clipStartRes.telemetryPath` (when present) with its 1Hz `samples` (callStack, egoSpeed,
    gpsDetected, corridor9) and trimming `[cutoff_t_sec, end]` when its `windowDump` is already
    present in `known_window_folders` so zero frames are double-counted.
    """
    doc = json.loads(trial_json_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return trial_json_path.stem, {}, [], FrameIndex([]), None

    trial_id = str(doc.get("meaning") or doc.get("trialId") or trial_json_path.stem).strip()
    win_dump = doc.get("windowDump") if isinstance(doc.get("windowDump"), dict) else {}
    win_folder = str(win_dump.get("folderName") or "").strip()
    win_start_ts = _optional_finite_float(win_dump.get("startTs"))
    win_end_ts = _optional_finite_float(win_dump.get("endTs"))
    win_span_sec = _finite_float(win_dump.get("spanSec"), 30.0)
    elapsed_sec = _finite_float(doc.get("elapsedSec"), 0.0)

    has_overlapping_window = bool(win_folder and win_folder in known_window_folders)
    cutoff_t_sec: Optional[float] = None
    if has_overlapping_window:
        cutoff_t_sec = max(0.0, elapsed_sec - win_span_sec - 0.15)

    if win_end_ts is not None and elapsed_sec > 0.0:
        base_ts = win_end_ts - elapsed_sec
    elif win_start_ts is not None:
        base_ts = win_start_ts - max(0.0, elapsed_sec - win_span_sec)
    else:
        base_ts = 1798160000.0

    samples_1hz = doc.get("samples") if isinstance(doc.get("samples"), list) else []
    samples_by_t: List[Tuple[float, Dict[str, Any]]] = []
    for s in samples_1hz:
        if isinstance(s, dict):
            samples_by_t.append((_finite_float(s.get("t"), 0.0), s))
    samples_by_t.sort(key=lambda x: x[0])
    s_times = [x[0] for x in samples_by_t]

    def nearest_1hz(t_rel: float) -> Dict[str, Any]:
        if not samples_by_t:
            return {}
        pos = bisect.bisect_left(s_times, t_rel)
        best: Dict[str, Any] = {}
        best_dt = 0.75
        for cand in (pos - 1, pos):
            if 0 <= cand < len(samples_by_t):
                dt = abs(samples_by_t[cand][0] - t_rel)
                if dt <= best_dt:
                    best_dt = dt
                    best = samples_by_t[cand][1]
        return best

    clip_res = doc.get("clipStartRes") if isinstance(doc.get("clipStartRes"), dict) else {}
    clip_telem_str = str(clip_res.get("telemetryPath") or "").strip()
    clip_telem_path = pathlib.Path(clip_telem_str) if clip_telem_str else None

    merged_raw_rows: List[Dict[str, Any]] = []
    if clip_telem_path is not None and clip_telem_path.is_file():
        for line in clip_telem_path.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            try:
                crow = json.loads(line_s)
            except json.JSONDecodeError:
                continue
            if not isinstance(crow, dict):
                continue
            t_rel = _finite_float(crow.get("tSec"), 0.0)
            if cutoff_t_sec is not None and t_rel >= cutoff_t_sec:
                continue
            enrich = nearest_1hz(t_rel)
            combined = dict(enrich)
            combined.update(crow)
            # Prevent 1Hz `guardFlags.actionMaskStage` blur when high-rate `crow.fsmTag` differs
            if strip_tag_prefix(str(crow.get("fsmTag") or "")) != strip_tag_prefix(str(enrich.get("lastTag") or "")):
                gf_orig = combined.get("guardFlags")
                gf_clean = dict(gf_orig) if isinstance(gf_orig, dict) else {}
                gf_clean.pop("actionMaskStage", None)
                combined["guardFlags"] = gf_clean
            combined["ts"] = base_ts + t_rel
            merged_raw_rows.append(combined)
    else:
        for t_rel, s in samples_by_t:
            if cutoff_t_sec is not None and t_rel >= cutoff_t_sec:
                continue
            row_copy = dict(s)
            row_copy["ts"] = base_ts + t_rel
            merged_raw_rows.append(row_copy)

    rows = [normalize_telemetry_row(r, idx, base_ts) for idx, r in enumerate(merged_raw_rows)]
    rows.sort(key=lambda r: (r["ts"], r["idx"]))

    # Build frame index from trial keyframes if present
    kf_entries: List[Tuple[float, str]] = []
    media = doc.get("mediaInfo") if isinstance(doc.get("mediaInfo"), dict) else {}
    kfs = media.get("keyframes") if isinstance(media.get("keyframes"), dict) else {}
    dur = _finite_float(media.get("durationSec"), elapsed_sec)
    for label, frac in (("start", 0.05), ("mid", 0.50), ("end", 0.95)):
        kp = str(kfs.get(label) or "").strip()
        if kp:
            kf_entries.append((base_ts + dur * frac, kp))

    mp4_str = str(doc.get("mp4Path") or "").strip()
    native_mp4_str = str(doc.get("nativeClipPath") or clip_res.get("clipPath") or "").strip()
    mp4_path = pathlib.Path(mp4_str) if mp4_str and pathlib.Path(mp4_str).is_file() else None
    meta = {
        "reason": str(doc.get("dumpReason") or trial_id),
        "startTs": base_ts,
        "trimmedOverlapWithWindow": win_folder if has_overlapping_window else "",
        "mp4Path": mp4_str,
        "nativeClipPath": native_mp4_str,
    }
    source_id = f"{trial_id}_prewindow" if has_overlapping_window else trial_id
    return source_id, meta, rows, FrameIndex(kf_entries), mp4_path


class VideoCatalogIndex:
    """
    Cross-links `@video-curator`'s `video_value_catalog.json` (`TIER_A_GOLD_60FPS_TRAIN`,
    `TIER_B_SILVER_30FPS_USABLE`, `TIER_C_FORENSIC_DEBUG_ONLY`, `TIER_D_REJECT_QUARANTINE`)
    into V3.4 training shards and `v34_harvest_manifest.json`.
    """

    def __init__(self, catalog_path: Optional[pathlib.Path]) -> None:
        self.catalog_path = catalog_path
        self.loaded = False
        self.catalog_summary: Dict[str, Any] = {}
        self.entries: List[Dict[str, Any]] = []
        self._by_key: Dict[str, Dict[str, Any]] = {}
        if catalog_path is not None and catalog_path.is_file():
            self._load(catalog_path)

    def _load(self, path: pathlib.Path) -> None:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        raw_items: List[Any] = []
        audit_root = AUDIT_ROOT
        if isinstance(doc, list):
            raw_items = doc
        elif isinstance(doc, dict):
            if isinstance(doc.get("summary"), dict):
                self.catalog_summary = doc["summary"]
            if doc.get("auditRoot"):
                audit_root = pathlib.Path(str(doc["auditRoot"]))
            for k in ("videos", "entries", "catalog", "items", "clips"):
                val = doc.get(k)
                if isinstance(val, list):
                    raw_items = val
                    break
                if isinstance(val, dict):
                    raw_items = list(val.values())
                    break

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            vf = item.get("videoForensics") if isinstance(item.get("videoForensics"), dict) else {}
            abs_p = str(item.get("absPath") or "").strip()
            rel_p = str(item.get("relPath") or item.get("rel_path") or "").strip()
            vpath = str(
                abs_p
                or rel_p
                or item.get("path")
                or item.get("videoPath")
                or item.get("video_path")
                or item.get("file")
                or ""
            ).strip()
            tier = str(item.get("tier") or item.get("classification") or "UNKNOWN").strip()
            eff_fps = _finite_float(
                vf.get(
                    "effectiveUniqueFps",
                    item.get(
                        "effectiveUniqueFps",
                        item.get("effective_unique_fps", item.get("uniqueFps", item.get("fps", 0.0))),
                    ),
                ),
                0.0,
            )
            peak_fps = _finite_float(vf.get("activeWindowUniqueFpsPeak", eff_fps), eff_fps)
            enc_fps = _finite_float(vf.get("encodedFps", vf.get("containerFps", eff_fps)), eff_fps)
            cont_fps = _finite_float(
                vf.get("containerFps", item.get("containerFps", item.get("container_fps", enc_fps))),
                enc_fps,
            )
            score = _finite_float(
                item.get("valueScore", item.get("value_score", item.get("behavioralValueScore", item.get("score", 0.0)))),
                0.0,
            )
            flow_60_flag = item.get("usableForV34OpticalFlow60Hz")
            flow_60_ok = (
                bool(flow_60_flag)
                if isinstance(flow_60_flag, bool)
                else bool(tier == "TIER_A_GOLD_60FPS_TRAIN" or eff_fps >= 42.0)
            )
            norm = {
                "path": rel_p or vpath,
                "abs_path": abs_p or vpath,
                "tier": tier,
                "tier_reason": str(item.get("tierReason") or ""),
                "effective_unique_fps": round(eff_fps, 2),
                "active_window_unique_fps_peak": round(peak_fps, 2),
                "encoded_fps": round(enc_fps, 2),
                "container_fps": round(cont_fps, 2),
                "value_score": round(score, 2),
                "is_exact_duplicate_copy": bool(item.get("isExactDuplicateCopy", False)),
                "is_ps5_fidelity_30hz_in_60hz": bool(vf.get("isPs5Fidelity30HzIn60HzStream", False)),
                "flow_60hz_eligible": flow_60_ok,
                "low_rate_or_s1_eligible": bool(
                    item.get("usableForV34LowRateOrS1", tier in ("TIER_A_GOLD_60FPS_TRAIN", "TIER_B_SILVER_30FPS_USABLE"))
                ),
            }
            self.entries.append(norm)
            key_candidates: Set[str] = set()
            for raw_k in (vpath, abs_p, rel_p, str(item.get("canonicalPath") or "").strip()):
                if not raw_k:
                    continue
                p_obj = pathlib.Path(raw_k)
                key_candidates.add(raw_k)
                key_candidates.add(p_obj.name)
                key_candidates.add(p_obj.stem)
                key_candidates.add(p_obj.parent.name)
                if not p_obj.is_absolute():
                    key_candidates.add(str((audit_root / p_obj).resolve()))
                    key_candidates.add(str((PROJECT_ROOT / p_obj).resolve()))
                else:
                    key_candidates.add(str(p_obj.resolve()))
            for key in key_candidates:
                if key and key not in ("clips_native", "clips_kept", "proofs_named", "live_trials_20261225", "v3_live_audit"):
                    self._by_key[key] = norm
            clip_id = str(item.get("clipId") or item.get("clip_id") or item.get("id") or "").strip()
            if clip_id:
                self._by_key[clip_id] = norm
        self.loaded = True

    def lookup(
        self,
        source_id: str,
        source_dir: pathlib.Path,
        sibling_mp4: Optional[pathlib.Path],
        meta_doc: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self.loaded:
            return None
        candidates: List[str] = []
        if sibling_mp4 is not None:
            candidates.extend([str(sibling_mp4.resolve()), str(sibling_mp4), sibling_mp4.name, sibling_mp4.stem])
        for k in ("mp4Path", "nativeClipPath", "videoPath", "clipPath"):
            val = str(meta_doc.get(k) or "").strip()
            if val:
                vp = pathlib.Path(val)
                candidates.extend([val, vp.name, vp.stem, vp.parent.name])
        clean_sid = source_id[:-10] if source_id.endswith("_prewindow") else source_id
        candidates.extend([source_id, clean_sid, source_dir.name])
        for c in candidates:
            if c and c in self._by_key:
                return self._by_key[c]
        # Substring stem fallback for trial meaning -> YYYYMMDD_HHMM_<meaning>.mp4
        if len(clean_sid) >= 8:
            for e in self.entries:
                ep = pathlib.Path(e["path"]).stem if e["path"] else ""
                if ep and clean_sid in ep:
                    return e
        return None

    def tier_ab_clip_dirs(self) -> List[pathlib.Path]:
        """Return canonical Tier-A / Tier-B clip directories that have a sibling telemetry.jsonl."""
        dirs: List[pathlib.Path] = []
        seen: Set[pathlib.Path] = set()
        for e in self.entries:
            if e.get("is_exact_duplicate_copy"):
                continue
            if e.get("tier") not in ("TIER_A_GOLD_60FPS_TRAIN", "TIER_B_SILVER_30FPS_USABLE"):
                continue
            ap = str(e.get("abs_path") or "").strip()
            if not ap:
                continue
            p = pathlib.Path(ap)
            if not p.is_file():
                continue
            parent = p.parent.resolve()
            # Never ingest raw `clips_native/*_ep_XX_*` SysID scratch recordings via `telemetry.jsonl`,
            # because unverified scratch attempts lack `policyWeight: 0.0` open-loop decoupling;
            # visually verified SysID episodes are ingested exclusively from `human_packs/*/ep_*/actions.jsonl`.
            if re.search(r"(?:^|_)ep_\d{2}_|sysid|scurve|nearmiss", parent.name, re.I):
                continue
            if parent not in seen and (parent / "telemetry.jsonl").is_file():
                seen.add(parent)
                dirs.append(parent)
        return dirs

    def summary_block(self, cross_linked_count: int) -> Dict[str, Any]:
        tier_counts: Dict[str, int] = {}
        unique_tier_counts: Dict[str, int] = {}
        tier_a: List[Dict[str, Any]] = []
        tier_b: List[Dict[str, Any]] = []
        for e in self.entries:
            t = e["tier"]
            tier_counts[t] = tier_counts.get(t, 0) + 1
            if not e.get("is_exact_duplicate_copy"):
                unique_tier_counts[t] = unique_tier_counts.get(t, 0) + 1
                if t == "TIER_A_GOLD_60FPS_TRAIN":
                    tier_a.append(e)
                elif t == "TIER_B_SILVER_30FPS_USABLE":
                    tier_b.append(e)
        return {
            "catalog_loaded": self.loaded,
            "catalog_path": str(self.catalog_path) if self.catalog_path else "",
            "total_videos_indexed": len(self.entries),
            "unique_canonical_recordings": self.catalog_summary.get(
                "uniqueCanonicalRecordings", sum(unique_tier_counts.values())
            ),
            "tier_counts_all_files": tier_counts,
            "tier_counts_unique_recordings": self.catalog_summary.get(
                "tierCountsUniqueRecordings", unique_tier_counts
            ),
            "forensic_highlights": self.catalog_summary.get("forensicHighlights", {}),
            "recommended_canonical_clips_for_v34": self.catalog_summary.get(
                "recommendedCanonicalClipsForV34", []
            )[:15],
            "cross_linked_accepted_sources": cross_linked_count,
            "tier_a_gold_60fps_count": len(tier_a),
            "tier_b_silver_30fps_count": len(tier_b),
            "tier_a_gold_60fps_clips": tier_a[:25],
            "tier_b_silver_30fps_clips": tier_b[:25],
        }


def find_sibling_zero_hud_mp4(source_dir: pathlib.Path) -> Optional[pathlib.Path]:
    named = sorted(
        p
        for p in source_dir.glob("*.mp4")
        if not HUD_VIOLATION_NAME_RE.search(p.name)
    )
    return named[0] if named else None


def run_harvest(
    roots: Sequence[pathlib.Path],
    output_dir: pathlib.Path,
    exclude_file: Optional[pathlib.Path] = DEFAULT_EXCLUDE_FILE,
    video_catalog_file: Optional[pathlib.Path] = DEFAULT_VIDEO_CATALOG_FILE,
    max_dead_wall_sec: float = 10.0,
    slice_clips: bool = False,
) -> Dict[str, Any]:
    excluded_ids = load_excluded_clip_ids(exclude_file)
    video_catalog = VideoCatalogIndex(video_catalog_file)
    cross_linked_sources_count = 0
    discovered = discover_telemetry_sources(roots)

    # Also auto-discover canonical Tier-A (Gold 60FPS) & Tier-B (Silver 30FPS) clips from
    # `video_value_catalog.json` when using the default real catalog, skipping any clipDir
    # already referenced by a discovered `live_trial_json` so zero frames are duplicated.
    if video_catalog.loaded and video_catalog_file == DEFAULT_VIDEO_CATALOG_FILE:
        seen_resolved: Set[pathlib.Path] = {p.resolve() for (_, _, p) in discovered}
        linked_clip_dirs: Set[pathlib.Path] = set()
        for stype, _, jpath in discovered:
            if stype == "live_trial_json":
                try:
                    tdoc = json.loads(jpath.read_text(encoding="utf-8"))
                    cr = tdoc.get("clipStartRes") if isinstance(tdoc, dict) else None
                    cd = str(cr.get("clipDir") or "").strip() if isinstance(cr, dict) else ""
                    if cd and pathlib.Path(cd).exists():
                        linked_clip_dirs.add(pathlib.Path(cd).resolve())
                except (OSError, json.JSONDecodeError):
                    pass
        for cdir in video_catalog.tier_ab_clip_dirs():
            if cdir in linked_clip_dirs:
                continue
            tpath = (cdir / "telemetry.jsonl").resolve()
            if tpath not in seen_resolved:
                seen_resolved.add(tpath)
                discovered.append(("catalog_tier_ab_clip", cdir, tpath))
    known_window_folders: Set[str] = {
        sdir.name for (stype, sdir, _) in discovered if stype == "debug_window"
    }
    # Map windowDump folderName -> sibling trial video info so 30s debug_windows also cross-link their trial MP4 tier!
    window_to_trial_mp4: Dict[str, str] = {}
    for stype, _, jpath in discovered:
        if stype == "live_trial_json":
            try:
                tdoc = json.loads(jpath.read_text(encoding="utf-8"))
                wd = tdoc.get("windowDump") if isinstance(tdoc, dict) else None
                wf = str(wd.get("folderName") or "").strip() if isinstance(wd, dict) else ""
                mp4s = str(tdoc.get("mp4Path") or "").strip() if isinstance(tdoc, dict) else ""
                if wf and mp4s:
                    window_to_trial_mp4[wf] = mp4s
            except (OSError, json.JSONDecodeError):
                pass

    shards_dir = output_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = (output_dir / "clips") if slice_clips else None

    by_category: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in ALL_CATEGORIES}
    accepted_sources: List[Dict[str, Any]] = []
    rejected_sources: List[Dict[str, Any]] = []
    rejected_dead_wall_spans: List[Dict[str, Any]] = []

    k6_span_total = 0
    k6_reason_totals: Dict[str, int] = {}

    corridor_span_total = 0
    corridor_dur_total = 0.0

    prefail_span_total = 0
    prefail_trigger_totals: Dict[str, int] = {}
    prefail_sliced_clips = 0

    egozero_span_total = 0
    egozero_measured_all: List[float] = []

    skill_episode_total = 0
    skill_completed_return_total = 0
    skill_stage_done_pos_total = 0
    skill_breakdown_totals: Dict[str, int] = {}

    sysid_episodes_count = 0
    sysid_open_loop_w0_frames = 0
    sysid_policy_w1_frames = 0
    sysid_zero_anchor_frames = 0
    sysid_packs_breakdown: Dict[str, int] = {}

    for stype, sdir, jsonl_path in discovered:
        if stype == "live_trial_json":
            try:
                source_id, meta_doc, rows, frame_index, sibling_mp4 = load_trial_json_rows(
                    jsonl_path, known_window_folders
                )
            except (OSError, json.JSONDecodeError) as exc:
                rejected_sources.append(
                    {
                        "source_id": jsonl_path.stem,
                        "path": str(jsonl_path),
                        "rejection_reason": f"io_or_json_error:{exc}",
                    }
                )
                continue
            parse_errors = 0
            if not rows:
                # Entire 30s trial already covered by its windowDump; skip silently without error
                continue
        else:
            source_id = sdir.name
            if source_id in excluded_ids:
                rejected_sources.append(
                    {
                        "source_id": source_id,
                        "path": str(sdir),
                        "rejection_reason": "quarantined_in_training_exclude_clips",
                    }
                )
                continue

            meta_doc = {}
            for meta_name in ("summary.json", "meta.json"):
                mp = sdir / meta_name
                if mp.is_file():
                    try:
                        loaded = json.loads(mp.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            meta_doc.update(loaded)
                    except (OSError, json.JSONDecodeError):
                        pass

            raw_rows: List[Dict[str, Any]] = []
            parse_errors = 0
            try:
                with jsonl_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            obj = json.loads(stripped)
                            if isinstance(obj, dict):
                                raw_rows.append(obj)
                            else:
                                parse_errors += 1
                        except json.JSONDecodeError:
                            parse_errors += 1
            except OSError as exc:
                rejected_sources.append(
                    {
                        "source_id": source_id,
                        "path": str(sdir),
                        "rejection_reason": f"io_error:{exc}",
                    }
                )
                continue

            if not raw_rows:
                rejected_sources.append(
                    {
                        "source_id": source_id,
                        "path": str(sdir),
                        "rejection_reason": "empty_telemetry_jsonl",
                    }
                )
                continue

            base_ts = _finite_float(meta_doc.get("startTs", meta_doc.get("createdAt")), 1798160000.0)
            rows = [normalize_telemetry_row(r, idx, base_ts) for idx, r in enumerate(raw_rows)]
            rows.sort(key=lambda r: (r["ts"], r["idx"]))
            frame_index = FrameIndex.from_window_dir(sdir, meta_doc)
            sibling_mp4 = find_sibling_zero_hud_mp4(sdir)

        if source_id in excluded_ids:
            rejected_sources.append(
                {
                    "source_id": source_id,
                    "path": str(jsonl_path),
                    "rejection_reason": "quarantined_in_training_exclude_clips",
                }
            )
            continue

        if source_id in window_to_trial_mp4 and "mp4Path" not in meta_doc:
            meta_doc["mp4Path"] = window_to_trial_mp4[source_id]
        vid_entry = video_catalog.lookup(source_id, sdir, sibling_mp4, meta_doc)
        if vid_entry is not None and vid_entry.get("tier") == "TIER_D_REJECT_QUARANTINE":
            rejected_sources.append(
                {
                    "source_id": source_id,
                    "path": str(jsonl_path),
                    "rejection_reason": "video_catalog_tier_d_quarantine",
                    "video_path": vid_entry.get("path", ""),
                }
            )
            continue

        # Quality Filter 1: 100% 0%-HUD Enforcement
        hud_err = check_source_hud_violation(sdir, meta_doc, rows)
        if hud_err is not None:
            rejected_sources.append(
                {
                    "source_id": source_id,
                    "path": str(sdir),
                    "rejection_reason": f"zero_hud_violation:{hud_err}",
                }
            )
            continue

        # Quality Filter 2: >10s Dead-Wall Marathon Enforcement
        quarantined_idxs, dw_spans = detect_dead_wall_marathons(rows, max_dead_wall_sec=max_dead_wall_sec)
        for sp in dw_spans:
            sp_copy = dict(sp)
            sp_copy["source_id"] = source_id
            rejected_dead_wall_spans.append(sp_copy)

        if meta_doc.get("deadWallMarathon") is True or (
            rows and (len(quarantined_idxs) / len(rows)) >= 0.80
        ):
            rejected_sources.append(
                {
                    "source_id": source_id,
                    "path": str(sdir),
                    "rejection_reason": f"dead_wall_marathon_gt_{max_dead_wall_sec:.1f}s",
                    "quarantined_rows": len(quarantined_idxs),
                    "total_rows": len(rows),
                }
            )
            continue

        window_reason = str(meta_doc.get("reason") or meta_doc.get("label") or meta_doc.get("pack") or "")
        if stype == "sysid_pack_episode" or any(r.get("isAutoSysId") for r in rows):
            sysid_episodes_count += 1
            pack_key = str(meta_doc.get("pack") or sdir.parent.name or "sysid_pack")
            sysid_packs_breakdown[pack_key] = sysid_packs_breakdown.get(pack_key, 0) + 1
            for r in rows:
                if r.get("policyWeight", 1.0) <= 0.0:
                    sysid_open_loop_w0_frames += 1
                else:
                    sysid_policy_w1_frames += 1
                if r.get("egoSpeedZeroAnchor"):
                    sysid_zero_anchor_frames += 1

        # Run all 5 V3.4 extractors
        s_k6, n_k6_spans, k6_reasons = extract_k6_contrastive_dpo(
            source_id, rows, frame_index, quarantined_idxs
        )
        s_corr, n_corr_spans, corr_dur = extract_corridor_dagger_distill(
            source_id, rows, frame_index, quarantined_idxs
        )
        s_pre, n_pre_spans, pre_triggers, n_clips = extract_pre_crash_and_stuck_10s(
            source_id,
            rows,
            frame_index,
            quarantined_idxs,
            sibling_mp4=sibling_mp4,
            clips_out_dir=clips_dir,
        )
        s_ego, n_ego_spans, ego_vals = extract_ego_speed_zero_calibration(
            source_id, rows, frame_index, window_reason=window_reason
        )
        s_skill, n_skill_eps, n_skill_ret, n_done_pos, skill_bd = extract_hierarchical_skill_transitions(
            source_id, rows, frame_index, quarantined_idxs
        )

        if vid_entry is not None:
            cross_linked_sources_count += 1
            for seq in (s_k6, s_corr, s_pre, s_ego, s_skill):
                for rec in seq:
                    rec["video_tier"] = vid_entry["tier"]
                    rec["video_effective_unique_fps"] = vid_entry["effective_unique_fps"]
                    rec["flow_60hz_eligible"] = vid_entry["flow_60hz_eligible"]

        by_category[CAT_K6_DPO].extend(s_k6)
        by_category[CAT_CORRIDOR_DAGGER].extend(s_corr)
        by_category[CAT_PRE_CRASH_10S].extend(s_pre)
        by_category[CAT_EGO_ZERO_CAL].extend(s_ego)
        by_category[CAT_SKILL_TRANSITIONS].extend(s_skill)

        k6_span_total += n_k6_spans
        for k, v in k6_reasons.items():
            k6_reason_totals[k] = k6_reason_totals.get(k, 0) + v

        corridor_span_total += n_corr_spans
        corridor_dur_total += corr_dur

        prefail_span_total += n_pre_spans
        for k, v in pre_triggers.items():
            prefail_trigger_totals[k] = prefail_trigger_totals.get(k, 0) + v
        prefail_sliced_clips += n_clips

        egozero_span_total += n_ego_spans
        egozero_measured_all.extend(ego_vals)

        skill_episode_total += n_skill_eps
        skill_completed_return_total += n_skill_ret
        skill_stage_done_pos_total += n_done_pos
        for k, v in skill_bd.items():
            skill_breakdown_totals[k] = skill_breakdown_totals.get(k, 0) + v

        span_sec = max(0.0, rows[-1]["ts"] - rows[0]["ts"]) if len(rows) >= 2 else 0.0
        accepted_sources.append(
            {
                "source_id": source_id,
                "source_type": stype,
                "path": str(sdir),
                "telemetry_path": str(jsonl_path),
                "reason": window_reason,
                "raw_sample_count": len(rows),
                "parse_errors": parse_errors,
                "quarantined_dead_wall_rows": len(quarantined_idxs),
                "indexed_frames": len(frame_index.timestamps),
                "span_sec": round(span_sec, 3),
                "linked_video_tier": vid_entry["tier"] if vid_entry else None,
                "linked_video_effective_unique_fps": vid_entry["effective_unique_fps"] if vid_entry else None,
                "flow_60hz_eligible": vid_entry["flow_60hz_eligible"] if vid_entry else None,
                "harvested_counts": {
                    CAT_K6_DPO: len(s_k6),
                    CAT_CORRIDOR_DAGGER: len(s_corr),
                    CAT_PRE_CRASH_10S: len(s_pre),
                    CAT_EGO_ZERO_CAL: len(s_ego),
                    CAT_SKILL_TRANSITIONS: len(s_skill),
                },
            }
        )

    # Write ready-to-train JSONL shards (strictly finite JSON)
    shard_paths: Dict[str, str] = {}
    for cat in ALL_CATEGORIES:
        shard_file = shards_dir / f"{cat}.jsonl"
        lines_out = [
            json.dumps(sanitize_json(rec), sort_keys=True, allow_nan=False)
            for rec in by_category[cat]
        ]
        shard_file.write_text(("\n".join(lines_out) + ("\n" if lines_out else "")), encoding="utf-8")
        shard_paths[cat] = str(shard_file)

    total_samples = sum(len(by_category[c]) for c in ALL_CATEGORIES)
    total_spans = (
        k6_span_total
        + corridor_span_total
        + prefail_span_total
        + egozero_span_total
        + skill_episode_total
    )

    manifest: Dict[str, Any] = sanitize_json(
        {
            "schema_version": "v3.4-harvest-manifest-v1",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "harvester_script": "world_model/v3_live_audit/harvest_v34_training_data.py",
            "scanned_roots": [str(p) for p in roots],
            "output_dir": str(output_dir),
            "sources_discovered": len(discovered),
            "sources_accepted_count": len(accepted_sources),
            "sources_rejected_count": len(rejected_sources),
            "quality_filters": {
                "zero_hud_enforced": True,
                "max_dead_wall_marathon_sec": round(max_dead_wall_sec, 2),
                "excluded_clip_ids_count": len(excluded_ids),
                "rejected_sources": rejected_sources,
                "rejected_dead_wall_spans": rejected_dead_wall_spans,
            },
            "video_catalog_integration": video_catalog.summary_block(cross_linked_sources_count),
            "auto_sysid_packs_summary": {
                "episode_count": sysid_episodes_count,
                "packs_breakdown": sysid_packs_breakdown,
                "open_loop_flow_only_frames_policy_w0": sysid_open_loop_w0_frames,
                "policy_eligible_frames_policy_w1": sysid_policy_w1_frames,
                "ego_speed_zero_anchor_frames": sysid_zero_anchor_frames,
            },
            "categories": {
                CAT_K6_DPO: {
                    "sample_count": len(by_category[CAT_K6_DPO]),
                    "span_count": k6_span_total,
                    "violation_breakdown": k6_reason_totals,
                    "shard_path": shard_paths[CAT_K6_DPO],
                },
                CAT_CORRIDOR_DAGGER: {
                    "sample_count": len(by_category[CAT_CORRIDOR_DAGGER]),
                    "span_count": corridor_span_total,
                    "total_duration_sec": round(corridor_dur_total, 3),
                    "shard_path": shard_paths[CAT_CORRIDOR_DAGGER],
                },
                CAT_PRE_CRASH_10S: {
                    "sample_count": len(by_category[CAT_PRE_CRASH_10S]),
                    "span_count": prefail_span_total,
                    "trigger_breakdown": prefail_trigger_totals,
                    "sliced_clips_count": prefail_sliced_clips,
                    "shard_path": shard_paths[CAT_PRE_CRASH_10S],
                },
                CAT_EGO_ZERO_CAL: {
                    "sample_count": len(by_category[CAT_EGO_ZERO_CAL]),
                    "span_count": egozero_span_total,
                    "target_ego_speed": 0.0,
                    "measured_ego_speed_stats": metric_stats(egozero_measured_all),
                    "shard_path": shard_paths[CAT_EGO_ZERO_CAL],
                },
                CAT_SKILL_TRANSITIONS: {
                    "sample_count": len(by_category[CAT_SKILL_TRANSITIONS]),
                    "episode_count": skill_episode_total,
                    "completed_return_episodes": skill_completed_return_total,
                    "stage_done_positive_frames": skill_stage_done_pos_total,
                    "skill_breakdown": skill_breakdown_totals,
                    "shard_path": shard_paths[CAT_SKILL_TRANSITIONS],
                },
            },
            "totals": {
                "total_harvested_samples": total_samples,
                "total_harvested_spans_or_episodes": total_spans,
                "non_empty_categories": sum(1 for c in ALL_CATEGORIES if len(by_category[c]) > 0),
                "shard_files": shard_paths,
            },
            "sources_accepted": accepted_sources,
        }
    )

    manifest_path = output_dir / "v34_harvest_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


# ---------------------------------------------------------------------------
# Built-in `--self-test` Suite (Synthetic + Real Schema Verification)
# ---------------------------------------------------------------------------


def _write_jsonl(path: pathlib.Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def run_self_test() -> int:
    print("[self-test] Starting harvest_v34_training_data.py verification...")
    with tempfile.TemporaryDirectory(prefix="v34_harvest_selftest_") as tmp:
        tmp_root = pathlib.Path(tmp)
        synth_windows = tmp_root / "debug_windows"
        synth_out = tmp_root / "out_synth"

        # 1. Synthetic Window 1: 10Hz V3SlidingWindowBuffer schema covering all 5 categories
        w1 = synth_windows / "20261225_103000_window30s"
        (w1 / "frames").mkdir(parents=True, exist_ok=True)
        base_ts = 1798165000.0
        w1_rows: List[Dict[str, Any]] = []
        w1_frames: List[Dict[str, Any]] = []

        for f_idx in range(60):
            fname = f"frame_{f_idx:04d}.jpg"
            (w1 / "frames" / fname).write_bytes(b"\xff\xd8\xff\xe0JFIF_CLEAN_0HUD\xff\xd9")
            w1_frames.append(
                {
                    "index": f_idx,
                    "filename": fname,
                    "relativePath": f"frames/{fname}",
                    "ts": base_ts + f_idx * 0.5,
                    "tag": "test",
                    "bytes": 23,
                }
            )

        # Build 260 samples (26.0s @ 10Hz):
        # - t=0.0..1.4s (0..14): door_prompt_triangle -> return at 1.5s
        # - t=1.5..3.4s (15..34): qte_lockpick -> return at 3.5s
        # - t=3.5..5.4s (35..54): switch_seat (stationary wrong-seat, biased egoSpeed=0.21) -> return at 5.5s
        # - t=5.5..7.9s (55..79): stationary r2=0 egoSpeed=0.19 calibration + K6 masked triangle/rx/square
        # - t=8.0..12.9s (80..129): 5.0s smooth low-conf `pos:corridor_sf_drive` (`actConf=0.68`, `motion=4.6`)
        # - t=13.0..19.9s (130..199): lead-up driving into crash camera cut at idx=195 (`rawFrameDiff=42.8`) & `upper_hood_brake` at idx=196
        # - t=20.0..23.9s (200..239): `set_paynspray_waypoint` (200..219) -> return to driving (220..239)
        for idx in range(240):
            ts = base_ts + idx * 0.10
            if idx < 15:
                row = {
                    "ts": ts,
                    "s1State": "on_foot",
                    "activeIntentNode": "approach_car",
                    "motionEma": 0.4,
                    "rawFrameDiff": 0.9,
                    "egoSpeed": 0.0,
                    "closingRateC": 0.0,
                    "rawNeuralRiskProb": 0.10,
                    "stuckProb": 0.05,
                    "gpsDetected": False,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "pos:steal_hold_tri",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "steal_car"],
                    "guardFlags": {"actionMaskStage": "door_prompt_triangle", "lastMaskedInputs": []},
                    "actCont": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": 0, "activeKeys": ["triangle"]},
                    "rawAct": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0, "l2": 0.0},
                }
            elif idx < 35:
                row = {
                    "ts": ts,
                    "s1State": "in_vehicle",
                    "activeIntentNode": "steal_car",
                    "motionEma": 0.12,
                    "rawFrameDiff": 0.3,
                    "egoSpeed": 0.18,
                    "closingRateC": 0.0,
                    "rawNeuralRiskProb": 0.11,
                    "stuckProb": 0.10,
                    "gpsDetected": False,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "pos:lockpick_sweep",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "steal_car", "qte_lockpick"],
                    "guardFlags": {"actionMaskStage": "qte_lockpick", "lastMaskedInputs": []},
                    "actCont": {"lx": 0, "ly": 0, "rx": 18000, "ry": -12000, "r2": 0, "l2": 0, "buttons": 0, "activeKeys": []},
                    "rawAct": {"lx": 0.2, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.5, "l2": 0.0},
                }
            elif idx < 55:
                row = {
                    "ts": ts,
                    "s1State": "in_vehicle",
                    "activeIntentNode": "steal_car",
                    "motionEma": 0.08,
                    "rawFrameDiff": 0.2,
                    "egoSpeed": 0.215,
                    "closingRateC": 0.0,
                    "rawNeuralRiskProb": 0.12,
                    "stuckProb": 0.20,
                    "gpsDetected": False,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "pos:switch_seat_press",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield", "switch_seat"],
                    "guardFlags": {"actionMaskStage": "switch_seat", "lastMaskedInputs": ["btn:square"]},
                    "actCont": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": 0, "activeKeys": ["dpad_left"]},
                    "rawAct": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.4, "l2": 0.0, "buttons": ["square"]},
                }
            elif idx < 80:
                row = {
                    "ts": ts,
                    "s1State": "in_vehicle",
                    "activeIntentNode": "drive_to_paynspray",
                    "motionEma": 0.05,
                    "rawFrameDiff": 0.1,
                    "egoSpeed": 0.195,
                    "closingRateC": 0.0,
                    "rawNeuralRiskProb": 0.13,
                    "stuckProb": 0.15,
                    "gpsDetected": True,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "pos:block_bailout",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                    "guardFlags": {
                        "actionMaskStage": "driving",
                        "lastMaskedInputs": ["btn:triangle", "axis:rx"],
                    },
                    "actCont": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": 0, "activeKeys": []},
                    "rawAct": {"lx": 0.1, "ly": 0.0, "rx": 0.72, "ry": 0.0, "r2": 0.0, "l2": 0.0, "buttons": ["triangle"]},
                }
            elif idx < 130:
                row = {
                    "ts": ts,
                    "s1State": "in_vehicle",
                    "activeIntentNode": "drive_to_paynspray",
                    "actConf": 0.68,
                    "oodConf": 0.72,
                    "motionEma": 4.6,
                    "rawFrameDiff": 3.2,
                    "egoSpeed": 0.44,
                    "closingRateC": 0.01,
                    "rawNeuralRiskProb": 0.18,
                    "stuckProb": 0.04,
                    "gpsDetected": True,
                    "corridorDepth9": [0.42, 0.58, 0.76, 0.88, 0.91, 0.84, 0.71, 0.52, 0.31],
                    "corridorRoad9": [0.10, 0.35, 0.78, 0.95, 0.96, 0.88, 0.60, 0.20, 0.05],
                    "minimapNavSteer": -0.18,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "pos:corridor_sf_drive",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                    "guardFlags": {"actionMaskStage": "driving", "forceCorridorSF": False, "lastMaskedInputs": []},
                    "actCont": {"lx": -5900, "ly": 0, "rx": 0, "ry": 0, "r2": 166, "l2": 0, "buttons": 0, "activeKeys": []},
                    "rawAct": {"lx": 0.02, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.55, "l2": 0.0},
                }
            elif idx < 200:
                is_crash = idx == 195
                is_hood_brake = idx >= 196
                row = {
                    "ts": ts,
                    "s1State": "in_vehicle",
                    "activeIntentNode": "drive_to_paynspray",
                    "actConf": 0.84,
                    "oodConf": 0.82,
                    "motionEma": 5.2,
                    "rawFrameDiff": 42.8 if is_crash else 4.1,
                    "egoSpeed": 0.48,
                    "closingRateC": 0.09 if idx >= 185 else 0.01,
                    "rawNeuralRiskProb": 0.64 if idx >= 188 else 0.20,
                    "stuckProb": 0.05,
                    "gpsDetected": True,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "pos:upper_hood_brake" if is_hood_brake else "neural_passthrough",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                    "guardFlags": {"actionMaskStage": "driving", "lastMaskedInputs": []},
                    "actCont": {
                        "lx": -3000,
                        "ly": 0,
                        "rx": 0,
                        "ry": 0,
                        "r2": 0 if is_hood_brake else 180,
                        "l2": 230 if is_hood_brake else 0,
                        "buttons": 0,
                        "activeKeys": [],
                    },
                    "rawAct": {"lx": 0.05, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.78, "l2": 0.0},
                }
            elif idx < 220:
                row = {
                    "ts": ts,
                    "s1State": "map",
                    "activeIntentNode": "set_paynspray_waypoint",
                    "motionEma": 0.02,
                    "rawFrameDiff": 0.4,
                    "egoSpeed": 0.0,
                    "closingRateC": 0.0,
                    "rawNeuralRiskProb": 0.05,
                    "stuckProb": 0.0,
                    "gpsDetected": False,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "pos:set_paynspray_waypoint",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "set_paynspray_waypoint"],
                    "guardFlags": {"actionMaskStage": "map_waypoint", "lastMaskedInputs": []},
                    "actCont": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": 0, "activeKeys": ["cross"]},
                    "rawAct": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0, "l2": 0.0},
                }
            else:
                row = {
                    "ts": ts,
                    "s1State": "in_vehicle",
                    "activeIntentNode": "drive_to_paynspray",
                    "motionEma": 3.4,
                    "rawFrameDiff": 2.1,
                    "egoSpeed": 0.36,
                    "closingRateC": 0.0,
                    "rawNeuralRiskProb": 0.14,
                    "stuckProb": 0.03,
                    "gpsDetected": True,
                    "fsmActive": True,
                    "fsmEntrySkill": "main_loop",
                    "fsmLastTag": "neural_passthrough",
                    "fsmCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                    "guardFlags": {"actionMaskStage": "driving", "lastMaskedInputs": []},
                    "actCont": {"lx": -1200, "ly": 0, "rx": 0, "ry": 0, "r2": 150, "l2": 0, "buttons": 0, "activeKeys": []},
                    "rawAct": {"lx": -0.04, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.59, "l2": 0.0},
                }
            w1_rows.append(row)

        _write_jsonl(w1 / "telemetry_window.jsonl", w1_rows)
        (w1 / "summary.json").write_text(
            json.dumps({"ok": True, "startTs": base_ts, "reason": "synthetic_full_cycle", "frames": w1_frames}),
            encoding="utf-8",
        )

        # 2. Synthetic Window 2: HUD violation -> MUST BE REJECTED
        w2_hud = synth_windows / "20261225_103100_hud_review_bad"
        _write_jsonl(w2_hud / "telemetry_window.jsonl", w1_rows[:20])
        (w2_hud / "summary.json").write_text(json.dumps({"ok": True, "hudOverlay": True}), encoding="utf-8")

        # 3. Synthetic Window 3: >10s Dead-Wall Marathon (13.0s R2=0.85 with motion=0.05) -> MUST BE REJECTED
        w3_wall = synth_windows / "20261225_103200_window30s"
        wall_rows = [
            {
                "ts": base_ts + k * 0.10,
                "s1State": "in_vehicle",
                "actConf": 0.65,
                "oodConf": 0.65,
                "motionEma": 0.05,
                "rawFrameDiff": 0.04,
                "egoSpeed": 0.18,
                "fsmLastTag": "pos:corridor_sf_drive",
                "fsmCallStack": ["main_loop", "opt_a_toggle_shield"],
                "guardFlags": {"actionMaskStage": "driving", "lastMaskedInputs": []},
                "actCont": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 220, "l2": 0, "buttons": 0, "activeKeys": []},
                "rawAct": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.86, "l2": 0.0},
            }
            for k in range(135)
        ]
        _write_jsonl(w3_wall / "telemetry_window.jsonl", wall_rows)
        (w3_wall / "summary.json").write_text(json.dumps({"ok": True, "startTs": base_ts}), encoding="utf-8")

        # 4. Synthetic Window 4: Quarantined via `video_value_catalog.json` (`TIER_D_REJECT_QUARANTINE`)
        w4_tierd = synth_windows / "20261225_103300_window30s"
        _write_jsonl(w4_tierd / "telemetry_window.jsonl", w1_rows[:25])
        (w4_tierd / "summary.json").write_text(
            json.dumps({"ok": True, "startTs": base_ts, "mp4Path": "bad_corrupt_clip.mp4"}),
            encoding="utf-8",
        )
        synth_catalog = tmp_root / "video_value_catalog.json"
        synth_catalog.write_text(
            json.dumps(
                {
                    "videos": [
                        {
                            "path": "20261225_103000_window30s.mp4",
                            "clipId": "20261225_103000_window30s",
                            "tier": "TIER_A_GOLD_60FPS_TRAIN",
                            "effectiveUniqueFps": 54.2,
                            "valueScore": 92.5,
                        },
                        {
                            "path": "bad_corrupt_clip.mp4",
                            "tier": "TIER_D_REJECT_QUARANTINE",
                            "effectiveUniqueFps": 0.0,
                            "valueScore": 0.0,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

        manifest = run_harvest(
            [synth_windows],
            synth_out,
            exclude_file=None,
            video_catalog_file=synth_catalog,
            max_dead_wall_sec=10.0,
        )

        assert manifest["sources_discovered"] == 4, f"expected 4 discovered, got {manifest['sources_discovered']}"
        assert manifest["sources_accepted_count"] == 1, f"expected 1 accepted, got {manifest['sources_accepted_count']}"
        assert manifest["sources_rejected_count"] == 3, f"expected 3 rejected, got {manifest['sources_rejected_count']}"
        assert manifest["video_catalog_integration"]["catalog_loaded"] is True
        assert manifest["video_catalog_integration"]["tier_a_gold_60fps_count"] == 1
        assert manifest["sources_accepted"][0]["linked_video_tier"] == "TIER_A_GOLD_60FPS_TRAIN"
        assert manifest["sources_accepted"][0]["flow_60hz_eligible"] is True

        cats = manifest["categories"]
        for cat in ALL_CATEGORIES:
            cnt = cats[cat]["sample_count"]
            assert cnt > 0, f"[self-test] Category {cat} produced 0 samples!"
            shard_p = pathlib.Path(cats[cat]["shard_path"])
            assert shard_p.is_file(), f"Missing shard file {shard_p}"
            parsed_lines = [json.loads(line) for line in shard_p.read_text(encoding="utf-8").splitlines() if line]
            assert len(parsed_lines) == cnt, f"Shard line count mismatch for {cat}"

        # Verify Category 1 specific checks (triangle, rx, square blocked)
        k6_bd = cats[CAT_K6_DPO]["violation_breakdown"]
        assert k6_bd.get("blocked_triangle_bailout", 0) > 0, f"Missing triangle bailout in {k6_bd}"
        assert k6_bd.get("blocked_rx_spin", 0) > 0, f"Missing rx spin in {k6_bd}"
        assert k6_bd.get("blocked_square_brawl", 0) > 0, f"Missing square brawl in {k6_bd}"

        # Verify Category 2 duration >= 2.0s
        assert cats[CAT_CORRIDOR_DAGGER]["total_duration_sec"] >= 4.5, "Corridor span duration mismatch"

        # Verify Category 3 pre-crash 10s trigger
        pre_bd = cats[CAT_PRE_CRASH_10S]["trigger_breakdown"]
        assert pre_bd.get("crash_camera_cut_gt35", 0) == 1, f"Expected crash cut trigger in {pre_bd}"

        # Verify Category 4 target_ego_speed == 0.0
        ego_records = [
            json.loads(line)
            for line in pathlib.Path(cats[CAT_EGO_ZERO_CAL]["shard_path"]).read_text(encoding="utf-8").splitlines()
        ]
        assert all(r["target_ego_speed"] == 0.0 and r["measured_ego_speed"] >= 0.15 for r in ego_records)

        # Verify Category 5 stage_done_target == 1.0 ONLY in final 0.5s before return
        skill_records = [
            json.loads(line)
            for line in pathlib.Path(cats[CAT_SKILL_TRANSITIONS]["shard_path"]).read_text(encoding="utf-8").splitlines()
        ]
        pos_done = [r for r in skill_records if r["stage_done_target"] == 1.0]
        assert len(pos_done) >= 16, f"Expected >=16 stage_done=1.0 frames across 4 returned episodes, got {len(pos_done)}"
        assert all(
            r["terminated_by_return"] and r["time_to_return_sec"] is not None and r["time_to_return_sec"] <= 0.501
            for r in pos_done
        ), "Found stage_done_target=1.0 outside final 0.5s before return!"

        # 4. Real debug_windows schema smoke check (read-only into temp dir)
        if DEFAULT_DEBUG_WINDOWS_DIR.is_dir() and any(DEFAULT_DEBUG_WINDOWS_DIR.glob("*/telemetry_window.jsonl")):
            real_tmp_out = tmp_root / "out_real_smoke"
            real_manifest = run_harvest([DEFAULT_DEBUG_WINDOWS_DIR], real_tmp_out)
            assert real_manifest["sources_accepted_count"] >= 1, "Expected >=1 real debug_window accepted"
            assert real_manifest["totals"]["total_harvested_samples"] > 0, "Expected >0 real harvested samples"
            print(
                f"[self-test] Real debug_windows smoke PASS: accepted={real_manifest['sources_accepted_count']} "
                f"total_samples={real_manifest['totals']['total_harvested_samples']}"
            )

    print("[self-test] ALL 5 V3.4 extractors + quality gates (0%-HUD & >10s dead-wall) PASSED (rc=0).")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Harvest Next-Gen V3.4 training datasets from 30s sliding-window dumps and live trials."
    )
    p.add_argument(
        "--debug-windows-dir",
        type=pathlib.Path,
        default=DEFAULT_DEBUG_WINDOWS_DIR,
        help="Path to 30s sliding-window dumps directory (default: world_model/v3_live_audit/debug_windows).",
    )
    p.add_argument(
        "--live-trials-dir",
        type=pathlib.Path,
        default=DEFAULT_LIVE_TRIALS_DIR,
        help="Optional live trials directory (default: world_model/v3_live_audit/live_trials_20261225).",
    )
    p.add_argument(
        "--extra-source",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Additional window/trial folder(s) to scan (repeatable).",
    )
    p.add_argument(
        "--exclude-file",
        type=pathlib.Path,
        default=DEFAULT_EXCLUDE_FILE,
        help="Path to quarantined clip exclusion JSON.",
    )
    p.add_argument(
        "--video-catalog",
        type=pathlib.Path,
        default=DEFAULT_VIDEO_CATALOG_FILE,
        help="Optional video_value_catalog.json path from @video-curator for effective-FPS tier cross-linking.",
    )
    p.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for v34_harvest_manifest.json and JSONL shards.",
    )
    p.add_argument(
        "--max-dead-wall-sec",
        type=float,
        default=10.0,
        help="Maximum allowed dead-wall zero-motion duration before rejecting span/window (default: 10.0s).",
    )
    p.add_argument(
        "--slice-clips",
        action="store_true",
        help="Optionally slice 10s pre-crash/stuck MP4 clips via ffmpeg when sibling 0%%-HUD MP4s exist.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit tests across all 5 extractors on synthetic + real schemas.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    roots: List[pathlib.Path] = [args.debug_windows_dir]
    if args.live_trials_dir and args.live_trials_dir.exists():
        roots.append(args.live_trials_dir)
    for sp_dir in DEFAULT_SPECIALIST_DIRS:
        if sp_dir.exists():
            roots.append(sp_dir)
    for extra in args.extra_source:
        roots.append(extra)

    manifest = run_harvest(
        roots=roots,
        output_dir=args.output_dir,
        exclude_file=args.exclude_file,
        video_catalog_file=args.video_catalog,
        max_dead_wall_sec=args.max_dead_wall_sec,
        slice_clips=args.slice_clips,
    )

    cats = manifest["categories"]
    print(
        json.dumps(
            {
                "ok": True,
                "manifest_path": str(args.output_dir / "v34_harvest_manifest.json"),
                "sources_accepted": manifest["sources_accepted_count"],
                "sources_rejected": manifest["sources_rejected_count"],
                "total_harvested_samples": manifest["totals"]["total_harvested_samples"],
                "category_counts": {c: cats[c]["sample_count"] for c in ALL_CATEGORIES},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
