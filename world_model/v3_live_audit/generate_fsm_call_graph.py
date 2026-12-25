#!/usr/bin/env python3
"""
generate_fsm_call_graph.py — Static FSM Call Graph Parser & Interactive HTML/SVG Generator
for PS5AIStudio Minimal Core v0.1 (Slot 1 Guard FSM + Slot 2 Skill FSM).

Parses config/fsm/*.js statically to extract:
  - Slot 1 GF (Guard FSM) rules from static_guards.js (K2, K3, K4, K5, and K6 Stage Action Mask)
  - STAGE_ACTION_MASKS allow-list table from static_guards.js (when defined)
  - Slot 2 SF (Skill FSM) registered skills via registerSkill("<name>", fn) + explicit stage tags
  - SF -> SF call edges via ctx.call("<target>") with line numbers & context
  - SF -> GF 60Hz enforcement edges (all Slot 2 outputs gated by Slot 1 GF)
  - GF -> SF feedback edges (K3 -> ctx.flags.k3NeedsHotwire -> consumers & k3_hotwire)
  - Rule Toggle definitions & dependencies from rule_toggles.js

Outputs:
  1. config/fsm/fsm_call_graph.json (served by Swift GET /api/v3/fsm/graph)
  2. world_model/v3_live_audit/fsm_call_graph.html (zero-CDN standalone interactive SVG viewer)
  3. Optional artifact copy path (--artifact-html)

Usage:
  python3 generate_fsm_call_graph.py
  python3 generate_fsm_call_graph.py --self-test
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_HTML = Path(
    "/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/fsm_call_graph.html"
)

FSM_JS_ORDER = [
    "static_guards.js",
    "rule_toggles.js",
    "qte_lockpick.js",
    "qte_mash_square.js",
    "qte_prompt_guard.js",
    "qte_switch_seat.js",
    "steal_car.js",
    "opt_a_driving_shield.js",
    "opt_a_toggle_shield.js",
    "steal_and_sell_car.js",
]

SKILL_SUMMARY_FALLBACKS: Dict[str, str] = {
    "main_loop": (
        "Top-level continuous mission outer loop (while (true)): repeatedly delegates "
        "to steal_and_sell_car with a 1-tick neutral yield between rounds so Minimal FSM "
        "never drops out to legacy rule-based control (optional cfg.maxRounds for tests)."
    ),
    "steal_and_sell_car": (
        "4-stage mission orchestrator: scan_for_car -> move_to_car -> steal_car -> "
        "post-steal getaway -> optional Pay 'n' Spray waypoint -> 20s driving slices "
        "(opt_a_toggle_shield + K3 hotwire) -> sell_car_menu."
    ),
    "steal_car": (
        "Composable car-theft skill: wake camera, hold triangle, qte_lockpick (door), "
        "post-lockpick/break-window square fallback, wait seated, and K3 hotwire."
    ),
    "opt_a_toggle_shield": (
        "Toggleable Option A driving safety shield + 3-in-1 Corridor Driving SF "
        "(Navigation + 9-bin Depth + 9-bin Road SemSeg + Center bias) with live "
        "takeoverActConf/takeoverOodConf hot-tuning, crashCutBrake, upperHoodShield, "
        "phantomL2Filter, throttleFloor, bumperUnstuck, switch_seat recovery, V3.3 egoSpeed "
        "steer clamp, and blockVehicleBailout."
    ),
    "opt_a_driving_shield": (
        "Standalone Option A continuous driving safety shield + 3-in-1 Corridor Driving SF "
        "(Navigation + 9-bin Depth + 9-bin Road SemSeg + Center bias) with live "
        "takeoverActConf/takeoverOodConf hot-tuning, upper-hood 3-sector collision shield, "
        "phantom L2 filter, switch_seat recovery, V3.3 egoSpeed steer clamp & stuck recovery, "
        "and zero-TriLeak guard."
    ),
    "qte_lockpick": (
        "6-step (R) lockpick/ignition QTE loop using CV ring + hot-red signatures "
        "(coarse sweep -> fine slow-down -> red peak hold -> unlock/ignition verify, "
        "with camera-spin false-ring abort)."
    ),
    "k3_hotwire": (
        "Vehicle ignition / hotwire QTE: interleaved circle-mash pulses with right-stick "
        "ignition sweep and R2 throttle pulses; toggleable via hotwireK3."
    ),
    "switch_seat": (
        "Pure-CPU CV passenger-to-driver seat-switch QTE skill: detects bottom-right "
        "switch-seat prompt (SWITCH_SEAT_SIG) while stationary in_vehicle and pulses crisp "
        "dpad_left / dpad_right taps under GF K6 switch_seat hard action mask until prompt clears."
    ),
    "set_paynspray_waypoint": (
        "Deterministic zero-VLM map macro that opens pause map and marks the nearest "
        "Pay 'n' Spray (給點顏色噴漆店) GPS waypoint."
    ),
    "sell_car_menu": (
        "Pay 'n' Spray menu navigator: bounded <=15s dpad_down + cross confirmation "
        "pulses until menu exits to on_foot; toggleable via sellCarMenu."
    ),
    "qte_mash_square": (
        "Generic square-button mash QTE driven by SQUARE_ICON_SIG CV template match "
        "until prompt clears."
    ),
    "qte_prompt_guard": (
        "Toggleable generic QTE & interactive prompt guard (mash or hold mode) consuming "
        "live CV signatures from /api/v3/fsm/extract with shadow bypass tagging."
    ),
}

TOGGLE_CATEGORIES: Dict[str, str] = {
    "upperHoodShield": "driving",
    "crashCutBrake": "driving",
    "phantomL2Filter": "driving",
    "oodCaution": "driving",
    "throttleFloor": "driving",
    "blockVehicleBailout": "driving",
    "bumperUnstuck": "driving",
    "doorLockpickQTE": "theft",
    "breakWindowFallback": "theft",
    "hotwireK3": "ignition",
    "sellCarMenu": "mission",
}

BUILTIN_DEFAULT_OVERRIDES: Dict[str, Any] = {
    "version": 1,
    "nodeParams": {
        "opt_a_driving_shield": {
            "takeoverActConf": 0.80,
            "takeoverOodConf": 0.78,
            "wRoad": 0.40,
            "wNav": 0.40,
            "wCenter": 0.20,
            "corridorCruiseR2": 0.65,
            "corridorSteerGain": 0.85,
            "minBinClearance": 0.35,
            "hoodNearThresh": 0.56,
            "egoHighSpeedThresh": 0.35,
        },
        "opt_a_toggle_shield": {
            "takeoverActConf": 0.80,
            "takeoverOodConf": 0.78,
            "wRoad": 0.40,
            "wNav": 0.40,
            "wCenter": 0.20,
            "corridorCruiseR2": 0.65,
            "corridorSteerGain": 0.85,
            "minBinClearance": 0.35,
            "hoodNearThresh": 0.56,
            "egoHighSpeedThresh": 0.35,
        },
        "qte_lockpick": {
            "weakScore": 0.66,
            "hotRedScore": 0.48,
            "holdSec": 1.35,
            "spinGuardMotion": 6.5,
        },
        "steal_car": {
            "triHoldSec": 0.65,
            "hotwireHz": 7.1,
        },
        "steal_and_sell_car": {
            "scanRx": 0.45,
            "driveSliceSec": 20.0,
        },
        "switch_seat": {
            "matchScore": 0.62,
            "clearScore": 0.42,
            "pressSec": 0.12,
            "settleSec": 1.80,
            "maxAttempts": 3,
        },
    },
    "stageMasks": {
        "door_prompt_triangle": {"allowAxes": [], "allowButtons": ["triangle"], "axisLimits": {}},
        "qte_lockpick": {"allowAxes": ["rx", "ry"], "allowButtons": [], "axisLimits": {}},
        "qte_mash_circle": {"allowAxes": [], "allowButtons": ["circle"], "axisLimits": {}},
        "qte_mash_square": {"allowAxes": [], "allowButtons": ["square"], "axisLimits": {}},
        "switch_seat": {"allowAxes": [], "allowButtons": ["dpad_left", "dpad_right"], "axisLimits": {}},
        "driving": {"allowAxes": ["lx", "r2", "l2"], "allowButtons": [], "axisLimits": {}},
        "map_waypoint": {
            "allowAxes": [],
            "allowButtons": [
                "touchpad",
                "options",
                "dpad_down",
                "dpad_up",
                "dpad_left",
                "dpad_right",
                "cross",
                "circle",
            ],
            "axisLimits": {},
        },
        "sell_car_menu": {
            "allowAxes": [],
            "allowButtons": ["dpad_down", "dpad_up", "cross", "circle"],
            "axisLimits": {},
        },
        "on_foot": {
            "allowAxes": ["lx", "ly", "rx"],
            "allowButtons": ["cross"],
            "axisLimits": {"rx": 0.45},
        },
    },
    "customConditions": [
        {
            "id": "example_high_risk_brake",
            "enabled": False,
            "stage": "driving",
            "field": "rawNeuralRiskProb",
            "op": ">=",
            "value": 0.85,
            "actionType": "force_brake",
            "actionParams": {"l2": 0.80},
            "note": "範例：風險 >= 85% 時強制煞車",
        }
    ],
}


def load_default_overrides(fsm_dir: Path) -> Dict[str, Any]:
    """Load config/fsm/fsm_node_overrides.json if present, merged with built-in defaults."""
    base = json.loads(json.dumps(BUILTIN_DEFAULT_OVERRIDES))
    ov_path = fsm_dir / "fsm_node_overrides.json"
    if not ov_path.is_file():
        return base
    try:
        disk = json.loads(ov_path.read_text(encoding="utf-8"))
        if not isinstance(disk, dict):
            return base
    except Exception:
        return base

    if isinstance(disk.get("version"), int):
        base["version"] = disk["version"]
    if isinstance(disk.get("nodeParams"), dict):
        for k, v in disk["nodeParams"].items():
            if isinstance(v, dict):
                merged = dict(base["nodeParams"].get(k, {}))
                merged.update(v)
                base["nodeParams"][k] = merged
    if isinstance(disk.get("stageMasks"), dict):
        for st_name, st_val in disk["stageMasks"].items():
            if isinstance(st_val, dict):
                base["stageMasks"][st_name] = {
                    "allowAxes": list(st_val.get("allowAxes", [])),
                    "allowButtons": list(st_val.get("allowButtons", [])),
                    "axisLimits": dict(st_val.get("axisLimits", {})),
                }
    if isinstance(disk.get("customConditions"), list):
        base["customConditions"] = disk["customConditions"]
    return base


def strip_js_comments_preserve_newlines(src: str) -> str:
    """Replace JS comments and string contents with spaces while preserving line numbers."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        if ch in ('"', "'", "`"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if src[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                if c == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def offset_to_line(src: str, offset: int) -> int:
    return src.count("\n", 0, offset) + 1


def find_matching_brace(masked: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(masked)):
        c = masked[idx]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return idx
    return len(masked) - 1


def extract_generator_functions(src: str) -> Dict[str, Dict[str, Any]]:
    """Find every `function* name(...) { ... }` block with exact 1-based start/end lines."""
    masked = strip_js_comments_preserve_newlines(src)
    results: Dict[str, Dict[str, Any]] = {}
    for m in re.finditer(r"\bfunction\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*\{", masked):
        fn_name = m.group(1)
        start_idx = m.start()
        brace_idx = masked.find("{", m.start())
        end_idx = find_matching_brace(masked, brace_idx)
        results[fn_name] = {
            "name": fn_name,
            "startOffset": start_idx,
            "endOffset": end_idx,
            "startLine": offset_to_line(src, start_idx),
            "endLine": offset_to_line(src, end_idx),
            "body": src[start_idx : end_idx + 1],
        }
    return results


def parse_stage_action_masks(src: str, rel_path: str) -> Dict[str, Dict[str, Any]]:
    """Statically parse `const STAGE_ACTION_MASKS = { ... };` from static_guards.js."""
    masked = strip_js_comments_preserve_newlines(src)
    m = re.search(r"const\s+STAGE_ACTION_MASKS\s*=\s*\{", masked)
    if not m:
        return {}
    open_brace = masked.find("{", m.start())
    close_brace = find_matching_brace(masked, open_brace)
    body = src[open_brace + 1 : close_brace]
    body_masked = masked[open_brace + 1 : close_brace]
    body_base = open_brace + 1

    masks: Dict[str, Dict[str, Any]] = {}
    pos = 0
    while pos < len(body_masked):
        sm = re.search(r"\b([A-Za-z0-9_]+)\s*:\s*\{", body_masked[pos:])
        if not sm:
            break
        stage_name = sm.group(1)
        sub_open = pos + sm.end() - 1
        sub_close = find_matching_brace(body_masked, sub_open)
        sub_src = body[sub_open : sub_close + 1]
        stage_line = offset_to_line(src, body_base + pos + sm.start())

        def parse_str_list(field: str) -> List[str]:
            fm = re.search(rf"{field}\s*:\s*\[(.*?)\]", sub_src, re.DOTALL)
            if not fm:
                return []
            return re.findall(r'["\']([^"\']+)["\']', fm.group(1))

        axis_limits: Dict[str, Any] = {}
        lim_m = re.search(r"axisLimits\s*:\s*\{(.*?)\}", sub_src, re.DOTALL)
        if lim_m:
            for am in re.finditer(
                r"([A-Za-z0-9_]+)\s*:\s*\[\s*([\-0-9.]+)\s*,\s*([\-0-9.]+)\s*\]",
                lim_m.group(1),
            ):
                axis_limits[am.group(1)] = [float(am.group(2)), float(am.group(3))]
            for am in re.finditer(
                r"([A-Za-z0-9_]+)\s*:\s*([0-9]+(?:\.[0-9]+)?)\b",
                lim_m.group(1),
            ):
                if am.group(1) not in axis_limits:
                    v = float(am.group(2))
                    axis_limits[am.group(1)] = [-v, v]

        masks[stage_name] = {
            "stage": stage_name,
            "file": rel_path,
            "line": stage_line,
            "allowAxes": parse_str_list("allowAxes"),
            "allowButtons": parse_str_list("allowButtons"),
            "axisLimits": axis_limits,
        }
        pos = sub_close + 1

    return masks


def parse_static_guards(
    js_path: Path, rel_path: str
) -> Tuple[List[Dict[str, Any]], Dict[str, float], int, Dict[str, Dict[str, Any]]]:
    """Statically parse K2..K6 rules, CFG constants, and STAGE_ACTION_MASKS from static_guards.js."""
    src = js_path.read_text(encoding="utf-8")
    lines = src.splitlines()
    masked = strip_js_comments_preserve_newlines(src)

    cfg: Dict[str, float] = {}
    cfg_match = re.search(r"const\s+CFG\s*=\s*\{(.*?)\};", src, re.DOTALL)
    if cfg_match:
        for kv in re.finditer(r"([A-Za-z0-9_]+)\s*:\s*([0-9]+(?:\.[0-9]+)?)", cfg_match.group(1)):
            cfg[kv.group(1)] = float(kv.group(2))

    stage_masks = parse_stage_action_masks(src, rel_path)

    fn_match = re.search(r"function\s+checkStaticGuards\s*\([^)]*\)\s*\{", masked)
    if fn_match:
        check_fn_line = offset_to_line(src, fn_match.start())
        fn_brace = masked.find("{", fn_match.start())
        fn_end_line = offset_to_line(src, find_matching_brace(masked, fn_brace))
    else:
        check_fn_line = 1
        fn_end_line = len(lines)

    # Locate every `// K<n>:` header comment strictly inside checkStaticGuards(...)
    markers: List[Tuple[str, int, str]] = []
    for line_no in range(check_fn_line, fn_end_line + 1):
        line = lines[line_no - 1]
        m = re.match(r"^\s*//\s*(K[0-9]+)\s*:\s*(.+?)\s*$", line)
        if m:
            markers.append((m.group(1), line_no, m.group(2)))

    guard_nodes: List[Dict[str, Any]] = []
    for i, (rule_id, start_line, comment_text) in enumerate(markers):
        next_line = markers[i + 1][1] - 1 if i + 1 < len(markers) else fn_end_line
        block_lines = lines[start_line - 1 : next_line]
        trimmed_block: List[str] = []
        for bl in block_lines:
            if "stop: false" in bl:
                break
            trimmed_block.append(bl)
        block_src = "\n".join(trimmed_block)

        reason_match = re.search(r'reason\s*:\s*"([^"]+)"', block_src)
        flag_obj_match = re.search(r"flags\s*=\s*\{\s*([A-Za-z0-9_]+)\s*:\s*([^}]+)\}", block_src)
        has_stop = bool(re.search(r"stop\s*:\s*true", block_src))
        has_mask_call = "applyStageActionMask" in block_src
        has_k3_build_flags = "k3HotwireSec" in block_src and ("buildFlags" in block_src or "k3NeedsHotwire" in block_src)

        if has_mask_call:
            action = "action_mask"
            reason = "K6_STAGE_ACTION_MASK"
            flag_name = "actionMaskStage"
        elif has_stop:
            action = "emergency_stop"
            reason = reason_match.group(1) if reason_match else f"{rule_id}_STOP"
            flag_name = None
        elif flag_obj_match:
            flag_name = flag_obj_match.group(1)
            action = f"flag:{flag_name}"
            reason = flag_name
        elif has_k3_build_flags:
            flag_name = "k3NeedsHotwire"
            action = "flag:k3NeedsHotwire"
            reason = "k3NeedsHotwire"
        else:
            action = "unknown"
            reason = rule_id
            flag_name = None

        thresh_key_match = re.search(r"CFG\.([A-Za-z0-9_]+Sec)", block_src)
        threshold_sec = cfg.get(thresh_key_match.group(1)) if thresh_key_match else None

        condition = _extract_guard_condition(rule_id, block_src, cfg, threshold_sec, len(stage_masks))

        label_map = {
            "K2": "K2 Zero Motion Stop",
            "K3": "K3 Rev Zero Speed",
            "K4": "K4 Water Stuck Stop",
            "K5": "K5 Single-State 30s Cap",
            "K6": "K6 Stage Action Mask",
        }
        node: Dict[str, Any] = {
            "id": f"gf_{rule_id.lower()}",
            "kind": "gf",
            "slot": 1,
            "tier": "guard",
            "ruleId": rule_id,
            "label": label_map.get(rule_id, f"{rule_id} Guard"),
            "file": rel_path,
            "line": start_line,
            "thresholdSec": threshold_sec,
            "condition": condition,
            "action": action,
            "reason": reason,
            "flag": flag_name,
            "summary": comment_text,
        }
        if rule_id == "K6" and stage_masks:
            node["stageCount"] = len(stage_masks)
            node["stages"] = list(stage_masks.keys())
        guard_nodes.append(node)

    # Sort numerically K2, K3, K4, K5, K6 for crisp left-to-right display
    guard_nodes.sort(key=lambda g: int(re.sub(r"[^0-9]", "", g["ruleId"]) or "99"))
    return guard_nodes, cfg, check_fn_line, stage_masks


def _extract_guard_condition(
    rule_id: str,
    block_src: str,
    cfg: Dict[str, float],
    threshold_sec: Optional[float],
    stage_count: int,
) -> str:
    sec_str = f"{threshold_sec:g}s" if threshold_sec is not None else "30s"
    move_th = cfg.get("moveMotionThresh", 0.35)
    exempt_ratio = cfg.get("minMovedRatioToExempt", 0.08)

    if rule_id == "K2":
        m = re.search(r"st\.k2Sec\s*=\s*\(([^)]+)\)", block_src)
        expr = m.group(1).strip() if m else "!isMoving && zDelta < 0.015"
        return f"{expr} (motion < {move_th}) for >= {sec_str}"
    if rule_id == "K3":
        m = re.search(r"const\s+revvingZero\s*=\s*([^;]+);", block_src)
        expr = m.group(1).strip() if m else 's1 === "in_vehicle" && r2 > 0.5 && !isMoving && !obs.engineRunning'
        return f"{expr} for >= {sec_str}"
    if rule_id == "K4":
        m = re.search(r"const\s+stuckInWater\s*=\s*([^;]+);", block_src)
        expr = m.group(1).strip() if m else 's1 === "in_water" && !isMoving'
        return f"{expr} for >= {sec_str}"
    if rule_id == "K5":
        return f"tagDwellSec >= {sec_str} && !(movingStates[s1] && movedRatio >= {exempt_ratio})"
    if rule_id == "K6":
        return f"Every 60 Hz tick: applyStageActionMask(obs, action) enforces {stage_count}-stage allow-list (strips forbidden buttons & zeros/clamps disallowed axes)"
    return block_src.splitlines()[0].strip()


def parse_rule_toggles(js_path: Path, rel_path: str) -> List[Dict[str, Any]]:
    """Statically parse RULE_TOGGLE_DEFAULTS from config/fsm/rule_toggles.js."""
    src = js_path.read_text(encoding="utf-8")
    m = re.search(r"const\s+RULE_TOGGLE_DEFAULTS\s*=\s*\{(.*?)\};", src, re.DOTALL)
    if not m:
        return []
    body_start = m.start(1)
    toggles: List[Dict[str, Any]] = []
    for kv in re.finditer(r"([A-Za-z0-9_]+)\s*:\s*(true|false)", m.group(1)):
        key = kv.group(1)
        default_val = kv.group(2) == "true"
        line = offset_to_line(src, body_start + kv.start())
        toggles.append(
            {
                "key": key,
                "default": default_val,
                "file": rel_path,
                "line": line,
                "category": TOGGLE_CATEGORIES.get(key, "general"),
                "usedBy": [],
            }
        )
    return toggles


def _infer_call_context(src_lines: List[str], call_line_1based: int, target: str) -> str:
    """Extract nearest enclosing phase/stage comment + if-condition above a ctx.call() line."""
    idx = call_line_1based - 1
    phase_note = ""
    if_cond = ""

    for j in range(idx - 1, max(-1, idx - 25), -1):
        line = src_lines[j].strip()
        if not if_cond:
            im = re.match(r"if\s*\((.+)\)\s*\{?$", line)
            if im:
                if_cond = im.group(1).strip()
            elif line.startswith("if ("):
                chunk = " ".join(x.strip() for x in src_lines[j : min(j + 4, idx + 1)])
                im2 = re.search(r"if\s*\((.+?)\)\s*\{", chunk)
                if im2:
                    if_cond = re.sub(r"\s+", " ", im2.group(1)).strip()
        if not phase_note:
            pm = re.match(r"^//\s*((?:Phase|Stage)\s+[0-9a-zA-Z]+[^—]*)", line)
            if pm:
                phase_note = pm.group(1).strip()
            elif re.match(r"^//\s*Trial\s+#\d+.*", line):
                phase_note = line.lstrip("/ ").strip()
        if phase_note and if_cond:
            break

    if len(phase_note) > 84:
        phase_note = phase_note[:81].rstrip() + "..."
    if len(if_cond) > 72:
        if_cond = if_cond[:69].rstrip() + "..."

    if phase_note and if_cond:
        return f"{phase_note} [{if_cond}]"
    if phase_note:
        return phase_note
    if if_cond:
        return f"if ({if_cond})"
    return f'ctx.call("{target}")'


def _short_edge_label(source: str, target: str, call_sites: List[Dict[str, Any]]) -> str:
    pair = (source, target)
    custom = {
        ("main_loop", "steal_and_sell_car"): "CALL · while(true) round",
        ("steal_and_sell_car", "steal_car"): "CALL · Stage 2 steal",
        ("steal_and_sell_car", "set_paynspray_waypoint"): "CALL · Stage 3b GPS",
        ("steal_and_sell_car", "opt_a_toggle_shield"): "CALL · Stage 3 20s slice",
        ("steal_and_sell_car", "k3_hotwire"): f"CALL · K3 hotwire ({len(call_sites)}×)",
        ("steal_and_sell_car", "sell_car_menu"): "CALL · Stage 4 menu",
        ("steal_car", "qte_lockpick"): f"CALL · (R) lockpick ({len(call_sites)}×)",
        ("steal_car", "k3_hotwire"): f"CALL · hotwire ({len(call_sites)}×)",
        ("opt_a_toggle_shield", "switch_seat"): "CALL · 副駕換座 ▷",
        ("opt_a_driving_shield", "switch_seat"): "CALL · 副駕換座 ▷",
    }
    if pair in custom:
        return custom[pair]
    return f"CALL ({len(call_sites)}×)" if len(call_sites) > 1 else "CALL"


def _extract_return_outcomes(body: str) -> List[str]:
    """Statically extract return outcome / reason tokens from `return { ... }` blocks."""
    outcomes: List[str] = []
    seen = set()
    for rm in re.finditer(r"\breturn\s*\{([^}]{1,360})\}", body, re.DOTALL):
        chunk = rm.group(1)
        for field in ("reason", "outcome", "status"):
            fm = re.search(rf"\b{field}\s*:\s*([^,\n}}]+)", chunk)
            if fm:
                for lit in re.findall(r'["\']([A-Za-z0-9_:\-]+)["\']', fm.group(1)):
                    clean = lit.rstrip(":")
                    if clean and clean not in seen:
                        seen.add(clean)
                        outcomes.append(clean)
        if re.search(r"\bcompleted\s*:\s*true\b", chunk):
            if "slice_complete" not in seen:
                seen.add("slice_complete")
                outcomes.append("slice_complete")
        if re.search(r"\bsold\s*:\s*true\b", chunk):
            if "car_sold" not in seen:
                seen.add("car_sold")
                outcomes.append("car_sold")
    return outcomes


def _short_return_label(callee: str, caller: str, outcomes: List[str]) -> str:
    """Format concise `◄── RETURN` outcome annotation matching actual JS return contracts."""
    pair = (callee, caller)
    custom = {
        ("qte_lockpick", "steal_car"): "{unlocked | false_ring | timeout}",
        ("k3_hotwire", "steal_car"): "{engine_started | hotwire_done}",
        ("k3_hotwire", "steal_and_sell_car"): "{engine_started | hotwire_done}",
        ("switch_seat", "opt_a_toggle_shield"): "{seat_switched | max_attempts}",
        ("switch_seat", "opt_a_driving_shield"): "{seat_switched | max_attempts}",
        ("steal_car", "steal_and_sell_car"): "{car_stolen | timeout}",
        ("set_paynspray_waypoint", "steal_and_sell_car"): "{paynspray_marked}",
        ("opt_a_toggle_shield", "steal_and_sell_car"): "{slice_complete | menu | k3}",
        ("sell_car_menu", "steal_and_sell_car"): "{car_sold | menu_timeout}",
        ("steal_and_sell_car", "main_loop"): "{car_sold | round_done}",
    }
    if pair in custom:
        return custom[pair]
    if outcomes:
        shown = " | ".join(outcomes[:3])
        return "{" + shown + "}"
    return "{done}"


def _extract_self_loop_spec(
    skill_name: str, body: str, fn_start_line: int
) -> Optional[Dict[str, Any]]:
    """Detect outer/continuous self-cycle loop semantics for looping SFs."""
    loop_defs = {
        "main_loop": {
            "pattern": r"\bwhile\s*\(\s*true\s*\)",
            "loopKind": "while_true_mission",
            "badge": "↺ while(true) 任務大迴圈",
            "shortBadge": "↺ while(true)",
            "condition": "Outer while (true) continuous mission loop (1-tick yield between rounds; never drops to legacy rules)",
        },
        "steal_and_sell_car": {
            "pattern": r"\bwhile\s*\(\s*(?:continuous|attempt|searchAttempt)",
            "loopKind": "continuous_retry",
            "badge": "↺ continuous 失敗重試迴圈",
            "shortBadge": "↺ continuous",
            "condition": "Continuous mission retry & 20s driving-slice loop until car_sold",
        },
        "opt_a_toggle_shield": {
            "pattern": r"\bwhile\s*\(\s*elapsed\s*<",
            "loopKind": "corridor_60hz",
            "badge": "↺ 60Hz 走廊駕駛迴圈",
            "shortBadge": "↺ 60Hz 走廊",
            "condition": "60 Hz 3-in-1 corridor fusion + collision shield + switch_seat probe tick loop",
        },
        "opt_a_driving_shield": {
            "pattern": r"\bwhile\s*\(\s*elapsed\s*<",
            "loopKind": "shield_60hz",
            "badge": "↺ 60Hz 護盾迴圈",
            "shortBadge": "↺ 60Hz 護盾",
            "condition": "60 Hz standalone corridor driving shield tick loop",
        },
    }
    spec = loop_defs.get(skill_name)
    if not spec:
        return None
    m = re.search(spec["pattern"], body) or re.search(r"\bwhile\s*\(", body)
    loop_line = fn_start_line + (body[: m.start()].count("\n") if m else 0)
    return {
        "hasSelfLoop": True,
        "loopKind": spec["loopKind"],
        "badge": spec["badge"],
        "shortBadge": spec["shortBadge"],
        "line": loop_line,
        "condition": spec["condition"],
    }


def _extract_yield_tags(body: str) -> List[str]:
    tags: List[str] = []
    seen = set()
    for pat in (
        r'tag\s*:\s*["\']([A-Za-z0-9_:\-]+)["\']',
        r'makeTag\(\s*["\']([A-Za-z0-9_:\-]+)["\']',
        r'tagWithSampleMode\(\s*["\']([A-Za-z0-9_:\-]+)["\']',
    ):
        for m in re.finditer(pat, body):
            t = m.group(1)
            if t not in seen:
                seen.add(t)
                tags.append(t)
    return tags


def _extract_explicit_stages(body: str, known_stages: Dict[str, Any]) -> List[str]:
    stages: List[str] = []
    if known_stages:
        stage_pat = r'["\'](' + "|".join(re.escape(k) for k in known_stages.keys()) + r')["\']'
        for m in re.finditer(stage_pat, body):
            st_name = m.group(1)
            if st_name not in stages:
                stages.append(st_name)
    else:
        for m in re.finditer(r'stage\s*[:=]\s*["\']([A-Za-z0-9_]+)["\']', body):
            st_name = m.group(1)
            if st_name not in stages:
                stages.append(st_name)
    return stages


def _extract_cv_signatures(body: str) -> List[str]:
    sigs: List[str] = []
    for m in re.finditer(r"\b([A-Z][A-Z0-9_]+_SIG)\b", body):
        s = m.group(1)
        if s not in sigs:
            sigs.append(s)
    if not sigs and "ctx.cv.match" in body:
        sigs.append("cfg.sig (dynamic)")
    return sigs


def _extract_skill_summary(skill_name: str, src_lines: List[str], fn_start_line: int) -> str:
    if skill_name in SKILL_SUMMARY_FALLBACKS:
        return SKILL_SUMMARY_FALLBACKS[skill_name]
    collected: List[str] = []
    for j in range(fn_start_line - 2, max(-1, fn_start_line - 12), -1):
        line = src_lines[j].strip()
        if line.startswith("//") or line.startswith("*") or line.startswith("/*"):
            clean = re.sub(r"^[/\*\s]+", "", line).rstrip("*/").strip()
            if clean:
                collected.append(clean)
        elif line == "":
            if collected:
                break
        else:
            break
    if collected:
        collected.reverse()
        return " ".join(collected)
    return f"Registered Slot 2 Skill FSM `{skill_name}`."


def parse_fsm_directory(fsm_dir: Path, repo_root: Path) -> Dict[str, Any]:
    """Parse all config/fsm/*.js files and build the complete Call Graph dictionary."""
    if not fsm_dir.is_dir():
        raise FileNotFoundError(f"FSM directory not found: {fsm_dir}")

    js_files: List[Path] = []
    seen_names = set()
    for name in FSM_JS_ORDER:
        p = fsm_dir / name
        if p.is_file():
            js_files.append(p)
            seen_names.add(name)
    for p in sorted(fsm_dir.glob("*.js")):
        if p.name not in seen_names:
            js_files.append(p)
            seen_names.add(p.name)

    def rel(p: Path) -> str:
        try:
            return p.relative_to(repo_root).as_posix()
        except ValueError:
            return p.as_posix()

    # 1) Parse Slot 1 static guards + K6 STAGE_ACTION_MASKS
    guards_path = fsm_dir / "static_guards.js"
    guard_nodes, guard_cfg, check_guards_line, stage_masks = parse_static_guards(guards_path, rel(guards_path))

    # 2) Parse rule toggles
    toggles_path = fsm_dir / "rule_toggles.js"
    toggles = parse_rule_toggles(toggles_path, rel(toggles_path))
    toggle_by_key = {t["key"]: t for t in toggles}

    # 3) Parse all registered SF skills, helper generators, call sites, flags, toggles, stages, tags, loops, returns
    skill_records: Dict[str, Dict[str, Any]] = {}
    raw_call_sites: List[Dict[str, Any]] = []
    k3_flag_readers: List[Dict[str, Any]] = []

    parsed_files: List[Tuple[Path, str, str, List[str], Dict[str, Dict[str, Any]]]] = []
    registered_fn_names = set()
    helper_generators: Dict[str, Tuple[str, str, List[str], Dict[str, Any]]] = {}

    for js_path in js_files:
        if js_path.name in ("static_guards.js", "rule_toggles.js"):
            continue
        src = js_path.read_text(encoding="utf-8")
        src_lines = src.splitlines()
        rel_path = rel(js_path)
        generators = extract_generator_functions(src)
        parsed_files.append((js_path, rel_path, src, src_lines, generators))
        for rm in re.finditer(
            r'registerSkill\(\s*["\']([^"\']+)["\']\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)',
            src,
        ):
            registered_fn_names.add(rm.group(2))
            registered_fn_names.add(rm.group(1))

    for _js_path, rel_path, src, src_lines, generators in parsed_files:
        for gname, ginfo in generators.items():
            if gname not in registered_fn_names:
                helper_generators[gname] = (rel_path, src, src_lines, ginfo)

    for js_path, rel_path, src, src_lines, generators in parsed_files:
        for rm in re.finditer(
            r'registerSkill\(\s*["\']([^"\']+)["\']\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)',
            src,
        ):
            skill_name = rm.group(1)
            fn_ident = rm.group(2)
            reg_line = offset_to_line(src, rm.start())
            gen = generators.get(fn_ident) or generators.get(skill_name)
            if not gen:
                raise RuntimeError(
                    f"Skill '{skill_name}' registered at {rel_path}:{reg_line} has no matching generator '{fn_ident}'"
                )

            body = gen["body"]
            body_start_offset = gen["startOffset"]

            # Collect scan scopes: primary generator + any delegated non-skill helper `function*`
            scan_scopes: List[Tuple[str, str, List[str], str, int]] = [
                (rel_path, src, src_lines, body, body_start_offset)
            ]
            visited_helpers = set()
            for dm in re.finditer(r"yield\s*\*\s*(?:[A-Za-z0-9_$.]+\.)?([A-Za-z_][A-Za-z0-9_]*)\s*\(", body):
                hname = dm.group(1)
                if hname != "call" and hname in helper_generators and hname not in visited_helpers:
                    visited_helpers.add(hname)
                    h_rel, h_src, h_lines, h_gen = helper_generators[hname]
                    scan_scopes.append((h_rel, h_src, h_lines, h_gen["body"], h_gen["startOffset"]))

            combined_body = "\n".join(sc[3] for sc in scan_scopes)

            callees: List[str] = []
            for s_rel, s_src, s_lines, s_body, s_off in scan_scopes:
                for cm in re.finditer(r'ctx\.call\(\s*["\']([^"\']+)["\']', s_body):
                    target = cm.group(1)
                    abs_line = offset_to_line(s_src, s_off + cm.start())
                    snippet = s_lines[abs_line - 1].strip()
                    context = _infer_call_context(s_lines, abs_line, target)
                    raw_call_sites.append(
                        {
                            "source": skill_name,
                            "target": target,
                            "file": s_rel,
                            "line": abs_line,
                            "condition": context,
                            "snippet": snippet,
                        }
                    )
                    if target not in callees:
                        callees.append(target)

            skill_toggles: List[str] = []
            toggle_lines_map: Dict[str, List[int]] = {}
            for s_rel, s_src, _s_lines, s_body, s_off in scan_scopes:
                for tm in re.finditer(r"\btoggles\.([A-Za-z0-9_]+)\b", s_body):
                    tkey = tm.group(1)
                    if tkey in toggle_by_key:
                        if s_rel == rel_path:
                            tline = offset_to_line(s_src, s_off + tm.start())
                            toggle_lines_map.setdefault(tkey, []).append(tline)
                        if tkey not in skill_toggles:
                            skill_toggles.append(tkey)

            if "DRIVING_TOGGLE_KEYS" in src and skill_name == "opt_a_toggle_shield":
                dm = re.search(r"DRIVING_TOGGLE_KEYS\s*=\s*\[(.*?)\]", src, re.DOTALL)
                if dm:
                    for km in re.finditer(r'["\']([A-Za-z0-9_]+)["\']', dm.group(1)):
                        tkey = km.group(1)
                        if tkey in toggle_by_key and tkey not in skill_toggles:
                            skill_toggles.append(tkey)

            if "passToggleCfg" in body and skill_name == "steal_and_sell_car":
                for forwarded_key in ("hotwireK3", "sellCarMenu", "doorLockpickQTE", "breakWindowFallback"):
                    if forwarded_key in toggle_by_key and forwarded_key not in skill_toggles:
                        skill_toggles.append(forwarded_key)
                        pass_line = offset_to_line(src, body_start_offset + body.find("passToggleCfg"))
                        toggle_lines_map.setdefault(forwarded_key, []).append(pass_line)

            for tkey in skill_toggles:
                lines_used = sorted(set(toggle_lines_map.get(tkey, [gen["startLine"]])))
                toggle_by_key[tkey]["usedBy"].append(
                    {
                        "skill": skill_name,
                        "file": rel_path,
                        "lines": lines_used,
                    }
                )

            flags_read: List[str] = []
            k3_lines: List[int] = []
            k3_file = rel_path
            for s_rel, s_src, _s_lines, s_body, s_off in scan_scopes:
                for fm in re.finditer(r"flags\.([A-Za-z0-9_]+)", s_body):
                    fname = fm.group(1)
                    fline = offset_to_line(s_src, s_off + fm.start())
                    if fname not in flags_read:
                        flags_read.append(fname)
                    if fname == "k3NeedsHotwire":
                        if not k3_lines:
                            k3_file = s_rel
                        if s_rel == k3_file:
                            k3_lines.append(fline)
            if k3_lines:
                k3_flag_readers.append(
                    {
                        "skill": skill_name,
                        "file": k3_file,
                        "lines": sorted(set(k3_lines)),
                    }
                )

            return_outcomes = _extract_return_outcomes(combined_body)
            loop_spec = _extract_self_loop_spec(skill_name, combined_body, gen["startLine"])

            rec_entry: Dict[str, Any] = {
                "id": skill_name,
                "kind": "sf",
                "slot": 2,
                "tier": "atomic",
                "label": skill_name,
                "file": rel_path,
                "line": gen["startLine"],
                "endLine": gen["endLine"],
                "registerLine": reg_line,
                "summary": _extract_skill_summary(skill_name, src_lines, gen["startLine"]),
                "callees": callees,
                "toggles": skill_toggles,
                "flagsRead": flags_read,
                "stages": _extract_explicit_stages(combined_body, stage_masks),
                "cvSignatures": _extract_cv_signatures(combined_body if " _SIG" in combined_body else src),
                "yieldTags": _extract_yield_tags(combined_body),
                "returnOutcomes": return_outcomes,
                "hasSelfLoop": bool(loop_spec),
            }
            if loop_spec:
                rec_entry["loopBadge"] = loop_spec["badge"]
                rec_entry["loopShortBadge"] = loop_spec["shortBadge"]
                rec_entry["loopKind"] = loop_spec["loopKind"]
                rec_entry["loopLine"] = loop_spec["line"]
                rec_entry["loopCondition"] = loop_spec["condition"]
            skill_records[skill_name] = rec_entry

    # 4) Classify SF tiers (orchestrator / domain / atomic)
    for name, rec in skill_records.items():
        callees = rec["callees"]
        calls_a_caller = any(bool(skill_records.get(c, {}).get("callees")) for c in callees)
        if "shield" in name:
            rec["tier"] = "domain"
        elif calls_a_caller or len(callees) >= 3:
            rec["tier"] = "orchestrator"
        elif callees:
            rec["tier"] = "domain"
        else:
            rec["tier"] = "atomic"

    tier_rank = {"orchestrator": 0, "domain": 1, "atomic": 2}
    canonical_skill_order = [
        "main_loop",
        "steal_and_sell_car",
        "steal_car",
        "opt_a_toggle_shield",
        "opt_a_driving_shield",
        "qte_lockpick",
        "k3_hotwire",
        "set_paynspray_waypoint",
        "sell_car_menu",
        "switch_seat",
        "qte_mash_square",
        "qte_prompt_guard",
    ]
    order_idx = {name: i for i, name in enumerate(canonical_skill_order)}
    ordered_skills = sorted(
        skill_records.values(),
        key=lambda r: (tier_rank.get(r["tier"], 9), order_idx.get(r["id"], 99), r["id"]),
    )

    # 5) Build full node list (Input + SF skills + GF rules + Output)
    obs_node = {
        "id": "obs_input",
        "kind": "io",
        "slot": 0,
        "tier": "input",
        "label": "V3.3 Obs Input",
        "file": "Sources/PS5GeminiAgent/Native/V3MinimalFSMHost.swift",
        "line": 1,
        "summary": (
            "60 Hz sensor & neural observation bus: s1 state, motion, egoSpeed, "
            "upperHoodLCR [uL,uC,uR], rawFrameDiff, oodConf, actConf, qteCls, "
            "engineRunning, mlAct, and CPU cv.match()."
        ),
        "fields": [
            "s1",
            "dt",
            "motion",
            "zDelta",
            "egoSpeed",
            "upperHoodLCR",
            "corridorDepth9",
            "corridorRoad9",
            "roadCenterX",
            "roadFrac",
            "gpsDetected",
            "navSteerAux",
            "minimapNavSteer",
            "minimapGpsConf",
            "rawFrameDiff",
            "oodConf",
            "actConf",
            "rawNeuralRiskProb",
            "qteCls",
            "engineRunning",
            "mlAct",
            "cv.match",
        ],
    }

    output_node = {
        "id": "dualsense_output",
        "kind": "io",
        "slot": 0,
        "tier": "output",
        "label": "DualSense 60Hz Output",
        "file": "Sources/PS5GeminiAgent/Native/V3MinimalFSMHost.swift",
        "line": 1,
        "summary": (
            "Final virtual DualSense HID action stream after Slot 1 GF envelope approval "
            "and K6 Per-Stage Hard Action Masking — or neutral emergency stop on K2/K4/K5."
        ),
        "fields": ["lx", "ly", "rx", "ry", "r2", "l2", "buttons", "tag", "stage", "emergencyStop"],
    }

    nodes: List[Dict[str, Any]] = [obs_node] + ordered_skills + guard_nodes + [output_node]

    # 6) Build edges
    edges: List[Dict[str, Any]] = []

    top_entry_skill = "main_loop" if "main_loop" in skill_records else "steal_and_sell_car"
    edges.append(
        {
            "id": f"e_obs__{top_entry_skill}",
            "type": "pipeline",
            "from": "obs_input",
            "to": top_entry_skill,
            "label": "60 Hz obs + mlAct + cv.match",
            "file": skill_records[top_entry_skill]["file"] if top_entry_skill in skill_records else "config/fsm/steal_and_sell_car.js",
            "line": skill_records[top_entry_skill]["line"] if top_entry_skill in skill_records else 1,
            "condition": f"Default entrySkill ({top_entry_skill}) on Start AI (autoStartMinimalFSM)",
        }
    )

    # 6a) Explicit ↺ LOOP self-cycle edges on looping SFs (main_loop, steal_and_sell_car, opt_a_toggle_shield, opt_a_driving_shield)
    for sk in ordered_skills:
        if sk.get("hasSelfLoop"):
            edges.append(
                {
                    "id": f"e_loop_{sk['id']}",
                    "type": "loop",
                    "relation": "loop",
                    "from": sk["id"],
                    "to": sk["id"],
                    "label": sk.get("loopBadge", f"↺ {sk['id']} loop"),
                    "shortLabel": sk.get("loopShortBadge", "↺ LOOP"),
                    "loopKind": sk.get("loopKind", "self_loop"),
                    "file": sk["file"],
                    "line": sk.get("loopLine", sk["line"]),
                    "condition": sk.get("loopCondition", f"Self-cycle generator loop inside {sk['id']}"),
                }
            )

    # 6b) Paired CALL ──► and ◄── RETURN edges for every SF -> SF `yield* ctx.call(...)` relationship
    grouped_calls: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for cs in raw_call_sites:
        grouped_calls.setdefault((cs["source"], cs["target"]), []).append(cs)

    for (src_skill, dst_skill), sites in grouped_calls.items():
        sites_sorted = sorted(sites, key=lambda x: x["line"])
        callee_rec = skill_records.get(dst_skill, {})
        callee_outcomes = list(callee_rec.get("returnOutcomes", []))
        ret_label = _short_return_label(dst_skill, src_skill, callee_outcomes)

        edges.append(
            {
                "id": f"e_call_{src_skill}__{dst_skill}",
                "type": "call",
                "relation": "call",
                "category": "sf_to_sf",
                "from": src_skill,
                "to": dst_skill,
                "label": _short_edge_label(src_skill, dst_skill, sites_sorted),
                "returnEdgeId": f"e_ret_{dst_skill}__{src_skill}",
                "file": sites_sorted[0]["file"],
                "line": sites_sorted[0]["line"],
                "lines": [s["line"] for s in sites_sorted],
                "condition": " | ".join(s["condition"] for s in sites_sorted),
                "callSites": [
                    {
                        "line": s["line"],
                        "condition": s["condition"],
                        "snippet": s["snippet"],
                    }
                    for s in sites_sorted
                ],
            }
        )

        edges.append(
            {
                "id": f"e_ret_{dst_skill}__{src_skill}",
                "type": "return",
                "relation": "return",
                "category": "sf_return",
                "from": dst_skill,
                "to": src_skill,
                "label": f"↩ {ret_label}",
                "outcomesLabel": ret_label,
                "outcomes": callee_outcomes if callee_outcomes else [ret_label.strip("{}")],
                "callEdgeId": f"e_call_{src_skill}__{dst_skill}",
                "file": callee_rec.get("file", sites_sorted[0]["file"]),
                "line": callee_rec.get("endLine", sites_sorted[0]["line"]),
                "condition": f"Generator return from {dst_skill} back to caller {src_skill} with outcome {ret_label}",
            }
        )

    guard_rule_ids = [g["ruleId"] for g in guard_nodes]
    guard_rule_label = f"{guard_rule_ids[0]}-{guard_rule_ids[-1]}" if len(guard_rule_ids) >= 2 else ",".join(guard_rule_ids)
    for sk in ordered_skills:
        edges.append(
            {
                "id": f"e_enforce_{sk['id']}__gf",
                "type": "sf_to_gf",
                "from": sk["id"],
                "to": guard_nodes[-1]["id"] if guard_nodes else "gf_k5",
                "targetSlot": 1,
                "targetRules": guard_rule_ids,
                "label": f"60 Hz GF envelope ({guard_rule_label})",
                "file": rel(guards_path),
                "line": check_guards_line,
                "condition": f"Every Slot 2 yielded action is validated & masked by checkStaticGuards(obs, action) [{guard_rule_label}] at 60 Hz",
            }
        )

    k3_node = next((g for g in guard_nodes if g["ruleId"] == "K3"), None)
    k3_line = k3_node["line"] if k3_node else 48
    k3_targets_added = set()
    for reader in k3_flag_readers:
        target_skill = reader["skill"]
        k3_targets_added.add(target_skill)
        edges.append(
            {
                "id": f"e_fb_gf_k3__{target_skill}",
                "type": "gf_to_sf",
                "from": "gf_k3",
                "to": target_skill,
                "flag": "k3NeedsHotwire",
                "label": "ctx.flags.k3NeedsHotwire",
                "file": reader["file"],
                "line": reader["lines"][0],
                "lines": reader["lines"],
                "guardLine": k3_line,
                "condition": (
                    f"K3 sets ctx.flags.k3NeedsHotwire=true after >= {guard_cfg.get('k3HotwireSec', 8.0):g}s "
                    f"zero-speed revving; read at {reader['file']}:{','.join(str(x) for x in reader['lines'])}"
                ),
            }
        )

    if "k3_hotwire" in skill_records and "k3_hotwire" not in k3_targets_added:
        edges.append(
            {
                "id": "e_fb_gf_k3__k3_hotwire",
                "type": "gf_to_sf",
                "from": "gf_k3",
                "to": "k3_hotwire",
                "flag": "k3NeedsHotwire",
                "label": "K3 hotwire trigger",
                "file": skill_records["k3_hotwire"]["file"],
                "line": skill_records["k3_hotwire"]["line"],
                "guardLine": k3_line,
                "condition": (
                    "K3 k3NeedsHotwire flag triggers hotwire recovery via steal_and_sell_car / steal_car -> k3_hotwire"
                ),
            }
        )

    for g in guard_nodes:
        is_stop = g["action"] == "emergency_stop"
        is_mask = g["action"] == "action_mask"
        out_label = "STOP (neutral)" if is_stop else ("masked action" if is_mask else "pass + flag")
        edges.append(
            {
                "id": f"e_out_{g['id']}__dualsense",
                "type": "gf_to_output",
                "from": g["id"],
                "to": "dualsense_output",
                "label": out_label,
                "file": g["file"],
                "line": g["line"],
                "condition": g["condition"],
            }
        )

    loop_edges = [e for e in edges if e["type"] == "loop"]
    call_edges = [e for e in edges if e["type"] == "call"]
    return_edges = [e for e in edges if e["type"] == "return"]
    sf_to_gf_edges = [e for e in edges if e["type"] == "sf_to_gf"]
    gf_to_sf_edges = [e for e in edges if e["type"] == "gf_to_sf"]
    toggle_dep_count = sum(len(t["usedBy"]) for t in toggles)

    default_overrides = load_default_overrides(fsm_dir)

    graph = {
        "schemaVersion": "1.3",
        "generatedAt": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "sourceDir": rel(fsm_dir),
        "guardConfig": guard_cfg,
        "stageActionMasks": stage_masks,
        "defaultOverrides": default_overrides,
        "summary": {
            "totalNodes": len(nodes),
            "skillCount": len(ordered_skills),
            "guardCount": len(guard_nodes),
            "stageMaskCount": len(stage_masks),
            "ioNodeCount": 2,
            "toggleCount": len(toggles),
            "toggleDependencyCount": toggle_dep_count,
            "totalEdges": len(edges),
            "loopEdgeCount": len(loop_edges),
            "callEdgeCount": len(call_edges),
            "returnEdgeCount": len(return_edges),
            "sfToSfEdgeCount": len(call_edges),
            "sfToSfCallSiteCount": len(raw_call_sites),
            "sfToGfEdgeCount": len(sf_to_gf_edges),
            "gfToSfEdgeCount": len(gf_to_sf_edges),
        },
        "nodes": nodes,
        "edges": edges,
        "toggles": toggles,
    }
    return graph


def generate_html(graph: Dict[str, Any]) -> str:
    """Render a 100% self-contained, zero-CDN, dark-mode interactive SVG Call Graph + Live Node Editor."""
    graph_json_safe = json.dumps(graph, ensure_ascii=False, indent=2).replace("</", "<\\/")

    template = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PS5 AI Studio — Minimal Core v0.1 FSM Call Graph &amp; Live Node Editor</title>
<style>
  :root {
    --bg: #0b0f17;
    --bg-panel: #111827;
    --bg-card: #161f31;
    --bg-card-hover: #1d2840;
    --border: #26334d;
    --border-strong: #3b4f75;
    --text: #e6edf7;
    --text-muted: #93a4bf;
    --text-dim: #64748b;
    --orch: #a78bfa;
    --orch-bg: #1e1636;
    --domain: #38bdf8;
    --domain-bg: #102438;
    --atomic: #34d399;
    --atomic-bg: #0f2924;
    --gf-stop: #f87171;
    --gf-stop-bg: #2e1519;
    --gf-flag: #fbbf24;
    --gf-flag-bg: #2e2412;
    --gf-mask: #22d3ee;
    --gf-mask-bg: #0d2b35;
    --io: #94a3b8;
    --io-bg: #182132;
    --live: #22c55e;
    --accent: #60a5fa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang TC", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text); font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
  }
  .app { display: flex; flex-direction: column; height: 100vh; width: 100vw; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; padding: 10px 16px; background: var(--bg-panel);
    border-bottom: 1px solid var(--border); flex-shrink: 0; flex-wrap: wrap;
  }
  .title-block { display: flex; align-items: center; gap: 10px; }
  .logo-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: linear-gradient(135deg, var(--orch), var(--domain));
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.65);
  }
  h1 { font-size: 15px; margin: 0; font-weight: 650; letter-spacing: 0.2px; }
  .subtitle { font-size: 11px; color: var(--text-muted); margin-top: 1px; }
  .stats-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .pill {
    font-size: 11px; padding: 3px 8px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--bg-card); color: var(--text-muted);
    font-family: var(--mono); white-space: nowrap;
  }
  .pill strong { color: var(--text); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .url-input {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; font-size: 11px; font-family: var(--mono);
    width: 175px; outline: none;
  }
  .url-input:focus { border-color: var(--domain); }
  .btn {
    background: var(--bg-card); color: var(--text); border: 1px solid var(--border-strong);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 5px;
    transition: all 0.14s ease; white-space: nowrap;
  }
  .btn:hover { background: var(--bg-card-hover); border-color: var(--domain); }
  .btn.live-on {
    background: rgba(34, 197, 94, 0.16); border-color: var(--live); color: #86efac;
  }
  .btn-primary {
    background: linear-gradient(135deg, #2563eb, #0284c7);
    border-color: #38bdf8; color: #ffffff;
    box-shadow: 0 2px 10px rgba(37, 99, 235, 0.35);
  }
  .btn-primary:hover {
    background: linear-gradient(135deg, #3b82f6, #0ea5e9);
    border-color: #7dd3fc;
  }
  .btn-sm { padding: 4px 8px; font-size: 11px; }
  .status-badge {
    font-size: 11px; padding: 4px 9px; border-radius: 6px; font-family: var(--mono);
    border: 1px solid var(--border); background: var(--bg); color: var(--text-muted);
    display: inline-flex; align-items: center; gap: 6px;
  }
  .status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--text-dim); }
  .status-badge.online { border-color: rgba(34, 197, 94, 0.45); color: #86efac; }
  .status-badge.online .status-dot { background: var(--live); box-shadow: 0 0 8px var(--live); }
  .status-badge.offline { border-color: rgba(251, 191, 36, 0.35); color: #fde68a; }
  .status-badge.offline .status-dot { background: var(--gf-flag); }
  .status-badge.estop { border-color: rgba(248, 113, 113, 0.65); color: #fecaca; background: rgba(248, 113, 113, 0.14); }
  .status-badge.estop .status-dot { background: var(--gf-stop); box-shadow: 0 0 8px var(--gf-stop); }

  .workspace { display: flex; flex: 1; min-height: 82vh; overflow: hidden; }
  .canvas-pane {
    flex: 1; min-width: 0; min-height: 82vh; position: relative; overflow: hidden;
    display: flex; flex-direction: column;
    background: var(--bg);
  }
  .cg-toolbar {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    padding: 7px 12px; background: rgba(15, 23, 42, 0.95);
    border-bottom: 1px solid var(--border); flex-shrink: 0; z-index: 7;
  }
  .layout-pill-bar {
    display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap;
    background: rgba(9, 13, 22, 0.85); border: 1px solid var(--border-strong);
    padding: 3px; border-radius: 9px;
  }
  .layout-pill {
    background: transparent; color: var(--text-muted); border: 1px solid transparent;
    border-radius: 6px; padding: 4px 10px; font-size: 11.5px; font-weight: 700;
    cursor: pointer; transition: all 0.14s ease; white-space: nowrap; font-family: var(--sans);
  }
  .layout-pill:hover { color: var(--text); background: rgba(56, 189, 248, 0.10); }
  .layout-pill.active {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.34), rgba(14, 165, 233, 0.28));
    border-color: #38bdf8; color: #e0f2fe;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.25);
  }
  .layout-meta-pill {
    font-size: 10.5px; font-family: var(--mono); color: #7dd3fc;
    padding: 3px 8px; border-radius: 999px; border: 1px solid rgba(56, 189, 248, 0.32);
    background: rgba(16, 36, 56, 0.55); white-space: nowrap;
  }
  .svg-stage {
    flex: 1; min-width: 0; min-height: 0; position: relative; overflow: hidden;
    background:
      radial-gradient(circle at 20% 15%, rgba(167, 139, 250, 0.06), transparent 40%),
      radial-gradient(circle at 80% 85%, rgba(56, 189, 248, 0.06), transparent 45%),
      linear-gradient(to right, rgba(38, 51, 77, 0.18) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(38, 51, 77, 0.18) 1px, transparent 1px),
      var(--bg);
    background-size: 100% 100%, 100% 100%, 28px 28px, 28px 28px, 100% 100%;
    cursor: grab; touch-action: none;
  }
  .svg-stage.dragging { cursor: grabbing; }
  svg#callGraphSvg { width: 100%; height: 100%; display: block; user-select: none; }
  .stage-footer {
    display: flex; align-items: center; gap: 10px; flex-wrap: nowrap;
    padding: 7px 12px; background: rgba(13, 19, 32, 0.96);
    border-top: 1px solid var(--border); flex-shrink: 0; z-index: 7;
  }
  .zoom-bar {
    display: flex; align-items: center; gap: 5px; flex-shrink: 0;
  }
  .zoom-btn {
    min-width: 30px; height: 28px; padding: 0 8px; border-radius: 6px; border: 1px solid var(--border-strong);
    background: var(--bg-card); color: var(--text); font-size: 11.5px; font-weight: 700;
    font-family: var(--mono); cursor: pointer; display: flex; align-items: center; justify-content: center;
    white-space: nowrap; transition: all 0.12s ease;
  }
  .zoom-btn:hover { border-color: var(--domain); background: var(--bg-card-hover); color: #7dd3fc; }
  .zoom-btn.active { background: rgba(56, 189, 248, 0.22); border-color: #38bdf8; color: #e0f2fe; }
  .debug-ticker {
    flex: 1; min-width: 0;
    background: rgba(9, 13, 22, 0.85); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; font-size: 11px; font-family: var(--mono);
    color: var(--text); display: flex; align-items: center; gap: 8px; overflow-x: auto;
    white-space: nowrap;
  }
  @media (max-width: 960px) {
    .stage-footer { flex-wrap: wrap; }
    .debug-ticker { flex-basis: 100%; }
  }
  .legend-bar {
    display: flex; gap: 9px; flex-wrap: wrap; align-items: center;
    font-size: 11px; color: var(--text-muted);
  }
  .legend-item { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
  .swatch { width: 9px; height: 9px; border-radius: 2px; }

  /* Floating Live 9-Bin 3-in-1 Corridor HUD */
  .corridor-hud {
    position: absolute; bottom: 14px; right: 14px; width: 320px;
    background: rgba(17, 24, 39, 0.94); border: 1px solid var(--border-strong);
    border-radius: 10px; padding: 9px 11px; backdrop-filter: blur(8px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    display: none;
  }
  .corridor-hud.visible { display: block; }
  .corridor-hud-head {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 10.5px; font-family: var(--mono); color: var(--text-muted); margin-bottom: 6px;
  }
  .corridor-hud-head strong { color: #7dd3fc; }
  .corridor-gps-track {
    position: relative; height: 14px; margin-bottom: 4px;
    background: rgba(11, 15, 23, 0.7); border-radius: 4px; border: 1px solid var(--border);
  }
  .corridor-gps-center {
    position: absolute; left: 50%; top: 1px; bottom: 1px; width: 1px;
    background: rgba(148, 163, 184, 0.35);
  }
  .corridor-gps-marker {
    position: absolute; top: 1px; transform: translateX(-50%);
    font-size: 10px; line-height: 11px; font-weight: 800; font-family: var(--mono);
    padding: 0 4px; border-radius: 3px; white-space: nowrap;
  }
  .corridor-bins {
    display: grid; grid-template-columns: repeat(9, 1fr); gap: 4px;
    height: 62px; align-items: end; padding: 4px 4px 2px 4px;
    background: rgba(11, 15, 23, 0.75); border: 1px solid var(--border);
    border-radius: 6px; position: relative;
  }
  .corridor-thresh-line {
    position: absolute; left: 3px; right: 3px; height: 1px;
    border-top: 1px dashed rgba(248, 113, 113, 0.75); pointer-events: none; z-index: 2;
  }
  .cbin {
    height: 100%; display: flex; flex-direction: column; justify-content: flex-end;
    align-items: center; position: relative;
  }
  .cbin-stack {
    width: 100%; height: 100%; display: flex; align-items: flex-end; gap: 1px;
  }
  .cbin-depth {
    flex: 1; border-radius: 2px 2px 0 0; min-height: 2px; transition: height 0.12s ease;
  }
  .cbin-road {
    width: 42%; border-radius: 2px 2px 0 0; min-height: 2px;
    background: rgba(56, 189, 248, 0.82); transition: height 0.12s ease;
  }
  .corridor-meta {
    display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px;
    font-size: 10px; font-family: var(--mono); color: var(--text-muted);
  }
  .corridor-meta span {
    background: var(--bg); border: 1px solid var(--border); padding: 1px 5px; border-radius: 4px;
  }

  /* Right Inspector + Sticky Action Bar (~25% width by default so Call Graph gets ~75%+, collapsible to 100% Fullscreen!) */
  .inspector {
    width: 390px; max-width: 26vw; min-width: 340px; background: var(--bg-panel);
    border-left: 1px solid var(--border); display: flex; flex-direction: column;
    min-height: 0; flex-shrink: 0; transition: width 0.16s ease;
  }
  .inspector.collapsed { display: none !important; }
  .inspector-head {
    padding: 11px 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-shrink: 0;
  }
  .inspector-head-left { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .inspector-head h2 {
    margin: 0; font-size: 13.5px; font-weight: 650;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .dirty-dot {
    font-size: 10px; font-family: var(--mono); padding: 2px 6px; border-radius: 999px;
    background: rgba(251, 191, 36, 0.18); border: 1px solid rgba(251, 191, 36, 0.55);
    color: #fde68a; display: none; white-space: nowrap;
  }
  .dirty-dot.visible { display: inline-block; }
  .inspector-body {
    padding: 12px 14px; overflow-y: auto; flex: 1; display: flex; flex-direction: column; gap: 11px;
  }
  .inspector-footer {
    border-top: 1px solid var(--border-strong); background: #0d1320;
    padding: 10px 12px; display: flex; flex-direction: column; gap: 7px; flex-shrink: 0;
  }
  .action-toast {
    font-size: 11.5px; line-height: 1.35; padding: 6px 9px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--bg-card); color: var(--text-muted);
    display: none; word-break: break-word;
  }
  .action-toast.visible { display: block; }
  .action-toast.ok { background: rgba(34, 197, 94, 0.14); border-color: rgba(34, 197, 94, 0.5); color: #86efac; }
  .action-toast.warn { background: rgba(251, 191, 36, 0.14); border-color: rgba(251, 191, 36, 0.5); color: #fde68a; }
  .action-toast.err { background: rgba(248, 113, 113, 0.14); border-color: rgba(248, 113, 113, 0.5); color: #fecaca; }
  .action-toast.info { background: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.5); color: #bae6fd; }
  .action-row-main { display: flex; gap: 6px; }
  .action-row-main .btn-primary { flex: 1; padding: 8px 12px; font-size: 12.5px; }
  .action-row-sub { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }

  .card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px; padding: 11px 12px;
  }
  .card h3 {
    margin: 0 0 8px 0; font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.65px; color: var(--text-muted); font-weight: 700;
  }
  .kv { display: grid; grid-template-columns: 98px 1fr; gap: 5px 8px; font-size: 12px; }
  .kv .k { color: var(--text-muted); }
  .kv .v { font-family: var(--mono); color: var(--text); word-break: break-word; }
  .desc { font-size: 12px; line-height: 1.5; color: #cbd5e1; margin: 0; }
  .badge {
    display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 10.5px;
    font-family: var(--mono); font-weight: 650; border: 1px solid transparent;
  }
  .badge.orchestrator { background: var(--orch-bg); color: var(--orch); border-color: rgba(167,139,250,0.4); }
  .badge.domain { background: var(--domain-bg); color: var(--domain); border-color: rgba(56,189,248,0.4); }
  .badge.atomic { background: var(--atomic-bg); color: var(--atomic); border-color: rgba(52,211,153,0.4); }
  .badge.gf-stop { background: var(--gf-stop-bg); color: var(--gf-stop); border-color: rgba(248,113,113,0.45); }
  .badge.gf-flag { background: var(--gf-flag-bg); color: var(--gf-flag); border-color: rgba(251,191,36,0.45); }
  .badge.gf-mask { background: var(--gf-mask-bg); color: var(--gf-mask); border-color: rgba(34,211,238,0.45); }
  .badge.io { background: var(--io-bg); color: var(--io); border-color: rgba(148,163,184,0.4); }

  /* Node Editor Tabs & Controls */
  .editor-card {
    background: #131c2e; border: 1px solid var(--border-strong); border-radius: 9px;
    overflow: hidden;
  }
  .editor-tabs {
    display: grid; grid-template-columns: repeat(3, 1fr);
    background: #0d1320; border-bottom: 1px solid var(--border);
  }
  .editor-tab {
    background: transparent; border: none; border-bottom: 2px solid transparent;
    color: var(--text-muted); padding: 9px 6px; font-size: 11.5px; font-weight: 650;
    cursor: pointer; transition: all 0.14s ease; text-align: center;
  }
  .editor-tab:hover { color: var(--text); background: rgba(56, 189, 248, 0.06); }
  .editor-tab.active {
    color: #7dd3fc; border-bottom-color: #38bdf8; background: rgba(56, 189, 248, 0.1);
  }
  .editor-pane { padding: 11px 12px; display: flex; flex-direction: column; gap: 10px; }

  .preset-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .preset-btn {
    background: var(--bg); color: var(--text-muted); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 5px; font-size: 11px; font-weight: 650;
    cursor: pointer; text-align: center; line-height: 1.25; transition: all 0.14s ease;
  }
  .preset-btn:hover { border-color: var(--domain); color: var(--text); }
  .preset-btn.active {
    background: rgba(34, 197, 94, 0.16); border-color: #22c55e; color: #86efac;
    box-shadow: 0 0 8px rgba(34, 197, 94, 0.25);
  }
  .preset-btn.preset-sf.active {
    background: rgba(167, 139, 250, 0.2); border-color: #a78bfa; color: #ddd6fe;
  }
  .preset-btn.preset-nn.active {
    background: rgba(56, 189, 248, 0.18); border-color: #38bdf8; color: #bae6fd;
  }

  .param-group-title {
    font-size: 10.5px; font-weight: 700; color: #93c5fd; letter-spacing: 0.4px;
    border-bottom: 1px solid rgba(38, 51, 77, 0.7); padding-bottom: 3px; margin-top: 2px;
  }
  .param-row {
    display: flex; flex-direction: column; gap: 4px;
    background: rgba(11, 15, 23, 0.55); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 9px;
  }
  .param-top {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }
  .param-label { font-size: 11.5px; font-weight: 600; color: var(--text); }
  .param-key { font-size: 10px; font-family: var(--mono); color: var(--text-dim); margin-left: 4px; }
  .param-controls { display: flex; align-items: center; gap: 8px; }
  .param-slider {
    flex: 1; accent-color: #38bdf8; cursor: pointer; height: 4px;
  }
  .param-num {
    width: 68px; background: var(--bg); color: #e0f2fe; border: 1px solid var(--border-strong);
    border-radius: 5px; padding: 3px 6px; font-size: 11.5px; font-family: var(--mono);
    text-align: right; outline: none;
  }
  .param-num:focus { border-color: var(--domain); }
  .weight-bar-wrap {
    height: 8px; border-radius: 999px; overflow: hidden; display: flex;
    background: var(--bg); border: 1px solid var(--border);
  }
  .weight-seg-road { background: #38bdf8; transition: width 0.12s ease; }
  .weight-seg-nav { background: #a78bfa; transition: width 0.12s ease; }
  .weight-seg-center { background: #34d399; transition: width 0.12s ease; }
  .weight-legend {
    display: flex; justify-content: space-between; font-size: 10px;
    font-family: var(--mono); color: var(--text-muted); margin-top: 2px;
  }

  /* Stage Masks Pill Grid */
  .stage-pills { display: flex; flex-wrap: wrap; gap: 4px; }
  .stage-pill {
    font-size: 10.5px; font-family: var(--mono); padding: 3px 7px; border-radius: 5px;
    border: 1px solid var(--border); background: var(--bg); color: var(--text-muted);
    cursor: pointer; transition: all 0.12s ease;
  }
  .stage-pill:hover { border-color: var(--gf-mask); color: var(--text); }
  .stage-pill.active {
    background: rgba(34, 211, 238, 0.18); border-color: var(--gf-mask); color: #a5f3fc; font-weight: 700;
  }
  .mask-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px;
  }
  .mask-pill {
    display: flex; align-items: center; justify-content: space-between; gap: 4px;
    padding: 6px 7px; border-radius: 6px; font-size: 11px; font-family: var(--mono);
    font-weight: 650; cursor: pointer; border: 1px solid transparent; transition: all 0.12s ease;
    user-select: none;
  }
  .mask-pill.allowed {
    background: rgba(34, 197, 94, 0.16); border-color: rgba(34, 197, 94, 0.55); color: #86efac;
  }
  .mask-pill.allowed:hover { background: rgba(34, 197, 94, 0.25); }
  .mask-pill.blocked {
    background: rgba(248, 113, 113, 0.08); border-color: rgba(248, 113, 113, 0.3); color: #94a3b8;
  }
  .mask-pill.blocked:hover { border-color: rgba(248, 113, 113, 0.6); color: #fecaca; }
  .mask-state-tag { font-size: 9.5px; font-weight: 700; opacity: 0.92; }

  .axis-list { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }
  .axis-item {
    display: flex; align-items: center; gap: 5px;
    background: rgba(11, 15, 23, 0.55); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 6px;
  }
  .axis-item .mask-pill { flex: 1; padding: 4px 6px; }
  .axis-limit-input {
    width: 54px; background: var(--bg); color: #fde68a; border: 1px solid var(--border);
    border-radius: 4px; padding: 3px 4px; font-size: 10.5px; font-family: var(--mono);
    text-align: right; outline: none;
  }
  .axis-limit-input:focus { border-color: var(--gf-flag); }
  .axis-limit-input:disabled { opacity: 0.35; cursor: not-allowed; }

  /* Custom Conditions */
  .cond-list { display: flex; flex-direction: column; gap: 6px; }
  .cond-row {
    background: rgba(11, 15, 23, 0.65); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 8px; display: flex; flex-direction: column; gap: 4px;
  }
  .cond-row.disabled { opacity: 0.55; }
  .cond-top {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }
  .cond-left { display: flex; align-items: center; gap: 6px; min-width: 0; }
  .cond-expr {
    font-size: 11px; font-family: var(--mono); color: #e2e8f0;
    word-break: break-word;
  }
  .cond-stage-badge {
    font-size: 9.5px; font-family: var(--mono); padding: 1px 5px; border-radius: 4px;
    background: rgba(34, 211, 238, 0.14); border: 1px solid rgba(34, 211, 238, 0.4); color: #67e8f9;
    white-space: nowrap;
  }
  .cond-del {
    background: transparent; border: 1px solid rgba(248, 113, 113, 0.35); color: #fca5a5;
    border-radius: 4px; padding: 2px 6px; font-size: 10.5px; cursor: pointer;
  }
  .cond-del:hover { background: rgba(248, 113, 113, 0.18); }
  .cond-note { font-size: 10.5px; color: var(--text-muted); padding-left: 22px; }

  .cond-form {
    background: rgba(11, 15, 23, 0.72); border: 1px dashed var(--border-strong);
    border-radius: 7px; padding: 9px; display: flex; flex-direction: column; gap: 6px;
  }
  .cond-form-row { display: flex; gap: 5px; align-items: center; }
  .cond-select, .cond-input {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 5px; padding: 5px 6px; font-size: 11px; font-family: var(--mono); outline: none;
  }
  .cond-select:focus, .cond-input:focus { border-color: var(--domain); }
  .cond-tag-lbl {
    font-size: 10px; font-family: var(--mono); font-weight: 700; color: var(--domain);
    min-width: 30px;
  }

  .link-list { display: flex; flex-direction: column; gap: 6px; }
  .link-row {
    background: rgba(11, 15, 23, 0.6); border: 1px solid var(--border); border-radius: 6px;
    padding: 7px 9px; cursor: pointer; transition: border-color 0.12s ease, background 0.12s ease;
  }
  .link-row:hover { border-color: var(--domain); background: rgba(56, 189, 248, 0.08); }
  .link-row .top {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    font-size: 12px; font-family: var(--mono); font-weight: 600; color: var(--text);
  }
  .link-row .sub { font-size: 11px; color: var(--text-muted); margin-top: 3px; line-height: 1.35; }
  .chip-wrap { display: flex; flex-wrap: wrap; gap: 5px; }
  .chip {
    font-size: 11px; font-family: var(--mono); padding: 3px 7px; border-radius: 5px;
    border: 1px solid var(--border); background: var(--bg); color: var(--text-muted);
    cursor: pointer; transition: all 0.12s ease;
  }
  .chip:hover { border-color: var(--domain); color: var(--text); }
  .chip.active { background: rgba(56, 189, 248, 0.2); border-color: var(--domain); color: #e0f2fe; }
  .chip.tag-chip { cursor: default; font-size: 10.5px; color: #94a3b8; }
  .code-line {
    font-family: var(--mono); font-size: 11px; background: #090d14;
    border: 1px solid var(--border); border-radius: 5px; padding: 6px 8px;
    color: #93c5fd; overflow-x: auto; white-space: pre-wrap; margin-top: 4px;
  }
  .live-stack { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 4px; }
  .stack-arrow { color: var(--text-dim); font-size: 11px; }
  .mask-table {
    width: 100%; border-collapse: collapse; font-size: 11px; font-family: var(--mono);
  }
  .mask-table th, .mask-table td {
    border-bottom: 1px solid var(--border); padding: 5px 4px; text-align: left; vertical-align: top;
  }
  .mask-table th { color: var(--text-muted); font-weight: 700; }

  /* SVG interactive styling */
  .svg-node { cursor: pointer; transition: opacity 0.15s ease; }
  .svg-node .node-box { transition: stroke-width 0.15s ease, filter 0.15s ease; }
  .svg-node:hover .node-box { filter: brightness(1.18); stroke-width: 2.2; }
  .svg-node.selected .node-box { stroke: #ffffff !important; stroke-width: 2.6; filter: drop-shadow(0 0 10px rgba(255,255,255,0.38)); }
  .svg-node.toggle-hl .node-box { stroke: #38bdf8 !important; stroke-width: 2.6; filter: drop-shadow(0 0 10px rgba(56,189,248,0.55)); }
  .svg-node.dimmed { opacity: 0.24; }
  .svg-node.live-active .node-box {
    stroke: #22c55e !important; stroke-width: 3;
    filter: drop-shadow(0 0 14px rgba(34, 197, 94, 0.8));
    animation: pulseLive 1.4s ease-in-out infinite;
  }
  .svg-node.live-k3 .node-box {
    stroke: #fbbf24 !important; stroke-width: 3;
    filter: drop-shadow(0 0 14px rgba(251, 191, 36, 0.85));
  }
  .svg-node.live-k6 .node-box {
    stroke: #22d3ee !important; stroke-width: 3;
    filter: drop-shadow(0 0 14px rgba(34, 211, 238, 0.85));
  }
  .svg-node.live-estop .node-box {
    stroke: #f87171 !important; stroke-width: 3;
    filter: drop-shadow(0 0 14px rgba(248, 113, 113, 0.9));
  }
  .svg-edge-group { cursor: pointer; }
  .svg-edge-hit { fill: none; stroke: transparent; stroke-width: 14; }
  .svg-edge-path { fill: none; transition: stroke-width 0.15s ease, opacity 0.15s ease; }
  .svg-edge-group:hover .svg-edge-path { stroke-width: 3.0 !important; opacity: 1 !important; }
  .svg-edge-group.selected .svg-edge-path { stroke: #ffffff !important; stroke-width: 3.2 !important; opacity: 1 !important; }
  .svg-edge-group.dimmed { opacity: 0.14; }
  .svg-edge-group.live-active .svg-edge-path,
  .svg-edge-group.live-call-active .svg-edge-path {
    stroke: #22d3ee !important; stroke-width: 3.3 !important; opacity: 1 !important;
    filter: drop-shadow(0 0 8px rgba(34, 211, 238, 0.85));
    stroke-dasharray: 9 5; animation: dashFlow 0.65s linear infinite;
  }
  .svg-edge-group.live-loop-active .svg-edge-path {
    stroke: #f59e0b !important; stroke-width: 3.2 !important; opacity: 1 !important;
    filter: drop-shadow(0 0 9px rgba(245, 158, 11, 0.85));
    stroke-dasharray: 7 4; animation: dashFlow 0.7s linear infinite;
  }
  .svg-edge-group.live-return-flash .svg-edge-path {
    stroke: #10b981 !important; stroke-width: 3.3 !important; opacity: 1 !important;
    filter: drop-shadow(0 0 10px rgba(16, 185, 129, 0.95));
    stroke-dasharray: 7 4 !important; animation: dashFlow 0.55s linear infinite;
  }
  .svg-edge-group.live-k3 .svg-edge-path {
    stroke: #fbbf24 !important; stroke-width: 3.0 !important;
    animation: dashFlow 0.85s linear infinite;
  }
  @keyframes dashFlow { to { stroke-dashoffset: -26; } }
  @keyframes pulseLive {
    0%, 100% { filter: drop-shadow(0 0 10px rgba(34, 197, 94, 0.7)); }
    50% { filter: drop-shadow(0 0 18px rgba(34, 197, 94, 1.0)); }
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="title-block">
      <div class="logo-dot"></div>
      <div>
        <h1>PS5 AI Studio · Minimal Core v0.1 FSM Call Graph &amp; Node Editor</h1>
        <div class="subtitle">點擊任一 SF / GF 節點即可即時調整門檻、設定可按/不可按白名單、新增自訂條件並熱更新至實機</div>
      </div>
    </div>
    <div class="stats-row" id="statsRow"></div>
    <div class="controls">
      <input id="baseUrlInput" class="url-input" type="text" value="http://127.0.0.1:8766" title="PS5AIStudio LAN Web API Base URL" />
      <button id="livePollBtn" class="btn" type="button">Live Poll (127.0.0.1:8766)</button>
      <button id="toggleInspectorBtn" class="btn" type="button" title="收合右側編輯器，將 Call Graph 放大至 100% 全畫面除錯">⇥ 收合編輯器 / ⛶ 全螢幕圖譜</button>
      <span id="liveStatusBadge" class="status-badge"><span class="status-dot"></span><span id="liveStatusText">Static Mode</span></span>
    </div>
  </header>

  <div class="workspace">
    <div class="canvas-pane" id="canvasPane">
      <div class="cg-toolbar" id="cgToolbar">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <div class="layout-pill-bar" id="layoutModeBar" role="tablist" aria-label="Call Graph 佈局模式">
            <button type="button" class="layout-pill active" data-layout-mode="adaptive" title="依容器寬度自動折行 1–4 欄平衡階層（絕不橫向暴衝）">📐 自適應階層</button>
            <button type="button" class="layout-pill" data-layout-mode="spine" title="左側主任務縱向流水線 + 右側水平原子技能分支 (CALL ──► 右, ◄── RETURN 左)">🧬 縱向脊柱</button>
            <button type="button" class="layout-pill" data-layout-mode="focus" title="中央展開 activeCallStack 與直接子技能，待命 SF 收納至底部技能架">🎯 聚焦執行中</button>
          </div>
          <span class="layout-meta-pill" id="layoutMetaBadge">自適應 · 載入中</span>
        </div>
        <div class="legend-bar">
          <span class="legend-item" style="color:#38bdf8;font-family:var(--mono);font-weight:700;">━━► CALL</span>
          <span class="legend-item" style="color:#34d399;font-family:var(--mono);font-weight:700;">┈┈► RETURN</span>
          <span class="legend-item" style="color:#c084fc;font-family:var(--mono);font-weight:700;">↺ LOOP</span>
          <span class="legend-item" style="color:#fbbf24;font-family:var(--mono);font-weight:700;">╍╍► K3</span>
          <span class="legend-item" style="color:#22d3ee;font-family:var(--mono);font-weight:700;">🛡️ GF 60Hz</span>
          <span class="legend-item"><span class="swatch" style="background:var(--orch)"></span>Orch</span>
          <span class="legend-item"><span class="swatch" style="background:var(--domain)"></span>Domain</span>
          <span class="legend-item"><span class="swatch" style="background:var(--atomic)"></span>Atomic</span>
          <span class="legend-item"><span class="swatch" style="background:var(--gf-stop)"></span>GF K2–K6</span>
        </div>
      </div>
      <div class="svg-stage" id="svgStage">
        <svg id="callGraphSvg"></svg>
        <div class="corridor-hud" id="corridorHud"></div>
      </div>
      <div class="stage-footer" id="stageFooter">
        <div class="zoom-bar">
          <button class="zoom-btn" id="zoomOutBtn" title="縮小 (Zoom Out)">🔍 −</button>
          <button class="zoom-btn active" id="zoomFitBtn" data-zpct="fit" title="自動適應視窗 (雙擊空白畫布亦可自動適應)">🎯 Fit</button>
          <button class="zoom-btn" id="zoom100Btn" data-zpct="100" title="100% 原始可讀比例（支援滑鼠拖曳平移）">100%</button>
          <button class="zoom-btn" id="zoom130Btn" data-zpct="130" title="放大至 130% 檢視細節">130%</button>
          <button class="zoom-btn" id="zoom160Btn" data-zpct="160" title="放大至 160% 除錯模式">160%</button>
          <button class="zoom-btn" id="zoomInBtn" title="放大 (Zoom In)">🔍 +</button>
          <button class="zoom-btn" id="fullscreenGraphBtn" title="切換 100% 全螢幕 Call Graph">⛶ 全螢幕</button>
        </div>
        <div class="debug-ticker" id="liveDebugTicker">
          <span style="color:#7dd3fc;font-weight:800;">🐞 Call Graph Debug Ticker:</span>
          <span style="color:var(--text-muted);">拖曳空白畫布平移 · 滾輪縮放 · 雙擊空白處 🎯 Fit · 點選 Live Poll 即時追蹤</span>
        </div>
      </div>
    </div>

    <aside class="inspector" id="inspectorPane">
      <div class="inspector-head">
        <div class="inspector-head-left">
          <h2 id="inspectorTitle">Architecture Overview</h2>
          <span id="dirtyBadge" class="dirty-dot">● 未套用</span>
        </div>
        <button class="btn btn-sm" id="clearSelBtn">Overview</button>
      </div>
      <div class="inspector-body" id="inspectorBody"></div>
      <div class="inspector-footer">
        <div id="actionToast" class="action-toast"></div>
        <div class="action-row-main">
          <button id="liveApplyBtn" class="btn btn-primary" type="button">🚀 套用並熱更新 (Live Apply)</button>
        </div>
        <div class="action-row-sub">
          <button id="loadLiveBtn" class="btn btn-sm" type="button">🔄 從實機載入</button>
          <button id="copyJsonBtn" class="btn btn-sm" type="button">📋 複製 JSON</button>
          <button id="resetDefaultBtn" class="btn btn-sm" type="button">↩️ 重設預設</button>
        </div>
      </div>
    </aside>
  </div>
</div>

<script>
const GRAPH_DATA = __GRAPH_JSON__;

// Smart API base URL: when served directly from :8766 or :8767 use same-origin (zero CORS)
const IS_SAME_ORIGIN_API = (window.location.protocol === "http:" || window.location.protocol === "https:")
  && (String(window.location.port) === "8766" || String(window.location.port) === "8767");
const DEFAULT_API_BASE = IS_SAME_ORIGIN_API ? window.location.origin : "http://127.0.0.1:8766";

const ALL_BUTTONS = [
  { id: "triangle", label: "△ triangle" },
  { id: "circle", label: "○ circle" },
  { id: "square", label: "□ square" },
  { id: "cross", label: "✕ cross" },
  { id: "l1", label: "L1" },
  { id: "r1", label: "R1" },
  { id: "dpad_up", label: "↑ dpad_up" },
  { id: "dpad_down", label: "↓ dpad_down" },
  { id: "dpad_left", label: "← dpad_left" },
  { id: "dpad_right", label: "→ dpad_right" },
  { id: "touchpad", label: "touchpad" },
  { id: "options", label: "options" },
];

const ALL_AXES = [
  { id: "lx", label: "LX 轉向/左移" },
  { id: "ly", label: "LY 前進/後退" },
  { id: "rx", label: "RX 鏡頭水平" },
  { id: "ry", label: "RY 鏡頭垂直" },
  { id: "l2", label: "L2 煞車" },
  { id: "r2", label: "R2 油門" },
];

const ALL_STAGES = [
  "driving",
  "on_foot",
  "door_prompt_triangle",
  "qte_lockpick",
  "qte_mash_circle",
  "qte_mash_square",
  "switch_seat",
  "map_waypoint",
  "sell_car_menu",
];

const NODE_PRIMARY_STAGE = {
  main_loop: "on_foot",
  opt_a_driving_shield: "driving",
  opt_a_toggle_shield: "driving",
  qte_lockpick: "qte_lockpick",
  k3_hotwire: "qte_mash_circle",
  switch_seat: "switch_seat",
  qte_mash_square: "qte_mash_square",
  qte_prompt_guard: "qte_mash_square",
  set_paynspray_waypoint: "map_waypoint",
  sell_car_menu: "sell_car_menu",
  steal_car: "door_prompt_triangle",
  steal_and_sell_car: "on_foot",
  gf_k6: "driving",
  gf_k2: "driving",
  gf_k3: "driving",
  gf_k4: "on_foot",
  gf_k5: "driving",
};

const DRIVING_PARAM_SPECS = [
  { key: "takeoverActConf", label: "低信心接管門檻 (≥1.01 = 100% SF)", group: "接管門檻 (Takeover Thresholds)", min: 0.00, max: 1.01, step: 0.01 },
  { key: "takeoverOodConf", label: "OOD 異常接管門檻", group: "接管門檻 (Takeover Thresholds)", min: 0.00, max: 1.01, step: 0.01 },
  { key: "wRoad", label: "道路語意權重 wRoad", group: "三合一走廊融合權重 (3-in-1 Fusion)", min: 0.00, max: 1.00, step: 0.01 },
  { key: "wNav", label: "GPS 導航權重 wNav", group: "三合一走廊融合權重 (3-in-1 Fusion)", min: 0.00, max: 1.00, step: 0.01 },
  { key: "wCenter", label: "車頭置中權重 wCenter", group: "三合一走廊融合權重 (3-in-1 Fusion)", min: 0.00, max: 1.00, step: 0.01 },
  { key: "corridorCruiseR2", label: "走廊巡航油門 R2", group: "巡航與安全避障 (Corridor & Safety)", min: 0.20, max: 1.00, step: 0.01 },
  { key: "corridorSteerGain", label: "走廊轉向增益", group: "巡航與安全避障 (Corridor & Safety)", min: 0.30, max: 1.50, step: 0.01 },
  { key: "minBinClearance", label: "最小深度安全餘裕", group: "巡航與安全避障 (Corridor & Safety)", min: 0.15, max: 0.70, step: 0.01 },
  { key: "hoodNearThresh", label: "車頭近距避障門檻", group: "巡航與安全避障 (Corridor & Safety)", min: 0.30, max: 0.85, step: 0.01 },
  { key: "egoHighSpeedThresh", label: "高速轉向限幅門檻", group: "巡航與安全避障 (Corridor & Safety)", min: 0.15, max: 0.80, step: 0.01 },
];

const NODE_PARAM_SPECS = {
  opt_a_driving_shield: DRIVING_PARAM_SPECS,
  opt_a_toggle_shield: DRIVING_PARAM_SPECS,
  qte_lockpick: [
    { key: "weakScore", label: "弱訊號偵測門檻", group: "開鎖 QTE 參數", min: 0.30, max: 0.95, step: 0.01 },
    { key: "hotRedScore", label: "紅圈鎖定門檻", group: "開鎖 QTE 參數", min: 0.20, max: 0.90, step: 0.01 },
    { key: "holdSec", label: "鎖定維持秒數 (s)", group: "開鎖 QTE 參數", min: 0.30, max: 3.00, step: 0.05 },
    { key: "spinGuardMotion", label: "鏡頭旋轉防呆門檻", group: "開鎖 QTE 參數", min: 1.0, max: 15.0, step: 0.1 },
  ],
  switch_seat: [
    { key: "matchScore", label: "換座提示觸發門檻", group: "換座位 QTE 參數 (Switch Seat)", min: 0.35, max: 0.90, step: 0.01 },
    { key: "clearScore", label: "換座完成消失門檻", group: "換座位 QTE 參數 (Switch Seat)", min: 0.15, max: 0.75, step: 0.01 },
    { key: "pressSec", label: "方向鍵短按秒數 (s)", group: "換座位 QTE 參數 (Switch Seat)", min: 0.05, max: 0.50, step: 0.01 },
    { key: "settleSec", label: "換座動畫等待秒數 (s)", group: "換座位 QTE 參數 (Switch Seat)", min: 0.50, max: 3.50, step: 0.05 },
    { key: "maxAttempts", label: "最大嘗試次數", group: "換座位 QTE 參數 (Switch Seat)", min: 1, max: 5, step: 1 },
  ],
  steal_car: [
    { key: "triHoldSec", label: "長按 △ 開門秒數 (s)", group: "偷車流程參數", min: 0.20, max: 2.50, step: 0.05 },
    { key: "hotwireHz", label: "K3 點火連打頻率 (Hz)", group: "偷車流程參數", min: 2.0, max: 15.0, step: 0.1 },
  ],
  steal_and_sell_car: [
    { key: "scanRx", label: "找車鏡頭掃描轉速 Rx", group: "任務編排參數", min: 0.10, max: 1.00, step: 0.01 },
    { key: "driveSliceSec", label: "單次駕駛切片秒數 (s)", group: "任務編排參數", min: 5.0, max: 60.0, step: 1.0 },
  ],
};

const COND_FIELDS = [
  { id: "egoSpeed", label: "egoSpeed (車速 0~1)" },
  { id: "rawNeuralRiskProb", label: "rawNeuralRiskProb (神經風險)" },
  { id: "actConf", label: "actConf (動作信心)" },
  { id: "oodConf", label: "oodConf (OOD 信心)" },
  { id: "roadFrac", label: "roadFrac (道路占比)" },
  { id: "roadCenterX", label: "roadCenterX (道路中心)" },
  { id: "gpsDetected", label: "gpsDetected (GPS 偵測 0/1)" },
  { id: "motion", label: "motion (畫面位移)" },
  { id: "rawFrameDiff", label: "rawFrameDiff (幀差)" },
  { id: "qteCls", label: "qteCls (QTE 類別)" },
  { id: "upperHoodC", label: "upperHoodC (車頭中央深度)" },
  { id: "minimapGpsConf", label: "minimapGpsConf (小地圖紫線信心)" },
];

const COND_OPS = ["<", "<=", ">", ">=", "==", "!="];

const COND_ACTIONS = [
  { id: "force_corridor_sf", label: "force_corridor_sf · 切入三合一走廊駕駛", defaultParam: "" },
  { id: "force_brake", label: "force_brake · 強制煞車", defaultParam: "l2=0.8" },
  { id: "cap_throttle", label: "cap_throttle · 限制最高油門", defaultParam: "maxR2=0.35" },
  { id: "allow_only_button", label: "allow_only_button · 只允許單一按鍵", defaultParam: "button=triangle" },
  { id: "trigger_k3_hotwire", label: "trigger_k3_hotwire · 觸發 K3 點火", defaultParam: "" },
  { id: "emergency_stop", label: "emergency_stop · 緊急停止", defaultParam: "reason=CUSTOM_STOP" },
];

const COND_ACTION_LABEL = Object.fromEntries(COND_ACTIONS.map(a => [a.id, a.label.split(" · ")[1] || a.id]));

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function normalizeOverrides(raw) {
  const base = deepClone(GRAPH_DATA.defaultOverrides || {
    version: 1,
    nodeParams: {},
    stageMasks: {},
    customConditions: [],
  });
  if (!raw || typeof raw !== "object") return base;
  const src = (raw.overrides && typeof raw.overrides === "object") ? raw.overrides : raw;
  const out = {
    version: Number(src.version) || base.version || 1,
    nodeParams: deepClone(base.nodeParams || {}),
    stageMasks: deepClone(base.stageMasks || {}),
    customConditions: Array.isArray(src.customConditions)
      ? deepClone(src.customConditions)
      : deepClone(base.customConditions || []),
  };
  if (src.nodeParams && typeof src.nodeParams === "object") {
    for (const [k, v] of Object.entries(src.nodeParams)) {
      if (v && typeof v === "object") {
        out.nodeParams[k] = Object.assign({}, out.nodeParams[k] || {}, v);
      }
    }
  }
  if (src.stageMasks && typeof src.stageMasks === "object") {
    for (const [st, m] of Object.entries(src.stageMasks)) {
      if (m && typeof m === "object") {
        const cleanLimits = {};
        if (m.axisLimits && typeof m.axisLimits === "object") {
          for (const [ax, lv] of Object.entries(m.axisLimits)) {
            if (Array.isArray(lv) && lv.length >= 2) {
              const mag = Math.max(Math.abs(Number(lv[0]) || 0), Math.abs(Number(lv[1]) || 0));
              if (mag > 0) cleanLimits[ax] = Number(mag.toFixed(3));
            } else if (typeof lv === "number" && Number.isFinite(lv) && lv > 0) {
              cleanLimits[ax] = Number(lv.toFixed(3));
            }
          }
        }
        out.stageMasks[st] = {
          allowAxes: Array.isArray(m.allowAxes) ? m.allowAxes.slice() : [],
          allowButtons: Array.isArray(m.allowButtons) ? m.allowButtons.slice() : [],
          axisLimits: cleanLimits,
        };
      }
    }
  }
  for (const st of ALL_STAGES) {
    if (!out.stageMasks[st]) {
      out.stageMasks[st] = { allowAxes: [], allowButtons: [], axisLimits: {} };
    }
  }
  return out;
}

const HAS_MAIN_LOOP = GRAPH_DATA.nodes.some(n => n.id === "main_loop");

function clampNum(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function splitBalancedRows(items, maxCols) {
  if (!items || !items.length) return [];
  const cap = Math.max(1, maxCols);
  if (items.length <= cap) return [items.slice()];
  const numRows = Math.ceil(items.length / cap);
  const base = Math.floor(items.length / numRows);
  const rem = items.length % numRows;
  const rows = [];
  let idx = 0;
  for (let r = 0; r < numRows; r++) {
    const cnt = base + (r < rem ? 1 : 0);
    rows.push(items.slice(idx, idx + cnt));
    idx += cnt;
  }
  return rows;
}

const NODE_LAYOUT = {};
let CURRENT_LAYOUT = {
  mode: "adaptive",
  containerW: 1120,
  containerH: 780,
  layoutW: 1120,
  layoutH: 1080,
  maxCols: 4,
  nodes: NODE_LAYOUT,
  legendBox: { x: 24, y: 10, w: 1072, h: 32, items: [] },
  slot2Box: { x: 24, y: 128, w: 1072, h: 640, title: "" },
  slot1Box: { x: 24, y: 840, w: 1072, h: 160, title: "" },
  bus: { x: 560, top: 768, bot: 834, pillW: 480, text: "" },
  tierHeaders: [],
  spineConnectors: [],
  idleShelfBox: null,
  focusHiddenNodes: new Set(),
};

const state = {
  selectedNodeId: null,
  selectedEdgeId: null,
  selectedToggle: null,
  livePolling: false,
  pollTimer: null,
  live: null,
  liveV3: null,
  liveOnline: false,
  liveSource: "",
  liveError: "",
  layoutMode: "adaptive",
  panX: 0,
  panY: 0,
  zoom: 1,
  zoomMode: "fit",
  lastFocusSig: "",
  dragging: false,
  suppressBgClick: false,
  dragSession: { active: false, moved: false, startX: 0, startY: 0, startPanX: 0, startPanY: 0 },
  overrides: normalizeOverrides(GRAPH_DATA.defaultOverrides),
  dirty: false,
  editorTab: "thresholds",
  activeMaskStage: "driving",
  showAllConditions: false,
  condDraft: {
    stage: "driving",
    field: "rawNeuralRiskProb",
    op: ">=",
    value: "0.85",
    actionType: "force_brake",
    paramText: "l2=0.8",
    note: "",
  },
};

const nodeById = Object.fromEntries(GRAPH_DATA.nodes.map(n => [n.id, n]));
const edgeById = Object.fromEntries(GRAPH_DATA.edges.map(e => [e.id, e]));
const toggleByKey = Object.fromEntries(GRAPH_DATA.toggles.map(t => [t.key, t]));
const stageMasksStatic = GRAPH_DATA.stageActionMasks || {};

const SVG_NS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== null) node.textContent = text;
  return node;
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;" }[c]));
}

function getApiUrl(path) {
  const rawBase = (document.getElementById("baseUrlInput").value || "").trim().replace(/\/+$/, "");
  if (IS_SAME_ORIGIN_API && (!rawBase || rawBase === window.location.origin)) {
    return path;
  }
  return (rawBase || "http://127.0.0.1:8766") + path;
}

function markDirty(isDirty) {
  state.dirty = Boolean(isDirty);
  const badge = document.getElementById("dirtyBadge");
  if (badge) badge.classList.toggle("visible", state.dirty);
}

let toastTimer = null;
function showToast(kind, text, persistMs = 6500) {
  const box = document.getElementById("actionToast");
  if (!box) return;
  box.className = `action-toast visible ${kind || "info"}`;
  box.textContent = text;
  if (toastTimer) clearTimeout(toastTimer);
  if (persistMs > 0) {
    toastTimer = setTimeout(() => {
      box.classList.remove("visible");
    }, persistMs);
  }
}

function renderHeaderStats() {
  const s = GRAPH_DATA.summary;
  const row = document.getElementById("statsRow");
  row.innerHTML = `
    <span class="pill"><strong>${s.skillCount}</strong> SF Skills</span>
    <span class="pill"><strong>${s.guardCount}</strong> GF Rules</span>
    ${s.stageMaskCount ? `<span class="pill"><strong>${s.stageMaskCount}</strong> K6 Masks</span>` : ""}
    <span class="pill"><strong>${s.loopEdgeCount || 0}</strong> ↺ LOOP</span>
    <span class="pill"><strong>${s.callEdgeCount || s.sfToSfEdgeCount}</strong> CALL / <strong>${s.returnEdgeCount || 0}</strong> RETURN</span>
    <span class="pill"><strong>${s.toggleCount}</strong> Toggles</span>
  `;
}

function nodeColors(n) {
  if (n.kind === "sf") {
    if (n.tier === "orchestrator") return { fill: "#1e1636", stroke: "#a78bfa", tag: "ORCHESTRATOR", accent: "#c4b5fd" };
    if (n.tier === "domain") return { fill: "#102438", stroke: "#38bdf8", tag: "DOMAIN SF", accent: "#7dd3fc" };
    return { fill: "#0f2924", stroke: "#34d399", tag: "ATOMIC SF", accent: "#6ee7b7" };
  }
  if (n.kind === "gf") {
    if (n.action === "emergency_stop") return { fill: "#2e1519", stroke: "#f87171", tag: "EMERGENCY STOP", accent: "#fca5a5" };
    if (n.action === "action_mask") return { fill: "#0d2b35", stroke: "#22d3ee", tag: `HARD MASK · ${n.stageCount || 9} STAGES`, accent: "#67e8f9" };
    return { fill: "#2e2412", stroke: "#fbbf24", tag: "FLAG · k3NeedsHotwire", accent: "#fde68a" };
  }
  return { fill: "#182132", stroke: "#64748b", tag: n.tier === "input" ? "V3.3 SENSORS" : "60 HZ HID", accent: "#cbd5e1" };
}

function cubicPt(p0, p1, p2, p3, t) {
  const mt = 1 - t;
  return mt * mt * mt * p0 + 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t * t * t * p3;
}

function getActiveFocusStack() {
  const sfSet = new Set(GRAPH_DATA.nodes.filter(n => n.kind === "sf").map(n => n.id));
  if (state.live && state.liveOnline) {
    const raw = Array.isArray(state.live.activeCallStack) ? state.live.activeCallStack.filter(id => sfSet.has(id)) : [];
    if (raw.length > 0) return raw;
    if (state.live.entrySkill && sfSet.has(state.live.entrySkill)) {
      if (state.live.entrySkill === "main_loop" && sfSet.has("steal_and_sell_car")) {
        return ["main_loop", "steal_and_sell_car"];
      }
      return [state.live.entrySkill];
    }
  }
  if (state.selectedNodeId && sfSet.has(state.selectedNodeId)) {
    const target = state.selectedNodeId;
    const root = HAS_MAIN_LOOP ? "main_loop" : "steal_and_sell_car";
    if (target === root) return [root];
    const callAdj = {};
    for (const e of GRAPH_DATA.edges) {
      if (e.type === "call") (callAdj[e.from] = callAdj[e.from] || []).push(e.to);
    }
    const q = [[root]];
    const seen = new Set([root]);
    while (q.length) {
      const path = q.shift();
      const cur = path[path.length - 1];
      if (cur === target) return path;
      for (const nxt of (callAdj[cur] || [])) {
        if (!seen.has(nxt)) {
          seen.add(nxt);
          q.push(path.concat(nxt));
        }
      }
    }
    return [root, target];
  }
  return HAS_MAIN_LOOP ? ["main_loop", "steal_and_sell_car"] : ["steal_and_sell_car"];
}

function buildResponsiveLegend(boxX, boxW) {
  const rawItems = [
    ["━━► CALL (yield* ctx.call)", "#38bdf8"],
    ["┈┈► RETURN ({reason})", "#34d399"],
    ["↺ LOOP (自循環+計數)", "#c084fc"],
    ["╍╍► GF K3 Feedback", "#fbbf24"],
    ["🛡️ GF 60Hz (K2–K6)", "#22d3ee"],
  ];
  const perRow = boxW >= 980 ? 5 : (boxW >= 560 ? 3 : 2);
  const rows = splitBalancedRows(rawItems, perRow);
  const rowH = 20;
  const h = 12 + rows.length * rowH;
  const items = [];
  rows.forEach((rItems, rIdx) => {
    const colW = (boxW - 28) / rItems.length;
    rItems.forEach(([txt, col], cIdx) => {
      items.push({
        x: Math.round(boxX + 16 + cIdx * colW),
        y: 10 + 18 + rIdx * rowH,
        text: txt,
        color: col,
      });
    });
  });
  return { x: boxX, y: 10, w: boxW, h, items };
}

function computeResponsiveLayout(rawContainerW, rawContainerH, mode) {
  const containerW = Math.max(380, Math.round(rawContainerW || 1100));
  const containerH = Math.max(360, Math.round(rawContainerH || 760));

  // Strict zero-overlap geometry guarantees (never squish cards below min dimensions or compress gaps!)
  const H_GAP = 36;           // >= 28px horizontal clearance
  const V_GAP_ROW = 68;       // >= 56px vertical clearance between sub-rows
  const V_GAP_TIER = 108;     // spacious inter-tier corridor for CALL/RETURN curves & pills
  const CARD_MIN_W = 228;
  const CARD_MAX_W = 286;
  const CARD_H = 88;
  const IO_H = 78;
  const IDLE_H = 58;
  const OUTER_PAD = 24;
  const INNER_PAD = 20;

  const sfNodes = GRAPH_DATA.nodes.filter(n => n.kind === "sf");
  const sfById = Object.fromEntries(sfNodes.map(n => [n.id, n]));
  const gfNodes = GRAPH_DATA.nodes.filter(n => n.kind === "gf");

  // Reserve explicit outer routing gutters strictly outside ALL node bounding boxes
  const leftGutter = mode === "spine" ? 204 : 156;
  const rightGutter = mode === "spine" ? 204 : 188;

  const chromeW = (OUTER_PAD + INNER_PAD) * 2 + leftGutter + rightGutter;
  const maxCols = containerW >= 720 ? 4 : (containerW >= 500 ? 3 : 2);

  // Compute non-squishing required canvas width for the active mode (expands cleanly inside pan/zoom viewport!)
  let requiredW = chromeW + maxCols * CARD_MIN_W + (maxCols - 1) * H_GAP;
  if (mode === "spine") {
    const spineMinBlock = 268 + 256 + 252; // spineW + branchGap + branchW
    requiredW = Math.max(requiredW, chromeW + spineMinBlock);
  }
  const layoutW = Math.max(containerW, Math.ceil(requiredW));
  const boxX = OUTER_PAD;
  const boxW = layoutW - OUTER_PAD * 2;
  const nodesLeftBound = boxX + INNER_PAD + leftGutter;
  const nodesRightBound = boxX + boxW - INNER_PAD - rightGutter;
  const nodesRegionW = Math.max(CARD_MIN_W, nodesRightBound - nodesLeftBound);
  const nodesCenterX = (nodesLeftBound + nodesRightBound) / 2;

  for (const k of Object.keys(NODE_LAYOUT)) delete NODE_LAYOUT[k];

  const legendBox = buildResponsiveLegend(boxX, boxW);
  let curY = legendBox.y + legendBox.h + 24;

  // Top Sensor Bus: obs_input (generous 78px height so title & subtitle never touch)
  const ioW = clampNum(Math.round(nodesRegionW * 0.56), 280, 440);
  NODE_LAYOUT.obs_input = {
    x: Math.round(nodesCenterX - ioW / 2),
    y: curY,
    w: ioW,
    h: IO_H,
  };
  // Generous 68px gap above slot2Box so pipeline arrow + pill live cleanly outside Slot 2 title!
  curY += IO_H + 68;

  const slot2Y = curY;
  const tierHeaders = [];
  const spineConnectors = [];
  let idleShelfBox = null;
  const focusHiddenNodes = new Set();

  function placeCenteredRow(ids, y, cardH, minW, maxW, colGap, extraProps) {
    if (!ids.length) return y;
    const k = ids.length;
    const gap = Math.max(H_GAP, colGap);
    const rawW = Math.floor((nodesRegionW - gap * (k - 1)) / k);
    const w = clampNum(rawW, minW, maxW);
    const totalW = k * w + (k - 1) * gap;
    const startX = Math.round(nodesCenterX - totalW / 2);
    ids.forEach((id, idx) => {
      NODE_LAYOUT[id] = Object.assign({
        x: startX + idx * (w + gap),
        y,
        w,
        h: cardH,
      }, extraProps || {});
    });
    return y + cardH;
  }

  if (mode === "spine") {
    // Mode 2: 🧬 縱向脊柱 (Vertical Mission Spine + Wide Right Horizontal Atomic Branch Corridor)
    const branchGap = clampNum(Math.round(nodesRegionW * 0.30), 248, 300);
    const cardsAvail = Math.max(516, nodesRegionW - branchGap);
    const spineW = clampNum(Math.round(cardsAvail * 0.51), 264, 312);
    const branchW = clampNum(cardsAvail - spineW, 248, 296);
    const pairW = spineW + branchGap + branchW;
    const spineX = Math.round(nodesCenterX - pairW / 2);
    const branchX = spineX + spineW + branchGap;

    // Align obs_input neatly above spine center
    NODE_LAYOUT.obs_input.w = clampNum(spineW + 52, 290, 400);
    NODE_LAYOUT.obs_input.x = clampNum(
      Math.round(spineX + spineW / 2 - NODE_LAYOUT.obs_input.w / 2),
      nodesLeftBound,
      nodesRightBound - NODE_LAYOUT.obs_input.w
    );

    // Clear 34px Slot 2 title bar + 26px tier header margin -> ZERO overlap!
    curY = slot2Y + 58;
    tierHeaders.push({ x: spineX, y: curY, text: "🧬 MISSION SPINE (主任務縱向流水線)", color: "#c084fc" });
    tierHeaders.push({ x: branchX, y: curY, text: "⚡ ATOMIC CALLEES (右側水平分支)", color: "#34d399" });
    curY += 24;

    const spineStages = [];
    if (HAS_MAIN_LOOP && sfById.main_loop) {
      NODE_LAYOUT.main_loop = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: "spine" };
      spineStages.push("main_loop");
      curY += CARD_H + 98;
    }

    if (sfById.steal_and_sell_car) {
      NODE_LAYOUT.steal_and_sell_car = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: "spine" };
      spineStages.push("steal_and_sell_car");
      curY += CARD_H + 98;
    }

    // Stage 2: steal_car on spine + [qte_lockpick, k3_hotwire] stacked with >= 64px vertical gap
    const s2Top = curY;
    const s2SubGap = 68;
    if (sfById.qte_lockpick) {
      NODE_LAYOUT.qte_lockpick = { x: branchX, y: s2Top, w: branchW, h: CARD_H, zone: "branch" };
    }
    if (sfById.k3_hotwire) {
      NODE_LAYOUT.k3_hotwire = { x: branchX, y: s2Top + CARD_H + s2SubGap, w: branchW, h: CARD_H, zone: "branch" };
    }
    const s2BandH = (sfById.qte_lockpick && sfById.k3_hotwire) ? (CARD_H * 2 + s2SubGap) : CARD_H;
    if (sfById.steal_car) {
      NODE_LAYOUT.steal_car = {
        x: spineX,
        y: Math.round(s2Top + (s2BandH - CARD_H) / 2),
        w: spineW,
        h: CARD_H,
        zone: "spine",
      };
      spineStages.push("steal_car");
    }
    curY = s2Top + s2BandH + 76;

    // Stage 3b: set_paynspray_waypoint on spine + navigate_menu_atlas (if present) on right branch
    const s3bTop = curY;
    if (sfById.set_paynspray_waypoint) {
      NODE_LAYOUT.set_paynspray_waypoint = { x: spineX, y: s3bTop, w: spineW, h: CARD_H, zone: "spine" };
      spineStages.push("set_paynspray_waypoint");
    }
    if (sfById.navigate_menu_atlas) {
      NODE_LAYOUT.navigate_menu_atlas = { x: branchX, y: s3bTop, w: branchW, h: CARD_H, zone: "branch" };
    }
    curY = s3bTop + CARD_H + 76;

    // Stage 3: opt_a_toggle_shield on spine + switch_seat on right branch
    if (sfById.opt_a_toggle_shield) {
      NODE_LAYOUT.opt_a_toggle_shield = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: "spine" };
      spineStages.push("opt_a_toggle_shield");
    }
    if (sfById.switch_seat) {
      NODE_LAYOUT.switch_seat = { x: branchX, y: curY, w: branchW, h: CARD_H, zone: "branch" };
    }
    curY += CARD_H + 80;

    // Stage 4: sell_car_menu on spine + standalone opt_a_driving_shield on right branch
    if (sfById.sell_car_menu) {
      NODE_LAYOUT.sell_car_menu = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: "spine" };
      spineStages.push("sell_car_menu");
    }
    if (sfById.opt_a_driving_shield) {
      NODE_LAYOUT.opt_a_driving_shield = { x: branchX, y: curY, w: branchW, h: CARD_H, zone: "branch" };
    }
    curY += CARD_H;

    // Auxiliary / extra registered SFs (e.g. lock_and_approach_target, qte_mash_square, qte_prompt_guard, sysid_pack_*)
    const unplaced = sfNodes.filter(n => !NODE_LAYOUT[n.id]).map(n => n.id);
    if (unplaced.length) {
      curY += 72;
      tierHeaders.push({
        x: nodesLeftBound,
        y: curY - 14,
        text: `🧩 AUXILIARY & SYSID SKILLS (${unplaced.length})`,
        color: "#7dd3fc",
      });
      curY += 10;
      const auxCols = clampNum(Math.floor((nodesRegionW + H_GAP) / (CARD_MIN_W + H_GAP)), 2, 4);
      const auxRows = splitBalancedRows(unplaced, auxCols);
      auxRows.forEach((rowIds, rIdx) => {
        curY = placeCenteredRow(rowIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: "branch" });
        if (rIdx < auxRows.length - 1) curY += V_GAP_ROW;
      });
    }

    // Sequential stage guide connectors along spine column
    const directCallPairs = new Set(GRAPH_DATA.edges.filter(e => e.type === "call").map(e => `${e.from}->${e.to}`));
    for (let i = 0; i < spineStages.length - 1; i++) {
      const aId = spineStages[i], bId = spineStages[i + 1];
      if (!directCallPairs.has(`${aId}->${bId}`)) {
        const na = NODE_LAYOUT[aId], nb = NODE_LAYOUT[bId];
        if (na && nb) {
          spineConnectors.push({
            x: Math.round(na.x + na.w / 2),
            y1: na.y + na.h + 4,
            y2: nb.y - 5,
            label: "Stage ↓",
          });
        }
      }
    }
  } else if (mode === "focus") {
    // Mode 3: 🎯 聚焦執行中 (Focus Active Stack + Direct Callees + Compact Idle Shelf)
    const focusStack = getActiveFocusStack();
    const stackSet = new Set(focusStack);
    const leafId = focusStack[focusStack.length - 1];
    const callEdges = GRAPH_DATA.edges.filter(e => e.type === "call");

    let directCallees = callEdges
      .filter(e => e.from === leafId && !stackSet.has(e.to) && sfById[e.to])
      .map(e => e.to);
    if (!directCallees.length && focusStack.length >= 2) {
      const parentId = focusStack[focusStack.length - 2];
      directCallees = callEdges
        .filter(e => e.from === parentId && !stackSet.has(e.to) && sfById[e.to])
        .map(e => e.to);
    }
    const focusPref = [
      "steal_car",
      "set_paynspray_waypoint",
      "opt_a_toggle_shield",
      "sell_car_menu",
      "qte_lockpick",
      "k3_hotwire",
      "switch_seat",
      "lock_and_approach_target",
      "navigate_menu_atlas",
    ];
    const focusRank = Object.fromEntries(focusPref.map((id, i) => [id, i]));
    directCallees = Array.from(new Set(directCallees)).sort((a, b) => (focusRank[a] ?? 99) - (focusRank[b] ?? 99));
    const directSet = new Set(directCallees);
    const idleIds = sfNodes.map(n => n.id).filter(id => !stackSet.has(id) && !directSet.has(id));

    curY = slot2Y + 58;
    tierHeaders.push({
      x: nodesLeftBound,
      y: curY,
      text: `🎯 ACTIVE CALL STACK (${focusStack.join(" ──► ")})`,
      color: "#86efac",
    });
    curY += 22;

    const stackW = clampNum(Math.round(nodesRegionW * 0.54), 280, 390);
    focusStack.forEach((id, idx) => {
      NODE_LAYOUT[id] = {
        x: Math.round(nodesCenterX - stackW / 2),
        y: curY,
        w: stackW,
        h: CARD_H,
        zone: "focus_stack",
      };
      curY += CARD_H + (idx < focusStack.length - 1 ? 98 : 0);
    });

    if (directCallees.length) {
      curY += V_GAP_TIER;
      tierHeaders.push({
        x: nodesLeftBound,
        y: curY - 14,
        text: `⚡ DIRECT CALLEES · 直接子技能 (${directCallees.length})`,
        color: "#38bdf8",
      });
      curY += 10;
      const calleeRows = splitBalancedRows(directCallees, maxCols);
      calleeRows.forEach((rowIds, rIdx) => {
        curY = placeCenteredRow(rowIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: "focus_callee" });
        if (rIdx < calleeRows.length - 1) curY += V_GAP_ROW;
      });
    }

    if (idleIds.length) {
      curY += 68;
      const shelfTop = curY;
      const shelfCols = clampNum(Math.floor((nodesRegionW + H_GAP) / (212 + H_GAP)), 2, 4);
      const shelfRows = splitBalancedRows(idleIds, shelfCols);
      curY += 46;
      shelfRows.forEach((rowIds, rIdx) => {
        curY = placeCenteredRow(rowIds, curY, IDLE_H, 206, 256, H_GAP, { compact: true, zone: "idle_shelf" });
        if (rIdx < shelfRows.length - 1) curY += 62; // strictly >= 56px!
      });
      curY += 20;
      idleShelfBox = {
        x: nodesLeftBound - 14,
        y: shelfTop,
        w: nodesRegionW + 28,
        h: curY - shelfTop,
        count: idleIds.length,
      };
      idleIds.forEach(id => focusHiddenNodes.add(id));
    }
  } else {
    // Mode 1 (Default): 📐 自適應階層 (Non-overlapping 2–4 Column Balanced Hierarchy with Dedicated Gutters)
    curY = slot2Y + 58;

    if (HAS_MAIN_LOOP && sfById.main_loop) {
      tierHeaders.push({ x: nodesLeftBound, y: curY, text: "TIER 0 · OUTER LOOP", color: "#c084fc" });
      curY += 20;
      curY = placeCenteredRow(["main_loop"], curY, CARD_H, 260, 360, H_GAP, { zone: "tier0" });
      curY += V_GAP_TIER;
    }

    const orchIds = sfNodes.filter(n => n.tier === "orchestrator" && n.id !== "main_loop").map(n => n.id);
    if (orchIds.length) {
      tierHeaders.push({ x: nodesLeftBound, y: curY - 14, text: "TIER 1 · ORCHESTRATOR", color: "#a78bfa" });
      curY += 10;
      const oRows = splitBalancedRows(orchIds, maxCols);
      oRows.forEach((rIds, rIdx) => {
        curY = placeCenteredRow(rIds, curY, CARD_H, 260, 360, H_GAP, { zone: "tier1" });
        if (rIdx < oRows.length - 1) curY += V_GAP_ROW;
      });
      curY += V_GAP_TIER;
    }

    const domainOrderPref = ["steal_car", "set_paynspray_waypoint", "opt_a_toggle_shield", "opt_a_driving_shield"];
    const domainRank = Object.fromEntries(domainOrderPref.map((id, i) => [id, i]));
    const domainIds = sfNodes
      .filter(n => n.tier === "domain")
      .map(n => n.id)
      .sort((a, b) => (domainRank[a] ?? 99) - (domainRank[b] ?? 99));
    if (domainIds.length) {
      tierHeaders.push({ x: nodesLeftBound, y: curY - 14, text: "TIER 2 · DOMAIN SKILLS", color: "#38bdf8" });
      curY += 10;
      const dRows = splitBalancedRows(domainIds, maxCols);
      dRows.forEach((rIds, rIdx) => {
        curY = placeCenteredRow(rIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: "tier2" });
        if (rIdx < dRows.length - 1) curY += V_GAP_ROW;
      });
      curY += V_GAP_TIER;
    }

    // Align direct callees of Domain SFs on Row 1 of Tier 3 to minimize crossings!
    const atomicOrderPref = [
      "qte_lockpick",
      "k3_hotwire",
      "navigate_menu_atlas",
      "switch_seat",
      "set_paynspray_waypoint",
      "sell_car_menu",
      "lock_and_approach_target",
      "qte_mash_square",
      "qte_prompt_guard",
      "sysid_pack_a_nearmiss_brake_swerve",
      "sysid_pack_b_scurve_accel",
      "sysid_pack_c_curb_parallel",
    ];
    const atomicRank = Object.fromEntries(atomicOrderPref.map((id, i) => [id, i]));
    const atomicIds = sfNodes
      .filter(n => n.tier === "atomic")
      .map(n => n.id)
      .sort((a, b) => (atomicRank[a] ?? 99) - (atomicRank[b] ?? 99));
    if (atomicIds.length) {
      tierHeaders.push({
        x: nodesLeftBound,
        y: curY - 14,
        text: `TIER 3 · ATOMIC / LEAF SKILLS (${maxCols} 欄平衡階層)`,
        color: "#34d399",
      });
      curY += 10;
      const aRows = splitBalancedRows(atomicIds, maxCols);
      aRows.forEach((rIds, rIdx) => {
        curY = placeCenteredRow(rIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: "tier3" });
        if (rIdx < aRows.length - 1) curY += V_GAP_ROW;
      });
    }
  }

  const slot2H = curY - slot2Y + 34;
  // Keep Slot 2 title cleanly left-anchored inside left half so obs_input -> main_loop pipeline arrow NEVER touches it!
  const slot2Title = `SLOT 2 · SKILL FSM (${sfNodes.length} SFs · 60 Hz · 0% GPU)`;
  const slot2Box = { x: boxX, y: slot2Y, w: boxW, h: slot2H, title: slot2Title };

  // 60 Hz Enforcement Bus (spacious 86px vertical gap between Slot 2 & Slot 1)
  const gfRuleIds = gfNodes.map(n => n.ruleId);
  const gfRangeTxt = gfRuleIds.length >= 2 ? `${gfRuleIds[0]}–${gfRuleIds[gfRuleIds.length - 1]}` : gfRuleIds.join(",");
  const busTop = slot2Y + slot2H;
  const busBot = busTop + 86;
  const busPillW = Math.min(540, boxW - 40);
  const busText = `🛡️ 60 Hz Enforcement Bus · ALL ${sfNodes.length} SF → checkStaticGuards (${gfRangeTxt})`;
  const bus = { x: Math.round(nodesCenterX), top: busTop, bot: busBot, pillW: busPillW, text: busText };

  // Slot 1 Guard FSM (K2–K6) — single sleek row at wide viewports, wrapped with >= 32px H-gap & >= 68px V-gap when narrower
  const slot1Y = busBot + 8;
  let gfY = slot1Y + 56;
  const gfMinW = 204;
  const gfGap = 32; // strictly >= 28px
  const gfCols = clampNum(Math.floor((nodesRegionW + gfGap) / (gfMinW + gfGap)), 2, 5);
  const gfRows = splitBalancedRows(gfNodes.map(n => n.id), gfCols);
  gfRows.forEach((rIds, rIdx) => {
    gfY = placeCenteredRow(rIds, gfY, CARD_H, gfMinW, CARD_MAX_W, gfGap, { zone: "gf" });
    if (rIdx < gfRows.length - 1) gfY += V_GAP_ROW;
  });
  const slot1H = gfY - slot1Y + 26;
  const slot1Title = `SLOT 1 · GUARD FSM (GF ${gfRangeTxt}) — Immutable static_guards.js + 9-Stage Hard Action Masks`;
  const slot1Box = { x: boxX, y: slot1Y, w: boxW, h: slot1H, title: slot1Title };

  // Bottom DualSense Output Bus (spacious 72px gap below Slot 1)
  const outY = slot1Y + slot1H + 72;
  NODE_LAYOUT.dualsense_output = {
    x: Math.round(nodesCenterX - ioW / 2),
    y: outY,
    w: ioW,
    h: IO_H,
  };
  const layoutH = outY + IO_H + 28;

  // Compute exact occupied horizontal bounds of placed nodes for gutter lane placement
  let minNodeX = nodesLeftBound, maxNodeRight = nodesRightBound;
  const placedVals = Object.values(NODE_LAYOUT);
  if (placedVals.length) {
    minNodeX = Math.min(...placedVals.map(p => p.x));
    maxNodeRight = Math.max(...placedVals.map(p => p.x + p.w));
  }

  CURRENT_LAYOUT = {
    mode,
    containerW,
    containerH,
    layoutW,
    layoutH,
    maxCols,
    nodesLeftBound: Math.min(nodesLeftBound, minNodeX),
    nodesRightBound: Math.max(nodesRightBound, maxNodeRight),
    nodes: NODE_LAYOUT,
    legendBox,
    slot2Box,
    slot1Box,
    bus,
    tierHeaders,
    spineConnectors,
    idleShelfBox,
    focusHiddenNodes,
  };
  updateLayoutMetaBadge();
  return CURRENT_LAYOUT;
}

function updateLayoutMetaBadge() {
  const badge = document.getElementById("layoutMetaBadge");
  if (!badge) return;
  const L = CURRENT_LAYOUT;
  const modeLabel = L.mode === "spine" ? "縱向脊柱 · 左右分支" : (L.mode === "focus" ? "聚焦呼叫堆疊" : `${L.maxCols} 欄平衡階層`);
  badge.textContent = `${modeLabel} · ${L.layoutW}×${L.layoutH}`;
}

function rectsOverlap(a, b, pad = 0) {
  return (a.x < b.x + b.w + pad) && (a.x + a.w + pad > b.x) &&
         (a.y < b.y + b.h + pad) && (a.y + a.h + pad > b.y);
}

function hasCloseRightNeighbor(nodeId) {
  const a = NODE_LAYOUT[nodeId];
  if (!a) return false;
  if (a.x + a.w + 132 > CURRENT_LAYOUT.layoutW) return true;
  for (const [otherId, b] of Object.entries(NODE_LAYOUT)) {
    if (otherId === nodeId) continue;
    const yOverlap = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) > -18;
    if (yOverlap && b.x >= a.x + a.w - 4 && (b.x - (a.x + a.w)) < 160) return true;
  }
  return false;
}

function hasNodeInVerticalBand(topY, botY, ignoreA, ignoreB) {
  if (botY <= topY + 6) return false;
  for (const [id, n] of Object.entries(NODE_LAYOUT)) {
    if (id === ignoreA || id === ignoreB) continue;
    if (n.y < botY - 4 && (n.y + n.h) > topY + 4) return true;
  }
  return false;
}

function findClearHorizontalCorridorY(preferredY, x1, x2, ignoreId, dir = 1) {
  const loX = Math.min(x1, x2) + 2;
  const hiX = Math.max(x1, x2) - 2;
  let y = preferredY;
  for (let iter = 0; iter < 12; iter++) {
    let blocker = null;
    for (const [id, n] of Object.entries(NODE_LAYOUT)) {
      if (id === ignoreId) continue;
      if (n.x < hiX && (n.x + n.w) > loX && y >= n.y - 6 && y <= n.y + n.h + 6) {
        blocker = n;
        break;
      }
    }
    if (!blocker) return y;
    y = dir >= 0 ? (blocker.y + blocker.h + 18) : (blocker.y - 18);
  }
  return y;
}

function hasHorizontalBlocker(nodeId, targetX) {
  const a = NODE_LAYOUT[nodeId];
  if (!a) return false;
  const minX = targetX < a.x ? targetX : (a.x + a.w);
  const maxX = targetX < a.x ? a.x : targetX;
  for (const [id, b] of Object.entries(NODE_LAYOUT)) {
    if (id === nodeId) continue;
    const yOv = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) > -6;
    if (yOv && b.x < maxX - 2 && (b.x + b.w) > minX + 2) return true;
  }
  return false;
}

function pointsToRoundedSvgPath(pts, radius = 12) {
  const clean = [];
  for (const p of pts) {
    if (!clean.length || Math.hypot(p.x - clean[clean.length - 1].x, p.y - clean[clean.length - 1].y) > 0.6) {
      clean.push({ x: Math.round(p.x * 10) / 10, y: Math.round(p.y * 10) / 10 });
    }
  }
  if (clean.length < 2) return "";
  let d = `M ${clean[0].x} ${clean[0].y}`;
  for (let i = 1; i < clean.length - 1; i++) {
    const prev = clean[i - 1], cur = clean[i], next = clean[i + 1];
    const v1x = cur.x - prev.x, v1y = cur.y - prev.y;
    const v2x = next.x - cur.x, v2y = next.y - cur.y;
    const len1 = Math.hypot(v1x, v1y), len2 = Math.hypot(v2x, v2y);
    if (len1 < 0.5 || len2 < 0.5) continue;
    const r = Math.min(radius, len1 * 0.42, len2 * 0.42);
    const ax = Math.round((cur.x - (v1x / len1) * r) * 10) / 10;
    const ay = Math.round((cur.y - (v1y / len1) * r) * 10) / 10;
    const bx = Math.round((cur.x + (v2x / len2) * r) * 10) / 10;
    const by = Math.round((cur.y + (v2y / len2) * r) * 10) / 10;
    d += ` L ${ax} ${ay} Q ${cur.x} ${cur.y}, ${bx} ${by}`;
  }
  const last = clean[clean.length - 1];
  d += ` L ${last.x} ${last.y}`;
  return d;
}

function compactEdgeLabel(edge) {
  if (edge.type === "loop") {
    return edge.shortLabel || edge.label || "↺ LOOP";
  }
  if (edge.type === "pipeline") {
    return "60Hz obs + mlAct + cv";
  }
  if (edge.type === "gf_to_sf") {
    return "⚡ k3NeedsHotwire";
  }
  const raw = String(edge.label || "");
  if (edge.type === "return") {
    const inner = raw.replace(/^↩\s*/, "").replace(/^\{|\}$/g, "").trim();
    const parts = inner.split("|").map(s => s.trim()).filter(Boolean);
    const compact = parts.length > 1 ? `${parts[0]} | ${parts[1]}` : (parts[0] || "done");
    const clipped = compact.length > 22 ? compact.slice(0, 20) + "…" : compact;
    return `↩ {${clipped}}`;
  }
  if (raw.length > 22) return raw.slice(0, 20) + "…";
  return raw;
}

function buildObstacleList(L) {
  const obs = [];
  // 1. All placed node cards (+6px clearance margin)
  for (const [id, n] of Object.entries(NODE_LAYOUT)) {
    obs.push({ kind: "node", id, x: n.x - 6, y: n.y - 6, w: n.w + 12, h: n.h + 12 });
  }
  // 2. Legend box, Slot 2 & Slot 1 titles, Tier headers, Bus pill, Idle shelf header
  obs.push({ kind: "hdr", x: L.legendBox.x, y: L.legendBox.y, w: L.legendBox.w, h: L.legendBox.h + 4 });
  obs.push({ kind: "hdr", x: L.slot2Box.x + 10, y: L.slot2Box.y + 6, w: Math.min(L.slot2Box.w - 20, L.slot2Box.title.length * 8.4 + 24), h: 28 });
  obs.push({ kind: "hdr", x: L.slot1Box.x + 10, y: L.slot1Box.y + 6, w: Math.min(L.slot1Box.w - 20, L.slot1Box.title.length * 8.4 + 24), h: 28 });
  obs.push({ kind: "hdr", x: L.bus.x - L.bus.pillW / 2 - 4, y: L.bus.top + 22, w: L.bus.pillW + 8, h: 36 });
  for (const th of L.tierHeaders) {
    obs.push({ kind: "hdr", x: th.x - 4, y: th.y - 14, w: Math.max(180, th.text.length * 8.2), h: 20 });
  }
  if (L.idleShelfBox) {
    obs.push({ kind: "hdr", x: L.idleShelfBox.x + 8, y: L.idleShelfBox.y + 6, w: Math.min(L.idleShelfBox.w - 16, 420), h: 24 });
  }
  return obs;
}

function findNonOverlappingPillRect(desiredCx, desiredCy, pw, ph, obstacles, L, maxRadius = 150) {
  const minCx = L.slot2Box.x + pw / 2 + 10;
  const maxCx = Math.max(minCx, L.slot2Box.x + L.slot2Box.w - pw / 2 - 10);
  const minCy = ph / 2 + 12;
  const maxCy = Math.max(minCy, L.layoutH - ph / 2 - 12);
  const baseCx = clampNum(desiredCx, minCx, maxCx);
  const baseCy = clampNum(desiredCy, minCy, maxCy);

  // Deterministic concentric offset candidates sorted by distance from anchor
  const dySteps = [0, -14, 14, -26, 26, -38, 38, -52, 52];
  const dxSteps = [0, -28, 28, -56, 56, -88, 88, -120, 120, -150, 150];
  const candidates = [];
  for (const dy of dySteps) {
    for (const dx of dxSteps) {
      const dist = Math.hypot(dx, dy * 1.25);
      if (dist <= maxRadius) candidates.push({ dx, dy, dist });
    }
  }
  candidates.sort((a, b) => a.dist - b.dist);

  for (const c of candidates) {
    const cx = clampNum(baseCx + c.dx, minCx, maxCx);
    const cy = clampNum(baseCy + c.dy, minCy, maxCy);
    const box = { x: cx - pw / 2, y: cy - ph / 2, w: pw, h: ph };
    let hit = false;
    for (const ob of obstacles) {
      if (rectsOverlap(box, ob, 0)) { hit = true; break; }
    }
    if (!hit) {
      return { cx, cy, x: box.x, y: box.y, w: pw, h: ph };
    }
  }
  return null;
}

function buildAllEdgeGeometries(L) {
  const visibleEdges = [];
  for (const edge of GRAPH_DATA.edges) {
    if (edge.type === "sf_to_gf") continue;
    const a = NODE_LAYOUT[edge.from], b = NODE_LAYOUT[edge.to];
    if (!a || !b) continue;
    if (L.mode === "focus" && L.focusHiddenNodes.size) {
      const aIdle = L.focusHiddenNodes.has(edge.from);
      const bIdle = L.focusHiddenNodes.has(edge.to);
      const isSel = state.selectedNodeId === edge.from || state.selectedNodeId === edge.to || state.selectedEdgeId === edge.id;
      if ((aIdle || bIdle) && !isSel && (edge.type === "call" || edge.type === "return" || edge.type === "loop" || edge.type === "gf_to_sf")) {
        continue;
      }
    }
    visibleEdges.push(edge);
  }

  // Classify every call pair into: horizontal_right | vertical_direct | left_gutter | right_gutter
  const callEdges = visibleEdges.filter(e => e.type === "call" || e.type === "sf_to_sf");
  const pairInfo = new Map();
  const leftGutterPairs = [];
  const rightGutterPairs = [];
  const directDownByCaller = {};
  const directDownByCallee = {};
  const rightBranchByCaller = {};

  const centerX = (L.nodesLeftBound + L.nodesRightBound) / 2;

  for (const ce of callEdges) {
    const a = NODE_LAYOUT[ce.from], b = NODE_LAYOUT[ce.to];
    const key = `${ce.from}->${ce.to}`;

    // 1. Horizontal right branch in spine mode when clean corridor exists between a and b
    const isRightBranch = (L.mode === "spine")
      && (b.x >= a.x + a.w + 48)
      && (Math.abs((b.y + b.h / 2) - (a.y + a.h / 2)) <= 160);
    if (isRightBranch) {
      pairInfo.set(key, { kind: "horizontal_right", caller: ce.from, callee: ce.to });
      (rightBranchByCaller[ce.from] = rightBranchByCaller[ce.from] || []).push(ce.to);
      continue;
    }

    // 2. Direct downward adjacent row (ZERO nodes anywhere in vertical band between a.bottom and b.top!)
    const isDirectDown = (b.y >= a.y + a.h + 44) && !hasNodeInVerticalBand(a.y + a.h, b.y, ce.from, ce.to);
    if (isDirectDown) {
      pairInfo.set(key, { kind: "vertical_direct", caller: ce.from, callee: ce.to });
      (directDownByCaller[ce.from] = directDownByCaller[ce.from] || []).push(ce.to);
      (directDownByCallee[ce.to] = directDownByCallee[ce.to] || []).push(ce.from);
      continue;
    }

    // 3. Skip-layer / upward / cross-column edge -> route cleanly through outer Left or Right Gutter!
    let side = "left";
    if (L.mode === "spine") {
      side = (b.zone === "spine" && a.zone === "spine") ? "left" : "right";
    } else {
      const bx = b.x + b.w / 2;
      side = bx <= centerX ? "left" : "right";
    }
    const info = { kind: side === "left" ? "left_gutter" : "right_gutter", caller: ce.from, callee: ce.to, side };
    pairInfo.set(key, info);
    if (side === "left") leftGutterPairs.push(info);
    else rightGutterPairs.push(info);
  }

  // Sort ports left-to-right to minimize crossing inside vertical corridors
  for (const list of Object.values(directDownByCaller)) {
    list.sort((u, v) => (NODE_LAYOUT[u].x + NODE_LAYOUT[u].w / 2) - (NODE_LAYOUT[v].x + NODE_LAYOUT[v].w / 2));
  }
  for (const list of Object.values(directDownByCallee)) {
    list.sort((u, v) => (NODE_LAYOUT[u].x + NODE_LAYOUT[u].w / 2) - (NODE_LAYOUT[v].x + NODE_LAYOUT[v].w / 2));
  }
  for (const list of Object.values(rightBranchByCaller)) {
    list.sort((u, v) => NODE_LAYOUT[u].y - NODE_LAYOUT[v].y);
  }
  // Sort gutter lanes by target Y so nested rails stay concentric (innermost = closest vertically)
  leftGutterPairs.sort((u, v) => Math.abs(NODE_LAYOUT[u.callee].y - NODE_LAYOUT[u.caller].y) - Math.abs(NODE_LAYOUT[v.callee].y - NODE_LAYOUT[v.caller].y));
  rightGutterPairs.sort((u, v) => Math.abs(NODE_LAYOUT[u.callee].y - NODE_LAYOUT[u.caller].y) - Math.abs(NODE_LAYOUT[v.callee].y - NODE_LAYOUT[v.caller].y));
  leftGutterPairs.forEach((p, idx) => { p.laneIdx = idx; });
  rightGutterPairs.forEach((p, idx) => { p.laneIdx = idx; });

  // Track which nodes have right-gutter departures so loop arcs use top-right crown instead of colliding with right departures
  const hasRightDepart = new Set(rightGutterPairs.map(p => p.caller));
  // Build exact geometric path + preferred pill anchor for every visible edge
  const gfFeedbackEdges = visibleEdges.filter(e => e.type === "gf_to_sf");
  const gfAllIds = GRAPH_DATA.nodes.filter(n => n.kind === "gf").map(n => n.id);
  const edgeResults = [];

  for (const edge of visibleEdges) {
    const a = NODE_LAYOUT[edge.from], b = NODE_LAYOUT[edge.to];
    const ax = a.x + a.w / 2, ayBot = a.y + a.h;
    const bx = b.x + b.w / 2, byTop = b.y, byBot = b.y + b.h;
    let d = "", pts = null, lx = null, ly = null, showPill = true, priority = 3;

    if (edge.type === "pipeline") {
      d = `M ${ax} ${ayBot} L ${bx} ${byTop}`;
      pts = [{ x: ax, y: ayBot }, { x: bx, y: byTop }];
      // Anchor strictly above slot2Box top border so pill NEVER touches SLOT 2 title!
      lx = ax + 96;
      ly = Math.round((ayBot + L.slot2Box.y) / 2);
      priority = 2;
    } else if (edge.type === "loop") {
      priority = 1;
      if (hasCloseRightNeighbor(edge.from) || hasRightDepart.has(edge.from)) {
        // Top-right crown arc strictly inside the vertical corridor above this card
        const sx = a.x + a.w - 22, sy = a.y;
        const tx = a.x + a.w - Math.min(72, Math.round(a.w * 0.34)), ty = a.y;
        d = `M ${sx} ${sy} C ${sx + 16} ${sy - 30}, ${tx - 16} ${ty - 30}, ${tx} ${ty}`;
        lx = (sx + tx) / 2;
        ly = a.y - 34;
      } else {
        // Right-side self-loop arc inside right gutter
        const sx = a.x + a.w, sy = a.y + Math.round(a.h * 0.30);
        const tx = a.x + a.w, ty = a.y + Math.round(a.h * 0.72);
        const bulge = 34;
        d = `M ${sx} ${sy} C ${sx + bulge} ${sy - 14}, ${sx + bulge} ${ty + 14}, ${tx} ${ty}`;
        lx = sx + bulge + 56;
        ly = Math.round(a.y + a.h * 0.50);
      }
    } else if (edge.type === "call" || edge.type === "sf_to_sf" || edge.type === "return") {
      const isRet = edge.type === "return";
      const callerId = isRet ? edge.to : edge.from;
      const calleeId = isRet ? edge.from : edge.to;
      const info = pairInfo.get(`${callerId}->${calleeId}`);
      if (!info) continue;
      const ca = NODE_LAYOUT[callerId], cb = NODE_LAYOUT[calleeId];

      if (info.kind === "horizontal_right") {
        const sibs = rightBranchByCaller[callerId] || [calleeId];
        const sIdx = Math.max(0, sibs.indexOf(calleeId)), sCnt = Math.max(1, sibs.length);
        const shift = sCnt > 1 ? (sIdx - (sCnt - 1) / 2) * 20 : 0;
        const callSy = Math.round(ca.y + ca.h * 0.34 + shift);
        const callTy = Math.round(cb.y + cb.h * 0.32);
        const retSy = Math.round(cb.y + cb.h * 0.70);
        const retTy = Math.round(ca.y + ca.h * 0.70 + shift);
        const spanX = Math.max(80, cb.x - (ca.x + ca.w));
        if (!isRet) {
          const sx = ca.x + ca.w, tx = cb.x;
          const c1x = sx + spanX * 0.44, c1y = callSy - 6;
          const c2x = tx - spanX * 0.44, c2y = callTy - 6;
          d = `M ${sx} ${callSy} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${tx} ${callTy}`;
          lx = cubicPt(sx, c1x, c2x, tx, 0.48);
          ly = cubicPt(callSy, c1y, c2y, callTy, 0.48) - 14;
          priority = 2;
        } else {
          const sx = cb.x, tx = ca.x + ca.w;
          const c1x = sx - spanX * 0.44, c1y = retSy + 6;
          const c2x = tx + spanX * 0.44, c2y = retTy + 6;
          d = `M ${sx} ${retSy} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${tx} ${retTy}`;
          lx = cubicPt(sx, c1x, c2x, tx, 0.52);
          ly = cubicPt(retSy, c1y, c2y, retTy, 0.52) + 15;
          priority = 3;
        }
      } else if (info.kind === "vertical_direct") {
        const outList = directDownByCaller[callerId] || [calleeId];
        const outIdx = Math.max(0, outList.indexOf(calleeId)), outCnt = Math.max(1, outList.length);
        const outSpan = Math.min(ca.w - 56, (outCnt - 1) * 52);
        const outOff = outCnt === 1 ? 0 : (-outSpan / 2 + (outIdx / (outCnt - 1)) * outSpan);

        const inList = directDownByCallee[calleeId] || [callerId];
        const inIdx = Math.max(0, inList.indexOf(callerId)), inCnt = Math.max(1, inList.length);
        const inSpan = Math.min(cb.w - 56, (inCnt - 1) * 46);
        const inOff = inCnt === 1 ? 0 : (-inSpan / 2 + (inIdx / (inCnt - 1)) * inSpan);

        const baseSx = Math.round(ca.x + ca.w / 2 + outOff);
        const baseTx = Math.round(cb.x + cb.w / 2 + inOff);
        const y0 = ca.y + ca.h, y1 = cb.y;
        const spanY = Math.max(56, y1 - y0);

        if (!isRet) {
          const sx = baseSx - 10, tx = baseTx - 10;
          const c1x = sx, c1y = y0 + spanY * 0.42;
          const c2x = tx, c2y = y1 - spanY * 0.42;
          d = `M ${sx} ${y0} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${tx} ${y1}`;
          // Upper corridor band for CALL pill (cleanly separated from RETURN pill in lower band!)
          lx = cubicPt(sx, c1x, c2x, tx, 0.30) - (Math.abs(sx - tx) < 30 ? 78 : 0);
          ly = y0 + Math.round(spanY * 0.28);
          priority = 2;
        } else {
          const sx = baseTx + 10, tx = baseSx + 10;
          const bow = Math.abs(sx - tx) < 30 ? 22 : 10;
          const c1x = sx + bow, c1y = y1 - spanY * 0.42;
          const c2x = tx + bow, c2y = y0 + spanY * 0.42;
          d = `M ${sx} ${y1} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${tx} ${y0}`;
          // Lower corridor band for RETURN pill
          lx = cubicPt(sx, c1x, c2x, tx, 0.30) + (Math.abs(sx - tx) < 30 ? 84 : 0);
          ly = y0 + Math.round(spanY * 0.66);
          priority = 3;
        }
      } else {
        // Orthogonal rounded gutter lane (100% outside EVERY node bounding box!)
        const isLeft = info.side === "left";
        const laneStep = 14;
        const baseLaneX = isLeft
          ? Math.max(L.slot2Box.x + 14, L.nodesLeftBound - 24 - info.laneIdx * laneStep)
          : Math.min(L.slot2Box.x + L.slot2Box.w - 14, L.nodesRightBound + 24 + info.laneIdx * laneStep);
        const railX = isRet ? (isLeft ? Math.max(L.slot2Box.x + 8, baseLaneX - 5) : Math.min(L.slot2Box.x + L.slot2Box.w - 8, baseLaneX + 5)) : baseLaneX;

        const callerBlocked = hasHorizontalBlocker(callerId, railX);
        const calleeBlocked = hasHorizontalBlocker(calleeId, railX);
        const portShift = (info.laneIdx % 4) * 10;

        let pathPts = [];
        // Departure segment (caller -> railX)
        if (!callerBlocked) {
          const depX = isLeft ? ca.x : (ca.x + ca.w);
          const depY = Math.round(ca.y + 22 + portShift + (isRet ? 6 : 0));
          pathPts.push({ x: depX, y: depY }, { x: railX, y: depY });
        } else {
          const escX = Math.round(ca.x + ca.w * (isLeft ? 0.28 : 0.72) + (isRet ? 6 : -6));
          const escY = Math.round(ca.y + ca.h + 16 + (info.laneIdx % 3) * 8 + (isRet ? 4 : 0));
          pathPts.push({ x: escX, y: ca.y + ca.h }, { x: escX, y: escY }, { x: railX, y: escY });
        }

        // Arrival segment (railX -> callee)
        if (!calleeBlocked) {
          const arrX = isLeft ? cb.x : (cb.x + cb.w);
          const arrY = Math.round(cb.y + (isRet ? 58 : 28) + (info.laneIdx % 2) * 8);
          pathPts.push({ x: railX, y: arrY }, { x: arrX, y: arrY });
        } else {
          const entX = Math.round(cb.x + cb.w * (isLeft ? 0.28 : 0.72) + (isRet ? 6 : -6));
          const entY = Math.round(cb.y - 18 - (info.laneIdx % 3) * 8 - (isRet ? 4 : 0));
          pathPts.push({ x: railX, y: entY }, { x: entX, y: entY }, { x: entX, y: cb.y });
        }

        if (isRet) pathPts.reverse();
        pts = pathPts;
        d = pointsToRoundedSvgPath(pathPts, 10);

        // Place compact pill near callee arrival corridor for CALL (or on selected/active RETURN)
        const isHighlighted = (state.selectedEdgeId === edge.id || state.selectedNodeId === edge.from || state.selectedNodeId === edge.to);
        if (!isRet) {
          const targetEnd = pathPts[pathPts.length - 1];
          lx = isLeft ? (railX + 54) : (railX - 54);
          ly = targetEnd.y - 16;
          priority = 4;
        } else {
          showPill = isHighlighted;
          const midPt = pathPts[Math.floor(pathPts.length / 2)];
          lx = isLeft ? (railX + 56) : (railX - 56);
          ly = midPt.y;
          priority = 5;
        }
      }
    } else if (edge.type === "gf_to_sf") {
      // Route ALL gf_k3 feedback edges cleanly via outermost Right Feedback Gutter (0 card crossings!)
      const fbIdx = Math.max(0, gfFeedbackEdges.indexOf(edge));
      const fbBaseX = Math.min(L.slot2Box.x + L.slot2Box.w - 14, L.nodesRightBound + 92 + fbIdx * 13);
      const depX = Math.round(a.x + a.w * 0.5 + (fbIdx - 2) * 8);
      const depCorrY = L.slot1Box.y + 40; // safely below SLOT 1 title (y+26) and above GF cards (y+56)!
      const calleeBlocked = hasHorizontalBlocker(edge.to, fbBaseX);
      let pathPts = [
        { x: depX, y: a.y },
        { x: depX, y: depCorrY },
        { x: fbBaseX, y: depCorrY },
      ];
      if (!calleeBlocked) {
        const arrY = Math.round(b.y + b.h * 0.54 + (fbIdx % 2) * 8);
        pathPts.push({ x: fbBaseX, y: arrY }, { x: b.x + b.w, y: arrY });
      } else {
        const entX = Math.round(b.x + b.w * 0.72);
        const entY = findClearHorizontalCorridorY(
          Math.round(b.y + b.h + 16 + (fbIdx % 3) * 8),
          entX,
          fbBaseX,
          edge.to,
          1
        );
        pathPts.push({ x: fbBaseX, y: entY }, { x: entX, y: entY }, { x: entX, y: b.y + b.h });
      }
      pts = pathPts;
      d = pointsToRoundedSvgPath(pathPts, 10);
      // Display single clean badge for k3NeedsHotwire on the primary k3_hotwire edge (others keep tooltip!)
      showPill = (edge.to === "k3_hotwire");
      lx = fbBaseX - 58;
      ly = Math.round((L.bus.top + L.bus.bot) / 2);
      priority = 2;
    } else if (edge.type === "gf_to_output") {
      const gIdx = Math.max(0, gfAllIds.indexOf(edge.from)), gCnt = Math.max(1, gfAllIds.length);
      const portSpan = Math.min(b.w - 64, (gCnt - 1) * 52);
      const tx = Math.round(bx + (gCnt === 1 ? 0 : (-portSpan / 2 + (gIdx / (gCnt - 1)) * portSpan)));
      const blocked = hasNodeInVerticalBand(ayBot, byTop, edge.from, edge.to);
      if (!blocked) {
        const spanY = Math.max(36, byTop - ayBot);
        d = `M ${ax} ${ayBot} C ${ax} ${ayBot + spanY * 0.5}, ${tx} ${byTop - spanY * 0.5}, ${tx} ${byTop}`;
      } else {
        // Wrapped GF Row 0 -> DualSense Output: route around Row 1 through Slot 1 outer gutter!
        const isLeft = ax <= centerX;
        const gLane = isLeft
          ? Math.max(L.slot1Box.x + 16, L.nodesLeftBound - 24 - gIdx * 12)
          : Math.min(L.slot1Box.x + L.slot1Box.w - 16, L.nodesRightBound + 24 + gIdx * 12);
        const corrY1 = ayBot + 22 + (gIdx % 3) * 8;
        const corrY2 = L.slot1Box.y + L.slot1Box.h + 24 + (gIdx % 3) * 8;
        pts = [
          { x: ax, y: ayBot },
          { x: ax, y: corrY1 },
          { x: gLane, y: corrY1 },
          { x: gLane, y: corrY2 },
          { x: tx, y: corrY2 },
          { x: tx, y: byTop },
        ];
        d = pointsToRoundedSvgPath(pts, 10);
      }
      showPill = false;
    }

    if (d) {
      edgeResults.push({ edge, d, pts, lx, ly, showPill, priority });
    }
  }

  // Deterministic AABB Collision-Free Pill Solver (0 pill-node & 0 pill-pill intersections guaranteed!)
  const obstacles = buildObstacleList(L);
  const pillOrder = edgeResults
    .filter(r => r.showPill && r.lx !== null && r.ly !== null)
    .sort((u, v) => u.priority - v.priority);

  for (const r of pillOrder) {
    const txt = compactEdgeLabel(r.edge);
    const charW = r.edge.type === "loop" ? 7.8 : 6.9;
    const maxW = r.edge.type === "return" ? 210 : (r.edge.type === "loop" ? 196 : 196);
    const pw = Math.min(maxW, Math.max(76, Math.ceil(txt.length * charW + 18)));
    const ph = 20;
    const placed = findNonOverlappingPillRect(r.lx, r.ly, pw, ph, obstacles, L, 150);
    if (placed) {
      r.pill = { cx: placed.cx, cy: placed.cy, w: pw, h: ph, text: txt };
      obstacles.push({ kind: "pill", id: r.edge.id, x: placed.x - 4, y: placed.y - 4, w: pw + 8, h: ph + 8 });
    } else {
      r.pill = null;
    }
  }

  return edgeResults;
}

function applyViewportTransform() {
  const vp = document.getElementById("cgViewport");
  if (vp) {
    vp.setAttribute("transform", `translate(${state.panX.toFixed(1)}, ${state.panY.toFixed(1)}) scale(${state.zoom.toFixed(4)})`);
  }
}

function renderSVG() {
  const svg = document.getElementById("callGraphSvg");
  if (!svg) return;
  const stage = document.getElementById("svgStage");
  const rect = stage ? stage.getBoundingClientRect() : { width: 1120, height: 780 };
  const cw = rect.width >= 120 ? rect.width : 1120;
  const ch = rect.height >= 120 ? rect.height : 780;
  const L = computeResponsiveLayout(cw, ch, state.layoutMode);

  svg.innerHTML = "";

  const defs = el("defs");
  const markers = [
    ["arrow-call", "#38bdf8"],
    ["arrow-ret", "#34d399"],
    ["arrow-loop", "#c084fc"],
    ["arrow-pipe", "#94a3b8"],
    ["arrow-fb", "#fbbf24"],
    ["arrow-stop", "#f87171"],
    ["arrow-pass", "#34d399"],
    ["arrow-mask", "#22d3ee"],
    ["arrow-live", "#22c55e"],
  ];
  for (const [id, color] of markers) {
    const m = el("marker", {
      id, viewBox: "0 0 10 10", refX: "8.5", refY: "5",
      markerWidth: "7.5", markerHeight: "7.5", orient: "auto-start-reverse",
    });
    m.appendChild(el("path", { d: "M 0 1.2 L 9 5 L 0 8.8 z", fill: color }));
    defs.appendChild(m);
  }
  svg.appendChild(defs);

  const viewportG = el("g", {
    id: "cgViewport",
    transform: `translate(${state.panX.toFixed(1)}, ${state.panY.toFixed(1)}) scale(${state.zoom.toFixed(4)})`,
  });

  const containersG = el("g", { id: "layer-containers" });

  // Responsive SVG Header Control-Flow Legend Banner
  const hdrLegG = el("g", { id: "svg-header-legend" });
  hdrLegG.appendChild(el("rect", {
    x: L.legendBox.x, y: L.legendBox.y, width: L.legendBox.w, height: L.legendBox.h, rx: 9,
    fill: "rgba(15, 23, 42, 0.92)", stroke: "#2b3b5a", "stroke-width": 1.3,
  }));
  for (const item of L.legendBox.items) {
    hdrLegG.appendChild(el("text", {
      x: item.x, y: item.y, fill: item.color, "font-size": "11.8", "font-weight": "700", "font-family": "var(--mono)",
    }, item.text));
  }
  containersG.appendChild(hdrLegG);

  // Slot 2 Container
  containersG.appendChild(el("rect", {
    x: L.slot2Box.x, y: L.slot2Box.y, width: L.slot2Box.w, height: L.slot2Box.h, rx: 16,
    fill: "rgba(17, 24, 39, 0.52)", stroke: "#2b3b5a", "stroke-width": 1.5, "stroke-dasharray": "7 5",
  }));
  containersG.appendChild(el("text", {
    x: L.slot2Box.x + 18, y: L.slot2Box.y + 25, fill: "#7dd3fc", "font-size": "13", "font-weight": "700", "font-family": "var(--mono)",
  }, L.slot2Box.title));

  for (const sc of L.spineConnectors) {
    containersG.appendChild(el("path", {
      d: `M ${sc.x} ${sc.y1} L ${sc.x} ${sc.y2}`,
      stroke: "#6366f1", "stroke-width": 1.8, "stroke-dasharray": "4 4",
      "marker-end": "url(#arrow-pipe)", opacity: "0.62",
    }));
  }

  if (L.idleShelfBox) {
    containersG.appendChild(el("rect", {
      x: L.idleShelfBox.x, y: L.idleShelfBox.y, width: L.idleShelfBox.w, height: L.idleShelfBox.h, rx: 12,
      fill: "rgba(9, 13, 22, 0.62)", stroke: "#334155", "stroke-width": 1.2, "stroke-dasharray": "5 4",
    }));
    containersG.appendChild(el("text", {
      x: L.idleShelfBox.x + 14, y: L.idleShelfBox.y + 20, fill: "#94a3b8",
      "font-size": "11", "font-weight": "700", "font-family": "var(--mono)",
    }, `📦 待命技能架 · IDLE SFs (${L.idleShelfBox.count}) — 點擊任一節點展開檢視 / 編輯`));
  }

  // 60 Hz Enforcement Bus
  const busG = el("g", { class: "svg-edge-group", "data-edge-bus": "sf_to_gf" });
  busG.appendChild(el("path", {
    d: `M ${L.bus.x} ${L.bus.top} L ${L.bus.x} ${L.bus.bot}`,
    stroke: "#94a3b8", "stroke-width": 2.8, "marker-end": "url(#arrow-pipe)",
    class: "svg-edge-path",
  }));
  busG.appendChild(el("path", { d: `M ${L.bus.x} ${L.bus.top} L ${L.bus.x} ${L.bus.bot}`, class: "svg-edge-hit" }));
  busG.appendChild(el("rect", {
    x: L.bus.x - L.bus.pillW / 2, y: L.bus.top + 27, width: L.bus.pillW, height: 28, rx: 14,
    fill: "#111827", stroke: "#475569", "stroke-width": 1.4,
  }));
  busG.appendChild(el("text", {
    x: L.bus.x, y: L.bus.top + 45, "text-anchor": "middle", fill: "#e2e8f0",
    "font-size": "11.6", "font-family": "var(--mono)", "font-weight": "700",
  }, L.bus.text));
  busG.addEventListener("click", (ev) => {
    ev.stopPropagation();
    selectEdge("__sf_to_gf_bus__");
  });
  containersG.appendChild(busG);

  // Slot 1 Container
  containersG.appendChild(el("rect", {
    x: L.slot1Box.x, y: L.slot1Box.y, width: L.slot1Box.w, height: L.slot1Box.h, rx: 16,
    fill: "rgba(46, 21, 25, 0.25)", stroke: "#7f2b35", "stroke-width": 1.6,
  }));
  containersG.appendChild(el("text", {
    x: L.slot1Box.x + 18, y: L.slot1Box.y + 25, fill: "#fca5a5", "font-size": "13", "font-weight": "700", "font-family": "var(--mono)",
  }, L.slot1Box.title));
  viewportG.appendChild(containersG);

  const edgesG = el("g", { id: "layer-edges" });
  const computedEdges = buildAllEdgeGeometries(L);
  for (const geom of computedEdges) {
    const edge = geom.edge;
    const g = el("g", {
      class: "svg-edge-group",
      "data-edge-id": edge.id,
      "data-from": edge.from,
      "data-to": edge.to,
      "data-type": edge.type,
    });
    g.appendChild(el("title", {}, `${edge.from} → ${edge.to}: ${edge.label}${edge.condition ? " (" + edge.condition + ")" : ""}`));

    let stroke = "#38bdf8";
    let pillBg = "#0d1628";
    let width = 2.3;
    let dash = "";
    let markerEnd = "url(#arrow-call)";
    let opacity = "0.93";

    if (edge.type === "pipeline") {
      stroke = "#94a3b8"; width = 2.35; markerEnd = "url(#arrow-pipe)";
    } else if (edge.type === "loop") {
      stroke = "#c084fc"; pillBg = "#1b1230"; width = 2.4; markerEnd = "url(#arrow-loop)"; opacity = "0.98";
    } else if (edge.type === "return") {
      stroke = "#34d399"; pillBg = "#09221c"; width = 1.9; dash = "6 4"; markerEnd = "url(#arrow-ret)"; opacity = "0.88";
    } else if (edge.type === "gf_to_sf") {
      stroke = "#fbbf24"; pillBg = "#241b0c"; width = 1.95; dash = "7 4.5"; markerEnd = "url(#arrow-fb)"; opacity = "0.85";
    } else if (edge.type === "gf_to_output") {
      const srcNode = nodeById[edge.from];
      const isStop = srcNode && srcNode.action === "emergency_stop";
      const isMask = srcNode && srcNode.action === "action_mask";
      stroke = isStop ? "#f87171" : (isMask ? "#22d3ee" : "#34d399");
      width = isMask ? 2.4 : 1.9;
      dash = isStop ? "5 3.5" : "";
      markerEnd = isStop ? "url(#arrow-stop)" : (isMask ? "url(#arrow-mask)" : "url(#arrow-pass)");
    }

    const pathAttrs = {
      d: geom.d, stroke, "stroke-width": width, "marker-end": markerEnd,
      class: "svg-edge-path", opacity,
    };
    if (dash) pathAttrs["stroke-dasharray"] = dash;

    g.appendChild(el("path", pathAttrs));
    g.appendChild(el("path", { d: geom.d, class: "svg-edge-hit" }));

    if (geom.pill) {
      const p = geom.pill;
      g.appendChild(el("rect", {
        x: (p.cx - p.w / 2).toFixed(1), y: (p.cy - p.h / 2).toFixed(1), width: p.w, height: p.h, rx: 10,
        fill: pillBg, stroke: stroke, "stroke-width": edge.type === "loop" ? 1.3 : 1.05, opacity: "0.96",
        class: "edge-label-box",
      }));
      g.appendChild(el("text", {
        x: p.cx.toFixed(1), y: (p.cy + 3.6).toFixed(1), "text-anchor": "middle",
        fill: stroke, "font-size": edge.type === "return" ? "10.6" : "11.0",
        "font-family": "var(--mono)", "font-weight": "700",
        class: "edge-label-text", "data-base-label": p.text,
      }, p.text));
    }

    g.addEventListener("click", (ev) => {
      ev.stopPropagation();
      selectEdge(edge.id);
    });
    edgesG.appendChild(g);
  }
  viewportG.appendChild(edgesG);

  const nodesG = el("g", { id: "layer-nodes" });
  // Render Tier Headers above edges with crisp dark backdrop pills so edges never obscure header text
  for (const th of L.tierHeaders) {
    const thW = Math.max(136, Math.ceil(th.text.length * 7.6 + 16));
    nodesG.appendChild(el("rect", {
      x: th.x - 6, y: th.y - 13, width: thW, height: 18, rx: 5,
      fill: "rgba(11, 15, 23, 0.90)", stroke: "rgba(56, 189, 248, 0.22)", "stroke-width": 0.9,
    }));
    nodesG.appendChild(el("text", {
      x: th.x, y: th.y, fill: th.color, "font-size": "11.2", "font-weight": "800",
      "font-family": "var(--mono)", opacity: "0.96",
    }, th.text));
  }
  for (const node of GRAPH_DATA.nodes) {
    const pos = NODE_LAYOUT[node.id];
    if (!pos) continue;
    const c = nodeColors(node);
    const isCompact = Boolean(pos.compact);
    const g = el("g", {
      class: "svg-node",
      "data-node-id": node.id,
      transform: `translate(${pos.x}, ${pos.y})`,
      opacity: isCompact ? "0.84" : "1",
    });

    g.appendChild(el("rect", {
      x: 0, y: 0, width: pos.w, height: pos.h, rx: isCompact ? 9 : 12,
      fill: c.fill, stroke: c.stroke, "stroke-width": isCompact ? 1.5 : 1.9, class: "node-box",
    }));
    g.appendChild(el("rect", {
      x: 1, y: 1, width: pos.w - 2, height: isCompact ? 3.5 : 4.5, rx: 2, fill: c.stroke, opacity: "0.88",
    }));

    const maxTextW = Math.max(96, pos.w - 24);
    const fittedTitleSz = Math.floor((maxTextW / Math.max(8, node.label.length * 0.62)) * 10) / 10;
    const titleFontSize = isCompact
      ? clampNum(fittedTitleSz, 10.5, 12.6)
      : clampNum(fittedTitleSz, 11.2, node.kind === "io" ? 15.4 : 14.8);

    const tagY = node.kind === "io" ? 20 : 21;
    const titleY = isCompact ? 25 : (node.kind === "io" ? 44 : 48);
    const subY = isCompact ? (pos.h - 10) : (node.kind === "io" ? (pos.h - 12) : (pos.h - 13));

    if (!isCompact) {
      g.appendChild(el("text", {
        x: 12, y: tagY, fill: c.accent, "font-size": "10.2", "font-weight": "700",
        "font-family": "var(--mono)", opacity: "0.94",
      }, c.tag));
    }
    g.appendChild(el("text", {
      x: 12, y: titleY, fill: "#f8fafc",
      "font-size": String(titleFontSize),
      "font-weight": "800", "font-family": "var(--mono)",
    }, node.label));

    let sub = "";
    if (node.kind === "sf") {
      const fBase = node.file.split("/").pop();
      const tCount = (node.toggles || []).length;
      const editableTag = (!isCompact && NODE_PARAM_SPECS[node.id]) ? " · 🎛️" : "";
      sub = `${fBase}:${node.line}${(!isCompact && tCount) ? ` · ${tCount}t` : ""}${editableTag}`;
    } else if (node.kind === "gf") {
      sub = node.action === "action_mask"
        ? `static_guards.js:${node.line} · 9-Stage`
        : `static_guards.js:${node.line} · >=${node.thresholdSec}s`;
    } else if (node.id === "obs_input") {
      sub = pos.w >= 340 ? "s1 · corridorDepth9 · corridorRoad9 · minimapGPS · mlAct" : "s1 · corridor9 · minimapGPS · mlAct";
    } else {
      sub = pos.w >= 340 ? "lx · ly · rx · ry · r2 · l2 · buttons · stage · eStop" : "axes · buttons · K6 stage · eStop";
    }
    const maxSubChars = Math.max(18, Math.floor((pos.w - 24) / 6.3));
    if (sub.length > maxSubChars) sub = sub.slice(0, maxSubChars - 1) + "…";

    g.appendChild(el("text", {
      x: 12, y: subY, fill: "#94a3b8", "font-size": isCompact ? "9.8" : "10.5", "font-family": "var(--mono)",
    }, sub));

    const countBadge = el("g", { class: "count-pill", visibility: "hidden" });
    countBadge.appendChild(el("rect", {
      x: pos.w - (isCompact ? 56 : 116), y: 7, width: 50, height: 18, rx: 9,
      fill: "#1e1636", stroke: "#c084fc", "stroke-width": 1.1,
    }));
    countBadge.appendChild(el("text", {
      x: pos.w - (isCompact ? 31 : 91), y: 19.5, "text-anchor": "middle", fill: "#e9d5ff",
      "font-size": "9.8", "font-weight": "800", "font-family": "var(--mono)",
      class: "count-pill-text",
    }, "×0"));
    g.appendChild(countBadge);

    const liveBadge = el("g", { class: "live-pill", visibility: "hidden" });
    liveBadge.appendChild(el("rect", {
      x: pos.w - 60, y: 7, width: 52, height: 18, rx: 9, fill: "#16a34a",
    }));
    liveBadge.appendChild(el("text", {
      x: pos.w - 34, y: 19.5, "text-anchor": "middle", fill: "#ffffff",
      "font-size": "9.8", "font-weight": "800", "font-family": "var(--mono)",
    }, "ACTIVE"));
    g.appendChild(liveBadge);

    g.addEventListener("click", (ev) => {
      ev.stopPropagation();
      selectNode(node.id);
    });
    nodesG.appendChild(g);
  }
  viewportG.appendChild(nodesG);
  svg.appendChild(viewportG);

  applyVisualStates();
}

function selectNode(nodeId) {
  state.selectedNodeId = nodeId;
  state.selectedEdgeId = null;
  state.selectedToggle = null;
  const primaryStage = NODE_PRIMARY_STAGE[nodeId] || "driving";
  state.activeMaskStage = primaryStage;
  state.condDraft.stage = primaryStage;
  if (NODE_PARAM_SPECS[nodeId]) {
    state.editorTab = "thresholds";
  } else if (nodeId === "gf_k6" || (nodeById[nodeId] && nodeById[nodeId].kind === "sf")) {
    state.editorTab = "masks";
  } else if (nodeById[nodeId] && nodeById[nodeId].kind === "gf") {
    state.editorTab = "conditions";
  }
  if (state.layoutMode === "focus") renderSVG();
  else applyVisualStates();
  renderInspector();
}

function selectEdge(edgeId) {
  state.selectedEdgeId = edgeId;
  state.selectedNodeId = null;
  state.selectedToggle = null;
  if (state.layoutMode === "focus") renderSVG();
  else applyVisualStates();
  renderInspector();
}

function selectToggle(toggleKey) {
  state.selectedToggle = state.selectedToggle === toggleKey ? null : toggleKey;
  state.selectedNodeId = null;
  state.selectedEdgeId = null;
  applyVisualStates();
  renderInspector();
}

function clearSelection() {
  state.selectedNodeId = null;
  state.selectedEdgeId = null;
  state.selectedToggle = null;
  if (state.layoutMode === "focus") renderSVG();
  else applyVisualStates();
  renderInspector();
}

function setEditorTab(tab) {
  state.editorTab = tab;
  renderInspector();
}

function setActiveMaskStage(stageName) {
  if (!ALL_STAGES.includes(stageName)) return;
  state.activeMaskStage = stageName;
  state.condDraft.stage = stageName;
  renderInspector();
}

// ---------- Node Editor Handlers (Thresholds / Stage Masks / Custom Conditions) ----------

function ensureNodeParams(skillName) {
  if (!state.overrides.nodeParams) state.overrides.nodeParams = {};
  if (!state.overrides.nodeParams[skillName]) {
    const def = (GRAPH_DATA.defaultOverrides && GRAPH_DATA.defaultOverrides.nodeParams && GRAPH_DATA.defaultOverrides.nodeParams[skillName]) || {};
    state.overrides.nodeParams[skillName] = deepClone(def);
  }
  return state.overrides.nodeParams[skillName];
}

function updateParamValue(skillName, key, rawVal, fromInputEl) {
  const num = Number(rawVal);
  if (!Number.isFinite(num)) return;
  const spec = (NODE_PARAM_SPECS[skillName] || []).find(s => s.key === key);
  const clamped = spec ? Math.min(spec.max, Math.max(spec.min, num)) : num;
  const rounded = Number(clamped.toFixed(3));
  const params = ensureNodeParams(skillName);
  params[key] = rounded;
  markDirty(true);

  const slider = document.getElementById(`slider_${skillName}_${key}`);
  const numBox = document.getElementById(`num_${skillName}_${key}`);
  if (slider && fromInputEl !== slider) slider.value = String(rounded);
  if (numBox && fromInputEl !== numBox) numBox.value = String(rounded);

  if (skillName === "opt_a_driving_shield" || skillName === "opt_a_toggle_shield") {
    refreshDrivingHelpersDOM(skillName);
  }
}

function refreshDrivingHelpersDOM(skillName) {
  const p = ensureNodeParams(skillName);
  const act = Number(p.takeoverActConf ?? 0.80);
  const ood = Number(p.takeoverOodConf ?? 0.78);
  const pSf = document.getElementById("preset_sf100");
  const pLow = document.getElementById("preset_lowconf");
  const pNn = document.getElementById("preset_purenn");
  if (pSf) pSf.classList.toggle("active", act >= 1.005);
  if (pLow) pLow.classList.toggle("active", Math.abs(act - 0.80) < 0.015 && ood > 0.01);
  if (pNn) pNn.classList.toggle("active", act <= 0.005 && ood <= 0.005);

  const wR = Math.max(0, Number(p.wRoad ?? 0.40));
  const wN = Math.max(0, Number(p.wNav ?? 0.40));
  const wC = Math.max(0, Number(p.wCenter ?? 0.20));
  const sum = Math.max(1e-6, wR + wN + wC);
  const sR = document.getElementById("wbar_road");
  const sN = document.getElementById("wbar_nav");
  const sC = document.getElementById("wbar_center");
  const lbl = document.getElementById("wbar_legend");
  if (sR) sR.style.width = `${(wR / sum * 100).toFixed(1)}%`;
  if (sN) sN.style.width = `${(wN / sum * 100).toFixed(1)}%`;
  if (sC) sC.style.width = `${(wC / sum * 100).toFixed(1)}%`;
  if (lbl) {
    lbl.innerHTML = `<span style="color:#38bdf8">道路 ${(wR / sum * 100).toFixed(0)}%</span>`
      + `<span style="color:#a78bfa">導航 ${(wN / sum * 100).toFixed(0)}%</span>`
      + `<span style="color:#34d399">置中 ${(wC / sum * 100).toFixed(0)}%</span>`;
  }
}

function applyDrivingPreset(skillName, preset) {
  const p = ensureNodeParams(skillName);
  if (preset === "sf100") {
    p.takeoverActConf = 1.01;
  } else if (preset === "lowconf") {
    p.takeoverActConf = 0.80;
    p.takeoverOodConf = 0.78;
  } else if (preset === "purenn") {
    p.takeoverActConf = 0.00;
    p.takeoverOodConf = 0.00;
  }
  markDirty(true);
  renderInspector();
}

function syncDrivingShields(fromSkill) {
  const other = fromSkill === "opt_a_driving_shield" ? "opt_a_toggle_shield" : "opt_a_driving_shield";
  state.overrides.nodeParams[other] = deepClone(ensureNodeParams(fromSkill));
  markDirty(true);
  showToast("info", `已同步 ${fromSkill} 參數至 ${other}（按「套用並熱更新」生效）`, 4000);
}

function toggleStageButton(stageName, btnId) {
  const m = state.overrides.stageMasks[stageName] || (state.overrides.stageMasks[stageName] = { allowAxes: [], allowButtons: [], axisLimits: {} });
  const idx = m.allowButtons.indexOf(btnId);
  if (idx >= 0) m.allowButtons.splice(idx, 1);
  else m.allowButtons.push(btnId);
  markDirty(true);
  renderInspector();
}

function toggleStageAxis(stageName, axisId) {
  const m = state.overrides.stageMasks[stageName] || (state.overrides.stageMasks[stageName] = { allowAxes: [], allowButtons: [], axisLimits: {} });
  const idx = m.allowAxes.indexOf(axisId);
  if (idx >= 0) {
    m.allowAxes.splice(idx, 1);
  } else {
    m.allowAxes.push(axisId);
  }
  markDirty(true);
  renderInspector();
}

function updateAxisLimit(stageName, axisId, rawVal) {
  const m = state.overrides.stageMasks[stageName] || (state.overrides.stageMasks[stageName] = { allowAxes: [], allowButtons: [], axisLimits: {} });
  if (!m.axisLimits) m.axisLimits = {};
  const trimmed = String(rawVal ?? "").trim();
  if (!trimmed) {
    delete m.axisLimits[axisId];
  } else {
    const n = Number(trimmed);
    if (Number.isFinite(n) && n > 0) {
      m.axisLimits[axisId] = Number(Math.min(1.0, Math.max(0.05, n)).toFixed(3));
    }
  }
  markDirty(true);
}

function parseActionParams(text) {
  const out = {};
  const trimmed = String(text || "").trim();
  if (!trimmed) return out;
  for (const part of trimmed.split(/[,;\s]+/)) {
    if (!part) continue;
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    const k = part.slice(0, eq).trim();
    const rawV = part.slice(eq + 1).trim();
    if (!k) continue;
    if (rawV === "true") out[k] = true;
    else if (rawV === "false") out[k] = false;
    else if (rawV !== "" && !Number.isNaN(Number(rawV))) out[k] = Number(rawV);
    else out[k] = rawV;
  }
  return out;
}

function formatActionParams(params) {
  if (!params || typeof params !== "object") return "";
  return Object.entries(params).map(([k, v]) => `${k}=${v}`).join(", ");
}

function onCondActionTypeChange(actionType) {
  state.condDraft.actionType = actionType;
  const spec = COND_ACTIONS.find(a => a.id === actionType);
  state.condDraft.paramText = spec ? spec.defaultParam : "";
  const pEl = document.getElementById("condParamInput");
  if (pEl) pEl.value = state.condDraft.paramText;
}

function addCustomCondition() {
  const stage = (document.getElementById("condStageSelect")?.value || state.activeMaskStage || "*").trim();
  const field = (document.getElementById("condFieldSelect")?.value || "egoSpeed").trim();
  const op = (document.getElementById("condOpSelect")?.value || ">=").trim();
  const rawVal = (document.getElementById("condValueInput")?.value ?? "0.5").trim();
  const actionType = (document.getElementById("condActionSelect")?.value || "force_corridor_sf").trim();
  const paramText = (document.getElementById("condParamInput")?.value || "").trim();
  const note = (document.getElementById("condNoteInput")?.value || "").trim();

  let val = Number(rawVal);
  if (rawVal === "true") val = 1;
  else if (rawVal === "false") val = 0;
  else if (!Number.isFinite(val)) {
    showToast("err", "請輸入有效的條件數值（例如 0.85 或 1）", 4000);
    return;
  }

  const cond = {
    id: `cond_${Date.now().toString(36)}`,
    enabled: true,
    stage,
    field,
    op,
    value: val,
    actionType,
    actionParams: parseActionParams(paramText),
    note: note || `IF ${field} ${op} ${val} → ${COND_ACTION_LABEL[actionType] || actionType}`,
  };
  if (!Array.isArray(state.overrides.customConditions)) state.overrides.customConditions = [];
  state.overrides.customConditions.push(cond);
  state.condDraft = { stage, field, op, value: String(val), actionType, paramText, note: "" };
  markDirty(true);
  renderInspector();
  showToast("info", `已新增條件 ${cond.id}（請按「套用並熱更新」生效）`, 4000);
}

function toggleConditionEnabled(condId) {
  const list = state.overrides.customConditions || [];
  const item = list.find(c => c.id === condId);
  if (!item) return;
  item.enabled = !item.enabled;
  markDirty(true);
  renderInspector();
}

function deleteCondition(condId) {
  state.overrides.customConditions = (state.overrides.customConditions || []).filter(c => c.id !== condId);
  markDirty(true);
  renderInspector();
}

function toggleShowAllConditions() {
  state.showAllConditions = !state.showAllConditions;
  renderInspector();
}

function buildCleanOverridesPayload() {
  return {
    version: Number(state.overrides.version) || 1,
    nodeParams: state.overrides.nodeParams || {},
    stageMasks: state.overrides.stageMasks || {},
    customConditions: Array.isArray(state.overrides.customConditions) ? state.overrides.customConditions : [],
  };
}

async function copyTextFallback(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {}
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch (_) {
    return false;
  }
}

async function liveApplyOverrides() {
  const payload = buildCleanOverridesPayload();
  const jsonText = JSON.stringify(payload, null, 2);
  const url = getApiUrl("/api/v3/fsm/overrides");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2500);
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: jsonText,
      signal: ctrl.signal,
    });
    clearTimeout(timer);
    if (!res.ok) {
      const errTxt = await res.text().catch(() => "");
      throw new Error(`HTTP ${res.status}${errTxt ? " " + errTxt.slice(0, 80) : ""}`);
    }
    const data = await res.json();
    if (data && data.ok === false) {
      throw new Error(data.error || "server rejected overrides");
    }
    if (data && data.overrides) {
      state.overrides = normalizeOverrides(data.overrides);
    }
    markDirty(false);
    renderInspector();
    showToast("ok", "✅ 已即時熱更新並寫入 fsm_node_overrides.json", 6000);
  } catch (err) {
    clearTimeout(timer);
    const copied = await copyTextFallback(jsonText);
    const reason = (err && err.name === "AbortError") ? "連線逾時" : (err && err.message ? err.message : "無法連線實機");
    showToast(
      "warn",
      `⚠️ 離線降級（${reason}）：${copied ? "已自動複製 JSON 到剪貼簿" : "請點「複製 JSON」"}，可貼入 config/fsm/fsm_node_overrides.json`,
      8000
    );
  }
}

async function loadFromLiveServer() {
  const url = getApiUrl("/api/v3/fsm/overrides");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2200);
  try {
    const res = await fetch(url, { cache: "no-store", signal: ctrl.signal });
    clearTimeout(timer);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.overrides = normalizeOverrides(data);
    markDirty(false);
    renderInspector();
    showToast("ok", "✅ 已從實機載入最新 fsm_node_overrides.json", 5000);
  } catch (err) {
    clearTimeout(timer);
    const reason = (err && err.name === "AbortError") ? "連線逾時" : (err && err.message ? err.message : "無法連線");
    showToast("warn", `⚠️ 無法從實機載入（${reason}），維持目前本機設定`, 5500);
  }
}

async function copyOverridesJSON() {
  const jsonText = JSON.stringify(buildCleanOverridesPayload(), null, 2);
  const ok = await copyTextFallback(jsonText);
  showToast(ok ? "info" : "err", ok ? "📋 已複製完整 fsm_node_overrides.json 至剪貼簿" : "複製失敗，請確認瀏覽器剪貼簿權限", 4500);
}

function resetOverridesToDefault() {
  state.overrides = normalizeOverrides(GRAPH_DATA.defaultOverrides);
  markDirty(true);
  renderInspector();
  showToast("info", "↩️ 已還原為預設值（請按「🚀 套用並熱更新」套用至實機）", 5000);
}

// ---------- Visual State & Corridor HUD ----------

function applyVisualStates() {
  const allNodes = document.querySelectorAll(".svg-node");
  const allEdges = document.querySelectorAll(".svg-edge-group");

  const activeSet = new Set();
  const activeCallEdges = new Set();
  const recentReturnEdges = new Map();
  const recentLoopNodes = new Set();
  let callCounts = {};
  let k3FlagActive = false;
  let k6MaskActive = false;
  let estopRuleId = null;

  if (state.live && state.liveOnline) {
    callCounts = (state.live.callCounts && typeof state.live.callCounts === "object") ? state.live.callCounts : {};
    const stack = Array.isArray(state.live.activeCallStack) ? state.live.activeCallStack : [];
    if (state.live.active) {
      if (stack.length > 0) {
        stack.forEach(s => activeSet.add(s));
        for (let i = 0; i < stack.length - 1; i++) {
          activeCallEdges.add(`${stack[i]}->${stack[i + 1]}`);
        }
      } else if (state.live.entrySkill) {
        activeSet.add(state.live.entrySkill);
      }
    }
    const transitions = Array.isArray(state.live.recentTransitions) ? state.live.recentTransitions : [];
    const curStep = Number(state.live.stepCount) || 0;
    const tail = transitions.slice(-5);
    tail.forEach((tr, idx) => {
      if (!tr || typeof tr !== "object") return;
      const trStep = Number(tr.step) || 0;
      const isRecent = (idx >= tail.length - 3) || (curStep > 0 && trStep > 0 && (curStep - trStep) <= 240);
      if (!isRecent) return;
      const tType = String(tr.type || "").toLowerCase();
      if (tType === "return" && tr.from && tr.to) {
        recentReturnEdges.set(`${tr.from}->${tr.to}`, String(tr.reason || ""));
      } else if (tType === "loop" && (tr.from || tr.to)) {
        recentLoopNodes.add(String(tr.from || tr.to));
      }
    });
    if (state.live.guardFlags && state.live.guardFlags.k3NeedsHotwire) k3FlagActive = true;
    if (state.live.guardFlags && state.live.guardFlags.actionMaskStage && state.live.guardFlags.actionMaskStage !== "none") {
      k6MaskActive = true;
    }
    if (state.live.emergencyStop && state.live.stopReason) {
      const m = String(state.live.stopReason).match(/^(K[245])_/);
      if (m) estopRuleId = `gf_${m[1].toLowerCase()}`;
    }
  }

  let focusNodes = null;
  let focusEdges = null;
  if (state.selectedNodeId) {
    focusNodes = new Set([state.selectedNodeId]);
    focusEdges = new Set();
    for (const e of GRAPH_DATA.edges) {
      if (e.from === state.selectedNodeId || e.to === state.selectedNodeId) {
        focusEdges.add(e.id);
        focusNodes.add(e.from);
        focusNodes.add(e.to);
      }
    }
  } else if (state.selectedEdgeId && state.selectedEdgeId !== "__sf_to_gf_bus__") {
    const e = edgeById[state.selectedEdgeId];
    if (e) {
      focusNodes = new Set([e.from, e.to]);
      focusEdges = new Set([e.id]);
    }
  } else if (state.selectedToggle) {
    const t = toggleByKey[state.selectedToggle];
    if (t) {
      focusNodes = new Set(t.usedBy.map(u => u.skill));
      focusEdges = new Set();
    }
  }

  allNodes.forEach(elNode => {
    const id = elNode.getAttribute("data-node-id");
    elNode.classList.remove("selected", "toggle-hl", "dimmed", "live-active", "live-k3", "live-k6", "live-estop");
    const pill = elNode.querySelector(".live-pill");
    if (pill) pill.setAttribute("visibility", "hidden");
    const cntPill = elNode.querySelector(".count-pill");
    const cntTxt = elNode.querySelector(".count-pill-text");
    const cVal = Number(callCounts[id] || 0);
    if (cntPill && cntTxt) {
      if (state.liveOnline && cVal > 0) {
        cntTxt.textContent = `↺×${cVal}`;
        cntPill.setAttribute("visibility", "visible");
      } else {
        cntPill.setAttribute("visibility", "hidden");
      }
    }

    if (id === state.selectedNodeId) elNode.classList.add("selected");
    if (state.selectedToggle && focusNodes && focusNodes.has(id)) elNode.classList.add("toggle-hl");
    if (focusNodes && !focusNodes.has(id)) elNode.classList.add("dimmed");

    if (activeSet.has(id)) {
      elNode.classList.add("live-active");
      if (pill) pill.setAttribute("visibility", "visible");
    }
    if (k3FlagActive && id === "gf_k3") elNode.classList.add("live-k3");
    if (k6MaskActive && id === "gf_k6") elNode.classList.add("live-k6");
    if (estopRuleId && id === estopRuleId) elNode.classList.add("live-estop");
  });

  allEdges.forEach(elEdge => {
    const eid = elEdge.getAttribute("data-edge-id");
    const fr = elEdge.getAttribute("data-from");
    const to = elEdge.getAttribute("data-to");
    const tp = elEdge.getAttribute("data-type");
    elEdge.classList.remove("selected", "dimmed", "live-active", "live-call-active", "live-loop-active", "live-return-flash", "live-k3");

    const lblEl = elEdge.querySelector(".edge-label-text");
    const baseLbl = lblEl ? lblEl.getAttribute("data-base-label") : null;
    if (lblEl && baseLbl) lblEl.textContent = baseLbl;

    if (eid && eid === state.selectedEdgeId) elEdge.classList.add("selected");
    if (focusEdges && eid && !focusEdges.has(eid)) elEdge.classList.add("dimmed");

    if ((tp === "call" || tp === "sf_to_sf") && fr && to && activeCallEdges.has(`${fr}->${to}`)) {
      elEdge.classList.add("live-call-active");
    }
    if (tp === "loop" && fr) {
      const cVal = Number(callCounts[fr] || 0);
      if (lblEl && baseLbl && state.liveOnline && cVal > 0) {
        lblEl.textContent = `${baseLbl} (×${cVal})`;
      }
      if (activeSet.has(fr) || recentLoopNodes.has(fr)) {
        elEdge.classList.add("live-loop-active");
      }
    }
    if (tp === "return" && fr && to && recentReturnEdges.has(`${fr}->${to}`)) {
      elEdge.classList.add("live-return-flash");
      const liveReason = recentReturnEdges.get(`${fr}->${to}`);
      if (lblEl && liveReason) {
        lblEl.textContent = `↩ {${liveReason}}`;
      }
    }
    if (k3FlagActive && tp === "gf_to_sf") elEdge.classList.add("live-k3");
  });
}

function buildCorridorBarHTML(v3) {
  if (!v3 || typeof v3 !== "object") return "";
  const depth9 = Array.isArray(v3.corridorDepth9) && v3.corridorDepth9.length === 9
    ? v3.corridorDepth9
    : null;
  const road9 = Array.isArray(v3.corridorRoad9) && v3.corridorRoad9.length === 9
    ? v3.corridorRoad9
    : [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
  if (!depth9) return "";

  const minClear = Number((state.overrides.nodeParams && state.overrides.nodeParams.opt_a_toggle_shield && state.overrides.nodeParams.opt_a_toggle_shield.minBinClearance) ?? 0.35);
  const mmConf = Number(v3.minimapGpsConf ?? 0);
  const hasMm = mmConf >= 0.35;
  const hasAux = Boolean(v3.gpsDetected || v3.hasGpsAux);
  const gpsSteer = hasMm ? Number(v3.minimapNavSteer ?? 0) : (hasAux ? Number(v3.navSteerAux ?? 0) : null);
  const gpsLeftPct = gpsSteer !== null ? Math.max(6, Math.min(94, (gpsSteer + 1) * 50)) : 50;
  const gpsColor = hasMm ? "#c084fc" : (hasAux ? "#38bdf8" : "#64748b");
  const gpsLabel = hasMm
    ? `▼ GPS ${gpsSteer >= 0 ? "+" : ""}${gpsSteer.toFixed(2)}`
    : (hasAux ? `▼ Aux ${gpsSteer >= 0 ? "+" : ""}${gpsSteer.toFixed(2)}` : "· 無 GPS");

  const binsHtml = depth9.map((rawD, i) => {
    const d = Math.max(0, Math.min(1, Number(rawD) || 0));
    const r = Math.max(0, Math.min(1, Number(road9[i]) || 0));
    const safe = d >= minClear;
    const dCol = safe ? "#34d399" : "#f87171";
    return `<div class="cbin" title="Bin ${i}: Depth=${d.toFixed(2)}, Road=${r.toFixed(2)}">
      <div class="cbin-stack">
        <div class="cbin-depth" style="height:${(d * 100).toFixed(0)}%;background:${dCol};"></div>
        <div class="cbin-road" style="height:${(r * 100).toFixed(0)}%;"></div>
      </div>
    </div>`;
  }).join("");

  const threshBottomPct = Math.max(2, Math.min(96, minClear * 100));
  const actConf = Number(v3.actConf ?? v3.s0ActConf ?? 0);
  const oodConf = Number(v3.oodConf ?? v3.s0OodConf ?? 0);
  const egoSpd = Number(v3.egoSpeed ?? 0);

  return `
    <div class="corridor-hud-head">
      <strong>3-in-1 Corridor (9-Bin)</strong>
      <span>綠=深度 · 藍=道路 · 紫=GPS</span>
    </div>
    <div class="corridor-gps-track">
      <div class="corridor-gps-center"></div>
      <div class="corridor-gps-marker" style="left:${gpsLeftPct.toFixed(1)}%;color:${gpsColor};">${gpsLabel}</div>
    </div>
    <div class="corridor-bins">
      <div class="corridor-thresh-line" style="bottom:${threshBottomPct.toFixed(1)}%;"></div>
      ${binsHtml}
    </div>
    <div class="corridor-meta">
      <span>egoSpd=${egoSpd.toFixed(2)}</span>
      <span>actConf=${actConf.toFixed(2)}</span>
      <span>oodConf=${oodConf.toFixed(2)}</span>
      <span>mmGPS=${mmConf.toFixed(2)}</span>
    </div>
  `;
}

function renderCorridorHUD() {
  const hud = document.getElementById("corridorHud");
  if (!hud) return;
  const html = (state.livePolling && state.liveOnline && state.liveV3) ? buildCorridorBarHTML(state.liveV3) : "";
  if (html) {
    hud.innerHTML = html;
    hud.classList.add("visible");
  } else {
    hud.classList.remove("visible");
  }
}

// ---------- Inspector Rendering ----------

function renderThresholdsTabHTML(node) {
  const specs = NODE_PARAM_SPECS[node.id];
  if (!specs) {
    const editableKeys = Object.keys(NODE_PARAM_SPECS);
    return `
      <p class="desc">節點 <code>${esc(node.id)}</code> 沒有獨立數值門檻參數。您可以直接切換到「<strong>🎮 可按 / 不可按</strong>」或「<strong>➕ 新增條件</strong>」分頁，或快速跳轉至以下可調門檻節點：</p>
      <div class="chip-wrap">
        ${editableKeys.map(k => `<span class="chip" onclick="selectNode('${esc(k)}')">🎛️ ${esc(k)}</span>`).join("")}
      </div>
    `;
  }

  const p = ensureNodeParams(node.id);
  const isDriving = (node.id === "opt_a_driving_shield" || node.id === "opt_a_toggle_shield");
  let html = "";

  if (isDriving) {
    const act = Number(p.takeoverActConf ?? 0.80);
    const ood = Number(p.takeoverOodConf ?? 0.78);
    const isSf100 = act >= 1.005;
    const isLowConf = Math.abs(act - 0.80) < 0.015 && ood > 0.01;
    const isPureNN = act <= 0.005 && ood <= 0.005;
    html += `
      <div class="param-group-title">快速接管模式預設 (Quick Presets)</div>
      <div class="preset-row">
        <button id="preset_sf100" type="button" class="preset-btn preset-sf ${isSf100 ? "active" : ""}" onclick="applyDrivingPreset('${esc(node.id)}','sf100')">100% SF 接管<br/>(1.01)</button>
        <button id="preset_lowconf" type="button" class="preset-btn ${isLowConf ? "active" : ""}" onclick="applyDrivingPreset('${esc(node.id)}','lowconf')">低信心接管<br/>(0.80)</button>
        <button id="preset_purenn" type="button" class="preset-btn preset-nn ${isPureNN ? "active" : ""}" onclick="applyDrivingPreset('${esc(node.id)}','purenn')">純神經網路<br/>(0.00)</button>
      </div>
    `;
  }

  let currentGroup = "";
  for (const sp of specs) {
    if (sp.group !== currentGroup) {
      if (isDriving && currentGroup === "三合一走廊融合權重 (3-in-1 Fusion)") {
        html += renderWeightBarHTML(p);
      }
      currentGroup = sp.group;
      html += `<div class="param-group-title">${esc(currentGroup)}</div>`;
    }
    const val = Number(p[sp.key] ?? sp.min);
    html += `
      <div class="param-row">
        <div class="param-top">
          <span class="param-label">${esc(sp.label)}<span class="param-key">${esc(sp.key)}</span></span>
        </div>
        <div class="param-controls">
          <input id="slider_${esc(node.id)}_${esc(sp.key)}" class="param-slider" type="range"
            min="${sp.min}" max="${sp.max}" step="${sp.step}" value="${val}"
            oninput="updateParamValue('${esc(node.id)}','${esc(sp.key)}',this.value,this)" />
          <input id="num_${esc(node.id)}_${esc(sp.key)}" class="param-num" type="number"
            min="${sp.min}" max="${sp.max}" step="${sp.step}" value="${val}"
            oninput="updateParamValue('${esc(node.id)}','${esc(sp.key)}',this.value,this)" />
        </div>
      </div>
    `;
  }
  if (isDriving && currentGroup === "三合一走廊融合權重 (3-in-1 Fusion)") {
    html += renderWeightBarHTML(p);
  }

  if (isDriving) {
    const other = node.id === "opt_a_driving_shield" ? "opt_a_toggle_shield" : "opt_a_driving_shield";
    html += `
      <button type="button" class="btn btn-sm" style="width:100%;" onclick="syncDrivingShields('${esc(node.id)}')">
        ⇄ 同步以上數值至 ${esc(other)}
      </button>
    `;
  }

  return html;
}

function renderWeightBarHTML(p) {
  const wR = Math.max(0, Number(p.wRoad ?? 0.40));
  const wN = Math.max(0, Number(p.wNav ?? 0.40));
  const wC = Math.max(0, Number(p.wCenter ?? 0.20));
  const sum = Math.max(1e-6, wR + wN + wC);
  return `
    <div>
      <div class="weight-bar-wrap">
        <div id="wbar_road" class="weight-seg-road" style="width:${(wR / sum * 100).toFixed(1)}%"></div>
        <div id="wbar_nav" class="weight-seg-nav" style="width:${(wN / sum * 100).toFixed(1)}%"></div>
        <div id="wbar_center" class="weight-seg-center" style="width:${(wC / sum * 100).toFixed(1)}%"></div>
      </div>
      <div id="wbar_legend" class="weight-legend">
        <span style="color:#38bdf8">道路 ${(wR / sum * 100).toFixed(0)}%</span>
        <span style="color:#a78bfa">導航 ${(wN / sum * 100).toFixed(0)}%</span>
        <span style="color:#34d399">置中 ${(wC / sum * 100).toFixed(0)}%</span>
      </div>
    </div>
  `;
}

function renderStageMasksTabHTML() {
  const st = state.activeMaskStage || "driving";
  const m = state.overrides.stageMasks[st] || { allowAxes: [], allowButtons: [], axisLimits: {} };
  const allowBtns = new Set(m.allowButtons || []);
  const allowAxes = new Set(m.allowAxes || []);
  const limits = m.axisLimits || {};

  const stagePills = ALL_STAGES.map(s => `
    <span class="stage-pill ${s === st ? "active" : ""}" onclick="setActiveMaskStage('${esc(s)}')">${esc(s)}</span>
  `).join("");

  const btnPills = ALL_BUTTONS.map(b => {
    const ok = allowBtns.has(b.id);
    return `
      <button type="button" class="mask-pill ${ok ? "allowed" : "blocked"}" onclick="toggleStageButton('${esc(st)}','${esc(b.id)}')" title="${ok ? "點擊改為不可按" : "點擊改為可按"}">
        <span>${esc(b.label)}</span>
        <span class="mask-state-tag">${ok ? "可按" : "禁"}</span>
      </button>
    `;
  }).join("");

  const axisItems = ALL_AXES.map(a => {
    const ok = allowAxes.has(a.id);
    const limVal = limits[a.id] !== undefined ? limits[a.id] : "";
    return `
      <div class="axis-item">
        <button type="button" class="mask-pill ${ok ? "allowed" : "blocked"}" onclick="toggleStageAxis('${esc(st)}','${esc(a.id)}')" title="${esc(a.label)}">
          <span>${esc(a.id.toUpperCase())}</span>
          <span class="mask-state-tag">${ok ? "可按" : "禁"}</span>
        </button>
        <input class="axis-limit-input" type="number" min="0.05" max="1.0" step="0.05"
          placeholder="上限" title="軸向幅度上限 (留空=1.0)"
          value="${esc(limVal)}" ${ok ? "" : "disabled"}
          onchange="updateAxisLimit('${esc(st)}','${esc(a.id)}',this.value)" />
      </div>
    `;
  }).join("");

  return `
    <div>
      <div style="font-size:10.5px;color:var(--text-muted);margin-bottom:5px;">選擇 K6 階段（綠底 = <strong style="color:#86efac">可按 Allowed</strong>，紅灰 = <strong style="color:#fca5a5">不可按 Masked</strong>）</div>
      <div class="stage-pills">${stagePills}</div>
    </div>
    <div class="param-group-title">DualSense 按鍵白名單 · ${esc(st)}</div>
    <div class="mask-grid">${btnPills}</div>
    <div class="param-group-title">搖桿與扳機白名單 + 可選上限 (axisLimits)</div>
    <div class="axis-list">${axisItems}</div>
  `;
}

function renderConditionsTabHTML() {
  const st = state.activeMaskStage || "driving";
  const allConds = Array.isArray(state.overrides.customConditions) ? state.overrides.customConditions : [];
  const filtered = state.showAllConditions
    ? allConds
    : allConds.filter(c => c.stage === st || c.stage === "*" || c.stage === "all");

  let listHtml = "";
  if (!filtered.length) {
    listHtml = `<p class="desc" style="color:var(--text-dim);">此階段（<code>${esc(st)}</code>）尚無自訂條件，可在下方新增。</p>`;
  } else {
    listHtml = `<div class="cond-list">` + filtered.map(c => {
      const paramStr = formatActionParams(c.actionParams);
      const actText = COND_ACTION_LABEL[c.actionType] || c.actionType;
      return `
        <div class="cond-row ${c.enabled ? "" : "disabled"}">
          <div class="cond-top">
            <div class="cond-left">
              <input type="checkbox" ${c.enabled ? "checked" : ""} onchange="toggleConditionEnabled('${esc(c.id)}')" title="啟用 / 停用" />
              <span class="cond-stage-badge">${esc(c.stage)}</span>
              <span class="cond-expr">IF <strong>${esc(c.field)}</strong> ${esc(c.op)} <strong>${esc(c.value)}</strong> → <span style="color:#fde68a">${esc(actText)}</span>${paramStr ? ` (${esc(paramStr)})` : ""}</span>
            </div>
            <button type="button" class="cond-del" onclick="deleteCondition('${esc(c.id)}')">刪除</button>
          </div>
          ${c.note ? `<div class="cond-note">${esc(c.note)}</div>` : ""}
        </div>
      `;
    }).join("") + `</div>`;
  }

  const d = state.condDraft;
  const stageOptions = [`<option value="${esc(st)}" ${d.stage === st ? "selected" : ""}>${esc(st)} (目前階段)</option>`,
    `<option value="*" ${d.stage === "*" ? "selected" : ""}>* (全部階段)</option>`]
    .concat(ALL_STAGES.filter(s => s !== st).map(s => `<option value="${esc(s)}" ${d.stage === s ? "selected" : ""}>${esc(s)}</option>`))
    .join("");

  const fieldOptions = COND_FIELDS.map(f => `<option value="${esc(f.id)}" ${d.field === f.id ? "selected" : ""}>${esc(f.label)}</option>`).join("");
  const opOptions = COND_OPS.map(o => `<option value="${esc(o)}" ${d.op === o ? "selected" : ""}>${esc(o)}</option>`).join("");
  const actOptions = COND_ACTIONS.map(a => `<option value="${esc(a.id)}" ${d.actionType === a.id ? "selected" : ""}>${esc(a.label)}</option>`).join("");

  return `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
      <span style="font-size:11px;color:var(--text-muted);">顯示：<strong>${state.showAllConditions ? "全部階段" : esc(st) + " + *"}</strong>（${filtered.length}/${allConds.length}）</span>
      <button type="button" class="btn btn-sm" onclick="toggleShowAllConditions()">${state.showAllConditions ? "只看目前階段" : "顯示全部階段"}</button>
    </div>
    ${listHtml}
    <div class="cond-form">
      <div style="font-size:11px;font-weight:700;color:#7dd3fc;">➕ 新增條件 (Custom Condition)</div>
      <div class="cond-form-row">
        <span class="cond-tag-lbl">STAGE</span>
        <select id="condStageSelect" class="cond-select" style="flex:1;">${stageOptions}</select>
      </div>
      <div class="cond-form-row">
        <span class="cond-tag-lbl">IF</span>
        <select id="condFieldSelect" class="cond-select" style="flex:1.7;">${fieldOptions}</select>
        <select id="condOpSelect" class="cond-select" style="width:54px;">${opOptions}</select>
        <input id="condValueInput" class="cond-input" type="text" style="width:66px;" value="${esc(d.value)}" placeholder="數值" />
      </div>
      <div class="cond-form-row">
        <span class="cond-tag-lbl">THEN</span>
        <select id="condActionSelect" class="cond-select" style="flex:1.4;" onchange="onCondActionTypeChange(this.value)">${actOptions}</select>
        <input id="condParamInput" class="cond-input" type="text" style="flex:1;" value="${esc(d.paramText)}" placeholder="例 l2=0.8 / maxR2=0.35" />
      </div>
      <div class="cond-form-row">
        <input id="condNoteInput" class="cond-input" type="text" style="flex:1;" value="${esc(d.note)}" placeholder="備註（選填）" />
        <button type="button" class="btn btn-primary btn-sm" onclick="addCustomCondition()">+ 新增條件</button>
      </div>
    </div>
  `;
}

function renderNodeEditorHTML(node) {
  const tab = state.editorTab || "thresholds";
  const st = state.activeMaskStage || "driving";
  const condCount = (state.overrides.customConditions || []).filter(c => c.stage === st || c.stage === "*" || c.stage === "all").length;
  let paneHtml = "";
  if (tab === "thresholds") paneHtml = renderThresholdsTabHTML(node);
  else if (tab === "masks") paneHtml = renderStageMasksTabHTML();
  else paneHtml = renderConditionsTabHTML();

  return `
    <div class="editor-card">
      <div class="editor-tabs">
        <button type="button" class="editor-tab ${tab === "thresholds" ? "active" : ""}" onclick="setEditorTab('thresholds')">🎛️ 門檻值</button>
        <button type="button" class="editor-tab ${tab === "masks" ? "active" : ""}" onclick="setEditorTab('masks')">🎮 可按 / 不可按</button>
        <button type="button" class="editor-tab ${tab === "conditions" ? "active" : ""}" onclick="setEditorTab('conditions')">➕ 新增條件 (${condCount})</button>
      </div>
      <div class="editor-pane">${paneHtml}</div>
    </div>
  `;
}

function renderLiveCardHTML() {
  if (!state.livePolling && !state.live) {
    return `
      <div class="card">
        <h3>Live Telemetry Overlay</h3>
        <p class="desc">點擊上方 <strong>Live Poll</strong> 輪詢 <code>/api/v3/fsm/graph</code> 與 <code>/api/v3/status</code>，即時高亮執行中的 SF 呼叫堆疊、K6 階段與 <strong>9-Bin 三合一走廊條</strong>。</p>
      </div>
    `;
  }
  if (!state.liveOnline) {
    return `
      <div class="card">
        <h3>Live Telemetry · Offline / Static Mode</h3>
        <p class="desc">無法連線至 <code>${esc(document.getElementById("baseUrlInput").value)}</code>（${esc(state.liveError || "unreachable or CORS blocked")}）。圖表與節點編輯器仍可離線使用並複製 JSON。</p>
      </div>
    `;
  }
  const L = state.live || {};
  const stack = Array.isArray(L.activeCallStack) ? L.activeCallStack : (L.active && L.entrySkill ? [L.entrySkill] : []);
  const gf = L.guardFlags || {};
  const counts = (L.callCounts && typeof L.callCounts === "object") ? L.callCounts : {};
  const transitions = Array.isArray(L.recentTransitions) ? L.recentTransitions : [];
  const flagsStr = Object.keys(gf).length ? JSON.stringify(gf) : "{}";
  const stackHtml = stack.length
    ? stack.map(s => {
        const cnt = Number(counts[s] || 0);
        return `<span class="chip active" onclick="selectNode('${esc(s)}')">${esc(s)}${cnt > 0 ? ` ↺×${cnt}` : ""}</span>`;
      }).join('<span class="stack-arrow">──►</span>')
    : '<span style="color:var(--text-dim);font-size:11px;">(idle)</span>';
  const transHtml = transitions.length
    ? transitions.slice(-6).reverse().map(tr => {
        const tp = String(tr.type || "call").toLowerCase();
        const col = tp === "return" ? "#34d399" : (tp === "loop" ? "#c084fc" : "#38bdf8");
        const sym = tp === "return" ? "◄── RETURN" : (tp === "loop" ? "↺ LOOP" : "CALL ──►");
        const rsn = tr.reason ? ` {${esc(tr.reason)}}` : "";
        return `<div style="font-size:10.5px;font-family:var(--mono);color:${col};padding:2px 0;border-bottom:1px dashed rgba(38,51,77,0.5);">#${esc(tr.step ?? "·")} <strong>${sym}</strong> ${esc(tr.from || "")} → ${esc(tr.to || "")}${rsn}</div>`;
      }).join("")
    : "";
  const corridorInline = state.liveV3 ? buildCorridorBarHTML(state.liveV3) : "";

  return `
    <div class="card">
      <h3>Live Telemetry · ${esc(state.liveSource)}</h3>
      <div class="kv">
        <div class="k">Active</div><div class="v">${L.active ? "YES" : "NO"}${L.dryRun ? " (dryRun)" : ""}</div>
        <div class="k">entrySkill</div><div class="v">${esc(L.entrySkill || "—")}</div>
        <div class="k">lastTag</div><div class="v">${esc(L.lastTag || "—")}</div>
        ${gf.actionMaskStage ? `<div class="k">K6 Stage</div><div class="v" style="color:var(--gf-mask)">${esc(gf.actionMaskStage)} (blocked=${esc(gf.actionMaskBlockedCount ?? 0)})</div>` : ""}
        <div class="k">stepCount</div><div class="v">${esc(L.stepCount ?? 0)}</div>
        <div class="k">guardFlags</div><div class="v">${esc(flagsStr)}</div>
        <div class="k">emergencyStop</div><div class="v" style="color:${L.emergencyStop ? "var(--gf-stop)" : "var(--text)"}">${L.emergencyStop ? "TRUE (" + esc(L.stopReason || "") + ")" : "false"}</div>
      </div>
      <div style="margin-top:8px;">
        <div style="font-size:11px;color:var(--text-muted);margin-bottom:4px;">Active Call Stack (CALL ──►)</div>
        <div class="live-stack">${stackHtml}</div>
      </div>
      ${transHtml ? `<div style="margin-top:8px;"><div style="font-size:11px;color:var(--text-muted);margin-bottom:4px;">Recent CALL / RETURN / LOOP Transitions</div>${transHtml}</div>` : ""}
      ${corridorInline ? `<div style="margin-top:10px;padding-top:8px;border-top:1px solid var(--border);">${corridorInline}</div>` : ""}
    </div>
  `;
}

function renderStageMasksTableHTML(stageList) {
  const keys = Array.isArray(stageList) && stageList.length ? stageList : Object.keys(state.overrides.stageMasks || stageMasksStatic);
  if (!keys.length) return "";
  const rows = keys.map(k => {
    const m = (state.overrides.stageMasks && state.overrides.stageMasks[k]) || stageMasksStatic[k];
    if (!m) return "";
    const axes = (m.allowAxes || []).length ? m.allowAxes.join(", ") : "— (zeroed)";
    const btns = (m.allowButtons || []).length ? m.allowButtons.join(", ") : "— (stripped)";
    const lims = Object.entries(m.axisLimits || {}).map(([a, v]) => Array.isArray(v) ? `${a}∈[${v.join("..")}]` : `${a}≤${v}`).join(" ");
    return `<tr><td style="color:var(--gf-mask);font-weight:700;cursor:pointer;" onclick="state.activeMaskStage='${esc(k)}';selectNode('gf_k6');setEditorTab('masks');">${esc(k)}</td><td>${esc(axes)}${lims ? `<br/><span style="color:var(--gf-flag)">${esc(lims)}</span>` : ""}</td><td>${esc(btns)}</td></tr>`;
  }).join("");
  return `
    <table class="mask-table">
      <thead><tr><th>Stage (點選編輯)</th><th>Allow Axes</th><th>Allow Buttons</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderInspector() {
  const titleEl = document.getElementById("inspectorTitle");
  const bodyEl = document.getElementById("inspectorBody");

  if (state.selectedNodeId) {
    const n = nodeById[state.selectedNodeId];
    titleEl.textContent = n.label;
    const callers = GRAPH_DATA.edges.filter(e => e.to === n.id && e.type !== "sf_to_gf");
    const callees = GRAPH_DATA.edges.filter(e => e.from === n.id && e.type !== "sf_to_gf");
    const badgeClass = n.kind === "sf"
      ? n.tier
      : (n.kind === "gf"
          ? (n.action === "emergency_stop" ? "gf-stop" : (n.action === "action_mask" ? "gf-mask" : "gf-flag"))
          : "io");

    let html = `
      <div class="card">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">
          <span class="badge ${badgeClass}">${esc(n.kind === "sf" ? "SLOT 2 · " + n.tier.toUpperCase() : (n.kind === "gf" ? "SLOT 1 · " + n.ruleId : "I/O BUS"))}</span>
          <span style="font-size:11px;font-family:var(--mono);color:var(--text-muted);">${esc(n.file.split("/").pop())}:L${n.line}${n.endLine ? "–" + n.endLine : ""}</span>
        </div>
        <p class="desc">${esc(n.summary)}</p>
      </div>
    `;

    if (n.kind === "sf" || n.kind === "gf") {
      html += renderNodeEditorHTML(n);
    }

    html += `
      <div class="card">
        <h3>Node Metadata</h3>
        <div class="kv">
          <div class="k">File</div><div class="v">${esc(n.file)}:${n.line}</div>
          ${n.registerLine ? `<div class="k">registerSkill</div><div class="v">line ${n.registerLine}</div>` : ""}
          ${n.action ? `<div class="k">Action</div><div class="v">${esc(n.action)}</div>` : ""}
          ${n.reason ? `<div class="k">Reason</div><div class="v">${esc(n.reason)}</div>` : ""}
          ${n.thresholdSec !== undefined && n.thresholdSec !== null ? `<div class="k">Threshold</div><div class="v">${n.thresholdSec}s</div>` : ""}
          ${n.condition ? `<div class="k">Trigger</div><div class="v">${esc(n.condition)}</div>` : ""}
        </div>
      </div>
    `;

    if (callers.length) {
      html += `<div class="card"><h3>Incoming Edges / Callers (${callers.length})</h3><div class="link-list">`;
      for (const e of callers) {
        html += `
          <div class="link-row" onclick="selectEdge('${esc(e.id)}')">
            <div class="top"><span>${esc(e.from)} → ${esc(e.to)}</span><span style="color:var(--text-muted);font-size:10.5px;">L${e.line}</span></div>
            <div class="sub">${esc(e.label)} · ${esc(e.condition || "")}</div>
          </div>`;
      }
      html += `</div></div>`;
    }

    if (callees.length) {
      html += `<div class="card"><h3>Outgoing Edges / Callees (${callees.length})</h3><div class="link-list">`;
      for (const e of callees) {
        html += `
          <div class="link-row" onclick="selectEdge('${esc(e.id)}')">
            <div class="top"><span>${esc(e.from)} → ${esc(e.to)}</span><span style="color:var(--text-muted);font-size:10.5px;">L${e.line}</span></div>
            <div class="sub">${esc(e.label)} · ${esc(e.condition || "")}</div>
          </div>`;
      }
      html += `</div></div>`;
    }

    if (n.toggles && n.toggles.length) {
      html += `<div class="card"><h3>Rule Toggles Used (${n.toggles.length})</h3><div class="chip-wrap">`;
      for (const t of n.toggles) {
        const info = toggleByKey[t];
        html += `<span class="chip" onclick="selectToggle('${esc(t)}')" title="Default: ${info ? info.default : true}">${esc(t)}</span>`;
      }
      html += `</div></div>`;
    }

    if (n.cvSignatures && n.cvSignatures.length) {
      html += `<div class="card"><h3>CV Signatures</h3><div class="chip-wrap">`;
      for (const s of n.cvSignatures) html += `<span class="chip tag-chip">${esc(s)}</span>`;
      html += `</div></div>`;
    }

    if (n.yieldTags && n.yieldTags.length) {
      html += `<div class="card"><h3>Yielded Action Tags (${n.yieldTags.length})</h3><div class="chip-wrap">`;
      for (const tg of n.yieldTags) html += `<span class="chip tag-chip">${esc(tg)}</span>`;
      html += `</div></div>`;
    }

    if (n.fields && n.fields.length) {
      html += `<div class="card"><h3>Payload Fields</h3><div class="chip-wrap">`;
      for (const f of n.fields) html += `<span class="chip tag-chip">${esc(f)}</span>`;
      html += `</div></div>`;
    }

    bodyEl.innerHTML = html;
    return;
  }

  if (state.selectedEdgeId === "__sf_to_gf_bus__") {
    const enforceEdges = GRAPH_DATA.edges.filter(e => e.type === "sf_to_gf");
    const first = enforceEdges[0] || { file: "config/fsm/static_guards.js", line: 299, targetRules: ["K2","K3","K4","K5","K6"] };
    titleEl.textContent = "60 Hz SF → GF Enforcement Bus";
    bodyEl.innerHTML = `
      <div class="card">
        <h3>Slot 2 → Slot 1 Enforcement</h3>
        <div class="kv">
          <div class="k">Gate Function</div><div class="v">checkStaticGuards(obs, action)</div>
          <div class="k">File</div><div class="v">${esc(first.file)}:${first.line}</div>
          <div class="k">Rules Active</div><div class="v">${esc((first.targetRules || []).join(", "))}</div>
          <div class="k">Enforced SF</div><div class="v">${enforceEdges.length} / ${enforceEdges.length} Slot 2 Skills</div>
        </div>
        <p class="desc" style="margin-top:8px;">Every yielded action from any Slot 2 Skill FSM passes through immutable Slot 1 static guards (including live-editable K6 Per-Stage Hard Action Masking &amp; Custom Conditions) at 60 Hz before DualSense HID output.</p>
      </div>
      <div class="card">
        <h3>Enforced Slot 2 Skills (${enforceEdges.length})</h3>
        <div class="link-list">
          ${enforceEdges.map(e => `
            <div class="link-row" onclick="selectNode('${esc(e.from)}')">
              <div class="top"><span>${esc(e.from)}</span><span style="color:var(--text-muted);font-size:10.5px;">→ ${esc((e.targetRules || []).join(","))}</span></div>
              <div class="sub">${esc(e.file)}:${e.line}</div>
            </div>
          `).join("")}
        </div>
      </div>
    `;
    return;
  }

  if (state.selectedEdgeId) {
    const e = edgeById[state.selectedEdgeId];
    titleEl.textContent = `${e.from} → ${e.to}`;
    let html = `
      <div class="card">
        <h3>Edge Details · ${esc(e.type.toUpperCase())}</h3>
        <div class="kv">
          <div class="k">Source</div><div class="v"><a href="#" style="color:var(--domain)" onclick="selectNode('${esc(e.from)}');return false;">${esc(e.from)}</a></div>
          <div class="k">Target</div><div class="v"><a href="#" style="color:var(--domain)" onclick="selectNode('${esc(e.to)}');return false;">${esc(e.to)}</a></div>
          <div class="k">Label</div><div class="v">${esc(e.label)}</div>
          <div class="k">File</div><div class="v">${esc(e.file)}:${e.line}</div>
          ${e.flag ? `<div class="k">Flag</div><div class="v">${esc(e.flag)}</div>` : ""}
          ${e.targetRules ? `<div class="k">Guard Rules</div><div class="v">${esc(e.targetRules.join(", "))}</div>` : ""}
        </div>
        <p class="desc" style="margin-top:8px;">${esc(e.condition || "")}</p>
      </div>
    `;
    if (e.callSites && e.callSites.length) {
      html += `<div class="card"><h3>Call Sites (${e.callSites.length})</h3><div class="link-list">`;
      for (const cs of e.callSites) {
        html += `
          <div class="link-row" style="cursor:default;">
            <div class="top"><span>${esc(e.file)}:${cs.line}</span></div>
            <div class="sub">${esc(cs.condition)}</div>
            <div class="code-line">${esc(cs.snippet)}</div>
          </div>`;
      }
      html += `</div></div>`;
    }
    bodyEl.innerHTML = html;
    return;
  }

  titleEl.textContent = state.selectedToggle ? `Toggle · ${state.selectedToggle}` : "Architecture Overview";
  let html = renderLiveCardHTML();

  if (state.selectedToggle) {
    const t = toggleByKey[state.selectedToggle];
    html += `
      <div class="card">
        <h3>Rule Toggle Details</h3>
        <div class="kv">
          <div class="k">Key</div><div class="v">${esc(t.key)}</div>
          <div class="k">Default</div><div class="v">${t.default}</div>
          <div class="k">Category</div><div class="v">${esc(t.category)}</div>
          <div class="k">Defined At</div><div class="v">${esc(t.file)}:${t.line}</div>
        </div>
        <div style="margin-top:10px;" class="link-list">
          ${t.usedBy.map(u => `
            <div class="link-row" onclick="selectNode('${esc(u.skill)}')">
              <div class="top"><span>${esc(u.skill)}</span><span style="color:var(--text-muted);font-size:10.5px;">L${u.lines.join(", L")}</span></div>
              <div class="sub">${esc(u.file)}</div>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  } else {
    const drv = (state.overrides.nodeParams && state.overrides.nodeParams.opt_a_toggle_shield) || {};
    const actTh = Number(drv.takeoverActConf ?? 0.80);
    const modeTxt = actTh >= 1.005 ? "100% SF 走廊接管" : (actTh <= 0.005 ? "純神經網路模式" : `低信心接管 (< ${actTh.toFixed(2)})`);
    html += `
      <div class="card">
        <h3>⚡ 快速編輯入口 (Click Any Node)</h3>
        <p class="desc" style="margin-bottom:8px;">
          目前駕駛模式：<strong>${esc(modeTxt)}</strong>。點擊節點即可開啟三頁籤編輯器（門檻值 / 可按不可按 / 新增條件），並一鍵熱更新至 <code>/api/v3/fsm/overrides</code>。
        </p>
        <div class="chip-wrap">
          <span class="chip active" onclick="selectNode('opt_a_toggle_shield')">🚗 編輯駕駛走廊門檻</span>
          <span class="chip" onclick="selectNode('switch_seat')">💺 編輯換座 QTE</span>
          <span class="chip" onclick="selectNode('gf_k6')">🎮 編輯 K6 按鍵白名單</span>
          <span class="chip" onclick="selectNode('qte_lockpick')">🔓 編輯開鎖 QTE</span>
          <span class="chip" onclick="selectNode('steal_car')">🔑 編輯偷車參數</span>
        </div>
      </div>
    `;
  }

  if (!state.selectedToggle) {
    html += `
      <div class="card">
        <h3>K6 Per-Stage Action Masks (${ALL_STAGES.length})</h3>
        ${renderStageMasksTableHTML()}
      </div>
    `;
  }

  html += `
    <div class="card">
      <h3>Rule Toggles (${GRAPH_DATA.toggles.length}) · Click to Highlight</h3>
      <div class="chip-wrap">
        ${GRAPH_DATA.toggles.map(t => `
          <span class="chip ${state.selectedToggle === t.key ? "active" : ""}" onclick="selectToggle('${esc(t.key)}')" title="${esc(t.file)}:${t.line} (default=${t.default})">${esc(t.key)}</span>
        `).join("")}
      </div>
    </div>
  `;

  bodyEl.innerHTML = html;
}

function normalizeLivePayload(data) {
  if (!data || typeof data !== "object") return null;
  const src = (data.live && typeof data.live === "object")
    ? data.live
    : (data.status && typeof data.status === "object" ? data.status : data);
  return {
    active: Boolean(src.active),
    dryRun: Boolean(src.dryRun),
    entrySkill: src.entrySkill || "",
    activeCallStack: Array.isArray(src.activeCallStack) ? src.activeCallStack : [],
    callCounts: (src.callCounts && typeof src.callCounts === "object")
      ? src.callCounts
      : ((data.callCounts && typeof data.callCounts === "object") ? data.callCounts : {}),
    recentTransitions: Array.isArray(src.recentTransitions)
      ? src.recentTransitions
      : (Array.isArray(data.recentTransitions) ? data.recentTransitions : []),
    lastTag: src.lastTag || "",
    guardFlags: (src.guardFlags && typeof src.guardFlags === "object") ? src.guardFlags : {},
    emergencyStop: Boolean(src.emergencyStop),
    stopReason: src.stopReason || "",
    stepCount: Number(src.stepCount) || 0,
  };
}

function renderLiveDebugTicker() {
  const ticker = document.getElementById("liveDebugTicker");
  if (!ticker) return;
  if (!state.liveOnline || !state.live) {
    ticker.innerHTML = `<span style="color:#7dd3fc;font-weight:800;">🐞 Call Graph Debug Ticker:</span>`
      + `<span style="color:var(--text-muted);">點選上方 Live Poll 即時追蹤 CALL ──► / ◄── RETURN {reason} / ↺ LOOP 計數與 K6 遮罩</span>`;
    return;
  }
  const L = state.live;
  const stack = Array.isArray(L.activeCallStack) && L.activeCallStack.length
    ? L.activeCallStack
    : (L.active && L.entrySkill ? [L.entrySkill] : []);
  const counts = (L.callCounts && typeof L.callCounts === "object") ? L.callCounts : {};
  const gf = L.guardFlags || {};
  const trs = Array.isArray(L.recentTransitions) ? L.recentTransitions : [];
  const stackPart = stack.length
    ? stack.map(s => `<span style="color:#86efac;font-weight:800;">${esc(s)}${counts[s] ? `↺×${counts[s]}` : ""}</span>`).join('<span style="color:#38bdf8;"> ──► </span>')
    : '<span style="color:#64748b;">(idle)</span>';
  const k6Part = gf.actionMaskStage
    ? `<span style="color:#22d3ee;">🛡️ K6=${esc(gf.actionMaskStage)} (攔截:${esc(gf.actionMaskBlockedCount ?? 0)})</span>`
    : "";
  const trPart = trs.slice(-3).reverse().map(tr => {
    const tp = String(tr.type || "call").toLowerCase();
    const col = tp === "return" ? "#34d399" : (tp === "loop" ? "#c084fc" : "#38bdf8");
    const sym = tp === "return" ? "◄──RET" : (tp === "loop" ? "↺LOOP" : "CALL──►");
    const rsn = tr.reason ? `{${esc(tr.reason)}}` : "";
    return `<span style="color:${col};">[#${esc(tr.step ?? "·")} ${sym} ${esc(tr.from || "")}→${esc(tr.to || "")}${rsn}]</span>`;
  }).join(" ");
  ticker.innerHTML = `<span style="color:#7dd3fc;font-weight:800;">🐞 STACK:</span> ${stackPart}`
    + (k6Part ? ` <span style="color:#475569;">|</span> ${k6Part}` : "")
    + (trPart ? ` <span style="color:#475569;">|</span> ${trPart}` : "");
}

function updateLiveBadge() {
  renderLiveDebugTicker();
  const badge = document.getElementById("liveStatusBadge");
  const txt = document.getElementById("liveStatusText");
  badge.className = "status-badge";
  if (!state.livePolling) {
    txt.textContent = "Static Mode";
    return;
  }
  if (!state.liveOnline) {
    badge.classList.add("offline");
    txt.textContent = "Offline / Static Mode";
    return;
  }
  const L = state.live || {};
  if (L.emergencyStop) {
    badge.classList.add("estop");
    txt.textContent = `ESTOP · ${L.stopReason || "STOP"}`;
  } else {
    badge.classList.add("online");
    const tag = L.lastTag ? ` · ${L.lastTag}` : "";
    txt.textContent = L.active ? `LIVE · ${L.entrySkill || "active"}${tag}` : "LIVE · idle";
  }
}

async function pollV3CorridorTelemetry() {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 1200);
  try {
    const res = await fetch(getApiUrl("/api/v3/status"), { signal: ctrl.signal, cache: "no-store" });
    clearTimeout(timer);
    if (!res.ok) return;
    state.liveV3 = await res.json();
    renderCorridorHUD();
  } catch (_) {
    clearTimeout(timer);
  }
}

async function pollOnce() {
  // Query /api/v3/fsm/status first so full statusDictionary() fields (callCounts, recentTransitions) are included!
  const endpoints = ["/api/v3/fsm/status", "/api/v3/fsm/graph"];
  let lastErr = "unreachable";

  for (const ep of endpoints) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 1400);
    try {
      const res = await fetch(getApiUrl(ep), { signal: ctrl.signal, cache: "no-store" });
      clearTimeout(timer);
      if (!res.ok) {
        lastErr = `HTTP ${res.status} on ${ep}`;
        continue;
      }
      const json = await res.json();
      state.live = normalizeLivePayload(json);
      state.liveOnline = true;
      state.liveSource = ep;
      state.liveError = "";
      pollV3CorridorTelemetry();
      updateLiveBadge();
      if (state.layoutMode === "focus") {
        const nextSig = getActiveFocusStack().join(">");
        if (nextSig !== state.lastFocusSig) {
          state.lastFocusSig = nextSig;
          renderSVG();
          if (state.zoomMode === "fit") fitToContainer();
        } else {
          applyVisualStates();
        }
      } else {
        applyVisualStates();
      }
      if (!state.selectedNodeId && !state.selectedEdgeId) renderInspector();
      return;
    } catch (err) {
      clearTimeout(timer);
      lastErr = (err && err.name === "AbortError") ? "timeout" : "CORS / network unreachable";
    }
  }

  state.liveOnline = false;
  state.liveError = lastErr;
  updateLiveBadge();
  applyVisualStates();
  renderCorridorHUD();
  if (!state.selectedNodeId && !state.selectedEdgeId) renderInspector();
}

function toggleLivePoll() {
  const btn = document.getElementById("livePollBtn");
  state.livePolling = !state.livePolling;
  if (state.livePolling) {
    btn.classList.add("live-on");
    btn.textContent = "Stop Live Poll";
    pollOnce();
    state.pollTimer = setInterval(pollOnce, 850);
  } else {
    btn.classList.remove("live-on");
    btn.textContent = "Live Poll (127.0.0.1:8766)";
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = null;
    state.liveOnline = false;
    state.liveV3 = null;
    updateLiveBadge();
    applyVisualStates();
    renderCorridorHUD();
    if (!state.selectedNodeId && !state.selectedEdgeId) renderInspector();
  }
}

function highlightZoomPreset(tag) {
  document.querySelectorAll(".zoom-btn[data-zpct]").forEach(b => {
    b.classList.toggle("active", b.getAttribute("data-zpct") === String(tag));
  });
}

function fitToContainer() {
  const stage = document.getElementById("svgStage");
  const rect = stage ? stage.getBoundingClientRect() : { width: 1120, height: 780 };
  const cw = Math.max(320, rect.width || 1120);
  const ch = Math.max(260, rect.height || 780);
  const sidePad = 14;
  const topPad = 12;
  const bottomPad = 14;
  const availW = Math.max(220, cw - sidePad * 2);
  const availH = Math.max(180, ch - topPad - bottomPad);
  const lw = Math.max(320, CURRENT_LAYOUT.layoutW);
  const lh = Math.max(320, CURRENT_LAYOUT.layoutH);
  const fitZoom = clampNum(Math.min(availW / lw, availH / lh), 0.12, 1.35);
  state.zoom = fitZoom;
  state.panX = Math.round((cw - lw * fitZoom) / 2);
  state.panY = Math.round(topPad + (availH - lh * fitZoom) / 2);
  state.zoomMode = "fit";
  highlightZoomPreset("fit");
  applyViewportTransform();
}

function setLayoutMode(mode) {
  if (!["adaptive", "spine", "focus"].includes(mode)) return;
  state.layoutMode = mode;
  state.lastFocusSig = getActiveFocusStack().join(">");
  document.querySelectorAll(".layout-pill[data-layout-mode]").forEach(b => {
    b.classList.toggle("active", b.getAttribute("data-layout-mode") === mode);
  });
  renderSVG();
  fitToContainer();
}

function setZoomPreset(mode) {
  if (mode === "fit") {
    fitToContainer();
    return;
  }
  const stage = document.getElementById("svgStage");
  const rect = stage ? stage.getBoundingClientRect() : { width: 1120, height: 780 };
  const cw = Math.max(320, rect.width || 1120);
  const ch = Math.max(260, rect.height || 780);
  const pct = Number(mode) || 100;
  const nextZoom = clampNum(pct / 100, 0.30, 2.60);

  let focusX = CURRENT_LAYOUT.layoutW / 2;
  let focusY = CURRENT_LAYOUT.layoutH * 0.38;
  if (state.selectedNodeId && NODE_LAYOUT[state.selectedNodeId]) {
    const p = NODE_LAYOUT[state.selectedNodeId];
    focusX = p.x + p.w / 2;
    focusY = p.y + p.h / 2;
  } else if (state.live && Array.isArray(state.live.activeCallStack) && state.live.activeCallStack.length) {
    const leaf = state.live.activeCallStack[state.live.activeCallStack.length - 1];
    if (NODE_LAYOUT[leaf]) {
      focusX = NODE_LAYOUT[leaf].x + NODE_LAYOUT[leaf].w / 2;
      focusY = NODE_LAYOUT[leaf].y + NODE_LAYOUT[leaf].h / 2;
    }
  }
  state.zoom = nextZoom;
  state.panX = Math.round(cw / 2 - focusX * nextZoom);
  state.panY = (pct === 100 && !state.selectedNodeId)
    ? 14
    : Math.round((ch - 48) / 2 - focusY * nextZoom);
  state.zoomMode = String(pct);
  highlightZoomPreset(String(pct));
  applyViewportTransform();
}

function zoomAroundPoint(factor, clientX, clientY) {
  const stage = document.getElementById("svgStage");
  const rect = stage ? stage.getBoundingClientRect() : { left: 0, top: 0, width: 1120, height: 780 };
  const mx = (typeof clientX === "number") ? (clientX - rect.left) : (rect.width / 2);
  const my = (typeof clientY === "number") ? (clientY - rect.top) : ((rect.height - 48) / 2);
  const worldX = (mx - state.panX) / state.zoom;
  const worldY = (my - state.panY) / state.zoom;
  const nextZoom = clampNum(state.zoom * factor, 0.12, 2.65);
  state.panX = mx - worldX * nextZoom;
  state.panY = my - worldY * nextZoom;
  state.zoom = nextZoom;
  state.zoomMode = "free";
  highlightZoomPreset("");
  applyViewportTransform();
}

function toggleInspectorCollapsed(forceOpen) {
  const insp = document.getElementById("inspectorPane");
  const btn = document.getElementById("toggleInspectorBtn");
  const fsBtn = document.getElementById("fullscreenGraphBtn");
  if (!insp) return;
  const nextCollapsed = (typeof forceOpen === "boolean") ? !forceOpen : !insp.classList.contains("collapsed");
  insp.classList.toggle("collapsed", nextCollapsed);
  if (btn) {
    btn.textContent = nextCollapsed ? "⇤ 展開節點編輯器" : "⇥ 收合編輯器 / ⛶ 全螢幕圖譜";
    btn.classList.toggle("live-on", nextCollapsed);
  }
  if (fsBtn) {
    fsBtn.textContent = nextCollapsed ? "✕ 還原側欄" : "⛶ 全螢幕";
    fsBtn.classList.toggle("active", nextCollapsed);
  }
  requestAnimationFrame(() => {
    renderSVG();
    if (state.zoomMode === "fit") fitToContainer();
  });
}

function isInteractiveOverlayTarget(target) {
  if (!target || !target.closest) return false;
  return Boolean(
    target.closest(".svg-node")
    || target.closest(".svg-edge-group")
    || target.closest(".zoom-bar")
    || target.closest(".corridor-hud")
    || target.closest(".debug-ticker")
    || target.closest(".cg-toolbar")
  );
}

function setupPanZoomAndResize() {
  const stage = document.getElementById("svgStage");
  const DRAG_THRESHOLD_PX = 4;

  stage.addEventListener("wheel", (ev) => {
    if (ev.target.closest(".corridor-hud") || ev.target.closest(".debug-ticker")) return;
    ev.preventDefault();
    zoomAroundPoint(ev.deltaY > 0 ? 0.90 : 1.11, ev.clientX, ev.clientY);
  }, { passive: false });

  stage.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0 || isInteractiveOverlayTarget(ev.target)) return;
    state.dragSession = {
      active: true,
      moved: false,
      startX: ev.clientX,
      startY: ev.clientY,
      startPanX: state.panX,
      startPanY: state.panY,
    };
  });

  window.addEventListener("mousemove", (ev) => {
    if (!state.dragSession.active) return;
    const dx = ev.clientX - state.dragSession.startX;
    const dy = ev.clientY - state.dragSession.startY;
    if (!state.dragSession.moved && Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
    state.dragSession.moved = true;
    state.dragging = true;
    stage.classList.add("dragging");
    state.panX = state.dragSession.startPanX + dx;
    state.panY = state.dragSession.startPanY + dy;
    state.zoomMode = "free";
    highlightZoomPreset("");
    applyViewportTransform();
  });

  window.addEventListener("mouseup", () => {
    if (!state.dragSession.active) return;
    if (state.dragSession.moved) {
      state.suppressBgClick = true;
      setTimeout(() => { state.suppressBgClick = false; }, 60);
    }
    state.dragSession.active = false;
    state.dragging = false;
    stage.classList.remove("dragging");
  });

  // Single-finger touch pan support with 4px threshold
  stage.addEventListener("touchstart", (ev) => {
    if (ev.touches.length !== 1 || isInteractiveOverlayTarget(ev.target)) return;
    const t = ev.touches[0];
    state.dragSession = {
      active: true,
      moved: false,
      startX: t.clientX,
      startY: t.clientY,
      startPanX: state.panX,
      startPanY: state.panY,
    };
  }, { passive: true });

  stage.addEventListener("touchmove", (ev) => {
    if (!state.dragSession.active || ev.touches.length !== 1) return;
    const t = ev.touches[0];
    const dx = t.clientX - state.dragSession.startX;
    const dy = t.clientY - state.dragSession.startY;
    if (!state.dragSession.moved && Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
    ev.preventDefault();
    state.dragSession.moved = true;
    state.panX = state.dragSession.startPanX + dx;
    state.panY = state.dragSession.startPanY + dy;
    state.zoomMode = "free";
    highlightZoomPreset("");
    applyViewportTransform();
  }, { passive: false });

  stage.addEventListener("touchend", () => {
    state.dragSession.active = false;
    state.dragging = false;
    stage.classList.remove("dragging");
  });

  // Click empty background clears selection (unless just finished dragging >= 4px)
  stage.addEventListener("click", (ev) => {
    if (state.suppressBgClick) {
      state.suppressBgClick = false;
      return;
    }
    if (isInteractiveOverlayTarget(ev.target)) return;
    clearSelection();
  });

  // Double-click empty background auto-fits to current container size
  stage.addEventListener("dblclick", (ev) => {
    if (isInteractiveOverlayTarget(ev.target)) return;
    ev.preventDefault();
    fitToContainer();
  });

  // Layout mode switcher pill bar
  document.querySelectorAll(".layout-pill[data-layout-mode]").forEach(btn => {
    btn.addEventListener("click", () => setLayoutMode(btn.getAttribute("data-layout-mode")));
  });

  // Responsive ResizeObserver on graph viewport
  let lastObsW = 0, lastObsH = 0, resizeRaf = 0;
  const onViewportResize = (w, h) => {
    if (w < 120 || h < 120) return;
    const widthChanged = Math.abs(w - lastObsW) >= 4;
    const heightChanged = Math.abs(h - lastObsH) >= 4;
    if (!widthChanged && !heightChanged) return;
    lastObsW = w;
    lastObsH = h;
    if (widthChanged) renderSVG();
    if (state.zoomMode === "fit") fitToContainer();
    else applyViewportTransform();
  };
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (resizeRaf) cancelAnimationFrame(resizeRaf);
        resizeRaf = requestAnimationFrame(() => onViewportResize(Math.round(cr.width), Math.round(cr.height)));
      }
    });
    ro.observe(stage);
  } else {
    window.addEventListener("resize", () => {
      const r = stage.getBoundingClientRect();
      onViewportResize(Math.round(r.width), Math.round(r.height));
    });
  }

  document.getElementById("zoomInBtn").addEventListener("click", () => zoomAroundPoint(1.18));
  document.getElementById("zoomOutBtn").addEventListener("click", () => zoomAroundPoint(0.84));
  document.getElementById("zoomFitBtn").addEventListener("click", () => setZoomPreset("fit"));
  document.getElementById("zoom100Btn").addEventListener("click", () => setZoomPreset("100"));
  document.getElementById("zoom130Btn").addEventListener("click", () => setZoomPreset("130"));
  document.getElementById("zoom160Btn").addEventListener("click", () => setZoomPreset("160"));
  document.getElementById("toggleInspectorBtn").addEventListener("click", () => toggleInspectorCollapsed());
  document.getElementById("fullscreenGraphBtn").addEventListener("click", () => toggleInspectorCollapsed());
}

document.getElementById("baseUrlInput").value = DEFAULT_API_BASE;
document.getElementById("livePollBtn").addEventListener("click", toggleLivePoll);
document.getElementById("clearSelBtn").addEventListener("click", clearSelection);
document.getElementById("liveApplyBtn").addEventListener("click", liveApplyOverrides);
document.getElementById("loadLiveBtn").addEventListener("click", loadFromLiveServer);
document.getElementById("copyJsonBtn").addEventListener("click", copyOverridesJSON);
document.getElementById("resetDefaultBtn").addEventListener("click", resetOverridesToDefault);

renderHeaderStats();
renderSVG();
fitToContainer();
renderInspector();
setupPanZoomAndResize();
if (IS_SAME_ORIGIN_API) {
  loadFromLiveServer();
}
const _initParams = new URLSearchParams(window.location.search);
if (_initParams.get("node") && nodeById[_initParams.get("node")]) {
  selectNode(_initParams.get("node"));
}
window.addEventListener("message", (ev) => {
  if (ev && ev.data && ev.data.type === "selectFsmNode" && nodeById[ev.data.nodeId]) {
    selectNode(ev.data.nodeId);
  }
});
if (_initParams.get("autolive") === "1" && !state.livePolling) {
  toggleLivePoll();
}
</script>
</body>
</html>
"""
    return template.replace("__GRAPH_JSON__", graph_json_safe)


def run_self_test(
    graph: Dict[str, Any],
    html: str,
    json_path: Path,
    html_path: Path,
    artifact_path: Optional[Path],
) -> None:
    """Validate all 12 registered skills, GF rules K2-K6, 9 K6 stage masks, loop + call + return edges, toggles, and HTML Node Editor."""
    errors: List[str] = []

    for key in ("generatedAt", "nodes", "edges", "toggles", "defaultOverrides"):
        if key not in graph:
            errors.append(f"Missing top-level JSON key: {key}")

    ov = graph.get("defaultOverrides", {})
    for ov_key in ("version", "nodeParams", "stageMasks", "customConditions"):
        if ov_key not in ov:
            errors.append(f"defaultOverrides missing key: {ov_key}")
    if "switch_seat" not in (ov.get("nodeParams") or {}):
        errors.append("defaultOverrides.nodeParams missing 'switch_seat'")

    expected_skills = {
        "main_loop",
        "steal_and_sell_car",
        "steal_car",
        "opt_a_toggle_shield",
        "opt_a_driving_shield",
        "qte_lockpick",
        "k3_hotwire",
        "switch_seat",
        "set_paynspray_waypoint",
        "sell_car_menu",
        "qte_mash_square",
        "qte_prompt_guard",
    }
    sf_nodes = [n for n in graph["nodes"] if n.get("kind") == "sf"]
    actual_skills = {n["id"] for n in sf_nodes}
    if not expected_skills.issubset(actual_skills):
        errors.append(
            f"Missing core expected skills {sorted(expected_skills - actual_skills)} (got {len(sf_nodes)} skills)"
        )
    for n in sf_nodes:
        if n.get("tier") not in ("orchestrator", "domain", "atomic"):
            errors.append(f"Invalid tier for skill {n['id']}: {n.get('tier')}")
        if not n.get("file") or not isinstance(n.get("line"), int) or n["line"] <= 0:
            errors.append(f"Invalid file/line for skill {n['id']}: {n.get('file')}:{n.get('line')}")

    expected_core_guards = {
        "K2": "emergency_stop",
        "K3": "flag:k3NeedsHotwire",
        "K4": "emergency_stop",
        "K5": "emergency_stop",
        "K6": "action_mask",
    }
    gf_nodes = [n for n in graph["nodes"] if n.get("kind") == "gf"]
    gf_by_rule = {n.get("ruleId"): n for n in gf_nodes}
    for rid, exp_action in expected_core_guards.items():
        gn = gf_by_rule.get(rid)
        if not gn:
            errors.append(f"Missing required GF rule: {rid}")
            continue
        if gn.get("action") != exp_action:
            errors.append(f"GF rule {rid}: expected action '{exp_action}', got '{gn.get('action')}'")
        if not gn.get("condition") or not isinstance(gn.get("line"), int) or gn["line"] <= 0:
            errors.append(f"GF rule {rid}: missing condition or valid line number")

    masks = graph.get("stageActionMasks", {})
    expected_stages = (
        "door_prompt_triangle",
        "qte_lockpick",
        "qte_mash_circle",
        "qte_mash_square",
        "switch_seat",
        "driving",
        "map_waypoint",
        "sell_car_menu",
        "on_foot",
    )
    for req_stage in expected_stages:
        if req_stage not in masks:
            errors.append(f"GF K6 missing stage action mask '{req_stage}'")
    if "switch_seat" in masks:
        ss_btns = set(masks["switch_seat"].get("allowButtons") or [])
        if not ({"dpad_left", "dpad_right"} <= ss_btns):
            errors.append(f"GF K6 switch_seat stage mask expected dpad_left/dpad_right, got {sorted(ss_btns)}")

    # Verify explicit LOOP edges
    loop_by_node = {e["from"]: e for e in graph["edges"] if e.get("type") == "loop" and e.get("from") == e.get("to")}
    for must_loop in ("main_loop", "steal_and_sell_car", "opt_a_toggle_shield"):
        if must_loop not in loop_by_node:
            errors.append(f"Missing self-cycle 'loop' edge on '{must_loop}'")

    # Verify explicit CALL and paired RETURN edges
    call_pairs = {(e["from"], e["to"]): e for e in graph["edges"] if e.get("type") == "call"}
    ret_pairs = {(e["from"], e["to"]): e for e in graph["edges"] if e.get("type") == "return"}
    expected_calls = [
        ("main_loop", "steal_and_sell_car"),
        ("steal_and_sell_car", "steal_car"),
        ("steal_car", "qte_lockpick"),
        ("steal_car", "k3_hotwire"),
        ("steal_and_sell_car", "set_paynspray_waypoint"),
        ("steal_and_sell_car", "opt_a_toggle_shield"),
        ("steal_and_sell_car", "sell_car_menu"),
        ("steal_and_sell_car", "k3_hotwire"),
        ("opt_a_toggle_shield", "switch_seat"),
        ("opt_a_driving_shield", "switch_seat"),
    ]
    for src, dst in expected_calls:
        ce = call_pairs.get((src, dst))
        if not ce:
            errors.append(f"Missing SF->SF 'call' edge: {src} -> {dst}")
        elif not ce.get("callSites") or not ce.get("line"):
            errors.append(f"Call edge {src} -> {dst} missing line/callSites metadata")
        re_edge = ret_pairs.get((dst, src))
        if not re_edge:
            errors.append(f"Missing paired SF 'return' edge: {dst} -> {src}")
        elif not re_edge.get("outcomes") or not re_edge.get("label"):
            errors.append(f"Return edge {dst} -> {src} missing outcomes/label metadata")

    sf_gf_sources = {e["from"] for e in graph["edges"] if e.get("type") == "sf_to_gf"}
    if sf_gf_sources != actual_skills:
        errors.append(f"SF->GF enforcement missing skills: {sorted(actual_skills - sf_gf_sources)}")

    gf_sf_targets = {e["to"] for e in graph["edges"] if e.get("type") == "gf_to_sf" and e.get("from") == "gf_k3"}
    for must_target in ("steal_and_sell_car", "steal_car", "k3_hotwire"):
        if must_target not in gf_sf_targets:
            errors.append(f"Missing GF K3 -> SF feedback edge to '{must_target}'")

    toggle_keys = {t["key"] for t in graph["toggles"]}
    for must_toggle in (
        "upperHoodShield",
        "crashCutBrake",
        "phantomL2Filter",
        "oodCaution",
        "throttleFloor",
        "blockVehicleBailout",
        "bumperUnstuck",
        "doorLockpickQTE",
        "breakWindowFallback",
        "hotwireK3",
        "sellCarMenu",
    ):
        if must_toggle not in toggle_keys:
            errors.append(f"Missing rule toggle '{must_toggle}'")

    if re.search(r"https?://(cdn\.|unpkg\.|cdnjs\.|fonts\.googleapis\.com)", html, re.IGNORECASE):
        errors.append("HTML viewer contains forbidden external CDN URL")
    if 'viewBox="0 0 1860' in html or "const SVG_W = 1860" in html:
        errors.append("HTML viewer still contains legacy static 1860px single-row layout")
    for required_token in (
        '<svg id="callGraphSvg"',
        "svg-header-legend",
        "📐 自適應階層",
        "🧬 縱向脊柱",
        "🎯 聚焦執行中",
        "ResizeObserver",
        "panX",
        "panY",
        "maxCols",
        "━━► CALL",
        "┈┈► RETURN",
        "↺ LOOP",
        "/api/v3/fsm/status",
        "/api/v3/fsm/graph",
        "/api/v3/fsm/overrides",
        "switch_seat",
        "matchScore",
        "recentTransitions",
        "callCounts",
        "takeoverActConf",
        "100% SF 接管",
        "stageMasks",
        "customConditions",
        "corridorDepth9",
        "corridorRoad9",
        "Live Apply",
    ):
        if required_token not in html:
            errors.append(f"HTML viewer missing required interactive editor feature: {required_token}")

    if not json_path.is_file():
        errors.append(f"JSON file not written: {json_path}")
    else:
        parsed_disk = json.loads(json_path.read_text(encoding="utf-8"))
        if len(parsed_disk.get("nodes", [])) != len(graph["nodes"]):
            errors.append("On-disk JSON node count mismatch")
    if not html_path.is_file() or html_path.stat().st_size < 10000:
        errors.append(f"HTML file missing or unexpectedly small: {html_path}")
    if artifact_path is not None and (
        not artifact_path.is_file() or artifact_path.read_bytes() != html_path.read_bytes()
    ):
        errors.append(f"Artifact HTML copy missing or not byte-identical: {artifact_path}")

    # Strict deterministic geometry overlap check via Node.js across ALL modes & viewports
    node_bin = shutil.which("node")
    if node_bin:
        geom_js = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const mData = html.match(/const GRAPH_DATA = (\{[\s\S]*?\});\n/);
if (!mData) throw new Error("GRAPH_DATA missing");
const GRAPH_DATA = JSON.parse(mData[1]);
const mFn = html.match(/const HAS_MAIN_LOOP =[\s\S]*?(?=function applyViewportTransform)/);
if (!mFn) throw new Error("Layout engine section missing");
const document = { getElementById: () => null };
const window = { location: { protocol: "http:", port: "8766", origin: "http://127.0.0.1:8766" } };
const ALL_STAGES = ["driving","on_foot","door_prompt_triangle","qte_lockpick","qte_mash_circle","qte_mash_square","switch_seat","map_waypoint","sell_car_menu"];
function normalizeOverrides(x) { return x || {version:1,nodeParams:{},stageMasks:{},customConditions:[]}; }
eval(mFn[0] + `
function segHitsRect(p1, p2, r) {
  const rx1 = r.x + 3, ry1 = r.y + 3, rx2 = r.x + r.w - 3, ry2 = r.y + r.h - 3;
  for (let s = 1; s < 20; s++) {
    const t = s / 20;
    const x = p1.x + (p2.x - p1.x) * t;
    const y = p1.y + (p2.y - p1.y) * t;
    if (x > rx1 && x < rx2 && y > ry1 && y < ry2) return true;
  }
  return false;
}
const fails = [];
for (const mode of ["adaptive", "spine", "focus"]) {
  for (const [cw, ch] of [[420, 600], [900, 600], [1280, 800], [1600, 960]]) {
    state.layoutMode = mode;
    const L = computeResponsiveLayout(cw, ch, mode);
    const edges = buildAllEdgeGeometries(L);
    const rects = Object.entries(NODE_LAYOUT).map(([id, r]) => ({id, ...r}));
    let nodeOv = 0, minH = Infinity, minV = Infinity;
    for (let i = 0; i < rects.length; i++) {
      for (let j = i + 1; j < rects.length; j++) {
        const a = rects[i], b = rects[j];
        const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
        const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        if (ox > 0 && oy > 0) nodeOv++;
        if (oy > 0) minH = Math.min(minH, Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w)));
        if (ox > 0) minV = Math.min(minV, Math.max(b.y - (a.y + a.h), a.y - (b.y + b.h)));
      }
    }
    let pillNode = 0, pillPill = 0, pathCross = 0;
    const pills = [];
    for (const g of edges) {
      if (g.pill) pills.push({ id: g.edge.id, x: g.pill.cx - g.pill.w/2, y: g.pill.cy - g.pill.h/2, w: g.pill.w, h: g.pill.h });
      let hit = null;
      if (g.pts && g.pts.length >= 2) {
        for (let k = 0; k < g.pts.length - 1 && !hit; k++) {
          for (const n of rects) {
            if (n.id === g.edge.from || n.id === g.edge.to) continue;
            if (segHitsRect(g.pts[k], g.pts[k + 1], n)) { hit = n.id; break; }
          }
        }
      } else {
        const m = g.d.match(/M\s*([-\\d.]+)\s+([-\\d.]+)\s+C\s*([-\\d.]+)\s+([-\\d.]+),\s*([-\\d.]+)\s+([-\\d.]+),\s*([-\\d.]+)\s+([-\\d.]+)/);
        if (m) {
          const [,x0,y0,x1,y1,x2,y2,x3,y3] = m.map(Number);
          for (let s = 1; s < 24 && !hit; s++) {
            const t = s / 24;
            const px = cubicPt(x0,x1,x2,x3,t), py = cubicPt(y0,y1,y2,y3,t);
            for (const n of rects) {
              if (n.id === g.edge.from || n.id === g.edge.to) continue;
              if (px > n.x + 3 && px < n.x + n.w - 3 && py > n.y + 3 && py < n.y + n.h - 3) { hit = n.id; break; }
            }
          }
        }
      }
      if (hit) pathCross++;
    }
    for (const p of pills) {
      for (const n of rects) {
        if (Math.min(p.x + p.w, n.x + n.w) - Math.max(p.x, n.x) > 0 && Math.min(p.y + p.h, n.y + n.h) - Math.max(p.y, n.y) > 0) pillNode++;
      }
    }
    for (let i = 0; i < pills.length; i++) {
      for (let j = i + 1; j < pills.length; j++) {
        const a = pills[i], b = pills[j];
        if (Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) > 0 && Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) > 0) pillPill++;
      }
    }
    if (nodeOv > 0 || minH < 28 || minV < 56 || pillNode > 0 || pillPill > 0 || pathCross > 0) {
      fails.push(mode + "@" + cw + "x" + ch + ": nodeOv=" + nodeOv + " minH=" + minH + " minV=" + minV + " pillNode=" + pillNode + " pillPill=" + pillPill + " pathCross=" + pathCross);
    }
  }
}
if (fails.length) {
  console.error(fails.join("\\n"));
  process.exit(1);
}
console.log("GEOM_ZERO_OVERLAP_PASS (3 modes x 4 viewports = 12/12, minH>=28, minV>=56, 0 node/pill/path overlaps)");
`);
"""
        proc = subprocess.run([node_bin, "-e", geom_js, str(html_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            errors.append(f"HTML geometry zero-overlap assertion failed:\n{proc.stderr.strip() or proc.stdout.strip()}")
        else:
            print(proc.stdout.strip())

    if errors:
        print("SELF-TEST FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)

    s = graph["summary"]
    rules_str = ",".join(n["ruleId"] for n in gf_nodes)
    print(
        f"SELF-TEST PASS: {s['skillCount']} SF skills, {s['guardCount']} GF rules ({rules_str}), "
        f"{s['stageMaskCount']} K6 stage masks, {s['loopEdgeCount']} LOOP edges, "
        f"{s['callEdgeCount']} CALL edges ({s['sfToSfCallSiteCount']} call sites), "
        f"{s['returnEdgeCount']} RETURN edges, {s['sfToGfEdgeCount']} SF->GF enforcement edges, "
        f"{s['gfToSfEdgeCount']} GF->SF feedback edges, {s['toggleCount']} toggles, "
        f"{s['totalNodes']} total nodes, {s['totalEdges']} total edges, Node Editor OK."
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PS5AIStudio Minimal Core v0.1 FSM Call Graph JSON + HTML.")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="Path to PS5AIStudio repo root")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Output JSON path (default: <repo-root>/config/fsm/fsm_call_graph.json)",
    )
    parser.add_argument(
        "--html-out",
        type=Path,
        default=None,
        help="Output HTML path (default: <repo-root>/world_model/v3_live_audit/fsm_call_graph.html)",
    )
    parser.add_argument(
        "--artifact-html",
        type=str,
        default=str(DEFAULT_ARTIFACT_HTML),
        help="Artifact copy path for HTML viewer (pass empty string to skip)",
    )
    parser.add_argument("--self-test", action="store_true", help="Run comprehensive self-test assertions after generation")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    fsm_dir = repo_root / "config" / "fsm"
    json_out = (args.json_out or (fsm_dir / "fsm_call_graph.json")).resolve()
    html_out = (args.html_out or (repo_root / "world_model" / "v3_live_audit" / "fsm_call_graph.html")).resolve()
    artifact_html = Path(args.artifact_html).resolve() if str(args.artifact_html or "").strip() else None

    graph = parse_fsm_directory(fsm_dir, repo_root)
    html = generate_html(graph)

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html, encoding="utf-8")

    if artifact_html is not None:
        artifact_html.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(html_out, artifact_html)

    s = graph["summary"]
    print(f"Wrote JSON:     {json_out}")
    print(f"Wrote HTML:     {html_out}")
    if artifact_html is not None:
        print(f"Wrote Artifact: {artifact_html}")
    print(
        f"Graph stats:    nodes={s['totalNodes']} (SF={s['skillCount']}, GF={s['guardCount']}, IO={s['ioNodeCount']}), "
        f"edges={s['totalEdges']} (SF->SF={s['sfToSfEdgeCount']}/{s['sfToSfCallSiteCount']} sites, "
        f"SF->GF={s['sfToGfEdgeCount']}, GF->SF={s['gfToSfEdgeCount']}), "
        f"stageMasks={s['stageMaskCount']}, toggles={s['toggleCount']}"
    )

    if args.self_test:
        run_self_test(graph, html, json_out, html_out, artifact_html)


if __name__ == "__main__":
    main()
