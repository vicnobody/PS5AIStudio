#!/usr/bin/env python3
"""
BEV V3 Offline Crash Forensic Explainability Benchmark (`eval_bev_v3_crash_forensics.py`)
=========================================================================================

Answers Vic's core engineering question quantitatively on REAL recorded GTA VI crashes:
  "Can offline BEV testing causally explain WHY a crash happened?"

Reads `bev_v3_crash_manifest.json` (6 primary local incidents + supplemental E235 c07 dark-wall
bay miss = 7 tri-modally verified real crashes), runs IDENTICAL real `VisionV31_ConvNeXtFemto.mlmodelc`
ANE inference on `[t_impact - 5.0s, t_impact + 1.0s]` (2.0s warm-up + 3.0s pre-impact forensic window),
and compares:
  - `V2 Baseline (82f2265)`
  - `V3 Full (P1 Minimap + P2 2D Kalman/TTC + P3 Dynamic Pitch & Log-Odds)`

For EVERY crash, computes strictly data-driven forensic metrics (zero manual hardcoding):
  1. Commanded trajectory arc clearance (`lx -> kappa_cmd`) vs best safe BEV escape arc
  2. Pre-impact warning lead-time (`firstWarnLeadMs`, anti-flicker `sustainedWarnLeadMs`, `warnDuty2sPct`)
  3. Pillar #2 Kalman `minTTC` (seconds) + closing velocity `(vx, vy)` + predictive `1.0s` DWA blocks
  4. Live controller response (`r2`, `l2`, `lx`, `pos`) during the pre-impact window
  5. Counterfactual stopping-distance physics (`d_stop` vs `d_avail`)
  6. Deterministic causal attribution:
       - `CONTROLLER_IGNORED_BEV_WARNING`
       - `PERCEPTION_BLINDSPOT_FIXED_BY_V3`
       - `PERCEPTION_BLINDSPOT_NEEDS_P4_DAV2`
       - `MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION`

Strict Isolation:
  - NEVER touches `config/fsm/`, `Sources/`, `Tests/`, or `v40_sprint_dataset/`.
  - Outputs ONLY to `hud_review/bev_v3_exp/` and coordinator artifact dir `bev_v3_exp/`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import coremltools as ct
import cv2
import numpy as np

# Ensure repo-local imports work cleanly regardless of cwd
_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_bev_v3_geom as geom


# ---------------------------------------------------------------------------
# Forensic Physics & Attribution Thresholds
# ---------------------------------------------------------------------------
WARMUP_BEFORE_WINDOW_SEC = 2.0
PRE_IMPACT_EVAL_SEC = 3.0
POST_IMPACT_TAIL_SEC = 1.0
DECISION_SNAPSHOT_LEAD_SEC = 0.80  # visual proof snapshot at t_impact - 0.80s
WARN_CMD_CLEAR_THRESH_M = 2.60     # commanded arc blocked <= 2.60m ahead
WARN_TTC_THRESH_SEC = 2.00         # Pillar #2 Kalman TTC danger alert
BRAKE_DECEL_MPS2 = 7.5             # realistic GTA vehicle braking deceleration
CONTROLLER_REACT_SEC = 0.15        # control loop + actuator reaction latency
CURVATURES_7 = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]


def _extract_ctrl(row: Dict[str, Any]) -> Dict[str, Any]:
    """Extract live controller action `(r2, l2, lx, pos)` from `.actions.jsonl` row."""
    act = row.get("appliedAction")
    if not isinstance(act, dict):
        act = row.get("action") if isinstance(row.get("action"), dict) else {}
    r2 = float(act.get("r2") if act.get("r2") is not None else (row.get("r2") or 0.0))
    l2 = float(act.get("l2") if act.get("l2") is not None else (row.get("l2") or 0.0))
    lx = float(act.get("lx") if act.get("lx") is not None else (row.get("lx") or 0.0))
    pos = str(row.get("pos") or row.get("fsmNode") or row.get("node") or "")
    if not pos or pos == "unknown":
        tag_str = str(act.get("tag") or row.get("fsmTag") or "")
        m_pos = re.search(r"pos:([A-Za-z0-9_]+)", tag_str)
        if m_pos:
            pos = m_pos.group(1)
        elif "neural_passthrough" in tag_str:
            pos = "neural_passthrough"
        else:
            pos = "unknown"
    live_bev = row.get("bev25cm") if isinstance(row.get("bev25cm"), dict) else None
    audio = row.get("audio") if isinstance(row.get("audio"), dict) else {}
    crash_imp = float(audio.get("crashImpact") or 0.0)
    return {
        "r2": r2,
        "l2": l2,
        "lx": lx,
        "pos": pos,
        "crashImpact": crash_imp,
        "liveBevFwdM": float(live_bev["bestFwdClearM"]) if (live_bev and live_bev.get("bestFwdClearM") is not None) else None,
        "liveBevStatic": int(live_bev["staticCells"]) if (live_bev and live_bev.get("staticCells") is not None) else None,
        "liveBevDyn": int(live_bev["dynCells"]) if (live_bev and live_bev.get("dynCells") is not None) else None,
    }


def _cmd_arc_idx(lx: float) -> int:
    return int(np.clip(round((float(np.clip(lx, -1.0, 1.0)) + 1.0) * 3.0), 0, 6))


def _compute_warn_metrics(trace: List[Dict[str, Any]], t_impact: float) -> Dict[str, Any]:
    """Compute pre-impact lead-time (`ms`), sustained anti-flicker lead-time, duty cycle, TTC, and escape margin."""
    pre = [x for x in trace if (t_impact - PRE_IMPACT_EVAL_SEC) <= x["t"] <= t_impact]
    last2 = [x for x in trace if (t_impact - 2.0) <= x["t"] <= t_impact]
    last1 = [x for x in trace if (t_impact - 1.0) <= x["t"] <= t_impact]
    last05 = [x for x in trace if (t_impact - 0.5) <= x["t"] <= t_impact]

    if not pre:
        return {
            "firstWarnLeadMs": 0,
            "sustainedWarnLeadMs": 0,
            "warnDutyLast2sPct": 0.0,
            "warnDutyLast1sPct": 0.0,
            "warnDutyLast0p5sPct": 0.0,
            "meanCmdClearLast1p5sM": 5.5,
            "meanBestClearLast1p5sM": 5.5,
            "meanFrontStaticMaxLast1p5s": 0.0,
            "minTtcPreImpactSec": 99.0,
            "ttcWarnLeadMs": 0,
            "predDwaBlockedFrames": 0,
            "maxConfirmedTracks": 0,
            "meanPitchDeg": 0.0,
            "meanMinimapConf": 0.0,
        }

    # First warning lead time (earliest frame in [t_impact - 3.0s, t_impact])
    first_warn_t = None
    for x in pre:
        if x["warn"]:
            first_warn_t = x["t"]
            break
    first_lead_ms = int(round((t_impact - first_warn_t) * 1000.0)) if first_warn_t is not None else 0

    # Sustained (anti-flicker) warning lead time: earliest t_s such that >= 60% of frames in [t_s, t_impact] warned
    # AND >= 30% of final 1.0s warned (allows genuine pre-impact lock like inc6 even if driver jerks away at t-0.25s,
    # while still blocking single-frame flicker 2.9s earlier from faking a 2900ms lead!)
    last1_duty = float(np.mean([x["warn"] for x in last1])) if last1 else 0.0
    last05_duty = float(np.mean([x["warn"] for x in last05])) if last05 else 0.0
    sustained_t = None
    if last1_duty >= 0.30 or last05_duty >= 0.40:
        for i in range(len(pre)):
            if not pre[i]["warn"]:
                continue
            rem = pre[i:]
            if float(np.mean([r["warn"] for r in rem])) >= 0.60:
                sustained_t = pre[i]["t"]
                break
    sustained_lead_ms = int(round((t_impact - sustained_t) * 1000.0)) if sustained_t is not None else 0

    # TTC-specific warning lead time (both full 3.0s window AND critical final 1.5s pre-impact window)
    ttc_t = None
    for x in pre:
        if x["ttcWarn"]:
            ttc_t = x["t"]
            break
    ttc_lead_ms = int(round((t_impact - ttc_t) * 1000.0)) if ttc_t is not None else 0
    last15 = [x for x in trace if (t_impact - 1.5) <= x["t"] <= t_impact]
    ttc_warn_last1p5s = any(x["ttcWarn"] for x in last15)
    min_ttc_last1p5s = min((x["minTtcSec"] for x in last15), default=99.0)
    min_ttc = min((x["minTtcSec"] for x in pre), default=99.0)
    return {
        "firstWarnLeadMs": first_lead_ms,
        "sustainedWarnLeadMs": sustained_lead_ms,
        "warnDutyLast2sPct": round(100.0 * float(np.mean([x["warn"] for x in last2])), 1) if last2 else 0.0,
        "warnDutyLast1sPct": round(100.0 * last1_duty, 1),
        "warnDutyLast0p5sPct": round(100.0 * last05_duty, 1),
        "meanCmdClearLast1p5sM": round(float(np.mean([x["cmdClearM"] for x in last15])), 2) if last15 else 5.5,
        "meanBestClearLast1p5sM": round(float(np.mean([x["bestFwdClearM"] for x in last15])), 2) if last15 else 5.5,
        "meanBestRevClearLast1p5sM": round(float(np.mean([x["bestRevClearM"] for x in last15])), 2) if last15 else 4.0,
        "meanFrontStaticMaxLast1p5s": round(float(np.mean([x["frontStaticMax"] for x in last15])), 3) if last15 else 0.0,
        "minTtcPreImpactSec": round(min_ttc, 2) if min_ttc <= geom.KF_TTC_MAX_SEC else 99.0,
        "minTtcLast1p5sSec": round(min_ttc_last1p5s, 2) if min_ttc_last1p5s <= geom.KF_TTC_MAX_SEC else 99.0,
        "ttcWarnLast1p5s": bool(ttc_warn_last1p5s),
        "ttcWarnLeadMs": ttc_lead_ms,
        "predDwaBlockedFrames": int(sum(1 for x in pre if x["cmdPredBlocked"])),
        "maxConfirmedTracks": int(max((x["numTracks"] for x in pre), default=0)),
        "meanPitchDeg": round(float(np.mean([x["pitchDeg"] for x in pre])), 2),
        "meanMinimapConf": round(float(np.mean([x["mmConf"] for x in pre])), 3),
    }


def _attribute_crash(
    v2_m: Dict[str, Any],
    v3_m: Dict[str, Any],
    ctrl_pre: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Deterministic First-Principles Causal Attribution Engine.
    Never reads `expectedAttributionHypothesis` — derives verdict purely from measured V2, V3, and controller physics!
    """
    v2_lead = v2_m["sustainedWarnLeadMs"]
    v3_lead = v3_m["sustainedWarnLeadMs"]
    v2_duty = v2_m["warnDutyLast2sPct"]
    v3_duty = v3_m["warnDutyLast2sPct"]
    v3_duty1 = v3_m["warnDutyLast1sPct"]
    v3_ttc = v3_m["minTtcPreImpactSec"]
    r2_mean = ctrl_pre["meanR2Last1p5s"]
    l2_mean = ctrl_pre["meanL2Last1p5s"]
    v_pre = max(0.5, ctrl_pre["meanSpeedMpsLast1p5s"])

    # Stopping distance counterfactual physics
    d_stop_m = v_pre * CONTROLLER_REACT_SEC + (v_pre * v_pre) / (2.0 * BRAKE_DECEL_MPS2)
    d_avail_v2_m = v_pre * (v2_lead / 1000.0)
    d_avail_v3_m = v_pre * (v3_lead / 1000.0)

    # Determine whether live controller was actively accelerating into the obstacle (ignoring warning) vs coasting/evading
    controller_pushed_throttle = (r2_mean >= 0.15) and (l2_mean < 0.10)
    escape_arc_existed_v3 = (v3_m["meanBestClearLast1p5sM"] >= v3_m["meanCmdClearLast1p5sM"] + 0.8) or (v3_m["meanBestRevClearLast1p5sM"] >= 2.0)

    v2_warned_strongly = (v2_lead >= 600) and (v2_duty >= 50.0)
    v3_warned_strongly = (v3_lead >= 600) and (v3_duty >= 45.0 or v3_duty1 >= 55.0)
    # Strict critical-window check: require TTC alert INSIDE the final 1.5s (not an unrelated passing car 2.6s earlier!)
    v3_had_critical_ttc = bool(v3_m.get("ttcWarnLast1p5s", False)) and (v3_m.get("minTtcLast1p5sSec", 99.0) <= 2.0)
    v3_gained_lead = ((v3_lead - v2_lead) >= 350 and v3_duty1 >= 30.0) or ((v3_duty - v2_duty) >= 25.0 and v3_duty1 >= 30.0) or (v3_had_critical_ttc and not v2_warned_strongly)

    # 4-Class First-Principles Causal Verdict
    if v2_warned_strongly and controller_pushed_throttle:
        verdict = "CONTROLLER_IGNORED_BEV_WARNING"
        primary_layer = "CONTROL_EXECUTION"
        explanation = (
            f"V2 warned strongly ({v2_lead}ms lead, {v2_duty:.0f}% 2s duty; V3 lead={v3_lead}ms, minTTC={v3_ttc:.2f}s, "
            f"predBlocks={v3_m['predDwaBlockedFrames']}), yet `{ctrl_pre['dominantPos']}` kept pushing throttle "
            f"r2={r2_mean:.2f} with l2={l2_mean:.2f} because BEV was shadow-only."
        )
        recommended_fix = "Wire BEV V3 DWA arc veto + AEB brake directly into `corridor_sf_drive` & `final_garage_homing`."
    elif (not v2_warned_strongly) and (v3_warned_strongly or v3_gained_lead):
        verdict = "PERCEPTION_BLINDSPOT_FIXED_BY_V3"
        primary_layer = "PERCEPTION_V2_BLINDSPOT_CURED_BY_V3"
        pillars_helped = []
        if v3_m["meanFrontStaticMaxLast1p5s"] > v2_m["meanFrontStaticMaxLast1p5s"] + 0.12 or (v3_duty1 - v2_m["warnDutyLast1sPct"]) >= 30.0:
            pillars_helped.append("P1_Minimap+P3_LogOdds")
        if v3_had_critical_ttc or v3_m["predDwaBlockedFrames"] > 0:
            pillars_helped.append(f"P2_Kalman(minTTC={v3_m['minTtcLast1p5sSec']:.2f}s,predBlocks={v3_m['predDwaBlockedFrames']})")
        if not pillars_helped:
            pillars_helped.append("P3_Pitch+LogOdds")
        explanation = (
            f"V2 Baseline was weak/blind (sustainedLead={v2_lead}ms, 2s duty={v2_duty:.0f}%), whereas BEV V3 "
            f"newly locked onto the hazard via {' + '.join(pillars_helped)} (V3 sustainedLead={v3_lead}ms, "
            f"2s duty={v3_duty:.0f}%, 1s duty={v3_duty1:.0f}%)."
        )
        recommended_fix = f"Deploy BEV V3 ({', '.join(pillars_helped)}) on M4 Metal + connect AEB/arc-veto."
    elif (not v3_warned_strongly) and (not v3_had_critical_ttc) and (v3_duty1 < 25.0) and (v3_ttc <= 2.0 and v3_m["firstWarnLeadMs"] >= 1500):
        # Early oncoming/dynamic track spotted 2-3s before impact, then lost during sudden side intrusion or thin-pole coast!
        verdict = "MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION"
        primary_layer = "LATE_SIDE_INTRUSION_OR_COASTING"
        explanation = (
            f"V3 spotted an early approaching vehicle (minTTC={v3_ttc:.2f}s at t-{v3_m['ttcWarnLeadMs']}ms), "
            f"but the final 1.0s hazard (`{ctrl_pre['dominantPos']}`, r2={r2_mean:.2f}) fell outside front camera FOV "
            f"or below monocular thin-obstacle depth resolution (V3 1s duty={v3_duty1:.0f}%)."
        )
        recommended_fix = "Combine Pillar #4 DAV2 depth with 360-deg side-flank awareness & predictive Kalman AEB."
    elif (not v3_warned_strongly) and (not v3_had_critical_ttc) and (v3_duty1 < 30.0):
        verdict = "PERCEPTION_BLINDSPOT_NEEDS_P4_DAV2"
        primary_layer = "PERCEPTION_MONOCULAR_DEPTH_LIMIT"
        explanation = (
            f"Both V2 (sustainedLead={v2_lead}ms, 1s duty={v2_m['warnDutyLast1sPct']:.0f}%) and V3 P1-P3 "
            f"(sustainedLead={v3_lead}ms, 1s duty={v3_duty1:.0f}%) lacked lock on this low-contrast / "
            f"thin / indoor obstacle (current VisionV31 DPT depth blindness)."
        )
        recommended_fix = "Upgrade depth backbone to Pillar #4 (`VisionV31_DAV2` metric depth distillation) + fuse into BEV V3 Log-Odds."
    else:
        verdict = "MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION"
        primary_layer = "DYNAMIC_INTERACTION_AND_LATE_EVASION"
        explanation = (
            f"Dynamic multi-agent interaction or coasting state (`{ctrl_pre['dominantPos']}`, r2={r2_mean:.2f}): "
            f"V2 lead={v2_lead}ms ({v2_duty:.0f}%), V3 lead={v3_lead}ms ({v3_duty:.0f}%, minTTC={v3_ttc:.2f}s, "
            f"predBlocks={v3_m['predDwaBlockedFrames']})."
        )
        recommended_fix = "Enable Pillar #2 predictive Kalman DWA + proactive AEB/evasion when minTTC < 1.5s."

    # Counterfactual outcome estimate (strictly tied to critical-window warning!)
    if verdict == "PERCEPTION_BLINDSPOT_NEEDS_P4_DAV2":
        counterfactual = "NEEDS_P4_DAV2_DEPTH"
    elif verdict == "MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION" and v3_duty1 < 25.0:
        counterfactual = "NEEDS_P4_DAV2_OR_360_SENSOR"
    elif (d_avail_v3_m >= d_stop_m) or (v3_lead >= 600 and escape_arc_existed_v3) or (v3_had_critical_ttc and v3_m["ttcWarnLeadMs"] >= 500):
        counterfactual = "AVOIDABLE_BY_V3_AEB_OR_STEER"
    elif v3_lead >= 250 or v3_duty1 >= 30.0:
        counterfactual = "MITIGATED_IMPACT_SPEED"
    else:
        counterfactual = "NEEDS_P4_DAV2_OR_360_SENSOR"

    return {
        "verdict": verdict,
        "primaryLayer": primary_layer,
        "counterfactualOutcome": counterfactual,
        "leadTimeGainMs": v3_lead - v2_lead,
        "firstWarnGainMs": v3_m["firstWarnLeadMs"] - v2_m["firstWarnLeadMs"],
        "dutyGainLast2sPct": round(v3_duty - v2_duty, 1),
        "physicsStoppingCheck": {
            "preImpactSpeedMps": round(v_pre, 2),
            "requiredStopDistM": round(d_stop_m, 2),
            "v2AvailStopDistM": round(d_avail_v2_m, 2),
            "v3AvailStopDistM": round(d_avail_v3_m, 2),
            "escapeArcAvailableV3": bool(escape_arc_existed_v3),
        },
        "explanation": explanation,
        "recommendedFix": recommended_fix,
    }


def _render_forensic_bev_mini(
    grid: geom.BEVV3ConfigurableGrid,
    sinfo: Dict[str, Any],
    cmd_idx: int,
    label: str,
    sub1: str,
    sub2: str,
    badge_text: Optional[str] = None,
    badge_bgr: Tuple[int, int, int] = (50, 175, 95),
    tile_w: int = 440,
    tile_h: int = 340,
) -> np.ndarray:
    canvas = np.full((tile_h, tile_w, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, 52), (26, 33, 44), -1)
    cv2.putText(canvas, label, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, sub1, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 225, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, sub2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (215, 225, 235), 1, cv2.LINE_AA)

    cell_px = 5
    map_sz = geom.GRID_N * cell_px  # 240x240
    bx0 = 14
    by0 = 60

    cell_bgr = np.full((geom.GRID_N, geom.GRID_N, 3), (24, 29, 36), dtype=np.uint8)
    if grid.use_p1:
        mb = grid.mm_bldg > 0.35
        if mb.any():
            cell_bgr[mb] = (95, 58, 52)
        mr = grid.mm_road > 0.45
        if mr.any():
            cell_bgr[mr] = (52, 62, 52)
        mg = grid.mm_gps > 0.35
        if mg.any():
            cell_bgr[mg] = (180, 175, 45)

    rm = grid.road_free > 0.25
    if rm.any():
        a = np.clip(grid.road_free[rm] * 0.40, 0.0, 0.40)
        cell_bgr[rm, 0] = (cell_bgr[rm, 0] * (1 - a) + 95 * a).astype(np.uint8)
        cell_bgr[rm, 1] = (cell_bgr[rm, 1] * (1 - a) + 55 * a).astype(np.uint8)
        cell_bgr[rm, 2] = (cell_bgr[rm, 2] * (1 - a) + 92 * a).astype(np.uint8)

    sm = grid.static_occ > 0.28
    if sm.any():
        a = np.clip((grid.static_occ[sm] - 0.20) / 0.80, 0.15, 1.0)
        cell_bgr[sm, 0] = (cell_bgr[sm, 0] * (1 - a) + 45 * a).astype(np.uint8)
        cell_bgr[sm, 1] = (cell_bgr[sm, 1] * (1 - a) + 52 * a).astype(np.uint8)
        cell_bgr[sm, 2] = (cell_bgr[sm, 2] * (1 - a) + 245 * a).astype(np.uint8)

    dm = grid.dyn_occ > 0.25
    if dm.any():
        a = np.clip(grid.dyn_occ[dm], 0.25, 1.0)
        cell_bgr[dm, 0] = (cell_bgr[dm, 0] * (1 - a) + 35 * a).astype(np.uint8)
        cell_bgr[dm, 1] = (cell_bgr[dm, 1] * (1 - a) + 185 * a).astype(np.uint8)
        cell_bgr[dm, 2] = (cell_bgr[dm, 2] * (1 - a) + 255 * a).astype(np.uint8)

    map_img = cv2.resize(cell_bgr, (map_sz, map_sz), interpolation=cv2.INTER_NEAREST)
    for g_i in range(0, geom.GRID_N + 1, 8):
        pos = g_i * cell_px
        if pos < map_sz:
            cv2.line(map_img, (0, pos), (map_sz, pos), (48, 56, 68), 1)
            cv2.line(map_img, (pos, 0), (pos, map_sz), (48, 56, 68), 1)

    def m_to_px(lat_m: float, fwd_m: float) -> Tuple[int, int]:
        px = int(round(((lat_m + geom.LAT_HALF_M) / geom.CELL_M) * cell_px))
        py = int(round(((geom.FWD_MAX_M - fwd_m) / geom.CELL_M) * cell_px))
        return px, py

    # Draw 7 forward arcs (highlight LIVE COMMANDED ARC in bright magenta/white!)
    for arc in sinfo["arcs"]:
        pts = arc["pts"]
        if len(pts) < 2:
            continue
        p_px = np.array([m_to_px(x, y) for x, y in pts], dtype=np.int32)
        if arc["idx"] == cmd_idx:
            col_a, th = (255, 60, 255), 3  # bright magenta = actual live commanded path!
        elif arc["best"]:
            col_a, th = (255, 255, 40), 2  # cyan = BEV recommended escape arc
        elif arc.get("pred_blocked"):
            col_a, th = (40, 140, 255), 2
        elif not arc["blocked"] and arc["clear_m"] >= 4.0:
            col_a, th = (80, 225, 95), 1
        else:
            col_a, th = (60, 65, 235), 1
        cv2.polylines(map_img, [p_px], False, col_a, th, cv2.LINE_AA)

    # Kalman velocity vectors + TTC tags
    for tr in sinfo["tracks"]:
        tx, ty = float(tr["x"]), float(tr["y"])
        vx, vy = float(tr["vx"]), float(tr["vy"])
        p0 = m_to_px(tx, ty)
        p1 = m_to_px(tx + vx * 0.5, ty + vy * 0.5)
        col_v = (40, 80, 255) if tr["ttcSec"] < 2.0 else (255, 230, 50)
        cv2.circle(map_img, p0, 3, col_v, -1)
        if math.hypot(vx, vy) >= 0.8:
            cv2.arrowedLine(map_img, p0, p1, col_v, 2, tipLength=0.35)
        if tr["ttcSec"] <= 3.5:
            cv2.putText(map_img, f"{tr['ttcSec']:.1f}s", (max(2, p0[0] - 12), max(10, p0[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col_v, 1, cv2.LINE_AA)

    # Ego footprint
    ex0, ey0 = m_to_px(-geom.EGO_HALF_W_M, geom.EGO_HALF_L_M)
    ex1, ey1 = m_to_px(geom.EGO_HALF_W_M, -geom.EGO_HALF_L_M)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (45, 70, 95), -1)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (245, 250, 255), 2)

    canvas[by0 : by0 + map_sz, bx0 : bx0 + map_sz] = map_img
    cv2.rectangle(canvas, (bx0 - 1, by0 - 1), (bx0 + map_sz, by0 + map_sz), (95, 110, 130), 1)

    # Right-side diagnostic legend box (`x=264..432`)
    rx0 = 264
    cv2.rectangle(canvas, (rx0, by0), (tile_w - 8, by0 + map_sz), (24, 30, 40), -1)
    cv2.rectangle(canvas, (rx0, by0), (tile_w - 8, by0 + map_sz), (65, 80, 100), 1)
    cmd_arc = sinfo["arcs"][cmd_idx]
    ttc_s = f"{sinfo['min_ttc_sec']:.2f}s" if sinfo["min_ttc_sec"] <= geom.KF_TTC_MAX_SEC else "SAFE"
    diag = [
        ("MAGENTA=Cmd Arc", (255, 120, 255)),
        ("CYAN=Best Safe", (255, 255, 80)),
        ("ORANGE=Pred1s", (60, 165, 255)),
        ("", (0, 0, 0)),
        (f"CmdClr: {cmd_arc['clear_m']:.2f}m", (255, 140, 140) if cmd_arc["clear_m"] <= WARN_CMD_CLEAR_THRESH_M else (140, 245, 160)),
        (f"BestClr: {sinfo['best_fwd_clear_m']:.2f}m", (200, 235, 255)),
        (f"RevClr: {sinfo['best_rev_clear_m']:.2f}m", (220, 180, 245)),
        (f"FrontMax: {sinfo['front_static_max']:.2f}", (235, 220, 200)),
        (f"Tracks: {len(sinfo['tracks'])}", (200, 230, 250)),
        (f"MinTTC: {ttc_s}", (70, 90, 255) if sinfo["min_ttc_sec"] <= 2.0 else (150, 240, 180)),
        (f"Pitch: {sinfo['pitch_deg']:+.1f}d", (190, 210, 235)),
        (f"mmConf: {sinfo['mm_conf']:.2f}", (190, 210, 235)),
    ]
    for di, (txt, col) in enumerate(diag):
        if txt:
            cv2.putText(canvas, txt, (rx0 + 6, by0 + 18 + di * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)

    # Bottom Verdict Badge Strip (`y=306..334`) — crisp fit, zero clipping!
    if badge_text:
        cv2.rectangle(canvas, (14, 306), (tile_w - 8, 332), badge_bgr, -1)
        cv2.putText(canvas, badge_text[:68], (18, 323), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (15, 20, 25), 1, cv2.LINE_AA)
    return canvas


def _render_video_col(
    bgr: np.ndarray,
    inc_idx: int,
    inc_title: str,
    t_snap: float,
    t_impact: float,
    ctrl_snap: Dict[str, Any],
    cause_short: str,
    verdict: str,
    tile_w: int = 480,
    tile_h: int = 340,
) -> np.ndarray:
    canvas = np.full((tile_h, tile_w, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, 52), (26, 33, 44), -1)
    cv2.putText(canvas, f"{inc_idx}/7 {inc_title[:48]}", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 250, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"t={t_snap:.2f}s (t_impact={t_impact:.2f}s, dt={t_snap-t_impact:+.2f}s)", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (155, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Live Ctrl: {ctrl_snap['pos']} | r2={ctrl_snap['r2']:.2f} l2={ctrl_snap['l2']:.2f} lx={ctrl_snap['lx']:+.2f}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 210, 140), 1, cv2.LINE_AA)

    vid = cv2.resize(bgr, (456, 256), interpolation=cv2.INTER_AREA)
    canvas[58 : 58 + 256, 12 : 12 + 456] = vid
    cv2.rectangle(canvas, (12, 58), (468, 314), (80, 95, 115), 1)
    cv2.putText(canvas, cause_short[:70], (12, 331), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (205, 218, 232), 1, cv2.LINE_AA)
    return canvas


def run_forensics(args: argparse.Namespace) -> Dict[str, Any]:
    repo_root = pathlib.Path(args.repo_root).resolve()
    manifest_path = pathlib.Path(args.manifest).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    artifact_dir = pathlib.Path(args.artifact_dir).resolve()
    geom._ensure_safe_out_dir(out_dir)
    geom._ensure_safe_out_dir(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    incidents: List[Dict[str, Any]] = list(manifest.get("incidents", []))

    # Include supplemental E235 c07 dark-wall bay miss if local scratch MP4 exists!
    e235_mp4 = pathlib.Path(args.e235_mp4).resolve() if args.e235_mp4 else None
    for supp in manifest.get("supplementalDriveOnlyIncidents", []):
        if e235_mp4 and e235_mp4.is_file() and pathlib.Path(supp["jsonlPath"]).is_file():
            incidents.append({
                "id": supp["id"],
                "title": "E235 c07 2m Right of Open Pay 'n' Spray Bay Dark-Wall Pin",
                "category": "dark_concrete_wall_monocular_depth_inversion",
                "lighting": "daytime_shaded_alley_glowing_bay",
                "vehicle": "Karin Sedan",
                "epoch": 235,
                "hasLiveBev25cm": False,
                "mp4Path": str(e235_mp4),
                "jsonlPath": supp["jsonlPath"],
                "t_impact_sec": float(supp["t_impact_sec"]),
                "windowSec": supp["windowSec"],
                "crashCause": supp["crashCause"],
                "expectedAttributionHypothesis": "perception_blindspot_dark_wall_fixed_by_p1_minimap",
                "targetPillars": ["P1_minimap_prior", "P3_log_odds_occupancy", "P4_dav2_metric_depth"],
            })

    vision_path = repo_root / "world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc"
    assert vision_path.exists(), f"Missing VisionV31 model: {vision_path}"
    vision = ct.models.CompiledMLModel(str(vision_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

    incident_reports: List[Dict[str, Any]] = []
    sheet_rows: List[np.ndarray] = []

    verdict_colors = {
        "CONTROLLER_IGNORED_BEV_WARNING": (85, 220, 255),        # gold/amber
        "PERCEPTION_BLINDSPOT_FIXED_BY_V3": (110, 235, 130),     # crisp green
        "PERCEPTION_BLINDSPOT_NEEDS_P4_DAV2": (125, 150, 255),   # coral/red
        "MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION": (245, 185, 110),  # sky blue
    }

    for inc_i, inc in enumerate(incidents, start=1):
        mp4_p = pathlib.Path(inc["mp4Path"])
        jsonl_p = pathlib.Path(inc["jsonlPath"])
        assert mp4_p.is_file() and jsonl_p.is_file(), f"Missing files for {inc['id']}: {mp4_p} / {jsonl_p}"

        t_impact = float(inc["t_impact_sec"])
        t_eval_start = max(0.0, t_impact - PRE_IMPACT_EVAL_SEC - WARMUP_BEFORE_WINDOW_SEC)
        t_eval_end = t_impact + POST_IMPACT_TAIL_SEC
        t_snap_target = max(t_eval_start + 0.5, t_impact - DECISION_SNAPSHOT_LEAD_SEC)

        ts_j, rows_j = geom._load_jsonl_aligned(jsonl_p)
        cap = cv2.VideoCapture(str(mp4_p))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        f_start = max(0, int(round(t_eval_start * src_fps)))
        f_end = min(total_f, int(round(t_eval_end * src_fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

        cached: List[Dict[str, Any]] = []
        t0 = time.time()
        for fi in range(f_start, f_end):
            ok, bgr = cap.read()
            if not ok:
                break
            t_vid = fi / src_fps
            row = geom._lookup_row(ts_j, rows_j, t_vid)
            rgb_in = cv2.cvtColor(cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            vout = vision.predict({"image": rgb_in.transpose(2, 0, 1)[None, ...].astype(np.float16)})
            cached.append({
                "t": t_vid,
                "bgr": bgr,
                "row": row,
                "ctrl": _extract_ctrl(row),
                "depth": np.asarray(vout["depth"], dtype=np.float32)[0, 0],
                "sem_logits": np.asarray(vout["sem_logits"], dtype=np.float32)[0],
                "cam_pose": np.asarray(vout["cam_pose"], dtype=np.float32)[0],
                "det_hm_logits": np.asarray(vout["det_hm_logits"], dtype=np.float32)[0],
                "det_wh": np.asarray(vout["det_wh"], dtype=np.float32)[0],
            })
        cap.release()
        dt = 1.0 / src_fps

        # Run V2 Baseline vs V3 Full on IDENTICAL real VisionV31 tensors
        traces: Dict[str, List[Dict[str, Any]]] = {"v2": [], "v3": []}
        snap_data: Dict[str, Any] = {}
        for mode, u1, u2, u3 in (("v2", False, False, False), ("v3", True, True, True)):
            grid = geom.BEVV3ConfigurableGrid(use_p1_minimap=u1, use_p2_kalman=u2, use_p3_pitch_logodds=u3)
            best_snap_dt = 1e9
            for cf in cached:
                sinfo = grid.step(
                    cf["bgr"], cf["depth"], cf["sem_logits"], cf["cam_pose"],
                    cf["det_hm_logits"], cf["det_wh"], cf["row"], dt=dt,
                )
                ctrl = cf["ctrl"]
                c_idx = _cmd_arc_idx(ctrl["lx"])
                cmd_arc = sinfo["arcs"][c_idx]
                cmd_clear = float(cmd_arc["clear_m"])
                cmd_pred_blk = bool(cmd_arc.get("pred_blocked", False))
                # Objective BEV hazard warning on commanded trajectory:
                cmd_blocked = (cmd_clear <= WARN_CMD_CLEAR_THRESH_M) or (abs(ctrl["lx"]) <= 0.35 and sinfo["front_static_max"] >= 0.45)
                ttc_warn = (sinfo["min_ttc_sec"] <= WARN_TTC_THRESH_SEC) or cmd_pred_blk
                warn = cmd_blocked or ttc_warn

                traces[mode].append({
                    "t": cf["t"],
                    "vMps": float(sinfo["v_mps"]),
                    "cmdIdx": c_idx,
                    "cmdClearM": cmd_clear,
                    "bestFwdClearM": float(sinfo["best_fwd_clear_m"]),
                    "bestRevClearM": float(sinfo["best_rev_clear_m"]),
                    "frontStaticMax": float(sinfo["front_static_max"]),
                    "minTtcSec": float(sinfo["min_ttc_sec"]),
                    "numTracks": len(sinfo["tracks"]),
                    "cmdBlocked": cmd_blocked,
                    "cmdPredBlocked": cmd_pred_blk,
                    "ttcWarn": ttc_warn,
                    "warn": warn,
                    "pitchDeg": float(sinfo["pitch_deg"]),
                    "mmConf": float(sinfo["mm_conf"]),
                    "r2": ctrl["r2"],
                    "l2": ctrl["l2"],
                    "lx": ctrl["lx"],
                    "pos": ctrl["pos"],
                    "liveBevFwdM": ctrl["liveBevFwdM"],
                })

                if abs(cf["t"] - t_snap_target) < best_snap_dt:
                    best_snap_dt = abs(cf["t"] - t_snap_target)
                    # Snapshot shallow copies of grid maps for clean visual rendering
                    g_copy = geom.BEVV3ConfigurableGrid(use_p1_minimap=u1, use_p2_kalman=u2, use_p3_pitch_logodds=u3)
                    g_copy.static_occ = grid.static_occ.copy()
                    g_copy.dyn_occ = grid.dyn_occ.copy()
                    g_copy.water_occ = grid.water_occ.copy()
                    g_copy.road_free = grid.road_free.copy()
                    g_copy.mm_bldg = grid.mm_bldg.copy()
                    g_copy.mm_road = grid.mm_road.copy()
                    g_copy.mm_gps = grid.mm_gps.copy()
                    snap_data[mode] = {
                        "t": cf["t"],
                        "bgr": cf["bgr"],
                        "ctrl": ctrl,
                        "cmdIdx": c_idx,
                        "grid": g_copy,
                        "sinfo": sinfo,
                    }

        v2_m = _compute_warn_metrics(traces["v2"], t_impact)
        v3_m = _compute_warn_metrics(traces["v3"], t_impact)

        # Pre-impact live controller statistics (`[t_impact - 1.5s, t_impact]`)
        pre15 = [x for x in traces["v3"] if (t_impact - 1.5) <= x["t"] <= t_impact]
        pos_counts: Dict[str, int] = {}
        for x in pre15:
            pos_counts[x["pos"]] = pos_counts.get(x["pos"], 0) + 1
        dom_pos = max(pos_counts.items(), key=lambda kv: kv[1])[0] if pos_counts else "unknown"
        live_fwd_vals = [x["liveBevFwdM"] for x in pre15 if x["liveBevFwdM"] is not None]
        ctrl_pre = {
            "dominantPos": dom_pos,
            "meanR2Last1p5s": round(float(np.mean([x["r2"] for x in pre15])), 3) if pre15 else 0.0,
            "meanL2Last1p5s": round(float(np.mean([x["l2"] for x in pre15])), 3) if pre15 else 0.0,
            "meanAbsLxLast1p5s": round(float(np.mean([abs(x["lx"]) for x in pre15])), 3) if pre15 else 0.0,
            "meanSpeedMpsLast1p5s": round(float(np.mean([x["vMps"] for x in pre15])), 2) if pre15 else 0.0,
            "liveBevV2MeanFwdM": round(float(np.mean(live_fwd_vals)), 2) if live_fwd_vals else None,
        }

        attrib = _attribute_crash(v2_m, v3_m, ctrl_pre)
        incident_reports.append({
            "id": inc["id"],
            "title": inc["title"],
            "category": inc["category"],
            "lighting": inc["lighting"],
            "tImpactSec": t_impact,
            "evaluatedFrames": len(cached),
            "crashCause": inc["crashCause"],
            "liveControllerPreImpact": ctrl_pre,
            "v2Baseline": v2_m,
            "v3Full": v3_m,
            "causalAttribution": attrib,
        })

        # Render 3-column forensic row (`480 + 440 + 440 = 1360 px` wide)
        sv2 = snap_data["v2"]
        sv3 = snap_data["v3"]
        col1 = _render_video_col(
            sv3["bgr"], inc_i, inc["title"], sv3["t"], t_impact, sv3["ctrl"],
            inc["crashCause"], attrib["verdict"],
        )
        col2 = _render_forensic_bev_mini(
            sv2["grid"], sv2["sinfo"], sv2["cmdIdx"],
            "V2 Baseline (82f2265)",
            f"SustLead={v2_m['sustainedWarnLeadMs']}ms | First={v2_m['firstWarnLeadMs']}ms",
            f"WarnDuty 2s={v2_m['warnDutyLast2sPct']:.0f}% 1s={v2_m['warnDutyLast1sPct']:.0f}% | TTC=N/A",
            badge_text=f"V2: {'WARNED' if v2_m['sustainedWarnLeadMs'] >= 600 else 'WEAK/BLIND'} (stopAvail={attrib['physicsStoppingCheck']['v2AvailStopDistM']:.1f}m / req {attrib['physicsStoppingCheck']['requiredStopDistM']:.1f}m)",
            badge_bgr=(140, 215, 255) if v2_m["sustainedWarnLeadMs"] >= 600 else (120, 120, 165),
        )
        short_v = {
            "CONTROLLER_IGNORED_BEV_WARNING": "CTRL_IGNORED_BEV",
            "PERCEPTION_BLINDSPOT_FIXED_BY_V3": "V2_BLIND_FIXED_BY_V3",
            "PERCEPTION_BLINDSPOT_NEEDS_P4_DAV2": "NEEDS_P4_DAV2",
            "MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION": "LATE_SIDE_OR_SQUEEZE",
        }.get(attrib["verdict"], attrib["verdict"])
        col3 = _render_forensic_bev_mini(
            sv3["grid"], sv3["sinfo"], sv3["cmdIdx"],
            "V3 Full (P1 Minimap + P2 Kalman + P3 LogOdds)",
            f"SustLead={v3_m['sustainedWarnLeadMs']}ms ({attrib['leadTimeGainMs']:+d}ms) | First={v3_m['firstWarnLeadMs']}ms",
            f"WarnDuty 2s={v3_m['warnDutyLast2sPct']:.0f}% 1s={v3_m['warnDutyLast1sPct']:.0f}% | MinTTC={v3_m['minTtcPreImpactSec']:.2f}s",
            badge_text=f"{short_v} -> {attrib['counterfactualOutcome']}",
            badge_bgr=verdict_colors.get(attrib["verdict"], (180, 220, 240)),
        )
        sheet_rows.append(np.concatenate([col1, col2, col3], axis=1))
        print(
            f"[Forensics {inc_i}/{len(incidents)}] {inc['id']:42s} | "
            f"V2 lead={v2_m['sustainedWarnLeadMs']:4d}ms ({v2_m['warnDutyLast2sPct']:4.0f}%) -> "
            f"V3 lead={v3_m['sustainedWarnLeadMs']:4d}ms ({v3_m['warnDutyLast2sPct']:4.0f}%, TTC={v3_m['minTtcPreImpactSec']:4.2f}s) | "
            f"{attrib['verdict']} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    # Save visual forensic contact sheet (`1360 x (340*N)`)
    sheet_img = np.concatenate(sheet_rows, axis=0)
    sheet_out = out_dir / "bev_v3_crash_forensics_sheet.png"
    cv2.imwrite(str(sheet_out), sheet_img)
    shutil.copy2(sheet_out, artifact_dir / "bev_v3_crash_forensics_sheet.png")

    # Aggregate forensic summary table
    verdict_hist: Dict[str, int] = {}
    outcome_hist: Dict[str, int] = {}
    for r in incident_reports:
        v = r["causalAttribution"]["verdict"]
        o = r["causalAttribution"]["counterfactualOutcome"]
        verdict_hist[v] = verdict_hist.get(v, 0) + 1
        outcome_hist[o] = outcome_hist.get(o, 0) + 1

    mean_v2_lead = round(float(np.mean([r["v2Baseline"]["sustainedWarnLeadMs"] for r in incident_reports])), 1)
    mean_v3_lead = round(float(np.mean([r["v3Full"]["sustainedWarnLeadMs"] for r in incident_reports])), 1)
    mean_v2_first = round(float(np.mean([r["v2Baseline"]["firstWarnLeadMs"] for r in incident_reports])), 1)
    mean_v3_first = round(float(np.mean([r["v3Full"]["firstWarnLeadMs"] for r in incident_reports])), 1)
    mean_v2_duty2 = round(float(np.mean([r["v2Baseline"]["warnDutyLast2sPct"] for r in incident_reports])), 1)
    mean_v3_duty2 = round(float(np.mean([r["v3Full"]["warnDutyLast2sPct"] for r in incident_reports])), 1)

    report = {
        "schemaVersion": 1,
        "experiment": "bev_v3_offline_crash_forensic_explainability",
        "realVisionV31Used": True,
        "syntheticOverlaysUsed": False,
        "manifestPath": str(manifest_path),
        "totalIncidentsEvaluated": len(incident_reports),
        "outputs": {
            "forensicsSheetPng": str(sheet_out),
            "artifactForensicsSheetPng": str(artifact_dir / "bev_v3_crash_forensics_sheet.png"),
        },
        "summary": {
            "meanV2SustainedLeadMs": mean_v2_lead,
            "meanV3SustainedLeadMs": mean_v3_lead,
            "meanSustainedLeadGainMs": round(mean_v3_lead - mean_v2_lead, 1),
            "meanV2FirstWarnLeadMs": mean_v2_first,
            "meanV3FirstWarnLeadMs": mean_v3_first,
            "meanV2WarnDuty2sPct": mean_v2_duty2,
            "meanV3WarnDuty2sPct": mean_v3_duty2,
            "verdictBreakdown": verdict_hist,
            "counterfactualOutcomeBreakdown": outcome_hist,
        },
        "incidents": incident_reports,
    }

    rep_out = out_dir / "bev_v3_crash_forensics_report.json"
    rep_out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    shutil.copy2(rep_out, artifact_dir / "bev_v3_crash_forensics_report.json")
    print("\n=== BEV V3 CRASH FORENSIC SUMMARY ===")
    print(json.dumps(report["summary"], indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="BEV V3 Offline Crash Forensic Explainability Benchmark")
    ap.add_argument("--repo-root", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
    ap.add_argument("--manifest", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_v3_crash_manifest.json")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_v3_exp")
    ap.add_argument("--artifact-dir", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp")
    ap.add_argument("--e235-mp4", default="/Users/hsucw/.gemini/antigravity/brain/33e04cb5-c872-45f7-816b-13e0d7218830/scratch/e235_bay_tmp.mp4")
    args = ap.parse_args()
    run_forensics(args)


if __name__ == "__main__":
    main()
