#!/usr/bin/env python3
"""
PS5 AI Studio — Web API Simulation & Closed-Loop Mission Orchestrator (:8766)
=============================================================================
Fast, deterministic, zero-VLM one-command mission helpers built on the public
`:8766` HTTP Web Controller & V3 APIs:
  - `GET /help?format=json`
  - `GET /api/v3/status`
  - `GET /api/frame.jpg`
  - `POST /api/control` & `POST /api/control/release`
  - `POST /api/v3/config` (enforcing `vlmAssistEnabled: false`)
  - `POST /api/v3/goal`
  - `POST /api/v3/fsm/load` & `POST /api/v3/fsm/stop`
  - `POST /api/v3/clip/record`, `GET /api/v3/clip/status`, `POST /api/v3/clip/stop`
  - `POST /api/action` (`connect`, `stop_ai`, etc.)

Subcommands:
  1. `preflight`
     Read-only connectivity & API capability check (zero controller inputs).
  2. `waypoint-paynspray [--record --duration 15 --fps 30]`
     Executes the verified zero-VLM Pause -> 地圖 -> 載具 -> 給點顏色噴漆店 -> #1 nearest
     -> cross -> options sequence, optionally recording a 30 FPS native clip named
     `YYYYMMDD_HHMM_waypoint_paynspray.mp4` simultaneously.
  3. `batch-trial --count N --duration 35 --fps 30 --label-prefix ...`
     Runs N consecutive 30 FPS exploration trials cleanly: auto-reconnects when
     `connected == false`, enforces `vlmAssistEnabled: false`, auto-names every clip
     `YYYYMMDD_HHMM_<meaning>.mp4`, and prints a crisp per-trial summary table
     (`s1State` counts, `fsmTag` breakdown, `divergenceFrames`, `namedMp4Path`).
  4. `closed-loop-drive --duration 30 --fps 30 --entry opt_a_toggle_shield`
     Starts a 30 FPS native clip recording while monitoring `GET /api/v3/status`:
     - Auto-detects `s1State == "menu"` (Pay 'n' Spray entry) + captures `/api/frame.jpg`
       (and optionally stops cleanly via `--stop-on-menu`).
     - Auto-detects stuck state (`motionEma < 0.3`) and fires a bounded Web Controller
       unstuck recovery maneuver via `POST /api/control`.
  5. `gps-drive --duration 45 --fps 30 --label gps_drive_pns`
     10 Hz closed-loop `/api/control` GPS-following driver (`stepMode: false`, zero AI/FSM U-turns,
     zero `triangle` bailouts!) blending `navSteerAux` + `roadCenterX` + `upperHoodLCR` obstacle
     avoidance + automatic reverse unstuck while recording a 30 FPS clip (`YYYYMMDD_HHMM_<label>.mp4`),
     auto-stopping cleanly on `s1State == "menu"` or arrival.

Examples:
  python3 world_model/v3_live_audit/web_sim_mission.py --self-test
  python3 world_model/v3_live_audit/web_sim_mission.py preflight
  python3 world_model/v3_live_audit/web_sim_mission.py waypoint-paynspray --record --duration 15 --fps 30
  python3 world_model/v3_live_audit/web_sim_mission.py batch-trial --count 3 --duration 35 --fps 30 --label-prefix overnight_pns
  python3 world_model/v3_live_audit/web_sim_mission.py closed-loop-drive --duration 30 --fps 30 --entry opt_a_toggle_shield --stop-on-menu
  python3 world_model/v3_live_audit/web_sim_mission.py gps-drive --duration 45 --fps 30 --label gps_drive_pns
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import re
import socketserver
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from golden_save_ab_runner import (  # noqa: E402
    DEFAULT_FPS,
    DEFAULT_SETTLE_SEC,
    build_waypoint_nearest_paynspray_steps,
    ensure_named_mp4_copy,
    extract_native_clip_result,
    format_named_mp4_filename,
    is_native_clip_done,
    load_save_slot,
    resolve_fixture_slot,
)

DEFAULT_BASE_URL = "http://127.0.0.1:8766"

# Default Minimal Core v0.1 script load orders per registered entry skill
DEFAULT_SCRIPTS_BY_ENTRY: Dict[str, List[str]] = {
    "opt_a_toggle_shield": ["rule_toggles.js", "opt_a_toggle_shield.js"],
    "opt_a_driving_shield": ["opt_a_driving_shield.js"],
    "qte_lockpick": ["rule_toggles.js", "qte_lockpick.js"],
    "qte_mash_square": ["qte_mash_square.js"],
    "qte_prompt_guard": ["qte_prompt_guard.js"],
    "steal_car": ["rule_toggles.js", "qte_lockpick.js", "steal_car.js"],
    "k3_hotwire": ["rule_toggles.js", "qte_lockpick.js", "steal_car.js"],
    "set_paynspray_waypoint": ["rule_toggles.js", "steal_and_sell_car.js"],
    "sell_car_menu": ["rule_toggles.js", "steal_and_sell_car.js"],
    "steal_and_sell_car": [
        "rule_toggles.js",
        "qte_lockpick.js",
        "steal_car.js",
        "opt_a_toggle_shield.js",
        "steal_and_sell_car.js",
    ],
}

NON_DRIVING_STUCK_EXEMPT_STATES = frozenset(
    {"menu", "map", "loading", "cutscene", "busted"}
)

ANTI_THEFT_EV_OCR_KEYWORDS = (
    "爬出",
    "自動防衛",
    "手動控制已被停用",
    "防盜機制",
    "盜竊行為",
    "anti-theft",
    "manual control disabled",
)


def detect_anti_theft_ev_ocr(status: Dict[str, Any]) -> str:
    """Return matched OCR substring if `v3LiveOCRSample` indicates GTA VI's autonomous anti-theft EV trap."""
    samples = status.get("v3LiveOCRSample")
    if not isinstance(samples, list):
        return ""
    for item in samples:
        txt = str(item or "")
        low = txt.lower()
        for kw in ANTI_THEFT_EV_OCR_KEYWORDS:
            if kw in txt or kw in low:
                return f"{kw} ({txt[:48]})"
    return ""


def parse_turn_banner_ocr(status: Dict[str, Any]) -> Tuple[float, str, bool]:
    """
    Parse GTA VI minimap turn-by-turn OCR text from `v3LiveOCRSample` (0ms cost inside `/api/v3/status`):
      - `右轉` (+0.55 when <= 120 英尺/ft/m or imminent, +0.20 when <= 220)
      - `左轉` (-0.55 when <= 120 英尺/ft/m or imminent, -0.20 when <= 220)
      - `迴轉` (-0.85)
      - Also flags `燃料即將耗盡` (low/out of fuel warning).
    Returns `(turn_bias, turn_label, low_fuel_warning)`.
    """
    samples = status.get("v3LiveOCRSample")
    if not isinstance(samples, list) or not samples:
        return 0.0, "", False
    joined = " ".join(str(x or "") for x in samples)
    low_fuel = ("燃料即將耗盡" in joined) or ("燃料不足" in joined) or ("low fuel" in joined.lower())

    dist_val: Optional[float] = None
    m_dist = re.search(r"(\d+(?:\.\d+)?)\s*(英尺|公尺|ft|m)\b", joined, flags=re.IGNORECASE)
    if m_dist:
        try:
            dist_val = float(m_dist.group(1))
        except ValueError:
            dist_val = None

    if "迴轉" in joined or "u-turn" in joined.lower():
        return -0.85, "ocr_uturn", low_fuel
    if "右轉" in joined or "turn right" in joined.lower():
        if dist_val is None or dist_val <= 120.0:
            return 0.58, "ocr_turn_right", low_fuel
        if dist_val <= 220.0:
            return 0.22, "ocr_prep_right", low_fuel
    if "左轉" in joined or "turn left" in joined.lower():
        if dist_val is None or dist_val <= 120.0:
            return -0.58, "ocr_turn_left", low_fuel
        if dist_val <= 220.0:
            return -0.22, "ocr_prep_left", low_fuel
    return 0.0, "", low_fuel


def resolve_scripts_for_entry(entry: str, explicit_scripts: Optional[List[str]] = None) -> List[str]:
    if explicit_scripts:
        return list(explicit_scripts)
    if entry in DEFAULT_SCRIPTS_BY_ENTRY:
        return list(DEFAULT_SCRIPTS_BY_ENTRY[entry])
    return [f"{entry}.js"]


class MissionAPI:
    """Zero-dependency HTTP client for PS5 AI Studio `:8766` public APIs."""

    def __init__(self, base: str = DEFAULT_BASE_URL, timeout: float = 6.0) -> None:
        self.base = base.rstrip("/")
        self.timeout = float(timeout)

    def get_json(self, path: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.base + path,
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def post_json(self, path: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def get_bytes(self, path: str, timeout: Optional[float] = None) -> bytes:
        with urllib.request.urlopen(self.base + path, timeout=timeout or self.timeout) as resp:
            return resp.read()

    def get_help(self, topic: str = "") -> Dict[str, Any]:
        path = f"/help/{topic.strip('/')}?format=json" if topic else "/help?format=json"
        try:
            return self.get_json(path)
        except Exception as exc:
            return {"ok": False, "error": str(exc), "path": path}

    def get_status(self) -> Dict[str, Any]:
        return self.get_json("/api/v3/status")

    def capture_frame_jpeg(self, save_path: Optional[Path] = None) -> Dict[str, Any]:
        try:
            data = self.get_bytes("/api/frame.jpg")
            is_jpeg = len(data) >= 2 and data[:2] == b"\xff\xd8"
            saved_str = ""
            if save_path is not None and data:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_bytes(data)
                saved_str = str(save_path)
            return {
                "ok": bool(data),
                "bytes": len(data),
                "isJpeg": is_jpeg,
                "path": saved_str,
            }
        except Exception as exc:
            return {"ok": False, "bytes": 0, "isJpeg": False, "path": "", "error": str(exc)}

    def post_control(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.post_json("/api/control", payload)

    def release_control(self) -> Dict[str, Any]:
        try:
            return self.post_json("/api/control/release", {})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def set_config(self, vlm_assist: bool = False, **extra: Any) -> Dict[str, Any]:
        body: Dict[str, Any] = {"vlmAssistEnabled": bool(vlm_assist)}
        body.update(extra)
        return self.post_json("/api/v3/config", body)

    def set_goal(self, goal: str) -> Dict[str, Any]:
        return self.post_json("/api/v3/goal", {"goal": goal})

    def load_fsm(
        self,
        scripts: List[str],
        entry_skill: str,
        entry_cfg: Optional[Dict[str, Any]] = None,
        active: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        return self.post_json(
            "/api/v3/fsm/load",
            {
                "scriptPaths": list(scripts),
                "entrySkill": entry_skill,
                "entryCfg": dict(entry_cfg or {}),
                "active": bool(active),
                "dryRun": bool(dry_run),
            },
        )

    def stop_fsm(self) -> Dict[str, Any]:
        try:
            return self.post_json("/api/v3/fsm/stop", {})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def action(self, name: str) -> Dict[str, Any]:
        return self.post_json("/api/action", {"action": name})

    def start_clip_record(
        self,
        duration_sec: float,
        fps: int,
        label: str,
        sample_mode: str = "audit",
        step_mode: bool = False,
    ) -> Dict[str, Any]:
        return self.post_json(
            "/api/v3/clip/record",
            {
                "durationSec": float(duration_sec),
                "fps": int(fps),
                "label": str(label),
                "sampleMode": str(sample_mode),
                "stepMode": bool(step_mode),
            },
        )

    def get_clip_status(self) -> Dict[str, Any]:
        return self.get_json("/api/v3/clip/status")

    def stop_clip_record(self) -> Dict[str, Any]:
        return self.post_json("/api/v3/clip/stop", {})

    def ensure_connected(
        self,
        auto_reconnect: bool = True,
        timeout_sec: float = 15.0,
        poll_sec: float = 0.5,
    ) -> Tuple[Dict[str, Any], bool]:
        """Verify PS5 Remote Play session is connected; auto-reconnect via `/api/action` if needed."""
        st = self.get_status()
        if st.get("connected"):
            return st, False
        if not auto_reconnect:
            raise RuntimeError(f"PS5 session disconnected (connected=false) and --no-reconnect set: {st}")

        self.action("connect")
        deadline = time.monotonic() + max(0.5, timeout_sec)
        while time.monotonic() < deadline:
            time.sleep(max(0.02, poll_sec))
            st = self.get_status()
            if st.get("connected"):
                return st, True
        raise RuntimeError(f"Auto-reconnect timed out after {timeout_sec:.1f}s (connected still false)")

    def wait_for_clip_done(
        self,
        rec_res: Dict[str, Any],
        duration_sec: float,
        poll_sec: float = 0.4,
        grace_sec: float = 15.0,
    ) -> Dict[str, Any]:
        expected_clip_path = rec_res.get("clipPath")
        deadline = time.monotonic() + float(duration_sec) + float(grace_sec)
        while time.monotonic() < deadline:
            time.sleep(max(0.02, poll_sec))
            st = self.get_clip_status()
            if is_native_clip_done(st, expected_clip_path=expected_clip_path):
                return extract_native_clip_result(rec_res, st)
        stop_res = self.stop_clip_record()
        return extract_native_clip_result(rec_res, stop_res)


def summarize_telemetry(
    telemetry_path: str,
    last_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse `telemetry.jsonl` (falling back to `lastMeta`) into s1State & fsmTag breakdowns."""
    meta = last_meta if isinstance(last_meta, dict) else {}
    s1_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    div_frames = 0
    motions: List[float] = []
    frame_count = 0
    duration_sec = float(meta.get("durationSec", 0.0) or 0.0)

    tel_file = Path(telemetry_path) if telemetry_path else None
    if tel_file is not None and tel_file.exists() and tel_file.is_file():
        for raw_line in tel_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            frame_count += 1
            s1 = str(row.get("s1State") or "unknown")
            s1_counts[s1] += 1
            tag = str(row.get("fsmTag") or "").strip() or "(none)"
            tag_counts[tag] += 1
            if row.get("divergenceDetected"):
                div_frames += 1
            if row.get("motionEma") is not None:
                motions.append(float(row["motionEma"]))
            if row.get("tSec") is not None:
                duration_sec = max(duration_sec, float(row["tSec"]))
    else:
        frame_count = int(meta.get("frameCount", 0) or 0)
        div_frames = int(meta.get("divergenceFrames", 0) or 0)
        raw_sc = meta.get("stateCounts")
        if isinstance(raw_sc, dict):
            for k, v in raw_sc.items():
                s1_counts[str(k)] = int(v or 0)

    return {
        "frameCount": frame_count,
        "durationSec": round(duration_sec, 3),
        "divergenceFrames": div_frames,
        "s1StateCounts": dict(s1_counts.most_common()),
        "fsmTagCounts": dict(tag_counts.most_common()),
        "meanMotionEma": round(sum(motions) / len(motions), 3) if motions else None,
        "minMotionEma": round(min(motions), 3) if motions else None,
        "maxMotionEma": round(max(motions), 3) if motions else None,
    }


def format_counts_compact(counts: Dict[str, int], max_items: int = 4) -> str:
    if not counts:
        return "-"
    items = list(counts.items())
    parts = [f"{k}:{v}" for k, v in items[:max_items]]
    if len(items) > max_items:
        parts.append(f"+{len(items) - max_items}more")
    return ", ".join(parts)


def format_trial_summary_table(trials: List[Dict[str, Any]]) -> str:
    """Format a crisp Markdown summary table for batch-trial output."""
    headers = ["#", "Label", "Frames", "Div", "s1State Counts", "fsmTag Breakdown", "Named MP4"]
    rows: List[List[str]] = []
    for t in trials:
        tel = t.get("telemetrySummary") or {}
        named_path = str(t.get("namedMp4Path") or t.get("clipPath") or "-")
        named_display = Path(named_path).name if named_path != "-" else "-"
        rows.append([
            str(t.get("trialIndex", "")),
            str(t.get("label", "")),
            str(tel.get("frameCount", t.get("frameCount", 0))),
            str(tel.get("divergenceFrames", t.get("divergenceFrames", 0))),
            format_counts_compact(tel.get("s1StateCounts") or {}, max_items=4),
            format_counts_compact(tel.get("fsmTagCounts") or {}, max_items=4),
            named_display,
        ])
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def _fmt(vals: List[str]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    lines = [
        _fmt(headers),
        "| " + " | ".join("-" * w for w in widths) + " |",
    ]
    for r in rows:
        lines.append(_fmt(r))
    return "\n".join(lines)


def build_k3_circle_mash_steps(taps: int = 16) -> List[Dict[str, Any]]:
    """Rapid `circle` mash sequence (~2.2s @ 0.08s/0.06s) to complete GTA VI in-cab `○` hotwire QTE."""
    steps: List[Dict[str, Any]] = []
    n = max(4, min(24, int(taps)))
    for _ in range(n):
        steps.append({"buttons": ["circle"], "duration": 0.08})
        steps.append({"duration": 0.06})
    steps.append({"r2": 0.50, "duration": 0.40})
    return steps


def build_stuck_recovery_steps(
    attempt: int,
    upper_hood_lcr: Optional[List[float]] = None,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Deterministic 2-step reverse+steer -> forward+countersteer unstuck sequence via `/api/control`."""
    if (
        isinstance(upper_hood_lcr, (list, tuple))
        and len(upper_hood_lcr) >= 3
        and abs(float(upper_hood_lcr[2]) - float(upper_hood_lcr[0])) >= 0.12
        and attempt % 2 == 0
    ):
        # Reverse-steer opposite to the open side so the nose swings TOWARD the open side
        open_right = float(upper_hood_lcr[2]) >= float(upper_hood_lcr[0])
        steer = -0.75 if open_right else 0.75
    else:
        steer = -0.75 if (attempt % 2 == 0) else 0.75
    steps = [
        {"l2": 0.85, "lx": round(steer, 2), "duration": 1.05},
        {"r2": 0.65, "lx": round(-steer * 0.65, 2), "duration": 0.90},
    ]
    return steer, steps


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def compute_gps_drive_control(
    status: Dict[str, Any],
    prev_lx: float = 0.0,
    base_throttle: float = 0.58,
    nav_weight: float = 0.85,
    road_weight: float = 0.25,
    lane_offset: float = 0.20,
    steer_alpha: float = 0.55,
    step_duration: float = 0.22,
) -> Tuple[Dict[str, Any], str]:
    """
    Pure 10 Hz closed-loop GPS-following control law from `GET /api/v3/status`.
    Blends:
      - `gpsDetected` / `hasGpsAux` + `tanh(navSteerAux)` (`-1..+1`; +1 = right, -1 = left)
      - GTA VI minimap turn-by-turn OCR (`右轉` / `左轉` / `迴轉` from `v3LiveOCRSample`)
      - `hasRoad` + right-hand lane corrected `roadCenterX + lane_offset` (prevents drifting LEFT
        across the double-yellow median into oncoming lanes on 2-way American streets!)
      - `upperHoodLCR` (`[uL, uC, uR]` in `0..1`, 0=blocked, 1=open) obstacle avoidance
      - `rawFrameDiff` (`> 35.0` crash-cut brake) & `motionEma` cornering speed control
    NEVER emits `buttons` (zero `triangle` bailouts guaranteed).
    Returns `(control_payload, mode_tag)`.
    """
    gps_active = bool(status.get("gpsDetected") or status.get("hasGpsAux"))
    nav_raw = float(status.get("navSteerAux", 0.0) or 0.0)
    # Vision nav_aux[0] was trained with tanh() in gcp_v3_step1_vision.py:351
    nav_steer = _clamp(math.tanh(nav_raw), -1.0, 1.0)
    has_road = bool(status.get("hasRoad", False))
    road_cx = _clamp(float(status.get("roadCenterX", 0.0) or 0.0), -1.0, 1.0)
    # Right-hand traffic lane correction: on a 2-way road, the right lane has roadCenterX ~ -lane_offset
    lane_err = _clamp(road_cx + float(lane_offset), -1.0, 1.0)
    ocr_turn_bias, ocr_turn_label, _ = parse_turn_banner_ocr(status)
    raw_hood = status.get("upperHoodLCR")
    if isinstance(raw_hood, (list, tuple)) and len(raw_hood) >= 3:
        u_l = _clamp(float(raw_hood[0]), 0.0, 1.0)
        u_c = _clamp(float(raw_hood[1]), 0.0, 1.0)
        u_r = _clamp(float(raw_hood[2]), 0.0, 1.0)
    else:
        u_l, u_c, u_r = 0.85, 0.85, 0.85

    raw_diff = float(status.get("rawFrameDiff", 0.0) or 0.0)
    risk_prob = float(status.get("rawNeuralRiskProb", 0.0) or 0.0)
    motion = float(status.get("motionEma", 0.0) or 0.0)
    dur = round(_clamp(step_duration, 0.12, 1.0), 3)

    # Priority 1: Crash-cut hard brake
    if raw_diff > 35.0:
        lx = 0.65 if u_r >= u_l else -0.65
        return ({"lx": round(lx, 3), "r2": 0.0, "l2": 0.88, "duration": dur, "mode": "replace"}, "crash_cut_brake")

    # Priority 2: Upper-hood hard obstacle shield (aligned with Option A thresholds)
    hard_obstacle = (
        u_c < 0.16
        or (u_c < 0.26 and risk_prob >= 0.55)
        or (min(u_l, u_r) < 0.16 and u_c < 0.30)
    )
    if hard_obstacle:
        steer_dir = 1.0 if u_r >= u_l else -1.0
        lx = round(steer_dir * 0.72, 3)
        if motion >= 2.2:
            return ({"lx": lx, "r2": 0.0, "l2": 0.75, "duration": dur, "mode": "replace"}, "obstacle_brake")
        return ({"lx": lx, "r2": 0.32, "l2": 0.0, "duration": dur, "mode": "replace"}, "obstacle_steer")

    # Priority 3: Soft side-clearance bias + GPS/OCR/right-lane steering
    avoid_bias = 0.0
    if min(u_l, u_r) < 0.32 and abs(u_r - u_l) > 0.14:
        avoid_bias = _clamp((u_r - u_l) * 0.35, -0.28, 0.28)

    if abs(ocr_turn_bias) >= 0.45:
        # Imminent OCR turn banner (`右轉`/`左轉 <= 120ft`) overrides straight lane-keeping
        raw_lx = ocr_turn_bias + 0.35 * nav_steer + avoid_bias
        mode_tag = ocr_turn_label
    elif gps_active and has_road:
        # On sharp GPS turns (|navSteer| >= 0.45), let GPS dominate over road centerline
        eff_road_w = road_weight * (0.25 if abs(nav_steer) >= 0.45 else 1.0)
        raw_lx = nav_weight * nav_steer + eff_road_w * lane_err + ocr_turn_bias + avoid_bias
        mode_tag = "gps_road_blend"
    elif gps_active:
        raw_lx = nav_steer * 0.90 + ocr_turn_bias + avoid_bias
        mode_tag = "gps_only"
    elif has_road:
        raw_lx = lane_err * 0.55 + ocr_turn_bias + avoid_bias
        mode_tag = "road_only"
    else:
        raw_lx = ocr_turn_bias + avoid_bias
        mode_tag = ocr_turn_label or "cruise_straight"

    raw_lx = _clamp(raw_lx, -1.0, 1.0)
    alpha = _clamp(steer_alpha, 0.1, 1.0)
    lx = _clamp(alpha * raw_lx + (1.0 - alpha) * float(prev_lx), -1.0, 1.0)

    # Adaptive throttle & gentle cornering trail-brake
    turn_mag = abs(lx)
    base_r2 = _clamp(base_throttle, 0.25, 0.90)
    if turn_mag > 0.65 and motion > 3.2:
        r2 = 0.22
        l2 = 0.25
        mode_tag = f"{mode_tag}_turn_brake"
    else:
        r2 = _clamp(base_r2 * (1.0 - 0.42 * turn_mag), 0.28, base_r2)
        if u_c < 0.40:
            r2 = min(r2, 0.36)
        l2 = 0.0

    return (
        {
            "lx": round(lx, 3),
            "r2": round(r2, 3),
            "l2": round(l2, 3),
            "duration": dur,
            "mode": "replace",
        },
        mode_tag,
    )


def run_preflight(api: MissionAPI, save_frame: Optional[Path] = None) -> Dict[str, Any]:
    help_res = api.get_help()
    status = api.get_status()
    clip_status = api.get_clip_status()
    frame_info = api.capture_frame_jpeg(save_frame) if save_frame is not None else api.capture_frame_jpeg(None)
    return {
        "ok": bool(status.get("ok", True)),
        "baseUrl": api.base,
        "helpOk": bool(help_res.get("ok")),
        "connected": bool(status.get("connected")),
        "streamFPS": status.get("streamFPS"),
        "s1State": status.get("s1State"),
        "motionEma": status.get("motionEma"),
        "aiRunning": status.get("aiRunning"),
        "vlmAssistEnabled": status.get("vlmAssistEnabled"),
        "clipRecorderReady": bool(clip_status.get("ok")),
        "clipRecording": bool(clip_status.get("recording")),
        "frameOk": bool(frame_info.get("ok")),
        "frameBytes": int(frame_info.get("bytes", 0)),
        "framePath": frame_info.get("path", ""),
    }


def run_waypoint_paynspray(
    api: MissionAPI,
    record: bool = False,
    duration: float = 15.0,
    fps: int = DEFAULT_FPS,
    label: str = "waypoint_paynspray",
    use_fsm: bool = False,
    pre_roll: float = 0.4,
    settle_after: float = 0.8,
    goal: str = "",
    save_frames: bool = False,
    auto_reconnect: bool = True,
    poll_interval: float = 0.4,
    reconnect_timeout: float = 15.0,
) -> Dict[str, Any]:
    """
    Execute the verified zero-VLM Pay 'n' Spray waypoint macro:
      Pause -> 地圖 -> 載具 -> 給點顏色噴漆店 -> #1 nearest -> cross -> options
    Optionally records a simultaneous 30 FPS native clip named `YYYYMMDD_HHMM_waypoint_paynspray.mp4`.
    """
    status_before, reconnected = api.ensure_connected(
        auto_reconnect=auto_reconnect,
        timeout_sec=reconnect_timeout,
        poll_sec=min(0.5, poll_interval),
    )
    cfg_res = api.set_config(vlm_assist=False)
    goal_res = api.set_goal(goal) if goal else None

    steps = build_waypoint_nearest_paynspray_steps()
    seq_duration = round(sum(float(s.get("duration", 0.3)) for s in steps), 3)
    rec_res: Optional[Dict[str, Any]] = None
    clip_result: Optional[Dict[str, Any]] = None
    control_res: Optional[Dict[str, Any]] = None
    fsm_load_res: Optional[Dict[str, Any]] = None
    before_frame: Optional[Dict[str, Any]] = None
    after_frame: Optional[Dict[str, Any]] = None

    if use_fsm:
        scripts = resolve_scripts_for_entry("set_paynspray_waypoint")
        fsm_load_res = api.load_fsm(
            scripts=scripts,
            entry_skill="set_paynspray_waypoint",
            entry_cfg={},
            active=True,
            dry_run=False,
        )
        if not fsm_load_res.get("ok"):
            raise RuntimeError(f"FSM load for set_paynspray_waypoint failed: {fsm_load_res}")
        if record:
            rec_res = api.start_clip_record(
                duration_sec=duration,
                fps=fps,
                label=label,
                sample_mode="positive",
                step_mode=True,
            )
            if not rec_res.get("ok"):
                raise RuntimeError(f"Native clip record start failed: {rec_res}")
            clip_result = api.wait_for_clip_done(rec_res, duration_sec=duration, poll_sec=poll_interval)
        else:
            api.action("start_ai")
            time.sleep(seq_duration + settle_after)
            api.stop_fsm()
            api.action("stop_ai")
    else:
        # Clean deterministic `/api/control` path (stop AI/FSM so driving policy never fights Pause menu)
        api.stop_fsm()
        try:
            api.action("stop_ai")
        except Exception:
            pass
        api.release_control()

        if record:
            rec_res = api.start_clip_record(
                duration_sec=duration,
                fps=fps,
                label=label,
                sample_mode="audit",
                step_mode=False,
            )
            if not rec_res.get("ok"):
                raise RuntimeError(f"Native clip record start failed: {rec_res}")
            if save_frames and rec_res.get("clipDir"):
                before_frame = api.capture_frame_jpeg(Path(rec_res["clipDir"]) / "waypoint_before.jpg")
            if pre_roll > 0:
                time.sleep(pre_roll)

        control_res = api.post_control({"steps": steps})
        if not control_res.get("ok", True):
            raise RuntimeError(f"POST /api/control waypoint sequence failed: {control_res}")

        if record and rec_res is not None:
            clip_result = api.wait_for_clip_done(rec_res, duration_sec=duration, poll_sec=poll_interval)
            if save_frames and clip_result.get("clipDir"):
                after_frame = api.capture_frame_jpeg(Path(clip_result["clipDir"]) / "waypoint_after.jpg")
        else:
            time.sleep(seq_duration + settle_after)

        api.release_control()

    status_after = api.get_status()
    tel_summary: Optional[Dict[str, Any]] = None
    named_mp4_path = ""
    if clip_result is not None:
        named_mp4_path = str(clip_result.get("namedMp4Path") or "")
        if not named_mp4_path and clip_result.get("clipPath"):
            named_mp4_path = ensure_named_mp4_copy(clip_result["clipPath"], label=label)
            clip_result["namedMp4Path"] = named_mp4_path
        tel_summary = summarize_telemetry(
            str(clip_result.get("telemetryPath") or ""),
            last_meta=clip_result.get("lastMeta"),
        )

    return {
        "ok": True,
        "command": "waypoint-paynspray",
        "mode": "fsm_set_paynspray_waypoint" if use_fsm else "web_control_steps",
        "reconnected": reconnected,
        "vlmAssistEnabled": cfg_res.get("vlmAssistEnabled", False),
        "goalResult": goal_res,
        "stepCount": len(steps),
        "sequenceDurationSec": seq_duration,
        "recorded": bool(record),
        "label": label,
        "fps": int(fps),
        "durationSec": float(duration),
        "controlResult": control_res,
        "fsmLoadResult": fsm_load_res,
        "clip": clip_result,
        "namedMp4Path": named_mp4_path,
        "telemetrySummary": tel_summary,
        "statusBefore": {
            "s1State": status_before.get("s1State"),
            "motionEma": status_before.get("motionEma"),
        },
        "statusAfter": {
            "s1State": status_after.get("s1State"),
            "motionEma": status_after.get("motionEma"),
            "gpsDetected": status_after.get("gpsDetected"),
        },
        "frames": {"before": before_frame, "after": after_frame},
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run_batch_trials(
    api: MissionAPI,
    count: int,
    duration: float = 35.0,
    fps: int = DEFAULT_FPS,
    label_prefix: str = "batch_trial",
    entry: str = "steal_and_sell_car",
    scripts: Optional[List[str]] = None,
    entry_cfg: Optional[Dict[str, Any]] = None,
    sample_mode: str = "positive",
    goal: str = "steal_and_sell_car",
    cooldown: float = 2.0,
    slot: Optional[int] = None,
    fixture_id: Optional[str] = None,
    settle_sec: float = DEFAULT_SETTLE_SEC,
    auto_reconnect: bool = True,
    poll_interval: float = 0.5,
    reconnect_timeout: float = 15.0,
) -> Dict[str, Any]:
    """Run N consecutive 30 FPS zero-VLM exploration trials cleanly with per-trial telemetry summaries."""
    if count < 1:
        raise ValueError(f"--count must be >= 1, got {count}")

    resolved_scripts = resolve_scripts_for_entry(entry, scripts)
    help_info = api.get_help()
    save_meta = resolve_fixture_slot(fixture_id, slot) if (fixture_id or slot is not None) else None

    trials: List[Dict[str, Any]] = []
    reconnect_count = 0

    for idx in range(1, count + 1):
        trial_label = label_prefix if count == 1 else f"{label_prefix}_t{idx:02d}"
        _, reconnected = api.ensure_connected(
            auto_reconnect=auto_reconnect,
            timeout_sec=reconnect_timeout,
            poll_sec=min(0.5, poll_interval),
        )
        if reconnected:
            reconnect_count += 1

        cfg_res = api.set_config(vlm_assist=False)
        goal_res = api.set_goal(goal) if goal else None

        load_save_res = None
        if save_meta is not None:
            load_save_res = load_save_slot(
                api.base,
                int(save_meta["slot"]),
                settle_sec=settle_sec,
                wake_camera=True,
            )

        fsm_res = api.load_fsm(
            scripts=resolved_scripts,
            entry_skill=entry,
            entry_cfg=entry_cfg or {},
            active=True,
            dry_run=False,
        )
        if not fsm_res.get("ok"):
            raise RuntimeError(f"Trial {idx}/{count} FSM load failed: {fsm_res}")

        rec_res = api.start_clip_record(
            duration_sec=duration,
            fps=fps,
            label=trial_label,
            sample_mode=sample_mode,
            step_mode=True,
        )
        if not rec_res.get("ok"):
            raise RuntimeError(f"Trial {idx}/{count} clip record start failed: {rec_res}")

        clip_res = api.wait_for_clip_done(rec_res, duration_sec=duration, poll_sec=poll_interval)
        named_mp4 = str(clip_res.get("namedMp4Path") or "")
        if not named_mp4 and clip_res.get("clipPath"):
            named_mp4 = ensure_named_mp4_copy(clip_res["clipPath"], label=trial_label)
            clip_res["namedMp4Path"] = named_mp4

        tel_summary = summarize_telemetry(
            str(clip_res.get("telemetryPath") or ""),
            last_meta=clip_res.get("lastMeta"),
        )

        trials.append({
            "trialIndex": idx,
            "label": trial_label,
            "reconnected": reconnected,
            "vlmAssistEnabled": cfg_res.get("vlmAssistEnabled", False),
            "goal": goal or None,
            "goalOk": bool(goal_res.get("ok")) if isinstance(goal_res, dict) else None,
            "loadSave": load_save_res,
            "clipPath": clip_res.get("clipPath", ""),
            "namedMp4Path": named_mp4,
            "telemetryPath": clip_res.get("telemetryPath", ""),
            "metaPath": clip_res.get("metaPath", ""),
            "frameCount": tel_summary["frameCount"],
            "divergenceFrames": tel_summary["divergenceFrames"],
            "telemetrySummary": tel_summary,
        })

        if idx < count and cooldown > 0:
            time.sleep(cooldown)

    table = format_trial_summary_table(trials)
    return {
        "ok": True,
        "command": "batch-trial",
        "helpOk": bool(help_info.get("ok")),
        "count": count,
        "durationSec": float(duration),
        "fps": int(fps),
        "labelPrefix": label_prefix,
        "entrySkill": entry,
        "scripts": resolved_scripts,
        "sampleMode": sample_mode,
        "goal": goal or None,
        "saveMeta": save_meta,
        "reconnectCount": reconnect_count,
        "trials": trials,
        "summaryTable": table,
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run_closed_loop_drive(
    api: MissionAPI,
    duration: float = 30.0,
    fps: int = DEFAULT_FPS,
    entry: str = "opt_a_toggle_shield",
    scripts: Optional[List[str]] = None,
    entry_cfg: Optional[Dict[str, Any]] = None,
    label: str = "closed_loop_drive",
    sample_mode: str = "positive",
    goal: str = "",
    poll_interval: float = 0.5,
    stuck_threshold: float = 0.3,
    stuck_sec: float = 3.0,
    recovery_cooldown: float = 6.0,
    max_recoveries: int = 4,
    menu_confirm_polls: int = 1,
    stop_on_menu: bool = False,
    arrival_motion_threshold: float = 0.25,
    arrival_confirm_polls: int = 3,
    arrival_grace_sec: float = 3.0,
    stop_on_arrival: bool = False,
    abort_on_ev_trap: bool = False,
    capture_event_frames: bool = True,
    auto_reconnect: bool = True,
    reconnect_timeout: float = 15.0,
) -> Dict[str, Any]:
    """
    Start a 30 FPS native clip recording with an active driving FSM while running a
    live closed-loop monitor over `GET /api/v3/status`:
      - Tracks `gpsDetected`, `hasGpsAux`, `navSteerAux`, `s1State`, and `motionEma`.
      - Auto-detects `s1State == "menu"` (Pay 'n' Spray entry) + optional frame snapshot & clean stop.
      - Auto-detects sudden stop after GPS arrival (`motionEma < arrival_motion_threshold` after
        `gpsDetected` transitions `True -> False`) -> immediately snaps `/api/frame.jpg` and holds
        a brief grace window before stuck recovery so we never reverse out of a Pay 'n' Spray bay.
      - Auto-detects stuck motion (`motionEma < stuck_threshold`) and injects a bounded
        Web Controller unstuck recovery sequence via `POST /api/control`.
    """
    resolved_scripts = resolve_scripts_for_entry(entry, scripts)
    cfg_payload = dict(entry_cfg or {})
    if entry == "opt_a_toggle_shield" and "durationSec" not in cfg_payload:
        cfg_payload["durationSec"] = round(float(duration) + 2.0, 2)

    _, reconnected = api.ensure_connected(
        auto_reconnect=auto_reconnect,
        timeout_sec=reconnect_timeout,
        poll_sec=min(0.5, poll_interval),
    )
    cfg_res = api.set_config(vlm_assist=False)
    goal_res = api.set_goal(goal) if goal else None

    fsm_res = api.load_fsm(
        scripts=resolved_scripts,
        entry_skill=entry,
        entry_cfg=cfg_payload,
        active=True,
        dry_run=False,
    )
    if not fsm_res.get("ok"):
        raise RuntimeError(f"FSM load failed for {entry}: {fsm_res}")

    rec_res = api.start_clip_record(
        duration_sec=duration,
        fps=fps,
        label=label,
        sample_mode=sample_mode,
        step_mode=True,
    )
    if not rec_res.get("ok"):
        raise RuntimeError(f"Native clip record start failed: {rec_res}")

    expected_clip_path = rec_res.get("clipPath")
    clip_dir = Path(rec_res["clipDir"]) if rec_res.get("clipDir") else None

    t0 = time.monotonic()
    deadline = t0 + float(duration) + 15.0
    last_poll_ts = t0
    stuck_accum = 0.0
    last_recovery_ts = -1e9
    recoveries = 0
    menu_streak = 0
    menu_detected = False
    ever_had_gps = False
    arrival_streak = 0
    arrival_detected = False
    arrival_count = 0
    arrival_grace_until = -1e9
    ev_trap_detected = False
    ev_trap_match = ""
    gps_true_polls = 0
    gps_false_polls = 0
    nav_steers: List[float] = []
    last_gps_detected: Optional[bool] = None
    last_nav_steer_aux: Optional[float] = None
    stopped_early_reason = ""
    polls = 0
    events: List[Dict[str, Any]] = []
    final_status_resp: Optional[Dict[str, Any]] = None

    try:
        while time.monotonic() < deadline:
            time.sleep(max(0.02, poll_interval))
            now = time.monotonic()
            dt = max(0.0, now - last_poll_ts)
            last_poll_ts = now
            elapsed = round(now - t0, 3)
            polls += 1

            clip_st = api.get_clip_status()
            if is_native_clip_done(clip_st, expected_clip_path=expected_clip_path):
                final_status_resp = clip_st
                break

            st = api.get_status()
            s1 = str(st.get("s1State") or "unknown")
            motion = float(st.get("motionEma", 0.0) or 0.0)
            connected = bool(st.get("connected", True))
            gps_detected = bool(st.get("gpsDetected", False))
            has_gps_aux = bool(st.get("hasGpsAux", gps_detected))
            gps_active = gps_detected or has_gps_aux
            nav_steer_raw = st.get("navSteerAux")
            nav_steer_aux = float(nav_steer_raw) if nav_steer_raw is not None else 0.0

            last_gps_detected = gps_active
            last_nav_steer_aux = round(nav_steer_aux, 4)
            if gps_active:
                gps_true_polls += 1
                ever_had_gps = True
                arrival_streak = 0
                arrival_detected = False
            else:
                gps_false_polls += 1
            if nav_steer_raw is not None:
                nav_steers.append(nav_steer_aux)

            # 0) Anti-theft autonomous EV trap detection via v3LiveOCRSample
            if not ev_trap_detected:
                ev_hit = detect_anti_theft_ev_ocr(st)
                if ev_hit:
                    ev_trap_detected = True
                    ev_trap_match = ev_hit
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_ev_trap_t{elapsed:.1f}s.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "anti_theft_ev_detected",
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "ocrMatch": ev_hit,
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "frame": frame_res,
                    })
                    if abort_on_ev_trap:
                        stopped_early_reason = "anti_theft_ev_detected"
                        final_status_resp = api.stop_clip_record()
                        break

            if not connected:
                events.append({
                    "type": "disconnect_detected",
                    "tSec": elapsed,
                    "gpsDetected": gps_detected,
                    "hasGpsAux": has_gps_aux,
                    "navSteerAux": round(nav_steer_aux, 4),
                })
                if auto_reconnect:
                    try:
                        api.action("connect")
                    except Exception:
                        pass
                continue

            # 1) Pay 'n' Spray / Menu detection (`s1 == "menu"`)
            if s1 == "menu":
                menu_streak += 1
                stuck_accum = 0.0
                if not menu_detected and menu_streak >= max(1, int(menu_confirm_polls)):
                    menu_detected = True
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_menu_t{elapsed:.1f}s.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "menu_detected",
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "frame": frame_res,
                    })
                    if stop_on_menu:
                        stopped_early_reason = "menu_detected"
                        final_status_resp = api.stop_clip_record()
                        break
                continue
            else:
                menu_streak = 0

            # 2) Pay 'n' Spray / GPS Arrival Stop detection:
            #    Requires `arrival_confirm_polls` consecutive polls of
            #    (motionEma < arrival_motion_threshold AND gps_active == False) AFTER active GPS
            #    so single-poll wanted-flash / minimap flickers never false-trigger!
            if (
                ever_had_gps
                and not gps_active
                and s1 not in ("map", "loading", "cutscene")
                and motion < float(arrival_motion_threshold)
            ):
                arrival_streak += 1
                if not arrival_detected and arrival_streak >= max(1, int(arrival_confirm_polls)):
                    arrival_detected = True
                    arrival_count += 1
                    arrival_grace_until = now + max(0.0, float(arrival_grace_sec))
                    stuck_accum = 0.0
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_arrival_{arrival_count}_t{elapsed:.1f}s.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "arrival_detected",
                        "attempt": arrival_count,
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "frame": frame_res,
                    })
                    if stop_on_arrival:
                        stopped_early_reason = "arrival_detected"
                        final_status_resp = api.stop_clip_record()
                        break
                    continue
            else:
                arrival_streak = 0

            # 3) Stuck detection (`motionEma < stuck_threshold`) & Web Controller recovery
            if (
                now >= arrival_grace_until
                and s1 not in NON_DRIVING_STUCK_EXEMPT_STATES
                and motion < float(stuck_threshold)
            ):
                stuck_accum += dt
                can_recover = (
                    stuck_accum >= float(stuck_sec)
                    and (now - last_recovery_ts) >= float(recovery_cooldown)
                    and recoveries < int(max_recoveries)
                )
                if can_recover:
                    steer, rec_steps = build_stuck_recovery_steps(recoveries)
                    ctrl_res = api.post_control({"steps": rec_steps})
                    recoveries += 1
                    last_recovery_ts = now
                    stuck_accum = 0.0
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_stuck_recovery_{recoveries}.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "stuck_recovery",
                        "attempt": recoveries,
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "steer": steer,
                        "steps": rec_steps,
                        "controlOk": bool(ctrl_res.get("ok", True)),
                        "frame": frame_res,
                    })
            else:
                stuck_accum = 0.0

        if final_status_resp is None:
            stopped_early_reason = stopped_early_reason or "deadline_stop"
            final_status_resp = api.stop_clip_record()
    finally:
        api.release_control()

    clip_res = extract_native_clip_result(rec_res, final_status_resp)
    named_mp4 = str(clip_res.get("namedMp4Path") or "")
    if not named_mp4 and clip_res.get("clipPath"):
        named_mp4 = ensure_named_mp4_copy(clip_res["clipPath"], label=label)
        clip_res["namedMp4Path"] = named_mp4

    tel_summary = summarize_telemetry(
        str(clip_res.get("telemetryPath") or ""),
        last_meta=clip_res.get("lastMeta"),
    )

    gps_summary = {
        "everHadGps": ever_had_gps,
        "gpsTruePolls": gps_true_polls,
        "gpsFalsePolls": gps_false_polls,
        "lastGpsDetected": last_gps_detected,
        "lastNavSteerAux": last_nav_steer_aux,
        "meanNavSteerAux": round(sum(nav_steers) / len(nav_steers), 4) if nav_steers else None,
        "maxAbsNavSteerAux": round(max(abs(v) for v in nav_steers), 4) if nav_steers else None,
    }

    return {
        "ok": True,
        "command": "closed-loop-drive",
        "reconnected": reconnected,
        "vlmAssistEnabled": cfg_res.get("vlmAssistEnabled", False),
        "goalResult": goal_res,
        "entrySkill": entry,
        "scripts": resolved_scripts,
        "label": label,
        "durationSec": float(duration),
        "fps": int(fps),
        "polls": polls,
        "menuDetected": menu_detected,
        "arrivalDetected": arrival_count > 0,
        "arrivalCount": arrival_count,
        "evTrapDetected": ev_trap_detected,
        "evTrapMatch": ev_trap_match or None,
        "stuckRecoveries": recoveries,
        "stoppedEarlyReason": stopped_early_reason or None,
        "gpsSummary": gps_summary,
        "events": events,
        "clip": clip_res,
        "namedMp4Path": named_mp4,
        "telemetrySummary": tel_summary,
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run_gps_drive(
    api: MissionAPI,
    duration: float = 45.0,
    fps: int = DEFAULT_FPS,
    label: str = "gps_drive_pns",
    hz: float = 10.0,
    base_throttle: float = 0.58,
    nav_weight: float = 0.85,
    road_weight: float = 0.25,
    lane_offset: float = 0.20,
    steer_alpha: float = 0.55,
    sample_mode: str = "positive",
    goal: str = "",
    stuck_threshold: float = 2.0,
    stuck_sec: float = 2.5,
    recovery_cooldown: float = 5.5,
    max_recoveries: int = 6,
    menu_confirm_polls: int = 2,
    stop_on_menu: bool = True,
    arrival_motion_threshold: float = 0.25,
    arrival_confirm_polls: int = 12,
    arrival_grace_sec: float = 3.0,
    stop_on_arrival: bool = False,
    abort_on_ev_trap: bool = True,
    assume_in_vehicle: bool = False,
    max_on_foot_without_vehicle_sec: float = 10.0,
    max_consecutive_on_foot_sec: float = 8.0,
    capture_event_frames: bool = True,
    auto_reconnect: bool = True,
    reconnect_timeout: float = 15.0,
) -> Dict[str, Any]:
    """
    10 Hz closed-loop `/api/control` GPS-following driver (`stepMode: false`) while recording
    a 30 FPS native clip (`YYYYMMDD_HHMM_<label>.mp4`):
      - Safety preflight: unless `assume_in_vehicle=True` (after visually confirming seated in car),
        refuses to start if `s1State != "in_vehicle"` so `r2` NEVER triggers on-foot melee punches!
      - Stops AI & FSM before starting so neural U-turns and `triangle` bailouts NEVER fire.
      - Blends live `navSteerAux` + `roadCenterX` + `upperHoodLCR` obstacle avoidance at `hz` Hz.
      - Auto-recovers from stuck obstacles (`motionEma < stuck_threshold`) via 2-step reverse+steer.
      - Auto-snaps `/api/frame.jpg` and cleanly stops on `s1State == "menu"` (Pay 'n' Spray UI),
        optional GPS arrival stop (`--stop-on-arrival`), or anti-theft EV trap (`□ 爬出`).
    """
    tick_sec = 1.0 / max(1.0, float(hz))
    step_dur = max(0.18, min(0.50, tick_sec * 2.2))

    status_before, reconnected = api.ensure_connected(
        auto_reconnect=auto_reconnect,
        timeout_sec=reconnect_timeout,
        poll_sec=min(0.5, tick_sec),
    )
    init_s1 = str(status_before.get("s1State") or "unknown")
    if not assume_in_vehicle and init_s1 != "in_vehicle":
        return {
            "ok": False,
            "command": "gps-drive",
            "error": "refused_not_in_vehicle",
            "detail": (
                f"Refused to send R2 throttle while s1State='{init_s1}' (on-foot R2 triggers melee punches!). "
                "Board a vehicle first, or pass --assume-in-vehicle after visually confirming via /api/frame.jpg."
            ),
            "s1State": init_s1,
            "reconnected": reconnected,
            "gpsDetected": bool(status_before.get("gpsDetected", False)),
            "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    cfg_res = api.set_config(vlm_assist=False)
    goal_res = api.set_goal(goal) if goal else None

    # Stop AI/FSM so driving is 100% pure 10 Hz GPS `/api/control` (zero neural U-turns or bailout)
    api.stop_fsm()
    try:
        api.action("stop_ai")
    except Exception:
        pass
    api.release_control()

    rec_res = api.start_clip_record(
        duration_sec=duration,
        fps=fps,
        label=label,
        sample_mode=sample_mode,
        step_mode=False,
    )
    if not rec_res.get("ok"):
        raise RuntimeError(f"Native clip record start failed: {rec_res}")

    expected_clip_path = rec_res.get("clipPath")
    clip_dir = Path(rec_res["clipDir"]) if rec_res.get("clipDir") else None
    start_frame = (
        api.capture_frame_jpeg(clip_dir / "gps_drive_start.jpg")
        if (capture_event_frames and clip_dir is not None)
        else None
    )

    t0 = time.monotonic()
    deadline = t0 + float(duration) + 15.0
    last_tick_ts = t0
    last_clip_check_ts = t0
    prev_lx = 0.0
    stuck_accum = 0.0
    last_recovery_ts = -1e9
    recoveries = 0
    menu_streak = 0
    menu_detected = False
    ever_had_gps = False
    arrival_streak = 0
    arrival_detected = False
    arrival_count = 0
    arrival_grace_until = -1e9
    ev_trap_detected = False
    ev_trap_match = ""
    low_fuel_detected = False
    ever_seen_in_vehicle = init_s1 == "in_vehicle"
    ever_moved_in_vehicle = False
    hotwire_attempts = 0
    last_hotwire_ts = -1e9
    on_foot_no_veh_accum = 0.0
    post_eject_on_foot_accum = 0.0
    gps_true_polls = 0
    gps_false_polls = 0
    nav_steers: List[float] = []
    mode_counts: Counter[str] = Counter()
    last_gps_detected: Optional[bool] = None
    last_nav_steer_aux: Optional[float] = None
    stopped_early_reason = ""
    ticks = 0
    control_sent = 0
    events: List[Dict[str, Any]] = []
    final_status_resp: Optional[Dict[str, Any]] = None

    try:
        while time.monotonic() < deadline:
            loop_start = time.monotonic()
            dt = max(0.0, loop_start - last_tick_ts)
            last_tick_ts = loop_start
            elapsed = round(loop_start - t0, 3)
            ticks += 1

            # Poll clip status every ~0.35s (or once duration is reached) to minimize HTTP overhead at 10 Hz
            if (loop_start - last_clip_check_ts) >= 0.35 or (loop_start - t0) >= float(duration):
                last_clip_check_ts = loop_start
                clip_st = api.get_clip_status()
                if is_native_clip_done(clip_st, expected_clip_path=expected_clip_path):
                    final_status_resp = clip_st
                    break

            st = api.get_status()
            s1 = str(st.get("s1State") or "unknown")
            motion = float(st.get("motionEma", 0.0) or 0.0)
            connected = bool(st.get("connected", True))
            gps_detected = bool(st.get("gpsDetected", False))
            has_gps_aux = bool(st.get("hasGpsAux", gps_detected))
            gps_active = gps_detected or has_gps_aux
            nav_steer_raw = st.get("navSteerAux")
            nav_steer_aux = float(nav_steer_raw) if nav_steer_raw is not None else 0.0
            raw_hood = st.get("upperHoodLCR")
            hood_list = list(raw_hood) if isinstance(raw_hood, (list, tuple)) and len(raw_hood) >= 3 else None

            last_gps_detected = gps_active
            last_nav_steer_aux = round(nav_steer_aux, 4)
            if gps_active:
                gps_true_polls += 1
                ever_had_gps = True
                arrival_streak = 0
                arrival_detected = False
            else:
                gps_false_polls += 1
            if nav_steer_raw is not None:
                nav_steers.append(nav_steer_aux)

            if not connected:
                api.release_control()
                events.append({"type": "disconnect_detected", "tSec": elapsed})
                if auto_reconnect:
                    try:
                        api.action("connect")
                    except Exception:
                        pass
                time.sleep(tick_sec)
                continue

            # 0a) On-foot safety watchdogs:
            #     (1) Pre-vehicle: if we have NEVER seen in_vehicle and s1 stays on_foot >= max_on_foot_without_vehicle_sec, abort.
            #     (2) Post-ejection (#209): even AFTER seeing in_vehicle, if Jason is dragged out and stays
            #         on_foot with low motion (< 2.0) for >= max_consecutive_on_foot_sec, release R2/L2 & abort!
            if s1 == "in_vehicle":
                ever_seen_in_vehicle = True
                if motion >= 2.2:
                    ever_moved_in_vehicle = True
                on_foot_no_veh_accum = 0.0
                post_eject_on_foot_accum = 0.0
            elif s1 == "on_foot":
                if not ever_seen_in_vehicle:
                    on_foot_no_veh_accum += dt
                    if float(max_on_foot_without_vehicle_sec) > 0 and on_foot_no_veh_accum >= float(max_on_foot_without_vehicle_sec):
                        api.release_control()
                        frame_res = None
                        if capture_event_frames:
                            snap_path = (clip_dir / f"event_on_foot_abort_t{elapsed:.1f}s.jpg") if clip_dir else None
                            frame_res = api.capture_frame_jpeg(snap_path)
                        events.append({
                            "type": "on_foot_watchdog_abort",
                            "tSec": elapsed,
                            "s1State": s1,
                            "motionEma": round(motion, 3),
                            "onFootNoVehicleSec": round(on_foot_no_veh_accum, 2),
                            "frame": frame_res,
                        })
                        stopped_early_reason = "on_foot_watchdog_abort"
                        final_status_resp = api.stop_clip_record()
                        break
                elif motion < 2.0:
                    post_eject_on_foot_accum += dt
                    if float(max_consecutive_on_foot_sec) > 0 and post_eject_on_foot_accum >= float(max_consecutive_on_foot_sec):
                        api.release_control()
                        frame_res = None
                        if capture_event_frames:
                            snap_path = (clip_dir / f"event_ejected_on_foot_abort_t{elapsed:.1f}s.jpg") if clip_dir else None
                            frame_res = api.capture_frame_jpeg(snap_path)
                        events.append({
                            "type": "ejected_on_foot_abort",
                            "tSec": elapsed,
                            "s1State": s1,
                            "motionEma": round(motion, 3),
                            "consecutiveOnFootSec": round(post_eject_on_foot_accum, 2),
                            "frame": frame_res,
                        })
                        stopped_early_reason = "ejected_on_foot_abort"
                        final_status_resp = api.stop_clip_record()
                        break
                else:
                    post_eject_on_foot_accum = 0.0
            else:
                post_eject_on_foot_accum = 0.0

            # 0b) Low-fuel warning OCR check (`燃料即將耗盡`)
            if not low_fuel_detected:
                _, _, fuel_hit = parse_turn_banner_ocr(st)
                if fuel_hit:
                    low_fuel_detected = True
                    events.append({"type": "fuel_warning_detected", "tSec": elapsed, "s1State": s1, "motionEma": round(motion, 3)})

            # 0) Anti-theft EV trap detection via v3LiveOCRSample
            if not ev_trap_detected:
                ev_hit = detect_anti_theft_ev_ocr(st)
                if ev_hit:
                    ev_trap_detected = True
                    ev_trap_match = ev_hit
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_ev_trap_t{elapsed:.1f}s.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "anti_theft_ev_detected",
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "ocrMatch": ev_hit,
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "frame": frame_res,
                    })
                    if abort_on_ev_trap:
                        api.release_control()
                        stopped_early_reason = "anti_theft_ev_detected"
                        final_status_resp = api.stop_clip_record()
                        break

            # 1) Pay 'n' Spray / Menu detection (`s1 == "menu"`)
            if s1 == "menu":
                menu_streak += 1
                stuck_accum = 0.0
                api.release_control()
                if not menu_detected and menu_streak >= max(1, int(menu_confirm_polls)):
                    menu_detected = True
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_menu_t{elapsed:.1f}s.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "menu_detected",
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "frame": frame_res,
                    })
                    if stop_on_menu:
                        stopped_early_reason = "menu_detected"
                        final_status_resp = api.stop_clip_record()
                        break
                time.sleep(tick_sec)
                continue
            else:
                menu_streak = 0

            # 2) Pay 'n' Spray / GPS Arrival Stop detection
            if (
                ever_had_gps
                and not gps_active
                and s1 not in ("map", "loading", "cutscene")
                and motion < float(arrival_motion_threshold)
            ):
                arrival_streak += 1
                if not arrival_detected and arrival_streak >= max(1, int(arrival_confirm_polls)):
                    arrival_detected = True
                    arrival_count += 1
                    arrival_grace_until = loop_start + max(0.0, float(arrival_grace_sec))
                    stuck_accum = 0.0
                    api.release_control()
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_arrival_{arrival_count}_t{elapsed:.1f}s.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "arrival_detected",
                        "attempt": arrival_count,
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "frame": frame_res,
                    })
                    if stop_on_arrival:
                        stopped_early_reason = "arrival_detected"
                        final_status_resp = api.stop_clip_record()
                        break
                    time.sleep(tick_sec)
                    continue
            else:
                arrival_streak = 0

            # 3) Stuck / Dead-Engine detection:
            #    - Attempt #1: rapid `16x circle` mash to clear any waiting `○` hotwire ring (Trial #35).
            #    - Attempt #2 (#231): load & run `qte_lockpick.js` (`exitOnInVehicle: false`, <= 5.5s) to
            #      solve any `(R)` right-stick ignition ring (Trial #37), then stop AI/FSM and resume 10 Hz GPS!
            #    - Otherwise fire 2-step reverse+steer unstuck maneuver.
            wd_k3 = bool((st.get("watchdogK1K5") or {}).get("k3NeedsHotwire", False))
            qte_hotwire = str(st.get("s1QTE") or "") == "lockpickHotwire"
            if (
                s1 == "in_vehicle"
                and not ever_moved_in_vehicle
                and hotwire_attempts < 2
                and (loop_start - last_hotwire_ts) >= 4.0
                and (qte_hotwire or wd_k3 or (motion < float(stuck_threshold) and stuck_accum >= min(2.0, float(stuck_sec))))
            ):
                hotwire_attempts += 1
                last_hotwire_ts = loop_start
                stuck_accum = 0.0

                if hotwire_attempts == 1:
                    hw_steps = build_k3_circle_mash_steps(16)
                    ctrl_res = api.post_control({"steps": hw_steps, "mode": "replace"})
                    control_sent += 1
                    mode_counts["k3_circle_hotwire"] += 1
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_k3_hotwire_{hotwire_attempts}.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "k3_circle_hotwire",
                        "attempt": hotwire_attempts,
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "s1QTE": str(st.get("s1QTE") or ""),
                        "k3NeedsHotwire": wd_k3,
                        "controlOk": bool(ctrl_res.get("ok", True)),
                        "frame": frame_res,
                    })
                    hw_total = sum(float(s.get("duration", 0.08)) for s in hw_steps)
                    hw_end = time.monotonic() + min(hw_total, max(0.1, deadline - time.monotonic()))
                    while time.monotonic() < hw_end:
                        time.sleep(min(0.25, max(0.02, hw_end - time.monotonic())))
                        clip_st = api.get_clip_status()
                        if is_native_clip_done(clip_st, expected_clip_path=expected_clip_path):
                            final_status_resp = clip_st
                            break
                else:
                    # Attempt #2 (#231): solve `(R)` ignition ring using proven pure-red JS `qte_lockpick`
                    api.release_control()
                    lp_scripts = resolve_scripts_for_entry("qte_lockpick")
                    lp_res = api.load_fsm(
                        scripts=lp_scripts,
                        entry_skill="qte_lockpick",
                        entry_cfg={"exitOnInVehicle": False, "maxSweepSec": 5.5},
                        active=True,
                        dry_run=False,
                    )
                    if lp_res.get("ok"):
                        try:
                            api.action("start_ai")
                        except Exception:
                            pass
                    mode_counts["r_ring_qte_lockpick"] += 1
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_r_ring_lockpick_{hotwire_attempts}.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "r_ring_qte_lockpick",
                        "attempt": hotwire_attempts,
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "fsmOk": bool(lp_res.get("ok")),
                        "frame": frame_res,
                    })
                    lp_end = time.monotonic() + min(5.5, max(0.1, deadline - time.monotonic()))
                    while lp_res.get("ok") and time.monotonic() < lp_end:
                        time.sleep(min(0.25, max(0.02, lp_end - time.monotonic())))
                        clip_st = api.get_clip_status()
                        if is_native_clip_done(clip_st, expected_clip_path=expected_clip_path):
                            final_status_resp = clip_st
                            break
                        cur_st = api.get_status()
                        fsm_info = cur_st.get("minimalFSM") if isinstance(cur_st.get("minimalFSM"), dict) else {}
                        if float(cur_st.get("motionEma", 0.0) or 0.0) >= 2.2:
                            ever_moved_in_vehicle = True
                            break
                        if fsm_info and not fsm_info.get("active", True):
                            break
                    api.stop_fsm()
                    try:
                        api.action("stop_ai")
                    except Exception:
                        pass
                    if final_status_resp is None:
                        api.post_control({"r2": 0.50, "duration": 0.40, "mode": "replace"})
                        control_sent += 1

                if final_status_resp is not None:
                    break
                last_tick_ts = time.monotonic()
                continue

            if (
                loop_start >= arrival_grace_until
                and s1 not in NON_DRIVING_STUCK_EXEMPT_STATES
                and motion < float(stuck_threshold)
            ):
                stuck_accum += dt
                can_recover = (
                    stuck_accum >= float(stuck_sec)
                    and (loop_start - last_recovery_ts) >= float(recovery_cooldown)
                    and recoveries < int(max_recoveries)
                )
                if can_recover:
                    # If 2 circle-mash hotwires + 1 reverse unstuck STILL never got motion >= 2.2, abort early!
                    if not ever_moved_in_vehicle and hotwire_attempts >= 2 and recoveries >= 1:
                        api.release_control()
                        frame_res = None
                        if capture_event_frames:
                            snap_path = (clip_dir / f"event_engine_not_started_t{elapsed:.1f}s.jpg") if clip_dir else None
                            frame_res = api.capture_frame_jpeg(snap_path)
                        events.append({
                            "type": "engine_not_started_abort",
                            "tSec": elapsed,
                            "s1State": s1,
                            "motionEma": round(motion, 3),
                            "hotwireAttempts": hotwire_attempts,
                            "frame": frame_res,
                        })
                        stopped_early_reason = "engine_not_started"
                        final_status_resp = api.stop_clip_record()
                        break
                    steer, rec_steps = build_stuck_recovery_steps(recoveries, upper_hood_lcr=hood_list)
                    ctrl_res = api.post_control({"steps": rec_steps, "mode": "replace"})
                    control_sent += 1
                    recoveries += 1
                    last_recovery_ts = loop_start
                    stuck_accum = 0.0
                    prev_lx = 0.0
                    mode_counts["stuck_recovery"] += 1
                    frame_res = None
                    if capture_event_frames:
                        snap_path = (clip_dir / f"event_stuck_recovery_{recoveries}.jpg") if clip_dir else None
                        frame_res = api.capture_frame_jpeg(snap_path)
                    events.append({
                        "type": "stuck_recovery",
                        "attempt": recoveries,
                        "tSec": elapsed,
                        "s1State": s1,
                        "motionEma": round(motion, 3),
                        "gpsDetected": gps_detected,
                        "hasGpsAux": has_gps_aux,
                        "navSteerAux": round(nav_steer_aux, 4),
                        "steer": steer,
                        "steps": rec_steps,
                        "controlOk": bool(ctrl_res.get("ok", True)),
                        "frame": frame_res,
                    })
                    # Let the 2-step unstuck queue execute cleanly (checking clip completion during wait)
                    rec_total = sum(float(s.get("duration", 0.3)) for s in rec_steps)
                    rec_end = time.monotonic() + min(rec_total, max(0.1, deadline - time.monotonic()))
                    while time.monotonic() < rec_end:
                        time.sleep(min(0.25, max(0.02, rec_end - time.monotonic())))
                        clip_st = api.get_clip_status()
                        if is_native_clip_done(clip_st, expected_clip_path=expected_clip_path):
                            final_status_resp = clip_st
                            break
                    if final_status_resp is not None:
                        break
                    last_tick_ts = time.monotonic()
                    continue
            else:
                stuck_accum = 0.0

            # 4) Normal 10 Hz GPS + Road + UpperHood steering step (skip during arrival grace window)
            if loop_start < arrival_grace_until or s1 in NON_DRIVING_STUCK_EXEMPT_STATES:
                time.sleep(tick_sec)
                continue

            ctrl_payload, mode_tag = compute_gps_drive_control(
                st,
                prev_lx=prev_lx,
                base_throttle=base_throttle,
                nav_weight=nav_weight,
                road_weight=road_weight,
                lane_offset=lane_offset,
                steer_alpha=steer_alpha,
                step_duration=step_dur,
            )
            prev_lx = float(ctrl_payload["lx"])
            api.post_control(ctrl_payload)
            control_sent += 1
            mode_counts[mode_tag] += 1

            spent = time.monotonic() - loop_start
            rem_sleep = tick_sec - spent
            if rem_sleep > 0.005:
                time.sleep(rem_sleep)

        if final_status_resp is None:
            stopped_early_reason = stopped_early_reason or "deadline_stop"
            final_status_resp = api.stop_clip_record()
    finally:
        api.release_control()

    clip_res = extract_native_clip_result(rec_res, final_status_resp)
    named_mp4 = str(clip_res.get("namedMp4Path") or "")
    if not named_mp4 and clip_res.get("clipPath"):
        named_mp4 = ensure_named_mp4_copy(clip_res["clipPath"], label=label)
        clip_res["namedMp4Path"] = named_mp4

    tel_summary = summarize_telemetry(
        str(clip_res.get("telemetryPath") or ""),
        last_meta=clip_res.get("lastMeta"),
    )
    end_frame = (
        api.capture_frame_jpeg(clip_dir / "gps_drive_end.jpg")
        if (capture_event_frames and clip_dir is not None)
        else None
    )

    gps_summary = {
        "everHadGps": ever_had_gps,
        "gpsTruePolls": gps_true_polls,
        "gpsFalsePolls": gps_false_polls,
        "lastGpsDetected": last_gps_detected,
        "lastNavSteerAux": last_nav_steer_aux,
        "meanNavSteerAux": round(sum(nav_steers) / len(nav_steers), 4) if nav_steers else None,
        "maxAbsNavSteerAux": round(max(abs(v) for v in nav_steers), 4) if nav_steers else None,
    }

    return {
        "ok": True,
        "command": "gps-drive",
        "reconnected": reconnected,
        "vlmAssistEnabled": cfg_res.get("vlmAssistEnabled", False),
        "goalResult": goal_res,
        "label": label,
        "durationSec": float(duration),
        "fps": int(fps),
        "hz": float(hz),
        "ticks": ticks,
        "controlCalls": control_sent,
        "modeCounts": dict(mode_counts.most_common()),
        "menuDetected": menu_detected,
        "arrivalDetected": arrival_count > 0,
        "arrivalCount": arrival_count,
        "evTrapDetected": ev_trap_detected,
        "evTrapMatch": ev_trap_match or None,
        "lowFuelDetected": low_fuel_detected,
        "hotwireAttempts": hotwire_attempts,
        "stuckRecoveries": recoveries,
        "stoppedEarlyReason": stopped_early_reason or None,
        "gpsSummary": gps_summary,
        "events": events,
        "frames": {"start": start_frame, "end": end_frame},
        "clip": clip_res,
        "namedMp4Path": named_mp4,
        "telemetrySummary": tel_summary,
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# ---------------------------------------------------------------------------
# Mock HTTP Server for `--self-test` (ZERO live PS5 interference!)
# ---------------------------------------------------------------------------

class _MockPS5State:
    def __init__(self, clips_root: Path) -> None:
        self.lock = threading.Lock()
        self.clips_root = clips_root
        self.connected = True
        self.vlm_assist_enabled = True
        self.goal = ""
        self.ai_running = False
        self.fsm_active = False
        self.fsm_entry = ""
        self.fsm_scripts: List[str] = []
        self.control_calls: List[Dict[str, Any]] = []
        self.release_calls = 0
        self.action_calls: List[str] = []
        self.status_script: List[Dict[str, Any]] = []
        self.status_idx = 0
        self.clip_counter = 0
        self.recording = False
        self.recording_end_mono = 0.0
        self.current_clip: Optional[Dict[str, Any]] = None
        self.last_meta: Optional[Dict[str, Any]] = None
        self.scenario_mode = "default"  # "default" | "closed_loop_stuck_then_menu"
        self.closed_loop_recovered = False
        self.closed_loop_polls_after_recovery = 0

    def next_status(self) -> Dict[str, Any]:
        with self.lock:
            gps_detected = True
            has_gps_aux = True
            nav_steer_aux = 0.0
            if self.scenario_mode == "closed_loop_stuck_then_menu":
                if not self.closed_loop_recovered:
                    s1, motion = "in_vehicle", 0.12
                    gps_detected, has_gps_aux, nav_steer_aux = True, True, 0.35
                else:
                    self.closed_loop_polls_after_recovery += 1
                    if self.closed_loop_polls_after_recovery == 1:
                        s1, motion = "in_vehicle", 4.6
                        gps_detected, has_gps_aux, nav_steer_aux = True, True, -0.22
                    elif self.closed_loop_polls_after_recovery == 2:
                        # Single-poll wanted-flash GPS flicker -> MUST NOT false-trigger arrival (confirm=2)!
                        s1, motion = "in_vehicle", 0.10
                        gps_detected, has_gps_aux, nav_steer_aux = False, False, 0.0
                    elif self.closed_loop_polls_after_recovery == 3:
                        # GPS returns right after flicker
                        s1, motion = "in_vehicle", 4.1
                        gps_detected, has_gps_aux, nav_steer_aux = True, True, 0.15
                    elif self.closed_loop_polls_after_recovery in (4, 5):
                        # Sustained stop at Pay 'n' Spray garage door (2 consecutive polls) -> triggers arrival!
                        s1, motion = "in_vehicle", 0.10
                        gps_detected, has_gps_aux, nav_steer_aux = False, False, 0.0
                    else:
                        s1, motion = "menu", 0.05
                        gps_detected, has_gps_aux, nav_steer_aux = False, False, 0.0
            elif self.status_script:
                item = self.status_script[min(self.status_idx, len(self.status_script) - 1)]
                self.status_idx += 1
                s1 = item.get("s1State", "in_vehicle")
                motion = item.get("motionEma", 3.2)
            else:
                s1, motion = "in_vehicle", 3.5

            return {
                "ok": True,
                "connected": self.connected,
                "streamFPS": 60 if self.connected else 0,
                "s1State": s1,
                "motionEma": motion,
                "aiRunning": self.ai_running,
                "vlmAssistEnabled": self.vlm_assist_enabled,
                "gpsDetected": gps_detected,
                "hasGpsAux": has_gps_aux,
                "navSteerAux": nav_steer_aux,
                "hasRoad": True,
                "roadCenterX": 0.10,
                "upperHoodLCR": [0.75, 0.80, 0.78],
                "rawFrameDiff": 2.5,
                "rawNeuralRiskProb": 0.05,
                "minimalFSM": {
                    "active": self.fsm_active,
                    "entrySkill": self.fsm_entry,
                },
            }

    def start_clip(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            self.clip_counter += 1
            label = str(payload.get("label") or "clip")
            fps = int(payload.get("fps", 30))
            duration_sec = float(payload.get("durationSec", 1.0))
            sample_mode = str(payload.get("sampleMode") or "audit")
            step_mode = bool(payload.get("stepMode", False))
            if step_mode:
                self.ai_running = True

            stamp = f"20261225_00{40 + self.clip_counter:02d}15"
            cdir = self.clips_root / f"{stamp}_{label}"
            cdir.mkdir(parents=True, exist_ok=True)
            clip_path = cdir / "clip.mp4"
            tel_path = cdir / "telemetry.jsonl"
            meta_path = cdir / "meta.json"

            # Emit realistic synthetic telemetry rows + mp4 bytes
            clip_path.write_bytes(b"\x00\x00\x00\x18ftypmp42MOCK_H264_CLIP")
            rows = [
                {
                    "frameIdx": 0, "tSec": 0.0, "s1State": "in_vehicle", "motionEma": 0.15,
                    "fsmActive": True, "fsmTag": "pos:throttle_floor", "divergenceDetected": True,
                },
                {
                    "frameIdx": 1, "tSec": 0.033, "s1State": "in_vehicle", "motionEma": 4.2,
                    "fsmActive": True, "fsmTag": "neural_passthrough", "divergenceDetected": False,
                },
                {
                    "frameIdx": 2, "tSec": 0.067, "s1State": "in_vehicle", "motionEma": 4.8,
                    "fsmActive": True, "fsmTag": "pos:upper_hood_brake", "divergenceDetected": True,
                },
                {
                    "frameIdx": 3, "tSec": 0.1, "s1State": "menu" if "closed_loop" in label else "in_vehicle",
                    "motionEma": 0.05 if "closed_loop" in label else 3.9,
                    "fsmActive": True, "fsmTag": "pos:sell_car_menu" if "closed_loop" in label else "neural_passthrough",
                    "divergenceDetected": "closed_loop" in label,
                },
            ]
            tel_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            div_count = sum(1 for r in rows if r["divergenceDetected"])
            meta = {
                "ok": True,
                "folderPath": str(cdir),
                "clipPath": str(clip_path),
                "telemetryPath": str(tel_path),
                "metaPath": str(meta_path),
                "frameCount": len(rows),
                "durationSec": duration_sec,
                "targetDurationSec": duration_sec,
                "fps": fps,
                "label": label,
                "sampleMode": sample_mode,
                "divergenceFrames": div_count,
                "stopReason": "duration_reached",
                "createdAtISO": "2026-12-25T00:45:00Z",
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self.current_clip = meta
            self.recording = True
            self.recording_end_mono = time.monotonic() + min(duration_sec, 0.25)
            return {
                "ok": True,
                "recording": True,
                "clipDir": str(cdir),
                "clipPath": str(clip_path),
                "telemetryPath": str(tel_path),
                "metaPath": str(meta_path),
                "fps": fps,
                "label": label,
                "sampleMode": sample_mode,
                "stepMode": step_mode,
            }

    def clip_status(self) -> Dict[str, Any]:
        with self.lock:
            if self.recording and time.monotonic() >= self.recording_end_mono:
                self.recording = False
                self.last_meta = self.current_clip
                self.ai_running = False
            return {
                "ok": True,
                "recording": self.recording,
                "finalizing": False,
                "frameCount": (self.last_meta or {}).get("frameCount", 0),
                "divergenceFrames": (self.last_meta or {}).get("divergenceFrames", 0),
                "lastClipPath": (self.last_meta or {}).get("clipPath", ""),
                "lastMeta": self.last_meta,
            }

    def stop_clip(self) -> Dict[str, Any]:
        with self.lock:
            was_rec = self.recording
            self.recording = False
            self.ai_running = False
            self.fsm_active = False
            if self.current_clip is not None:
                self.current_clip["stopReason"] = "manual_stop"
                self.last_meta = self.current_clip
            return {
                "ok": True,
                "recording": False,
                "wasRecording": was_rec,
                "clipPath": (self.last_meta or {}).get("clipPath", ""),
                "telemetryPath": (self.last_meta or {}).get("telemetryPath", ""),
                "metaPath": (self.last_meta or {}).get("metaPath", ""),
                "frameCount": (self.last_meta or {}).get("frameCount", 0),
                "divergenceFrames": (self.last_meta or {}).get("divergenceFrames", 0),
                "lastMeta": self.last_meta,
            }


def _make_mock_handler(state: _MockPS5State):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/help" or path.startswith("/help/"):
                self._send_json({
                    "ok": True,
                    "service": "PS5 AI Studio Mock API",
                    "helpTopics": [{"path": "/help"}, {"path": "/help/control"}, {"path": "/help/fsm"}, {"path": "/help/status"}],
                })
            elif path == "/api/v3/status":
                self._send_json(state.next_status())
            elif path == "/api/v3/clip/status":
                self._send_json(state.clip_status())
            elif path == "/api/frame.jpg":
                jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF_MOCK_PS5_FRAME\xff\xd9"
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self._send_json({"ok": False, "error": f"not found: {path}"}, code=404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._read_json()
            if path == "/api/control":
                with state.lock:
                    state.control_calls.append(body)
                    if state.scenario_mode == "closed_loop_stuck_then_menu" and "steps" in body:
                        state.closed_loop_recovered = True
                self._send_json({"ok": True, "queuedSteps": len(body.get("steps", [])) or 1})
            elif path == "/api/control/release":
                with state.lock:
                    state.release_calls += 1
                self._send_json({"ok": True, "released": True})
            elif path == "/api/v3/config":
                with state.lock:
                    if "vlmAssistEnabled" in body:
                        state.vlm_assist_enabled = bool(body["vlmAssistEnabled"])
                self._send_json({"ok": True, "vlmAssistEnabled": state.vlm_assist_enabled})
            elif path == "/api/v3/goal":
                with state.lock:
                    state.goal = str(body.get("goal") or "")
                self._send_json({"ok": True, "goal": state.goal})
            elif path == "/api/v3/fsm/load":
                with state.lock:
                    state.fsm_scripts = list(body.get("scriptPaths") or [])
                    state.fsm_entry = str(body.get("entrySkill") or "")
                    state.fsm_active = bool(body.get("active", True))
                self._send_json({"ok": True, "active": state.fsm_active, "entrySkill": state.fsm_entry})
            elif path == "/api/v3/fsm/stop":
                with state.lock:
                    state.fsm_active = False
                self._send_json({"ok": True, "active": False})
            elif path == "/api/v3/clip/record":
                self._send_json(state.start_clip(body))
            elif path == "/api/v3/clip/stop":
                self._send_json(state.stop_clip())
            elif path == "/api/action":
                act = str(body.get("action") or "")
                with state.lock:
                    state.action_calls.append(act)
                    if act == "connect":
                        state.connected = True
                    elif act == "disconnect":
                        state.connected = False
                    elif act == "start_ai":
                        state.ai_running = True
                    elif act == "stop_ai":
                        state.ai_running = False
                self._send_json({"ok": True, "action": act})
            else:
                self._send_json({"ok": False, "error": f"not found: {path}"}, code=404)

    return Handler


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def run_self_test() -> int:
    """Comprehensive zero-PS5-interference self-test using a local mock `:8766` HTTP server."""
    with tempfile.TemporaryDirectory(prefix="v3_web_sim_mission_selftest_") as tmp:
        clips_root = Path(tmp) / "clips_native"
        clips_root.mkdir(parents=True)
        state = _MockPS5State(clips_root)
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            api = MissionAPI(base=f"http://127.0.0.1:{port}", timeout=3.0)

            # 1) Preflight (GET /help, GET /api/v3/status, GET /api/v3/clip/status, GET /api/frame.jpg)
            snap_file = Path(tmp) / "preflight.jpg"
            pf = run_preflight(api, save_frame=snap_file)
            assert pf["ok"] is True and pf["helpOk"] is True and pf["connected"] is True
            assert pf["frameOk"] is True and snap_file.exists() and snap_file.read_bytes().startswith(b"\xff\xd8")

            # 2) waypoint-paynspray --record (verifies exact button sequence + vlmAssist=false + named MP4)
            wp = run_waypoint_paynspray(
                api,
                record=True,
                duration=0.2,
                fps=30,
                label="waypoint_paynspray",
                pre_roll=0.02,
                settle_after=0.02,
                save_frames=True,
                poll_interval=0.04,
            )
            assert wp["ok"] is True and wp["recorded"] is True
            assert wp["vlmAssistEnabled"] is False
            assert wp["stepCount"] == len(build_waypoint_nearest_paynspray_steps())
            assert len(state.control_calls) == 1
            sent_steps = state.control_calls[0]["steps"]
            assert sent_steps[0]["buttons"] == ["options"] and sent_steps[-1]["buttons"] == ["options"]
            assert sent_steps[3]["duration"] >= 2.00, "map fade-in settle after cross must be >= 2.00s"
            assert sum(1 for s in sent_steps if s.get("buttons") == ["dpad_down"]) == 5
            assert sum(1 for s in sent_steps if s.get("buttons") == ["dpad_right"]) == 2
            assert wp["namedMp4Path"] and Path(wp["namedMp4Path"]).exists()
            assert Path(wp["namedMp4Path"]).name.endswith("_waypoint_paynspray.mp4")
            assert wp["frames"]["before"]["isJpeg"] and wp["frames"]["after"]["isJpeg"]

            # 2b) waypoint-paynspray --use-fsm --record (verifies JS set_paynspray_waypoint path too)
            wp_fsm = run_waypoint_paynspray(
                api,
                record=True,
                duration=0.2,
                fps=30,
                label="waypoint_paynspray_fsm",
                use_fsm=True,
                poll_interval=0.04,
            )
            assert wp_fsm["ok"] is True and wp_fsm["mode"] == "fsm_set_paynspray_waypoint"
            assert state.fsm_entry == "set_paynspray_waypoint"
            assert wp_fsm["namedMp4Path"] and Path(wp_fsm["namedMp4Path"]).exists()
            assert Path(wp_fsm["namedMp4Path"]).name.endswith("_waypoint_paynspray_fsm.mp4")

            # 3) batch-trial --count 2 (starts disconnected -> auto-reconnects, enforces vlmAssist=false, prints crisp table)
            state.connected = False
            state.vlm_assist_enabled = True
            bt = run_batch_trials(
                api,
                count=2,
                duration=0.15,
                fps=30,
                label_prefix="mock_pns_explore",
                entry="steal_and_sell_car",
                goal="steal_and_sell_car",
                cooldown=0.02,
                poll_interval=0.04,
                reconnect_timeout=3.0,
            )
            assert bt["ok"] is True and bt["count"] == 2
            assert bt["reconnectCount"] == 1 and "connect" in state.action_calls
            assert state.vlm_assist_enabled is False
            assert state.goal == "steal_and_sell_car"
            assert state.fsm_entry == "steal_and_sell_car"
            assert len(bt["trials"]) == 2
            for i, tr in enumerate(bt["trials"], start=1):
                assert tr["namedMp4Path"] and Path(tr["namedMp4Path"]).exists()
                assert Path(tr["namedMp4Path"]).name.endswith(f"_mock_pns_explore_t{i:02d}.mp4")
                assert tr["frameCount"] == 4 and tr["divergenceFrames"] == 2
                assert tr["telemetrySummary"]["s1StateCounts"]["in_vehicle"] == 4
            assert "mock_pns_explore_t01" in bt["summaryTable"]
            assert "mock_pns_explore_t02" in bt["summaryTable"]
            assert "in_vehicle:4" in bt["summaryTable"]

            # 4) closed-loop-drive (verifies stuck recovery when motionEma < 0.3 AND menu_detected + stop_on_menu!)
            state.scenario_mode = "closed_loop_stuck_then_menu"
            state.closed_loop_recovered = False
            state.closed_loop_polls_after_recovery = 0
            # Keep mock recording active long enough for stuck -> recovery -> menu cycle
            orig_start_clip = state.start_clip

            def _long_clip(payload: Dict[str, Any]) -> Dict[str, Any]:
                out = orig_start_clip(payload)
                state.recording_end_mono = time.monotonic() + 3.0
                return out

            state.start_clip = _long_clip  # type: ignore[method-assign]
            cl = run_closed_loop_drive(
                api,
                duration=2.5,
                fps=30,
                entry="opt_a_toggle_shield",
                label="closed_loop_pns_test",
                poll_interval=0.05,
                stuck_threshold=0.3,
                stuck_sec=0.12,
                recovery_cooldown=0.2,
                max_recoveries=2,
                menu_confirm_polls=1,
                stop_on_menu=True,
                arrival_confirm_polls=2,
                capture_event_frames=True,
            )
            assert cl["ok"] is True
            assert cl["stuckRecoveries"] == 1, f"expected 1 stuck recovery, got {cl['stuckRecoveries']}"
            assert cl["arrivalDetected"] is True and cl["arrivalCount"] == 1, "expected exactly 1 sustained arrival (1-poll flicker must be ignored!)"
            assert cl["menuDetected"] is True, "expected Pay 'n' Spray menu detection"
            assert cl["evTrapDetected"] is False
            assert detect_anti_theft_ev_ocr({"v3LiveOCRSample": ["□ 爬出"]}).startswith("爬出")
            assert detect_anti_theft_ev_ocr({"v3LiveOCRSample": ["給點顏色噴漆店"]}) == ""
            assert cl["stoppedEarlyReason"] == "menu_detected"
            assert cl["gpsSummary"]["everHadGps"] is True
            assert cl["gpsSummary"]["gpsTruePolls"] >= 1 and cl["gpsSummary"]["gpsFalsePolls"] >= 2
            assert cl["gpsSummary"]["maxAbsNavSteerAux"] >= 0.35
            event_types = [e["type"] for e in cl["events"]]
            assert event_types == ["stuck_recovery", "arrival_detected", "menu_detected"], f"unexpected events: {event_types}"
            for ev in cl["events"]:
                assert "gpsDetected" in ev and "navSteerAux" in ev
                assert ev["frame"]["isJpeg"] and Path(ev["frame"]["path"]).exists()
            assert cl["namedMp4Path"] and Path(cl["namedMp4Path"]).exists()
            assert Path(cl["namedMp4Path"]).name.endswith("_closed_loop_pns_test.mp4")
            assert format_named_mp4_filename(cl["clip"]["clipPath"], label="closed_loop_pns_test") == Path(cl["namedMp4Path"]).name

            # 5) gps-drive pure control law + live mock closed-loop test (10 Hz /api/control + stuck + arrival + menu!)
            # Right-hand lane centering: roadCenterX=-0.20 in right lane must drive straight (~0.0), NOT left into oncoming!
            ctrl_lane, tag_lane = compute_gps_drive_control({
                "gpsDetected": False, "hasRoad": True, "roadCenterX": -0.20,
                "upperHoodLCR": [0.8, 0.8, 0.8], "motionEma": 4.0,
            })
            assert tag_lane == "road_only" and abs(ctrl_lane["lx"]) <= 0.02, f"expected straight in right lane, got {ctrl_lane}"
            # OCR turn-by-turn banner (`右轉 80 英尺` -> RIGHT, `左轉 60 英尺` -> LEFT) + fuel warning
            ctrl_ocr_r, tag_ocr_r = compute_gps_drive_control({
                "gpsDetected": True, "navSteerAux": 0.1, "hasRoad": True, "roadCenterX": -0.25,
                "v3LiveOCRSample": ["右轉 80 英尺", "燃料即將耗盡"], "motionEma": 3.0,
            })
            assert tag_ocr_r == "ocr_turn_right" and ctrl_ocr_r["lx"] > 0.30
            _, _, fuel_flag = parse_turn_banner_ocr({"v3LiveOCRSample": ["燃料即將耗盡"]})
            assert fuel_flag is True
            ctrl_ocr_l, tag_ocr_l = compute_gps_drive_control({
                "gpsDetected": True, "navSteerAux": -0.1, "hasRoad": True, "roadCenterX": 0.2,
                "v3LiveOCRSample": ["左轉 60 英尺"], "motionEma": 3.0,
            })
            assert tag_ocr_l == "ocr_turn_left" and ctrl_ocr_l["lx"] < -0.30
            ctrl_turn, tag_turn = compute_gps_drive_control({
                "gpsDetected": True, "hasGpsAux": True, "navSteerAux": 0.78,
                "hasRoad": True, "roadCenterX": -0.10, "upperHoodLCR": [0.8, 0.8, 0.8],
                "motionEma": 2.5,
            })
            assert tag_turn == "gps_road_blend" and ctrl_turn["lx"] > 0.25 and "buttons" not in ctrl_turn
            ctrl_obs, tag_obs = compute_gps_drive_control({
                "gpsDetected": True, "navSteerAux": 0.0, "hasRoad": True, "roadCenterX": 0.0,
                "upperHoodLCR": [0.20, 0.10, 0.85], "motionEma": 3.5,
            })
            assert tag_obs == "obstacle_brake" and ctrl_obs["lx"] > 0.5 and ctrl_obs["l2"] >= 0.7 and ctrl_obs["r2"] == 0.0
            ctrl_crash, tag_crash = compute_gps_drive_control({"rawFrameDiff": 42.0, "upperHoodLCR": [0.8, 0.5, 0.2]})
            assert tag_crash == "crash_cut_brake" and ctrl_crash["l2"] == 0.88 and ctrl_crash["lx"] < 0.0

            # 5a) Verify gps-drive refuses to start on foot unless --assume-in-vehicle/--allow-on-foot is set
            state.scenario_mode = "default"
            state.status_script = [{"s1State": "on_foot", "motionEma": 0.1}]
            state.status_idx = 0
            ctrl_before = len(state.control_calls)
            gd_refused = run_gps_drive(api, duration=1.0, fps=30, label="should_refuse_onfoot", assume_in_vehicle=False)
            assert gd_refused["ok"] is False and gd_refused["error"] == "refused_not_in_vehicle"
            assert len(state.control_calls) == ctrl_before, "refused gps-drive must send ZERO /api/control calls"

            # 5b) Even with --allow-on-foot, sustained on_foot with zero in_vehicle triggers on_foot_watchdog_abort!
            gd_abort = run_gps_drive(
                api,
                duration=2.0,
                fps=30,
                label="onfoot_watchdog_abort_test",
                hz=15.0,
                assume_in_vehicle=True,
                max_on_foot_without_vehicle_sec=0.18,
                capture_event_frames=True,
            )
            assert gd_abort["ok"] is True and gd_abort["stoppedEarlyReason"] == "on_foot_watchdog_abort"
            assert any(e["type"] == "on_foot_watchdog_abort" for e in gd_abort["events"])

            # 5c) Post-ejection watchdog (#209): started in_vehicle, then yanked onto asphalt (on_foot, motion<2.0) -> aborts!
            state.status_script = [
                {"s1State": "in_vehicle", "motionEma": 2.5},
                {"s1State": "in_vehicle", "motionEma": 2.8},
                {"s1State": "on_foot", "motionEma": 0.4},
            ]
            state.status_idx = 0
            gd_eject = run_gps_drive(
                api,
                duration=2.5,
                fps=30,
                label="ejected_watchdog_abort_test",
                hz=15.0,
                assume_in_vehicle=False,
                max_consecutive_on_foot_sec=0.18,
                capture_event_frames=True,
            )
            assert gd_eject["ok"] is True and gd_eject["stoppedEarlyReason"] == "ejected_on_foot_abort"
            assert any(e["type"] == "ejected_on_foot_abort" for e in gd_eject["events"])
            state.status_script = []

            # Verify build_k3_circle_mash_steps() emits rapid circle taps + throttle kick
            hw_seq = build_k3_circle_mash_steps(10)
            assert sum(1 for s in hw_seq if s.get("buttons") == ["circle"]) == 10
            assert hw_seq[-1].get("r2", 0) >= 0.45

            state.scenario_mode = "closed_loop_stuck_then_menu"
            state.closed_loop_recovered = False
            state.closed_loop_polls_after_recovery = 0
            gd = run_gps_drive(
                api,
                duration=4.5,
                fps=30,
                label="gps_drive_pns_test",
                hz=15.0,
                stuck_threshold=2.0,
                stuck_sec=0.14,
                recovery_cooldown=0.20,
                max_recoveries=2,
                menu_confirm_polls=1,
                stop_on_menu=True,
                arrival_confirm_polls=2,
                arrival_grace_sec=0.10,
                capture_event_frames=True,
            )
            assert gd["ok"] is True and gd["command"] == "gps-drive"
            assert gd["controlCalls"] >= 3
            assert (gd["hotwireAttempts"] + gd["stuckRecoveries"]) >= 1
            assert gd["arrivalDetected"] is True and gd["arrivalCount"] == 1
            assert gd["menuDetected"] is True and gd["stoppedEarlyReason"] == "menu_detected"
            assert gd["namedMp4Path"] and Path(gd["namedMp4Path"]).exists()
            assert Path(gd["namedMp4Path"]).name.endswith("_gps_drive_pns_test.mp4")
            assert gd["frames"]["start"]["isJpeg"] and gd["frames"]["end"]["isJpeg"]
        finally:
            server.shutdown()
            server.server_close()

    print(
        "WEB_SIM_MISSION_SELF_TEST_PASSED "
        "(mock :8766 server — preflight + waypoint-paynspray + batch-trial + closed-loop-drive + 10Hz gps-drive + YYYYMMDD_HHMM_<meaning>.mp4 verified)"
    )
    return 0


def _print_result(result: Dict[str, Any], as_json: bool, report_path: Optional[Path] = None) -> None:
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    cmd = result.get("command")
    if cmd == "batch-trial":
        print(result.get("summaryTable", ""))
        print(
            f"\nBatch complete: {result['count']} trials | reconnects={result['reconnectCount']} | "
            f"entry={result['entrySkill']} | fps={result['fps']}"
        )
        for tr in result.get("trials", []):
            print(f"  - Trial #{tr['trialIndex']}: {tr.get('namedMp4Path') or tr.get('clipPath')}")
        if report_path is not None:
            print(f"Report written: {report_path}")
        return

    if cmd == "waypoint-paynspray":
        tel = result.get("telemetrySummary") or {}
        print(
            f"[waypoint-paynspray] ok={result['ok']} mode={result['mode']} steps={result['stepCount']} "
            f"vlmAssist={result['vlmAssistEnabled']} recorded={result['recorded']}"
        )
        if result.get("namedMp4Path"):
            print(
                f"  namedMp4Path: {result['namedMp4Path']} "
                f"(frames={tel.get('frameCount', 0)}, s1={format_counts_compact(tel.get('s1StateCounts') or {})})"
            )
        print(f"  statusAfter : {result.get('statusAfter')}")
        return

    if cmd == "closed-loop-drive":
        tel = result.get("telemetrySummary") or {}
        gps = result.get("gpsSummary") or {}
        print(
            f"[closed-loop-drive] ok={result['ok']} entry={result['entrySkill']} polls={result['polls']} "
            f"menuDetected={result['menuDetected']} arrivalDetected={result.get('arrivalDetected')} "
            f"stuckRecoveries={result['stuckRecoveries']} earlyStop={result['stoppedEarlyReason']}"
        )
        print(
            f"  gps/nav     : everHadGps={gps.get('everHadGps')} truePolls={gps.get('gpsTruePolls')} "
            f"falsePolls={gps.get('gpsFalsePolls')} lastGps={gps.get('lastGpsDetected')} "
            f"meanNavSteerAux={gps.get('meanNavSteerAux')} maxAbsNavSteerAux={gps.get('maxAbsNavSteerAux')}"
        )
        print(
            f"  telemetry   : frames={tel.get('frameCount', 0)} div={tel.get('divergenceFrames', 0)} "
            f"s1=[{format_counts_compact(tel.get('s1StateCounts') or {})}] "
            f"tags=[{format_counts_compact(tel.get('fsmTagCounts') or {})}]"
        )
        if result.get("namedMp4Path"):
            print(f"  namedMp4Path: {result['namedMp4Path']}")
        for ev in result.get("events", []):
            frame_p = (ev.get("frame") or {}).get("path", "") if isinstance(ev.get("frame"), dict) else ""
            print(
                f"  event       : t={ev.get('tSec')}s type={ev.get('type')} s1={ev.get('s1State', '')} "
                f"motion={ev.get('motionEma', '')} gps={ev.get('gpsDetected', '')} navSteer={ev.get('navSteerAux', '')}"
                + (f" frame={frame_p}" if frame_p else "")
            )
        return

    if cmd == "gps-drive":
        if not result.get("ok"):
            print(f"[gps-drive] REFUSED ok=False error={result.get('error')} s1State={result.get('s1State')} — {result.get('detail', '')}")
            return
        tel = result.get("telemetrySummary") or {}
        gps = result.get("gpsSummary") or {}
        print(
            f"[gps-drive] ok={result['ok']} hz={result['hz']} ticks={result['ticks']} ctrlCalls={result['controlCalls']} "
            f"menuDetected={result['menuDetected']} arrivalDetected={result.get('arrivalDetected')} "
            f"stuckRecoveries={result['stuckRecoveries']} earlyStop={result['stoppedEarlyReason']}"
        )
        print(
            f"  gps/nav     : everHadGps={gps.get('everHadGps')} truePolls={gps.get('gpsTruePolls')} "
            f"falsePolls={gps.get('gpsFalsePolls')} lastGps={gps.get('lastGpsDetected')} "
            f"meanNavSteerAux={gps.get('meanNavSteerAux')} maxAbsNavSteerAux={gps.get('maxAbsNavSteerAux')}"
        )
        print(
            f"  modes       : {format_counts_compact(result.get('modeCounts') or {}, max_items=6)}"
        )
        print(
            f"  telemetry   : frames={tel.get('frameCount', 0)} div={tel.get('divergenceFrames', 0)} "
            f"s1=[{format_counts_compact(tel.get('s1StateCounts') or {})}]"
        )
        if result.get("namedMp4Path"):
            print(f"  namedMp4Path: {result['namedMp4Path']}")
        for ev in result.get("events", []):
            frame_p = (ev.get("frame") or {}).get("path", "") if isinstance(ev.get("frame"), dict) else ""
            print(
                f"  event       : t={ev.get('tSec')}s type={ev.get('type')} s1={ev.get('s1State', '')} "
                f"motion={ev.get('motionEma', '')} gps={ev.get('gpsDetected', '')} navSteer={ev.get('navSteerAux', '')}"
                + (f" frame={frame_p}" if frame_p else "")
            )
        return

    print(json.dumps(result, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    # Shared options accepted either before OR after the subcommand
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base", default=argparse.SUPPRESS, help="PS5 AI Studio HTTP base URL (default: http://127.0.0.1:8766)")
    common.add_argument("--timeout", type=float, default=argparse.SUPPRESS, help="HTTP request timeout seconds")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit strict JSON to stdout")
    common.add_argument("--report-path", type=Path, default=argparse.SUPPRESS, help="Optional path to save full JSON report")

    p = argparse.ArgumentParser(
        description="PS5 AI Studio — Web API Simulation & Closed-Loop Mission Orchestrator (:8766)"
    )
    p.add_argument("--base", default=DEFAULT_BASE_URL, help="PS5 AI Studio HTTP base URL (default: http://127.0.0.1:8766)")
    p.add_argument("--timeout", type=float, default=6.0, help="HTTP request timeout seconds")
    p.add_argument("--json", action="store_true", help="Emit strict JSON to stdout")
    p.add_argument("--report-path", type=Path, default=None, help="Optional path to save full JSON report")
    p.add_argument("--self-test", action="store_true", help="Run zero-PS5-interference mock HTTP self-test")

    sub = p.add_subparsers(dest="cmd")

    # 1. preflight
    p_pf = sub.add_parser("preflight", parents=[common], help="Read-only connectivity, /help, /api/v3/status, and /api/frame.jpg check")
    p_pf.add_argument("--save-frame", type=Path, default=None, help="Optional path to save a live /api/frame.jpg snapshot")

    # 2. waypoint-paynspray
    p_wp = sub.add_parser("waypoint-paynspray", parents=[common], help="Set GPS waypoint to nearest 給點顏色噴漆店 (zero-VLM) + optional 30 FPS clip")
    p_wp.add_argument("--record", action="store_true", help="Simultaneously record a native clip (YYYYMMDD_HHMM_<label>.mp4)")
    p_wp.add_argument("--duration", type=float, default=15.0, help="Recording duration in seconds (default: 15)")
    p_wp.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Recording FPS (default: 30)")
    p_wp.add_argument("--label", default="waypoint_paynspray", help="Clip meaning label (default: waypoint_paynspray)")
    p_wp.add_argument("--use-fsm", action="store_true", help="Run via Minimal FSM `set_paynspray_waypoint` instead of `/api/control`")
    p_wp.add_argument("--pre-roll", type=float, default=0.4, help="Seconds after record start before sending menu inputs")
    p_wp.add_argument("--settle-after", type=float, default=0.8, help="Seconds to wait after sequence when not recording")
    p_wp.add_argument("--goal", default="", help="Optional S2 goal to set via POST /api/v3/goal")
    p_wp.add_argument("--save-frames", action="store_true", help="Save before/after /api/frame.jpg snapshots inside clip dir")
    p_wp.add_argument("--no-reconnect", action="store_true", help="Do not auto-reconnect if connected == false")

    # 3. batch-trial
    p_bt = sub.add_parser("batch-trial", parents=[common], help="Run N consecutive 30 FPS zero-VLM exploration trials with summary table")
    p_bt.add_argument("--count", type=int, default=3, help="Number of consecutive trials (default: 3)")
    p_bt.add_argument("--duration", type=float, default=35.0, help="Seconds per trial (default: 35)")
    p_bt.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Recording FPS (default: 30)")
    p_bt.add_argument("--label-prefix", default="batch_trial", help="Label prefix for YYYYMMDD_HHMM_<prefix>_tNN.mp4")
    p_bt.add_argument("--entry", default="steal_and_sell_car", help="FSM entry skill (default: steal_and_sell_car)")
    p_bt.add_argument("--scripts", nargs="+", default=None, help="Explicit FSM scriptPaths (auto-resolved if omitted)")
    p_bt.add_argument("--entry-cfg", default="{}", help="JSON object for entryCfg")
    p_bt.add_argument("--sample-mode", choices=["positive", "negative", "audit"], default="positive")
    p_bt.add_argument("--goal", default="steal_and_sell_car", help="POST /api/v3/goal value (pass '' to skip)")
    p_bt.add_argument("--cooldown", type=float, default=2.0, help="Pause seconds between trials (default: 2.0)")
    p_bt.add_argument("--slot", type=int, default=None, help="Optional Golden Save slot to reload before each trial")
    p_bt.add_argument("--fixture-id", default=None, help="Optional Golden Save fixture ID from golden_saves_manifest.json")
    p_bt.add_argument("--settle-sec", type=float, default=DEFAULT_SETTLE_SEC, help="Golden save load settle seconds")
    p_bt.add_argument("--poll-interval", type=float, default=0.5, help="Clip status poll interval seconds")
    p_bt.add_argument("--no-reconnect", action="store_true", help="Do not auto-reconnect if connected == false")

    # 4. closed-loop-drive
    p_cl = sub.add_parser("closed-loop-drive", parents=[common], help="30 FPS recording + live /api/v3/status monitor (menu detect + stuck recovery)")
    p_cl.add_argument("--duration", type=float, default=30.0, help="Recording duration in seconds (default: 30)")
    p_cl.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Recording FPS (default: 30)")
    p_cl.add_argument("--entry", default="opt_a_toggle_shield", help="FSM entry skill (default: opt_a_toggle_shield)")
    p_cl.add_argument("--scripts", nargs="+", default=None, help="Explicit FSM scriptPaths (auto-resolved if omitted)")
    p_cl.add_argument("--entry-cfg", default="{}", help="JSON object for entryCfg")
    p_cl.add_argument("--label", default="closed_loop_drive", help="Clip meaning label (default: closed_loop_drive)")
    p_cl.add_argument("--sample-mode", choices=["positive", "negative", "audit"], default="positive")
    p_cl.add_argument("--goal", default="", help="Optional S2 goal to set via POST /api/v3/goal")
    p_cl.add_argument("--poll-interval", type=float, default=0.5, help="Status poll interval in seconds (default: 0.5)")
    p_cl.add_argument("--stuck-threshold", type=float, default=0.3, help="motionEma threshold for stuck detection (default: 0.3)")
    p_cl.add_argument("--stuck-sec", type=float, default=3.0, help="Continuous low-motion seconds before recovery (default: 3.0)")
    p_cl.add_argument("--recovery-cooldown", type=float, default=6.0, help="Cooldown seconds between recoveries (default: 6.0)")
    p_cl.add_argument("--max-recoveries", type=int, default=4, help="Max stuck recovery maneuvers per run (default: 4)")
    p_cl.add_argument("--menu-confirm-polls", type=int, default=1, help="Consecutive s1==menu polls to confirm Pay 'n' Spray menu")
    p_cl.add_argument("--stop-on-menu", action="store_true", help="Stop recording & AI cleanly when s1State == 'menu' is detected")
    p_cl.add_argument("--arrival-motion-threshold", type=float, default=0.25, help="motionEma threshold after GPS drops to snap Pay 'n' Spray arrival frame (default: 0.25)")
    p_cl.add_argument("--arrival-confirm-polls", type=int, default=3, help="Consecutive low-motion GPS-off polls to confirm arrival and ignore 1-poll flickers (default: 3)")
    p_cl.add_argument("--arrival-grace-sec", type=float, default=3.0, help="Grace seconds after arrival before allowing stuck recovery (default: 3.0)")
    p_cl.add_argument("--stop-on-arrival", action="store_true", help="Stop recording & AI cleanly when GPS arrival stop is detected")
    p_cl.add_argument("--abort-on-ev-trap", action="store_true", help="Stop recording & AI cleanly if OCR detects anti-theft autonomous EV trap (□ 爬出)")
    p_cl.add_argument("--no-event-frames", action="store_true", help="Skip /api/frame.jpg snapshots on menu/arrival/stuck events")
    p_cl.add_argument("--no-reconnect", action="store_true", help="Do not auto-reconnect if connected == false")

    # 5. gps-drive
    p_gd = sub.add_parser("gps-drive", parents=[common], help="10 Hz closed-loop /api/control GPS driver (navSteerAux + roadCenterX + upperHoodLCR + unstuck) @ 30 FPS")
    p_gd.add_argument("--duration", type=float, default=45.0, help="Recording duration in seconds (default: 45)")
    p_gd.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Recording FPS (default: 30)")
    p_gd.add_argument("--label", default="gps_drive_pns", help="Clip meaning label (default: gps_drive_pns)")
    p_gd.add_argument("--hz", type=float, default=10.0, help="Closed-loop control frequency Hz (default: 10.0)")
    p_gd.add_argument("--throttle", type=float, default=0.58, help="Base R2 cruise throttle [0.25..0.90] (default: 0.58)")
    p_gd.add_argument("--nav-weight", type=float, default=0.85, help="Weight for tanh(navSteerAux) GPS steering (default: 0.85)")
    p_gd.add_argument("--road-weight", type=float, default=0.25, help="Weight for right-lane-corrected roadCenterX (default: 0.25)")
    p_gd.add_argument("--lane-offset", type=float, default=0.20, help="Right-hand traffic lane offset added to roadCenterX (default: 0.20)")
    p_gd.add_argument("--steer-alpha", type=float, default=0.55, help="Steering EMA smoothing alpha [0.1..1.0] (default: 0.55)")
    p_gd.add_argument("--sample-mode", choices=["positive", "negative", "audit"], default="positive")
    p_gd.add_argument("--goal", default="", help="Optional S2 goal to set via POST /api/v3/goal")
    p_gd.add_argument("--stuck-threshold", type=float, default=2.0, help="motionEma threshold for stuck/burnout detection (default: 2.0)")
    p_gd.add_argument("--stuck-sec", type=float, default=2.5, help="Continuous low-motion seconds before reverse unstuck (default: 2.5)")
    p_gd.add_argument("--recovery-cooldown", type=float, default=5.5, help="Cooldown seconds between recoveries (default: 5.5)")
    p_gd.add_argument("--max-recoveries", type=int, default=6, help="Max stuck recovery maneuvers per run (default: 6)")
    p_gd.add_argument("--menu-confirm-polls", type=int, default=2, help="Consecutive s1==menu ticks to confirm Pay 'n' Spray menu (default: 2)")
    p_gd.add_argument("--no-stop-on-menu", action="store_true", help="Do NOT stop recording automatically when s1State == 'menu'")
    p_gd.add_argument("--arrival-motion-threshold", type=float, default=0.25, help="motionEma threshold after GPS drops to snap arrival frame (default: 0.25)")
    p_gd.add_argument("--arrival-confirm-polls", type=int, default=12, help="Consecutive low-motion GPS-off ticks to confirm arrival (default: 12 = 1.2s @ 10Hz)")
    p_gd.add_argument("--arrival-grace-sec", type=float, default=3.0, help="Grace seconds after arrival before allowing stuck recovery (default: 3.0)")
    p_gd.add_argument("--stop-on-arrival", action="store_true", help="Stop recording cleanly when GPS arrival stop is confirmed")
    p_gd.add_argument("--no-abort-on-ev-trap", action="store_true", help="Do NOT abort if OCR detects anti-theft EV trap (□ 爬出)")
    p_gd.add_argument("--assume-in-vehicle", "--allow-on-foot", dest="assume_in_vehicle", action="store_true", help="Allow starting even if s1State != in_vehicle (ONLY after visually confirming seated in car via /api/frame.jpg)")
    p_gd.add_argument("--max-on-foot-without-vehicle-sec", type=float, default=10.0, help="Auto-abort if s1 stays on_foot this many seconds without ever seeing in_vehicle (default: 10.0, 0=disable)")
    p_gd.add_argument("--max-consecutive-on-foot-sec", type=float, default=8.0, help="Post-ejection watchdog: auto-abort if s1 stays on_foot with motionEma<2.0 this many seconds even after in_vehicle (default: 8.0, 0=disable)")
    p_gd.add_argument("--no-event-frames", action="store_true", help="Skip /api/frame.jpg snapshots")
    p_gd.add_argument("--no-reconnect", action="store_true", help="Do not auto-reconnect if connected == false")

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.cmd:
        parser.print_help()
        return 1

    api = MissionAPI(base=args.base, timeout=args.timeout)

    if args.cmd == "preflight":
        res = run_preflight(api, save_frame=args.save_frame)
        _print_result(res, as_json=args.json, report_path=args.report_path)
        return 0

    if args.cmd == "waypoint-paynspray":
        res = run_waypoint_paynspray(
            api,
            record=args.record,
            duration=args.duration,
            fps=args.fps,
            label=args.label,
            use_fsm=args.use_fsm,
            pre_roll=args.pre_roll,
            settle_after=args.settle_after,
            goal=args.goal,
            save_frames=args.save_frames,
            auto_reconnect=not args.no_reconnect,
        )
        _print_result(res, as_json=args.json, report_path=args.report_path)
        return 0

    if args.cmd == "batch-trial":
        res = run_batch_trials(
            api,
            count=args.count,
            duration=args.duration,
            fps=args.fps,
            label_prefix=args.label_prefix,
            entry=args.entry,
            scripts=args.scripts,
            entry_cfg=json.loads(args.entry_cfg),
            sample_mode=args.sample_mode,
            goal=args.goal,
            cooldown=args.cooldown,
            slot=args.slot,
            fixture_id=args.fixture_id,
            settle_sec=args.settle_sec,
            auto_reconnect=not args.no_reconnect,
            poll_interval=args.poll_interval,
        )
        _print_result(res, as_json=args.json, report_path=args.report_path)
        return 0

    if args.cmd == "closed-loop-drive":
        res = run_closed_loop_drive(
            api,
            duration=args.duration,
            fps=args.fps,
            entry=args.entry,
            scripts=args.scripts,
            entry_cfg=json.loads(args.entry_cfg),
            label=args.label,
            sample_mode=args.sample_mode,
            goal=args.goal,
            poll_interval=args.poll_interval,
            stuck_threshold=args.stuck_threshold,
            stuck_sec=args.stuck_sec,
            recovery_cooldown=args.recovery_cooldown,
            max_recoveries=args.max_recoveries,
            menu_confirm_polls=args.menu_confirm_polls,
            stop_on_menu=args.stop_on_menu,
            arrival_motion_threshold=args.arrival_motion_threshold,
            arrival_confirm_polls=args.arrival_confirm_polls,
            arrival_grace_sec=args.arrival_grace_sec,
            stop_on_arrival=args.stop_on_arrival,
            abort_on_ev_trap=args.abort_on_ev_trap,
            capture_event_frames=not args.no_event_frames,
            auto_reconnect=not args.no_reconnect,
        )
        _print_result(res, as_json=args.json, report_path=args.report_path)
        return 0

    if args.cmd == "gps-drive":
        res = run_gps_drive(
            api,
            duration=args.duration,
            fps=args.fps,
            label=args.label,
            hz=args.hz,
            base_throttle=args.throttle,
            nav_weight=args.nav_weight,
            road_weight=args.road_weight,
            lane_offset=args.lane_offset,
            steer_alpha=args.steer_alpha,
            sample_mode=args.sample_mode,
            goal=args.goal,
            stuck_threshold=args.stuck_threshold,
            stuck_sec=args.stuck_sec,
            recovery_cooldown=args.recovery_cooldown,
            max_recoveries=args.max_recoveries,
            menu_confirm_polls=args.menu_confirm_polls,
            stop_on_menu=not args.no_stop_on_menu,
            arrival_motion_threshold=args.arrival_motion_threshold,
            arrival_confirm_polls=args.arrival_confirm_polls,
            arrival_grace_sec=args.arrival_grace_sec,
            stop_on_arrival=args.stop_on_arrival,
            abort_on_ev_trap=not args.no_abort_on_ev_trap,
            assume_in_vehicle=args.assume_in_vehicle,
            max_on_foot_without_vehicle_sec=args.max_on_foot_without_vehicle_sec,
            max_consecutive_on_foot_sec=args.max_consecutive_on_foot_sec,
            capture_event_frames=not args.no_event_frames,
            auto_reconnect=not args.no_reconnect,
        )
        _print_result(res, as_json=args.json, report_path=args.report_path)
        return 0 if res.get("ok") else 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
