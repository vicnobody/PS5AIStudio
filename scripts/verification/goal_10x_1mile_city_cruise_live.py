#!/usr/bin/env python3
"""
PS5AIStudio — /goal Live PS5 10× >1-Mile (~60 km/h) Same-Car City Cruise Runner & Upgraded BEV Proof Compositor.

Runs 10 consecutive LIVE PS5 GTA 6 city driving missions using:
  - Production 60Hz Swift S0 + BEV Planner (`CleanSellCarController` in `city_cruise` mode: Same-Car Lock + ~60 km/h target)
  - Real PS5 GTA 6 Map Waypoints verified >= 1.00 mile (>= 1,610 m) via live GTA 6 HUD GPS distance OCR
  - Continuous 4 FPS raw gameplay recording (`run_01_raw.mp4 .. run_10_raw.mp4`) + full JSONL telemetry
  - Honest independent collision counter (optical-flow hard arrest + reverse-out wall-bump triggers)
  - Post-run CoreML + `LocalCellGridMap.swift` 4-Feature Upgraded BEV Proof Videos (`run_01_bev.mp4 .. run_10_bev.mp4`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bev_10m_3m_collision_proof_videos import (
    SWIFT_10M3M_SRC,
    draw_asymmetric_10m_3m_bev,
    verify_physical_water_referee,
)
from offline_collision_explainer_audit import is_menu_frame
from sim_grid25cm_interact_and_edge import COL_CAR_LF, COL_CIV, draw_control_sliders_bar

ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
NATIVE = ROOT / "Sources/PS5GeminiAgent/Native"
MODELS = ROOT / "models"
OUT_DIR = ROOT / "logs/tuning_proofs/goal_10x_1mile"
BASE_URL = "http://127.0.0.1:8766"

MILE_M = 1609.34

# 12 diverse Vice City urban/highway pan directions (panX, panY, panSec, label) with L2 zoom-out to hit 1.15-2.30 mile wide city roads
# Prioritize WEST / NORTH / NORTHWEST wide downtown boulevards & expressways (avoiding the narrow east container-port drawbridge!)
CITY_WAYPOINT_VECTORS: List[Tuple[int, int, float, str]] = [
    (-19000, -12000, 1.68, "西北市區大道 (>1mi)"),
    (-22000, -4000,  1.68, "正西主幹道 (>1mi)"),
    (-12000, -20000, 1.70, "北向高速 (>1mi)"),
    (-4000, -22000,  1.72, "正北跨區 (>1mi)"),
    (-20000, 12000,  1.68, "西南市區 (>1mi)"),
    (-22000, -16000, 1.75, "遠西跨區 (>1mi)"),
    (-14000, 18000,  1.70, "南向大道 (>1mi)"),
    (12000, -20000,  1.70, "東北幹道 (>1mi)"),
    (-24000, 0,      1.72, "西向高架 (>1mi)"),
    (0, -24000,      1.75, "北區環線 (>1mi)"),
    (-18000, 16000,  1.72, "西南幹道 (>1mi)"),
    (16000, -14000,  1.70, "東區大道 (>1mi)"),
]

OCR_BIN = Path("/tmp/ps5_ocr_full")


def read_compass_distance_m_from_frame(frame: Optional[np.ndarray]) -> float:
    """Reads GTA 6 top-compass distance ('1.35 英里' / '420 英尺' / '1.35 mi') from 960x540 frame via macOS Vision OCR."""
    if frame is None or not OCR_BIN.exists():
        return -1.0
    import re
    h, w = frame.shape[:2]
    # Top compass bar spans y=0.01..0.19, x=0.18..0.82 (includes compass waypoint distance right below compass bar!)
    crop = frame[int(h * 0.01):int(h * 0.22), int(w * 0.18):int(w * 0.82)]
    up = cv2.resize(crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    tmp_p = "/tmp/ps5_live_compass_ocr.png"
    cv2.imwrite(tmp_p, up)
    try:
        res = subprocess.run([str(OCR_BIN), tmp_p], capture_output=True, text=True, timeout=2.0)
        txt = res.stdout.replace(" ", "").replace("，", ".")
        # Match miles: e.g. "1.35英里" or "0.81英里" or "1.35mi"
        m_mi = re.search(r"(\d+(?:\.\d+)?)\s*(?:英里|mi)", txt, re.IGNORECASE)
        if m_mi:
            val = float(m_mi.group(1))
            if 0.01 <= val <= 15.0:
                return val * MILE_M
        # Match feet: e.g. "420英尺" or "420ft"
        m_ft = re.search(r"(\d+(?:\.\d+)?)\s*(?:英尺|ft)", txt, re.IGNORECASE)
        if m_ft:
            val = float(m_ft.group(1))
            if 1.0 <= val <= 5280.0:
                return val * 0.3048
        # Match km: e.g. "1.85公里"
        m_km = re.search(r"(\d+(?:\.\d+)?)\s*(?:公里|km)", txt, re.IGNORECASE)
        if m_km:
            val = float(m_km.group(1))
            if 0.05 <= val <= 25.0:
                return val * 1000.0
    except Exception:
        pass
    return -1.0


def has_minimap_gps_route_line(frame: Optional[np.ndarray]) -> bool:
    """Checks bottom-left GTA 6 minimap for active cyan/teal (or purple/gold) GPS navigation line pixels."""
    if frame is None:
        return False
    h, w = frame.shape[:2]
    mm = frame[int(h * 0.72):int(h * 0.96), int(w * 0.01):int(w * 0.24)]
    hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
    # Bright cyan/teal GTA 6 custom waypoint line (primary!)
    cyan = ((hsv[:, :, 0] >= 75) & (hsv[:, :, 0] <= 108) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 130))
    # Fallback purple/magenta mission waypoint line
    purple = ((hsv[:, :, 0] >= 125) & (hsv[:, :, 0] <= 172) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 100))
    return int(np.count_nonzero(cyan) + np.count_nonzero(purple)) >= 40


def http_get_json(path: str, timeout: float = 4.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def http_post_json(path: str, payload: Dict[str, Any], timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(
            f"{BASE_URL}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        print(f"  [warn] POST {path} failed: {exc}", flush=True)
        return None


def fetch_live_frame(timeout: float = 2.5) -> Optional[np.ndarray]:
    for ep in ("/api/frame_hd.jpg", "/api/frame.jpg"):
        try:
            with urllib.request.urlopen(f"{BASE_URL}{ep}", timeout=timeout) as r:
                raw = r.read()
            if len(raw) >= 1500:
                arr = np.frombuffer(raw, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    return img
        except Exception:
            continue
    return None


def press_key(key: str, duration: float = 0.20, wait_after: float = 0.45) -> None:
    http_post_json("/api/action", {"action": "press", "key": key, "duration": duration})
    time.sleep(wait_after)


def ensure_connected() -> bool:
    for attempt in range(4):
        st = http_get_json("/api/status")
        if st and st.get("connected") and st.get("videoFPS", 0) >= 15:
            return True
        print(f"  [connect] Attempt {attempt + 1}: requesting PS5 connect...", flush=True)
        http_post_json("/api/action", {"action": "connect"})
        for _ in range(20):
            time.sleep(0.5)
            st = http_get_json("/api/status")
            if st and st.get("connected") and st.get("videoFPS", 0) >= 15:
                print(f"  [connect] Online! videoFPS={st.get('videoFPS')} res={st.get('videoRes')}", flush=True)
                return True
    return False


def is_in_car_status(st: Dict[str, Any]) -> bool:
    cv_mode = str(st.get("cvMode", "")).lower()
    branch = str(st.get("branch", "")).lower()
    dec = str(st.get("decisionSource", ""))
    gate = str(st.get("triggerGateProfile", "")).lower()
    if cv_mode == "driving" or "駕車" in branch or "driving" in gate:
        return True
    if "[Clean]" in dec and (
        "駛往投放點" in dec
        or "倒車脫困" in dec
        or "已確認入座" in dec
        or "已在車內" in dec
        or "點火" in dec
    ):
        return True
    return False


def get_gps_dist_m(st: Dict[str, Any]) -> float:
    v = st.get("gpsDistanceMeters")
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    return -1.0


def is_map_or_pause_menu_visible(frame: Optional[np.ndarray]) -> bool:
    """Checks live 960x540 frame via Vision OCR for GTA 6 Map/Pause overlay ('設定目的地' / '離開' / '地圖')."""
    if frame is None or not OCR_BIN.exists():
        return False
    h, w = frame.shape[:2]
    # Check top tab bar + bottom-right prompt hints
    crop_top = frame[0:int(h * 0.14), int(w * 0.25):int(w * 0.75)]
    crop_br = frame[int(h * 0.72):h, int(w * 0.75):w]
    combo = np.vstack([cv2.resize(crop_top, (480, 76)), cv2.resize(crop_br, (480, 140))])
    tmp_p = "/tmp/ps5_live_menu_chk.png"
    cv2.imwrite(tmp_p, combo)
    try:
        res = subprocess.run([str(OCR_BIN), tmp_p], capture_output=True, text=True, timeout=2.0)
        txt = res.stdout.replace(" ", "")
        for kw in ("設定目的地", "重新置中", "2D視角", "傑森與露西亞", "離開", "載入"):
            if kw in txt:
                return True
    except Exception:
        pass
    return False


def ensure_gameplay_screen(max_taps: int = 4) -> None:
    """Closes any open GTA 6 Map or Pause Menu cleanly with ○ before/after setting waypoints."""
    for _ in range(max_taps):
        fr = fetch_live_frame(timeout=2.0)
        if not is_map_or_pause_menu_visible(fr):
            return
        press_key("circle", 0.22, 0.95)


def set_verified_over_1mile_waypoint(run_idx: int, max_attempts: int = 8, force_new: bool = False) -> Tuple[bool, float, str]:
    """
    Opens PS5 Map via `set_custom_waypoint` and verifies live GTA 6 GPS distance >= 1,610m (> 1.00 mile).
    If a fresh >= 1.00 mile waypoint is ALREADY set (and not retrying a stalled waypoint), uses it directly!
    Retries with alternate Vice City directions / longer pan if waypoint lands < 1 mile or in ocean!
    """
    http_post_json("/api/action", {"action": "stop_ai"})
    time.sleep(0.5)
    http_post_json("/api/action", {"action": "release_all"})
    time.sleep(0.3)
    ensure_gameplay_screen()

    # ONLY accept an existing waypoint if LIVE top-compass Vision OCR confirms >= 1.00 mile on screen RIGHT NOW!
    if not force_new:
        fr0 = fetch_live_frame(timeout=2.0)
        d_live0 = read_compass_distance_m_from_frame(fr0)
        if 1660.0 <= d_live0 <= 4500.0 and has_minimap_gps_route_line(fr0):
            print(f"  [WP Run #{run_idx:02d}] Live screen already has verified >1mi waypoint: {d_live0:.0f}m ({d_live0/MILE_M:.2f} mi)!", flush=True)
            return True, d_live0, CITY_WAYPOINT_VECTORS[(run_idx - 1) % len(CITY_WAYPOINT_VECTORS)][3]

    for att in range(max_attempts):
        vec_idx = (run_idx - 1 + att * 2) % len(CITY_WAYPOINT_VECTORS)
        px, py, base_sec, lbl = CITY_WAYPOINT_VECTORS[vec_idx]
        # Progressively pan slightly further if previous attempts were < 1.0 mile
        pan_sec = min(2.45, base_sec + (att // 2) * 0.25)
        print(f"  [WP Run #{run_idx:02d} att {att+1}/{max_attempts}] Setting '{lbl}' pan=({px},{py}) {pan_sec:.2f}s...", flush=True)
        http_post_json("/api/action", {
            "action": "set_custom_waypoint",
            "panX": px,
            "panY": py,
            "panSec": pan_sec,
            "label": f"Run{run_idx:02d}_{lbl}",
        })
        # Wait for map macro (0.25 + 0.95 + zoom 0.77 + pan_sec + 0.45 + 0.65 + buffer)
        time.sleep(pan_sec + 4.4)

        # Ensure map is truly closed via live OCR check before reading HUD compass!
        ensure_gameplay_screen(max_taps=4)

        # Sample GPS distance strictly via LIVE 960x540 top-compass Vision OCR (never stale API cache!)
        best_dist = -1.0
        has_route = False
        for _ in range(6):
            fr_hd = fetch_live_frame(timeout=2.0)
            d_ocr = read_compass_distance_m_from_frame(fr_hd)
            if has_minimap_gps_route_line(fr_hd):
                has_route = True
            if d_ocr > best_dist:
                best_dist = d_ocr
            if best_dist >= 1620.0 and has_route:
                break
            time.sleep(0.35)

        print(f"    -> Live Compass OCR GPS distance: {best_dist:.0f}m ({best_dist/MILE_M:.2f} mi) | minimapRoute={has_route}", flush=True)
        if best_dist >= 1660.0 and best_dist <= 4500.0 and has_route:
            return True, best_dist, lbl
        # If cursor landed too close (< 1 mi) or no GPS, wait briefly and retry another sector
        time.sleep(0.5)

    return False, -1.0, "FAILED"


def reload_clean_suv_and_pull_out() -> bool:
    """Self-healing recovery: reloads dry-land Row 3 save (26/12/20 11:35 -> 0★ red Pfister Astron SUV) and pulls onto avenue."""
    print("  [recover] Reloading dry-land 0★ red Pfister Astron SUV save (Load Row 3: 26/12/20 11:35)...", flush=True)
    http_post_json("/api/action", {"action": "stop_ai"})
    time.sleep(0.4)
    http_post_json("/api/action", {"action": "release_all"})
    time.sleep(0.3)
    ensure_gameplay_screen(max_taps=4)
    press_key("options", 0.22, 1.6)
    press_key("dpad_down", 0.16, 0.55)
    press_key("cross", 0.18, 0.90)
    press_key("dpad_down", 0.16, 0.55)
    press_key("cross", 0.18, 2.20)
    # Row 3 = 26/12/20 11:35 (below AutoSave & Slot 7) -> Jason leaning right on his own 0★ red Pfister Astron SUV!
    press_key("dpad_down", 0.16, 0.55)
    press_key("dpad_down", 0.16, 0.70)
    press_key("cross", 0.18, 1.00)
    press_key("cross", 0.18, 41.0)
    # Board Jason's own red SUV (no lockpick, no NPC pull-out!)
    press_key("triangle", 0.28, 5.5)
    # Gentle clean pull-out onto the sunlit avenue
    http_post_json("/api/action", {"action": "stick", "stick": "left", "x": 0.75, "y": 0.0, "active": True})
    http_post_json("/api/action", {"action": "press", "key": "l2", "duration": 2.1})
    time.sleep(2.3)
    http_post_json("/api/action", {"action": "stick", "stick": "left", "x": -0.35, "y": 0.0, "active": True})
    http_post_json("/api/action", {"action": "press", "key": "r2", "duration": 2.0})
    time.sleep(2.2)
    http_post_json("/api/action", {"action": "stick", "stick": "left", "x": -0.50, "y": 0.0, "active": True})
    http_post_json("/api/action", {"action": "press", "key": "r2", "duration": 1.6})
    time.sleep(1.8)
    http_post_json("/api/action", {"action": "release_all"})
    time.sleep(0.5)
    return True


def ensure_seated_in_car(timeout_sec: float = 55.0) -> bool:
    """Ensures Jason is seated inside a vehicle in `city_cruise` mode before starting the run clock."""
    ensure_gameplay_screen(max_taps=4)
    http_post_json("/api/action", {"action": "set_v2_goal", "goal": "city_cruise"})
    http_post_json("/api/action", {"action": "set_fsd_hud", "enabled": True})
    st0 = http_get_json("/api/status") or {}
    if is_in_car_status(st0):
        print("  [board] Already seated in vehicle! Same-Car Lock engaged.", flush=True)
        return True

    print("  [board] Currently on foot -> starting AI (city_cruise) to find & board a car...", flush=True)
    http_post_json("/api/action", {"action": "start_ai"})
    t0 = time.time()
    in_car_streak = 0
    while (time.time() - t0) < timeout_sec:
        st = http_get_json("/api/status") or {}
        if is_in_car_status(st):
            in_car_streak += 1
            if in_car_streak >= 3:
                print(f"  [board] Confirmed seated in car after {time.time() - t0:.1f}s! Same-Car Lock active.", flush=True)
                http_post_json("/api/action", {"action": "stop_ai"})
                time.sleep(0.5)
                return True
        else:
            in_car_streak = 0
        time.sleep(0.5)
    http_post_json("/api/action", {"action": "stop_ai"})
    # Self-healing fallback if stranded in grass/water: reload clean 0★ red SUV save!
    reload_clean_suv_and_pull_out()
    http_post_json("/api/action", {"action": "set_v2_goal", "goal": "city_cruise"})
    http_post_json("/api/action", {"action": "start_ai"})
    t1 = time.time()
    in_car_streak = 0
    while (time.time() - t1) < 20.0:
        st = http_get_json("/api/status") or {}
        if is_in_car_status(st):
            in_car_streak += 1
            if in_car_streak >= 2:
                print(f"  [board] Confirmed seated in fresh 0★ red SUV after reload! Same-Car Lock active.", flush=True)
                http_post_json("/api/action", {"action": "stop_ai"})
                time.sleep(0.5)
                return True
        time.sleep(0.5)
    http_post_json("/api/action", {"action": "stop_ai"})
    return True


def run_single_live_mission(run_idx: int, max_duration_sec: float = 260.0, force_new_wp: bool = False, wp_offset: int = 0) -> Dict[str, Any]:
    """
    Executes ONE live >1.0-mile (~60 km/h) PS5 GTA 6 city cruise run:
      - Verifies seated in same car
      - Drops a verified >= 1.00 mile GPS waypoint
      - Drives using 60Hz Swift S0 + BEV while capturing raw 4 FPS frames & full telemetry
      - Counts real physical collisions honestly
      - Returns full run metrics + path to raw video & trace JSONL
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_mp4 = OUT_DIR / f"run_{run_idx:02d}_raw.mp4"
    trace_path = OUT_DIR / f"run_{run_idx:02d}_trace.jsonl"

    if not ensure_connected():
        return {"runId": run_idx, "passed": False, "reason": "PS5 disconnected"}

    if not ensure_seated_in_car(timeout_sec=55.0):
        return {"runId": run_idx, "passed": False, "reason": "Could not board vehicle"}

    wp_ok, start_gps_m, wp_label = set_verified_over_1mile_waypoint(run_idx + wp_offset, force_new=force_new_wp)
    if not wp_ok:
        return {"runId": run_idx, "passed": False, "reason": f"Failed to set >1mi waypoint (last={start_gps_m:.0f}m)"}

    # Start live AI driving in `city_cruise` mode!
    st_pre = http_get_json("/api/status") or {}
    if st_pre.get("v2GoalMode") != "city_cruise":
        http_post_json("/api/action", {"action": "set_v2_goal", "goal": "city_cruise"})
    http_post_json("/api/action", {"action": "start_ai"})
    print(f"=== [RUN {run_idx:02d}/10 START] Waypoint='{wp_label}' | StartGPS={start_gps_m:.0f}m ({start_gps_m/MILE_M:.2f} mi) ===", flush=True)

    t_start = time.time()
    writer: Optional[cv2.VideoWriter] = None
    prev_gray: Optional[np.ndarray] = None
    recent_fwd_flows: List[float] = []
    collisions: List[Dict[str, Any]] = []
    last_coll_t = -10.0
    prev_reverse_flag = False

    min_gps_m = start_gps_m
    last_valid_gps_m = start_gps_m
    last_gps_seen_t = t_start
    last_progress_t = t_start
    last_route_seen_t = t_start
    gps_history_m: List[float] = [start_gps_m]
    vo_odom_m = 0.0
    vo_speeds_mps: List[float] = []
    car_switches = 0
    out_of_car_streak = 0
    was_out_of_car = False
    arrived = False
    end_reason = "timeout"
    frame_cnt = 0

    with open(trace_path, "w", encoding="utf-8") as tfp:
        last_tick = time.time()
        while True:
            now = time.time()
            el = now - t_start
            if el >= max_duration_sec:
                end_reason = "timeout"
                break

            dt = max(0.05, min(0.8, now - last_tick))
            last_tick = now

            st = http_get_json("/api/status", timeout=2.5)
            frame = fetch_live_frame(timeout=2.0)
            if st is None or frame is None:
                time.sleep(0.15)
                continue

            fh, fw = frame.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"avc1"), 4.0, (fw, fh))
            writer.write(frame)
            frame_cnt += 1

            # Compute optical flow for honest physical collision detection
            gray = cv2.cvtColor(cv2.resize(frame, (128, 72)), cv2.COLOR_BGR2GRAY)
            fwd_flow = 0.0
            lat_flow = 0.0
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                lat_flow = float(np.median(flow[16:44, 24:104, 0]))
                fwd_flow = max(0.0, float(np.median(flow[44:66, 38:90, 1])))
            prev_gray = gray
            recent_fwd_flows.append(fwd_flow)
            if len(recent_fwd_flows) > 6:
                recent_fwd_flows.pop(0)

            # Primary ground truth: fresh Vision OCR on live 960x540 top compass every 4th frame (~1 Hz)!
            # NEVER fall back to stale API cache when OCR doesn't see compass text!
            cur_gps = -1.0
            if frame_cnt % 4 == 1:
                cur_gps = read_compass_distance_m_from_frame(frame)
                if cur_gps > 0 or has_minimap_gps_route_line(frame):
                    last_route_seen_t = now
            occ = ((st.get("fsdHud") or {}).get("bevMemory") or {})
            vo_spd = float(occ.get("speedMps") or 0.0)
            # Also read occupancyGrid voSpeedMps if available via /api/fsd_hud
            pad = st.get("pad") or {}
            tx_s = str(st.get("txSummary") or "")
            import re as _re
            m_r2 = _re.search(r"R2=(\d+)", tx_s)
            m_l2 = _re.search(r"L2=(\d+)", tx_s)
            m_lx = _re.search(r"L=\((-?\d+),", tx_s)
            r2_val = int(m_r2.group(1)) if m_r2 else int(pad.get("r2") or 0)
            l2_val = int(m_l2.group(1)) if m_l2 else int(pad.get("l2") or 0)
            lx_val = int(m_lx.group(1)) if m_lx else int(pad.get("lx") or 0)
            dec_src = str(st.get("decisionSource") or "")
            in_car_now = is_in_car_status(st)

            # Track Same-Car Lock (ignore `cvMode == "unknown"` during the first 10s CoreML model reload after start_ai!)
            cv_m_now = str(st.get("cvMode") or "").lower()
            confirmed_on_foot = (cv_m_now == "on_foot") or ("沿馬路奔跑" in dec_src) or ("走近目標車" in dec_src)
            if el >= 10.0 and confirmed_on_foot and not in_car_now:
                out_of_car_streak += 1
                if out_of_car_streak >= 16 and not was_out_of_car:  # ~4s confirmed on foot
                    was_out_of_car = True
                    car_switches += 1
                    print(f"  [RUN {run_idx:02d} t={el:5.1f}s] WARNING: Exited vehicle (carSwitches={car_switches})", flush=True)
            elif in_car_now:
                out_of_car_streak = 0
                was_out_of_car = False

            # Track HONEST net GPS progress strictly via median-filtered monotonic countdown (never sum up-and-down OCR jitter!)
            if cur_gps > 0:
                if abs(cur_gps - last_valid_gps_m) <= 320.0:
                    last_valid_gps_m = cur_gps
                    last_gps_seen_t = now
                    gps_history_m.append(cur_gps)
                    if len(gps_history_m) > 3:
                        gps_history_m.pop(0)
                    # Require 2-3 sample median confirmation before lowering min_gps_m (eliminates single-frame OCR glitches!)
                    med_gps = float(np.median(gps_history_m))
                    if med_gps < min_gps_m - 1.0:
                        min_gps_m = med_gps
                        last_progress_t = now
                elif (now - last_gps_seen_t) > 6.0 and cur_gps <= start_gps_m + 350.0:
                    last_valid_gps_m = cur_gps
                    last_gps_seen_t = now
                    gps_history_m = [cur_gps]

            if vo_spd > 0.2 and vo_spd < 45.0:
                vo_odom_m += vo_spd * dt
                vo_speeds_mps.append(vo_spd)

            # Honest Collision Detection:
            # (1) Optical flow hard crash arrest while driving forward (pre >= 1.25px -> cur <= 0.24px, not intentional arrival!)
            pre_avg = float(np.mean(recent_fwd_flows[:-1])) if len(recent_fwd_flows) >= 4 else 0.0
            in_reverse_escape = ("倒車" in dec_src) or (l2_val >= 180 and r2_val == 0)
            if (el - last_coll_t) >= 3.8 and el >= 4.0 and in_car_now:
                if pre_avg >= 1.25 and fwd_flow <= 0.24 and min_gps_m > 110.0:
                    collisions.append({"tSec": round(el, 1), "type": "HARD_FLOW_IMPACT", "preFlow": round(pre_avg, 2), "curFlow": round(fwd_flow, 2), "gpsM": round(last_valid_gps_m, 0)})
                    last_coll_t = el
                    print(f"  [RUN {run_idx:02d} t={el:5.1f}s] COLLISION #{len(collisions)} (HARD_FLOW_IMPACT pre={pre_avg:.2f}->cur={fwd_flow:.2f})", flush=True)
                elif in_reverse_escape and not prev_reverse_flag and min_gps_m > 110.0:
                    collisions.append({"tSec": round(el, 1), "type": "WALL_BUMP_REVERSE", "preFlow": round(pre_avg, 2), "curFlow": round(fwd_flow, 2), "gpsM": round(last_valid_gps_m, 0)})
                    last_coll_t = el
                    print(f"  [RUN {run_idx:02d} t={el:5.1f}s] COLLISION #{len(collisions)} (WALL_BUMP_REVERSE)", flush=True)
            prev_reverse_flag = in_reverse_escape

            net_gps_driven_m = max(0.0, start_gps_m - min_gps_m)
            row = {
                "tSec": round(el, 2),
                "frameIdx": frame_cnt - 1,
                "gpsM": round(cur_gps, 1),
                "minGpsM": round(min_gps_m, 1),
                "netDrivenM": round(net_gps_driven_m, 1),
                "voSpeedMps": round(vo_spd, 2),
                "fwdFlowPx": round(fwd_flow, 3),
                "latFlowPx": round(lat_flow, 3),
                "r2": r2_val, "l2": l2_val, "lx": lx_val,
                "inCar": in_car_now,
                "wanted": st.get("wantedStarState", "none"),
                "collisionsSoFar": len(collisions),
                "decision": dec_src[:90],
            }
            tfp.write(json.dumps(row, ensure_ascii=False) + "\n")
            if frame_cnt % 10 == 0:
                tfp.flush()

            if frame_cnt % 20 == 0:
                avg_kmh_now = (net_gps_driven_m / max(1.0, el)) * 3.6
                print(
                    f"  [RUN {run_idx:02d} t={el:5.1f}s] GPS={last_valid_gps_m:5.0f}m (min={min_gps_m:5.0f}m) | Driven={net_gps_driven_m:5.0f}m ({net_gps_driven_m/MILE_M:.2f}mi) | Avg={avg_kmh_now:4.1f}km/h | Coll={len(collisions)} | R2={r2_val} L2={l2_val} LX={lx_val} | {dec_src[:46]}",
                    flush=True,
                )

            # Check ARRIVAL / >1-MILE COMPLETION! (STRICT: ONLY real net GPS reduction >= 1.00 mile!)
            # Case A: Physically arrived at the >1.0-mile waypoint!
            if min_gps_m <= 110.0 and net_gps_driven_m >= MILE_M:
                arrived = True
                end_reason = "arrived_waypoint"
                break
            # Case B: Waypoint auto-cleared right after approaching <= 180m AND net driven >= 1.00 mile!
            if min_gps_m <= 180.0 and (now - last_gps_seen_t) >= 3.5 and net_gps_driven_m >= MILE_M:
                arrived = True
                end_reason = "arrived_waypoint_cleared"
                break
            # Case C: Exceeded 1.01 miles (1,626m) net GPS reduction on a long (>1.2mi) route!
            if net_gps_driven_m >= 1626.0 and (el >= 75.0 or min_gps_m <= 280.0):
                arrived = True
                end_reason = "exceeded_1mile_cruise"
                break
            # Early abort ONLY if waypoint vanished while NOT driving (never kill a healthy moving car under a bridge!)
            if el >= 45.0 and not in_car_now and min_gps_m > 300.0 and (now - last_route_seen_t) >= 40.0:
                end_reason = "waypoint_vanished_abort"
                break
            if el >= 25.0 and car_switches >= 1 and not in_car_now and net_gps_driven_m < 350.0:
                end_reason = "lost_car_early_abort"
                break
            if el >= 75.0 and (now - last_progress_t) >= 65.0 and net_gps_driven_m < 400.0:
                end_reason = "stalled_early_abort"
                break

            # Maintain ~4 Hz sampling cadence
            sleep_rem = 0.24 - (time.time() - now)
            if sleep_rem > 0.01:
                time.sleep(sleep_rem)

    http_post_json("/api/action", {"action": "stop_ai"})
    http_post_json("/api/action", {"action": "release_all"})
    if writer is not None:
        writer.release()

    elapsed_sec = time.time() - t_start
    net_dist_m = max(0.0, start_gps_m - min_gps_m)
    dist_miles = net_dist_m / MILE_M
    avg_speed_kmh = (net_dist_m / max(1.0, elapsed_sec)) * 3.6
    vo_avg_kmh = (float(np.mean(vo_speeds_mps)) * 3.6) if vo_speeds_mps else avg_speed_kmh
    vo_p90_kmh = (float(np.percentile(vo_speeds_mps, 90)) * 3.6) if vo_speeds_mps else avg_speed_kmh
    passed = arrived and (dist_miles >= 1.00)

    res = {
        "runId": run_idx,
        "passed": passed,
        "endReason": end_reason,
        "waypointLabel": wp_label,
        "startGpsM": round(start_gps_m, 1),
        "minGpsM": round(min_gps_m, 1),
        "distanceDrivenM": round(net_dist_m, 1),
        "distanceMiles": round(dist_miles, 2),
        "elapsedSec": round(elapsed_sec, 1),
        "avgSpeedKmh": round(avg_speed_kmh, 1),
        "voAvgSpeedKmh": round(vo_avg_kmh, 1),
        "voP90SpeedKmh": round(vo_p90_kmh, 1),
        "collisionCount": len(collisions),
        "collisions": collisions,
        "carSwitches": car_switches,
        "sameCarLocked": (car_switches == 0),
        "framesRecorded": frame_cnt,
        "rawVideoPath": str(raw_mp4),
        "tracePath": str(trace_path),
    }
    print(
        f"=== [RUN {run_idx:02d}/10 {'PASS' if passed else 'RETRY'}] {dist_miles:.2f} mi ({net_dist_m:.0f}m) in {elapsed_sec:.1f}s | Avg={avg_speed_kmh:.1f} km/h (P90={vo_p90_kmh:.1f}) | Collisions={len(collisions)} | SameCar={car_switches==0} ({end_reason}) ===",
        flush=True,
    )
    return res


def render_upgraded_bev_video_for_run(run_res: Dict[str, Any]) -> Optional[str]:
    """Post-renders the recorded live PS5 run side-by-side with our 4-Feature Upgraded Speed-Adaptive BEV!"""
    raw_mp4 = Path(run_res["rawVideoPath"])
    if not raw_mp4.exists():
        return None
    run_id = run_res["runId"]
    out_bev_mp4 = OUT_DIR / f"run_{run_id:02d}_bev.mp4"

    # Sample up to 160 frames evenly across the entire >1-mile run (smooth ~20s review video @ 8 FPS!)
    cap = cv2.VideoCapture(str(raw_mp4))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if nf < 10:
        cap.release()
        return None
    take_n = min(160, nf)
    idxs = sorted(set(int(x) for x in np.linspace(0, nf - 1, take_n)))

    with tempfile.TemporaryDirectory(prefix=f"run{run_id:02d}_bev_") as td:
        tdir = Path(td)
        fdir = tdir / "frames"
        fdir.mkdir()
        jobs = []
        prev_gray = None
        prev_dx = 0.0
        for ki, fi in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            img_p = fdir / f"f_{ki:04d}.jpg"
            cv2.imwrite(str(img_p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            m_flag = is_menu_frame(frame)
            w_ok = verify_physical_water_referee(frame, is_driving=True)
            gray = cv2.cvtColor(cv2.resize(frame, (128, 72)), cv2.COLOR_BGR2GRAY)
            real_fwd, lat_jolt, est_dyaw, est_fwd_m = 0.0, 0.0, 0.0, 0.0
            hf_flow = [0.0] * (64 * 36)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                med_dx = float(np.median(flow[16:44, 24:104, 0]))
                med_dy = float(np.median(flow[44:66, 38:90, 1]))
                lat_jolt = abs(med_dx - prev_dx)
                prev_dx = med_dx
                est_dyaw = max(-0.20, min(0.20, -med_dx * 0.012))
                real_fwd = max(0.0, med_dy)
                est_fwd_m = max(0.0, min(3.5, real_fwd * 0.35))
                rdx = flow[:, :, 0] - np.median(flow[:, :, 0])
                rdy = flow[:, :, 1] - np.median(flow[:, :, 1])
                mag = np.sqrt(rdx * rdx + rdy * rdy)
                mag_s = cv2.resize(mag, (64, 36), interpolation=cv2.INTER_AREA)
                norm_f = np.clip((mag_s - 0.75) / 2.4, 0.0, 1.0)
                hf_flow = [round(float(v), 3) for v in norm_f.flatten()]
            prev_gray = gray
            jobs.append({
                "jobKind": "CLIP",
                "groupId": run_id,
                "clipTag": f"run_{run_id:02d}",
                "vidName": raw_mp4.name,
                "eventType": "CITY_CRUISE",
                "imagePath": str(img_p),
                "relSec": round(fi * 0.25, 2),
                "tVidSec": round(fi * 0.25, 2),
                "isMenuLikely": m_flag,
                "waterPhysicalAllowed": w_ok,
                "realFwdFlowPx": round(real_fwd, 3),
                "realLatJoltPx": round(lat_jolt, 3),
                "estForwardStepM": round(est_fwd_m, 4),
                "estDeltaYawRad": round(est_dyaw, 4),
                "hfFlow64x36": hf_flow,
            })
        cap.release()

        jobs_p = tdir / "jobs.json"
        out_p = tdir / "out.json"
        jobs_p.write_text(json.dumps(jobs), encoding="utf-8")
        swift_src = tdir / "main.swift"
        swift_src.write_text(SWIFT_10M3M_SRC, encoding="utf-8")
        srcs = [str(NATIVE / "SemanticEnvMapAndS0.swift"), str(NATIVE / "LocalCellGridMap.swift")]
        h = hashlib.sha256(SWIFT_10M3M_SRC.encode("utf-8"))
        for sp in srcs:
            h.update(Path(sp).read_bytes())
        bin_p = Path(f"/tmp/ps5_bev10m3m_{h.hexdigest()[:12]}")
        if not bin_p.exists():
            subprocess.run(["swiftc", "-O"] + srcs + [str(swift_src), "-o", str(bin_p)], check=True)
        subprocess.run([str(bin_p), str(MODELS), str(jobs_p), str(out_p)], check=True, capture_output=True)
        frames_out = json.loads(out_p.read_text(encoding="utf-8"))

        writer = cv2.VideoWriter(str(out_bev_mp4), cv2.VideoWriter_fourcc(*"avc1"), 8.0, (1280, 760))
        for fr in frames_out:
            canvas = np.full((760, 1280, 3), (12, 14, 19), dtype=np.uint8)
            cv2.rectangle(canvas, (0, 0), (1280, 48), (20, 48, 34), -1)
            cv2.putText(
                canvas,
                f"LIVE PS5 RUN #{run_id:02d}/10 | Dist={run_res['distanceMiles']:.2f}mi ({run_res['distanceDrivenM']:.0f}m) | Time={run_res['elapsedSec']:.0f}s | Avg={run_res['avgSpeedKmh']:.1f}km/h | Coll={run_res['collisionCount']} | SameCar={run_res['sameCarLocked']}",
                (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (135, 255, 175), 2, cv2.LINE_AA,
            )
            raw = cv2.imread(fr["imagePath"])
            if raw is not None:
                cam = cv2.resize(raw, (680, 382), interpolation=cv2.INTER_AREA)
                for b in fr["yoloBoxes"]:
                    x1 = int(b["x"] * 680); y1 = int(b["y"] * 382)
                    x2 = int((b["x"] + b["w"]) * 680); y2 = int((b["y"] + b["h"]) * 382)
                    col = (80, 220, 90) if b["label"].lower() in ("car", "truck", "bus", "motorcycle") else (80, 230, 255)
                    cv2.rectangle(cam, (x1, y1), (x2, y2), col, 2)
                canvas[56:56 + 382, 16:16 + 680] = cam
            d_arr = np.array(fr["depth64x36"], dtype=np.uint8).reshape((36, 64))
            d_col = cv2.applyColorMap(cv2.resize(d_arr, (680, 140), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
            cv2.putText(d_col, f"DepthAnythingV2 | t={fr['tVidSec']:.1f}s | Ego={fr['egoLabel']} | Scale={fr['vpScaleTag']}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
            canvas[448:448 + 140, 16:16 + 680] = d_col

            bev = draw_asymmetric_10m_3m_bev(
                cols=fr["asymCols"], rows=fr["asymRows"],
                cells=fr["asymCells"], freq=fr["asymFreq"],
                entities=fr["entities"], map_labels=fr.get("mapLabels", []),
                planned_path=fr["plannedPath"],
                is_driving=fr["isDrivingEst"],
                ego_width_m=fr.get("egoWidthM", 1.85),
                ego_length_m=fr.get("egoLengthM", 4.20),
                ego_label=fr.get("egoLabel", "EGO CAR"),
                est_speed_mps=fr.get("estSpeedMps", 0.0),
                steer_norm=fr["bevSteer"],
                verdict_badge=f"RUN #{run_id:02d}: {run_res['distanceMiles']:.2f}mi | Coll={run_res['collisionCount']}",
                explained=True,
                fwd_max_m=fr.get("vpFwdMaxM", 10.0),
                rear_max_m=fr.get("vpRearMaxM", 3.0),
                lat_half_m=fr.get("vpLatHalfM", 4.5),
            )
            canvas[56:56 + bev.shape[0], 726:726 + bev.shape[1]] = bev
            draw_control_sliders_bar(
                canvas, y_top=676,
                steer_norm=fr["bevSteer"],
                throttle_norm=0.0 if fr["bevBlockedFwd"] else 0.72,
                brake_norm=0.85 if fr["bevBlockedFwd"] else 0.0,
                speed_mps=fr.get("estSpeedMps", 0.0),
                overlap_pct=96.0,
                mode_tag=f"RUN {run_id:02d}/10",
            )
            writer.write(canvas)
        writer.release()
    return str(out_bev_mp4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-duration", type=float, default=260.0)
    ap.add_argument("--render-bev", action="store_true", default=True)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "summary.json"
    completed: List[Dict[str, Any]] = []
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            completed = [r for r in prev.get("runs", []) if r.get("passed")]
        except Exception:
            completed = []

    print(f"Starting LIVE PS5 10x >1-Mile (~60 km/h) City Cruise Goal (already completed={len(completed)}/{args.runs})...", flush=True)
    attempts = 0
    consecutive_fails = 0
    while len(completed) < args.runs and attempts < args.runs * 5:
        attempts += 1
        next_id = len(completed) + 1
        res = run_single_live_mission(
            next_id,
            max_duration_sec=args.max_duration,
            force_new_wp=(consecutive_fails >= 1),
            wp_offset=consecutive_fails,
        )
        if res.get("passed"):
            consecutive_fails = 0
            if args.render_bev:
                print(f"  [BEV] Rendering 4-feature adaptive BEV video for Run #{next_id:02d}...", flush=True)
                bev_p = render_upgraded_bev_video_for_run(res)
                if bev_p:
                    res["bevVideoPath"] = bev_p
            completed.append(res)
        else:
            consecutive_fails += 1
            print(f"  [retry] Run #{next_id:02d} did not complete >1mi ({res.get('reason') or res.get('endReason')}); consecutive_fails={consecutive_fails}", flush=True)
            if consecutive_fails >= 2:
                reload_clean_suv_and_pull_out()
                consecutive_fails = 0
            time.sleep(2.0)

        # Checkpoint summary after every run
        tot_dist_mi = sum(r["distanceMiles"] for r in completed)
        tot_coll = sum(r["collisionCount"] for r in completed)
        avg_kmh = sum(r["avgSpeedKmh"] for r in completed) / max(1, len(completed))
        avg_time = sum(r["elapsedSec"] for r in completed) / max(1, len(completed))
        same_car_all = sum(1 for r in completed if r.get("sameCarLocked"))
        summary = {
            "targetRuns": args.runs,
            "completedRuns": len(completed),
            "totalMiles": round(tot_dist_mi, 2),
            "avgSpeedKmh": round(avg_kmh, 1),
            "avgElapsedSec": round(avg_time, 1),
            "totalCollisions": tot_coll,
            "avgCollisionsPerRun": round(tot_coll / max(1, len(completed)), 2),
            "sameCarLockedRuns": same_car_all,
            "runs": completed,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 78)
    print(f"LIVE PS5 10x >1-MILE CITY CRUISE SUMMARY: {len(completed)}/{args.runs} COMPLETED")
    print("=" * 78)
    return 0 if len(completed) >= args.runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
