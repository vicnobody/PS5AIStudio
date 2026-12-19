#!/usr/bin/env python3
"""Hands-free Self-Debugging Closed-Loop Runner for PS5 AI Studio.

Orchestrates:
  1. (Optional) swift build -c release + scripts/deploy_app.sh + safe relaunch of dist/PS5 AI Studio.app
  2. Wait for http://127.0.0.1:8766/api/status
  3. Apply target isolation preset / toggles (e.g. pure_vlm, core_4fsm) via POST /api/toggles
  4. Ensure PS5 connected, start proof video recording + start AI for --duration seconds
  5. Poll /api/status + /api/compute_timeline every 0.5s -> logs/closed_loop/trace_<ts>.jsonl
  6. Stop AI & proof recording cleanly (zeroes controller), locate recorded MP4
  7. Compute objective physical/telemetry audit (optical flow, state bounces, D1/D4 leaks, VLM/Jev latency, GPU contention)
  8. Render 3x3 watermarked verify_sheet_<ts>.jpg for direct vision inspection (ZERO 3B VLM self-grading!)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
APP_BUNDLE = ROOT / "dist" / "PS5 AI Studio.app"
PROOF_DIR = ROOT / "logs" / "tuning_proofs"
OUT_DIR = ROOT / "logs" / "closed_loop"
BASE_URL = "http://127.0.0.1:8766"


def http_get_json(path: str, timeout: float = 4.0) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(f"{BASE_URL}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def http_post_json(path: str, payload: Dict[str, Any], timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE_URL}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[warn] POST {path} failed: {exc}", flush=True)
        return None


def build_and_relaunch() -> None:
    print("[1/5] Building release binary...", flush=True)
    subprocess.run(
        ["swift", "build", "-c", "release", "--disable-sandbox", "--build-system", "native"],
        cwd=str(ROOT),
        check=True,
    )
    print("[2/5] Deploying & signing dist/PS5 AI Studio.app...", flush=True)
    subprocess.run([str(ROOT / "scripts" / "deploy_app.sh")], cwd=str(ROOT), check=True)

    print("[3/5] Safely restarting PS5 AI Studio.app...", flush=True)
    # Gracefully stop AI & disconnect Remote Play first so PS5 releases the session immediately!
    http_post_json("/api/action", {"action": "stop_ai"}, timeout=2.0)
    http_post_json("/api/action", {"action": "disconnect"}, timeout=2.0)
    time.sleep(1.5)
    subprocess.run(["pkill", "-x", "PS5GeminiAgent"], check=False)
    time.sleep(1.0)
    subprocess.run(["open", "-n", str(APP_BUNDLE)], check=True)

    for _ in range(30):
        st = http_get_json("/api/status", timeout=2.0)
        if st is not None:
            print(f"[3/5] App online on {BASE_URL} (connected={st.get('connected')})", flush=True)
            return
        time.sleep(0.5)
    raise RuntimeError("PS5 AI Studio did not come online on http://127.0.0.1:8766 within 15s")


def ensure_local_d1_online(restart: bool = False) -> None:
    if restart:
        print("[0/5] Restarting local_d1 (8787) to load updated server.py...", flush=True)
        subprocess.run(["pkill", "-f", "local_d1/server.py"], check=False)
        time.sleep(1.2)
    else:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
    print("[0/5] local_d1 (8787) offline; starting detached server.py...", flush=True)
    log_fp = open(OUT_DIR / "local_d1_server.log", "a", encoding="utf-8")
    subprocess.Popen(
        [str(ROOT / "local_d1" / ".venv" / "bin" / "python"), str(ROOT / "local_d1" / "server.py")],
        cwd=str(ROOT),
        stdout=log_fp,
        stderr=log_fp,
        start_new_session=True,
    )
    for _ in range(40):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2.0) as r:
                if r.status == 200:
                    print("[0/5] local_d1 (8787) online!", flush=True)
                    return
        except Exception:
            pass
        time.sleep(0.5)
    print("[warn] local_d1 (8787) did not respond within 20s", flush=True)


def http_get_bytes(path: str, timeout: float = 3.0) -> Optional[bytes]:
    try:
        req = urllib.request.Request(f"{BASE_URL}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read()
    except Exception:
        return None
    return None


def compute_video_flow_and_sheet(
    mp4_path: Optional[Path],
    trace_rows: List[Dict[str, Any]],
    sheet_path: Path,
    fallback_frames: Optional[List[tuple[float, bytes, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    flow_mags: List[float] = []
    frames_for_sheet: List[tuple[float, np.ndarray, Dict[str, Any]]] = []

    if mp4_path and mp4_path.exists():
        cap = cv2.VideoCapture(str(mp4_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total_frames / max(1.0, fps)
        sample_times = [dur * i / 8.0 for i in range(9)] if dur > 0.5 else [0.0]
        next_sample_idx = 0
        prev_gray = None
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_sec = fidx / max(1.0, fps)
            if fidx % 10 == 0:
                small = cv2.resize(frame, (160, 90))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 9, 2, 5, 1.1, 0)
                    mag = float(np.mean(np.hypot(flow[..., 0], flow[..., 1])))
                    flow_mags.append(mag)
                prev_gray = gray
            if next_sample_idx < len(sample_times) and t_sec >= sample_times[next_sample_idx]:
                # Align nearest trace row by elapsed_sec
                nearest = min(
                    trace_rows,
                    key=lambda r: abs(float(r.get("elapsed_sec", 0.0)) - t_sec),
                ) if trace_rows else {}
                frames_for_sheet.append((t_sec, frame.copy(), nearest))
                next_sample_idx += 1
            fidx += 1
        cap.release()

    if not frames_for_sheet and fallback_frames:
        for t_sec, jpg_bytes, tr in fallback_frames[:9]:
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                frames_for_sheet.append((t_sec, bgr, tr))
        if len(frames_for_sheet) >= 2 and not flow_mags:
            prev_g = None
            for _, bgr, _ in frames_for_sheet:
                g = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2GRAY)
                if prev_g is not None:
                    flow = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 2, 9, 2, 5, 1.1, 0)
                    flow_mags.append(float(np.mean(np.hypot(flow[..., 0], flow[..., 1]))))
                prev_g = g

    # Render 3x3 watermarked verify_sheet
    if frames_for_sheet:
        cols, rows = 3, 3
        cell_w, cell_h = 440, 320
        img_h = 228
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (10, 14, 24))
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 12)
            font_sm = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 10)
        except Exception:
            font = ImageFont.load_default()
            font_sm = font

        for idx, (t_sec, bgr, tr) in enumerate(frames_for_sheet[:9]):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell_w, r * cell_h
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_im = Image.fromarray(rgb)
            pil_im.thumbnail((cell_w - 8, img_h - 4), Image.Resampling.BILINEAR)
            sheet.paste(pil_im, (x0 + 4, y0 + 4))

            branch = tr.get("activeBranch", "-")
            vlm_st = tr.get("vlmSceneState", "-")
            vlm_obs = str(tr.get("vlmObs", ""))[:36]
            micro = str(tr.get("microGoal", ""))[:32]
            tx = str(tr.get("txSummary", "-"))[:44]
            draw.text((x0 + 8, y0 + img_h + 4), f"t={t_sec:4.1f}s | FSM={branch} | VLM={vlm_st}", fill=(56, 189, 248), font=font)
            draw.text((x0 + 8, y0 + img_h + 22), f"VLM: {vlm_obs}", fill=(226, 232, 240), font=font_sm)
            draw.text((x0 + 8, y0 + img_h + 38), f"微目標: {micro}", fill=(250, 204, 21), font=font_sm)
            draw.text((x0 + 8, y0 + img_h + 54), f"TX: {tx}", fill=(134, 239, 172), font=font_sm)
            draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=(40, 54, 80), width=1)

        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(sheet_path, format="JPEG", quality=86)

    return {
        "video_frames_sampled": len(frames_for_sheet),
        "avg_optical_flow": round(statistics.mean(flow_mags), 3) if flow_mags else 0.0,
        "max_optical_flow": round(max(flow_mags), 3) if flow_mags else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ping-only", action="store_true", help="Only verify App/Server health & print status")
    ap.add_argument("--snapshot", action="store_true", help="Capture live /api/frame.jpg + /api/status without changing AI state")
    ap.add_argument("--mode", default="core_4fsm", help="Module toggle preset: pure_vlm | core_4fsm | all_on")
    ap.add_argument("--duration", type=int, default=20, help="Recording duration in seconds")
    ap.add_argument("--skip-build", action="store_true", help="Skip swift build & relaunch")
    ap.add_argument("--restart-d1", action="store_true", help="Restart local_d1/server.py on port 8787 before run")
    ap.add_argument("--no-ai", action="store_true", help="Do not start AI (useful for passive VLM observation)")
    ap.add_argument("--inject-fault", default="", help="Inject a chaos fault mid-run: fake_lockpick | stale_vlm_lockpick | fake_driving_on_foot | fake_wanted_3stars | fake_stuck_watchdog | fake_spin_in_place | fake_npc_attack")
    ap.add_argument("--inject-at", type=float, default=6.0, help="Seconds after AI start to inject --inject-fault (default 6.0)")
    ap.add_argument("--curriculum", default="", help="Optional curriculum level to select before starting AI (e.g. L4_60s)")
    ap.add_argument("--goal-label", default="", help="Optional benchmark goal title shown in AI Tuning panel & report")
    ap.add_argument("--heading", default="", help="Optional target compass cardinal heading (N | E | S | W)")
    ap.add_argument("--waypoint", default="", help="Optional map waypoint macro right after start (far | police_escape)")
    args = ap.parse_args()

    if args.snapshot:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        st = http_get_json("/api/status", timeout=3.0) or {}
        jpg = http_get_bytes("/api/frame.jpg", timeout=3.0)
        snap_img = OUT_DIR / "live_snap.jpg"
        snap_json = OUT_DIR / "live_status.json"
        if jpg:
            snap_img.write_bytes(jpg)
        snap_json.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "ok": True,
            "snap_img": str(snap_img) if jpg else "",
            "snap_json": str(snap_json),
            "connected": st.get("connected"),
            "aiRunning": st.get("aiRunning"),
            "qteActive": st.get("qteActive"),
            "qteType": st.get("qteType"),
            "qteStatus": st.get("qteStatus"),
            "activeBranch": (st.get("tree") or {}).get("s4", {}).get("activeBranch"),
            "decisionSource": st.get("decisionSource"),
            "txSummary": st.get("txSummary"),
            "cvMode": st.get("cvMode"),
            "vlmObs": (st.get("tree") or {}).get("s2", {}).get("localVLMObs"),
            "vlmScene": (st.get("tree") or {}).get("s2", {}).get("localVLMSceneState"),
            "vlmPrompt": (st.get("tree") or {}).get("s2", {}).get("localVLMCenterPrompt"),
            "hudPromptBtn": (st.get("tree") or {}).get("s1", {}).get("hudPromptBtn"),
            "hudPromptText": (st.get("tree") or {}).get("s1", {}).get("hudPromptText"),
        }, ensure_ascii=False, indent=2))
        return

    if args.ping_only:
        app_st = http_get_json("/api/status", timeout=2.0)
        vlm_ok = False
        try:
            with urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2.0) as r:
                vlm_ok = r.status == 200
        except Exception:
            vlm_ok = False
        print(json.dumps({
            "app_8766_online": app_st is not None,
            "ps5_connected": bool(app_st.get("connected")) if app_st else False,
            "video_fps": app_st.get("videoFPS", 0) if app_st else 0,
            "local_d1_8787_online": vlm_ok,
        }, ensure_ascii=False))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    ensure_local_d1_online(restart=args.restart_d1)
    ep_file = ROOT / "logs" / "transition_episodes.jsonl"
    before_ep_lines = len(ep_file.read_text(encoding="utf-8").splitlines()) if ep_file.exists() else 0

    if not args.skip_build:
        build_and_relaunch()

    st = http_get_json("/api/status", timeout=3.0)
    if st is None:
        raise RuntimeError("App is not running on http://127.0.0.1:8766")

    if not st.get("connected"):
        print("[4/5] PS5 not connected; sending connect action...", flush=True)
        for attempt in range(2):
            http_post_json("/api/action", {"action": "connect"})
            for _ in range(20):
                time.sleep(0.5)
                st = http_get_json("/api/status", timeout=2.0) or {}
                if st.get("connected") and (st.get("videoFPS", 0) > 0):
                    break
            if st.get("connected"):
                break
            err_msg = str(st.get("errorMessage", ""))
            if attempt == 0 and ("連線中" in err_msg or "another" in err_msg.lower() or "session" in err_msg.lower()):
                print("[4/5] PS5 session still releasing; waiting 4s and retrying connect...", flush=True)
                time.sleep(4.0)
            else:
                break

    st = http_get_json("/api/status", timeout=2.0) or {}
    if not st.get("connected"):
        print(json.dumps({"ok": False, "reason": "ps5_not_connected", "status": st}, ensure_ascii=False))
        sys.exit(2)

    # Clear any leftover chaos faults & heading target before starting a clean goal run
    http_post_json("/api/fault_inject", {"scenario": "clear_faults"})
    http_post_json("/api/action", {"action": "set_heading_target", "heading": args.heading.strip().upper()})
    # Apply preset toggles
    http_post_json("/api/toggles", {"preset": args.mode})
    if args.curriculum:
        http_post_json("/api/action", {"action": "select_curriculum", "level": args.curriculum})
    # Ensure 🧪 AI 調適 fields are filled with exact API keys so Desktop & Web UI display AGY's live goal!
    goal_title = args.goal_label.strip() or f"閉環驗證 ({args.mode}, {args.duration}s)"
    http_post_json("/api/tuning", {
        "currentAuthor": "AGY",
        "currentGoal": goal_title,
        "currentObservation": f"模式={args.mode}｜關卡={args.curriculum or 'auto'}｜時長={args.duration}s｜故障注入={args.inject_fault or '無'}",
        "currentProposedFix": "執行統一 60Hz S0-FSM＋小地圖日夜路況／商店方位＋100ms 指南針陀螺儀＋繁中車門 OCR，全程 30FPS 錄影存證",
        "currentExpectedOutcome": "通過客觀指標與 3×3 逐幀視覺審查，零步行誤拔槍（on_foot_r2_leaks=0）",
    })

    before_mp4s = set(glob.glob(str(PROOF_DIR / "proof_*.mp4")))
    http_post_json("/api/action", {"action": "start_proof_rec", "duration": args.duration})
    if not args.no_ai:
        http_post_json("/api/action", {"action": "start_ai"})
    if args.waypoint == "far":
        time.sleep(1.5)
        http_post_json("/api/action", {"action": "set_far_waypoint"})
    elif args.waypoint == "police_escape":
        time.sleep(1.5)
        http_post_json("/api/action", {"action": "set_police_escape_waypoint"})

    trace_rows: List[Dict[str, Any]] = []
    fallback_frames: List[tuple[float, bytes, Dict[str, Any]]] = []
    next_snap_at = 0.0
    snap_step = max(1.0, args.duration / 9.0)
    t_start = time.monotonic()
    fault_injected = False
    fault_injected_at: Optional[float] = None
    fault_inject_resp: Dict[str, Any] = {}
    print(f"[4/5] Recording live closed-loop run ({args.mode}, {args.duration}s)...", flush=True)
    try:
        while (time.monotonic() - t_start) < args.duration:
            now_el = round(time.monotonic() - t_start, 2)
            if args.inject_fault and (not fault_injected) and now_el >= args.inject_at:
                fault_injected = True
                fault_injected_at = now_el
                print(f"[4/5] 🧪 Injecting fault '{args.inject_fault}' at t={fault_injected_at}s...", flush=True)
                fault_inject_resp = http_post_json("/api/fault_inject", {"fault": args.inject_fault}) or {}
                print(f"[4/5] 🧪 Fault inject response: {json.dumps(fault_inject_resp, ensure_ascii=False)}", flush=True)
            cur = http_get_json("/api/status", timeout=2.0) or {}
            t_obj = cur.get("tree", {})
            s1 = t_obj.get("s1", {})
            s2 = t_obj.get("s2", {})
            s4 = t_obj.get("s4", {})
            s5 = t_obj.get("s5", {})
            row = {
                "elapsed_sec": now_el,
                "videoFPS": cur.get("videoFPS", 0),
                "aiRunning": cur.get("aiRunning", False),
                "activeBranch": s4.get("activeBranch", ""),
                "qteActive": cur.get("qteActive", False),
                "qteType": cur.get("qteType", "none"),
                "qteStatus": cur.get("qteStatus", ""),
                "decisionSource": cur.get("decisionSource", ""),
                "faultInjection": cur.get("faultInjection", ""),
                "spinScore": cur.get("spinScore", 0),
                "spinStatus": cur.get("spinStatus", ""),
                "spinBreakCount": cur.get("spinBreakCount", 0),
                "minimapRoadSummary": cur.get("minimapRoadSummary", ""),
                "minimapStoreCount": cur.get("minimapStoreCount", 0),
                "compassCardinal": cur.get("compassCardinal", ""),
                "compassCardinalX": cur.get("compassCardinalX", 0.5),
                "targetCardinalHeading": cur.get("targetCardinalHeading", ""),
                "gpsDistanceMeters": cur.get("gpsDistanceMeters", -1.0),
                "depthOpenL": cur.get("depthOpenL", 0.5),
                "depthOpenC": cur.get("depthOpenC", 0.5),
                "depthOpenR": cur.get("depthOpenR", 0.5),
                "committedFSM": s2.get("committedFSM", ""),
                "committedSource": s2.get("committedSource", ""),
                "cvMode": cur.get("cvMode", ""),
                "vlmObs": s2.get("localVLMObs", ""),
                "vlmMs": s2.get("localVLMMs", 0),
                "vlmSceneState": s2.get("localVLMSceneState", ""),
                "vlmPrompt": s2.get("localVLMCenterPrompt", "none"),
                "latestTransition": s2.get("latestTransition", ""),
                "microGoal": cur.get("microGoal", ""),
                "r2": s5.get("r2", 0),
                "l2": s5.get("l2", 0),
                "lx": s5.get("lx", 0),
                "ly": s5.get("ly", 0),
                "r2Blocked": s5.get("r2Blocked", False),
                "txSummary": s5.get("txSummary", ""),
                "wantedStars": s1.get("wantedStars", 0),
                "healthPct": s1.get("healthPct", -1),
                "audioSummary": s1.get("audioSummary", ""),
            }
            trace_rows.append(row)
            if now_el >= next_snap_at and len(fallback_frames) < 9:
                jpg = http_get_bytes("/api/frame.jpg", timeout=2.0)
                if jpg:
                    fallback_frames.append((now_el, jpg, row))
                next_snap_at += snap_step
            time.sleep(0.5)
    finally:
        http_post_json("/api/action", {"action": "set_heading_target", "heading": ""})
        http_post_json("/api/action", {"action": "stop_ai"})
        http_post_json("/api/action", {"action": "stop_proof_rec"})

    time.sleep(2.5)
    after_mp4s = sorted(set(glob.glob(str(PROOF_DIR / "proof_*.mp4"))) - before_mp4s)
    mp4_path = Path(after_mp4s[-1]) if after_mp4s else None
    ct = http_get_json("/api/compute_timeline", timeout=3.0) or {}

    trace_path = OUT_DIR / f"trace_{ts_tag}.jsonl"
    with trace_path.open("w", encoding="utf-8") as f:
        for r in trace_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute objective metrics
    branches = [r["activeBranch"] for r in trace_rows if r.get("activeBranch")]
    transitions = sum(1 for a, b in zip(branches, branches[1:]) if a != b)
    fsms = [r.get("committedFSM", "") for r in trace_rows]
    fsm_none_samples = sum(1 for f in fsms if not f or f == "none")
    fsm_transitions = sum(1 for a, b in zip(fsms, fsms[1:]) if a != b)
    qte_samples = sum(1 for b in branches if b == "qte_reflex")
    false_lockpick_spin_samples = sum(
        1 for r in trace_rows
        if r.get("activeBranch") == "reflex_interrupt"
        and "L=(0,0)" in str(r.get("txSummary", ""))
        and "R=(0,0)" not in str(r.get("txSummary", ""))
    )
    on_foot_r2_leaks = sum(1 for r in trace_rows if r["activeBranch"] == "on_foot_cv" and float(r.get("r2", 0)) > 0.05)
    driving_samples = sum(1 for r in trace_rows if r.get("activeBranch") == "driving" or r.get("committedFSM") == "driving")
    driving_with_r2_samples = sum(1 for r in trace_rows if (r.get("activeBranch") == "driving" or r.get("committedFSM") == "driving") and float(r.get("r2", 0)) > 0.15)
    vlm_ms_vals = [float(r["vlmMs"]) for r in trace_rows if float(r.get("vlmMs", 0)) > 0]
    distinct_vlm_obs = len({r.get("vlmObs", "").strip() for r in trace_rows if r.get("vlmObs", "").strip()})
    after_ep_lines = len(ep_file.read_text(encoding="utf-8").splitlines()) if ep_file.exists() else 0
    new_transition_episodes = max(0, after_ep_lines - before_ep_lines)

    sheet_path = OUT_DIR / f"verify_sheet_{ts_tag}.jpg"
    vid_stats = compute_video_flow_and_sheet(mp4_path, trace_rows, sheet_path, fallback_frames=fallback_frames)

    store_detected_samples = sum(1 for r in trace_rows if int(r.get("minimapStoreCount", 0)) > 0)
    compass_nonzero_samples = sum(1 for r in trace_rows if "指南針Δ=+0.00" not in str(r.get("minimapRoadSummary", "")) and "指南針Δ=-0.00" not in str(r.get("minimapRoadSummary", "")) and "指南針Δ=" in str(r.get("minimapRoadSummary", "")))
    climb_or_detour_samples = sum(1 for r in trace_rows if any(k in str(r.get("decisionSource", "")) for k in ("翻越", "繞開", "Watchdog")))

    report = {
        "ok": True,
        "goal_label": args.goal_label.strip(),
        "timestamp": ts_tag,
        "mode": args.mode,
        "duration_sec": args.duration,
        "proof_mp4": str(mp4_path) if mp4_path else "",
        "trace_jsonl": str(trace_path),
        "verify_sheet": str(sheet_path) if sheet_path.exists() else "",
        "trace_samples": len(trace_rows),
        "branch_transitions": transitions,
        "fsm_transitions": fsm_transitions,
        "fsm_none_samples": fsm_none_samples,
        "qte_samples": qte_samples,
        "false_lockpick_spin_samples": false_lockpick_spin_samples,
        "distinct_vlm_captions": distinct_vlm_obs,
        "new_transition_episodes": new_transition_episodes,
        "on_foot_r2_leaks_d1_d4": on_foot_r2_leaks,
        "driving_samples": driving_samples,
        "driving_with_r2_samples": driving_with_r2_samples,
        "spin_breaks_total": max([int(r.get("spinBreakCount", 0)) for r in trace_rows] or [0]) - min([int(r.get("spinBreakCount", 0)) for r in trace_rows] or [0]),
        "store_detected_samples": store_detected_samples,
        "compass_nonzero_samples": compass_nonzero_samples,
        "climb_or_detour_samples": climb_or_detour_samples,
        "vlm_median_ms": round(statistics.median(vlm_ms_vals), 1) if vlm_ms_vals else 0.0,
        "gpu_overlaps": ct.get("overlapCount", 0),
        "gpu_util_pct": (ct.get("utilizationPct") or {}).get("GPU", 0),
        "ane_util_pct": (ct.get("utilizationPct") or {}).get("ANE", 0),
        **vid_stats,
    }
    if args.inject_fault:
        post_rows = [r for r in trace_rows if fault_injected_at is not None and r["elapsed_sec"] >= fault_injected_at]
        if args.inject_fault in ("fake_lockpick", "stale_vlm_lockpick"):
            entered_rows = [r for r in post_rows if r.get("qteActive") or r.get("qteType") == "lockpick_r"]
            first_entered = entered_rows[0]["elapsed_sec"] if entered_rows else fault_injected_at
            recovered_rows = [r for r in post_rows if first_entered is not None and r["elapsed_sec"] > first_entered and not r.get("qteActive")]
            recovered_at = recovered_rows[0]["elapsed_sec"] if recovered_rows else None
            relapsed = any(
                r.get("qteActive") or r.get("qteType") == "lockpick_r"
                for r in post_rows
                if recovered_at is not None and r["elapsed_sec"] > recovered_at
            )
            breaker_reasons = [r.get("decisionSource", "") for r in post_rows if "熔斷" in str(r.get("decisionSource", "")) or "回正" in str(r.get("decisionSource", ""))]
            report["fault_audit"] = {
                "scenario": args.inject_fault,
                "injected_at_sec": fault_injected_at,
                "fault_entered": bool(entered_rows) or bool(fault_inject_resp.get("qteActive")),
                "recovered": recovered_at is not None,
                "recovered_at_sec": recovered_at,
                "recovery_latency_sec": round(recovered_at - fault_injected_at, 2) if (recovered_at is not None and fault_injected_at is not None) else None,
                "relapsed_after_recovery": relapsed,
                "breaker_signals": breaker_reasons[:3],
            }
        elif args.inject_fault == "fake_spin_in_place":
            pre_rows = [r for r in trace_rows if fault_injected_at is not None and r["elapsed_sec"] < fault_injected_at]
            base_breaks = int(pre_rows[-1].get("spinBreakCount", 0)) if pre_rows else 0
            break_rows = [r for r in post_rows if int(r.get("spinBreakCount", 0)) > base_breaks or "原地打轉" in str(r.get("decisionSource", ""))]
            first_break = break_rows[0]["elapsed_sec"] if break_rows else None
            report["fault_audit"] = {
                "scenario": args.inject_fault,
                "injected_at_sec": fault_injected_at,
                "spin_detected_and_broken": bool(break_rows),
                "broken_at_sec": first_break,
                "detection_latency_sec": round(first_break - fault_injected_at, 2) if (first_break is not None and fault_injected_at is not None) else None,
                "spin_break_delta": (max([int(r.get("spinBreakCount", 0)) for r in post_rows] or [base_breaks]) - base_breaks),
                "sample_spin_status": break_rows[0].get("spinStatus", "") if break_rows else (post_rows[-1].get("spinStatus", "") if post_rows else ""),
                "post_inject_r2_leaks": sum(1 for r in post_rows if r.get("activeBranch") == "on_foot_cv" and float(r.get("r2", 0)) > 0.05),
            }
        else:
            report["fault_audit"] = {
                "scenario": args.inject_fault,
                "injected_at_sec": fault_injected_at,
                "inject_response": fault_inject_resp,
                "post_inject_fsms": sorted({r.get("committedFSM", "") for r in post_rows}),
                "post_inject_r2_leaks": sum(1 for r in post_rows if r.get("activeBranch") == "on_foot_cv" and float(r.get("r2", 0)) > 0.05),
            }
    report_path = OUT_DIR / f"report_{ts_tag}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[5/5] Closed-loop report:", json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
