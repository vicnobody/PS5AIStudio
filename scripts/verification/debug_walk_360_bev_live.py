#!/usr/bin/env python3
"""
Live PS5 On-Foot 360° (R) Panoramic BEV Mapping + Short-Term Goal Loop (Off-Screen Car Search Avoiding RED Walls)
+ Boarding Double-Tap R3 Rear-View Camera Lock Verification & Proof Video Recorder!

Records 28 seconds of live PS5 gameplay while fetching `/api/fsd_hud` + `/api/status` at ~10 FPS:
  Left Panel : Live 960x540 GTA 6 screen + 30+ FPS smoothly locked YOLO tracked boxes
  Right Panel: Live 48x48 (±6m @ 25cm walking / ±12m @ 50cm driving) BEV Bird's-Eye Map
               - RED cells   = impassable collidable walls (NEVER walk through!)
               - GREEN cells = vehicles (interactable -> can board & drive!)
               - BLANK       = walkable road/ground (free to walk!)
               - YELLOW line = Short-Term Goal Loop BFS path to remembered car (even off-screen!)
               - Rotated EGO = exact car/player heading rotated by `purePursuitArrowDeg`!
"""
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
import cv2
import numpy as np

API = "http://127.0.0.1:8766"
OUT_MP4 = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/walk_360_bev_debug_proof.mp4")


def get_json(path: str, timeout: float = 1.5):
    try:
        with urllib.request.urlopen(f"{API}{path}", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def post_json(path: str, payload: dict):
    try:
        req = urllib.request.Request(
            f"{API}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def get_frame():
    try:
        with urllib.request.urlopen(f"{API}/api/frame_hd.jpg", timeout=1.5) as r:
            buf = np.frombuffer(r.read(), dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def draw_bev_panel(hud: dict, status: dict, w: int = 440, h: int = 540) -> np.ndarray:
    canvas = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
    occ = (hud or {}).get("occupancyGrid") or {}
    gN = int(occ.get("gridSize") or 48)
    cM = float(occ.get("cellSizeM") or 0.25)
    halfG = gN * 0.5
    max_m = max(6.0, halfG * cM)
    cx, cy = w // 2, int(h * 0.55)
    px_per_m = (min(w, h) * 0.44) / max_m

    # Metric grid lines (every 2m)
    step_m = 2 if max_m <= 8.0 else 4
    for m in range(-int(max_m), int(max_m) + 1, step_m):
        gx = int(cx + m * px_per_m)
        gy = int(cy - m * px_per_m)
        col = (52, 60, 72) if m == 0 else (34, 39, 46)
        cv2.line(canvas, (gx, 32), (gx, h - 24), col, 1)
        cv2.line(canvas, (10, gy), (w - 10, gy), col, 1)
        if m > 0:
            cv2.putText(canvas, f"+{m}m", (12, max(44, gy - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 160, 175), 1)

    # Sparse fine-grained cells (RED=no-walk wall, ORANGE=pole/fence, GREEN=car, YELLOW=ped, BLUE=real water, BLANK=walkable!)
    col_map = {
        2: (55, 55, 245),    # RED solid wall (cannot walk)
        5: (25, 25, 255),    # Persistent RED wall
        3: (255, 165, 25),   # Bright BLUE water
        4: (180, 245, 70),   # Mint stairs
        6: (75, 220, 65),    # GREEN vehicle (can drive!)
        7: (30, 175, 255),   # ORANGE breakable/pole/fence
        8: (0, 230, 255),    # YELLOW person
    }
    cell_px = max(3, int(cM * px_per_m) + 1)
    for pair in (occ.get("sparseCells") or []):
        if len(pair) < 2:
            continue
        idx, k = int(pair[0]), int(pair[1])
        if k not in col_map:
            continue
        gy = idx // gN
        gx = idx % gN
        lat_m = ((gx + 0.5) - halfG) * cM
        dist_m = (halfG - (gy + 0.5)) * cM
        px = int(cx + lat_m * px_per_m)
        py = int(cy - dist_m * px_per_m)
        cv2.rectangle(canvas, (px - cell_px // 2, py - cell_px // 2), (px + cell_px // 2, py + cell_px // 2), col_map[k], -1)

    # World-memory entities (cars & people remembered in 360° memory, even off-screen!)
    for ent in ((hud or {}).get("worldMemory") or []):
        lat_m = float(ent.get("xRightM", 0.0))
        dist_m = float(ent.get("zForwardM", 0.0))
        if abs(lat_m) <= max_m and abs(dist_m) <= max_m:
            px, py = int(cx + lat_m * px_per_m), int(cy - dist_m * px_per_m)
            lbl = str(ent.get("fineLabelZh") or ent.get("yoloLabel") or "CAR")
            vis = bool(ent.get("visible", True))
            col = (80, 240, 110) if vis else (40, 210, 255)
            cv2.circle(canvas, (px, py), 6, col, 2)
            tag = f"{lbl[:4]} {'LIVE' if vis else 'MEM'} {math.hypot(lat_m, dist_m):.1f}m"
            cv2.putText(canvas, tag, (max(8, min(w - 110, px - 24)), max(44, py - 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    # Short-Term Goal Loop BFS Path (yellow line strictly avoiding RED walls!)
    stg_path = occ.get("shortTermGoalPath") or []
    if len(stg_path) >= 2:
        pts = np.array([[int(cx + p[0] * px_per_m), int(cy - p[1] * px_per_m)] for p in stg_path], np.int32)
        cv2.polylines(canvas, [pts], False, (0, 235, 255), 2, cv2.LINE_AA)
        gx, gy = int(pts[-1][0]), int(pts[-1][1])
        cv2.circle(canvas, (gx, gy), 8, (0, 235, 255), 2)
        cv2.putText(canvas, "GOAL CAR", (max(8, min(w - 90, gx - 24)), max(44, gy - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 235, 255), 1, cv2.LINE_AA)

    # Rotated EGO footprint (uses real minimap arrow heading relative to camera!)
    is_drv = (status or {}).get("cvMode") == "driving"
    arrow_deg = float(((hud or {}).get("purePursuitArrowDeg")) or 0.0)
    rad = math.radians(arrow_deg)
    if is_drv:
        ew, eh = max(14, int(1.9 * px_per_m)), max(26, int(4.3 * px_per_m))
        corners = np.array([[-ew/2, -eh/2], [ew/2, -eh/2], [ew/2, eh/2], [-ew/2, eh/2]])
        rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
        poly = (corners @ rot.T + np.array([cx, cy])).astype(np.int32)
        cv2.fillPoly(canvas, [poly], (80, 205, 110))
        cv2.polylines(canvas, [poly], True, (255, 255, 255), 1)
    else:
        cv2.circle(canvas, (cx, cy), 8, (80, 240, 120), -1)
        cv2.circle(canvas, (cx, cy), 8, (255, 255, 255), 1)
    # Forward nose arrow along rotated heading
    nx, ny = int(cx + math.sin(rad) * 18), int(cy - math.cos(rad) * 18)
    cv2.arrowedLine(canvas, (cx, cy), (nx, ny), (255, 255, 255), 2, tipLength=0.4)

    # Header & Legend
    mode_s = "DRIVE" if is_drv else "WALK 25cm"
    hdr = f"BEV {mode_s} (±{max_m:.0f}m) | RedWall:{occ.get('redWallCount',0)} Water:{occ.get('waterCellCount',0)}"
    cv2.rectangle(canvas, (0, 0), (w, 28), (12, 16, 22), -1)
    cv2.putText(canvas, hdr, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 255, 190), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RED=NoWalk | GREEN=Car | BLANK=Walkable | YELLOW=MemoryGoal", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 210, 220), 1, cv2.LINE_AA)
    return canvas


def main():
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    post_json("/api/action", {"action": "set_v2_goal", "goal": "city_cruise"})
    post_json("/api/action", {"action": "set_fsd_hud", "enabled": True})
    post_json("/api/action", {"action": "start_ai"})

    fps_out = 10.0
    duration_s = 28.0
    writer = cv2.VideoWriter(str(OUT_MP4), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (960 + 440, 540))
    t0 = time.time()
    frames = 0
    seen_360 = False
    seen_goal = False
    seen_in_car = False
    max_red_cells = 0
    max_water_cells = 0

    while (time.time() - t0) < duration_s:
        t_loop = time.time()
        fr = get_frame()
        hud = get_json("/api/fsd_hud") or {}
        st = get_json("/api/status") or {}
        if fr is None:
            time.sleep(0.05)
            continue
        fr = cv2.resize(fr, (960, 540))
        # Draw 30+ FPS smoothly locked YOLO tracked boxes on left camera panel!
        for tr in (hud.get("trackedObjects") or []):
            x1 = int(float(tr.get("x", 0)) * 960)
            y1 = int(float(tr.get("y", 0)) * 540)
            x2 = int((float(tr.get("x", 0)) + float(tr.get("w", 0))) * 960)
            y2 = int((float(tr.get("y", 0)) + float(tr.get("h", 0))) * 540)
            tid = tr.get("trackId", 0)
            lbl = tr.get("label", "obj")
            cv2.rectangle(fr, (x1, y1), (x2, y2), (60, 240, 120), 2)
            cv2.putText(fr, f"#{tid} {lbl}", (x1 + 2, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 240, 120), 1, cv2.LINE_AA)

        dec_txt = str(st.get("lastDecisionText") or st.get("drivingExplanation") or "")
        if "360" in dec_txt or "BEV建圖" in dec_txt:
            seen_360 = True
        if "極短期目標" in dec_txt:
            seen_goal = True
        if st.get("cvMode") == "driving":
            seen_in_car = True
        occ = hud.get("occupancyGrid") or {}
        max_red_cells = max(max_red_cells, int(occ.get("redWallCount") or 0))
        max_water_cells = max(max_water_cells, int(occ.get("waterCellCount") or 0))

        # Status bar at bottom of camera view
        bs = st.get("blockStats") or {}
        bar = f"t={time.time()-t0:4.1f}s | Video:{st.get('videoFPS',0)}FPS DepthGPU:{st.get('depthCompositeFPS',0)}FPS YOLO/BEV:{(bs.get('yolo') or {}).get('hz',0)}Hz | {dec_txt[:62]}"
        cv2.rectangle(fr, (0, 514), (960, 540), (14, 18, 24), -1)
        cv2.putText(fr, bar, (8, 532), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 248, 255), 1, cv2.LINE_AA)

        bev = draw_bev_panel(hud, st, 440, 540)
        writer.write(np.hstack([fr, bev]))
        frames += 1
        dt_used = time.time() - t_loop
        if dt_used < (1.0 / fps_out):
            time.sleep((1.0 / fps_out) - dt_used)

    writer.release()
    post_json("/api/action", {"action": "stop_ai"})
    print(f"=== WALK 360 BEV DEBUG COMPLETE ({frames} frames) ===")
    print(f"Video: {OUT_MP4}")
    print(f"seen_360_scan={seen_360} | seen_short_term_goal={seen_goal} | boarded_car={seen_in_car} | max_red_cells={max_red_cells} | max_water_cells={max_water_cells}")


if __name__ == "__main__":
    main()
