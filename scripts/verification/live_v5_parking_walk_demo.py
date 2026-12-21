#!/usr/bin/env python3
"""
Live PS5 Real-Time BEV v5 Parking-Lot Self-Walk & Bird's-Eye Mapping Demo
=========================================================================
Controls the live PS5 character directly using the deployed BEV v5 Occupancy Grid:
  - Phase 1 (0.0s .. 6.5s) : Smooth 360° in-place scan (`rx = +0.55`) to map surrounding parked cars & walls.
  - Phase 2 (6.5s .. 26.5s): Autonomous BEV-guided walking along open blank aisles (strictly avoiding RED walls & BROWN cars!).
  - Phase 3 (26.5s .. 28.5s): Stationary hold to verify post-walk zero-jitter stability.

Records a 16:9 (1600x900) H.264 (`avc1`) proof video with:
  - Left  (780x900): Giant live 25cm Local BEV Grid (+-3.5m) + rotated rigid car OBBs + chosen safe heading arrow
  - Top-R (820x360): Live PS5 HD Camera + real-time telemetry & zero-collision audit
  - Bot-R (820x540): Large HD World Parking-Lot Bird's-Eye Blueprint (480x480) + rigid car list
"""
import json
import math
import shutil
import time
import urllib.request
from pathlib import Path
import cv2
import numpy as np

API = "http://127.0.0.1:8766"
OUT_DIR = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs")
ART_DIR = Path("/Users/hsucw/.gemini/antigravity/brain/76cb0f86-68a0-4b85-acfa-c38ee7002cca")

KIND_COLORS_BGR = {
    1: (22, 27, 35),     # Walkable road (subtle dark slate)
    2: (45, 45, 245),    # Red obstacle/wall
    5: (30, 30, 220),    # Immovable red wall
    3: (245, 195, 50),   # Water (blue)
    6: (61, 112, 168),   # Rigid Car (brown)
    7: (40, 175, 250),   # Breakable prop (orange)
    8: (235, 105, 215),  # Pedestrian (magenta)
}


def post_action(payload: dict):
    try:
        req = urllib.request.Request(
            f"{API}/api/action",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def get_json(path: str):
    try:
        with urllib.request.urlopen(f"{API}{path}", timeout=1.5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def get_frame():
    try:
        with urllib.request.urlopen(f"{API}/api/frame.jpg", timeout=0.8) as r:
            arr = np.frombuffer(r.read(), dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is not None and im.shape[0] >= 180:
                return im
    except Exception:
        return None
    return None


def choose_safe_walk_action(occ: dict):
    """
    Pure BEV-v5 local grid obstacle-avoiding planner:
    Evaluates candidate forward corridors [-55°..+55°] against RED walls (2,5), BROWN cars (6), & WATER (3).
    Returns (ly, lx, rx, chosen_deg, front_clear_m).
    """
    gs = int(occ.get("gridSize") or 48)
    cs = float(occ.get("cellSizeM") or 0.25)
    half = gs * 0.5
    blocked = set()
    for pair in (occ.get("sparseCells") or []):
        if len(pair) < 2:
            continue
        idx, k = int(pair[0]), int(pair[1])
        if k in (2, 3, 5, 6):
            blocked.add((idx // gs, idx % gs))

    def ray_clearance(ang_deg: float, max_m: float = 3.4) -> float:
        rad = math.radians(ang_deg)
        s, c = math.sin(rad), math.cos(rad)
        # Check corridor width +-0.42m along ray
        d = 0.40
        while d <= max_m:
            for lat_off in (-0.38, 0.0, 0.38):
                lat = d * s + lat_off * c
                dist = d * c - lat_off * s
                gx = int(math.floor(lat / cs + half))
                gy = int(math.floor(half - dist / cs))
                if 0 <= gx < gs and 0 <= gy < gs and (gy, gx) in blocked:
                    return max(0.0, d - 0.35)
            d += 0.20
        return max_m

    front_clear = ray_clearance(0.0)
    best_score = -1e9
    best_deg = 0.0
    for deg in (-55, -42, -30, -18, -8, 0, 8, 18, 30, 42, 55):
        clr = ray_clearance(float(deg))
        # Prefer widest clearance with gentle preference for straight ahead so we walk smoothly down parking aisles
        score = clr - abs(deg) * 0.012
        if score > best_score:
            best_score = score
            best_deg = float(deg)

    if front_clear < 1.35:
        # Too close to a brown car or red wall: pause forward walk and turn toward widest open lane!
        turn_dir = 1.0 if best_deg >= 0 else -1.0
        return 0.0, 0.0, 0.62 * turn_dir, best_deg, front_clear
    elif abs(best_deg) >= 18.0:
        # Smoothly steer camera toward open aisle while walking gently
        rx = max(-0.55, min(0.55, best_deg / 55.0))
        return -0.60, 0.0, rx, best_deg, front_clear
    else:
        # Wide open parking aisle ahead -> walk straight & smooth!
        rx = max(-0.25, min(0.25, best_deg / 60.0))
        return -0.78, 0.0, rx, best_deg, front_clear


def render_live_16x9(fr, hud, st, phase, t_el, cmd, stats, traj_xy, body_red_coords, body_car_coords, chosen_deg):
    occ = hud.get("occupancyGrid") or {}
    gs = int(occ.get("gridSize") or 48)
    cs = float(occ.get("cellSizeM") or 0.25)
    half = gs // 2
    sparse = occ.get("sparseCells") or []
    objs = occ.get("objects") or []
    yaw_deg = float(occ.get("egoYawDeg") or 0.0)

    body_red = len(body_red_coords) > 0
    body_car = len(body_car_coords) > 0
    is_fail = body_red or body_car

    # ---- LEFT HERO (780x900): LIVE 25cm LOCAL BEV GRID ----
    bev_w, bev_h = 780, 900
    bev = np.full((bev_h, bev_w, 3), (14, 18, 24), dtype=np.uint8)
    cv2.rectangle(bev, (0, 0), (bev_w, 42), (10, 14, 20), -1)
    if body_red:
        st_txt, st_col = f"RED WALL HIT ({len(body_red_coords)})", (60, 60, 255)
    elif body_car:
        st_txt, st_col = f"CAR TOUCH ({len(body_car_coords)})", (40, 155, 255)
    else:
        st_txt, st_col = f"{phase} | CLEAR 0 RED / 0 CAR", (75, 240, 120)
    cv2.putText(bev, f"LIVE PS5 BEV v5 (+-3.5m) | t={t_el:4.1f}s | {st_txt}", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, st_col, 2, cv2.LINE_AA)

    show_r = 14
    px_per_cell = 26
    cx, cy = bev_w // 2, 464
    g_min_x, g_max_x = cx - show_r * px_per_cell, cx + show_r * px_per_cell
    g_min_y, g_max_y = cy - show_r * px_per_cell, cy + show_r * px_per_cell

    for gi in range(-show_r, show_r + 1):
        is_m = (gi % 4 == 0)
        col_g = (48, 56, 68) if is_m else (24, 29, 38)
        x = cx + gi * px_per_cell
        y = cy + gi * px_per_cell
        cv2.line(bev, (x, g_min_y), (x, g_max_y), col_g, 2 if gi == 0 else 1)
        cv2.line(bev, (g_min_x, y), (g_max_x, y), col_g, 2 if gi == 0 else 1)
        if is_m and gi != 0:
            cv2.putText(bev, f"{gi // 4:+d}m", (x - 14, g_max_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (135, 150, 170), 1)
    for m in (1, 2, 3):
        rad = int(round((m / cs) * px_per_cell))
        cv2.circle(bev, (cx, cy), rad, (54, 66, 82), 1, cv2.LINE_AA)
        cv2.putText(bev, f"{m}m", (cx + 5, cy - rad + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 168, 190), 1)

    red_set = set(body_red_coords)
    car_set = set(body_car_coords)
    for pair in sparse:
        if len(pair) < 2:
            continue
        idx, k = int(pair[0]), int(pair[1])
        r, c = idx // gs, idx % gs
        dc, dr = c - half, r - half
        if abs(dc) > show_r or abs(dr) > show_r:
            continue
        x1, y1 = cx + dc * px_per_cell, cy + dr * px_per_cell
        col = KIND_COLORS_BGR.get(k, (80, 80, 80))
        cv2.rectangle(bev, (x1 + 2, y1 + 2), (x1 + px_per_cell - 2, y1 + px_per_cell - 2), col, -1)
        if (r, c) in red_set:
            cv2.rectangle(bev, (x1, y1), (x1 + px_per_cell, y1 + px_per_cell), (255, 255, 255), 3)
        elif (r, c) in car_set:
            cv2.rectangle(bev, (x1, y1), (x1 + px_per_cell, y1 + px_per_cell), (0, 220, 255), 3)

    # Rotated Rigid Car & Building OBBs
    ppm_local = px_per_cell / cs
    for o in objs:
        lat, dist = float(o.get("centerLatM", 0)), float(o.get("centerDistM", 0))
        if abs(lat) > 4.8 or abs(dist) > 4.8:
            continue
        ol, ow = float(o.get("lengthM", 4.35)), float(o.get("widthM", 1.85))
        yr = math.radians(float(o.get("yawDeg", 0.0)))
        hl, hw = ol * 0.5 * ppm_local, ow * 0.5 * ppm_local
        ux, uy = math.sin(yr), -math.cos(yr)
        vx, vy = math.cos(yr), math.sin(yr)
        ocx, ocy = cx + lat * ppm_local, cy - dist * ppm_local
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        cat = str(o.get("category", "")).upper()
        is_veh = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        bcol = (135, 195, 245) if is_veh else (120, 120, 255)
        cv2.polylines(bev, [pts], True, bcol, 2, cv2.LINE_AA)
        cv2.putText(bev, f"{cat} {ol:.1f}x{ow:.1f}m",
                    (max(g_min_x + 4, min(g_max_x - 115, int(ocx) - 40)), max(56, min(g_max_y - 10, int(ocy)))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 248, 255), 1, cv2.LINE_AA)

    # Chosen autonomous walking corridor arrow (bright green)
    if phase == "AUTO_WALK":
        ar = math.radians(chosen_deg)
        cv2.arrowedLine(bev, (cx, cy), (int(cx + math.sin(ar) * 90), int(cy - math.cos(ar) * 90)),
                        (80, 255, 130), 3, tipLength=0.28)

    # Ego body box
    bx1, bx2 = int(round(cx - (0.375 / cs) * px_per_cell)), int(round(cx + (0.375 / cs) * px_per_cell))
    by1, by2 = int(round(cy - (0.50 / cs) * px_per_cell)), int(round(cy + (0.25 / cs) * px_per_cell))
    cv2.rectangle(bev, (bx1, by1), (bx2, by2), (60, 60, 255) if is_fail else (80, 255, 130), 3)
    pts_ego = np.array([[cx, cy - 14], [cx - 10, cy + 10], [cx, cy + 4], [cx + 10, cy + 10]], np.int32)
    cv2.fillPoly(bev, [pts_ego], (255, 255, 255))

    cv2.rectangle(bev, (0, 868), (bev_w, 900), (10, 14, 20), -1)
    cv2.putText(bev, "RED=Wall  BROWN=RigidCar  ORG=Prop  BLU=Water  GREEN_ARROW=AutoWalk",
                (14, 889), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 225, 240), 1, cv2.LINE_AA)

    # ---- TOP-RIGHT (820x360): LIVE PS5 CAMERA + REAL-TIME STATS ----
    cam = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA)
    cv2.rectangle(cam, (0, 0), (640, 26), (10, 14, 20), -1)
    bs = (st or {}).get("blockStats") or {}
    cv2.putText(cam, f"LIVE PS5 | Vid:{(st or {}).get('videoFPS',0)}FPS DepthGPU:{(st or {}).get('depthCompositeFPS',0)}FPS YOLO:{(bs.get('yolo') or {}).get('hz',0)}Hz | LY:{cmd[0]:+.2f} RX:{cmd[2]:+.2f}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 244, 255), 1, cv2.LINE_AA)

    side = np.full((360, 180, 3), (12, 16, 22), dtype=np.uint8)
    cv2.line(side, (0, 0), (0, 360), (48, 60, 76), 1)
    verdict = "PASSING" if (stats["redHits"] == 0 and stats["carHits"] == 0 and stats["purpleFrames"] == 0) else "CHECK"
    cv2.putText(side, "LIVE BEV v5", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (185, 210, 235), 1, cv2.LINE_AA)
    cv2.putText(side, verdict, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (75, 240, 120) if verdict == "PASSING" else (60, 120, 255), 2, cv2.LINE_AA)
    s_lines = [
        (f"t = {t_el:4.1f}s", (225, 235, 248)),
        (f"Yaw : {yaw_deg:+5.1f}d", (195, 218, 240)),
        (f"RedHit : {stats['redHits']}", (75, 240, 120) if stats["redHits"] == 0 else (60, 60, 255)),
        (f"CarHit : {stats['carHits']}", (75, 240, 120) if stats["carHits"] == 0 else (40, 155, 255)),
        (f"Purple : {stats['purpleFrames']}", (75, 240, 120) if stats["purpleFrames"] == 0 else (235, 105, 215)),
        (f"Water  : {stats['waterFrames']}", (75, 240, 120) if stats["waterFrames"] == 0 else (245, 195, 50)),
        (f"Cars   : {stats['curCars']}", (135, 195, 245)),
        (f"CarStd : {stats['carStdCm']:.1f}cm", (90, 240, 130)),
        (f"Flip   : {stats['avgFlip']:.1f}%", (195, 215, 235)),
        (f"Osc    : {stats['avgOsc']:.2f}%", (195, 215, 235)),
    ]
    for i, (txt, col) in enumerate(s_lines):
        cv2.putText(side, txt, (14, 96 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    top_right = np.hstack([cam, side])

    # ---- BOTTOM-RIGHT (820x540): LIVE HD WORLD PARKING-LOT BLUEPRINT ----
    bot = np.full((540, 820, 3), (12, 16, 22), dtype=np.uint8)
    cv2.line(bot, (0, 0), (820, 0), (52, 64, 80), 2)
    cv2.putText(bot, "LIVE WORLD PARKING-LOT BIRD'S-EYE BLUEPRINT (+-12m, Rigid Cars)", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 238, 252), 1, cv2.LINE_AA)

    wx0, wy0 = 16, 42
    wpx = 5
    map_sz = 96 * wpx  # 480x480
    cv2.rectangle(bot, (wx0, wy0), (wx0 + map_sz, wy0 + map_sz), (18, 22, 30), -1)
    for g in range(0, 97, 8):
        col_l = (40, 48, 60) if g == 48 else (26, 32, 42)
        cv2.line(bot, (wx0 + g * wpx, wy0), (wx0 + g * wpx, wy0 + map_sz), col_l, 1)
        cv2.line(bot, (wx0, wy0 + g * wpx), (wx0 + map_sz, wy0 + g * wpx), col_l, 1)

    wcx, wcy = wx0 + 48 * wpx, wy0 + 48 * wpx
    w_ppm = wpx / cs
    yaw_rad = math.radians(yaw_deg)

    # Draw world grid cells (reconstructed from worldOccupiedSparse or ego-to-world projection of sparseCells)
    world_occ = occ.get("worldOccupiedSparse") or []
    if world_occ:
        for item in world_occ:
            if isinstance(item, list) and len(item) >= 3:
                wc, wr, wk = int(item[0]), int(item[1]), int(item[2])
                if 0 <= wc < 96 and 0 <= wr < 96:
                    cv2.rectangle(bot, (wx0 + wc * wpx, wy0 + wr * wpx),
                                  (wx0 + (wc + 1) * wpx - 1, wy0 + (wr + 1) * wpx - 1),
                                  KIND_COLORS_BGR.get(wk, (80, 80, 80)), -1)
    else:
        # Fallback: render crisp filled rigid vehicles + rotated local walls in world North-Up frame!
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        for pair in sparse:
            if len(pair) < 2: continue
            idx, k = int(pair[0]), int(pair[1])
            if k not in (2, 3, 5, 7): continue
            r, c = idx // gs, idx % gs
            lat_m = ((c + 0.5) - half) * cs
            dist_m = (half - (r + 0.5)) * cs
            wx = lat_m * cos_y + dist_m * sin_y
            wy = -lat_m * sin_y + dist_m * cos_y
            px = int(round(wcx + wx * w_ppm))
            py = int(round(wcy - wy * w_ppm))
            if wx0 <= px < wx0 + map_sz - 4 and wy0 <= py < wy0 + map_sz - 4:
                cv2.rectangle(bot, (px - 2, py - 2), (px + 2, py + 2), KIND_COLORS_BGR.get(k, (80, 80, 80)), -1)

    # Render crisp filled + outlined World-Locked Rigid Vehicles (works even when JSON omits worldOccupiedSparse!)
    vehs = [o for o in objs if str(o.get("category", "")).upper() in ("CAR", "VAN", "TRUCK", "MOTO")]
    for o in vehs:
        owx, owy = float(o.get("worldX", 0.0)), float(o.get("worldY", 0.0))
        if abs(owx) > 11.8 or abs(owy) > 11.8:
            continue
        ol, ow = float(o.get("lengthM", 4.35)), float(o.get("widthM", 1.85))
        w_ang = math.radians(float(o.get("yawDeg", 0.0))) + yaw_rad
        hl, hw = ol * 0.5 * w_ppm, ow * 0.5 * w_ppm
        ux, uy = math.sin(w_ang), -math.cos(w_ang)
        vx, vy = math.cos(w_ang), math.sin(w_ang)
        ocx, ocy = wcx + owx * w_ppm, wcy - owy * w_ppm
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        if not world_occ:
            cv2.fillPoly(bot, [pts], (61, 112, 168))
        cv2.polylines(bot, [pts], True, (150, 210, 255), 2 if o.get("isLocked") else 1, cv2.LINE_AA)

    # Walked trajectory (bright green)
    if len(traj_xy) >= 2:
        cur_x, cur_y = traj_xy[-1]
        for i in range(1, len(traj_xy)):
            x0, y0 = traj_xy[i - 1]
            x1, y1 = traj_xy[i]
            px0, py0 = int(round(wcx + (x0 - cur_x) * w_ppm)), int(round(wcy - (y0 - cur_y) * w_ppm))
            px1, py1 = int(round(wcx + (x1 - cur_x) * w_ppm)), int(round(wcy - (y1 - cur_y) * w_ppm))
            if wx0 <= px0 < wx0 + map_sz and wy0 <= py0 < wy0 + map_sz and wx0 <= px1 < wx0 + map_sz and wy0 <= py1 < wy0 + map_sz:
                cv2.line(bot, (px0, py0), (px1, py1), (80, 255, 130), 2, cv2.LINE_AA)

    for ed in (-34.0, 34.0):
        er = yaw_rad + math.radians(ed)
        cv2.line(bot, (wcx, wcy), (int(wcx + math.sin(er) * 7.5 * w_ppm), int(wcy - math.cos(er) * 7.5 * w_ppm)), (55, 85, 105), 1, cv2.LINE_AA)
    cv2.circle(bot, (wcx, wcy), 6, (80, 255, 130), -1)
    cv2.arrowedLine(bot, (wcx, wcy), (int(wcx + math.sin(yaw_rad) * 20), int(wcy - math.cos(yaw_rad) * 20)), (255, 255, 255), 2, tipLength=0.4)
    cv2.rectangle(bot, (wx0, wy0), (wx0 + map_sz, wy0 + map_sz), (68, 82, 98), 1)

    tx = 514
    cv2.putText(bot, "LIVE LOCKED RIGID CARS", (tx, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 205, 230), 1, cv2.LINE_AA)
    cv2.line(bot, (tx, 74), (806, 74), (48, 58, 72), 1)
    vehs.sort(key=lambda o: math.hypot(float(o.get("centerLatM", 0)), float(o.get("centerDistM", 0))))
    for k_i, o in enumerate(vehs[:14]):
        cat = str(o.get("category", "CAR")).upper()
        ol, ow = float(o.get("lengthM", 0)), float(o.get("widthM", 0))
        d_m = math.hypot(float(o.get("centerLatM", 0)), float(o.get("centerDistM", 0)))
        oid = int(o.get("id", 0)) - 10000
        lck = "LOCK" if o.get("isLocked") else "NEW "
        col_v = (135, 195, 245) if o.get("isLocked") else (160, 175, 190)
        cv2.putText(bot, f"#{oid:<2d} {cat:<5s} {ol:.1f}x{ow:.1f}m {d_m:4.1f}m [{lck}]",
                    (tx, 100 + k_i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_v, 1, cv2.LINE_AA)

    right_col = np.vstack([top_right, bot])
    return np.hstack([bev, right_col])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = OUT_DIR / "live_v5_parking_lot_walk.mp4"
    strip_path = OUT_DIR / "live_v5_parking_lot_walk_strip.jpg"
    json_path = OUT_DIR / "live_v5_parking_lot_walk.json"

    # Enable full-speed live BEV v5 perception (LiveControl OFF so old AI doesn't hijack our sticks!)
    post_action({"action": "release_all"})
    post_action({"action": "set_fsd_hud", "enabled": True})
    st0 = get_json("/api/status") or {}
    toggled_live = False
    if st0.get("liveControl", True):
        post_action({"action": "toggle_live"})
        toggled_live = True
    post_action({"action": "start_ai"})
    time.sleep(2.5)  # Warm up ANE Depth+YOLO+SemSeg+BEV v5

    fps = 12.0
    vw = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (1600, 900))

    red_hits = 0
    car_hits = 0
    purple_frames = 0
    water_frames = 0
    flips = []
    oscs = []
    car_dims = {}
    traj_xy = [(0.0, 0.0)]
    wx, wy = 0.0, 0.0
    prev_t = time.time()
    t0 = prev_t
    total_dur = 28.0
    frames_count = 0
    key_renders = []

    try:
        while True:
            now = time.time()
            t_el = now - t0
            if t_el >= total_dur:
                break
            dt = max(0.02, min(0.25, now - prev_t))
            prev_t = now

            fr = get_frame()
            hud = get_json("/api/fsd_hud") or {}
            st = get_json("/api/status") or {}
            if fr is None:
                time.sleep(0.03)
                continue

            occ = hud.get("occupancyGrid") or {}
            gs = int(occ.get("gridSize") or 48)
            cs = float(occ.get("cellSizeM") or 0.25)
            half = gs // 2

            # Decide control sticks for current phase
            chosen_deg = 0.0
            if t_el < 6.5:
                phase = "360_SCAN"
                ly, lx, rx = 0.0, 0.0, 0.55
            elif t_el < 25.5:
                phase = "AUTO_WALK"
                ly, lx, rx, chosen_deg, _ = choose_safe_walk_action(occ)
            else:
                phase = "FINAL_HOLD"
                ly, lx, rx = 0.0, 0.0, 0.0

            post_action({"action": "stick", "stick": "left", "x": lx, "y": ly, "active": (abs(lx) > 0.02 or abs(ly) > 0.02)})
            post_action({"action": "stick", "stick": "right", "x": rx, "y": 0.0, "active": (abs(rx) > 0.02)})

            # Audit real-time collisions & quality on live BEV v5
            b_red = []
            b_car = []
            has_purple = False
            has_water = False
            for pair in (occ.get("sparseCells") or []):
                if len(pair) < 2: continue
                idx, k = int(pair[0]), int(pair[1])
                r, c = idx // gs, idx % gs
                dist_m = (half - 0.5 - r) * cs
                lat_m = (c - half + 0.5) * cs
                if k in (2, 5) and -0.25 <= dist_m <= 0.50 and abs(lat_m) <= 0.375:
                    b_red.append((r, c))
                elif k == 6 and -0.25 <= dist_m <= 0.375 and abs(lat_m) <= 0.375:
                    b_car.append((r, c))
                elif k == 8:
                    has_purple = True
                elif k == 3:
                    has_water = True

            if b_red: red_hits += 1
            if b_car: car_hits += 1
            if has_purple: purple_frames += 1
            if has_water: water_frames += 1

            flips.append(float(occ.get("worldFlipRate") or 0.0) * 100.0)
            oscs.append(float(occ.get("worldOscRate") or 0.0) * 100.0)
            objs = occ.get("objects") or []
            vehs = [o for o in objs if str(o.get("category", "")).upper() in ("CAR", "VAN", "TRUCK", "MOTO")]
            for o in vehs:
                car_dims.setdefault(o.get("id", 0), []).append((float(o.get("lengthM", 0)), float(o.get("widthM", 0))))

            dim_stds = [0.5 * (float(np.std([v[0] for v in vs])) + float(np.std([v[1] for v in vs]))) for vs in car_dims.values() if len(vs) >= 4]
            car_std_cm = round(float(np.mean(dim_stds)) * 100.0, 1) if dim_stds else 0.0

            # Integrate approximate live walked path
            spd = 1.45 * abs(ly) if ly < -0.15 else 0.0
            yr = math.radians(float(occ.get("egoYawDeg") or 0.0))
            wx += math.sin(yr) * spd * dt
            wy += math.cos(yr) * spd * dt
            traj_xy.append((wx, wy))

            stats = {
                "redHits": red_hits,
                "carHits": car_hits,
                "purpleFrames": purple_frames,
                "waterFrames": water_frames,
                "curCars": len(vehs),
                "carStdCm": car_std_cm,
                "avgFlip": float(np.mean(flips)),
                "avgOsc": float(np.mean(oscs)),
            }
            rendered = render_live_16x9(fr, hud, st, phase, t_el, (ly, lx, rx), stats, traj_xy, b_red, b_car, chosen_deg)
            vw.write(rendered)
            frames_count += 1
            if frames_count in (45, 110, 180, 250):
                key_renders.append(rendered)

            elapsed_step = time.time() - now
            if elapsed_step < (1.0 / fps):
                time.sleep((1.0 / fps) - elapsed_step)
    finally:
        post_action({"action": "release_all"})
        post_action({"action": "stop_ai"})
        if toggled_live:
            post_action({"action": "toggle_live"})
        vw.release()

    if key_renders:
        tiles = [cv2.resize(k, (800, 450)) for k in key_renders[:4]]
        while len(tiles) < 4:
            tiles.append(tiles[-1])
        cv2.imwrite(str(strip_path), np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

    if ART_DIR.exists():
        shutil.copy2(mp4_path, ART_DIR / mp4_path.name)
        if strip_path.exists():
            shutil.copy2(strip_path, ART_DIR / strip_path.name)

    dim_stds = [0.5 * (float(np.std([v[0] for v in vs])) + float(np.std([v[1] for v in vs]))) for vs in car_dims.values() if len(vs) >= 4]
    report = {
        "frames": frames_count,
        "durationSec": round(time.time() - t0, 1),
        "bodyRedHits": red_hits,
        "bodyCarHits": car_hits,
        "purpleFrames": purple_frames,
        "waterFrames": water_frames,
        "uniqueRigidCars": len(car_dims),
        "carSizeStdCm": round(float(np.mean(dim_stds)) * 100.0, 1) if dim_stds else 0.0,
        "avgWorldFlipPct": round(float(np.mean(flips)) if flips else 0.0, 2),
        "avgWorldOscPct": round(float(np.mean(oscs)) if oscs else 0.0, 2),
        "video": str(mp4_path),
        "httpUrl": f"http://127.0.0.1:8766/api/proof/{mp4_path.name}",
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 72)
    print("  LIVE PS5 BEV v5 PARKING-LOT SELF-WALK REPORT")
    print("=" * 72)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
