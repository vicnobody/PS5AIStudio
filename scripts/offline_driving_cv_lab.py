#!/usr/bin/env python3
"""Offline Driving CV Replay Lab — visually validates:
1. Connected Minimap Pure-Pursuit Path-Following (walks connected teal pixels from player arrow!)
2. Lower-Band Drivable Asphalt Road Mask (separates grey smooth asphalt from concrete walls, bushes, stairs, cones)
3. Real-time diagnostic overlay contact sheets on recorded 30 FPS GTA 6 proof videos.
"""
import sys
from collections import deque
from pathlib import Path
import cv2
import numpy as np


def analyze_minimap_pure_pursuit(frame_bgr: np.ndarray):
    """Extract connected teal GPS path starting from the player arrow in GTA 6 bottom-left minimap."""
    h, w = frame_bgr.shape[:2]
    # GTA 6 minimap ROI (matches H264HardwareDecoder.swift bottom-left minimap box)
    x0, x1 = int(w * 0.015), int(w * 0.235)
    y0, y1 = int(h * 0.745), int(h * 0.975)
    roi = frame_bgr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]

    # Downscale minimap to canonical 96x64 for fast, identical C/Swift porting!
    small = cv2.resize(roi, (96, 64), interpolation=cv2.INTER_AREA)
    b = small[:, :, 0].astype(np.int16)
    g = small[:, :, 1].astype(np.int16)
    r = small[:, :, 2].astype(np.int16)

    # GTA 6 teal/cyan GPS line: high G & B, clearly lower R!
    # Exclude bottom-left/right purple/green circular shop icons by requiring clean cyan hue:
    # g >= 140, b >= 130, g - r >= 40, b - r >= 30, |g - b| <= 65
    teal = (g >= 135) & (b >= 125) & ((g - r) >= 40) & ((b - r) >= 30) & (np.abs(g - b) <= 68)
    # Mask out extreme corners where HUD badges (RK icon, purple shop badges) sit
    teal[:4, :] = False
    teal[-4:, :] = False
    teal[:, :4] = False
    teal[:, -4:] = False

    # Locate player arrow anchor (GTA 6 puts player triangle around x=48, y=46 in 96x64 minimap!)
    # Refine by looking for white/black arrow center in [36..60, 38..56], fallback (48, 47)
    px, py = 48, 47

    ys, xs = np.where(teal)
    if len(xs) < 6:
        return {
            "detected": False, "steer": 0.0, "u_turn": False,
            "look_pt": None, "seed_pt": None, "small": small, "teal": teal, "player": (px, py)
        }

    # Find connected teal components with >= 16 pixels (filters out tiny 6-12px green/cyan car/shop icons!)
    # and pick the REAL GPS route component closest to the player arrow!
    visited = np.zeros((64, 96), dtype=bool)
    best_comp = None
    best_seed = None
    best_seed_dist = 999.0
    for y0_c, x0_c in zip(ys, xs):
        if visited[y0_c, x0_c]:
            continue
        comp = []
        q_c = deque([(int(x0_c), int(y0_c))])
        visited[y0_c, x0_c] = True
        while q_c:
            cx, cy = q_c.popleft()
            comp.append((cx, cy))
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < 96 and 0 <= ny < 64 and teal[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q_c.append((nx, ny))
        if len(comp) < 28:
            continue  # Tiny icon (personal car badge / shop icon <= 24px), NOT a GPS road route!
        c_arr = np.array(comp, dtype=np.float32)
        span_x = float(c_arr[:, 0].max() - c_arr[:, 0].min())
        span_y = float(c_arr[:, 1].max() - c_arr[:, 1].min())
        if max(span_x, span_y) < 12.0:
            continue  # Compact square icon, NOT an elongated road segment!
        # Find closest pixel in this real GPS route component to player arrow
        c_dists = np.hypot(c_arr[:, 0] - px, c_arr[:, 1] - py)
        mi = int(np.argmin(c_dists))
        md = float(c_dists[mi])
        if md < best_seed_dist:
            best_seed_dist = md
            best_seed = (comp[mi][0], comp[mi][1])
            best_comp = comp

    if best_seed is None or best_seed_dist > 38.0:
        return {
            "detected": False, "steer": 0.0, "u_turn": False,
            "look_pt": None, "seed_pt": None, "small": small, "teal": teal, "player": (px, py)
        }

    sx, sy = best_seed

    # Connected BFS along teal path (allow 2-px bridge for antialiasing / icon overlap!)
    dist_map = np.full((64, 96), -1, dtype=np.int32)
    q = deque([(sx, sy)])
    dist_map[sy, sx] = 0
    path_pts = []  # (path_steps, x, y)
    while q:
        cx, cy = q.popleft()
        cd = dist_map[cy, cx]
        path_pts.append((cd, cx, cy))
        if cd >= 36:
            continue
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < 96 and 0 <= ny < 64 and teal[ny, nx] and dist_map[ny, nx] == -1:
                    dist_map[ny, nx] = cd + 1
                    q.append((nx, ny))

    # Pure Pursuit lookahead: pick centroid of connected pixels at close path distance 4..11 steps from seed!
    # Close lookahead follows immediate parking-lot exits & 90-deg turns instead of shortcutting across U-bends!
    band = [(x, y) for (d, x, y) in path_pts if 4 <= d <= 11]
    if len(band) < 3:
        band = [(x, y) for (d, x, y) in path_pts if 2 <= d <= 16] or [(sx, sy)]
    lx = float(np.mean([p[0] for p in band]))
    ly = float(np.mean([p[1] for p in band]))

    # Vector from player arrow (or seed if close) to lookahead point
    vx = lx - px
    vy = py - ly  # positive = UP (forward in GTA minimap!), negative = DOWN (behind car!)
    heading_rad = float(np.arctan2(vx, vy))  # 0 = straight ahead, +pi/2 = right, -pi/2 = left, ±pi = behind!
    heading_deg = float(np.degrees(heading_rad))

    u_turn = abs(heading_deg) >= 120.0
    # Smooth Pure Pursuit proportional steer: 65 deg -> full ±1.0 steer
    steer = float(np.clip(heading_deg / 65.0, -1.0, 1.0))

    return {
        "detected": True,
        "steer": steer,
        "heading_deg": heading_deg,
        "u_turn": u_turn,
        "look_pt": (int(round(lx)), int(round(ly))),
        "seed_pt": (sx, sy),
        "small": small,
        "teal": teal,
        "dist_map": dist_map,
        "player": (px, py),
    }


def analyze_drivable_road_mask(frame_bgr: np.ndarray):
    """Lower-band drivable asphalt segmentation right in front of the ego car.
    Separates smooth low-saturation grey/dark asphalt from:
      - Bright white sunlit concrete walls (v > 188)
      - Green palm bushes / grass (g - r >= 8 or high saturation)
      - High-texture clutter (stairs, fences, foliage)
    """
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    b = small[:, :, 0].astype(np.int16)
    g = small[:, :, 1].astype(np.int16)
    r = small[:, :, 2].astype(np.int16)

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c
    luma = (r * 30 + g * 59 + b * 11) // 100

    # Local gradient magnitude (high on leaves, chain-link fence, stairs, walls with brick/slats)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    grad = np.abs(gx) + np.abs(gy)

    # Asphalt signature calibrated on Vice City golden-hour & shaded streets:
    # - Warm neutral grey/tan (sat <= 40, not green foliage g-r <= 5)
    # - Rejects bright white concrete walls (luma <= 173) AND dark bush shadows (luma >= 52)
    # - Rejects dense leafy foliage & chain-link fences (grad <= 105, vs bushes p50=140 / mean=185!)
    is_asphalt = (
        (sat <= 40)
        & (luma >= 52) & (luma <= 173)
        & ((g - r) <= 5)
        & (grad <= 105)
    )

    # Evaluate in forward driving apron: y in [44..78] (rows 49%..87% of frame),
    # excluding ego vehicle silhouette box x in [52..108], y in [50..88] and minimap x in [0..38], y in [64..90]
    valid = np.zeros((90, 160), dtype=bool)
    valid[44:78, 8:152] = True
    valid[52:90, 52:108] = False  # ego car body
    valid[64:90, 0:42] = False    # minimap HUD

    road = is_asphalt & valid

    # 3 forward corridors: Left (x=8..58), Center-Ahead-of-Hood (x=54..106, y=42..56), Right (x=102..152)
    mask_l = valid.copy(); mask_l[:, 58:] = False
    mask_r = valid.copy(); mask_r[:, :102] = False
    mask_c = np.zeros((90, 160), dtype=bool); mask_c[42:56, 54:106] = True

    road_l = float(np.sum(road & mask_l)) / max(1.0, float(np.sum(mask_l)))
    road_c = float(np.sum(is_asphalt & mask_c)) / max(1.0, float(np.sum(mask_c)))
    road_r = float(np.sum(road & mask_r)) / max(1.0, float(np.sum(mask_r)))

    # Road steer pushes smoothly toward the open asphalt side!
    road_steer = float(np.clip((road_r - road_l) * 2.2, -1.0, 1.0))

    return {
        "road_l": road_l,
        "road_c": road_c,
        "road_r": road_r,
        "road_steer": road_steer,
        "road_mask": road,
        "valid_mask": valid,
        "small": small,
    }


def render_diagnostic_frame(frame_bgr: np.ndarray, ts_sec: float):
    pp = analyze_minimap_pure_pursuit(frame_bgr)
    rm = analyze_drivable_road_mask(frame_bgr)

    vis = cv2.resize(frame_bgr, (640, 360))
    # Overlay drivable asphalt mask in translucent green on main view
    mask_big = cv2.resize(rm["road_mask"].astype(np.uint8) * 255, (640, 360), interpolation=cv2.INTER_NEAREST)
    green_layer = np.zeros_like(vis)
    green_layer[:, :, 1] = 220
    vis = np.where(mask_big[:, :, None] > 0, (vis * 0.65 + green_layer * 0.35).astype(np.uint8), vis)

    # Combined steering preview (Pure Pursuit + Road Mask safety veto!)
    pp_steer = pp["steer"] if pp["detected"] else 0.0
    road_gap = rm["road_r"] - rm["road_l"]
    # If Pure Pursuit wants LEFT into a zero-asphalt wall/bushes while RIGHT has wide-open asphalt -> follow asphalt!
    left_no_road = (rm["road_l"] < 0.22 and rm["road_r"] >= 0.38)
    right_no_road = (rm["road_r"] < 0.22 and rm["road_l"] >= 0.38)
    if pp["detected"]:
        if (pp_steer < -0.20 and left_no_road) or (pp_steer > 0.20 and right_no_road):
            fused = float(np.clip(rm["road_steer"] * 0.85, -0.9, 0.9))
            mode = "ROAD-VETO"
        elif pp["u_turn"]:
            fused = 0.85 if rm["road_r"] >= rm["road_l"] else -0.85
            mode = "U-TURN"
        else:
            fused = float(np.clip(pp_steer * 0.72 + rm["road_steer"] * 0.28, -0.9, 0.9))
            mode = "PURE-PURSUIT"
    else:
        fused = rm["road_steer"]
        mode = "ROAD-ONLY"

    # Draw zoomed Pure Pursuit minimap diagnostic in top-right corner!
    mm = cv2.resize(pp["small"], (192, 128), interpolation=cv2.INTER_NEAREST)
    if pp.get("dist_map") is not None:
        conn = (pp["dist_map"] >= 0).astype(np.uint8) * 255
        conn_big = cv2.resize(conn, (192, 128), interpolation=cv2.INTER_NEAREST)
        mm[conn_big > 0] = (0, 255, 255)  # yellow = connected BFS path!
    px, py = pp["player"]
    cv2.circle(mm, (px * 2, py * 2), 4, (255, 255, 255), -1)
    if pp["look_pt"] is not None:
        lx, ly = pp["look_pt"]
        cv2.arrowedLine(mm, (px * 2, py * 2), (lx * 2, ly * 2), (0, 0, 255), 2, tipLength=0.25)
    vis[8:136, 440:632] = mm
    cv2.rectangle(vis, (440, 8), (632, 136), (255, 255, 255), 1)

    # Draw fused steering arrow at top-center
    cx, cy = 320, 72
    ex = int(cx + fused * 110)
    ey = int(cy - 45)
    cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 4, tipLength=0.28)

    # Text telemetry bar
    cv2.rectangle(vis, (0, 0), (435, 58), (0, 0, 0), -1)
    hdg = pp.get("heading_deg", 0.0) if pp["detected"] else 0.0
    cv2.putText(vis, f"t={ts_sec:4.1f}s [{mode}] fused={fused:+.2f} PP={pp_steer:+.2f}({hdg:+.0f}deg)",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"Asphalt L={rm['road_l']*100:2.0f}% C={rm['road_c']*100:2.0f}% R={rm['road_r']*100:2.0f}% roadSteer={rm['road_steer']:+.2f}",
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 120), 1, cv2.LINE_AA)
    return vis, mode, fused, pp, rm


def make_contact_sheet(video_path: str, timestamps: list[float], out_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    tiles = []
    print(f"=== Offline CV Replay: {Path(video_path).name} (fps={fps:.1f}) ===")
    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        vis, mode, fused, pp, rm = render_diagnostic_frame(frame, ts)
        tiles.append(vis)
        hdg = pp.get("heading_deg", 0.0) if pp["detected"] else 0.0
        print(f"  t={ts:5.1f}s | {mode:12s} | fused={fused:+.2f} | PP={pp['steer']:+.2f} ({hdg:+4.0f}deg) | Asphalt(L/C/R)=({rm['road_l']*100:2.0f}/{rm['road_c']*100:2.0f}/{rm['road_r']*100:2.0f}%)")
    cap.release()
    if not tiles:
        return
    cols = 2
    rows = (len(tiles) + 1) // 2
    while len(tiles) < rows * cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid_rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    sheet = np.vstack(grid_rows)
    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(f"Saved contact sheet -> {out_path} ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    root = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs")
    make_contact_sheet(
        str(root / "proof_20261220_080242.mp4"),
        [10.0, 35.0, 43.0, 56.0, 75.0, 88.0],
        "/tmp/cv_lab_clean10.jpg",
    )
    make_contact_sheet(
        str(root / "proof_20261220_072002.mp4"),
        [3.5, 13.5, 19.0, 31.0],
        "/tmp/cv_lab_clean6.jpg",
    )
