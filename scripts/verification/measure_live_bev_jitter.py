#!/usr/bin/env python3
"""
Live PS5 Real-Time BEV Jitter Profiler & Video Proof Recorder (`BEFORE` vs `AFTER` training/tuning)!

Runs a deterministic 14-second live PS5 protocol:
  - Phase 1 (0.0s .. 4.5s): Stationary hold (ZERO stick input -> exposes sensor/depth/yaw self-jitter!)
  - Phase 2 (4.5s .. 9.5s): Smooth right-stick (R) pan (+0.75 for 2.5s, -0.75 for 2.5s -> exposes turn jitter!)
  - Phase 3 (9.5s .. 14.0s): Stationary hold again (checks post-turn settling & zero residual shimmer!)

Polls live `/api/frame_hd.jpg` + `/api/fsd_hud` + `/api/status` at ~12 FPS, measures EXACT user-visible jitter:
  1. Stationary `egoYaw` drift/std (deg)
  2. Stationary `EGO arrow` jitter (deg)
  3. Screen-space `BEV Cell Flip %` and 3-frame `A->B->A Flicker %`
  4. `World-Frame Flip %` and `World-Frame Osc %`
  5. `OBB Box Center Jitter (cm)` and `OBB Size Jitter (cm)`
  6. Legacy `FSD Obstacles` count/position jitter vs structured `occ.objects`

Outputs:
  - Video: `logs/tuning_proofs/live_bev_jitter_<tag>.mp4`
  - Keyframe strip: `/tmp/live_bev_jitter_<tag>_strip.jpg`
  - JSON report: `logs/tuning_proofs/live_bev_jitter_<tag>.json`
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
OUT_DIR = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs")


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
        with urllib.request.urlopen(f"{API}/api/frame_hd.jpg", timeout=1.5) as r:
            buf = np.frombuffer(r.read(), dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def unpack_sparse(occ: dict):
    gN = int(occ.get("gridSize") or 48)
    g = np.zeros((gN, gN), dtype=np.uint8)
    for pair in occ.get("sparseCells") or []:
        if len(pair) >= 2:
            idx, k = int(pair[0]), int(pair[1])
            if 0 <= idx < gN * gN:
                g[idx // gN, idx % gN] = k
    return g


def draw_live_frame(fr_img, hud, st, phase, t_el, hist_flip, hist_osc, hist_yaw, tag):
    img = cv2.resize(fr_img, (800, 450))
    occ = (hud or {}).get("occupancyGrid") or {}
    gN = int(occ.get("gridSize") or 48)
    cM = float(occ.get("cellSizeM") or 0.25)
    halfG = gN * 0.5
    max_m = max(6.0, halfG * cM)

    # Center: Live BEV Panel (450x450)
    bw, bh = 450, 450
    bev = np.full((bh, bw, 3), (16, 20, 28), dtype=np.uint8)
    cx, cy = bw // 2, int(bh * 0.54)
    ppm = (bw * 0.44) / max_m
    step_m = 2 if max_m <= 8.0 else 4
    for m in range(-int(max_m), int(max_m) + 1, step_m):
        gx, gy = int(cx + m * ppm), int(cy - m * ppm)
        col = (52, 60, 74) if m == 0 else (30, 35, 44)
        cv2.line(bev, (gx, 28), (gx, bh - 20), col, 1)
        cv2.line(bev, (8, gy), (bw - 8, gy), col, 1)

    col_map = {2: (55, 55, 245), 5: (25, 25, 255), 3: (255, 165, 25), 4: (180, 245, 70), 6: (61, 112, 168), 7: (30, 175, 255), 8: (0, 230, 255)}
    cell_px = max(3, int(cM * ppm) + 1)
    for pair in occ.get("sparseCells") or []:
        if len(pair) < 2:
            continue
        idx, k = int(pair[0]), int(pair[1])
        if k not in col_map:
            continue
        gy, gx = idx // gN, idx % gN
        lat_m = ((gx + 0.5) - halfG) * cM
        dist_m = (halfG - (gy + 0.5)) * cM
        px, py = int(cx + lat_m * ppm), int(cy - dist_m * ppm)
        cv2.rectangle(bev, (px - cell_px // 2, py - cell_px // 2), (px + cell_px // 2, py + cell_px // 2), col_map[k], -1)

    for obj in occ.get("objects") or []:
        lat_m, dist_m = float(obj.get("centerLatM", 0)), float(obj.get("centerDistM", 0))
        if abs(lat_m) > max_m + 1.0 or abs(dist_m) > max_m + 1.0:
            continue
        w_m, l_m = float(obj.get("widthM", 1.0)), float(obj.get("lengthM", 2.0))
        yr = math.radians(float(obj.get("yawDeg", 0.0)))
        cat = str(obj.get("category", "WALL"))
        is_veh = cat in ("CAR", "VAN", "TRUCK", "MOTO")
        hl, hw = l_m * 0.5 * ppm, w_m * 0.5 * ppm
        ux, uy = math.sin(yr), -math.cos(yr)
        vx, vy = math.cos(yr), math.sin(yr)
        ocx, ocy = cx + lat_m * ppm, cy - dist_m * ppm
        pts = np.array([
            [ocx + ux * hl + vx * hw, ocy + uy * hl + vy * hw],
            [ocx + ux * hl - vx * hw, ocy + uy * hl - vy * hw],
            [ocx - ux * hl - vx * hw, ocy - uy * hl - vy * hw],
            [ocx - ux * hl + vx * hw, ocy - uy * hl + vy * hw],
        ], dtype=np.int32)
        col = (105, 165, 225) if is_veh else (120, 120, 255)
        cv2.polylines(bev, [pts], True, col, 2 if obj.get("isLocked") else 1, cv2.LINE_AA)
        cv2.putText(bev, f"{cat} {l_m:.1f}x{w_m:.1f}m", (max(6, min(bw - 115, int(ocx) - 34)), max(40, int(ocy) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    cv2.circle(bev, (cx, cy), 7, (80, 240, 120), -1)
    cv2.arrowedLine(bev, (cx, cy), (cx, cy - 18), (255, 255, 255), 2, tipLength=0.4)
    cv2.rectangle(bev, (0, 0), (bw, 26), (10, 14, 20), -1)
    cv2.putText(bev, f"LIVE BEV [{tag}] | Flip:{hist_flip[-1]:.1f}% Osc:{hist_osc[-1]:.1f}%", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 255, 190), 1, cv2.LINE_AA)

    # Right: Live Jitter Telemetry Chart (350x450)
    rw, rh = 350, 450
    chart = np.full((rh, rw, 3), (12, 16, 24), dtype=np.uint8)
    cv2.rectangle(chart, (0, 0), (rw, 26), (10, 14, 20), -1)
    cv2.putText(chart, f"LIVE JITTER MONITOR | {phase}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 215, 255), 1, cv2.LINE_AA)

    def plot_series(vals, y_top, y_bot, max_v, col, label):
        cv2.rectangle(chart, (14, y_top), (rw - 14, y_bot), (24, 30, 42), 1)
        cur = vals[-1] if vals else 0.0
        cv2.putText(chart, f"{label}: {cur:.2f}", (18, y_top + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        if len(vals) >= 2:
            tail = vals[-80:]
            pts = []
            for i, v in enumerate(tail):
                x = int(16 + (i / max(1, len(tail) - 1)) * (rw - 32))
                y = int(y_bot - 4 - min(1.0, max(0.0, v / max(1e-3, max_v))) * (y_bot - y_top - 22))
                pts.append([x, y])
            cv2.polylines(chart, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    plot_series(hist_flip, 38, 155, 40.0, (60, 200, 255), "Screen Cell Flip % (lower=better)")
    plot_series(hist_osc, 168, 285, 25.0, (80, 110, 255), "3-Frame A->B->A Flicker %")
    plot_series([abs(y) for y in hist_yaw], 298, 415, 180.0, (100, 245, 140), "|EgoYaw| deg")

    bs = (st or {}).get("blockStats") or {}
    cv2.rectangle(img, (0, 0), (800, 26), (10, 14, 20), -1)
    cv2.putText(img, f"t={t_el:4.1f}s | {phase} | Video:{(st or {}).get('videoFPS',0)}FPS DepthGPU:{(st or {}).get('depthCompositeFPS',0)}FPS YOLO:{(bs.get('yolo') or {}).get('hz',0)}Hz", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 245, 255), 1, cv2.LINE_AA)
    return np.hstack([img, bev, chart])


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "BEFORE"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = OUT_DIR / f"live_bev_jitter_{tag}.mp4"
    json_path = OUT_DIR / f"live_bev_jitter_{tag}.json"
    strip_path = Path(f"/tmp/live_bev_jitter_{tag}_strip.jpg")

    # Enable full-speed live perception (Depth+YOLO+BEV @ 30-64 FPS) with LiveControl OFF so AI never hijacks manual sticks!
    post_action({"action": "release_all"})
    post_action({"action": "set_fsd_hud", "enabled": True})
    st0 = get_json("/api/status") or {}
    toggled_live = False
    if st0.get("liveControl", True):
        post_action({"action": "toggle_live"})
        toggled_live = True
    post_action({"action": "start_ai"})
    time.sleep(2.2)  # Wait for ANE Depth/YOLO/SemSeg warmup to full speed!

    schedule = [
        (4.5, 0.0, "STATIC_HOLD_1"),
        (2.5, 0.65, "PAN_RIGHT"),
        (2.5, -0.65, "PAN_LEFT"),
        (4.5, 0.0, "STATIC_HOLD_2"),
    ]
    fps = 12.0
    vw = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (800 + 450 + 350, 450))

    samples = []
    hist_flip = [0.0]
    hist_osc = [0.0]
    hist_yaw = [0.0]
    prev_occ_mask = None
    prev2_occ_mask = None
    key_renders = []
    t_start = time.time()

    try:
        for dur, rx, phase in schedule:
            post_action({"action": "stick", "stick": "right", "x": rx, "y": 0.0, "active": abs(rx) > 0.02})
            seg_t0 = time.time()
            tick = 0
            while (time.time() - seg_t0) < dur:
                tl = time.time()
                if tick % 4 == 0 and abs(rx) > 0.02:
                    post_action({"action": "stick", "stick": "right", "x": rx, "y": 0.0, "active": True})
                fr = get_frame()
                hud = get_json("/api/fsd_hud") or {}
                st = get_json("/api/status") or {}
                if fr is None:
                    time.sleep(0.04)
                    continue
                t_el = time.time() - t_start
                occ = hud.get("occupancyGrid") or {}
                g = unpack_sparse(occ)
                occ_mask = np.isin(g, [2, 3, 5, 6, 7, 8])

                screen_flip = 0.0
                screen_osc = 0.0
                if prev_occ_mask is not None and prev_occ_mask.shape == occ_mask.shape:
                    act = occ_mask | prev_occ_mask
                    ac = int(np.sum(act))
                    if ac > 0:
                        screen_flip = float(np.sum(occ_mask != prev_occ_mask)) / ac * 100.0
                if prev2_occ_mask is not None and prev2_occ_mask.shape == occ_mask.shape:
                    act3 = occ_mask | prev_occ_mask | prev2_occ_mask
                    ac3 = int(np.sum(act3))
                    if ac3 > 0:
                        screen_osc = float(np.sum((prev2_occ_mask == occ_mask) & (prev_occ_mask != occ_mask))) / ac3 * 100.0
                prev2_occ_mask = prev_occ_mask
                prev_occ_mask = occ_mask

                yaw_d = float(occ.get("egoYawDeg") or 0.0)
                arrow_d = float(hud.get("purePursuitArrowDeg") or 0.0)
                w_flip = float(occ.get("worldFlipRate") or 0.0) * 100.0
                w_osc = float(occ.get("worldOscRate") or 0.0) * 100.0
                objs = occ.get("objects") or []
                fsd_obs = (hud.get("fsd") or {}).get("obstacles") or []

                hist_flip.append(screen_flip)
                hist_osc.append(screen_osc)
                hist_yaw.append(yaw_d)
                samples.append({
                    "t": round(t_el, 3),
                    "phase": phase,
                    "screenFlipPct": round(screen_flip, 2),
                    "screenOscPct": round(screen_osc, 2),
                    "worldFlipPct": round(w_flip, 2),
                    "worldOscPct": round(w_osc, 2),
                    "egoYawDeg": round(yaw_d, 2),
                    "arrowDeg": round(arrow_d, 2),
                    "occCells": int(np.sum(occ_mask)),
                    "obbCount": len(objs),
                    "fsdObsCount": len(fsd_obs),
                    "objs": [{k: o.get(k) for k in ("id", "category", "centerLatM", "centerDistM", "lengthM", "widthM")} for o in objs],
                })
                rendered = draw_live_frame(fr, hud, st, phase, t_el, hist_flip, hist_osc, hist_yaw, tag)
                vw.write(rendered)
                if tick == 18:
                    key_renders.append(rendered)
                tick += 1
                dt = time.time() - tl
                if dt < (1.0 / fps):
                    time.sleep((1.0 / fps) - dt)
    finally:
        post_action({"action": "release_all"})
        post_action({"action": "stop_ai"})
        if toggled_live:
            post_action({"action": "toggle_live"})
        vw.release()

    if key_renders:
        cv2.imwrite(str(strip_path), np.vstack([cv2.resize(k, (1120, 315)) for k in key_renders[:4]]), [cv2.IMWRITE_JPEG_QUALITY, 90])

    def summarize(subset):
        if not subset:
            return {}
        yaws = [s["egoYawDeg"] for s in subset]
        arrows = [s["arrowDeg"] for s in subset]
        # OBB per-ID center & size jitter
        by_id = {}
        for s in subset:
            for o in s["objs"]:
                by_id.setdefault(o["id"], []).append((o["centerLatM"], o["centerDistM"], o["lengthM"], o["widthM"]))
        pos_stds, sz_stds = [], []
        for vals in by_id.values():
            if len(vals) >= 4:
                pos_stds.append(math.hypot(float(np.std([v[0] for v in vals])), float(np.std([v[1] for v in vals]))))
                sz_stds.append(0.5 * (float(np.std([v[2] for v in vals])) + float(np.std([v[3] for v in vals]))))
        return {
            "frames": len(subset),
            "avgScreenFlipPct": round(float(np.mean([s["screenFlipPct"] for s in subset])), 2),
            "avgScreenOscPct": round(float(np.mean([s["screenOscPct"] for s in subset])), 2),
            "avgWorldFlipPct": round(float(np.mean([s["worldFlipPct"] for s in subset])), 2),
            "avgWorldOscPct": round(float(np.mean([s["worldOscPct"] for s in subset])), 2),
            "egoYawStdDeg": round(float(np.std(yaws)), 2),
            "egoYawSpanDeg": round(float(max(yaws) - min(yaws)), 2),
            "arrowStdDeg": round(float(np.std(arrows)), 2),
            "obbPosJitterCm": round(float(np.mean(pos_stds)) * 100.0, 1) if pos_stds else 0.0,
            "obbSizeJitterCm": round(float(np.mean(sz_stds)) * 100.0, 1) if sz_stds else 0.0,
            "avgFsdObsCount": round(float(np.mean([s["fsdObsCount"] for s in subset])), 1),
            "avgObbCount": round(float(np.mean([s["obbCount"] for s in subset])), 1),
        }

    static_sub = [s for s in samples if "STATIC" in s["phase"]]
    pan_sub = [s for s in samples if "PAN" in s["phase"]]
    report = {
        "tag": tag,
        "video": str(mp4_path),
        "strip": str(strip_path),
        "totalFrames": len(samples),
        "static": summarize(static_sub),
        "panning": summarize(pan_sub),
        "overall": summarize(samples),
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== LIVE BEV JITTER REPORT [{tag}] ({len(samples)} frames) ===")
    print("  STATIC :", json.dumps(report["static"]))
    print("  PANNING:", json.dumps(report["panning"]))
    print("  OVERALL:", json.dumps(report["overall"]))
    print(f"  Video: {mp4_path} | Strip: {strip_path}")


if __name__ == "__main__":
    main()
