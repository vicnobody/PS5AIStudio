#!/usr/bin/env python3
"""
Records a clean, raw-frame (no HUD overlay!) BEV Stress Test Corpus directly from live PS5
+ curates 3 complementary daylight/water raw videos from local datasets into `datasets/bev_stress_corpus/`.

Live scenarios recorded (~40s total, safe manual stick scripts, `release_all` guaranteed in finally):
  1. stress_01_spin360_inplace.mp4   : On-foot stationary pure (R) slow 360° loop-closure spin (~12s)
  2. stress_02_walk_open_and_block.mp4: On-foot walk across open lot -> walk into van/obstacle -> strafe clear (~13s)
  3. stress_03_drive_night_road.mp4  : Board van, double-tap R3, drive forward out onto road (~12s)

Offline curated scenarios added to the same corpus:
  4. stress_04_daylight_walk_cars.mp4 : Daylight on-foot grass -> parked SUVs & red van -> board
  5. stress_05_daylight_drive_city.mp4: Daylight pure-raw city driving with turns, buildings & traffic
  6. stress_06_real_harbor_water.mp4  : Real harbor/bay water frames (proves true water recall, not blind veto!)
"""
import json
import sys
import time
import urllib.request
from pathlib import Path
import cv2
import numpy as np

API = "http://127.0.0.1:8766"
ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
CORPUS_DIR = ROOT / "datasets/bev_stress_corpus"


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


def get_frame():
    try:
        with urllib.request.urlopen(f"{API}/api/frame_hd.jpg", timeout=1.5) as r:
            buf = np.frombuffer(r.read(), dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def get_status():
    try:
        with urllib.request.urlopen(f"{API}/api/status", timeout=1.0) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}


def record_segment(name: str, schedule: list, fps: float = 10.0, is_driving: bool = False):
    """
    schedule: list of (duration_sec, cmd_dict) where cmd_dict has lx, ly, rx, ry, r2, l2.
    Records clean 960x540 raw MP4 + frame-synchronized telemetry JSON.
    """
    mp4_path = CORPUS_DIR / f"{name}.mp4"
    meta_path = CORPUS_DIR / f"{name}.json"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
    frames_meta = []
    t_start = time.time()
    idx = 0

    for seg_dur, cmd in schedule:
        lx = float(cmd.get("lx", 0.0))
        ly = float(cmd.get("ly", 0.0))
        rx = float(cmd.get("rx", 0.0))
        ry = float(cmd.get("ry", 0.0))
        r2 = float(cmd.get("r2", 0.0))
        l2 = float(cmd.get("l2", 0.0))

        # Apply manual controls
        post_action({"action": "stick", "stick": "left", "x": lx, "y": ly, "active": (abs(lx) > 0.02 or abs(ly) > 0.02)})
        post_action({"action": "stick", "stick": "right", "x": rx, "y": ry, "active": (abs(rx) > 0.02 or abs(ry) > 0.02)})
        if r2 > 0.05:
            post_action({"action": "press", "key": "r2", "duration": seg_dur})
        if l2 > 0.05:
            post_action({"action": "press", "key": "l2", "duration": seg_dur})

        seg_t0 = time.time()
        while (time.time() - seg_t0) < seg_dur:
            t_loop = time.time()
            # Refresh stick periodically so Chiaki hold stays active smoothly
            if idx % 5 == 0:
                if abs(lx) > 0.02 or abs(ly) > 0.02:
                    post_action({"action": "stick", "stick": "left", "x": lx, "y": ly, "active": True})
                if abs(rx) > 0.02 or abs(ry) > 0.02:
                    post_action({"action": "stick", "stick": "right", "x": rx, "y": ry, "active": True})
            fr = get_frame()
            if fr is not None:
                fr = cv2.resize(fr, (960, 540))
                writer.write(fr)
                frames_meta.append({
                    "frame": idx,
                    "ts": round(time.time() - t_start, 3),
                    "lx": lx, "ly": ly, "rx": rx, "ry": ry, "r2": r2, "l2": l2,
                    "isDriving": is_driving,
                    "phase": cmd.get("phase", ""),
                })
                idx += 1
            dt = time.time() - t_loop
            if dt < (1.0 / fps):
                time.sleep((1.0 / fps) - dt)

    post_action({"action": "release_all"})
    writer.release()
    meta_path.write_text(json.dumps({
        "name": name,
        "video": str(mp4_path),
        "fps": fps,
        "isDriving": is_driving,
        "expectWater": False,
        "frameCount": idx,
        "frames": frames_meta,
    }, indent=2), encoding="utf-8")
    print(f"✅ Recorded {name}: {idx} frames ({idx/fps:.1f}s) -> {mp4_path}")


def curate_offline_clip(name: str, src_path: Path, start_sec: float, dur_sec: float, out_fps: float, is_driving: bool, expect_water: bool, crop_left_960: bool = False, crop_raw_bev_clip: bool = False):
    if not src_path.exists():
        print(f"⚠️ Missing offline source: {src_path}")
        return
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        print(f"⚠️ Cannot open: {src_path}")
        return
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    start_f = int(start_sec * src_fps)
    end_f = int((start_sec + dur_sec) * src_fps)
    stride = max(1, int(round(src_fps / out_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    mp4_path = CORPUS_DIR / f"{name}.mp4"
    meta_path = CORPUS_DIR / f"{name}.json"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (960, 540))
    frames_meta = []
    cur = start_f
    saved = 0
    while cur < end_f:
        ok, fr = cap.read()
        if not ok:
            break
        if (cur - start_f) % stride == 0:
            if crop_left_960 and fr.shape[1] >= 1200:
                fr = fr[:512, :960]
            elif crop_raw_bev_clip and fr.shape[1] == 1280 and fr.shape[0] == 760:
                # bev10m3m_clips have left 760x428 or top-left raw camera — inspect left half safely
                fr = fr[44:472, 16:776]
            fr = cv2.resize(fr, (960, 540))
            writer.write(fr)
            frames_meta.append({
                "frame": saved,
                "ts": round(saved / out_fps, 3),
                "lx": 0.0,
                "ly": 0.0 if is_driving else -0.7,
                "rx": 0.0, "ry": 0.0,
                "r2": 0.55 if is_driving else 0.0,
                "l2": 0.0,
                "isDriving": is_driving,
                "phase": "curated_raw",
            })
            saved += 1
        cur += 1
    cap.release()
    writer.release()
    meta_path.write_text(json.dumps({
        "name": name,
        "video": str(mp4_path),
        "fps": out_fps,
        "isDriving": is_driving,
        "expectWater": expect_water,
        "frameCount": saved,
        "frames": frames_meta,
    }, indent=2), encoding="utf-8")
    print(f"✅ Curated {name}: {saved} frames ({saved/out_fps:.1f}s) -> {mp4_path}")


def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    # Ensure AI is stopped and controls are neutral
    post_action({"action": "stop_ai"})
    post_action({"action": "release_all"})
    time.sleep(0.5)

    try:
        # 0. Exit vehicle (triangle) so Jason stands on-foot next to the red van in the parking lot!
        print("Step 0: Exiting vehicle to stand on-foot...")
        post_action({"action": "press", "key": "triangle", "duration": 0.20})
        time.sleep(2.4)

        # 1. Stress Test 01: Stationary Pure (R) Slow 360° Loop-Closure Spin (~12s)
        #    GTA 6 calibrated right-stick yaw rate: RX=0.85 -> ~35.3°/s => 10.2s = full 360°!
        print("Step 1: Recording stress_01_spin360_inplace...")
        record_segment("stress_01_spin360_inplace", [
            (1.0, {"phase": "hold_start"}),
            (10.2, {"rx": 0.85, "phase": "spin_360"}),
            (1.2, {"phase": "hold_end"}),
        ], fps=10.0, is_driving=False)

        # 2. Stress Test 02: Walk open lot -> turn toward van/obstacle & push into block -> strafe/walk away (~13s)
        print("Step 2: Recording stress_02_walk_open_and_block...")
        record_segment("stress_02_walk_open_and_block", [
            (3.5, {"ly": -0.85, "phase": "walk_open_1"}),
            (1.8, {"rx": 0.85, "phase": "turn_around"}),
            (3.8, {"ly": -0.85, "phase": "walk_approach_obstacle"}),
            (1.5, {"lx": -0.85, "ly": -0.45, "phase": "strafe_clear"}),
            (2.2, {"ly": -0.85, "phase": "walk_open_2"}),
        ], fps=10.0, is_driving=False)

        # 3. Stress Test 03: Board vehicle (or walk/drive), double-tap R3, drive forward onto road (~12s)
        print("Step 3: Recording stress_03_drive_night_road...")
        post_action({"action": "press", "key": "triangle", "duration": 0.20})
        time.sleep(2.4)
        post_action({"action": "double_tap_r3"})
        time.sleep(0.5)
        record_segment("stress_03_drive_night_road", [
            (1.0, {"phase": "idle_in_car"}),
            (4.5, {"r2": 0.65, "lx": -0.25, "phase": "drive_turn_out"}),
            (4.5, {"r2": 0.70, "lx": 0.10, "phase": "drive_straight"}),
            (1.5, {"l2": 0.80, "phase": "brake_stop"}),
        ], fps=10.0, is_driving=True)
    finally:
        post_action({"action": "release_all"})

    # 4. Curate 3 complementary daylight & true-water raw clips for full coverage!
    print("Step 4: Curating offline daylight & harbor-water scenarios...")
    curate_offline_clip(
        "stress_04_daylight_walk_cars",
        ROOT / "logs/tuning_proofs/walk_360_bev_debug_proof.mp4",
        start_sec=0.0, dur_sec=21.0, out_fps=10.0, is_driving=False, expect_water=False, crop_left_960=True
    )
    curate_offline_clip(
        "stress_05_daylight_drive_city",
        ROOT / "datasets/20261218_080218_開車示範_0802/frames.mp4",
        start_sec=10.0, dur_sec=16.0, out_fps=10.0, is_driving=True, expect_water=False
    )
    curate_offline_clip(
        "stress_06_real_harbor_water",
        ROOT / "logs/tuning_proofs/bev10m3m_clips/clip_09_real_harbor_water.mp4",
        start_sec=0.0, dur_sec=6.5, out_fps=6.0, is_driving=False, expect_water=True, crop_raw_bev_clip=True
    )
    print("=== BEV GOLDEN STRESS CORPUS READY ===")


if __name__ == "__main__":
    main()
