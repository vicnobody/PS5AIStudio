#!/usr/bin/env python3
"""
獨立非侵入式 PS5 實機試跑與錄影控制器 (Zero Modification to PS5AIStudio!)
- 透過 http://127.0.0.1:8766/api/frame_hd.jpg 擷取即時畫面
- 使用抗掉幀 8 幀 RemotePlayDrivingNet (Feature Ring Buffer, ~5ms/frame) 輸出平滑 Action Chunk
- 自動偵測左下角小地圖紫色/黃色導航線轉成高層口令 cmd ∈ {LEFT, STRAIGHT, RIGHT, FREE}
- 透過 POST http://127.0.0.1:8766/api/action (set_stick / press r2 / press l2 / release_all) 控制 PS5
- 內建 Sigma-Delta 脈寬調變油門/煞車 + 2.5s 靜止卡牆自動倒車脫困保險絲
- 同步錄製 960x540 含即時 AI 儀表板覆蓋層的 H.264 MP4 影片供驗收！
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request
import cv2
import numpy as np
import torch

from model import RemotePlayDrivingNet, NUM_CHUNK_STEPS
from eval_and_render import (
    StreamingRingBufferDriver,
    EnsembleDrivingNet,
    load_single_model,
    CMD_NAMES,
    CMD_COLORS,
)

BASE_URL = "http://127.0.0.1:8766"
PROOF_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"


def post_action(payload: dict, timeout: float = 0.35):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/api/action",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def get_status(timeout: float = 1.0) -> dict:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/api/status", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}


def get_frame_bgr(hd: bool = True, timeout: float = 0.5):
    url = f"{BASE_URL}/api/frame_hd.jpg" if hd else f"{BASE_URL}/api/frame.jpg"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            if r.status != 200:
                return None
            raw = r.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def detect_minimap_nav_cmd(bgr: np.ndarray) -> int:
    """
    從左下角小地圖偵測紫色(自訂標記)或黃色(任務導航)路線相對於車頭中心的水平偏移，
    自動輸出 cmd: 0=LEFT, 1=STRAIGHT, 2=RIGHT, 3=FREE (找不到導航線時回傳 FREE)。
    """
    h, w = bgr.shape[:2]
    # GTA 左下小地圖大概區域: y in [0.76..0.95], x in [0.02..0.19]
    roi = bgr[int(h * 0.76):int(h * 0.95), int(w * 0.02):int(w * 0.19)]
    if roi.size == 0:
        return 3
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # GTA 6 自訂導航線為高亮度青綠色 (H: 72..104, S>=110, V>=145)，同步支援紫色與黃色任務線
    m_cyan = cv2.inRange(hsv, (72, 110, 145), (104, 255, 255))
    m_purple = cv2.inRange(hsv, (125, 95, 95), (162, 255, 255))
    m_yellow = cv2.inRange(hsv, (18, 130, 130), (34, 255, 255))
    mask = cv2.bitwise_or(m_cyan, cv2.bitwise_or(m_purple, m_yellow))
    # 只看小地圖中上方(前方導航路徑)
    mh, mw = mask.shape
    upper = mask[int(mh * 0.05): int(mh * 0.72), int(mw * 0.05): int(mw * 0.95)]
    ys, xs = np.where(upper > 0)
    if len(xs) < 14:
        return 1  # 無導航線時以 STRAIGHT 道路維持分支巡航
    rel_x = (float(np.mean(xs)) / max(1.0, float(upper.shape[1]))) - 0.5
    if rel_x < -0.10:
        return 0  # LEFT
    if rel_x > 0.10:
        return 2  # RIGHT
    return 1      # STRAIGHT


def draw_live_hud(
    bgr: np.ndarray,
    steer: float,
    throttle: float,
    brake: float,
    chunk: np.ndarray,
    cmd_id: int,
    r2_on: bool,
    l2_on: bool,
    is_dup: bool,
    unstuck_mode: bool,
    infer_ms: float,
    loop_fps: float,
    t_elapsed: float,
):
    frame = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(frame, (0, 0), (960, 42), (12, 15, 22), -1)
    status_txt = f"E2E RemotePlay 8F Pilot | t={t_elapsed:4.1f}s | {loop_fps:4.1f} FPS | Infer {infer_ms:4.1f}ms"
    cv2.putText(frame, status_txt, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (238, 244, 252), 1, cv2.LINE_AA)

    ccol = CMD_COLORS[cmd_id]
    cv2.rectangle(frame, (640, 8), (775, 34), (28, 32, 44), -1)
    cv2.rectangle(frame, (640, 8), (775, 34), ccol, 1)
    cv2.putText(frame, f"CMD:{CMD_NAMES[cmd_id]}", (648, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, ccol, 1, cv2.LINE_AA)

    if unstuck_mode:
        cv2.rectangle(frame, (785, 8), (948, 34), (20, 40, 220), -1)
        cv2.putText(frame, "UNSTUCK REV", (796, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    elif is_dup:
        cv2.rectangle(frame, (785, 8), (948, 34), (30, 120, 220), -1)
        cv2.putText(frame, "DUP FRAME OK", (796, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.rectangle(frame, (785, 8), (948, 34), (24, 110, 56), -1)
        cv2.putText(frame, "LIVE CONTROL", (796, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 255, 240), 1, cv2.LINE_AA)

    # 右下角半透明儀表板（避開左下小地圖！）
    ov = frame.copy()
    cv2.rectangle(ov, (340, 424), (950, 532), (10, 14, 20), -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)

    # 未來 0.5s 軌跡弧線
    cx_arc, cy_arc = 410, 518
    cv2.line(frame, (cx_arc, 440), (cx_arc, 520), (70, 75, 85), 1)
    pts = [(cx_arc, cy_arc)]
    x_c = float(cx_arc)
    for k in range(NUM_CHUNK_STEPS):
        x_c += float(chunk[k, 0]) * 12.0
        y_c = cy_arc - (k + 1) * 9.0
        pts.append((int(np.clip(x_c, 350, 470)), int(y_c)))
    for i in range(len(pts) - 1):
        cv2.line(frame, pts[i], pts[i + 1], (255, 215, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "0.5s Plan", (374, 438), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 80), 1, cv2.LINE_AA)

    # 方向盤條
    scx = 640
    hw = 145
    cv2.putText(frame, f"STEER: {steer:+.2f}", (568, 452), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 225, 80), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (scx - hw, 464), (scx + hw, 488), (36, 42, 50), -1)
    cv2.line(frame, (scx, 460), (scx, 492), (200, 200, 200), 1)
    sx = int(scx + np.clip(steer, -1.0, 1.0) * (hw - 4))
    cv2.rectangle(frame, (min(scx, sx), 467), (max(scx, sx), 485), (255, 205, 45), -1)
    cv2.putText(frame, f"R2:{throttle:.2f} ({'ON' if r2_on else 'off'})   L2:{brake:.2f} ({'ON' if l2_on else 'off'})",
                (498, 516), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 230, 240), 1, cv2.LINE_AA)

    # 油門/煞車條
    for bx, val, col, lbl in [(825, throttle, (60, 225, 95), "R2"), (885, brake, (60, 80, 245), "L2")]:
        cv2.rectangle(frame, (bx, 442), (bx + 36, 514), (36, 42, 50), -1)
        bh = int(np.clip(val, 0.0, 1.0) * 70)
        if bh > 0:
            cv2.rectangle(frame, (bx + 3, 514 - bh), (bx + 33, 514), col, -1)
        cv2.putText(frame, lbl, (bx + 8, 528), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=[])
    parser.add_argument("--duration", type=int, default=45, help="試跑錄影秒數")
    parser.add_argument("--target-fps", type=float, default=20.0)
    parser.add_argument("--tag", type=str, default="live_e2e_8f_run1")
    parser.add_argument("--dry-run", action="store_true", help="只推論錄影不送按鍵")
    parser.add_argument("--force-cmd", type=int, default=-1, help="-1=自動讀小地圖, 3=強制FREE")
    parser.add_argument("--steer-gain", type=float, default=1.65, help="Ep2 保守幅度增益校準")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models, hist_offsets = [], np.array([-24, -18, -12, -9, -6, -4, -2, 0], dtype=np.int32)
    for p in args.ckpts:
        m, ck = load_single_model(p, device)
        models.append(m)
        if "hist_offsets" in ck:
            hist_offsets = np.array(ck["hist_offsets"], dtype=np.int32)
    if len(models) > 1:
        w = args.weights if len(args.weights) == len(models) else [1.0] * len(models)
        model = EnsembleDrivingNet(models, w).to(device)
    else:
        model = models[0]
    model.eval()
    driver = StreamingRingBufferDriver(model, device, hist_offsets)

    st = get_status()
    print(f"[live_pilot] Connected={st.get('connected')} aiRunning={st.get('aiRunning')} videoFPS={st.get('videoFPS')}", flush=True)
    if not st.get("connected", False):
        print("[live_pilot] PS5 not connected, sending connect action...", flush=True)
        post_action({"action": "connect"})
        time.sleep(3.5)

    # 先停止既有 Swift AI 並確保全鬆手，絕不搶手把
    if not args.dry_run:
        post_action({"action": "stop_ai"})
        post_action({"action": "release_all"})
        time.sleep(0.2)

    proof_mp4 = os.path.join(PROOF_DIR, f"{args.tag}.mp4")
    art_mp4 = os.path.join(ARTIFACT_DIR, f"{args.tag}.mp4")
    art_strip = os.path.join(ARTIFACT_DIR, f"{args.tag}_strip.jpg")

    writer = cv2.VideoWriter(proof_mp4, cv2.VideoWriter_fourcc(*"avc1"), args.target_fps, (960, 540))
    dt_target = 1.0 / args.target_fps
    t_start = time.time()

    # Sigma-Delta 脈寬調變累加器
    r2_acc = 0.0
    l2_acc = 0.0
    prev_r2 = False
    prev_l2 = False

    # 卡牆靜止偵測（看畫面中上方道路區像素變化）
    prev_road_gray = None
    last_motion = 0.0
    low_motion_sec = 0.0
    unstuck_until = 0.0
    unstuck_dir = 1.0

    recorded_frames = []
    stats = {"frames": 0, "dup_frames": 0, "unstuck_events": 0, "infer_ms": [], "steers": [], "throttles": [], "brakes": []}

    try:
        while True:
            loop_t0 = time.time()
            elapsed = loop_t0 - t_start
            if elapsed >= args.duration:
                break

            bgr = get_frame_bgr(hd=True)
            if bgr is None:
                time.sleep(0.05)
                continue

            # 轉成模型輸入 144x256 RGB
            rgb_small = cv2.cvtColor(cv2.resize(bgr, (256, 144), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            cmd_id = args.force_cmd if args.force_cmd >= 0 else detect_minimap_nav_cmd(bgr)

            steer, thr, brk, chunk, brk_prob, is_dup, infer_ms = driver.step(rgb_small, cmd_id, use_ensembling=True)

            # 卡死與移動速度估算（只看上半道路區域；重複幀時沿用 last_motion，絕不誤當高速！）
            road_gray = cv2.cvtColor(rgb_small[24:92, 32:224], cv2.COLOR_RGB2GRAY).astype(np.float32)
            if prev_road_gray is not None and not is_dup:
                m_now = float(np.mean(np.abs(road_gray - prev_road_gray)))
                last_motion = 0.55 * last_motion + 0.45 * m_now
            prev_road_gray = road_gray
            motion = last_motion

            now = time.time()
            if now >= unstuck_until:
                if motion < 2.2:
                    low_motion_sec += dt_target
                else:
                    low_motion_sec = max(0.0, low_motion_sec - dt_target * 2.0)
                if low_motion_sec >= 2.8:
                    unstuck_until = now + 1.35
                    unstuck_dir = -1.0 if steer >= 0 else 1.0
                    low_motion_sec = 0.0
                    stats["unstuck_events"] += 1
                    print(f"[live_pilot] t={elapsed:.1f}s Triggered UNSTUCK reverse (dir={unstuck_dir:+.0f})", flush=True)

            in_unstuck = now < unstuck_until
            if in_unstuck:
                out_steer = 0.85 * unstuck_dir
                r2_on = False
                l2_on = True  # GTA 倒車 = L2
            else:
                out_steer = float(np.clip(steer * args.steer_gain, -1.0, 1.0))
                # Launch Assist (破除端到端經典 Inertia Lock 靜止死鎖):
                # 靜止/極低速 (motion < 4.0) 時絕不按 L2，自動給油門起步直到出現真實行駛光流！
                if motion < 4.0:
                    l2_on = False
                    l2_acc = 0.0
                    r2_on = True
                    r2_acc = 0.0
                else:
                    want_brake = (brk > 0.48 and brk > thr + 0.12) or (brk_prob > 0.80 and brk > 0.40)
                    if want_brake:
                        l2_acc += min(1.0, max(brk, brk_prob))
                        l2_on = l2_acc >= 0.60
                        if l2_on:
                            l2_acc -= 1.0
                        r2_on = False
                        r2_acc = 0.0
                    else:
                        l2_on = False
                        l2_acc = 0.0
                        eff_thr = float(np.clip(thr * 1.35, 0.55 if thr > 0.20 else 0.0, 1.0))
                        r2_acc += eff_thr
                        r2_on = r2_acc >= 0.55
                        if r2_on:
                            r2_acc -= 1.0

            if not args.dry_run:
                post_action({"action": "set_stick", "stick": "l", "x": round(out_steer, 3), "y": 0.0, "active": True})
                if r2_on:
                    post_action({"action": "press", "key": "r2", "duration": 0.16})
                elif prev_r2:
                    post_action({"action": "release", "key": "r2"})
                if l2_on:
                    post_action({"action": "press", "key": "l2", "duration": 0.16})
                elif prev_l2:
                    post_action({"action": "release", "key": "l2"})
                prev_r2, prev_l2 = r2_on, l2_on

            loop_fps = 1.0 / max(1e-3, time.time() - loop_t0)
            hud = draw_live_hud(
                bgr, out_steer, thr, brk, chunk, cmd_id,
                r2_on, l2_on, is_dup, in_unstuck, infer_ms, min(args.target_fps, loop_fps), elapsed,
            )
            writer.write(hud)
            stats["frames"] += 1
            if is_dup:
                stats["dup_frames"] += 1
            stats["infer_ms"].append(infer_ms)
            stats["steers"].append(out_steer)
            stats["throttles"].append(thr)
            stats["brakes"].append(brk)

            if len(recorded_frames) < 4 and elapsed >= (len(recorded_frames) + 1) * (args.duration / 5.0):
                recorded_frames.append(cv2.resize(hud, (640, 360), interpolation=cv2.INTER_AREA))

            sleep_left = dt_target - (time.time() - loop_t0)
            if sleep_left > 0.002:
                time.sleep(sleep_left)
    finally:
        if not args.dry_run:
            post_action({"action": "release_all"})
        writer.release()

    # 原生 macOS avc1 H.264 已直接寫入 proof_mp4，複製至 Artifact 目錄
    if stats["frames"] > 10 and os.path.exists(proof_mp4):
        subprocess.run(["cp", proof_mp4, art_mp4], check=True)
        if len(recorded_frames) == 4:
            grid = np.vstack([
                np.hstack([recorded_frames[0], recorded_frames[1]]),
                np.hstack([recorded_frames[2], recorded_frames[3]]),
            ])
            cv2.imwrite(art_strip, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    summary = {
        "frames": stats["frames"],
        "dup_frames": stats["dup_frames"],
        "dup_ratio_pct": round(100.0 * stats["dup_frames"] / max(1, stats["frames"]), 1),
        "unstuck_events": stats["unstuck_events"],
        "mean_infer_ms": round(float(np.mean(stats["infer_ms"])) if stats["infer_ms"] else 0.0, 2),
        "proof_mp4": proof_mp4,
        "artifact_strip": art_strip,
    }
    print(f"[live_pilot] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
