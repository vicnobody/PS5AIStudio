#!/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/policy_studio/.venv/bin/python
"""
3-Way Multi-Modal Video Proof Verifier (YOLO11n + Optical Flow + VLM) for PS5 AI Studio.

Python binary:
  /Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/policy_studio/.venv/bin/python

Usage:
  verify_proof_video.py <mp4_path> --level <LEVEL> [--goal <GOAL>] [--criteria <CRITERIA>]
                        [--endpoint http://127.0.0.1:8787] [--skip-vlm]

Outputs a single clean JSON object to stdout and writes an annotated visual evidence strip
to `<mp4_dir>/<mp4_stem>_verified.jpg`.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Keep Ultralytics config writable and quiet before importing it
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
YOLO_WEIGHTS = PROJECT_ROOT / "yolo11n.pt"

VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck
PERSON_CLASS_ID = 0
CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "moto",
    5: "bus",
    7: "truck",
}

LEVEL_META: Dict[str, Tuple[str, str]] = {
    "L0a": (
        "[L0a] 僅用左搖桿 L 往前走 5 步，驗證基本位移無卡頓（目標 < 3.5s）。",
        "4 格畫面背景與地面必須明顯往前推進，主角在步行前進且未原地卡死。",
    ),
    "L0b": (
        "[L0b] 僅用左搖桿 L 往前走 10 步並微調避開側邊障礙（目標 < 6.0s）。",
        "4 格畫面主角持續往前行走一段距離，背景明顯移動且未卡牆。",
    ),
    "L1a": (
        "[L1a] 僅用右搖桿 R 水平慢速掃描，把畫面中一輛車對準中央（目標 < 6.0s）。",
        "結尾(右下)畫面中必須清楚出現至少一輛可搭乘的汽車／休旅車／貨車在畫面中央附近。",
    ),
    "L1b": (
        "[L1b] 用 L+R 雙搖桿鎖定目標車輛並走近停在車門旁（目標 < 10.0s）。",
        "結尾(右下)畫面主角必須已經走到一輛車的旁邊近距離位置。",
    ),
    "L2a": (
        "[L2a] 走到車旁按 △ 並真的坐進駕駛座（視覺裁判須確認主角已在車內）。",
        "結尾(右下)畫面主角必須已經坐在車內駕駛視角，畫面中不可再看到主角站在車外！",
    ),
    "L2b": (
        "[L2b] 坐進車內後穩定保持 3 秒不誤跳車、安全閘維持載具放行。",
        "4 格畫面全程維持在車內駕駛視角，結尾主角仍在車內沒有下車。",
    ),
    "L3a": (
        "[L3a] 在車內輕踩 R2 油門平順直線前進 3 秒，背景明顯流動。",
        "結尾主角在車內且 4 格道路背景有明顯向前行駛移動，不是停在原地或站在車外。",
    ),
    "L3b": (
        "[L3b] 車內無碰撞平順駕駛 5 秒，遇前車自動 L2 減速（禁 R1 開槍）。",
        "主角在車內持續向前駕駛 5 秒，道路背景大幅前進且未撞車或下車。",
    ),
    "L4": (
        "[L4] 依小地圖綠／青色 GPS 導航線穩定行駛 8 秒。",
        "主角在車內依導航線持續行駛，背景明顯前進且未下車。",
    ),
    "L4_60s": (
        "[L4_60s] 無碰撞連續駕駛超過 60 秒，維持追尾視角且道路持續前進。",
        "全程在車內追尾視角穩定行駛超過 60 秒，道路背景持續大幅前進且未下車或卡死。",
    ),
    "L5": (
        "[L5] 步行衝刺（L3）＋繞障翻越（□）連續前進 10 秒。",
        "主角步行奔跑前進，4 格背景明顯大幅移動且未卡死在牆邊。",
    ),
}


def _load_yolo_model():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from ultralytics import YOLO
        return YOLO(str(YOLO_WEIGHTS))


def _sample_video_and_flow(video_path: Path) -> Tuple[float, List[Tuple[float, float]], List[Tuple[float, np.ndarray]], List[Tuple[float, np.ndarray]]]:
    """
    Returns:
      duration_sec,
      flow_series: list of (timestamp_sec, norm_flow_mag) sampled at ~2 Hz,
      vlm_keyframes: 4 BGR frames at (5%, 35%, 68%, 95%),
      eval_keyframes: 4 BGR frames (<=30s) or 6 BGR frames (>30s).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Determine duration by probing last frame if needed
        if total_frames > 1:
            duration_sec = total_frames / fps
        else:
            duration_sec = 0.0

        # Sample at ~2 Hz across the video for dense optical flow
        sample_step = max(1, int(round(fps * 0.5)))
        flow_series: List[Tuple[float, float]] = []
        prev_gray: Optional[np.ndarray] = None
        frame_idx = 0
        last_ts = 0.0

        # Also track exact indices for keyframes if total_frames is unknown
        stored_frames: List[Tuple[float, np.ndarray]] = []
        store_all = total_frames <= 1

        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            ts = frame_idx / fps
            last_ts = ts
            if store_all:
                stored_frames.append((ts, bgr))
            if frame_idx % sample_step == 0:
                small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None,
                        pyr_scale=0.5, levels=2, winsize=11,
                        iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
                    )
                    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                    # Normalized by frame width (160px)
                    norm_mag = float(np.mean(mag) / 160.0)
                    flow_series.append((ts, norm_mag))
                prev_gray = gray
            frame_idx += 1

        if frame_idx == 0:
            raise RuntimeError(f"No readable frames in video: {video_path}")

        actual_total = frame_idx
        duration_sec = max(duration_sec, last_ts, actual_total / fps)

        vlm_fracs = (0.05, 0.35, 0.68, 0.95)
        eval_fracs = (0.05, 0.23, 0.41, 0.59, 0.77, 0.95) if duration_sec > 30.0 else vlm_fracs

        def _extract_by_fracs(fracs: Tuple[float, ...]) -> List[Tuple[float, np.ndarray]]:
            out: List[Tuple[float, np.ndarray]] = []
            if store_all and stored_frames:
                n = len(stored_frames)
                for f in fracs:
                    idx = max(0, min(n - 1, int(round((n - 1) * f))))
                    out.append(stored_frames[idx])
                return out

            for f in fracs:
                idx = max(0, min(actual_total - 1, int(round((actual_total - 1) * f))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    out.append((idx / fps, bgr))
            while out and len(out) < len(fracs):
                out.append(out[-1])
            return out

        vlm_keyframes = _extract_by_fracs(vlm_fracs)
        eval_keyframes = _extract_by_fracs(eval_fracs)
        return duration_sec, flow_series, vlm_keyframes, eval_keyframes
    finally:
        cap.release()


def _summarize_flow(duration_sec: float, flow_series: List[Tuple[float, float]]) -> Dict[str, Any]:
    if not flow_series:
        return {
            "avg_flow": 0.0,
            "moving_ratio": 0.0,
            "stall_max_sec": round(duration_sec, 2),
            "impact_spikes": 0,
            "samples": 0,
        }

    mags = [m for _, m in flow_series]
    avg_flow = float(np.mean(mags))
    moving_thresh = 0.0055
    stall_thresh = 0.0038
    moving_ratio = float(sum(1 for m in mags if m >= moving_thresh) / len(mags))

    # Max continuous stall duration
    stall_max = 0.0
    cur_stall_start: Optional[float] = None
    prev_ts = flow_series[0][0]
    for ts, m in flow_series:
        if m < stall_thresh:
            if cur_stall_start is None:
                cur_stall_start = prev_ts
            stall_max = max(stall_max, ts - cur_stall_start)
        else:
            cur_stall_start = None
        prev_ts = ts

    # Collision / impact spikes: abrupt drop from fast motion (>= 0.024) to near-stop (< 0.0045)
    impact_spikes = 0
    for i in range(1, len(mags)):
        if mags[i - 1] >= 0.024 and mags[i] < 0.0045:
            impact_spikes += 1

    return {
        "avg_flow": round(avg_flow, 4),
        "moving_ratio": round(moving_ratio, 3),
        "stall_max_sec": round(stall_max, 2),
        "impact_spikes": impact_spikes,
        "samples": len(mags),
    }


def _flow_at_ts(flow_series: List[Tuple[float, float]], ts: float) -> float:
    if not flow_series:
        return 0.0
    best = min(flow_series, key=lambda kv: abs(kv[0] - ts))
    return best[1]


def _box_overlap_ratio(inner: Tuple[float, float, float, float], outer: Tuple[float, float, float, float]) -> float:
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    inter_x1 = max(ix1, ox1)
    inter_y1 = max(iy1, oy1)
    inter_x2 = min(ix2, ox2)
    inter_y2 = min(iy2, oy2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    inner_area = max(1e-6, (ix2 - ix1) * (iy2 - iy1))
    return inter_area / inner_area


def _run_yolo_on_keyframes(model, keyframes: List[Tuple[float, np.ndarray]]) -> List[Dict[str, Any]]:
    results_out: List[Dict[str, Any]] = []
    for ts, bgr in keyframes:
        h_img, w_img = bgr.shape[:2]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            preds = model.predict(bgr, conf=0.25, imgsz=640, verbose=False)

        dets: List[Dict[str, Any]] = []
        if preds and preds[0].boxes is not None:
            boxes = preds[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
                if cls_id not in VEHICLE_CLASS_IDS and cls_id != PERSON_CLASS_ID:
                    continue
                nx1, ny1 = float(x1 / w_img), float(y1 / h_img)
                nx2, ny2 = float(x2 / w_img), float(y2 / h_img)
                nw, nh = nx2 - nx1, ny2 - ny1
                cx, cy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
                dets.append({
                    "cls": int(cls_id),
                    "name": CLASS_NAMES.get(int(cls_id), str(cls_id)),
                    "conf": round(float(conf), 3),
                    "box": [nx1, ny1, nx2, ny2],
                    "w": round(nw, 3),
                    "h": round(nh, 3),
                    "cx": round(cx, 3),
                    "cy": round(cy, 3),
                })

        vehicles = [d for d in dets if d["cls"] in VEHICLE_CLASS_IDS and d["conf"] >= 0.32]
        persons = [d for d in dets if d["cls"] == PERSON_CLASS_ID and d["conf"] >= 0.35]

        # Best ego/target vehicle (prefer largest wide vehicle in lower 65% of frame)
        best_veh = max(vehicles, key=lambda d: d["w"] * d["h"], default=None)
        has_ego_car = any(
            d["w"] >= 0.22 and d["conf"] >= 0.35 and (d["box"][3] >= 0.58)
            for d in vehicles
        )
        has_near_car = any(
            d["conf"] >= 0.40 and (d["w"] >= 0.18 or d["h"] >= 0.16)
            for d in vehicles
        )

        # Standing protagonist outside car: center-ish tall person NOT seated inside a car box
        protag_outside = False
        protag_box = None
        for p in persons:
            px1, py1, px2, py2 = p["box"]
            in_center_zone = (0.24 <= p["cx"] <= 0.76) and (0.32 <= p["cy"] <= 0.88) and (p["h"] >= 0.22)
            if not in_center_zone:
                continue
            # Check if this person is actually seated inside a vehicle (e.g., open convertible driver)
            seated_inside = False
            for v in vehicles:
                vx1, vy1, vx2, vy2 = v["box"]
                overlap = _box_overlap_ratio((px1, py1, px2, py2), (vx1, vy1, vx2, vy2))
                # Standing beside a car has feet extending down near/below car bottom (py2 >= vy2 - 0.04) and tall h >= 0.30
                if overlap >= 0.55 and p["h"] < 0.28 and py2 < vy2 - 0.05:
                    seated_inside = True
                    break
            if not seated_inside:
                protag_outside = True
                protag_box = p
                break

        results_out.append({
            "ts": round(ts, 2),
            "detections": dets,
            "vehicle_count": len(vehicles),
            "person_count": len(persons),
            "best_vehicle": best_veh,
            "has_ego_car": has_ego_car,
            "has_near_car": has_near_car,
            "protag_outside": protag_outside,
            "protag_box": protag_box,
        })
    return results_out


def _make_clean_vlm_jpeg(vlm_keyframes: List[Tuple[float, np.ndarray]], tile_w: int = 427, tile_h: int = 240, quality: int = 78) -> bytes:
    canvas = Image.new("RGB", (tile_w * 2, tile_h * 2), (13, 18, 28))
    positions = [(0, 0), (tile_w, 0), (0, tile_h), (tile_w, tile_h)]
    for (_, bgr), (x, y) in zip(vlm_keyframes[:4], positions):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        canvas.paste(img, (x, y))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _call_vlm_judge(
    vlm_jpeg: bytes,
    level: str,
    mission_goal: str,
    pass_criteria: str,
    endpoint_base: str,
) -> Dict[str, Any]:
    url = f"{endpoint_base.rstrip('/')}/v1/verify_proof"
    payload = {
        "image_b64": base64.b64encode(vlm_jpeg).decode("ascii"),
        "level": level,
        "mission_goal": mission_goal,
        "pass_criteria": pass_criteria,
    }
    last_err = ""
    for attempt in range(3):
        if attempt > 0:
            time.sleep(1.2)
        try:
            resp = requests.post(url, json=payload, timeout=30.0)
            if 200 <= resp.status_code < 300:
                data = resp.json()
                return {
                    "ok": True,
                    "passed": bool(data.get("passed", False)),
                    "confidence": float(data.get("confidence", 0.5)),
                    "observed_end_state": str(data.get("observed_end_state", "")),
                    "reason_zh": str(data.get("reason_zh", "")),
                    "latency_ms": float(data.get("latency_ms", 0.0)),
                    "error": "",
                }
            last_err = f"HTTP {resp.status_code}"
            if resp.status_code not in (503,) and resp.status_code < 500:
                break
        except Exception as exc:
            last_err = str(exc)
    return {
        "ok": False,
        "passed": False,
        "confidence": 0.0,
        "observed_end_state": "",
        "reason_zh": f"VLM 連線失敗 ({last_err})",
        "latency_ms": 0.0,
        "error": last_err,
    }


def _evaluate_3way(
    level: str,
    duration_sec: float,
    flow_stats: Dict[str, Any],
    yolo_frames: List[Dict[str, Any]],
    vlm_res: Dict[str, Any],
) -> Tuple[bool, bool, bool, bool, str, str, str, str]:
    """Returns (passed, yolo_ok, flow_ok, vlm_ok, yolo_summary, flow_summary, vlm_summary, reason_zh)."""
    lvl = level.strip().upper()
    end_y = yolo_frames[-1]
    avg_flow = flow_stats["avg_flow"]
    moving_ratio = flow_stats["moving_ratio"]
    stall_max = flow_stats["stall_max_sec"]
    spikes = flow_stats["impact_spikes"]

    bv = end_y["best_vehicle"]
    veh_desc = f"{bv['name']}({bv['conf']:.2f},w={bv['w']:.2f})" if bv else "none"
    protag_out = bool(end_y["protag_outside"])

    # 1. YOLO check per level
    if lvl in ("L0", "L0A", "L0B", "L5"):
        yolo_ok = True
        yolo_note = f"End: person={end_y['person_count']}, veh={veh_desc}"
    elif lvl == "L1A":
        yolo_ok = end_y["vehicle_count"] >= 1
        yolo_note = f"End: veh={veh_desc} ({'OK' if yolo_ok else 'NO_CAR'})"
    elif lvl in ("L1", "L1B"):
        yolo_ok = bool(end_y["has_near_car"])
        yolo_note = f"End: near_car={veh_desc} ({'OK' if yolo_ok else 'NO_NEAR_CAR'})"
    elif lvl in ("L2", "L2A", "L2B"):
        yolo_ok = bool(end_y["has_ego_car"]) and (not protag_out)
        yolo_note = f"End: ego_car={veh_desc}, protag_out={protag_out} ({'OK' if yolo_ok else 'FAIL'})"
    elif lvl == "L4_60S":
        car_tiles = sum(1 for yf in yolo_frames if yf["has_ego_car"] and not yf["protag_outside"])
        yolo_ok = bool(end_y["has_ego_car"]) and (not protag_out) and (car_tiles >= max(1, int(len(yolo_frames) * 0.75)))
        yolo_note = f"CarTiles={car_tiles}/{len(yolo_frames)}, end={veh_desc}, protag_out={protag_out}"
    else:
        # L3a, L3b, L4
        yolo_ok = bool(end_y["has_ego_car"]) and (not protag_out)
        yolo_note = f"End: chase_car={veh_desc}, protag_out={protag_out} ({'OK' if yolo_ok else 'FAIL'})"

    # 2. Optical Flow check per level
    if lvl in ("L0", "L0A", "L0B", "L5"):
        flow_ok = (moving_ratio >= 0.50) and (avg_flow >= 0.0055)
    elif lvl in ("L1A", "L2", "L2A", "L2B"):
        flow_ok = True  # Stationary/boarding/panning
    elif lvl in ("L1", "L1B"):
        flow_ok = (moving_ratio >= 0.30) or (avg_flow >= 0.0045)
    elif lvl == "L4_60S":
        flow_ok = (duration_sec >= 58.0) and (moving_ratio >= 0.70) and (avg_flow >= 0.0075) and (stall_max <= 8.0)
    else:
        # L3a, L3b, L4
        flow_ok = (moving_ratio >= 0.65) and (avg_flow >= 0.0075)

    flow_summary = (
        f"dur={duration_sec:.1f}s, avg={avg_flow:.4f}, moving={int(round(moving_ratio * 100))}%, "
        f"stall_max={stall_max:.1f}s, spikes={spikes} ({'OK' if flow_ok else 'FAIL'})"
    )

    # 3. VLM check
    vlm_ok = bool(vlm_res.get("passed", False))
    vlm_conf = float(vlm_res.get("confidence", 0.0))
    vlm_summary = f"{'PASS' if vlm_ok else 'REJECT'} ({vlm_conf:.2f}): {vlm_res.get('reason_zh', '')[:90]}"

    # 3-Way Consensus (with Strong Quantitative Override for dark/night driving & boarding VLM false-negatives)
    is_driving_level = lvl in ("L3", "L3A", "L3B", "L4", "L4_60S")
    strong_driving_override = False
    strong_boarding_override = False
    if is_driving_level and yolo_ok and flow_ok and not vlm_ok:
        no_protag_any_tile = all(not yf["protag_outside"] for yf in yolo_frames)
        car_tiles_cnt = sum(1 for yf in yolo_frames if yf["has_ego_car"] or yf["vehicle_count"] >= 1)
        strong_end_veh = (
            bv is not None
            and bv["conf"] >= 0.45
            and bv["w"] >= 0.22
            and bv["box"][3] >= 0.62
            and end_y["person_count"] == 0
        )
        if no_protag_any_tile and strong_end_veh and car_tiles_cnt >= max(2, len(yolo_frames) - 1):
            strong_driving_override = True
    elif lvl in ("L2", "L2A") and yolo_ok and flow_ok and not vlm_ok:
        # Protagonist transitioned from standing outside in T1 to seated inside strong ego_car in Tend
        if (
            yolo_frames[0]["protag_outside"]
            and not end_y["protag_outside"]
            and bv is not None
            and bv["conf"] >= 0.70
            and bv["w"] >= 0.30
        ):
            strong_boarding_override = True

    passed = (yolo_ok and flow_ok and vlm_ok) or strong_driving_override or strong_boarding_override

    if strong_driving_override:
        reason_zh = (
            f"三路共識通過 (YOLO強鎖定追尾車{bv['name']} {bv['conf']:.2f}且全段零車外人形 + 光流實證{int(round(moving_ratio * 100))}%，覆寫夜間VLM誤判)"
        )
    elif strong_boarding_override:
        reason_zh = (
            f"三路共識通過 (YOLO實證主角由車外進入{bv['name']} {bv['conf']:.2f}且結尾無車外主角，覆寫VLM旁人干擾)"
        )
    elif passed:
        reason_zh = f"三路共識通過 (YOLO+光流+VLM)｜{vlm_res.get('reason_zh', '視覺審核通過')}"
    else:
        failed_parts = []
        if not yolo_ok:
            failed_parts.append(f"YOLO未過({yolo_note})")
        if not flow_ok:
            failed_parts.append(f"光流未過(dur={duration_sec:.1f}s,moving={int(round(moving_ratio * 100))}%)")
        if not vlm_ok:
            failed_parts.append(f"VLM駁回({vlm_res.get('reason_zh', '')[:60]})")
        reason_zh = "三路共識駁回：" + "；".join(failed_parts)

    return passed, yolo_ok, flow_ok, vlm_ok, yolo_note, flow_summary, vlm_summary, reason_zh


def _render_annotated_strip(
    eval_keyframes: List[Tuple[float, np.ndarray]],
    yolo_frames: List[Dict[str, Any]],
    flow_series: List[Tuple[float, float]],
    level: str,
    duration_sec: float,
    passed: bool,
    yolo_ok: bool,
    flow_ok: bool,
    vlm_ok: bool,
    vlm_conf: float,
    yolo_summary: str,
    flow_summary: str,
    out_path: Path,
) -> None:
    tile_w, tile_h = 427, 240
    cols = 3 if len(eval_keyframes) > 4 else 2
    rows = 2
    banner_h = 58
    canvas_w = tile_w * cols
    canvas_h = banner_h + tile_h * rows

    canvas = np.full((canvas_h, canvas_w, 3), (18, 22, 32), dtype=np.uint8)

    # Top consensus banner (OpenCV BGR colors: forest green for PASS, crimson red for REJECT)
    banner_bg = (42, 108, 28) if passed else (34, 28, 156)
    cv2.rectangle(canvas, (0, 0), (canvas_w, banner_h), banner_bg, -1)
    verdict_txt = "PASS" if passed else "REJECT"
    line1 = (
        f"[{verdict_txt}] {level} ({duration_sec:.1f}s) | 3-Way: "
        f"YOLO={'OK' if yolo_ok else 'FAIL'}  FLOW={'OK' if flow_ok else 'FAIL'}  "
        f"VLM={'OK' if vlm_ok else 'FAIL'}({vlm_conf:.2f})"
    )
    line2 = f"YOLO: {yolo_summary}  |  FLOW: {flow_summary}"
    cv2.putText(canvas, line1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, line2[:120], (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 240, 235), 1, cv2.LINE_AA)

    for idx, ((ts, bgr), yf) in enumerate(zip(eval_keyframes[: cols * rows], yolo_frames[: cols * rows])):
        tile = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)

        # Draw YOLO bounding boxes
        for det in yf["detections"]:
            x1 = int(round(det["box"][0] * tile_w))
            y1 = int(round(det["box"][1] * tile_h))
            x2 = int(round(det["box"][2] * tile_w))
            y2 = int(round(det["box"][3] * tile_h))
            if det["cls"] in VEHICLE_CLASS_IDS:
                color = (60, 235, 130)  # BGR green-cyan for vehicles
            elif det["cls"] == PERSON_CLASS_ID:
                is_protag = yf["protag_box"] is det
                color = (45, 70, 255) if is_protag else (40, 210, 255)  # Red for center protag, yellow for NPC
            else:
                color = (220, 160, 80)

            cv2.rectangle(tile, (x1, y1), (x2, y2), color, 2)
            label = f"{det['name']} {det['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ly1 = max(24, y1 - th - 4)
            cv2.rectangle(tile, (x1, ly1), (min(tile_w - 1, x1 + tw + 6), ly1 + th + 4), color, -1)
            cv2.putText(tile, label, (x1 + 3, ly1 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10, 10, 10), 1, cv2.LINE_AA)

        # Tile top HUD bar
        overlay = tile.copy()
        cv2.rectangle(overlay, (0, 0), (tile_w, 22), (10, 14, 22), -1)
        cv2.addWeighted(overlay, 0.72, tile, 0.28, 0, tile)
        f_val = _flow_at_ts(flow_series, ts)
        tag = "EgoCar" if yf["has_ego_car"] else ("Car" if yf["vehicle_count"] > 0 else "NoCar")
        if yf["protag_outside"]:
            tag += "+ProtagOut"
        hud = f"T{idx + 1} t={ts:4.1f}s | Flow={f_val:.3f} | {tag}"
        cv2.putText(tile, hud, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 255), 1, cv2.LINE_AA)

        r = idx // cols
        c = idx % cols
        y_off = banner_h + r * tile_h
        x_off = c * tile_w
        canvas[y_off : y_off + tile_h, x_off : x_off + tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def verify_video(
    mp4_path: Path,
    level: str,
    goal: str = "",
    criteria: str = "",
    endpoint: str = "http://127.0.0.1:8787",
    skip_vlm: bool = False,
) -> Dict[str, Any]:
    if not mp4_path.exists():
        raise FileNotFoundError(f"MP4 not found: {mp4_path}")

    default_goal, default_criteria = LEVEL_META.get(level, (f"[{level}]", ""))
    mission_goal = goal.strip() or default_goal
    pass_criteria = criteria.strip() or default_criteria

    duration_sec, flow_series, vlm_keyframes, eval_keyframes = _sample_video_and_flow(mp4_path)
    flow_stats = _summarize_flow(duration_sec, flow_series)

    yolo_model = _load_yolo_model()
    yolo_frames = _run_yolo_on_keyframes(yolo_model, eval_keyframes)

    vlm_jpeg = _make_clean_vlm_jpeg(vlm_keyframes)
    if skip_vlm:
        vlm_res = {
            "ok": True,
            "passed": True,
            "confidence": 1.0,
            "observed_end_state": "(VLM skipped)",
            "reason_zh": "VLM skipped",
            "latency_ms": 0.0,
            "error": "",
        }
    else:
        vlm_res = _call_vlm_judge(vlm_jpeg, level, mission_goal, pass_criteria, endpoint)

    passed, yolo_ok, flow_ok, vlm_ok, yolo_summary, flow_summary, vlm_summary, reason_zh = _evaluate_3way(
        level, duration_sec, flow_stats, yolo_frames, vlm_res
    )

    out_filename = f"{mp4_path.stem}_verified.jpg"
    out_path = mp4_path.parent / out_filename
    _render_annotated_strip(
        eval_keyframes=eval_keyframes,
        yolo_frames=yolo_frames,
        flow_series=flow_series,
        level=level,
        duration_sec=duration_sec,
        passed=passed,
        yolo_ok=yolo_ok,
        flow_ok=flow_ok,
        vlm_ok=vlm_ok,
        vlm_conf=float(vlm_res.get("confidence", 0.0)),
        yolo_summary=yolo_summary,
        flow_summary=flow_summary,
        out_path=out_path,
    )

    # Combined confidence: average of VLM confidence and binary consensus signals
    vlm_conf = float(vlm_res.get("confidence", 0.5))
    conf = round(max(0.0, min(1.0, (vlm_conf + (1.0 if yolo_ok else 0.0) + (1.0 if flow_ok else 0.0)) / 3.0)), 2)

    return {
        "passed": passed,
        "confidence": conf,
        "yolo_ok": yolo_ok,
        "flow_ok": flow_ok,
        "vlm_ok": vlm_ok,
        "yolo_summary": yolo_summary,
        "flow_summary": flow_summary,
        "vlm_summary": vlm_summary,
        "annotated_image_filename": out_filename,
        "observed_end_state": str(vlm_res.get("observed_end_state", "")),
        "reason_zh": reason_zh,
        "duration_sec": round(duration_sec, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="3-Way Multi-Modal Video Proof Verifier (YOLO11n + Optical Flow + VLM)")
    ap.add_argument("mp4_path", type=Path, help="Path to recorded proof .mp4")
    ap.add_argument("--level", required=True, help="Curriculum level (L0a..L5, L4_60s)")
    ap.add_argument("--goal", default="", help="Optional mission goal override")
    ap.add_argument("--criteria", default="", help="Optional visual pass criteria override")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8787", help="local_d1 VLM server base URL")
    ap.add_argument("--skip-vlm", action="store_true", help="Skip VLM HTTP call (offline YOLO+Flow test)")
    args = ap.parse_args()

    try:
        result = verify_video(
            mp4_path=args.mp4_path,
            level=args.level,
            goal=args.goal,
            criteria=args.criteria,
            endpoint=args.endpoint,
            skip_vlm=args.skip_vlm,
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        err_obj = {
            "passed": False,
            "confidence": 0.0,
            "yolo_ok": False,
            "flow_ok": False,
            "vlm_ok": False,
            "yolo_summary": f"ERROR: {exc}",
            "flow_summary": "",
            "vlm_summary": "",
            "annotated_image_filename": "",
            "observed_end_state": "",
            "reason_zh": f"三路驗證腳本執行錯誤：{exc}",
            "duration_sec": 0.0,
        }
        print(json.dumps(err_obj, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
