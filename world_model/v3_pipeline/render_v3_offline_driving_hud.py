#!/usr/bin/env python3
"""
GTA 6 V3 Offline Driving FSD-Style Single-Frame HUD Synthesizer (`render_v3_offline_driving_hud.py`):
Runs REAL trained V3 CoreML FP16 models on Apple M4 ANE (`VisionV3_ConvNeXtFemto.mlpackage` +
`WorldModelV3_EgoMemory_RoPE.mlpackage`, 0% GPU) + `SharedLatentDecoderV3` (from `vision_v3_best.pt`
for `t+1` predicted next-frame visualization) on offline user-recorded driving datasets (`frames.mp4`
+ `actions.jsonl`).

Synthesizes a 1280x720 single-frame HUD composite at 25 FPS (QuickTime-native H.264 `avc1`):
  - Main Hero Viewport (896x504): Raw driving video + SemSeg overlay (alpha 0.26) + FSD traj5 path +
    CenterNet Object Bounding Boxes (class, conf%, depth) + Top Collision Risk Banner + L/C/R Depth Clearance
  - Right HUD Column (384x720): Colorized Depth Map + Pure SemSeg & V3 Predicted Next-Frame (t+1) +
    Collision Risk / Stuck / Action Conf / World OOD Conf gauges + S1 State & 32-Slot Ego-Memory readout +
    Controller Telemetry (V3 Pred CYAN vs Human GT GREEN: L-Stick disk, R2/L2 twin bars, 6 buttons, ANE ms)
  - Bottom Telemetry Oscilloscope (896x216): Rolling 5s Risk/Confidence/Clearance & Steer LX Pred vs GT traces!

Also exports 6 diagnostic keyframes + complete frame-by-frame `v3_hud_metrics.json` for QA & Red-Team audit.
"""
import argparse
import collections
import datetime
import json
import math
import os
import shutil
import sys
import time
import cv2
import coremltools as ct
import numpy as np
import torch

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W, DET_H, DET_W, WM_CH, WM_H, WM_W,
    ACT_DIM, INTENT_DIM, OBJ_MEM_SLOTS, OBJ_MEM_DIM, MATRYOSHKA_DESC_CH,
    SEM_CLASSES, GAME_STATE_NAMES, BUTTON_NAMES,
    SharedLatentDecoderV3, VisionV3_ConvNeXtFemto, WorldModelV3_EgoMemory_RoPE,
    compute_continuous_rope,
)

# Physical constants matching V3 Tensor Contract & Swift runtime
HFOV_RAD = math.radians(72.0)
YAW_RATE_RAD = math.radians(110.0)
NMS_ANGLE_COS = math.cos(math.radians(12.0))
NMS_DEPTH_THR = 0.15

# SemSeg palette (RGB) for pure minimap & translucent hero overlay
SEM_COLORS_RGB = np.array([
    [35, 38, 46],     # 0: Other
    [110, 175, 245],  # 1: Sky
    [72, 118, 185],   # 2: Road
    [240, 58, 58],    # 3: Vehicle
    [165, 118, 92],   # 4: Wall/Bldg
    [56, 170, 78],    # 5: Vegetation
    [0, 225, 250],    # 6: Water
    [255, 220, 42],   # 7: Person
], dtype=np.uint8)

DET_CLASS_NAMES = ["VEH", "PED", "SIGN", "DOOR", "OBS", "TGT"]
DET_CLASS_COLORS_RGB = [
    (255, 155, 45),   # 0: Vehicle (amber; turns bright red when near!)
    (255, 225, 50),   # 1: Person (gold)
    (75, 225, 255),   # 2: Sign/Light (cyan)
    (180, 130, 255),  # 3: CarDoor
    (255, 95, 95),    # 4: Obstacle
    (95, 255, 145),   # 5: Target
]
QTE_NAMES = ["none", "door", "hotwire", "confirm"]


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def action19_to_act16(a) -> np.ndarray:
    """Exact V2/V3 act16 mapping: [lx,ly,rx,ry,r2,l2, cross,circle,square,triangle, r1,l1, up,down,left,right]."""
    arr = list(a) + [0.0] * max(0, 19 - len(a))
    return np.array([
        float(np.clip(arr[0], -1.0, 1.0)),
        float(np.clip(arr[1], -1.0, 1.0)),
        float(np.clip(arr[2], -1.0, 1.0)),
        float(np.clip(arr[3], -1.0, 1.0)),
        float(np.clip(arr[4], 0.0, 1.0)),
        float(np.clip(arr[5], 0.0, 1.0)),
        1.0 if arr[6] > 0.5 else 0.0,   # cross
        1.0 if arr[7] > 0.5 else 0.0,   # circle
        1.0 if arr[8] > 0.5 else 0.0,   # square
        1.0 if arr[9] > 0.5 else 0.0,   # triangle
        1.0 if arr[11] > 0.5 else 0.0,  # r1 (index 11 in 19-dim!)
        1.0 if arr[10] > 0.5 else 0.0,  # l1 (index 10 in 19-dim!)
        1.0 if arr[14] > 0.5 else 0.0,  # dpad_up
        1.0 if arr[15] > 0.5 else 0.0,  # dpad_down
        1.0 if arr[16] > 0.5 else 0.0,  # dpad_left
        1.0 if arr[17] > 0.5 else 0.0,  # dpad_right
    ], dtype=np.float32)


def decode_centernet_boxes(det_hm_logits: np.ndarray, det_wh: np.ndarray, depth_144: np.ndarray, conf_thr: float = 0.28, max_boxes: int = 12):
    """Peak-decodes CenterNet [6, 36, 64] logits + [2, 36, 64] WH with 3x3 NMS & minimap exclusion."""
    hm = sigmoid_np(det_hm_logits[:3].astype(np.float32))  # active classes 0=VEH, 1=PED, 2=SIGN
    hm[:, 26:, :15] = 0.0  # exclude lower-left GTA minimap HUD
    cands = []
    for c in range(hm.shape[0]):
        m = hm[c]
        ys, xs = np.where(m >= conf_thr)
        for y, x in zip(ys, xs):
            v = float(m[y, x])
            y0, y1 = max(0, y - 1), min(DET_H, y + 2)
            x0, x1 = max(0, x - 1), min(DET_W, x + 2)
            if v >= float(m[y0:y1, x0:x1].max()) - 1e-6:
                cx = (x + 0.5) / float(DET_W)
                cy = (y + 0.5) / float(DET_H)
                bw = float(np.clip(det_wh[0, y, x], 0.03, 0.90))
                bh = float(np.clip(det_wh[1, y, x], 0.04, 0.90))
                dy = int(np.clip(cy * (SEM_H - 1), 0, SEM_H - 1))
                dx = int(np.clip(cx * (SEM_W - 1), 0, SEM_W - 1))
                # Robust local 3x3 median depth at box center
                d_patch = depth_144[max(0, dy - 2):min(SEM_H, dy + 3), max(0, dx - 2):min(SEM_W, dx + 3)]
                d_val = float(np.median(d_patch)) if d_patch.size > 0 else float(depth_144[dy, dx])
                cands.append({
                    "cls": c, "label": DET_CLASS_NAMES[c], "conf": v,
                    "cx": cx, "cy": cy, "w": bw, "h": bh, "depth": d_val,
                })
    cands.sort(key=lambda d: -d["conf"])
    # Lightweight IoU box suppression to avoid double-drawn overlapping boxes
    kept = []
    for b in cands:
        dup = False
        for k in kept:
            if k["cls"] == b["cls"]:
                ix0 = max(b["cx"] - b["w"] / 2, k["cx"] - k["w"] / 2)
                iy0 = max(b["cy"] - b["h"] / 2, k["cy"] - k["h"] / 2)
                ix1 = min(b["cx"] + b["w"] / 2, k["cx"] + k["w"] / 2)
                iy1 = min(b["cy"] + b["h"] / 2, k["cy"] + k["h"] / 2)
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                union = b["w"] * b["h"] + k["w"] * k["h"] - inter
                if inter / max(1e-6, union) > 0.45:
                    dup = True
                    break
        if not dup:
            kept.append(b)
        if len(kept) >= max_boxes:
            break
    return kept


class LiveEgoMemoryPool:
    """Exact V3 Contract 32-Slot Ego-Centric Object Memory maintained live per frame."""
    def __init__(self):
        self.slots = []
        self.last_ingest_t = -10.0

    def step(self, t_sec: float, dt: float, rx_prev: float, cam_pitch: float, boxes: list, z_wm: np.ndarray, query_cls: int = 0):
        # 1. Rotate all existing slots by camera yaw delta dpsi = rx_prev * dt * 110 deg/s
        dpsi = float(rx_prev) * float(dt) * YAW_RATE_RAD
        cd, sd = math.cos(dpsi), math.sin(dpsi)
        alive = []
        for sl in self.slots:
            sl["age"] += dt
            if sl["age"] > 10.0:
                continue
            s_old, c_old = sl["sin_az"], sl["cos_az"]
            sl["sin_az"] = cd * s_old - sd * c_old
            sl["cos_az"] = sd * s_old + cd * c_old
            alive.append(sl)
        self.slots = alive

        # 2. Ingest top-3 detections every ~0.35s with NMS merge (<12 deg & <0.15 depth)
        if (t_sec - self.last_ingest_t) >= 0.35 and boxes:
            self.last_ingest_t = t_sec
            for b in boxes[:3]:
                if b["conf"] < 0.32:
                    continue
                az = (b["cx"] - 0.5) * HFOV_RAD
                s_az, c_az = math.sin(az), math.cos(az)
                gy = int(np.clip(b["cy"] * (WM_H - 1), 0, WM_H - 1))
                gx = int(np.clip(b["cx"] * (WM_W - 1), 0, WM_W - 1))
                desc16 = z_wm[:MATRYOSHKA_DESC_CH, gy, gx].astype(np.float32)
                area = float(np.clip(b["w"] * b["h"], 0.0, 1.0))

                merged = False
                for sl in self.slots:
                    if sl["cls"] == b["cls"]:
                        cos_d = s_az * sl["sin_az"] + c_az * sl["cos_az"]
                        if cos_d >= NMS_ANGLE_COS and abs(b["depth"] - sl["depth"]) < NMS_DEPTH_THR:
                            dt_u = max(0.1, sl["age"])
                            d_az = math.atan2(s_az * sl["cos_az"] - c_az * sl["sin_az"], max(-1.0, min(1.0, cos_d)))
                            sl["rel_vx"] = float(np.clip(d_az / dt_u, -1.0, 1.0))
                            sl["rel_vy"] = float(np.clip((b["depth"] - sl["depth"]) / dt_u, -1.0, 1.0))
                            sl["sin_az"] = s_az; sl["cos_az"] = c_az
                            sl["depth"] = b["depth"]; sl["area"] = area
                            sl["age"] = 0.0; sl["conf"] = b["conf"]
                            sl["pitch"] = cam_pitch; sl["desc16"] = desc16
                            merged = True
                            break
                if not merged:
                    self.slots.append({
                        "cls": b["cls"], "sin_az": s_az, "cos_az": c_az,
                        "depth": b["depth"], "area": area, "age": 0.0,
                        "conf": b["conf"], "rel_vx": 0.0, "rel_vy": 0.0,
                        "pitch": cam_pitch, "desc16": desc16,
                    })
                    if len(self.slots) > OBJ_MEM_SLOTS:
                        self.slots.pop(0)

        arr = np.zeros((1, OBJ_MEM_SLOTS, OBJ_MEM_DIM), dtype=np.float32)
        msk = np.zeros((1, OBJ_MEM_SLOTS), dtype=np.float32)
        for k, sl in enumerate(self.slots[:OBJ_MEM_SLOTS]):
            msk[0, k] = 1.0
            arr[0, k, sl["cls"]] = 1.0
            arr[0, k, 6] = sl["sin_az"]
            arr[0, k, 7] = sl["cos_az"]
            arr[0, k, 8] = sl["depth"]
            arr[0, k, 9] = sl["area"]
            arr[0, k, 10] = float(np.clip(sl["age"] / 10.0, 0.0, 1.0))
            arr[0, k, 11] = sl["conf"]
            arr[0, k, 12] = sl["rel_vx"]
            arr[0, k, 13] = sl["rel_vy"]
            arr[0, k, 14] = sl["pitch"]
            arr[0, k, 15] = 1.0 if sl["cls"] == query_cls else 0.0
            arr[0, k, 16:32] = sl["desc16"]
        return arr, msk, len(self.slots)


def compute_lcr_clearance(depth_144: np.ndarray):
    """Computes Left / Center / Right forward depth clearance in [0=blocked, 1=open] from 144x256 depth (higher=closer)."""
    # Focus on forward road/vehicle horizon band (y=36%..72%)
    band = depth_144[int(SEM_H * 0.36):int(SEM_H * 0.72), :]
    # Mask lower-left minimap edge if any
    l_z = band[:, int(SEM_W * 0.12):int(SEM_W * 0.37)]
    c_z = band[:, int(SEM_W * 0.37):int(SEM_W * 0.63)]
    r_z = band[:, int(SEM_W * 0.63):int(SEM_W * 0.88)]
    cl = float(np.clip(1.0 - np.percentile(l_z, 85), 0.0, 1.0))
    cc = float(np.clip(1.0 - np.percentile(c_z, 85), 0.0, 1.0))
    cr = float(np.clip(1.0 - np.percentile(r_z, 85), 0.0, 1.0))
    return cl, cc, cr


def clearance_color_rgb(val: float):
    if val < 0.28:
        return (255, 70, 70)
    elif val < 0.50:
        return (255, 195, 55)
    return (75, 235, 125)


def risk_color_rgb(r: float):
    if r >= 0.50:
        return (255, 55, 65)
    elif r >= 0.25:
        return (255, 185, 45)
    return (65, 230, 125)


def draw_bar(canvas: np.ndarray, x0: int, y0: int, w: int, h: int, frac: float, col_rgb: tuple, bg_rgb=(32, 40, 54), thr_frac: float = None):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), bg_rgb, -1)
    fw = int(round(w * float(np.clip(frac, 0.0, 1.0))))
    if fw > 0:
        cv2.rectangle(canvas, (x0, y0), (x0 + fw, y0 + h), col_rgb, -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (68, 82, 102), 1)
    if thr_frac is not None:
        tx = x0 + int(round(w * thr_frac))
        cv2.line(canvas, (tx, y0 - 2), (tx, y0 + h + 2), (255, 255, 255), 1)


def render_hud_frame(
    raw_rgb: np.ndarray,
    sem_cls: np.ndarray,
    depth_144: np.ndarray,
    pred_next_144: np.ndarray,
    boxes: list,
    traj5: np.ndarray,
    state13_prob: np.ndarray,
    qte_prob: np.ndarray,
    cam_pose: np.ndarray,
    risk_prob: float,
    stuck_prob: float,
    act_conf: float,
    ood_conf: float,
    pred_cont: np.ndarray,
    pred_btn: np.ndarray,
    gt_act16: np.ndarray,
    mem_active: int,
    mem_hit_prob: float,
    mem_bearing_deg: float,
    lcr: tuple,
    pred_next_psnr: float,
    vis_ms: float,
    wm_ms: float,
    hist_buf: dict,
    clip_title: str,
    t_sec: float,
    dur_sec: float,
    is_val_heldout: bool,
) -> np.ndarray:
    """Renders crisp 1280x720 RGB uint8 FSD-style HUD frame."""
    W, H = 1280, 720
    HERO_W, HERO_H = 896, 504
    canvas = np.full((H, W, 3), (13, 17, 23), dtype=np.uint8)

    # =========================================================================
    # 1. MAIN HERO VIEWPORT (896x504, top-left)
    # =========================================================================
    hero = cv2.resize(raw_rgb, (HERO_W, HERO_H), interpolation=cv2.INTER_LINEAR)
    # Semi-transparent Semantic Mask overlay (Road/Veh/Ped/Water/Wall/Veg; Sky/Other transparent!)
    sem_up = cv2.resize(sem_cls, (HERO_W, HERO_H), interpolation=cv2.INTER_NEAREST)
    sem_rgb_up = SEM_COLORS_RGB[np.clip(sem_up, 0, 7)]
    mask_vis = (sem_up >= 2)
    hero_f = hero.astype(np.float32)
    hero_f[mask_vis] = hero_f[mask_vis] * 0.74 + sem_rgb_up[mask_vis].astype(np.float32) * 0.26
    hero = np.ascontiguousarray(np.clip(hero_f, 0, 255).astype(np.uint8))

    # FSD 5-Point Future Trajectory Ribbon (when in_vehicle > 0.35)
    in_veh_p = float(state13_prob[3])
    if in_veh_p > 0.35 and traj5 is not None:
        pts = []
        for ti in range(5):
            px = int(np.clip((float(traj5[ti, 0]) * 0.5 + 0.5) * HERO_W, 20, HERO_W - 20))
            py = int(np.clip((float(traj5[ti, 1]) * 0.5 + 0.5) * HERO_H, 160, HERO_H - 42))
            pts.append((px, py))
        for k in range(len(pts) - 1):
            cv2.line(hero, pts[k], pts[k + 1], (40, 235, 255), 3, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(hero, (px, py), 4, (140, 255, 255), -1, cv2.LINE_AA)

    # Object Detection Bounding Boxes with non-overlapping label placement
    used_label_rects = []
    for b in boxes:
        x0 = int(np.clip((b["cx"] - b["w"] * 0.5) * HERO_W, 2, HERO_W - 4))
        y0 = int(np.clip((b["cy"] - b["h"] * 0.5) * HERO_H, 42, HERO_H - 42))
        x1 = int(np.clip((b["cx"] + b["w"] * 0.5) * HERO_W, x0 + 6, HERO_W - 2))
        y1 = int(np.clip((b["cy"] + b["h"] * 0.5) * HERO_H, y0 + 6, HERO_H - 36))
        is_danger = (b["depth"] >= 0.72 and 0.22 <= b["cx"] <= 0.78) or (risk_prob >= 0.45 and b["depth"] >= 0.62 and 0.25 <= b["cx"] <= 0.75)
        col = (255, 50, 60) if is_danger else DET_CLASS_COLORS_RGB[b["cls"] % len(DET_CLASS_COLORS_RGB)]
        thick = 3 if is_danger else 2
        cv2.rectangle(hero, (x0, y0), (x1, y1), col, thick)
        # Distance proxy from normalized DepthAnythingV2 (0=far, 1=close)
        est_m = 2.0 + 40.0 * ((1.0 - float(np.clip(b["depth"], 0.0, 1.0))) ** 1.6)
        lbl = f"{b['label']} {int(b['conf']*100)}% ~{est_m:.0f}m"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ly = max(44 + th, y0 - 4)
        for rx0, ry0, rx1, ry1 in used_label_rects:
            if not (x0 + tw + 6 < rx0 or x0 > rx1 or ly < ry0 or ly - th - 4 > ry1):
                ly = min(HERO_H - 42, ry1 + th + 6)
        used_label_rects.append((x0, ly - th - 4, x0 + tw + 6, ly + 2))
        cv2.rectangle(hero, (x0, ly - th - 4), (min(HERO_W - 2, x0 + tw + 6), ly + 2), col, -1)
        cv2.putText(hero, lbl, (x0 + 3, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (12, 15, 20), 1, cv2.LINE_AA)

    # Top Collision Alert Banner (semi-transparent dark strip y=0..40)
    top_ov = hero[:40, :].copy()
    cv2.rectangle(top_ov, (0, 0), (HERO_W, 40), (12, 16, 24), -1)
    hero[:40, :] = cv2.addWeighted(top_ov, 0.78, hero[:40, :], 0.22, 0.0)

    t_mm, t_ss = divmod(t_sec, 60.0)
    d_mm, d_ss = divmod(dur_sec, 60.0)
    tag_txt = f"{clip_title}  {int(t_mm):02d}:{t_ss:04.1f}/{int(d_mm):02d}:{d_ss:04.1f}"
    cv2.putText(hero, tag_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 240, 252), 1, cv2.LINE_AA)
    if is_val_heldout:
        cv2.rectangle(hero, (324, 8), (418, 32), (35, 115, 210), -1)
        cv2.putText(hero, "UNSEEN VAL", (330, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Center Collision Alert Pill
    rc_rgb = risk_color_rgb(risk_prob)
    if risk_prob >= 0.50:
        alert_txt = f"COLLISION RISK {risk_prob*100:4.1f}%"
    elif risk_prob >= 0.25:
        alert_txt = f"CAUTION  {risk_prob*100:4.1f}%"
    else:
        alert_txt = f"SAFE  {risk_prob*100:4.1f}%"
    cv2.rectangle(hero, (428, 5), (674, 35), rc_rgb, -1)
    cv2.putText(hero, alert_txt, (440, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (12, 14, 18), 2, cv2.LINE_AA)

    # Right latency badge
    tot_ms = vis_ms + wm_ms
    fps_ane = 1000.0 / max(0.5, tot_ms)
    cv2.putText(hero, f"ANE {tot_ms:.1f}ms ({fps_ane:.0f}FPS)", (688, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (125, 240, 255), 1, cv2.LINE_AA)

    # Bottom-of-Hero L / C / R Depth Clearance Strip (x=218..678, y=468..500)
    bot_ov = hero[468:500, 218:678].copy()
    cv2.rectangle(bot_ov, (0, 0), (460, 32), (12, 16, 24), -1)
    hero[468:500, 218:678] = cv2.addWeighted(bot_ov, 0.80, hero[468:500, 218:678], 0.20, 0.0)
    cl, cc, cr = lcr
    for idx_z, (zn, zv) in enumerate([("L", cl), ("C", cc), ("R", cr)]):
        zx = 228 + idx_z * 150
        zc = clearance_color_rgb(zv)
        cv2.putText(hero, f"{zn}:{zv:.2f}", (zx, 489), cv2.FONT_HERSHEY_SIMPLEX, 0.48, zc, 1, cv2.LINE_AA)
        draw_bar(hero, zx + 56, 477, 80, 14, zv, zc)

    # Border glow on Hero Viewport when Collision Risk spikes!
    if risk_prob >= 0.50:
        cv2.rectangle(hero, (2, 2), (HERO_W - 3, HERO_H - 3), (255, 45, 55), 5)
    elif risk_prob >= 0.25:
        cv2.rectangle(hero, (1, 1), (HERO_W - 2, HERO_H - 2), (255, 185, 45), 3)

    canvas[:HERO_H, :HERO_W] = hero
    cv2.rectangle(canvas, (0, 0), (HERO_W - 1, HERO_H - 1), (48, 60, 78), 1)

    # =========================================================================
    # 2. RIGHT HUD TELEMETRY & CONTROL COLUMN (x=896..1280, 384x720)
    # =========================================================================
    RX = 904
    RW = 368

    # Band A (y=6..140): V3 Colorized Depth Map (368x112)
    cv2.putText(canvas, f"V3 DEPTH MAP   L:{cl:.2f}  C:{cc:.2f}  R:{cr:.2f}", (RX, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 234, 250), 1, cv2.LINE_AA)
    dep_u8 = np.clip(depth_144 * 255.0, 0, 255).astype(np.uint8)
    dep_col = cv2.cvtColor(cv2.applyColorMap(dep_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    dep_rs = cv2.resize(dep_col, (RW, 112), interpolation=cv2.INTER_LINEAR)
    # Subtle L|C|R vertical dashed dividers
    for frac in (0.37, 0.63):
        dx = int(RW * frac)
        cv2.line(dep_rs, (dx, 0), (dx, 111), (200, 210, 225), 1)
    canvas[26:138, RX:RX + RW] = dep_rs
    cv2.rectangle(canvas, (RX, 26), (RX + RW - 1, 137), (58, 72, 92), 1)

    # Band B (y=146..274): Pure SemSeg Mask (180x102) + V3 Pred Next-Frame t+1 (180x102)
    cv2.putText(canvas, "V3 SEMSEG (8-CLS)", (RX, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 228, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"V3 PRED t+1 ({pred_next_psnr:.1f}dB)", (RX + 188, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (115, 250, 175), 1, cv2.LINE_AA)
    sem_mini = cv2.resize(SEM_COLORS_RGB[np.clip(sem_cls, 0, 7)], (180, 102), interpolation=cv2.INTER_NEAREST)
    nxt_mini = cv2.resize(pred_next_144, (180, 102), interpolation=cv2.INTER_LINEAR)
    canvas[166:268, RX:RX + 180] = sem_mini
    canvas[166:268, RX + 188:RX + 368] = nxt_mini
    cv2.rectangle(canvas, (RX, 166), (RX + 179, 267), (58, 72, 92), 1)
    cv2.rectangle(canvas, (RX + 188, 166), (RX + 367, 267), (58, 72, 92), 1)

    # Band C (y=276..428): Collision Risk, Stuck, Action Conf, World OOD Conf + S1 & EgoMem
    cv2.line(canvas, (RX, 276), (RX + RW, 276), (38, 48, 64), 1)
    gauges = [
        ("COLLISION RISK", risk_prob, risk_color_rgb(risk_prob), 0.50),
        ("STUCK PROB", stuck_prob, (255, 160, 55), None),
        ("ACTION CONF", act_conf, (55, 225, 255), None),
        ("WORLD OOD CONF", ood_conf, (175, 130, 255), None),
    ]
    gy = 294
    for gname, gval, gcol, gthr in gauges:
        cv2.putText(canvas, gname, (RX, gy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (205, 218, 235), 1, cv2.LINE_AA)
        draw_bar(canvas, RX + 132, gy - 11, 172, 13, gval, gcol, thr_frac=gthr)
        cv2.putText(canvas, f"{gval*100:5.1f}%", (RX + 310, gy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, gcol, 1, cv2.LINE_AA)
        gy += 24

    # Compact S1 State + CamPose + 32-Slot Ego-Memory readout
    top_s1_idx = int(np.argmax(state13_prob))
    top_s1_name = GAME_STATE_NAMES[top_s1_idx].replace("is_", "").upper()
    top_s1_p = float(state13_prob[top_s1_idx])
    qte_idx = int(np.argmax(qte_prob))
    cv2.putText(
        canvas,
        f"S1: {top_s1_name} {top_s1_p*100:.0f}% | QTE:{QTE_NAMES[qte_idx]} | Pitch:{float(cam_pose[0]):+.2f}",
        (RX, 396), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (195, 230, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"EgoMem: {mem_active:02d}/32 slots | Hit:{mem_hit_prob*100:3.0f}% | Brg:{mem_bearing_deg:+4.0f}deg",
        (RX, 416), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (165, 245, 200), 1, cv2.LINE_AA,
    )

    # Band D (y=426..716): Controller Visualization (V3 Pred CYAN vs Human GT GREEN)
    cv2.line(canvas, (RX, 426), (RX + RW, 426), (38, 48, 64), 1)
    cv2.putText(canvas, "CONTROL: V3 PRED (CYAN) vs GT (GREEN)", (RX, 444), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 255), 1, cv2.LINE_AA)

    # Left Stick / Steer Crosshair Disk (cx=966, cy=516, r=54)
    scx, scy, sr = RX + 62, 514, 52
    cv2.circle(canvas, (scx, scy), sr, (65, 80, 100), 2, cv2.LINE_AA)
    cv2.circle(canvas, (scx, scy), sr // 2, (36, 46, 60), 1, cv2.LINE_AA)
    cv2.line(canvas, (scx - sr, scy), (scx + sr, scy), (46, 58, 74), 1)
    cv2.line(canvas, (scx, scy - sr), (scx, scy + sr), (46, 58, 74), 1)

    gt_lx, gt_ly = float(gt_act16[0]), float(gt_act16[1])
    pr_lx, pr_ly = float(pred_cont[0]), float(pred_cont[1])
    gx_pt = int(scx + gt_lx * sr); gy_pt = int(scy + gt_ly * sr)
    px_pt = int(scx + pr_lx * sr); py_pt = int(scy + pr_ly * sr)
    cv2.line(canvas, (scx, scy), (gx_pt, gy_pt), (70, 245, 115), 2, cv2.LINE_AA)
    cv2.circle(canvas, (gx_pt, gy_pt), 6, (70, 245, 115), -1, cv2.LINE_AA)
    cv2.line(canvas, (scx, scy), (px_pt, py_pt), (45, 230, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (px_pt, py_pt), 5, (45, 230, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, f"LX P:{pr_lx:+.2f} G:{gt_lx:+.2f}", (RX, 585), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 232, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"LY P:{pr_ly:+.2f} G:{gt_ly:+.2f}", (RX, 602), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (185, 202, 220), 1, cv2.LINE_AA)

    # Right side of Band D: R2 Throttle & L2 Brake Twin Bars + RX/RY readout
    bx = RX + 140
    bw = 168
    pr_r2, gt_r2 = float(pred_cont[4]), float(gt_act16[4])
    pr_l2, gt_l2 = float(pred_cont[5]), float(gt_act16[5])

    cv2.putText(canvas, f"R2 GAS  P:{int(pr_r2*100):3d}% G:{int(gt_r2*100):3d}%", (bx, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (220, 235, 250), 1, cv2.LINE_AA)
    draw_bar(canvas, bx, 472, bw, 11, pr_r2, (45, 225, 255))
    draw_bar(canvas, bx, 486, bw, 11, gt_r2, (70, 240, 115))

    cv2.putText(canvas, f"L2 BRK  P:{int(pr_l2*100):3d}% G:{int(gt_l2*100):3d}%", (bx, 518), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 195, 155), 1, cv2.LINE_AA)
    draw_bar(canvas, bx, 524, bw, 11, pr_l2, (255, 95, 75))
    draw_bar(canvas, bx, 538, bw, 11, gt_l2, (70, 240, 115))

    cv2.putText(canvas, f"RX P:{float(pred_cont[2]):+.2f} G:{float(gt_act16[2]):+.2f}", (bx, 574), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 215, 232), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"RY P:{float(pred_cont[3]):+.2f} G:{float(gt_act16[3]):+.2f}", (bx, 594), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 215, 232), 1, cv2.LINE_AA)

    # Button Probabilities Strip (6 key driving/action buttons: TRI, X, CIR, SQ, R1, L1)
    btn_specs = [("TRI", 3), ("X", 0), ("CIR", 1), ("SQ", 2), ("R1", 4), ("L1", 5)]
    by0 = 616
    card_w = 58
    for bi, (blbl, bidx) in enumerate(btn_specs):
        cx0 = RX + bi * 62
        bp = float(pred_btn[bidx])
        bg = float(gt_act16[6 + bidx]) > 0.5
        cv2.rectangle(canvas, (cx0, by0), (cx0 + card_w, by0 + 46), (26, 33, 45), -1)
        # Fill from bottom proportional to predicted probability
        fh = int(round(44 * np.clip(bp, 0.0, 1.0)))
        if fh > 0:
            fcol = (255, 85, 95) if (blbl == "TRI" and bp > 0.25) else (45, 175, 225)
            cv2.rectangle(canvas, (cx0 + 1, by0 + 45 - fh), (cx0 + card_w - 1, by0 + 45), fcol, -1)
        bdr_col = (80, 255, 120) if bg else (65, 80, 100)
        cv2.rectangle(canvas, (cx0, by0), (cx0 + card_w, by0 + 46), bdr_col, 2 if bg else 1)
        cv2.putText(canvas, blbl, (cx0 + 10, by0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 250, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{int(bp*100):2d}%", (cx0 + 12, by0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 240, 255), 1, cv2.LINE_AA)

    # Footer CoreML ANE Latency Bar
    cv2.rectangle(canvas, (RX, 672), (RX + RW, 710), (20, 26, 36), -1)
    cv2.rectangle(canvas, (RX, 672), (RX + RW, 710), (50, 66, 88), 1)
    cv2.putText(
        canvas,
        f"ANE FP16: V {vis_ms:.1f} + WM {wm_ms:.1f} = {tot_ms:.1f}ms ({fps_ane:.0f}FPS)",
        (RX + 8, 696), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (115, 245, 255), 1, cv2.LINE_AA,
    )

    # =========================================================================
    # 3. BOTTOM TELEMETRY OSCILLOSCOPE (896x216, x=0..896, y=504..720)
    # =========================================================================
    OX, OY, OW, OH = 10, 512, 876, 200
    cv2.rectangle(canvas, (OX, OY), (OX + OW, OY + OH), (16, 21, 30), -1)
    cv2.rectangle(canvas, (OX, OY), (OX + OW, OY + OH), (46, 58, 76), 1)

    # Sub-chart 1 (y=528..610): Collision Risk (RED), Action Conf (CYAN), OOD Conf (PURPLE), Center Clearance (YELLOW)
    c1_y0, c1_y1 = 530, 610
    c2_y0, c2_y1 = 632, 706
    cv2.putText(canvas, "ROLLING 5s:  RISK(RED)  ACT_CONF(CYAN)  OOD(PURPLE)  CLR_C(YELLOW)", (OX + 8, 524), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 220, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, "STEER LX (-1..+1):  V3 PRED (CYAN)  vs  HUMAN GT (GREEN-WHITE)", (OX + 8, 626), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 220, 238), 1, cv2.LINE_AA)

    # Vertical 1-second gridlines (5 seconds = 5 segments)
    for g in range(1, 5):
        gx = OX + int(OW * g / 5.0)
        cv2.line(canvas, (gx, c1_y0), (gx, c1_y1), (32, 40, 54), 1)
        cv2.line(canvas, (gx, c2_y0), (gx, c2_y1), (32, 40, 54), 1)
    # 50% threshold line on Chart 1 (Risk) & 0.0 center line on Chart 2 (Steer)
    y50 = (c1_y0 + c1_y1) // 2
    for dx in range(OX + 4, OX + OW - 4, 12):
        cv2.line(canvas, (dx, y50), (min(OX + OW - 4, dx + 6), y50), (145, 55, 65), 1)
    y0_st = (c2_y0 + c2_y1) // 2
    cv2.line(canvas, (OX + 4, y0_st), (OX + OW - 4, y0_st), (55, 68, 86), 1)

    n_pts = len(hist_buf["risk"])
    max_pts = hist_buf["maxlen"]
    if n_pts >= 2:
        xs = [OX + 4 + int((OW - 8) * (k + (max_pts - n_pts)) / max(1, max_pts - 1)) for k in range(n_pts)]

        def plot_series(vals, y0, y1, vmin, vmax, col, thick=2):
            pts_arr = []
            for x_i, v in zip(xs, vals):
                f = float(np.clip((v - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0))
                y_i = int(round(y1 - f * (y1 - y0)))
                pts_arr.append([x_i, y_i])
            cv2.polylines(canvas, [np.array(pts_arr, dtype=np.int32)], False, col, thick, cv2.LINE_AA)

        plot_series(hist_buf["clr_c"], c1_y0, c1_y1, 0.0, 1.0, (250, 220, 65), 1)
        plot_series(hist_buf["ood_conf"], c1_y0, c1_y1, 0.0, 1.0, (175, 130, 255), 1)
        plot_series(hist_buf["act_conf"], c1_y0, c1_y1, 0.0, 1.0, (55, 225, 255), 2)
        plot_series(hist_buf["risk"], c1_y0, c1_y1, 0.0, 1.0, (255, 55, 65), 2)

        # Steer LX GT vs Pred
        plot_series(hist_buf["gt_lx"], c2_y0, c2_y1, -1.0, 1.0, (145, 250, 170), 2)
        plot_series(hist_buf["pr_lx"], c2_y0, c2_y1, -1.0, 1.0, (45, 230, 255), 2)

        # Rolling window LX MAE readout
        lx_mae_win = float(np.mean(np.abs(np.array(hist_buf["pr_lx"]) - np.array(hist_buf["gt_lx"]))))
        cv2.putText(canvas, f"5s LX MAE: {lx_mae_win:.3f}", (OX + OW - 140, 626), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 245, 255), 1, cv2.LINE_AA)

    return canvas


def load_models(coreml_dir: str, pt_dir: str):
    vis_ml = ct.models.MLModel(os.path.join(coreml_dir, "VisionV3_ConvNeXtFemto.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
    wm_ml = ct.models.MLModel(os.path.join(coreml_dir, "WorldModelV3_EgoMemory_RoPE.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
    intent_bank = json.load(open(os.path.join(coreml_dir, "intent_bank_clip512.json")))

    # Load training-only SharedLatentDecoderV3 from vision_v3_best.pt for t+1 predicted frame rendering
    dec_device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    v_ck = torch.load(os.path.join(pt_dir, "vision_v3_best.pt"), map_location="cpu", weights_only=False)
    v_sd = v_ck["model"] if isinstance(v_ck, dict) and "model" in v_ck else v_ck
    dec_sd = {k[len("shared_decoder."):]: v for k, v in v_sd.items() if k.startswith("shared_decoder.")}
    decoder = SharedLatentDecoderV3(WM_CH).to(dec_device).eval()
    decoder.load_state_dict(dec_sd, strict=True)

    # Quick 1-frame CoreML vs PyTorch parity check on real random input
    vis_pt = VisionV3_ConvNeXtFemto(pretrained=False).eval()
    vis_pt.load_state_dict(v_sd, strict=True)
    x_test = np.random.default_rng(7).random((1, 3, IMG_H, IMG_W), dtype=np.float32)
    with torch.no_grad():
        po = vis_pt(torch.from_numpy(x_test), run_decoder=False)
    co = vis_ml.predict({"image": x_test})
    parity = {
        "z_wm_mae": round(float(np.abs(co["z_wm"] - po["z_wm"].numpy()).mean()), 6),
        "depth_mae": round(float(np.abs(co["depth"] - po["depth"].numpy()).mean()), 6),
    }
    del vis_pt
    return vis_ml, wm_ml, intent_bank, decoder, dec_device, parity


def run_video_hud(
    dataset_dir: str,
    out_mp4: str,
    clip_title: str,
    start_sec: float,
    end_sec: float,
    val_heldout_start_sec: float,
    vis_ml,
    wm_ml,
    intent_bank: dict,
    decoder: SharedLatentDecoderV3,
    dec_device: torch.device,
    stride: int = 2,
):
    print(f"\n[RenderHUD] Starting {clip_title}: {os.path.basename(dataset_dir)} ({start_sec:.1f}s..{end_sec:.1f}s, stride={stride}) -> {out_mp4}", flush=True)
    actions_rows = [json.loads(x) for x in open(os.path.join(dataset_dir, "actions.jsonl")) if x.strip()]
    cap = cv2.VideoCapture(os.path.join(dataset_dir, "frames.mp4"))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_fps = src_fps / float(stride)
    dt_step = 1.0 / out_fps

    i_start = max(0, int(round(start_sec * src_fps)))
    i_end = min(total_src, int(round(end_sec * src_fps))) if end_sec > 0 else total_src
    dur_sec = (i_end - i_start) / src_fps

    # Pre-decode sequential frames needed (0..i_end) cleanly to avoid FFmpeg random-seek artifacts
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"avc1"), out_fps, (1280, 720))
    if not writer.isOpened():
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (1280, 720))

    # Rolling temporal buffers (8-frame history for WorldModelV3)
    z_hist = collections.deque(maxlen=8)
    a_hist_q = collections.deque(maxlen=8)
    t_hist_q = collections.deque(maxlen=8)
    rx_3s_q = collections.deque(maxlen=int(round(3.0 * out_fps)))
    ego_mem = LiveEgoMemoryPool()

    # Rolling 5s oscilloscope buffer (125 frames @ 25 FPS)
    osc_len = int(round(5.0 * out_fps))
    hist_buf = {
        "maxlen": osc_len,
        "risk": collections.deque(maxlen=osc_len),
        "act_conf": collections.deque(maxlen=osc_len),
        "ood_conf": collections.deque(maxlen=osc_len),
        "clr_c": collections.deque(maxlen=osc_len),
        "gt_lx": collections.deque(maxlen=osc_len),
        "pr_lx": collections.deque(maxlen=osc_len),
    }

    # Pre-warm CoreML models (3 iterations so measured latency excludes one-time ANE compile)
    dummy_im = np.zeros((1, 3, IMG_H, IMG_W), dtype=np.float32)
    for _ in range(3):
        vis_ml.predict({"image": dummy_im})

    prev_act16 = np.zeros((ACT_DIM,), dtype=np.float32)
    prev_z_next_pred = None
    prev_pred_next_144 = None
    prev_raw_144 = None

    records = []
    vis_ms_list, wm_ms_list = [], []
    # Keep snapshots of candidate keyframe indices -> we store small score tuples and re-save best rendered frames cleanly
    best_candidates = {}  # key -> (score, frame_idx, rgb_hud_copy)

    def maybe_update_cand(key: str, score: float, rec_idx: int, hud_rgb: np.ndarray):
        if key not in best_candidates or score > best_candidates[key][0]:
            best_candidates[key] = (score, rec_idx, hud_rgb.copy())

    t0_wall = time.time()
    out_count = 0
    for fi in range(i_end):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        if fi < i_start or ((fi - i_start) % stride != 0):
            continue

        raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_cur = (fi - i_start) / src_fps
        t_abs = fi / src_fps
        row = actions_rows[min(fi, len(actions_rows) - 1)]
        gt_act16 = action19_to_act16(row.get("action", []))

        # 1. VisionV3 CoreML FP16 on M4 ANE
        im_288 = cv2.resize(raw_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        x_in = (im_288.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        tv0 = time.perf_counter()
        vo = vis_ml.predict({"image": x_in})
        vis_ms = (time.perf_counter() - tv0) * 1000.0
        vis_ms_list.append(vis_ms)

        z_wm = np.asarray(vo["z_wm"][0], dtype=np.float32)               # [64, 18, 32]
        sem_cls = np.argmax(vo["sem_logits"][0], axis=0).astype(np.uint8) # [144, 256]
        depth_144 = np.clip(np.asarray(vo["depth"][0, 0], dtype=np.float32), 0.0, 1.0)
        det_hm_logits = np.asarray(vo["det_hm_logits"][0], dtype=np.float32)
        det_wh = np.asarray(vo["det_wh"][0], dtype=np.float32)
        state13_prob = sigmoid_np(np.asarray(vo["game_state_logits"][0], dtype=np.float32))
        qte_logits = np.asarray(vo["qte_logits"][0], dtype=np.float32)
        qte_exp = np.exp(qte_logits - qte_logits.max())
        qte_prob = qte_exp / max(1e-6, qte_exp.sum())
        cam_pose = np.asarray(vo["cam_pose"][0], dtype=np.float32)

        # Decode CenterNet boxes & L/C/R depth clearance
        boxes = decode_centernet_boxes(det_hm_logits, det_wh, depth_144, conf_thr=0.28, max_boxes=12)
        lcr = compute_lcr_clearance(depth_144)

        # Live World OOD Confidence (bidirectional surprise: observed z_wm[t] vs prev step's z_next_pred[t-1])
        cur_raw_144 = cv2.resize(raw_rgb, (SEM_W, SEM_H), interpolation=cv2.INTER_AREA)
        if prev_z_next_pred is not None:
            z_surp = float(np.abs(z_wm - prev_z_next_pred).mean())
            ood_conf = float(math.exp(-2.5 * z_surp))
            mse_p = float(np.mean((prev_pred_next_144.astype(np.float32) / 255.0 - cur_raw_144.astype(np.float32) / 255.0) ** 2))
            pred_next_psnr = float(-10.0 * math.log10(max(1e-8, mse_p)))
            mse_c = float(np.mean((prev_raw_144.astype(np.float32) / 255.0 - cur_raw_144.astype(np.float32) / 255.0) ** 2))
            copy_psnr = float(-10.0 * math.log10(max(1e-8, mse_c)))
        else:
            z_surp = 0.0
            ood_conf = 1.0
            pred_next_psnr = 30.0
            copy_psnr = 30.0

        # Update causal 8-frame history (a_hist strictly uses prev_act16 = a[t-1]!)
        z_hist.append(z_wm)
        a_hist_q.append(prev_act16.copy())
        t_hist_q.append(t_cur)
        rx_3s_q.append(float(prev_act16[2]) * dt_step)

        pad_n = 8 - len(z_hist)
        z_seq = np.stack([z_hist[0]] * pad_n + list(z_hist), axis=0)[None, ...].astype(np.float32)
        a_hist = np.stack([np.zeros((ACT_DIM,), dtype=np.float32)] * pad_n + list(a_hist_q), axis=0)[None, ...].astype(np.float32)
        dt_arr = np.array([min(2.0, max(0.0, t_cur - tj)) for tj in ([t_hist_q[0]] * pad_n + list(t_hist_q))], dtype=np.float32)[None, ...]
        vm = np.array([0.0] * pad_n + [1.0] * len(z_hist), dtype=np.float32)[None, ...]
        rc_t, rs_t = compute_continuous_rope(torch.from_numpy(dt_arr), head_dim=64)
        rope_cos = rc_t.numpy().astype(np.float32)
        rope_sin = rs_t.numpy().astype(np.float32)

        # Causal exogenous intent & 4D nav_hint + live 32-Slot EgoMemory
        in_veh = float(state13_prob[3]) > 0.45
        intent_key = "drive_straight" if in_veh else "walk_explore"
        ivec = np.asarray(intent_bank[intent_key], dtype=np.float32)[None, :]
        spin_rate = float(np.clip(sum(rx_3s_q) / 2.0, -1.0, 1.0))
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav_hint = np.array([[0.0, float(cam_pose[0]), spin_rate, loop_alert]], dtype=np.float32)
        dt_next = np.array([[dt_step]], dtype=np.float32)
        mem_slots, mem_mask, mem_active = ego_mem.step(
            t_cur, dt_step, float(prev_act16[2]), float(cam_pose[0]), boxes, z_wm, query_cls=0,
        )

        # 2. WorldModelV3 CoreML FP16 on M4 ANE
        tw0 = time.perf_counter()
        wo = wm_ml.predict({
            "z_seq": z_seq, "a_hist": a_hist, "dt_seq": dt_arr,
            "rope_cos": rope_cos, "rope_sin": rope_sin, "valid_mask": vm,
            "intent_vec": ivec, "nav_hint": nav_hint, "dt_next": dt_next,
            "obj_mem_slots": mem_slots, "obj_mem_mask": mem_mask,
        })
        wm_ms = (time.perf_counter() - tw0) * 1000.0
        wm_ms_list.append(wm_ms)

        pred_cont = np.asarray(wo["act_cont"][0], dtype=np.float32)
        pred_btn = np.asarray(wo["btn_prob_cal"][0], dtype=np.float32)
        act_conf = float(wo["act_conf"][0, 0])
        risk_prob = float(wo["risk_prob_cal"][0, 0])
        stuck_prob = float(sigmoid_np(np.asarray(wo["stuck_logit"][0, 0], dtype=np.float32)))
        traj5 = np.asarray(wo["traj5"][0], dtype=np.float32)
        z_next_pred = np.asarray(wo["z_next_pred"][0], dtype=np.float32)
        mem_b = np.asarray(wo["mem_target_bearing"][0], dtype=np.float32)
        mem_bearing_deg = math.degrees(math.atan2(float(mem_b[0]), float(mem_b[1])))
        mem_hit_prob = float(wo["mem_hit_prob"][0, 0])

        # Decode V3 Predicted Next-Frame (t+1) on MPS via training-only SharedLatentDecoderV3!
        with torch.no_grad():
            z_t = torch.from_numpy(z_next_pred).unsqueeze(0).to(dec_device)
            rgb_next_t = decoder(z_t)[0].float().clamp(0.0, 1.0)
            pred_next_144 = np.ascontiguousarray((rgb_next_t.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))

        # Update rolling 5s oscilloscope
        hist_buf["risk"].append(risk_prob)
        hist_buf["act_conf"].append(act_conf)
        hist_buf["ood_conf"].append(ood_conf)
        hist_buf["clr_c"].append(lcr[1])
        hist_buf["gt_lx"].append(float(gt_act16[0]))
        hist_buf["pr_lx"].append(float(pred_cont[0]))

        is_val_ho = (val_heldout_start_sec > 0.0 and t_abs >= val_heldout_start_sec)
        hud_rgb = render_hud_frame(
            raw_rgb=raw_rgb, sem_cls=sem_cls, depth_144=depth_144, pred_next_144=pred_next_144,
            boxes=boxes, traj5=traj5, state13_prob=state13_prob, qte_prob=qte_prob,
            cam_pose=cam_pose, risk_prob=risk_prob, stuck_prob=stuck_prob,
            act_conf=act_conf, ood_conf=ood_conf, pred_cont=pred_cont, pred_btn=pred_btn,
            gt_act16=gt_act16, mem_active=mem_active, mem_hit_prob=mem_hit_prob,
            mem_bearing_deg=mem_bearing_deg, lcr=lcr, pred_next_psnr=pred_next_psnr,
            vis_ms=vis_ms, wm_ms=wm_ms, hist_buf=hist_buf,
            clip_title=clip_title, t_sec=t_cur, dur_sec=dur_sec, is_val_heldout=is_val_ho,
        )
        writer.write(cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR))

        # Track candidate keyframes (after 2.5s warmup so oscilloscope has curves!)
        if out_count >= 65:
            lx_err = abs(float(pred_cont[0]) - float(gt_act16[0]))
            # 1. Clean normal driving (low risk, moving, good alignment, >=1 box)
            if risk_prob < 0.15 and float(gt_act16[4]) > 0.5 and lcr[1] > 0.50 and len(boxes) >= 1:
                maybe_update_cand("normal_driving", (1.0 - lx_err) + 0.2 * min(len(boxes), 3) + 0.3 * lcr[1], out_count, hud_rgb)
            # 2. High-risk pre-collision warning spike
            maybe_update_cand("high_risk", risk_prob + (0.15 if len(boxes) >= 1 else 0.0), out_count, hud_rgb)
            # 3. Close obstacle / collision moment (minimum center clearance with active risk/boxes)
            maybe_update_cand("close_obstacle", (1.0 - lcr[1]) + 0.5 * risk_prob + (0.2 if float(gt_act16[5]) > 0.3 else 0.0), out_count, hud_rgb)
            # 4. Held-out Val crash recovery / reverse (L2 > 0.4)
            if float(gt_act16[5]) > 0.40:
                maybe_update_cand("recovery_reverse", float(gt_act16[5]) + (0.8 if is_val_ho else 0.0) + 0.4 * risk_prob, out_count, hud_rgb)
            # 5. Multi-object city driving with turn
            if len(boxes) >= 2 and abs(float(gt_act16[0])) > 0.15:
                maybe_update_cand("city_traffic", len(boxes) + abs(float(gt_act16[0])) + (1.0 - lx_err), out_count, hud_rgb)
            # 6. Lowest confidence / OOD moment
            maybe_update_cand("low_conf_ood", -(0.5 * act_conf + 0.5 * ood_conf), out_count, hud_rgb)

        # Record frame metrics for Red-Team statistical audit
        records.append({
            "frame_out": out_count,
            "src_frame": fi,
            "t_sec": round(t_cur, 3),
            "t_abs_sec": round(t_abs, 3),
            "is_val_heldout": is_val_ho,
            "risk_prob": round(risk_prob, 4),
            "stuck_prob": round(stuck_prob, 4),
            "act_conf": round(act_conf, 4),
            "ood_conf": round(ood_conf, 4),
            "z_surp": round(z_surp, 4),
            "clr_l": round(lcr[0], 3),
            "clr_c": round(lcr[1], 3),
            "clr_r": round(lcr[2], 3),
            "n_boxes": len(boxes),
            "in_veh_prob": round(float(state13_prob[3]), 4),
            "cam_pitch": round(float(cam_pose[0]), 3),
            "mem_active": mem_active,
            "mem_hit_prob": round(mem_hit_prob, 3),
            "pred_next_psnr": round(pred_next_psnr, 2),
            "copy_psnr": round(copy_psnr, 2),
            "pred_lx": round(float(pred_cont[0]), 4),
            "gt_lx": round(float(gt_act16[0]), 4),
            "pred_r2": round(float(pred_cont[4]), 4),
            "gt_r2": round(float(gt_act16[4]), 4),
            "pred_l2": round(float(pred_cont[5]), 4),
            "gt_l2": round(float(gt_act16[5]), 4),
            "pred_tri": round(float(pred_btn[3]), 4),
            "gt_tri": round(float(gt_act16[9]), 1),
            "vis_ms": round(vis_ms, 2),
            "wm_ms": round(wm_ms, 2),
        })

        # Advance strictly causal previous state
        prev_act16 = gt_act16.copy()
        prev_z_next_pred = z_next_pred
        prev_pred_next_144 = pred_next_144
        prev_raw_144 = cur_raw_144
        out_count += 1
        if out_count % 400 == 0:
            print(f"  [{clip_title}] rendered {out_count} frames ({t_cur:.1f}s/{dur_sec:.1f}s) | ANE p50={np.median(vis_ms_list)+np.median(wm_ms_list):.2f}ms", flush=True)

    cap.release()
    writer.release()
    elapsed = time.time() - t0_wall

    # Compute rich aggregate analytics for Red-Team & User Report
    risk_arr = np.array([r["risk_prob"] for r in records], dtype=np.float32)
    ac_arr = np.array([r["act_conf"] for r in records], dtype=np.float32)
    ood_arr = np.array([r["ood_conf"] for r in records], dtype=np.float32)
    clr_c_arr = np.array([r["clr_c"] for r in records], dtype=np.float32)
    plx = np.array([r["pred_lx"] for r in records], dtype=np.float32)
    glx = np.array([r["gt_lx"] for r in records], dtype=np.float32)
    pr2 = np.array([r["pred_r2"] for r in records], dtype=np.float32)
    gr2 = np.array([r["gt_r2"] for r in records], dtype=np.float32)
    pl2 = np.array([r["pred_l2"] for r in records], dtype=np.float32)
    gl2 = np.array([r["gt_l2"] for r in records], dtype=np.float32)
    p_psnr = np.array([r["pred_next_psnr"] for r in records[1:]], dtype=np.float32)
    c_psnr = np.array([r["copy_psnr"] for r in records[1:]], dtype=np.float32)
    mov_m = (c_psnr < 28.0)

    act_err = (np.abs(plx - glx) + np.abs(pr2 - gr2) + np.abs(pl2 - gl2)) / 3.0
    conf_err_corr = float(np.corrcoef(ac_arr, act_err)[0, 1]) if (np.std(ac_arr) > 1e-6 and np.std(act_err) > 1e-6) else 0.0
    active_steer = (np.abs(glx) > 0.20)
    steer_sign_acc = float(((plx[active_steer] * glx[active_steer]) > 0).mean()) if active_steer.any() else 0.0

    # Identify human heavy-brake/reverse events (L2 > 0.4 for >= 5 frames) & check V3 risk lead time!
    brake_events = []
    in_ev = False
    ev_start = 0
    for idx_r, r in enumerate(records):
        if r["gt_l2"] > 0.4 and not in_ev:
            in_ev = True; ev_start = idx_r
        elif (r["gt_l2"] <= 0.2 or idx_r == len(records) - 1) and in_ev:
            if (idx_r - ev_start) >= 5:
                # Look in [ev_start - 50 .. ev_start + 15] (-2.0s to +0.6s around brake/reverse onset)
                w0 = max(0, ev_start - 50)
                w1 = min(len(records), ev_start + 15)
                win_risk = risk_arr[w0:w1]
                win_clr = clr_c_arr[w0:w1]
                pk_rel = int(np.argmax(win_risk))
                lead_sec = (ev_start - (w0 + pk_rel)) * dt_step
                brake_events.append({
                    "onset_t_sec": round(records[ev_start]["t_sec"], 2),
                    "dur_sec": round((idx_r - ev_start) * dt_step, 2),
                    "peak_risk_around_onset": round(float(win_risk.max()), 4),
                    "peak_risk_lead_sec": round(float(lead_sec), 2),
                    "min_clr_c_around_onset": round(float(win_clr.min()), 3),
                })
            in_ev = False

    summary = {
        "clip_title": clip_title,
        "dataset": os.path.basename(dataset_dir),
        "out_mp4": out_mp4,
        "file_size_mb": round(os.path.getsize(out_mp4) / (1024 * 1024), 2),
        "rendered_frames": out_count,
        "fps": round(out_fps, 2),
        "duration_sec": round(out_count / out_fps, 2),
        "wall_render_sec": round(elapsed, 2),
        "latency_ms": {
            "vision_p50": round(float(np.percentile(vis_ms_list, 50)), 2),
            "wm_p50": round(float(np.percentile(wm_ms_list, 50)), 2),
            "total_p50": round(float(np.percentile(np.array(vis_ms_list) + np.array(wm_ms_list), 50)), 2),
            "total_p95": round(float(np.percentile(np.array(vis_ms_list) + np.array(wm_ms_list), 95)), 2),
        },
        "collision_risk": {
            "mean": round(float(risk_arr.mean()), 4),
            "p95": round(float(np.percentile(risk_arr, 95)), 4),
            "max": round(float(risk_arr.max()), 4),
            "pct_ge_025": round(float((risk_arr >= 0.25).mean() * 100.0), 2),
            "pct_ge_050": round(float((risk_arr >= 0.50).mean() * 100.0), 2),
            "brake_reverse_events": brake_events,
        },
        "confidence": {
            "act_conf_mean": round(float(ac_arr.mean()), 4),
            "act_conf_min": round(float(ac_arr.min()), 4),
            "act_conf_err_corr": round(conf_err_corr, 4),
            "ood_conf_mean": round(float(ood_arr.mean()), 4),
            "ood_conf_min": round(float(ood_arr.min()), 4),
        },
        "control_vs_human_gt": {
            "lx_mae": round(float(np.abs(plx - glx).mean()), 4),
            "r2_mae": round(float(np.abs(pr2 - gr2).mean()), 4),
            "l2_mae": round(float(np.abs(pl2 - gl2).mean()), 4),
            "steer_sign_acc_gt020": round(steer_sign_acc, 4),
            "tri_pred_mean": round(float(np.mean([r["pred_tri"] for r in records])), 4),
            "tri_false_trig_pct": round(float(np.mean([(r["pred_tri"] > 0.5 and r["gt_tri"] < 0.5) for r in records]) * 100.0), 2),
        },
        "dynamics_moving_lt28db": {
            "n_moving_frames": int(mov_m.sum()),
            "pred_next_psnr_mean": round(float(p_psnr[mov_m].mean()) if mov_m.any() else 0.0, 2),
            "copy_psnr_mean": round(float(c_psnr[mov_m].mean()) if mov_m.any() else 0.0, 2),
            "psnr_gain_over_copy": round(float(p_psnr[mov_m].mean() - c_psnr[mov_m].mean()) if mov_m.any() else 0.0, 2),
        },
        "perception": {
            "mean_boxes_per_frame": round(float(np.mean([r["n_boxes"] for r in records])), 2),
            "pct_frames_with_boxes": round(float(np.mean([r["n_boxes"] > 0 for r in records]) * 100.0), 1),
            "mean_in_veh_prob": round(float(np.mean([r["in_veh_prob"] for r in records])), 4),
            "mean_clr_c": round(float(clr_c_arr.mean()), 3),
        },
        "frames": records,
    }
    print(f"[RenderHUD DONE] {clip_title} ({elapsed:.1f}s) -> {out_mp4} ({summary['file_size_mb']} MB) | ANE={summary['latency_ms']['total_p50']}ms | Risk max={summary['collision_risk']['max']} | MovGain={summary['dynamics_moving_lt28db']['psnr_gain_over_copy']:+.2f}dB", flush=True)
    return summary, best_candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coreml-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/coreml_v3")
    ap.add_argument("--pt-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_offline_driving_hud")
    ap.add_argument("--downloads-dir", default="/Users/hsucw/Downloads/V3_Offline_Driving_HUD")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    kf_dir = os.path.join(args.out_dir, "keyframes")
    os.makedirs(kf_dir, exist_ok=True)

    vis_ml, wm_ml, intent_bank, decoder, dec_device, parity = load_models(args.coreml_dir, args.pt_dir)
    print(f"[Init] Loaded V3 CoreML M4 ANE + SharedLatentDecoderV3 ({dec_device}) | CoreML-vs-PT parity={parity}", flush=True)

    ds1 = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets/20261223_204033_GTA6操作_2040＿撞車回覆"
    ds2 = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets/20261218_080218_開車示範_0802"

    mp4_1 = os.path.join(args.out_dir, "v3_hud_01_crash_recovery_2040.mp4")
    mp4_2 = os.path.join(args.out_dir, "v3_hud_02_city_driving_0802.mp4")

    # Video 1: Full 104.0s of 204033 Crash & Recovery (85s..104s is held-out Val!)
    sum1, cand1 = run_video_hud(
        ds1, mp4_1, "V3 | Crash&Recov 2040",
        start_sec=0.0, end_sec=104.0, val_heldout_start_sec=85.0,
        vis_ml=vis_ml, wm_ml=wm_ml, intent_bank=intent_bank, decoder=decoder, dec_device=dec_device, stride=2,
    )
    # Video 2: 45.0s richest pure city driving window (28s..73s) of 0802
    sum2, cand2 = run_video_hud(
        ds2, mp4_2, "V3 | City Driving 0802",
        start_sec=28.0, end_sec=73.0, val_heldout_start_sec=-1.0,
        vis_ml=vis_ml, wm_ml=wm_ml, intent_bank=intent_bank, decoder=decoder, dec_device=dec_device, stride=2,
    )

    # Save 6 representative diagnostic keyframes
    kf_map = [
        ("01_normal_driving.png",          cand1.get("normal_driving") or cand2.get("normal_driving"), "Normal driving: low risk, clean SemSeg/Depth & steering alignment"),
        ("02_high_risk_pre_collision.png", cand1.get("high_risk"),      "Peak collision risk alert in Crash & Recovery (204033)"),
        ("03_close_obstacle_collision.png",cand1.get("close_obstacle"), "Close obstacle / collision moment (minimum center depth clearance)"),
        ("04_crash_recovery_reverse.png",  cand1.get("recovery_reverse"), "Held-out Val crash recovery / L2 reverse maneuver (204033)"),
        ("05_city_driving_traffic.png",    cand2.get("city_traffic") or cand2.get("normal_driving"), "City driving with multi-object detections & turn (0802)"),
        ("06_low_confidence_ood.png",      cand1.get("low_conf_ood") or cand2.get("low_conf_ood"), "Lowest confidence / highest World OOD surprise moment"),
    ]
    saved_kfs = []
    for fname, item, desc in kf_map:
        if item is not None:
            sc, fidx, rgb_img = item
            fp = os.path.join(kf_dir, fname)
            cv2.imwrite(fp, cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR))
            saved_kfs.append({"file": fp, "frame_out": fidx, "score": round(float(sc), 4), "caption": desc})
            print(f"  Saved keyframe: {fp} (frame={fidx})", flush=True)

    tz = datetime.timezone(datetime.timedelta(hours=8))
    metrics_all = {
        "generated_taipei": datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M UTC+8"),
        "coreml_vs_pytorch_parity": parity,
        "keyframes": saved_kfs,
        "videos": [sum1, sum2],
    }
    met_path = os.path.join(args.out_dir, "v3_hud_metrics.json")
    with open(met_path, "w") as f:
        json.dump(metrics_all, f, indent=2)
    print(f"[Metrics] Saved -> {met_path}", flush=True)

    # Copy final MP4s to ~/Downloads/V3_Offline_Driving_HUD/
    if args.downloads_dir:
        os.makedirs(args.downloads_dir, exist_ok=True)
        for src in [mp4_1, mp4_2]:
            dst = os.path.join(args.downloads_dir, os.path.basename(src))
            shutil.copy2(src, dst)
            print(f"[Downloads] Copied -> {dst}", flush=True)


if __name__ == "__main__":
    main()
