#!/usr/bin/env python3
"""
PS5 AI Studio — HD 1280x720 VisionV31 Model Diagnostic HUD Overlay Renderer.

STRICT ISOLATION:
- Reads clean 0%-HUD 30 FPS CFR MP4 + aligned .actions.jsonl READ-ONLY.
- Writes ONLY to hud_review/ (NEVER modifies or overwrites any 0%-HUD training data!).
- Runs VisionV31_ConvNeXtFemto.mlmodelc on Apple M4 Neural Engine (CPU_AND_NE) per frame,
  overlays Depth heatmap, RoadSeg green mask, upperHoodLCR, Stage-2 poleProx9 9-bin hazard bars,
  rawNeuralRiskProb gauge + red warning border (>=0.45), mlAct vs fsmAction cockpit,
  and outputs a quantitative JSON summary of suspected model misleads.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_COREML = PROJECT_ROOT / "world_model" / "v33_trained" / "coreml_v33" / "VisionV31_ConvNeXtFemto.mlmodelc"
DEFAULT_OUT_DIR = SCRIPT_DIR / "hud_review"


def _ensure_v40_venv() -> None:
    try:
        import coremltools  # noqa: F401
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get("PS5_HUD_DIAG_REEXEC") == "1":
        return
    venv_py = PROJECT_ROOT / "world_model" / ".venv_v40" / "bin" / "python"
    if venv_py.exists() and os.access(venv_py, os.X_OK):
        os.environ["PS5_HUD_DIAG_REEXEC"] = "1"
        os.execv(str(venv_py), [str(venv_py), *sys.argv])


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v)) if math.isfinite(v) else lo


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def load_actions_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception:
                continue
    return rows


class NativeParityMinimapOdometer:
    """Exact Stage-3 Swift V3MinimapOdometer parity: 32x18 ROI [0.03..0.21, 0.78..0.94] rolling 0.5s max + 0.5s anchor."""

    def __init__(self) -> None:
        self.prev: Optional[Any] = None
        self.nz_window: deque = deque()
        self.anchors: deque = deque()

    def step(self, bgr_frame: Any, t_sec: float) -> float:
        import cv2
        import numpy as np

        h, w = bgr_frame.shape[:2]
        x0 = max(0, min(w - 2, int(round(w * 0.03))))
        y0 = max(0, min(h - 2, int(round(h * 0.78))))
        x1 = max(x0 + 2, min(w, int(round(w * 0.21))))
        y1 = max(y0 + 2, min(h, int(round(h * 0.94))))
        roi = bgr_frame[y0:y1, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        grid = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)

        adj_diff = 0.0
        if self.prev is not None:
            adj_diff = float(np.mean(np.abs(grid - self.prev)))
        self.prev = grid

        while self.nz_window and (t_sec - self.nz_window[0][0]) > 0.50:
            self.nz_window.popleft()
        if adj_diff >= 0.05:
            self.nz_window.append((t_sec, adj_diff))
        rolling_max = max((d for _, d in self.nz_window), default=0.0)

        anchor_diff = 0.0
        best_ref = None
        best_err = 1e9
        for ats, agrid in self.anchors:
            age = t_sec - ats
            if 0.40 <= age <= 0.90:
                err = abs(age - 0.55)
                if err < best_err:
                    best_err = err
                    best_ref = agrid
        if best_ref is not None:
            anchor_diff = float(np.mean(np.abs(grid - best_ref)))

        if not self.anchors or (t_sec - self.anchors[-1][0]) >= 0.25:
            self.anchors.append((t_sec, grid.copy()))
            while self.anchors and (t_sec - self.anchors[0][0]) > 1.25:
                self.anchors.popleft()

        return min(100.0, max(rolling_max, anchor_diff))


def analyze_vision_outputs(depth_hw: Any, sem_chw: Any) -> Dict[str, Any]:
    """Exact Swift WorldModelV3Pipeline parity for upperHoodLCR, corridorDepth9, corridorRoad9, poleProx9, pillarCenterProx, and RoadSeg leak check."""
    import numpy as np

    h, w = depth_hw.shape
    depth = np.clip(np.nan_to_num(depth_hw.astype(np.float32), nan=0.0), 0.0, 1.0)

    # Exact 8-class softmax for roadProb (class 2) and argmax class
    sem = sem_chw[:8].astype(np.float32)
    sem_max = np.max(sem, axis=0, keepdims=True)
    sem_exp = np.exp(np.clip(sem - sem_max, -20.0, 0.0))
    sem_prob = sem_exp / np.maximum(np.sum(sem_exp, axis=0, keepdims=True), 1e-6)
    sem_cls = np.argmax(sem, axis=0)
    road_prob = sem_prob[2]

    # 1. upperHoodLCR (y in [30%..55%], x in [10..37), [37..63), [63..90))
    uy0, uy1 = int(h * 0.30), int(h * 0.55)
    ux = [int(w * 0.10), int(w * 0.37), int(w * 0.63), int(w * 0.90)]
    u_lcr: List[float] = []
    for k in range(3):
        patch = depth[uy0:uy1:2, ux[k]:ux[k + 1]:2]
        u_lcr.append(float(_clamp(1.0 - float(np.percentile(patch, 85)), 0.0, 1.0)) if patch.size else 0.85)

    # 2. corridorDepth9 & corridorRoad9 (x in [5%..95%])
    cx0, cx1 = int(w * 0.05), int(w * 0.95)
    cspan = cx1 - cx0
    ry0, ry1 = int(h * 0.38), int(h * 0.78)
    mini_x, mini_y = int(w * 0.24), int(h * 0.68)
    corridor_depth9: List[float] = []
    corridor_road9: List[float] = []
    for b in range(9):
        bx0 = cx0 + (b * cspan) // 9
        bx1 = max(bx0 + 1, cx0 + ((b + 1) * cspan) // 9)
        dp = depth[uy0:uy1:2, bx0:bx1:2]
        corridor_depth9.append(float(_clamp(1.0 - float(np.percentile(dp, 85)), 0.0, 1.0)) if dp.size else 0.85)

        sc = sem_cls[ry0:ry1:2, bx0:bx1:2]
        ys = np.arange(ry0, ry1, 2)[:, None]
        xs = np.arange(bx0, bx1, 2)[None, :]
        valid = ~((xs < mini_x) & (ys >= mini_y))
        tot = int(np.count_nonzero(valid))
        if tot > 0:
            vcls = sc[valid]
            r_f = float(np.count_nonzero(vcls == 2)) / tot
            v_f = float(np.count_nonzero(vcls == 3)) / tot
            o_f = float(np.count_nonzero((vcls >= 4) & (vcls <= 7))) / tot
            oth_f = float(np.count_nonzero(vcls == 0)) / tot
            corridor_road9.append(float(_clamp(r_f - 0.8 * (v_f + o_f + 0.25 * oth_f), 0.0, 1.0)))
        else:
            corridor_road9.append(0.5)

    # 3. Stage-2 poleProx9 & pillarCenterProx (y in [28%..62%], x in [10%..90%], stepX=1, roadProb < 0.35, ego SUV roof mask!)
    py0, py1 = int(h * 0.28), int(h * 0.62)
    px0, px1 = int(w * 0.10), int(w * 0.90)
    pspan = px1 - px0
    roof_y0 = int(h * 0.54)
    roof_x0, roof_x1 = int(w * 0.34), int(w * 0.66)
    cstrip_x0, cstrip_x1 = int(w * 0.42), int(w * 0.58)

    ys_p = np.arange(py0, py1, 2)[:, None]
    xs_all = np.arange(0, w)[None, :]
    sub_depth = depth[py0:py1:2, :]
    sub_roadp = road_prob[py0:py1:2, :]
    sub_cls = sem_cls[py0:py1:2, :]
    ego_roof_mask = (sub_cls == 3) & (ys_p >= roof_y0) & (xs_all >= roof_x0) & (xs_all < roof_x1)
    non_road_mask = (sub_roadp < 0.35) & (~ego_roof_mask)

    pole_prox9: List[float] = []
    for b in range(9):
        bx0 = px0 + (b * pspan) // 9
        bx1 = max(bx0 + 1, px0 + ((b + 1) * pspan) // 9)
        vals = sub_depth[:, bx0:bx1][non_road_mask[:, bx0:bx1]]
        if vals.size >= 3:
            pole_prox9.append(float(_clamp(float(np.percentile(vals, 95)), 0.0, 1.0)))
        else:
            pole_prox9.append(0.0)

    cvals = sub_depth[:, cstrip_x0:cstrip_x1][non_road_mask[:, cstrip_x0:cstrip_x1]]
    cstrip_prox = float(_clamp(float(np.percentile(cvals, 95)), 0.0, 1.0)) if cvals.size >= 3 else 0.0
    pillar_center_prox = max(pole_prox9[4], cstrip_prox)

    # 4. RoadSeg leak check: upper windshield (y in [28%..48%]) pixels marked Road (roadProb>=0.50) despite very close depth (>=0.78)
    ly0, ly1 = int(h * 0.28), int(h * 0.48)
    leak_pixels = int(np.count_nonzero((road_prob[ly0:ly1, px0:px1] >= 0.50) & (depth[ly0:ly1, px0:px1] >= 0.78)))
    leak_frac = leak_pixels / float(max(1, (ly1 - ly0) * (px1 - px0)))

    # Non-minimap roadFrac & vehFrac
    ys_f = np.arange(0, h)[:, None]
    xs_f = np.arange(0, w)[None, :]
    non_mini = ~((xs_f < mini_x) & (ys_f >= mini_y))
    nm_tot = max(1, int(np.count_nonzero(non_mini)))
    road_frac = float(np.count_nonzero((sem_cls == 2) & non_mini)) / nm_tot
    veh_frac = float(np.count_nonzero((sem_cls == 3) & non_mini)) / nm_tot

    # Full-frame non-road close pole mask for visual red contour highlight
    pole_vis_mask = np.zeros((h, w), dtype=np.uint8)
    pole_vis_mask[py0:py1:2, px0:px1] = ((non_road_mask[:, px0:px1]) & (sub_depth[:, px0:px1] >= 0.72)).astype(np.uint8)
    if py1 - py0 > 1:
        pole_vis_mask[py0 + 1 : py1 : 2, px0:px1] = pole_vis_mask[py0 : py1 - 1 : 2, px0:px1][: len(range(py0 + 1, py1, 2))]

    return {
        "depth": depth,
        "sem_cls": sem_cls,
        "road_prob": road_prob,
        "pole_vis_mask": pole_vis_mask,
        "upperHoodLCR": u_lcr,
        "corridorDepth9": corridor_depth9,
        "corridorRoad9": corridor_road9,
        "poleProx9": pole_prox9,
        "pillarCenterProx": pillar_center_prox,
        "roadSegLeakFrac": leak_frac,
        "roadFrac": road_frac,
        "vehFrac": veh_frac,
    }


def draw_hud_frame(
    bgr: Any,
    vis: Dict[str, Any],
    act_row: Dict[str, Any],
    frame_idx: int,
    total_frames: int,
    t_sec: float,
    minimap_diff: float,
    risk_hist: deque,
    vision_stuck_prob: float,
    qte_cls: int,
    mislead_flags: List[str],
) -> Any:
    """Render crystal-clear broadcast-grade 1280x720 model diagnostic HUD onto a copy of `bgr`."""
    import cv2
    import numpy as np

    H, W = bgr.shape[:2]
    out = bgr.copy()

    # --- 1. Semi-Transparent SemSeg Road (Emerald Green) + Vehicle (Amber) + Close !Road Pole/Pillar (Red) ---
    sem_cls = vis["sem_cls"]
    pole_vis = vis["pole_vis_mask"]
    sem_up = cv2.resize(sem_cls.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    pole_up = cv2.resize(pole_vis, (W, H), interpolation=cv2.INTER_NEAREST)

    # Mask out bottom-left minimap so minimap stays 100% razor-sharp!
    mini_x = int(W * 0.24)
    mini_y = int(H * 0.68)
    overlay = out.copy()
    road_mask = (sem_up == 2)
    road_mask[: int(H * 0.32), :] = False
    road_mask[mini_y:, :mini_x] = False
    overlay[road_mask] = (overlay[road_mask].astype(np.float32) * 0.74 + np.array([95, 225, 40], dtype=np.float32) * 0.26).astype(np.uint8)

    veh_mask = (sem_up == 3)
    veh_mask[: int(H * 0.26), :] = False
    veh_mask[mini_y:, :mini_x] = False
    overlay[veh_mask] = (overlay[veh_mask].astype(np.float32) * 0.86 + np.array([25, 175, 250], dtype=np.float32) * 0.14).astype(np.uint8)

    pole_m = (pole_up > 0)
    overlay[pole_m] = (overlay[pole_m].astype(np.float32) * 0.60 + np.array([50, 55, 250], dtype=np.float32) * 0.40).astype(np.uint8)
    out = overlay

    # --- 2. Windshield Corridor Box + upperHoodLCR + Stage-2 poleProx9 9-Bin Hazard Bars (Zero Overlap!) ---
    cx0, cx1 = int(W * 0.10), int(W * 0.90)
    cy0, cy1 = int(H * 0.28), int(H * 0.62)
    cv2.rectangle(out, (cx0, cy0), (cx1, cy1), (180, 210, 235), 1, cv2.LINE_AA)

    pole9 = vis["poleProx9"]
    road9 = vis["corridorRoad9"]
    span_w = cx1 - cx0
    # Place 9-bin bar cleanly below the top-left telemetry card (y<=192) & top-right Depth inset (y<=186)!
    bar_top = cy0 + 22
    bar_bot = cy0 + 62
    bar_h = bar_bot - bar_top

    # Translucent header strip behind 9-bin bars
    strip_y0 = cy0 + 2
    strip = out[strip_y0 : bar_bot + 4, cx0:cx1].copy()
    cv2.rectangle(out, (cx0, strip_y0), (cx1, bar_bot + 4), (10, 16, 28), -1)
    out[strip_y0 : bar_bot + 4, cx0:cx1] = cv2.addWeighted(
        out[strip_y0 : bar_bot + 4, cx0:cx1], 0.60, strip, 0.40, 0
    )

    for b in range(9):
        bx0 = cx0 + (b * span_w) // 9 + 3
        bx1 = cx0 + ((b + 1) * span_w) // 9 - 3
        p = _clamp(pole9[b], 0.0, 1.0)
        r = _clamp(road9[b], 0.0, 1.0)
        bh = int(round(p * (bar_h - 6)))
        col = (60, 70, 248) if p >= 0.65 else ((40, 200, 250) if p >= 0.42 else (95, 210, 115))
        cv2.rectangle(out, (bx0, bar_top), (bx1, bar_bot - 5), (28, 38, 56), -1)
        if bh > 0:
            cv2.rectangle(out, (bx0 + 1, bar_bot - 5 - bh), (bx1 - 1, bar_bot - 5), col, -1)
        # RoadSeg9 green underline
        rw = int(round(r * (bx1 - bx0)))
        cv2.rectangle(out, (bx0, bar_bot - 4), (bx0 + rw, bar_bot), (80, 235, 110), -1)
        cv2.putText(out, f"{p:.2f}", (bx0 + 6, bar_top + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 246, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"B{b}", (bx1 - 24, bar_bot - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 185, 205), 1, cv2.LINE_AA)

    # upperHoodLCR 3-sector badges right above the 9-bin bar (inside strip_y0..bar_top, 100% unobstructed!)
    u_lcr = act_row.get("upperHoodLCR") or vis["upperHoodLCR"]
    if not isinstance(u_lcr, list) or len(u_lcr) < 3:
        u_lcr = vis["upperHoodLCR"]
    uL, uC, uR = _safe_float(u_lcr[0], 0.85), _safe_float(u_lcr[1], 0.85), _safe_float(u_lcr[2], 0.85)
    for k, (lbl, val) in enumerate([("uL", uL), ("uC", uC), ("uR", uR)]):
        sx = cx0 + int((k + 0.5) * span_w / 3.0) - 58
        sy = bar_top - 6
        uc = (65, 75, 250) if val < 0.38 else ((40, 205, 250) if val < 0.62 else (95, 230, 120))
        cv2.putText(out, f"upperHood {lbl}: {val:.2f}", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.46, uc, 1, cv2.LINE_AA)

    # --- 3. Top-Right Depth Heatmap Inset (256x144 native VisionV31 resolution) ---
    depth_u8 = np.clip(vis["depth"] * 255.0, 0, 255).astype(np.uint8)
    depth_col = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    dh, dw = depth_col.shape[:2]
    # Corridor guides on depth inset
    cv2.rectangle(depth_col, (int(dw * 0.10), int(dh * 0.28)), (int(dw * 0.90), int(dh * 0.62)), (235, 245, 255), 1)
    dx0, dy0 = W - dw - 18, 36
    cv2.rectangle(out, (dx0 - 4, dy0 - 24), (dx0 + dw + 4, dy0 + dh + 4), (10, 16, 28), -1)
    cv2.rectangle(out, (dx0 - 4, dy0 - 24), (dx0 + dw + 4, dy0 + dh + 4), (70, 105, 155), 1)
    cv2.putText(out, "DEPTH [VisionV31 144x256 ANE]", (dx0 + 2, dy0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 230, 250), 1, cv2.LINE_AA)
    out[dy0 : dy0 + dh, dx0 : dx0 + dw] = depth_col

    # --- 4. Top-Left Telemetry + rawNeuralRiskProb Rolling Sparkline Card ---
    risk = _safe_float(act_row.get("rawNeuralRiskProb"), 0.0)
    s1 = str(act_row.get("s1State") or "unknown")
    mot = _safe_float(act_row.get("motionEma"), 0.0)
    rfd = _safe_float(act_row.get("rawFrameDiff"), 0.0)
    fsm_tag = str(act_row.get("fsmTag") or "")
    p_ctr = vis["pillarCenterProx"]

    tx0, ty0, tw, th = 14, 12, 420, 182
    card_bg = out[ty0 : ty0 + th, tx0 : tx0 + tw].copy()
    cv2.rectangle(out, (tx0, ty0), (tx0 + tw, ty0 + th), (9, 15, 26), -1)
    out[ty0 : ty0 + th, tx0 : tx0 + tw] = cv2.addWeighted(out[ty0 : ty0 + th, tx0 : tx0 + tw], 0.78, card_bg, 0.22, 0)
    border_c = (60, 70, 250) if risk >= 0.45 else (65, 105, 155)
    cv2.rectangle(out, (tx0, ty0), (tx0 + tw, ty0 + th), border_c, 2 if risk >= 0.45 else 1)

    cv2.putText(out, "MODEL DIAGNOSTIC HUD  (VisionV31 + Actions)", (tx0 + 10, ty0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 210, 60), 1, cv2.LINE_AA)

    # Risk gauge bar
    r_col = (55, 65, 252) if risk >= 0.45 else ((45, 200, 250) if risk >= 0.22 else (95, 225, 115))
    cv2.putText(out, f"rawNeuralRiskProb: {risk:.3f}", (tx0 + 10, ty0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, r_col, 2 if risk >= 0.45 else 1, cv2.LINE_AA)
    gx0, gy0, gx1, gy1 = tx0 + 230, ty0 + 30, tx0 + tw - 12, ty0 + 47
    cv2.rectangle(out, (gx0, gy0), (gx1, gy1), (26, 38, 58), -1)
    cv2.rectangle(out, (gx0, gy0), (gx0 + int(round(_clamp(risk, 0.0, 1.0) * (gx1 - gx0))), gy1), r_col, -1)
    t45 = gx0 + int(round(0.45 * (gx1 - gx0)))
    cv2.line(out, (t45, gy0 - 2), (t45, gy1 + 2), (255, 255, 255), 1)

    # Rolling 90-frame risk sparkline
    sx0, sy0, sx1, sy1 = tx0 + 10, ty0 + 52, tx0 + tw - 12, ty0 + 88
    cv2.rectangle(out, (sx0, sy0), (sx1, sy1), (14, 22, 36), -1)
    y45 = sy1 - int(round(0.45 * (sy1 - sy0)))
    cv2.line(out, (sx0, y45), (sx1, y45), (70, 70, 180), 1)
    if len(risk_hist) >= 2:
        pts = []
        n_rh = len(risk_hist)
        for i, rv in enumerate(risk_hist):
            px = sx0 + int(round((i / max(1, 89)) * (sx1 - sx0)))
            py = sy1 - int(round(_clamp(rv, 0.0, 1.0) * (sy1 - sy0 - 2))) - 1
            pts.append((px, py))
        for i in range(1, len(pts)):
            seg_c = (60, 70, 252) if risk_hist[i] >= 0.45 else ((45, 200, 250) if risk_hist[i] >= 0.22 else (95, 225, 115))
            cv2.line(out, pts[i - 1], pts[i], seg_c, 2, cv2.LINE_AA)

    cv2.putText(out, f"s1: {s1:11s}  tag: {fsm_tag[:22]}", (tx0 + 10, ty0 + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 238, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"mot:{mot:5.1f} rawD:{rfd:4.1f} mmD:{minimap_diff:4.1f} vStuck:{vision_stuck_prob:.2f}", (tx0 + 10, ty0 + 126), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 205, 230), 1, cv2.LINE_AA)
    cv2.putText(out, f"pillarCtr:{p_ctr:.2f} roadF:{vis['roadFrac']:.2f} vehF:{vis['vehFrac']:.2f} qte:{qte_cls}", (tx0 + 10, ty0 + 145), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 205, 230), 1, cv2.LINE_AA)

    if mislead_flags:
        badge_txt = "MISLEAD: " + " | ".join(mislead_flags[:2])
        cv2.rectangle(out, (tx0 + 8, ty0 + 153), (tx0 + tw - 8, ty0 + 176), (40, 35, 165), -1)
        cv2.putText(out, badge_txt[:46], (tx0 + 14, ty0 + 169), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 245, 245), 1, cv2.LINE_AA)
    else:
        cv2.putText(out, "MODEL ALIGNMENT: NOMINAL", (tx0 + 10, ty0 + 169), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (95, 220, 125), 1, cv2.LINE_AA)

    # --- 5. Bottom-Right mlAct vs fsmAction Cockpit Card ---
    ml = act_row.get("mlAct") if isinstance(act_row.get("mlAct"), dict) else {}
    app = act_row.get("fsmAction") if isinstance(act_row.get("fsmAction"), dict) else (act_row.get("appliedAction") if isinstance(act_row.get("appliedAction"), dict) else {})
    ml_lx = _clamp(_safe_float(ml.get("lx"), 0.0), -1.0, 1.0)
    ml_r2 = _clamp(_safe_float(ml.get("r2"), 0.0), 0.0, 1.0)
    ml_l2 = _clamp(_safe_float(ml.get("l2"), 0.0), 0.0, 1.0)
    fs_lx = _clamp(_safe_float(app.get("lx"), 0.0), -1.0, 1.0)
    fs_r2 = _clamp(_safe_float(app.get("r2"), 0.0), 0.0, 1.0)
    fs_l2 = _clamp(_safe_float(app.get("l2"), 0.0), 0.0, 1.0)
    btns = app.get("buttons") if isinstance(app.get("buttons"), list) else []

    cw, ch = 396, 154
    cx_card, cy_card = W - cw - 16, H - ch - 14
    c_bg = out[cy_card : cy_card + ch, cx_card : cx_card + cw].copy()
    cv2.rectangle(out, (cx_card, cy_card), (cx_card + cw, cy_card + ch), (9, 15, 26), -1)
    out[cy_card : cy_card + ch, cx_card : cx_card + cw] = cv2.addWeighted(out[cy_card : cy_card + ch, cx_card : cx_card + cw], 0.78, c_bg, 0.22, 0)
    cv2.rectangle(out, (cx_card, cy_card), (cx_card + cw, cy_card + ch), (70, 105, 155), 1)

    mm = int(t_sec // 60)
    ss = t_sec - mm * 60
    cv2.putText(out, f"mlAct (CYAN) vs fsmAct (GREEN)   {mm:02d}:{ss:05.2f}", (cx_card + 10, cy_card + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 238, 255), 1, cv2.LINE_AA)

    # Dual steering bars
    for row_i, (lbl, val, col) in enumerate([("ML lx ", ml_lx, (240, 210, 40)), ("FSM lx", fs_lx, (90, 230, 120))]):
        ry = cy_card + 36 + row_i * 28
        bx0, bx1 = cx_card + 74, cx_card + 260
        mid = (bx0 + bx1) // 2
        cv2.putText(out, lbl, (cx_card + 10, ry + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
        cv2.rectangle(out, (bx0, ry), (bx1, ry + 16), (26, 38, 56), -1)
        x_val = mid + int(round(val * (bx1 - mid)))
        cv2.rectangle(out, (min(mid, x_val), ry + 1), (max(mid, x_val), ry + 15), col, -1)
        cv2.line(out, (mid, ry - 2), (mid, ry + 18), (220, 230, 245), 1)
        cv2.putText(out, f"{val:+.2f}", (bx1 + 6, ry + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    # Twin R2 / L2 throttle & brake horizontal meters
    for row_i, (lbl, r2v, l2v, c_r2) in enumerate([("ML  ", ml_r2, ml_l2, (235, 200, 50)), ("FSM ", fs_r2, fs_l2, (90, 230, 120))]):
        ry = cy_card + 96 + row_i * 22
        cv2.putText(out, f"{lbl} R2:{r2v:.2f} L2:{l2v:.2f}", (cx_card + 10, ry + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (210, 225, 245), 1, cv2.LINE_AA)
        gx0 = cx_card + 175
        cv2.rectangle(out, (gx0, ry + 2), (gx0 + 95, ry + 13), (26, 38, 56), -1)
        cv2.rectangle(out, (gx0, ry + 2), (gx0 + int(round(r2v * 95)), ry + 13), c_r2, -1)
        lx0 = gx0 + 104
        cv2.rectangle(out, (lx0, ry + 2), (lx0 + 95, ry + 13), (26, 38, 56), -1)
        cv2.rectangle(out, (lx0, ry + 2), (lx0 + int(round(l2v * 95)), ry + 13), (65, 70, 250), -1)

    btn_str = ",".join(str(b) for b in btns) if btns else "none"
    cv2.putText(out, f"f:{frame_idx}/{total_frames}  btn:[{btn_str[:18]}]", (cx_card + 10, cy_card + 146), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (160, 180, 205), 1, cv2.LINE_AA)

    # --- 5b. Stage-4 Bottom-Center Card: Speed-Hallucination Dual Gauge (egoSpeed vs minimapDiff) + Dual-Band GPS Lookahead Compass ---
    has_ego = ("egoSpeed" in act_row) and (act_row.get("egoSpeed") is not None)
    has_gps_s4 = ("minimapGpsConf" in act_row) and (act_row.get("minimapGpsConf") is not None)
    if has_ego or has_gps_s4:
        ego_sp = _clamp(_safe_float(act_row.get("egoSpeed"), 0.0), 0.0, 1.0)
        mm_s4 = _safe_float(act_row.get("minimapDiff"), minimap_diff) if act_row.get("minimapDiff") is not None else minimap_diff
        stuck_p = _clamp(_safe_float(act_row.get("stuckProb"), 0.0), 0.0, 1.0)
        flow_m = max(0.0, _safe_float(act_row.get("flowMagMean"), 0.0))
        gps_c = _clamp(_safe_float(act_row.get("minimapGpsConf"), 0.0), 0.0, 1.0)
        n_st = _clamp(_safe_float(act_row.get("minimapNearSteer"), _safe_float(act_row.get("minimapNavSteer"), 0.0)), -1.0, 1.0)
        f_st = _clamp(_safe_float(act_row.get("minimapFarSteer"), n_st), -1.0, 1.0)
        t_ahd = _clamp(_safe_float(act_row.get("minimapTurnAhead"), 0.0), 0.0, 1.0)
        speed_halluc = has_ego and (ego_sp >= 0.14) and (mm_s4 < 1.2)

        # Span x=[302..856], y=[596..706] — 100% clear of minimap (x<=292) & bottom-right cockpit (x>=868)!
        bx0, by0, bw, bh = 302, H - 124, 552, 110
        s4_bg = out[by0 : by0 + bh, bx0 : bx0 + bw].copy()
        cv2.rectangle(out, (bx0, by0), (bx0 + bw, by0 + bh), (9, 15, 26), -1)
        out[by0 : by0 + bh, bx0 : bx0 + bw] = cv2.addWeighted(out[by0 : by0 + bh, bx0 : bx0 + bw], 0.78, s4_bg, 0.22, 0)
        s4_bc = (45, 110, 255) if speed_halluc else (70, 105, 155)
        cv2.rectangle(out, (bx0, by0), (bx0 + bw, by0 + bh), s4_bc, 2 if speed_halluc else 1)

        # Left sub-panel: egoSpeed vs minimapDiff Speed-Hallucination Dual Gauge
        cv2.putText(out, "STAGE-4 SPEED AUDIT (egoSpeed vs minimapDiff)", (bx0 + 10, by0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (235, 215, 65), 1, cv2.LINE_AA)
        bar_x0, bar_x1 = bx0 + 112, bx0 + 318
        # egoSpeed bar
        e_col = (50, 95, 255) if speed_halluc else (240, 200, 45)
        cv2.putText(out, f"egoSpd {ego_sp:.2f}", (bx0 + 10, by0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.41, e_col, 1, cv2.LINE_AA)
        cv2.rectangle(out, (bar_x0, by0 + 28), (bar_x1, by0 + 42), (26, 38, 56), -1)
        cv2.rectangle(out, (bar_x0, by0 + 28), (bar_x0 + int(round(ego_sp * (bar_x1 - bar_x0))), by0 + 42), e_col, -1)
        # minimapDiff bar (scaled 0..25)
        m_col = (60, 70, 250) if mm_s4 < 1.2 else (90, 230, 120)
        cv2.putText(out, f"mmDiff {mm_s4:4.1f}", (bx0 + 10, by0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.41, m_col, 1, cv2.LINE_AA)
        cv2.rectangle(out, (bar_x0, by0 + 50), (bar_x1, by0 + 64), (26, 38, 56), -1)
        cv2.rectangle(out, (bar_x0, by0 + 50), (bar_x0 + int(round(_clamp(mm_s4 / 25.0, 0.0, 1.0) * (bar_x1 - bar_x0))), by0 + 64), m_col, -1)
        cv2.putText(out, f"flow:{flow_m:.3f}  stuckP:{stuck_p:.2f}  gpsConf:{gps_c:.2f}", (bx0 + 10, by0 + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 205, 230), 1, cv2.LINE_AA)
        if speed_halluc:
            cv2.rectangle(out, (bx0 + 8, by0 + 88), (bx0 + 318, by0 + 105), (35, 65, 210), -1)
            cv2.putText(out, f"SPEED HALLUCINATION! ego={ego_sp:.2f} mmD={mm_s4:.2f}", (bx0 + 14, by0 + 101), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 250, 250), 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "SPEED ODOMETER: ALIGNED", (bx0 + 10, by0 + 101), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (95, 220, 125), 1, cv2.LINE_AA)

        # Right sub-panel: Dual-Band GPS Lookahead Arrow Compass (Near=Green, Far=Cyan, TurnAhead badge)
        cv2.line(out, (bx0 + 330, by0 + 8), (bx0 + 330, by0 + bh - 8), (55, 80, 118), 1)
        cx_g, cy_g, rad_g = bx0 + 388, by0 + 58, 36
        cv2.circle(out, (cx_g, cy_g), rad_g, (22, 34, 52), -1)
        cv2.circle(out, (cx_g, cy_g), rad_g, (80, 120, 175) if gps_c >= 0.45 else (50, 65, 90), 1, cv2.LINE_AA)
        cv2.line(out, (cx_g, cy_g - rad_g), (cx_g, cy_g + 6), (55, 75, 105), 1)
        if gps_c >= 0.35:
            # Far lookahead arrow (Cyan)
            ang_f = f_st * (math.pi * 0.45)
            fx_e = cx_g + int(round(math.sin(ang_f) * (rad_g - 3)))
            fy_e = cy_g - int(round(math.cos(ang_f) * (rad_g - 3)))
            cv2.arrowedLine(out, (cx_g, cy_g), (fx_e, fy_e), (235, 220, 50), 2, cv2.LINE_AA, tipLength=0.28)
            # Near steer arrow (Emerald)
            ang_n = n_st * (math.pi * 0.45)
            nx_e = cx_g + int(round(math.sin(ang_n) * (rad_g - 11)))
            ny_e = cy_g - int(round(math.cos(ang_n) * (rad_g - 11)))
            cv2.arrowedLine(out, (cx_g, cy_g), (nx_e, ny_e), (90, 235, 120), 2, cv2.LINE_AA, tipLength=0.32)
        cv2.putText(out, "GPS LOOKAHEAD", (bx0 + 340, by0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 220, 50), 1, cv2.LINE_AA)
        gx_t = bx0 + 434
        cv2.putText(out, f"Near: {n_st:+.2f}", (gx_t, by0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 235, 120), 1, cv2.LINE_AA)
        cv2.putText(out, f"Far : {f_st:+.2f}", (gx_t, by0 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 220, 50), 1, cv2.LINE_AA)
        ta_col = (55, 70, 250) if t_ahd >= 0.65 else ((45, 200, 250) if t_ahd >= 0.35 else (165, 185, 210))
        cv2.putText(out, f"Turn: {t_ahd:.2f}", (gx_t, by0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ta_col, 1, cv2.LINE_AA)
        if gps_c >= 0.45 and max(abs(n_st), abs(f_st)) >= 0.25:
            tgt_g = f_st if (t_ahd >= 0.35 and abs(f_st) >= 0.25) else n_st
            aligned = (fs_lx * tgt_g > 0.0) and (abs(fs_lx) >= 0.10)
            cv2.putText(out, "GPS ALIGN: OK" if aligned else "GPS ALIGN: OFF", (gx_t, by0 + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 235, 120) if aligned else (60, 75, 250), 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "GPS: STRAIGHT" if gps_c >= 0.45 else "GPS: NONE", (gx_t, by0 + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (165, 185, 210), 1, cv2.LINE_AA)

    # --- 6. High-Risk Pulsing Red Warning Border (>= 0.45) ---
    if risk >= 0.45:
        cv2.rectangle(out, (3, 3), (W - 4, H - 4), (50, 55, 255), 6)
        cv2.rectangle(out, (W // 2 - 155, 8), (W // 2 + 155, 36), (40, 40, 220), -1)
        cv2.putText(out, f"HIGH RISK ALERT: {risk:.2f} >= 0.45", (W // 2 - 140, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    return out


def render_diagnostic_video(
    mp4_path: Path,
    actions_path: Path,
    out_mp4: Path,
    out_summary: Path,
    coreml_path: Path = DEFAULT_COREML,
    max_sec: float = 0.0,
    sample_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    import coremltools as ct
    import cv2
    import numpy as np

    assert mp4_path.exists(), f"Missing input MP4: {mp4_path}"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    if sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)

    # Safety guard: NEVER allow writing inside v40_sprint_dataset!
    if "v40_sprint_dataset" in str(out_mp4.resolve()):
        raise ValueError(f"Refusing to write HUD overlay inside 0%-HUD dataset directory: {out_mp4}")

    actions = load_actions_jsonl(actions_path)
    action_by_idx = {int(r.get("frameIdx", i)): r for i, r in enumerate(actions)}

    t0 = time.monotonic()
    vision_model = ct.models.CompiledMLModel(str(coreml_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    load_sec = time.monotonic() - t0

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open MP4: {mp4_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or len(actions) or 1)
    max_frames = int(round(max_sec * fps)) if max_sec > 0 else total_src_frames
    target_frames = min(total_src_frames, max_frames) if total_src_frames > 0 else max_frames

    # Stream directly to ffmpeg libx264 (30 FPS CFR 1280x720 yuv420p +faststart)
    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "1280x720", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff_proc.stdin is not None

    odom = NativeParityMinimapOdometer()
    risk_hist: deque = deque(maxlen=90)

    counts = {
        "totalFrames": 0,
        "highRiskFrames_ge_045": 0,
        "falseHighRiskFrames": 0,
        "missedObstacleRiskFrames": 0,
        "roadSegNearObstacleLeakFrames": 0,
        "s1VehicleFlickerFrames": 0,
        "mlVsFsmSteerDivergeFrames": 0,
        "poleProxSpikeFrames_ge_065": 0,
        "riskBrakeOnOpenRoadFrames": 0,
        "egoSpeedHallucinationFrames": 0,
        "stage4TelemetryFrames": 0,
        "gpsTurnDemandFrames": 0,
        "gpsTurnAlignedFrames": 0,
        "evadePoliceGpsDemandFrames": 0,
        "evadePoliceGpsAlignedFrames": 0,
    }
    risk_vals: List[float] = []
    uc_vals: List[float] = []
    pole_ctr_vals: List[float] = []
    ego_speed_vals: List[float] = []
    mm_diff_vals: List[float] = []
    infer_ms_vals: List[float] = []
    top_events: Dict[str, List[Dict[str, Any]]] = {
        "falseHighRisk": [],
        "missedObstacleRisk": [],
        "roadSegLeak": [],
        "s1Flicker": [],
        "steerDiverge": [],
        "egoSpeedHallucination": [],
        "gpsMisalignedTurn": [],
    }
    last_event_t: Dict[str, float] = {}
    sample_targets = set()
    if sample_dir is not None and target_frames >= 30:
        sample_targets = {int(target_frames * 0.15), int(target_frames * 0.50), int(target_frames * 0.85)}
    saved_peak_risk_sample = False

    frame_idx = 0
    try:
        while frame_idx < target_frames:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if bgr.shape[1] != 1280 or bgr.shape[0] != 720:
                bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)

            t_sec = frame_idx / fps
            act_row = action_by_idx.get(frame_idx) or (actions[frame_idx] if frame_idx < len(actions) else {})
            mm_diff = odom.step(bgr, t_sec)

            # Exact Swift VisionV31 input: RGB 512x288 normalized [0..1] NCHW
            rgb_small = cv2.cvtColor(cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            inp = np.transpose(rgb_small.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]

            ti0 = time.monotonic()
            pred = vision_model.predict({"image": inp})
            infer_ms_vals.append((time.monotonic() - ti0) * 1000.0)

            depth_hw = pred["depth"][0, 0]
            sem_chw = pred["sem_logits"][0]
            nav_aux = pred["nav_aux"][0]
            qte_logits = pred["qte_logits"][0]
            vision_stuck_prob = _sigmoid(float(nav_aux[3]))
            qte_cls = int(np.argmax(qte_logits))

            vis = analyze_vision_outputs(depth_hw, sem_chw)

            risk = _safe_float(act_row.get("rawNeuralRiskProb"), 0.0)
            risk_hist.append(risk)
            risk_vals.append(risk)

            u_lcr = act_row.get("upperHoodLCR") or vis["upperHoodLCR"]
            uC = _safe_float(u_lcr[1] if isinstance(u_lcr, list) and len(u_lcr) >= 3 else vis["upperHoodLCR"][1], 0.85)
            p_ctr = vis["pillarCenterProx"]
            uc_vals.append(uC)
            pole_ctr_vals.append(p_ctr)

            s1 = str(act_row.get("s1State") or "unknown")
            fsm_tag = str(act_row.get("fsmTag") or "")
            ml = act_row.get("mlAct") if isinstance(act_row.get("mlAct"), dict) else {}
            app = act_row.get("fsmAction") if isinstance(act_row.get("fsmAction"), dict) else (act_row.get("appliedAction") if isinstance(act_row.get("appliedAction"), dict) else {})
            ml_lx = _safe_float(ml.get("lx"), 0.0)
            fs_lx = _safe_float(app.get("lx"), 0.0)

            # Evaluate honest model-mislead conditions
            flags: List[str] = []
            counts["totalFrames"] += 1
            if risk >= 0.45:
                counts["highRiskFrames_ge_045"] += 1
            if max(vis["poleProx9"]) >= 0.65:
                counts["poleProxSpikeFrames_ge_065"] += 1

            if risk >= 0.50 and uC >= 0.65 and p_ctr < 0.45:
                counts["falseHighRiskFrames"] += 1
                flags.append("FALSE-HIGH RISK")
                if t_sec - last_event_t.get("falseHighRisk", -99.0) >= 3.0 and len(top_events["falseHighRisk"]) < 12:
                    last_event_t["falseHighRisk"] = t_sec
                    top_events["falseHighRisk"].append({"tSec": round(t_sec, 2), "frame": frame_idx, "risk": round(risk, 3), "uC": round(uC, 3), "pillarCtr": round(p_ctr, 3), "tag": fsm_tag})

            if risk >= 0.42 and uC >= 0.65 and p_ctr < 0.45:
                counts["riskBrakeOnOpenRoadFrames"] += 1

            if (uC < 0.35 or p_ctr >= 0.72) and risk < 0.25:
                counts["missedObstacleRiskFrames"] += 1
                flags.append("MISSED OBSTACLE")
                if t_sec - last_event_t.get("missedObstacleRisk", -99.0) >= 3.0 and len(top_events["missedObstacleRisk"]) < 12:
                    last_event_t["missedObstacleRisk"] = t_sec
                    top_events["missedObstacleRisk"].append({"tSec": round(t_sec, 2), "frame": frame_idx, "risk": round(risk, 3), "uC": round(uC, 3), "pillarCtr": round(p_ctr, 3), "tag": fsm_tag})

            if vis["roadSegLeakFrac"] >= 0.025:
                counts["roadSegNearObstacleLeakFrames"] += 1
                flags.append("ROADSEG LEAK")
                if t_sec - last_event_t.get("roadSegLeak", -99.0) >= 3.0 and len(top_events["roadSegLeak"]) < 12:
                    last_event_t["roadSegLeak"] = t_sec
                    top_events["roadSegLeak"].append({"tSec": round(t_sec, 2), "frame": frame_idx, "leakFrac": round(vis["roadSegLeakFrac"], 4), "uC": round(uC, 3), "tag": fsm_tag})

            if s1 != "in_vehicle" and mm_diff >= 2.0 and ("drive" in fsm_tag or "corridor" in fsm_tag or "evade_police" in fsm_tag):
                counts["s1VehicleFlickerFrames"] += 1
                flags.append("S1 FLICKER")
                if t_sec - last_event_t.get("s1Flicker", -99.0) >= 3.0 and len(top_events["s1Flicker"]) < 12:
                    last_event_t["s1Flicker"] = t_sec
                    top_events["s1Flicker"].append({"tSec": round(t_sec, 2), "frame": frame_idx, "s1": s1, "mmDiff": round(mm_diff, 2), "tag": fsm_tag})

            if abs(ml_lx - fs_lx) >= 0.50:
                counts["mlVsFsmSteerDivergeFrames"] += 1
                flags.append("STEER DIVERGE")
                if t_sec - last_event_t.get("steerDiverge", -99.0) >= 4.0 and len(top_events["steerDiverge"]) < 12:
                    last_event_t["steerDiverge"] = t_sec
                    top_events["steerDiverge"].append({"tSec": round(t_sec, 2), "frame": frame_idx, "mlLx": round(ml_lx, 3), "fsmLx": round(fs_lx, 3), "tag": fsm_tag})

            # Stage-4 Quantitative Speed-Hallucination & Dual-Band GPS Alignment Audit
            has_ego_s4 = ("egoSpeed" in act_row) and (act_row.get("egoSpeed") is not None)
            mm_eff = _safe_float(act_row.get("minimapDiff"), mm_diff) if act_row.get("minimapDiff") is not None else mm_diff
            if has_ego_s4:
                counts["stage4TelemetryFrames"] += 1
                ego_v = _safe_float(act_row.get("egoSpeed"), 0.0)
                ego_speed_vals.append(ego_v)
                mm_diff_vals.append(mm_eff)
                if ego_v >= 0.14 and mm_eff < 1.2:
                    counts["egoSpeedHallucinationFrames"] += 1
                    flags.append("SPEED HALLUC")
                    if t_sec - last_event_t.get("egoSpeedHallucination", -99.0) >= 3.0 and len(top_events["egoSpeedHallucination"]) < 12:
                        last_event_t["egoSpeedHallucination"] = t_sec
                        top_events["egoSpeedHallucination"].append({"tSec": round(t_sec, 2), "frame": frame_idx, "egoSpeed": round(ego_v, 3), "mmDiff": round(mm_eff, 2), "tag": fsm_tag})

            if ("minimapGpsConf" in act_row) and (act_row.get("minimapGpsConf") is not None):
                gps_c = _safe_float(act_row.get("minimapGpsConf"), 0.0)
                n_st = _safe_float(act_row.get("minimapNearSteer"), _safe_float(act_row.get("minimapNavSteer"), 0.0))
                f_st = _safe_float(act_row.get("minimapFarSteer"), n_st)
                t_ahd = _safe_float(act_row.get("minimapTurnAhead"), 0.0)
                tgt_g = f_st if (t_ahd >= 0.35 and abs(f_st) >= 0.25) else n_st
                if gps_c >= 0.45 and abs(tgt_g) >= 0.25 and ("drive" in fsm_tag or "corridor" in fsm_tag or "evade_police" in fsm_tag):
                    counts["gpsTurnDemandFrames"] += 1
                    is_aligned = (fs_lx * tgt_g > 0.0) and (abs(fs_lx) >= 0.10)
                    if is_aligned:
                        counts["gpsTurnAlignedFrames"] += 1
                    elif t_sec - last_event_t.get("gpsMisalignedTurn", -99.0) >= 3.0 and len(top_events["gpsMisalignedTurn"]) < 12:
                        last_event_t["gpsMisalignedTurn"] = t_sec
                        top_events["gpsMisalignedTurn"].append({"tSec": round(t_sec, 2), "frame": frame_idx, "tgtGps": round(tgt_g, 3), "fsmLx": round(fs_lx, 3), "turnAhead": round(t_ahd, 2), "tag": fsm_tag})
                    if "evade_police" in fsm_tag:
                        counts["evadePoliceGpsDemandFrames"] += 1
                        if is_aligned:
                            counts["evadePoliceGpsAlignedFrames"] += 1

            hud = draw_hud_frame(
                bgr=bgr,
                vis=vis,
                act_row=act_row,
                frame_idx=frame_idx,
                total_frames=target_frames,
                t_sec=t_sec,
                minimap_diff=mm_diff,
                risk_hist=risk_hist,
                vision_stuck_prob=vision_stuck_prob,
                qte_cls=qte_cls,
                mislead_flags=flags,
            )
            ff_proc.stdin.write(hud.tobytes())

            if sample_dir is not None:
                if frame_idx in sample_targets:
                    cv2.imwrite(str(sample_dir / f"hud_sample_f{frame_idx:04d}_{t_sec:05.1f}s.jpg"), hud, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                elif (not saved_peak_risk_sample) and risk >= 0.50 and frame_idx >= 15:
                    saved_peak_risk_sample = True
                    cv2.imwrite(str(sample_dir / f"hud_sample_highrisk_f{frame_idx:04d}_{t_sec:05.1f}s.jpg"), hud, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            frame_idx += 1
    finally:
        cap.release()
        ff_proc.stdin.close()
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    total_sec = time.monotonic() - t0
    n_f = max(1, counts["totalFrames"])
    n_s4 = max(1, counts["stage4TelemetryFrames"])
    ego_mm_corr = None
    if len(ego_speed_vals) >= 10:
        ea = np.array(ego_speed_vals, dtype=np.float64)
        ma = np.array(mm_diff_vals, dtype=np.float64)
        if np.std(ea) > 1e-6 and np.std(ma) > 1e-6:
            ego_mm_corr = round(float(np.corrcoef(ea, ma)[0, 1]), 4)

    summary = {
        "schemaVersion": "v1.1-hud-diagnostic-stage4",
        "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sourceMp4": str(mp4_path),
        "sourceActions": str(actions_path),
        "outputMp4": str(out_mp4),
        "outputSizeBytes": out_mp4.stat().st_size if out_mp4.exists() else 0,
        "coremlModel": str(coreml_path),
        "fps": round(fps, 3),
        "framesProcessed": counts["totalFrames"],
        "durationSec": round(counts["totalFrames"] / fps, 2),
        "perf": {
            "modelLoadSec": round(load_sec, 2),
            "totalWallSec": round(total_sec, 2),
            "visionAneMeanMs": round(sum(infer_ms_vals) / max(1, len(infer_ms_vals)), 2),
            "renderFps": round(counts["totalFrames"] / max(0.01, total_sec), 1),
        },
        "metrics": {
            "riskMean": round(sum(risk_vals) / n_f, 4),
            "riskP90": round(float(np.percentile(risk_vals, 90)), 4) if risk_vals else 0.0,
            "riskMax": round(max(risk_vals), 4) if risk_vals else 0.0,
            "upperHoodCenterMean": round(sum(uc_vals) / n_f, 4),
            "pillarCenterProxMean": round(sum(pole_ctr_vals) / n_f, 4),
            "pillarCenterProxMax": round(max(pole_ctr_vals), 4) if pole_ctr_vals else 0.0,
            "egoSpeedMean": round(sum(ego_speed_vals) / len(ego_speed_vals), 4) if ego_speed_vals else None,
            "minimapDiffMean": round(sum(mm_diff_vals) / len(mm_diff_vals), 4) if mm_diff_vals else None,
            "egoSpeedVsMinimapDiffCorr": ego_mm_corr,
        },
        "misleadCounts": counts,
        "misleadRatesPct": {
            "highRisk_ge_045": round(100.0 * counts["highRiskFrames_ge_045"] / n_f, 2),
            "falseHighRisk_onOpenRoad": round(100.0 * counts["falseHighRiskFrames"] / n_f, 2),
            "riskBrakeInterference_onOpenRoad": round(100.0 * counts["riskBrakeOnOpenRoadFrames"] / n_f, 2),
            "missedObstacleRisk": round(100.0 * counts["missedObstacleRiskFrames"] / n_f, 2),
            "roadSegNearObstacleLeak": round(100.0 * counts["roadSegNearObstacleLeakFrames"] / n_f, 2),
            "s1VehicleFlicker": round(100.0 * counts["s1VehicleFlickerFrames"] / n_f, 2),
            "mlVsFsmSteerDiverge_ge_050": round(100.0 * counts["mlVsFsmSteerDivergeFrames"] / n_f, 2),
            "poleProxSpike_ge_065": round(100.0 * counts["poleProxSpikeFrames_ge_065"] / n_f, 2),
            "egoSpeedHallucination_pct": round(100.0 * counts["egoSpeedHallucinationFrames"] / n_s4, 2) if counts["stage4TelemetryFrames"] > 0 else None,
            "gpsTurnAligned_pct": round(100.0 * counts["gpsTurnAlignedFrames"] / counts["gpsTurnDemandFrames"], 2) if counts["gpsTurnDemandFrames"] > 0 else None,
            "evadePoliceGpsAligned_pct": round(100.0 * counts["evadePoliceGpsAlignedFrames"] / counts["evadePoliceGpsDemandFrames"], 2) if counts["evadePoliceGpsDemandFrames"] > 0 else None,
        },
        "sampleEvents": top_events,
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main() -> int:
    _ensure_v40_venv()
    ap = argparse.ArgumentParser(description="Render 1280x720 VisionV31 Model Diagnostic Overlay Video (strictly separate from 0%-HUD dataset)")
    ap.add_argument("--mp4", required=True, help="Input clean 0%-HUD 30 FPS CFR MP4")
    ap.add_argument("--actions", default="", help="Aligned .actions.jsonl (defaults to <mp4_stem>.actions.jsonl)")
    ap.add_argument("--out-mp4", required=True, help="Output diagnostic MP4 inside hud_review/")
    ap.add_argument("--out-summary", default="", help="Output mislead summary JSON (defaults to <out-mp4_stem>_summary.json)")
    ap.add_argument("--coreml", default=str(DEFAULT_COREML), help="Path to VisionV31_ConvNeXtFemto.mlmodelc")
    ap.add_argument("--max-sec", type=float, default=0.0, help="Optional cap in seconds (0 = full clip)")
    ap.add_argument("--sample-dir", default="", help="Optional directory to save 3-4 sample JPEG frames for visual QA")
    args = ap.parse_args()

    mp4_p = Path(args.mp4).resolve()
    act_p = Path(args.actions).resolve() if args.actions else mp4_p.with_suffix(".actions.jsonl")
    out_mp4 = Path(args.out_mp4).resolve()
    out_sum = Path(args.out_summary).resolve() if args.out_summary else out_mp4.with_name(out_mp4.stem + "_summary.json")
    sdir = Path(args.sample_dir).resolve() if args.sample_dir else None

    summary = render_diagnostic_video(
        mp4_path=mp4_p,
        actions_path=act_p,
        out_mp4=out_mp4,
        out_summary=out_sum,
        coreml_path=Path(args.coreml).resolve(),
        max_sec=float(args.max_sec),
        sample_dir=sdir,
    )
    print(json.dumps({
        "ok": True,
        "outputMp4": summary["outputMp4"],
        "outputSizeBytes": summary["outputSizeBytes"],
        "framesProcessed": summary["framesProcessed"],
        "durationSec": summary["durationSec"],
        "perf": summary["perf"],
        "metrics": summary["metrics"],
        "misleadRatesPct": summary["misleadRatesPct"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
