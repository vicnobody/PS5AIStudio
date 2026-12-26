#!/usr/bin/env python3
"""
PS5 AI Studio — 4-Panel Stage-5.1 Metal GPU + ANE VisionV31 + 2D BEV Radar Visualizer (1280x720 30 FPS).

STRICT ISOLATION:
- Reads clean 0%-HUD MP4 + .actions.jsonl READ-ONLY.
- Writes ONLY to world_model/v3_live_audit/hud_review/ (NEVER modifies v40_sprint_dataset/).
- Implements 1:1 exact Stage-5.1 Metal GPU MSL pixel classification & 64-bin atomic histogram fusion
  (V3MetalLaneCurbSensor.swift), 1:1 Stage-5.1 V3TrafficTracker (lower-band road openLaneMask + leadCar),
  and 1:1 Stage-5 4-point minimap lookahead (steer4, turnAheadDeg, destInMinimap).
"""
from __future__ import annotations

import argparse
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
    if os.environ.get("PS5_BEV_VIS_REEXEC") == "1":
        return
    venv_py = PROJECT_ROOT / "world_model" / ".venv_v40" / "bin" / "python"
    if venv_py.exists() and os.access(venv_py, os.X_OK):
        os.environ["PS5_BEV_VIS_REEXEC"] = "1"
        os.execv(str(venv_py), [str(venv_py), *sys.argv])


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v)) if math.isfinite(v) else lo


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _wrap180(deg: float) -> float:
    d = (deg + 180.0) % 360.0 - 180.0
    return d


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


# ---------------------------------------------------------------------------
# 1:1 Stage-5.1 Metal GPU MSL Lane & Curb Shader Parity (NumPy vectorized)
# ---------------------------------------------------------------------------

def _rgb_to_hsv_np(rgb_f32: Any) -> Tuple[Any, Any, Any]:
    import numpy as np

    r = rgb_f32[..., 0]
    g = rgb_f32[..., 1]
    b = rgb_f32[..., 2]
    cmax = np.maximum(r, np.maximum(g, b))
    cmin = np.minimum(r, np.minimum(g, b))
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-4
    r_max = nz & (cmax == r)
    g_max = nz & (~r_max) & (cmax == g)
    b_max = nz & (~r_max) & (~g_max)

    h[r_max] = 60.0 * np.mod(((g[r_max] - b[r_max]) / delta[r_max]) + 6.0, 6.0)
    h[g_max] = 60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0)
    h[b_max] = 60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0)

    s = np.where(cmax > 1e-4, delta / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def run_stage51_gpu_lane_parity(
    bgr_frame: Any,
    corridor_road9: List[float],
    road_center_x: float,
    road_frac: float,
    mask_ego_car: bool = True,
    sector_road_frac: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """1:1 exact mirror of V3MetalLaneCurbSensor.swift (Stage-5.2 MSL + fuseLaneHistogram)."""
    import numpy as np

    h, w = bgr_frame.shape[:2]
    x0 = max(0, min(w - 1, int(w * 0.04)))
    x1 = max(x0 + 1, min(w, int(w * 0.96)))
    y0 = max(0, min(h - 1, int(h * 0.44)))
    y1 = max(y0 + 1, min(h, int(h * 0.84)))
    stride_x = 2 if w >= 960 else 1
    stride_y = 2 if h >= 540 else 1
    flank_off = max(6, min(30, int(round(w * 0.019))))

    ys = np.arange(y0, y1, stride_y, dtype=np.int32)
    xs = np.arange(x0, x1, stride_x, dtype=np.int32)
    grid_h, grid_w = len(ys), len(xs)

    xs_l = np.clip(xs - flank_off, 0, w - 1)
    xs_r = np.clip(xs + flank_off, 0, w - 1)

    # Sample RGB in [0, 1] matching Metal texture2d .bgra8Unorm read()
    rgb_c = bgr_frame[np.ix_(ys, xs)][..., ::-1].astype(np.float32) * (1.0 / 255.0)
    rgb_l = bgr_frame[np.ix_(ys, xs_l)][..., ::-1].astype(np.float32) * (1.0 / 255.0)
    rgb_r = bgr_frame[np.ix_(ys, xs_r)][..., ::-1].astype(np.float32) * (1.0 / 255.0)

    x_norm = (xs.astype(np.float32) / float(w))[None, :]
    y_norm = (ys.astype(np.float32) / float(h))[:, None]

    # Exact MSL skip mask (bottom-left minimap + chase-cam ego car trapezoid)
    skip = (x_norm < 0.24) & (y_norm >= 0.68)
    if mask_ego_car:
        t = np.clip((y_norm - 0.55) / 0.29, 0.0, 1.0)
        half_w = 0.14 + 0.08 * t
        skip = skip | ((y_norm >= 0.55) & (np.abs(x_norm - 0.50) <= half_w))
    valid = ~skip

    hc, sc, vc = _rgb_to_hsv_np(rgb_c)
    _, sl, vl = _rgb_to_hsv_np(rgb_l)
    _, sr, vr = _rgb_to_hsv_np(rgb_r)

    # Stage-5.2 exact MSL pixel classifiers (sunlit Miami noon asphalt V<=0.73, yellow flank V<0.78, sidewalk V>=0.74)
    is_yellow_color = (
        (hc >= 30.0) & (hc <= 66.0) & (sc >= 0.30) & (vc >= 0.36)
        & ((rgb_c[..., 0] - rgb_c[..., 2]) >= 0.22) & (rgb_c[..., 1] >= 0.26)
    )
    left_neutral = (sl < 0.26) & (vl >= 0.08) & (vl < 0.78)
    right_neutral = (sr < 0.26) & (vr >= 0.08) & (vr < 0.78)
    is_yellow = valid & is_yellow_color & left_neutral & right_neutral

    min_flank_v = np.minimum(vl, vr)
    is_white = valid & (~is_yellow) & (vc >= 0.78) & (sc <= 0.16) & ((vc - min_flank_v) >= 0.14) & (min_flank_v <= 0.72)
    is_asphalt = valid & (~is_yellow) & (~is_white) & (sc <= 0.25) & (vc >= 0.10) & (vc <= 0.73)
    is_sidewalk = valid & (~is_yellow) & (~is_white) & (sc <= 0.20) & (vc >= 0.74) & (vl >= 0.64) & (vr >= 0.64)

    # 64-bin atomic histogram mirror (64 x 6 uint32)
    bin_idx_x = np.clip((((xs.astype(np.float32) / float(w)) - 0.04) / 0.92 * 64.0).astype(np.int32), 0, 63)
    near_rows = (y_norm[:, 0] >= 0.56)

    bins = np.zeros((64, 6), dtype=np.int32)
    # Sum over Y per X column first, then bincount into 64 bins (exact parity & ultra-fast!)
    y_col = is_yellow.sum(axis=0)
    w_col = is_white.sum(axis=0)
    a_col = is_asphalt.sum(axis=0)
    s_col = is_sidewalk.sum(axis=0)
    na_col = is_asphalt[near_rows].sum(axis=0)
    ns_col = is_sidewalk[near_rows].sum(axis=0)

    bins[:, 0] = np.bincount(bin_idx_x, weights=y_col, minlength=64).astype(np.int32)
    bins[:, 1] = np.bincount(bin_idx_x, weights=w_col, minlength=64).astype(np.int32)
    bins[:, 2] = np.bincount(bin_idx_x, weights=a_col, minlength=64).astype(np.int32)
    bins[:, 3] = np.bincount(bin_idx_x, weights=s_col, minlength=64).astype(np.int32)
    bins[:, 4] = np.bincount(bin_idx_x, weights=na_col, minlength=64).astype(np.int32)
    bins[:, 5] = np.bincount(bin_idx_x, weights=ns_col, minlength=64).astype(np.int32)

    # Exact Stage-5.1 fuseLaneHistogram() parity
    n = 64
    expected_samples = max(16.0, float(grid_w * grid_h) / 64.0)
    denom = max(16.0, expected_samples)
    safe_road9 = corridor_road9 if len(corridor_road9) == 9 else [0.5] * 9

    def bin_x_norm(b: int) -> float:
        return 0.04 + (b + 0.5) / float(n) * 0.92

    def bin_road_seg(b: int) -> float:
        xn = bin_x_norm(b)
        idx = max(0, min(8, int(((xn - 0.05) / 0.90) * 9.0)))
        return safe_road9[idx]

    y_cnt = bins[:, 0].astype(np.float64)
    w_cnt = bins[:, 1].astype(np.float64)
    a_frac = np.minimum(1.0, bins[:, 2].astype(np.float64) / denom)
    s_frac = np.minimum(1.0, bins[:, 3].astype(np.float64) / denom)
    road_mask = [False] * n
    near_asphalt_flank = 0.0
    near_sidewalk_flank = 0.0
    total_asphalt_bins = 0
    for b in range(n):
        r_seg = bin_road_seg(b)
        road_mask[b] = (a_frac[b] >= 0.22 or (r_seg >= 0.42 and a_frac[b] >= 0.08)) and (s_frac[b] < 0.55)
        if road_mask[b]:
            total_asphalt_bins += 1
        xn = bin_x_norm(b)
        if 0.22 <= xn <= 0.78:
            near_asphalt_flank += float(bins[b, 4])
            near_sidewalk_flank += float(bins[b, 5])

    best_yb = -1
    best_y_score = 0.0
    y_target = max(10.0, denom * 0.055)
    if road_frac >= 0.08 or total_asphalt_bins >= 8:
        for b in range(2, n - 2):
            smooth = 0.25 * y_cnt[b - 1] + 0.50 * y_cnt[b] + 0.25 * y_cnt[b + 1]
            if smooth < 2.0:
                continue
            local_road = bin_road_seg(b)
            for db in range(-3, 4):
                nb = max(0, min(n - 1, b + db))
                if a_frac[nb] > local_road:
                    local_road = float(a_frac[nb])
            if local_road < 0.18:
                continue
            score = smooth * min(1.0, local_road * 1.8)
            if score > best_y_score:
                best_y_score = score
                best_yb = b

    raw_yc = min(1.0, best_y_score / y_target) if best_yb >= 0 else 0.0
    yellow_conf = raw_yc if raw_yc >= 0.15 else 0.0
    if yellow_conf > 0.0 and best_yb >= 0:
        bl, br = max(0, best_yb - 1), min(n - 1, best_yb + 1)
        wsum = y_cnt[bl] + y_cnt[best_yb] + y_cnt[br]
        cb = (bl * y_cnt[bl] + best_yb * y_cnt[best_yb] + br * y_cnt[br]) / wsum if wsum > 1e-6 else float(best_yb)
        yellow_norm = _clamp(0.04 + (cb + 0.5) / float(n) * 0.92, 0.04, 0.96)
        yellow_line_x = _clamp((yellow_norm - 0.5) * 2.0, -1.0, 1.0)
    else:
        yellow_norm = 0.0
        yellow_line_x = -1.0

    search_start = min(n - 3, max(2, best_yb + 4)) if yellow_conf >= 0.35 else (n // 2)
    w_target = max(8.0, denom * 0.045)
    best_wb = -1
    best_w_score = 0.0
    for b in range(search_start, n - 1):
        sw = 0.25 * w_cnt[max(0, b - 1)] + 0.50 * w_cnt[b] + 0.25 * w_cnt[min(n - 1, b + 1)]
        if sw > best_w_score:
            best_w_score = sw
            best_wb = b
    white_bound_conf = min(1.0, best_w_score / w_target) if best_wb >= 0 else 0.0

    curb_right_b = -1
    for b in range(search_start, n - 1):
        if road_mask[max(0, b - 1)] and s_frac[b] >= 0.35:
            curb_right_b = b
            break

    seed_center_b = (
        min(n - 2, best_yb + 8)
        if yellow_conf >= 0.35
        else max(0, min(n - 1, int(((0.5 + 0.5 * _clamp(road_center_x, -1.0, 1.0) - 0.04) / 0.92) * n)))
    )
    band_l, band_r, best_band_len, best_band_score = -1, -1, 0, -1.0
    run_start = -1
    for b in range(n + 1):
        act = (b < n) and road_mask[b]
        if act and run_start < 0:
            run_start = b
        elif (not act) and run_start >= 0:
            run_end = b - 1
            length = run_end - run_start + 1
            mid = 0.5 * (run_start + run_end)
            sc = length * (1.2 - abs(mid - seed_center_b) / float(n))
            if length >= 4 and sc > best_band_score:
                best_band_score = sc
                best_band_len = length
                band_l, band_r = run_start, run_end
            run_start = -1

    right_bound_norm: Optional[float] = None
    if white_bound_conf >= 0.35 and best_wb >= search_start:
        right_bound_norm = bin_x_norm(best_wb)
    elif curb_right_b >= search_start:
        right_bound_norm = bin_x_norm(curb_right_b)
    elif band_r >= search_start:
        right_bound_norm = bin_x_norm(band_r)

    asphalt_conf = min(1.0, float(total_asphalt_bins) / 20.0)
    if yellow_conf >= 0.35:
        if right_bound_norm is not None and right_bound_norm > yellow_norm + 0.09:
            lane_width = _clamp(right_bound_norm - yellow_norm, 0.12, 0.65)
            right_lane_norm = _clamp(yellow_norm + 0.50 * lane_width, 0.08, 0.92)
        else:
            lane_width = 0.34
            right_lane_norm = min(0.88, yellow_norm + 0.17)
    elif band_l >= 0 and band_r > band_l:
        l_norm, r_norm = bin_x_norm(band_l), bin_x_norm(band_r)
        span = r_norm - l_norm
        lane_width = min(0.55, span * 0.50) if span >= 0.38 else _clamp(span, 0.12, 0.55)
        geom_target = (l_norm + 0.64 * span) if span >= 0.38 else (0.5 * (l_norm + r_norm))
        sem_target = 0.5 + 0.5 * _clamp(road_center_x, -1.0, 1.0)
        right_lane_norm = (0.78 * geom_target + 0.22 * sem_target) if road_frac >= 0.08 else geom_target
    else:
        lane_width = 0.0
        right_lane_norm = 0.5 + 0.5 * _clamp(road_center_x, -1.0, 1.0)

    right_lane_x = _clamp((right_lane_norm - 0.5) * 2.0, -1.0, 1.0)
    lane_conf = _clamp(max(yellow_conf, white_bound_conf * 0.85, asphalt_conf * (0.80 if best_band_len >= 6 else 0.45)), 0.0, 1.0)

    min_sw_hits = max(18.0, denom * 1.4)
    center_road_score = (safe_road9[3] + safe_road9[4] + safe_road9[5]) / 3.0
    center_raw_road = sector_road_frac[1] if (sector_road_frac and len(sector_road_frac) == 3) else 0.0
    on_sidewalk_risk = 0.0
    if (road_frac >= 0.04 or total_asphalt_bins >= 4) and near_sidewalk_flank >= min_sw_hits:
        flank_ratio = near_sidewalk_flank / max(1.0, near_sidewalk_flank + near_asphalt_flank)
        cov_scale = min(1.0, near_sidewalk_flank / (min_sw_hits * 2.5))
        risk = flank_ratio * (0.65 + 0.35 * cov_scale)
        if center_raw_road >= 0.45:
            risk *= 0.25
        elif center_road_score < 0.25 and center_raw_road < 0.22:
            risk += 0.22 * flank_ratio
        elif center_road_score >= 0.55 and near_asphalt_flank >= near_sidewalk_flank:
            risk *= 0.45
        on_sidewalk_risk = _clamp(risk, 0.0, 1.0)

    return {
        "rightLaneX": right_lane_x,
        "yellowLineX": yellow_line_x,
        "yellowConf": yellow_conf,
        "laneWidth": lane_width,
        "laneConf": lane_conf,
        "onSidewalkRisk": on_sidewalk_risk,
        "bins": bins,
        "roi": (x0, y0, x1, y1),
        "masks": {
            "yellow": is_yellow,
            "white": is_white,
            "asphalt": is_asphalt,
            "sidewalk": is_sidewalk,
            "skip": skip,
        },
    }


# ---------------------------------------------------------------------------
# 1:1 Stage-5.1 VisionV31 ANE + V3TrafficTracker Parity
# ---------------------------------------------------------------------------

class Stage51TrafficTrackerParity:
    def __init__(self) -> None:
        self.has_prev = False
        self.prev_dist = 1.0
        self.prev_cx = 0.0
        self.prev_ts = 0.0
        self.ema_cr = 0.0

    def step(
        self,
        depth_hw: Any,
        sem_chw: Any,
        t_sec: float,
    ) -> Dict[str, Any]:
        import numpy as np

        h, w = depth_hw.shape
        depth = np.clip(np.nan_to_num(depth_hw.astype(np.float32), nan=0.0), 0.0, 1.0)
        sem = sem_chw[:8].astype(np.float32)
        sem_max = np.max(sem, axis=0, keepdims=True)
        sem_exp = np.exp(np.clip(sem - sem_max, -20.0, 0.0))
        sem_prob = sem_exp / np.maximum(np.sum(sem_exp, axis=0, keepdims=True), 1e-6)
        sem_cls = np.argmax(sem, axis=0)
        road_prob = sem_prob[2]

        # Global roadFrac / vehFrac / roadCenterX (excluding minimap)
        yy_full, xx_full = np.mgrid[0:h, 0:w]
        mini_mask = (xx_full < int(w * 0.24)) & (yy_full >= int(h * 0.68))
        valid_full = ~mini_mask
        n_full = max(1, int(valid_full.sum()))
        road_mask_full = valid_full & (sem_cls == 2)
        veh_mask_full = valid_full & (sem_cls == 3)
        road_frac = float(road_mask_full.sum()) / float(n_full)
        veh_frac = float(veh_mask_full.sum()) / float(n_full)
        if road_mask_full.any():
            road_cx = float((xx_full[road_mask_full].mean() / float(w) - 0.5) * 2.0)
        else:
            road_cx = 0.0

        # corridorDepth9 (y=[30..55%], x=[5..95%], p85 clearance)
        dy0, dy1 = int(h * 0.30), int(h * 0.55)
        dx0, dx1 = int(w * 0.05), int(w * 0.95)
        span_dx = dx1 - dx0
        corridor_depth9: List[float] = []
        for b in range(9):
            bx0 = dx0 + (b * span_dx) // 9
            bx1 = max(bx0 + 1, dx0 + ((b + 1) * span_dx) // 9)
            patch = depth[dy0:dy1:2, bx0:bx1:2]
            corridor_depth9.append(_clamp(1.0 - float(np.percentile(patch, 85)), 0.0, 1.0) if patch.size else 0.85)

        # corridorRoad9 (y=[38..78%], x=[5..95%])
        ry0, ry1 = int(h * 0.38), int(h * 0.78)
        corridor_road9: List[float] = []
        for b in range(9):
            bx0 = dx0 + (b * span_dx) // 9
            bx1 = max(bx0 + 1, dx0 + ((b + 1) * span_dx) // 9)
            sub_cls = sem_cls[ry0:ry1:2, bx0:bx1:2]
            sub_m = ~mini_mask[ry0:ry1:2, bx0:bx1:2]
            tot = int(sub_m.sum())
            if tot > 0:
                rf = float(((sub_cls == 2) & sub_m).sum()) / tot
                vf = float(((sub_cls == 3) & sub_m).sum()) / tot
                of = float((np.isin(sub_cls, [4, 5, 6, 7]) & sub_m).sum()) / tot
                oth = float(((sub_cls == 0) & sub_m).sum()) / tot
                corridor_road9.append(_clamp(rf - 0.8 * (vf + of + 0.25 * oth), 0.0, 1.0))
            else:
                corridor_road9.append(0.5)

        # poleProx9 (y=[28..62%], x=[10..90%], p95 !roadSeg excluding ego roof)
        py0, py1 = int(h * 0.28), int(h * 0.62)
        px0, px1 = int(w * 0.10), int(w * 0.90)
        span_px = px1 - px0
        roof_y0, roof_x0, roof_x1 = int(h * 0.54), int(w * 0.34), int(w * 0.66)
        pole_prox9: List[float] = []
        for b in range(9):
            bx0 = px0 + (b * span_px) // 9
            bx1 = max(bx0 + 1, px0 + ((b + 1) * span_px) // 9)
            sub_d = depth[py0:py1:2, bx0:bx1]
            sub_rp = road_prob[py0:py1:2, bx0:bx1]
            sub_c = sem_cls[py0:py1:2, bx0:bx1]
            ys_p = np.arange(py0, py1, 2)[:, None]
            xs_p = np.arange(bx0, bx1)[None, :]
            ego_roof = (sub_c == 3) & (ys_p >= roof_y0) & (xs_p >= roof_x0) & (xs_p < roof_x1)
            nr = (sub_rp < 0.35) & (~ego_roof)
            vals = sub_d[nr]
            pole_prox9.append(float(np.percentile(vals, 95)) if vals.size >= 3 else 0.0)

        # Stage-5.1 V3TrafficTracker: vehProx9 + leadCar + lower-band sectorRoadFrac openLaneMask
        ty0, ty1 = int(h * 0.28), int(h * 0.68)
        ys_t = np.arange(ty0, ty1, 2)
        yn_t = (ys_t.astype(np.float32) / float(h))[:, None]

        # Build non-ego vehicle mask for Bottom-Left overlay too
        ego_trap_full = np.zeros((h, w), dtype=bool)
        yf = (yy_full.astype(np.float32) / float(h))
        xf = (xx_full.astype(np.float32) / float(w))
        tf = np.clip((yf - 0.52) / 0.16, 0.0, 1.0)
        ego_trap_full = (yf >= 0.52) & (np.abs(xf - 0.50) <= (0.16 + 0.12 * tf))
        nonego_veh_mask_full = valid_full & (sem_cls == 3) & (~ego_trap_full)

        veh_prox9 = [0.0] * 9
        bin_sum_x = [0.0] * 9
        bin_min_x = [1.0] * 9
        bin_max_x = [0.0] * 9
        bin_cnt = [0] * 9
        sec_road_hits = [0, 0, 0]
        sec_road_tot = [0, 0, 0]

        for b in range(9):
            sec = b // 3
            bx0 = px0 + (b * span_px) // 9
            bx1 = max(bx0 + 1, px0 + ((b + 1) * span_px) // 9)
            xs_t = np.arange(bx0, bx1, 2)
            xn_t = (xs_t.astype(np.float32) / float(w))[None, :]
            t_ego = np.clip((yn_t - 0.52) / 0.16, 0.0, 1.0)
            excl = ((xn_t < 0.24) & (yn_t >= 0.68)) | ((yn_t >= 0.52) & (np.abs(xn_t - 0.50) <= (0.16 + 0.12 * t_ego)))
            sub_c = sem_cls[np.ix_(ys_t, xs_t)]
            sub_d = depth[np.ix_(ys_t, xs_t)]
            val_m = ~excl

            lower_m = val_m & (yn_t >= 0.46)
            sec_road_tot[sec] += int(lower_m.sum())
            sec_road_hits[sec] += int((lower_m & (sub_c == 2)).sum())

            vm = val_m & (sub_c == 3)
            cnt = int(vm.sum())
            if cnt >= 4:
                veh_prox9[b] = float(np.percentile(sub_d[vm], 90))
                xs_hits = np.broadcast_to(xn_t, vm.shape)[vm]
                bin_sum_x[b] = float(xs_hits.sum())
                bin_min_x[b] = float(xs_hits.min())
                bin_max_x[b] = float(xs_hits.max())
                bin_cnt[b] = cnt

        best_b, best_p = -1, 0.0
        for b in range(2, 7):
            if veh_prox9[b] >= 0.25 and veh_prox9[b] > best_p:
                best_p = veh_prox9[b]
                best_b = b

        lead_present = False
        lead_cx, lead_w, lead_dist = 0.0, 0.0, 1.0
        if best_b >= 0:
            min_cp = max(0.20, best_p - 0.18)
            bs = best_b
            while bs > 0 and veh_prox9[bs - 1] >= min_cp:
                bs -= 1
            be = best_b
            while be < 8 and veh_prox9[be + 1] >= min_cp:
                be += 1
            wsum, wxsum = 0.0, 0.0
            mnx, mxx = 1.0, 0.0
            for b in range(bs, be + 1):
                if bin_cnt[b] > 0:
                    mx = bin_sum_x[b] / float(bin_cnt[b])
                    wt = max(0.05, veh_prox9[b]) * bin_cnt[b]
                    wxsum += mx * wt
                    wsum += wt
                    mnx = min(mnx, bin_min_x[b])
                    mxx = max(mxx, bin_max_x[b])
            cx_n = (wxsum / wsum) if wsum > 1e-6 else (0.10 + (best_b + 0.5) * (0.80 / 9.0))
            lead_present = True
            lead_cx = _clamp((cx_n - 0.5) * 2.0, -1.0, 1.0)
            lead_w = _clamp((mxx - mnx) if mxx > mnx else (be - bs + 1) * (0.80 / 9.0), 0.05, 0.85)
            lead_dist = _clamp(1.0 - best_p, 0.0, 1.0)

        dt_raw = (t_sec - self.prev_ts) if self.prev_ts > 0 else 0.0
        cr = 0.0
        if lead_present:
            if (not self.has_prev) or dt_raw <= 0.002 or dt_raw > 0.65 or abs(lead_cx - self.prev_cx) > 0.35:
                self.ema_cr = 0.0
                cr = 0.0
            else:
                dtc = _clamp(dt_raw, 0.015, 0.35)
                raw_r = (self.prev_dist - lead_dist) / dtc
                self.ema_cr = 0.65 * self.ema_cr + 0.35 * _clamp(raw_r / 1.5, -1.0, 1.0)
                cr = _clamp(self.ema_cr, -1.0, 1.0)
            self.has_prev = True
            self.prev_dist = lead_dist
            self.prev_cx = lead_cx
            self.prev_ts = t_sec
        else:
            self.has_prev = False
            self.prev_dist = 1.0
            self.prev_cx = 0.0
            self.ema_cr = 0.0
            self.prev_ts = t_sec

        sec_road_frac = [
            (float(sec_road_hits[s]) / float(sec_road_tot[s])) if sec_road_tot[s] > 0 else 0.0
            for s in range(3)
        ]
        open_mask = [False, False, False]
        for s in range(3):
            b0, b1 = s * 3, s * 3 + 3
            road_ok = (sec_road_frac[s] >= 0.16) or (max(corridor_road9[b0:b1]) >= 0.20)
            open_mask[s] = (
                max(veh_prox9[b0:b1]) < 0.58
                and max(pole_prox9[b0:b1]) < 0.60
                and min(corridor_depth9[b0:b1]) > 0.28
                and road_ok
            )

        return {
            "roadFrac": road_frac,
            "vehFrac": veh_frac,
            "roadCenterX": road_cx,
            "corridorDepth9": corridor_depth9,
            "corridorRoad9": corridor_road9,
            "poleProx9": pole_prox9,
            "vehProx9": veh_prox9,
            "leadCar": {
                "present": lead_present,
                "cx": lead_cx,
                "width": lead_w,
                "dist": lead_dist,
                "closingRate": cr,
            },
            "openLaneMask": open_mask,
            "sectorRoadFrac": sec_road_frac,
            "roadMask": road_mask_full,
            "nonegoVehMask": nonego_veh_mask_full,
            "depth": depth,
        }


# ---------------------------------------------------------------------------
# 1:1 Stage-5 Minimap 4-Point Lookahead + Dest Lock Parity
# ---------------------------------------------------------------------------

def scan_stage5_minimap_route_parity(bgr_frame: Any, action_row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extracts Mint-Cyan/Purple/Yellow minimap route -> steer4, turnAheadDeg, destInMinimap."""
    import numpy as np

    h, w = bgr_frame.shape[:2]
    x0, x1 = int(w * 0.022), int(w * 0.228)
    y0, y1 = int(h * 0.758), int(h * 0.972)
    disc_cx = w * 0.125
    disc_cy = h * 0.919
    r_max = max(5.0, h * 0.0155)
    fwd_span = max(24.0, h * 0.161)

    roi = bgr_frame[y0:y1:2, x0:x1:2]
    b = roi[..., 0].astype(np.int32)
    g = roi[..., 1].astype(np.int32)
    r = roi[..., 2].astype(np.int32)

    rh, rw = roi.shape[:2]
    yy, xx = np.mgrid[0:rh, 0:rw]
    px = x0 + xx * 2
    py = y0 + yy * 2
    dx = px.astype(np.float64) - disc_cx
    dy = py.astype(np.float64) - disc_cy
    dist = np.hypot(dx, dy)
    out_disc = dist > (r_max * 1.38)

    cyan = out_disc & (g > 170) & (b > 150) & ((g - r) > 55) & ((b - r) > 55) & (np.abs(g - b) <= 45) & ((b - g) < 42)
    purple = out_disc & (r > 130) & (b > 140) & (g < np.minimum(r, b) * 0.72) & ((r - g) > 45) & ((b - g) > 55)
    mask = cyan if int(cyan.sum()) >= max(6, int(purple.sum())) else purple
    pts_cnt = int(mask.sum())

    if pts_cnt < 6 or (pts_cnt / float(max(1, rh * rw))) > 0.14:
        # Fall back to Stage-4 logged minimapNearSteer / minimapFarSteer if present
        if action_row and _safe_float(action_row.get("minimapGpsConf"), 0.0) >= 0.35:
            ns = _safe_float(action_row.get("minimapNearSteer"), 0.0)
            fs = _safe_float(action_row.get("minimapFarSteer"), ns)
            return {
                "active": True,
                "steer4": [ns, 0.7 * ns + 0.3 * fs, 0.3 * ns + 0.7 * fs, fs],
                "turnAheadDeg": _clamp(fs * 60.0, -180.0, 180.0),
                "destInMinimap": False,
                "destBearing": 0.0,
                "destDistNorm": 1.0,
            }
        return {
            "active": False,
            "steer4": [0.0, 0.0, 0.0, 0.0],
            "turnAheadDeg": 0.0,
            "destInMinimap": False,
            "destBearing": 0.0,
            "destDistNorm": 1.0,
        }

    # Assume standard camera-aligned minimap arrow (0 deg = UP) for post-processed BEV display
    adx = dx[mask]
    ady = dy[mask]
    adist = dist[mask]
    along = -ady
    ahead = along > (0.10 * r_max)

    ring_bounds = [(0.06, 0.22), (0.20, 0.42), (0.40, 0.68), (0.66, 1.18)]
    steer4 = [0.0, 0.0, 0.0, 0.0]
    ring_valid = [False] * 4
    ring_deg = [0.0] * 4
    ring_cx = [0.0] * 4
    ring_cy = [0.0] * 4

    for rk, (rlo, rhi) in enumerate(ring_bounds):
        sel = ahead & ((adist / fwd_span) >= rlo) & ((adist / fwd_span) <= rhi)
        if int(sel.sum()) >= 2:
            ux = float((adx[sel] / adist[sel]).mean())
            uy = float((ady[sel] / adist[sel]).mean())
            deg = math.degrees(math.atan2(ux, -uy))
            ring_valid[rk] = True
            ring_deg[rk] = _wrap180(deg)
            steer4[rk] = _clamp(ring_deg[rk] / 55.0, -1.0, 1.0)
            ring_cx[rk] = float(adx[sel].mean())
            ring_cy[rk] = float(ady[sel].mean())

    for rk in range(4):
        if not ring_valid[rk]:
            for d in range(1, 4):
                if rk - d >= 0 and ring_valid[rk - d]:
                    steer4[rk] = steer4[rk - d]
                    ring_deg[rk] = ring_deg[rk - d]
                    break
                if rk + d < 4 and ring_valid[rk + d]:
                    steer4[rk] = steer4[rk + d]
                    ring_deg[rk] = ring_deg[rk + d]
                    break

    best_deg = 0.0
    for rk in range(1, 4):
        if ring_valid[rk] and abs(ring_deg[rk]) > abs(best_deg):
            best_deg = ring_deg[rk]
    ni = 1 if ring_valid[1] else (0 if ring_valid[0] else -1)
    fi = 3 if ring_valid[3] else (2 if ring_valid[2] else -1)
    if ni >= 0 and fi > ni:
        bdx = ring_cx[fi] - ring_cx[ni]
        bdy = ring_cy[fi] - ring_cy[ni]
        if math.hypot(bdx, bdy) >= fwd_span * 0.10:
            cd = _wrap180(math.degrees(math.atan2(bdx, -bdy)))
            if abs(cd) > abs(best_deg):
                best_deg = cd

    # Interior terminus check
    mx, my = max(6.0, (x1 - x0) * 0.085), max(6.0, (y1 - y0) * 0.095)
    apx = px[mask].astype(np.float64)
    apy = py[mask].astype(np.float64)
    edge_touches = int(((apx <= x0 + mx) | (apx >= x1 - mx) | (apy <= y0 + my) | (apy >= y1 - my)).sum())
    dest_in_mm = False
    dest_bearing = 0.0
    dest_dist = 1.0
    if edge_touches <= max(2, pts_cnt // 14):
        order = np.argsort(-adist)
        topk = order[: max(1, min(6, pts_cnt // 12))]
        tx, ty = float(apx[topk].mean()), float(apy[topk].mean())
        td = math.hypot(tx - disc_cx, ty - disc_cy)
        if (x0 + mx < tx < x1 - mx) and (y0 + my < ty < y1 - my) and (r_max * 1.25 <= td <= fwd_span * 0.85):
            dest_in_mm = True
            dest_bearing = _clamp(_wrap180(math.degrees(math.atan2(tx - disc_cx, -(ty - disc_cy)))) / 55.0, -1.0, 1.0)
            dest_dist = _clamp(td / fwd_span, 0.0, 1.0)

    return {
        "active": True,
        "steer4": steer4,
        "turnAheadDeg": _clamp(best_deg, -180.0, 180.0),
        "destInMinimap": dest_in_mm,
        "destBearing": dest_bearing,
        "destDistNorm": dest_dist,
    }


def scan_stage52_minimap_geo_parity(bgr_frame: Any) -> Dict[str, float]:
    """1:1 mirror of Stage-5.2 scanMinimapNavigation minimapGeo (24 rays x 5 radii, police flash suppressed)."""
    h, w = bgr_frame.shape[:2]
    x0, x1 = int(w * 0.022), int(w * 0.228)
    y0, y1 = int(h * 0.758), int(h * 0.972)
    disc_cx = w * 0.125
    disc_cy = h * 0.919
    r_max = max(5.0, h * 0.0155)
    scale = max(0.45, h / 720.0)
    radii = [max(r_max * 1.40, r * scale) for r in (16.0, 24.0, 32.0, 40.0, 48.0)]

    total_samples = flash_samples = valid_geo = 0
    front_valid = front_water = front_road = 0
    left_valid = left_water = right_valid = right_water = 0
    land_vx = land_vy = 0.0
    total_water = total_land = 0

    for ri in range(24):
        rel_deg = -180.0 + (ri + 0.5) * 15.0
        rad_a = math.radians(rel_deg)
        ux, uy = math.sin(rad_a), -math.cos(rad_a)
        for r_idx, rad in enumerate(radii):
            px = int(round(disc_cx + ux * rad))
            py = int(round(disc_cy + uy * rad))
            if px < x0 or px >= x1 or py < y0 or py >= y1:
                continue
            total_samples += 1
            b, g, r = int(bgr_frame[py, px, 0]), int(bgr_frame[py, px, 1]), int(bgr_frame[py, px, 2])
            if (r >= 150 and (r - g) >= 48 and (r - b) >= 48) or (b >= 165 and (b - r) >= 60 and (b - g) >= 35):
                flash_samples += 1
                continue
            if (g > 170 and b > 150 and (g - r) > 55 and (b - r) > 55 and abs(g - b) <= 45 and (b - g) < 42):
                continue
            if (r > 130 and b > 140 and g < min(r, b) * 0.72 and (r - g) > 45 and (b - g) > 55):
                continue
            if (r > 195 and g > 165 and b < 105 and (r - b) > 95):
                continue
            cmax, cmin = max(r, g, b), min(r, g, b)
            lum = (r + g + b) // 3
            prox_wt = 1.35 - 0.50 * (r_idx / 4.0)
            is_water = (g - r) >= 22 and (b - r) >= 26 and -8 <= (b - g) <= 34 and r <= 150 and 75 <= g <= 192 and 85 <= b <= 212
            is_road = (not is_water) and 105 <= lum <= 225 and (cmax - cmin) <= 24
            is_park = (not is_water) and lum >= 70 and (g - r) >= 10 and (g - b) >= 8
            is_land = is_road or is_park or ((not is_water) and lum >= 70 and (b - r) < 20 and (cmax - cmin) <= 32)
            if is_water or is_land:
                valid_geo += 1
                if abs(rel_deg) <= 45.0:
                    front_valid += 1
                    if is_water:
                        front_water += 1
                    if is_road:
                        front_road += 1
                elif -135.0 <= rel_deg < -45.0:
                    left_valid += 1
                    if is_water:
                        left_water += 1
                elif 45.0 < rel_deg <= 135.0:
                    right_valid += 1
                    if is_water:
                        right_water += 1
                if is_water:
                    total_water += 1
                    land_vx -= ux * 1.20 * prox_wt
                    land_vy -= uy * 1.20 * prox_wt
                else:
                    total_land += 1
                    lw = 1.40 if is_road else 1.00
                    land_vx += ux * lw * prox_wt
                    land_vy += uy * lw * prox_wt

    flash_frac = flash_samples / float(max(1, total_samples))
    if total_samples < 24 or valid_geo < 20 or flash_frac >= 0.14:
        return {"waterAhead": 0.0, "waterLeft": 0.0, "waterRight": 0.0, "roadAhead": 0.0, "landBearing": 0.0, "landConf": 0.0}

    wa = front_water / float(front_valid) if front_valid else 0.0
    wl = left_water / float(left_valid) if left_valid else 0.0
    wr = right_water / float(right_valid) if right_valid else 0.0
    ra = front_road / float(front_valid) if front_valid else 0.0
    lb = 0.0
    if math.hypot(land_vx, land_vy) > 1e-4:
        rdeg = math.degrees(math.atan2(land_vx, -land_vy))
        lb = (-0.95 if rdeg < -1.0 else 0.95) if abs(rdeg) > 115.0 else _clamp(rdeg / 60.0, -1.0, 1.0)
    lconf = _clamp((valid_geo / float(total_samples)) * _clamp(1.0 - flash_frac / 0.14, 0.0, 1.0), 0.0, 1.0)
    return {"waterAhead": wa, "waterLeft": wl, "waterRight": wr, "roadAhead": ra, "landBearing": lb, "landConf": lconf}


# ---------------------------------------------------------------------------
# 4-Panel 1280x720 Renderer (Zero Text Overlap, Waymo/Tesla-Grade BEV)
# ---------------------------------------------------------------------------

def _put_text(img: Any, text: str, org: Tuple[int, int], scale: float = 0.44, color: Tuple[int, int, int] = (235, 240, 248), thick: int = 1) -> None:
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 12, 16), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render_4panel_frame(
    bgr: Any,
    lane: Dict[str, Any],
    traf: Dict[str, Any],
    route: Dict[str, Any],
    geo: Dict[str, float],
    row: Optional[Dict[str, Any]],
    frame_idx: int,
    total_frames: int,
    t_sec: float,
) -> Any:
    import cv2
    import numpy as np

    W, H = 1280, 720
    PW, PH = 640, 360
    canvas = np.full((H, W, 3), (14, 17, 22), dtype=np.uint8)
    src_h, src_w = bgr.shape[:2]
    sx = PW / float(src_w)
    sy = PH / float(src_h)

    small_bgr = cv2.resize(bgr, (PW, PH), interpolation=cv2.INTER_AREA)

    # Extract applied SF action
    app = (row or {}).get("appliedAction") or (row or {}).get("fsmAction") or {}
    lx = _safe_float(app.get("lx"), 0.0)
    r2 = _safe_float(app.get("r2"), 0.0)
    l2 = _safe_float(app.get("l2"), 0.0)
    fsm_tag = str((row or {}).get("fsmTag") or app.get("tag") or "live").replace("pos:", "")
    s1_state = str((row or {}).get("s1State") or "in_vehicle")

    # =========================================================================
    # PANEL 1 (TOP-LEFT): GPU INPUT (720p Frame + Stage-5.1 ROIs)
    # =========================================================================
    p1 = small_bgr.copy()
    rx0, ry0, rx1, ry1 = lane["roi"]
    p1_rx0, p1_ry0, p1_rx1, p1_ry1 = int(rx0 * sx), int(ry0 * sy), int(rx1 * sx), int(ry1 * sy)

    # Shade excluded ego car trapezoid subtly
    ego_poly = np.array([
        [int(0.36 * PW), int(0.55 * PH)],
        [int(0.64 * PW), int(0.55 * PH)],
        [int(0.72 * PW), int(0.84 * PH)],
        [int(0.28 * PW), int(0.84 * PH)],
    ], dtype=np.int32)
    ov1 = p1.copy()
    cv2.fillPoly(ov1, [ego_poly], (40, 40, 55))
    cv2.addWeighted(ov1, 0.35, p1, 0.65, 0, p1)
    cv2.polylines(p1, [ego_poly], True, (115, 125, 150), 1, cv2.LINE_AA)

    # Highlight Metal GPU Lane/Curb ROI
    cv2.rectangle(p1, (p1_rx0, p1_ry0), (p1_rx1, p1_ry1), (0, 225, 255), 2, cv2.LINE_AA)
    _put_text(p1, "METAL GPU LANE ROI [y:44-84%]", (p1_rx0 + 6, p1_ry0 + 15), 0.38, (0, 235, 255))

    # Highlight Minimap ROI (label cleanly to the right so it never overlaps turn banner!)
    mx0, my0, mx1, my1 = int(0.022 * PW), int(0.758 * PH), int(0.228 * PW), int(0.972 * PH)
    cv2.rectangle(p1, (mx0, my0), (mx1, my1), (206, 235, 82), 2, cv2.LINE_AA)
    _put_text(p1, "MINIMAP GEO+ROUTE", (mx1 + 5, my1 - 4), 0.34, (206, 235, 82))

    # Top header bar
    cv2.rectangle(p1, (0, 0), (PW, 24), (16, 20, 28), -1)
    _put_text(p1, f"1. GPU INPUT (720p) | t={t_sec:05.2f}s f={frame_idx}/{total_frames} | {s1_state} | {fsm_tag[:22]}", (8, 17), 0.40, (235, 242, 255))
    canvas[0:PH, 0:PW] = p1

    # =========================================================================
    # PANEL 2 (TOP-RIGHT): STAGE-5.1 METAL GPU SHADER OUTPUT + 64-BIN MTLBUFFER
    # =========================================================================
    p2 = np.full((PH, PW, 3), (12, 15, 20), dtype=np.uint8)
    # Upper view [y:24..274] shows darkened camera + exact MSL pixel mask
    view_h = 250
    bg_crop = cv2.resize(small_bgr, (PW, view_h), interpolation=cv2.INTER_AREA)
    bg_crop = (bg_crop.astype(np.float32) * 0.34).astype(np.uint8)

    # Build RGB classification mask from exact MSL boolean masks
    masks = lane["masks"]
    mh, mw = masks["yellow"].shape
    mask_img = np.zeros((mh, mw, 3), dtype=np.uint8)
    mask_img[masks["asphalt"]] = (138, 126, 24)    # Dark Teal = neutral asphalt
    mask_img[masks["sidewalk"]] = (35, 95, 255)    # Orange-Red = bright concrete sidewalk
    mask_img[masks["white"]] = (250, 250, 255)     # Crisp White = white lane line
    mask_img[masks["yellow"]] = (0, 240, 255)      # Bright Yellow = dual-flank yellow centerline
    any_hit = masks["asphalt"] | masks["sidewalk"] | masks["white"] | masks["yellow"]

    v_rx0, v_rx1 = int(0.04 * PW), int(0.96 * PW)
    v_ry0, v_ry1 = int(0.44 * view_h), int(0.84 * view_h)
    mask_resized = cv2.resize(mask_img, (v_rx1 - v_rx0, v_ry1 - v_ry0), interpolation=cv2.INTER_NEAREST)
    hit_resized = cv2.resize(any_hit.astype(np.uint8), (v_rx1 - v_rx0, v_ry1 - v_ry0), interpolation=cv2.INTER_NEAREST) > 0
    roi_slice = bg_crop[v_ry0:v_ry1, v_rx0:v_rx1]
    blended = cv2.addWeighted(roi_slice, 0.22, mask_resized, 0.78, 0)
    roi_slice[hit_resized] = blended[hit_resized]
    bg_crop[v_ry0:v_ry1, v_rx0:v_rx1] = roi_slice

    # Draw vertical yellowLineX & rightLaneX markers on upper shader output
    cv2.rectangle(bg_crop, (v_rx0, v_ry0), (v_rx1, v_ry1), (75, 90, 110), 1)
    y_conf = lane["yellowConf"]
    y_x = lane["yellowLineX"]
    r_x = lane["rightLaneX"]
    sw_r = lane["onSidewalkRisk"]

    if y_conf >= 0.35:
        yx_px = int((0.5 + 0.5 * y_x) * PW)
        cv2.line(bg_crop, (yx_px, v_ry0 - 10), (yx_px, v_ry1 + 6), (0, 240, 255), 2, cv2.LINE_AA)
        _put_text(bg_crop, f"YLW {y_x:+.2f}", (max(6, min(PW - 90, yx_px - 32)), max(16, v_ry0 - 14)), 0.38, (0, 240, 255))

    rx_px = int((0.5 + 0.5 * r_x) * PW)
    cv2.line(bg_crop, (rx_px, v_ry0 - 4), (rx_px, v_ry1 + 6), (255, 230, 60), 2, cv2.LINE_AA)
    _put_text(bg_crop, f"RLANE {r_x:+.2f}", (max(6, min(PW - 102, rx_px + 5)), v_ry0 + 14), 0.37, (255, 235, 80))

    # Legend pills inside top-left of upper view
    _put_text(bg_crop, "YLW:Centerline", (8, 16), 0.34, (0, 240, 255))
    _put_text(bg_crop, "WHT:Dash", (112, 16), 0.34, (250, 250, 255))
    _put_text(bg_crop, "TEAL:Asphalt", (184, 16), 0.34, (190, 180, 60))
    _put_text(bg_crop, "ORG:Sidewalk", (278, 16), 0.34, (60, 130, 255))

    p2[24 : 24 + view_h, 0:PW] = bg_crop

    # Bottom 64-bin exact MTLBuffer histogram [y:276..356]
    hx0, hy0, hx1, hy1 = 16, 280, PW - 16, PH - 10
    cv2.rectangle(p2, (hx0, hy0), (hx1, hy1), (20, 24, 32), -1)
    cv2.rectangle(p2, (hx0, hy0), (hx1, hy1), (55, 68, 88), 1)
    bins = lane["bins"]
    max_as = max(25.0, float(bins[:, 2].max()), float(bins[:, 3].max()))
    max_yw = max(8.0, float(bins[:, 0].max()), float(bins[:, 1].max()))
    hist_h = hy1 - hy0 - 16
    bw = (hx1 - hx0 - 4) / 64.0
    for b in range(64):
        bx0 = int(hx0 + 2 + b * bw)
        bx1 = max(bx0 + 1, int(hx0 + 2 + (b + 1) * bw) - 1)
        # Asphalt teal base bar
        ah = int(_clamp(bins[b, 2] / max_as, 0.0, 1.0) * hist_h)
        if ah > 0:
            cv2.rectangle(p2, (bx0, hy1 - 2 - ah), (bx1, hy1 - 2), (115, 108, 22), -1)
        # Sidewalk orange bar
        sh = int(_clamp(bins[b, 3] / max_as, 0.0, 1.0) * hist_h)
        if sh > 0:
            cv2.rectangle(p2, (bx0, hy1 - 2 - sh), (bx1, hy1 - 2), (40, 100, 240), -1)
        # White line tick
        wh = int(_clamp(bins[b, 1] / max_yw, 0.0, 1.0) * hist_h)
        if wh > 1:
            cv2.rectangle(p2, (bx0, hy1 - 2 - wh), (bx1, hy1 - 2), (245, 245, 250), -1)
        # Yellow centerline bright spike
        yh = int(_clamp(bins[b, 0] / max_yw, 0.0, 1.0) * hist_h)
        if yh > 1:
            cv2.rectangle(p2, (bx0, hy1 - 2 - yh), (bx1, hy1 - 2), (0, 240, 255), -1)

    # Mark yellowLineX & rightLaneX ticks on histogram
    if y_conf >= 0.35:
        tx = int(hx0 + 2 + _clamp((0.5 + 0.5 * y_x - 0.04) / 0.92, 0.0, 1.0) * (hx1 - hx0 - 4))
        cv2.line(p2, (tx, hy0 + 12), (tx, hy1 - 1), (0, 240, 255), 2)
    rtx = int(hx0 + 2 + _clamp((0.5 + 0.5 * r_x - 0.04) / 0.92, 0.0, 1.0) * (hx1 - hx0 - 4))
    cv2.line(p2, (rtx, hy0 + 12), (rtx, hy1 - 1), (255, 235, 70), 2)
    _put_text(p2, "MTLBuffer 64-Bin Atomic Histogram (384 x uint32 = 1.5KB)", (hx0 + 6, hy0 + 12), 0.34, (175, 195, 220))

    cv2.rectangle(p2, (0, 0), (PW, 24), (16, 20, 28), -1)
    sw_col = (60, 110, 255) if sw_r >= 0.55 else (180, 230, 180)
    _put_text(
        p2,
        f"2. STAGE-5.2 METAL GPU | yConf={y_conf:.2f} yX={y_x:+.2f} rLane={r_x:+.2f} swRisk={sw_r:.2f}",
        (8, 17),
        0.39,
        sw_col if sw_r >= 0.55 else (0, 235, 255),
    )
    canvas[0:PH, PW:W] = p2

    # =========================================================================
    # PANEL 3 (BOTTOM-LEFT): ANE VisionV31 (SemSeg Road+Vehicle + Depth + Traffic)
    # =========================================================================
    p3 = small_bgr.copy()
    road_m = cv2.resize(traf["roadMask"].astype(np.uint8), (PW, PH), interpolation=cv2.INTER_NEAREST) > 0
    veh_m = cv2.resize(traf["nonegoVehMask"].astype(np.uint8), (PW, PH), interpolation=cv2.INTER_NEAREST) > 0

    ov3 = p3.copy()
    ov3[road_m] = (80, 210, 80)       # Green = Road
    ov3[veh_m] = (235, 65, 245)       # Magenta = Non-Ego Vehicle
    cv2.addWeighted(ov3, 0.38, p3, 0.62, 0, p3)

    # Mini Depth Heatmap Inset (top-right of Panel 3)
    d_u8 = np.clip(traf["depth"] * 255.0, 0, 255).astype(np.uint8)
    d_col = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
    d_small = cv2.resize(d_col, (144, 81), interpolation=cv2.INTER_AREA)
    dx_in, dy_in = PW - 152, 30
    p3[dy_in : dy_in + 81, dx_in : dx_in + 144] = d_small
    cv2.rectangle(p3, (dx_in, dy_in), (dx_in + 144, dy_in + 81), (180, 195, 220), 1)
    _put_text(p3, "ANE DEPTH", (dx_in + 4, dy_in + 12), 0.33, (255, 235, 190))

    # Compact poleProx9 9-bin hazard strip at y=[118..140]
    p9 = traf["poleProx9"]
    bx_start, bx_end = int(0.10 * PW), int(0.90 * PW)
    b_span = (bx_end - bx_start) / 9.0
    for b in range(9):
        x_a = int(bx_start + b * b_span) + 2
        x_b = int(bx_start + (b + 1) * b_span) - 2
        pv = p9[b]
        col = (40, 70, 255) if pv >= 0.65 else ((40, 200, 255) if pv >= 0.45 else (70, 210, 110))
        cv2.rectangle(p3, (x_a, 118), (x_b, 134), (20, 24, 32), -1)
        fill_w = int(_clamp(pv, 0.0, 1.0) * (x_b - x_a))
        if fill_w > 0:
            cv2.rectangle(p3, (x_a, 118), (x_a + fill_w, 134), col, -1)
        cv2.rectangle(p3, (x_a, 118), (x_b, 134), (80, 95, 115), 1)
        _put_text(p3, f"{pv:.2f}", (x_a + 3, 130), 0.30, (240, 245, 250))

    # Lead Car target reticle
    lc = traf["leadCar"]
    if lc["present"]:
        lc_x = int((0.5 + 0.5 * lc["cx"]) * PW)
        lc_y = int(0.45 * PH)
        lc_hw = max(24, int(lc["width"] * PW * 0.5))
        lc_hh = max(20, int(lc_hw * 0.62))
        in_lane = abs(lc["cx"]) <= 0.38
        ret_col = (45, 75, 255) if (in_lane and lc["dist"] < 0.35) else ((0, 210, 255) if in_lane else (235, 110, 245))
        xA, yA = max(4, lc_x - lc_hw), max(138, lc_y - lc_hh)
        xB, yB = min(PW - 4, lc_x + lc_hw), min(PH - 6, lc_y + lc_hh)
        # Corner brackets
        cl = 12
        for (px_, py_, dx_, dy_) in [
            (xA, yA, cl, cl), (xB, yA, -cl, cl), (xA, yB, cl, -cl), (xB, yB, -cl, -cl)
        ]:
            cv2.line(p3, (px_, py_), (px_ + dx_, py_), ret_col, 2, cv2.LINE_AA)
            cv2.line(p3, (px_, py_), (px_, py_ + dy_), ret_col, 2, cv2.LINE_AA)
        tag_lc = f"{'IN-LANE' if in_lane else 'SIDE'} d={lc['dist']:.2f} cr={lc['closingRate']:+.2f}"
        _put_text(p3, tag_lc, (max(6, min(PW - 170, xA)), max(150, yA - 5)), 0.36, ret_col)

    olm = traf["openLaneMask"]
    olm_str = "".join("1" if v else "0" for v in olm)
    cv2.rectangle(p3, (0, 0), (PW, 24), (16, 20, 28), -1)
    _put_text(
        p3,
        f"3. ANE VisionV31 (0% GPU) | road={traf['roadFrac']:.2f} veh={traf['vehFrac']:.2f} open=[{olm_str}]",
        (8, 17),
        0.39,
        (130, 245, 155),
    )
    canvas[PH:H, 0:PW] = p3

    # =========================================================================
    # PANEL 4 (BOTTOM-RIGHT): SYNTHESIZED 2D BIRD'S-EYE VIEW (BEV) RADAR
    # =========================================================================
    p4 = np.full((PH, PW, 3), (12, 16, 24), dtype=np.uint8)
    ego_x, ego_y = PW // 2, PH - 56
    rad_scale_y = 248.0   # dist=1.0 -> 248px ahead of ego
    rad_scale_x = 245.0   # signed x=±1.0 -> ±245px from center

    # 1) 3-Lane openLaneMask corridor shading (Left / Center / Right)
    lane_x_bounds = [
        (ego_x - 210, ego_x - 70, "LEFT", olm[0]),
        (ego_x - 70, ego_x + 70, "CENTER", olm[1]),
        (ego_x + 70, ego_x + 210, "RIGHT", olm[2]),
    ]
    bev_ov = p4.copy()
    for lx0, lx1, lname, is_free in lane_x_bounds:
        col_fill = (35, 92, 55) if is_free else (35, 34, 92)
        cv2.rectangle(bev_ov, (lx0 + 2, 42), (lx1 - 2, ego_y + 18), col_fill, -1)
    cv2.addWeighted(bev_ov, 0.42, p4, 0.58, 0, p4)
    for lx0, lx1, lname, is_free in lane_x_bounds:
        col_b = (75, 225, 120) if is_free else (75, 85, 245)
        cv2.rectangle(p4, (lx0 + 2, 42), (lx1 - 2, ego_y + 18), (38, 48, 64), 1)
        _put_text(p4, f"{lname}:{'OPEN' if is_free else 'BLK'}", (lx0 + 28, 57), 0.35, col_b)

    # 2) Subtle concentric range rings (d=0.25, 0.50, 0.75)
    for frac in (0.25, 0.50, 0.75):
        rr = int(frac * rad_scale_y)
        cv2.ellipse(p4, (ego_x, ego_y), (rr, rr), 0, 195, 345, (42, 52, 68), 1, cv2.LINE_AA)
        _put_text(p4, f"{frac:.2f}", (ego_x + int(rr * 0.85), ego_y - int(rr * 0.48)), 0.30, (95, 110, 132))

    # 3) Orange sidewalk hazard zone when onSidewalkRisk >= 0.35
    if sw_r >= 0.35:
        sw_side_right = (r_x <= 0.0)
        sx0 = ego_x + 150 if sw_side_right else ego_x - 235
        sx1 = ego_x + 235 if sw_side_right else ego_x - 150
        ov_sw = p4.copy()
        cv2.rectangle(ov_sw, (sx0, 62), (sx1, ego_y + 18), (30, 105, 255), -1)
        cv2.addWeighted(ov_sw, 0.45, p4, 0.55, 0, p4)
        _put_text(p4, f"SW {sw_r:.2f}", (sx0 + 10, ego_y + 12), 0.35, (90, 175, 255))

    # 3b) Stage-5.2 Minimap Water Radar hazard bar (blue) when waterAhead >= 0.25
    if geo["landConf"] >= 0.35 and geo["waterAhead"] >= 0.25:
        cv2.rectangle(p4, (ego_x - 110, 26), (ego_x + 110, 41), (200, 155, 35), -1)
        _put_text(p4, f"WATER AHEAD {geo['waterAhead']:.2f} -> LAND {geo['landBearing']:+.2f}", (ego_x - 104, 38), 0.33, (255, 255, 255))

    # 4) Glowing Double-Yellow Centerline (`yellowLineX`)
    if y_conf >= 0.35:
        yx_bev = int(_clamp(ego_x + y_x * rad_scale_x, 30, PW - 30))
        cv2.line(p4, (yx_bev - 3, 62), (yx_bev - 3, ego_y + 20), (0, 230, 255), 2, cv2.LINE_AA)
        cv2.line(p4, (yx_bev + 3, 62), (yx_bev + 3, ego_y + 20), (0, 230, 255), 2, cv2.LINE_AA)
        _put_text(p4, "YLW", (yx_bev - 14, ego_y + 34), 0.33, (0, 235, 255))

    # 5) Dashed Cyan Target Right-Lane Centerline (`rightLaneX`)
    if lane["laneConf"] >= 0.35:
        rx_bev = int(_clamp(ego_x + r_x * rad_scale_x, 30, PW - 30))
        for yy_d in range(66, ego_y + 12, 16):
            cv2.line(p4, (rx_bev, yy_d), (rx_bev, min(ego_y + 12, yy_d + 8)), (255, 230, 70), 2, cv2.LINE_AA)

    # 6) Stage-5 4-Point Mint-Cyan GPS Path (`steer4 = [s10, s25, s50, s80]`)
    if route["active"]:
        s4 = route["steer4"]
        pts_gps = [(ego_x, ego_y - 16)]
        ring_ys = [0.18, 0.36, 0.60, 0.86]
        cx_acc = float(ego_x)
        for rk in range(4):
            cx_acc = _clamp(ego_x + s4[rk] * 180.0 * (0.45 + 0.55 * ring_ys[rk]), 40, PW - 40)
            cy_r = int(ego_y - ring_ys[rk] * rad_scale_y)
            pts_gps.append((int(cx_acc), cy_r))
        arr_gps = np.array(pts_gps, dtype=np.int32)
        cv2.polylines(p4, [arr_gps], False, (206, 238, 82), 3, cv2.LINE_AA)
        for px_g, py_g in pts_gps[1:]:
            cv2.circle(p4, (px_g, py_g), 4, (230, 255, 130), -1, cv2.LINE_AA)

    # Destination in minimap glowing garage pin
    if route["destInMinimap"]:
        dx_d = int(_clamp(ego_x + route["destBearing"] * 170.0, 44, PW - 44))
        dy_d = int(_clamp(ego_y - route["destDistNorm"] * rad_scale_y, 64, ego_y - 26))
        cv2.circle(p4, (dx_d, dy_d), 9, (180, 255, 80), 2, cv2.LINE_AA)
        _put_text(p4, f"PAY'N'SPRAY {route['destDistNorm']:.2f}", (max(10, dx_d - 52), dy_d - 12), 0.34, (190, 255, 110))

    # 7) vehProx9 (magenta blocks) + poleProx9 (amber/red diamonds) projected in 2D BEV
    vp9 = traf["vehProx9"]
    for b in range(9):
        bx_signed = ((0.10 + (b + 0.5) * (0.80 / 9.0)) - 0.5) * 2.0
        px_b = int(ego_x + bx_signed * rad_scale_x)
        if p9[b] >= 0.45:
            py_p = int(_clamp(ego_y - (1.0 - p9[b]) * rad_scale_y, 58, ego_y - 18))
            col_p = (40, 65, 255) if p9[b] >= 0.65 else (40, 200, 255)
            pts_dia = np.array([[px_b, py_p - 6], [px_b + 6, py_p], [px_b, py_p + 6], [px_b - 6, py_p]], dtype=np.int32)
            cv2.fillPoly(p4, [pts_dia], col_p)
        if vp9[b] >= 0.30:
            py_v = int(_clamp(ego_y - (1.0 - vp9[b]) * rad_scale_y, 58, ego_y - 18))
            cv2.circle(p4, (px_b, py_v), 5, (235, 70, 245), -1, cv2.LINE_AA)

    # 8) Lead Car 2D Bounding Box + Closing-Rate Vector
    if lc["present"]:
        lx_b = int(_clamp(ego_x + lc["cx"] * rad_scale_x, 45, PW - 45))
        ly_b = int(_clamp(ego_y - lc["dist"] * rad_scale_y, 68, ego_y - 28))
        lhw = max(14, int(lc["width"] * 120.0))
        lhh = 18
        in_lane = abs(lc["cx"]) <= 0.38
        lcol = (55, 85, 255) if (in_lane and lc["dist"] < 0.35) else ((0, 215, 255) if in_lane else (225, 95, 235))
        cv2.rectangle(p4, (lx_b - lhw, ly_b - lhh), (lx_b + lhw, ly_b + lhh), lcol, 2, cv2.LINE_AA)
        _put_text(p4, f"CAR d={lc['dist']:.2f}", (max(10, lx_b - 30), ly_b - lhh - 5), 0.33, lcol)
        if abs(lc["closingRate"]) >= 0.06:
            # Positive closingRate -> approaching downward toward ego
            ay = int(_clamp(lc["closingRate"] * 45.0, -30.0, 30.0))
            acol = (45, 75, 255) if ay > 0 else (80, 235, 130)
            cv2.arrowedLine(p4, (lx_b, ly_b), (lx_b, ly_b + ay), acol, 2, cv2.LINE_AA, tipLength=0.35)

    # 9) CPU SF Steering/Throttle Arc from Ego Car
    steer_pts = []
    arc_len = max(24.0, (0.35 + 0.65 * r2) * 95.0)
    for step in range(9):
        u = step / 8.0
        ax = int(ego_x + lx * u * u * 105.0)
        ay = int(ego_y - 18 - u * arc_len)
        steer_pts.append((ax, ay))
    act_col = (55, 85, 255) if l2 > 0.10 else (85, 245, 145)
    cv2.polylines(p4, [np.array(steer_pts, dtype=np.int32)], False, act_col, 3, cv2.LINE_AA)

    # Ego Car Icon at Bottom Center
    cv2.rectangle(p4, (ego_x - 15, ego_y - 18), (ego_x + 15, ego_y + 18), (225, 235, 250), 2, cv2.LINE_AA)
    cv2.rectangle(p4, (ego_x - 13, ego_y - 16), (ego_x + 13, ego_y + 16), (48, 82, 132), -1)
    cv2.rectangle(p4, (ego_x - 10, ego_y - 11), (ego_x + 10, ego_y - 3), (140, 215, 255), -1)  # windshield
    _put_text(p4, "EGO", (ego_x - 13, ego_y + 12), 0.33, (245, 250, 255))

    # Bottom HUD bar inside BEV
    cv2.rectangle(p4, (0, PH - 24), (PW, PH), (16, 20, 28), -1)
    s4_str = ",".join(f"{v:+.2f}" for v in route["steer4"])
    _put_text(
        p4,
        f"SF: LX={lx:+.2f} R2={r2:.2f} L2={l2:.2f} | GPS s4=[{s4_str}] turn={route['turnAheadDeg']:+.0f}deg",
        (8, PH - 7),
        0.36,
        (215, 235, 250),
    )

    cv2.rectangle(p4, (0, 0), (PW, 24), (16, 20, 28), -1)
    _put_text(
        p4,
        f"4. 2D BEV | open=[{olm_str}] | GEO wA={geo['waterAhead']:.2f} rA={geo['roadAhead']:.2f} c={geo['landConf']:.2f}",
        (8, 17),
        0.38,
        (206, 240, 110),
    )
    canvas[PH:H, PW:W] = p4

    # Crisp 2px quadrant dividers
    cv2.line(canvas, (PW, 0), (PW, H), (55, 70, 92), 2)
    cv2.line(canvas, (0, PH), (W, PH), (55, 70, 92), 2)
    return canvas


def main() -> int:
    _ensure_v40_venv()
    import coremltools as ct
    import cv2
    import numpy as np

    ap = argparse.ArgumentParser(description="Render 4-Panel Stage-5.1 Metal GPU + ANE + 2D BEV Visualizer MP4")
    ap.add_argument("--mp4", required=True, help="Source 0%-HUD MP4 (read-only)")
    ap.add_argument("--actions", default="", help="Optional aligned .actions.jsonl (read-only)")
    ap.add_argument("--out-mp4", required=True, help="Output MP4 path (must be inside hud_review/)")
    ap.add_argument("--qa-dir", default="", help="Optional directory to save 3 sample QA JPEGs")
    ap.add_argument("--model", default=str(DEFAULT_COREML))
    args = ap.parse_args()

    out_path = Path(args.out_mp4).resolve()
    if "v40_sprint_dataset" in str(out_path):
        raise SystemExit("REFUSED: Never write HUD/BEV outputs into v40_sprint_dataset/!")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qa_dir = Path(args.qa_dir).resolve() if args.qa_dir else None
    if qa_dir:
        qa_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    vis_model = ct.models.CompiledMLModel(str(args.model), compute_units=ct.ComputeUnit.CPU_AND_NE)
    load_sec = time.time() - t0

    actions = load_actions_jsonl(Path(args.actions)) if args.actions else []
    cap = cv2.VideoCapture(str(args.mp4))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open {args.mp4}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(actions) or 1

    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None

    tracker = Stage51TrafficTrackerParity()
    qa_targets = {max(1, int(total_frames * 0.18)), max(2, int(total_frames * 0.52)), max(3, int(total_frames * 0.85))}
    qa_saved: List[str] = []

    stats = {
        "frames": 0,
        "yellow45": 0,
        "lane45": 0,
        "sw55": 0,
        "leadInLane": 0,
        "anyLaneOpen": 0,
        "routeActive": 0,
        "destInMinimap": 0,
        "aneMsSum": 0.0,
    }

    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t_sec = idx / float(fps)
        row = actions[idx] if idx < len(actions) else None

        # 1. ANE VisionV31 inference (CPU_AND_NE, 0% GPU)
        img_rgb = cv2.cvtColor(cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        inp = np.transpose(img_rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
        ta = time.perf_counter()
        out_v = vis_model.predict({"image": inp})
        stats["aneMsSum"] += (time.perf_counter() - ta) * 1000.0

        depth_hw = np.asarray(out_v["depth"]).squeeze()
        sem_chw = np.asarray(out_v["sem_logits"]).squeeze()

        # 2. Stage-5.1 Traffic + RoadSeg + poleProx9 + openLaneMask
        traf = tracker.step(depth_hw, sem_chw, t_sec)
        # 3. Stage-5.2 Metal GPU MSL 1:1 Lane & Curb parity (with RoadSemSeg sector_road_frac fusion!)
        lane = run_stage51_gpu_lane_parity(
            bgr,
            corridor_road9=traf["corridorRoad9"],
            road_center_x=traf["roadCenterX"],
            road_frac=traf["roadFrac"],
            mask_ego_car=True,
            sector_road_frac=traf["sectorRoadFrac"],
        )
        # 4. Stage-5 Minimap 4-Point Route + Stage-5.2 Minimap Water/Road Radar parity
        route = scan_stage5_minimap_route_parity(bgr, row)
        geo = scan_stage52_minimap_geo_parity(bgr)

        stats["frames"] += 1
        if lane["yellowConf"] >= 0.45:
            stats["yellow45"] += 1
        if lane["laneConf"] >= 0.45:
            stats["lane45"] += 1
        if lane["onSidewalkRisk"] >= 0.55:
            stats["sw55"] += 1
        if traf["leadCar"]["present"] and abs(traf["leadCar"]["cx"]) <= 0.38:
            stats["leadInLane"] += 1
        if any(traf["openLaneMask"]):
            stats["anyLaneOpen"] += 1
        if route["active"]:
            stats["routeActive"] += 1
        if route["destInMinimap"]:
            stats["destInMinimap"] += 1

        frame_out = render_4panel_frame(bgr, lane, traf, route, geo, row, idx, total_frames, t_sec)
        ff.stdin.write(frame_out.tobytes())

        if qa_dir and idx in qa_targets:
            qp = qa_dir / f"bev_qa_f{idx:04d}_{t_sec:05.1f}s.jpg"
            cv2.imwrite(str(qp), frame_out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            qa_saved.append(str(qp))

        idx += 1

    cap.release()
    ff.stdin.close()
    rc = ff.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg exited with {rc}")

    wall = time.time() - t0
    n = max(1, stats["frames"])
    summary = {
        "schemaVersion": "v1.1-stage52-gpu-bev-visualizer",
        "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sourceMp4": str(args.mp4),
        "outputMp4": str(out_path),
        "outputSizeBytes": out_path.stat().st_size,
        "framesProcessed": stats["frames"],
        "fps": round(fps, 3),
        "durationSec": round(stats["frames"] / float(fps), 2),
        "perf": {
            "modelLoadSec": round(load_sec, 2),
            "totalWallSec": round(wall, 2),
            "visionAneMeanMs": round(stats["aneMsSum"] / n, 2),
            "renderFps": round(stats["frames"] / max(0.1, wall), 1),
        },
        "stage51RatesPct": {
            "yellowConf_ge_045": round(100.0 * stats["yellow45"] / n, 2),
            "laneConf_ge_045": round(100.0 * stats["lane45"] / n, 2),
            "onSidewalkRisk_ge_055": round(100.0 * stats["sw55"] / n, 2),
            "leadCarInLane": round(100.0 * stats["leadInLane"] / n, 2),
            "anyOpenLaneFree": round(100.0 * stats["anyLaneOpen"] / n, 2),
            "routeActive": round(100.0 * stats["routeActive"] / n, 2),
            "destInMinimap": round(100.0 * stats["destInMinimap"] / n, 2),
        },
        "qaSamples": qa_saved,
    }
    sum_path = out_path.with_name(out_path.stem + "_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
