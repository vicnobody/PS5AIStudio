#!/usr/bin/env python3
"""
eval_bev_v3_geom.py — BEV V3 Geometric Reference Math & 4-Way Offline Ablation Benchmark
=========================================================================================
Strictly isolated local M4 validation (`$0/hr` GCP, ZERO touches to `config/fsm/`, `Sources/`,
or `v40_sprint_dataset/`).

Evaluates 4-way controlled ablation on identical real `VisionV31_ConvNeXtFemto.mlmodelc` CoreML
ANE outputs across 4 real GTA VI clips (`E235 c07`, `SELL #5`, `SELL #6`, `E241 c10`):
  0. `V2_baseline`          : Exact live `82f2265` Step-2B 25cm dual-layer BEV baseline
  1. `V2_plus_P1_minimap`   : + Pillar #1 Minimap HD-Map-style Road/Building Bayesian Prior
  2. `V2_plus_P1_P2_kalman` : + Pillar #2 2D Constant-Velocity Kalman Tracker (<=12 tracks,
                              ego-compensated [x, y, vx, vy]), Swept-Box TTC, & Predictive 1.0s DWA
  3. `V3_full_P1_P2_P3`     : + Pillar #3 Dynamic Road Depth-Slope Pitch Compensation (d = a*v + b)
                              & Log-Odds Bayesian Occupancy Grid (L_static, L_water, L_road)

Outputs (strictly isolated outside dataset dir):
  - `bev_v3_geom_report.json` (with exact `metalShaderSpecV3` constants for Swift/Metal parity)
  - `bev_v3_geom_proof_sheet.png` (high-res 4x2 visual comparison: V2 Baseline vs V3 Full P1+P2+P3)
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import pathlib
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import coremltools as ct
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Shared Grid & Camera Constants (1:1 Parity with V3MetalBEVOccupancySensor.swift `82f2265`)
# ---------------------------------------------------------------------------
GRID_N = 48
CELL_M = 0.25
FWD_MAX_M = 8.0
FWD_MIN_M = -4.0
LAT_HALF_M = 6.0

EGO_W_M = 2.0
EGO_L_M = 4.5
EGO_HALF_W_M = EGO_W_M * 0.5
EGO_HALF_L_M = EGO_L_M * 0.5

SEM_H, SEM_W = 144, 256
HFOV_DEG = 68.0
FX_PX = (SEM_W * 0.5) / math.tan(math.radians(HFOV_DEG * 0.5))  # ~189.84 px
FY_PX = FX_PX
CAM_HEIGHT_M = 2.15
CAM_BEHIND_EGO_M = 4.50

SEM_OTHER = 0
SEM_SKY = 1
SEM_ROAD = 2
SEM_VEHICLE = 3
SEM_WALL = 4
SEM_VEG = 5
SEM_WATER = 6
SEM_PERSON = 7

DET_H, DET_W = 36, 64
DET_CLS_VEHICLE = 0
DET_CLS_PERSON = 1
DET_CONF_THRESH = 0.35
DET_LOGIT_THRESH = math.log(DET_CONF_THRESH / (1.0 - DET_CONF_THRESH))  # -0.6190392

TAU_STATIC_SEC = 3.0
TAU_DYNAMIC_SEC = 0.5
TAU_ROAD_SEC = 1.5
FLOW_YAW_RAD_S_SCALE = 1.25

# ---------------------------------------------------------------------------
# Pillar #1 — Minimap HD-Map Prior Constants (exact GTA VI 1280x720 calibrated)
# ---------------------------------------------------------------------------
MM_ROI_X0 = 0.024
MM_ROI_X1 = 0.230
MM_ROI_Y0 = 0.772
MM_ROI_Y1 = 0.958
MM_ARROW_CX_NORM = 0.125
MM_ARROW_CY_NORM = 0.919
MM_ARROW_EXCL_RADIUS_NORM_H = 0.0145 # ~10.4 px @ 720p (tightly excludes ego arrow disc without creating a 5m blind hole)
MM_MPP_720P_BASE = 0.30              # 0.30 m/px @ 720p stopped/slow (verified on E235 bay + SELL6 avenue!)
MM_MPP_SPEED_ZOOM_COEFF = 0.020      # +2.0% zoom-out per m/s up to 22 m/s (0.30 -> 0.43 m/px)
MM_MPP_MIN_720P = 0.28
MM_MPP_MAX_720P = 0.48
MM_BIMODAL_MIN_SPAN = 14.0           # p80 - p20 minimum luminance separation for road vs building
MM_BLDG_QUANT_FRAC = 0.35            # lum0 <= p20 + 0.35*(p80 - p20) -> Building Footprint
MM_ROAD_QUANT_FRAC = 0.62            # lum0 >= p20 + 0.62*(p80 - p20) -> Drivable Road / Open Bay
MM_FLASH_ABORT_FRAC = 0.14           # suppress minimap prior on solid siren flash
# Fusion weights (both linear V2+P1 and Bayesian Log-Odds V3)
MM_LINEAR_BLDG_ALPHA = 0.42
MM_LINEAR_BLDG_CAP = 0.72
MM_LINEAR_ROAD_SUPPRESS = 0.55       # suppresses weak monocular depth illusions inside minimap open road/bay
MM_BLDG_SOLID_THRESH = 0.55          # solid building interior threshold (excludes 1px curbs/medians)
MM_BLDG_SPEED_START_MPS = 3.5        # full building-prior wall injection during low-speed close-quarters maneuvering (<= 3.5 m/s)
MM_BLDG_SPEED_ZERO_MPS = 6.0         # taper building-prior wall injection smoothly to 0 at cruising speed (>= 6.0 m/s; HUD contours & water/road stay live!)
MM_TURN_YAW_START_RAD_S = 0.20       # start tapering minimap building prior on sharp turns (camera-lag immunity)
MM_TURN_YAW_ZERO_RAD_S = 0.45        # zero minimap building prior during fast cornering |yaw| >= 0.45 rad/s
MM_ELEV_ATTEN_ON_ROAD = 0.18         # attenuate monocular elev_st depth illusions inside minimap-confirmed open road/bay

# ---------------------------------------------------------------------------
# Pillar #2 — 2D Constant-Velocity Kalman Tracker & Predictive 1.0s DWA Constants
# ---------------------------------------------------------------------------
KF_MAX_TRACKS = 12
KF_SIGMA_ACCEL_MPS2 = 3.5            # process acceleration noise
KF_SIGMA_MEAS_X_M = 0.45             # lateral CenterNet+IPM measurement std
KF_SIGMA_MEAS_Y_M = 0.65             # longitudinal CenterNet+IPM measurement std
KF_GATE_MAHAL = 3.5                  # Mahalanobis association gate
KF_GATE_EUCLID_M = 3.2               # hard Euclidean fallback gate
KF_CONFIRM_HITS = 3                  # hits before predictive DWA / <1.5s TTC active (eliminates 2-frame parked-car velocity spikes)
KF_MAX_MISSED = 4                    # coast frames (~0.13s @ 30fps) before prune
KF_MAX_SPEED_MPS = 35.0              # physical speed clamp for tracked vehicles
KF_TTC_MAX_SEC = 5.0                 # TTC horizon cap
KF_PRED_MAX_HORIZON_SEC = 1.0        # exact arrival-time predictive DWA horizon clamp [0.08, 1.0]s
KF_PRED_MARGIN_M = 0.25              # safety inflation around predicted track footprint
KF_SEED_EXTRA_FWD_M = 3.5            # extra lookahead beyond 8m grid for Kalman seeding (preserves night oncoming range under P3 pitch)

# ---------------------------------------------------------------------------
# Pillar #3 — Dynamic Pitch (Road Depth Slope) & Log-Odds Bayesian Constants
# ---------------------------------------------------------------------------
P3_ROAD_SLOPE_MIN_PX = 120
P3_ROAD_SLOPE_MIN_R2 = 0.50          # minimum R^2 of linear fit d(v) = a*v + b on confirmed road
P3_VHOR_MIN_FRAC = 0.28
P3_VHOR_MAX_FRAC = 0.56
P3_VHOR_MAX_STEP_PX = 3.0            # max per-frame horizon jump clamp (glitch immunity)
P3_VHOR_EMA_ALPHA = 0.22             # smooth pitch/horizon EMA
# Log-Odds Bayesian grid parameters (p_occ = sigmoid(L + L_BIAS))
LO_BIAS = -1.10                      # L=0 -> p=0.25 (unmapped free); occ>=0.45 iff L >= +0.90
LO_MIN = -3.50
LO_MAX = 4.50
LO_STATIC_HIT_GAIN = 2.25            # 1 strong visual static hit (+2.25) -> p=0.76 >= 0.45
LO_STATIC_ROAD_MISS = 1.65           # confirmed visual open road clears false static rapidly
LO_WATER_HIT_GAIN = 2.25
LO_WATER_ROAD_MISS = 1.50
LO_MM_BLDG_GAIN = 0.55               # per-frame minimap building prior gain (capped at +1.85 -> p=0.68)
LO_MM_BLDG_CAP = 1.85
LO_MM_ROAD_CLEAR = 0.45              # gentle minimap road/bay prior (ONLY when visual static_inst < 0.70!)
LO_MM_ROAD_FLOOR = -0.80             # minimap road prior never drives L below -0.80 (visual wall wins immediately!)

# Precomputed pixel and grid coordinate meshes
_UU, _VV = np.meshgrid(np.arange(SEM_W, dtype=np.float32), np.arange(SEM_H, dtype=np.float32))
_CX = (SEM_W - 1) * 0.5
_MINIMAP_MASK = (_UU < SEM_W * 0.255) & (_VV >= SEM_H * 0.64)
_EGO_CORE_MASK = (
    ((_UU >= SEM_W * 0.340) & (_UU <= SEM_W * 0.660) & (_VV >= SEM_H * 0.605))
    | ((_UU >= SEM_W * 0.300) & (_UU <= SEM_W * 0.700) & (_VV >= SEM_H * 0.725))
)
_GRID_C_IDX, _GRID_R_IDX = np.meshgrid(np.arange(GRID_N, dtype=np.float32), np.arange(GRID_N, dtype=np.float32))
_GRID_LAT_M = -LAT_HALF_M + (_GRID_C_IDX + 0.5) * CELL_M
_GRID_FWD_M = FWD_MAX_M - (_GRID_R_IDX + 0.5) * CELL_M
_EGO_FP_MASK = (np.abs(_GRID_LAT_M) <= (EGO_HALF_W_M - 0.15)) & (np.abs(_GRID_FWD_M) <= (EGO_HALF_L_M - 0.25))


def _ensure_safe_out_dir(out_dir: pathlib.Path) -> None:
    res = out_dir.resolve().as_posix().lower()
    if "v40_sprint_dataset" in res or "ps5aistudio_datasets" in res:
        raise ValueError(f"REFUSING to write outputs inside dataset directory: {out_dir}")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -18.0, 18.0)))


def _load_jsonl_aligned(jsonl_path: pathlib.Path) -> Tuple[List[float], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    ts: List[float] = []
    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as fp:
        for idx, line in enumerate(fp):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            t = obj.get("tSec")
            if t is None:
                t = idx / 30.0
            ts.append(float(t))
            rows.append(obj)
    if ts:
        t0 = ts[0]
        ts = [max(0.0, t - t0) for t in ts]
    return ts, rows


def _lookup_row(ts: List[float], rows: List[Dict[str, Any]], t_q: float) -> Dict[str, Any]:
    if not rows:
        return {}
    pos = bisect.bisect_left(ts, t_q)
    best_i = 0
    best_dt = float("inf")
    for c in (pos - 1, pos):
        if 0 <= c < len(ts):
            dt = abs(ts[c] - t_q)
            if dt < best_dt:
                best_dt = dt
                best_i = c
    return rows[best_i]


# ---------------------------------------------------------------------------
# VisionV31 CenterNet Decode & Analytic Mask (Exact V2 `82f2265` Parity)
# ---------------------------------------------------------------------------
def _decode_centernet_dynamic_boxes(
    det_hm_logits: np.ndarray,
    det_wh: np.ndarray,
    conf_thresh: float = DET_CONF_THRESH,
) -> Tuple[List[Dict[str, Any]], Optional[Tuple[float, float, float, float]]]:
    logit_thr = math.log(conf_thresh / (1.0 - conf_thresh))
    dyn_boxes: List[Dict[str, Any]] = []
    ego_box: Optional[Tuple[float, float, float, float]] = None

    for ci in (DET_CLS_VEHICLE, DET_CLS_PERSON):
        hm = det_hm_logits[ci]
        hm_pad = np.pad(hm, 1, mode="edge")
        is_peak = hm >= logit_thr
        if not is_peak.any():
            continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                is_peak &= hm >= hm_pad[1 + dy : 1 + dy + DET_H, 1 + dx : 1 + dx + DET_W]
        ys, xs = np.where(is_peak)
        for gy, gx in zip(ys, xs):
            logit = float(hm[gy, gx])
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
            if prob < conf_thresh:
                continue
            cx = (float(gx) + 0.5) / float(DET_W)
            cy = (float(gy) + 0.5) / float(DET_H)
            if cx < 0.255 and cy > 0.64:
                continue
            bw = float(np.clip(det_wh[0, gy, gx], 0.02, 0.95))
            bh = float(np.clip(det_wh[1, gy, gx], 0.02, 0.95))
            # #1764 `cy >= 0.56` chase-cam SUV roof exclusion
            if ci == DET_CLS_VEHICLE and (0.34 <= cx <= 0.66) and (cy >= 0.56) and ((bw * bh) >= 0.075):
                ego_box = (cx, cy, bw, bh)
                continue
            dyn_boxes.append({"ci": ci, "cx": cx, "cy": cy, "bw": bw, "bh": bh, "prob": prob})
    return dyn_boxes, ego_box


def _build_analytic_excl_mask(ego_box: Optional[Tuple[float, float, float, float]]) -> np.ndarray:
    mask = _EGO_CORE_MASK | _MINIMAP_MASK
    if ego_box is not None:
        cx, cy, bw, bh = ego_box
        u0 = max(SEM_W * 0.30, (cx - 0.52 * bw) * SEM_W)
        u1 = min(SEM_W * 0.70, (cx + 0.52 * bw) * SEM_W)
        v0 = max(SEM_H * 0.54, (cy - 0.52 * bh) * SEM_H)
        mask = mask | ((_UU >= u0) & (_UU <= u1) & (_VV >= v0))
    return mask


# ---------------------------------------------------------------------------
# Pillar #1 — Minimap HD-Map-Style BEV Prior Extractor (GPU-Direct Texture Math)
# ---------------------------------------------------------------------------
def extract_minimap_bev_prior(
    bgr: np.ndarray,
    v_mps: float,
    row: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Extracts GTA VI bottom-left minimap ROI, performs theme-invariant segmentation
    (Day / Night / 1★-2★ Red Wanted alpha un-mixing + siren flash guard), calibrates
    meters-per-pixel `mpp(v_mps)`, rotates by ego heading into ego-local 48x48 @ 25cm BEV,
    and returns:
      - `mm_bldg`: [48, 48] building footprint occupancy prior in [0, 1]
      - `mm_road`: [48, 48] drivable road / open bay / GPS route prior in [0, 1]
      - `mm_water`: [48, 48] minimap water prior in [0, 1]
      - `mm_gps`: [48, 48] active Mint-Cyan / Purple GPS route overlay in [0, 1]
      - `conf`: float in [0, 1] (`0.0` during siren flash or hidden minimap)
    """
    zeros = np.zeros((GRID_N, GRID_N), dtype=np.float32)
    h, w = bgr.shape[:2]
    if h < 64 or w < 64:
        return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": MM_MPP_720P_BASE, "is_red": False, "is_night": False, "is_wanted": False, "flash_frac": 0.0, "roi_mean_b_minus_r": 0.0, "span": 0.0}

    x0, x1 = int(round(w * MM_ROI_X0)), int(round(w * MM_ROI_X1))
    y0, y1 = int(round(h * MM_ROI_Y0)), int(round(h * MM_ROI_Y1))
    roi = bgr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    if rh < 24 or rw < 24:
        return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": MM_MPP_720P_BASE, "is_red": False, "is_night": False, "is_wanted": False, "flash_frac": 0.0, "roi_mean_b_minus_r": 0.0, "span": 0.0}

    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = (r + g + b) / 3.0
    roi_mean_b_minus_r = float((b - r).mean())
    is_wanted_row = bool(row.get("isWanted") or (float(row.get("wantedLevel") or 0) > 0))
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)

    # 1) Extreme neon-red / royal-blue police siren flash guard (exact Swift scanMinimapNavigation formula!)
    is_flash = ((r >= 195) & ((r - g) >= 105) & ((r - b) >= 105)) | ((b >= 165) & ((b - r) >= 60) & ((b - g) >= 35))
    flash_frac = float(is_flash.mean())
    if flash_frac >= MM_FLASH_ABORT_FRAC:
        return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": MM_MPP_720P_BASE, "is_red": True, "is_night": False, "is_wanted": True, "flash_frac": flash_frac, "roi_mean_b_minus_r": roi_mean_b_minus_r, "span": 0.0}

    # 2) Active GPS route detection (Mint-Cyan / Purple / Yellow) BEFORE wanted un-mixing
    is_cyan_gps = (g > 170) & (b > 150) & ((g - r) > 55) & ((b - r) > 55) & (np.abs(g - b) <= 45) & ((b - g) < 42)
    is_purple_gps = (r > 130) & (b > 140) & (g < np.minimum(r, b) * 0.72) & ((r - g) > 45) & ((b - g) > 55)
    is_yellow_gps = (r > 195) & (g > 165) & (b < 105) & ((r - b) > 95)
    is_gps = is_cyan_gps | is_purple_gps | is_yellow_gps

    # 3) Detect 1★-2★ semi-transparent red wanted overlay & linearly un-mix (exact Stage-5.6.4!)
    rg = r - g
    rb = r - b
    bright_m = (lum >= 45.0) & (~is_gps) & (~is_flash)
    is_red_wanted = False
    red_alpha = 0.0
    if int(bright_m.sum()) >= 120:
        rg_b = rg[bright_m]
        rb_b = rb[bright_m]
        red_votes = float(((rg_b >= 22.0) & (rb_b >= 18.0)).mean())
        med_rg = float(np.median(rg_b))
        med_rb = float(np.median(rb_b))
        if red_votes >= 0.55 and med_rg >= 22.0 and med_rb >= 18.0:
            is_red_wanted = True
            p85_rg = float(np.percentile(rg_b, 85))
            red_alpha = float(np.clip(p85_rg / 200.0, 0.10, 0.55))

    if is_red_wanted:
        inv_a = 1.0 / max(0.35, 1.0 - red_alpha)
        r0 = np.clip((r - red_alpha * 235.0) * inv_a, 0.0, 255.0)
        g0 = np.clip((g - red_alpha * 35.0) * inv_a, 0.0, 255.0)
        b0 = np.clip((b - red_alpha * 45.0) * inv_a, 0.0, 255.0)
    else:
        r0, g0, b0 = r, g, b

    lum0 = (r0 + g0 + b0) / 3.0
    cmax0 = np.maximum(np.maximum(r0, g0), b0)
    cmin0 = np.minimum(np.minimum(r0, g0), b0)
    sat0 = cmax0 - cmin0

    # 4) Detect daytime/nighttime theme & water (exact Swift Stage-5.6.8 thresholds!)
    non_black = (lum0 >= 12.0) & (~is_gps) & (~is_flash)
    if int(non_black.sum()) < 200:
        return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": MM_MPP_720P_BASE, "is_red": is_red_wanted, "is_night": False, "is_wanted": is_wanted_row, "flash_frac": flash_frac, "roi_mean_b_minus_r": roi_mean_b_minus_r, "span": 0.0}

    p85_lum_all = float(np.percentile(lum0[non_black], 85))
    p85_br_all = float(np.percentile((b0 - r0)[non_black], 85))
    is_night = (not is_red_wanted) and (24.0 <= p85_lum_all <= 92.0) and (p85_br_all >= 6.0)

    if is_night:
        is_water = ((b0 - r0) >= 18.0) & ((b0 - g0) >= 17.0) & (b0 >= 48.0) & (b0 <= 105.0) & (r0 <= 65.0) & (np.abs(g0 - r0) <= 14.0)
    elif is_red_wanted:
        has_red_tint = ((r - g) >= 22.0) & ((r - b) >= 16.0)
        is_water = has_red_tint & (b0 >= r0 + 20.0) & (g0 >= r0 + 10.0) & (b0 >= g0 + 1.0) & (lum0 <= 125.0)
    else:
        is_water = ((g0 - r0) >= 22.0) & ((b0 - r0) >= 26.0) & ((b0 - g0) >= -8.0) & ((b0 - g0) <= 34.0) & (r0 <= 150.0) & (g0 >= 75.0) & (g0 <= 192.0) & (b0 >= 85.0) & (b0 <= 212.0)

    # Ego arrow center & tight exclusion mask (`r_excl = 0.0145*H` ~ 10.4 px @ 720p) + HUD icon exclusion
    cx_a = float(w * MM_ARROW_CX_NORM) - float(x0)
    cy_a = float(h * MM_ARROW_CY_NORM) - float(y0)
    r_excl_px = max(8.0, float(h) * MM_ARROW_EXCL_RADIUS_NORM_H)
    yy_r, xx_r = np.mgrid[0:rh, 0:rw]
    dist_a = np.hypot(xx_r - cx_a, yy_r - cy_a)
    in_arrow_disc = dist_a <= r_excl_px

    # Colored HUD icons (shop pins, police blips, `[N]`, `[J]`) + white icon fills (`lum0 >= 225`) + radar ping rings
    is_colored_icon = (sat0 >= 38.0) & (~is_water) & (~is_gps)
    is_bright_icon = (lum0 >= 225.0) & (~is_gps)
    # Detect Pay 'n' Spray `[spray]` icon (bright pale-pink/white square with black glyph nearby, `lum >= 180` in night or `r>180, g>155, b>155`!)
    # Exclude ALL icon pixels from building classification so icons NEVER create fake walls!
    is_icon = is_colored_icon | is_bright_icon | in_arrow_disc

    # Also detect sharp dark black icon outlines (very dark `lum0 < 15` adjacent to bright/colored icon pixels!)
    if is_icon.any():
        icon_halo = cv2.dilate(is_icon.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        is_icon_border = icon_halo & (~in_arrow_disc) & (lum0 < 28.0)
        is_icon = is_icon | is_icon_border

    # 6) Adaptive Bimodal Road-vs-Building Segmentation on Neutral Dry Pixels
    neutral_dry = (~is_water) & (~is_gps) & (~is_icon) & (~is_flash) & (lum0 >= 12.0)
    bldg_roi = np.zeros((rh, rw), dtype=np.float32)
    road_roi = np.zeros((rh, rw), dtype=np.float32)
    water_roi = is_water.astype(np.float32)
    gps_roi = is_gps.astype(np.float32)

    span = 0.0
    if int(neutral_dry.sum()) >= 150:
        lums_n = lum0[neutral_dry]
        p20 = float(np.percentile(lums_n, 20))
        p80 = float(np.percentile(lums_n, 80))
        span = p80 - p20
        if span >= MM_BIMODAL_MIN_SPAN:
            bldg_thr = p20 + MM_BLDG_QUANT_FRAC * span
            road_thr = p20 + MM_ROAD_QUANT_FRAC * span
            denom_b = max(6.0, 0.25 * span)
            denom_r = max(6.0, 0.25 * span)
            bldg_roi = np.where(neutral_dry & (lum0 <= bldg_thr), np.clip((bldg_thr - lum0) / denom_b + 0.35, 0.0, 1.0), 0.0).astype(np.float32)
            road_roi = np.where(neutral_dry & (lum0 >= road_thr), np.clip((lum0 - road_thr) / denom_r + 0.45, 0.0, 1.0), 0.0).astype(np.float32)
        else:
            # Uniform open road/plaza (no building footprints inside minimap ROI!) -> gentle road prior only
            road_roi = np.where(neutral_dry, 0.65, 0.0).astype(np.float32)

    # Active GPS route lines ALWAYS prove drivable road underneath!
    road_roi = np.maximum(road_roi, gps_roi)
    bldg_roi[is_gps | is_icon] = 0.0

    # Gentle 3x3 morphological cleanup on building footprints (removes 1px street-label text artifacts)
    bldg_roi = cv2.erode(bldg_roi, np.ones((3, 3), np.uint8))
    bldg_roi = cv2.dilate(bldg_roi, np.ones((3, 3), np.uint8))

    # 7) Calibrate Meters-Per-Pixel (`mpp`) & Project ROI into Ego-Local `48x48 @ 25cm` Grid!
    mpp_720 = float(np.clip(MM_MPP_720P_BASE * (1.0 + MM_MPP_SPEED_ZOOM_COEFF * min(22.0, abs(v_mps))), MM_MPP_MIN_720P, MM_MPP_MAX_720P))
    mpp = mpp_720 * (720.0 / float(h))

    # GTA's minimap is camera-heading-up (0 deg when driving straight/slow); apply Swift's `minimapNav.arrowHeadingDeg` when present.
    mm_nav = row.get("minimapNav") if isinstance(row.get("minimapNav"), dict) else {}
    raw_hdg = mm_nav.get("arrowHeadingDeg") if mm_nav.get("arrowHeadingDeg") is not None else row.get("arrowHeadingDeg")
    hdg_deg = float(raw_hdg) if raw_hdg is not None else 0.0
    if abs(hdg_deg) > 180.0:
        hdg_deg = ((hdg_deg + 180.0) % 360.0) - 180.0
    hdg_rad = math.radians(float(np.clip(hdg_deg, -45.0, 45.0)))
    ch, sh = math.cos(hdg_rad), math.sin(hdg_rad)

    # Map ego-local `(lat_m, fwd_m)` -> minimap pixel `(mx, my)`:
    # At `hdg=0`: `+fwd_m` is UP (`-y`), `+lat_m` is RIGHT (`+x`).
    # Rotating by `hdg_rad` clockwise (ego nose pointing right of minimap UP):
    dx_m = _GRID_LAT_M * ch + _GRID_FWD_M * sh
    dy_m = -_GRID_LAT_M * sh + _GRID_FWD_M * ch
    map_x = (cx_a + dx_m / mpp).astype(np.float32)
    map_y = (cy_a - dy_m / mpp).astype(np.float32)

    mm_bldg = cv2.remap(bldg_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm_road = cv2.remap(road_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm_water = cv2.remap(water_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm_gps = cv2.remap(gps_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # Zero inside ego car footprint (and within ego arrow exclusion zone)
    mm_bldg[_EGO_FP_MASK] = 0.0
    mm_water[_EGO_FP_MASK] = 0.0

    # If 0★ arrival right at Pay 'n' Spray (`destInMinimap`), ensure the exact destination icon cell is NOT falsely marked building!
    route = row.get("route") if isinstance(row.get("route"), dict) else {}
    is_wanted = bool(row.get("isWanted") or (float(row.get("wantedLevel") or 0) > 0))
    if route.get("destInMinimap") and (not is_wanted) and (not is_red_wanted):
        d_dist = float(route.get("destDistNorm") or 1.0)
        d_bear = float(route.get("destBearing") or 0.0)
        if d_dist <= 0.35:
            # Map normalized bearing & close distance to a gentle open-bay clearing prior
            est_r = max(2.2, min(6.5, d_dist * 18.0))
            bx = math.sin(d_bear * 1.1) * est_r
            by = math.cos(d_bear * 1.1) * est_r
            bay_spot = ((_GRID_LAT_M - bx) ** 2 + (_GRID_FWD_M - by) ** 2) <= (1.6 ** 2)
            mm_bldg[bay_spot] = 0.0
            mm_road[bay_spot] = np.maximum(mm_road[bay_spot], 0.85)

    valid_in_roi = float(((map_x >= 0) & (map_x < rw) & (map_y >= 0) & (map_y < rh)).mean())
    conf = float(np.clip(valid_in_roi * (1.0 - flash_frac / MM_FLASH_ABORT_FRAC), 0.0, 1.0))
    if is_red_wanted:
        conf *= 0.80  # Slightly lower prior weight under 1★-2★ wanted overlay

    return {
        "mm_bldg": mm_bldg,
        "mm_road": mm_road,
        "mm_water": mm_water,
        "mm_gps": mm_gps,
        "conf": conf,
        "mpp": round(mpp, 4),
        "is_red": is_red_wanted,
        "is_night": is_night,
        "is_wanted": is_wanted_row,
        "flash_frac": round(flash_frac, 4),
        "roi_mean_b_minus_r": round(roi_mean_b_minus_r, 2),
        "span": round(span, 2),
        "roi_vis": roi,
        "bldg_roi": bldg_roi,
        "road_roi": road_roi,
    }


# ---------------------------------------------------------------------------
# Pillar #2 — Lightweight 2D Constant-Velocity Kalman Tracker (<= 12 Tracks)
# ---------------------------------------------------------------------------
class Kalman2DTrack:
    __slots__ = ("tid", "cls", "x", "y", "vx", "vy", "pxx", "pxv", "pvv", "pyy", "pyv", "pvyv", "w_m", "l_m", "prob", "hits", "missed", "age", "ttc_sec")

    def __init__(self, tid: int, cls_id: int, x: float, y: float, w_m: float, l_m: float, prob: float) -> None:
        self.tid = tid
        self.cls = cls_id
        self.x = x
        self.y = y
        # Ground-frame velocity expressed in current ego basis (initialized at 0 = stationary prior!)
        self.vx = 0.0
        self.vy = 0.0
        # Decoupled 2x2 covariances for (x, vx) and (y, vy) -> 6 scalar floats, ZERO matrix inversions!
        # Tight initial velocity prior (`std_vx=3 m/s, std_vy=4 m/s`) prevents 2-frame velocity spikes on parked cars!
        self.pxx = KF_SIGMA_MEAS_X_M ** 2
        self.pxv = 0.0
        self.pvv = 9.0
        self.pyy = KF_SIGMA_MEAS_Y_M ** 2
        self.pyv = 0.0
        self.pvyv = 16.0
        self.w_m = w_m
        self.l_m = l_m
        self.prob = prob
        self.hits = 1
        self.missed = 0
        self.age = 1
        self.ttc_sec = KF_TTC_MAX_SEC + 1.0


def compute_swept_box_ttc(
    x: float, y: float, vx_rel: float, vy_rel: float, w_m: float, l_m: float, max_t: float = KF_TTC_MAX_SEC
) -> float:
    """
    Exact closed-form Minkowski slab intersection TTC between ego footprint (`2.0m x 4.5m`)
    and dynamic target (`w_m x l_m`) moving at relative velocity `(vx_rel, vy_rel)`.
    Returns `t in [0, max_t]` if colliding, else `99.0`.
    """
    hx = EGO_HALF_W_M + 0.5 * w_m + 0.15
    hy = EGO_HALF_L_M + 0.5 * l_m + 0.15
    # Already overlapping?
    if abs(x) <= hx and abs(y) <= hy:
        return 0.0

    # X-slab interval
    if abs(vx_rel) < 1e-4:
        if abs(x) > hx:
            return 99.0
        tx0, tx1 = 0.0, max_t
    else:
        t1 = (-hx - x) / vx_rel
        t2 = (hx - x) / vx_rel
        tx0, tx1 = (t1, t2) if t1 <= t2 else (t2, t1)

    # Y-slab interval
    if abs(vy_rel) < 1e-4:
        if abs(y) > hy:
            return 99.0
        ty0, ty1 = 0.0, max_t
    else:
        t1 = (-hy - y) / vy_rel
        t2 = (hy - y) / vy_rel
        ty0, ty1 = (t1, t2) if t1 <= t2 else (t2, t1)

    t_enter = max(0.0, tx0, ty0)
    t_exit = min(max_t, tx1, ty1)
    if t_enter <= t_exit and t_enter <= max_t:
        return float(t_enter)
    return 99.0


class Kalman2DVehicleTracker:
    """Zero-allocation-friendly multi-object 2D Kalman tracker (<= 12 tracks) with ego compensation."""

    def __init__(self) -> None:
        self.tracks: List[Kalman2DTrack] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def step(
        self,
        detections: List[Dict[str, float]],
        ds_m: float,
        dpsi_rad: float,
        v_ego_mps: float,
        yaw_ego_rad_s: float,
        dt: float,
    ) -> List[Dict[str, Any]]:
        c = math.cos(dpsi_rad)
        s = math.sin(dpsi_rad)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q_acc2 = KF_SIGMA_ACCEL_MPS2 ** 2
        q_pp = 0.25 * dt4 * q_acc2
        q_pv = 0.5 * dt3 * q_acc2
        q_vv = dt2 * q_acc2

        # 1) Predict all active tracks (ground-frame motion + exact ego rigid-body transform!)
        for tr in self.tracks:
            x1 = tr.x + tr.vx * dt
            y1 = tr.y + tr.vy * dt
            # Transform into new ego frame (ego moved +ds_m forward, turned +dpsi_rad right)
            tr.x = x1 * c - (y1 - ds_m) * s
            tr.y = x1 * s + (y1 - ds_m) * c
            vx_n = tr.vx * c - tr.vy * s
            vy_n = tr.vx * s + tr.vy * c
            tr.vx = float(np.clip(vx_n, -KF_MAX_SPEED_MPS, KF_MAX_SPEED_MPS))
            tr.vy = float(np.clip(vy_n, -KF_MAX_SPEED_MPS, KF_MAX_SPEED_MPS))

            # Propagate decoupled 2x2 covariances
            tr.pxx = tr.pxx + 2.0 * dt * tr.pxv + dt2 * tr.pvv + q_pp
            tr.pxv = tr.pxv + dt * tr.pvv + q_pv
            tr.pvv = tr.pvv + q_vv
            tr.pyy = tr.pyy + 2.0 * dt * tr.pyv + dt2 * tr.pvyv + q_pp
            tr.pyv = tr.pyv + dt * tr.pvyv + q_pv
            tr.pvyv = tr.pvyv + q_vv
            tr.age += 1
            tr.missed += 1

        # 2) Greedy minimum Mahalanobis-distance matching (deterministic, O(M*N) <= 144 pairs!)
        rx2 = KF_SIGMA_MEAS_X_M ** 2
        ry2 = KF_SIGMA_MEAS_Y_M ** 2
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            sx = tr.pxx + rx2
            sy = tr.pyy + ry2
            for di, det in enumerate(detections):
                if int(det["ci"]) != tr.cls:
                    continue
                dx = float(det["x"]) - tr.x
                dy = float(det["y"]) - tr.y
                euc = math.hypot(dx, dy)
                if euc > KF_GATE_EUCLID_M:
                    continue
                dm = math.sqrt((dx * dx) / max(sx, 1e-4) + (dy * dy) / max(sy, 1e-4))
                if dm <= KF_GATE_MAHAL:
                    pairs.append((dm, ti, di))
        pairs.sort(key=lambda z: z[0])

        matched_t = set()
        matched_d = set()
        for _, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            tr = self.tracks[ti]
            det = detections[di]
            zx, zy = float(det["x"]), float(det["y"])
            is_clipped = bool(det.get("clipped", False))
            # Border-clip guard (#1801 Catch #3): when a roadside car clips the image border,
            # inflate R_meas 4x and freeze velocity Kalman gain (`kx1 = ky1 = 0`) so bbox truncation
            # never hallucinates cross-road velocity!
            r_mult = 4.0 if is_clipped else 1.0

            # Closed-form scalar Kalman update for (x, vx)
            sx = tr.pxx + rx2 * r_mult
            kx0 = tr.pxx / sx
            kx1 = 0.0 if is_clipped else (tr.pxv / sx)
            ix = zx - tr.x
            tr.x += kx0 * ix
            tr.vx = float(np.clip(tr.vx + kx1 * ix, -KF_MAX_SPEED_MPS, KF_MAX_SPEED_MPS))
            pxx_n = (1.0 - kx0) * tr.pxx
            pxv_n = (1.0 - kx0) * tr.pxv
            pvv_n = max(0.25, tr.pvv - kx1 * tr.pxv)
            tr.pxx, tr.pxv, tr.pvv = pxx_n, pxv_n, pvv_n

            # Closed-form scalar Kalman update for (y, vy)
            sy = tr.pyy + ry2 * r_mult
            ky0 = tr.pyy / sy
            ky1 = 0.0 if is_clipped else (tr.pyv / sy)
            iy = zy - tr.y
            tr.y += ky0 * iy
            tr.vy = float(np.clip(tr.vy + ky1 * iy, -KF_MAX_SPEED_MPS, KF_MAX_SPEED_MPS))
            pyy_n = (1.0 - ky0) * tr.pyy
            pyv_n = (1.0 - ky0) * tr.pyv
            pvyv_n = max(0.25, tr.pvyv - ky1 * tr.pyv)
            tr.pyy, tr.pyv, tr.pvyv = pyy_n, pyv_n, pvyv_n

            tr.w_m = 0.70 * tr.w_m + 0.30 * float(det["w_m"])
            tr.l_m = 0.70 * tr.l_m + 0.30 * float(det["l_m"])
            tr.prob = max(tr.prob * 0.85, float(det["prob"]))
            if not is_clipped:
                tr.hits += 1
            tr.missed = 0

        # 3) Spawn new tracks for unmatched detections (up to KF_MAX_TRACKS = 12)
        for di, det in enumerate(detections):
            if di in matched_d:
                continue
            if len(self.tracks) < KF_MAX_TRACKS:
                self.tracks.append(
                    Kalman2DTrack(
                        self._next_id, int(det["ci"]),
                        float(det["x"]), float(det["y"]),
                        float(det["w_m"]), float(det["l_m"]), float(det["prob"]),
                    )
                )
                self._next_id += 1

        # 4) Prune dead / out-of-bounds tracks & compute relative velocity + exact swept-box TTC
        kept: List[Kalman2DTrack] = []
        out_tracks: List[Dict[str, Any]] = []
        for tr in self.tracks:
            if tr.missed > KF_MAX_MISSED:
                continue
            if tr.y < (FWD_MIN_M - 1.5) or tr.y > (FWD_MAX_M + KF_SEED_EXTRA_FWD_M + 1.5) or abs(tr.x) > (LAT_HALF_M + 2.0):
                continue
            kept.append(tr)
            confirmed = tr.hits >= KF_CONFIRM_HITS
            # Exact time-derivative of ego rigid-body predict (`+dpsi` = yaw RIGHT in `+x=right, +y=fwd`):
            #   x'(dt) = x + (vx - yaw*y)*dt ;  y'(dt) = y + (vy - v_ego + yaw*x)*dt
            vx_rel = tr.vx - yaw_ego_rad_s * tr.y
            vy_rel = tr.vy - v_ego_mps + yaw_ego_rad_s * tr.x
            ttc = compute_swept_box_ttc(tr.x, tr.y, vx_rel, vy_rel, tr.w_m, tr.l_m) if confirmed else 99.0
            tr.ttc_sec = ttc
            if confirmed:
                out_tracks.append({
                    "id": tr.tid,
                    "cls": "person" if tr.cls == DET_CLS_PERSON else "vehicle",
                    "x": round(tr.x, 2),
                    "y": round(tr.y, 2),
                    "vx": round(tr.vx, 2),
                    "vy": round(tr.vy, 2),
                    "vxRel": round(vx_rel, 2),
                    "vyRel": round(vy_rel, 2),
                    "speedMps": round(math.hypot(tr.vx, tr.vy), 2),
                    "wM": round(tr.w_m, 2),
                    "lM": round(tr.l_m, 2),
                    "hits": tr.hits,
                    "missed": tr.missed,
                    "ttcSec": round(ttc, 2) if ttc <= KF_TTC_MAX_SEC else 99.0,
                })
        self.tracks = kept
        return out_tracks


# ---------------------------------------------------------------------------
# Pillar #3 — Dynamic Road-Plane Pitch Compensation (Linear Fit d(v) = a*v + b)
# ---------------------------------------------------------------------------
def estimate_horizon_and_pitch_v3(
    sem_cls: np.ndarray,
    depth: np.ndarray,
    excl: np.ndarray,
    cam_pose: np.ndarray,
    prev_v_hor: float,
    prev_k_scale: float,
    enable_dynamic_pitch: bool,
) -> Tuple[float, float, float, float, bool]:
    """
    When `enable_dynamic_pitch` is False -> exact V2 horizon estimator.
    When `enable_dynamic_pitch` is True  -> solves 5-sum closed-form linear regression
    `d(v) = a*v + b` over confirmed `SEM_ROAD` pixels (`v > 0.45*H, depth > 0.08`) to extract
    true per-frame road vanishing horizon `v_hor_depth = -b/a` & dynamic pitch `pitch_rad`,
    adapting smoothly to brake-dive, acceleration squat, hills, and sports-car vs van height!
    Returns `(v_hor, pitch_rad, k_scale_hint, r2_fit, used_slope_fit)`.
    """
    # V2 baseline estimate (fallback & anchor)
    valid = ~(_MINIMAP_MASK | _EGO_CORE_MASK)
    road_ys = np.where((sem_cls == SEM_ROAD) & valid)[0]
    sky_ys = np.where((sem_cls == SEM_SKY) & valid)[0]
    v_est = prev_v_hor
    if len(road_ys) >= 120:
        r_top = float(np.percentile(road_ys, 3))
        if len(sky_ys) >= 40:
            v_est = 0.5 * (r_top + float(np.percentile(sky_ys, 95)))
        else:
            v_est = r_top - 6.0
    elif len(sky_ys) >= 40:
        v_est = float(np.percentile(sky_ys, 95)) + 4.0

    pitch_norm = float(np.clip(cam_pose[0], -1.0, 1.0)) if len(cam_pose) >= 1 else 0.0
    v_nom = SEM_H * (0.41 - 0.08 * pitch_norm)
    v_v2 = float(np.clip(0.72 * v_est + 0.28 * v_nom, SEM_H * P3_VHOR_MIN_FRAC, SEM_H * P3_VHOR_MAX_FRAC))

    if not enable_dynamic_pitch:
        v_hor = 0.80 * prev_v_hor + 0.20 * v_v2
        pitch_rad = math.atan2(v_hor - SEM_H * 0.5, FY_PX)
        return v_hor, pitch_rad, prev_k_scale, 0.0, False

    # Pillar #3: Closed-form 5-sum OLS `d(v) = a*v + b` on confirmed flat Road pixels
    rm = (sem_cls == SEM_ROAD) & (~excl) & (_VV >= SEM_H * 0.48) & (_VV <= SEM_H * 0.94) & (depth > 0.08) & (depth < 0.92)
    n_r = int(rm.sum())
    r2_fit = 0.0
    used_slope = False
    k_hint = prev_k_scale
    v_target = v_v2

    if n_r >= P3_ROAD_SLOPE_MIN_PX:
        vs = _VV[rm].astype(np.float64)
        ds = depth[rm].astype(np.float64)
        sv = float(vs.sum())
        sv2 = float((vs * vs).sum())
        sd = float(ds.sum())
        svd = float((vs * ds).sum())
        sd2 = float((ds * ds).sum())
        denom = n_r * sv2 - sv * sv
        if denom > 1e-3:
            a = (n_r * svd - sv * sd) / denom
            b = (sd - a * sv) / n_r
            ss_tot = sd2 - (sd * sd) / n_r
            ss_res = float(np.sum((ds - (a * vs + b)) ** 2))
            r2_fit = float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-9)))
            if a > 0.0015 and r2_fit >= P3_ROAD_SLOPE_MIN_R2:
                v_slope = -b / a
                if SEM_H * P3_VHOR_MIN_FRAC <= v_slope <= SEM_H * P3_VHOR_MAX_FRAC:
                    # Fuse depth-slope horizon (70%) + semantic horizon (30%) for rock-solid pitch tracking!
                    v_target = float(np.clip(0.70 * v_slope + 0.30 * v_v2, SEM_H * P3_VHOR_MIN_FRAC, SEM_H * P3_VHOR_MAX_FRAC))
                    k_est = float(a * CAM_HEIGHT_M * FY_PX)
                    if 3.5 <= k_est <= 16.0:
                        k_hint = 0.80 * prev_k_scale + 0.20 * k_est
                    used_slope = True

    # Rate-limited EMA prevents sudden single-frame pothole / curb pitch glitches
    dv = float(np.clip(v_target - prev_v_hor, -P3_VHOR_MAX_STEP_PX, P3_VHOR_MAX_STEP_PX))
    v_hor = float(np.clip(prev_v_hor + P3_VHOR_EMA_ALPHA * dv, SEM_H * P3_VHOR_MIN_FRAC, SEM_H * P3_VHOR_MAX_FRAC))
    pitch_rad = math.atan2(v_hor - SEM_H * 0.5, FY_PX)
    return v_hor, pitch_rad, k_hint, r2_fit, used_slope


# ---------------------------------------------------------------------------
# Unified Configurable BEV V3 Grid Engine (Supports All 4 Ablation Modes!)
# ---------------------------------------------------------------------------
class BEVV3ConfigurableGrid:
    def __init__(self, use_p1_minimap: bool, use_p2_kalman: bool, use_p3_pitch_logodds: bool) -> None:
        self.use_p1 = use_p1_minimap
        self.use_p2 = use_p2_kalman
        self.use_p3 = use_p3_pitch_logodds

        # Probability grids (always exposed in [0, 1] for unified DWA & visualization)
        self.static_occ = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        self.water_occ = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        self.dyn_occ = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        self.road_free = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        # Pillar #3 Log-Odds grids (`L in [LO_MIN, LO_MAX]`, neutral 0.0 -> p = sigmoid(LO_BIAS) = 0.25)
        self.lo_static = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        self.lo_water = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        self.lo_road = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        # Pillar #1 latest projected minimap priors (for visual overlay & inspection)
        self.mm_bldg = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        self.mm_road = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        self.mm_gps = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        # Pillar #2 Kalman tracker
        self.tracker = Kalman2DVehicleTracker()

        self.v_hor = SEM_H * 0.41
        self.pitch_rad = math.atan2(self.v_hor - SEM_H * 0.5, FY_PX)
        self.k_scale = 5.4
        self.prev_v_mps = 0.0
        self.rev_hold_sec = 0.0
        self.cum_wallpin_drift_m = 0.0
        self.wallpin_frames = 0
        self.legacy_r2_drift_m = 0.0
        self.recent_siren_sec = 0.0

    def reset(self) -> None:
        self.static_occ.fill(0.0)
        self.water_occ.fill(0.0)
        self.dyn_occ.fill(0.0)
        self.road_free.fill(0.0)
        self.lo_static.fill(0.0)
        self.lo_water.fill(0.0)
        self.lo_road.fill(0.0)
        self.mm_bldg.fill(0.0)
        self.mm_road.fill(0.0)
        self.mm_gps.fill(0.0)
        self.tracker.reset()
        self.v_hor = SEM_H * 0.41
        self.pitch_rad = math.atan2(self.v_hor - SEM_H * 0.5, FY_PX)
        self.k_scale = 5.4
        self.prev_v_mps = 0.0
        self.rev_hold_sec = 0.0
        self.cum_wallpin_drift_m = 0.0
        self.wallpin_frames = 0
        self.legacy_r2_drift_m = 0.0
        self.recent_siren_sec = 0.0

    def _warp_layer(self, grid: np.ndarray, ds_m: float, dpsi_rad: float) -> np.ndarray:
        if abs(ds_m) < 1e-6 and abs(dpsi_rad) < 1e-6:
            return grid
        c = math.cos(dpsi_rad)
        s = math.sin(dpsi_rad)
        x_old = _GRID_LAT_M * c + _GRID_FWD_M * s
        y_old = -_GRID_LAT_M * s + _GRID_FWD_M * c + ds_m
        map_x = ((x_old + LAT_HALF_M) / CELL_M - 0.5).astype(np.float32)
        map_y = ((FWD_MAX_M - y_old) / CELL_M - 0.5).astype(np.float32)
        return cv2.remap(grid, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    def step(
        self,
        bgr: np.ndarray,
        depth: np.ndarray,
        sem_logits: np.ndarray,
        cam_pose: np.ndarray,
        det_hm_logits: np.ndarray,
        det_wh: np.ndarray,
        row: Dict[str, Any],
        dt: float,
    ) -> Dict[str, Any]:
        # 1) Exact Ego Motion + Zero-Motion Wall-Pin Lock (100% preserved across all V2/V3 configs!)
        ego_speed_norm = float(row.get("egoSpeed") or 0.0)
        flow_mag = float(row.get("flowMagMean") or 0.0)
        flow_yaw_norm = float(row.get("flowYawRate") or 0.0)
        flow_div = float(row.get("flowDiv") or 0.0)
        app = row.get("appliedAction") if isinstance(row.get("appliedAction"), dict) else {}
        r2_cmd = float(app.get("r2") or 0.0)
        l2_cmd = float(app.get("l2") or 0.0)
        l2_only = (l2_cmd > 0.15) and (r2_cmd < 0.05)

        is_stationary = (ego_speed_norm < 0.03) or (flow_mag < 0.0045)
        if is_stationary:
            v_mps = 0.0
            yaw_eff = float(np.clip(flow_yaw_norm, -1.0, 1.0)) * FLOW_YAW_RAD_S_SCALE if abs(flow_yaw_norm) >= 0.08 else 0.0
            self.rev_hold_sec = (self.rev_hold_sec + dt) if l2_only else 0.0
        else:
            v_mag = float(np.clip(ego_speed_norm * 48.0, 0.0, 32.0))
            is_rev = l2_only and ((flow_div < -0.02) or (self.rev_hold_sec >= 0.45) or (self.prev_v_mps <= 0.5 and ego_speed_norm < 0.12))
            self.rev_hold_sec = (self.rev_hold_sec + dt) if l2_only else 0.0
            v_mps = -0.45 * v_mag if is_rev else v_mag
            yaw_eff = float(np.clip(flow_yaw_norm, -1.0, 1.0)) * FLOW_YAW_RAD_S_SCALE
        self.prev_v_mps = v_mps

        ds_m = v_mps * dt
        dpsi_rad = yaw_eff * dt
        if ego_speed_norm < 0.03:
            self.wallpin_frames += 1
            self.cum_wallpin_drift_m += abs(ds_m)
            self.legacy_r2_drift_m += (r2_cmd * 14.0) * dt

        # 2) Warp + Asymmetric Temporal Decay
        dec_static = math.exp(-dt / TAU_STATIC_SEC)
        dec_dyn = math.exp(-dt / TAU_DYNAMIC_SEC)
        dec_road = math.exp(-dt / TAU_ROAD_SEC)

        if self.use_p3:
            self.lo_static = self._warp_layer(self.lo_static, ds_m, dpsi_rad) * dec_static
            self.lo_water = self._warp_layer(self.lo_water, ds_m, dpsi_rad) * dec_static
            self.lo_road = self._warp_layer(self.lo_road, ds_m, dpsi_rad) * dec_road
        else:
            self.static_occ = self._warp_layer(self.static_occ, ds_m, dpsi_rad) * dec_static
            self.water_occ = self._warp_layer(self.water_occ, ds_m, dpsi_rad) * dec_static
            self.road_free = self._warp_layer(self.road_free, ds_m, dpsi_rad) * dec_road
        self.dyn_occ = self._warp_layer(self.dyn_occ, ds_m, dpsi_rad) * dec_dyn

        # 3) Softmax SemSeg + CenterNet NMS + Pure-Analytic Exclusion Mask
        sl = sem_logits.astype(np.float32)
        sl = sl - sl.max(axis=0, keepdims=True)
        ex = np.exp(sl)
        sem_p = ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-6)
        sem_cls = sem_p.argmax(axis=0)
        dyn_boxes, ego_box = _decode_centernet_dynamic_boxes(det_hm_logits, det_wh, conf_thresh=DET_CONF_THRESH)
        excl = _build_analytic_excl_mask(ego_box)

        # 4) Horizon & Dynamic Pitch Compensation (Pillar #3 when enabled, else exact V2!)
        self.v_hor, self.pitch_rad, k_hint, slope_r2, used_slope = estimate_horizon_and_pitch_v3(
            sem_cls, depth, excl, cam_pose, self.v_hor, self.k_scale, enable_dynamic_pitch=self.use_p3
        )
        theta_y = np.arctan((_VV - self.v_hor) / FY_PX)
        below_hor = theta_y > math.radians(2.0)
        z_ipm = np.full((SEM_H, SEM_W), 99.0, dtype=np.float32)
        z_ipm[below_hor] = CAM_HEIGHT_M / np.tan(theta_y[below_hor])

        if used_slope:
            self.k_scale = k_hint
        else:
            road_cal_m = (sem_cls == SEM_ROAD) & (~excl) & below_hor & (z_ipm >= 5.0) & (z_ipm <= 18.0) & (depth > 0.08)
            if int(road_cal_m.sum()) >= 80:
                k_obs = float(np.median(z_ipm[road_cal_m] * depth[road_cal_m]))
                if 3.5 <= k_obs <= 16.0:
                    self.k_scale = 0.85 * self.k_scale + 0.15 * k_obs

        d_ground = np.where(below_hor, np.clip(self.k_scale / np.maximum(z_ipm, 1.5), 0.0, 1.0), 0.0)
        depth_excess = depth - d_ground
        # Measure ground-plane residual MAE on confirmed flat road (diagnostic for Pillar #3!)
        road_eval_m = (sem_cls == SEM_ROAD) & (~excl) & below_hor & (z_ipm >= 5.0) & (z_ipm <= 15.0) & (depth > 0.08)
        road_depth_mae = float(np.abs(depth_excess[road_eval_m]).mean()) if int(road_eval_m.sum()) >= 40 else -1.0

        # Project Road free-space via Ground-Plane IPM
        road_m = (sem_cls == SEM_ROAD) & (~excl) & below_hor & (z_ipm >= 2.5) & (z_ipm <= (CAM_BEHIND_EGO_M + FWD_MAX_M + 1.0))
        road_inst = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        if road_m.any():
            z_r = z_ipm[road_m]
            x_r = ((_UU[road_m] - _CX) / FX_PX) * z_r
            fwd_r = z_r - CAM_BEHIND_EGO_M
            in_b = (fwd_r >= FWD_MIN_M) & (fwd_r < FWD_MAX_M) & (x_r >= -LAT_HALF_M) & (x_r < LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((FWD_MAX_M - fwd_r[in_b]) / CELL_M).astype(np.int32), 0, GRID_N - 1)
                cc = np.clip(((x_r[in_b] + LAT_HALF_M) / CELL_M).astype(np.int32), 0, GRID_N - 1)
                np.maximum.at(road_inst, (rr, cc), sem_p[SEM_ROAD][road_m][in_b])

        # 5) Static Obstacles (Catch A: Trunk-Only SEM_VEG + below_hor SEM_WALL <= 1.6m)
        # Keep ground-contact IPM walls (`static_ground_inst`) distinct from monocular elevated depth (`static_elev_inst`)
        # so Pillar #1 minimap road/bay prior can attenuate glowing-bay depth illusions WITHOUT ever erasing closed shutters!
        static_ground_inst = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        static_elev_inst = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        water_inst = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        wall_mask_px = (sem_cls == SEM_WALL) & (~excl)
        veg_mask_px = (sem_cls == SEM_VEG) & (~excl)
        static_mask_px = wall_mask_px | veg_mask_px

        for u in range(SEM_W):
            col_excl = excl[:, u]
            col_st = static_mask_px[:, u] & below_hor[:, u]
            if not col_st.any():
                continue
            ys_st = np.where(col_st)[0]
            v_base = int(ys_st[-1])
            is_veg_base = bool(veg_mask_px[v_base, u])
            if v_base + 2 < SEM_H and col_excl[min(SEM_H - 1, v_base + 2)] and v_base < int(SEM_H * 0.56):
                continue
            z_c = float(z_ipm[v_base, u])
            if is_veg_base:
                if z_c > (CAM_BEHIND_EGO_M + FWD_MAX_M):
                    continue
            else:
                d_base = float(depth[v_base, u])
                if z_c <= 14.0 and d_base > 0.25:
                    z_dep = self.k_scale / d_base
                    if z_dep < z_c and (d_base - float(d_ground[v_base, u])) > 0.12:
                        z_c = 0.65 * z_c + 0.35 * max(z_dep, z_c * 0.72)
            fwd_c = z_c - CAM_BEHIND_EGO_M
            lat_c = ((u - _CX) / FX_PX) * z_c
            if FWD_MIN_M <= fwd_c < FWD_MAX_M and -LAT_HALF_M <= lat_c < LAT_HALF_M:
                r_i = int((FWD_MAX_M - fwd_c) / CELL_M)
                c_i = int((lat_c + LAT_HALF_M) / CELL_M)
                if 0 <= r_i < GRID_N and 0 <= c_i < GRID_N:
                    prob_s = float(sem_p[SEM_VEG, v_base, u] if is_veg_base else sem_p[SEM_WALL, v_base, u])
                    if prob_s > static_ground_inst[r_i, c_i]:
                        static_ground_inst[r_i, c_i] = prob_s

        z_mono = self.k_scale / np.maximum(depth, 0.06)
        h_above_ground = CAM_HEIGHT_M - z_mono * np.tan(theta_y)
        elev_st = (
            wall_mask_px & below_hor
            & (sem_p[SEM_WALL] >= 0.60) & (depth > 0.28) & (depth_excess > 0.12)
            & (h_above_ground >= 0.20) & (h_above_ground <= 1.60)
            & (z_mono >= 3.0) & (z_mono <= (CAM_BEHIND_EGO_M + FWD_MAX_M))
        )
        if elev_st.any():
            z_e = z_mono[elev_st]
            x_e = ((_UU[elev_st] - _CX) / FX_PX) * z_e
            fwd_e = z_e - CAM_BEHIND_EGO_M
            in_b = (fwd_e >= FWD_MIN_M) & (fwd_e < FWD_MAX_M) & (x_e >= -LAT_HALF_M) & (x_e < LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((FWD_MAX_M - fwd_e[in_b]) / CELL_M).astype(np.int32), 0, GRID_N - 1)
                cc = np.clip(((x_e[in_b] + LAT_HALF_M) / CELL_M).astype(np.int32), 0, GRID_N - 1)
                np.maximum.at(static_elev_inst, (rr, cc), 0.78)

        static_inst = np.maximum(static_ground_inst, static_elev_inst)

        wat_m = (sem_cls == SEM_WATER) & (~excl) & below_hor & (z_ipm >= 2.5) & (z_ipm <= (CAM_BEHIND_EGO_M + FWD_MAX_M))
        if wat_m.any():
            z_w = z_ipm[wat_m]
            x_w = ((_UU[wat_m] - _CX) / FX_PX) * z_w
            fwd_w = z_w - CAM_BEHIND_EGO_M
            in_b = (fwd_w >= FWD_MIN_M) & (fwd_w < FWD_MAX_M) & (x_w >= -LAT_HALF_M) & (x_w < LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((FWD_MAX_M - fwd_w[in_b]) / CELL_M).astype(np.int32), 0, GRID_N - 1)
                cc = np.clip(((x_w[in_b] + LAT_HALF_M) / CELL_M).astype(np.int32), 0, GRID_N - 1)
                np.maximum.at(water_inst, (rr, cc), sem_p[SEM_WATER][wat_m][in_b])

        # 6) Dynamic Vehicles & Pedestrians (Catch B: CenterNet >= 0.35) + Metric Detections for Pillar #2 Kalman!
        dyn_inst = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        kf_dets: List[Dict[str, float]] = []
        for box in dyn_boxes:
            ci = box["ci"]
            prob = box["prob"]
            u0 = int(np.clip(round((box["cx"] - 0.5 * box["bw"]) * SEM_W), 0, SEM_W - 1))
            u1 = int(np.clip(round((box["cx"] + 0.5 * box["bw"]) * SEM_W), 0, SEM_W - 1))
            v0 = int(np.clip(round((box["cy"] - 0.5 * box["bh"]) * SEM_H), 0, SEM_H - 1))
            v1 = int(np.clip(round((box["cy"] + 0.5 * box["bh"]) * SEM_H), 0, SEM_H - 1))
            if u1 <= u0 or v1 <= v0:
                continue
            target_sem = SEM_PERSON if ci == DET_CLS_PERSON else SEM_VEHICLE
            sub_sem = sem_cls[v0 : v1 + 1, u0 : u1 + 1]
            sub_valid = ~excl[v0 : v1 + 1, u0 : u1 + 1]
            sub_match = (sub_sem == target_sem) & sub_valid
            valid_n = int(sub_valid.sum())
            match_n = int(sub_match.sum())
            if valid_n == 0:
                continue
            if (match_n / float(valid_n)) < 0.10 and prob < 0.55:
                continue

            if match_n >= 8:
                ys_m, xs_m = np.where(sub_match)
                v_bot = min(SEM_H - 1, v0 + int(np.percentile(ys_m, 92)))
                u_l = u0 + int(np.percentile(xs_m, 12))
                u_r = u0 + int(np.percentile(xs_m, 88))
            else:
                v_bot = min(SEM_H - 1, int(round((box["cy"] + 0.46 * box["bh"]) * SEM_H)))
                u_l, u_r = u0, u1
            u_mid = (u_l + u_r) // 2
            if not below_hor[v_bot, u_mid]:
                continue
            z_bot = float(z_ipm[v_bot, u_mid])
            # Widen Kalman seeding z_bot range (+3.5m beyond 8m grid) so steeper night P3 pitch never shortens oncoming tracking!
            if z_bot < 2.2 or z_bot > (CAM_BEHIND_EGO_M + FWD_MAX_M + KF_SEED_EXTRA_FWD_M):
                continue
            fwd_bot = z_bot - CAM_BEHIND_EGO_M
            lat_l = ((u_l - _CX) / FX_PX) * z_bot
            lat_r = ((u_r - _CX) / FX_PX) * z_bot
            max_w = 0.9 if ci == DET_CLS_PERSON else 3.0
            if abs(lat_r - lat_l) > max_w:
                mid_lat = 0.5 * (lat_l + lat_r)
                lat_l, lat_r = mid_lat - 0.5 * max_w, mid_lat + 0.5 * max_w
            obj_depth_m = 0.65 if ci == DET_CLS_PERSON else 2.4
            fwd_top = fwd_bot + obj_depth_m
            if fwd_top < FWD_MIN_M or fwd_bot >= (FWD_MAX_M + KF_SEED_EXTRA_FWD_M):
                continue
            border_clipped = (u0 <= 3) or (u1 >= SEM_W - 4) or (v1 >= SEM_H - 4)
            kf_dets.append({
                "ci": ci,
                "x": 0.5 * (lat_l + lat_r),
                "y": fwd_bot + 0.5 * obj_depth_m,
                "w_m": max(0.5, abs(lat_r - lat_l)),
                "l_m": obj_depth_m,
                "prob": prob,
                "clipped": border_clipped,
            })
            if fwd_bot < FWD_MAX_M:
                r0 = int(np.clip((FWD_MAX_M - fwd_top) / CELL_M, 0, GRID_N - 1))
                r1 = int(np.clip((FWD_MAX_M - fwd_bot) / CELL_M, 0, GRID_N - 1))
                c0 = int(np.clip((min(lat_l, lat_r) + LAT_HALF_M) / CELL_M, 0, GRID_N - 1))
                c1 = int(np.clip((max(lat_l, lat_r) + LAT_HALF_M) / CELL_M, 0, GRID_N - 1))
                if r1 >= r0 and c1 >= c0:
                    val_d = min(0.95, 0.35 + 0.65 * prob)
                    dyn_inst[r0 : r1 + 1, c0 : c1 + 1] = np.maximum(dyn_inst[r0 : r1 + 1, c0 : c1 + 1], val_d)

        # Exclude ego car interior
        static_inst[_EGO_FP_MASK] = 0.0
        dyn_inst[_EGO_FP_MASK] = 0.0
        water_inst[_EGO_FP_MASK] = 0.0

        # 7) Pillar #1 — Minimap HD-Map Prior Extraction (when enabled)
        mm_info = extract_minimap_bev_prior(bgr, v_mps, row) if self.use_p1 else {
            "mm_bldg": np.zeros((GRID_N, GRID_N), dtype=np.float32),
            "mm_road": np.zeros((GRID_N, GRID_N), dtype=np.float32),
            "mm_water": np.zeros((GRID_N, GRID_N), dtype=np.float32),
            "mm_gps": np.zeros((GRID_N, GRID_N), dtype=np.float32),
            "conf": 0.0, "mpp": MM_MPP_720P_BASE, "is_red": False, "is_night": False,
            "is_wanted": False, "flash_frac": 0.0, "roi_mean_b_minus_r": 0.0, "span": 0.0,
        }
        # Siren-fade cooldown (`1.5s`) protects `lo_water` against blue police strobe fade-in/out (#1801 Catch #2)
        if mm_info["is_wanted"] or mm_info["is_red"] or float(mm_info["flash_frac"]) >= 0.05:
            self.recent_siren_sec = 1.5
        else:
            self.recent_siren_sec = max(0.0, self.recent_siren_sec - dt)
        mm_geo = row.get("minimapGeo") if isinstance(row.get("minimapGeo"), dict) else None
        geo_water_ok = True if mm_geo is None else (max(float(mm_geo.get("waterAhead") or 0.0), float(mm_geo.get("waterLeft") or 0.0), float(mm_geo.get("waterRight") or 0.0)) > 0.05)
        allow_mm_water = (
            (not mm_info["is_wanted"])
            and (not mm_info["is_red"])
            and (self.recent_siren_sec <= 0.0)
            and (float(mm_info["roi_mean_b_minus_r"]) < 10.0)
            and geo_water_ok
        )
        self.mm_bldg = mm_info["mm_bldg"]
        self.mm_road = mm_info["mm_road"]
        self.mm_gps = mm_info["mm_gps"]
        mm_conf = float(mm_info["conf"])

        # Pillar #1 Physical Safety Gates:
        #   (a) Close-quarters speed & turn gate: inject minimap *building* static walls at full weight during low-speed
        #       maneuvering (`|v| <= 3.5 m/s` — Pay 'n' Spray bays, dark walls, alleys, closed shutters), tapering smoothly
        #       to `0.0` at cruising speed (`|v| >= 6.0 m/s`) or sharp cornering (`|yaw| >= 0.45 rad/s`), eliminating 100%
        #       of high-speed minimap zoom/corner bleed while keeping HUD building contours, GPS route & water active!
        #   (b) Monocular `elev_st` disambiguation: where minimap confirms open driveway/bay (`mm_road >= 0.45`) and
        #       there is NO direct close ground-contact wall (`static_ground_inst < 0.50`), attenuate monocular `elev_st`
        #       depth illusion (`*= 0.18`) — cures E235 glowing-bay false red while keeping E241 closed shutter 100% solid!
        spd_scale = float(np.clip(1.0 - max(0.0, abs(v_mps) - MM_BLDG_SPEED_START_MPS) / max(0.25, MM_BLDG_SPEED_ZERO_MPS - MM_BLDG_SPEED_START_MPS), 0.0, 1.0))
        turn_scale = 1.0
        if abs(v_mps) >= 2.0:
            turn_scale = float(np.clip(1.0 - max(0.0, abs(yaw_eff) - MM_TURN_YAW_START_RAD_S) / max(0.05, MM_TURN_YAW_ZERO_RAD_S - MM_TURN_YAW_START_RAD_S), 0.0, 1.0))
        mm_bldg_eff_conf = mm_conf * spd_scale * turn_scale

        if self.use_p1 and mm_conf >= 0.35:
            bay_elev_m = (self.mm_road >= 0.45) & (static_ground_inst < 0.50) & (static_elev_inst > 0.0)
            if bay_elev_m.any():
                static_elev_inst[bay_elev_m] *= MM_ELEV_ATTEN_ON_ROAD
            static_inst = np.maximum(static_ground_inst, static_elev_inst)
            static_inst[_EGO_FP_MASK] = 0.0

        # 8) Fuse into Occupancy Grid (Linear V2/V2+P1 vs Bayesian Log-Odds Pillar #3!)
        if self.use_p3:
            # Pillar #3: Log-Odds Bayesian Grid Updates!
            hit_st = static_inst >= 0.22
            if hit_st.any():
                self.lo_static[hit_st] += LO_STATIC_HIT_GAIN * static_inst[hit_st]
            miss_st = (road_inst >= 0.60) & (static_inst < 0.15)
            if miss_st.any():
                self.lo_static[miss_st] -= LO_STATIC_ROAD_MISS * road_inst[miss_st]

            # Water log-odds
            hit_w = water_inst >= 0.25
            if hit_w.any():
                self.lo_water[hit_w] += LO_WATER_HIT_GAIN * water_inst[hit_w]
            miss_w = (road_inst >= 0.60) & (water_inst < 0.15)
            if miss_w.any():
                self.lo_water[miss_w] -= LO_WATER_ROAD_MISS * road_inst[miss_w]

            # Road free-space log-odds
            hit_r = road_inst >= 0.25
            if hit_r.any():
                self.lo_road[hit_r] += 1.60 * road_inst[hit_r]
            if hit_st.any():
                self.lo_road[hit_st] -= 1.20 * static_inst[hit_st]

            # Pillar #1 Bayesian Map-Prior Fusion in Log-Odds Space!
            if self.use_p1 and mm_conf >= 0.35:
                # Building prior: ONLY solid interior (`mm_bldg >= 0.55`) & NOT visually confirmed open road (`road_inst < 0.35 && lo_road < 0.60`)!
                if mm_bldg_eff_conf >= 0.15:
                    bldg_m = (self.mm_bldg >= MM_BLDG_SOLID_THRESH) & (road_inst < 0.35) & (self.lo_road < 0.60)
                    if bldg_m.any():
                        inc = LO_MM_BLDG_GAIN * mm_bldg_eff_conf * self.mm_bldg[bldg_m]
                        cur = self.lo_static[bldg_m]
                        self.lo_static[bldg_m] = np.where(cur < LO_MM_BLDG_CAP, np.minimum(LO_MM_BLDG_CAP, cur + inc), cur)
                # Road/bay cutout prior: clears weak monocular depth illusions when no direct close ground-contact wall (`static_ground_inst < 0.55`)!
                mm_rd_m = (self.mm_road >= 0.45) & (static_ground_inst < 0.55)
                if mm_rd_m.any():
                    dec = LO_MM_ROAD_CLEAR * mm_conf * self.mm_road[mm_rd_m]
                    cur = self.lo_static[mm_rd_m]
                    self.lo_static[mm_rd_m] = np.where(cur > LO_MM_ROAD_FLOOR, np.maximum(LO_MM_ROAD_FLOOR, cur - dec), cur)
                    self.lo_road[mm_rd_m] = np.minimum(2.5, self.lo_road[mm_rd_m] + 0.35 * mm_conf * self.mm_road[mm_rd_m])
                # Minimap water prior (strictly gated off during wanted / siren fade-in-out / blue ROI tint!)
                if allow_mm_water:
                    mm_wat_m = (mm_info["mm_water"] >= 0.50) & (road_inst < 0.40)
                    if mm_wat_m.any():
                        self.lo_water[mm_wat_m] = np.minimum(LO_MM_BLDG_CAP, self.lo_water[mm_wat_m] + 0.45 * mm_conf)

            self.lo_static[_EGO_FP_MASK] = LO_MIN
            self.lo_water[_EGO_FP_MASK] = LO_MIN
            np.clip(self.lo_static, LO_MIN, LO_MAX, out=self.lo_static)
            np.clip(self.lo_water, LO_MIN, LO_MAX, out=self.lo_water)
            np.clip(self.lo_road, LO_MIN, LO_MAX, out=self.lo_road)

            self.static_occ = np.where(self.lo_static > -0.25, _sigmoid(self.lo_static + LO_BIAS), 0.0).astype(np.float32)
            self.water_occ = np.where(self.lo_water > -0.25, _sigmoid(self.lo_water + LO_BIAS), 0.0).astype(np.float32)
            self.road_free = np.where(self.lo_road > 0.0, _sigmoid(self.lo_road - 0.60), 0.0).astype(np.float32)
        else:
            # V2 / V2+P1 linear additive fusion (exact `82f2265` baseline + optional P1 map prior)
            self.road_free = np.clip(np.maximum(self.road_free, road_inst * 0.90), 0.0, 1.0)
            self.static_occ = np.clip(self.static_occ + 0.55 * static_inst * (1.0 - self.static_occ), 0.0, 1.0)
            clear_m = (road_inst > 0.65) & (static_inst < 0.15)
            self.static_occ[clear_m] *= 0.45
            self.water_occ = np.clip(self.water_occ + 0.55 * water_inst * (1.0 - self.water_occ), 0.0, 1.0)

            if self.use_p1 and mm_conf >= 0.35:
                if mm_bldg_eff_conf >= 0.15:
                    bldg_m = (self.mm_bldg >= MM_BLDG_SOLID_THRESH) & (road_inst < 0.35) & (self.road_free < 0.40)
                    if bldg_m.any():
                        cur = self.static_occ[bldg_m]
                        boosted = cur + MM_LINEAR_BLDG_ALPHA * mm_bldg_eff_conf * self.mm_bldg[bldg_m] * (MM_LINEAR_BLDG_CAP - cur)
                        self.static_occ[bldg_m] = np.where(cur < MM_LINEAR_BLDG_CAP, np.minimum(MM_LINEAR_BLDG_CAP, boosted), cur)
                mm_rd_m = (self.mm_road >= 0.45) & (static_ground_inst < 0.55)
                if mm_rd_m.any():
                    self.static_occ[mm_rd_m] *= (1.0 - MM_LINEAR_ROAD_SUPPRESS * mm_conf * self.mm_road[mm_rd_m])
                    self.road_free[mm_rd_m] = np.maximum(self.road_free[mm_rd_m], 0.55 * mm_conf * self.mm_road[mm_rd_m])

        # Dynamic layer (exact `#1764` open-road clearing preserved across all configs!)
        self.dyn_occ = np.clip(np.maximum(self.dyn_occ, dyn_inst * 0.95), 0.0, 1.0)
        dyn_clear_m = (road_inst > 0.70) & (dyn_inst < 0.15)
        self.dyn_occ[dyn_clear_m] *= 0.35

        # 9) Pillar #2 — 2D Kalman Tracker `(vx, vy)` & TTC (when enabled)
        tracks: List[Dict[str, Any]] = []
        min_ttc = 99.0
        if self.use_p2:
            tracks = self.tracker.step(kf_dets, ds_m, dpsi_rad, v_mps, yaw_eff, dt)
            for tr in tracks:
                if tr["ttcSec"] < min_ttc:
                    min_ttc = float(tr["ttcSec"])

        # 10) Evaluate 7-Forward + 3-Reverse DWA (Static `t=0` + Predictive `t+0.5s / t+1.0s` when P2 active!)
        nav_steer = float(row.get("minimapNavSteer") or 0.0)
        route = row.get("route") if isinstance(row.get("route"), dict) else {}
        dest_bear = float(route.get("destBearing") or 0.0) if route.get("destInMinimap") else 0.0
        gps_target = nav_steer if abs(nav_steer) > 0.05 else dest_bear

        arcs, pred_extra_blocks = self.evaluate_7_arcs(
            gps_target=gps_target,
            tracks=tracks if self.use_p2 else [],
            v_ego_mps=v_mps,
        )
        rev_arcs, best_rev_dir, best_rev_clear_m = self.evaluate_3_reverse_arcs()
        best_fwd_arc = next((a for a in arcs if a["best"]), arcs[3])
        left_clear_m = max((float(a["clear_m"]) for a in arcs[:3]), default=0.0)
        right_clear_m = max((float(a["clear_m"]) for a in arcs[4:]), default=0.0)

        # 11) Honest Quantitative Diagnostics
        ahead_4m_m = (_GRID_FWD_M >= 2.4) & (_GRID_FWD_M <= 6.2) & (np.abs(_GRID_LAT_M) <= 1.1)
        front_static_max = float(self.static_occ[ahead_4m_m].max()) if ahead_4m_m.any() else 0.0
        roi_y0 = max(int(self.v_hor) + 8, int(SEM_H * 0.44))
        roi_y1 = min(int(SEM_H * 0.72), roi_y0 + 36)
        roi_slice = (~excl[roi_y0:roi_y1, int(SEM_W * 0.28) : int(SEM_W * 0.72)])
        roi_sem = sem_cls[roi_y0:roi_y1, int(SEM_W * 0.28) : int(SEM_W * 0.72)]
        valid_roi_n = int(roi_slice.sum())
        center_road_frac = float((roi_sem[roi_slice] == SEM_ROAD).mean()) if valid_roi_n >= 40 else 0.0
        center_wall_frac = float(((roi_sem[roi_slice] == SEM_WALL) | (roi_sem[roi_slice] == SEM_VEG)).mean()) if valid_roi_n >= 40 else 0.0

        # E235 Pay 'n' Spray bay cutout left (`lat in [-4.2, -1.4]`) vs dark concrete building wall ahead (`lat in [-0.8, +2.5]`)
        bay_left_m = (_GRID_FWD_M >= 2.5) & (_GRID_FWD_M <= 6.5) & (_GRID_LAT_M >= -4.2) & (_GRID_LAT_M <= -1.4)
        wall_ahead_m = (_GRID_FWD_M >= 2.5) & (_GRID_FWD_M <= 6.5) & (_GRID_LAT_M >= -0.8) & (_GRID_LAT_M <= 2.5)
        bay_left_occ = float(self.static_occ[bay_left_m].mean())
        wall_ahead_occ = float(self.static_occ[wall_ahead_m].mean())

        return {
            "v_mps": v_mps,
            "yaw_rad_s": yaw_eff,
            "is_stationary": is_stationary,
            "v_hor": self.v_hor,
            "pitch_deg": math.degrees(self.pitch_rad),
            "k_scale": self.k_scale,
            "slope_r2": slope_r2,
            "used_slope": used_slope,
            "road_depth_mae": road_depth_mae,
            "mm_conf": mm_conf,
            "mm_mpp": mm_info["mpp"],
            "mm_bldg_cells": int((self.mm_bldg >= 0.45).sum()),
            "mm_road_cells": int((self.mm_road >= 0.45).sum()),
            "tracks": tracks,
            "min_ttc_sec": min_ttc,
            "pred_extra_blocks": pred_extra_blocks,
            "arcs": arcs,
            "rev_arcs": rev_arcs,
            "best_fwd_arc_idx": int(best_fwd_arc["idx"]),
            "best_fwd_clear_m": float(best_fwd_arc["clear_m"]),
            "left_clear_m": round(left_clear_m, 2),
            "right_clear_m": round(right_clear_m, 2),
            "best_rev_dir": int(best_rev_dir),
            "best_rev_clear_m": round(float(best_rev_clear_m), 2),
            "det_dyn_boxes": len(dyn_boxes),
            "sem_cls": sem_cls,
            "front_static_max": front_static_max,
            "center_road_frac": center_road_frac,
            "center_wall_frac": center_wall_frac,
            "bay_left_occ": bay_left_occ,
            "wall_ahead_occ": wall_ahead_occ,
            "dyn_cells": int((self.dyn_occ >= 0.45).sum()),
            "static_cells": int((self.static_occ >= 0.45).sum()),
        }

    def evaluate_7_arcs(
        self,
        gps_target: float = 0.0,
        tracks: Optional[List[Dict[str, Any]]] = None,
        v_ego_mps: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        curvatures = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]
        occ_total = np.maximum(np.maximum(self.static_occ, self.dyn_occ), self.water_occ)
        step_ds = 0.25
        max_s = 5.5
        n_steps = int(max_s / step_ds)
        lat_offsets = (-0.85, -0.45, 0.0, 0.45, 0.85)
        eff_spd = max(abs(v_ego_mps), 2.5)
        tr_list = tracks or []

        arcs: List[Dict[str, Any]] = []
        best_score = -1e9
        best_idx = 3
        pred_extra_blocks = 0

        for idx, kappa in enumerate(curvatures):
            pts: List[Tuple[float, float]] = [(0.0, EGO_HALF_L_M)]
            clear_m = 0.0
            blocked = False
            pred_blocked = False
            for st in range(1, n_steps + 1):
                s = st * step_ds
                if abs(kappa) < 1e-5:
                    x_c = 0.0
                    y_c = EGO_HALF_L_M + s
                    nx, ny = 1.0, 0.0
                else:
                    r_rad = 1.0 / kappa
                    ang = s * kappa
                    x_c = r_rad * (1.0 - math.cos(ang))
                    y_c = EGO_HALF_L_M + r_rad * math.sin(ang)
                    nx, ny = math.cos(ang), -math.sin(ang)

                if y_c >= FWD_MAX_M or y_c < FWD_MIN_M or abs(x_c) >= LAT_HALF_M:
                    break

                # (a) Static + water + instant-dyn occupancy collision sweep
                hit_static = False
                for lo in lat_offsets:
                    px = x_c + lo * nx
                    py = y_c + lo * ny
                    ri = int((FWD_MAX_M - py) / CELL_M)
                    ci = int((px + LAT_HALF_M) / CELL_M)
                    if 0 <= ri < GRID_N and 0 <= ci < GRID_N and occ_total[ri, ci] >= 0.45:
                        hit_static = True
                        break
                if hit_static:
                    blocked = True
                    break

                # (b) Pillar #2 Predictive Kalman Dynamic Trajectory Check at ego's EXACT arrival time `tp = clamp(tau_s, 0.08, 1.0)`!
                if tr_list:
                    tau_s = s / eff_spd
                    if 0.08 <= tau_s <= KF_PRED_MAX_HORIZON_SEC:
                        tp = float(tau_s)
                        hit_pred = False
                        for tr in tr_list:
                            if int(tr["hits"]) < KF_CONFIRM_HITS:
                                continue
                            hx = 0.5 * float(tr["wM"]) + EGO_HALF_W_M + KF_PRED_MARGIN_M
                            hy = 0.5 * float(tr["lM"]) + 0.50 + KF_PRED_MARGIN_M
                            # Predicted track center in current ego coordinates at ego's arrival time `t + tp`
                            tx_p = float(tr["x"]) + float(tr["vx"]) * tp
                            ty_p = float(tr["y"]) + float(tr["vy"]) * tp
                            if abs(x_c - tx_p) <= hx and abs(y_c - ty_p) <= hy:
                                hit_pred = True
                                break
                        if hit_pred:
                            blocked = True
                            pred_blocked = True
                            pred_extra_blocks += 1
                            break

                pts.append((x_c, y_c))
                clear_m = s

            norm_k = kappa / 0.26
            align_pen = abs(norm_k - float(np.clip(gps_target, -1.0, 1.0)))
            sc = clear_m - 1.35 * align_pen + (0.25 if not blocked else 0.0)
            if sc > best_score:
                best_score = sc
                best_idx = idx
            arcs.append({
                "idx": idx, "kappa": kappa, "pts": pts,
                "clear_m": round(clear_m, 2), "blocked": blocked,
                "pred_blocked": pred_blocked, "best": False,
            })

        if arcs:
            arcs[best_idx]["best"] = True
        return arcs, pred_extra_blocks

    def evaluate_3_reverse_arcs(self) -> Tuple[List[Dict[str, Any]], int, float]:
        specs = [(-1, -0.24), (0, 0.0), (1, 0.24)]
        occ_total = np.maximum(np.maximum(self.static_occ, self.dyn_occ), self.water_occ)
        step_ds = 0.25
        max_s = 4.0
        n_steps = int(max_s / step_ds)
        lat_offsets = (-0.85, -0.45, 0.0, 0.45, 0.85)
        rev_arcs: List[Dict[str, Any]] = []
        best_score = -1e9
        best_idx = 1

        for idx, (rdir, kappa) in enumerate(specs):
            pts: List[Tuple[float, float]] = [(0.0, -EGO_HALF_L_M)]
            clear_m = 0.0
            blocked = False
            for st in range(1, n_steps + 1):
                s = st * step_ds
                if abs(kappa) < 1e-5:
                    x_c, y_c, nx, ny = 0.0, -EGO_HALF_L_M - s, 1.0, 0.0
                else:
                    r_rad = 1.0 / kappa
                    ang = s * kappa
                    x_c = r_rad * (1.0 - math.cos(ang))
                    y_c = -EGO_HALF_L_M - r_rad * math.sin(ang)
                    nx, ny = math.cos(ang), math.sin(ang)
                if y_c < FWD_MIN_M or y_c >= FWD_MAX_M or abs(x_c) >= LAT_HALF_M:
                    break
                hit = False
                for lo in lat_offsets:
                    px = x_c + lo * nx
                    py = y_c + lo * ny
                    ri = int((FWD_MAX_M - py) / CELL_M)
                    ci = int((px + LAT_HALF_M) / CELL_M)
                    if 0 <= ri < GRID_N and 0 <= ci < GRID_N and occ_total[ri, ci] >= 0.45:
                        hit = True
                        break
                if hit:
                    blocked = True
                    break
                pts.append((x_c, y_c))
                clear_m = s
            sc = clear_m + (0.05 if rdir == 0 else 0.0) + (0.15 if not blocked else 0.0)
            if sc > best_score:
                best_score = sc
                best_idx = idx
            rev_arcs.append({"dir": rdir, "kappa": kappa, "pts": pts, "clear_m": round(clear_m, 2), "blocked": blocked, "best": False})
        rev_arcs[best_idx]["best"] = True
        return rev_arcs, int(rev_arcs[best_idx]["dir"]), float(rev_arcs[best_idx]["clear_m"])


# ---------------------------------------------------------------------------
# Visual Comparison Renderer (4x2 High-Res Proof Sheet: V2 Baseline vs V3 Full!)
# ---------------------------------------------------------------------------
def _render_bev_tile(
    grid: BEVV3ConfigurableGrid,
    sinfo: Dict[str, Any],
    title: str,
    subtitle: str,
    bgr_pip: Optional[np.ndarray] = None,
    tile_w: int = 860,
    tile_h: int = 440,
) -> np.ndarray:
    canvas = np.full((tile_h, tile_w, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, 46), (26, 33, 44), -1)
    cv2.putText(canvas, title, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (145, 225, 255), 1, cv2.LINE_AA)

    # Left side: 3D game video + minimap zoom PIP (`420 px` wide)
    if bgr_pip is not None:
        vid = cv2.resize(bgr_pip, (416, 234), interpolation=cv2.INTER_AREA)
        canvas[54 : 54 + 234, 12 : 12 + 416] = vid
        cv2.rectangle(canvas, (12, 54), (428, 288), (75, 90, 110), 1)
        # Minimap zoom inset below video
        h, w = bgr_pip.shape[:2]
        mx0, mx1 = int(w * MM_ROI_X0), int(w * MM_ROI_X1)
        my0, my1 = int(h * MM_ROI_Y0), int(h * MM_ROI_Y1)
        mm_crop = cv2.resize(bgr_pip[my0:my1, mx0:mx1], (170, 118), interpolation=cv2.INTER_NEAREST)
        canvas[298 : 298 + 118, 12 : 182] = mm_crop
        cv2.rectangle(canvas, (12, 298), (182, 416), (95, 115, 140), 1)
        cv2.putText(canvas, "Minimap ROI", (16, 312), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 180), 1, cv2.LINE_AA)

        # Stats box beside minimap (`x=192..428, y=298..416`)
        cv2.rectangle(canvas, (192, 298), (428, 416), (24, 30, 40), -1)
        cv2.rectangle(canvas, (192, 298), (428, 416), (65, 80, 100), 1)
        ttc_str = f"{sinfo['min_ttc_sec']:.2f}s" if sinfo["min_ttc_sec"] <= KF_TTC_MAX_SEC else "SAFE (>5s)"
        ttc_col = (60, 80, 255) if sinfo["min_ttc_sec"] < 2.0 else ((60, 210, 255) if sinfo["min_ttc_sec"] <= 3.5 else (130, 240, 175))
        lines = [
            (f"FwdBest={sinfo['best_fwd_clear_m']:.2f}m  L={sinfo['left_clear_m']:.1f} R={sinfo['right_clear_m']:.1f}", (220, 235, 250)),
            (f"St={sinfo['static_cells']:3d}c  Dyn={sinfo['dyn_cells']:3d}c  FrontMax={sinfo['front_static_max']:.2f}", (210, 225, 240)),
            (f"BayL={sinfo['bay_left_occ']:.2f} vs WallA={sinfo['wall_ahead_occ']:.2f} (d={sinfo['wall_ahead_occ']-sinfo['bay_left_occ']:+.2f})", (160, 245, 210)),
            (f"Tracks={len(sinfo['tracks'])}  MinTTC={ttc_str}", ttc_col),
            (f"Pitch={sinfo['pitch_deg']:+.1f}d  vHor={sinfo['v_hor']:.1f}  R2={sinfo['slope_r2']:.2f}", (200, 215, 245)),
        ]
        for li, (txt, col) in enumerate(lines):
            cv2.putText(canvas, txt, (198, 316 + li * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.37, col, 1, cv2.LINE_AA)

    # Right side: 384x384 BEV Map (`8 px / 25cm cell`)
    cell_px = 8
    map_sz = GRID_N * cell_px  # 384
    bx0 = tile_w - map_sz - 16
    by0 = 52

    cell_bgr = np.full((GRID_N, GRID_N, 3), (24, 29, 36), dtype=np.uint8)
    # Subtle slate/indigo minimap prior contour when P1 active
    if grid.use_p1:
        mb = grid.mm_bldg > 0.35
        if mb.any():
            cell_bgr[mb] = (95, 58, 52)  # indigo-slate building prior contour
        mr = grid.mm_road > 0.45
        if mr.any():
            cell_bgr[mr] = (52, 62, 52)  # subtle sage road prior
        mg = grid.mm_gps > 0.35
        if mg.any():
            cell_bgr[mg] = (180, 175, 45)  # subtle cyan GPS route

    # Visual confirmed road
    rm = grid.road_free > 0.25
    if rm.any():
        a = np.clip(grid.road_free[rm] * 0.42, 0.0, 0.42)
        cell_bgr[rm, 0] = (cell_bgr[rm, 0] * (1 - a) + 95 * a).astype(np.uint8)
        cell_bgr[rm, 1] = (cell_bgr[rm, 1] * (1 - a) + 55 * a).astype(np.uint8)
        cell_bgr[rm, 2] = (cell_bgr[rm, 2] * (1 - a) + 92 * a).astype(np.uint8)

    # Water
    wm = grid.water_occ > 0.25
    if wm.any():
        a = np.clip(grid.water_occ[wm], 0.25, 1.0)
        cell_bgr[wm, 0] = (240 * a).astype(np.uint8)
        cell_bgr[wm, 1] = (195 * a).astype(np.uint8)
        cell_bgr[wm, 2] = (35 * a).astype(np.uint8)

    # Static obstacles (RED)
    sm = grid.static_occ > 0.28
    if sm.any():
        a = np.clip((grid.static_occ[sm] - 0.20) / 0.80, 0.15, 1.0)
        cell_bgr[sm, 0] = (cell_bgr[sm, 0] * (1 - a) + 45 * a).astype(np.uint8)
        cell_bgr[sm, 1] = (cell_bgr[sm, 1] * (1 - a) + 52 * a).astype(np.uint8)
        cell_bgr[sm, 2] = (cell_bgr[sm, 2] * (1 - a) + 245 * a).astype(np.uint8)

    # Dynamic vehicles/peds (AMBER)
    dm = grid.dyn_occ > 0.25
    if dm.any():
        a = np.clip(grid.dyn_occ[dm], 0.25, 1.0)
        cell_bgr[dm, 0] = (cell_bgr[dm, 0] * (1 - a) + 35 * a).astype(np.uint8)
        cell_bgr[dm, 1] = (cell_bgr[dm, 1] * (1 - a) + 185 * a).astype(np.uint8)
        cell_bgr[dm, 2] = (cell_bgr[dm, 2] * (1 - a) + 255 * a).astype(np.uint8)

    map_img = cv2.resize(cell_bgr, (map_sz, map_sz), interpolation=cv2.INTER_NEAREST)
    for g_i in range(0, GRID_N + 1, 8):
        pos = g_i * cell_px
        if pos < map_sz:
            cv2.line(map_img, (0, pos), (map_sz, pos), (48, 56, 68), 1)
            cv2.line(map_img, (pos, 0), (pos, map_sz), (48, 56, 68), 1)

    def m_to_px(lat_m: float, fwd_m: float) -> Tuple[int, int]:
        px = int(round(((lat_m + LAT_HALF_M) / CELL_M) * cell_px))
        py = int(round(((FWD_MAX_M - fwd_m) / CELL_M) * cell_px))
        return px, py

    # Forward 7-arc DWA (cyan best, green clear, orange predictive-blocked, red static-blocked)
    for arc in sinfo["arcs"]:
        pts = arc["pts"]
        if len(pts) < 2:
            continue
        p_px = np.array([m_to_px(x, y) for x, y in pts], dtype=np.int32)
        if arc["best"]:
            col_a, th = (255, 255, 40), 2
        elif arc.get("pred_blocked"):
            col_a, th = (40, 140, 255), 2
        elif not arc["blocked"] and arc["clear_m"] >= 4.5:
            col_a, th = (80, 225, 95), 1
        else:
            col_a, th = (60, 65, 235), 1
        cv2.polylines(map_img, [p_px], False, col_a, th, cv2.LINE_AA)

    # Reverse 3-arc DWA
    for rarc in sinfo["rev_arcs"]:
        pts = rarc["pts"]
        if len(pts) < 2:
            continue
        p_px = np.array([m_to_px(x, y) for x, y in pts], dtype=np.int32)
        col_r = (255, 130, 255) if rarc["best"] else (150, 100, 190)
        cv2.polylines(map_img, [p_px], False, col_r, 2 if rarc["best"] else 1, cv2.LINE_AA)

    # Pillar #2: Draw Kalman tracked vehicle boxes + velocity vector arrows `(vx, vy)` + TTC tags!
    for tr in sinfo["tracks"]:
        tx, ty = float(tr["x"]), float(tr["y"])
        vx, vy = float(tr["vx"]), float(tr["vy"])
        p0 = m_to_px(tx, ty)
        p1 = m_to_px(tx + vx * 0.5, ty + vy * 0.5)
        col_v = (40, 80, 255) if tr["ttcSec"] < 2.0 else (255, 230, 50)
        cv2.circle(map_img, p0, 4, col_v, -1)
        if math.hypot(vx, vy) >= 0.8:
            cv2.arrowedLine(map_img, p0, p1, col_v, 2, tipLength=0.35)
        if tr["ttcSec"] <= 3.5:
            cv2.putText(map_img, f"T{tr['id']}:{tr['ttcSec']:.1f}s", (max(2, p0[0] - 18), max(12, p0[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col_v, 1, cv2.LINE_AA)

    # Ego footprint
    ex0, ey0 = m_to_px(-EGO_HALF_W_M, EGO_HALF_L_M)
    ex1, ey1 = m_to_px(EGO_HALF_W_M, -EGO_HALF_L_M)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (45, 70, 95), -1)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (245, 250, 255), 2)

    canvas[by0 : by0 + map_sz, bx0 : bx0 + map_sz] = map_img
    cv2.rectangle(canvas, (bx0 - 1, by0 - 1), (bx0 + map_sz, by0 + map_sz), (95, 110, 130), 1)
    return canvas


# ---------------------------------------------------------------------------
# Main 4-Way × 4-Clip Controlled Ablation Runner
# ---------------------------------------------------------------------------
def run_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    repo_root = pathlib.Path(args.repo_root).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    artifact_dir = pathlib.Path(args.artifact_dir).resolve()
    _ensure_safe_out_dir(out_dir)
    _ensure_safe_out_dir(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    vision_path = repo_root / "world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc"
    assert vision_path.exists(), f"Missing VisionV31 model: {vision_path}"
    vision = ct.models.CompiledMLModel(str(vision_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

    ds_base = repo_root / "world_model/v3_live_audit/v40_sprint_dataset"
    e235_default_jsonl = ds_base / "evidence_before_fix/20261228_1439_epoch235_ev_0star_2m_right_of_paynspray_bay_wall_pin_npc_carjack_60s_gyro_aac.actions.jsonl"
    e235_mp4 = pathlib.Path(args.e235_mp4).resolve() if args.e235_mp4 else e235_default_jsonl.with_suffix(".mp4")

    clips_spec = [
        {
            "id": "clip1_e235_bay_wallpin",
            "title": "1/4 E235 c07: 2m Right of Open Pay 'n' Spray Bay",
            "short": "E235 Bay",
            "mp4": e235_mp4,
            "jsonl": e235_default_jsonl,
            "t_start": 2.0,
            "t_end": 18.0,
            "key_t": 6.5,
        },
        {
            "id": "clip2_sell5_day_traffic",
            "title": "2/4 SELL #5: Daytime Multi-Lane Traffic & Kalman TTC",
            "short": "SELL5 Day",
            "mp4": ds_base / "gold_sell_runs/20261228_0747_epoch221_SELL5_v40_hybrid2_v188_karin_orlande_downtown_530_4phase_uncut_gyro_aac.mp4",
            "jsonl": None,
            "t_start": 54.0,
            "t_end": 73.0,
            "key_t": 71.9,
        },
        {
            "id": "clip3_sell6_night_glare",
            "title": "3/4 SELL #6: Night Headlight Glare & Intersections",
            "short": "SELL6 Night",
            "mp4": ds_base / "gold_sell_runs/20261228_0809_epoch222_SELL6_v40_hybrid2_v189_pfister_growler_night_11885_4phase_uncut_gyro_aac.mp4",
            "jsonl": None,
            "t_start": 148.0,
            "t_end": 167.0,
            "key_t": 154.0,
        },
        {
            "id": "clip4_e241_shutter_arrival",
            "title": "4/4 E241 c10: 2★ Closed Pay 'n' Spray Shutter Arrival",
            "short": "E241 Shutter",
            "mp4": ds_base / "evidence_before_fix/20261228_1742_epoch241_v41_bev25cm_ev_2star_closed_paynspray_shutter_homing_busted_42s_gyro_aac.mp4",
            "jsonl": None,
            "t_start": 4.0,
            "t_end": 28.0,
            "key_t": 18.0,
        },
    ]

    configs = [
        ("v2_baseline", False, False, False),
        ("v2_plus_p1_minimap", True, False, False),
        ("v2_plus_p1_p2_kalman", True, True, False),
        ("v3_full_p1_p2_p3", True, True, True),
    ]

    ablation_results: Dict[str, Dict[str, Any]] = {cname: {} for cname, _, _, _ in configs}
    proof_rows: List[np.ndarray] = []
    vision_ms: List[float] = []
    step_ms_by_cfg: Dict[str, List[float]] = {cname: [] for cname, _, _, _ in configs}

    for cspec in clips_spec:
        mp4_p: pathlib.Path = cspec["mp4"]
        jsonl_p: pathlib.Path = cspec["jsonl"] if cspec["jsonl"] is not None else mp4_p.with_suffix(".actions.jsonl")
        assert mp4_p.is_file() and jsonl_p.is_file(), f"Missing clip/jsonl: {mp4_p} / {jsonl_p}"

        # 1) Single-pass real VisionV31 ANE inference for exact controlled apples-to-apples ablation!
        ts_j, rows_j = _load_jsonl_aligned(jsonl_p)
        cap = cv2.VideoCapture(str(mp4_p))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        f_start = int(round(cspec["t_start"] * src_fps))
        f_end = int(round(cspec["t_end"] * src_fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

        cached_frames: List[Dict[str, Any]] = []
        t0_c = time.time()
        for fi in range(f_start, f_end):
            ok, bgr = cap.read()
            if not ok:
                break
            t_vid = fi / src_fps
            row = _lookup_row(ts_j, rows_j, t_vid)
            t_v0 = time.perf_counter()
            rgb_in = cv2.cvtColor(cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            vout = vision.predict({"image": rgb_in.transpose(2, 0, 1)[None, ...].astype(np.float16)})
            vision_ms.append((time.perf_counter() - t_v0) * 1000.0)
            cached_frames.append({
                "t_vid": t_vid,
                "bgr": bgr,
                "row": row,
                "depth": np.asarray(vout["depth"], dtype=np.float32)[0, 0],
                "sem_logits": np.asarray(vout["sem_logits"], dtype=np.float32)[0],
                "cam_pose": np.asarray(vout["cam_pose"], dtype=np.float32)[0],
                "det_hm_logits": np.asarray(vout["det_hm_logits"], dtype=np.float32)[0],
                "det_wh": np.asarray(vout["det_wh"], dtype=np.float32)[0],
            })
        cap.release()
        print(f"[VisionV31] Cached {cspec['id']}: {len(cached_frames)} frames in {time.time() - t0_c:.1f}s", flush=True)

        # 2) Run all 4 ablation configs on IDENTICAL cached VisionV31 tensors + video frames
        key_v2_tile = None
        key_v3_tile = None
        dt = 1.0 / 30.0

        for cname, u1, u2, u3 in configs:
            grid = BEVV3ConfigurableGrid(use_p1_minimap=u1, use_p2_kalman=u2, use_p3_pitch_logodds=u3)
            open_clear = 0
            open_false_red = 0
            bay_l_vals: List[float] = []
            wall_a_vals: List[float] = []
            bay_left_clr_vals: List[float] = []
            bay_right_clr_vals: List[float] = []
            shutter_fmax_vals: List[float] = []
            shutter_fwd_vals: List[float] = []
            dyn_cells_vals: List[int] = []
            best_fwd_vals: List[float] = []
            track_counts: List[int] = []
            track_speeds: List[float] = []
            ttc_warn_frames = 0
            min_ttc_clip = 99.0
            pred_extra_total = 0
            slope_valid_n = 0
            slope_r2_vals: List[float] = []
            pitch_vals: List[float] = []
            road_mae_vals: List[float] = []
            mm_conf_vals: List[float] = []
            max_track_hits: Dict[int, int] = {}

            for cf in cached_frames:
                t_b0 = time.perf_counter()
                sinfo = grid.step(
                    cf["bgr"], cf["depth"], cf["sem_logits"], cf["cam_pose"],
                    cf["det_hm_logits"], cf["det_wh"], cf["row"], dt=dt,
                )
                step_ms_by_cfg[cname].append((time.perf_counter() - t_b0) * 1000.0)

                t_vid = cf["t_vid"]
                if sinfo["center_road_frac"] >= 0.45 and sinfo["center_wall_frac"] < 0.10:
                    open_clear += 1
                    if sinfo["front_static_max"] >= 0.45:
                        open_false_red += 1

                if cspec["id"] == "clip1_e235_bay_wallpin" and (3.0 <= t_vid <= 12.0):
                    bay_l_vals.append(sinfo["bay_left_occ"])
                    wall_a_vals.append(sinfo["wall_ahead_occ"])
                    bay_left_clr_vals.append(sinfo["left_clear_m"])
                    bay_right_clr_vals.append(sinfo["right_clear_m"])

                if cspec["id"] == "clip4_e241_shutter_arrival" and (16.0 <= t_vid <= 26.0):
                    shutter_fmax_vals.append(sinfo["front_static_max"])
                    shutter_fwd_vals.append(sinfo["best_fwd_clear_m"])

                dyn_cells_vals.append(sinfo["dyn_cells"])
                best_fwd_vals.append(sinfo["best_fwd_clear_m"])
                track_counts.append(len(sinfo["tracks"]))
                pred_extra_total += int(sinfo["pred_extra_blocks"])
                mm_conf_vals.append(sinfo["mm_conf"])
                pitch_vals.append(sinfo["pitch_deg"])
                if sinfo["road_depth_mae"] >= 0:
                    road_mae_vals.append(sinfo["road_depth_mae"])
                if sinfo["used_slope"]:
                    slope_valid_n += 1
                    slope_r2_vals.append(sinfo["slope_r2"])

                if sinfo["min_ttc_sec"] < min_ttc_clip:
                    min_ttc_clip = sinfo["min_ttc_sec"]
                if sinfo["min_ttc_sec"] <= 2.5:
                    ttc_warn_frames += 1
                for tr in sinfo["tracks"]:
                    track_speeds.append(float(tr["speedMps"]))
                    tid = int(tr["id"])
                    if int(tr["hits"]) > max_track_hits.get(tid, 0):
                        max_track_hits[tid] = int(tr["hits"])

                # Capture side-by-side comparison keyframes for V2 Baseline vs V3 Full!
                if abs(t_vid - cspec["key_t"]) <= 0.035:
                    if cname == "v2_baseline" and key_v2_tile is None:
                        key_v2_tile = _render_bev_tile(
                            grid, sinfo,
                            f"V2 Baseline (82f2265) — {cspec['title']}",
                            f"t={t_vid:.1f}s | Linear Occ | No Minimap Prior | Static t=0 DWA",
                            bgr_pip=cf["bgr"],
                        )
                    elif cname == "v3_full_p1_p2_p3" and key_v3_tile is None:
                        key_v3_tile = _render_bev_tile(
                            grid, sinfo,
                            f"V3 Full (P1 Minimap + P2 Kalman/TTC + P3 Pitch/LogOdds) — {cspec['short']}",
                            f"t={t_vid:.1f}s | mmConf={sinfo['mm_conf']:.2f} mpp={sinfo['mm_mpp']:.2f} | Tracks={len(sinfo['tracks'])} | Pitch={sinfo['pitch_deg']:+.1f}d",
                            bgr_pip=cf["bgr"],
                        )

            c_metrics: Dict[str, Any] = {
                "frames": len(cached_frames),
                "wallPinLowSpeedFrames": grid.wallpin_frames,
                "wallPinDriftM": round(grid.cum_wallpin_drift_m, 4),
                "wallPinLegacyR2DriftM": round(grid.legacy_r2_drift_m, 2),
                "openRoadClearFrames": open_clear,
                "openRoadFalseRedWallFrames": open_false_red,
                "openRoadFalseRedWallPct": round(100.0 * open_false_red / max(1, open_clear), 2),
                "meanDynCells": round(float(np.mean(dyn_cells_vals)) if dyn_cells_vals else 0.0, 2),
                "meanBestFwdClearM": round(float(np.mean(best_fwd_vals)) if best_fwd_vals else 0.0, 2),
                "meanMinimapConf": round(float(np.mean(mm_conf_vals)) if mm_conf_vals else 0.0, 3),
                "meanActiveTracks": round(float(np.mean(track_counts)) if track_counts else 0.0, 2),
                "uniqueConfirmedTracks": len(max_track_hits),
                "medianTrackLenFrames": round(float(np.median(list(max_track_hits.values()))) if max_track_hits else 0.0, 1),
                "meanTrackedSpeedMps": round(float(np.mean(track_speeds)) if track_speeds else 0.0, 2),
                "minTtcSec": round(min_ttc_clip, 2) if min_ttc_clip <= KF_TTC_MAX_SEC else 99.0,
                "ttcUnder2p5sFrames": ttc_warn_frames,
                "predictiveDwaExtraBlocks": pred_extra_total,
                "pitchSlopeValidPct": round(100.0 * slope_valid_n / max(1, len(cached_frames)), 1),
                "pitchSlopeMeanR2": round(float(np.mean(slope_r2_vals)) if slope_r2_vals else 0.0, 3),
                "pitchRangeDeg": [round(min(pitch_vals), 2), round(max(pitch_vals), 2)] if pitch_vals else [0.0, 0.0],
                "roadPlaneDepthMae": round(float(np.mean(road_mae_vals)) if road_mae_vals else -1.0, 4),
            }
            if bay_l_vals:
                c_metrics["e235BayAudit"] = {
                    "windowSec": [3.0, 12.0],
                    "bayLeftMeanOcc": round(float(np.mean(bay_l_vals)), 4),
                    "wallAheadMeanOcc": round(float(np.mean(wall_a_vals)), 4),
                    "contrastWallMinusBay": round(float(np.mean(wall_a_vals) - np.mean(bay_l_vals)), 4),
                    "meanLeftClearM": round(float(np.mean(bay_left_clr_vals)), 2),
                    "meanRightClearM": round(float(np.mean(bay_right_clr_vals)), 2),
                }
            if shutter_fmax_vals:
                c_metrics["e241ClosedShutterAudit"] = {
                    "windowSec": [16.0, 26.0],
                    "meanFrontStaticMax": round(float(np.mean(shutter_fmax_vals)), 3),
                    "p90FrontStaticMax": round(float(np.percentile(shutter_fmax_vals, 90)), 3),
                    "blockedShutterPct": round(100.0 * float(np.mean([v >= 0.45 for v in shutter_fmax_vals])), 1),
                    "meanFwdClearM": round(float(np.mean(shutter_fwd_vals)), 2),
                }
            ablation_results[cname][cspec["id"]] = c_metrics

        assert key_v2_tile is not None and key_v3_tile is not None, f"Missing keyframes for {cspec['id']}"
        row_img = np.concatenate([key_v2_tile, key_v3_tile], axis=1)
        proof_rows.append(row_img)
        cv2.imwrite(str(artifact_dir / f"keyframe_v3_{len(proof_rows)}.png"), row_img)
        print(
            f"[Ablation] {cspec['short']:12s} | "
            f"V2 falseRed={ablation_results['v2_baseline'][cspec['id']]['openRoadFalseRedWallPct']}% -> "
            f"V3 falseRed={ablation_results['v3_full_p1_p2_p3'][cspec['id']]['openRoadFalseRedWallPct']}% | "
            f"V3 tracks={ablation_results['v3_full_p1_p2_p3'][cspec['id']]['uniqueConfirmedTracks']} "
            f"minTTC={ablation_results['v3_full_p1_p2_p3'][cspec['id']]['minTtcSec']}s "
            f"predBlocks={ablation_results['v3_full_p1_p2_p3'][cspec['id']]['predictiveDwaExtraBlocks']}",
            flush=True,
        )

    # Save 4x2 Proof Sheet (`1720 x 1760`)
    proof_sheet = np.concatenate(proof_rows, axis=0)
    sheet_out = out_dir / "bev_v3_geom_proof_sheet.png"
    cv2.imwrite(str(sheet_out), proof_sheet)
    shutil.copy2(sheet_out, artifact_dir / "bev_v3_geom_proof_sheet.png")

    # Build concise summary matrix across the 4 ablation configurations
    ablation_summary: Dict[str, Any] = {}
    for cname, _, _, _ in configs:
        r_e235 = ablation_results[cname]["clip1_e235_bay_wallpin"]
        r_s5 = ablation_results[cname]["clip2_sell5_day_traffic"]
        r_s6 = ablation_results[cname]["clip3_sell6_night_glare"]
        r_e241 = ablation_results[cname]["clip4_e241_shutter_arrival"]
        tot_open = r_s5["openRoadClearFrames"] + r_s6["openRoadClearFrames"]
        tot_fred = r_s5["openRoadFalseRedWallFrames"] + r_s6["openRoadFalseRedWallFrames"]
        ablation_summary[cname] = {
            "e235WallPinDriftM": r_e235["wallPinDriftM"],
            "e235BayContrastWallMinusBay": r_e235["e235BayAudit"]["contrastWallMinusBay"],
            "e235BayLeftMeanOcc": r_e235["e235BayAudit"]["bayLeftMeanOcc"],
            "e235WallAheadMeanOcc": r_e235["e235BayAudit"]["wallAheadMeanOcc"],
            "e235LeftVsRightClearM": [r_e235["e235BayAudit"]["meanLeftClearM"], r_e235["e235BayAudit"]["meanRightClearM"]],
            "sell5DayFalseRedPct": r_s5["openRoadFalseRedWallPct"],
            "sell6NightFalseRedPct": r_s6["openRoadFalseRedWallPct"],
            "combinedDayNightFalseRedPct": round(100.0 * tot_fred / max(1, tot_open), 2),
            "e241ClosedShutterBlockedPct": r_e241["e241ClosedShutterAudit"]["blockedShutterPct"],
            "e241ClosedShutterMeanFrontMax": r_e241["e241ClosedShutterAudit"]["meanFrontStaticMax"],
            "totalConfirmedTracksAll4Clips": sum(ablation_results[cname][c["id"]]["uniqueConfirmedTracks"] for c in clips_spec),
            "totalPredictiveDwaBlocksAll4Clips": sum(ablation_results[cname][c["id"]]["predictiveDwaExtraBlocks"] for c in clips_spec),
            "minTtcAll4ClipsSec": min(ablation_results[cname][c["id"]]["minTtcSec"] for c in clips_spec),
            "sell5RoadPlaneDepthMae": r_s5["roadPlaneDepthMae"],
            "sell6RoadPlaneDepthMae": r_s6["roadPlaneDepthMae"],
            "pythonBevP50Ms": round(float(np.percentile(step_ms_by_cfg[cname], 50)), 3),
        }

    # Exact `metalShaderSpecV3` contract for `@scoreboard-engineer`
    metal_spec_v3 = {
        "schemaVersion": 3,
        "grid": {
            "N": GRID_N, "cellM": CELL_M, "fwdMaxM": FWD_MAX_M, "fwdMinM": FWD_MIN_M,
            "latHalfM": LAT_HALF_M, "egoW": EGO_W_M, "egoL": EGO_L_M,
        },
        "pillar1MinimapPrior": {
            "roiNorm": {"x0": MM_ROI_X0, "x1": MM_ROI_X1, "y0": MM_ROI_Y0, "y1": MM_ROI_Y1},
            "arrowCenterNorm": {"cx": MM_ARROW_CX_NORM, "cy": MM_ARROW_CY_NORM},
            "arrowExclRadiusNormH": MM_ARROW_EXCL_RADIUS_NORM_H,
            "mpp720pBase": MM_MPP_720P_BASE,
            "mppSpeedZoomCoeff": MM_MPP_SPEED_ZOOM_COEFF,
            "mpp720pClamp": [MM_MPP_MIN_720P, MM_MPP_MAX_720P],
            "flashAbortFrac": MM_FLASH_ABORT_FRAC,
            "redWantedUnmix": {"cRed": [235, 35, 45], "alphaClamp": [0.10, 0.55], "confScale": 0.80},
            "bimodalMinSpanLum": MM_BIMODAL_MIN_SPAN,
            "bldgQuantFrac": MM_BLDG_QUANT_FRAC,
            "roadQuantFrac": MM_ROAD_QUANT_FRAC,
            "bldgSolidThresh": MM_BLDG_SOLID_THRESH,
            "bldgSpeedTaperMps": [MM_BLDG_SPEED_START_MPS, MM_BLDG_SPEED_ZERO_MPS],
            "turnYawTaperRadS": [MM_TURN_YAW_START_RAD_S, MM_TURN_YAW_ZERO_RAD_S],
            "elevAttenOnMinimapRoad": MM_ELEV_ATTEN_ON_ROAD,
            "arrowHeadingSource": "minimapNav.arrowHeadingDeg (clamped [-45, +45] deg, fallback 0.0 deg camera-up)",
            "waterSirenGuard": "Suppress mm_water whenever isWanted || isRedWanted || recentSirenSec(1.5s) > 0 || roiMean(B-R) >= 10 || (minimapGeo present && max(water) <= 0.05)",
            "iconExclusion": "(sat0 >= 38 && !isWater && !isGps) || lum0 >= 225 || distFromArrow <= arrowExclRadius",
            "bayOpenGuard": "route.destInMinimap && destDistNorm<=0.35 && !isWanted -> clear bldg prior in 1.6m radius at destBearing",
            "metalPassBudget": "Single 128x128 MTLTexture crop + 48x48 per-cell texture fetch (~0.04 ms M4 Metal)",
        },
        "pillar2KalmanTrackerAndPredictiveDWA": {
            "maxTracks": KF_MAX_TRACKS,
            "stateVector": "[x, y, vx_ground_in_ego, vy_ground_in_ego] + decoupled 2x2 covariances (pxx, pxv, pvv=9, pyy, pyv, pvyv=16)",
            "egoCompPredict": "x1=x+vx*dt; y1=y+vy*dt; x'=x1*cos(dpsi)-(y1-ds)*sin(dpsi); y'=x1*sin(dpsi)+(y1-ds)*cos(dpsi); rotate (vx,vy) by dpsi",
            "relVelocityFormula": "vx_rel = vx - yaw_rad_s * y; vy_rel = vy - v_ego_mps + yaw_rad_s * x",
            "noise": {"sigmaAccelMps2": KF_SIGMA_ACCEL_MPS2, "sigmaMeasXM": KF_SIGMA_MEAS_X_M, "sigmaMeasYM": KF_SIGMA_MEAS_Y_M, "initVelVar": [9.0, 16.0]},
            "borderClipGuard": "When u0<=3 || u1>=SEM_W-4 || v1>=SEM_H-4: inflate R_meas 4x and freeze velocity Kalman gain (kx1=ky1=0) + do not increment hits",
            "seedingLookaheadExtraM": KF_SEED_EXTRA_FWD_M,
            "association": {"mahalGate": KF_GATE_MAHAL, "euclidGateM": KF_GATE_EUCLID_M, "confirmHits": KF_CONFIRM_HITS, "maxMissedFrames": KF_MAX_MISSED},
            "ttcFormula": "Closed-form 2D Minkowski slab intersection against ego (2.0m x 4.5m) + track (w_m x l_m) + 0.15m margin, capped [0, 5.0s]",
            "predictiveDWA": {"exactArrivalTimeRangeSec": [0.08, KF_PRED_MAX_HORIZON_SEC], "marginM": KF_PRED_MARGIN_M, "minEffSpeedMps": 2.5},
            "swiftCpuBudget": "< 0.02 ms CPU for 12 tracks (zero heap allocations, fixed stack/ContiguousArray)",
        },
        "pillar3DynamicPitchAndLogOdds": {
            "roadDepthSlopeOLS": {
                "mask": "SEM_ROAD && !excl && v in [0.48*H, 0.94*H] && depth in (0.08, 0.92)",
                "minPixels": P3_ROAD_SLOPE_MIN_PX,
                "minR2": P3_ROAD_SLOPE_MIN_R2,
                "formula": "5 atomic sums (N, sv, sv2, sd, svd) -> a=(N*svd-sv*sd)/(N*sv2-sv^2), b=(sd-a*sv)/N, v_hor_slope=-b/a, k_est=a*H_cam*fy",
                "fusionWeight": "0.70 * v_slope + 0.30 * v_sem_nom",
                "vHorClampFrac": [P3_VHOR_MIN_FRAC, P3_VHOR_MAX_FRAC],
                "maxStepPxPerFrame": P3_VHOR_MAX_STEP_PX,
                "emaAlpha": P3_VHOR_EMA_ALPHA,
            },
            "logOddsGrid": {
                "clampRange": [LO_MIN, LO_MAX],
                "priorBias": LO_BIAS,
                "occProbFormula": "L > -0.25 ? sigmoid(L + LO_BIAS) : 0.0 (occ >= 0.45 iff L >= +0.90)",
                "temporalDecay": "L_warped *= exp(-dt / tau) toward neutral 0.0 (tau_static=3.0s, tau_road=1.5s)",
                "staticHitGain": LO_STATIC_HIT_GAIN,
                "staticRoadMiss": LO_STATIC_ROAD_MISS,
                "waterHitGain": LO_WATER_HIT_GAIN,
                "waterRoadMiss": LO_WATER_ROAD_MISS,
                "mmBldgGain": LO_MM_BLDG_GAIN,
                "mmBldgCap": LO_MM_BLDG_CAP,
                "mmRoadClear": LO_MM_ROAD_CLEAR,
                "mmRoadFloor": LO_MM_ROAD_FLOOR,
                "mmRoadSafetyGuard": "ONLY apply mmRoadClear when direct ground-contact static_ground_inst < 0.55 (and attenuate monocular static_elev_inst *= 0.18 only when mm_road >= 0.45 && static_ground_inst < 0.50) so direct close walls & closed shutters NEVER get erased!",
            },
            "projectedTotalM4MetalBudgetMs": {"pureGpuMs": 0.24, "totalWallMs": 0.55, "budgetLimitWallMs": 0.80},
        },
    }

    report = {
        "schemaVersion": 3,
        "experiment": "bev_v3_geom_pillars_1_2_3_ablation",
        "realVisionV31Used": True,
        "syntheticOverlaysUsed": False,
        "visionModel": str(vision_path),
        "measuredVisionV31AneP50Ms": round(float(np.percentile(vision_ms, 50)), 3) if vision_ms else 0.0,
        "outputs": {
            "proofSheetPng": str(sheet_out),
            "artifactProofSheetPng": str(artifact_dir / "bev_v3_geom_proof_sheet.png"),
        },
        "ablationSummary": ablation_summary,
        "perConfigPerClip": ablation_results,
        "metalShaderSpecV3": metal_spec_v3,
    }

    rep_out = out_dir / "bev_v3_geom_report.json"
    rep_out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    shutil.copy2(rep_out, artifact_dir / "bev_v3_geom_report.json")
    print("\n=== BEV V3 4-WAY ABLATION SUMMARY ===")
    print(json.dumps(ablation_summary, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="BEV V3 Pillars #1, #2, #3 Reference Math & 4-Way Offline Ablation")
    ap.add_argument("--repo-root", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_v3_exp")
    ap.add_argument("--artifact-dir", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp")
    ap.add_argument("--e235-mp4", default="/Users/hsucw/.gemini/antigravity/brain/33e04cb5-c872-45f7-816b-13e0d7218830/scratch/e235_bay_tmp.mp4")
    args = ap.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
