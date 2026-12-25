#!/usr/bin/env python3
"""
Minimap <-> 3D Main-View Synchronization Research Analyzer
==========================================================
Pure Python 3 stdlib + ffmpeg/ffprobe raw RGB24 pipe (0 PIL / 0 cv2 / 0 numpy).

Measures four quantitative synchronization dimensions across 60 FPS / 30 FPS
GTA VI gameplay MP4 clips + paired V3 telemetry JSONL / debug_windows:

1. Dual-Color Minimap Route & Geometry Extraction:
   - Purple mission GPS:  R > 130, B > 140, G < min(R,B)*0.72, R-G > 45, B-G > 55
   - Cyan player GPS (`設定目的地`):
     * Baseline brief gate: B > 150, G > 140, G-R > 45, B-R > 55
     * Calibrated zero-FP gate (rejects slate-blue minimap & ocean water):
       G > 170, B > 150, G-R > 55, B-R > 55, (B - G) < 42, ribbonFrac <= 0.14
   - Yellow mission GPS:  R > 195, G > 165, B < 105, R-B > 95
   - Player arrow 360 deg template heading around norm (0.125, 0.919)
   - Slate-gray road ribbon principal orientation + polar-ring rotational rate

2. Temporal Phase Lag (ms):
   - Cross-correlates 3D main-view horizontal optical yaw rate omega_3d(t)
     against Minimap polar-ring rotation rate omega_minimap(t), plus DualSense
     steering/camera input u_yaw(t) -> omega_3d(t) and u_yaw(t) -> omega_minimap(t),
     with parabolic sub-frame lag interpolation.

3. Lookahead Lead Time at Intersections:
   - Measures near-zone vs far-lookahead minimap curvature lead (`gpsFarSteer - gpsNearSteer`)
     and exact lead time (seconds) before 3D lateral road opening appears in
     `corridorRoad9` (`bins 0..2` or `bins 6..8`) / 3D visual corridor proxy,
     plus premature sidewalk-steer risk when `wNav` is not gated by `D_eff * R_side`.

4. Live Sync Score (`minimap3dSyncScore in [0, 1]`):
   - Real-time consistency metric fusing heading agreement, 3D corridor feasibility
     along `x_nav`, and camera-vs-vehicle arrow alignment (`IN_SYNC`, `TURN_PRELOAD`,
     `DESYNC_OVERPASS_OR_CAM`, `NO_GPS`).
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

CORRIDOR_X: Tuple[float, ...] = (-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88)

# Precomputed 72-angle LUT (5 deg step, -180..+175 deg) for player arrow template matching
ARROW_LUT_72: List[Tuple[float, float, float]] = [
    (float(deg), math.sin(math.radians(deg)), -math.cos(math.radians(deg)))
    for deg in range(-180, 180, 5)
]

# Precomputed 72-angle unit vectors (0..355 deg) for polar ring rotational correlation
POLAR_ANGLES_72: List[Tuple[float, float]] = [
    (math.cos(math.radians(deg)), math.sin(math.radians(deg)))
    for deg in range(0, 360, 5)
]

# Precomputed 19-angle fan (-72..+72 deg, 8 deg step) for forward minimap road ribbon orientation
ROAD_FAN_19: List[Tuple[float, float, float]] = [
    (float(deg), math.sin(math.radians(deg)), -math.cos(math.radians(deg)))
    for deg in range(-72, 73, 8)
]


def clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return lo if val < lo else (hi if val > hi else val)


def wrap_deg_180(deg: float) -> float:
    a = math.fmod(deg, 360.0)
    if a > 180.0:
        a -= 360.0
    elif a <= -180.0:
        a += 360.0
    return a


def safe_mean(vals: Sequence[float], default: float = 0.0) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    return sum(clean) / len(clean) if clean else default


def safe_median(vals: Sequence[float], default: float = 0.0) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    return float(statistics.median(clean)) if clean else default


def safe_p90(vals: Sequence[float], default: float = 0.0) -> float:
    clean = sorted(v for v in vals if math.isfinite(v))
    if not clean:
        return default
    idx = min(len(clean) - 1, int(round(0.90 * (len(clean) - 1))))
    return float(clean[idx])


# ---------------------------------------------------------------------------
# Color Predicates (Exact Swift-compatible integer RGB [0..255] predicates)
# ---------------------------------------------------------------------------


def is_purple_mission_gps(r: int, g: int, b: int) -> bool:
    """Matches WorldModelV3Pipeline.scanMinimapNavigation purple/magenta predicate."""
    min_rb = r if r < b else b
    return (
        r > 130
        and b > 140
        and float(g) < float(min_rb) * 0.72
        and (r - g) > 45
        and (b - g) > 55
    )


def is_cyan_gps_baseline(r: int, g: int, b: int) -> bool:
    """Baseline cyan GPS threshold from specification."""
    return b > 150 and g > 140 and (g - r) > 45 and (b - r) > 55


def is_cyan_gps_calibrated(r: int, g: int, b: int) -> bool:
    """
    Calibrated zero-FP GTA VI player-marked (`設定目的地`) mint-cyan GPS predicate:
    - True GTA VI player GPS ribbon has mean RGB ~(82, 216, 206), G >= B - 42, G > 170.
    - Rejects slate-blue minimap roads ~(146, 165, 204), dark steel blocks ~(100, 125, 173),
      and map ocean water ~(69, 160, 189).
    """
    return (
        g > 170
        and b > 150
        and (g - r) > 55
        and (b - r) > 55
        and (b - g) < 42
    )


def is_yellow_mission_gps(r: int, g: int, b: int) -> bool:
    """Matches WorldModelV3Pipeline.scanMinimapNavigation yellow mission route predicate."""
    return r > 195 and g > 165 and b < 105 and (r - b) > 95


# ---------------------------------------------------------------------------
# Pure-CPU Frame Feature Extraction (Minimap + 3D Optical Yaw Strip + 3D Road)
# ---------------------------------------------------------------------------


def extract_frame_sync_features(
    rgb: bytes,
    w: int,
    h: int,
    stride: int = 2,
) -> Dict[str, Any]:
    """
    Extracts minimap dual-color GPS (near/far/combined), player arrow 360° heading,
    minimap polar-ring luminance descriptor (for rotational velocity), minimap road
    ribbon orientation, 3D horizon horizontal luminance profile (for 3D optical yaw
    velocity), and 9-bin 3D visual road-asphalt proxy.
    """
    mv = memoryview(rgb)
    row_bytes = w * 3

    # 1. Player Arrow Disc & Closed-Form 360 deg Heading (z^3 + I_2 elongation + V-notch disambiguator)
    # Eliminates the +-120 deg equilateral-triangle alias bug in naive triangle template matching!
    est_cx_f = w * 0.125
    est_cy_f = h * 0.9205
    est_cx = int(round(est_cx_f))
    est_cy = int(round(est_cy_f))
    r_max = max(4.5, h * 0.0155)
    ri = max(4, int(round(r_max)))
    search_r2 = (r_max * 0.95) ** 2
    white_r2 = (r_max * 0.74) ** 2

    dark_cnt = 0
    white_pts: List[Tuple[float, float, float]] = []
    dark_lum_thresh = 96.0 if h < 500 else 82.0

    for dy in range(-ri, ri + 1):
        py = est_cy + dy
        if py < 0 or py >= h:
            continue
        r_off = py * row_bytes
        for dx in range(-ri, ri + 1):
            d2 = float(dx * dx + dy * dy)
            if d2 > search_r2:
                continue
            px = est_cx + dx
            if px < 0 or px >= w:
                continue
            idx = r_off + px * 3
            r = mv[idx]
            g = mv[idx + 1]
            b = mv[idx + 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            sat = max(r, g, b) - min(r, g, b)
            if lum < dark_lum_thresh:
                dark_cnt += 1
            if d2 <= white_r2 and lum > 138.0 and sat < 48:
                white_pts.append((float(px), float(py), lum - 125.0))

    arrow_detected = False
    arrow_heading_deg = 0.0
    arrow_conf = 0.0
    disc_cx = est_cx_f
    disc_cy = est_cy_f

    def _bilerp_lum(fx: float, fy: float) -> float:
        bx0 = max(0, min(w - 2, int(math.floor(fx))))
        by0 = max(0, min(h - 2, int(math.floor(fy))))
        tx = fx - bx0
        ty = fy - by0

        def _pl(qx: int, qy: int) -> float:
            ii = (qy * w + qx) * 3
            return 0.299 * mv[ii] + 0.587 * mv[ii + 1] + 0.114 * mv[ii + 2]

        return (
            (1.0 - tx) * (1.0 - ty) * _pl(bx0, by0)
            + tx * (1.0 - ty) * _pl(bx0 + 1, by0)
            + (1.0 - tx) * ty * _pl(bx0, by0 + 1)
            + tx * ty * _pl(bx0 + 1, by0 + 1)
        )

    min_dark_cnt = 3 if h < 500 else 10
    min_white_cnt = 2 if h < 500 else 5
    if dark_cnt >= min_dark_cnt and len(white_pts) >= min_white_cnt:
        wsum = sum(p[2] for p in white_pts)
        if wsum > 1.0:
            wcx = sum(p[0] * p[2] for p in white_pts) / wsum
            wcy = sum(p[1] * p[2] for p in white_pts) / wsum
            c3_re = 0.0
            c3_im = 0.0
            for px_f, py_f, wt in white_pts:
                a = (px_f - wcx) / r_max
                b_up = -(py_f - wcy) / r_max
                c3_re += wt * (b_up * b_up * b_up - 3.0 * b_up * a * a)
                c3_im += wt * (3.0 * b_up * b_up * a - a * a * a)
            theta0 = math.degrees(math.atan2(c3_im, c3_re)) / 3.0

            best_cand = theta0
            best_score = -1e18
            second_score = -1e18
            for off in (0.0, 120.0, -120.0):
                cand = wrap_deg_180(theta0 + off)
                rad = math.radians(cand)
                ux, uy = math.sin(rad), -math.cos(rad)
                vx, vy = -uy, ux
                i2 = (
                    sum(
                        wt
                        * (
                            (((px_f - wcx) / r_max) * ux + ((py_f - wcy) / r_max) * uy) ** 2
                            - (((px_f - wcx) / r_max) * vx + ((py_f - wcy) / r_max) * vy) ** 2
                        )
                        for px_f, py_f, wt in white_pts
                    )
                    / wsum
                )
                tip_l = _bilerp_lum(wcx + 0.34 * r_max * ux, wcy + 0.34 * r_max * uy)
                notch_l = _bilerp_lum(wcx - 0.24 * r_max * ux, wcy - 0.24 * r_max * uy)
                # Combine isosceles elongation I_2 (strongest discriminator) + tip brightness - rear V-notch darkness
                sc = i2 * 8000.0 + (tip_l - 1.25 * notch_l)
                if sc > best_score:
                    second_score = best_score
                    best_score = sc
                    best_cand = cand
                elif sc > second_score:
                    second_score = sc

            arrow_detected = True
            arrow_heading_deg = best_cand
            arrow_conf = clamp(0.45 + (best_score - second_score) / 120.0, 0.35, 1.0)

    # 2. Inner Minimap Card ROI: x in [0.022..0.228], y in [0.758..0.958]
    # Strictly excludes turn-by-turn banner box above y=0.752 and outer circular icon badges.
    x0 = max(0, min(w - 2, int(w * 0.022)))
    x1 = max(x0 + 2, min(w, int(w * 0.228)))
    y0 = max(0, min(h - 2, int(h * 0.758)))
    y1 = max(y0 + 2, min(h, int(h * 0.958)))
    roi_w = x1 - x0
    roi_h = y1 - y0
    excl_r2 = (r_max * 1.55) ** 2
    look_scale = max(8.0, roi_h * 0.45)
    near_max_r = max(r_max * 1.8, roi_h * 0.34)
    far_max_r = max(near_max_r + 4.0, roi_h * 0.92)

    step = max(1, stride)
    sampled = 0
    slate_like_cnt = 0

    # Accumulators: [vx, vy, wt, count, near_vx, near_vy, near_wt, far_vx, far_vy, far_wt]
    p_acc = [0.0] * 10
    c_base_cnt = 0
    c_acc = [0.0] * 10
    y_acc = [0.0] * 10

    # Store slate luminance grid values for road-ribbon orientation
    lum_sum = 0.0
    lum_cnt = 0
    road_candidates: List[Tuple[float, float, float]] = []

    for py in range(y0, y1, step):
        r_off = py * row_bytes
        dy = float(py) - disc_cy
        for px in range(x0, x1, step):
            sampled += 1
            idx = r_off + px * 3
            r = mv[idx]
            g = mv[idx + 1]
            b = mv[idx + 2]

            if b > r + 10 and 75 <= r <= 195 and 95 <= g <= 215 and 125 <= b <= 240:
                slate_like_cnt += 1

            dx = float(px) - disc_cx
            r2 = dx * dx + dy * dy
            if r2 <= excl_r2:
                continue

            if is_cyan_gps_baseline(r, g, b):
                c_base_cnt += 1

            matched_acc: Optional[List[float]] = None
            if is_purple_mission_gps(r, g, b):
                matched_acc = p_acc
            elif is_cyan_gps_calibrated(r, g, b):
                matched_acc = c_acc
            elif is_yellow_mission_gps(r, g, b):
                matched_acc = y_acc

            if matched_acc is not None:
                dist = math.sqrt(r2)
                ux = dx / dist
                uy = dy / dist
                wt = math.exp(-(((dist - look_scale * 0.55) / (look_scale * 0.65)) ** 2)) * (
                    1.5 if dy < 0.0 else 0.65
                )
                matched_acc[0] += ux * wt
                matched_acc[1] += uy * wt
                matched_acc[2] += wt
                matched_acc[3] += 1.0
                if dy < r_max * 0.5 and dist <= near_max_r:
                    matched_acc[4] += ux
                    matched_acc[5] += uy
                    matched_acc[6] += 1.0
                elif dy < 0.0 and dist <= far_max_r:
                    matched_acc[7] += ux
                    matched_acc[8] += uy
                    matched_acc[9] += 1.0
            else:
                # Non-GPS pixel inside upper minimap: check slate road vs city block
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                lum_sum += lum
                lum_cnt += 1
                if dy < -r_max * 1.3 and b >= g >= r - 10 and (b - r) <= 95:
                    dist = math.sqrt(r2)
                    if dist <= roi_h * 0.78:
                        road_candidates.append((dx, dy, lum))

    slate_frac = float(slate_like_cnt) / max(1, sampled)
    # Minimap is visible during live gameplay when slate card + dark arrow disc exist (and not full-screen ocean map)
    minimap_visible = (slate_frac >= 0.22 and dark_cnt >= min_dark_cnt)

    min_pts = max(5, int(sampled * 0.0025))
    p_cnt = int(p_acc[3])
    c_cnt = int(c_acc[3])
    y_cnt = int(y_acc[3])
    c_frac = float(c_cnt) / max(1, sampled)

    # Ribbon-fraction guard (<= 0.14) rejects full-screen water blobs during pause-map transitions
    use_purple = p_cnt >= min_pts and p_acc[2] > 0.01 and p_cnt >= c_cnt and p_cnt >= y_cnt
    use_cyan = (
        not use_purple
        and c_cnt >= min_pts
        and c_frac <= 0.14
        and c_acc[2] > 0.01
        and (c_cnt >= y_cnt or y_cnt < min_pts)
    )
    use_yellow = not use_purple and not use_cyan and y_cnt >= min_pts and y_acc[2] > 0.01

    gps_detected = use_purple or use_cyan or use_yellow
    gps_color = "purple" if use_purple else ("cyan" if use_cyan else ("yellow" if use_yellow else "none"))
    chosen = p_acc if use_purple else (c_acc if use_cyan else (y_acc if use_yellow else None))
    matched_cnt = int(chosen[3]) if chosen else 0
    gps_conf = (
        clamp(float(matched_cnt) / max(8.0, sampled * 0.014), 0.0, 1.0)
        if gps_detected
        else 0.0
    )

    ref_arrow = arrow_heading_deg if arrow_detected else 0.0
    gps_heading_deg = 0.0
    corrected_turn_deg = 0.0
    corrected_nav_steer = 0.0
    camera_nav_steer = 0.0
    gps_near_steer = 0.0
    gps_far_steer = 0.0

    if gps_detected and chosen is not None:
        gps_heading_deg = math.degrees(math.atan2(chosen[0], -chosen[1]))
        camera_nav_steer = clamp(gps_heading_deg / 55.0, -1.0, 1.0)
        corrected_turn_deg = wrap_deg_180(gps_heading_deg - ref_arrow)
        corrected_nav_steer = clamp(corrected_turn_deg / 55.0, -1.0, 1.0)

        if chosen[6] >= 3.0:
            near_deg = math.degrees(math.atan2(chosen[4], -chosen[5]))
            gps_near_steer = clamp(near_deg / 55.0, -1.0, 1.0)
        else:
            gps_near_steer = camera_nav_steer

        if chosen[9] >= 3.0:
            far_deg = math.degrees(math.atan2(chosen[7], -chosen[8]))
            gps_far_steer = clamp(far_deg / 55.0, -1.0, 1.0)
        else:
            gps_far_steer = camera_nav_steer

    # 3. Gray/Slate Road Ribbon Orientation on Minimap (fan accumulation above disc)
    mean_bg_lum = (lum_sum / lum_cnt) if lum_cnt > 0 else 135.0
    road_ribbon_deg = 0.0
    road_ribbon_conf = 0.0
    if road_candidates:
        bright_pts = [(dx, dy, lum - mean_bg_lum) for (dx, dy, lum) in road_candidates if lum > mean_bg_lum + 10.0]
        if len(bright_pts) > 180:
            step_bp = max(2, len(bright_pts) // 150)
            bright_pts = bright_pts[::step_bp]
        if len(bright_pts) >= 8:
            best_fan_sc = -1e18
            second_fan_sc = -1e18
            best_fan_deg = 0.0
            corridor_half_w = max(3.5, roi_w * 0.075)
            for deg, ux, uy in ROAD_FAN_19:
                vx, vy = -uy, ux
                sc = 0.0
                for dx, dy, dlum in bright_pts:
                    du = dx * ux + dy * uy
                    if du > 0.0:
                        dv = abs(dx * vx + dy * vy)
                        if dv <= corridor_half_w:
                            sc += dlum * (1.0 - 0.4 * (dv / corridor_half_w))
                if sc > best_fan_sc:
                    second_fan_sc = best_fan_sc
                    best_fan_sc = sc
                    best_fan_deg = deg
                elif sc > second_fan_sc:
                    second_fan_sc = sc
            if best_fan_sc > 25.0:
                road_ribbon_deg = best_fan_deg
                road_ribbon_conf = clamp((best_fan_sc - max(0.0, second_fan_sc)) / max(40.0, best_fan_sc), 0.0, 1.0)

    # 4. High-Pass Azimuthal Edge + Chroma Polar Ring around (disc_cx, disc_cy)
    # Kills static translucent minimap card shading vignette while preserving rotating roads & GPS ribbons!
    radii = [max(6.0, roi_h * frac) for frac in (0.28, 0.44, 0.60)]
    raw_lum_72: List[float] = []
    raw_chr_72: List[float] = []
    for c_ang, s_ang in POLAR_ANGLES_72:
        acc_l = 0.0
        acc_c = 0.0
        cnt_l = 0
        for rad in radii:
            px = int(round(disc_cx + rad * c_ang))
            py = int(round(disc_cy + rad * s_ang))
            if x0 <= px < x1 and y0 <= py < y1:
                idx = py * row_bytes + px * 3
                rr = mv[idx]
                gg = mv[idx + 1]
                bb = mv[idx + 2]
                acc_l += 0.299 * rr + 0.587 * gg + 0.114 * bb
                acc_c += float(max(gg - rr, rr - gg, 0))
                cnt_l += 1
        raw_lum_72.append(acc_l / cnt_l if cnt_l > 0 else mean_bg_lum)
        raw_chr_72.append(acc_c / cnt_l if cnt_l > 0 else 0.0)

    polar_ring_72: List[float] = [
        (raw_lum_72[k] - 0.5 * (raw_lum_72[(k - 3) % 72] + raw_lum_72[(k + 3) % 72])) + 0.45 * raw_chr_72[k]
        for k in range(72)
    ]

    # 5. 3D Main-View Horizon Column Luminance Strip (y in [0.22..0.48], 64 cols across x in [0.16..0.84])
    # Used for zero-dependency 1D phase/template shift measurement of 3D camera optical yaw rate!
    hy0 = max(0, int(h * 0.22))
    hy1 = max(hy0 + 2, int(h * 0.48))
    hx0 = max(0, int(w * 0.16))
    hx1 = max(hx0 + 16, int(w * 0.84))
    n_cols = 64
    span_hx = hx1 - hx0
    horizon_strip_64: List[float] = []
    h_step_y = max(2, (hy1 - hy0) // 14)
    for ci in range(n_cols):
        cx0 = hx0 + (ci * span_hx) // n_cols
        cx1 = max(cx0 + 1, hx0 + ((ci + 1) * span_hx) // n_cols)
        mid_x = (cx0 + cx1) // 2
        s_val = 0.0
        s_cnt = 0
        for py in range(hy0, hy1, h_step_y):
            idx = py * row_bytes + mid_x * 3
            s_val += 0.299 * mv[idx] + 0.587 * mv[idx + 1] + 0.114 * mv[idx + 2]
            s_cnt += 1
        horizon_strip_64.append(s_val / max(1, s_cnt))

    # 6. Lightweight 9-bin 3D Visual Asphalt Proxy (y in [0.46..0.74], masking bottom-left minimap & center ego hood)
    ry0 = max(0, int(h * 0.46))
    ry1 = max(ry0 + 2, int(h * 0.74))
    rx_min = max(0, int(w * 0.05))
    rx_max = max(rx_min + 9, int(w * 0.95))
    r_span = rx_max - rx_min
    mini_mask_x = int(w * 0.25)
    mini_mask_y = int(h * 0.68)
    ego_x0 = int(w * 0.36)
    ego_x1 = int(w * 0.64)
    ego_y0 = int(h * 0.58)
    visual_road9: List[float] = []
    r_step_y = max(2, (ry1 - ry0) // 12)
    r_step_x = max(2, (r_span // 9) // 10)
    for bi in range(9):
        bx0 = rx_min + (bi * r_span) // 9
        bx1 = max(bx0 + 1, rx_min + ((bi + 1) * r_span) // 9)
        asphalt_hits = 0
        tot = 0
        for py in range(ry0, ry1, r_step_y):
            r_off = py * row_bytes
            for px in range(bx0, bx1, r_step_x):
                if px < mini_mask_x and py >= mini_mask_y:
                    continue
                if ego_x0 <= px <= ego_x1 and py >= ego_y0:
                    continue
                tot += 1
                idx = r_off + px * 3
                r = mv[idx]
                g = mv[idx + 1]
                b = mv[idx + 2]
                sat = max(r, g, b) - min(r, g, b)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                # Paved urban asphalt / concrete road surface signature
                if sat <= 38 and 42.0 <= lum <= 185.0:
                    asphalt_hits += 1
        visual_road9.append(round(asphalt_hits / max(1, tot), 4))

    return {
        "minimapVisible": minimap_visible,
        "slateFrac": round(slate_frac, 4),
        "arrowDetected": arrow_detected,
        "arrowHeadingDeg": round(arrow_heading_deg, 2),
        "arrowConf": round(arrow_conf, 3),
        "gpsDetected": gps_detected,
        "gpsColor": gps_color,
        "gpsConf": round(gps_conf, 4),
        "purpleCount": p_cnt,
        "cyanCalibratedCount": c_cnt,
        "cyanBaselineCount": c_base_cnt,
        "yellowCount": y_cnt,
        "sampledPixels": sampled,
        "gpsHeadingDeg": round(gps_heading_deg, 2),
        "correctedTurnDeg": round(corrected_turn_deg, 2),
        "cameraNavSteer": round(camera_nav_steer, 4),
        "correctedNavSteer": round(corrected_nav_steer, 4),
        "gpsNearSteer": round(gps_near_steer, 4),
        "gpsFarSteer": round(gps_far_steer, 4),
        "curvatureLead": round(gps_far_steer - gps_near_steer, 4),
        "roadRibbonDeg": round(road_ribbon_deg, 2),
        "roadRibbonConf": round(road_ribbon_conf, 3),
        "polarRing72": polar_ring_72,
        "horizonStrip64": horizon_strip_64,
        "visualRoad9": visual_road9,
    }


# ---------------------------------------------------------------------------
# Frame-to-Frame Optical 3D Yaw Velocity & Minimap Angular Velocity
# ---------------------------------------------------------------------------


def estimate_1d_shift_subpixel(
    prev_strip: Sequence[float],
    curr_strip: Sequence[float],
    max_shift: int = 8,
) -> float:
    """
    Estimates horizontal shift delta_col in [-max_shift, +max_shift] minimizing SAD
    between prev_strip and curr_strip, with parabolic sub-bin refinement.
    When camera yaws RIGHT (+omega_3d > 0), scene features move LEFT in image (curr[x] ~ prev[x + shift], shift > 0).
    """
    n = len(prev_strip)
    if n < 2 * max_shift + 5 or len(curr_strip) != n:
        return 0.0
    p_mean = sum(prev_strip) / n
    c_mean = sum(curr_strip) / n
    p_norm = [v - p_mean for v in prev_strip]
    c_norm = [v - c_mean for v in curr_strip]
    energy = sum(abs(v) for v in p_norm) / n
    if energy < 1.2:
        return 0.0

    costs: Dict[int, float] = {}
    best_s = 0
    best_cost = 1e18
    for s in range(-max_shift, max_shift + 1):
        i0 = max(0, -s)
        i1 = min(n, n - s)
        cnt = i1 - i0
        if cnt <= 4:
            continue
        err = 0.0
        for i in range(i0, i1):
            err += abs(c_norm[i] - p_norm[i + s])
        cost = err / cnt
        costs[s] = cost
        if cost < best_cost:
            best_cost = cost
            best_s = s

    sub = float(best_s)
    if -max_shift < best_s < max_shift and (best_s - 1) in costs and (best_s + 1) in costs:
        ym = costs[best_s - 1]
        y0 = costs[best_s]
        yp = costs[best_s + 1]
        denom = ym - 2.0 * y0 + yp
        if abs(denom) > 1e-6:
            sub += clamp(0.5 * (ym - yp) / denom, -0.5, 0.5)
    return sub


def estimate_circular_ring_shift_deg(
    prev_ring: Sequence[float],
    curr_ring: Sequence[float],
    max_steps: int = 6,
    step_deg: float = 5.0,
) -> float:
    """
    Estimates circular angular shift (in degrees) of the 72-sample polar minimap ring.
    When camera yaws RIGHT (+omega > 0), the minimap rotates COUNTER-CLOCKWISE, so
    features at angle theta move to theta - delta. Defined with sign matching +omega_3d > 0 = right turn!
    """
    n = len(prev_ring)
    if n < 16 or len(curr_ring) != n:
        return 0.0
    p_mean = sum(prev_ring) / n
    c_mean = sum(curr_ring) / n
    p_norm = [v - p_mean for v in prev_ring]
    c_norm = [v - c_mean for v in curr_ring]
    energy = sum(abs(v) for v in p_norm) / n
    if energy < 1.0:
        return 0.0

    costs: Dict[int, float] = {}
    best_k = 0
    best_cost = 1e18
    for k in range(-max_steps, max_steps + 1):
        err = 0.0
        for i in range(n):
            err += abs(c_norm[i] - p_norm[(i + k) % n])
        cost = err / n
        costs[k] = cost
        if cost < best_cost:
            best_cost = cost
            best_k = k

    sub_k = float(best_k)
    if -max_steps < best_k < max_steps and (best_k - 1) in costs and (best_k + 1) in costs:
        ym = costs[best_k - 1]
        y0 = costs[best_k]
        yp = costs[best_k + 1]
        denom = ym - 2.0 * y0 + yp
        if abs(denom) > 1e-6:
            sub_k += clamp(0.5 * (ym - yp) / denom, -0.5, 0.5)
    # In screen coordinates (+x right, +y down), increasing angle index is clockwise;
    # when turning right, minimap rotates counter-clockwise -> curr[i] = prev[i + k] with k > 0!
    return sub_k * step_deg


# ---------------------------------------------------------------------------
# Cross-Correlation Phase Lag Estimator (with Sub-Frame Parabolic Peak)
# ---------------------------------------------------------------------------


def cross_correlate_lag_ms(
    sig_ref: Sequence[float],
    sig_target: Sequence[float],
    dt_sec: float,
    max_lag_sec: float = 0.45,
) -> Dict[str, Any]:
    """
    Computes normalized Pearson cross-correlation r(k) = corr(sig_ref[t], sig_target[t + k]).
    A POSITIVE lag_ms > 0 means `sig_target` LAGS BEHIND `sig_ref` by `lag_ms` milliseconds!
    """
    n = min(len(sig_ref), len(sig_target))
    if n < 12 or dt_sec <= 0.0:
        return {"valid": False, "lagFrames": 0.0, "lagMs": 0.0, "peakCorr": 0.0, "curve": []}

    max_k = min(n // 3, max(1, int(round(max_lag_sec / dt_sec))))
    r_mean = sum(sig_ref[:n]) / n
    t_mean = sum(sig_target[:n]) / n
    a = [sig_ref[i] - r_mean for i in range(n)]
    b = [sig_target[i] - t_mean for i in range(n)]

    var_a = sum(v * v for v in a)
    var_b = sum(v * v for v in b)
    if var_a < 1e-9 or var_b < 1e-9:
        return {"valid": False, "lagFrames": 0.0, "lagMs": 0.0, "peakCorr": 0.0, "curve": []}

    corrs: Dict[int, float] = {}
    best_k = 0
    best_r = -2.0
    curve: List[Dict[str, float]] = []

    for k in range(-max_k, max_k + 1):
        i0 = max(0, -k)
        i1 = min(n, n - k)
        if i1 - i0 < 8:
            continue
        num = 0.0
        ea = 0.0
        eb = 0.0
        for i in range(i0, i1):
            va = a[i]
            vb = b[i + k]
            num += va * vb
            ea += va * va
            eb += vb * vb
        denom = math.sqrt(ea * eb)
        r_val = (num / denom) if denom > 1e-9 else 0.0
        corrs[k] = r_val
        curve.append({"lagFrames": float(k), "lagMs": round(k * dt_sec * 1000.0, 2), "corr": round(r_val, 4)})
        if r_val > best_r:
            best_r = r_val
            best_k = k

    sub_k = float(best_k)
    if -max_k < best_k < max_k and (best_k - 1) in corrs and (best_k + 1) in corrs:
        ym = corrs[best_k - 1]
        y0 = corrs[best_k]
        yp = corrs[best_k + 1]
        denom = ym - 2.0 * y0 + yp
        if abs(denom) < -1e-6 or abs(denom) > 1e-6:
            # Peak of concave parabola (denom < 0)
            if denom < -1e-6:
                sub_k += clamp(0.5 * (ym - yp) / denom, -0.5, 0.5)

    return {
        "valid": bool(best_r >= 0.18),
        "lagFrames": round(sub_k, 3),
        "lagMs": round(sub_k * dt_sec * 1000.0, 2),
        "integerLagFrames": best_k,
        "peakCorr": round(best_r, 4),
        "dtMs": round(dt_sec * 1000.0, 2),
        "sampleCount": n,
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# Live Minimap <-> 3D Corridor Sync Score (`minimap3dSyncScore in [0, 1]`)
# ---------------------------------------------------------------------------


def compute_minimap_3d_sync_score(
    x_nav: Optional[float],
    corridor_road9: Optional[Sequence[float]] = None,
    corridor_depth9: Optional[Sequence[float]] = None,
    road_center_x: Optional[float] = None,
    arrow_heading_deg: float = 0.0,
    arrow_detected: bool = False,
    min_bin_clearance: float = 0.30,
) -> Dict[str, Any]:
    """
    Computes real-time consistency metric `minimap3dSyncScore in [0, 1]` between
    minimap route direction `x_nav in [-1, 1]` and 3D main-screen drivable corridor.

    Regimes:
      - NO_GPS:                   x_nav is None -> score = None
      - IN_SYNC (>= 0.68):        3D road corridor & minimap agree -> full wNav (0.42)
      - TURN_PRELOAD (0.35..0.68): Upcoming intersection bend on minimap before 3D side opening ->
                                   depth-gate wNav_eff = wNav * (0.25 + 0.75 * corridorFeasibility)
      - DESYNC (< 0.35):          Overpass / multi-level highway / off-road / backward camera swing ->
                                   clamp wNav_eff -> 0.10 so 3D corridorDepth9 * corridorRoad9 dominates!
    """
    if x_nav is None or not math.isfinite(x_nav):
        return {
            "hasGps": False,
            "syncScore": None,
            "regime": "NO_GPS",
            "x3dCorridor": 0.0,
            "headingAgree": None,
            "corridorFeasibility": None,
            "cameraAlignFactor": 1.0,
            "recommendedWNavScale": 0.0,
        }

    xn = clamp(float(x_nav), -1.0, 1.0)
    has_r9 = corridor_road9 is not None and len(corridor_road9) == 9
    has_d9 = corridor_depth9 is not None and len(corridor_depth9) == 9

    r_bins: List[float] = []
    d_bins: List[float] = []
    rcx = clamp(float(road_center_x), -1.0, 1.0) if (road_center_x is not None and math.isfinite(road_center_x)) else 0.0

    for i in range(9):
        xi = CORRIDOR_X[i]
        if has_r9 and math.isfinite(float(corridor_road9[i])):  # type: ignore[index]
            r_bins.append(clamp(float(corridor_road9[i]), 0.0, 1.0))  # type: ignore[index]
        else:
            r_bins.append(0.65 * math.exp(-((xi - rcx) ** 2) / (2.0 * 0.45 * 0.45)))

        if has_d9 and math.isfinite(float(corridor_depth9[i])):  # type: ignore[index]
            d_val = clamp(float(corridor_depth9[i]), 0.0, 1.0)  # type: ignore[index]
            d_bins.append(0.0 if d_val < min_bin_clearance else d_val)
        else:
            d_bins.append(0.75)

    # 3D drivable corridor centroid x_3d
    dr_weights = [d_bins[i] * r_bins[i] for i in range(9)]
    w_tot = sum(dr_weights)
    if w_tot > 1e-5:
        x_3d = sum(CORRIDOR_X[i] * dr_weights[i] for i in range(9)) / w_tot
    else:
        x_3d = rcx

    # 3D corridor feasibility specifically in the minimap-requested direction x_nav
    nav_kernel_w = 0.0
    nav_feas_sum = 0.0
    for i in range(9):
        kw = math.exp(-((CORRIDOR_X[i] - xn) ** 2) / (2.0 * 0.28 * 0.28))
        nav_kernel_w += kw
        nav_feas_sum += kw * dr_weights[i]
    raw_nav_feas = (nav_feas_sum / nav_kernel_w) if nav_kernel_w > 1e-6 else 0.0
    corridor_feas = clamp(raw_nav_feas / 0.42, 0.0, 1.0)

    heading_agree = clamp(1.0 - abs(xn - x_3d) / 1.10, 0.0, 1.0)

    # Camera-to-vehicle alignment factor from minimap white arrow
    cam_align = 1.0
    if arrow_detected:
        abs_a = abs(wrap_deg_180(arrow_heading_deg))
        if abs_a > 30.0:
            cam_align = clamp(math.cos(math.radians(min(90.0, abs_a))), 0.0, 1.0)

    score = clamp(cam_align * (0.55 * heading_agree + 0.45 * corridor_feas), 0.0, 1.0)

    center_open = safe_mean(dr_weights[3:6], 0.0) >= 0.24
    if score >= 0.68:
        regime = "IN_SYNC"
        w_scale = 1.0
    elif score >= 0.35 and abs(xn) >= 0.28 and center_open:
        regime = "TURN_PRELOAD"
        w_scale = round(0.25 + 0.75 * corridor_feas, 3)
    else:
        regime = "DESYNC"
        w_scale = 0.22

    return {
        "hasGps": True,
        "syncScore": round(score, 4),
        "regime": regime,
        "xNav": round(xn, 4),
        "x3dCorridor": round(x_3d, 4),
        "headingAgree": round(heading_agree, 4),
        "corridorFeasibility": round(corridor_feas, 4),
        "cameraAlignFactor": round(cam_align, 4),
        "recommendedWNavScale": w_scale,
    }


# ---------------------------------------------------------------------------
# Intersection Turn Lookahead Lead-Time Analyzer
# ---------------------------------------------------------------------------


def analyze_intersection_lead_events(
    timeline: Sequence[Dict[str, Any]],
    dt_sec: float,
    nav_turn_thresh: float = 0.30,
    side_open_thresh: float = 0.42,
    max_lookahead_sec: float = 6.0,
) -> Dict[str, Any]:
    """
    Finds GPS turn-approach events where minimap GPS steer (`|xNav| >= nav_turn_thresh`)
    bends left/right while lateral 3D road bins (`bins 0..2` for left, `bins 6..8` for right)
    are initially closed (`< side_open_thresh`), then measures how many seconds later
    the 3D lateral road corridor opens (or `gpsNearSteer` reaches turn apex).
    """
    events: List[Dict[str, Any]] = []
    premature_wall_frames = 0
    active_turn_frames = 0
    curvature_leads: List[float] = []

    n = len(timeline)
    max_steps = max(2, int(round(max_lookahead_sec / max(dt_sec, 0.005))))
    cooldown_until = -1

    for i, row in enumerate(timeline):
        if not row.get("inGameplay", True):
            continue
        x_nav = row.get("effectiveNavSteer")
        if x_nav is None or not row.get("gpsDetected"):
            continue
        if abs(row.get("curvatureLead", 0.0)) > 0.01:
            curvature_leads.append(abs(float(row["curvatureLead"])))

        r9 = row.get("corridorRoad9") or row.get("visualRoad9") or [0.5] * 9
        d9 = row.get("corridorDepth9") or [0.75] * 9
        left_open = safe_mean([r9[0] * d9[0], r9[1] * d9[1], r9[2] * d9[2]], 0.0)
        right_open = safe_mean([r9[6] * d9[6], r9[7] * d9[7], r9[8] * d9[8]], 0.0)

        if abs(x_nav) >= nav_turn_thresh:
            active_turn_frames += 1
            target_side = left_open if x_nav < 0 else right_open
            if target_side < side_open_thresh * 0.72:
                premature_wall_frames += 1

        if i < cooldown_until or abs(x_nav) < nav_turn_thresh:
            continue

        turn_dir = -1 if x_nav < 0 else 1
        side_now = left_open if turn_dir < 0 else right_open
        if side_now >= side_open_thresh:
            continue  # 3D intersection is already open at onset

        # Search forward for 3D lateral road opening OR near-bumper GPS apex catch-up
        open_idx: Optional[int] = None
        for j in range(i + 1, min(n, i + max_steps)):
            rj = timeline[j].get("corridorRoad9") or timeline[j].get("visualRoad9") or [0.5] * 9
            dj = timeline[j].get("corridorDepth9") or [0.75] * 9
            side_j = (
                safe_mean([rj[0] * dj[0], rj[1] * dj[1], rj[2] * dj[2]], 0.0)
                if turn_dir < 0
                else safe_mean([rj[6] * dj[6], rj[7] * dj[7], rj[8] * dj[8]], 0.0)
            )
            if side_j >= side_open_thresh:
                open_idx = j
                break

        if open_idx is not None:
            t0 = float(row.get("tSec", i * dt_sec))
            t1 = float(timeline[open_idx].get("tSec", open_idx * dt_sec))
            lead_sec = max(dt_sec, t1 - t0)
            spd_vals = [
                float(timeline[k].get("egoSpeed", 0.0) or 0.0)
                for k in range(i, open_idx + 1)
                if timeline[k].get("egoSpeed") is not None
            ]
            events.append({
                "direction": "left" if turn_dir < 0 else "right",
                "tOnsetSec": round(t0, 3),
                "t3dOpenSec": round(t1, 3),
                "leadTimeSec": round(lead_sec, 3),
                "onsetNavSteer": round(float(x_nav), 3),
                "onsetSideFeasibility": round(side_now, 3),
                "meanEgoSpeed": round(safe_mean(spd_vals, 0.0), 3),
            })
            cooldown_until = open_idx + max(3, int(round(1.0 / max(dt_sec, 0.01))))

    lead_times = [e["leadTimeSec"] for e in events]
    return {
        "eventCount": len(events),
        "meanLeadTimeSec": round(safe_mean(lead_times, 0.0), 3) if events else None,
        "medianLeadTimeSec": round(safe_median(lead_times, 0.0), 3) if events else None,
        "p90LeadTimeSec": round(safe_p90(lead_times, 0.0), 3) if events else None,
        "activeTurnFrames": active_turn_frames,
        "prematureSidewalkWallFrames": premature_wall_frames,
        "prematureWallSteerRiskRatio": round(premature_wall_frames / max(1, active_turn_frames), 4)
        if active_turn_frames > 0
        else 0.0,
        "meanMinimapFarNearCurvatureLead": round(safe_mean(curvature_leads, 0.0), 4),
        "events": events[:25],
    }


# ---------------------------------------------------------------------------
# Video & Telemetry Streaming Pipeline (ffprobe + ffmpeg raw RGB24 pipe)
# ---------------------------------------------------------------------------


def probe_video_stream(mp4_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "format=duration:stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(mp4_path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    info = json.loads(raw)
    st = (info.get("streams") or [{}])[0]
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    nb_frames = int(st.get("nb_frames") or 0)
    w = int(st.get("width") or 1280)
    h = int(st.get("height") or 720)
    real_fps = (nb_frames / dur) if (dur > 0 and nb_frames > 0) else 30.0
    return {
        "width": w,
        "height": h,
        "durationSec": round(dur, 3),
        "nbFrames": nb_frames,
        "realFps": round(real_fps, 2),
        "avgFrameRate": st.get("avg_frame_rate", ""),
    }


def iter_video_rgb24_frames(
    mp4_path: Path,
    out_w: int = 640,
    out_h: int = 360,
    max_frames: Optional[int] = None,
) -> Iterator[bytes]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-vf",
        f"scale={out_w}:{out_h}:flags=fast_bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = out_w * out_h * 3
    count = 0
    try:
        assert proc.stdout is not None
        while True:
            if max_frames is not None and count >= max_frames:
                break
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            count += 1
            yield buf
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except Exception:
            proc.kill()


def load_jsonl_rows(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    return rows


def build_telemetry_index(rows: Sequence[Dict[str, Any]]) -> Tuple[str, List[float]]:
    if not rows:
        return ("empty", [])
    if "tWall" in rows[0]:
        return ("time", [float(r.get("tWall", 0.0)) for r in rows])
    if "tSec" in rows[0]:
        return ("time", [float(r.get("tSec", 0.0)) for r in rows])
    if "ts" in rows[0] and len(rows) >= 2:
        t0 = float(rows[0].get("ts", 0.0))
        return ("time", [float(r.get("ts", t0)) - t0 for r in rows])
    return ("prop", [])


def align_telemetry_row(
    rows: Sequence[Dict[str, Any]],
    index_info: Tuple[str, List[float]],
    t_sec: float,
    frame_idx: int,
    total_frames: int,
) -> Dict[str, Any]:
    """O(log N) binary-search alignment of video frame `t_sec` to nearest telemetry JSONL row."""
    if not rows:
        return {}
    mode, keys = index_info
    if mode == "time" and keys:
        pos = bisect.bisect_left(keys, t_sec)
        if pos <= 0:
            return rows[0]
        if pos >= len(rows):
            return rows[-1]
        if abs(keys[pos] - t_sec) < abs(t_sec - keys[pos - 1]):
            return rows[pos]
        return rows[pos - 1]
    idx = min(len(rows) - 1, int(round(frame_idx * (len(rows) - 1) / max(1, total_frames - 1))))
    return rows[idx]


def analyze_clip_sync(
    mp4_path: Path,
    telemetry_path: Optional[Path] = None,
    status_jsonl_path: Optional[Path] = None,
    proc_w: int = 640,
    proc_h: int = 360,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs full frame-by-frame Minimap <-> 3D Synchronization analysis on one clip."""
    probe = probe_video_stream(mp4_path)
    tel_rows = load_jsonl_rows(telemetry_path)
    status_rows = load_jsonl_rows(status_jsonl_path)
    tel_idx = build_telemetry_index(tel_rows)
    status_idx = build_telemetry_index(status_rows)

    fps = probe["realFps"] if probe["realFps"] > 1.0 else 30.0
    dt_sec = 1.0 / fps
    fov_deg_per_col = 72.0 / 64.0  # ~72 deg horizontal FOV across 64 central columns

    timeline: List[Dict[str, Any]] = []
    prev_feat: Optional[Dict[str, Any]] = None
    duplicate_frames = 0

    omega_3d_series: List[float] = []
    omega_minimap_series: List[float] = []
    ctrl_yaw_series: List[float] = []

    color_counts = {"purple": 0, "cyan": 0, "yellow": 0, "none": 0}
    cyan_fp_on_non_gameplay = 0
    baseline_cyan_fp_on_non_gameplay = 0
    non_gameplay_frames = 0
    gameplay_frames = 0

    sync_scores: List[float] = []
    regime_counts = {"IN_SYNC": 0, "TURN_PRELOAD": 0, "DESYNC": 0, "NO_GPS": 0}
    arrow_headings: List[float] = []
    nav_aux_vs_cv_diffs: List[float] = []

    est_total = probe["nbFrames"] if probe["nbFrames"] > 0 else 600
    for fi, rgb in enumerate(iter_video_rgb24_frames(mp4_path, out_w=proc_w, out_h=proc_h, max_frames=max_frames)):
        t_sec = fi * dt_sec
        feat = extract_frame_sync_features(rgb, proc_w, proc_h, stride=1 if proc_w <= 360 else 2)

        t_row = align_telemetry_row(tel_rows, tel_idx, t_sec, fi, est_total)
        s_row = align_telemetry_row(status_rows, status_idx, t_sec, fi, est_total)

        raw_s1 = s_row.get("s1State") or t_row.get("s1State")
        if raw_s1:
            s1_state = str(raw_s1)
            in_gameplay = s1_state in ("in_vehicle", "on_foot", "in_combat", "gameplay")
        else:
            s1_state = "gameplay" if feat["minimapVisible"] else "menu"
            in_gameplay = feat["minimapVisible"]
        if in_gameplay:
            gameplay_frames += 1
        else:
            non_gameplay_frames += 1
            if feat["gpsColor"] == "cyan":
                cyan_fp_on_non_gameplay += 1
            if feat["cyanBaselineCount"] >= max(5, int(feat["sampledPixels"] * 0.0025)):
                baseline_cyan_fp_on_non_gameplay += 1

        if in_gameplay:
            color_counts[feat["gpsColor"]] = color_counts.get(feat["gpsColor"], 0) + 1
            if feat["arrowDetected"]:
                arrow_headings.append(abs(feat["arrowHeadingDeg"]))

        # Frame-to-frame optical 3D yaw velocity & minimap rotation velocity
        omega_3d = 0.0
        omega_mini = 0.0
        is_dup = False
        if prev_feat is not None:
            h_diff = sum(
                abs(feat["horizonStrip64"][k] - prev_feat["horizonStrip64"][k]) for k in range(64)
            ) / 64.0
            if h_diff < 0.20:
                is_dup = True
                duplicate_frames += 1
            shift_cols = estimate_1d_shift_subpixel(prev_feat["horizonStrip64"], feat["horizonStrip64"], max_shift=7)
            omega_3d = (shift_cols * fov_deg_per_col) / dt_sec
            rot_deg = estimate_circular_ring_shift_deg(prev_feat["polarRing72"], feat["polarRing72"], max_steps=6)
            omega_ring = rot_deg / dt_sec
            if (
                feat["gpsDetected"]
                and prev_feat["gpsDetected"]
                and feat["gpsColor"] == prev_feat["gpsColor"]
            ):
                d_gps = -wrap_deg_180(feat["gpsHeadingDeg"] - prev_feat["gpsHeadingDeg"])
                if abs(d_gps) <= 26.0:
                    omega_mini = 0.65 * (d_gps / dt_sec) + 0.35 * omega_ring
                else:
                    omega_mini = omega_ring
            else:
                omega_mini = omega_ring
        prev_feat = feat

        # Commanded DualSense steering + camera yaw input
        app_act = t_row.get("appliedAction") or {}
        cmd_lx = float(s_row.get("cmdLx") or app_act.get("lx") or s_row.get("fsmLx") or 0.0)
        cmd_rx = float(s_row.get("cmdRx") or app_act.get("rx") or s_row.get("fsmRx") or 0.0)
        cmd_r2 = float(s_row.get("cmdR2") or app_act.get("r2") or s_row.get("fsmR2") or 0.0)
        ego_spd = s_row.get("egoSpeed")
        if ego_spd is None:
            ego_spd = t_row.get("egoSpeed")

        ctrl_yaw = cmd_lx * (0.35 + 0.65 * min(1.0, cmd_r2 + 0.25)) + 0.85 * cmd_rx

        if in_gameplay and not is_dup:
            omega_3d_series.append(omega_3d)
            omega_minimap_series.append(omega_mini)
            ctrl_yaw_series.append(ctrl_yaw)

        # Effective nav steer (CV dual-color purple/cyan/yellow vs neural navSteerAux)
        corridor_road9 = s_row.get("corridorRoad9")
        corridor_depth9 = s_row.get("corridorDepth9")
        if corridor_depth9 is None and isinstance(t_row.get("upperHoodLCR"), list) and len(t_row["upperHoodLCR"]) == 3:
            u_l, u_c, u_r = [float(x) for x in t_row["upperHoodLCR"]]
            corridor_depth9 = [
                clamp(u_l * (1.0 - (x + 0.88) / 0.88) + u_c * ((x + 0.88) / 0.88), 0.0, 1.0)
                if x <= 0.0
                else clamp(u_c * (1.0 - x / 0.88) + u_r * (x / 0.88), 0.0, 1.0)
                for x in CORRIDOR_X
            ]
        road_cx = s_row.get("roadCenterX")
        nav_aux = s_row.get("navSteerAux")
        if feat["gpsDetected"] and nav_aux is not None and math.isfinite(float(nav_aux)):
            nav_aux_vs_cv_diffs.append(abs(float(nav_aux) - feat["correctedNavSteer"]))

        eff_nav: Optional[float] = None
        if feat["gpsDetected"] and feat["gpsConf"] >= 0.20:
            eff_nav = feat["correctedNavSteer"]
        elif bool(s_row.get("gpsDetected")) and nav_aux is not None:
            eff_nav = clamp(float(nav_aux), -1.0, 1.0)

        sync_res = compute_minimap_3d_sync_score(
            x_nav=eff_nav if in_gameplay else None,
            corridor_road9=corridor_road9 if corridor_road9 is not None else feat["visualRoad9"],
            corridor_depth9=corridor_depth9,
            road_center_x=road_cx,
            arrow_heading_deg=feat["arrowHeadingDeg"],
            arrow_detected=feat["arrowDetected"],
        )
        if in_gameplay:
            reg = sync_res["regime"]
            regime_counts[reg] = regime_counts.get(reg, 0) + 1
            if sync_res["syncScore"] is not None:
                sync_scores.append(float(sync_res["syncScore"]))

        timeline.append({
            "frameIdx": fi,
            "tSec": round(t_sec, 4),
            "inGameplay": in_gameplay,
            "s1State": s1_state,
            "gpsDetected": feat["gpsDetected"],
            "gpsColor": feat["gpsColor"],
            "gpsConf": feat["gpsConf"],
            "effectiveNavSteer": eff_nav,
            "cameraNavSteer": feat["cameraNavSteer"],
            "gpsNearSteer": feat["gpsNearSteer"],
            "gpsFarSteer": feat["gpsFarSteer"],
            "curvatureLead": feat["curvatureLead"],
            "arrowDetected": feat["arrowDetected"],
            "arrowHeadingDeg": feat["arrowHeadingDeg"],
            "roadRibbonDeg": feat["roadRibbonDeg"],
            "omega3dDegPerSec": round(omega_3d, 2),
            "omegaMinimapDegPerSec": round(omega_mini, 2),
            "ctrlYaw": round(ctrl_yaw, 4),
            "corridorRoad9": corridor_road9,
            "corridorDepth9": corridor_depth9,
            "visualRoad9": feat["visualRoad9"],
            "egoSpeed": ego_spd,
            "syncScore": sync_res["syncScore"],
            "syncRegime": sync_res["regime"],
        })

    n_frames = len(timeline)
    unique_fps = round(((n_frames - duplicate_frames) / max(0.01, n_frames * dt_sec)), 2) if n_frames > 0 else 0.0

    # Light 3-tap box smoothing before cross-correlation to suppress pixel quantization jitter
    def smooth3(arr: Sequence[float]) -> List[float]:
        if len(arr) < 3:
            return list(arr)
        out = [arr[0]]
        for i in range(1, len(arr) - 1):
            out.append(0.25 * arr[i - 1] + 0.50 * arr[i] + 0.25 * arr[i + 1])
        out.append(arr[-1])
        return out

    s_om3d = smooth3(omega_3d_series)
    s_ommini = smooth3(omega_minimap_series)
    s_ctrl = smooth3(ctrl_yaw_series)

    lag_3d_to_minimap = cross_correlate_lag_ms(s_om3d, s_ommini, dt_sec=dt_sec, max_lag_sec=0.40)
    lag_ctrl_to_3d = cross_correlate_lag_ms(s_ctrl, s_om3d, dt_sec=dt_sec, max_lag_sec=0.50)
    lag_ctrl_to_minimap = cross_correlate_lag_ms(s_ctrl, s_ommini, dt_sec=dt_sec, max_lag_sec=0.50)

    lead_stats = analyze_intersection_lead_events(timeline, dt_sec=dt_sec)

    clip_label = (
        f"{mp4_path.parent.name}/{mp4_path.name}"
        if mp4_path.name == "clip.mp4"
        else mp4_path.name
    )
    return {
        "clipPath": str(mp4_path),
        "clipName": clip_label,
        "telemetryPath": str(telemetry_path) if telemetry_path else None,
        "statusJsonlPath": str(status_jsonl_path) if status_jsonl_path else None,
        "streamProbe": probe,
        "decodedFrames": n_frames,
        "duplicateFrames": duplicate_frames,
        "effectiveUniqueFps": unique_fps,
        "gameplayFrames": gameplay_frames,
        "nonGameplayFrames": non_gameplay_frames,
        "routeColorDetection": {
            "gameplayColorFrameCounts": color_counts,
            "purpleRatio": round(color_counts["purple"] / max(1, gameplay_frames), 4),
            "cyanRatio": round(color_counts["cyan"] / max(1, gameplay_frames), 4),
            "yellowRatio": round(color_counts["yellow"] / max(1, gameplay_frames), 4),
            "anyGpsRatio": round(
                (color_counts["purple"] + color_counts["cyan"] + color_counts["yellow"]) / max(1, gameplay_frames),
                4,
            ),
            "calibratedCyanNonGameplayFPFrames": cyan_fp_on_non_gameplay,
            "baselineCyanNonGameplayFPFrames": baseline_cyan_fp_on_non_gameplay,
            "meanAbsArrowHeadingDeg": round(safe_mean(arrow_headings, 0.0), 2),
            "p90AbsArrowHeadingDeg": round(safe_p90(arrow_headings, 0.0), 2),
            "meanAbsNeuralNavAuxVsCvSteerDiff": round(safe_mean(nav_aux_vs_cv_diffs, 0.0), 4)
            if nav_aux_vs_cv_diffs
            else None,
        },
        "temporalPhaseLag": {
            "view3dToMinimap": lag_3d_to_minimap,
            "controllerTo3dView": lag_ctrl_to_3d,
            "controllerToMinimap": lag_ctrl_to_minimap,
        },
        "intersectionLeadTime": lead_stats,
        "liveSyncScoreSummary": {
            "meanSyncScore": round(safe_mean(sync_scores, 0.0), 4) if sync_scores else None,
            "medianSyncScore": round(safe_median(sync_scores, 0.0), 4) if sync_scores else None,
            "p10SyncScore": round(sorted(sync_scores)[max(0, len(sync_scores) // 10)], 4) if sync_scores else None,
            "regimeFrameCounts": regime_counts,
        },
    }


def analyze_debug_windows(debug_windows_root: Path) -> Dict[str, Any]:
    """Analyzes 30s sliding debug_windows telemetry_window.jsonl for neural GPS vs state stats."""
    win_dirs = sorted(debug_windows_root.glob("*_window30s"))
    summaries: List[Dict[str, Any]] = []
    total_rows = 0
    in_veh_rows = 0
    gps_true_in_veh = 0
    ego_speed_parked_samples: List[float] = []

    for wd in win_dirs:
        jf = wd / "telemetry_window.jsonl"
        rows = load_jsonl_rows(jf)
        if not rows:
            continue
        total_rows += len(rows)
        v_cnt = 0
        g_cnt = 0
        for r in rows:
            if r.get("s1State") == "in_vehicle":
                v_cnt += 1
                in_veh_rows += 1
                if r.get("gpsDetected"):
                    g_cnt += 1
                    gps_true_in_veh += 1
            act = r.get("actCont") or {}
            if float(r.get("motionEma") or 0.0) < 0.30 and float(act.get("r2") or 0.0) < 0.05:
                if r.get("egoSpeed") is not None:
                    ego_speed_parked_samples.append(float(r["egoSpeed"]))
        summaries.append({
            "window": wd.name,
            "rows": len(rows),
            "inVehicleRows": v_cnt,
            "neuralGpsTrueInVehicle": g_cnt,
        })

    return {
        "windowCount": len(summaries),
        "totalTelemetryRows": total_rows,
        "inVehicleRows": in_veh_rows,
        "neuralHasGpsAuxTrueInVehicleRows": gps_true_in_veh,
        "neuralHasGpsAuxRecallOnRecentRuns": round(gps_true_in_veh / max(1, in_veh_rows), 4),
        "parkedEgoSpeedZeroPointOffsetMedian": round(safe_median(ego_speed_parked_samples, 0.0), 4)
        if ego_speed_parked_samples
        else None,
        "windows": summaries[-10:],
    }


# ---------------------------------------------------------------------------
# Unit & Synthetic Self-Test Suite (`--self-test`)
# ---------------------------------------------------------------------------


def _make_synthetic_frame(
    w: int = 320,
    h: int = 180,
    route_color: str = "cyan",
    route_turn_deg: float = -35.0,
    arrow_deg: float = 0.0,
    horizon_offset_px: float = 0.0,
    ring_rot_deg: float = 0.0,
) -> bytes:
    """Builds a synthetic 3D + bottom-left GTA VI minimap RGB24 frame in pure stdlib."""
    buf = bytearray(w * h * 3)

    # 1. Paint textured 3D horizon (y in 0..0.48h) and gray asphalt road (y in 0.48h..h)
    for y in range(h):
        r_off = y * w * 3
        if y < int(h * 0.48):
            for x in range(w):
                val = int(110 + 55 * math.sin((x + horizon_offset_px) * 0.14) + 25 * math.cos((x + horizon_offset_px) * 0.05))
                val = max(20, min(235, val))
                buf[r_off + x * 3] = val
                buf[r_off + x * 3 + 1] = val
                buf[r_off + x * 3 + 2] = min(255, val + 10)
        else:
            for x in range(w):
                buf[r_off + x * 3] = 96
                buf[r_off + x * 3 + 1] = 98
                buf[r_off + x * 3 + 2] = 102

    # 2. Paint slate-blue minimap card x in [0.017..0.235], y in [0.755..0.974]
    mx0, mx1 = int(w * 0.017), int(w * 0.235)
    my0, my1 = int(h * 0.755), int(h * 0.974)
    dcx, dcy = w * 0.125, h * 0.919
    for y in range(my0, my1):
        r_off = y * w * 3
        for x in range(mx0, mx1):
            ang = math.degrees(math.atan2(y - dcy, x - dcx)) + ring_rot_deg
            mod = int(18 * math.sin(math.radians(ang * 3.0)))
            buf[r_off + x * 3] = max(60, min(170, 102 + mod))
            buf[r_off + x * 3 + 1] = max(80, min(195, 128 + mod))
            buf[r_off + x * 3 + 2] = max(125, min(235, 176 + mod))

    # 3. Paint GPS ribbon from player disc outward at route_turn_deg
    if route_color in ("cyan", "purple", "yellow"):
        rad_t = math.radians(route_turn_deg)
        ux, uy = math.sin(rad_t), -math.cos(rad_t)
        rgb_c = (
            (55, 238, 212)
            if route_color == "cyan"
            else ((215, 72, 205) if route_color == "purple" else (235, 205, 55))
        )
        for step_r in range(6, int((my1 - my0) * 0.75)):
            gx = int(round(dcx + ux * step_r))
            gy = int(round(dcy + uy * step_r))
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    px, py = gx + ox, gy + oy
                    if mx0 + 2 <= px < mx1 - 2 and my0 + 2 <= py < my1 - 2:
                        idx = (py * w + px) * 3
                        buf[idx], buf[idx + 1], buf[idx + 2] = rgb_c

    # 4. Paint dark player arrow disc + white heading triangle at (0.125, 0.919)
    r_max = max(4.0, h * 0.0155)
    rad_a = math.radians(arrow_deg)
    aux, auy = math.sin(rad_a), -math.cos(rad_a)
    avx, avy = -auy, aux
    ri = int(round(r_max * 1.25)) + 1
    for dy in range(-ri, ri + 1):
        for dx in range(-ri, ri + 1):
            px, py = int(round(dcx)) + dx, int(round(dcy)) + dy
            if 0 <= px < w and 0 <= py < h:
                rr = math.sqrt(dx * dx + dy * dy)
                if rr <= r_max * 1.1:
                    sx, sy = dx / r_max, dy / r_max
                    du = sx * aux + sy * auy
                    dv = abs(sx * avx + sy * avy)
                    in_outer = (-0.34 <= du <= 0.56) and (dv <= 0.50 * (0.58 - du) / 0.92)
                    in_notch = du < -0.10 - 0.70 * dv
                    in_tri = in_outer and not in_notch
                    idx = (py * w + px) * 3
                    if in_tri:
                        buf[idx] = buf[idx + 1] = buf[idx + 2] = 242
                    else:
                        buf[idx] = buf[idx + 1] = buf[idx + 2] = 24

    return bytes(buf)


class MinimapSyncSelfTests(unittest.TestCase):
    def test_dual_color_rgb_predicates_and_zero_slate_fp(self) -> None:
        # True GTA VI cyan player waypoint samples
        self.assertTrue(is_cyan_gps_calibrated(50, 255, 205))
        self.assertTrue(is_cyan_gps_calibrated(65, 231, 209))
        self.assertTrue(is_cyan_gps_calibrated(92, 238, 223))
        # Slate-blue minimap road / city block / ocean water must NOT trigger calibrated cyan!
        self.assertFalse(is_cyan_gps_calibrated(146, 165, 204))  # slate road
        self.assertFalse(is_cyan_gps_calibrated(99, 125, 173))   # slate block
        self.assertFalse(is_cyan_gps_calibrated(69, 160, 189))   # pause-map ocean
        # Purple mission GPS
        self.assertTrue(is_purple_mission_gps(215, 72, 205))
        self.assertFalse(is_purple_mission_gps(50, 255, 205))

    def test_synthetic_frame_cyan_and_purple_extraction(self) -> None:
        f_cyan = _make_synthetic_frame(640, 360, route_color="cyan", route_turn_deg=-32.0, arrow_deg=0.0)
        res_c = extract_frame_sync_features(f_cyan, 640, 360, stride=1)
        self.assertTrue(res_c["gpsDetected"])
        self.assertEqual(res_c["gpsColor"], "cyan")
        self.assertLess(res_c["correctedNavSteer"], -0.35)

        f_purple = _make_synthetic_frame(640, 360, route_color="purple", route_turn_deg=38.0, arrow_deg=90.0)
        res_p = extract_frame_sync_features(f_purple, 640, 360, stride=1)
        self.assertTrue(res_p["gpsDetected"])
        self.assertEqual(res_p["gpsColor"], "purple")
        self.assertTrue(res_p["arrowDetected"])
        self.assertAlmostEqual(res_p["arrowHeadingDeg"], 90.0, delta=15.0)
        # Route at +38 deg, arrow at +90 deg -> corrected turn is -52 deg (left relative to vehicle nose!)
        self.assertLess(res_p["correctedNavSteer"], -0.50)

        f_none = _make_synthetic_frame(640, 360, route_color="none", arrow_deg=0.0)
        res_n = extract_frame_sync_features(f_none, 640, 360, stride=1)
        self.assertFalse(res_n["gpsDetected"])
        self.assertEqual(res_n["gpsColor"], "none")

    def test_cross_correlation_known_phase_lag(self) -> None:
        # 60 Hz signal where target lags ref by exactly +3.0 frames (+50.0 ms)
        dt = 1.0 / 60.0
        ref = [math.sin(2.0 * math.pi * 0.9 * (i * dt)) for i in range(180)]
        target = [math.sin(2.0 * math.pi * 0.9 * ((i - 3) * dt)) for i in range(180)]
        cc = cross_correlate_lag_ms(ref, target, dt_sec=dt, max_lag_sec=0.35)
        self.assertTrue(cc["valid"])
        self.assertAlmostEqual(cc["lagFrames"], 3.0, delta=0.25)
        self.assertAlmostEqual(cc["lagMs"], 50.0, delta=4.5)
        self.assertGreater(cc["peakCorr"], 0.95)

    def test_intersection_lead_time_and_sync_score_regimes(self) -> None:
        # Straight corridor open in center (bins 3..5), walls on left (bins 0..2), GPS turns left at t=1.0s,
        # 3D left road opens at t=2.5s -> expected leadTimeSec == 1.50s!
        dt = 0.05
        tl: List[Dict[str, Any]] = []
        for i in range(90):
            t = i * dt
            x_nav = -0.65 if t >= 1.0 else 0.0
            left_r = 0.80 if t >= 2.5 else 0.08
            r9 = [left_r, left_r, left_r, 0.82, 0.88, 0.80, 0.10, 0.10, 0.10]
            d9 = [0.80 if t >= 2.5 else 0.25, 0.80 if t >= 2.5 else 0.28, 0.78, 0.85, 0.88, 0.85, 0.35, 0.30, 0.28]
            tl.append({
                "frameIdx": i,
                "tSec": t,
                "inGameplay": True,
                "gpsDetected": True,
                "effectiveNavSteer": x_nav,
                "curvatureLead": -0.45 if 1.0 <= t < 2.5 else 0.0,
                "corridorRoad9": r9,
                "corridorDepth9": d9,
                "egoSpeed": 0.42,
            })
        lead = analyze_intersection_lead_events(tl, dt_sec=dt)
        self.assertEqual(lead["eventCount"], 1)
        self.assertAlmostEqual(lead["meanLeadTimeSec"], 1.50, delta=0.06)
        self.assertGreater(lead["prematureWallSteerRiskRatio"], 0.30)

        # Verify sync score regimes: IN_SYNC vs TURN_PRELOAD vs DESYNC
        s_sync = compute_minimap_3d_sync_score(
            x_nav=0.05,
            corridor_road9=[0.1, 0.2, 0.5, 0.85, 0.92, 0.85, 0.5, 0.2, 0.1],
            corridor_depth9=[0.6, 0.7, 0.8, 0.88, 0.90, 0.88, 0.8, 0.7, 0.6],
        )
        self.assertEqual(s_sync["regime"], "IN_SYNC")
        self.assertGreaterEqual(s_sync["syncScore"], 0.68)

        s_preload = compute_minimap_3d_sync_score(
            x_nav=-0.65,
            corridor_road9=[0.18, 0.22, 0.35, 0.82, 0.90, 0.78, 0.15, 0.10, 0.10],
            corridor_depth9=[0.42, 0.48, 0.65, 0.85, 0.88, 0.84, 0.40, 0.35, 0.30],
        )
        self.assertEqual(s_preload["regime"], "TURN_PRELOAD")

        s_desync = compute_minimap_3d_sync_score(
            x_nav=0.88,
            corridor_road9=[0.85, 0.88, 0.82, 0.20, 0.12, 0.05, 0.02, 0.01, 0.00],
            corridor_depth9=[0.85, 0.85, 0.80, 0.40, 0.32, 0.20, 0.15, 0.12, 0.10],
        )
        self.assertEqual(s_desync["regime"], "DESYNC")
        self.assertLess(s_desync["syncScore"], 0.35)

    def test_end_to_end_ffmpeg_mp4_pipe(self) -> None:
        # Synthesize a tiny 24-frame MP4 via ffmpeg rawvideo input and verify full pipeline
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "synth_60fps.mp4"
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "60",
                "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
                str(mp4),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            for i in range(24):
                shift = 4.0 * math.sin(i * 0.3)
                proc.stdin.write(_make_synthetic_frame(w, h, "cyan", -25.0, 0.0, shift, shift * 2.0))
            proc.stdin.close()
            proc.wait(timeout=10.0)
            self.assertTrue(mp4.exists())

            out = analyze_clip_sync(mp4, proc_w=320, proc_h=180)
            self.assertEqual(out["decodedFrames"], 24)
            self.assertGreater(out["routeColorDetection"]["cyanRatio"], 0.80)


def run_self_test() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MinimapSyncSelfTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("SELF-TEST PASS")
        return 0
    return 1


# ---------------------------------------------------------------------------
# CLI Batch Runner for Study Corpus
# ---------------------------------------------------------------------------


def discover_default_corpus(audit_root: Path) -> List[Tuple[Path, Optional[Path], Optional[Path]]]:
    """Finds 60 FPS sync calibration clips + key GPS driving clips (Cyan & Purple)."""
    corpus: List[Tuple[Path, Optional[Path], Optional[Path]]] = []

    # 1. Dedicated 60 FPS sync calibration clips in minimap_sync/
    sync_dir = audit_root / "minimap_sync"
    for mp4 in sorted(sync_dir.glob("*_minimap_3d_sync_cal_60fps.mp4")):
        stem = mp4.stem
        st_j = sync_dir / f"{stem}_status.jsonl"
        nt_j = sync_dir / f"{stem}_native_telemetry.jsonl"
        corpus.append((mp4, nt_j if nt_j.exists() else None, st_j if st_j.exists() else None))

    # 2. Representative native clips (60 FPS Round 4 + 30 FPS Cyan GPS & city drive)
    patterns = [
        "clips_native/*r5_full_pipeline*/clip.mp4",
        "clips_native/*r4_proof*_60fps*/clip.mp4",
        "clips_native/*trial34_10hz_gps_drive*/clip.mp4",
        "clips_native/*trial35_maroon_baller_gps_drive*/clip.mp4",
        "clips_native/*trial36_maroon_baller_ignited_gps_drive*/clip.mp4",
        "clips_native/*trial37_silver_sedan_10hz_gps_drive*/clip.mp4",
        "clips_native/*v33_testA_part1_city_drive*/clip.mp4",
        "clips_native/*proof1_of_3_proof1_of_3_paynspray*/clip.mp4",
    ]
    seen: set[str] = {str(c[0]) for c in corpus}
    for pat in patterns:
        for mp4 in sorted(audit_root.glob(pat)):
            if str(mp4) in seen:
                continue
            seen.add(str(mp4))
            tel = mp4.parent / "telemetry.jsonl"
            corpus.append((mp4, tel if tel.exists() else None, None))

    return corpus


def aggregate_study_metrics(
    clip_results: Sequence[Dict[str, Any]],
    debug_win_summary: Dict[str, Any],
) -> Dict[str, Any]:
    valid_3d_mini_lags = [
        c["temporalPhaseLag"]["view3dToMinimap"]["lagMs"]
        for c in clip_results
        if c["temporalPhaseLag"]["view3dToMinimap"].get("valid")
        and c["streamProbe"].get("realFps", 0.0) >= 28.0
    ]
    valid_ctrl_3d_lags = [
        c["temporalPhaseLag"]["controllerTo3dView"]["lagMs"]
        for c in clip_results
        if c["temporalPhaseLag"]["controllerTo3dView"].get("valid")
        and c["streamProbe"].get("realFps", 0.0) >= 28.0
    ]
    valid_ctrl_mini_lags = [
        c["temporalPhaseLag"]["controllerToMinimap"]["lagMs"]
        for c in clip_results
        if c["temporalPhaseLag"]["controllerToMinimap"].get("valid")
        and c["streamProbe"].get("realFps", 0.0) >= 28.0
    ]

    all_lead_events: List[Dict[str, Any]] = []
    prem_frames = 0
    turn_frames = 0
    total_gameplay = 0
    total_non_gameplay = 0
    cal_cyan_fp = 0
    base_cyan_fp = 0

    for c in clip_results:
        ilt = c["intersectionLeadTime"]
        for ev in ilt.get("events", []):
            ev_copy = dict(ev)
            ev_copy["clip"] = c["clipName"]
            all_lead_events.append(ev_copy)
        prem_frames += int(ilt.get("prematureSidewalkWallFrames") or 0)
        turn_frames += int(ilt.get("activeTurnFrames") or 0)
        total_gameplay += int(c.get("gameplayFrames") or 0)
        total_non_gameplay += int(c.get("nonGameplayFrames") or 0)
        rcd = c["routeColorDetection"]
        cal_cyan_fp += int(rcd.get("calibratedCyanNonGameplayFPFrames") or 0)
        base_cyan_fp += int(rcd.get("baselineCyanNonGameplayFPFrames") or 0)

    lead_secs = [float(e["leadTimeSec"]) for e in all_lead_events]

    return {
        "generatedAtUTC": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip(),
        "clipCount": len(clip_results),
        "totalGameplayFramesAnalyzed": total_gameplay,
        "totalNonGameplayFramesAnalyzed": total_non_gameplay,
        "summaryMetrics": {
            "dualColorRouteCalibration": {
                "purpleMissionPredicateSwift": "r > 130 && b > 140 && Double(g) < Double(min(r, b)) * 0.72 && (r - g) > 45 && (b - g) > 55",
                "cyanPlayerWaypointPredicateBaseline": "b > 150 && g > 140 && (g - r) > 45 && (b - r) > 55",
                "cyanPlayerWaypointPredicateCalibratedSwift": "g > 170 && b > 150 && (g - r) > 55 && (b - r) > 55 && (b - g) < 42",
                "cyanMaxRibbonAreaFracGuard": 0.14,
                "recommendedInnerMinimapROI": {"x0": 0.022, "x1": 0.228, "y0": 0.758, "y1": 0.958},
                "playerArrowNormCenter": {"cx": 0.125, "cy": 0.919},
                "calibratedCyanNonGameplayFPRate": round(cal_cyan_fp / max(1, total_non_gameplay), 5),
                "baselineCyanNonGameplayFPRate": round(base_cyan_fp / max(1, total_non_gameplay), 5),
            },
            "temporalPhaseLagMs": {
                "view3dToMinimapMedianMs": round(safe_median(valid_3d_mini_lags, 0.0), 2)
                if valid_3d_mini_lags
                else 0.0,
                "view3dToMinimapMeanMs": round(safe_mean(valid_3d_mini_lags, 0.0), 2)
                if valid_3d_mini_lags
                else 0.0,
                "controllerTo3dViewMedianMs": round(safe_median(valid_ctrl_3d_lags, 0.0), 2)
                if valid_ctrl_3d_lags
                else None,
                "controllerToMinimapMedianMs": round(safe_median(valid_ctrl_mini_lags, 0.0), 2)
                if valid_ctrl_mini_lags
                else None,
                "qualifiedHighFpsClipCount": len(valid_3d_mini_lags),
            },
            "intersectionLookaheadLeadTime": {
                "totalDetectedTurnEvents": len(all_lead_events),
                "meanLeadTimeSec": round(safe_mean(lead_secs, 0.0), 3) if lead_secs else None,
                "medianLeadTimeSec": round(safe_median(lead_secs, 0.0), 3) if lead_secs else None,
                "p90LeadTimeSec": round(safe_p90(lead_secs, 0.0), 3) if lead_secs else None,
                "prematureSidewalkWallSteerRiskRatio": round(prem_frames / max(1, turn_frames), 4)
                if turn_frames > 0
                else 0.0,
                "events": all_lead_events[:30],
            },
            "recommendedCorridorFusionCalibration": {
                "baseWNav": 0.42,
                "baseWRoad": 0.50,
                "baseWCenter": 0.14,
                "minBinClearance": 0.30,
                "minimapGpsConfThreshold": 0.25,
                "turnPreloadSyncRange": [0.35, 0.68],
                "turnPreloadWNavFormula": "wNav_eff = wNav * (0.25 + 0.75 * corridorFeasibilityAtXNav)",
                "desyncThreshold": 0.35,
                "desyncSustainSec": 1.0,
                "desyncClampedWNav": 0.10,
                "cameraSwingArrowDegGate": 45.0,
            },
        },
        "debugWindows30sAudit": debug_win_summary,
        "clips": list(clip_results),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Minimap <-> 3D Main-View Synchronization Study")
    parser.add_argument("--self-test", action="store_true", help="Run stdlib unit & synthetic MP4 self-tests")
    parser.add_argument(
        "--audit-root",
        type=Path,
        default=Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit"),
        help="Path to v3_live_audit directory",
    )
    parser.add_argument("--clip", type=Path, default=None, help="Analyze a single MP4 clip")
    parser.add_argument("--telemetry", type=Path, default=None, help="Optional paired telemetry JSONL")
    parser.add_argument("--status-jsonl", type=Path, default=None, help="Optional high-rate /api/v3/status JSONL")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/minimap_sync/minimap_sync_metrics.json"
        ),
        help="Output JSON metrics path",
    )
    parser.add_argument("--max-frames", type=int, default=1800, help="Max frames per clip (default 1800)")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.clip is not None:
        res = analyze_clip_sync(
            args.clip,
            telemetry_path=args.telemetry,
            status_jsonl_path=args.status_jsonl,
            max_frames=args.max_frames,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    corpus = discover_default_corpus(args.audit_root)
    clip_results: List[Dict[str, Any]] = []
    for mp4, tel, st_j in corpus:
        print(f"[STUDY] Analyzing {mp4.parent.name}/{mp4.name} ...", flush=True)
        clip_results.append(
            analyze_clip_sync(mp4, telemetry_path=tel, status_jsonl_path=st_j, max_frames=args.max_frames)
        )

    dw_summary = analyze_debug_windows(args.audit_root / "debug_windows")
    report_obj = aggregate_study_metrics(clip_results, dw_summary)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[STUDY] Saved metrics -> {args.out} ({len(clip_results)} clips)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
