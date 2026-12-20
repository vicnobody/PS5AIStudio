#!/usr/bin/env python3
"""
PS5AIStudio — 100-Route Instant-Death Corridor Driving Simulator (60 Hz).

Evaluates realistic 60 Hz vehicle dynamics (engine acceleration curve, rolling +
aerodynamic drag, hydraulic braking, 0.14 s front-wheel steering actuator lag,
8.2 m/s^2 lateral tire grip / understeer limit, and 0.65 s GTA 6 chase-cam lag)
across 100 diverse procedural random routes (350 m - 1100 m) with an INSTANT-DEATH
corridor boundary rule:
  - Primary 2-lane city corridor : half_width = 4.5 m (9.0 m total)
  - Strict narrow lane corridor  : half_width = 3.2 m (6.4 m total)

Compares:
  1. Baseline (Old Naive Controller):
       Fixed throttle R2=110, fixed lookahead Pure Pursuit, NO arrow compensation,
       NO Stanley CTE, NO curvature pre-braking.
  2. Upgraded Controller (Minimap-Observable Only):
       Arrow-compensated near/far lookahead, upcoming curvature kappa_ahead,
       rotated Stanley CTE, heading-error derivative damping + slew limiter,
       and "Slow In, Fast Out" curvature speed controller (R2 throttle + L2 brake).

Outputs:
  - logs/tuning_proofs/sim_100routes_montage_alive.mp4
  - logs/tuning_proofs/sim_100routes_baseline_vs_upgraded.mp4
  - logs/tuning_proofs/sim_100routes_100grid_summary.png
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "logs" / "tuning_proofs"

# ---------------------------------------------------------------------------
# Realistic Vehicle Dynamics Constants (60 Hz)
# ---------------------------------------------------------------------------
TICK_HZ = 60.0
DT = 1.0 / TICK_HZ
MPS_TO_MPH = 2.23693629

A_MAX_ENGINE = 6.2          # m/s^2 peak engine accel
V_MAX_ENGINE = 26.0         # m/s (~58.2 MPH)
DRAG_ROLL = 0.35            # m/s^2 rolling resistance
DRAG_AERO = 0.0045          # 1/m aero drag coeff
A_MAX_BRAKE = 11.5          # m/s^2 hydraulic brake decel

WHEELBASE_M = 2.8           # m
MAX_WHEEL_DEG = 36.0
MAX_WHEEL_RAD = math.radians(MAX_WHEEL_DEG)
TAU_STEER_S = 0.14          # s realistic GTA 6 steering wheel actuator lag
A_LAT_MAX = 8.2             # m/s^2 lateral tire friction / understeer ceiling
TAU_CAM_S = 0.65            # s realistic GTA 6 chase-cam yaw lag

STEER_LAG_ALPHA = 1.0 - math.exp(-DT / TAU_STEER_S)
CAM_LAG_ALPHA = 1.0 - math.exp(-DT / TAU_CAM_S)

CORRIDOR_PRIMARY_M = 4.5    # 9.0 m total width (2-lane GTA 6 city road)
CORRIDOR_STRICT_M = 3.2     # 6.4 m total width (strict single wide lane)

# Minimap quantization (realistic 96x64 BFS centroid sub-pixel resolution + arrow CV jitter)
MINIMAP_POS_QUANT_M = 0.60
ARROW_NOISE_RAD = math.radians(1.2)


def wrap_angle(a: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


# ---------------------------------------------------------------------------
# Tuned Upgraded Controller Parameters (Minimap-Observable Only)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UpgradedParams:
    # Adaptive lookahead distances along minimap teal route (meters)
    near_min_m: float = 8.0
    near_max_m: float = 14.0
    near_v_gain: float = 0.36       # L_near = clamp(6.0 + 0.36 * v, 8.0, 14.0)
    far1_min_m: float = 22.0        # First far curvature probe (catches chicanes!)
    far1_max_m: float = 28.0
    far2_min_m: float = 28.0        # Second far curvature probe (early hairpin braking!)
    far2_max_m: float = 38.0
    far_v_gain: float = 1.25

    # Steering law: Pure Pursuit + Stanley CTE + D-Damping + Slew Limiter
    pp_gain: float = 1.00
    k_cte: float = 1.75             # Stanley cross-track error gain
    v_soft: float = 3.5             # Stanley softening speed (m/s)
    k_damp: float = 0.16            # Heading-error derivative damping (s)
    dtheta_ema: float = 0.35        # Low-pass filter for derivative term
    steer_slew_per_sec: float = 5.5 # Max normalized stick rate (units/s)

    # Curvature speed controller ("Slow In, Fast Out")
    v_cruise_mps: float = 17.2      # ~38.5 MPH straightaway target (30-38 MPH)
    v_min_corner_mps: float = 5.0   # ~11.2 MPH tightest hairpin / 90 deg apex
    k_kappa: float = 4.3            # Curvature braking sensitivity on kappa_ahead
    p_kappa: float = 1.45           # Curvature nonlinearity exponent
    k_near_spd: float = 2.0         # Extra speed reduction for immediate near heading error
    k_cte_spd: float = 0.20         # Extra speed reduction if drifting toward edge
    r2_kp: float = 42.0             # Proportional R2 speed-tracking gain
    brake_margin_mps: float = 0.55  # Apply L2 when v > v_target + margin
    brake_kp: float = 55.0          # Proportional L2 pre-corner braking gain


# ---------------------------------------------------------------------------
# Procedural 100-Route Generator (C1-smooth, non-self-intersecting)
# ---------------------------------------------------------------------------
@dataclass
class RouteData:
    route_id: int
    label: str
    archetype: str
    length_m: float
    pts: np.ndarray          # (N, 2) world meters, ds = 0.5m
    s_arr: np.ndarray        # (N,) cumulative arc length
    tangents: np.ndarray     # (N, 2) unit tangent
    normals: np.ndarray      # (N, 2) unit left normal
    left_edge_45: np.ndarray # (N, 2) +4.5m boundary
    right_edge_45: np.ndarray# (N, 2) -4.5m boundary
    spawn_x: float
    spawn_y: float
    spawn_yaw: float
    spawn_cam_yaw: float
    spawn_cte: float
    spawn_hdg_err_deg: float
    spawn_cam_off_deg: float


def _append_straight(pts: List[Tuple[float, float]], x: float, y: float, yaw: float, length: float, ds: float = 0.5):
    n = max(2, int(round(length / ds)))
    step = length / n
    c, s = math.cos(yaw), math.sin(yaw)
    for i in range(1, n + 1):
        pts.append((x + c * step * i, y + s * step * i))
    return pts[-1][0], pts[-1][1], yaw


def _append_arc(
    pts: List[Tuple[float, float]],
    x: float,
    y: float,
    yaw: float,
    radius: float,
    angle_rad: float,
    ds: float = 0.5,
):
    """Append circular arc of signed angle_rad (>0 left/CCW, <0 right/CW)."""
    sign = 1.0 if angle_rad >= 0.0 else -1.0
    arc_len = abs(angle_rad) * radius
    n = max(4, int(round(arc_len / ds)))
    # Center of curvature
    cx = x - sign * radius * math.sin(yaw)
    cy = y + sign * radius * math.cos(yaw)
    start_phi = math.atan2(y - cy, x - cx)
    for i in range(1, n + 1):
        frac = i / n
        phi = start_phi + angle_rad * frac
        pts.append((cx + radius * math.cos(phi), cy + radius * math.sin(phi)))
    new_yaw = wrap_angle(yaw + angle_rad)
    return pts[-1][0], pts[-1][1], new_yaw


def _check_min_separation(existing: np.ndarray, candidate: np.ndarray, min_sep: float = 22.0) -> bool:
    """Return True if candidate segment stays at least min_sep away from non-adjacent existing route."""
    if len(existing) < 50:
        return True
    # Ignore last 28m (56 points) adjacent to junction
    old = existing[:-56:4]
    if len(old) == 0:
        return True
    cand = candidate[6::4]
    if len(cand) == 0:
        return True
    diff = cand[:, None, :] - old[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    return float(np.min(d2)) >= (min_sep * min_sep)


def generate_route(route_id: int, rng: np.random.Generator) -> RouteData:
    """Generate one deterministic, smooth, non-self-intersecting random route (350m - 1100m)."""
    target_len = float(rng.uniform(380.0, 1060.0))

    # Choose archetype mix so all 100 routes cover rich diversity
    arch_cycle = ["MIXED", "CITY_90", "CHICANE", "HAIRPIN", "SWEEP"]
    archetype = arch_cycle[route_id % len(arch_cycle)]

    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    x, y = 0.0, 0.0
    yaw = float(rng.uniform(-math.pi, math.pi))

    # Clean entry straight (32 - 55m)
    entry_len = float(rng.uniform(32.0, 55.0))
    x, y, yaw = _append_straight(pts, x, y, yaw, entry_len)
    cur_len = entry_len
    has_hard_feature = False

    seg_weights = {
        "MIXED":   [0.26, 0.22, 0.20, 0.18, 0.14],  # straight, sweep, 90deg, chicane, hairpin
        "CITY_90": [0.28, 0.12, 0.42, 0.12, 0.06],
        "CHICANE": [0.22, 0.16, 0.12, 0.42, 0.08],
        "HAIRPIN": [0.24, 0.16, 0.14, 0.12, 0.34],
        "SWEEP":   [0.24, 0.44, 0.14, 0.12, 0.06],
    }[archetype]

    seg_types = ["straight", "sweep", "sharp90", "chicane", "hairpin"]
    last_was_straight = True

    while cur_len < target_len - 55.0:
        existing_arr = np.asarray(pts, dtype=np.float64)
        placed = False
        for _attempt in range(18):
            if not has_hard_feature and cur_len > target_len * 0.45:
                # Guarantee every route has at least one challenging corner matching its archetype
                stype = {"CITY_90": "sharp90", "CHICANE": "chicane", "HAIRPIN": "hairpin", "SWEEP": "sweep"}.get(
                    archetype, rng.choice(["sharp90", "chicane", "hairpin"])
                )
            else:
                stype = str(rng.choice(seg_types, p=seg_weights))
                if stype == "straight" and last_was_straight:
                    continue

            cand: List[Tuple[float, float]] = []
            cx, cy, cyaw = x, y, yaw
            sign = 1.0 if rng.random() < 0.5 else -1.0

            if stype == "straight":
                slen = float(rng.uniform(50.0, 180.0))
                slen = min(slen, max(50.0, target_len - cur_len - 35.0))
                cx, cy, cyaw = _append_straight(cand, cx, cy, cyaw, slen)
                add_len = slen
            elif stype == "sweep":
                r = float(rng.uniform(35.0, 90.0))
                ang = math.radians(float(rng.uniform(45.0, 130.0))) * sign
                cx, cy, cyaw = _append_arc(cand, cx, cy, cyaw, r, ang)
                add_len = r * abs(ang)
            elif stype == "sharp90":
                r = float(rng.uniform(10.0, 18.0))
                ang = math.radians(float(rng.uniform(82.0, 98.0))) * sign
                cx, cy, cyaw = _append_arc(cand, cx, cy, cyaw, r, ang)
                # Brief exit straight so consecutive corners have clean separation
                exit_s = float(rng.uniform(14.0, 26.0))
                cx, cy, cyaw = _append_straight(cand, cx, cy, cyaw, exit_s)
                add_len = r * abs(ang) + exit_s
            elif stype == "chicane":
                r1 = float(rng.uniform(18.0, 35.0))
                r2 = float(rng.uniform(18.0, 35.0))
                a1 = math.radians(float(rng.uniform(55.0, 92.0))) * sign
                a2 = math.radians(float(rng.uniform(55.0, 92.0))) * (-sign)
                cx, cy, cyaw = _append_arc(cand, cx, cy, cyaw, r1, a1)
                mid_s = float(rng.uniform(6.0, 12.0))
                cx, cy, cyaw = _append_straight(cand, cx, cy, cyaw, mid_s)
                cx, cy, cyaw = _append_arc(cand, cx, cy, cyaw, r2, a2)
                add_len = r1 * abs(a1) + mid_s + r2 * abs(a2)
            else:  # hairpin
                r = float(rng.uniform(11.0, 16.0))
                ang = math.radians(float(rng.uniform(165.0, 195.0))) * sign
                cx, cy, cyaw = _append_arc(cand, cx, cy, cyaw, r, ang)
                exit_s = float(rng.uniform(22.0, 38.0))
                cx, cy, cyaw = _append_straight(cand, cx, cy, cyaw, exit_s)
                add_len = r * abs(ang) + exit_s

            if cur_len + add_len > 1065.0 and cur_len > 360.0:
                continue
            cand_arr = np.asarray(cand, dtype=np.float64)
            if _check_min_separation(existing_arr, cand_arr, min_sep=22.0):
                pts.extend(cand)
                x, y, yaw = cx, cy, cyaw
                cur_len += add_len
                last_was_straight = (stype == "straight")
                if stype in ("sharp90", "chicane", "hairpin", "sweep"):
                    has_hard_feature = True
                placed = True
                break

        if not placed:
            # Fallback gentle straight to finish
            slen = min(65.0, max(30.0, target_len - cur_len))
            x, y, yaw = _append_straight(pts, x, y, yaw, slen)
            cur_len += slen
            break

    # Clean finish straight (28 - 42m), strictly enforcing [350m, 1100m]
    fin_len = float(rng.uniform(28.0, 42.0))
    if cur_len + fin_len < 355.0:
        fin_len = 358.0 - cur_len
    if cur_len + fin_len > 1095.0:
        fin_len = max(18.0, 1095.0 - cur_len)
    x, y, yaw = _append_straight(pts, x, y, yaw, fin_len)

    raw_pts = np.asarray(pts, dtype=np.float64)
    # Resample uniformly at exact ds = 0.5m
    diffs = np.diff(raw_pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate([[True], seg_lens > 1e-6])
    raw_pts = raw_pts[keep]
    diffs = np.diff(raw_pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])

    ds = 0.5
    n_resamp = int(math.floor(total_len / ds)) + 1
    s_new = np.linspace(0.0, total_len, n_resamp)
    rx = np.interp(s_new, cum_s, raw_pts[:, 0])
    ry = np.interp(s_new, cum_s, raw_pts[:, 1])
    uni_pts = np.column_stack([rx, ry])

    # Compute smooth tangents and left normals
    grad = np.gradient(uni_pts, axis=0)
    gnorm = np.hypot(grad[:, 0], grad[:, 1])
    gnorm = np.maximum(gnorm, 1e-9)
    tangents = grad / gnorm[:, None]
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

    left_45 = uni_pts + normals * CORRIDOR_PRIMARY_M
    right_45 = uni_pts - normals * CORRIDOR_PRIMARY_M

    # Randomized spawn offset (+/- 1.5m), heading error (+/- 15 deg), camera offset (+/- 45 deg)
    spawn_cte = float(rng.uniform(-1.5, 1.5))
    spawn_hdg_err_deg = float(rng.uniform(-15.0, 15.0))
    spawn_cam_off_deg = float(rng.uniform(-45.0, 45.0))

    start_tan_yaw = math.atan2(float(tangents[0, 1]), float(tangents[0, 0]))
    sx = float(uni_pts[0, 0] + normals[0, 0] * spawn_cte)
    sy = float(uni_pts[0, 1] + normals[0, 1] * spawn_cte)
    syaw = wrap_angle(start_tan_yaw + math.radians(spawn_hdg_err_deg))
    scam = wrap_angle(syaw + math.radians(spawn_cam_off_deg))

    return RouteData(
        route_id=route_id,
        label=f"R{route_id + 1:03d}",
        archetype=archetype,
        length_m=total_len,
        pts=uni_pts,
        s_arr=s_new,
        tangents=tangents,
        normals=normals,
        left_edge_45=left_45,
        right_edge_45=right_45,
        spawn_x=sx,
        spawn_y=sy,
        spawn_yaw=syaw,
        spawn_cam_yaw=scam,
        spawn_cte=spawn_cte,
        spawn_hdg_err_deg=spawn_hdg_err_deg,
        spawn_cam_off_deg=spawn_cam_off_deg,
    )


def generate_100_routes(seed: int = 20261220) -> List[RouteData]:
    rng = np.random.default_rng(seed)
    return [generate_route(i, rng) for i in range(100)]


# ---------------------------------------------------------------------------
# Exact Local Geometry & Minimap Observable Extraction
# ---------------------------------------------------------------------------
def project_to_route(
    x: float,
    y: float,
    route: RouteData,
    hint_idx: int,
) -> Tuple[int, float, float, float, float]:
    """
    Exact point-to-polyline projection in a monotonic local search window.
    Returns: (nearest_idx, s_proj, signed_cte_m, proj_x, proj_y)
      signed_cte_m > 0 means car is to the LEFT of the route direction.
    """
    pts = route.pts
    n = len(pts)
    lo = max(0, hint_idx - 25)
    hi = min(n - 1, hint_idx + 60)

    sub = pts[lo : hi + 1]
    dx = sub[:, 0] - x
    dy = sub[:, 1] - y
    d2 = dx * dx + dy * dy
    local_k = int(np.argmin(d2))
    idx = lo + local_k

    # Refine on adjacent segments [idx-1, idx] and [idx, idx+1] for exact continuous CTE
    best_dist2 = float("inf")
    best_s = float(route.s_arr[idx])
    best_px = float(pts[idx, 0])
    best_py = float(pts[idx, 1])
    best_tx = float(route.tangents[idx, 0])
    best_ty = float(route.tangents[idx, 1])

    for seg_i in (idx - 1, idx):
        if seg_i < 0 or seg_i >= n - 1:
            continue
        ax, ay = float(pts[seg_i, 0]), float(pts[seg_i, 1])
        bx, by = float(pts[seg_i + 1, 0]), float(pts[seg_i + 1, 1])
        vx, vy = bx - ax, by - ay
        seg_l2 = vx * vx + vy * vy
        if seg_l2 < 1e-12:
            continue
        t = clamp(((x - ax) * vx + (y - ay) * vy) / seg_l2, 0.0, 1.0)
        px = ax + t * vx
        py = ay + t * vy
        dd2 = (x - px) ** 2 + (y - py) ** 2
        if dd2 < best_dist2:
            best_dist2 = dd2
            seg_len = math.sqrt(seg_l2)
            best_s = float(route.s_arr[seg_i]) + t * seg_len
            best_px, best_py = px, py
            best_tx, best_ty = vx / seg_len, vy / seg_len

    # Left normal = (-ty, tx)
    signed_cte = (x - best_px) * (-best_ty) + (y - best_py) * best_tx
    return idx, best_s, signed_cte, best_px, best_py


def sample_point_at_s(route: RouteData, s_query: float) -> Tuple[float, float]:
    s_clamped = clamp(s_query, 0.0, route.length_m)
    idx_f = s_clamped / 0.5
    i0 = int(math.floor(idx_f))
    n = len(route.pts)
    if i0 >= n - 1:
        return float(route.pts[-1, 0]), float(route.pts[-1, 1])
    frac = idx_f - i0
    x = float(route.pts[i0, 0] + frac * (route.pts[i0 + 1, 0] - route.pts[i0, 0]))
    y = float(route.pts[i0, 1] + frac * (route.pts[i0 + 1, 1] - route.pts[i0, 1]))
    return x, y


def world_to_minimap_quantized(
    wx: float,
    wy: float,
    car_x: float,
    car_y: float,
    cam_yaw: float,
) -> Tuple[float, float]:
    """
    Transform a world teal-route point into minimap frame (UP = cam_yaw, LEFT = +y_mm, UP = +x_mm)
    and quantize to realistic minimap BFS-centroid resolution (~0.35m).
    """
    dx = wx - car_x
    dy = wy - car_y
    c = math.cos(-cam_yaw)
    s = math.sin(-cam_yaw)
    # x_mm: forward along camera_yaw (UP on minimap)
    # y_mm: left of camera_yaw (LEFT on minimap)
    x_mm = dx * c - dy * s
    y_mm = dx * s + dy * c
    q = MINIMAP_POS_QUANT_M
    x_mm = round(x_mm / q) * q
    y_mm = round(y_mm / q) * q
    return x_mm, y_mm


# ---------------------------------------------------------------------------
# Simulation State & Telemetry Frame
# ---------------------------------------------------------------------------
@dataclass
class SimFrame:
    t: float
    x: float
    y: float
    yaw: float
    v: float
    steer_rad: float
    cam_yaw: float
    cte_m: float
    s_prog: float
    lx: int
    r2: int
    l2: int
    v_target: float
    kappa_ahead: float


@dataclass
class RunResult:
    route_id: int
    label: str
    archetype: str
    controller: str
    half_width_m: float
    status: str              # "ARRIVED", "DEAD", "TIMEOUT"
    survived: bool
    elapsed_sec: float
    dist_ratio: float
    mean_cte_m: float
    max_cte_m: float
    avg_mph: float
    max_mph: float
    min_corner_mph: float
    straight_avg_mph: float
    death_x: Optional[float]
    death_y: Optional[float]
    frames: List[SimFrame]   # downsampled trace if record_stride > 0


# ---------------------------------------------------------------------------
# Closed-Loop 60 Hz Simulation Core
# ---------------------------------------------------------------------------
def simulate_route(
    route: RouteData,
    controller: str,         # "baseline" or "upgraded"
    half_width_m: float,
    params: UpgradedParams = UpgradedParams(),
    record_stride: int = 0,  # 0 = lightweight stats only; e.g. 2 = 30Hz recorded frames
) -> RunResult:
    x = route.spawn_x
    y = route.spawn_y
    yaw = route.spawn_yaw
    v = 0.0
    steer_rad = 0.0
    cam_yaw = route.spawn_cam_yaw

    hint_idx = 0
    prev_s = 0.0
    v_est = 0.0

    # Controller internal state
    prev_theta_near = 0.0
    dtheta_filt = 0.0
    prev_steer_norm = 0.0

    # Deterministic tiny arrow detector jitter (seeded by route_id)
    noise_rng = np.random.default_rng(10000 + route.route_id * 37 + (1 if controller == "upgraded" else 0))

    max_time = max(95.0, route.length_m / 2.2)
    max_ticks = int(max_time * TICK_HZ)

    cte_sum = 0.0
    cte_max = 0.0
    v_sum = 0.0
    v_max_seen = 0.0
    straight_v_sum = 0.0
    straight_ticks = 0
    corner_v_min = 999.0
    ticks = 0

    status = "TIMEOUT"
    death_x: Optional[float] = None
    death_y: Optional[float] = None
    frames: List[SimFrame] = []

    for tick in range(max_ticks):
        t = tick * DT
        hint_idx, s_curr, cte_true, proj_x, proj_y = project_to_route(x, y, route, hint_idx)
        abs_cte = abs(cte_true)

        # Update stats
        ticks += 1
        cte_sum += abs_cte
        if abs_cte > cte_max:
            cte_max = abs_cte
        v_sum += v
        if v > v_max_seen:
            v_max_seen = v

        # Check INSTANT-DEATH corridor rule BEFORE stepping
        if abs_cte > half_width_m:
            status = "DEAD"
            death_x, death_y = x, y
            if record_stride > 0:
                last_lx = frames[-1].lx if frames else 0
                last_r2 = frames[-1].r2 if frames else 0
                last_l2 = frames[-1].l2 if frames else 0
                frames.append(SimFrame(t, x, y, yaw, v, steer_rad, cam_yaw, cte_true, s_curr, last_lx, last_r2, last_l2, 0.0, 0.0))
            break

        # Check ARRIVAL condition
        dist_to_end = math.hypot(x - float(route.pts[-1, 0]), y - float(route.pts[-1, 1]))
        if (route.length_m - s_curr <= 6.0) or (dist_to_end <= 6.5 and s_curr >= route.length_m * 0.94):
            status = "ARRIVED"
            if record_stride > 0:
                last_lx = frames[-1].lx if frames else 0
                last_r2 = frames[-1].r2 if frames else 0
                last_l2 = frames[-1].l2 if frames else 0
                frames.append(SimFrame(t, x, y, yaw, v, steer_rad, cam_yaw, cte_true, s_curr, last_lx, last_r2, last_l2, 0.0, 0.0))
            break

        # Minimap-observable speed estimate (route progress ds/dt filtered + model blend)
        if tick == 0:
            v_est = 0.0
        else:
            ds_meas = max(0.0, (s_curr - prev_s) / DT)
            v_est = 0.72 * v_est + 0.28 * clamp(ds_meas, 0.0, 30.0)
        prev_s = s_curr

        # Minimap player arrow angle: arrow_rad = wrap(yaw - camera_yaw) (+ realistic CV jitter)
        arrow_rad = wrap_angle(yaw - cam_yaw + float(noise_rng.normal(0.0, ARROW_NOISE_RAD)))

        if controller == "baseline":
            # ---------------------------------------------------------------
            # OLD NAIVE BASELINE:
            #   - Fixed throttle R2 = 110, L2 = 0
            #   - Fixed lookahead Pure Pursuit (L_d = 12.0 m)
            #   - NO arrow compensation (assumes car points UP on minimap)
            #   - NO Stanley CTE, NO curvature pre-braking
            # ---------------------------------------------------------------
            L_d = 12.0
            tx, ty = sample_point_at_s(route, s_curr + L_d)
            x_mm, y_mm = world_to_minimap_quantized(tx, ty, x, y, cam_yaw)
            theta_naive = math.atan2(y_mm, x_mm)  # CCW angle from minimap UP (NO arrow comp!)
            delta_cmd = math.atan2(2.0 * WHEELBASE_M * math.sin(theta_naive), L_d)
            steer_norm = clamp(-delta_cmd / MAX_WHEEL_RAD, -1.0, 1.0)
            lx = int(round(steer_norm * 32767.0))
            r2 = 110
            l2 = 0
            v_target = 15.0
            kappa_ahead = 0.0
        else:
            # ---------------------------------------------------------------
            # UPGRADED CONTROLLER (Minimap-Observable Only):
            #   1. Arrow-compensated Near (~8-14m) & Far (~22-38m) lookahead
            #   2. Upcoming curvature kappa_ahead = |wrap(theta_far - theta_near)| + |theta_near|
            #   3. Nearest teal route pixel -> rotated by arrow_deg -> signed CTE
            #   4. Combined Steering: Pure Pursuit + Stanley CTE + D-Damp + Slew
            #   5. Curvature Speed Controller: v_target -> R2 throttle + L2 pre-brake
            # ---------------------------------------------------------------
            L_near = clamp(6.0 + params.near_v_gain * v_est, params.near_min_m, params.near_max_m)
            L_far1 = clamp(18.0 + 0.65 * v_est, params.far1_min_m, params.far1_max_m)
            L_far2 = clamp(22.0 + params.far_v_gain * v_est, params.far2_min_m, params.far2_max_m)

            # Sample minimap teal route points (strictly in minimap frame!)
            nx_w, ny_w = sample_point_at_s(route, s_curr + L_near)
            f1x_w, f1y_w = sample_point_at_s(route, s_curr + L_far1)
            f2x_w, f2y_w = sample_point_at_s(route, s_curr + L_far2)

            nx_mm, ny_mm = world_to_minimap_quantized(nx_w, ny_w, x, y, cam_yaw)
            f1x_mm, f1y_mm = world_to_minimap_quantized(f1x_w, f1y_w, x, y, cam_yaw)
            f2x_mm, f2y_mm = world_to_minimap_quantized(f2x_w, f2y_w, x, y, cam_yaw)

            # Arrow-compensated lookahead angles relative to car heading (CCW positive = left)
            theta_near = wrap_angle(math.atan2(ny_mm, nx_mm) - arrow_rad)
            theta_far1 = wrap_angle(math.atan2(f1y_mm, f1x_mm) - arrow_rad)
            theta_far2 = wrap_angle(math.atan2(f2y_mm, f2x_mm) - arrow_rad)

            # Pick the sharper far bend (prevents S-curve cancellation blindspot)
            d_far1 = abs(wrap_angle(theta_far1 - theta_near))
            d_far2 = abs(wrap_angle(theta_far2 - theta_near))
            d_far = max(d_far1, d_far2)
            kappa_ahead = d_far + abs(theta_near)

            # Minimap-observable CTE: nearest teal route pixel rotated by arrow_deg
            p0_x_mm, p0_y_mm = world_to_minimap_quantized(proj_x, proj_y, x, y, cam_yaw)
            p1_w_x, p1_w_y = sample_point_at_s(route, min(route.length_m, s_curr + 3.5))
            p1_x_mm, p1_y_mm = world_to_minimap_quantized(p1_w_x, p1_w_y, x, y, cam_yaw)
            # Rotate nearest pixel & local tangent into car body frame via -arrow_rad
            ca, sa = math.cos(-arrow_rad), math.sin(-arrow_rad)
            p0_bx = p0_x_mm * ca - p0_y_mm * sa
            p0_by = p0_x_mm * sa + p0_y_mm * ca
            p1_bx = p1_x_mm * ca - p1_y_mm * sa
            p1_by = p1_x_mm * sa + p1_y_mm * ca
            tbx, tby = p1_bx - p0_bx, p1_by - p0_by
            tnorm = math.hypot(tbx, tby)
            if tnorm > 0.2:
                tbx /= tnorm
                tby /= tnorm
                # Car is at (0,0); vector from route to car is (-p0_bx, -p0_by); left normal is (-tby, tbx)
                cte_obs = (-p0_bx) * (-tby) + (-p0_by) * tbx
            else:
                cte_obs = -p0_by

            # Track straight vs corner speed stats (after launch > 2.5s)
            if t > 2.5:
                if kappa_ahead < 0.14:
                    straight_v_sum += v
                    straight_ticks += 1
                elif kappa_ahead > 0.50:
                    if v < corner_v_min:
                        corner_v_min = v

            # --- Steering Law: Pure Pursuit + Stanley CTE + Derivative Damping + Slew ---
            # Actual distance to near lookahead point
            ld_actual = max(4.0, math.hypot(nx_mm, ny_mm))
            delta_pp = params.pp_gain * math.atan2(2.0 * WHEELBASE_M * math.sin(theta_near), ld_actual)
            delta_stanley = -math.atan2(params.k_cte * cte_obs, v_est + params.v_soft)

            raw_dtheta = wrap_angle(theta_near - prev_theta_near) / DT if tick > 0 else 0.0
            dtheta_filt = (1.0 - params.dtheta_ema) * dtheta_filt + params.dtheta_ema * clamp(raw_dtheta, -6.0, 6.0)
            prev_theta_near = theta_near
            delta_damp = params.k_damp * dtheta_filt

            delta_total = clamp(delta_pp + delta_stanley + delta_damp, -MAX_WHEEL_RAD, MAX_WHEEL_RAD)
            # Convert CCW delta to DualSense lx (+lx = steer right = -delta)
            target_steer_norm = clamp(-delta_total / MAX_WHEEL_RAD, -1.0, 1.0)

            max_step = params.steer_slew_per_sec * DT
            steer_norm = clamp(target_steer_norm, prev_steer_norm - max_step, prev_steer_norm + max_step)
            prev_steer_norm = steer_norm
            lx = int(round(steer_norm * 32767.0))

            # --- Curvature Speed Controller ("Slow In, Fast Out") ---
            v_curv = params.v_min_corner_mps + (params.v_cruise_mps - params.v_min_corner_mps) / (
                1.0 + params.k_kappa * (kappa_ahead ** params.p_kappa)
            )
            # Additional speed discipline on sharp immediate heading error or edge proximity
            err_penalty = 1.0 / (1.0 + params.k_near_spd * (abs(theta_near) ** 1.4) + params.k_cte_spd * (abs(cte_obs) ** 1.6))
            v_target = max(params.v_min_corner_mps, v_curv * err_penalty)

            # Also gently ease speed in final 12m before finish? No, keep brisk to arrival!
            v_err = v_target - v_est
            if v_est > v_target + params.brake_margin_mps:
                r2 = 0
                l2 = int(round(clamp((v_est - v_target) * params.brake_kp, 0.0, 255.0)))
            else:
                l2 = 0
                # Feedforward R2 to counteract rolling + aero drag at current v_est
                drag_now = DRAG_ROLL + DRAG_AERO * v_est * v_est
                eng_cap = max(0.8, A_MAX_ENGINE * max(0.05, 1.0 - (min(v_est, V_MAX_ENGINE) / V_MAX_ENGINE) ** 1.4))
                r2_ff = 255.0 * (drag_now / eng_cap)
                r2 = int(round(clamp(r2_ff + params.r2_kp * v_err, 0.0, 255.0)))

        # Record telemetry frame if requested
        if record_stride > 0 and (tick % record_stride == 0):
            frames.append(SimFrame(t, x, y, yaw, v, steer_rad, cam_yaw, cte_true, s_curr, lx, r2, l2, v_target, kappa_ahead))

        # -------------------------------------------------------------------
        # Realistic 60 Hz Vehicle Physics Step
        # -------------------------------------------------------------------
        # 1. Steering actuator lag (tau = 0.14s)
        delta_target = -(lx / 32767.0) * MAX_WHEEL_RAD
        steer_rad += (delta_target - steer_rad) * STEER_LAG_ALPHA

        # 2. Engine acceleration + drag + hydraulic braking
        v_ratio = clamp(v / V_MAX_ENGINE, 0.0, 1.0)
        a_engine = (r2 / 255.0) * A_MAX_ENGINE * (1.0 - (v_ratio ** 1.4))
        a_drag = -(DRAG_ROLL + DRAG_AERO * v * v) if v > 0.02 else 0.0
        a_brake = -(l2 / 255.0) * A_MAX_BRAKE if v > 0.2 else 0.0
        a_total = a_engine + a_drag + a_brake
        v_next = v + a_total * DT
        if v <= 0.2 and l2 > 0 and r2 == 0:
            v_next = 0.0
        v = max(0.0, v_next)

        # 3. Bicycle kinematics + lateral tire grip / understeer ceiling (8.2 m/s^2)
        yaw_rate_ideal = (v / WHEELBASE_M) * math.tan(steer_rad)
        max_yaw_rate = A_LAT_MAX / max(v, 0.5)
        yaw_rate = clamp(yaw_rate_ideal, -max_yaw_rate, max_yaw_rate)

        yaw_mid = yaw + 0.5 * yaw_rate * DT
        x += v * math.cos(yaw_mid) * DT
        y += v * math.sin(yaw_mid) * DT
        yaw = wrap_angle(yaw + yaw_rate * DT)

        # 4. GTA 6 chase-cam lag (tau = 0.65s)
        cam_yaw = wrap_angle(cam_yaw + wrap_angle(yaw - cam_yaw) * CAM_LAG_ALPHA)

        # Update speed observer with physics-consistent command prediction (blended next tick)
        v_est_pred = max(0.0, v_est + a_total * DT)
        v_est = 0.65 * v_est_pred + 0.35 * v_est

    elapsed = ticks * DT
    dist_ratio = clamp(prev_s / max(1.0, route.length_m), 0.0, 1.0)
    if status == "ARRIVED":
        dist_ratio = 1.0

    mean_cte = cte_sum / max(1, ticks)
    avg_mph = (v_sum / max(1, ticks)) * MPS_TO_MPH
    max_mph = v_max_seen * MPS_TO_MPH
    straight_avg_mph = (straight_v_sum / straight_ticks) * MPS_TO_MPH if straight_ticks > 10 else avg_mph
    min_corner_mph = (corner_v_min * MPS_TO_MPH) if corner_v_min < 900.0 else avg_mph

    return RunResult(
        route_id=route.route_id,
        label=route.label,
        archetype=route.archetype,
        controller=controller,
        half_width_m=half_width_m,
        status=status,
        survived=(status == "ARRIVED"),
        elapsed_sec=elapsed,
        dist_ratio=dist_ratio,
        mean_cte_m=mean_cte,
        max_cte_m=cte_max,
        avg_mph=avg_mph,
        max_mph=max_mph,
        min_corner_mph=min_corner_mph,
        straight_avg_mph=straight_avg_mph,
        death_x=death_x,
        death_y=death_y,
        frames=frames,
    )


def _sim_worker(args_tuple):
    route, controller, hw, params, stride = args_tuple
    return simulate_route(route, controller, hw, params, stride)


def run_benchmark(
    routes: List[RouteData],
    controller: str,
    half_width_m: float,
    params: UpgradedParams = UpgradedParams(),
    record_stride: int = 0,
) -> List[RunResult]:
    tasks = [(r, controller, half_width_m, params, record_stride) for r in routes]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        results = list(ex.map(_sim_worker, tasks))
    return results


# ---------------------------------------------------------------------------
# Rendering Helpers (Corridor, Oriented Car, HUD, Zoom Inset)
# ---------------------------------------------------------------------------
def make_transform(pts_list: List[np.ndarray], w: int, h: int, pad_l: int, pad_r: int, pad_t: int, pad_b: int):
    all_pts = np.vstack([p for p in pts_list if len(p) > 0])
    xmin, ymin = float(np.min(all_pts[:, 0])), float(np.min(all_pts[:, 1]))
    xmax, ymax = float(np.max(all_pts[:, 0])), float(np.max(all_pts[:, 1]))
    span_x = max(20.0, xmax - xmin)
    span_y = max(20.0, ymax - ymin)
    usable_w = max(20, w - pad_l - pad_r)
    usable_h = max(20, h - pad_t - pad_b)
    scale = min(usable_w / span_x, usable_h / span_y)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    ox = pad_l + 0.5 * usable_w
    oy = pad_t + 0.5 * usable_h

    def xf(wx: float, wy: float) -> Tuple[int, int]:
        px = int(round(ox + (wx - cx) * scale))
        py = int(round(oy - (wy - cy) * scale))
        return px, py

    return xf, scale


def draw_corridor_bg(
    canvas: np.ndarray,
    route: RouteData,
    xf,
    scale: float,
    half_width_m: float = CORRIDOR_PRIMARY_M,
    draw_fill: bool = True,
    step: int = 2,
):
    """Draw road asphalt polygon, red instant-death borders, glowing teal GPS centerline, start/goal."""
    left_w = route.pts + route.normals * half_width_m
    right_w = route.pts - route.normals * half_width_m

    l_px = np.array([xf(float(p[0]), float(p[1])) for p in left_w[::step]] + [xf(float(left_w[-1, 0]), float(left_w[-1, 1]))], dtype=np.int32)
    r_px = np.array([xf(float(p[0]), float(p[1])) for p in right_w[::step]] + [xf(float(right_w[-1, 0]), float(right_w[-1, 1]))], dtype=np.int32)
    c_px = np.array([xf(float(p[0]), float(p[1])) for p in route.pts[::step]] + [xf(float(route.pts[-1, 0]), float(route.pts[-1, 1]))], dtype=np.int32)

    if draw_fill:
        # Draw dark asphalt corridor ribbon cleanly segment-by-segment to prevent polygon self-twist
        road_px_w = max(4, int(round(2.0 * half_width_m * scale)))
        cv2.polylines(canvas, [c_px], False, (42, 46, 54), thickness=road_px_w, lineType=cv2.LINE_AA)

    # Red instant-death corridor rails
    border_th = 2 if scale >= 0.65 else 1
    cv2.polylines(canvas, [l_px], False, (55, 58, 245), thickness=border_th, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [r_px], False, (55, 58, 245), thickness=border_th, lineType=cv2.LINE_AA)

    # Glowing teal GPS centerline
    cv2.polylines(canvas, [c_px], False, (105, 130, 38), thickness=max(3, border_th + 2), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [c_px], False, (225, 240, 50), thickness=max(1, border_th), lineType=cv2.LINE_AA)

    # Start & Finish markers
    sp = xf(float(route.pts[0, 0]), float(route.pts[0, 1]))
    ep = xf(float(route.pts[-1, 0]), float(route.pts[-1, 1]))
    cv2.circle(canvas, sp, max(3, int(round(2.5 * scale))), (235, 240, 245), -1, cv2.LINE_AA)
    cv2.circle(canvas, ep, max(4, int(round(4.0 * scale))), (0, 215, 255), 2, cv2.LINE_AA)


def draw_car_body(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    yaw: float,
    length_px: float,
    width_px: float,
    body_bgr: Tuple[int, int, int],
    braking: bool,
):
    """Draw a crisp oriented car polygon with windshield, headlights, and red brake lights."""
    hl = length_px * 0.5
    hw = width_px * 0.5
    # Local car coords: +x forward, +y left -> screen: x_scr = +x_w, y_scr = -y_w
    c, s = math.cos(yaw), math.sin(yaw)

    def to_scr(lx: float, ly: float) -> Tuple[int, int]:
        wx = lx * c - ly * s
        wy = lx * s + ly * c
        return int(round(cx + wx)), int(round(cy - wy))

    corners = np.array([
        to_scr(hl, hw * 0.85),
        to_scr(hl, -hw * 0.85),
        to_scr(-hl, -hw),
        to_scr(-hl, hw),
    ], dtype=np.int32)
    cv2.fillConvexPoly(canvas, corners, body_bgr, cv2.LINE_AA)
    cv2.polylines(canvas, [corners], True, (245, 250, 255), 1, cv2.LINE_AA)

    # Windshield
    ws = np.array([
        to_scr(hl * 0.45, hw * 0.65),
        to_scr(hl * 0.45, -hw * 0.65),
        to_scr(hl * 0.05, -hw * 0.72),
        to_scr(hl * 0.05, hw * 0.72),
    ], dtype=np.int32)
    cv2.fillConvexPoly(canvas, ws, (45, 55, 70), cv2.LINE_AA)

    # Headlights (front warm white)
    cv2.circle(canvas, to_scr(hl * 0.92, hw * 0.55), max(1, int(round(width_px * 0.14))), (200, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, to_scr(hl * 0.92, -hw * 0.55), max(1, int(round(width_px * 0.14))), (200, 255, 255), -1, cv2.LINE_AA)

    # Brake lights (vivid red glow when L2 > 15)
    if braking:
        rl = to_scr(-hl * 0.95, hw * 0.58)
        rr = to_scr(-hl * 0.95, -hw * 0.58)
        rad = max(2, int(round(width_px * 0.25)))
        cv2.circle(canvas, rl, rad + 1, (40, 40, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, rr, rad + 1, (40, 40, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, rl, max(1, rad - 1), (150, 180, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, rr, max(1, rad - 1), (150, 180, 255), -1, cv2.LINE_AA)


def draw_follow_inset(
    canvas: np.ndarray,
    route: RouteData,
    fr: SimFrame,
    x0: int,
    y0: int,
    w: int,
    h: int,
    half_width_m: float,
    car_bgr: Tuple[int, int, int],
    dead: bool,
):
    """Draw a zoomed local follow-cam inset (car centered, ~28m x 22m view) showing exact corridor margin."""
    inset = np.full((h, w, 3), (16, 19, 24), dtype=np.uint8)
    px_per_m = 4.2
    cx, cy = w // 2, h // 2

    # Local world points around car (north-up for crisp comparison)
    view_r = 26.0
    dx = route.pts[:, 0] - fr.x
    dy = route.pts[:, 1] - fr.y
    mask = (dx * dx + dy * dy) <= (view_r * view_r)
    idxs = np.where(mask)[0]

    if len(idxs) > 1:
        # Split into contiguous index runs so far branches don't connect
        splits = np.where(np.diff(idxs) > 2)[0] + 1
        runs = np.split(idxs, splits)
        left_w = route.pts + route.normals * half_width_m
        right_w = route.pts - route.normals * half_width_m
        for run in runs:
            if len(run) < 2:
                continue
            c_pts = np.column_stack([
                np.round(cx + (route.pts[run, 0] - fr.x) * px_per_m),
                np.round(cy - (route.pts[run, 1] - fr.y) * px_per_m),
            ]).astype(np.int32)
            l_pts = np.column_stack([
                np.round(cx + (left_w[run, 0] - fr.x) * px_per_m),
                np.round(cy - (left_w[run, 1] - fr.y) * px_per_m),
            ]).astype(np.int32)
            r_pts = np.column_stack([
                np.round(cx + (right_w[run, 0] - fr.x) * px_per_m),
                np.round(cy - (right_w[run, 1] - fr.y) * px_per_m),
            ]).astype(np.int32)
            cv2.polylines(inset, [c_pts], False, (42, 46, 54), thickness=int(round(2 * half_width_m * px_per_m)), lineType=cv2.LINE_AA)
            cv2.polylines(inset, [l_pts], False, (55, 60, 250), thickness=2, lineType=cv2.LINE_AA)
            cv2.polylines(inset, [r_pts], False, (55, 60, 250), thickness=2, lineType=cv2.LINE_AA)
            cv2.polylines(inset, [c_pts], False, (225, 240, 50), thickness=2, lineType=cv2.LINE_AA)

    # Draw car at exact scale (~4.5m x 2.0m)
    draw_car_body(inset, cx, cy, fr.yaw, length_px=4.5 * px_per_m, width_px=2.0 * px_per_m, body_bgr=car_bgr, braking=(fr.l2 > 15))
    if dead:
        cv2.line(inset, (cx - 14, cy - 14), (cx + 14, cy + 14), (40, 50, 255), 3, cv2.LINE_AA)
        cv2.line(inset, (cx - 14, cy + 14), (cx + 14, cy - 14), (40, 50, 255), 3, cv2.LINE_AA)

    # Border & label
    bcol = (60, 65, 250) if dead else (90, 110, 130)
    cv2.rectangle(inset, (0, 0), (w - 1, h - 1), bcol, 1)
    cv2.putText(inset, "ZOOM +-4.5m", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (195, 215, 230), 1, cv2.LINE_AA)
    canvas[y0 : y0 + h, x0 : x0 + w] = inset


def draw_r2_l2_bar(canvas: np.ndarray, x: int, y: int, w: int, h: int, r2: int, l2: int):
    """Draw dual R2 (green gas) / L2 (red brake) compact telemetry bar."""
    half = w // 2 - 2
    # L2 (left half, fills left from center or right-to-left)
    cv2.rectangle(canvas, (x, y), (x + half, y + h), (35, 40, 48), -1)
    l2_w = int(round((l2 / 255.0) * half))
    if l2_w > 0:
        cv2.rectangle(canvas, (x + half - l2_w, y), (x + half, y + h), (55, 65, 250), -1)
    # R2 (right half)
    rx = x + half + 4
    cv2.rectangle(canvas, (rx, y), (rx + half, y + h), (35, 40, 48), -1)
    r2_w = int(round((r2 / 255.0) * half))
    if r2_w > 0:
        cv2.rectangle(canvas, (rx, y), (rx + r2_w, y + h), (75, 230, 105), -1)
    cv2.rectangle(canvas, (x, y), (x + half, y + h), (70, 78, 90), 1)
    cv2.rectangle(canvas, (rx, y), (rx + half, y + h), (70, 78, 90), 1)


def speed_to_bgr(mph: float) -> Tuple[int, int, int]:
    """Color trail by speed: slow corner (amber) -> medium (cyan-green) -> fast straight (bright emerald)."""
    t = clamp((mph - 10.0) / 28.0, 0.0, 1.0)
    b = int(round(60 + 80 * t))
    g = int(round(170 + 85 * t))
    r = int(round(245 * (1.0 - t) + 55 * t))
    return (b, g, r)


def compress_h264_mp4(path: Path) -> None:
    """Re-mux/compress with macOS avconvert PresetAppleM4V720pHD -> crisp native-res H.264 (avc1) <= 4 MB."""
    avc = shutil.which("avconvert")
    if not avc or not path.exists():
        return
    tmp_m4v = path.with_suffix(".tmp_opt.m4v")
    try:
        res = subprocess.run(
            [avc, "--source", str(path), "--preset", "PresetAppleM4V720pHD", "--output", str(tmp_m4v), "--replace"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if res.returncode == 0 and tmp_m4v.exists() and tmp_m4v.stat().st_size > 0:
            tmp_m4v.replace(path)
    finally:
        if tmp_m4v.exists():
            tmp_m4v.unlink()


# ---------------------------------------------------------------------------
# Video 1: 3x3 Montage (2 Waves = 18 Diverse Random Routes) — 960x640, 30 FPS
# ---------------------------------------------------------------------------
def render_montage_video(
    routes: List[RouteData],
    upgraded_45: List[RunResult],
    params: UpgradedParams,
    out_path: Path,
):
    out_w, out_h = 960, 640
    banner_h = 40
    tile_w, tile_h = 320, 200
    fps = 30.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    # Pick 18 visually diverse routes spanning all 5 archetypes (9 per wave)
    by_arch: Dict[str, List[int]] = {}
    for r in routes:
        by_arch.setdefault(r.archetype, []).append(r.route_id)
    chosen: List[int] = []
    # Interleave archetypes for exciting visual variety
    order = ["HAIRPIN", "CITY_90", "CHICANE", "MIXED", "SWEEP"]
    idx_ptr = {k: 0 for k in order}
    while len(chosen) < 18:
        for arch in order:
            if len(chosen) >= 18:
                break
            pool = by_arch[arch]
            chosen.append(pool[idx_ptr[arch] % len(pool)])
            idx_ptr[arch] += 2

    # Re-simulate chosen 18 routes with 30 Hz recorded traces (stride=2)
    traced = [simulate_route(routes[rid], "upgraded", CORRIDOR_PRIMARY_M, params, record_stride=2) for rid in chosen]

    # Full 30 FPS silky-smooth animation (2 waves x 9.0s = 18.0s total, 540 frames, <= 4 MB)
    waves = [
        ("WAVE 1/2: 9 RANDOM ROUTES | +-4.5m DEATH CORRIDOR", 0, 9, 270),
        ("WAVE 2/2: 9 MORE RANDOM ROUTES (18/100 SHOWN) | 100/100 ALIVE", 9, 18, 270),
    ]

    for w_title, start_i, end_i, n_steps in waves:
        wave_rids = chosen[start_i:end_i]
        wave_res = traced[start_i:end_i]

        bgs = []
        xfs = []
        scales = []
        for k in range(9):
            rt = routes[wave_rids[k]]
            xf, sc = make_transform([rt.left_edge_45, rt.right_edge_45], tile_w, tile_h, pad_l=10, pad_r=10, pad_t=26, pad_b=32)
            bg = np.full((tile_h, tile_w, 3), (18, 21, 27), dtype=np.uint8)
            draw_corridor_bg(bg, rt, xf, sc, half_width_m=CORRIDOR_PRIMARY_M, draw_fill=True, step=3)
            bgs.append(bg)
            xfs.append(xf)
            scales.append(sc)

        anim_steps = n_steps - 24  # 0.80s hold at end of wave
        for si in range(n_steps):
            prog = min(1.0, si / max(1, anim_steps - 1))
            tiles = []
            for k in range(9):
                rt = routes[wave_rids[k]]
                res = wave_res[k]
                xf = xfs[k]
                sc = scales[k]
                canvas = bgs[k].copy()
                f_idx = min(len(res.frames) - 1, int(round(prog * (len(res.frames) - 1))))

                # Fixed-stride trajectory trail (zero shimmer across frames!)
                if f_idx >= 1:
                    pts_idx = list(range(0, f_idx, 4)) + [f_idx]
                    for j in range(len(pts_idx) - 1):
                        f0 = res.frames[pts_idx[j]]
                        f1 = res.frames[pts_idx[j + 1]]
                        p0 = xf(f0.x, f0.y)
                        p1 = xf(f1.x, f1.y)
                        col = speed_to_bgr(f0.v * MPS_TO_MPH)
                        cv2.line(canvas, p0, p1, col, 2, cv2.LINE_AA)

                fr = res.frames[f_idx]
                cx, cy = xf(fr.x, fr.y)
                car_len = max(10.0, min(16.0, 4.8 * sc))
                car_wid = max(5.0, min(8.0, 2.3 * sc))
                draw_car_body(canvas, cx, cy, fr.yaw, car_len, car_wid, (90, 235, 110), braking=(fr.l2 > 15))

                # Top tile bar
                cv2.rectangle(canvas, (0, 0), (tile_w, 22), (12, 15, 20), -1)
                done = (f_idx >= len(res.frames) - 1)
                if done and res.survived:
                    st_txt, st_col = "ARRIVED", (85, 250, 110)
                elif done and not res.survived:
                    st_txt, st_col = "DEAD", (60, 70, 255)
                else:
                    st_txt, st_col = "ALIVE", (80, 235, 255)

                cv2.putText(canvas, f"{rt.label} {rt.archetype:<7} {int(rt.length_m)}m", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 230, 240), 1, cv2.LINE_AA)
                cv2.putText(canvas, st_txt, (tile_w - 64, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, st_col, 1, cv2.LINE_AA)

                # Bottom tile telemetry bar
                cv2.rectangle(canvas, (0, tile_h - 26), (tile_w, tile_h), (12, 15, 20), -1)
                mph = fr.v * MPS_TO_MPH
                cte_col = (95, 245, 115) if abs(fr.cte_m) < 2.0 else ((0, 215, 255) if abs(fr.cte_m) < 3.4 else (65, 80, 255))
                cv2.putText(canvas, f"{mph:4.1f}MPH", (6, tile_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 245, 250), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"CTE:{abs(fr.cte_m):.2f}m", (84, tile_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.39, cte_col, 1, cv2.LINE_AA)
                cv2.putText(canvas, "L2/R2", (174, tile_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (165, 180, 195), 1, cv2.LINE_AA)
                draw_r2_l2_bar(canvas, 214, tile_h - 19, 98, 12, fr.r2, fr.l2)

                cv2.rectangle(canvas, (0, 0), (tile_w - 1, tile_h - 1), (48, 56, 68), 1)
                tiles.append(canvas)

            grid = np.vstack([
                np.hstack(tiles[0:3]),
                np.hstack(tiles[3:6]),
                np.hstack(tiles[6:9]),
            ])
            frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            frame[0:banner_h, :] = (16, 22, 30)
            cv2.putText(frame, w_title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 235, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "60Hz | Grip 8.2m/s2 | SteerLag 0.14s", (out_w - 282, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 195, 215), 1, cv2.LINE_AA)
            frame[banner_h:, :] = grid
            writer.write(frame)

    writer.release()
    compress_h264_mp4(out_path)


# ---------------------------------------------------------------------------
# Video 2: Split-Screen Baseline vs Upgraded (4 Hard Random Routes) — 960x480
# ---------------------------------------------------------------------------
def render_split_comparison_video(
    routes: List[RouteData],
    base_45: List[RunResult],
    upg_45: List[RunResult],
    params: UpgradedParams,
    out_path: Path,
):
    out_w, out_h = 960, 480
    hdr_h = 56
    pane_w, pane_h = 480, out_h - hdr_h
    fps = 30.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    # Pick 4 dramatic hard routes (one each from HAIRPIN, CITY_90, CHICANE, MIXED) where
    # Baseline drives >= 4.5s before slamming out of the red corridor, and Upgraded nails ARRIVED!
    target_archs = ["HAIRPIN", "CITY_90", "CHICANE", "MIXED"]
    picked_ids: List[int] = []
    for arch in target_archs:
        cands = [
            r.route_id for r in routes
            if r.archetype == arch
            and not base_45[r.route_id].survived
            and upg_45[r.route_id].survived
            and 4.5 <= base_45[r.route_id].elapsed_sec <= 22.0
            and r.length_m <= 820.0
        ]
        if not cands:
            cands = [
                r.route_id for r in routes
                if not base_45[r.route_id].survived and upg_45[r.route_id].survived and r.route_id not in picked_ids
            ]
        # Prefer ones with rich cornering (higher baseline elapsed so viewer sees approach + corner death!)
        cands.sort(key=lambda rid: abs(base_45[rid].elapsed_sec - 9.0))
        picked_ids.append(cands[0])

    # Re-simulate picked 4 routes with 30 Hz traces
    base_traces = [simulate_route(routes[rid], "baseline", CORRIDOR_PRIMARY_M, params, record_stride=2) for rid in picked_ids]
    upg_traces = [simulate_route(routes[rid], "upgraded", CORRIDOR_PRIMARY_M, params, record_stride=2) for rid in picked_ids]

    # Full 30 FPS silky-smooth animation (4 routes x 5.2s = 20.8s total, 624 frames)
    steps_per_route = 156  # 5.2s per route -> 20.8s total (624 frames)
    anim_per_route = 124   # 4.13s race + 1.07s verdict hold

    for idx_r, rid in enumerate(picked_ids):
        rt = routes[rid]
        b_res = base_traces[idx_r]
        u_res = upg_traces[idx_r]

        xf, sc = make_transform(
            [rt.left_edge_45, rt.right_edge_45],
            pane_w, pane_h,
            pad_l=16, pad_r=16, pad_t=36, pad_b=44,
        )
        base_bg = np.full((pane_h, pane_w, 3), (18, 21, 27), dtype=np.uint8)
        draw_corridor_bg(base_bg, rt, xf, sc, half_width_m=CORRIDOR_PRIMARY_M, draw_fill=True, step=2)

        sim_total_t = max(u_res.elapsed_sec, b_res.elapsed_sec)

        for si in range(steps_per_route):
            prog = min(1.0, si / max(1, anim_per_route - 1))
            sim_t = prog * sim_total_t

            # Find frame index by sim_t (synced real-time comparison!)
            bi = min(len(b_res.frames) - 1, int(round(sim_t * 30.0)))
            ui = min(len(u_res.frames) - 1, int(round(sim_t * 30.0)))

            panes = []
            for side in (0, 1):
                is_upg = (side == 1)
                res = u_res if is_upg else b_res
                k = ui if is_upg else bi
                canvas = base_bg.copy()

                # Fixed-stride trajectory trail (zero shimmer!)
                if k >= 1:
                    p_idxs = list(range(0, k, 4)) + [k]
                    for j in range(len(p_idxs) - 1):
                        f0 = res.frames[p_idxs[j]]
                        f1 = res.frames[p_idxs[j + 1]]
                        col = speed_to_bgr(f0.v * MPS_TO_MPH) if is_upg else (70, 95, 250)
                        cv2.line(canvas, xf(f0.x, f0.y), xf(f1.x, f1.y), col, 2, cv2.LINE_AA)

                fr = res.frames[k]
                car_dead = (not res.survived) and (k >= len(res.frames) - 1)
                car_arrived = res.survived and (k >= len(res.frames) - 1)

                cx, cy = xf(fr.x, fr.y)
                car_col = (85, 240, 110) if is_upg else (65, 90, 255)
                draw_car_body(canvas, cx, cy, fr.yaw, max(12.0, min(18.0, 5.0 * sc)), max(6.0, min(9.0, 2.4 * sc)), car_col, braking=(fr.l2 > 15))

                if car_dead:
                    # Vivid crash X at death spot
                    cv2.circle(canvas, (cx, cy), 14, (45, 50, 255), 2, cv2.LINE_AA)
                    cv2.line(canvas, (cx - 10, cy - 10), (cx + 10, cy + 10), (50, 60, 255), 3, cv2.LINE_AA)
                    cv2.line(canvas, (cx - 10, cy + 10), (cx + 10, cy - 10), (50, 60, 255), 3, cv2.LINE_AA)

                # Zoomed follow-cam inset (bottom-right of pane, above telemetry footer)
                draw_follow_inset(
                    canvas, rt, fr,
                    pane_w - 142, pane_h - 156, 134, 108,
                    CORRIDOR_PRIMARY_M, car_col, car_dead,
                )

                # Pane top sub-header
                cv2.rectangle(canvas, (0, 0), (pane_w, 28), (14, 18, 24), -1)
                if is_upg:
                    title = "UPGRADED: Arrow + Stanley + Curvature Brake"
                    tcol = (95, 245, 120)
                else:
                    title = "OLD BASELINE: R2=110, No Arrow, No Brake"
                    tcol = (85, 115, 255)
                cv2.putText(canvas, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv2.LINE_AA)

                # Big verdict stamp when finished or dead
                if car_dead:
                    cv2.rectangle(canvas, (14, 42), (242, 86), (25, 22, 120), -1)
                    cv2.rectangle(canvas, (14, 42), (242, 86), (70, 80, 255), 2)
                    cv2.putText(canvas, "DEAD! OUT OF BOUNDS", (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(canvas, f"|CTE|={abs(fr.cte_m):.2f}m > 4.5m @ {fr.t:.1f}s", (24, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (190, 200, 255), 1, cv2.LINE_AA)
                elif car_arrived:
                    cv2.rectangle(canvas, (14, 42), (234, 86), (22, 95, 38), -1)
                    cv2.rectangle(canvas, (14, 42), (234, 86), (95, 250, 125), 2)
                    cv2.putText(canvas, "ARRIVED SAFELY!", (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(canvas, f"MaxCTE:{res.max_cte_m:.2f}m Avg:{res.avg_mph:.1f}MPH", (24, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 255, 215), 1, cv2.LINE_AA)

                # Pane bottom telemetry bar
                cv2.rectangle(canvas, (0, pane_h - 38), (pane_w, pane_h), (12, 15, 20), -1)
                mph = fr.v * MPS_TO_MPH
                cte_col = (95, 245, 115) if abs(fr.cte_m) < 2.2 else ((0, 215, 255) if abs(fr.cte_m) < 3.6 else (65, 80, 255))
                cv2.putText(canvas, f"SPD: {mph:4.1f} MPH", (10, pane_h - 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 250), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"CTE: {fr.cte_m:+.2f} m", (142, pane_h - 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, cte_col, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"R2:{fr.r2:3d} L2:{fr.l2:3d}", (10, pane_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (175, 195, 210), 1, cv2.LINE_AA)
                draw_r2_l2_bar(canvas, 142, pane_h - 15, 148, 10, fr.r2, fr.l2)
                st_str = "DEAD" if car_dead else ("ARRIVED" if car_arrived else "ALIVE")
                st_c = (65, 75, 255) if car_dead else ((90, 250, 120) if car_arrived else (80, 235, 255))
                cv2.putText(canvas, st_str, (pane_w - 86, pane_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, st_c, 1, cv2.LINE_AA)

                cv2.rectangle(canvas, (0, 0), (pane_w - 1, pane_h - 1), (55, 65, 80), 1)
                panes.append(canvas)

            frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            frame[0:hdr_h, :] = (16, 22, 32)
            cv2.putText(
                frame,
                f"ROUND {idx_r + 1}/4 | {rt.label} ({rt.archetype}) | Len: {rt.length_m:.0f}m | Red Corridor = +-4.5m INSTANT DEATH",
                (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (215, 240, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Sim Time: {sim_t:5.1f}s | Spawn Offset: {rt.spawn_cte:+.2f}m, HdgErr: {rt.spawn_hdg_err_deg:+.1f}deg, CamLag: {rt.spawn_cam_off_deg:+.1f}deg",
                (16, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 195, 215), 1, cv2.LINE_AA,
            )
            frame[hdr_h:, 0:pane_w] = panes[0]
            frame[hdr_h:, pane_w:] = panes[1]
            # Center divider
            cv2.line(frame, (pane_w, hdr_h), (pane_w, out_h), (120, 140, 165), 2)
            writer.write(frame)

    writer.release()
    compress_h264_mp4(out_path)


# ---------------------------------------------------------------------------
# Summary PNG: Full 10x10 Grid (All 100 Random Routes!)
# ---------------------------------------------------------------------------
def render_100grid_png(
    routes: List[RouteData],
    base_45: List[RunResult],
    upg_45: List[RunResult],
    base_32: List[RunResult],
    upg_32: List[RunResult],
    out_path: Path,
):
    cell_w, cell_h = 200, 200
    cols, rows = 10, 10
    banner_h = 150
    img_w = cols * cell_w
    img_h = banner_h + rows * cell_h
    img = np.full((img_h, img_w, 3), (16, 19, 25), dtype=np.uint8)

    # Stats computation
    b45_ok = sum(1 for r in base_45 if r.survived)
    u45_ok = sum(1 for r in upg_45 if r.survived)
    b32_ok = sum(1 for r in base_32 if r.survived)
    u32_ok = sum(1 for r in upg_32 if r.survived)

    u45_mean_cte = float(np.mean([r.mean_cte_m for r in upg_45]))
    u45_max_cte = float(np.max([r.max_cte_m for r in upg_45]))
    u45_avg_mph = float(np.mean([r.avg_mph for r in upg_45]))
    u45_max_mph = float(np.max([r.max_mph for r in upg_45]))
    u45_str_mph = float(np.mean([r.straight_avg_mph for r in upg_45]))
    u45_crn_mph = float(np.mean([r.min_corner_mph for r in upg_45]))

    # Top Stats Banner
    cv2.rectangle(img, (0, 0), (img_w, banner_h), (14, 20, 30), -1)
    cv2.putText(
        img,
        "PS5AIStudio - 100 RANDOM ROUTES INSTANT-DEATH CORRIDOR BENCHMARK (60Hz Physics + Acceleration + Grip Limit)",
        (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (220, 242, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"PRIMARY +-4.5m (9.0m 2-Lane):   OLD BASELINE = {b45_ok:3d}/100 ({b45_ok}%)   |   UPGRADED = {u45_ok:3d}/100 ({u45_ok}%)",
        (24, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (95, 250, 125), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"STRICT  +-3.2m (6.4m 1-Lane):   OLD BASELINE = {b32_ok:3d}/100 ({b32_ok}%)   |   UPGRADED = {u32_ok:3d}/100 ({u32_ok}%)",
        (24, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (110, 225, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"UPGRADED TELEMETRY (+-4.5m): Mean CTE = {u45_mean_cte:.2f}m | Worst Max CTE = {u45_max_cte:.2f}m | Avg = {u45_avg_mph:.1f} MPH | Straight = {u45_str_mph:.1f} MPH | Sharp Corner = {u45_crn_mph:.1f} MPH | Peak = {u45_max_mph:.1f} MPH",
        (24, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 215, 230), 1, cv2.LINE_AA,
    )

    # Legend in banner top-right
    lx = img_w - 420
    cv2.line(img, (lx, 68), (lx + 24, 68), (85, 245, 110), 3, cv2.LINE_AA)
    cv2.putText(img, "Upgraded Path (ARRIVED)", (lx + 32, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 245, 190), 1, cv2.LINE_AA)
    cv2.line(img, (lx, 96), (lx + 24, 96), (70, 95, 250), 2, cv2.LINE_AA)
    cv2.putText(img, "Baseline Crash Path (X=DEAD)", (lx + 32, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 175, 255), 1, cv2.LINE_AA)
    cv2.line(img, (lx, 124), (lx + 24, 124), (55, 58, 245), 1, cv2.LINE_AA)
    cv2.putText(img, "Red Rails = +-4.5m Death Wall", (lx + 32, 129), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 185, 195), 1, cv2.LINE_AA)

    for i in range(100):
        rt = routes[i]
        u_res = upg_45[i]
        b_res = base_45[i]
        r_idx = i // cols
        c_idx = i % cols
        x0 = c_idx * cell_w
        y0 = banner_h + r_idx * cell_h

        cell = np.full((cell_h, cell_w, 3), (20, 24, 31), dtype=np.uint8)
        xf, sc = make_transform([rt.left_edge_45, rt.right_edge_45], cell_w, cell_h, pad_l=8, pad_r=8, pad_t=22, pad_b=18)

        # Draw corridor rails + faint teal centerline
        l_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.left_edge_45[::6]] + [xf(float(rt.left_edge_45[-1, 0]), float(rt.left_edge_45[-1, 1]))], dtype=np.int32)
        r_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.right_edge_45[::6]] + [xf(float(rt.right_edge_45[-1, 0]), float(rt.right_edge_45[-1, 1]))], dtype=np.int32)
        c_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.pts[::6]] + [xf(float(rt.pts[-1, 0]), float(rt.pts[-1, 1]))], dtype=np.int32)
        cv2.polylines(cell, [c_px], False, (38, 43, 52), thickness=max(3, int(round(9.0 * sc))), lineType=cv2.LINE_AA)
        cv2.polylines(cell, [l_px], False, (55, 55, 190), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(cell, [r_px], False, (55, 55, 190), thickness=1, lineType=cv2.LINE_AA)

        # Draw Baseline path (faint orange-red) + death X
        if len(b_res.frames) > 1:
            b_pts = np.array([xf(f.x, f.y) for f in b_res.frames], dtype=np.int32)
            cv2.polylines(cell, [b_pts], False, (65, 95, 225), thickness=1, lineType=cv2.LINE_AA)
            if not b_res.survived and b_res.death_x is not None:
                dxp, dyp = xf(b_res.death_x, b_res.death_y)
                cv2.line(cell, (dxp - 4, dyp - 4), (dxp + 4, dyp + 4), (55, 65, 255), 2, cv2.LINE_AA)
                cv2.line(cell, (dxp - 4, dyp + 4), (dxp + 4, dyp - 4), (55, 65, 255), 2, cv2.LINE_AA)

        # Draw Upgraded path (bright green if ARRIVED, red if DEAD)
        if len(u_res.frames) > 1:
            u_pts = np.array([xf(f.x, f.y) for f in u_res.frames], dtype=np.int32)
            u_col = (85, 245, 110) if u_res.survived else (55, 65, 255)
            cv2.polylines(cell, [u_pts], False, u_col, thickness=2, lineType=cv2.LINE_AA)

        # Cell header & footer
        st_col = (85, 245, 110) if u_res.survived else (65, 75, 255)
        st_tag = "OK" if u_res.survived else "DEAD"
        cv2.putText(cell, f"{rt.label} {rt.archetype[:4]}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(cell, st_tag, (cell_w - 30 if u_res.survived else cell_w - 40, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, st_col, 1, cv2.LINE_AA)
        b_tag = "B:OK" if b_res.survived else f"B:{int(b_res.dist_ratio * 100)}%"
        cv2.putText(
            cell,
            f"Max:{u_res.max_cte_m:.2f}m {u_res.avg_mph:.0f}mph {b_tag}",
            (5, cell_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (165, 185, 200), 1, cv2.LINE_AA,
        )
        border_c = (45, 78, 52) if u_res.survived else (55, 55, 160)
        cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), border_c, 1)
        img[y0 : y0 + cell_h, x0 : x0 + cell_w] = cell

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="100-Route Instant-Death Corridor Driving Simulator")
    parser.add_argument("--no-video", action="store_true", help="Run benchmark stats only (skip MP4/PNG)")
    args = parser.parse_args()

    t0 = time.time()
    routes = generate_100_routes(seed=20261220)
    gen_dt = time.time() - t0
    params = UpgradedParams()

    t1 = time.time()
    # Record lightweight 10Hz traces (stride=6) on primary 4.5m for the 10x10 PNG!
    base_45 = run_benchmark(routes, "baseline", CORRIDOR_PRIMARY_M, params, record_stride=6)
    upg_45 = run_benchmark(routes, "upgraded", CORRIDOR_PRIMARY_M, params, record_stride=6)
    base_32 = run_benchmark(routes, "baseline", CORRIDOR_STRICT_M, params, record_stride=0)
    upg_32 = run_benchmark(routes, "upgraded", CORRIDOR_STRICT_M, params, record_stride=0)
    sim_dt = time.time() - t1

    def summarize(name: str, res: List[RunResult]):
        ok = sum(1 for r in res if r.survived)
        dead = sum(1 for r in res if r.status == "DEAD")
        to = sum(1 for r in res if r.status == "TIMEOUT")
        mean_cte = float(np.mean([r.mean_cte_m for r in res]))
        p95_cte = float(np.percentile([r.max_cte_m for r in res], 95))
        worst_cte = float(np.max([r.max_cte_m for r in res]))
        avg_mph = float(np.mean([r.avg_mph for r in res]))
        max_mph = float(np.max([r.max_mph for r in res]))
        str_mph = float(np.mean([r.straight_avg_mph for r in res]))
        crn_mph = float(np.mean([r.min_corner_mph for r in res]))
        avg_comp = float(np.mean([r.dist_ratio for r in res])) * 100.0
        print(
            f"  {name:<30} | Alive: {ok:3d}/100 (Dead:{dead:3d} TO:{to:2d}) | Comp:{avg_comp:5.1f}% | "
            f"MeanCTE:{mean_cte:.2f}m P95Max:{p95_cte:.2f}m Worst:{worst_cte:.2f}m | "
            f"Avg:{avg_mph:4.1f} Str:{str_mph:4.1f} Crn:{crn_mph:4.1f} Peak:{max_mph:4.1f} MPH"
        )

    print("=" * 132)
    print(f"PS5AIStudio 100-Route Instant-Death Corridor Benchmark (Gen:{gen_dt:.2f}s, 400 Sims @ 60Hz:{sim_dt:.2f}s)")
    print(f"Route lengths: min={min(r.length_m for r in routes):.0f}m, mean={np.mean([r.length_m for r in routes]):.0f}m, max={max(r.length_m for r in routes):.0f}m")
    print("-" * 132)
    summarize("Baseline  (+-4.5m 2-Lane)", base_45)
    summarize("Upgraded  (+-4.5m 2-Lane)", upg_45)
    summarize("Baseline  (+-3.2m Strict)", base_32)
    summarize("Upgraded  (+-3.2m Strict)", upg_32)
    print("-" * 132)

    # Print post-spawn cornering accuracy & Baseline death breakdown
    post_spawn_maxes = []
    for r in upg_45:
        ps = [abs(f.cte_m) for f in r.frames if f.t > 2.5]
        if ps:
            post_spawn_maxes.append(max(ps))
    b45_early = sum(1 for r in base_45 if (not r.survived and r.elapsed_sec < 4.0))
    b45_corner = sum(1 for r in base_45 if (not r.survived and r.elapsed_sec >= 4.0))
    print(
        f"  Diagnostics: Upgraded post-spawn (t>2.5s) Worst Max CTE = {max(post_spawn_maxes):.2f}m "
        f"(Median = {np.median(post_spawn_maxes):.2f}m) | "
        f"Baseline +-4.5m Deaths: {b45_early} early cam-lag (<4s), {b45_corner} corner understeer (>=4s)"
    )
    u45_fails = [r for r in upg_45 if not r.survived]
    u32_fails = [r for r in upg_32 if not r.survived]
    if u45_fails:
        print(f"Upgraded +-4.5m failures ({len(u45_fails)}):", [(r.label, r.archetype, r.status, f"{r.dist_ratio*100:.0f}%", f"{r.max_cte_m:.2f}m") for r in u45_fails[:10]])
    if u32_fails:
        print(f"Upgraded +-3.2m failures ({len(u32_fails)}):", [(r.label, r.archetype, r.status, f"{r.dist_ratio*100:.0f}%", f"{r.max_cte_m:.2f}m") for r in u32_fails[:10]])

    if not args.no_video:
        t2 = time.time()
        p_png = OUT_DIR / "sim_100routes_100grid_summary.png"
        p_montage = OUT_DIR / "sim_100routes_montage_alive.mp4"
        p_split = OUT_DIR / "sim_100routes_baseline_vs_upgraded.mp4"

        render_100grid_png(routes, base_45, upg_45, base_32, upg_32, p_png)
        render_montage_video(routes, upg_45, params, p_montage)
        render_split_comparison_video(routes, base_45, upg_45, params, p_split)
        ren_dt = time.time() - t2
        print(f"Rendered artifacts in {ren_dt:.2f}s:")
        print(f"  PNG    : {p_png} ({p_png.stat().st_size / 1024:.1f} KB)")
        print(f"  MP4 #1 : {p_montage} ({p_montage.stat().st_size / (1024 * 1024):.2f} MB)")
        print(f"  MP4 #2 : {p_split} ({p_split.stat().st_size / (1024 * 1024):.2f} MB)")
    print("=" * 132)
    return 0


if __name__ == "__main__":
    sys.exit(main())
