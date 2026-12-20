#!/usr/bin/env python3
"""
PS5AIStudio — Strict 1.0-Second Visibility ("Blind Fog-of-War") Driving Simulator.

Demonstrates how a real-world driving controller operates when it does NOT have the
full map and can ONLY observe the next 1.0 second of route centerline ahead:

    d_vis = max(7.0, v_obs * 1.0)   [meters]

Physics & Benchmark Parity (100% identical to `sim_100_routes_15hz_inertia.py`):
  - 60 Hz full-inertia RWD dynamic bicycle physics (240 Hz substeps, m=1550 kg,
    Iz=2600 kg*m^2, Pacejka-like tires + Kamm friction circle + weight transfer,
    tau_throttle=0.25s, tau_brake=0.16s, tau_steer=0.16s, tau_cam=0.65s)
  - 15 Hz Zero-Order-Hold controller execution (66.7 ms hold)
  - 133.3 ms (8-frame) end-to-end Remote Play transport latency FIFO
  - 0.60 m minimap quantization + 1.5 deg player arrow CV noise
  - Exact same 100 random procedural routes (seed=20261220, 358–1093 m:
    blind 90 deg city turns, S-chicanes, hairpins, sweepers, mixed)
  - Strict instant-death corridor: +/-3.2 m (6.4 m 1-lane) & +/-4.5 m (9.0 m 2-lane)

Strict Fog-of-War Architectural Isolation:
  At each 15 Hz tick, the sensor extracts ONLY quantized minimap body-frame points
  within forward arc length [0, d_vis] (plus 2m under the rear axle for local CTE).
  Controllers receive ONLY this short 1.0-second strip — ZERO access to `RouteData`,
  ZERO access to any point beyond `d_vis`, ZERO access to upcoming turn lists!

Compares 2 Controllers Side-by-Side on All 100 Random Routes:
  - Controller A (Naive 1s Blind — Overdriving Visibility Horizon):
      Full-map 15 Hz controller's 12.2 m/s (27.3 MPH) target speed forced onto the
      1.0s blind strip -> stopping distance (~18.2 m) vastly exceeds 1.0s sightline
      (~12.2 m) -> crashes on blind 90 deg turns & hairpins!
  - Controller B (Horizon-Safe 1s Blind — Stopping-Distance Bounded + Tip Watcher):
      1. Visibility-Horizon Speed Theorem: caps cruise speed `v_vis_max` (~8.2-8.4 m/s)
         so stopping from `v` to worst-case blind hairpin (`v_corner = 4.2 m/s`) fits
         strictly inside `d_vis = max(7.0, v * 1.0)` including 133ms+hydraulic lag!
      2. Horizon-Edge Curvature & Tip-Tangent Watcher: inspects the outermost visible
         tip (`0.60*d_vis .. 1.0*d_vis`) of the 1.0s strip and immediately drops speed
         + triggers proactive L2 braking the instant the tip begins to bend!
      3. Visibility-Clamped Smith Predictor + Pure Pursuit + Stanley CTE + Yaw Damping.

Visual Proof Artifacts (`logs/tuning_proofs/`):
  - `sim_1sec_blind_horizon_comparison.mp4` (1280x720, 30fps, avc1, ~30s split-screen
    with vivid Fog-of-War radar ring, glowing 1.0s cyan strip, live d_stop vs d_vis bars)
  - `sim_1sec_blind_horizon_100grid.png` (high-res 10x10 100-route comparison grid)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sim_100_routes_corridor_death import (
    CORRIDOR_PRIMARY_M,
    CORRIDOR_STRICT_M,
    MPS_TO_MPH,
    RouteData,
    clamp,
    compress_h264_mp4,
    draw_car_body,
    draw_r2_l2_bar,
    generate_100_routes,
    make_transform,
    project_to_route,
    sample_point_at_s,
    world_to_minimap_quantized,
    wrap_angle,
)
from sim_100_routes_15hz_inertia import (
    A_MAX_BRAKE,
    A_MAX_ENGINE,
    ARROW_NOISE_DEG,
    ARROW_NOISE_RAD,
    CMD_DELAY_FRAMES,
    CTRL_HZ,
    CTRL_STRIDE,
    DRAG_AERO,
    DRAG_ROLL,
    DT_CTRL,
    DT_PHYS,
    I_Z,
    K_US_MODEL,
    MASS_KG,
    MAX_WHEEL_RAD,
    MU_G_CAP,
    OBS_DELAY_FRAMES,
    PHYS_HZ,
    TAU_BRAKE_S,
    TAU_STEER_S,
    TAU_THROTTLE_S,
    TOTAL_DELAY_S,
    V_MAX_ENGINE,
    WHEELBASE_M,
    DelayedObs,
    _menger_curvature,
    _rotate_2d,
    _signed_curvature,
    step_dynamic_vehicle,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "logs" / "tuning_proofs"

# Strict 1.0-second visibility horizon constants
VIS_HORIZON_S = 1.0
VIS_MIN_M = 7.0
STRIP_DS_M = 0.5


# ---------------------------------------------------------------------------
# Strict 1.0-Second Visibility Strip Packet (ONLY data the AI can see!)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VisibleStrip1s:
    """
    Strictly bounded 1.0-second forward visibility packet in delayed car body frame.
    Contains ZERO map points beyond `d_vis` and ZERO reference to `RouteData`.
    """
    d_vis_m: float                        # max(7.0, v_obs * 1.0)
    s_rels: Tuple[float, ...]             # relative arc offsets from obs.s_curr in [-2.0, d_vis_eff]
    pts_b: Tuple[Tuple[float, float], ...]  # quantized minimap points rotated into delayed car body frame
    s_end_rel: float                      # actual furthest visible forward arc length (<= d_vis_m)


def extract_1sec_visible_strip(
    route: RouteData,
    obs: DelayedObs,
    v_obs: float,
) -> VisibleStrip1s:
    """
    Fog-of-War Sensor: extracts ONLY centerline points within forward arc length
    d_vis = max(7.0, v_obs * 1.0) meters ahead of obs.s_curr (plus -2.0m under axle
    for local road tangent/CTE). Strictly enforces zero visibility beyond d_vis!
    """
    d_vis = max(VIS_MIN_M, v_obs * VIS_HORIZON_S)
    rem = max(0.0, route.length_m - obs.s_curr)
    s_end_rel = min(d_vis, rem)

    s_start_rel = -min(2.0, obs.s_curr)
    n_steps = max(2, int(math.ceil((s_end_rel - s_start_rel) / STRIP_DS_M)))

    s_rels: List[float] = []
    pts_b: List[Tuple[float, float]] = []
    for i in range(n_steps + 1):
        s_rel = s_start_rel + (s_end_rel - s_start_rel) * (i / n_steps)
        s_q = clamp(obs.s_curr + s_rel, 0.0, route.length_m)
        wx, wy = sample_point_at_s(route, s_q)
        xmm, ymm = world_to_minimap_quantized(wx, wy, obs.x, obs.y, obs.cam_yaw)
        bx, by = _rotate_2d(xmm, ymm, -obs.arrow_rad)
        s_rels.append(s_rel)
        pts_b.append((bx, by))

    return VisibleStrip1s(
        d_vis_m=d_vis,
        s_rels=tuple(s_rels),
        pts_b=tuple(pts_b),
        s_end_rel=s_end_rel,
    )


def _sample_strip_body_pt(strip: VisibleStrip1s, s_rel_query: float) -> Tuple[float, float]:
    """
    Linearly interpolate a body-frame point strictly inside the 1.0-second visible strip.
    Queries beyond `strip.s_end_rel` are hard-clamped to the visible tip!
    """
    s_rels = strip.s_rels
    pts = strip.pts_b
    if s_rel_query <= s_rels[0]:
        return pts[0]
    if s_rel_query >= s_rels[-1]:
        return pts[-1]
    # Uniformly spaced between s_rels[0] and s_rels[-1]
    span = s_rels[-1] - s_rels[0]
    if span < 1e-6:
        return pts[-1]
    u = ((s_rel_query - s_rels[0]) / span) * (len(s_rels) - 1)
    idx = int(u)
    if idx >= len(s_rels) - 1:
        return pts[-1]
    frac = u - idx
    p0 = pts[idx]
    p1 = pts[idx + 1]
    return (p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac)


# ---------------------------------------------------------------------------
# Visibility-Horizon Speed Theorem (Closed-Form Analytical Solution)
# ---------------------------------------------------------------------------
def compute_visibility_horizon_speed_cap(
    t_vis_s: float = 1.0,
    t_lag_s: float = 0.30,
    a_brk_safe: float = 4.5,
    v_corner_worst: float = 4.2,
    d_sense_reserve_m: float = 0.25,
) -> float:
    """
    Solve the Visibility-Horizon Speed Theorem for maximum safe cruise speed v_vis_max:

        v * t_lag + (v^2 - v_corner_worst^2) / (2 * a_brk_safe) + d_sense_reserve <= v * t_vis

    Rearranging into a quadratic in v:
        v^2 - 2 * a_brk_safe * (t_vis - t_lag) * v - (v_corner_worst^2 - 2 * a_brk_safe * d_sense_reserve) <= 0

    With t_vis=1.0s, t_lag=0.30s, a_brk_safe=4.5 m/s^2, v_corner=4.2 m/s, d_sense=0.0m:
        v_vis_max = 8.40 m/s (~18.8 MPH) exactly!
    With d_sense=0.25m (tip curvature detection margin):
        v_vis_max = 8.21 m/s (~18.4 MPH).
    """
    b = 2.0 * a_brk_safe * max(0.05, t_vis_s - t_lag_s)
    c = v_corner_worst * v_corner_worst - 2.0 * a_brk_safe * d_sense_reserve_m
    disc = max(0.0, b * b + 4.0 * c)
    return max(v_corner_worst, 0.5 * (b + math.sqrt(disc)))


def compute_corner_stopping_distance(
    v_mps: float,
    t_lag_s: float = 0.30,
    a_brk_safe: float = 4.5,
    v_corner_worst: float = 4.2,
) -> float:
    """
    Exact stopping distance required to decelerate from current speed `v_mps` down to
    a surprise worst-case blind hairpin speed `v_corner_worst = 4.2 m/s`, accounting
    for Remote Play + ZOH + brake hydraulic lag `t_lag_s = 0.30 s`.
    """
    if v_mps <= v_corner_worst:
        return v_mps * t_lag_s
    return v_mps * t_lag_s + (v_mps * v_mps - v_corner_worst * v_corner_worst) / (2.0 * a_brk_safe)


# ---------------------------------------------------------------------------
# Controller Parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Blind1sParams:
    # Smith Predictor horizon (133ms lag + half of 67ms ZOH = 0.167s)
    t_pred_s: float = 0.17

    # Visibility-Horizon Speed Theorem parameters
    v_naive_cruise_mps: float = 12.2         # Full-map 15Hz cruise target (~27.3 MPH) used by Naive 1s
    v_corner_worst_mps: float = 4.2          # Worst-case blind hairpin / 90 deg apex speed (~9.4 MPH)
    t_lag_brake_s: float = 0.30              # 133ms lag + ZOH + hydraulic spool-up reserve
    a_brk_safe: float = 4.5                  # Conservative planned braking decel (inside 10.5 m/s^2)
    d_sense_reserve_m: float = 0.25          # Tip bend detection buffer -> v_vis_max = 8.21 m/s
    a_lat_safe: float = 2.4                  # Planned lateral accel cap (conservative inside 7.8)

    # Tip-Curvature & Tangent Watcher thresholds (tuned for 0.60m minimap quantization!)
    kappa_deadband: float = 0.014            # 1/m quantization noise floor on short chords
    tip_angle_deadband_rad: float = 0.14     # rad (~8 deg) tangent deflection deadband at strip tip
    tip_kappa_gain: float = 1.25             # Proactive curvature safety factor on outermost tip bend
    k_cte_spd: float = 0.18
    k_hdg_spd: float = 0.85

    # Longitudinal Acceleration -> Inverse R2/L2 Model
    kp_v_accel: float = 2.15                 # Crisp speed response for short 1.0s reaction window
    a_accel_max_cmd: float = 3.4             # Smooth RWD launch without wheelspin
    a_decel_max_cmd: float = 9.0             # Strong L2 braking authority when tip bends!
    k_lead_thr: float = 0.35
    k_lead_brk: float = 0.55                 # Stronger brake hydraulic lead for blind corner entry
    brake_deadband: float = 0.22

    # Steering (Visibility-Clamped Pure Pursuit + Stanley CTE + Yaw-Inertia Damping)
    near_base_m: float = 3.8
    near_v_gain: float = 0.44
    near_min_m: float = 5.0
    near_max_m: float = 9.5                  # Also strictly clamped <= 0.94 * d_vis
    pp_gain: float = 0.96
    k_cte: float = 1.72
    v_soft: float = 3.5
    cte_ema: float = 0.65
    k_yaw_damp: float = 0.12
    k_dtheta: float = 0.05
    steer_slew_per_sec: float = 5.0          # Units/s -> 0.333 per 15Hz tick


# ---------------------------------------------------------------------------
# Telemetry Frame & Run Result
# ---------------------------------------------------------------------------
@dataclass
class BlindSimFrame:
    t: float
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    speed: float
    yaw_rate: float
    steer_rad: float
    cam_yaw: float
    a_long: float
    slip_deg: float
    cte_m: float
    s_prog: float
    lx: int
    r2: int
    l2: int
    v_target: float
    d_vis_m: float
    d_stop_m: float
    kappa_tip: float
    tip_alert: bool


@dataclass
class BlindRunResult:
    route_id: int
    label: str
    archetype: str
    controller: str                          # "naive_1s" or "safe_1s"
    half_width_m: float
    status: str                              # "ARRIVED", "DEAD", "TIMEOUT"
    survived: bool
    elapsed_sec: float
    dist_ratio: float
    mean_cte_m: float
    max_cte_m: float
    avg_mph: float
    max_mph: float
    straight_avg_mph: float
    min_corner_mph: float
    peak_slip_deg: float
    brake_active_pct: float
    overdrive_pct: float                     # % of time d_stop > d_vis!
    max_overdrive_m: float                   # max(d_stop - d_vis)
    death_x: Optional[float]
    death_y: Optional[float]
    frames: List[BlindSimFrame]


# ---------------------------------------------------------------------------
# Pure 1.0-Second Blind Controllers (NO ACCESS to RouteData!)
# ---------------------------------------------------------------------------
def _compute_naive_1s_control(
    strip: VisibleStrip1s,
    v_pred: float,
    yaw_rate_pred: float,
    pa_eng: float,
    pa_brk: float,
    px_b: float,
    py_b: float,
    pyaw_b: float,
    ds_pred: float,
    ctrl_ticks: int,
    cte_filt: float,
    prev_theta_pred: float,
    dtheta_filt: float,
    prev_steer_norm: float,
    p: Blind1sParams,
) -> Tuple[int, int, int, float, float, bool, float, float, float, float]:
    """
    Controller A (Naive 1s Blind — Overdriving Visibility Horizon):
    Literally the EXACT proven full-map 15 Hz controller (`Inertia15HzParams`,
    12.2 m/s cruise, ds_curv = 5.5 m multi-horizon scan) from
    `sim_100_routes_15hz_inertia.py`, forced to operate strictly on the 1.0-second
    visible strip (`s_c + ds_curv <= strip.s_end_rel`).
    Because it assumes full-map lookahead and cruises at 12.2 m/s (d_stop ~ 18.2m >
    d_vis = 12.2m), it cannot see blind corners early enough and overdrives its sightline!
    """
    def to_pred_body(bx: float, by: float) -> Tuple[float, float]:
        return _rotate_2d(bx - px_b, by - py_b, -pyaw_b)

    d_avail_strip = max(1.0, strip.s_end_rel - ds_pred)

    # Exact full-map scan_dists & ds_curv=5.5m from Inertia15HzParams,
    # strictly skipping any sample beyond the 1.0-second visible strip!
    scan_dists = (0.0, 5.0, 10.0, 16.0, 22.0, 30.0, 39.0, 49.0)
    ds_curv = 5.5
    v_plan = p.v_naive_cruise_mps
    kappa_max = 0.0
    kappa_near_signed = 0.0

    for idx_d, d_ahead in enumerate(scan_dists):
        s_c = ds_pred + d_ahead
        if s_c + ds_curv > strip.s_end_rel or (s_c - ds_curv) < strip.s_rels[0]:
            continue
        p0 = _sample_strip_body_pt(strip, s_c - ds_curv)
        p1 = _sample_strip_body_pt(strip, s_c)
        p2 = _sample_strip_body_pt(strip, s_c + ds_curv)
        k_signed = _signed_curvature(p0, p1, p2)
        k_abs = abs(k_signed)
        if idx_d == 1:
            kappa_near_signed = k_signed
        if k_abs > kappa_max:
            kappa_max = k_abs

        k_eff = max(0.0, k_abs - 0.008)
        if k_eff > 1e-4:
            v_corner_i = clamp(math.sqrt(2.5 / k_eff), p.v_corner_worst_mps, p.v_naive_cruise_mps)
            d_brk = max(0.0, d_ahead - v_pred * p.t_lag_brake_s)
            v_entry_i = math.sqrt(v_corner_i * v_corner_i + 2.0 * p.a_brk_safe * d_brk)
            if v_entry_i < v_plan:
                v_plan = v_entry_i

    # Pure Pursuit lookahead strictly clamped inside the 1.0s visible strip
    L_near = clamp(4.4 + 0.48 * v_pred, 6.0, 12.2)
    L_near = min(L_near, max(2.5, d_avail_strip))
    near_b = _sample_strip_body_pt(strip, min(strip.s_end_rel, ds_pred + L_near))
    nx_p, ny_p = to_pred_body(near_b[0], near_b[1])
    theta_near_pred = math.atan2(ny_p, nx_p)
    ld_pred = max(3.5, math.hypot(nx_p, ny_p))

    # Local CTE strictly from visible strip around ds_pred
    r0_b = _sample_strip_body_pt(strip, ds_pred - 2.0)
    r1_b = _sample_strip_body_pt(strip, min(strip.s_end_rel, ds_pred + min(4.0, d_avail_strip)))
    r0_px, r0_py = to_pred_body(r0_b[0], r0_b[1])
    r1_px, r1_py = to_pred_body(r1_b[0], r1_b[1])
    tbx, tby = r1_px - r0_px, r1_py - r0_py
    tnorm = math.hypot(tbx, tby)
    if tnorm > 0.2:
        tbx /= tnorm
        tby /= tnorm
        cte_raw = (-r0_px) * (-tby) + (-r0_py) * tbx
    else:
        cte_raw = -r0_py
    cte_filt = cte_raw if ctrl_ticks == 0 else ((1.0 - p.cte_ema) * cte_filt + p.cte_ema * cte_raw)

    err_denom = 1.0 + 0.70 * (abs(theta_near_pred) ** 1.4) + 0.16 * (abs(cte_filt) ** 1.5)
    v_target = max(p.v_corner_worst_mps, v_plan / err_denom)

    delta_pp = 0.94 * math.atan2(2.0 * WHEELBASE_M * math.sin(theta_near_pred), ld_pred)
    delta_stanley = -math.atan2(1.65 * cte_filt, v_pred + 3.8)
    r_path_ref = clamp(v_pred * kappa_near_signed, -1.2, 1.2)
    delta_yaw_damp = -0.12 * (yaw_rate_pred - r_path_ref)

    raw_dtheta = wrap_angle(theta_near_pred - prev_theta_pred) / DT_CTRL if ctrl_ticks > 0 else 0.0
    dtheta_filt = 0.75 * dtheta_filt + 0.25 * clamp(raw_dtheta, -5.0, 5.0)
    delta_dtheta = 0.05 * dtheta_filt

    delta_total = clamp(delta_pp + delta_stanley + delta_yaw_damp + delta_dtheta, -MAX_WHEEL_RAD, MAX_WHEEL_RAD)
    target_steer_norm = clamp(-delta_total / MAX_WHEEL_RAD, -1.0, 1.0)
    max_step = 4.6 * DT_CTRL
    steer_norm = clamp(target_steer_norm, prev_steer_norm - max_step, prev_steer_norm + max_step)
    lx_cmd = int(round(steer_norm * 32767.0))

    # Inverse R2 / L2 longitudinal model (identical to Inertia15HzParams)
    a_cmd = clamp(1.80 * (v_target - v_pred), -8.0, 3.5)
    a_drag_pred = -(DRAG_ROLL + DRAG_AERO * v_pred * v_pred) if v_pred > 0.05 else 0.0
    a_net_req = a_cmd - a_drag_pred

    if a_net_req < -0.28 and v_pred > 0.8:
        r2_cmd = 0
        a_brk_req = -a_net_req
        a_brk_cmd = a_brk_req + 0.45 * (a_brk_req - pa_brk)
        l2_cmd = int(round(clamp(255.0 * a_brk_cmd / A_MAX_BRAKE, 0.0, 255.0)))
    elif a_net_req > 0.0:
        l2_cmd = 0
        a_eng_cap = max(0.8, A_MAX_ENGINE * max(0.05, 1.0 - (min(v_pred, V_MAX_ENGINE) / V_MAX_ENGINE) ** 1.4))
        a_eng_cmd = a_net_req + 0.35 * (a_net_req - pa_eng)
        r2_cmd = int(round(clamp(255.0 * a_eng_cmd / a_eng_cap, 0.0, 255.0)))
    else:
        r2_cmd = 0
        l2_cmd = 0

    tip_alert = (kappa_max > 0.045)
    return lx_cmd, r2_cmd, l2_cmd, v_target, kappa_max, tip_alert, cte_filt, theta_near_pred, dtheta_filt, steer_norm


def _fit_strip_quadratic_curvature(
    s_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    s_eval: float,
) -> Tuple[float, float]:
    """
    Fit degree-2 parametric polynomials x(u), y(u) over quantized strip samples to
    suppress 0.60m minimap grid noise while accurately estimating curvature & tangent
    right at the outermost visible tip `s_eval`.
    Returns (signed_kappa, tangent_angle_rad).
    """
    if len(s_arr) < 4:
        return 0.0, 0.0
    u = s_arr - s_eval
    # Vandermonde [1, u, u^2]
    A = np.column_stack([np.ones_like(u), u, u * u])
    # Fast normal equations with tiny ridge for numerical safety
    AtA = A.T @ A
    AtA[1, 1] += 1e-6
    AtA[2, 2] += 1e-6
    cx = np.linalg.solve(AtA, A.T @ x_arr)
    cy = np.linalg.solve(AtA, A.T @ y_arr)
    # At u = 0 (i.e. s = s_eval): x' = cx[1], x'' = 2*cx[2]; y' = cy[1], y'' = 2*cy[2]
    dx, ddx = float(cx[1]), 2.0 * float(cx[2])
    dy, ddy = float(cy[1]), 2.0 * float(cy[2])
    spd2 = dx * dx + dy * dy
    if spd2 < 1e-4:
        return 0.0, 0.0
    kappa = (dx * ddy - dy * ddx) / (spd2 ** 1.5)
    ang = math.atan2(dy, dx)
    return clamp(kappa, -0.30, 0.30), ang


def _compute_horizon_safe_1s_control(
    strip: VisibleStrip1s,
    v_pred: float,
    yaw_rate_pred: float,
    pa_eng: float,
    pa_brk: float,
    px_b: float,
    py_b: float,
    pyaw_b: float,
    ds_pred: float,
    ctrl_ticks: int,
    cte_filt: float,
    prev_theta_pred: float,
    dtheta_filt: float,
    prev_steer_norm: float,
    tip_kappa_filt: float,
    p: Blind1sParams,
) -> Tuple[int, int, int, float, float, bool, float, float, float, float, float]:
    """
    Controller B (Horizon-Safe 1s Blind — Stopping-Distance Bounded + Horizon-Edge Watcher):
    Operates strictly on the 1.0-second visible strip `strip`:
      1. Enforces the Visibility-Horizon Speed Theorem (`v_vis_max ~ 8.18-8.40 m/s`) so
         stopping from cruise speed to a worst-case surprise blind hairpin (`4.2 m/s`)
         fits strictly inside `d_vis = max(7.0, v * 1.0)`.
      2. Least-Squares Denoised Horizon-Edge Curvature & Tip-Tangent Watcher: fits
         parametric quadratics across the visible strip & outermost tip
         (`0.45*d_vis .. 1.0*d_vis`), completely rejecting 0.60m quantization jitter on
         straights while instantly detecting blind 90 deg / hairpin bends at the tip!
      3. Visibility-Clamped Smith Predictor + Pure Pursuit + Stanley CTE + Yaw Damping.
    """
    def to_pred_body(bx: float, by: float) -> Tuple[float, float]:
        return _rotate_2d(bx - px_b, by - py_b, -pyaw_b)

    # 1. Exact Visibility-Horizon Speed Theorem ceiling
    v_vis_max = compute_visibility_horizon_speed_cap(
        t_vis_s=VIS_HORIZON_S,
        t_lag_s=p.t_lag_brake_s,
        a_brk_safe=p.a_brk_safe,
        v_corner_worst=p.v_corner_worst_mps,
        d_sense_reserve_m=p.d_sense_reserve_m,
    )
    v_plan = v_vis_max

    d_avail = max(1.5, strip.s_end_rel - ds_pred)

    # 2. Least-Squares Denoised Horizon-Edge Curvature & Tip-Tangent Watcher
    s_np = np.asarray(strip.s_rels, dtype=np.float64)
    pts_np = np.asarray(strip.pts_b, dtype=np.float64)
    x_np = pts_np[:, 0]
    y_np = pts_np[:, 1]

    # Full-strip denoised quadratic fit (evaluated at near car AND at outermost visible tip!)
    k_near_signed, ang_near_fit = _fit_strip_quadratic_curvature(s_np, x_np, y_np, ds_pred)
    k_mid_signed, _ = _fit_strip_quadratic_curvature(s_np, x_np, y_np, ds_pred + 0.50 * d_avail)
    k_tip_full, ang_tip_fit = _fit_strip_quadratic_curvature(s_np, x_np, y_np, strip.s_end_rel)

    # Outermost tip sub-window [0.35*d_vis .. 1.0*d_vis] fit — detects blind corner entry at tip!
    tip_mask = s_np >= (ds_pred + 0.30 * d_avail)
    if int(np.sum(tip_mask)) >= 5:
        k_outer_tip, ang_outer_tip = _fit_strip_quadratic_curvature(
            s_np[tip_mask], x_np[tip_mask], y_np[tip_mask], strip.s_end_rel
        )
    else:
        k_outer_tip, ang_outer_tip = k_tip_full, ang_tip_fit

    # Base-to-Tip fitted tangent deflection across the 1.0s strip
    d_ang_tip = abs(wrap_angle(ang_outer_tip - ang_near_fit))
    k_tan_tip = 0.0
    if d_ang_tip > p.tip_angle_deadband_rad:
        k_tan_tip = (d_ang_tip - 0.5 * p.tip_angle_deadband_rad) / max(2.5, 0.85 * d_avail)

    # Combine smoothed full-strip curvature, tangent bend, and outer-tip curvature
    k_tip_raw = max(
        abs(k_mid_signed),
        abs(k_tip_full),
        k_tan_tip,
        min(abs(k_outer_tip), 1.50 * max(abs(k_tip_full), k_tan_tip) + 0.015),
    )

    # Asymmetric fast-attack / smooth-release filter
    if k_tip_raw > tip_kappa_filt:
        tip_kappa_filt = 0.25 * tip_kappa_filt + 0.75 * k_tip_raw
    else:
        tip_kappa_filt = 0.75 * tip_kappa_filt + 0.25 * k_tip_raw

    kappa_tip = max(abs(k_mid_signed), k_tan_tip, tip_kappa_filt)

    # Speed planning strictly inside the 1.0-second visible strip:
    # A) Current near curvature -> car must already be at safe corner speed
    k_near_eff = max(0.0, abs(k_near_signed) - p.kappa_deadband)
    if k_near_eff > 1e-4:
        v_near = clamp(math.sqrt(p.a_lat_safe / k_near_eff), p.v_corner_worst_mps, v_vis_max)
        v_plan = min(v_plan, v_near)

    # B) Horizon-Edge Tip Watcher -> proactive L2 braking BEFORE reaching the blind bend!
    k_tip_eff = max(0.0, kappa_tip - p.kappa_deadband)
    tip_alert = False
    if k_tip_eff > 0.012:
        k_pred_apex = p.tip_kappa_gain * k_tip_eff
        v_c_tip = clamp(math.sqrt(p.a_lat_safe / k_pred_apex), p.v_corner_worst_mps, v_vis_max)
        d_brk_tip = max(0.0, 0.45 * d_avail - v_pred * p.t_lag_brake_s)
        v_entry_tip = math.sqrt(v_c_tip * v_c_tip + 2.0 * p.a_brk_safe * d_brk_tip)
        if v_entry_tip < v_plan:
            v_plan = v_entry_tip
        if v_c_tip < v_vis_max - 0.8:
            tip_alert = True

    # Extra guard: if tip point deviates > 22 deg from car heading or tangent bends > 24 deg
    p_tip = strip.pts_b[-1]
    tip_p = to_pred_body(p_tip[0], p_tip[1])
    theta_tip_body = abs(math.atan2(tip_p[1], max(0.5, tip_p[0])))
    if theta_tip_body > 0.38 or d_ang_tip > 0.42:
        tip_alert = True
        v_plan = min(v_plan, p.v_corner_worst_mps + 0.9)

    # 3. Visibility-Clamped Pure Pursuit + Stanley CTE + Yaw-Inertia Damping
    L_near = clamp(p.near_base_m + p.near_v_gain * v_pred, p.near_min_m, p.near_max_m)
    L_near = min(L_near, max(2.5, 0.94 * d_avail))
    near_b = _sample_strip_body_pt(strip, min(strip.s_end_rel, ds_pred + L_near))
    nx_p, ny_p = to_pred_body(near_b[0], near_b[1])
    theta_near_pred = math.atan2(ny_p, nx_p)
    ld_pred = max(3.5, math.hypot(nx_p, ny_p))

    # Predicted CTE strictly from visible strip around ds_pred
    r0_b = _sample_strip_body_pt(strip, ds_pred - 2.0)
    r1_b = _sample_strip_body_pt(strip, min(strip.s_end_rel, ds_pred + min(3.8, d_avail)))
    r0_px, r0_py = to_pred_body(r0_b[0], r0_b[1])
    r1_px, r1_py = to_pred_body(r1_b[0], r1_b[1])
    tbx, tby = r1_px - r0_px, r1_py - r0_py
    tnorm = math.hypot(tbx, tby)
    if tnorm > 0.2:
        tbx /= tnorm
        tby /= tnorm
        cte_raw = (-r0_px) * (-tby) + (-r0_py) * tbx
    else:
        cte_raw = -r0_py
    cte_filt = cte_raw if ctrl_ticks == 0 else ((1.0 - p.cte_ema) * cte_filt + p.cte_ema * cte_raw)

    err_denom = 1.0 + p.k_hdg_spd * (abs(theta_near_pred) ** 1.35) + p.k_cte_spd * (abs(cte_filt) ** 1.5)
    v_target = max(p.v_corner_worst_mps, v_plan / err_denom)

    delta_pp = p.pp_gain * math.atan2(2.0 * WHEELBASE_M * math.sin(theta_near_pred), ld_pred)
    delta_stanley = -math.atan2(p.k_cte * cte_filt, v_pred + p.v_soft)
    r_path_ref = clamp(v_pred * k_near_signed, -1.2, 1.2)
    delta_yaw_damp = -p.k_yaw_damp * (yaw_rate_pred - r_path_ref)

    raw_dtheta = wrap_angle(theta_near_pred - prev_theta_pred) / DT_CTRL if ctrl_ticks > 0 else 0.0
    dtheta_filt = 0.75 * dtheta_filt + 0.25 * clamp(raw_dtheta, -5.0, 5.0)
    delta_dtheta = p.k_dtheta * dtheta_filt

    delta_total = clamp(delta_pp + delta_stanley + delta_yaw_damp + delta_dtheta, -MAX_WHEEL_RAD, MAX_WHEEL_RAD)
    target_steer_norm = clamp(-delta_total / MAX_WHEEL_RAD, -1.0, 1.0)
    max_step = p.steer_slew_per_sec * DT_CTRL
    steer_norm = clamp(target_steer_norm, prev_steer_norm - max_step, prev_steer_norm + max_step)
    lx_cmd = int(round(steer_norm * 32767.0))

    # 4. Longitudinal Acceleration -> Inverse R2/L2 Model
    a_cmd = clamp(p.kp_v_accel * (v_target - v_pred), -p.a_decel_max_cmd, p.a_accel_max_cmd)
    a_drag_pred = -(DRAG_ROLL + DRAG_AERO * v_pred * v_pred) if v_pred > 0.05 else 0.0
    a_net_req = a_cmd - a_drag_pred

    if a_net_req < -p.brake_deadband and v_pred > 0.8:
        r2_cmd = 0
        a_brk_req = -a_net_req
        a_brk_cmd = a_brk_req + p.k_lead_brk * (a_brk_req - pa_brk)
        l2_cmd = int(round(clamp(255.0 * a_brk_cmd / A_MAX_BRAKE, 0.0, 255.0)))
    elif a_net_req > 0.0:
        l2_cmd = 0
        a_eng_cap = max(0.8, A_MAX_ENGINE * max(0.05, 1.0 - (min(v_pred, V_MAX_ENGINE) / V_MAX_ENGINE) ** 1.4))
        a_eng_cmd = a_net_req + p.k_lead_thr * (a_net_req - pa_eng)
        r2_cmd = int(round(clamp(255.0 * a_eng_cmd / a_eng_cap, 0.0, 255.0)))
    else:
        r2_cmd = 0
        l2_cmd = 0

    return (
        lx_cmd, r2_cmd, l2_cmd, v_target, kappa_tip, tip_alert,
        cte_filt, theta_near_pred, dtheta_filt, steer_norm, tip_kappa_filt,
    )


# ---------------------------------------------------------------------------
# Closed-Loop 1.0-Second Blind Simulator Runner
# ---------------------------------------------------------------------------
def simulate_route_1s_blind(
    route: RouteData,
    controller: str,                         # "naive_1s" or "safe_1s"
    half_width_m: float,
    params: Blind1sParams = Blind1sParams(),
    record_stride: int = 0,                  # 0 = stats only; 2 = 30 Hz frames
) -> BlindRunResult:
    # Full 10-state dynamic vehicle (100% identical initial conditions to sim_100_routes_15hz_inertia.py)
    x = route.spawn_x
    y = route.spawn_y
    yaw = route.spawn_yaw
    vx = 0.0
    vy = 0.0
    yaw_rate = 0.0
    delta_wheel = 0.0
    a_eng = 0.0
    a_brk = 0.0
    cam_yaw = route.spawn_cam_yaw

    hint_idx = 0
    prev_s_true = 0.0

    # Deterministic CV arrow noise (sigma = 1.5 deg)
    noise_rng = np.random.default_rng(30000 + route.route_id * 43 + (1 if controller == "safe_1s" else 0))

    # Remote Play FIFO delay queues (8 physics frames total = 133.3 ms)
    obs_queue: Deque[DelayedObs] = collections.deque()
    cmd_queue: Deque[Tuple[int, int, int]] = collections.deque([(0, 0, 0)] * CMD_DELAY_FRAMES)

    # Zero-Order Hold command registers (updated ONLY at 15 Hz)
    lx_hold, r2_hold, l2_hold = 0, 0, 0
    v_target_hold = 0.0
    d_vis_hold = VIS_MIN_M
    d_stop_hold = 0.0
    kappa_tip_hold = 0.0
    tip_alert_hold = False

    # Internal inertial observer & Smith Predictor history
    prev_s_obs = 0.0
    v_est = 0.0
    est_a_eng = 0.0
    est_a_brk = 0.0
    est_delta = 0.0
    est_yaw_rate = 0.0
    cte_filt = 0.0
    prev_theta_pred = 0.0
    dtheta_filt = 0.0
    prev_steer_norm = 0.0
    tip_kappa_filt = 0.0
    ctrl_ticks = 0
    cmd_hist: Deque[Tuple[int, int, int]] = collections.deque([(0, 0, 0), (0, 0, 0)], maxlen=4)

    max_time = max(160.0, route.length_m / 1.5)
    max_ticks = int(max_time * PHYS_HZ)

    cte_sum = 0.0
    cte_max = 0.0
    v_sum = 0.0
    v_max_seen = 0.0
    straight_v_sum = 0.0
    straight_ticks = 0
    corner_v_min = 999.0
    peak_slip_deg = 0.0
    brake_ticks = 0
    overdrive_ticks = 0
    max_overdrive_m = 0.0
    ticks = 0
    a_long_last = 0.0

    status = "TIMEOUT"
    death_x: Optional[float] = None
    death_y: Optional[float] = None
    frames: List[BlindSimFrame] = []

    for tick in range(max_ticks):
        t = tick * DT_PHYS
        hint_idx, s_curr, cte_true, proj_x, proj_y = project_to_route(x, y, route, hint_idx)
        abs_cte = abs(cte_true)
        speed = math.hypot(vx, vy)
        slip_deg = math.degrees(math.atan2(vy, max(vx, 0.5))) if vx > 1.0 else 0.0

        ticks += 1
        cte_sum += abs_cte
        if abs_cte > cte_max:
            cte_max = abs_cte
        v_sum += speed
        if speed > v_max_seen:
            v_max_seen = speed
        if abs(slip_deg) > peak_slip_deg:
            peak_slip_deg = abs(slip_deg)
        prev_s_true = s_curr

        # Live physics visibility vs stopping distance (true car speed)
        d_vis_true = max(VIS_MIN_M, speed * VIS_HORIZON_S)
        d_stop_true = compute_corner_stopping_distance(
            speed, params.t_lag_brake_s, params.a_brk_safe, params.v_corner_worst_mps
        )
        od_m = d_stop_true - d_vis_true
        if od_m > 0.15:
            overdrive_ticks += 1
        if od_m > max_overdrive_m:
            max_overdrive_m = od_m

        # Check INSTANT-DEATH corridor rule
        if abs_cte > half_width_m:
            status = "DEAD"
            death_x, death_y = x, y
            if record_stride > 0:
                frames.append(
                    BlindSimFrame(
                        t, x, y, yaw, vx, vy, speed, yaw_rate, delta_wheel, cam_yaw,
                        a_long_last, slip_deg, cte_true, s_curr,
                        lx_hold, r2_hold, l2_hold, v_target_hold, d_vis_true, d_stop_true,
                        kappa_tip_hold, tip_alert_hold,
                    )
                )
            break

        # Check ARRIVAL condition
        dist_to_end = math.hypot(x - float(route.pts[-1, 0]), y - float(route.pts[-1, 1]))
        if (route.length_m - s_curr <= 6.0) or (dist_to_end <= 6.5 and s_curr >= route.length_m * 0.94):
            status = "ARRIVED"
            if record_stride > 0:
                frames.append(
                    BlindSimFrame(
                        t, x, y, yaw, vx, vy, speed, yaw_rate, delta_wheel, cam_yaw,
                        a_long_last, slip_deg, cte_true, s_curr,
                        lx_hold, r2_hold, l2_hold, v_target_hold, d_vis_true, d_stop_true,
                        kappa_tip_hold, tip_alert_hold,
                    )
                )
            break

        # Push current observation into 5-frame video/CV latency queue
        arrow_rad_now = wrap_angle(yaw - cam_yaw + float(noise_rng.normal(0.0, ARROW_NOISE_RAD)))
        obs_now = DelayedObs(tick, x, y, yaw, cam_yaw, s_curr, proj_x, proj_y, arrow_rad_now)
        obs_queue.append(obs_now)
        if len(obs_queue) > OBS_DELAY_FRAMES + 1:
            obs_queue.popleft()
        obs_delayed = obs_queue[0]

        # -------------------------------------------------------------------
        # 15 Hz AI Controller Execution (STRICT 1.0-SECOND FOG-OF-WAR!)
        # -------------------------------------------------------------------
        if tick % CTRL_STRIDE == 0:
            # Step 1: Update internal inertial observer to delayed obs timestamp
            lx_act, r2_act, l2_act = cmd_hist[0]
            alpha_thr_c = 1.0 - math.exp(-DT_CTRL / TAU_THROTTLE_S)
            alpha_brk_c = 1.0 - math.exp(-DT_CTRL / TAU_BRAKE_S)
            alpha_str_c = 1.0 - math.exp(-DT_CTRL / TAU_STEER_S)

            v_rat_obs = clamp(v_est / V_MAX_ENGINE, 0.0, 1.0)
            est_a_eng += ((r2_act / 255.0) * A_MAX_ENGINE * (1.0 - v_rat_obs ** 1.4) - est_a_eng) * alpha_thr_c
            est_a_brk += ((l2_act / 255.0) * A_MAX_BRAKE - est_a_brk) * alpha_brk_c
            est_delta += (-(lx_act / 32767.0) * MAX_WHEEL_RAD - est_delta) * alpha_str_c

            a_drag_obs = -(DRAG_ROLL + DRAG_AERO * v_est * v_est) if v_est > 0.05 else 0.0
            a_long_obs = est_a_eng - (est_a_brk if v_est > 0.1 else 0.0) + a_drag_obs

            if ctrl_ticks == 0:
                v_est = 0.0
            else:
                ds_meas = max(0.0, (obs_delayed.s_curr - prev_s_obs) / DT_CTRL)
                v_mod = max(0.0, v_est + a_long_obs * DT_CTRL)
                v_est = 0.72 * v_mod + 0.28 * clamp(ds_meas, 0.0, 30.0)
            prev_s_obs = obs_delayed.s_curr

            r_ss = (v_est * math.tan(est_delta)) / (WHEELBASE_M * (1.0 + K_US_MODEL * v_est * v_est))
            r_cap = MU_G_CAP / max(v_est, 0.6)
            r_ss = clamp(r_ss, -r_cap, r_cap)
            est_yaw_rate += (r_ss - est_yaw_rate) * (1.0 - math.exp(-DT_CTRL / 0.09))

            # Step 2: Forward Smith Predictor over t_pred = 0.17s (133ms lag + ZOH/2)
            n_pred = 3
            dt_p = params.t_pred_s / n_pred
            a_thr_p = 1.0 - math.exp(-dt_p / TAU_THROTTLE_S)
            a_brk_p = 1.0 - math.exp(-dt_p / TAU_BRAKE_S)
            a_str_p = 1.0 - math.exp(-dt_p / TAU_STEER_S)
            a_yaw_p = 1.0 - math.exp(-dt_p / 0.09)

            px_b, py_b, pyaw_b = 0.0, 0.0, 0.0
            pv = v_est
            pa_eng = est_a_eng
            pa_brk = est_a_brk
            pdelta = est_delta
            pr = est_yaw_rate

            inflight_cmds = list(cmd_hist)
            for j in range(n_pred):
                c_idx = min(len(inflight_cmds) - 1, j + 1)
                clx, cr2, cl2 = inflight_cmds[c_idx]
                pdelta += (-(clx / 32767.0) * MAX_WHEEL_RAD - pdelta) * a_str_p
                vr = clamp(pv / V_MAX_ENGINE, 0.0, 1.0)
                pa_eng += ((cr2 / 255.0) * A_MAX_ENGINE * (1.0 - vr ** 1.4) - pa_eng) * a_thr_p
                pa_brk += ((cl2 / 255.0) * A_MAX_BRAKE - pa_brk) * a_brk_p
                p_drag = -(DRAG_ROLL + DRAG_AERO * pv * pv) if pv > 0.05 else 0.0
                pa_long = pa_eng - (pa_brk if pv > 0.1 else 0.0) + p_drag
                pv_next = max(0.0, pv + pa_long * dt_p)
                pv_mid = 0.5 * (pv + pv_next)

                pr_ss = (pv_mid * math.tan(pdelta)) / (WHEELBASE_M * (1.0 + K_US_MODEL * pv_mid * pv_mid))
                pr_cap = MU_G_CAP / max(pv_mid, 0.6)
                pr_ss = clamp(pr_ss, -pr_cap, pr_cap)
                pr += (pr_ss - pr) * a_yaw_p

                pyaw_mid = pyaw_b + 0.5 * pr * dt_p
                px_b += pv_mid * math.cos(pyaw_mid) * dt_p
                py_b += pv_mid * math.sin(pyaw_mid) * dt_p
                pyaw_b = wrap_angle(pyaw_b + pr * dt_p)
                pv = pv_next

            v_pred = pv
            yaw_rate_pred = pr
            ds_pred = 0.5 * (v_est + v_pred) * params.t_pred_s

            # Step 3: FOG-OF-WAR SENSOR — Extract ONLY the next 1.0 second of road!
            #         Controllers NEVER touch `route` beyond this line!
            strip_1s = extract_1sec_visible_strip(route, obs_delayed, v_est)
            d_vis_hold = strip_1s.d_vis_m
            d_stop_hold = compute_corner_stopping_distance(
                v_pred, params.t_lag_brake_s, params.a_brk_safe, params.v_corner_worst_mps
            )

            # Step 4: Execute selected blind controller strictly on `strip_1s`
            if controller == "naive_1s":
                (
                    lx_hold, r2_hold, l2_hold, v_target_hold, kappa_tip_hold, tip_alert_hold,
                    cte_filt, prev_theta_pred, dtheta_filt, prev_steer_norm,
                ) = _compute_naive_1s_control(
                    strip_1s, v_pred, yaw_rate_pred, pa_eng, pa_brk,
                    px_b, py_b, pyaw_b, ds_pred, ctrl_ticks,
                    cte_filt, prev_theta_pred, dtheta_filt, prev_steer_norm, params,
                )
            else:
                (
                    lx_hold, r2_hold, l2_hold, v_target_hold, kappa_tip_hold, tip_alert_hold,
                    cte_filt, prev_theta_pred, dtheta_filt, prev_steer_norm, tip_kappa_filt,
                ) = _compute_horizon_safe_1s_control(
                    strip_1s, v_pred, yaw_rate_pred, pa_eng, pa_brk,
                    px_b, py_b, pyaw_b, ds_pred, ctrl_ticks,
                    cte_filt, prev_theta_pred, dtheta_filt, prev_steer_norm, tip_kappa_filt, params,
                )

            cmd_hist.append((lx_hold, r2_hold, l2_hold))
            ctrl_ticks += 1

        # Telemetry stats (post-launch t > 3.0s)
        if t > 3.0:
            if kappa_tip_hold < 0.020:
                straight_v_sum += speed
                straight_ticks += 1
            elif kappa_tip_hold > 0.055 and speed < corner_v_min:
                corner_v_min = speed
        if l2_hold > 10:
            brake_ticks += 1

        # Push held 15 Hz command into 3-frame controller LAN delay FIFO
        cmd_queue.append((lx_hold, r2_hold, l2_hold))
        lx_applied, r2_applied, l2_applied = cmd_queue.popleft()

        # Record telemetry frame if requested
        if record_stride > 0 and (tick % record_stride == 0):
            frames.append(
                BlindSimFrame(
                    t, x, y, yaw, vx, vy, speed, yaw_rate, delta_wheel, cam_yaw,
                    a_long_last, slip_deg, cte_true, s_curr,
                    lx_applied, r2_applied, l2_applied, v_target_hold, d_vis_true, d_stop_true,
                    kappa_tip_hold, tip_alert_hold,
                )
            )

        # Advance 60 Hz full-inertia RWD dynamic bicycle physics (240 Hz substeps)
        (
            x, y, yaw, vx, vy, yaw_rate, delta_wheel, a_eng, a_brk, cam_yaw, a_long_last
        ) = step_dynamic_vehicle(
            x, y, yaw, vx, vy, yaw_rate, delta_wheel, a_eng, a_brk, cam_yaw,
            lx_applied, r2_applied, l2_applied,
        )

    elapsed = ticks * DT_PHYS
    dist_ratio = clamp(prev_s_true / max(1.0, route.length_m), 0.0, 1.0)
    if status == "ARRIVED":
        dist_ratio = 1.0

    mean_cte = cte_sum / max(1, ticks)
    avg_mph = (v_sum / max(1, ticks)) * MPS_TO_MPH
    max_mph = v_max_seen * MPS_TO_MPH
    straight_avg_mph = (straight_v_sum / straight_ticks) * MPS_TO_MPH if straight_ticks > 10 else avg_mph
    min_corner_mph = (corner_v_min * MPS_TO_MPH) if corner_v_min < 900.0 else avg_mph
    brake_active_pct = 100.0 * brake_ticks / max(1, ticks)
    overdrive_pct = 100.0 * overdrive_ticks / max(1, ticks)

    return BlindRunResult(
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
        straight_avg_mph=straight_avg_mph,
        min_corner_mph=min_corner_mph,
        peak_slip_deg=peak_slip_deg,
        brake_active_pct=brake_active_pct,
        overdrive_pct=overdrive_pct,
        max_overdrive_m=max_overdrive_m,
        death_x=death_x,
        death_y=death_y,
        frames=frames,
    )


def _worker_blind(args_tuple):
    route, controller, hw, params, stride = args_tuple
    return simulate_route_1s_blind(route, controller, hw, params, stride)


def run_benchmark_blind(
    routes: List[RouteData],
    controller: str,
    half_width_m: float,
    params: Blind1sParams = Blind1sParams(),
    record_stride: int = 0,
) -> List[BlindRunResult]:
    tasks = [(r, controller, half_width_m, params, record_stride) for r in routes]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        return list(ex.map(_worker_blind, tasks))


# ---------------------------------------------------------------------------
# Vivid Fog-of-War Rendering Helpers
# ---------------------------------------------------------------------------
def _draw_dashed_polyline(
    img: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_px: float = 8.0,
    gap_px: float = 7.0,
):
    """Draw a clean anti-aliased dashed polyline (for HIDDEN MAP beyond 1.0s)."""
    if len(pts) < 2:
        return
    period = dash_px + gap_px
    acc = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = float(pts[i, 0]), float(pts[i, 1])
        x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-3:
            continue
        pos = 0.0
        while pos < seg:
            phase = acc % period
            if phase < dash_px:
                step = min(seg - pos, dash_px - phase)
                t0 = pos / seg
                t1 = (pos + step) / seg
                p0 = (int(round(x0 + (x1 - x0) * t0)), int(round(y0 + (y1 - y0) * t0)))
                p1 = (int(round(x0 + (x1 - x0) * t1)), int(round(y0 + (y1 - y0) * t1)))
                cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)
            else:
                step = min(seg - pos, period - phase)
            pos += step
            acc += step


def draw_fog_map_bg(
    canvas: np.ndarray,
    route: RouteData,
    xf,
    scale: float,
    half_width_m: float,
):
    """
    Draw the hidden full map dimly in dashed gray so the viewer understands the road
    geometry, while visually proving the AI CANNOT see beyond its 1.0s neon-cyan strip!
    """
    left_w = route.pts + route.normals * half_width_m
    right_w = route.pts - route.normals * half_width_m

    l_px = np.array([xf(float(p[0]), float(p[1])) for p in left_w[::3]] + [xf(float(left_w[-1, 0]), float(left_w[-1, 1]))], dtype=np.int32)
    r_px = np.array([xf(float(p[0]), float(p[1])) for p in right_w[::3]] + [xf(float(right_w[-1, 0]), float(right_w[-1, 1]))], dtype=np.int32)
    c_px = np.array([xf(float(p[0]), float(p[1])) for p in route.pts[::3]] + [xf(float(route.pts[-1, 0]), float(route.pts[-1, 1]))], dtype=np.int32)

    # Very dark fogged corridor asphalt shadow
    road_px_w = max(4, int(round(2.0 * half_width_m * scale)))
    cv2.polylines(canvas, [c_px], False, (24, 27, 34), thickness=road_px_w, lineType=cv2.LINE_AA)

    # Dimmed dashed gray/muted-red hidden walls & hidden centerline
    _draw_dashed_polyline(canvas, l_px, (52, 54, 72), thickness=1, dash_px=7.0, gap_px=6.0)
    _draw_dashed_polyline(canvas, r_px, (52, 54, 72), thickness=1, dash_px=7.0, gap_px=6.0)
    _draw_dashed_polyline(canvas, c_px, (72, 80, 92), thickness=1, dash_px=6.0, gap_px=7.0)

    # Start & Finish subtle markers
    sp = xf(float(route.pts[0, 0]), float(route.pts[0, 1]))
    ep = xf(float(route.pts[-1, 0]), float(route.pts[-1, 1]))
    cv2.circle(canvas, sp, 4, (130, 145, 160), -1, cv2.LINE_AA)
    cv2.circle(canvas, ep, 5, (75, 130, 155), 1, cv2.LINE_AA)


def draw_live_1sec_visibility_overlay(
    canvas: np.ndarray,
    route: RouteData,
    fr: BlindSimFrame,
    xf,
    scale: float,
    half_width_m: float,
):
    """
    Overlay the live 1.0-second Fog-of-War visibility ring + glowing neon-cyan
    1.0s visible road strip onto the overview map.
    """
    cx, cy = xf(fr.x, fr.y)
    r_vis_px = max(12, int(round(fr.d_vis_m * scale)))
    r_stop_px = max(6, int(round(fr.d_stop_m * scale)))
    overdriving = (fr.d_stop_m > fr.d_vis_m + 0.35)

    # Translucent radar / headlight visibility disk (radius = d_vis)
    overlay = canvas.copy()
    cv2.circle(overlay, (cx, cy), r_vis_px, (75, 65, 18), -1, cv2.LINE_AA)
    # Forward headlight cone inside the visibility disk
    hdg_deg = -math.degrees(fr.yaw)
    cv2.ellipse(
        overlay, (cx, cy), (r_vis_px, r_vis_px), 0.0,
        hdg_deg - 42.0, hdg_deg + 42.0, (125, 115, 25), -1, cv2.LINE_AA,
    )
    cv2.addWeighted(overlay, 0.34, canvas, 0.66, 0.0, canvas)

    # Crisp neon-cyan visibility ring (1.0s horizon boundary)
    cv2.circle(canvas, (cx, cy), r_vis_px, (250, 235, 45), 1, cv2.LINE_AA)

    # If overdriving sightline, draw warning red outer ring showing stopping distance past fog!
    if overdriving:
        cv2.circle(canvas, (cx, cy), r_stop_px, (60, 75, 255), 1, cv2.LINE_AA)

    # Extract exact visible arc indices [s_curr, s_curr + d_vis_m]
    s0 = max(0.0, fr.s_prog)
    s1 = min(route.length_m, fr.s_prog + fr.d_vis_m)
    i0 = int(np.searchsorted(route.s_arr, s0))
    i1 = min(len(route.pts) - 1, int(np.searchsorted(route.s_arr, s1)))
    if i1 > i0:
        vis_pts = route.pts[i0 : i1 + 1]
        vis_l = vis_pts + route.normals[i0 : i1 + 1] * half_width_m
        vis_r = vis_pts - route.normals[i0 : i1 + 1] * half_width_m
        c_px = np.array([xf(float(p[0]), float(p[1])) for p in vis_pts], dtype=np.int32)
        l_px = np.array([xf(float(p[0]), float(p[1])) for p in vis_l], dtype=np.int32)
        r_px = np.array([xf(float(p[0]), float(p[1])) for p in vis_r], dtype=np.int32)

        # Illuminated corridor walls inside the 1.0s strip
        cv2.polylines(canvas, [l_px], False, (60, 72, 245), thickness=2, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [r_px], False, (60, 72, 245), thickness=2, lineType=cv2.LINE_AA)

        # Bright neon-cyan glowing 1.0s visible centerline!
        cv2.polylines(canvas, [c_px], False, (190, 175, 20), thickness=6, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [c_px], False, (255, 250, 70), thickness=2, lineType=cv2.LINE_AA)

        # Horizon tip beacon (glows magenta/orange when tip curvature triggers braking!)
        tip_px = tuple(int(v) for v in c_px[-1])
        tip_col = (55, 165, 255) if fr.tip_alert else (255, 255, 120)
        cv2.circle(canvas, tip_px, 4, tip_col, -1, cv2.LINE_AA)


def draw_fog_radar_inset(
    canvas: np.ndarray,
    route: RouteData,
    fr: BlindSimFrame,
    x0: int,
    y0: int,
    w: int,
    h: int,
    half_width_m: float,
    car_bgr: Tuple[int, int, int],
    dead: bool,
):
    """
    Zoomed Follow-Cam Fog-of-War Radar Inset (~36m x 28m view):
      - Beyond 1.0s: dark fog + faint dashed gray HIDDEN MAP
      - Inside 1.0s ring: translucent cyan radar halo + glowing neon-cyan 1.0s visible strip
      - Red dashed stopping-distance ring if d_stop > d_vis (visually proves overdriving!)
    """
    inset = np.full((h, w, 3), (10, 12, 16), dtype=np.uint8)
    px_per_m = 4.6
    cx, cy = w // 2, h // 2

    view_r = 28.0
    dx = route.pts[:, 0] - fr.x
    dy = route.pts[:, 1] - fr.y
    idxs = np.where((dx * dx + dy * dy) <= (view_r * view_r))[0]

    # 1. Draw HIDDEN MAP (faint dashed gray) across the whole inset
    if len(idxs) > 1:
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
            cv2.polylines(inset, [c_pts], False, (22, 25, 31), thickness=int(round(2 * half_width_m * px_per_m)), lineType=cv2.LINE_AA)
            _draw_dashed_polyline(inset, l_pts, (56, 58, 78), thickness=1, dash_px=6.0, gap_px=5.0)
            _draw_dashed_polyline(inset, r_pts, (56, 58, 78), thickness=1, dash_px=6.0, gap_px=5.0)
            _draw_dashed_polyline(inset, c_pts, (75, 84, 96), thickness=1, dash_px=5.0, gap_px=6.0)

    # 2. Translucent 1.0-second radar / headlight visibility ring
    r_vis_px = int(round(fr.d_vis_m * px_per_m))
    r_stop_px = int(round(fr.d_stop_m * px_per_m))
    overdriving = (fr.d_stop_m > fr.d_vis_m + 0.35)

    ov = inset.copy()
    cv2.circle(ov, (cx, cy), r_vis_px, (68, 58, 16), -1, cv2.LINE_AA)
    hdg_deg = -math.degrees(fr.yaw)
    cv2.ellipse(ov, (cx, cy), (r_vis_px, r_vis_px), 0.0, hdg_deg - 45.0, hdg_deg + 45.0, (120, 108, 24), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.36, inset, 0.64, 0.0, inset)
    cv2.circle(inset, (cx, cy), r_vis_px, (255, 240, 60), 2, cv2.LINE_AA)

    # Draw stopping-distance ring (red if > d_vis, emerald if <= d_vis)
    stop_ring_col = (55, 70, 255) if overdriving else (85, 235, 115)
    cv2.circle(inset, (cx, cy), min(r_stop_px, max(w, h)), stop_ring_col, 1, cv2.LINE_AA)

    # 3. Draw ONLY the live 1.0-second visible strip in glowing neon-cyan!
    s0 = max(0.0, fr.s_prog - 1.5)
    s1 = min(route.length_m, fr.s_prog + fr.d_vis_m)
    i0 = int(np.searchsorted(route.s_arr, s0))
    i1 = min(len(route.pts) - 1, int(np.searchsorted(route.s_arr, s1)))
    if i1 > i0:
        vp = route.pts[i0 : i1 + 1]
        vl = vp + route.normals[i0 : i1 + 1] * half_width_m
        vr = vp - route.normals[i0 : i1 + 1] * half_width_m
        c_vis = np.column_stack([
            np.round(cx + (vp[:, 0] - fr.x) * px_per_m),
            np.round(cy - (vp[:, 1] - fr.y) * px_per_m),
        ]).astype(np.int32)
        l_vis = np.column_stack([
            np.round(cx + (vl[:, 0] - fr.x) * px_per_m),
            np.round(cy - (vl[:, 1] - fr.y) * px_per_m),
        ]).astype(np.int32)
        r_vis = np.column_stack([
            np.round(cx + (vr[:, 0] - fr.x) * px_per_m),
            np.round(cy - (vr[:, 1] - fr.y) * px_per_m),
        ]).astype(np.int32)
        cv2.polylines(inset, [l_vis], False, (65, 75, 255), thickness=2, lineType=cv2.LINE_AA)
        cv2.polylines(inset, [r_vis], False, (65, 75, 255), thickness=2, lineType=cv2.LINE_AA)
        cv2.polylines(inset, [c_vis], False, (190, 175, 20), thickness=6, lineType=cv2.LINE_AA)
        cv2.polylines(inset, [c_vis], False, (255, 252, 85), thickness=2, lineType=cv2.LINE_AA)

        tip_pt = (int(c_vis[-1, 0]), int(c_vis[-1, 1]))
        tip_c = (45, 165, 255) if fr.tip_alert else (255, 255, 130)
        cv2.circle(inset, tip_pt, 5, tip_c, -1, cv2.LINE_AA)

    # Oriented car + velocity/slip vector
    if fr.speed > 1.5:
        vel_ang = fr.yaw + math.radians(fr.slip_deg)
        v_len = min(26.0, fr.speed * 1.9)
        cv2.arrowedLine(
            inset, (cx, cy),
            (int(round(cx + math.cos(vel_ang) * v_len)), int(round(cy - math.sin(vel_ang) * v_len))),
            (0, 225, 255), 1, cv2.LINE_AA, tipLength=0.3,
        )
    draw_car_body(inset, cx, cy, fr.yaw, 4.5 * px_per_m, 2.0 * px_per_m, car_bgr, braking=(fr.l2 > 15))

    if dead:
        cv2.line(inset, (cx - 14, cy - 14), (cx + 14, cy + 14), (45, 55, 255), 3, cv2.LINE_AA)
        cv2.line(inset, (cx - 14, cy + 14), (cx + 14, cy - 14), (45, 55, 255), 3, cv2.LINE_AA)

    # Top/bottom radar legend inside inset
    cv2.rectangle(inset, (0, 0), (w, 18), (14, 18, 25), -1)
    cv2.putText(inset, f"1.0s RADAR (d_vis={fr.d_vis_m:.1f}m)", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 245, 95), 1, cv2.LINE_AA)
    if fr.tip_alert and not dead:
        cv2.putText(inset, "TIP BEND!", (w - 64, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 175, 255), 1, cv2.LINE_AA)
    cv2.putText(inset, "GRAY=HIDDEN MAP", (5, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (125, 135, 150), 1, cv2.LINE_AA)

    bcol = (60, 70, 255) if dead else ((60, 80, 255) if overdriving else (225, 215, 55))
    cv2.rectangle(inset, (0, 0), (w - 1, h - 1), bcol, 2)
    canvas[y0 : y0 + h, x0 : x0 + w] = inset


def draw_horizon_bars(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    d_vis_m: float,
    d_stop_m: float,
):
    """
    Draw paired horizontal bars comparing live 1.0s Visibility Distance (`d_vis`)
    against Corner Stopping Distance (`d_stop`).
    """
    max_scale_m = 22.0
    bar_h = 11
    lbl_w = 108
    bx = x + lbl_w
    bw = max(60, w - lbl_w - 64)

    # Row 1: d_vis (1.0s Sightline) — bright neon cyan
    cv2.putText(canvas, f"d_vis(1s):{d_vis_m:4.1f}m", (x, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 245, 85), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx, y), (bx + bw, y + bar_h), (28, 34, 44), -1)
    vis_fill = int(round(clamp(d_vis_m / max_scale_m, 0.0, 1.0) * bw))
    cv2.rectangle(canvas, (bx, y + 1), (bx + vis_fill, y + bar_h - 1), (245, 230, 55), -1)
    cv2.rectangle(canvas, (bx, y), (bx + bw, y + bar_h), (75, 90, 110), 1)

    # Row 2: d_stop (to blind corner) — green if <= d_vis, vivid red if > d_vis!
    y2 = y + 17
    overdriving = (d_stop_m > d_vis_m + 0.35)
    s_col = (60, 75, 255) if overdriving else (85, 245, 115)
    cv2.putText(canvas, f"d_stop  :{d_stop_m:4.1f}m", (x, y2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, s_col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx, y2), (bx + bw, y2 + bar_h), (28, 34, 44), -1)
    stp_fill = int(round(clamp(d_stop_m / max_scale_m, 0.0, 1.0) * bw))
    cv2.rectangle(canvas, (bx, y2 + 1), (bx + stp_fill, y2 + bar_h - 1), s_col, -1)
    # Draw vertical reference tick at d_vis on the d_stop bar!
    cv2.line(canvas, (bx + vis_fill, y2 - 1), (bx + vis_fill, y2 + bar_h + 1), (255, 255, 180), 2)
    cv2.rectangle(canvas, (bx, y2), (bx + bw, y2 + bar_h), (75, 90, 110), 1)

    # Status badge right of bars
    badge_x = bx + bw + 6
    if overdriving:
        cv2.putText(canvas, f"+{d_stop_m - d_vis_m:.1f}m!", (badge_x, y2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (65, 80, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "BLIND!", (badge_x, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (70, 95, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "IN 1s", (badge_x, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (95, 245, 125), 1, cv2.LINE_AA)
        cv2.putText(canvas, "SAFE", (badge_x, y2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (95, 245, 125), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Video Artifact: 1280x720, 30fps Split-Screen Fog-of-War Comparison (~30s)
# ---------------------------------------------------------------------------
def render_blind_comparison_mp4(
    routes: List[RouteData],
    naive_32: List[BlindRunResult],
    safe_32: List[BlindRunResult],
    params: Blind1sParams,
    out_path: Path,
):
    """
    1280x720 @ 30fps split-screen video (~30.4s, 4 dramatic blind-corner routes):
      Left  (640x656): Controller A — Naive 1s Blind (12.2 m/s, overdriving 1.0s sightline)
      Right (640x656): Controller B — Horizon-Safe 1s Blind (~8.2 m/s + Tip Watcher)
    """
    out_w, out_h = 1280, 720
    hdr_h = 64
    pane_w, pane_h = 640, out_h - hdr_h
    fps = 30.0
    hw_vis = CORRIDOR_STRICT_M

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    # Pick 4 dramatic blind-corner routes where Naive 1s dies while Horizon-Safe 1s survives,
    # prioritizing diverse archetypes (CITY_90, HAIRPIN, CHICANE, MIXED) & clear mid-route crashes!
    dead_cands = [
        r.route_id for r in routes
        if (not naive_32[r.route_id].survived) and safe_32[r.route_id].survived
    ]
    # Prefer routes where Naive drives at least 8s (reaches high speed) and crashes dramatically
    picked_ids: List[int] = []
    for target_arch in ("CITY_90", "HAIRPIN", "CHICANE", "MIXED"):
        arch_pool = [
            rid for rid in dead_cands
            if routes[rid].archetype == target_arch and rid not in picked_ids
        ]
        arch_pool.sort(
            key=lambda rid: (
                1 if 8.0 <= naive_32[rid].elapsed_sec <= 36.0 else 0,
                naive_32[rid].max_overdrive_m,
                naive_32[rid].peak_slip_deg,
            ),
            reverse=True,
        )
        if arch_pool:
            picked_ids.append(arch_pool[0])

    if len(picked_ids) < 4:
        rest = sorted(
            [rid for rid in dead_cands if rid not in picked_ids],
            key=lambda rid: (naive_32[rid].max_overdrive_m, naive_32[rid].peak_slip_deg),
            reverse=True,
        )
        picked_ids.extend(rest[: 4 - len(picked_ids)])

    if len(picked_ids) < 4:
        rest_any = sorted(
            [r.route_id for r in routes if r.route_id not in picked_ids and safe_32[r.route_id].survived],
            key=lambda rid: naive_32[rid].max_cte_m,
            reverse=True,
        )
        picked_ids.extend(rest_any[: 4 - len(picked_ids)])

    naive_traces = [simulate_route_1s_blind(routes[rid], "naive_1s", hw_vis, params, record_stride=2) for rid in picked_ids]
    safe_traces = [simulate_route_1s_blind(routes[rid], "safe_1s", hw_vis, params, record_stride=2) for rid in picked_ids]

    # 4 routes * 228 frames = 912 frames = 30.4 seconds @ 30fps
    steps_per_route = 228
    anim_per_route = 192  # 6.4s animated run + 1.2s verdict hold

    v_vis_cap = compute_visibility_horizon_speed_cap(
        VIS_HORIZON_S, params.t_lag_brake_s, params.a_brk_safe, params.v_corner_worst_mps, params.d_sense_reserve_m
    )

    for idx_r, rid in enumerate(picked_ids):
        rt = routes[rid]
        a_res = naive_traces[idx_r]
        b_res = safe_traces[idx_r]

        xf, sc = make_transform(
            [rt.left_edge_45, rt.right_edge_45],
            pane_w, pane_h,
            pad_l=18, pad_r=18, pad_t=48, pad_b=108,
        )
        base_bg = np.full((pane_h, pane_w, 3), (12, 15, 20), dtype=np.uint8)
        draw_fog_map_bg(base_bg, rt, xf, sc, half_width_m=hw_vis)

        sim_total_t = max(b_res.elapsed_sec, a_res.elapsed_sec)

        for si in range(steps_per_route):
            prog = min(1.0, si / max(1, anim_per_route - 1))
            sim_t = prog * sim_total_t
            ai = min(len(a_res.frames) - 1, int(round(sim_t * 30.0)))
            bi = min(len(b_res.frames) - 1, int(round(sim_t * 30.0)))

            panes = []
            for side in (0, 1):
                is_safe = (side == 1)
                res = b_res if is_safe else a_res
                k = bi if is_safe else ai
                canvas = base_bg.copy()

                # Subtle driven breadcrumb trail behind the car
                if k >= 1:
                    p_idxs = list(range(0, k, 4)) + [k]
                    trail_col = (55, 165, 80) if is_safe else (60, 75, 190)
                    for j in range(len(p_idxs) - 1):
                        f0 = res.frames[p_idxs[j]]
                        f1 = res.frames[p_idxs[j + 1]]
                        cv2.line(canvas, xf(f0.x, f0.y), xf(f1.x, f1.y), trail_col, 2, cv2.LINE_AA)

                fr = res.frames[k]
                car_dead = (not res.survived) and (k >= len(res.frames) - 1)
                car_arrived = res.survived and (k >= len(res.frames) - 1)

                # Vivid Fog-of-War 1.0s visibility ring + glowing cyan 1.0s strip!
                draw_live_1sec_visibility_overlay(canvas, rt, fr, xf, sc, hw_vis)

                # Draw oriented car
                cx, cy = xf(fr.x, fr.y)
                car_col = (85, 245, 115) if is_safe else (65, 90, 255)
                draw_car_body(
                    canvas, cx, cy, fr.yaw,
                    max(13.0, min(20.0, 5.2 * sc)),
                    max(6.5, min(10.0, 2.5 * sc)),
                    car_col, braking=(fr.l2 > 15),
                )

                if car_dead:
                    cv2.circle(canvas, (cx, cy), 16, (45, 55, 255), 2, cv2.LINE_AA)
                    cv2.line(canvas, (cx - 11, cy - 11), (cx + 11, cy + 11), (50, 65, 255), 3, cv2.LINE_AA)
                    cv2.line(canvas, (cx - 11, cy + 11), (cx + 11, cy - 11), (50, 65, 255), 3, cv2.LINE_AA)

                # Zoomed Follow-Cam Fog-of-War Radar Inset (bottom-right above HUD)
                draw_fog_radar_inset(
                    canvas, rt, fr,
                    pane_w - 220, pane_h - 278, 210, 170,
                    hw_vis, car_col, car_dead,
                )

                # Top pane bar
                cv2.rectangle(canvas, (0, 0), (pane_w, 38), (14, 18, 25), -1)
                if is_safe:
                    title = f"CONTROLLER B: HORIZON-SAFE 1s BLIND (Cap {v_vis_cap:.1f}m/s + Tip Watch)"
                    tcol = (95, 248, 125)
                else:
                    title = f"CONTROLLER A: NAIVE 1s BLIND (Full-Map {params.v_naive_cruise_mps:.1f}m/s Overdrive)"
                    tcol = (80, 105, 255)
                cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, tcol, 1, cv2.LINE_AA)

                # Fog-of-War legend pill (top-left under title)
                cv2.rectangle(canvas, (10, 44), (356, 66), (16, 22, 30), -1)
                cv2.rectangle(canvas, (10, 44), (356, 66), (55, 70, 88), 1)
                cv2.line(canvas, (18, 55), (34, 55), (90, 98, 112), 1, cv2.LINE_AA)
                cv2.putText(canvas, "HIDDEN MAP (AI CANNOT SEE)", (40, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (145, 155, 170), 1, cv2.LINE_AA)
                cv2.line(canvas, (218, 55), (234, 55), (255, 250, 75), 3, cv2.LINE_AA)
                cv2.putText(canvas, "LIVE 1.0s VISIBLE", (240, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 248, 95), 1, cv2.LINE_AA)

                # Verdict banner if DEAD or ARRIVED
                if car_dead:
                    cv2.rectangle(canvas, (12, 76), (342, 126), (22, 18, 118), -1)
                    cv2.rectangle(canvas, (12, 76), (342, 126), (65, 80, 255), 2)
                    cv2.putText(canvas, "DEAD! OVERDROVE 1.0s SIGHTLINE", (22, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        f"|CTE|={abs(fr.cte_m):.2f}m>{hw_vis:.1f}m | MaxOD:+{res.max_overdrive_m:.1f}m PkSlip:{res.peak_slip_deg:.0f}d @{fr.t:.1f}s",
                        (22, 119), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (205, 215, 255), 1, cv2.LINE_AA,
                    )
                elif car_arrived:
                    cv2.rectangle(canvas, (12, 76), (332, 126), (18, 92, 38), -1)
                    cv2.rectangle(canvas, (12, 76), (332, 126), (95, 250, 125), 2)
                    cv2.putText(canvas, "ARRIVED SAFELY (100% BLIND!)", (22, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        f"MaxCTE:{res.max_cte_m:.2f}m | PkSlip:{res.peak_slip_deg:.1f}d | Avg:{res.avg_mph:.1f}MPH | 0% Blind!",
                        (22, 119), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (205, 255, 220), 1, cv2.LINE_AA,
                    )

                # Rich 2-zone HUD footer (pane_h - 98 .. pane_h)
                fy = pane_h - 98
                cv2.rectangle(canvas, (0, fy), (pane_w, pane_h), (11, 14, 20), -1)
                cv2.line(canvas, (0, fy), (pane_w, fy), (55, 70, 88), 1)

                # Left side of footer: Paired d_vis vs d_stop bars + R2/L2 bar
                draw_horizon_bars(canvas, 10, fy + 10, 355, fr.d_vis_m, fr.d_stop_m)
                cv2.putText(canvas, f"L2:{fr.l2:3d}  R2:{fr.r2:3d}", (10, pane_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 205, 220), 1, cv2.LINE_AA)
                draw_r2_l2_bar(canvas, 130, pane_h - 25, 225, 14, fr.r2, fr.l2)

                # Right side of footer: Speed, Slip, CTE, Status
                rx = 376
                cv2.line(canvas, (rx - 8, fy + 6), (rx - 8, pane_h - 6), (40, 50, 64), 1)
                mph = fr.speed * MPS_TO_MPH
                cte_col = (95, 245, 120) if abs(fr.cte_m) < 1.6 else ((0, 215, 255) if abs(fr.cte_m) < 2.6 else (65, 80, 255))
                slip_col = (195, 215, 230) if abs(fr.slip_deg) < 5.0 else ((0, 215, 255) if abs(fr.slip_deg) < 12.0 else (65, 80, 255))

                cv2.putText(canvas, f"SPD: {fr.speed:4.1f}m/s ({mph:4.1f}MPH)", (rx, fy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 245, 252), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"CTE: {fr.cte_m:+.2f}m  SLIP:{fr.slip_deg:+4.1f}d", (rx, fy + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.41, cte_col, 1, cv2.LINE_AA)

                st_str = "STATUS: DEAD" if car_dead else ("STATUS: ARRIVED" if car_arrived else "STATUS: ALIVE")
                st_c = (65, 80, 255) if car_dead else ((90, 250, 120) if car_arrived else (85, 240, 255))
                cv2.putText(canvas, st_str, (rx, fy + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.50, st_c, 2, cv2.LINE_AA)
                if fr.tip_alert and not car_dead and not car_arrived:
                    cv2.putText(canvas, "[TIP BRAKE]", (pane_w - 94, fy + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (55, 175, 255), 1, cv2.LINE_AA)

                cv2.rectangle(canvas, (0, 0), (pane_w - 1, pane_h - 1), (52, 64, 80), 1)
                panes.append(canvas)

            frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            frame[0:hdr_h, :] = (14, 20, 30)
            cv2.putText(
                frame,
                f"ROUND {idx_r + 1}/4 | {rt.label} ({rt.archetype}, {rt.length_m:.0f}m) | STRICT 1.0-SECOND VISIBILITY ONLY (FOG-OF-WAR)",
                (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 244, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"t={sim_t:5.1f}s | AI sees ONLY d_vis = max(7m, v*1.0s) ahead | 60Hz RWD+Kamm Inertia | 15Hz ZOH | 133ms Lag | Strict +-3.2m Instant-Death",
                (16, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (155, 205, 225), 1, cv2.LINE_AA,
            )
            frame[hdr_h:, 0:pane_w] = panes[0]
            frame[hdr_h:, pane_w:] = panes[1]
            cv2.line(frame, (pane_w, hdr_h), (pane_w, out_h), (120, 145, 170), 2)
            writer.write(frame)

    writer.release()
    compress_h264_mp4(out_path)


# ---------------------------------------------------------------------------
# Summary PNG: High-Res 10x10 Grid (All 100 Random Routes — Strict +-3.2m)
# ---------------------------------------------------------------------------
def render_blind_100grid_png(
    routes: List[RouteData],
    naive_32: List[BlindRunResult],
    safe_32: List[BlindRunResult],
    naive_45: List[BlindRunResult],
    safe_45: List[BlindRunResult],
    params: Blind1sParams,
    out_path: Path,
):
    cell_w, cell_h = 200, 200
    cols, rows = 10, 10
    banner_h = 186
    img_w = cols * cell_w
    img_h = banner_h + rows * cell_h
    img = np.full((img_h, img_w, 3), (14, 17, 23), dtype=np.uint8)

    n32_ok = sum(1 for r in naive_32 if r.survived)
    s32_ok = sum(1 for r in safe_32 if r.survived)
    n45_ok = sum(1 for r in naive_45 if r.survived)
    s45_ok = sum(1 for r in safe_45 if r.survived)

    s32_mean_cte = float(np.mean([r.mean_cte_m for r in safe_32]))
    s32_max_cte = float(np.max([r.max_cte_m for r in safe_32]))
    n32_max_cte = float(np.max([r.max_cte_m for r in naive_32]))

    s32_avg_mph = float(np.mean([r.avg_mph for r in safe_32]))
    s32_str_mph = float(np.mean([r.straight_avg_mph for r in safe_32]))
    s32_crn_mph = float(np.mean([r.min_corner_mph for r in safe_32]))
    n32_avg_mph = float(np.mean([r.avg_mph for r in naive_32]))
    n32_od_pct = float(np.mean([r.overdrive_pct for r in naive_32]))
    s32_od_pct = float(np.mean([r.overdrive_pct for r in safe_32]))
    s32_pk_slip = float(np.max([r.peak_slip_deg for r in safe_32]))
    n32_pk_slip = float(np.max([r.peak_slip_deg for r in naive_32]))

    v_vis_cap = compute_visibility_horizon_speed_cap(
        VIS_HORIZON_S, params.t_lag_brake_s, params.a_brk_safe, params.v_corner_worst_mps, params.d_sense_reserve_m
    )

    cv2.rectangle(img, (0, 0), (img_w, banner_h), (14, 20, 30), -1)
    cv2.putText(
        img,
        "PS5AIStudio - STRICT 1.0-SECOND VISIBILITY ONLY (BLIND FOG-OF-WAR) 100-ROUTE BENCHMARK",
        (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (220, 246, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"STRICT  +-3.2m (1-Lane):  NAIVE 1s BLIND (12.2m/s) = {n32_ok:3d}/100 ({100-n32_ok:2d} DEAD!)   |   HORIZON-SAFE 1s BLIND ({v_vis_cap:.2f}m/s) = {s32_ok:3d}/100",
        (22, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (95, 250, 125), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"PRIMARY +-4.5m (2-Lane):  NAIVE 1s BLIND (12.2m/s) = {n45_ok:3d}/100 ({100-n45_ok:2d} DEAD!)   |   HORIZON-SAFE 1s BLIND ({v_vis_cap:.2f}m/s) = {s45_ok:3d}/100",
        (22, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (110, 232, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"HORIZON-SAFE 1s (+-3.2m): MeanCTE={s32_mean_cte:.2f}m | MaxCTE={s32_max_cte:.2f}m (Naive {n32_max_cte:.2f}m) | Avg={s32_avg_mph:.1f} Str={s32_str_mph:.1f} Crn={s32_crn_mph:.1f} MPH | PkSlip={s32_pk_slip:.1f}d (Naive {n32_pk_slip:.1f}d)",
        (22, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (205, 224, 238), 1, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"VISIBILITY THEOREM: d_vis = max(7.0m, v*1.0s) | Overdriving Sightline (d_stop > d_vis): Naive={n32_od_pct:.1f}% of time vs Horizon-Safe={s32_od_pct:.1f}% | 60Hz RWD+Kamm, 15Hz ZOH, 133ms Lag",
        (22, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 210, 228), 1, cv2.LINE_AA,
    )

    lx = img_w - 430
    cv2.line(img, (lx, 70), (lx + 26, 70), (85, 248, 120), 3, cv2.LINE_AA)
    cv2.putText(img, "Horizon-Safe 1s Blind (ALIVE)", (lx + 34, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 248, 195), 1, cv2.LINE_AA)
    cv2.line(img, (lx, 100), (lx + 26, 100), (70, 95, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "Naive 1s Blind (X = +-3.2m DEAD)", (lx + 34, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (165, 180, 255), 1, cv2.LINE_AA)
    cv2.line(img, (lx, 130), (lx + 26, 130), (95, 102, 118), 1, cv2.LINE_AA)
    cv2.putText(img, "Hidden +-3.2m Corridor (1s Fog)", (lx + 34, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 195, 210), 1, cv2.LINE_AA)

    for i in range(100):
        rt = routes[i]
        s_res = safe_32[i]
        n_res = naive_32[i]
        r_idx = i // cols
        c_idx = i % cols
        x0 = c_idx * cell_w
        y0 = banner_h + r_idx * cell_h

        cell = np.full((cell_h, cell_w, 3), (17, 21, 28), dtype=np.uint8)
        xf, sc = make_transform([rt.left_edge_45, rt.right_edge_45], cell_w, cell_h, pad_l=8, pad_r=8, pad_t=22, pad_b=18)

        left_32 = rt.pts + rt.normals * CORRIDOR_STRICT_M
        right_32 = rt.pts - rt.normals * CORRIDOR_STRICT_M
        l_px = np.array([xf(float(p[0]), float(p[1])) for p in left_32[::6]] + [xf(float(left_32[-1, 0]), float(left_32[-1, 1]))], dtype=np.int32)
        r_px = np.array([xf(float(p[0]), float(p[1])) for p in right_32[::6]] + [xf(float(right_32[-1, 0]), float(right_32[-1, 1]))], dtype=np.int32)
        c_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.pts[::6]] + [xf(float(rt.pts[-1, 0]), float(rt.pts[-1, 1]))], dtype=np.int32)
        cv2.polylines(cell, [c_px], False, (34, 39, 48), thickness=max(3, int(round(6.4 * sc))), lineType=cv2.LINE_AA)
        cv2.polylines(cell, [l_px], False, (58, 60, 150), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(cell, [r_px], False, (58, 60, 150), thickness=1, lineType=cv2.LINE_AA)

        # Draw Naive 1s trace + red X at death location
        if len(n_res.frames) > 1:
            n_pts = np.array([xf(f.x, f.y) for f in n_res.frames], dtype=np.int32)
            cv2.polylines(cell, [n_pts], False, (65, 95, 235), thickness=1, lineType=cv2.LINE_AA)
            if (not n_res.survived) and (n_res.death_x is not None):
                dxp, dyp = xf(n_res.death_x, n_res.death_y)
                cv2.line(cell, (dxp - 5, dyp - 5), (dxp + 5, dyp + 5), (55, 70, 255), 2, cv2.LINE_AA)
                cv2.line(cell, (dxp - 5, dyp + 5), (dxp + 5, dyp - 5), (55, 70, 255), 2, cv2.LINE_AA)

        # Draw Horizon-Safe 1s trace
        if len(s_res.frames) > 1:
            s_pts = np.array([xf(f.x, f.y) for f in s_res.frames], dtype=np.int32)
            s_col = (85, 248, 120) if s_res.survived else (55, 65, 255)
            cv2.polylines(cell, [s_pts], False, s_col, thickness=2, lineType=cv2.LINE_AA)

        st_col = (85, 248, 120) if s_res.survived else (65, 75, 255)
        st_tag = "OK" if s_res.survived else "DEAD"
        cv2.putText(cell, f"{rt.label} {rt.archetype[:4]}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(cell, st_tag, (cell_w - 30 if s_res.survived else cell_w - 40, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, st_col, 1, cv2.LINE_AA)

        n_tag = "Naive:X" if not n_res.survived else f"N:{n_res.max_cte_m:.1f}m"
        n_tag_col = (95, 115, 255) if not n_res.survived else (155, 180, 198)
        cv2.putText(cell, f"S:{s_res.max_cte_m:.2f}m {s_res.avg_mph:.0f}m", (5, cell_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (165, 215, 180), 1, cv2.LINE_AA)
        cv2.putText(cell, n_tag, (cell_w - 58, cell_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, n_tag_col, 1, cv2.LINE_AA)

        border_c = (45, 82, 54) if s_res.survived else (55, 55, 175)
        cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), border_c, 1)
        img[y0 : y0 + cell_h, x0 : x0 + cell_w] = cell

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Strict 1.0-Second Visibility (Blind Fog-of-War) 100-Route Simulator")
    parser.add_argument("--no-video", action="store_true", help="Run 100-route stats benchmark only (skip MP4/PNG)")
    args = parser.parse_args()

    t0 = time.time()
    routes = generate_100_routes(seed=20261220)
    gen_dt = time.time() - t0

    params = Blind1sParams()
    v_vis_cap = compute_visibility_horizon_speed_cap(
        VIS_HORIZON_S, params.t_lag_brake_s, params.a_brk_safe, params.v_corner_worst_mps, params.d_sense_reserve_m
    )

    t1 = time.time()
    naive_32 = run_benchmark_blind(routes, "naive_1s", CORRIDOR_STRICT_M, params, record_stride=6)
    safe_32 = run_benchmark_blind(routes, "safe_1s", CORRIDOR_STRICT_M, params, record_stride=6)
    naive_45 = run_benchmark_blind(routes, "naive_1s", CORRIDOR_PRIMARY_M, params, record_stride=0)
    safe_45 = run_benchmark_blind(routes, "safe_1s", CORRIDOR_PRIMARY_M, params, record_stride=0)
    sim_dt = time.time() - t1

    def summarize(name: str, res: List[BlindRunResult]):
        ok = sum(1 for r in res if r.survived)
        dead = sum(1 for r in res if r.status == "DEAD")
        mean_cte = float(np.mean([r.mean_cte_m for r in res]))
        p95_cte = float(np.percentile([r.max_cte_m for r in res], 95))
        worst_cte = float(np.max([r.max_cte_m for r in res]))
        avg_mph = float(np.mean([r.avg_mph for r in res]))
        str_mph = float(np.mean([r.straight_avg_mph for r in res]))
        crn_mph = float(np.mean([r.min_corner_mph for r in res]))
        max_mph = float(np.max([r.max_mph for r in res]))
        slip_pk = float(np.max([r.peak_slip_deg for r in res]))
        brk_pct = float(np.mean([r.brake_active_pct for r in res]))
        od_pct = float(np.mean([r.overdrive_pct for r in res]))
        od_max = float(np.max([r.max_overdrive_m for r in res]))
        print(
            f"  {name:<30} | Alive:{ok:3d}/100 (Dead:{dead:2d}) | "
            f"Mean:{mean_cte:.2f} P95:{p95_cte:.2f} Max:{worst_cte:.2f}m | "
            f"Avg:{avg_mph:4.1f} Str:{str_mph:4.1f} Crn:{crn_mph:4.1f} Pk:{max_mph:4.1f}MPH | "
            f"Slip:{slip_pk:4.1f}d Brk:{brk_pct:4.1f}% Overdrv:{od_pct:4.1f}% (+{od_max:.1f}m)"
        )

    print("=" * 164)
    print(
        f"PS5AIStudio STRICT 1.0-SECOND VISIBILITY (FOG-OF-WAR) 100-Route Benchmark "
        f"(Gen:{gen_dt:.2f}s, 400 Sims @ 240Hz-substep:{sim_dt:.2f}s)"
    )
    print(
        f"Visibility: d_vis = max({VIS_MIN_M:.1f}m, v*1.0s) | Theorem Safe Cap: v_vis_max = {v_vis_cap:.2f} m/s ({v_vis_cap*MPS_TO_MPH:.1f} MPH) "
        f"vs Naive {params.v_naive_cruise_mps:.1f} m/s ({params.v_naive_cruise_mps*MPS_TO_MPH:.1f} MPH)"
    )
    print(
        f"Physics: 60Hz RWD+Kamm | Ctrl: 15Hz ZOH | Lag: 133.3ms (8f) | m={MASS_KG:.0f}kg Iz={I_Z:.0f} mu*g={MU_G_CAP}m/s2 | ArrowSigma={ARROW_NOISE_DEG}deg"
    )
    print("-" * 164)
    summarize("Naive 1s Blind (+-3.2m)", naive_32)
    summarize("Horizon-Safe 1s (+-3.2m)", safe_32)
    summarize("Naive 1s Blind (+-4.5m)", naive_45)
    summarize("Horizon-Safe 1s (+-4.5m)", safe_45)
    print("-" * 164)

    n32_fails = [r for r in naive_32 if not r.survived]
    s32_fails = [r for r in safe_32 if not r.survived]
    s_ps_maxes = [max(abs(f.cte_m) for f in r.frames if f.t > 3.0) for r in safe_32 if any(f.t > 3.0 for f in r.frames)]
    n_ps_maxes = [max(abs(f.cte_m) for f in r.frames if f.t > 3.0) for r in naive_32 if any(f.t > 3.0 for f in r.frames)]
    print(
        f"  Post-Spawn (t>3s) Worst CTE (+-3.2m): Horizon-Safe 1s = {max(s_ps_maxes):.2f}m (Median {np.median(s_ps_maxes):.2f}m) "
        f"vs Naive 1s = {max(n_ps_maxes):.2f}m (Median {np.median(n_ps_maxes):.2f}m)"
    )
    print(f"  Naive 1s Blind +-3.2m Deaths ({len(n32_fails)}):", [(r.label, r.archetype, f"@{r.elapsed_sec:.1f}s", f"OD:+{r.max_overdrive_m:.1f}m", f"PkSlip:{r.peak_slip_deg:.1f}d") for r in n32_fails[:12]])
    if s32_fails:
        print(f"  Horizon-Safe 1s +-3.2m Deaths ({len(s32_fails)}):", [(r.label, r.archetype, f"@{r.elapsed_sec:.1f}s", f"MaxCTE:{r.max_cte_m:.2f}m") for r in s32_fails])
    else:
        print("  Horizon-Safe 1s +-3.2m Deaths (0): 100/100 PERFECT SURVIVAL!")

    if not args.no_video:
        t2 = time.time()
        p_mp4 = OUT_DIR / "sim_1sec_blind_horizon_comparison.mp4"
        p_png = OUT_DIR / "sim_1sec_blind_horizon_100grid.png"
        render_blind_100grid_png(routes, naive_32, safe_32, naive_45, safe_45, params, p_png)
        render_blind_comparison_mp4(routes, naive_32, safe_32, params, p_mp4)
        ren_dt = time.time() - t2
        print(f"Rendered visual proof artifacts in {ren_dt:.2f}s:")
        print(f"  MP4 (Split Fog-of-War) : {p_mp4} ({p_mp4.stat().st_size / (1024 * 1024):.2f} MB)")
        print(f"  PNG (10x10 100-Route)  : {p_png} ({p_png.stat().st_size / 1024:.1f} KB)")
    print("=" * 164)
    return 0


if __name__ == "__main__":
    sys.exit(main())
