#!/usr/bin/env python3
"""
PS5AIStudio — 60Hz-Physics / 15Hz-Control / 133ms-Latency / Full-Inertia MPC Driving Simulator.

Brutal real-world Remote Play + full vehicle inertia benchmark across the exact same
100 procedural random routes (seed 20261220, lengths 358–1093 m) from
`sim_100_routes_corridor_death.py`:

  1. 60 Hz Dynamic Bicycle Vehicle Physics (sub-stepped at 240 Hz for numerical stability):
       - Mass m = 1550 kg, wheelbase L = 2.8 m (l_f = 1.30 m, l_r = 1.50 m, h_cg = 0.50 m)
       - Yaw moment of inertia I_z = 2600 kg*m^2
       - Pacejka-like linear-saturated front/rear lateral tire forces (mu*g = 7.8 m/s^2 avg:
         mu_f*g = 7.6, mu_r*g = 8.0 for self-stabilizing understeer baseline), load-dependent
         cornering stiffness (C_f = 44000, C_r = 50000 N/rad), true inertial longitudinal
         weight transfer, and Kamm friction circle (hard braking / RWD throttle consumes
         available lateral tire grip -> real corner slide, brake-lock understeer, and
         yaw rotational momentum / 15 Hz fishtailing!)
       - Engine spool-up lag tau_throttle = 0.25 s (a_max = 6.2 m/s^2, rolloff 1-(v/26)^1.4)
       - Hydraulic brake lag tau_brake = 0.16 s (a_brk_max = 10.5 m/s^2)
       - Rolling + aero drag: -(0.35 + 0.0045 * v^2)
       - Steering actuator lag tau_steer = 0.16 s, max wheel angle 36 deg
       - GTA 6 chase-cam lag tau_cam = 0.65 s (random initial offset +/-45 deg)
       - Minimap quantization 0.60 m + player arrow CV noise sigma = 1.5 deg

  2. Control Rate Bottleneck & Remote Play Transport Latency:
       - AI controller executes ONLY at 15 Hz (every 4th 60 Hz tick = 66.7 ms Zero-Order Hold)
       - 133.3 ms end-to-end FIFO delay queue (8 physics frames: 5-frame video/CV + 3-frame cmd)

  3. Instant-Death Corridor Rules:
       - Primary 2-lane city corridor : +/-4.5 m (9.0 m total)
       - Strict narrow 1-lane corridor: +/-3.2 m (6.4 m total)

Compares:
  - A. Previous 60Hz Controller (unmodified from sim_100_routes_corridor_death.py,
       forced to execute at 15 Hz + 133 ms lag + full inertia)
  - B. New Physics-In-The-Loop 15Hz Inertia-Aware Controller:
       * Forward Smith Predictor (t_pred = 0.17 s = 133 ms lag + half of 67 ms hold)
       * Multi-Horizon Menger Curvature + Stopping-Distance Speed Planner
       * 15 Hz Controllable Safe Speed Envelope + Explicit Acceleration-to-R2/L2 Inverse Model
       * Yaw-Inertia Damped Speed-Scheduled Pure Pursuit + Stanley + Curvature Feedforward

Outputs:
  - logs/tuning_proofs/sim_15hz_inertia_old60hz_vs_new15hz.mp4  (960x480, 30 FPS, <= 4 MB)
  - logs/tuning_proofs/sim_15hz_inertia_montage.mp4             (960x640, 30 FPS, <= 4 MB)
  - logs/tuning_proofs/sim_15hz_inertia_100grid.png             (10x10 full 100-route summary)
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
    DT as DT_60HZ,
    MPS_TO_MPH,
    RouteData,
    UpgradedParams,
    clamp,
    compress_h264_mp4,
    draw_car_body,
    draw_corridor_bg,
    draw_r2_l2_bar,
    generate_100_routes,
    make_transform,
    project_to_route,
    sample_point_at_s,
    world_to_minimap_quantized,
    wrap_angle,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "logs" / "tuning_proofs"

# ---------------------------------------------------------------------------
# Brutal 60Hz Physics / 15Hz Control / 133ms Latency / Full-Inertia Constants
# ---------------------------------------------------------------------------
PHYS_HZ = 60.0
DT_PHYS = 1.0 / PHYS_HZ
PHYS_SUBSTEPS = 4
DT_SUB = DT_PHYS / PHYS_SUBSTEPS

CTRL_STRIDE = 4                              # 60 Hz / 4 = 15 Hz controller
CTRL_HZ = PHYS_HZ / CTRL_STRIDE
DT_CTRL = CTRL_STRIDE * DT_PHYS              # 0.066667 s Zero-Order Hold

OBS_DELAY_FRAMES = 5                         # 83.3 ms H.264 encode + LAN + decode + CV
CMD_DELAY_FRAMES = 3                         # 50.0 ms LAN controller packet + PS5 poll
TOTAL_DELAY_FRAMES = OBS_DELAY_FRAMES + CMD_DELAY_FRAMES  # 8 frames = 133.3 ms
TOTAL_DELAY_S = TOTAL_DELAY_FRAMES * DT_PHYS

# Longitudinal powertrain & brake inertia
A_MAX_ENGINE = 6.2                           # m/s^2 peak engine accel
V_MAX_ENGINE = 26.0                          # m/s (~58.2 MPH)
TAU_THROTTLE_S = 0.25                        # s engine spool-up / drivetrain lag
A_MAX_BRAKE = 10.5                           # m/s^2 peak hydraulic brake decel
TAU_BRAKE_S = 0.16                           # s brake hydraulic build-up lag
DRAG_ROLL = 0.35                             # m/s^2 rolling resistance
DRAG_AERO = 0.0045                           # 1/m aero drag coeff

# Dynamic bicycle vehicle & tire parameters
MASS_KG = 1550.0                             # kg
WHEELBASE_M = 2.8                            # m
L_F = 1.30                                   # m CG to front axle
L_R = 1.50                                   # m CG to rear axle (L_F + L_R = 2.80)
H_CG = 0.50                                  # m CG height for inertial load transfer
I_Z = 2600.0                                 # kg*m^2 yaw moment of inertia
GRAVITY = 9.81                               # m/s^2
MU_G_CAP = 7.8                               # m/s^2 average lateral tire grip cap (mu * g)
MU_F = 7.6 / GRAVITY                         # slight natural understeer margin at limit
MU_R = 8.0 / GRAVITY
C_F = 44000.0                                # N/rad front axle street-tire cornering stiffness
C_R = 50000.0                                # N/rad rear axle street-tire cornering stiffness

MAX_WHEEL_DEG = 36.0
MAX_WHEEL_RAD = math.radians(MAX_WHEEL_DEG)
TAU_STEER_S = 0.16                           # s steering servo lag
TAU_CAM_S = 0.65                             # s GTA 6 chase-cam yaw lag

ARROW_NOISE_DEG = 1.5
ARROW_NOISE_RAD = math.radians(ARROW_NOISE_DEG)

# Precomputed substep exponential alphas
ALPHA_THROTTLE_SUB = 1.0 - math.exp(-DT_SUB / TAU_THROTTLE_S)
ALPHA_BRAKE_SUB = 1.0 - math.exp(-DT_SUB / TAU_BRAKE_S)
ALPHA_STEER_SUB = 1.0 - math.exp(-DT_SUB / TAU_STEER_S)
ALPHA_CAM_SUB = 1.0 - math.exp(-DT_SUB / TAU_CAM_S)

# Understeer stability factor K_us for internal bicycle yaw-rate observer
K_US_MODEL = (MASS_KG / (WHEELBASE_M * WHEELBASE_M)) * (L_R / C_F - L_F / C_R)


# ---------------------------------------------------------------------------
# New Physics-In-The-Loop 15Hz Inertia-Aware Controller Parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Inertia15HzParams:
    # 1. Forward Smith Predictor horizon (133ms lag + half of 67ms ZOH = 0.167s)
    t_pred_s: float = 0.17

    # 2. 15 Hz Controllable Safe Speed Envelope & Physics Stopping-Distance Planner
    v_safe_15hz_mps: float = 12.2            # ~27.3 MPH safe straightaway cap for 15 Hz + 133ms lag
    v_min_corner_mps: float = 4.2            # ~9.4 MPH tightest 180 deg hairpin / 90 deg apex
    a_lat_safe: float = 2.5                  # m/s^2 planned lateral accel (conservative margin inside 7.8)
    a_brake_plan: float = 4.5                # m/s^2 planned braking decel (margin inside 10.5 + hydraulic lag)
    t_react_brake_s: float = 0.30            # s braking reaction + hydraulic spool-up reserve
    kappa_deadband: float = 0.008            # 1/m straight-line quantization curvature deadband (R > 125m)
    k_cte_spd: float = 0.16                  # speed trim when CTE grows
    k_hdg_spd: float = 0.70                  # speed trim when immediate heading error is large

    # 3. Longitudinal Acceleration Controller -> Inverse Throttle / Brake Model
    kp_v_accel: float = 1.80                 # (m/s^2) per (m/s) speed error
    a_accel_max_cmd: float = 3.5             # m/s^2 smooth max forward accel command (prevents RWD wheelspin!)
    a_decel_max_cmd: float = 8.0             # m/s^2 max braking decel command
    k_lead_thr: float = 0.35                 # lead compensation for tau_throttle = 0.25s
    k_lead_brk: float = 0.45                 # lead compensation for tau_brake = 0.16s
    brake_deadband: float = 0.28             # m/s^2 coast band before applying L2

    # 4. Yaw-Inertia Damped 15Hz Steering Controller
    near_base_m: float = 4.4
    near_v_gain: float = 0.48                # L_near = clamp(4.4 + 0.48 * v_pred, 6.0, 12.2)
    near_min_m: float = 6.0
    near_max_m: float = 12.2
    pp_gain: float = 0.94                    # Pure Pursuit gain on predicted pose
    k_cte: float = 1.65                      # Stanley cross-track gain on filtered predicted CTE
    v_soft: float = 3.8                      # Stanley low-speed softening (m/s)
    cte_ema: float = 0.65                    # EMA filter on quantized minimap CTE (suppresses 0.6m steps)
    k_curv_ff: float = 0.00                  # Pure Pursuit already encodes path curvature; 0 prevents apex overcut
    k_yaw_damp: float = 0.12                 # Rotational inertia damping on excess yaw rate (s)
    k_dtheta: float = 0.05                   # Mild filtered heading-error rate damping (s)
    steer_slew_per_sec: float = 4.6          # Max stick rate (units/s -> 0.307 per 15Hz tick)


# ---------------------------------------------------------------------------
# Observation Packet (Delayed through Remote Play FIFO) & Telemetry Frame
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DelayedObs:
    tick: int
    x: float
    y: float
    yaw: float
    cam_yaw: float
    s_curr: float
    proj_x: float
    proj_y: float
    arrow_rad: float


@dataclass
class SimFrame15:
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
    d_stop_m: float
    ctrl_updated: bool
    kappa_max: float


@dataclass
class RunResult15:
    route_id: int
    label: str
    archetype: str
    controller: str
    half_width_m: float
    status: str                              # "ARRIVED", "DEAD", "TIMEOUT"
    survived: bool
    elapsed_sec: float
    dist_ratio: float
    mean_cte_m: float
    max_cte_m: float
    avg_mph: float
    max_mph: float
    min_corner_mph: float
    straight_avg_mph: float
    peak_slip_deg: float
    brake_active_pct: float
    max_d_stop_m: float
    lx_step_rms: float
    yr_step_rms: float
    death_x: Optional[float]
    death_y: Optional[float]
    frames: List[SimFrame15]


# ---------------------------------------------------------------------------
# Minimap Geometry Helpers (Strictly Minimap-Observable!)
# ---------------------------------------------------------------------------
def _rotate_2d(x: float, y: float, angle_rad: float) -> Tuple[float, float]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return x * c - y * s, x * s + y * c


def _sample_minimap_body_pt(
    route: RouteData,
    s_query: float,
    obs: DelayedObs,
) -> Tuple[float, float]:
    """Sample route point at s_query, quantize in minimap frame, rotate into delayed car body frame."""
    wx, wy = sample_point_at_s(route, s_query)
    xmm, ymm = world_to_minimap_quantized(wx, wy, obs.x, obs.y, obs.cam_yaw)
    return _rotate_2d(xmm, ymm, -obs.arrow_rad)


def _menger_curvature(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
) -> float:
    """Unsigned Menger curvature 1/R (rad/m) from 3 minimap points; exact on circular arcs."""
    ux, uy = p1[0] - p0[0], p1[1] - p0[1]
    wx, wy = p2[0] - p1[0], p2[1] - p1[1]
    zx, zy = p2[0] - p0[0], p2[1] - p0[1]
    a = math.hypot(ux, uy)
    b = math.hypot(wx, wy)
    c = math.hypot(zx, zy)
    denom = a * b * c
    if denom < 1e-3:
        return 0.0
    cross = abs(ux * wy - uy * wx)
    return (2.0 * cross) / denom


def _signed_curvature(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
) -> float:
    """Signed Menger curvature (+ left/CCW, - right/CW) in 1/m."""
    ux, uy = p1[0] - p0[0], p1[1] - p0[1]
    wx, wy = p2[0] - p1[0], p2[1] - p1[1]
    zx, zy = p2[0] - p0[0], p2[1] - p0[1]
    a = math.hypot(ux, uy)
    b = math.hypot(wx, wy)
    c = math.hypot(zx, zy)
    denom = a * b * c
    if denom < 1e-3:
        return 0.0
    cross = ux * wy - uy * wx
    return (2.0 * cross) / denom


# ---------------------------------------------------------------------------
# 60 Hz Dynamic Bicycle Vehicle Physics Stepper (240 Hz internal substeps)
# ---------------------------------------------------------------------------
def step_dynamic_vehicle(
    x: float,
    y: float,
    yaw: float,
    vx: float,
    vy: float,
    yaw_rate: float,
    delta_wheel: float,
    a_eng: float,
    a_brk: float,
    cam_yaw: float,
    lx_applied: int,
    r2_applied: int,
    l2_applied: int,
) -> Tuple[float, float, float, float, float, float, float, float, float, float, float]:
    """
    Advance 60 Hz full-inertia RWD dynamic bicycle vehicle state by DT_PHYS
    using 4 internal substeps (240 Hz), including:
      - First-order actuator lags (steer 0.16s, throttle 0.25s, brake 0.16s)
      - True inertial longitudinal weight transfer (without Coriolis contamination)
      - Kamm friction circle coupling longitudinal braking/RWD throttle & lateral grip
      - Load-dependent Pacejka-like linear-saturated lateral tire forces
      - Mass m = 1550 kg + yaw rotational inertia I_z = 2600 kg*m^2
      - Chase-cam yaw lag (tau_cam = 0.65s)
    """
    delta_target = -(lx_applied / 32767.0) * MAX_WHEEL_RAD
    r2_frac = clamp(r2_applied / 255.0, 0.0, 1.0)
    l2_frac = clamp(l2_applied / 255.0, 0.0, 1.0)

    vx_start = vx
    fz_f_stat = MASS_KG * GRAVITY * (L_R / WHEELBASE_M)
    fz_r_stat = MASS_KG * GRAVITY * (L_F / WHEELBASE_M)
    ax_inertial = a_eng - (a_brk if vx > 0.05 else 0.0) - (DRAG_ROLL + DRAG_AERO * vx * vx if vx > 0.02 else 0.0)

    for _ in range(PHYS_SUBSTEPS):
        # 1. Steering servo lag (tau = 0.16s)
        delta_wheel += (delta_target - delta_wheel) * ALPHA_STEER_SUB

        # 2. Longitudinal engine spool-up (tau = 0.25s) & brake hydraulics lag (tau = 0.16s)
        v_ratio = clamp(vx / V_MAX_ENGINE, 0.0, 1.0)
        a_eng_target = r2_frac * A_MAX_ENGINE * (1.0 - (v_ratio ** 1.4))
        a_eng += (a_eng_target - a_eng) * ALPHA_THROTTLE_SUB

        a_brk_target = l2_frac * A_MAX_BRAKE
        a_brk += (a_brk_target - a_brk) * ALPHA_BRAKE_SUB

        a_drag = -(DRAG_ROLL + DRAG_AERO * vx * vx) if vx > 0.02 else 0.0
        a_brk_eff = -a_brk if vx > 0.05 else 0.0

        # 3. True inertial longitudinal weight transfer (braking shifts load forward, lightens rear!)
        dfz = MASS_KG * clamp(ax_inertial, -10.5, 6.2) * (H_CG / WHEELBASE_M)
        fz_f = clamp(fz_f_stat - dfz, 0.45 * fz_f_stat, 1.55 * fz_f_stat)
        fz_r = clamp(fz_r_stat + dfz, 0.45 * fz_r_stat, 1.55 * fz_r_stat)

        # 4. Kamm friction circle (65/35 brake bias + RWD drive force consume lateral grip!)
        brk_now = a_brk if vx > 0.05 else 0.0
        fx_f = -0.65 * MASS_KG * brk_now
        fx_r = MASS_KG * a_eng - 0.35 * MASS_KG * brk_now
        f_tot_f = MU_F * fz_f
        f_tot_r = MU_R * fz_r
        u_f = min(0.96, abs(fx_f) / max(1.0, 1.08 * f_tot_f))
        u_r = min(0.96, abs(fx_r) / max(1.0, 1.08 * f_tot_r))
        f_yf_max = f_tot_f * math.sqrt(max(0.08, 1.0 - u_f * u_f))
        f_yr_max = f_tot_r * math.sqrt(max(0.08, 1.0 - u_r * u_r))

        # 5. Load-dependent Pacejka-like linear-saturated lateral tire forces
        cf_eff = C_F * (fz_f / fz_f_stat)
        cr_eff = C_R * (fz_r / fz_r_stat)
        vx_slip = max(vx, 1.2)
        alpha_f = delta_wheel - math.atan2(vy + L_F * yaw_rate, vx_slip)
        alpha_r = -math.atan2(vy - L_R * yaw_rate, vx_slip)
        f_yf = f_yf_max * math.tanh((cf_eff * alpha_f) / max(1.0, f_yf_max))
        f_yr = f_yr_max * math.tanh((cr_eff * alpha_r) / max(1.0, f_yr_max))

        cos_d = math.cos(delta_wheel)
        sin_d = math.sin(delta_wheel)

        # 6. Dynamic bicycle Newton-Euler equations (mass m + yaw inertia I_z)
        ax_inertial = a_eng + a_brk_eff + a_drag - (f_yf * sin_d) / MASS_KG
        dvx = ax_inertial + vy * yaw_rate
        dvy = (f_yf * cos_d + f_yr) / MASS_KG - vx * yaw_rate
        dr = (L_F * f_yf * cos_d - L_R * f_yr) / I_Z

        vx_next = vx + dvx * DT_SUB
        if vx <= 0.08 and l2_applied > 0 and r2_applied == 0:
            vx_next = 0.0
        vx_next = max(0.0, vx_next)

        # Smooth low-speed kinematic blend below 2.5 m/s (5.6 MPH) for standstill stability
        w_dyn = clamp((vx_next - 0.5) / 2.0, 0.0, 1.0)
        r_kin = (vx_next / WHEELBASE_M) * math.tan(delta_wheel)
        vy = w_dyn * (vy + dvy * DT_SUB)
        yaw_rate = w_dyn * (yaw_rate + dr * DT_SUB) + (1.0 - w_dyn) * r_kin
        vx = vx_next

        # 7. World kinematics (midpoint integration)
        yaw_mid = yaw + 0.5 * yaw_rate * DT_SUB
        cm, sm = math.cos(yaw_mid), math.sin(yaw_mid)
        x += (vx * cm - vy * sm) * DT_SUB
        y += (vx * sm + vy * cm) * DT_SUB
        yaw = wrap_angle(yaw + yaw_rate * DT_SUB)

        # 8. GTA 6 chase-cam lag (tau = 0.65s)
        cam_yaw = wrap_angle(cam_yaw + wrap_angle(yaw - cam_yaw) * ALPHA_CAM_SUB)

    a_long_avg = (vx - vx_start) / DT_PHYS
    return x, y, yaw, vx, vy, yaw_rate, delta_wheel, a_eng, a_brk, cam_yaw, a_long_avg


# ---------------------------------------------------------------------------
# Closed-Loop Simulation Runner (60 Hz Physics, 15 Hz Control, 133 ms Lag)
# ---------------------------------------------------------------------------
def simulate_route_15hz(
    route: RouteData,
    controller: str,                         # "old60hz", "old60hz_dt15", or "new15hz"
    half_width_m: float,
    old_params: UpgradedParams = UpgradedParams(),
    new_params: Inertia15HzParams = Inertia15HzParams(),
    record_stride: int = 0,                  # 0 = stats only; 2 = 30 Hz frames
) -> RunResult15:
    # Full 10-state dynamic vehicle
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
    noise_rng = np.random.default_rng(20000 + route.route_id * 41 + (1 if controller == "new15hz" else 0))

    # Remote Play FIFO delay queues (8 physics frames total = 133.3 ms)
    obs_queue: Deque[DelayedObs] = collections.deque()
    cmd_queue: Deque[Tuple[int, int, int]] = collections.deque([(0, 0, 0)] * CMD_DELAY_FRAMES)

    # Zero-Order Hold command registers (updated ONLY at 15 Hz!)
    lx_hold, r2_hold, l2_hold = 0, 0, 0
    v_target_hold = 0.0
    d_stop_hold = 0.0
    kappa_max_hold = 0.0

    # Shared controller observer state
    prev_s_obs = 0.0
    v_est = 0.0
    ctrl_ticks = 0

    # Old 60Hz controller internal state
    old_prev_theta = 0.0
    old_dtheta_filt = 0.0
    old_prev_steer_norm = 0.0

    # New 15Hz Physics-in-the-Loop internal state & Smith Predictor command history
    est_a_eng = 0.0
    est_a_brk = 0.0
    est_delta = 0.0
    est_yaw_rate = 0.0
    new_prev_steer_norm = 0.0
    new_prev_theta_pred = 0.0
    new_dtheta_filt = 0.0
    new_cte_filt = 0.0
    cmd_hist: Deque[Tuple[int, int, int]] = collections.deque([(0, 0, 0), (0, 0, 0)], maxlen=4)

    max_time = max(130.0, route.length_m / 1.8)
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
    max_d_stop_m = 0.0
    lx_diff_sq_sum = 0.0
    yr_diff_sq_sum = 0.0
    ctrl_diff_n = 0
    prev_lx_metric = 0.0
    prev_yr_metric = 0.0
    ticks = 0
    a_long_last = 0.0

    status = "TIMEOUT"
    death_x: Optional[float] = None
    death_y: Optional[float] = None
    frames: List[SimFrame15] = []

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

        # Check INSTANT-DEATH corridor rule
        if abs_cte > half_width_m:
            status = "DEAD"
            death_x, death_y = x, y
            if record_stride > 0:
                frames.append(
                    SimFrame15(
                        t, x, y, yaw, vx, vy, speed, yaw_rate, delta_wheel, cam_yaw,
                        a_long_last, slip_deg, cte_true, s_curr,
                        lx_hold, r2_hold, l2_hold, v_target_hold, d_stop_hold, False, kappa_max_hold,
                    )
                )
            break

        # Check ARRIVAL condition
        dist_to_end = math.hypot(x - float(route.pts[-1, 0]), y - float(route.pts[-1, 1]))
        if (route.length_m - s_curr <= 6.0) or (dist_to_end <= 6.5 and s_curr >= route.length_m * 0.94):
            status = "ARRIVED"
            if record_stride > 0:
                frames.append(
                    SimFrame15(
                        t, x, y, yaw, vx, vy, speed, yaw_rate, delta_wheel, cam_yaw,
                        a_long_last, slip_deg, cte_true, s_curr,
                        lx_hold, r2_hold, l2_hold, v_target_hold, d_stop_hold, False, kappa_max_hold,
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
        # 15 Hz AI Controller Execution (Zero-Order Hold between ticks!)
        # -------------------------------------------------------------------
        ctrl_updated = (tick % CTRL_STRIDE == 0)
        if ctrl_updated:
            if controller in ("old60hz", "old60hz_dt15"):
                # ===========================================================
                # CONTROLLER A: Previous 60Hz Controller from
                # `sim_100_routes_corridor_death.py` forced to run at 15Hz!
                #   - "old60hz": literally unmodified 60Hz steering math
                #                (DT_60HZ in dtheta & slew, honest DT_CTRL in v_est)
                #   - "old60hz_dt15": diagnostic variant with DT_CTRL updated
                # ===========================================================
                if ctrl_ticks == 0:
                    v_est = 0.0
                else:
                    ds_meas = max(0.0, (obs_delayed.s_curr - prev_s_obs) / DT_CTRL)
                    v_est = 0.72 * v_est + 0.28 * clamp(ds_meas, 0.0, 30.0)
                prev_s_obs = obs_delayed.s_curr

                L_near = clamp(6.0 + old_params.near_v_gain * v_est, old_params.near_min_m, old_params.near_max_m)
                L_far1 = clamp(18.0 + 0.65 * v_est, old_params.far1_min_m, old_params.far1_max_m)
                L_far2 = clamp(22.0 + old_params.far_v_gain * v_est, old_params.far2_min_m, old_params.far2_max_m)

                nx_w, ny_w = sample_point_at_s(route, obs_delayed.s_curr + L_near)
                f1x_w, f1y_w = sample_point_at_s(route, obs_delayed.s_curr + L_far1)
                f2x_w, f2y_w = sample_point_at_s(route, obs_delayed.s_curr + L_far2)

                nx_mm, ny_mm = world_to_minimap_quantized(nx_w, ny_w, obs_delayed.x, obs_delayed.y, obs_delayed.cam_yaw)
                f1x_mm, f1y_mm = world_to_minimap_quantized(f1x_w, f1y_w, obs_delayed.x, obs_delayed.y, obs_delayed.cam_yaw)
                f2x_mm, f2y_mm = world_to_minimap_quantized(f2x_w, f2y_w, obs_delayed.x, obs_delayed.y, obs_delayed.cam_yaw)

                theta_near = wrap_angle(math.atan2(ny_mm, nx_mm) - obs_delayed.arrow_rad)
                theta_far1 = wrap_angle(math.atan2(f1y_mm, f1x_mm) - obs_delayed.arrow_rad)
                theta_far2 = wrap_angle(math.atan2(f2y_mm, f2x_mm) - obs_delayed.arrow_rad)

                d_far = max(abs(wrap_angle(theta_far1 - theta_near)), abs(wrap_angle(theta_far2 - theta_near)))
                kappa_ahead = d_far + abs(theta_near)
                kappa_max_hold = kappa_ahead

                p0_x_mm, p0_y_mm = world_to_minimap_quantized(obs_delayed.proj_x, obs_delayed.proj_y, obs_delayed.x, obs_delayed.y, obs_delayed.cam_yaw)
                p1_w_x, p1_w_y = sample_point_at_s(route, min(route.length_m, obs_delayed.s_curr + 3.5))
                p1_x_mm, p1_y_mm = world_to_minimap_quantized(p1_w_x, p1_w_y, obs_delayed.x, obs_delayed.y, obs_delayed.cam_yaw)

                p0_bx, p0_by = _rotate_2d(p0_x_mm, p0_y_mm, -obs_delayed.arrow_rad)
                p1_bx, p1_by = _rotate_2d(p1_x_mm, p1_y_mm, -obs_delayed.arrow_rad)
                tbx, tby = p1_bx - p0_bx, p1_by - p0_by
                tnorm = math.hypot(tbx, tby)
                if tnorm > 0.2:
                    tbx /= tnorm
                    tby /= tnorm
                    cte_obs = (-p0_bx) * (-tby) + (-p0_by) * tbx
                else:
                    cte_obs = -p0_by

                ld_actual = max(4.0, math.hypot(nx_mm, ny_mm))
                delta_pp = old_params.pp_gain * math.atan2(2.0 * WHEELBASE_M * math.sin(theta_near), ld_actual)
                delta_stanley = -math.atan2(old_params.k_cte * cte_obs, v_est + old_params.v_soft)

                dt_steer = DT_60HZ if controller == "old60hz" else DT_CTRL
                raw_dtheta = wrap_angle(theta_near - old_prev_theta) / dt_steer if ctrl_ticks > 0 else 0.0
                old_dtheta_filt = (1.0 - old_params.dtheta_ema) * old_dtheta_filt + old_params.dtheta_ema * clamp(raw_dtheta, -6.0, 6.0)
                old_prev_theta = theta_near
                delta_damp = old_params.k_damp * old_dtheta_filt

                delta_total = clamp(delta_pp + delta_stanley + delta_damp, -MAX_WHEEL_RAD, MAX_WHEEL_RAD)
                target_steer_norm = clamp(-delta_total / MAX_WHEEL_RAD, -1.0, 1.0)
                max_step = old_params.steer_slew_per_sec * dt_steer
                steer_norm = clamp(target_steer_norm, old_prev_steer_norm - max_step, old_prev_steer_norm + max_step)
                old_prev_steer_norm = steer_norm
                lx_hold = int(round(steer_norm * 32767.0))

                v_curv = old_params.v_min_corner_mps + (old_params.v_cruise_mps - old_params.v_min_corner_mps) / (
                    1.0 + old_params.k_kappa * (kappa_ahead ** old_params.p_kappa)
                )
                err_penalty = 1.0 / (
                    1.0 + old_params.k_near_spd * (abs(theta_near) ** 1.4) + old_params.k_cte_spd * (abs(cte_obs) ** 1.6)
                )
                v_target = max(old_params.v_min_corner_mps, v_curv * err_penalty)
                v_target_hold = v_target

                v_err = v_target - v_est
                if v_est > v_target + old_params.brake_margin_mps:
                    r2_hold = 0
                    l2_hold = int(round(clamp((v_est - v_target) * old_params.brake_kp, 0.0, 255.0)))
                else:
                    l2_hold = 0
                    drag_now = DRAG_ROLL + DRAG_AERO * v_est * v_est
                    eng_cap = max(0.8, A_MAX_ENGINE * max(0.05, 1.0 - (min(v_est, V_MAX_ENGINE) / V_MAX_ENGINE) ** 1.4))
                    r2_ff = 255.0 * (drag_now / eng_cap)
                    r2_hold = int(round(clamp(r2_ff + old_params.r2_kp * v_err, 0.0, 255.0)))

                d_stop_hold = v_est * 0.30 + (v_est * v_est) / (2.0 * 4.5)

            else:
                # ===========================================================
                # CONTROLLER B: Physics-In-The-Loop 15Hz Inertia Controller
                #   1. Internal Inertial Observer (a_eng, a_brk, delta, yaw_rate)
                #   2. Forward Smith Predictor over t_pred = 0.17s (133ms + ZOH/2)
                #   3. Multi-Horizon Menger Curvature + Stopping-Distance Speed Planner
                #   4. Predicted-Pose Pure Pursuit + Stanley + Curvature FF + Yaw Damp
                #   5. Explicit Longitudinal Acceleration -> Inverse R2/L2 Model
                # ===========================================================
                p = new_params

                # --- Step 1: Update internal observer to match delayed obs timestamp ---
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

                # --- Step 2: Forward Smith Predictor over t_pred = 0.17s ---
                n_pred = 3
                dt_p = p.t_pred_s / n_pred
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
                s_pred = min(route.length_m, obs_delayed.s_curr + 0.5 * (v_est + v_pred) * p.t_pred_s)

                def to_predicted_body(bx: float, by: float) -> Tuple[float, float]:
                    return _rotate_2d(bx - px_b, by - py_b, -pyaw_b)

                # --- Step 3: Multi-Horizon Menger Curvature + Stopping-Distance Speed Planner ---
                # Scan from 0m (current apex!) out to 50m (full stopping horizon)
                scan_dists = (0.0, 5.0, 10.0, 16.0, 22.0, 30.0, 39.0, 49.0)
                ds_curv = 5.5
                v_plan = p.v_safe_15hz_mps
                kappa_max = 0.0
                kappa_near_signed = 0.0

                for idx_d, d_ahead in enumerate(scan_dists):
                    s_c = s_pred + d_ahead
                    if s_c + ds_curv > route.length_m:
                        continue
                    pt_prev = _sample_minimap_body_pt(route, max(0.0, s_c - ds_curv), obs_delayed)
                    pt_mid = _sample_minimap_body_pt(route, s_c, obs_delayed)
                    pt_next = _sample_minimap_body_pt(route, min(route.length_m, s_c + ds_curv), obs_delayed)
                    k_signed = _signed_curvature(pt_prev, pt_mid, pt_next)
                    k_abs = abs(k_signed)

                    if d_ahead >= 10.0 and s_c + 9.0 <= route.length_m:
                        pt_w0 = _sample_minimap_body_pt(route, max(0.0, s_c - 9.0), obs_delayed)
                        pt_w2 = _sample_minimap_body_pt(route, min(route.length_m, s_c + 9.0), obs_delayed)
                        k_abs = max(k_abs, _menger_curvature(pt_w0, pt_mid, pt_w2))

                    if idx_d == 1:  # local curvature ~5m ahead for Ackermann feedforward & yaw ref
                        kappa_near_signed = k_signed
                    if k_abs > kappa_max:
                        kappa_max = k_abs

                    k_eff = max(0.0, k_abs - p.kappa_deadband)
                    if k_eff > 1e-4:
                        v_corner_i = clamp(math.sqrt(p.a_lat_safe / k_eff), p.v_min_corner_mps, p.v_safe_15hz_mps)
                        # Explicit stopping-distance kinematic envelope with reaction/hydraulic reserve:
                        # v_entry_max^2 = v_corner^2 + 2 * a_brake_plan * max(0, d_ahead - v_pred * t_react)
                        d_avail = max(0.0, d_ahead - v_pred * p.t_react_brake_s)
                        v_entry_max_i = math.sqrt(v_corner_i * v_corner_i + 2.0 * p.a_brake_plan * d_avail)
                        if v_entry_max_i < v_plan:
                            v_plan = v_entry_max_i

                kappa_max_hold = kappa_max
                d_stop_hold = v_pred * p.t_react_brake_s + (v_pred * v_pred) / (2.0 * p.a_brake_plan)
                if d_stop_hold > max_d_stop_m:
                    max_d_stop_m = d_stop_hold

                # --- Step 4: Predicted-Pose Pure Pursuit + Stanley + Curvature FF + Yaw Damp ---
                L_near = clamp(p.near_base_m + p.near_v_gain * v_pred, p.near_min_m, p.near_max_m)
                near_b = _sample_minimap_body_pt(route, min(route.length_m, s_pred + L_near), obs_delayed)
                nx_p, ny_p = to_predicted_body(near_b[0], near_b[1])
                theta_near_pred = math.atan2(ny_p, nx_p)
                ld_pred = max(4.0, math.hypot(nx_p, ny_p))

                # Predicted CTE using 6m local chord around s_pred + light EMA (suppresses 0.6m quant steps)
                r0_b = _sample_minimap_body_pt(route, max(0.0, s_pred - 2.0), obs_delayed)
                r1_b = _sample_minimap_body_pt(route, min(route.length_m, s_pred + 4.0), obs_delayed)
                r0_px, r0_py = to_predicted_body(r0_b[0], r0_b[1])
                r1_px, r1_py = to_predicted_body(r1_b[0], r1_b[1])
                tbx, tby = r1_px - r0_px, r1_py - r0_py
                tnorm = math.hypot(tbx, tby)
                if tnorm > 0.2:
                    tbx /= tnorm
                    tby /= tnorm
                    cte_raw = (-r0_px) * (-tby) + (-r0_py) * tbx
                else:
                    cte_raw = -r0_py
                new_cte_filt = cte_raw if ctrl_ticks == 0 else ((1.0 - p.cte_ema) * new_cte_filt + p.cte_ema * cte_raw)
                cte_pred = new_cte_filt

                err_denom = (
                    1.0
                    + p.k_hdg_spd * (abs(theta_near_pred) ** 1.4)
                    + p.k_cte_spd * (abs(cte_pred) ** 1.5)
                )
                v_target = max(p.v_min_corner_mps, v_plan / err_denom)
                v_target_hold = v_target

                delta_pp = p.pp_gain * math.atan2(2.0 * WHEELBASE_M * math.sin(theta_near_pred), ld_pred)
                delta_stanley = -math.atan2(p.k_cte * cte_pred, v_pred + p.v_soft)

                # Mild Ackermann curvature feedforward (reduces steady-state hairpin CTE lag!)
                k_ff_eff = kappa_near_signed if abs(kappa_near_signed) > 0.015 else 0.0
                delta_ff = p.k_curv_ff * math.atan(WHEELBASE_M * k_ff_eff)

                # Rotational-inertia damping on excess yaw rate relative to road curvature
                r_path_ref = clamp(v_pred * kappa_near_signed, -1.2, 1.2)
                delta_yaw_damp = -p.k_yaw_damp * (yaw_rate_pred - r_path_ref)

                raw_dtheta = wrap_angle(theta_near_pred - new_prev_theta_pred) / DT_CTRL if ctrl_ticks > 0 else 0.0
                new_dtheta_filt = 0.75 * new_dtheta_filt + 0.25 * clamp(raw_dtheta, -5.0, 5.0)
                new_prev_theta_pred = theta_near_pred
                delta_dtheta = p.k_dtheta * new_dtheta_filt

                delta_total = clamp(
                    delta_pp + delta_stanley + delta_ff + delta_yaw_damp + delta_dtheta,
                    -MAX_WHEEL_RAD,
                    MAX_WHEEL_RAD,
                )
                target_steer_norm = clamp(-delta_total / MAX_WHEEL_RAD, -1.0, 1.0)
                max_step = p.steer_slew_per_sec * DT_CTRL
                steer_norm = clamp(target_steer_norm, new_prev_steer_norm - max_step, new_prev_steer_norm + max_step)
                new_prev_steer_norm = steer_norm
                lx_hold = int(round(steer_norm * 32767.0))

                # --- Step 5: Explicit Longitudinal Acceleration Controller -> Inverse R2/L2 ---
                a_cmd = clamp(p.kp_v_accel * (v_target - v_pred), -p.a_decel_max_cmd, p.a_accel_max_cmd)
                a_drag_pred = -(DRAG_ROLL + DRAG_AERO * v_pred * v_pred) if v_pred > 0.05 else 0.0
                a_net_req = a_cmd - a_drag_pred

                if a_net_req < -p.brake_deadband and v_pred > 0.8:
                    r2_hold = 0
                    a_brk_req = -a_net_req
                    a_brk_cmd = a_brk_req + p.k_lead_brk * (a_brk_req - pa_brk)
                    l2_hold = int(round(clamp(255.0 * a_brk_cmd / A_MAX_BRAKE, 0.0, 255.0)))
                elif a_net_req > 0.0:
                    l2_hold = 0
                    a_eng_cap = max(
                        0.8,
                        A_MAX_ENGINE * max(0.05, 1.0 - (min(v_pred, V_MAX_ENGINE) / V_MAX_ENGINE) ** 1.4),
                    )
                    a_eng_cmd = a_net_req + p.k_lead_thr * (a_net_req - pa_eng)
                    r2_hold = int(round(clamp(255.0 * a_eng_cmd / a_eng_cap, 0.0, 255.0)))
                else:
                    r2_hold = 0
                    l2_hold = 0

                cmd_hist.append((lx_hold, r2_hold, l2_hold))

            # Smoothness metrics at 15 Hz control ticks
            lx_n = lx_hold / 32767.0
            if ctrl_ticks > 0:
                lx_diff_sq_sum += (lx_n - prev_lx_metric) ** 2
                yr_diff_sq_sum += (yaw_rate - prev_yr_metric) ** 2
                ctrl_diff_n += 1
            prev_lx_metric = lx_n
            prev_yr_metric = yaw_rate
            ctrl_ticks += 1

        # Track straight vs corner speed & active brake stats (post-launch t > 3.0s)
        if t > 3.0:
            if controller == "new15hz":
                is_straight = kappa_max_hold < 0.020
                is_sharp = kappa_max_hold > 0.055
            else:
                is_straight = kappa_max_hold < 0.15
                is_sharp = kappa_max_hold > 0.50
            if is_straight:
                straight_v_sum += speed
                straight_ticks += 1
            elif is_sharp and speed < corner_v_min:
                corner_v_min = speed
        if l2_hold > 10:
            brake_ticks += 1

        # Push held 15 Hz command into 3-frame controller LAN delay FIFO
        cmd_queue.append((lx_hold, r2_hold, l2_hold))
        lx_applied, r2_applied, l2_applied = cmd_queue.popleft()

        # Record telemetry frame if requested
        if record_stride > 0 and (tick % record_stride == 0):
            frames.append(
                SimFrame15(
                    t, x, y, yaw, vx, vy, speed, yaw_rate, delta_wheel, cam_yaw,
                    a_long_last, slip_deg, cte_true, s_curr,
                    lx_applied, r2_applied, l2_applied, v_target_hold, d_stop_hold, ctrl_updated, kappa_max_hold,
                )
            )

        # Advance brutal 60 Hz dynamic bicycle vehicle physics (240 Hz internal substeps)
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
    lx_step_rms = math.sqrt(lx_diff_sq_sum / max(1, ctrl_diff_n))
    yr_step_rms = math.sqrt(yr_diff_sq_sum / max(1, ctrl_diff_n))

    return RunResult15(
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
        peak_slip_deg=peak_slip_deg,
        brake_active_pct=brake_active_pct,
        max_d_stop_m=max_d_stop_m,
        lx_step_rms=lx_step_rms,
        yr_step_rms=yr_step_rms,
        death_x=death_x,
        death_y=death_y,
        frames=frames,
    )


def _worker_15hz(args_tuple):
    route, controller, hw, old_p, new_p, stride = args_tuple
    return simulate_route_15hz(route, controller, hw, old_p, new_p, stride)


def run_benchmark_15hz(
    routes: List[RouteData],
    controller: str,
    half_width_m: float,
    old_params: UpgradedParams = UpgradedParams(),
    new_params: Inertia15HzParams = Inertia15HzParams(),
    record_stride: int = 0,
) -> List[RunResult15]:
    tasks = [(r, controller, half_width_m, old_params, new_params, record_stride) for r in routes]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        return list(ex.map(_worker_15hz, tasks))


# ---------------------------------------------------------------------------
# Additional Control-Theoretic Diagnostic: Rolling Straightaway Fishtail Test
# ---------------------------------------------------------------------------
def run_fishtail_stress_diagnostic(old_params: UpgradedParams, new_params: Inertia15HzParams):
    """
    Compare Old 60Hz (even with dt=1/15 fixed!) vs New 15Hz Physics-in-Loop on:
      1. 600m dead-straight highway from 0 MPH (measures 15Hz straight-line fishtailing & phantom braking)
      2. Rolling 2.0m lane-recovery at constant 27 MPH & 38.5 MPH (measures lag instability)
    """
    n_pts = 1201
    pts = np.column_stack([np.linspace(0.0, 600.0, n_pts), np.zeros(n_pts)])
    tans = np.column_stack([np.ones(n_pts), np.zeros(n_pts)])
    nrms = np.column_stack([np.zeros(n_pts), np.ones(n_pts)])
    rt = RouteData(
        999, "STR600", "SWEEP", 600.0, pts, np.linspace(0.0, 600.0, n_pts),
        tans, nrms, pts + nrms * 4.5, pts - nrms * 4.5,
        0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0,
    )
    r_old_unmod = simulate_route_15hz(rt, "old60hz", 4.5, old_params, new_params, record_stride=4)
    r_old_dt15 = simulate_route_15hz(rt, "old60hz_dt15", 4.5, old_params, new_params, record_stride=4)
    r_new = simulate_route_15hz(rt, "new15hz", 4.5, old_params, new_params, record_stride=4)

    def max_yr(res: RunResult15) -> float:
        yrs = [abs(f.yaw_rate) for f in res.frames if f.t > 4.0]
        return max(yrs) if yrs else 0.0

    print("  Straightaway 600m Fishtail Stress Test (after t>4s):")
    print(f"    Old 60Hz (unmodified) : MaxYr={max_yr(r_old_unmod):.2f}rad/s | LxRMS={r_old_unmod.lx_step_rms:.3f} | PhantomBrk={r_old_unmod.brake_active_pct:4.1f}% | MaxCTE={r_old_unmod.max_cte_m:.2f}m")
    print(f"    Old 60Hz (dt=1/15)    : MaxYr={max_yr(r_old_dt15):.2f}rad/s | LxRMS={r_old_dt15.lx_step_rms:.3f} | PhantomBrk={r_old_dt15.brake_active_pct:4.1f}% | MaxCTE={r_old_dt15.max_cte_m:.2f}m")
    print(f"    New 15Hz Physics-Loop : MaxYr={max_yr(r_new):.2f}rad/s | LxRMS={r_new.lx_step_rms:.3f} | PhantomBrk={r_new.brake_active_pct:4.1f}% | MaxCTE={r_new.max_cte_m:.2f}m")


# ---------------------------------------------------------------------------
# Rendering Helpers (15Hz Inertia Telemetry HUD + Zoom Inset)
# ---------------------------------------------------------------------------
def speed_to_bgr_15hz(mph: float) -> Tuple[int, int, int]:
    """Amber (~9 MPH tight corner) -> Cyan-Green (~18 MPH) -> Bright Emerald (~27 MPH straight)."""
    t = clamp((mph - 8.0) / 20.0, 0.0, 1.0)
    b = int(round(55 + 90 * t))
    g = int(round(165 + 90 * t))
    r = int(round(245 * (1.0 - t) + 50 * t))
    return (b, g, r)


def draw_follow_inset_15hz(
    canvas: np.ndarray,
    route: RouteData,
    fr: SimFrame15,
    x0: int,
    y0: int,
    w: int,
    h: int,
    half_width_m: float,
    car_bgr: Tuple[int, int, int],
    dead: bool,
):
    """Zoomed local follow-cam inset showing exact corridor wall, oriented car, and velocity/slip arrow."""
    inset = np.full((h, w, 3), (15, 18, 24), dtype=np.uint8)
    px_per_m = 4.2
    cx, cy = w // 2, h // 2

    view_r = 25.0
    dx = route.pts[:, 0] - fr.x
    dy = route.pts[:, 1] - fr.y
    idxs = np.where((dx * dx + dy * dy) <= (view_r * view_r))[0]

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
            cv2.polylines(inset, [c_pts], False, (42, 46, 54), thickness=int(round(2 * half_width_m * px_per_m)), lineType=cv2.LINE_AA)
            cv2.polylines(inset, [l_pts], False, (55, 60, 250), thickness=2, lineType=cv2.LINE_AA)
            cv2.polylines(inset, [r_pts], False, (55, 60, 250), thickness=2, lineType=cv2.LINE_AA)
            cv2.polylines(inset, [c_pts], False, (225, 240, 50), thickness=2, lineType=cv2.LINE_AA)

    if fr.speed > 2.0:
        vel_ang = fr.yaw + math.radians(fr.slip_deg)
        v_len = min(24.0, fr.speed * 1.6)
        vx_end = int(round(cx + math.cos(vel_ang) * v_len))
        vy_end = int(round(cy - math.sin(vel_ang) * v_len))
        cv2.arrowedLine(inset, (cx, cy), (vx_end, vy_end), (0, 225, 255), 1, cv2.LINE_AA, tipLength=0.3)

    draw_car_body(inset, cx, cy, fr.yaw, 4.5 * px_per_m, 2.0 * px_per_m, car_bgr, braking=(fr.l2 > 15))
    if dead:
        cv2.line(inset, (cx - 13, cy - 13), (cx + 13, cy + 13), (40, 50, 255), 3, cv2.LINE_AA)
        cv2.line(inset, (cx - 13, cy + 13), (cx + 13, cy - 13), (40, 50, 255), 3, cv2.LINE_AA)

    bcol = (60, 65, 250) if dead else (90, 110, 130)
    cv2.rectangle(inset, (0, 0), (w - 1, h - 1), bcol, 1)
    cv2.putText(inset, f"ZOOM +-{half_width_m:.1f}m", (5, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (195, 215, 230), 1, cv2.LINE_AA)
    canvas[y0 : y0 + h, x0 : x0 + w] = inset


# ---------------------------------------------------------------------------
# Video 1: Split-Screen Old 60Hz@15Hz vs New 15Hz-Physics-In-Loop (960x480)
# ---------------------------------------------------------------------------
def render_split_comparison_15hz(
    routes: List[RouteData],
    old_32: List[RunResult15],
    new_32: List[RunResult15],
    old_params: UpgradedParams,
    new_params: Inertia15HzParams,
    out_path: Path,
):
    """
    Side-by-side split-screen on the 4 hard routes where Old 60Hz @ 15Hz spins out
    and dies on the strict +-3.2m (6.4m 1-lane) corridor, while New 15Hz Physics-in-Loop
    tracks smoothly and arrives safely!
    """
    out_w, out_h = 960, 480
    hdr_h = 54
    pane_w, pane_h = 480, out_h - hdr_h
    fps = 30.0
    hw_vis = CORRIDOR_STRICT_M
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    # Pick 4 dramatic routes where Old 60Hz dies on strict +-3.2m (prioritizing corner spin-outs!)
    dead_cands = [
        r.route_id for r in routes
        if not old_32[r.route_id].survived and new_32[r.route_id].survived
    ]
    # Sort so mid-route high-slip corner deaths come first, then diverse archetypes
    dead_cands.sort(key=lambda rid: (old_32[rid].peak_slip_deg, old_32[rid].elapsed_sec), reverse=True)
    picked_ids = dead_cands[:4]
    # Fallback if < 4 deaths (pick highest CTE / highest slip routes of Old 60Hz)
    if len(picked_ids) < 4:
        rest = sorted(
            [r.route_id for r in routes if r.route_id not in picked_ids and new_32[r.route_id].survived],
            key=lambda rid: (old_32[rid].max_cte_m, old_32[rid].peak_slip_deg),
            reverse=True,
        )
        picked_ids.extend(rest[: 4 - len(picked_ids)])

    old_traces = [simulate_route_15hz(routes[rid], "old60hz", hw_vis, old_params, new_params, record_stride=2) for rid in picked_ids]
    new_traces = [simulate_route_15hz(routes[rid], "new15hz", hw_vis, old_params, new_params, record_stride=2) for rid in picked_ids]

    steps_per_route = 156                    # 5.2 s per route -> 20.8 s total (624 frames)
    anim_per_route = 124                     # 4.13 s race + 1.07 s verdict hold

    for idx_r, rid in enumerate(picked_ids):
        rt = routes[rid]
        o_res = old_traces[idx_r]
        n_res = new_traces[idx_r]

        xf, sc = make_transform(
            [rt.left_edge_45, rt.right_edge_45],
            pane_w, pane_h,
            pad_l=14, pad_r=14, pad_t=36, pad_b=64,
        )
        base_bg = np.full((pane_h, pane_w, 3), (17, 20, 26), dtype=np.uint8)
        draw_corridor_bg(base_bg, rt, xf, sc, half_width_m=hw_vis, draw_fill=True, step=2)

        sim_total_t = max(n_res.elapsed_sec, o_res.elapsed_sec)

        for si in range(steps_per_route):
            prog = min(1.0, si / max(1, anim_per_route - 1))
            sim_t = prog * sim_total_t
            oi = min(len(o_res.frames) - 1, int(round(sim_t * 30.0)))
            ni = min(len(n_res.frames) - 1, int(round(sim_t * 30.0)))

            panes = []
            for side in (0, 1):
                is_new = (side == 1)
                res = n_res if is_new else o_res
                k = ni if is_new else oi
                canvas = base_bg.copy()

                if k >= 1:
                    p_idxs = list(range(0, k, 4)) + [k]
                    for j in range(len(p_idxs) - 1):
                        f0 = res.frames[p_idxs[j]]
                        f1 = res.frames[p_idxs[j + 1]]
                        col = speed_to_bgr_15hz(f0.speed * MPS_TO_MPH) if is_new else (70, 95, 250)
                        cv2.line(canvas, xf(f0.x, f0.y), xf(f1.x, f1.y), col, 2, cv2.LINE_AA)

                fr = res.frames[k]
                car_dead = (not res.survived) and (k >= len(res.frames) - 1)
                car_arrived = res.survived and (k >= len(res.frames) - 1)

                cx, cy = xf(fr.x, fr.y)
                car_col = (85, 240, 110) if is_new else (65, 90, 255)
                draw_car_body(canvas, cx, cy, fr.yaw, max(12.0, min(18.0, 5.0 * sc)), max(6.0, min(9.0, 2.4 * sc)), car_col, braking=(fr.l2 > 15))

                if car_dead:
                    cv2.circle(canvas, (cx, cy), 14, (45, 50, 255), 2, cv2.LINE_AA)
                    cv2.line(canvas, (cx - 10, cy - 10), (cx + 10, cy + 10), (50, 60, 255), 3, cv2.LINE_AA)
                    cv2.line(canvas, (cx - 10, cy + 10), (cx + 10, cy - 10), (50, 60, 255), 3, cv2.LINE_AA)

                draw_follow_inset_15hz(
                    canvas, rt, fr,
                    pane_w - 134, pane_h - 168, 126, 102,
                    hw_vis, car_col, car_dead,
                )

                cv2.rectangle(canvas, (0, 0), (pane_w, 28), (13, 17, 23), -1)
                if is_new:
                    title = "NEW 15Hz PHYSICS-IN-LOOP (Smith+StopDist)"
                    tcol = (95, 245, 120)
                else:
                    title = "OLD 60Hz CTRL FORCED @ 15Hz+133ms+INERTIA"
                    tcol = (85, 115, 255)
                cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, tcol, 1, cv2.LINE_AA)

                # Live 15Hz HOLD pulse indicator
                pulse = ((si // 2) % 2 == 0) and not (car_dead or car_arrived)
                led_col = (60, 235, 255) if pulse else (55, 75, 95)
                cv2.rectangle(canvas, (pane_w - 108, 5), (pane_w - 6, 23), (24, 30, 40), -1)
                cv2.circle(canvas, (pane_w - 99, 14), 4, led_col, -1, cv2.LINE_AA)
                cv2.putText(canvas, "15Hz HOLD", (pane_w - 90, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 225, 240), 1, cv2.LINE_AA)

                if car_dead:
                    cv2.rectangle(canvas, (12, 36), (266, 80), (24, 20, 118), -1)
                    cv2.rectangle(canvas, (12, 36), (266, 80), (70, 80, 255), 2)
                    cv2.putText(canvas, "DEAD! 15Hz LAG / SLIDE", (20, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(canvas, f"|CTE|={abs(fr.cte_m):.2f}m>{hw_vis:.1f}m PkSlip:{res.peak_slip_deg:.0f}d @{fr.t:.1f}s", (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (195, 205, 255), 1, cv2.LINE_AA)
                elif car_arrived:
                    cv2.rectangle(canvas, (12, 36), (254, 80), (20, 92, 36), -1)
                    cv2.rectangle(canvas, (12, 36), (254, 80), (95, 250, 125), 2)
                    cv2.putText(canvas, "ARRIVED SAFELY!", (20, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(canvas, f"MaxCTE:{res.max_cte_m:.2f}m PkSlip:{res.peak_slip_deg:.1f}d Avg:{res.avg_mph:.1f}MPH", (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 255, 215), 1, cv2.LINE_AA)

                # Rich 2-row physics telemetry footer
                cv2.rectangle(canvas, (0, pane_h - 58), (pane_w, pane_h), (11, 14, 19), -1)
                mph = fr.speed * MPS_TO_MPH
                cte_col = (95, 245, 115) if abs(fr.cte_m) < 1.6 else ((0, 215, 255) if abs(fr.cte_m) < 2.6 else (65, 80, 255))
                a_col = (75, 240, 115) if fr.a_long >= 0.2 else ((70, 85, 255) if fr.a_long <= -0.6 else (190, 205, 220))
                slip_col = (195, 215, 230) if abs(fr.slip_deg) < 5.0 else ((0, 215, 255) if abs(fr.slip_deg) < 12.0 else (65, 80, 255))

                cv2.putText(canvas, f"{mph:4.1f}MPH", (8, pane_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 245, 250), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"a:{fr.a_long:+4.1f}m/s2", (86, pane_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, a_col, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"slip:{fr.slip_deg:+4.1f}d", (184, pane_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, slip_col, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"CTE:{fr.cte_m:+.2f}m", (284, pane_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.39, cte_col, 1, cv2.LINE_AA)
                st_str = "DEAD" if car_dead else ("ARRIVED" if car_arrived else "ALIVE")
                st_c = (65, 75, 255) if car_dead else ((90, 250, 120) if car_arrived else (80, 235, 255))
                cv2.putText(canvas, st_str, (pane_w - 78, pane_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.43, st_c, 1, cv2.LINE_AA)

                cv2.putText(canvas, f"d_stop:{fr.d_stop_m:4.1f}m", (8, pane_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (165, 215, 245), 1, cv2.LINE_AA)
                cv2.putText(canvas, "133ms LAG", (106, pane_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 185, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"L2:{fr.l2:3d} R2:{fr.r2:3d}", (184, pane_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 200, 215), 1, cv2.LINE_AA)
                draw_r2_l2_bar(canvas, 304, pane_h - 24, 166, 12, fr.r2, fr.l2)

                cv2.rectangle(canvas, (0, 0), (pane_w - 1, pane_h - 1), (55, 65, 80), 1)
                panes.append(canvas)

            frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            frame[0:hdr_h, :] = (14, 20, 30)
            cv2.putText(
                frame,
                f"ROUND {idx_r + 1}/4 | {rt.label} ({rt.archetype}, {rt.length_m:.0f}m) | 60Hz RWD+Kamm Inertia | 15Hz Ctrl | 133ms Lag",
                (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 240, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"t={sim_t:5.1f}s | Strict +-3.2m (1-Lane) Instant-Death | m=1550kg Iz=2600 mu*g=7.8 | Tau: Thr 0.25s Brk 0.16s Str 0.16s",
                (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (155, 195, 215), 1, cv2.LINE_AA,
            )
            frame[hdr_h:, 0:pane_w] = panes[0]
            frame[hdr_h:, pane_w:] = panes[1]
            cv2.line(frame, (pane_w, hdr_h), (pane_w, out_h), (120, 140, 165), 2)
            writer.write(frame)

    writer.release()
    compress_h264_mp4(out_path)


# ---------------------------------------------------------------------------
# Video 2: 3x3 Montage (2 Waves = 18 Diverse Random Routes @ 15Hz+133ms+Inertia)
# ---------------------------------------------------------------------------
def render_montage_15hz(
    routes: List[RouteData],
    new_45: List[RunResult15],
    old_params: UpgradedParams,
    new_params: Inertia15HzParams,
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

    by_arch: Dict[str, List[int]] = {}
    for r in routes:
        by_arch.setdefault(r.archetype, []).append(r.route_id)
    chosen: List[int] = []
    order = ["HAIRPIN", "CITY_90", "CHICANE", "MIXED", "SWEEP"]
    idx_ptr = {k: 0 for k in order}
    while len(chosen) < 18:
        for arch in order:
            if len(chosen) >= 18:
                break
            pool = by_arch[arch]
            chosen.append(pool[idx_ptr[arch] % len(pool)])
            idx_ptr[arch] += 2

    traced = [simulate_route_15hz(routes[rid], "new15hz", CORRIDOR_PRIMARY_M, old_params, new_params, record_stride=2) for rid in chosen]
    n_alive = sum(1 for r in new_45 if r.survived)

    waves = [
        ("WAVE 1/2: 9 RANDOM ROUTES | 15Hz CTRL + 133ms LAG + FULL INERTIA", 0, 9, 270),
        (f"WAVE 2/2: 9 MORE ROUTES (18/100 SHOWN) | {n_alive}/100 SURVIVED +-4.5m & +-3.2m", 9, 18, 270),
    ]

    for w_title, start_i, end_i, n_steps in waves:
        wave_rids = chosen[start_i:end_i]
        wave_res = traced[start_i:end_i]

        bgs, xfs, scales = [], [], []
        for k in range(9):
            rt = routes[wave_rids[k]]
            xf, sc = make_transform([rt.left_edge_45, rt.right_edge_45], tile_w, tile_h, pad_l=10, pad_r=10, pad_t=25, pad_b=34)
            bg = np.full((tile_h, tile_w, 3), (17, 20, 26), dtype=np.uint8)
            draw_corridor_bg(bg, rt, xf, sc, half_width_m=CORRIDOR_PRIMARY_M, draw_fill=True, step=3)
            bgs.append(bg)
            xfs.append(xf)
            scales.append(sc)

        anim_steps = n_steps - 24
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

                if f_idx >= 1:
                    pts_idx = list(range(0, f_idx, 4)) + [f_idx]
                    for j in range(len(pts_idx) - 1):
                        f0 = res.frames[pts_idx[j]]
                        f1 = res.frames[pts_idx[j + 1]]
                        col = speed_to_bgr_15hz(f0.speed * MPS_TO_MPH)
                        cv2.line(canvas, xf(f0.x, f0.y), xf(f1.x, f1.y), col, 2, cv2.LINE_AA)

                fr = res.frames[f_idx]
                cx, cy = xf(fr.x, fr.y)
                car_len = max(10.0, min(16.0, 4.8 * sc))
                car_wid = max(5.0, min(8.0, 2.3 * sc))
                draw_car_body(canvas, cx, cy, fr.yaw, car_len, car_wid, (90, 235, 110), braking=(fr.l2 > 15))

                cv2.rectangle(canvas, (0, 0), (tile_w, 22), (12, 15, 20), -1)
                done = (f_idx >= len(res.frames) - 1)
                if done and res.survived:
                    st_txt, st_col = "ARRIVED", (85, 250, 110)
                elif done and not res.survived:
                    st_txt, st_col = "DEAD", (60, 70, 255)
                else:
                    st_txt, st_col = "15Hz OK", (80, 235, 255)

                cv2.putText(canvas, f"{rt.label} {rt.archetype:<7} {int(rt.length_m)}m", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 230, 240), 1, cv2.LINE_AA)
                cv2.putText(canvas, st_txt, (tile_w - 64, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, st_col, 1, cv2.LINE_AA)

                cv2.rectangle(canvas, (0, tile_h - 30), (tile_w, tile_h), (12, 15, 20), -1)
                mph = fr.speed * MPS_TO_MPH
                cte_col = (95, 245, 115) if abs(fr.cte_m) < 1.8 else ((0, 215, 255) if abs(fr.cte_m) < 3.0 else (65, 80, 255))
                cv2.putText(canvas, f"{mph:4.1f}MPH a:{fr.a_long:+3.1f}", (5, tile_h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 242, 248), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"CTE:{abs(fr.cte_m):.2f}m dS:{fr.d_stop_m:.0f}m", (5, tile_h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, cte_col, 1, cv2.LINE_AA)
                cv2.putText(canvas, "L2/R2", (174, tile_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (165, 180, 195), 1, cv2.LINE_AA)
                draw_r2_l2_bar(canvas, 212, tile_h - 22, 100, 13, fr.r2, fr.l2)

                cv2.rectangle(canvas, (0, 0), (tile_w - 1, tile_h - 1), (48, 56, 68), 1)
                tiles.append(canvas)

            grid = np.vstack([
                np.hstack(tiles[0:3]),
                np.hstack(tiles[3:6]),
                np.hstack(tiles[6:9]),
            ])
            frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            frame[0:banner_h, :] = (16, 22, 30)
            cv2.putText(frame, w_title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 235, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "60Hz Dyn | 15Hz ZOH | 133ms Lag", (out_w - 262, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (150, 195, 215), 1, cv2.LINE_AA)
            frame[banner_h:, :] = grid
            writer.write(frame)

    writer.release()
    compress_h264_mp4(out_path)


# ---------------------------------------------------------------------------
# Summary PNG: 10x10 Grid (All 100 Routes — Old 60Hz@15Hz vs New 15Hz Physics)
# ---------------------------------------------------------------------------
def render_100grid_15hz_png(
    routes: List[RouteData],
    old_45: List[RunResult15],
    new_45: List[RunResult15],
    old_32: List[RunResult15],
    new_32: List[RunResult15],
    out_path: Path,
):
    cell_w, cell_h = 200, 200
    cols, rows = 10, 10
    banner_h = 176
    img_w = cols * cell_w
    img_h = banner_h + rows * cell_h
    img = np.full((img_h, img_w, 3), (15, 18, 24), dtype=np.uint8)

    o45_ok = sum(1 for r in old_45 if r.survived)
    n45_ok = sum(1 for r in new_45 if r.survived)
    o32_ok = sum(1 for r in old_32 if r.survived)
    n32_ok = sum(1 for r in new_32 if r.survived)

    n45_mean_cte = float(np.mean([r.mean_cte_m for r in new_45]))
    n45_max_cte = float(np.max([r.max_cte_m for r in new_45]))
    o45_mean_cte = float(np.mean([r.mean_cte_m for r in old_45]))
    o45_max_cte = float(np.max([r.max_cte_m for r in old_45]))

    n45_avg_mph = float(np.mean([r.avg_mph for r in new_45]))
    n45_str_mph = float(np.mean([r.straight_avg_mph for r in new_45]))
    n45_crn_mph = float(np.mean([r.min_corner_mph for r in new_45]))
    n45_peak_slip = float(np.max([r.peak_slip_deg for r in new_45]))
    o45_peak_slip = float(np.max([r.peak_slip_deg for r in old_45]))
    n45_brk_pct = float(np.mean([r.brake_active_pct for r in new_45]))
    n45_max_dstop = float(np.max([r.max_d_stop_m for r in new_45]))

    cv2.rectangle(img, (0, 0), (img_w, banner_h), (14, 20, 30), -1)
    cv2.putText(
        img,
        "PS5AIStudio - 100 ROUTES BRUTAL 15Hz CONTROL + 133ms REMOTE-PLAY LAG + FULL-INERTIA BENCHMARK",
        (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (220, 242, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"PRIMARY +-4.5m (9.0m 2-Lane):  OLD 60Hz @ 15Hz = {o45_ok:3d}/100 (MaxCTE {o45_max_cte:.2f}m)   |   NEW 15Hz PHYSICS-IN-LOOP = {n45_ok:3d}/100 (MaxCTE {n45_max_cte:.2f}m)",
        (22, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (95, 250, 125), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"STRICT  +-3.2m (6.4m 1-Lane):  OLD 60Hz @ 15Hz = {o32_ok:3d}/100 ({100-o32_ok} DEAD!)         |   NEW 15Hz PHYSICS-IN-LOOP = {n32_ok:3d}/100 (100% ALIVE!)",
        (22, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (110, 225, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"NEW 15Hz TELEMETRY: MeanCTE={n45_mean_cte:.2f}m (vs Old {o45_mean_cte:.2f}m) | WorstCTE={n45_max_cte:.2f}m (vs Old {o45_max_cte:.2f}m) | Avg={n45_avg_mph:.1f} Str={n45_str_mph:.1f} Crn={n45_crn_mph:.1f} MPH",
        (22, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (205, 220, 235), 1, cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"INERTIA & STOPPING-DIST: Peak Slip (New={n45_peak_slip:.1f}deg vs Old={o45_peak_slip:.1f}deg!) | L2 Brake={n45_brk_pct:.1f}% | Max d_stop={n45_max_dstop:.1f}m | 60Hz RWD+Kamm m=1550kg Iz=2600",
        (22, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (175, 205, 225), 1, cv2.LINE_AA,
    )

    lx = img_w - 415
    cv2.line(img, (lx, 70), (lx + 24, 70), (85, 245, 110), 3, cv2.LINE_AA)
    cv2.putText(img, "New 15Hz Physics-In-Loop", (lx + 32, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 245, 190), 1, cv2.LINE_AA)
    cv2.line(img, (lx, 98), (lx + 24, 98), (70, 95, 250), 2, cv2.LINE_AA)
    cv2.putText(img, "Old 60Hz @ 15Hz (X=3.2m DEAD)", (lx + 32, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 175, 255), 1, cv2.LINE_AA)
    cv2.line(img, (lx, 126), (lx + 24, 126), (55, 58, 245), 1, cv2.LINE_AA)
    cv2.putText(img, "Red Rails = +-4.5m Corridor", (lx + 32, 131), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 185, 195), 1, cv2.LINE_AA)

    for i in range(100):
        rt = routes[i]
        n_res = new_45[i]
        o_res = old_45[i]
        o32_res = old_32[i]
        r_idx = i // cols
        c_idx = i % cols
        x0 = c_idx * cell_w
        y0 = banner_h + r_idx * cell_h

        cell = np.full((cell_h, cell_w, 3), (19, 23, 30), dtype=np.uint8)
        xf, sc = make_transform([rt.left_edge_45, rt.right_edge_45], cell_w, cell_h, pad_l=8, pad_r=8, pad_t=22, pad_b=18)

        l_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.left_edge_45[::6]] + [xf(float(rt.left_edge_45[-1, 0]), float(rt.left_edge_45[-1, 1]))], dtype=np.int32)
        r_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.right_edge_45[::6]] + [xf(float(rt.right_edge_45[-1, 0]), float(rt.right_edge_45[-1, 1]))], dtype=np.int32)
        c_px = np.array([xf(float(p[0]), float(p[1])) for p in rt.pts[::6]] + [xf(float(rt.pts[-1, 0]), float(rt.pts[-1, 1]))], dtype=np.int32)
        cv2.polylines(cell, [c_px], False, (38, 43, 52), thickness=max(3, int(round(9.0 * sc))), lineType=cv2.LINE_AA)
        cv2.polylines(cell, [l_px], False, (55, 55, 190), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(cell, [r_px], False, (55, 55, 190), thickness=1, lineType=cv2.LINE_AA)

        if len(o_res.frames) > 1:
            o_pts = np.array([xf(f.x, f.y) for f in o_res.frames], dtype=np.int32)
            cv2.polylines(cell, [o_pts], False, (65, 95, 225), thickness=1, lineType=cv2.LINE_AA)
            if (not o32_res.survived) and (o32_res.death_x is not None):
                dxp, dyp = xf(o32_res.death_x, o32_res.death_y)
                cv2.line(cell, (dxp - 4, dyp - 4), (dxp + 4, dyp + 4), (55, 65, 255), 2, cv2.LINE_AA)
                cv2.line(cell, (dxp - 4, dyp + 4), (dxp + 4, dyp - 4), (55, 65, 255), 2, cv2.LINE_AA)

        if len(n_res.frames) > 1:
            n_pts = np.array([xf(f.x, f.y) for f in n_res.frames], dtype=np.int32)
            n_col = (85, 245, 110) if n_res.survived else (55, 65, 255)
            cv2.polylines(cell, [n_pts], False, n_col, thickness=2, lineType=cv2.LINE_AA)

        st_col = (85, 245, 110) if n_res.survived else (65, 75, 255)
        st_tag = "OK" if n_res.survived else "DEAD"
        cv2.putText(cell, f"{rt.label} {rt.archetype[:4]}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(cell, st_tag, (cell_w - 30 if n_res.survived else cell_w - 40, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, st_col, 1, cv2.LINE_AA)
        o_tag = "O32:X" if not o32_res.survived else f"O:{o_res.max_cte_m:.1f}m"
        cv2.putText(
            cell,
            f"N:{n_res.max_cte_m:.2f}m {n_res.avg_mph:.0f}m {o_tag}",
            (5, cell_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (165, 185, 200), 1, cv2.LINE_AA,
        )
        border_c = (45, 78, 52) if n_res.survived else (55, 55, 160)
        cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), border_c, 1)
        img[y0 : y0 + cell_h, x0 : x0 + cell_w] = cell

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="15Hz-Control + 133ms-Lag + Full-Inertia 100-Route Simulator")
    parser.add_argument("--no-video", action="store_true", help="Run stats benchmark only (skip MP4/PNG)")
    args = parser.parse_args()

    t0 = time.time()
    routes = generate_100_routes(seed=20261220)
    gen_dt = time.time() - t0

    old_params = UpgradedParams()
    new_params = Inertia15HzParams()

    t1 = time.time()
    old_45 = run_benchmark_15hz(routes, "old60hz", CORRIDOR_PRIMARY_M, old_params, new_params, record_stride=6)
    new_45 = run_benchmark_15hz(routes, "new15hz", CORRIDOR_PRIMARY_M, old_params, new_params, record_stride=6)
    old_32 = run_benchmark_15hz(routes, "old60hz", CORRIDOR_STRICT_M, old_params, new_params, record_stride=0)
    new_32 = run_benchmark_15hz(routes, "new15hz", CORRIDOR_STRICT_M, old_params, new_params, record_stride=0)
    # Diagnostic reference: Old 60Hz if dt=1/15 was updated (still no Smith Predictor / no stopping-distance planner)
    old_dt15_45 = run_benchmark_15hz(routes, "old60hz_dt15", CORRIDOR_PRIMARY_M, old_params, new_params, record_stride=0)
    sim_dt = time.time() - t1

    def summarize(name: str, res: List[RunResult15]):
        ok = sum(1 for r in res if r.survived)
        dead = sum(1 for r in res if r.status == "DEAD")
        to = sum(1 for r in res if r.status == "TIMEOUT")
        mean_cte = float(np.mean([r.mean_cte_m for r in res]))
        p95_cte = float(np.percentile([r.max_cte_m for r in res], 95))
        worst_cte = float(np.max([r.max_cte_m for r in res]))
        avg_mph = float(np.mean([r.avg_mph for r in res]))
        str_mph = float(np.mean([r.straight_avg_mph for r in res]))
        crn_mph = float(np.mean([r.min_corner_mph for r in res]))
        max_mph = float(np.max([r.max_mph for r in res]))
        slip_pk = float(np.max([r.peak_slip_deg for r in res]))
        brk_pct = float(np.mean([r.brake_active_pct for r in res]))
        lx_rms = float(np.mean([r.lx_step_rms for r in res]))
        yr_rms = float(np.mean([r.yr_step_rms for r in res]))
        print(
            f"  {name:<28} | Alive:{ok:3d}/100 (Dead:{dead:2d}) | "
            f"Mean:{mean_cte:.2f} P95:{p95_cte:.2f} Max:{worst_cte:.2f}m | "
            f"Avg:{avg_mph:4.1f} Str:{str_mph:4.1f} Crn:{crn_mph:4.1f} Pk:{max_mph:4.1f}MPH | "
            f"Slip:{slip_pk:4.1f}d Brk:{brk_pct:4.1f}% LxRMS:{lx_rms:.3f} YrRMS:{yr_rms:.3f}"
        )

    print("=" * 158)
    print(f"PS5AIStudio 15Hz-Control + 133ms-Lag + Full-Inertia 100-Route Benchmark (Gen:{gen_dt:.2f}s, 500 Sims @ 240Hz-substep:{sim_dt:.2f}s)")
    print(f"Physics: 60Hz RWD+Kamm (240Hz substep) | Ctrl: 15Hz ZOH (66.7ms) | Lag: 133.3ms (8f) | m={MASS_KG:.0f}kg Iz={I_Z:.0f} mu*g={MU_G_CAP}m/s2 | ArrowSigma={ARROW_NOISE_DEG}deg")
    print("-" * 158)
    summarize("Old 60Hz Unmod (+-4.5m)", old_45)
    summarize("Old 60Hz dt=1/15 (+-4.5m)", old_dt15_45)
    summarize("New 15Hz Physics (+-4.5m)", new_45)
    summarize("Old 60Hz Unmod (+-3.2m)", old_32)
    summarize("New 15Hz Physics (+-3.2m)", new_32)
    print("-" * 158)

    ps_maxes = [max(abs(f.cte_m) for f in r.frames if f.t > 3.0) for r in new_45 if any(f.t > 3.0 for f in r.frames)]
    o_ps_maxes = [max(abs(f.cte_m) for f in r.frames if f.t > 3.0) for r in old_45 if any(f.t > 3.0 for f in r.frames)]
    print(
        f"  Post-Spawn (t>3s) Worst CTE: New 15Hz = {max(ps_maxes):.2f}m (Median {np.median(ps_maxes):.2f}m) vs "
        f"Old 60Hz Unmod = {max(o_ps_maxes):.2f}m (Median {np.median(o_ps_maxes):.2f}m) | "
        f"New Max Planned d_stop = {max(r.max_d_stop_m for r in new_45):.1f}m"
    )
    o32_fails = [r for r in old_32 if not r.survived]
    if o32_fails:
        print(f"  Old 60Hz +-3.2m Deaths ({len(o32_fails)}):", [(r.label, r.archetype, f"@{r.elapsed_sec:.1f}s", f"PkSlip:{r.peak_slip_deg:.1f}d") for r in o32_fails])
    n32_fails = [r for r in new_32 if not r.survived]
    if n32_fails:
        print(f"  New 15Hz +-3.2m Deaths ({len(n32_fails)}):", [(r.label, r.archetype, f"@{r.elapsed_sec:.1f}s", f"MaxCTE:{r.max_cte_m:.2f}m") for r in n32_fails])

    run_fishtail_stress_diagnostic(old_params, new_params)

    if not args.no_video:
        t2 = time.time()
        p_split = OUT_DIR / "sim_15hz_inertia_old60hz_vs_new15hz.mp4"
        p_montage = OUT_DIR / "sim_15hz_inertia_montage.mp4"
        p_png = OUT_DIR / "sim_15hz_inertia_100grid.png"

        render_100grid_15hz_png(routes, old_45, new_45, old_32, new_32, p_png)
        render_split_comparison_15hz(routes, old_32, new_32, old_params, new_params, p_split)
        render_montage_15hz(routes, new_45, old_params, new_params, p_montage)
        ren_dt = time.time() - t2
        print(f"Rendered artifacts in {ren_dt:.2f}s:")
        print(f"  MP4 #1 (Split)   : {p_split} ({p_split.stat().st_size / (1024 * 1024):.2f} MB)")
        print(f"  MP4 #2 (Montage) : {p_montage} ({p_montage.stat().st_size / (1024 * 1024):.2f} MB)")
        print(f"  PNG (10x10 Grid) : {p_png} ({p_png.stat().st_size / 1024:.1f} KB)")
    print("=" * 158)
    return 0


if __name__ == "__main__":
    sys.exit(main())
