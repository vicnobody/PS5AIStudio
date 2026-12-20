#!/usr/bin/env python3
"""
PS5AIStudio — Realistic 1.5-Ton High-Speed (60–80 km/h) Pacejka Inertia &
Counter-Steer Dynamic Traffic Avoidance Simulator.

Addresses authentic heavy-sedan high-speed handling:
  - m = 1500.0 kg, Iz = 2950.0 kg*m^2, L = 2.80 m (a = 1.32 m, b = 1.48 m),
    h_cg = 0.54 m (longitudinal weight transfer under braking/acceleration).
  - Pacejka Magic Formula street tires (mu = 0.82, B = 8.5, C = 1.45, E = -0.3)
    peaking near ~9–11 deg slip and dropping off past peak for authentic
    oversteer / fishtailing / spinout behavior.
  - Full Kamm Friction Circle coupling longitudinal thrust/brake & lateral force
    on front and rear axles independently.
  - Heavy actuator lags: tau_steer = 0.22 s, tau_thr = 0.28 s, tau_brk = 0.18 s.
  - 240 Hz physics substeps (4x per 60 Hz frame), 15 Hz ZOH control (CTRL_STRIDE=4),
    and 133.3 ms (8-frame) Remote Play FIFO delay (4 obs + 4 cmd frames).
  - 100 random high-speed arterial/highway routes (seed=20261220, R >= 85 m,
    600–1100 m long, 20.0 m / 5-lane corridor, +/-10.0 m instant-death walls).
  - Strict 1.0-second visibility bubble (d_vis = v * 1.0 s ahead of ego front
    bumper, [-4.0 m, d_vis]) with variable-density moving traffic (42–62 km/h)
    and static stopped cars / roadwork barriers (0 km/h Moose-Test events).

Compares 2 Controllers on the EXACT Same 100 Routes:
  - Controller A (Naive High-Speed Avoidance):
      Proportional lateral/heading steer toward open gap WITHOUT yaw-inertia
      damping, slip stabilization, Smith predictor, or Pacejka peak limiting.
      Overshoots, lays black skid marks, fishtails, spins out, or crashes.
  - Controller B (1.5-Ton Counter-Steer & Slip-Stabilized S0):
      2D Pacejka/Inertia Smith Predictor (t_pred = 0.167 s), active yaw-rate
      damping + counter-steering into rear slip, front peak-slip protection,
      Kamm-circle trail-braking, and trajectory-checked multi-lane gap planner.
      Maintains genuine 60–80 km/h cruising with crisp counter-steered swerves.

Visual Proof Artifacts (`logs/tuning_proofs/`):
  - `sim_60_80kmh_1500kg_inertia.mp4` (1280x720, 30 fps, H.264 avc1, ~34 s split)
  - `sim_60_80kmh_1500kg_100grid.png` (high-res 10x10 100-route comparison grid)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "logs" / "tuning_proofs"

# ---------------------------------------------------------------------------
# Physical Constants — Authentic 1,500 kg Sedan @ 60–80 km/h
# ---------------------------------------------------------------------------
G_ACCEL = 9.81
MASS_KG = 1500.0
I_Z = 2950.0               # Heavy 1.5-ton rotational inertia (kg*m^2)
WHEELBASE_M = 2.80
A_CG_M = 1.32              # CG to front axle (m)
B_CG_M = 1.48              # CG to rear axle (m)
H_CG_M = 0.54              # CG height for longitudinal pitch/load transfer (m)
TRACK_WIDTH_M = 1.62       # Left-to-right wheel track for twin skid marks (m)

# Pacejka Magic Formula street tire parameters
TIRE_MU = 0.82             # ~0.82 G peak street tire grip
PACEJKA_B = 8.5
PACEJKA_C = 1.45
PACEJKA_E = -0.30

# Actuator lags (seconds)
TAU_STEER_S = 0.22         # Heavy 1.5-ton steering rack lag
TAU_THR_S = 0.28           # Engine / throttle lag
TAU_BRK_S = 0.18           # Hydraulic brake lag
TAU_PITCH_S = 0.06         # Suspension pitch load-transfer lag

# Powertrain, braking & drag
MAX_POWER_W = 148000.0     # ~200 hp 1.5-ton sedan
MAX_DRIVE_FORCE_N = 6400.0
MAX_BRAKE_DECEL = 8.8      # m/s^2 hydraulic capability (clipped by tire mu*Fz)
BRAKE_BIAS_FRONT = 0.65
BRAKE_BIAS_REAR = 0.35
AERO_DRAG_COEFF = 0.42     # 0.5 * rho * Cd * A
ROLL_RES_N = 185.0

# Simulation & Remote Play timing
PHYS_HZ = 60
SUBSTEPS = 4               # 240 Hz integration
DT_PHYS = 1.0 / PHYS_HZ
DT_SUB = DT_PHYS / SUBSTEPS
CTRL_STRIDE = 4            # 15 Hz ZOH control
CTRL_HZ = PHYS_HZ // CTRL_STRIDE
DT_CTRL = CTRL_STRIDE * DT_PHYS
OBS_DELAY_FRAMES = 4       # 66.7 ms capture/encode/decode delay
CMD_DELAY_FRAMES = 4       # 66.7 ms control transport delay
TOTAL_DELAY_FRAMES = OBS_DELAY_FRAMES + CMD_DELAY_FRAMES  # 8 frames = 133.3 ms
TOTAL_DELAY_S = TOTAL_DELAY_FRAMES * DT_PHYS

# Corridor & vehicle footprints
CORRIDOR_HALF_W = 10.0     # 20.0 m total width (5 lanes x 4.0 m)
LANE_CENTERS = (-7.6, -3.8, 0.0, 3.8, 7.6)
EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 2.0
COLLISION_MARGIN_M = 0.10

# Speed targets & spinout thresholds
SPAWN_SPEED_KMH = 68.0
SPAWN_SPEED_MPS = SPAWN_SPEED_KMH / 3.6
MPS_TO_KMH = 3.6
KMH_TO_MPS = 1.0 / 3.6
SPINOUT_BETA_DEG = 38.0
SPINOUT_HDG_DEG = 72.0

# Visibility constants (Strict 1.0-second forward bubble)
REAR_VIS_M = 4.0
VIS_TIME_S = 1.0
VIS_MIN_M = 16.0
VIS_MAX_M = 24.0


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def speed_sensitive_max_steer(v_mps: float) -> float:
    """Speed-sensitive front wheel steering lock (radians)."""
    return clamp(0.52 / (1.0 + 0.0022 * v_mps * v_mps), 0.24, 0.52)


def pacejka_fy(alpha: float, fz: float, mu: float = TIRE_MU) -> float:
    """Pacejka Magic Formula lateral tire force."""
    bx = PACEJKA_B * alpha
    return mu * fz * math.sin(PACEJKA_C * math.atan(bx - PACEJKA_E * (bx - math.atan(bx))))


# ---------------------------------------------------------------------------
# Vehicle State & 240 Hz Dynamic Physics Step
# ---------------------------------------------------------------------------
@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float = 0.0
    r: float = 0.0
    delta: float = 0.0          # Actual front wheel angle (rad)
    thr_act: float = 0.12       # Actual throttle [0, 1]
    brk_act: float = 0.0        # Actual brake [0, 1]
    ax_filt: float = 0.0        # Filtered longitudinal accel for pitch load transfer
    ax_body: float = 0.0        # Instantaneous longitudinal accel (m/s^2)
    ay_body: float = 0.0        # Instantaneous lateral accel (m/s^2)
    alpha_f: float = 0.0        # Front slip angle (rad)
    alpha_r: float = 0.0        # Rear slip angle (rad)
    beta: float = 0.0           # Vehicle sideslip angle (rad)
    fz_f: float = MASS_KG * G_ACCEL * B_CG_M / WHEELBASE_M
    fz_r: float = MASS_KG * G_ACCEL * A_CG_M / WHEELBASE_M
    kamm_f: float = 1.0
    kamm_r: float = 1.0


def step_1500kg_vehicle(
    st: VehicleState,
    steer_norm: float,
    thr_cmd: float,
    brk_cmd: float,
    dt_frame: float = DT_PHYS,
    substeps: int = SUBSTEPS,
) -> VehicleState:
    """Integrate 1,500 kg Pacejka dynamic bicycle model with Kamm friction circle."""
    dt = dt_frame / substeps
    steer_norm = clamp(steer_norm, -1.0, 1.0)
    thr_cmd = clamp(thr_cmd, 0.0, 1.0)
    brk_cmd = clamp(brk_cmd, 0.0, 1.0)

    x, y, yaw = st.x, st.y, st.yaw
    vx, vy, r = st.vx, st.vy, st.r
    delta, thr_act, brk_act = st.delta, st.thr_act, st.brk_act
    ax_filt = st.ax_filt

    fz_f0 = MASS_KG * G_ACCEL * B_CG_M / WHEELBASE_M
    fz_r0 = MASS_KG * G_ACCEL * A_CG_M / WHEELBASE_M
    fz_min = 0.18 * MASS_KG * G_ACCEL
    fz_max = 0.85 * MASS_KG * G_ACCEL

    ax_b = st.ax_body
    ay_b = st.ay_body
    af = st.alpha_f
    ar = st.alpha_r
    fz_f = st.fz_f
    fz_r = st.fz_r
    kf = st.kamm_f
    kr = st.kamm_r

    for _ in range(substeps):
        v_speed = math.hypot(vx, vy)
        delta_cmd = steer_norm * speed_sensitive_max_steer(v_speed)

        # Heavy 1.5-ton actuator dynamics
        delta += (delta_cmd - delta) * (dt / TAU_STEER_S)
        thr_act += (thr_cmd - thr_act) * (dt / TAU_THR_S)
        brk_act += (brk_cmd - brk_act) * (dt / TAU_BRK_S)

        # Longitudinal pitch load transfer (braking ax < 0 -> front loads, rear unloads!)
        dfz = MASS_KG * ax_filt * H_CG_M / WHEELBASE_M
        fz_f = clamp(fz_f0 - dfz, fz_min, fz_max)
        fz_r = clamp(fz_r0 + dfz, fz_min, fz_max)

        # Front & rear tire slip angles
        vx_eff = max(vx, 1.5)
        af = delta - math.atan2(vy + A_CG_M * r, vx_eff)
        ar = -math.atan2(vy - B_CG_M * r, vx_eff)

        # Pacejka Magic Formula lateral forces
        fy_f_raw = pacejka_fy(af, fz_f)
        fy_r_raw = pacejka_fy(ar, fz_r)

        # Longitudinal forces (RWD engine + 65/35 hydraulic braking)
        f_drive_cap = min(MAX_DRIVE_FORCE_N, MAX_POWER_W / max(vx, 7.5))
        fx_drive = thr_act * f_drive_cap if vx < 34.0 else 0.0
        f_brk_tot = -brk_act * MASS_KG * MAX_BRAKE_DECEL if vx > 0.3 else 0.0

        fx_f_req = BRAKE_BIAS_FRONT * f_brk_tot
        fx_r_req = fx_drive + BRAKE_BIAS_REAR * f_brk_tot

        # Kamm Friction Circle per axle
        f_cap_f = TIRE_MU * fz_f
        f_cap_r = TIRE_MU * fz_r
        fx_f = clamp(fx_f_req, -0.94 * f_cap_f, 0.94 * f_cap_f)
        fx_r = clamp(fx_r_req, -0.94 * f_cap_r, 0.94 * f_cap_r)

        kf = math.sqrt(max(0.05, 1.0 - (fx_f / f_cap_f) ** 2))
        kr = math.sqrt(max(0.05, 1.0 - (fx_r / f_cap_r) ** 2))

        fy_f = fy_f_raw * kf
        fy_r = fy_r_raw * kr

        # Aerodynamic drag & rolling resistance
        f_drag = AERO_DRAG_COEFF * vx * abs(vx) + (ROLL_RES_N if vx > 0.2 else 0.0)

        # Body-frame accelerations
        cd, sd = math.cos(delta), math.sin(delta)
        ax_b = (fx_r + fx_f * cd - fy_f * sd - f_drag) / MASS_KG
        ay_b = (fy_r + fy_f * cd + fx_f * sd) / MASS_KG
        mz = A_CG_M * (fy_f * cd + fx_f * sd) - B_CG_M * fy_r

        # Smooth load-transfer acceleration
        ax_filt += (ax_b - ax_filt) * (dt / TAU_PITCH_S)

        # Integrate body-frame velocities & yaw rate
        dvx = ax_b + r * vy
        dvy = ay_b - r * vx
        dr = mz / I_Z

        vx = max(0.0, vx + dvx * dt)
        vy = vy + dvy * dt
        r = r + dr * dt

        # World-frame kinematics
        cy, sy = math.cos(yaw), math.sin(yaw)
        x += (vx * cy - vy * sy) * dt
        y += (vx * sy + vy * cy) * dt
        yaw = wrap_angle(yaw + r * dt)

    beta = math.atan2(vy, max(vx, 0.5))
    return VehicleState(
        x=x,
        y=y,
        yaw=yaw,
        vx=vx,
        vy=vy,
        r=r,
        delta=delta,
        thr_act=thr_act,
        brk_act=brk_act,
        ax_filt=ax_filt,
        ax_body=ax_b,
        ay_body=ay_b,
        alpha_f=af,
        alpha_r=ar,
        beta=beta,
        fz_f=fz_f,
        fz_r=fz_r,
        kamm_f=kf,
        kamm_r=kr,
    )


# ---------------------------------------------------------------------------
# 100 High-Speed Arterial/Highway Routes (seed=20261220, R >= 85 m, 600–1100 m)
# ---------------------------------------------------------------------------
@dataclass
class HighwayRoute:
    route_id: int
    label: str
    archetype: str
    length_m: float
    min_radius_m: float
    pts: np.ndarray            # (N, 2) world meters, ds = 0.5 m
    s_arr: np.ndarray          # (N,) arc length
    yaws: np.ndarray           # (N,) road tangent angle
    tangents: np.ndarray       # (N, 2)
    normals: np.ndarray        # (N, 2) left unit normal
    kappas: np.ndarray         # (N,) signed curvature (1/m)
    left_edge: np.ndarray      # (N, 2) +10.0 m wall
    right_edge: np.ndarray     # (N, 2) -10.0 m wall
    spawn_x: float
    spawn_y: float
    spawn_yaw: float
    spawn_d: float


def _build_route_from_curvature(
    ds: float,
    seg_specs: List[Tuple[float, float]],
    start_yaw: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate C2-smooth curvature profile (trapezoidal / cosine-blended clothoids)
    into world centerline points so curves transition smoothly at 60–80 km/h.
    seg_specs: list of (length_m, target_kappa_1_per_m)
    """
    kappas_list: List[float] = []
    cur_k = 0.0
    for seg_len, tgt_k in seg_specs:
        n_seg = max(4, int(round(seg_len / ds)))
        n_blend = min(n_seg // 2, int(round(22.0 / ds)))  # ~22 m clothoid ramp
        for i in range(n_seg):
            if i < n_blend and abs(tgt_k - cur_k) > 1e-7:
                u = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / n_blend))
                k = cur_k + (tgt_k - cur_k) * u
            else:
                k = tgt_k
            kappas_list.append(k)
        cur_k = tgt_k

    kappas = np.array(kappas_list, dtype=np.float64)
    n = len(kappas)
    s_arr = np.arange(n, dtype=np.float64) * ds
    yaws = np.empty(n, dtype=np.float64)
    pts = np.empty((n, 2), dtype=np.float64)

    yaw = start_yaw
    x, y = 0.0, 0.0
    for i in range(n):
        pts[i, 0] = x
        pts[i, 1] = y
        yaws[i] = wrap_angle(yaw)
        yaw_mid = yaw + 0.5 * kappas[i] * ds
        x += math.cos(yaw_mid) * ds
        y += math.sin(yaw_mid) * ds
        yaw += kappas[i] * ds

    return pts, s_arr, yaws, kappas


def generate_100_highway_routes(seed: int = 20261220) -> List[HighwayRoute]:
    """Generate 100 diverse C2-smooth 60–80 km/h arterial/highway routes (R >= 85 m)."""
    rng = np.random.default_rng(seed)
    archetypes = [
        "SweepingS",
        "ArterialBend",
        "FastChicane",
        "DoubleApex",
        "ExpressWave",
        "HighwayRamp",
        "CorridorMix",
    ]
    ds = 0.5
    routes: List[HighwayRoute] = []

    for idx in range(100):
        arch = archetypes[idx % len(archetypes)]
        start_yaw = float(rng.uniform(-math.pi, math.pi))
        sign = 1.0 if rng.random() < 0.5 else -1.0

        # Always start with a 55–80 m lead-in straightaway so 68 km/h spawn settles cleanly
        segs: List[Tuple[float, float]] = [(float(rng.uniform(55.0, 78.0)), 0.0)]
        min_r = 999.0

        def add_curve(r_lo: float, r_hi: float, len_lo: float, len_hi: float, sgn: float):
            nonlocal min_r
            r = float(rng.uniform(r_lo, r_hi))
            min_r = min(min_r, r)
            L_c = float(rng.uniform(len_lo, len_hi))
            segs.append((L_c, sgn / r))

        def add_straight(len_lo: float, len_hi: float):
            segs.append((float(rng.uniform(len_lo, len_hi)), 0.0))

        if arch == "SweepingS":
            add_curve(95.0, 155.0, 115.0, 165.0, sign)
            add_straight(55.0, 95.0)
            add_curve(90.0, 145.0, 120.0, 175.0, -sign)
            add_straight(60.0, 105.0)
            add_curve(110.0, 190.0, 100.0, 150.0, sign)
            add_straight(75.0, 115.0)
        elif arch == "ArterialBend":
            add_straight(65.0, 110.0)
            add_curve(86.0, 125.0, 130.0, 185.0, sign)
            add_straight(95.0, 155.0)
            add_curve(105.0, 165.0, 120.0, 170.0, -sign)
            add_straight(80.0, 130.0)
        elif arch == "FastChicane":
            add_curve(92.0, 132.0, 85.0, 120.0, sign)
            add_straight(36.0, 58.0)
            add_curve(92.0, 132.0, 85.0, 120.0, -sign)
            add_straight(85.0, 135.0)
            add_curve(100.0, 150.0, 95.0, 135.0, sign)
            add_straight(42.0, 68.0)
            add_curve(105.0, 160.0, 90.0, 130.0, -sign)
            add_straight(75.0, 110.0)
        elif arch == "DoubleApex":
            add_curve(105.0, 155.0, 105.0, 145.0, sign)
            add_straight(40.0, 65.0)
            add_curve(88.0, 122.0, 105.0, 145.0, sign)
            add_straight(90.0, 145.0)
            add_curve(98.0, 150.0, 115.0, 165.0, -sign)
            add_straight(85.0, 130.0)
        elif arch == "ExpressWave":
            for k in range(4):
                add_curve(115.0, 210.0, 105.0, 150.0, sign if k % 2 == 0 else -sign)
                add_straight(45.0, 75.0)
            add_straight(55.0, 90.0)
        elif arch == "HighwayRamp":
            add_straight(70.0, 110.0)
            add_curve(86.0, 115.0, 150.0, 205.0, sign)
            add_straight(80.0, 125.0)
            add_curve(130.0, 220.0, 110.0, 165.0, -sign)
            add_straight(95.0, 145.0)
        else:  # CorridorMix
            add_curve(125.0, 200.0, 110.0, 155.0, sign)
            add_straight(75.0, 125.0)
            add_curve(88.0, 128.0, 115.0, 155.0, -sign)
            add_straight(55.0, 90.0)
            add_curve(95.0, 145.0, 110.0, 160.0, sign)
            add_straight(95.0, 150.0)

        # Keep route length cleanly inside 620–1080 m
        total_len = sum(s[0] for s in segs)
        if total_len < 640.0:
            segs.append((660.0 - total_len, 0.0))
        elif total_len > 1060.0:
            scale = 1040.0 / total_len
            segs = [(L * scale, k) for (L, k) in segs]

        pts, s_arr, yaws, kappas = _build_route_from_curvature(ds, segs, start_yaw)
        tangents = np.column_stack((np.cos(yaws), np.sin(yaws)))
        normals = np.column_stack((-np.sin(yaws), np.cos(yaws)))
        left_edge = pts + normals * CORRIDOR_HALF_W
        right_edge = pts - normals * CORRIDOR_HALF_W

        # Spawn slightly offset from center on the lead-in straightaway
        spawn_d = float(rng.choice([-3.8, 0.0, 0.0, 3.8]))
        sp_idx = 10  # s = 5.0 m
        sx = float(pts[sp_idx, 0] + normals[sp_idx, 0] * spawn_d)
        sy = float(pts[sp_idx, 1] + normals[sp_idx, 1] * spawn_d)
        syaw = float(yaws[sp_idx])

        routes.append(
            HighwayRoute(
                route_id=idx,
                label=f"R{idx + 1:03d}",
                archetype=arch,
                length_m=float(s_arr[-1]),
                min_radius_m=min_r,
                pts=pts,
                s_arr=s_arr,
                yaws=yaws,
                tangents=tangents,
                normals=normals,
                kappas=kappas,
                left_edge=left_edge,
                right_edge=right_edge,
                spawn_x=sx,
                spawn_y=sy,
                spawn_yaw=syaw,
                spawn_d=spawn_d,
            )
        )
    return routes


def sample_route_at_s(rt: HighwayRoute, s: float) -> Tuple[float, float, float, float, float, float, float]:
    """Return (x, y, yaw, tx, ty, nx, ny, kappa) interpolated at arc-length s."""
    s_cl = clamp(s, 0.0, rt.length_m)
    ds = rt.s_arr[1] - rt.s_arr[0]
    fidx = s_cl / ds
    i0 = int(fidx)
    if i0 >= len(rt.s_arr) - 1:
        i0 = len(rt.s_arr) - 1
        return (
            float(rt.pts[i0, 0]),
            float(rt.pts[i0, 1]),
            float(rt.yaws[i0]),
            float(rt.tangents[i0, 0]),
            float(rt.tangents[i0, 1]),
            float(rt.normals[i0, 0]),
            float(rt.normals[i0, 1]),
        )
    frac = fidx - i0
    i1 = i0 + 1
    x = float(rt.pts[i0, 0] + frac * (rt.pts[i1, 0] - rt.pts[i0, 0]))
    y = float(rt.pts[i0, 1] + frac * (rt.pts[i1, 1] - rt.pts[i0, 1]))
    dyaw = wrap_angle(float(rt.yaws[i1] - rt.yaws[i0]))
    yaw = wrap_angle(float(rt.yaws[i0]) + frac * dyaw)
    tx, ty = math.cos(yaw), math.sin(yaw)
    nx, ny = -ty, tx
    return x, y, yaw, tx, ty, nx, ny


def route_kappa_at_s(rt: HighwayRoute, s: float) -> float:
    s_cl = clamp(s, 0.0, rt.length_m)
    ds = rt.s_arr[1] - rt.s_arr[0]
    idx = min(len(rt.kappas) - 1, max(0, int(round(s_cl / ds))))
    return float(rt.kappas[idx])


def project_to_highway(rt: HighwayRoute, x: float, y: float, hint_idx: int) -> Tuple[float, float, float, float, int]:
    """Fast local projection onto route -> (s, d_lat, road_yaw, kappa, best_idx)."""
    n = len(rt.s_arr)
    lo = max(0, hint_idx - 35)
    hi = min(n, hint_idx + 120)
    dx = rt.pts[lo:hi, 0] - x
    dy = rt.pts[lo:hi, 1] - y
    d2 = dx * dx + dy * dy
    best_rel = int(np.argmin(d2))
    best_i = lo + best_rel

    # If near search window edge, widen globally
    if (best_rel <= 2 and lo > 0) or (best_rel >= (hi - lo - 3) and hi < n):
        dx_all = rt.pts[:, 0] - x
        dy_all = rt.pts[:, 1] - y
        best_i = int(np.argmin(dx_all * dx_all + dy_all * dy_all))

    # Sub-grid projection along local tangent
    rx = x - float(rt.pts[best_i, 0])
    ry = y - float(rt.pts[best_i, 1])
    tx = float(rt.tangents[best_i, 0])
    ty = float(rt.tangents[best_i, 1])
    nx = float(rt.normals[best_i, 0])
    ny = float(rt.normals[best_i, 1])
    ds_local = rx * tx + ry * ty
    s = clamp(float(rt.s_arr[best_i]) + ds_local, 0.0, rt.length_m)
    d_lat = rx * nx + ry * ny
    road_yaw = float(rt.yaws[best_i])
    kappa = float(rt.kappas[best_i])
    return s, d_lat, road_yaw, kappa, best_i


# ---------------------------------------------------------------------------
# Variable-Density Traffic Stream (Moving 42–62 km/h + Static 0 km/h)
# ---------------------------------------------------------------------------
@dataclass
class TrafficObstacle:
    obs_id: int
    s0: float                  # Initial arc-length at t = 0
    d_lat: float               # Lateral lane offset (m)
    speed_mps: float           # 0.0 for static, 11.7–17.2 m/s (42–62 km/h) for moving
    length_m: float
    width_m: float
    kind: str                  # "sedan", "suv", "van", "truck", "static_car", "barrier"
    color_bgr: Tuple[int, int, int]


@dataclass
class RouteTraffic:
    route_id: int
    obstacles: List[TrafficObstacle]
    n_static: int
    n_moving: int


def generate_highspeed_traffic(rt: HighwayRoute, seed_base: int = 20261220) -> RouteTraffic:
    """
    Generate variable-density highway traffic along `rt`:
      - Alternates DENSE traffic clusters and SPARSE open highway stretches.
      - Mixes moving vehicles (42–62 km/h, 11.7–17.2 m/s) AND static stopped cars /
        roadwork barriers (0 km/h, high-speed Moose-Test swerve events).
      - Guarantees >= 5.2 m clear lateral corridor at every longitudinal gate
        and sufficient longitudinal recovery spacing between consecutive gates
        for a 1,500 kg car at 60–75 km/h.
    """
    rng = np.random.default_rng(seed_base + rt.route_id * 1009 + 77)
    obstacles: List[TrafficObstacle] = []
    oid = 0
    n_static = 0
    n_moving = 0

    moving_specs = [
        ("sedan", 4.5, 1.95, (195, 155, 105)),
        ("sedan", 4.6, 1.98, (185, 185, 195)),
        ("suv", 4.9, 2.05, (145, 165, 205)),
        ("van", 5.2, 2.05, (215, 205, 195)),
        ("truck", 6.0, 2.15, (125, 165, 190)),
    ]
    static_specs = [
        ("static_car", 4.5, 1.98, (70, 95, 235)),   # Bright hazard red/orange stopped car
        ("barrier", 3.2, 1.85, (45, 155, 250)),     # Orange/yellow roadwork barrier
    ]

    # Note: moving traffic at ~14 m/s moves ~280 m during a ~20 s stretch while ego
    # runs ~19.5 m/s. We place traffic in ego-encounter longitudinal coordinates s_enc
    # (where ego meets the gate at roughly t_enc = (s_enc - 5.0) / 19.2), then back-compute
    # s0 = s_enc - v_obs * t_enc! That guarantees dense clusters & clear gaps exist
    # RIGHT WHEN EGO ARRIVES at 65–75 km/h, with zero accidental moving-car pileups!
    v_ego_ref = 19.2  # ~69 km/h reference encounter speed

    # Build alternating Dense Clusters & Sparse Open Stretches along route
    # Keep moving traffic within a realistic highway stream band (route_stream_kmh +/- 3.5 km/h)
    # so consecutive dense gates never catch up and collapse the >= 5.2 m navigable corridor!
    route_stream_kmh = float(rng.uniform(47.0, 56.5))
    s_enc = 68.0  # First encounter ~3.3 s after spawn
    is_dense = True
    prev_open_center = rt.spawn_d
    # Track placed moving vehicles per lane to guarantee no overtaking overlaps
    lane_moving_s0_v: Dict[int, List[Tuple[float, float, float]]] = {i: [] for i in range(5)}

    while s_enc < rt.length_m - 48.0:
        if is_dense:
            n_gates = int(rng.integers(3, 5))
            cluster_end = min(rt.length_m - 45.0, s_enc + float(rng.uniform(190.0, 280.0)))
            for g_i in range(n_gates):
                if s_enc >= cluster_end:
                    break
                kappa_here = abs(route_kappa_at_s(rt, s_enc))
                t_enc = max(0.5, (s_enc - 5.0) / v_ego_ref)

                # Choose a guaranteed open corridor of 2 adjacent lanes (>= 5.6 m clear!)
                # Keep the open corridor shiftable within ~1–2 lanes from previous gate
                cand_pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
                valid_pairs = []
                for p in cand_pairs:
                    pair_center = 0.5 * (LANE_CENTERS[p[0]] + LANE_CENTERS[p[1]])
                    if abs(pair_center - prev_open_center) <= 5.8:
                        valid_pairs.append(p)
                if not valid_pairs:
                    valid_pairs = cand_pairs
                open_pair = valid_pairs[int(rng.integers(0, len(valid_pairs)))]
                open_set = set(open_pair)
                prev_open_center = 0.5 * (LANE_CENTERS[open_pair[0]] + LANE_CENTERS[open_pair[1]])

                blocked_lanes = [li for li in range(5) if li not in open_set]
                rng.shuffle(blocked_lanes)
                # Populate 2–3 of the 3 blocked lanes (dense gate!)
                n_cars_gate = 2 if (kappa_here > 1.0 / 135.0 or rng.random() < 0.35) else 3
                chosen_lanes = blocked_lanes[:n_cars_gate]

                # Decide if this gate contains a static Moose-Test obstacle (only on straighter
                # or mild-curve sections so 0.82 G tire grip is physically sufficient!)
                allow_static = (kappa_here < 1.0 / 150.0) and (g_i % 2 == 1 or rng.random() < 0.38)
                placed_static_here = False

                # Keep gate speed within tight highway stream band (42–62 km/h) so gates stay separated!
                gate_speed_base = clamp(
                    route_stream_kmh + float(rng.uniform(-2.8, 2.8)), 43.0, 61.0
                ) * KMH_TO_MPS

                for li in chosen_lanes:
                    d_lane = LANE_CENTERS[li] + float(rng.uniform(-0.22, 0.22))
                    # A static 0 km/h Moose-Test hazard MUST be adjacent to the open 2-lane corridor
                    # so a 1.5-ton car on 0.82 G street tires with 1.0 s visibility has a physically
                    # solvable 1-lane (~3.8 m) evasive swerve (never trapped behind a 3-lane solid wall!).
                    adj_to_open = any(abs(li - oi) == 1 for oi in open_pair)
                    if allow_static and adj_to_open and not placed_static_here and rng.random() < 0.62:
                        # Static stopped car or roadwork barrier (0 km/h!)
                        kind, L_o, W_o, col = static_specs[int(rng.integers(0, len(static_specs)))]
                        s_st = s_enc + float(rng.uniform(-2.5, 2.5))
                        # Ensure static obstacle doesn't collide with any moving car in same lane
                        conflict = False
                        for (ms0, mv, mlen) in lane_moving_s0_v[li]:
                            if ms0 < s_st + 25.0 and ms0 + mv * 55.0 > s_st - 25.0:
                                conflict = True
                                break
                        if not conflict:
                            obstacles.append(
                                TrafficObstacle(
                                    obs_id=oid,
                                    s0=s_st,
                                    d_lat=d_lane,
                                    speed_mps=0.0,
                                    length_m=L_o,
                                    width_m=W_o,
                                    kind=kind,
                                    color_bgr=col,
                                )
                            )
                            oid += 1
                            n_static += 1
                            placed_static_here = True
                            continue

                    # Moving vehicle (42–62 km/h)
                    kind, L_o, W_o, col = moving_specs[int(rng.integers(0, len(moving_specs)))]
                    v_m = clamp(gate_speed_base + float(rng.uniform(-1.1, 1.1)), 42.0 * KMH_TO_MPS, 62.0 * KMH_TO_MPS)
                    s_m_enc = s_enc + float(rng.uniform(-6.5, 6.5))
                    s0_m = s_m_enc - v_m * t_enc
                    # Keep starting position reasonable and non-overlapping in same lane
                    if s0_m < 14.0:
                        # Start ahead of ego at t=0 and adjust speed slightly so it arrives near gate
                        s0_m = float(rng.uniform(18.0, max(22.0, s_m_enc - 12.0)))
                        v_m = clamp((s_m_enc - s0_m) / max(t_enc, 1.0), 42.0 * KMH_TO_MPS, 62.0 * KMH_TO_MPS)
                    # Check lane spacing against existing moving vehicles & static obstacles
                    ok_lane = True
                    for (ms0, mv, mlen) in lane_moving_s0_v[li]:
                        # Check separation over t in [0, 55]
                        for t_chk in (0.0, t_enc * 0.5, t_enc, t_enc + 8.0):
                            if abs((s0_m + v_m * t_chk) - (ms0 + mv * t_chk)) < (L_o + mlen) * 0.5 + 10.0:
                                ok_lane = False
                                break
                        if not ok_lane:
                            break
                    for ob in obstacles:
                        if ob.speed_mps == 0.0 and abs(ob.d_lat - d_lane) < 2.3:
                            if s0_m < ob.s0 + 18.0 and s0_m + v_m * 55.0 > ob.s0 - 18.0:
                                ok_lane = False
                                break
                    if ok_lane:
                        lane_moving_s0_v[li].append((s0_m, v_m, L_o))
                        obstacles.append(
                            TrafficObstacle(
                                obs_id=oid,
                                s0=s0_m,
                                d_lat=d_lane,
                                speed_mps=v_m,
                                length_m=L_o,
                                width_m=W_o,
                                kind=kind,
                                color_bgr=col,
                            )
                        )
                        oid += 1
                        n_moving += 1

                # Longitudinal spacing between gates inside dense cluster (~62–82 m -> ~3.2–4.2 s recovery)
                s_enc += float(rng.uniform(62.0, 84.0))

            # Switch to sparse open highway stretch
            is_dense = False
            s_enc += float(rng.uniform(85.0, 130.0))
        else:
            # Sparse stretch: 1 lone vehicle (or lone static hazard on straightaway)
            kappa_here = abs(route_kappa_at_s(rt, s_enc))
            t_enc = max(0.5, (s_enc - 5.0) / v_ego_ref)
            li = int(rng.integers(0, 5))
            d_lane = LANE_CENTERS[li]
            if kappa_here < 1.0 / 150.0 and rng.random() < 0.45:
                kind, L_o, W_o, col = static_specs[int(rng.integers(0, len(static_specs)))]
                conflict = any(
                    ms0 < s_enc + 20.0 and ms0 + mv * 55.0 > s_enc - 20.0
                    for (ms0, mv, _) in lane_moving_s0_v[li]
                )
                if not conflict:
                    obstacles.append(
                        TrafficObstacle(
                            obs_id=oid,
                            s0=s_enc,
                            d_lat=d_lane,
                            speed_mps=0.0,
                            length_m=L_o,
                            width_m=W_o,
                            kind=kind,
                            color_bgr=col,
                        )
                    )
                    oid += 1
                    n_static += 1
            else:
                kind, L_o, W_o, col = moving_specs[int(rng.integers(0, len(moving_specs)))]
                v_m = clamp(route_stream_kmh + float(rng.uniform(-3.0, 3.0)), 43.0, 61.5) * KMH_TO_MPS
                s0_m = s_enc - v_m * t_enc
                if s0_m >= 16.0:
                    ok_lane = True
                    for (ms0, mv, mlen) in lane_moving_s0_v[li]:
                        for t_chk in (0.0, t_enc, t_enc + 8.0):
                            if abs((s0_m + v_m * t_chk) - (ms0 + mv * t_chk)) < (L_o + mlen) * 0.5 + 10.0:
                                ok_lane = False
                                break
                    for ob in obstacles:
                        if ob.speed_mps == 0.0 and abs(ob.d_lat - d_lane) < 2.3:
                            if s0_m < ob.s0 + 18.0 and s0_m + v_m * 55.0 > ob.s0 - 18.0:
                                ok_lane = False
                                break
                    if ok_lane:
                        lane_moving_s0_v[li].append((s0_m, v_m, L_o))
                        obstacles.append(
                            TrafficObstacle(
                                obs_id=oid,
                                s0=s0_m,
                                d_lat=d_lane,
                                speed_mps=v_m,
                                length_m=L_o,
                                width_m=W_o,
                                kind=kind,
                                color_bgr=col,
                            )
                        )
                        oid += 1
                        n_moving += 1
            is_dense = True
            s_enc += float(rng.uniform(68.0, 95.0))

    # Ensure every route has at least 2 static Moose-Test events if none landed yet
    if n_static < 2:
        for try_s in (160.0, 340.0, 510.0):
            if n_static >= 2 or try_s > rt.length_m - 60.0:
                break
            if abs(route_kappa_at_s(rt, try_s)) > 1.0 / 145.0:
                continue
            t_try = (try_s - 5.0) / v_ego_ref
            # Only place if NO other gate is within +/- 38 m at ego encounter time (preserves >=5.2m gap!)
            nearby = sum(
                1 for ob in obstacles
                if abs((ob.s0 + ob.speed_mps * t_try) - try_s) < 38.0
            )
            if nearby > 0:
                continue
            for li in (2, 1, 3):
                d_lane = LANE_CENTERS[li]
                conflict = any(
                    abs(ob.d_lat - d_lane) < 2.4
                    and (
                        (ob.speed_mps == 0.0 and abs(ob.s0 - try_s) < 55.0)
                        or (ob.speed_mps > 0.0 and ob.s0 < try_s + 22.0 and ob.s0 + ob.speed_mps * 55.0 > try_s - 22.0)
                    )
                    for ob in obstacles
                )
                if not conflict:
                    kind, L_o, W_o, col = static_specs[n_static % 2]
                    obstacles.append(
                        TrafficObstacle(
                            obs_id=oid,
                            s0=try_s,
                            d_lat=d_lane,
                            speed_mps=0.0,
                            length_m=L_o,
                            width_m=W_o,
                            kind=kind,
                            color_bgr=col,
                        )
                    )
                    oid += 1
                    n_static += 1
                    break

    return RouteTraffic(route_id=rt.route_id, obstacles=obstacles, n_static=n_static, n_moving=n_moving)


# ---------------------------------------------------------------------------
# Exact OBB Collision Check (Separating Axis Theorem)
# ---------------------------------------------------------------------------
def _obb_corners(cx: float, cy: float, yaw: float, length_m: float, width_m: float) -> Tuple[Tuple[float, float], ...]:
    hl = 0.5 * length_m
    hw = 0.5 * width_m
    c, s = math.cos(yaw), math.sin(yaw)
    return (
        (cx + hl * c - hw * s, cy + hl * s + hw * c),
        (cx + hl * c + hw * s, cy + hl * s - hw * c),
        (cx - hl * c + hw * s, cy - hl * s - hw * c),
        (cx - hl * c - hw * s, cy - hl * s + hw * c),
    )


def obb_overlap_and_clearance(
    x1: float, y1: float, yaw1: float, l1: float, w1: float,
    x2: float, y2: float, yaw2: float, l2: float, w2: float,
    margin: float = COLLISION_MARGIN_M,
) -> Tuple[bool, float]:
    """Exact 2D SAT OBB overlap test + signed clearance estimate (meters)."""
    # Fast bounding-radius reject
    r_sum = 0.5 * math.hypot(l1, w1) + 0.5 * math.hypot(l2, w2) + margin
    dist_c = math.hypot(x2 - x1, y2 - y1)
    if dist_c > r_sum + 4.0:
        return False, dist_c - r_sum

    c1 = _obb_corners(x1, y1, yaw1, l1 + 2.0 * margin, w1 + 2.0 * margin)
    c2 = _obb_corners(x2, y2, yaw2, l2, w2)
    axes = (
        (math.cos(yaw1), math.sin(yaw1)),
        (-math.sin(yaw1), math.cos(yaw1)),
        (math.cos(yaw2), math.sin(yaw2)),
        (-math.sin(yaw2), math.cos(yaw2)),
    )
    max_sep = -1e9
    for ax, ay in axes:
        p1 = [px * ax + py * ay for px, py in c1]
        p2 = [px * ax + py * ay for px, py in c2]
        sep = max(min(p2) - max(p1), min(p1) - max(p2))
        if sep > max_sep:
            max_sep = sep
    return (max_sep < 0.0), max_sep


# ---------------------------------------------------------------------------
# Strict 1.0-Second Visibility Perception & Delayed Observation Packet
# ---------------------------------------------------------------------------
@dataclass
class VisibleObstacle:
    obs_id: int
    s: float
    d_lat: float
    length_m: float
    width_m: float
    world_x: float
    world_y: float
    world_yaw: float
    kind: str
    true_speed_mps: float      # Used ONLY for rendering/metrics, NOT read by controllers!


@dataclass
class DelayedObservation:
    t: float
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    r: float
    s: float
    d_lat: float
    road_yaw: float
    kappa_now: float
    kappa_vis_max: float       # Max |kappa| inside [0, d_vis]
    kappa_vis_mean: float      # Signed mean kappa inside [0, d_vis]
    d_vis: float
    vis_obstacles: List[VisibleObstacle]


def build_delayed_obs(
    rt: HighwayRoute,
    traffic: RouteTraffic,
    st: VehicleState,
    t_sim: float,
    s_ego: float,
    d_ego: float,
    road_yaw: float,
    kappa_now: float,
) -> DelayedObservation:
    """Strictly enforce 1.0-second visibility bubble [-4.0 m, d_vis] ahead of front bumper."""
    v_spd = math.hypot(st.vx, st.vy)
    d_vis = clamp(v_spd * VIS_TIME_S, VIS_MIN_M, VIS_MAX_M)

    # Visible road curvature inside [s_ego, s_ego + d_vis] ONLY
    k_samples = [
        route_kappa_at_s(rt, s_ego + frac * d_vis)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    kappa_vis_max = max(abs(k) for k in k_samples)
    kappa_vis_mean = sum(k_samples) / len(k_samples)

    # Visible obstacles inside [-4.0 m, d_vis] bumper-to-bumper ONLY
    vis_obs: List[VisibleObstacle] = []
    ego_front_s = s_ego + 0.5 * EGO_LENGTH_M
    ego_rear_s = s_ego - 0.5 * EGO_LENGTH_M

    for ob in traffic.obstacles:
        s_ob = ob.s0 + ob.speed_mps * t_sim
        if s_ob < 0.0 or s_ob > rt.length_m + 10.0:
            continue
        ob_rear_s = s_ob - 0.5 * ob.length_m
        ob_front_s = s_ob + 0.5 * ob.length_m
        b2b_ahead = ob_rear_s - ego_front_s
        rear_gap = ob_front_s - ego_rear_s
        if b2b_ahead <= d_vis and rear_gap >= -REAR_VIS_M:
            rx, ry, ryaw, _, _, nx, ny = sample_route_at_s(rt, s_ob)
            vis_obs.append(
                VisibleObstacle(
                    obs_id=ob.obs_id,
                    s=s_ob,
                    d_lat=ob.d_lat,
                    length_m=ob.length_m,
                    width_m=ob.width_m,
                    world_x=rx + nx * ob.d_lat,
                    world_y=ry + ny * ob.d_lat,
                    world_yaw=ryaw,
                    kind=ob.kind,
                    true_speed_mps=ob.speed_mps,
                )
            )

    return DelayedObservation(
        t=t_sim,
        x=st.x,
        y=st.y,
        yaw=st.yaw,
        vx=st.vx,
        vy=st.vy,
        r=st.r,
        s=s_ego,
        d_lat=d_ego,
        road_yaw=road_yaw,
        kappa_now=kappa_now,
        kappa_vis_max=kappa_vis_max,
        kappa_vis_mean=kappa_vis_mean,
        d_vis=d_vis,
        vis_obstacles=vis_obs,
    )


# ---------------------------------------------------------------------------
# Controller A — Naive High-Speed Avoidance (No Yaw-Inertia Damping / Counter-Steer)
# ---------------------------------------------------------------------------
class NaiveHighSpeedController:
    """
    Reactive proportional lateral/heading steering at 65–75 km/h WITHOUT:
      - 1.5-ton yaw-inertia / slip-angle counter-steering
      - 2D Smith Predictor for 133.3 ms Remote Play FIFO + 0.22 s steer rack lag
      - Pacejka front peak-slip clamping or Kamm-circle braking coordination
    """

    def __init__(self) -> None:
        self.d_target: float = 0.0
        self.prev_obs_s: Dict[int, Tuple[float, float]] = {}

    def step(
        self,
        obs: DelayedObservation,
        cmd_history: Deque[Tuple[float, float, float]],
    ) -> Tuple[float, float, float, float, bool]:
        # Simple reactive gap scan inside 1.0s bubble
        cands = np.linspace(-7.4, 7.4, 31)
        best_d = self.d_target
        best_cost = 1e12
        for dc in cands:
            cost = 0.06 * abs(dc - obs.d_lat) + 0.03 * abs(dc)
            for ob in obs.vis_obstacles:
                ds = ob.s - obs.s
                if -3.0 <= ds <= obs.d_vis + 5.0:
                    lat_clr = abs(dc - ob.d_lat) - 0.5 * (EGO_WIDTH_M + ob.width_m)
                    if lat_clr < 0.7:
                        cost += 2000.0 * (0.7 - lat_clr) ** 2 + 500.0
                    elif lat_clr < 1.8:
                        cost += 25.0 * (1.8 - lat_clr)
            if cost < best_cost:
                best_cost = cost
                best_d = float(dc)
        self.d_target = best_d

        # Naive proportional lateral + heading steering (NO yaw/slip damping, NO Smith lag comp!)
        d_err = self.d_target - obs.d_lat
        psi_err = wrap_angle(obs.yaw - obs.road_yaw)
        # Reactive high-gain steer tries to yank 1.5-ton car quickly into open lane
        steer_cmd = clamp(0.24 * d_err - 1.35 * psi_err + 1.8 * obs.kappa_vis_mean, -1.0, 1.0)

        # Cruise target 68–76 km/h; slams brake naively if obstacle very close ahead
        v_tgt = 73.0 * KMH_TO_MPS - 18.0 * obs.kappa_vis_max
        v_tgt = clamp(v_tgt, 62.0 * KMH_TO_MPS, 76.0 * KMH_TO_MPS)

        urgent_block = any(
            0.0 < (ob.s - obs.s) < 15.0 and abs(ob.d_lat - obs.d_lat) < 2.2
            for ob in obs.vis_obstacles
        )
        if urgent_block:
            # Naive panic brake + full steer -> triggers real Kamm-circle / lift-off oversteer!
            thr_cmd = 0.0
            brk_cmd = 0.85
        else:
            v_err = v_tgt - obs.vx
            thr_cmd = clamp(0.18 + 0.28 * v_err, 0.0, 1.0)
            brk_cmd = clamp(-0.25 * v_err, 0.0, 0.7)

        return steer_cmd, thr_cmd, brk_cmd, self.d_target, False


# ---------------------------------------------------------------------------
# Controller B — 1.5-Ton High-Speed Counter-Steer & Slip-Stabilized S0
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CounterSteerS0Params:
    v_cruise_kmh: float = 75.0         # Open highway target (60–80 km/h)
    v_dense_kmh: float = 64.5          # Dense traffic weaving speed (stays >60 km/h!)
    v_min_dodge_kmh: float = 58.0      # Floor during static Moose-Test swerve
    # Smith predictor horizon (8 FIFO frames + 2 half-ZOH = 10 frames = 0.167 s)
    smith_lead_frames: int = 2
    # Lateral approach & yaw-rate / slip-angle counter-steer gains
    k_d_lat: float = 2.15              # Lateral offset -> desired lateral velocity (1/s)
    k_d_urgent: float = 3.90           # Urgent static Moose-Test swerve gain
    max_approach_rad: float = 0.23     # ~13.2 deg normal lane change (prevents tail swing!)
    max_approach_urgent: float = 0.31  # ~17.8 deg emergency Moose-Test (keeps rear tail tucked!)
    k_psi_r: float = 4.80              # Course-angle error -> target yaw rate
    k_r_damp: float = 0.42             # Active yaw-rate damping / counter-steer gain (rad / (rad/s))
    k_beta_stab: float = 0.86          # Active sideslip counter-steer gain (steers INTO skid!)
    k_lead_rack: float = 1.05          # Phase-lead boost for 0.22 s heavy steering rack
    alpha_f_lim_deg: float = 9.2       # Keep predicted next-tick front slip right at Pacejka peak!
    alpha_f_emg_deg: float = 10.8      # Full peak grip during static Moose-Test swerve
    a_lat_budget_g: float = 0.80       # Normal lateral G budget inside 0.82 G limit
    a_lat_urgent_g: float = 1.06       # Crisp transient turn-in authority (capped by rear-slip guard!)
    k_us_ff: float = 0.0022            # Understeer gradient feedforward


class CounterSteerS0Controller:
    """
    1.5-Ton High-Speed Counter-Steer & Slip-Stabilized S0:
      1. Strictly blind 2-frame obstacle velocity estimator inside 1.0 s bubble.
      2. 2D Pacejka + Inertia Smith Predictor across 133.3 ms Remote Play FIFO + ZOH.
      3. Trajectory-checked multi-lane dynamic gap planner in Frenet (s, d).
      4. Active counter-steering (yaw-rate damping + excess sideslip stabilization) +
         rack-lead peak-slip protection (clamps 1-step-ahead front tire slip!).
      5. Kamm-circle trail-braking & 60–80 km/h speed manager.
    """

    def __init__(self, rt: HighwayRoute, params: CounterSteerS0Params = CounterSteerS0Params()) -> None:
        self.rt = rt
        self.p = params
        self.d_target: float = rt.spawn_d
        self.prev_obs_track: Dict[int, Tuple[float, float, float]] = {}  # id -> (t, s, v_est)
        self.est_delta: float = 0.0
        self.est_thr: float = 0.15
        self.est_brk: float = 0.0
        self.hint_idx: int = 10

    def _update_obstacle_velocities(self, obs: DelayedObservation) -> Dict[int, float]:
        """Strictly blind 2-frame velocity estimation for obstacles inside the 1.0 s bubble."""
        v_map: Dict[int, float] = {}
        active_ids = set()
        for ob in obs.vis_obstacles:
            active_ids.add(ob.obs_id)
            prev = self.prev_obs_track.get(ob.obs_id)
            if prev is not None:
                dt = obs.t - prev[0]
                if dt > 0.015:
                    raw_v = (ob.s - prev[1]) / dt
                    if abs(raw_v) < 1.5:
                        v_est = 0.0
                    else:
                        v_est = clamp(0.70 * raw_v + 0.30 * prev[2], 0.0, 22.0)
                else:
                    v_est = prev[2]
            else:
                # First frame seen: strictly blind! Assume static (0.0 m/s) conservatively
                # for this single 66.7 ms tick so we react immediately to static hazards,
                # then measure true velocity on frame 2!
                v_est = 0.0
            self.prev_obs_track[ob.obs_id] = (obs.t, ob.s, v_est)
            v_map[ob.obs_id] = v_est

        for old_id in list(self.prev_obs_track.keys()):
            if old_id not in active_ids:
                del self.prev_obs_track[old_id]
        return v_map

    def _smith_predict(
        self,
        obs: DelayedObservation,
        cmd_history: Deque[Tuple[float, float, float]],
    ) -> Tuple[VehicleState, float, float, float, float]:
        """
        Propagate delayed observation forward through the 8-frame Remote Play FIFO +
        lead frames using the exact 1,500 kg Pacejka dynamic model.
        """
        st = VehicleState(
            x=obs.x,
            y=obs.y,
            yaw=obs.yaw,
            vx=obs.vx,
            vy=obs.vy,
            r=obs.r,
            delta=self.est_delta,
            thr_act=self.est_thr,
            brk_act=self.est_brk,
        )
        cmds = list(cmd_history)
        if not cmds:
            cmds = [(0.0, 0.15, 0.0)] * TOTAL_DELAY_FRAMES

        n_steps = len(cmds)
        for i, (sc, tc, bc) in enumerate(cmds):
            st = step_1500kg_vehicle(st, sc, tc, bc, dt_frame=DT_PHYS, substeps=2)
            if i == min(CTRL_STRIDE - 1, n_steps - 1):
                self.est_delta = st.delta
                self.est_thr = st.thr_act
                self.est_brk = st.brk_act

        last_sc, last_tc, last_bc = cmds[-1]
        for _ in range(self.p.smith_lead_frames):
            st = step_1500kg_vehicle(st, last_sc, last_tc, last_bc, dt_frame=DT_PHYS, substeps=2)

        s_p, d_p, road_yaw_p, kappa_p, self.hint_idx = project_to_highway(self.rt, st.x, st.y, self.hint_idx)
        return st, s_p, d_p, road_yaw_p, kappa_p

    def _plan_dynamic_gap(
        self,
        obs: DelayedObservation,
        v_map: Dict[int, float],
        s_p: float,
        d_p: float,
        v_d_p: float,
        v_ego: float,
        kappa_vis: float,
    ) -> Tuple[float, bool, float, int, float, float, float]:
        """
        Evaluate 53 lateral lane candidates inside [-7.8, +7.8] m checking:
          (a) Immediate side-box corridor [d_min_now, d_max_now] from cars alongside ego,
          (b) Target lane clearance against ALL visible obstacles ahead (rejecting pinches!),
          (c) Lag-limited 1.5-ton swerve trajectory clearance at passing instant t_pass,
          (d) Lead vehicle speed directly in our lane (for safe side-boxed speed matching).
        """
        t_shift = TOTAL_DELAY_S + self.p.smith_lead_frames * DT_PHYS
        pred_obs: List[Tuple[float, float, float, float, float]] = []
        urgent_static = False
        min_ttc = 9.9
        n_ahead = 0
        v_lead_lane = 99.0

        # Compute immediate side-box bounds from cars currently overlapping ego longitudinally!
        d_min_now = -7.95
        d_max_now = +7.95

        for ob in obs.vis_obstacles:
            v_ob = v_map.get(ob.obs_id, 0.0)
            s_ob_p = ob.s + v_ob * t_shift
            ds_p = s_ob_p - s_p
            half_l_front = 0.5 * (EGO_LENGTH_M + ob.length_m) + 2.3
            half_l_rear = 0.5 * (EGO_LENGTH_M + ob.length_m) + 0.70
            half_w_side = 0.5 * (EGO_WIDTH_M + ob.width_m) + 0.92

            # Side-by-side longitudinal overlap guard (tighter behind rear bumper so a passed car
            # never traps us in front of a static hazard ahead!)
            if -half_l_rear <= ds_p <= half_l_front:
                if ob.d_lat > d_p + 0.35:
                    d_max_now = min(d_max_now, ob.d_lat - half_w_side)
                elif ob.d_lat < d_p - 0.35:
                    d_min_now = max(d_min_now, ob.d_lat + half_w_side)

            min_ds_keep = -(0.5 * (EGO_LENGTH_M + ob.length_m) + 2.0)
            if ds_p >= min_ds_keep:
                if ds_p > -0.5:
                    n_ahead += 1
                pred_obs.append((s_ob_p, ob.d_lat, v_ob, ob.length_m, ob.width_m))
                rel_v = max(0.5, v_ego - v_ob)
                b2b = ds_p - 0.5 * (EGO_LENGTH_M + ob.length_m)
                if b2b > -1.5 and abs(ob.d_lat - d_p) < 0.5 * (EGO_WIDTH_M + ob.width_m) + 1.05:
                    if b2b > 0.0 and v_ob < v_lead_lane:
                        v_lead_lane = v_ob
                    ttc = max(0.05, max(0.0, b2b) / rel_v)
                    if ttc < min_ttc:
                        min_ttc = ttc
                    if v_ob < 2.0 and b2b < 26.0:
                        urgent_static = True

        if not pred_obs:
            d_open = clamp(d_p * 0.86, -3.5, 3.5)
            if abs(kappa_vis) > 0.004:
                d_open = clamp(d_open + math.copysign(1.0, kappa_vis), -3.8, 3.8)
            self.d_target = clamp(0.65 * d_open + 0.35 * self.d_target, -7.8, 7.8)
            return self.d_target, False, min_ttc, 0, d_min_now, d_max_now, v_lead_lane

        cands = np.linspace(-7.45, 7.45, 53)
        t_grid = (0.12, 0.24, 0.38, 0.54, 0.72, 0.92, 1.15, 1.40)
        a_curve = abs(kappa_vis) * v_ego * v_ego
        tau_eff = 0.20

        best_d = self.d_target
        best_cost = 1e18

        for dc in cands:
            dc_f = float(dc)
            # True curved-road evasion physics:
            #   - Dodging INSIDE a curve fights centrifugal load -> a_avail = a_tire - v^2*|kappa|
            #   - Dodging OUTSIDE a curve leverages centrifugal load -> a_avail = a_tire + v^2*|kappa|
            swerve_dir = dc_f - d_p
            if swerve_dir * kappa_vis > 0.0:
                a_swerve = max(2.4, 0.78 * G_ACCEL - a_curve)
            elif swerve_dir * kappa_vis < 0.0:
                a_swerve = min(9.6, 0.78 * G_ACCEL + a_curve)
            else:
                a_swerve = 0.78 * G_ACCEL

            # Prefer central lanes (keeps escape room on BOTH left and right!)
            cost = (
                0.22 * abs(dc_f - d_p)
                + 0.22 * abs(dc_f - self.d_target)
                + 0.20 * (dc_f * dc_f) / 10.0
            )
            # Small bonus for outside-of-curve evasion when facing an urgent static obstacle!
            if urgent_static and swerve_dir * kappa_vis > 0.0 and abs(kappa_vis) > 0.002:
                cost += 3.5 * abs(kappa_vis) * 100.0
            wall_margin = CORRIDOR_HALF_W - (abs(dc_f) + 0.5 * EGO_WIDTH_M)
            if wall_margin < 1.55:
                cost += 28.0 * (1.55 - wall_margin) ** 2

            if kappa_vis > 0.003 and dc_f < -5.8:
                cost += 60.0 * (-5.8 - dc_f) ** 2 + 25.0 * (-5.8 - dc_f)
            elif kappa_vis < -0.003 and dc_f > 5.8:
                cost += 60.0 * (dc_f - 5.8) ** 2 + 25.0 * (dc_f - 5.8)

            # If a side-by-side car blocks crossing to one side during an urgent dodge,
            # immediately prefer the UNBOXED escape side instead of banging against the side box!
            if urgent_static or min_ttc < 1.35:
                if dc_f > d_max_now + 0.15:
                    cost += 25000.0 * (dc_f - d_max_now)
                elif dc_f < d_min_now - 0.15:
                    cost += 25000.0 * (d_min_now - dc_f)

            collision_pen = 0.0

            for (s_ob0, d_ob, v_ob, l_ob, w_ob) in pred_obs:
                half_l = 0.5 * (EGO_LENGTH_M + l_ob) + 0.85
                # Generous lateral clearance buffer (extra for static hazards & wide trucks!)
                extra_w = 0.68 if v_ob < 2.0 else 0.60
                half_w = 0.5 * (EGO_WIDTH_M + w_ob) + extra_w
                ds_now = s_ob0 - s_p

                # (A) Target-lane clearance against EVERY obstacle ahead (hard rejects pinches!)
                if ds_now > -half_l:
                    lat_clr_tgt = abs(dc_f - d_ob) - half_w
                    if lat_clr_tgt < 0.0:
                        prox = 1.0 + 14.0 / max(3.0, abs(ds_now))
                        collision_pen += prox * (32000.0 + 55000.0 * (-lat_clr_tgt) ** 2)
                    elif lat_clr_tgt < 0.75:
                        collision_pen += 110.0 * (0.75 - lat_clr_tgt) ** 2
                    elif lat_clr_tgt < 1.50:
                        collision_pen += 10.0 * (1.50 - lat_clr_tgt)

                # (B) Trajectory transition check at longitudinal overlap instants
                worst_traj_clr = 9.9
                for tg in t_grid:
                    s_ego_t = s_p + v_ego * tg
                    s_ob_t = s_ob0 + v_ob * tg
                    if abs(s_ego_t - s_ob_t) <= half_l:
                        max_shift = 0.5 * a_swerve * max(0.0, tg - 0.05) ** 2 / (1.0 + tau_eff / tg)
                        d_free = d_p + v_d_p * min(tg, 0.28)
                        d_t = clamp(d_free + clamp(dc_f - d_free, -max_shift - 0.15, max_shift + 0.15), -8.6, 8.6)
                        lat_c = abs(d_t - d_ob) - half_w
                        if lat_c < worst_traj_clr:
                            worst_traj_clr = lat_c

                rel_v = v_ego - v_ob
                if rel_v > 0.6 and ds_now > -half_l:
                    t_pass = ds_now / rel_v
                    if 0.02 <= t_pass <= 2.60:
                        max_shift = 0.5 * a_swerve * max(0.0, t_pass - 0.05) ** 2 / (1.0 + tau_eff / t_pass)
                        d_free = d_p + v_d_p * min(t_pass, 0.28)
                        d_at_pass = clamp(d_free + clamp(dc_f - d_free, -max_shift - 0.15, max_shift + 0.15), -8.6, 8.6)
                        lat_c_pass = abs(d_at_pass - d_ob) - half_w
                        if lat_c_pass < worst_traj_clr:
                            worst_traj_clr = lat_c_pass

                if worst_traj_clr < 0.0:
                    collision_pen += 14000.0 + 25000.0 * (-worst_traj_clr) ** 2
                elif worst_traj_clr < 0.60:
                    collision_pen += 140.0 * (0.60 - worst_traj_clr) ** 2

            cost += collision_pen
            if cost < best_cost:
                best_cost = cost
                best_d = dc_f

        if urgent_static or abs(best_d - d_p) > 1.6:
            self.d_target = best_d
        else:
            self.d_target = clamp(0.82 * best_d + 0.18 * self.d_target, -7.8, 7.8)

        return self.d_target, urgent_static, min_ttc, n_ahead, d_min_now, d_max_now, v_lead_lane

    def step(
        self,
        obs: DelayedObservation,
        cmd_history: Deque[Tuple[float, float, float]],
    ) -> Tuple[float, float, float, float, bool]:
        p = self.p
        v_map = self._update_obstacle_velocities(obs)
        st_p, s_p, d_p, road_yaw_p, kappa_p = self._smith_predict(obs, cmd_history)

        v_ego = max(8.0, math.hypot(st_p.vx, st_p.vy))
        psi_err_p = wrap_angle(st_p.yaw - road_yaw_p)
        course_err_p = wrap_angle(psi_err_p + st_p.beta)
        v_d_p = v_ego * math.sin(course_err_p)

        kappa_use = 0.65 * kappa_p + 0.35 * obs.kappa_vis_mean

        d_tgt_plan, urgent_static, min_ttc, n_ahead, d_min_now, d_max_now, v_lead_lane = self._plan_dynamic_gap(
            obs, v_map, s_p, d_p, v_d_p, v_ego, kappa_use
        )

        # Enforce immediate side-box corridor so we NEVER swerve sideways into a car beside us!
        if d_min_now <= d_max_now:
            d_tgt = clamp(d_tgt_plan, d_min_now, d_max_now)
            squeezed_both = False
        else:
            # Passing between two side vehicles: smoothly hold exact center midpoint (zero chattering!)
            d_tgt = clamp(0.5 * (d_min_now + d_max_now), -7.8, 7.8)
            squeezed_both = True
        side_boxed = abs(d_tgt - d_tgt_plan) > 0.35

        # --- Lateral Approach & Target Yaw-Rate ---
        d_err = d_tgt - d_p
        k_d = p.k_d_urgent if urgent_static else p.k_d_lat
        max_app = p.max_approach_urgent if urgent_static else p.max_approach_rad

        v_d_des = clamp(k_d * d_err - 0.16 * v_d_p, -v_ego * math.sin(max_app), v_ego * math.sin(max_app))
        # Predictive side-box cushion (only when NOT squeezed from both sides simultaneously!)
        d_stop_side = d_p + 0.5 * v_d_p * abs(v_d_p) / 3.2
        side_push = False
        if not squeezed_both:
            if d_min_now > -7.5 and (d_p < d_min_now + 0.85 or d_stop_side < d_min_now + 0.45) and v_d_p < 0.4:
                v_d_des = max(v_d_des, 3.6 * (d_min_now + 0.75 - d_p) - 0.70 * v_d_p)
                side_push = True
            if d_max_now < 7.5 and (d_p > d_max_now - 0.85 or d_stop_side > d_max_now - 0.45) and v_d_p > -0.4:
                v_d_des = min(v_d_des, 3.6 * (d_max_now - 0.75 - d_p) - 0.70 * v_d_p)
                side_push = True
        psi_des = math.asin(clamp(v_d_des / v_ego, -math.sin(max_app), math.sin(max_app)))

        # Predictive wall-barrier guard (accounts for lateral momentum v_d_p!)
        d_stop_lat = d_p + 0.5 * v_d_p * abs(v_d_p) / 3.8
        wall_urgent = False
        if d_stop_lat > 7.1 or d_p > 6.8:
            overshoot = max(d_stop_lat - 7.1, d_p - 6.8)
            psi_des = min(psi_des, -clamp(0.22 * overshoot, 0.09, 0.32))
            wall_urgent = True
        elif d_stop_lat < -7.1 or d_p < -6.8:
            overshoot = max(-7.1 - d_stop_lat, -6.8 - d_p)
            psi_des = max(psi_des, clamp(0.22 * overshoot, 0.09, 0.32))
            wall_urgent = True

        # Target yaw rate from road curvature + course-angle tracking
        r_ff = v_ego * kappa_use
        r_track = p.k_psi_r * wrap_angle(psi_des - course_err_p)
        # Smooth rear-slip stability governor: Pacejka peaks near ~11 deg, so allow full grip
        # up to ~8.8 deg rear slip, then smoothly blend down toward 0.80 G so tail never whips!
        ar_pred_deg = abs(math.degrees(-math.atan2(st_p.vy - B_CG_M * st_p.r, max(st_p.vx, 2.0))))
        if urgent_static or side_push or wall_urgent:
            blend = clamp((ar_pred_deg - 8.4) / 2.2, 0.0, 1.0)
            g_bud = p.a_lat_urgent_g * (1.0 - blend) + 0.81 * blend
        else:
            blend = clamp((ar_pred_deg - 8.2) / 2.0, 0.0, 1.0)
            g_bud = p.a_lat_budget_g * (1.0 - blend) + 0.76 * blend
        r_max = (g_bud * G_ACCEL) / v_ego
        r_target = clamp(r_ff + r_track, -r_max, r_max)

        # --- Active Counter-Steer & Slip-Stabilized Steering Law ---
        delta_ff = (WHEELBASE_M * r_target / v_ego) + p.k_us_ff * v_ego * r_target

        # Equilibrium steady-state sideslip for desired yaw rate r_target
        beta_eq = clamp(-0.088 * r_target, -0.072, 0.072)
        beta_excess = st_p.beta - beta_eq

        # Smooth counter-steer gain ramp as rear slip approaches Pacejka peak (~10-11 deg)
        cs_ramp = clamp((ar_pred_deg - 8.6) / 2.4, 0.0, 1.0)
        k_beta_eff = p.k_beta_stab * ((0.68 if (urgent_static or wall_urgent) else 0.92) + 0.65 * cs_ramp)
        delta_r_damp = -p.k_r_damp * (st_p.r - r_target)
        delta_beta = +k_beta_eff * beta_excess

        delta_des = delta_ff + delta_r_damp + delta_beta

        # Smooth Peak-Grip Swerve Assist (continuous taper, zero snap!)
        front_flow = math.atan2(st_p.vy + A_CG_M * st_p.r, max(st_p.vx, 2.0))
        if (urgent_static or wall_urgent) and not side_boxed and abs(d_err) > 0.95:
            sgn_sw = 1.0 if d_err > 0.0 else -1.0
            c_align = course_err_p * sgn_sw
            w_ar = clamp((8.8 - ar_pred_deg) / 2.2, 0.0, 1.0)
            w_ca = clamp((0.24 - c_align) / 0.08, 0.0, 1.0)
            w_sw = w_ar * w_ca
            if w_sw > 0.01:
                delta_peak = front_flow + sgn_sw * math.radians(8.8)
                if sgn_sw > 0.0 and delta_peak > delta_des:
                    delta_des = delta_des + w_sw * (delta_peak - delta_des)
                elif sgn_sw < 0.0 and delta_peak < delta_des:
                    delta_des = delta_des + w_sw * (delta_peak - delta_des)

        delta_cmd_rad = delta_des + p.k_lead_rack * (delta_des - st_p.delta)

        # Pacejka Peak-Slip Protection applied to 1-TICK-AHEAD rack angle `delta_next`
        alpha_lim = math.radians(p.alpha_f_emg_deg if urgent_static else p.alpha_f_lim_deg)
        rack_gain = clamp(DT_CTRL / TAU_STEER_S, 0.15, 0.65)
        delta_next_lo = front_flow - alpha_lim
        delta_next_hi = front_flow + alpha_lim
        cmd_lo = st_p.delta + (delta_next_lo - st_p.delta) / rack_gain
        cmd_hi = st_p.delta + (delta_next_hi - st_p.delta) / rack_gain
        delta_cmd_rad = clamp(delta_cmd_rad, cmd_lo, cmd_hi)

        delta_max = speed_sensitive_max_steer(v_ego)
        steer_norm = clamp(delta_cmd_rad / delta_max, -1.0, 1.0)

        counter_steer_active = (
            (st_p.r * delta_cmd_rad < -0.008 and abs(st_p.r) > 0.11)
            or (abs(math.degrees(st_p.beta)) > 2.4 and st_p.beta * delta_cmd_rad > 0.002)
            or (abs(delta_r_damp + delta_beta) > 0.030 and (delta_r_damp + delta_beta) * delta_ff < -0.0008)
        )

        # --- High-Speed 60–80 km/h Speed & Kamm-Circle Trail-Braking Manager ---
        v_tgt = p.v_cruise_kmh * KMH_TO_MPS

        if obs.kappa_vis_max > 0.0022:
            v_curve = math.sqrt((0.20 * G_ACCEL) / obs.kappa_vis_max)
            v_tgt = min(v_tgt, max(62.0 * KMH_TO_MPS, v_curve))

        if n_ahead >= 2:
            v_tgt = min(v_tgt, p.v_dense_kmh * KMH_TO_MPS)
        elif n_ahead == 1:
            v_tgt = min(v_tgt, (p.v_dense_kmh + 4.5) * KMH_TO_MPS)

        if urgent_static or min_ttc < 1.25:
            v_tgt = min(v_tgt, p.v_min_dodge_kmh * KMH_TO_MPS)
        if side_boxed and min_ttc < 2.2:
            # Match lead vehicle speed briefly (~0.4 s) while waiting for side-by-side car to clear!
            v_match = max(42.0 * KMH_TO_MPS, v_lead_lane - 1.5) if v_lead_lane < 50.0 else 52.0 * KMH_TO_MPS
            v_tgt = min(v_tgt, v_match)

        a_lat_g = abs(st_p.ay_body) / G_ACCEL
        kamm_spare = math.sqrt(max(0.0, 1.0 - (min(a_lat_g, 0.78) / 0.80) ** 2))
        slip_deg = abs(math.degrees(st_p.beta))

        v_err = v_tgt - st_p.vx
        if v_err >= -0.3:
            thr_scale = clamp(1.0 - max(0.0, slip_deg - 4.0) / 8.0, 0.25, 1.0) * max(0.35, kamm_spare)
            thr_cmd = clamp((0.18 + 0.30 * v_err) * thr_scale, 0.0, 1.0)
            brk_cmd = 0.0
        else:
            thr_cmd = 0.0
            if urgent_static and not side_boxed:
                brk_cap = 0.05 * kamm_spare
            elif side_boxed:
                brk_cap = 0.82 * kamm_spare
            else:
                brk_cap = 0.58 * kamm_spare * clamp(1.0 - max(0.0, slip_deg - 4.0) / 8.0, 0.20, 1.0)
            brk_cmd = clamp(-0.34 * v_err, 0.0, brk_cap)

        return steer_norm, thr_cmd, brk_cmd, d_tgt, counter_steer_active


# ---------------------------------------------------------------------------
# Simulation Recording & Runner (100 Routes)
# ---------------------------------------------------------------------------
@dataclass
class FrameRecord:
    t: float
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    r: float
    s: float
    d_lat: float
    road_yaw: float
    delta: float
    steer_cmd: float
    thr_cmd: float
    brk_cmd: float
    ax_g: float
    ay_g: float
    alpha_f_deg: float
    alpha_r_deg: float
    beta_deg: float
    d_vis: float
    d_target: float
    counter_steer: bool
    status: str
    skid_intensity_r: float    # [0, 1] rear tire skid mark darkness
    skid_intensity_f: float    # [0, 1] front tire skid mark darkness


@dataclass
class SimResult:
    route_id: int
    label: str
    archetype: str
    controller: str
    survived: bool
    status: str                # "ARRIVED", "COLLISION", "SPINOUT", "CORRIDOR_EXIT", "TIMEOUT"
    death_reason: str
    elapsed_s: float
    progress_pct: float
    avg_kmh: float
    min_kmh: float
    max_kmh: float
    peak_lat_g: float
    peak_slip_deg: float
    peak_alpha_r_deg: float
    counter_steer_pct: float
    max_abs_d_m: float
    min_clearance_m: float
    n_dodged: int
    frames: List[FrameRecord] = field(default_factory=list)


def simulate_route(
    rt: HighwayRoute,
    traffic: RouteTraffic,
    controller_name: str,
    record_stride: int = 0,
    post_death_frames: int = 0,
) -> SimResult:
    """
    Run one 60 Hz (240 Hz substep) simulation with 15 Hz ZOH & 133.3 ms FIFO lag.
    `post_death_frames` lets the video show the dramatic spinout/slide for ~0.8 s after
    triggering SPINOUT/COLLISION while locking the official death status.
    """
    st = VehicleState(
        x=rt.spawn_x,
        y=rt.spawn_y,
        yaw=rt.spawn_yaw,
        vx=SPAWN_SPEED_MPS,
        vy=0.0,
        r=0.0,
        delta=0.0,
        thr_act=0.18,
        brk_act=0.0,
    )

    if controller_name == "naive":
        ctrl = NaiveHighSpeedController()
    else:
        ctrl = CounterSteerS0Controller(rt)

    hint_idx = 10
    s_ego, d_ego, road_yaw, kappa_now, hint_idx = project_to_highway(rt, st.x, st.y, hint_idx)

    # Pre-fill observation delay FIFO (4 frames) & command delay FIFO (4 frames)
    init_obs = build_delayed_obs(rt, traffic, st, 0.0, s_ego, d_ego, road_yaw, kappa_now)
    obs_fifo: Deque[DelayedObservation] = collections.deque([init_obs] * OBS_DELAY_FRAMES, maxlen=OBS_DELAY_FRAMES)
    cmd_fifo: Deque[Tuple[float, float, float]] = collections.deque(
        [(0.0, 0.18, 0.0)] * CMD_DELAY_FRAMES, maxlen=CMD_DELAY_FRAMES
    )
    # Full 8-frame command history known to Controller B's Smith predictor
    cmd_hist: Deque[Tuple[float, float, float]] = collections.deque(
        [(0.0, 0.18, 0.0)] * TOTAL_DELAY_FRAMES, maxlen=TOTAL_DELAY_FRAMES
    )

    cur_steer, cur_thr, cur_brk = 0.0, 0.18, 0.0
    cur_d_target = rt.spawn_d
    cur_cs = False

    max_frames = int(math.ceil((rt.length_m / 11.0 + 12.0) * PHYS_HZ))
    status = "RUNNING"
    death_reason = ""
    death_frame = -1
    passed_ids = set()

    sum_kmh = 0.0
    n_alive_frames = 0
    min_kmh = 999.0
    max_kmh = 0.0
    peak_lat_g = 0.0
    peak_slip_deg = 0.0
    peak_alpha_r_deg = 0.0
    max_abs_d = 0.0
    min_clr = 99.0
    cs_frames = 0

    frames: List[FrameRecord] = []

    for fi in range(max_frames):
        t_sim = fi * DT_PHYS
        is_alive = (status == "RUNNING")

        # 15 Hz Zero-Order-Hold controller execution on delayed observation
        if fi % CTRL_STRIDE == 0 and is_alive:
            delayed_obs = obs_fifo[0]
            cur_steer, cur_thr, cur_brk, cur_d_target, cur_cs = ctrl.step(delayed_obs, cmd_hist)
        elif not is_alive:
            # Post-death visual coast/slide for dramatic spinout footage
            cur_thr = 0.0
            cur_brk = 0.55

        # Push latest ZOH command into Remote Play transport FIFO
        cmd_fifo.append((cur_steer, cur_thr, cur_brk))
        cmd_hist.append((cur_steer, cur_thr, cur_brk))
        exec_steer, exec_thr, exec_brk = cmd_fifo[0]

        # Step 1,500 kg Pacejka physics (240 Hz substeps)
        st = step_1500kg_vehicle(st, exec_steer, exec_thr, exec_brk, dt_frame=DT_PHYS, substeps=SUBSTEPS)
        s_ego, d_ego, road_yaw, kappa_now, hint_idx = project_to_highway(rt, st.x, st.y, hint_idx)

        # Build & enqueue observation for future delayed perception
        obs_now = build_delayed_obs(rt, traffic, st, t_sim + DT_PHYS, s_ego, d_ego, road_yaw, kappa_now)
        obs_fifo.append(obs_now)

        v_kmh = math.hypot(st.vx, st.vy) * MPS_TO_KMH
        lat_g = abs(st.ay_body) / G_ACCEL
        beta_deg = math.degrees(st.beta)
        af_deg = math.degrees(st.alpha_f)
        ar_deg = math.degrees(st.alpha_r)
        hdg_err_deg = abs(math.degrees(wrap_angle(st.yaw - road_yaw)))

        if is_alive:
            n_alive_frames += 1
            sum_kmh += v_kmh
            if v_kmh < min_kmh:
                min_kmh = v_kmh
            if v_kmh > max_kmh:
                max_kmh = v_kmh
            if lat_g > peak_lat_g:
                peak_lat_g = lat_g
            if abs(beta_deg) > peak_slip_deg:
                peak_slip_deg = abs(beta_deg)
            if abs(ar_deg) > peak_alpha_r_deg:
                peak_alpha_r_deg = abs(ar_deg)
            if abs(d_ego) > max_abs_d:
                max_abs_d = abs(d_ego)
            if cur_cs:
                cs_frames += 1

            # Check OBB collisions & passed traffic
            hit_ob = None
            for ob in traffic.obstacles:
                s_ob = ob.s0 + ob.speed_mps * (t_sim + DT_PHYS)
                if s_ego - s_ob > 4.0 and ob.obs_id not in passed_ids and s_ob >= 0.0:
                    passed_ids.add(ob.obs_id)
                if abs(s_ob - s_ego) < 9.0:
                    rx, ry, ryaw, _, _, nx, ny = sample_route_at_s(rt, s_ob)
                    ox = rx + nx * ob.d_lat
                    oy = ry + ny * ob.d_lat
                    hit, clr = obb_overlap_and_clearance(
                        st.x, st.y, st.yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                        ox, oy, ryaw, ob.length_m, ob.width_m,
                        margin=COLLISION_MARGIN_M,
                    )
                    if clr < min_clr:
                        min_clr = clr
                    if hit:
                        hit_ob = ob
                        break

            # Evaluate survival / instant-death verdicts
            if hit_ob is not None:
                status = "COLLISION"
                death_reason = f"Hit {hit_ob.kind} #{hit_ob.obs_id} @ {v_kmh:.0f}km/h"
                death_frame = fi
            elif abs(d_ego) > CORRIDOR_HALF_W:
                status = "CORRIDOR_EXIT"
                death_reason = f"Off-road |d|={abs(d_ego):.2f}m @ {v_kmh:.0f}km/h"
                death_frame = fi
            elif abs(beta_deg) > SPINOUT_BETA_DEG or hdg_err_deg > SPINOUT_HDG_DEG:
                status = "SPINOUT"
                death_reason = f"Spinout beta={beta_deg:+.1f}d hdg={hdg_err_deg:.0f}d"
                death_frame = fi
            elif s_ego >= rt.length_m - 6.0:
                status = "ARRIVED"
                death_reason = "Completed"
                death_frame = fi

        # Record frame if requested
        if record_stride > 0 and (fi % record_stride == 0 or (death_frame == fi)):
            brk_g = max(0.0, -st.ax_body / G_ACCEL)
            skid_r = clamp(max((abs(ar_deg) - 4.0) / 8.0, (brk_g - 0.50) / 0.35), 0.0, 1.0)
            skid_f = clamp(max((abs(af_deg) - 6.0) / 8.0, (brk_g - 0.55) / 0.35), 0.0, 1.0)
            frames.append(
                FrameRecord(
                    t=t_sim + DT_PHYS,
                    x=st.x,
                    y=st.y,
                    yaw=st.yaw,
                    vx=st.vx,
                    vy=st.vy,
                    r=st.r,
                    s=s_ego,
                    d_lat=d_ego,
                    road_yaw=road_yaw,
                    delta=st.delta,
                    steer_cmd=exec_steer,
                    thr_cmd=exec_thr,
                    brk_cmd=exec_brk,
                    ax_g=st.ax_body / G_ACCEL,
                    ay_g=st.ay_body / G_ACCEL,
                    alpha_f_deg=af_deg,
                    alpha_r_deg=ar_deg,
                    beta_deg=beta_deg,
                    d_vis=obs_now.d_vis,
                    d_target=cur_d_target,
                    counter_steer=cur_cs if is_alive else False,
                    status="ALIVE" if status == "RUNNING" else status,
                    skid_intensity_r=skid_r,
                    skid_intensity_f=skid_f,
                )
            )

        if status != "RUNNING":
            if status == "ARRIVED" or (fi - death_frame) >= post_death_frames:
                break

    if status == "RUNNING":
        status = "TIMEOUT"
        death_reason = f"Timeout at s={s_ego:.0f}/{rt.length_m:.0f}m"

    elapsed = (death_frame + 1) * DT_PHYS if death_frame >= 0 else max_frames * DT_PHYS
    avg_kmh = sum_kmh / max(1, n_alive_frames)
    cs_pct = 100.0 * cs_frames / max(1, n_alive_frames)
    prog = clamp(100.0 * s_ego / max(1.0, rt.length_m - 6.0), 0.0, 100.0)

    return SimResult(
        route_id=rt.route_id,
        label=rt.label,
        archetype=rt.archetype,
        controller=controller_name,
        survived=(status == "ARRIVED"),
        status=status,
        death_reason=death_reason,
        elapsed_s=elapsed,
        progress_pct=prog,
        avg_kmh=avg_kmh,
        min_kmh=min_kmh if min_kmh < 900 else 0.0,
        max_kmh=max_kmh,
        peak_lat_g=peak_lat_g,
        peak_slip_deg=peak_slip_deg,
        peak_alpha_r_deg=peak_alpha_r_deg,
        counter_steer_pct=cs_pct,
        max_abs_d_m=max_abs_d,
        min_clearance_m=min_clr if min_clr < 90 else 9.9,
        n_dodged=len(passed_ids),
        frames=frames,
    )


def _worker_sim(args: Tuple[HighwayRoute, RouteTraffic, str, int]) -> SimResult:
    rt, tr, ctrl_name, stride = args
    return simulate_route(rt, tr, ctrl_name, record_stride=stride, post_death_frames=0)


def run_100_benchmark(
    routes: List[HighwayRoute],
    traffics: List[RouteTraffic],
    controller_name: str,
    record_stride: int = 8,
) -> List[SimResult]:
    tasks = [(routes[i], traffics[i], controller_name, record_stride) for i in range(len(routes))]
    with concurrent.futures.ProcessPoolExecutor() as ex:
        results = list(ex.map(_worker_sim, tasks))
    return results


# ---------------------------------------------------------------------------
# H.264 MP4 Compression Helper (macOS avconvert / OpenCV avc1)
# ---------------------------------------------------------------------------
def compress_h264_mp4(path: Path) -> None:
    avc = shutil.which("avconvert")
    if not avc or not path.exists():
        return
    tmp_m4v = path.with_suffix(".tmp_h264.m4v")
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
# Visual Proof 1 — High-Res 10x10 100-Route Summary Grid PNG
# ---------------------------------------------------------------------------
def render_100grid_png(
    routes: List[HighwayRoute],
    traffics: List[RouteTraffic],
    res_a: List[SimResult],
    res_b: List[SimResult],
    out_path: Path,
) -> None:
    cols, rows = 10, 10
    cell_w, cell_h = 220, 176
    hdr_h = 104
    pad = 8
    W = cols * cell_w + (cols + 1) * pad
    H = hdr_h + rows * cell_h + (rows + 1) * pad
    img = np.full((H, W, 3), (16, 19, 24), dtype=np.uint8)

    # Header summary stats
    a_ok = sum(1 for r in res_a if r.survived)
    a_col = sum(1 for r in res_a if r.status == "COLLISION")
    a_spin = sum(1 for r in res_a if r.status == "SPINOUT")
    a_out = sum(1 for r in res_a if r.status == "CORRIDOR_EXIT")
    b_ok = sum(1 for r in res_b if r.survived)
    b_avg_kmh = float(np.mean([r.avg_kmh for r in res_b]))
    b_pk_kmh = float(np.max([r.max_kmh for r in res_b]))
    b_pk_g = float(np.max([r.peak_lat_g for r in res_b]))
    b_pk_slip = float(np.max([r.peak_slip_deg for r in res_b]))
    b_cs_pct = float(np.mean([r.counter_steer_pct for r in res_b]))
    b_dodged = sum(r.n_dodged for r in res_b)

    cv2.putText(
        img,
        "1.5-TON HIGH-SPEED (60-80 km/h) PACEJKA INERTIA & COUNTER-STEER — 100-ROUTE TRAFFIC BENCHMARK",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (235, 242, 250),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"Physics: m=1500kg, Iz=2950kg*m2, Pacejka mu=0.82, Kamm Circle, tau_str=0.22s, 15Hz ZOH, 133.3ms FIFO, 1.0s Visibility | 5-Lane 20m Corridor",
        (24, 61),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (165, 185, 205),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"CTRL A (Naive, No Counter-Steer): {a_ok:3d}/100 Alive (Spin:{a_spin} Col:{a_col} Exit:{a_out})",
        (24, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (95, 115, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"CTRL B (1.5t Counter-Steer S0): {b_ok:3d}/100 Alive | Avg:{b_avg_kmh:.1f} Pk:{b_pk_kmh:.1f} km/h | PkG:{b_pk_g:.2f}G | PkSlip:{b_pk_slip:.1f}d | CS:{b_cs_pct:.1f}% | Dodged:{b_dodged}",
        (760, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (85, 248, 135),
        2,
        cv2.LINE_AA,
    )

    for idx in range(100):
        r_i, c_i = divmod(idx, cols)
        x0 = pad + c_i * (cell_w + pad)
        y0 = hdr_h + pad + r_i * (cell_h + pad)
        cell = np.full((cell_h, cell_w, 3), (24, 28, 35), dtype=np.uint8)

        rt = routes[idx]
        ra = res_a[idx]
        rb = res_b[idx]

        # Fit route bounding box into cell interior
        all_pts = np.vstack([rt.left_edge[::8], rt.right_edge[::8]])
        min_xy = all_pts.min(axis=0)
        max_xy = all_pts.max(axis=0)
        span = np.maximum(max_xy - min_xy, 1.0)
        m_top, m_bot, m_side = 22, 22, 12
        scale = min((cell_w - 2 * m_side) / span[0], (cell_h - m_top - m_bot) / span[1])
        ox = m_side + 0.5 * ((cell_w - 2 * m_side) - span[0] * scale)
        oy = m_top + 0.5 * ((cell_h - m_top - m_bot) - span[1] * scale)

        def xf(wx: float, wy: float) -> Tuple[int, int]:
            px = int(round(ox + (wx - min_xy[0]) * scale))
            py = int(round(cell_h - m_bot - (wy - min_xy[1]) * scale))
            return px, py

        # Road corridor polygon
        left_p = [xf(p[0], p[1]) for p in rt.left_edge[::10]]
        right_p = [xf(p[0], p[1]) for p in rt.right_edge[::10]][::-1]
        poly = np.array(left_p + right_p, dtype=np.int32)
        cv2.fillPoly(cell, [poly], (44, 49, 58), lineType=cv2.LINE_AA)
        ctr_p = np.array([xf(p[0], p[1]) for p in rt.pts[::10]], dtype=np.int32)
        cv2.polylines(cell, [ctr_p], False, (72, 82, 96), 1, cv2.LINE_AA)

        # Static obstacle dots (orange)
        for ob in traffics[idx].obstacles:
            if ob.speed_mps == 0.0:
                rx, ry, _, _, _, nx, ny = sample_route_at_s(rt, ob.s0)
                px, py = xf(rx + nx * ob.d_lat, ry + ny * ob.d_lat)
                cv2.circle(cell, (px, py), 2, (40, 155, 255), -1)

        # Controller A trace (red/amber)
        if len(ra.frames) > 1:
            a_pts = np.array([xf(f.x, f.y) for f in ra.frames], dtype=np.int32)
            a_col = (140, 175, 200) if ra.survived else (75, 95, 245)
            cv2.polylines(cell, [a_pts], False, a_col, 1, cv2.LINE_AA)
            if not ra.survived:
                ex, ey = a_pts[-1]
                cv2.drawMarker(cell, (int(ex), int(ey)), (65, 85, 255), cv2.MARKER_TILTED_CROSS, 7, 2, cv2.LINE_AA)

        # Controller B trace (bright green)
        if len(rb.frames) > 1:
            b_pts = np.array([xf(f.x, f.y) for f in rb.frames], dtype=np.int32)
            b_col = (85, 248, 125) if rb.survived else (55, 65, 255)
            cv2.polylines(cell, [b_pts], False, b_col, 2, cv2.LINE_AA)

        # Labels
        b_tag = "OK" if rb.survived else rb.status[:4]
        b_tcol = (85, 248, 125) if rb.survived else (65, 75, 255)
        cv2.putText(cell, f"{rt.label} {rt.archetype[:7]}", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 225, 238), 1, cv2.LINE_AA)
        cv2.putText(cell, b_tag, (cell_w - 30, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, b_tcol, 1, cv2.LINE_AA)

        a_short = "A:OK" if ra.survived else ("A:SPIN" if ra.status == "SPINOUT" else ("A:HIT" if ra.status == "COLLISION" else "A:OUT"))
        a_tcol = (150, 185, 205) if ra.survived else (90, 110, 255)
        cv2.putText(
            cell,
            f"B:{rb.avg_kmh:4.0f}k {rb.peak_slip_deg:3.1f}d {rb.n_dodged:2d}c",
            (6, cell_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (170, 225, 188),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(cell, a_short, (cell_w - 48, cell_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, a_tcol, 1, cv2.LINE_AA)

        border = (48, 88, 58) if rb.survived else (55, 55, 185)
        cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), border, 1)
        img[y0 : y0 + cell_h, x0 : x0 + cell_w] = cell

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


# ---------------------------------------------------------------------------
# Visual Proof 2 — Split-Screen High-Speed 1.5-Ton Inertia Proof MP4 (1280x720)
# ---------------------------------------------------------------------------
def _draw_rotated_car(
    img: np.ndarray,
    cx: float,
    cy: float,
    ang_screen: float,
    length_px: float,
    width_px: float,
    body_bgr: Tuple[int, int, int],
    outline_bgr: Tuple[int, int, int],
    is_ego: bool = False,
    delta_rad: float = 0.0,
    brake_on: bool = False,
    counter_steer: bool = False,
) -> None:
    """Draw realistic top-down car with steerable front wheels, windshield & brake lights."""
    hl = 0.5 * length_px
    hw = 0.5 * width_px
    ca, sa = math.cos(ang_screen), math.sin(ang_screen)

    def to_pt(lx: float, ly: float) -> Tuple[int, int]:
        return (int(round(cx + lx * ca - ly * sa)), int(round(cy + lx * sa + ly * ca)))

    # 4 wheels (front wheels visibly turn with delta_rad!)
    wl = length_px * 0.20
    ww = width_px * 0.16
    wheel_pos = [
        (hl * 0.62, -hw * 0.94, delta_rad if is_ego else 0.0),
        (hl * 0.62, +hw * 0.94, delta_rad if is_ego else 0.0),
        (-hl * 0.60, -hw * 0.94, 0.0),
        (-hl * 0.60, +hw * 0.94, 0.0),
    ]
    for wx_l, wy_l, w_ang in wheel_pos:
        wcx, wcy = cx + wx_l * ca - wy_l * sa, cy + wx_l * sa + wy_l * ca
        wa = ang_screen - w_ang  # screen y is down so CCW world delta -> -delta in screen
        wc, ws = math.cos(wa), math.sin(wa)
        wpts = np.array([
            (int(round(wcx + dx * wc - dy * ws)), int(round(wcy + dx * ws + dy * wc)))
            for dx, dy in ((wl / 2, -ww / 2), (wl / 2, ww / 2), (-wl / 2, ww / 2), (-wl / 2, -ww / 2))
        ], dtype=np.int32)
        wcol = (35, 190, 255) if (is_ego and counter_steer and wx_l > 0) else (22, 24, 28)
        cv2.fillConvexPoly(img, wpts, wcol, lineType=cv2.LINE_AA)

    # Car chassis polygon
    body_pts = np.array([
        to_pt(hl, -hw * 0.88),
        to_pt(hl * 0.85, -hw),
        to_pt(-hl * 0.88, -hw),
        to_pt(-hl, -hw * 0.82),
        to_pt(-hl, +hw * 0.82),
        to_pt(-hl * 0.88, +hw),
        to_pt(hl * 0.85, +hw),
        to_pt(hl, +hw * 0.88),
    ], dtype=np.int32)
    cv2.fillConvexPoly(img, body_pts, body_bgr, lineType=cv2.LINE_AA)
    cv2.polylines(img, [body_pts], True, outline_bgr, 2 if is_ego else 1, cv2.LINE_AA)

    # Windshield & cabin roof
    wind_pts = np.array([
        to_pt(hl * 0.44, -hw * 0.72),
        to_pt(hl * 0.08, -hw * 0.76),
        to_pt(hl * 0.08, +hw * 0.76),
        to_pt(hl * 0.44, +hw * 0.72),
    ], dtype=np.int32)
    cv2.fillConvexPoly(img, wind_pts, (38, 48, 60), lineType=cv2.LINE_AA)

    # Headlights
    cv2.circle(img, to_pt(hl * 0.94, -hw * 0.62), 2, (235, 250, 255), -1, cv2.LINE_AA)
    cv2.circle(img, to_pt(hl * 0.94, +hw * 0.62), 2, (235, 250, 255), -1, cv2.LINE_AA)

    # Taillights / brake lights
    tcol = (40, 50, 255) if brake_on else (35, 35, 130)
    tr = 3 if brake_on else 2
    cv2.circle(img, to_pt(-hl * 0.94, -hw * 0.62), tr, tcol, -1, cv2.LINE_AA)
    cv2.circle(img, to_pt(-hl * 0.94, +hw * 0.62), tr, tcol, -1, cv2.LINE_AA)


def _draw_kamm_circle_widget(
    pane: np.ndarray,
    cx: int,
    cy: int,
    rad: int,
    g_trail: List[Tuple[float, float]],
    ax_g: float,
    ay_g: float,
) -> None:
    """Draw live Kamm Friction Circle (0.82 G limit) with trailing G-force dot."""
    # Semi-transparent dark backing card
    x0, y0, x1, y1 = cx - rad - 16, cy - rad - 22, cx + rad + 16, cy + rad + 22
    overlay = pane.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (14, 18, 24), -1)
    cv2.addWeighted(overlay, 0.78, pane, 0.22, 0, pane)
    cv2.rectangle(pane, (x0, y0), (x1, y1), (65, 78, 96), 1)

    # Outer 0.82 G friction circle + inner 0.41 G ring
    cv2.circle(pane, (cx, cy), rad, (70, 80, 225), 2, cv2.LINE_AA)
    cv2.circle(pane, (cx, cy), rad // 2, (58, 68, 82), 1, cv2.LINE_AA)
    cv2.line(pane, (cx - rad - 4, cy), (cx + rad + 4, cy), (55, 65, 78), 1)
    cv2.line(pane, (cx, cy - rad - 4), (cx, cy + rad + 4), (55, 65, 78), 1)

    cv2.putText(pane, "KAMM 0.82G", (cx - 38, cy - rad - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 210, 228), 1, cv2.LINE_AA)

    scale = rad / TIRE_MU  # 0.82 G maps to radius `rad`
    # Trail
    n_tr = len(g_trail)
    for idx, (tg_lat, tg_lon) in enumerate(g_trail):
        # Right lateral = +x, accel = up (-y)
        px = int(round(cx - tg_lat * scale))
        py = int(round(cy - tg_lon * scale))
        frac = (idx + 1) / max(1, n_tr)
        col = (int(50 + 180 * frac), int(180 * frac), int(255 * (1.0 - 0.5 * frac)))
        cv2.circle(pane, (px, py), 2, col, -1, cv2.LINE_AA)

    # Current dot
    g_mag = math.hypot(ay_g, ax_g)
    g_cl = min(g_mag, TIRE_MU * 1.15)
    ratio = (g_cl / g_mag) if g_mag > 1e-4 else 1.0
    dx_p = int(round(cx - (ay_g * ratio) * scale))
    dy_p = int(round(cy - (ax_g * ratio) * scale))
    dot_col = (50, 95, 255) if g_mag > 0.72 else ((40, 210, 255) if g_mag > 0.45 else (85, 248, 130))
    cv2.line(pane, (cx, cy), (dx_p, dy_p), dot_col, 2, cv2.LINE_AA)
    cv2.circle(pane, (dx_p, dy_p), 5, dot_col, -1, cv2.LINE_AA)
    cv2.circle(pane, (dx_p, dy_p), 5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(
        pane,
        f"Lat:{ay_g:+.2f}G  Tot:{g_mag:.2f}G",
        (cx - 50, cy + rad + 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (215, 228, 240),
        1,
        cv2.LINE_AA,
    )


def _draw_steering_wheel_widget(
    pane: np.ndarray,
    cx: int,
    cy: int,
    rad: int,
    delta_rad: float,
    counter_steer: bool,
) -> None:
    """Draw rotating steering wheel gauge that lights orange/yellow on COUNTER-STEER."""
    x0, y0, x1, y1 = cx - rad - 16, cy - rad - 22, cx + rad + 16, cy + rad + 22
    overlay = pane.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (14, 18, 24), -1)
    cv2.addWeighted(overlay, 0.78, pane, 0.22, 0, pane)
    border_c = (40, 195, 255) if counter_steer else (65, 78, 96)
    cv2.rectangle(pane, (x0, y0), (x1, y1), border_c, 2 if counter_steer else 1)

    # Steering wheel angle (14:1 steering ratio -> realistic rotation!)
    wheel_ang = -delta_rad * 14.0  # Left steer (+delta) rotates CCW (-angle in screen)
    rim_col = (40, 200, 255) if counter_steer else (185, 200, 215)
    cv2.circle(pane, (cx, cy), rad, rim_col, 3, cv2.LINE_AA)
    cv2.circle(pane, (cx, cy), 6, rim_col, -1, cv2.LINE_AA)

    # Top center marker + 3 spokes
    for base_ang in (-math.pi / 2.0, 0.22, math.pi - 0.22):
        a = base_ang + wheel_ang
        px = int(round(cx + (rad - 2) * math.cos(a)))
        py = int(round(cy + (rad - 2) * math.sin(a)))
        cv2.line(pane, (cx, cy), (px, py), rim_col, 2, cv2.LINE_AA)
    # Bright top-dead-center stripe
    a_top = -math.pi / 2.0 + wheel_ang
    tx = int(round(cx + rad * math.cos(a_top)))
    ty = int(round(cy + rad * math.sin(a_top)))
    cv2.circle(pane, (tx, ty), 4, (45, 95, 255) if counter_steer else (85, 245, 130), -1, cv2.LINE_AA)

    title = "COUNTER-STEER!" if counter_steer else "STEER WHEEL"
    tcol = (45, 205, 255) if counter_steer else (195, 210, 228)
    cv2.putText(pane, title, (cx - (48 if counter_steer else 38), cy - rad - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, tcol, 1, cv2.LINE_AA)
    cv2.putText(
        pane,
        f"Whl:{math.degrees(delta_rad):+5.1f} deg",
        (cx - 38, cy + rad + 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        tcol,
        1,
        cv2.LINE_AA,
    )


def _render_single_pane(
    pane_w: int,
    pane_h: int,
    rt: HighwayRoute,
    traffic: RouteTraffic,
    fr: FrameRecord,
    skid_segments: List[Tuple[float, float, float, float, float]],
    g_trail: List[Tuple[float, float]],
    title: str,
    accent_bgr: Tuple[int, int, int],
    route_tag: str,
) -> np.ndarray:
    """
    Render road-tangent-up ego-tracking view so 1.5-ton nose yaw, velocity vector
    sideslip (beta), twin rear tire skid marks, and 1.0s visibility bubble pop clearly!
    """
    pane = np.full((pane_h, pane_w, 3), (22, 27, 33), dtype=np.uint8)

    # World-to-screen transform: ego positioned at (pane_w/2, pane_h * 0.70), road tangent points UP
    px_per_m = 13.5  # 20 m road spans 270 px; visible forward ~36 m
    ego_sx = pane_w * 0.50
    ego_sy = pane_h * 0.72
    cam_yaw = fr.road_yaw
    c_cam = math.cos(cam_yaw)
    s_cam = math.sin(cam_yaw)

    def w2s(wx: float, wy: float) -> Tuple[int, int]:
        dx = wx - fr.x
        dy = wy - fr.y
        # Forward along road tangent -> UP (-screen_y); Left of road -> LEFT (-screen_x)
        fwd = dx * c_cam + dy * s_cam
        left = -dx * s_cam + dy * c_cam
        sx = ego_sx - left * px_per_m
        sy = ego_sy - fwd * px_per_m
        return int(round(sx)), int(round(sy))

    # 1. Draw visible road segment (s_ego - 22 m to s_ego + 52 m)
    s_lo = max(0.0, fr.s - 22.0)
    s_hi = min(rt.length_m, fr.s + 52.0)
    ds_draw = 2.0
    s_vals = np.arange(s_lo, s_hi + 0.1, ds_draw)
    left_pts = []
    right_pts = []
    lane_lines: List[List[Tuple[int, int]]] = [[] for _ in range(4)]
    lane_div_d = (-5.7, -1.9, 1.9, 5.7)

    for sv in s_vals:
        rx, ry, _, _, _, nx, ny = sample_route_at_s(rt, float(sv))
        left_pts.append(w2s(rx + nx * CORRIDOR_HALF_W, ry + ny * CORRIDOR_HALF_W))
        right_pts.append(w2s(rx - nx * CORRIDOR_HALF_W, ry - ny * CORRIDOR_HALF_W))
        for li, ld in enumerate(lane_div_d):
            lane_lines[li].append(w2s(rx + nx * ld, ry + ny * ld))

    if len(left_pts) >= 2:
        road_poly = np.array(left_pts + right_pts[::-1], dtype=np.int32)
        cv2.fillPoly(pane, [road_poly], (48, 52, 58), lineType=cv2.LINE_AA)

        # Dashed lane markings
        for lpts in lane_lines:
            for k in range(0, len(lpts) - 1, 2):
                cv2.line(pane, lpts[k], lpts[k + 1], (98, 106, 118), 1, cv2.LINE_AA)

        # +/-10.0 m instant-death red/white guardrails
        lp_arr = np.array(left_pts, dtype=np.int32)
        rp_arr = np.array(right_pts, dtype=np.int32)
        cv2.polylines(pane, [lp_arr], False, (65, 80, 235), 3, cv2.LINE_AA)
        cv2.polylines(pane, [rp_arr], False, (65, 80, 235), 3, cv2.LINE_AA)

    # 2. Glowing 1.0-second visibility bubble ([-4.0 m, d_vis] ahead of ego front bumper)
    vis_s_lo = max(0.0, fr.s - 0.5 * EGO_LENGTH_M - REAR_VIS_M)
    vis_s_hi = min(rt.length_m, fr.s + 0.5 * EGO_LENGTH_M + fr.d_vis)
    v_svals = np.linspace(vis_s_lo, vis_s_hi, 16)
    v_left, v_right = [], []
    for sv in v_svals:
        rx, ry, _, _, _, nx, ny = sample_route_at_s(rt, float(sv))
        v_left.append(w2s(rx + nx * (CORRIDOR_HALF_W - 0.15), ry + ny * (CORRIDOR_HALF_W - 0.15)))
        v_right.append(w2s(rx - nx * (CORRIDOR_HALF_W - 0.15), ry - ny * (CORRIDOR_HALF_W - 0.15)))
    if len(v_left) >= 2:
        vis_poly = np.array(v_left + v_right[::-1], dtype=np.int32)
        ov = pane.copy()
        cv2.fillPoly(ov, [vis_poly], (72, 108, 95), lineType=cv2.LINE_AA)
        cv2.addWeighted(ov, 0.22, pane, 0.78, 0, pane)
        # Bright front horizon bar at d_vis!
        cv2.line(pane, v_left[-1], v_right[-1], (90, 245, 220), 2, cv2.LINE_AA)
        mid_fx = (v_left[-1][0] + v_right[-1][0]) // 2
        mid_fy = (v_left[-1][1] + v_right[-1][1]) // 2
        cv2.putText(
            pane,
            f"1.0s VIS HORIZON ({fr.d_vis:.1f}m)",
            (mid_fx - 78, mid_fy - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (110, 250, 230),
            1,
            cv2.LINE_AA,
        )

    # 3. Planned target lane line (inside visible bubble for Controller B)
    if fr.status == "ALIVE":
        tgt_pts = []
        for ds_t in np.linspace(0.0, fr.d_vis, 10):
            rx, ry, _, _, _, nx, ny = sample_route_at_s(rt, fr.s + float(ds_t))
            tgt_pts.append(w2s(rx + nx * fr.d_target, ry + ny * fr.d_target))
        if len(tgt_pts) >= 2:
            cv2.polylines(pane, [np.array(tgt_pts, dtype=np.int32)], False, (90, 225, 130), 1, cv2.LINE_AA)

    # 4. Persistent dark-gray/black tire skid marks!
    for (x1, y1, x2, y2, inten) in skid_segments:
        p1 = w2s(x1, y1)
        p2 = w2s(x2, y2)
        if (-30 <= p1[0] <= pane_w + 30 and -30 <= p1[1] <= pane_h + 30) or (
            -30 <= p2[0] <= pane_w + 30 and -30 <= p2[1] <= pane_h + 30
        ):
            shade = int(clamp(50 - 44 * inten, 6, 48))
            thick = 3 if inten > 0.55 else 2
            cv2.line(pane, p1, p2, (shade, shade, shade + 2), thick, cv2.LINE_AA)

    # 5. Traffic vehicles & static hazards (fogged outside 1.0s bubble, vivid inside!)
    ego_front_s = fr.s + 0.5 * EGO_LENGTH_M
    ego_rear_s = fr.s - 0.5 * EGO_LENGTH_M
    for ob in traffic.obstacles:
        s_ob = ob.s0 + ob.speed_mps * fr.t
        if s_ob < fr.s - 22.0 or s_ob > fr.s + 52.0 or s_ob < 0.0 or s_ob > rt.length_m:
            continue
        rx, ry, ryaw, _, _, nx, ny = sample_route_at_s(rt, s_ob)
        ox = rx + nx * ob.d_lat
        oy = ry + ny * ob.d_lat
        sx, sy = w2s(ox, oy)
        if not (-40 <= sx <= pane_w + 40 and -40 <= sy <= pane_h + 40):
            continue

        in_vis = ((s_ob - 0.5 * ob.length_m) - ego_front_s <= fr.d_vis) and ((s_ob + 0.5 * ob.length_m) - ego_rear_s >= -REAR_VIS_M)
        # Car screen orientation: road tangent points UP (-pi/2)
        ang_scr = -math.pi / 2.0 - wrap_angle(ryaw - cam_yaw)
        if in_vis:
            bcol = ob.color_bgr
            ocol = (40, 200, 255) if ob.speed_mps == 0.0 else (235, 240, 245)
        else:
            bcol = (int(ob.color_bgr[0] * 0.35), int(ob.color_bgr[1] * 0.35), int(ob.color_bgr[2] * 0.35))
            ocol = (65, 72, 82)

        _draw_rotated_car(
            pane,
            float(sx),
            float(sy),
            ang_scr,
            ob.length_m * px_per_m,
            ob.width_m * px_per_m,
            bcol,
            ocol,
            is_ego=False,
        )
        if in_vis:
            lbl = "STOP!" if ob.speed_mps == 0.0 else f"{ob.speed_mps * MPS_TO_KMH:.0f}"
            lcol = (60, 185, 255) if ob.speed_mps == 0.0 else (215, 230, 240)
            cv2.putText(pane, lbl, (sx - 15, sy - int(ob.length_m * px_per_m * 0.55) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, lcol, 1, cv2.LINE_AA)

    # 6. Draw 1,500 kg Ego Vehicle + Heading Nose Arrow (white) vs Velocity Vector Arrow (cyan)!
    ego_ang_scr = -math.pi / 2.0 - wrap_angle(fr.yaw - cam_yaw)
    ego_body_col = accent_bgr if fr.status in ("ALIVE", "ARRIVED") else (55, 65, 235)
    _draw_rotated_car(
        pane,
        ego_sx,
        ego_sy,
        ego_ang_scr,
        EGO_LENGTH_M * px_per_m,
        EGO_WIDTH_M * px_per_m,
        ego_body_col,
        (255, 255, 255),
        is_ego=True,
        delta_rad=fr.delta,
        brake_on=(fr.brk_cmd > 0.08),
        counter_steer=fr.counter_steer,
    )

    # Heading Nose Arrow (WHITE) vs Actual Velocity Vector Arrow (BRIGHT CYAN)
    vec_len = 56.0
    hx = int(round(ego_sx + vec_len * math.cos(ego_ang_scr)))
    hy = int(round(ego_sy + vec_len * math.sin(ego_ang_scr)))
    vel_ang_scr = ego_ang_scr - math.radians(fr.beta_deg)
    vx_tip = int(round(ego_sx + vec_len * math.cos(vel_ang_scr)))
    vy_tip = int(round(ego_sy + vec_len * math.sin(vel_ang_scr)))

    cv2.arrowedLine(pane, (int(ego_sx), int(ego_sy)), (hx, hy), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.22)
    cv2.arrowedLine(pane, (int(ego_sx), int(ego_sy)), (vx_tip, vy_tip), (255, 235, 40), 2, cv2.LINE_AA, tipLength=0.22)

    if abs(fr.beta_deg) >= 2.0:
        bcol = (55, 95, 255) if abs(fr.beta_deg) > 14.0 else (45, 210, 255)
        cv2.putText(
            pane,
            f"SLIP b={fr.beta_deg:+.1f} deg",
            (int(ego_sx) + 26, int(ego_sy) - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            bcol,
            2,
            cv2.LINE_AA,
        )

    # 7. Top HUD Banner
    ov = pane.copy()
    cv2.rectangle(ov, (0, 0), (pane_w, 64), (12, 15, 20), -1)
    cv2.addWeighted(ov, 0.84, pane, 0.16, 0, pane)
    cv2.line(pane, (0, 64), (pane_w, 64), accent_bgr, 2)

    cv2.putText(pane, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, accent_bgr, 2, cv2.LINE_AA)
    cv2.putText(pane, route_tag, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 205, 222), 1, cv2.LINE_AA)

    # Verdict Pill (top right)
    if fr.status == "ALIVE":
        v_txt, v_bg, v_fg = "ALIVE", (32, 105, 48), (110, 255, 145)
    elif fr.status == "ARRIVED":
        v_txt, v_bg, v_fg = "ARRIVED", (28, 120, 68), (120, 255, 165)
    elif fr.status == "SPINOUT":
        v_txt, v_bg, v_fg = "SPINOUT!", (35, 42, 185), (120, 145, 255)
    elif fr.status == "COLLISION":
        v_txt, v_bg, v_fg = "COLLISION!", (28, 32, 185), (110, 130, 255)
    else:
        v_txt, v_bg, v_fg = "OFF-ROAD!", (32, 52, 185), (115, 155, 255)

    cv2.rectangle(pane, (pane_w - 134, 12), (pane_w - 12, 48), v_bg, -1)
    cv2.rectangle(pane, (pane_w - 134, 12), (pane_w - 12, 48), v_fg, 2)
    cv2.putText(pane, v_txt, (pane_w - 122, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56, v_fg, 2, cv2.LINE_AA)

    # 8. Live Kamm Friction Circle (bottom-left) + Steering Wheel Gauge (bottom-right)
    _draw_kamm_circle_widget(pane, 76, pane_h - 86, 48, g_trail, fr.ax_g, fr.ay_g)
    _draw_steering_wheel_widget(pane, pane_w - 76, pane_h - 86, 44, fr.delta, fr.counter_steer)

    # 9. Center Bottom Digital Speedometer (km/h) + R2/L2 + Slip Legend
    spd_kmh = math.hypot(fr.vx, fr.vy) * MPS_TO_KMH
    cx_b = pane_w // 2
    ov2 = pane.copy()
    cv2.rectangle(ov2, (cx_b - 118, pane_h - 116), (cx_b + 118, pane_h - 10), (14, 18, 24), -1)
    cv2.addWeighted(ov2, 0.80, pane, 0.20, 0, pane)
    cv2.rectangle(pane, (cx_b - 118, pane_h - 116), (cx_b + 118, pane_h - 10), (65, 78, 96), 1)

    spd_col = (95, 250, 145) if 58.0 <= spd_kmh <= 82.0 else ((60, 195, 255) if spd_kmh >= 40.0 else (75, 95, 255))
    cv2.putText(pane, f"{spd_kmh:4.1f}", (cx_b - 78, pane_h - 68), cv2.FONT_HERSHEY_SIMPLEX, 1.25, spd_col, 3, cv2.LINE_AA)
    cv2.putText(pane, "km/h", (cx_b + 24, pane_h - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 205, 222), 1, cv2.LINE_AA)

    # Speed target band bar (0–90 km/h with 60–80 km/h highlighted)
    bx0, by0, bw, bh = cx_b - 102, pane_h - 54, 204, 10
    cv2.rectangle(pane, (bx0, by0), (bx0 + bw, by0 + bh), (38, 44, 52), -1)
    # 60–80 km/h target zone ticks
    t60 = bx0 + int(bw * 60.0 / 90.0)
    t80 = bx0 + int(bw * 80.0 / 90.0)
    cv2.rectangle(pane, (t60, by0 - 2), (t80, by0 + bh + 2), (55, 115, 75), 1)
    fill_w = int(bw * clamp(spd_kmh / 90.0, 0.0, 1.0))
    cv2.rectangle(pane, (bx0, by0), (bx0 + fill_w, by0 + bh), spd_col, -1)

    # R2 / L2 throttle & brake mini-bars + Arrow legend
    cv2.putText(pane, "R2", (cx_b - 102, pane_h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (110, 235, 140), 1, cv2.LINE_AA)
    cv2.rectangle(pane, (cx_b - 82, pane_h - 33), (cx_b - 10, pane_h - 23), (38, 44, 52), -1)
    cv2.rectangle(pane, (cx_b - 82, pane_h - 33), (cx_b - 82 + int(72 * fr.thr_cmd), pane_h - 23), (80, 235, 125), -1)

    cv2.putText(pane, "L2", (cx_b + 6, pane_h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (95, 115, 255), 1, cv2.LINE_AA)
    cv2.rectangle(pane, (cx_b + 26, pane_h - 33), (cx_b + 98, pane_h - 23), (38, 44, 52), -1)
    cv2.rectangle(pane, (cx_b + 26, pane_h - 33), (cx_b + 26 + int(72 * fr.brk_cmd), pane_h - 23), (65, 85, 255), -1)

    # Compact legend in upper-left under banner
    cv2.putText(pane, "White: Nose Heading | Cyan: Velocity Vector (beta)", (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 215, 232), 1, cv2.LINE_AA)
    cv2.putText(
        pane,
        f"Rear Slip:{fr.alpha_r_deg:+5.1f}d | YawRate:{math.degrees(fr.r):+5.1f}d/s",
        (12, 99),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (175, 195, 215),
        1,
        cv2.LINE_AA,
    )

    return pane


def _extract_skid_segments(frames: List[FrameRecord]) -> List[List[Tuple[float, float, float, float, float]]]:
    """
    Build cumulative world-coordinate twin rear (and heavy front) tire skid segments
    up to each frame index so black tire marks persist on the asphalt!
    """
    half_t = 0.5 * TRACK_WIDTH_M
    all_segs: List[Tuple[float, float, float, float, float]] = []
    per_frame_counts: List[int] = []
    prev_wheels: Optional[List[Tuple[float, float]]] = None

    for f in frames:
        cy, sy = math.cos(f.yaw), math.sin(f.yaw)
        # Rear left, rear right, front left, front right wheel contact patches
        wheels = [
            (f.x - B_CG_M * cy - half_t * sy, f.y - B_CG_M * sy + half_t * cy),
            (f.x - B_CG_M * cy + half_t * sy, f.y - B_CG_M * sy - half_t * cy),
            (f.x + A_CG_M * cy - half_t * sy, f.y + A_CG_M * sy + half_t * cy),
            (f.x + A_CG_M * cy + half_t * sy, f.y + A_CG_M * sy - half_t * cy),
        ]
        if prev_wheels is not None:
            if f.skid_intensity_r > 0.05:
                for wi in (0, 1):
                    all_segs.append((prev_wheels[wi][0], prev_wheels[wi][1], wheels[wi][0], wheels[wi][1], f.skid_intensity_r))
            if f.skid_intensity_f > 0.15:
                for wi in (2, 3):
                    all_segs.append((prev_wheels[wi][0], prev_wheels[wi][1], wheels[wi][0], wheels[wi][1], f.skid_intensity_f * 0.85))
        prev_wheels = wheels
        per_frame_counts.append(len(all_segs))

    # Return slice view per frame (keep up to last 450 segments for crisp performance)
    return [all_segs[max(0, c - 450) : c] for c in per_frame_counts]


def render_split_proof_mp4(
    routes: List[HighwayRoute],
    traffics: List[RouteTraffic],
    res_a: List[SimResult],
    res_b: List[SimResult],
    out_path: Path,
) -> List[int]:
    """
    Render 1280x720, 30 fps, H.264 avc1 split-screen video (~33–35 s) showcasing
    4 diverse high-speed routes where Naive (LEFT) visibly skids/spins out/crashes
    while 1.5-Ton Counter-Steer S0 (RIGHT) pulls crisp 60–80 km/h counter-steered dodges.
    """
    # Pick 4 dramatic routes: prioritize SPINOUT & COLLISION on A + high peak slip/G & dodges on B
    scored = []
    for i in range(len(routes)):
        ra, rb = res_a[i], res_b[i]
        if not rb.survived or ra.survived:
            continue
        # Ensure A actually survives at least ~3.5 s so viewer sees the build-up & fishtail!
        if ra.elapsed_s < 3.2:
            continue
        spin_bonus = 35.0 if ra.status == "SPINOUT" else (22.0 if ra.status == "COLLISION" else 10.0)
        score = spin_bonus + 4.0 * rb.peak_slip_deg + 15.0 * rb.peak_lat_g + 1.5 * rb.n_dodged + 0.4 * rb.counter_steer_pct
        scored.append((score, i, ra.status))
    scored.sort(reverse=True)

    # Mix archetypes & failure modes (at least 2 SPINOUT + 1 COLLISION if available)
    chosen: List[int] = []
    used_arch = set()
    for want_status in ("SPINOUT", "SPINOUT", "COLLISION", None):
        for _, idx, st_a in scored:
            if idx in chosen:
                continue
            if want_status is not None and st_a != want_status:
                continue
            if routes[idx].archetype in used_arch and len(scored) > 10:
                continue
            chosen.append(idx)
            used_arch.add(routes[idx].archetype)
            break
    # Fallback fill if < 4
    for _, idx, _ in scored:
        if len(chosen) >= 4:
            break
        if idx not in chosen:
            chosen.append(idx)
    if not chosen:
        chosen = [0, 1, 2, 3]

    W, H = 1280, 720
    pane_w, pane_h = 640, 720
    fps = 30
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    # ~8.4 s per route clip -> 4 clips = ~33.6 s (right inside 30–36 s!)
    clip_frames_per_route = int(8.4 * fps)

    for c_idx, r_id in enumerate(chosen):
        rt = routes[r_id]
        tr = traffics[r_id]
        # Re-simulate at 30 fps recording (record_stride=2 from 60 Hz) with post-death slide on A!
        ra_full = simulate_route(rt, tr, "naive", record_stride=2, post_death_frames=50)
        rb_full = simulate_route(rt, tr, "counter_steer_s0", record_stride=2, post_death_frames=0)

        skids_a = _extract_skid_segments(ra_full.frames)
        skids_b = _extract_skid_segments(rb_full.frames)

        # Pick start window so BOTH A's dramatic spinout/crash AND B's high-speed swerves are in clip!
        a_end_idx = len(ra_full.frames) - 1
        start_f = max(0, a_end_idx - int(4.6 * fps))
        # Ensure we show at least 2.5 s before A fails and 3.5+ s of B continuing past the hazard!
        if start_f + clip_frames_per_route > len(rb_full.frames):
            start_f = max(0, len(rb_full.frames) - clip_frames_per_route)

        route_tag = f"{rt.label} ({rt.archetype}, R>={rt.min_radius_m:.0f}m, {rt.length_m:.0f}m) | Clip {c_idx + 1}/{len(chosen)}"

        for k in range(clip_frames_per_route):
            fi = start_f + k
            idx_a = min(fi, len(ra_full.frames) - 1)
            idx_b = min(fi, len(rb_full.frames) - 1)

            fr_a = ra_full.frames[idx_a]
            fr_b = rb_full.frames[idx_b]

            tr_a = [(f.ay_g, f.ax_g) for f in ra_full.frames[max(0, idx_a - 24) : idx_a + 1]]
            tr_b = [(f.ay_g, f.ax_g) for f in rb_full.frames[max(0, idx_b - 24) : idx_b + 1]]

            left_pane = _render_single_pane(
                pane_w,
                pane_h,
                rt,
                tr,
                fr_a,
                skids_a[idx_a],
                tr_a,
                "CTRL A: NAIVE 1.5t (NO COUNTER-STEER)",
                (85, 110, 255),
                route_tag,
            )
            right_pane = _render_single_pane(
                pane_w,
                pane_h,
                rt,
                tr,
                fr_b,
                skids_b[idx_b],
                tr_b,
                "CTRL B: 1.5t COUNTER-STEER & SLIP S0",
                (85, 248, 135),
                route_tag,
            )

            # Stamp dramatic freeze banner on LEFT pane once A dies
            if idx_a == len(ra_full.frames) - 1 and not ra_full.survived:
                ov = left_pane.copy()
                cv2.rectangle(ov, (70, 310), (pane_w - 70, 398), (18, 20, 48), -1)
                cv2.addWeighted(ov, 0.84, left_pane, 0.16, 0, left_pane)
                cv2.rectangle(left_pane, (70, 310), (pane_w - 70, 398), (75, 95, 255), 2)
                cv2.putText(left_pane, f"NAIVE 1.5t {ra_full.status}!", (135, 348), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (95, 115, 255), 2, cv2.LINE_AA)
                cv2.putText(left_pane, ra_full.death_reason[:44], (102, 378), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 235), 1, cv2.LINE_AA)

            frame = np.hstack([left_pane, right_pane])
            cv2.line(frame, (pane_w, 0), (pane_w, H), (220, 230, 240), 2)
            writer.write(frame)

    writer.release()
    compress_h264_mp4(out_path)
    return chosen


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="1.5-Ton 60-80 km/h Pacejka Inertia & Counter-Steer Traffic Simulator")
    parser.add_argument("--no-video", action="store_true", help="Run 100-route benchmark only (skip MP4/PNG)")
    args = parser.parse_args()

    t0 = time.time()
    routes = generate_100_highway_routes(seed=20261220)
    traffics = [generate_highspeed_traffic(rt, seed_base=20261220) for rt in routes]
    gen_dt = time.time() - t0

    t1 = time.time()
    stride = 0 if args.no_video else 8
    res_a = run_100_benchmark(routes, traffics, "naive", record_stride=stride)
    res_b = run_100_benchmark(routes, traffics, "counter_steer_s0", record_stride=stride)
    sim_dt = time.time() - t1

    def summarize(name: str, res: List[SimResult]) -> None:
        ok = sum(1 for r in res if r.survived)
        spin = sum(1 for r in res if r.status == "SPINOUT")
        col = sum(1 for r in res if r.status == "COLLISION")
        ex = sum(1 for r in res if r.status == "CORRIDOR_EXIT")
        to = sum(1 for r in res if r.status == "TIMEOUT")
        avg_kmh = float(np.mean([r.avg_kmh for r in res]))
        min_kmh = float(np.min([r.min_kmh for r in res]))
        pk_kmh = float(np.max([r.max_kmh for r in res]))
        pk_g = float(np.max([r.peak_lat_g for r in res]))
        mean_pk_g = float(np.mean([r.peak_lat_g for r in res]))
        pk_slip = float(np.max([r.peak_slip_deg for r in res]))
        mean_pk_slip = float(np.mean([r.peak_slip_deg for r in res]))
        cs_pct = float(np.mean([r.counter_steer_pct for r in res]))
        min_clr = float(np.min([r.min_clearance_m for r in res]))
        dodged = sum(r.n_dodged for r in res)
        print(
            f"  {name:<34} | Alive:{ok:3d}/100 (Spin:{spin:2d} Col:{col:2d} Exit:{ex:2d} TO:{to:2d}) | "
            f"Spd Avg:{avg_kmh:4.1f} Min:{min_kmh:4.1f} Pk:{pk_kmh:4.1f} km/h | "
            f"LatG AvgPk:{mean_pk_g:.2f} Max:{pk_g:.2f}G | Slip AvgPk:{mean_pk_slip:4.1f} Max:{pk_slip:4.1f}d | "
            f"CS:{cs_pct:4.1f}% | MinClr:{min_clr:+.2f}m | Dodged:{dodged}"
        )

    tot_st = sum(t.n_static for t in traffics)
    tot_mv = sum(t.n_moving for t in traffics)
    print("=" * 188)
    print(
        f"PS5AIStudio 1.5-TON HIGH-SPEED (60-80 km/h) PACEJKA INERTIA & COUNTER-STEER 100-Route Benchmark "
        f"(Gen:{gen_dt:.2f}s, 200 Sims @ 240Hz-substep:{sim_dt:.2f}s)"
    )
    print(
        f"Vehicle: m={MASS_KG:.0f}kg Iz={I_Z:.0f}kg*m2 L={WHEELBASE_M:.2f}m (a={A_CG_M},b={B_CG_M},h={H_CG_M}) | "
        f"Pacejka mu={TIRE_MU} (B={PACEJKA_B},C={PACEJKA_C},E={PACEJKA_E}) + Kamm | "
        f"Lags: str={TAU_STEER_S}s thr={TAU_THR_S}s brk={TAU_BRK_S}s | 15Hz ZOH + 133.3ms FIFO"
    )
    print(
        f"Routes: 100 Highway/Arterial (R>=85m, 600-1100m, 20m/5-lane corridor) | "
        f"Traffic: {tot_st} Static (0 km/h) + {tot_mv} Moving (42-62 km/h) | Strict 1.0s Visibility"
    )
    print("-" * 188)
    summarize("Controller A (Naive 1.5t)", res_a)
    summarize("Controller B (Counter-Steer S0)", res_b)
    print("-" * 188)

    a_fails = [r for r in res_a if not r.survived]
    b_fails = [r for r in res_b if not r.survived]
    print(f"  Controller A Failures ({len(a_fails)}/100):", [(r.label, r.status, r.death_reason, f"@{r.elapsed_s:.1f}s") for r in a_fails[:10]])
    if b_fails:
        print(f"  Controller B Failures ({len(b_fails)}/100):", [(r.label, r.archetype, r.status, r.death_reason, f"@{r.elapsed_s:.1f}s", f"PkSlip:{r.peak_slip_deg:.1f}d") for r in b_fails[:20]])
    else:
        print("  Controller B Failures (0/100): 100/100 PERFECT SURVIVAL — ZERO COLLISIONS, ZERO SPINOUTS, ZERO EXITS!")

    if not args.no_video:
        t2 = time.time()
        p_mp4 = OUT_DIR / "sim_60_80kmh_1500kg_inertia.mp4"
        p_png = OUT_DIR / "sim_60_80kmh_1500kg_100grid.png"
        render_100grid_png(routes, traffics, res_a, res_b, p_png)
        chosen = render_split_proof_mp4(routes, traffics, res_a, res_b, p_mp4)
        ren_dt = time.time() - t2
        print(f"Rendered visual proof artifacts in {ren_dt:.2f}s (MP4 routes: {[routes[i].label for i in chosen]}):")
        print(f"  MP4 (Split 1.5t Inertia Proof) : {p_mp4} ({p_mp4.stat().st_size / (1024 * 1024):.2f} MB)")
        print(f"  PNG (10x10 100-Route Grid)     : {p_png} ({p_png.stat().st_size / 1024:.1f} KB)")
    print("=" * 188)
    return 0


if __name__ == "__main__":
    sys.exit(main())
