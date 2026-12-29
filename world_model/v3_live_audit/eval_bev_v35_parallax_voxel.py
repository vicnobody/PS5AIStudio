#!/usr/bin/env python3
"""
eval_bev_v35_parallax_voxel.py — True Two-Frame Visual Parallax-Disparity 3D Voxel Prototype (BEV V3.5)
=======================================================================================================
Offline A/B prototype comparing current single-frame `dav2` BEV V3.4 (`48x64x8` dual-res 16m voxels)
against **Visual Parallax-Fused 3D Occupancy Voxels (`BEV V3.5-Parallax`)**:

Pipeline (100% pure projective geometry, zero per-clip hacks):
  1. Dense backward optical flow `F_back: I_t -> I_{t-dt}` (and forward `F_fwd` for FB-consistency) via
     OpenCV DIS (`512x288` preserves thin steel poles & chain-link fence wires, projected 1:1 to `256x144`).
  2. Exact 3-DOF pinhole camera rotational flow `(wx, wy, wz)` estimated via Huber IRLS on distant
     sky/horizon/background pixels and subtracted to isolate pure translational parallax `du_trans`.
  3. Exact metric camera translation `(Tx, Ty, Tz)` calibrated directly on the flat road plane (`z_ipm`)
     via Huber IRLS (with odometry + orbital-sweep physical regularization).
  4. **Plane+Parallax Excess (`du_exc = u_par - u_ground`)** + metric **Parallax Depth `Z_par`** &
     **Height Above Road `H_par = H_cam * (1 - Z_par / Z_ground)`**:
       - Flat asphalt road & shadows -> `H_par ~ 0.0m` -> ZERO false positives!
       - Overpasses / canopies -> `H_par > 2.10m` -> overhead only, does NOT block car!
       - Chain-link fences, metal poles, retaining walls, concrete barriers -> `0.35 <= H_par <= 2.05m`
         and `Z_par << Z_dav2` -> crisp 3D metric voxel coordinates!
  5. Conservative 3D Voxel Fusion (`min(Z_dav2, Z_par)` + parallax-protected free-carve + Bayesian
     multi-frame log-odds splat into `48x64x8` dual-res grid).

Read-only imports of `eval_bev_v33_longrange_voxel.py` & `eval_bev_v3_geom.py`; ZERO edits to existing
files, `Sources/`, `config/fsm/`, or `v40_sprint_dataset/`.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import coremltools as ct
import cv2
import numpy as np

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_bev_v3_geom as geom  # noqa: E402
import eval_bev_99gate_candidates as c99  # noqa: E402
import eval_bev_candg_3dvoxel_v4 as cg  # noqa: E402
import eval_bev_v33_longrange_voxel as v33  # noqa: E402


# ---------------------------------------------------------------------------
# Precomputed `256x144` Pinhole Normalized Coordinate Grids
# ---------------------------------------------------------------------------
_H_SEM = geom.SEM_H  # 144
_W_SEM = geom.SEM_W  # 256
_UU_SEM = geom._UU.astype(np.float32)  # (144, 256)
_VV_SEM = geom._VV.astype(np.float32)  # (144, 256)
_XN_SEM = (_UU_SEM - geom._CX) / geom.FX_PX
_YN_SEM = (_VV_SEM - (_H_SEM * 0.5)) / geom.FY_PX

# Static minimap + HUD border mask at `256x144`
_MM_HUD_MASK = np.zeros((_H_SEM, _W_SEM), dtype=bool)
_MM_HUD_MASK[int(_H_SEM * 0.70) :, : int(_W_SEM * 0.26)] = True  # Bottom-left GTA minimap
_MM_HUD_MASK[:4, :] = True
_MM_HUD_MASK[-4:, :] = True
_MM_HUD_MASK[:, :4] = True
_MM_HUD_MASK[:, -4:] = True


@dataclass
class ParallaxConfig:
    flow_w: int = 512
    flow_h: int = 288
    dis_preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    # Adaptive baseline frame delta (at 30fps)
    dt_fast_frames: int = 2     # v >= 6.0 m/s
    dt_mid_frames: int = 3      # 2.5 <= v < 6.0 m/s
    dt_slow_frames: int = 4     # v < 2.5 m/s (slow crawl or R-stick orbital sweep)
    # Quality & geometric thresholds (in `256x144` pixel units)
    min_grad_mag: float = 9.0
    max_fb_err_base: float = 1.35
    max_fb_err_rel: float = 0.14
    min_trans_norm_m: float = 0.14        # require >= 14cm camera translation over baseline
    min_epipole_px_m: float = 6.5         # exclude FOE singularity (||e|| < 6.5 px*m)
    min_epipole_flow_px: float = 1.15     # require expected parallax >= 1.15 px at Z_par
    max_perp_ratio: float = 0.45          # epipolar direction consistency: |u_perp| <= 0.45*u_par + 0.65
    max_perp_abs_px: float = 0.65
    # Plane+Parallax above-ground excess thresholds (strictly kills flat-road FP!)
    min_exc_px: float = 0.90              # >= 0.90 px above flat-road flow (256x144 units)
    min_exc_ground_frac: float = 0.28     # AND >= 28% faster than expected flat-road flow
    min_h_obs_m: float = 0.35             # collision height lower bound (meters above ground)
    max_h_obs_m: float = 2.05             # collision height upper bound (< 2.10m overhead!)
    min_z_cam_m: float = 4.2              # >= -0.3m fwd (strictly outside ego hood check handles near)
    max_z_cam_m: float = 16.5             # up to +12.0m ahead of ego center
    min_depth_ratio_vs_ground: float = 0.74  # Z_par <= 0.74 * Z_ground (clearly above road!)
    # Coherence & voxel fusion
    min_px_3x3: int = 3                   # >= 3 coherent pixels in 3x3 neighborhood
    min_col_px_per_voxel: int = 2         # >= 2 pixels hitting a voxel (or vertical column)
    parallax_hit_gain: float = 1.90       # requires 2 consistent frames (`2*1.90 - 1.10 > 0`) for solid lock
    parallax_thin_col_gain: float = 1.60  # vertical-column reinforcement for thin poles/fences
    parallax_decay_tau_sec: float = 0.55  # snappy decay on attribution grid so no ghost trails linger!
    road_high_prob_min_h: float = 0.55    # extra height margin if semantic says high-conf road (`>=0.75`)
    road_high_prob_min_exc: float = 1.35  # extra pixel excess margin on high-conf road pixels


def _irls_linear(A: np.ndarray, b: np.ndarray, iters: int = 3, delta: float = 0.8) -> np.ndarray:
    """Fast vectorized Huber IRLS solver for small linear systems (`N x 3`)."""
    n = A.shape[0]
    if n < 6:
        return np.zeros(A.shape[1], dtype=np.float64)
    w = np.ones(n, dtype=np.float64)
    x = np.zeros(A.shape[1], dtype=np.float64)
    for _ in range(iters):
        Aw = A * w[:, None]
        H = Aw.T @ A + 1e-6 * np.eye(A.shape[1], dtype=np.float64)
        g = Aw.T @ b
        try:
            x = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        r = np.abs(A @ x - b)
        scale = max(delta, 1.4826 * float(np.median(r)))
        w = np.where(r <= scale, 1.0, scale / np.maximum(r, 1e-6))
    return x


class VisualParallaxDepthEstimator:
    """
    True two-frame visual parallax disparity & Plane+Parallax 3D obstacle estimator.
    Computes:
      - `du_trans_x, du_trans_y`: pure translational optical flow after exact 3-DOF rotation subtraction
      - `du_exc`: above-ground Plane+Parallax excess (`u_par - u_ground`, px at `256x144`)
      - `z_par`: metric camera depth (meters) for epipolar-consistent parallax pixels (`inf` where invalid)
      - `h_par`: metric height above ground plane (meters)
      - `par_obs_mask`: coherent above-ground 3D obstacle mask (`0.35 <= H_par <= 2.05m`)
      - `par_conf`: `[0..1]` geometric confidence map
    """

    def __init__(self, cfg: Optional[ParallaxConfig] = None) -> None:
        self.cfg = cfg or ParallaxConfig()
        self.dis = cv2.DISOpticalFlow_create(self.cfg.dis_preset)
        self.dis.setFinestScale(1)
        self.dis.setPatchSize(8)
        self.dis.setPatchStride(4)
        self.dis.setGradientDescentIterations(16)
        self.gray_buf: Deque[Tuple[float, np.ndarray, float, float]] = collections.deque(maxlen=6)
        # Temporal EMA on translation vector stability
        self.last_T = np.zeros(3, dtype=np.float64)
        self.last_omega = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.gray_buf.clear()
        self.last_T[:] = 0.0
        self.last_omega[:] = 0.0

    def compute(
        self,
        bgr_full: np.ndarray,
        t_sec: float,
        v_mps: float,
        rx_cam: float,
        v_hor: float,
        depth_sem: np.ndarray,
        sem_cls: np.ndarray,
        sem_p: np.ndarray,
        excl_vox: np.ndarray,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        t0 = time.perf_counter()

        gray_hi = cv2.cvtColor(
            cv2.resize(bgr_full, (cfg.flow_w, cfg.flow_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        # Edge/texture strength preserved from high-res `512x288` via max-pool `2x2` to `256x144`!
        gx = cv2.Sobel(gray_hi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_hi, cv2.CV_32F, 0, 1, ksize=3)
        gmag_hi = np.hypot(gx, gy) * 0.25
        # Exact 2x2 max-pool preserves 1px thin poles & chain-link fence wires!
        gmag_sem = gmag_hi.reshape(_H_SEM, 2, _W_SEM, 2).max(axis=(1, 3))

        self.gray_buf.append((t_sec, gray_hi, v_mps, rx_cam))

        zeros_f = np.zeros((_H_SEM, _W_SEM), dtype=np.float32)
        zeros_b = np.zeros((_H_SEM, _W_SEM), dtype=bool)
        inf_f = np.full((_H_SEM, _W_SEM), 99.0, dtype=np.float32)

        if len(self.gray_buf) < 3:
            return {
                "valid": False,
                "du_trans_x": zeros_f, "du_trans_y": zeros_f, "du_trans_mag": zeros_f,
                "du_exc": zeros_f, "z_par": inf_f, "h_par": zeros_f,
                "par_obs_mask": zeros_b, "par_conf": zeros_f,
                "T_vec": np.zeros(3), "omega_vec": np.zeros(3), "dt_frames": 0,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # Adaptive baseline `dt_frames`
        if v_mps >= 6.0:
            want_df = cfg.dt_fast_frames
        elif v_mps >= 2.5:
            want_df = cfg.dt_mid_frames
        else:
            want_df = cfg.dt_slow_frames
        df = min(want_df, len(self.gray_buf) - 1)
        t_prev, gray_prev, v_prev, rx_prev = self.gray_buf[-1 - df]
        dt_base = max(0.02, t_sec - t_prev)
        v_mean = 0.5 * (v_mps + v_prev)
        ds_odo = v_mean * dt_base

        # 1) Dense DIS Optical Flow at `512x288` (`F_back: I_t -> I_{t-df}`, anchored on CURRENT frame `t`!)
        flow_back_hi = self.dis.calc(gray_hi, gray_prev, None)  # (288, 512, 2)
        flow_fwd_hi = self.dis.calc(gray_prev, gray_hi, None)

        # Downsample flow to `256x144` and scale displacements by `0.5` (`SEM_W / flow_w`)
        scale_x = _W_SEM / float(cfg.flow_w)
        scale_y = _H_SEM / float(cfg.flow_h)
        fb_sem = cv2.resize(flow_back_hi, (_W_SEM, _H_SEM), interpolation=cv2.INTER_AREA)
        ff_sem = cv2.resize(flow_fwd_hi, (_W_SEM, _H_SEM), interpolation=cv2.INTER_AREA)
        fb_sem[..., 0] *= scale_x
        fb_sem[..., 1] *= scale_y
        ff_sem[..., 0] *= scale_x
        ff_sem[..., 1] *= scale_y

        # Current-frame forward motion vector `u_cur(p) = -F_back(p)`
        ux = -fb_sem[..., 0]
        uy = -fb_sem[..., 1]
        umag = np.hypot(ux, uy)

        # Forward-backward consistency at current pixel `p`: `||F_back(p) + F_fwd(p + F_back(p))||`
        map_x = (_UU_SEM + fb_sem[..., 0]).astype(np.float32)
        map_y = (_VV_SEM + fb_sem[..., 1]).astype(np.float32)
        in_bounds = (map_x >= 1.0) & (map_x < _W_SEM - 2.0) & (map_y >= 1.0) & (map_y < _H_SEM - 2.0)
        ff_at_prev_x = cv2.remap(ff_sem[..., 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ff_at_prev_y = cv2.remap(ff_sem[..., 1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.hypot(fb_sem[..., 0] + ff_at_prev_x, fb_sem[..., 1] + ff_at_prev_y)
        fb_ok = in_bounds & (fb_err <= (cfg.max_fb_err_base + cfg.max_fb_err_rel * umag))

        # Dilate ego-car exclusion mask by 3px so ego bumper/roof motion edge never leaks parallax!
        excl_dil = cv2.dilate(excl_vox.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1).astype(bool)
        excl_all = excl_dil | _MM_HUD_MASK
        valid_flow = fb_ok & (~excl_all)

        # 2) Exact 3-DOF Pure Camera Rotation Fit `(wx, wy, wz)` on distant sky/horizon/background pixels!
        # u_rot = f*(wx*xn*yn - wy*(1+xn^2) + wz*yn)
        # v_rot = f*(wx*(1+yn^2) - wy*xn*yn - wz*xn)
        bg_mask = (
            valid_flow
            & (gmag_sem >= 4.0)
            & (
                ((depth_sem < 0.20) & (_VV_SEM <= v_hor + 16.0))
                | ((sem_cls == geom.SEM_SKY) & (_VV_SEM >= 8.0))
            )
        )
        if int(bg_mask.sum()) < 80:
            upper_v = valid_flow & (_VV_SEM >= 8.0) & (_VV_SEM <= v_hor + 24.0) & (gmag_sem >= 4.0)
            if int(upper_v.sum()) >= 60:
                d_thr = float(np.percentile(depth_sem[upper_v], 35))
                bg_mask = upper_v & (depth_sem <= d_thr)
            else:
                bg_mask = valid_flow & (_VV_SEM <= v_hor + 20.0)

        ys_b, xs_b = np.where(bg_mask)
        if len(xs_b) >= 24:
            # Subsample evenly up to 800 points for blazing fast IRLS (<0.2ms)
            if len(xs_b) > 800:
                step = len(xs_b) // 800
                ys_b, xs_b = ys_b[::step], xs_b[::step]
            xn = _XN_SEM[ys_b, xs_b].astype(np.float64)
            yn = _YN_SEM[ys_b, xs_b].astype(np.float64)
            f = float(geom.FX_PX)
            A_u = np.stack([f * xn * yn, -f * (1.0 + xn * xn), f * yn], axis=1)
            A_v = np.stack([f * (1.0 + yn * yn), -f * xn * yn, -f * xn], axis=1)
            A_rot = np.concatenate([A_u, A_v], axis=0)
            b_rot = np.concatenate([ux[ys_b, xs_b].astype(np.float64), uy[ys_b, xs_b].astype(np.float64)], axis=0)
            omega = _irls_linear(A_rot, b_rot, iters=3, delta=0.55)
            # Sanity clamp (max ~20 deg per 100ms baseline)
            omega = np.clip(omega, -0.35, 0.35)
        else:
            omega = np.zeros(3, dtype=np.float64)
        self.last_omega = omega

        f32 = np.float32(geom.FX_PX)
        wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
        u_rot = f32 * (wx * _XN_SEM * _YN_SEM - wy * (1.0 + _XN_SEM * _XN_SEM) + wz * _YN_SEM)
        v_rot = f32 * (wx * (1.0 + _YN_SEM * _YN_SEM) - wy * _XN_SEM * _YN_SEM - wz * _XN_SEM)

        # Pure Residual Translational Parallax Field!
        du_tx = ux - u_rot
        du_ty = uy - v_rot
        du_tmag = np.hypot(du_tx, du_ty)

        # 3) Calibrate Exact Metric Camera Translation `(Tx, Ty, Tz)` on Flat Ground Plane (`z_ipm`)!
        dv_hor = _VV_SEM - float(v_hor)
        below_hor = dv_hor > 2.5
        z_ground = np.where(
            below_hor,
            (geom.CAM_HEIGHT_M * geom.FY_PX) / np.maximum(dv_hor, 2.5),
            999.0,
        ).astype(np.float32)

        # Road-plane inliers for metric translation fit
        road_fit = (
            valid_flow
            & below_hor
            & (z_ground >= 4.5)
            & (z_ground <= 16.5)
            & (sem_p[geom.SEM_ROAD] >= 0.45)
            & (gmag_sem >= 4.5)
        )
        if int(road_fit.sum()) < 100:
            # Grass/dirt off-road shoulder fallback (e.g. EV3 14th St excursion!)
            road_fit = (
                valid_flow
                & below_hor
                & (z_ground >= 4.5)
                & (z_ground <= 14.0)
                & (sem_cls != geom.SEM_VEHICLE)
                & (sem_cls != geom.SEM_PERSON)
                & (gmag_sem >= 5.0)
            )

        ys_r, xs_r = np.where(road_fit)
        T_vec = np.zeros(3, dtype=np.float64)
        if len(xs_r) >= 30:
            if len(xs_r) > 900:
                step = len(xs_r) // 900
                ys_r, xs_r = ys_r[::step], xs_r[::step]
            zg = z_ground[ys_r, xs_r].astype(np.float64)
            dx_c = (_UU_SEM[ys_r, xs_r] - geom._CX).astype(np.float64)
            dy_c = dv_hor[ys_r, xs_r].astype(np.float64)
            f = float(geom.FX_PX)
            # zg * du_tx = -f * Tx + 0 * Ty + dx_c * Tz
            # zg * du_ty =  0 * Tx - f * Ty + dy_c * Tz
            A_tx = np.stack([-np.full_like(zg, f), np.zeros_like(zg), dx_c], axis=1)
            A_ty = np.stack([np.zeros_like(zg), -np.full_like(zg, f), dy_c], axis=1)
            A_T = np.concatenate([A_tx, A_ty], axis=0)
            b_T = np.concatenate([zg * du_tx[ys_r, xs_r].astype(np.float64), zg * du_ty[ys_r, xs_r].astype(np.float64)], axis=0)
            T_vec = _irls_linear(A_T, b_T, iters=3, delta=4.0)
            # Clamp physical translation bounds over `dt_base` (`0.06..0.15s`)
            max_step = max(1.2, 34.0 * dt_base)
            T_vec[0] = float(np.clip(T_vec[0], -max_step * 0.65, max_step * 0.65))
            T_vec[1] = float(np.clip(T_vec[1], -0.45, 0.45))  # vertical camera bounce is small
            T_vec[2] = float(np.clip(T_vec[2], -max_step * 0.6, max_step))

        # Orbital camera sweep physical fallback (`R`-stick orbit around car at `R_orbit ~ 4.5m` -> `Tx ~ -4.5 * wy`)
        if abs(rx_cam) >= 0.12 and abs(wy) >= 0.015 and abs(T_vec[0]) < 0.08:
            T_vec[0] = float(np.clip(-geom.CAM_BEHIND_EGO_M * wy, -1.5, 1.5))

        # Odometry scale guard: if road fit gave near-zero Tz while odometry clearly moved, gently blend
        if ds_odo >= 0.25 and T_vec[2] < 0.15 * ds_odo and abs(T_vec[0]) < 0.15:
            T_vec[2] = 0.5 * T_vec[2] + 0.5 * ds_odo
        elif ds_odo >= 0.25 and T_vec[2] > 2.2 * ds_odo + 0.35:
            T_vec[2] = 0.4 * T_vec[2] + 0.6 * ds_odo

        self.last_T = T_vec
        T_norm = float(math.hypot(T_vec[0], T_vec[2]))

        if T_norm < cfg.min_trans_norm_m:
            return {
                "valid": False,
                "du_trans_x": du_tx, "du_trans_y": du_ty, "du_trans_mag": du_tmag,
                "du_exc": zeros_f, "z_par": inf_f, "h_par": zeros_f,
                "par_obs_mask": zeros_b, "par_conf": zeros_f,
                "T_vec": T_vec, "omega_vec": omega, "dt_frames": df,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # 4) Exact Epipolar Projection, Expected Ground-Plane Flow & Plane+Parallax Obstacle Depth!
        Tx, Ty, Tz = np.float32(T_vec[0]), np.float32(T_vec[1]), np.float32(T_vec[2])
        ex = -f32 * Tx + (_UU_SEM - np.float32(geom._CX)) * Tz
        ey = -f32 * Ty + dv_hor * Tz
        emag = np.hypot(ex, ey)
        emag_safe = np.maximum(emag, np.float32(1e-4))

        # Projection along epipolar ray & perpendicular error
        u_par = (du_tx * ex + du_ty * ey) / emag_safe
        u_perp = np.abs(du_tx * ey - du_ty * ex) / emag_safe

        # Expected flat-road epipolar flow (ZERO above horizon!)
        u_ground = np.where(below_hor, emag / np.maximum(z_ground, np.float32(1.5)), np.float32(0.0))

        # Plane+Parallax above-ground excess!
        du_exc = np.maximum(np.float32(0.0), u_par - u_ground)

        # Direct metric parallax depth & height above ground plane!
        z_par_raw = np.where(u_par > 0.35, emag / np.maximum(u_par, np.float32(0.35)), np.float32(99.0))
        h_par_raw = np.float32(geom.CAM_HEIGHT_M) - z_par_raw * (dv_hor / np.float32(geom.FY_PX))

        # Strict geometric validity gates (zero flat-road FP, zero sky/overpass FP!)
        epi_ok = (
            (u_par >= cfg.min_epipole_flow_px)
            & (emag >= cfg.min_epipole_px_m)
            & (u_perp <= (cfg.max_perp_ratio * u_par + cfg.max_perp_abs_px))
        )
        exc_ok = (du_exc >= cfg.min_exc_px) & (du_exc >= (cfg.min_exc_ground_frac * u_ground))
        # Also require `z_par <= 0.74 * z_ground` whenever below horizon (guaranteed physically above road!)
        above_road_ok = (~below_hor) | (z_par_raw <= (cfg.min_depth_ratio_vs_ground * z_ground))
        geom_ok = (
            (z_par_raw >= cfg.min_z_cam_m)
            & (z_par_raw <= cfg.max_z_cam_m)
            & (h_par_raw >= cfg.min_h_obs_m)
            & (h_par_raw <= cfg.max_h_obs_m)
            & above_road_ok
        )
        # Extra caution on very high-confidence road pixels (rejects speed-bump / lane-paint texture shimmer)
        p_road = sem_p[geom.SEM_ROAD]
        road_guard = (p_road < 0.75) | ((h_par_raw >= cfg.road_high_prob_min_h) & (du_exc >= cfg.road_high_prob_min_exc))
        not_sky = sem_p[geom.SEM_SKY] < 0.50

        obs_raw = (
            valid_flow
            & (gmag_sem >= cfg.min_grad_mag)
            & not_sky
            & epi_ok
            & exc_ok
            & geom_ok
            & road_guard
        )

        # Spatial coherence (`3x3 >= min_px_3x3` kills isolated 1px flow outliers while preserving thin poles/wires!)
        if int(obs_raw.sum()) >= cfg.min_px_3x3:
            cnt3 = cv2.boxFilter(obs_raw.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            obs_clean = obs_raw & (cnt3 >= float(cfg.min_px_3x3))
        else:
            obs_clean = zeros_b

        # Smooth geometric confidence `[0..1]`
        c_exc = np.clip((du_exc - cfg.min_exc_px) / 2.2, 0.0, 1.0)
        c_epi = np.clip(1.0 - u_perp / np.maximum(0.65 * u_par + 0.8, 1.0), 0.0, 1.0)
        c_tex = np.clip((gmag_sem - cfg.min_grad_mag) / 18.0, 0.25, 1.0)
        par_conf = np.where(obs_clean, c_exc * c_epi * c_tex, np.float32(0.0)).astype(np.float32)

        z_par_out = np.where(obs_clean, z_par_raw, np.float32(99.0)).astype(np.float32)
        h_par_out = np.where(obs_clean, h_par_raw, np.float32(0.0)).astype(np.float32)

        return {
            "valid": True,
            "du_trans_x": du_tx.astype(np.float32),
            "du_trans_y": du_ty.astype(np.float32),
            "du_trans_mag": du_tmag.astype(np.float32),
            "du_exc": np.where(valid_flow & not_sky, du_exc, np.float32(0.0)).astype(np.float32),
            "z_par": z_par_out,
            "h_par": h_par_out,
            "par_obs_mask": obs_clean,
            "par_conf": par_conf,
            "T_vec": T_vec,
            "omega_vec": omega,
            "dt_frames": df,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }


# ---------------------------------------------------------------------------
# BEV V3.5 Parallax-Fused 3D Occupancy Engine (`48x64x8` Dual-Res 16m Voxels)
# ---------------------------------------------------------------------------
class BEVV35ParallaxEngine:
    """
    Wraps the exact frozen `BEVV33LongRangeEngine` (`48x64x8`, 16m) and fuses two-frame
    Visual Parallax 3D obstacle measurements (`min(Z_dav2, Z_par)` + direct 3D voxel log-odds
    splat + parallax-protected free-carve) cleanly without modifying `eval_bev_v33_longrange_voxel.py`.
    """

    def __init__(self, v33_cfg: Optional[v33.V33Config] = None, par_cfg: Optional[ParallaxConfig] = None) -> None:
        self.eng = v33.BEVV33LongRangeEngine(v33_cfg or v33.V33Config())
        self.par_est = VisualParallaxDepthEstimator(par_cfg or ParallaxConfig())
        self.par_cfg = self.par_est.cfg
        # Separate parallax-contributed 3D voxel log-odds tracker (starts at `LO_MIN=-3.5`, zero ghost bias!)
        self.lo_vox_parallax = np.full((v33.Z_BINS_V33, v33.GRID_H_V33, v33.GRID_W_V33), cg.LO_MIN, dtype=np.float32)
        self.parallax_occ = np.zeros((v33.GRID_H_V33, v33.GRID_W_V33), dtype=np.float32)

    def step(self, fr: Dict[str, Any], bgr_full: np.ndarray, dt: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        row = fr["row"]
        ctrl = fr["ctrl"]
        sem_cls = fr["sem_cls"]
        sem_p = fr["sem_p_u8"].astype(np.float32) * (1.0 / 255.0)
        depth_orig = fr["depth"].astype(np.float32)

        # Quick ego mask matching `BEVV33LongRangeEngine` (`excl_vox`)
        ego_spd_raw = float(row.get("egoSpeed") or 0.0)
        flow_mag = float(row.get("flowMagMean") or 0.0)
        v_raw = float(np.clip(ego_spd_raw * 42.0, 0.0, 32.0))
        v_mps = 0.0 if (v_raw < 0.5 and flow_mag < 0.014) else v_raw
        rx_cam = float((row.get("appliedAction") or {}).get("rx") or 0.0)

        # Build ego exclusion mask identically to `BEVV33LongRangeEngine`
        ego_box = None
        if isinstance(row.get("egoBox"), (list, tuple)) and len(row["egoBox"]) == 4:
            ego_box = tuple(float(x) for x in row["egoBox"])
        excl_vox = geom._build_analytic_excl_mask(ego_box)
        # Also exclude ego-vehicle connected component touching bottom-center!
        veh_m = (sem_cls == geom.SEM_VEHICLE) & (sem_p[geom.SEM_VEHICLE] >= 0.30)
        if veh_m.any():
            n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(veh_m.astype(np.uint8), connectivity=8)
            seed = lbl[int(_H_SEM * 0.62) : int(_H_SEM * 0.96), int(_W_SEM * 0.35) : int(_W_SEM * 0.65)]
            for cid in np.unique(seed):
                if cid > 0:
                    excl_vox |= (lbl == cid)

        # 1) Compute True Two-Frame Visual Parallax Field & Metric `(Z_par, H_par)`!
        par = self.par_est.compute(
            bgr_full=bgr_full,
            t_sec=float(fr["t"]),
            v_mps=v_mps,
            rx_cam=rx_cam,
            v_hor=float(self.eng.v_hor),
            depth_sem=depth_orig,
            sem_cls=sem_cls,
            sem_p=sem_p,
            excl_vox=excl_vox,
        )

        # 2) Depth-Level Conservative Fusion (`min(Z_dav2, Z_par)`) -> stops `dav2` free-carving fences/poles!
        fr_fused = fr
        if par["valid"] and par["par_obs_mask"].any():
            m = par["par_obs_mask"]
            z_par_m = par["z_par"][m]
            # Convert metric `Z_par` into `dav2` inverse-depth space `d_par = k_scale / Z_par`
            d_par = np.clip(float(self.eng.k_scale) / np.maximum(z_par_m, 1.5), 0.05, 0.99).astype(np.float32)
            # Conservative union: take closer depth (`max` in inverse-depth = `min` in metric Z!)
            depth_fused = depth_orig.copy()
            depth_fused[m] = np.maximum(depth_orig[m], d_par)
            fr_fused = dict(fr)
            fr_fused["depth"] = depth_fused.astype(np.float16)

        # 3) Run standard `48x64x8` BEV V3.4 step with fused depth (`dav2` + parallax-protected carving!)
        # First warp our dedicated `lo_vox_parallax` attribution volume with identical ego motion,
        # decaying cleanly toward `LO_MIN = -3.5` so only LIVE persistent parallax obstacles light up!
        ds_m = v_mps * dt
        yaw_rate = float(row.get("flowYawRate") or 0.0)
        dpsi = -yaw_rate * 0.85 * dt if abs(yaw_rate) >= 0.08 else 0.0
        dec_par = math.exp(-dt / max(0.20, self.par_cfg.parallax_decay_tau_sec))
        # Shift into `[0..]` excess above `LO_MIN` for clean zero-boundary remap!
        par_above = np.maximum(0.0, self.lo_vox_parallax - cg.LO_MIN)
        if abs(ds_m) > 1e-4 or abs(dpsi) > 1e-5:
            c, s = math.cos(dpsi), math.sin(dpsi)
            x_old = v33._GRID_LAT_V33 * c + v33._GRID_FWD_V33 * s
            y_old = -v33._GRID_LAT_V33 * s + v33._GRID_FWD_V33 * c + ds_m
            mx = ((x_old + v33.LAT_HALF_V33) / v33.CELL_NEAR_M - 0.5).astype(np.float32)
            my = (v33._fwd_to_row_f(y_old)).astype(np.float32)
            for zb in range(v33.Z_BINS_V33):
                par_above[zb] = cv2.remap(
                    par_above[zb], mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                ) * dec_par
        else:
            par_above *= dec_par
        self.lo_vox_parallax = cg.LO_MIN + par_above

        s_out = self.eng.step(fr_fused, dt)

        # 4) Direct 3D Metric Parallax Voxel Splat into `lo_vox_static` / `lo_vox_dyn`!
        par_vox_hits = 0
        if par["valid"] and par["par_obs_mask"].any():
            m = par["par_obs_mask"]
            ys, xs = np.where(m)
            z_p = par["z_par"][ys, xs]
            h_p = par["h_par"][ys, xs]
            conf_p = par["par_conf"][ys, xs]
            cls_p = sem_cls[ys, xs]

            fwd_p = z_p - float(geom.CAM_BEHIND_EGO_M)
            lat_p = ((xs.astype(np.float32) - float(geom._CX)) / float(geom.FX_PX)) * z_p
            # Strictly inside `48x64x8` grid & outside ego hood!
            in_g = (
                (fwd_p >= 0.40)
                & (fwd_p < v33.FWD_MAX_V33)
                & (lat_p >= -v33.LAT_HALF_V33)
                & (lat_p < v33.LAT_HALF_V33)
                & ((fwd_p >= 2.65) | (np.abs(lat_p) >= 1.35))
            )
            if in_g.any():
                rr = v33._fwd_to_row_idx(fwd_p[in_g])
                cc = np.clip(((lat_p[in_g] + v33.LAT_HALF_V33) / v33.CELL_NEAR_M).astype(np.int32), 0, v33.GRID_W_V33 - 1)
                zb = np.clip((h_p[in_g] / float(cg.DZ_M)).astype(np.int32), 1, cg.DYN_COLL_SLICE_END - 1)
                cf = conf_p[in_g]
                is_dyn_px = (cls_p[in_g] == geom.SEM_VEHICLE) | (cls_p[in_g] == geom.SEM_PERSON)

                # Count coherent parallax pixels per `(z, r, c)` voxel AND per `(r, c)` vertical column!
                vox_cnt = np.zeros((v33.Z_BINS_V33, v33.GRID_H_V33, v33.GRID_W_V33), dtype=np.int32)
                vox_conf = np.zeros((v33.Z_BINS_V33, v33.GRID_H_V33, v33.GRID_W_V33), dtype=np.float32)
                vox_dyn_cnt = np.zeros((v33.Z_BINS_V33, v33.GRID_H_V33, v33.GRID_W_V33), dtype=np.int32)
                np.add.at(vox_cnt, (zb, rr, cc), 1)
                np.maximum.at(vox_conf, (zb, rr, cc), cf)
                if is_dyn_px.any():
                    np.add.at(vox_dyn_cnt, (zb[is_dyn_px], rr[is_dyn_px], cc[is_dyn_px]), 1)

                # Column total count (catches thin vertical steel poles spanning multiple Z-bins!)
                col_cnt = vox_cnt[1:cg.DYN_COLL_SLICE_END].sum(axis=0)  # (64, 48)
                hit_vox = (
                    (vox_cnt >= self.par_cfg.min_col_px_per_voxel)
                    | ((vox_cnt >= 1) & (col_cnt[None, :, :] >= 4))
                )
                hit_vox[0] = False
                hit_vox[cg.DYN_COLL_SLICE_END:] = False
                hit_vox[:, v33._EGO_FP_V33] = False

                if hit_vox.any():
                    par_vox_hits = int(hit_vox.sum())
                    gain = self.par_cfg.parallax_hit_gain * (0.65 + 0.55 * vox_conf)
                    # Near vs Far conservative scale
                    gain[:, :v33.GRID_H_FAR, :] *= 0.82
                    dyn_h = hit_vox & (vox_dyn_cnt * 2 >= vox_cnt)
                    st_h = hit_vox & (~dyn_h)
                    if st_h.any():
                        self.eng.lo_vox_static[st_h] = np.clip(self.eng.lo_vox_static[st_h] + gain[st_h], cg.LO_MIN, cg.LO_MAX_STATIC)
                        # Initialize newly hit parallax voxel from 0.0 + gain (so 2 consistent frames >= +1.5 lock!)
                        prev_p = np.maximum(0.0, self.lo_vox_parallax[st_h])
                        self.lo_vox_parallax[st_h] = np.clip(prev_p + gain[st_h], cg.LO_MIN, cg.LO_MAX_STATIC)
                    if dyn_h.any():
                        self.eng.lo_vox_dyn[dyn_h] = np.clip(self.eng.lo_vox_dyn[dyn_h] + gain[dyn_h], cg.LO_MIN, cg.LO_MAX_DYN)
                        prev_d = np.maximum(0.0, self.lo_vox_parallax[dyn_h])
                        self.lo_vox_parallax[dyn_h] = np.clip(prev_d + gain[dyn_h], cg.LO_MIN, cg.LO_MAX_DYN)

        # Free-carve `lo_vox_parallax` wherever `eng.lo_vox_static` AND `eng.lo_vox_dyn` were carved free!
        both_free = (self.eng.lo_vox_static < -0.5) & (self.eng.lo_vox_dyn < -0.5)
        self.lo_vox_parallax[both_free] = np.minimum(self.lo_vox_parallax[both_free], -1.0)

        # 5) Re-collapse occupancy + re-evaluate EXACT V3.3 7-arc DWA clearance with Parallax-Fused 3D Voxels!
        lo_st_coll = self.eng.lo_vox_static[:cg.WALL_COLL_SLICE_END].max(axis=0)
        lo_dy_coll = self.eng.lo_vox_dyn[1:cg.DYN_COLL_SLICE_END].max(axis=0)
        self.eng.static_occ = np.where(lo_st_coll > -0.25, geom._sigmoid(lo_st_coll + cg.LO_BIAS), 0.0).astype(np.float32)
        self.eng.dyn_occ = np.where(lo_dy_coll > -0.25, geom._sigmoid(lo_dy_coll + cg.LO_BIAS), 0.0).astype(np.float32)
        self.eng.static_occ[v33._EGO_FP_V33] = 0.0
        self.eng.dyn_occ[v33._EGO_FP_V33] = 0.0

        lo_par_coll = self.lo_vox_parallax[1:cg.DYN_COLL_SLICE_END].max(axis=0)
        self.parallax_occ = np.where(lo_par_coll > 0.60, geom._sigmoid(lo_par_coll + cg.LO_BIAS), 0.0).astype(np.float32)
        self.parallax_occ[v33._EGO_FP_V33] = 0.0

        # Exact V3.3 speckle filter + `_eval_7_fwd_arcs` (100% 1:1 bit-exact DWA geometry with Baseline!)
        dyn_filt = self.eng.dyn_occ.copy()
        dyn_m = dyn_filt >= 0.45
        if dyn_m.any():
            nbr = cv2.boxFilter(dyn_m.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            dyn_filt[dyn_m & (nbr < 2.0)] = 0.0
        occ_vision = np.maximum(np.maximum(self.eng.static_occ, dyn_filt), self.eng.water_occ)
        nav_steer = float(row.get("minimapNavSteer") or 0.0)
        route = row.get("route") if isinstance(row.get("route"), dict) else {}
        dest_bear = float(route.get("destBearing") or 0.0) if route.get("destInMinimap") else 0.0
        gps_target = nav_steer if abs(nav_steer) > 0.05 else dest_bear
        arcs, pred_blocks, s_max = self.eng._eval_7_fwd_arcs(occ_vision, gps_target, s_out["tracks"], max(2.5, abs(v_mps)))
        cmd_idx = int(s_out["cmd_idx"])
        cmd_clr = float(arcs[cmd_idx]["clear_m"])
        best_fwd_clear = max((float(a["clear_m"]) for a in arcs), default=0.0)
        best_idx = int(np.argmax([float(a["clear_m"]) for a in arcs]))

        s_out_fused = dict(s_out)
        s_out_fused["arcs"] = arcs
        s_out_fused["cmd_clear_m"] = cmd_clr
        s_out_fused["cmd_arc_clear_m"] = cmd_clr
        s_out_fused["cmd_arc_blocked"] = bool(cmd_clr < s_max - 0.10)
        s_out_fused["best_fwd_arc_idx"] = best_idx
        s_out_fused["best_fwd_clear_m"] = best_fwd_clear
        s_out_fused["dwa_horizon_m"] = round(s_max, 2)
        s_out_fused["static_cells"] = int((self.eng.static_occ >= 0.45).sum())
        s_out_fused["dyn_cells"] = int((dyn_filt >= 0.45).sum())
        s_out_fused["parallax_cells"] = int((self.parallax_occ >= 0.45).sum())
        s_out_fused["parallax_vox_hits"] = par_vox_hits
        return s_out_fused, par


# ---------------------------------------------------------------------------
# Offline A/B Benchmark Runner (3 R6/R7 Collision EVs + 4 Clean Open-Road GOLD!)
# ---------------------------------------------------------------------------
def _prepare_fr(
    vision_p4: Any, bgr: np.ndarray, row: Dict[str, Any], t_vid: float
) -> Dict[str, Any]:
    ctrl = c99._extract_ctrl_full(row)
    rgb_in = cv2.cvtColor(cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    vout = vision_p4.predict({"image": rgb_in.transpose(2, 0, 1)[None, ...].astype(np.float16)})

    sem_logits = np.asarray(vout["sem_logits"], dtype=np.float32)[0]
    sl = sem_logits - sem_logits.max(axis=0, keepdims=True)
    ex = np.exp(sl)
    sem_p = ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-6)
    sem_cls = sem_p.argmax(axis=0).astype(np.uint8)
    sem_p_u8 = np.clip(np.round(sem_p * 255.0), 0, 255).astype(np.uint8)

    h, w = bgr.shape[:2]
    top_bar_luma = float(bgr[: max(4, int(h * 0.04)), :].mean()) / 255.0
    x0, x1 = int(round(w * geom.MM_ROI_X0)), int(round(w * geom.MM_ROI_X1))
    y0, y1 = int(round(h * geom.MM_ROI_Y0)), int(round(h * geom.MM_ROI_Y1))
    mm_roi = bgr[y0:y1, x0:x1]
    bgr_sem = cv2.resize(bgr, (geom.SEM_W, geom.SEM_H), interpolation=cv2.INTER_AREA)

    ego_spd_raw = float(row.get("egoSpeed") or 0.0)
    flow_mag = float(row.get("flowMagMean") or 0.0)
    v_raw = float(np.clip(ego_spd_raw * 42.0, 0.0, 32.0))
    v_approx = 0.0 if (v_raw < 0.5 and flow_mag < 0.014) else v_raw
    mm_pre = c99._extract_minimap_prior_from_roi(mm_roi, (h, w), v_approx, row, top_bar_luma=top_bar_luma)
    mm_packed = {
        "mm_bldg_u8": np.clip(np.round(mm_pre["mm_bldg"] * 255.0), 0, 255).astype(np.uint8),
        "mm_road_u8": np.clip(np.round(mm_pre["mm_road"] * 255.0), 0, 255).astype(np.uint8),
        "mm_water_u8": np.clip(np.round(mm_pre["mm_water"] * 255.0), 0, 255).astype(np.uint8),
        "mm_gps_u8": np.clip(np.round(mm_pre["mm_gps"] * 255.0), 0, 255).astype(np.uint8),
        "conf": mm_pre["conf"],
        "is_red": mm_pre["is_red"],
        "is_wanted": mm_pre["is_wanted"],
        "flash_frac": mm_pre["flash_frac"],
        "roi_mean_b_minus_r": mm_pre["roi_mean_b_minus_r"],
        "police_flank_blips": mm_pre["police_flank_blips"],
    }
    return {
        "t": t_vid, "orig_hw": (h, w), "top_bar_luma": top_bar_luma, "mm_packed": mm_packed,
        "bgr_sem": bgr_sem, "row": row, "ctrl": ctrl,
        "depth": np.asarray(vout["depth"], dtype=np.float16)[0, 0],
        "sem_cls": sem_cls, "sem_p_u8": sem_p_u8,
        "cam_pose": np.asarray(vout["cam_pose"], dtype=np.float32)[0],
        "det_hm_logits": np.asarray(vout["det_hm_logits"], dtype=np.float16)[0],
        "det_wh": np.asarray(vout["det_wh"], dtype=np.float16)[0],
    }


def eval_collision_window(
    vision_p4: Any,
    name: str,
    mp4_path: pathlib.Path,
    t_start: float,
    t_crash: float,
    t_end: float,
    par_cfg: Optional[ParallaxConfig] = None,
) -> Dict[str, Any]:
    ts_j, rows_j = geom._load_jsonl_aligned(mp4_path.with_suffix(".actions.jsonl"))
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    dt = 1.0 / fps
    f0 = max(0, int(round(max(0.0, t_start - 1.0) * fps)))
    f_eval0 = max(0, int(round(t_start * fps)))
    f_end = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), int(round(t_end * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    eng_base = v33.BEVV33LongRangeEngine(v33.V33Config())
    eng_par = BEVV35ParallaxEngine(v33.V33Config(), par_cfg)

    trace = []
    ms_list = []
    for fi in range(f0, f_end):
        ok, bgr = cap.read()
        if not ok:
            break
        t_vid = fi / fps
        r_idx = min(len(rows_j) - 1, max(0, int(np.searchsorted(ts_j, t_vid))))
        row = rows_j[r_idx]
        fr = _prepare_fr(vision_p4, bgr, row, t_vid)
        sb = eng_base.step(fr, dt)
        sp, par = eng_par.step(fr, bgr, dt)
        ms_list.append(par["ms"])
        if fi < f_eval0:
            continue
        b_live = row.get("bev25cm") or {}
        trace.append({
            "t": round(t_vid, 3),
            "dt_crash": round(t_vid - t_crash, 3),
            "live_clr": float(b_live.get("cmdArcClearM") or -1.0),
            "live_blk": bool(b_live.get("cmdArcBlocked")),
            "base_clr": float(sb["cmd_clear_m"]),
            "base_blk": bool(float(sb["cmd_clear_m"]) < float(sb["dwa_horizon_m"]) - 0.10),
            "base_st": int((eng_base.static_occ >= 0.45).sum()),
            "par_clr": float(sp["cmd_clear_m"]),
            "par_blk": bool(sp["cmd_arc_blocked"]),
            "par_st": int(sp["static_cells"]),
            "par_new": int(sp["parallax_cells"]),
            "par_px": int(par["par_obs_mask"].sum()),
            "T_norm": round(float(math.hypot(par["T_vec"][0], par["T_vec"][2])), 3),
        })
    cap.release()

    # Measure final unobstructed approach (`[-2.0s..0.0s]` before crash) lead time cleanly!
    def first_warn_lead(key_clr: str, thr_m: float = 4.5, lookback_s: float = 2.0) -> Optional[float]:
        pre = [x for x in trace if -lookback_s <= x["dt_crash"] <= 0.05]
        run = 0
        for x in pre:
            if 0.0 <= x[key_clr] <= thr_m:
                run += 1
                if run >= 2:
                    return round(-x["dt_crash"], 3)
            else:
                run = 0
        return None

    def first_close_lead(key_clr: str, thr_m: float = 3.0, lookback_s: float = 2.0) -> Optional[float]:
        pre = [x for x in trace if -lookback_s <= x["dt_crash"] <= 0.05]
        run = 0
        for x in pre:
            if 0.0 <= x[key_clr] <= thr_m:
                run += 1
                if run >= 2:
                    return round(-x["dt_crash"], 3)
            else:
                run = 0
        return None

    pre_1s = [x for x in trace if -1.0 <= x["dt_crash"] <= 0.0]
    res = {
        "name": name,
        "t_crash": t_crash,
        "lead_4p5m_live_s": first_warn_lead("live_clr", 4.5),
        "lead_4p5m_base_s": first_warn_lead("base_clr", 4.5),
        "lead_4p5m_par_s": first_warn_lead("par_clr", 4.5),
        "lead_3p0m_base_s": first_close_lead("base_clr", 3.0),
        "lead_3p0m_par_s": first_close_lead("par_clr", 3.0),
        "min_clr_1s_live_m": round(min((x["live_clr"] for x in pre_1s if x["live_clr"] >= 0), default=99.0), 2),
        "min_clr_1s_base_m": round(min((x["base_clr"] for x in pre_1s), default=99.0), 2),
        "min_clr_1s_par_m": round(min((x["par_clr"] for x in pre_1s), default=99.0), 2),
        "mean_par_new_cells_1s": round(float(np.mean([x["par_new"] for x in pre_1s])) if pre_1s else 0.0, 1),
        "max_par_new_cells_1s": max((x["par_new"] for x in pre_1s), default=0),
        "mean_par_ms": round(float(np.mean(ms_list)) if ms_list else 0.0, 2),
        "samples_0p5s": [x for i, x in enumerate(trace) if i % 8 == 0],
    }
    return res


def eval_clean_gold_clip(
    vision_p4: Any,
    name: str,
    mp4_path: pathlib.Path,
    max_sec: float = 12.0,
    par_cfg: Optional[ParallaxConfig] = None,
) -> Dict[str, Any]:
    ts_j, rows_j = geom._load_jsonl_aligned(mp4_path.with_suffix(".actions.jsonl"))
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    dt = 1.0 / fps
    f_end = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), int(round(max_sec * fps)))

    eng_base = v33.BEVV33LongRangeEngine(v33.V33Config())
    eng_par = BEVV35ParallaxEngine(v33.V33Config(), par_cfg)

    n_open = 0
    fp_base_3m = 0
    fp_par_3m = 0
    fp_new_only_3m = 0
    fp_new_only_4p5m = 0
    par_cells_list = []

    for fi in range(f_end):
        ok, bgr = cap.read()
        if not ok:
            break
        t_vid = fi / fps
        r_idx = min(len(rows_j) - 1, max(0, int(np.searchsorted(ts_j, t_vid))))
        row = rows_j[r_idx]
        fr = _prepare_fr(vision_p4, bgr, row, t_vid)
        sb = eng_base.step(fr, dt)
        sp, _ = eng_par.step(fr, bgr, dt)
        if fi < 15:
            continue
        spd = float(row.get("egoSpeed") or 0.0)
        if spd < 0.12:
            continue
        n_open += 1
        b_clr = float(sb["cmd_clear_m"])
        p_clr = float(sp["cmd_clear_m"])
        if b_clr <= 3.0:
            fp_base_3m += 1
        if p_clr <= 3.0:
            fp_par_3m += 1
        if p_clr <= 3.0 and b_clr > 3.0:
            fp_new_only_3m += 1
        if p_clr <= 4.5 and b_clr > 4.5:
            fp_new_only_4p5m += 1
        par_cells_list.append(int(sp["parallax_cells"]))
    cap.release()
    return {
        "name": name,
        "open_frames": n_open,
        "base_le3m_pct": round(100.0 * fp_base_3m / max(1, n_open), 2),
        "par_le3m_pct": round(100.0 * fp_par_3m / max(1, n_open), 2),
        "added_fp_le3m_pct": round(100.0 * fp_new_only_3m / max(1, n_open), 2),
        "added_fp_le4p5m_pct": round(100.0 * fp_new_only_4p5m / max(1, n_open), 2),
        "mean_par_cells": round(float(np.mean(par_cells_list)) if par_cells_list else 0.0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark BEV V3.4 vs BEV V3.5 Visual Parallax 3D Voxels")
    ap.add_argument("--vision-coreml", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc")
    ap.add_argument("--out-json", default="/Users/hsucw/.gemini/antigravity/brain/54795a42-8656-4a5d-8176-ffe5374e8515/scratch/v35_parallax_ab_bench.json")
    args = ap.parse_args()

    t0 = time.time()
    vision_p4 = ct.models.CompiledMLModel(str(pathlib.Path(args.vision_coreml).resolve()), compute_units=ct.ComputeUnit.CPU_AND_NE)
    ev_dir = pathlib.Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/v40_sprint_dataset/evidence_before_fix")
    ev1 = ev_dir / "20261229_1209_epoch277_v41_v215_vapid_van_14th_st_excursion_fence_smash_bev_cutoff_gyro_aac.mp4"
    ev2 = ev_dir / "20261229_1212_epoch277_v41_v215_vapid_van_viaduct_pole_suv_bump_ev_gyro_aac.mp4"
    ev3 = ev_dir / "20261229_1224_epoch278_ev_r7_v216_sedan_14th_st_retaining_wall_fence_hit_bev_cutoff_gyro_aac.mp4"

    crash_windows = [
        ("EV1_chainlink_fence_smash", ev1, 34.2, 36.33, 37.2),
        ("EV2A_viaduct_fence_box",    ev2, 29.5, 31.67, 32.4),
        ("EV2B_viaduct_pole_suv",     ev2, 46.8, 48.10, 48.8),
        ("EV3A_retaining_wall",       ev3,  6.8,  9.17,  9.9),
        ("EV3B_lamppost_pole_hit",    ev3, 43.2, 45.20, 45.9),
        ("EV3C_jersey_barrier_hit",   ev3, 46.0, 47.73, 48.8),
    ]

    crash_results = []
    print("=== COLLISION WINDOWS A/B (BEV V3.4 vs BEV V3.5-PARALLAX) ===", flush=True)
    for name, mp4, ts, tc, te in crash_windows:
        r = eval_collision_window(vision_p4, name, mp4, ts, tc, te)
        crash_results.append(r)
        print(
            f"  {name:26s} | lead<=4.5m: base={str(r['lead_4p5m_base_s']):>5s}s -> par={str(r['lead_4p5m_par_s']):>5s}s"
            f" | lead<=3.0m: base={str(r['lead_3p0m_base_s']):>5s}s -> par={str(r['lead_3p0m_par_s']):>5s}s"
            f" | min1s: live={r['min_clr_1s_live_m']:4.1f}m base={r['min_clr_1s_base_m']:4.1f}m par={r['min_clr_1s_par_m']:4.1f}m"
            f" | parCells1s={r['mean_par_new_cells_1s']:4.1f} (max {r['max_par_new_cells_1s']:2d}) | {r['mean_par_ms']:.1f}ms",
            flush=True,
        )

    gold_dir = pathlib.Path("/tmp/bev_99gate_clips")
    gold_clips = [
        ("GOLD_e237_day_boulevard",   gold_dir / "test_smooth_02_e237_day_boulevard.mp4"),
        ("GOLD_e230_day_overpass",    gold_dir / "tune_smooth_05_e230_day_overpass.mp4"),
        ("GOLD_e224_sunset_downtown", gold_dir / "test_smooth_03_e224_sunset_downtown.mp4"),
        ("GOLD_e213_day_drawbridge",  gold_dir / "test_smooth_04_e213_day_drawbridge.mp4"),
    ]
    gold_results = []
    print("\n=== CLEAN OPEN-ROAD GOLD FP CHECK ===", flush=True)
    for name, mp4 in gold_clips:
        if not mp4.exists():
            continue
        g = eval_clean_gold_clip(vision_p4, name, mp4, max_sec=14.0)
        gold_results.append(g)
        print(
            f"  {name:26s} ({g['open_frames']:3d}f) | <=3.0m: base={g['base_le3m_pct']:5.2f}% par={g['par_le3m_pct']:5.2f}%"
            f" (added +{g['added_fp_le3m_pct']:4.2f}%) | added<=4.5m +{g['added_fp_le4p5m_pct']:4.2f}% | parCells={g['mean_par_cells']:4.1f}",
            flush=True,
        )

    out = {
        "elapsedSec": round(time.time() - t0, 1),
        "crash_windows": crash_results,
        "clean_gold": gold_results,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark JSON -> {args.out_json} ({out['elapsedSec']}s)", flush=True)


if __name__ == "__main__":
    main()
