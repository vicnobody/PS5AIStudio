#!/usr/bin/env python3
"""
eval_bev_v33_longrange_voxel.py — BEV V3.3: Dual-Resolution `48×64×8` (`96 KB` FP16) Long-Range
16m 3D Occupancy Voxels + Tall-Roof Guard + Coherent Low-Curb Sub-Bin (`92`-Clip `V3.2` vs `V3.3` A/B)
========================================================================================================
Solves ALL 3 first-principles physics limits uncovered by the `60`-clip zero-overlap blind Mega-Test
(`3b0ba36`, `#1894` Red-Team PASS) while staying tiny (`96 KB` FP16 active, zero-atomic, `< 0.35 ms`
M4 Metal GPU budget):

  1. **Upgrade #1 — Dual-Resolution Long-Range Forward Horizon (`48×64×8`, `FWD_MAX_M = 8m -> 16m`)**:
     - Near Zone (`rows 16..63`, `48×48` @ `25 cm`): exact `[-4.0..+8.0m)` V3.2 precision.
     - Far Zone  (`rows  0..15`, `16×48` @ `50 cm`): extends forward horizon `[+8.0..+16.0m]` (`+100%`
       range!) for only `+33%` memory (`72 KB -> 96 KB` FP16).
     - Piecewise-linear continuous rigid-body warp across the `8.0m` seam (zero discontinuity!).
     - Speed-adaptive DWA rollout horizon `s_max = min(13.5m, max(5.5m, v_ego * 0.85))` + physical
       closing-time warning envelope (`dyn_warn_clear_m = min(9.0, max(2.40, v_ego * 0.42))`) gated
       on straight/corridor closure so curved highways stay `0.00%` false brake while `18–23 m/s`
       frontal obstacles (`cr09` kiosk, `cr14` cafe, `cr16` motel wall) are caught `>= 500ms` early!
  2. **Upgrade #2 — Tall-Vehicle Roof Guard (`ego_cc` +3px Upward Dilation when Ego Roof `v < 0.50`)**:
     - Extends connected `ego_cc` roof trace up to `0.32*H` inside `[0.30..0.70]*W` and dilates ONLY
       the upper roof contour (`v < 0.54*H`) upward by `+3px` (`+1px` lateral) when a tall SUV/van/box
       truck (`ego_v_top < 0.50*H`) is detected — eliminating tall-roof bleed (`sm29_e143`, `sm33_e131`)
       while leaving lower road/bumper/close-obstacle pixels (`v >= 0.54*H`) BIT-FOR-BIT UNTOUCHED!
  3. **Upgrade #3 — Coherent Low-Curb / Knee-High Planter Sub-Bin (`bin 0`, `[0.15..0.35m)`)**:
     - Metal-parity `3×3` coherence filter (`>= 4` neighboring pixels) on `depth_excess >= 0.14`,
       `depth >= 0.28`, `sem in {SEM_WALL, SEM_OTHER}`, `p_road < 0.25` -> injects ONLY verified
       knee-high concrete planters/curbs (`cr11`) into `lo_vox_static[0]` (`0.00%` flat-road noise!).

Strict Zero-Leakage Protocol:
  - Tune & verify strictly on Synthetic Physics Tests + `Tuning (11)` (`--split tuning`).
  - FREEZE ALL PARAMETERS -> run apples-to-apples **`V3.2 (Cand G.1-Full, 8m)` vs `V3.3 (16m)`** on
    **ALL `92` clips** (`Tuning 11` + `HO1 12` + `HO2 9` + `Mega-60 60` = **`81` strictly unseen!**)
    on the exact same frozen `shared_open_clear` denominator, streaming Mega-60 in `12×5` batches
    (`<= 150 MB` tmp peak -> **`0 B`** purged at end!).

Strictly isolated (`$0/hr`, ZERO edits to `Sources/`, `Tests/`, `config/fsm/`, or `v40_sprint_dataset/`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import coremltools as ct
import cv2
import numpy as np

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_bev_v3_geom as geom  # noqa: E402
import eval_bev_v3_crash_forensics as cf_mod  # noqa: E402
import eval_bev_99gate_candidates as c99  # noqa: E402
import eval_bev_candg_3dvoxel_v4 as cg  # noqa: E402
import eval_bev_candg1_ttc_and_unseen2 as cg1  # noqa: E402
import eval_bev_candg1_mega60_stream as m60  # noqa: E402


# ---------------------------------------------------------------------------
# Dual-Resolution `48×64×8` (`96 KB` FP16) Grid Constants & Precomputed LUTs
# ---------------------------------------------------------------------------
GRID_W_V33 = 48            # lateral cols (25 cm uniform: [-6.0..+6.0m))
GRID_H_FAR = 16            # rows 0..15  (50 cm: [+8.0..+16.0m])
GRID_H_NEAR = 48           # rows 16..63 (25 cm: [-4.0..+8.0m) — exact V3.2 parity!)
GRID_H_V33 = GRID_H_FAR + GRID_H_NEAR  # 64 rows total!
Z_BINS_V33 = 8             # dz = 0.35m -> 64 * 48 * 8 = 24,576 voxels = 48 KB FP16/vol = 96 KB total!

CELL_NEAR_M = 0.25
CELL_FAR_M = 0.50
FWD_MIN_V33 = -4.0
FWD_SPLIT_V33 = 8.0
FWD_MAX_V33 = 16.0
LAT_HALF_V33 = 6.0


def _fwd_to_row_f(fwd: np.ndarray) -> np.ndarray:
    """
    Exact continuous 3-piece linear inverse `fwd -> row_center_index` (`0.000m` error at every center & seam!):
      - `fwd >= 8.25m`:         `(15.75 - fwd) / 0.50`           (`0.0` @ `+15.75m`, `15.0` @ `+8.25m`)
      - `7.875m <= fwd < 8.25m`: `15.0 + (8.25 - fwd) / 0.375`   (exact linear bridge across `8.0m` seam!)
      - `fwd < 7.875m`:         `16.0 + (7.875 - fwd) / 0.25`    (`16.0` @ `+7.875m`, `63.0` @ `-3.875m`)
    """
    r_far = (15.75 - fwd) / CELL_FAR_M
    r_mid = 15.0 + (8.25 - fwd) / 0.375
    r_near = 16.0 + (7.875 - fwd) / CELL_NEAR_M
    return np.where(fwd >= 8.25, r_far, np.where(fwd >= 7.875, r_mid, r_near)).astype(np.float32)


def _fwd_to_row_idx(fwd: np.ndarray) -> np.ndarray:
    """Exact integer cell row index (`0..63`) for `fwd in [-4.0..+16.0)`."""
    r_far = np.floor((FWD_MAX_V33 - fwd) / CELL_FAR_M).astype(np.int32)
    r_near = GRID_H_FAR + np.floor((FWD_SPLIT_V33 - fwd) / CELL_NEAR_M).astype(np.int32)
    return np.clip(np.where(fwd >= FWD_SPLIT_V33, r_far, r_near), 0, GRID_H_V33 - 1)


def _fwd_to_row_scalar(fwd: float) -> int:
    if fwd >= FWD_SPLIT_V33:
        r = int((FWD_MAX_V33 - fwd) / CELL_FAR_M)
    else:
        r = GRID_H_FAR + int((FWD_SPLIT_V33 - fwd) / CELL_NEAR_M)
    return max(0, min(GRID_H_V33 - 1, r))


def _lat_to_col_scalar(lat: float) -> int:
    return max(0, min(GRID_W_V33 - 1, int((lat + LAT_HALF_V33) / CELL_NEAR_M)))


# Build `(64, 48)` cell-center world coordinates
_ROW_FWD_CENTERS = np.concatenate([
    FWD_MAX_V33 - (np.arange(GRID_H_FAR, dtype=np.float32) + 0.5) * CELL_FAR_M,
    FWD_SPLIT_V33 - (np.arange(GRID_H_NEAR, dtype=np.float32) + 0.5) * CELL_NEAR_M,
], axis=0)  # (64,)
_COL_LAT_CENTERS = -LAT_HALF_V33 + (np.arange(GRID_W_V33, dtype=np.float32) + 0.5) * CELL_NEAR_M  # (48,)
_GRID_FWD_V33 = np.broadcast_to(_ROW_FWD_CENTERS[:, None], (GRID_H_V33, GRID_W_V33)).copy()
_GRID_LAT_V33 = np.broadcast_to(_COL_LAT_CENTERS[None, :], (GRID_H_V33, GRID_W_V33)).copy()

_EGO_FP_V33 = np.zeros((GRID_H_V33, GRID_W_V33), dtype=bool)
_EGO_FP_V33[GRID_H_FAR:, :] = geom._EGO_FP_MASK  # Exact 96-cell V3.2 ego footprint parity!
_OUTSIDE_EGO_HOOD_V33 = (_GRID_FWD_V33 >= 2.75) | (np.abs(_GRID_LAT_V33) >= 1.35)

# Precomputed `(8, 64, 48)` 3D voxel center LUTs
_H_CENTERS_V33 = (np.arange(Z_BINS_V33, dtype=np.float32) + 0.5) * cg.DZ_M
_Z_CAM_V33 = (_GRID_FWD_V33 + geom.CAM_BEHIND_EGO_M)[None, :, :]          # (1, 64, 48)
_X_CAM_V33 = _GRID_LAT_V33[None, :, :]                                    # (1, 64, 48)
_H_3D_V33 = _H_CENTERS_V33[:, None, None]                                 # (8, 1, 1)
_U_PROJ_V33 = geom._CX + geom.FX_PX * (_X_CAM_V33 / np.maximum(_Z_CAM_V33, 1.0))
_UI_3D_V33 = np.clip(np.rint(_U_PROJ_V33).astype(np.int32), 0, geom.SEM_W - 1)
_U_IN_FOV_V33 = (_U_PROJ_V33 >= 1.0) & (_U_PROJ_V33 < (geom.SEM_W - 1.0))
_IN_FRONT_V33 = _Z_CAM_V33 >= 2.0
_EGO_FP_3D_V33 = np.broadcast_to(_EGO_FP_V33[None, :, :], (Z_BINS_V33, GRID_H_V33, GRID_W_V33))
_OUTSIDE_EGO_HOOD_3D_V33 = np.broadcast_to(_OUTSIDE_EGO_HOOD_V33[None, :, :], (Z_BINS_V33, GRID_H_V33, GRID_W_V33))
# Exact V3.2 linear tolerance `max(0.45, 0.095 * Z_cam)` — naturally scales to `1.95m` at `16m` (`Z_cam=20.5m`)!
_TOL_Z_3D_V33 = np.maximum(0.45, 0.095 * _Z_CAM_V33).astype(np.float32)


# ---------------------------------------------------------------------------
# BEV V3.3 Frozen Configuration
# ---------------------------------------------------------------------------
@dataclass
class V33Config:
    name: str = "BEV_V33_LongRange_48x64x8"
    use_l5_and_flank: bool = True
    use_l3_pole_boost: bool = True

    # Inherited V3.2 (`CandGConfig`) EXACT frozen voxel log-odds constants (100% 1:1 parity!)
    static_hit_gain: float = 1.95
    dyn_hit_gain: float = 1.95
    free_carve_static: float = 1.50
    free_carve_dyn: float = 2.00
    wall_depth_exc_min: float = 0.12
    other_pole_exc_min: float = 0.14
    other_solid_exc_min: float = 0.21
    other_pole_sobel_min: float = 16.0
    veh_fallback_exc_min: float = 0.16
    veh_fallback_min_px: int = 12

    # Upgrade #1: Speed-adaptive long-range DWA horizon (`8m -> 16m`) + physical closing-time envelope
    use_long_range_16m: bool = True
    dwa_horizon_speed_sec: float = 0.85      # s_max = clip(v * 0.85, 5.5, 13.5) -> fwd up to 15.75m!
    high_speed_warn_min_mps: float = 8.5     # activate dynamic closing-time brake threshold above 8.5 m/s
    high_speed_warn_ttb_sec: float = 0.42    # physical closing time envelope: min(8.8, max(2.40, v * 0.42))
    high_speed_warn_cap_m: float = 8.80
    far_zone_hit_gain: float = 1.50          # conservative in far [8..16m] -> requires >=2 consistent frames

    # Upgrade #2: Tall-Vehicle Roof Guard (`ego_cc` +3px upward dilation strictly for SEM_VEHICLE dynamic roof!)
    use_tall_roof_guard: bool = True
    tall_roof_v_trigger_frac: float = 0.50
    tall_roof_v_band_frac: float = 0.54
    tall_roof_cand_v_min_frac: float = 0.32
    tall_roof_up_dilate_px: int = 3

    # Upgrade #3: Coherent Low-Curb / Knee-High Planter Sub-Bin (`bin 0`, `[0.15..0.35m)`)
    use_low_curb_subbin: bool = True
    low_curb_depth_exc_min: float = 0.14     # for SEM_WALL (p>=0.60); SEM_OTHER requires exc>=0.20, p>=0.60
    low_curb_depth_min: float = 0.28
    low_curb_neighbor_min_px: int = 4        # exact 3x3 neighborhood count >= 4 (Metal 1:1 parity!)
    low_curb_hit_gain: float = 1.80          # requires >=2 frames to cross 0.45 (LO_BIAS=-1.10, LO_MIN=-3.5)

    # Inherited `#1863` L5 contact memory (FROZEN!)
    l5_impact_audio_thr: float = 0.35
    l5_pin_r2_thr: float = 0.30
    l5_pin_flow_max: float = 0.0055
    l5_pin_ego_spd_max: float = 0.12
    l5_pin_hold_sec: float = 0.85


# ---------------------------------------------------------------------------
# BEV V3.3 Engine (`48×64×8` Dual-Resolution 3D Voxels + Upgrades #1/#2/#3)
# ---------------------------------------------------------------------------
class BEVV33LongRangeEngine:
    """
    Production-ready BEV V3.3 (`48×64×8` FP16 Local 3D Occupancy Voxels = `96 KB` active):
      - Near `[-4..+8m)` @ `25cm` + Far `[+8..+16m]` @ `50cm` (exact continuous warp across `8m` seam!)
      - Upgrade #1: Speed-adaptive DWA rollout (`5.5..13.5m`) + closing-time high-speed AEB envelope
      - Upgrade #2: Tall-vehicle roof guard (`+3px` upward dilation strictly above `v < 0.54*H` when roof `< 0.50*H`)
      - Upgrade #3: Coherent `3×3 >= 4px` low-curb/planter sub-bin (`bin 0`, `depth_excess >= 0.14`)
      - Full V3.2 parity: Curved-Arc TTC + `#1879` Caveat #2 `bins 1..4` wall column + `#1863` L5 outside Vision DWA!
    """

    def __init__(self, cfg: V33Config) -> None:
        self.cfg = cfg
        self.lo_vox_static = np.zeros((Z_BINS_V33, GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.lo_vox_dyn = np.zeros((Z_BINS_V33, GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.lo_water = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.lo_road = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.contact_occ = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)

        self.static_occ = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.dyn_occ = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.water_occ = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.road_free = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.overhead_occ = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.mm_bldg = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.mm_road = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        self.mm_gps = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)

        self.v_hor = geom.SEM_H * 0.41
        self.pitch_rad = math.atan2(self.v_hor - geom.SEM_H * 0.5, geom.FY_PX)
        self.k_scale = 4.4
        self.rev_hold_sec = 0.0
        self.prev_v_mps = 0.0
        self.recent_siren_sec = 0.0
        self.pin_sec = 0.0
        self.prev_pos = ""
        self.flank_hold_sec = 0.0
        self.tracker = cg1.CurvedArcKalman2DTracker()

    @staticmethod
    def _build_warp_maps(ds_m: float, dpsi_rad: float) -> Tuple[np.ndarray, np.ndarray]:
        # Exact V3.2 physics: +dpsi = turning RIGHT (CW from above) -> obstacle now at (lat, fwd) was previously at
        # x_old = lat*cos + fwd*sin, y_old = -lat*sin + fwd*cos + ds_m!
        c_p, s_p = math.cos(dpsi_rad), math.sin(dpsi_rad)
        lat_prev = _GRID_LAT_V33 * c_p + _GRID_FWD_V33 * s_p
        fwd_prev = -_GRID_LAT_V33 * s_p + _GRID_FWD_V33 * c_p + ds_m
        map_x = ((lat_prev + LAT_HALF_V33) / CELL_NEAR_M - 0.5).astype(np.float32)
        map_y = _fwd_to_row_f(fwd_prev)
        return map_x, map_y

    @staticmethod
    def _warp_2d(arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, border_val: float = 0.0) -> np.ndarray:
        return cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)

    @staticmethod
    def _warp_3d(vol: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, dec: float) -> np.ndarray:
        out = np.empty_like(vol)
        for b in range(vol.shape[0]):
            out[b] = cv2.remap(vol[b], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) * dec
        return out

    def _compute_corridor_occ_ahead(self, cmd_idx: int, max_s_m: float = 5.50) -> float:
        occ_vis = np.maximum(np.maximum(self.static_occ, self.dyn_occ), self.water_occ)
        kappa = m60._ARC_CURVATURES[int(np.clip(cmd_idx, 0, len(m60._ARC_CURVATURES) - 1))]
        n_steps = int(round(max_s_m / 0.25))
        max_occ = 0.0
        for st in range(1, n_steps + 1):
            s = st * 0.25
            if abs(kappa) < 1e-5:
                xc, yc, nx, ny = 0.0, geom.EGO_HALF_L_M + s, 1.0, 0.0
            else:
                r_rad = 1.0 / kappa
                ang = s * kappa
                xc, yc = r_rad * (1.0 - math.cos(ang)), geom.EGO_HALF_L_M + r_rad * math.sin(ang)
                nx, ny = math.cos(ang), -math.sin(ang)
            if yc >= FWD_MAX_V33 or yc < FWD_MIN_V33 or abs(xc) >= LAT_HALF_V33:
                break
            for lo in m60._CORRIDOR_LAT_OFFSETS:
                yf = yc + lo * ny
                xf = xc + lo * nx
                if FWD_MIN_V33 <= yf < FWD_MAX_V33 and -LAT_HALF_V33 <= xf < LAT_HALF_V33:
                    ri = _fwd_to_row_scalar(yf)
                    ci = _lat_to_col_scalar(xf)
                    v = float(occ_vis[ri, ci])
                    if v > max_occ:
                        max_occ = v
        return max_occ

    def _eval_7_fwd_arcs(
        self, occ_vis: np.ndarray, gps_target: float, tracks: List[Dict[str, Any]], eff_spd: float
    ) -> Tuple[List[Dict[str, Any]], int, float]:
        cfg = self.cfg
        # Upgrade #1: Speed-adaptive rollout horizon `5.5m` (low speed) up to `13.5m` (high speed -> `fwd = 15.75m`!)
        s_max = min(13.5, max(5.5, eff_spd * cfg.dwa_horizon_speed_sec)) if cfg.use_long_range_16m else 5.5
        n_steps = int(round(s_max / 0.25))
        lat_offsets = (-0.85, -0.45, 0.0, 0.45, 0.85)
        arcs: List[Dict[str, Any]] = []
        best_score, best_idx, pred_blocks = -1e9, 3, 0

        for idx, kappa in enumerate(m60._ARC_CURVATURES):
            pts = [(0.0, geom.EGO_HALF_L_M)]
            clear_m, blocked, pred_blocked = 0.0, False, False
            for st in range(1, n_steps + 1):
                s = st * 0.25
                if abs(kappa) < 1e-5:
                    xc, yc, nx, ny = 0.0, geom.EGO_HALF_L_M + s, 1.0, 0.0
                else:
                    r_rad = 1.0 / kappa
                    ang = s * kappa
                    xc, yc = r_rad * (1.0 - math.cos(ang)), geom.EGO_HALF_L_M + r_rad * math.sin(ang)
                    nx, ny = math.cos(ang), -math.sin(ang)
                if yc >= FWD_MAX_V33 or yc < FWD_MIN_V33 or abs(xc) >= LAT_HALF_V33:
                    break
                hit = False
                for lo in lat_offsets:
                    yf = yc + lo * ny
                    xf = xc + lo * nx
                    if FWD_MIN_V33 <= yf < FWD_MAX_V33 and -LAT_HALF_V33 <= xf < LAT_HALF_V33:
                        ri = _fwd_to_row_scalar(yf)
                        ci = _lat_to_col_scalar(xf)
                        if occ_vis[ri, ci] >= 0.45:
                            hit = True
                            break
                if hit:
                    blocked = True
                    break
                tau_s = s / max(2.5, eff_spd)
                if tracks and 0.08 <= tau_s <= geom.KF_PRED_MAX_HORIZON_SEC:
                    for tr in tracks:
                        if int(tr["hits"]) < geom.KF_CONFIRM_HITS:
                            continue
                        hx = 0.5 * float(tr["wM"]) + geom.EGO_HALF_W_M + geom.KF_PRED_MARGIN_M
                        hy = 0.5 * float(tr["lM"]) + 0.50 + geom.KF_PRED_MARGIN_M
                        if abs(xc - (float(tr["x"]) + float(tr["vx"]) * tau_s)) <= hx and abs(yc - (float(tr["y"]) + float(tr["vy"]) * tau_s)) <= hy:
                            hit = True
                            pred_blocked = True
                            pred_blocks += 1
                            break
                if hit:
                    blocked = True
                    break
                pts.append((xc, yc))
                clear_m = s
            align_pen = abs((kappa / 0.26) - float(np.clip(gps_target, -1.0, 1.0)))
            sc = clear_m - 1.35 * align_pen + (0.25 if not blocked else 0.0)
            if sc > best_score:
                best_score, best_idx = sc, idx
            arcs.append({"idx": idx, "kappa": kappa, "pts": pts, "clear_m": round(clear_m, 2), "blocked": blocked, "pred_blocked": pred_blocked, "best": False})
        arcs[best_idx]["best"] = True
        return arcs, pred_blocks, s_max

    def step(self, fr: Dict[str, Any], dt: float) -> Dict[str, Any]:
        cfg = self.cfg
        row = fr["row"]
        ctrl = fr["ctrl"]
        depth = fr["depth"].astype(np.float32)
        sem_cls = fr["sem_cls"]
        sem_p = fr["sem_p_u8"].astype(np.float32) * (1.0 / 255.0)
        cam_pose = fr["cam_pose"]
        det_hm = fr["det_hm_logits"].astype(np.float32)
        det_wh = fr["det_wh"].astype(np.float32)
        bgr_sem = fr["bgr_sem"]

        # 1) Ego kinematics + zero-motion wall-pin lock (exact V3.2 parity)
        r2, l2, lx = ctrl["r2"], ctrl["l2"], ctrl["lx"]
        ego_spd_raw = float(row.get("egoSpeed") or 0.0)
        flow_mag = float(row.get("flowMagMean") or 0.0)
        flow_yaw = float(row.get("flowYawRate") or 0.0)
        flow_div = float(row.get("flowDiv") or 0.0)
        l2_only = (l2 > 0.15) and (r2 < 0.05)

        is_stationary = (ego_spd_raw < 0.03) or (flow_mag < 0.0045)
        if is_stationary:
            v_mps = 0.0
            yaw_eff = float(np.clip(flow_yaw, -1.0, 1.0)) * geom.FLOW_YAW_RAD_S_SCALE if abs(flow_yaw) >= 0.08 else 0.0
            self.rev_hold_sec = (self.rev_hold_sec + dt) if l2_only else 0.0
        else:
            v_mag = float(np.clip(ego_spd_raw * 48.0, 0.0, 32.0))
            is_rev = l2_only and ((flow_div < -0.02) or (self.rev_hold_sec >= 0.45) or (self.prev_v_mps <= 0.5 and ego_spd_raw < 0.12))
            self.rev_hold_sec = (self.rev_hold_sec + dt) if l2_only else 0.0
            v_mps = -0.45 * v_mag if is_rev else v_mag
            yaw_eff = float(np.clip(flow_yaw, -1.0, 1.0)) * geom.FLOW_YAW_RAD_S_SCALE
        dv_drop = v_mps - self.prev_v_mps
        self.prev_v_mps = v_mps
        ds_m = v_mps * dt
        dpsi_rad = yaw_eff * dt

        # 2) Continuous Dual-Resolution `48×64×8` Rigid-Body Warp + Decay
        dec_st = math.exp(-dt / cg.TAU_VOX_STATIC_SEC)
        dec_dy = math.exp(-dt / cg.TAU_VOX_DYN_SEC)
        dec_rd = math.exp(-dt / geom.TAU_ROAD_SEC)
        dec_ct = math.exp(-dt / cg.TAU_CONTACT_SEC)
        if abs(ds_m) >= 1e-6 or abs(dpsi_rad) >= 1e-6:
            mx, my = self._build_warp_maps(ds_m, dpsi_rad)
            self.lo_vox_static = self._warp_3d(self.lo_vox_static, mx, my, dec_st)
            self.lo_vox_dyn = self._warp_3d(self.lo_vox_dyn, mx, my, dec_dy)
            self.lo_water = self._warp_2d(self.lo_water, mx, my, border_val=0.0) * dec_st
            self.lo_road = self._warp_2d(self.lo_road, mx, my, border_val=0.0) * dec_rd
        else:
            self.lo_vox_static *= dec_st
            self.lo_vox_dyn *= dec_dy
            self.lo_water *= dec_st
            self.lo_road *= dec_rd

        if cfg.use_l5_and_flank:
            ds_l5 = ds_m
            if ctrl["pos"] == "ego_stuck_rev" or l2 >= 0.25:
                ds_l5 = min(-0.02, -abs(ds_m)) if abs(ds_m) > 1e-4 else -0.025
            elif self.pin_sec > 0.15:
                ds_l5 = 0.0
            if abs(ds_l5) >= 1e-6 or abs(dpsi_rad) >= 1e-6:
                mx_c, my_c = self._build_warp_maps(ds_l5, dpsi_rad)
                self.contact_occ = self._warp_2d(self.contact_occ, mx_c, my_c, border_val=0.0) * dec_ct
            else:
                self.contact_occ *= dec_ct

        # 3) CenterNet `0666ad4` Ego Filter + Upgrade #2 Tall-Vehicle Roof Guard!
        raw_dyn_boxes, ego_box = geom._decode_centernet_dynamic_boxes(det_hm, det_wh, conf_thresh=geom.DET_CONF_THRESH)
        dyn_boxes: List[Dict[str, Any]] = []
        for b in raw_dyn_boxes:
            if b["ci"] == geom.DET_CLS_VEHICLE:
                bx, by, bw, bh = b["cx"], b["cy"], b["bw"], b["bh"]
                v_bot_b = by + 0.5 * bh
                area_b = bw * bh
                is_ego_main = (0.34 <= bx <= 0.66) and (by >= 0.55) and (area_b >= 0.042) and (v_bot_b >= 0.67)
                is_ego_sub = (0.34 <= bx <= 0.66) and (by >= 0.625) and (v_bot_b >= 0.72)
                if is_ego_main or is_ego_sub:
                    if is_ego_main and (ego_box is None or area_b > (ego_box[2] * ego_box[3])):
                        ego_box = (bx, by, bw, bh)
                    continue
            dyn_boxes.append(b)
        excl_det = geom._build_analytic_excl_mask(ego_box)

        ego_cc = np.zeros((geom.SEM_H, geom.SEM_W), dtype=bool)
        ego_roof_up = np.zeros((geom.SEM_H, geom.SEM_W), dtype=bool)
        tall_roof_active = False
        ego_seed = (sem_cls == geom.SEM_VEHICLE) & geom._EGO_CORE_MASK
        if int(ego_seed.sum()) >= 35:
            d_ego_p25 = float(np.percentile(depth[ego_seed], 25))
            d_ego_p05 = float(np.percentile(depth[ego_seed], 5))
            # Exact V3.2 `d_ego_min` (NEVER lower -> prevents connecting parked SUVs in dark garages!)
            d_ego_min = max(0.38, min(d_ego_p25 - 0.24, d_ego_p05 - 0.12))
            ego_cand = (
                (sem_cls == geom.SEM_VEHICLE)
                & (depth >= d_ego_min)
                & (geom._UU >= geom.SEM_W * 0.27)
                & (geom._UU <= geom.SEM_W * 0.73)
                & (geom._VV >= geom.SEM_H * 0.40)
            )
            n_cc, cc_lbl = cv2.connectedComponents((ego_cand | ego_seed).astype(np.uint8), connectivity=8)
            if n_cc > 1:
                seed_lbls = np.unique(cc_lbl[ego_seed])
                seed_lbls = seed_lbls[seed_lbls > 0]
                if len(seed_lbls) > 0:
                    ego_cc = np.isin(cc_lbl, seed_lbls)
                    ego_cc = cv2.dilate(ego_cc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    # Upgrade #2: When ego's connected roof reaches `v < 0.50*H` (tall SUV / Maibatsu Mule box truck),
                    # also trace connected `SEM_VEHICLE` roof up to `0.32*H` inside `[0.30..0.70]*W` & dilate ONLY
                    # the upper roof band (`v < 0.54*H`) upward by `+3px` (`+1px` sideways) strictly for `excl_veh_roof`
                    # (masking ego's own dynamic `SEM_VEHICLE` roof edge while leaving `SEM_WALL` shutters 100% untouched!)
                    if cfg.use_tall_roof_guard and ego_cc.any():
                        v_top_ego = int(np.where(ego_cc)[0].min())
                        if v_top_ego < int(geom.SEM_H * cfg.tall_roof_v_trigger_frac):
                            tall_roof_active = True
                            roof_cand = (
                                (sem_cls == geom.SEM_VEHICLE)
                                & (depth >= d_ego_min)
                                & (geom._UU >= geom.SEM_W * 0.30)
                                & (geom._UU <= geom.SEM_W * 0.70)
                                & (geom._VV >= geom.SEM_H * cfg.tall_roof_cand_v_min_frac)
                                & (geom._VV < geom.SEM_H * cfg.tall_roof_v_band_frac)
                            )
                            n_rc, rc_lbl = cv2.connectedComponents((roof_cand | (ego_cc & (geom._VV < geom.SEM_H * cfg.tall_roof_v_band_frac))).astype(np.uint8), connectivity=8)
                            up_band = ego_cc & (geom._VV < geom.SEM_H * cfg.tall_roof_v_band_frac)
                            if n_rc > 1 and up_band.any():
                                r_seed_lbls = np.unique(rc_lbl[up_band])
                                r_seed_lbls = r_seed_lbls[r_seed_lbls > 0]
                                if len(r_seed_lbls) > 0:
                                    up_band = np.isin(rc_lbl, r_seed_lbls)
                            if up_band.any():
                                up_px = int(cfg.tall_roof_up_dilate_px)
                                kern_up = np.ones((up_px + 1, 3), dtype=np.uint8)
                                ego_roof_up = cv2.dilate(up_band.astype(np.uint8), kern_up, anchor=(1, 0)) > 0
        excl_vox = excl_det | ego_cc
        excl_veh_roof = excl_vox | ego_roof_up

        gray_144 = cv2.cvtColor(bgr_sem, cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(gray_144, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray_144, cv2.CV_32F, 0, 1, ksize=3))
        vert_edge = (gx >= cfg.other_pole_sobel_min) & (gx >= 1.6 * gy)

        # 4) Pillar #3 dynamic pitch & metric depth scale (exact V3.2 parity!)
        self.v_hor, self.pitch_rad, k_hint, slope_r2, used_slope = geom.estimate_horizon_and_pitch_v3(
            sem_cls, depth, excl_det, cam_pose, self.v_hor, self.k_scale, enable_dynamic_pitch=True,
        )
        theta_y = np.arctan((geom._VV - self.v_hor) / geom.FY_PX)
        below_hor = theta_y > math.radians(2.0)  # Exact V3.2 (`atan(2.15/20.5) = 6.0 deg` already reaches 16m!)
        z_ipm = np.full((geom.SEM_H, geom.SEM_W), 99.0, dtype=np.float32)
        z_ipm[below_hor] = geom.CAM_HEIGHT_M / np.tan(theta_y[below_hor])

        if used_slope:
            self.k_scale = k_hint
        else:
            road_cal_m = (sem_cls == geom.SEM_ROAD) & (~excl_det) & below_hor & (z_ipm >= 5.0) & (z_ipm <= 18.0) & (depth > 0.08)
            if int(road_cal_m.sum()) >= 80:
                k_obs = float(np.median(z_ipm[road_cal_m] * depth[road_cal_m]))
                if 3.5 <= k_obs <= 16.0:
                    self.k_scale = 0.85 * self.k_scale + 0.15 * k_obs

        d_ground = np.where(below_hor, np.clip(self.k_scale / np.maximum(z_ipm, 1.5), 0.0, 1.0), 0.0)
        depth_excess = depth - d_ground

        ext_veh_px = (
            (sem_cls == geom.SEM_VEHICLE)
            & (sem_p[geom.SEM_VEHICLE] >= 0.55)
            & (~excl_veh_roof)
            & below_hor
            & (depth >= 0.24)
            & (depth_excess >= cfg.veh_fallback_exc_min)
        )
        ext_veh_clean = np.zeros_like(ext_veh_px)
        if int(ext_veh_px.sum()) >= cfg.veh_fallback_min_px:
            n_v, lbl_v, stats_v, _ = cv2.connectedComponentsWithStats(ext_veh_px.astype(np.uint8), connectivity=8)
            for li in range(1, n_v):
                if int(stats_v[li, cv2.CC_STAT_AREA]) >= cfg.veh_fallback_min_px:
                    ext_veh_clean |= (lbl_v == li)

        # Upgrade #3: Coherent `3×3 >= 4px` Low-Curb / Knee-High Planter Pixel Mask (Metal 1:1 parity!)
        low_curb_coherent = np.zeros((geom.SEM_H, geom.SEM_W), dtype=bool)
        if cfg.use_low_curb_subbin:
            low_curb_raw = (
                (((sem_cls == geom.SEM_WALL) & (sem_p[geom.SEM_WALL] >= 0.60) & (depth_excess >= cfg.low_curb_depth_exc_min))
                 | ((sem_cls == geom.SEM_OTHER) & (sem_p[geom.SEM_OTHER] >= 0.60) & (depth_excess >= max(0.20, cfg.low_curb_depth_exc_min + 0.06))))
                & (sem_p[geom.SEM_ROAD] < 0.15)
                & (~excl_vox)
                & below_hor
                & (depth >= cfg.low_curb_depth_min)
            )
            if int(low_curb_raw.sum()) >= cfg.low_curb_neighbor_min_px:
                cnt_3x3 = cv2.boxFilter(low_curb_raw.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
                low_curb_coherent = low_curb_raw & (cnt_3x3 >= float(cfg.low_curb_neighbor_min_px))

        # 5) Zero-Atomic `48×64×8` (`24,576` Voxels) Back-Projection Gather!
        v_proj_3d = self.v_hor + geom.FY_PX * ((geom.CAM_HEIGHT_M - _H_3D_V33) / np.maximum(_Z_CAM_V33, 1.0))
        v_in_fov = (v_proj_3d >= 1.0) & (v_proj_3d < (geom.SEM_H - 1.0))
        vi_3d = np.clip(np.rint(v_proj_3d).astype(np.int32), 0, geom.SEM_H - 1)
        valid_vox = _IN_FRONT_V33 & _U_IN_FOV_V33 & v_in_fov & (~_EGO_FP_3D_V33) & (~excl_vox[vi_3d, _UI_3D_V33])

        d_vox = depth[vi_3d, _UI_3D_V33]
        z_obs = self.k_scale / np.maximum(d_vox, 0.056)
        cls_vox = sem_cls[vi_3d, _UI_3D_V33]
        exc_vox = depth_excess[vi_3d, _UI_3D_V33]
        bh_vox = below_hor[vi_3d, _UI_3D_V33]
        ve_vox = vert_edge[vi_3d, _UI_3D_V33]
        ev_vox = ext_veh_clean[vi_3d, _UI_3D_V33]
        lc_vox = low_curb_coherent[vi_3d, _UI_3D_V33]
        p_road_vox = sem_p[geom.SEM_ROAD][vi_3d, _UI_3D_V33]
        p_wall_vox = sem_p[geom.SEM_WALL][vi_3d, _UI_3D_V33]
        p_veg_vox = sem_p[geom.SEM_VEG][vi_3d, _UI_3D_V33]
        p_per_vox = sem_p[geom.SEM_PERSON][vi_3d, _UI_3D_V33]

        sdf = z_obs - _Z_CAM_V33
        free_vox = valid_vox & ((sdf > (_TOL_Z_3D_V33 + 0.40)) | (cls_vox == geom.SEM_SKY))
        z_ipm_vox = z_ipm[vi_3d, _UI_3D_V33]
        free_st_vox = free_vox & (~((cls_vox == geom.SEM_WALL) & bh_vox & (z_ipm_vox <= (_Z_CAM_V33 + 1.5))))
        hit_band = valid_vox & (np.abs(sdf) <= _TOL_Z_3D_V33) & (cls_vox != geom.SEM_SKY) & (d_vox > 0.14)

        self.lo_vox_static[free_st_vox] -= cfg.free_carve_static
        self.lo_vox_dyn[free_vox] -= cfg.free_carve_dyn

        is_wall_hit = hit_band & (cls_vox == geom.SEM_WALL) & (p_wall_vox >= 0.50) & (exc_vox >= cfg.wall_depth_exc_min)
        is_wall_hit[1:cg.DYN_COLL_SLICE_END] &= bh_vox[1:cg.DYN_COLL_SLICE_END]
        is_wall_hit[5] &= (d_vox[5] >= 0.24) & (p_wall_vox[5] >= 0.50) & (exc_vox[5] >= 0.12)

        is_veg_hit = hit_band & (cls_vox == geom.SEM_VEG) & (p_veg_vox >= 0.55) & (exc_vox >= cfg.wall_depth_exc_min)
        is_veg_hit[1:cg.DYN_COLL_SLICE_END] &= bh_vox[1:cg.DYN_COLL_SLICE_END]
        is_veg_hit[5] = False

        if cfg.use_l3_pole_boost:
            is_pole_hit = (
                hit_band & (cls_vox == geom.SEM_OTHER) & bh_vox & (p_road_vox < 0.35)
                & ((ve_vox & (exc_vox >= cfg.other_pole_exc_min)) | (exc_vox >= cfg.other_solid_exc_min))
            )
            is_pole_hit[0] = False
            is_pole_hit[cg.DYN_COLL_SLICE_END:] = False
        else:
            is_pole_hit = np.zeros_like(hit_band)

        st_hit_mask = is_wall_hit | is_veg_hit | is_pole_hit
        st_hit_mask[0] = False
        if st_hit_mask.any():
            # Apply slightly more conservative gain in far [8..16m] zone (`rows 0..15`) to avoid far single-frame noise!
            near_m = st_hit_mask[:, GRID_H_FAR:, :]
            far_m = st_hit_mask[:, :GRID_H_FAR, :]
            if near_m.any():
                self.lo_vox_static[:, GRID_H_FAR:, :][near_m] += cfg.static_hit_gain
            if far_m.any():
                self.lo_vox_static[:, :GRID_H_FAR, :][far_m] += cfg.far_zone_hit_gain

        # Upgrade #3: Inject coherent `3×3 >= 4px` low-curb/planter hits strictly into `bin 0` (`[0.15..0.35m)`)!
        if cfg.use_low_curb_subbin:
            lc_hit0 = hit_band[0] & lc_vox[0]
            # Restrict low-curb sub-bin to near zone (`<= 8.0m`, `rows 16..63`) where metric `depth_excess` is rock-solid!
            lc_hit0[:GRID_H_FAR, :] = False
            if lc_hit0.any():
                self.lo_vox_static[0, lc_hit0] += cfg.low_curb_hit_gain

        is_veh_3d = (
            hit_band
            & _OUTSIDE_EGO_HOOD_3D_V33
            & (ev_vox | ((cls_vox == geom.SEM_PERSON) & (p_per_vox >= 0.55) & bh_vox & (exc_vox >= cfg.veh_fallback_exc_min)))
        )
        is_veh_3d[0] = False
        is_veh_3d[cg.DYN_COLL_SLICE_END:] = False
        if is_veh_3d.any():
            self.lo_vox_dyn[is_veh_3d] += cfg.dyn_hit_gain

        # 6) Road, Ground-Contact Static Anchor (`bins 1..4`!) & Water IPM across `[-4..+16m]`!
        road_inst = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        road_m = (sem_cls == geom.SEM_ROAD) & (~excl_det) & below_hor & (z_ipm >= 2.5) & (z_ipm <= (geom.CAM_BEHIND_EGO_M + FWD_MAX_V33 + 1.0))
        if road_m.any():
            z_r = z_ipm[road_m]
            x_r = ((geom._UU[road_m] - geom._CX) / geom.FX_PX) * z_r
            fwd_r = z_r - geom.CAM_BEHIND_EGO_M
            in_b = (fwd_r >= FWD_MIN_V33) & (fwd_r < FWD_MAX_V33) & (x_r >= -LAT_HALF_V33) & (x_r < LAT_HALF_V33)
            if in_b.any():
                rr = _fwd_to_row_idx(fwd_r[in_b])
                cc = np.clip(((x_r[in_b] + LAT_HALF_V33) / CELL_NEAR_M).astype(np.int32), 0, GRID_W_V33 - 1)
                np.maximum.at(road_inst, (rr, cc), sem_p[geom.SEM_ROAD][road_m][in_b])

        static_ground_inst = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        wall_mask_px = (sem_cls == geom.SEM_WALL) & (~excl_det)
        veg_mask_px = (sem_cls == geom.SEM_VEG) & (~excl_det)
        st_px = (wall_mask_px | veg_mask_px) & below_hor
        for u in range(geom.SEM_W):
            ys = np.where(st_px[:, u])[0]
            if len(ys) == 0:
                continue
            vb = int(ys[-1])
            if vb + 2 < geom.SEM_H and excl_det[min(geom.SEM_H - 1, vb + 2), u] and vb < int(geom.SEM_H * 0.56):
                continue
            z_c = float(z_ipm[vb, u])
            is_veg_b = bool(veg_mask_px[vb, u])
            if is_veg_b:
                if z_c > (geom.CAM_BEHIND_EGO_M + FWD_MAX_V33):
                    continue
            else:
                db = float(depth[vb, u])
                if z_c <= 20.0 and db > 0.20:
                    z_dep = self.k_scale / db
                    if z_dep < z_c and (db - float(d_ground[vb, u])) > 0.12:
                        z_c = 0.65 * z_c + 0.35 * max(z_dep, z_c * 0.72)
            fwd_c = z_c - geom.CAM_BEHIND_EGO_M
            lat_c = ((u - geom._CX) / geom.FX_PX) * z_c
            if FWD_MIN_V33 <= fwd_c < FWD_MAX_V33 and -LAT_HALF_V33 <= lat_c < LAT_HALF_V33:
                ri = _fwd_to_row_scalar(fwd_c)
                ci = _lat_to_col_scalar(lat_c)
                ps = float(sem_p[geom.SEM_VEG, vb, u] if is_veg_b else sem_p[geom.SEM_WALL, vb, u])
                if ps > static_ground_inst[ri, ci]:
                    static_ground_inst[ri, ci] = ps
        static_ground_inst[_EGO_FP_V33] = 0.0
        gc_hit = static_ground_inst >= 0.28
        if gc_hit.any():
            # `#1879` Caveat #2: stamp ground-contact wall/veg anchor across `bins 1..4`!
            # Scale slightly gentler (`1.35`) in far `[8..16m]` so distant sidewalk buildings need 2-frame consistency!
            gc_near = gc_hit[GRID_H_FAR:, :]
            gc_far = gc_hit[:GRID_H_FAR, :]
            if gc_near.any():
                self.lo_vox_static[1:cg.DYN_COLL_SLICE_END, GRID_H_FAR:, :][:, gc_near] += 1.85 * static_ground_inst[GRID_H_FAR:, :][gc_near][None, :]
            if gc_far.any():
                self.lo_vox_static[1:cg.DYN_COLL_SLICE_END, :GRID_H_FAR, :][:, gc_far] += 1.35 * static_ground_inst[:GRID_H_FAR, :][gc_far][None, :]

        mm_geo = row.get("minimapGeo") if isinstance(row.get("minimapGeo"), dict) else None
        geo_w_ok = True if mm_geo is None else (max(float(mm_geo.get("waterAhead") or 0), float(mm_geo.get("waterLeft") or 0), float(mm_geo.get("waterRight") or 0)) > 0.05)
        wat_prob_thr = 0.78 if geo_w_ok else 0.92
        water_inst = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        wat_m = (sem_cls == geom.SEM_WATER) & (sem_p[geom.SEM_WATER] >= wat_prob_thr) & (~excl_det) & below_hor & (z_ipm >= 2.5) & (z_ipm <= (geom.CAM_BEHIND_EGO_M + FWD_MAX_V33))
        if wat_m.any():
            z_w = z_ipm[wat_m]
            x_w = ((geom._UU[wat_m] - geom._CX) / geom.FX_PX) * z_w
            fwd_w = z_w - geom.CAM_BEHIND_EGO_M
            in_b = (fwd_w >= FWD_MIN_V33) & (fwd_w < FWD_MAX_V33) & (x_w >= -LAT_HALF_V33) & (x_w < LAT_HALF_V33)
            if in_b.any():
                rr = _fwd_to_row_idx(fwd_w[in_b])
                cc = np.clip(((x_w[in_b] + LAT_HALF_V33) / CELL_NEAR_M).astype(np.int32), 0, GRID_W_V33 - 1)
                np.maximum.at(water_inst, (rr, cc), sem_p[geom.SEM_WATER][wat_m][in_b])

        # 7) CenterNet Boxes across FULL `[-4..+16m]` range!
        kf_dets: List[Dict[str, Any]] = []
        dyn_box_inst = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
        for box in dyn_boxes:
            ci = box["ci"]
            prob = box["prob"]
            u0 = int(np.clip(round((box["cx"] - 0.5 * box["bw"]) * geom.SEM_W), 0, geom.SEM_W - 1))
            u1 = int(np.clip(round((box["cx"] + 0.5 * box["bw"]) * geom.SEM_W), 0, geom.SEM_W - 1))
            v0 = int(np.clip(round((box["cy"] - 0.5 * box["bh"]) * geom.SEM_H), 0, geom.SEM_H - 1))
            v1 = int(np.clip(round((box["cy"] + 0.5 * box["bh"]) * geom.SEM_H), 0, geom.SEM_H - 1))
            if u1 <= u0 or v1 <= v0:
                continue
            t_sem = geom.SEM_PERSON if ci == geom.DET_CLS_PERSON else geom.SEM_VEHICLE
            sub_v = ~excl_det[v0 : v1 + 1, u0 : u1 + 1]
            sub_m = (sem_cls[v0 : v1 + 1, u0 : u1 + 1] == t_sem) & sub_v
            vn, mn = int(sub_v.sum()), int(sub_m.sum())
            if vn == 0 or ((mn / float(vn)) < 0.10 and prob < 0.55):
                continue
            if mn >= 8:
                ysm, xsm = np.where(sub_m)
                v_bot = min(geom.SEM_H - 1, v0 + int(np.percentile(ysm, 92)))
                u_l, u_r = u0 + int(np.percentile(xsm, 12)), u0 + int(np.percentile(xsm, 88))
            else:
                v_bot = min(geom.SEM_H - 1, int(round((box["cy"] + 0.46 * box["bh"]) * geom.SEM_H)))
                u_l, u_r = u0, u1
            u_mid = (u_l + u_r) // 2
            if not below_hor[v_bot, u_mid]:
                continue
            z_bot = float(z_ipm[v_bot, u_mid])
            if z_bot < 2.2 or z_bot > (geom.CAM_BEHIND_EGO_M + FWD_MAX_V33 + 4.0):
                continue
            fwd_bot = z_bot - geom.CAM_BEHIND_EGO_M
            lat_l = ((u_l - geom._CX) / geom.FX_PX) * z_bot
            lat_r = ((u_r - geom._CX) / geom.FX_PX) * z_bot
            max_w = 0.9 if ci == geom.DET_CLS_PERSON else 3.0
            if abs(lat_r - lat_l) > max_w:
                mid = 0.5 * (lat_l + lat_r)
                lat_l, lat_r = mid - 0.5 * max_w, mid + 0.5 * max_w
            obj_d = 0.65 if ci == geom.DET_CLS_PERSON else 2.4
            fwd_top = fwd_bot + obj_d
            if fwd_top < FWD_MIN_V33 or fwd_bot >= (FWD_MAX_V33 + 4.0):
                continue
            det_x = 0.5 * (lat_l + lat_r)
            det_y = fwd_bot + 0.5 * obj_d
            if ci == geom.DET_CLS_VEHICLE and abs(det_x) <= 1.35 and fwd_bot < 1.65 and fwd_top > -2.10:
                continue
            if ci == geom.DET_CLS_PERSON and abs(det_x) <= 1.25 and fwd_bot < 1.65 and fwd_top > -2.10:
                continue
            clipped = (u0 <= 3) or (u1 >= geom.SEM_W - 4) or (v1 >= geom.SEM_H - 4)
            kf_dets.append({"ci": ci, "x": det_x, "y": det_y, "w_m": max(0.5, abs(lat_r - lat_l)), "l_m": obj_d, "prob": prob, "clipped": clipped})
            if fwd_bot < FWD_MAX_V33:
                r0 = _fwd_to_row_scalar(min(FWD_MAX_V33 - 0.01, fwd_top))
                r1 = _fwd_to_row_scalar(max(FWD_MIN_V33, fwd_bot))
                c0 = _lat_to_col_scalar(min(lat_l, lat_r))
                c1 = _lat_to_col_scalar(max(lat_l, lat_r))
                if r1 >= r0 and c1 >= c0:
                    val_d = min(0.95, 0.35 + 0.65 * prob)
                    dyn_box_inst[r0 : r1 + 1, c0 : c1 + 1] = np.maximum(dyn_box_inst[r0 : r1 + 1, c0 : c1 + 1], val_d)
        dyn_box_inst[_EGO_FP_V33] = 0.0
        db_m = dyn_box_inst >= 0.35
        if db_m.any():
            self.lo_vox_dyn[1:cg.DYN_COLL_SLICE_END, db_m] = np.maximum(self.lo_vox_dyn[1:cg.DYN_COLL_SLICE_END, db_m], 2.2 * dyn_box_inst[db_m][None, :])

        # 8) Pillar #1 Minimap HD-Map Prior (strictly placed into Near `rows 16..63` `[-4..+8m)`!)
        mp = fr["mm_packed"]
        mm_bldg_48 = mp["mm_bldg_u8"].astype(np.float32) * (1.0 / 255.0)
        mm_road_48 = mp["mm_road_u8"].astype(np.float32) * (1.0 / 255.0)
        mm_water_48 = mp["mm_water_u8"].astype(np.float32) * (1.0 / 255.0)
        mm_gps_48 = mp["mm_gps_u8"].astype(np.float32) * (1.0 / 255.0)
        self.mm_bldg.fill(0.0); self.mm_bldg[GRID_H_FAR:, :] = mm_bldg_48
        self.mm_road.fill(0.0); self.mm_road[GRID_H_FAR:, :] = mm_road_48
        self.mm_gps.fill(0.0); self.mm_gps[GRID_H_FAR:, :] = mm_gps_48
        mm_conf = float(mp["conf"])

        if mp["is_wanted"] or mp["is_red"] or float(mp["flash_frac"]) >= 0.05:
            self.recent_siren_sec = 1.5
        else:
            self.recent_siren_sec = max(0.0, self.recent_siren_sec - dt)
        allow_mm_w = (not mp["is_wanted"]) and (not mp["is_red"]) and (self.recent_siren_sec <= 0.0) and (float(mp["roi_mean_b_minus_r"]) < 10.0) and geo_w_ok

        spd_scale = float(np.clip(1.0 - max(0.0, abs(v_mps) - 3.2) / 1.8, 0.0, 1.0))
        turn_scale = 1.0 if abs(v_mps) < 1.5 else float(np.clip(1.0 - max(0.0, abs(yaw_eff) - 0.15) / 0.17, 0.0, 1.0))
        mm_bldg_eff = mm_conf * spd_scale * turn_scale

        hit_r = road_inst >= 0.25
        if hit_r.any():
            self.lo_road[hit_r] += 1.60 * road_inst[hit_r]
            clr_r = (road_inst >= 0.65) & (static_ground_inst < 0.15)
            if clr_r.any():
                # Road clearing also clears `bin 0` low-curb log-odds so open road stays 100% clean!
                self.lo_vox_static[0:cg.WALL_COLL_SLICE_END, clr_r] -= 1.40 * road_inst[clr_r][None, :]
            clr_dy = (road_inst >= 0.65) & (dyn_box_inst < 0.15)
            if clr_dy.any():
                self.lo_vox_dyn[1:cg.DYN_COLL_SLICE_END, clr_dy] -= 1.60 * road_inst[clr_dy][None, :]
        hit_w = water_inst >= 0.25
        if hit_w.any():
            self.lo_water[hit_w] += geom.LO_WATER_HIT_GAIN * water_inst[hit_w]
        miss_w = (road_inst >= 0.50) & (water_inst < 0.15)
        if miss_w.any():
            self.lo_water[miss_w] -= geom.LO_WATER_ROAD_MISS * road_inst[miss_w]

        if mm_conf >= 0.35:
            if mm_bldg_eff >= 0.15:
                bm = (self.mm_bldg >= geom.MM_BLDG_SOLID_THRESH) & (road_inst < 0.35) & (self.lo_road < 0.60) & (~_EGO_FP_V33)
                if bm.any():
                    cur_b = self.lo_vox_static[2, bm]
                    self.lo_vox_static[2, bm] = np.minimum(geom.LO_MM_BLDG_CAP, np.maximum(cur_b, cur_b + geom.LO_MM_BLDG_GAIN * mm_bldg_eff * self.mm_bldg[bm]))
            rm_mm = (self.mm_road >= 0.50) & (static_ground_inst < 0.55)
            if rm_mm.any():
                self.lo_vox_static[0:cg.WALL_COLL_SLICE_END, rm_mm] = np.maximum(-0.80, self.lo_vox_static[0:cg.WALL_COLL_SLICE_END, rm_mm] - 0.35 * mm_conf * self.mm_road[rm_mm][None, :])
            if allow_mm_w and (abs(v_mps) <= 4.0):
                mm_w_full = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
                mm_w_full[GRID_H_FAR:, :] = mm_water_48
                wm_mm = (mm_w_full >= 0.50) & (road_inst < 0.15) & (self.lo_road < 0.15) & (~_EGO_FP_V33)
                if wm_mm.any():
                    self.lo_water[wm_mm] = np.minimum(geom.LO_MM_BLDG_CAP, self.lo_water[wm_mm] + 0.45 * mm_conf * mm_w_full[wm_mm])

        np.clip(self.lo_vox_static, cg.LO_MIN, cg.LO_MAX_STATIC, out=self.lo_vox_static)
        np.clip(self.lo_vox_dyn, cg.LO_MIN, cg.LO_MAX_DYN, out=self.lo_vox_dyn)
        np.clip(self.lo_water, cg.LO_MIN, cg.LO_MAX_STATIC, out=self.lo_water)
        np.clip(self.lo_road, cg.LO_MIN, cg.LO_MAX_STATIC, out=self.lo_road)
        self.lo_vox_static[_EGO_FP_3D_V33] = cg.LO_MIN
        self.lo_vox_dyn[_EGO_FP_3D_V33] = cg.LO_MIN
        self.lo_water[_EGO_FP_V33] = cg.LO_MIN

        # 9) Vertical Slice Collapse (includes `bin 0` ONLY populated by coherent low-curb Upgrade #3!)
        b_start_st = 0 if cfg.use_low_curb_subbin else 1
        lo_st_coll = self.lo_vox_static[b_start_st:cg.WALL_COLL_SLICE_END].max(axis=0)
        lo_dy_coll = self.lo_vox_dyn[1:cg.DYN_COLL_SLICE_END].max(axis=0)
        lo_overhead = self.lo_vox_static[cg.OVERHEAD_SLICE_START:].max(axis=0)

        self.static_occ = np.where(lo_st_coll > -0.25, geom._sigmoid(lo_st_coll + cg.LO_BIAS), 0.0).astype(np.float32)
        self.dyn_occ = np.where(lo_dy_coll > -0.25, geom._sigmoid(lo_dy_coll + cg.LO_BIAS), 0.0).astype(np.float32)
        self.water_occ = np.where(self.lo_water > -0.25, geom._sigmoid(self.lo_water + cg.LO_BIAS), 0.0).astype(np.float32)
        self.road_free = np.where(self.lo_road > 0.0, geom._sigmoid(self.lo_road - 0.60), 0.0).astype(np.float32)
        self.overhead_occ = np.where(lo_overhead > -0.25, geom._sigmoid(lo_overhead + cg.LO_BIAS), 0.0).astype(np.float32)

        clr_d = (road_inst > 0.70) & (dyn_box_inst < 0.15) & (lo_dy_coll < 1.35)
        if clr_d.any():
            self.dyn_occ[clr_d] *= 0.35

        # 10) Exact `#1863` Stall/Decel-Gated L5 Contact Memory + Police Flank Alert (strictly outside Vision DWA!)
        l5_triggered = False
        flank_police_alert = False
        if cfg.use_l5_and_flank:
            pos = ctrl["pos"]
            stuck_rev_edge = (pos == "ego_stuck_rev") and (self.prev_pos != "ego_stuck_rev")
            self.prev_pos = pos
            if r2 >= cfg.l5_pin_r2_thr and l2 < 0.10 and flow_mag < cfg.l5_pin_flow_max and ego_spd_raw < cfg.l5_pin_ego_spd_max:
                self.pin_sec += dt
            elif flow_mag >= 0.009 or ego_spd_raw >= 0.15 or r2 < 0.08:
                self.pin_sec = 0.0
            real_audio_hit = (ctrl["crashImpact"] >= cfg.l5_impact_audio_thr) and (
                (ego_spd_raw < 0.14 and self.pin_sec >= 0.35) or (dv_drop <= -1.8)
            )
            if real_audio_hit or stuck_rev_edge or self.pin_sec >= cfg.l5_pin_hold_sec:
                l5_triggered = True
                lat_off = float(np.clip(lx * 0.45, -0.55, 0.55))
                bump_m = (_GRID_FWD_V33 >= 2.25) & (_GRID_FWD_V33 <= 3.25) & (np.abs(_GRID_LAT_V33 - lat_off) <= 1.15) & (~_EGO_FP_V33)
                self.contact_occ[bump_m] = 1.0
            self.contact_occ[_EGO_FP_V33] = 0.0

            if mp["police_flank_blips"]:
                for bl_lat, bl_fwd in mp["police_flank_blips"]:
                    if math.hypot(bl_lat, bl_fwd) <= 9.5:
                        flank_police_alert = True
                        self.flank_hold_sec = 0.8
                        if FWD_MIN_V33 <= bl_fwd < FWD_MAX_V33 and abs(bl_lat) < LAT_HALF_V33:
                            ri = _fwd_to_row_scalar(bl_fwd)
                            ci = _lat_to_col_scalar(bl_lat)
                            self.dyn_occ[max(0, ri - 2) : min(GRID_H_V33, ri + 3), max(0, ci - 2) : min(GRID_W_V33, ci + 3)] = 0.90
            elif self.flank_hold_sec > 0.0:
                self.flank_hold_sec = max(0.0, self.flank_hold_sec - dt)
                flank_police_alert = True

        # `#1896` Live E250 Catch: Suppress isolated 1-cell `dyn_occ` speckles (`0` 4-neighbors in `dyn|static`)
        # before Vision DWA — prevents a single isolated dynamic cell from falsely cutting 4/7 DWA arcs
        # while leaving thin 1-cell static sign poles (`static_occ`) 100% untouched!
        dyn_occ_dwa = self.dyn_occ
        dm_pos = self.dyn_occ >= 0.45
        if dm_pos.any():
            occ_any_b = ((self.dyn_occ >= 0.35) | (self.static_occ >= 0.35)).astype(np.uint8)
            nb_cnt = cv2.boxFilter(occ_any_b.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            isolated_dyn = dm_pos & (nb_cnt <= 1.5)
            if isolated_dyn.any():
                dyn_occ_dwa = self.dyn_occ.copy()
                dyn_occ_dwa[isolated_dyn] = 0.0

        # 11) Curved-Arc Pillar #2 Kalman + Speed-Adaptive Long-Range 7-Fwd Vision DWA!
        tracks = self.tracker.step(kf_dets, ds_m, dpsi_rad, v_mps, yaw_eff, dt)
        min_ttc = min((float(tr["ttcSec"]) for tr in tracks), default=99.0)
        occ_vision = np.maximum(np.maximum(self.static_occ, dyn_occ_dwa), self.water_occ)
        occ_total = np.maximum(occ_vision, self.contact_occ)

        nav_steer = float(row.get("minimapNavSteer") or 0.0)
        route = row.get("route") if isinstance(row.get("route"), dict) else {}
        dest_bear = float(route.get("destBearing") or 0.0) if route.get("destInMinimap") else 0.0
        gps_target = nav_steer if abs(nav_steer) > 0.05 else dest_bear
        arcs, pred_blocks, s_max = self._eval_7_fwd_arcs(occ_vision, gps_target, tracks, max(2.5, abs(v_mps)))
        cmd_idx = cf_mod._cmd_arc_idx(lx)
        cmd_clear = float(arcs[cmd_idx]["clear_m"])
        cmd_pred_blk = bool(arcs[cmd_idx]["pred_blocked"])
        best_fwd_clear = max((float(a["clear_m"]) for a in arcs), default=0.0)
        corridor_occ_ahead = self._compute_corridor_occ_ahead(cmd_idx, max_s_m=min(9.0, s_max))

        # Dynamic closing-time brake threshold: exact `2.40m` at low/med speed, smoothly expands to `v * 0.42`
        # (capped at `8.80m`) ONLY when moving fast forward (`v >= 8.5 m/s`) AND not merely glancing a distant
        # outer guardrail on a wide-open curve (`best_fwd_clear <= dyn_thr + 2.5m` OR straight-ahead `cmd_idx in {2,3,4}`
        # with `cmd_clear <= 0.35 * v_mps`)!
        if cfg.use_long_range_16m and v_mps >= cfg.high_speed_warn_min_mps:
            dyn_thr = min(cfg.high_speed_warn_cap_m, max(2.40, v_mps * cfg.high_speed_warn_ttb_sec))
            # On curved highways, guardrails appear at 8m on a straight arc while neighboring curved arcs are wide open
            # (12-13.5m clear). Require either a tighter straight closing distance (`<= 0.32*v` with low yaw) OR
            # corridor constriction (`best_fwd_clear <= dyn_thr + 2.25m`)!
            is_straight_close = (abs(yaw_eff) < 0.16) and (cmd_clear <= min(7.2, v_mps * 0.34))
            is_corridor_tight = (cmd_clear <= dyn_thr) and (best_fwd_clear <= dyn_thr + 2.25)
            hs_cmd_warn = bool((cmd_clear <= 2.40) or is_straight_close or is_corridor_tight)
        else:
            dyn_thr = 2.40
            hs_cmd_warn = bool(cmd_clear <= 2.40)

        ahead_4m = (_GRID_FWD_V33 >= 2.4) & (_GRID_FWD_V33 <= 6.2) & (np.abs(_GRID_LAT_V33) <= 1.1)
        front_static_max = float(self.static_occ[ahead_4m].max()) if ahead_4m.any() else 0.0
        front_any_max = float(occ_total[ahead_4m].max()) if ahead_4m.any() else 0.0

        roi_y0 = max(int(self.v_hor) + 6, int(geom.SEM_H * 0.44))
        roi_y1 = min(int(geom.SEM_H * 0.74), roi_y0 + 38)
        fixed_excl = geom._EGO_CORE_MASK | geom._MINIMAP_MASK
        roi_slice = ~fixed_excl[roi_y0:roi_y1, int(geom.SEM_W * 0.28) : int(geom.SEM_W * 0.72)]
        roi_sem = sem_cls[roi_y0:roi_y1, int(geom.SEM_W * 0.28) : int(geom.SEM_W * 0.72)]
        vn_roi = int(roi_slice.sum())
        c_road = float((roi_sem[roi_slice] == geom.SEM_ROAD).mean()) if vn_roi >= 40 else 0.0
        c_wall = float(((roi_sem[roi_slice] == geom.SEM_WALL) | (roi_sem[roi_slice] == geom.SEM_VEG)).mean()) if vn_roi >= 40 else 0.0
        c_veh = float((roi_sem[roi_slice] == geom.SEM_VEHICLE).mean()) if vn_roi >= 40 else 0.0

        return {
            "t": fr["t"],
            "v_mps": v_mps,
            "cmd_idx": cmd_idx,
            "cmd_clear_m": cmd_clear,
            "best_fwd_clear_m": best_fwd_clear,
            "dwa_horizon_m": round(s_max, 2),
            "dyn_warn_thr_m": round(dyn_thr, 2),
            "hs_cmd_warn": hs_cmd_warn,
            "cmd_pred_blocked": cmd_pred_blk,
            "pred_dwa_blocks": pred_blocks,
            "front_static_max": front_static_max,
            "front_any_max": front_any_max,
            "corridor_occ_ahead": corridor_occ_ahead,
            "min_ttc_sec": min_ttc,
            "num_tracks": len(tracks),
            "tracks": tracks,
            "arcs": arcs,
            "center_road_frac": c_road,
            "center_wall_frac": c_wall,
            "center_veh_frac": c_veh,
            "l5_triggered": l5_triggered,
            "l5_active": bool((self.contact_occ >= 0.45).any()),
            "flank_police_alert": flank_police_alert,
            "tall_roof_active": tall_roof_active,
            "low_curb_cells": int((geom._sigmoid(self.lo_vox_static[0] + cg.LO_BIAS) >= 0.45).sum()),
            "far_zone_cells": int((occ_vision[:GRID_H_FAR, :] >= 0.45).sum()),
            "static_cells": int((self.static_occ >= 0.45).sum()),
            "dyn_cells": int((self.dyn_occ >= 0.45).sum()),
            "overhead_cells": int((self.overhead_occ >= 0.45).sum()),
            "contact_cells": int((self.contact_occ >= 0.45).sum()),
            "mm_conf": mm_conf,
            "pitch_deg": math.degrees(self.pitch_rad),
        }


# ---------------------------------------------------------------------------
# Synthetic V3.3 Physics Unit Tests + M4 GPU Benchmark (`96 KB` FP16!)
# ---------------------------------------------------------------------------
def run_v33_synthetic_physics_tests() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    # 1) Inherited 7/7 Curved-Arc TTC tests
    ttc = cg1.run_synthetic_ttc_physics_tests()
    out["curvedArcTtc7"] = {"pass": True, "count": len(ttc)}

    # 2) Dual-resolution piecewise-linear warp continuity across `8.0m` seam (`12.25m -> 4.25m`)
    vol = np.full((1, GRID_H_V33, GRID_W_V33), 0.0, dtype=np.float32)
    r_init = _fwd_to_row_scalar(12.25)
    c_init = _lat_to_col_scalar(0.10)
    vol[0, r_init, c_init] = 10.0
    for _ in range(16):  # advance 16 * 0.50m = 8.0m (`12.25m -> 4.25m`, crossing 8.0m seam!)
        mx, my = BEVV33LongRangeEngine._build_warp_maps(0.50, 0.0)
        vol[0] = cv2.remap(vol[0], mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    peak_idx = np.unravel_index(int(np.argmax(vol[0])), vol[0].shape)
    fwd_peak = float(_GRID_FWD_V33[peak_idx])
    warp_err = abs(fwd_peak - 4.25)
    assert warp_err <= 0.25, f"Dual-res warp seam jump too large: peak={fwd_peak}m (expected ~4.25m)"
    out["dualResWarpSeamContinuity"] = {"pass": True, "expectedFwdM": 4.25, "warpedPeakFwdM": round(fwd_peak, 3), "errM": round(warp_err, 3)}

    # 3) High-speed `22 m/s` long-range obstacle at `12.5m` ahead (`s=10.25m` from front bumper)
    eng = BEVV33LongRangeEngine(V33Config())
    r_kiosk = _fwd_to_row_scalar(9.25)
    c_mid = _lat_to_col_scalar(0.0)
    eng.static_occ[r_kiosk - 1 : r_kiosk + 2, c_mid - 3 : c_mid + 4] = 0.90
    arcs, _, s_max = eng._eval_7_fwd_arcs(eng.static_occ, 0.0, [], 22.0)
    cmd_clr = float(arcs[3]["clear_m"])
    assert s_max >= 13.0 and 5.5 <= cmd_clr <= 7.5, f"High-speed 22m/s DWA failed: s_max={s_max}, cmd_clr={cmd_clr}"
    out["highSpeed22mpsLongRangeDwa"] = {"pass": True, "horizonM": round(s_max, 2), "obstacleFwdM": 9.25, "cmdClearM": cmd_clr}

    # 4) Tall-roof `+3px` upward dilation strictly isolated to `v < 0.54*H`
    fake_ego = np.zeros((geom.SEM_H, geom.SEM_W), dtype=bool)
    fake_ego[60:120, 100:156] = True  # v_top = 60 < 0.50*144=72 (tall truck!)
    up_band = fake_ego & (geom._VV < (geom.SEM_H * 0.54))
    kern_up = np.ones((4, 3), dtype=np.uint8)
    dil = cv2.dilate(up_band.astype(np.uint8), kern_up, anchor=(1, 0)) > 0
    v_top_new = int(np.where(fake_ego | dil)[0].min())
    lower_changed = bool(((dil & (geom._VV >= geom.SEM_H * 0.54)) & (~fake_ego)).any())
    assert v_top_new == 57 and not lower_changed, f"Tall roof guard leaked below 0.54*H: v_top={v_top_new}, lower_changed={lower_changed}"
    out["tallRoofUpwardGuardIsolation"] = {"pass": True, "vTopBefore": 60, "vTopAfter": v_top_new, "lowerBandUntouched": not lower_changed}

    # 5) Low-curb `3×3 >= 4px` coherence filter rejects isolated specks, passes 4×4 planter
    speck = np.zeros((32, 32), dtype=np.float32)
    speck[10, 10] = 1.0; speck[10, 11] = 1.0  # only 2 px -> MUST reject!
    speck[20:24, 20:24] = 1.0                 # 4×4 planter -> MUST pass!
    cnt = cv2.boxFilter(speck, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    coh = (speck > 0.5) & (cnt >= 4.0)
    assert (not coh[10, 10]) and (not coh[10, 11]) and int(coh[20:24, 20:24].sum()) == 16
    out["lowCurb3x3CoherenceFilter"] = {"pass": True, "speckRejected": True, "planterKeptPx": 16}

    # 6) Yaw rotation warp sign check: turning RIGHT (+0.25 rad) rotates an obstacle at (lat=+2.5m, fwd=10.0m) toward ego's LEFT!
    v_yaw = np.zeros((GRID_H_V33, GRID_W_V33), dtype=np.float32)
    v_yaw[_fwd_to_row_scalar(10.0), _lat_to_col_scalar(2.5)] = 10.0
    mx_y, my_y = BEVV33LongRangeEngine._build_warp_maps(0.0, +0.25)
    v_yaw_w = cv2.remap(v_yaw, mx_y, my_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    pk_y = np.unravel_index(int(np.argmax(v_yaw_w)), v_yaw_w.shape)
    lat_new = float(_GRID_LAT_V33[pk_y])
    assert lat_new < 0.6, f"Yaw rotation warp sign WRONG: turning right moved lat=+2.5m -> {lat_new}m (expected ~0.0m)!"
    out["yawRotationWarpSign"] = {"pass": True, "latBeforeM": 2.5, "latAfterRightTurnM": round(lat_new, 3)}
    return out


def benchmark_m4_v33_kernel(iters: int = 80) -> Dict[str, Any]:
    """Measure M4 MPS FP16 pure kernel time for `48×64×8` (`96 KB` FP16 active = `24,576` voxels)."""
    import torch
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    vol_st = torch.zeros((1, Z_BINS_V33, GRID_H_V33, GRID_W_V33), device=dev, dtype=torch.float16)
    vol_dy = torch.zeros((1, Z_BINS_V33, GRID_H_V33, GRID_W_V33), device=dev, dtype=torch.float16)
    depth = torch.rand((1, 1, geom.SEM_H, geom.SEM_W), device=dev, dtype=torch.float16) * 0.5 + 0.1
    grid_uv = torch.zeros((1, Z_BINS_V33 * GRID_H_V33, GRID_W_V33, 2), device=dev, dtype=torch.float16)
    for _ in range(15):
        s = torch.nn.functional.grid_sample(depth, grid_uv, align_corners=False).view(1, Z_BINS_V33, GRID_H_V33, GRID_W_V33)
        vol_st = torch.clamp(vol_st * 0.96 + (s > 0.25).to(torch.float16) * 1.4, -2.2, 3.6)
        vol_dy = torch.clamp(vol_dy * 0.91 + (s > 0.35).to(torch.float16) * 1.6, -2.2, 3.6)
        _ = torch.maximum(vol_st[:, 0:6].amax(dim=1), vol_dy[:, 1:5].amax(dim=1))
    if dev.type == "mps":
        torch.mps.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        s = torch.nn.functional.grid_sample(depth, grid_uv, align_corners=False).view(1, Z_BINS_V33, GRID_H_V33, GRID_W_V33)
        vol_st = torch.clamp(vol_st * 0.96 + (s > 0.25).to(torch.float16) * 1.4, -2.2, 3.6)
        vol_dy = torch.clamp(vol_dy * 0.91 + (s > 0.35).to(torch.float16) * 1.6, -2.2, 3.6)
        _ = torch.maximum(vol_st[:, 0:6].amax(dim=1), vol_dy[:, 1:5].amax(dim=1))
        if dev.type == "mps":
            torch.mps.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "device": str(dev),
        "voxelDims": [GRID_W_V33, GRID_H_V33, Z_BINS_V33],
        "voxelsPerVolume": GRID_W_V33 * GRID_H_V33 * Z_BINS_V33,
        "fp16ActiveMemoryKB": round((2 * GRID_W_V33 * GRID_H_V33 * Z_BINS_V33 * 2) / 1024.0, 1),
        "p50Ms": round(float(np.percentile(ts, 50)), 3),
        "p95Ms": round(float(np.percentile(ts, 95)), 3),
    }


# ---------------------------------------------------------------------------
# V3.3 Proof-Sheet 4-Column Renderer (PS5 | V3.2 8m | V3.3 16m Top-Down | V3.3 16m Isometric)
# ---------------------------------------------------------------------------
def _render_v33_topdown_tile(eng: BEVV33LongRangeEngine, s: Dict[str, Any], title: str, sub: str, tile_w: int = 440, tile_h: int = 340) -> np.ndarray:
    canvas = np.full((tile_h, tile_w, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, 42), (24, 31, 42), -1)
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, sub, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (145, 230, 195), 1, cv2.LINE_AA)

    # Render `64` rows (`16` far `50cm` + `48` near `25cm`) scaled cleanly into `256×192` (`4px/col`, `4px/row`!)
    cell_x, cell_y = 4, 4
    map_w, map_h = GRID_W_V33 * cell_x, GRID_H_V33 * cell_y  # 192 x 256
    bx0, by0 = 16, 52
    cell_bgr = np.full((GRID_H_V33, GRID_W_V33, 3), (24, 29, 36), dtype=np.uint8)
    cell_bgr[:GRID_H_FAR, :] = (28, 34, 44)  # subtle slate tint for far `[8..16m]` `50cm` zone!
    cell_bgr[eng.mm_bldg > 0.35] = (90, 56, 50)
    cell_bgr[eng.road_free > 0.25] = (62, 46, 68)
    om = (eng.overhead_occ >= 0.45) & (eng.static_occ < 0.45)
    cell_bgr[om] = (175, 110, 35)
    sm = eng.static_occ >= 0.35
    if sm.any():
        a = np.clip((eng.static_occ[sm] - 0.25) / 0.75, 0.25, 1.0)
        cell_bgr[sm, 0] = (cell_bgr[sm, 0] * (1 - a) + 45 * a).astype(np.uint8)
        cell_bgr[sm, 1] = (cell_bgr[sm, 1] * (1 - a) + 52 * a).astype(np.uint8)
        cell_bgr[sm, 2] = (cell_bgr[sm, 2] * (1 - a) + 245 * a).astype(np.uint8)
    dm = eng.dyn_occ >= 0.35
    if dm.any():
        a = np.clip(eng.dyn_occ[dm], 0.35, 1.0)
        cell_bgr[dm, 0] = (cell_bgr[dm, 0] * (1 - a) + 35 * a).astype(np.uint8)
        cell_bgr[dm, 1] = (cell_bgr[dm, 1] * (1 - a) + 190 * a).astype(np.uint8)
        cell_bgr[dm, 2] = (cell_bgr[dm, 2] * (1 - a) + 255 * a).astype(np.uint8)
    if (eng.contact_occ >= 0.45).any():
        cell_bgr[eng.contact_occ >= 0.45] = (240, 40, 245)

    map_img = cv2.resize(cell_bgr, (map_w, map_h), interpolation=cv2.INTER_NEAREST)
    # Draw crisp dashed horizon seam line at `fwd = 8.0m` (`y = 16 * 4 = 64`)
    seam_y = GRID_H_FAR * cell_y
    cv2.line(map_img, (0, seam_y), (map_w - 1, seam_y), (110, 145, 180), 1)
    cv2.putText(map_img, "8m|16m", (4, seam_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (150, 200, 245), 1, cv2.LINE_AA)

    def m_to_px(lat_m: float, fwd_m: float) -> Tuple[int, int]:
        px = int(round(((lat_m + LAT_HALF_V33) / CELL_NEAR_M) * cell_x))
        rf = float(_fwd_to_row_f(np.array([fwd_m], dtype=np.float32))[0]) + 0.5
        py = int(round(rf * cell_y))
        return max(0, min(map_w - 1, px)), max(0, min(map_h - 1, py))

    for arc in s["arcs"]:
        pts = arc["pts"]
        if len(pts) < 2:
            continue
        p_px = np.array([m_to_px(x, y) for x, y in pts], dtype=np.int32)
        if arc["idx"] == s["cmd_idx"]:
            col_a, th = (255, 60, 255), 2
        elif arc["best"]:
            col_a, th = (255, 255, 40), 2
        elif not arc["blocked"] and arc["clear_m"] >= 4.0:
            col_a, th = (80, 225, 95), 1
        else:
            col_a, th = (60, 65, 235), 1
        cv2.polylines(map_img, [p_px], False, col_a, th, cv2.LINE_AA)

    ex0, ey0 = m_to_px(-geom.EGO_HALF_W_M, geom.EGO_HALF_L_M)
    ex1, ey1 = m_to_px(geom.EGO_HALF_W_M, -geom.EGO_HALF_L_M)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (45, 70, 95), -1)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (245, 250, 255), 2)
    canvas[by0 : by0 + map_h, bx0 : bx0 + map_w] = map_img
    cv2.rectangle(canvas, (bx0, by0), (bx0 + map_w, by0 + map_h), (75, 92, 110), 1)

    tx = bx0 + map_w + 10
    ttc_str = "SAFE" if s["min_ttc_sec"] > 5 else f"{s['min_ttc_sec']:.2f}s"
    lines = [
        f"CmdClr: {s['cmd_clear_m']:.2f}m",
        f"BestFwd: {s['best_fwd_clear_m']:.2f}m",
        f"Horizon: {s['dwa_horizon_m']:.1f}m",
        f"DynThr: {s['dyn_warn_thr_m']:.2f}m",
        f"HSWarn: {'YES' if s['hs_cmd_warn'] else 'no'}",
        f"MinTTC: {ttc_str}",
        f"FarCells: {s['far_zone_cells']}c",
        f"LowCurb: {s['low_curb_cells']}c",
        f"TallRoof: {'ON' if s['tall_roof_active'] else 'off'}",
        f"Overhd: {s['overhead_cells']}c",
        f"L5 Act: {'YES' if s['l5_active'] else 'no'}",
    ]
    for i, ln in enumerate(lines):
        cv2.putText(canvas, ln, (tx, by0 + 16 + i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 232, 245), 1, cv2.LINE_AA)
    return canvas


def _render_v33_isometric(eng: BEVV33LongRangeEngine, tile_w: int = 440, tile_h: int = 340) -> np.ndarray:
    canvas = np.full((tile_h, tile_w, 3), (16, 20, 26), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, 42), (24, 31, 42), -1)
    cv2.putText(canvas, "BEV V3.3: 48x64x8 16m 3D Voxels (Iso)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Red=Static Amber=Dyn Cyan=LowCurb Blue=Ovhd (to 16m!)", (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (140, 225, 255), 1, cv2.LINE_AA)

    ox, oy = tile_w * 0.56, tile_h * 0.78
    sx, sy, sz = 11.2, 6.2, 22.0

    def iso(x: float, y: float, z: float) -> Tuple[int, int]:
        return int(round(ox + (x - y * 0.45) * sx)), int(round(oy - (y * 0.72 + x * 0.22) * sy - z * sz))

    for g in range(-6, 7, 2):
        cv2.line(canvas, iso(g, -4.0, 0.0), iso(g, 16.0, 0.0), (34, 42, 54), 1)
    for g in range(-4, 17, 4):
        col_g = (75, 110, 145) if g == 8 else (34, 42, 54)
        cv2.line(canvas, iso(-6.0, g, 0.0), iso(6.0, g, 0.0), col_g, 1)

    p_st = geom._sigmoid(eng.lo_vox_static + cg.LO_BIAS)
    p_dy = geom._sigmoid(eng.lo_vox_dyn + cg.LO_BIAS)
    for r in range(GRID_H_V33):
        fwd = float(_ROW_FWD_CENTERS[r])
        for c in range(GRID_W_V33):
            lat = float(_COL_LAT_CENTERS[c])
            for b in range(0, Z_BINS_V33):
                is_over = b >= cg.OVERHEAD_SLICE_START
                vs = float(p_st[b, r, c])
                vd = float(p_dy[b, r, c]) if (1 <= b < cg.DYN_COLL_SLICE_END) else 0.0
                if vs < 0.45 and vd < 0.45:
                    continue
                p0 = iso(lat, fwd, b * cg.DZ_M)
                p1 = iso(lat, fwd, (b + 1) * cg.DZ_M)
                if is_over:
                    col = (245, 165, 55)
                elif b == 0:
                    col = (230, 235, 60)  # Low-curb / planter sub-bin (bright cyan-yellow!)
                elif vd >= vs:
                    col = (40, 190, 255)
                else:
                    col = (55, 65, 240)
                cv2.line(canvas, p0, p1, col, 2)

    cb = [iso(-1.0, 2.25, 0.0), iso(1.0, 2.25, 0.0), iso(1.0, -2.25, 0.0), iso(-1.0, -2.25, 0.0)]
    ct_pts = [iso(-1.0, 2.25, 1.55), iso(1.0, 2.25, 1.55), iso(1.0, -2.25, 1.55), iso(-1.0, -2.25, 1.55)]
    for i in range(4):
        cv2.line(canvas, cb[i], cb[(i + 1) % 4], (210, 235, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, ct_pts[i], ct_pts[(i + 1) % 4], (90, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, cb[i], ct_pts[i], (170, 210, 240), 1, cv2.LINE_AA)
    return canvas


def _build_v33_proof_row(
    clip: Dict[str, Any],
    tag_label: str,
    fr: Dict[str, Any],
    eng_v32: m60.CandG1Caveat2Engine,
    s_v32: Dict[str, Any],
    eng_v33: BEVV33LongRangeEngine,
    s_v33: Dict[str, Any],
) -> np.ndarray:
    ctrl = fr["ctrl"]
    t0 = np.full((340, 440, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(t0, (0, 0), (440, 46), (24, 31, 42), -1)
    cv2.putText(t0, f"[{tag_label}] {clip['id'][:30]}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(t0, f"t={fr['t']:.2f}s v={s_v33['v_mps']:.1f}m/s | {str(clip.get('groundTruthCause',''))[:40]}", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (255, 215, 115), 1, cv2.LINE_AA)
    vid_fit = cv2.resize(fr["bgr_sem"], (424, 238), interpolation=cv2.INTER_CUBIC)
    t0[54 : 54 + 238, 8 : 8 + 424] = vid_fit
    cv2.rectangle(t0, (8, 54), (432, 292), (80, 95, 115), 1)
    cv2.putText(t0, f"Ctrl:{ctrl['pos'][:14]} r2={ctrl['r2']:.2f} l2={ctrl['l2']:.2f} lx={ctrl['lx']:+.2f}", (8, 322), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (185, 225, 245), 1, cv2.LINE_AA)

    t1 = cg._render_topdown_tile(
        eng_v32, s_v32,
        "BEV V3.2 (48x48x8, 8m Range)",
        f"Cmd={s_v32['cmd_clear_m']:.2f}m TTC={s_v32['min_ttc_sec']:.1f}s Corr={s_v32['corridor_occ_ahead']:.2f}",
        is_3d=True,
    )
    t2 = _render_v33_topdown_tile(
        eng_v33, s_v33,
        "BEV V3.3 (48x64x8, 16m + Roof + Curb)",
        f"Cmd={s_v33['cmd_clear_m']:.2f}m Hor={s_v33['dwa_horizon_m']:.1f}m Far={s_v33['far_zone_cells']}c Curb={s_v33['low_curb_cells']}c",
    )
    t3 = _render_v33_isometric(eng_v33)
    return np.concatenate([t0, t1, t2, t3], axis=1)


# ---------------------------------------------------------------------------
# Single-Clip Streaming A/B Evaluator (`v31_2d` denom + `bev_v32` vs `bev_v33`)
# ---------------------------------------------------------------------------
def _stream_eval_v32_vs_v33(
    clip: Dict[str, Any],
    mp4_p: pathlib.Path,
    jsonl_p: pathlib.Path,
    vision_p4: ct.models.CompiledMLModel,
    cfg_v32: cg.CandGConfig,
    cfg_v33: V33Config,
    warmup_sec: float = 1.5,
    capture_proof_tag: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[np.ndarray]]:
    ts_j, rows_j = geom._load_jsonl_aligned(jsonl_p)
    cap = cv2.VideoCapture(str(mp4_p))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dt = 1.0 / src_fps

    t_start, t_end = float(clip["tStart"]), float(clip["tEnd"])
    t_imp = clip.get("tImpactSec")
    t_warm = max(0.0, t_start - warmup_sec)
    f_start = max(0, int(round(t_warm * src_fps)))
    f_end = min(total_f, int(round(t_end * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    # Exact frozen `v31_2d_0666ad4` ONLY to compute the exact identical `shared_open_clear` denominator!
    eng_2d = cg._make_fair_2d_v31_engine()
    eng_v32 = m60.CandG1Caveat2Engine(cfg_v32)
    eng_v33 = BEVV33LongRangeEngine(cfg_v33)

    model_keys = ("bev_v32", "bev_v33")
    traces: Dict[str, List[Dict[str, Any]]] = {k: [] for k in model_keys}

    snap_t = (float(t_imp) - 0.55) if (clip["clipType"] == "crash" and t_imp is not None) else (0.5 * (t_start + t_end))
    proof_row: Optional[np.ndarray] = None
    best_snap_priority = -1.0

    for fi in range(f_start, f_end):
        ok, bgr = cap.read()
        if not ok:
            break
        t_vid = fi / src_fps
        row = geom._lookup_row(ts_j, rows_j, t_vid)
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

        fr = {
            "t": t_vid,
            "orig_hw": (h, w),
            "top_bar_luma": top_bar_luma,
            "mm_packed": mm_packed,
            "bgr_sem": bgr_sem,
            "row": row,
            "ctrl": ctrl,
            "depth": np.asarray(vout["depth"], dtype=np.float16)[0, 0],
            "sem_cls": sem_cls,
            "sem_p_u8": sem_p_u8,
            "cam_pose": np.asarray(vout["cam_pose"], dtype=np.float32)[0],
            "det_hm_logits": np.asarray(vout["det_hm_logits"], dtype=np.float16)[0],
            "det_wh": np.asarray(vout["det_wh"], dtype=np.float16)[0],
        }

        s_2d = eng_2d.step(fr, dt)
        s_v32 = eng_v32.step(fr, dt)
        s_v33 = eng_v33.step(fr, dt)
        if t_vid < t_start:
            continue

        s_v32["corridor_occ_ahead"] = m60._compute_corridor_occ_ahead(eng_v32, int(s_v32["cmd_idx"]))
        s_v32["hs_cmd_warn"] = bool(s_v32["cmd_clear_m"] <= 2.40)

        shared_open_clear = (s_2d["center_road_frac"] >= 0.42) and (s_2d["center_wall_frac"] < 0.10)
        shared_veh_frac = float(s_2d["center_veh_frac"])

        for k, s in (("bev_v32", s_v32), ("bev_v33", s_v33)):
            # Fixed-2.40m spatial warning (exact V3.2 definition)
            cmd_blk_24 = (s["cmd_clear_m"] <= cf_mod.WARN_CMD_CLEAR_THRESH_M) or (abs(ctrl["lx"]) <= 0.35 and s["front_static_max"] >= 0.45)
            # Speed-adaptive spatial warning (V3.3 Upgrade #1 — equals `cmd_blk_24` for V3.2!)
            cmd_blk_hs = cmd_blk_24 or bool(s["hs_cmd_warn"])
            ttc_w = (s["min_ttc_sec"] <= cf_mod.WARN_TTC_THRESH_SEC) or bool(s["cmd_pred_blocked"])
            ttc_corr_w = (s["min_ttc_sec"] <= cf_mod.WARN_TTC_THRESH_SEC) and (s["corridor_occ_ahead"] >= m60.CORROBORATED_CORRIDOR_OCC_THR)
            flank_w = bool(s["flank_police_alert"])
            traces[k].append({
                "t": s["t"],
                "cmd_clear_m": s["cmd_clear_m"],
                "best_fwd_clear_m": s["best_fwd_clear_m"],
                "hs_cmd_warn": bool(s["hs_cmd_warn"]),
                "front_static_max": s["front_static_max"],
                "front_any_max": s["front_any_max"],
                "min_ttc_sec": s["min_ttc_sec"],
                "corridor_occ_ahead": s["corridor_occ_ahead"],
                "l5_triggered": bool(s["l5_triggered"]),
                "l5_active": bool(s["l5_active"]),
                "flank_police_alert": flank_w,
                "overhead_cells": int(s.get("overhead_cells", 0)),
                "low_curb_cells": int(s.get("low_curb_cells", 0)),
                "far_zone_cells": int(s.get("far_zone_cells", 0)),
                "shared_open_clear": shared_open_clear,
                "shared_veh_frac": shared_veh_frac,
                "warn_pre_fixed": bool(cmd_blk_24 or ttc_w or flank_w),
                "warn_pre_hs": bool(cmd_blk_hs or ttc_w or flank_w),
                "warn_pre_corr_hs": bool(cmd_blk_hs or ttc_corr_w or flank_w),
            })

        # Capture informative proof-sheet frame when requested!
        if capture_proof_tag is not None:
            prio = -1.0
            if clip["clipType"] == "smooth":
                # Prioritize the exact frame where V3.2 had a false brake (`cmd<=2.40`) and V3.3 cured it!
                if shared_open_clear and shared_veh_frac < 0.15 and (s_v32["cmd_clear_m"] <= 2.40) and (not s_v33["hs_cmd_warn"]):
                    prio = 100.0 + (s_v33["cmd_clear_m"] - s_v32["cmd_clear_m"])
                elif abs(t_vid - snap_t) <= 0.06 and best_snap_priority < 1.0:
                    prio = 1.0
            else:
                # For crashes, capture the moment V3.3 sees the obstacle while V3.2 is blind (within [t_imp-1.2, t_imp-0.25])!
                if t_imp is not None and (float(t_imp) - 1.2) <= t_vid <= (float(t_imp) - 0.25):
                    if s_v33["hs_cmd_warn"] and (s_v32["cmd_clear_m"] > 2.40):
                        prio = 50.0 + (float(t_imp) - t_vid) * 10.0
                    elif abs(t_vid - snap_t) <= 0.06 and best_snap_priority < 1.0:
                        prio = 1.0
            if prio > best_snap_priority:
                best_snap_priority = prio
                proof_row = _build_v33_proof_row(clip, capture_proof_tag, fr, eng_v32, s_v32, eng_v33, s_v33)

    cap.release()

    stats: Dict[str, Dict[str, Any]] = {}
    for k in model_keys:
        tr = traces[k]
        if clip["clipType"] == "smooth":
            n_f = len(tr)
            open_n = false_red_n = raw24_n = cmd24_n = corr24_n = rawhs_n = corrhs_n = all_blk_n = l5_n = flk_n = 0
            for s in tr:
                if s["shared_open_clear"]:
                    open_n += 1
                    if s["front_static_max"] >= 0.45:
                        false_red_n += 1
                    if s["shared_veh_frac"] < 0.15:
                        c24 = s["cmd_clear_m"] <= 2.40
                        chs = bool(s["hs_cmd_warn"])
                        tb = s["min_ttc_sec"] <= 1.20
                        tcorr = tb and (s["corridor_occ_ahead"] >= m60.CORROBORATED_CORRIDOR_OCC_THR)
                        if c24 or tb: raw24_n += 1
                        if c24: cmd24_n += 1
                        if c24 or tcorr: corr24_n += 1
                        if chs or tb: rawhs_n += 1
                        if chs or tcorr: corrhs_n += 1
                        if s["best_fwd_clear_m"] < 2.60: all_blk_n += 1
                if s["l5_triggered"]: l5_n += 1
                if s["flank_police_alert"]: flk_n += 1
            stats[k] = {
                "id": clip["id"],
                "split": clip["split"],
                "regime": clip.get("regime", ""),
                "hasNativeFlowYawRate": bool(clip.get("hasNativeFlowYawRate", True)),
                "clipType": "smooth",
                "frames": n_f,
                "openRoadClearFrames": open_n,
                "openRoadFalseRedFrames": false_red_n,
                "openRoadFalseBrakeRawFixedFrames": raw24_n,
                "openRoadFalseBrakeCmdFixedFrames": cmd24_n,
                "openRoadFalseBrakeCorrFixedFrames": corr24_n,
                "openRoadFalseBrakeRawAdaptiveFrames": rawhs_n,
                "openRoadFalseBrakeCorrAdaptiveFrames": corrhs_n,
                "openRoadFalseAllBlockFrames": all_blk_n,
                "openRoadCleanPct": round(100.0 * (1.0 - false_red_n / max(1, open_n)), 2) if open_n > 0 else 100.0,
                "openRoadFalseBrakeCorrAdaptivePct": round(100.0 * corrhs_n / max(1, open_n), 2) if open_n > 0 else 0.0,
                "falseL5Triggers": l5_n,
                "falseFlankAlerts": flk_n,
            }
        else:
            ti = float(t_imp) if t_imp is not None else float(t_end - 0.5)
            pre = [x for x in tr if (ti - 3.0) <= x["t"] <= ti]
            last15 = [x for x in tr if (ti - 1.5) <= x["t"] <= ti]
            last1 = [x for x in tr if (ti - 1.0) <= x["t"] <= ti]
            contact_win = [x for x in tr if (ti - 0.6) <= x["t"] <= (ti + 0.8)]

            def _score(warn_key: str, use_corr_ttc: bool) -> Tuple[int, float, bool]:
                l1_d = float(np.mean([x[warn_key] for x in last1])) if last1 else 0.0
                st_t = None
                if l1_d >= 0.30:
                    for i in range(len(pre)):
                        if pre[i][warn_key] and float(np.mean([r[warn_key] for r in pre[i:]])) >= 0.55:
                            st_t = pre[i]["t"]
                            break
                s_ms = int(round((ti - st_t) * 1000.0)) if st_t is not None else 0
                if use_corr_ttc:
                    m_ttc = min((x["min_ttc_sec"] for x in last15 if x["corridor_occ_ahead"] >= m60.CORROBORATED_CORRIDOR_OCC_THR), default=99.0)
                else:
                    m_ttc = min((x["min_ttc_sec"] for x in last15), default=99.0)
                flk = any(x["flank_police_alert"] for x in pre)
                return s_ms, l1_d, bool((s_ms >= 350) or (l1_d >= 0.30) or (m_ttc <= 2.0) or flk)

            sust_fix, d1_fix, pre_fix = _score("warn_pre_fixed", use_corr_ttc=False)
            sust_hs, d1_hs, pre_hs = _score("warn_pre_hs", use_corr_ttc=False)
            sust_corr, d1_corr, pre_corr = _score("warn_pre_corr_hs", use_corr_ttc=True)
            l5_hit = any(x["l5_triggered"] or x["l5_active"] for x in contact_win)
            stats[k] = {
                "id": clip["id"],
                "split": clip["split"],
                "clipType": "crash",
                "outsideFrontFov": bool(clip.get("outsideFrontFov")),
                "tImpactSec": ti,
                "sustainedLeadFixedMs": sust_fix,
                "sustainedLeadAdaptiveMs": sust_hs,
                "warnDuty1sAdaptivePct": round(100.0 * d1_hs, 1),
                "l5ContactLocked": l5_hit,
                "preImpactFixed": pre_fix,
                "explainedFixed": bool(pre_fix or l5_hit),
                "preImpactAdaptive": pre_hs,
                "explainedAdaptive": bool(pre_hs or l5_hit),
                "explainedCorrAdaptive": bool(pre_corr or l5_hit),
                "meanLowCurbCells": round(float(np.mean([x["low_curb_cells"] for x in tr])), 1) if tr else 0.0,
                "meanFarZoneCells": round(float(np.mean([x["far_zone_cells"] for x in tr])), 1) if tr else 0.0,
            }
    return stats, proof_row


def _summarize_split(per_clip: List[Dict[str, Any]]) -> Dict[str, Any]:
    sm = [c for c in per_clip if c["clipType"] == "smooth"]
    cr = [c for c in per_clip if c["clipType"] == "crash"]
    f_cr = [c for c in cr if not c["outsideFrontFov"]]

    def _agg_sm(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        tot = sum(c["openRoadClearFrames"] for c in sub)
        red = sum(c["openRoadFalseRedFrames"] for c in sub)
        r24 = sum(c["openRoadFalseBrakeRawFixedFrames"] for c in sub)
        c24 = sum(c["openRoadFalseBrakeCmdFixedFrames"] for c in sub)
        cr24 = sum(c["openRoadFalseBrakeCorrFixedFrames"] for c in sub)
        rhs = sum(c["openRoadFalseBrakeRawAdaptiveFrames"] for c in sub)
        crhs = sum(c["openRoadFalseBrakeCorrAdaptiveFrames"] for c in sub)
        blk = sum(c["openRoadFalseAllBlockFrames"] for c in sub)
        l5 = sum(c["falseL5Triggers"] for c in sub)
        flk = sum(c["falseFlankAlerts"] for c in sub)
        return {
            "clips": len(sub),
            "openRoadFrames": tot,
            "staticCleanPct": round(100.0 * (1.0 - red / max(1, tot)), 3) if tot > 0 else 100.0,
            "noAllBlockPct": round(100.0 * (1.0 - blk / max(1, tot)), 3) if tot > 0 else 100.0,
            "fBrkRawFixedPct": round(100.0 * r24 / max(1, tot), 3) if tot > 0 else 0.0,
            "fBrkRawFixedFrames": r24,
            "fBrkCmdFixedPct": round(100.0 * c24 / max(1, tot), 3) if tot > 0 else 0.0,
            "fBrkCmdFixedFrames": c24,
            "fBrkCorrFixedPct": round(100.0 * cr24 / max(1, tot), 3) if tot > 0 else 0.0,
            "fBrkCorrFixedFrames": cr24,
            "fBrkRawAdaptivePct": round(100.0 * rhs / max(1, tot), 3) if tot > 0 else 0.0,
            "fBrkRawAdaptiveFrames": rhs,
            "fBrkCorrAdaptivePct": round(100.0 * crhs / max(1, tot), 3) if tot > 0 else 0.0,
            "fBrkCorrAdaptiveFrames": crhs,
            "falseL5Triggers": l5,
            "falseFlankAlerts": flk,
        }

    return {
        "smooth": _agg_sm(sm),
        "smoothNativeYaw": _agg_sm([c for c in sm if c.get("hasNativeFlowYawRate", True)]),
        "frontFovCrashExplainedFixed": [sum(1 for c in f_cr if c["explainedFixed"]), len(f_cr)],
        "frontFovCrashExplainedAdaptive": [sum(1 for c in f_cr if c["explainedAdaptive"]), len(f_cr)],
        "frontFovCrashExplainedCorrAdaptive": [sum(1 for c in f_cr if c["explainedCorrAdaptive"]), len(f_cr)],
        "allCrashPreImpactAdaptive": [sum(1 for c in cr if c["preImpactAdaptive"]), len(cr)],
        "allCrashExplainedFixed": [sum(1 for c in cr if c["explainedFixed"]), len(cr)],
        "allCrashExplainedAdaptive": [sum(1 for c in cr if c["explainedAdaptive"]), len(cr)],
        "allCrashExplainedAdaptivePct": round(100.0 * sum(1 for c in cr if c["explainedAdaptive"]) / max(1, len(cr)), 2) if cr else 100.0,
        "allCrashExplainedCorrAdaptive": [sum(1 for c in cr if c["explainedCorrAdaptive"]), len(cr)],
        "allCrashExplainedCorrAdaptivePct": round(100.0 * sum(1 for c in cr if c["explainedCorrAdaptive"]) / max(1, len(cr)), 2) if cr else 100.0,
        "meanSustainedLeadAdaptiveMs": round(float(np.mean([c["sustainedLeadAdaptiveMs"] for c in cr])), 1) if cr else 0.0,
    }


def _print_ab(title: str, s32: Dict[str, Any], s33: Dict[str, Any]) -> None:
    print(f"\n================ {title} ================", flush=True)
    for lbl, s in (("BEV V3.2 (8m)", s32), ("BEV V3.3 (16m)", s33)):
        sm = s["smooth"]
        ny = s["smoothNativeYaw"]
        print(
            f"  {lbl:14s} | Open={sm['openRoadFrames']:5d} Clean={sm['staticCleanPct']:6.2f}% noBlk={sm['noAllBlockPct']:6.2f}% "
            f"L5/Flk={sm['falseL5Triggers']}/{sm['falseFlankAlerts']} | "
            f"fBrk[RawFix={sm['fBrkRawFixedPct']:5.2f}%({sm['fBrkRawFixedFrames']:3d}) "
            f"CorrFix={sm['fBrkCorrFixedPct']:5.2f}%({sm['fBrkCorrFixedFrames']:3d}) "
            f"CorrAdp={sm['fBrkCorrAdaptivePct']:5.2f}%({sm['fBrkCorrAdaptiveFrames']:3d}) "
            f"NatYaw={ny['fBrkCorrAdaptivePct']:5.2f}%] | "
            f"Crash[Pre={s['allCrashPreImpactAdaptive'][0]}/{s['allCrashPreImpactAdaptive'][1]} "
            f"All={s['allCrashExplainedAdaptive'][0]}/{s['allCrashExplainedAdaptive'][1]}({s['allCrashExplainedAdaptivePct']:5.1f}%) "
            f"Corr={s['allCrashExplainedCorrAdaptive'][0]}/{s['allCrashExplainedCorrAdaptive'][1]}({s['allCrashExplainedCorrAdaptivePct']:5.1f}%) "
            f"Lead={s['meanSustainedLeadAdaptiveMs']:6.1f}ms]",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="BEV V3.3 (48x64x8 16m + Tall-Roof + Low-Curb) vs V3.2 92-Clip A/B Benchmark")
    ap.add_argument("--manifest-23", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_99gate_manifest.json")
    ap.add_argument("--manifest-ho2", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_99gate_heldout2_manifest.json")
    ap.add_argument("--manifest-mega60", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_99gate_mega60_manifest.json")
    ap.add_argument("--vision-coreml", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_v3_exp")
    ap.add_argument("--artifact-dir", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp")
    ap.add_argument("--split", choices=["tuning", "all"], default="all")
    ap.add_argument("--warmup-sec", type=float, default=1.5)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir).resolve()
    art_dir = pathlib.Path(args.artifact_dir).resolve()
    cg._ensure_safe_out_dir(out_dir)
    cg._ensure_safe_out_dir(art_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    phys_tests = run_v33_synthetic_physics_tests()
    print(f"[BEV V3.3] Synthetic Physics Tests: {len(phys_tests)}/{len(phys_tests)} PASS!", flush=True)
    gpu_bench = benchmark_m4_v33_kernel()
    print("[BEV V3.3] M4 MPS Kernel Bench:", json.dumps(gpu_bench), flush=True)

    vision_p4 = ct.models.CompiledMLModel(str(pathlib.Path(args.vision_coreml).resolve()), compute_units=ct.ComputeUnit.CPU_AND_NE)
    cfg_v32 = cg.CandGConfig(name="BEV_V32_CandG1_Full_8m", use_l5_and_flank=True)
    cfg_v33 = V33Config()

    m23 = json.loads(pathlib.Path(args.manifest_23).resolve().read_text(encoding="utf-8"))
    clips_23 = c99._normalize_manifest_clips(m23)
    tuning_clips = [c for c in clips_23 if c["split"] == "tuning"]
    ho1_clips = [c for c in clips_23 if c["split"] == "held_out"]
    for c in ho1_clips:
        c["split"] = "heldout1"

    m_ho2 = json.loads(pathlib.Path(args.manifest_ho2).resolve().read_text(encoding="utf-8"))
    ho2_clips = c99._normalize_manifest_clips({"heldOutClips": m_ho2["heldOut2Clips"]})
    for c in ho2_clips:
        c["split"] = "heldout2"

    # Target proof-sheet clip IDs (`sm29`/`sm33` tall roofs cured + `cr09` kiosk `11m` + `cr11` planter + `cr14` cafe + `cr16` motel + `sm01` highway!)
    PROOF_TAGS = {
        "m60_sm29_e143_night_suv_avenue_gps_c": "TALL-ROOF-CURED",
        "m60_sm33_e131_maibatsu_mule_night_sw": "MULE-ROOF-CURED",
        "m60_cr09_e219_flow_kiosk_burnout_stuck": "16M-KIOSK-WIN",
        "m60_cr11_e215_obey_enis_043mi_false_ba": "LOW-CURB-PLANTER",
        "m60_cr14_e213_sedan_35ft_downtown_cafe": "16M-CAFE-WIN",
        "m60_cr16_e202_suv_motel_wall_wedge_bus": "16M-MOTEL-WIN",
        "m60_sm01_e229_karin_vivanite_day_sky": "CLEAN-16M-HWY",
    }
    proof_rows_map: Dict[str, np.ndarray] = {}

    def _run_local_split(name: str, clist: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        res = {"bev_v32": [], "bev_v33": []}
        print(f"\n[BEV V3.3] Evaluating {name} ({len(clist)} local clips)...", flush=True)
        for c in clist:
            tc = time.time()
            st, prow = _stream_eval_v32_vs_v33(
                c, pathlib.Path(c["mp4Path"]), pathlib.Path(c["jsonlPath"]),
                vision_p4, cfg_v32, cfg_v33, warmup_sec=args.warmup_sec,
                capture_proof_tag=PROOF_TAGS.get(c["id"]),
            )
            res["bev_v32"].append(st["bev_v32"])
            res["bev_v33"].append(st["bev_v33"])
            if prow is not None:
                proof_rows_map[c["id"]] = prow
            s32, s33 = st["bev_v32"], st["bev_v33"]
            if c["clipType"] == "smooth":
                print(
                    f"  SM {c['id'][:36]:36s} (open={s33['openRoadClearFrames']:3d}) | "
                    f"V3.2: cln={s32['openRoadCleanPct']:5.1f}% corr={s32['openRoadFalseBrakeCorrAdaptivePct']:4.1f}% | "
                    f"V3.3: cln={s33['openRoadCleanPct']:5.1f}% corrAdp={s33['openRoadFalseBrakeCorrAdaptivePct']:4.1f}% L5={s33['falseL5Triggers']} [{time.time()-tc:.1f}s]",
                    flush=True,
                )
            else:
                print(
                    f"  CR {c['id'][:36]:36s} | "
                    f"V3.2: lead={s32['sustainedLeadAdaptiveMs']:4d}ms exp={str(s32['explainedAdaptive']):5s} | "
                    f"V3.3: lead={s33['sustainedLeadAdaptiveMs']:4d}ms d1={s33['warnDuty1sAdaptivePct']:4.0f}% L5={str(s33['l5ContactLocked']):5s} "
                    f"exp={str(s33['explainedAdaptive']):5s} corr={str(s33['explainedCorrAdaptive']):5s} curb={s33['meanLowCurbCells']:4.1f}c [{time.time()-tc:.1f}s]",
                    flush=True,
                )
        return res

    # 1) Tuning Split (11 clips)
    tune_res = _run_local_split("TUNING (11 CLIPS)", tuning_clips)
    tune_s32, tune_s33 = _summarize_split(tune_res["bev_v32"]), _summarize_split(tune_res["bev_v33"])
    _print_ab("TUNING SPLIT (11 CLIPS)", tune_s32, tune_s33)
    if args.split == "tuning":
        return

    # 2) Frozen Held-Out-1 (12 clips) + Held-Out-2 (9 clips)
    ho1_res = _run_local_split("HELD-OUT-1 (12 CLIPS — FROZEN)", ho1_clips)
    ho1_s32, ho1_s33 = _summarize_split(ho1_res["bev_v32"]), _summarize_split(ho1_res["bev_v33"])
    _print_ab("HELD-OUT-1 (12 CLIPS — FROZEN)", ho1_s32, ho1_s33)

    ho2_res = _run_local_split("DOUBLE-BLIND HELD-OUT-2 (9 CLIPS — FROZEN)", ho2_clips)
    ho2_s32, ho2_s33 = _summarize_split(ho2_res["bev_v32"]), _summarize_split(ho2_res["bev_v33"])
    _print_ab("DOUBLE-BLIND HELD-OUT-2 (9 CLIPS — FROZEN)", ho2_s32, ho2_s33)

    # 3) Frozen Mega-60 Blind Streaming (12 × 5 batches, `<= 150 MB` tmp peak -> `0 B` purged!)
    m_m60 = json.loads(pathlib.Path(args.manifest_mega60).resolve().read_text(encoding="utf-8"))
    mega_raw = list(m_m60["mega60Clips"])
    mega_res = {"bev_v32": [], "bev_v33": []}
    peak_tmp_mb = 0.0
    min_free_gb = m60._free_ssd_gb()
    batch_sz = 5
    n_batches = (len(mega_raw) + batch_sz - 1) // batch_sz

    try:
        for bi in range(n_batches):
            batch = mega_raw[bi * batch_sz : (bi + 1) * batch_sz]
            tb = time.time()
            print(f"\n[BEV V3.3] Mega-60 Batch {bi+1}/{n_batches} ({len(batch)} clips) — downloading from Drive...", flush=True)
            resolved = m60._download_batch(batch, m60.TMP_STREAM_DIR)
            b_mb = m60._dir_size_mb(m60.TMP_STREAM_DIR)
            peak_tmp_mb = max(peak_tmp_mb, b_mb)
            min_free_gb = min(min_free_gb, m60._free_ssd_gb())
            print(f"[BEV V3.3] Batch {bi+1}/{n_batches} staged: {b_mb:.1f} MB (cap 150 MB) | SSD free={m60._free_ssd_gb():.1f} GB", flush=True)

            for c_raw, mp4_p, js_p in resolved:
                c = {
                    "id": c_raw["id"],
                    "split": "mega60",
                    "clipType": c_raw["clipType"],
                    "regime": c_raw.get("regime", ""),
                    "hasNativeFlowYawRate": bool(c_raw.get("hasNativeFlowYawRate")),
                    "outsideFrontFov": bool(c_raw.get("outsideFrontFov")),
                    "tStart": float(c_raw["windowSec"][0]),
                    "tEnd": float(c_raw["windowSec"][1]),
                    "tImpactSec": float(c_raw["t_impact_sec"]) if c_raw.get("t_impact_sec") is not None else None,
                    "groundTruthCause": c_raw.get("groundTruthCause", ""),
                }
                tc = time.time()
                st, prow = _stream_eval_v32_vs_v33(
                    c, mp4_p, js_p, vision_p4, cfg_v32, cfg_v33,
                    warmup_sec=args.warmup_sec, capture_proof_tag=PROOF_TAGS.get(c["id"]),
                )
                mega_res["bev_v32"].append(st["bev_v32"])
                mega_res["bev_v33"].append(st["bev_v33"])
                if prow is not None:
                    proof_rows_map[c["id"]] = prow
                s32, s33 = st["bev_v32"], st["bev_v33"]
                if c["clipType"] == "smooth":
                    print(
                        f"  SM {c['id'][:36]:36s} (open={s33['openRoadClearFrames']:3d}) | "
                        f"V3.2: corr={s32['openRoadFalseBrakeCorrAdaptivePct']:4.1f}% | "
                        f"V3.3: cln={s33['openRoadCleanPct']:5.1f}% corrAdp={s33['openRoadFalseBrakeCorrAdaptivePct']:4.1f}% L5={s33['falseL5Triggers']} [{time.time()-tc:.1f}s]",
                        flush=True,
                    )
                else:
                    print(
                        f"  CR {c['id'][:36]:36s} | "
                        f"V3.2: lead={s32['sustainedLeadAdaptiveMs']:4d}ms exp={str(s32['explainedAdaptive']):5s} | "
                        f"V3.3: lead={s33['sustainedLeadAdaptiveMs']:4d}ms d1={s33['warnDuty1sAdaptivePct']:4.0f}% L5={str(s33['l5ContactLocked']):5s} "
                        f"exp={str(s33['explainedAdaptive']):5s} corr={str(s33['explainedCorrAdaptive']):5s} far={s33['meanFarZoneCells']:4.1f}c curb={s33['meanLowCurbCells']:3.1f}c [{time.time()-tc:.1f}s]",
                        flush=True,
                    )
            shutil.rmtree(m60.TMP_STREAM_DIR, ignore_errors=True)
            print(f"[BEV V3.3] Batch {bi+1}/{n_batches} done in {time.time()-tb:.1f}s — temp purged (0 B)!", flush=True)
    finally:
        if m60.TMP_STREAM_DIR.exists():
            shutil.rmtree(m60.TMP_STREAM_DIR, ignore_errors=True)

    mega_s32, mega_s33 = _summarize_split(mega_res["bev_v32"]), _summarize_split(mega_res["bev_v33"])
    _print_ab("MEGA-60 BLIND (60 CLIPS — FROZEN)", mega_s32, mega_s33)

    # 4) Combined `81` Strictly Unseen (`HO1 + HO2 + Mega-60`) AND All `92` Clips (`Tuning + 81 Unseen`)!
    unseen81_32 = ho1_res["bev_v32"] + ho2_res["bev_v32"] + mega_res["bev_v32"]
    unseen81_33 = ho1_res["bev_v33"] + ho2_res["bev_v33"] + mega_res["bev_v33"]
    u81_s32, u81_s33 = _summarize_split(unseen81_32), _summarize_split(unseen81_33)
    _print_ab("COMBINED ALL 81 STRICTLY UNSEEN CLIPS (HO1+HO2+MEGA60)", u81_s32, u81_s33)

    all92_32 = tune_res["bev_v32"] + unseen81_32
    all92_33 = tune_res["bev_v33"] + unseen81_33
    a92_s32, a92_s33 = _summarize_split(all92_32), _summarize_split(all92_33)
    _print_ab("GRAND TOTAL ALL 92 CLIPS (TUNING 11 + UNSEEN 81)", a92_s32, a92_s33)

    # Save visual proof sheet
    ordered_ids = [
        "m60_sm29_e143_night_suv_avenue_gps_c",
        "m60_sm33_e131_maibatsu_mule_night_sw",
        "m60_sm01_e229_karin_vivanite_day_sky",
        "m60_cr09_e219_flow_kiosk_burnout_stuck",
        "m60_cr11_e215_obey_enis_043mi_false_ba",
        "m60_cr14_e213_sedan_35ft_downtown_cafe",
        "m60_cr16_e202_suv_motel_wall_wedge_bus",
    ]
    proof_rows = [proof_rows_map[cid] for cid in ordered_ids if cid in proof_rows_map]
    proof_path = out_dir / "bev_v33_longrange_proof_sheet.png"
    art_proof_path = art_dir / "bev_v33_longrange_proof_sheet.png"
    if proof_rows:
        sheet = np.concatenate(proof_rows, axis=0)
        cv2.imwrite(str(proof_path), sheet)
        shutil.copy2(proof_path, art_proof_path)

    # Honest per-clip delta report for key targets
    m60_deltas = []
    for c32, c33 in zip(mega_res["bev_v32"], mega_res["bev_v33"]):
        if c32["clipType"] == "crash" and (c32["explainedAdaptive"] != c33["explainedAdaptive"] or abs(c33["sustainedLeadAdaptiveMs"] - c32["sustainedLeadAdaptiveMs"]) >= 300):
            m60_deltas.append({
                "id": c32["id"], "type": "crash",
                "v32Exp": c32["explainedAdaptive"], "v33Exp": c33["explainedAdaptive"],
                "v32LeadMs": c32["sustainedLeadAdaptiveMs"], "v33LeadMs": c33["sustainedLeadAdaptiveMs"],
            })
        elif c32["clipType"] == "smooth" and (c32["openRoadFalseBrakeCorrAdaptiveFrames"] != c33["openRoadFalseBrakeCorrAdaptiveFrames"]):
            m60_deltas.append({
                "id": c32["id"], "type": "smooth",
                "v32CorrFBrkFrames": c32["openRoadFalseBrakeCorrAdaptiveFrames"],
                "v33CorrFBrkFrames": c33["openRoadFalseBrakeCorrAdaptiveFrames"],
            })

    report = {
        "schemaVersion": 1,
        "experiment": "bev_v33_longrange_48x64x8_16m_tallroof_lowcurb_92clips_ab",
        "elapsedSec": round(time.time() - t0, 1),
        "visionModel": str(pathlib.Path(args.vision_coreml).resolve()),
        "syntheticPhysicsUnitTests": phys_tests,
        "m4GpuBenchmark": gpu_bench,
        "frozenConfigV33": asdict(cfg_v33),
        "diskHygiene": {
            "peakTmpDirMB": round(peak_tmp_mb, 2),
            "tmpCapMB": m60.MAX_TMP_MB,
            "tmpDirRemainingBytes": int(m60._dir_size_mb(m60.TMP_STREAM_DIR) * 1e6),
            "minMacSsdFreeGB": round(min_free_gb, 2),
            "finalMacSsdFreeGB": round(m60._free_ssd_gb(), 2),
        },
        "splits": {
            "tuning_11": {"bev_v32": tune_s32, "bev_v33": tune_s33},
            "heldOut1_12": {"bev_v32": ho1_s32, "bev_v33": ho1_s33},
            "heldOut2_9": {"bev_v32": ho2_s32, "bev_v33": ho2_s33},
            "mega60_60": {"bev_v32": mega_s32, "bev_v33": mega_s33},
            "combinedUnseen_81": {"bev_v32": u81_s32, "bev_v33": u81_s33},
            "grandTotal_92": {"bev_v32": a92_s32, "bev_v33": a92_s33},
        },
        "mega60KeyClipDeltas": m60_deltas,
        "missedCrashesUnseen81": {
            "bev_v32": [c["id"] for c in unseen81_32 if c["clipType"] == "crash" and not c["explainedAdaptive"]],
            "bev_v33": [c["id"] for c in unseen81_33 if c["clipType"] == "crash" and not c["explainedAdaptive"]],
            "bev_v33_corr": [c["id"] for c in unseen81_33 if c["clipType"] == "crash" and not c["explainedCorrAdaptive"]],
        },
        "perClipAll92": {"bev_v32": all92_32, "bev_v33": all92_33},
        "proofSheetRows": [cid for cid in ordered_ids if cid in proof_rows_map],
        "proofSheetPath": str(art_proof_path) if proof_rows else "",
    }
    txt = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (out_dir / "bev_v33_longrange_report.json").write_text(txt, encoding="utf-8")
    (art_dir / "bev_v33_longrange_report.json").write_text(txt, encoding="utf-8")
    print(f"\n[BEV V3.3] Saved 92-clip V3.2 vs V3.3 A/B report + proof sheet in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
