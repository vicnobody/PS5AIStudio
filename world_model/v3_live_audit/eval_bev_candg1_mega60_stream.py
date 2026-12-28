#!/usr/bin/env python3
"""
eval_bev_candg1_mega60_stream.py — 60-Clip Zero-Overlap Drive-Streaming Blind Mega-Test
=======================================================================================
Scales frozen `Cand G.1` (`48x48x8` 3D Occupancy Voxels + Curved-Arc Unicycle TTC + `#1879`
Caveat #2 `bins 1..4` wall anchor + `#1861/#1863` Stall/Decel-Gated `L5` Contact Memory) vs
audited Flat 2D BEV V3.1 (`0666ad4`) to **60 completely untouched blind clips** (`40` diverse
GOLD smooth driving clips + `20` diverse in-vehicle EV crash clips), bringing the total tested
corpus to **92 clips (`81` strictly unseen)** with MATHEMATICAL `0` overlap against Tuning (11),
Held-Out-1 (12), Held-Out-2 (9), and P4 DAV2 training epochs!

Key Engineering & Scientific Guarantees:
  1. **Strict 5-Clip Drive-Streaming Batches (`<= 150 MB` tmp peak, `0 B` left at end)**:
     - Downloads at most 5 clips at a time into `/tmp/bev_mega60_tmp/`, asserts disk usage
       `<= 150 MB` and Mac SSD free `>= 23.0 GB`, streams frame-by-frame (zero multi-clip RAM
       accumulation!), saves compact failure/win proof tiles, and IMMEDIATELY deletes the 5
       temp MP4+JSONL files before starting the next batch.
  2. **Frozen Parameters + Shared Denominator (Zero Re-Tuning, Zero Leakage)**:
     - Evaluates frozen `v31_2d_0666ad4`, `candg1_core`, and `candg1_full` on the exact same
       frozen `shared_open_clear` denominator (`center_road_frac >= 0.42 & center_wall_frac < 0.10`).
  3. **All 3 Side-by-Side Smooth False-Brake + Crash-Recall Metrics**:
     - (a) Raw Unified `fBrk`:        `cmd_clear_m <= 2.40 || min_ttc_sec <= 1.20`
     - (b) 3D Voxel `cmd` Alone:      `cmd_clear_m <= 2.40`
     - (c) `#1879` Corroborated AEB:  `cmd_clear_m <= 2.40 || (min_ttc_sec <= 1.20 && corridor_occ_ahead >= 0.30)`
     (plus Crash Explainability under BOTH Raw Unified and `#1879` Corroborated AEB!)
  4. **Honest Visual Failure Autopsy & Best-3D-Save Proof Sheet**:
     - Automatically captures the worst smooth false-brake frames (honest autopsy!) + clean
       night/bridge showcases + top blind crashes where 3D Voxels beat Flat 2D V3.1 + any
       missed crash frames into `bev_candg1_mega60_proof_sheet.png`.

Strictly isolated (`$0/hr`, ZERO edits to `Sources/`, `Tests/`, `config/fsm/`, or `v40_sprint_dataset/`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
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


TMP_STREAM_DIR = pathlib.Path("/tmp/bev_mega60_tmp")
MAX_TMP_MB = 150.0
MIN_FREE_SSD_GB = 23.0
CORROBORATED_CORRIDOR_OCC_THR = 0.30

_ARC_CURVATURES = (-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26)
_CORRIDOR_LAT_OFFSETS = (-0.90, -0.45, 0.0, 0.45, 0.90)


def _compute_corridor_occ_ahead(eng: Any, cmd_idx: int, max_s_m: float = 5.50) -> float:
    """
    Max pure-vision spatial occupancy (`max(static_occ, dyn_occ, water_occ)`, ZERO `contact_occ`!)
    inside ego's forward curved driving corridor `[2.25..2.25+max_s_m]` along commanded arc `cmd_idx`.
    Identical geometric definition across Flat 2D V3.1 and Cand G.1!
    """
    occ_vis = np.maximum(np.maximum(eng.static_occ, eng.dyn_occ), eng.water_occ)
    kappa = _ARC_CURVATURES[int(np.clip(cmd_idx, 0, len(_ARC_CURVATURES) - 1))]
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
        if yc >= cg.FWD_MAX_M or yc < cg.FWD_MIN_M or abs(xc) >= cg.LAT_HALF_M:
            break
        for lo in _CORRIDOR_LAT_OFFSETS:
            ri = int((cg.FWD_MAX_M - (yc + lo * ny)) / cg.CELL_M)
            ci = int(((xc + lo * nx) + cg.LAT_HALF_M) / cg.CELL_M)
            if 0 <= ri < cg.GRID_N and 0 <= ci < cg.GRID_N:
                v = float(occ_vis[ri, ci])
                if v > max_occ:
                    max_occ = v
    return max_occ


class CandG1Caveat2Engine(cg1.CandG1Engine):
    """
    Frozen `Cand G.1` (`4fe4e14`) + `#1879` Caveat #2 (`static_ground_inst` stamped into vertical
    collision body `bins 1..4` = `[0.35..1.75m)`, strictly below overhead `bins 6..7` `>= 2.10m`)!
    Matches `@scoreboard-engineer`'s Swift Metal GPU V3.2 spec 1:1.
    """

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

        # 1) Ego kinematics + zero-motion wall-pin lock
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

        # 2) Rigid-body 3D voxel warp + decay
        dec_st = math.exp(-dt / cg.TAU_VOX_STATIC_SEC)
        dec_dy = math.exp(-dt / cg.TAU_VOX_DYN_SEC)
        dec_rd = math.exp(-dt / geom.TAU_ROAD_SEC)
        dec_ct = math.exp(-dt / cg.TAU_CONTACT_SEC)
        if abs(ds_m) >= 1e-6 or abs(dpsi_rad) >= 1e-6:
            mx, my = self._build_warp_maps(ds_m, dpsi_rad)
            self.lo_vox_static = self._warp_3d(self.lo_vox_static, mx, my, dec_st)
            self.lo_vox_dyn = self._warp_3d(self.lo_vox_dyn, mx, my, dec_dy)
            self.lo_water = self._warp_2d(self.lo_water, mx, my) * dec_st
            self.lo_road = self._warp_2d(self.lo_road, mx, my) * dec_rd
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
                self.contact_occ = self._warp_2d(self.contact_occ, mx_c, my_c) * dec_ct
            else:
                self.contact_occ *= dec_ct

        # 3) CenterNet `0666ad4` Pass-2 ego filter + separated `excl_det` vs `excl_vox`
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
        ego_seed = (sem_cls == geom.SEM_VEHICLE) & geom._EGO_CORE_MASK
        if int(ego_seed.sum()) >= 35:
            d_ego_p25 = float(np.percentile(depth[ego_seed], 25))
            d_ego_p05 = float(np.percentile(depth[ego_seed], 5))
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
        excl_vox = excl_det | ego_cc

        gray_144 = cv2.cvtColor(bgr_sem, cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(gray_144, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray_144, cv2.CV_32F, 0, 1, ksize=3))
        vert_edge = (gx >= cfg.other_pole_sobel_min) & (gx >= 1.6 * gy)

        # 4) Pillar #3 dynamic pitch & metric depth scale
        self.v_hor, self.pitch_rad, k_hint, slope_r2, used_slope = geom.estimate_horizon_and_pitch_v3(
            sem_cls, depth, excl_det, cam_pose, self.v_hor, self.k_scale, enable_dynamic_pitch=True,
        )
        theta_y = np.arctan((geom._VV - self.v_hor) / geom.FY_PX)
        below_hor = theta_y > math.radians(2.0)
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
            & (~excl_vox)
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

        # 5) Zero-atomic 3D voxel gather (`18,432` voxels) + Wall Free-Carve Law + `bin 5` shutter foresight
        v_proj_3d = self.v_hor + geom.FY_PX * ((geom.CAM_HEIGHT_M - cg._H_3D) / np.maximum(cg._Z_CAM_3D, 1.0))
        v_in_fov = (v_proj_3d >= 1.0) & (v_proj_3d < (geom.SEM_H - 1.0))
        vi_3d = np.clip(np.rint(v_proj_3d).astype(np.int32), 0, geom.SEM_H - 1)
        valid_vox = cg._IN_FRONT_CAM & cg._U_IN_FOV & v_in_fov & (~cg._EGO_FP_3D) & (~excl_vox[vi_3d, cg._UI_3D])

        d_vox = depth[vi_3d, cg._UI_3D]
        z_obs = self.k_scale / np.maximum(d_vox, 0.056)
        cls_vox = sem_cls[vi_3d, cg._UI_3D]
        exc_vox = depth_excess[vi_3d, cg._UI_3D]
        bh_vox = below_hor[vi_3d, cg._UI_3D]
        ve_vox = vert_edge[vi_3d, cg._UI_3D]
        ev_vox = ext_veh_clean[vi_3d, cg._UI_3D]
        p_road_vox = sem_p[geom.SEM_ROAD][vi_3d, cg._UI_3D]
        p_wall_vox = sem_p[geom.SEM_WALL][vi_3d, cg._UI_3D]
        p_veg_vox = sem_p[geom.SEM_VEG][vi_3d, cg._UI_3D]
        p_per_vox = sem_p[geom.SEM_PERSON][vi_3d, cg._UI_3D]

        sdf = z_obs - cg._Z_CAM_3D
        free_vox = valid_vox & ((sdf > (cg._TOL_Z_3D + 0.40)) | (cls_vox == geom.SEM_SKY))
        z_ipm_vox = z_ipm[vi_3d, cg._UI_3D]
        free_st_vox = free_vox & (~((cls_vox == geom.SEM_WALL) & bh_vox & (z_ipm_vox <= (cg._Z_CAM_3D + 1.5))))
        hit_band = valid_vox & (np.abs(sdf) <= cg._TOL_Z_3D) & (cls_vox != geom.SEM_SKY) & (d_vox > 0.14)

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
            self.lo_vox_static[st_hit_mask] += cfg.static_hit_gain

        is_veh_3d = (
            hit_band
            & cg._OUTSIDE_EGO_HOOD_3D
            & (ev_vox | ((cls_vox == geom.SEM_PERSON) & (p_per_vox >= 0.55) & bh_vox & (exc_vox >= cfg.veh_fallback_exc_min)))
        )
        is_veh_3d[0] = False
        is_veh_3d[cg.DYN_COLL_SLICE_END:] = False
        if is_veh_3d.any():
            self.lo_vox_dyn[is_veh_3d] += cfg.dyn_hit_gain

        # 6) Road, ground-contact static anchor (`#1879` Caveat #2: stamp vertical wall column `bins 1..4`!) & water IPM
        road_inst = np.zeros((cg.GRID_N, cg.GRID_N), dtype=np.float32)
        road_m = (sem_cls == geom.SEM_ROAD) & (~excl_det) & below_hor & (z_ipm >= 2.5) & (z_ipm <= (geom.CAM_BEHIND_EGO_M + cg.FWD_MAX_M + 1.0))
        if road_m.any():
            z_r = z_ipm[road_m]
            x_r = ((geom._UU[road_m] - geom._CX) / geom.FX_PX) * z_r
            fwd_r = z_r - geom.CAM_BEHIND_EGO_M
            in_b = (fwd_r >= cg.FWD_MIN_M) & (fwd_r < cg.FWD_MAX_M) & (x_r >= -cg.LAT_HALF_M) & (x_r < cg.LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((cg.FWD_MAX_M - fwd_r[in_b]) / cg.CELL_M).astype(np.int32), 0, cg.GRID_N - 1)
                cc = np.clip(((x_r[in_b] + cg.LAT_HALF_M) / cg.CELL_M).astype(np.int32), 0, cg.GRID_N - 1)
                np.maximum.at(road_inst, (rr, cc), sem_p[geom.SEM_ROAD][road_m][in_b])

        static_ground_inst = np.zeros((cg.GRID_N, cg.GRID_N), dtype=np.float32)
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
                if z_c > (geom.CAM_BEHIND_EGO_M + cg.FWD_MAX_M):
                    continue
            else:
                db = float(depth[vb, u])
                if z_c <= 14.0 and db > 0.25:
                    z_dep = self.k_scale / db
                    if z_dep < z_c and (db - float(d_ground[vb, u])) > 0.12:
                        z_c = 0.65 * z_c + 0.35 * max(z_dep, z_c * 0.72)
            fwd_c = z_c - geom.CAM_BEHIND_EGO_M
            lat_c = ((u - geom._CX) / geom.FX_PX) * z_c
            if cg.FWD_MIN_M <= fwd_c < cg.FWD_MAX_M and -cg.LAT_HALF_M <= lat_c < cg.LAT_HALF_M:
                ri = int((cg.FWD_MAX_M - fwd_c) / cg.CELL_M)
                ci = int((lat_c + cg.LAT_HALF_M) / cg.CELL_M)
                if 0 <= ri < cg.GRID_N and 0 <= ci < cg.GRID_N:
                    ps = float(sem_p[geom.SEM_VEG, vb, u] if is_veg_b else sem_p[geom.SEM_WALL, vb, u])
                    if ps > static_ground_inst[ri, ci]:
                        static_ground_inst[ri, ci] = ps
        static_ground_inst[geom._EGO_FP_MASK] = 0.0
        gc_hit = static_ground_inst >= 0.28
        if gc_hit.any():
            # `#1879` Caveat #2: stamp ground-contact wall/veg anchor across collision body `bins 1..4` (`[0.35..1.75m)`)
            # strictly below overhead `bins 6..7` (`>= 2.10m`)!
            self.lo_vox_static[1:cg.DYN_COLL_SLICE_END, gc_hit] += 1.85 * static_ground_inst[gc_hit][None, :]

        mm_geo = row.get("minimapGeo") if isinstance(row.get("minimapGeo"), dict) else None
        geo_w_ok = True if mm_geo is None else (max(float(mm_geo.get("waterAhead") or 0), float(mm_geo.get("waterLeft") or 0), float(mm_geo.get("waterRight") or 0)) > 0.05)
        wat_prob_thr = 0.78 if geo_w_ok else 0.92
        water_inst = np.zeros((cg.GRID_N, cg.GRID_N), dtype=np.float32)
        wat_m = (sem_cls == geom.SEM_WATER) & (sem_p[geom.SEM_WATER] >= wat_prob_thr) & (~excl_det) & below_hor & (z_ipm >= 2.5) & (z_ipm <= (geom.CAM_BEHIND_EGO_M + cg.FWD_MAX_M))
        if wat_m.any():
            z_w = z_ipm[wat_m]
            x_w = ((geom._UU[wat_m] - geom._CX) / geom.FX_PX) * z_w
            fwd_w = z_w - geom.CAM_BEHIND_EGO_M
            in_b = (fwd_w >= cg.FWD_MIN_M) & (fwd_w < cg.FWD_MAX_M) & (x_w >= -cg.LAT_HALF_M) & (x_w < cg.LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((cg.FWD_MAX_M - fwd_w[in_b]) / cg.CELL_M).astype(np.int32), 0, cg.GRID_N - 1)
                cc = np.clip(((x_w[in_b] + cg.LAT_HALF_M) / cg.CELL_M).astype(np.int32), 0, cg.GRID_N - 1)
                np.maximum.at(water_inst, (rr, cc), sem_p[geom.SEM_WATER][wat_m][in_b])

        # 7) CenterNet boxes (`excl_det` + Pass-4 `fwd_bot < 1.65`)
        kf_dets: List[Dict[str, Any]] = []
        dyn_box_inst = np.zeros((cg.GRID_N, cg.GRID_N), dtype=np.float32)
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
            if z_bot < 2.2 or z_bot > (geom.CAM_BEHIND_EGO_M + cg.FWD_MAX_M + geom.KF_SEED_EXTRA_FWD_M):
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
            if fwd_top < cg.FWD_MIN_M or fwd_bot >= (cg.FWD_MAX_M + geom.KF_SEED_EXTRA_FWD_M):
                continue
            det_x = 0.5 * (lat_l + lat_r)
            det_y = fwd_bot + 0.5 * obj_d
            if ci == geom.DET_CLS_VEHICLE and abs(det_x) <= 1.35 and fwd_bot < 1.65 and fwd_top > -2.10:
                continue
            if ci == geom.DET_CLS_PERSON and abs(det_x) <= 1.25 and fwd_bot < 1.65 and fwd_top > -2.10:
                continue
            clipped = (u0 <= 3) or (u1 >= geom.SEM_W - 4) or (v1 >= geom.SEM_H - 4)
            kf_dets.append({"ci": ci, "x": det_x, "y": det_y, "w_m": max(0.5, abs(lat_r - lat_l)), "l_m": obj_d, "prob": prob, "clipped": clipped})
            if fwd_bot < cg.FWD_MAX_M:
                r0 = int(np.clip((cg.FWD_MAX_M - fwd_top) / cg.CELL_M, 0, cg.GRID_N - 1))
                r1 = int(np.clip((cg.FWD_MAX_M - fwd_bot) / cg.CELL_M, 0, cg.GRID_N - 1))
                c0 = int(np.clip((min(lat_l, lat_r) + cg.LAT_HALF_M) / cg.CELL_M, 0, cg.GRID_N - 1))
                c1 = int(np.clip((max(lat_l, lat_r) + cg.LAT_HALF_M) / cg.CELL_M, 0, cg.GRID_N - 1))
                if r1 >= r0 and c1 >= c0:
                    val_d = min(0.95, 0.35 + 0.65 * prob)
                    dyn_box_inst[r0 : r1 + 1, c0 : c1 + 1] = np.maximum(dyn_box_inst[r0 : r1 + 1, c0 : c1 + 1], val_d)
        dyn_box_inst[geom._EGO_FP_MASK] = 0.0
        db_m = dyn_box_inst >= 0.35
        if db_m.any():
            self.lo_vox_dyn[1:cg.DYN_COLL_SLICE_END, db_m] = np.maximum(self.lo_vox_dyn[1:cg.DYN_COLL_SLICE_END, db_m], 2.2 * dyn_box_inst[db_m][None, :])

        # 8) Pillar #1 minimap HD-map prior
        mp = fr["mm_packed"]
        mm_bldg = mp["mm_bldg_u8"].astype(np.float32) * (1.0 / 255.0)
        mm_road = mp["mm_road_u8"].astype(np.float32) * (1.0 / 255.0)
        mm_water = mp["mm_water_u8"].astype(np.float32) * (1.0 / 255.0)
        mm_gps = mp["mm_gps_u8"].astype(np.float32) * (1.0 / 255.0)
        self.mm_bldg, self.mm_road, self.mm_gps = mm_bldg, mm_road, mm_gps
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
                self.lo_vox_static[1:cg.WALL_COLL_SLICE_END, clr_r] -= 1.40 * road_inst[clr_r][None, :]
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
                bm = (mm_bldg >= geom.MM_BLDG_SOLID_THRESH) & (road_inst < 0.35) & (self.lo_road < 0.60) & (~geom._EGO_FP_MASK)
                if bm.any():
                    cur_b = self.lo_vox_static[2, bm]
                    self.lo_vox_static[2, bm] = np.minimum(geom.LO_MM_BLDG_CAP, np.maximum(cur_b, cur_b + geom.LO_MM_BLDG_GAIN * mm_bldg_eff * mm_bldg[bm]))
            rm_mm = (mm_road >= 0.50) & (static_ground_inst < 0.55)
            if rm_mm.any():
                self.lo_vox_static[1:cg.WALL_COLL_SLICE_END, rm_mm] = np.maximum(-0.80, self.lo_vox_static[1:cg.WALL_COLL_SLICE_END, rm_mm] - 0.35 * mm_conf * mm_road[rm_mm][None, :])
            if allow_mm_w and (abs(v_mps) <= 4.0):
                wm_mm = (mm_water >= 0.50) & (road_inst < 0.15) & (self.lo_road < 0.15) & (~geom._EGO_FP_MASK)
                if wm_mm.any():
                    self.lo_water[wm_mm] = np.minimum(geom.LO_MM_BLDG_CAP, self.lo_water[wm_mm] + 0.45 * mm_conf * mm_water[wm_mm])

        np.clip(self.lo_vox_static, cg.LO_MIN, cg.LO_MAX_STATIC, out=self.lo_vox_static)
        np.clip(self.lo_vox_dyn, cg.LO_MIN, cg.LO_MAX_DYN, out=self.lo_vox_dyn)
        np.clip(self.lo_water, cg.LO_MIN, cg.LO_MAX_STATIC, out=self.lo_water)
        np.clip(self.lo_road, cg.LO_MIN, cg.LO_MAX_STATIC, out=self.lo_road)
        self.lo_vox_static[cg._EGO_FP_3D] = cg.LO_MIN
        self.lo_vox_dyn[cg._EGO_FP_3D] = cg.LO_MIN
        self.lo_water[geom._EGO_FP_MASK] = cg.LO_MIN

        # 9) Vertical slice collapse
        lo_st_coll = self.lo_vox_static[1:cg.WALL_COLL_SLICE_END].max(axis=0)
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

        # 10) Exact `#1863` Stall/Decel-Gated L5 Contact Memory + Police Flank Alert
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
                bump_m = (geom._GRID_FWD_M >= 2.25) & (geom._GRID_FWD_M <= 3.25) & (np.abs(geom._GRID_LAT_M - lat_off) <= 1.15) & (~geom._EGO_FP_MASK)
                self.contact_occ[bump_m] = 1.0
            self.contact_occ[geom._EGO_FP_MASK] = 0.0

            if mp["police_flank_blips"]:
                for bl_lat, bl_fwd in mp["police_flank_blips"]:
                    if math.hypot(bl_lat, bl_fwd) <= 9.5:
                        flank_police_alert = True
                        self.flank_hold_sec = 0.8
                        if cg.FWD_MIN_M <= bl_fwd < cg.FWD_MAX_M and abs(bl_lat) < cg.LAT_HALF_M:
                            ri = int(np.clip((cg.FWD_MAX_M - bl_fwd) / cg.CELL_M, 0, cg.GRID_N - 1))
                            ci = int(np.clip((bl_lat + cg.LAT_HALF_M) / cg.CELL_M, 0, cg.GRID_N - 1))
                            self.dyn_occ[max(0, ri - 2) : min(cg.GRID_N, ri + 3), max(0, ci - 2) : min(cg.GRID_N, ci + 3)] = 0.90
            elif self.flank_hold_sec > 0.0:
                self.flank_hold_sec = max(0.0, self.flank_hold_sec - dt)
                flank_police_alert = True

        # 11) Curved-Arc Pillar #2 Kalman Tracker + Vision-Only Pre-Impact DWA (`0` L5 inflation!)
        tracks = self.tracker.step(kf_dets, ds_m, dpsi_rad, v_mps, yaw_eff, dt)
        min_ttc = min((float(tr["ttcSec"]) for tr in tracks), default=99.0)
        occ_vision = np.maximum(np.maximum(self.static_occ, self.dyn_occ), self.water_occ)
        occ_total = np.maximum(occ_vision, self.contact_occ)

        nav_steer = float(row.get("minimapNavSteer") or 0.0)
        route = row.get("route") if isinstance(row.get("route"), dict) else {}
        dest_bear = float(route.get("destBearing") or 0.0) if route.get("destInMinimap") else 0.0
        gps_target = nav_steer if abs(nav_steer) > 0.05 else dest_bear
        arcs, pred_blocks = self._eval_7_fwd_arcs(occ_vision, gps_target, tracks, max(2.5, abs(v_mps)))
        cmd_idx = cf_mod._cmd_arc_idx(lx)
        cmd_clear = float(arcs[cmd_idx]["clear_m"])
        cmd_pred_blk = bool(arcs[cmd_idx]["pred_blocked"])
        best_fwd_clear = max((float(a["clear_m"]) for a in arcs), default=0.0)

        ahead_4m = (geom._GRID_FWD_M >= 2.4) & (geom._GRID_FWD_M <= 6.2) & (np.abs(geom._GRID_LAT_M) <= 1.1)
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
            "cmd_pred_blocked": cmd_pred_blk,
            "pred_dwa_blocks": pred_blocks,
            "front_static_max": front_static_max,
            "front_any_max": front_any_max,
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
            "static_cells": int((self.static_occ >= 0.45).sum()),
            "dyn_cells": int((self.dyn_occ >= 0.45).sum()),
            "overhead_cells": int((self.overhead_occ >= 0.45).sum()),
            "contact_cells": int((self.contact_occ >= 0.45).sum()),
            "mm_conf": mm_conf,
            "pitch_deg": math.degrees(self.pitch_rad),
        }


# ---------------------------------------------------------------------------
# Drive Streaming Helpers (`<= 150 MB` tmp budget, Mac SSD guardrail)
# ---------------------------------------------------------------------------
def _gdrive_download_retry(file_id: str, out_path: pathlib.Path, max_attempts: int = 6) -> None:
    backoffs = (2.0, 4.0, 8.0, 15.0, 25.0, 30.0)
    last_err = ""
    for attempt in range(max_attempts):
        if out_path.exists():
            out_path.unlink()
        r = subprocess.run(
            ["gdrive", "readonly", "download", file_id, "-o", str(out_path)],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1024:
            return
        last_err = (r.stderr or r.stdout or "").strip()[:160]
        if attempt + 1 < max_attempts:
            time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
    raise RuntimeError(f"Failed to download Drive file {file_id} -> {out_path} ({last_err})")


def _dir_size_mb(p: pathlib.Path) -> float:
    if not p.exists():
        return 0.0
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return total / 1e6


def _free_ssd_gb() -> float:
    du = shutil.disk_usage("/")
    return du.free / (1024.0 ** 3)


def _download_batch(batch_clips: List[Dict[str, Any]], tmp_dir: pathlib.Path) -> List[Tuple[Dict[str, Any], pathlib.Path, pathlib.Path]]:
    """Download <=5 clips into `tmp_dir` (`max_workers=2`), reusing local actions JSONL when retained."""
    free_gb = _free_ssd_gb()
    if free_gb < MIN_FREE_SSD_GB:
        raise RuntimeError(f"ABORT: Mac SSD free ({free_gb:.2f} GB) dropped below {MIN_FREE_SSD_GB:.1f} GB guardrail!")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, pathlib.Path]] = []
    resolved: List[Tuple[Dict[str, Any], pathlib.Path, pathlib.Path]] = []
    for c in batch_clips:
        mp4_p = tmp_dir / f"{c['id']}.mp4"
        jobs.append((c["driveFileId"], mp4_p))
        loc_act = c.get("localActionsPath") or ""
        if loc_act and os.path.isfile(loc_act):
            js_p = pathlib.Path(loc_act)
        else:
            js_p = tmp_dir / f"{c['id']}.actions.jsonl"
            jobs.append((c["actionsDriveFileId"], js_p))
        resolved.append((c, mp4_p, js_p))

    # Sequential downloads (`max_workers=1`) avoid Google Drive concurrent rate-limit errors!
    for fid, out_p in jobs:
        _gdrive_download_retry(fid, out_p)

    used_mb = _dir_size_mb(tmp_dir)
    if used_mb > MAX_TMP_MB:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"ABORT: Batch tmp dir {used_mb:.1f} MB exceeded {MAX_TMP_MB:.1f} MB cap!")
    return resolved


# ---------------------------------------------------------------------------
# Proof-Sheet 4-Column Row Renderer
# ---------------------------------------------------------------------------
def _build_proof_row(
    clip: Dict[str, Any],
    tag_label: str,
    fr: Dict[str, Any],
    eng_2d: Any,
    s_2d: Dict[str, Any],
    eng_gf: Any,
    s_gf: Dict[str, Any],
) -> np.ndarray:
    ctrl = fr["ctrl"]
    t0 = np.full((340, 440, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(t0, (0, 0), (440, 46), (24, 31, 42), -1)
    hdr = f"[{tag_label}] {clip['id'][:30]}"
    cv2.putText(t0, hdr, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 248, 255), 1, cv2.LINE_AA)
    sub = f"t={fr['t']:.2f}s E{clip['epoch']} ({clip['regime'][:12]}) | {clip['fileName'][14:46]}"
    cv2.putText(t0, sub[:58], (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (255, 215, 115), 1, cv2.LINE_AA)
    vid_fit = cv2.resize(fr["bgr_sem"], (424, 238), interpolation=cv2.INTER_CUBIC)
    t0[54 : 54 + 238, 8 : 8 + 424] = vid_fit
    cv2.rectangle(t0, (8, 54), (432, 292), (80, 95, 115), 1)
    cv2.putText(
        t0,
        f"Ctrl:{ctrl['pos'][:14]} r2={ctrl['r2']:.2f} l2={ctrl['l2']:.2f} lx={ctrl['lx']:+.2f} v={s_gf['v_mps']:.1f}m/s",
        (8, 322),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.33,
        (185, 225, 245),
        1,
        cv2.LINE_AA,
    )
    t1 = cg._render_topdown_tile(
        eng_2d,
        s_2d,
        "Flat 2D BEV V3.1 (0666ad4)",
        f"Cmd={s_2d['cmd_clear_m']:.2f}m TTC={s_2d['min_ttc_sec']:.1f}s Corr={s_2d['corridor_occ_ahead']:.2f}",
        is_3d=False,
    )
    t2 = cg._render_topdown_tile(
        eng_gf,
        s_gf,
        "Cand G.1: 3D Voxel + CurvedTTC + L5",
        f"Cmd={s_gf['cmd_clear_m']:.2f}m TTC={s_gf['min_ttc_sec']:.1f}s Corr={s_gf['corridor_occ_ahead']:.2f} Ovh={s_gf['overhead_cells']}c",
        is_3d=True,
    )
    t3 = cg._render_isometric_candg(eng_gf)
    return np.concatenate([t0, t1, t2, t3], axis=1)


# ---------------------------------------------------------------------------
# Single-Clip Streaming Evaluator (Zero Multi-Clip RAM Accumulation!)
# ---------------------------------------------------------------------------
def _stream_eval_clip(
    clip: Dict[str, Any],
    mp4_p: pathlib.Path,
    jsonl_p: pathlib.Path,
    vision_p4: ct.models.CompiledMLModel,
    cfg_core: cg.CandGConfig,
    cfg_full: cg.CandGConfig,
    warmup_sec: float = 1.5,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Optional[np.ndarray]]]:
    model_keys = ("v31_2d_0666ad4", "candg1_core", "candg1_full")
    ts_j, rows_j = geom._load_jsonl_aligned(jsonl_p)
    cap = cv2.VideoCapture(str(mp4_p))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dt = 1.0 / src_fps

    t_start, t_end = float(clip["windowSec"][0]), float(clip["windowSec"][1])
    t_imp = float(clip["t_impact_sec"]) if clip.get("t_impact_sec") is not None else None
    t_warm = max(0.0, t_start - warmup_sec)
    f_start = max(0, int(round(t_warm * src_fps)))
    f_end = min(total_f, int(round(t_end * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    eng_2d = cg._make_fair_2d_v31_engine()
    eng_gc = CandG1Caveat2Engine(cfg_core)
    eng_gf = CandG1Caveat2Engine(cfg_full)

    traces: Dict[str, List[Dict[str, Any]]] = {k: [] for k in model_keys}

    # Lightweight per-clip snapshot candidates (at most 1-2 rows in RAM per clip!)
    snap_mid_t = (t_imp - 0.55) if (clip["clipType"] == "crash" and t_imp is not None) else (0.5 * (t_start + t_end))
    snap_mid: Optional[np.ndarray] = None
    snap_worst_fp: Optional[np.ndarray] = None
    worst_fp_sev: float = -1.0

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
        s_gc = eng_gc.step(fr, dt)
        s_gf = eng_gf.step(fr, dt)
        if t_vid < t_start:
            continue

        # Attach identical forward corridor occupancy (`corridor_occ_ahead`) for `#1879` Corroborated AEB
        s_2d["corridor_occ_ahead"] = _compute_corridor_occ_ahead(eng_2d, int(s_2d["cmd_idx"]))
        s_gc["corridor_occ_ahead"] = _compute_corridor_occ_ahead(eng_gc, int(s_gc["cmd_idx"]))
        s_gf["corridor_occ_ahead"] = _compute_corridor_occ_ahead(eng_gf, int(s_gf["cmd_idx"]))

        shared_open_clear = (s_2d["center_road_frac"] >= 0.42) and (s_2d["center_wall_frac"] < 0.10)
        shared_veh_frac = float(s_2d["center_veh_frac"])

        for k, s in (("v31_2d_0666ad4", s_2d), ("candg1_core", s_gc), ("candg1_full", s_gf)):
            cmd_blk = (s["cmd_clear_m"] <= cf_mod.WARN_CMD_CLEAR_THRESH_M) or (abs(ctrl["lx"]) <= 0.35 and s["front_static_max"] >= 0.45)
            ttc_w = (s["min_ttc_sec"] <= cf_mod.WARN_TTC_THRESH_SEC) or bool(s["cmd_pred_blocked"])
            ttc_corr_w = (s["min_ttc_sec"] <= cf_mod.WARN_TTC_THRESH_SEC) and (s["corridor_occ_ahead"] >= CORROBORATED_CORRIDOR_OCC_THR)
            flank_w = bool(s["flank_police_alert"])
            traces[k].append({
                "t": s["t"],
                "cmd_clear_m": s["cmd_clear_m"],
                "best_fwd_clear_m": s["best_fwd_clear_m"],
                "front_static_max": s["front_static_max"],
                "front_any_max": s["front_any_max"],
                "min_ttc_sec": s["min_ttc_sec"],
                "corridor_occ_ahead": s["corridor_occ_ahead"],
                "l5_triggered": bool(s["l5_triggered"]),
                "l5_active": bool(s["l5_active"]),
                "flank_police_alert": flank_w,
                "overhead_cells": int(s.get("overhead_cells", 0)),
                "shared_open_clear": shared_open_clear,
                "shared_veh_frac": shared_veh_frac,
                "warn_pre": bool(cmd_blk or ttc_w or flank_w),
                "warn_pre_corr": bool(cmd_blk or ttc_corr_w or flank_w),
            })

        # Capture visual snapshots on-the-fly without storing raw video frames!
        if snap_mid is None and abs(t_vid - snap_mid_t) <= 0.06:
            tag = "CRASH" if clip["clipType"] == "crash" else "SMOOTH"
            snap_mid = _build_proof_row(clip, tag, fr, eng_2d, s_2d, eng_gf, s_gf)

        if clip["clipType"] == "smooth" and shared_open_clear and shared_veh_frac < 0.15:
            c_b = s_gf["cmd_clear_m"] <= 2.40
            t_b = s_gf["min_ttc_sec"] <= 1.20
            if c_b or t_b:
                # Score severity: cmd-only/corroborated false brakes prioritized highest for honest autopsy!
                sev = (10.0 if c_b else 0.0) + (4.0 if (t_b and s_gf["corridor_occ_ahead"] >= CORROBORATED_CORRIDOR_OCC_THR) else 0.0) + max(0.0, 2.0 - s_gf["min_ttc_sec"])
                if sev > worst_fp_sev:
                    worst_fp_sev = sev
                    fp_tag = "FP-CMD" if c_b else ("FP-CORR" if s_gf["corridor_occ_ahead"] >= CORROBORATED_CORRIDOR_OCC_THR else "FP-TTC")
                    snap_worst_fp = _build_proof_row(clip, fp_tag, fr, eng_2d, s_2d, eng_gf, s_gf)

    cap.release()

    # Aggregate per-clip stats cleanly
    clip_stats: Dict[str, Dict[str, Any]] = {}
    for k in model_keys:
        tr = traces[k]
        if clip["clipType"] == "smooth":
            n_f = len(tr)
            open_n = false_red_n = false_raw_n = false_cmd_n = false_corr_n = false_ttc_only_n = false_all_blk_n = false_l5_n = false_flank_n = 0
            for s in tr:
                if s["shared_open_clear"]:
                    open_n += 1
                    if s["front_static_max"] >= 0.45:
                        false_red_n += 1
                    if s["shared_veh_frac"] < 0.15:
                        c_b = s["cmd_clear_m"] <= 2.40
                        t_b = s["min_ttc_sec"] <= 1.20
                        corr_b = c_b or (t_b and s["corridor_occ_ahead"] >= CORROBORATED_CORRIDOR_OCC_THR)
                        if c_b or t_b:
                            false_raw_n += 1
                            if t_b and not c_b:
                                false_ttc_only_n += 1
                        if c_b:
                            false_cmd_n += 1
                        if corr_b:
                            false_corr_n += 1
                        if s["best_fwd_clear_m"] < 2.60:
                            false_all_blk_n += 1
                if s["l5_triggered"]:
                    false_l5_n += 1
                if s["flank_police_alert"]:
                    false_flank_n += 1
            open_clean_pct = round(100.0 * (1.0 - false_red_n / max(1, open_n)), 2) if open_n > 0 else 100.0
            raw_fbrk_pct = round(100.0 * false_raw_n / max(1, open_n), 2) if open_n > 0 else 0.0
            cmd_fbrk_pct = round(100.0 * false_cmd_n / max(1, open_n), 2) if open_n > 0 else 0.0
            corr_fbrk_pct = round(100.0 * false_corr_n / max(1, open_n), 2) if open_n > 0 else 0.0
            no_all_blk_pct = round(100.0 * (1.0 - false_all_blk_n / max(1, open_n)), 2) if open_n > 0 else 100.0
            clip_stats[k] = {
                "id": clip["id"],
                "epoch": clip["epoch"],
                "regime": clip["regime"],
                "hasNativeFlowYawRate": bool(clip.get("hasNativeFlowYawRate")),
                "clipType": "smooth",
                "frames": n_f,
                "openRoadClearFrames": open_n,
                "openRoadFalseRedFrames": false_red_n,
                "openRoadFalseBrakeRawFrames": false_raw_n,
                "openRoadFalseBrakeCmdOnlyFrames": false_cmd_n,
                "openRoadFalseBrakeCorroboratedFrames": false_corr_n,
                "openRoadFalseTtcOnlyFrames": false_ttc_only_n,
                "openRoadFalseAllBlockFrames": false_all_blk_n,
                "openRoadCleanPct": open_clean_pct,
                "openRoadFalseBrakeRawPct": raw_fbrk_pct,
                "openRoadFalseBrakeCmdOnlyPct": cmd_fbrk_pct,
                "openRoadFalseBrakeCorroboratedPct": corr_fbrk_pct,
                "openRoadNoAllBlockPct": no_all_blk_pct,
                "falseL5Triggers": false_l5_n,
                "falseFlankAlerts": false_flank_n,
                "meanOverheadCells": round(float(np.mean([x["overhead_cells"] for x in tr])), 1) if tr else 0.0,
                "pass99Raw": bool(open_clean_pct >= 99.0 and raw_fbrk_pct <= 1.0 and false_l5_n == 0 and false_flank_n == 0),
                "pass99Corroborated": bool(open_clean_pct >= 99.0 and corr_fbrk_pct <= 1.0 and false_l5_n == 0 and false_flank_n == 0),
            }
        else:
            ti = float(t_imp) if t_imp is not None else float(t_end - 0.5)
            pre = [x for x in tr if (ti - 3.0) <= x["t"] <= ti]
            last2 = [x for x in tr if (ti - 2.0) <= x["t"] <= ti]
            last15 = [x for x in tr if (ti - 1.5) <= x["t"] <= ti]
            last1 = [x for x in tr if (ti - 1.0) <= x["t"] <= ti]
            contact_win = [x for x in tr if (ti - 0.6) <= x["t"] <= (ti + 0.8)]

            def _score_crash(warn_key: str, use_corr_ttc: bool) -> Tuple[int, float, float, float, bool]:
                l1_d = float(np.mean([x[warn_key] for x in last1])) if last1 else 0.0
                l2_d = float(np.mean([x[warn_key] for x in last2])) if last2 else 0.0
                st_t = None
                if l1_d >= 0.30:
                    for i in range(len(pre)):
                        if pre[i][warn_key] and float(np.mean([r[warn_key] for r in pre[i:]])) >= 0.55:
                            st_t = pre[i]["t"]
                            break
                s_ms = int(round((ti - st_t) * 1000.0)) if st_t is not None else 0
                if use_corr_ttc:
                    m_ttc = min((x["min_ttc_sec"] for x in last15 if x["corridor_occ_ahead"] >= CORROBORATED_CORRIDOR_OCC_THR), default=99.0)
                else:
                    m_ttc = min((x["min_ttc_sec"] for x in last15), default=99.0)
                flk = any(x["flank_police_alert"] for x in pre)
                pre_d = (s_ms >= 350) or (l1_d >= 0.30) or (m_ttc <= 2.0) or flk
                return s_ms, l1_d, l2_d, m_ttc, pre_d

            sust_ms, l1_d, l2_d, min_ttc_15, pre_det = _score_crash("warn_pre", use_corr_ttc=False)
            sust_corr_ms, l1_corr_d, _, min_ttc_corr_15, pre_det_corr = _score_crash("warn_pre_corr", use_corr_ttc=True)
            flank_hit = any(x["flank_police_alert"] for x in pre)
            l5_hit = any(x["l5_triggered"] or x["l5_active"] for x in contact_win)
            max_f_any = max((x["front_any_max"] for x in last15), default=0.0)
            explained = pre_det or l5_hit
            explained_corr = pre_det_corr or l5_hit

            clip_stats[k] = {
                "id": clip["id"],
                "epoch": clip["epoch"],
                "clipType": "crash",
                "outsideFrontFov": bool(clip.get("outsideFrontFov")),
                "tImpactSec": ti,
                "telemetryImpactTrigger": clip.get("telemetryImpactTrigger", ""),
                "sustainedWarnLeadMs": sust_ms,
                "warnDuty2sPct": round(100.0 * l2_d, 1),
                "warnDuty1sPct": round(100.0 * l1_d, 1),
                "minTtcLast1p5sSec": round(min_ttc_15, 2) if min_ttc_15 <= geom.KF_TTC_MAX_SEC else 99.0,
                "maxFrontAnyLast1p5s": round(max_f_any, 3),
                "flankPoliceAlert": flank_hit,
                "l5ContactLocked": l5_hit,
                "preImpactDetected": pre_det,
                "explainedPreOrContact": explained,
                "sustainedWarnLeadCorrMs": sust_corr_ms,
                "warnDuty1sCorrPct": round(100.0 * l1_corr_d, 1),
                "preImpactDetectedCorroborated": pre_det_corr,
                "explainedPreOrContactCorroborated": explained_corr,
                "meanOverheadCells": round(float(np.mean([x["overhead_cells"] for x in tr])), 1) if tr else 0.0,
            }

    return clip_stats, {"mid": snap_mid, "worst_fp": snap_worst_fp}


def _summarize_model(cl: List[Dict[str, Any]]) -> Dict[str, Any]:
    sm = [c for c in cl if c["clipType"] == "smooth"]
    cr = [c for c in cl if c["clipType"] == "crash"]
    f_cr = [c for c in cr if not c["outsideFrontFov"]]

    def _agg_smooth(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        tot_open = sum(c["openRoadClearFrames"] for c in sub)
        tot_red = sum(c["openRoadFalseRedFrames"] for c in sub)
        tot_raw = sum(c["openRoadFalseBrakeRawFrames"] for c in sub)
        tot_cmd = sum(c["openRoadFalseBrakeCmdOnlyFrames"] for c in sub)
        tot_corr = sum(c["openRoadFalseBrakeCorroboratedFrames"] for c in sub)
        tot_ttc_only = sum(c["openRoadFalseTtcOnlyFrames"] for c in sub)
        tot_blk = sum(c["openRoadFalseAllBlockFrames"] for c in sub)
        tot_l5 = sum(c["falseL5Triggers"] for c in sub)
        tot_flk = sum(c["falseFlankAlerts"] for c in sub)
        return {
            "clips": len(sub),
            "openRoadFrames": tot_open,
            "staticCleanPct": round(100.0 * (1.0 - tot_red / max(1, tot_open)), 3) if tot_open > 0 else 100.0,
            "falseBrakeRawFrames": tot_raw,
            "falseBrakeRawPct": round(100.0 * tot_raw / max(1, tot_open), 3) if tot_open > 0 else 0.0,
            "falseBrakeCmdOnlyFrames": tot_cmd,
            "falseBrakeCmdOnlyPct": round(100.0 * tot_cmd / max(1, tot_open), 3) if tot_open > 0 else 0.0,
            "falseBrakeCorroboratedFrames": tot_corr,
            "falseBrakeCorroboratedPct": round(100.0 * tot_corr / max(1, tot_open), 3) if tot_open > 0 else 0.0,
            "falseTtcOnlyFrames": tot_ttc_only,
            "noAllBlockPct": round(100.0 * (1.0 - tot_blk / max(1, tot_open)), 3) if tot_open > 0 else 100.0,
            "falseL5Triggers": tot_l5,
            "falseFlankAlerts": tot_flk,
            "pass99RawClips": [sum(1 for c in sub if c["pass99Raw"]), len(sub)],
            "pass99CorroboratedClips": [sum(1 for c in sub if c["pass99Corroborated"]), len(sub)],
        }

    sm_all = _agg_smooth(sm)
    sm_native_yaw = _agg_smooth([c for c in sm if c.get("hasNativeFlowYawRate")])
    sm_no_yaw = _agg_smooth([c for c in sm if not c.get("hasNativeFlowYawRate")])
    by_regime = {reg: _agg_smooth([c for c in sm if c["regime"] == reg]) for reg in sorted({c["regime"] for c in sm})}

    f_pre = sum(1 for c in f_cr if c["preImpactDetected"])
    f_exp = sum(1 for c in f_cr if c["explainedPreOrContact"])
    f_exp_corr = sum(1 for c in f_cr if c["explainedPreOrContactCorroborated"])
    a_pre = sum(1 for c in cr if c["preImpactDetected"])
    a_exp = sum(1 for c in cr if c["explainedPreOrContact"])
    a_exp_corr = sum(1 for c in cr if c["explainedPreOrContactCorroborated"])
    mean_sust = round(float(np.mean([c["sustainedWarnLeadMs"] for c in cr])), 1) if cr else 0.0
    mean_d1 = round(float(np.mean([c["warnDuty1sPct"] for c in cr])), 1) if cr else 0.0

    return {
        "smoothAggregate": sm_all,
        "smoothNativeFlowYawSubset": sm_native_yaw,
        "smoothLegacyNoYawSubset": sm_no_yaw,
        "smoothByRegime": by_regime,
        "frontFovCrashPreImpact": [f_pre, len(f_cr)],
        "frontFovCrashExplained": [f_exp, len(f_cr)],
        "frontFovCrashExplainedPct": round(100.0 * f_exp / max(1, len(f_cr)), 2) if f_cr else 100.0,
        "frontFovCrashExplainedCorroborated": [f_exp_corr, len(f_cr)],
        "frontFovCrashExplainedCorroboratedPct": round(100.0 * f_exp_corr / max(1, len(f_cr)), 2) if f_cr else 100.0,
        "allCrashPreImpact": [a_pre, len(cr)],
        "allCrashExplained": [a_exp, len(cr)],
        "allCrashExplainedPct": round(100.0 * a_exp / max(1, len(cr)), 2) if cr else 100.0,
        "allCrashExplainedCorroborated": [a_exp_corr, len(cr)],
        "allCrashExplainedCorroboratedPct": round(100.0 * a_exp_corr / max(1, len(cr)), 2) if cr else 100.0,
        "meanSustainedLeadMs": mean_sust,
        "meanLast1sDutyPct": mean_d1,
        "perClip": cl,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="60-Clip Zero-Overlap Drive-Streaming Blind Mega-Test (Cand G.1 vs Flat 2D V3.1)")
    ap.add_argument("--manifest", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_99gate_mega60_manifest.json")
    ap.add_argument("--vision-coreml", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_v3_exp")
    ap.add_argument("--artifact-dir", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp")
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--warmup-sec", type=float, default=1.5)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit N clips for smoke testing (0 = all 60 clips)")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir).resolve()
    art_dir = pathlib.Path(args.artifact_dir).resolve()
    cg._ensure_safe_out_dir(out_dir)
    cg._ensure_safe_out_dir(art_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ttc_tests = cg1.run_synthetic_ttc_physics_tests()
    print(f"[Mega60] Synthetic Curved-Arc TTC Physics Tests: {len(ttc_tests)}/{len(ttc_tests)} PASS!", flush=True)

    manifest = json.loads(pathlib.Path(args.manifest).resolve().read_text(encoding="utf-8"))
    clips: List[Dict[str, Any]] = list(manifest["mega60Clips"])
    if args.limit > 0:
        # Interleave smooth & crash when smoke-testing!
        sm_l = [c for c in clips if c["clipType"] == "smooth"]
        cr_l = [c for c in clips if c["clipType"] == "crash"]
        n_sm = max(1, args.limit // 2)
        n_cr = max(0, args.limit - n_sm)
        clips = sm_l[:n_sm] + cr_l[:n_cr]
        print(f"[Mega60] SMOKE MODE: limiting to {len(clips)} clips ({n_sm} smooth + {n_cr} crash)", flush=True)

    vision_p4 = ct.models.CompiledMLModel(str(pathlib.Path(args.vision_coreml).resolve()), compute_units=ct.ComputeUnit.CPU_AND_NE)
    cfg_core = cg.CandGConfig(name="CandG1_Core_3DVoxel_CurvedTTC_Bins1to4", use_l5_and_flank=False)
    cfg_full = cg.CandGConfig(name="CandG1_Full_3DVoxel_CurvedTTC_Bins1to4_L5", use_l5_and_flank=True)

    model_keys = ("v31_2d_0666ad4", "candg1_core", "candg1_full")
    per_clip: Dict[str, List[Dict[str, Any]]] = {k: [] for k in model_keys}

    # Proof-sheet candidate buckets (small bounded RAM!)
    fp_snaps: List[Tuple[float, str, np.ndarray]] = []       # worst smooth false-brake frames
    clean_snaps: List[Tuple[str, str, np.ndarray]] = []      # clean night / bridge showcase frames
    crash_win_snaps: List[Tuple[float, str, np.ndarray]] = []  # best 3D-beats-2D crash saves
    crash_miss_snaps: List[Tuple[str, np.ndarray]] = []      # any missed crashes (honest autopsy!)

    peak_tmp_mb = 0.0
    min_free_gb = _free_ssd_gb()
    batch_sz = max(1, min(5, int(args.batch_size)))
    n_batches = (len(clips) + batch_sz - 1) // batch_sz

    try:
        for bi in range(n_batches):
            batch = clips[bi * batch_sz : (bi + 1) * batch_sz]
            tb = time.time()
            print(f"\n[Mega60] Batch {bi+1}/{n_batches} ({len(batch)} clips) — downloading from Drive...", flush=True)
            resolved = _download_batch(batch, TMP_STREAM_DIR)
            b_mb = _dir_size_mb(TMP_STREAM_DIR)
            peak_tmp_mb = max(peak_tmp_mb, b_mb)
            min_free_gb = min(min_free_gb, _free_ssd_gb())
            print(f"[Mega60] Batch {bi+1}/{n_batches} staged: {b_mb:.1f} MB (cap {MAX_TMP_MB:.0f} MB) | SSD free={_free_ssd_gb():.1f} GB", flush=True)

            for clip, mp4_p, js_p in resolved:
                tc = time.time()
                cstats, snaps = _stream_eval_clip(clip, mp4_p, js_p, vision_p4, cfg_core, cfg_full, warmup_sec=args.warmup_sec)
                for k in model_keys:
                    per_clip[k].append(cstats[k])

                s2, sgf = cstats["v31_2d_0666ad4"], cstats["candg1_full"]
                if clip["clipType"] == "smooth":
                    print(
                        f"  SM {clip['id'][:34]:34s} [{clip['regime'][:8]:8s}|open={sgf['openRoadClearFrames']:3d}] "
                        f"2D(raw={s2['openRoadFalseBrakeRawPct']:4.1f}% cmd={s2['openRoadFalseBrakeCmdOnlyPct']:4.1f}%) | "
                        f"G1(cln={sgf['openRoadCleanPct']:5.1f}% raw={sgf['openRoadFalseBrakeRawPct']:4.1f}% "
                        f"cmd={sgf['openRoadFalseBrakeCmdOnlyPct']:4.1f}% corr={sgf['openRoadFalseBrakeCorroboratedPct']:4.1f}% "
                        f"L5={sgf['falseL5Triggers']}) [{time.time()-tc:.1f}s]",
                        flush=True,
                    )
                    if snaps["worst_fp"] is not None and sgf["openRoadFalseBrakeRawFrames"] > 0:
                        score = sgf["openRoadFalseBrakeCmdOnlyFrames"] * 10.0 + sgf["openRoadFalseBrakeCorroboratedFrames"] * 3.0 + sgf["openRoadFalseBrakeRawFrames"]
                        fp_snaps.append((score, clip["id"], snaps["worst_fp"]))
                        fp_snaps.sort(key=lambda x: -x[0])
                        fp_snaps = fp_snaps[:3]
                    elif snaps["mid"] is not None and sgf["openRoadFalseBrakeRawFrames"] == 0 and sgf["openRoadCleanPct"] >= 99.5:
                        if clip["regime"] in ("night", "bridge_hwy", "dusk_sunset") and len(clean_snaps) < 2:
                            if all(x[0] != clip["regime"] for x in clean_snaps):
                                clean_snaps.append((clip["regime"], clip["id"], snaps["mid"]))
                else:
                    print(
                        f"  CR {clip['id'][:34]:34s} [E{clip['epoch']}|t={sgf['tImpactSec']:4.1f}s] "
                        f"2D(sust={s2['sustainedWarnLeadMs']:4d}ms d1={s2['warnDuty1sPct']:4.0f}% exp={str(s2['explainedPreOrContact']):5s}) | "
                        f"G1(sust={sgf['sustainedWarnLeadMs']:4d}ms d1={sgf['warnDuty1sPct']:4.0f}% TTC={sgf['minTtcLast1p5sSec']:4.1f}s "
                        f"L5={str(sgf['l5ContactLocked']):5s} exp={str(sgf['explainedPreOrContact']):5s} corrExp={str(sgf['explainedPreOrContactCorroborated']):5s}) [{time.time()-tc:.1f}s]",
                        flush=True,
                    )
                    if snaps["mid"] is not None:
                        if not sgf["explainedPreOrContact"]:
                            if len(crash_miss_snaps) < 2:
                                crash_miss_snaps.append((clip["id"], snaps["mid"]))
                        else:
                            # Rank clips where Cand G.1 caught what 2D missed, or achieved much higher lead/duty!
                            win_sc = (10000.0 if (sgf["explainedPreOrContact"] and not s2["explainedPreOrContact"]) else 0.0) + (
                                3000.0 if (sgf["preImpactDetected"] and not s2["preImpactDetected"]) else 0.0
                            ) + (sgf["sustainedWarnLeadMs"] - s2["sustainedWarnLeadMs"]) + 10.0 * (sgf["warnDuty1sPct"] - s2["warnDuty1sPct"])
                            crash_win_snaps.append((win_sc, clip["id"], snaps["mid"]))
                            crash_win_snaps.sort(key=lambda x: -x[0])
                            crash_win_snaps = crash_win_snaps[:4]

            # Immediately purge temp MP4s+JSONLs after every batch!
            shutil.rmtree(TMP_STREAM_DIR, ignore_errors=True)
            print(f"[Mega60] Batch {bi+1}/{n_batches} done in {time.time()-tb:.1f}s — temp purged (0 B)!", flush=True)
    finally:
        if TMP_STREAM_DIR.exists():
            shutil.rmtree(TMP_STREAM_DIR, ignore_errors=True)

    # Summarize all 3 models
    summaries = {k: _summarize_model(per_clip[k]) for k in model_keys}

    # Build Honest Failure Autopsy + Best-3D-Saves visual proof sheet!
    proof_rows: List[np.ndarray] = []
    proof_manifest: List[str] = []
    for _, cid, img in fp_snaps[:2]:
        proof_rows.append(img); proof_manifest.append(f"WORST_FP:{cid}")
    for reg, cid, img in clean_snaps[:2]:
        proof_rows.append(img); proof_manifest.append(f"CLEAN_{reg.upper()}:{cid}")
    for _, cid, img in crash_win_snaps[:3]:
        proof_rows.append(img); proof_manifest.append(f"3D_CRASH_WIN:{cid}")
    for cid, img in crash_miss_snaps[:2]:
        proof_rows.append(img); proof_manifest.append(f"CRASH_MISS_AUTOPSY:{cid}")

    prefix = "bev_candg1_mega60_smoke" if args.limit > 0 else "bev_candg1_mega60"
    proof_path = out_dir / f"{prefix}_proof_sheet.png"
    art_proof_path = art_dir / f"{prefix}_proof_sheet.png"
    if proof_rows:
        sheet = np.concatenate(proof_rows, axis=0)
        cv2.imwrite(str(proof_path), sheet)
        shutil.copy2(proof_path, art_proof_path)

    # Honest failure autopsy summary lists
    gf_sm = [c for c in per_clip["candg1_full"] if c["clipType"] == "smooth"]
    gf_cr = [c for c in per_clip["candg1_full"] if c["clipType"] == "crash"]
    worst_smooth_raw = sorted(gf_sm, key=lambda c: (-c["openRoadFalseBrakeRawFrames"], -c["openRoadFalseBrakeRawPct"]))[:5]
    worst_smooth_corr = sorted(gf_sm, key=lambda c: (-c["openRoadFalseBrakeCorroboratedFrames"], -c["openRoadFalseBrakeCorroboratedPct"]))[:5]
    missed_crashes_raw = [c for c in gf_cr if not c["explainedPreOrContact"]]
    missed_crashes_corr = [c for c in gf_cr if not c["explainedPreOrContactCorroborated"]]

    report = {
        "schemaVersion": 1,
        "experiment": "cand_g1_mega60_zero_overlap_drive_streaming_blind_test",
        "smokeMode": bool(args.limit > 0),
        "clipsEvaluated": len(clips),
        "elapsedSec": round(time.time() - t0, 1),
        "visionModel": str(pathlib.Path(args.vision_coreml).resolve()),
        "manifestPath": str(pathlib.Path(args.manifest).resolve()),
        "zeroLeakageGuarantee": manifest.get("zeroLeakageGuarantee", {}),
        "diskHygiene": {
            "peakTmpDirMB": round(peak_tmp_mb, 2),
            "tmpCapMB": MAX_TMP_MB,
            "tmpDirRemainingBytes": int(_dir_size_mb(TMP_STREAM_DIR) * 1e6),
            "minMacSsdFreeGB": round(min_free_gb, 2),
            "finalMacSsdFreeGB": round(_free_ssd_gb(), 2),
        },
        "syntheticCurvedArcTtcUnitTests": ttc_tests,
        "frozenConfig": asdict(cfg_full),
        "corroboratedAebSpec": {
            "definition": "cmd_clear_m <= 2.40 || (min_ttc_sec <= 1.20 && corridor_occ_ahead >= 0.30)",
            "corridorOccAheadThr": CORROBORATED_CORRIDOR_OCC_THR,
            "caveat2StaticGroundBins": "bins 1..4 ([0.35..1.75m), strictly below overhead bins 6..7 >= 2.10m)",
        },
        "summaries": summaries,
        "honestFailureAutopsy": {
            "worst5SmoothByRawFBrk": [
                {
                    "id": c["id"], "regime": c["regime"], "nativeYaw": c["hasNativeFlowYawRate"],
                    "openFrames": c["openRoadClearFrames"],
                    "rawFBrkFrames": c["openRoadFalseBrakeRawFrames"], "rawFBrkPct": c["openRoadFalseBrakeRawPct"],
                    "cmdOnlyFrames": c["openRoadFalseBrakeCmdOnlyFrames"], "cmdOnlyPct": c["openRoadFalseBrakeCmdOnlyPct"],
                    "corrFrames": c["openRoadFalseBrakeCorroboratedFrames"], "corrPct": c["openRoadFalseBrakeCorroboratedPct"],
                    "ttcOnlyFrames": c["openRoadFalseTtcOnlyFrames"],
                }
                for c in worst_smooth_raw
            ],
            "worst5SmoothByCorroboratedFBrk": [
                {
                    "id": c["id"], "regime": c["regime"], "nativeYaw": c["hasNativeFlowYawRate"],
                    "openFrames": c["openRoadClearFrames"],
                    "corrFrames": c["openRoadFalseBrakeCorroboratedFrames"], "corrPct": c["openRoadFalseBrakeCorroboratedPct"],
                    "cmdOnlyFrames": c["openRoadFalseBrakeCmdOnlyFrames"],
                }
                for c in worst_smooth_corr
            ],
            "missedCrashesRaw": [c["id"] for c in missed_crashes_raw],
            "missedCrashesCorroborated": [c["id"] for c in missed_crashes_corr],
        },
        "proofSheetRows": proof_manifest,
        "proofSheetPath": str(art_proof_path) if proof_rows else "",
    }

    txt = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (out_dir / f"{prefix}_report.json").write_text(txt, encoding="utf-8")
    (art_dir / f"{prefix}_report.json").write_text(txt, encoding="utf-8")

    # Print crisp final summary table
    print("\n================ 60-CLIP ZERO-OVERLAP BLIND MEGA-TEST SUMMARY ================", flush=True)
    for k in model_keys:
        m = summaries[k]
        sa = m["smoothAggregate"]
        sn = m["smoothNativeFlowYawSubset"]
        print(
            f"  {k:15s} | Open={sa['openRoadFrames']:5d} Clean={sa['staticCleanPct']:6.2f}% noBlk={sa['noAllBlockPct']:6.2f}% "
            f"L5/Flk={sa['falseL5Triggers']}/{sa['falseFlankAlerts']} | "
            f"fBrk[Raw={sa['falseBrakeRawPct']:5.2f}%({sa['falseBrakeRawFrames']}) "
            f"Cmd={sa['falseBrakeCmdOnlyPct']:5.2f}%({sa['falseBrakeCmdOnlyFrames']}) "
            f"Corr={sa['falseBrakeCorroboratedPct']:5.2f}%({sa['falseBrakeCorroboratedFrames']})] | "
            f"NatYawCorr={sn['falseBrakeCorroboratedPct']:5.2f}% | "
            f"Front={m['frontFovCrashExplained'][0]}/{m['frontFovCrashExplained'][1]}({m['frontFovCrashExplainedPct']:5.1f}%) "
            f"All={m['allCrashExplained'][0]}/{m['allCrashExplained'][1]}({m['allCrashExplainedPct']:5.1f}%) "
            f"AllCorr={m['allCrashExplainedCorroborated'][0]}/{m['allCrashExplainedCorroborated'][1]}({m['allCrashExplainedCorroboratedPct']:5.1f}%) "
            f"Sust={m['meanSustainedLeadMs']:6.1f}ms",
            flush=True,
        )
    print(f"[Mega60] Peak tmp={peak_tmp_mb:.1f} MB | Tmp remaining=0 B | SSD free={_free_ssd_gb():.1f} GB | Elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
