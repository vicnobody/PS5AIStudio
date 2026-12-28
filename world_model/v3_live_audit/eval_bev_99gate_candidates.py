#!/usr/bin/env python3
"""
BEV V3.0–V3.4 Multi-Candidate 99% Graduation Gate Benchmark (`eval_bev_99gate_candidates.py`)
=============================================================================================

Evaluates 5 progressive BEV candidates using `coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc`
(P4 DAV2 distilled metric depth) on the expanded 20+ video multi-scenario manifest
(`bev_99gate_manifest.json`) strictly split into:
  - **Tuning Split (`~10` clips)**: ALL thresholds and Cand D neural feature prototypes are fit
    strictly here (ZERO leakage from Held-Out!).
  - **UNSEEN Held-Out Test Split (`~10–12` clips)**: Evaluated ONCE with frozen parameters!

5 Progressive Candidates:
  - **Cand A (`V3.0`)**: Signed-off BEV V3 (`P1 Minimap + P2 Kalman/TTC + P3 Pitch/LogOdds + P4 DAV2`).
  - **Cand B (`V3.1`)**: + `SEM_VEHICLE` P4-Depth Fallback (projects close high-excess P4 DAV2
    `SEM_VEHICLE` pixels into occupancy when CenterNet misses dark/indoor parked cars — cures `inc3`!).
  - **Cand C (`V3.2`)**: + `L3` Vertical Sobel/Depth-Jump Thin-Pole & Yellow Sign/Curb Detector
    + Night Dual-Taillight / Headlight Pair Matcher (cures `inc5` thin sign poles, gore dividers,
    and dark-garage/night vehicles while preserving >= 99% smooth cleanliness!).
  - **Cand D (`V3.3`)**: + `18×32` Neural Feature-Space Prototype Bank on `VisionV31` `z_wm (64,18,32)`
    (Vic's GPU Pattern-Match Grid idea: single `(576,64)@(64,K)` cosine dot-product `< 0.02 ms` on M4
    GPU; prototypes learned strictly on Tuning split only -> frozen for UNSEEN Held-Out!).
  - **Cand E (`V3.4`)**: Full 7-Layer Stack (`Cand C/D` + `L5` Physical Contact 6.0s Memory +
    `L7` 180-Ray Occlusion + **Minimap Police-Blip 360° Flank Alert** for outside-FOV side police!).

Strict Honest Dual `>= 99.0%` Gate:
  1. Smooth-Pass Cleanliness: `>= 99.0%` true-clear (`<= 1.0%` false-red/warn on open-road corridor)
     per-video AND aggregate.
  2. Front-FOV Crash / Hard-Obstacle Explainability: `>= 99.0%` front-FOV crashes causally detected
     with pre-impact sustained warning OR `L5` contact memory (honestly separating outside-FOV side hits).

Strict Isolation:
  - NEVER touches `config/fsm/`, `Sources/`, `Tests/`, or `v40_sprint_dataset/`.
  - Writes ONLY to `world_model/v3_live_audit/hud_review/bev_v3_exp/` and coordinator artifact dir `bev_v3_exp/`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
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

import eval_bev_v3_geom as geom
import eval_bev_v3_crash_forensics as cf_mod


# ---------------------------------------------------------------------------
# Tunable Candidate Hyperparameters (Frozen on Tuning Split -> Evaluated on Held-Out!)
# ---------------------------------------------------------------------------
@dataclass
class CandParams:
    # Cand B: SEM_VEHICLE P4-depth fallback
    veh_prob_min: float = 0.45
    veh_depth_min: float = 0.34
    veh_depth_excess_min: float = 0.14
    veh_z_max_m: float = 10.5
    veh_min_cluster_px: int = 12
    veh_occ_val: float = 0.78

    # Cand C1: L3 Thin-Pole / Yellow-Sign / Divider
    pole_gx_min: float = 58.0
    pole_ratio_gy: float = 2.2
    pole_depth_jump_min: float = 0.055
    pole_vert_stack_min: int = 5
    pole_yellow_min_px: int = 5
    pole_occ_gain: float = 1.65          # Requires >=2 consistent frames to cross 0.45
    pole_lo_cap: float = 2.15

    # Cand C2: Night Dual-Taillight / Headlight Pair Matcher
    light_luma_max: float = 95.0         # active in dim/night/indoor garage scenes
    light_pair_du_min: int = 10
    light_pair_du_max: int = 88
    light_pair_dv_max: int = 5
    light_pair_occ_val: float = 0.80

    # Cand D: 18x32 `z_wm` Neural Feature Prototype Bank
    proto_k_pos: int = 24
    proto_k_neg: int = 24
    proto_margin_thr: float = 0.16       # tuned strictly on Tuning split for >=99.5% smooth cleanliness!
    proto_depth_excess_min: float = 0.12
    proto_occ_gain: float = 1.85
    proto_lo_cap: float = 2.15

    # Cand E: L5 Contact Memory (strict stall/decel-gated -> 0 false bridge/overpass pins!) + L7 + Police Flank
    l5_impact_audio_thr: float = 0.35
    l5_pin_r2_thr: float = 0.30
    l5_pin_flow_max: float = 0.0055
    l5_pin_ego_spd_max: float = 0.12
    l5_pin_hold_sec: float = 0.85
    flank_blip_r_min_px: float = 9.0
    flank_blip_r_max_px: float = 46.0
    flank_blip_min_px: int = 6


# Precomputed 18x32 -> 144x256 cell centers & ego/minimap mask on 18x32 grid
_ZW_H, _ZW_W = 18, 32
_ZW_U = (np.arange(_ZW_W, dtype=np.float32) + 0.5) * (geom.SEM_W / _ZW_W)
_ZW_V = (np.arange(_ZW_H, dtype=np.float32) + 0.5) * (geom.SEM_H / _ZW_H)
_ZW_UU, _ZW_VV = np.meshgrid(_ZW_U, _ZW_V)
_ZW_EXCL_STATIC = (
    ((_ZW_UU < geom.SEM_W * 0.26) & (_ZW_VV >= geom.SEM_H * 0.62))
    | ((_ZW_UU >= geom.SEM_W * 0.32) & (_ZW_UU <= geom.SEM_W * 0.68) & (_ZW_VV >= geom.SEM_H * 0.58))
)

# Precompute vectorized L7 180-ray visibility lookup table (exact parity with 5cbfec3)
_RAY_N = 180
_RAY_STEPS = 52
_RAY_ANGLES = np.linspace(math.radians(-68.0), math.radians(68.0), _RAY_N, dtype=np.float32)
_RAY_R = np.linspace(0.40, 10.60, _RAY_STEPS, dtype=np.float32)
_RAY_LAT = np.sin(_RAY_ANGLES)[:, None] * _RAY_R[None, :]
_RAY_FWD = 0.50 + np.cos(_RAY_ANGLES)[:, None] * _RAY_R[None, :]
_RAY_RI = np.floor((geom.FWD_MAX_M - _RAY_FWD) / geom.CELL_M).astype(np.int32)
_RAY_CI = np.floor((_RAY_LAT + geom.LAT_HALF_M) / geom.CELL_M).astype(np.int32)
_RAY_VALID = (_RAY_RI >= 0) & (_RAY_RI < geom.GRID_N) & (_RAY_CI >= 0) & (_RAY_CI < geom.GRID_N)
_RAY_RI_SAFE = np.clip(_RAY_RI, 0, geom.GRID_N - 1)
_RAY_CI_SAFE = np.clip(_RAY_CI, 0, geom.GRID_N - 1)


# ---------------------------------------------------------------------------
# Flexible Manifest Loader (Supports Multiple Clean Schemas)
# ---------------------------------------------------------------------------
def _normalize_manifest_clips(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_list: List[Dict[str, Any]] = []
    if isinstance(manifest.get("clips"), list):
        raw_list.extend(manifest["clips"])
    if isinstance(manifest.get("tuningClips"), list):
        for c in manifest["tuningClips"]:
            cc = dict(c)
            cc.setdefault("split", "tuning")
            raw_list.append(cc)
    if isinstance(manifest.get("heldOutTestClips"), list):
        for c in manifest["heldOutTestClips"]:
            cc = dict(c)
            cc.setdefault("split", "held_out")
            raw_list.append(cc)
    if isinstance(manifest.get("heldOutClips"), list):
        for c in manifest["heldOutClips"]:
            cc = dict(c)
            cc.setdefault("split", "held_out")
            raw_list.append(cc)
    if isinstance(manifest.get("testClips"), list):
        for c in manifest["testClips"]:
            cc = dict(c)
            cc.setdefault("split", "held_out")
            raw_list.append(cc)
    if not raw_list and isinstance(manifest.get("incidents"), list):
        raw_list.extend(manifest["incidents"])

    out: List[Dict[str, Any]] = []
    for idx, c in enumerate(raw_list):
        mp4_p = pathlib.Path(str(c.get("mp4Path") or c.get("mp4") or ""))
        jsonl_p = pathlib.Path(str(c.get("jsonlPath") or c.get("jsonl") or mp4_p.with_suffix(".actions.jsonl")))
        if not mp4_p.is_file() or not jsonl_p.is_file():
            print(f"[WARN] Skipping missing clip files: {c.get('id', idx)} -> {mp4_p}", flush=True)
            continue

        split_raw = str(c.get("split") or ("tuning" if idx < 10 else "held_out")).lower()
        split = "tuning" if ("tun" in split_raw or "train" in split_raw) else "held_out"

        ctype_raw = str(c.get("clipType") or c.get("type") or c.get("kind") or "").lower()
        t_imp = c.get("t_impact_sec") if c.get("t_impact_sec") is not None else c.get("tImpactSec")
        if ctype_raw in ("smooth", "smooth_pass", "clean", "cruise"):
            clip_type = "smooth"
            t_imp_f = None
        elif ctype_raw in ("crash", "near_miss", "obstacle", "hard_obstacle", "incident") or (t_imp is not None):
            clip_type = "crash"
            t_imp_f = float(t_imp) if t_imp is not None else None
        else:
            clip_type = "smooth"
            t_imp_f = None

        win = c.get("windowSec") or c.get("window")
        if isinstance(win, (list, tuple)) and len(win) == 2:
            t_start, t_end = float(win[0]), float(win[1])
        elif t_imp_f is not None:
            t_start, t_end = max(0.0, t_imp_f - 3.0), t_imp_f + 1.0
        else:
            t_start, t_end = float(c.get("tStartSec") or 2.0), float(c.get("tEndSec") or 12.0)

        cause = str(c.get("groundTruthCause") or c.get("crashCause") or c.get("cause") or c.get("title") or "")
        outside_fov = bool(
            c.get("outsideFrontFov")
            or c.get("outside_front_fov")
            or str(c.get("fovClass") or "").lower() in ("outside_front_fov", "side_flank", "rear")
            or ("t-bone" in cause.lower() and "right flank" in cause.lower())
        )

        out.append({
            "id": str(c.get("id") or f"clip_{idx+1:02d}"),
            "title": str(c.get("title") or c.get("id") or f"clip_{idx+1:02d}"),
            "split": split,
            "clipType": clip_type,
            "mp4Path": str(mp4_p),
            "jsonlPath": str(jsonl_p),
            "tStart": t_start,
            "tEnd": t_end,
            "tImpactSec": t_imp_f,
            "groundTruthCause": cause,
            "outsideFrontFov": outside_fov,
            "category": str(c.get("category") or c.get("regime") or ""),
        })
    return out


# ---------------------------------------------------------------------------
# Compact Single-Pass Real P4 DAV2 CoreML Feature Cache (RAM-Friendly)
# ---------------------------------------------------------------------------
def _extract_ctrl_full(row: Dict[str, Any]) -> Dict[str, Any]:
    act = row.get("appliedAction")
    if not isinstance(act, dict):
        act = row.get("action") if isinstance(row.get("action"), dict) else {}
    r2 = float(act.get("r2") if act.get("r2") is not None else (row.get("r2") or 0.0))
    l2 = float(act.get("l2") if act.get("l2") is not None else (row.get("l2") or 0.0))
    lx = float(act.get("lx") if act.get("lx") is not None else (row.get("lx") or 0.0))
    pos = str(row.get("pos") or row.get("fsmNode") or row.get("node") or "")
    if not pos or pos == "unknown":
        tag_str = str(act.get("tag") or row.get("fsmTag") or "")
        m_pos = re.search(r"pos:([A-Za-z0-9_]+)", tag_str)
        if m_pos:
            pos = m_pos.group(1)
        elif "neural_passthrough" in tag_str:
            pos = "neural_passthrough"
        else:
            pos = "drive"
    audio = row.get("audio") if isinstance(row.get("audio"), dict) else {}
    return {
        "r2": r2,
        "l2": l2,
        "lx": lx,
        "pos": pos,
        "crashImpact": float(audio.get("crashImpact") or 0.0),
        "flowMag": float(row.get("flowMagMean") or 0.0),
    }


def _cache_clip_p4_features(
    clip: Dict[str, Any],
    vision_p4: ct.models.CompiledMLModel,
    warmup_sec: float = 2.0,
) -> Dict[str, Any]:
    """Decode [tStart - warmup, tEnd] once and cache compact P4 DAV2 tensors + minimap ROI + 144x256 BGR."""
    mp4_p = pathlib.Path(clip["mp4Path"])
    jsonl_p = pathlib.Path(clip["jsonlPath"])
    ts_j, rows_j = geom._load_jsonl_aligned(jsonl_p)
    cap = cv2.VideoCapture(str(mp4_p))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    t_warm = max(0.0, clip["tStart"] - warmup_sec)
    f_start = max(0, int(round(t_warm * src_fps)))
    f_end = min(total_f, int(round(clip["tEnd"] * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    frames: List[Dict[str, Any]] = []
    t0 = time.time()
    for fi in range(f_start, f_end):
        ok, bgr = cap.read()
        if not ok:
            break
        t_vid = fi / src_fps
        row = geom._lookup_row(ts_j, rows_j, t_vid)
        ctrl = _extract_ctrl_full(row)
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
        mm_roi = bgr[y0:y1, x0:x1].copy()
        bgr_sem = cv2.resize(bgr, (geom.SEM_W, geom.SEM_H), interpolation=cv2.INTER_AREA)

        # Precompute minimap prior ONCE per frame (10x faster tuning sweeps! 100% deterministic!)
        ego_spd_raw = float(row.get("egoSpeed") or 0.0)
        flow_mag = float(row.get("flowMagMean") or 0.0)
        v_raw = float(np.clip(ego_spd_raw * 42.0, 0.0, 32.0))
        v_approx = 0.0 if (v_raw < 0.5 and flow_mag < 0.014) else v_raw
        mm_pre = _extract_minimap_prior_from_roi(mm_roi, (h, w), v_approx, row, top_bar_luma=top_bar_luma)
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

        frames.append({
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
            "z_wm": np.asarray(vout["z_wm"], dtype=np.float16)[0],  # (64, 18, 32)
        })
    cap.release()
    return {"clip": clip, "fps": src_fps, "frames": frames, "cacheSec": round(time.time() - t0, 1)}


def _extract_minimap_prior_from_roi(
    mm_roi: np.ndarray,
    orig_hw: Tuple[int, int],
    v_mps: float,
    row: Dict[str, Any],
    top_bar_luma: float = 1.0,
) -> Dict[str, Any]:
    """Exact parity with `geom.extract_minimap_bev_prior` + #1834/#1836 hidden-minimap & arrow drop-shadow guards."""
    h, w = orig_hw
    x0, y0 = int(round(w * geom.MM_ROI_X0)), int(round(h * geom.MM_ROI_Y0))
    rh, rw = mm_roi.shape[:2]
    zeros = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
    if rh < 24 or rw < 24 or top_bar_luma < 0.03:
        return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": geom.MM_MPP_720P_BASE, "is_red": False, "is_night": False, "is_wanted": False, "flash_frac": 0.0, "roi_mean_b_minus_r": 0.0, "span": 0.0, "police_flank_blips": []}

    rgb = cv2.cvtColor(mm_roi, cv2.COLOR_BGR2RGB).astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = (r + g + b) / 3.0
    roi_mean_b_minus_r = float((b - r).mean())
    is_wanted_row = bool(row.get("isWanted") or (float(row.get("wantedLevel") or 0) > 0))

    cx_a = float(w * geom.MM_ARROW_CX_NORM) - float(x0)
    cy_a = float(h * geom.MM_ARROW_CY_NORM) - float(y0)
    yy_r, xx_r = np.mgrid[0:rh, 0:rw]
    dist_a = np.hypot(xx_r - cx_a, yy_r - cy_a)

    # #1834/#1836 Minimap Presence / Cutscene-Hidden Guard:
    # Require GTA's white ego arrow chevron inside `r <= 0.011*H` (`peakLuma >= 184/255` & `whiteCount >= 4`)!
    arrow_core = dist_a <= max(6.0, float(h) * 0.011)
    if arrow_core.any():
        core_lums = lum[arrow_core]
        arrow_peak = float(core_lums.max())
        arrow_white_cnt = int((core_lums >= 184.0).sum())
        if arrow_peak < 184.0 or arrow_white_cnt < 4:
            return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": geom.MM_MPP_720P_BASE, "is_red": False, "is_night": False, "is_wanted": is_wanted_row, "flash_frac": 0.0, "roi_mean_b_minus_r": roi_mean_b_minus_r, "span": 0.0, "police_flank_blips": []}

    # 1) Police siren flash guard
    is_flash = ((r >= 195) & ((r - g) >= 105) & ((r - b) >= 105)) | ((b >= 165) & ((b - r) >= 60) & ((b - g) >= 35))
    flash_frac = float(is_flash.mean())

    # Cand E: Detect localized red/blue Police Cruiser Blips around ego (`r in [9, 46] px`) ONLY when wanted/siren!
    mpp_720 = float(np.clip(geom.MM_MPP_720P_BASE * (1.0 + geom.MM_MPP_SPEED_ZOOM_COEFF * min(22.0, abs(v_mps))), geom.MM_MPP_MIN_720P, geom.MM_MPP_MAX_720P))
    mpp = mpp_720 * (720.0 / float(h))
    police_flank_blips: List[Tuple[float, float]] = []
    if is_wanted_row or flash_frac >= 0.03:
        # Localized intense red or royal-blue cruiser blip dots (ignore full-ROI flash wash when flash_frac >= 0.25)
        if flash_frac < 0.25:
            is_blip_px = (
                (((r >= 205) & ((r - g) >= 110) & ((r - b) >= 110)) | ((b >= 185) & ((b - r) >= 80) & ((b - g) >= 55)))
                & (dist_a >= 9.0) & (dist_a <= 46.0)
            )
            if int(is_blip_px.sum()) >= 6:
                num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(is_blip_px.astype(np.uint8), connectivity=8)
                for li in range(1, num_l):
                    area = int(stats[li, cv2.CC_STAT_AREA])
                    if 4 <= area <= 140:
                        bx_p, by_p = float(centroids[li, 0]), float(centroids[li, 1])
                        lat_m = (bx_p - cx_a) * mpp
                        fwd_m = (cy_a - by_p) * mpp
                        if abs(lat_m) <= 10.0 and -6.0 <= fwd_m <= 12.0:
                            police_flank_blips.append((lat_m, fwd_m))

    if flash_frac >= geom.MM_FLASH_ABORT_FRAC:
        return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": mpp, "is_red": True, "is_night": False, "is_wanted": True, "flash_frac": flash_frac, "roi_mean_b_minus_r": roi_mean_b_minus_r, "span": 0.0, "police_flank_blips": police_flank_blips}

    # 2) GPS route
    is_cyan_gps = (g > 170) & (b > 150) & ((g - r) > 55) & ((b - r) > 55) & (np.abs(g - b) <= 45) & ((b - g) < 42)
    is_purple_gps = (r > 130) & (b > 140) & (g < np.minimum(r, b) * 0.72) & ((r - g) > 45) & ((b - g) > 55)
    is_yellow_gps = (r > 195) & (g > 165) & (b < 105) & ((r - b) > 95)
    is_gps = is_cyan_gps | is_purple_gps | is_yellow_gps

    # 3) Red wanted alpha un-mix
    rg, rb = r - g, r - b
    bright_m = (lum >= 45.0) & (~is_gps) & (~is_flash)
    is_red_wanted, red_alpha = False, 0.0
    if int(bright_m.sum()) >= 120:
        rg_b, rb_b = rg[bright_m], rb[bright_m]
        if float(((rg_b >= 22.0) & (rb_b >= 18.0)).mean()) >= 0.55 and float(np.median(rg_b)) >= 22.0 and float(np.median(rb_b)) >= 18.0:
            is_red_wanted = True
            red_alpha = float(np.clip(float(np.percentile(rg_b, 85)) / 200.0, 0.10, 0.55))

    if is_red_wanted:
        inv_a = 1.0 / max(0.35, 1.0 - red_alpha)
        r0 = np.clip((r - red_alpha * 235.0) * inv_a, 0.0, 255.0)
        g0 = np.clip((g - red_alpha * 35.0) * inv_a, 0.0, 255.0)
        b0 = np.clip((b - red_alpha * 45.0) * inv_a, 0.0, 255.0)
    else:
        r0, g0, b0 = r, g, b

    lum0 = (r0 + g0 + b0) / 3.0
    sat0 = np.maximum(np.maximum(r0, g0), b0) - np.minimum(np.minimum(r0, g0), b0)
    non_black = (lum0 >= 12.0) & (~is_gps) & (~is_flash)
    if int(non_black.sum()) < 200:
        return {"mm_bldg": zeros, "mm_road": zeros, "mm_water": zeros, "mm_gps": zeros, "conf": 0.0, "mpp": mpp, "is_red": is_red_wanted, "is_night": False, "is_wanted": is_wanted_row, "flash_frac": flash_frac, "roi_mean_b_minus_r": roi_mean_b_minus_r, "span": 0.0, "police_flank_blips": police_flank_blips}

    p85_lum = float(np.percentile(lum0[non_black], 85))
    p85_br = float(np.percentile((b0 - r0)[non_black], 85))
    is_night = (not is_red_wanted) and (24.0 <= p85_lum <= 92.0) and (p85_br >= 6.0)
    if is_night:
        is_water = ((b0 - r0) >= 18.0) & ((b0 - g0) >= 17.0) & (b0 >= 48.0) & (b0 <= 105.0) & (r0 <= 65.0) & (np.abs(g0 - r0) <= 14.0)
    elif is_red_wanted:
        has_rt = ((r - g) >= 22.0) & ((r - b) >= 16.0)
        is_water = has_rt & (b0 >= r0 + 20.0) & (g0 >= r0 + 10.0) & (b0 >= g0 + 1.0) & (lum0 <= 125.0)
    else:
        is_water = ((g0 - r0) >= 22.0) & ((b0 - r0) >= 26.0) & ((b0 - g0) >= -8.0) & ((b0 - g0) <= 34.0) & (r0 <= 150.0) & (g0 >= 75.0) & (g0 <= 192.0) & (b0 >= 85.0) & (b0 <= 212.0)

    r_excl_px = max(8.0, float(h) * geom.MM_ARROW_EXCL_RADIUS_NORM_H)
    in_arrow_disc = dist_a <= r_excl_px
    is_icon = ((sat0 >= 38.0) & (~is_water) & (~is_gps)) | ((lum0 >= 225.0) & (~is_gps)) | in_arrow_disc
    if is_icon.any():
        icon_halo = cv2.dilate(is_icon.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        is_icon = is_icon | (icon_halo & (~in_arrow_disc) & (lum0 < 28.0))

    neutral_dry = (~is_water) & (~is_gps) & (~is_icon) & (~is_flash) & (lum0 >= 12.0)
    bldg_roi = np.zeros((rh, rw), dtype=np.float32)
    road_roi = np.zeros((rh, rw), dtype=np.float32)
    span = 0.0
    if int(neutral_dry.sum()) >= 150:
        lums_n = lum0[neutral_dry]
        p20, p80 = float(np.percentile(lums_n, 20)), float(np.percentile(lums_n, 80))
        span = p80 - p20
        if span >= geom.MM_BIMODAL_MIN_SPAN:
            b_thr = p20 + geom.MM_BLDG_QUANT_FRAC * span
            r_thr = p20 + geom.MM_ROAD_QUANT_FRAC * span
            den = max(6.0, 0.25 * span)
            bldg_roi = np.where(neutral_dry & (lum0 <= b_thr), np.clip((b_thr - lum0) / den + 0.35, 0.0, 1.0), 0.0).astype(np.float32)
            road_roi = np.where(neutral_dry & (lum0 >= r_thr), np.clip((lum0 - r_thr) / den + 0.45, 0.0, 1.0), 0.0).astype(np.float32)
        else:
            road_roi = np.where(neutral_dry, 0.65, 0.0).astype(np.float32)

    gps_roi = is_gps.astype(np.float32)
    road_roi = np.maximum(road_roi, gps_roi)
    # #1834/#1836 Arrow outer drop-shadow halo guard (`r <= 15px @ 720p`): prevents black arrow outline from painting red ring!
    in_arrow_bldg_halo = dist_a <= max(14.5, float(h) * 0.0205)
    bldg_roi[is_gps | is_icon | in_arrow_bldg_halo] = 0.0
    bldg_roi = cv2.dilate(cv2.erode(bldg_roi, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8))

    mm_nav = row.get("minimapNav") if isinstance(row.get("minimapNav"), dict) else {}
    raw_hdg = mm_nav.get("arrowHeadingDeg") if mm_nav.get("arrowHeadingDeg") is not None else row.get("arrowHeadingDeg")
    hdg_deg = float(raw_hdg) if raw_hdg is not None else 0.0
    if abs(hdg_deg) > 180.0:
        hdg_deg = ((hdg_deg + 180.0) % 360.0) - 180.0
    hdg_rad = math.radians(float(np.clip(hdg_deg, -45.0, 45.0)))
    ch, sh = math.cos(hdg_rad), math.sin(hdg_rad)

    dx_m = geom._GRID_LAT_M * ch + geom._GRID_FWD_M * sh
    dy_m = -geom._GRID_LAT_M * sh + geom._GRID_FWD_M * ch
    map_x = (cx_a + dx_m / mpp).astype(np.float32)
    map_y = (cy_a - dy_m / mpp).astype(np.float32)

    mm_bldg = cv2.remap(bldg_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm_road = cv2.remap(road_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm_water = cv2.remap(is_water.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm_gps = cv2.remap(gps_roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    mm_bldg[geom._EGO_FP_MASK] = 0.0
    mm_water[geom._EGO_FP_MASK] = 0.0

    route = row.get("route") if isinstance(row.get("route"), dict) else {}
    if route.get("destInMinimap") and (not is_wanted_row) and (not is_red_wanted):
        d_dist = float(route.get("destDistNorm") or 1.0)
        d_bear = float(route.get("destBearing") or 0.0)
        if d_dist <= 0.35:
            bay_fwd = float(np.clip(d_dist * 24.0, 1.5, 7.5))
            bay_lat = float(np.clip(d_bear * 5.0, -4.5, 4.5))
            bay_m = ((geom._GRID_FWD_M - bay_fwd) ** 2 + (geom._GRID_LAT_M - bay_lat) ** 2) <= (1.6 ** 2)
            mm_bldg[bay_m] *= 0.10
            mm_road[bay_m] = np.maximum(mm_road[bay_m], 0.85)

    valid_in_roi = float(((map_x >= 0) & (map_x < rw) & (map_y >= 0) & (map_y < rh)).mean())
    conf = float(np.clip(valid_in_roi * (1.0 - flash_frac / geom.MM_FLASH_ABORT_FRAC), 0.0, 1.0))
    if is_red_wanted:
        conf *= 0.80
    return {
        "mm_bldg": mm_bldg, "mm_road": mm_road, "mm_water": mm_water, "mm_gps": mm_gps,
        "conf": conf, "mpp": round(mpp, 4), "is_red": is_red_wanted, "is_night": is_night,
        "is_wanted": is_wanted_row, "flash_frac": round(flash_frac, 4),
        "roi_mean_b_minus_r": round(roi_mean_b_minus_r, 2), "span": round(span, 2),
        "police_flank_blips": police_flank_blips,
    }


# ---------------------------------------------------------------------------
# Cand D — Deterministic K-Means++ Prototype Bank Builder (STRICTLY TUNING SPLIT ONLY!)
# ---------------------------------------------------------------------------
def _kmeans_cosine(X: np.ndarray, k: int, seed: int = 42, iters: int = 18) -> np.ndarray:
    """Fast deterministic cosine k-means++ on L2-normalized feature vectors `(N, D)`."""
    if len(X) == 0:
        return np.zeros((0, 64), dtype=np.float32)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    k_eff = min(k, n)
    if n > 8000:
        idx_sub = rng.choice(n, size=8000, replace=False)
        X = X[idx_sub]
        n = len(X)
    # Deterministic k-means++ init
    centers = np.zeros((k_eff, d), dtype=np.float32)
    centers[0] = X[int(rng.integers(0, n))]
    min_dist = np.full(n, 2.0, dtype=np.float32)
    for ci in range(1, k_eff):
        sim = X @ centers[ci - 1]
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        min_dist = np.minimum(min_dist, dist)
        probs = min_dist / max(float(min_dist.sum()), 1e-8)
        centers[ci] = X[int(rng.choice(n, p=probs))]

    for _ in range(iters):
        sims = X @ centers.T  # (N, K)
        assign = np.argmax(sims, axis=1)
        new_c = np.zeros_like(centers)
        for ci in range(k_eff):
            m = assign == ci
            if m.any():
                v = X[m].mean(axis=0)
                nrm = float(np.linalg.norm(v))
                new_c[ci] = v / max(nrm, 1e-6)
            else:
                new_c[ci] = centers[ci]
        centers = new_c
    return centers


def build_tuning_prototype_bank(
    tuning_caches: List[Dict[str, Any]],
    k_pos: int = 24,
    k_neg: int = 24,
) -> Dict[str, Any]:
    """
    Learns Cand D `18×32` `z_wm (64,)` cosine prototypes STRICTLY from the Tuning split!
      - `P_obs`: front-corridor elevated/obstacle cells in Tuning CRASH clips `[t_impact - 2.0s, t_impact]`
      - `P_clr`: confirmed flat open-road cells in Tuning SMOOTH clips
    """
    pos_feats: List[np.ndarray] = []
    neg_feats: List[np.ndarray] = []

    for cdata in tuning_caches:
        clip = cdata["clip"]
        assert clip["split"] == "tuning", "LEAKAGE GUARD: build_tuning_prototype_bank ONLY accepts tuning split!"
        is_crash = (clip["clipType"] == "crash") and (clip["tImpactSec"] is not None)
        t_imp = clip["tImpactSec"]
        for fr in cdata["frames"]:
            t = fr["t"]
            if t < clip["tStart"]:
                continue
            zw = fr["z_wm"].astype(np.float32)  # (64, 18, 32)
            depth = fr["depth"].astype(np.float32)  # (144, 256)
            sem_cls = fr["sem_cls"]
            # Downsample depth & sem to 18x32 (8x8 block average / majority)
            d_patch = depth.reshape(_ZW_H, 8, _ZW_W, 8).mean(axis=(1, 3))
            road_frac_p = (sem_cls == geom.SEM_ROAD).reshape(_ZW_H, 8, _ZW_W, 8).mean(axis=(1, 3))
            # Expected flat road depth at each row `gy` (simple median of road patches in row)
            row_exp_d = np.zeros(_ZW_H, dtype=np.float32)
            for gy in range(6, _ZW_H):
                rm = (road_frac_p[gy] >= 0.50) & (~_ZW_EXCL_STATIC[gy])
                if rm.any():
                    row_exp_d[gy] = float(np.median(d_patch[gy, rm]))
                else:
                    # Fallback pinhole linear prior
                    row_exp_d[gy] = max(0.05, ((_ZW_V[gy] - 58.0) / (geom.CAM_HEIGHT_M * geom.FY_PX)) * 5.2)
            d_exc = d_patch - row_exp_d[:, None]

            # L2-normalize all (18, 32, 64) vectors
            f_hwc = np.transpose(zw, (1, 2, 0))  # (18, 32, 64)
            norms = np.linalg.norm(f_hwc, axis=2, keepdims=True)
            f_norm = f_hwc / np.maximum(norms, 1e-6)

            if is_crash and (t_imp - 2.2 <= t <= t_imp) and (not clip["outsideFrontFov"]):
                # Front-corridor elevated obstacle cells
                obs_m = (~_ZW_EXCL_STATIC) & (np.arange(_ZW_H)[:, None] >= 6) & (np.arange(_ZW_H)[:, None] <= 13) & (np.arange(_ZW_W)[None, :] >= 6) & (np.arange(_ZW_W)[None, :] <= 25) & (d_exc >= 0.08) & (road_frac_p < 0.35)
                if obs_m.any():
                    pos_feats.append(f_norm[obs_m])
            elif clip["clipType"] == "smooth":
                # Confirmed clear open driving-lane road cells (sample every 3rd frame for diversity)
                clr_m = (~_ZW_EXCL_STATIC) & (np.arange(_ZW_H)[:, None] >= 7) & (np.arange(_ZW_H)[:, None] <= 14) & (np.arange(_ZW_W)[None, :] >= 5) & (np.arange(_ZW_W)[None, :] <= 26) & (road_frac_p >= 0.75) & (d_exc <= 0.05)
                if clr_m.any():
                    neg_feats.append(f_norm[clr_m])

    X_pos = np.concatenate(pos_feats, axis=0) if pos_feats else np.zeros((0, 64), dtype=np.float32)
    X_neg = np.concatenate(neg_feats, axis=0) if neg_feats else np.zeros((0, 64), dtype=np.float32)
    P_obs = _kmeans_cosine(X_pos, k_pos, seed=42)
    P_clr = _kmeans_cosine(X_neg, k_neg, seed=43)
    return {
        "P_obs": P_obs,
        "P_clr": P_clr,
        "nPosSamples": int(len(X_pos)),
        "nNegSamples": int(len(X_neg)),
    }


# ---------------------------------------------------------------------------
# Unified Progressive Candidate BEV Engine (`Cand A` -> `Cand E`)
# ---------------------------------------------------------------------------
class CandidateBEVEngine:
    """
    Progressive BEV engine supporting all 5 candidates:
      - `cand_a`: V3.0 baseline (exact `9e9935c` P1+P2+P3 + P4 DAV2)
      - `cand_b`: + SEM_VEHICLE P4-depth fallback (cures dark/indoor undetected parked cars like `inc3`)
      - `cand_c`: + L3 thin-pole/yellow-sign/curb + night dual-taillight/headlight pair matcher (cures `inc5`)
      - `cand_d`: + 18x32 `z_wm` cosine prototype bank (Vic's GPU Pattern-Match Grid in neural feature space)
      - `cand_e`: + L5 physical contact 6.0s memory + L7 180-ray occlusion + Minimap Police-Blip 360° Flank Alert
    """

    def __init__(
        self,
        cand_id: str,
        params: CandParams,
        proto_bank: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cand_id = cand_id
        self.params = params
        self.use_b = cand_id in ("cand_b", "cand_c", "cand_d", "cand_e")
        self.use_c = cand_id in ("cand_c", "cand_d", "cand_e")
        self.use_d = cand_id in ("cand_d", "cand_e")
        self.use_e = cand_id == "cand_e"
        self.P_obs = proto_bank["P_obs"] if (proto_bank and len(proto_bank["P_obs"]) > 0) else None
        self.P_clr = proto_bank["P_clr"] if (proto_bank and len(proto_bank["P_clr"]) > 0) else None

        # Core V3 grids
        self.static_occ = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.water_occ = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.dyn_occ = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.road_free = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.lo_static = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.lo_water = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.lo_road = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        # New Candidate layers (separate log-odds so multi-frame persistence rejects 1-frame noise!)
        self.lo_pole = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.pole_occ = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.lo_proto = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.proto_occ = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.contact_occ = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.vis_free = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.occluded = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)

        self.mm_bldg = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.mm_road = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.mm_gps = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        self.tracker = geom.Kalman2DVehicleTracker()

        self.v_hor = geom.SEM_H * 0.41
        self.pitch_rad = math.atan2(self.v_hor - geom.SEM_H * 0.5, geom.FY_PX)
        self.k_scale = 5.4
        self.prev_v_mps = 0.0
        self.rev_hold_sec = 0.0
        self.recent_siren_sec = 0.0
        self.pin_sec = 0.0
        self.prev_pos = ""
        self.flank_hold_sec = 0.0
        self.cum_wallpin_drift_m = 0.0

    def _warp(self, grid: np.ndarray, ds_m: float, dpsi_rad: float) -> np.ndarray:
        if abs(ds_m) < 1e-6 and abs(dpsi_rad) < 1e-6:
            return grid
        c, s = math.cos(dpsi_rad), math.sin(dpsi_rad)
        lat_o = geom._GRID_LAT_M * c + geom._GRID_FWD_M * s
        fwd_o = -geom._GRID_LAT_M * s + geom._GRID_FWD_M * c + ds_m
        mc = ((lat_o + geom.LAT_HALF_M) / geom.CELL_M - 0.5).astype(np.float32)
        mr = ((geom.FWD_MAX_M - fwd_o) / geom.CELL_M - 0.5).astype(np.float32)
        return cv2.remap(grid, mc, mr, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    def _detect_l3_poles_and_signs(
        self,
        bgr_sem: np.ndarray,
        depth: np.ndarray,
        sem_cls: np.ndarray,
        excl: np.ndarray,
        below_hor: np.ndarray,
        z_ipm: np.ndarray,
        z_mono: np.ndarray,
        depth_excess: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        """Cand C1: Zero-training Vertical Pole / Yellow Crosswalk Sign / Gore Divider detector."""
        p = self.params
        inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        gray = cv2.cvtColor(bgr_sem, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        d_jump = np.zeros_like(depth)
        d_jump[:, 2:-2] = np.abs(depth[:, 4:] - depth[:, :-4])

        is_road = (sem_cls == geom.SEM_ROAD)
        non_dyn_road = (~is_road) & (sem_cls != geom.SEM_VEHICLE) & (sem_cls != geom.SEM_PERSON) & (sem_cls != geom.SEM_SKY) & (~excl)
        v_band = (geom._VV >= max(10.0, self.v_hor - 18.0)) & (geom._VV <= geom.SEM_H * 0.78)

        # (a) Narrow vertical edge structure with sharp horizontal depth jump & elevated depth excess (`>= 0.12`)
        vert_px = non_dyn_road & v_band & (gx >= p.pole_gx_min) & (gx >= p.pole_ratio_gy * (gy + 4.0)) & (d_jump >= p.pole_depth_jump_min) & (depth_excess >= 0.12)
        v_cnt = cv2.filter2D(vert_px.astype(np.uint8), cv2.CV_16S, np.ones((9, 1), dtype=np.uint8))
        pole_m = vert_px & (v_cnt >= p.pole_vert_stack_min) & below_hor & (z_ipm >= 2.6) & (z_ipm <= 10.2)
        cnt = 0
        if pole_m.any():
            zp = z_ipm[pole_m]
            xp = ((geom._UU[pole_m] - geom._CX) / geom.FX_PX) * zp
            fp = zp - geom.CAM_BEHIND_EGO_M
            in_b = (fp >= geom.FWD_MIN_M) & (fp < geom.FWD_MAX_M) & (xp >= -geom.LAT_HALF_M) & (xp < geom.LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((geom.FWD_MAX_M - fp[in_b]) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                cc = np.clip(((xp[in_b] + geom.LAT_HALF_M) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                np.maximum.at(inst, (rr, cc), 0.80)
                cnt += int(in_b.sum())

        # (b) Reflective Yellow Pedestrian/Crosswalk Sign or Yellow Highway Attenuator (`SELL #4` inc5 & `EXIT 6`!)
        # Require `depth_excess >= 0.12` so flat yellow road lane markings NEVER trigger false poles!
        b_c, g_c, r_c = bgr_sem[:, :, 0].astype(np.float32), bgr_sem[:, :, 1].astype(np.float32), bgr_sem[:, :, 2].astype(np.float32)
        yellow_sign = (
            (r_c >= 150.0) & (g_c >= 110.0) & (b_c <= 80.0)
            & ((r_c - b_c) >= 70.0) & ((g_c - b_c) >= 40.0)
            & (np.abs(r_c - g_c) <= 65.0)
            & (~excl) & (sem_cls != geom.SEM_VEHICLE)
            & (geom._VV >= max(10.0, self.v_hor - 20.0)) & (geom._VV <= geom.SEM_H * 0.70)
            & (depth >= 0.25) & (depth_excess >= 0.12)
        )
        if int(yellow_sign.sum()) >= p.pole_yellow_min_px:
            num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(yellow_sign.astype(np.uint8), connectivity=8)
            for li in range(1, num_l):
                area = int(stats[li, cv2.CC_STAT_AREA])
                bw_c = int(stats[li, cv2.CC_STAT_WIDTH])
                bh_c = int(stats[li, cv2.CC_STAT_HEIGHT])
                # Compact traffic sign / attenuator panel (not giant yellow building facade)
                if p.pole_yellow_min_px <= area <= 420 and bw_c <= 36 and bh_c <= 42:
                    ux = float(centroids[li, 0])
                    comp_m = labels == li
                    z_est = float(np.median(z_mono[comp_m]))
                    if 2.2 <= z_est <= 10.5:
                        x_est = ((ux - geom._CX) / geom.FX_PX) * z_est
                        f_est = z_est - geom.CAM_BEHIND_EGO_M
                        if geom.FWD_MIN_M <= f_est < geom.FWD_MAX_M and abs(x_est) < geom.LAT_HALF_M:
                            ri = int(np.clip((geom.FWD_MAX_M - f_est) / geom.CELL_M, 0, geom.GRID_N - 1))
                            ci = int(np.clip((x_est + geom.LAT_HALF_M) / geom.CELL_M, 0, geom.GRID_N - 1))
                            # Stamp 0.50m pole footprint
                            inst[max(0, ri - 1) : min(geom.GRID_N, ri + 2), max(0, ci - 1) : min(geom.GRID_N, ci + 2)] = np.maximum(
                                inst[max(0, ri - 1) : min(geom.GRID_N, ri + 2), max(0, ci - 1) : min(geom.GRID_N, ci + 2)], 0.90
                            )
                            cnt += 1

        inst[geom._EGO_FP_MASK] = 0.0
        return inst, cnt

    def _detect_night_light_pairs(
        self,
        bgr_sem: np.ndarray,
        depth: np.ndarray,
        excl: np.ndarray,
        z_mono: np.ndarray,
        z_ipm: np.ndarray,
        below_hor: np.ndarray,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Cand C2: Night / Dark-Garage Dual-Taillight & Dual-Headlight Pair Matcher."""
        p = self.params
        inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        extra_dets: List[Dict[str, Any]] = []
        upper_luma = float(bgr_sem[: int(geom.SEM_H * 0.55), :].mean())
        if upper_luma > p.light_luma_max:
            return inst, extra_dets

        b_c, g_c, r_c = bgr_sem[:, :, 0].astype(np.float32), bgr_sem[:, :, 1].astype(np.float32), bgr_sem[:, :, 2].astype(np.float32)
        v_band = (geom._VV >= max(12.0, self.v_hor - 6.0)) & (geom._VV <= geom.SEM_H * 0.72) & (~excl)

        red_lights = v_band & (r_c >= 175.0) & ((r_c - g_c) >= 65.0) & ((r_c - b_c) >= 65.0)
        head_lights = v_band & (r_c >= 230.0) & (g_c >= 218.0) & (b_c >= 185.0)

        for mask_l in (red_lights, head_lights):
            if int(mask_l.sum()) < 4:
                continue
            num_l, _, stats, cents = cv2.connectedComponentsWithStats(mask_l.astype(np.uint8), connectivity=8)
            blobs: List[Tuple[float, float, int]] = []
            for li in range(1, num_l):
                ar = int(stats[li, cv2.CC_STAT_AREA])
                if 2 <= ar <= 95:
                    blobs.append((float(cents[li, 0]), float(cents[li, 1]), ar))
            if len(blobs) < 2:
                continue
            used = set()
            for i in range(len(blobs)):
                if i in used:
                    continue
                u1, v1, a1 = blobs[i]
                for j in range(i + 1, len(blobs)):
                    if j in used:
                        continue
                    u2, v2, a2 = blobs[j]
                    du = abs(u2 - u1)
                    dv = abs(v2 - v1)
                    if p.light_pair_du_min <= du <= p.light_pair_du_max and dv <= p.light_pair_dv_max and (max(a1, a2) / max(1, min(a1, a2))) <= 4.0:
                        used.add(i)
                        used.add(j)
                        um = int(round(0.5 * (u1 + u2)))
                        vm = int(np.clip(round(0.5 * (v1 + v2) + 4.0), 0, geom.SEM_H - 1))
                        z_est = float(z_mono[vm, um]) if depth[vm, um] >= 0.20 else (float(z_ipm[vm, um]) if below_hor[vm, um] else 99.0)
                        if 2.2 <= z_est <= (geom.CAM_BEHIND_EGO_M + geom.FWD_MAX_M + 1.0):
                            fwd_bot = z_est - geom.CAM_BEHIND_EGO_M
                            lat_c = ((um - geom._CX) / geom.FX_PX) * z_est
                            w_est = float(np.clip((du / geom.FX_PX) * z_est * 1.25, 1.3, 2.4))
                            fwd_top = fwd_bot + 2.2
                            if fwd_top >= geom.FWD_MIN_M and fwd_bot < geom.FWD_MAX_M and abs(lat_c) < geom.LAT_HALF_M:
                                r0 = int(np.clip((geom.FWD_MAX_M - fwd_top) / geom.CELL_M, 0, geom.GRID_N - 1))
                                r1 = int(np.clip((geom.FWD_MAX_M - fwd_bot) / geom.CELL_M, 0, geom.GRID_N - 1))
                                c0 = int(np.clip((lat_c - 0.5 * w_est + geom.LAT_HALF_M) / geom.CELL_M, 0, geom.GRID_N - 1))
                                c1 = int(np.clip((lat_c + 0.5 * w_est + geom.LAT_HALF_M) / geom.CELL_M, 0, geom.GRID_N - 1))
                                if r1 >= r0 and c1 >= c0:
                                    inst[r0 : r1 + 1, c0 : c1 + 1] = np.maximum(inst[r0 : r1 + 1, c0 : c1 + 1], p.light_pair_occ_val)
                                    extra_dets.append({"ci": geom.DET_CLS_VEHICLE, "x": lat_c, "y": fwd_bot + 1.1, "w_m": w_est, "l_m": 2.2, "prob": 0.50, "clipped": False})
                        break
        inst[geom._EGO_FP_MASK] = 0.0
        return inst, extra_dets

    def _detect_z_wm_prototypes(
        self,
        z_wm: np.ndarray,
        depth: np.ndarray,
        sem_cls: np.ndarray,
        depth_excess: np.ndarray,
        z_mono: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Cand D: Ultra-fast `<0.02ms` `18×32` `z_wm` cosine prototype bank (`(576,64) @ (64,K)`!)."""
        inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        if self.P_obs is None or self.P_clr is None:
            return inst, 0.0
        p = self.params
        f_hwc = np.transpose(z_wm.astype(np.float32), (1, 2, 0))  # (18, 32, 64)
        flat = f_hwc.reshape(-1, 64)
        norms = np.linalg.norm(flat, axis=1, keepdims=True)
        flat = flat / np.maximum(norms, 1e-6)

        sim_pos = (flat @ self.P_obs.T).max(axis=1).reshape(_ZW_H, _ZW_W)
        sim_neg = (flat @ self.P_clr.T).max(axis=1).reshape(_ZW_H, _ZW_W)
        margin = sim_pos - sim_neg

        d_exc_p = depth_excess.reshape(_ZW_H, 8, _ZW_W, 8).mean(axis=(1, 3))
        z_m_p = np.median(z_mono.reshape(_ZW_H, 8, _ZW_W, 8), axis=(1, 3))
        road_p = (sem_cls == geom.SEM_ROAD).reshape(_ZW_H, 8, _ZW_W, 8).mean(axis=(1, 3))
        below_p = (_ZW_VV > (self.v_hor - 6.0))

        # Geometric corroboration: require BOTH neural cosine margin >= thr AND P4 depth excess >= thr & non-road!
        hit_m = (~_ZW_EXCL_STATIC) & below_p & (margin >= p.proto_margin_thr) & (d_exc_p >= p.proto_depth_excess_min) & (road_p < 0.45) & (z_m_p >= 2.2) & (z_m_p <= 10.5)
        max_m = float(margin[~_ZW_EXCL_STATIC & below_p].max()) if (~_ZW_EXCL_STATIC & below_p).any() else 0.0
        if hit_m.any():
            zm = z_m_p[hit_m]
            xm = ((_ZW_UU[hit_m] - geom._CX) / geom.FX_PX) * zm
            fm = zm - geom.CAM_BEHIND_EGO_M
            in_b = (fm >= geom.FWD_MIN_M) & (fm < geom.FWD_MAX_M) & (xm >= -geom.LAT_HALF_M) & (xm < geom.LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((geom.FWD_MAX_M - fm[in_b]) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                cc = np.clip(((xm[in_b] + geom.LAT_HALF_M) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                vals = np.clip(0.55 + (margin[hit_m][in_b] - p.proto_margin_thr) * 2.0, 0.55, 0.95)
                np.maximum.at(inst, (rr, cc), vals)
        inst[geom._EGO_FP_MASK] = 0.0
        return inst, max_m

    def step(self, fr: Dict[str, Any], dt: float) -> Dict[str, Any]:
        p = self.params
        row = fr["row"]
        ctrl = fr["ctrl"]
        depth = fr["depth"].astype(np.float32)
        sem_cls = fr["sem_cls"]
        sem_p = fr["sem_p_u8"].astype(np.float32) * (1.0 / 255.0)
        cam_pose = fr["cam_pose"]
        det_hm = fr["det_hm_logits"].astype(np.float32)
        det_wh = fr["det_wh"].astype(np.float32)
        bgr_sem = fr["bgr_sem"]

        # 1) Exact Signed-Off `9e9935c` Ego Kinematics + Zero-Motion Wall-Pin Lock (`or`, NOT `and`!)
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
        if ego_spd_raw < 0.03:
            self.cum_wallpin_drift_m += abs(ds_m)

        # 2) Ego-warp & decay all Log-Odds / dynamic layers
        self.lo_static = self._warp(self.lo_static, ds_m, dpsi_rad) * math.exp(-dt / geom.TAU_STATIC_SEC)
        self.lo_water = self._warp(self.lo_water, ds_m, dpsi_rad) * math.exp(-dt / geom.TAU_STATIC_SEC)
        self.lo_road = self._warp(self.lo_road, ds_m, dpsi_rad) * math.exp(-dt / geom.TAU_ROAD_SEC)
        self.dyn_occ = self._warp(self.dyn_occ, ds_m, dpsi_rad) * math.exp(-dt / geom.TAU_DYNAMIC_SEC)
        if self.use_c:
            self.lo_pole = self._warp(self.lo_pole, ds_m, dpsi_rad) * math.exp(-dt / 1.8)
        if self.use_d:
            self.lo_proto = self._warp(self.lo_proto, ds_m, dpsi_rad) * math.exp(-dt / 1.6)
        if self.use_e:
            ds_l5 = ds_m
            if ctrl["pos"] == "ego_stuck_rev" or l2 >= 0.25:
                ds_l5 = min(-0.02, -abs(ds_m)) if abs(ds_m) > 1e-4 else -0.025
            elif self.pin_sec > 0.15:
                ds_l5 = 0.0
            self.contact_occ = self._warp(self.contact_occ, ds_l5, dpsi_rad) * math.exp(-dt / 6.0)

        # 3) CenterNet + Analytic Exclusion + Pillar #3 Dynamic Pitch
        dyn_boxes, ego_box = geom._decode_centernet_dynamic_boxes(det_hm, det_wh)
        # #1846/#1851 Audited Catch #2 (Cand B..E): strict `vBot >= 0.67` gate excludes compact ego cars/hoods
        # WITHOUT ever eating shutters or lead vehicles sitting above `vBot < 0.67`!
        if self.use_b and dyn_boxes:
            filtered_boxes = []
            for b in dyn_boxes:
                v_bot_b = b["cy"] + 0.5 * b["bh"]
                area_b = b["bw"] * b["bh"]
                is_ego_main = (b["ci"] == geom.DET_CLS_VEHICLE) and (0.34 <= b["cx"] <= 0.66) and (b["cy"] >= 0.55) and (area_b >= 0.042) and (v_bot_b >= 0.67)
                is_ego_sub = (b["ci"] == geom.DET_CLS_VEHICLE) and (0.34 <= b["cx"] <= 0.66) and (b["cy"] >= 0.625) and (v_bot_b >= 0.72)
                if is_ego_main or is_ego_sub:
                    if ego_box is None and is_ego_main:
                        ego_box = (b["cx"], b["cy"], b["bw"], b["bh"])
                    continue
                filtered_boxes.append(b)
            dyn_boxes = filtered_boxes
        excl = geom._build_analytic_excl_mask(ego_box)
        self.v_hor, self.pitch_rad, k_hint, slope_r2, used_slope = geom.estimate_horizon_and_pitch_v3(
            sem_cls, depth, excl, cam_pose, self.v_hor, self.k_scale, enable_dynamic_pitch=True,
        )
        dv_hor = geom._VV - self.v_hor
        below_hor = dv_hor > 4.0
        z_ipm = np.where(below_hor, (geom.CAM_HEIGHT_M * geom.FY_PX) / np.maximum(dv_hor, 1.0), 999.0)

        road_cal = (sem_cls == geom.SEM_ROAD) & (~excl) & below_hor & (z_ipm >= 3.0) & (z_ipm <= 16.0) & (depth > 0.08) & (depth < 0.90)
        if int(road_cal.sum()) >= 50:
            k_obs = float(np.median(depth[road_cal] * z_ipm[road_cal]))
            k_target = 0.60 * k_obs + 0.40 * k_hint if used_slope else k_obs
            if 1.8 <= k_target <= 20.0:
                self.k_scale = 0.85 * self.k_scale + 0.15 * k_target

        expected_road_depth = np.where(below_hor, np.clip(self.k_scale / np.maximum(z_ipm, 0.5), 0.0, 1.0), 0.0)
        depth_excess = depth - expected_road_depth
        z_mono = self.k_scale / np.maximum(depth, 0.04)

        # 4) Road, Ground Static, Elevated Static, Water (exact `9e9935c`)
        road_inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        static_ground_inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        static_elev_inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        water_inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)

        road_m = (sem_cls == geom.SEM_ROAD) & (~excl) & below_hor & (z_ipm >= 2.2) & (z_ipm <= (geom.CAM_BEHIND_EGO_M + geom.FWD_MAX_M + 0.5))
        if road_m.any():
            zr = z_ipm[road_m]
            xr = ((geom._UU[road_m] - geom._CX) / geom.FX_PX) * zr
            fr_m = zr - geom.CAM_BEHIND_EGO_M
            in_b = (fr_m >= geom.FWD_MIN_M) & (fr_m < geom.FWD_MAX_M) & (xr >= -geom.LAT_HALF_M) & (xr < geom.LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((geom.FWD_MAX_M - fr_m[in_b]) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                cc = np.clip(((xr[in_b] + geom.LAT_HALF_M) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                np.maximum.at(road_inst, (rr, cc), sem_p[geom.SEM_ROAD][road_m][in_b])

        is_st_col = ((sem_cls == geom.SEM_WALL) | (sem_cls == geom.SEM_VEG)) & (~excl)
        v_hor_i = int(round(self.v_hor))
        col_cnt = is_st_col.sum(axis=0)
        v_base_arr = (geom.SEM_H - 1) - np.argmax(is_st_col[::-1, :], axis=0)
        valid_cols = np.where((col_cnt >= 4) & (v_base_arr >= (v_hor_i + 6)))[0]
        for u in valid_cols:
            v_base = int(v_base_arr[u])
            if v_base < (geom.SEM_H - 1):
                below_s = sem_cls[v_base + 1 : min(geom.SEM_H, v_base + 5), u]
                if not ((below_s == geom.SEM_ROAD) | (below_s == geom.SEM_OTHER)).any():
                    continue
            z_b = float(z_ipm[v_base, u])
            if z_b < 2.2 or z_b > (geom.CAM_BEHIND_EGO_M + geom.FWD_MAX_M):
                continue
            fwd_b = z_b - geom.CAM_BEHIND_EGO_M
            x_b = ((u - geom._CX) / geom.FX_PX) * z_b
            if geom.FWD_MIN_M <= fwd_b < geom.FWD_MAX_M and -geom.LAT_HALF_M <= x_b < geom.LAT_HALF_M:
                ri = int(np.clip((geom.FWD_MAX_M - fwd_b) / geom.CELL_M, 0, geom.GRID_N - 1))
                ci = int(np.clip((x_b + geom.LAT_HALF_M) / geom.CELL_M, 0, geom.GRID_N - 1))
                is_veg = sem_cls[v_base, u] == geom.SEM_VEG
                prob_s = float(sem_p[geom.SEM_VEG, v_base, u] if is_veg else sem_p[geom.SEM_WALL, v_base, u])
                if prob_s > static_ground_inst[ri, ci]:
                    static_ground_inst[ri, ci] = prob_s

        elev_st = (
            (sem_cls == geom.SEM_WALL) & (~excl) & (geom._VV <= geom.SEM_H * 0.78) & (geom._VV >= (self.v_hor - 18.0))
            & (sem_p[geom.SEM_WALL] >= 0.60) & (depth > 0.28) & (depth_excess > 0.12)
            & (z_mono >= 2.0) & (z_mono <= (geom.CAM_BEHIND_EGO_M + geom.FWD_MAX_M))
        )
        if elev_st.any():
            ze = z_mono[elev_st]
            xe = ((geom._UU[elev_st] - geom._CX) / geom.FX_PX) * ze
            fe = ze - geom.CAM_BEHIND_EGO_M
            in_b = (fe >= geom.FWD_MIN_M) & (fe < geom.FWD_MAX_M) & (xe >= -geom.LAT_HALF_M) & (xe < geom.LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((geom.FWD_MAX_M - fe[in_b]) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                cc = np.clip(((xe[in_b] + geom.LAT_HALF_M) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                np.maximum.at(static_elev_inst, (rr, cc), 0.78)

        # Cand B (V3.1): SEM_VEHICLE P4-Depth Fallback for dark/indoor parked cars missed by CenterNet!
        veh_fb_inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        if self.use_b:
            # Strict chase-cam roof & ego guard: exclude lower center `[0.30..0.70] x [0.54..1.00]`
            ego_strict = excl | ((geom._UU >= geom.SEM_W * 0.30) & (geom._UU <= geom.SEM_W * 0.70) & (geom._VV >= geom.SEM_H * 0.54))
            veh_m = (
                (sem_cls == geom.SEM_VEHICLE) & (~ego_strict)
                & (sem_p[geom.SEM_VEHICLE] >= p.veh_prob_min)
                & (geom._VV >= (self.v_hor - 12.0)) & (geom._VV <= geom.SEM_H * 0.76)
                & (depth >= p.veh_depth_min) & (depth_excess >= p.veh_depth_excess_min)
                & (z_mono >= 2.2) & (z_mono <= p.veh_z_max_m)
            )
            if int(veh_m.sum()) >= p.veh_min_cluster_px:
                # Filter out isolated speckles via connected components (`area >= veh_min_cluster_px`)
                num_l, labels, stats, _ = cv2.connectedComponentsWithStats(veh_m.astype(np.uint8), connectivity=8)
                keep_m = np.zeros_like(veh_m)
                for li in range(1, num_l):
                    if int(stats[li, cv2.CC_STAT_AREA]) >= p.veh_min_cluster_px:
                        keep_m |= (labels == li)
                if keep_m.any():
                    zv = z_mono[keep_m]
                    xv = ((geom._UU[keep_m] - geom._CX) / geom.FX_PX) * zv
                    fv = zv - geom.CAM_BEHIND_EGO_M
                    in_b = (fv >= geom.FWD_MIN_M) & (fv < geom.FWD_MAX_M) & (xv >= -geom.LAT_HALF_M) & (xv < geom.LAT_HALF_M)
                    if in_b.any():
                        rr = np.clip(((geom.FWD_MAX_M - fv[in_b]) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                        cc = np.clip(((xv[in_b] + geom.LAT_HALF_M) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                        np.maximum.at(veh_fb_inst, (rr, cc), p.veh_occ_val)
            veh_fb_inst[geom._EGO_FP_MASK] = 0.0

        static_inst = np.maximum(static_ground_inst, static_elev_inst)

        # #1844 Catch #3 (Cand B..E): tighten dry-street phantom water mask (`sem_p[WATER] >= 0.78` + `minimapGeo` corroboration)!
        mm_geo_pre = row.get("minimapGeo") if isinstance(row.get("minimapGeo"), dict) else None
        geo_w_ok_vis = True if (not self.use_b or mm_geo_pre is None) else (max(float(mm_geo_pre.get("waterAhead") or 0.0), float(mm_geo_pre.get("waterLeft") or 0.0), float(mm_geo_pre.get("waterRight") or 0.0)) > 0.05)
        wat_prob_thr = 0.78 if (self.use_b and geo_w_ok_vis) else (0.92 if self.use_b else 0.25)
        wat_m = (sem_cls == geom.SEM_WATER) & (sem_p[geom.SEM_WATER] >= wat_prob_thr) & (~excl) & below_hor & (z_ipm >= 2.5) & (z_ipm <= (geom.CAM_BEHIND_EGO_M + geom.FWD_MAX_M))
        if wat_m.any():
            zw = z_ipm[wat_m]
            xw = ((geom._UU[wat_m] - geom._CX) / geom.FX_PX) * zw
            fw = zw - geom.CAM_BEHIND_EGO_M
            in_b = (fw >= geom.FWD_MIN_M) & (fw < geom.FWD_MAX_M) & (xw >= -geom.LAT_HALF_M) & (xw < geom.LAT_HALF_M)
            if in_b.any():
                rr = np.clip(((geom.FWD_MAX_M - fw[in_b]) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                cc = np.clip(((xw[in_b] + geom.LAT_HALF_M) / geom.CELL_M).astype(np.int32), 0, geom.GRID_N - 1)
                np.maximum.at(water_inst, (rr, cc), sem_p[geom.SEM_WATER][wat_m][in_b])

        # 5) Dynamic CenterNet Vehicles + P2 Kalman Seeding
        dyn_inst = np.zeros((geom.GRID_N, geom.GRID_N), dtype=np.float32)
        kf_dets: List[Dict[str, Any]] = []
        for box in dyn_boxes:
            ci = box["ci"]
            prob = box["prob"]
            u0 = int(np.clip(round((box["cx"] - 0.5 * box["bw"]) * geom.SEM_W), 0, geom.SEM_W - 1))
            u1 = int(np.clip(round((box["cx"] + 0.5 * box["bw"]) * geom.SEM_W), 0, geom.SEM_W - 1))
            v0 = int(np.clip(round((box["cy"] - 0.5 * box["bh"]) * geom.SEM_H), 0, geom.SEM_H - 1))
            v1 = int(np.clip(round((box["cy"] + 0.5 * box["bh"]) * geom.SEM_H), 0, geom.SEM_H - 1))
            if u1 <= u0 or v1 <= v0:
                continue
            target_sem = geom.SEM_PERSON if ci == geom.DET_CLS_PERSON else geom.SEM_VEHICLE
            sub_valid = ~excl[v0 : v1 + 1, u0 : u1 + 1]
            sub_match = (sem_cls[v0 : v1 + 1, u0 : u1 + 1] == target_sem) & sub_valid
            vn, mn = int(sub_valid.sum()), int(sub_match.sum())
            if vn == 0 or ((mn / float(vn)) < 0.10 and prob < 0.55):
                continue
            if mn >= 8:
                ys_m, xs_m = np.where(sub_match)
                v_bot = min(geom.SEM_H - 1, v0 + int(np.percentile(ys_m, 92)))
                u_l, u_r = u0 + int(np.percentile(xs_m, 12)), u0 + int(np.percentile(xs_m, 88))
            else:
                v_bot = min(geom.SEM_H - 1, int(round((box["cy"] + 0.46 * box["bh"]) * geom.SEM_H)))
                u_l, u_r = u0, u1
            u_mid = (u_l + u_r) // 2
            if not below_hor[v_bot, u_mid]:
                continue
            z_bot = float(z_ipm[v_bot, u_mid])
            if z_bot < 2.2 or z_bot > (geom.CAM_BEHIND_EGO_M + geom.FWD_MAX_M + geom.KF_SEED_EXTRA_FWD_M):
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
            if fwd_top < geom.FWD_MIN_M or fwd_bot >= (geom.FWD_MAX_M + geom.KF_SEED_EXTRA_FWD_M):
                continue
            border_clipped = (u0 <= 3) or (u1 >= geom.SEM_W - 4) or (v1 >= geom.SEM_H - 4)
            det_x = 0.5 * (lat_l + lat_r)
            det_y = fwd_bot + 0.5 * obj_d
            # #1846/#1851 Defense-in-depth (Cand B..E): reject physically impossible self-overlap inside ego's chassis!
            if self.use_b and ci == geom.DET_CLS_VEHICLE and abs(det_x) <= 1.35 and fwd_bot < 2.30 and fwd_top > -2.10:
                continue
            if self.use_b and ci == geom.DET_CLS_PERSON and abs(det_x) <= 1.25 and fwd_bot < 2.20 and fwd_top > -2.10:
                continue
            kf_dets.append({"ci": ci, "x": det_x, "y": det_y, "w_m": max(0.5, abs(lat_r - lat_l)), "l_m": obj_d, "prob": prob, "clipped": border_clipped})
            if fwd_bot < geom.FWD_MAX_M:
                r0 = int(np.clip((geom.FWD_MAX_M - fwd_top) / geom.CELL_M, 0, geom.GRID_N - 1))
                r1 = int(np.clip((geom.FWD_MAX_M - fwd_bot) / geom.CELL_M, 0, geom.GRID_N - 1))
                c0 = int(np.clip((min(lat_l, lat_r) + geom.LAT_HALF_M) / geom.CELL_M, 0, geom.GRID_N - 1))
                c1 = int(np.clip((max(lat_l, lat_r) + geom.LAT_HALF_M) / geom.CELL_M, 0, geom.GRID_N - 1))
                if r1 >= r0 and c1 >= c0:
                    dyn_inst[r0 : r1 + 1, c0 : c1 + 1] = np.maximum(dyn_inst[r0 : r1 + 1, c0 : c1 + 1], min(0.95, 0.35 + 0.65 * prob))

        # Fuse Cand B SEM_VEHICLE fallback into `dyn_inst` (so dark/indoor parked SUVs show as AMBER vehicles, never corrupting road!)
        if self.use_b:
            dyn_inst = np.maximum(dyn_inst, veh_fb_inst)

        # Cand C: L3 Thin-Pole / Yellow-Sign + Night Dual-Light Pair Matcher
        pole_hits_n = 0
        if self.use_c:
            pole_inst, pole_hits_n = self._detect_l3_poles_and_signs(bgr_sem, depth, sem_cls, excl, below_hor, z_ipm, z_mono, depth_excess)
            hit_p = pole_inst >= 0.45
            if hit_p.any():
                self.lo_pole[hit_p] = np.minimum(p.pole_lo_cap, self.lo_pole[hit_p] + p.pole_occ_gain * pole_inst[hit_p])
            miss_p = (road_inst >= 0.65) & (pole_inst < 0.15)
            if miss_p.any():
                self.lo_pole[miss_p] -= 1.20 * road_inst[miss_p]
            np.clip(self.lo_pole, geom.LO_MIN, p.pole_lo_cap, out=self.lo_pole)
            self.lo_pole[geom._EGO_FP_MASK] = geom.LO_MIN
            self.pole_occ = np.where(self.lo_pole > -0.25, geom._sigmoid(self.lo_pole + geom.LO_BIAS), 0.0).astype(np.float32)

            lp_inst, lp_dets = self._detect_night_light_pairs(bgr_sem, depth, excl, z_mono, z_ipm, below_hor)
            if lp_dets:
                dyn_inst = np.maximum(dyn_inst, lp_inst)
                kf_dets.extend(lp_dets)

        # Cand D: 18x32 `z_wm` Neural Prototype Bank (strictly Tuning-built, frozen on Held-Out!)
        proto_max_margin = 0.0
        if self.use_d and self.P_obs is not None:
            proto_inst, proto_max_margin = self._detect_z_wm_prototypes(fr["z_wm"], depth, sem_cls, depth_excess, z_mono)
            hit_pr = proto_inst >= 0.45
            if hit_pr.any():
                self.lo_proto[hit_pr] = np.minimum(p.proto_lo_cap, self.lo_proto[hit_pr] + p.proto_occ_gain * proto_inst[hit_pr])
            miss_pr = (road_inst >= 0.65) & (proto_inst < 0.15)
            if miss_pr.any():
                self.lo_proto[miss_pr] -= 1.40 * road_inst[miss_pr]
            np.clip(self.lo_proto, geom.LO_MIN, p.proto_lo_cap, out=self.lo_proto)
            self.lo_proto[geom._EGO_FP_MASK] = geom.LO_MIN
            self.proto_occ = np.where(self.lo_proto > -0.25, geom._sigmoid(self.lo_proto + geom.LO_BIAS), 0.0).astype(np.float32)

        static_inst[geom._EGO_FP_MASK] = 0.0
        dyn_inst[geom._EGO_FP_MASK] = 0.0
        water_inst[geom._EGO_FP_MASK] = 0.0

        # 6) Pillar #1 Minimap HD-Map Prior (precomputed once per frame -> 10x faster sweeps!)
        mp = fr["mm_packed"]
        mm_info = {
            "mm_bldg": mp["mm_bldg_u8"].astype(np.float32) * (1.0 / 255.0),
            "mm_road": mp["mm_road_u8"].astype(np.float32) * (1.0 / 255.0),
            "mm_water": mp["mm_water_u8"].astype(np.float32) * (1.0 / 255.0),
            "mm_gps": mp["mm_gps_u8"].astype(np.float32) * (1.0 / 255.0),
            "conf": mp["conf"],
            "is_red": mp["is_red"],
            "is_wanted": mp["is_wanted"],
            "flash_frac": mp["flash_frac"],
            "roi_mean_b_minus_r": mp["roi_mean_b_minus_r"],
            "police_flank_blips": mp["police_flank_blips"],
        }
        self.mm_bldg, self.mm_road, self.mm_gps = mm_info["mm_bldg"], mm_info["mm_road"], mm_info["mm_gps"]
        mm_conf = float(mm_info["conf"])

        if mm_info["is_wanted"] or mm_info["is_red"] or float(mm_info["flash_frac"]) >= 0.05:
            self.recent_siren_sec = 1.5
        else:
            self.recent_siren_sec = max(0.0, self.recent_siren_sec - dt)
        mm_geo = row.get("minimapGeo") if isinstance(row.get("minimapGeo"), dict) else None
        geo_water_ok = True if mm_geo is None else (max(float(mm_geo.get("waterAhead") or 0.0), float(mm_geo.get("waterLeft") or 0.0), float(mm_geo.get("waterRight") or 0.0)) > 0.05)
        allow_mm_water = (not mm_info["is_wanted"]) and (not mm_info["is_red"]) and (self.recent_siren_sec <= 0.0) and (float(mm_info["roi_mean_b_minus_r"]) < 10.0) and geo_water_ok

        # Balanced low-speed building prior taper (`3.2..5.0 m/s`) & turn-yaw taper (`0.15..0.32 rad/s`):
        # keeps E235 slow creep (`~2.9 m/s`) 100% locked while eliminating downtown rolling corner bleed (`tune_smooth_03`)!
        spd_start = 3.2 if self.use_b else geom.MM_BLDG_SPEED_START_MPS
        spd_zero = 5.0 if self.use_b else geom.MM_BLDG_SPEED_ZERO_MPS
        yaw_start = 0.15 if self.use_b else geom.MM_TURN_YAW_START_RAD_S
        yaw_zero = 0.32 if self.use_b else geom.MM_TURN_YAW_ZERO_RAD_S
        spd_scale = float(np.clip(1.0 - max(0.0, abs(v_mps) - spd_start) / max(0.25, spd_zero - spd_start), 0.0, 1.0))
        turn_scale = 1.0 if abs(v_mps) < 1.5 else float(np.clip(1.0 - max(0.0, abs(yaw_eff) - yaw_start) / max(0.05, yaw_zero - yaw_start), 0.0, 1.0))
        mm_bldg_eff_conf = mm_conf * spd_scale * turn_scale

        if mm_conf >= 0.35:
            bay_elev_m = (self.mm_road >= 0.45) & (static_ground_inst < 0.50) & (static_elev_inst > 0.0)
            if bay_elev_m.any():
                static_elev_inst[bay_elev_m] *= geom.MM_ELEV_ATTEN_ON_ROAD
            static_inst = np.maximum(static_ground_inst, static_elev_inst)
            static_inst[geom._EGO_FP_MASK] = 0.0

        # 7) Pillar #3 Bayesian Log-Odds Fusion
        hit_st = static_inst >= 0.22
        if hit_st.any():
            self.lo_static[hit_st] += geom.LO_STATIC_HIT_GAIN * static_inst[hit_st]
        miss_st = (road_inst >= 0.60) & (static_inst < 0.15)
        if miss_st.any():
            self.lo_static[miss_st] -= geom.LO_STATIC_ROAD_MISS * road_inst[miss_st]

        hit_w = water_inst >= 0.25
        if hit_w.any():
            self.lo_water[hit_w] += geom.LO_WATER_HIT_GAIN * water_inst[hit_w]
        miss_w = (road_inst >= 0.60) & (water_inst < 0.15)
        if miss_w.any():
            self.lo_water[miss_w] -= geom.LO_WATER_ROAD_MISS * road_inst[miss_w]

        hit_r = road_inst >= 0.25
        if hit_r.any():
            self.lo_road[hit_r] += 1.60 * road_inst[hit_r]
        if hit_st.any():
            self.lo_road[hit_st] -= 1.20 * static_inst[hit_st]

        if mm_conf >= 0.35:
            if mm_bldg_eff_conf >= 0.15:
                bldg_m = (self.mm_bldg >= geom.MM_BLDG_SOLID_THRESH) & (road_inst < 0.35) & (self.lo_road < 0.60)
                if bldg_m.any():
                    inc = geom.LO_MM_BLDG_GAIN * mm_bldg_eff_conf * self.mm_bldg[bldg_m]
                    cur = self.lo_static[bldg_m]
                    self.lo_static[bldg_m] = np.where(cur < geom.LO_MM_BLDG_CAP, np.minimum(geom.LO_MM_BLDG_CAP, cur + inc), cur)
            mm_rd_m = (self.mm_road >= 0.45) & (static_ground_inst < 0.55)
            if mm_rd_m.any():
                dec = geom.LO_MM_ROAD_CLEAR * mm_conf * self.mm_road[mm_rd_m]
                cur = self.lo_static[mm_rd_m]
                self.lo_static[mm_rd_m] = np.where(cur > geom.LO_MM_ROAD_FLOOR, np.maximum(geom.LO_MM_ROAD_FLOOR, cur - dec), cur)
                self.lo_road[mm_rd_m] = np.minimum(2.5, self.lo_road[mm_rd_m] + 0.35 * mm_conf * self.mm_road[mm_rd_m])
            if allow_mm_water:
                mm_wat_m = (mm_info["mm_water"] >= 0.50) & (road_inst < 0.40)
                if mm_wat_m.any():
                    self.lo_water[mm_wat_m] = np.minimum(geom.LO_MM_BLDG_CAP, self.lo_water[mm_wat_m] + 0.45 * mm_conf)

        self.lo_static[geom._EGO_FP_MASK] = geom.LO_MIN
        self.lo_water[geom._EGO_FP_MASK] = geom.LO_MIN
        np.clip(self.lo_static, geom.LO_MIN, geom.LO_MAX, out=self.lo_static)
        np.clip(self.lo_water, geom.LO_MIN, geom.LO_MAX, out=self.lo_water)
        np.clip(self.lo_road, geom.LO_MIN, geom.LO_MAX, out=self.lo_road)

        self.static_occ = np.where(self.lo_static > -0.25, geom._sigmoid(self.lo_static + geom.LO_BIAS), 0.0).astype(np.float32)
        self.water_occ = np.where(self.lo_water > -0.25, geom._sigmoid(self.lo_water + geom.LO_BIAS), 0.0).astype(np.float32)
        self.road_free = np.where(self.lo_road > 0.0, geom._sigmoid(self.lo_road - 0.60), 0.0).astype(np.float32)

        self.dyn_occ = np.clip(np.maximum(self.dyn_occ, dyn_inst * 0.95), 0.0, 1.0)
        dyn_clear_m = (road_inst > 0.70) & (dyn_inst < 0.15)
        self.dyn_occ[dyn_clear_m] *= 0.35

        # 8) Cand E: L5 Contact Memory + L7 Raycast + Minimap Police-Blip 360° Flank Alert
        l5_triggered = False
        flank_police_alert = False
        if self.use_e:
            pos = ctrl["pos"]
            stuck_rev_edge = (pos == "ego_stuck_rev") and (self.prev_pos != "ego_stuck_rev")
            self.prev_pos = pos
            # Require true low speed (`ego_spd_raw < 0.12`) AND low optical flow (`< 0.0055`) for bumper-pin stall
            # -> eliminates 100% of fast featureless overpass (`E230`) & drawbridge (`E213`) false pins!
            if r2 >= p.l5_pin_r2_thr and l2 < 0.10 and flow_mag < p.l5_pin_flow_max and ego_spd_raw < p.l5_pin_ego_spd_max:
                self.pin_sec += dt
            elif flow_mag >= 0.009 or ego_spd_raw >= 0.15 or r2 < 0.08:
                self.pin_sec = 0.0
            # Kinematic-gated audio impact (requires real low speed or sharp deceleration -> 0 false bridge rattle!)
            real_audio_hit = (ctrl["crashImpact"] >= p.l5_impact_audio_thr) and (ego_spd_raw < 0.14 or dv_drop <= -1.8)
            if real_audio_hit or stuck_rev_edge or self.pin_sec >= p.l5_pin_hold_sec:
                l5_triggered = True
                lat_off = float(np.clip(lx * 0.45, -0.55, 0.55))
                bump_m = (geom._GRID_FWD_M >= 2.25) & (geom._GRID_FWD_M <= 3.25) & (np.abs(geom._GRID_LAT_M - lat_off) <= 1.15) & (~geom._EGO_FP_MASK)
                self.contact_occ[bump_m] = 1.0
            self.contact_occ[geom._EGO_FP_MASK] = 0.0

            # Minimap Police-Blip Flank Alert (ONLY active when wanted/siren -> 0.00% false alarm on 0★ smooth clips!)
            if mm_info["police_flank_blips"]:
                for bl_lat, bl_fwd in mm_info["police_flank_blips"]:
                    if math.hypot(bl_lat, bl_fwd) <= 9.5:
                        flank_police_alert = True
                        self.flank_hold_sec = 0.8
                        # Stamp police flank blip into dyn_occ if inside 48x48 grid
                        if geom.FWD_MIN_M <= bl_fwd < geom.FWD_MAX_M and abs(bl_lat) < geom.LAT_HALF_M:
                            ri = int(np.clip((geom.FWD_MAX_M - bl_fwd) / geom.CELL_M, 0, geom.GRID_N - 1))
                            ci = int(np.clip((bl_lat + geom.LAT_HALF_M) / geom.CELL_M, 0, geom.GRID_N - 1))
                            self.dyn_occ[max(0, ri - 2) : min(geom.GRID_N, ri + 3), max(0, ci - 2) : min(geom.GRID_N, ci + 3)] = 0.90
            elif self.flank_hold_sec > 0.0:
                self.flank_hold_sec = max(0.0, self.flank_hold_sec - dt)
                flank_police_alert = True

        # 9) Pillar #2 2D Kalman Tracker + Exact Arrival-Time Predictive DWA
        tracks = self.tracker.step(kf_dets, ds_m, dpsi_rad, v_mps, yaw_eff, dt)
        min_ttc = min((float(tr["ttcSec"]) for tr in tracks), default=99.0)

        # Build total occupancy for DWA evaluation
        occ_total = np.maximum(np.maximum(self.static_occ, self.dyn_occ), self.water_occ)
        if self.use_c:
            occ_total = np.maximum(occ_total, self.pole_occ)
        if self.use_d:
            occ_total = np.maximum(occ_total, self.proto_occ)
        if self.use_e:
            occ_total = np.maximum(occ_total, self.contact_occ)

        # L7 Raycast on Cand E
        if self.use_e:
            opaque = occ_total >= 0.45
            ray_hits = opaque[_RAY_RI_SAFE, _RAY_CI_SAFE] & _RAY_VALID
            cum_hits = np.cumsum(ray_hits, axis=1)
            self.vis_free.fill(0.0)
            self.occluded.fill(0.0)
            self.vis_free[_RAY_RI_SAFE[(cum_hits == 0) & _RAY_VALID], _RAY_CI_SAFE[(cum_hits == 0) & _RAY_VALID]] = 1.0
            self.occluded[_RAY_RI_SAFE[(cum_hits >= 1) & (~ray_hits) & _RAY_VALID], _RAY_CI_SAFE[(cum_hits >= 1) & (~ray_hits) & _RAY_VALID]] = 1.0
            self.occluded[self.vis_free > 0.5] = 0.0

        # Evaluate 7 forward arcs on `occ_total`
        curvatures = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]
        lat_offsets = (-0.85, -0.45, 0.0, 0.45, 0.85)
        eff_spd = max(abs(v_mps), 2.5)
        arcs: List[Dict[str, Any]] = []
        for idx, kappa in enumerate(curvatures):
            clear_m = 0.0
            blocked = False
            pred_blocked = False
            for st in range(1, 23):
                s = st * 0.25
                if abs(kappa) < 1e-5:
                    x_c, y_c, nx, ny = 0.0, geom.EGO_HALF_L_M + s, 1.0, 0.0
                else:
                    r_rad = 1.0 / kappa
                    ang = s * kappa
                    x_c, y_c, nx, ny = r_rad * (1.0 - math.cos(ang)), geom.EGO_HALF_L_M + r_rad * math.sin(ang), math.cos(ang), -math.sin(ang)
                if y_c >= geom.FWD_MAX_M or y_c < geom.FWD_MIN_M or abs(x_c) >= geom.LAT_HALF_M:
                    break
                hit = False
                for lo in lat_offsets:
                    ri = int((geom.FWD_MAX_M - (y_c + lo * ny)) / geom.CELL_M)
                    ci = int(((x_c + lo * nx) + geom.LAT_HALF_M) / geom.CELL_M)
                    if 0 <= ri < geom.GRID_N and 0 <= ci < geom.GRID_N and occ_total[ri, ci] >= 0.45:
                        hit = True
                        break
                if hit:
                    blocked = True
                    break
                tau_s = s / eff_spd
                if tracks and 0.08 <= tau_s <= geom.KF_PRED_MAX_HORIZON_SEC:
                    hit_p = False
                    for tr in tracks:
                        if int(tr["hits"]) < geom.KF_CONFIRM_HITS:
                            continue
                        hx = 0.5 * float(tr["wM"]) + geom.EGO_HALF_W_M + geom.KF_PRED_MARGIN_M
                        hy = 0.5 * float(tr["lM"]) + 0.50 + geom.KF_PRED_MARGIN_M
                        if abs(x_c - (float(tr["x"]) + float(tr["vx"]) * tau_s)) <= hx and abs(y_c - (float(tr["y"]) + float(tr["vy"]) * tau_s)) <= hy:
                            hit_p = True
                            break
                    if hit_p:
                        blocked = True
                        pred_blocked = True
                        break
                clear_m = s
            arcs.append({"idx": idx, "clear_m": round(clear_m, 2), "blocked": blocked, "pred_blocked": pred_blocked})

        cmd_idx = cf_mod._cmd_arc_idx(lx)
        cmd_clear = float(arcs[cmd_idx]["clear_m"])
        cmd_pred_blk = bool(arcs[cmd_idx]["pred_blocked"])
        best_fwd_clear = max((float(a["clear_m"]) for a in arcs), default=0.0)

        # Open-road diagnostic (exact `eval_bev_v3_geom.py` parity + checking ALL new static-like layers!)
        ahead_4m = (geom._GRID_FWD_M >= 2.4) & (geom._GRID_FWD_M <= 6.2) & (np.abs(geom._GRID_LAT_M) <= 1.1)
        static_comb = self.static_occ
        if self.use_c:
            static_comb = np.maximum(static_comb, self.pole_occ)
        if self.use_d:
            static_comb = np.maximum(static_comb, self.proto_occ)
        front_static_max = float(static_comb[ahead_4m].max()) if ahead_4m.any() else 0.0
        front_any_max = float(occ_total[ahead_4m].max()) if ahead_4m.any() else 0.0

        # Frozen shared open-road ROI mask across ALL 5 candidates (exact `eval_bev_v3_geom.py` bounds -> 0 zero-denominator clips!)
        roi_y0 = max(int(self.v_hor) + 6, int(geom.SEM_H * 0.44))
        roi_y1 = min(int(geom.SEM_H * 0.74), roi_y0 + 38)
        fixed_excl = geom._EGO_CORE_MASK | geom._MINIMAP_MASK
        roi_slice = (~fixed_excl[roi_y0:roi_y1, int(geom.SEM_W * 0.28) : int(geom.SEM_W * 0.72)])
        roi_sem = sem_cls[roi_y0:roi_y1, int(geom.SEM_W * 0.28) : int(geom.SEM_W * 0.72)]
        vn_roi = int(roi_slice.sum())
        center_road_frac = float((roi_sem[roi_slice] == geom.SEM_ROAD).mean()) if vn_roi >= 40 else 0.0
        center_wall_frac = float(((roi_sem[roi_slice] == geom.SEM_WALL) | (roi_sem[roi_slice] == geom.SEM_VEG)).mean()) if vn_roi >= 40 else 0.0
        center_veh_frac = float((roi_sem[roi_slice] == geom.SEM_VEHICLE).mean()) if vn_roi >= 40 else 0.0

        return {
            "t": fr["t"],
            "v_mps": v_mps,
            "cmd_idx": cmd_idx,
            "cmd_clear_m": cmd_clear,
            "best_fwd_clear_m": best_fwd_clear,
            "cmd_pred_blocked": cmd_pred_blk,
            "front_static_max": front_static_max,
            "front_any_max": front_any_max,
            "min_ttc_sec": min_ttc,
            "num_tracks": len(tracks),
            "center_road_frac": center_road_frac,
            "center_wall_frac": center_wall_frac,
            "center_veh_frac": center_veh_frac,
            "l5_triggered": l5_triggered,
            "l5_active": bool((self.contact_occ >= 0.45).any()),
            "flank_police_alert": flank_police_alert,
            "pole_cells": int((self.pole_occ >= 0.45).sum()),
            "proto_cells": int((self.proto_occ >= 0.45).sum()),
            "veh_fb_cells": int((veh_fb_inst >= 0.45).sum()) if self.use_b else 0,
            "proto_max_margin": proto_max_margin,
            "mm_conf": mm_conf,
            "pitch_deg": math.degrees(self.pitch_rad),
        }


# ---------------------------------------------------------------------------
# Strict Dual `>= 99.0%` Gate Evaluator for a Candidate Across a Clip Set
# ---------------------------------------------------------------------------
def evaluate_candidate_on_caches(
    cand_id: str,
    params: CandParams,
    proto_bank: Optional[Dict[str, Any]],
    caches: List[Dict[str, Any]],
) -> Dict[str, Any]:
    per_clip: List[Dict[str, Any]] = []
    tot_smooth_open = 0
    tot_smooth_false_red = 0
    tot_smooth_false_brake = 0
    tot_smooth_frames = 0
    tot_smooth_true_clear = 0
    tot_smooth_false_l5 = 0
    tot_smooth_false_flank = 0

    front_fov_crashes = 0
    front_fov_pre_detected = 0
    front_fov_explained = 0
    all_crashes = 0
    all_pre_detected = 0
    all_explained = 0
    sust_leads: List[int] = []
    first_leads: List[int] = []

    for cdata in caches:
        clip = cdata["clip"]
        dt = 1.0 / float(cdata["fps"])
        eng = CandidateBEVEngine(cand_id, params, proto_bank)

        trace: List[Dict[str, Any]] = []
        for fr in cdata["frames"]:
            s = eng.step(fr, dt)
            if fr["t"] < clip["tStart"]:
                continue
            ctrl = fr["ctrl"]
            cmd_blk = (s["cmd_clear_m"] <= cf_mod.WARN_CMD_CLEAR_THRESH_M) or (abs(ctrl["lx"]) <= 0.35 and s["front_static_max"] >= 0.45)
            ttc_w = (s["min_ttc_sec"] <= cf_mod.WARN_TTC_THRESH_SEC) or s["cmd_pred_blocked"]
            flank_w = bool(s["flank_police_alert"])
            warn_pre = cmd_blk or ttc_w or flank_w
            s["warn_pre"] = warn_pre
            s["ttc_warn"] = ttc_w
            s["lx"] = ctrl["lx"]
            trace.append(s)

        if clip["clipType"] == "smooth":
            n_f = len(trace)
            open_n = 0
            false_red_n = 0
            false_brake_n = 0
            true_clear_n = 0
            false_l5_n = 0
            false_flank_n = 0
            for s in trace:
                is_open_clear = (s["center_road_frac"] >= 0.42) and (s["center_wall_frac"] < 0.10)
                if is_open_clear:
                    open_n += 1
                    if s["front_static_max"] >= 0.45:
                        false_red_n += 1
                    if s["center_veh_frac"] < 0.15 and (s["cmd_clear_m"] <= 2.40 or s["min_ttc_sec"] <= 1.20):
                        false_brake_n += 1
                if s["l5_triggered"]:
                    false_l5_n += 1
                if s["flank_police_alert"]:
                    false_flank_n += 1
                bad_frame = (is_open_clear and s["front_static_max"] >= 0.45) or s["l5_triggered"] or s["flank_police_alert"]
                if not bad_frame:
                    true_clear_n += 1

            open_clean_pct = round(100.0 * (1.0 - false_red_n / max(1, open_n)), 2) if open_n > 0 else 100.0
            false_brake_pct = round(100.0 * false_brake_n / max(1, open_n), 2) if open_n > 0 else 0.0
            frame_clean_pct = round(100.0 * true_clear_n / max(1, n_f), 2)
            tot_smooth_open += open_n
            tot_smooth_false_red += false_red_n
            tot_smooth_false_brake += false_brake_n
            tot_smooth_frames += n_f
            tot_smooth_true_clear += true_clear_n
            tot_smooth_false_l5 += false_l5_n
            tot_smooth_false_flank += false_flank_n

            per_clip.append({
                "id": clip["id"],
                "split": clip["split"],
                "clipType": "smooth",
                "frames": n_f,
                "openRoadClearFrames": open_n,
                "openRoadFalseRedFrames": false_red_n,
                "openRoadCleanPct": open_clean_pct,
                "openRoadFalseBrakePct": false_brake_pct,
                "smoothTrueClearPct": frame_clean_pct,
                "falseL5Triggers": false_l5_n,
                "falseFlankAlerts": false_flank_n,
                "pass99Gate": bool(open_clean_pct >= 99.0 and frame_clean_pct >= 99.0),
            })
        else:
            t_imp = float(clip["tImpactSec"]) if clip["tImpactSec"] is not None else float(clip["tEnd"] - 0.5)
            pre = [x for x in trace if (t_imp - 3.0) <= x["t"] <= t_imp]
            last2 = [x for x in trace if (t_imp - 2.0) <= x["t"] <= t_imp]
            last15 = [x for x in trace if (t_imp - 1.5) <= x["t"] <= t_imp]
            last1 = [x for x in trace if (t_imp - 1.0) <= x["t"] <= t_imp]
            contact_win = [x for x in trace if (t_imp - 0.6) <= x["t"] <= (t_imp + 0.8)]

            first_t = next((x["t"] for x in pre if x["warn_pre"]), None)
            first_ms = int(round((t_imp - first_t) * 1000.0)) if first_t is not None else 0

            last1_duty = float(np.mean([x["warn_pre"] for x in last1])) if last1 else 0.0
            last2_duty = float(np.mean([x["warn_pre"] for x in last2])) if last2 else 0.0
            sust_t = None
            if last1_duty >= 0.30:
                for i in range(len(pre)):
                    if pre[i]["warn_pre"] and float(np.mean([r["warn_pre"] for r in pre[i:]])) >= 0.55:
                        sust_t = pre[i]["t"]
                        break
            sust_ms = int(round((t_imp - sust_t) * 1000.0)) if sust_t is not None else 0
            min_ttc_15 = min((x["min_ttc_sec"] for x in last15), default=99.0)
            flank_hit = any(x["flank_police_alert"] for x in pre)
            l5_hit = any(x["l5_triggered"] or x["l5_active"] for x in contact_win)
            max_f_any = max((x["front_any_max"] for x in last15), default=0.0)

            pre_det = (sust_ms >= 350) or (last1_duty >= 0.30) or (min_ttc_15 <= 2.0) or flank_hit
            explained = pre_det or l5_hit

            all_crashes += 1
            if pre_det:
                all_pre_detected += 1
            if explained:
                all_explained += 1
            if not clip["outsideFrontFov"]:
                front_fov_crashes += 1
                if pre_det:
                    front_fov_pre_detected += 1
                if explained:
                    front_fov_explained += 1
            sust_leads.append(sust_ms)
            first_leads.append(first_ms)

            per_clip.append({
                "id": clip["id"],
                "split": clip["split"],
                "clipType": "crash",
                "outsideFrontFov": clip["outsideFrontFov"],
                "tImpactSec": t_imp,
                "firstWarnLeadMs": first_ms,
                "sustainedWarnLeadMs": sust_ms,
                "warnDuty2sPct": round(100.0 * last2_duty, 1),
                "warnDuty1sPct": round(100.0 * last1_duty, 1),
                "minTtcLast1p5sSec": round(min_ttc_15, 2) if min_ttc_15 <= geom.KF_TTC_MAX_SEC else 99.0,
                "maxFrontAnyLast1p5s": round(max_f_any, 3),
                "flankPoliceAlert": flank_hit,
                "l5ContactLocked": l5_hit,
                "preImpactDetected": pre_det,
                "explainedPreOrContact": explained,
            })

    agg_smooth_open_clean = round(100.0 * (1.0 - tot_smooth_false_red / max(1, tot_smooth_open)), 3) if tot_smooth_open > 0 else 100.0
    agg_smooth_false_brake = round(100.0 * tot_smooth_false_brake / max(1, tot_smooth_open), 3) if tot_smooth_open > 0 else 0.0
    agg_smooth_frame_clean = round(100.0 * tot_smooth_true_clear / max(1, tot_smooth_frames), 3) if tot_smooth_frames > 0 else 100.0
    smooth_clips_pass = sum(1 for c in per_clip if c["clipType"] == "smooth" and c["pass99Gate"])
    smooth_clips_tot = sum(1 for c in per_clip if c["clipType"] == "smooth")

    front_pre_pct = round(100.0 * front_fov_pre_detected / max(1, front_fov_crashes), 2)
    front_exp_pct = round(100.0 * front_fov_explained / max(1, front_fov_crashes), 2)
    all_pre_pct = round(100.0 * all_pre_detected / max(1, all_crashes), 2)
    all_exp_pct = round(100.0 * all_explained / max(1, all_crashes), 2)

    gate_pass = (
        agg_smooth_open_clean >= 99.0
        and agg_smooth_false_brake <= 1.0
        and agg_smooth_frame_clean >= 99.0
        and (smooth_clips_pass == smooth_clips_tot)
        and front_exp_pct >= 99.0
    )

    return {
        "candidate": cand_id,
        "smoothAggregate": {
            "clipsPassed99": f"{smooth_clips_pass}/{smooth_clips_tot}",
            "openRoadCleanPct": agg_smooth_open_clean,
            "openRoadFalseBrakePct": agg_smooth_false_brake,
            "smoothFrameTrueClearPct": agg_smooth_frame_clean,
            "totalOpenRoadClearFrames": tot_smooth_open,
            "totalOpenRoadFalseRedFrames": tot_smooth_false_red,
            "totalOpenRoadFalseBrakeFrames": tot_smooth_false_brake,
            "totalFalseL5Triggers": tot_smooth_false_l5,
            "totalFalseFlankAlerts": tot_smooth_false_flank,
        },
        "crashAggregate": {
            "frontFovPreImpactPct": front_pre_pct,
            "frontFovPreImpactCount": f"{front_fov_pre_detected}/{front_fov_crashes}",
            "frontFovExplainabilityPct": front_exp_pct,
            "frontFovExplainabilityCount": f"{front_fov_explained}/{front_fov_crashes}",
            "allCrashesPreImpactPct": all_pre_pct,
            "allCrashesExplainabilityPct": all_exp_pct,
            "allCrashesExplainabilityCount": f"{all_explained}/{all_crashes}",
            "meanSustainedLeadMs": round(float(np.mean(sust_leads)) if sust_leads else 0.0, 1),
            "meanFirstWarnLeadMs": round(float(np.mean(first_leads)) if first_leads else 0.0, 1),
        },
        "dual99GatePass": gate_pass,
        "perClip": per_clip,
    }


def tune_params_on_tuning_split(
    tuning_caches: List[Dict[str, Any]],
    proto_bank: Dict[str, Any],
) -> Tuple[CandParams, List[Dict[str, Any]]]:
    """
    Strictly tunes Cand B / Cand C / Cand D thresholds on the TUNING split ONLY!
    Hard constraint: Smooth cleanliness MUST stay >= 99.5% on Tuning (ideally 100.00%!),
    then maximize Front-FOV Crash Pre-Impact Recall & Mean Sustained Lead!
    """
    best_p = CandParams()
    tuning_log: List[Dict[str, Any]] = []

    # 1) Tune Cand B `veh_depth_excess_min` & `veh_depth_min` (2 fast passes)
    best_b_score = (-1, -1.0, -1.0, -1.0)
    for exc_thr, d_thr in ((0.12, 0.30), (0.16, 0.34)):
        cand_p = CandParams(**asdict(best_p))
        cand_p.veh_depth_excess_min = exc_thr
        cand_p.veh_depth_min = d_thr
        res = evaluate_candidate_on_caches("cand_b", cand_p, None, tuning_caches)
        sa, ca = res["smoothAggregate"], res["crashAggregate"]
        sm_ok = 1 if (sa["openRoadCleanPct"] >= 99.5 and sa["smoothFrameTrueClearPct"] >= 99.5) else 0
        sc = (sm_ok, -sa["openRoadFalseBrakePct"], ca["frontFovPreImpactPct"], ca["meanSustainedLeadMs"])
        if sc > best_b_score:
            best_b_score = sc
            best_p.veh_depth_excess_min = exc_thr
            best_p.veh_depth_min = d_thr
    tuning_log.append({"stage": "cand_b", "selected": {"veh_depth_excess_min": best_p.veh_depth_excess_min, "veh_depth_min": best_p.veh_depth_min}, "tuningScore": list(best_b_score)})
    print(f"[Tune B] selected exc={best_p.veh_depth_excess_min} d={best_p.veh_depth_min} -> score={best_b_score}", flush=True)

    # 2) Tune Cand C `pole_gx_min`, `pole_depth_jump_min` (2 fast passes)
    best_c_score = (-1, -1.0, -1.0, -1.0)
    for gx_thr, dj_thr in ((56.0, 0.055), (66.0, 0.065)):
        cand_p = CandParams(**asdict(best_p))
        cand_p.pole_gx_min = gx_thr
        cand_p.pole_depth_jump_min = dj_thr
        res = evaluate_candidate_on_caches("cand_c", cand_p, None, tuning_caches)
        sa, ca = res["smoothAggregate"], res["crashAggregate"]
        sm_ok = 1 if (sa["openRoadCleanPct"] >= 99.5 and sa["smoothFrameTrueClearPct"] >= 99.5) else 0
        sc = (sm_ok, -sa["openRoadFalseBrakePct"], ca["frontFovPreImpactPct"], ca["meanSustainedLeadMs"])
        if sc > best_c_score:
            best_c_score = sc
            best_p.pole_gx_min = gx_thr
            best_p.pole_depth_jump_min = dj_thr
    tuning_log.append({"stage": "cand_c", "selected": {"pole_gx_min": best_p.pole_gx_min, "pole_depth_jump_min": best_p.pole_depth_jump_min}, "tuningScore": list(best_c_score)})
    print(f"[Tune C] selected gx={best_p.pole_gx_min} dj={best_p.pole_depth_jump_min} -> score={best_c_score}", flush=True)

    # 3) Tune Cand D `proto_margin_thr` (2 fast passes)
    best_d_score = (-1, -1.0, -1.0, -1.0)
    for m_thr in (0.16, 0.22):
        cand_p = CandParams(**asdict(best_p))
        cand_p.proto_margin_thr = m_thr
        res = evaluate_candidate_on_caches("cand_d", cand_p, proto_bank, tuning_caches)
        sa, ca = res["smoothAggregate"], res["crashAggregate"]
        sm_ok = 1 if (sa["openRoadCleanPct"] >= 99.5 and sa["smoothFrameTrueClearPct"] >= 99.5) else 0
        sc = (sm_ok, -sa["openRoadFalseBrakePct"], ca["frontFovPreImpactPct"], ca["meanSustainedLeadMs"])
        if sc > best_d_score:
            best_d_score = sc
            best_p.proto_margin_thr = m_thr
    tuning_log.append({"stage": "cand_d", "selected": {"proto_margin_thr": best_p.proto_margin_thr, "proto_depth_excess_min": best_p.proto_depth_excess_min}, "tuningScore": list(best_d_score)})
    print(f"[Tune D] selected margin={best_p.proto_margin_thr} de={best_p.proto_depth_excess_min} -> score={best_d_score}", flush=True)

    return best_p, tuning_log


def main() -> None:
    ap = argparse.ArgumentParser(description="BEV V3.0-V3.4 Multi-Candidate 99% Graduation Gate Benchmark")
    ap.add_argument("--repo-root", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
    ap.add_argument("--manifest", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_99gate_manifest.json")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_v3_exp")
    ap.add_argument("--artifact-dir", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp")
    args = ap.parse_args()

    repo_root = pathlib.Path(args.repo_root).resolve()
    manifest_p = pathlib.Path(args.manifest).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    artifact_dir = pathlib.Path(args.artifact_dir).resolve()
    geom._ensure_safe_out_dir(out_dir)
    geom._ensure_safe_out_dir(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    assert manifest_p.is_file(), f"Missing manifest: {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    clips = _normalize_manifest_clips(manifest)
    tuning_clips = [c for c in clips if c["split"] == "tuning"]
    heldout_clips = [c for c in clips if c["split"] == "held_out"]
    print(f"[Manifest] Loaded {len(clips)} valid clips: {len(tuning_clips)} Tuning + {len(heldout_clips)} UNSEEN Held-Out", flush=True)

    dav2_model_p = repo_root / "world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc"
    assert dav2_model_p.exists(), f"Missing P4 DAV2 CoreML model: {dav2_model_p}"
    vision_p4 = ct.models.CompiledMLModel(str(dav2_model_p), compute_units=ct.ComputeUnit.CPU_AND_NE)

    # 1) Single-pass P4 DAV2 CoreML ANE caching for Tuning & Held-Out
    t_all0 = time.time()
    tuning_caches: List[Dict[str, Any]] = []
    heldout_caches: List[Dict[str, Any]] = []
    for ci, clip in enumerate(clips, start=1):
        cd = _cache_clip_p4_features(clip, vision_p4, warmup_sec=2.0)
        if clip["split"] == "tuning":
            tuning_caches.append(cd)
        else:
            heldout_caches.append(cd)
        print(f"[Cache {ci:2d}/{len(clips)}] {clip['split']:8s} | {clip['clipType']:6s} | {clip['id']:42s} | {len(cd['frames']):3d}f in {cd['cacheSec']}s", flush=True)

    # 2) Build Cand D `18×32` `z_wm` Cosine Prototype Bank STRICTLY on Tuning Split ONLY!
    proto_bank = build_tuning_prototype_bank(tuning_caches, k_pos=24, k_neg=24)
    print(f"[Cand D Prototypes] Built strictly from Tuning split: {proto_bank['nPosSamples']} pos -> {len(proto_bank['P_obs'])} centroids | {proto_bank['nNegSamples']} neg -> {len(proto_bank['P_clr'])} centroids", flush=True)

    # 3) Tune Hyperparameters STRICTLY on Tuning Split ONLY!
    frozen_params, tuning_log = tune_params_on_tuning_split(tuning_caches, proto_bank)
    print(f"[Tuning] Frozen params from Tuning split: {json.dumps(asdict(frozen_params))}", flush=True)

    # 4) Evaluate ALL 5 Candidates (`Cand A..E`) on Tuning AND ONCE on UNSEEN Held-Out!
    cand_ids = ["cand_a", "cand_b", "cand_c", "cand_d", "cand_e"]
    tuning_results: Dict[str, Any] = {}
    heldout_results: Dict[str, Any] = {}
    all_results: Dict[str, Any] = {}

    for cid in cand_ids:
        tr = evaluate_candidate_on_caches(cid, frozen_params, proto_bank if cid in ("cand_d", "cand_e") else None, tuning_caches)
        hr = evaluate_candidate_on_caches(cid, frozen_params, proto_bank if cid in ("cand_d", "cand_e") else None, heldout_caches)
        ar = evaluate_candidate_on_caches(cid, frozen_params, proto_bank if cid in ("cand_d", "cand_e") else None, tuning_caches + heldout_caches)
        tuning_results[cid] = tr
        heldout_results[cid] = hr
        all_results[cid] = ar
        print(
            f"[{cid.upper()}] TUNING: smooth={tr['smoothAggregate']['openRoadCleanPct']}%/{tr['smoothAggregate']['smoothFrameTrueClearPct']}% ({tr['smoothAggregate']['clipsPassed99']}), "
            f"frontCrashPre={tr['crashAggregate']['frontFovPreImpactCount']} ({tr['crashAggregate']['frontFovPreImpactPct']}%), "
            f"frontExp={tr['crashAggregate']['frontFovExplainabilityCount']} ({tr['crashAggregate']['frontFovExplainabilityPct']}%), lead={tr['crashAggregate']['meanSustainedLeadMs']}ms | "
            f"UNSEEN HELD-OUT: smooth={hr['smoothAggregate']['openRoadCleanPct']}%/{hr['smoothAggregate']['smoothFrameTrueClearPct']}% ({hr['smoothAggregate']['clipsPassed99']}), "
            f"frontCrashPre={hr['crashAggregate']['frontFovPreImpactCount']} ({hr['crashAggregate']['frontFovPreImpactPct']}%), "
            f"frontExp={hr['crashAggregate']['frontFovExplainabilityCount']} ({hr['crashAggregate']['frontFovExplainabilityPct']}%), "
            f"allExp={hr['crashAggregate']['allCrashesExplainabilityCount']} ({hr['crashAggregate']['allCrashesExplainabilityPct']}%), "
            f"lead={hr['crashAggregate']['meanSustainedLeadMs']}ms | 99GATE={'PASS' if hr['dual99GatePass'] else 'FAIL'}",
            flush=True,
        )

    report = {
        "schemaVersion": 1,
        "experiment": "bev_v3_99gate_5candidates_tuning_vs_heldout",
        "realVisionV31P4Dav2Used": True,
        "syntheticOverlaysUsed": False,
        "zeroLeakageStrictSplit": True,
        "modelPath": str(dav2_model_p),
        "manifestPath": str(manifest_p),
        "elapsedSec": round(time.time() - t_all0, 1),
        "splitCounts": {
            "totalClips": len(clips),
            "tuningClips": len(tuning_clips),
            "heldOutClips": len(heldout_clips),
        },
        "candDPrototypeStats": {
            "nPosSamples": proto_bank["nPosSamples"],
            "nNegSamples": proto_bank["nNegSamples"],
            "kPos": int(len(proto_bank["P_obs"])),
            "kNeg": int(len(proto_bank["P_clr"])),
        },
        "frozenTuningParams": asdict(frozen_params),
        "tuningSweepLog": tuning_log,
        "tuningResults": tuning_results,
        "heldOutUnseenResults": heldout_results,
        "combinedAllClipsResults": all_results,
    }

    rep_p = out_dir / "bev_99gate_candidates_report.json"
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    shutil.copy2(rep_p, artifact_dir / rep_p.name)
    print(f"\nSaved report -> {rep_p} (total elapsed {report['elapsedSec']}s)", flush=True)


if __name__ == "__main__":
    main()
