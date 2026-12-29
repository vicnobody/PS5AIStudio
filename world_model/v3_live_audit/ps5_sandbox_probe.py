#!/usr/bin/env python3
"""
ps5_sandbox_probe.py — Controllable PS5 Sandbox 3D BEV Physics Lab (Read-Only Slot 6)
======================================================================================
Implements Vic's direct PS5 controllable physics lab (`#2194` & `#2195`) at read-only
AI Save Slot 6 (NEVER saves, ONLY Slots 2..6 allowed):

Modes:
  1. `--live-360`:
     Standing `360°` pure-camera spin (`rx=+0.72`) on live deployed `BEV V3.6`, scoring
     directly from live `/api/v3/bev25cm` (`112x64`, `cumulativeYawDeg`, `rearStaticCells`,
     `bevGpuMs`) -> `live_v36_360_audit_sheet.png` + `live_v36_360_audit_metrics.json`.
  2. `--walk-scale-probe`:
     Physical distance-scale & translation-warp probe (`on_foot` straight walk `ly=-0.65`
     up to `5.0s` with early optical-stall contact stop, followed by `180°` turn + walk-away
     rear-memory check) -> `walk_probe_audit_sheet.png` + `walk_probe_metrics.json`.
  3. `--lot-loop`:
     Complete repeatable Parking-Lot Multi-View Calibration Walk (`#2195`):
       - Phase 1 (~12s): Standing `360°` spin at Slot 6 spawn -> `live_v36_360_audit_sheet.png`.
       - Phase 2 (~22s): Closed-loop square walk across open parking lot past white painted
         parking lines, parked cars, and thin light/utility poles -> pure-physics diagnostics:
           (a) Parking-Line Ground Rectification (parallelism / trapezoid convergence + pitch sweep)
           (b) Walking Translation Odometry Drift & World-Anchor Stability + Loop Closure
           (c) Thin Utility Pole & Parked Car Recall / Dynamic-Smear Audit
         -> `lot_loop_audit_sheet.png` + `lot_loop_metrics.json`.
  4. `--analyze <dir> [--kind walk|lot]`:
     Re-run all offline physics diagnostics & render audit sheets on any saved probe fixture.
  5. `--self-test`:
     100% offline synthetic verification (ZERO PS5 calls!) exercising pinhole ground IPM,
     parking-line rectification & pitch sweep, walking scale/drift/rear-memory, pole+car recall,
     and full `1600x1200` audit sheet rendering for BOTH `walk` and `lot` modes.

Strict Isolation:
  - NEVER edits Swift sources, `config/fsm/`, or `v40_sprint_dataset/`.
  - NEVER saves to PS5 slots; ONLY read-only load of Slots 2..6 allowed.
  - Always calls `/api/control/release` in `try...finally` and cleans temp `clips_native/` dirs.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import capture_and_verify_spawn_360 as s360  # noqa: E402

ALLOWED_SLOTS = s360.ALLOWED_SLOTS
DEFAULT_OUT_ROOT = pathlib.Path(
    "/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp"
)
OUT_W = 1600
OUT_H = 1200

# Exact `BEV V3.6` pinhole camera constants (`V3MetalBEVOccupancySensor.swift:612-617, 1261-1269`)
BEV_HFOV_DEG = 68.0
BEV_VHOR_NOM_FRAC = 0.41
BEV_CAM_HEIGHT_M = 2.15
BEV_CAM_BEHIND_EGO_M = 4.50
# Empirical Slot 6 on-foot camera yaw rate at `rx=+0.72` (`360°` in `9.884s` = `36.42 deg/s`)
EMPIRICAL_YAW_DEG_PER_SEC_RX072 = 36.42
# DualSense `/api/control`: `ly < 0` is STICK UP = WALK FORWARD (`WebControllerAPI.swift:554`)
DEFAULT_WALK_LY_FWD = -0.65
DEFAULT_SPIN_RX = 0.72


def _safe_float(v: Any, default: float = 0.0) -> float:
    return s360._safe_float(v, default)


def _load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _read_video_frame_at(video_path: pathlib.Path, t_sec: float) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fi = max(0, min(max(0, total - 1), int(round(t_sec * fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, bgr = cap.read()
    cap.release()
    return bgr if ok else None


def _sample_video_frames(
    video_path: pathlib.Path, t_start: float, t_end: float, max_frames: int = 10
) -> List[Tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total / max(fps, 1.0)
    ts0 = max(0.0, min(dur, t_start))
    ts1 = max(ts0 + 0.05, min(dur, t_end))
    n = max(1, min(max_frames, int(round((ts1 - ts0) * 2.0)) + 1))
    targets = np.linspace(ts0, ts1, n)
    out: List[Tuple[float, np.ndarray]] = []
    for tq in targets:
        fi = max(0, min(max(0, total - 1), int(round(float(tq) * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if ok:
            out.append((round(float(tq), 3), bgr))
    cap.release()
    return out


# ---------------------------------------------------------------------------
# 1. Exact `BEV V3.6` Ground IPM & Parking-Line Ground Rectification Diagnostic
# ---------------------------------------------------------------------------
def project_image_to_bev_ground(
    img: np.ndarray,
    v_hor_frac: float = BEV_VHOR_NOM_FRAC,
    hfov_deg: float = BEV_HFOV_DEG,
    cam_h: float = BEV_CAM_HEIGHT_M,
    cam_behind: float = BEV_CAM_BEHIND_EGO_M,
    fwd_min: float = 0.0,
    fwd_max: float = 18.0,
    lat_half: float = 9.0,
    res_m: float = 0.08,
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Inverse-map a 720p RGB (or single-channel mask) onto a metric `z = 0` ground plane
    using the EXACT `BEV V3.6` pinhole camera equations (`V3MetalBEVOccupancySensor.swift:1261-1269`):
      `z_cam = fwd + cam_behind`
      `v = v_hor + fy * (cam_h / z_cam)`
      `u = cx + fx * (lat / z_cam)`
    """
    ih, iw = img.shape[:2]
    fx = (iw * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    fy = fx
    cx = (iw - 1.0) * 0.5
    v_hor = v_hor_frac * ih

    gh = int(round((fwd_max - fwd_min) / res_m))
    gw = int(round((2.0 * lat_half) / res_m))
    fwd_grid = (fwd_max - (np.arange(gh, dtype=np.float32) + 0.5) * res_m)[:, None]
    lat_grid = (-lat_half + (np.arange(gw, dtype=np.float32) + 0.5) * res_m)[None, :]

    z_cam = fwd_grid + float(cam_behind)
    valid = z_cam > 0.4
    z_safe = np.where(valid, z_cam, 1.0)
    map_u = (cx + fx * (lat_grid / z_safe)).astype(np.float32)
    map_v = np.broadcast_to((v_hor + fy * (float(cam_h) / z_safe)).astype(np.float32), map_u.shape).copy()
    # Mark out-of-image pixels invalid
    oob = (~valid) | (map_u < 0) | (map_u >= iw - 1) | (map_v < v_hor + 3.0) | (map_v >= ih - 1)
    map_u[oob] = -10.0
    map_v[oob] = -10.0

    border = (16, 20, 26) if img.ndim == 3 else 0
    return cv2.remap(img, map_u, map_v, interpolation=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _extract_painted_parking_lines_mask(bgr: np.ndarray, v_hor_frac: float = BEV_VHOR_NOM_FRAC) -> np.ndarray:
    """Isolate bright white/yellow painted stall stripes on dark asphalt, masking player & minimap."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1].astype(np.float32)
    v_ch = hsv[:, :, 2].astype(np.float32)

    # Local high-pass contrast over asphalt so sun/glare gradients do not trigger false lines
    k_bg = max(15, int(round(w * 0.03)) | 1)
    v_blur = cv2.GaussianBlur(v_ch, (k_bg, k_bg), 0)
    local_boost = v_ch - v_blur

    # White painted stripe: bright, low saturation, clearly brighter than adjacent dark asphalt
    white_line = (v_ch >= 145.0) & (s_ch <= 68.0) & (local_boost >= 16.0)
    # Yellow painted parking stripe (H in [15..38], high V & local contrast)
    h_ch = hsv[:, :, 0].astype(np.float32)
    yellow_line = (h_ch >= 14.0) & (h_ch <= 38.0) & (s_ch >= 65.0) & (v_ch >= 140.0) & (local_boost >= 16.0)

    mask = (white_line | yellow_line).astype(np.uint8) * 255
    # Strict ROI: strictly below horizon, excluding bottom-left minimap & center player body!
    y_top = int(round(h * min(0.85, v_hor_frac + 0.08)))
    mask[:y_top, :] = 0
    mask[int(h * 0.94) :, :] = 0
    mask[int(h * 0.67) :, : int(w * 0.28)] = 0                 # Minimap
    mask[int(h * 0.44) :, int(w * 0.37) : int(w * 0.63)] = 0   # On-foot character body

    # Clean tiny noise specks while keeping crisp painted line geometry
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mask


def _score_rectified_line_parallelism(
    rect_mask: np.ndarray, res_m: float = 0.08
) -> Tuple[float, float, int, List[Tuple[int, int, int, int, float]]]:
    """
    Fit line segments on the rectified `z=0` ground plane and measure angular convergence
    among parallel stall-line families (modulo `90°` so perpendicular bay headers & side lines agree).
    Returns `(trapezoid_conv_deg, dominant_angle_deg, n_segments, segments_list)`.
    """
    edges = cv2.Canny(rect_mask, 50, 150)
    min_len_px = max(12, int(round(1.4 / res_m)))
    max_gap_px = max(4, int(round(0.55 / res_m)))
    raw = cv2.HoughLinesP(edges, 1.0, math.pi / 180.0, threshold=20, minLineLength=min_len_px, maxLineGap=max_gap_px)
    if raw is None or len(raw) == 0:
        return 90.0, 0.0, 0, []

    segs: List[Tuple[int, int, int, int, float]] = []
    angs_mod90: List[float] = []
    weights: List[float] = []
    for row in raw.reshape(-1, 4):
        x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        ln = math.hypot(x2 - x1, y2 - y1)
        if ln < min_len_px:
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        segs.append((x1, y1, x2, y2, ang))
        angs_mod90.append(ang % 90.0)
        weights.append(ln)

    if len(segs) < 2:
        return (0.0 if len(segs) == 1 else 90.0), (angs_mod90[0] if angs_mod90 else 0.0), len(segs), segs

    # Circular mean modulo 90° (`4 * theta` on unit circle!)
    rad4 = np.deg2rad(np.asarray(angs_mod90, dtype=np.float64) * 4.0)
    w_arr = np.asarray(weights, dtype=np.float64)
    c4 = float(np.sum(w_arr * np.cos(rad4)))
    s4 = float(np.sum(w_arr * np.sin(rad4)))
    dom_mod90 = (math.degrees(math.atan2(s4, c4)) / 4.0) % 90.0

    # Measure length-weighted median angular deviation from dominant orthogonal grid (inlier lines <= 22°)
    diffs: List[float] = []
    for a in angs_mod90:
        d = abs(((a - dom_mod90 + 45.0) % 90.0) - 45.0)
        diffs.append(d)
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    inliers = diffs_arr <= 22.0
    if int(inliers.sum()) >= 2:
        in_d = diffs_arr[inliers]
        in_w = w_arr[inliers]
        # Weighted 75th-percentile angular spread (trapezoid convergence proxy; 2*median catches symmetric convergence!)
        order = np.argsort(in_d)
        cdf = np.cumsum(in_w[order]) / max(float(in_w.sum()), 1e-6)
        p75 = float(in_d[order[int(np.searchsorted(cdf, 0.75))]])
        conv_deg = round(2.0 * p75, 2)
    else:
        conv_deg = round(float(np.median(diffs_arr)) * 2.0, 2)

    return conv_deg, round(dom_mod90, 2), len(segs), segs


def measure_parking_line_rectification(
    sampled_frames: List[Tuple[float, np.ndarray]],
    v_hor_frac: float = BEV_VHOR_NOM_FRAC,
    hfov_deg: float = BEV_HFOV_DEG,
) -> Dict[str, Any]:
    """
    Project painted parking lines onto `z=0` ground plane with `BEV V3.6` intrinsics,
    measure trapezoid convergence, AND sweep `v_hor_frac` (`[0.33..0.49]`) to diagnose
    exact camera pitch/horizon calibration error!
    """
    best_vis_bgr: Optional[np.ndarray] = None
    best_vis_segs: List[Tuple[int, int, int, int, float]] = []
    best_vis_n = -1
    best_vis_t = 0.0

    per_frame_conv: List[float] = []
    per_frame_segs: List[int] = []
    valid_masks: List[np.ndarray] = []

    for t_s, bgr in sampled_frames:
        lmask = _extract_painted_parking_lines_mask(bgr, v_hor_frac=v_hor_frac)
        rect_m = project_image_to_bev_ground(lmask, v_hor_frac=v_hor_frac, hfov_deg=hfov_deg, interp=cv2.INTER_NEAREST)
        conv_deg, _dom, n_seg, segs = _score_rectified_line_parallelism(rect_m)
        per_frame_segs.append(n_seg)
        if n_seg >= 2:
            per_frame_conv.append(conv_deg)
            valid_masks.append(lmask)
        if n_seg > best_vis_n:
            best_vis_n = n_seg
            best_vis_t = t_s
            best_vis_bgr = project_image_to_bev_ground(bgr, v_hor_frac=v_hor_frac, hfov_deg=hfov_deg)
            best_vis_segs = segs

    nom_conv = round(float(np.median(per_frame_conv)), 2) if per_frame_conv else None

    # Pitch / horizon diagnostic sweep (`v_hor_frac in [0.33..0.49]`) on frames with strong painted lines
    sweep_results: List[Dict[str, Any]] = []
    best_vhor = v_hor_frac
    best_sweep_conv = nom_conv if nom_conv is not None else 90.0
    if valid_masks:
        fy_norm = 0.5 / math.tan(math.radians(hfov_deg * 0.5)) * (16.0 / 9.0)
        for vh in np.linspace(0.33, 0.49, 9):
            c_list: List[float] = []
            for lm in valid_masks[:5]:
                rm = project_image_to_bev_ground(lm, v_hor_frac=float(vh), hfov_deg=hfov_deg, interp=cv2.INTER_NEAREST)
                c_val, _, ns, _ = _score_rectified_line_parallelism(rm)
                if ns >= 2:
                    c_list.append(c_val)
            if c_list:
                med_c = round(float(np.median(c_list)), 2)
                dp_deg = round(math.degrees(math.atan((float(vh) - v_hor_frac) / fy_norm)), 2)
                sweep_results.append({"vHorFrac": round(float(vh), 3), "deltaPitchDeg": dp_deg, "convDeg": med_c})
                if med_c < best_sweep_conv - 0.15:
                    best_sweep_conv = med_c
                    best_vhor = float(vh)

    fy_norm = 0.5 / math.tan(math.radians(hfov_deg * 0.5)) * (16.0 / 9.0)
    implied_pitch_err_deg = round(math.degrees(math.atan((best_vhor - v_hor_frac) / fy_norm)), 2)
    status = "NO_LINES_DETECTED"
    if nom_conv is not None:
        if nom_conv <= 4.5:
            status = "PARALLEL_OK"
        elif nom_conv <= 10.0:
            status = "MILD_TRAPEZOID"
        else:
            status = "STRONG_TRAPEZOID_PITCH_ERR"

    # Annotate best rectified bird's-eye RGB visualization
    vis_img = best_vis_bgr.copy() if best_vis_bgr is not None else np.full((225, 225, 3), (20, 24, 30), dtype=np.uint8)
    for x1, y1, x2, y2, _ in best_vis_segs[:40]:
        cv2.line(vis_img, (x1, y1), (x2, y2), (255, 235, 60), 2, cv2.LINE_AA)

    return {
        "status": status,
        "nominalVHorFrac": round(v_hor_frac, 3),
        "nominalHfovDeg": round(hfov_deg, 1),
        "framesAnalyzed": len(sampled_frames),
        "framesWithLines": len(per_frame_conv),
        "totalSegmentsDetected": int(sum(per_frame_segs)),
        "trapezoidConvergenceDeg": nom_conv,
        "bestSweepVHorFrac": round(best_vhor, 3),
        "bestSweepConvDeg": round(best_sweep_conv, 2) if per_frame_conv else None,
        "impliedPitchErrDeg": implied_pitch_err_deg if per_frame_conv else None,
        "bestSampleTimeSec": round(best_vis_t, 2),
        "sweep": sweep_results,
        "_visRectImg": vis_img,
    }


# ---------------------------------------------------------------------------
# 2. Walking Distance Scale, Translation Drift & Rear-Memory Consistency
# ---------------------------------------------------------------------------
def _front_corridor_obstacle_dist_m(dec: Dict[str, Any], lat_half_m: float = 1.0) -> Tuple[Optional[float], Optional[float]]:
    """Return `(closest_static_fwd_m, closest_any_occ_fwd_m)` in `[0.25..28.0m]` ahead of ego."""
    g = dec["grid"]
    st = s360._grid_static_mask(g, dec["par_mask"])
    dyn = (g >= 100) & (g <= 149)
    occ = st | dyn
    row_fwd = dec["row_fwd"]
    col_lat = dec["col_lat"]
    in_cor = (row_fwd[:, None] >= 0.25) & (row_fwd[:, None] <= 28.0) & (np.abs(col_lat[None, :]) <= lat_half_m)

    st_f = np.broadcast_to(row_fwd[:, None], g.shape)[st & in_cor]
    occ_f = np.broadcast_to(row_fwd[:, None], g.shape)[occ & in_cor]
    d_st = float(np.min(st_f)) if st_f.size > 0 else None
    d_occ = float(np.min(occ_f)) if occ_f.size > 0 else None
    return d_st, d_occ


def _estimate_grid_shift_cells(
    mask_a: np.ndarray, mask_b: np.ndarray, max_shift_fwd: int = 16, max_shift_lat: int = 8
) -> Tuple[int, int, float]:
    """
    Find integer shift `(dfwd_cells, dlat_cells)` such that shifting `mask_a` backward by `dfwd_cells`
    (i.e. rows `+dfwd_cells` in image coords, since moving forward makes world obstacles move DOWN!)
    and right by `dlat_cells` maximizes IoU with `mask_b`.
    """
    h, w = mask_a.shape
    a_u = mask_a.astype(np.uint8)
    b_u = mask_b.astype(np.uint8)
    # Dilate slightly (`3x3`) for robust quantization matching
    k3 = np.ones((3, 3), np.uint8)
    b_d = cv2.dilate(b_u, k3) > 0
    if int(a_u.sum()) < 8 or int(b_u.sum()) < 8:
        return 0, 0, 0.0

    best_score = -1.0
    best_df, best_dl = 0, 0
    for df in range(-4, max_shift_fwd + 1):
        # Shifting `mask_a` DOWN by `df` rows (`+df` in row index == obstacles moving closer by `df*0.25m`!)
        r_a0 = max(0, -df)
        r_a1 = min(h, h - df)
        r_b0 = max(0, df)
        r_b1 = min(h, h + df)
        if r_a1 <= r_a0 + 4:
            continue
        sub_a_r = a_u[r_a0:r_a1, :] > 0
        sub_b_r = b_d[r_b0:r_b1, :]
        sub_b_raw = b_u[r_b0:r_b1, :] > 0
        for dl in range(-max_shift_lat, max_shift_lat + 1):
            c_a0 = max(0, -dl)
            c_a1 = min(w, w - dl)
            c_b0 = max(0, dl)
            c_b1 = min(w, w + dl)
            sa = sub_a_r[:, c_a0:c_a1]
            sb = sub_b_r[:, c_b0:c_b1]
            sbr = sub_b_raw[:, c_b0:c_b1]
            inter = int((sa & sb).sum())
            union = int((sa | sbr).sum())
            sc = inter / float(max(1, union))
            if sc > best_score:
                best_score = sc
                best_df, best_dl = df, dl
    return best_df, best_dl, round(best_score, 4)


def measure_walk_translation_and_scale(
    decoded_grids: List[Dict[str, Any]],
    walk_windows: List[Tuple[float, float]],
    rear_check_window: Optional[Tuple[float, float]] = None,
    early_contact_stop: bool = False,
) -> Dict[str, Any]:
    """
    Quantify physical walking scale, distance decay to contact, world-frame landmark anchor
    stability (vs sliding/smearing with ego), dynamic misclassification on static cars/walls,
    and rear-memory consistency (`-12..0m`)!
    """
    if not decoded_grids:
        return {"ok": False, "error": "no_bev_grids"}

    # 1) Distance curve over primary walk leg (`walk_windows[0]`)
    w0_t0, w0_t1 = walk_windows[0] if walk_windows else (decoded_grids[0]["t"], decoded_grids[-1]["t"])
    leg0_grids = [d for d in decoded_grids if (w0_t0 - 0.35) <= d["t"] <= (w0_t1 + 0.35)]
    if len(leg0_grids) < 2:
        leg0_grids = decoded_grids

    dist_series: List[Dict[str, Any]] = []
    for d in leg0_grids:
        d_st, d_occ = _front_corridor_obstacle_dist_m(d, lat_half_m=1.0)
        cmd_c = d["snap"].get("cmdArcClearM")
        spd = _safe_float(d["snap"].get("egoSpeed", d.get("egoSpeed")), 0.0)
        dist_series.append({
            "t": round(d["t"], 3),
            "staticFrontM": round(d_st, 2) if d_st is not None else None,
            "occFrontM": round(d_occ, 2) if d_occ is not None else None,
            "cmdArcClearM": round(_safe_float(cmd_c), 2) if cmd_c is not None else None,
            "egoSpeed": round(spd, 3),
            "rearStaticCells": int(d["snap"].get("rearStaticCells") or 0),
        })

    valid_d = [x["occFrontM"] if x["occFrontM"] is not None else x["cmdArcClearM"] for x in dist_series]
    valid_d = [v for v in valid_d if v is not None]
    init_dist = valid_d[0] if valid_d else None
    contact_dist = valid_d[-1] if valid_d else None
    min_dist = min(valid_d) if valid_d else None
    walk_dur = max(0.0, w0_t1 - w0_t0)

    # Monotonic decrease fraction during walk leg 0
    dec_steps, tot_steps = 0, 0
    for i in range(1, len(valid_d)):
        tot_steps += 1
        if valid_d[i] <= valid_d[i - 1] + 0.25:
            dec_steps += 1
    mono_ratio = round(dec_steps / float(max(1, tot_steps)), 3)

    # Integrate BEV egoSpeed over ALL straight walk windows
    int_ego_dist_m = 0.0
    obs_landmark_shift_m = 0.0
    drift_cells_list: List[float] = []
    anchor_iou_list: List[float] = []
    dyn_misclass_list: List[float] = []
    open_fp_hits = 0
    open_fp_total = 0

    for wt0, wt1 in walk_windows:
        seg = [d for d in decoded_grids if wt0 <= d["t"] <= wt1]
        if len(seg) < 2:
            continue
        # Open-asphalt FP check in close immediate foreground when far from obstacle (`cmdArcClearM > 4.0m`)
        for d in seg:
            ug, up = s360._grid_to_uniform_canvas(d)
            cmd_c = _safe_float(d["snap"].get("cmdArcClearM"), 8.0)
            if cmd_c >= 4.0:
                uh, uw = ug.shape
                u_fwd = 32.0 - (np.arange(uh, dtype=np.float32) + 0.5) * 0.25
                u_lat = -12.0 + (np.arange(uw, dtype=np.float32) + 0.5) * 0.25
                apron = (u_fwd[:, None] >= 1.5) & (u_fwd[:, None] <= 3.5) & (np.abs(u_lat[None, :]) <= 0.75)
                sm = s360._grid_static_mask(ug, up)
                open_fp_total += int(apron.sum())
                open_fp_hits += int((sm & apron).sum())

        # Pair frames separated by `~0.8s` to test world-frame landmark anchoring!
        i = 0
        while i < len(seg) - 1:
            j = i + 1
            while j < len(seg) - 1 and (seg[j]["t"] - seg[i]["t"]) < 0.75:
                j += 1
            dt_ij = seg[j]["t"] - seg[i]["t"]
            if dt_ij >= 0.35:
                # Integrate BEV reported egoSpeed between `i` and `j`
                v_int = 0.0
                for k in range(i + 1, j + 1):
                    vk = _safe_float(seg[k]["snap"].get("egoSpeed"), 0.0)
                    v_int += max(0.0, vk) * max(0.0, seg[k]["t"] - seg[k - 1]["t"])
                int_ego_dist_m += v_int

                uga, upa = s360._grid_to_uniform_canvas(seg[i])
                ugb, upb = s360._grid_to_uniform_canvas(seg[j])
                ma = s360._grid_static_mask(uga, upa)
                mb = s360._grid_static_mask(ugb, upb)
                # Focus on persistent surround `[-8..+18m] x [+-11m]`
                uh, uw = ma.shape
                u_fwd = 32.0 - (np.arange(uh, dtype=np.float32) + 0.5) * 0.25
                roi = (u_fwd[:, None] >= -8.0) & (u_fwd[:, None] <= 18.0)
                df_c, dl_c, iou_best = _estimate_grid_shift_cells(ma & roi, mb & roi, max_shift_fwd=16, max_shift_lat=6)
                shift_obs_m = df_c * 0.25
                obs_landmark_shift_m += max(0.0, shift_obs_m)
                exp_shift_cells = v_int / 0.25
                # If egoSpeed is ~0 (on-foot speedometer often 0 in GTA!), compare against expected `1.55 m/s` walk!
                ref_cells = exp_shift_cells if exp_shift_cells >= 1.0 else (dt_ij * 1.55 / 0.25)
                drift_cells_list.append(abs(df_c - ref_cells) + abs(dl_c))
                if iou_best > 0:
                    anchor_iou_list.append(iou_best)

                # Dynamic misclassification on previously static cells shifted by `(df_c, dl_c)`
                if int((ma & roi).sum()) >= 10:
                    M_shift = np.float32([[1.0, 0.0, float(dl_c)], [0.0, 1.0, float(df_c)]])
                    ma_s = cv2.warpAffine((ma & roi).astype(np.uint8) * 255, M_shift, (uw, uh), flags=cv2.INTER_NEAREST) >= 128
                    dyn_b = (ugb >= 100) & (ugb <= 149)
                    dyn_misclass_list.append(100.0 * float((ma_s & dyn_b).sum()) / float(max(1, int(ma_s.sum()))))
            i = j

    # Rear memory consistency check (`-12..0m` rear static cells during/after walk-away!)
    rear_static_max = max((int(d["snap"].get("rearStaticCells") or 0) for d in decoded_grids), default=0)
    rear_static_after = 0
    if rear_check_window is not None:
        rt0, rt1 = rear_check_window
        r_grids = [d for d in decoded_grids if rt0 <= d["t"] <= rt1]
        if r_grids:
            rear_static_after = int(np.median([int(d["snap"].get("rearStaticCells") or 0) for d in r_grids]))
    else:
        rear_static_after = int(decoded_grids[-1]["snap"].get("rearStaticCells") or 0)

    bev_dist_delta = round(init_dist - contact_dist, 2) if (init_dist is not None and contact_dist is not None) else None
    exp_walk_dist_m = round(walk_dur * 1.55, 2)
    scale_note = "insufficient_front_obstacle"
    if init_dist is not None and contact_dist is not None:
        if early_contact_stop and contact_dist <= 0.75:
            scale_note = f"CONTACT_CALIBRATED (init={init_dist:.2f}m -> contact={contact_dist:.2f}m, delta={bev_dist_delta:+.2f}m)"
        elif early_contact_stop and contact_dist > 0.75:
            scale_note = f"CONTACT_OFFSET_BIAS (+{contact_dist:.2f}m residual at physical stop -> check camBehindEgoM/camHeightM!)"
        elif bev_dist_delta is not None and bev_dist_delta >= 0.5:
            ratio = bev_dist_delta / max(exp_walk_dist_m, 0.5)
            scale_note = f"SMOOTH_APPROACH (delta={bev_dist_delta:.2f}m vs ~{exp_walk_dist_m:.2f}m nominal walk, ratio={ratio:.2f}x)"
        else:
            scale_note = f"NO_CLOSURE_OR_STATIC_DRIFT (init={init_dist:.2f}m -> end={contact_dist:.2f}m)"

    return {
        "ok": True,
        "initialBevDistM": round(init_dist, 2) if init_dist is not None else None,
        "walkedTimeSec": round(walk_dur, 2),
        "earlyContactStop": bool(early_contact_stop),
        "contactBevDistM": round(contact_dist, 2) if contact_dist is not None else None,
        "minBevDistM": round(min_dist, 2) if min_dist is not None else None,
        "bevDistDeltaM": bev_dist_delta,
        "distMonotonicRatio": mono_ratio,
        "integratedEgoSpeedDistM": round(int_ego_dist_m, 2),
        "observedLandmarkShiftM": round(obs_landmark_shift_m, 2),
        "translationDriftCells": round(float(np.mean(drift_cells_list)), 2) if drift_cells_list else None,
        "worldAnchorIoU": round(float(np.mean(anchor_iou_list)), 3) if anchor_iou_list else None,
        "dynMisclassOnStaticPct": round(float(np.mean(dyn_misclass_list)), 1) if dyn_misclass_list else 0.0,
        "rearStaticCellsMax": rear_static_max,
        "rearStaticCellsAfterTurn": rear_static_after,
        "openAsphaltFpPct": round(100.0 * open_fp_hits / float(max(1, open_fp_total)), 2),
        "scaleErrNote": scale_note,
        "distSeries": dist_series,
    }


# ---------------------------------------------------------------------------
# 3. Thin Utility Pole & Parked Car Sharpness / Recall Audit (720p RGB vs BEV V3.6)
# ---------------------------------------------------------------------------
def _pixel_to_bev_ground_pt(
    u: float,
    v: float,
    iw: int,
    ih: int,
    v_hor_frac: float = BEV_VHOR_NOM_FRAC,
    hfov_deg: float = BEV_HFOV_DEG,
    cam_h: float = BEV_CAM_HEIGHT_M,
    cam_behind: float = BEV_CAM_BEHIND_EGO_M,
) -> Optional[Tuple[float, float]]:
    """Project a single 720p ground-contact pixel `(u, v)` to `(lat_m, fwd_m)` using exact BEV V3.6 math."""
    fx = (iw * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    fy = fx
    cx = (iw - 1.0) * 0.5
    v_hor = v_hor_frac * ih
    dv = v - v_hor
    if dv <= max(4.0, ih * 0.015):
        return None
    z_ipm = cam_h * (fy / dv)
    fwd = z_ipm - cam_behind
    lat = ((u - cx) / fx) * z_ipm
    if fwd < 0.5 or fwd > 26.0 or abs(lat) > 11.5:
        return None
    return (round(float(lat), 2), round(float(fwd), 2))


def _check_bev_cell_near(dec: Dict[str, Any], lat_m: float, fwd_m: float, rad_m: float = 1.25) -> str:
    """Return `'STATIC'`, `'DYN_ONLY'`, or `'MISS'` within `rad_m` of `(lat_m, fwd_m)` in a BEV grid."""
    g = dec["grid"]
    st = s360._grid_static_mask(g, dec["par_mask"])
    dyn = (g >= 100) & (g <= 149)
    df = dec["row_fwd"][:, None] - fwd_m
    dl = dec["col_lat"][None, :] - lat_m
    near = (df * df + dl * dl) <= (rad_m * rad_m)
    if bool((st & near).any()):
        return "STATIC"
    if bool((dyn & near).any()):
        return "DYN_ONLY"
    return "MISS"


def _detect_visual_poles_and_cars(bgr: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Lightweight classical CV detector on 720p parking-lot keyframes (ZERO extra ML weights):
      1. Thin vertical light/utility poles: narrow (`2..11px`) high-contrast vertical stalks extending
         continuously across the upper-skyline horizon band (`y in [0.12H..0.52H]`), anchored near base.
      2. Parked car silhouettes: compact high-saturation or high-edge vehicle blobs in mid-ground
         (`y in [0.43H..0.78H]`, aspect `0.9..3.4`, strictly excluding center player & minimap).
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # --- A) Thin vertical poles crossing sky/upper horizon ---
    y_sky0, y_sky1 = int(h * 0.12), int(h * 0.44)
    sky_strip = gray[y_sky0:y_sky1, :]
    # Horizontal 1D dark-or-bright thin stalk filter: difference from local horizontal 21px background
    horiz_bg = cv2.GaussianBlur(sky_strip, (21, 1), 0)
    stalk_resp = np.abs(sky_strip - horiz_bg)
    # Require vertical consistency along the stalk column (`>= 36%` of upper-sky band strongly contrasted)
    col_strong = (stalk_resp >= 14.0).mean(axis=0)
    # Suppress wide building edges (building has large step, not thin stalk returning to sky on both sides!)
    left_diff = np.abs(np.roll(horiz_bg, 10, axis=1) - np.roll(horiz_bg, -10, axis=1)).mean(axis=0)
    pole_cols = np.where((col_strong >= 0.36) & (left_diff <= 30.0))[0]

    # Cluster adjacent columns into discrete thin poles (`width <= 16 px` at 720p)
    poles: List[Dict[str, Any]] = []
    if len(pole_cols) > 0:
        clusters: List[List[int]] = [[int(pole_cols[0])]]
        for c in pole_cols[1:]:
            if int(c) - clusters[-1][-1] <= 4:
                clusters[-1].append(int(c))
            else:
                clusters.append([int(c)])
        for cl in clusters:
            pw = cl[-1] - cl[0] + 1
            uc = 0.5 * (cl[0] + cl[-1])
            # Ignore image borders & center player column
            if pw > 16 or uc < w * 0.06 or uc > w * 0.94 or (w * 0.40 <= uc <= w * 0.60):
                continue
            # Trace stalk downward below horizon to estimate ground contact row `v_base`
            col_slice = gray[int(h * 0.42) : int(h * 0.72), max(0, cl[0] - 2) : min(w, cl[-1] + 3)]
            bg_slice = cv2.GaussianBlur(gray[int(h * 0.42) : int(h * 0.72), :], (25, 1), 0)[:, max(0, cl[0] - 2) : min(w, cl[-1] + 3)]
            row_diff = np.abs(col_slice - bg_slice).max(axis=1)
            active_rows = np.where(row_diff >= 14.0)[0]
            v_base = float(int(h * 0.42) + (int(active_rows[-1]) if len(active_rows) >= 6 else int(h * 0.14)))
            pt = _pixel_to_bev_ground_pt(uc, v_base, w, h)
            if pt is not None:
                poles.append({
                    "u": int(round(uc)),
                    "vTop": y_sky0,
                    "vBase": int(round(v_base)),
                    "widthPx": pw,
                    "latM": pt[0],
                    "fwdM": pt[1],
                })
    # Cap top 6 sharpest poles per frame
    poles = poles[:6]

    # --- B) Parked vehicle silhouettes in mid-ground parking lot ---
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    # Parked vehicles stand out from neutral grey asphalt via chroma (`S >= 68`) OR strong dark/bright metallic body + edges
    edges = cv2.Canny(cv2.GaussianBlur(bgr, (5, 5), 0), 45, 130)
    sat_mask = ((s_ch >= 68) & (v_ch >= 40) & (v_ch <= 245)).astype(np.uint8) * 255
    edge_dense = cv2.dilate(edges, np.ones((7, 11), np.uint8))
    car_cand = cv2.bitwise_and(sat_mask, edge_dense)

    # Mask strictly to mid-ground parking-lot band, excluding sky, minimap, and center player body
    car_cand[: int(h * 0.41), :] = 0
    car_cand[int(h * 0.84) :, :] = 0
    car_cand[int(h * 0.67) :, : int(w * 0.28)] = 0
    car_cand[int(h * 0.44) :, int(w * 0.36) : int(w * 0.64)] = 0
    car_cand = cv2.morphologyEx(car_cand, cv2.MORPH_CLOSE, np.ones((11, 15), np.uint8))
    car_cand = cv2.morphologyEx(car_cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    cnts, _ = cv2.findContours(car_cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cars: List[Dict[str, Any]] = []
    for cnt in cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if bw < int(w * 0.045) or bh < int(h * 0.045) or area < 1800:
            continue
        aspect = bw / float(max(1, bh))
        if aspect < 0.75 or aspect > 4.2:
            continue
        uc = x + 0.5 * bw
        v_bot = min(h - 2, y + bh)
        pt = _pixel_to_bev_ground_pt(uc, v_bot, w, h)
        if pt is None:
            continue
        cars.append({
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "latM": pt[0],
            "fwdM": pt[1],
            "area": int(area),
        })
    cars.sort(key=lambda c: c["area"], reverse=True)
    return poles, cars[:5]


def measure_pole_and_car_recall(
    sampled_frames: List[Tuple[float, np.ndarray]],
    decoded_grids: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Cross-check 720p visible thin poles & parked cars against simultaneous `BEV V3.6` `112x64` grids."""
    if not sampled_frames or not decoded_grids:
        return {"polesVisualCount": 0, "carsVisualCount": 0, "poleRecallPct": None, "carRecallPct": None, "_annotatedSamples": []}

    p_tot = p_st = p_any = 0
    c_tot = c_st = c_dyn = 0
    annotated: List[Tuple[float, np.ndarray, Dict[str, Any]]] = []

    for t_s, bgr in sampled_frames:
        dec = min(decoded_grids, key=lambda d: abs(d["t"] - t_s))
        poles, cars = _detect_visual_poles_and_cars(bgr)
        vis = bgr.copy()

        for p in poles:
            st = _check_bev_cell_near(dec, p["latM"], p["fwdM"], rad_m=1.25)
            p["bevStatus"] = st
            p_tot += 1
            if st == "STATIC":
                p_st += 1
                p_any += 1
            elif st == "DYN_ONLY":
                p_any += 1
            col = (80, 240, 120) if st == "STATIC" else ((50, 220, 255) if st == "DYN_ONLY" else (65, 75, 255))
            cv2.line(vis, (p["u"], p["vTop"]), (p["u"], p["vBase"]), col, 2, cv2.LINE_AA)
            cv2.circle(vis, (p["u"], p["vBase"]), 5, col, -1)
            cv2.putText(vis, f"P:{st[:3]} {p['fwdM']:.0f}m", (max(4, p["u"] - 26), max(16, p["vTop"] + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        for c in cars:
            st = _check_bev_cell_near(dec, c["latM"], c["fwdM"], rad_m=1.60)
            c["bevStatus"] = st
            c_tot += 1
            if st == "STATIC":
                c_st += 1
            elif st == "DYN_ONLY":
                c_dyn += 1
            col = (80, 240, 120) if st == "STATIC" else ((50, 220, 255) if st == "DYN_ONLY" else (65, 75, 255))
            x, y, bw, bh = c["bbox"]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), col, 2)
            cv2.putText(vis, f"CAR:{st} ({c['latM']:+.1f},{c['fwdM']:.1f}m)", (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 2, cv2.LINE_AA)

        annotated.append((t_s, vis, dec))

    return {
        "framesAudited": len(sampled_frames),
        "polesVisualCount": p_tot,
        "polesBevStaticHit": p_st,
        "polesBevAnyHit": p_any,
        "poleRecallPct": round(100.0 * p_st / float(p_tot), 1) if p_tot > 0 else None,
        "poleAnyRecallPct": round(100.0 * p_any / float(p_tot), 1) if p_tot > 0 else None,
        "carsVisualCount": c_tot,
        "carsBevStaticHit": c_st,
        "carsBevDynSmeared": c_dyn,
        "carRecallPct": round(100.0 * c_st / float(c_tot), 1) if c_tot > 0 else None,
        "carAnyRecallPct": round(100.0 * (c_st + c_dyn) / float(c_tot), 1) if c_tot > 0 else None,
        "carDynMisclassPct": round(100.0 * c_dyn / float(c_tot), 1) if c_tot > 0 else None,
        "_annotatedSamples": annotated,
    }


# ---------------------------------------------------------------------------
# 4. Crisp 1600x1200 Audit Sheet Renderers (`walk_probe` & `lot_loop`)
# ---------------------------------------------------------------------------
def _fit_photo(bgr: Optional[np.ndarray], w: int, h: int, label: str) -> np.ndarray:
    panel = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
    if bgr is not None and bgr.size > 0:
        img = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        panel[:, :] = img
    cv2.rectangle(panel, (0, 0), (w, 26), (16, 22, 32), -1)
    cv2.putText(panel, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 248, 255), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (75, 95, 118), 1)
    return panel


def _draw_kv_rows(
    sheet: np.ndarray,
    x0: int,
    y0: int,
    val_x: int,
    rows: List[Tuple[str, str, Tuple[int, int, int]]],
    dy: int = 29,
) -> int:
    cy = y0
    for k, v, col in rows:
        cv2.putText(sheet, k, (x0, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (185, 205, 225), 1, cv2.LINE_AA)
        cv2.putText(sheet, v, (val_x, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cy += dy
    return cy


def _render_distance_curve(dist_series: List[Dict[str, Any]], w: int, h: int) -> np.ndarray:
    panel = np.full((h, w, 3), (14, 18, 26), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (w, 26), (24, 34, 48), -1)
    cv2.putText(panel, "FRONT OBSTACLE DISTANCE & EGO SPEED DURING WALK", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 245, 255), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (70, 92, 115), 1)
    if len(dist_series) < 2:
        cv2.putText(panel, "Insufficient walk distance samples", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 175, 195), 1, cv2.LINE_AA)
        return panel

    pad_l, pad_r, pad_t, pad_b = 42, 16, 36, 26
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ts = [x["t"] for x in dist_series]
    t0, t1 = min(ts), max(ts)
    dt = max(0.1, t1 - t0)
    vals_occ = [x["occFrontM"] for x in dist_series]
    vals_cmd = [x["cmdArcClearM"] for x in dist_series]
    all_v = [v for v in (vals_occ + vals_cmd) if v is not None]
    vmax = max(6.0, min(28.0, (max(all_v) if all_v else 12.0) * 1.12))

    # Horizontal meter guide lines
    for gm in (0.0, 2.0, 5.0, 10.0, 15.0):
        if gm > vmax:
            continue
        gy = int(round(pad_t + ph * (1.0 - gm / vmax)))
        cv2.line(panel, (pad_l, gy), (w - pad_r, gy), (42, 52, 66), 1)
        cv2.putText(panel, f"{gm:.0f}m", (6, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 175, 198), 1, cv2.LINE_AA)

    def _plot_line(vals: List[Optional[float]], color: Tuple[int, int, int], thick: int = 2) -> None:
        pts: List[Tuple[int, int]] = []
        for t_v, val in zip(ts, vals):
            if val is None:
                continue
            px = int(round(pad_l + ((t_v - t0) / dt) * pw))
            py = int(round(pad_t + ph * (1.0 - min(vmax, max(0.0, val)) / vmax)))
            pts.append((px, py))
        if len(pts) >= 2:
            cv2.polylines(panel, [np.asarray(pts, dtype=np.int32)], False, color, thick, cv2.LINE_AA)

    _plot_line(vals_cmd, (240, 210, 65), 2)   # Cyan-gold: cmdArcClearM
    _plot_line(vals_occ, (75, 240, 125), 2)   # Green: front corridor occupied dist
    cv2.putText(panel, "Grn=FrontStaticDist | Yel=cmdArcClearM", (pad_l + 4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 200, 220), 1, cv2.LINE_AA)
    return panel


def render_walk_probe_audit_sheet(
    out_png: pathlib.Path,
    photos: Dict[str, Optional[np.ndarray]],
    g_start: Optional[Dict[str, Any]],
    g_end: Optional[Dict[str, Any]],
    g_rear: Optional[Dict[str, Any]],
    walk_metrics: Dict[str, Any],
    bev_subver: str,
    gpu_p50: float,
    gpu_p95: float,
) -> None:
    sheet = np.full((OUT_H, OUT_W, 3), (12, 16, 22), dtype=np.uint8)
    # Header
    cv2.rectangle(sheet, (0, 0), (OUT_W, 52), (20, 30, 44), -1)
    cv2.line(sheet, (0, 52), (OUT_W, 52), (90, 185, 255), 2)
    cv2.putText(
        sheet,
        f"PS5 SANDBOX WALK-SCALE & TRANSLATION-WARP PROBE | {bev_subver}",
        (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (238, 250, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        f"Walk={walk_metrics.get('walkedTimeSec', 0.0):.2f}s | EarlyContact={walk_metrics.get('earlyContactStop')} | GPU P50={gpu_p50:.2f}ms",
        (1065, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 240, 185), 1, cv2.LINE_AA,
    )

    # Top row: 4 real photos (`Start`, `Mid Walk`, `Contact / End`, `After 180° Rear Check`)
    pw, ph, py = 382, 232, 64
    for idx, (key, title) in enumerate([
        ("start", "1. START (0.0s HOLD)"),
        ("mid", "2. MID STRAIGHT WALK"),
        ("contact", "3. CONTACT / WALK END"),
        ("rear", "4. AFTER 180° TURN + WALK AWAY"),
    ]):
        px = 16 + idx * (pw + 13)
        sheet[py : py + ph, px : px + pw] = _fit_photo(photos.get(key), pw, ph, title)

    # Bottom section (`y = 310 .. 1184`, height = 874)
    by = 310
    bh = 874
    # Left column (`x=16..516`, w=500): Metrics Card + Distance Curve
    cv2.rectangle(sheet, (16, by), (516, by + 510), (16, 22, 30), -1)
    cv2.rectangle(sheet, (16, by), (516, by + 32), (26, 38, 54), -1)
    cv2.rectangle(sheet, (16, by), (516, by + 510), (75, 98, 122), 1)
    cv2.putText(sheet, "HONEST WALK-SCALE & TRANSLATION METRICS", (26, by + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (145, 225, 255), 1, cv2.LINE_AA)

    d_init = walk_metrics.get("initialBevDistM")
    d_cont = walk_metrics.get("contactBevDistM")
    d_delta = walk_metrics.get("bevDistDeltaM")
    drift_c = walk_metrics.get("translationDriftCells")
    anc_iou = walk_metrics.get("worldAnchorIoU")
    fp_pct = walk_metrics.get("openAsphaltFpPct", 0.0)
    dyn_mc = walk_metrics.get("dynMisclassOnStaticPct", 0.0)
    rows = [
        ("BEV SubVersion:", bev_subver, (230, 245, 255)),
        ("Initial Front Dist:", f"{d_init:.2f} m" if d_init is not None else "n/a", (230, 245, 255)),
        ("End/Contact Dist:", f"{d_cont:.2f} m (min={walk_metrics.get('minBevDistM')})" if d_cont is not None else "n/a",
         (90, 245, 140) if (d_cont is not None and d_cont <= 0.8) else (80, 195, 255)),
        ("BEV Dist Drop:", f"{d_delta:+.2f} m (mono={walk_metrics.get('distMonotonicRatio', 0.0):.2f})" if d_delta is not None else "n/a", (230, 245, 255)),
        ("Walk Duration:", f"{walk_metrics.get('walkedTimeSec', 0.0):.2f} s (stallStop={walk_metrics.get('earlyContactStop')})", (230, 245, 255)),
        ("EgoSpeed Integral:", f"{walk_metrics.get('integratedEgoSpeedDistM', 0.0):.2f} m", (230, 245, 255)),
        ("Landmark Shift Obs:", f"{walk_metrics.get('observedLandmarkShiftM', 0.0):.2f} m", (230, 245, 255)),
        ("Translation Drift:", f"{drift_c:.2f} cells/step" if drift_c is not None else "n/a",
         (90, 245, 140) if (drift_c is not None and drift_c <= 2.5) else (75, 165, 255)),
        ("World-Anchor IoU:", f"{anc_iou*100:.1f}%" if anc_iou is not None else "n/a",
         (90, 245, 140) if (anc_iou is not None and anc_iou >= 0.45) else (75, 165, 255)),
        ("Static->Dyn Smear:", f"{dyn_mc:.1f}%", (90, 245, 140) if dyn_mc <= 15.0 else (65, 150, 255)),
        ("Rear Static Cells:", f"max={walk_metrics.get('rearStaticCellsMax', 0)} | postTurn={walk_metrics.get('rearStaticCellsAfterTurn', 0)}", (135, 220, 255)),
        ("Open-Asphalt FP:", f"{fp_pct:.2f}%", (90, 245, 140) if fp_pct < 1.0 else (70, 80, 255)),
        ("Metal GPU ms:", f"P50={gpu_p50:.2f}ms | P95={gpu_p95:.2f}ms", (225, 240, 255)),
    ]
    cy = _draw_kv_rows(sheet, 28, by + 58, 220, rows, dy=30)
    # Wrap scaleErrNote cleanly at bottom of card
    note = str(walk_metrics.get("scaleErrNote") or "")
    cv2.putText(sheet, "Scale Note:", (28, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 215, 95), 1, cv2.LINE_AA)
    cv2.putText(sheet, note[:54], (28, cy + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 238, 250), 1, cv2.LINE_AA)
    if len(note) > 54:
        cv2.putText(sheet, note[54:108], (28, cy + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 238, 250), 1, cv2.LINE_AA)

    # Distance plot below metrics card (`y = by+524 .. by+874`, h=350)
    sheet[by + 524 : by + bh, 16:516] = _render_distance_curve(walk_metrics.get("distSeries") or [], 500, bh - 524)

    # Right 3 panels: Start BEV, Contact/End BEV, Post-180° Rear-Memory BEV
    mw = 344
    for idx, (g_obj, ttl) in enumerate([
        (g_start, "BEV AT START (HOLD)"),
        (g_end, "BEV AT WALK END / CONTACT"),
        (g_rear, "BEV AFTER 180° / REAR CHECK"),
    ]):
        mx = 532 + idx * (mw + 10)
        if g_obj is not None:
            ug, up = s360._grid_to_uniform_canvas(g_obj)
        else:
            ug, up = np.zeros((176, 96), dtype=np.uint8), np.zeros((176, 96), dtype=bool)
        sheet[by : by + bh, mx : mx + mw] = s360._render_uniform_map_rgb(ug, up, out_w=mw, out_h=bh, title=ttl)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)


def render_lot_loop_audit_sheet(
    out_png: pathlib.Path,
    rect_metrics: Dict[str, Any],
    walk_metrics: Dict[str, Any],
    obj_metrics: Dict[str, Any],
    spin360_summary: Optional[Dict[str, Any]],
    g_final: Optional[Dict[str, Any]],
    lot_loop_ncc: Optional[float],
    lot_loop_iou: Optional[float],
    bev_subver: str,
    gpu_p50: float,
    gpu_p95: float,
) -> None:
    sheet = np.full((OUT_H, OUT_W, 3), (12, 16, 22), dtype=np.uint8)
    # Header
    cv2.rectangle(sheet, (0, 0), (OUT_W, 52), (20, 30, 44), -1)
    cv2.line(sheet, (0, 52), (OUT_W, 52), (90, 210, 255), 2)
    cv2.putText(
        sheet,
        f"PARKING-LOT CLOSED-LOOP 3D RECONSTRUCTION & CALIBRATION AUDIT | {bev_subver}",
        (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (238, 250, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        f"GPU P50={gpu_p50:.2f}ms | P95={gpu_p95:.2f}ms",
        (1320, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 240, 185), 1, cv2.LINE_AA,
    )

    # Top row: 4 annotated 720p parking-lot keyframes showing visual pole & parked-car detection vs BEV!
    ann = obj_metrics.get("_annotatedSamples") or []
    pw, ph, py = 382, 234, 64
    picks: List[Optional[Tuple[float, np.ndarray]]] = []
    if ann:
        idxs = np.linspace(0, len(ann) - 1, min(4, len(ann))).astype(int).tolist()
        for ii in idxs:
            picks.append((ann[ii][0], ann[ii][1]))
    while len(picks) < 4:
        picks.append(None)
    for idx, item in enumerate(picks):
        px = 16 + idx * (pw + 13)
        if item is not None:
            sheet[py : py + ph, px : px + pw] = _fit_photo(item[1], pw, ph, f"LOT LEG VIEW #{idx+1} (t={item[0]:.1f}s) | Grn=OK Yel=Dyn Red=Miss")
        else:
            sheet[py : py + ph, px : px + pw] = _fit_photo(None, pw, ph, f"LOT LEG VIEW #{idx+1}")

    # Bottom row (`y = 312 .. 1186`, h = 874)
    by = 312
    bh = 874

    # Col 1 (`x=16..566`, w=550): Pure-Physics Diagnostic Scorecard (ALL 3 `#2195` pillars!)
    cv2.rectangle(sheet, (16, by), (566, by + bh), (16, 22, 30), -1)
    cv2.rectangle(sheet, (16, by), (566, by + 32), (26, 38, 54), -1)
    cv2.rectangle(sheet, (16, by), (566, by + bh), (75, 98, 122), 1)
    cv2.putText(sheet, "PURE-PHYSICS PARKING-LOT CALIBRATION SCORECARD", (26, by + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (145, 225, 255), 1, cv2.LINE_AA)

    conv = rect_metrics.get("trapezoidConvergenceDeg")
    best_c = rect_metrics.get("bestSweepConvDeg")
    dp_err = rect_metrics.get("impliedPitchErrDeg")
    p_rec = obj_metrics.get("poleRecallPct")
    c_rec = obj_metrics.get("carRecallPct")
    c_dyn = obj_metrics.get("carDynMisclassPct")
    drift_c = walk_metrics.get("translationDriftCells")
    anc_iou = walk_metrics.get("worldAnchorIoU")
    s360_err = (spin360_summary or {}).get("yawIntegrationErrPct")
    s360_ret = (spin360_summary or {}).get("retentionWithin12mPct")

    rows = [
        ("--- 1. PARKING-LINE GROUND IPM ---", "", (245, 215, 95)),
        ("Rectification Status:", str(rect_metrics.get("status")), (90, 245, 140) if rect_metrics.get("status") == "PARALLEL_OK" else (80, 185, 255)),
        ("Line Segments Found:", f"{rect_metrics.get('totalSegmentsDetected', 0)} across {rect_metrics.get('framesWithLines', 0)} frames", (230, 245, 255)),
        ("Trapezoid Conv (V3.6):", f"{conv:.2f} deg (vHor={rect_metrics.get('nominalVHorFrac')})" if conv is not None else "no lines",
         (90, 245, 140) if (conv is not None and conv <= 4.5) else (75, 165, 255)),
        ("Best Pitch Sweep:", f"{best_c:.2f} deg @ vHor={rect_metrics.get('bestSweepVHorFrac')} (dPitch={dp_err:+.2f} deg)" if best_c is not None else "n/a", (180, 230, 255)),
        ("--- 2. WALK TRANSLATION ODOMETRY ---", "", (245, 215, 95)),
        ("EgoSpeed / Obs Shift:", f"{walk_metrics.get('integratedEgoSpeedDistM', 0.0):.2f}m / {walk_metrics.get('observedLandmarkShiftM', 0.0):.2f}m", (230, 245, 255)),
        ("Translation Drift:", f"{drift_c:.2f} cells/step" if drift_c is not None else "n/a", (90, 245, 140) if (drift_c is not None and drift_c <= 2.5) else (75, 165, 255)),
        ("World-Anchor IoU:", f"{anc_iou*100:.1f}%" if anc_iou is not None else "n/a", (90, 245, 140) if (anc_iou is not None and anc_iou >= 0.45) else (75, 165, 255)),
        ("Static->Dyn Smear:", f"{walk_metrics.get('dynMisclassOnStaticPct', 0.0):.1f}%", (90, 245, 140) if walk_metrics.get("dynMisclassOnStaticPct", 0.0) <= 15.0 else (65, 150, 255)),
        ("Lot Loop Return:", f"NCC={lot_loop_ncc:+.3f} | BEV IoU={lot_loop_iou*100:.1f}%" if (lot_loop_ncc is not None and lot_loop_iou is not None) else "n/a", (140, 235, 255)),
        ("Open-Asphalt FP:", f"{walk_metrics.get('openAsphaltFpPct', 0.0):.2f}%", (90, 245, 140) if walk_metrics.get("openAsphaltFpPct", 0.0) < 1.0 else (70, 80, 255)),
        ("--- 3. THIN POLE & CAR RECALL ---", "", (245, 215, 95)),
        ("Thin Utility Poles:", f"{obj_metrics.get('polesBevStaticHit', 0)}/{obj_metrics.get('polesVisualCount', 0)} static ({p_rec:.1f}%)" if p_rec is not None else "0 visual poles",
         (90, 245, 140) if (p_rec is not None and p_rec >= 60.0) else (70, 120, 255)),
        ("Parked Cars (Static):", f"{obj_metrics.get('carsBevStaticHit', 0)}/{obj_metrics.get('carsVisualCount', 0)} static ({c_rec:.1f}%)" if c_rec is not None else "0 visual cars",
         (90, 245, 140) if (c_rec is not None and c_rec >= 70.0) else (75, 165, 255)),
        ("Parked Cars DynSmear:", f"{obj_metrics.get('carsBevDynSmeared', 0)}/{obj_metrics.get('carsVisualCount', 0)} ({c_dyn:.1f}%)" if c_dyn is not None else "n/a",
         (90, 245, 140) if (c_dyn is not None and c_dyn <= 15.0) else (65, 185, 255)),
        ("--- 4. PHASE-1 LIVE 360° SPIN ---", "", (245, 215, 95)),
        ("360° Visual Gyro Err:", f"{s360_err:.2f}% | Ret+-12m={s360_ret:.1f}%" if (s360_err is not None and s360_ret is not None) else "skipped / standalone", (140, 240, 195)),
        ("Rear Static Cells Max:", f"{walk_metrics.get('rearStaticCellsMax', 0)} cells (-12..0m)", (140, 225, 255)),
    ]
    cy = _draw_kv_rows(sheet, 28, by + 58, 252, rows, dy=33)

    # Bottom decision readout (GCP VisionV32 vs Geometry-only)
    need_v32 = (p_rec is not None and p_rec < 50.0) or (c_rec is not None and c_rec < 60.0)
    need_geom = (conv is not None and conv > 8.0) or (drift_c is not None and drift_c > 3.0)
    verdict = "BOTH GEOMETRY + VISIONV32 NEEDED" if (need_v32 and need_geom) else (
        "VISIONV32 DEPTH/SEM RECOMMENDED (POLES/CARS)" if need_v32 else (
            "CAMERA PITCH/ODOMETRY CALIBRATION FIRST" if need_geom else "GEOMETRY & RECALL HEALTHY ON LOT LOOP"
        )
    )
    cv2.rectangle(sheet, (28, by + bh - 62), (552, by + bh - 16), (34, 46, 62), -1)
    cv2.rectangle(sheet, (28, by + bh - 62), (552, by + bh - 16), (110, 190, 245), 1)
    cv2.putText(sheet, f"DIAGNOSIS: {verdict}", (38, by + bh - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 235, 120), 1, cv2.LINE_AA)

    # Col 2 (`x=582..1068`, w=486): Rectified z=0 Parking-Line Ground Plane + Pitch Sweep Chart
    rect_img = rect_metrics.get("_visRectImg")
    rw = 486
    sheet[by : by + 540, 582 : 582 + rw] = _fit_photo(
        rect_img, rw, 540, f"RECTIFIED z=0 GROUND IPM (0..18m x +-9m, conv={conv} deg)"
    )
    # Pitch sweep mini-chart below (`y = by+554 .. by+874`, h=320)
    sw_panel = np.full((bh - 554, rw, 3), (14, 18, 26), dtype=np.uint8)
    cv2.rectangle(sw_panel, (0, 0), (rw, 28), (24, 34, 48), -1)
    cv2.putText(sw_panel, "CAMERA HORIZON/PITCH SWEEP (LOWER CONV = PARALLEL STALLS)", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 242, 255), 1, cv2.LINE_AA)
    cv2.rectangle(sw_panel, (0, 0), (rw - 1, bh - 555), (70, 92, 115), 1)
    sweep = rect_metrics.get("sweep") or []
    if len(sweep) >= 2:
        pl, pr, pt, pb = 48, 20, 42, 42
        cw, ch = rw - pl - pr, (bh - 554) - pt - pb
        cmax = max(12.0, max(x["convDeg"] for x in sweep) * 1.15)
        for gv in (0.0, cmax * 0.5, cmax):
            gy = int(round(pt + ch * (1.0 - gv / cmax)))
            cv2.line(sw_panel, (pl, gy), (rw - pr, gy), (38, 48, 62), 1)
            cv2.putText(sw_panel, f"{gv:4.1f}d", (4, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (150, 175, 198), 1, cv2.LINE_AA)
        pts: List[Tuple[int, int]] = []
        for idx, pt_s in enumerate(sweep):
            px = int(round(pl + (idx / float(len(sweep) - 1)) * cw))
            py = int(round(pt + ch * (1.0 - min(cmax, pt_s["convDeg"]) / cmax)))
            pts.append((px, py))
            if idx % 2 == 0:
                cv2.putText(sw_panel, f"{pt_s['vHorFrac']:.2f}", (px - 14, (bh - 554) - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 190, 215), 1, cv2.LINE_AA)
        cv2.polylines(sw_panel, [np.asarray(pts, dtype=np.int32)], False, (95, 225, 255), 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(sw_panel, (px, py), 4, (110, 245, 155), -1)
        cv2.putText(sw_panel, "vHorFrac (nominal = 0.41)", (pl + cw // 2 - 75, (bh - 554) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 205, 225), 1, cv2.LINE_AA)
    else:
        cv2.putText(sw_panel, "No painted parking lines detected for pitch sweep", (24, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 180, 200), 1, cv2.LINE_AA)
    sheet[by + 554 : by + bh, 582 : 582 + rw] = sw_panel

    # Col 3 (`x=1084..1584`, w=500): Final BEV V3.6 `112x64` Accumulated Parking-Lot Map!
    if g_final is not None:
        ug, up = s360._grid_to_uniform_canvas(g_final)
    else:
        ug, up = np.zeros((176, 96), dtype=np.uint8), np.zeros((176, 96), dtype=bool)
    sheet[by : by + bh, 1084:1584] = s360._render_uniform_map_rgb(
        ug, up, out_w=500, out_h=bh, title="FINAL BEV V3.6 LOT-LOOP MAP (112x64, -12..+32m)"
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)


# ---------------------------------------------------------------------------
# 5. Offline `--analyze` Entrypoint for Both `walk` & `lot` Probe Directories
# ---------------------------------------------------------------------------
def analyze_probe_dir(probe_dir: pathlib.Path, kind: str = "auto") -> Dict[str, Any]:
    probe_dir = probe_dir.resolve()
    meta = json.loads((probe_dir / "probe_meta.json").read_text(encoding="utf-8")) if (probe_dir / "probe_meta.json").exists() else {}
    resolved_kind = kind if kind != "auto" else str(meta.get("probeKind") or "lot")

    mp4 = probe_dir / "clip.mp4"
    grids_raw = _load_jsonl(probe_dir / "bev_grids.jsonl")
    decoded = [d for d in (s360.decode_bev_grid_record(r) for r in grids_raw) if d is not None]

    gpu_list = [_safe_float(d["snap"].get("bevGpuMs")) for d in decoded if d["snap"].get("bevGpuMs") is not None]
    if len(gpu_list) >= 10:
        gpu_list = gpu_list[1:]
    gpu_p50 = round(float(np.percentile(gpu_list, 50)), 2) if gpu_list else 0.0
    gpu_p95 = round(float(np.percentile(gpu_list, 95)), 2) if gpu_list else 0.0
    bev_subver = decoded[-1]["bevSubVersion"] if decoded else "unknown"

    walk_windows: List[Tuple[float, float]] = [
        (float(w[0]), float(w[1])) for w in (meta.get("walkWindows") or []) if len(w) == 2
    ]
    if not walk_windows and decoded:
        walk_windows = [(decoded[0]["t"], decoded[-1]["t"])]
    rear_win_raw = meta.get("rearCheckWindow")
    rear_win = (float(rear_win_raw[0]), float(rear_win_raw[1])) if (isinstance(rear_win_raw, list) and len(rear_win_raw) == 2) else None

    walk_metrics = measure_walk_translation_and_scale(
        decoded,
        walk_windows=walk_windows,
        rear_check_window=rear_win,
        early_contact_stop=bool(meta.get("earlyContactStop", False)),
    )

    if resolved_kind == "walk":
        w0_t0, w0_t1 = walk_windows[0]
        t_rear = rear_win[1] if rear_win else (decoded[-1]["t"] if decoded else w0_t1)
        photos = {
            "start": _read_video_frame_at(mp4, max(0.0, w0_t0 - 0.1)),
            "mid": _read_video_frame_at(mp4, 0.5 * (w0_t0 + w0_t1)),
            "contact": _read_video_frame_at(mp4, w0_t1),
            "rear": _read_video_frame_at(mp4, t_rear),
        }
        g_start = min(decoded, key=lambda d: abs(d["t"] - w0_t0)) if decoded else None
        g_end = min(decoded, key=lambda d: abs(d["t"] - w0_t1)) if decoded else None
        g_rear = min(decoded, key=lambda d: abs(d["t"] - t_rear)) if decoded else None

        out_png = probe_dir / "walk_probe_audit_sheet.png"
        render_walk_probe_audit_sheet(out_png, photos, g_start, g_end, g_rear, walk_metrics, bev_subver, gpu_p50, gpu_p95)
        out_report = {
            "schemaVersion": 1,
            "probeKind": "walk",
            "probeDir": str(probe_dir),
            "auditSheetPng": str(out_png),
            "bevSubVersion": bev_subver,
            "gridSamples": len(decoded),
            "bevGpuMsP50": gpu_p50,
            "bevGpuMsP95": gpu_p95,
            **{k: v for k, v in walk_metrics.items() if k != "distSeries"},
            "distSeriesCount": len(walk_metrics.get("distSeries") or []),
        }
        (probe_dir / "walk_probe_metrics.json").write_text(json.dumps(out_report, indent=2), encoding="utf-8")
        print("\n=== PS5 SANDBOX WALK-SCALE PROBE REPORT ===")
        print(json.dumps(out_report, indent=2))
        return out_report

    # `lot` mode: full Parking-Line Rectification + Walk Translation Drift + Pole & Car Recall!
    lot_t0 = float(walk_windows[0][0])
    lot_t1 = float(walk_windows[-1][1])
    sampled = _sample_video_frames(mp4, lot_t0, lot_t1, max_frames=10)
    rect_metrics = measure_parking_line_rectification(sampled)
    obj_metrics = measure_pole_and_car_recall(sampled, decoded)

    # Loop-closure comparison between start of lot walk & end of lot walk
    lot_loop_ncc: Optional[float] = None
    lot_loop_iou: Optional[float] = None
    f_start = _read_video_frame_at(mp4, lot_t0)
    f_end = _read_video_frame_at(mp4, lot_t1)
    if f_start is not None and f_end is not None:
        lot_loop_ncc = round(float(np.dot(s360._extract_bg_descriptor(f_start), s360._extract_bg_descriptor(f_end))), 4)
    if decoded:
        gs = min(decoded, key=lambda d: abs(d["t"] - lot_t0))
        ge = min(decoded, key=lambda d: abs(d["t"] - lot_t1))
        ugs, ups = s360._grid_to_uniform_canvas(gs)
        uge, upe = s360._grid_to_uniform_canvas(ge)
        ms = s360._grid_static_mask(ugs, ups)
        me = s360._grid_static_mask(uge, upe)
        k3 = np.ones((3, 3), np.uint8)
        ms_d = cv2.dilate(ms.astype(np.uint8), k3) > 0
        me_d = cv2.dilate(me.astype(np.uint8), k3) > 0
        u_cnt = int((ms | me).sum())
        if u_cnt > 0:
            lot_loop_iou = round(min(1.0, float(((ms & me_d) | (me & ms_d)).sum()) / float(u_cnt)), 4)

    spin360_summary = meta.get("phase1Spin360Summary")
    g_final = decoded[-1] if decoded else None
    out_png = probe_dir / "lot_loop_audit_sheet.png"
    render_lot_loop_audit_sheet(
        out_png, rect_metrics, walk_metrics, obj_metrics, spin360_summary, g_final,
        lot_loop_ncc, lot_loop_iou, bev_subver, gpu_p50, gpu_p95,
    )
    out_report = {
        "schemaVersion": 1,
        "probeKind": "lot",
        "probeDir": str(probe_dir),
        "auditSheetPng": str(out_png),
        "bevSubVersion": bev_subver,
        "gridSamples": len(decoded),
        "bevGpuMsP50": gpu_p50,
        "bevGpuMsP95": gpu_p95,
        "parkingLineRectification": {k: v for k, v in rect_metrics.items() if not k.startswith("_")},
        "walkTranslationOdometry": {k: v for k, v in walk_metrics.items() if k != "distSeries"},
        "poleAndCarRecall": {k: v for k, v in obj_metrics.items() if not k.startswith("_")},
        "lotLoopClosureNcc": lot_loop_ncc,
        "lotLoopClosureIoU": lot_loop_iou,
        "phase1Spin360Summary": spin360_summary,
    }
    (probe_dir / "lot_loop_metrics.json").write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print("\n=== PS5 SANDBOX PARKING-LOT CALIBRATION LOOP REPORT ===")
    print(json.dumps(out_report, indent=2))
    return out_report


# ---------------------------------------------------------------------------
# 6. Live PS5 Hardware Probe Primitives (Read-Only Slot 6, NEVER Saves!)
# ---------------------------------------------------------------------------
def _prepare_slot6_on_foot(base_url: str, slot: int, skip_load: bool) -> Dict[str, Any]:
    if slot not in ALLOWED_SLOTS:
        raise ValueError(f"FORBIDDEN save slot {slot}! Only read-only Slots {ALLOWED_SLOTS} allowed.")
    for ep, body in (
        ("/api/action", {"action": "stop_ai"}),
        ("/api/v3/fsm/stop", {}),
        ("/api/control/release", {}),
    ):
        s360._http_json(f"{base_url}{ep}", method="POST", body=body, timeout=4.0)
    time.sleep(0.4)

    if not skip_load:
        import epoch_scoreboard_runner as esr  # noqa: E402
        print(f"[sandbox-probe] Read-only loading AI Slot {slot} (NEVER saves!)...", flush=True)
        esr._load_ai_slot_with_verify(base_url, slot, epoch_id=998)
        for ep, body in (("/api/action", {"action": "stop_ai"}), ("/api/v3/fsm/stop", {}), ("/api/control/release", {})):
            s360._http_json(f"{base_url}{ep}", method="POST", body=body, timeout=4.0)
        time.sleep(1.0)

    print("[sandbox-probe] Waiting for settled non-loading on_foot gameplay (minimap present)...", flush=True)
    t0 = time.monotonic()
    v3_st: Dict[str, Any] = {}
    clean_streak = 0
    while time.monotonic() - t0 < 55.0:
        st_s, v3_st = s360._http_json(f"{base_url}/api/v3/status", method="GET", timeout=3.0)
        ok_now = False
        if st_s == 200:
            s1 = str(v3_st.get("s1State") or "")
            ocr = str(v3_st.get("ocrText") or "")
            is_load = ("loading" in s1.lower()) or ("提示" in ocr) or ("載入" in ocr) or ("專注" in ocr)
            jpg = s360._http_bytes(f"{base_url}/api/frame.jpg", timeout=1.5)
            luma = 0.0
            mm_edge = 0.0
            if jpg:
                arr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if arr is not None and arr.size > 0:
                    luma = float(arr.mean())
                    h_a, w_a = arr.shape[:2]
                    mm_crop = arr[int(h_a * 0.76) : int(h_a * 0.95), int(w_a * 0.04) : int(w_a * 0.21)]
                    mm_edge = float(cv2.Canny(mm_crop, 40, 120).mean())
            if s1 == "on_foot" and (not is_load) and luma >= 28.0 and mm_edge >= 8.0:
                ok_now = True
        clean_streak = (clean_streak + 1) if ok_now else 0
        if clean_streak >= 6:
            break
        time.sleep(0.5)
    if v3_st.get("aiRunning"):
        s360._http_json(f"{base_url}/api/action", method="POST", body={"action": "stop_ai"}, timeout=3.0)
        time.sleep(0.4)
    time.sleep(2.5)
    b = v3_st.get("bev25cm") or {}
    print(f"[sandbox-probe] Settled: s1State={v3_st.get('s1State')} bevSubVersion={b.get('bevSubVersion')} gpuMs={b.get('bevGpuMs')}", flush=True)
    return v3_st


class _LiveProbeSession:
    """Manages native 60fps recording, raw gamepad logging, BEV grid polling, & clean finalize."""

    def __init__(self, base_url: str, out_dir: pathlib.Path, label: str, max_dur_sec: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.out_dir = out_dir.resolve()
        if "v40_sprint_dataset" in self.out_dir.as_posix().lower() or "ps5aistudio_datasets" in self.out_dir.as_posix().lower():
            raise ValueError(f"REFUSING to write probe output inside training dataset dir: {self.out_dir}")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.label = label
        self.max_dur_sec = max_dur_sec
        self.t_rec_start = 0.0
        self.clip_path_hint = ""
        self.bev_records: List[Dict[str, Any]] = []
        self.raw_gamepad: List[Dict[str, Any]] = []
        self._last_gray_bg: Optional[np.ndarray] = None
        self._sampler: Optional[s360.HighRateBEVSampler] = None

    def start(self) -> None:
        st, res = s360._http_json(
            f"{self.base_url}/api/v3/clip/record",
            method="POST",
            body={"durationSec": float(self.max_dur_sec), "fps": 60, "label": self.label, "sampleMode": "audit", "stepMode": False},
            timeout=5.0,
        )
        if st != 200 or not res.get("ok"):
            raise RuntimeError(f"Failed to start native clip recording ({st}): {res}")
        self.clip_path_hint = str(res.get("clipPath") or "")
        self.t_rec_start = time.monotonic()
        self._sampler = s360.HighRateBEVSampler(self.base_url, self.t_rec_start, target_hz=28.0)
        self._sampler.start()
        print(f"[sandbox-probe] Recording started ({self.label}, max {self.max_dur_sec:.1f}s, 28Hz BEV sampler active)", flush=True)

    def t_rel(self) -> float:
        return round(time.monotonic() - self.t_rec_start, 3)

    def send_cmd(self, phase: str, lx: float = 0.0, ly: float = 0.0, rx: float = 0.0, ry: float = 0.0, duration: float = 0.0) -> None:
        self.raw_gamepad.append({
            "tRelSec": self.t_rel(),
            "wallTs": round(time.time(), 3),
            "phase": phase,
            "lx": round(lx, 3),
            "ly": round(ly, 3),
            "rx": round(rx, 3),
            "ry": round(ry, 3),
            "duration": round(duration, 3),
        })
        if duration <= 0.0:
            s360._http_json(f"{self.base_url}/api/control/release", method="POST", body={}, timeout=2.0)
        else:
            s360._http_json(
                f"{self.base_url}/api/control",
                method="POST",
                body={"lx": lx, "ly": ly, "rx": rx, "ry": ry, "r2": 0.0, "l2": 0.0, "duration": round(min(15.0, duration), 3)},
                timeout=2.0,
            )

    def poll(self, phase: str, measure_motion: bool = False) -> Tuple[Optional[Dict[str, Any]], float]:
        if self._sampler is not None:
            self._sampler.set_phase(phase)
        motion = -1.0
        if measure_motion:
            jpg = s360._http_bytes(f"{self.base_url}/api/frame.jpg", timeout=1.0)
            if jpg:
                arr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if arr is not None:
                    sm = cv2.resize(arr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                    # Mask center player & minimap so we measure true world motion!
                    roi = np.ones((90, 160), dtype=bool)
                    roi[:8, :] = False
                    roi[60:, :44] = False
                    roi[38:, 58:102] = False
                    if self._last_gray_bg is not None:
                        motion = float(np.mean(np.abs(sm[roi] - self._last_gray_bg[roi])))
                    self._last_gray_bg = sm
                    if self._sampler is not None and motion >= 0.0:
                        self._sampler.attach_ncc_or_motion(visualBgMotion=round(motion, 3))
        if self._sampler is not None:
            rec = self._sampler.latest()
            if rec is None:
                time.sleep(0.04)
                rec = self._sampler.latest()
            return rec, motion
        return None, motion

    def hold(self, phase: str, dur_sec: float) -> Tuple[float, float]:
        t0 = self.t_rel()
        self.send_cmd(phase, duration=0.0)
        t_end = time.monotonic() + dur_sec
        while time.monotonic() < t_end:
            self.poll(phase)
            time.sleep(0.15)
        return (t0, self.t_rel())

    def turn_by_deg(self, phase: str, delta_deg: float, rx_mag: float = DEFAULT_SPIN_RX) -> Tuple[float, float]:
        """Closed-loop camera yaw turn using live `BEV V3.6` `cumulativeYawDeg` (with calibrated time guard)."""
        t0 = self.t_rel()
        rec0, _ = self.poll(phase)
        cy0 = _safe_float((rec0 or {}).get("bev25cm", {}).get("cumulativeYawDeg"), float("nan"))
        has_cy = math.isfinite(cy0)
        sign = 1.0 if delta_deg >= 0 else -1.0
        target_abs = abs(delta_deg)
        est_sec = target_abs / EMPIRICAL_YAW_DEG_PER_SEC_RX072
        max_sec = min(14.0, est_sec * 1.45 + 0.6)
        print(f"  [{phase}] Turning {delta_deg:+.0f}° (rx={sign*rx_mag:+.2f}, est={est_sec:.2f}s, liveGyro={has_cy})...", flush=True)
        self.send_cmd(phase, rx=sign * rx_mag, duration=max_sec)
        t_start = time.monotonic()
        while (time.monotonic() - t_start) < max_sec:
            rec, _ = self.poll(phase)
            if has_cy and rec is not None:
                cy_now = _safe_float((rec.get("bev25cm") or {}).get("cumulativeYawDeg"), cy0)
                if abs(cy_now - cy0) >= max(8.0, target_abs - 3.5):
                    print(f"    -> closed-loop turn hit {abs(cy_now - cy0):.1f}° in {time.monotonic()-t_start:.2f}s", flush=True)
                    break
            elif (not has_cy) and (time.monotonic() - t_start) >= est_sec:
                break
            time.sleep(0.09)
        self.send_cmd(phase, duration=0.0)
        time.sleep(0.25)
        return (t0, self.t_rel())

    def walk_straight(
        self, phase: str, max_sec: float, ly_cmd: float = DEFAULT_WALK_LY_FWD, stop_on_contact: bool = True
    ) -> Tuple[Tuple[float, float], bool]:
        """Walk straight (`ly < 0` forward!) with optional early optical-stall contact detector."""
        self._last_gray_bg = None
        t0 = self.t_rel()
        print(f"  [{phase}] Walking straight (ly={ly_cmd:+.2f}, max={max_sec:.1f}s, contactStop={stop_on_contact})...", flush=True)
        self.send_cmd(phase, ly=ly_cmd, duration=max_sec)
        t_start = time.monotonic()
        stall_since: Optional[float] = None
        stopped_early = False
        while (time.monotonic() - t_start) < max_sec:
            rec, mot = self.poll(phase, measure_motion=True)
            el = time.monotonic() - t_start
            # Ignore first 0.75s walk startup inertia before checking visual contact stall
            if stop_on_contact and el >= 0.75 and mot >= 0.0:
                if mot < 1.85:
                    if stall_since is None:
                        stall_since = time.monotonic()
                    elif (time.monotonic() - stall_since) >= 0.55:
                        print(f"    -> EARLY CONTACT STALL detected @ {el:.2f}s (bgMotion={mot:.2f} < 1.85)!", flush=True)
                        stopped_early = True
                        break
                else:
                    stall_since = None
            time.sleep(0.14)
        self.send_cmd(phase, duration=0.0)
        time.sleep(0.20)
        return (t0, self.t_rel()), stopped_early

    def stop_and_export(self, meta: Dict[str, Any]) -> pathlib.Path:
        if self._sampler is not None:
            self.bev_records = self._sampler.stop()
            self._sampler = None
        s360._http_json(f"{self.base_url}/api/control/release", method="POST", body={}, timeout=2.0)
        st_stop, res_stop = s360._http_json(f"{self.base_url}/api/v3/clip/stop", method="POST", body={}, timeout=8.0)
        final_clip_path = str(res_stop.get("clipPath") or self.clip_path_hint)
        for _ in range(25):
            st_cs, cs = s360._http_json(f"{self.base_url}/api/v3/clip/status", method="GET", timeout=3.0)
            if st_cs == 200:
                if cs.get("lastClipPath"):
                    final_clip_path = str(cs["lastClipPath"])
                if not cs.get("recording") and not cs.get("isRecording"):
                    break
            time.sleep(0.3)

        src_mp4 = pathlib.Path(final_clip_path)
        src_dir = src_mp4 if src_mp4.is_dir() else src_mp4.parent
        src_mp4 = src_dir / "clip.mp4" if src_mp4.is_dir() else src_mp4
        if not src_mp4.exists():
            raise RuntimeError(f"Recorded clip.mp4 not found at {src_mp4} (stop={res_stop})")

        dst_mp4 = self.out_dir / "clip.mp4"
        shutil.copy2(src_mp4, dst_mp4)
        src_telem = src_dir / "telemetry.jsonl"
        if src_telem.exists():
            shutil.copy2(src_telem, self.out_dir / "telemetry.jsonl")
        if "sandbox_probe_" in src_dir.name and src_dir.parent.name == "clips_native":
            shutil.rmtree(src_dir, ignore_errors=True)

        with open(self.out_dir / "bev_grids.jsonl", "w", encoding="utf-8") as f:
            for r in self.bev_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(self.out_dir / "raw_gamepad.jsonl", "w", encoding="utf-8") as f:
            for r in self.raw_gamepad:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Extract 10 Hz 720p frames for repeatable offline Swift Metal replay!
        frames_dir = self.out_dir / "frames_10hz"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for old in frames_dir.glob("frame_*.jpg"):
            old.unlink()
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(dst_mp4), "-vf", "fps=10,scale=1280:720", "-q:v", "2", str(frames_dir / "frame_%04d.jpg")],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        extracted = sorted(frames_dir.glob("frame_*.jpg"))
        (frames_dir / "index.json").write_text(
            json.dumps({"fps": 10.0, "frames": [{"frame": p.name, "tSec": round(i * 0.1, 3)} for i, p in enumerate(extracted)]}, indent=2),
            encoding="utf-8",
        )
        meta["frames10HzCount"] = len(extracted)
        meta["bevGridSamples"] = len(self.bev_records)
        meta["capturedAtEpoch"] = round(time.time(), 2)
        (self.out_dir / "probe_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return self.out_dir


def run_live_360(args: argparse.Namespace) -> Dict[str, Any]:
    """Probe A (`#2194`): Standing `360°` spin directly on live deployed `BEV V3.6`."""
    out_dir = pathlib.Path(args.out_dir or (DEFAULT_OUT_ROOT / "live_v36_360")).resolve()
    cap_args = argparse.Namespace(
        slot=args.slot,
        base_url=args.base_url,
        out_dir=str(out_dir),
        rx=args.rx,
        pre_hold_sec=0.8,
        spin_sec=13.5,
        post_hold_sec=1.0,
        skip_load=args.skip_load,
    )
    rep = s360.run_capture(cap_args)
    # Also save explicitly named `live_v36_360_audit_sheet.png` + `live_v36_360_audit_metrics.json`
    rep = s360.run_verify(out_dir, replay_grids=None, out_sheet=out_dir / "live_v36_360_audit_sheet.png")
    return rep


def run_walk_scale_probe(args: argparse.Namespace) -> Dict[str, Any]:
    """Probe B (`#2194`): Physical distance-scale, contact closure & 180° rear-memory probe."""
    out_dir = pathlib.Path(args.out_dir or (DEFAULT_OUT_ROOT / "walk_scale_probe")).resolve()
    base_url = args.base_url.rstrip("/")
    _prepare_slot6_on_foot(base_url, int(args.slot), bool(args.skip_load))

    sess = _LiveProbeSession(base_url, out_dir, label=f"sandbox_probe_walk_slot{args.slot}_{int(time.time())}", max_dur_sec=28.0)
    sess.start()
    try:
        sess.hold("pre_hold", 0.8)
        if abs(float(args.start_heading_deg)) >= 5.0:
            sess.turn_by_deg("align_start", float(args.start_heading_deg), rx_mag=float(args.rx))
            sess.hold("aligned_hold", 0.5)
        w1, early_stop = sess.walk_straight("walk_fwd", max_sec=float(args.walk_sec), ly_cmd=float(args.walk_ly), stop_on_contact=True)
        sess.hold("contact_hold", 0.6)
        sess.turn_by_deg("turn_180", 180.0, rx_mag=float(args.rx))
        w2, _ = sess.walk_straight("walk_away", max_sec=2.5, ly_cmd=float(args.walk_ly), stop_on_contact=True)
        rear_hold = sess.hold("post_hold", 0.7)
    finally:
        s360._http_json(f"{base_url}/api/control/release", method="POST", body={}, timeout=2.0)

    sess.stop_and_export({
        "schemaVersion": 1,
        "probeKind": "walk",
        "slot": int(args.slot),
        "walkLy": float(args.walk_ly),
        "startHeadingDeg": float(args.start_heading_deg),
        "earlyContactStop": bool(early_stop),
        "walkWindows": [list(w1), list(w2)],
        "rearCheckWindow": list(rear_hold),
    })
    return analyze_probe_dir(out_dir, kind="walk")


def run_lot_loop(args: argparse.Namespace) -> Dict[str, Any]:
    """Complete Parking-Lot Multi-View Calibration Walk (`#2195`): Phase 1 `360°` + Phase 2 Closed-Loop Walk."""
    out_dir = pathlib.Path(args.out_dir or (DEFAULT_OUT_ROOT / "lot_loop_v36")).resolve()
    base_url = args.base_url.rstrip("/")

    # Phase 1: Standing `360°` spin at Slot 6 spawn (unless `--skip-phase1-360` set)
    spin_summary: Optional[Dict[str, Any]] = None
    if not args.skip_phase1_360:
        p1_dir = out_dir / "phase1_live_360"
        print("[sandbox-probe] === PHASE 1/2: Live 360° Standing Spin at Slot 6 ===", flush=True)
        p1_args = argparse.Namespace(
            slot=args.slot, base_url=base_url, out_dir=str(p1_dir), rx=args.rx, skip_load=args.skip_load
        )
        p1_rep = run_live_360(p1_args)
        spin_summary = {
            "yawIntegrationErrPct": p1_rep.get("yawIntegrationErrPct"),
            "visualGyroDeltaDeg": p1_rep.get("visualGyroDeltaDeg"),
            "retentionWithin12mPct": p1_rep.get("retentionWithin12mPct"),
            "rearStaticCells180": p1_rep.get("rearStaticCells180"),
            "openAsphaltFpPct": p1_rep.get("openAsphaltFpPct"),
            "auditSheetPng": p1_rep.get("auditSheetPng"),
        }
        # Fresh clean Slot 6 reload before Phase 2 so camera starts cleanly centered!
        _prepare_slot6_on_foot(base_url, int(args.slot), skip_load=False)
    else:
        _prepare_slot6_on_foot(base_url, int(args.slot), skip_load=bool(args.skip_load))

    print("[sandbox-probe] === PHASE 2/2: Closed-Loop Parking-Lot Calibration Walk ===", flush=True)
    leg_sec = float(args.leg_sec)
    sess = _LiveProbeSession(base_url, out_dir, label=f"sandbox_probe_lot_slot{args.slot}_{int(time.time())}", max_dur_sec=45.0)
    sess.start()
    walk_windows: List[List[float]] = []
    any_contact = False
    try:
        sess.hold("pre_hold", 0.6)
        # Rotate into open parking lot (`+90°` right at Slot 6 faces wide-open stall grid, cars & poles!)
        if abs(float(args.lot_entry_deg)) >= 5.0:
            sess.turn_by_deg("entry_turn", float(args.lot_entry_deg), rx_mag=float(args.rx))
            sess.hold("entry_hold", 0.4)
        for leg_i in range(4):
            w_win, hit_c = sess.walk_straight(f"lot_leg_{leg_i+1}", max_sec=leg_sec, ly_cmd=float(args.walk_ly), stop_on_contact=True)
            walk_windows.append(list(w_win))
            any_contact = any_contact or hit_c
            sess.turn_by_deg(f"lot_turn_{leg_i+1}", 90.0, rx_mag=float(args.rx))
        rear_win = sess.hold("post_hold", 0.7)
    finally:
        s360._http_json(f"{base_url}/api/control/release", method="POST", body={}, timeout=2.0)

    sess.stop_and_export({
        "schemaVersion": 1,
        "probeKind": "lot",
        "slot": int(args.slot),
        "walkLy": float(args.walk_ly),
        "lotEntryDeg": float(args.lot_entry_deg),
        "legSec": leg_sec,
        "earlyContactStop": any_contact,
        "walkWindows": walk_windows,
        "rearCheckWindow": list(rear_win),
        "phase1Spin360Summary": spin_summary,
    })
    return analyze_probe_dir(out_dir, kind="lot")


# ---------------------------------------------------------------------------
# 7. 100% Offline `--self-test` (Synthesizes Parking Lines, Cars, Poles & BEV V3.6!)
# ---------------------------------------------------------------------------
def _synthesize_parking_lot_frame(
    t_sec: float,
    ego_fwd_m: float,
    w: int = 1280,
    h: int = 720,
    true_vhor_frac: float = BEV_VHOR_NOM_FRAC,
) -> np.ndarray:
    """Render a crisp synthetic 720p parking lot with exact pinhole-projected painted stalls, red SUV, & utility poles!"""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    v_hor = int(round(true_vhor_frac * h))
    # Bright sky above horizon, dark matte asphalt below horizon
    img[:v_hor, :] = (210, 185, 145)
    img[v_hor:, :] = (58, 60, 64)

    fx = (w * 0.5) / math.tan(math.radians(BEV_HFOV_DEG * 0.5))
    fy = fx
    cx = (w - 1.0) * 0.5

    def proj(lat_m: float, fwd_m: float, height_m: float = 0.0) -> Optional[Tuple[int, int]]:
        z = (fwd_m - ego_fwd_m) + BEV_CAM_BEHIND_EGO_M
        if z <= 0.6:
            return None
        u = cx + fx * (lat_m / z)
        v = (true_vhor_frac * h) + fy * ((BEV_CAM_HEIGHT_M - height_m) / z)
        return (int(round(u)), int(round(v)))

    # 1) Parallel white painted parking lines (`lat = -4.5, -1.5, +1.5, +4.5m` running `fwd = 2..18m`) + cross bar
    for lm in (-4.5, -1.5, 1.5, 4.5):
        p0 = proj(lm, 2.0 + ego_fwd_m, 0.0)
        p1 = proj(lm, 16.0 + ego_fwd_m, 0.0)
        if p0 and p1:
            cv2.line(img, p0, p1, (238, 240, 244), 6, cv2.LINE_AA)
    p_c0 = proj(-4.5, 11.0, 0.0)
    p_c1 = proj(+4.5, 11.0, 0.0)
    if p_c0 and p_c1:
        cv2.line(img, p_c0, p_c1, (238, 240, 244), 5, cv2.LINE_AA)

    # 2) Two thin dark utility poles (`lat = -5.0m, fwd = 12.0m` & `lat = +5.2m, fwd = 14.0m`, height = 7m)
    for lm, fm in ((-5.0, 12.0), (5.2, 14.0)):
        pb = proj(lm, fm, 0.0)
        pt = proj(lm, fm, 7.5)
        if pb and pt:
            cv2.line(img, pt, pb, (28, 30, 34), 6, cv2.LINE_AA)

    # 3) Parked vivid red car at `(lat = +3.2m, fwd = 10.0m)` & blue car at `(lat = -3.4m, fwd = 13.0m)`
    for lm, fm, col in ((3.2, 10.0, (42, 46, 225)), (-3.4, 13.0, (215, 110, 40))):
        p_bl = proj(lm - 0.9, fm, 0.0)
        p_tr = proj(lm + 0.9, fm, 1.45)
        if p_bl and p_tr:
            x0, x1 = min(p_bl[0], p_tr[0]), max(p_bl[0], p_tr[0])
            y0, y1 = min(p_bl[1], p_tr[1]), max(p_bl[1], p_tr[1])
            if x1 > x0 + 15 and y1 > y0 + 15:
                cv2.rectangle(img, (x0, y0), (x1, y1), col, -1)
                cv2.rectangle(img, (x0, y0), (x1, y1), (20, 20, 24), 2)
                # Windshield stripe for edge density
                cv2.rectangle(img, (x0 + 8, y0 + 6), (x1 - 8, y0 + max(10, (y1 - y0) // 3)), (45, 50, 58), -1)

    return img


def _make_synthetic_bev_record(t_sec: float, ego_fwd_m: float, yaw_deg: float = 0.0, ego_spd: float = 1.6) -> Dict[str, Any]:
    """Synthesize a `112x64` `BEV V3.6` grid with anchored world obstacles (front wall @ `10m`, cars, & 1 of 2 poles)."""
    h, w = 112, 64
    g = np.full((h, w), 10, dtype=np.uint8)  # Open road
    row_fwd = np.concatenate([
        32.0 - (np.arange(48, dtype=np.float32) + 0.5) * 0.50,
        8.0 - (np.arange(48, dtype=np.float32) + 0.5) * 0.25,
        -4.0 - (np.arange(16, dtype=np.float32) + 0.5) * 0.50,
    ])
    col_lat = np.concatenate([
        -12.0 + (np.arange(8, dtype=np.float32) + 0.5) * 0.75,
        -6.0 + (np.arange(48, dtype=np.float32) + 0.5) * 0.25,
        6.0 + (np.arange(8, dtype=np.float32) + 0.5) * 0.75,
    ])

    def paint_box(lat0: float, lat1: float, fwd0_w: float, fwd1_w: float, code: int) -> None:
        f0 = fwd0_w - ego_fwd_m
        f1 = fwd1_w - ego_fwd_m
        m = (row_fwd[:, None] >= f0) & (row_fwd[:, None] <= f1) & (col_lat[None, :] >= lat0) & (col_lat[None, :] <= lat1)
        g[m] = code

    # World obstacles: front wall at `fwd=7.5m`, red car at `(+3.2, 10.0)`, blue car at `(-3.4, 13.0)`, pole #1 at `(-5.0, 12.0)`
    paint_box(-2.0, +2.0, 7.2, 8.2, 75)     # Front wall (static)
    paint_box(+2.3, +4.1, 9.2, 11.2, 75)    # Red car (static)
    paint_box(-4.3, -2.5, 12.2, 14.2, 120)  # Blue car (simulated dynamic smear!)
    paint_box(-5.3, -4.7, 11.7, 12.3, 75)   # Pole #1 (static; pole #2 intentionally missed!)
    paint_box(-2.5, +2.5, -2.5, -0.5, 75)   # Rear obstacle strictly behind ego at t=0 -> lands at `-9..-7m` in `-12..0m` rear memory!

    rear_mask = (row_fwd[:, None] < 0.0) & (g == 75)
    d_front = max(0.25, 7.2 - ego_fwd_m)
    return {
        "ok": True,
        "tRelSec": round(t_sec, 3),
        "gridH": 112,
        "gridW": 64,
        "fwdMaxM": 32.0,
        "fwdMinM": -12.0,
        "latHalfM": 12.0,
        "bevSubVersion": "3.6-persistent-360-selftest",
        "grid112x64Base64": base64.b64encode(g.tobytes()).decode("ascii"),
        "bev25cm": {
            "bevSubVersion": "3.6-persistent-360-selftest",
            "cumulativeYawDeg": round(yaw_deg, 2),
            "cmdArcClearM": round(d_front, 2),
            "egoSpeed": round(ego_spd, 2),
            "rearStaticCells": int(rear_mask.sum()),
            "bevGpuMs": 1.85,
        },
    }


def run_self_test() -> None:
    print("[sandbox-probe] Running 100% offline --self-test (ZERO PS5 calls!)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="ps5_sandbox_selftest_") as td:
        root = pathlib.Path(td)
        # Synthesize 4.5s straight walk (`ego_fwd: 0.0 -> 6.8m`, approaching wall at `7.2m`)
        mp4 = root / "clip.mp4"
        fps = 10.0
        vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
        grids: List[Dict[str, Any]] = []
        for i in range(46):
            t = i / fps
            ego_f = min(6.75, max(0.0, (t - 0.5) * 1.7))
            vw.write(_synthesize_parking_lot_frame(t, ego_f, true_vhor_frac=BEV_VHOR_NOM_FRAC))
            grids.append(_make_synthetic_bev_record(t, ego_f, yaw_deg=0.0, ego_spd=(1.7 if 0.5 <= t <= 4.4 else 0.0)))
        vw.release()
        with open(root / "bev_grids.jsonl", "w", encoding="utf-8") as f:
            for r in grids:
                f.write(json.dumps(r) + "\n")

        # 1) Test `walk` analysis + PNG rendering
        (root / "probe_meta.json").write_text(json.dumps({
            "probeKind": "walk",
            "earlyContactStop": True,
            "walkWindows": [[0.5, 4.4]],
            "rearCheckWindow": [4.0, 4.5],
        }), encoding="utf-8")
        w_rep = analyze_probe_dir(root, kind="walk")
        assert w_rep["initialBevDistM"] is not None and w_rep["initialBevDistM"] >= 6.5, f"Unexpected init dist: {w_rep}"
        assert w_rep["contactBevDistM"] is not None and w_rep["contactBevDistM"] <= 0.75, f"Unexpected contact dist: {w_rep}"
        assert w_rep["openAsphaltFpPct"] == 0.0, f"Unexpected asphalt FP: {w_rep}"
        assert w_rep["rearStaticCellsAfterTurn"] > 0, f"Rear memory missing: {w_rep}"
        assert (root / "walk_probe_audit_sheet.png").stat().st_size > 20_000

        # 2) Test `lot` analysis + Parking-Line Rectification + Pole/Car Recall + PNG rendering
        (root / "probe_meta.json").write_text(json.dumps({
            "probeKind": "lot",
            "earlyContactStop": False,
            "walkWindows": [[0.5, 4.2]],
            "phase1Spin360Summary": {"yawIntegrationErrPct": 1.09, "retentionWithin12mPct": 69.4},
        }), encoding="utf-8")
        l_rep = analyze_probe_dir(root, kind="lot")
        rect = l_rep["parkingLineRectification"]
        obj = l_rep["poleAndCarRecall"]
        assert rect["framesWithLines"] >= 2, f"Synthetic painted lines not detected: {rect}"
        assert rect["trapezoidConvergenceDeg"] is not None and rect["trapezoidConvergenceDeg"] <= 4.5, f"Parallel lines should rectify cleanly: {rect}"
        assert obj["polesVisualCount"] >= 2 and obj["polesBevStaticHit"] >= 1, f"Pole recall failed: {obj}"
        assert obj["carsVisualCount"] >= 2 and obj["carsBevStaticHit"] >= 1, f"Car recall failed: {obj}"
        assert (root / "lot_loop_audit_sheet.png").stat().st_size > 20_000

        # Persist preview PNGs in scratch for mandatory visual inspection!
        scratch = pathlib.Path("/Users/hsucw/.gemini/antigravity/brain/54795a42-8656-4a5d-8176-ffe5374e8515/scratch")
        scratch.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "walk_probe_audit_sheet.png", scratch / "selftest_walk_probe_audit_sheet.png")
        shutil.copy2(root / "lot_loop_audit_sheet.png", scratch / "selftest_lot_loop_audit_sheet.png")
        print(f"\n[SELF-TEST PASS] Walk + Lot-Loop physics lab verified 100%! Preview PNGs saved to {scratch}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="PS5 Sandbox Controllable 3D BEV Physics Lab (Read-Only Slot 6)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live-360", action="store_true", help="Probe A: Standing 360° spin on live deployed BEV V3.6")
    mode.add_argument("--walk-scale-probe", action="store_true", help="Probe B: Straight walk distance-scale + contact + 180° rear check")
    mode.add_argument("--lot-loop", action="store_true", help="Full Parking-Lot Multi-View Calibration Walk (Phase 1 360° + Phase 2 4-leg square)")
    mode.add_argument("--analyze", type=str, help="Re-run offline physics analysis & audit sheet on an existing probe directory")
    mode.add_argument("--self-test", action="store_true", help="100% offline synthetic self-test (ZERO PS5 calls)")

    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8766", help="Live PS5 AI Studio API URL")
    ap.add_argument("--slot", type=int, default=6, help="Read-only AI Save Slot (2..6 ONLY, default 6)")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory (never inside training datasets!)")
    ap.add_argument("--skip-load", action="store_true", help="Skip Slot 6 reload if already positioned on foot")
    ap.add_argument("--rx", type=float, default=DEFAULT_SPIN_RX, help="Camera turn right-stick magnitude (default 0.72)")
    ap.add_argument("--walk-ly", type=float, default=DEFAULT_WALK_LY_FWD, help="Left-stick Y for forward walk (negative=UP=forward, default -0.65)")
    ap.add_argument("--walk-sec", type=float, default=5.0, help="Max straight walk seconds for --walk-scale-probe (default 5.0)")
    ap.add_argument("--start-heading-deg", type=float, default=0.0, help="Initial yaw turn before --walk-scale-probe (default 0°)")
    ap.add_argument("--lot-entry-deg", type=float, default=90.0, help="Initial yaw turn into open parking lot for --lot-loop (default +90°)")
    ap.add_argument("--leg-sec", type=float, default=3.6, help="Seconds per straight leg in --lot-loop 4-leg square (default 3.6s)")
    ap.add_argument("--skip-phase1-360", action="store_true", help="In --lot-loop, skip Phase 1 standing 360° spin")
    ap.add_argument("--kind", type=str, default="auto", choices=("auto", "walk", "lot"), help="Probe kind for --analyze")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.analyze:
        analyze_probe_dir(pathlib.Path(args.analyze), kind=args.kind)
    elif args.live_360:
        run_live_360(args)
    elif args.walk_scale_probe:
        run_walk_scale_probe(args)
    elif args.lot_loop:
        run_lot_loop(args)


if __name__ == "__main__":
    main()
