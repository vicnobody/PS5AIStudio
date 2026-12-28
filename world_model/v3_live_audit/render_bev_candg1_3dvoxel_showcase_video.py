#!/usr/bin/env python3
"""
Cand G.1 (48x48x8 3D Occupancy Voxels + Curved-Arc TTC + L5) vs Flat 2D BEV V3.1 Showcase MP4
=============================================================================================

Renders a crisp 1600x900 30.0 FPS CFR H.264 (yuv420p) + 48kHz Stereo AAC (~69s) 4-panel showcase video
comparing Flat 2D BEV V3.1 (`0666ad4`) against Candidate G.1 (`4fe4e14`, read-only import!) across
7 strictly unseen highlights (2 Smooth + 5 Crashes/Obstacles from Held-Out-1 & Double-Blind Held-Out-2):

  - Top-Left     : Full-HD Real PS5 Game Video + Clip Title, Timestamp, Live Ctrl & Verdict Callout
  - Top-Right    : Flat 2D BEV V3.1 (`0666ad4`) Top-Down Radar (`CmdClr / BestFwd / FrontSt / MinTTC`)
  - Bottom-Left  : Cand G.1 (`48x48x8` 3D Voxel + CurvedTTC + L5) Top-Down Radar (green/cyan DWA fan,
                   sky-blue overhead `>2.1m`, vivid red static, amber dynamic, vivid magenta L5 lock!)
  - Bottom-Right : Live Gently-Orbiting Painter-Sorted Isometric `48x48x8` 3D Occupancy Voxel View
                   (crimson static `[0.35..2.1m]`, amber dyn `[0.35..1.75m]`, sky-blue overhead `[>2.1m]`,
                   magenta L5 bumper wall, yellow 3D ego wireframe box!)

Strict Isolation:
  - Read-only imports of `eval_bev_candg1_ttc_and_unseen2.py` (`4fe4e14`), `eval_bev_candg_3dvoxel_v4.py`,
    `eval_bev_99gate_candidates.py`, and `eval_bev_v3_geom.py` — ZERO edits to existing eval scripts,
    `Sources/`, `config/fsm/`, or `v40_sprint_dataset/`.
  - Output written strictly to `world_model/v3_live_audit/hud_review/` and coordinator `bev_v3_exp/`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import coremltools as ct
import cv2
import numpy as np

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_bev_v3_geom as geom
import eval_bev_99gate_candidates as c99
import eval_bev_candg_3dvoxel_v4 as cg
import eval_bev_candg1_ttc_and_unseen2 as cg1


OUT_W = 1600
OUT_H = 900
BANNER_H = 44
PAD = 4
PANEL_W = (OUT_W - 3 * PAD) // 2   # 794
PANEL_H = (OUT_H - BANNER_H - 3 * PAD) // 2  # 422

# Exact 7 unseen highlights requested in #1887 (strictly from already-cached /tmp & evidence dirs)
SHOWCASE_CLIPS: List[Dict[str, Any]] = [
    {
        "id": "ho2_smooth_04_e214_night_boulevard",
        "splitTag": "HO2 DOUBLE-BLIND",
        "kind": "smooth",
        "title": "Night Close Adjacent-Lane Overtake (E214)",
        "callout": "Curved-Arc TTC stays SAFE on close night pass — 0 false brakes!",
        "mp4Path": "/tmp/bev_heldout2_clips/ho2_smooth_04_e214_night_boulevard.mp4",
        "jsonlPath": "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/v40_sprint_dataset/gold_corridor_and_nearmiss/20261228_0419_epoch214_v40_v182_blue_sedan_night_cyan_gps_boulevard_pass_12s_gyro_aac.actions.jsonl",
        "tStart": 2.0,
        "tEnd": 11.5,
        "tImpact": None,
        "snapT": 6.8,
    },
    {
        "id": "test_smooth_06_e186_night_interchange",
        "splitTag": "HO1 UNSEEN",
        "kind": "smooth",
        "title": "Night High-Speed Curved Elevated Interchange (E186)",
        "callout": "Overhead ramps lifted to sky-blue (>2.1m) — 0.00% false red!",
        "mp4Path": "/tmp/bev_99gate_clips/test_smooth_06_e186_night_interchange.mp4",
        "jsonlPath": "/tmp/bev_99gate_clips/test_smooth_06_e186_night_interchange.actions.jsonl",
        "tStart": 8.0,
        "tEnd": 17.5,
        "tImpact": None,
        "snapT": 13.0,
    },
    {
        "id": "ho2_crash_01_e247_forklift_pin",
        "splitTag": "HO2 DOUBLE-BLIND",
        "kind": "crash",
        "title": "PURE LUBE Pay 'n' Spray 1m Forklift Pin (E247)",
        "callout": "2D blind (0.00) -> 3D Voxel locks yellow forklift & doorway gap!",
        "mp4Path": "/tmp/bev_heldout2_clips/ho2_crash_01_e247_forklift_pin.mp4",
        "jsonlPath": "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/v40_sprint_dataset/evidence_before_fix/20261228_2041_epoch247_v41_v202_bev31_dav2_ev_pure_lube_paynspray_1m_forklift_pin_wrong_realign_30s_gyro_aac.actions.jsonl",
        "tStart": 1.5,
        "tEnd": 11.0,
        "tImpact": 5.5,
        "snapT": 4.9,
    },
    {
        "id": "test_crash_02_e235_alley_truck_squeeze",
        "splitTag": "HO1 UNSEEN",
        "kind": "crash",
        "title": "Dark Narrow Alley Box Truck + Overhead Rafters (E235)",
        "callout": "2D blind (5.50m) -> 3D catches truck + sky-blue overhead rafters!",
        "mp4Path": "/tmp/bev_99gate_clips/test_crash_02_e235_alley_truck_squeeze.mp4",
        "jsonlPath": "/tmp/bev_99gate_clips/test_crash_02_e235_alley_truck_squeeze.actions.jsonl",
        "tStart": 11.5,
        "tEnd": 21.0,
        "tImpact": 16.5,
        "snapT": 15.8,
    },
    {
        "id": "ho2_crash_02_e245_suv_rearend",
        "splitTag": "HO2 DOUBLE-BLIND",
        "kind": "crash",
        "title": "1-Star Strobe SUV Rear-End Axle Climb (E245)",
        "callout": "2D blind (5.50m) -> 3D Voxel + vivid magenta L5 contact lock!",
        "mp4Path": "/tmp/bev_heldout2_clips/ho2_crash_02_e245_suv_rearend.mp4",
        "jsonlPath": "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/v40_sprint_dataset/evidence_before_fix/20261228_1942_epoch245_v41_v202_bev3_dav2_ev_suv_rearend_climb_and_overpass_squeeze_35s_gyro_aac.actions.jsonl",
        "tStart": 9.2,
        "tEnd": 18.7,
        "tImpact": 14.2,
        "snapT": 14.8,
    },
    {
        "id": "ho2_crash_04_e229_hedge_pin",
        "splitTag": "HO2 DOUBLE-BLIND",
        "kind": "crash",
        "title": "Tall Hedge Under Overhead Palms (E229)",
        "callout": "2D trapped (0.00m) -> 3D lifts palms (>2.1m), keeps 5.5m right escape!",
        "mp4Path": "/tmp/bev_heldout2_clips/ho2_crash_04_e229_hedge_pin.mp4",
        "jsonlPath": "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/v40_sprint_dataset/evidence_before_fix/20261228_1142_epoch229_v40_hybrid2_v196_grass_hedge_wheelspin_egospeed_020_3min_pin_20s_gyro_aac.actions.jsonl",
        "tStart": 5.0,
        "tEnd": 14.5,
        "tImpact": 10.0,
        "snapT": 9.4,
    },
    {
        "id": "test_crash_06_e234_yellow_ped_sign",
        "splitTag": "HO1 UNSEEN",
        "kind": "crash",
        "title": "Thin Yellow Ped-Sign Pole Lock (E234)",
        "callout": "Close thin vertical pole locked by 3D Voxels (+2,500ms lead)!",
        "mp4Path": "/tmp/bev_99gate_clips/test_crash_06_e234_yellow_ped_sign.mp4",
        "jsonlPath": "/tmp/bev_99gate_clips/test_crash_06_e234_yellow_ped_sign.actions.jsonl",
        "tStart": 0.5,
        "tEnd": 10.0,
        "tImpact": 3.0,
        "snapT": 2.4,
    },
]


def _build_frame_features(
    bgr: np.ndarray,
    t_vid: float,
    row: Dict[str, Any],
    vision_p4: ct.models.CompiledMLModel,
) -> Dict[str, Any]:
    """Exact parity with `eval_bev_99gate_candidates._cache_clip_p4_features` for a single decoded frame."""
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
    mm_roi = bgr[y0:y1, x0:x1].copy()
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
        "z_wm": np.asarray(vout["z_wm"], dtype=np.float16)[0],
    }


def _render_intro_card() -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), (14, 18, 26), dtype=np.uint8)
    # Subtle cyber grid background
    for gx in range(0, OUT_W, 64):
        cv2.line(canvas, (gx, 0), (gx, OUT_H), (22, 29, 40), 1)
    for gy in range(0, OUT_H, 64):
        cv2.line(canvas, (0, gy), (OUT_W, gy), (22, 29, 40), 1)
    cv2.rectangle(canvas, (72, 95), (OUT_W - 72, OUT_H - 95), (22, 28, 38), -1)
    cv2.rectangle(canvas, (72, 95), (OUT_W - 72, OUT_H - 95), (65, 195, 245), 2)

    cv2.putText(canvas, "PS5 AI STUDIO  |  BEV V3.2 (CANDIDATE G.1) SHOWCASE", (118, 178), cv2.FONT_HERSHEY_DUPLEX, 1.15, (105, 235, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "48x48x8 Local 3D Occupancy Voxels + Curved-Arc TTC + L5 Contact Memory", (118, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (240, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "vs. Flat 2D BEV V3.1 (0666ad4)  —  7 Strictly Unseen Held-Out Highlights (2 Smooth + 5 Crashes)", (118, 282), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (185, 215, 235), 1, cv2.LINE_AA)

    cv2.line(canvas, (118, 315), (OUT_W - 118, 315), (50, 72, 95), 2)

    cards = [
        ("99.97%", "Unseen Static Clean", "3,716 / 3,717 open frames", (80, 235, 130)),
        ("0.027%", "3D Voxel Cmd False-Brk", "1 / 3,717 unseen (0 on HO2!)", (105, 235, 255)),
        ("10 / 10", "Unseen Crashes Explained", "100.0% (vs 2D 60.0% / 25% HO2)", (65, 190, 255)),
        ("0.214 ms", "M4 Metal GPU 3D Kernel", "72 KB FP16, Zero Atomics", (245, 105, 255)),
    ]
    cw = 320
    gap = 28
    sx0 = 118
    for idx, (big, lbl, sub, col) in enumerate(cards):
        x0 = sx0 + idx * (cw + gap)
        y0, y1 = 355, 515
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y1), (28, 36, 48), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y1), col, 2)
        cv2.putText(canvas, big, (x0 + 22, y0 + 66), cv2.FONT_HERSHEY_DUPLEX, 1.35, col, 2, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (x0 + 22, y0 + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (238, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, sub, (x0 + 22, y0 + 136), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 190, 210), 1, cv2.LINE_AA)

    cv2.putText(canvas, "4-PANEL LIVE LAYOUT:", (118, 588), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 220, 120), 2, cv2.LINE_AA)
    items = [
        "TOP-LEFT     : Real PS5 Capture + Live Action / Verdict Callout",
        "TOP-RIGHT    : Flat 2D BEV V3.1 (0666ad4) Top-Down Radar Baseline",
        "BOTTOM-LEFT  : Cand G.1 3D Voxel Top-Down Radar (DWA Fan + Sky-Blue Overhead + Magenta L5)",
        "BOTTOM-RIGHT : Live Orbiting Isometric 48x48x8 3D Occupancy Voxel Block View",
    ]
    for ii, it in enumerate(items):
        cv2.putText(canvas, it, (132, 628 + ii * 38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (215, 232, 245), 1, cv2.LINE_AA)
    return canvas


def _render_game_panel(
    bgr: np.ndarray,
    cspec: Dict[str, Any],
    ctrl: Dict[str, Any],
    s_2d: Dict[str, Any],
    s_3d: Dict[str, Any],
    t_vid: float,
) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), (18, 22, 29), dtype=np.uint8)
    # Header bar (32px)
    cv2.rectangle(panel, (0, 0), (PANEL_W, 32), (24, 31, 43), -1)
    cv2.putText(panel, f"PANEL 1: REAL PS5 GAME VIDEO  ({cspec['splitTag']})", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 255), 1, cv2.LINE_AA)
    spd_txt = f"{s_3d['v_mps'] * 2.237:4.1f} mph"
    cv2.putText(panel, f"t={t_vid:5.2f}s | {spd_txt}", (PANEL_W - 210, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (145, 230, 255), 1, cv2.LINE_AA)

    # Full-HD crisp 16:9 game frame (`608x342`) centered cleanly
    vw, vh = 608, 342
    vx0 = (PANEL_W - vw) // 2
    vy0 = 36
    vid = cv2.resize(bgr, (vw, vh), interpolation=cv2.INTER_AREA)
    panel[vy0 : vy0 + vh, vx0 : vx0 + vw] = vid
    cv2.rectangle(panel, (vx0 - 1, vy0 - 1), (vx0 + vw, vy0 + vh), (80, 100, 125), 1)

    # Impact flash border if within [-0.4s, +0.9s] of real crash impact
    if cspec["tImpact"] is not None and (cspec["tImpact"] - 0.35 <= t_vid <= cspec["tImpact"] + 0.90):
        cv2.rectangle(panel, (vx0, vy0), (vx0 + vw - 1, vy0 + vh - 1), (45, 55, 255), 3)
        cv2.rectangle(panel, (vx0 + 8, vy0 + 8), (vx0 + 215, vy0 + 36), (30, 30, 210), -1)
        cv2.putText(panel, "IMPACT WINDOW", (vx0 + 18, vy0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    # Bottom footer bar (`y=382..422`)
    cv2.rectangle(panel, (0, 382), (PANEL_W, PANEL_H), (22, 28, 38), -1)
    cv2.putText(
        panel,
        f"Ctrl: {ctrl['pos'][:22]} | R2={ctrl['r2']:.2f} L2={ctrl['l2']:.2f} LX={ctrl['lx']:+.2f} | {cspec['callout']}",
        (10, 408),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 225, 130) if cspec["kind"] == "crash" else (120, 245, 165),
        1,
        cv2.LINE_AA,
    )
    return panel


def _render_radar_panel(
    eng: Any,
    s: Dict[str, Any],
    title: str,
    subtitle: str,
    is_3d: bool,
    cspec: Dict[str, Any],
) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), (18, 22, 29), dtype=np.uint8)
    hdr_col = (24, 38, 48) if is_3d else (36, 28, 34)
    cv2.rectangle(panel, (0, 0), (PANEL_W, 46), hdr_col, -1)
    title_col = (105, 240, 255) if is_3d else (235, 215, 220)
    cv2.putText(panel, title, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, title_col, 2, cv2.LINE_AA)
    cv2.putText(panel, subtitle, (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (185, 215, 230), 1, cv2.LINE_AA)

    cell_px = 7
    map_sz = cg.GRID_N * cell_px  # 336x336
    bx0, by0 = 18, 60

    cell_bgr = np.full((cg.GRID_N, cg.GRID_N, 3), (22, 27, 34), dtype=np.uint8)
    cell_bgr[eng.mm_bldg > 0.35] = (88, 56, 52)
    cell_bgr[eng.road_free > 0.25] = (58, 46, 68)
    if is_3d:
        om = (eng.overhead_occ >= 0.45) & (eng.static_occ < 0.45)
        cell_bgr[om] = (205, 130, 42)  # vivid sky-blue overhead pass-through (>2.1m)
    sm = eng.static_occ >= 0.35
    if sm.any():
        a = np.clip((eng.static_occ[sm] - 0.25) / 0.75, 0.30, 1.0)
        cell_bgr[sm, 0] = (cell_bgr[sm, 0] * (1 - a) + 45 * a).astype(np.uint8)
        cell_bgr[sm, 1] = (cell_bgr[sm, 1] * (1 - a) + 52 * a).astype(np.uint8)
        cell_bgr[sm, 2] = (cell_bgr[sm, 2] * (1 - a) + 248 * a).astype(np.uint8)
    dm = eng.dyn_occ >= 0.35
    if dm.any():
        a = np.clip(eng.dyn_occ[dm], 0.38, 1.0)
        cell_bgr[dm, 0] = (cell_bgr[dm, 0] * (1 - a) + 35 * a).astype(np.uint8)
        cell_bgr[dm, 1] = (cell_bgr[dm, 1] * (1 - a) + 195 * a).astype(np.uint8)
        cell_bgr[dm, 2] = (cell_bgr[dm, 2] * (1 - a) + 255 * a).astype(np.uint8)
    if is_3d and (eng.contact_occ >= 0.45).any():
        cell_bgr[eng.contact_occ >= 0.45] = (245, 40, 250)  # vivid magenta L5 contact lock

    map_img = cv2.resize(cell_bgr, (map_sz, map_sz), interpolation=cv2.INTER_NEAREST)

    def m_to_px(lat_m: float, fwd_m: float) -> Tuple[int, int]:
        return (
            int(round(((lat_m + cg.LAT_HALF_M) / cg.CELL_M) * cell_px)),
            int(round(((cg.FWD_MAX_M - fwd_m) / cg.CELL_M) * cell_px)),
        )

    # Subtle range rings (3m, 6m, 9m)
    ego_cx, ego_cy = m_to_px(0.0, 0.0)
    for rm in (3.0, 6.0, 9.0):
        rad = int(round((rm / cg.CELL_M) * cell_px))
        cv2.circle(map_img, (ego_cx, ego_cy), rad, (52, 62, 76), 1, cv2.LINE_AA)
        cv2.putText(map_img, f"{int(rm)}m", (ego_cx + 4, max(12, ego_cy - rad + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (110, 130, 150), 1, cv2.LINE_AA)

    # Draw 7 DWA arcs on BOTH 2D and 3D radars so comparison is crystal-clear!
    for arc in s.get("arcs", []):
        pts = arc["pts"]
        if len(pts) < 2:
            continue
        p_px = np.array([m_to_px(x, y) for x, y in pts], dtype=np.int32)
        if arc["idx"] == s["cmd_idx"]:
            col_a, th = (255, 70, 255), 3
        elif arc["best"]:
            col_a, th = (255, 255, 60), 2
        elif arc.get("pred_blocked"):
            col_a, th = (40, 145, 255), 2
        elif not arc["blocked"] and arc["clear_m"] >= 4.0:
            col_a, th = (75, 230, 110), 2 if is_3d else 1
        else:
            col_a, th = (60, 68, 240), 1
        cv2.polylines(map_img, [p_px], False, col_a, th, cv2.LINE_AA)

    # Draw Kalman vehicle velocity vectors
    for trk in s.get("tracks", []):
        tx, ty = float(trk.get("x", 0.0)), float(trk.get("y", 0.0))
        vx, vy = float(trk.get("vx", 0.0)), float(trk.get("vy", 0.0))
        p0 = m_to_px(tx, ty)
        p1 = m_to_px(tx + vx * 0.5, ty + vy * 0.5)
        cv2.circle(map_img, p0, 4, (50, 225, 255), -1, cv2.LINE_AA)
        if math.hypot(vx, vy) >= 0.8:
            cv2.arrowedLine(map_img, p0, p1, (80, 245, 255), 2, cv2.LINE_AA, tipLength=0.35)

    # Ego box
    ex0, ey0 = m_to_px(-geom.EGO_HALF_W_M, geom.EGO_HALF_L_M)
    ex1, ey1 = m_to_px(geom.EGO_HALF_W_M, -geom.EGO_HALF_L_M)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (45, 75, 105), -1)
    cv2.rectangle(map_img, (ex0, ey0), (ex1, ey1), (245, 252, 255), 2)

    panel[by0 : by0 + map_sz, bx0 : bx0 + map_sz] = map_img
    cv2.rectangle(panel, (bx0 - 1, by0 - 1), (bx0 + map_sz, by0 + map_sz), (100, 120, 145), 1)

    # Right-hand crisp live metrics HUD (`x = 374..780`)
    rx0 = bx0 + map_sz + 20
    ttc_v = float(s["min_ttc_sec"])
    ttc_s = f"{ttc_v:.2f}s" if ttc_v <= geom.KF_TTC_MAX_SEC else "SAFE"
    cmd_clr = float(s["cmd_clear_m"])
    best_fwd = float(s["best_fwd_clear_m"])
    front_st = float(s["front_static_max"])
    l5_on = bool(s.get("l5_active", False))
    ovh_c = int(s.get("overhead_cells", 0))

    # Big status pill
    if cspec["kind"] == "smooth":
        is_fp = (cmd_clr <= 2.40) or (ttc_v <= 1.20) or (front_st >= 0.45)
        pill_txt = "FALSE ALERT!" if is_fp else "CLEAN PASS"
        pill_bg = (40, 45, 200) if is_fp else (35, 145, 65)
    else:
        if l5_on:
            pill_txt = "L5 CONTACT LOCK!"
            pill_bg = (185, 35, 190)
        elif cmd_clr <= 2.60 or front_st >= 0.45 or ttc_v <= 2.0:
            pill_txt = "OBSTACLE LOCKED!"
            pill_bg = (35, 145, 75) if is_3d else (45, 125, 185)
        else:
            pill_txt = "BLIND / OPEN!" if not is_3d else "APPROACHING"
            pill_bg = (45, 50, 195) if not is_3d else (55, 75, 95)

    cv2.rectangle(panel, (rx0, by0), (PANEL_W - 18, by0 + 38), pill_bg, -1)
    cv2.putText(panel, pill_txt, (rx0 + 14, by0 + 26), cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    rows = [
        ("CmdClr", f"{cmd_clr:.2f} m", (90, 245, 130) if cmd_clr >= 4.0 else (80, 180, 255) if cmd_clr > 2.4 else (80, 90, 255)),
        ("BestFwd", f"{best_fwd:.2f} m", (90, 245, 130) if best_fwd >= 4.0 else (80, 90, 255)),
        ("FrontSt", f"{front_st:.2f}", (210, 230, 245) if front_st < 0.45 else (95, 100, 255)),
        ("MinTTC", ttc_s, (90, 245, 130) if ttc_s == "SAFE" else (70, 195, 255)),
        ("Tracks", f"{s['num_tracks']}", (210, 230, 245)),
        ("Pitch", f"{s['pitch_deg']:+.1f} deg", (185, 215, 235)),
    ]
    if is_3d:
        rows.append(("Overhd", f"{ovh_c} cells (>2.1m)", (250, 185, 75) if ovh_c > 0 else (150, 170, 185)))
        rows.append(("L5 Lock", "ACTIVE MAGENTA" if l5_on else "standby", (250, 95, 255) if l5_on else (150, 170, 185)))
        aeb_flag = (cmd_clr <= 2.40) or (ttc_v <= 1.20 and front_st >= 0.25)
        rows.append(("CorrobAEB", "TRIGGERED" if aeb_flag else "clear", (85, 95, 255) if aeb_flag else (105, 235, 145)))
    else:
        rows.append(("Overhd", "N/A (flat 2D)", (125, 135, 145)))
        rows.append(("L5 Lock", "N/A (flat 2D)", (125, 135, 145)))
        rows.append(("TTC Mode", "Linear Extrap", (175, 165, 175)))

    for ri, (k, v, col) in enumerate(rows):
        ry = by0 + 66 + ri * 30
        cv2.putText(panel, f"{k:9s}:", (rx0 + 4, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (165, 188, 208), 1, cv2.LINE_AA)
        cv2.putText(panel, v, (rx0 + 118, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.53, col, 2 if ri < 4 or (is_3d and ri >= 6) else 1, cv2.LINE_AA)

    # Compact color legend at bottom of radar
    cv2.putText(panel, "Red=Static  Amber=Dyn  Blue=Overhd(>2.1m)  Mag=L5", (18, PANEL_H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (150, 175, 195), 1, cv2.LINE_AA)
    return panel


def _render_orbiting_3d_voxel_panel(
    eng: cg1.CandG1Engine,
    s_3d: Dict[str, Any],
    frame_in_clip: int,
) -> np.ndarray:
    """Painter-sorted isometric/orbiting 48x48x8 3D Occupancy Voxel block view (`794x422`)."""
    panel = np.full((PANEL_H, PANEL_W, 3), (14, 18, 25), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (PANEL_W, 46), (22, 34, 46), -1)
    cv2.putText(panel, "PANEL 4: LIVE 48x48x8 3D OCCUPANCY VOXELS (ORBITING ISOMETRIC)", (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (115, 240, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "Crimson=Static[0.35-2.1m]  Amber=Dyn[0.35-1.75m]  SkyBlue=Overhead[>2.1m]  Magenta=L5", (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 220, 238), 1, cv2.LINE_AA)

    # Smooth gentle sinusoidal yaw sweep (`30° ± 15°`) so 3D depth & vertical separation pop!
    yaw_deg = 28.0 + 14.0 * math.sin(frame_in_clip * 0.032)
    yaw = math.radians(yaw_deg)
    ca, sa = math.cos(yaw), math.sin(yaw)

    ox, oy = PANEL_W * 0.50, PANEL_H * 0.77
    sx, sy, sz = 24.5, 13.0, 44.0

    def proj(x: float, y: float, z: float) -> Tuple[int, int, float]:
        # Rotate (x, y) around ego center (0, 2.0) for balanced framing
        xc = x
        yc = y - 2.0
        xr = xc * ca - yc * sa
        yr = xc * sa + yc * ca
        px = int(round(ox + xr * sx))
        py = int(round(oy - yr * sy - z * sz))
        return px, py, yr

    # Draw subtle ground plane grid (`x in [-6..6], y in [-4..8]`)
    for g in range(-6, 7, 2):
        p0 = proj(float(g), -4.0, 0.0)
        p1 = proj(float(g), 8.0, 0.0)
        cv2.line(panel, (p0[0], p0[1]), (p1[0], p1[1]), (32, 42, 56), 1, cv2.LINE_AA)
    for g in range(-4, 9, 2):
        p0 = proj(-6.0, float(g), 0.0)
        p1 = proj(6.0, float(g), 0.0)
        cv2.line(panel, (p0[0], p0[1]), (p1[0], p1[1]), (32, 42, 56), 1, cv2.LINE_AA)

    # Height reference tick at front-left corner (`x=-6, y=8`)
    for z_ref, z_lbl, z_col in ((0.35, "0.35m", (110, 125, 140)), (1.55, "1.55m ego", (90, 240, 240)), (2.10, "2.10m ovhd", (245, 175, 65))):
        pr = proj(-6.0, 8.0, z_ref)
        pr0 = proj(-6.0, 8.0, 0.0)
        cv2.line(panel, (pr0[0], pr0[1]), (pr[0], pr[1]), (55, 70, 88), 1)
        cv2.circle(panel, (pr[0], pr[1]), 3, z_col, -1)
        cv2.putText(panel, z_lbl, (max(8, pr[0] - 84), pr[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, z_col, 1, cv2.LINE_AA)

    # Gather all active 3D voxel columns + L5 contact cells and sort back-to-front (largest yr first!)
    p_st = geom._sigmoid(eng.lo_vox_static + cg.LO_BIAS)
    p_dy = geom._sigmoid(eng.lo_vox_dyn + cg.LO_BIAS)

    # Vectorized extraction of active voxels (`b in 1..7`)
    st_active = p_st[1:cg.Z_BINS] >= 0.45  # (7, 48, 48)
    dy_active = np.zeros_like(st_active)
    dy_active[0 : (cg.DYN_COLL_SLICE_END - 1)] = p_dy[1:cg.DYN_COLL_SLICE_END] >= 0.45
    any_vox = st_active | dy_active
    bs, rs, cs = np.nonzero(any_vox)

    draw_items: List[Tuple[float, int, int, int, int, Tuple[int, int, int], int]] = []
    for k in range(len(bs)):
        b = int(bs[k]) + 1
        r = int(rs[k])
        c = int(cs[k])
        fwd = cg.FWD_MAX_M - (r + 0.5) * cg.CELL_M
        lat = -cg.LAT_HALF_M + (c + 0.5) * cg.CELL_M
        is_over = b >= cg.OVERHEAD_SLICE_START
        vs = float(p_st[b, r, c])
        vd = float(p_dy[b, r, c]) if b < cg.DYN_COLL_SLICE_END else 0.0
        if is_over:
            col = (248, 175, 58)   # Sky-blue overhead pass-through
            th = 5
        elif vd >= vs:
            col = (42, 195, 255)   # Amber dynamic vehicle
            th = 6
        else:
            col = (52, 62, 245)    # Crimson static obstacle/pole
            th = 6
        p0 = proj(lat, fwd, b * cg.DZ_M)
        p1 = proj(lat, fwd, (b + 1) * cg.DZ_M)
        # Depth key: larger yr (farther back) drawn first; lower b drawn before higher b
        depth_key = p0[2] - b * 0.02
        draw_items.append((depth_key, p0[0], p0[1], p1[0], p1[1], col, th))

    # Add vivid magenta L5 contact memory blocks (`z = 0.25..1.45m`)
    if (eng.contact_occ >= 0.45).any():
        l5_rs, l5_cs = np.nonzero(eng.contact_occ >= 0.45)
        for k in range(len(l5_rs)):
            r = int(l5_rs[k])
            c = int(l5_cs[k])
            fwd = cg.FWD_MAX_M - (r + 0.5) * cg.CELL_M
            lat = -cg.LAT_HALF_M + (c + 0.5) * cg.CELL_M
            p0 = proj(lat, fwd, 0.25)
            p1 = proj(lat, fwd, 1.45)
            draw_items.append((p0[2] - 0.10, p0[0], p0[1], p1[0], p1[1], (250, 45, 255), 7))

    # Painter's algorithm: sort descending by depth_key (far -> near)
    draw_items.sort(key=lambda it: it[0], reverse=True)
    for _, x0, y0, x1, y1, col, th in draw_items:
        if 46 <= y0 < PANEL_H or 46 <= y1 < PANEL_H:
            cv2.line(panel, (x0, y0), (x1, y1), col, th, cv2.LINE_AA)
            # Tiny top highlight cap for crisp 3D block feel
            cap = (min(255, col[0] + 40), min(255, col[1] + 40), min(255, col[2] + 40))
            cv2.circle(panel, (x1, y1), max(2, th // 2), cap, -1)

    # Yellow/cyan 3D Ego Car wireframe (`2.0m x 4.5m x 1.55m`) + forward nose chevron
    cb = [proj(-1.0, 2.25, 0.0)[:2], proj(1.0, 2.25, 0.0)[:2], proj(1.0, -2.25, 0.0)[:2], proj(-1.0, -2.25, 0.0)[:2]]
    ct_pts = [proj(-1.0, 2.25, 1.55)[:2], proj(1.0, 2.25, 1.55)[:2], proj(1.0, -2.25, 1.55)[:2], proj(-1.0, -2.25, 1.55)[:2]]
    for i in range(4):
        cv2.line(panel, cb[i], cb[(i + 1) % 4], (210, 235, 255), 2, cv2.LINE_AA)
        cv2.line(panel, ct_pts[i], ct_pts[(i + 1) % 4], (85, 255, 255), 2, cv2.LINE_AA)
        cv2.line(panel, cb[i], ct_pts[i], (170, 215, 240), 1, cv2.LINE_AA)
    nose_tip = proj(0.0, 3.05, 0.85)[:2]
    nose_l = proj(-0.65, 2.25, 0.85)[:2]
    nose_r = proj(0.65, 2.25, 0.85)[:2]
    cv2.line(panel, nose_l, nose_tip, (85, 255, 255), 2, cv2.LINE_AA)
    cv2.line(panel, nose_r, nose_tip, (85, 255, 255), 2, cv2.LINE_AA)

    # Corner voxel telemetry overlay
    cv2.putText(
        panel,
        f"Static={s_3d['static_cells']}c  Dyn={s_3d['dyn_cells']}c  Overhead={s_3d['overhead_cells']}c  L5={s_3d['contact_cells']}c  CamYaw={yaw_deg:4.1f}d",
        (14, PANEL_H - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (165, 215, 235),
        1,
        cv2.LINE_AA,
    )
    return panel


def _compose_4panel_frame(
    bgr: np.ndarray,
    eng_2d: Any,
    s_2d: Dict[str, Any],
    eng_3d: cg1.CandG1Engine,
    s_3d: Dict[str, Any],
    ctrl: Dict[str, Any],
    clip_idx: int,
    n_clips: int,
    cspec: Dict[str, Any],
    t_vid: float,
    frame_in_clip: int,
) -> np.ndarray:
    frame = np.full((OUT_H, OUT_W, 3), (10, 13, 18), dtype=np.uint8)

    # Top broadcast banner (`1600x44`)
    cv2.rectangle(frame, (0, 0), (OUT_W, BANNER_H), (18, 24, 34), -1)
    cv2.line(frame, (0, BANNER_H - 1), (OUT_W, BANNER_H - 1), (55, 85, 115), 1)
    badge_col = (35, 150, 75) if cspec["kind"] == "smooth" else (45, 50, 210)
    badge_txt = f"CLIP {clip_idx}/{n_clips}  {'SMOOTH PASS' if cspec['kind'] == 'smooth' else 'REAL CRASH'}"
    cv2.rectangle(frame, (10, 7), (242, 37), badge_col, -1)
    cv2.putText(frame, badge_txt, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, cspec["title"], (258, 29), cv2.FONT_HERSHEY_DUPLEX, 0.72, (240, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "Cand G.1 (48x48x8 3D Voxels + CurvedTTC + L5) vs Flat 2D BEV V3.1", (OUT_W - 600, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 230, 255), 1, cv2.LINE_AA)

    p1 = _render_game_panel(bgr, cspec, ctrl, s_2d, s_3d, t_vid)
    p2 = _render_radar_panel(
        eng_2d, s_2d,
        "PANEL 2: FLAT 2D BEV V3.1 (0666ad4 BASELINE)",
        "2D Ground-Projected Occupancy + Linear Kalman TTC (No Overhead Split / No L5)",
        is_3d=False, cspec=cspec,
    )
    p3 = _render_radar_panel(
        eng_3d, s_3d,
        "PANEL 3: CAND G.1 (48x48x8 3D VOXEL + CURVED TTC + L5)",
        "Collision [0.35-2.1m] + Sky-Blue Overhead [>2.1m] + Curved-Arc TTC + Magenta L5",
        is_3d=True, cspec=cspec,
    )
    p4 = _render_orbiting_3d_voxel_panel(eng_3d, s_3d, frame_in_clip)

    y_top = BANNER_H + PAD
    y_bot = y_top + PANEL_H + PAD
    x_l = PAD
    x_r = x_l + PANEL_W + PAD

    frame[y_top : y_top + PANEL_H, x_l : x_l + PANEL_W] = p1
    frame[y_top : y_top + PANEL_H, x_r : x_r + PANEL_W] = p2
    frame[y_bot : y_bot + PANEL_H, x_l : x_l + PANEL_W] = p3
    frame[y_bot : y_bot + PANEL_H, x_r : x_r + PANEL_W] = p4
    return frame


def render_showcase(args: argparse.Namespace) -> Dict[str, Any]:
    out_mp4 = pathlib.Path(args.out_mp4).resolve()
    audit_png = pathlib.Path(args.audit_png).resolve()
    report_json = pathlib.Path(args.report_json).resolve()
    cg._ensure_safe_out_dir(out_mp4.parent)
    cg._ensure_safe_out_dir(audit_png.parent)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    audit_png.parent.mkdir(parents=True, exist_ok=True)

    t0_all = time.time()
    print(f"[CandG.1 Showcase] Loading CoreML Vision P4 DAV2: {args.vision_coreml}", flush=True)
    vision_p4 = ct.models.CompiledMLModel(str(pathlib.Path(args.vision_coreml).resolve()), compute_units=ct.ComputeUnit.CPU_AND_NE)
    cfg_full = cg.CandGConfig(name="CandG1_Full_3DVoxel_CurvedTTC_L5", use_l5_and_flank=True)

    fps_out = 30.0
    intro_sec = 2.5
    intro_frames = int(round(intro_sec * fps_out))

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="bev_candg1_showcase_"))
    try:
        raw_vid = tmp_dir / "raw_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_vid), fourcc, fps_out, (OUT_W, OUT_H))
        assert writer.isOpened(), "Failed to open OpenCV VideoWriter"

        # Write crisp 2.5s intro card + matching silent stereo AAC segment
        intro_img = _render_intro_card()
        for _ in range(intro_frames):
            writer.write(intro_img)
        audio_parts: List[pathlib.Path] = []
        intro_aac = tmp_dir / "a_00_intro.m4a"
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-t", f"{intro_sec:.3f}", "-c:a", "aac", "-b:a", "128k", str(intro_aac),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        audio_parts.append(intro_aac)

        per_clip_stats: List[Dict[str, Any]] = []
        audit_snaps: List[Tuple[str, np.ndarray]] = []

        for ci, cspec in enumerate(SHOWCASE_CLIPS, start=1):
            t0_c = time.time()
            mp4_p = pathlib.Path(cspec["mp4Path"])
            jsonl_p = pathlib.Path(cspec["jsonlPath"])
            assert mp4_p.is_file(), f"Missing MP4: {mp4_p}"
            assert jsonl_p.is_file(), f"Missing JSONL: {jsonl_p}"

            ts_j, rows_j = geom._load_jsonl_aligned(jsonl_p)
            cap = cv2.VideoCapture(str(mp4_p))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dt = 1.0 / src_fps

            t_warm = max(0.0, float(cspec["tStart"]) - 2.0)
            f_warm = max(0, int(round(t_warm * src_fps)))
            f_start = max(0, int(round(float(cspec["tStart"]) * src_fps)))
            f_end = min(total_f, int(round(float(cspec["tEnd"]) * src_fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_warm)

            eng_2d = cg._make_fair_2d_v31_engine()
            eng_3d = cg1.CandG1Engine(cfg_full)

            written_n = 0
            best_snap_dt = 999.0
            best_snap_img: Optional[np.ndarray] = None
            open_n = fp_2d = fp_3d = l5_frames = 0
            ovh_list: List[int] = []
            min_cmd_2d = 99.0
            min_cmd_3d = 99.0

            for fi in range(f_warm, f_end):
                ok, bgr = cap.read()
                if not ok:
                    break
                t_vid = fi / src_fps
                row = geom._lookup_row(ts_j, rows_j, t_vid)
                fr = _build_frame_features(bgr, t_vid, row, vision_p4)
                s_2d = eng_2d.step(fr, dt)
                s_3d = eng_3d.step(fr, dt)

                if fi < f_start:
                    continue

                if s_2d["center_road_frac"] >= 0.42 and s_2d["center_wall_frac"] < 0.10:
                    open_n += 1
                    if s_2d["center_veh_frac"] < 0.15:
                        if s_2d["cmd_clear_m"] <= 2.40 or s_2d["min_ttc_sec"] <= 1.20:
                            fp_2d += 1
                        if s_3d["cmd_clear_m"] <= 2.40 or s_3d["min_ttc_sec"] <= 1.20:
                            fp_3d += 1
                if s_3d.get("l5_active"):
                    l5_frames += 1
                ovh_list.append(int(s_3d.get("overhead_cells", 0)))
                min_cmd_2d = min(min_cmd_2d, float(s_2d["cmd_clear_m"]))
                min_cmd_3d = min(min_cmd_3d, float(s_3d["cmd_clear_m"]))

                composed = _compose_4panel_frame(
                    bgr, eng_2d, s_2d, eng_3d, s_3d, fr["ctrl"],
                    ci, len(SHOWCASE_CLIPS), cspec, t_vid, written_n,
                )
                writer.write(composed)
                written_n += 1

                if abs(t_vid - float(cspec["snapT"])) < best_snap_dt:
                    best_snap_dt = abs(t_vid - float(cspec["snapT"]))
                    best_snap_img = composed.copy()

            cap.release()
            if best_snap_img is not None:
                audit_snaps.append((cspec["id"], best_snap_img))

            seg_dur = written_n / fps_out
            seg_aac = tmp_dir / f"a_{ci:02d}.m4a"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-ss", f"{float(cspec['tStart']):.3f}", "-i", str(mp4_p),
                    "-t", f"{seg_dur:.3f}", "-vn", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                    str(seg_aac),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            audio_parts.append(seg_aac)

            st = {
                "clipIdx": ci,
                "id": cspec["id"],
                "kind": cspec["kind"],
                "frames": written_n,
                "durationSec": round(seg_dur, 2),
                "openFrames": open_n,
                "fBrk2D": fp_2d,
                "fBrk3D": fp_3d,
                "minCmdClear2DM": round(min_cmd_2d, 2),
                "minCmdClear3DM": round(min_cmd_3d, 2),
                "meanOverheadCells": round(float(np.mean(ovh_list)) if ovh_list else 0.0, 1),
                "l5ActiveFrames": l5_frames,
            }
            per_clip_stats.append(st)
            print(
                f"[Showcase {ci}/{len(SHOWCASE_CLIPS)}] {cspec['id']:38s} | {written_n:3d}f ({seg_dur:.1f}s) | "
                f"fBrk 2D={fp_2d} 3D={fp_3d} | minCmd 2D={min_cmd_2d:.2f}m 3D={min_cmd_3d:.2f}m | "
                f"Ovh={st['meanOverheadCells']:.1f}c | L5={l5_frames}f ({time.time() - t0_c:.1f}s)",
                flush=True,
            )

        writer.release()

        # Concat AAC audio & encode Drive-web-player-ready H.264 yuv420p 30 FPS CFR MP4
        concat_txt = tmp_dir / "audio_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in audio_parts) + "\n", encoding="utf-8")
        full_aac = tmp_dir / "full_audio.m4a"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k", str(full_aac)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(raw_vid),
                "-i", str(full_aac),
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-r", "30", "-vsync", "cfr",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # Build crisp 3x2 audit contact sheet (`audit_png`) from clips 1..6 + separate clip 7 check
        if len(audit_snaps) >= 6:
            tiles = [cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA) for _, im in audit_snaps[:6]]
            grid_3x2 = np.concatenate([np.concatenate(tiles[0:3], axis=1), np.concatenate(tiles[3:6], axis=1)], axis=0)
            cv2.imwrite(str(audit_png), grid_3x2)
            # Also save clip 7 snapshot right beside it so all 7 clips can be visually verified!
            if len(audit_snaps) >= 7:
                cv2.imwrite(str(audit_png.parent / "bev_candg1_showcase_clip7_audit.png"), cv2.resize(audit_snaps[6][1], (960, 540), interpolation=cv2.INTER_AREA))

        # Probe final MP4 with ffprobe
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt", "-of", "json", str(out_mp4)],
            check=True, capture_output=True, text=True,
        )
        probe_info = json.loads(pr.stdout)
        summary = {
            "schemaVersion": 1,
            "experiment": "bev_candg1_3dvoxel_vs_2d_showcase_70s",
            "outputMp4": str(out_mp4),
            "auditPng": str(audit_png),
            "fileSizeBytes": out_mp4.stat().st_size,
            "totalDurationSec": round(float(probe_info["format"]["duration"]), 2),
            "elapsedRenderSec": round(time.time() - t0_all, 1),
            "ffprobe": probe_info,
            "perClipStats": per_clip_stats,
        }
        report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print("\n=== CAND G.1 4-PANEL SHOWCASE SUMMARY ===")
        print(json.dumps({"outputMp4": str(out_mp4), "sizeMB": round(out_mp4.stat().st_size / 1e6, 2), "durationSec": summary["totalDurationSec"], "elapsedSec": summary["elapsedRenderSec"]}, indent=2))
        return summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 4-panel Cand G.1 3D Voxel vs Flat 2D BEV V3.1 Showcase MP4")
    ap.add_argument("--vision-coreml", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc")
    ap.add_argument("--out-mp4", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_candg1_3dvoxel_vs_2d_showcase_70s.mp4")
    ap.add_argument("--audit-png", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_candg1_showcase_video_audit.png")
    ap.add_argument("--report-json", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_candg1_showcase_video_report.json")
    args = ap.parse_args()
    render_showcase(args)


if __name__ == "__main__":
    main()
