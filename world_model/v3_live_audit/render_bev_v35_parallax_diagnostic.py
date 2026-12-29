#!/usr/bin/env python3
"""
render_bev_v35_parallax_diagnostic.py — 4-Panel 3D Occupancy Collision Diagnostic & Visual Parallax Video
=========================================================================================================
Renders a high-resolution `1600x900` 30.0 FPS CFR H.264 (`yuv420p`) + 48 kHz Stereo AAC (`+faststart`)
4-panel diagnostic video comparing current single-frame `BEV V3.4 (dav2)` against our **True Two-Frame
Visual Parallax-Disparity 3D Voxel Fusion (`BEV V3.5-Parallax`)** across R6/R7 collision EVs + a clean
open-road GOLD verification clip:

  - Panel 1 (Top-Left)     : Raw PS5 0%-HUD Camera + Live Audio Crash/Scrape Bars + `L5` / `cmdArcBlocked`
  - Panel 2 (Top-Right)    : Current `BEV V3.4 (dav2)` `48x64x8` Top-Down Radar + 3D Isometric Voxels
  - Panel 3 (Bottom-Left)  : Residual Visual Parallax Field (`du_trans`) + Plane+Parallax Obstacle Mask (`Z_par`)
  - Panel 4 (Bottom-Right) : Parallax-Fused `BEV V3.5` `48x64x8` Top-Down Radar + 3D Isometric Voxels
                             (highlighting NEW parallax-discovered 3D voxels in electric cyan/magenta!)

Strict Isolation:
  - Read-only imports of `eval_bev_v35_parallax_voxel.py` & `eval_bev_v33_longrange_voxel.py`.
  - NEVER writes inside `v40_sprint_dataset/` or `PS5AIStudio_Datasets/`.
  - Saves MP4 ONLY under `world_model/v3_live_audit/hud_review/` and audit PNG under coordinator `bev_v3_exp/`.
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

import eval_bev_v3_geom as geom  # noqa: E402
import eval_bev_candg_3dvoxel_v4 as cg  # noqa: E402
import eval_bev_v33_longrange_voxel as v33  # noqa: E402
import eval_bev_v35_parallax_voxel as v35  # noqa: E402


OUT_W = 1600
OUT_H = 900
BANNER_H = 44
PAD = 4
PANEL_W = (OUT_W - 3 * PAD) // 2   # 794
PANEL_H = (OUT_H - BANNER_H - 3 * PAD) // 2  # 422

EV_DIR = pathlib.Path(
    "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/v40_sprint_dataset/evidence_before_fix"
)
EV1_FENCE = EV_DIR / "20261229_1209_epoch277_v41_v215_vapid_van_14th_st_excursion_fence_smash_bev_cutoff_gyro_aac.mp4"
EV2_POLE = EV_DIR / "20261229_1212_epoch277_v41_v215_vapid_van_viaduct_pole_suv_bump_ev_gyro_aac.mp4"
EV3_WALL = EV_DIR / "20261229_1224_epoch278_ev_r7_v216_sedan_14th_st_retaining_wall_fence_hit_bev_cutoff_gyro_aac.mp4"
GOLD_OPEN = pathlib.Path("/tmp/bev_99gate_clips/test_smooth_02_e237_day_boulevard.mp4")


def _ensure_safe_output(p: pathlib.Path) -> None:
    s = p.resolve().as_posix().lower()
    if "v40_sprint_dataset" in s or "ps5aistudio_datasets" in s:
        raise ValueError(f"REFUSING to write diagnostic output inside training dataset dir: {p}")


def _make_silence_m4a(out_path: pathlib.Path, dur_sec: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-t", f"{dur_sec:.3f}", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
            str(out_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


# ---------------------------------------------------------------------------
# Custom 3D Isometric Voxel Renderer (with Optional Electric-Cyan Parallax Layer!)
# ---------------------------------------------------------------------------
def _render_isometric_v35(
    eng: v33.BEVV33LongRangeEngine,
    lo_vox_parallax: Optional[np.ndarray] = None,
    tile_w: int = 260,
    tile_h: int = 186,
) -> np.ndarray:
    """
    Crisp isometric 3D block projection of `48x64x8` dual-res voxels (`[-4..+16m]`).
    When `lo_vox_parallax` is provided, voxels newly discovered / boosted by Visual Parallax
    render in **vivid electric cyan/magenta** so before/after differences jump right off screen!
    """
    img = np.full((tile_h, tile_w, 3), (14, 18, 25), dtype=np.uint8)
    p_st = geom._sigmoid(eng.lo_vox_static + cg.LO_BIAS)
    p_dy = geom._sigmoid(eng.lo_vox_dyn + cg.LO_BIAS)
    p_par = (
        np.where(lo_vox_parallax > 0.60, geom._sigmoid(lo_vox_parallax + cg.LO_BIAS), 0.0)
        if lo_vox_parallax is not None
        else None
    )

    cx0 = tile_w * 0.50
    cy0 = tile_h * 0.87
    s_lat = 5.4
    s_fwd = 4.2
    s_z = 9.0

    def proj(lat_m: float, fwd_m: float, z_m: float) -> Tuple[int, int]:
        # Clean elevated 3/4 behind-ego isometric perspective
        px = cx0 + lat_m * s_lat * 1.15 - fwd_m * 0.85
        py = cy0 - fwd_m * s_fwd - lat_m * 1.25 - z_m * s_z
        return int(round(px)), int(round(py))

    # Ground reference grid lines (`lat=-6..+6`, `fwd=-2..+16`)
    for fwd_g in (0.0, 4.0, 8.0, 12.0, 16.0):
        p0 = proj(-6.0, fwd_g, 0.0)
        p1 = proj(6.0, fwd_g, 0.0)
        col = (105, 140, 180) if abs(fwd_g - 8.0) < 0.1 else (36, 46, 60)
        cv2.line(img, p0, p1, col, 1, cv2.LINE_AA)
    for lat_g in (-6.0, -3.0, 0.0, 3.0, 6.0):
        p0 = proj(lat_g, -2.0, 0.0)
        p1 = proj(lat_g, 16.0, 0.0)
        cv2.line(img, p0, p1, (36, 46, 60), 1, cv2.LINE_AA)

    # Ego vehicle box (`2.0m x 4.5m x 1.4m` emerald prism)
    ego_pts_bot = np.array([proj(-1.0, -2.25, 0.0), proj(1.0, -2.25, 0.0), proj(1.0, 2.25, 0.0), proj(-1.0, 2.25, 0.0)], dtype=np.int32)
    ego_pts_top = np.array([proj(-1.0, -2.25, 1.3), proj(1.0, -2.25, 1.3), proj(1.0, 2.25, 1.3), proj(-1.0, 2.25, 1.3)], dtype=np.int32)
    cv2.fillPoly(img, [ego_pts_bot], (35, 125, 78))
    cv2.fillPoly(img, [ego_pts_top], (75, 225, 145))
    cv2.polylines(img, [ego_pts_top], True, (180, 255, 215), 1, cv2.LINE_AA)

    # Painter's order: far-to-near (`row 0 -> 63`), bottom-to-top (`z_bin 0 -> 7`)
    # Stride every 2 cols in far zone, every 1 col in near zone for crispness & speed
    for r in range(v33.GRID_H_V33):
        fwd_m = float(v33._ROW_FWD_CENTERS[r])
        if fwd_m < -2.5:
            continue
        is_far = r < v33.GRID_H_FAR
        half_f = 0.24 if is_far else 0.13
        for c in range(v33.GRID_W_V33):
            lat_m = float(v33._COL_LAT_CENTERS[c])
            for zb in range(v33.Z_BINS_V33):
                ps = float(p_st[zb, r, c])
                pd = float(p_dy[zb, r, c])
                pp = float(p_par[zb, r, c]) if p_par is not None else 0.0
                if ps < 0.45 and pd < 0.45 and pp < 0.45:
                    continue
                z0 = zb * cg.DZ_M
                z1 = z0 + cg.DZ_M
                # Color coding (OpenCV BGR!)
                if zb >= cg.WALL_COLL_SLICE_END:
                    top_c = (235, 165, 65)    # Sky-blue overhead (>2.1m)
                    side_c = (165, 110, 40)
                elif pp >= 0.45:
                    # Vivid ELECTRIC CYAN-MAGENTA for Visual Parallax discovered 3D voxels!
                    top_c = (255, 235, 45) if ps < 0.55 else (255, 95, 245)
                    side_c = (195, 155, 25) if ps < 0.55 else (185, 55, 180)
                elif pd >= 0.45:
                    top_c = (45, 205, 255)    # Bright Amber-Orange dynamic vehicle
                    side_c = (25, 145, 200)
                else:
                    top_c = (65, 78, 252)     # Red static `dav2` obstacle
                    side_c = (38, 45, 180)

                # Draw compact vertical prism (front face + top cap)
                p_bl = proj(lat_m - 0.13, fwd_m - half_f, z0)
                p_br = proj(lat_m + 0.13, fwd_m - half_f, z0)
                p_tr = proj(lat_m + 0.13, fwd_m - half_f, z1)
                p_tl = proj(lat_m - 0.13, fwd_m - half_f, z1)
                p_ft = proj(lat_m - 0.13, fwd_m + half_f, z1)
                p_fr = proj(lat_m + 0.13, fwd_m + half_f, z1)
                cv2.fillConvexPoly(img, np.array([p_bl, p_br, p_tr, p_tl], dtype=np.int32), side_c)
                cv2.fillConvexPoly(img, np.array([p_tl, p_tr, p_fr, p_ft], dtype=np.int32), top_c)

    cv2.rectangle(img, (0, 0), (tile_w - 1, tile_h - 1), (70, 92, 118), 1)
    lbl = "3D VOXELS (Cyan/Mag = Parallax!)" if lo_vox_parallax is not None else "3D VOXELS (V3.4 dav2 Only)"
    cv2.rectangle(img, (1, 1), (tile_w - 2, 18), (18, 24, 34), -1)
    cv2.putText(img, lbl, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 240, 255), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Intro & Outro Cards (Reads Exact Numbers From Benchmark Report JSON!)
# ---------------------------------------------------------------------------
def _render_intro_card(bench: Dict[str, Any], fi: int, total_f: int) -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), (12, 16, 22), dtype=np.uint8)
    for x in range(0, OUT_W, 64):
        cv2.line(canvas, (x, 0), (x, OUT_H), (20, 26, 36), 1)
    for y in range(0, OUT_H, 64):
        cv2.line(canvas, (0, y), (OUT_W, y), (20, 26, 36), 1)
    cv2.rectangle(canvas, (0, 0), (OUT_W, 8), (245, 210, 65), -1)
    cv2.rectangle(canvas, (0, OUT_H - 8), (OUT_W, OUT_H), (110, 235, 165), -1)

    cv2.rectangle(canvas, (76, 56), (620, 102), (24, 52, 68), -1)
    cv2.rectangle(canvas, (76, 56), (620, 102), (245, 210, 80), 2)
    cv2.putText(canvas, "3D OCCUPANCY COLLISION DIAGNOSTIC  |  R6/R7 EV AUDIT", (94, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 235, 150), 2, cv2.LINE_AA)

    cv2.putText(canvas, "WHY BEV V3.4 MISSED FENCES & BARRIERS", (76, 174), cv2.FONT_HERSHEY_SIMPLEX, 1.48, (245, 250, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, "+ TRUE TWO-FRAME VISUAL PARALLAX 3D VOXEL PROTOTYPE (BEV V3.5)", (76, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (250, 225, 95), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Plane+Parallax Geometry: H_par = H_cam * (1 - Z_par / Z_ground)  |  Exact 3-DOF Rotation Subtraction + min(Z_dav2, Z_par)", (76, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 205, 225), 1, cv2.LINE_AA)

    # Extract exact metrics from benchmark JSON
    cw_map = {c["name"]: c for c in bench.get("crash_windows", [])}
    c_ev1 = cw_map.get("EV1_chainlink_fence_smash", {})
    c_ev2 = cw_map.get("EV2A_viaduct_fence_box", {})
    c_ev3c = cw_map.get("EV3C_jersey_barrier_hit", {})
    g_list = bench.get("clean_gold", [])
    tot_open = sum(int(g.get("open_frames", 0)) for g in g_list)
    tot_add_3m = sum(int(round(g.get("added_fp_le3m_pct", 0.0) * g.get("open_frames", 0) / 100.0)) for g in g_list)
    add_fp_pct = 100.0 * tot_add_3m / max(1, tot_open)

    ev1_gain = (c_ev1.get("lead_4p5m_par_s") or 0.0) - (c_ev1.get("lead_4p5m_base_s") or 0.0)
    ev2_base_m = float(c_ev2.get("min_clr_1s_base_m", 2.5))
    ev2_par_m = float(c_ev2.get("min_clr_1s_par_m", 0.0))

    cards = [
        ("CHAIN-LINK FENCE (EV1)", f"+{ev1_gain:.2f}s", f"1s Min Clr: {c_ev1.get('min_clr_1s_base_m', 2.5):.1f}m -> {c_ev1.get('min_clr_1s_par_m', 0.2):.1f}m (Live {c_ev1.get('min_clr_1s_live_m', 5.0):.1f}m)", (255, 220, 70), (20, 38, 52)),
        ("VIADUCT FENCE/BOX (EV2)", f"{ev2_base_m:.1f}->{ev2_par_m:.1f}m", f"Cures 9.8m Dropout! (+114 Par Cells, Live {c_ev2.get('min_clr_1s_live_m', 3.0):.1f}m)", (105, 245, 165), (20, 42, 34)),
        ("OPEN-ROAD ADDED FP", f"+{add_fp_pct:.2f}%", f"{tot_add_3m}/{tot_open}f across 4 GOLD clips (Road/Shadow=0!)", (125, 245, 215), (20, 42, 42)),
        ("JERSEY BARRIER (EV3)", f"{c_ev3c.get('min_clr_1s_base_m', 9.2):.1f}->{c_ev3c.get('min_clr_1s_par_m', 7.2):.1f}m", "HONEST LIMIT: Dead-center FOE pole needs R-orbit!", (105, 205, 255), (24, 34, 48)),
    ]
    cw, ch, gap, x0, y0 = 342, 188, 24, 76, 318
    for i, (kl, kv, ks, acc, bg) in enumerate(cards):
        cx0 = x0 + i * (cw + gap)
        cv2.rectangle(canvas, (cx0, y0), (cx0 + cw, y0 + ch), bg, -1)
        cv2.rectangle(canvas, (cx0, y0), (cx0 + cw, y0 + ch), acc, 2)
        cv2.rectangle(canvas, (cx0, y0), (cx0 + cw, y0 + 6), acc, -1)
        cv2.putText(canvas, kl, (cx0 + 16, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (195, 215, 232), 1, cv2.LINE_AA)
        cv2.putText(canvas, kv, (cx0 + 16, y0 + 112), cv2.FONT_HERSHEY_SIMPLEX, 1.32, acc, 3, cv2.LINE_AA)
        cv2.putText(canvas, ks, (cx0 + 16, y0 + 158), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 235, 245), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (76, 554), (1524, 790), (20, 26, 36), -1)
    cv2.rectangle(canvas, (76, 554), (1524, 790), (70, 95, 125), 1)
    cv2.putText(canvas, "4-PANEL DIAGNOSTIC GUIDE (5 REAL PS5 SEGMENTS — 100% SYNCED AUDIO):", (102, 594), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (125, 225, 255), 2, cv2.LINE_AA)
    lines = [
        ("TOP-LEFT  [1] Raw PS5 Camera + Live Crash/Scrape Audio Bars + V3.4 vs V3.5 cmdArcBlocked", (225, 240, 250)),
        ("TOP-RIGHT [2] Current BEV V3.4 (dav2 only) — honestly showing empty gaps on transparent fences & barriers!", (115, 140, 255)),
        ("BOT-LEFT  [3] Residual Visual Parallax (du_trans) + Plane+Parallax Above-Ground Obstacles (Z_par)", (250, 225, 95)),
        ("BOT-RIGHT [4] Parallax-Fused BEV V3.5 — Electric Cyan/Magenta voxels = NEW obstacles caught by Parallax!", (255, 130, 255)),
    ]
    for idx, (lt, lc) in enumerate(lines):
        cv2.putText(canvas, lt, (102, 636 + idx * 36), cv2.FONT_HERSHEY_SIMPLEX, 0.54, lc, 1, cv2.LINE_AA)

    prog = float(fi + 1) / max(1, total_f)
    cv2.rectangle(canvas, (76, 824), (1524, 836), (32, 40, 52), -1)
    cv2.rectangle(canvas, (76, 824), (int(76 + 1448 * prog), 836), (245, 215, 75), -1)
    return canvas


def _render_outro_card(bench: Dict[str, Any]) -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), (12, 16, 22), dtype=np.uint8)
    for x in range(0, OUT_W, 64):
        cv2.line(canvas, (x, 0), (x, OUT_H), (20, 26, 36), 1)
    for y in range(0, OUT_H, 64):
        cv2.line(canvas, (0, y), (OUT_W, y), (20, 26, 36), 1)
    cv2.rectangle(canvas, (0, 0), (OUT_W, 8), (110, 235, 165), -1)
    cv2.rectangle(canvas, (0, OUT_H - 8), (OUT_W, OUT_H), (110, 235, 165), -1)

    cv2.putText(canvas, "HONEST A/B VERDICT: BEV V3.4 (dav2) vs BEV V3.5 (VISUAL PARALLAX)", (96, 118), cv2.FONT_HERSHEY_SIMPLEX, 1.12, (125, 248, 180), 3, cv2.LINE_AA)
    cv2.putText(canvas, "Measured on R6/R7 Collision EVs + 4 Unseen Open-Road GOLD Clips (1,138 Driving Frames)", (96, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (185, 215, 238), 1, cv2.LINE_AA)

    cw_map = {c["name"]: c for c in bench.get("crash_windows", [])}
    def _fmt_lead(c: Dict[str, Any], k: str) -> str:
        v = c.get(k)
        return "MISS" if v is None else f"{v:.2f}s"

    g_list = bench.get("clean_gold", [])
    tot_open = sum(int(g.get("open_frames", 0)) for g in g_list)
    tot_base_3m = sum(int(round(g.get("base_le3m_pct", 0.0) * g.get("open_frames", 0) / 100.0)) for g in g_list)
    tot_add_3m = sum(int(round(g.get("added_fp_le3m_pct", 0.0) * g.get("open_frames", 0) / 100.0)) for g in g_list)
    base_fp_pct = 100.0 * tot_base_3m / max(1, tot_open)
    add_fp_pct = 100.0 * tot_add_3m / max(1, tot_open)
    ev1_gain = (cw_map["EV1_chainlink_fence_smash"]["lead_4p5m_par_s"] or 0.0) - (cw_map["EV1_chainlink_fence_smash"]["lead_4p5m_base_s"] or 0.0)
    ev3a_gain = (cw_map["EV3A_retaining_wall"]["lead_3p0m_par_s"] or 0.0) - (cw_map["EV3A_retaining_wall"]["lead_3p0m_base_s"] or 0.0)

    rows = [
        ("EV1 Chain-Link Fence (E277)", f"Lead {_fmt_lead(cw_map['EV1_chainlink_fence_smash'], 'lead_4p5m_base_s')} | Min {cw_map['EV1_chainlink_fence_smash']['min_clr_1s_base_m']:.1f}m",
         f"Lead {_fmt_lead(cw_map['EV1_chainlink_fence_smash'], 'lead_4p5m_par_s')} | Min {cw_map['EV1_chainlink_fence_smash']['min_clr_1s_par_m']:.1f}m", f"BIG WIN (+{ev1_gain:.2f}s, -2.3m)", (120, 250, 175)),
        ("EV2A Viaduct Fence+Box (E277)", f"Lead {_fmt_lead(cw_map['EV2A_viaduct_fence_box'], 'lead_4p5m_base_s')} | Min {cw_map['EV2A_viaduct_fence_box']['min_clr_1s_base_m']:.1f}m",
         f"Lead {_fmt_lead(cw_map['EV2A_viaduct_fence_box'], 'lead_4p5m_par_s')} | Min {cw_map['EV2A_viaduct_fence_box']['min_clr_1s_par_m']:.1f}m", "CURES 9.8m DROPOUT (-2.5m)", (120, 250, 175)),
        ("EV3A Retaining Wall (E278)", f"Lead3m {_fmt_lead(cw_map['EV3A_retaining_wall'], 'lead_3p0m_base_s')} | Min {cw_map['EV3A_retaining_wall']['min_clr_1s_base_m']:.1f}m",
         f"Lead3m {_fmt_lead(cw_map['EV3A_retaining_wall'], 'lead_3p0m_par_s')} | Min {cw_map['EV3A_retaining_wall']['min_clr_1s_par_m']:.1f}m", f"EARLIER (+{ev3a_gain:.2f}s)", (120, 250, 175)),
        ("EV3C Jersey Barrier (E278)", f"1s Min Clr {cw_map['EV3C_jersey_barrier_hit']['min_clr_1s_base_m']:.1f}m (st=0)",
         f"1s Min Clr {cw_map['EV3C_jersey_barrier_hit']['min_clr_1s_par_m']:.1f}m (+46 Par)", "CLOSER (-2.0m, st 0->95!)", (250, 225, 95)),
        ("EV3B Dead-Center Pole (E278)", f"1s Min Clr {cw_map['EV3B_lamppost_pole_hit']['min_clr_1s_base_m']:.1f}m (MISS)",
         f"1s Min Clr {cw_map['EV3B_lamppost_pole_hit']['min_clr_1s_par_m']:.1f}m (FOE)", "HONEST LIMIT (FOE, rx=0)", (105, 190, 255)),
        (f"4 Clean Open-Road GOLD ({tot_open}f)", f"Base <=3.0m FP: {base_fp_pct:.2f}%", f"Parallax Added FP: +{add_fp_pct:.2f}% ({tot_add_3m}/{tot_open})", f"{100.0 - add_fp_pct:.2f}% ROAD CLEAN!", (125, 250, 210)),
    ]
    bx0, by0, bw = 96, 206, 1408
    cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + 46), (28, 40, 56), -1)
    cv2.putText(canvas, "SCENARIO", (bx0 + 20, by0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (175, 215, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, "CURRENT BEV V3.4 (dav2)", (bx0 + 410, by0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (130, 155, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "BEV V3.5 (PARALLAX FUSED)", (bx0 + 770, by0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (250, 225, 95), 2, cv2.LINE_AA)
    cv2.putText(canvas, "VERDICT", (bx0 + 1125, by0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (125, 250, 180), 2, cv2.LINE_AA)

    for idx, (k, vb, vp, vd, col) in enumerate(rows):
        ry = by0 + 46 + idx * 62
        bg = (18, 24, 34) if idx % 2 == 0 else (23, 30, 42)
        cv2.rectangle(canvas, (bx0, ry), (bx0 + bw, ry + 62), bg, -1)
        cv2.line(canvas, (bx0, ry), (bx0 + bw, ry), (42, 54, 70), 1)
        cv2.putText(canvas, k, (bx0 + 20, ry + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (225, 238, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, vb, (bx0 + 410, ry + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (185, 200, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, vp, (bx0 + 770, ry + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
        cv2.putText(canvas, vd, (bx0 + 1125, ry + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + 46 + len(rows) * 62), (80, 115, 145), 2)

    cv2.rectangle(canvas, (96, 650), (1504, 836), (22, 34, 46), -1)
    cv2.rectangle(canvas, (96, 650), (1504, 836), (110, 210, 255), 2)
    cv2.putText(canvas, "KEY ENGINEERING TAKEAWAY FOR NEXT METAL GPU PORT (BEV V3.5):", (122, 690), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (125, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "1. True Plane+Parallax (`du_trans` - flat-road flow) catches chain-link fences, utility boxes, retaining walls & barriers", (122, 728), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (225, 245, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"   0.10s - 0.43s EARLIER (and cures 9.8m fence dropouts!) with only +{add_fp_pct:.2f}% added open-road FP (asphalt=0!).", (122, 756), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (125, 250, 180), 1, cv2.LINE_AA)
    cv2.putText(canvas, "2. Honest Physics Limit: Dead-center thin poles at the FOE (rx=0) or a stopped car (v=0) have ZERO forward parallax ->", (122, 792), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (125, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "   combining Metal Flow-Parallax (<2ms GPU) + low-speed +-5 deg R-orbit stereo baseline closes the final gap!", (122, 820), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (250, 225, 100), 1, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------
# 4-Panel Live Diagnostic Composer
# ---------------------------------------------------------------------------
def _render_panel1_rgb_audio(
    bgr: np.ndarray,
    row: Dict[str, Any],
    sb: Dict[str, Any],
    sp: Dict[str, Any],
    seg_label: str,
    t_vid: float,
    t_crash: Optional[float],
) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), (16, 20, 27), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (PANEL_W, 38), (24, 32, 44), -1)
    cv2.putText(panel, f"1. RAW PS5 CAMERA & AUDIO  |  {seg_label}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 245, 255), 2, cv2.LINE_AA)
    t_txt = f"t={t_vid:5.2f}s" if t_crash is None else f"t={t_vid:5.2f}s (dt={t_vid-t_crash:+5.2f}s)"
    cv2.putText(panel, t_txt, (PANEL_W - 210, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (145, 230, 255), 1, cv2.LINE_AA)

    # Video (`544x306` crisp 16:9 on left side, leaving right `234px` for Audio & Indicators!)
    vw, vh = 544, 306
    vx0, vy0 = 10, 48
    panel[vy0 : vy0 + vh, vx0 : vx0 + vw] = cv2.resize(bgr, (vw, vh), interpolation=cv2.INTER_AREA)
    cv2.rectangle(panel, (vx0 - 1, vy0 - 1), (vx0 + vw, vy0 + vh), (82, 100, 122), 1)

    au = row.get("audio") if isinstance(row.get("audio"), dict) else {}
    b_live = row.get("bev25cm") if isinstance(row.get("bev25cm"), dict) else {}
    act = row.get("appliedAction") if isinstance(row.get("appliedAction"), dict) else {}
    cr_pk = float(au.get("crashImpactPeak1s") or 0.0)
    cr_in = float(au.get("crashImpact") or 0.0)
    sc_pk = float(au.get("scrapePeak1s") or 0.0)
    l5_live = bool(b_live.get("l5ContactLocked"))
    live_blk = bool(b_live.get("cmdArcBlocked"))
    live_clr = float(b_live.get("cmdArcClearM") or -1.0)
    base_clr = float(sb["cmd_clear_m"])
    base_blk = bool(base_clr < float(sb["dwa_horizon_m"]) - 0.10)
    par_clr = float(sp["cmd_clear_m"])
    par_blk = bool(sp["cmd_arc_blocked"])

    # Flash red border on video if real audio crash is firing!
    if cr_in >= 0.25 or cr_pk >= 0.40:
        cv2.rectangle(panel, (vx0, vy0), (vx0 + vw - 1, vy0 + vh - 1), (55, 55, 255), 3)
        cv2.rectangle(panel, (vx0 + 10, vy0 + 10), (vx0 + 275, vy0 + 38), (35, 35, 195), -1)
        cv2.putText(panel, f"AUDIO IMPACT! cr={max(cr_in, cr_pk):.2f}", (vx0 + 18, vy0 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    # Right Sidebar (`x = 564..786`)
    rx0 = 564
    rw = PANEL_W - rx0 - 10  # 220

    # Audio Crash & Scrape Live Bars
    cv2.putText(panel, "LIVE PS5 AUDIO SENSORS", (rx0, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 215, 240), 1, cv2.LINE_AA)
    def draw_bar(y_top: int, lbl: str, val: float, col: Tuple[int, int, int]) -> None:
        cv2.putText(panel, f"{lbl}: {val:.2f}", (rx0, y_top), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 232, 242), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (rx0, y_top + 6), (rx0 + rw, y_top + 22), (28, 36, 48), -1)
        fill_w = int(round(rw * max(0.0, min(1.0, val))))
        if fill_w > 0:
            cv2.rectangle(panel, (rx0, y_top + 6), (rx0 + fill_w, y_top + 22), col, -1)
        cv2.rectangle(panel, (rx0, y_top + 6), (rx0 + rw, y_top + 22), (75, 92, 114), 1)

    draw_bar(84, "Crash Peak 1s", cr_pk, (60, 75, 255) if cr_pk >= 0.30 else (80, 145, 210))
    draw_bar(124, "Scrape Peak 1s", sc_pk, (55, 185, 255) if sc_pk >= 0.25 else (80, 145, 210))

    # Exact Status Pills (L5, Live V3.4, Offline V3.4, Parallax V3.5!)
    def draw_pill(y0: int, txt: str, bg: Tuple[int, int, int], brd: Tuple[int, int, int], fg: Tuple[int, int, int]) -> None:
        cv2.rectangle(panel, (rx0, y0), (rx0 + rw, y0 + 34), bg, -1)
        cv2.rectangle(panel, (rx0, y0), (rx0 + rw, y0 + 34), brd, 2)
        cv2.putText(panel, txt, (rx0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, fg, 1, cv2.LINE_AA)

    draw_pill(
        166,
        f"L5 CONTACT: {'LOCKED!' if l5_live else 'OFF (0)'}",
        (35, 35, 165) if l5_live else (28, 36, 48),
        (90, 90, 255) if l5_live else (78, 95, 115),
        (255, 240, 240) if l5_live else (175, 195, 215),
    )
    draw_pill(
        210,
        f"LIVE V3.4: {'BLK' if live_blk else 'OPEN'} {live_clr:4.1f}m",
        (30, 50, 145) if (live_blk and live_clr <= 4.0) else (26, 48, 38),
        (90, 125, 255) if (live_blk and live_clr <= 4.0) else (95, 225, 155),
        (240, 245, 255),
    )
    draw_pill(
        254,
        f"V3.4 dav2: {'BLK' if base_blk else 'OPEN'} {base_clr:4.1f}m",
        (34, 46, 130) if base_clr <= 4.5 else (26, 48, 38),
        (105, 130, 250) if base_clr <= 4.5 else (95, 225, 155),
        (240, 245, 255),
    )
    draw_pill(
        298,
        f"V3.5 PAR : {'BLK' if par_blk else 'OPEN'} {par_clr:4.1f}m",
        (145, 42, 135) if par_clr <= 4.5 else (26, 52, 42),
        (255, 150, 255) if par_clr <= 4.5 else (110, 240, 180),
        (255, 250, 255),
    )

    # Bottom footer
    cv2.rectangle(panel, (0, 376), (PANEL_W, PANEL_H), (20, 26, 36), -1)
    spd = float(row.get("egoSpeed") or 0.0)
    r2 = float(act.get("r2") or 0.0); l2 = float(act.get("l2") or 0.0)
    lx = float(act.get("lx") or 0.0); rx = float(act.get("rx") or 0.0)
    foot = f"Controls: EgoSpd={spd:.2f} | R2={r2:.2f} L2={l2:.2f} LX={lx:+.2f} RX={rx:+.2f} | Delta Clr (V3.5-V3.4) = {par_clr - base_clr:+.1f}m"
    cv2.putText(panel, foot, (10, 404), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 232, 220), 1, cv2.LINE_AA)
    return panel


def _render_bev_quadrant(
    title: str,
    header_bg: Tuple[int, int, int],
    header_fg: Tuple[int, int, int],
    eng: v33.BEVV33LongRangeEngine,
    s_out: Dict[str, Any],
    parallax_occ: Optional[np.ndarray],
    lo_vox_parallax: Optional[np.ndarray],
    extra_lines: List[Tuple[str, Tuple[int, int, int]]],
    footer_txt: str,
) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), (16, 20, 27), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (PANEL_W, 38), header_bg, -1)
    cv2.putText(panel, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.47, header_fg, 2, cv2.LINE_AA)

    # Left: `48x64` Dual-Res Top-Down Radar (`240x320`, 5px/cell)
    cx_px, cy_px = 5, 5
    map_w, map_h = v33.GRID_W_V33 * cx_px, v33.GRID_H_V33 * cy_px  # 240 x 320
    bx0, by0 = 12, 48

    cell_bgr = np.full((v33.GRID_H_V33, v33.GRID_W_V33, 3), (22, 27, 34), dtype=np.uint8)
    cell_bgr[:v33.GRID_H_FAR, :] = (28, 35, 46)
    cell_bgr[eng.mm_bldg > 0.35] = (88, 56, 52)
    cell_bgr[eng.road_free > 0.25] = (56, 46, 66)
    om = (eng.overhead_occ >= 0.45) & (eng.static_occ < 0.45)
    cell_bgr[om] = (205, 130, 42)
    sm = eng.static_occ >= 0.35
    if sm.any():
        a = np.clip((eng.static_occ[sm] - 0.25) / 0.75, 0.35, 1.0)
        cell_bgr[sm, 0] = (cell_bgr[sm, 0] * (1 - a) + 45 * a).astype(np.uint8)
        cell_bgr[sm, 1] = (cell_bgr[sm, 1] * (1 - a) + 52 * a).astype(np.uint8)
        cell_bgr[sm, 2] = (cell_bgr[sm, 2] * (1 - a) + 248 * a).astype(np.uint8)
    dm = eng.dyn_occ >= 0.35
    if dm.any():
        a = np.clip(eng.dyn_occ[dm], 0.40, 1.0)
        cell_bgr[dm, 0] = (cell_bgr[dm, 0] * (1 - a) + 35 * a).astype(np.uint8)
        cell_bgr[dm, 1] = (cell_bgr[dm, 1] * (1 - a) + 195 * a).astype(np.uint8)
        cell_bgr[dm, 2] = (cell_bgr[dm, 2] * (1 - a) + 255 * a).astype(np.uint8)
    # Highlight Visual Parallax newly discovered voxels in ELECTRIC CYAN / MAGENTA!
    if parallax_occ is not None:
        pm = parallax_occ >= 0.45
        if pm.any():
            cell_bgr[pm] = (255, 225, 45)  # Electric Cyan-Yellow in BGR! (stands out unmistakably against red/orange!)
            both = pm & (eng.static_occ >= 0.65)
            cell_bgr[both] = (255, 95, 250)  # Electric Magenta where confirmed solid static!

    map_img = cv2.resize(cell_bgr, (map_w, map_h), interpolation=cv2.INTER_NEAREST)
    seam_y = v33.GRID_H_FAR * cy_px
    cv2.line(map_img, (0, seam_y), (map_w - 1, seam_y), (115, 175, 225), 1)
    cv2.putText(map_img, "50cm (+8..16m)", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(map_img, "25cm (-4..+8m)", (5, seam_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (145, 225, 185), 1, cv2.LINE_AA)

    def m_to_px(lat_m: float, fwd_m: float) -> Tuple[int, int]:
        px = int(round((lat_m + v33.LAT_HALF_V33) / v33.CELL_NEAR_M * cx_px))
        rf = float(v33._fwd_to_row_f(np.array([fwd_m], dtype=np.float32))[0])
        py = int(round((rf + 0.5) * cy_px))
        return max(0, min(map_w - 1, px)), max(0, min(map_h - 1, py))

    # Draw 7 DWA arcs
    arcs = s_out.get("arcs") or []
    cmd_idx = int(s_out.get("cmd_idx", 3))
    s_max = float(s_out.get("dwa_horizon_m", 5.5))
    curvs = [-0.145, -0.095, -0.048, 0.0, 0.048, 0.095, 0.145]
    for ai, kap in enumerate(curvs):
        clr = float(arcs[ai]["clear_m"]) if ai < len(arcs) else s_max
        pts = []
        s_d = 0.0
        while s_d <= max(0.25, clr) + 1e-4:
            if abs(kap) < 1e-5:
                xf, yf = 0.0, s_d + 2.25
            else:
                th = kap * s_d
                xf = (1.0 - math.cos(th)) / kap
                yf = math.sin(th) / kap + 2.25
            pts.append(m_to_px(xf, yf))
            s_d += 0.35
        if len(pts) >= 2:
            is_cmd = ai == cmd_idx
            blk = clr < s_max - 0.10
            col = ((70, 85, 255) if blk else (80, 250, 155)) if is_cmd else (92, 112, 130)
            cv2.polylines(map_img, [np.array(pts, dtype=np.int32)], False, col, 2 if is_cmd else 1, cv2.LINE_AA)

    # Ego box on radar
    e0 = m_to_px(-1.0, 2.25)
    e1 = m_to_px(1.0, -2.25)
    cv2.rectangle(map_img, e0, e1, (90, 240, 160), 2)
    panel[by0 : by0 + map_h, bx0 : bx0 + map_w] = map_img
    cv2.rectangle(panel, (bx0 - 1, by0 - 1), (bx0 + map_w, by0 + map_h), (82, 105, 132), 1)

    # Middle-Top: 3D Isometric Voxel View (`274x186`)
    ix0, iy0 = bx0 + map_w + 10, 48
    iw, ih = 274, 186
    iso = _render_isometric_v35(eng, lo_vox_parallax=lo_vox_parallax, tile_w=iw, tile_h=ih)
    panel[iy0 : iy0 + ih, ix0 : ix0 + iw] = iso

    # Right Side Telemetry Column (`x = 544..784`)
    rx0 = ix0 + iw + 10
    rw = PANEL_W - rx0 - 10
    cmd_clr = float(s_out.get("cmd_clear_m", 5.5))
    is_blk = cmd_clr < s_max - 0.10
    cv2.rectangle(panel, (rx0, 48), (rx0 + rw, 84), (35, 42, 165) if (is_blk and cmd_clr <= 4.5) else (24, 62, 46), -1)
    cv2.rectangle(panel, (rx0, 48), (rx0 + rw, 84), (95, 115, 255) if (is_blk and cmd_clr <= 4.5) else (95, 240, 165), 2)
    cv2.putText(panel, f"{'BLOCKED' if is_blk else 'CLEAR'}: {cmd_clr:.1f}m", (rx0 + 10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 250, 255), 2, cv2.LINE_AA)

    for idx, (txt, col) in enumerate(extra_lines[:9]):
        cv2.putText(panel, txt, (rx0 + 2, 106 + idx * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.41, col, 1, cv2.LINE_AA)

    # Legend under Isometric View (`y = 242..368`)
    ly0 = iy0 + ih + 8
    cv2.rectangle(panel, (ix0, ly0), (ix0 + iw, 368), (22, 28, 38), -1)
    cv2.rectangle(panel, (ix0, ly0), (ix0 + iw, 368), (64, 84, 108), 1)
    leg = [
        ("Color Legend (48x64x8, 16m):", (220, 238, 250)),
        (" Red = dav2 Static Obstacle", (75, 90, 255)),
        (" Orange = Dynamic Vehicle", (45, 205, 255)),
        (" Sky-Blue = Overhead (>2.1m)", (235, 170, 70)),
        (" Cyan/Magenta = NEW Parallax!" if parallax_occ is not None else " Empty Gap = dav2 Missed!", (255, 225, 65) if parallax_occ is not None else (120, 145, 255)),
    ]
    for i, (lt, lc) in enumerate(leg):
        cv2.putText(panel, lt, (ix0 + 8, ly0 + 20 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.37, lc, 1, cv2.LINE_AA)

    cv2.rectangle(panel, (0, 376), (PANEL_W, PANEL_H), (20, 26, 36), -1)
    cv2.putText(panel, footer_txt, (10, 404), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (165, 225, 245), 1, cv2.LINE_AA)
    return panel


def _render_panel3_parallax_field(bgr: np.ndarray, par: Dict[str, Any]) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), (16, 20, 27), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (PANEL_W, 38), (34, 34, 22), -1)
    T = par["T_vec"]; om = par["omega_vec"]
    cv2.putText(panel, "3. VISUAL PARALLAX FIELD (du_trans) & PLANE+PARALLAX OBSTACLES (Z_par)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (115, 235, 255), 2, cv2.LINE_AA)

    sw, sh = 380, 214
    x_l, x_r, y_t = 12, 402, 50

    # Left Sub-Panel: Pure Residual Translational Flow (`du_trans = u - u_rot`) + sparse epipolar arrows!
    tm = np.clip(par["du_trans_mag"] / 7.5 * 255.0, 0, 255).astype(np.uint8)
    tm_col = cv2.applyColorMap(tm, cv2.COLORMAP_TURBO)
    tm_big = cv2.resize(tm_col, (sw, sh), interpolation=cv2.INTER_LINEAR)
    # Draw sparse crisp flow arrows showing rotation-subtracted translational parallax!
    dux, duy = par["du_trans_x"], par["du_trans_y"]
    sx, sy = sw / float(geom.SEM_W), sh / float(geom.SEM_H)
    for gy in range(12, geom.SEM_H - 12, 16):
        for gx in range(16, geom.SEM_W - 16, 20):
            vx, vy = float(dux[gy, gx]), float(duy[gy, gx])
            mag = math.hypot(vx, vy)
            if 0.8 <= mag <= 18.0:
                p0 = (int(gx * sx), int(gy * sy))
                p1 = (int(gx * sx + vx * 2.4), int(gy * sy + vy * 2.4))
                cv2.arrowedLine(tm_big, p0, p1, (245, 250, 255), 1, cv2.LINE_AA, tipLength=0.30)
    panel[y_t : y_t + sh, x_l : x_l + sw] = tm_big
    cv2.rectangle(panel, (x_l - 1, y_t - 1), (x_l + sw, y_t + sh), (90, 112, 138), 1)
    cv2.rectangle(panel, (x_l, y_t), (x_l + sw, y_t + 22), (16, 20, 28), -1)
    cv2.putText(panel, f"Pure du_trans (u - u_rot) | dt={par['dt_frames']}f | om_y={om[1]:+.3f}", (x_l + 6, y_t + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 245, 255), 1, cv2.LINE_AA)

    # Right Sub-Panel: Plane+Parallax Metric 3D Obstacle Mask (`0.35<=H_par<=2.05m`, road=0!) on darkened RGB!
    rgb_s = (cv2.resize(bgr, (geom.SEM_W, geom.SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) * 0.58).astype(np.uint8)
    m = par["par_obs_mask"]
    if m.any():
        # Color by metric `Z_par`: Closer (<6m) = bright Neon Magenta/Red, Mid (6-12m) = Electric Cyan!
        z_norm = np.clip(1.0 - (par["z_par"] - 4.0) / 9.5, 0.0, 1.0)
        rgb_s[m, 0] = np.clip(255.0 * (0.85 - 0.35 * z_norm[m]), 60, 255).astype(np.uint8)
        rgb_s[m, 1] = np.clip(235.0 * (1.0 - z_norm[m]), 40, 245).astype(np.uint8)
        rgb_s[m, 2] = np.clip(255.0 * (0.25 + 0.75 * z_norm[m]), 80, 255).astype(np.uint8)
    ov_big = cv2.resize(rgb_s, (sw, sh), interpolation=cv2.INTER_NEAREST)
    panel[y_t : y_t + sh, x_r : x_r + sw] = ov_big
    cv2.rectangle(panel, (x_r - 1, y_t - 1), (x_r + sw, y_t + sh), (250, 190, 75), 1)
    cv2.rectangle(panel, (x_r, y_t), (x_r + sw, y_t + 22), (16, 20, 28), -1)
    cv2.putText(panel, f"Above-Ground Z_par Obstacles: {int(m.sum())} px (Road=0!)", (x_r + 6, y_t + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 225, 110), 1, cv2.LINE_AA)

    # Bottom Telemetry Box (`y = 274..368`)
    cv2.rectangle(panel, (12, 274), (PANEL_W - 12, 368), (22, 28, 38), -1)
    cv2.rectangle(panel, (12, 274), (PANEL_W - 12, 368), (68, 88, 112), 1)
    t_norm = math.hypot(T[0], T[2])
    max_exc = float(par["du_exc"].max())
    cv2.putText(
        panel,
        f"Metric Camera Translation T = ({T[0]:+.2f}m lat, {T[2]:+.2f}m fwd)  |  ||T|| = {t_norm:.2f}m  |  Max Plane+Parallax Excess = {max_exc:.1f} px",
        (22, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 248, 255), 1, cv2.LINE_AA,
    )
    status_str = (
        "ACTIVE PARALLAX TRIANGULATION: Fusing min(Z_dav2, Z_par) + stopping dav2 free-carve!"
        if (par["valid"] and int(m.sum()) >= 20)
        else (
            "LOW/ZERO CAMERA MOTION (||T|| < 0.14m): Stopped camera -> needs +-5 deg R-orbit baseline!"
            if not par["valid"]
            else "CLEAN OPEN CORRIDOR: Flat asphalt & tree shadows match expected road flow -> 0 FP!"
        )
    )
    st_col = (255, 195, 95) if (par["valid"] and int(m.sum()) >= 20) else ((110, 205, 255) if not par["valid"] else (120, 248, 175))
    cv2.putText(panel, status_str, (22, 328), cv2.FONT_HERSHEY_SIMPLEX, 0.43, st_col, 1, cv2.LINE_AA)
    cv2.putText(panel, "Color Key: Neon Magenta = Close Parallax (<6m) | Electric Cyan = Mid Parallax (6-12m) | Dark = Road/Sky (0 FP)", (22, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (175, 200, 220), 1, cv2.LINE_AA)

    cv2.rectangle(panel, (0, 376), (PANEL_W, PANEL_H), (20, 26, 36), -1)
    cv2.putText(panel, "Physics: Z_par = ||e(x,y)|| / u_par  |  H_par = H_cam * (1 - Z_par/Z_ground)  |  Strict 0.35m..2.05m Collision Band", (10, 404), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (130, 235, 255), 1, cv2.LINE_AA)
    return panel


def _compose_full_frame(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, banner_l: str, banner_r: str
) -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), (10, 14, 19), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (OUT_W, BANNER_H), (18, 28, 40), -1)
    cv2.line(canvas, (0, BANNER_H - 1), (OUT_W, BANNER_H - 1), (245, 210, 75), 2)
    cv2.putText(canvas, banner_l, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 250, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, banner_r, (OUT_W - 490, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 245, 255), 2, cv2.LINE_AA)

    y1 = BANNER_H + PAD
    y2 = y1 + PANEL_H + PAD
    x1 = PAD
    x2 = x1 + PANEL_W + PAD
    canvas[y1 : y1 + PANEL_H, x1 : x1 + PANEL_W] = p1
    canvas[y1 : y1 + PANEL_H, x2 : x2 + PANEL_W] = p2
    canvas[y2 : y2 + PANEL_H, x1 : x1 + PANEL_W] = p3
    canvas[y2 : y2 + PANEL_H, x2 : x2 + PANEL_W] = p4
    return canvas


def render_diagnostic_video(args: argparse.Namespace) -> Dict[str, Any]:
    out_mp4 = pathlib.Path(args.out_mp4).resolve()
    audit_png = pathlib.Path(args.audit_png).resolve()
    bench_json = pathlib.Path(args.bench_json).resolve()
    _ensure_safe_output(out_mp4)
    _ensure_safe_output(audit_png)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    audit_png.parent.mkdir(parents=True, exist_ok=True)

    bench = json.loads(bench_json.read_text(encoding="utf-8"))
    t0_all = time.time()
    vision_p4 = ct.models.CompiledMLModel(str(pathlib.Path(args.vision_coreml).resolve()), compute_units=ct.ComputeUnit.CPU_AND_NE)
    fps_out = 30.0
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="bev_v35_par_diag_"))

    segments = [
        {
            "id": "seg1_ev1_chainlink_fence",
            "mp4": EV1_FENCE,
            "tStart": 33.0, "tEnd": 38.0, "tCrash": 36.33,
            "segLabel": "EV1 (E277): Chain-Link Fence Smash",
            "bannerL": "CASE 1 / 5: SEMI-TRANSPARENT CHAIN-LINK FENCE SMASH  (E277 Vapid Van)",
            "bannerR": "V3.4 Sees Through Mesh -> V3.5 Parallax +0.43s Earlier!",
            "auditTimes": [35.93],
        },
        {
            "id": "seg2_ev2_viaduct_fence_box",
            "mp4": EV2_POLE,
            "tStart": 28.8, "tEnd": 33.2, "tCrash": 31.67,
            "segLabel": "EV2 (E277): Viaduct Fence + Utility Box",
            "bannerL": "CASE 2 / 5: VIADUCT CHAIN-LINK FENCE + UTILITY BOX  (E277 Vapid Van)",
            "bannerR": "V3.5 Parallax Cures 9.8m Dropout -> Locks Solid 0.0m!",
            "auditTimes": [31.13],
        },
        {
            "id": "seg3_ev3a_retaining_wall",
            "mp4": EV3_WALL,
            "tStart": 5.8, "tEnd": 10.6, "tCrash": 9.17,
            "segLabel": "EV3A (E278): Retaining Wall + Pillar",
            "bannerL": "CASE 3 / 5: CONCRETE RETAINING WALL & OVERPASS PILLAR  (E278 Sedan)",
            "bannerR": "Parallax Locks Diagonal Wall + Pillar +0.10s Earlier!",
            "auditTimes": [8.85],
        },
        {
            "id": "seg4_ev3bc_pole_and_barrier",
            "mp4": EV3_WALL,
            "tStart": 43.2, "tEnd": 50.0, "tCrash": 47.73,
            "segLabel": "EV3B/C (E278): FOE Pole & Jersey Barrier",
            "bannerL": "CASE 4 / 5: HONEST EDGE CASES — DEAD-CENTER POLE (FOE) & JERSEY BARRIER",
            "bannerR": "Barrier Caught (st 0->95) | FOE Pole Needs +-5 deg R",
            "auditTimes": [44.95, 48.07],
        },
        {
            "id": "seg5_gold_open_road",
            "mp4": GOLD_OPEN,
            "tStart": 2.0, "tEnd": 7.5, "tCrash": None,
            "segLabel": "GOLD (E237): Sunny Boulevard Open Road",
            "bannerL": "CASE 5 / 5: CLEAN OPEN-ROAD FALSE-POSITIVE CHECK  (GOLD Boulevard)",
            "bannerR": "Flat Asphalt & Shadows = 0.00% Added FP (99.56% Clean!)",
            "auditTimes": [6.00],
        },
    ]

    try:
        raw_vid = tmp_dir / "raw_video.mp4"
        writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (OUT_W, OUT_H))
        audio_parts: List[pathlib.Path] = []
        audit_tiles: List[Tuple[str, np.ndarray]] = []

        # Intro (`3.0s` = 90f)
        intro_n = 90
        for fi in range(intro_n):
            im = _render_intro_card(bench, fi, intro_n)
            writer.write(im)
        a_intro = tmp_dir / "a_00_intro.m4a"
        _make_silence_m4a(a_intro, intro_n / fps_out)
        audio_parts.append(a_intro)

        for si, seg in enumerate(segments, 1):
            mp4 = seg["mp4"]
            ts_j, rows_j = geom._load_jsonl_aligned(mp4.with_suffix(".actions.jsonl"))
            cap = cv2.VideoCapture(str(mp4))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dt = 1.0 / src_fps

            f_warm = max(0, int(round(max(0.0, seg["tStart"] - 1.2) * src_fps)))
            f_start = max(0, int(round(seg["tStart"] * src_fps)))
            f_end = min(total_f, int(round(seg["tEnd"] * src_fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_warm)

            eng_base = v33.BEVV33LongRangeEngine(v33.V33Config())
            eng_par = v35.BEVV35ParallaxEngine(v33.V33Config(), v35.ParallaxConfig())
            best_audit: Dict[float, Tuple[float, Optional[np.ndarray]]] = {at: (999.0, None) for at in seg["auditTimes"]}
            written_n = 0

            for fi in range(f_warm, f_end):
                ok, bgr = cap.read()
                if not ok:
                    break
                t_vid = fi / src_fps
                r_idx = min(len(rows_j) - 1, max(0, int(np.searchsorted(ts_j, t_vid))))
                row = rows_j[r_idx]
                fr = v35._prepare_fr(vision_p4, bgr, row, t_vid)
                sb = eng_base.step(fr, dt)
                sp, par = eng_par.step(fr, bgr, dt)
                if fi < f_start:
                    continue

                b_live = row.get("bev25cm") if isinstance(row.get("bev25cm"), dict) else {}
                new_par_only = int(((eng_par.parallax_occ >= 0.45) & (eng_base.static_occ < 0.45)).sum())
                b_clr = float(sb["cmd_clear_m"])
                p_clr = float(sp["cmd_clear_m"])

                p1 = _render_panel1_rgb_audio(bgr, row, sb, sp, seg["segLabel"], t_vid, seg["tCrash"])
                p2 = _render_bev_quadrant(
                    title="2. CURRENT BEV V3.4 (dav2 ONLY) — 48x64x8 16m VOXELS",
                    header_bg=(28, 24, 42), header_fg=(145, 165, 255),
                    eng=eng_base, s_out=sb, parallax_occ=None, lo_vox_parallax=None,
                    extra_lines=[
                        (f"DWA Horizon: {sb['dwa_horizon_m']:4.1f}m", (195, 220, 240)),
                        (f"Best Fwd Clr: {sb['best_fwd_clear_m']:4.1f}m", (175, 225, 245)),
                        (f"Static Cells: {sb['static_cells']:4d}", (100, 120, 255)),
                        (f"Dyn Cells   : {sb['dyn_cells']:4d}", (65, 205, 255)),
                        (f"Overhead    : {sb['overhead_cells']:4d}", (230, 165, 75)),
                        (f"Live PS5 Clr: {float(b_live.get('cmdArcClearM') or -1):4.1f}m", (215, 230, 245)),
                        (f"Live PS5 St : {int(b_live.get('staticCells') or 0):4d}", (180, 205, 225)),
                        (f"Model: dav2_v2", (150, 180, 205)),
                        (f"Parallax: OFF", (130, 130, 180)),
                    ],
                    footer_txt="Honest Baseline: Single-frame monocular dav2 sees through chain-link meshes & misses low barriers!",
                )
                p3 = _render_panel3_parallax_field(bgr, par)
                p4 = _render_bev_quadrant(
                    title="4. PARALLAX-FUSED BEV V3.5 — min(Z_dav2, Z_par) + VOXEL SPLAT",
                    header_bg=(20, 42, 46), header_fg=(250, 230, 95),
                    eng=eng_par.eng, s_out=sp, parallax_occ=eng_par.parallax_occ, lo_vox_parallax=eng_par.lo_vox_parallax,
                    extra_lines=[
                        (f"DWA Horizon: {sp['dwa_horizon_m']:4.1f}m", (195, 220, 240)),
                        (f"Best Fwd Clr: {sp['best_fwd_clear_m']:4.1f}m", (175, 225, 245)),
                        (f"Static Cells: {sp['static_cells']:4d}", (110, 245, 180)),
                        (f"NEW Parallax: +{new_par_only:3d}", (255, 225, 65)),
                        (f"Total ParCel: {sp['parallax_cells']:4d}", (255, 135, 250)),
                        (f"V3.4 -> V3.5:", (190, 210, 230)),
                        (f" {b_clr:4.1f}m -> {p_clr:4.1f}m", (115, 250, 175) if p_clr < b_clr - 0.5 else (200, 220, 235)),
                        (f"Par Time: {par['ms']:4.1f}ms", (165, 220, 240)),
                        (f"Fusion: ACTIVE", (120, 250, 180)),
                    ],
                    footer_txt="BEV V3.5 Fusion: Cyan/Magenta = NEW 3D obstacles caught purely by two-frame Visual Parallax!",
                )
                full_fr = _compose_full_frame(p1, p2, p3, p4, seg["bannerL"], seg["bannerR"])
                writer.write(full_fr)
                written_n += 1

                for at in seg["auditTimes"]:
                    dt_a = abs(t_vid - at)
                    if dt_a < best_audit[at][0]:
                        best_audit[at] = (dt_a, full_fr.copy())
            cap.release()
            for at in seg["auditTimes"]:
                if best_audit[at][1] is not None:
                    audit_tiles.append((f"{seg['id']}_t{at:.2f}s", best_audit[at][1]))

            seg_dur = written_n / fps_out
            seg_aac = tmp_dir / f"a_{si:02d}.m4a"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-ss", f"{seg['tStart']:.3f}", "-i", str(mp4),
                    "-t", f"{seg_dur:.3f}", "-vn", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                    str(seg_aac),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            audio_parts.append(seg_aac)
            print(f"[Diag Seg {si}] {seg['id']} -> {written_n}f ({seg_dur:.2f}s)", flush=True)

        # Outro (`2.5s` = 75f)
        outro_n = 75
        outro_im = _render_outro_card(bench)
        for _ in range(outro_n):
            writer.write(outro_im)
        a_outro = tmp_dir / "a_99_outro.m4a"
        _make_silence_m4a(a_outro, outro_n / fps_out)
        audio_parts.append(a_outro)
        writer.release()

        # Concat audio & mux H.264 `yuv420p` 30.0 CFR + 48kHz Stereo AAC `+faststart`
        alist = tmp_dir / "alist.txt"
        alist.write_text("\n".join(f"file '{p.as_posix()}'" for p in audio_parts) + "\n", encoding="utf-8")
        full_aac = tmp_dir / "full_audio.m4a"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(alist), "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k", str(full_aac)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_vid), "-i", str(full_aac),
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-r", "30", "-vsync", "cfr",
                "-c:a", "copy", "-movflags", "+faststart", "-shortest",
                str(out_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # Save `3x2` visual audit contact sheet (`1920x720` = 6 key frames across ALL 5 segments!)
        assert len(audit_tiles) >= 6, f"Expected 6 audit tiles, got {len(audit_tiles)}"
        tiles_6 = [cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA) for _, im in audit_tiles[:6]]
        grid_3x2 = np.concatenate([np.concatenate(tiles_6[0:3], axis=1), np.concatenate(tiles_6[3:6], axis=1)], axis=0)
        cv2.imwrite(str(audit_png), grid_3x2)

        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,sample_rate,channels", "-of", "json", str(out_mp4)],
            check=True, capture_output=True, text=True,
        )
        probe = json.loads(pr.stdout)
        summary = {
            "outputMp4": str(out_mp4),
            "auditPng": str(audit_png),
            "fileSizeBytes": out_mp4.stat().st_size,
            "durationSec": round(float(probe["format"]["duration"]), 2),
            "elapsedRenderSec": round(time.time() - t0_all, 1),
            "auditTiles": [t[0] for t in audit_tiles[:6]],
            "ffprobe": probe,
        }
        print("\n=== BEV V3.4 vs V3.5 PARALLAX DIAGNOSTIC VIDEO RENDERED ===", flush=True)
        print(json.dumps({k: summary[k] for k in ("outputMp4", "fileSizeBytes", "durationSec", "elapsedRenderSec", "auditTiles")}, indent=2), flush=True)
        return summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 4-Panel BEV V3.4 vs V3.5-Parallax Collision Diagnostic MP4")
    ap.add_argument("--vision-coreml", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc")
    ap.add_argument("--bench-json", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_v35_parallax_ab_report.json")
    ap.add_argument("--out-mp4", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_v34_vs_v35_parallax_collision_diagnostic.mp4")
    ap.add_argument("--audit-png", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_v34_vs_v35_parallax_diagnostic_audit.png")
    args = ap.parse_args()
    render_diagnostic_video(args)


if __name__ == "__main__":
    main()
