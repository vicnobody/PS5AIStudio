#!/usr/bin/env python3
"""
BEV V3 TRUE ALL-4-PILLAR Evaluation (`eval_bev_v3_all4pillars.py`)
==================================================================

Head-to-head controlled evaluation comparing:
  1. `v2_baseline`      — V2 Baseline (`82f2265`) + `coreml_v33` baseline VisionV31 depth
  2. `v3_p123_baseline` — V3 (`P1 Minimap + P2 Kalman/TTC + P3 Pitch/LogOdds`) + `coreml_v33` baseline depth
  3. `v3_all4_dav2`     — V3 FULL ALL-4-PILLARS (`P1 + P2 + P3 + P4 DAV2`) + `coreml_v33_depth_v2` distilled depth

Evaluates BOTH:
  - Part 1: 4-Clip Geometry Benchmark (`E235 c07`, `SELL #5`, `SELL #6`, `E241 c10`)
            -> verifies `0.00%` Day+Night false red, `0.0000m` wall-pin drift, shutter lock, Kalman/TTC, pitch MAE!
  - Part 2: All 7 Real Crash Incidents (`bev_v3_crash_manifest.json` + `E235 c07`)
            -> tests whether P4 DAV2 cures/improves `inc3` (dark indoor garage L1), `inc4` (box-truck),
               `inc5` (night yellow sign pole), `inc7` (E235 recessed bay), plus `inc1`, `inc2`, `inc6`!

Reuses `#1805`-signed-off `eval_bev_v3_geom.BEVV3ConfigurableGrid` (`9e9935c`) and `#1807`-signed-off
`eval_bev_v3_crash_forensics` metrics/attribution verbatim (ZERO code duplication, ZERO manual hardcoding).

Strict Isolation:
  - NEVER touches `config/fsm/`, `Sources/`, `Tests/`, or `v40_sprint_dataset/`.
  - Writes ONLY to `world_model/v3_live_audit/hud_review/bev_v3_exp/` and coordinator artifact dir `bev_v3_exp/`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import coremltools as ct
import cv2
import numpy as np

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_bev_v3_geom as geom
import eval_bev_v3_crash_forensics as cf_mod


def _run_dual_vision_cache(
    mp4_p: pathlib.Path,
    jsonl_p: pathlib.Path,
    t_start: float,
    t_end: float,
    v_base: ct.models.CompiledMLModel,
    v_dav2: ct.models.CompiledMLModel,
) -> Tuple[List[Dict[str, Any]], float, float, float]:
    """Single-pass decode + real ANE inference for BOTH baseline `coreml_v33` and P4 `coreml_v33_depth_v2`."""
    ts_j, rows_j = geom._load_jsonl_aligned(jsonl_p)
    cap = cv2.VideoCapture(str(mp4_p))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f_start = max(0, int(round(t_start * src_fps)))
    f_end = min(total_f, int(round(t_end * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    cached: List[Dict[str, Any]] = []
    max_sem_diff = 0.0
    max_zwm_diff = 0.0
    for fi in range(f_start, f_end):
        ok, bgr = cap.read()
        if not ok:
            break
        t_vid = fi / src_fps
        row = geom._lookup_row(ts_j, rows_j, t_vid)
        rgb_in = cv2.cvtColor(cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = {"image": rgb_in.transpose(2, 0, 1)[None, ...].astype(np.float16)}
        out_b = v_base.predict(inp)
        out_p4 = v_dav2.predict(inp)

        sem_b = np.asarray(out_b["sem_logits"], dtype=np.float32)[0]
        sem_p4 = np.asarray(out_p4["sem_logits"], dtype=np.float32)[0]
        sd = float(np.max(np.abs(sem_b - sem_p4)))
        if sd > max_sem_diff:
            max_sem_diff = sd
        if "z_wm" in out_b and "z_wm" in out_p4:
            zd = float(np.max(np.abs(np.asarray(out_b["z_wm"], dtype=np.float32) - np.asarray(out_p4["z_wm"], dtype=np.float32))))
            if zd > max_zwm_diff:
                max_zwm_diff = zd

        cached.append({
            "t": t_vid,
            "bgr": bgr,
            "row": row,
            "ctrl": cf_mod._extract_ctrl(row),
            "depth_base": np.asarray(out_b["depth"], dtype=np.float32)[0, 0],
            "depth_dav2": np.asarray(out_p4["depth"], dtype=np.float32)[0, 0],
            "sem_logits": sem_b,
            "cam_pose": np.asarray(out_b["cam_pose"], dtype=np.float32)[0],
            "det_hm_logits": np.asarray(out_b["det_hm_logits"], dtype=np.float32)[0],
            "det_wh": np.asarray(out_b["det_wh"], dtype=np.float32)[0],
        })
    cap.release()
    return cached, src_fps, max_sem_diff, max_zwm_diff


def _render_video_col_with_depth_pip(
    bgr: np.ndarray,
    depth_base: np.ndarray,
    depth_dav2: np.ndarray,
    inc_idx: int,
    inc_title: str,
    t_snap: float,
    t_impact: float,
    ctrl_snap: Dict[str, Any],
    tile_w: int = 440,
    tile_h: int = 340,
) -> np.ndarray:
    canvas = np.full((tile_h, tile_w, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, 52), (26, 33, 44), -1)
    cv2.putText(canvas, f"{inc_idx}/7 {inc_title[:44]}", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 250, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"t={t_snap:.2f}s (imp={t_impact:.2f}s, dt={t_snap-t_impact:+.2f}s)", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (155, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"FSM: {ctrl_snap['pos']} | r2={ctrl_snap['r2']:.2f} l2={ctrl_snap['l2']:.2f} lx={ctrl_snap['lx']:+.2f}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 210, 140), 1, cv2.LINE_AA)

    # 3D Game Video (`416x188` at top)
    vid = cv2.resize(bgr, (416, 188), interpolation=cv2.INTER_AREA)
    canvas[56 : 56 + 188, 12 : 12 + 416] = vid
    cv2.rectangle(canvas, (12, 56), (428, 244), (80, 95, 115), 1)

    # Side-by-side Depth Maps below video: Baseline DPT (left) vs P4 DAV2 Distilled (right) (`204x82` each!)
    db_vis = cv2.applyColorMap(np.clip(depth_base * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    dp_vis = cv2.applyColorMap(np.clip(depth_dav2 * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    db_r = cv2.resize(db_vis, (204, 82), interpolation=cv2.INTER_AREA)
    dp_r = cv2.resize(dp_vis, (204, 82), interpolation=cv2.INTER_AREA)
    canvas[250:332, 12:216] = db_r
    canvas[250:332, 224:428] = dp_r
    cv2.rectangle(canvas, (12, 250), (216, 332), (85, 100, 120), 1)
    cv2.rectangle(canvas, (224, 250), (428, 332), (110, 225, 145), 1)
    cv2.putText(canvas, "Baseline DPT Depth", (18, 264), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (245, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "P4 DAV2 Metric Depth", (230, 264), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 255, 175), 1, cv2.LINE_AA)
    return canvas


def run_all4_eval(args: argparse.Namespace) -> Dict[str, Any]:
    repo_root = pathlib.Path(args.repo_root).resolve()
    manifest_path = pathlib.Path(args.manifest).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    artifact_dir = pathlib.Path(args.artifact_dir).resolve()
    geom._ensure_safe_out_dir(out_dir)
    geom._ensure_safe_out_dir(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    base_model_p = repo_root / "world_model/v33_trained/coreml_v33/VisionV31_ConvNeXtFemto.mlmodelc"
    dav2_model_p = repo_root / "world_model/v33_trained/coreml_v33_depth_v2/VisionV31_ConvNeXtFemto.mlmodelc"
    assert base_model_p.exists() and dav2_model_p.exists(), f"Missing CoreML models: {base_model_p} / {dav2_model_p}"

    v_base = ct.models.CompiledMLModel(str(base_model_p), compute_units=ct.ComputeUnit.CPU_AND_NE)
    v_dav2 = ct.models.CompiledMLModel(str(dav2_model_p), compute_units=ct.ComputeUnit.CPU_AND_NE)

    configs_3 = [
        ("v2_baseline", False, False, False, "depth_base"),
        ("v3_p123_baseline", True, True, True, "depth_base"),
        ("v3_all4_dav2", True, True, True, "depth_dav2"),
    ]

    global_max_sem_diff = 0.0
    global_max_zwm_diff = 0.0

    # =========================================================================
    # PART 1: 4-Clip Geometry Benchmark (Exact `eval_bev_v3_geom.py` Windows!)
    # =========================================================================
    ds_base = repo_root / "world_model/v3_live_audit/v40_sprint_dataset"
    e235_default_jsonl = ds_base / "evidence_before_fix/20261228_1439_epoch235_ev_0star_2m_right_of_paynspray_bay_wall_pin_npc_carjack_60s_gyro_aac.actions.jsonl"
    e235_mp4 = pathlib.Path(args.e235_mp4).resolve()

    geom_clips = [
        {"id": "clip1_e235_bay_wallpin", "short": "E235 Bay", "mp4": e235_mp4, "jsonl": e235_default_jsonl, "t_start": 2.0, "t_end": 18.0},
        {"id": "clip2_sell5_day_traffic", "short": "SELL5 Day", "mp4": ds_base / "gold_sell_runs/20261228_0747_epoch221_SELL5_v40_hybrid2_v188_karin_orlande_downtown_530_4phase_uncut_gyro_aac.mp4", "jsonl": None, "t_start": 54.0, "t_end": 73.0},
        {"id": "clip3_sell6_night_glare", "short": "SELL6 Night", "mp4": ds_base / "gold_sell_runs/20261228_0809_epoch222_SELL6_v40_hybrid2_v189_pfister_growler_night_11885_4phase_uncut_gyro_aac.mp4", "jsonl": None, "t_start": 148.0, "t_end": 167.0},
        {"id": "clip4_e241_shutter_arrival", "short": "E241 Shutter", "mp4": ds_base / "evidence_before_fix/20261228_1742_epoch241_v41_bev25cm_ev_2star_closed_paynspray_shutter_homing_busted_42s_gyro_aac.mp4", "jsonl": None, "t_start": 4.0, "t_end": 28.0},
    ]

    geom_per_cfg: Dict[str, Dict[str, Any]] = {cname: {} for cname, _, _, _, _ in configs_3}
    print("=== PART 1: 4-CLIP GEOMETRY BENCHMARK (V2 vs V3 P1-P3 vs V3 ALL-4 DAV2) ===", flush=True)
    for cspec in geom_clips:
        t0 = time.time()
        mp4_p = cspec["mp4"]
        jsonl_p = cspec["jsonl"] if cspec["jsonl"] is not None else mp4_p.with_suffix(".actions.jsonl")
        cached, src_fps, sd, zd = _run_dual_vision_cache(mp4_p, jsonl_p, cspec["t_start"], cspec["t_end"], v_base, v_dav2)
        global_max_sem_diff = max(global_max_sem_diff, sd)
        global_max_zwm_diff = max(global_max_zwm_diff, zd)
        dt = 1.0 / src_fps

        for cname, u1, u2, u3, dkey in configs_3:
            grid = geom.BEVV3ConfigurableGrid(use_p1_minimap=u1, use_p2_kalman=u2, use_p3_pitch_logodds=u3)
            open_clear = 0
            open_false_red = 0
            bay_l_vals, wall_a_vals = [], []
            shutter_fmax_vals = []
            road_mae_vals, slope_r2_vals = [], []
            pred_extra = 0
            min_ttc = 99.0
            max_track_hits: Dict[int, int] = {}

            for cf in cached:
                s = grid.step(cf["bgr"], cf[dkey], cf["sem_logits"], cf["cam_pose"], cf["det_hm_logits"], cf["det_wh"], cf["row"], dt=dt)
                t_vid = cf["t"]
                if s["center_road_frac"] >= 0.45 and s["center_wall_frac"] < 0.10:
                    open_clear += 1
                    if s["front_static_max"] >= 0.45:
                        open_false_red += 1
                if cspec["id"] == "clip1_e235_bay_wallpin" and (3.0 <= t_vid <= 12.0):
                    bay_l_vals.append(s["bay_left_occ"])
                    wall_a_vals.append(s["wall_ahead_occ"])
                if cspec["id"] == "clip4_e241_shutter_arrival" and (16.0 <= t_vid <= 26.0):
                    shutter_fmax_vals.append(s["front_static_max"])
                if s["road_depth_mae"] >= 0:
                    road_mae_vals.append(s["road_depth_mae"])
                if s["used_slope"]:
                    slope_r2_vals.append(s["slope_r2"])
                pred_extra += int(s["pred_extra_blocks"])
                if s["min_ttc_sec"] < min_ttc:
                    min_ttc = float(s["min_ttc_sec"])
                for tr in s["tracks"]:
                    tid = int(tr["id"])
                    if int(tr["hits"]) > max_track_hits.get(tid, 0):
                        max_track_hits[tid] = int(tr["hits"])

            cm: Dict[str, Any] = {
                "frames": len(cached),
                "wallPinDriftM": round(grid.cum_wallpin_drift_m, 4),
                "openRoadClearFrames": open_clear,
                "openRoadFalseRedFrames": open_false_red,
                "openRoadFalseRedPct": round(100.0 * open_false_red / max(1, open_clear), 2),
                "uniqueConfirmedTracks": len(max_track_hits),
                "predictiveDwaExtraBlocks": pred_extra,
                "minTtcSec": round(min_ttc, 2) if min_ttc <= geom.KF_TTC_MAX_SEC else 99.0,
                "roadPlaneDepthMae": round(float(np.mean(road_mae_vals)) if road_mae_vals else -1.0, 4),
                "pitchSlopeMeanR2": round(float(np.mean(slope_r2_vals)) if slope_r2_vals else 0.0, 3),
            }
            if bay_l_vals:
                cm["e235BayLeftOcc"] = round(float(np.mean(bay_l_vals)), 4)
                cm["e235WallAheadOcc"] = round(float(np.mean(wall_a_vals)), 4)
                cm["e235ContrastWallMinusBay"] = round(float(np.mean(wall_a_vals) - np.mean(bay_l_vals)), 4)
            if shutter_fmax_vals:
                cm["e241ShutterBlockedPct"] = round(100.0 * float(np.mean([v >= 0.45 for v in shutter_fmax_vals])), 1)
                cm["e241ShutterMeanFrontMax"] = round(float(np.mean(shutter_fmax_vals)), 3)
            geom_per_cfg[cname][cspec["id"]] = cm

        r_b = geom_per_cfg["v3_p123_baseline"][cspec["id"]]
        r_p4 = geom_per_cfg["v3_all4_dav2"][cspec["id"]]
        print(
            f"[Geom] {cspec['short']:12s} | falseRed P1-P3={r_b['openRoadFalseRedPct']}% -> All4={r_p4['openRoadFalseRedPct']}% | "
            f"roadMAE {r_b['roadPlaneDepthMae']} -> {r_p4['roadPlaneDepthMae']} | R2 {r_b['pitchSlopeMeanR2']} -> {r_p4['pitchSlopeMeanR2']} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    geom_summary: Dict[str, Any] = {}
    for cname, _, _, _, _ in configs_3:
        e235 = geom_per_cfg[cname]["clip1_e235_bay_wallpin"]
        s5 = geom_per_cfg[cname]["clip2_sell5_day_traffic"]
        s6 = geom_per_cfg[cname]["clip3_sell6_night_glare"]
        e241 = geom_per_cfg[cname]["clip4_e241_shutter_arrival"]
        tot_o = s5["openRoadClearFrames"] + s6["openRoadClearFrames"]
        tot_f = s5["openRoadFalseRedFrames"] + s6["openRoadFalseRedFrames"]
        geom_summary[cname] = {
            "e235WallPinDriftM": e235["wallPinDriftM"],
            "e235FalseRedPct": e235["openRoadFalseRedPct"],
            "e235WallAheadOcc": e235["e235WallAheadOcc"],
            "e235BayLeftOcc": e235["e235BayLeftOcc"],
            "e235ContrastWallMinusBay": e235["e235ContrastWallMinusBay"],
            "sell5DayFalseRedPct": s5["openRoadFalseRedPct"],
            "sell6NightFalseRedPct": s6["openRoadFalseRedPct"],
            "combinedDayNightFalseRedPct": round(100.0 * tot_f / max(1, tot_o), 2),
            "e241ShutterBlockedPct": e241["e241ShutterBlockedPct"],
            "e241ShutterMeanFrontMax": e241["e241ShutterMeanFrontMax"],
            "totalConfirmedTracksAll4Clips": sum(geom_per_cfg[cname][c["id"]]["uniqueConfirmedTracks"] for c in geom_clips),
            "totalPredDwaBlocksAll4Clips": sum(geom_per_cfg[cname][c["id"]]["predictiveDwaExtraBlocks"] for c in geom_clips),
            "sell5RoadDepthMae": s5["roadPlaneDepthMae"],
            "sell6RoadDepthMae": s6["roadPlaneDepthMae"],
            "sell5SlopeR2": s5["pitchSlopeMeanR2"],
            "sell6SlopeR2": s6["pitchSlopeMeanR2"],
        }

    # =========================================================================
    # PART 2: All 7 Real Crash Incidents (`V2` vs `V3 P1-P3` vs `V3 ALL-4 DAV2`)
    # =========================================================================
    print("\n=== PART 2: 7-INCIDENT REAL CRASH FORENSICS (V2 vs V3 P1-P3 vs V3 ALL-4 DAV2) ===", flush=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    incidents: List[Dict[str, Any]] = list(manifest.get("incidents", []))
    for supp in manifest.get("supplementalDriveOnlyIncidents", []):
        if e235_mp4.is_file() and pathlib.Path(supp["jsonlPath"]).is_file():
            incidents.append({
                "id": supp["id"],
                "title": "E235 c07 2m Right of Open Pay 'n' Spray Bay Dark-Wall Pin",
                "category": "dark_concrete_wall_monocular_depth_inversion",
                "lighting": "daytime_shaded_alley_glowing_bay",
                "mp4Path": str(e235_mp4),
                "jsonlPath": supp["jsonlPath"],
                "t_impact_sec": float(supp["t_impact_sec"]),
                "crashCause": supp["crashCause"],
            })

    verdict_colors = {
        "CONTROLLER_IGNORED_BEV_WARNING": (85, 220, 255),
        "PERCEPTION_BLINDSPOT_FIXED_BY_V3": (110, 235, 130),
        "PERCEPTION_BLINDSPOT_NEEDS_P4_DAV2": (125, 150, 255),
        "MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION": (245, 185, 110),
    }
    short_v_map = {
        "CONTROLLER_IGNORED_BEV_WARNING": "CTRL_IGNORED_BEV",
        "PERCEPTION_BLINDSPOT_FIXED_BY_V3": "V2_BLIND_FIXED",
        "PERCEPTION_BLINDSPOT_NEEDS_P4_DAV2": "STILL_BLIND",
        "MIXED_DYNAMIC_SQUEEZE_OR_LATE_INTRUSION": "LATE_SIDE_OR_SQUEEZE",
    }

    crash_reports: List[Dict[str, Any]] = []
    sheet_rows: List[np.ndarray] = []

    for inc_i, inc in enumerate(incidents, start=1):
        t0 = time.time()
        mp4_p = pathlib.Path(inc["mp4Path"])
        jsonl_p = pathlib.Path(inc["jsonlPath"])
        t_impact = float(inc["t_impact_sec"])
        t_eval_start = max(0.0, t_impact - cf_mod.PRE_IMPACT_EVAL_SEC - cf_mod.WARMUP_BEFORE_WINDOW_SEC)
        t_eval_end = t_impact + cf_mod.POST_IMPACT_TAIL_SEC
        t_snap_target = max(t_eval_start + 0.5, t_impact - cf_mod.DECISION_SNAPSHOT_LEAD_SEC)

        cached, src_fps, sd, zd = _run_dual_vision_cache(mp4_p, jsonl_p, t_eval_start, t_eval_end, v_base, v_dav2)
        global_max_sem_diff = max(global_max_sem_diff, sd)
        global_max_zwm_diff = max(global_max_zwm_diff, zd)
        dt = 1.0 / src_fps

        traces: Dict[str, List[Dict[str, Any]]] = {cname: [] for cname, _, _, _, _ in configs_3}
        snaps: Dict[str, Any] = {}

        for cname, u1, u2, u3, dkey in configs_3:
            grid = geom.BEVV3ConfigurableGrid(use_p1_minimap=u1, use_p2_kalman=u2, use_p3_pitch_logodds=u3)
            best_dt = 1e9
            for cf in cached:
                sinfo = grid.step(cf["bgr"], cf[dkey], cf["sem_logits"], cf["cam_pose"], cf["det_hm_logits"], cf["det_wh"], cf["row"], dt=dt)
                ctrl = cf["ctrl"]
                c_idx = cf_mod._cmd_arc_idx(ctrl["lx"])
                cmd_arc = sinfo["arcs"][c_idx]
                cmd_clear = float(cmd_arc["clear_m"])
                cmd_pred_blk = bool(cmd_arc.get("pred_blocked", False))
                cmd_blocked = (cmd_clear <= cf_mod.WARN_CMD_CLEAR_THRESH_M) or (abs(ctrl["lx"]) <= 0.35 and sinfo["front_static_max"] >= 0.45)
                ttc_warn = (sinfo["min_ttc_sec"] <= cf_mod.WARN_TTC_THRESH_SEC) or cmd_pred_blk
                warn = cmd_blocked or ttc_warn
                traces[cname].append({
                    "t": cf["t"],
                    "vMps": float(sinfo["v_mps"]),
                    "cmdIdx": c_idx,
                    "cmdClearM": cmd_clear,
                    "bestFwdClearM": float(sinfo["best_fwd_clear_m"]),
                    "bestRevClearM": float(sinfo["best_rev_clear_m"]),
                    "frontStaticMax": float(sinfo["front_static_max"]),
                    "minTtcSec": float(sinfo["min_ttc_sec"]),
                    "numTracks": len(sinfo["tracks"]),
                    "cmdBlocked": cmd_blocked,
                    "cmdPredBlocked": cmd_pred_blk,
                    "ttcWarn": ttc_warn,
                    "warn": warn,
                    "pitchDeg": float(sinfo["pitch_deg"]),
                    "mmConf": float(sinfo["mm_conf"]),
                    "r2": ctrl["r2"],
                    "l2": ctrl["l2"],
                    "lx": ctrl["lx"],
                    "pos": ctrl["pos"],
                    "liveBevFwdM": ctrl["liveBevFwdM"],
                })
                if abs(cf["t"] - t_snap_target) < best_dt:
                    best_dt = abs(cf["t"] - t_snap_target)
                    g_copy = geom.BEVV3ConfigurableGrid(use_p1_minimap=u1, use_p2_kalman=u2, use_p3_pitch_logodds=u3)
                    g_copy.static_occ = grid.static_occ.copy()
                    g_copy.dyn_occ = grid.dyn_occ.copy()
                    g_copy.water_occ = grid.water_occ.copy()
                    g_copy.road_free = grid.road_free.copy()
                    g_copy.mm_bldg = grid.mm_bldg.copy()
                    g_copy.mm_road = grid.mm_road.copy()
                    g_copy.mm_gps = grid.mm_gps.copy()
                    snaps[cname] = {
                        "t": cf["t"], "bgr": cf["bgr"], "ctrl": ctrl, "cmdIdx": c_idx,
                        "depth_base": cf["depth_base"], "depth_dav2": cf["depth_dav2"],
                        "grid": g_copy, "sinfo": sinfo,
                    }

        m_v2 = cf_mod._compute_warn_metrics(traces["v2_baseline"], t_impact)
        m_p123 = cf_mod._compute_warn_metrics(traces["v3_p123_baseline"], t_impact)
        m_all4 = cf_mod._compute_warn_metrics(traces["v3_all4_dav2"], t_impact)

        pre15 = [x for x in traces["v3_all4_dav2"] if (t_impact - 1.5) <= x["t"] <= t_impact]
        pos_counts: Dict[str, int] = {}
        for x in pre15:
            pos_counts[x["pos"]] = pos_counts.get(x["pos"], 0) + 1
        dom_pos = max(pos_counts.items(), key=lambda kv: kv[1])[0] if pos_counts else "unknown"
        ctrl_pre = {
            "dominantPos": dom_pos,
            "meanR2Last1p5s": round(float(np.mean([x["r2"] for x in pre15])), 3) if pre15 else 0.0,
            "meanL2Last1p5s": round(float(np.mean([x["l2"] for x in pre15])), 3) if pre15 else 0.0,
            "meanAbsLxLast1p5s": round(float(np.mean([abs(x["lx"]) for x in pre15])), 3) if pre15 else 0.0,
            "meanSpeedMpsLast1p5s": round(float(np.mean([x["vMps"] for x in pre15])), 2) if pre15 else 0.0,
        }

        attr_p123 = cf_mod._attribute_crash(m_v2, m_p123, ctrl_pre)
        attr_all4 = cf_mod._attribute_crash(m_v2, m_all4, ctrl_pre)
        p4_delta = {
            "sustainedLeadGainVsP123Ms": m_all4["sustainedWarnLeadMs"] - m_p123["sustainedWarnLeadMs"],
            "firstWarnGainVsP123Ms": m_all4["firstWarnLeadMs"] - m_p123["firstWarnLeadMs"],
            "warnDuty2sGainVsP123Pct": round(m_all4["warnDutyLast2sPct"] - m_p123["warnDutyLast2sPct"], 1),
            "warnDuty1sGainVsP123Pct": round(m_all4["warnDutyLast1sPct"] - m_p123["warnDutyLast1sPct"], 1),
            "frontStaticMaxDeltaVsP123": round(m_all4["meanFrontStaticMaxLast1p5s"] - m_p123["meanFrontStaticMaxLast1p5s"], 3),
            "cmdClearDeltaVsP123M": round(m_all4["meanCmdClearLast1p5sM"] - m_p123["meanCmdClearLast1p5sM"], 2),
        }

        crash_reports.append({
            "id": inc["id"],
            "title": inc["title"],
            "tImpactSec": t_impact,
            "liveControllerPreImpact": ctrl_pre,
            "v2Baseline": m_v2,
            "v3P123Baseline": m_p123,
            "v3All4Dav2": m_all4,
            "p4Dav2DeltaVsP123": p4_delta,
            "attributionP123": attr_p123,
            "attributionAll4Dav2": attr_all4,
        })

        # Render 4-column comparison row (`440 * 4 = 1760 px` wide!)
        sv2, sp123, sall4 = snaps["v2_baseline"], snaps["v3_p123_baseline"], snaps["v3_all4_dav2"]
        col1 = _render_video_col_with_depth_pip(
            sall4["bgr"], sall4["depth_base"], sall4["depth_dav2"],
            inc_i, inc["title"], sall4["t"], t_impact, sall4["ctrl"],
        )
        col2 = cf_mod._render_forensic_bev_mini(
            sv2["grid"], sv2["sinfo"], sv2["cmdIdx"],
            "V2 Baseline (coreml_v33)",
            f"SustLead={m_v2['sustainedWarnLeadMs']}ms | First={m_v2['firstWarnLeadMs']}ms",
            f"Duty 2s={m_v2['warnDutyLast2sPct']:.0f}% 1s={m_v2['warnDutyLast1sPct']:.0f}% | fMax={m_v2['meanFrontStaticMaxLast1p5s']:.2f}",
            badge_text=f"V2: {'WARNED' if m_v2['sustainedWarnLeadMs']>=600 else 'WEAK/BLIND'} (CmdClr={m_v2['meanCmdClearLast1p5sM']:.2f}m)",
            badge_bgr=(140, 215, 255) if m_v2["sustainedWarnLeadMs"] >= 600 else (120, 120, 165),
        )
        col3 = cf_mod._render_forensic_bev_mini(
            sp123["grid"], sp123["sinfo"], sp123["cmdIdx"],
            "V3 P1+P2+P3 (Baseline Depth)",
            f"SustLead={m_p123['sustainedWarnLeadMs']}ms | First={m_p123['firstWarnLeadMs']}ms",
            f"Duty 2s={m_p123['warnDutyLast2sPct']:.0f}% 1s={m_p123['warnDutyLast1sPct']:.0f}% | TTC={m_p123['minTtcPreImpactSec']:.2f}s",
            badge_text=f"P1-P3: {short_v_map.get(attr_p123['verdict'], attr_p123['verdict'])} (fMax={m_p123['meanFrontStaticMaxLast1p5s']:.2f})",
            badge_bgr=verdict_colors.get(attr_p123["verdict"], (180, 220, 240)),
        )
        col4 = cf_mod._render_forensic_bev_mini(
            sall4["grid"], sall4["sinfo"], sall4["cmdIdx"],
            "V3 FULL ALL-4-PILLARS (+P4 DAV2)",
            f"SustLead={m_all4['sustainedWarnLeadMs']}ms ({p4_delta['sustainedLeadGainVsP123Ms']:+d}ms vs P1-3)",
            f"Duty 2s={m_all4['warnDutyLast2sPct']:.0f}% 1s={m_all4['warnDutyLast1sPct']:.0f}% | TTC={m_all4['minTtcPreImpactSec']:.2f}s",
            badge_text=f"ALL4: {short_v_map.get(attr_all4['verdict'], attr_all4['verdict'])} -> {attr_all4['counterfactualOutcome'][:24]}",
            badge_bgr=verdict_colors.get(attr_all4["verdict"], (180, 220, 240)),
        )
        sheet_rows.append(np.concatenate([col1, col2, col3, col4], axis=1))
        print(
            f"[Crash {inc_i}/7] {inc['id']:42s} | "
            f"V2={m_v2['sustainedWarnLeadMs']:4d}ms({m_v2['warnDutyLast2sPct']:3.0f}%) | "
            f"P1-3={m_p123['sustainedWarnLeadMs']:4d}ms({m_p123['warnDutyLast2sPct']:3.0f}% 1s={m_p123['warnDutyLast1sPct']:3.0f}%) -> "
            f"ALL4={m_all4['sustainedWarnLeadMs']:4d}ms({m_all4['warnDutyLast2sPct']:3.0f}% 1s={m_all4['warnDutyLast1sPct']:3.0f}% fMax={m_all4['meanFrontStaticMaxLast1p5s']:.2f}) | "
            f"{attr_all4['verdict']} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    sheet_img = np.concatenate(sheet_rows, axis=0)
    sheet_out = out_dir / "bev_v3_all4pillars_crash_sheet.png"
    cv2.imwrite(str(sheet_out), sheet_img)
    shutil.copy2(sheet_out, artifact_dir / sheet_out.name)

    def _agg_crash(key: str) -> Dict[str, Any]:
        return {
            "meanSustainedLeadMs": round(float(np.mean([r[key]["sustainedWarnLeadMs"] for r in crash_reports])), 1),
            "meanFirstWarnLeadMs": round(float(np.mean([r[key]["firstWarnLeadMs"] for r in crash_reports])), 1),
            "meanWarnDuty2sPct": round(float(np.mean([r[key]["warnDutyLast2sPct"] for r in crash_reports])), 1),
            "meanWarnDuty1sPct": round(float(np.mean([r[key]["warnDutyLast1sPct"] for r in crash_reports])), 1),
            "meanFrontStaticMax1p5s": round(float(np.mean([r[key]["meanFrontStaticMaxLast1p5s"] for r in crash_reports])), 3),
        }

    v_hist_p123: Dict[str, int] = {}
    v_hist_all4: Dict[str, int] = {}
    o_hist_all4: Dict[str, int] = {}
    for r in crash_reports:
        vp = r["attributionP123"]["verdict"]
        va = r["attributionAll4Dav2"]["verdict"]
        oa = r["attributionAll4Dav2"]["counterfactualOutcome"]
        v_hist_p123[vp] = v_hist_p123.get(vp, 0) + 1
        v_hist_all4[va] = v_hist_all4.get(va, 0) + 1
        o_hist_all4[oa] = o_hist_all4.get(oa, 0) + 1

    report = {
        "schemaVersion": 1,
        "experiment": "bev_v3_true_all4_pillars_eval",
        "realVisionV31Used": True,
        "syntheticOverlaysUsed": False,
        "models": {"baseline": str(base_model_p), "p4Dav2": str(dav2_model_p)},
        "frozenParityCheck": {
            "maxAbsSemLogitsDiff": global_max_sem_diff,
            "maxAbsZwmDiff": global_max_zwm_diff,
            "bitExactNonDepthParity": bool(global_max_sem_diff == 0.0 and global_max_zwm_diff == 0.0),
        },
        "outputs": {
            "crashSheetPng": str(sheet_out),
            "artifactCrashSheetPng": str(artifact_dir / sheet_out.name),
        },
        "part1Geometry4ClipsSummary": geom_summary,
        "part1GeometryPerClip": geom_per_cfg,
        "part2Crash7IncidentsSummary": {
            "v2Baseline": _agg_crash("v2Baseline"),
            "v3P123Baseline": _agg_crash("v3P123Baseline"),
            "v3All4Dav2": _agg_crash("v3All4Dav2"),
            "verdictBreakdownP123": v_hist_p123,
            "verdictBreakdownAll4Dav2": v_hist_all4,
            "counterfactualBreakdownAll4Dav2": o_hist_all4,
        },
        "part2CrashIncidents": crash_reports,
    }

    rep_out = out_dir / "bev_v3_all4pillars_report.json"
    rep_out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    shutil.copy2(rep_out, artifact_dir / rep_out.name)
    print("\n=== ALL-4-PILLAR GEOMETRY SUMMARY ===")
    print(json.dumps(geom_summary, indent=2))
    print("\n=== ALL-4-PILLAR 7-CRASH SUMMARY ===")
    print(json.dumps(report["part2Crash7IncidentsSummary"], indent=2))
    print(f"\nFrozen Parity Check: maxSemDiff={global_max_sem_diff}, maxZwmDiff={global_max_zwm_diff}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="BEV V3 True All-4-Pillar Evaluation (V2 vs P1-P3 vs P1-P4 DAV2)")
    ap.add_argument("--repo-root", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
    ap.add_argument("--manifest", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/bev_v3_crash_manifest.json")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/hud_review/bev_v3_exp")
    ap.add_argument("--artifact-dir", default="/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp")
    ap.add_argument("--e235-mp4", default="/Users/hsucw/.gemini/antigravity/brain/33e04cb5-c872-45f7-816b-13e0d7218830/scratch/e235_bay_tmp.mp4")
    args = ap.parse_args()
    run_all4_eval(args)


if __name__ == "__main__":
    main()
