#!/usr/bin/env python3
"""
extract_v41_delta40.py — Zero-RGB-Copy Streaming `VisionV31` Extractor for the 40 New E169-E230 AI GOLD Clips
+ Read-Only `nav_cond8` & `is_sell_run` Backfiller for Existing 357K V4.0 Shards (`shard_232k` + `base_125k`)!

Key Engineering & Disk-Safety Guarantees:
  1. **Zero Disk RGB Bloat (`0 GB` RGB memmap written to disk!)**:
     - `gta-v40-l4-run1` has `~33 GB` free disk. Writing `47K` raw RGB frames would consume `20.8 GB`!
     - Because V4.1 Phase-B freezes the entire Phase-A physics/vision trunk (`fast_phase_b`), Phase-B ONLY
       needs `z_wm_v3_64x18x32.f16` (`~3.4 GB` for 47K frames!), `teacher_obj_boxes_6x6.f32` (`~6.8 MB`),
       `teacher_road_cx.f32`, `teacher_has_road.u8`, `student_depth_cue_v40.npz`, and `v40_meta.npz`
       (including `nav_cond8 [N, 8]`, `pedal_gt [N]`, `is_sell_run [N]`, `is_dagger_v40 [N]`)!
     - Streams each MP4 clip-by-clip at 25 Hz directly through frozen `VisionV31` on L4 GPU -> total disk
       footprint **`< 4.5 GB`** (`~28+ GB` free disk preserved!) and finishes 40 clips in **`~4–7 min`** on L4!
  2. **Strict Zero-Junk Allow-List & Leak Guard**:
     - Enforces `v41_delta40_manifest.json` (`bucket.startswith("gold_")`, `trainingEligible == True`,
       `isZeroHudClean != False`) AND rejects any path matching `.NO_TRAIN_EVIDENCE`, `evidence_before_fix/`,
       `hud_review/`, `quarantine*`, or visual HUD burn-in!
     - Deduplicates against existing `~/v40_train_workspace/shards/pack_v40_summary.json` so zero clips overlap!
  3. **Read-Only Legacy 357K `nav_cond8` Backfill (Zero Domain Shortcut `#1706`)**:
     - Never modifies `~/v40_train_workspace/` or `~/v3_work/v3_cache/`!
     - For `shard_232k` (`232,049f`): aligns companion `.actions.jsonl` files from `v40_raw_staging` (or
       JSONL-only GCS fetch) by `(ep_id, ts_sec)` to recover FULL 8D `nav_cond8` on E86–E168 clips AND
       falls back to reconstructing partial `nav_cond8` from `v40_meta.npz` (`has_nav_lbl`, `nav_hint`,
       `route_dest_dist_norm`, `route_dest_in_minimap`) wherever older E02–E85 AI clips have GPS labels
       (keeping Human Masterclass packs strictly `[0]*8`, `nav_valid = 0`).
     - Also flags `is_sell_run = 1` for SELL #1/#2 in `shard_232k` AND SELL #3/#4/#5/#6 in `v41_delta40`
       so ALL `6/6` sell runs receive boosted Phase-B sampling!
     - Writes standalone `<out>/shard_232k_v41_aux.npz` (`~3 MB`) + `<out>/base_125k_v41_aux.npz` (`~1 MB`).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    ACT_DIM,
    IMG_H,
    IMG_W,
    NUM_GAME_STATES,
    SEM_H,
    SEM_W,
    WM_CH,
    WM_H,
    WM_W,
    VisionV3_ConvNeXtFemto,
)
from models_v32 import compute_depth_cue_3band_torch
from models_v40 import AUDIO_FEAT_DIM, SKILL_NAMES_12
from models_v41 import NAV_COND_DIM, pack_nav_cond8_from_row
from pack_v40_memmap_shard import (
    FORBIDDEN_TRAIN_DIR_RE,
    HUD_BAD_PATH_RE,
    _clamp,
    apply_cpu_worker_throttle,
    check_k6_negative_pair,
    compute_row_labels,
    decode_clip_rgb288x512_throttled,
    detect_menu_or_map_rgb,
    detect_visual_hud_burnin,
    has_no_train_sentinel,
    load_companion_telemetry,
    resolve_video_timebase_alignment,
)
from gcp_v40_step2_world_model import MAX_OBJ_BOXES, _extract_top6_boxes_fast_np, _find_meta_npz

GOLD_BUCKET_PREFIX = "gold_"
SELL_FILENAME_RE = re.compile(r"(?:^|[_\-/])(FIRST_SELL|SELL\d+|sell_run|gold_sell_runs)(?:$|[_\-/.])", re.I)


def _is_sell_clip(mp4_path: pathlib.Path, bucket: str = "") -> bool:
    return (bucket.strip().lower() == "gold_sell_runs") or bool(SELL_FILENAME_RE.search(mp4_path.as_posix()))


def _load_raw_jsonl_rows_with_nav(mp4_path: pathlib.Path) -> Tuple[List[float], List[np.ndarray], Dict[str, Any]]:
    """
    Load raw JSONL lines alongside `mp4_path` to extract exact 8D `nav_cond` aligned to `t_rel` timestamps
    using the identical timebase normalization as `pack_v40_memmap_shard.py`.
    """
    parent = mp4_path.parent
    cands = [
        mp4_path.with_suffix(".actions.jsonl"),
        mp4_path.with_suffix(".telemetry.jsonl"),
        parent / "actions.jsonl",
        parent / "telemetry.jsonl",
    ]
    jsonl_p = next((p for p in cands if p.is_file()), None)
    if jsonl_p is None:
        return [], [], {"found": False, "path": ""}

    raw_rows: List[Dict[str, Any]] = []
    with open(jsonl_p, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                raw_rows.append(obj)

    if not raw_rows:
        return [], [], {"found": True, "path": str(jsonl_p), "rows": 0}

    # Extract timestamps matching `pack_v40_memmap_shard.py` (`tSec` / `srcTSec` / `monotonicNs` / `timestampSec` / `frameIdx`)
    t_vals: List[float] = []
    nav_vals: List[np.ndarray] = []
    first_mono: Optional[float] = None
    first_ts: Optional[float] = None
    fps_est = float(raw_rows[0].get("fps") or 30.0)
    if not math.isfinite(fps_est) or fps_est < 1.0 or fps_est > 240.0:
        fps_est = 30.0

    for idx, r in enumerate(raw_rows):
        t_v: Optional[float] = None
        if r.get("tSec") is not None:
            try:
                fv = float(r["tSec"])
                if math.isfinite(fv):
                    t_v = fv
            except (TypeError, ValueError):
                pass
        if t_v is None and r.get("monotonicNs") is not None:
            try:
                mv = float(r["monotonicNs"]) * 1e-9
                if math.isfinite(mv):
                    if first_mono is None:
                        first_mono = mv
                    t_v = max(0.0, mv - first_mono)
            except (TypeError, ValueError):
                pass
        if t_v is None and r.get("timestampSec") is not None:
            try:
                tv = float(r["timestampSec"])
                if math.isfinite(tv):
                    if first_ts is None:
                        first_ts = tv
                    t_v = max(0.0, tv - first_ts)
            except (TypeError, ValueError):
                pass
        if t_v is None:
            fi = r.get("frameIdx", r.get("frameIndex", idx))
            try:
                t_v = float(fi) / fps_est
            except (TypeError, ValueError):
                t_v = float(idx) / fps_est

        t_vals.append(float(t_v))
        nav_vals.append(pack_nav_cond8_from_row(r))

    # Normalize to start at 0.0 if monotonically offset
    if t_vals and t_vals[0] > 0.5:
        t0 = t_vals[0]
        t_vals = [max(0.0, t - t0) for t in t_vals]

    # Enforce monotonic order for bisect
    for i in range(1, len(t_vals)):
        if t_vals[i] < t_vals[i - 1]:
            t_vals[i] = t_vals[i - 1]

    n_valid = int(sum(1 for nv in nav_vals if nv[0] > 0.5))
    return t_vals, nav_vals, {"found": True, "path": str(jsonl_p), "rows": len(raw_rows), "nav_valid_rows": n_valid}


def _reconstruct_partial_nav_cond8_from_meta(meta: Dict[str, Any], total_n: int) -> np.ndarray:
    """
    Fallback partial `nav_cond8` reconstruction from existing `v40_meta.npz` / `v3_meta.npz` fields
    (`has_nav_lbl`/`has_gps`, `nav_hint`, `route_dest_dist_norm`, `route_dest_in_minimap`),
    strictly keeping `is_human_demo == 1` as `[0]*8` (`nav_valid = 0`) so `nav_valid == 1` is NOT
    a 100% shortcut for `delta40` (`#1706` Invariant #2)!
    """
    nav8 = np.zeros((total_n, NAV_COND_DIM), dtype=np.float32)
    is_human = (
        meta["is_human_demo"].astype(np.uint8)
        if ("is_human_demo" in meta and len(meta["is_human_demo"]) == total_n)
        else np.zeros((total_n,), dtype=np.uint8)
    )
    has_gps = (
        meta["has_gps"].astype(np.uint8)
        if ("has_gps" in meta and len(meta["has_gps"]) == total_n)
        else (
            meta["has_nav_lbl"].astype(np.uint8)
            if ("has_nav_lbl" in meta and len(meta["has_nav_lbl"]) == total_n)
            else np.zeros((total_n,), dtype=np.uint8)
        )
    )
    nav_hint = (
        np.clip(meta["nav_hint"].astype(np.float32), -1.0, 1.0)
        if ("nav_hint" in meta and len(meta["nav_hint"]) == total_n)
        else np.zeros((total_n,), dtype=np.float32)
    )
    dest_dist = (
        np.clip(meta["route_dest_dist_norm"].astype(np.float32), 0.0, 1.0)
        if ("route_dest_dist_norm" in meta and len(meta["route_dest_dist_norm"]) == total_n)
        else np.ones((total_n,), dtype=np.float32)
    )
    dest_in_mm = (
        (meta["route_dest_in_minimap"].astype(np.uint8) > 0)
        if ("route_dest_in_minimap" in meta and len(meta["route_dest_in_minimap"]) == total_n)
        else np.zeros((total_n,), dtype=bool)
    )

    valid_mask = (has_gps > 0) & (is_human == 0)
    if np.any(valid_mask):
        nav8[valid_mask, 0] = 1.0
        nav8[valid_mask, 1] = 0.85
        nav8[valid_mask, 2] = nav_hint[valid_mask]
        nav8[valid_mask, 3] = nav_hint[valid_mask]
        nav8[valid_mask, 4] = nav_hint[valid_mask]
        # Partial legacy meta lacks explicit lookahead curvature -> keep [5, 6] neutral 0.0
        nav8[valid_mask, 5] = 0.0
        nav8[valid_mask, 6] = 0.0
        dm = valid_mask & dest_in_mm
        nav8[dm, 7] = np.clip(1.0 - dest_dist[dm], 0.0, 1.0)
    return nav8


def backfill_existing_shard_nav_cond8(
    shard_dir: str,
    out_aux_npz: str,
    raw_jsonl_dirs: Sequence[str] = (),
    shard_label: str = "shard",
) -> Dict[str, Any]:
    """
    Strictly READ-ONLY backfill of `nav_cond8 [N, 8]`, `is_sell_run [N]`, and `is_dagger_v40 [N]`
    for an existing V3/V4.0 shard (`base_125k` or `shard_232k`), saving into a standalone `.npz` file!
    """
    meta_p = _find_meta_npz(shard_dir)
    meta = dict(np.load(meta_p, allow_pickle=True))
    total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))

    # Start with partial meta reconstruction (so even clips without raw JSONLs retain clean GPS nav_cond!)
    nav8 = _reconstruct_partial_nav_cond8_from_meta(meta, total_n)
    partial_valid_n = int((nav8[:, 0] > 0.5).sum())
    is_sell = np.zeros((total_n,), dtype=np.uint8)
    is_dagger = np.zeros((total_n,), dtype=np.uint8)

    ep_id = meta["ep_id"].astype(np.int32)
    ts_sec = meta["ts_sec"].astype(np.float32)

    # Index available companion `.actions.jsonl` files by stem across `raw_jsonl_dirs`
    jsonl_by_stem: Dict[str, pathlib.Path] = {}
    for d in raw_jsonl_dirs:
        if not d or not os.path.isdir(d):
            continue
        for jp in pathlib.Path(d).rglob("*.actions.jsonl"):
            if has_no_train_sentinel(jp) is not None:
                continue
            stem = jp.name[: -len(".actions.jsonl")]
            jsonl_by_stem[stem] = jp

    full8_ep_matched = 0
    full8_frames_upgraded = 0
    sell_ep_matched = 0
    skipped_split_or_bridged_eps = 0
    skipped_misaligned_eps = 0
    nav_hint_meta = (
        np.clip(meta["nav_hint"].astype(np.float32), -1.0, 1.0)
        if ("nav_hint" in meta and len(meta["nav_hint"]) == total_n)
        else np.zeros((total_n,), dtype=np.float32)
    )
    has_gps_meta = (
        meta["has_gps"].astype(np.uint8)
        if ("has_gps" in meta and len(meta["has_gps"]) == total_n)
        else (
            meta["has_nav_lbl"].astype(np.uint8)
            if ("has_nav_lbl" in meta and len(meta["has_nav_lbl"]) == total_n)
            else np.zeros((total_n,), dtype=np.uint8)
        )
    )
    summary_p = pathlib.Path(shard_dir) / "pack_v40_summary.json"
    if summary_p.is_file():
        summ = json.loads(summary_p.read_text(encoding="utf-8"))
        ep_to_rows: Dict[int, np.ndarray] = {}
        # Build fast ep_id -> frame indices map
        order = np.argsort(ep_id, kind="stable")
        sorted_ep = ep_id[order]
        uniq_ep, starts, counts = np.unique(sorted_ep, return_index=True, return_counts=True)
        for u, s, c in zip(uniq_ep.tolist(), starts.tolist(), counts.tolist()):
            ep_to_rows[int(u)] = order[s : s + c]

        # Count how many sub-episodes share each MP4 stem (split clips reset `ts_sec` to 0 -> keep exact partial meta!)
        stem_ep_counts: Dict[str, int] = {}
        for ep_rec in summ.get("episodes") or []:
            mp4_s = str(ep_rec.get("mp4") or "")
            if mp4_s:
                st = pathlib.Path(mp4_s).stem
                stem_ep_counts[st] = stem_ep_counts.get(st, 0) + 1

        jsonl_cache: Dict[str, Tuple[List[float], List[np.ndarray]]] = {}
        for ep_rec in summ.get("episodes") or []:
            eid = int(ep_rec.get("ep_id", -1))
            f_idxs = ep_to_rows.get(eid)
            if f_idxs is None or len(f_idxs) == 0:
                continue
            mp4_str = str(ep_rec.get("mp4") or "")
            mp4_p = pathlib.Path(mp4_str)
            if _is_sell_clip(mp4_p):
                is_sell[f_idxs] = 1
                sell_ep_matched += 1

            stem = mp4_p.stem
            # Blocker #2 safety guard: skip raw-JSONL overwrite for split clips (`>1` sub-ep) or `timebase_bridged`!
            if stem_ep_counts.get(stem, 0) > 1 or bool(ep_rec.get("timebase_bridged", False)):
                skipped_split_or_bridged_eps += 1
                continue

            jp = jsonl_by_stem.get(stem)
            if jp is None:
                continue
            if stem not in jsonl_cache:
                t_vals, nav_vals, info = _load_raw_jsonl_rows_with_nav(jp.with_name(stem + ".mp4"))
                # `_load_raw_jsonl_rows_with_nav` looks for `<stem>.actions.jsonl` next to `<stem>.mp4` -> exact match!
                jsonl_cache[stem] = (t_vals, nav_vals)
            t_vals, nav_vals = jsonl_cache[stem]
            if not t_vals:
                continue
            has_any_active = any(nv[0] > 0.5 for nv in nav_vals)
            if not has_any_active:
                continue

            t_ep = ts_sec[f_idxs]
            # Align episode-local `ts_sec` against raw JSONL `t_vals` into a temporary buffer FIRST
            t_offset = float(t_ep[0]) if len(t_ep) > 0 and float(t_ep[0]) > 0.5 else 0.0
            cand_nav8 = np.zeros((len(f_idxs), NAV_COND_DIM), dtype=np.float32)
            for loc_i, gi in enumerate(f_idxs.tolist()):
                tq = max(0.0, float(ts_sec[gi]) - t_offset)
                pos = bisect.bisect_left(t_vals, tq)
                best_j = 0
                best_dt = float("inf")
                for cj in (pos - 1, pos):
                    if 0 <= cj < len(t_vals):
                        dt = abs(t_vals[cj] - tq)
                        if dt < best_dt:
                            best_dt = dt
                            best_j = cj
                cand_nav8[loc_i] = nav_vals[best_j]

            # Alignment sanity gate (`#1713` Blocker #2): verify matched `nav_steer` agrees with `meta["nav_hint"]` (< 0.05)!
            chk_mask = (cand_nav8[:, 0] > 0.5) & (has_gps_meta[f_idxs] > 0)
            if np.any(chk_mask):
                mean_steer_diff = float(np.mean(np.abs(cand_nav8[chk_mask, 2] - nav_hint_meta[f_idxs[chk_mask]])))
                if mean_steer_diff >= 0.05:
                    skipped_misaligned_eps += 1
                    continue

            nav8[f_idxs] = cand_nav8
            full8_ep_matched += 1
            full8_frames_upgraded += int((cand_nav8[:, 0] > 0.5).sum())

    # Enforce strict nav_valid == 0 zero-masking invariant on every single row!
    off_mask = nav8[:, 0] < 0.5
    nav8[off_mask] = 0.0
    assert np.all(np.isfinite(nav8)), f"Non-finite values in backfilled nav_cond8 ({shard_label})"

    os.makedirs(os.path.dirname(os.path.abspath(out_aux_npz)), exist_ok=True)
    np.savez_compressed(
        out_aux_npz,
        total_n=np.int64(total_n),
        nav_cond8=nav8.astype(np.float32),
        is_sell_run=is_sell.astype(np.uint8),
        is_dagger_v40=is_dagger.astype(np.uint8),
    )

    final_valid_n = int((nav8[:, 0] > 0.5).sum())
    stats = {
        "shard_label": shard_label,
        "shard_dir": shard_dir,
        "out_aux_npz": out_aux_npz,
        "total_n": total_n,
        "partial_meta_nav_valid": partial_valid_n,
        "full8_episodes_matched": full8_ep_matched,
        "full8_frames_upgraded": full8_frames_upgraded,
        "skipped_split_or_bridged_eps": skipped_split_or_bridged_eps,
        "skipped_misaligned_eps": skipped_misaligned_eps,
        "final_nav_valid_frames": final_valid_n,
        "final_nav_valid_pct": round(100.0 * final_valid_n / max(1, total_n), 2),
        "sell_episodes_flagged": sell_ep_matched,
        "sell_frames_flagged": int(is_sell.sum()),
    }
    print(f"[V4.1 Backfill {shard_label}] {json.dumps(stats)}", flush=True)
    return stats


def _collect_delta40_candidates(
    raw_dir: pathlib.Path,
    manifest_json: str = "",
    existing_v40_summary_json: str = "",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Strictly collect ONLY clean `0%-HUD` AI GOLD clips from `v41_delta40_manifest.json` (or `raw_dir`),
    rejecting any forbidden/evidence/HUD/quarantine files and deduplicating against existing V4.0 shards!
    """
    existing_stems: Set[str] = set()
    if existing_v40_summary_json and os.path.isfile(existing_v40_summary_json):
        try:
            summ = json.loads(pathlib.Path(existing_v40_summary_json).read_text(encoding="utf-8"))
            for ep in summ.get("episodes") or []:
                mp4_s = str(ep.get("mp4") or "")
                if mp4_s:
                    existing_stems.add(pathlib.Path(mp4_s).stem)
        except Exception:
            pass

    rejected: List[Dict[str, str]] = []
    candidates: List[Dict[str, Any]] = []
    seen_stems: Set[str] = set()

    # Index all local MP4s inside `raw_dir` (skipping forbidden paths immediately!)
    mp4_by_name: Dict[str, pathlib.Path] = {}
    for p in sorted(raw_dir.rglob("*.mp4")):
        bad = has_no_train_sentinel(p)
        if bad is not None:
            rejected.append({"path": str(p), "reason": bad})
            continue
        if HUD_BAD_PATH_RE.search(p.as_posix()):
            rejected.append({"path": str(p), "reason": "hud_bad_path"})
            continue
        mp4_by_name[p.name] = p

    if manifest_json and os.path.isfile(manifest_json):
        mdoc = json.loads(pathlib.Path(manifest_json).read_text(encoding="utf-8"))
        clips = mdoc.get("clips") or mdoc.get("items") or mdoc.get("delta40Clips") or []
        for row in clips:
            bucket = str(row.get("bucket") or "")
            row_label = str(row.get("fileName") or row.get("namedFile") or row.get("relPath") or "")
            if not bucket.startswith(GOLD_BUCKET_PREFIX) or FORBIDDEN_TRAIN_DIR_RE.search(f"/{bucket}/"):
                rejected.append({"path": row_label, "reason": f"non_gold_bucket:{bucket}"})
                continue
            if row.get("trainingEligible") is False:
                rejected.append({"path": row_label, "reason": "trainingEligible_false"})
                continue
            if row.get("isZeroHudClean") is False:
                rejected.append({"path": row_label, "reason": "isZeroHudClean_false"})
                continue
            fname = str(
                row.get("fileName")
                or row.get("namedFile")
                or pathlib.Path(str(row.get("relPath") or row.get("mp4") or "")).name
            )
            mp4_p = mp4_by_name.get(fname)
            if mp4_p is None and bucket and fname:
                cand_b = raw_dir / bucket / fname
                if cand_b.is_file():
                    mp4_p = cand_b
            if mp4_p is None and row.get("relPath"):
                cand_p = raw_dir / str(row["relPath"])
                if cand_p.is_file():
                    mp4_p = cand_p
            if mp4_p is None:
                rejected.append({"path": fname, "reason": "mp4_missing_in_raw_dir"})
                continue
            if mp4_p.stem in existing_stems or mp4_p.stem in seen_stems:
                rejected.append({"path": str(mp4_p), "reason": "duplicate_of_v40_or_self"})
                continue
            seen_stems.add(mp4_p.stem)
            candidates.append({
                "mp4": mp4_p,
                "bucket": bucket,
                "epoch": row.get("epoch"),
                "is_sell": _is_sell_clip(mp4_p, bucket),
            })
    else:
        for fname, mp4_p in sorted(mp4_by_name.items()):
            if mp4_p.stem in existing_stems or mp4_p.stem in seen_stems:
                rejected.append({"path": str(mp4_p), "reason": "duplicate_of_v40_or_self"})
                continue
            bucket = mp4_p.parent.name if mp4_p.parent.name.startswith(GOLD_BUCKET_PREFIX) else "gold_corridor_and_nearmiss"
            seen_stems.add(mp4_p.stem)
            candidates.append({
                "mp4": mp4_p,
                "bucket": bucket,
                "epoch": None,
                "is_sell": _is_sell_clip(mp4_p, bucket),
            })

    return candidates, rejected


@torch.no_grad()
def extract_delta40_streaming(
    raw_dir: str,
    out_dir: str,
    vision_ckpt: str,
    device: torch.device,
    manifest_json: str = "",
    existing_v40_summary_json: str = "",
    target_fps: float = 25.0,
    batch_size: int = 96,
    decode_workers: int = 2,
    start_ep_id: int = 20000,
    allow_synthetic_vision_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Stream all verified `v41_delta40` MP4+JSONLs clip-by-clip through frozen `VisionV31`,
    writing ONLY compact Phase-B artifacts (`z_wm_v3_64x18x32.f16`, `teacher_obj_boxes_6x6.f32`,
    `teacher_road_cx.f32`, `teacher_has_road.u8`, `student_depth_cue_v40.npz`, `v40_meta.npz`
    with `nav_cond8`, `is_sell_run`, `is_dagger_v40`) -> **0 GB RGB on disk!**
    """
    t0 = time.time()
    apply_cpu_worker_throttle(decode_workers, apply_nice=False)
    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    raw_p = pathlib.Path(raw_dir)

    candidates, rejected = _collect_delta40_candidates(
        raw_dir=raw_p,
        manifest_json=manifest_json,
        existing_v40_summary_json=existing_v40_summary_json,
    )
    if not candidates:
        raise RuntimeError(f"No eligible v41_delta40 clips found in {raw_dir}! rejected={len(rejected)}")

    # Load frozen `VisionV31` ONCE
    vis: Optional[VisionV3_ConvNeXtFemto] = None
    synth_proj: Optional[torch.Tensor] = None
    if vision_ckpt and os.path.isfile(vision_ckpt):
        vis = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
        ck = torch.load(vision_ckpt, map_location=device, weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        vis.load_state_dict(sd, strict=True)
        for p in vis.parameters():
            p.requires_grad_(False)
    else:
        if not allow_synthetic_vision_fallback:
            raise FileNotFoundError(f"VisionV31 checkpoint missing: {vision_ckpt}")
        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(20261228)
        synth_proj = (torch.randn(WM_CH, 3, 1, 1, generator=g_cpu) * 0.85).to(device)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    luma_w = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)

    tmp_z_path = out_p / "_tmp_z_wm_v3_64x18x32.f16"
    tmp_box_path = out_p / "_tmp_teacher_obj_boxes_6x6.f32"
    for tp in (tmp_z_path, tmp_box_path):
        if tp.exists():
            tp.unlink()

    # Accumulate compact per-frame metadata in RAM (~15 MB total for 50K frames!)
    ep_ids: List[int] = []
    split_ids: List[int] = []
    domain_ids: List[int] = []
    ts_secs: List[float] = []
    act16_list: List[np.ndarray] = []
    k6_neg_list: List[np.ndarray] = []
    has_k6_neg_list: List[int] = []
    policy_w_list: List[float] = []
    ego_zero_list: List[int] = []
    skill_id_list: List[int] = []
    stage_done_list: List[float] = []
    has_stage_done_list: List[int] = []
    drop_mask_list: List[int] = []
    gs13_list: List[np.ndarray] = []
    qte_list: List[int] = []
    nav_list: List[float] = []
    has_gps_list: List[int] = []
    risk05_list: List[int] = []
    risk_soft_list: List[float] = []
    has_risk_list: List[int] = []
    stuck_list: List[int] = []
    tri_sup_list: List[int] = []
    is_water_list: List[int] = []
    road_cx_list: List[float] = []
    has_road_list: List[int] = []
    audio_feat8_list: List[np.ndarray] = []
    has_audio_list: List[int] = []
    flow_yaw_list: List[float] = []
    has_flow_yaw_list: List[int] = []
    route_dist_list: List[float] = []
    route_in_mm_list: List[int] = []
    nav_cond8_list: List[np.ndarray] = []
    is_sell_list: List[int] = []
    is_dagger_list: List[int] = []
    student_u3_list: List[np.ndarray] = []
    raw_flow_px_list: List[np.ndarray] = []

    episode_summaries: List[Dict[str, Any]] = []
    next_ep = int(start_ep_id)
    r2l2_overlap_gt01_count = 0
    non_sell_seen = 0

    try:
        with open(tmp_z_path, "wb") as z_fp, open(tmp_box_path, "wb") as box_fp:
            for c_idx, cand in enumerate(candidates):
                mp4_p: pathlib.Path = cand["mp4"]
                bucket = str(cand["bucket"])
                is_sell = bool(cand["is_sell"])

                # Deterministic 88/12 episode-level train/val split: keep all SELL runs in train,
                # hold out exact 1-in-8 of non-sell clips for held-out full-8D Nav-CF validation!
                if is_sell:
                    sp_id = 0
                else:
                    sp_id = 1 if ((non_sell_seen % 8) == 7) else 0
                    non_sell_seen += 1

                rows, meta_doc = load_companion_telemetry(mp4_p, raw_p)
                if not rows:
                    rejected.append({"path": str(mp4_p), "reason": "missing_companion_jsonl"})
                    continue
                if any(r.get("hud_violation") for r in rows):
                    rejected.append({"path": str(mp4_p), "reason": "row_hud_violation"})
                    continue

                compute_row_labels(rows)
                tb = resolve_video_timebase_alignment(mp4_p, rows, target_fps=target_fps)
                nav_t_vals, nav_vec_vals, nav_info = _load_raw_jsonl_rows_with_nav(mp4_p)

                decoded_frames, _, dec_err = decode_clip_rgb288x512_throttled(
                    mp4_p, target_fps=float(tb["decode_fps"]), max_clip_frames=20_000, workers=decode_workers
                )
                if dec_err or len(decoded_frames) < 16:
                    rejected.append({"path": str(mp4_p), "reason": dec_err or f"too_short:{len(decoded_frames)}"})
                    continue

                # Visual 0%-HUD sanity check
                probe_idxs = np.linspace(0, len(decoded_frames) - 1, min(10, len(decoded_frames)), dtype=int)
                is_hud_vis, hud_reason = detect_visual_hud_burnin([decoded_frames[int(pi)][1] for pi in probe_idxs])
                if is_hud_vis:
                    rejected.append({"path": str(mp4_p), "reason": f"visual_hud:{hud_reason}"})
                    continue

                use_container_align = bool(tb["use_container_align"])
                row_times = [
                    float(r["t_container_rel"]) if (use_container_align and r.get("t_container_rel") is not None) else float(r["t_rel"])
                    for r in rows
                ]
                prev_rgb: Optional[np.ndarray] = None
                cur_sub: List[Dict[str, Any]] = []

                def _flush_sub(sub_items: List[Dict[str, Any]]) -> None:
                    nonlocal next_ep, r2l2_overlap_gt01_count
                    if len(sub_items) < 16:
                        return
                    n_sub = len(sub_items)
                    # Run frozen `VisionV31` in batches over `sub_items` (0 GB RGB persisted to disk!)
                    z_chunks: List[np.ndarray] = []
                    box_chunks: List[np.ndarray] = []
                    u3_chunks: List[np.ndarray] = []
                    flowpx_chunks: List[np.ndarray] = []
                    rcx_sub = np.zeros((n_sub,), dtype=np.float32)
                    hroad_sub = np.zeros((n_sub,), dtype=np.uint8)
                    prev_gray_last = None

                    for b0 in range(0, n_sub, batch_size):
                        b1 = min(n_sub, b0 + batch_size)
                        rgb_np = np.stack([sub_items[k]["rgb"] for k in range(b0, b1)], axis=0)
                        x = torch.from_numpy(rgb_np).permute(0, 3, 1, 2).float().to(device) / 255.0
                        if vis is not None:
                            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                                vo = vis(x, run_decoder=False)
                            z_b = vo["z_wm"].float()
                            dep_b = vo["depth"].float()[:, 0]
                            sem_b = vo["sem_logits"].argmax(dim=1).cpu().numpy()
                            hm_b = torch.sigmoid(vo["det_hm_logits"].float()).cpu().numpy()
                            wh_b = vo["det_wh"].float().cpu().numpy()
                            boxes_b = np.stack([_extract_top6_boxes_fast_np(hm_b[k], wh_b[k]) for k in range(b1 - b0)], axis=0)
                            sem_b[:, int(SEM_H * 0.68) :, : int(SEM_W * 0.24)] = 0
                            for k in range(b1 - b0):
                                rm = sem_b[k, SEM_H // 2 :, :] == 2
                                if rm.sum() >= 60:
                                    xs = np.where(rm)[1]
                                    rcx_sub[b0 + k] = float((xs.mean() / SEM_W) * 2.0 - 1.0)
                                    hroad_sub[b0 + k] = 1
                        else:
                            x18 = F.interpolate(x * 2.0 - 1.0, size=(WM_H, WM_W), mode="area")
                            z_b = 4.0 * torch.tanh(F.conv2d(x18, synth_proj) * 0.5)
                            yy = torch.linspace(0.10, 0.90, SEM_H, device=device).reshape(1, SEM_H, 1).expand(b1 - b0, SEM_H, SEM_W)
                            dep_b = (0.7 * yy + 0.3 * F.interpolate(x.mean(dim=1, keepdim=True), size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)[:, 0]).clamp(0.0, 1.0)
                            boxes_b = np.zeros((b1 - b0, MAX_OBJ_BOXES, 6), dtype=np.float32)

                        u3_b = compute_depth_cue_3band_torch(dep_b.unsqueeze(1)).float().cpu().numpy()
                        g = F.interpolate((x * luma_w).sum(dim=1, keepdim=True), size=(72, 128), mode="area")[:, 0]
                        g_prev = torch.cat([prev_gray_last if prev_gray_last is not None else g[0:1], g[:-1]], dim=0)
                        prev_gray_last = g[-1:].detach()
                        dt_im = (g - g_prev).abs()
                        gx = torch.zeros_like(g)
                        gy = torch.zeros_like(g)
                        gx[:, :, 1:-1] = 0.5 * (g[:, :, 2:] - g[:, :, :-2])
                        gy[:, 1:-1, :] = 0.5 * (g[:, 2:, :] - g[:, :-2, :])
                        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
                        v_norm = (dt_im / (grad_mag + 0.06)).clamp(0.0, 4.0)
                        v_l = v_norm[:, 40:62, 6:36].mean(dim=(1, 2))
                        v_r = v_norm[:, 40:62, 92:122].mean(dim=(1, 2))
                        v_road = (0.70 * torch.minimum(v_l, v_r) + 0.30 * torch.maximum(v_l, v_r)).float().cpu().numpy()

                        z_chunks.append(z_b.detach().float().cpu().numpy().astype(np.float16))
                        box_chunks.append(boxes_b.astype(np.float32))
                        u3_chunks.append(u3_b.astype(np.float32))
                        flowpx_chunks.append(v_road.astype(np.float32))

                    z_fp.write(np.concatenate(z_chunks, axis=0).tobytes())
                    box_fp.write(np.concatenate(box_chunks, axis=0).tobytes())
                    student_u3_list.append(np.concatenate(u3_chunks, axis=0))
                    raw_flow_px_list.append(np.concatenate(flowpx_chunks, axis=0))

                    t0_sub = float(sub_items[0]["t_real"])
                    prev_ts = -1.0
                    nav_valid_sub = 0
                    for loc_k, it in enumerate(sub_items):
                        r = it["row"]
                        rgb = it["rgb"]
                        mad = float(it["mad"])
                        t_local = max(0.0, float(it["t_real"]) - t0_sub)
                        if prev_ts >= 0.0 and t_local <= prev_ts:
                            t_local = prev_ts + 0.005
                        prev_ts = t_local
                        is_map_v, is_menu_v = detect_menu_or_map_rgb(rgb)
                        s1 = r["s1_state"]
                        sk12 = int(r["skill_id_12"])
                        is_menu_skill = sk12 in (7, 8, 9)
                        is_exact_dup = (loc_k > 0) and (mad < 0.35) and (not bool(r["ego_zero_anchor_lbl"]))
                        is_unlabelled_pause = (is_map_v or is_menu_v or s1 in ("loading", "cutscene")) and not is_menu_skill
                        drop_flag = 1 if (is_exact_dup or is_unlabelled_pause) else 0

                        pw = float(r["policy_weight"])
                        if is_unlabelled_pause or drop_flag == 1 or r["is_open_loop"]:
                            pw = 0.0

                        a_pos = r["act_pos"].copy()
                        if float(a_pos[4]) > 0.10 and float(a_pos[5]) > 0.10:
                            r2l2_overlap_gt01_count += 1
                        a_neg = r["act_neg"].copy()
                        has_k6 = 1 if check_k6_negative_pair(
                            act_pos=a_pos,
                            act_neg=a_neg,
                            has_raw_neg=r["has_raw_neg"],
                            stage=r["stage"],
                            masked_inputs=r["masked_inputs"],
                            clean_tag=r["clean_tag"],
                            policy_w=pw,
                            s1_state=s1,
                            is_auto_sysid=r["is_auto_sysid"],
                        ) else 0
                        ego_zero = 1 if (r["ego_zero_anchor_lbl"] == 1 and drop_flag == 0) else 0

                        gs13 = np.zeros((NUM_GAME_STATES,), dtype=np.uint8)
                        if is_menu_v or s1 == "menu":
                            gs13[0] = 1
                        elif is_map_v or s1 == "map":
                            gs13[1] = 1
                        elif s1 == "loading":
                            gs13[2] = 1
                        elif s1 == "in_vehicle" or (r["is_auto_sysid"] and r["stage"] == "driving"):
                            gs13[3] = 1
                        elif s1 == "in_water" or r["water_frac"] > 0.14:
                            gs13[5] = 1
                        else:
                            gs13[4] = 1

                        q_raw = r["qte_raw"]
                        if isinstance(q_raw, (int, float)) and not isinstance(q_raw, bool):
                            qte_c = int(_clamp(int(q_raw), 0, 3))
                        else:
                            qs = str(q_raw or "").lower()
                            qte_c = 1 if ("tri" in qs or "door" in qs) else (2 if ("lock" in qs or "cir" in qs) else (3 if "sq" in qs else 0))

                        in_veh = int(gs13[3])
                        tri_sup = 1 if (in_veh == 1 and float(a_pos[9]) < 0.5) else 0
                        nv8 = it["nav_cond8"].copy()
                        if nv8[0] > 0.5:
                            nav_valid_sub += 1
                        rcx_use = float(rcx_sub[loc_k]) if hroad_sub[loc_k] == 1 else float(r["road_cx"])
                        hroad_use = int(hroad_sub[loc_k]) if hroad_sub[loc_k] == 1 else (1 if (r["road_frac"] >= 0.08 or in_veh == 1) else 0)

                        ep_ids.append(next_ep)
                        split_ids.append(sp_id)
                        domain_ids.append(4)
                        ts_secs.append(t_local)
                        act16_list.append(a_pos)
                        k6_neg_list.append(a_neg if has_k6 else np.zeros((16,), dtype=np.float32))
                        has_k6_neg_list.append(has_k6)
                        policy_w_list.append(pw)
                        ego_zero_list.append(ego_zero)
                        skill_id_list.append(int(r["skill_id_12"]))
                        stage_done_list.append(float(r["stage_done_verified"]))
                        has_stage_done_list.append(int(r["has_stage_done_lbl"]))
                        drop_mask_list.append(drop_flag)
                        gs13_list.append(gs13)
                        qte_list.append(qte_c)
                        nav_list.append(float(nv8[2]) if nv8[0] > 0.5 else float(r["nav_steer"]))
                        has_gps_list.append(1 if (nv8[0] > 0.5 or r["gps_detected"]) else 0)
                        risk05_list.append(int(r["risk_hard"]))
                        risk_soft_list.append(float(r["risk_soft"]))
                        has_risk_list.append(int(r["has_risk"]))
                        stuck_list.append(1 if (r["stuck_obs"] >= 0.55 or "stuck" in r["clean_tag"]) else 0)
                        tri_sup_list.append(tri_sup)
                        is_water_list.append(1 if gs13[5] == 1 else 0)
                        road_cx_list.append(rcx_use)
                        has_road_list.append(hroad_use)
                        audio_feat8_list.append(r["audio_feat8"])
                        has_audio_list.append(1 if r["has_audio"] else 0)
                        flow_yaw_list.append(float(r["flow_yaw_rate"]))
                        has_flow_yaw_list.append(1 if r["has_flow_yaw"] else 0)
                        route_dist_list.append(float(r["route_dest_dist_norm"]))
                        route_in_mm_list.append(int(r["route_dest_in_minimap"]))
                        nav_cond8_list.append(nv8)
                        is_sell_list.append(1 if is_sell else 0)
                        is_dagger_list.append(1)

                    episode_summaries.append({
                        "ep_id": next_ep,
                        "mp4": str(mp4_p),
                        "bucket": bucket,
                        "is_sell": is_sell,
                        "split_id": sp_id,
                        "frames": n_sub,
                        "nav_valid_frames": nav_valid_sub,
                    })
                    next_ep += 1

                for t_vid, rgb in decoded_frames:
                    mad = float(np.abs(rgb.astype(np.int16) - prev_rgb.astype(np.int16)).mean()) if prev_rgb is not None else 99.0
                    prev_rgb = rgb

                    pos = bisect.bisect_left(row_times, t_vid)
                    best_i = 0
                    best_dt = float("inf")
                    for ci in (pos - 1, pos):
                        if 0 <= ci < len(rows):
                            dt = abs(row_times[ci] - t_vid)
                            if dt < best_dt:
                                best_dt = dt
                                best_i = ci
                    matched_row = rows[best_i]

                    # Align 8D `nav_cond`: direct 1:1 row index when `len(nav_vec_vals) == len(rows)` (0.000s drift!)
                    if len(nav_vec_vals) == len(rows):
                        nv8 = nav_vec_vals[best_i]
                    elif nav_t_vals:
                        npos = bisect.bisect_left(nav_t_vals, t_vid)
                        nbest = 0
                        ndt = float("inf")
                        for ni in (npos - 1, npos):
                            if 0 <= ni < len(nav_t_vals):
                                dt2 = abs(nav_t_vals[ni] - t_vid)
                                if dt2 < ndt:
                                    ndt = dt2
                                    nbest = ni
                        nv8 = nav_vec_vals[nbest]
                    else:
                        nv8 = np.zeros((NAV_COND_DIM,), dtype=np.float32)

                    t_real = (
                        float(matched_row["t_mono_rel"])
                        if (use_container_align and matched_row.get("t_mono_rel") is not None)
                        else float(t_vid)
                    )
                    if matched_row.get("dead_wall_quarantine"):
                        _flush_sub(cur_sub)
                        cur_sub = []
                        continue
                    cur_sub.append({"t_vid": t_vid, "t_real": t_real, "rgb": rgb, "mad": mad, "row": matched_row, "nav_cond8": nv8})

                _flush_sub(cur_sub)
                print(
                    f"  [V4.1 Delta40] ({c_idx+1}/{len(candidates)}) {mp4_p.name[:52]} | "
                    f"total_N={len(ep_ids):,} sell={is_sell} sp={sp_id}",
                    flush=True,
                )
    except BaseException:
        for tp in (tmp_z_path, tmp_box_path):
            if tp.exists():
                tp.unlink()
        raise

    total_n = len(ep_ids)
    if total_n == 0:
        raise RuntimeError(f"Zero frames extracted for v41_delta40! rejected={rejected}")

    z_final_path = out_p / "z_wm_v3_64x18x32.f16"
    box_final_path = out_p / "teacher_obj_boxes_6x6.f32"
    os.replace(tmp_z_path, z_final_path)
    os.replace(tmp_box_path, box_final_path)
    assert z_final_path.stat().st_size == total_n * WM_CH * WM_H * WM_W * 2
    assert box_final_path.stat().st_size == total_n * MAX_OBJ_BOXES * 6 * 4

    rcx_arr = np.asarray(road_cx_list, dtype=np.float32)
    hroad_arr = np.asarray(has_road_list, dtype=np.uint8)
    rcx_arr.tofile(out_p / "teacher_road_cx.f32")
    hroad_arr.tofile(out_p / "teacher_has_road.u8")

    # Compute ego_speed_gt & student_depth_cue_v40.npz matching `gcp_v40_step2_world_model.py`!
    student_u3 = np.concatenate(student_u3_list, axis=0).astype(np.float32)
    raw_flow_px = np.concatenate(raw_flow_px_list, axis=0).astype(np.float32)
    ep_np = np.asarray(ep_ids, dtype=np.int32)
    sp_np = np.asarray(split_ids, dtype=np.uint8)
    ts_np = np.asarray(ts_secs, dtype=np.float64)
    ego_zero_np = np.asarray(ego_zero_list, dtype=np.uint8)
    valid_step = np.zeros((total_n,), dtype=bool)
    valid_step[1:] = (ep_np[1:] == ep_np[:-1]) & (sp_np[1:] == sp_np[:-1])
    dt_step = np.full((total_n,), 0.04, dtype=np.float64)
    dt_step[1:] = np.clip(ts_np[1:] - ts_np[:-1], 0.015, 0.25)
    raw_speed = np.where(valid_step, raw_flow_px * (0.04 / dt_step), 0.0).astype(np.float32)
    raw_speed[ego_zero_np == 1] = 0.0
    pos_sp = raw_speed[valid_step & (raw_speed > 1e-4)]
    p95 = float(np.percentile(pos_sp, 95)) if len(pos_sp) > 10 else 1.0
    ego_speed_gt = np.clip(raw_speed / max(1e-4, p95), 0.0, 1.0).astype(np.float32)
    ego_speed_gt[ego_zero_np == 1] = 0.0
    np.savez_compressed(
        out_p / "student_depth_cue_v40.npz",
        total_n=np.int64(total_n),
        student_u3=student_u3,
        ego_speed_gt=ego_speed_gt,
        has_speed_gt=valid_step.astype(np.uint8),
        p95_scale=np.float32(p95),
    )

    act16_arr = np.stack(act16_list, axis=0).astype(np.float32)
    k6_neg_arr = np.stack(k6_neg_list, axis=0).astype(np.float32)
    nav_cond8_arr = np.stack(nav_cond8_list, axis=0).astype(np.float32)
    # Enforce strict zero-masking when nav_valid == 0
    nav_cond8_arr[nav_cond8_arr[:, 0] < 0.5] = 0.0
    pedal_gt_arr = np.clip(act16_arr[:, 4] - act16_arr[:, 5], -1.0, 1.0).astype(np.float32)
    pw_arr = np.asarray(policy_w_list, dtype=np.float32)
    cam_pose_arr = np.zeros((total_n, 3), dtype=np.float32)
    cam_pose_arr[:, 1] = 0.42

    meta_dict = {
        "total_n": np.int64(total_n),
        "ep_id": ep_np,
        "split_id": sp_np,
        "domain_id": np.asarray(domain_ids, dtype=np.uint8),
        "ts_sec": np.asarray(ts_secs, dtype=np.float32),
        "act16": act16_arr,
        "pedal_gt": pedal_gt_arr,
        "nav_cond8": nav_cond8_arr,
        "is_sell_run": np.asarray(is_sell_list, dtype=np.uint8),
        "is_dagger_v40": np.asarray(is_dagger_list, dtype=np.uint8),
        "is_human_demo": np.zeros((total_n,), dtype=np.uint8),
        "has_action": np.ones((total_n,), dtype=np.uint8),
        "has_buttons": np.ones((total_n,), dtype=np.uint8),
        "has_risk_lbl": np.asarray(has_risk_list, dtype=np.uint8),
        "has_nav_lbl": np.asarray(has_gps_list, dtype=np.uint8),
        "has_stuck_lbl": np.ones((total_n,), dtype=np.uint8),
        "game_state13": np.stack(gs13_list, axis=0).astype(np.uint8),
        "qte_cls": np.asarray(qte_list, dtype=np.uint8),
        "nav_hint": np.asarray(nav_list, dtype=np.float32),
        "has_gps": np.asarray(has_gps_list, dtype=np.uint8),
        "risk_05s": np.asarray(risk05_list, dtype=np.uint8),
        "risk_score_clean": np.asarray(risk_soft_list, dtype=np.float32),
        "stuck_flag": np.asarray(stuck_list, dtype=np.uint8),
        "cam_pose": cam_pose_arr,
        "policy_weight": pw_arr,
        "tri_suppress": np.asarray(tri_sup_list, dtype=np.uint8),
        "is_cam_pose_clip": np.zeros((total_n,), dtype=np.uint8),
        "is_water_scene": np.asarray(is_water_list, dtype=np.uint8),
        "drop_frame_mask": np.asarray(drop_mask_list, dtype=np.uint8),
        "in_boat": np.zeros((total_n,), dtype=np.uint8),
        "sidewalk_drift": np.zeros((total_n,), dtype=np.uint8),
        "shadow_div": np.abs(act16_arr[:, :6] - k6_neg_arr[:, :6]).mean(axis=-1).astype(np.float32)
        * np.asarray(has_k6_neg_list, dtype=np.float32),
        "ego_speed_zero_anchor": ego_zero_np,
        "k6_neg_act16": k6_neg_arr,
        "has_k6_neg": np.asarray(has_k6_neg_list, dtype=np.uint8),
        "skill_id_12": np.asarray(skill_id_list, dtype=np.int8),
        "skill_names_12": np.asarray(SKILL_NAMES_12),
        "stage_done_verified": np.asarray(stage_done_list, dtype=np.float32),
        "has_stage_done_lbl": np.asarray(has_stage_done_list, dtype=np.uint8),
        "road_cx_hint": rcx_arr,
        "has_road_hint": hroad_arr,
        "audio_feat8": np.stack(audio_feat8_list, axis=0).astype(np.float32),
        "has_audio": np.asarray(has_audio_list, dtype=np.uint8),
        "flow_yaw_rate": np.asarray(flow_yaw_list, dtype=np.float32),
        "has_flow_yaw": np.asarray(has_flow_yaw_list, dtype=np.uint8),
        "route_dest_dist_norm": np.asarray(route_dist_list, dtype=np.float32),
        "route_dest_in_minimap": np.asarray(route_in_mm_list, dtype=np.uint8),
    }
    for k, arr in meta_dict.items():
        if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.number):
            assert np.all(np.isfinite(arr)), f"Non-finite values in v40_meta.npz[{k}]!"
    np.savez_compressed(out_p / "v40_meta.npz", **meta_dict)

    nav_valid_total = int((nav_cond8_arr[:, 0] > 0.5).sum())
    summary = {
        "schemaVersion": "v4.1-delta40-streaming-shard-v1",
        "elapsedSec": round(time.time() - t0, 2),
        "outDir": str(out_p),
        "zeroRgbBytesOnDisk": True,
        "zWmBytes": int(z_final_path.stat().st_size),
        "zWmGb": round(z_final_path.stat().st_size / 1e9, 3),
        "clipsRequested": len(candidates),
        "episodesExtracted": len(episode_summaries),
        "rejectedCount": len(rejected),
        "rejected": rejected,
        "totalFrames": total_n,
        "trainFrames": int((sp_np == 0).sum()),
        "valFrames": int((sp_np == 1).sum()),
        "navValidFrames": nav_valid_total,
        "navValidPct": round(100.0 * nav_valid_total / max(1, total_n), 2),
        "sellFrames": int(sum(is_sell_list)),
        "r2L2OverlapGt01Frames": int(r2l2_overlap_gt01_count),
        "episodes": episode_summaries,
    }
    (out_p / "extract_v41_delta40_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"[V4.1 Delta40 Extract DONE] {total_n:,}f ({summary['zWmGb']} GB z_wm, 0 GB RGB) | nav_valid={summary['navValidPct']}% | sell_f={summary['sellFrames']:,} | {summary['elapsedSec']}s", flush=True)
    return summary


def run_self_test() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="v41_extract_selftest_") as tmp:
        tmp_p = pathlib.Path(tmp)
        raw_d = tmp_p / "raw_delta40"
        gold_d = raw_d / "gold_sell_runs"
        ev_d = raw_d / "evidence_before_fix"
        gold_d.mkdir(parents=True)
        ev_d.mkdir(parents=True)
        (ev_d / ".NO_TRAIN_EVIDENCE").write_text("DO NOT TRAIN\n")

        # Write 1 clean SELL clip + 1 forbidden evidence clip (MUST be rejected!)
        for folder, stem, has_nav in [
            (gold_d, "20261228_epoch221_SELL5_test", True),
            (ev_d, "20261228_epoch221_bad_evidence_trap", False),
        ]:
            mp4_p = folder / f"{stem}.mp4"
            wr = cv2.VideoWriter(str(mp4_p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (IMG_W, IMG_H))
            rows = []
            for fi in range(45):
                img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
                cv2.rectangle(img, (20 + fi * 4, 120), (140 + fi * 4, 240), (60, 140, 210), -1)
                wr.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                rows.append({
                    "tSec": fi / 30.0,
                    "s1State": "in_vehicle",
                    "appliedAction": {"lx": -0.45, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.65, "l2": 0.0, "buttons": []},
                    "minimapGpsConf": 0.95 if has_nav else 0.0,
                    "minimapNavSteer": -0.60 if has_nav else 0.0,
                    "minimapNearSteer": -0.70 if has_nav else 0.0,
                    "minimapFarSteer": -0.40 if has_nav else 0.0,
                    "minimapTurnAhead": 0.80 if has_nav else 0.0,
                    "route": {
                        "active": bool(has_nav),
                        "turnAheadDeg": -60.0 if has_nav else 0.0,
                        "destInMinimap": True if fi >= 30 else False,
                        "destDistNorm": 0.20,
                    },
                    "audio": {"active": True, "rmsDb": -22.0, "engineRpm": 0.55},
                    "flowYawRate": -0.35,
                })
            wr.release()
            with open(folder / f"{stem}.actions.jsonl", "w") as jf:
                for r in rows:
                    jf.write(json.dumps(r) + "\n")

        # Also test manifest parsing matching exact `@data-steward` `v41_delta40_manifest.json` schema (`fileName`!)
        man_p = tmp_p / "v41_delta40_manifest.json"
        man_p.write_text(json.dumps({
            "schemaVersion": 1,
            "datasetTag": "v41_delta40",
            "clips": [
                {
                    "epoch": 221,
                    "bucket": "gold_sell_runs",
                    "fileName": "20261228_epoch221_SELL5_test.mp4",
                    "actionsFileName": "20261228_epoch221_SELL5_test.actions.jsonl",
                    "isZeroHudClean": True,
                    "trainingEligible": True,
                },
                {
                    "epoch": 221,
                    "bucket": "evidence_before_fix",
                    "fileName": "20261228_epoch221_bad_evidence_trap.mp4",
                    "isZeroHudClean": False,
                    "trainingEligible": False,
                },
            ],
        }))

        out_shard = tmp_p / "delta40_shard"
        summ = extract_delta40_streaming(
            raw_dir=str(raw_d),
            out_dir=str(out_shard),
            vision_ckpt="",
            device=torch.device("cpu"),
            manifest_json=str(man_p),
            target_fps=25.0,
            batch_size=16,
            decode_workers=1,
            allow_synthetic_vision_fallback=True,
        )
        assert summ["episodesExtracted"] == 1
        assert summ["rejectedCount"] >= 2, f"Expected both disk sentinel & manifest evidence rejection, got {summ['rejectedCount']}"
        assert not (out_shard / "frames_288x512_rgb.u8").exists(), "RGB memmap should NOT be written to disk!"
        assert summ["navValidPct"] > 95.0 and summ["sellFrames"] == summ["totalFrames"]

        # Test Job B: Read-only backfill on a mock legacy shard (aligned ep + misaligned ep + split ep!)
        legacy_d = tmp_p / "legacy_shard"
        legacy_d.mkdir()
        n_leg = 96
        ep_arr = np.concatenate([
            np.full((32,), 8000, dtype=np.int32),  # unsplit, aligned (-0.60 == -0.60) -> MUST upgrade
            np.full((32,), 8001, dtype=np.int32),  # misaligned (+0.40 vs -0.60, diff=1.00 >= 0.05) -> MUST skip
            np.full((16,), 8002, dtype=np.int32),  # split clip part 1 -> MUST skip
            np.full((16,), 8003, dtype=np.int32),  # split clip part 2 -> MUST skip
        ])
        nav_h_arr = np.concatenate([
            np.full((32,), -0.60, dtype=np.float32),
            np.full((32,), +0.40, dtype=np.float32),
            np.full((32,), -0.60, dtype=np.float32),
        ])
        ts_arr = np.concatenate([
            np.linspace(0.0, 1.24, 32, dtype=np.float32),
            np.linspace(0.0, 1.24, 32, dtype=np.float32),
            np.linspace(0.0, 0.60, 16, dtype=np.float32),
            np.linspace(0.0, 0.60, 16, dtype=np.float32),
        ])
        np.savez_compressed(
            legacy_d / "v40_meta.npz",
            total_n=np.int64(n_leg),
            ep_id=ep_arr,
            ts_sec=ts_arr,
            has_gps=np.ones((n_leg,), dtype=np.uint8),
            nav_hint=nav_h_arr,
            is_human_demo=np.zeros((n_leg,), dtype=np.uint8),
        )
        # Put non-sell test JSONLs in a separate `gold_corridor_and_nearmiss` dir so only ep 8000 is flagged as sell!
        corr_d = tmp_p / "mock_corr"
        corr_d.mkdir()
        shutil.copy(gold_d / "20261228_epoch221_SELL5_test.actions.jsonl", corr_d / "mock_misaligned.actions.jsonl")
        shutil.copy(gold_d / "20261228_epoch221_SELL5_test.actions.jsonl", corr_d / "mock_split.actions.jsonl")
        (legacy_d / "pack_v40_summary.json").write_text(json.dumps({
            "episodes": [
                {"ep_id": 8000, "mp4": str(gold_d / "20261228_epoch221_SELL5_test.mp4"), "frames": 32, "timebase_bridged": False},
                {"ep_id": 8001, "mp4": str(corr_d / "mock_misaligned.mp4"), "frames": 32, "timebase_bridged": False},
                {"ep_id": 8002, "mp4": str(corr_d / "mock_split.mp4"), "frames": 16, "timebase_bridged": False},
                {"ep_id": 8003, "mp4": str(corr_d / "mock_split.mp4"), "frames": 16, "timebase_bridged": False},
            ]
        }))
        bf_out = tmp_p / "legacy_v41_aux.npz"
        bf = backfill_existing_shard_nav_cond8(
            shard_dir=str(legacy_d),
            out_aux_npz=str(bf_out),
            raw_jsonl_dirs=[str(gold_d), str(corr_d)],
            shard_label="mock_legacy",
        )
        assert bf["full8_episodes_matched"] == 1, f"Expected exact 1 aligned ep upgraded, got {bf}"
        assert bf["skipped_misaligned_eps"] == 1, f"Expected 1 misaligned ep skipped, got {bf}"
        assert bf["skipped_split_or_bridged_eps"] == 2, f"Expected 2 split sub-eps skipped, got {bf}"
        assert bf["sell_frames_flagged"] == 32
        bf_arr = np.load(bf_out)["nav_cond8"]
        assert abs(float(bf_arr[0, 5]) - 0.80) < 1e-4, "Aligned ep 8000 missing full-8D turn_ahead!"
        assert abs(float(bf_arr[32, 2]) - 0.40) < 1e-4 and abs(float(bf_arr[32, 5])) < 1e-6, "Misaligned ep 8001 was corrupted!"
        assert abs(float(bf_arr[64, 5])) < 1e-6, "Split ep 8002/8003 should have kept partial meta!"
        res = {"status": "PASS", "delta40_summary": summ, "backfill_summary": bf}
        print(json.dumps(res, indent=2))
        return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="", help="Directory containing staged v41_delta40 MP4+JSONLs")
    ap.add_argument("--manifest", default="", help="Optional v41_delta40_manifest.json")
    ap.add_argument("--out-dir", default="", help="Output shard directory for v41_delta40 z_wm + meta")
    ap.add_argument("--vision-ckpt", default="", help="Path to frozen vision_v31_best.pt")
    ap.add_argument("--existing-v40-summary", default="", help="Optional existing V4.0 pack_v40_summary.json for dedup")
    ap.add_argument("--target-fps", type=float, default=25.0)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--decode-workers", type=int, default=2)
    ap.add_argument("--backfill-shard-dir", action="append", default=[], help="Existing V3/V4 shard dir to backfill nav_cond8 read-only")
    ap.add_argument("--backfill-out-npz", action="append", default=[], help="Output aux .npz path matching each --backfill-shard-dir")
    ap.add_argument("--backfill-raw-dir", action="append", default=[], help="Directory containing raw V4.0 .actions.jsonl for 8D backfill")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.raw_dir and args.out_dir:
        extract_delta40_streaming(
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            vision_ckpt=args.vision_ckpt,
            device=device,
            manifest_json=args.manifest,
            existing_v40_summary_json=args.existing_v40_summary,
            target_fps=args.target_fps,
            batch_size=args.batch_size,
            decode_workers=args.decode_workers,
        )

    for sdir, out_npz in zip(args.backfill_shard_dir, args.backfill_out_npz):
        backfill_existing_shard_nav_cond8(
            shard_dir=sdir,
            out_aux_npz=out_npz,
            raw_jsonl_dirs=args.backfill_raw_dir,
            shard_label=os.path.basename(sdir.rstrip("/")),
        )


if __name__ == "__main__":
    main()
