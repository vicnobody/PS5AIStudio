#!/usr/bin/env python3
"""
mine_pack_a_nearmiss.py — Offline V4.0 Pack_A Near-Miss / Crash / Unstuck Sub-Clip Miner
========================================================================================
Scans `video_value_catalog.json` (`TIER_B` + `clips_native` + `live_trials_20261225`, strictly
`0%-HUD` and `activeUniqueFps >= 22.0`, excluding quarantined / excluded / dead-wall clips)
for genuine driving hazard & recovery events:
  1. `upper_hood_brake`   (emergency front obstacle brake)
  2. `crash_cut_brake`    (camera-cut / high-impact collision brake, `rawFrameDiff >= 35`)
  3. `high_risk`          (neural hazard spike `rawNeuralRiskProb >= 0.55` during active driving)
  4. `ego_stuck_rev`      (`bumper_unstuck` / `ego_stuck_rev` escape after forward approach)

For each qualifying event:
  - Cuts a clean, frame-accurate `10.0s` H.264 sub-clip covering `[t_event - 7.5s, t_event + 2.5s]`
    (clamped cleanly inside `[0, durationSec]`),
  - Writes strictly monotonic frame-aligned `actions.jsonl` (with BOTH top-level & nested `obs`
    fields so both `audit_video_training_value.py` and `pack_v40_memmap_shard.py` read exact
    `motionEma`, `rawFrameDiff`, `policyWeight`, `risk05`, `upperHoodLCR`, `s1State`),
  - Writes `meta.json` matching the `v3.4-v4.0-auto-sysid-pack-v1` schema,
  - Renders a crisp `3x2` visual verification contact sheet so every episode can be visually
    verified via `read_file` BEFORE promotion into `human_packs/Pack_A_NearMiss_Crash/`.

Zero PS5 time required! Supports `--stage` (mine to staging for visual audit), `--promote`
(promote visually verified candidate IDs into `human_packs/Pack_A_NearMiss_Crash/`), and
`--self-test` (offline synthetic unit test).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
FIELD_TEST_DIR = SCRIPT_DIR / "v33_field_test_20261225"
DEFAULT_CATALOG_PATH = SCRIPT_DIR / "video_value_catalog.json"
DEFAULT_EXCLUDE_PATH = SCRIPT_DIR / "training_exclude_clips.json"
DEFAULT_STAGING_DIR = FIELD_TEST_DIR / "mined_pack_a_candidates"
DEFAULT_PACK_A_DIR = FIELD_TEST_DIR / "human_packs" / "Pack_A_NearMiss_Crash"
DEFAULT_VISUAL_CHECKS_DIR = FIELD_TEST_DIR / "sysid_visual_checks"

PACK_A_NAME = "Pack_A_NearMiss_Crash"
ALLOWED_COLLECTIONS = {"clips_native", "live_trials_20261225"}
WINDOW_PRE_SEC = 7.5
WINDOW_POST_SEC = 2.5
WINDOW_TOTAL_SEC = WINDOW_PRE_SEC + WINDOW_POST_SEC


def _f(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def sanitize_slug(text: str, max_len: int = 56) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(text or "").strip()).strip("_")
    return s[:max_len] or "ep"


def sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def utc_iso_from_epoch(epoch: float) -> str:
    return (
        dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def extract_clean_tag(raw_tag: str) -> str:
    s = str(raw_tag or "").strip()
    if "•" in s:
        s = s.split("•")[-1].strip()
    if "[K6:" in s:
        s = s.split("[K6:")[0].strip()
    return s


def strip_pos_neg(tag: str) -> str:
    return re.sub(r"^(pos|neg):", "", extract_clean_tag(tag)).strip().lower()


def normalize_action(src: Any) -> Dict[str, Any]:
    d = src if isinstance(src, dict) else {}
    btns_raw = d.get("buttons") if isinstance(d.get("buttons"), list) else []
    buttons = [str(b).strip().lower() for b in btns_raw if str(b).strip()]
    return {
        "lx": round(_clamp(_f(d.get("lx"), 0.0), -1.0, 1.0), 4),
        "ly": round(_clamp(_f(d.get("ly"), 0.0), -1.0, 1.0), 4),
        "rx": round(_clamp(_f(d.get("rx"), 0.0), -1.0, 1.0), 4),
        "ry": round(_clamp(_f(d.get("ry"), 0.0), -1.0, 1.0), 4),
        "r2": round(_clamp(_f(d.get("r2"), 0.0), 0.0, 1.0), 4),
        "l2": round(_clamp(_f(d.get("l2"), 0.0), 0.0, 1.0), 4),
        "buttons": buttons,
    }


def load_exclude_ids(exclude_path: Path) -> Set[str]:
    if not exclude_path.is_file():
        return set()
    try:
        doc = json.loads(exclude_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    out: Set[str] = set()
    for item in doc.get("excludedClips") or []:
        if isinstance(item, dict) and item.get("clipId"):
            out.add(str(item["clipId"]).strip())
        elif isinstance(item, str) and item.strip():
            out.add(item.strip())
    return out


def load_telemetry_rows(tel_path: Path, audit_root: Path) -> List[Dict[str, Any]]:
    raw_rows: List[Dict[str, Any]] = []
    if tel_path.suffix == ".jsonl":
        for line in tel_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    raw_rows.append(obj)
            except Exception:
                continue
    elif tel_path.suffix == ".json":
        try:
            doc = json.loads(tel_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            doc = {}
        if isinstance(doc, dict):
            win_dump = doc.get("windowDump") if isinstance(doc.get("windowDump"), dict) else {}
            win_folder = str(win_dump.get("folderName") or "").strip()
            elapsed = _f(doc.get("elapsedSec"), 0.0)
            win_end_ts = _f(win_dump.get("endTs"), -1.0)
            base_ts = (win_end_ts - elapsed) if (win_end_ts > 0 and elapsed > 0) else -1.0
            win_jsonl = audit_root / "debug_windows" / win_folder / "telemetry_window.jsonl" if win_folder else None
            win_rows: List[Dict[str, Any]] = []
            if win_jsonl and win_jsonl.is_file():
                for line in win_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.strip():
                        try:
                            o = json.loads(line)
                            if isinstance(o, dict):
                                win_rows.append(o)
                        except Exception:
                            pass
            if win_rows and base_ts > 0:
                first_w = max(0.0, _f(win_rows[0].get("ts"), base_ts) - base_ts)
                for sr in doc.get("samples") or []:
                    if isinstance(sr, dict) and _f(sr.get("t"), 0.0) < first_w - 0.05:
                        raw_rows.append(sr)
                for wr in win_rows:
                    wc = dict(wr)
                    wc["tSec"] = max(0.0, _f(wr.get("ts"), base_ts) - base_ts)
                    raw_rows.append(wc)
            else:
                for sr in doc.get("samples") or []:
                    if isinstance(sr, dict):
                        raw_rows.append(sr)

    norm: List[Dict[str, Any]] = []
    start_ns: Optional[int] = None
    for r in raw_rows:
        if r.get("monotonicNs") is not None and int(_f(r.get("monotonicNs"), 0)) > 0:
            start_ns = int(_f(r.get("monotonicNs"), 0))
            break

    for idx, r in enumerate(raw_rows):
        obs = r.get("obs") if isinstance(r.get("obs"), dict) else {}
        merged = dict(obs)
        merged.update(r)
        if start_ns is not None and merged.get("monotonicNs") is not None:
            t_sec = max(0.0, (int(_f(merged.get("monotonicNs"), start_ns)) - start_ns) * 1e-9)
        elif merged.get("tSec") is not None:
            t_sec = max(0.0, _f(merged.get("tSec"), 0.0))
        elif merged.get("t") is not None:
            t_sec = max(0.0, _f(merged.get("t"), 0.0))
        else:
            t_sec = idx / 30.0

        act_src = (
            merged.get("fsmAction")
            if isinstance(merged.get("fsmAction"), dict)
            else (
                merged.get("appliedAction")
                if isinstance(merged.get("appliedAction"), dict)
                else (
                    merged.get("action")
                    if isinstance(merged.get("action"), dict)
                    else merged.get("lastAct")
                )
            )
        )
        act = normalize_action(act_src)
        ml_act = normalize_action(merged.get("mlAct"))
        raw_tag = str(
            merged.get("fsmTag")
            or merged.get("fsmLastTag")
            or (merged.get("appliedAction") or {}).get("tag")
            or ""
        )
        clean_tag = extract_clean_tag(raw_tag)
        low_tag = strip_pos_neg(raw_tag)
        hood = merged.get("upperHoodLCR")
        if isinstance(hood, list) and len(hood) >= 3:
            hood3 = [round(_clamp(_f(x, 0.85), 0.0, 1.0), 4) for x in hood[:3]]
        else:
            hood3 = [0.85, 0.85, 0.85]

        norm.append(
            {
                "idx": idx,
                "tSec": round(t_sec, 4),
                "s1State": str(merged.get("s1State") or merged.get("s1") or "unknown").strip().lower(),
                "motionEma": _f(merged.get("motionEma", merged.get("motion")), 0.0),
                "rawFrameDiff": _f(merged.get("rawFrameDiff"), 0.0),
                "egoSpeed": _f(merged.get("egoSpeed"), 0.0),
                "closingRateC": _f(merged.get("closingRateC"), 0.0),
                "upperHoodLCR": hood3,
                "uC": hood3[1],
                "corridorDepth9": merged.get("corridorDepth9") if isinstance(merged.get("corridorDepth9"), list) else None,
                "corridorRoad9": merged.get("corridorRoad9") if isinstance(merged.get("corridorRoad9"), list) else None,
                "roadFrac": _f(merged.get("roadFrac"), 0.0),
                "roadCenterX": _f(merged.get("roadCenterX"), 0.0),
                "nearestVeh": merged.get("nearestVeh"),
                "vehFrac": _f(merged.get("vehFrac"), 0.0),
                "lowerCenterVehFrac": _f(merged.get("lowerCenterVehFrac"), 0.0),
                "gpsDetected": bool(merged.get("gpsDetected", False)),
                "minimapGpsConf": _f(merged.get("minimapGpsConf"), 0.0),
                "minimapNavSteer": _f(merged.get("minimapNavSteer", merged.get("navSteerAux")), 0.0),
                "actConf": _f(merged.get("actConf"), 0.0),
                "rawActConf": _f(merged.get("rawActConf"), 0.0),
                "oodConf": _f(merged.get("oodConf"), 0.0),
                "rawNeuralRiskProb": _f(merged.get("rawNeuralRiskProb"), 0.0),
                "action": act,
                "mlAct": ml_act,
                "fsmTag": clean_tag,
                "lowTag": low_tag,
                "fsmCallStack": merged.get("fsmCallStack") if isinstance(merged.get("fsmCallStack"), list) else [],
                "guardFlags": merged.get("guardFlags") if isinstance(merged.get("guardFlags"), dict) else {},
            }
        )

    norm.sort(key=lambda r: (r["tSec"], r["idx"]))
    return norm


def is_driving_row(r: Dict[str, Any]) -> bool:
    if r["s1State"] == "in_vehicle":
        return True
    lt = r["lowTag"]
    driving_tokens = (
        "corridor_sf",
        "upper_hood_brake",
        "crash_cut_brake",
        "bumper_unstuck",
        "ego_stuck_rev",
        "drop_phantom_l2",
        "cruise_floor",
        "ood_caution",
        "sysid_b_",
        "sysid_a_",
        "sysid_c_",
        "opt_a_",
    )
    if any(tok in lt for tok in driving_tokens):
        return True
    if r["action"]["r2"] >= 0.15 or r["action"]["l2"] >= 0.15:
        return True
    return False


def classify_event_trigger(r: Dict[str, Any]) -> Optional[Tuple[str, float]]:
    """
    Detect the 4 target Pack_A event classes:
      - `upper_hood_brake`
      - `crash_cut_brake`
      - `ego_stuck_rev` (`bumper_unstuck` / `ego_stuck_rev`)
      - `high_risk` (`rawNeuralRiskProb >= 0.55`)
    Returns `(event_type, severity_score)` or None.
    """
    if r["s1State"] in ("menu", "map", "loading", "cutscene", "busted", "wasted", "in_water"):
        return None
    if not is_driving_row(r):
        return None

    lt = r["lowTag"]
    uC = r["uC"]
    risk = r["rawNeuralRiskProb"]
    diff = r["rawFrameDiff"]
    mot = r["motionEma"]

    if "upper_hood_brake" in lt or (uC <= 0.32 and r["action"]["l2"] >= 0.55 and r["action"]["r2"] <= 0.05):
        return ("upper_hood_brake", 95.0 + (1.0 - uC) * 30.0 + risk * 20.0)
    if "crash_cut_brake" in lt or (diff >= 35.0 and mot >= 1.2):
        return ("crash_cut_brake", 90.0 + min(diff, 80.0) * 0.5 + (1.0 - uC) * 20.0)
    if "bumper_unstuck" in lt or "ego_stuck_rev" in lt:
        return ("ego_stuck_rev", 85.0 + risk * 20.0)
    if risk >= 0.55 and (mot >= 1.0 or uC <= 0.55 or diff >= 8.0):
        return ("high_risk", 60.0 + risk * 40.0 + (1.0 - uC) * 15.0)
    return None


def evaluate_window_quality(
    rows: Sequence[Dict[str, Any]],
    t_start: float,
    t_end: float,
    t_event: float,
    ev_type: str,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify the 10s window `[t_start, t_end]` is genuine active driving with zero dead-wall marathons."""
    win = [r for r in rows if t_start - 0.05 <= r["tSec"] <= t_end + 0.05]
    if len(win) < 15:
        return False, {"reject": "too_few_telemetry_rows"}

    pre = [r for r in win if r["tSec"] <= t_event + 0.05]
    if len(pre) < 8:
        return False, {"reject": "too_short_pre_event"}

    # Reject menu / map / wasted / busted / water dominated windows
    bad_states = sum(1 for r in win if r["s1State"] in ("menu", "map", "loading", "cutscene", "busted", "wasted", "in_water"))
    if bad_states / float(len(win)) > 0.12:
        return False, {"reject": f"bad_state_ratio={bad_states/len(win):.2f}"}

    # Reject on-foot walking clips (require strong driving signal!)
    driving_rows = sum(1 for r in win if is_driving_row(r))
    in_veh_rows = sum(1 for r in win if r["s1State"] == "in_vehicle")
    r2_l2_rows = sum(1 for r in win if r["action"]["r2"] >= 0.15 or r["action"]["l2"] >= 0.15)
    on_foot_walk_rows = sum(1 for r in win if abs(r["action"]["ly"]) >= 0.30 and r["action"]["r2"] < 0.05)
    if on_foot_walk_rows / float(len(win)) > 0.15:
        return False, {"reject": "on_foot_walk_sticks"}
    if driving_rows / float(len(win)) < 0.65 or (in_veh_rows == 0 and r2_l2_rows / float(len(win)) < 0.35):
        return False, {"reject": f"not_driving(drv={driving_rows/len(win):.2f},inVeh={in_veh_rows})"}

    # Check dead-wall streak inside window (strictly <= 4.5s!)
    max_dead_wall = 0.0
    dw_t0: Optional[float] = None
    for r in win:
        pushing = r["action"]["r2"] >= 0.25 and r["action"]["l2"] < 0.15
        still = r["motionEma"] < 0.35 and r["rawFrameDiff"] < 1.2
        if pushing and still:
            if dw_t0 is None:
                dw_t0 = r["tSec"]
            else:
                max_dead_wall = max(max_dead_wall, r["tSec"] - dw_t0)
        else:
            dw_t0 = None
    if max_dead_wall > 4.5:
        return False, {"reject": f"dead_wall_in_window={max_dead_wall:.2f}s"}

    # Require real pre-event vehicle motion so we capture actual approach into hazard!
    pre_active = sum(1 for r in pre if r["motionEma"] >= 0.70 or r["rawFrameDiff"] >= 1.0)
    pre_active_ratio = pre_active / float(len(pre))
    min_pre_active = 0.25 if ev_type == "ego_stuck_rev" else 0.40
    if pre_active_ratio < min_pre_active:
        return False, {"reject": f"low_pre_motion_ratio={pre_active_ratio:.2f}"}

    stats = {
        "windowRows": len(win),
        "drivingRatio": round(driving_rows / float(len(win)), 3),
        "inVehicleRatio": round(in_veh_rows / float(len(win)), 3),
        "preActiveMotionRatio": round(pre_active_ratio, 3),
        "maxDeadWallSec": round(max_dead_wall, 3),
        "peakRiskProb": round(max(r["rawNeuralRiskProb"] for r in win), 4),
        "peakRawFrameDiff": round(max(r["rawFrameDiff"] for r in win), 2),
        "minUpperHoodC": round(min(r["uC"] for r in win), 4),
        "peakMotionEma": round(max(r["motionEma"] for r in win), 2),
    }
    return True, stats


def probe_mp4(mp4_path: Path) -> Dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate:format=duration,size",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
        timeout=15.0,
    )
    doc = json.loads(out or "{}")
    st = (doc.get("streams") or [{}])[0]
    fmt = doc.get("format") or {}
    dur = _f(fmt.get("duration"), 0.0)
    nb = int(_f(st.get("nb_frames"), 0))
    if nb <= 0:
        out2 = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_packets",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "json",
                str(mp4_path),
            ],
            text=True,
            timeout=15.0,
        )
        nb = int(_f(((json.loads(out2 or "{}").get("streams") or [{}])[0]).get("nb_read_packets"), 0))
    return {
        "width": int(_f(st.get("width"), 1280)),
        "height": int(_f(st.get("height"), 720)),
        "durationSec": round(dur, 4),
        "nbFrames": nb,
        "realFps": round(nb / dur, 2) if dur > 0 else 0.0,
        "sizeBytes": int(_f(fmt.get("size"), mp4_path.stat().st_size if mp4_path.exists() else 0)),
    }


def cut_subclip_mp4(src_mp4: Path, t_start: float, dur_sec: float, dst_mp4: Path) -> Dict[str, Any]:
    """Frame-accurate H.264 cut `[t_start, t_start + dur_sec]` with clean keyframe at t=0."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, t_start):.4f}",
            "-i",
            str(src_mp4),
            "-t",
            f"{dur_sec:.4f}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ],
        check=True,
        timeout=45.0,
    )
    return probe_mp4(dst_mp4)


def render_3x2_contact_sheet(mp4_path: Path, duration_sec: float, out_jpg: Path) -> Path:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(duration_sec))
    # Sample 6 points covering lead-in -> pre-event -> event (t~7.5s) -> post-event recovery (t~9.3s)
    fracs = (0.06, 0.28, 0.50, 0.70, 0.80, 0.94)
    with tempfile.TemporaryDirectory(prefix="packa_3x2_") as tmp_s:
        tmp_d = Path(tmp_s)
        tiles: List[Path] = []
        for idx, frac in enumerate(fracs):
            ts = max(0.04, min(dur - 0.06, dur * frac))
            tp = tmp_d / f"t_{idx}.jpg"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(mp4_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=640:360",
                    "-q:v",
                    "3",
                    str(tp),
                ],
                check=True,
                timeout=15.0,
            )
            tiles.append(tp)
        inputs: List[str] = []
        for tp in tiles:
            inputs.extend(["-i", str(tp)])
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                *inputs,
                "-filter_complex",
                "[0:v][1:v][2:v]hstack=inputs=3[top];[3:v][4:v][5:v]hstack=inputs=3[bot];[top][bot]vstack=inputs=2[v]",
                "-map",
                "[v]",
                "-q:v",
                "3",
                str(out_jpg),
            ],
            check=True,
            timeout=20.0,
        )
    return out_jpg


def write_aligned_subclip_actions(
    rows: Sequence[Dict[str, Any]],
    t_start: float,
    t_end: float,
    t_event: float,
    ev_type: str,
    episode_id: str,
    nb_frames: int,
    clip_dur: float,
    out_actions: Path,
) -> Dict[str, Any]:
    """
    Build 1-to-1 frame-aligned, strictly monotonic `actions.jsonl` for the cut sub-clip.
    Writes BOTH top-level (`motionEma`, `rawFrameDiff`, `policyWeight`, `risk05`) and nested `obs`
    fields so `audit_video_training_value.py`, `harvest_v34_training_data.py`, and
    `pack_v40_memmap_shard.py` all consume identical verified values.
    """
    win = [r for r in rows if t_start - 0.15 <= r["tSec"] <= t_end + 0.15]
    if not win:
        raise RuntimeError(f"No telemetry rows in [{t_start}, {t_end}]")

    t_ev_local = max(0.0, min(clip_dur, t_event - t_start))
    base_epoch = 1798180000.0 + t_start
    base_mono_ns = 1_000_000_000
    prev_mono = base_mono_ns - 1

    # Map each video frame `0..nb_frames-1` to nearest telemetry row in window
    win_ts = [r["tSec"] for r in win]
    import bisect

    out_actions.parent.mkdir(parents=True, exist_ok=True)
    w0_n = 0
    w1_n = 0
    risk05_n = 0
    zero_anc_n = 0

    with out_actions.open("w", encoding="utf-8") as fh:
        for fi in range(max(1, nb_frames)):
            t_local = (fi / float(max(1, nb_frames))) * clip_dur
            t_abs = t_start + t_local
            pos = bisect.bisect_left(win_ts, t_abs)
            best_i = 0
            best_dt = float("inf")
            for ci in (pos - 1, pos):
                if 0 <= ci < len(win):
                    d = abs(win_ts[ci] - t_abs)
                    if d < best_dt:
                        best_dt = d
                        best_i = ci
            r = win[best_i]

            mono_ns = base_mono_ns + int(round(t_local * 1e9))
            if mono_ns <= prev_mono:
                mono_ns = prev_mono + 1_000_000
            prev_mono = mono_ns
            ts_ep = round(base_epoch + t_local, 6)

            lt = r["lowTag"]
            is_open_loop = (
                lt.startswith("sysid_b_scurve_")
                or lt in ("sysid_b_full_accel", "sysid_b_pure_coast", "sysid_a_approach_hazard", "sysid_a_coast_nearmiss_tap")
            )
            # Policy weight decoupling:
            # - `crash_cut_brake` / `high_risk` collision approach within [-2.5s, +0.2s] before impact -> policyWeight=0.0
            # - Clean SF recovery (`upper_hood_brake`, `bumper_unstuck`, `ego_stuck_rev`, `corridor_sf_drive`, brake recovery) -> policyWeight=1.0
            dt_to_ev = t_ev_local - t_local
            if is_open_loop or r["s1State"] in ("menu", "map", "loading"):
                pw = 0.0
            elif ev_type == "crash_cut_brake" and (0.0 <= dt_to_ev <= 2.5):
                pw = 0.0
            elif ev_type == "high_risk" and (0.0 <= dt_to_ev <= 2.0) and r["action"]["l2"] < 0.25:
                pw = 0.0
            else:
                pw = 1.0

            # Risk05 label: 1.0 within [t_ev_local - 1.5s, t_ev_local + 0.5s]
            r05 = 1.0 if (-0.5 <= dt_to_ev <= 1.5) else 0.0
            is_zero = (
                r["s1State"] == "in_vehicle"
                and r["motionEma"] < 0.22
                and r["action"]["r2"] < 0.02
                and r["action"]["l2"] < 0.05
            )

            if pw <= 0.0:
                w0_n += 1
            else:
                w1_n += 1
            if r05 >= 0.5:
                risk05_n += 1
            if is_zero:
                zero_anc_n += 1

            obs_dict = {
                "s1State": r["s1State"],
                "motionEma": round(r["motionEma"], 4),
                "rawFrameDiff": round(r["rawFrameDiff"], 4),
                "egoSpeed": round(r["egoSpeed"], 6),
                "closingRateC": round(r["closingRateC"], 6),
                "upperHoodLCR": r["upperHoodLCR"],
                "corridorDepth9": r["corridorDepth9"],
                "corridorRoad9": r["corridorRoad9"],
                "roadFrac": round(r["roadFrac"], 4),
                "roadCenterX": round(r["roadCenterX"], 4),
                "nearestVeh": r["nearestVeh"],
                "vehFrac": round(r["vehFrac"], 4),
                "lowerCenterVehFrac": round(r["lowerCenterVehFrac"], 4),
                "gpsDetected": r["gpsDetected"],
                "minimapGpsConf": round(r["minimapGpsConf"], 4),
                "minimapNavSteer": round(r["minimapNavSteer"], 4),
                "actConf": round(r["actConf"], 4),
                "rawActConf": round(r["rawActConf"], 4),
                "oodConf": round(r["oodConf"], 4),
                "rawNeuralRiskProb": round(r["rawNeuralRiskProb"], 6),
                "mlAct": r["mlAct"],
                "fsmLastTag": r["fsmTag"],
                "fsmCallStack": r["fsmCallStack"],
                "guardFlags": r["guardFlags"],
            }

            row = {
                "frameIdx": fi,
                "monotonicNs": mono_ns,
                "ts": ts_ep,
                "tSec": round(t_local, 4),
                "wallTimeIso": utc_iso_from_epoch(ts_ep),
                "pack": PACK_A_NAME,
                "episodeId": episode_id,
                "action": r["action"],
                "isHumanOverride": False,
                "isAutoSysId": True,
                "isMinedNearMiss": True,
                "isOpenLoopExcitation": bool(is_open_loop or pw == 0.0),
                "policyWeight": pw,
                "risk05": r05,
                "egoSpeedZeroAnchor": bool(is_zero),
                "s1State": r["s1State"],
                "motionEma": round(r["motionEma"], 4),
                "rawFrameDiff": round(r["rawFrameDiff"], 4),
                "rawNeuralRiskProb": round(r["rawNeuralRiskProb"], 6),
                "upperHoodLCR": r["upperHoodLCR"],
                "fsmTag": r["fsmTag"],
                "zeroHud": True,
                "obs": obs_dict,
            }
            fh.write(json.dumps(sanitize_json(row), ensure_ascii=False, allow_nan=False) + "\n")

    return {
        "actionsCount": max(1, nb_frames),
        "policyWeightZeroFrames": w0_n,
        "policyWeightOneFrames": w1_n,
        "risk05PositiveFrames": risk05_n,
        "egoSpeedZeroAnchorFrames": zero_anc_n,
        "eventTimeInClipSec": round(t_ev_local, 3),
    }


def mine_candidates(
    catalog_path: Path,
    exclude_path: Path,
    staging_dir: Path,
    visual_dir: Path,
    max_candidates: int = 18,
    min_active_fps: float = 22.0,
) -> Dict[str, Any]:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    exclude_ids = load_exclude_ids(exclude_path)
    audit_root = catalog_path.parent

    discovered: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for v in cat.get("videos") or []:
        if v.get("isExactDuplicateCopy"):
            continue
        rel = str(v.get("relPath") or "")
        abs_p = Path(str(v.get("absPath") or (audit_root / rel)))
        col = str(v.get("collection") or "")
        tier = str(v.get("tier") or "")

        if not (tier == "TIER_B_SILVER_30FPS_USABLE" or col in ALLOWED_COLLECTIONS):
            continue
        if not v.get("isZeroHudClean") or v.get("isQuarantinedExcludeClip") or tier == "TIER_D_REJECT_QUARANTINE":
            continue
        if any(eid and eid in rel for eid in exclude_ids):
            continue
        if not abs_p.is_file():
            continue

        vf = v.get("videoForensics") or {}
        act_fps = max(_f(vf.get("activeWindowUniqueFpsP50"), 0.0), _f(vf.get("effectiveUniqueFps"), 0.0))
        if act_fps < min_active_fps:
            continue
        dur = _f(vf.get("durationSec"), 0.0)
        if dur < WINDOW_TOTAL_SEC + 0.3:
            continue

        beh = v.get("behavior") or {}
        tel_p_str = str(beh.get("telemetryPath") or "")
        tel_p = Path(tel_p_str) if tel_p_str else (abs_p.parent / "telemetry.jsonl")
        if not tel_p.is_file():
            continue

        rows = load_telemetry_rows(tel_p, audit_root=audit_root)
        if len(rows) < 20:
            continue

        # Scan for onset triggers separated by >= 8.0s
        clip_triggers: List[Tuple[float, str, float]] = []  # (score, ev_type, t_event)
        last_ev_by_type: Dict[str, float] = {}
        for r in rows:
            t_s = r["tSec"]
            if t_s < 4.5 or t_s > dur - 1.2:
                continue
            trig = classify_event_trigger(r)
            if trig is None:
                continue
            ev_type, score = trig
            if t_s - last_ev_by_type.get(ev_type, -999.0) < 8.0:
                continue
            # Prefer onset of a burst (first frame meeting criterion)
            last_ev_by_type[ev_type] = t_s
            clip_triggers.append((score, ev_type, t_s))

        if not clip_triggers:
            continue

        # Sort triggers by priority (prefer upper_hood_brake & ego_stuck_rev & high_risk & crash_cut_brake)
        clip_triggers.sort(key=lambda x: -x[0])
        picked_times: List[float] = []
        for score, ev_type, t_ev in clip_triggers:
            if any(abs(t_ev - pt) < 7.5 for pt in picked_times):
                continue
            t_start = max(0.0, min(t_ev - WINDOW_PRE_SEC, dur - WINDOW_TOTAL_SEC))
            t_end = t_start + WINDOW_TOTAL_SEC
            ok, stats = evaluate_window_quality(rows, t_start, t_end, t_ev, ev_type)
            if not ok:
                skipped.append({"relPath": rel, "evType": ev_type, "tEvent": round(t_ev, 2), **stats})
                continue
            # Bonus for exact [-7.5, +2.5] lead-in and diverse event types
            lead_in = t_ev - t_start
            lead_bonus = 12.0 if lead_in >= 6.8 else 0.0
            in_veh_bonus = 15.0 * stats["inVehicleRatio"]
            rank_score = score + lead_bonus + in_veh_bonus + min(act_fps, 30.0)
            discovered.append(
                {
                    "rankScore": round(rank_score, 2),
                    "evType": ev_type,
                    "relPath": rel,
                    "absPath": str(abs_p),
                    "telPath": str(tel_p),
                    "sourceTier": tier,
                    "collection": col,
                    "activeUniqueFps": round(act_fps, 2),
                    "effectiveUniqueFps": round(_f(vf.get("effectiveUniqueFps"), 0.0), 2),
                    "sourceDurationSec": round(dur, 2),
                    "tEvent": round(t_ev, 3),
                    "tStart": round(t_start, 3),
                    "tEnd": round(t_end, 3),
                    "stats": stats,
                }
            )
            picked_times.append(t_ev)
            if len(picked_times) >= 2:
                break

    # Balanced selection across all 4 event types so no single type monopolizes candidates
    by_type: Dict[str, List[Dict[str, Any]]] = {
        "upper_hood_brake": [],
        "ego_stuck_rev": [],
        "crash_cut_brake": [],
        "high_risk": [],
    }
    for d in sorted(discovered, key=lambda x: -x["rankScore"]):
        by_type.setdefault(d["evType"], []).append(d)

    selected: List[Dict[str, Any]] = []
    seen_clips: Dict[str, int] = {}
    quotas = [("upper_hood_brake", 5), ("ego_stuck_rev", 5), ("crash_cut_brake", 5), ("high_risk", 5)]
    for ev_t, q in quotas:
        count = 0
        for item in by_type.get(ev_t, []):
            if seen_clips.get(item["relPath"], 0) >= 2:
                continue
            selected.append(item)
            seen_clips[item["relPath"]] = seen_clips.get(item["relPath"], 0) + 1
            count += 1
            if count >= q or len(selected) >= max_candidates:
                break

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)

    staged_records: List[Dict[str, Any]] = []
    for idx, cand in enumerate(selected, 1):
        src_folder = Path(cand["relPath"]).parent.name
        src_short = sanitize_slug(src_folder, max_len=28)
        cand_id = f"cand_{idx:02d}_{cand['evType']}_{src_short}_t{int(round(cand['tEvent'])):02d}s"
        c_dir = staging_dir / cand_id
        c_dir.mkdir(parents=True, exist_ok=True)

        vid_mp4 = c_dir / "video.mp4"
        media = cut_subclip_mp4(Path(cand["absPath"]), cand["tStart"], WINDOW_TOTAL_SEC, vid_mp4)
        rows = load_telemetry_rows(Path(cand["telPath"]), audit_root=audit_root)
        act_stats = write_aligned_subclip_actions(
            rows=rows,
            t_start=cand["tStart"],
            t_end=cand["tEnd"],
            t_event=cand["tEvent"],
            ev_type=cand["evType"],
            episode_id=cand_id,
            nb_frames=media["nbFrames"],
            clip_dur=media["durationSec"],
            out_actions=c_dir / "actions.jsonl",
        )
        sheet_path = visual_dir / f"mined_packA_{cand_id}_3x2.jpg"
        render_3x2_contact_sheet(vid_mp4, media["durationSec"], sheet_path)

        meta = {
            "schemaVersion": "v3.4-v4.0-auto-sysid-pack-v1",
            "zeroHud": True,
            "hudOverlay": False,
            "isZeroHudClean": True,
            "deadWallMarathon": False,
            "isAutoSysId": True,
            "isHumanOverride": False,
            "isMinedNearMiss": True,
            "pack": PACK_A_NAME,
            "candidateId": cand_id,
            "episodeId": cand_id,
            "eventType": cand["evType"],
            "scenarioType": f"mined_10s_{cand['evType']}",
            "sourceRelPath": cand["relPath"],
            "sourceAbsPath": cand["absPath"],
            "sourceTelemetryPath": cand["telPath"],
            "sourceTier": cand["sourceTier"],
            "sourceActiveUniqueFps": cand["activeUniqueFps"],
            "sourceEffectiveUniqueFps": cand["effectiveUniqueFps"],
            "sliceStartSec": cand["tStart"],
            "sliceEndSec": cand["tEnd"],
            "sourceEventSec": cand["tEvent"],
            "durationSec": media["durationSec"],
            "nbFrames": media["nbFrames"],
            "realFps": media["realFps"],
            "width": media["width"],
            "height": media["height"],
            "videoPath": str(vid_mp4),
            "actionsPath": str(c_dir / "actions.jsonl"),
            "contactSheet3x2Path": str(sheet_path),
            "windowStats": cand["stats"],
            **act_stats,
            "outcome": "staged_pending_visual_audit",
            "visualAuditPassed": False,
        }
        (c_dir / "meta.json").write_text(
            json.dumps(sanitize_json(meta), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staged_records.append(meta)

    manifest = {
        "generatedAtUtc": utc_iso_from_epoch(dt.datetime.now().timestamp()),
        "totalDiscoveredEvents": len(discovered),
        "stagedCount": len(staged_records),
        "skippedCount": len(skipped),
        "countsByEventType": {k: sum(1 for r in staged_records if r["eventType"] == k) for k in by_type},
        "staged": staged_records,
    }
    (staging_dir / "mining_manifest.json").write_text(
        json.dumps(sanitize_json(manifest), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def next_episode_num(pack_dir: Path) -> int:
    if not pack_dir.exists():
        return 1
    nums: List[int] = []
    for p in pack_dir.iterdir():
        if p.is_dir():
            m = re.match(r"^ep_(\d+)_", p.name)
            if m:
                nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1


def promote_verified_candidates(
    staging_dir: Path,
    pack_a_dir: Path,
    visual_dir: Path,
    candidate_ids: Sequence[str],
    visual_notes: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Promote visually verified candidate folders into `human_packs/Pack_A_NearMiss_Crash/ep_NN_.../`."""
    pack_a_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)
    notes_map = visual_notes or {}
    promoted: List[Dict[str, Any]] = []
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")

    for cid in candidate_ids:
        src_dir = staging_dir / cid
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Candidate dir not found: {src_dir}")
        meta = json.loads((src_dir / "meta.json").read_text(encoding="utf-8"))
        ep_num = next_episode_num(pack_a_dir)
        ev_type = sanitize_slug(meta.get("eventType", "nearmiss"), max_len=20)
        src_slug = sanitize_slug(Path(meta.get("sourceRelPath", "clip")).parent.name, max_len=28)
        meaning = sanitize_slug(f"mined_{ev_type}_{src_slug}", max_len=52)
        episode_id = f"ep_{ep_num:02d}_{stamp}_{meaning}"
        dst_dir = pack_a_dir / episode_id
        dst_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(src_dir / "video.mp4", dst_dir / "video.mp4")
        named_mp4 = dst_dir / f"{stamp}_{meaning}.mp4"
        if named_mp4.exists() or named_mp4.is_symlink():
            named_mp4.unlink()
        os.symlink("video.mp4", named_mp4)

        # Rewrite episodeId inside actions.jsonl cleanly
        dst_actions = dst_dir / "actions.jsonl"
        with (src_dir / "actions.jsonl").open("r", encoding="utf-8") as fin, dst_actions.open("w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["episodeId"] = episode_id
                fout.write(json.dumps(sanitize_json(row), ensure_ascii=False, allow_nan=False) + "\n")

        final_sheet = visual_dir / f"{PACK_A_NAME}__{episode_id}_3x2.jpg"
        src_sheet = Path(meta.get("contactSheet3x2Path", ""))
        if src_sheet.is_file():
            shutil.copy2(src_sheet, final_sheet)
        else:
            render_3x2_contact_sheet(dst_dir / "video.mp4", _f(meta.get("durationSec"), 10.0), final_sheet)

        meta.update(
            {
                "episodeId": episode_id,
                "meaning": meaning,
                "videoPath": str(dst_dir / "video.mp4"),
                "namedVideoPath": str(named_mp4),
                "actionsPath": str(dst_actions),
                "contactSheet3x2Path": str(final_sheet),
                "outcome": "clean_verified_gold_3x2",
                "visualAuditPassed": True,
                "visualAuditNote": notes_map.get(cid, "Visually verified 3x2 contact sheet via read_file"),
            }
        )
        (dst_dir / "meta.json").write_text(
            json.dumps(sanitize_json(meta), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        promoted.append(meta)

    return promoted


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mine_pack_a_selftest_") as tmp_s:
        tmp = Path(tmp_s)
        clip_dir = tmp / "clips_native" / "20261225_150000_synth_brake_test"
        clip_dir.mkdir(parents=True)
        mp4 = clip_dir / "clip.mp4"
        # Create 12s synthetic 30fps MP4
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=12:size=320x180:rate=30",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(mp4),
            ],
            check=True,
            timeout=20.0,
        )
        tel = clip_dir / "telemetry.jsonl"
        lines = []
        for i in range(360):
            t = round(i / 30.0, 4)
            is_brake = 8.5 <= t <= 9.5
            lines.append(
                json.dumps(
                    {
                        "frameIdx": i,
                        "tSec": t,
                        "s1State": "in_vehicle",
                        "motionEma": 4.5 if t < 9.0 else 1.2,
                        "rawFrameDiff": 3.5,
                        "upperHoodLCR": [0.75, 0.25 if is_brake else 0.78, 0.76],
                        "rawNeuralRiskProb": 0.78 if is_brake else 0.12,
                        "fsmTag": "pos:upper_hood_brake" if is_brake else "pos:corridor_sf_drive",
                        "appliedAction": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0 if is_brake else 0.55, "l2": 0.95 if is_brake else 0.0, "buttons": []},
                    }
                )
            )
        tel.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cat = {
            "videos": [
                {
                    "relPath": "clips_native/20261225_150000_synth_brake_test/clip.mp4",
                    "absPath": str(mp4),
                    "collection": "clips_native",
                    "isExactDuplicateCopy": False,
                    "tier": "TIER_B_SILVER_30FPS_USABLE",
                    "isZeroHudClean": True,
                    "isQuarantinedExcludeClip": False,
                    "videoForensics": {"durationSec": 12.0, "activeWindowUniqueFpsP50": 26.0, "effectiveUniqueFps": 26.0},
                    "behavior": {"telemetryPath": str(tel)},
                }
            ]
        }
        cat_p = tmp / "video_value_catalog.json"
        cat_p.write_text(json.dumps(cat), encoding="utf-8")

        man = mine_candidates(cat_p, tmp / "exclude.json", tmp / "staging", tmp / "vis", max_candidates=5)
        assert man["stagedCount"] == 1, f"Expected 1 staged candidate, got {man}"
        c0 = man["staged"][0]
        assert c0["eventType"] == "upper_hood_brake"
        assert abs(c0["durationSec"] - 10.0) < 0.25
        assert c0["risk05PositiveFrames"] > 0
        assert Path(c0["contactSheet3x2Path"]).is_file()

        prom = promote_verified_candidates(tmp / "staging", tmp / "Pack_A", tmp / "vis", [c0["candidateId"]])
        assert len(prom) == 1
        assert prom[0]["visualAuditPassed"] is True
        assert Path(prom[0]["videoPath"]).is_file()
        assert Path(prom[0]["namedVideoPath"]).is_symlink()

    print(json.dumps({"ok": True, "selfTest": "PASS"}, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline V4.0 Pack_A Pre-Event Sub-Clip Miner")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    ap.add_argument("--exclude", type=Path, default=DEFAULT_EXCLUDE_PATH)
    ap.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    ap.add_argument("--pack-a-dir", type=Path, default=DEFAULT_PACK_A_DIR)
    ap.add_argument("--visual-dir", type=Path, default=DEFAULT_VISUAL_CHECKS_DIR)
    ap.add_argument("--max-candidates", type=int, default=16)
    ap.add_argument("--min-active-fps", type=float, default=22.0)
    ap.add_argument("--stage", action="store_true", help="Mine & stage 10s sub-clips + 3x2 contact sheets")
    ap.add_argument("--promote", nargs="+", default=None, help="Promote visually verified candidate IDs")
    ap.add_argument("--notes-json", default="{}", help="Optional JSON map {candidateId: visualAuditNote}")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.stage:
        man = mine_candidates(
            catalog_path=args.catalog,
            exclude_path=args.exclude,
            staging_dir=args.staging_dir,
            visual_dir=args.visual_dir,
            max_candidates=args.max_candidates,
            min_active_fps=args.min_active_fps,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "totalDiscoveredEvents": man["totalDiscoveredEvents"],
                    "stagedCount": man["stagedCount"],
                    "countsByEventType": man["countsByEventType"],
                    "candidates": [
                        {
                            "id": r["candidateId"],
                            "evType": r["eventType"],
                            "tStart": r["sliceStartSec"],
                            "tEvent": r["sourceEventSec"],
                            "dur": r["durationSec"],
                            "frames": r["nbFrames"],
                            "actFps": r["sourceActiveUniqueFps"],
                            "risk05Pos": r["risk05PositiveFrames"],
                            "pw0": r["policyWeightZeroFrames"],
                            "pw1": r["policyWeightOneFrames"],
                            "sheet": r["contactSheet3x2Path"],
                            "stats": r["windowStats"],
                        }
                        for r in man["staged"]
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.promote:
        notes = json.loads(args.notes_json)
        prom = promote_verified_candidates(
            staging_dir=args.staging_dir,
            pack_a_dir=args.pack_a_dir,
            visual_dir=args.visual_dir,
            candidate_ids=args.promote,
            visual_notes=notes,
        )
        print(json.dumps({"ok": True, "promotedCount": len(prom), "episodes": [p["episodeId"] for p in prom]}, indent=2))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
