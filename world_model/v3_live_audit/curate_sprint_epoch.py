#!/usr/bin/env python3
"""
PS5 AI Studio — V4.0 0%-HUD Sprint Dataset Curation, 30FPS CFR Standard, Disk Safety Guard & Proof Pipeline
(`world_model/v3_live_audit/curate_sprint_epoch.py`)
===========================================================================================================
Pure Python 3 stdlib + `ffprobe`/`ffmpeg` CLI (0 external pip packages, strictly offline,
ZERO PS5 / `:8766` / `:8767` network calls).

Pipeline per Epoch (run during every `:10/:25/:40/:55` Pit Stop):
  1. Verifies **100% `0%-HUD`** (path rules + metadata/telemetry flags + pixel-level top-strip &
     top-left static-overlay forensics via 64x36 grayscale pipe).
  2. Measures container FPS, encoded FPS, `effectiveUniqueFps`, and active-window unique FPS
     (`activeWindowUniqueFpsP50` / `Peak`), plus PS5 30Hz-in-60Hz Fidelity & fake slideshow checks.
  3. Detects EVERY **`>10.0s` dead-wall marathon / stationary stall** (telemetry throttle/stick-push
     zero-motion streaks + visual zero-motion fallback) and reports exact honest dead seconds
     (`honestDeadWallSecondsGt10s`, `maxDeadWallStreakSec`, `deadSpans`) back to the Epoch Scoreboard.
  4. Retains **ONLY**:
     (a) High-value V4.0 training clips (100% `0%-HUD`, 0 dead-wall marathons):
         - `gold_sell_runs/`              (verified steal -> GPS -> drive -> Pay 'n' Spray sell)
         - `gold_survival_recoveries/`    (verified pillar unstuck, police evasion, swim-out, switch-seat)
         - `gold_corridor_and_nearmiss/`  (clean high-FPS driving, GPS turns, emergency brakes & swerves)
     (b) Compact `<= 10.0s` failure-evidence clips (`evidence_before_fix/`, strictly OUT of training)
         centered on failure/stall onset for visual before/after debugging & multi-model replay.
  5. Transcodes EVERY retained clip (`gold_*` + `evidence_before_fix/`) to deterministic
     **constant `30 FPS` (`-r 30 -fps_mode cfr`, `1280×720` H.264 `crf 20`, `yuv420p`, `0%-HUD`)**
     paired with 1:1 frame-aligned `<stem>.actions.jsonl` (exact `N == nb_frames` rows at `dt=1/30s`)
     so V3.0 / V3.3 / V4.0 / V5.0 can run deterministic side-by-side mask comparison on the exact
     same video!
  6. Builds `3x2` JPEG contact sheets (`1920x720`) under `contact_sheets/epoch_NN/`.
  7. Immediately DELETES raw 60Hz source chunks & full waste/dead-wall videos after extracting honest
     $T_{\text{dead}}$ metrics and transcoding retained clips, enforcing Mac SSD **`>= 25.0 GB` free**
     across a 12-hour sprint (while NEVER touching pre-sprint historical clips!).
  8. Atomically updates `world_model/v3_live_audit/v40_sprint_dataset/sprint_dataset_manifest.json`
     (`allow_nan=False`) using strict naming **`YYYYMMDD_HHMM_epochNN_<meaning>.mp4`**.
"""

from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import datetime
import hashlib
import json
import math
import operator
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = pathlib.Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
DEFAULT_AUDIT_ROOT = PROJECT_ROOT / "world_model" / "v3_live_audit"
DEFAULT_CLIPS_NATIVE_DIR = DEFAULT_AUDIT_ROOT / "clips_native"
DEFAULT_DATASET_ROOT = DEFAULT_AUDIT_ROOT / "v40_sprint_dataset"
DEFAULT_EXCLUDE_JSON = DEFAULT_AUDIT_ROOT / "training_exclude_clips.json"
DEFAULT_EPOCH_CHARTS_DIR = DEFAULT_AUDIT_ROOT / "epoch_charts"

DRIVE_SPRINT_ROOT_ID = "1FOKqoLk8bo-hgOMa408HeNjsIw6zE5gu"
DRIVE_SPRINT_ROOT_URL = "https://drive.google.com/drive/folders/1FOKqoLk8bo-hgOMa408HeNjsIw6zE5gu"
DRIVE_FOLDER_IDS: Dict[str, str] = {
    "gold_sell_runs": "1hOkUjIFirNwnbJQrnxbwDe1J-Lr7aXrb",
    "gold_survival_recoveries": "1aefVdIJkKk3YCIEWY6hgBcsKDwkSUMNs",
    "gold_corridor_and_nearmiss": "1_NVqmVUz1EVAC95hRGT1iBw3BlBrivsY",
    "evidence_before_fix": "1oOwhFGL1FOGe5v2p5k_DWutp4XIhQoLT",
    "epoch_charts": "1QExVveykSuA-85H03mJQVQE1QG8TfB8W",
    "pre_sprint_archive": "1wRdPv1LZFxdU5WRJObRBBfdepQ0ybDK5",
}
DEFAULT_KEEP_LOCAL_EPOCHS = 2

BUCKET_SELL = "gold_sell_runs"
BUCKET_SURVIVAL = "gold_survival_recoveries"
BUCKET_CORRIDOR = "gold_corridor_and_nearmiss"
BUCKET_EVIDENCE = "evidence_before_fix"
BUCKET_QUARANTINE = "quarantine_dead_waste"

GOLD_BUCKETS: Tuple[str, ...] = (BUCKET_SELL, BUCKET_SURVIVAL, BUCKET_CORRIDOR)
RETAINED_BUCKETS: Tuple[str, ...] = (BUCKET_SELL, BUCKET_SURVIVAL, BUCKET_CORRIDOR, BUCKET_EVIDENCE)
ALL_BUCKETS: Tuple[str, ...] = (
    BUCKET_SELL,
    BUCKET_SURVIVAL,
    BUCKET_CORRIDOR,
    BUCKET_EVIDENCE,
    BUCKET_QUARANTINE,
)

GRAY_W = 64
GRAY_H = 36
GRAY_NPIX = GRAY_W * GRAY_H
NEAR_IDENTICAL_MAD_THRESH = 0.35
DEAD_WALL_MARATHON_SEC = 10.0

TARGET_CFR_FPS = 30
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
TARGET_CRF = 20
EVIDENCE_CLIP_SEC = 10.0
MAX_EVIDENCE_PER_EPOCH = 3

DEFAULT_MIN_FREE_GB = 25.0
DEFAULT_MAX_TEMP_GB = 2.5

HUD_VIOLATION_PATH_RE = re.compile(
    r"(?:^|[_\-/])(hud_review|with_hud|hud_overlay|burnin_hud)(?:$|[_\-/.])",
    re.IGNORECASE,
)
ZERO_HUD_SAFE_RE = re.compile(
    r"(?:0%\s*hud|zero_hud|0pct_hud|0hud|no_hud|clean_0hud)",
    re.IGNORECASE,
)

# Strict sell patterns — outer loop `steal_and_sell_car` NEVER counts as car_sold!
SELL_CONFIRMED_RE = re.compile(
    r"(?:^|[^a-z0-9])(car_sold|sell_car_confirmed|sell_car_done|sell_car_complete|"
    r"sell_car_success|paynspray_sold|paynspray_sell_confirmed|pns_sold|sold_at_paynspray)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
SELL_MENU_RE = re.compile(r"sell_car_menu", re.IGNORECASE)
PAUSE_ABORT_RE = re.compile(
    r"(?:pause_abort|儲存遊戲|save_game_abort|accidental_pause|pause_menu_abort)",
    re.IGNORECASE,
)

SURVIVAL_PILLAR_RE = re.compile(
    r"ego_stuck_rev|bumper_unstuck|pillar_unstuck|wall_wedge_rev|wall_unstuck",
    re.IGNORECASE,
)
SURVIVAL_POLICE_RE = re.compile(
    r"evade_police_sf|evade_police|police_evasion|wanted_escape",
    re.IGNORECASE,
)
SURVIVAL_WATER_RE = re.compile(
    r"swim_to_shore_sf|swim_to_shore|water_swim_out|water_escape",
    re.IGNORECASE,
)
SURVIVAL_SEAT_RE = re.compile(
    r"switch_seat|qte_switch_seat|passenger_switch",
    re.IGNORECASE,
)
SURVIVAL_GENERIC_RE = re.compile(r"survival_recovery", re.IGNORECASE)

NEARMISS_RE = re.compile(
    r"upper_hood_brake|crash_cut_brake|nearmiss|near_miss|hazard_override|"
    r"emergency_brake|evasive_swerve|sharp_swerve|corridor_avoid|collision_avoid",
    re.IGNORECASE,
)
CORRIDOR_DRIVE_RE = re.compile(
    r"corridor_sf_drive|corridor_drive|gps_drive|opt_a_driving_shield|opt_a_toggle_shield|"
    r"closed_loop_drive|curb_parallel|steal_getaway",
    re.IGNORECASE,
)
MICRO_SKILL_RE = re.compile(
    r"qte_lockpick|k3_hotwire|door_prompt|steal_car|set_paynspray_waypoint|"
    r"navigate_menu_atlas|lock_and_approach|qte_mash_square",
    re.IGNORECASE,
)
BUSTED_WASTED_RE = re.compile(
    r"(?:^|[^a-z0-9])(is_busted|busted|wasted|arrested|player_died)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
SPRINT_EPOCH_SOURCE_RE = re.compile(r"(?:epoch[_\-]?\d+|sprint[_\-]?e\d+|live_epoch)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Numeric, JSON & Path Helpers
# ---------------------------------------------------------------------------


def is_finite_num(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def parse_fraction_fps(rate_str: Any) -> float:
    if not rate_str or not isinstance(rate_str, str):
        return 0.0
    if "/" in rate_str:
        parts = rate_str.split("/", 1)
        num = safe_float(parts[0], 0.0)
        den = safe_float(parts[1], 0.0)
        return (num / den) if den > 0.0 else 0.0
    return safe_float(rate_str, 0.0)


def sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(v) for v in obj]
    return obj


def atomic_write_json(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_obj(data)
    payload = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, path)


def normalize_clip_slug(name: str) -> str:
    stem = pathlib.Path(name).stem.lower()
    m = re.match(r"^(\d{8})_(\d{4})\d{2}_(.+)$", stem)
    if m:
        return f"{m.group(1)}_{m.group(2)}_{m.group(3)}"
    return stem


def load_excluded_clips(exclude_json_path: Optional[pathlib.Path]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not exclude_json_path or not exclude_json_path.exists():
        return out
    try:
        doc = json.loads(exclude_json_path.read_text(encoding="utf-8"))
        for item in doc.get("excludedClips") or []:
            cid = str(item.get("clipId") or "").strip()
            reason = str(item.get("reason") or "quarantined_in_training_exclude_clips.json").strip()
            if cid:
                out[cid.lower()] = reason
                out[normalize_clip_slug(cid)] = reason
    except Exception:
        pass
    return out


def compute_content_fingerprint(path: pathlib.Path) -> str:
    try:
        st = path.stat()
        size = st.st_size
        h = hashlib.sha256()
        h.update(f"size:{size}:".encode("ascii"))
        chunk_sz = 65536
        with path.open("rb") as f:
            head = f.read(chunk_sz)
            h.update(head)
            if size > chunk_sz:
                f.seek(max(0, size - chunk_sz))
                h.update(f.read(chunk_sz))
        return f"{size}_{h.hexdigest()[:20]}"
    except OSError:
        return f"err_{path}"


def get_disk_free_gb(mount_path: str = "/") -> float:
    usage = shutil.disk_usage(mount_path)
    return round(usage.free / (1024.0 ** 3), 3)


def dir_size_bytes(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    total = 0
    seen_inodes: Set[Tuple[int, int]] = set()
    for root, _dirs, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                st = os.stat(fp)
                key = (st.st_dev, st.st_ino)
                if key not in seen_inodes:
                    seen_inodes.add(key)
                    total += st.st_size
            except OSError:
                pass
    return total


def extract_timestamp_stamp(mp4_path: pathlib.Path, meta_doc: Dict[str, Any]) -> str:
    for candidate in (mp4_path.parent.name, mp4_path.stem):
        m = re.match(r"^(\d{8})_(\d{4})(?:\d{2})?(?:_|$)", candidate)
        if m:
            return f"{m.group(1)}_{m.group(2)}"
    iso = str(meta_doc.get("createdAtLocal") or meta_doc.get("createdAtISO") or "").strip()
    if iso:
        try:
            dt = datetime.datetime.fromisoformat(iso.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone()
            return dt.strftime("%Y%m%d_%H%M")
        except ValueError:
            pass
    try:
        dt = datetime.datetime.fromtimestamp(mp4_path.stat().st_mtime)
        return dt.strftime("%Y%m%d_%H%M")
    except OSError:
        return datetime.datetime.now().strftime("%Y%m%d_%H%M")


def build_epoch_named_filename(
    stamp_yyyymmdd_hhmm: str,
    epoch_num: int,
    meaning: str,
    used_names: Set[str],
) -> str:
    """Enforce strict user naming convention: `YYYYMMDD_HHMM_epochNN_<meaning>.mp4`."""
    clean_meaning = re.sub(r"[^A-Za-z0-9_\-]+", "_", meaning.strip().lower()).strip("_-")
    clean_meaning = re.sub(r"_+", "_", clean_meaning)[:56] or "clip"
    base = f"{stamp_yyyymmdd_hhmm}_epoch{epoch_num:02d}_{clean_meaning}"
    cand = f"{base}.mp4"
    idx = 2
    while cand in used_names:
        cand = f"{base}_{idx:02d}.mp4"
        idx += 1
    used_names.add(cand)
    return cand


# ---------------------------------------------------------------------------
# Forensic Pillar 1 & 2: Video Forensics (Unique FPS, Visual Motion, 0%-HUD)
# ---------------------------------------------------------------------------


def probe_mp4_stream(mp4_path: pathlib.Path) -> Dict[str, Any]:
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,sample_rate,channels",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(mp4_path),
    ]
    res = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=20, check=True)
    info = json.loads(res.stdout or "{}")
    streams = info.get("streams") or []
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not v_streams:
        raise RuntimeError("no_video_stream")
    st0 = v_streams[0]
    a0 = a_streams[0] if a_streams else None
    fmt = info.get("format") or {}
    r_str = str(st0.get("r_frame_rate") or "0/0")
    avg_str = str(st0.get("avg_frame_rate") or "0/0")
    dur = safe_float(fmt.get("duration"), 0.0) or safe_float(st0.get("duration"), 0.0)
    nb_f = int(safe_float(st0.get("nb_frames"), 0))
    if nb_f <= 0 and dur > 0:
        nb_f = max(1, int(round(dur * max(1.0, parse_fraction_fps(avg_str) or parse_fraction_fps(r_str)))))
    return {
        "codecName": str(st0.get("codec_name") or "unknown"),
        "width": int(safe_float(st0.get("width"), 0)),
        "height": int(safe_float(st0.get("height"), 0)),
        "rFrameRateStr": r_str,
        "avgFrameRateStr": avg_str,
        "rFps": round(parse_fraction_fps(r_str), 3),
        "avgFps": round(parse_fraction_fps(avg_str), 3),
        "nbFrames": nb_f,
        "durationSec": round(dur, 4),
        "fileSizeBytes": int(safe_float(fmt.get("size"), mp4_path.stat().st_size)),
        "hasAudio": bool(a0 is not None),
        "audioCodec": str(a0.get("codec_name") or "") if a0 else "",
        "audioSampleRate": int(safe_float(a0.get("sample_rate"), 0)) if a0 else 0,
        "audioChannels": int(safe_float(a0.get("channels"), 0)) if a0 else 0,
    }


def probe_mp4_has_audio(mp4_path: pathlib.Path) -> bool:
    try:
        return bool(probe_mp4_stream(mp4_path).get("hasAudio"))
    except Exception:
        return False


def probe_and_decode_video_forensics(mp4_path: pathlib.Path) -> Dict[str, Any]:
    try:
        st_size = mp4_path.stat().st_size
    except OSError:
        st_size = 0

    if st_size < 128:
        return {
            "corrupted": True,
            "corruptReason": f"file_too_small_or_empty:{st_size}B",
            "fileSizeBytes": st_size,
        }

    try:
        meta_p = probe_mp4_stream(mp4_path)
    except Exception as exc:
        return {
            "corrupted": True,
            "corruptReason": f"ffprobe_failed:{type(exc).__name__}",
            "fileSizeBytes": st_size,
        }

    width = meta_p["width"]
    height = meta_p["height"]
    codec_name = meta_p["codecName"]
    r_rate_str = meta_p["rFrameRateStr"]
    avg_rate_str = meta_p["avgFrameRateStr"]
    r_fps = meta_p["rFps"]
    avg_fps = meta_p["avgFps"]
    nb_frames_header = meta_p["nbFrames"]
    duration_sec = meta_p["durationSec"]

    ff_cmd = [
        "ffmpeg",
        "-v",
        "quiet",
        "-threads",
        "2",
        "-i",
        str(mp4_path),
        "-fps_mode",
        "passthrough",
        "-vf",
        f"scale={GRAY_W}:{GRAY_H}:flags=area,format=gray",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    try:
        dec_res = subprocess.run(ff_cmd, capture_output=True, timeout=90)
        if dec_res.returncode != 0:
            ff_cmd_fb = [
                "ffmpeg",
                "-v",
                "quiet",
                "-threads",
                "2",
                "-i",
                str(mp4_path),
                "-vsync",
                "0",
                "-vf",
                f"scale={GRAY_W}:{GRAY_H}:flags=area,format=gray",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            dec_res = subprocess.run(ff_cmd_fb, capture_output=True, timeout=90)
        raw = dec_res.stdout
    except Exception as exc:
        return {
            "corrupted": True,
            "corruptReason": f"ffmpeg_decode_exception:{type(exc).__name__}",
            "fileSizeBytes": st_size,
        }

    decoded_frames = len(raw) // GRAY_NPIX
    if decoded_frames <= 0:
        return {
            "corrupted": True,
            "corruptReason": "decoded_zero_frames",
            "fileSizeBytes": st_size,
        }

    if duration_sec <= 0.01:
        fallback_fps = avg_fps if 0.5 <= avg_fps <= 120.0 else (r_fps if 0.5 <= r_fps <= 120.0 else 30.0)
        duration_sec = decoded_frames / max(1.0, fallback_fps)

    encoded_fps = decoded_frames / duration_sec
    container_fps = r_fps if (0.5 <= r_fps <= 120.0) else (avg_fps if avg_fps > 0.0 else encoded_fps)

    mv = memoryview(raw)
    frames_mv = [mv[i * GRAY_NPIX : (i + 1) * GRAY_NPIX] for i in range(decoded_frames)]
    _sub = operator.sub
    _abs = abs
    inv_npix = 1.0 / GRAY_NPIX

    mads: List[float] = [
        sum(map(_abs, map(_sub, frames_mv[i - 1], frames_mv[i]))) * inv_npix
        for i in range(1, decoded_frames)
    ]

    dup_count = sum(1 for d in mads if d < NEAR_IDENTICAL_MAD_THRESH)
    unique_count = 1 + (len(mads) - dup_count)
    dup_ratio = dup_count / max(1, len(mads))
    effective_unique_fps = unique_count / duration_sec
    mean_consecutive_mad = (sum(mads) / len(mads)) if mads else 0.0
    max_consecutive_mad = max(mads) if mads else 0.0

    win_1s = max(1, int(round(encoded_fps)))
    active_win_ufps: List[float] = []
    alternating_30hz_in_60hz_windows = 0
    for s in range(0, len(mads), win_1s):
        chunk = mads[s : s + win_1s]
        if len(chunk) >= max(3, win_1s // 2) and max(chunk) >= 1.5:
            win_dur = len(chunk) / max(1.0, encoded_fps)
            u_in_win = sum(1 for x in chunk if x >= NEAR_IDENTICAL_MAD_THRESH)
            active_win_ufps.append(u_in_win / max(0.1, win_dur))
            if encoded_fps >= 40.0 and len(chunk) >= 12:
                hi_idx = [k for k in range(1, len(chunk) - 1) if chunk[k] >= 2.5]
                flanked = sum(1 for k in hi_idx if chunk[k - 1] < 0.45 and chunk[k + 1] < 0.45)
                if len(hi_idx) >= 4 and (flanked / len(hi_idx)) >= 0.55:
                    alternating_30hz_in_60hz_windows += 1

    active_win_ufps_sorted = sorted(active_win_ufps)
    active_ufps_p50 = (
        active_win_ufps_sorted[len(active_win_ufps_sorted) // 2]
        if active_win_ufps_sorted
        else effective_unique_fps
    )
    active_ufps_peak = max(active_win_ufps_sorted) if active_win_ufps_sorted else effective_unique_fps

    is_fake_high_fps_container = bool(
        encoded_fps >= 20.0
        and decoded_frames >= 20
        and dup_ratio >= 0.55
        and effective_unique_fps < (0.45 * encoded_fps)
        and active_ufps_peak < 16.0
    )
    is_ps5_30hz_fidelity_in_60hz_stream = bool(
        encoded_fps >= 40.0 and alternating_30hz_in_60hz_windows >= 2
    )

    step_half_sec = max(1, int(round(0.5 * encoded_fps)))
    half_sec_mads: List[float] = []
    if decoded_frames > step_half_sec:
        for i in range(0, decoded_frames - step_half_sec, step_half_sec):
            d = sum(map(_abs, map(_sub, frames_mv[i], frames_mv[i + step_half_sec]))) * inv_npix
            half_sec_mads.append(d)
    elif mads:
        half_sec_mads.append(max(mads))

    step_dt_sec = step_half_sec / max(1.0, encoded_fps)
    active_half_sec_count = sum(1 for d in half_sec_mads if d >= 1.8)
    active_motion_ratio = (active_half_sec_count / len(half_sec_mads)) if half_sec_mads else 0.0

    visual_zero_spans: List[Dict[str, Any]] = []
    cur_start_idx: Optional[int] = None
    max_zero_streak_sec = 0.0
    abrupt_cut_spikes = 0

    for idx, d in enumerate(half_sec_mads):
        if d >= 28.0:
            abrupt_cut_spikes += 1
        if d < 1.0:
            if cur_start_idx is None:
                cur_start_idx = idx
        else:
            if cur_start_idx is not None:
                span_dur = (idx - cur_start_idx) * step_dt_sec
                if span_dur > max_zero_streak_sec:
                    max_zero_streak_sec = span_dur
                if span_dur > DEAD_WALL_MARATHON_SEC:
                    visual_zero_spans.append({
                        "startSec": round(cur_start_idx * step_dt_sec, 3),
                        "endSec": round(idx * step_dt_sec, 3),
                        "durationSec": round(span_dur, 3),
                        "kind": "visual_zero_motion_gt10s",
                    })
                cur_start_idx = None

    if cur_start_idx is not None:
        span_dur = (len(half_sec_mads) - cur_start_idx) * step_dt_sec
        if span_dur > max_zero_streak_sec:
            max_zero_streak_sec = span_dur
        if span_dur > DEAD_WALL_MARATHON_SEC:
            visual_zero_spans.append({
                "startSec": round(cur_start_idx * step_dt_sec, 3),
                "endSec": round(len(half_sec_mads) * step_dt_sec, 3),
                "durationSec": round(span_dur, 3),
                "kind": "visual_zero_motion_gt10s",
            })

    visual_dead_total_gt10s = round(sum(s["durationSec"] for s in visual_zero_spans), 3)

    visual_hud_detected = False
    visual_hud_detail = "clean_0pct_hud"
    strip_tstd_ratio = 1.0
    strip_xgrad = 0.0
    corner_tstd_ratio = 1.0
    corner_xgrad = 0.0
    scene_tstd = 0.0

    if decoded_frames >= 8:
        stride = max(1, decoded_frames // 120)
        sampled = frames_mv[::stride]
        ns = len(sampled)

        def _region_stats(r0: int, r1: int, c0: int, c1: int) -> Tuple[float, float]:
            w_reg = c1 - c0
            means_reg: List[float] = []
            tstd_sum = 0.0
            cnt = 0
            for r in range(r0, r1):
                row_off = r * GRAY_W
                for c in range(c0, c1):
                    idx_px = row_off + c
                    s1 = 0
                    s2 = 0
                    for fr in sampled:
                        v = fr[idx_px]
                        s1 += v
                        s2 += v * v
                    mean_v = s1 / ns
                    var_v = max(0.0, (s2 / ns) - (mean_v * mean_v))
                    means_reg.append(mean_v)
                    tstd_sum += math.sqrt(var_v)
                    cnt += 1
            xg_sum = 0.0
            xg_cnt = 0
            for r in range(r1 - r0):
                base = r * w_reg
                for c in range(w_reg - 1):
                    xg_sum += abs(means_reg[base + c + 1] - means_reg[base + c])
                    xg_cnt += 1
            return (tstd_sum / max(1, cnt), xg_sum / max(1, xg_cnt))

        strip_tstd, strip_xgrad = _region_stats(0, 2, 0, GRAY_W)
        corner_tstd, corner_xgrad = _region_stats(0, 4, 0, 24)
        scene_tstd, _ = _region_stats(4, 18, 0, GRAY_W)

        strip_tstd_ratio = strip_tstd / max(1.0, scene_tstd)
        corner_tstd_ratio = corner_tstd / max(1.0, scene_tstd)

        if scene_tstd >= 14.0 and strip_tstd_ratio <= 0.43 and strip_xgrad >= 7.5:
            visual_hud_detected = True
            visual_hud_detail = (
                f"visual_top_hud_strip_detected(tstd_ratio={strip_tstd_ratio:.2f},glyph_xgrad={strip_xgrad:.1f})"
            )
        elif scene_tstd >= 14.0 and corner_tstd_ratio <= 0.38 and corner_xgrad >= 8.0:
            visual_hud_detected = True
            visual_hud_detail = (
                f"visual_topleft_hud_box_detected(tstd_ratio={corner_tstd_ratio:.2f},glyph_xgrad={corner_xgrad:.1f})"
            )

    return {
        "corrupted": False,
        "corruptReason": None,
        "fileSizeBytes": st_size,
        "codecName": codec_name,
        "width": width,
        "height": height,
        "durationSec": round(duration_sec, 4),
        "rFrameRateStr": r_rate_str,
        "avgFrameRateStr": avg_rate_str,
        "containerFps": round(container_fps, 3),
        "encodedFps": round(encoded_fps, 3),
        "nbFramesHeader": nb_frames_header,
        "decodedFrameCount": decoded_frames,
        "uniqueFrameCount": unique_count,
        "duplicateFrameCount": dup_count,
        "duplicateFrameRatio": round(dup_ratio, 4),
        "effectiveUniqueFps": round(effective_unique_fps, 3),
        "activeWindowUniqueFpsP50": round(active_ufps_p50, 3),
        "activeWindowUniqueFpsPeak": round(active_ufps_peak, 3),
        "isFakeHighFpsContainer": is_fake_high_fps_container,
        "isPs5Fidelity30HzIn60HzStream": is_ps5_30hz_fidelity_in_60hz_stream,
        "meanConsecutiveMad": round(mean_consecutive_mad, 4),
        "maxConsecutiveMad": round(max_consecutive_mad, 4),
        "activeMotionRatio": round(active_motion_ratio, 4),
        "visualZeroMotionMaxStreakSec": round(max_zero_streak_sec, 3),
        "visualDeadTotalSecGt10s": visual_dead_total_gt10s,
        "visualZeroSpansGt10s": visual_zero_spans,
        "abruptVisualCutSpikes": abrupt_cut_spikes,
        "visualHudDetected": visual_hud_detected,
        "visualHudDetail": visual_hud_detail,
        "hudForensics": {
            "sceneTemporalStd": round(scene_tstd, 2),
            "topStripTemporalStdRatio": round(strip_tstd_ratio, 3),
            "topStripGlyphXGrad": round(strip_xgrad, 2),
            "topLeftTemporalStdRatio": round(corner_tstd_ratio, 3),
            "topLeftGlyphXGrad": round(corner_xgrad, 2),
        },
    }


# ---------------------------------------------------------------------------
# Forensic Pillar 3: Telemetry Parsing, Event & Honest Dead-Wall Extraction
# ---------------------------------------------------------------------------


def _extract_action_axes(row: Dict[str, Any]) -> Tuple[float, float, float, float]:
    for key in ("appliedAction", "fsmAction", "action", "lastAct", "rawAct", "mlAct"):
        act = row.get(key)
        if isinstance(act, dict):
            return (
                safe_float(act.get("r2"), 0.0),
                safe_float(act.get("ly"), 0.0),
                safe_float(act.get("l2"), 0.0),
                safe_float(act.get("lx"), 0.0),
            )
    return (0.0, 0.0, 0.0, 0.0)


def _extract_row_time_sec(
    row: Dict[str, Any], idx: int, first_mono_ns: Optional[int], first_ts: Optional[float]
) -> float:
    for k in ("tSec", "t"):
        if is_finite_num(row.get(k)):
            v = float(row[k])
            if v > 1e8 and first_ts is not None:
                return max(0.0, v - first_ts)
            return max(0.0, v)
    if is_finite_num(row.get("ts")) and first_ts is not None:
        return max(0.0, float(row["ts"]) - first_ts)
    if is_finite_num(row.get("monotonicNs")) and first_mono_ns is not None:
        return max(0.0, (int(row["monotonicNs"]) - first_mono_ns) / 1e9)
    return idx * 0.05


def discover_paired_sidecars(mp4_path: pathlib.Path) -> Tuple[Optional[pathlib.Path], Optional[pathlib.Path]]:
    parent = mp4_path.resolve().parent
    tel_cands = [
        parent / "telemetry.jsonl",
        parent / "actions.jsonl",
        parent / "telemetry_window.jsonl",
        parent / f"{mp4_path.stem}_telemetry.jsonl",
        parent / f"{mp4_path.stem}.jsonl",
    ]
    meta_cands = [
        parent / "meta.json",
        parent / "summary.json",
        parent / f"{mp4_path.stem}_meta.json",
    ]
    tel = next((p for p in tel_cands if p.exists() and p.is_file()), None)
    meta = next((p for p in meta_cands if p.exists() and p.is_file()), None)
    return tel, meta


def analyze_clip_telemetry(
    mp4_path: pathlib.Path,
    vforensics: Dict[str, Any],
    telemetry_path: Optional[pathlib.Path],
    meta_path: Optional[pathlib.Path],
) -> Dict[str, Any]:
    meta_doc: Dict[str, Any] = {}
    if meta_path and meta_path.exists():
        try:
            meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta_doc = {}

    rows: List[Dict[str, Any]] = []
    if telemetry_path and telemetry_path.exists():
        try:
            with telemetry_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            rows.append(obj)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            pass

    first_mono: Optional[int] = None
    first_ts: Optional[float] = None
    for r in rows:
        if first_mono is None and is_finite_num(r.get("monotonicNs")):
            first_mono = int(r["monotonicNs"])
        for tk in ("ts", "t"):
            if first_ts is None and is_finite_num(r.get(tk)) and float(r[tk]) > 1e8:
                first_ts = float(r[tk])

    timed_rows: List[Tuple[float, Dict[str, Any]]] = []
    state_counts: Dict[str, int] = {}
    if isinstance(meta_doc.get("stateCounts"), dict):
        for k, v in meta_doc["stateCounts"].items():
            state_counts[str(k)] = int(safe_float(v, 0))

    text_blobs: List[str] = [mp4_path.name, mp4_path.parent.name]
    for mk in ("label", "meaning", "stopReason", "event", "outcome", "notes"):
        if isinstance(meta_doc.get(mk), str) and meta_doc[mk]:
            text_blobs.append(str(meta_doc[mk]))
    if isinstance(meta_doc.get("events"), list):
        text_blobs.extend(str(e) for e in meta_doc["events"] if e)

    dead_spans: List[Dict[str, Any]] = []
    dead_wall_start_t: Optional[float] = None
    dead_wall_last_t: float = 0.0
    dead_wall_max_streak_sec = 0.0

    in_water_start_t: Optional[float] = None
    in_water_max_sec = 0.0
    was_in_water = False
    recovered_from_water = False

    cutscene_start_t: Optional[float] = None
    cutscene_max_sec = 0.0
    first_idle_cutscene_t: Optional[float] = None

    was_wanted = False
    recovered_from_wanted = False
    busted_or_wasted_rows = 0
    first_busted_t: Optional[float] = None

    sell_menu_seen_t: Optional[float] = None
    sell_confirmed_explicit = bool(meta_doc.get("carSold") is True or meta_doc.get("sellSuccess") is True)
    sell_verified_by_transition = False
    pause_abort_seen = False

    survival_trigger_t: Optional[float] = None
    survival_recovered_motion = False
    survival_kinds: Set[str] = set()

    has_action_telemetry = False
    gps_active_rows = 0
    driving_moving_rows = 0
    emergency_brake_rows = 0
    sharp_swerve_rows = 0
    max_risk_prob = 0.0
    max_raw_frame_diff = 0.0
    telemetry_hud_violations = 0
    prev_s1 = ""
    prev_t = 0.0

    for idx, r in enumerate(rows):
        t_cur = _extract_row_time_sec(r, idx, first_mono, first_ts)
        timed_rows.append((t_cur, r))
        if r.get("hudViolation") is True:
            telemetry_hud_violations += 1

        obs_sub = r.get("obs") if isinstance(r.get("obs"), dict) else {}
        s1 = str(r.get("s1State") or obs_sub.get("s1State") or obs_sub.get("s1") or "").strip()
        if s1 and not meta_doc.get("stateCounts"):
            state_counts[s1] = state_counts.get(s1, 0) + 1

        row_tags: List[str] = []
        for tk in ("fsmTag", "lastTag", "event", "outcome"):
            tv = r.get(tk)
            if isinstance(tv, str) and tv:
                row_tags.append(tv)
        app_act = r.get("appliedAction")
        if isinstance(app_act, dict) and isinstance(app_act.get("tag"), str) and app_act["tag"]:
            row_tags.append(app_act["tag"])
        cs = r.get("activeCallStack")
        if isinstance(cs, list):
            row_tags.extend(str(x) for x in cs if x)
        s1_active = r.get("s1ActiveStates") or obs_sub.get("s1ActiveStates") or []
        if isinstance(s1_active, list):
            row_tags.extend(str(x) for x in s1_active if x)

        row_text = " ".join(row_tags)
        if row_tags:
            text_blobs.append(row_text)

        rfd = safe_float(r.get("rawFrameDiff", obs_sub.get("rawFrameDiff")), 0.0)
        risk_p = safe_float(r.get("rawNeuralRiskProb", obs_sub.get("rawNeuralRiskProb")), 0.0)
        mot = safe_float(r.get("motionEma", obs_sub.get("motionEma", obs_sub.get("motion"))), 0.0)
        if rfd > max_raw_frame_diff:
            max_raw_frame_diff = rfd
        if risk_p > max_risk_prob:
            max_risk_prob = risk_p

        gps_on = bool(
            r.get("gpsDetected") is True
            or obs_sub.get("gpsDetected") is True
            or safe_float(r.get("minimapGpsConf", obs_sub.get("minimapGpsConf")), 0.0) >= 0.25
        )
        if gps_on:
            gps_active_rows += 1

        r2, ly, l2, lx = _extract_action_axes(r)
        if any(k in r for k in ("appliedAction", "fsmAction", "action", "lastAct")):
            has_action_telemetry = True

        if s1 == "in_vehicle" and mot >= 0.6:
            driving_moving_rows += 1
        if s1 == "in_vehicle" and l2 >= 0.70 and (risk_p >= 0.50 or mot >= 0.5):
            emergency_brake_rows += 1
        if s1 == "in_vehicle" and abs(lx) >= 0.75 and mot >= 0.6:
            sharp_swerve_rows += 1

        if PAUSE_ABORT_RE.search(row_text) or r.get("isPauseOrMapUiVisible") is True:
            if SELL_MENU_RE.search(row_text):
                pause_abort_seen = True
        if r.get("carSold") is True or SELL_CONFIRMED_RE.search(row_text):
            sell_confirmed_explicit = True
        if SELL_MENU_RE.search(row_text) and sell_menu_seen_t is None:
            sell_menu_seen_t = t_cur
        if (
            sell_menu_seen_t is not None
            and not pause_abort_seen
            and (t_cur - sell_menu_seen_t) >= 1.0
            and prev_s1 in ("in_vehicle", "menu", "sell_car_menu")
            and s1 == "on_foot"
            and r.get("sellConfirmed") is True
        ):
            sell_verified_by_transition = True

        wanted_lv = safe_float(r.get("wantedLevel", obs_sub.get("wantedLevel")), 0.0)
        is_wanted_now = bool(
            wanted_lv > 0.0
            or "is_wanted" in row_text.lower()
            or SURVIVAL_POLICE_RE.search(row_text)
        )
        if BUSTED_WASTED_RE.search(row_text) or s1 in ("busted", "wasted"):
            busted_or_wasted_rows += 1
            if first_busted_t is None:
                first_busted_t = t_cur
        if is_wanted_now:
            was_wanted = True
            survival_kinds.add("police_evasion")
            if survival_trigger_t is None:
                survival_trigger_t = t_cur
        elif was_wanted and busted_or_wasted_rows == 0 and mot >= 0.8:
            recovered_from_wanted = True

        if s1 == "in_water" or SURVIVAL_WATER_RE.search(row_text):
            was_in_water = True
            survival_kinds.add("water_swim_out")
            if survival_trigger_t is None:
                survival_trigger_t = t_cur
            if in_water_start_t is None:
                in_water_start_t = t_cur
            in_water_max_sec = max(in_water_max_sec, t_cur - in_water_start_t)
        else:
            if was_in_water and s1 in ("on_foot", "in_vehicle") and busted_or_wasted_rows == 0:
                recovered_from_water = True
            in_water_start_t = None

        if s1 == "cutscene" and sell_menu_seen_t is None:
            if cutscene_start_t is None:
                cutscene_start_t = t_cur
            c_streak = max(0.0, t_cur - cutscene_start_t)
            if c_streak > cutscene_max_sec:
                cutscene_max_sec = c_streak
            if c_streak > 5.0 and first_idle_cutscene_t is None:
                first_idle_cutscene_t = cutscene_start_t
        else:
            cutscene_start_t = None

        if SURVIVAL_PILLAR_RE.search(row_text):
            survival_kinds.add("pillar_unstuck")
            if survival_trigger_t is None:
                survival_trigger_t = t_cur
        if SURVIVAL_SEAT_RE.search(row_text):
            survival_kinds.add("switch_seat")
            if survival_trigger_t is None:
                survival_trigger_t = t_cur
        if SURVIVAL_GENERIC_RE.search(row_text):
            survival_kinds.add("survival_recovery")
            if survival_trigger_t is None:
                survival_trigger_t = t_cur

        if survival_trigger_t is not None and (t_cur - survival_trigger_t) >= 0.5 and mot >= 0.85:
            survival_recovered_motion = True

        active_push = (r2 >= 0.25) or (abs(ly) >= 0.35)
        zero_prog = (mot < 0.35) and (rfd < 1.5)
        if active_push and zero_prog and s1 not in ("map", "menu", "loading", "pause"):
            if dead_wall_start_t is None:
                dead_wall_start_t = t_cur
            dead_wall_last_t = t_cur
            streak = max(0.0, dead_wall_last_t - dead_wall_start_t)
            if streak > dead_wall_max_streak_sec:
                dead_wall_max_streak_sec = streak
        else:
            if dead_wall_start_t is not None:
                span_dur = max(0.0, dead_wall_last_t - dead_wall_start_t)
                if span_dur > DEAD_WALL_MARATHON_SEC:
                    dead_spans.append({
                        "startSec": round(dead_wall_start_t, 3),
                        "endSec": round(dead_wall_last_t, 3),
                        "durationSec": round(span_dur, 3),
                        "kind": "telemetry_dead_wall_push_gt10s",
                    })
                dead_wall_start_t = None

        if s1:
            prev_s1 = s1
        prev_t = t_cur

    if dead_wall_start_t is not None:
        span_dur = max(0.0, max(dead_wall_last_t, prev_t) - dead_wall_start_t)
        if span_dur > dead_wall_max_streak_sec:
            dead_wall_max_streak_sec = span_dur
        if span_dur > DEAD_WALL_MARATHON_SEC:
            dead_spans.append({
                "startSec": round(dead_wall_start_t, 3),
                "endSec": round(max(dead_wall_last_t, prev_t), 3),
                "durationSec": round(span_dur, 3),
                "kind": "telemetry_dead_wall_push_gt10s",
            })

    joined_text = " ".join(text_blobs)
    if SELL_CONFIRMED_RE.search(joined_text) and not PAUSE_ABORT_RE.search(joined_text):
        sell_confirmed_explicit = True
    if SURVIVAL_PILLAR_RE.search(joined_text):
        survival_kinds.add("pillar_unstuck")
    if SURVIVAL_POLICE_RE.search(joined_text):
        survival_kinds.add("police_evasion")
    if SURVIVAL_WATER_RE.search(joined_text):
        survival_kinds.add("water_swim_out")
    if SURVIVAL_SEAT_RE.search(joined_text):
        survival_kinds.add("switch_seat")
    if SURVIVAL_GENERIC_RE.search(joined_text):
        survival_kinds.add("survival_recovery")

    total_state_ticks = sum(state_counts.values())
    menu_ratio = 0.0
    if total_state_ticks > 0:
        for k, cnt in state_counts.items():
            if k in ("map", "menu", "pause", "loading"):
                menu_ratio += cnt / total_state_ticks

    visual_zero_max = safe_float(vforensics.get("visualZeroMotionMaxStreakSec"), 0.0)
    visual_dead_total = safe_float(vforensics.get("visualDeadTotalSecGt10s"), 0.0)
    visual_spans = list(vforensics.get("visualZeroSpansGt10s") or [])

    tel_dead_total_gt10s = round(sum(s["durationSec"] for s in dead_spans), 3)
    effective_dead_spans = list(dead_spans)
    if has_action_telemetry:
        effective_dead_max = dead_wall_max_streak_sec
        effective_dead_total = tel_dead_total_gt10s
        if (
            visual_zero_max > DEAD_WALL_MARATHON_SEC
            and menu_ratio < 0.35
            and safe_float(vforensics.get("activeMotionRatio"), 0.0) < 0.05
        ):
            effective_dead_max = max(effective_dead_max, visual_zero_max)
            if visual_dead_total > effective_dead_total:
                effective_dead_total = visual_dead_total
                effective_dead_spans = visual_spans
    else:
        effective_dead_max = visual_zero_max
        effective_dead_total = visual_dead_total
        effective_dead_spans = visual_spans

    meta_hud_violation: Optional[str] = None
    hud_ov = meta_doc.get("hudOverlay")
    if hud_ov is True or meta_doc.get("hud") is True or meta_doc.get("hasHud") is True:
        meta_hud_violation = "metadata_hud_flag_true"
    elif isinstance(hud_ov, str) and not ZERO_HUD_SAFE_RE.search(hud_ov) and HUD_VIOLATION_PATH_RE.search(hud_ov):
        meta_hud_violation = f"metadata_hud_string:{hud_ov}"
    elif meta_doc.get("zeroHud") is False or meta_doc.get("cleanZeroHud") is False:
        meta_hud_violation = "metadata_zero_hud_false"
    elif telemetry_hud_violations > 0:
        meta_hud_violation = f"telemetry_hud_violation_rows:{telemetry_hud_violations}"

    has_nearmiss = bool(
        NEARMISS_RE.search(joined_text)
        or emergency_brake_rows >= 3
        or sharp_swerve_rows >= 5
        or max_risk_prob >= 0.70
        or max_raw_frame_diff >= 35.0
    )
    has_corridor = bool(
        CORRIDOR_DRIVE_RE.search(joined_text)
        or driving_moving_rows >= 10
        or gps_active_rows >= 5
    )
    has_micro_skill = bool(MICRO_SKILL_RE.search(joined_text))

    is_verified_sell_run = bool(
        (sell_confirmed_explicit or sell_verified_by_transition)
        and not pause_abort_seen
    )
    is_verified_survival_recovery = bool(
        len(survival_kinds) > 0
        and busted_or_wasted_rows == 0
        and (
            survival_recovered_motion
            or recovered_from_water
            or recovered_from_wanted
            or meta_doc.get("survivalRecoveryVerified") is True
            or (not has_action_telemetry and safe_float(vforensics.get("activeMotionRatio"), 0.0) >= 0.20)
        )
    )

    return {
        "metaDoc": meta_doc,
        "timedRows": timed_rows,
        "hasPairedTelemetry": bool(rows or state_counts),
        "telemetryPath": str(telemetry_path) if telemetry_path else None,
        "metaPath": str(meta_path) if meta_path else None,
        "telemetrySampleCount": len(rows),
        "stateCounts": state_counts,
        "menuRatio": round(menu_ratio, 4),
        "gpsActiveRows": gps_active_rows,
        "drivingMovingRows": driving_moving_rows,
        "emergencyBrakeRows": emergency_brake_rows,
        "sharpSwerveRows": sharp_swerve_rows,
        "maxNeuralRiskProb": round(max_risk_prob, 4),
        "maxRawFrameDiff": round(max_raw_frame_diff, 3),
        "bustedOrWastedRows": busted_or_wasted_rows,
        "firstBustedT": first_busted_t,
        "idleCutsceneMaxSec": round(cutscene_max_sec, 3),
        "firstIdleCutsceneT": first_idle_cutscene_t,
        "inWaterMaxSec": round(in_water_max_sec, 3),
        "deadWallMaxStreakSec": round(effective_dead_max, 3),
        "deadWallTotalSecGt10s": round(effective_dead_total, 3),
        "hasDeadWallMarathonGt10s": bool(effective_dead_max > DEAD_WALL_MARATHON_SEC),
        "deadSpans": effective_dead_spans,
        "metaHudViolation": meta_hud_violation,
        "isVerifiedSellRun": is_verified_sell_run,
        "isVerifiedSurvivalRecovery": is_verified_survival_recovery,
        "survivalKinds": sorted(survival_kinds),
        "hasNearMissOrEvasive": has_nearmiss,
        "hasCorridorDrive": has_corridor,
        "hasMicroSkill": has_micro_skill,
    }


# ---------------------------------------------------------------------------
# Deterministic 30 FPS CFR 1280x720 H.264 (crf 20) Transcoder + 1:1 `actions.jsonl`
# ---------------------------------------------------------------------------


def transcode_30fps_cfr_1280x720(
    src_mp4: pathlib.Path,
    dst_mp4: pathlib.Path,
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
    ensure_silent_audio: bool = False,
) -> Dict[str, Any]:
    """
    Transcode `src_mp4` (optionally trimmed to `[start_sec, start_sec + duration_sec]`)
    to clean deterministic **30 FPS CFR, 1280x720 H.264 crf 20, yuv420p**, automatically
    preserving stereo 48kHz AAC audio (`-c:a aac -b:a 128k`) whenever `src_mp4` carries
    an audio track (and falling back seamlessly to `-an` when silent, unless
    `ensure_silent_audio=True` is requested for mixed-stream stitching).
    """
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    )
    trim_args: List[str] = []
    if start_sec is not None and start_sec > 0.0:
        trim_args.extend(["-ss", f"{start_sec:.3f}"])
    if duration_sec is not None and duration_sec > 0.0:
        trim_args.extend(["-t", f"{duration_sec:.3f}"])

    has_audio = probe_mp4_has_audio(src_mp4)
    if has_audio:
        base_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-threads",
            "2",
            *trim_args,
            "-i",
            str(src_mp4),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-vf",
            vf,
            "-r",
            str(TARGET_CFR_FPS),
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(TARGET_CRF),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    elif ensure_silent_audio:
        base_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-threads",
            "2",
            *trim_args,
            "-i",
            str(src_mp4),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            vf,
            "-r",
            str(TARGET_CFR_FPS),
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(TARGET_CRF),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    else:
        base_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-threads",
            "2",
            *trim_args,
            "-i",
            str(src_mp4),
            "-vf",
            vf,
            "-r",
            str(TARGET_CFR_FPS),
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(TARGET_CRF),
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    res = subprocess.run(base_cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        # Fallback for older ffmpeg using `-vsync cfr`
        fb_cmd = [("-vsync" if x == "-fps_mode" else x) for x in base_cmd]
        subprocess.run(fb_cmd, capture_output=True, text=True, timeout=180, check=True)
    return probe_mp4_stream(dst_mp4)


def write_frame_aligned_actions_jsonl(
    timed_rows: Sequence[Tuple[float, Dict[str, Any]]],
    nb_frames: int,
    t_offset_sec: float,
    out_jsonl: pathlib.Path,
    is_zero_hud_clean: bool,
    bucket: str,
    named_file: str,
) -> int:
    """
    Emit exact 1:1 `nb_frames` aligned rows at deterministic `dt = 1/30.0` sec (`30 FPS CFR`),
    nearest-neighbor matched by timestamp to the source 60Hz telemetry stream.
    """
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ts_list = [t for t, _ in timed_rows]
    n_src = len(timed_rows)
    dt = 1.0 / float(TARGET_CFR_FPS)

    tmp_path = out_jsonl.with_suffix(out_jsonl.suffix + f".tmp.{os.getpid()}")
    written = 0
    with tmp_path.open("w", encoding="utf-8") as f:
        for k in range(max(0, nb_frames)):
            t_rel = round(k * dt, 4)
            t_src = round(t_offset_sec + t_rel, 4)
            rec: Dict[str, Any] = {
                "frameIdx": k,
                "tSec": t_rel,
                "srcTSec": t_src,
                "fps": float(TARGET_CFR_FPS),
                "zeroHudClean": bool(is_zero_hud_clean),
                "bucket": bucket,
                "clip": named_file,
                "telemetryAvailable": bool(n_src > 0),
            }
            if n_src > 0:
                pos = bisect.bisect_left(ts_list, t_src)
                if pos <= 0:
                    chosen_t, row = timed_rows[0]
                elif pos >= n_src:
                    chosen_t, row = timed_rows[-1]
                else:
                    t_lo, r_lo = timed_rows[pos - 1]
                    t_hi, r_hi = timed_rows[pos]
                    if abs(t_src - t_lo) <= abs(t_hi - t_src):
                        chosen_t, row = t_lo, r_lo
                    else:
                        chosen_t, row = t_hi, r_hi
                obs_sub = row.get("obs") if isinstance(row.get("obs"), dict) else {}
                rec["srcTelemetryTSec"] = round(chosen_t, 4)
                rec["s1State"] = str(row.get("s1State") or obs_sub.get("s1State") or obs_sub.get("s1") or "unknown")
                rec["motionEma"] = round(
                    safe_float(row.get("motionEma", obs_sub.get("motionEma", obs_sub.get("motion"))), 0.0), 4
                )
                rec["rawFrameDiff"] = round(
                    safe_float(row.get("rawFrameDiff", obs_sub.get("rawFrameDiff")), 0.0), 4
                )
                rec["rawNeuralRiskProb"] = round(
                    safe_float(row.get("rawNeuralRiskProb", obs_sub.get("rawNeuralRiskProb")), 0.0), 4
                )
                rec["gpsDetected"] = bool(
                    row.get("gpsDetected") is True
                    or obs_sub.get("gpsDetected") is True
                    or safe_float(row.get("minimapGpsConf", obs_sub.get("minimapGpsConf")), 0.0) >= 0.25
                )
                rec["fsmTag"] = str(row.get("fsmTag") or row.get("lastTag") or "")
                rec["divergenceDetected"] = bool(row.get("divergenceDetected") or row.get("diverged"))
                if isinstance(row.get("appliedAction"), dict):
                    rec["appliedAction"] = sanitize_json_obj(row["appliedAction"])
                elif isinstance(row.get("fsmAction"), dict):
                    rec["appliedAction"] = sanitize_json_obj(row["fsmAction"])
                if isinstance(row.get("fsmAction"), dict):
                    rec["fsmAction"] = sanitize_json_obj(row["fsmAction"])
                if isinstance(row.get("mlAct"), dict):
                    rec["mlAct"] = sanitize_json_obj(row["mlAct"])
                if isinstance(row.get("upperHoodLCR"), list):
                    rec["upperHoodLCR"] = sanitize_json_obj(row["upperHoodLCR"])
                # Stage-4 full per-frame telemetry passthrough (zero data loss for V4.0 training & HD diagnostic overlays)
                for _s4_key in (
                    "actConf",
                    "rawActConf",
                    "oodConf",
                    "fsmActive",
                    "fsmDryRun",
                    "egoSpeed",
                    "closingRateC",
                    "depthCue6",
                    "corridorDepth9",
                    "corridorRoad9",
                    "roadSeg9",
                    "poleProx9",
                    "pillarCenterProx",
                    "minimapGpsConf",
                    "minimapNavSteer",
                    "minimapNearSteer",
                    "minimapFarSteer",
                    "minimapTurnAhead",
                    "minimapDiff",
                    "stuckProb",
                    "visionStuckProb",
                    "flowMagMean",
                    "flowYawRate",
                    "flowFoeX",
                    "flowDiv",
                    "egoSpeedZeroAnchor",
                    "qteCls",
                    "qteProb",
                    "roadFrac",
                    "vehFrac",
                    "waterFrac",
                    "lane",
                    "traffic",
                    "route",
                    "minimapGeo",
                    "v3LiveOCRSample",
                    "egoVehicle",
                    "parkedCarTarget",
                    "lowerWingDepthLR",
                    "audio",
                ):
                    if _s4_key in row:
                        rec[_s4_key] = sanitize_json_obj(row[_s4_key])
                    elif _s4_key in obs_sub:
                        rec[_s4_key] = sanitize_json_obj(obs_sub[_s4_key])
            f.write(json.dumps(sanitize_json_obj(rec), ensure_ascii=False, allow_nan=False) + "\n")
            written += 1
    os.replace(tmp_path, out_jsonl)
    return written


def stitch_e2e_chunks_30fps_cfr(
    segments: Sequence[Dict[str, Any]],
    dst_mp4: pathlib.Path,
    out_jsonl: pathlib.Path,
    is_zero_hud_clean: bool,
    bucket: str,
    named_file: str,
) -> Dict[str, Any]:
    """
    Seamlessly concatenate consecutive raw 60Hz chunks (e.g., lockpick/steal -> GPS ->
    drive -> Pay 'n' Spray entry -> sell confirmation across cK..cM, <= 5:00 uncut) into ONE
    continuous deterministic 30 FPS CFR 1280x720 H.264 MP4 + ONE exact 1:1 frame-aligned
    `.actions.jsonl` with zero inter-chunk timestamp drift.

    Each segment dict:
      {
        "src_mp4": pathlib.Path,
        "timed_rows": Sequence[Tuple[float, Dict[str, Any]]],
        "start_sec": Optional[float],
        "duration_sec": Optional[float],
        "chunk_label": str,
      }
    """
    if not segments:
        raise ValueError("stitch_e2e_chunks_30fps_cfr requires at least 1 segment")
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    dt = 1.0 / float(TARGET_CFR_FPS)
    seg_meta: List[Dict[str, Any]] = []
    any_audio = any(probe_mp4_has_audio(pathlib.Path(seg["src_mp4"])) for seg in segments)

    with tempfile.TemporaryDirectory(prefix="sprint_e2e_stitch_") as tmp_s:
        tmp_d = pathlib.Path(tmp_s)
        seg_paths: List[pathlib.Path] = []
        for idx, seg in enumerate(segments):
            seg_out = tmp_d / f"seg_{idx:02d}.mp4"
            info = transcode_30fps_cfr_1280x720(
                pathlib.Path(seg["src_mp4"]),
                seg_out,
                start_sec=seg.get("start_sec"),
                duration_sec=seg.get("duration_sec"),
                ensure_silent_audio=any_audio,
            )
            seg_frames = int(info.get("nbFrames") or 0)
            if seg_frames <= 0:
                raise RuntimeError(f"Segment {idx} ({seg.get('chunk_label')}) produced 0 frames")
            seg_paths.append(seg_out)
            seg_meta.append({
                "index": idx,
                "chunk_label": str(seg.get("chunk_label") or f"seg{idx}"),
                "start_sec": float(seg.get("start_sec") or 0.0),
                "nb_frames": seg_frames,
                "duration_sec": float(info.get("durationSec") or round(seg_frames * dt, 3)),
                "timed_rows": seg.get("timed_rows") or [],
            })

        expected_total_frames = sum(m["nb_frames"] for m in seg_meta)
        if len(seg_paths) == 1:
            shutil.copy2(seg_paths[0], dst_mp4)
        else:
            list_txt = tmp_d / "concat_list.txt"
            list_txt.write_text(
                "".join(f"file '{str(p.resolve())}'\n" for p in seg_paths),
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "concat", "-safe", "0", "-i", str(list_txt),
                    "-c", "copy", "-movflags", "+faststart",
                    str(dst_mp4),
                ],
                capture_output=True,
                text=True,
                timeout=240,
                check=True,
            )
            probe_try = probe_mp4_stream(dst_mp4)
            if int(probe_try.get("nbFrames") or 0) != expected_total_frames:
                # Fallback: filter_complex concat re-encode at exact 30 FPS CFR (preserving stereo AAC when present!)
                inp_args: List[str] = []
                fc_parts: List[str] = []
                for idx, sp in enumerate(seg_paths):
                    inp_args.extend(["-i", str(sp)])
                    if any_audio:
                        fc_parts.append(f"[{idx}:v:0][{idx}:a:0]")
                    else:
                        fc_parts.append(f"[{idx}:v:0]")
                if any_audio:
                    fc = "".join(fc_parts) + f"concat=n={len(seg_paths)}:v=1:a=1[v][a]"
                    audio_args = ["-map", "[a]", "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
                else:
                    fc = "".join(fc_parts) + f"concat=n={len(seg_paths)}:v=1:a=0[v]"
                    audio_args = ["-an"]
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        *inp_args,
                        "-filter_complex", fc,
                        "-map", "[v]",
                        "-r", str(TARGET_CFR_FPS),
                        "-fps_mode", "cfr",
                        "-c:v", "libx264",
                        "-preset", "fast",
                        "-crf", str(TARGET_CRF),
                        "-pix_fmt", "yuv420p",
                        *audio_args,
                        "-movflags", "+faststart",
                        str(dst_mp4),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=True,
                )

        final_probe = probe_mp4_stream(dst_mp4)
        final_nb_frames = int(final_probe.get("nbFrames") or 0)

        # Build unified per-segment actions.jsonl mapped 1:1 to final_nb_frames
        seg_tmp_files: List[pathlib.Path] = []
        raw_rows_all: List[Dict[str, Any]] = []
        for sm in seg_meta:
            seg_jsonl = tmp_d / f"seg_{sm['index']:02d}.actions.jsonl"
            write_frame_aligned_actions_jsonl(
                timed_rows=sm["timed_rows"],
                nb_frames=sm["nb_frames"],
                t_offset_sec=sm["start_sec"],
                out_jsonl=seg_jsonl,
                is_zero_hud_clean=is_zero_hud_clean,
                bucket=bucket,
                named_file=named_file,
            )
            seg_tmp_files.append(seg_jsonl)
            with seg_jsonl.open("r", encoding="utf-8") as sf:
                for line in sf:
                    rec = json.loads(line)
                    rec["sourceSegment"] = sm["index"]
                    rec["sourceChunk"] = sm["chunk_label"]
                    raw_rows_all.append(rec)

        # Guarantee strict 1:1 length match with final_nb_frames (pad/trim by <=1 frame if fallback changed count)
        while len(raw_rows_all) < final_nb_frames and raw_rows_all:
            raw_rows_all.append(dict(raw_rows_all[-1]))
        if len(raw_rows_all) > final_nb_frames:
            raw_rows_all = raw_rows_all[:final_nb_frames]

        tmp_out = out_jsonl.with_suffix(out_jsonl.suffix + f".tmp.{os.getpid()}")
        with tmp_out.open("w", encoding="utf-8") as of:
            for k, rec in enumerate(raw_rows_all):
                rec["frameIdx"] = k
                rec["tSec"] = round(k * dt, 4)
                of.write(json.dumps(sanitize_json_obj(rec), ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(tmp_out, out_jsonl)

    return {
        **final_probe,
        "actionsFrames": len(raw_rows_all),
        "segments": [
            {
                "chunk": sm["chunk_label"],
                "startSec": sm["start_sec"],
                "nbFrames": sm["nb_frames"],
                "durationSec": sm["duration_sec"],
            }
            for sm in seg_meta
        ],
    }


# ---------------------------------------------------------------------------
# 3x2 Contact Sheet Generator (`1920x720`)
# ---------------------------------------------------------------------------


def render_3x2_contact_sheet(mp4_path: pathlib.Path, duration_sec: float, out_jpg: pathlib.Path) -> Optional[pathlib.Path]:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.4, float(duration_sec))
    fracs = (0.06, 0.24, 0.42, 0.60, 0.78, 0.94)
    try:
        with tempfile.TemporaryDirectory(prefix="sprint_3x2_") as tmp_s:
            tmp_d = pathlib.Path(tmp_s)
            tiles: List[pathlib.Path] = []
            for idx, frac in enumerate(fracs):
                ts = max(0.02, min(dur - 0.04, dur * frac))
                tp = tmp_d / f"t_{idx}.jpg"
                res = subprocess.run(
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
                        "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2",
                        "-q:v",
                        "4",
                        str(tp),
                    ],
                    capture_output=True,
                    timeout=20,
                )
                if res.returncode != 0 or not tp.exists():
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-v",
                            "error",
                            "-i",
                            str(mp4_path),
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2",
                            "-q:v",
                            "4",
                            str(tp),
                        ],
                        capture_output=True,
                        timeout=20,
                        check=True,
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
                    "4",
                    str(out_jpg),
                ],
                capture_output=True,
                timeout=25,
                check=True,
            )
        return out_jpg if out_jpg.exists() else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Clip Classification, Failure Evidence Window & Meaning Slug
# ---------------------------------------------------------------------------


def classify_sprint_clip(
    mp4_path: pathlib.Path,
    vforensics: Dict[str, Any],
    behav: Dict[str, Any],
    exclude_map: Dict[str, str],
) -> Tuple[str, str, str, bool, List[str], List[str], Optional[float]]:
    """
    Return `(bucket, meaning_slug, reason, is_zero_hud_clean, hud_reasons, detected_events, evidence_onset_sec)`.
    """
    if vforensics.get("corrupted"):
        c_reason = str(vforensics.get("corruptReason") or "corrupted_video")
        return (
            BUCKET_QUARANTINE,
            "corrupted_clip_quarantine",
            f"corrupted:{c_reason}",
            False,
            [f"corrupted:{c_reason}"],
            ["corrupted"],
            None,
        )

    hud_reasons: List[str] = []
    path_str = f"{mp4_path.parent.name}/{mp4_path.name}"
    if not ZERO_HUD_SAFE_RE.search(path_str) and HUD_VIOLATION_PATH_RE.search(path_str):
        hud_reasons.append(f"path_hud_burnin:{mp4_path.name}")
    if behav.get("metaHudViolation"):
        hud_reasons.append(str(behav["metaHudViolation"]))
    if vforensics.get("visualHudDetected"):
        hud_reasons.append(str(vforensics.get("visualHudDetail") or "visual_hud_detected"))

    is_zero_hud_clean = (len(hud_reasons) == 0)
    if not is_zero_hud_clean:
        return (
            BUCKET_QUARANTINE,
            "hud_violation_evidence10s",
            f"hud_violation({';'.join(hud_reasons)})",
            False,
            hud_reasons,
            ["hud_violation"],
            0.0,
        )

    for cand in (
        mp4_path.stem.lower(),
        normalize_clip_slug(mp4_path.name),
        mp4_path.parent.name.lower(),
        normalize_clip_slug(mp4_path.parent.name),
    ):
        if cand in exclude_map:
            ex_r = exclude_map[cand]
            return (
                BUCKET_QUARANTINE,
                "excluded_trap_quarantine",
                f"training_exclude_clips:{ex_r}",
                True,
                [],
                ["excluded_trap"],
                None,
            )

    dead_max = safe_float(behav.get("deadWallMaxStreakSec"), 0.0)
    if behav.get("hasDeadWallMarathonGt10s"):
        spans = behav.get("deadSpans") or []
        onset = safe_float(spans[0].get("startSec"), 0.0) if spans else 0.0
        return (
            BUCKET_QUARANTINE,
            f"dead_wall_{int(round(dead_max))}s_evidence10s",
            f"dead_wall_marathon_gt10s(max={dead_max:.1f}s,total={safe_float(behav.get('deadWallTotalSecGt10s'), 0.0):.1f}s)",
            True,
            [],
            ["dead_wall_marathon_gt10s"],
            max(0.0, onset - 4.0),
        )

    eff_ufps = safe_float(vforensics.get("effectiveUniqueFps"), 0.0)
    active_peak_ufps = safe_float(vforensics.get("activeWindowUniqueFpsPeak"), 0.0)
    active_mot = safe_float(vforensics.get("activeMotionRatio"), 0.0)
    best_ufps = max(eff_ufps, active_peak_ufps)

    if vforensics.get("isFakeHighFpsContainer") or best_ufps < 12.0:
        return (
            BUCKET_QUARANTINE,
            f"low_ufps_{int(round(best_ufps))}fps_waste",
            f"low_unique_fps_or_fake_container(eff={eff_ufps:.1f},activePeak={active_peak_ufps:.1f})",
            True,
            [],
            ["low_unique_fps"],
            None,
        )

    detected_events: List[str] = []
    if behav.get("isVerifiedSellRun"):
        detected_events.append("car_sold")
        if int(behav.get("gpsActiveRows") or 0) > 0:
            detected_events.append("gps_guided")
        return (
            BUCKET_SELL,
            "paynspray_sell_run",
            f"verified_paynspray_sell_run(activeUfps={active_peak_ufps:.1f})",
            True,
            [],
            detected_events,
            None,
        )

    if behav.get("isVerifiedSurvivalRecovery"):
        kinds = list(behav.get("survivalKinds") or ["survival_recovery"])
        detected_events.extend(kinds)
        slug = "_".join(kinds[:2]) + "_recovery"
        return (
            BUCKET_SURVIVAL,
            slug,
            f"verified_survival_recovery({','.join(kinds)},activeUfps={active_peak_ufps:.1f})",
            True,
            [],
            detected_events,
            None,
        )

    if int(behav.get("bustedOrWastedRows") or 0) > 0:
        onset_b = max(0.0, safe_float(behav.get("firstBustedT"), 4.0) - 5.0)
        return (
            BUCKET_QUARANTINE,
            "busted_or_wasted_evidence10s",
            "busted_or_wasted_without_recovery",
            True,
            [],
            ["busted_or_wasted"],
            onset_b,
        )

    idle_cs = safe_float(behav.get("idleCutsceneMaxSec"), 0.0)
    if idle_cs > 5.0:
        onset_cs = max(0.0, safe_float(behav.get("firstIdleCutsceneT"), 0.0) - 2.0)
        return (
            BUCKET_QUARANTINE,
            f"idle_cinematic_{int(round(idle_cs))}s_evidence10s",
            f"idle_cinematic_camera_freeze_gt5s({idle_cs:.1f}s)",
            True,
            [],
            ["idle_cinematic_camera_freeze"],
            onset_cs,
        )

    if re.search(r"incident_(?:wall_pin|stationary_stall|busted|wasted|water|pause)", path_str, re.IGNORECASE):
        return (
            BUCKET_QUARANTINE,
            "incident_stall_evidence10s",
            f"runner_flagged_incident_without_verified_recovery({mp4_path.parent.name})",
            True,
            [],
            ["runner_flagged_incident"],
            0.0,
        )

    if (
        active_mot < 0.08
        and not behav.get("hasNearMissOrEvasive")
        and not behav.get("hasMicroSkill")
    ):
        return (
            BUCKET_QUARANTINE,
            "static_idle_waste",
            f"zero_activity_static_clip(activeMotionRatio={active_mot:.3f})",
            True,
            [],
            ["static_idle_waste"],
            None,
        )

    if behav.get("hasNearMissOrEvasive"):
        detected_events.append("nearmiss_brake_swerve")
    if int(behav.get("gpsActiveRows") or 0) > 0:
        detected_events.append("gps_corridor")
    if behav.get("hasCorridorDrive"):
        detected_events.append("corridor_drive")
    if behav.get("hasMicroSkill"):
        detected_events.append("micro_skill")

    if behav.get("hasNearMissOrEvasive") and int(behav.get("gpsActiveRows") or 0) > 0:
        meaning = "gps_corridor_nearmiss_swerve"
    elif behav.get("hasNearMissOrEvasive"):
        meaning = "emergency_brake_nearmiss"
    elif int(behav.get("gpsActiveRows") or 0) > 0:
        meaning = "gps_corridor_drive"
    elif behav.get("hasCorridorDrive"):
        meaning = "corridor_drive"
    elif behav.get("hasMicroSkill"):
        meaning = "steal_qte_skill_run"
    else:
        meaning = "clean_active_gameplay"

    return (
        BUCKET_CORRIDOR,
        meaning,
        f"clean_gold_corridor_or_nearmiss(activeUfps={active_peak_ufps:.1f},motion={active_mot:.2f})",
        True,
        [],
        detected_events or ["clean_gameplay"],
        None,
    )


# ---------------------------------------------------------------------------
# Aggressive Raw Source Cleanup & Disk Safety Guard (>= 25 GB Free Guaranteed!)
# ---------------------------------------------------------------------------


def delete_raw_sprint_source(
    source_mp4: pathlib.Path,
    allow_any_processed: bool = False,
) -> Tuple[bool, int, str]:
    """
    Immediately deletes raw 60Hz source chunk MP4 (and its folder if empty/raw-epoch)
    after curation/transcoding is complete. Safety guard: only deletes clips matching
    sprint-epoch naming unless `allow_any_processed=True`, and NEVER deletes anything
    inside `human_packs/`, `v40_packed_shards/`, `v40_sprint_dataset/`, or `proofs_named/`.
    """
    rp = source_mp4.resolve()
    rp_str = str(rp)
    for protected in ("human_packs", "v40_packed_shards", "v40_sprint_dataset", "proofs_named", "clips_kept"):
        if f"/{protected}/" in rp_str:
            return (False, 0, f"protected_path:{protected}")

    is_sprint_named = bool(SPRINT_EPOCH_SOURCE_RE.search(rp.parent.name + "/" + rp.name))
    if not allow_any_processed and not is_sprint_named:
        return (False, 0, "skipped_non_sprint_source_safety")

    reclaimed = 0
    if rp.exists() and rp.is_file():
        try:
            reclaimed += rp.stat().st_size
            rp.unlink()
        except OSError as exc:
            return (False, 0, f"unlink_error:{type(exc).__name__}")

    # Also remove raw 60Hz source folder (telemetry.jsonl + meta.json) once clip.mp4 is gone
    # so 12h of raw chunks never accumulate!
    parent = rp.parent
    if rp.name == "clip.mp4" and parent.exists() and is_sprint_named:
        try:
            for extra in list(parent.iterdir()):
                if extra.is_file():
                    reclaimed += extra.stat().st_size
                    extra.unlink()
            parent.rmdir()
        except OSError:
            pass

    return (True, reclaimed, "deleted_raw_60hz_source")


# ---------------------------------------------------------------------------
# Google Drive Auto-Upload, Verification & Rolling 2-Epoch Local Eviction
# ---------------------------------------------------------------------------


def _parse_gdrive_file_id(output: str) -> str:
    txt = (output or "").strip()
    if not txt:
        return ""
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict) and obj.get("id"):
            return str(obj["id"]).strip()
    except Exception:
        pass
    m = re.search(r"\bID:\s*([A-Za-z0-9_\-]{10,})", txt)
    if m:
        return m.group(1)
    m2 = re.search(r'"id"\s*:\s*"([A-Za-z0-9_\-]{10,})"', txt)
    if m2:
        return m2.group(1)
    return ""


def upload_file_to_gdrive_and_verify(local_path: pathlib.Path, parent_folder_id: str) -> Dict[str, Any]:
    """
    Upload `local_path` via bare `gdrive mutate upload` into `parent_folder_id`,
    then verify non-zero file ID & byte size via bare `gdrive readonly info`.
    """
    if not local_path.exists() or not local_path.is_file():
        return {"ok": False, "error": f"missing_local_file:{local_path}", "fileId": "", "url": ""}
    local_sz = local_path.stat().st_size
    try:
        up_res = subprocess.run(
            ["gdrive", "mutate", "upload", str(local_path), "--parent", parent_folder_id, "--json"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if up_res.returncode != 0:
            err = (up_res.stderr or up_res.stdout or "").strip()[:240]
            return {"ok": False, "error": f"gdrive_upload_rc_{up_res.returncode}:{err}", "fileId": "", "url": ""}
        fid = _parse_gdrive_file_id(up_res.stdout + "\n" + up_res.stderr)
        if not fid:
            return {"ok": False, "error": f"gdrive_upload_no_id:{up_res.stdout[:180]}", "fileId": "", "url": ""}

        info_res = subprocess.run(
            ["gdrive", "readonly", "info", fid, "--json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if info_res.returncode != 0:
            return {"ok": False, "error": f"gdrive_verify_rc_{info_res.returncode}", "fileId": fid, "url": ""}
        info_doc = json.loads(info_res.stdout or "{}")
        remote_sz = int(safe_float(info_doc.get("size"), 0))
        if not info_doc.get("id") or (local_sz > 0 and remote_sz <= 0):
            return {
                "ok": False,
                "error": f"gdrive_verify_zero_size(local={local_sz},remote={remote_sz})",
                "fileId": fid,
                "url": "",
            }
        url = str(info_doc.get("webViewLink") or f"https://drive.google.com/file/d/{fid}/view")
        return {
            "ok": True,
            "fileId": str(info_doc["id"]),
            "url": url,
            "verifiedSizeBytes": remote_sz,
            "localSizeBytes": local_sz,
        }
    except Exception as exc:
        return {"ok": False, "error": f"gdrive_exception:{type(exc).__name__}:{exc}", "fileId": "", "url": ""}


def evict_uploaded_local_mp4s_older_than_latest_n(
    dataset_root: pathlib.Path,
    manifest_clips: List[Dict[str, Any]],
    keep_latest_epochs: int = DEFAULT_KEEP_LOCAL_EPOCHS,
) -> Dict[str, Any]:
    """
    Delete local `.mp4` (and `.actions.jsonl` if verified on Drive) for clips from epochs
    strictly older than the latest `keep_latest_epochs` epochs, ONLY when `driveVerified == True`
    and `driveFileId` is non-empty! Retains lightweight `3x2` contact sheets & manifest JSON.
    """
    epochs_present = sorted(
        {int(safe_float(c.get("epoch"), 0)) for c in manifest_clips if int(safe_float(c.get("epoch"), 0)) > 0},
        reverse=True,
    )
    keep_set = set(epochs_present[: max(1, int(keep_latest_epochs))])
    evicted_files: List[str] = []
    bytes_freed = 0

    for rec in manifest_clips:
        ep_num = int(safe_float(rec.get("epoch"), 0))
        if ep_num in keep_set or ep_num <= 0:
            continue
        if rec.get("bucket") not in RETAINED_BUCKETS:
            continue
        if not (rec.get("driveVerified") is True and rec.get("driveFileId")):
            continue

        rel = str(rec.get("relPath") or "")
        mp4_p = (dataset_root / rel) if rel else None
        evicted_any = False
        if mp4_p and mp4_p.exists() and mp4_p.is_file():
            try:
                sz = mp4_p.stat().st_size
                mp4_p.unlink()
                bytes_freed += sz
                evicted_files.append(str(mp4_p))
                evicted_any = True
            except OSError:
                pass

        act_rel = str(rec.get("actionsRelPath") or "")
        if act_rel and rec.get("actionsDriveVerified") is True and rec.get("actionsDriveFileId"):
            act_p = dataset_root / act_rel
            if act_p.exists() and act_p.is_file():
                try:
                    sz_a = act_p.stat().st_size
                    act_p.unlink()
                    bytes_freed += sz_a
                    evicted_files.append(str(act_p))
                except OSError:
                    pass

        if evicted_any or (mp4_p and not mp4_p.exists()):
            rec["localMp4EvictedAfterDriveUpload"] = True
            rec["retainedOnDisk"] = False

    return {
        "keepLatestEpochs": sorted(keep_set),
        "evictedCountThisRun": len(evicted_files),
        "bytesFreedThisRun": bytes_freed,
        "evictedFilesThisRun": evicted_files,
    }


def enforce_disk_safety_guard(
    dataset_root: pathlib.Path,
    manifest_clips: List[Dict[str, Any]],
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    max_temp_gb: float = DEFAULT_MAX_TEMP_GB,
    mount_path: str = "/",
    simulated_free_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Guarantees Mac SSD `/` keeps `>= min_free_gb` (25 GB) free and non-training temp/evidence
    storage stays under `max_temp_gb`. Prunes in strict priority order:
      1. Any residual waste MP4 in `quarantine_dead_waste/`
      2. Oldest `evidence_before_fix/` 10s clips (keeping JSON audit records & `3x2` sheets!)
      NEVER touches `gold_sell_runs/`, `gold_survival_recoveries/`, or `gold_corridor_and_nearmiss/`.
    """
    q_dir = dataset_root / BUCKET_QUARANTINE
    e_dir = dataset_root / BUCKET_EVIDENCE
    q_dir.mkdir(parents=True, exist_ok=True)
    e_dir.mkdir(parents=True, exist_ok=True)
    max_temp_bytes = int(max_temp_gb * (1024 ** 3))

    free_gb_before = simulated_free_gb if simulated_free_gb is not None else get_disk_free_gb(mount_path)
    temp_bytes_before = dir_size_bytes(q_dir) + dir_size_bytes(e_dir)

    pruned_files: List[str] = []
    bytes_freed = 0

    def _cur_free_gb() -> float:
        if simulated_free_gb is not None:
            return round(simulated_free_gb + (bytes_freed / (1024.0 ** 3)), 3)
        return get_disk_free_gb(mount_path)

    def _cur_temp_bytes() -> int:
        return dir_size_bytes(q_dir) + dir_size_bytes(e_dir)

    # Always purge any stray MP4s inside quarantine_dead_waste/ (waste videos are NEVER retained!)
    for stray in sorted(q_dir.glob("*.mp4")):
        try:
            sz = stray.stat().st_size
            stray.unlink()
            bytes_freed += sz
            pruned_files.append(str(stray))
        except OSError:
            pass

    if _cur_free_gb() < min_free_gb or _cur_temp_bytes() > max_temp_bytes:
        ev_records = [
            c for c in manifest_clips
            if c.get("bucket") == BUCKET_EVIDENCE and not c.get("prunedFromDisk")
        ]
        ev_records.sort(key=lambda c: (str(c.get("curatedAtUtc") or ""), str(c.get("namedFile") or "")))
        for rec in ev_records:
            if _cur_free_gb() >= min_free_gb and _cur_temp_bytes() <= max_temp_bytes:
                break
            rel = str(rec.get("relPath") or "")
            if rel:
                p = dataset_root / rel
                for cand in (p, p.with_suffix(".actions.jsonl"), p.with_suffix(".meta.json")):
                    if cand.exists() and cand.is_file():
                        try:
                            sz = cand.stat().st_size
                            cand.unlink()
                            bytes_freed += sz
                            pruned_files.append(str(cand))
                        except OSError:
                            pass
            rec["prunedFromDisk"] = True
            rec["prunedReason"] = (
                "disk_below_min_free_gb" if free_gb_before < min_free_gb else "evidence_temp_budget_exceeded"
            )

        # Also prune any untracked orphan files in evidence_before_fix/ if still over budget
        for orphan in sorted(e_dir.glob("*.mp4"), key=lambda x: x.stat().st_mtime if x.exists() else 0):
            if _cur_free_gb() >= min_free_gb and _cur_temp_bytes() <= max_temp_bytes:
                break
            try:
                sz = orphan.stat().st_size
                orphan.unlink()
                bytes_freed += sz
                pruned_files.append(str(orphan))
            except OSError:
                pass

    free_gb_after = _cur_free_gb()
    temp_bytes_after = _cur_temp_bytes()
    dataset_bytes_after = dir_size_bytes(dataset_root)

    if free_gb_after < min_free_gb:
        status = "ALERT_BELOW_MIN_FREE_GB"
    elif pruned_files:
        status = "PRUNED_WITHIN_BUDGET"
    else:
        status = "OK"

    return {
        "status": status,
        "diskEmergencyAlert": bool(free_gb_after < min_free_gb),
        "freeGbBefore": round(free_gb_before, 3),
        "freeGbAfter": round(free_gb_after, 3),
        "minFreeGbThreshold": round(min_free_gb, 2),
        "maxTempBudgetGb": round(max_temp_gb, 3),
        "tempAndEvidenceBytesBefore": temp_bytes_before,
        "tempAndEvidenceBytesAfter": temp_bytes_after,
        "sprintDatasetTotalBytes": dataset_bytes_after,
        "prunedCountThisRun": len(pruned_files),
        "bytesFreedThisRun": bytes_freed,
        "prunedFilesThisRun": pruned_files,
    }


# ---------------------------------------------------------------------------
# Clip Discovery & Single-Clip Analysis Worker
# ---------------------------------------------------------------------------


def discover_input_mp4s(
    clip_dirs: Sequence[pathlib.Path],
    clips_native_dir: Optional[pathlib.Path] = None,
    since_iso: Optional[str] = None,
    until_iso: Optional[str] = None,
    label_contains: Optional[str] = None,
    from_epoch_json: Optional[pathlib.Path] = None,
    epoch_num: Optional[int] = None,
) -> List[pathlib.Path]:
    found: List[pathlib.Path] = []
    seen: Set[str] = set()

    def _add(p: pathlib.Path) -> None:
        rp = str(p.resolve())
        if rp not in seen and p.exists() and p.is_file() and p.suffix.lower() == ".mp4":
            seen.add(rp)
            found.append(p.resolve())

    def _collect_from_path(p: pathlib.Path) -> None:
        if not p.exists():
            return
        if p.is_file():
            _add(p)
            return
        for direct_name in ("clip.mp4", "video.mp4"):
            cand = p / direct_name
            if cand.exists() and cand.is_file():
                _add(cand)
                return
        for child in sorted(p.iterdir()):
            if child.is_file() and child.suffix.lower() == ".mp4":
                _add(child)
            elif child.is_dir():
                for sub_name in ("clip.mp4", "video.mp4"):
                    sub = child / sub_name
                    if sub.exists() and sub.is_file():
                        _add(sub)
                        break

    for d in clip_dirs:
        _collect_from_path(d)

    if from_epoch_json and from_epoch_json.exists():
        try:
            doc = json.loads(from_epoch_json.read_text(encoding="utf-8"))
            target_obj = doc
            ep_list = doc if isinstance(doc, list) else (doc.get("epochs") if isinstance(doc, dict) else None)
            if isinstance(ep_list, list) and epoch_num is not None:
                for ep in reversed(ep_list):
                    if isinstance(ep, dict):
                        ep_id = int(safe_float(ep.get("epochId", ep.get("epoch")), -1))
                        if ep_id == epoch_num:
                            target_obj = ep
                            break
            if isinstance(target_obj, dict):
                for key in ("clipPaths", "clipDirs", "recordedClips", "nativeClipDirs", "clips"):
                    vals = target_obj.get(key)
                    if isinstance(vals, list):
                        for item in vals:
                            if isinstance(item, str) and item.strip():
                                _collect_from_path(pathlib.Path(item))
                            elif isinstance(item, dict):
                                for pk in ("clipPath", "folderPath", "mp4Path", "path"):
                                    if isinstance(item.get(pk), str) and item[pk].strip():
                                        _collect_from_path(pathlib.Path(item[pk]))
                                        break
                if since_iso is None:
                    for sk in ("startedAt", "startedAtIso"):
                        if isinstance(target_obj.get(sk), str) and target_obj[sk].strip():
                            since_iso = target_obj[sk]
                            break
                if until_iso is None:
                    for ek in ("endedAt", "endedAtIso", "updatedAt"):
                        if isinstance(target_obj.get(ek), str) and target_obj[ek].strip():
                            until_iso = target_obj[ek]
                            break
        except Exception:
            pass

    if clips_native_dir and clips_native_dir.exists() and (since_iso or until_iso or label_contains):
        def _parse_dt(s: str) -> float:
            dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt.timestamp() if dt.tzinfo is None else dt.astimezone().timestamp()

        t_min = _parse_dt(since_iso) if since_iso else -1e18
        t_max = _parse_dt(until_iso) if until_iso else 1e18
        lbl_low = (label_contains or "").lower()

        for child in sorted(clips_native_dir.iterdir()):
            if not child.is_dir():
                continue
            clip_p = child / "clip.mp4"
            if not clip_p.exists():
                continue
            if lbl_low and lbl_low not in child.name.lower():
                continue
            ts_val: Optional[float] = None
            m = re.match(r"^(\d{8})_(\d{6})_", child.name)
            if m:
                try:
                    ts_val = datetime.datetime.strptime(f"{m.group(1)}_{m.group(2)}", "%Y%m%d_%H%M%S").timestamp()
                except ValueError:
                    ts_val = None
            if ts_val is None:
                ts_val = clip_p.stat().st_mtime
            if t_min <= ts_val <= t_max:
                _add(clip_p)

    return found


def _analyze_single_clip(mp4_path: pathlib.Path, exclude_map: Dict[str, str]) -> Dict[str, Any]:
    fp = compute_content_fingerprint(mp4_path)
    vforensics = probe_and_decode_video_forensics(mp4_path)
    tel_p, meta_p = discover_paired_sidecars(mp4_path)
    behav = analyze_clip_telemetry(mp4_path, vforensics, tel_p, meta_p)
    bucket, meaning, reason, is_zero_hud, hud_reasons, events, ev_onset = classify_sprint_clip(
        mp4_path, vforensics, behav, exclude_map
    )
    stamp = extract_timestamp_stamp(mp4_path, behav.get("metaDoc") or {})
    return {
        "sourceMp4": str(mp4_path.resolve()),
        "sourceDir": str(mp4_path.resolve().parent),
        "contentFingerprint": fp,
        "stamp": stamp,
        "bucket": bucket,
        "meaning": meaning,
        "reason": reason,
        "isZeroHudClean": is_zero_hud,
        "hudViolationReasons": hud_reasons,
        "detectedEvents": events,
        "evidenceOnsetSec": ev_onset,
        "videoForensics": vforensics,
        "timedRows": behav.get("timedRows") or [],
        "metaDoc": behav.get("metaDoc") or {},
        "behavior": {k: v for k, v in behav.items() if k not in ("metaDoc", "timedRows")},
    }


# ---------------------------------------------------------------------------
# Dataset Layout & Manifest Management
# ---------------------------------------------------------------------------


def ensure_dataset_layout(dataset_root: pathlib.Path) -> None:
    for b in ALL_BUCKETS:
        (dataset_root / b).mkdir(parents=True, exist_ok=True)
    (dataset_root / "contact_sheets").mkdir(parents=True, exist_ok=True)
    (dataset_root / "epoch_reports").mkdir(parents=True, exist_ok=True)

    q_marker = dataset_root / BUCKET_QUARANTINE / ".NO_TRAIN_QUARANTINE"
    if not q_marker.exists():
        q_marker.write_text(
            "DO NOT TRAIN ON THIS DIRECTORY.\n"
            "Waste / >10s dead-wall / HUD-violating full raw videos are immediately deleted after honest T_dead extraction.\n",
            encoding="utf-8",
        )
    e_marker = dataset_root / BUCKET_EVIDENCE / ".NO_TRAIN_EVIDENCE"
    if not e_marker.exists():
        e_marker.write_text(
            "DO NOT TRAIN ON THIS DIRECTORY.\n"
            "Compact <=10s 30FPS CFR failure-evidence clips for before/after visual verification & multi-model mask comparison.\n",
            encoding="utf-8",
        )


def load_or_init_manifest(dataset_root: pathlib.Path) -> Dict[str, Any]:
    manifest_path = dataset_root / "sprint_dataset_manifest.json"
    if manifest_path.exists():
        try:
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("epochs"), dict) and isinstance(doc.get("clips"), list):
                return doc
        except Exception:
            pass
    return {
        "schemaVersion": "v4.0-sprint-dataset-manifest-v3-cfr30-gdrive",
        "datasetRoot": str(dataset_root.resolve()),
        "googleDrive": {
            "rootFolderName": "15_12Hr_Sprint_30FPS_V40_Dataset",
            "rootFolderId": DRIVE_SPRINT_ROOT_ID,
            "rootFolderUrl": DRIVE_SPRINT_ROOT_URL,
            "subfolders": dict(DRIVE_FOLDER_IDS),
            "keepLocalLatestEpochs": DEFAULT_KEEP_LOCAL_EPOCHS,
        },
        "namingConvention": "YYYYMMDD_HHMM_epochNN_<meaning>.mp4",
        "retainedVideoStandard": {
            "fps": TARGET_CFR_FPS,
            "rateControl": "cfr",
            "width": TARGET_WIDTH,
            "height": TARGET_HEIGHT,
            "codec": "h264",
            "crf": TARGET_CRF,
            "pixFmt": "yuv420p",
            "zeroHudRequiredForGold": True,
            "frameAlignedActionsJsonl": True,
        },
        "trainingBuckets": list(GOLD_BUCKETS),
        "evidenceBucket": BUCKET_EVIDENCE,
        "excludedQuarantineBucket": BUCKET_QUARANTINE,
        "updatedAtUtc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "diskSafety": {},
        "cumulative": {},
        "epochs": {},
        "clips": [],
    }


def _default_summary_zh(clip: Dict[str, Any]) -> str:
    if clip.get("summaryZh"):
        return str(clip["summaryZh"])
    bucket = str(clip.get("bucket") or "")
    dur = int(round(safe_float(clip.get("retainedDurationSec", clip.get("durationSec")), 0.0)))
    ev_txt = " ".join(str(x) for x in (clip.get("detectedEvents") or [])) + " " + str(clip.get("namedFile") or "")
    ev_low = ev_txt.lower()
    if bucket == BUCKET_SELL:
        return f"完整偷車→導航→噴漆店賣車成功 ({dur}s)"
    if bucket == BUCKET_SURVIVAL:
        if "police" in ev_low:
            return f"警星追捕成功甩警脫困 ({dur}s)"
        if "water" in ev_low or "swim" in ev_low:
            return f"落水游回岸邊脫困 ({dur}s)"
        if "switch_seat" in ev_low:
            return f"乘客座換位駕駛脫困 ({dur}s)"
        return f"障礙/卡牆倒車脫困精華 ({dur}s)"
    if bucket == BUCKET_CORRIDOR:
        if "nearmiss" in ev_low or "brake" in ev_low or "swerve" in ev_low:
            return f"高幀率急煞避障/閃避精華 ({dur}s)"
        if "gps" in ev_low:
            return f"GPS 藍線順暢市區行駛 ({dur}s)"
        return f"高幀率街頭偷車/市區行駛精華 ({dur}s)"
    if bucket == BUCKET_EVIDENCE:
        if "busted" in ev_low or "police" in ev_low:
            return f"警星落網失敗證據 ({dur}s)"
        if "hotwire" in ev_low or "ring" in ev_low:
            return f"(R) 點火環異常證據 ({dur}s)"
        if "hud" in ev_low:
            return f"HUD 汙染隔離證據 ({dur}s)"
        return f"修復前卡死/異常證據 ({dur}s)"
    return f"{clip.get('namedFile', 'clip')} ({dur}s)"


def _refresh_featured_clips(manifest: Dict[str, Any]) -> None:
    clips: List[Dict[str, Any]] = manifest.get("clips") or []
    by_ep: Dict[str, List[Dict[str, Any]]] = {}
    for c in clips:
        abs_p = str(c.get("absPath") or "")
        exists_local = bool(abs_p and pathlib.Path(abs_p).exists())
        c["localPath"] = abs_p if exists_local else ""
        if c.get("bucket") in RETAINED_BUCKETS:
            c["summaryZh"] = _default_summary_zh(c)
            c["kindBadge"] = "🎬 Highlight" if c.get("bucket") in GOLD_BUCKETS else "🔍 Evidence"
            by_ep.setdefault(str(c.get("epochKey") or ""), []).append(c)

    prio = {BUCKET_SELL: 0, BUCKET_SURVIVAL: 1, BUCKET_CORRIDOR: 2, BUCKET_EVIDENCE: 3}
    for ep_key, ep_obj in (manifest.get("epochs") or {}).items():
        if not isinstance(ep_obj, dict):
            continue
        cands = by_ep.get(ep_key, [])
        golds = sorted(
            [c for c in cands if c.get("bucket") in GOLD_BUCKETS],
            key=lambda x: (prio.get(str(x.get("bucket")), 9), -safe_float(x.get("retainedDurationSec"), 0.0)),
        )
        evs = [c for c in cands if c.get("bucket") == BUCKET_EVIDENCE]
        if golds and evs:
            picked = [golds[0], evs[0]]
        elif len(golds) >= 2:
            picked = golds[:2]
        elif golds:
            picked = golds[:1]
        else:
            picked = evs[:2]

        ep_obj["featuredClips"] = [
            {
                "kind": "highlight" if c.get("bucket") in GOLD_BUCKETS else "evidence",
                "badge": "🎬 Highlight" if c.get("bucket") in GOLD_BUCKETS else "🔍 Evidence",
                "summaryZh": str(c.get("summaryZh") or _default_summary_zh(c)),
                "namedFile": str(c.get("namedFile") or ""),
                "bucket": str(c.get("bucket") or ""),
                "durationSec": round(safe_float(c.get("retainedDurationSec", c.get("durationSec")), 0.0), 1),
                "localPath": str(c.get("localPath") or ""),
                "relPath": str(c.get("relPath") or ""),
                "driveFileId": str(c.get("driveFileId") or ""),
                "driveUrl": str(c.get("driveUrl") or ""),
                "contactSheetRelPath": str(c.get("contactSheetRelPath") or ""),
            }
            for c in picked
        ]


def recompute_cumulative_manifest(
    manifest: Dict[str, Any],
    dataset_root: pathlib.Path,
    disk_guard: Dict[str, Any],
) -> Dict[str, Any]:
    _refresh_featured_clips(manifest)
    clips: List[Dict[str, Any]] = manifest.get("clips") or []
    bucket_counts: Dict[str, int] = {b: 0 for b in ALL_BUCKETS}
    bucket_sec: Dict[str, float] = {b: 0.0 for b in ALL_BUCKETS}

    total_clean_sec = 0.0
    total_dead_sec = 0.0
    hud_violations = 0
    zero_hud_clean_cnt = 0
    car_sells = 0
    survival_recoveries = 0
    corridor_nearmiss = 0
    evidence_retained = 0
    raw_bytes_reclaimed_total = 0
    pruned_total = 0
    drive_uploaded_clips = 0
    local_evicted_after_upload = 0

    for c in clips:
        b = str(c.get("bucket") or BUCKET_QUARANTINE)
        dur = safe_float(c.get("retainedDurationSec", c.get("durationSec")), 0.0)
        if b in bucket_counts:
            bucket_counts[b] += 1
            bucket_sec[b] += dur
        if c.get("isZeroHudClean") is True:
            zero_hud_clean_cnt += 1
        else:
            hud_violations += 1
        if b in GOLD_BUCKETS:
            total_clean_sec += dur
        if b == BUCKET_SELL:
            car_sells += 1
        elif b == BUCKET_SURVIVAL:
            survival_recoveries += 1
        elif b == BUCKET_CORRIDOR:
            corridor_nearmiss += 1
        elif b == BUCKET_EVIDENCE:
            evidence_retained += 1
        total_dead_sec += safe_float(c.get("deadWallTotalSecGt10s"), 0.0)
        raw_bytes_reclaimed_total += int(c.get("rawBytesReclaimed") or 0)
        if c.get("prunedFromDisk"):
            pruned_total += 1
        if c.get("driveVerified") is True and c.get("driveFileId"):
            drive_uploaded_clips += 1
        if c.get("localMp4EvictedAfterDriveUpload") is True:
            local_evicted_after_upload += 1

    total_clips = len(clips)
    gold_total = sum(bucket_counts[b] for b in GOLD_BUCKETS)
    gold_hud_violations = sum(
        1 for c in clips if c.get("bucket") in GOLD_BUCKETS and not c.get("isZeroHudClean")
    )

    manifest["updatedAtUtc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest["googleDrive"] = {
        "rootFolderName": "15_12Hr_Sprint_30FPS_V40_Dataset",
        "rootFolderId": DRIVE_SPRINT_ROOT_ID,
        "rootFolderUrl": DRIVE_SPRINT_ROOT_URL,
        "subfolders": dict(DRIVE_FOLDER_IDS),
        "keepLocalLatestEpochs": DEFAULT_KEEP_LOCAL_EPOCHS,
    }
    manifest["diskSafety"] = {
        **disk_guard,
        "rawSourceBytesReclaimedTotal": raw_bytes_reclaimed_total,
        "prunedClipsTotal": pruned_total,
        "localEvictedAfterDriveUploadTotal": local_evicted_after_upload,
    }
    manifest["cumulative"] = {
        "totalEpochsCurated": len(manifest.get("epochs") or {}),
        "totalClipsProcessed": total_clips,
        "totalGoldClips": gold_total,
        "totalEvidenceClips": evidence_retained,
        "totalDiscardedWasteClips": bucket_counts[BUCKET_QUARANTINE],
        "driveUploadedClipsVerified": drive_uploaded_clips,
        "localEvictedAfterDriveUploadTotal": local_evicted_after_upload,
        "totalCleanSeconds": round(total_clean_sec, 3),
        "totalDeadWallSecondsGt10s": round(total_dead_sec, 3),
        "hudViolationCountTotal": hud_violations,
        "goldZeroHudCompliancePct": 100.0 if gold_hud_violations == 0 else 0.0,
        "overallZeroHudPassRatePct": round(100.0 * zero_hud_clean_cnt / total_clips, 2) if total_clips > 0 else 100.0,
        "carSellsCaptured": car_sells,
        "survivalRecoveriesCaptured": survival_recoveries,
        "corridorAndNearMissCaptured": corridor_nearmiss,
        "bucketCounts": bucket_counts,
        "bucketSeconds": {k: round(v, 3) for k, v in bucket_sec.items()},
        "rawSourceMbReclaimedTotal": round(raw_bytes_reclaimed_total / (1024.0 ** 2), 2),
        "diskFreeGb": disk_guard["freeGbAfter"],
    }
    atomic_write_json(dataset_root / "sprint_dataset_manifest.json", manifest)
    return manifest


def curate_epoch(
    epoch_num: int,
    mp4_paths: Sequence[pathlib.Path],
    dataset_root: pathlib.Path = DEFAULT_DATASET_ROOT,
    exclude_json: Optional[pathlib.Path] = DEFAULT_EXCLUDE_JSON,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    max_temp_gb: float = DEFAULT_MAX_TEMP_GB,
    workers: int = 2,
    dry_run: bool = False,
    delete_raw_sources: bool = True,
    delete_any_processed_raw: bool = False,
    upload_to_drive: bool = True,
    keep_local_epochs: int = DEFAULT_KEEP_LOCAL_EPOCHS,
    epoch_chart_png: Optional[pathlib.Path] = None,
    epoch_charts_dir: pathlib.Path = DEFAULT_EPOCH_CHARTS_DIR,
    drive_uploader: Optional[Callable[[pathlib.Path, str], Dict[str, Any]]] = None,
    simulated_free_gb: Optional[float] = None,
    scoreboard_report_out: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    ensure_dataset_layout(dataset_root)
    manifest = load_or_init_manifest(dataset_root)
    exclude_map = load_excluded_clips(exclude_json)
    uploader = drive_uploader or upload_file_to_gdrive_and_verify

    epoch_key = f"epoch_{epoch_num:02d}"
    curated_at_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    analyses: List[Dict[str, Any]] = []
    if mp4_paths:
        max_w = max(1, min(int(workers), len(mp4_paths)))
        if max_w == 1:
            analyses = [_analyze_single_clip(p, exclude_map) for p in mp4_paths]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
                futs = [ex.submit(_analyze_single_clip, p, exclude_map) for p in mp4_paths]
                for fut in futs:
                    analyses.append(fut.result())

    existing_other_clips = [c for c in (manifest.get("clips") or []) if c.get("epochKey") != epoch_key]
    used_names: Set[str] = {str(c.get("namedFile") or "") for c in existing_other_clips if c.get("namedFile")}

    sheet_dir = dataset_root / "contact_sheets" / epoch_key
    new_epoch_records: List[Dict[str, Any]] = []
    evidence_saved_this_epoch = 0

    for item in analyses:
        raw_bucket = item["bucket"]
        src_mp4 = pathlib.Path(item["sourceMp4"])
        vfor = item["videoForensics"]
        behav = item["behavior"]
        timed_rows = item["timedRows"]
        ev_onset = item["evidenceOnsetSec"]

        # Promote eligible failure clips to compact 10s `evidence_before_fix/` (up to cap);
        # pure waste stays in `quarantine_dead_waste` and is deleted immediately (0 MP4 retained!)
        if (
            raw_bucket == BUCKET_QUARANTINE
            and ev_onset is not None
            and not vfor.get("corrupted")
            and evidence_saved_this_epoch < MAX_EVIDENCE_PER_EPOCH
        ):
            final_bucket = BUCKET_EVIDENCE
            evidence_saved_this_epoch += 1
        else:
            final_bucket = raw_bucket

        named_file = build_epoch_named_filename(item["stamp"], epoch_num, item["meaning"], used_names)
        dst_mp4 = dataset_root / final_bucket / named_file
        rel_path: Optional[str] = f"{final_bucket}/{named_file}" if final_bucket in RETAINED_BUCKETS else None
        actions_rel: Optional[str] = None
        sheet_rel: Optional[str] = None

        cfr_probe: Dict[str, Any] = {}
        aligned_rows_written = 0
        raw_deleted = False
        raw_reclaimed = 0
        raw_delete_note = "retained_source"
        drive_file_id = ""
        drive_url = ""
        drive_verified = False
        drive_verified_size = 0
        drive_error: Optional[str] = None
        act_drive_file_id = ""
        act_drive_url = ""
        act_drive_verified = False
        act_dst: Optional[pathlib.Path] = None

        if not dry_run:
            if final_bucket in GOLD_BUCKETS:
                # Transcode full clip to deterministic 30 FPS CFR 1280x720 H.264 crf 20
                cfr_probe = transcode_30fps_cfr_1280x720(src_mp4, dst_mp4)
                act_dst = dst_mp4.with_suffix(".actions.jsonl")
                aligned_rows_written = write_frame_aligned_actions_jsonl(
                    timed_rows=timed_rows,
                    nb_frames=int(cfr_probe.get("nbFrames") or 0),
                    t_offset_sec=0.0,
                    out_jsonl=act_dst,
                    is_zero_hud_clean=bool(item["isZeroHudClean"]),
                    bucket=final_bucket,
                    named_file=named_file,
                )
                actions_rel = f"{final_bucket}/{act_dst.name}"
                sheet_dst = sheet_dir / f"{dst_mp4.stem}_3x2.jpg"
                rendered = render_3x2_contact_sheet(dst_mp4, safe_float(cfr_probe.get("durationSec"), 1.0), sheet_dst)
                if rendered:
                    sheet_rel = f"contact_sheets/{epoch_key}/{rendered.name}"
            elif final_bucket == BUCKET_EVIDENCE:
                # Trim compact <= 10.0s failure-evidence clip at 30 FPS CFR 1280x720 H.264 crf 20
                t_start = max(0.0, safe_float(ev_onset, 0.0))
                src_dur = safe_float(vfor.get("durationSec"), EVIDENCE_CLIP_SEC)
                if src_dur > EVIDENCE_CLIP_SEC and (t_start + EVIDENCE_CLIP_SEC) > src_dur:
                    t_start = max(0.0, src_dur - EVIDENCE_CLIP_SEC)
                clip_len = min(EVIDENCE_CLIP_SEC, src_dur)
                cfr_probe = transcode_30fps_cfr_1280x720(src_mp4, dst_mp4, start_sec=t_start, duration_sec=clip_len)
                act_dst = dst_mp4.with_suffix(".actions.jsonl")
                aligned_rows_written = write_frame_aligned_actions_jsonl(
                    timed_rows=timed_rows,
                    nb_frames=int(cfr_probe.get("nbFrames") or 0),
                    t_offset_sec=t_start,
                    out_jsonl=act_dst,
                    is_zero_hud_clean=bool(item["isZeroHudClean"]),
                    bucket=final_bucket,
                    named_file=named_file,
                )
                actions_rel = f"{final_bucket}/{act_dst.name}"
                sheet_dst = sheet_dir / f"{dst_mp4.stem}_3x2.jpg"
                rendered = render_3x2_contact_sheet(dst_mp4, safe_float(cfr_probe.get("durationSec"), 1.0), sheet_dst)
                if rendered:
                    sheet_rel = f"contact_sheets/{epoch_key}/{rendered.name}"
            else:
                # Pure waste / dead-wall beyond evidence cap: generate tiny 3x2 sheet only, NEVER save MP4!
                if not vfor.get("corrupted"):
                    sheet_dst = sheet_dir / f"{dst_mp4.stem}_3x2.jpg"
                    rendered = render_3x2_contact_sheet(src_mp4, safe_float(vfor.get("durationSec"), 1.0), sheet_dst)
                    if rendered:
                        sheet_rel = f"contact_sheets/{epoch_key}/{rendered.name}"

            # Auto-upload retained 30FPS CFR MP4 + aligned .actions.jsonl to Google Drive & verify ID!
            if upload_to_drive and final_bucket in RETAINED_BUCKETS and final_bucket in DRIVE_FOLDER_IDS:
                folder_id = DRIVE_FOLDER_IDS[final_bucket]
                up_mp4 = uploader(dst_mp4, folder_id)
                if up_mp4.get("ok"):
                    drive_file_id = str(up_mp4.get("fileId") or "")
                    drive_url = str(up_mp4.get("url") or "")
                    drive_verified = bool(drive_file_id)
                    drive_verified_size = int(up_mp4.get("verifiedSizeBytes") or 0)
                else:
                    drive_error = str(up_mp4.get("error") or "upload_failed")
                if act_dst is not None and act_dst.exists():
                    up_act = uploader(act_dst, folder_id)
                    if up_act.get("ok"):
                        act_drive_file_id = str(up_act.get("fileId") or "")
                        act_drive_url = str(up_act.get("url") or "")
                        act_drive_verified = bool(act_drive_file_id)

            # Immediately DELETE raw 60Hz source chunk after transcode & T_dead extraction!
            if delete_raw_sources:
                raw_deleted, raw_reclaimed, raw_delete_note = delete_raw_sprint_source(
                    src_mp4, allow_any_processed=delete_any_processed_raw
                )

        retained_dur = round(
            safe_float(cfr_probe.get("durationSec"), 0.0)
            if final_bucket in RETAINED_BUCKETS and cfr_probe
            else (safe_float(vfor.get("durationSec"), 0.0) if dry_run and final_bucket in GOLD_BUCKETS else 0.0),
            3,
        )

        rec = {
            "epoch": epoch_num,
            "epochKey": epoch_key,
            "curatedAtUtc": curated_at_utc,
            "namedFile": named_file,
            "bucket": final_bucket,
            "trainingEligible": bool(final_bucket in GOLD_BUCKETS and item["isZeroHudClean"]),
            "retainedOnDisk": bool(final_bucket in RETAINED_BUCKETS and not dry_run),
            "relPath": rel_path,
            "absPath": str(dst_mp4.resolve()) if rel_path else None,
            "actionsRelPath": actions_rel,
            "alignedActionRows": aligned_rows_written,
            "driveFileId": drive_file_id,
            "driveUrl": drive_url,
            "driveVerified": drive_verified,
            "driveVerifiedSizeBytes": drive_verified_size,
            "driveUploadError": drive_error,
            "actionsDriveFileId": act_drive_file_id,
            "actionsDriveUrl": act_drive_url,
            "actionsDriveVerified": act_drive_verified,
            "localMp4EvictedAfterDriveUpload": False,
            "sourceMp4": item["sourceMp4"],
            "rawSourceDeleted": raw_deleted,
            "rawBytesReclaimed": raw_reclaimed,
            "rawDeleteStatus": raw_delete_note,
            "contentFingerprint": item["contentFingerprint"],
            "contactSheetRelPath": sheet_rel,
            "contactSheetAbsPath": str((dataset_root / sheet_rel).resolve()) if sheet_rel else None,
            "isZeroHudClean": bool(item["isZeroHudClean"]),
            "hudViolationReasons": item["hudViolationReasons"],
            "reason": item["reason"],
            "detectedEvents": item["detectedEvents"],
            "sourceDurationSec": round(safe_float(vfor.get("durationSec"), 0.0), 3),
            "retainedDurationSec": retained_dur,
            "durationSec": retained_dur if final_bucket in RETAINED_BUCKETS else round(safe_float(vfor.get("durationSec"), 0.0), 3),
            "retainedFileSizeBytes": int(cfr_probe.get("fileSizeBytes") or 0),
            "retainedCfrFps": safe_float(cfr_probe.get("rFps"), 0.0),
            "retainedResolution": (
                f"{cfr_probe.get('width', 0)}x{cfr_probe.get('height', 0)}" if cfr_probe else None
            ),
            "retainedNbFrames": int(cfr_probe.get("nbFrames") or 0),
            "sourceEncodedFps": round(safe_float(vfor.get("encodedFps"), 0.0), 3),
            "effectiveUniqueFps": round(safe_float(vfor.get("effectiveUniqueFps"), 0.0), 3),
            "activeWindowUniqueFpsP50": round(safe_float(vfor.get("activeWindowUniqueFpsP50"), 0.0), 3),
            "activeWindowUniqueFpsPeak": round(safe_float(vfor.get("activeWindowUniqueFpsPeak"), 0.0), 3),
            "isPs5Fidelity30HzIn60HzStream": bool(vfor.get("isPs5Fidelity30HzIn60HzStream")),
            "activeMotionRatio": round(safe_float(vfor.get("activeMotionRatio"), 0.0), 4),
            "deadWallMaxStreakSec": round(safe_float(behav.get("deadWallMaxStreakSec"), 0.0), 3),
            "deadWallTotalSecGt10s": round(safe_float(behav.get("deadWallTotalSecGt10s"), 0.0), 3),
            "hasDeadWallMarathonGt10s": bool(behav.get("hasDeadWallMarathonGt10s")),
            "deadSpans": behav.get("deadSpans") or [],
            "bustedOrWastedRows": int(behav.get("bustedOrWastedRows") or 0),
            "inWaterMaxSec": round(safe_float(behav.get("inWaterMaxSec"), 0.0), 3),
            "prunedFromDisk": bool(final_bucket == BUCKET_QUARANTINE),
        }
        new_epoch_records.append(rec)

    all_clips = existing_other_clips + new_epoch_records
    manifest["clips"] = all_clips

    # Upload finalized Epoch Scoreboard PNG chart to Drive `epoch_charts/` if present
    chart_drive_id = ""
    chart_drive_url = ""
    chart_local_path: Optional[pathlib.Path] = epoch_chart_png
    if chart_local_path is None and epoch_charts_dir.exists():
        cands = sorted(epoch_charts_dir.glob(f"epoch_{epoch_num:02d}_*.png"), key=lambda p: p.stat().st_mtime)
        if cands:
            chart_local_path = cands[-1]
    if not dry_run and upload_to_drive and chart_local_path and chart_local_path.exists():
        up_chart = uploader(chart_local_path, DRIVE_FOLDER_IDS["epoch_charts"])
        if up_chart.get("ok"):
            chart_drive_id = str(up_chart.get("fileId") or "")
            chart_drive_url = str(up_chart.get("url") or "")

    # Rolling 2-epoch local eviction of ALREADY-UPLOADED MP4s + Disk Safety Guard (>=25 GB free)
    if not dry_run:
        rolling_evict = evict_uploaded_local_mp4s_older_than_latest_n(
            dataset_root=dataset_root,
            manifest_clips=all_clips,
            keep_latest_epochs=keep_local_epochs,
        )
        disk_guard = enforce_disk_safety_guard(
            dataset_root=dataset_root,
            manifest_clips=all_clips,
            min_free_gb=min_free_gb,
            max_temp_gb=max_temp_gb,
            simulated_free_gb=simulated_free_gb,
        )
        disk_guard["rollingLocalEviction"] = rolling_evict
    else:
        f_gb = simulated_free_gb if simulated_free_gb is not None else get_disk_free_gb("/")
        disk_guard = {
            "status": "DRY_RUN",
            "diskEmergencyAlert": bool(f_gb < min_free_gb),
            "freeGbBefore": f_gb,
            "freeGbAfter": f_gb,
            "minFreeGbThreshold": min_free_gb,
            "maxTempBudgetGb": max_temp_gb,
            "tempAndEvidenceBytesBefore": 0,
            "tempAndEvidenceBytesAfter": 0,
            "sprintDatasetTotalBytes": dir_size_bytes(dataset_root),
            "prunedCountThisRun": 0,
            "bytesFreedThisRun": 0,
            "prunedFilesThisRun": [],
            "rollingLocalEviction": {"keepLatestEpochs": [], "evictedCountThisRun": 0, "bytesFreedThisRun": 0},
        }

    ep_bucket_counts = {b: sum(1 for r in new_epoch_records if r["bucket"] == b) for b in ALL_BUCKETS}
    ep_clean_sec = round(sum(r["retainedDurationSec"] for r in new_epoch_records if r["bucket"] in GOLD_BUCKETS), 3)
    ep_dead_sec = round(sum(r["deadWallTotalSecGt10s"] for r in new_epoch_records), 3)
    ep_max_dead_streak = round(max((r["deadWallMaxStreakSec"] for r in new_epoch_records), default=0.0), 3)
    ep_hud_violations = sum(1 for r in new_epoch_records if not r["isZeroHudClean"])
    ep_dead_marathon_clips = sum(1 for r in new_epoch_records if r["hasDeadWallMarathonGt10s"])
    active_ufps_vals = [r["activeWindowUniqueFpsP50"] for r in new_epoch_records if r["activeWindowUniqueFpsP50"] > 0]
    ep_median_active_ufps = round(sorted(active_ufps_vals)[len(active_ufps_vals) // 2], 2) if active_ufps_vals else 0.0
    ep_raw_reclaimed = sum(int(r.get("rawBytesReclaimed") or 0) for r in new_epoch_records)

    epoch_summary = {
        "epoch": epoch_num,
        "epochKey": epoch_key,
        "curatedAtUtc": curated_at_utc,
        "clipsProcessed": len(new_epoch_records),
        "goldClips": sum(ep_bucket_counts[b] for b in GOLD_BUCKETS),
        "evidenceClipsRetained": ep_bucket_counts[BUCKET_EVIDENCE],
        "discardedWasteClips": ep_bucket_counts[BUCKET_QUARANTINE],
        "bucketCounts": ep_bucket_counts,
        "cleanSeconds": ep_clean_sec,
        "honestDeadWallSecondsGt10s": ep_dead_sec,
        "maxDeadWallStreakSec": ep_max_dead_streak,
        "deadWallMarathonClipCount": ep_dead_marathon_clips,
        "hudViolationCount": ep_hud_violations,
        "zeroHudVerified100Pct": bool(ep_hud_violations == 0),
        "medianActiveUniqueFps": ep_median_active_ufps,
        "carSellsCaptured": ep_bucket_counts[BUCKET_SELL],
        "survivalRecoveriesCaptured": ep_bucket_counts[BUCKET_SURVIVAL],
        "corridorAndNearMissCaptured": ep_bucket_counts[BUCKET_CORRIDOR],
        "rawSourceMbReclaimedThisEpoch": round(ep_raw_reclaimed / (1024.0 ** 2), 2),
        "driveUploadedClipsThisEpoch": sum(1 for r in new_epoch_records if r.get("driveVerified")),
        "chartDriveFileId": chart_drive_id,
        "chartDriveUrl": chart_drive_url,
        "contactSheets": [r["contactSheetRelPath"] for r in new_epoch_records if r.get("contactSheetRelPath")],
        "diskFreeGb": disk_guard["freeGbAfter"],
        "diskSafetyStatus": disk_guard["status"],
        "clips": new_epoch_records,
    }

    manifest["epochs"][epoch_key] = {k: v for k, v in epoch_summary.items() if k != "clips"}
    if not dry_run:
        recompute_cumulative_manifest(manifest, dataset_root, disk_guard)
        report_path = scoreboard_report_out or (dataset_root / "epoch_reports" / f"{epoch_key}_curation_report.json")
        atomic_write_json(report_path, epoch_summary)

    return {
        "ok": True,
        "epochSummary": epoch_summary,
        "cumulative": manifest.get("cumulative") or {},
        "diskSafety": disk_guard,
        "manifestPath": str((dataset_root / "sprint_dataset_manifest.json").resolve()),
    }


# ---------------------------------------------------------------------------
# Comprehensive Self-Test (30FPS CFR 1280x720 + Actions Alignment + Pruning)
# ---------------------------------------------------------------------------


def _gen_synthetic_mp4(
    dst: pathlib.Path,
    vf_chain: str,
    duration: float = 2.0,
    fps: int = 60,
    with_audio: bool = False,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=320x180:rate={fps}:duration={duration}",
    ]
    if with_audio:
        cmd.extend([
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
        ])
    cmd.extend([
        "-vf",
        vf_chain,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
    ])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"])
    cmd.append(str(dst))
    subprocess.run(cmd, check=True, timeout=30)


def _write_jsonl(path: pathlib.Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="curate_sprint_epoch_selftest_") as tmp:
        root = pathlib.Path(tmp)
        raw_root = root / "clips_native"
        ds_root = root / "v40_sprint_dataset"

        # 1. Gold Sell Run (raw 60Hz source -> transcoded to 30FPS CFR 1280x720 + raw deleted!)
        d_sell = raw_root / "20261225_190112_epoch01_paynspray_sell"
        _gen_synthetic_mp4(d_sell / "clip.mp4", "scroll=horizontal=0.05:vertical=0.02", duration=2.0, fps=60)
        _write_jsonl(
            d_sell / "telemetry.jsonl",
            [
                {
                    "tSec": i * 0.1,
                    "s1State": "in_vehicle" if i < 16 else "on_foot",
                    "motionEma": 2.4 if i < 16 else 0.9,
                    "rawFrameDiff": 8.0,
                    "gpsDetected": i < 14,
                    "fsmTag": "opt_a_toggle_shield" if i < 14 else ("sell_car_menu" if i < 16 else "car_sold"),
                    "carSold": i >= 16,
                    "appliedAction": {"r2": 0.7 if i < 14 else 0.0, "l2": 0.0, "lx": 0.1, "ly": 0.0},
                }
                for i in range(20)
            ],
        )
        (d_sell / "meta.json").write_text(json.dumps({"zeroHud": True, "carSold": True}), encoding="utf-8")

        # 2. Gold Survival Recovery
        d_surv = raw_root / "20261225_190345_epoch01_pillar_and_police_escape"
        _gen_synthetic_mp4(d_surv / "clip.mp4", "scroll=horizontal=0.04:vertical=-0.02", duration=2.0, fps=60)
        _write_jsonl(
            d_surv / "telemetry.jsonl",
            [
                {
                    "tSec": i * 0.1,
                    "s1State": "in_vehicle",
                    "motionEma": 0.2 if i < 4 else 2.2,
                    "rawFrameDiff": 1.0 if i < 4 else 7.5,
                    "wantedLevel": 1 if i < 10 else 0,
                    "fsmTag": "ego_stuck_rev" if i < 4 else ("evade_police_sf" if i < 10 else "corridor_sf_drive"),
                    "appliedAction": {"r2": 0.0 if i < 4 else 0.9, "l2": 0.85 if i < 4 else 0.0, "lx": -0.7, "ly": 0.0},
                }
                for i in range(20)
            ],
        )
        (d_surv / "meta.json").write_text(json.dumps({"zeroHud": True}), encoding="utf-8")

        # 3. Gold Corridor & Near-Miss
        d_corr = raw_root / "20261225_190520_epoch01_gps_nearmiss_brake"
        _gen_synthetic_mp4(d_corr / "clip.mp4", "scroll=horizontal=-0.05:vertical=0.01", duration=2.0, fps=60)
        _write_jsonl(
            d_corr / "telemetry.jsonl",
            [
                {
                    "tSec": i * 0.1,
                    "s1State": "in_vehicle",
                    "motionEma": 2.6,
                    "rawFrameDiff": 9.2,
                    "rawNeuralRiskProb": 0.81 if 8 <= i <= 12 else 0.15,
                    "gpsDetected": True,
                    "fsmTag": "upper_hood_brake" if 8 <= i <= 12 else "corridor_sf_drive",
                    "appliedAction": {
                        "r2": 0.0 if 8 <= i <= 12 else 0.75,
                        "l2": 0.95 if 8 <= i <= 12 else 0.0,
                        "lx": 0.85 if 8 <= i <= 12 else 0.1,
                        "ly": 0.0,
                    },
                }
                for i in range(20)
            ],
        )
        (d_corr / "meta.json").write_text(json.dumps({"zeroHud": True}), encoding="utf-8")

        # 4. Failure Evidence Case A — Visual HUD Burn-In -> compact <=10s evidence_before_fix/ + raw deleted!
        d_hud = raw_root / "20261225_190701_epoch01_sneaky_hud_overlay"
        hud_vf = (
            "scroll=horizontal=0.05:vertical=0.02,"
            "drawbox=x=0:y=0:w=320:h=16:color=black@1.0:t=fill,"
            + ",".join(f"drawbox=x={x}:y=2:w=12:h=12:color=white@1.0:t=fill" for x in range(6, 305, 24))
        )
        _gen_synthetic_mp4(d_hud / "clip.mp4", hud_vf, duration=2.0, fps=30)
        (d_hud / "meta.json").write_text(json.dumps({"zeroHud": True}), encoding="utf-8")

        # 5. Failure Evidence Case B — >10s Dead-Wall Marathon (12.4s wall push) -> compact <=10s evidence + raw deleted!
        d_dead = raw_root / "20261225_190815_epoch01_wall_wedge_marathon"
        _gen_synthetic_mp4(d_dead / "clip.mp4", "scroll=horizontal=0.04:vertical=0.01", duration=12.0, fps=30)
        _write_jsonl(
            d_dead / "telemetry.jsonl",
            [
                {
                    "tSec": i * 0.2,
                    "s1State": "in_vehicle",
                    "motionEma": 0.04,
                    "rawFrameDiff": 0.15,
                    "fsmTag": "corridor_sf_drive",
                    "appliedAction": {"r2": 0.85, "l2": 0.0, "lx": 0.0, "ly": 0.0},
                }
                for i in range(63)
            ],
        )
        (d_dead / "meta.json").write_text(json.dumps({"zeroHud": True}), encoding="utf-8")

        # Mock Drive uploader for offline self-test (verifies ID/URL recording + rolling 2-epoch local eviction!)
        mock_uploads: List[Tuple[str, str, str]] = []
        mock_seq = [0]

        def _mock_uploader(local_p: pathlib.Path, folder_id: str) -> Dict[str, Any]:
            mock_seq[0] += 1
            fid = f"mockDriveId_{mock_seq[0]:04d}_{local_p.stem[:16]}"
            mock_uploads.append((local_p.name, folder_id, fid))
            return {
                "ok": True,
                "fileId": fid,
                "url": f"https://drive.google.com/file/d/{fid}/view",
                "verifiedSizeBytes": local_p.stat().st_size,
                "localSizeBytes": local_p.stat().st_size,
            }

        charts_dir = root / "epoch_charts"
        charts_dir.mkdir(parents=True, exist_ok=True)
        chart1 = charts_dir / "epoch_01_20261225_1910.png"
        chart1.write_bytes(b"\x89PNG\r\n\x1a\nmock-chart-bytes")

        res = curate_epoch(
            epoch_num=1,
            mp4_paths=[d_sell / "clip.mp4", d_surv / "clip.mp4", d_corr / "clip.mp4", d_hud / "clip.mp4", d_dead / "clip.mp4"],
            dataset_root=ds_root,
            exclude_json=None,
            min_free_gb=DEFAULT_MIN_FREE_GB,
            max_temp_gb=DEFAULT_MAX_TEMP_GB,
            workers=2,
            delete_raw_sources=True,
            upload_to_drive=True,
            keep_local_epochs=2,
            epoch_charts_dir=charts_dir,
            drive_uploader=_mock_uploader,
            simulated_free_gb=45.0,
        )
        ep = res["epochSummary"]
        cum = res["cumulative"]

        assert res["ok"] is True
        assert ep["clipsProcessed"] == 5
        assert ep["bucketCounts"][BUCKET_SELL] == 1
        assert ep["bucketCounts"][BUCKET_SURVIVAL] == 1
        assert ep["bucketCounts"][BUCKET_CORRIDOR] == 1
        assert ep["bucketCounts"][BUCKET_EVIDENCE] == 2
        assert ep["hudViolationCount"] == 1
        assert ep["deadWallMarathonClipCount"] == 1
        assert ep["honestDeadWallSecondsGt10s"] >= 12.0
        assert ep["driveUploadedClipsThisEpoch"] == 5
        assert ep["chartDriveFileId"].startswith("mockDriveId_")
        assert cum["goldZeroHudCompliancePct"] == 100.0
        assert cum["carSellsCaptured"] == 1
        assert cum["survivalRecoveriesCaptured"] == 1
        assert cum["driveUploadedClipsVerified"] == 5

        # Verify ALL 5 raw 60Hz sources were IMMEDIATELY deleted to save Mac SSD!
        for raw_dir in (d_sell, d_surv, d_corr, d_hud, d_dead):
            assert not (raw_dir / "clip.mp4").exists(), f"raw source not deleted: {raw_dir}"

        # Verify EVERY retained clip is exact 30.0 FPS CFR, 1280x720, H.264, naming convention,
        # has 1:1 frame-aligned actions.jsonl, verified Drive ID/URL, and evidence clips <= 10.1s!
        name_pat = re.compile(r"^\d{8}_\d{4}_epoch01_[a-z0-9_\-]+\.mp4$")
        for rec in ep["clips"]:
            assert name_pat.match(rec["namedFile"]), f"bad filename: {rec['namedFile']}"
            assert rec["rawSourceDeleted"] is True
            assert rec["driveVerified"] is True and rec["driveFileId"] and rec["driveUrl"]
            assert rec["actionsDriveVerified"] is True and rec["actionsDriveFileId"]
            assert rec["retainedResolution"] == "1280x720", rec
            assert abs(rec["retainedCfrFps"] - 30.0) < 0.05, rec
            assert rec["retainedNbFrames"] == rec["alignedActionRows"] and rec["alignedActionRows"] > 0, rec
            assert rec["contactSheetAbsPath"] and pathlib.Path(rec["contactSheetAbsPath"]).exists()
            if rec["bucket"] == BUCKET_EVIDENCE:
                assert rec["retainedDurationSec"] <= 10.2, f"evidence clip >10s: {rec['retainedDurationSec']}"
                assert rec["trainingEligible"] is False
            else:
                assert rec["trainingEligible"] is True

        # Verify Rolling 2-Epoch Local Eviction: curate Epochs 2 & 3 -> Epoch 1 uploaded MP4s auto-deleted locally!
        for ep_n in (2, 3):
            d_ep = raw_root / f"20261225_19{10 + ep_n * 10:02d}05_epoch{ep_n:02d}_corridor_drive"
            _gen_synthetic_mp4(d_ep / "clip.mp4", "scroll=horizontal=0.05:vertical=0.02", duration=1.5, fps=30)
            _write_jsonl(
                d_ep / "telemetry.jsonl",
                [
                    {
                        "tSec": i * 0.1,
                        "s1State": "in_vehicle",
                        "motionEma": 2.3,
                        "rawFrameDiff": 7.0,
                        "gpsDetected": True,
                        "fsmTag": "corridor_sf_drive",
                        "appliedAction": {"r2": 0.7, "l2": 0.0, "lx": 0.0, "ly": 0.0},
                    }
                    for i in range(15)
                ],
            )
            (d_ep / "meta.json").write_text(json.dumps({"zeroHud": True}), encoding="utf-8")
            curate_epoch(
                epoch_num=ep_n,
                mp4_paths=[d_ep / "clip.mp4"],
                dataset_root=ds_root,
                exclude_json=None,
                workers=1,
                delete_raw_sources=True,
                upload_to_drive=True,
                keep_local_epochs=2,
                epoch_charts_dir=charts_dir,
                drive_uploader=_mock_uploader,
                simulated_free_gb=48.0,
            )

        m_after3 = json.loads((ds_root / "sprint_dataset_manifest.json").read_text(encoding="utf-8"))
        json.dumps(m_after3, allow_nan=False)
        ep1_clips = [c for c in m_after3["clips"] if c["epoch"] == 1]
        ep23_clips = [c for c in m_after3["clips"] if c["epoch"] in (2, 3)]
        assert all(c["localMp4EvictedAfterDriveUpload"] is True for c in ep1_clips), ep1_clips
        assert all(not pathlib.Path(c["absPath"]).exists() for c in ep1_clips), "epoch 1 local mp4 should be evicted!"
        assert all(pathlib.Path(c["absPath"]).exists() for c in ep23_clips), "epoch 2/3 local mp4 should remain!"
        assert all(pathlib.Path(c["contactSheetAbsPath"]).exists() for c in ep1_clips), "3x2 sheets stay local!"

        # Verify Disk Safety Guard prunes any remaining evidence when < 25 GB while NEVER touching GOLD!
        guard_low = enforce_disk_safety_guard(
            dataset_root=ds_root,
            manifest_clips=m_after3["clips"],
            min_free_gb=25.0,
            max_temp_gb=2.5,
            simulated_free_gb=20.0,
        )
        assert len(list((ds_root / BUCKET_CORRIDOR).glob("*.mp4"))) == 2  # Epochs 2 & 3 gold untouched!
        assert len(list((ds_root / BUCKET_EVIDENCE).glob("*.mp4"))) == 0

        # Verify End-to-End Multi-Chunk Seamless Stitcher (<= 5:00 uncut sell-run standard!)
        seg_a = root / "e2e_seg_a.mp4"
        seg_b = root / "e2e_seg_b.mp4"
        _gen_synthetic_mp4(seg_a, "scroll=horizontal=0.05:vertical=0.01", duration=1.5, fps=60)
        _gen_synthetic_mp4(seg_b, "scroll=horizontal=-0.04:vertical=0.02", duration=1.5, fps=60)
        rows_a = [(i * 0.1, {"tSec": i * 0.1, "s1State": "on_foot" if i < 6 else "in_vehicle", "fsmTag": "lockpick_steal", "v3LiveOCRSample": ["出售價值", "註冊費"]}) for i in range(16)]
        rows_b = [(i * 0.1, {"tSec": i * 0.1, "s1State": "in_vehicle" if i < 12 else "on_foot", "fsmTag": "car_sold" if i >= 12 else "final_garage_homing"}) for i in range(16)]
        e2e_mp4 = ds_root / BUCKET_SELL / "20261226_1725_epoch90_selftest_e2e_uncut_sell_run.mp4"
        e2e_act = e2e_mp4.with_suffix(".actions.jsonl")
        st_res = stitch_e2e_chunks_30fps_cfr(
            segments=[
                {"src_mp4": seg_a, "timed_rows": rows_a, "start_sec": 0.2, "duration_sec": 1.0, "chunk_label": "c02"},
                {"src_mp4": seg_b, "timed_rows": rows_b, "start_sec": 0.0, "duration_sec": 1.2, "chunk_label": "c03"},
            ],
            dst_mp4=e2e_mp4,
            out_jsonl=e2e_act,
            is_zero_hud_clean=True,
            bucket=BUCKET_SELL,
            named_file=e2e_mp4.name,
        )
        act_lines = [json.loads(l) for l in e2e_act.read_text(encoding="utf-8").splitlines()]
        assert st_res["nbFrames"] == len(act_lines) and st_res["nbFrames"] >= 60, (st_res, len(act_lines))
        assert act_lines[0]["sourceChunk"] == "c02" and act_lines[-1]["sourceChunk"] == "c03"
        assert act_lines[0]["frameIdx"] == 0 and act_lines[-1]["frameIdx"] == len(act_lines) - 1
        assert act_lines[0].get("v3LiveOCRSample") == ["出售價值", "註冊費"]
        assert st_res["hasAudio"] is False

        # Verify Stage-5.6.5 Stereo AAC Audio Preservation + Mixed Audio/Silent Stitch + obs.audio passthrough!
        aud_a = root / "e2e_audio_a.mp4"
        aud_b = root / "e2e_audio_b.mp4"
        _gen_synthetic_mp4(aud_a, "scroll=horizontal=0.05:vertical=0.01", duration=1.5, fps=60, with_audio=True)
        _gen_synthetic_mp4(aud_b, "scroll=horizontal=-0.04:vertical=0.02", duration=1.5, fps=60, with_audio=True)
        aud_single_out = root / "aud_single_30fps.mp4"
        aud_single_info = transcode_30fps_cfr_1280x720(aud_a, aud_single_out, start_sec=0.1, duration_sec=1.0)
        assert aud_single_info["hasAudio"] is True, aud_single_info
        assert aud_single_info["audioCodec"] == "aac", aud_single_info
        assert aud_single_info["audioSampleRate"] == 48000, aud_single_info
        assert aud_single_info["audioChannels"] == 2, aud_single_info

        sample_audio_obs = {
            "active": True,
            "rmsDb": -14.2,
            "engineRpm": 0.62,
            "tireScreech": 0.88,
            "siren": 0.0,
            "crashImpact": 0.05,
            "scrape": 0.12,
            "horn": 0.0,
            "npcYell": 0.0,
            "topEvent": "tire_screech",
        }
        aud_rows_a = [
            (
                i * 0.1,
                {
                    "tSec": i * 0.1,
                    "s1State": "in_vehicle",
                    "fsmTag": "corridor_sf_drive",
                    "audio": sample_audio_obs,
                    "flowYawRate": -0.18,
                    "flowFoeX": 0.05,
                    "flowDiv": 0.14,
                },
            )
            for i in range(16)
        ]
        aud_rows_b = [
            (
                i * 0.1,
                {
                    "tSec": i * 0.1,
                    "s1State": "in_vehicle",
                    "fsmTag": "evade_police_drive",
                    "obs": {
                        "audio": {**sample_audio_obs, "siren": 0.91, "topEvent": "siren"},
                        "flowYawRate": 0.42,
                        "flowFoeX": -0.09,
                        "flowDiv": 0.27,
                    },
                },
            )
            for i in range(16)
        ]

        # 1) Audio + Audio stitch
        aud_e2e_mp4 = root / "e2e_audio_stitch.mp4"
        aud_e2e_act = root / "e2e_audio_stitch.actions.jsonl"
        aud_st = stitch_e2e_chunks_30fps_cfr(
            segments=[
                {"src_mp4": aud_a, "timed_rows": aud_rows_a, "start_sec": 0.1, "duration_sec": 1.0, "chunk_label": "ac01"},
                {"src_mp4": aud_b, "timed_rows": aud_rows_b, "start_sec": 0.0, "duration_sec": 1.0, "chunk_label": "ac02"},
            ],
            dst_mp4=aud_e2e_mp4,
            out_jsonl=aud_e2e_act,
            is_zero_hud_clean=True,
            bucket=BUCKET_SELL,
            named_file=aud_e2e_mp4.name,
        )
        aud_lines = [json.loads(l) for l in aud_e2e_act.read_text(encoding="utf-8").splitlines()]
        assert aud_st["hasAudio"] is True and aud_st["audioCodec"] == "aac" and aud_st["audioSampleRate"] == 48000, aud_st
        assert aud_st["nbFrames"] == len(aud_lines) and aud_st["nbFrames"] >= 58, (aud_st, len(aud_lines))
        assert aud_lines[0].get("audio", {}).get("topEvent") == "tire_screech", aud_lines[0]
        assert aud_lines[-1].get("audio", {}).get("topEvent") == "siren", aud_lines[-1]
        assert aud_lines[0].get("flowYawRate") == -0.18 and aud_lines[0].get("flowFoeX") == 0.05 and aud_lines[0].get("flowDiv") == 0.14, aud_lines[0]
        assert aud_lines[-1].get("flowYawRate") == 0.42 and aud_lines[-1].get("flowFoeX") == -0.09 and aud_lines[-1].get("flowDiv") == 0.27, aud_lines[-1]

        # 2) Mixed Silent + Audio stitch (cross-upgrade boundary safety!)
        mix_e2e_mp4 = root / "e2e_mixed_audio_stitch.mp4"
        mix_e2e_act = root / "e2e_mixed_audio_stitch.actions.jsonl"
        mix_st = stitch_e2e_chunks_30fps_cfr(
            segments=[
                {"src_mp4": seg_a, "timed_rows": rows_a, "start_sec": 0.0, "duration_sec": 0.8, "chunk_label": "silent_pre"},
                {"src_mp4": aud_b, "timed_rows": aud_rows_b, "start_sec": 0.0, "duration_sec": 0.8, "chunk_label": "audio_post"},
            ],
            dst_mp4=mix_e2e_mp4,
            out_jsonl=mix_e2e_act,
            is_zero_hud_clean=True,
            bucket=BUCKET_SELL,
            named_file=mix_e2e_mp4.name,
        )
        mix_lines = [json.loads(l) for l in mix_e2e_act.read_text(encoding="utf-8").splitlines()]
        assert mix_st["hasAudio"] is True and mix_st["audioCodec"] == "aac", mix_st
        assert mix_st["nbFrames"] == len(mix_lines) and mix_st["nbFrames"] >= 46, (mix_st, len(mix_lines))

    print("CURATE_SPRINT_EPOCH_CFR30_GDRIVE_SELF_TEST_PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="V4.0 0%-HUD Sprint Dataset Curator (30FPS CFR 1280x720 + Aligned Actions + Aggressive Raw Pruning)"
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--clip-dirs", nargs="*", type=pathlib.Path, default=[])
    ap.add_argument("--clips-native-dir", type=pathlib.Path, default=DEFAULT_CLIPS_NATIVE_DIR)
    ap.add_argument("--since-iso", type=str, default=None)
    ap.add_argument("--until-iso", type=str, default=None)
    ap.add_argument("--label-contains", type=str, default=None)
    ap.add_argument("--from-epoch-json", type=pathlib.Path, default=None)
    ap.add_argument("--dataset-root", type=pathlib.Path, default=DEFAULT_DATASET_ROOT)
    ap.add_argument("--exclude-json", type=pathlib.Path, default=DEFAULT_EXCLUDE_JSON)
    ap.add_argument("--scoreboard-report-out", type=pathlib.Path, default=None)
    ap.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    ap.add_argument("--max-temp-gb", type=float, default=DEFAULT_MAX_TEMP_GB)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-raw-sources", action="store_true", help="Disable immediate raw 60Hz deletion")
    ap.add_argument("--delete-any-processed-raw", action="store_true", help="Allow deleting processed raw sources even without epochNN in folder name")
    ap.add_argument("--no-upload-drive", action="store_true", help="Skip Google Drive upload/verification")
    ap.add_argument("--keep-local-epochs", type=int, default=DEFAULT_KEEP_LOCAL_EPOCHS, help="Keep local MP4s for latest N uploaded epochs (default 2)")
    ap.add_argument("--epoch-chart-png", type=pathlib.Path, default=None, help="Explicit epoch chart PNG to upload")
    ap.add_argument("--epoch-charts-dir", type=pathlib.Path, default=DEFAULT_EPOCH_CHARTS_DIR)
    ap.add_argument("--insights", type=str, default=None, help="Pipe-separated Traditional Chinese insight bullets for scoreboard (e.g. '重點1|重點2|重點3')")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.init_only:
        ensure_dataset_layout(args.dataset_root)
        manifest = load_or_init_manifest(args.dataset_root)
        disk_guard = enforce_disk_safety_guard(
            dataset_root=args.dataset_root,
            manifest_clips=manifest.get("clips") or [],
            min_free_gb=args.min_free_gb,
            max_temp_gb=args.max_temp_gb,
        )
        recompute_cumulative_manifest(manifest, args.dataset_root, disk_guard)
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "init_only",
                    "datasetRoot": str(args.dataset_root.resolve()),
                    "manifestPath": str((args.dataset_root / "sprint_dataset_manifest.json").resolve()),
                    "diskSafety": disk_guard,
                    "cumulative": manifest["cumulative"],
                },
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0

    mp4s = discover_input_mp4s(
        clip_dirs=args.clip_dirs,
        clips_native_dir=args.clips_native_dir,
        since_iso=args.since_iso,
        until_iso=args.until_iso,
        label_contains=args.label_contains,
        from_epoch_json=args.from_epoch_json,
        epoch_num=args.epoch,
    )

    res = curate_epoch(
        epoch_num=args.epoch,
        mp4_paths=mp4s,
        dataset_root=args.dataset_root,
        exclude_json=args.exclude_json,
        min_free_gb=args.min_free_gb,
        max_temp_gb=args.max_temp_gb,
        workers=args.workers,
        dry_run=args.dry_run,
        delete_raw_sources=not args.keep_raw_sources,
        delete_any_processed_raw=args.delete_any_processed_raw,
        upload_to_drive=not args.no_upload_drive,
        keep_local_epochs=args.keep_local_epochs,
        epoch_chart_png=args.epoch_chart_png,
        epoch_charts_dir=args.epoch_charts_dir,
        scoreboard_report_out=args.scoreboard_report_out,
    )
    if args.insights and not args.dry_run:
        ins_list = [s.strip() for s in args.insights.split("|") if s.strip()][:3]
        if ins_list:
            m_path = args.dataset_root / "sprint_dataset_manifest.json"
            if m_path.exists():
                m_doc = json.loads(m_path.read_text(encoding="utf-8"))
                ep_key = f"epoch_{args.epoch:02d}"
                if isinstance(m_doc.get("epochs"), dict) and ep_key in m_doc["epochs"]:
                    m_doc["epochs"][ep_key]["insights"] = ins_list
                    atomic_write_json(m_path, m_doc)
            hist_path = args.dataset_root.parent / "epoch_scoreboard_history.json"
            if hist_path.exists():
                h_doc = json.loads(hist_path.read_text(encoding="utf-8"))
                if isinstance(h_doc, list):
                    for h_ep in h_doc:
                        if isinstance(h_ep, dict) and int(h_ep.get("epochId") or 0) == args.epoch:
                            h_ep["insights"] = ins_list
                    atomic_write_json(hist_path, h_doc)
            res["insights"] = ins_list
    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
