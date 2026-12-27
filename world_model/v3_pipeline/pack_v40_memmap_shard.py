#!/usr/bin/env python3
"""
V4.0 Verified Binary Memmap Shard Packer (`pack_v40_memmap_shard.py`):
======================================================================
100% offline verified MP4 + Telemetry/Actions -> Binary V4.0 Memmap Shard Packer.
Strictly additive — zero modifications to V3.0 / V3.1 / V3.2 / V3.3 scripts.

Safety & Curation Invariants (#352 + #391):
  1. Strict Canonical Source Allow-List & 3-Layer Deduplication:
     - Packs ONLY:
         (a) Verified `human_packs/Pack_{A,B,C}*/ep_*` episodes (Priority 0 — packed FIRST!), and
         (b) Canonical non-duplicate `TIER_A_GOLD_60FPS_TRAIN` / `TIER_B_SILVER_30FPS_USABLE` clips
             from `world_model/v3_live_audit/video_value_catalog.json` (Priority 1..2, sorted by `valueScore`).
     - STRICTLY EXCLUDES all `TIER_C_FORENSIC_DEBUG_ONLY`, `TIER_D_REJECT_QUARANTINE`, uncurated raw
       `clips_native/` folders, and raw `clips_native/*_ep_*` scratch sys-id drafts!
     - 3-Layer Deduplication: `(st_dev, st_ino)` inode + fast byte-content BLAKE2b fingerprint
       (catches `shutil.copy2` copies between `clips_native` and `human_packs`!) + catalog `contentFingerprint`.
  2. Hard Disk Cap (`--max-gb 4.0`, default `4.0 GB`) & CPU Throttle (`--workers 2`, default `2`):
     - Enforces a hard byte ceiling (`max_gb * 1e9` bytes including metadata headroom) before every
       episode and frame write, with guaranteed `_tmp_frames_288x512_rgb.u8` `try/finally` cleanup on exit/SIGINT.
     - Caps OpenCV / BLAS / Accelerate / OMP threads to `--workers 2` and sets background `os.nice(10)`
       so offline packing NEVER starves the live PS5 Chiaki / CoreML app.
  3. Enforces All 4 Hard Quality Gates:
     - Gate (1) `0% HUD` (`isZeroHudClean == true`, path/meta/row flags, + visual top-banner HUD check).
     - Gate (2) `> 10.0s` dead-wall marathon excision into disjoint `ep_id`s.
     - Gate (3) Exclude trap blacklist (`training_exclude_clips.json` + `TIER_D_REJECT_QUARANTINE`).
     - Gate (4) Real pixel-diff `drop_frame_mask` for duplicate capture frames & unlabelled pause/map menus
       (while preserving stationary `ego_speed_zero_anchor` curb stops).
  4. Monotonic Timestamp Alignment & Binary Shard Output:
     - Timestamp-strided sequential `cv2.VideoCapture` decode (`<= target_fps`, default `25.0 Hz` matching
       V3/V4 nominal `dt = 0.04s` clock so 40–60Hz containers never bloat duplicate frames), aligned against
       `actions.jsonl` / `telemetry.jsonl` (`monotonicNs` / `tSec` / `ts`) -> `frames_288x512_rgb.u8` + `v40_meta.npz`.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Apply default conservative thread environment caps BEFORE importing numpy/cv2
if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = "2"
if "OPENBLAS_NUM_THREADS" not in os.environ:
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
if "MKL_NUM_THREADS" not in os.environ:
    os.environ["MKL_NUM_THREADS"] = "2"
if "VECLIB_MAXIMUM_THREADS" not in os.environ:
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
if "NUMEXPR_NUM_THREADS" not in os.environ:
    os.environ["NUMEXPR_NUM_THREADS"] = "2"

import cv2
import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v40 import NUM_SKILLS_12, SKILL_NAMES_12, resolve_skill_id_12
from models_v3 import IMG_H, IMG_W, NUM_GAME_STATES

BYTES_PER_FRAME = IMG_H * IMG_W * 3  # 442,368 bytes (~0.442 MB / frame)
META_HEADROOM_BYTES = 32_000_000     # 32 MB reserved for v40_meta.npz + summary JSON

PROJECT_ROOT = pathlib.Path(V3_DIR).resolve().parents[1]
AUDIT_ROOT = PROJECT_ROOT / "world_model" / "v3_live_audit"
DEFAULT_PACKS_ROOT = AUDIT_ROOT / "v33_field_test_20261225" / "human_packs"
DEFAULT_CATALOG_JSON = AUDIT_ROOT / "video_value_catalog.json"
DEFAULT_EXCLUDE_JSON = AUDIT_ROOT / "training_exclude_clips.json"
DEFAULT_OUT_DIR = AUDIT_ROOT / "v40_packed_shards"

ACT16_BTN_MAP: Dict[str, int] = {
    "cross": 6,
    "x": 6,
    "circle": 7,
    "o": 7,
    "square": 8,
    "triangle": 9,
    "r1": 10,
    "l1": 11,
    "dpad_up": 12,
    "up": 12,
    "dpad_down": 13,
    "down": 13,
    "dpad_left": 14,
    "left": 14,
    "dpad_right": 15,
    "right": 15,
}

K6_STAGE_ALLOW: Dict[str, Tuple[Set[str], Set[str]]] = {
    "door_prompt_triangle": (set(), {"triangle"}),
    "qte_lockpick": ({"rx", "ry"}, set()),
    "qte_mash_circle": (set(), {"circle"}),
    "qte_mash_square": (set(), {"square"}),
    "switch_seat": (set(), {"dpad_left", "dpad_right"}),
    "driving": ({"lx", "r2", "l2"}, set()),
    "map_waypoint": (
        set(),
        {"touchpad", "options", "dpad_down", "dpad_up", "dpad_left", "dpad_right", "cross", "circle"},
    ),
    "sell_car_menu": (set(), {"dpad_down", "dpad_up", "cross", "circle"}),
    "on_foot": ({"lx", "ly", "rx"}, {"cross"}),
}

HUD_BAD_PATH_RE = re.compile(r"(?:^|[_\-/])(hud_review|with_hud|hud_overlay|burnin_hud|live_hud)(?:$|[_\-/.])", re.I)
ZERO_HUD_OK_RE = re.compile(r"(?:zero_hud|0pct_hud|0hud|no_hud|clean_0hud)", re.I)
RAW_SYSID_SCRATCH_RE = re.compile(r"clips_native/[^/]*_ep_\d+_", re.I)
FORBIDDEN_TRAIN_DIR_RE = re.compile(r"(?:^|/)(evidence_before_fix|hud_review|contact_sheets|quarantine)(?:/|$)", re.I)


def has_no_train_sentinel(path: pathlib.Path) -> Optional[str]:
    """Return exclusion reason if `path` or any ancestor directory carries `.NO_TRAIN_EVIDENCE` or forbidden bucket name."""
    p_posix = path.as_posix()
    m = FORBIDDEN_TRAIN_DIR_RE.search(p_posix)
    if m:
        return f"forbidden_train_dir:{m.group(1)}"
    cur = path if path.is_dir() else path.parent
    for _ in range(5):
        if (cur / ".NO_TRAIN_EVIDENCE").exists():
            return f"sentinel_NO_TRAIN_EVIDENCE:{cur.name}"
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def apply_cpu_worker_throttle(workers: int = 2, apply_nice: bool = True) -> int:
    """Strictly bound OpenCV / BLAS / Torch thread pools so offline packing never starves live PS5 runtime."""
    w = max(1, min(int(workers), 8))
    for env_k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_k] = str(w)
    try:
        cv2.setNumThreads(w)
    except Exception:
        pass
    try:
        import torch as _th
        _th.set_num_threads(w)
    except Exception:
        pass
    if apply_nice and w <= 2 and hasattr(os, "nice"):
        try:
            cur_nice = os.nice(0)
            if cur_nice < 10:
                os.nice(10 - cur_nice)
        except OSError:
            pass
    return w


def compute_fast_mp4_fingerprint(mp4_path: pathlib.Path) -> str:
    """
    Sub-0.2ms deterministic content fingerprint `(size_bytes, blake2b(head_64KB + mid_64KB + tail_64KB))`
    catching exact `shutil.copy2` file copies across `clips_native/` and `human_packs/`!
    """
    st_size = mp4_path.stat().st_size
    chunk = 65536
    h = hashlib.blake2b(digest_size=12)
    h.update(str(st_size).encode("ascii"))
    with open(mp4_path, "rb") as fp:
        h.update(fp.read(chunk))
        if st_size > chunk * 2:
            fp.seek(st_size // 2)
            h.update(fp.read(chunk))
        if st_size > chunk:
            fp.seek(max(0, st_size - chunk))
            h.update(fp.read(chunk))
    return f"{st_size}_{h.hexdigest()}"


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


def parse_action_to_act16(raw: Any) -> np.ndarray:
    """Convert any PS5AIStudio action dict (normalized float or Int16/UInt8 packet) or 16/19-list into `act16`."""
    vec = np.zeros((16,), dtype=np.float32)
    if isinstance(raw, (list, tuple, np.ndarray)):
        arr = [float(x) if math.isfinite(float(x)) else 0.0 for x in list(raw)]
        if len(arr) == 16:
            vec[:4] = np.clip(arr[:4], -1.0, 1.0)
            vec[4:6] = np.clip(arr[4:6], 0.0, 1.0)
            vec[6:16] = (np.asarray(arr[6:16]) > 0.5).astype(np.float32)
            return vec
        arr = arr + [0.0] * max(0, 19 - len(arr))
        vec[0] = _clamp(arr[0], -1.0, 1.0)
        vec[1] = _clamp(arr[1], -1.0, 1.0)
        vec[2] = _clamp(arr[2], -1.0, 1.0)
        vec[3] = _clamp(arr[3], -1.0, 1.0)
        vec[4] = _clamp(arr[4], 0.0, 1.0)
        vec[5] = _clamp(arr[5], 0.0, 1.0)
        vec[6] = 1.0 if arr[6] > 0.5 else 0.0
        vec[7] = 1.0 if arr[7] > 0.5 else 0.0
        vec[8] = 1.0 if arr[8] > 0.5 else 0.0
        vec[9] = 1.0 if arr[9] > 0.5 else 0.0
        vec[10] = 1.0 if arr[11] > 0.5 else 0.0
        vec[11] = 1.0 if arr[10] > 0.5 else 0.0
        vec[12] = 1.0 if arr[14] > 0.5 else 0.0
        vec[13] = 1.0 if arr[15] > 0.5 else 0.0
        vec[14] = 1.0 if arr[16] > 0.5 else 0.0
        vec[15] = 1.0 if arr[17] > 0.5 else 0.0
        return vec

    if not isinstance(raw, dict):
        return vec

    axes = {k: _f(raw.get(k), 0.0) for k in ("lx", "ly", "rx", "ry", "r2", "l2")}
    is_int_pkt = any(abs(v) > 1.05 for v in axes.values()) or (
        ("activeKeys" in raw or isinstance(raw.get("buttons"), int))
        and all(raw.get(k) is None or isinstance(raw.get(k), int) for k in axes)
    )
    if is_int_pkt:
        vec[0] = _clamp(axes["lx"] / 32767.0, -1.0, 1.0)
        vec[1] = _clamp(axes["ly"] / 32767.0, -1.0, 1.0)
        vec[2] = _clamp(axes["rx"] / 32767.0, -1.0, 1.0)
        vec[3] = _clamp(axes["ry"] / 32767.0, -1.0, 1.0)
        vec[4] = _clamp(axes["r2"] / 255.0, 0.0, 1.0)
        vec[5] = _clamp(axes["l2"] / 255.0, 0.0, 1.0)
    else:
        vec[0] = _clamp(axes["lx"], -1.0, 1.0)
        vec[1] = _clamp(axes["ly"], -1.0, 1.0)
        vec[2] = _clamp(axes["rx"], -1.0, 1.0)
        vec[3] = _clamp(axes["ry"], -1.0, 1.0)
        vec[4] = _clamp(axes["r2"], 0.0, 1.0)
        vec[5] = _clamp(axes["l2"], 0.0, 1.0)

    for key_field in ("buttons", "activeKeys"):
        b_list = raw.get(key_field)
        if isinstance(b_list, list):
            for b in b_list:
                idx = ACT16_BTN_MAP.get(str(b or "").strip().lower())
                if idx is not None:
                    vec[idx] = 1.0
    return vec


def detect_menu_or_map_rgb(rgb: np.ndarray) -> Tuple[bool, bool]:
    """
    Pure single-thread NumPy detector for full-screen GTA pause map or dark menu overlay on `288x512` RGB
    (avoids OpenCV `cvtColor` Apple GCD 10-core thread fan-out!).
    """
    h, w = rgb.shape[:2]
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    # Cool blue-slate pause map band (OpenCV H in [100..138], S in [45..210], V in [35..200])
    sat255 = (delta * 255) // np.maximum(cmax, 1)
    blue_dom = (b == cmax) & (b >= r + 10) & (g >= r - 20)
    map_mask = blue_dom & (cmax >= 35) & (cmax <= 200) & (sat255 >= 45) & (sat255 <= 210)
    map_frac = float(map_mask.mean())
    ll = rgb[int(h * 0.78) : int(h * 0.96), int(w * 0.01) : int(w * 0.21)]
    ll_std = float(ll.std())
    is_map = map_frac > 0.42
    is_menu = ll_std < 14.0 and float(rgb.mean()) < 42.0
    return is_map, is_menu


def decode_clip_rgb288x512_throttled(
    mp4_path: pathlib.Path,
    target_fps: float,
    max_clip_frames: int,
    workers: int = 2,
) -> Tuple[List[Tuple[float, np.ndarray]], bool, Optional[str]]:
    """
    Decode `mp4_path` sequentially to `288x512` RGB at `<= target_fps` strictly throttled to `workers`
    CPU threads via `ffmpeg -threads <w> -filter_threads <w>` (bypassing Apple OpenCV GCD 10-core fan-out!),
    with automatic fallback to `cv2.VideoCapture` if `ffmpeg` is unavailable.
    Returns `(decoded_frames, hit_frame_cap, err_reason)`.
    """
    w = max(1, min(int(workers), 4))
    ffmpeg_bin = shutil.which("ffmpeg")
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return [], False, "cv2_open_failed"
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    if not math.isfinite(vid_fps) or vid_fps <= 1.0 or vid_fps > 240.0:
        vid_fps = 30.0

    use_fps = min(vid_fps, target_fps) if (target_fps > 0 and vid_fps > target_fps * 1.06) else vid_fps

    if ffmpeg_bin:
        vf_chain = (
            f"fps={use_fps:.4f},scale={IMG_W}:{IMG_H}:flags=area"
            if (target_fps > 0 and vid_fps > target_fps * 1.06)
            else f"scale={IMG_W}:{IMG_H}:flags=area"
        )
        cmd = [
            ffmpeg_bin,
            "-threads", str(w),
            "-filter_threads", str(w),
            "-nostdin",
            "-loglevel", "error",
            "-i", str(mp4_path),
            "-vf", vf_chain,
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "pipe:1",
        ]
        decoded: List[Tuple[float, np.ndarray]] = []
        hit_cap = False
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            assert proc.stdout is not None
            idx = 0
            while True:
                buf = proc.stdout.read(BYTES_PER_FRAME)
                if not buf or len(buf) < BYTES_PER_FRAME:
                    break
                rgb = np.frombuffer(buf, dtype=np.uint8).reshape((IMG_H, IMG_W, 3)).copy()
                decoded.append((idx / use_fps, rgb))
                idx += 1
                if len(decoded) >= max_clip_frames:
                    hit_cap = True
                    break
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if decoded:
            return decoded, hit_cap, None

    # Fallback: OpenCV sequential decode
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"threads;{w}"
    cap2 = cv2.VideoCapture(str(mp4_path))
    if not cap2.isOpened():
        return [], False, "cv2_open_failed"
    min_dt = (0.93 / float(target_fps)) if target_fps > 0 else 0.0
    decoded_fb: List[Tuple[float, np.ndarray]] = []
    fi = 0
    last_t = -999.0
    hit_cap_fb = False
    while True:
        ok, bgr = cap2.read()
        if not ok or bgr is None:
            break
        t_vid = fi / vid_fps
        fi += 1
        if (t_vid - last_t) >= min_dt:
            rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            decoded_fb.append((t_vid, rgb))
            last_t = t_vid
            if len(decoded_fb) >= max_clip_frames:
                hit_cap_fb = True
                break
    cap2.release()
    return decoded_fb, hit_cap_fb, None


def detect_visual_hud_burnin(sampled_rgbs: Sequence[np.ndarray]) -> Tuple[bool, str]:
    """Visual 0%-HUD gate fallback for freshly recorded episodes not yet in `video_value_catalog.json`."""
    if len(sampled_rgbs) < 4:
        return False, "clean_short_clip"
    arr = np.stack([f.astype(np.float32) for f in sampled_rgbs], axis=0)
    H, W = arr.shape[1], arr.shape[2]
    scene_std = float(arr[:, int(H * 0.20) : int(H * 0.75), :, :].std(axis=0).mean())
    if scene_std < 3.5:
        return False, "low_scene_temporal_variance"

    top_box = arr[:, 2 : int(H * 0.11), 2 : int(W * 0.55), :]
    top_tstd = float(top_box.std(axis=0).mean())
    mean_top = top_box.mean(axis=0)
    neon_green = ((mean_top[:, :, 1] > 205.0) & (mean_top[:, :, 0] < 75.0) & (mean_top[:, :, 2] < 95.0)).mean()
    dark_bar = (mean_top.mean(axis=-1) < 26.0).mean()
    bright_glyphs = (mean_top.max(axis=-1) > 225.0).mean()
    if neon_green > 0.015 or (dark_bar > 0.55 and bright_glyphs > 0.035 and top_tstd < scene_std * 0.28):
        return True, f"visual_top_hud_banner_detected(neon={neon_green:.3f},bar={dark_bar:.2f})"
    return False, "clean_0pct_hud"


def infer_k6_stage_simple(s1_state: str, tag: str, explicit_stage: str = "") -> str:
    if explicit_stage in K6_STAGE_ALLOW:
        return explicit_stage
    clean = tag[4:].lower() if (tag.startswith("pos:") or tag.startswith("neg:")) else tag.lower()
    if "hotwire" in clean or "mash_circle" in clean:
        return "qte_mash_circle"
    if "lockpick" in clean:
        return "qte_lockpick"
    if "mash_square" in clean or "break_window" in clean:
        return "qte_mash_square"
    if "door_prompt" in clean or "steal_hold_tri" in clean or "steal_wake_cam" in clean:
        return "door_prompt_triangle"
    if "switch_seat" in clean:
        return "switch_seat"
    if "paynspray" in clean or "waypoint" in clean:
        return "map_waypoint"
    if "sell_car" in clean or "sell_menu" in clean:
        return "sell_car_menu"
    if s1_state == "menu":
        return "sell_car_menu"
    if s1_state == "in_vehicle":
        return "driving"
    if s1_state in ("on_foot", "in_water"):
        return "on_foot"
    return "none"


def check_k6_negative_pair(
    act_pos: np.ndarray,
    act_neg: np.ndarray,
    has_raw_neg: bool,
    stage: str,
    masked_inputs: Sequence[str],
    clean_tag: str,
    policy_w: float,
    s1_state: str,
    is_auto_sysid: bool = False,
) -> bool:
    """Return True if `(act_pos, act_neg)` forms a valid K6 / SF safety contrastive preference pair."""
    if not has_raw_neg or policy_w <= 0.05:
        return False
    if stage == "driving" and s1_state == "on_foot" and not is_auto_sysid:
        return False
    l1_diff = float(np.abs(act_pos - act_neg).sum())
    if masked_inputs and l1_diff >= 0.04:
        return True
    spec = K6_STAGE_ALLOW.get(stage)
    if spec is not None:
        allow_axes, allow_btns = spec
        ax_names = ("lx", "ly", "rx", "ry", "r2", "l2")
        for idx, ax in enumerate(ax_names):
            if ax not in allow_axes and abs(float(act_neg[idx])) >= 0.08 and l1_diff >= 0.05:
                return True
        btn_names = (
            "cross", "circle", "square", "triangle", "r1", "l1",
            "dpad_up", "dpad_down", "dpad_left", "dpad_right",
        )
        for idx, bn in enumerate(btn_names):
            if bn not in allow_btns and float(act_neg[6 + idx]) > 0.5 and float(act_pos[6 + idx]) < 0.5:
                return True
    if (
        clean_tag in ("ego_stuck_rev", "bumper_unstuck", "upper_hood_brake", "crash_cut_brake", "opt_a_crash_cut_brake")
        and float(act_neg[4]) >= 0.40
        and float(act_pos[5]) >= 0.40
        and float(act_pos[4]) <= 0.05
    ):
        return True
    return False


def load_exclude_blacklist(exclude_json: pathlib.Path) -> Set[str]:
    if not exclude_json.is_file():
        return set()
    try:
        doc = json.loads(exclude_json.read_text(encoding="utf-8"))
    except Exception:
        return set()
    out: Set[str] = set()
    for item in doc.get("excludedClips") or []:
        if isinstance(item, dict) and item.get("clipId"):
            out.add(str(item["clipId"]).strip())
        elif isinstance(item, str) and item.strip():
            out.add(item.strip())
    return out


def load_video_catalog(catalog_json: pathlib.Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load `video_value_catalog.json` returning `(raw_videos_list, lookup_by_path_or_unique_name)`."""
    GENERIC_MP4_NAMES = {"video.mp4", "clip.mp4", "frames.mp4", "live_hud.mp4", "out.mp4"}
    by_key: Dict[str, Dict[str, Any]] = {}
    videos: List[Dict[str, Any]] = []
    if not catalog_json.is_file():
        return videos, by_key
    try:
        doc = json.loads(catalog_json.read_text(encoding="utf-8"))
    except Exception:
        return videos, by_key
    raw_list = doc.get("videos", []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
    for v in raw_list:
        if not isinstance(v, dict):
            continue
        videos.append(v)
        abs_p = str(v.get("absPath") or "").strip()
        rel_p = str(v.get("relPath") or "").strip()
        if abs_p:
            by_key[abs_p] = v
            try:
                by_key[str(pathlib.Path(abs_p).resolve())] = v
            except OSError:
                pass
            base_n = os.path.basename(abs_p)
            if base_n.lower() not in GENERIC_MP4_NAMES and len(base_n) > 16:
                by_key[base_n] = v
        if rel_p:
            by_key[rel_p] = v
    return videos, by_key


def normalize_row(raw: Dict[str, Any], idx: int, start_ns: Optional[int]) -> Dict[str, Any]:
    """Normalize a row from `actions.jsonl`, `telemetry.jsonl`, `telemetry_window.jsonl`, or `samples[*]`."""
    if isinstance(raw.get("obs"), dict):
        merged = dict(raw["obs"])
        merged.update(raw)
        raw = merged

    t_mono_rel: Optional[float] = None
    if start_ns is not None and raw.get("monotonicNs") is not None and int(raw["monotonicNs"]) > 0:
        t_mono_rel = max(0.0, (int(raw["monotonicNs"]) - start_ns) * 1e-9)

    t_container_rel: Optional[float] = None
    if raw.get("tSec") is not None:
        t_container_rel = max(0.0, _f(raw.get("tSec"), 0.0))
    elif raw.get("timestampSec") is not None:
        t_container_rel = max(0.0, _f(raw.get("timestampSec"), 0.0))
    elif raw.get("t") is not None:
        t_container_rel = max(0.0, _f(raw.get("t"), 0.0))

    t_rel: Optional[float] = t_mono_rel if t_mono_rel is not None else t_container_rel
    frame_index_val: Optional[int] = None
    if raw.get("frameIndex") is not None:
        frame_index_val = int(_f(raw.get("frameIndex"), -1))
    elif raw.get("frameIdx") is not None:
        frame_index_val = int(_f(raw.get("frameIdx"), -1))

    abs_ts = _f(raw.get("ts"), -1.0) if raw.get("ts") is not None else -1.0

    pos_src = (
        raw.get("action")
        if raw.get("action") is not None
        else (
            raw.get("actCont")
            if isinstance(raw.get("actCont"), dict)
            else (
                raw.get("fsmAction")
                if isinstance(raw.get("fsmAction"), dict)
                else (
                    raw.get("lastAct")
                    if isinstance(raw.get("lastAct"), dict)
                    else raw.get("appliedAction")
                )
            )
        )
    )
    act_pos = parse_action_to_act16(pos_src)

    neg_src = (
        raw.get("rawAct")
        if raw.get("rawAct") is not None
        else (
            raw.get("mlAct")
            if raw.get("mlAct") is not None
            else raw.get("aiPredictedAction")
        )
    )
    has_raw_neg = neg_src is not None
    act_neg = parse_action_to_act16(neg_src) if has_raw_neg else np.zeros((16,), dtype=np.float32)

    raw_s1_str = str(raw.get("s1State") or raw.get("s1") or "").strip().lower()
    has_s1_state = bool(raw_s1_str) and raw_s1_str != "unknown"
    s1_state = raw_s1_str if raw_s1_str else "unknown"
    is_human_demo = bool(raw.get("humanTakeover")) or (str(raw.get("jevActivity") or "").strip().lower() == "manual")
    has_motion_obs = ("motionEma" in raw) or ("motion" in raw) or ("rawFrameDiff" in raw)

    fsm_obj = raw.get("minimalFSM") if isinstance(raw.get("minimalFSM"), dict) else {}
    fsm_tag = str(
        raw.get("fsmLastTag")
        or raw.get("fsmTag")
        or raw.get("lastTag")
        or fsm_obj.get("lastTag")
        or ""
    ).strip()
    clean_tag = fsm_tag[4:] if (fsm_tag.startswith("pos:") or fsm_tag.startswith("neg:")) else fsm_tag

    cs_raw = (
        raw.get("fsmCallStack")
        if isinstance(raw.get("fsmCallStack"), list)
        else (
            raw.get("activeCallStack")
            if isinstance(raw.get("activeCallStack"), list)
            else (fsm_obj.get("activeCallStack") if isinstance(fsm_obj.get("activeCallStack"), list) else [])
        )
    )
    call_stack = [str(s).strip() for s in cs_raw if str(s).strip()]

    gf = (
        raw.get("guardFlags")
        if isinstance(raw.get("guardFlags"), dict)
        else (fsm_obj.get("guardFlags") if isinstance(fsm_obj.get("guardFlags"), dict) else {})
    )
    masked_raw = gf.get("lastMaskedInputs") if isinstance(gf.get("lastMaskedInputs"), list) else raw.get("maskedInputs")
    masked_inputs = [str(x).strip() for x in masked_raw if str(x).strip()] if isinstance(masked_raw, list) else []
    explicit_stage = str(gf.get("actionMaskStage") or "").strip()
    stage = infer_k6_stage_simple(s1_state, fsm_tag, explicit_stage)

    is_auto_sysid = bool(raw.get("isAutoSysId", False))
    is_open_loop = bool(raw.get("isOpenLoopExcitation", False))
    if "policyWeight" in raw and raw.get("policyWeight") is not None:
        pw = max(0.0, _f(raw.get("policyWeight"), 1.0))
    else:
        pw = 0.0 if is_open_loop else 1.0
    if is_open_loop:
        pw = 0.0

    nav_steer = _f(raw.get("minimapNavSteer", raw.get("navSteerAux", 0.0)), 0.0)
    gps_det = bool(raw.get("gpsDetected", False) or _f(raw.get("minimapGpsConf"), 0.0) >= 0.25)
    skill_id = resolve_skill_id_12(fsm_tag, call_stack=call_stack, stage=stage)

    explicit_risk05 = (
        _f(raw.get("risk05"), -1.0)
        if ("risk05" in raw and raw.get("risk05") is not None)
        else -1.0
    )

    # V4.0 Multi-Modal Sensor Bridge: obs.audio, Stage-5.6.7b flowYawRate/flowFoeX/flowDiv, lane & route
    audio_obj = raw.get("audio") if isinstance(raw.get("audio"), dict) else {}
    has_audio = bool(audio_obj.get("active", False))
    rms_db_norm = _clamp((_f(audio_obj.get("rmsDb"), -60.0) + 60.0) / 60.0, 0.0, 1.0) if has_audio else 0.0
    audio_crash_impact = _clamp(_f(audio_obj.get("crashImpact"), 0.0), 0.0, 1.0)
    audio_scrape = _clamp(_f(audio_obj.get("scrape"), 0.0), 0.0, 1.0)
    audio_feat8 = np.asarray(
        [
            rms_db_norm,
            _clamp(_f(audio_obj.get("engineRpm"), 0.0), 0.0, 1.0),
            audio_crash_impact,
            audio_scrape,
            _clamp(_f(audio_obj.get("tireScreech"), 0.0), 0.0, 1.0),
            _clamp(_f(audio_obj.get("siren"), 0.0), 0.0, 1.0),
            _clamp(_f(audio_obj.get("horn"), 0.0), 0.0, 1.0),
            _clamp(_f(audio_obj.get("npcYell"), 0.0), 0.0, 1.0),
        ],
        dtype=np.float32,
    ) if has_audio else np.zeros((8,), dtype=np.float32)

    has_flow_yaw = ("flowYawRate" in raw) and (raw.get("flowYawRate") is not None)
    flow_yaw_rate = _clamp(_f(raw.get("flowYawRate"), 0.0), -2.0, 2.0) if has_flow_yaw else 0.0
    flow_foe_x = _clamp(_f(raw.get("flowFoeX"), 0.0), -1.0, 1.0) if raw.get("flowFoeX") is not None else 0.0
    flow_div = _clamp(_f(raw.get("flowDiv"), 0.0), -2.0, 2.0) if raw.get("flowDiv") is not None else 0.0

    lane_obj = raw.get("lane") if isinstance(raw.get("lane"), dict) else {}
    lane_conf = _clamp(_f(lane_obj.get("laneConf"), 0.0), 0.0, 1.0) if lane_obj else 0.0
    night_lift_blend = _clamp(_f(lane_obj.get("nightLiftBlend"), 0.0), 0.0, 1.0) if lane_obj else 0.0

    route_obj = raw.get("route") if isinstance(raw.get("route"), dict) else {}
    route_dest_dist_norm = _clamp(_f(route_obj.get("destDistNorm"), 1.0), 0.0, 1.0) if route_obj else 1.0
    route_dest_in_minimap = 1 if route_obj.get("destInMinimap") else 0

    return {
        "idx": idx,
        "t_rel": t_rel,
        "t_mono_rel": t_mono_rel,
        "t_container_rel": t_container_rel,
        "frame_index": frame_index_val,
        "abs_ts": abs_ts,
        "act_pos": act_pos,
        "act_neg": act_neg,
        "has_raw_neg": has_raw_neg,
        "s1_state": s1_state,
        "has_s1_state": has_s1_state,
        "is_human_demo": is_human_demo,
        "has_motion_obs": has_motion_obs,
        "fsm_tag": fsm_tag,
        "clean_tag": clean_tag,
        "call_stack": call_stack,
        "stage": stage,
        "masked_inputs": masked_inputs,
        "policy_weight": pw,
        "is_auto_sysid": is_auto_sysid,
        "is_open_loop": is_open_loop,
        "ego_zero_anchor": bool(raw.get("egoSpeedZeroAnchor", False)),
        "explicit_risk05": explicit_risk05,
        "motion_ema": _f(raw.get("motionEma", raw.get("motion", 0.0)), 0.0),
        "raw_frame_diff": _f(raw.get("rawFrameDiff", 0.0), 0.0),
        "ego_speed_obs": _f(raw.get("egoSpeed", raw.get("speedProxy", 0.0)), 0.0),
        "risk_obs": _f(raw.get("rawNeuralRiskProb", raw.get("riskProbCal", 0.0)), 0.0),
        "stuck_obs": _f(raw.get("stuckProb", 0.0), 0.0),
        "nav_steer": _clamp(nav_steer, -1.0, 1.0),
        "gps_detected": gps_det,
        "road_cx": _clamp(
            _f(raw.get("roadCenterX", 0.0), 0.0) * 2.0 - 1.0
            if "roadCenterX" in raw and 0.0 <= _f(raw.get("roadCenterX"), 0.5) <= 1.0
            else _f(raw.get("roadCenterX", 0.0), 0.0),
            -1.0,
            1.0,
        ),
        "road_frac": _f(raw.get("roadFrac", 0.0), 0.0),
        "water_frac": _f(raw.get("waterFrac", 0.0), 0.0),
        "qte_raw": raw.get("qteCls", raw.get("s1QTE", 0)),
        "k3_hotwire": bool(gf.get("k3NeedsHotwire", False)),
        "hud_violation": bool(raw.get("hudViolation", False) or raw.get("hasHudOverlay", False)),
        "skill_id_12": skill_id,
        "has_audio": has_audio,
        "audio_feat8": audio_feat8,
        "audio_crash_impact": audio_crash_impact,
        "audio_scrape": audio_scrape,
        "has_flow_yaw": has_flow_yaw,
        "flow_yaw_rate": flow_yaw_rate,
        "flow_foe_x": flow_foe_x,
        "flow_div": flow_div,
        "lane_conf": lane_conf,
        "night_lift_blend": night_lift_blend,
        "route_dest_dist_norm": route_dest_dist_norm,
        "route_dest_in_minimap": route_dest_in_minimap,
    }


def load_companion_telemetry(mp4_path: pathlib.Path, audit_root: pathlib.Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Locate and load companion `<stem>.actions.jsonl`, `actions.jsonl`, `telemetry.jsonl`, or `*_telemetry.json` for `mp4_path`."""
    parent = mp4_path.parent
    meta_doc: Dict[str, Any] = {}
    meta_p = parent / "meta.json"
    if meta_p.is_file():
        try:
            meta_doc = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            meta_doc = {}

    candidates_jsonl: List[pathlib.Path] = []
    # Bridge 3: Check per-clip `<stem>.actions.jsonl` / `<stem>.telemetry.jsonl` FIRST (used by v40_sprint_dataset/gold_*!)
    for per_clip in (
        mp4_path.with_suffix(".actions.jsonl"),
        mp4_path.with_suffix(".telemetry.jsonl"),
    ):
        if per_clip.is_file():
            candidates_jsonl.append(per_clip)
    if not candidates_jsonl:
        for fn in ("actions.jsonl", "telemetry.jsonl"):
            p = parent / fn
            if p.is_file():
                candidates_jsonl.append(p)

    if not candidates_jsonl:
        stem_low = mp4_path.stem.lower()
        all_t = sorted(parent.glob("*telemetry*.jsonl"))
        for p in all_t:
            p_low = p.stem.lower()
            if ("triala" in stem_low and "triala" in p_low) or ("trialb" in stem_low and "trialb" in p_low):
                candidates_jsonl.append(p)
                break
        if not candidates_jsonl and "triala" not in stem_low:
            for p in all_t:
                if "trialb" in p.stem.lower():
                    candidates_jsonl.append(p)
                    break
        if not candidates_jsonl and len(all_t) == 1:
            candidates_jsonl.append(all_t[0])

    raw_rows: List[Dict[str, Any]] = []
    if candidates_jsonl:
        meta_doc["_telemetryFile"] = str(candidates_jsonl[0])
        for line in candidates_jsonl[0].read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    raw_rows.append(obj)
            except Exception:
                continue

    if not raw_rows:
        for jp in sorted(parent.glob("*_telemetry.json")):
            try:
                doc = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            mp4_ref = str(doc.get("mp4Path") or doc.get("nativeClipPath") or "")
            if os.path.basename(mp4_ref) == mp4_path.name or jp.stem.replace("_telemetry", "") in mp4_path.stem:
                meta_doc.update({k: v for k, v in doc.items() if not isinstance(v, list)})
                win_dump = doc.get("windowDump") if isinstance(doc.get("windowDump"), dict) else {}
                win_folder = str(win_dump.get("folderName") or "").strip()
                elapsed = _f(doc.get("elapsedSec"), 0.0)
                win_end_ts = _f(win_dump.get("endTs"), -1.0)
                base_abs_ts = (win_end_ts - elapsed) if (win_end_ts > 0 and elapsed > 0) else -1.0

                win_jsonl = audit_root / "debug_windows" / win_folder / "telemetry_window.jsonl" if win_folder else None
                win_rows: List[Dict[str, Any]] = []
                if win_jsonl is not None and win_jsonl.is_file():
                    for line in win_jsonl.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            try:
                                o = json.loads(line)
                                if isinstance(o, dict):
                                    win_rows.append(o)
                            except Exception:
                                pass
                if win_rows and base_abs_ts > 0:
                    first_win_t = max(0.0, _f(win_rows[0].get("ts"), base_abs_ts) - base_abs_ts)
                    for s_row in doc.get("samples") or []:
                        if isinstance(s_row, dict) and _f(s_row.get("t"), 0.0) < first_win_t - 0.05:
                            raw_rows.append(s_row)
                    for w_row in win_rows:
                        wc = dict(w_row)
                        wc["tSec"] = max(0.0, _f(w_row.get("ts"), base_abs_ts) - base_abs_ts)
                        raw_rows.append(wc)
                else:
                    for s_row in doc.get("samples") or []:
                        if isinstance(s_row, dict):
                            raw_rows.append(s_row)
                break

    if not raw_rows:
        return [], meta_doc

    start_ns: Optional[int] = None
    for r in raw_rows:
        if r.get("monotonicNs") is not None and int(r["monotonicNs"]) > 0:
            start_ns = int(r["monotonicNs"])
            break

    norm = [normalize_row(r, idx, start_ns) for idx, r in enumerate(raw_rows)]
    # Seed human demo s1_state cleanly from meta.json["category"] when s1State is absent
    meta_cat = str(meta_doc.get("category") or "").strip().lower()
    if meta_cat in ("in_vehicle", "on_foot", "in_water", "menu", "map"):
        for r in norm:
            if not r["has_s1_state"]:
                r["s1_state"] = meta_cat
                r["has_s1_state"] = True

    if any(r["t_rel"] is None for r in norm):
        valid_abs = [r["abs_ts"] for r in norm if r["abs_ts"] > 0]
        base_abs = min(valid_abs) if valid_abs else 0.0
        for idx, r in enumerate(norm):
            if r["t_rel"] is None:
                if r["abs_ts"] > 0 and base_abs > 0:
                    r["t_rel"] = max(0.0, r["abs_ts"] - base_abs)
                else:
                    r["t_rel"] = idx * 0.05

    norm.sort(key=lambda r: (float(r["t_rel"]), r["idx"]))
    prev_t = -1.0
    for r in norm:
        t = float(r["t_rel"])
        if prev_t >= 0.0 and t < prev_t:
            t = prev_t
        r["t_rel"] = t
        if r.get("t_container_rel") is None:
            r["t_container_rel"] = t
        prev_t = t

    return norm, meta_doc


def resolve_video_timebase_alignment(
    mp4_path: pathlib.Path,
    rows: List[Dict[str, Any]],
    target_fps: float,
) -> Dict[str, Any]:
    """
    Bridge 1: Detect & cure container-FPS vs wall-clock `monotonicNs` drift (e.g. Human Masterclass
    `frames.mp4` encoded at 50fps container = 89.92s while `monotonicNs` & AAC audio span 158.84s = 1.77x!).
    Returns `{vid_fps, nb_frames, vid_dur, real_dur, timebase_ratio, decode_fps, use_container_align, bridged}`.
    """
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return {
            "vid_fps": 30.0,
            "nb_frames": 0,
            "vid_dur": 0.0,
            "real_dur": 0.0,
            "timebase_ratio": 1.0,
            "decode_fps": float(target_fps),
            "use_container_align": False,
            "bridged": False,
        }
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    nb_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not math.isfinite(vid_fps) or vid_fps <= 1.0 or vid_fps > 240.0:
        vid_fps = 30.0
    vid_dur = (nb_frames / vid_fps) if nb_frames > 0 else 0.0

    mono_vals = [float(r["t_mono_rel"]) for r in rows if r.get("t_mono_rel") is not None]
    cont_vals = [float(r["t_container_rel"]) for r in rows if r.get("t_container_rel") is not None]
    mono_span = (max(mono_vals) - min(mono_vals)) if len(mono_vals) >= 2 else 0.0
    cont_span = (max(cont_vals) - min(cont_vals)) if len(cont_vals) >= 2 else 0.0
    has_1to1_frame_idx = (
        nb_frames >= 10
        and abs(len(rows) - nb_frames) <= max(2, int(0.01 * nb_frames))
        and rows[0].get("frame_index") is not None
    )

    # Detect container-vs-monotonic timebase divergence (> 10%) where container PTS matches video duration
    divergent_timebase = (
        vid_dur >= 1.0
        and mono_span >= 1.0
        and abs(mono_span - vid_dur) / max(vid_dur, 1.0) > 0.10
        and (
            has_1to1_frame_idx
            or (cont_span >= 1.0 and abs(cont_span - vid_dur) / max(vid_dur, 1.0) <= 0.12)
        )
    )

    if divergent_timebase:
        timebase_ratio = vid_dur / mono_span  # e.g. 89.92 / 158.84 = 0.566
        # Decode container at `target_fps / timebase_ratio` so real-world output rate equals exact `target_fps`!
        decode_fps = min(vid_fps, float(target_fps) / max(timebase_ratio, 0.1)) if target_fps > 0 else vid_fps
        return {
            "vid_fps": vid_fps,
            "nb_frames": nb_frames,
            "vid_dur": round(vid_dur, 3),
            "real_dur": round(mono_span, 3),
            "timebase_ratio": round(timebase_ratio, 4),
            "decode_fps": float(decode_fps),
            "use_container_align": True,
            "bridged": True,
        }

    return {
        "vid_fps": vid_fps,
        "nb_frames": nb_frames,
        "vid_dur": round(vid_dur, 3),
        "real_dur": round(vid_dur if vid_dur > 0 else (mono_span or cont_span), 3),
        "timebase_ratio": 1.0,
        "decode_fps": float(target_fps),
        "use_container_align": False,
        "bridged": False,
    }


def compute_row_labels(rows: List[Dict[str, Any]]) -> None:
    """Annotate telemetry rows in-place with closed-loop V4.0 supervision & >10s dead-wall flags."""
    n = len(rows)
    if n == 0:
        return

    for r in rows:
        r["stage_done_verified"] = 0.0
        r["has_stage_done_lbl"] = 0
        r["ego_zero_anchor_lbl"] = 1 if r["ego_zero_anchor"] else 0
        exp_r = float(r.get("explicit_risk05", -1.0))
        r["risk_hard"] = 1 if (exp_r >= 0.5 or float(r.get("audio_crash_impact", 0.0)) >= 0.55) else 0
        r["risk_soft"] = max(
            _clamp(r["risk_obs"], 0.0, 0.35),
            _clamp(exp_r, 0.0, 1.0) if exp_r > 0.0 else 0.0,
            _clamp(float(r.get("audio_crash_impact", 0.0)), 0.0, 1.0),
        )
        r["has_risk"] = 1
        r["dead_wall_quarantine"] = False

    # 1. Hard Gate (2): >10.0s Dead-Wall Marathon detection (ONLY when telemetry actually carries motionEma/rawFrameDiff;
    #    human recordings lacking telemetry motion fields are checked via real decoded RGB pixel_mad in pack_v40_shards!)
    dw_start: Optional[int] = None
    for i, r in enumerate(rows):
        a = r["act_pos"]
        active_push = float(a[4]) >= 0.25 or abs(float(a[1])) >= 0.35
        zero_prog = bool(r.get("has_motion_obs", True)) and (r["motion_ema"] < 0.35 and r["raw_frame_diff"] < 1.2)
        if active_push and zero_prog:
            if dw_start is None:
                dw_start = i
        else:
            if dw_start is not None:
                if float(rows[i - 1]["t_rel"]) - float(rows[dw_start]["t_rel"]) > 10.0:
                    for k in range(dw_start, i):
                        rows[k]["dead_wall_quarantine"] = True
                dw_start = None
    if dw_start is not None:
        if float(rows[-1]["t_rel"]) - float(rows[dw_start]["t_rel"]) > 10.0:
            for k in range(dw_start, n):
                rows[k]["dead_wall_quarantine"] = True

    # 2. Stationary `in_vehicle` Zero-Speed Anchors (`>= 0.4s` stationary span or explicit `egoSpeedZeroAnchor`)
    st_start: Optional[int] = None
    for i, r in enumerate(rows):
        a = r["act_pos"]
        in_veh_ctx = r["s1_state"] == "in_vehicle" or (r["is_auto_sysid"] and r["stage"] == "driving")
        is_stat_veh = (
            in_veh_ctx
            and r["motion_ema"] < 0.25
            and r["raw_frame_diff"] < 2.0
            and (
                r["ego_zero_anchor"]
                or (float(a[4]) <= 0.02 and float(a[5]) <= 0.05)
                or r["k3_hotwire"]
                or r["skill_id_12"] in (5, 6)
            )
        )
        if is_stat_veh:
            if st_start is None:
                st_start = i
        else:
            if st_start is not None:
                if float(rows[i - 1]["t_rel"]) - float(rows[st_start]["t_rel"]) >= 0.38 or any(
                    rows[k]["ego_zero_anchor"] for k in range(st_start, i)
                ):
                    for k in range(st_start, i):
                        rows[k]["ego_zero_anchor_lbl"] = 1
                st_start = None
    if st_start is not None:
        if float(rows[-1]["t_rel"]) - float(rows[st_start]["t_rel"]) >= 0.38 or any(
            rows[k]["ego_zero_anchor"] for k in range(st_start, n)
        ):
            for k in range(st_start, n):
                rows[k]["ego_zero_anchor_lbl"] = 1

    # 3. Pre-Crash / Near-Miss 10s Risk Ramp (including explicit Pack_A `risk05 >= 0.5` rising edges!)
    event_times: List[float] = []
    last_ev_t = -999.0
    prev_exp_r = False
    for r in rows:
        if r["dead_wall_quarantine"]:
            prev_exp_r = False
            continue
        cur_exp_r = float(r.get("explicit_risk05", -1.0)) >= 0.5
        exp_rising = cur_exp_r and not prev_exp_r
        prev_exp_r = cur_exp_r
        is_ev = (
            exp_rising
            or r["raw_frame_diff"] > 35.0
            or float(r.get("audio_crash_impact", 0.0)) >= 0.55
            or r["clean_tag"] in ("upper_hood_brake", "crash_cut_brake", "opt_a_crash_cut_brake", "ego_stuck_rev")
            or r["risk_obs"] >= 0.72
        )
        t_cur = float(r["t_rel"])
        if is_ev and (t_cur - last_ev_t) >= 3.0:
            event_times.append(t_cur)
            last_ev_t = t_cur

    for t_ev in event_times:
        for r in rows:
            dt = t_ev - float(r["t_rel"])
            if -0.25 <= dt <= 10.0:
                ttf = max(0.0, dt)
                soft = math.exp(-ttf / 2.5)
                r["risk_soft"] = max(float(r["risk_soft"]), soft)
                if ttf <= 1.5:
                    r["risk_hard"] = 1

    # 4. Closed-Loop Verified Micro-Skill `stage_done_verified` (`0.5s` pre-return window)
    MICRO_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9}
    i = 0
    while i < n:
        sk = rows[i]["skill_id_12"]
        if sk not in MICRO_IDS or rows[i]["dead_wall_quarantine"]:
            i += 1
            continue
        j = i
        while j + 1 < n and rows[j + 1]["skill_id_12"] == sk and not rows[j + 1]["dead_wall_quarantine"]:
            j += 1
        returned = (j + 1) < n and rows[j + 1]["skill_id_12"] != sk
        verified = returned
        if returned and sk == 2:
            look = rows[j + 1 : min(n, j + 5)]
            in_v = sum(1 for rx in look if rx["s1_state"] == "in_vehicle")
            next_sk = rows[j + 1]["skill_id_12"]
            if next_sk not in (3, 5, 6) and in_v < 2:
                verified = False
        elif returned and sk == 7:
            look = rows[j + 1 : min(n, j + 25)]
            in_v_rows = [rx for rx in look if rx["s1_state"] == "in_vehicle"]
            if len(in_v_rows) >= 4 and (float(in_v_rows[-1]["t_rel"]) - float(in_v_rows[0]["t_rel"])) >= 1.2:
                if not any(rx["gps_detected"] for rx in look):
                    verified = False

        t_ret = float(rows[j]["t_rel"])
        for k in range(i, j + 1):
            rows[k]["has_stage_done_lbl"] = 1
            if verified and (t_ret - float(rows[k]["t_rel"]) <= 0.50 + 1e-6 or k == j):
                rows[k]["stage_done_verified"] = 1.0
        i = j + 1


def discover_candidate_episodes(
    packs_root: pathlib.Path,
    catalog_videos: Sequence[Dict[str, Any]],
    catalog_map: Dict[str, Dict[str, Any]],
    exclude_ids: Set[str],
    extra_clip_dirs: Sequence[pathlib.Path] = (),
    include_audit_catalog: bool = True,
    include_raw_sysid_scratch: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Strictly deduplicated canonical discovery (#391):
      - Priority 0: Verified `human_packs/Pack_*/ep_*` (1 canonical `.mp4` per `ep_*` folder) + `--extra-clip-dir`.
      - Priority 1: Canonical non-duplicate `TIER_A_GOLD_60FPS_TRAIN` from `video_value_catalog.json`.
      - Priority 2: Canonical non-duplicate `TIER_B_SILVER_30FPS_USABLE` from `video_value_catalog.json`
                    (sorted by `valueScore` descending; excludes unpromoted `clips_native/*_ep_*` scratch drafts!).
      - NEVER scans uncurated `clips_native/`, `TIER_C`, or `TIER_D`!
    """
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    seen_inodes: Set[Tuple[int, int]] = set()
    seen_byte_fps: Set[str] = set()
    seen_cat_fps: Set[str] = set()

    # Tuple: (priority, neg_value_score, mp4_path, kind, cat_entry_opt)
    staged: List[Tuple[int, float, pathlib.Path, str, Optional[Dict[str, Any]]]] = []

    # 1. Verified `human_packs/Pack_*/ep_*` (Priority 0 — ALWAYS packed first!)
    if packs_root.is_dir():
        for ep_dir in sorted(packs_root.glob("Pack_*/ep_*")):
            if not ep_dir.is_dir():
                continue
            vid = ep_dir / "video.mp4"
            if vid.is_file():
                staged.append((0, -100.0, vid, f"human_pack:{ep_dir.parent.name}", None))
            else:
                mp4s = sorted(ep_dir.glob("*.mp4"))
                if mp4s:
                    staged.append((0, -100.0, mp4s[0], f"human_pack:{ep_dir.parent.name}", None))

    # 2. Explicit extra clip directories / files (Priority 0 — supports `video.mp4`, `frames.mp4`, & `v40_sprint_dataset/gold_*`
    #    while strictly blocking `.NO_TRAIN_EVIDENCE`, `evidence_before_fix/`, `hud_review/`, & `contact_sheets/`!)
    for ed in extra_clip_dirs:
        if ed.is_file() and ed.suffix.lower() == ".mp4":
            no_train_r = has_no_train_sentinel(ed)
            if no_train_r:
                rejected.append({"mp4": str(ed), "kind": "extra_mp4", "gate": "gate3_no_train_evidence_excluded", "reason": no_train_r})
            else:
                staged.append((0, -95.0, ed, "extra_mp4", None))
        elif ed.is_dir():
            no_train_ed = has_no_train_sentinel(ed)
            if no_train_ed:
                rejected.append({"mp4": str(ed), "kind": "extra_dir", "gate": "gate3_no_train_evidence_excluded", "reason": no_train_ed})
                continue
            vid = ed / "video.mp4"
            frm = ed / "frames.mp4"
            if vid.is_file():
                staged.append((0, -95.0, vid, "extra_ep_dir", None))
            elif frm.is_file():
                staged.append((0, -95.0, frm, "extra_human_dir", None))
            else:
                for p in sorted(ed.rglob("*.mp4")):
                    no_train_p = has_no_train_sentinel(p)
                    if no_train_p:
                        rejected.append({"mp4": str(p), "kind": "extra_dir", "gate": "gate3_no_train_evidence_excluded", "reason": no_train_p})
                        continue
                    staged.append((0, -95.0, p, "extra_dir", None))

    # 3. Canonical non-duplicate `TIER_A` and `TIER_B` ONLY from `video_value_catalog.json`
    if include_audit_catalog:
        for v in catalog_videos:
            if not isinstance(v, dict):
                continue
            abs_p = str(v.get("absPath") or "").strip()
            rel_p = str(v.get("relPath") or "").strip()
            if not abs_p:
                continue
            p = pathlib.Path(abs_p)
            if not p.is_file():
                continue

            tier = str(v.get("tier") or "")
            # Exclude duplicate hardlinks/copies right away
            if v.get("isExactDuplicateCopy") is True:
                continue
            canon_p = str(v.get("canonicalPath") or "").strip()
            if canon_p and os.path.abspath(canon_p) != os.path.abspath(abs_p):
                continue

            # Strictly exclude `TIER_C` & `TIER_D` (record `TIER_D` in gate audit if quarantined)
            if tier == "TIER_D_REJECT_QUARANTINE" or v.get("isQuarantinedExcludeClip") is True:
                rejected.append({
                    "mp4": abs_p,
                    "kind": f"catalog:{tier}",
                    "gate": "gate3_catalog_quarantine",
                    "reason": str(v.get("quarantineReason") or v.get("tierReason") or "TIER_D"),
                })
                continue
            if tier not in ("TIER_A_GOLD_60FPS_TRAIN", "TIER_B_SILVER_30FPS_USABLE"):
                continue

            # Exclude raw unpromoted `clips_native/*_ep_NN_*` sysid scratch buffers so only visually verified
            # `human_packs/Pack_{A,B,C}*/ep_*` episodes enter V4.0 training!
            if not include_raw_sysid_scratch and RAW_SYSID_SCRATCH_RE.search(rel_p or abs_p):
                rejected.append({
                    "mp4": abs_p,
                    "kind": f"catalog:{tier}",
                    "gate": "raw_sysid_scratch_excluded",
                    "reason": "unpromoted_clips_native_ep_draft_use_human_packs_only",
                })
                continue

            prio = 1 if tier == "TIER_A_GOLD_60FPS_TRAIN" else 2
            v_score = _f(v.get("valueScore"), 50.0)
            staged.append((prio, -v_score, p, f"catalog:{tier}", v))

    staged.sort(key=lambda item: (item[0], item[1], str(item[2])))

    for prio, neg_vs, mp4_p, kind, cat_opt in staged:
        if not mp4_p.is_file():
            continue
        p_str = str(mp4_p)
        try:
            st = mp4_p.stat()
            inode_key = (int(st.st_dev), int(st.st_ino))
        except OSError:
            continue
        if inode_key in seen_inodes:
            continue

        cat_entry = (
            cat_opt
            or catalog_map.get(p_str)
            or catalog_map.get(str(mp4_p.resolve()))
            or catalog_map.get(mp4_p.name)
        )
        cat_fp = str(cat_entry.get("contentFingerprint") or "") if isinstance(cat_entry, dict) else ""
        if cat_fp and cat_fp in seen_cat_fps:
            seen_inodes.add(inode_key)
            continue

        try:
            byte_fp = compute_fast_mp4_fingerprint(mp4_p)
        except OSError:
            continue
        if byte_fp in seen_byte_fps:
            seen_inodes.add(inode_key)
            continue

        # Hard Gate (3): Exclude trap blacklist (`training_exclude_clips.json` + `.NO_TRAIN_EVIDENCE` + `TIER_D`)
        no_train_hit = has_no_train_sentinel(mp4_p)
        if no_train_hit is not None:
            rejected.append({"mp4": p_str, "kind": kind, "gate": "gate3_no_train_evidence_excluded", "reason": no_train_hit})
            seen_inodes.add(inode_key)
            seen_byte_fps.add(byte_fp)
            continue
        hit_excl = next((eid for eid in exclude_ids if eid and eid in p_str), None)
        if hit_excl is not None:
            rejected.append({"mp4": p_str, "kind": kind, "gate": "gate3_exclude_blacklist", "reason": hit_excl})
            seen_inodes.add(inode_key)
            seen_byte_fps.add(byte_fp)
            continue
        if isinstance(cat_entry, dict) and (
            cat_entry.get("isQuarantinedExcludeClip") is True
            or str(cat_entry.get("tier") or "") == "TIER_D_REJECT_QUARANTINE"
        ):
            rejected.append({
                "mp4": p_str,
                "kind": kind,
                "gate": "gate3_catalog_quarantine",
                "reason": str(cat_entry.get("quarantineReason") or cat_entry.get("tierReason") or "TIER_D"),
            })
            seen_inodes.add(inode_key)
            seen_byte_fps.add(byte_fp)
            continue

        # Hard Gate (1a): Path & Catalog `0% HUD` check
        if not ZERO_HUD_OK_RE.search(p_str) and HUD_BAD_PATH_RE.search(p_str):
            rejected.append({"mp4": p_str, "kind": kind, "gate": "gate1_zero_hud", "reason": "hud_burnin_path_match"})
            seen_inodes.add(inode_key)
            seen_byte_fps.add(byte_fp)
            continue
        if isinstance(cat_entry, dict) and cat_entry.get("isZeroHudClean") is False:
            rejected.append({
                "mp4": p_str,
                "kind": kind,
                "gate": "gate1_zero_hud",
                "reason": f"catalog_isZeroHudClean_false:{cat_entry.get('hudViolationReasons')}",
            })
            seen_inodes.add(inode_key)
            seen_byte_fps.add(byte_fp)
            continue

        seen_inodes.add(inode_key)
        seen_byte_fps.add(byte_fp)
        if cat_fp:
            seen_cat_fps.add(cat_fp)
        accepted.append({
            "mp4": mp4_p,
            "kind": kind,
            "priority": prio,
            "value_score": round(-neg_vs, 2),
            "byte_fingerprint": byte_fp,
            "catalog": cat_entry,
        })

    return accepted, rejected


def project_shard_budget(
    packs_root: pathlib.Path = DEFAULT_PACKS_ROOT,
    audit_root: pathlib.Path = AUDIT_ROOT,
    catalog_json: pathlib.Path = DEFAULT_CATALOG_JSON,
    exclude_json: pathlib.Path = DEFAULT_EXCLUDE_JSON,
    extra_clip_dirs: Sequence[pathlib.Path] = (),
    include_audit_catalog: bool = True,
    target_fps: float = 25.0,
    max_gb: float = 4.0,
    workers: int = 2,
) -> Dict[str, Any]:
    """
    Fast (`< 1s`, zero `.u8` disk writes!) dry-run estimator computing exact projected episode counts,
    resampled frame counts (`<= target_fps`), and disk footprint under `--max-gb`.
    """
    apply_cpu_worker_throttle(workers=workers, apply_nice=False)
    exclude_ids = load_exclude_blacklist(exclude_json)
    catalog_videos, catalog_map = load_video_catalog(catalog_json)
    candidates, rejected = discover_candidate_episodes(
        packs_root=packs_root,
        catalog_videos=catalog_videos,
        catalog_map=catalog_map,
        exclude_ids=exclude_ids,
        extra_clip_dirs=extra_clip_dirs,
        include_audit_catalog=include_audit_catalog,
    )

    max_total_bytes = max(BYTES_PER_FRAME * 16, int(float(max_gb) * 1_000_000_000))
    max_rgb_bytes = max(BYTES_PER_FRAME * 16, max_total_bytes - min(META_HEADROOM_BYTES, max_total_bytes // 5))
    max_frames_cap = max_rgb_bytes // BYTES_PER_FRAME

    proj_frames = 0
    proj_pack_frames = 0
    proj_cat_frames = 0
    clips_within_cap: List[Dict[str, Any]] = []
    clips_capped: List[Dict[str, Any]] = []

    for cand in candidates:
        mp4_p: pathlib.Path = cand["mp4"]
        rows, meta_doc = load_companion_telemetry(mp4_p, audit_root=audit_root)
        if not rows:
            continue
        if (
            meta_doc.get("hudOverlay") is True
            or meta_doc.get("zeroHud") is False
            or any(r["hud_violation"] for r in rows)
        ):
            continue

        tb = resolve_video_timebase_alignment(mp4_p, rows, target_fps=target_fps)
        cnt = int(tb["nb_frames"])
        dur_s = float(tb["real_dur"])
        est_f = int(min(cnt, math.ceil(dur_s * target_fps))) if (target_fps > 0 and dur_s > 0) else cnt
        if est_f < 10:
            continue

        rec = {
            "mp4": str(mp4_p),
            "kind": cand["kind"],
            "telemetryFile": str(meta_doc.get("_telemetryFile") or ""),
            "durationSec": round(dur_s, 2),
            "containerDurSec": round(float(tb["vid_dur"]), 2),
            "timebaseRatio": float(tb["timebase_ratio"]),
            "timebaseBridged": bool(tb["bridged"]),
            "decodeFps": round(float(tb["decode_fps"]), 2),
            "rawFrames": cnt,
            "telemetryRows": len(rows),
            "hasAudioTelemetry": any(r.get("has_audio") for r in rows),
            "hasFlowYawTelemetry": any(r.get("has_flow_yaw") for r in rows),
            "isHumanDemo": any(r.get("is_human_demo") for r in rows),
            "projectedFrames": est_f,
            "projectedMb": round((est_f * BYTES_PER_FRAME) / 1e6, 2),
        }
        if proj_frames + est_f <= max_frames_cap:
            proj_frames += est_f
            if cand["kind"].startswith("human_pack:"):
                proj_pack_frames += est_f
            else:
                proj_cat_frames += est_f
            clips_within_cap.append(rec)
        else:
            clips_capped.append(rec)

    proj_rgb_bytes = proj_frames * BYTES_PER_FRAME
    return {
        "mode": "dry_run_projection",
        "targetFps": target_fps,
        "maxGbCap": max_gb,
        "maxFramesAllowedByCap": int(max_frames_cap),
        "workersThrottle": int(workers),
        "acceptedClipsWithinCap": len(clips_within_cap),
        "humanPackClipsCurrent": sum(1 for c in clips_within_cap if c["kind"].startswith("human_pack:")),
        "catalogTierABClipsCurrent": sum(1 for c in clips_within_cap if not c["kind"].startswith("human_pack:")),
        "skippedByMaxGbCap": len(clips_capped),
        "projectedTotalFrames": int(proj_frames),
        "projectedHumanPackFrames": int(proj_pack_frames),
        "projectedCatalogTierABFrames": int(proj_cat_frames),
        "projectedRgbBytes": int(proj_rgb_bytes),
        "projectedRgbGbDecimal": round(proj_rgb_bytes / 1e9, 3),
        "projectedRgbGiB": round(proj_rgb_bytes / (1024.0 ** 3), 3),
        "headroomRemainingFramesForPendingPacks": int(max(0, max_frames_cap - proj_frames)),
        "headroomRemainingGbDecimal": round(max(0, max_rgb_bytes - proj_rgb_bytes) / 1e9, 3),
        "rejectedOrExcludedCount": len(rejected),
        "clips": clips_within_cap,
    }


def pack_v40_shards(
    out_dir: pathlib.Path,
    packs_root: pathlib.Path = DEFAULT_PACKS_ROOT,
    audit_root: pathlib.Path = AUDIT_ROOT,
    catalog_json: pathlib.Path = DEFAULT_CATALOG_JSON,
    exclude_json: pathlib.Path = DEFAULT_EXCLUDE_JSON,
    extra_clip_dirs: Sequence[pathlib.Path] = (),
    include_audit_catalog: bool = True,
    target_fps: float = 25.0,
    dup_mad_thresh: float = 0.22,
    start_ep_id: int = 8000,
    max_clips: int = 0,
    max_gb: float = 4.0,
    workers: int = 2,
) -> Dict[str, Any]:
    """
    Decode, filter through all 4 Hard Gates, enforce `--max-gb` disk cap & `--workers` CPU throttle,
    align against `monotonicNs`/`tSec` telemetry, and write `frames_288x512_rgb.u8` + `v40_meta.npz`.
    """
    active_workers = apply_cpu_worker_throttle(workers=workers, apply_nice=True)
    os.makedirs(out_dir, exist_ok=True)
    exclude_ids = load_exclude_blacklist(exclude_json)
    catalog_videos, catalog_map = load_video_catalog(catalog_json)

    candidates, rejected = discover_candidate_episodes(
        packs_root=packs_root,
        catalog_videos=catalog_videos,
        catalog_map=catalog_map,
        exclude_ids=exclude_ids,
        extra_clip_dirs=extra_clip_dirs,
        include_audit_catalog=include_audit_catalog,
    )
    if max_clips > 0:
        candidates = candidates[:max_clips]

    # Hard `--max-gb` disk safety cap (measured in strict decimal GB `1e9` so both GB and GiB stay <= max_gb!)
    max_total_bytes = max(BYTES_PER_FRAME * 12, int(float(max_gb) * 1_000_000_000))
    headroom = min(META_HEADROOM_BYTES, max_total_bytes // 6)
    max_rgb_bytes = max(BYTES_PER_FRAME * 10, max_total_bytes - headroom)

    tmp_rgb_path = out_dir / "_tmp_frames_288x512_rgb.u8"
    out_rgb_path = out_dir / "frames_288x512_rgb.u8"
    if tmp_rgb_path.exists():
        tmp_rgb_path.unlink()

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
    pixel_mad_list: List[float] = []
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
    flow_foe_x_list: List[float] = []
    flow_div_list: List[float] = []
    ego_speed_obs_list: List[float] = []
    lane_conf_list: List[float] = []
    night_lift_list: List[float] = []
    route_dist_list: List[float] = []
    route_in_mm_list: List[int] = []
    is_human_demo_list: List[int] = []
    has_gs13_lbl_list: List[int] = []

    episode_summaries: List[Dict[str, Any]] = []
    skipped_due_to_cap: List[Dict[str, Any]] = []
    next_ep = int(start_ep_id)
    packed_clip_ord = 0
    bytes_written = 0
    cap_reached = False
    timebase_bridged_clips = 0

    try:
        with open(tmp_rgb_path, "wb") as rgb_fp:
            for cand in candidates:
                if cap_reached:
                    skipped_due_to_cap.append({"mp4": str(cand["mp4"]), "kind": cand["kind"], "reason": f"max_gb_cap_{max_gb}GB"})
                    continue

                mp4_p: pathlib.Path = cand["mp4"]
                kind: str = cand["kind"]
                cat_entry = cand["catalog"]

                rows, meta_doc = load_companion_telemetry(mp4_p, audit_root=audit_root)
                if not rows:
                    rejected.append({"mp4": str(mp4_p), "kind": kind, "gate": "missing_telemetry", "reason": "no_actions_or_telemetry_jsonl"})
                    continue

                # Hard Gate (1b): Meta & Telemetry row `0% HUD` check
                if (
                    meta_doc.get("hudOverlay") is True
                    or meta_doc.get("hud") is True
                    or meta_doc.get("zeroHud") is False
                    or meta_doc.get("cleanZeroHud") is False
                    or any(r["hud_violation"] for r in rows)
                ):
                    rejected.append({"mp4": str(mp4_p), "kind": kind, "gate": "gate1_zero_hud", "reason": "meta_or_telemetry_hud_flag"})
                    continue

                compute_row_labels(rows)
                tb = resolve_video_timebase_alignment(mp4_p, rows, target_fps=target_fps)
                use_container_align = bool(tb["use_container_align"])
                if tb["bridged"]:
                    timebase_bridged_clips += 1
                row_times = [
                    float(r["t_container_rel"]) if use_container_align else float(r["t_rel"])
                    for r in rows
                ]

                # Pre-check cap headroom so we don't even decode a clip if <10 frames of budget remain
                if bytes_written + 10 * BYTES_PER_FRAME > max_rgb_bytes:
                    cap_reached = True
                    skipped_due_to_cap.append({"mp4": str(mp4_p), "kind": kind, "reason": f"max_gb_cap_{max_gb}GB"})
                    continue

                max_clip_frames = max(10, (max_rgb_bytes - bytes_written) // BYTES_PER_FRAME)
                decoded_frames, hit_clip_cap, dec_err = decode_clip_rgb288x512_throttled(
                    mp4_path=mp4_p,
                    target_fps=float(tb["decode_fps"]),
                    max_clip_frames=int(max_clip_frames),
                    workers=active_workers,
                )
                if dec_err is not None:
                    rejected.append({"mp4": str(mp4_p), "kind": kind, "gate": "corrupt_video", "reason": dec_err})
                    continue
                if hit_clip_cap:
                    cap_reached = True

                if len(decoded_frames) < 10:
                    rejected.append({"mp4": str(mp4_p), "kind": kind, "gate": "too_short", "reason": f"frames={len(decoded_frames)}"})
                    continue

                # Hard Gate (1c): Visual 0%-HUD burn-in check for fresh clips not yet audited in `video_value_catalog.json`
                if cat_entry is None:
                    sample_step = max(1, len(decoded_frames) // 10)
                    sampled_rgbs = [decoded_frames[k][1] for k in range(0, len(decoded_frames), sample_step)][:12]
                    has_hud_burn, hud_detail = detect_visual_hud_burnin(sampled_rgbs)
                    if has_hud_burn:
                        rejected.append({"mp4": str(mp4_p), "kind": kind, "gate": "gate1_zero_hud_visual", "reason": hud_detail})
                        continue

                sp_id = 1 if (packed_clip_ord % 5 == 1) else 0
                cur_sub_frames: List[Dict[str, Any]] = []
                quarantined_dead_wall_frames = 0

                def flush_sub_episode(sub: List[Dict[str, Any]]) -> None:
                    nonlocal next_ep, bytes_written, cap_reached
                    if len(sub) < 10:
                        return
                    avail_frames = (max_rgb_bytes - bytes_written) // BYTES_PER_FRAME
                    if avail_frames < 10:
                        cap_reached = True
                        return
                    if len(sub) > avail_frames:
                        sub = sub[: int(avail_frames)]
                        cap_reached = True

                    t0_sub = float(sub[0]["t_real"])
                    prev_ts = -1.0
                    kept_n = 0
                    open_loop_n = 0
                    zero_anc_n = 0
                    k6_neg_n = 0
                    drop_n = 0

                    for idx_in_sub, item in enumerate(sub):
                        rgb_u8: np.ndarray = item["rgb"]
                        r = item["row"]
                        mad = float(item["mad"])
                        t_local = max(0.0, float(item["t_real"]) - t0_sub)
                        if prev_ts >= 0.0 and t_local <= prev_ts:
                            t_local = prev_ts + 0.005
                        prev_ts = t_local

                        is_map_v, is_menu_v = detect_menu_or_map_rgb(rgb_u8)
                        s1 = r["s1_state"]
                        sk12 = int(r["skill_id_12"])
                        is_menu_skill = sk12 in (7, 8, 9)

                        # Hard Gate (4): Real pixel-diff `drop_frame_mask`
                        is_exact_dup = (idx_in_sub > 0) and (mad < dup_mad_thresh) and (not bool(r["ego_zero_anchor_lbl"]))
                        is_unlabelled_pause = (is_map_v or is_menu_v or s1 in ("loading", "cutscene")) and not is_menu_skill
                        drop_flag = 1 if (is_exact_dup or is_unlabelled_pause) else 0

                        pw = float(r["policy_weight"])
                        if is_unlabelled_pause or drop_flag == 1:
                            pw = 0.0
                        if r["is_open_loop"]:
                            pw = 0.0
                            open_loop_n += 1

                        a_pos = r["act_pos"]
                        a_neg = r["act_neg"]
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
                            qte_c = 1 if "tri" in qs or "door" in qs else (2 if "lock" in qs or "cir" in qs else (3 if "sq" in qs else 0))

                        in_veh = int(gs13[3] == 1)
                        tri_sup = 1 if (in_veh == 1 and float(a_pos[9]) < 0.5) else 0
                        ego_zero = 1 if (r["ego_zero_anchor_lbl"] == 1 and drop_flag == 0) else 0

                        raw_bytes = np.ascontiguousarray(rgb_u8, dtype=np.uint8).tobytes()
                        rgb_fp.write(raw_bytes)
                        bytes_written += len(raw_bytes)

                        ep_ids.append(next_ep)
                        split_ids.append(sp_id)
                        domain_ids.append(4)
                        ts_secs.append(t_local)
                        act16_list.append(a_pos)
                        k6_neg_list.append(a_neg if has_k6 else np.zeros((16,), dtype=np.float32))
                        has_k6_neg_list.append(has_k6)
                        policy_w_list.append(pw)
                        ego_zero_list.append(ego_zero)
                        skill_id_list.append(sk12)
                        stage_done_list.append(float(r["stage_done_verified"]))
                        has_stage_done_list.append(int(r["has_stage_done_lbl"]))
                        drop_mask_list.append(drop_flag)
                        pixel_mad_list.append(round(mad, 4))
                        gs13_list.append(gs13)
                        qte_list.append(qte_c)
                        nav_list.append(float(r["nav_steer"]))
                        has_gps_list.append(1 if r["gps_detected"] else 0)
                        risk05_list.append(int(r["risk_hard"]))
                        risk_soft_list.append(float(r["risk_soft"]))
                        has_risk_list.append(int(r["has_risk"]))
                        stuck_list.append(1 if r["stuck_obs"] >= 0.55 or "stuck" in r["clean_tag"] else 0)
                        tri_sup_list.append(tri_sup)
                        is_water_list.append(1 if gs13[5] == 1 else 0)
                        road_cx_list.append(float(r["road_cx"]))
                        has_road_list.append(1 if r["road_frac"] >= 0.08 or in_veh == 1 else 0)
                        audio_feat8_list.append(r["audio_feat8"])
                        has_audio_list.append(1 if r["has_audio"] else 0)
                        flow_yaw_list.append(float(r["flow_yaw_rate"]))
                        has_flow_yaw_list.append(1 if r["has_flow_yaw"] else 0)
                        flow_foe_x_list.append(float(r["flow_foe_x"]))
                        flow_div_list.append(float(r["flow_div"]))
                        ego_speed_obs_list.append(float(r["ego_speed_obs"]))
                        lane_conf_list.append(float(r["lane_conf"]))
                        night_lift_list.append(float(r["night_lift_blend"]))
                        route_dist_list.append(float(r["route_dest_dist_norm"]))
                        route_in_mm_list.append(int(r["route_dest_in_minimap"]))
                        is_human_demo_list.append(1 if r["is_human_demo"] else 0)
                        has_gs13_lbl_list.append(1 if (r["has_s1_state"] or is_map_v or is_menu_v) else 0)

                        kept_n += 1
                        zero_anc_n += ego_zero
                        k6_neg_n += has_k6
                        drop_n += drop_flag

                    episode_summaries.append({
                        "ep_id": next_ep,
                        "mp4": str(mp4_p),
                        "kind": kind,
                        "split_id": sp_id,
                        "frames": kept_n,
                        "timebase_bridged": bool(tb["bridged"]),
                        "timebase_ratio": float(tb["timebase_ratio"]),
                        "drop_masked_frames": drop_n,
                        "open_loop_zero_pw_frames": open_loop_n,
                        "ego_zero_anchor_frames": zero_anc_n,
                        "k6_neg_dpo_frames": k6_neg_n,
                    })
                    next_ep += 1

                prev_rgb: Optional[np.ndarray] = None
                aligned_stream: List[Dict[str, Any]] = []
                for t_vid, rgb in decoded_frames:
                    mad = float(np.abs(rgb.astype(np.int16) - prev_rgb.astype(np.int16)).mean()) if prev_rgb is not None else 99.0
                    prev_rgb = rgb

                    pos = bisect.bisect_left(row_times, t_vid)
                    best_i = 0
                    best_dt = float("inf")
                    for c_idx in (pos - 1, pos):
                        if 0 <= c_idx < len(rows):
                            dt = abs(row_times[c_idx] - t_vid)
                            if dt < best_dt:
                                best_dt = dt
                                best_i = c_idx
                    matched_row = rows[best_i]
                    t_real = (
                        float(matched_row["t_mono_rel"])
                        if (use_container_align and matched_row.get("t_mono_rel") is not None)
                        else float(t_vid)
                    )
                    aligned_stream.append({"t_vid": t_vid, "t_real": t_real, "rgb": rgb, "mad": mad, "row": matched_row, "visual_dw": False})

                # Bridge 2: Visual pixel-MAD Gate (2) (>10.0s dead-wall marathon) for human demos lacking telemetry motionEma/rawFrameDiff!
                vdw_start: Optional[int] = None
                for k_i, item in enumerate(aligned_stream):
                    r_k = item["row"]
                    if r_k.get("has_motion_obs", True):
                        vdw_start = None
                        continue
                    a_k = r_k["act_pos"]
                    active_push = float(a_k[4]) >= 0.25 or abs(float(a_k[1])) >= 0.35
                    vis_zero_prog = (k_i > 0) and (float(item["mad"]) < 1.2)
                    if active_push and vis_zero_prog:
                        if vdw_start is None:
                            vdw_start = k_i
                    else:
                        if vdw_start is not None:
                            if float(aligned_stream[k_i - 1]["t_real"]) - float(aligned_stream[vdw_start]["t_real"]) > 10.0:
                                for kk in range(vdw_start, k_i):
                                    aligned_stream[kk]["visual_dw"] = True
                            vdw_start = None
                if vdw_start is not None and aligned_stream:
                    if float(aligned_stream[-1]["t_real"]) - float(aligned_stream[vdw_start]["t_real"]) > 10.0:
                        for kk in range(vdw_start, len(aligned_stream)):
                            aligned_stream[kk]["visual_dw"] = True

                for item in aligned_stream:
                    # Hard Gate (2): Excise >10s dead-wall marathon ticks (telemetry OR visual pixel-MAD)
                    if item["row"]["dead_wall_quarantine"] or item["visual_dw"]:
                        quarantined_dead_wall_frames += 1
                        flush_sub_episode(cur_sub_frames)
                        cur_sub_frames = []
                        continue

                    cur_sub_frames.append(item)

                flush_sub_episode(cur_sub_frames)
                if quarantined_dead_wall_frames > 0 and not any(e["mp4"] == str(mp4_p) for e in episode_summaries):
                    rejected.append({
                        "mp4": str(mp4_p),
                        "kind": kind,
                        "gate": "gate2_dead_wall_marathon_gt10s",
                        "reason": f"quarantined_frames={quarantined_dead_wall_frames}",
                    })
                else:
                    packed_clip_ord += 1
    except BaseException:
        # Guaranteed temp-file cleanup on ANY exception, SIGINT, or SIGTERM!
        if tmp_rgb_path.exists():
            tmp_rgb_path.unlink()
        raise

    total_n = len(ep_ids)
    if total_n == 0:
        if tmp_rgb_path.exists():
            tmp_rgb_path.unlink()
        raise RuntimeError(f"No valid frames passed V4.0 Hard Gates! rejected={len(rejected)}")

    os.replace(tmp_rgb_path, out_rgb_path)
    expected_bytes = total_n * BYTES_PER_FRAME
    actual_bytes = out_rgb_path.stat().st_size
    assert actual_bytes == expected_bytes, f"Byte size mismatch: {actual_bytes} != {expected_bytes}"
    assert actual_bytes <= max_total_bytes, f"Max GB cap violated: {actual_bytes} > {max_total_bytes}!"

    act16_arr = np.stack(act16_list, axis=0).astype(np.float32)
    k6_neg_arr = np.stack(k6_neg_list, axis=0).astype(np.float32)
    pw_arr = np.asarray(policy_w_list, dtype=np.float32)
    gs13_arr = np.stack(gs13_list, axis=0).astype(np.uint8)
    cam_pose_arr = np.zeros((total_n, 3), dtype=np.float32)
    cam_pose_arr[:, 1] = 0.42

    meta_dict = {
        "total_n": np.int64(total_n),
        "n_old": np.int64(0),
        "n_new": np.int64(total_n),
        "ep_id": np.asarray(ep_ids, dtype=np.int32),
        "split_id": np.asarray(split_ids, dtype=np.uint8),
        "domain_id": np.asarray(domain_ids, dtype=np.uint8),
        "ts_sec": np.asarray(ts_secs, dtype=np.float32),
        "act16": act16_arr,
        "has_action": np.ones((total_n,), dtype=np.uint8),
        "has_buttons": np.ones((total_n,), dtype=np.uint8),
        "has_risk_lbl": np.asarray(has_risk_list, dtype=np.uint8),
        "has_nav_lbl": np.asarray(has_gps_list, dtype=np.uint8),
        "has_stuck_lbl": np.ones((total_n,), dtype=np.uint8),
        "game_state13": gs13_arr,
        "qte_cls": np.asarray(qte_list, dtype=np.uint8),
        "nav_hint": np.asarray(nav_list, dtype=np.float32),
        "has_gps": np.asarray(has_gps_list, dtype=np.uint8),
        "risk_05s": np.asarray(risk05_list, dtype=np.uint8),
        "risk_score_clean": np.asarray(risk_soft_list, dtype=np.float32),
        "stuck_flag": np.asarray(stuck_list, dtype=np.uint8),
        "s0_route": np.full((total_n,), -1, dtype=np.int8),
        "s0_act16": act16_arr,
        "s0_act_valid": (pw_arr > 0.05).astype(np.uint8),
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
        "ego_speed_zero_anchor": np.asarray(ego_zero_list, dtype=np.uint8),
        "k6_neg_act16": k6_neg_arr,
        "has_k6_neg": np.asarray(has_k6_neg_list, dtype=np.uint8),
        "skill_id_12": np.asarray(skill_id_list, dtype=np.int8),
        "skill_names_12": np.asarray(SKILL_NAMES_12),
        "stage_done_verified": np.asarray(stage_done_list, dtype=np.float32),
        "has_stage_done_lbl": np.asarray(has_stage_done_list, dtype=np.uint8),
        "pixel_mad_u8": np.asarray(pixel_mad_list, dtype=np.float32),
        "road_cx_hint": np.asarray(road_cx_list, dtype=np.float32),
        "has_road_hint": np.asarray(has_road_list, dtype=np.uint8),
        "audio_feat8": np.stack(audio_feat8_list, axis=0).astype(np.float32),
        "has_audio": np.asarray(has_audio_list, dtype=np.uint8),
        "flow_yaw_rate": np.asarray(flow_yaw_list, dtype=np.float32),
        "has_flow_yaw": np.asarray(has_flow_yaw_list, dtype=np.uint8),
        "flow_foe_x": np.asarray(flow_foe_x_list, dtype=np.float32),
        "flow_div": np.asarray(flow_div_list, dtype=np.float32),
        "ego_speed_obs": np.asarray(ego_speed_obs_list, dtype=np.float32),
        "lane_conf": np.asarray(lane_conf_list, dtype=np.float32),
        "night_lift_blend": np.asarray(night_lift_list, dtype=np.float32),
        "route_dest_dist_norm": np.asarray(route_dist_list, dtype=np.float32),
        "route_dest_in_minimap": np.asarray(route_in_mm_list, dtype=np.uint8),
        "is_human_demo": np.asarray(is_human_demo_list, dtype=np.uint8),
        "has_game_state_lbl": np.asarray(has_gs13_lbl_list, dtype=np.uint8),
    }

    for k, arr in meta_dict.items():
        if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.number):
            assert np.all(np.isfinite(arr)), f"Non-finite values detected in v40_meta.npz[{k}]!"

    v40_meta_path = out_dir / "v40_meta.npz"
    np.savez_compressed(v40_meta_path, **meta_dict)

    sp_np = meta_dict["split_id"]
    summary = {
        "schemaVersion": "v4.0-memmap-shard-v2",
        "outDir": str(out_dir),
        "framesMemmapPath": str(out_rgb_path),
        "framesByteSize": actual_bytes,
        "framesGbDecimal": round(actual_bytes / 1e9, 4),
        "expectedByteSize": expected_bytes,
        "maxGbCap": float(max_gb),
        "capReached": bool(cap_reached),
        "workersThrottle": int(active_workers),
        "targetFps": float(target_fps),
        "metaNpzPath": str(v40_meta_path),
        "totalFrames": total_n,
        "trainFrames": int((sp_np == 0).sum()),
        "valFrames": int((sp_np == 1).sum()),
        "episodesPacked": len(episode_summaries),
        "dropFrameMaskedCount": int(meta_dict["drop_frame_mask"].sum()),
        "openLoopZeroPolicyWeightFrames": int((pw_arr == 0.0).sum()),
        "activePolicyFrames": int((pw_arr > 0.05).sum()),
        "egoSpeedZeroAnchorFrames": int(meta_dict["ego_speed_zero_anchor"].sum()),
        "k6ContrastiveNegFrames": int(meta_dict["has_k6_neg"].sum()),
        "labeledSkill12Frames": int((meta_dict["skill_id_12"] >= 0).sum()),
        "verifiedStageDonePosFrames": int((meta_dict["stage_done_verified"] > 0.5).sum()),
        "riskHardPosFrames": int(meta_dict["risk_05s"].sum()),
        "audioLabeledFrames": int(meta_dict["has_audio"].sum()),
        "flowYawLabeledFrames": int(meta_dict["has_flow_yaw"].sum()),
        "humanDemoFrames": int(meta_dict["is_human_demo"].sum()),
        "timebaseBridgedClips": int(timebase_bridged_clips),
        "skippedDueToMaxGbCapCount": len(skipped_due_to_cap),
        "skippedDueToMaxGbCap": skipped_due_to_cap,
        "rejectedSourcesCount": len(rejected),
        "rejectedSources": rejected,
        "episodes": episode_summaries,
    }
    summary_path = out_dir / "pack_v40_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return summary


def _write_synthetic_mp4(path: pathlib.Path, frames_rgb: Sequence[np.ndarray], fps: float = 30.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (IMG_W, IMG_H))
    assert writer.isOpened(), f"Failed to open cv2.VideoWriter for {path}"
    for rgb in frames_rgb:
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()


def run_self_test() -> Dict[str, Any]:
    """
    Build & verify a synthetic + real local clip mini-shard testing ALL 4 Hard Gates + #391 Safety Guards:
      (1) Rejects HUD-violating clip (`zeroHud: false`),
      (2) Rejects `>10s` dead-wall marathon clip,
      (3) Rejects `training_exclude_clips.json` quarantined clip ID + `TIER_C` / `TIER_D` / raw `clips_native/*_ep_*`,
      (4) Flags exact duplicate frames in `drop_frame_mask` while preserving `ego_speed_zero_anchor`,
      (5) Verifies 3-layer byte-content deduplication (`shutil.copy2` duplicate MP4 with distinct inode is packed ONCE!),
      (6) Verifies `--max-gb` hard disk cap & `--workers 2` CPU thread throttle!
    """
    import shutil as _shutil

    with tempfile.TemporaryDirectory(prefix="v40_pack_selftest_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        packs_dir = tmp / "human_packs"
        out_dir = tmp / "packed_out"
        cap_out_dir = tmp / "capped_out"

        ep_b = packs_dir / "Pack_B_Steer_Accel_Flow" / "ep_01_20261225_1345_scurve_zero_anchor"
        n_b = 36
        frames_b: List[np.ndarray] = []
        rows_b: List[Dict[str, Any]] = []
        base_ns = 1_000_000_000
        for i in range(n_b):
            t_s = i / 30.0
            canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
            canvas[:110, :] = (165, 130, 95)
            canvas[110:, :] = (58, 62, 68)
            canvas[232:274, 12:96] = (35, 42, 48)
            canvas[232:235, 12:96] = (210, 215, 220)
            stripe_x = int((IMG_W * 0.5 + 95.0 * math.sin(i * 0.45)) % (IMG_W - 36))
            if i < 24 or i > 30:
                canvas[125:275, stripe_x : stripe_x + 28] = (235, 215, 85)
                canvas[140:220, (stripe_x + 140) % (IMG_W - 40) : ((stripe_x + 140) % (IMG_W - 40)) + 32] = (200, 75, 65)
            else:
                canvas[125:275, 240:268] = (235, 215, 85)
            if i == 30:
                frames_b.append(frames_b[29].copy())
            else:
                frames_b.append(canvas)

            is_weave = i < 10
            is_zero_anc = 24 <= i < 30
            is_seat_skill = 10 <= i <= 16
            rows_b.append({
                "monotonicNs": base_ns + int(t_s * 1e9),
                "tSec": round(t_s, 4),
                "isAutoSysId": True,
                "isOpenLoopExcitation": is_weave,
                "policyWeight": 0.0 if is_weave else 1.0,
                "egoSpeedZeroAnchor": is_zero_anc,
                "action": {
                    "lx": round(0.85 * math.sin(i * 0.6), 4) if is_weave else 0.12,
                    "ly": 0.0,
                    "rx": 0.0,
                    "ry": 0.0,
                    "r2": 0.70 if i < 18 else 0.0,
                    "l2": 0.85 if (18 <= i < 24) else 0.0,
                    "buttons": ["dpad_right"] if is_seat_skill else [],
                },
                "rawAct": {
                    "lx": -0.50,
                    "ly": 0.0,
                    "rx": 0.35,
                    "ry": 0.0,
                    "r2": 0.80,
                    "l2": 0.0,
                    "buttons": ["triangle"] if (18 <= i < 22) else [],
                },
                "obs": {
                    "s1State": "in_vehicle",
                    "fsmTag": "pos:switch_seat_tap" if is_seat_skill else ("pos:sysid_scurve" if is_weave else "pos:upper_hood_brake" if 18 <= i < 22 else "pos:corridor_sf_drive"),
                    "activeCallStack": ["main_loop", "switch_seat"] if is_seat_skill else ["main_loop", "opt_a_driving_shield"],
                    "guardFlags": {
                        "actionMaskStage": "switch_seat" if is_seat_skill else "driving",
                        "lastMaskedInputs": ["btn:triangle", "axis:rx"] if (18 <= i < 22) else [],
                    },
                    "motionEma": 0.05 if is_zero_anc else 3.2,
                    "rawFrameDiff": 0.4 if is_zero_anc else (38.0 if i == 21 else 4.5),
                    "egoSpeed": 0.21 if is_zero_anc else 0.48,
                    "roadFrac": 0.42,
                    "roadCenterX": 0.52,
                },
            })
        _write_synthetic_mp4(ep_b / "video.mp4", frames_b, fps=30.0)
        # Also create timestamped copy inside same `ep_*` AND a separate `shutil.copy2` duplicate `ep_02_copy`
        # to verify BOTH intra-dir and cross-dir content-hash deduplication!
        _shutil.copy2(ep_b / "video.mp4", ep_b / "20261225_1345_scurve_zero_anchor.mp4")
        (ep_b / "actions.jsonl").write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")
        (ep_b / "meta.json").write_text(json.dumps({"zeroHud": True, "pack": "Pack_B_Steer_Accel_Flow"}), encoding="utf-8")

        ep_b_dup = packs_dir / "Pack_B_Steer_Accel_Flow" / "ep_02_exact_byte_copy_trap"
        ep_b_dup.mkdir(parents=True, exist_ok=True)
        _shutil.copy2(ep_b / "video.mp4", ep_b_dup / "video.mp4")
        _shutil.copy2(ep_b / "actions.jsonl", ep_b_dup / "actions.jsonl")
        _shutil.copy2(ep_b / "meta.json", ep_b_dup / "meta.json")

        # Gate (1) HUD Violation Trap
        ep_hud = packs_dir / "Pack_A_NearMiss_Crash" / "ep_91_bad_hud_trap"
        _write_synthetic_mp4(ep_hud / "video.mp4", frames_b[:14] + [frames_b[0]], fps=30.0)
        (ep_hud / "actions.jsonl").write_text("\n".join(json.dumps(r) for r in rows_b[:15]) + "\n", encoding="utf-8")
        (ep_hud / "meta.json").write_text(json.dumps({"zeroHud": False, "hudOverlay": True}), encoding="utf-8")

        # Gate (2) >10s Dead-Wall Marathon Trap
        ep_dw = packs_dir / "Pack_A_NearMiss_Crash" / "ep_92_dead_wall_12s"
        _write_synthetic_mp4(ep_dw / "video.mp4", [frames_b[1]] * 16, fps=1.0)
        dw_rows = [
            {
                "tSec": float(k),
                "action": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.85, "l2": 0.0, "buttons": []},
                "s1State": "in_vehicle",
                "motionEma": 0.05,
                "rawFrameDiff": 0.2,
            }
            for k in range(16)
        ]
        (ep_dw / "actions.jsonl").write_text("\n".join(json.dumps(r) for r in dw_rows) + "\n", encoding="utf-8")

        # Gate (3) `training_exclude_clips.json` Quarantined Clip Trap
        ep_excl = packs_dir / "Pack_C_Night_Sidewalk_Sell" / "ep_93_20261225_012641_jeep_ignition_022mi_from_pns"
        _write_synthetic_mp4(ep_excl / "video.mp4", frames_b[:16], fps=30.0)
        (ep_excl / "actions.jsonl").write_text("\n".join(json.dumps(r) for r in rows_b[:16]) + "\n", encoding="utf-8")

        real_extra: List[pathlib.Path] = []
        for real_cand in (
            AUDIT_ROOT / "target_approach" / "20261225_1331_target_lock_approach_60fps.mp4",
            AUDIT_ROOT / "clips_native" / "20261224_225025_step3_opt_a_driving_ab_ON_pos" / "clip.mp4",
        ):
            if real_cand.is_file():
                real_extra.append(real_cand)
                break

        summary = pack_v40_shards(
            out_dir=out_dir,
            packs_root=packs_dir,
            audit_root=AUDIT_ROOT,
            catalog_json=DEFAULT_CATALOG_JSON,
            exclude_json=DEFAULT_EXCLUDE_JSON,
            extra_clip_dirs=real_extra,
            include_audit_catalog=False,
            target_fps=30.0,
            max_gb=4.0,
            workers=2,
        )

        # Verify CPU throttle env & workers setting (note Apple OpenCV GCD reports hw.ncpu on cv2.getNumThreads(),
        # which is why `decode_clip_rgb288x512_throttled` uses `ffmpeg -threads <workers> -filter_threads <workers>`)
        assert int(os.environ.get("OMP_NUM_THREADS", "99")) <= 2
        assert summary["workersThrottle"] == 2

        # Verify `ep_02_exact_byte_copy_trap` was deduplicated (`episodesPacked` == 1 synthetic + 1 real = 2, NOT 3!)
        expected_eps = 1 + (1 if real_extra else 0)
        assert summary["episodesPacked"] == expected_eps, f"Byte-copy dedup failed! episodesPacked={summary['episodesPacked']} != {expected_eps}"

        # Verify all 3 trap clips were rejected by Gates 1, 2, and 3
        rej_gates = {r["gate"] for r in summary["rejectedSources"]}
        assert "gate1_zero_hud" in rej_gates, f"Gate 1 HUD trap missed! {rej_gates}"
        assert "gate2_dead_wall_marathon_gt10s" in rej_gates, f"Gate 2 >10s dead-wall trap missed! {rej_gates}"
        assert "gate3_exclude_blacklist" in rej_gates, f"Gate 3 exclude blacklist trap missed! {rej_gates}"

        meta = dict(np.load(out_dir / "v40_meta.npz", allow_pickle=True))
        total_n = int(meta["total_n"])
        assert (out_dir / "frames_288x512_rgb.u8").stat().st_size == total_n * BYTES_PER_FRAME
        assert not (out_dir / "_tmp_frames_288x512_rgb.u8").exists()

        assert np.all(meta["policy_weight"][:10] == 0.0), "Open-loop weave frames MUST have policy_weight == 0.0!"
        assert int(meta["drop_frame_mask"].sum()) >= 1, "Gate 4 duplicate frame drop_frame_mask not triggered!"
        assert int(meta["ego_speed_zero_anchor"].sum()) >= 4, "ego_speed_zero_anchor not populated!"
        assert int(meta["has_k6_neg"].sum()) >= 2, "has_k6_neg contrastive pairs not populated!"
        assert int((meta["skill_id_12"] >= 0).sum()) >= 20, "skill_id_12 not populated!"
        assert int((meta["stage_done_verified"] > 0.5).sum()) >= 1, "stage_done_verified not populated!"

        # Test `--max-gb` hard disk cap (`max_gb = 0.015` -> 15 MB ceiling -> caps cleanly without crashing!)
        cap_summary = pack_v40_shards(
            out_dir=cap_out_dir,
            packs_root=packs_dir,
            audit_root=AUDIT_ROOT,
            catalog_json=DEFAULT_CATALOG_JSON,
            exclude_json=DEFAULT_EXCLUDE_JSON,
            extra_clip_dirs=real_extra,
            include_audit_catalog=False,
            target_fps=30.0,
            max_gb=0.015,
            workers=2,
        )
        assert cap_summary["capReached"] is True, "Hard --max-gb cap did not trigger on 0.015 GB ceiling!"
        assert cap_summary["framesByteSize"] <= 15_000_000, f"Cap exceeded: {cap_summary['framesByteSize']} > 15MB!"

        # Bridge V4.0 Self-Test (All 5 Bridges):
        #  (B1) Human 1.77x timebase drift (50fps container=12.0s vs monotonicNs=21.2s, frameIndex 1:1) -> ZERO drift & ZERO false Gate-2!
        #  (B2) Missing s1State/motionEma/rawFrameDiff + category="in_vehicle" -> gs13[:,3]==1 & visual MAD passes moving highway!
        #  (B3) v40_sprint_dataset per-clip `<stem>.actions.jsonl` lookup + (B4) audio_feat8 / flow_yaw_rate / crash->risk_05s!
        #  (B5) Strict `.NO_TRAIN_EVIDENCE` / `evidence_before_fix/` / `hud_review/` exclusion!
        bridge_root = tmp / "bridge_sources"
        bridge_out = tmp / "bridge_out"

        # B1 + B2: Synthetic Human Masterclass (600f @ 50fps = 12.0s container, monotonicNs = 21.2s real time = 1.77x!)
        h_dir = bridge_root / "20261227_094414_human_timebase_test"
        n_h = 600
        h_frames: List[np.ndarray] = []
        h_rows: List[Dict[str, Any]] = []
        base_h_ns = 2_000_000_000
        for i in range(n_h):
            canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
            canvas[:110, :] = (165, 135, 98)
            canvas[110:, :] = (58, 60, 62)
            # Bottom-left minimap texture so detect_menu_or_map_rgb sees active gameplay
            canvas[232:274, 12:96] = (35, 42, 48)
            canvas[232:236, 12:96] = (210, 215, 220)
            # Fast moving road stripe -> real visual pixel_mad >> 1.2 across full 21.2s highway run!
            sx = (i * 19) % (IMG_W - 40)
            canvas[120:275, sx : sx + 36] = (240, 210, 80)
            h_frames.append(canvas)
            # Second half (i >= 300) carries distinctive brake l2=0.88 & lx=+0.75 (would be dropped under broken 1.77x timebase!)
            act19 = [0.75 if i >= 450 else 0.05, 0.0, 0.0, 0.0, 0.0 if i >= 450 else 0.90, 0.88 if i >= 450 else 0.0] + [0.0] * 13
            h_rows.append({
                "frameIndex": i,
                "timestampSec": round(i / 50.0, 4),
                "monotonicNs": base_h_ns + int(round((i / 28.3) * 1e9)),
                "humanTakeover": True,
                "jevActivity": "manual",
                "scene": "training",
                "speedProxy": 0.68,
                "action": act19,
            })
        _write_synthetic_mp4(h_dir / "frames.mp4", h_frames, fps=50.0)
        (h_dir / "actions.jsonl").write_text("\n".join(json.dumps(r) for r in h_rows) + "\n", encoding="utf-8")
        (h_dir / "meta.json").write_text(json.dumps({"category": "in_vehicle", "fps": 30, "frameCount": n_h}), encoding="utf-8")

        # B3 + B4: Sprint GOLD folder `<stem>.mp4` + `<stem>.actions.jsonl` with audio + flowYawRate + lane + route
        sp_gold = bridge_root / "gold_sell_runs"
        sp_clip = sp_gold / "20261227_0803_epoch149_synth_sell_aac.mp4"
        n_sp = 36
        sp_rows: List[Dict[str, Any]] = []
        for i in range(n_sp):
            sp_rows.append({
                "frameIdx": i,
                "tSec": round(i / 30.0, 4),
                "s1State": "in_vehicle",
                "egoSpeed": 0.55,
                "motionEma": 3.4,
                "rawFrameDiff": 5.2,
                "flowYawRate": 0.42 if i >= 18 else -0.15,
                "flowFoeX": 0.08,
                "flowDiv": 0.22,
                "audio": {"active": True, "rmsDb": -22.0, "engineRpm": 0.65, "crashImpact": 0.78 if i == 25 else 0.02, "scrape": 0.0, "tireScreech": 0.1, "siren": 0.0, "horn": 0.0, "npcYell": 0.0},
                "lane": {"laneConf": 0.85, "nightLiftBlend": 0.60},
                "route": {"destDistNorm": 0.35, "destInMinimap": True},
                "appliedAction": {"lx": 0.15, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.62, "l2": 0.0, "buttons": []},
            })
        _write_synthetic_mp4(sp_clip, h_frames[:n_sp], fps=30.0)
        sp_clip.with_suffix(".actions.jsonl").write_text("\n".join(json.dumps(r) for r in sp_rows) + "\n", encoding="utf-8")

        # B5: Forbidden evidence_before_fix/ (.NO_TRAIN_EVIDENCE) & hud_review/ traps inside bridge_root!
        ev_dir = bridge_root / "evidence_before_fix"
        ev_dir.mkdir(parents=True, exist_ok=True)
        (ev_dir / ".NO_TRAIN_EVIDENCE").write_text("DO NOT TRAIN\n", encoding="utf-8")
        _write_synthetic_mp4(ev_dir / "trap_evid.mp4", h_frames[:20], fps=30.0)
        (ev_dir / "trap_evid.actions.jsonl").write_text("\n".join(json.dumps(r) for r in sp_rows[:20]) + "\n", encoding="utf-8")
        hud_dir = bridge_root / "hud_review"
        _write_synthetic_mp4(hud_dir / "trap_hud.mp4", h_frames[:20], fps=30.0)
        (hud_dir / "trap_hud.actions.jsonl").write_text("\n".join(json.dumps(r) for r in sp_rows[:20]) + "\n", encoding="utf-8")

        b_sum = pack_v40_shards(
            out_dir=bridge_out,
            packs_root=tmp / "empty_packs",
            audit_root=AUDIT_ROOT,
            catalog_json=tmp / "no_catalog.json",
            exclude_json=DEFAULT_EXCLUDE_JSON,
            extra_clip_dirs=[bridge_root],
            include_audit_catalog=False,
            target_fps=25.0,
            max_gb=4.0,
            workers=2,
        )
        b_meta = dict(np.load(bridge_out / "v40_meta.npz", allow_pickle=True))
        assert b_sum["episodesPacked"] == 2, f"Expected exact 2 bridge episodes (human + sprint gold, 0 evidence/hud), got {b_sum['episodesPacked']}"
        assert b_sum["timebaseBridgedClips"] == 1, f"Expected 1 timebase-bridged human clip, got {b_sum['timebaseBridgedClips']}"
        b_rej = {r["gate"] for r in b_sum["rejectedSources"]}
        assert "gate3_no_train_evidence_excluded" in b_rej, f"Forbidden evidence_before_fix/hud_review not blocked: {b_rej}"

        h_mask = b_meta["is_human_demo"] == 1
        assert int(h_mask.sum()) >= 450, f"Human 21.2s @ 25Hz should preserve ~530 frames without false Gate-2 quarantine: {int(h_mask.sum())}"
        h_ts = b_meta["ts_sec"][h_mask]
        assert float(h_ts[-1] - h_ts[0]) >= 19.5, f"Human ts_sec must span real ~21.2s wall-clock (not 12.0s container!): {float(h_ts[-1] - h_ts[0]):.2f}s"
        h_act = b_meta["act16"][h_mask]
        assert int((h_act[:, 5] >= 0.80).sum()) >= 100, "Second-half human trail-brake actions (l2>=0.80) MUST be aligned & preserved!"
        assert float(b_meta["game_state13"][h_mask, 3].mean()) >= 0.95, "Human category='in_vehicle' must populate gs13[3]==1!"

        sp_mask = b_meta["has_audio"] == 1
        assert int(sp_mask.sum()) >= 25, f"Sprint GOLD .actions.jsonl audio_feat8 not packed: {int(sp_mask.sum())}"
        assert int(b_meta["has_flow_yaw"].sum()) >= 25, f"flow_yaw_rate not packed: {int(b_meta['has_flow_yaw'].sum())}"
        assert float(b_meta["flow_yaw_rate"][sp_mask].max()) >= 0.40, "flow_yaw_rate peak mismatch"
        assert float(b_meta["audio_feat8"][sp_mask, 2].max()) >= 0.75, "audio crashImpact not packed in audio_feat8[:,2]"
        assert int(b_meta["risk_05s"][sp_mask].sum()) >= 1, "audio.crashImpact>=0.55 must boost risk_05s!"

        report = {
            "status": "PASS",
            "total_frames_packed": total_n,
            "episodes_packed_after_byte_dedup": summary["episodesPacked"],
            "real_local_clip_included": bool(real_extra),
            "real_local_clip_name": real_extra[0].name if real_extra else None,
            "exact_rgb_bytes": int(summary["framesByteSize"]),
            "workers_throttle": int(summary["workersThrottle"]),
            "ffmpeg_2thread_decoder": bool(shutil.which("ffmpeg")),
            "hard_cap_test_bytes_under_15mb": int(cap_summary["framesByteSize"]),
            "rejected_trap_gates": sorted(rej_gates),
            "drop_frame_masked": int(meta["drop_frame_mask"].sum()),
            "open_loop_zero_pw_frames": int((meta["policy_weight"] == 0.0).sum()),
            "ego_zero_anchors": int(meta["ego_speed_zero_anchor"].sum()),
            "k6_dpo_pairs": int(meta["has_k6_neg"].sum()),
            "stage_done_pos": int((meta["stage_done_verified"] > 0.5).sum()),
            "v40_bridge_test": {
                "episodes_packed": b_sum["episodesPacked"],
                "timebase_bridged_clips": b_sum["timebaseBridgedClips"],
                "human_demo_frames": int(h_mask.sum()),
                "human_real_wallclock_sec": round(float(h_ts[-1] - h_ts[0]), 2),
                "human_tail_brake_frames_preserved": int((h_act[:, 5] >= 0.80).sum()),
                "sprint_audio_frames": int(sp_mask.sum()),
                "sprint_flow_yaw_frames": int(b_meta["has_flow_yaw"].sum()),
                "no_train_evidence_blocked": True,
            },
            "zero_nan_inf": True,
        }
        print(json.dumps(report, indent=2))
        return report


def main() -> None:
    ap = argparse.ArgumentParser(description="V4.0 Verified MP4 + Telemetry -> Binary Memmap Shard Packer")
    ap.add_argument("--packs-root", type=pathlib.Path, default=DEFAULT_PACKS_ROOT)
    ap.add_argument("--audit-root", type=pathlib.Path, default=AUDIT_ROOT)
    ap.add_argument("--catalog-json", type=pathlib.Path, default=DEFAULT_CATALOG_JSON)
    ap.add_argument("--exclude-json", type=pathlib.Path, default=DEFAULT_EXCLUDE_JSON)
    ap.add_argument("--extra-clip-dir", type=pathlib.Path, action="append", default=[])
    ap.add_argument("--packs-only", action="store_true", help="Pack only human_packs + --extra-clip-dir")
    ap.add_argument("--target-fps", type=float, default=25.0, help="Target nominal WorldModel FPS (default 25.0 Hz)")
    ap.add_argument("--max-gb", type=float, default=4.0, help="Hard disk safety cap in decimal GB (default 4.0 GB)")
    ap.add_argument("--workers", type=int, default=2, help="CPU thread throttle for OpenCV/BLAS (default 2)")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="Report exact projected frame count & disk size (<1s, 0 disk writes)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic + real local clip 4-gate + cap/dedup self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.dry_run:
        proj = project_shard_budget(
            packs_root=args.packs_root,
            audit_root=args.audit_root,
            catalog_json=args.catalog_json,
            exclude_json=args.exclude_json,
            extra_clip_dirs=args.extra_clip_dir,
            include_audit_catalog=not args.packs_only,
            target_fps=args.target_fps,
            max_gb=args.max_gb,
            workers=args.workers,
        )
        print(json.dumps(proj, indent=2, ensure_ascii=False))
        return

    summary = pack_v40_shards(
        out_dir=args.out_dir,
        packs_root=args.packs_root,
        audit_root=args.audit_root,
        catalog_json=args.catalog_json,
        exclude_json=args.exclude_json,
        extra_clip_dirs=args.extra_clip_dir,
        include_audit_catalog=not args.packs_only,
        target_fps=args.target_fps,
        max_clips=args.max_clips,
        max_gb=args.max_gb,
        workers=args.workers,
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("episodes", "rejectedSources", "skippedDueToMaxGbCap")},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
