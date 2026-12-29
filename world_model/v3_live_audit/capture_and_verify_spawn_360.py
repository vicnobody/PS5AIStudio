#!/usr/bin/env python3
"""
capture_and_verify_spawn_360.py — Standing 360° Spawn-Point 3D Occupancy Map Capture & Audit Tool
=================================================================================================
Implements Vic's laser-focused 360° ground-truth verification loop ("重生點，轉一圈，確定自己建立 3D
夠正確，不夠正確，就修到正確為止。再往下一步去走。"):

Modes:
  1. `--capture`:
     - Read-only loads AI Save Slot 6 (`load_ai_slot(6)` — NEVER saves, ONLY Slots 2..6 allowed!).
     - Confirms `aiRunning: false` & `on_foot` settled, starts native clip recording via
       `POST /api/v3/clip/record`, holds 0.8s baseline (`0°`), executes a smooth slow pure-camera
       360° spin via `POST /api/control` (`rx = +0.28`, `lx = ly = r2 = l2 = 0`), holds 1.0s still,
       and stops recording (`POST /api/v3/clip/stop`).
     - Polls `GET /api/v3/bev25cm` & `GET /api/v3/status` at ~5 Hz throughout the spin so live
       Swift Metal BEV grids (`48x48`, `64x48`, `96x64`, OR V3.6 `112x64`) are saved alongside
       native `clip.mp4`, `telemetry.jsonl`, and `10 Hz` 720p JPEG frames (`frames_10hz/`) for
       <5s offline Swift Metal replay (`Spawn360ReplayHarness.swift`).
  2. `--verify <dir>` (optional `--replay-grids <jsonl_or_json>`):
     - Auto-detects exact 360° loop-closure frame `t_360` via background visual NCC vs `0°`.
     - Computes TRUE average yaw rate `2*pi / dt_360` vs recorded `flowYawRate` & `rStickYawRate`
       (`yawIntegrationErrPct` + exact empirical yaw calibration factor!).
     - Computes per-sector spatial retention (`0° / 90° / 180° / 270°` obstacles rotated into final
       360° frame -> `retention0degAfter360Pct`), `loopClosureIoU`, `openAsphaltFpPct`,
       `overheadCells`, and `bevGpuMs P50/P95`.
     - Renders a crisp `1600x1200` visual audit sheet (`spawn360_audit_sheet.png`) with all 5 real
       perimeter photos (`0°, 90°, 180°, 270°, 360°`), large center Final 360° Top-Down Occupancy Map,
       `0° vs 360°` Loop-Closure Overlay, and honest quantitative scorecard!
  3. `--self-test`:
     - Runs a 100% offline synthetic `360°` standing spin test (ZERO PS5 calls!) to verify loop-closure
       math, yaw error calculation, multi-sector retention, `112x64` V3.6 grid rendering, and PNG layout.

Strict Isolation:
  - NEVER touches Swift sources, `config/fsm/`, `v40_sprint_dataset/`, or PS5 save slots outside 2..6.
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
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

DEFAULT_OUT_DIR = pathlib.Path(
    "/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/spawn360_baseline"
)
ALLOWED_SLOTS = (2, 3, 4, 5, 6)
OUT_W = 1600
OUT_H = 1200


# ---------------------------------------------------------------------------
# Lightweight HTTP Helpers (Matching `epoch_scoreboard_runner.py`)
# ---------------------------------------------------------------------------
def _http_json(
    url: str, method: str = "GET", body: Optional[Dict[str, Any]] = None, timeout: float = 4.0
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw) if raw.strip() else {"error": str(e)}
        except Exception:
            obj = {"error": raw or str(e)}
        return int(e.code), obj
    except Exception as e:
        return 0, {"error": str(e)}


def _http_bytes(url: str, timeout: float = 2.0) -> Optional[bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read()
    except Exception:
        return None
    return None


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Universal BEV Grid Decoder (`48x48`, `64x48`, `96x64`, AND V3.6 `112x64`!)
# ---------------------------------------------------------------------------
def decode_bev_grid_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Decode a `/api/v3/bev25cm` JSON record (or Swift offline replay record) into a standardized
    2D `uint8` grid + exact metric row/col centers `(row_fwd, col_lat)`.
    Supports ALL BEV generations transparently:
      - V3.6 `112 x 64`: `[-12..+32m] x [+-12m]` (`48` far-front @ 50cm + `48` near @ 25cm + `16` far-rear @ 50cm)
      - V3.5 `96 x 64` : `[-4..+32m] x [+-12m]` (`48` far-front @ 50cm + `48` near @ 25cm)
      - V3.3 `64 x 48` : `[-4..+16m] x [+-6m]`  (`16` far-front @ 50cm + `48` near @ 25cm)
      - V3.2 `48 x 48` : `[-4..+8m]  x [+-6m]`
    """
    # Pick highest-resolution grid payload available!
    b64 = None
    h = int(rec.get("gridH") or 0)
    w = int(rec.get("gridW") or 0)
    for key, def_hw in (
        ("grid112x64Base64", (112, 64)),
        ("gridBase64", (h, w)),
        ("compactGridBase64", (h, w)),
        ("grid96x64Base64", (96, 64)),
        ("grid64x48Base64", (64, 48)),
        ("grid48x48Base64", (48, 48)),
    ):
        val = rec.get(key)
        if isinstance(val, str) and len(val) >= 16:
            b64 = val
            if def_hw[0] > 0 and def_hw[1] > 0:
                h, w = def_hw
            break

    grid: Optional[np.ndarray] = None
    if b64 is not None:
        raw = base64.b64decode(b64)
        if h > 0 and w > 0 and len(raw) == h * w:
            grid = np.frombuffer(raw, dtype=np.uint8).reshape((h, w)).copy()
        elif len(raw) == 112 * 64:
            h, w = 112, 64
            grid = np.frombuffer(raw, dtype=np.uint8).reshape((112, 64)).copy()
        elif len(raw) == 96 * 64:
            h, w = 96, 64
            grid = np.frombuffer(raw, dtype=np.uint8).reshape((96, 64)).copy()
        elif len(raw) == 64 * 48:
            h, w = 64, 48
            grid = np.frombuffer(raw, dtype=np.uint8).reshape((64, 48)).copy()
        elif len(raw) == 48 * 48:
            h, w = 48, 48
            grid = np.frombuffer(raw, dtype=np.uint8).reshape((48, 48)).copy()
    elif isinstance(rec.get("grid"), list) and len(rec["grid"]) > 0:
        arr = np.asarray(rec["grid"], dtype=np.uint8)
        if arr.ndim == 2:
            grid = arr.copy()
            h, w = grid.shape

    if grid is None:
        return None

    # Optional dedicated parallax mask/grid (`u8` `0..255` where >= 115 == occupied, or binary 0/1)
    par_mask = np.zeros((h, w), dtype=bool)
    for pkey in ("parallaxGridBase64", "parallaxMaskBase64"):
        pval = rec.get(pkey)
        if isinstance(pval, str) and len(pval) >= 16:
            praw = base64.b64decode(pval)
            if len(praw) == h * w:
                par_arr = np.frombuffer(praw, dtype=np.uint8).reshape((h, w))
                par_mask = (par_arr >= 115) if par_arr.max() > 1 else (par_arr > 0)
                break
    # Also honor compact u8 code `245..255` as L5/parallax highlight!
    par_mask |= (grid >= 245)

    # Compute exact physical metric row_fwd (m) & col_lat (m) centers
    fwd_max = _safe_float(rec.get("fwdMaxM"), 32.0 if h >= 96 else (16.0 if h == 64 else 8.0))
    fwd_split = _safe_float(rec.get("fwdSplitM"), 8.0)
    fwd_min = _safe_float(rec.get("fwdMinM"), -12.0 if h == 112 else -4.0)
    cell_m = _safe_float(rec.get("cellM"), 0.25)
    cell_far = _safe_float(rec.get("cellFarM"), 0.50)
    cell_outer = _safe_float(rec.get("cellOuterM"), 0.75)
    lat_split = _safe_float(rec.get("latSplitM"), 6.0)
    lat_half = _safe_float(rec.get("latHalfM"), 12.0 if w == 64 else 6.0)

    if h == 112:
        h_far, h_near, h_rear = 48, 48, 16
        row_fwd = np.concatenate([
            32.0 - (np.arange(h_far, dtype=np.float32) + 0.5) * 0.50,
            8.0 - (np.arange(h_near, dtype=np.float32) + 0.5) * 0.25,
            -4.0 - (np.arange(h_rear, dtype=np.float32) + 0.5) * 0.50,
        ])
        fwd_max, fwd_min = 32.0, -12.0
    elif h == 96:
        row_fwd = np.concatenate([
            32.0 - (np.arange(48, dtype=np.float32) + 0.5) * 0.50,
            8.0 - (np.arange(48, dtype=np.float32) + 0.5) * 0.25,
        ])
        fwd_max, fwd_min = 32.0, -4.0
    elif h == 64:
        row_fwd = np.concatenate([
            16.0 - (np.arange(16, dtype=np.float32) + 0.5) * 0.50,
            8.0 - (np.arange(48, dtype=np.float32) + 0.5) * 0.25,
        ])
        fwd_max, fwd_min = 16.0, -4.0
    else:
        row_fwd = np.linspace(fwd_max - 0.5 * cell_m, fwd_min + 0.5 * cell_m, h, dtype=np.float32)

    if w == 64:
        col_lat = np.concatenate([
            -12.0 + (np.arange(8, dtype=np.float32) + 0.5) * cell_outer,
            -6.0 + (np.arange(48, dtype=np.float32) + 0.5) * cell_m,
            6.0 + (np.arange(8, dtype=np.float32) + 0.5) * cell_outer,
        ])
        lat_half = 12.0
    else:
        col_lat = np.linspace(-lat_half + 0.5 * cell_m, lat_half - 0.5 * cell_m, w, dtype=np.float32)

    return {
        "t": _safe_float(rec.get("tRelSec", rec.get("t", rec.get("timestampSec"))), 0.0),
        "wallTs": _safe_float(rec.get("wallTs"), 0.0),
        "grid": grid,
        "par_mask": par_mask,
        "h": h,
        "w": w,
        "row_fwd": row_fwd,
        "col_lat": col_lat,
        "fwd_max": fwd_max,
        "fwd_min": fwd_min,
        "lat_half": lat_half,
        "bevSubVersion": str(rec.get("bevSubVersion") or (rec.get("bev25cm") or {}).get("bevSubVersion") or "unknown"),
        "snap": rec.get("bev25cm") if isinstance(rec.get("bev25cm"), dict) else {},
    }


def _grid_static_mask(g: np.ndarray, par_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """True for static obstacle cells: static_3d (50..99), mm_bldg (200..219), low_curb (220..229), parallax/L5."""
    m = ((g >= 50) & (g <= 99)) | ((g >= 200) & (g <= 229)) | (g >= 245)
    if par_mask is not None:
        m |= par_mask
    return m


def _grid_to_uniform_canvas(
    dec: Dict[str, Any],
    fwd_min: float = -12.0,
    fwd_max: float = 32.0,
    lat_half: float = 12.0,
    res_m: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample ANY variable-resolution grid (`48x48`, `64x48`, `96x64`, `112x64`) onto a uniform
    metric `0.25 m` canvas (`[-12..+32m] x [-12..+12m]` -> `176 x 96`) for exact distortion-free
    visualization, rotation-based sector retention, and `0° vs 360°` loop-closure IoU!
    """
    uh = int(round((fwd_max - fwd_min) / res_m))
    uw = int(round((2.0 * lat_half) / res_m))
    u_fwd = fwd_max - (np.arange(uh, dtype=np.float32) + 0.5) * res_m
    u_lat = -lat_half + (np.arange(uw, dtype=np.float32) + 0.5) * res_m

    row_fwd = dec["row_fwd"]  # descending!
    col_lat = dec["col_lat"]  # ascending!
    # Map uniform world coordinates to nearest source cell indices
    # Since `row_fwd` is strictly descending, flip for `searchsorted`
    rf_asc = row_fwd[::-1]
    ri_asc = np.searchsorted(rf_asc, u_fwd)
    ri_asc = np.clip(ri_asc, 0, len(rf_asc) - 1)
    # Pick closer of `ri_asc` and `ri_asc - 1`
    ri_prev = np.clip(ri_asc - 1, 0, len(rf_asc) - 1)
    pick_prev = np.abs(rf_asc[ri_prev] - u_fwd) < np.abs(rf_asc[ri_asc] - u_fwd)
    ri_best_asc = np.where(pick_prev, ri_prev, ri_asc)
    ri = (len(row_fwd) - 1) - ri_best_asc

    ci_r = np.clip(np.searchsorted(col_lat, u_lat), 0, len(col_lat) - 1)
    ci_l = np.clip(ci_r - 1, 0, len(col_lat) - 1)
    ci = np.where(np.abs(col_lat[ci_l] - u_lat) < np.abs(col_lat[ci_r] - u_lat), ci_l, ci_r)

    in_f = (u_fwd >= dec["fwd_min"]) & (u_fwd <= dec["fwd_max"])
    in_l = (u_lat >= -dec["lat_half"]) & (u_lat <= dec["lat_half"])
    in_2d = in_f[:, None] & in_l[None, :]

    u_grid = np.zeros((uh, uw), dtype=np.uint8)
    u_par = np.zeros((uh, uw), dtype=bool)
    u_grid[in_2d] = dec["grid"][ri[:, None], ci[None, :]][in_2d]
    u_par[in_2d] = dec["par_mask"][ri[:, None], ci[None, :]][in_2d]
    return u_grid, u_par


def _rotate_uniform_mask(
    mask: np.ndarray,
    deg_ccw_in_world: float,
    fwd_min: float = -12.0,
    fwd_max: float = 32.0,
    lat_half: float = 12.0,
    res_m: float = 0.25,
) -> np.ndarray:
    """
    Rotate a uniform `0.25 m` occupancy mask around ego origin `(lat=0, fwd=0)`!
    When the camera rotates clockwise by `+theta` (e.g. `+90°` right), a world point that was at
    `(lat_src, fwd_src)` in the `t` frame moves to:
      `lat_dst =  lat_src * cos(theta) - fwd_src * sin(theta)`
      `fwd_dst =  lat_src * sin(theta) + fwd_src * cos(theta)`
    Wait: check sign! If an obstacle is straight ahead `(0, +10m)` at `0°`, and camera rotates `+90°` RIGHT
    (clockwise from top-down), that obstacle is now to the player's LEFT `(-10m, 0)`!
    Check formula with `theta = +90°` (`cos=0, sin=1`):
      `lat_dst = 0 - 10*(1) = -10m`, `fwd_dst = 0 + 10*(0) = 0m` -> EXACT MATCH!
    So to transform a sector recorded at angle `+alpha` back into the final `360°` (`0°`) frame,
    we rotate by `theta_rem = 360° - alpha` (equivalent to `-alpha` clockwise)!
    """
    uh, uw = mask.shape
    cx = (0.0 + lat_half) / res_m - 0.5
    cy = (fwd_max - 0.0) / res_m - 0.5
    # In image coords `(x = lat right, y = -fwd down)`:
    # Moving world obstacle from `0°` to `-90°` left when spinning right (`+90°`) is COUNTER-CLOCKWISE in image!
    # `cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)` rotates COUNTER-CLOCKWISE for positive `angle_deg`!
    M = cv2.getRotationMatrix2D((cx, cy), float(deg_ccw_in_world), 1.0)
    rot = cv2.warpAffine(mask.astype(np.uint8) * 255, M, (uw, uh), flags=cv2.INTER_NEAREST, borderValue=0)
    return rot >= 128


# ---------------------------------------------------------------------------
# Visual Loop-Closure Detector (`t_360` via Background NCC)
# ---------------------------------------------------------------------------
def _extract_bg_descriptor(bgr: np.ndarray) -> np.ndarray:
    """
    Compact normalized grayscale background descriptor (`128x72`), strictly masking out:
      - Bottom-left GTA minimap (`x < 0.27, y > 0.68`)
      - Center player body (`0.36 < x < 0.64, y > 0.42`)
      - Top 5% HUD / compass bar
    So visual NCC locks 100% onto static architecture, buildings, and distant horizon!
    """
    g = cv2.cvtColor(cv2.resize(bgr, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = np.ones((72, 128), dtype=bool)
    mask[:4, :] = False
    mask[int(72 * 0.68) :, : int(128 * 0.27)] = False
    mask[int(72 * 0.42) :, int(128 * 0.36) : int(128 * 0.64)] = False
    v = g[mask]
    v = v - float(v.mean())
    n = float(np.linalg.norm(v))
    return (v / max(n, 1e-6)).astype(np.float32)


def detect_loop_closure_360(
    video_path: pathlib.Path,
    spin_start_sec: float = 0.8,
    spin_end_sec: Optional[float] = None,
    sample_hz: float = 10.0,
) -> Dict[str, Any]:
    """
    Scan video at `sample_hz` to find the exact `360°` loop-closure timestamp `t_360`:
      1. Compute visual NCC against `t = spin_start_sec` (`0°` reference).
      2. Require crossing the opposite hemisphere (`180°` valley: min NCC < 0.55 at least `2.0s` after start).
      3. Find global peak NCC after the `180°` valley -> exact `t_360`!
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total_f / max(fps, 1.0)
    t_end = min(dur, spin_end_sec) if spin_end_sec is not None else dur
    step = max(1, int(round(fps / sample_hz)))

    times: List[float] = []
    descs: List[np.ndarray] = []
    fi = 0
    while fi < total_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok:
            break
        t = fi / fps
        if t > t_end + 0.05:
            break
        times.append(t)
        descs.append(_extract_bg_descriptor(bgr))
        fi += step
    cap.release()

    if len(times) < 8:
        raise RuntimeError(f"Video too short for 360 loop closure: {len(times)} sampled frames")

    t_arr = np.asarray(times, dtype=np.float64)
    idx0 = int(np.argmin(np.abs(t_arr - spin_start_sec)))
    d0 = descs[idx0]
    ncc = np.array([float(np.dot(d0, d)) for d in descs], dtype=np.float64)

    # Search for 180° trough (at least 1.5s after `t0`, at least 1.5s before end)
    after_start = np.where(t_arr >= t_arr[idx0] + 1.5)[0]
    if len(after_start) < 4:
        trough_i = min(len(t_arr) - 2, idx0 + len(t_arr) // 2)
    else:
        # Look for trough in first 75% of spin
        mid_end = max(after_start[0] + 2, int(idx0 + 0.75 * (len(t_arr) - idx0)))
        trough_cand = after_start[after_start <= mid_end]
        trough_i = int(trough_cand[int(np.argmin(ncc[trough_cand]))])

    # Search for 360° return peak AFTER trough + 1.5s!
    ret_cand = np.where(t_arr >= t_arr[trough_i] + 1.5)[0]
    if len(ret_cand) == 0:
        ret_cand = np.arange(min(len(t_arr) - 1, trough_i + 1), len(t_arr))
    best_rel = int(np.argmax(ncc[ret_cand]))
    idx360 = int(ret_cand[best_rel])

    t0 = float(t_arr[idx0])
    t180 = float(t_arr[trough_i])
    t360 = float(t_arr[idx360])
    dt_360 = max(0.5, t360 - t0)
    return {
        "fps": fps,
        "durationSec": round(dur, 3),
        "t0Sec": round(t0, 3),
        "t180Sec": round(t180, 3),
        "t360Sec": round(t360, 3),
        "dt360Sec": round(dt_360, 3),
        "trueYawRadPerSec": round((2.0 * math.pi) / dt_360, 5),
        "nccAt180": round(float(ncc[trough_i]), 4),
        "nccAt360": round(float(ncc[idx360]), 4),
        "loopClosedConfident": bool(float(ncc[idx360]) >= 0.72 and float(ncc[trough_i]) < 0.55),
        "times": [round(float(x), 3) for x in t_arr],
        "nccCurve": [round(float(x), 4) for x in ncc],
    }


# ---------------------------------------------------------------------------
# Mode 1: `--capture` (Clean Standing 360° Spin at Read-Only Slot 6)
# ---------------------------------------------------------------------------
class HighRateBEVSampler:
    """BEV V3.7 background `>= 25 Hz` non-blocking BEV grid sampler (`GET /api/v3/bev25cm?slim=1`).
    Decouples high-rate `bev_grids.jsonl` capture (`33-45 ms` cadence!) from slow `/api/frame.jpg` / NCC checks,
    deduplicating identical `timestampSec` snapshots while preserving exact monotonic `tRelSec` alignment with `clip.mp4`.
    """

    def __init__(self, base_url: str, t_rec_start: float, target_hz: float = 28.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.t_rec_start = t_rec_start
        self.period_sec = 1.0 / max(5.0, min(50.0, target_hz))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._phase = "pre_hold"
        self._cmd_rx = 0.0
        self._records: List[Dict[str, Any]] = []
        self._latest: Optional[Dict[str, Any]] = None
        self._last_ts: float = -1.0
        self._thread = threading.Thread(target=self._run, name="bev-25hz-sampler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def set_phase(self, phase: str, cmd_rx: float = 0.0) -> None:
        with self._lock:
            self._phase = phase
            self._cmd_rx = cmd_rx

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._latest

    def attach_ncc_or_motion(self, **extra: Any) -> None:
        with self._lock:
            if self._records:
                for k, v in extra.items():
                    self._records[-1][k] = v

    def stop(self) -> List[Dict[str, Any]]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        with self._lock:
            return list(self._records)

    def _run(self) -> None:
        url = f"{self.base_url}/api/v3/bev25cm?slim=1"
        while not self._stop.is_set():
            t0 = time.monotonic()
            st_b, b_obj = _http_json(url, method="GET", timeout=0.6)
            if st_b == 200 and b_obj.get("ok"):
                ts = _safe_float(b_obj.get("timestampSec"), -1.0)
                t_rel = round(time.monotonic() - self.t_rec_start, 3)
                with self._lock:
                    phase_now = self._phase
                    rx_now = self._cmd_rx
                # Record whenever BEV produced a fresh frame (or at least every 0.12s during identical frames)
                if ts <= 0.0 or ts != self._last_ts or (not self._records) or (t_rel - _safe_float(self._records[-1].get("tRelSec"), 0.0) >= 0.12):
                    self._last_ts = ts
                    b_obj["tRelSec"] = t_rel
                    b_obj["wallTs"] = round(time.time(), 3)
                    b_obj["phase"] = phase_now
                    b_obj["cmdRx"] = round(rx_now, 3)
                    with self._lock:
                        self._records.append(b_obj)
                        self._latest = b_obj
            dt_rem = self.period_sec - (time.monotonic() - t0)
            if dt_rem > 0.002:
                self._stop.wait(dt_rem)


def run_capture(args: argparse.Namespace) -> Dict[str, Any]:
    slot = int(args.slot)
    if slot not in ALLOWED_SLOTS:
        raise ValueError(f"FORBIDDEN save slot {slot}! Only read-only AI Slots {ALLOWED_SLOTS} are allowed.")

    base_url = args.base_url.rstrip("/")
    out_dir = pathlib.Path(args.out_dir).resolve()
    if "v40_sprint_dataset" in out_dir.as_posix().lower() or "ps5aistudio_datasets" in out_dir.as_posix().lower():
        raise ValueError(f"REFUSING to write fixture inside training dataset directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames_10hz"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 1) Stop AI cleanly & release controls
    for ep, body in (
        ("/api/action", {"action": "stop_ai"}),
        ("/api/v3/fsm/stop", {}),
        ("/api/control/release", {}),
    ):
        _http_json(f"{base_url}{ep}", method="POST", body=body, timeout=4.0)
    time.sleep(0.4)

    # 2) Read-only load AI Slot 6 (via hardened `epoch_scoreboard_runner._load_ai_slot_with_verify`)
    if not args.skip_load:
        import epoch_scoreboard_runner as esr  # noqa: E402
        print(f"[spawn360] Read-only loading AI Slot {slot} (NEVER saves!)...", flush=True)
        esr._load_ai_slot_with_verify(base_url, slot, epoch_id=999)
        for ep, body in (("/api/action", {"action": "stop_ai"}), ("/api/v3/fsm/stop", {}), ("/api/control/release", {})):
            _http_json(f"{base_url}{ep}", method="POST", body=body, timeout=4.0)
        time.sleep(1.0)

    # Verify settled real gameplay (`on_foot`, NOT crane/loading/black/cutscene! Require 4 consecutive clean frames!)
    print("[spawn360] Waiting for clean on_foot gameplay (non-loading, non-black, minimap present)...", flush=True)
    t_wait0 = time.monotonic()
    v3_st: Dict[str, Any] = {}
    clean_streak = 0
    while time.monotonic() - t_wait0 < 55.0:
        st_s, v3_st = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=3.0)
        ok_now = False
        if st_s == 200:
            s1 = str(v3_st.get("s1State") or "")
            ocr = str(v3_st.get("ocrText") or "")
            is_load = ("loading" in s1.lower()) or ("提示" in ocr) or ("載入" in ocr) or ("專注" in ocr)
            jpg = _http_bytes(f"{base_url}/api/frame.jpg", timeout=1.5)
            luma = 0.0
            mm_edge = 0.0
            if jpg:
                arr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if arr is not None and arr.size > 0:
                    luma = float(arr.mean())
                    h_a, w_a = arr.shape[:2]
                    # Bottom-left GTA minimap rectangle has crisp border/road edges ONLY in active gameplay!
                    mm_crop = arr[int(h_a * 0.76) : int(h_a * 0.95), int(w_a * 0.04) : int(w_a * 0.21)]
                    mm_edge = float(cv2.Canny(mm_crop, 40, 120).mean())
            if s1 == "on_foot" and (not is_load) and luma >= 28.0 and mm_edge >= 8.0:
                ok_now = True
        clean_streak = (clean_streak + 1) if ok_now else 0
        if clean_streak >= 6:
            break
        time.sleep(0.5)
    if v3_st.get("aiRunning"):
        _http_json(f"{base_url}/api/action", method="POST", body={"action": "stop_ai"}, timeout=3.0)
        time.sleep(0.5)
    # Give post-spawn lean-on-car animation time to finish & camera to unlock completely!
    time.sleep(2.5)
    print(f"[spawn360] Settled state: s1State={v3_st.get('s1State')} aiRunning={v3_st.get('aiRunning')} bevSubVersion={(v3_st.get('bev25cm') or {}).get('bevSubVersion')}", flush=True)

    # 3) Start native clip recording (`fps=60`, `sampleMode="audit"`)
    rx_cmd = float(args.rx)
    pre_hold = float(args.pre_hold_sec)
    spin_sec = float(args.spin_sec)
    post_hold = float(args.post_hold_sec)
    total_rec_sec = pre_hold + spin_sec + post_hold + 3.0

    label = f"spawn360_slot{slot}_{int(time.time())}"
    st_rec, res_rec = _http_json(
        f"{base_url}/api/v3/clip/record",
        method="POST",
        body={
            "durationSec": float(total_rec_sec),
            "fps": 60,
            "label": label,
            "sampleMode": "audit",
            "stepMode": False,
        },
        timeout=5.0,
    )
    if st_rec != 200 or not res_rec.get("ok"):
        raise RuntimeError(f"Failed to start native clip recording ({st_rec}): {res_rec}")
    clip_path_hint = str(res_rec.get("clipPath") or "")
    print(f"[spawn360] Recording started ({label}): {clip_path_hint}", flush=True)

    t_rec_start = time.monotonic()
    sampler = HighRateBEVSampler(base_url, t_rec_start, target_hz=28.0)
    sampler.start()
    bev_records: List[Dict[str, Any]] = []
    ref_desc: Optional[np.ndarray] = None

    def _poll_bev_grid(phase: str, rx_now: float) -> Optional[Dict[str, Any]]:
        nonlocal ref_desc
        sampler.set_phase(phase, cmd_rx=rx_now)
        rec = sampler.latest()
        if rec is None:
            time.sleep(0.04)
            rec = sampler.latest()
        # Live NCC monitor via `/api/frame.jpg` (runs on main thread; NEVER throttles 28 Hz BEV sampler!)
        jpg = _http_bytes(f"{base_url}/api/frame.jpg", timeout=1.0)
        if jpg:
            arr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is not None:
                desc = _extract_bg_descriptor(arr)
                if ref_desc is None and phase == "pre_hold":
                    ref_desc = desc
                if ref_desc is not None:
                    ncc_v = round(float(np.dot(ref_desc, desc)), 4)
                    sampler.attach_ncc_or_motion(liveNccVs0=ncc_v)
                    if rec is not None:
                        rec = dict(rec)
                        rec["liveNccVs0"] = ncc_v
        return rec

    try:
        # Phase A: `pre_hold` (`0°` static baseline)
        print(f"[spawn360] Phase 1/3: Static 0° baseline ({pre_hold:.1f}s)...", flush=True)
        _http_json(f"{base_url}/api/control/release", method="POST", body={}, timeout=2.0)
        t_p1_end = time.monotonic() + pre_hold
        while time.monotonic() < t_p1_end:
            _poll_bev_grid("pre_hold", 0.0)
            time.sleep(0.18)

        # Phase B: Smooth, continuous hardware-timed 60Hz pure-camera-rotation 360° spin (ZERO walking!)
        # Single continuous `/api/control` step eliminates polling-gap speed stutter; auto-releases +0.8s after 360° return!
        t_spin_start_rel = time.monotonic() - t_rec_start
        cmd_dur = min(15.0, spin_sec)
        print(f"[spawn360] Phase 2/3: Continuous 60Hz standing 360° spin (rx={rx_cmd:+.2f}, max {cmd_dur:.1f}s, ZERO walking)...", flush=True)
        _http_json(
            f"{base_url}/api/control",
            method="POST",
            body={"rx": rx_cmd, "ry": 0.0, "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0, "duration": round(cmd_dur, 3)},
            timeout=2.0,
        )
        t_spin_end = time.monotonic() + cmd_dur
        passed_180 = False
        closed_at: Optional[float] = None
        while time.monotonic() < t_spin_end:
            rec = _poll_bev_grid("spin", rx_cmd)
            if rec and "liveNccVs0" in rec:
                el = rec["tRelSec"] - t_spin_start_rel
                if rec["liveNccVs0"] < 0.45 and el >= 1.8:
                    passed_180 = True
                if passed_180 and el >= 4.0 and rec["liveNccVs0"] >= 0.78 and closed_at is None:
                    closed_at = time.monotonic()
                    print(f"  [LIVE 360° LOOP CLOSURE DETECTED @ t={rec['tRelSec']:.2f}s (dt={el:.2f}s, NCC={rec['liveNccVs0']:+.3f})! Holding +0.8s margin...]", flush=True)
                if len(bev_records) % 4 == 0:
                    print(
                        f"  t={rec['tRelSec']:5.2f}s | liveNCC={rec['liveNccVs0']:+.3f} (past180={passed_180})"
                        f" | flowYaw={rec.get('flowYawRate', 0.0):+.3f} | st={(rec.get('bev25cm') or {}).get('staticCells', 0)}",
                        flush=True,
                    )
                if closed_at is not None and (time.monotonic() - closed_at) >= 0.8:
                    break
            time.sleep(0.16)
        _http_json(f"{base_url}/api/control/release", method="POST", body={}, timeout=2.0)
        t_spin_end_rel = time.monotonic() - t_rec_start

        # Phase C: Hold still `post_hold` (`rx = 0`)
        print(f"[spawn360] Phase 3/3: Hold still ({post_hold:.1f}s) & finalize...", flush=True)
        _http_json(f"{base_url}/api/control/release", method="POST", body={}, timeout=2.0)
        t_p3_end = time.monotonic() + post_hold
        while time.monotonic() < t_p3_end:
            _poll_bev_grid("post_hold", 0.0)
            time.sleep(0.18)
    finally:
        bev_records = sampler.stop()
        _http_json(f"{base_url}/api/control/release", method="POST", body={}, timeout=2.0)

    # 4) Stop native recording & wait for finalized clip files
    st_stop, res_stop = _http_json(f"{base_url}/api/v3/clip/stop", method="POST", body={}, timeout=8.0)
    final_clip_path = str(res_stop.get("clipPath") or clip_path_hint)
    for _ in range(25):
        st_cs, cs = _http_json(f"{base_url}/api/v3/clip/status", method="GET", timeout=3.0)
        if st_cs == 200:
            if cs.get("lastClipPath"):
                final_clip_path = str(cs["lastClipPath"])
            if not cs.get("recording") and not cs.get("isRecording"):
                break
        time.sleep(0.3)

    src_mp4 = pathlib.Path(final_clip_path)
    if src_mp4.is_dir():
        src_dir = src_mp4
        src_mp4 = src_dir / "clip.mp4"
    else:
        src_dir = src_mp4.parent
    src_telem = src_dir / "telemetry.jsonl"
    if not src_mp4.exists():
        raise RuntimeError(f"Recorded clip.mp4 not found at {src_mp4} (stop resp={res_stop})")

    # 5) Copy permanent fixture artifacts (`clip.mp4`, `telemetry.jsonl`, `bev_grids.jsonl`, `frames_10hz/`)
    dst_mp4 = out_dir / "clip.mp4"
    dst_telem = out_dir / "telemetry.jsonl"
    dst_grids = out_dir / "bev_grids.jsonl"
    shutil.copy2(src_mp4, dst_mp4)
    if src_telem.exists():
        shutil.copy2(src_telem, dst_telem)
    # Clean up temporary native clip dir so we leave zero clutter in `clips_native/`!
    if "spawn360_slot" in src_dir.name and src_dir.parent.name == "clips_native":
        shutil.rmtree(src_dir, ignore_errors=True)
    with open(dst_grids, "w", encoding="utf-8") as f:
        for r in bev_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Extract 10 Hz 720p frames for <5s offline Swift Metal replay!
    for old_jpg in frames_dir.glob("frame_*.jpg"):
        old_jpg.unlink()
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(dst_mp4),
            "-vf", "fps=10,scale=1280:720", "-q:v", "2",
            str(frames_dir / "frame_%04d.jpg"),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    extracted = sorted(frames_dir.glob("frame_*.jpg"))
    # Build `frames_10hz/index.json` aligning every 10 Hz frame to nearest `telemetry.jsonl` row for Swift offline replay!
    telem_rows: List[Dict[str, Any]] = []
    if dst_telem.exists():
        telem_rows = [json.loads(l) for l in open(dst_telem, encoding="utf-8") if l.strip()]
    ts_t: List[float] = []
    if telem_rows:
        raw_ts = [_safe_float(r.get("t", r.get("tSec", r.get("timestampSec"))), i / 60.0) for i, r in enumerate(telem_rows)]
        t0_t = raw_ts[0] if raw_ts[0] > 1e6 else 0.0
        ts_t = [x - t0_t for x in raw_ts]
    frame_index: List[Dict[str, Any]] = []
    for idx_f, jpg_p in enumerate(extracted):
        t_f = round(idx_f * 0.1, 3)
        entry: Dict[str, Any] = {"frame": jpg_p.name, "tSec": t_f, "rx": 0.0, "flowYawRate": 0.0, "egoSpeed": 0.0, "s1State": "on_foot"}
        if telem_rows and ts_t:
            ri = int(np.argmin(np.abs(np.asarray(ts_t) - t_f)))
            r = telem_rows[ri]
            act = r.get("appliedAction") if isinstance(r.get("appliedAction"), dict) else {}
            entry["rx"] = _safe_float(act.get("rx"), rx_cmd if (t_spin_start_rel <= t_f <= t_spin_end_rel) else 0.0)
            entry["flowYawRate"] = _safe_float(r.get("flowYawRate"))
            entry["egoSpeed"] = _safe_float(r.get("egoSpeed"))
            entry["s1State"] = str(r.get("s1State") or "on_foot")
        else:
            entry["rx"] = rx_cmd if (t_spin_start_rel <= t_f <= t_spin_end_rel) else 0.0
        frame_index.append(entry)
    (frames_dir / "index.json").write_text(json.dumps({"fps": 10.0, "frames": frame_index}, indent=2), encoding="utf-8")

    meta = {
        "schemaVersion": 1,
        "slot": slot,
        "rxCmd": rx_cmd,
        "preHoldSec": pre_hold,
        "spinStartRelSec": round(t_spin_start_rel, 3),
        "spinEndRelSec": round(t_spin_end_rel, 3),
        "postHoldSec": post_hold,
        "nativeClipDir": str(src_dir),
        "frames10HzCount": len(extracted),
        "bevGridSamples": len(bev_records),
        "capturedAtEpoch": round(time.time(), 2),
    }
    (out_dir / "capture_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[spawn360] Fixture saved to {out_dir} ({len(extracted)} 10Hz frames, {len(bev_records)} BEV grid snapshots)!", flush=True)

    # Immediately run `--verify` on the freshly captured fixture!
    return run_verify(out_dir, replay_grids=None)


# ---------------------------------------------------------------------------
# Mode 2: `--verify <dir>` (Visual + Quantitative 360° 3D Map Audit Sheet!)
# ---------------------------------------------------------------------------
def _render_uniform_map_rgb(
    u_grid: np.ndarray,
    u_par: np.ndarray,
    fwd_min: float = -12.0,
    fwd_max: float = 32.0,
    lat_half: float = 12.0,
    res_m: float = 0.25,
    out_w: int = 440,
    out_h: int = 760,
    title: str = "FINAL 360° ACCUMULATED 3D OCCUPANCY MAP",
) -> np.ndarray:
    """Render uniform `[-12..+32m] x [+-12m]` map with exact `#2166` color scheme (BGR!)."""
    uh, uw = u_grid.shape
    canvas = np.full((uh, uw, 3), (20, 24, 32), dtype=np.uint8)

    # Color coding per `#2166` (OpenCV BGR!):
    # Green = road (1..49), Red = static wall/car (50..99, 200..219), Magenta = parallax (par_mask / 245..255),
    # Cyan = low curb (220..229), Yellow = dynamic (100..149), Sky-blue = overhead (230..244), Blue = water (150..199)
    canvas[(u_grid >= 1) & (u_grid <= 49)] = (48, 128, 56)      # Road (emerald green)
    canvas[(u_grid >= 150) & (u_grid <= 199)] = (195, 110, 35)  # Water (deep blue)
    canvas[(u_grid >= 230) & (u_grid <= 244)] = (210, 145, 55)  # Overhead >2.1m (sky blue)
    canvas[(u_grid >= 200) & (u_grid <= 219)] = (55, 48, 165)   # Minimap building prior (dark red)
    canvas[(u_grid >= 50) & (u_grid <= 99)] = (52, 62, 248)     # Static 3D wall/car (vivid red)
    canvas[(u_grid >= 220) & (u_grid <= 229)] = (240, 225, 65)  # Low curb (cyan)
    canvas[(u_grid >= 100) & (u_grid <= 149)] = (45, 225, 255)  # Dynamic (yellow)
    canvas[u_par] = (235, 65, 255)                               # Parallax / L5 (vivid magenta!)

    # Scale cleanly maintaining metric aspect ratio (`24m W : 44m H`)
    pad_t, pad_b, pad_lr = 34, 26, 20
    avail_w = out_w - 2 * pad_lr
    avail_h = out_h - pad_t - pad_b
    scale = min(avail_w / float(uw), avail_h / float(uh))
    mw, mh = int(round(uw * scale)), int(round(uh * scale))
    map_img = cv2.resize(canvas, (mw, mh), interpolation=cv2.INTER_NEAREST)

    def m_to_px(lat_m: float, fwd_m: float) -> Tuple[int, int]:
        px = int(round(((lat_m + lat_half) / (2.0 * lat_half)) * (mw - 1)))
        py = int(round(((fwd_max - fwd_m) / (fwd_max - fwd_min)) * (mh - 1)))
        return max(0, min(mw - 1, px)), max(0, min(mh - 1, py))

    # Draw subtle metric grid lines & range labels (`-12, -4, 0, +8, +16, +24, +32m`)
    for fm in (-8.0, -4.0, 0.0, 8.0, 16.0, 24.0):
        p0, p1 = m_to_px(-lat_half, fm), m_to_px(lat_half, fm)
        col = (120, 190, 240) if abs(fm - 8.0) < 0.1 or abs(fm + 4.0) < 0.1 else (48, 58, 72)
        cv2.line(map_img, p0, p1, col, 1, cv2.LINE_AA)
        cv2.putText(map_img, f"{fm:+.0f}m", (4, max(11, p0[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 205, 230), 1, cv2.LINE_AA)
    for lm in (-6.0, 0.0, 6.0):
        p0, p1 = m_to_px(lm, fwd_max), m_to_px(lm, fwd_min)
        col = (95, 130, 165) if abs(lm) == 6.0 else (45, 56, 70)
        cv2.line(map_img, p0, p1, col, 1, cv2.LINE_AA)

    # 0° Camera FOV wedge (`68°` HFOV from ego origin)
    p_ego = m_to_px(0.0, 0.0)
    p_fl = m_to_px(-12.0, 12.0 / math.tan(math.radians(34.0)))
    p_fr = m_to_px(+12.0, 12.0 / math.tan(math.radians(34.0)))
    cv2.line(map_img, p_ego, p_fl, (140, 225, 255), 1, cv2.LINE_AA)
    cv2.line(map_img, p_ego, p_fr, (140, 225, 255), 1, cv2.LINE_AA)

    # Ego player marker at `(0, 0)` with forward arrow!
    cv2.circle(map_img, p_ego, 6, (255, 255, 255), -1)
    cv2.circle(map_img, p_ego, 6, (40, 220, 120), 2)
    p_arr = m_to_px(0.0, 3.0)
    cv2.arrowedLine(map_img, p_ego, p_arr, (120, 255, 180), 2, cv2.LINE_AA, tipLength=0.35)

    panel = np.full((out_h, out_w, 3), (14, 18, 25), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (out_w, 30), (24, 34, 48), -1)
    cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 248, 255), 2, cv2.LINE_AA)
    x0 = (out_w - mw) // 2
    y0 = pad_t + (avail_h - mh) // 2
    panel[y0 : y0 + mh, x0 : x0 + mw] = map_img
    cv2.rectangle(panel, (x0 - 1, y0 - 1), (x0 + mw, y0 + mh), (85, 110, 138), 1)
    cv2.putText(panel, "Grn=Road | Red=Static | Mag=Parallax | Cyn=Curb | Yel=Dyn", (10, out_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 205, 228), 1, cv2.LINE_AA)
    return panel


def _render_loop_closure_overlay(
    mask0: np.ndarray,
    mask360: np.ndarray,
    iou_exact: float,
    iou_tol1: float,
    out_w: int = 330,
    out_h: int = 440,
) -> np.ndarray:
    """Render `0° vs 360°` Loop-Closure Overlay (Green=Matched, Red=0° Only/Lost, Cyan=360° Only/Shift)."""
    # Crop forward half `[0..+24m] x [-12..+12m]` where 0° camera looked
    uh, uw = mask0.shape  # 176 x 96 for [-12..+32m] @ 0.25m -> fwd=0 is row 128, fwd=24 is row 32
    r0, r1 = max(0, uh - int(round((24.0 - (-12.0)) / 0.25))), min(uh, uh - int(round((0.0 - (-12.0)) / 0.25)))
    m0 = mask0[r0:r1, :]
    m3 = mask360[r0:r1, :]
    k3 = np.ones((3, 3), np.uint8)
    m0_d = cv2.dilate(m0.astype(np.uint8), k3) > 0
    m3_d = cv2.dilate(m3.astype(np.uint8), k3) > 0

    ov = np.full((m0.shape[0], m0.shape[1], 3), (18, 22, 30), dtype=np.uint8)
    matched = (m0 & m3_d) | (m3 & m0_d)
    only0 = m0 & (~m3_d)
    only360 = m3 & (~m0_d)
    ov[only0] = (55, 65, 250)       # Red: 0° only (lost/drifted!)
    ov[only360] = (245, 205, 55)    # Cyan: 360° only (new/shifted)
    ov[matched] = (75, 240, 125)    # Green: matched loop closure!

    pad_t, pad_b = 32, 54
    avail_w = out_w - 20
    avail_h = out_h - pad_t - pad_b
    sc = min(avail_w / float(ov.shape[1]), avail_h / float(ov.shape[0]))
    mw, mh = int(round(ov.shape[1] * sc)), int(round(ov.shape[0] * sc))
    img = cv2.resize(ov, (mw, mh), interpolation=cv2.INTER_NEAREST)

    panel = np.full((out_h, out_w, 3), (14, 18, 25), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (out_w, 28), (24, 40, 34), -1)
    cv2.putText(panel, "0° vs 360° LOOP-CLOSURE OVERLAY", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 250, 180), 2, cv2.LINE_AA)
    x0 = (out_w - mw) // 2
    y0 = pad_t + (avail_h - mh) // 2
    panel[y0 : y0 + mh, x0 : x0 + mw] = img
    cv2.rectangle(panel, (x0 - 1, y0 - 1), (x0 + mw, y0 + mh), (80, 110, 130), 1)
    cv2.putText(panel, f"Exact IoU: {iou_exact*100:4.1f}%  |  +-1c IoU: {iou_tol1*100:4.1f}%", (10, out_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (225, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "Green=Match | Red=0° Lost | Cyan=360° Shift", (10, out_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 205, 225), 1, cv2.LINE_AA)
    return panel


def run_verify(
    fixture_dir: pathlib.Path,
    replay_grids: Optional[pathlib.Path] = None,
    out_sheet: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    fixture_dir = fixture_dir.resolve()
    mp4 = fixture_dir / "clip.mp4"
    telem_p = fixture_dir / "telemetry.jsonl"
    meta_p = fixture_dir / "capture_meta.json"
    grids_p = replay_grids.resolve() if replay_grids is not None else (fixture_dir / "bev_grids.jsonl")

    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    t_spin_start = _safe_float(meta.get("spinStartRelSec"), 0.8)
    t_spin_end = meta.get("spinEndRelSec")
    rx_nominal = _safe_float(meta.get("rxCmd"), 0.28)

    # 1) Exact 360° loop-closure detection on `clip.mp4`
    lc = detect_loop_closure_360(mp4, spin_start_sec=t_spin_start, spin_end_sec=t_spin_end)
    t0, t360, dt360 = lc["t0Sec"], lc["t360Sec"], lc["dt360Sec"]
    true_yaw_rps = lc["trueYawRadPerSec"]

    # 2) Telemetry yaw integration & GPU latency audit
    rows: List[Dict[str, Any]] = []
    if telem_p.exists():
        rows = [json.loads(l) for l in open(telem_p, encoding="utf-8") if l.strip()]

    gpu_ms_list: List[float] = []
    overhead_list: List[int] = []
    flow_yaw_int = 0.0
    rstick_yaw_int = 0.0
    rstick_raw_int = 0.0
    n_spin_rows = 0
    if rows:
        # Align telemetry timestamps to `[0..dur]`
        ts_raw = [_safe_float(r.get("t", r.get("tSec", r.get("timestampSec"))), i / max(lc["fps"], 1.0)) for i, r in enumerate(rows)]
        t_base = ts_raw[0] if ts_raw and ts_raw[0] > 1e6 else 0.0
        ts_rel = [x - t_base for x in ts_raw]
        for i, r in enumerate(rows):
            b = r.get("bev25cm") if isinstance(r.get("bev25cm"), dict) else {}
            if b.get("bevGpuMs") is not None:
                gpu_ms_list.append(_safe_float(b.get("bevGpuMs")))
            if b.get("overheadCells") is not None:
                overhead_list.append(int(b.get("overheadCells") or 0))
            t_cur = ts_rel[i]
            if t0 <= t_cur <= t360 and i > 0:
                dt_i = max(0.0, min(0.25, ts_rel[i] - ts_rel[i - 1]))
                fy = _safe_float(r.get("flowYawRate"))
                act = r.get("appliedAction") if isinstance(r.get("appliedAction"), dict) else {}
                rx_i = _safe_float(act.get("rx"), rx_nominal)
                # Swift BEV uses `flowYawRadSScale = 0.85` (driving) or `rStickYawRate` (`rx * 2.1 rad/s` default)
                flow_yaw_int += abs(fy) * 0.85 * dt_i
                rstick_raw_int += abs(rx_i) * dt_i
                # Check if Swift telemetry logs explicit `rStickYawRate` or `yawRateRadS`
                rs_rate = _safe_float(r.get("rStickYawRate", b.get("rStickYawRate")), abs(rx_i) * 2.10)
                rstick_yaw_int += abs(rs_rate) * dt_i
                n_spin_rows += 1

    flow_yaw_err_pct = abs(flow_yaw_int - 2.0 * math.pi) / (2.0 * math.pi) * 100.0 if n_spin_rows > 0 else 100.0
    rstick_yaw_err_pct = abs(rstick_yaw_int - 2.0 * math.pi) / (2.0 * math.pi) * 100.0 if n_spin_rows > 0 else 100.0
    # Best empirical rad/s per unit `rx`!
    mean_abs_rx = (rstick_raw_int / dt360) if (n_spin_rows > 0 and dt360 > 0) else abs(rx_nominal)
    emp_rad_per_s_per_rx = true_yaw_rps / max(mean_abs_rx, 1e-4)

    # 3) Load BEV grid snapshots (`bev_grids.jsonl` OR Swift offline replay file)
    is_replay = replay_grids is not None
    decoded_grids: List[Dict[str, Any]] = []
    replay_gpu_ms_list: List[float] = []
    replay_ovh_list: List[int] = []
    if grids_p.exists():
        txt = grids_p.read_text(encoding="utf-8").strip()
        if txt.startswith("{") and "\n" not in txt.splitlines()[0] and txt.endswith("}"):
            try:
                single = json.loads(txt)
                if isinstance(single, dict) and ("grids" in single and isinstance(single["grids"], list)):
                    raw_recs = single["grids"]
                elif isinstance(single, dict):
                    raw_recs = [single]
                else:
                    raw_recs = []
            except Exception:
                raw_recs = [json.loads(l) for l in txt.splitlines() if l.strip()]
        else:
            raw_recs = [json.loads(l) for l in txt.splitlines() if l.strip()]
        for rec in raw_recs:
            dec = decode_bev_grid_record(rec)
            if dec is not None:
                decoded_grids.append(dec)
                if dec["snap"].get("bevGpuMs") is not None:
                    replay_gpu_ms_list.append(_safe_float(dec["snap"].get("bevGpuMs")))
                if dec["snap"].get("overheadCells") is not None:
                    replay_ovh_list.append(int(dec["snap"].get("overheadCells") or 0))

    # Prefer replay's real GPU ms & overhead cells (skip frame 0 cold shader compile for P50/P95 if >=10 frames!)
    if is_replay and replay_gpu_ms_list:
        gpu_ms_list = replay_gpu_ms_list[1:] if len(replay_gpu_ms_list) >= 10 else replay_gpu_ms_list
    elif not gpu_ms_list and replay_gpu_ms_list:
        gpu_ms_list = replay_gpu_ms_list
    if is_replay and replay_ovh_list:
        overhead_list = replay_ovh_list
    elif not overhead_list and replay_ovh_list:
        overhead_list = replay_ovh_list

    # Detect whether grids supply real `cumulativeYawDeg` (BEV V3.6 1-DOF Pinhole Visual Gyro!)
    def _nearest_grid(t_q: float) -> Optional[Dict[str, Any]]:
        if not decoded_grids:
            return None
        return min(decoded_grids, key=lambda d: abs(d["t"] - t_q))

    has_visual_gyro = False
    visual_gyro_delta_deg: Optional[float] = None
    visual_gyro_yaw_err_pct: Optional[float] = None
    cum_yaw_0: float = 0.0
    cum_yaw_360: float = 360.0

    g_at_t0 = _nearest_grid(t0)
    g_at_t360 = _nearest_grid(t360)
    if (
        g_at_t0 is not None
        and g_at_t360 is not None
        and g_at_t0["snap"].get("cumulativeYawDeg") is not None
        and g_at_t360["snap"].get("cumulativeYawDeg") is not None
    ):
        cy0 = _safe_float(g_at_t0["snap"].get("cumulativeYawDeg"))
        cy360 = _safe_float(g_at_t360["snap"].get("cumulativeYawDeg"))
        if abs(cy360 - cy0) >= 45.0:
            has_visual_gyro = True
            cum_yaw_0 = cy0
            cum_yaw_360 = cy360
            visual_gyro_delta_deg = abs(cy360 - cy0)
            visual_gyro_yaw_err_pct = abs(visual_gyro_delta_deg - 360.0) / 360.0 * 100.0

    # Pick grids closest to 0°, 90°, 180°, 270°, 360° using TRUE `cumulativeYawDeg(t)` when available!
    angle_targets = [0.0, 90.0, 180.0, 270.0, 360.0]
    g_by_ang: Dict[float, Optional[Dict[str, Any]]] = {}
    angle_times: List[float] = []
    angle_actual_deg: Dict[float, float] = {}
    if has_visual_gyro:
        spin_grids = [d for d in decoded_grids if (t0 - 0.15) <= d["t"] <= (t360 + 0.15)]
        if not spin_grids:
            spin_grids = decoded_grids
        yaw_sign = 1.0 if (cum_yaw_360 - cum_yaw_0) >= 0.0 else -1.0
        for a in angle_targets:
            if a == 0.0:
                ga = g_at_t0
            elif a == 360.0:
                ga = g_at_t360
            else:
                tgt_cy = cum_yaw_0 + yaw_sign * a
                ga = min(spin_grids, key=lambda d: abs(_safe_float(d["snap"].get("cumulativeYawDeg")) - tgt_cy))
            g_by_ang[a] = ga
            angle_times.append(ga["t"] if ga is not None else (t0 + (a / 360.0) * dt360))
            angle_actual_deg[a] = abs(_safe_float(ga["snap"].get("cumulativeYawDeg")) - cum_yaw_0) if ga is not None else a
    else:
        angle_times = [t0 + (a / 360.0) * dt360 for a in angle_targets]
        for a, tq in zip(angle_targets, angle_times):
            g_by_ang[a] = _nearest_grid(tq)
            angle_actual_deg[a] = a

    g_final = g_by_ang[360.0] if g_by_ang[360.0] is not None else (decoded_grids[-1] if decoded_grids else None)
    g_start = g_by_ang[0.0] if g_by_ang[0.0] is not None else (decoded_grids[0] if decoded_grids else None)

    primary_yaw_err_pct = visual_gyro_yaw_err_pct if visual_gyro_yaw_err_pct is not None else min(flow_yaw_err_pct, rstick_yaw_err_pct)

    # 4) Compute Brutal Honest Quantitative Map Metrics (Retention within +-12m surround + full-grid, IoU, Asphalt FP!)
    u_final_grid = np.zeros((176, 96), dtype=np.uint8)
    u_final_par = np.zeros((176, 96), dtype=bool)
    u_start_mask = np.zeros((176, 96), dtype=bool)
    u_final_mask = np.zeros((176, 96), dtype=bool)
    sector_retention: Dict[str, Optional[float]] = {}
    sector_retention_full: Dict[str, Optional[float]] = {}
    sector_src_cells_12m: Dict[str, int] = {}
    iou_exact = 0.0
    iou_tol1 = 0.0
    open_asphalt_fp_pct = 0.0
    bev_subver = "no_grid_data"
    grid_shape_str = "none"
    rear_static_180 = 0
    rear_static_360 = 0
    retention_mean_full = 0.0

    if g_final is not None and g_start is not None:
        bev_subver = g_final["bevSubVersion"]
        grid_shape_str = f"{g_final['h']}x{g_final['w']}"
        if g_by_ang.get(180.0) is not None:
            rear_static_180 = int(g_by_ang[180.0]["snap"].get("rearStaticCells") or 0)
        rear_static_360 = int(g_final["snap"].get("rearStaticCells") or 0)
        u_final_grid, u_final_par = _grid_to_uniform_canvas(g_final)
        u_final_mask = _grid_static_mask(u_final_grid, u_final_par)
        u_start_g, u_start_p = _grid_to_uniform_canvas(g_start)
        u_start_mask = _grid_static_mask(u_start_g, u_start_p)

        # Dilated tolerance (`+-1` cell = `+-0.25m`) for realistic quantization margin
        k3 = np.ones((3, 3), np.uint8)
        u_final_dil = cv2.dilate(u_final_mask.astype(np.uint8), k3) > 0
        u_start_dil = cv2.dilate(u_start_mask.astype(np.uint8), k3) > 0

        # Loop-Closure IoU strictly in forward `0°` FOV (`fwd in [+1.0 .. +20.0m]`)
        uh, uw = u_final_mask.shape
        u_fwd = 32.0 - (np.arange(uh, dtype=np.float32) + 0.5) * 0.25
        u_lat = -12.0 + (np.arange(uw, dtype=np.float32) + 0.5) * 0.25
        r_dist = np.hypot(u_fwd[:, None], u_lat[None, :])
        fwd_fov = (u_fwd[:, None] >= 1.0) & (u_fwd[:, None] <= 20.0) & (np.abs(u_lat[None, :]) <= 0.65 * u_fwd[:, None])

        m0_f = u_start_mask & fwd_fov
        m3_f = u_final_mask & fwd_fov
        inter_ex = int((m0_f & m3_f).sum())
        union_ex = int((m0_f | m3_f).sum())
        iou_exact = (inter_ex / float(union_ex)) if union_ex > 0 else 0.0

        inter_t1 = int(((m0_f & u_final_dil) | (m3_f & u_start_dil)).sum())
        union_t1 = max(1, int((m0_f | m3_f).sum()))
        iou_tol1 = min(1.0, inter_t1 / float(union_t1)) if union_ex > 0 else 0.0

        # Multi-sector Spatial Retention (`0°, 90°, 180°, 270°` static cells rotated into final 360° frame!):
        #   - Primary (`within12m`): strictly inside persistent `+-12m` surround (`r <= 11.5m`, `fwd >= 1.5m`, inside FOV)
        #   - Secondary (`fullGrid`): full forward grid (`1.5..30m`) for 100% transparency!
        near_12m_fov = (u_fwd[:, None] >= 1.5) & (r_dist <= 11.5) & (np.abs(u_lat[None, :]) <= 0.60 * u_fwd[:, None])
        full_fov = (u_fwd[:, None] >= 1.5) & (u_fwd[:, None] <= 30.0) & (np.abs(u_lat[None, :]) <= 0.60 * u_fwd[:, None])
        ret_vals_12m: List[float] = []
        ret_vals_full: List[float] = []
        for ang in (0.0, 90.0, 180.0, 270.0):
            ga = g_by_ang[ang]
            if ga is None:
                sector_retention[f"ret_{int(ang)}deg_pct"] = None
                sector_retention_full[f"ret_{int(ang)}deg_pct"] = None
                sector_src_cells_12m[f"src_{int(ang)}deg_cells"] = 0
                continue
            ug_a, up_a = _grid_to_uniform_canvas(ga)
            ma_raw = _grid_static_mask(ug_a, up_a)
            # Rotate by exact remaining yaw angle back into the `360°` return frame!
            rot_deg = -(angle_actual_deg[ang] if not has_visual_gyro else (angle_actual_deg[ang] - (angle_actual_deg[360.0] - 360.0)))
            if ang == 0.0:
                rot_deg = 0.0

            # 1) Within `+-12m` persistent surround
            ma12 = ma_raw & near_12m_fov
            n_src12 = int(ma12.sum())
            sector_src_cells_12m[f"src_{int(ang)}deg_cells"] = n_src12
            if n_src12 == 0:
                sector_retention[f"ret_{int(ang)}deg_pct"] = None
            else:
                ma12_rot = _rotate_uniform_mask(ma12, rot_deg)
                n_rot12 = int(ma12_rot.sum())
                kept12 = int((ma12_rot & u_final_dil).sum())
                pct12 = round(100.0 * kept12 / max(1, n_rot12), 1)
                sector_retention[f"ret_{int(ang)}deg_pct"] = pct12
                ret_vals_12m.append(pct12)

            # 2) Raw full-grid (`1.5..30m`) for transparency
            maf = ma_raw & full_fov
            if int(maf.sum()) == 0:
                sector_retention_full[f"ret_{int(ang)}deg_pct"] = None
            else:
                maf_rot = _rotate_uniform_mask(maf, rot_deg)
                pctf = round(100.0 * int((maf_rot & u_final_dil).sum()) / max(1, int(maf_rot.sum())), 1)
                sector_retention_full[f"ret_{int(ang)}deg_pct"] = pctf
                ret_vals_full.append(pctf)

        retention_mean = round(float(np.mean(ret_vals_12m)), 1) if ret_vals_12m else 0.0
        retention_mean_full = round(float(np.mean(ret_vals_full)), 1) if ret_vals_full else 0.0

        # Open-asphalt FP: fraction of `0°` immediate open foreground (`fwd 1.5..5.5m, |lat|<=1.0m`)
        # marked road at 0° OR free across spin yet falsely occupied in final map!
        # Also measure across all grid snapshots: fraction of snapshots with static cell inside ego open apron
        apron_fp_cnt = 0
        apron_zone = (u_fwd[:, None] >= 1.25) & (u_fwd[:, None] <= 3.75) & (np.abs(u_lat[None, :]) <= 0.75)
        for dg in decoded_grids:
            ug_d, up_d = _grid_to_uniform_canvas(dg)
            is_road_apron = (ug_d[apron_zone] >= 1) & (ug_d[apron_zone] <= 49)
            is_occ_apron = _grid_static_mask(ug_d, up_d)[apron_zone]
            # Flag FP if apron is mostly road (`>= 40%`) yet still has occupied static/parallax speckles
            if is_road_apron.mean() >= 0.40 and int(is_occ_apron.sum()) >= 2:
                apron_fp_cnt += 1
        open_asphalt_fp_pct = round(100.0 * apron_fp_cnt / max(1, len(decoded_grids)), 2)
    else:
        retention_mean = 0.0

    gpu_p50 = round(float(np.percentile(gpu_ms_list, 50)), 2) if gpu_ms_list else 0.0
    gpu_p95 = round(float(np.percentile(gpu_ms_list, 95)), 2) if gpu_ms_list else 0.0
    ovh_mean = round(float(np.mean(overhead_list)), 1) if overhead_list else 0.0

    # 5) Extract 5 real PS5 perimeter photos (`0°, 90°, 180°, 270°, 360°`)
    cap = cv2.VideoCapture(str(mp4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    photos: Dict[int, np.ndarray] = {}
    for ang, tq in zip(angle_targets, angle_times):
        fi = min(max(0, total_f - 1), max(0, int(round(tq * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok:
            bgr = np.zeros((270, 480, 3), dtype=np.uint8)
        photos[int(ang)] = bgr
    cap.release()

    # 6) Compose Crystal-Clear `1600 x 1200` Visual Audit Sheet (`spawn360_audit_sheet.png`)!
    sheet = np.full((OUT_H, OUT_W, 3), (11, 15, 21), dtype=np.uint8)
    # Header Banner (`y = 0..56`)
    cv2.rectangle(sheet, (0, 0), (OUT_W, 56), (18, 28, 42), -1)
    cv2.line(sheet, (0, 55), (OUT_W, 55), (105, 225, 255), 2)
    cv2.putText(sheet, f"SPAWN-POINT 360° 3D OCCUPANCY MAP AUDIT  |  {bev_subver} ({grid_shape_str})", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (240, 250, 255), 2, cv2.LINE_AA)
    lc_badge_col = (110, 250, 175) if lc["loopClosedConfident"] else (95, 190, 255)
    cv2.putText(sheet, f"Loop Closure t={t360:.2f}s (dt={dt360:.2f}s, NCC={lc['nccAt360']:.3f})", (OUT_W - 520, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, lc_badge_col, 2, cv2.LINE_AA)

    def _draw_photo_card(ang: int, x0: int, y0: int, pw: int, ph: int, lbl: str) -> None:
        cv2.rectangle(sheet, (x0, y0), (x0 + pw, y0 + ph), (18, 24, 34), -1)
        im = cv2.resize(photos[ang], (pw - 8, ph - 32), interpolation=cv2.INTER_AREA)
        sheet[y0 + 28 : y0 + ph - 4, x0 + 4 : x0 + pw - 4] = im
        cv2.rectangle(sheet, (x0, y0), (x0 + pw, y0 + ph), (78, 102, 128), 1)
        cv2.putText(sheet, lbl, (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 242, 255), 1, cv2.LINE_AA)

    # Top Row (`y = 66..304`, height `238`): 3 Photos -> `270° (Left)`, `0° (Start)`, `90° (Right)`
    _draw_photo_card(270, 14, 66, 400, 238, f"270° (LEFT)  |  t={angle_times[3]:.2f}s")
    _draw_photo_card(0, 428, 66, 400, 238, f"0° (START — REFERENCE)  |  t={angle_times[0]:.2f}s")
    _draw_photo_card(90, 842, 66, 400, 238, f"90° (RIGHT)  |  t={angle_times[1]:.2f}s")

    # Top-Right Card (`x = 1256..1586, y = 66..304`): `360° (Loop Closure)` Photo!
    _draw_photo_card(360, 1256, 66, 330, 238, f"360° (RETURN) | NCC={lc['nccAt360']:.3f}")

    # Bottom-Left (`x = 14..414, y = 318..556`): `180° (Behind)` Photo!
    _draw_photo_card(180, 14, 318, 400, 238, f"180° (BEHIND)  |  t={angle_times[2]:.2f}s  |  NCC={lc['nccAt180']:.2f}")

    # Bottom-Left Quantitative Scorecard (`x = 14..414, y = 570..1186`, height `616`)
    sc_x, sc_y, sc_w, sc_h = 14, 570, 400, 616
    cv2.rectangle(sheet, (sc_x, sc_y), (sc_x + sc_w, sc_y + sc_h), (16, 22, 31), -1)
    cv2.rectangle(sheet, (sc_x, sc_y), (sc_x + sc_w, sc_y + sc_h), (82, 112, 142), 2)
    cv2.rectangle(sheet, (sc_x, sc_y), (sc_x + sc_w, sc_y + 34), (24, 36, 52), -1)
    cv2.putText(sheet, "HONEST 360° QUANTITATIVE METRICS", (sc_x + 14, sc_y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (125, 235, 255), 2, cv2.LINE_AA)

    yaw_row = (
        ("Visual Gyro Err", f"{visual_gyro_yaw_err_pct:4.2f}% ({visual_gyro_delta_deg:.1f}°/360°)", (115, 248, 175) if visual_gyro_yaw_err_pct <= 8.0 else (85, 105, 255))
        if has_visual_gyro and visual_gyro_yaw_err_pct is not None and visual_gyro_delta_deg is not None
        else ("Flow Yaw Err (%)", f"{flow_yaw_err_pct:5.1f}%  (int={flow_yaw_int:.2f} rad)", (115, 248, 175) if flow_yaw_err_pct <= 10.0 else (85, 105, 255))
    )
    yaw_row2 = (
        ("Base Flow / rStick", f"{flow_yaw_err_pct:.0f}% / {rstick_yaw_err_pct:.0f}% (V3.5b)", (165, 190, 212))
        if has_visual_gyro
        else ("rStick Yaw Err (%)", f"{rstick_yaw_err_pct:5.1f}%  (int={rstick_yaw_int:.2f} rad)", (115, 248, 175) if rstick_yaw_err_pct <= 10.0 else (85, 105, 255))
    )

    def _fmt_pct(v: Optional[float]) -> str:
        return "empty" if v is None else f"{v:.1f}%"

    metric_rows = [
        ("BEV SubVersion", f"{bev_subver} ({grid_shape_str})", (220, 240, 255)),
        ("True 360° Duration", f"{dt360:.2f}s  ({true_yaw_rps:.3f} rad/s)", (130, 240, 255)),
        yaw_row,
        yaw_row2,
        ("Ret +-12m Surround", f"{retention_mean:5.1f}%  (full={retention_mean_full:.1f}%)", (115, 248, 175) if retention_mean >= 70.0 else (85, 165, 255)),
        ("  Ret 0° / 90°", f"{_fmt_pct(sector_retention.get('ret_0deg_pct'))} / {_fmt_pct(sector_retention.get('ret_90deg_pct'))}", (195, 220, 238)),
        ("  Ret 180° / 270°", f"{_fmt_pct(sector_retention.get('ret_180deg_pct'))} / {_fmt_pct(sector_retention.get('ret_270deg_pct'))}", (195, 220, 238)),
        ("Rear Static 180/360", f"{rear_static_180} / {rear_static_360} cells", (250, 225, 105)),
        ("Loop-Closure IoU", f"{iou_exact*100:4.1f}% exact | {iou_tol1*100:4.1f}% +-1c", (115, 248, 175) if iou_tol1 >= 0.55 else (85, 165, 255)),
        ("Open-Asphalt FP", f"{open_asphalt_fp_pct:5.2f}%  (target < 1.0%)", (115, 248, 175) if open_asphalt_fp_pct < 1.0 else (75, 95, 255)),
        ("Overhead Cells Mean", f"{ovh_mean:5.1f}", (210, 175, 100)),
        ("M4 Metal GPU ms", f"P50={gpu_p50:.2f}ms | P95={gpu_p95:.2f}ms", (125, 248, 185) if gpu_p50 <= 2.5 else (80, 120, 255)),
    ]
    for i, (mk, mv, mc) in enumerate(metric_rows):
        yy = sc_y + 62 + i * 36
        cv2.putText(sheet, f"{mk}:", (sc_x + 12, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 190, 212), 1, cv2.LINE_AA)
        cv2.putText(sheet, mv, (sc_x + 168, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, mc, 1, cv2.LINE_AA)

    # Mini NCC Loop-Closure Curve at Bottom of Scorecard (`y = 1045..1174`)
    cx0, cy0, cw_p, ch_p = sc_x + 14, 1052, sc_w - 28, 118
    cv2.rectangle(sheet, (cx0, cy0), (cx0 + cw_p, cy0 + ch_p), (12, 16, 22), -1)
    cv2.rectangle(sheet, (cx0, cy0), (cx0 + cw_p, cy0 + ch_p), (60, 78, 98), 1)
    cv2.putText(sheet, "Visual NCC vs 0° (Detects Exact 360° Return)", (cx0 + 6, cy0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 210, 232), 1, cv2.LINE_AA)
    t_c = lc["times"]; n_c = lc["nccCurve"]
    if len(t_c) >= 2:
        t_lo, t_hi = t_c[0], max(t_c[-1], t_c[0] + 0.1)
        pts = []
        for tt, nn in zip(t_c, n_c):
            px = int(round(cx0 + 4 + ((tt - t_lo) / (t_hi - t_lo)) * (cw_p - 8)))
            py = int(round(cy0 + ch_p - 6 - max(0.0, min(1.0, (nn + 0.2) / 1.2)) * (ch_p - 26)))
            pts.append((px, py))
        cv2.polylines(sheet, [np.array(pts, dtype=np.int32)], False, (110, 235, 255), 2, cv2.LINE_AA)
        # Mark t0 & t360
        for tm, col_m in ((t0, (95, 245, 155)), (t360, (245, 110, 255))):
            px = int(round(cx0 + 4 + ((tm - t_lo) / (t_hi - t_lo)) * (cw_p - 8)))
            cv2.line(sheet, (px, cy0 + 18), (px, cy0 + ch_p - 2), col_m, 1)

    # Center LARGE Panel (`x = 428..1242, y = 318..1186`, `814 x 868`):
    # Left (`472 x 868`): Final 360° Accumulated Top-Down Occupancy Map (`[-12..+32m] x [+-12m]`)
    # Right (`330 x 868`): Top = `0° vs 360°` Loop-Closure Overlay (`330 x 440`), Bottom = `0°` Initial Map (`330 x 416`)!
    p_map_final = _render_uniform_map_rgb(
        u_final_grid, u_final_par, out_w=472, out_h=868,
        title=f"FINAL 360° ACCUMULATED MAP ({grid_shape_str}, -12..+32m x +-12m)",
    )
    sheet[318 : 318 + 868, 428 : 428 + 472] = p_map_final

    # Right column next to Final Map (`x = 912..1242` + `1256..1586`) -> split cleanly!
    # Actually we have `x = 912..1586` (`674 px` wide, `y = 318..1186` = `868 px` tall)!
    # Put `0° Initial Map` (`330 x 868`) at `x = 912..1242`, AND `0° vs 360° Loop-Closure Overlay` (`330 x 440`)
    # + `Verdict / Diagnostic Card` (`330 x 414`) at `x = 1256..1586`!
    u_start_g_disp, u_start_p_disp = (
        _grid_to_uniform_canvas(g_start) if g_start is not None else (np.zeros((176, 96), np.uint8), np.zeros((176, 96), bool))
    )
    p_map_0 = _render_uniform_map_rgb(
        u_start_g_disp, u_start_p_disp, out_w=330, out_h=868,
        title="0° START MAP (BEFORE SPIN)",
    )
    sheet[318 : 318 + 868, 912 : 912 + 330] = p_map_0

    p_ov = _render_loop_closure_overlay(u_start_mask, u_final_mask, iou_exact, iou_tol1, out_w=330, out_h=440)
    sheet[318 : 318 + 440, 1256 : 1256 + 330] = p_ov

    # Bottom-Right Diagnostic Verdict Box (`x = 1256..1586, y = 772..1186`)
    vx, vy, vw, vh = 1256, 772, 330, 414
    cv2.rectangle(sheet, (vx, vy), (vx + vw, vy + vh), (16, 22, 31), -1)
    cv2.rectangle(sheet, (vx, vy), (vx + vw, vy + vh), (85, 118, 148), 2)
    cv2.rectangle(sheet, (vx, vy), (vx + vw, vy + 32), (24, 36, 52), -1)
    cv2.putText(sheet, "360° AUDIT VERDICT & NEXT FIX", (vx + 12, vy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (250, 225, 105), 2, cv2.LINE_AA)

    pass_yaw = primary_yaw_err_pct <= 12.0
    pass_ret = retention_mean >= 70.0
    pass_iou = iou_tol1 >= 0.50
    pass_fp = open_asphalt_fp_pct < 1.0
    all_pass = pass_yaw and pass_ret and pass_iou and pass_fp

    verdict_txt = "PASS: 360° MAP ACCURATE!" if all_pass else "NEEDS CALIBRATION / FIX"
    v_bg = (24, 78, 48) if all_pass else (34, 48, 138)
    v_brd = (105, 250, 165) if all_pass else (95, 145, 255)
    cv2.rectangle(sheet, (vx + 12, vy + 46), (vx + vw - 12, vy + 92), v_bg, -1)
    cv2.rectangle(sheet, (vx + 12, vy + 46), (vx + vw - 12, vy + 92), v_brd, 2)
    cv2.putText(sheet, verdict_txt, (vx + 24, vy + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 252, 255), 2, cv2.LINE_AA)

    yaw_lbl = f"gyroErr={visual_gyro_yaw_err_pct:.2f}% ({visual_gyro_delta_deg:.1f}°)" if has_visual_gyro and visual_gyro_yaw_err_pct is not None else f"minErr={primary_yaw_err_pct:.1f}%"
    checks = [
        ("1. Yaw Calibration <=12%", pass_yaw, yaw_lbl),
        ("2. +-12m Retention >=70%", pass_ret, f"ret12m={retention_mean:.1f}% (full={retention_mean_full:.1f}%)"),
        ("3. Loop-Closure >=50%", pass_iou, f"iou1c={iou_tol1*100:.1f}%"),
        ("4. Open-Asphalt FP <1%", pass_fp, f"fp={open_asphalt_fp_pct:.2f}%"),
    ]
    for i, (clbl, cok, cval) in enumerate(checks):
        cy_i = vy + 126 + i * 52
        cv2.putText(sheet, f"[{'PASS' if cok else 'FAIL'}] {clbl}", (vx + 14, cy_i), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (115, 250, 175) if cok else (95, 130, 255), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"       -> {cval}", (vx + 14, cy_i + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 215, 235), 1, cv2.LINE_AA)

    foot_a = "V3.6 1-DOF Visual Gyro + +-12m" if has_visual_gyro else "Use emp_rad_per_s_per_rx to tune"
    foot_b = "world-aligned surround verified!" if all_pass else "check 180°/270° sector alignment!"
    cv2.putText(sheet, foot_a, (vx + 14, vy + vh - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (180, 205, 225), 1, cv2.LINE_AA)
    cv2.putText(sheet, foot_b, (vx + 14, vy + vh - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 250, 175) if all_pass else (250, 225, 105), 1, cv2.LINE_AA)

    sheet_path = out_sheet.resolve() if out_sheet is not None else (fixture_dir / "spawn360_audit_sheet.png")
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sheet_path), sheet)

    report = {
        "schemaVersion": 2,
        "fixtureDir": str(fixture_dir),
        "replayGrids": str(grids_p) if is_replay else None,
        "auditSheetPng": str(sheet_path),
        "bevSubVersion": bev_subver,
        "gridShape": grid_shape_str,
        "gridSamples": len(decoded_grids),
        "loopClosure": {k: v for k, v in lc.items() if k not in ("times", "nccCurve")},
        "yawIntegrationErrPct": round(primary_yaw_err_pct, 2),
        "visualGyroDeltaDeg": round(visual_gyro_delta_deg, 2) if visual_gyro_delta_deg is not None else None,
        "visualGyroYawErrPct": round(visual_gyro_yaw_err_pct, 2) if visual_gyro_yaw_err_pct is not None else None,
        "flowYawIntegrationErrPct": round(flow_yaw_err_pct, 2),
        "rStickYawIntegrationErrPct": round(rstick_yaw_err_pct, 2),
        "empiricalRadPerSecPerUnitRx": round(emp_rad_per_s_per_rx, 4),
        "retention0degAfter360Pct": retention_mean,
        "retentionWithin12mPct": retention_mean,
        "retentionFullGridPct": retention_mean_full,
        "sectorRetention": sector_retention,
        "sectorRetentionFullGrid": sector_retention_full,
        "sectorSourceCellsWithin12m": sector_src_cells_12m,
        "rearStaticCells180": rear_static_180,
        "rearStaticCells360": rear_static_360,
        "loopClosureIoU": round(iou_exact, 4),
        "loopClosureIoUTol1Cell": round(iou_tol1, 4),
        "openAsphaltFpPct": open_asphalt_fp_pct,
        "overheadCellsMean": ovh_mean,
        "bevGpuMsP50": gpu_p50,
        "bevGpuMsP95": gpu_p95,
        "allGatesPass": all_pass,
    }
    rep_name = "spawn360_audit_metrics.json" if sheet_path.name == "spawn360_audit_sheet.png" else sheet_path.stem.replace("_sheet", "_metrics") + ".json"
    rep_p = sheet_path.with_name(rep_name)
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SPAWN-360° 3D MAP VERIFICATION REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


# ---------------------------------------------------------------------------
# Mode 3: `--self-test` (100% Offline Synthetic 360° Spin — Zero PS5 Calls!)
# ---------------------------------------------------------------------------
def run_self_test() -> Dict[str, Any]:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="spawn360_selftest_"))
    try:
        # Generate a clean synthetic 360° panoramic parking-lot spin (`12.0s` @ 30fps, exact 360° at `t=10.8s`)
        fps = 30.0
        n_frames = 360
        pano_w, pano_h = 1440, 270
        pano = np.full((pano_h, pano_w, 3), (45, 52, 62), dtype=np.uint8)
        pano[:110, :] = (165, 115, 75)   # sky
        pano[140:, :] = (55, 58, 62)    # asphalt
        # Distinct landmarks at 0°, 90°, 180°, 270° so visual NCC has razor-sharp 360° loop closure!
        cv2.rectangle(pano, (60, 70), (260, 175), (45, 55, 190), -1)     # 0° red building
        cv2.rectangle(pano, (420, 60), (620, 170), (50, 175, 85), -1)    # 90° green wall
        cv2.rectangle(pano, (780, 80), (990, 180), (195, 165, 45), -1)   # 180° cyan storefront
        cv2.rectangle(pano, (1140, 65), (1340, 175), (55, 185, 225), -1) # 270° amber warehouse

        mp4 = tmp / "clip.mp4"
        vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (480, 270))
        telem_lines = []
        bev_lines = []
        t_start = 0.8
        dt_360_true = 10.0
        true_rps = 2.0 * math.pi / dt_360_true
        rx_cmd = 0.28

        # Build a synthetic `112x64` V3.6 persistent world map (walls at N=+8m, E=+7m, S=-7m, W=-7m)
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
        world_walls = [
            # (wx, wy, code) in world frame (North=+y, East=+x)
            (x, 8.0, 80) for x in np.linspace(-5.0, 5.0, 41)
        ] + [
            (7.0, y, 80) for y in np.linspace(-5.0, 5.0, 41)
        ] + [
            (x, -7.0, 250) for x in np.linspace(-4.0, 4.0, 33)  # parallax chain-link fence behind!
        ] + [
            (-7.0, y, 224) for y in np.linspace(-4.0, 4.0, 33)  # low curb on west!
        ]

        accum_seen = np.zeros(len(world_walls), dtype=bool)
        for fi in range(n_frames):
            t = fi / fps
            if t < t_start:
                ang_rad = 0.0; fy = 0.0; rx_now = 0.0
            elif t <= t_start + dt_360_true + 0.4:
                ang_rad = true_rps * (t - t_start); fy = true_rps / 0.85 * 0.96; rx_now = rx_cmd
            else:
                ang_rad = true_rps * (dt_360_true + 0.4); fy = 0.0; rx_now = 0.0
            shift = int(round((ang_rad / (2.0 * math.pi)) * pano_w)) % pano_w
            crop = np.roll(pano, -shift, axis=1)[:, :480]
            vw.write(crop)
            telem_lines.append(json.dumps({
                "t": round(t, 4), "flowYawRate": round(fy, 4), "egoSpeed": 0.0,
                "appliedAction": {"rx": rx_now, "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0},
                "rStickYawRate": round(true_rps * 0.97 if rx_now > 0 else 0.0, 4),
                "bev25cm": {"bevGpuMs": 1.42, "overheadCells": 14, "bevSubVersion": "3.6-spatial-360-selftest"},
            }))

            if fi % 6 == 0:
                # Project world walls into current ego frame rotated clockwise by `ang_rad`!
                g = np.zeros((112, 64), dtype=np.uint8)
                # Open road inside `r < 5m`
                ff = row_fwd[:, None]; ll = col_lat[None, :]
                g[(ff * ff + ll * ll) <= 22.0] = 30
                ca, sa = math.cos(ang_rad), math.sin(ang_rad)
                for wi, (wx, wy, code) in enumerate(world_walls):
                    lat_e = wx * ca - wy * sa
                    fwd_e = wx * sa + wy * ca
                    if fwd_e > 1.0 and abs(lat_e) <= 0.65 * fwd_e:
                        accum_seen[wi] = True
                    if accum_seen[wi] and -12.0 <= fwd_e <= 32.0 and -12.0 <= lat_e <= 12.0:
                        ri = int(np.argmin(np.abs(row_fwd - fwd_e)))
                        ci = int(np.argmin(np.abs(col_lat - lat_e)))
                        g[ri, ci] = code
                bev_lines.append(json.dumps({
                    "ok": True, "tRelSec": round(t, 3), "bevSubVersion": "3.6-spatial-360-selftest",
                    "gridH": 112, "gridW": 64, "fwdMaxM": 32.0, "fwdMinM": -12.0, "latHalfM": 12.0,
                    "grid112x64Base64": base64.b64encode(g.tobytes()).decode("ascii"),
                    "bev25cm": {"bevGpuMs": 1.42, "overheadCells": 14},
                }))
        vw.release()
        (tmp / "telemetry.jsonl").write_text("\n".join(telem_lines) + "\n", encoding="utf-8")
        (tmp / "bev_grids.jsonl").write_text("\n".join(bev_lines) + "\n", encoding="utf-8")
        (tmp / "capture_meta.json").write_text(json.dumps({"spinStartRelSec": t_start, "rxCmd": rx_cmd}), encoding="utf-8")

        out_png = pathlib.Path("/Users/hsucw/.gemini/antigravity/brain/54795a42-8656-4a5d-8176-ffe5374e8515/scratch/spawn360_selftest_audit_sheet.png")
        rep = run_verify(tmp, out_sheet=out_png)
        assert rep["loopClosure"]["loopClosedConfident"] is True, f"Self-test loop closure failed: {rep}"
        assert abs(rep["loopClosure"]["dt360Sec"] - dt_360_true) <= 0.25, f"dt360 drift: {rep['loopClosure']['dt360Sec']}"
        assert rep["yawIntegrationErrPct"] <= 6.0, f"Yaw err too high: {rep['yawIntegrationErrPct']}"
        assert rep["retention0degAfter360Pct"] >= 95.0, f"Retention failed: {rep['retention0degAfter360Pct']}"
        assert rep["loopClosureIoUTol1Cell"] >= 0.90, f"Loop closure IoU failed: {rep['loopClosureIoUTol1Cell']}"
        assert rep["openAsphaltFpPct"] == 0.0, f"Asphalt FP failed: {rep['openAsphaltFpPct']}"
        assert rep["allGatesPass"] is True
        print("\n[SELF-TEST PASS] All 360° capture/verify invariants verified 100%!", flush=True)
        return rep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Standing 360° Spawn-Point 3D Occupancy Map Capture & Audit Tool")
    ap.add_argument("--capture", action="store_true", help="Run live 12s PS5 standing 360° spin at Slot 6 (DO NOT run until green-lit!)")
    ap.add_argument("--verify", type=str, default=None, help="Verify an existing spawn360 fixture directory")
    ap.add_argument("--replay-grids", type=str, default=None, help="Optional Swift offline replay grids JSON/JSONL to verify against fixture video")
    ap.add_argument("--out-sheet", type=str, default=None, help="Optional output PNG path for spawn360_audit_sheet.png")
    ap.add_argument("--self-test", action="store_true", help="Run 100% offline synthetic 360° verification unit test (zero PS5 calls)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8766")
    ap.add_argument("--slot", type=int, default=6)
    ap.add_argument("--skip-load", action="store_true", help="Skip load_ai_slot if already settled at spawn")
    ap.add_argument("--rx", type=float, default=0.72)
    ap.add_argument("--pre-hold-sec", type=float, default=0.8)
    ap.add_argument("--spin-sec", type=float, default=13.5)
    ap.add_argument("--post-hold-sec", type=float, default=1.0)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.capture:
        run_capture(args)
    elif args.verify:
        run_verify(
            pathlib.Path(args.verify),
            replay_grids=pathlib.Path(args.replay_grids) if args.replay_grids else None,
            out_sheet=pathlib.Path(args.out_sheet) if args.out_sheet else None,
        )
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
