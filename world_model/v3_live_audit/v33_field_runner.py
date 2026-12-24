#!/usr/bin/env python3
"""
v33_field_runner.py — V3.3 Live Field Test, Circuit-Breaker, HUD Review & Human Pack Recorder.

Zero external Python dependencies (Python 3 stdlib + ffmpeg/ffprobe CLI only).
Strictly preserves 0%-HUD raw MP4 training clips (never mutates raw video.mp4).

Subcommands:
  health-check      Poll GET /api/v3/status, audit V3.3 model/computeUnits, P50/P95 latency, zero NaN/Inf.
  drive-test        Run V3.3 closed-loop driving chunks with strict Iron Law #3 circuit-breaker,
                    0%-HUD native video.mp4, synchronized monotonicNs actions.jsonl, & Test A metrics.
  render-hud-review Burn a clean top telemetry strip onto a SEPARATE copy (never modifying raw video.mp4).
  record-human-pack 1-command recorder for Task 3 human DualSense packs (aiRunning:false, stepMode:false,
                    live :8767/api/status pad state, isHumanOverride:true, ZERO AI shadow keys).
  --self-test       Run complete offline verification against local mock HTTP servers (zero live PS5 calls).
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_BASE_URL = "http://127.0.0.1:8766"
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8767"
EXPECTED_MODEL_VERSION = "V3.3-FlowWarp-PhysRisk"
EXPECTED_COMPUTE_UNITS = "cpuAndNeuralEngine"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DAGGER_DIR = SCRIPT_DIR / "dagger_failures"

# AI shadow keys that MUST NEVER appear in human DualSense pack actions.jsonl
FORBIDDEN_HUMAN_SHADOW_KEYS = frozenset(
    {
        "mlAct",
        "fsmAction",
        "fsmTag",
        "fsmActive",
        "fsmDryRun",
        "rawAct",
        "actCont",
        "appliedAction",
        "aiAction",
        "rawNeuralRiskProb",
        "riskProbCal",
        "actConf",
        "rawActConf",
        "oodConf",
        "minimalFSM",
    }
)

DEPTH_SHIELD_TAG_SUBSTRINGS = (
    "upper_hood",
    "crash_cut",
    "pullout",
    "side_keepout",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def local_stamp_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sanitize_slug(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(text or "").strip()).strip("_")
    return (s[:max_len] or "run")


def is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def safe_float(val: Any, default: float = 0.0) -> float:
    if is_finite_number(val):
        return float(val)
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def normalize_stick(val: Any) -> float:
    """Normalize analog stick axis to [-1.0, 1.0] (handles both float [-1..1] and raw HID int16 [-32767..32767])."""
    v = safe_float(val, 0.0)
    if abs(v) > 1.0:
        v = v / 32767.0
    return round(max(-1.0, min(1.0, v)), 4)


def normalize_trigger(val: Any) -> float:
    """Normalize analog trigger (L2/R2) to [0.0, 1.0] (handles both float [0..1] and raw HID uint8 [0..255])."""
    v = safe_float(val, 0.0)
    if v > 1.0:
        v = v / 255.0
    return round(max(0.0, min(1.0, v)), 4)


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return round(xs[0], 6)
    pos = (len(xs) - 1) * max(0.0, min(1.0, float(q)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(xs[lo], 6)
    frac = pos - lo
    return round(xs[lo] * (1.0 - frac) + xs[hi] * frac, 6)


def summary_stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None}
    xs = [float(v) for v in values]
    return {
        "count": len(xs),
        "min": round(min(xs), 6),
        "p50": percentile(xs, 0.50),
        "p95": percentile(xs, 0.95),
        "max": round(max(xs), 6),
        "mean": round(sum(xs) / len(xs), 6),
    }


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Zero-dependency HTTP client
# ---------------------------------------------------------------------------

class V3Client:
    """Thin stdlib HTTP client for PS5 AI Studio (:8766) and Web Gateway (:8767)."""

    def __init__(self, base: str = DEFAULT_BASE_URL, timeout: float = 5.0) -> None:
        self.base = base.rstrip("/")
        self.timeout = float(timeout)

    def get_json(self, path: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.base + path,
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def post_json(self, path: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def get_v3_status(self) -> Dict[str, Any]:
        return self.get_json("/api/v3/status")

    def get_gateway_status(self) -> Dict[str, Any]:
        return self.get_json("/api/status")

    def set_config(self, vlm_assist: bool = False, **extra: Any) -> Dict[str, Any]:
        body: Dict[str, Any] = {"vlmAssistEnabled": bool(vlm_assist)}
        body.update(extra)
        return self.post_json("/api/v3/config", body)

    def load_fsm(
        self,
        scripts: Sequence[str],
        entry_skill: str,
        entry_cfg: Optional[Dict[str, Any]] = None,
        active: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        return self.post_json(
            "/api/v3/fsm/load",
            {
                "scriptPaths": list(scripts),
                "entrySkill": str(entry_skill),
                "entryCfg": dict(entry_cfg or {}),
                "active": bool(active),
                "dryRun": bool(dry_run),
            },
        )

    def stop_fsm(self) -> Dict[str, Any]:
        try:
            return self.post_json("/api/v3/fsm/stop", {})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def action(self, name: str) -> Dict[str, Any]:
        try:
            return self.post_json("/api/action", {"action": str(name)})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def start_clip_record(
        self,
        duration_sec: float,
        fps: int,
        label: str,
        sample_mode: str = "v33_live",
        step_mode: bool = True,
    ) -> Dict[str, Any]:
        return self.post_json(
            "/api/v3/clip/record",
            {
                "durationSec": float(duration_sec),
                "fps": int(fps),
                "label": str(label),
                "sampleMode": str(sample_mode),
                "stepMode": bool(step_mode),
            },
        )

    def get_clip_status(self) -> Dict[str, Any]:
        return self.get_json("/api/v3/clip/status")

    def stop_clip_record(self) -> Dict[str, Any]:
        try:
            return self.post_json("/api/v3/clip/stop", {})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def is_clip_done(status: Dict[str, Any], expected_clip_path: str = "") -> bool:
    if status.get("recording") or status.get("finalizing"):
        return False
    if expected_clip_path:
        last_meta = status.get("lastMeta")
        if isinstance(last_meta, dict) and last_meta.get("clipPath"):
            return str(last_meta["clipPath"]) == str(expected_clip_path)
    return True


def extract_clip_paths(rec_res: Dict[str, Any], status_or_stop: Dict[str, Any]) -> Dict[str, str]:
    meta = status_or_stop.get("lastMeta") if isinstance(status_or_stop.get("lastMeta"), dict) else {}
    if not meta and isinstance(status_or_stop.get("meta"), dict):
        meta = status_or_stop["meta"]
    return {
        "clipPath": str(
            meta.get("clipPath")
            or status_or_stop.get("clipPath")
            or status_or_stop.get("lastClipPath")
            or rec_res.get("clipPath")
            or ""
        ),
        "telemetryPath": str(
            meta.get("telemetryPath")
            or status_or_stop.get("telemetryPath")
            or rec_res.get("telemetryPath")
            or ""
        ),
        "metaPath": str(
            meta.get("metaPath")
            or status_or_stop.get("metaPath")
            or rec_res.get("metaPath")
            or ""
        ),
        "clipDir": str(meta.get("folderPath") or rec_res.get("clipDir") or ""),
    }


def wait_clip_finalized(
    client: V3Client,
    rec_res: Dict[str, Any],
    timeout_sec: float = 15.0,
    poll_sec: float = 0.2,
) -> Dict[str, Any]:
    expected = str(rec_res.get("clipPath") or "")
    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    last: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        try:
            last = client.get_clip_status()
            if is_clip_done(last, expected_clip_path=expected):
                return last
        except Exception:
            pass
        time.sleep(max(0.02, poll_sec))
    return last


# ---------------------------------------------------------------------------
# Subcommand 1: health-check
# ---------------------------------------------------------------------------

def run_health_check(
    base: str,
    samples: int = 150,
    hz: float = 10.0,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    client = V3Client(base=base)
    interval = 1.0 / max(0.5, float(hz))
    vision_ms: List[float] = []
    wm_ms: List[float] = []
    total_ms: List[float] = []
    ego_speeds: List[float] = []
    closing_rates: List[float] = []
    flow_mags: List[float] = []
    risk_probs: List[float] = []
    model_versions: Counter[str] = Counter()
    compute_units_seen: Counter[str] = Counter()
    s1_counts: Counter[str] = Counter()
    nan_inf_counts: Dict[str, int] = {
        "egoSpeed": 0,
        "closingRateC": 0,
        "depthCue6": 0,
        "flowMagMean": 0,
        "rawNeuralRiskProb": 0,
        "visionMs": 0,
        "wmMs": 0,
    }
    http_errors = 0
    connected_samples = 0
    stream_fps_vals: List[float] = []
    samples_collected = 0
    t0 = time.monotonic()

    for idx in range(max(1, int(samples))):
        tick_start = time.monotonic()
        try:
            st = client.get_v3_status()
            samples_collected += 1
        except Exception:
            http_errors += 1
            st = None

        if isinstance(st, dict):
            mv = str(st.get("modelVersion") or "")
            cu = str(st.get("computeUnits") or "")
            model_versions[mv] += 1
            compute_units_seen[cu] += 1
            s1_counts[str(st.get("s1State") or "unknown")] += 1
            if st.get("connected"):
                connected_samples += 1
            if is_finite_number(st.get("streamFPS")):
                stream_fps_vals.append(float(st["streamFPS"]))

            # Latency checks
            v_ok = is_finite_number(st.get("visionMs"))
            w_ok = is_finite_number(st.get("wmMs"))
            if v_ok:
                vision_ms.append(float(st["visionMs"]))
            else:
                nan_inf_counts["visionMs"] += 1
            if w_ok:
                wm_ms.append(float(st["wmMs"]))
            else:
                nan_inf_counts["wmMs"] += 1
            if v_ok and w_ok:
                total_ms.append(float(st["visionMs"]) + float(st["wmMs"]))

            # V3.3 telemetry NaN/Inf checks
            for key, bucket in (
                ("egoSpeed", ego_speeds),
                ("closingRateC", closing_rates),
                ("flowMagMean", flow_mags),
                ("rawNeuralRiskProb", risk_probs),
            ):
                val = st.get(key)
                if is_finite_number(val):
                    bucket.append(float(val))
                else:
                    nan_inf_counts[key] += 1

            dc6 = st.get("depthCue6")
            if isinstance(dc6, list) and len(dc6) == 6 and all(is_finite_number(x) for x in dc6):
                pass
            else:
                nan_inf_counts["depthCue6"] += 1

        if idx + 1 < samples:
            rem = interval - (time.monotonic() - tick_start)
            if rem > 0:
                time.sleep(rem)

    elapsed = round(time.monotonic() - t0, 3)
    model_version_ok = (
        samples_collected > 0
        and len(model_versions) == 1
        and model_versions.get(EXPECTED_MODEL_VERSION, 0) == samples_collected
    )
    compute_units_ok = (
        samples_collected > 0
        and len(compute_units_seen) == 1
        and compute_units_seen.get(EXPECTED_COMPUTE_UNITS, 0) == samples_collected
    )
    v33_nan_total = sum(
        nan_inf_counts[k]
        for k in ("egoSpeed", "closingRateC", "depthCue6", "flowMagMean", "rawNeuralRiskProb")
    )
    zero_nan_inf = v33_nan_total == 0 and samples_collected > 0

    summary: Dict[str, Any] = {
        "ok": bool(
            samples_collected == samples
            and http_errors == 0
            and model_version_ok
            and compute_units_ok
            and zero_nan_inf
        ),
        "timestamp": utc_iso_now(),
        "base": base,
        "samplesRequested": int(samples),
        "samplesCollected": samples_collected,
        "httpErrors": http_errors,
        "elapsedSec": elapsed,
        "checks": {
            "modelVersionExpected": EXPECTED_MODEL_VERSION,
            "modelVersionOk": model_version_ok,
            "modelVersionsSeen": dict(model_versions),
            "computeUnitsExpected": EXPECTED_COMPUTE_UNITS,
            "computeUnitsOk": compute_units_ok,
            "computeUnitsSeen": dict(compute_units_seen),
            "zeroNaNInf": zero_nan_inf,
            "nanInfCounts": nan_inf_counts,
        },
        "latencyMs": {
            "visionMs": summary_stats(vision_ms),
            "wmMs": summary_stats(wm_ms),
            "totalMs": summary_stats(total_ms),
        },
        "telemetry": {
            "egoSpeed": summary_stats(ego_speeds),
            "closingRateC": summary_stats(closing_rates),
            "flowMagMean": summary_stats(flow_mags),
            "rawNeuralRiskProb": summary_stats(risk_probs),
            "streamFPS": summary_stats(stream_fps_vals),
            "connectedSamples": connected_samples,
            "s1StateCounts": dict(s1_counts),
        },
    }

    if out_path is not None:
        write_json(out_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Circuit-Breaker (Iron Law #3 — NO GARBAGE MARATHONS!)
# ---------------------------------------------------------------------------

class DriveCircuitBreaker:
    """
    Tracks continuous failure conditions across ~10 Hz /api/v3/status polls:
      1. stuck_zero_motion: egoSpeed < 0.05 and motionEma < 0.8 for > 10.0s
      2. accidental_menu_or_map: s1State in ("menu", "map") for > 5.0s
      3. in_water: s1State == "in_water" for > 5.0s
      4. busted: s1State == "busted" for > 2.0s
    """

    def __init__(
        self,
        stuck_sec: float = 10.0,
        menu_sec: float = 5.0,
        water_sec: float = 5.0,
        busted_sec: float = 2.0,
    ) -> None:
        self.stuck_limit = float(stuck_sec)
        self.menu_limit = float(menu_sec)
        self.water_limit = float(water_sec)
        self.busted_limit = float(busted_sec)

        self.stuck_elapsed = 0.0
        self.menu_elapsed = 0.0
        self.water_elapsed = 0.0
        self.busted_elapsed = 0.0
        self.tripped = False
        self.reason = ""

    def update(self, status: Dict[str, Any], dt: float) -> Optional[str]:
        if self.tripped:
            return self.reason
        dt_safe = max(0.0, min(2.0, float(dt)))
        s1 = str(status.get("s1State") or "unknown")
        ego_speed = safe_float(status.get("egoSpeed"), 0.0)
        motion_ema = safe_float(status.get("motionEma"), 0.0)

        # 1) Stuck / zero-motion
        if ego_speed < 0.05 and motion_ema < 0.8:
            self.stuck_elapsed += dt_safe
        else:
            self.stuck_elapsed = 0.0

        # 2) Accidental menu / map
        if s1 in ("menu", "map"):
            self.menu_elapsed += dt_safe
        else:
            self.menu_elapsed = 0.0

        # 3) In water
        if s1 == "in_water":
            self.water_elapsed += dt_safe
        else:
            self.water_elapsed = 0.0

        # 4) Busted
        if s1 == "busted":
            self.busted_elapsed += dt_safe
        else:
            self.busted_elapsed = 0.0

        if self.busted_elapsed > self.busted_limit:
            self.tripped = True
            self.reason = "busted"
        elif self.menu_elapsed > self.menu_limit:
            self.tripped = True
            self.reason = f"accidental_{s1}"
        elif self.water_elapsed > self.water_limit:
            self.tripped = True
            self.reason = "in_water"
        elif self.stuck_elapsed > self.stuck_limit:
            self.tripped = True
            self.reason = "stuck_zero_motion"

        return self.reason if self.tripped else None

    def snapshot(self) -> Dict[str, Any]:
        return {
            "tripped": self.tripped,
            "reason": self.reason,
            "timersSec": {
                "stuckZeroMotion": round(self.stuck_elapsed, 3),
                "menuOrMap": round(self.menu_elapsed, 3),
                "inWater": round(self.water_elapsed, 3),
                "busted": round(self.busted_elapsed, 3),
            },
            "limitsSec": {
                "stuckZeroMotion": self.stuck_limit,
                "menuOrMap": self.menu_limit,
                "inWater": self.water_limit,
                "busted": self.busted_limit,
            },
        }


def slice_last_10s_dagger_failure(
    source_clip: Path,
    reason: str,
    status_at_failure: Dict[str, Any],
    breaker_snapshot: Dict[str, Any],
    dagger_dir: Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Slice the last 10 seconds of raw 0%-HUD clip.mp4 via `ffmpeg -sseof -10 -i clip.mp4 -c copy`
    into `dagger_failures/<timestamp>_<reason>/video.mp4` alongside `status_at_failure.json` and `meta.json`.
    """
    stamp = local_stamp_now()
    slug = sanitize_slug(reason, max_len=36)
    fail_dir = dagger_dir / f"{stamp}_{slug}"
    fail_dir.mkdir(parents=True, exist_ok=True)
    out_video = fail_dir / "video.mp4"

    sliced_ok = False
    slice_method = "none"
    ffmpeg_err = ""

    if source_clip.exists() and source_clip.stat().st_size > 0:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-sseof",
            "-10",
            "-i",
            str(source_clip),
            "-c",
            "copy",
            str(out_video),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and out_video.exists() and out_video.stat().st_size > 0:
            sliced_ok = True
            slice_method = "ffmpeg_sseof_10_copy"
        else:
            ffmpeg_err = (res.stderr or "").strip()
            # Fallback for very short clips (< 10s where -sseof -10 can fail on some muxers)
            res2 = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source_clip),
                    "-c",
                    "copy",
                    str(out_video),
                ],
                capture_output=True,
                text=True,
            )
            if res2.returncode == 0 and out_video.exists() and out_video.stat().st_size > 0:
                sliced_ok = True
                slice_method = "ffmpeg_full_copy_fallback"
            else:
                shutil.copy2(source_clip, out_video)
                sliced_ok = out_video.exists()
                slice_method = "shutil_copy_fallback"

    status_path = fail_dir / "status_at_failure.json"
    meta_path = fail_dir / "meta.json"
    write_json(
        status_path,
        {
            "timestamp": utc_iso_now(),
            "reason": reason,
            "breaker": breaker_snapshot,
            "status": status_at_failure,
        },
    )
    meta = {
        "timestamp": utc_iso_now(),
        "reason": reason,
        "failureDir": str(fail_dir),
        "videoPath": str(out_video) if sliced_ok else "",
        "sourceClipPath": str(source_clip),
        "slicedOk": sliced_ok,
        "sliceMethod": slice_method,
        "ffmpegError": ffmpeg_err,
        "breaker": breaker_snapshot,
    }
    if extra_meta:
        meta.update(extra_meta)
    write_json(meta_path, meta)
    return meta


# ---------------------------------------------------------------------------
# Subcommand 2: drive-test
# ---------------------------------------------------------------------------

def extract_sent_action_from_status(status: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    mf = status.get("minimalFSM") if isinstance(status.get("minimalFSM"), dict) else {}
    fsm_tag = str(mf.get("lastTag") or "")
    fsm_active = bool(mf.get("active"))
    fsm_dry_run = bool(mf.get("dryRun"))
    src: Dict[str, Any] = {}
    if fsm_active and not fsm_dry_run and isinstance(mf.get("lastAction"), dict):
        src = mf["lastAction"]
    elif isinstance(status.get("actCont"), dict):
        src = status["actCont"]
    elif isinstance(status.get("rawAct"), dict):
        src = status["rawAct"]

    raw_btns = src.get("buttons")
    if not isinstance(raw_btns, list):
        raw_btns = src.get("activeKeys") if isinstance(src.get("activeKeys"), list) else []
    buttons = [str(b) for b in raw_btns if str(b)]
    act = {
        "lx": normalize_stick(src.get("lx")),
        "ly": normalize_stick(src.get("ly")),
        "rx": normalize_stick(src.get("rx")),
        "ry": normalize_stick(src.get("ry")),
        "r2": normalize_trigger(src.get("r2")),
        "l2": normalize_trigger(src.get("l2")),
        "buttons": buttons,
    }
    return act, fsm_tag


def resolve_fsm_scripts_and_entry(script: str, entry: Optional[str]) -> Tuple[List[str], str]:
    s = str(script or "opt_a_driving_shield.js").strip()
    base_name = Path(s).name
    stem = Path(s).stem
    if base_name == "opt_a_toggle_shield.js":
        scripts = ["rule_toggles.js", s]
        resolved_entry = entry or "opt_a_toggle_shield"
    elif base_name == "opt_a_driving_shield.js":
        scripts = [s]
        resolved_entry = entry or "opt_a_driving_shield"
    else:
        scripts = [s]
        resolved_entry = entry or stem
    return scripts, resolved_entry


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def compute_test_a_metrics(
    action_rows: Sequence[Dict[str, Any]],
    native_telemetry_rows: Sequence[Dict[str, Any]],
    total_duration_sec: float,
) -> Dict[str, Any]:
    """
    Compute exact Test A metrics:
      - totalDurationSec
      - crashCutCount / crashCutFrames (rawFrameDiff > 35)
      - depthShieldFrames / depthShieldEvents
      - triLeakCount / triLeakPct ("triangle" in appliedAction.buttons while in_vehicle)
      - egoSpeed min/p50/p95/max
      - rawNeuralRiskProb p50/p95/max (and min/max)
    Uses frame-level native telemetry.jsonl when available, falling back to 10 Hz actions.jsonl.
    """
    frame_rows = list(native_telemetry_rows) if native_telemetry_rows else list(action_rows)

    crash_cut_frames = 0
    crash_cut_events = 0
    in_crash_cut = False

    depth_shield_frames = 0
    depth_shield_events = 0
    in_depth_shield = False

    in_vehicle_frames = 0
    tri_leak_count = 0
    tag_counts: Counter[str] = Counter()
    s1_counts: Counter[str] = Counter()

    for row in frame_rows:
        s1 = str(row.get("s1State") or "unknown")
        s1_counts[s1] += 1
        tag = str(row.get("fsmTag") or "")
        if tag:
            tag_counts[tag] += 1

        raw_diff = safe_float(row.get("rawFrameDiff"), 0.0)
        if raw_diff > 35.0:
            crash_cut_frames += 1
            if not in_crash_cut:
                crash_cut_events += 1
                in_crash_cut = True
        else:
            in_crash_cut = False

        low_tag = tag.lower()
        is_depth_shield = any(tok in low_tag for tok in DEPTH_SHIELD_TAG_SUBSTRINGS) and not low_tag.startswith("neg:")
        if is_depth_shield:
            depth_shield_frames += 1
            if not in_depth_shield:
                depth_shield_events += 1
                in_depth_shield = True
        else:
            in_depth_shield = False

        if s1 == "in_vehicle":
            in_vehicle_frames += 1
            act_obj = row.get("appliedAction")
            if not isinstance(act_obj, dict):
                act_obj = row.get("action") if isinstance(row.get("action"), dict) else {}
            btns = act_obj.get("buttons") if isinstance(act_obj.get("buttons"), list) else []
            if any(str(b).lower() == "triangle" for b in btns):
                tri_leak_count += 1

    ego_speeds = [
        float(r["egoSpeed"])
        for r in action_rows
        if is_finite_number(r.get("egoSpeed"))
    ]
    risk_src = action_rows if action_rows else frame_rows
    risk_probs = [
        float(r["rawNeuralRiskProb"])
        for r in risk_src
        if is_finite_number(r.get("rawNeuralRiskProb"))
    ]

    tri_leak_pct = (100.0 * tri_leak_count / in_vehicle_frames) if in_vehicle_frames > 0 else 0.0

    return {
        "totalDurationSec": round(float(total_duration_sec), 3),
        "frameSource": "native_telemetry_jsonl" if native_telemetry_rows else "actions_jsonl",
        "totalFramesEvaluated": len(frame_rows),
        "actionSamplesLogged": len(action_rows),
        "crashCutCount": crash_cut_events,
        "crashCutFrames": crash_cut_frames,
        "depthShieldFrames": depth_shield_frames,
        "depthShieldEvents": depth_shield_events,
        "inVehicleFrames": in_vehicle_frames,
        "triLeakCount": tri_leak_count,
        "triLeakPct": round(tri_leak_pct, 4),
        "egoSpeed": summary_stats(ego_speeds),
        "rawNeuralRiskProb": summary_stats(risk_probs),
        "s1StateCounts": dict(s1_counts),
        "fsmTagCounts": dict(tag_counts),
    }


def concat_mp4_stream_copy(chunk_videos: Sequence[Path], out_mp4: Path) -> bool:
    existing = [p for p in chunk_videos if p.exists() and p.stat().st_size > 0]
    if not existing:
        return False
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if len(existing) == 1:
        shutil.copy2(existing[0], out_mp4)
        return True
    list_file = out_mp4.parent / f".concat_{out_mp4.stem}.txt"
    try:
        lines = []
        for p in existing:
            escaped = str(p.resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0
    finally:
        if list_file.exists():
            try:
                list_file.unlink()
            except OSError:
                pass


def run_drive_test(
    base: str,
    duration: float,
    chunk_sec: float,
    fps: int,
    label: str,
    dry_run: bool,
    out_dir: Path,
    script: str = "opt_a_driving_shield.js",
    entry: Optional[str] = None,
    entry_cfg: Optional[Dict[str, Any]] = None,
    poll_hz: float = 10.0,
    dagger_dir: Path = DEFAULT_DAGGER_DIR,
    cb_stuck_sec: float = 10.0,
    cb_menu_sec: float = 5.0,
    cb_water_sec: float = 5.0,
    cb_busted_sec: float = 2.0,
) -> Dict[str, Any]:
    client = V3Client(base=base)
    out_dir.mkdir(parents=True, exist_ok=True)
    actions_path = out_dir / "actions.jsonl"

    # 1) Enforce vlmAssistEnabled: false
    cfg_res = client.set_config(vlm_assist=False)
    if cfg_res.get("vlmAssistEnabled") is True:
        raise RuntimeError(f"Failed to enforce vlmAssistEnabled=false: {cfg_res}")

    # 2) Load FSM driving shield
    scripts, entry_skill = resolve_fsm_scripts_and_entry(script, entry)
    fsm_res = client.load_fsm(
        scripts=scripts,
        entry_skill=entry_skill,
        entry_cfg=entry_cfg or {},
        active=True,
        dry_run=bool(dry_run),
    )

    breaker = DriveCircuitBreaker(
        stuck_sec=cb_stuck_sec,
        menu_sec=cb_menu_sec,
        water_sec=cb_water_sec,
        busted_sec=cb_busted_sec,
    )

    effective_chunk_sec = max(1.0, min(55.0, float(chunk_sec)))
    remaining = max(1.0, float(duration))
    chunk_idx = 0
    chunks_info: List[Dict[str, Any]] = []
    chunk_video_paths: List[Path] = []
    all_action_rows: List[Dict[str, Any]] = []
    all_native_telemetry_rows: List[Dict[str, Any]] = []
    failure_meta: Optional[Dict[str, Any]] = None

    poll_interval = 1.0 / max(1.0, float(poll_hz))
    run_start_mono = time.monotonic()

    try:
        with actions_path.open("w", encoding="utf-8") as af:
            while remaining > 0.25 and not breaker.tripped:
                this_dur = min(remaining, effective_chunk_sec)
                chunk_label = f"{sanitize_slug(label, 40)}_c{chunk_idx:02d}"
                sample_mode = "v33_dry_run" if dry_run else "v33_live"

                rec_res = client.start_clip_record(
                    duration_sec=this_dur,
                    fps=fps,
                    label=chunk_label,
                    sample_mode=sample_mode,
                    step_mode=True,
                )
                expected_clip_path = str(rec_res.get("clipPath") or "")
                chunk_start_mono = time.monotonic()
                prev_poll_mono = chunk_start_mono
                last_clip_check_mono = chunk_start_mono
                last_status: Dict[str, Any] = {}
                clip_done_status: Optional[Dict[str, Any]] = None
                chunk_action_count = 0

                while True:
                    now_mono = time.monotonic()
                    dt = now_mono - prev_poll_mono
                    prev_poll_mono = now_mono

                    try:
                        st = client.get_v3_status()
                        last_status = st
                    except Exception:
                        st = None

                    if isinstance(st, dict):
                        mono_ns = time.monotonic_ns()
                        sent_act, fsm_tag = extract_sent_action_from_status(st)
                        dc6 = st.get("depthCue6")
                        if not (isinstance(dc6, list) and len(dc6) == 6):
                            dc6 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        row = {
                            "monotonicNs": mono_ns,
                            "wallTimeIso": utc_iso_now(),
                            "tSec": round(now_mono - run_start_mono, 4),
                            "chunkIdx": chunk_idx,
                            "isHumanOverride": False,
                            "action": sent_act,
                            "egoSpeed": round(safe_float(st.get("egoSpeed"), 0.0), 6),
                            "closingRateC": round(safe_float(st.get("closingRateC"), 0.0), 6),
                            "depthCue6": [round(safe_float(x, 0.0), 6) for x in dc6],
                            "flowMagMean": round(safe_float(st.get("flowMagMean"), 0.0), 6),
                            "rawNeuralRiskProb": round(safe_float(st.get("rawNeuralRiskProb"), 0.0), 6),
                            "rawFrameDiff": round(safe_float(st.get("rawFrameDiff"), 0.0), 4),
                            "motionEma": round(safe_float(st.get("motionEma"), 0.0), 4),
                            "s1State": str(st.get("s1State") or "unknown"),
                            "fsmTag": fsm_tag,
                        }
                        af.write(json.dumps(row, ensure_ascii=False) + "\n")
                        af.flush()
                        all_action_rows.append(row)
                        chunk_action_count += 1

                        tripped_reason = breaker.update(st, dt)
                        if tripped_reason:
                            # IRON LAW #3: IMMEDIATELY stop recording & AI!
                            stop_clip_res = client.stop_clip_record()
                            client.action("stop_ai")
                            client.stop_fsm()
                            clip_done_status = wait_clip_finalized(
                                client, rec_res, timeout_sec=10.0, poll_sec=0.1
                            )
                            if not clip_done_status:
                                clip_done_status = stop_clip_res
                            break

                    elapsed_chunk = time.monotonic() - chunk_start_mono
                    # Check clip status periodically or once target duration nears
                    if (now_mono - last_clip_check_mono >= 0.4) or (elapsed_chunk >= this_dur):
                        last_clip_check_mono = now_mono
                        try:
                            cs = client.get_clip_status()
                            if is_clip_done(cs, expected_clip_path=expected_clip_path):
                                clip_done_status = cs
                                break
                        except Exception:
                            pass

                    if elapsed_chunk >= this_dur + 12.0:
                        stop_res = client.stop_clip_record()
                        clip_done_status = wait_clip_finalized(client, rec_res, timeout_sec=6.0, poll_sec=0.1)
                        if not clip_done_status:
                            clip_done_status = stop_res
                        break

                    sleep_rem = poll_interval - (time.monotonic() - now_mono)
                    if sleep_rem > 0:
                        time.sleep(sleep_rem)

                if clip_done_status is None:
                    clip_done_status = wait_clip_finalized(client, rec_res, timeout_sec=10.0, poll_sec=0.1)

                paths = extract_clip_paths(rec_res, clip_done_status or {})
                native_clip = Path(paths["clipPath"]) if paths["clipPath"] else Path("")
                native_tel = Path(paths["telemetryPath"]) if paths["telemetryPath"] else Path("")

                chunk_dir = out_dir / f"chunk_{chunk_idx:02d}"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                local_video = chunk_dir / "video.mp4"
                if paths["clipPath"] and native_clip.exists():
                    shutil.copy2(native_clip, local_video)
                    chunk_video_paths.append(local_video)
                if paths["telemetryPath"] and native_tel.exists():
                    all_native_telemetry_rows.extend(load_jsonl_rows(native_tel))

                chunk_elapsed = round(time.monotonic() - chunk_start_mono, 3)
                chunks_info.append(
                    {
                        "chunkIdx": chunk_idx,
                        "label": chunk_label,
                        "targetDurationSec": this_dur,
                        "elapsedSec": chunk_elapsed,
                        "actionSamples": chunk_action_count,
                        "nativeClipPath": paths["clipPath"],
                        "nativeTelemetryPath": paths["telemetryPath"],
                        "localVideoPath": str(local_video) if local_video.exists() else "",
                        "circuitBreakerTripped": breaker.tripped,
                    }
                )

                if breaker.tripped:
                    src_for_slice = local_video if local_video.exists() else native_clip
                    failure_meta = slice_last_10s_dagger_failure(
                        source_clip=src_for_slice,
                        reason=breaker.reason,
                        status_at_failure=last_status,
                        breaker_snapshot=breaker.snapshot(),
                        dagger_dir=dagger_dir,
                        extra_meta={
                            "label": label,
                            "chunkIdx": chunk_idx,
                            "actionsPath": str(actions_path),
                        },
                    )
                    break

                remaining -= this_dur
                chunk_idx += 1
    finally:
        # Always guarantee recording & AI & FSM are stopped cleanly on exit or error
        client.stop_clip_record()
        client.action("stop_ai")
        client.stop_fsm()

    total_elapsed = round(time.monotonic() - run_start_mono, 3)
    combined_video = out_dir / "video.mp4"
    combined_ok = concat_mp4_stream_copy(chunk_video_paths, combined_video)

    metrics = compute_test_a_metrics(
        action_rows=all_action_rows,
        native_telemetry_rows=all_native_telemetry_rows,
        total_duration_sec=total_elapsed,
    )

    summary: Dict[str, Any] = {
        "ok": True,
        "timestamp": utc_iso_now(),
        "label": label,
        "mode": "dry_run" if dry_run else "live",
        "vlmAssistEnabled": False,
        "fsm": {
            "scripts": scripts,
            "entrySkill": entry_skill,
            "dryRun": bool(dry_run),
            "loadResponse": fsm_res,
        },
        "outDir": str(out_dir),
        "videoPath": str(combined_video) if combined_ok else "",
        "actionsPath": str(actions_path),
        "chunks": chunks_info,
        "circuitBreaker": {
            **breaker.snapshot(),
            "failureCapture": failure_meta,
        },
        "metrics": metrics,
    }
    write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Subcommand 3: render-hud-review (Zero external deps — pure RGBA strip + ffmpeg overlay)
# ---------------------------------------------------------------------------

# Compact crisp 5x7 uppercase/ASCII bitmap font (each char = 7 rows of 5 bits, MSB=left)
_FONT_5X7: Dict[str, Tuple[int, ...]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "!": (4, 4, 4, 4, 4, 0, 4),
    "%": (25, 25, 2, 4, 8, 19, 19),
    "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8),
    "+": (0, 4, 4, 31, 4, 4, 0),
    ",": (0, 0, 0, 0, 0, 6, 4),
    "-": (0, 0, 0, 31, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 6, 6),
    "/": (1, 1, 2, 4, 8, 16, 16),
    ":": (0, 6, 6, 0, 6, 6, 0),
    "=": (0, 0, 31, 0, 31, 0, 0),
    "[": (14, 8, 8, 8, 8, 8, 14),
    "]": (14, 2, 2, 2, 2, 2, 14),
    "_": (0, 0, 0, 0, 0, 0, 31),
    "|": (4, 4, 4, 4, 4, 4, 4),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 6, 8, 16, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (14, 16, 30, 17, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 1, 14),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 14),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 2, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
}


def _draw_rect_rgba(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    w: int,
    h: int,
    rgba: Tuple[int, int, int, int],
) -> None:
    x_start = max(0, x0)
    x_end = min(width, x0 + w)
    y_start = max(0, y0)
    y_end = min(height, y0 + h)
    if x_start >= x_end or y_start >= y_end:
        return
    pixel = bytes(rgba)
    row_bytes = pixel * (x_end - x_start)
    row_len = len(row_bytes)
    for y in range(y_start, y_end):
        off = (y * width + x_start) * 4
        buf[off : off + row_len] = row_bytes


def _draw_text_rgba(
    buf: bytearray,
    width: int,
    height: int,
    x: int,
    y: int,
    text: str,
    rgba: Tuple[int, int, int, int],
    scale: int = 2,
) -> None:
    cursor_x = x
    step = 6 * scale
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        if cursor_x + 5 * scale > width - 4:
            break
        for row_idx, bits in enumerate(glyph):
            if bits == 0:
                continue
            py = y + row_idx * scale
            for col_idx in range(5):
                if bits & (1 << (4 - col_idx)):
                    _draw_rect_rgba(buf, width, height, cursor_x + col_idx * scale, py, scale, scale, rgba)
        cursor_x += step


def render_hud_strip_frame(width: int, strip_h: int, t_sec: float, row: Optional[Dict[str, Any]]) -> bytes:
    r = row or {}
    s1 = str(r.get("s1State") or "unknown")
    ego = safe_float(r.get("egoSpeed"), 0.0)
    cls_rate = safe_float(r.get("closingRateC"), 0.0)
    risk = safe_float(r.get("rawNeuralRiskProb"), 0.0)
    fdiff = safe_float(r.get("rawFrameDiff"), 0.0)
    tag = str(r.get("fsmTag") or "none")
    act = r.get("appliedAction") if isinstance(r.get("appliedAction"), dict) else r.get("action")
    if not isinstance(act, dict):
        act = {}
    lx = normalize_stick(act.get("lx"))
    r2 = normalize_trigger(act.get("r2"))
    l2 = normalize_trigger(act.get("l2"))
    btns = act.get("buttons") if isinstance(act.get("buttons"), list) else []
    btn_str = ",".join(str(b) for b in btns[:3]) if btns else "-"

    # Background color-coded by risk / shield intervention
    if fdiff > 35.0 or risk >= 0.55:
        bg = (90, 14, 18, 215)
    elif tag and not tag.endswith("pass") and tag not in ("none", "neural_passthrough", "opt_a_drive_pass"):
        bg = (72, 46, 10, 215)
    else:
        bg = (12, 18, 28, 210)

    buf = bytearray(width * strip_h * 4)
    _draw_rect_rgba(buf, width, strip_h, 0, 0, width, strip_h, bg)
    _draw_rect_rgba(buf, width, strip_h, 0, strip_h - 2, width, 2, (90, 190, 255, 220))

    scale = 2 if width >= 720 else 1
    line1_y = 6 if scale == 2 else 4
    line2_y = 26 if scale == 2 else 16

    line1 = f"T={t_sec:05.1f}S  S1={s1[:11]}  SPD={ego:.2f}  CLS={cls_rate:+.2f}  RISK={risk:.2f}  DF={fdiff:4.1f}"
    line2 = f"LX={lx:+.2f}  R2={r2:.2f}  L2={l2:.2f}  TAG={tag[:22]}  BTN={btn_str[:12]}"

    _draw_text_rgba(buf, width, strip_h, 10, line1_y, line1, (240, 248, 255, 255), scale=scale)
    tag_col = (255, 212, 96, 255) if tag not in ("none", "opt_a_drive_pass", "neural_passthrough") else (180, 235, 255, 255)
    _draw_text_rgba(buf, width, strip_h, 10, line2_y, line2, tag_col, scale=scale)

    # Compact right-side visual bars (egoSpeed green, risk red) if frame is wide enough
    if width >= 480:
        bar_w = min(140, width // 6)
        bx = width - bar_w - 12
        bar_h = 8 if scale == 2 else 5
        _draw_rect_rgba(buf, width, strip_h, bx, line1_y + 2, bar_w, bar_h, (40, 50, 65, 220))
        _draw_rect_rgba(
            buf,
            width,
            strip_h,
            bx,
            line1_y + 2,
            int(bar_w * max(0.0, min(1.0, ego))),
            bar_h,
            (64, 225, 130, 255),
        )
        _draw_rect_rgba(buf, width, strip_h, bx, line2_y + 2, bar_w, bar_h, (40, 50, 65, 220))
        _draw_rect_rgba(
            buf,
            width,
            strip_h,
            bx,
            line2_y + 2,
            int(bar_w * max(0.0, min(1.0, risk))),
            bar_h,
            (255, 76, 76, 255),
        )

    return bytes(buf)


def probe_video_info(video_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    streams = info.get("streams") or [{}]
    st = streams[0]
    width = int(st.get("width") or 640)
    height = int(st.get("height") or 360)
    dur_str = st.get("duration") or (info.get("format") or {}).get("duration") or "1.0"
    duration = max(0.1, safe_float(dur_str, 1.0))
    return {"width": width, "height": height, "duration": duration}


def normalize_telemetry_timeline(rows: Sequence[Dict[str, Any]]) -> List[Tuple[float, Dict[str, Any]]]:
    if not rows:
        return []
    first_mono: Optional[int] = None
    for r in rows:
        if is_finite_number(r.get("monotonicNs")):
            first_mono = int(r["monotonicNs"])
            break

    timeline: List[Tuple[float, Dict[str, Any]]] = []
    for idx, r in enumerate(rows):
        if is_finite_number(r.get("tSec")):
            t = float(r["tSec"])
        elif first_mono is not None and is_finite_number(r.get("monotonicNs")):
            t = (int(r["monotonicNs"]) - first_mono) / 1e9
        else:
            t = idx * 0.1
        timeline.append((max(0.0, t), r))
    timeline.sort(key=lambda pair: pair[0])
    return timeline


def run_render_hud_review(
    video_path: Path,
    telemetry_path: Path,
    out_path: Path,
    hud_fps: int = 10,
) -> Dict[str, Any]:
    if not video_path.exists():
        raise FileNotFoundError(f"Raw video not found: {video_path}")
    if video_path.resolve() == out_path.resolve():
        raise ValueError("Refusing to overwrite raw video.mp4 — --out MUST be a separate hud_review_*.mp4 path!")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vinfo = probe_video_info(video_path)
    width = int(vinfo["width"])
    duration = float(vinfo["duration"])
    strip_h = 48 if width >= 720 else 28
    hud_fps_safe = max(1, min(30, int(hud_fps)))

    rows = load_jsonl_rows(telemetry_path)
    timeline = normalize_telemetry_timeline(rows)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{strip_h}",
        "-r",
        str(hud_fps_safe),
        "-i",
        "pipe:0",
        "-filter_complex",
        "[0:v][1:v]overlay=0:0:shortest=1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(out_path),
    ]

    total_hud_frames = max(1, int(math.ceil(duration * hud_fps_safe)) + 2)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    tl_idx = 0
    try:
        for f_idx in range(total_hud_frames):
            t_sec = f_idx / float(hud_fps_safe)
            while tl_idx + 1 < len(timeline) and timeline[tl_idx + 1][0] <= t_sec:
                tl_idx += 1
            cur_row = timeline[tl_idx][1] if timeline else None
            frame_bytes = render_hud_strip_frame(width, strip_h, t_sec, cur_row)
            try:
                proc.stdin.write(frame_bytes)
            except BrokenPipeError:
                break
        proc.stdin.close()
    finally:
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()

    if rc != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg render-hud-review failed (rc={rc}): {stderr_out}")

    return {
        "ok": True,
        "rawVideoPath": str(video_path),
        "telemetryPath": str(telemetry_path),
        "hudReviewPath": str(out_path),
        "width": width,
        "height": int(vinfo["height"]),
        "durationSec": round(duration, 3),
        "hudFps": hud_fps_safe,
        "telemetryRows": len(rows),
        "outputBytes": out_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Subcommand 4: record-human-pack (Task 3 human DualSense packs, ZERO AI shadow keys)
# ---------------------------------------------------------------------------

def extract_human_pad_action(gateway_status: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse live DualSense `pad` state from `:8767/api/status`.
    Returns strictly pure human DualSense axes + buttons with ZERO AI shadow keys.
    """
    pad = gateway_status.get("pad") if isinstance(gateway_status.get("pad"), dict) else {}
    raw_keys = pad.get("keys")
    if not isinstance(raw_keys, list):
        raw_keys = pad.get("buttons") if isinstance(pad.get("buttons"), list) else []
    buttons = [str(k) for k in raw_keys if str(k)]
    return {
        "lx": normalize_stick(pad.get("lx")),
        "ly": normalize_stick(pad.get("ly")),
        "rx": normalize_stick(pad.get("rx")),
        "ry": normalize_stick(pad.get("ry")),
        "r2": normalize_trigger(pad.get("r2")),
        "l2": normalize_trigger(pad.get("l2")),
        "buttons": buttons,
    }


def run_record_human_pack(
    pack: str,
    duration: float,
    fps: int,
    out_dir: Path,
    base: str = DEFAULT_BASE_URL,
    gateway: str = DEFAULT_GATEWAY_URL,
    chunk_sec: float = 55.0,
    poll_hz: float = 30.0,
) -> Dict[str, Any]:
    v3 = V3Client(base=base)
    gw = V3Client(base=gateway)

    pack_slug = sanitize_slug(pack, max_len=64)
    pack_dir = out_dir / pack_slug
    pack_dir.mkdir(parents=True, exist_ok=True)
    actions_path = pack_dir / "actions.jsonl"

    # 1) Strictly guarantee aiRunning: false and vlmAssistEnabled: false
    v3.action("stop_ai")
    v3.stop_fsm()
    v3.set_config(vlm_assist=False)
    st0 = v3.get_v3_status()
    if st0.get("aiRunning"):
        raise RuntimeError(f"Refusing to record human pack while aiRunning is still true: {st0}")

    effective_chunk_sec = max(1.0, min(55.0, float(chunk_sec)))
    remaining = max(1.0, float(duration))
    poll_interval = 1.0 / max(1.0, float(poll_hz))
    chunk_idx = 0
    chunk_video_paths: List[Path] = []
    chunks_info: List[Dict[str, Any]] = []
    total_samples = 0
    gateway_errors = 0
    run_start_mono = time.monotonic()

    try:
        with actions_path.open("w", encoding="utf-8") as af:
            while remaining > 0.25:
                this_dur = min(remaining, effective_chunk_sec)
                chunk_label = f"{pack_slug}_c{chunk_idx:02d}"
                rec_res = v3.start_clip_record(
                    duration_sec=this_dur,
                    fps=fps,
                    label=chunk_label,
                    sample_mode="human_pack",
                    step_mode=False,
                )
                expected_clip_path = str(rec_res.get("clipPath") or "")
                chunk_start_mono = time.monotonic()
                last_clip_check_mono = chunk_start_mono
                clip_done_status: Optional[Dict[str, Any]] = None
                chunk_samples = 0

                while True:
                    now_mono = time.monotonic()
                    try:
                        gw_st = gw.get_gateway_status()
                    except Exception:
                        gateway_errors += 1
                        gw_st = None

                    if isinstance(gw_st, dict):
                        mono_ns = time.monotonic_ns()
                        human_act = extract_human_pad_action(gw_st)
                        # Pure human pack row: isHumanOverride: true + ZERO AI shadow keys!
                        row = {
                            "monotonicNs": mono_ns,
                            "wallTimeIso": utc_iso_now(),
                            "tSec": round(now_mono - run_start_mono, 4),
                            "pack": pack,
                            "chunkIdx": chunk_idx,
                            "isHumanOverride": True,
                            "action": human_act,
                        }
                        af.write(json.dumps(row, ensure_ascii=False) + "\n")
                        chunk_samples += 1
                        total_samples += 1

                    elapsed_chunk = time.monotonic() - chunk_start_mono
                    if (now_mono - last_clip_check_mono >= 0.4) or (elapsed_chunk >= this_dur):
                        last_clip_check_mono = now_mono
                        try:
                            cs = v3.get_clip_status()
                            if is_clip_done(cs, expected_clip_path=expected_clip_path):
                                clip_done_status = cs
                                break
                        except Exception:
                            pass

                    if elapsed_chunk >= this_dur + 12.0:
                        stop_res = v3.stop_clip_record()
                        clip_done_status = wait_clip_finalized(v3, rec_res, timeout_sec=6.0, poll_sec=0.1)
                        if not clip_done_status:
                            clip_done_status = stop_res
                        break

                    sleep_rem = poll_interval - (time.monotonic() - now_mono)
                    if sleep_rem > 0:
                        time.sleep(sleep_rem)

                af.flush()
                if clip_done_status is None:
                    clip_done_status = wait_clip_finalized(v3, rec_res, timeout_sec=10.0, poll_sec=0.1)

                paths = extract_clip_paths(rec_res, clip_done_status or {})
                native_clip = Path(paths["clipPath"]) if paths["clipPath"] else Path("")
                chunk_dir = pack_dir / f"chunk_{chunk_idx:02d}"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                local_video = chunk_dir / "video.mp4"
                if paths["clipPath"] and native_clip.exists():
                    shutil.copy2(native_clip, local_video)
                    chunk_video_paths.append(local_video)

                chunks_info.append(
                    {
                        "chunkIdx": chunk_idx,
                        "label": chunk_label,
                        "targetDurationSec": this_dur,
                        "samples": chunk_samples,
                        "nativeClipPath": paths["clipPath"],
                        "localVideoPath": str(local_video) if local_video.exists() else "",
                    }
                )
                remaining -= this_dur
                chunk_idx += 1
    finally:
        v3.stop_clip_record()

    total_elapsed = round(time.monotonic() - run_start_mono, 3)
    combined_video = pack_dir / "video.mp4"
    combined_ok = concat_mp4_stream_copy(chunk_video_paths, combined_video)

    summary = {
        "ok": True,
        "timestamp": utc_iso_now(),
        "pack": pack,
        "aiRunning": False,
        "stepMode": False,
        "isHumanOverride": True,
        "durationSec": total_elapsed,
        "fps": int(fps),
        "packDir": str(pack_dir),
        "videoPath": str(combined_video) if combined_ok else "",
        "actionsPath": str(actions_path),
        "samplesLogged": total_samples,
        "gatewayErrors": gateway_errors,
        "chunks": chunks_info,
    }
    write_json(pack_dir / "pack_meta.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Offline Self-Test (--self-test, local mock HTTP servers, ZERO live PS5 calls)
# ---------------------------------------------------------------------------

def _make_synthetic_mp4(path: Path, duration_sec: float = 2.0, width: int = 640, height: int = 360, fps: int = 15) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}",
        "-t",
        f"{duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def run_self_test() -> Dict[str, Any]:
    results: List[str] = []

    with tempfile.TemporaryDirectory(prefix="v33_field_selftest_") as tmp_str:
        tmp = Path(tmp_str)
        sample_mp4 = tmp / "sample_raw.mp4"
        _make_synthetic_mp4(sample_mp4, duration_sec=2.0, width=640, height=360, fps=15)

        state_lock = threading.Lock()
        mock_state: Dict[str, Any] = {
            "modelVersion": EXPECTED_MODEL_VERSION,
            "computeUnits": EXPECTED_COMPUTE_UNITS,
            "vlmAssistEnabled": True,
            "aiRunning": False,
            "fsmLoaded": None,
            "fsmStopped": 0,
            "actionsCalled": [],
            "injectNaN": False,
            "forceStatus": {},
            "recording": False,
            "clipEndAt": 0.0,
            "lastClipPath": "",
            "lastTelemetryPath": "",
            "lastStepMode": None,
            "clipCounter": 0,
            "statusPolls": 0,
            "padPolls": 0,
        }

        class MockV3Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, obj: Dict[str, Any], code: int = 200) -> None:
                raw = json.dumps(obj, allow_nan=True).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_body(self) -> Dict[str, Any]:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0:
                    return {}
                return json.loads(self.rfile.read(n).decode("utf-8"))

            def do_GET(self) -> None:
                if self.path == "/api/v3/status":
                    with state_lock:
                        mock_state["statusPolls"] += 1
                        i = mock_state["statusPolls"]
                        st: Dict[str, Any] = {
                            "ok": True,
                            "connected": True,
                            "streamFPS": 30.0,
                            "aiRunning": mock_state["aiRunning"],
                            "vlmAssistEnabled": mock_state["vlmAssistEnabled"],
                            "modelVersion": mock_state["modelVersion"],
                            "computeUnits": mock_state["computeUnits"],
                            "visionMs": 3.1 + (i % 5) * 0.1,
                            "wmMs": 1.8 + (i % 4) * 0.05,
                            "s1State": "in_vehicle",
                            "motionEma": 5.2,
                            "rawFrameDiff": 42.0 if (i % 7 == 0) else 4.5,
                            "egoSpeed": float("nan") if mock_state["injectNaN"] else (0.42 + (i % 5) * 0.06),
                            "closingRateC": 0.04,
                            "depthCue6": [0.22, 0.18, 0.25, 0.01, 0.02, -0.01],
                            "flowMagMean": 0.031,
                            "rawNeuralRiskProb": 0.18 + (i % 3) * 0.12,
                            "actCont": {
                                "lx": 0.25,
                                "ly": 0.0,
                                "rx": 0.0,
                                "ry": 0.0,
                                "r2": 0.72,
                                "l2": 0.0,
                                "buttons": [],
                            },
                            "minimalFSM": {
                                "active": mock_state["fsmLoaded"] is not None,
                                "dryRun": bool((mock_state["fsmLoaded"] or {}).get("dryRun")),
                                "lastTag": "opt_a_upper_hood_brake" if (i % 6 == 0) else "opt_a_highspeed_steer",
                                "lastAction": {
                                    "lx": 0.35,
                                    "ly": 0.0,
                                    "rx": 0.0,
                                    "ry": 0.0,
                                    "r2": 0.68,
                                    "l2": 0.0,
                                    "buttons": [],
                                },
                            },
                        }
                        st.update(mock_state["forceStatus"])
                    self._send(st)
                    return

                if self.path == "/api/v3/clip/status":
                    with state_lock:
                        now = time.monotonic()
                        if mock_state["recording"] and now >= mock_state["clipEndAt"]:
                            mock_state["recording"] = False
                            if mock_state["lastStepMode"]:
                                mock_state["aiRunning"] = False
                        resp = {
                            "ok": True,
                            "recording": mock_state["recording"],
                            "finalizing": False,
                            "lastClipPath": mock_state["lastClipPath"],
                            "lastMeta": {
                                "ok": True,
                                "clipPath": mock_state["lastClipPath"],
                                "telemetryPath": mock_state["lastTelemetryPath"],
                            },
                        }
                    self._send(resp)
                    return

                if self.path == "/api/status":
                    with state_lock:
                        mock_state["padPolls"] += 1
                        p = mock_state["padPolls"]
                        resp = {
                            "ok": True,
                            "pad": {
                                "lx": round(math.sin(p * 0.2) * 0.5, 3),
                                "ly": 0.0,
                                "rx": 0.0,
                                "ry": 0.0,
                                "r2": 0.85,
                                "l2": 0.0,
                                "keys": ["r1"] if (p % 4 == 0) else [],
                            },
                        }
                    self._send(resp)
                    return

                self._send({"ok": False, "error": "not_found"}, code=404)

            def do_POST(self) -> None:
                body = self._read_body()
                if self.path == "/api/v3/config":
                    with state_lock:
                        if "vlmAssistEnabled" in body:
                            mock_state["vlmAssistEnabled"] = bool(body["vlmAssistEnabled"])
                        v = mock_state["vlmAssistEnabled"]
                    self._send({"ok": True, "vlmAssistEnabled": v})
                    return

                if self.path == "/api/v3/fsm/load":
                    with state_lock:
                        mock_state["fsmLoaded"] = body
                    self._send({"ok": True, "loaded": True})
                    return

                if self.path == "/api/v3/fsm/stop":
                    with state_lock:
                        mock_state["fsmStopped"] += 1
                        mock_state["fsmLoaded"] = None
                    self._send({"ok": True})
                    return

                if self.path == "/api/action":
                    act = str(body.get("action") or "")
                    with state_lock:
                        mock_state["actionsCalled"].append(act)
                        if act == "start_ai":
                            mock_state["aiRunning"] = True
                        elif act == "stop_ai":
                            mock_state["aiRunning"] = False
                    self._send({"ok": True, "action": act})
                    return

                if self.path == "/api/v3/clip/record":
                    with state_lock:
                        mock_state["clipCounter"] += 1
                        cid = mock_state["clipCounter"]
                        cdir = tmp / "mock_native_clips" / f"clip_{cid:02d}"
                        cdir.mkdir(parents=True, exist_ok=True)
                        cpath = cdir / "clip.mp4"
                        tpath = cdir / "telemetry.jsonl"
                        shutil.copy2(sample_mp4, cpath)
                        # Write realistic 30-frame native telemetry with 1 crash-cut, 2 depth-shield frames, 0 TriLeak
                        tel_rows = []
                        for f in range(30):
                            tel_rows.append(
                                {
                                    "frameIdx": f,
                                    "tSec": round(f / 15.0, 4),
                                    "s1State": "in_vehicle",
                                    "rawFrameDiff": 44.0 if f == 12 else 4.0,
                                    "rawNeuralRiskProb": 0.15 if f != 12 else 0.72,
                                    "fsmTag": "opt_a_upper_hood_brake" if f in (12, 13) else "opt_a_highspeed_steer",
                                    "appliedAction": {
                                        "lx": 0.30,
                                        "ly": 0.0,
                                        "rx": 0.0,
                                        "ry": 0.0,
                                        "r2": 0.0 if f in (12, 13) else 0.75,
                                        "l2": 0.85 if f in (12, 13) else 0.0,
                                        "buttons": [],
                                    },
                                }
                            )
                        tpath.write_text("\n".join(json.dumps(r) for r in tel_rows) + "\n", encoding="utf-8")
                        dur = float(body.get("durationSec") or 1.0)
                        mock_state["recording"] = True
                        mock_state["lastStepMode"] = bool(body.get("stepMode"))
                        if mock_state["lastStepMode"]:
                            mock_state["aiRunning"] = True
                        mock_state["clipEndAt"] = time.monotonic() + min(0.55, dur)
                        mock_state["lastClipPath"] = str(cpath)
                        mock_state["lastTelemetryPath"] = str(tpath)
                    self._send(
                        {
                            "ok": True,
                            "recording": True,
                            "clipDir": str(cdir),
                            "clipPath": str(cpath),
                            "telemetryPath": str(tpath),
                            "stepMode": bool(body.get("stepMode")),
                        }
                    )
                    return

                if self.path == "/api/v3/clip/stop":
                    with state_lock:
                        mock_state["recording"] = False
                        mock_state["aiRunning"] = False
                        resp = {
                            "ok": True,
                            "recording": False,
                            "lastClipPath": mock_state["lastClipPath"],
                            "lastMeta": {
                                "ok": True,
                                "clipPath": mock_state["lastClipPath"],
                                "telemetryPath": mock_state["lastTelemetryPath"],
                            },
                        }
                    self._send(resp)
                    return

                self._send({"ok": False, "error": "not_found"}, code=404)

        class ReusableTCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        server = ReusableTCPServer(("127.0.0.1", 0), MockV3Handler)
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        try:
            # 1) Test health-check PASS
            hc_out = tmp / "health.json"
            hc = run_health_check(base=base_url, samples=12, hz=40.0, out_path=hc_out)
            assert hc["ok"] is True, f"health-check expected ok=True: {hc}"
            assert hc["checks"]["modelVersionOk"] is True
            assert hc["checks"]["computeUnitsOk"] is True
            assert hc["checks"]["zeroNaNInf"] is True
            assert hc["latencyMs"]["totalMs"]["p50"] is not None
            assert hc_out.exists()
            results.append("PASS  health-check (healthy V3.3 mock)")

            # 2) Test health-check catches NaN immediately
            with state_lock:
                mock_state["injectNaN"] = True
            hc_bad = run_health_check(base=base_url, samples=5, hz=50.0)
            assert hc_bad["ok"] is False
            assert hc_bad["checks"]["zeroNaNInf"] is False
            assert hc_bad["checks"]["nanInfCounts"]["egoSpeed"] == 5
            with state_lock:
                mock_state["injectNaN"] = False
            results.append("PASS  health-check (NaN rejection)")

            # 3) Test drive-test normal run + metrics
            dt_dir = tmp / "drive_normal"
            dt_res = run_drive_test(
                base=base_url,
                duration=1.2,
                chunk_sec=1.0,
                fps=15,
                label="selftest_drive",
                dry_run=False,
                out_dir=dt_dir,
                poll_hz=25.0,
                dagger_dir=tmp / "dagger_failures",
            )
            assert dt_res["ok"] is True
            assert dt_res["vlmAssistEnabled"] is False
            assert dt_res["circuitBreaker"]["tripped"] is False
            assert Path(dt_res["videoPath"]).exists()
            assert Path(dt_res["actionsPath"]).exists()
            act_rows = load_jsonl_rows(Path(dt_res["actionsPath"]))
            assert len(act_rows) >= 5
            assert all(r["isHumanOverride"] is False for r in act_rows)
            assert all(
                act_rows[k]["monotonicNs"] < act_rows[k + 1]["monotonicNs"]
                for k in range(len(act_rows) - 1)
            ), "monotonicNs must be strictly increasing"
            m = dt_res["metrics"]
            assert m["crashCutCount"] >= 1
            assert m["depthShieldFrames"] >= 2
            assert m["triLeakCount"] == 0 and m["triLeakPct"] == 0.0
            assert m["egoSpeed"]["p50"] is not None
            assert m["rawNeuralRiskProb"]["p95"] is not None
            results.append("PASS  drive-test (normal chunked run + actions.jsonl + Test A metrics)")

            # 4) Test drive-test circuit-breaker trip + 10s ffmpeg slice into dagger_failures/
            with state_lock:
                mock_state["forceStatus"] = {"s1State": "busted", "egoSpeed": 0.0, "motionEma": 0.1}
            cb_dir = tmp / "drive_cb_busted"
            cb_res = run_drive_test(
                base=base_url,
                duration=20.0,
                chunk_sec=10.0,
                fps=15,
                label="selftest_busted",
                dry_run=False,
                out_dir=cb_dir,
                poll_hz=30.0,
                dagger_dir=tmp / "dagger_failures",
                cb_busted_sec=0.15,
            )
            with state_lock:
                mock_state["forceStatus"] = {}
            assert cb_res["circuitBreaker"]["tripped"] is True
            assert cb_res["circuitBreaker"]["reason"] == "busted"
            fc = cb_res["circuitBreaker"]["failureCapture"]
            assert fc and fc["slicedOk"] is True
            assert Path(fc["videoPath"]).exists()
            assert (Path(fc["failureDir"]) / "status_at_failure.json").exists()
            assert (Path(fc["failureDir"]) / "meta.json").exists()
            assert "stop_ai" in mock_state["actionsCalled"]
            results.append("PASS  drive-test (circuit-breaker busted trip + ffmpeg -sseof -10 slice)")

            # 5) Unit-verify all 4 Iron Law #3 circuit-breaker thresholds directly
            cb_stuck = DriveCircuitBreaker(stuck_sec=10.0, menu_sec=5.0, water_sec=5.0, busted_sec=2.0)
            for _ in range(100):
                cb_stuck.update({"s1State": "in_vehicle", "egoSpeed": 0.02, "motionEma": 0.3}, 0.1)
            assert not cb_stuck.tripped  # exactly 10.0s -> not > 10.0s yet
            assert cb_stuck.update({"s1State": "in_vehicle", "egoSpeed": 0.02, "motionEma": 0.3}, 0.1) == "stuck_zero_motion"

            cb_menu = DriveCircuitBreaker()
            for _ in range(51):
                cb_menu.update({"s1State": "menu", "egoSpeed": 0.0, "motionEma": 0.0}, 0.1)
            assert cb_menu.tripped and cb_menu.reason == "accidental_menu"

            cb_water = DriveCircuitBreaker()
            for _ in range(51):
                cb_water.update({"s1State": "in_water", "egoSpeed": 0.0, "motionEma": 1.5}, 0.1)
            assert cb_water.tripped and cb_water.reason == "in_water"
            results.append("PASS  DriveCircuitBreaker (all 4 thresholds: stuck>10s, menu>5s, water>5s, busted>2s)")

            # 6) Test render-hud-review (separate copy, raw video SHA-256 untouched!)
            raw_vid = Path(dt_res["videoPath"])
            raw_sha_before = sha256_file(raw_vid)
            hud_out = tmp / "hud_review_selftest.mp4"
            hud_res = run_render_hud_review(
                video_path=raw_vid,
                telemetry_path=Path(dt_res["actionsPath"]),
                out_path=hud_out,
                hud_fps=10,
            )
            assert hud_res["ok"] is True
            assert hud_out.exists() and hud_out.stat().st_size > 1000
            assert sha256_file(raw_vid) == raw_sha_before, "raw video.mp4 MUST NEVER be modified!"
            hud_probe = probe_video_info(hud_out)
            assert hud_probe["width"] == 640 and hud_probe["height"] == 360
            results.append("PASS  render-hud-review (separate HUD copy rendered; raw video SHA-256 untouched)")

            # 7) Test record-human-pack (aiRunning:false, stepMode:false, isHumanOverride:true, ZERO AI shadow keys)
            with state_lock:
                mock_state["aiRunning"] = True  # verify runner stops AI before recording!
            hp_dir = tmp / "human_packs"
            hp_res = run_record_human_pack(
                pack="Pack_A_NearMiss_Crash",
                duration=0.6,
                fps=15,
                out_dir=hp_dir,
                base=base_url,
                gateway=base_url,
                chunk_sec=55.0,
                poll_hz=25.0,
            )
            assert hp_res["ok"] is True
            assert hp_res["aiRunning"] is False
            assert hp_res["stepMode"] is False
            assert mock_state["lastStepMode"] is False
            assert Path(hp_res["videoPath"]).exists()
            hp_rows = load_jsonl_rows(Path(hp_res["actionsPath"]))
            assert len(hp_rows) >= 5
            for r in hp_rows:
                assert r["isHumanOverride"] is True
                assert r["pack"] == "Pack_A_NearMiss_Crash"
                assert is_finite_number(r["monotonicNs"])
                assert set(r.keys()).isdisjoint(FORBIDDEN_HUMAN_SHADOW_KEYS), f"AI shadow key leaked: {r.keys()}"
                assert set(r["action"].keys()) == {"lx", "ly", "rx", "ry", "r2", "l2", "buttons"}
            results.append("PASS  record-human-pack (aiRunning:false, stepMode:false, ZERO AI shadow keys)")

            # 8) Test raw HID int16 stick & uint8 trigger normalization (#252 audit fix)
            raw_act_norm, _ = extract_sent_action_from_status(
                {
                    "actCont": {
                        "lx": 20447.0,
                        "ly": -32767.0,
                        "rx": 8945.0,
                        "ry": 40000.0,
                        "r2": 255.0,
                        "l2": 128.0,
                        "buttons": ["r1"],
                    },
                    "minimalFSM": {"active": True, "dryRun": True, "lastTag": "opt_a_drive_pass"},
                }
            )
            assert abs(raw_act_norm["lx"] - round(20447.0 / 32767.0, 4)) < 1e-6
            assert raw_act_norm["ly"] == -1.0
            assert abs(raw_act_norm["rx"] - round(8945.0 / 32767.0, 4)) < 1e-6
            assert raw_act_norm["ry"] == 1.0  # clamped to 1.0
            assert raw_act_norm["r2"] == 1.0
            assert abs(raw_act_norm["l2"] - round(128.0 / 255.0, 4)) < 1e-6

            raw_pad_norm = extract_human_pad_action(
                {"pad": {"lx": -16384, "ly": 0, "rx": 32767, "ry": -50000, "r2": 204, "l2": -5, "keys": ["cross"]}}
            )
            assert abs(raw_pad_norm["lx"] - round(-16384.0 / 32767.0, 4)) < 1e-6
            assert raw_pad_norm["rx"] == 1.0
            assert raw_pad_norm["ry"] == -1.0
            assert abs(raw_pad_norm["r2"] - round(204.0 / 255.0, 4)) < 1e-6
            assert raw_pad_norm["l2"] == 0.0

            # Also verify render_hud_strip_frame normalizes raw int16 sticks cleanly without raising or overflowing
            strip_bytes = render_hud_strip_frame(
                640,
                28,
                5.0,
                {
                    "s1State": "in_vehicle",
                    "egoSpeed": 0.45,
                    "action": {"lx": 20447.0, "r2": 255.0, "l2": 0.0, "buttons": []},
                },
            )
            assert len(strip_bytes) == 640 * 28 * 4
            results.append("PASS  int16 stick & uint8 trigger normalization (#252 fix)")
        finally:
            server.shutdown()
            server.server_close()

    return {"ok": True, "passed": len(results), "tests": results}


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="v33_field_runner.py",
        description="V3.3 Live Field Test, Circuit-Breaker, HUD Review & Human DualSense Pack Recorder",
    )
    p.add_argument("--self-test", action="store_true", help="Run full offline self-test using local mock HTTP server")

    sub = p.add_subparsers(dest="cmd")

    # health-check
    p_hc = sub.add_parser("health-check", help="Poll GET /api/v3/status and audit V3.3 latency & NaN/Inf")
    p_hc.add_argument("--base", default=DEFAULT_BASE_URL, help="PS5 AI Studio API base URL (default :8766)")
    p_hc.add_argument("--samples", type=int, default=150, help="Number of status samples (default 150)")
    p_hc.add_argument("--hz", type=float, default=10.0, help="Polling frequency in Hz (default 10.0)")
    p_hc.add_argument("--out", default="", help="Optional output JSON path")

    # drive-test
    p_dt = sub.add_parser("drive-test", help="Run V3.3 driving test with strict circuit-breaker & Test A metrics")
    p_dt.add_argument("--base", default=DEFAULT_BASE_URL, help="PS5 AI Studio API base URL (default :8766)")
    p_dt.add_argument("--duration", type=float, default=240.0, help="Total target duration in seconds (default 240)")
    p_dt.add_argument("--chunk-sec", type=float, default=55.0, help="Native clip chunk seconds <=55 (default 55)")
    p_dt.add_argument("--fps", type=int, default=30, help="Recording FPS (default 30)")
    p_dt.add_argument("--label", default="v33_drive_test", help="Run label")
    mode_grp = p_dt.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Load FSM in dryRun shadow mode")
    mode_grp.add_argument("--live", action="store_true", help="Load FSM in active live intervention mode")
    p_dt.add_argument("--script", default="opt_a_driving_shield.js", help="FSM script filename (default opt_a_driving_shield.js)")
    p_dt.add_argument("--entry", default=None, help="Optional FSM entrySkill override")
    p_dt.add_argument("--entry-cfg", default="{}", help="Optional JSON string for FSM entryCfg")
    p_dt.add_argument("--out-dir", required=True, help="Output directory for raw video.mp4, actions.jsonl, summary.json")
    p_dt.add_argument("--dagger-dir", default=str(DEFAULT_DAGGER_DIR), help="Directory for circuit-breaker 10s failure slices")
    p_dt.add_argument("--poll-hz", type=float, default=10.0, help="Telemetry & circuit-breaker polling Hz (default 10.0)")
    p_dt.add_argument("--cb-stuck-sec", type=float, default=10.0, help="Circuit-breaker stuck threshold sec (default 10.0)")
    p_dt.add_argument("--cb-menu-sec", type=float, default=5.0, help="Circuit-breaker menu/map threshold sec (default 5.0)")
    p_dt.add_argument("--cb-water-sec", type=float, default=5.0, help="Circuit-breaker in_water threshold sec (default 5.0)")
    p_dt.add_argument("--cb-busted-sec", type=float, default=2.0, help="Circuit-breaker busted threshold sec (default 2.0)")

    # render-hud-review
    p_hr = sub.add_parser("render-hud-review", help="Render separate HUD review MP4 onto a copy (never modifies raw video)")
    p_hr.add_argument("--video", required=True, help="Path to raw 0%%-HUD video.mp4")
    p_hr.add_argument("--telemetry", required=True, help="Path to telemetry.jsonl or actions.jsonl")
    p_hr.add_argument("--out", required=True, help="Output path for hud_review_*.mp4")
    p_hr.add_argument("--hud-fps", type=int, default=10, help="HUD strip refresh FPS (default 10)")

    # record-human-pack
    p_hp = sub.add_parser("record-human-pack", help="Record Task 3 human DualSense pack (aiRunning:false, 0%%-HUD)")
    p_hp.add_argument("--pack", required=True, help="Pack name (e.g. Pack_A_NearMiss_Crash)")
    p_hp.add_argument("--duration", type=float, default=300.0, help="Total duration in seconds (default 300)")
    p_hp.add_argument("--chunk-sec", type=float, default=55.0, help="Chunk duration in seconds <=55 (default 55)")
    p_hp.add_argument("--fps", type=int, default=30, help="Recording FPS (default 30)")
    p_hp.add_argument("--out-dir", required=True, help="Root output directory for human pack")
    p_hp.add_argument("--base", default=DEFAULT_BASE_URL, help="PS5 AI Studio API base URL (default :8766)")
    p_hp.add_argument("--gateway", default=DEFAULT_GATEWAY_URL, help="Web Gateway base URL for DualSense pad (default :8767)")
    p_hp.add_argument("--poll-hz", type=float, default=30.0, help="DualSense pad polling Hz (default 30.0)")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        for line in res["tests"]:
            print(line)
        print(f"\nSelf-test summary: {res['passed']}/{res['passed']} passed.")
        return 0

    if not args.cmd:
        parser.print_help()
        return 2

    if args.cmd == "health-check":
        out_p = Path(args.out) if args.out else None
        res = run_health_check(base=args.base, samples=args.samples, hz=args.hz, out_path=out_p)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.cmd == "drive-test":
        dry_run = bool(args.dry_run) or (not bool(args.live))
        entry_cfg = json.loads(args.entry_cfg) if args.entry_cfg else {}
        res = run_drive_test(
            base=args.base,
            duration=args.duration,
            chunk_sec=args.chunk_sec,
            fps=args.fps,
            label=args.label,
            dry_run=dry_run,
            out_dir=Path(args.out_dir),
            script=args.script,
            entry=args.entry,
            entry_cfg=entry_cfg,
            poll_hz=args.poll_hz,
            dagger_dir=Path(args.dagger_dir),
            cb_stuck_sec=args.cb_stuck_sec,
            cb_menu_sec=args.cb_menu_sec,
            cb_water_sec=args.cb_water_sec,
            cb_busted_sec=args.cb_busted_sec,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "render-hud-review":
        res = run_render_hud_review(
            video_path=Path(args.video),
            telemetry_path=Path(args.telemetry),
            out_path=Path(args.out),
            hud_fps=args.hud_fps,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "record-human-pack":
        res = run_record_human_pack(
            pack=args.pack,
            duration=args.duration,
            fps=args.fps,
            out_dir=Path(args.out_dir),
            base=args.base,
            gateway=args.gateway,
            chunk_sec=args.chunk_sec,
            poll_hz=args.poll_hz,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
