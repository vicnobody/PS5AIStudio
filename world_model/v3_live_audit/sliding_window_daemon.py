#!/usr/bin/env python3
"""
sliding_window_daemon.py — Zero-rebuild 30-second sliding-window ring buffer collector for PS5 AI Studio (:8766).

Polls:
  - GET <base_url>/api/v3/status at 5 Hz (configurable)
  - GET <base_url>/api/frame.jpg at 2 Hz (configurable)

Maintains a bounded in-memory 30-second rolling deque (evicting samples older than
`window_sec` or exceeding hard caps) and dumps timestamped debug folders matching
Swift `V3SlidingWindowBuffer.dumpToDisk`:
  <output_dir>/YYYYMMDD_HHMMSS_window<N>s/
    ├── telemetry_window.jsonl
    ├── summary.json
    └── frames/
        ├── frame_0000.jpg
        └── ...

Modes:
  --once-sec N        Capture for N seconds, dump the rolling window, print JSON summary, exit 0.
  --dump-on-signal    Run continuously as a rolling 30s ring buffer; dump on SIGUSR1 (stays running)
                      and dump cleanly on SIGINT/SIGTERM before exiting.
  --self-test         Spin up a local mock HTTP server and verify eviction, caps, live polling,
                      signal dump, and strict JSON output (0 NaN/Inf).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import http.server
import json
import math
import os
import pathlib
import shutil
import signal
import socketserver
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Deque, Dict, List, Optional, Tuple


DEFAULT_BASE_URL = "http://127.0.0.1:8766"
DEFAULT_WINDOW_SEC = 30.0
DEFAULT_TELEMETRY_HZ = 5.0
DEFAULT_FRAME_HZ = 2.0
DEFAULT_OUTPUT_DIR = pathlib.Path(__file__).resolve().parent / "debug_windows"


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with 0.0 so strict JSON (allow_nan=False) always succeeds."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return math.isfinite(val) and val != 0
    if isinstance(val, str):
        low = val.strip().lower()
        return low not in ("", "false", "0", "none")
    return False


def _metric_stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"min": 0.0, "max": 0.0, "avg": 0.0, "count": 0}
    return {
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "avg": round(sum(values) / len(values), 4),
        "count": len(values),
    }


def compact_status_sample(raw: Dict[str, Any], ts: float) -> Dict[str, Any]:
    """Extract a compact, strict-JSON telemetry sample from /api/v3/status payload."""
    fsm = raw.get("minimalFSM") if isinstance(raw.get("minimalFSM"), dict) else {}
    sample: Dict[str, Any] = {
        "ts": ts,
        "connected": bool(raw.get("connected", False)),
        "aiRunning": bool(raw.get("aiRunning", False)),
        "streamFPS": raw.get("streamFPS", 0),
        "modelVersion": raw.get("modelVersion", ""),
        "s1State": raw.get("s1State", raw.get("s1", "unknown")),
        "activeIntentNode": raw.get("activeIntentNode", ""),
        "motionEma": raw.get("motionEma", raw.get("motion", 0.0)),
        "rawFrameDiff": raw.get("rawFrameDiff", 0.0),
        "egoSpeed": raw.get("egoSpeed", 0.0),
        "closingRateC": raw.get("closingRateC", 0.0),
        "rawNeuralRiskProb": raw.get("rawNeuralRiskProb", raw.get("riskProb", 0.0)),
        "visionStuckProb": raw.get("visionStuckProb", 0.0),
        "gpsDetected": bool(raw.get("gpsDetected", False)),
        "visionMs": raw.get("visionMs", 0.0),
        "wmMs": raw.get("wmMs", 0.0),
        "fsmActive": bool(fsm.get("active", False)),
        "fsmDryRun": bool(fsm.get("dryRun", False)),
        "fsmEntrySkill": fsm.get("entrySkill", ""),
        "fsmLastTag": fsm.get("lastTag", ""),
        "fsmCallStack": fsm.get("activeCallStack", []),
        "guardFlags": fsm.get("guardFlags", {}),
        "emergencyStop": bool(fsm.get("emergencyStop", False)),
        "stopReason": fsm.get("stopReason", ""),
        "rawAct": raw.get("rawAct", {}),
        "lastAction": fsm.get("lastAction", {}),
    }
    return sanitize_json(sample)


class SlidingWindowRingBuffer:
    """Thread-safe rolling N-second telemetry + JPEG frame ring buffer with strict memory caps."""

    def __init__(
        self,
        window_sec: float = DEFAULT_WINDOW_SEC,
        max_telemetry: int = 600,
        max_frames: int = 90,
    ) -> None:
        self.window_sec = max(1.0, float(window_sec))
        self.max_telemetry = max(1, int(max_telemetry))
        self.max_frames = max(1, int(max_frames))
        self._lock = threading.Lock()
        self._telemetry: Deque[Tuple[float, Dict[str, Any]]] = collections.deque()
        self._frames: Deque[Tuple[float, str, bytes]] = collections.deque()

    def record_telemetry(self, sample: Dict[str, Any], ts: Optional[float] = None) -> None:
        now_ts = time.time() if ts is None else float(ts)
        if not math.isfinite(now_ts):
            now_ts = time.time()
        clean = sanitize_json(sample)
        clean["ts"] = now_ts
        with self._lock:
            self._telemetry.append((now_ts, clean))
            self._evict_locked(self._latest_ts_locked(now_ts))

    def record_frame(self, jpeg_bytes: bytes, ts: Optional[float] = None, tag: str = "") -> None:
        if not jpeg_bytes:
            return
        now_ts = time.time() if ts is None else float(ts)
        if not math.isfinite(now_ts):
            now_ts = time.time()
        with self._lock:
            self._frames.append((now_ts, str(tag), bytes(jpeg_bytes)))
            self._evict_locked(self._latest_ts_locked(now_ts))

    def _latest_ts_locked(self, fallback: float) -> float:
        latest = fallback
        if self._telemetry and self._telemetry[-1][0] > latest:
            latest = self._telemetry[-1][0]
        if self._frames and self._frames[-1][0] > latest:
            latest = self._frames[-1][0]
        return latest

    def _evict_locked(self, ref_ts: float) -> None:
        cutoff = ref_ts - self.window_sec - 1e-9
        while self._telemetry and self._telemetry[0][0] < cutoff:
            self._telemetry.popleft()
        while len(self._telemetry) > self.max_telemetry:
            self._telemetry.popleft()

        while self._frames and self._frames[0][0] < cutoff:
            self._frames.popleft()
        while len(self._frames) > self.max_frames:
            self._frames.popleft()

    def _filtered(
        self, last_sec: Optional[float] = None
    ) -> Tuple[float, List[Tuple[float, Dict[str, Any]]], List[Tuple[float, str, bytes]]]:
        eff_sec = self.window_sec if last_sec is None else max(0.1, min(float(last_sec), self.window_sec))
        with self._lock:
            t_copy = list(self._telemetry)
            f_copy = list(self._frames)

        latest = -math.inf
        for ts, _ in t_copy:
            if ts > latest:
                latest = ts
        for ts, _, _ in f_copy:
            if ts > latest:
                latest = ts
        if not math.isfinite(latest):
            return eff_sec, [], []

        cutoff = latest - eff_sec - 1e-9
        samples = sorted((item for item in t_copy if item[0] >= cutoff), key=lambda x: x[0])
        frames = sorted((item for item in f_copy if item[0] >= cutoff), key=lambda x: x[0])
        return eff_sec, samples, frames

    @staticmethod
    def _build_summary(
        samples: List[Tuple[float, Dict[str, Any]]],
        frames: List[Tuple[float, str, bytes]],
    ) -> Dict[str, Any]:
        ego_speeds: List[float] = []
        risks: List[float] = []
        motions: List[float] = []
        frame_diffs: List[float] = []
        s1_hist: Dict[str, int] = {}
        tag_hist: Dict[str, int] = {}
        guard_triggers: Dict[str, int] = {}

        for _, p in samples:
            v = _finite_float(p.get("egoSpeed"))
            if v is not None:
                ego_speeds.append(v)

            for key in ("rawNeuralRiskProb", "riskProb", "risk"):
                rv = _finite_float(p.get(key))
                if rv is not None:
                    risks.append(rv)
                    break

            for key in ("motionEma", "motion"):
                mv = _finite_float(p.get(key))
                if mv is not None:
                    motions.append(mv)
                    break

            dv = _finite_float(p.get("rawFrameDiff"))
            if dv is not None:
                frame_diffs.append(dv)

            s1 = str(p.get("s1State") or p.get("s1") or "").strip()
            if s1:
                s1_hist[s1] = s1_hist.get(s1, 0) + 1

            fsm = p.get("minimalFSM") if isinstance(p.get("minimalFSM"), dict) else {}
            tag = str(
                p.get("fsmLastTag")
                or p.get("lastTag")
                or p.get("tag")
                or fsm.get("lastTag")
                or ""
            ).strip()
            if tag:
                tag_hist[tag] = tag_hist.get(tag, 0) + 1

            flags = p.get("guardFlags") if isinstance(p.get("guardFlags"), dict) else fsm.get("guardFlags")
            if isinstance(flags, dict):
                for fk, fv in flags.items():
                    if _is_truthy_flag(fv):
                        guard_triggers[str(fk)] = guard_triggers.get(str(fk), 0) + 1

            if bool(p.get("emergencyStop") or fsm.get("emergencyStop")):
                guard_triggers["emergencyStop"] = guard_triggers.get("emergencyStop", 0) + 1
                reason = str(p.get("stopReason") or fsm.get("stopReason") or "").strip()
                if reason:
                    guard_triggers[reason] = guard_triggers.get(reason, 0) + 1

        return {
            "egoSpeed": _metric_stats(ego_speeds),
            "risk": _metric_stats(risks),
            "motion": _metric_stats(motions),
            "rawFrameDiff": _metric_stats(frame_diffs),
            "s1StateHistogram": s1_hist,
            "fsmTagHistogram": tag_hist,
            "guardTriggers": guard_triggers,
            "totalFrameBytes": sum(len(f[2]) for f in frames),
        }

    def snapshot_dict(self, last_sec: Optional[float] = None) -> Dict[str, Any]:
        eff_sec, samples, frames = self._filtered(last_sec)
        all_ts = [s[0] for s in samples] + [f[0] for f in frames]
        start_ts = min(all_ts) if all_ts else 0.0
        end_ts = max(all_ts) if all_ts else 0.0
        return sanitize_json({
            "ok": True,
            "windowSec": round(eff_sec, 3),
            "maxWindowSec": round(self.window_sec, 3),
            "sampleCount": len(samples),
            "frameCount": len(frames),
            "startTs": start_ts,
            "endTs": end_ts,
            "spanSec": round(max(0.0, end_ts - start_ts), 3),
            "samples": [s[1] for s in samples],
            "summary": self._build_summary(samples, frames),
        })

    def dump_to_disk(
        self,
        output_root: pathlib.Path,
        last_sec: Optional[float] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        eff_sec, samples, frames = self._filtered(last_sec)
        all_ts = [s[0] for s in samples] + [f[0] for f in frames]
        start_ts = min(all_ts) if all_ts else 0.0
        end_ts = max(all_ts) if all_ts else 0.0
        span_sec = round(max(0.0, end_ts - start_ts), 3)
        summary = self._build_summary(samples, frames)

        sec_int = max(1, int(round(eff_sec)))
        now_dt = datetime.datetime.now()
        base_name = f"{now_dt.strftime('%Y%m%d_%H%M%S')}_window{sec_int}s"
        folder = pathlib.Path(output_root) / base_name
        if folder.exists():
            folder = pathlib.Path(output_root) / f"{base_name}_{now_dt.microsecond // 1000:03d}"
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        telemetry_path = folder / "telemetry_window.jsonl"
        with telemetry_path.open("w", encoding="utf-8") as fh:
            for _, payload in samples:
                fh.write(json.dumps(sanitize_json(payload), sort_keys=True, allow_nan=False) + "\n")

        frame_manifest: List[Dict[str, Any]] = []
        for idx, (ts, tag, raw_bytes) in enumerate(frames):
            fname = f"frame_{idx:04d}.jpg"
            (frames_dir / fname).write_bytes(raw_bytes)
            frame_manifest.append({
                "index": idx,
                "filename": fname,
                "relativePath": f"frames/{fname}",
                "ts": ts,
                "tag": tag,
                "bytes": len(raw_bytes),
            })

        summary_path = folder / "summary.json"
        summary_doc = sanitize_json({
            "ok": True,
            "createdAt": time.time(),
            "windowSec": round(eff_sec, 3),
            "maxWindowSec": round(self.window_sec, 3),
            "sampleCount": len(samples),
            "frameCount": len(frames),
            "startTs": start_ts,
            "endTs": end_ts,
            "spanSec": span_sec,
            "reason": reason,
            "folderName": folder.name,
            "folderPath": str(folder),
            "telemetryPath": str(telemetry_path),
            "summaryPath": str(summary_path),
            "framesDir": str(frames_dir),
            "frames": frame_manifest,
            "summary": summary,
        })
        summary_path.write_text(
            json.dumps(summary_doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        return sanitize_json({
            "ok": True,
            "folderName": folder.name,
            "folderPath": str(folder),
            "telemetryPath": str(telemetry_path),
            "summaryPath": str(summary_path),
            "framesDir": str(frames_dir),
            "windowSec": round(eff_sec, 3),
            "sampleCount": len(samples),
            "frameCount": len(frames),
            "startTs": start_ts,
            "endTs": end_ts,
            "spanSec": span_sec,
            "reason": reason,
            "summary": summary,
        })


class SlidingWindowCollector:
    """Polls PS5 AI Studio HTTP endpoints into a SlidingWindowRingBuffer."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        window_sec: float = DEFAULT_WINDOW_SEC,
        telemetry_hz: float = DEFAULT_TELEMETRY_HZ,
        frame_hz: float = DEFAULT_FRAME_HZ,
        http_timeout: float = 1.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.telemetry_hz = max(0.5, float(telemetry_hz))
        self.frame_hz = max(0.2, float(frame_hz))
        self.http_timeout = max(0.2, float(http_timeout))
        max_tel = max(60, int(math.ceil(window_sec * self.telemetry_hz)) + 60)
        max_frm = max(15, int(math.ceil(window_sec * self.frame_hz)) + 20)
        self.buffer = SlidingWindowRingBuffer(
            window_sec=window_sec,
            max_telemetry=max_tel,
            max_frames=max_frm,
        )
        self.status_errors = 0
        self.frame_errors = 0
        self._last_tag = ""

    def poll_status_once(self) -> bool:
        url = f"{self.base_url}/api/v3/status"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=self.http_timeout) as resp:
                if resp.status != 200:
                    self.status_errors += 1
                    return False
                body = resp.read()
            raw = json.loads(body.decode("utf-8"))
            if isinstance(raw, dict):
                sample = compact_status_sample(raw, ts=time.time())
                self._last_tag = str(sample.get("fsmLastTag") or sample.get("s1State") or "")
                self.buffer.record_telemetry(sample, ts=sample["ts"])
                return True
        except Exception:
            self.status_errors += 1
        return False

    def poll_frame_once(self) -> bool:
        url = f"{self.base_url}/api/frame.jpg"
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=self.http_timeout) as resp:
                if resp.status != 200:
                    return False
                data = resp.read()
            if data and len(data) >= 4:
                self.buffer.record_frame(data, ts=time.time(), tag=self._last_tag)
                return True
        except Exception:
            self.frame_errors += 1
        return False

    def run_loop(
        self,
        stop_event: threading.Event,
        duration_sec: Optional[float] = None,
        dump_trigger_event: Optional[threading.Event] = None,
        on_dump_trigger: Optional[Any] = None,
    ) -> None:
        t_start = time.monotonic()
        tel_period = 1.0 / self.telemetry_hz
        frm_period = 1.0 / self.frame_hz
        next_tel = t_start
        next_frm = t_start

        while not stop_event.is_set():
            now = time.monotonic()
            if duration_sec is not None and (now - t_start) >= duration_sec:
                break

            if dump_trigger_event is not None and dump_trigger_event.is_set():
                dump_trigger_event.clear()
                if on_dump_trigger is not None:
                    on_dump_trigger()

            if now >= next_tel:
                self.poll_status_once()
                next_tel = max(now + 0.01, next_tel + tel_period)

            now = time.monotonic()
            if now >= next_frm:
                self.poll_frame_once()
                next_frm = max(now + 0.01, next_frm + frm_period)

            wake_at = min(next_tel, next_frm)
            if duration_sec is not None:
                wake_at = min(wake_at, t_start + duration_sec)
            sleep_for = max(0.005, min(0.05, wake_at - time.monotonic()))
            stop_event.wait(timeout=sleep_for)


# ---------------------------------------------------------------------------
# Self-Test Suite (Mock HTTP Server + Eviction + Signal Dump Verification)
# ---------------------------------------------------------------------------

def _make_mock_jpeg(seq: int) -> bytes:
    return bytes([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, seq & 0xFF, (seq >> 8) & 0xFF, 0xFF, 0xD9])


def run_self_test() -> int:
    print("[self-test] Starting sliding_window_daemon.py verification...")
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="sliding_window_selftest_"))
    try:
        # Test 1: Deterministic 30s eviction + bounded caps + summary stats + NaN sanitization
        buf = SlidingWindowRingBuffer(window_sec=30.0, max_telemetry=25, max_frames=10)
        base_ts = 1_700_000_000.0
        for i in range(45):
            ts = base_ts + float(i)
            buf.record_telemetry(
                {
                    "s1State": "in_vehicle" if i % 2 == 0 else "on_foot",
                    "egoSpeed": 0.1 + 0.01 * i,
                    "rawNeuralRiskProb": 0.2 if i < 40 else float("nan"),
                    "motionEma": 1.5,
                    "fsmLastTag": "opt_a_cruise" if i % 3 == 0 else "lockpick_sweep",
                    "guardFlags": {"k3NeedsHotwire": (i % 5 == 0)},
                },
                ts=ts,
            )
            buf.record_frame(_make_mock_jpeg(i), ts=ts, tag=f"f{i}")

        snap = buf.snapshot_dict(last_sec=30.0)
        assert snap["sampleCount"] == 25, f"Expected cap 25, got {snap['sampleCount']}"
        assert snap["frameCount"] == 10, f"Expected frame cap 10, got {snap['frameCount']}"
        assert snap["spanSec"] <= 30.001, f"Expected span <= 30s, got {snap['spanSec']}"
        assert snap["summary"]["guardTriggers"].get("k3NeedsHotwire", 0) > 0
        # Must strictly serialize with allow_nan=False
        json.dumps(snap, allow_nan=False)
        print("  [PASS] 1/4 Eviction, bounded caps, summary stats, and NaN sanitization")

        # Test 2: Mock HTTP server live polling (--once-sec flow)
        req_counter = {"status": 0, "frame": 0}

        class MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                if self.path.startswith("/api/v3/status"):
                    req_counter["status"] += 1
                    idx = req_counter["status"]
                    payload = {
                        "ok": True,
                        "connected": True,
                        "aiRunning": True,
                        "streamFPS": 60,
                        "modelVersion": "V3.3-FlowWarp-PhysRisk",
                        "s1State": "in_vehicle",
                        "motionEma": 2.0 + 0.1 * idx,
                        "rawFrameDiff": 4.2,
                        "egoSpeed": min(0.95, 0.30 + 0.05 * idx),
                        "closingRateC": 0.12,
                        "rawNeuralRiskProb": 0.25,
                        "minimalFSM": {
                            "active": True,
                            "entrySkill": "steal_and_sell_car",
                            "activeCallStack": ["steal_and_sell_car", "opt_a_toggle_shield"],
                            "lastTag": "opt_a_cruise",
                            "guardFlags": {"k3NeedsHotwire": (idx == 2)},
                            "emergencyStop": False,
                        },
                    }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path.startswith("/api/frame.jpg"):
                    req_counter["frame"] += 1
                    jpg = _make_mock_jpeg(req_counter["frame"])
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                else:
                    self.send_response(404)
                    self.end_headers()

        class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()

        try:
            collector = SlidingWindowCollector(
                base_url=f"http://127.0.0.1:{port}",
                window_sec=30.0,
                telemetry_hz=10.0,
                frame_hz=5.0,
            )
            stop_ev = threading.Event()
            collector.run_loop(stop_event=stop_ev, duration_sec=0.85)
            dump_res = collector.buffer.dump_to_disk(
                output_root=tmp_dir / "once_dumps",
                reason="self_test_once",
            )
            assert dump_res["ok"] is True
            assert dump_res["sampleCount"] >= 4, f"Expected >=4 status samples, got {dump_res['sampleCount']}"
            assert dump_res["frameCount"] >= 2, f"Expected >=2 JPEG frames, got {dump_res['frameCount']}"

            folder = pathlib.Path(dump_res["folderPath"])
            tel_file = pathlib.Path(dump_res["telemetryPath"])
            sum_file = pathlib.Path(dump_res["summaryPath"])
            frm_dir = pathlib.Path(dump_res["framesDir"])
            assert folder.is_dir() and "_window30s" in folder.name
            assert tel_file.is_file() and sum_file.is_file() and frm_dir.is_dir()

            lines = [ln for ln in tel_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == dump_res["sampleCount"]
            parsed_rows = [json.loads(ln) for ln in lines]
            assert all(r["s1State"] == "in_vehicle" for r in parsed_rows)
            summary_doc = json.loads(sum_file.read_text(encoding="utf-8"))
            assert summary_doc["summary"]["egoSpeed"]["max"] >= 0.35
            assert summary_doc["summary"]["fsmTagHistogram"].get("opt_a_cruise", 0) == len(lines)
            assert summary_doc["summary"]["guardTriggers"].get("k3NeedsHotwire", 0) >= 1
            assert (frm_dir / "frame_0000.jpg").read_bytes().startswith(b"\xff\xd8")
            print(
                f"  [PASS] 2/4 Mock HTTP live capture ({dump_res['sampleCount']} samples, "
                f"{dump_res['frameCount']} frames) + disk dump"
            )

            # Test 3: Signal-triggered dump callback while daemon loop stays running
            sig_dumps: List[Dict[str, Any]] = []
            sig_stop = threading.Event()
            sig_trigger = threading.Event()
            sig_collector = SlidingWindowCollector(
                base_url=f"http://127.0.0.1:{port}",
                window_sec=30.0,
                telemetry_hz=10.0,
                frame_hz=5.0,
            )

            def _do_sig_dump() -> None:
                res = sig_collector.buffer.dump_to_disk(
                    output_root=tmp_dir / "signal_dumps",
                    reason="sigusr1_test",
                )
                sig_dumps.append(res)

            worker = threading.Thread(
                target=sig_collector.run_loop,
                kwargs={
                    "stop_event": sig_stop,
                    "duration_sec": None,
                    "dump_trigger_event": sig_trigger,
                    "on_dump_trigger": _do_sig_dump,
                },
                daemon=True,
            )
            worker.start()
            time.sleep(0.35)
            sig_trigger.set()
            time.sleep(0.25)
            sig_stop.set()
            worker.join(timeout=2.0)

            assert len(sig_dumps) == 1 and sig_dumps[0]["ok"] is True
            assert sig_dumps[0]["sampleCount"] >= 2
            assert pathlib.Path(sig_dumps[0]["summaryPath"]).is_file()
            print(f"  [PASS] 3/4 Signal-triggered non-exiting dump ({sig_dumps[0]['sampleCount']} samples)")
        finally:
            server.shutdown()
            server.server_close()

        # Test 4: Error resilience when server is unreachable (never crashes)
        dead_collector = SlidingWindowCollector(
            base_url="http://127.0.0.1:1",
            window_sec=30.0,
            http_timeout=0.2,
        )
        assert dead_collector.poll_status_once() is False
        assert dead_collector.poll_frame_once() is False
        assert dead_collector.status_errors == 1
        assert dead_collector.frame_errors == 1
        empty_dump = dead_collector.buffer.dump_to_disk(tmp_dir / "empty_dumps", reason="offline_test")
        assert empty_dump["ok"] is True and empty_dump["sampleCount"] == 0
        print("  [PASS] 4/4 Offline/error resilience and empty dump integrity")

        print("[self-test] ALL 4/4 CHECKS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone 30-second sliding-window ring buffer daemon for PS5 AI Studio (:8766)."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="PS5 AI Studio LAN server URL")
    parser.add_argument("--window-sec", type=float, default=DEFAULT_WINDOW_SEC, help="Rolling window length in seconds")
    parser.add_argument("--telemetry-hz", type=float, default=DEFAULT_TELEMETRY_HZ, help="Status poll rate in Hz")
    parser.add_argument("--frame-hz", type=float, default=DEFAULT_FRAME_HZ, help="JPEG frame poll rate in Hz")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory for timestamped debug window dumps",
    )
    parser.add_argument("--reason", default="", help="Optional diagnostic reason recorded in summary.json")
    parser.add_argument(
        "--once-sec",
        type=float,
        default=None,
        help="Capture for N seconds against --base-url, dump the rolling window, and exit",
    )
    parser.add_argument(
        "--dump-on-signal",
        action="store_true",
        help="Run continuously; dump on SIGUSR1 (stays running) and dump on SIGINT/SIGTERM before exiting",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-contained mock HTTP server verification suite and exit",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    collector = SlidingWindowCollector(
        base_url=args.base_url,
        window_sec=args.window_sec,
        telemetry_hz=args.telemetry_hz,
        frame_hz=args.frame_hz,
    )

    if args.once_sec is not None:
        capture_sec = max(0.2, float(args.once_sec))
        stop_event = threading.Event()
        collector.run_loop(stop_event=stop_event, duration_sec=capture_sec)
        result = collector.buffer.dump_to_disk(
            output_root=args.output_dir,
            last_sec=min(args.window_sec, max(1.0, capture_sec)),
            reason=args.reason or f"once_{capture_sec:g}s",
        )
        result["statusErrors"] = collector.status_errors
        result["frameErrors"] = collector.frame_errors
        print(json.dumps(sanitize_json(result), indent=2, sort_keys=True, allow_nan=False))
        return 0 if result.get("ok") else 1

    # Default or --dump-on-signal continuous daemon mode
    stop_event = threading.Event()
    dump_trigger = threading.Event()

    def _handle_usr1(_signum: int, _frame: Any) -> None:
        dump_trigger.set()

    def _handle_term(_signum: int, _frame: Any) -> None:
        stop_event.set()

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _handle_usr1)
    signal.signal(signal.SIGINT, _handle_term)
    signal.signal(signal.SIGTERM, _handle_term)

    def _dump_now(reason_tag: str) -> None:
        res = collector.buffer.dump_to_disk(
            output_root=args.output_dir,
            last_sec=args.window_sec,
            reason=args.reason or reason_tag,
        )
        print(json.dumps(sanitize_json(res), sort_keys=True, allow_nan=False), flush=True)

    print(
        f"[sliding_window_daemon] PID={os.getpid()} polling {args.base_url} "
        f"(window={args.window_sec}s, tel={args.telemetry_hz}Hz, frame={args.frame_hz}Hz). "
        f"Send SIGUSR1 to dump without stopping, or Ctrl-C/SIGTERM to dump & exit.",
        file=sys.stderr,
        flush=True,
    )
    collector.run_loop(
        stop_event=stop_event,
        duration_sec=None,
        dump_trigger_event=dump_trigger,
        on_dump_trigger=lambda: _dump_now("sigusr1"),
    )
    if args.dump_on_signal or True:
        _dump_now("shutdown_signal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
