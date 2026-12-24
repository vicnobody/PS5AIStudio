#!/usr/bin/env python3
"""
V3 Lightweight 10-Second Live Clip Capture & Triage Tool
========================================================
對 127.0.0.1:8766 連續擷取 10 秒乾淨 /api/frame.jpg（預設 2 FPS = 20 幀）
＋同步記錄每秒 GET /api/v3/status 遙測，自動以 ffmpeg 合成 H.264 .mp4
存入 world_model/v3_live_audit/clips_staging/<ts>.mp4 + .json，
供 coordinator 直接用 read_file 觀看影片判讀後決策：
  - --keep <clip_path> --label <name> --note <zh> [--export-hard-example]
    永久保存至 world_model/v3_live_audit/clips_kept/（可選匯入 v3_hard_examples/labels.jsonl）
  - --discard <clip_path>
    直接刪除無用/鬼打牆的 10 秒影片、遙測 JSON 與暫存幀，節省磁碟且零毒化！
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
AUDIT_DIR = PROJECT_ROOT / "world_model" / "v3_live_audit"
DEFAULT_STAGING_DIR = AUDIT_DIR / "clips_staging"
DEFAULT_KEPT_DIR = AUDIT_DIR / "clips_kept"
DEFAULT_HARD_EXAMPLES_DIR = PROJECT_ROOT / "world_model" / "v3_hard_examples"


def utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def is_valid_jpeg_bytes(data: bytes, min_bytes: int = 256) -> bool:
    return bool(data) and len(data) >= min_bytes and data[:2] == b"\xff\xd8"


def _synthesize_valid_jpeg(
    width: int = 160,
    height: int = 120,
    color: Tuple[int, int, int] = (48, 128, 210),
) -> bytes:
    """Generate a real, decodable JPEG image in memory with zero external file dependencies."""
    try:
        from PIL import Image  # type: ignore

        img = Image.new("RGB", (width, height), color)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        data = buf.getvalue()
        if is_valid_jpeg_bytes(data):
            return data
    except Exception:
        pass

    ff = _find_ffmpeg()
    if ff:
        r, g, b = (max(0, min(255, int(c))) for c in color)
        hex_col = f"0x{r:02x}{g:02x}{b:02x}"
        proc = subprocess.run(
            [
                ff, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={hex_col}:s={width}x{height}:d=0.1",
                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-",
            ],
            capture_output=True,
        )
        if proc.returncode == 0 and is_valid_jpeg_bytes(proc.stdout):
            return proc.stdout

    raise RuntimeError("Cannot synthesize valid JPEG: neither Pillow (PIL) nor ffmpeg is available")


def _http_get_bytes(url: str, timeout: float = 2.0) -> Tuple[int, bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception:
        return 0, b""


def _http_get_json(url: str, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
    code, raw = _http_get_bytes(url, timeout=timeout)
    if code != 200 or not raw:
        return code, {}
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
        return code, obj if isinstance(obj, dict) else {}
    except Exception:
        return code, {}


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 3.5) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                obj = json.loads(raw) if raw else {}
            except Exception:
                obj = {}
            return resp.status, obj if isinstance(obj, dict) else {}
    except urllib.error.HTTPError as e:
        return e.code, {"ok": False, "error": str(e)}
    except Exception as exc:
        return 0, {"ok": False, "error": str(exc)}


def _sanitize_hard_example(
    *,
    ground_truth_s1: str,
    sub_label: str,
    button: str,
    note: str,
    lx: float = 0.0,
    ly: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
    r2: float = 0.0,
    l2: float = 0.0,
    r2_min: Optional[float] = None,
    sequence: Optional[List[Any]] = None,
    flags: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Anti-poisoning guard (V3 Red-Team #182 + V3.1 continuous stick/trigger & QTE rx/ry preservation)."""
    gt = (ground_truth_s1 or "in_vehicle").strip().lower()
    sub = (sub_label or "clip_kept").strip().lower()
    btn = (button or "none").strip().lower()
    out_note = (note or "").strip()

    if "photo_mode" in sub and btn == "triangle":
        btn = "circle"
        out_note = f"{out_note} | [PHOTO_MODE_GUARD] 修正 triangle -> circle"
    if (gt == "map" or "map_menu" in sub or "wrong_menu" in sub) and btn == "dpad_right":
        if not any(k in out_note.lower() for k in ("搜尋噴漆店", "找商店", "設定目的地", "search map")):
            btn = "circle"
            out_note = f"{out_note} | [EXPLORE_MAP_EXIT_GUARD] 修正 dpad_right -> circle"

    clean_action: Dict[str, Any] = {
        "button": btn,
        "lx": round(max(-1.0, min(1.0, float(lx))), 3),
        "ly": round(max(-1.0, min(1.0, float(ly))), 3),
        "rx": round(max(-1.0, min(1.0, float(rx))), 3),
        "ry": round(max(-1.0, min(1.0, float(ry))), 3),
        "r2": round(max(0.0, min(1.0, float(r2))), 3),
        "l2": round(max(0.0, min(1.0, float(l2))), 3),
        "r2_min": round(max(0.0, min(1.0, float(r2_min))), 3) if r2_min is not None else None,
        "sequence": list(sequence) if isinstance(sequence, list) else None,
        "flags": [str(f).strip() for f in (flags or []) if str(f).strip()],
    }
    return clean_action, out_note


def _find_ffmpeg() -> Optional[str]:
    for cand in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if cand and Path(cand).is_file():
            return cand
    return None


def _find_cv2_python() -> Optional[str]:
    for cand in (
        PROJECT_ROOT / "local_d1" / ".venv" / "bin" / "python",
        PROJECT_ROOT / "world_model" / ".venv_cm" / "bin" / "python",
    ):
        if cand.is_file():
            return str(cand)
    return None


def _encode_frames_to_mp4(frames_dir: Path, out_mp4: Path, fps: float) -> Tuple[bool, str]:
    jpgs = sorted(frames_dir.glob("frame_*.jpg"))
    if not jpgs:
        return False, "no frame_*.jpg files to encode"

    # 1. Prefer ffmpeg H.264 if installed
    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin:
        pattern = str(frames_dir / "frame_%04d.jpg")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            f"{fps:g}",
            "-i",
            pattern,
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size >= 512:
            return True, ""

    # 2. Fallback: in-process OpenCV macOS AVFoundation H.264 (avc1)
    try:
        import cv2  # type: ignore

        first = cv2.imread(str(jpgs[0]))
        if first is None:
            return False, f"cv2 failed to read {jpgs[0]}"
        h, w = first.shape[:2]
        w_even, h_even = max(2, (w // 2) * 2), max(2, (h // 2) * 2)
        vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), float(fps), (w_even, h_even))
        if not vw.isOpened():
            vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w_even, h_even))
        if vw.isOpened():
            for jp in jpgs:
                im = cv2.imread(str(jp))
                if im is None:
                    continue
                if im.shape[1] != w_even or im.shape[0] != h_even:
                    im = cv2.resize(im, (w_even, h_even))
                vw.write(im)
            vw.release()
            if out_mp4.is_file() and out_mp4.stat().st_size >= 512:
                return True, ""
    except Exception:
        pass

    # 3. Fallback: invoke project venv python with OpenCV H.264 (avc1)
    cv2_py = _find_cv2_python()
    if cv2_py:
        helper = (
            "import sys, cv2; from pathlib import Path; "
            "fdir, outp, fps = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]); "
            "jpgs = sorted(fdir.glob('frame_*.jpg')); "
            "im0 = cv2.imread(str(jpgs[0])); h, w = im0.shape[:2]; "
            "we, he = max(2, (w//2)*2), max(2, (h//2)*2); "
            "vw = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*'avc1'), fps, (we, he)); "
            "assert vw.isOpened(); "
            "[vw.write(cv2.resize(im, (we, he)) if (im.shape[1]!=we or im.shape[0]!=he) else im) "
            "for jp in jpgs for im in [cv2.imread(str(jp))] if im is not None]; "
            "vw.release()"
        )
        proc = subprocess.run([cv2_py, "-c", helper, str(frames_dir), str(out_mp4), f"{fps:g}"], capture_output=True, text=True)
        if proc.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size >= 512:
            return True, ""
        return False, (proc.stderr or proc.stdout or f"cv2 helper exit {proc.returncode}").strip()

    return False, "neither ffmpeg nor OpenCV H.264 encoder available"


def _resolve_clip_bundle(clip_path_str: str) -> Tuple[Path, Path, Path]:
    """Return (mp4_path, json_path, frames_dir) for a given clip path (with or without .mp4/.json suffix)."""
    p = Path(clip_path_str).expanduser()
    if not p.is_absolute():
        cand = Path.cwd() / p
        if not cand.exists() and (DEFAULT_STAGING_DIR / p.name).exists():
            cand = DEFAULT_STAGING_DIR / p.name
        p = cand
    stem_base = p.with_suffix("") if p.suffix in (".mp4", ".json") else p
    mp4_path = stem_base.with_suffix(".mp4")
    json_path = stem_base.with_suffix(".json")
    frames_dir = stem_base.parent / f"{stem_base.name}_frames"
    return mp4_path, json_path, frames_dir


def capture_clip(
    *,
    base_url: str,
    duration: float,
    fps: float,
    staging_dir: Path,
    step_mode: bool = False,
    _http_post_fn: Any = None,
    _http_get_bytes_fn: Any = None,
    _http_get_json_fn: Any = None,
) -> Dict[str, Any]:
    post_json = _http_post_fn or _http_post_json
    get_bytes = _http_get_bytes_fn or _http_get_bytes
    get_json = _http_get_json_fn or _http_get_json

    staging_dir.mkdir(parents=True, exist_ok=True)
    ts_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    frames_dir = staging_dir / f"{ts_id}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = staging_dir / f"{ts_id}.mp4"
    json_path = staging_dir / f"{ts_id}.json"

    base = base_url.rstrip("/")
    target_frames = max(1, int(round(duration * fps)))
    frame_interval = 1.0 / max(0.5, fps)

    t0 = time.time()
    started_iso = utc_iso(t0)
    telemetry_rows: List[Dict[str, Any]] = []
    captured_frames: List[str] = []
    last_tel_ts = -1e9
    ai_started = False
    start_ai_code = 0
    ai_stopped = False
    stop_ai_code = 0

    if step_mode:
        start_ai_code, _ = post_json(f"{base}/api/action", {"action": "start_ai"})
        ai_started = (start_ai_code == 200)

    try:
        for idx in range(target_frames):
            slot_start = t0 + idx * frame_interval
            now = time.time()
            if slot_start > now:
                time.sleep(slot_start - now)
            ts_now = time.time()

            # 1. Capture clean raw frame from /api/frame.jpg (ZERO HUD overlay)
            code, jpeg_bytes = get_bytes(f"{base}/api/frame.jpg", timeout=2.0)
            if code == 200 and is_valid_jpeg_bytes(jpeg_bytes):
                f_idx = len(captured_frames) + 1
                f_name = f"frame_{f_idx:04d}.jpg"
                (frames_dir / f_name).write_bytes(jpeg_bytes)
                captured_frames.append(f_name)

            # 2. Sample /api/v3/status every ~1.0s (always on first and last frame)
            if (ts_now - last_tel_ts) >= 0.95 or idx == 0 or idx == target_frames - 1:
                scode, st = get_json(f"{base}/api/v3/status", timeout=2.0)
                if scode == 200 and st:
                    act_c = st.get("actCont") or {}
                    telemetry_rows.append({
                        "tSec": round(ts_now - t0, 2),
                        "timestamp": utc_iso(ts_now),
                        "modelVersion": st.get("modelVersion", ""),
                        "isV3": bool(st.get("isV3", False)),
                        "aiRunning": bool(st.get("aiRunning", False)),
                        "vlmTuningActive": bool(st.get("vlmTuningActive", False)),
                        "activeIntentNode": st.get("activeIntentNode", ""),
                        "activeIntentIndex": st.get("activeIntentIndex", 0),
                        "intentProgress": st.get("intentProgress", ""),
                        "stageRegressionCount": int(st.get("stageRegressionCount") or 0),
                        "s1State": st.get("s1State", "unknown"),
                        "s1QTE": st.get("s1QTE", "none"),
                        "fsmOverride": st.get("fsmOverride", ""),
                        "motionEma": round(float(st.get("motionEma") or 0.0), 3),
                        "hasRoad": bool(st.get("hasRoad", False)),
                        "hasGpsAux": bool(st.get("hasGpsAux", False)),
                        "gpsDetected": bool(st.get("gpsDetected", False)),
                        "hasMarkedSprayShop": bool(st.get("hasMarkedSprayShop", False)),
                        "depthClearanceLCR": st.get("depthClearanceLCR"),
                        "r2": round(float(act_c.get("r2") or 0.0) / 255.0, 3),
                        "l2": round(float(act_c.get("l2") or 0.0) / 255.0, 3),
                        "lx": round(float(act_c.get("lx") or 0.0) / 32767.0, 3),
                        "activeKeys": act_c.get("activeKeys") or [],
                        "v3LiveOCRCount": int(st.get("v3LiveOCRCount") or 0),
                        "v3LiveOCRSample": st.get("v3LiveOCRSample") or [],
                        "explanationZh": st.get("explanationZh", ""),
                    })
                    last_tel_ts = ts_now
    finally:
        if step_mode:
            stop_ai_code, _ = post_json(f"{base}/api/action", {"action": "stop_ai"})
            if stop_ai_code != 200:
                time.sleep(0.15)
                stop_ai_code, _ = post_json(f"{base}/api/action", {"action": "stop_ai"})
            ai_stopped = (stop_ai_code == 200)

    t1 = time.time()
    mp4_ok = False
    mp4_err = ""
    if captured_frames:
        mp4_ok, mp4_err = _encode_frames_to_mp4(frames_dir, mp4_path, fps=fps)
    else:
        mp4_err = "no valid frames captured from /api/frame.jpg"

    meta: Dict[str, Any] = {
        "clipId": ts_id,
        "status": "staging",
        "baseUrl": base,
        "stepMode": step_mode,
        "aiStartedBeforeCapture": ai_started,
        "startAiHttpCode": start_ai_code,
        "aiStoppedAfterCapture": ai_stopped,
        "stopAiHttpCode": stop_ai_code,
        "startedAt": started_iso,
        "endedAt": utc_iso(t1),
        "durationSec": round(t1 - t0, 2),
        "targetFps": fps,
        "capturedFrameCount": len(captured_frames),
        "mp4Path": str(mp4_path) if mp4_ok else "",
        "mp4Bytes": mp4_path.stat().st_size if mp4_ok else 0,
        "framesDir": str(frames_dir),
        "encodeOk": mp4_ok,
        "encodeError": mp4_err,
        "telemetryCount": len(telemetry_rows),
        "telemetry": telemetry_rows,
    }
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _extract_mp4_frame_bytes(mp4_path: Path, frame_index: int) -> bytes:
    """Extract a specific 0-based frame index from mp4_path as JPEG bytes (falls back to frame 0 if out of range)."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tmp_jpg = Path(tf.name)
    try:
        ff = _find_ffmpeg()
        if ff:
            idx = max(0, int(frame_index))
            cmd = [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(mp4_path),
                "-vf", f"select=eq(n\\,{idx})",
                "-vsync", "0",
                "-frames:v", "1",
                str(tmp_jpg),
            ]
            subprocess.run(cmd, check=False, capture_output=True)
            data = tmp_jpg.read_bytes() if tmp_jpg.is_file() else b""
            if is_valid_jpeg_bytes(data):
                return data
            # Fallback to frame 0 if requested index exceeded actual encoded frames
            if idx > 0:
                subprocess.run(
                    [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(mp4_path), "-frames:v", "1", str(tmp_jpg)],
                    check=False,
                    capture_output=True,
                )
                data = tmp_jpg.read_bytes() if tmp_jpg.is_file() else b""
                if is_valid_jpeg_bytes(data):
                    return data
        else:
            cv2_py = _find_cv2_python()
            if cv2_py:
                helper = (
                    "import sys, cv2; c=cv2.VideoCapture(sys.argv[1]); "
                    "idx=max(0, int(sys.argv[3])); c.set(cv2.CAP_PROP_POS_FRAMES, idx); "
                    "ok, im = c.read(); "
                    "if (not ok or im is None) and idx > 0: c.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, im = c.read(); "
                    "c.release(); ok and im is not None and cv2.imwrite(sys.argv[2], im)"
                )
                subprocess.run(
                    [cv2_py, "-c", helper, str(mp4_path), str(tmp_jpg), str(max(0, int(frame_index)))],
                    check=False,
                    capture_output=True,
                )
                data = tmp_jpg.read_bytes() if tmp_jpg.is_file() else b""
                if is_valid_jpeg_bytes(data):
                    return data
        return b""
    finally:
        tmp_jpg.unlink(missing_ok=True)


def _select_telemetry_for_frame(
    meta: Dict[str, Any],
    chosen_frame_idx: int,
    total_frames: int,
    explicit_frame_index: bool,
) -> Tuple[Dict[str, Any], int]:
    """Map chosen_frame_idx accurately onto meta['telemetry'] via targetFps/tSec or proportional index."""
    tel_list = meta.get("telemetry") or []
    if not tel_list:
        return {}, -1
    if not explicit_frame_index:
        mid = len(tel_list) // 2
        return tel_list[mid], mid

    fps = float(meta.get("targetFps") or 0.0)
    if fps > 0.0 and all(isinstance(row, dict) and isinstance(row.get("tSec"), (int, float)) for row in tel_list):
        target_t = chosen_frame_idx / fps
        best_idx = min(range(len(tel_list)), key=lambda i: abs(float(tel_list[i]["tSec"]) - target_t))
        return tel_list[best_idx], best_idx

    if total_frames > 1:
        frac = max(0.0, min(1.0, chosen_frame_idx / float(total_frames - 1)))
        mapped_idx = min(len(tel_list) - 1, max(0, int(round(frac * (len(tel_list) - 1)))))
        return tel_list[mapped_idx], mapped_idx

    clamped = min(len(tel_list) - 1, max(0, chosen_frame_idx))
    return tel_list[clamped], clamped


def keep_clip(
    *,
    clip_path_str: str,
    label: str,
    note: str,
    kept_dir: Path,
    export_hard_example: bool,
    hard_examples_dir: Path,
    ground_truth_s1: str = "",
    button: str = "none",
    lx: float = 0.0,
    ly: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
    r2: float = 0.0,
    l2: float = 0.0,
    frame_index: int = -1,
) -> Dict[str, Any]:
    mp4_src, json_src, frames_src = _resolve_clip_bundle(clip_path_str)
    if not mp4_src.is_file() and not json_src.is_file():
        raise FileNotFoundError(f"Clip not found: {clip_path_str}")

    kept_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (label or "kept").strip()).strip("_")[:48] or "kept"
    base_name = f"{mp4_src.stem}_{slug}"
    mp4_dst = kept_dir / f"{base_name}.mp4"
    json_dst = kept_dir / f"{base_name}.json"

    meta: Dict[str, Any] = {}
    if json_src.is_file():
        meta = json.loads(json_src.read_text(encoding="utf-8"))

    exported_record: Optional[Dict[str, Any]] = None
    duplicate_skipped = False
    if export_hard_example:
        # Select a clean JPEG frame from staging frames_dir (or extract requested frame_index from mp4 if frames_dir is gone)
        frame_bytes = b""
        total_frames = int(meta.get("capturedFrameCount") or 0)
        chosen_frame_idx = 0
        explicit_idx = frame_index >= 0

        if frames_src.is_dir():
            jpgs = sorted(frames_src.glob("frame_*.jpg"))
            if jpgs:
                total_frames = len(jpgs)
                chosen_frame_idx = frame_index if (0 <= frame_index < len(jpgs)) else (len(jpgs) // 2)
                frame_bytes = jpgs[chosen_frame_idx].read_bytes()

        if not is_valid_jpeg_bytes(frame_bytes) and mp4_src.is_file():
            if explicit_idx:
                chosen_frame_idx = min(frame_index, total_frames - 1) if total_frames > 0 else frame_index
            else:
                chosen_frame_idx = (total_frames // 2) if total_frames > 0 else 0
            frame_bytes = _extract_mp4_frame_bytes(mp4_src, chosen_frame_idx)

        if not is_valid_jpeg_bytes(frame_bytes):
            raise RuntimeError("Cannot export hard example: no valid clean JPEG frame available")

        picked_tel, tel_idx = _select_telemetry_for_frame(
            meta=meta,
            chosen_frame_idx=chosen_frame_idx,
            total_frames=total_frames,
            explicit_frame_index=explicit_idx,
        )
        s1_pred = str(picked_tel.get("s1State") or "unknown")
        gt_s1 = (ground_truth_s1 or "").strip() or (s1_pred if s1_pred != "unknown" else "in_vehicle")
        exp_action, clean_note = _sanitize_hard_example(
            ground_truth_s1=gt_s1,
            sub_label=slug,
            button=button,
            note=note or f"10s 實機影片人工判讀保留 ({slug})",
            lx=lx,
            ly=ly,
            rx=rx,
            ry=ry,
            r2=r2,
            l2=l2,
        )

        he_frames = hard_examples_dir / "frames"
        he_labels = hard_examples_dir / "labels.jsonl"
        he_frames.mkdir(parents=True, exist_ok=True)
        he_labels.parent.mkdir(parents=True, exist_ok=True)
        dst_jpg_name = f"{base_name}_clip.jpg"
        dst_rel = f"frames/{dst_jpg_name}"

        action_sig = json.dumps(exp_action, sort_keys=True, ensure_ascii=False)
        ev_hash = hashlib.sha1(f"{base_name}:f{chosen_frame_idx}:{gt_s1}:{action_sig}".encode()).hexdigest()[:16]

        # Deduplication check against existing labels.jsonl
        existing_hashes = set()
        existing_images = set()
        if he_labels.is_file():
            with he_labels.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if obj.get("auditEventHash"):
                            existing_hashes.add(str(obj["auditEventHash"]))
                        if obj.get("imagePath"):
                            existing_images.add(str(obj["imagePath"]))
                    except Exception:
                        continue

        try:
            portable_clip_path = str(mp4_dst.relative_to(PROJECT_ROOT))
        except ValueError:
            portable_clip_path = str(mp4_dst)

        candidate_record = {
            "timestamp": utc_iso(),
            "imagePath": dst_rel,
            "source": "v3_10s_clip_kept",
            "verified": True,
            "reviewStatus": "verified_manual",
            "verificationTier": "live_v3_verified",
            "auditEventHash": ev_hash,
            "clipPath": portable_clip_path,
            "selectedFrameIndex": chosen_frame_idx,
            "selectedTelemetryIndex": tel_idx,
            "s1Predicted": s1_pred,
            "groundTruthS1": gt_s1,
            "subLabel": slug,
            "minimapVisible": gt_s1 not in ("map", "menu", "loading", "cutscene"),
            "expectedAction": exp_action,
            "rawVlmAction": "",
            "workaroundRule": f"v3_clip_{slug}",
            "sampleWeight": 6.0,
            "note": clean_note,
            "modelVersion": str(picked_tel.get("modelVersion") or "V3-EgoMemory-RoPE"),
            "activeIntentNode": str(picked_tel.get("activeIntentNode") or ""),
        }

        if ev_hash in existing_hashes or dst_rel in existing_images:
            duplicate_skipped = True
        else:
            (he_frames / dst_jpg_name).write_bytes(frame_bytes)
            with he_labels.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(candidate_record, ensure_ascii=False) + "\n")
            exported_record = candidate_record

    if mp4_src.is_file():
        shutil.move(str(mp4_src), str(mp4_dst))

    meta["status"] = "kept"
    meta["keptAt"] = utc_iso()
    meta["label"] = slug
    meta["note"] = note
    meta["mp4Path"] = str(mp4_dst) if mp4_dst.is_file() else ""
    if exported_record is not None:
        meta["exportedHardExample"] = exported_record
    json_dst.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if json_src.is_file() and json_src != json_dst:
        json_src.unlink(missing_ok=True)

    # Clean up staging raw frames folder once archived
    if frames_src.is_dir():
        shutil.rmtree(frames_src, ignore_errors=True)

    return {
        "ok": True,
        "action": "kept",
        "mp4Path": str(mp4_dst),
        "jsonPath": str(json_dst),
        "exportedHardExample": exported_record,
        "duplicateSkipped": duplicate_skipped,
    }


def discard_clip(clip_path_str: str) -> Dict[str, Any]:
    mp4_src, json_src, frames_src = _resolve_clip_bundle(clip_path_str)
    removed: List[str] = []
    if mp4_src.is_file():
        mp4_src.unlink()
        removed.append(str(mp4_src))
    if json_src.is_file():
        json_src.unlink()
        removed.append(str(json_src))
    if frames_src.is_dir():
        shutil.rmtree(frames_src)
        removed.append(str(frames_src))
    return {"ok": True, "action": "discarded", "removed": removed}


def run_self_test() -> int:
    """Portable deterministic unit self-test (zero external file dependencies):
    1) Synthesizes distinct valid JPEGs in a temporary directory and encodes H.264 .mp4.
    2) Tests --keep + --export-hard-example anti-poisoning (dpad_right -> circle) + reviewStatus='verified_manual'.
    3) Tests continuous stick/trigger flags (--lx/--ly/--rx/--ry/--r2/--l2), rx/ry preservation,
       and --frame-index alignment for BOTH telemetry index AND direct MP4 frame extraction.
    4) Tests deduplication guard on re-exporting duplicate clip/frame.
    5) Tests --discard clean removal and --step-mode start/stop + exception safety.
    """
    palette = [
        (220, 40, 40),   # frame 0: red
        (40, 200, 40),   # frame 1: green
        (40, 60, 220),   # frame 2: blue
        (220, 210, 40),  # frame 3: yellow
        (210, 40, 210),  # frame 4: magenta
        (40, 210, 210),  # frame 5: cyan
    ]
    synth_frames = [_synthesize_valid_jpeg(160, 120, color=c) for c in palette]
    sample_bytes = synth_frames[0]

    with tempfile.TemporaryDirectory(prefix="v3_clip_selftest_") as tmp:
        tmp_path = Path(tmp)
        staging = tmp_path / "clips_staging"
        kept = tmp_path / "clips_kept"
        he_dir = tmp_path / "v3_hard_examples"
        staging.mkdir()

        def make_dummy_clip(clip_id: str, telemetry: Optional[List[Dict[str, Any]]] = None) -> Path:
            fdir = staging / f"{clip_id}_frames"
            fdir.mkdir(parents=True)
            for idx, jpg_data in enumerate(synth_frames, 1):
                (fdir / f"frame_{idx:04d}.jpg").write_bytes(jpg_data)
            mp4_p = staging / f"{clip_id}.mp4"
            ok, err = _encode_frames_to_mp4(fdir, mp4_p, fps=2.0)
            assert ok, f"H.264 mp4 encode failed: {err}"
            assert mp4_p.is_file() and mp4_p.stat().st_size > 512
            tel_rows = telemetry or [
                {"tSec": 0.0, "s1State": "on_foot", "activeIntentNode": "find_car", "modelVersion": "V3-EgoMemory-RoPE"},
                {"tSec": 1.0, "s1State": "map", "activeIntentNode": "mark_paynspray_map", "modelVersion": "V3-EgoMemory-RoPE"},
                {"tSec": 2.0, "s1State": "in_vehicle", "activeIntentNode": "drive_to_paynspray", "modelVersion": "V3-EgoMemory-RoPE"},
            ]
            (staging / f"{clip_id}.json").write_text(
                json.dumps({
                    "clipId": clip_id,
                    "status": "staging",
                    "targetFps": 2.0,
                    "capturedFrameCount": len(synth_frames),
                    "telemetry": tel_rows,
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            return mp4_p

        # 1. Test --keep + --export-hard-example (anti-poisoning dpad_right -> circle + reviewStatus='verified_manual')
        mp4_a = make_dummy_clip("20261224_000001")
        res_keep = keep_clip(
            clip_path_str=str(mp4_a),
            label="map_menu_escape",
            note="誤入探索地圖應強制按○離開",
            kept_dir=kept,
            export_hard_example=True,
            hard_examples_dir=he_dir,
            ground_truth_s1="map",
            button="dpad_right",
        )
        assert res_keep["ok"] is True and res_keep["duplicateSkipped"] is False
        assert Path(res_keep["mp4Path"]).is_file()
        assert Path(res_keep["jsonPath"]).is_file()
        assert not mp4_a.exists() and not (staging / "20261224_000001_frames").exists()
        lbl_line = json.loads((he_dir / "labels.jsonl").read_text(encoding="utf-8").strip())
        assert lbl_line["expectedAction"]["button"] == "circle", f"Anti-poison guard failed: {lbl_line}"
        assert lbl_line["verified"] is True
        assert lbl_line["reviewStatus"] == "verified_manual", f"Expected verified_manual, got {lbl_line}"
        assert (he_dir / lbl_line["imagePath"]).is_file()

        # 2. Test continuous sticks/triggers (--lx/--ly/--rx/--ry/--r2/--l2) + rx/ry preservation + --frame-index on MP4 extraction & telemetry
        mp4_qte = make_dummy_clip(
            "20261224_000003",
            telemetry=[
                {"tSec": 0.0, "s1State": "on_foot", "activeIntentNode": "find_car", "modelVersion": "V3-EgoMemory-RoPE"},
                {"tSec": 1.0, "s1State": "on_foot", "activeIntentNode": "approach_car", "modelVersion": "V3-EgoMemory-RoPE"},
                {"tSec": 2.0, "s1State": "in_water", "activeIntentNode": "enter_and_hotwire", "modelVersion": "V3-EgoMemory-RoPE"},
            ],
        )
        # Remove raw _frames dir to force MP4 direct frame extraction at frame_index=4 (tSec = 4 / 2.0 = 2.0s -> telemetry[2], magenta frame!)
        shutil.rmtree(staging / "20261224_000003_frames")
        res_qte = keep_clip(
            clip_path_str=str(mp4_qte),
            label="qte_lockpick_and_backoff",
            note="連續搖桿/扳機與 MP4 精準抽幀回歸驗證",
            kept_dir=kept,
            export_hard_example=True,
            hard_examples_dir=he_dir,
            ground_truth_s1="on_foot",
            button="none",
            lx=-0.75,
            ly=0.85,
            rx=0.96,
            ry=-0.25,
            r2=0.15,
            l2=0.78,
            frame_index=4,
        )
        assert res_qte["ok"] is True and res_qte["duplicateSkipped"] is False
        exp_rec = res_qte["exportedHardExample"]
        assert exp_rec is not None
        ea = exp_rec["expectedAction"]
        assert ea["lx"] == -0.75 and ea["ly"] == 0.85, f"lx/ly mismatch: {ea}"
        assert ea["rx"] == 0.96 and ea["ry"] == -0.25, f"rx/ry NOT preserved: {ea}"
        assert ea["r2"] == 0.15 and ea["l2"] == 0.78, f"r2/l2 mismatch: {ea}"
        assert exp_rec["selectedFrameIndex"] == 4, f"Expected frame index 4: {exp_rec}"
        assert exp_rec["selectedTelemetryIndex"] == 2, f"Expected telemetry index 2 (tSec=2.0): {exp_rec}"
        assert exp_rec["s1Predicted"] == "in_water" and exp_rec["activeIntentNode"] == "enter_and_hotwire", exp_rec
        assert exp_rec["reviewStatus"] == "verified_manual"

        # Verify extracted MP4 frame 4 actually reflects magenta (high R & B, low G), NOT frame 0 red!
        try:
            from PIL import Image  # type: ignore

            extracted_img = Image.open(he_dir / exp_rec["imagePath"]).convert("RGB")
            px = extracted_img.getpixel((80, 60))
            assert px[0] > 150 and px[1] < 100 and px[2] > 150, f"MP4 extraction ignored frame_index=4! center pixel={px}"
        except ImportError:
            pass

        # 3. Test deduplication guard: re-exporting same clip/label MUST skip appending duplicate line
        mp4_dup = make_dummy_clip("20261224_000003")
        lines_before = len((he_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines())
        res_dup = keep_clip(
            clip_path_str=str(mp4_dup),
            label="qte_lockpick_and_backoff",
            note="重複匯出應自動去重",
            kept_dir=kept,
            export_hard_example=True,
            hard_examples_dir=he_dir,
            ground_truth_s1="on_foot",
            button="none",
            lx=-0.75,
            ly=0.85,
            rx=0.96,
            ry=-0.25,
            r2=0.15,
            l2=0.78,
            frame_index=4,
        )
        lines_after = len((he_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines())
        assert res_dup["ok"] is True and res_dup["duplicateSkipped"] is True, f"Dedup guard failed: {res_dup}"
        assert lines_after == lines_before, f"Duplicate line was appended! before={lines_before} after={lines_after}"

        # 4. Test CLI argument parsing for continuous stick/trigger parameters
        parsed = parse_args([
            "--keep", "clip.mp4", "--export-hard-example",
            "--lx", "-0.75", "--ly", "0.85", "--rx", "0.96", "--ry", "-0.2", "--r2", "0.3", "--l2", "0.78",
            "--frame-index", "4",
        ])
        assert parsed.lx == -0.75 and parsed.ly == 0.85 and parsed.rx == 0.96 and parsed.ry == -0.2
        assert parsed.r2 == 0.3 and parsed.l2 == 0.78 and parsed.frame_index == 4

        # 5. Test --discard removes .mp4, .json, and _frames cleanly
        mp4_b = make_dummy_clip("20261224_000002")
        res_disc = discard_clip(str(mp4_b))
        assert res_disc["ok"] is True and len(res_disc["removed"]) == 3
        assert not mp4_b.exists()
        assert not (staging / "20261224_000002.json").exists()
        assert not (staging / "20261224_000002_frames").exists()

        # 6. Test --step-mode normal flow: start_ai -> capture frames/telemetry -> stop_ai + aiStoppedAfterCapture=True
        call_seq: List[str] = []

        def mock_post(url: str, payload: Dict[str, Any], timeout: float = 3.5) -> Tuple[int, Dict[str, Any]]:
            assert url.endswith("/api/action")
            call_seq.append(f"post:{payload.get('action')}")
            return 200, {"ok": True}

        def mock_get_bytes(url: str, timeout: float = 2.0) -> Tuple[int, bytes]:
            call_seq.append("frame")
            return 200, sample_bytes

        def mock_get_json(url: str, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
            call_seq.append("status")
            return 200, {"modelVersion": "V3-EgoMemory-RoPE", "isV3": True, "s1State": "in_vehicle", "activeIntentNode": "drive_to_paynspray"}

        step_meta = capture_clip(
            base_url="http://127.0.0.1:8766",
            duration=0.2,
            fps=10.0,
            staging_dir=staging,
            step_mode=True,
            _http_post_fn=mock_post,
            _http_get_bytes_fn=mock_get_bytes,
            _http_get_json_fn=mock_get_json,
        )
        assert call_seq[0] == "post:start_ai" and call_seq[-1] == "post:stop_ai", f"Bad step-mode order: {call_seq}"
        assert "frame" in call_seq[1:-1], f"Expected capture between start_ai and stop_ai: {call_seq}"
        assert step_meta["stepMode"] is True
        assert step_meta["aiStartedBeforeCapture"] is True
        assert step_meta["aiStoppedAfterCapture"] is True
        saved_step_json = json.loads((staging / f"{step_meta['clipId']}.json").read_text(encoding="utf-8"))
        assert saved_step_json["aiStoppedAfterCapture"] is True

        # 7. Test --step-mode exception safety: even when frame fetch raises, finally MUST call stop_ai!
        err_seq: List[str] = []

        def mock_post_err(url: str, payload: Dict[str, Any], timeout: float = 3.5) -> Tuple[int, Dict[str, Any]]:
            err_seq.append(f"post:{payload.get('action')}")
            return 200, {"ok": True}

        def exploding_get_bytes(url: str, timeout: float = 2.0) -> Tuple[int, bytes]:
            err_seq.append("boom")
            raise RuntimeError("simulated mid-capture crash")

        caught = False
        try:
            capture_clip(
                base_url="http://127.0.0.1:8766",
                duration=0.2,
                fps=10.0,
                staging_dir=staging,
                step_mode=True,
                _http_post_fn=mock_post_err,
                _http_get_bytes_fn=exploding_get_bytes,
                _http_get_json_fn=mock_get_json,
            )
        except RuntimeError:
            caught = True
        assert caught is True, "Expected simulated RuntimeError to propagate"
        assert err_seq == ["post:start_ai", "boom", "post:stop_ai"], f"finally MUST stop_ai on error, got {err_seq}"

    print("CLIP_SELF_TEST_ALL_PASSED (portable synthetic JPEG + H.264 + lx/ly/rx/ry/r2/l2 + frame-index MP4/telemetry + dedup + verified_manual + discard + step-mode)")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V3 10-Second Live Clip Capture & Triage Tool")
    p.add_argument("--base-url", default="http://127.0.0.1:8766", help="PS5 AI Studio base URL")
    p.add_argument("--duration", type=float, default=10.0, help="Capture duration in seconds (default: 10)")
    p.add_argument("--fps", type=float, default=2.0, help="Clean frame capture FPS (default: 2.0 = 20 frames)")
    p.add_argument("--step-mode", action="store_true", help="Auto POST start_ai before capture and guaranteed stop_ai in finally after duration")
    p.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR), help="Staging clips folder")
    p.add_argument("--kept-dir", default=str(DEFAULT_KEPT_DIR), help="Permanently kept clips folder")
    p.add_argument("--hard-examples-dir", default=str(DEFAULT_HARD_EXAMPLES_DIR), help="v3_hard_examples folder")
    p.add_argument("--keep", default="", help="Keep a staging clip permanently into clips_kept/")
    p.add_argument("--label", default="kept_clip", help="Label slug for --keep")
    p.add_argument("--note", default="", help="Traditional Chinese note / correction instruction for --keep")
    p.add_argument("--export-hard-example", action="store_true", help="Also append key clean frame to v3_hard_examples/labels.jsonl when using --keep")
    p.add_argument("--ground-truth-s1", default="", help="Optional groundTruthS1 when using --export-hard-example")
    p.add_argument("--button", default="none", help="Optional corrected expectedAction.button when using --export-hard-example")
    p.add_argument("--lx", type=float, default=0.0, help="Corrected left stick X [-1.0..1.0] for --export-hard-example")
    p.add_argument("--ly", type=float, default=0.0, help="Corrected left stick Y [-1.0..1.0] for --export-hard-example")
    p.add_argument("--rx", type=float, default=0.0, help="Corrected right stick X [-1.0..1.0] for --export-hard-example")
    p.add_argument("--ry", type=float, default=0.0, help="Corrected right stick Y [-1.0..1.0] for --export-hard-example")
    p.add_argument("--r2", type=float, default=0.0, help="Corrected R2 trigger [0.0..1.0] for --export-hard-example")
    p.add_argument("--l2", type=float, default=0.0, help="Corrected L2 trigger [0.0..1.0] for --export-hard-example")
    p.add_argument("--frame-index", type=int, default=-1, help="0-based frame index to export (default: middle frame)")
    p.add_argument("--discard", default="", help="Delete a staging clip (.mp4 + .json + _frames)")
    p.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.discard:
        res = discard_clip(args.discard)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.keep:
        res = keep_clip(
            clip_path_str=args.keep,
            label=args.label,
            note=args.note,
            kept_dir=Path(args.kept_dir),
            export_hard_example=args.export_hard_example,
            hard_examples_dir=Path(args.hard_examples_dir),
            ground_truth_s1=args.ground_truth_s1,
            button=args.button,
            lx=args.lx,
            ly=args.ly,
            rx=args.rx,
            ry=args.ry,
            r2=args.r2,
            l2=args.l2,
            frame_index=args.frame_index,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    meta = capture_clip(
        base_url=args.base_url,
        duration=args.duration,
        fps=args.fps,
        staging_dir=Path(args.staging_dir),
        step_mode=args.step_mode,
    )
    print(json.dumps({
        "ok": meta["encodeOk"],
        "clipId": meta["clipId"],
        "stepMode": meta["stepMode"],
        "aiStartedBeforeCapture": meta["aiStartedBeforeCapture"],
        "aiStoppedAfterCapture": meta["aiStoppedAfterCapture"],
        "mp4Path": meta["mp4Path"],
        "mp4Bytes": meta["mp4Bytes"],
        "capturedFrameCount": meta["capturedFrameCount"],
        "telemetryCount": meta["telemetryCount"],
        "jsonPath": str(Path(args.staging_dir) / f"{meta['clipId']}.json"),
        "encodeError": meta["encodeError"],
    }, ensure_ascii=False, indent=2))
    return 0 if meta["encodeOk"] else 1


if __name__ == "__main__":
    sys.exit(main())
