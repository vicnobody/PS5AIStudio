#!/usr/bin/env python3
"""
PS5 AI Studio — Golden Save Fixture Loader & Paired ON/OFF A/B Live Test Runner
================================================================================
Eliminates slow open-loop street wandering by:
  1. `load-save --slot N` : Automatically navigates GTA VI Pause -> 遊戲 -> 載入遊戲 -> Slot N,
     waits for load completion, and wakes the camera from any idle/spawn pose.
  2. `keepalive`          : Sends subtle right-stick micro-pulses every 10s to prevent
     GTA VI's 15-second Idle Cinematic Camera from hiding HUD/prompts during setup.
  3. `ab-test`            : Loads Golden Save Slot N -> records Rule ON live MP4 + telemetry ->
     reloads the EXACT SAME Golden Save Slot N -> records Rule OFF live MP4 + telemetry ->
     runs `config/fsm/replay_telemetry_rules.mjs` for side-by-side A/B metrics!
     Automatically uses native Swift `POST /api/v3/clip/record` when available, falling back
     cleanly to `toggle_sample_harness.py` on older binaries.

Examples:
  python3 world_model/v3_live_audit/golden_save_ab_runner.py --self-test
  python3 world_model/v3_live_audit/golden_save_ab_runner.py load-save --slot 2
  python3 world_model/v3_live_audit/golden_save_ab_runner.py ab-test --slot 2 \
      --label opt_a_shield_ab --scripts rule_toggles.js opt_a_toggle_shield.js \
      --entry opt_a_toggle_shield --duration 10 --fps 30
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
HARNESS_PATH = PROJECT_ROOT / "world_model" / "v3_live_audit" / "toggle_sample_harness.py"
REPLAY_SCRIPT = PROJECT_ROOT / "config" / "fsm" / "replay_telemetry_rules.mjs"
MANIFEST_PATH = PROJECT_ROOT / "world_model" / "v3_live_audit" / "golden_saves_manifest.json"
AB_OUTPUT_ROOT = PROJECT_ROOT / "world_model" / "v3_live_audit" / "ab_runs"
DEFAULT_SETTLE_SEC = 27.0
DEFAULT_FPS = 30


def load_save_manifest(path: Path = MANIFEST_PATH) -> Dict[str, Any]:
    if not path.exists():
        return {"version": 1, "policy": {"neverOverwriteUserSaves": True}, "protectedUserSaves": [], "agentFixtures": []}
    return json.loads(path.read_text(encoding="utf-8"))


def assert_slot_writable_for_agent(slot: int, manifest: Dict[str, Any]) -> None:
    """Hard guard: refuse to save/overwrite any user-owned or protected save slot."""
    if slot < 1 or slot > 15:
        raise ValueError(f"slot must be in [1..15], got {slot}")
    for entry in manifest.get("protectedUserSaves", []):
        if int(entry.get("slot", -1)) == slot:
            raise PermissionError(
                f"REFUSED: Slot {slot} is a protected USER save ({entry.get('savedDate', 'unknown')}). "
                "Never overwrite user saves — pick a new empty slot or an agent-owned fixture slot!"
            )


def register_agent_fixture(
    fixture_id: str,
    slot: int,
    saved_date: str,
    scenario: str,
    screenshot_ref: str = "",
    manifest_path: Path = MANIFEST_PATH,
) -> Dict[str, Any]:
    """Record an agent-created Golden Save fixture with its exact date/timestamp (refusing user slots)."""
    manifest = load_save_manifest(manifest_path)
    assert_slot_writable_for_agent(slot, manifest)
    if not saved_date or not saved_date.strip():
        raise ValueError("saved_date (exact YY/MM/DD HH:MM shown in GTA VI save list) is required")

    fixtures = [f for f in manifest.get("agentFixtures", []) if f.get("id") != fixture_id]
    record = {
        "id": fixture_id,
        "slot": slot,
        "owner": "agent",
        "savedDate": saved_date.strip(),
        "scenario": scenario,
        "screenshotRef": screenshot_ref,
        "recordedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    fixtures.append(record)
    manifest["agentFixtures"] = fixtures
    history = manifest.get("saveHistory", [])
    history.append({
        "event": "agent_save_recorded",
        "id": fixture_id,
        "slot": slot,
        "savedDate": saved_date.strip(),
        "scenario": scenario,
        "recordedAtUtc": record["recordedAtUtc"],
    })
    manifest["saveHistory"] = history
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def resolve_fixture_slot(fixture_id: Optional[str], slot: Optional[int], manifest_path: Path = MANIFEST_PATH) -> Dict[str, Any]:
    manifest = load_save_manifest(manifest_path)
    if fixture_id:
        for f in manifest.get("agentFixtures", []):
            if f.get("id") == fixture_id:
                return {"slot": int(f["slot"]), "savedDate": f.get("savedDate", ""), "owner": "agent", "fixtureId": fixture_id}
        raise KeyError(f"Unknown agent fixture '{fixture_id}' in {manifest_path}")
    if slot is None:
        raise ValueError("Either --fixture-id or --slot must be provided")
    for u in manifest.get("protectedUserSaves", []):
        if int(u.get("slot", -1)) == slot:
            return {"slot": slot, "savedDate": u.get("savedDate", ""), "owner": "user_read_only", "fixtureId": None}
    for f in manifest.get("agentFixtures", []):
        if int(f.get("slot", -1)) == slot:
            return {"slot": slot, "savedDate": f.get("savedDate", ""), "owner": "agent", "fixtureId": f.get("id")}
    return {"slot": slot, "savedDate": "unregistered", "owner": "unknown", "fixtureId": None}


def http_get_json(base: str, path: str, timeout: float = 5.0) -> Dict[str, Any]:
    with urllib.request.urlopen(base + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(base: str, path: str, payload: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_load_save_steps(slot: int) -> List[Dict[str, Any]]:
    """
    Build deterministic DualSense sequence for GTA VI (zh-Hant / standard Pause layout):
      options -> 地圖 -> dpad_down (遊戲) -> cross -> dpad_down (載入遊戲) -> cross
      -> wait for save list -> dpad_down * (slot - 1) -> cross -> confirm cross.
    """
    if slot < 1 or slot > 15:
        raise ValueError(f"slot must be in [1..15], got {slot}")

    steps: List[Dict[str, Any]] = [
        {"buttons": ["options"], "duration": 0.22},
        {"duration": 1.10},
        {"buttons": ["dpad_down"], "duration": 0.18},
        {"duration": 0.35},
        {"buttons": ["cross"], "duration": 0.20},
        {"duration": 0.80},
        {"buttons": ["dpad_down"], "duration": 0.18},
        {"duration": 0.35},
        {"buttons": ["cross"], "duration": 0.20},
        {"duration": 1.80},
    ]
    for _ in range(slot - 1):
        steps.append({"buttons": ["dpad_down"], "duration": 0.16})
        steps.append({"duration": 0.22})
    steps.extend([
        {"buttons": ["cross"], "duration": 0.22},
        {"duration": 0.90},
        {"buttons": ["cross"], "duration": 0.22},
    ])
    return steps


def build_waypoint_nearest_paynspray_steps() -> List[Dict[str, Any]]:
    """
    Build deterministic zero-VLM DualSense sequence to set GPS waypoint to the nearest
    `給點顏色噴漆店` (Pay 'n' Spray — sorted nearest-first in GTA VI zh-Hant Pause -> 地圖):
      Verified directly against `map_09_car_list.jpg` + Trial #11/#12:
      Map opens on `🗺` (below `▲`), followed by `💰` (+1), `🏋` (+2), `🔍 探索` (+3),
      `🚗 載具` (+4), `🔫 武裝國度` (+5), `👕` (+6), `🍴` (+7).
      Sequence:
        options -> cross (地圖, settle 2.00s past fade-in so 1st press is never swallowed)
        -> dpad_down×4 (`🚗 載具`) -> dpad_right -> dpad_down (`給點顏色噴漆店`)
        -> dpad_right (#1 nearest shop) -> cross (設定目的地) -> options (exit map).
    """
    steps: List[Dict[str, Any]] = [
        {"buttons": ["options"], "duration": 0.22},
        {"duration": 1.10},
        {"buttons": ["cross"], "duration": 0.20},
        {"duration": 2.00},
    ]
    for _ in range(4):
        steps.append({"buttons": ["dpad_down"], "duration": 0.16})
        steps.append({"duration": 0.22})
    steps.extend([
        {"buttons": ["dpad_right"], "duration": 0.18},
        {"duration": 0.30},
        {"buttons": ["dpad_down"], "duration": 0.18},
        {"duration": 0.30},
        {"buttons": ["dpad_right"], "duration": 0.18},
        {"duration": 0.35},
        {"buttons": ["cross"], "duration": 0.22},
        {"duration": 0.50},
        {"buttons": ["options"], "duration": 0.22},
    ])
    return steps


def build_save_to_ai_slot_steps(
    slot: int,
    manifest: Optional[Dict[str, Any]] = None,
    manifest_path: Path = MANIFEST_PATH,
) -> List[Dict[str, Any]]:
    """
    Build deterministic DualSense sequence to save to an AI-designated manual slot ONLY (Load Slots 2..6):
      options -> 地圖 -> dpad_down (遊戲) -> cross -> cross (儲存遊戲, item 0)
      -> wait for save list -> dpad_down * (slot - 2) -> cross -> confirm overwrite cross.

    IMPORTANT (verified on live GTA VI `遊戲 / 儲存` screen):
      - `載入遊戲` shows Autosave at Row 1, so AI manual slots are canonical Load Slots 2..6.
      - `儲存遊戲` OMITS Autosave, so Row 1 (0 `dpad_down`) is Manual Slot 1 = Load Slot 2,
        and Row 5 (4 `dpad_down`) is Manual Slot 5 = Load Slot 6 (NEVER touching Row 6 = Load Slot 7 user save!).

    Hard-gated by `assert_slot_writable_for_agent(slot, manifest)` AND `policy.aiOwnedManualSlots`
    (Slots 2..6 ONLY) so protected User Slots 1 & 7..13 (and any non-AI slot) ALWAYS raise PermissionError.
    """
    loaded_manifest = manifest if manifest is not None else load_save_manifest(manifest_path)
    assert_slot_writable_for_agent(slot, loaded_manifest)

    allowed_ai_slots = [
        int(s) for s in loaded_manifest.get("policy", {}).get("aiOwnedManualSlots", [2, 3, 4, 5, 6])
    ]
    if slot not in allowed_ai_slots:
        raise PermissionError(
            f"REFUSED: Slot {slot} is outside AI-designated manual slots {allowed_ai_slots}. "
            "build_save_to_ai_slot_steps() permits writing to AI slots 2..6 ONLY!"
        )

    steps: List[Dict[str, Any]] = [
        {"buttons": ["options"], "duration": 0.22},
        {"duration": 1.10},
        {"buttons": ["dpad_down"], "duration": 0.18},
        {"duration": 0.35},
        {"buttons": ["cross"], "duration": 0.20},
        {"duration": 0.80},
        # Inside 遊戲 submenu, 儲存遊戲 is item 0 (immediately highlighted)
        {"buttons": ["cross"], "duration": 0.20},
        {"duration": 1.80},
    ]
    # 遊戲 / 儲存 omits Autosave (Load Slot 1), so Load Slot 2 is Row 1 (0 downs) .. Load Slot 6 is Row 5 (4 downs)
    for _ in range(slot - 2):
        steps.append({"buttons": ["dpad_down"], "duration": 0.16})
        steps.append({"duration": 0.22})
    steps.extend([
        {"buttons": ["cross"], "duration": 0.22},
        {"duration": 0.90},
        {"buttons": ["cross"], "duration": 0.22},
    ])
    return steps


def load_save_slot(base: str, slot: int, settle_sec: float = DEFAULT_SETTLE_SEC, wake_camera: bool = True) -> Dict[str, Any]:
    # Ensure AI and FSM are stopped cleanly before opening pause menu
    try:
        http_post_json(base, "/api/v3/fsm/stop", {})
        http_post_json(base, "/api/action", {"action": "stop_ai"})
        http_post_json(base, "/api/control/release", {})
    except Exception:
        pass

    steps = build_load_save_steps(slot)
    total_menu_sec = sum(float(s.get("duration", 0.3)) for s in steps)
    res = http_post_json(base, "/api/control", {"steps": steps})
    time.sleep(total_menu_sec + settle_sec)

    if wake_camera:
        http_post_json(base, "/api/control", {"steps": [{"rx": 0.25, "duration": 0.20}, {"duration": 1.2}]})
        time.sleep(1.5)

    st = http_get_json(base, "/api/v3/status")
    return {
        "ok": bool(res.get("ok")),
        "slot": slot,
        "menuDurationSec": round(total_menu_sec, 2),
        "s1State": st.get("s1State"),
        "streamFPS": st.get("streamFPS"),
        "motionEma": round(float(st.get("motionEma", 0.0)), 3),
    }


def has_native_clip_recorder(base: str) -> bool:
    try:
        st = http_get_json(base, "/api/v3/clip/status", timeout=2.5)
        return bool(st.get("ok"))
    except Exception:
        return False


def is_native_clip_done(status: Dict[str, Any], expected_clip_path: Optional[str] = None) -> bool:
    """
    Returns True only when native Swift V3LiveClipRecorder has finished BOTH `.recording` AND `.finalizing`.
    Matches `GET /api/v3/clip/status` keys: `recording`, `finalizing`, `lastMeta.clipPath`.
    """
    if status.get("recording") or status.get("finalizing"):
        return False
    if expected_clip_path:
        last_meta = status.get("lastMeta")
        if isinstance(last_meta, dict) and last_meta.get("clipPath"):
            return str(last_meta.get("clipPath")) == str(expected_clip_path)
    return True


def format_named_mp4_filename(clip_path: str, label: str = "", created_at_iso: str = "") -> str:
    """
    Build user-requested `YYYYMMDD_HHMM_<meaning>.mp4` filename from clip folder timestamp + meaning label.
    Example: `.../20261224_231611_step3_verified_moving_ON_pos/clip.mp4` -> `20261224_2316_step3_verified_moving_ON_pos.mp4`.
    """
    p = Path(clip_path) if clip_path else Path("clip.mp4")
    folder_name = p.parent.name if p.parent and p.parent.name else ""
    m = re.match(r"^(\d{8})_(\d{4})\d{2}_(.+)$", folder_name)
    if m:
        stamp = f"{m.group(1)}_{m.group(2)}"
        raw_meaning = label.strip() if label and label.strip() else m.group(3)
    else:
        stamp = ""
        if created_at_iso:
            digits = re.sub(r"[^0-9]", "", created_at_iso)
            if len(digits) >= 12:
                stamp = f"{digits[:8]}_{digits[8:12]}"
        if not stamp:
            stamp = datetime.now().strftime("%Y%m%d_%H%M")
        raw_meaning = label.strip() if label and label.strip() else (folder_name or p.stem or "clip")
    meaning = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw_meaning).strip("_")[:64] or "clip"
    return f"{stamp}_{meaning}.mp4"


def ensure_named_mp4_copy(clip_path: str, label: str = "", created_at_iso: str = "") -> str:
    """
    Create a `YYYYMMDD_HHMM_<meaning>.mp4` hardlink (falling back to copy) right next to `clip.mp4`
    when `clip_path` exists on disk. Returns the named path (or "" if source doesn't exist).
    """
    if not clip_path:
        return ""
    src = Path(clip_path)
    if not src.exists() or not src.is_file():
        return ""
    named_name = format_named_mp4_filename(clip_path, label=label, created_at_iso=created_at_iso)
    dst = src.parent / named_name
    if dst == src:
        return str(dst)
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return str(dst)


def extract_native_clip_result(rec_res: Dict[str, Any], status_or_stop: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize native Swift `POST /api/v3/clip/record` + `GET /api/v3/clip/status` (or `POST /api/v3/clip/stop`)
    responses into a unified summary dict aligned with `V3LiveClipRecorder.swift` keys.
    """
    raw_last = status_or_stop.get("lastMeta")
    if isinstance(raw_last, dict):
        meta = raw_last
    elif isinstance(status_or_stop.get("meta"), dict):
        meta = status_or_stop["meta"]
    else:
        meta = {}

    clip_path = str(
        meta.get("clipPath")
        or status_or_stop.get("clipPath")
        or status_or_stop.get("lastClipPath")
        or rec_res.get("clipPath")
        or ""
    )
    telemetry_path = str(
        meta.get("telemetryPath")
        or status_or_stop.get("telemetryPath")
        or rec_res.get("telemetryPath")
        or ""
    )
    meta_path = str(
        meta.get("metaPath")
        or status_or_stop.get("metaPath")
        or rec_res.get("metaPath")
        or ""
    )
    clip_dir = str(
        meta.get("folderPath")
        or rec_res.get("clipDir")
        or ""
    )
    ok_val = meta.get("ok") if "ok" in meta else status_or_stop.get("ok", False)
    frame_count = int(meta.get("frameCount", status_or_stop.get("frameCount", 0)) or 0)
    divergence_frames = int(meta.get("divergenceFrames", status_or_stop.get("divergenceFrames", 0)) or 0)
    label_val = str(meta.get("label") or status_or_stop.get("label") or rec_res.get("label") or "")
    created_iso = str(meta.get("createdAtISO") or "")
    named_mp4 = ensure_named_mp4_copy(clip_path, label=label_val, created_at_iso=created_iso)

    return {
        "ok": bool(ok_val),
        "recorder": "native_swift_v3_clip",
        "clipPath": clip_path,
        "mp4Path": clip_path,
        "namedMp4Path": named_mp4,
        "telemetryPath": telemetry_path,
        "metaPath": meta_path,
        "clipDir": clip_dir,
        "frameCount": frame_count,
        "divergenceFrames": divergence_frames,
        "lastMeta": meta,
        "meta": meta,
    }


def record_single_run(
    base: str,
    label: str,
    scripts: List[str],
    entry: str,
    entry_cfg: Dict[str, Any],
    duration: float,
    fps: int,
    sample_mode: str,
    prefer_native: bool = True,
) -> Dict[str, Any]:
    if prefer_native and has_native_clip_recorder(base):
        http_post_json(base, "/api/v3/config", {"vlmAssistEnabled": False})
        load_res = http_post_json(
            base,
            "/api/v3/fsm/load",
            {
                "scriptPaths": scripts,
                "entrySkill": entry,
                "entryCfg": entry_cfg,
                "active": True,
                "dryRun": False,
            },
        )
        if not load_res.get("ok"):
            raise RuntimeError(f"FSM load failed: {load_res}")

        rec_res = http_post_json(
            base,
            "/api/v3/clip/record",
            {
                "durationSec": duration,
                "fps": fps,
                "label": label,
                "sampleMode": sample_mode,
                "stepMode": True,
            },
        )
        if not rec_res.get("ok"):
            raise RuntimeError(f"Native clip record start failed: {rec_res}")

        expected_clip_path = rec_res.get("clipPath")
        deadline = time.time() + duration + 15.0
        while time.time() < deadline:
            time.sleep(0.5)
            st = http_get_json(base, "/api/v3/clip/status")
            if is_native_clip_done(st, expected_clip_path=expected_clip_path):
                return extract_native_clip_result(rec_res, st)
        stop_res = http_post_json(base, "/api/v3/clip/stop", {})
        return extract_native_clip_result(rec_res, stop_res)

    # Fallback to Python toggle_sample_harness.py
    proc = subprocess.run(
        [
            sys.executable,
            str(HARNESS_PATH),
            "--base", base,
            "--label", label,
            "--scripts", *scripts,
            "--entry", entry,
            "--cfg-json", json.dumps(entry_cfg),
            "--duration", str(duration),
            "--fps", str(fps),
            "--sample-mode", sample_mode,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    summary["recorder"] = "python_toggle_harness"
    mp4_path = str(summary.get("mp4Path") or summary.get("clipPath") or "")
    if mp4_path and not summary.get("namedMp4Path"):
        summary["namedMp4Path"] = ensure_named_mp4_copy(mp4_path, label=label)
    return summary


def run_keepalive(base: str, interval: float, duration: float) -> Dict[str, Any]:
    t0 = time.time()
    pulses = 0
    while (time.time() - t0) < duration:
        http_post_json(base, "/api/control", {"rx": 0.14, "duration": 0.15})
        pulses += 1
        rem = duration - (time.time() - t0)
        if rem <= 0:
            break
        time.sleep(min(interval, rem))
    return {"ok": True, "pulses": pulses, "elapsedSec": round(time.time() - t0, 2)}


def run_ab_test(
    base: str,
    slot: int,
    label: str,
    scripts: List[str],
    entry: str,
    on_cfg: Dict[str, Any],
    off_cfg: Dict[str, Any],
    duration: float,
    fps: int,
    settle_sec: float,
    prefer_native: bool,
) -> Dict[str, Any]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = AB_OUTPUT_ROOT / f"{stamp}_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    load_on = load_save_slot(base, slot, settle_sec=settle_sec, wake_camera=True)
    run_on = record_single_run(
        base=base,
        label=f"{label}_ON_pos",
        scripts=scripts,
        entry=entry,
        entry_cfg=on_cfg,
        duration=duration,
        fps=fps,
        sample_mode="positive",
        prefer_native=prefer_native,
    )

    load_off = load_save_slot(base, slot, settle_sec=settle_sec, wake_camera=True)
    run_off = record_single_run(
        base=base,
        label=f"{label}_OFF_neg",
        scripts=scripts,
        entry=entry,
        entry_cfg=off_cfg,
        duration=duration,
        fps=fps,
        sample_mode="negative",
        prefer_native=prefer_native,
    )

    replay_summary: Optional[Dict[str, Any]] = None
    tel_paths = [p for p in [run_on.get("telemetryPath"), run_off.get("telemetryPath")] if p]
    if tel_paths and REPLAY_SCRIPT.exists():
        cmd = [
            "node",
            str(REPLAY_SCRIPT),
            "--entry", entry,
            "--scripts", ",".join(scripts),
            "--on-cfg", json.dumps(on_cfg),
            "--off-cfg", json.dumps(off_cfg),
            "--json",
        ]
        for tp in tel_paths:
            cmd.extend(["--telemetry", str(tp)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            replay_summary = json.loads(proc.stdout)
        else:
            replay_summary = {
                "ok": False,
                "returncode": proc.returncode,
                "stderr": proc.stderr.strip(),
            }

    report = {
        "ok": True,
        "label": label,
        "slot": slot,
        "entrySkill": entry,
        "scripts": scripts,
        "loadOn": load_on,
        "runOn": run_on,
        "loadOff": load_off,
        "runOff": run_off,
        "offlineReplayAudit": replay_summary,
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    report_path = out_dir / "ab_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["reportPath"] = str(report_path)
    return report


def run_self_test() -> int:
    s1 = build_load_save_steps(1)
    s2 = build_load_save_steps(2)
    s5 = build_load_save_steps(5)
    assert s1[0]["buttons"] == ["options"], "first step must open pause menu"
    assert len(s2) == len(s1) + 2, "slot 2 must add exactly one dpad_down + settle pair"
    assert len(s5) == len(s1) + 8, "slot 5 must add four dpad_down + settle pairs"
    assert sum(float(x.get("duration", 0)) for x in s5) < 15.0, "menu steps must stay well under 30s control queue cap"
    try:
        build_load_save_steps(0)
        raise AssertionError("slot 0 should fail")
    except ValueError:
        pass
    assert REPLAY_SCRIPT.exists(), f"missing replay script: {REPLAY_SCRIPT}"
    assert HARNESS_PATH.exists(), f"missing harness script: {HARNESS_PATH}"
    assert MANIFEST_PATH.exists(), f"missing save manifest: {MANIFEST_PATH}"
    manifest = load_save_manifest(MANIFEST_PATH)
    # Verify user save overwrite protection blocks autosave (1) and user slots (7..13)
    for protected_slot in (1, 7, 8, 10, 13):
        try:
            assert_slot_writable_for_agent(protected_slot, manifest)
            raise AssertionError(f"protected user slot {protected_slot} should have been blocked!")
        except PermissionError:
            pass
    # Verify AI-designated slots (2..6) and new empty slot (14) are permitted for agent fixtures
    for ai_slot in (2, 3, 4, 5, 6, 14):
        assert_slot_writable_for_agent(ai_slot, manifest)
    fixtures = manifest.get("agentFixtures", [])
    assert len(fixtures) >= 1, "manifest must contain at least one agent fixture"
    first_fix = fixtures[0]
    info = resolve_fixture_slot(first_fix["id"], None, MANIFEST_PATH)
    assert info["owner"] == "agent" and info["slot"] == int(first_fix["slot"]) and info["savedDate"] == first_fix["savedDate"]
    info_u = resolve_fixture_slot(None, 7, MANIFEST_PATH)
    assert info_u["owner"] == "user_read_only" and info_u["savedDate"] == "26/12/22 14:42"

    # Verify build_save_to_ai_slot_steps(slot) strict gating:
    # 1) Slots 1 and 7..13 MUST raise PermissionError (protected user saves via assert_slot_writable_for_agent)
    for forbidden_slot in (1, 7, 8, 9, 10, 11, 12, 13):
        try:
            build_save_to_ai_slot_steps(forbidden_slot, manifest=manifest)
            raise AssertionError(f"build_save_to_ai_slot_steps({forbidden_slot}) should have raised PermissionError!")
        except PermissionError:
            pass
    # 2) Slots outside AI-designated 2..6 (e.g. 14, 15) MUST also raise PermissionError
    for non_ai_slot in (14, 15):
        try:
            build_save_to_ai_slot_steps(non_ai_slot, manifest=manifest)
            raise AssertionError(f"build_save_to_ai_slot_steps({non_ai_slot}) should have raised PermissionError!")
        except PermissionError:
            pass
    # 3) Out-of-range slots MUST raise ValueError
    for invalid_slot in (0, 16):
        try:
            build_save_to_ai_slot_steps(invalid_slot, manifest=manifest)
            raise AssertionError(f"build_save_to_ai_slot_steps({invalid_slot}) should have raised ValueError!")
        except ValueError:
            pass
    # 4) AI slots 2..6 MUST build valid Pause -> 遊戲 -> 儲存遊戲 -> Row (slot-1) [dpad_down * (slot-2)] -> confirm sequences
    save_s2 = build_save_to_ai_slot_steps(2, manifest=manifest)
    save_s3 = build_save_to_ai_slot_steps(3, manifest=manifest)
    save_s6 = build_save_to_ai_slot_steps(6, manifest=manifest)
    for slot_n in (2, 3, 4, 5, 6):
        seq = build_save_to_ai_slot_steps(slot_n)
        assert seq[0]["buttons"] == ["options"], "save sequence must open pause menu first"
        assert seq[-1]["buttons"] == ["cross"], "save sequence must confirm overwrite with cross"
        assert sum(float(x.get("duration", 0)) for x in seq) < 15.0, "save menu steps must stay under 15s"
        # After entering 儲存遊戲 (first 8 steps), count exact dpad_down presses inside the save list:
        list_downs = sum(1 for x in seq[8:] if x.get("buttons") == ["dpad_down"])
        assert list_downs == slot_n - 2, f"slot {slot_n} must press dpad_down {slot_n - 2} times in 儲存遊戲, got {list_downs}"
    assert sum(1 for x in save_s2[8:] if x.get("buttons") == ["dpad_down"]) == 0, "slot 2 must have 0 dpad_down after 儲存遊戲 (Row 1)"
    assert sum(1 for x in save_s6[8:] if x.get("buttons") == ["dpad_down"]) == 4, "slot 6 must have 4 dpad_down after 儲存遊戲 (Row 5)"
    assert len(save_s3) == len(save_s2) + 2, "slot 3 must add exactly one dpad_down + settle pair over slot 2"
    assert len(save_s6) == len(save_s2) + 8, "slot 6 must add four dpad_down + settle pairs over slot 2"
    assert len(save_s2) == len(s2) - 4, "儲存遊戲 is item 0 (-2 steps) AND omits Autosave (-2 steps) vs 載入遊戲"

    # Verify native Swift V3LiveClipRecorder status polling & result extraction alignment
    rec_start_mock = {
        "ok": True,
        "recording": True,
        "clipDir": "/tmp/clips_native/20261224_193000_test",
        "clipPath": "/tmp/clips_native/20261224_193000_test/clip.mp4",
        "telemetryPath": "/tmp/clips_native/20261224_193000_test/telemetry.jsonl",
        "metaPath": "/tmp/clips_native/20261224_193000_test/meta.json",
    }
    assert not is_native_clip_done({"ok": True, "recording": True, "finalizing": False, "lastMeta": None}, rec_start_mock["clipPath"])
    assert not is_native_clip_done({"ok": True, "recording": False, "finalizing": True, "lastMeta": None}, rec_start_mock["clipPath"])
    assert not is_native_clip_done(
        {"ok": True, "recording": False, "finalizing": False, "lastMeta": {"ok": True, "clipPath": "/tmp/clips_native/older/clip.mp4"}},
        rec_start_mock["clipPath"],
    )
    done_status_mock = {
        "ok": True,
        "recording": False,
        "finalizing": False,
        "frameCount": 30,
        "divergenceFrames": 6,
        "lastClipPath": rec_start_mock["clipPath"],
        "lastMeta": {
            "ok": True,
            "clipPath": rec_start_mock["clipPath"],
            "telemetryPath": rec_start_mock["telemetryPath"],
            "metaPath": rec_start_mock["metaPath"],
            "folderPath": rec_start_mock["clipDir"],
            "frameCount": 30,
            "durationSec": 5.0,
            "targetDurationSec": 5.0,
            "fps": 6,
            "divergenceFrames": 6,
            "stopReason": "duration_reached",
        },
    }
    assert is_native_clip_done(done_status_mock, rec_start_mock["clipPath"])
    extracted = extract_native_clip_result(rec_start_mock, done_status_mock)
    assert extracted["ok"] is True
    assert extracted["clipPath"] == rec_start_mock["clipPath"]
    assert extracted["mp4Path"] == rec_start_mock["clipPath"]
    assert extracted["telemetryPath"] == rec_start_mock["telemetryPath"]
    assert extracted["metaPath"] == rec_start_mock["metaPath"]
    assert extracted["frameCount"] == 30 and extracted["divergenceFrames"] == 6
    assert extracted["lastMeta"]["stopReason"] == "duration_reached"

    # End-to-end replay check on synthetic native Swift 17-field telemetry.jsonl + meta.json
    with tempfile.TemporaryDirectory(prefix="v3_native_replay_selftest_") as tmpdir:
        tmp_path = Path(tmpdir)
        tel_file = tmp_path / "telemetry.jsonl"
        meta_file = tmp_path / "meta.json"
        native_rows = [
            {
                "frameIdx": 0, "tSec": 0.0, "s1State": "in_vehicle", "motionEma": 4.2,
                "upperHoodLCR": [0.72, 0.78, 0.74], "rawFrameDiff": 5.1,
                "actConf": 0.91, "rawActConf": 0.91, "oodConf": 0.88, "rawNeuralRiskProb": 0.05,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "neural_passthrough",
                "fsmAction": None,
                "mlAct": {"lx": 0.05, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.62, "l2": 0.0, "buttons": [], "tag": "neural"},
                "appliedAction": {"lx": 0.05, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.62, "l2": 0.0, "buttons": [], "tag": "neural"},
                "divergenceDetected": False,
            },
            {
                "frameIdx": 1, "tSec": 0.1667, "s1State": "in_vehicle", "motionEma": 4.5,
                "upperHoodLCR": [0.20, 0.11, 0.68], "rawFrameDiff": 8.4,
                "actConf": 0.85, "rawActConf": 0.85, "oodConf": 0.82, "rawNeuralRiskProb": 0.72,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "pos:upper_hood_brake",
                "fsmAction": {"lx": 0.72, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0, "l2": 0.84, "buttons": [], "tag": "pos:upper_hood_brake"},
                "mlAct": {"lx": 0.02, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.70, "l2": 0.0, "buttons": [], "tag": "neural"},
                "appliedAction": {"lx": 0.72, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0, "l2": 0.84, "buttons": [], "tag": "pos:upper_hood_brake"},
                "divergenceDetected": True,
            },
            {
                "frameIdx": 2, "tSec": 0.3333, "s1State": "in_vehicle", "motionEma": 3.8,
                "upperHoodLCR": [0.55, 0.65, 0.58], "rawFrameDiff": 6.0,
                "actConf": 0.90, "rawActConf": 0.90, "oodConf": 0.86, "rawNeuralRiskProb": 0.08,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "pos:drop_phantom_l2",
                "fsmAction": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.42, "l2": 0.0, "buttons": [], "tag": "pos:drop_phantom_l2"},
                "mlAct": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.10, "l2": 0.58, "buttons": [], "tag": "neural"},
                "appliedAction": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.42, "l2": 0.0, "buttons": [], "tag": "pos:drop_phantom_l2"},
                "divergenceDetected": True,
            },
            {
                "frameIdx": 3, "tSec": 0.5, "s1State": "in_vehicle", "motionEma": 3.5,
                "upperHoodLCR": [0.70, 0.72, 0.68], "rawFrameDiff": 42.5,
                "actConf": 0.70, "rawActConf": 0.70, "oodConf": 0.60, "rawNeuralRiskProb": 0.88,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "pos:crash_cut_brake",
                "fsmAction": {"lx": -0.65, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0, "l2": 0.88, "buttons": [], "tag": "pos:crash_cut_brake"},
                "mlAct": {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.80, "l2": 0.0, "buttons": ["r1"], "tag": "neural"},
                "appliedAction": {"lx": -0.65, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.0, "l2": 0.88, "buttons": [], "tag": "pos:crash_cut_brake"},
                "divergenceDetected": True,
            },
        ]
        tel_file.write_text("\n".join(json.dumps(r) for r in native_rows) + "\n", encoding="utf-8")
        meta_file.write_text(json.dumps({
            "ok": True,
            "clipPath": str(tmp_path / "clip.mp4"),
            "telemetryPath": str(tel_file),
            "frameCount": len(native_rows),
            "durationSec": 0.667,
            "fps": 6,
            "sampleMode": "positive",
            "stepMode": True,
            "divergenceFrames": 3,
            "stopReason": "duration_reached",
        }), encoding="utf-8")
        proc = subprocess.run(
            ["node", str(REPLAY_SCRIPT), "--telemetry", str(tel_file), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        rep = json.loads(proc.stdout)
        assert rep["ok"] is True and rep["clipsReplayed"] == 1 and rep["totalFrames"] == 4
        clip_rep = rep["clips"][0]
        assert clip_rep["recorded"]["schema"] == "native_swift"
        assert clip_rep["recorded"]["divergenceFrames"] == 3
        assert clip_rep["recorded"]["fsmActionNonNullFrames"] == 3
        assert clip_rep["recorded"]["appliedActionFrames"] == 4
        assert clip_rep["on"]["intervenedFrames"] == 3
        assert clip_rep["off"]["intervenedFrames"] == 0, "OFF passthrough must not falsely flag inherited mlAct buttons"
        assert clip_rep["abDiff"]["divergedFrames"] == 3

    assert DEFAULT_SETTLE_SEC == 27.0, f"expected DEFAULT_SETTLE_SEC=27.0, got {DEFAULT_SETTLE_SEC}"
    assert DEFAULT_FPS == 30, f"expected DEFAULT_FPS=30, got {DEFAULT_FPS}"
    pns_steps = build_waypoint_nearest_paynspray_steps()
    assert pns_steps[0]["buttons"] == ["options"] and pns_steps[-1]["buttons"] == ["options"]
    assert pns_steps[3]["duration"] >= 2.00, "map fade-in settle after cross must be >= 2.00s"
    assert sum(1 for x in pns_steps if x.get("buttons") == ["dpad_down"]) == 5, "4 downs to 🚗 載具 + 1 down to 給點顏色噴漆店"
    assert sum(1 for x in pns_steps if x.get("buttons") == ["dpad_right"]) == 2
    assert sum(float(x.get("duration", 0)) for x in pns_steps) < 12.0
    # Verify YYYYMMDD_HHMM_<meaning>.mp4 naming helper & hardlink creation
    assert format_named_mp4_filename(
        "/tmp/clips_native/20261224_231611_step3_verified_moving_ON_pos/clip.mp4",
        label="step3_verified_moving_ON_pos",
    ) == "20261224_2316_step3_verified_moving_ON_pos.mp4"
    with tempfile.TemporaryDirectory(prefix="v3_named_mp4_test_") as tmp_named:
        clip_dir = Path(tmp_named) / "20261225_002544_white_sedan_ignition"
        clip_dir.mkdir(parents=True)
        raw_mp4 = clip_dir / "clip.mp4"
        raw_mp4.write_bytes(b"fake-mp4")
        named_out = ensure_named_mp4_copy(str(raw_mp4), label="white_sedan_ignition")
        assert Path(named_out).name == "20261225_0025_white_sedan_ignition.mp4"
        assert Path(named_out).exists() and Path(named_out).read_bytes() == b"fake-mp4"
    print("GOLDEN_SAVE_AB_RUNNER_SELF_TEST_PASSED (5 AI slots 2..6 + save_to_ai_slot gated + pns_waypoint + named_mp4 + settle_sec=27.0 + fps=30 + native Swift 17-field replay verified)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Golden Save Fixture Loader & Paired ON/OFF A/B Live Test Runner")
    parser.add_argument("--base", default="http://127.0.0.1:8766")
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_load = sub.add_parser("load-save", help="Load GTA VI save by --fixture-id or --slot N (read-only; never overwrites)")
    p_load.add_argument("--fixture-id", default=None)
    p_load.add_argument("--slot", type=int, default=None)
    p_load.add_argument("--settle-sec", type=float, default=DEFAULT_SETTLE_SEC)
    p_load.add_argument("--no-wake", action="store_true")

    p_reg = sub.add_parser("register-fixture", help="Record an agent-owned Golden Save slot + exact savedDate in manifest (blocks user slots)")
    p_reg.add_argument("--id", required=True)
    p_reg.add_argument("--slot", type=int, required=True)
    p_reg.add_argument("--saved-date", required=True, help="Exact date/time string shown on GTA VI save slot, e.g. '26/12/24 19:05'")
    p_reg.add_argument("--scenario", required=True)
    p_reg.add_argument("--screenshot-ref", default="")

    p_keep = sub.add_parser("keepalive", help="Prevent GTA VI 15s idle cinematic camera")
    p_keep.add_argument("--interval", type=float, default=10.0)
    p_keep.add_argument("--duration", type=float, default=120.0)

    p_ab = sub.add_parser("ab-test", help="Run paired ON vs OFF live A/B test from identical Golden Save slot (read-only load)")
    p_ab.add_argument("--fixture-id", default=None)
    p_ab.add_argument("--slot", type=int, default=None)
    p_ab.add_argument("--label", required=True)
    p_ab.add_argument("--scripts", nargs="+", required=True)
    p_ab.add_argument("--entry", required=True)
    p_ab.add_argument("--on-cfg", default='{"toggles":{"crashCutBrake":true,"upperHoodShield":true,"phantomL2Filter":true,"oodCaution":true,"throttleFloor":true},"durationSec":12.0}')
    p_ab.add_argument("--off-cfg", default='{"allOff":true,"durationSec":12.0}')
    p_ab.add_argument("--duration", type=float, default=10.0)
    p_ab.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p_ab.add_argument("--settle-sec", type=float, default=DEFAULT_SETTLE_SEC)
    p_ab.add_argument("--force-python-harness", action="store_true")

    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "register-fixture":
        rec = register_agent_fixture(args.id, args.slot, args.saved_date, args.scenario, args.screenshot_ref)
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "load-save":
        meta = resolve_fixture_slot(args.fixture_id, args.slot)
        out = load_save_slot(args.base, meta["slot"], settle_sec=args.settle_sec, wake_camera=not args.no_wake)
        out["saveMeta"] = meta
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "keepalive":
        out = run_keepalive(args.base, interval=args.interval, duration=args.duration)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "ab-test":
        meta = resolve_fixture_slot(args.fixture_id, args.slot)
        out = run_ab_test(
            base=args.base,
            slot=meta["slot"],
            label=args.label,
            scripts=args.scripts,
            entry=args.entry,
            on_cfg=json.loads(args.on_cfg),
            off_cfg=json.loads(args.off_cfg),
            duration=args.duration,
            fps=args.fps,
            settle_sec=args.settle_sec,
            prefer_native=not args.force_python_harness,
        )
        out["saveMeta"] = meta
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
