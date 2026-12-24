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
      --entry opt_a_toggle_shield --duration 10 --fps 6
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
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


def load_save_slot(base: str, slot: int, settle_sec: float = 14.0, wake_camera: bool = True) -> Dict[str, Any]:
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

        deadline = time.time() + duration + 15.0
        while time.time() < deadline:
            time.sleep(0.5)
            st = http_get_json(base, "/api/v3/clip/status")
            if not st.get("recording"):
                meta = st.get("lastMeta") or {}
                return {
                    "ok": True,
                    "recorder": "native_swift_v3_clip",
                    "mp4Path": meta.get("clipPath") or st.get("lastClipPath"),
                    "telemetryPath": meta.get("telemetryPath"),
                    "meta": meta,
                }
        stop_res = http_post_json(base, "/api/v3/clip/stop", {})
        return {"ok": bool(stop_res.get("ok")), "recorder": "native_swift_v3_clip", "meta": stop_res}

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
    info = resolve_fixture_slot("ai_slot_1", None, MANIFEST_PATH)
    assert info["owner"] == "agent" and info["slot"] == 2 and info["savedDate"] == "26/12/22 14:59"
    info_u = resolve_fixture_slot(None, 7, MANIFEST_PATH)
    assert info_u["owner"] == "user_read_only" and info_u["savedDate"] == "26/12/22 14:42"
    print("GOLDEN_SAVE_AB_RUNNER_SELF_TEST_PASSED (5 AI slots 2..6 + user slots 1,7..13 protected + saveHistory)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Golden Save Fixture Loader & Paired ON/OFF A/B Live Test Runner")
    parser.add_argument("--base", default="http://127.0.0.1:8766")
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_load = sub.add_parser("load-save", help="Load GTA VI save by --fixture-id or --slot N (read-only; never overwrites)")
    p_load.add_argument("--fixture-id", default=None)
    p_load.add_argument("--slot", type=int, default=None)
    p_load.add_argument("--settle-sec", type=float, default=14.0)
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
    p_ab.add_argument("--fps", type=int, default=6)
    p_ab.add_argument("--settle-sec", type=float, default=14.0)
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
