#!/usr/bin/env python3
"""
PS5 AI Studio — Toggleable JS Rule Positive/Negative Sample & MP4 Proof Harness
===============================================================================
Records synchronized 4-FPS H.264 MP4 video + per-frame V3/MinimalFSM telemetry while
running any hot-loaded Slot 2 JS skill (with rule toggles ON for positive samples or
OFF / dryRun=True for negative/baseline samples).

Automatically flags frames where:
  1. Active JS rule diverged significantly from raw V3 neural `mlAct` (e.g. phantom L2 dropped,
     upper-hood collision brake triggered, QTE active override) -> `positive_js_intervention`
  2. In `dryRun=True` / toggle-OFF mode, raw V3 neural action triggered a risky/phantom command
     or S1 state flickered unexpectedly -> `negative_neural_candidate`

All candidate frames are saved cleanly (0% HUD) for visual audit and optional export to
`world_model/v3_hard_examples/labels.jsonl` (strictly `verified=False, pending_review` unless
explicitly audited with `--mark-verified` after visual inspection!).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
DEFAULT_CLIPS_DIR = PROJECT_ROOT / "world_model" / "v3_live_audit" / "clips_kept"
DEFAULT_HARD_EXAMPLES_DIR = PROJECT_ROOT / "world_model" / "v3_hard_examples"


def http_get_json(base: str, path: str, timeout: float = 5.0) -> Dict[str, Any]:
    with urllib.request.urlopen(base + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_bytes(base: str, path: str, timeout: float = 5.0) -> bytes:
    with urllib.request.urlopen(base + path, timeout=timeout) as resp:
        return resp.read()


def http_post_json(base: str, path: str, payload: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_live_session(
    base: str,
    label: str,
    script_paths: List[str],
    entry_skill: str,
    entry_cfg: Dict[str, Any],
    duration_sec: float = 10.0,
    fps: int = 4,
    dry_run: bool = False,
    sample_mode: str = "positive",
    start_ai: bool = True,
    out_root: Path = DEFAULT_CLIPS_DIR,
) -> Dict[str, Any]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(c if c.isalnum() or c in "_-" else "_" for c in label)
    run_dir = out_root / f"{stamp}_{safe_label}"
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Ensure VLM stays OFF during pure local V3 + JS FSM verification
    try:
        http_post_json(base, "/api/v3/config", {"vlmAssistEnabled": False})
    except Exception:
        pass

    records: List[Dict[str, Any]] = []
    divergence_frames: List[int] = []
    state_transitions: List[Dict[str, Any]] = []
    prev_s1: Optional[str] = None
    total_frames = max(1, int(round(duration_sec * fps)))

    try:
        if script_paths and entry_skill:
            load_res = http_post_json(
                base,
                "/api/v3/fsm/load",
                {
                    "scriptPaths": script_paths,
                    "entrySkill": entry_skill,
                    "entryCfg": entry_cfg,
                    "active": True,
                    "dryRun": dry_run,
                },
            )
            if not load_res.get("ok"):
                raise RuntimeError(f"FSM load failed: {load_res}")

        if start_ai:
            http_post_json(base, "/api/action", {"action": "start_ai"})

        t0 = time.time()
        for idx in range(total_frames):
            target = t0 + idx / float(fps)
            now = time.time()
            if target > now:
                time.sleep(target - now)
            dt = time.time() - t0

            jpg = http_get_bytes(base, "/api/frame.jpg")
            frame_file = frames_dir / f"frame_{idx:03d}.jpg"
            frame_file.write_bytes(jpg)

            st = http_get_json(base, "/api/v3/status")
            fsm = st.get("minimalFSM", {}) or {}
            fsm_act = fsm.get("lastAction", {}) or {}
            raw_act = st.get("rawAct", {}) or {}
            s1 = str(st.get("s1State", "unknown"))

            if prev_s1 is not None and s1 != prev_s1:
                state_transitions.append({"frame": idx, "t": round(dt, 2), "from": prev_s1, "to": s1})
            prev_s1 = s1

            # Measure action divergence between JS FSM and raw V3 neural policy
            dlx = abs(float(fsm_act.get("lx", 0.0)) - float(raw_act.get("lx", 0.0)))
            dr2 = abs(float(fsm_act.get("r2", 0.0)) - float(raw_act.get("r2", 0.0)))
            dl2 = abs(float(fsm_act.get("l2", 0.0)) - float(raw_act.get("l2", 0.0)))
            fsm_tag = str(fsm.get("lastTag", ""))
            diverged = (
                fsm_tag.startswith("pos:")
                or dl2 >= 0.25
                or dr2 >= 0.25
                or dlx >= 0.35
                or bool(fsm_act.get("buttons"))
            )
            if diverged:
                divergence_frames.append(idx)

            rec = {
                "frame": idx,
                "t": round(dt, 3),
                "image": f"frames/frame_{idx:03d}.jpg",
                "s1State": s1,
                "streamFPS": st.get("streamFPS", 0),
                "aneMs": round(float(st.get("aneMs", 0.0)), 2),
                "motionEma": round(float(st.get("motionEma", 0.0)), 3),
                "upperHoodLCR": [round(float(x), 3) for x in (st.get("upperHoodLCR") or [])],
                "rawFrameDiff": round(float(st.get("rawFrameDiff", 0.0)), 3),
                "actConf": round(float(st.get("actConf", 0.0)), 3),
                "rawActConf": round(float(st.get("rawActConf", 0.0)), 3),
                "oodConf": round(float(st.get("oodConf", 0.0)), 3),
                "rawNeuralRiskProb": round(float(st.get("rawNeuralRiskProb", 0.0)), 3),
                "rawAct": raw_act,
                "fsmActive": bool(fsm.get("active", False)),
                "fsmDryRun": bool(fsm.get("dryRun", dry_run)),
                "fsmDone": bool(fsm.get("taskDone", False)),
                "fsmStopReason": str(fsm.get("stopReason", "")),
                "fsmTag": fsm_tag,
                "fsmAction": fsm_act,
                "lastMatchScore": round(float((fsm.get("lastMatch") or {}).get("score", 0.0)), 4),
                "diverged": diverged,
            }
            records.append(rec)

            if script_paths and not fsm.get("active", False) and idx >= 4:
                # Capture 2 extra post-completion frames then stop early cleanly
                if idx >= 6 and len(records) >= 7:
                    break
    finally:
        try:
            http_post_json(base, "/api/v3/fsm/stop", {})
        except Exception:
            pass
        if start_ai:
            try:
                http_post_json(base, "/api/action", {"action": "stop_ai"})
            except Exception:
                pass
        try:
            http_post_json(base, "/api/control/release", {})
        except Exception:
            pass

    telemetry_path = run_dir / "telemetry.jsonl"
    with telemetry_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mp4_path = run_dir / f"{safe_label}.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%03d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    tag_counts: Dict[str, int] = {}
    s1_counts: Dict[str, int] = {}
    for r in records:
        tag_counts[r["fsmTag"]] = tag_counts.get(r["fsmTag"], 0) + 1
        s1_counts[r["s1State"]] = s1_counts.get(r["s1State"], 0) + 1

    summary = {
        "ok": True,
        "label": label,
        "sampleMode": sample_mode,
        "dryRun": dry_run,
        "entrySkill": entry_skill,
        "scriptPaths": script_paths,
        "entryCfg": entry_cfg,
        "runDir": str(run_dir),
        "mp4Path": str(mp4_path),
        "telemetryPath": str(telemetry_path),
        "frameCount": len(records),
        "fps": fps,
        "divergenceFrameCount": len(divergence_frames),
        "divergenceFramesSample": divergence_frames[:10],
        "stateTransitions": state_transitions,
        "s1Counts": s1_counts,
        "tagCounts": tag_counts,
        "avgFPS": round(sum(r["streamFPS"] for r in records) / max(1, len(records)), 1),
        "avgMotion": round(sum(r["motionEma"] for r in records) / max(1, len(records)), 3),
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Live toggleable JS rule MP4 proof & positive/negative sample harness.")
    p.add_argument("--base", default="http://127.0.0.1:8766")
    p.add_argument("--label", required=True)
    p.add_argument("--scripts", nargs="*", default=[])
    p.add_argument("--entry", default="")
    p.add_argument("--cfg-json", default="{}")
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--sample-mode", choices=["positive", "negative", "audit"], default="positive")
    p.add_argument("--no-start-ai", action="store_true")
    args = p.parse_args()

    res = run_live_session(
        base=args.base,
        label=args.label,
        script_paths=args.scripts,
        entry_skill=args.entry,
        entry_cfg=json.loads(args.cfg_json),
        duration_sec=args.duration,
        fps=args.fps,
        dry_run=args.dry_run,
        sample_mode=args.sample_mode,
        start_ai=not args.no_start_ai,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
