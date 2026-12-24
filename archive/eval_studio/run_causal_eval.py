#!/usr/bin/env python3
"""
Unified CLI for PS5 AI Studio Causal World-Model Evaluation & Continuous Debug-Optimization.

Examples:
  # Evaluate & continuously optimize across ALL recorded PS5 datasets + YouTube reference videos:
  local_d1/.venv/bin/python -m eval_studio.run_causal_eval --all --optimize --rounds 60

  # Evaluate a single local video or dataset folder:
  local_d1/.venv/bin/python -m eval_studio.run_causal_eval --video datasets/20261217_222432_開車示範_2224

  # Download & evaluate a YouTube gameplay video directly:
  local_d1/.venv/bin/python -m eval_studio.run_causal_eval --video "https://youtu.be/..." --optimize
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .optimizer import optimize_causal_policy
from .report_generator import generate_reports
from .video_features import VideoEpisodeData, load_video_episode


REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = REPO_ROOT / "datasets"
REF_VIDEOS_DIR = DATASETS_DIR / "reference_videos"
S0_MODEL_PATH = DATASETS_DIR / "s0_swift_model.json"
LEDGER_PATH = REPO_ROOT / "eval_studio" / "experiments_ledger.jsonl"
HTML_REPORT_PATH = REPO_ROOT / "logs" / "causal_eval_report.html"
MD_REPORT_PATH = REPO_ROOT / "logs" / "causal_eval_report.md"


def _download_youtube_if_url(target_str: str) -> Path:
    if not (target_str.startswith("http://") or target_str.startswith("https://")):
        return Path(target_str).expanduser().resolve()
    REF_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    yt_dlp = REPO_ROOT / "local_d1" / ".venv" / "bin" / "yt-dlp"
    yt_bin = str(yt_dlp) if yt_dlp.exists() else "yt-dlp"
    cmd = [
        yt_bin,
        "--remote-components", "ejs:github",
        "-f", "best[height<=720][ext=mp4]/18/best",
        "--print", "after_move:filepath",
        "-o", str(REF_VIDEOS_DIR / "%(id)s.%(ext)s"),
        target_str,
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()
    return Path(out[-1]).resolve()


def _discover_all_targets() -> list[Path]:
    targets: list[Path] = []
    if DATASETS_DIR.exists():
        for p in sorted(DATASETS_DIR.iterdir()):
            if p.is_dir() and not p.name.startswith(".") and (p / "frames.mp4").exists():
                targets.append(p)
    if REF_VIDEOS_DIR.exists():
        for p in sorted(REF_VIDEOS_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv"):
                targets.append(p)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="PS5 AI Studio Causal Prediction & Continuous Optimization")
    parser.add_argument("--all", action="store_true", help="Evaluate all datasets & reference videos")
    parser.add_argument("--video", action="append", default=[], help="Video path, dataset dir, or YouTube URL")
    parser.add_argument("--interval", type=float, default=1.0, help="Sample interval in seconds")
    parser.add_argument("--max-frames", type=int, default=75, help="Max sampled frames per video")
    parser.add_argument("--horizon", type=int, default=3, help="Abstract causal horizon steps (t+H)")
    parser.add_argument("--optimize", action="store_true", help="Run continuous optimization loop")
    parser.add_argument("--rounds", type=int, default=60, help="Optimization rounds")
    parser.add_argument("--no-promote", action="store_true", help="Do not overwrite s0_swift_model.json")
    parser.add_argument("--open", action="store_true", help="Open HTML report in browser when done")
    args = parser.parse_args()

    targets: list[Path] = []
    if args.all or not args.video:
        targets.extend(_discover_all_targets())
    for v in args.video:
        targets.append(_download_youtube_if_url(v))

    if not targets:
        print("No videos or datasets found to evaluate.", file=sys.stderr)
        sys.exit(1)

    if S0_MODEL_PATH.exists():
        artifact = json.loads(S0_MODEL_PATH.read_text(encoding="utf-8"))
    else:
        artifact = {
            "classes": ["combat", "driving", "on_foot"],
            "genome": {
                "baseThrottle": 0.95, "minCruiseThrottle": 0.30, "turnThrottleDrop": 0.50,
                "blockBrakeThresh": 0.72, "blockBrakeGain": 0.60, "kpRoute": 0.96,
                "kpHeading": 0.12, "kdSteer": 0.08, "kpRoadOffset": 0.62,
                "kpOpenBalance": 0.18, "steerEma": 0.35, "deadzone": 0.04,
                "stuckSecThresh": 2.5, "combatForwardBias": 0.10, "combatStrafeGain": 0.10,
            },
            "judgeBias": [-4.0, 1.0, 1.5],
            "judgeWeights": [[0.0, 0.0, 0.0] for _ in range(18)],
        }

    episodes: list[VideoEpisodeData] = []
    for t in targets:
        try:
            ep = load_video_episode(t, sample_interval_sec=args.interval, max_frames=args.max_frames)
            if len(ep.frames) >= 4:
                episodes.append(ep)
                print(
                    f"[loaded] {ep.video_id}: {len(ep.frames)} frames "
                    f"({ep.duration_sec:.0f}s @ {ep.sample_interval_sec:.1f}s/step, "
                    f"human_actions={'YES' if ep.has_human_actions else 'NO'})"
                )
        except Exception as e:
            print(f"[warn] skipping {t}: {e}", file=sys.stderr)

    if not episodes:
        print("No valid video episodes could be loaded.", file=sys.stderr)
        sys.exit(1)

    rounds = args.rounds if args.optimize else 0
    opt = optimize_causal_policy(
        episodes=episodes,
        base_artifact=artifact,
        rounds=rounds,
        horizon_steps=args.horizon,
        ledger_path=LEDGER_PATH,
    )

    if opt.promoted and not args.no_promote:
        S0_MODEL_PATH.write_text(
            json.dumps(opt.best_artifact, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[promoted] Updated {S0_MODEL_PATH} (+{opt.best.overall_composite - opt.baseline.overall_composite:.2f} pts)")

    generate_reports(
        episodes=episodes,
        opt=opt,
        html_out=HTML_REPORT_PATH,
        md_out=MD_REPORT_PATH,
        horizon_steps=args.horizon,
    )

    print(
        f"\n=== CAUSAL EVAL SUMMARY ===\n"
        f"Baseline Composite : {opt.baseline.overall_composite:.2f}\n"
        f"Optimized Composite: {opt.best.overall_composite:.2f} "
        f"({opt.best.overall_composite - opt.baseline.overall_composite:+.2f})\n"
        f"Mode Acc           : {opt.baseline.avg_mode_acc:.1f}% -> {opt.best.avg_mode_acc:.1f}%\n"
        f"Action Fidelity    : {opt.baseline.avg_action_score:.1f}% -> {opt.best.avg_action_score:.1f}%\n"
        f"t+1 Transition Acc : {opt.baseline.avg_t1_acc:.1f}% -> {opt.best.avg_t1_acc:.1f}%\n"
        f"t+H Causal Event   : {opt.baseline.avg_causal_event_acc:.1f}% -> {opt.best.avg_causal_event_acc:.1f}%\n"
        f"False Brake Rate   : {opt.baseline.avg_false_brake_rate:.1f}% -> {opt.best.avg_false_brake_rate:.1f}%\n"
        f"False Driving Rate : {opt.baseline.avg_false_driving_rate:.1f}% -> {opt.best.avg_false_driving_rate:.1f}%\n"
        f"HTML Dashboard     : {HTML_REPORT_PATH}\n"
        f"Markdown Diagnosis : {MD_REPORT_PATH}\n"
    )

    if args.open:
        subprocess.Popen(["open", str(HTML_REPORT_PATH)])


if __name__ == "__main__":
    main()
