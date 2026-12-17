#!/usr/bin/env python3
"""
Convert recorded PS5GeminiAgent Training Mode episodes (`datasets/<timestamp>_<title>/`)
into a standard HuggingFace LeRobot Dataset v3.0 ready for `lerobot-train --policy.type=act`.

Usage:
  python scripts/export_lerobot_v3.py \
      --input-dir /Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/datasets \
      --output-dir /Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/lerobot_dataset_v3 \
      --repo-id local/ps5_gta6_v1 \
      --latency-frames 3
"""
import argparse
import json
import shutil
from pathlib import Path
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Export PS5 training episodes to LeRobot Dataset v3.0")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, default="local/ps5_gta6_v1")
    parser.add_argument("--latency-frames", type=int, default=3, help="Constant Remote Play frame offset d (aligns frame[t] with action[t+d])")
    parser.add_argument("--driving-only", action="store_true", help="Export 3-dim driving action [left_x, r2, l2] instead of full 19-dim DualSense")
    args = parser.parse_args()

    from lerobot.datasets import LeRobotDataset

    action_names = (
        ["left_x", "r2_throttle", "l2_brake"]
        if args.driving_only
        else [
            "left_x", "left_y", "right_x", "right_y", "r2_throttle", "l2_brake",
            "cross", "circle", "square", "triangle", "l1", "r1",
            "l3", "r3", "dpad_up", "dpad_down", "dpad_left", "dpad_right", "options",
        ]
    )

    features = {
        "observation.images.main": {
            "dtype": "video",
            "shape": (256, 256, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": ["speed_proxy", "is_driving", "is_on_foot", "is_cracking", "is_flying", "is_combat"],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_names),),
            "names": action_names,
        },
        "intervention": {
            "dtype": "bool",
            "shape": (1,),
            "names": ["human_takeover"],
        },
    }

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.output_dir,
        fps=30,
        robot_type="ps5_dualsense",
        features=features,
        use_videos=True,
    )

    ep_dirs = sorted([p for p in args.input_dir.iterdir() if p.is_dir() and (p / "meta.json").exists()])
    print(f"Found {len(ep_dirs)} episodes in {args.input_dir}")

    d = max(0, args.latency_frames)
    for ep_dir in ep_dirs:
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        actions = [json.loads(line) for line in (ep_dir / "actions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        cap = cv2.VideoCapture(str(ep_dir / "frames.mp4"))
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[0] != 256 or rgb.shape[1] != 256:
                rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
        cap.release()

        n = min(len(frames), len(actions)) - d
        if n <= 5:
            print(f"Skipping too-short episode: {meta.get('title')}")
            continue

        cat = meta.get("category", "general")
        task_str = f"{cat}: {meta.get('title', 'untitled')}"
        for i in range(n):
            act_rec = actions[i + d]
            raw_act = act_rec["action"]
            act_vec = [raw_act[0], raw_act[4], raw_act[5]] if args.driving_only else raw_act
            state_vec = [
                float(act_rec.get("speedProxy", 0.0)),
                1.0 if cat == "driving" else 0.0,
                1.0 if cat == "on_foot" else 0.0,
                1.0 if cat == "cracking" else 0.0,
                1.0 if cat == "flying" else 0.0,
                1.0 if cat == "combat" else 0.0,
            ]
            dataset.add_frame({
                "observation.images.main": frames[i],
                "observation.state": np.array(state_vec, dtype=np.float32),
                "action": np.array(act_vec, dtype=np.float32),
                "intervention": np.array([bool(act_rec.get("humanTakeover", True))], dtype=np.bool_),
                "task": task_str,
            })
        dataset.save_episode()
        print(f"  + Saved '{meta.get('title')}' ({n} aligned frames, d={d})")

    dataset.finalize()
    print(f"Done! Finalized LeRobot Dataset v3.0 at {args.output_dir}")


if __name__ == "__main__":
    main()
