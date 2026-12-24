#!/usr/bin/env python3
"""
GCP Step 0a (磁碟安全精簡版): 從 Hugging Face `OpenMOSS-Team/GTAVI-preview` 精選 6 支 1 小時長片，
每支裁切中段連續 100 秒 (3,000 幀 @ 15fps = 總計 18,000 幀高清 720p，涵蓋過場/室內/戰鬥/駕駛/步行)，
轉存成輕量短片後立刻刪除原始 1 小時大檔（總磁碟佔用 < 0.5 GB，絕不撐爆 214 GB 硬碟！）。
"""
import argparse
import json
import os
import subprocess
import sys
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", default=".")
    ap.add_argument("--repo-id", default="OpenMOSS-Team/GTAVI-preview")
    ap.add_argument("--max-clips", type=int, default=6, help="Number of 1-hr OpenMOSS parts to sample from")
    ap.add_argument("--frames-per-clip", type=int, default=3000, help="15fps frames per clip (3000 = 200s)")
    args = ap.parse_args()

    out_dir = os.path.join(args.bundle_dir, "openmoss_clips")
    raw_tmp = os.path.join(args.bundle_dir, "_openmoss_raw_tmp")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(raw_tmp, exist_ok=True)

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        os.system(f"{sys.executable} -m pip install -q huggingface_hub")
        from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    print(f"[Step0a] Listing {args.repo_id}...", flush=True)
    try:
        files = api.list_repo_files(repo_id=args.repo_id, repo_type="dataset")
    except Exception as e:
        print(f"[Step0a] WARNING: {e}; skipping OpenMOSS cleanly.", flush=True)
        return

    mp4_files = sorted([f for f in files if f.endswith(".mp4")])
    if not mp4_files:
        print("[Step0a] No mp4 files found; skipping.", flush=True)
        return

    idxs = np.linspace(0, len(mp4_files) - 1, min(args.max_clips, len(mp4_files)), dtype=int)
    chosen = [mp4_files[int(i)] for i in idxs]
    print(f"[Step0a] Sampling {len(chosen)}/{len(mp4_files)} diverse OpenMOSS parts ({args.frames_per_clip} frames @15fps each)...", flush=True)

    clips_meta = []
    acc = {k: [] for k in ["ep_id", "frame_idx", "ts", "act16", "state13", "split"]}
    cid = 0

    for rf in chosen:
        try:
            loc_mp4 = hf_hub_download(repo_id=args.repo_id, repo_type="dataset", filename=rf, local_dir=raw_tmp)
        except Exception as e:
            print(f"[Step0a] Skip {rf}: {e}", flush=True)
            continue

        cap = cv2.VideoCapture(loc_mp4)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        if nf < 300:
            os.remove(loc_mp4)
            continue

        # Extract a clean 200-second continuous 512x288 @ 15fps segment from ~35% into the 1-hr video using ffmpeg!
        start_sec = int(max(10, (nf / max(1.0, fps)) * 0.35))
        dur_sec = int(args.frames_per_clip / 15.0)
        dst_mp4 = os.path.join(out_dir, f"om_{cid:02d}.mp4")
        cmd = [
            "ffmpeg", "-y", "-ss", str(start_sec), "-i", loc_mp4,
            "-t", str(dur_sec), "-vf", "scale=512:288,fps=15",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an", dst_mp4,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        # Immediately delete giant 1-hr source file (and HF cache blob!) to keep disk super clean!
        try:
            real_p = os.path.realpath(loc_mp4)
            if os.path.exists(loc_mp4): os.remove(loc_mp4)
            if os.path.exists(real_p) and real_p != loc_mp4: os.remove(real_p)
        except Exception:
            pass

        if not os.path.exists(dst_mp4):
            continue
        cap2 = cv2.VideoCapture(dst_mp4)
        ns = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
        cap2.release()
        if ns < 60:
            continue

        rel_mp4 = os.path.relpath(dst_mp4, args.bundle_dir)
        sp = 1 if (cid == len(chosen) - 1) else 0
        clips_meta.append({
            "clip_id": cid, "orig_repo_file": rf, "bundle_mp4": rel_mp4,
            "orig_frames": ns, "stride": 1, "sampled_frames": ns, "fps": 15.0,
        })
        acc["ep_id"].append(np.full((ns,), cid, dtype=np.int32))
        acc["frame_idx"].append(np.arange(ns, dtype=np.int32))
        acc["ts"].append(np.arange(ns, dtype=np.float32) / 15.0)
        # Vision-only diversity pool (OpenMOSS recordings/obs-001/media/part-*.json are media metadata, not per-frame gamepad)
        acc["act16"].append(np.zeros((ns, 16), dtype=np.float32))
        acc["state13"].append(np.zeros((ns, 13), dtype=np.uint8))  # filled by Step 0b GPU VLM!
        acc["split"].append(np.full((ns,), sp, dtype=np.uint8))
        print(f"  [Step0a] Saved {rel_mp4}: {ns} frames ({os.path.getsize(dst_mp4)/1e6:.1f} MB)", flush=True)
        cid += 1

    # Remove tmp folder
    subprocess.run(["rm", "-rf", raw_tmp], check=False)
    if not clips_meta:
        print("[Step0a] No clips extracted; continuing with PS5 + Bonus + 84K.", flush=True)
        return

    np.savez_compressed(
        os.path.join(args.bundle_dir, "openmoss_v2_labels.npz"),
        ep_id=np.concatenate(acc["ep_id"]),
        frame_idx=np.concatenate(acc["frame_idx"]),
        timestamp_sec=np.concatenate(acc["ts"]),
        act16=np.concatenate(acc["act16"]),
        game_state13=np.concatenate(acc["state13"]),
        split_id=np.concatenate(acc["split"]),
    )
    with open(os.path.join(args.bundle_dir, "openmoss_manifest.json"), "w") as f:
        json.dump({"repo_id": args.repo_id, "total_clips": len(clips_meta), "total_sampled_frames": int(sum(c["sampled_frames"] for c in clips_meta)), "clips": clips_meta}, f, indent=2)
    print(f"[Step0a] DONE! {len(clips_meta)} compact OpenMOSS clips ({sum(c['sampled_frames'] for c in clips_meta):,} frames) ready!", flush=True)


if __name__ == "__main__":
    main()
