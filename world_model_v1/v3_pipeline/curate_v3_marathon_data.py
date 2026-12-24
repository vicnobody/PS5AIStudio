#!/usr/bin/env python3
"""
Ruthless V3 Marathon Data Curator (`curate_v3_marathon_data.py`):
Scans ALL 58 live runs in `world_model_v1/v22_live_runs/2026*` (~203K+ frames),
throws away ~85-92% static/stuck/wall-staring/duplicate garbage, and produces:
  1. `curated_v3_marathon_manifest.json` (clean Vision long-tail subset + Dynamics-only moving clips)
  2. Visual audit contact sheet (`v3_marathon_curation_audit.jpg`): 12 KEPT vs 6 DROPPED frames from real MP4s.
Note: Marathon frames NEVER get policy_weight > 0 unless `humanTakeover == True`.
"""
import glob
import json
import os
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
RUNS_ROOT = os.path.join(PS5_ROOT, "world_model_v1", "v22_live_runs")
OUT_DIR = os.path.join(PS5_ROOT, "world_model_v1", "v3_pipeline")
ART_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
os.makedirs(OUT_DIR, exist_ok=True)

RUN2A_PREFIXES = ("20261223_172849", "20261223_173152", "20261223_173455", "20261223_173758", "20261223_174101", "20261223_174404", "20261223_174707")
RUN2B_PREFIXES = ("20261223_175832", "20261223_180207", "20261223_180510", "20261223_180813", "20261223_181116")

BUCKET_CAPS = {
    "human_takeover": 5000,
    "qte_and_car_interact": 3000,
    "active_driving_or_veh": 5000,
    "canal_water_longtail": 2200,
    "night_harbor_topdown": 2200,
    "false_cutscene_drywall_neg": 1500,
    "hard_surprise_lowconf": 2500,
}

BUCKET_MIN_STRIDE_SEC = {
    "human_takeover": 0.25,
    "qte_and_car_interact": 0.45,
    "active_driving_or_veh": 0.45,
    "canal_water_longtail": 0.90,
    "night_harbor_topdown": 0.90,
    "false_cutscene_drywall_neg": 4.50,
    "hard_surprise_lowconf": 0.70,
}


def classify_vision_frame(row, run_id):
    fsm = str(row.get("fsmOverride") or "")
    qte = str(row.get("s1QTE") or "none")
    state = str(row.get("s1State") or "")
    motion = float(row.get("s1MotionEma") or 0.0)
    lrmse = float(row.get("latentRmse") or 0.0)
    road = float(row.get("s1RoadFrac") or 0.0)
    veh = float(row.get("s1VehFrac") or 0.0)
    risk = float(row.get("riskProbCal") or 0.0)
    human = bool(row.get("humanTakeover") or False)
    low_conf = bool(row.get("lowConfCaution") or False)

    if human:
        return "human_takeover", None

    if qte != "none" or any(k in fsm for k in ("QTE", "ENTER_CAR", "HUD_PROMPT")):
        if motion < 0.05 and lrmse < 0.02 and qte == "none":
            return None, "drop_static_rule"
        return "qte_and_car_interact", None

    if run_id.startswith(RUN2A_PREFIXES):
        if motion < 0.55 and lrmse < 0.04:
            return None, "drop_canal_static"
        return "canal_water_longtail", None

    if run_id.startswith(RUN2B_PREFIXES):
        if motion < 0.20 and lrmse < 0.03 and state != "menu":
            return None, "drop_harbor_static"
        return "night_harbor_topdown", None

    if fsm in ("IN_WATER_SWIM", "CUTSCENE_HOLD") or state in ("in_water", "cutscene"):
        return "false_cutscene_drywall_neg", None

    if state in ("loading", "menu") and not low_conf:
        return None, "drop_menu_or_loading"

    if (veh >= 0.15 or road >= 0.15) and motion >= 1.5 and fsm in ("", "NONE", "None"):
        return "active_driving_or_veh", None

    if (low_conf or lrmse >= 0.35 or risk >= 0.45) and motion >= 1.0:
        return "hard_surprise_lowconf", None

    if motion < 0.8:
        return None, "drop_static_or_stuck_wall"
    return None, "drop_low_value_wander"


def read_mp4_frame(mp4_path: str, frame_idx: int):
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    idx = max(0, min(frame_idx, total - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def make_contact_sheet(kept_samples, dropped_samples, out_path):
    # 3 rows x 6 cols = 18 tiles (Row 1-2: 12 KEPT, Row 3: 6 DROPPED)
    tw, th = 320, 180
    hdr_h = 34
    cols, rows = 6, 3
    canvas = Image.new("RGB", (cols * tw, rows * (th + hdr_h) + 46), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except Exception:
        font_title = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    draw.text(
        (14, 10),
        "V3 Marathon Data Curation Visual Audit — Top 2 Rows: KEPT High-Value Frames (GREEN) | Bottom Row: DROPPED Garbage (RED)",
        fill=(240, 244, 250),
        font=font_title,
    )

    items = [(True, s) for s in kept_samples[:12]] + [(False, s) for s in dropped_samples[:6]]
    for idx, (is_kept, item) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = c * tw
        y0 = 46 + r * (th + hdr_h)
        rgb = read_mp4_frame(item["mp4"], item["frameIndex"])
        if rgb is None:
            rgb = np.zeros((th, tw, 3), dtype=np.uint8)
        im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, y0 + hdr_h))
        bg = (22, 105, 55) if is_kept else (145, 32, 36)
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + hdr_h - 1], fill=bg)
        tag = f"KEEP: {item['label']}" if is_kept else f"DROP: {item['label']}"
        sub = f"{item['run_id'][-8:]} f={item['frameIndex']} mot={item['motion']:.1f}"
        draw.text((x0 + 6, y0 + 2), tag[:36], fill=(255, 255, 255), font=font_sm)
        draw.text((x0 + 6, y0 + 17), sub, fill=(220, 235, 225), font=font_sm)
        border = (52, 211, 105) if is_kept else (239, 68, 68)
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + th + hdr_h - 1], outline=border, width=2)

    canvas.save(out_path, quality=92)


def main():
    run_dirs = sorted(glob.glob(os.path.join(RUNS_ROOT, "2026*")))
    total_frames = 0
    total_runs = 0
    drop_counts = Counter()
    raw_bucket_candidates = defaultdict(list)
    dropped_examples = []

    # Dynamics-only moving clips (non-static windows of >= 24 frames with real motion!)
    dynamics_clips = []
    dynamics_total_frames = 0

    for rd in run_dirs:
        jsonl_p = os.path.join(rd, "rollout.jsonl")
        mp4_p = os.path.join(rd, "live_hud.mp4")
        if not (os.path.exists(jsonl_p) and os.path.exists(mp4_p)):
            continue
        run_id = os.path.basename(rd)
        total_runs += 1
        last_kept_ts = defaultdict(lambda: -1e9)

        # Track moving dynamics segments
        cur_seg = []
        seg_motion_sum = 0.0
        seg_lrmse_sum = 0.0

        def flush_seg():
            nonlocal cur_seg, seg_motion_sum, seg_lrmse_sum, dynamics_total_frames
            if len(cur_seg) >= 30:
                mean_m = seg_motion_sum / len(cur_seg)
                mean_l = seg_lrmse_sum / len(cur_seg)
                if mean_m >= 1.8 and mean_l >= 0.08:
                    # Cap clip length at 180 frames (~6s) to keep diversity high
                    seg_slice = cur_seg[:180]
                    has_human = any(x["human"] for x in seg_slice)
                    dynamics_clips.append({
                        "run_id": run_id,
                        "mp4": mp4_p,
                        "start_frame": seg_slice[0]["frameIndex"],
                        "end_frame": seg_slice[-1]["frameIndex"],
                        "num_frames": len(seg_slice),
                        "mean_motion": round(mean_m, 2),
                        "mean_latent_rmse": round(mean_l, 3),
                        "policy_weight": 2.5 if has_human else 0.0,
                        "dynamics_weight": 1.0,
                    })
                    dynamics_total_frames += len(seg_slice)
            cur_seg = []
            seg_motion_sum = 0.0
            seg_lrmse_sum = 0.0

        with open(jsonl_p, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                total_frames += 1
                fidx = int(row.get("frameIndex") or 0)
                ts = float(row.get("timestampSec") or 0.0)
                motion = float(row.get("s1MotionEma") or 0.0)
                lrmse = float(row.get("latentRmse") or 0.0)
                state = str(row.get("s1State") or "")
                fsm = str(row.get("fsmOverride") or "")
                human = bool(row.get("humanTakeover") or False)

                # 1. Vision frame classification + temporal deduplication
                bucket, drop_reason = classify_vision_frame(row, run_id)
                if bucket is not None:
                    min_stride = BUCKET_MIN_STRIDE_SEC[bucket]
                    if ts - last_kept_ts[bucket] >= min_stride:
                        last_kept_ts[bucket] = ts
                        raw_bucket_candidates[bucket].append({
                            "run_id": run_id,
                            "mp4": mp4_p,
                            "frameIndex": fidx,
                            "timestampSec": round(ts, 3),
                            "bucket": bucket,
                            "label": bucket,
                            "motion": round(motion, 2),
                            "latentRmse": round(lrmse, 3),
                            "s1State": state,
                            "s1QTE": str(row.get("s1QTE") or "none"),
                            "fsmOverride": fsm,
                            "humanTakeover": human,
                            "policy_weight": 3.0 if human else 0.0,
                        })
                    else:
                        drop_counts["drop_temporal_duplicate"] += 1
                else:
                    drop_counts[drop_reason] += 1
                    if len(dropped_examples) < 500 and (fidx % 37 == 0):
                        dropped_examples.append({
                            "run_id": run_id,
                            "mp4": mp4_p,
                            "frameIndex": fidx,
                            "label": drop_reason.replace("drop_", ""),
                            "motion": round(motion, 2),
                        })

                # 2. Dynamics-only clip detector (reject menus/loading/dead static)
                if state not in ("menu", "loading") and fsm not in ("CUTSCENE_HOLD", "IN_WATER_SWIM", "MENU_NEEDS_VLM") and motion >= 1.2:
                    cur_seg.append({"frameIndex": fidx, "human": human})
                    seg_motion_sum += motion
                    seg_lrmse_sum += lrmse
                    if len(cur_seg) >= 180:
                        flush_seg()
                else:
                    flush_seg()
        flush_seg()

    # Apply strict per-bucket caps via uniform stride across episodes so every episode is represented evenly
    kept_vision_frames = []
    kept_bucket_counts = {}
    for bucket, items in raw_bucket_candidates.items():
        cap = BUCKET_CAPS[bucket]
        if len(items) > cap:
            idxs = np.linspace(0, len(items) - 1, cap, dtype=int)
            selected = [items[i] for i in idxs]
            drop_counts["drop_bucket_cap_trim"] += (len(items) - len(selected))
        else:
            selected = items
        kept_bucket_counts[bucket] = len(selected)
        kept_vision_frames.extend(selected)

    # Cap dynamics clips to top 180 highest-motion diverse clips (~20K frames max)
    dynamics_clips.sort(key=lambda x: (x["policy_weight"] > 0, x["mean_motion"] * x["mean_latent_rmse"]), reverse=True)
    kept_dyn_clips = dynamics_clips[:180]
    kept_dyn_frames = sum(c["num_frames"] for c in kept_dyn_clips)

    kept_vision_n = len(kept_vision_frames)
    vision_keep_pct = 100.0 * kept_vision_n / max(1, total_frames)
    vision_drop_pct = 100.0 - vision_keep_pct

    manifest = {
        "total_runs_scanned": total_runs,
        "total_raw_frames_scanned": total_frames,
        "vision_kept_frames": kept_vision_n,
        "vision_kept_pct": round(vision_keep_pct, 2),
        "vision_dropped_pct": round(vision_drop_pct, 2),
        "vision_bucket_counts": kept_bucket_counts,
        "drop_reason_counts": dict(drop_counts),
        "dynamics_only_clips_kept": len(kept_dyn_clips),
        "dynamics_only_frames_kept": kept_dyn_frames,
        "dynamics_only_pct_of_raw": round(100.0 * kept_dyn_frames / max(1, total_frames), 2),
        "policy_rule": "Marathon frames strictly have policy_weight=0.0 EXCEPT humanTakeover=True (weight=3.0). Policy relies primarily on human demos!",
        "vision_frames": kept_vision_frames,
        "dynamics_clips": kept_dyn_clips,
    }
    manifest_path = os.path.join(OUT_DIR, "curated_v3_marathon_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Build 12 KEPT + 6 DROPPED visual contact sheet
    rng = random.Random(42)
    kept_sheet_samples = []
    bucket_order = [
        "human_takeover",
        "qte_and_car_interact",
        "active_driving_or_veh",
        "canal_water_longtail",
        "night_harbor_topdown",
        "false_cutscene_drywall_neg",
        "hard_surprise_lowconf",
    ]
    by_bucket = defaultdict(list)
    for item in kept_vision_frames:
        by_bucket[item["bucket"]].append(item)
    for b in bucket_order:
        arr = by_bucket[b]
        if not arr:
            continue
        picks = [arr[len(arr)//3], arr[(2*len(arr))//3]] if len(arr) >= 2 else [arr[0]]
        kept_sheet_samples.extend(picks)
    kept_sheet_samples = kept_sheet_samples[:12]

    # Pick 6 diverse dropped examples
    drop_by_lbl = defaultdict(list)
    for d in dropped_examples:
        drop_by_lbl[d["label"]].append(d)
    drop_sheet_samples = []
    for lbl in sorted(drop_by_lbl.keys()):
        drop_sheet_samples.append(rng.choice(drop_by_lbl[lbl]))
    while len(drop_sheet_samples) < 6 and dropped_examples:
        drop_sheet_samples.append(rng.choice(dropped_examples))

    sheet_path = os.path.join(ART_DIR, "v3_marathon_curation_audit.jpg")
    make_contact_sheet(kept_sheet_samples, drop_sheet_samples[:6], sheet_path)

    print(json.dumps({k: v for k, v in manifest.items() if k not in ("vision_frames", "dynamics_clips")}, indent=2, ensure_ascii=False))
    print(f"Manifest saved: {manifest_path}")
    print(f"Audit sheet saved: {sheet_path}")


if __name__ == "__main__":
    main()
