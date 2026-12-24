#!/usr/bin/env python3
"""
V3 Stage 0 Local Packager (`pack_v3_new_demos.py`):
Sequentially decodes all 12 audited 2026-12-23 clean human recordings (zero random-seek FFmpeg bugs!),
applies all 4 audited slice rules, maps 19-dim actions -> exact V2/V3 16-dim `act16`, computes:
  - DAgger shadow-divergence AWR weights (using `aiPredictedAction` already recorded in `actions.jsonl`!)
  - Post-entry 12s `triangle` anti-bailout supervision masks
  - `com_pos_1..4` explicit camera-pitch / `RY` recovery boosts
  - Water/Boat & Menu isolation masks
  - Strict episode-level Train (0) / Val (1) / Test (2) split with 0 leakage!
Outputs compact `v3_new_demos_frames.mp4` (~100-150 MB crisp H.264 @ 288x512) + `v3_new_demos_meta.npz`
for rapid upload to `gs://gta-agent-train-2026-bucket/v3_run1/`.
"""
import glob
import json
import os
import cv2
import numpy as np

DATASETS_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets"
OUT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_pipeline/v3_new_pack"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_H, IMG_W = 288, 512

# Audited clip rules: (substring, start_frac, end_frac, stride, role_tag, base_policy_w, split_override)
# Note: `203627` is split into TWO clean pieces (0%..50% ground driving + 93%..100% respawn), cutting out 50%..93% airplane flight!
CLIP_SPECS = [
    ("20261223_200222_", 0.00, 1.00, 2, "ground_night_theft", 2.2, 0),
    ("20261223_200840_", 0.00, 0.80, 2, "ground_night_evade", 2.0, 0),
    ("20261223_200840_", 0.84, 1.00, 2, "ground_night_evade", 2.0, 1),   # Val night driving (4% embargo!)
    ("20261223_201353_", 0.00, 0.56, 2, "ground_to_water",    1.8, 0),
    ("20261223_201353_", 0.58, 0.90, 2, "water_boat",         0.3, 0),   # Water/boat: full Vision+Dyn, low ground-car policy!
    ("20261223_201353_", 0.92, 1.00, 2, "water_boat",         0.3, 1),   # Val water/underwater
    ("20261223_201432_com_pos_1", 0.02, 1.00, 1, "cam_pose_ry", 3.5, 0), # Full 50 FPS + skip first 10f
    ("20261223_201452_com_pos_2", 0.04, 1.00, 1, "cam_pose_ry", 3.5, 1), # Held-out VAL cam_pose top-down -> flat!
    ("20261223_201505_com_pos_3", 0.07, 1.00, 1, "cam_pose_only", 0.0, 0), # Vision cam_pose only (RY=0)
    ("20261223_201529_com_pos_4", 0.03, 1.00, 1, "cam_pose_ry", 3.5, 0), # Sky-up -> flat RY recovery!
    ("20261223_201823_", 0.00, 1.00, 2, "ground_dusk_theft",  2.2, 1),   # Held-out VAL dusk theft + driving + sell menu!
    ("20261223_202622_", 0.00, 0.80, 2, "ground_day_highway", 2.2, 0),
    ("20261223_202622_", 0.84, 1.00, 2, "ground_day_highway", 2.2, 2),   # Held-out TEST daytime highway!
    ("20261223_203627_", 0.00, 0.50, 2, "ground_day_airport", 2.0, 0),   # STRICTLY cuts out 50%..93% airplane flight!
    ("20261223_203627_", 0.93, 1.00, 2, "ground_respawn",     1.0, 0),
    ("20261223_203715_", 0.00, 1.00, 1, "water_swim_shore",   1.5, 0),   # Full 50 FPS daytime swim + climb shore!
    ("20261223_204033_", 0.00, 0.78, 2, "ground_crash_recov", 2.8, 0),   # High AWR weight for crash recovery!
    ("20261223_204033_", 0.82, 1.00, 2, "ground_crash_recov", 2.8, 1),   # Held-out VAL crash recovery!
]


def action19_to_act16(a):
    """Exact match to V2/V3 `act16`: [lx,ly,rx,ry,r2,l2, cross,circle,square,triangle, r1,l1, up,down,left,right]."""
    arr = list(a) + [0.0] * max(0, 19 - len(a))
    lx = float(np.clip(arr[0], -1.0, 1.0))
    ly = float(np.clip(arr[1], -1.0, 1.0))
    rx = float(np.clip(arr[2], -1.0, 1.0))
    ry = float(np.clip(arr[3], -1.0, 1.0))
    r2 = float(np.clip(arr[4], 0.0, 1.0))
    l2 = float(np.clip(arr[5], 0.0, 1.0))
    cross = 1.0 if arr[6] > 0.5 else 0.0
    circle = 1.0 if arr[7] > 0.5 else 0.0
    square = 1.0 if arr[8] > 0.5 else 0.0
    triangle = 1.0 if arr[9] > 0.5 else 0.0
    l1 = 1.0 if arr[10] > 0.5 else 0.0
    r1 = 1.0 if arr[11] > 0.5 else 0.0
    up = 1.0 if arr[14] > 0.5 else 0.0
    dn = 1.0 if arr[15] > 0.5 else 0.0
    lt = 1.0 if arr[16] > 0.5 else 0.0
    rt = 1.0 if arr[17] > 0.5 else 0.0
    return np.array([lx, ly, rx, ry, r2, l2, cross, circle, square, triangle, r1, l1, up, dn, lt, rt], dtype=np.float32)


def detect_menu_or_map(bgr):
    """Lightweight visual heuristic to flag full-screen pause map / dark menu overlays (zero HUD needed)."""
    h, w = bgr.shape[:2]
    # Full-screen GTA map has strong cool blue-gray tint across upper-right & lacks normal outdoor brightness spread
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Pause map blue-purple hue band (H in [100, 138], S in [45, 210]) covering >35% of screen
    map_mask = (hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 138) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35) & (hsv[:, :, 2] <= 200)
    map_frac = float(map_mask.mean())
    # Check lower-left minimap absence (normally minimap box has crisp border/icons; pause menu obscures it with dark panel)
    ll = bgr[int(h * 0.78):int(h * 0.96), int(w * 0.01):int(w * 0.21)]
    ll_std = float(ll.std())
    is_map = (map_frac > 0.42)
    is_menu = (ll_std < 14.0 and float(bgr.mean()) < 42.0)
    return is_map, is_menu


def main():
    all_dirs = sorted([p for p in glob.glob(os.path.join(DATASETS_DIR, "20261223_*")) if os.path.isdir(p)])
    print(f"[PackV3] Found {len(all_dirs)} new recordings in {DATASETS_DIR}")

    out_mp4 = os.path.join(OUT_DIR, "v3_new_demos_288x512.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(out_mp4, fourcc, 25.0, (IMG_W, IMG_H))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_mp4, fourcc, 25.0, (IMG_W, IMG_H))

    ep_ids, split_ids, ts_secs = [], [], []
    act16_list, policy_w_list, shadow_div_list = [], [], []
    role_ids, tri_suppress_list, is_map_list, is_menu_list = [], [], [], []
    is_water_hint_list, is_cam_pose_list, in_veh_hint_list = [], [], []

    ROLE_NAMES = sorted(list({s[4] for s in CLIP_SPECS}))
    role_to_id = {r: i for i, r in enumerate(ROLE_NAMES)}

    next_ep_id = 5000  # strictly disjoint from old 97K ep_ids!
    per_spec_summary = []

    for sub, s_frac, e_frac, stride, role, base_pw, sp_id in CLIP_SPECS:
        matches = [d for d in all_dirs if sub in os.path.basename(d)]
        if not matches:
            print(f"[WARN] Missing clip for spec: {sub}")
            continue
        clip_dir = matches[0]
        clip_name = os.path.basename(clip_dir)
        act_path = os.path.join(clip_dir, "actions.jsonl")
        mp4_path = os.path.join(clip_dir, "frames.mp4")

        with open(act_path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        n_total = len(rows)
        i_start = int(n_total * s_frac)
        i_end = int(n_total * e_frac)

        # Sequential decode ONLY (zero FFmpeg random-seek artifacts!)
        cap = cv2.VideoCapture(mp4_path)
        kept = 0
        last_tri_ts = -999.0
        r2_sustained = 0
        t_local = 0.0
        dt_step = 0.02 * stride
        # RT-02 fix: derive real wall-clock timestamps from `monotonicNs` when present!
        start_ns = rows[min(i_start, n_total - 1)].get("monotonicNs", None)
        use_mono_ns = (start_ns is not None and int(start_ns) > 0)
        start_ns_i = int(start_ns) if use_mono_ns else 0
        prev_t_local = -1.0

        for fi in range(i_end):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if fi < i_start:
                continue
            if (fi - i_start) % stride != 0:
                continue

            row = rows[min(fi, n_total - 1)]
            if use_mono_ns and row.get("monotonicNs", None) is not None and int(row["monotonicNs"]) > 0:
                t_local = (int(row["monotonicNs"]) - start_ns_i) * 1e-9
                if prev_t_local >= 0.0 and t_local <= prev_t_local:
                    t_local = prev_t_local + 0.005
            prev_t_local = t_local
            a16 = action19_to_act16(row.get("action", []))
            ai16 = action19_to_act16(row.get("aiPredictedAction", []))
            # DAgger shadow divergence: L1 diff on 6 continuous axes between human and V2.2 shadow prediction
            sdiv = float(np.abs(a16[:6] - ai16[:6]).mean())
            is_map, is_menu = detect_menu_or_map(bgr)

            # Track vehicle state & post-entry 12s triangle anti-bailout window
            if a16[9] > 0.5:  # triangle pressed
                last_tri_ts = t_local
            if a16[4] > 0.25 or a16[5] > 0.25:  # R2/L2 driving
                r2_sustained = min(50, r2_sustained + 1)
            else:
                r2_sustained = max(0, r2_sustained - 1)
            in_veh_hint = 1 if (r2_sustained >= 4 and role not in ("cam_pose_ry", "cam_pose_only", "water_swim_shore")) else 0
            # Suppress accidental triangle bailout when driving OR within 12s of pressing triangle to enter!
            tri_sup = 1 if (in_veh_hint == 1 and (t_local - last_tri_ts) <= 12.0 and a16[9] < 0.5) else 0

            # Compute AWR / DAgger policy weight
            pw = base_pw
            if is_map or is_menu:
                pw = 0.0  # NEVER train driving policy on pause/map menus!
            elif role == "cam_pose_ry":
                # Extra boost specifically when human is actively pushing RY to level camera!
                pw = 4.5 if abs(a16[3]) > 0.15 else 1.5
            elif pw > 0.0:
                # DAgger boost where human sharply diverged from V2.2 shadow prediction!
                if sdiv > 0.25:
                    pw = min(4.0, pw * 1.45)

            rgb_small = cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            writer.write(rgb_small)

            ep_ids.append(next_ep_id)
            split_ids.append(sp_id)
            ts_secs.append(t_local)
            act16_list.append(a16)
            policy_w_list.append(pw)
            shadow_div_list.append(sdiv)
            role_ids.append(role_to_id[role])
            tri_suppress_list.append(tri_sup)
            is_map_list.append(1 if is_map else 0)
            is_menu_list.append(1 if is_menu else 0)
            is_water_hint_list.append(1 if role in ("water_boat", "water_swim_shore") else 0)
            is_cam_pose_list.append(1 if role in ("cam_pose_ry", "cam_pose_only") else 0)
            in_veh_hint_list.append(in_veh_hint)

            if not use_mono_ns:
                t_local += dt_step
            kept += 1

        cap.release()
        per_spec_summary.append({
            "ep_id": next_ep_id, "clip": clip_name, "range": f"{int(s_frac*100)}-{int(e_frac*100)}%",
            "stride": stride, "role": role, "split": sp_id, "kept_frames": kept,
        })
        print(f"  ep={next_ep_id} | {clip_name[:32]:32s} [{int(s_frac*100):2d}-{int(e_frac*100):3d}%] s={stride} sp={sp_id} role={role:18s} -> {kept:5d} frames")
        next_ep_id += 1

    writer.release()

    N = len(ep_ids)
    meta_path = os.path.join(OUT_DIR, "v3_new_demos_meta.npz")
    np.savez_compressed(
        meta_path,
        total_n=N,
        ep_id=np.array(ep_ids, dtype=np.int32),
        split_id=np.array(split_ids, dtype=np.uint8),
        ts_sec=np.array(ts_secs, dtype=np.float32),
        act16=np.stack(act16_list, axis=0).astype(np.float32),
        policy_weight=np.array(policy_w_list, dtype=np.float32),
        shadow_div=np.array(shadow_div_list, dtype=np.float32),
        role_id=np.array(role_ids, dtype=np.uint8),
        role_names=np.array(ROLE_NAMES),
        tri_suppress=np.array(tri_suppress_list, dtype=np.uint8),
        is_map=np.array(is_map_list, dtype=np.uint8),
        is_menu=np.array(is_menu_list, dtype=np.uint8),
        is_water_hint=np.array(is_water_hint_list, dtype=np.uint8),
        is_cam_pose_clip=np.array(is_cam_pose_list, dtype=np.uint8),
        in_veh_hint=np.array(in_veh_hint_list, dtype=np.uint8),
    )

    sp_arr = np.array(split_ids)
    summary = {
        "total_new_frames": N,
        "train_frames": int((sp_arr == 0).sum()),
        "val_frames": int((sp_arr == 1).sum()),
        "test_frames": int((sp_arr == 2).sum()),
        "map_frames_detected": int(sum(is_map_list)),
        "menu_frames_detected": int(sum(is_menu_list)),
        "water_hint_frames": int(sum(is_water_hint_list)),
        "cam_pose_clip_frames": int(sum(is_cam_pose_list)),
        "tri_suppress_frames": int(sum(tri_suppress_list)),
        "mp4_size_mb": round(os.path.getsize(out_mp4) / 1048576.0, 2),
        "meta_size_mb": round(os.path.getsize(meta_path) / 1048576.0, 2),
        "specs": per_spec_summary,
    }
    with open(os.path.join(OUT_DIR, "pack_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "specs"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
