#!/usr/bin/env python3
"""
將 avbiswas/gta-6-driving-84K 的兩段 256x144 影片與 actions.csv 打包成
超高速 uint8 memmap 與預計算索引（含自動高層導航口令 cmd 與嚴格 episode 邊界切分）。
"""
import csv
import os
import time
import cv2
import numpy as np

DATA_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/data/gta6_driving_84k"
OUT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/cache"
os.makedirs(OUT_DIR, exist_ok=True)

# 歷史 8 幀偏移 (@30fps, 跨度 0.80s; 再留 4 幀餘裕做 latency jitter -> 共需前 28 幀)
HIST_OFFSETS = np.array([-24, -18, -12, -9, -6, -4, -2, 0], dtype=np.int32)
MAX_HIST_PAD = 28
# 未來 Action Chunk 8 步 (@30fps, 涵蓋 0.00s ~ 0.47s)
FUT_OFFSETS = np.array([0, 2, 4, 6, 8, 10, 12, 14], dtype=np.int32)
MAX_FUT_PAD = 14

SPLIT_MAP = {"train": 0, "val": 1, "test": 2, "gap": 3}


def main():
    t0 = time.time()
    csv_path = os.path.join(DATA_DIR, "actions.csv")
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    print(f"[prepare_cache] Loaded {n} rows from actions.csv")

    steer = np.zeros(n, dtype=np.float32)
    throttle = np.zeros(n, dtype=np.float32)
    brake = np.zeros(n, dtype=np.float32)
    cam_x = np.zeros(n, dtype=np.float32)
    cam_y = np.zeros(n, dtype=np.float32)
    episode_id = np.zeros(n, dtype=np.int32)
    split_id = np.zeros(n, dtype=np.int8)
    usable = np.zeros(n, dtype=np.bool_)
    source_id = np.zeros(n, dtype=np.int8)
    frame_in_src = np.zeros(n, dtype=np.int32)

    for i, r in enumerate(rows):
        steer[i] = float(r["steer"])
        throttle[i] = float(r["throttle"])
        brake[i] = float(r["brake"])
        cam_x[i] = float(r["camera_x"])
        cam_y[i] = float(r["camera_y"])
        episode_id[i] = int(r["episode_id"])
        split_id[i] = SPLIT_MAP.get(r["split"], 3)
        usable[i] = (
            r["usable"] == "True"
            and r["pause_menu"] != "True"
            and r["crash_cam"] != "True"
            and r["ls_valid"] == "True"
        )
        source_id[i] = 0 if r["source"] == "v1" else 1
        frame_in_src[i] = int(r["frame_in_source"])

    # 計算每幀的自動高層導航口令 cmd (0=LEFT, 1=STRAIGHT, 2=RIGHT)
    # 嚴格只看同一個 episode 內未來 0.13s ~ 1.67s (4..50 幀) 的平滑轉向傾向
    cmd = np.ones(n, dtype=np.int8)  # 預設 STRAIGHT=1
    fut_steer_mean = np.zeros(n, dtype=np.float32)
    for i in range(n):
        ep = episode_id[i]
        hi = min(n, i + 50)
        lo = min(hi, i + 4)
        if lo >= hi:
            continue
        seg_ep = episode_id[lo:hi]
        same = seg_ep == ep
        if not np.any(same):
            continue
        seg_s = steer[lo:hi][same]
        # 加上時間衰減權重（近期轉彎權重略高）
        w = np.linspace(1.3, 0.7, len(seg_s), dtype=np.float32)
        m = float(np.sum(seg_s * w) / np.sum(w))
        fut_steer_mean[i] = m
        if m < -0.14:
            cmd[i] = 0  # LEFT
        elif m > 0.14:
            cmd[i] = 2  # RIGHT
        else:
            cmd[i] = 1  # STRAIGHT

    # 計算每個 split 合法的中心索引 t
    valid_indices = {0: [], 1: [], 2: []}
    for i in range(MAX_HIST_PAD, n - MAX_FUT_PAD):
        sp = int(split_id[i])
        if sp not in valid_indices:
            continue
        ep = episode_id[i]
        lo = i - MAX_HIST_PAD
        hi = i + MAX_FUT_PAD + 1
        if np.all(usable[lo:hi]) and np.all(episode_id[lo:hi] == ep) and np.all(split_id[lo:hi] == sp):
            valid_indices[sp].append(i)

    train_idx = np.array(valid_indices[0], dtype=np.int32)
    val_idx = np.array(valid_indices[1], dtype=np.int32)
    test_idx = np.array(valid_indices[2], dtype=np.int32)

    print(f"  Valid samples -> train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        c = cmd[idx]
        l_p = 100.0 * np.mean(c == 0)
        s_p = 100.0 * np.mean(c == 1)
        r_p = 100.0 * np.mean(c == 2)
        b_p = 100.0 * np.mean(brake[idx] > 0.15)
        print(f"  [{name:5s}] cmd L/S/R = {l_p:.1f}% / {s_p:.1f}% / {r_p:.1f}% | brake>0.15: {b_p:.1f}%")

    np.savez(
        os.path.join(OUT_DIR, "labels_and_splits.npz"),
        steer=steer,
        throttle=throttle,
        brake=brake,
        cam_x=cam_x,
        cam_y=cam_y,
        episode_id=episode_id,
        split_id=split_id,
        usable=usable,
        source_id=source_id,
        frame_in_src=frame_in_src,
        cmd=cmd,
        fut_steer_mean=fut_steer_mean,
        hist_offsets=HIST_OFFSETS,
        fut_offsets=FUT_OFFSETS,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    # 解碼兩支影片到單一 uint8 memmap (N, 144, 256, 3) RGB
    mm_path = os.path.join(OUT_DIR, "frames_144x256_rgb.dat")
    expected_bytes = n * 144 * 256 * 3
    if os.path.exists(mm_path) and os.path.getsize(mm_path) == expected_bytes:
        print(f"[prepare_cache] Reusing existing memmap: {mm_path}")
        return

    mm = np.memmap(mm_path, dtype=np.uint8, mode="w+", shape=(n, 144, 256, 3))
    offset = 0
    for src_name in ["v1", "v2"]:
        vpath = os.path.join(DATA_DIR, f"video_256x144_{src_name}.mp4")
        cap = cv2.VideoCapture(vpath)
        count = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            mm[offset + count] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            count += 1
            if count % 10000 == 0:
                print(f"  Decoded {src_name}: {count} frames ({time.time()-t0:.1f}s)")
        cap.release()
        print(f"  Finished {src_name}: {count} frames -> global [{offset}, {offset+count})")
        offset += count

    assert offset == n, f"Frame mismatch: decoded {offset} != csv {n}"
    mm.flush()
    print(f"[prepare_cache] Done! {mm_path} ({expected_bytes/1e9:.2f} GB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
