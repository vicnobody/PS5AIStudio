#!/usr/bin/env python3
"""
Phase 1 多場景無洩漏資料集建置器：
合併：
1) avbiswas/gta-6-driving-84K (依原始 train/val/test 嚴格切分，每 6 幀抽 1 張去重複)
2) 本機 6 段 PS5 實機多場景錄影 (開車偷車 / 開車示範x2 / 戰鬥應對 / 停車場1944 / 步行探索)
   每段影片嚴格按時間順序切 74% train / 2s gap / 13% val / 2s gap / 13% test，杜絕相鄰幀洩漏！
輸出：
  - cache/frames_144x256_rgb.dat (uint8 memmap, N x 144 x 256 x 3)
  - cache/meta.npz (split_id: 0=train/1=val/2=test, domain_id: 0=driving84k/1=ps5_multi, source_names, ...)
"""
import glob
import json
import os
import time
import cv2
import numpy as np

OUT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/cache"
os.makedirs(OUT_DIR, exist_ok=True)

E2E_CACHE = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/cache"
PS5_DATASETS_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets"


def main():
    t0 = time.time()
    # 1. 讀取 84K 快取索引 (每 6 幀抽 1 張 -> ~5 FPS，去重複且嚴格遵守原 split)
    lbl84 = dict(np.load(os.path.join(E2E_CACHE, "labels_and_splits.npz")))
    n84 = len(lbl84["steer"])
    mm84 = np.memmap(os.path.join(E2E_CACHE, "frames_144x256_rgb.dat"), dtype=np.uint8, mode="r", shape=(n84, 144, 256, 3))

    picks_84 = []
    for sp_id, key in [(0, "train_idx"), (1, "val_idx"), (2, "test_idx")]:
        idxs = lbl84[key][::6]
        for idx in idxs:
            picks_84.append((int(idx), sp_id, 0, "gta6_84k"))

    # 2. 掃描本地 6 段 PS5 實機多場景影片（嚴格時間切分 + 2s gap）
    ps5_records = []  # (video_path, frame_idx, split_id, domain_id, src_name)
    for d in sorted(glob.glob(os.path.join(PS5_DATASETS_DIR, "2026*"))):
        mp4 = os.path.join(d, "frames.mp4")
        if not os.path.exists(mp4):
            continue
        name = os.path.basename(d)
        cap = cv2.VideoCapture(mp4)
        n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = max(10.0, float(cap.get(cv2.CAP_PROP_FPS)))
        cap.release()
        if n_f < 100:
            continue
        gap = int(fps * 2.0)  # 嚴格 2 秒防洩漏間隔
        tr_end = int(n_f * 0.72)
        va_start = tr_end + gap
        va_end = int(n_f * 0.85)
        te_start = va_end + gap
        stride = 5  # 50fps / 5 = 10fps (停車場/步行/偷車極珍貴，採 10fps)
        for fi in range(0, tr_end, stride):
            ps5_records.append((mp4, fi, 0, 1, name))
        for fi in range(va_start, va_end, stride):
            ps5_records.append((mp4, fi, 1, 1, name))
        for fi in range(te_start, n_f, stride):
            ps5_records.append((mp4, fi, 2, 1, name))

    total_n = len(picks_84) + len(ps5_records)
    print(f"[build_dataset] Total curated multi-scene frames: {total_n} (84K: {len(picks_84)}, PS5 multi-scene: {len(ps5_records)})")

    mm_out_path = os.path.join(OUT_DIR, "frames_144x256_rgb.dat")
    mm_out = np.memmap(mm_out_path, dtype=np.uint8, mode="w+", shape=(total_n, 144, 256, 3))

    split_id = np.zeros(total_n, dtype=np.int8)
    domain_id = np.zeros(total_n, dtype=np.int8)
    source_id = np.zeros(total_n, dtype=np.int16)
    src_names = ["gta6_84k"]
    src_map = {"gta6_84k": 0}

    cursor = 0
    # 寫入 84K
    for idx84, sp, dom, sname in picks_84:
        mm_out[cursor] = mm84[idx84]
        split_id[cursor] = sp
        domain_id[cursor] = dom
        source_id[cursor] = 0
        cursor += 1
    print(f"  Copied {len(picks_84)} frames from gta6_84k ({time.time()-t0:.1f}s)")

    # 依影片批次順序讀取本地 PS5 影片（避免頻繁 seek 拖慢速度）
    by_video = {}
    for rec in ps5_records:
        by_video.setdefault(rec[0], []).append(rec)

    for mp4, recs in by_video.items():
        sname = recs[0][4]
        if sname not in src_map:
            src_map[sname] = len(src_names)
            src_names.append(sname)
        sid = src_map[sname]
        want = {r[1]: (r[2], r[3]) for r in recs}
        cap = cv2.VideoCapture(mp4)
        fi = 0
        got = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if fi in want:
                sp, dom = want[fi]
                rgb = cv2.cvtColor(cv2.resize(bgr, (256, 144), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                mm_out[cursor] = rgb
                split_id[cursor] = sp
                domain_id[cursor] = dom
                source_id[cursor] = sid
                cursor += 1
                got += 1
            fi += 1
        cap.release()
        print(f"  Extracted {got:4d} frames from {sname} ({time.time()-t0:.1f}s)")

    # 若最後有極少數影片提早 EOF，裁成實際筆數
    if cursor != total_n:
        print(f"  [Note] Actual frames written: {cursor} (planned {total_n})")
    mm_out.flush()

    split_id = split_id[:cursor]
    domain_id = domain_id[:cursor]
    source_id = source_id[:cursor]

    train_idx = np.where(split_id == 0)[0].astype(np.int32)
    val_idx = np.where(split_id == 1)[0].astype(np.int32)
    test_idx = np.where(split_id == 2)[0].astype(np.int32)

    np.savez(
        os.path.join(OUT_DIR, "meta.npz"),
        n_frames=np.int32(cursor),
        split_id=split_id,
        domain_id=domain_id,
        source_id=source_id,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    info = {
        "n_frames": int(cursor),
        "shape": [int(cursor), 144, 256, 3],
        "source_names": src_names,
        "counts": {
            "train_total": int(len(train_idx)),
            "val_total": int(len(val_idx)),
            "test_total": int(len(test_idx)),
            "train_84k": int(np.sum((split_id == 0) & (domain_id == 0))),
            "train_ps5": int(np.sum((split_id == 0) & (domain_id == 1))),
            "val_84k": int(np.sum((split_id == 1) & (domain_id == 0))),
            "val_ps5": int(np.sum((split_id == 1) & (domain_id == 1))),
            "test_84k": int(np.sum((split_id == 2) & (domain_id == 0))),
            "test_ps5": int(np.sum((split_id == 2) & (domain_id == 1))),
        },
    }
    with open(os.path.join(OUT_DIR, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print("[build_dataset] Summary:", json.dumps(info["counts"], indent=2))
    print(f"[build_dataset] Done in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
