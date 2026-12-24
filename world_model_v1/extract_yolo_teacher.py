#!/usr/bin/env python3
"""
Teacher 3: 使用本機 yolo11n.pt 在 M4 MPS 上以 batch=64 高速提取全部影格的精準物件偵測框，
轉成：
  1) teacher_det_grid.f16 (N, 5, 9, 16) float16:
     ch0: vehicle center heatmap (COCO car=2, motorcycle=3, bus=5, truck=7)
     ch1: person  center heatmap (COCO person=0)
     ch2: prop    center heatmap (COCO traffic_light=9, fire_hydrant=10, stop_sign=11, bench=13, bicycle=1)
     ch3: box_w_norm (0..1 at center)
     ch4: box_h_norm (0..1 at center)
  2) teacher_yolo_test_boxes.json: 儲存 Test 集所有精準 YOLO 框供計算嚴格 Object Detection F1 / AP@0.5！
"""
import json
import os
import time
import numpy as np
import torch
from ultralytics import YOLO

CACHE_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/cache"
YOLO_PT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/yolo11n.pt"

VEH_CLS = {2, 3, 5, 7}
PED_CLS = {0}
PROP_CLS = {1, 9, 10, 11, 13}


def draw_gaussian(hm: np.ndarray, cx: float, cy: float, score: float, sigma: float = 0.85):
    H, W = hm.shape
    yy, xx = np.ogrid[:H, :W]
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)) * score
    np.maximum(hm, g, out=hm)


def main():
    t0 = time.time()
    meta = dict(np.load(os.path.join(CACHE_DIR, "meta.npz")))
    n = int(meta["n_frames"])
    split_id = meta["split_id"]
    mm = np.memmap(os.path.join(CACHE_DIR, "frames_144x256_rgb.dat"), dtype=np.uint8, mode="r", shape=(n, 144, 256, 3))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(YOLO_PT)
    print(f"[extract_yolo_teacher] Loaded yolo11n.pt on {device}, processing {n} frames...", flush=True)

    grid = np.zeros((n, 5, 9, 16), dtype=np.float16)
    test_boxes = {}

    bs = 64
    total_veh, total_ped, total_prop = 0, 0, 0
    for s in range(0, n, bs):
        e = min(n, s + bs)
        # Ultralytics 接受 BGR list of numpy arrays
        imgs_bgr = [mm[i][:, :, ::-1].copy() for i in range(s, e)]
        preds = model.predict(imgs_bgr, imgsz=256, conf=0.22, iou=0.50, device=device, verbose=False)

        for bi, res in enumerate(preds):
            gi = s + bi
            hm = np.zeros((5, 9, 16), dtype=np.float32)
            boxes_rec = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxyn = res.boxes.xyxyn.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), cls_id, cf in zip(xyxyn, clss, confs):
                    if cls_id in VEH_CLS:
                        ch = 0; total_veh += 1
                    elif cls_id in PED_CLS:
                        ch = 1; total_ped += 1
                    elif cls_id in PROP_CLS:
                        ch = 2; total_prop += 1
                    else:
                        continue
                    cx_n = 0.5 * (x1 + x2)
                    cy_n = 0.5 * (y1 + y2)
                    bw = float(np.clip(x2 - x1, 0.02, 1.0))
                    bh = float(np.clip(y2 - y1, 0.02, 1.0))
                    gx = float(np.clip(cx_n * 16.0 - 0.5, 0.0, 15.0))
                    gy = float(np.clip(cy_n * 9.0 - 0.5, 0.0, 8.0))
                    draw_gaussian(hm[ch], gx, gy, float(cf), sigma=0.75)
                    ix, iy = int(round(gx)), int(round(gy))
                    if cf >= hm[ch, iy, ix] * 0.8:
                        hm[3, iy, ix] = max(hm[3, iy, ix], bw)
                        hm[4, iy, ix] = max(hm[4, iy, ix], bh)
                    if int(split_id[gi]) == 2:
                        boxes_rec.append([int(ch), round(float(x1), 4), round(float(y1), 4), round(float(x2), 4), round(float(y2), 4), round(float(cf), 3)])
            grid[gi] = hm.astype(np.float16)
            if int(split_id[gi]) == 2:
                test_boxes[str(gi)] = boxes_rec

        if (e % 3200 == 0) or (e == n):
            el = time.time() - t0
            print(f"  [{e:5d}/{n:5d}] {e/max(0.1,el):.1f} img/s | veh={total_veh} ped={total_ped} prop={total_prop} ({el:.1f}s)", flush=True)

    np.save(os.path.join(CACHE_DIR, "teacher_det_grid.npy"), grid)
    with open(os.path.join(CACHE_DIR, "teacher_yolo_test_boxes.json"), "w") as f:
        json.dump(test_boxes, f)
    print(f"[extract_yolo_teacher] DONE in {time.time()-t0:.1f}s! Saved teacher_det_grid.npy {grid.shape}", flush=True)


if __name__ == "__main__":
    main()
