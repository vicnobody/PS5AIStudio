#!/usr/bin/env python3
"""
為 avbiswas/gta-6-driving-84K (v1 2870 幀 @ 10Hz) 建立高品質「開車 3D 公制 Local BEV + 公制深度真值」：
  - BEV 範圍：車頭正前方 y ∈ [0m, 24m]，左右 x ∈ [-10m, +10m]，解析度 48×40 (每格 0.50m)
  - 3 語意通道：
      Ch 0: Road (可行駛柏油路面)
      Ch 1: Vehicle (他車，已嚴格排除自車紅皮卡)
      Ch 2: Static Obstacle (高架橋護欄、建築、路樹、電線桿、或貼臉未檢出之高於路面障礙物)
  - 輸出：
      /tmp/gta6_driving_84k/subset_10hz/bev_gt.npy          [N, 3, 48, 40] float32
      /tmp/gta6_driving_84k/subset_10hz/depth_inv_gt.npy    [N, 48, 64]    float32 (正規化公制逆深度)
      /tmp/gta6_driving_84k/subset_10hz/rgb_small.npy       [N, 3, 48, 64] uint8
      /tmp/gta6_driving_84k/subset_10hz/bev_gt_check.jpg    8 幀實況 vs BEV 對齊抽查圖
"""

import json
import math
import os
import time
import cv2
import numpy as np

CACHE = "/tmp/gta6_driving_84k/subset_10hz"
DW, DH = 160, 90
VFOV_DEG = 52.0
FY = (DH * 0.5) / math.tan(math.radians(VFOV_DEG * 0.5))
FX = FY
CX, CY = DW * 0.5, DH * 0.5

# GTA6 追尾開車相機標準幾何 (車頭前端為 yh = 0m)
PITCH_DEG = 13.5
H_CAM = 2.25
D_BUMPER = 5.4   # 相機到紅皮卡前保險桿距離 (~5.4m)

BEV_H, BEV_W = 48, 40     # y: 0..24m (0.5m/cell), x: -10..+10m (0.5m/cell)
BEV_RES = 0.50


def build_ego_car_mask():
    """紅皮卡自車在 160x90 畫面中的固定追尾區域（梯形遮罩，避免把自車車斗誤判成前方障礙）。"""
    m = np.zeros((DH, DW), dtype=np.uint8)
    pts = np.array([
        [int(DW * 0.40), int(DH * 0.48)],
        [int(DW * 0.60), int(DH * 0.48)],
        [int(DW * 0.67), int(DH * 0.92)],
        [int(DW * 0.33), int(DH * 0.92)],
    ], dtype=np.int32)
    cv2.fillConvexPoly(m, pts, 1)
    return m > 0


def is_ego_yolo_box(b: dict) -> bool:
    cx = b["x"] + 0.5 * b["w"]
    cy = b["y"] + 0.5 * b["h"]
    return (0.36 <= cx <= 0.64) and (0.50 <= cy <= 0.88) and (b["w"] >= 0.14) and (b["h"] >= 0.18)


def calibrate_driving_depth(d_rel: np.ndarray, sem_up: np.ndarray, ego_m: np.ndarray, other_car_m: np.ndarray, prev_ab):
    """
    IPM 地面真值校準 DepthAnythingV2：1 / Z_ground(v; pitch) = a * d_rel + b
    針對開車視角 (road=6, floor=3, sidewalk=11, earth=13, path=52)。
    """
    gm = np.isin(sem_up, [3, 6, 11, 13, 52]) & (~ego_m) & (~other_car_m)
    gm[:int(DH * 0.40), :] = False
    gm = cv2.erode(gm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    vy, vx = np.where(gm)
    if len(vy) < 80:
        return prev_ab, False
    pr = math.radians(PITCH_DEG)
    denom = ((vy - CY) / FY) * math.cos(pr) + math.sin(pr)
    valid = denom > 0.03
    if int(valid.sum()) < 80:
        return prev_ab, False
    zg = H_CAM / denom[valid]
    keep = (zg >= 4.0) & (zg <= 38.0)
    if int(keep.sum()) < 80:
        return prev_ab, False

    inv_z = 1.0 / zg[keep]
    ds = d_rel[vy[valid][keep], vx[valid][keep]].astype(np.float64)
    if (inv_z.max() - inv_z.min()) < 0.04 or (ds.max() - ds.min()) < 1e-4:
        return prev_ab, False

    bins = np.linspace(inv_z.min(), inv_z.max(), 10)
    bids = np.clip(np.digitize(inv_z, bins) - 1, 0, len(bins) - 2)
    cnts = np.bincount(bids, minlength=len(bins) - 1).astype(np.float64)
    wts = 1.0 / np.maximum(cnts[bids], 1.0)

    A = np.column_stack([ds, np.ones_like(ds)])
    wi = wts.copy()
    ab = np.array([0.0, 0.0])
    for _ in range(3):
        Aw = A * wi[:, None]
        ab = np.linalg.solve(A.T @ Aw + 1e-6 * np.eye(2), Aw.T @ inv_z)
        res = np.abs(A @ ab - inv_z)
        wi = wts * np.where(res <= 0.015, 1.0, 0.015 / np.maximum(res, 1e-6))

    a, b = float(ab[0]), float(ab[1])
    if a <= 0.01 or a > 3.0:
        return prev_ab, False
    if prev_ab is not None:
        a = 0.35 * a + 0.65 * prev_ab[0]
        b = 0.35 * b + 0.65 * prev_ab[1]
    return (a, b), True


def render_bev_rgb(bev_3ch: np.ndarray, scale: int = 5) -> np.ndarray:
    """將 (3, 48, 40) 的 BEV 視覺化成直覺彩色圖：白=路、咖啡=他車、紅=靜態障礙、淺灰=未知。"""
    H, W = bev_3ch.shape[1], bev_3ch.shape[2]
    img = np.full((H, W, 3), (222, 226, 232), dtype=np.uint8)
    road = bev_3ch[0] > 0.35
    car = bev_3ch[1] > 0.35
    obs = bev_3ch[2] > 0.35
    img[road] = (248, 250, 252)
    img[obs] = (48, 56, 228)
    img[car] = (46, 92, 156)
    vis = cv2.resize(img, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
    # 畫 2m 格線 (每 4 格) 與自車車頭碰撞框 (x ∈ [-1.1, 1.1], y ∈ [0, 3.0m])
    for gx in range(0, W + 1, 4):
        cv2.line(vis, (gx * scale, 0), (gx * scale, H * scale), (200, 206, 214), 1)
    for gy in range(0, H + 1, 4):
        cv2.line(vis, (0, gy * scale), (W * scale, gy * scale), (200, 206, 214), 1)
    # 車頭碰撞檢核框 (x=-1.2..+1.2m -> col 18..22, y=0..3.5m -> row 41..48)
    cv2.rectangle(vis, (18 * scale, (H - 7) * scale), (22 * scale, H * scale), (40, 200, 80), 2)
    return vis


def main():
    t0 = time.time()
    manifest = json.load(open(os.path.join(CACHE, "manifest.json")))
    yolo_all = json.load(open(os.path.join(CACHE, "yolo.json")))
    N = len(manifest)
    depth_all = np.fromfile(os.path.join(CACHE, "depth_rel_160x90.bin"), dtype=np.float32).reshape(N, DH, DW)
    sem_all = np.fromfile(os.path.join(CACHE, "semseg_64x64.bin"), dtype=np.uint8).reshape(N, 64, 64)

    u_g, v_g = np.meshgrid(np.arange(DW), np.arange(DH))
    xc_g = (u_g - CX) / FX
    yc_g = (v_g - CY) / FY
    pr = math.radians(PITCH_DEG)
    cp, sp = math.cos(pr), math.sin(pr)
    ego_m = build_ego_car_mask()

    bev_gt = np.zeros((N, 3, BEV_H, BEV_W), dtype=np.float32)
    depth_inv_gt = np.zeros((N, 48, 64), dtype=np.float32)
    rgb_small = np.zeros((N, 3, 48, 64), dtype=np.uint8)

    prev_ab = (0.18, 0.01)
    ok_cnt = 0
    kernel3 = np.ones((3, 3), np.uint8)

    for i in range(N):
        im = cv2.imread(manifest[i]["path"])
        if im is None:
            continue
        im_s = cv2.resize(im, (64, 48), interpolation=cv2.INTER_AREA)
        rgb_small[i] = np.transpose(im_s[:, :, ::-1], (2, 0, 1))  # RGB CHW

        sem_up = cv2.resize(sem_all[i], (DW, DH), interpolation=cv2.INTER_NEAREST)
        other_car_m = np.zeros((DH, DW), dtype=bool)
        for b in yolo_all[i]:
            if b["l"] not in ("car", "truck", "bus", "motorcycle") or b["c"] < 0.30:
                continue
            if is_ego_yolo_box(b):
                continue
            x1 = max(0, int(b["x"] * DW))
            y1 = max(0, int(b["y"] * DH))
            x2 = min(DW, int((b["x"] + b["w"]) * DW))
            y2 = min(DH, int((b["y"] + b["h"]) * DH))
            dx_p, dy_p = max(0, (x2 - x1) // 16), max(0, (y2 - y1) // 16)
            other_car_m[y1 + dy_p:max(y1 + dy_p + 1, y2), x1 + dx_p:max(x1 + dx_p + 1, x2 - dx_p)] = True

        ab, ok_ab = calibrate_driving_depth(depth_all[i], sem_up, ego_m, other_car_m, prev_ab)
        if ok_ab:
            prev_ab = ab
            ok_cnt += 1

        inv_z = np.clip(prev_ab[0] * depth_all[i].astype(np.float64) + prev_ab[1], 1.0 / 45.0, 1.0 / 1.5)
        zc = 1.0 / inv_z
        # 儲存正規化公制逆深度 (0..1, 對應 1/Z ∈ [0, 0.35], 即 Z >= 2.8m)
        inv_z_s = cv2.resize(inv_z.astype(np.float32), (64, 48), interpolation=cv2.INTER_AREA)
        depth_inv_gt[i] = np.clip(inv_z_s / 0.35, 0.0, 1.0)

        xh = xc_g * zc
        yh = zc * cp - yc_g * zc * sp - D_BUMPER   # 車頭前緣為 0m!
        zh = H_CAM - zc * (yc_g * cp + sp)

        # 過濾掉自車與天空
        sky_m = (sem_up == 2)
        in_bev = (~ego_m) & (~sky_m) & (yh >= 0.0) & (yh < BEV_H * BEV_RES) & (xh >= -10.0) & (xh < 10.0)

        # 三類 3D 點雲
        road_m = in_bev & (~other_car_m) & (np.abs(zh) <= 0.35) & (np.isin(sem_up, [3, 6, 11, 13, 52]) | (v_g >= int(DH * 0.48)))
        car_m = in_bev & other_car_m & (zh >= 0.18) & (zh <= 3.2)
        obs_m = in_bev & (~other_car_m) & (zh >= 0.42) & (zh <= 4.5) & (v_g >= int(DH * 0.15))

        for ch, mask in ((0, road_m), (1, car_m), (2, obs_m)):
            ys_p, xs_p = np.where(mask)
            if len(ys_p) == 0:
                continue
            gx = np.floor((xh[ys_p, xs_p] + 10.0) / BEV_RES).astype(np.int32)
            gy = (BEV_H - 1) - np.floor(yh[ys_p, xs_p] / BEV_RES).astype(np.int32)
            ok = (gx >= 0) & (gx < BEV_W) & (gy >= 0) & (gy < BEV_H)
            if not ok.any():
                continue
            cnt = np.zeros((BEV_H, BEV_W), dtype=np.int32)
            np.add.at(cnt, (gy[ok], gx[ok]), 1)
            thr = 2 if ch in (1, 2) else 1
            bmask = (cnt >= thr).astype(np.uint8)
            if ch == 1:
                bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, kernel3)
            bev_gt[i, ch] = bmask.astype(np.float32)

        # 確保障礙物/車不與白路重複標記
        occ = (bev_gt[i, 1] > 0.5) | (bev_gt[i, 2] > 0.5)
        bev_gt[i, 0][occ] = 0.0
        # 若同格既有車又有靜態障，以車優先
        bev_gt[i, 2][bev_gt[i, 1] > 0.5] = 0.0

    np.save(os.path.join(CACHE, "bev_gt.npy"), bev_gt)
    np.save(os.path.join(CACHE, "depth_inv_gt.npy"), depth_inv_gt)
    np.save(os.path.join(CACHE, "rgb_small.npy"), rgb_small)
    print(f"Built Driving BEV GT for {N} frames in {time.time() - t0:.1f}s (IPM calib ok: {ok_cnt}/{N} = {100*ok_cnt/N:.1f}%)")

    # 抽 8 張關鍵幀 (包含卡車超車、閃銀車、撞車前 0.5s、追尾前 0.5s、高架橋彎道) 拼成抽查圖！
    by_frame = {m["frame"]: m["idx"] for m in manifest}
    pick_frames = [6000, 10758, 10812, 10839, 14460, 14511, 27201, 27801]
    tiles = []
    for fno in pick_frames:
        # 找最接近的幀
        idx = by_frame.get(fno, min(by_frame.keys(), key=lambda k: abs(k - fno)))
        if idx not in range(N):
            idx = by_frame[idx]
        im = cv2.imread(manifest[idx]["path"])
        im_v = cv2.resize(im, (320, 240), interpolation=cv2.INTER_CUBIC)
        bev_v = render_bev_rgb(bev_gt[idx], scale=5)   # 200x240
        dep_v = cv2.applyColorMap((depth_inv_gt[idx] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        dep_v = cv2.resize(dep_v, (160, 240), interpolation=cv2.INTER_LINEAR)
        pair = np.hstack([im_v, bev_v, dep_v])
        m = manifest[idx]
        cv2.putText(pair, f"{m['seg']} f={m['frame']} st={m['steer']:+.2f} th={m['throttle']:.2f} br={m['brake']:.2f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(pair, f"{m['seg']} f={m['frame']} st={m['steer']:+.2f} th={m['throttle']:.2f} br={m['brake']:.2f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 255, 160), 1, cv2.LINE_AA)
        tiles.append(pair)
    grid_img = np.vstack([np.hstack(tiles[r * 2:(r + 1) * 2]) for r in range(4)])
    out_chk = os.path.join(CACHE, "bev_gt_check.jpg")
    cv2.imwrite(out_chk, grid_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved alignment check -> {out_chk}")


if __name__ == "__main__":
    main()
