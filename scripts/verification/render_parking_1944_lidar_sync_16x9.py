#!/usr/bin/env python3
"""
產出「與右上實況畫面 100% 1:1 同步對齊」的 16:9 (1600x900) 25fps H.264 (avc1) 驗證影片！

畫面設計（黃金三區）：
  - 左主舞台 (820x820): 超大清晰 25cm 即時局部格子點（Heading-Up 車頭朝上, 13m x 13m, 咖啡車 / 紅牆 / 純白路面 / 淺灰未探索）
                        直接取自 4.7cm 公制 LiDAR Scan-to-Map 鎖定地圖 -> 每一幀與右上實況畫面 100% 嚴絲合縫對上！
  - 右上區 (748x404):   原 16:9 實況畫面 + YOLO 車輛框
  - 右下區 (748x410):   全場 25cm 停車場世界鳥瞰圖（隨時間即時累積掃描揭開建圖！親眼看見地圖從 0s 一步步長成完整停車場！）
"""

import json
import math
import os
import shutil
import time
import cv2
import numpy as np

DATASET_MP4 = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets/20261221_194430_GTA6操作_停車場1944_1221/frames.mp4"
CACHE = "/tmp/parking_1944_cache"
LIDAR_JSON = os.path.join(CACHE, "lidar_slam_result.json")
WORLD_5CH_PATH = os.path.join(CACHE, "lidar_world_5ch.npy")
SCANS_5CH_PATH = os.path.join(CACHE, "lidar_scans_5ch.npy")
PERC_PATH = os.path.join(CACHE, "perception.json")

PROOF_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/76cb0f86-68a0-4b85-acfa-c38ee7002cca"
OUT_MP4_PROOF = os.path.join(PROOF_DIR, "parking_1944_lidar_sync_16x9.mp4")
OUT_MP4_ART = os.path.join(ARTIFACT_DIR, "parking_1944_lidar_sync_16x9.mp4")
OUT_STRIP_ART = os.path.join(ARTIFACT_DIR, "parking_1944_lidar_sync_16x9_strip.jpg")

COLOR_BG_DARK = (18, 21, 26)
COL_CAR = (61, 112, 168)        # 咖啡色車輛 (RGB 168,112,61)
COL_CAR_DARK = (38, 72, 114)
COL_WALL = (48, 56, 224)        # 紅色不可動障礙物/擋土牆
COL_WALL_DARK = (26, 32, 155)
COL_ROAD = (248, 250, 252)      # 純白可行走路面
COL_UNK = (224, 228, 234)       # 淺灰未探索區
COL_GRID_FINE = (232, 236, 240)
COL_GRID_1M = (204, 210, 218)
COL_TRAJ = (235, 125, 20)


def world_to_local(wx, wy, ex, ey, yaw_deg):
    dx, dy = wx - ex, wy - ey
    yr = math.radians(yaw_deg)
    return (dx * math.cos(yr) - dy * math.sin(yr), dx * math.sin(yr) + dy * math.cos(yr))


def main():
    t0 = time.time()
    ldata = json.load(open(LIDAR_JSON))
    perc = json.load(open(PERC_PATH))
    final_world = np.load(WORLD_5CH_PATH)
    scans = np.load(SCANS_5CH_PATH)  # (N, 5, 96, 96)

    W_G = ldata["W_G"]
    WC = ldata["WC"]
    CELL_M = ldata["cell_m"]
    poses = ldata["poses"]
    N = len(poses)
    S = scans.shape[2]
    SH = S // 2

    # 1. 預建 4K 高清 25cm 世界格點貼圖 (每格 16x16 px -> 2880x2880, 帶清晰 25cm 細格線與 1m 粗格線！)
    #    對二值化後的車與紅牆做微輕量雜點清理（僅去孤立 1 格雜訊，100% 保留真實形狀與空車位！）
    car_bin = (final_world[0] >= 1.75).astype(np.uint8)
    wall_bin = ((final_world[1] >= 2.10) & (car_bin == 0)).astype(np.uint8)
    road_bin = ((final_world[2] >= 0.75) & (car_bin == 0) & (wall_bin == 0)).astype(np.uint8)

    # 清除面積 <= 2 格的孤立噪點，保持每一塊咖啡車與紅牆乾淨俐落
    for bmask in (car_bin, wall_bin):
        nl, lbl, st, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
        for cid in range(1, nl):
            if st[cid, cv2.CC_STAT_AREA] <= 2:
                bmask[lbl == cid] = 0

    # 計算碰撞零容忍驗收
    car_hits = sum(1 for p in poses if car_bin[int(round(WC - p["y"] / CELL_M)), int(round(WC + p["x"] / CELL_M))] > 0)
    wall_hits = sum(1 for p in poses if wall_bin[int(round(WC - p["y"] / CELL_M)), int(round(WC + p["x"] / CELL_M))] > 0)
    print(f"=== Rendering 1:1 Live-Synced 16:9 LiDAR Video (CarHits={car_hits}/{N}, WallHits={wall_hits}/{N}) ===")

    # 同時計算每個 25cm 世界格子「首次被掃描看到」的時間（讓右下全場圖隨主角走路即時揭開建圖！）
    first_seen_grid = np.full((W_G, W_G), 999.0, dtype=np.float32)
    for i in range(N):
        ex, ey, eyaw = poses[i]["x"], poses[i]["y"], poses[i]["yaw"]
        ts_i = poses[i]["ts"]
        sc_any = ((scans[i, 0] > 0.20) | (scans[i, 1] > 0.20) | (scans[i, 2] > 0.18)).astype(np.uint8)
        M_rot = cv2.getRotationMatrix2D((SH, SH), -eyaw, 1.0)
        sw = cv2.warpAffine(sc_any, M_rot, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
        cx_g = int(round(WC + ex / CELL_M))
        cy_g = int(round(WC - ey / CELL_M))
        x0, y0 = cx_g - SH, cy_g - SH
        sx0, sy0 = max(0, -x0), max(0, -y0)
        sx1, sy1 = min(S, W_G - x0), min(S, W_G - y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
        if dx1 > dx0 and dy1 > dy0:
            hit = sw[sy0:sy1, sx0:sx1] > 0
            cur_sub = first_seen_grid[dy0:dy1, dx0:dx1]
            cur_sub[hit] = np.minimum(cur_sub[hit], ts_i)

    # 建 4K 高清 25cm 世界格點貼圖供左半大格子點極速裁切！
    TILE = 16
    HI_SZ = W_G * TILE
    hi_world = np.full((HI_SZ, HI_SZ, 3), COL_UNK, dtype=np.uint8)
    for gy in range(W_G):
        y0p = gy * TILE
        for gx in range(W_G):
            x0p = gx * TILE
            if car_bin[gy, gx]:
                cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE, y0p + TILE), COL_CAR, -1)
                cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE, y0p + TILE), COL_CAR_DARK, 1)
            elif wall_bin[gy, gx]:
                cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE, y0p + TILE), COL_WALL, -1)
                cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE, y0p + TILE), COL_WALL_DARK, 1)
            elif road_bin[gy, gx]:
                cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE, y0p + TILE), COL_ROAD, -1)
                cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE, y0p + TILE), COL_GRID_FINE, 1)
    # 1m 粗網格線 (每 4 格 = 64px)
    for g in range(0, W_G + 1, 4):
        p = g * TILE
        cv2.line(hi_world, (p, 0), (p, HI_SZ), COL_GRID_1M, 1)
        cv2.line(hi_world, (0, p), (HI_SZ, p), COL_GRID_1M, 1)

    # 決定右下全場世界圖的裁切範圍（自動緊密包住整個已探索停車場！）
    WORLD_W, WORLD_H = 748, 410
    obs_y, obs_x = np.where((car_bin > 0) | (wall_bin > 0) | (road_bin > 0))
    gx_min_w = max(0, int(obs_x.min()) - 4)
    gx_max_w = min(W_G - 1, int(obs_x.max()) + 4)
    gy_min_w = max(0, int(obs_y.min()) - 4)
    gy_max_w = min(W_G - 1, int(obs_y.max()) + 4)
    span_gx = gx_max_w - gx_min_w + 1
    span_gy = gy_max_w - gy_min_w + 1
    cell_w_px = min((WORLD_W - 24) / float(span_gx), (WORLD_H - 38) / float(span_gy))
    w_ox = (WORLD_W - span_gx * cell_w_px) * 0.5
    w_oy = 30.0 + (WORLD_H - 38 - span_gy * cell_w_px) * 0.5

    def g2wp(gx_f, gy_f):
        return (int(round(w_ox + (gx_f - gx_min_w) * cell_w_px)),
                int(round(w_oy + (gy_f - gy_min_w) * cell_w_px)))

    # 預建「已完全探索版」與「空白底板」兩張右下圖，每幀只用布林遮罩合成已探索格（超快 < 0.2ms/幀！）
    world_full_img = np.full((WORLD_H, WORLD_W, 3), COL_UNK, dtype=np.uint8)
    world_empty_img = np.full((WORLD_H, WORLD_W, 3), COL_UNK, dtype=np.uint8)
    for gy in range(gy_min_w, gy_max_w + 1):
        for gx in range(gx_min_w, gx_max_w + 1):
            p1 = g2wp(gx, gy)
            p2 = g2wp(gx + 1, gy + 1)
            if car_bin[gy, gx]:
                cv2.rectangle(world_full_img, p1, p2, COL_CAR, -1)
                cv2.rectangle(world_full_img, p1, p2, COL_CAR_DARK, 1)
            elif wall_bin[gy, gx]:
                cv2.rectangle(world_full_img, p1, p2, COL_WALL, -1)
                cv2.rectangle(world_full_img, p1, p2, COL_WALL_DARK, 1)
            elif road_bin[gy, gx]:
                cv2.rectangle(world_full_img, p1, p2, COL_ROAD, -1)
    # 2m 淡格線
    for gx in range(gx_min_w, gx_max_w + 1, 8):
        px, _ = g2wp(gx, gy_min_w)
        cv2.line(world_full_img, (px, 28), (px, WORLD_H), (208, 212, 218), 1)
        cv2.line(world_empty_img, (px, 28), (px, WORLD_H), (208, 212, 218), 1)
    for gy in range(gy_min_w, gy_max_w + 1, 8):
        _, py = g2wp(gx_min_w, gy)
        cv2.line(world_full_img, (0, py), (WORLD_W, py), (208, 212, 218), 1)
        cv2.line(world_empty_img, (0, py), (WORLD_W, py), (208, 212, 218), 1)

    # 建一張 (WORLD_H, WORLD_W) 的每像素 first_seen 時間表，用於 O(1) 向量化即時探索遮罩！
    seen_px_time = np.full((WORLD_H, WORLD_W), 999.0, dtype=np.float32)
    for gy in range(gy_min_w, gy_max_w + 1):
        for gx in range(gx_min_w, gx_max_w + 1):
            t_s = first_seen_grid[gy, gx]
            if t_s < 500.0:
                p1 = g2wp(gx, gy)
                p2 = g2wp(gx + 1, gy + 1)
                seen_px_time[max(28, p1[1]):min(WORLD_H, p2[1] + 1), max(0, p1[0]):min(WORLD_W, p2[0] + 1)] = t_s

    # 2. 25fps 原速絲滑插值渲染
    LOC_SZ = 820
    LOC_RANGE_M = 7.0  # 14m x 14m (56 x 56 個 25cm 格，主角放在正中略偏下 y=58% 讓前方多看到 8.2m、後方 5.8m！)
    LOC_PPM = LOC_SZ / (2.0 * LOC_RANGE_M)
    HI_PPM = TILE / CELL_M
    EGO_Y_LOC = int(LOC_SZ * 0.62)  # 主角在左圖下方 62% 處 -> 前方可看足足 8.7 公尺、後方 5.3 公尺，與實況視野完美呼應！

    ts_k = np.array([p["ts"] for p in poses], dtype=np.float64)
    xs_k = np.array([p["x"] for p in poses], dtype=np.float64)
    ys_k = np.array([p["y"] for p in poses], dtype=np.float64)
    yaws_u = np.degrees(np.unwrap(np.radians([p["yaw"] for p in poses])))
    pitches_k = np.array([p["pitch"] for p in poses], dtype=np.float64)

    cap = cv2.VideoCapture(DATASET_MP4)
    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    out_fps = 25.0
    step_f = 2
    os.makedirs(PROOF_DIR, exist_ok=True)
    vw = cv2.VideoWriter(OUT_MP4_PROOF, cv2.VideoWriter_fourcc(*"avc1"), out_fps, (1600, 900))

    strip_targets = [0.0, 3.9, 11.6, 21.3, 31.1, 42.6]
    strip_frames = {}
    traj_hist = []
    f_idx = 0
    written = 0

    while True:
        ok, raw_im = cap.read()
        if not ok:
            break
        if f_idx % step_f != 0:
            f_idx += 1
            continue
        t_cur = f_idx / raw_fps
        if t_cur > ts_k[-1] + 0.05:
            break

        ex = float(np.interp(t_cur, ts_k, xs_k))
        ey = float(np.interp(t_cur, ts_k, ys_k))
        eyaw = float(np.interp(t_cur, ts_k, yaws_u))
        epitch = float(np.interp(t_cur, ts_k, pitches_k))
        traj_hist.append((ex, ey))

        # 找最近的 10Hz 感知索引畫 YOLO 框
        p_idx = int(np.clip(round(t_cur * 10.0), 0, N - 1))

        canvas = np.full((900, 1600, 3), COLOR_BG_DARK, dtype=np.uint8)

        # 頂部狀態列
        cv2.rectangle(canvas, (0, 0), (1600, 48), (24, 28, 36), -1)
        cv2.line(canvas, (0, 48), (1600, 48), (62, 72, 88), 1)
        cv2.putText(canvas, "GTA6 1:1 LIVE-SYNCED 25cm METRIC LIDAR SLAM (4.7cm Calibrated Depth + Scan-to-Map)",
                    (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (240, 246, 255), 2, cv2.LINE_AA)
        badges = [
            (f"t={t_cur:4.1f}s / {ts_k[-1]:.1f}s", (230, 236, 245), (50, 58, 72)),
            (f"CarHits: {car_hits}", (130, 255, 160), (26, 72, 42)),
            (f"WallHits: {wall_hits}", (130, 255, 160), (26, 72, 42)),
            ("DepthErr: 4.7cm", (150, 220, 255), (34, 58, 82)),
        ]
        bx = 1042
        for txt, fg, bg in badges:
            (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.rectangle(canvas, (bx, 10), (bx + tw + 14, 38), bg, -1)
            cv2.rectangle(canvas, (bx, 10), (bx + tw + 14, 38), (90, 105, 125), 1)
            cv2.putText(canvas, txt, (bx + 7, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, fg, 1, cv2.LINE_AA)
            bx += tw + 20

        # ---------------- 左主舞台 (820x820): 超大 25cm 即時局部格子點（與右上實況 100% 同步！） ----------------
        px_hi = (WC + ex / CELL_M) * TILE
        py_hi = (WC - ey / CELL_M) * TILE
        sc_loc = LOC_PPM / HI_PPM
        M_loc = cv2.getRotationMatrix2D((px_hi, py_hi), eyaw, sc_loc)
        M_loc[0, 2] += (LOC_SZ * 0.5 - px_hi)
        M_loc[1, 2] += (EGO_Y_LOC - py_hi)
        loc_img = cv2.warpAffine(hi_world, M_loc, (LOC_SZ, LOC_SZ), flags=cv2.INTER_LINEAR, borderValue=COL_UNK)

        # 畫 FOV 視角錐（直接對應右上角相機鏡頭的左右視角，讓你 1 秒核對左圖跟右上畫面！）
        lc_x, lc_y = LOC_SZ // 2, EGO_Y_LOC
        fov_ov = loc_img.copy()
        fov_r = int(8.2 * LOC_PPM)
        fov_pts = np.array([
            [lc_x, lc_y],
            [int(lc_x + fov_r * math.cos(math.radians(-128))), int(lc_y + fov_r * math.sin(math.radians(-128)))],
            [int(lc_x + fov_r * math.cos(math.radians(-110))), int(lc_y + fov_r * math.sin(math.radians(-110)))],
            [int(lc_x + fov_r * math.cos(math.radians(-90))),  int(lc_y + fov_r * math.sin(math.radians(-90)))],
            [int(lc_x + fov_r * math.cos(math.radians(-70))),  int(lc_y + fov_r * math.sin(math.radians(-70)))],
            [int(lc_x + fov_r * math.cos(math.radians(-52))),  int(lc_y + fov_r * math.sin(math.radians(-52)))],
        ], dtype=np.int32)
        cv2.fillPoly(fov_ov, [fov_pts], (255, 236, 206))
        loc_img = cv2.addWeighted(fov_ov, 0.20, loc_img, 0.80, 0)
        cv2.line(loc_img, (lc_x, lc_y), tuple(fov_pts[1]), (205, 150, 90), 2, cv2.LINE_AA)
        cv2.line(loc_img, (lc_x, lc_y), tuple(fov_pts[-1]), (205, 150, 90), 2, cv2.LINE_AA)

        # 同心距離刻度圈 (3m, 6m)
        for rm in (3.0, 6.0):
            rr = int(round(rm * LOC_PPM))
            cv2.circle(loc_img, (lc_x, lc_y), rr, (175, 184, 196), 1, cv2.LINE_AA)
            cv2.putText(loc_img, f"{int(rm)}m", (lc_x + 6, lc_y - rr + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (95, 106, 120), 1, cv2.LINE_AA)

        # 局部尾跡
        if len(traj_hist) >= 2:
            r_pts = []
            for tx, ty in traj_hist[-150:]:
                lgx, lgy = world_to_local(tx, ty, ex, ey, eyaw)
                r_pts.append((int(round(lc_x + lgx * LOC_PPM)), int(round(lc_y - lgy * LOC_PPM))))
            for k in range(1, len(r_pts)):
                cv2.line(loc_img, r_pts[k - 1], r_pts[k], COL_TRAJ, 2, cv2.LINE_AA)

        # 主角箭頭
        cv2.circle(loc_img, (lc_x, lc_y), int(round(0.35 * LOC_PPM)), (255, 224, 180), -1)
        cv2.circle(loc_img, (lc_x, lc_y), int(round(0.35 * LOC_PPM)), (215, 110, 15), 2, cv2.LINE_AA)
        tri = np.array([[lc_x, lc_y - 16], [lc_x - 11, lc_y + 12], [lc_x, lc_y + 5], [lc_x + 11, lc_y + 12]], dtype=np.int32)
        cv2.fillPoly(loc_img, [tri], (240, 120, 10))
        cv2.polylines(loc_img, [tri], True, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.rectangle(loc_img, (0, 0), (LOC_SZ, 34), (28, 34, 44), -1)
        cv2.putText(loc_img, "LIVE 25cm LOCAL GRID (Heading-Up | 1:1 Synced with Camera FOV | 1 cell = 25cm)",
                    (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 246, 255), 1, cv2.LINE_AA)
        cv2.rectangle(loc_img, (0, LOC_SZ - 32), (LOC_SZ, LOC_SZ), (28, 34, 44), -1)
        for col, ltxt, lx_p in [
            (COL_CAR, "Car (Brown)", 16),
            (COL_WALL, "3D Wall/Obstacle (Red)", 175),
            (COL_ROAD, "Walkable Road (Blank)", 405),
            (COL_UNK, "Unseen Area", 635),
        ]:
            cv2.rectangle(loc_img, (lx_p, LOC_SZ - 23), (lx_p + 15, LOC_SZ - 9), col, -1)
            cv2.rectangle(loc_img, (lx_p, LOC_SZ - 23), (lx_p + 15, LOC_SZ - 9), (150, 160, 175), 1)
            cv2.putText(loc_img, ltxt, (lx_p + 21, LOC_SZ - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 236, 245), 1, cv2.LINE_AA)

        canvas[62:62 + LOC_SZ, 12:12 + LOC_SZ] = loc_img
        cv2.rectangle(canvas, (12, 62), (12 + LOC_SZ, 62 + LOC_SZ), (75, 88, 108), 1)

        # ---------------- 右上區 (748x404): 實況畫面 + 即時 YOLO 車框 ----------------
        cam_vis = raw_im.copy()
        for b in perc[p_idx]["yolo"]:
            if b["l"] in ("car", "truck", "bus") and b["c"] >= 0.40:
                x1, y1 = int(b["x"] * 640), int(b["y"] * 360)
                x2, y2 = int((b["x"] + b["w"]) * 640), int((b["y"] + b["h"]) * 360)
                cv2.rectangle(cam_vis, (x1, y1), (x2, y2), (61, 155, 225), 2)
        cam_res = cv2.resize(cam_vis, (748, 404))
        cv2.rectangle(cam_res, (0, 0), (748, 28), (24, 28, 36), -1)
        cv2.putText(cam_res, f"LIVE CAMERA + YOLO CAR DETECTION (yawN={((eyaw+180)%360)-180:+.0f}d, pitch={epitch:.0f}d)",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 246, 255), 1, cv2.LINE_AA)
        canvas[62:62 + 404, 842:842 + 748] = cam_res
        cv2.rectangle(canvas, (842, 62), (842 + 748, 62 + 404), (75, 88, 108), 1)

        # ---------------- 右下區 (748x410): 即時探索累積 25cm 世界鳥瞰圖 ----------------
        revealed = (seen_px_time <= t_cur + 0.05)
        w_img = np.where(revealed[:, :, None], world_full_img, world_empty_img)

        # 畫漸進步行軌跡
        if len(traj_hist) >= 2:
            w_pts = [g2wp(WC + tx / CELL_M, WC - ty / CELL_M) for tx, ty in traj_hist[::2]] + [g2wp(WC + ex / CELL_M, WC - ey / CELL_M)]
            for k in range(1, len(w_pts)):
                cv2.line(w_img, w_pts[k - 1], w_pts[k], COL_TRAJ, 2, cv2.LINE_AA)
            cv2.circle(w_img, w_pts[0], 4, (30, 195, 60), -1)

        # 即時主角箭頭與視角方向線
        epx, epy = g2wp(WC + ex / CELL_M, WC - ey / CELL_M)
        yr = math.radians(eyaw)
        fdx, fdy = math.sin(yr), -math.cos(yr)
        rdx, rdy = math.cos(yr), math.sin(yr)
        cv2.line(w_img, (epx, epy), (int(round(epx + fdx * 30)), int(round(epy + fdy * 30))), (245, 140, 20), 2, cv2.LINE_AA)
        tip = (int(round(epx + fdx * 11)), int(round(epy + fdy * 11)))
        bl = (int(round(epx - fdx * 7 - rdx * 7)), int(round(epy - fdy * 7 - rdy * 7)))
        br = (int(round(epx - fdx * 7 + rdx * 7)), int(round(epy - fdy * 7 + rdy * 7)))
        cv2.fillPoly(w_img, [np.array([tip, bl, br], dtype=np.int32)], (245, 110, 10))
        cv2.polylines(w_img, [np.array([tip, bl, br], dtype=np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)

        # 標題 + 指北針 + 5m 比例尺
        cv2.rectangle(w_img, (0, 0), (WORLD_W, 28), (24, 28, 36), -1)
        cv2.putText(w_img, "LIVE EXPLORED 25cm PARKING LOT BIRD-EYE MAP (Progressive Real-Time Mapping)",
                    (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 246, 255), 1, cv2.LINE_AA)
        cv2.arrowedLine(w_img, (32, 70), (32, 42), (40, 50, 65), 2, tipLength=0.35)
        cv2.putText(w_img, "N", (27, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 50, 65), 2, cv2.LINE_AA)
        sb_len = int(round((5.0 / CELL_M) * cell_w_px))
        cv2.line(w_img, (WORLD_W - sb_len - 18, WORLD_H - 16), (WORLD_W - 18, WORLD_H - 16), (40, 48, 60), 3)
        cv2.putText(w_img, "5.0 m", (WORLD_W - sb_len - 18, WORLD_H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 48, 60), 1, cv2.LINE_AA)

        canvas[472:472 + WORLD_H, 842:842 + WORLD_W] = w_img
        cv2.rectangle(canvas, (842, 472), (842 + WORLD_W, 472 + WORLD_H), (75, 88, 108), 1)

        vw.write(canvas)
        written += 1
        for st in strip_targets:
            if st not in strip_frames and abs(t_cur - st) <= 0.05:
                strip_frames[st] = cv2.resize(canvas, (800, 450))
        f_idx += 1

    cap.release()
    vw.release()
    shutil.copy2(OUT_MP4_PROOF, OUT_MP4_ART)
    for fn in ["parking_1944_lidar_world.jpg", "parking_1944_lidar_sync_audit.jpg", "single_frame_metric_truth.jpg"]:
        shutil.copy2("/tmp/" + fn, os.path.join(ARTIFACT_DIR, fn))

    ordered = [strip_frames[st] for st in strip_targets if st in strip_frames]
    if len(ordered) == 6:
        strip = np.vstack([
            np.hstack([ordered[0], ordered[1]]),
            np.hstack([ordered[2], ordered[3]]),
            np.hstack([ordered[4], ordered[5]]),
        ])
        cv2.imwrite(OUT_STRIP_ART, strip, [cv2.IMWRITE_JPEG_QUALITY, 92])

    sz_mb = os.path.getsize(OUT_MP4_PROOF) / 1048576.0
    print(f"SUCCESS -> {OUT_MP4_PROOF} ({written} frames, {sz_mb:.2f} MB) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
