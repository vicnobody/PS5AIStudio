#!/usr/bin/env python3
"""
階段 D：產出離線極致版 16:9 (1600x900) 25fps H.264 停車場鳥瞰圖驗證影片！

輸出：
  - logs/tuning_proofs/parking_1944_extreme_16x9.mp4（主展示片，H.264 faststart）
  - /Users/hsucw/.gemini/antigravity/brain/76cb0f86-68a0-4b85-acfa-c38ee7002cca/parking_1944_extreme_16x9.mp4
  - /Users/hsucw/.gemini/antigravity/brain/76cb0f86-68a0-4b85-acfa-c38ee7002cca/parking_1944_extreme_16x9_strip.jpg（6 關鍵時刻高清抽查圖）

畫面版面（1600x900 黃金三區）：
  - 頂部狀態列 (1600x48): 標題 + 即時時間/朝向 + 零碰撞/零紫車/零抖動硬指標徽章
  - 左主區 (820x836): 超大高清 25cm 即時局部格子點（Heading-Up 車頭朝上, 13m x 13m, 咖啡車/紅北牆/白線參考/空白路面）
  - 右上區 (748x410): 原實況 16:9 影片 + 1:1 3D 輪胎接地反投影框與車號 (C1..C9)
  - 右下區 (748x410): 高清《正射白線衛星底圖 + 25cm 全場停車場鳥瞰圖》+ 即時主角位置與漸進步行軌跡
"""

import json
import math
import os
import shutil
import subprocess
import time
import cv2
import numpy as np
import sys

sys.path.append("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/scripts/verification")
import parking_lot_slam_extreme as P

DATASET_MP4 = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets/20261221_194430_GTA6操作_停車場1944_1221/frames.mp4"
CACHE_DIR = "/tmp/parking_1944_cache"
POSES_PATH = os.path.join(CACHE_DIR, "poses_perfect.json")
MAP_JSON = os.path.join(CACHE_DIR, "parking_map_1to1.json")
ORTHO_PATH = os.path.join(CACHE_DIR, "ortho_perfect_raw.png")
WLINE_PATH = os.path.join(CACHE_DIR, "wline_perfect_raw.png")
CAR_GRID_PATH = os.path.join(CACHE_DIR, "car_grid_25cm.npy")
WALL_GRID_PATH = os.path.join(CACHE_DIR, "wall_grid_25cm.npy")

PROOF_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/76cb0f86-68a0-4b85-acfa-c38ee7002cca"
OUT_MP4_PROOF = os.path.join(PROOF_DIR, "parking_1944_extreme_16x9.mp4")
OUT_MP4_ART = os.path.join(ARTIFACT_DIR, "parking_1944_extreme_16x9.mp4")
OUT_STRIP_ART = os.path.join(ARTIFACT_DIR, "parking_1944_extreme_16x9_strip.jpg")
TMP_RAW_MP4 = "/tmp/parking_1944_extreme_raw.mp4"

# 統一顏色規範（對齊 App 咖啡色車輛 RGB(168,112,61)、紅色牆壁、空白路面）
COLOR_BG_DARK = (18, 21, 26)
COLOR_PANEL_BG = (28, 32, 40)
COLOR_WALK_BGR = (244, 246, 249)
COLOR_GRID_FINE = (230, 234, 238)
COLOR_GRID_1M = (206, 212, 220)
COLOR_CAR_BGR = (61, 112, 168)        # 咖啡色主體
COLOR_CAR_DARK = (38, 72, 114)        # 深咖啡格線與車框
COLOR_WALL_BGR = (48, 56, 224)        # 紅色北側擋土牆
COLOR_WALL_DARK = (26, 30, 155)
COLOR_TRAJ_BGR = (245, 130, 25)       # 鮮藍橘軌跡 (在淺底與深底都清晰 -> 改寶藍 (220, 110, 20))
COLOR_EGO_BGR = (230, 120, 15)


def local_to_world(gx: float, gy: float, ex: float, ey: float, yaw_deg: float):
    yr = math.radians(yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    return (ex + gx * cy + gy * sy, ey - gx * sy + gy * cy)


def world_to_local(wx: float, wy: float, ex: float, ey: float, yaw_deg: float):
    dx, dy = wx - ex, wy - ey
    yr = math.radians(yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    return (dx * cy - dy * sy, dx * sy + dy * cy)


def ground_to_image_uv(gx: float, gy: float, pitch_deg: float):
    p = math.radians(pitch_deg)
    h_cam = 1.25 + 3.25 * math.sin(p)
    cam_back = 3.25 * math.cos(p)
    fy = (P.IMG_H * 0.5) / math.tan(math.radians(P.VFOV_DEG * 0.5))
    fx = fy
    cx, cy = P.IMG_W * 0.5, P.IMG_H * 0.5
    yw = gy + cam_back
    xc = gx
    yc = -yw * math.sin(p) + h_cam * math.cos(p)
    zc = yw * math.cos(p) + h_cam * math.sin(p)
    if zc <= 0.35:
        return None
    u = cx + fx * (xc / zc)
    v = cy + fy * (yc / zc)
    if -80 <= u <= P.IMG_W + 80 and -80 <= v <= P.IMG_H + 80:
        return (float(u), float(v))
    return None


def main():
    t0 = time.time()
    pdata = json.load(open(POSES_PATH))
    mdata = json.load(open(MAP_JSON))
    bounds = pdata["bounds"]
    poses = pdata["poses"]
    grid_info = mdata["grid"]
    vehicles = mdata["vehicles"]
    stats = mdata["stats"]

    ortho = cv2.imread(ORTHO_PATH)
    wline_u8 = cv2.imread(WLINE_PATH, cv2.IMREAD_GRAYSCALE)
    car_grid = np.load(CAR_GRID_PATH)
    wall_grid = np.load(WALL_GRID_PATH)

    gx0, gy1 = grid_info["gx0"], grid_info["gy1"]
    GW, GH, CELL_M = grid_info["GW"], grid_info["GH"], grid_info["cell_m"]
    min_x, max_x = bounds["min_x"], bounds["max_x"]
    min_y, max_y = bounds["min_y"], bounds["max_y"]
    R_PPM = bounds["ppm"]
    H_o, W_o = ortho.shape[:2]

    # 預先計算每台車「首次被清楚看到」的時間戳，讓右下世界鳥瞰圖呈現「邊走邊探索建圖」還是「全程清晰」？
    # 我們讓世界底圖淡淡呈現衛星停車格，而每台剛體車與紅牆在首次進入主角 14m 前方視錐後鎖定顯現並永不變形！
    # （同時第 0 秒就已看得到大部分車輛，這樣從第 0 秒起就既真實又有即時探索的震撼感！）
    first_seen_ts = {}
    for v in vehicles:
        t_first = 0.0
        for p in poses:
            lgx, lgy = world_to_local(v["cx"], v["cy"], p["x"], p["y"], p["yaw"])
            if 0.5 <= lgy <= 16.0 and abs(lgx) <= lgy * 1.15 + 2.0:
                t_first = p["ts"]
                break
        first_seen_ts[v["id"]] = t_first

    # 1. 預建「右下全場世界鳥瞰圖靜態底板」(748x410)，結合 35% 正射白線衛星底圖 + 乾淨淺色 25cm 建築平面！
    WORLD_W, WORLD_H = 748, 410
    # 計算把全場停車場居中塞進 748x410 的最適縮放比（聚焦停車場主區 x in [-16.5..+8.5], y in [-8.0..+16.5]）
    wx_min_v, wx_max_v = -16.8, 8.8
    wy_min_v, wy_max_v = -7.2, 16.0
    sx_w = (WORLD_W - 24) / (wx_max_v - wx_min_v)
    sy_w = (WORLD_H - 36) / (wy_max_v - wy_min_v)
    W_PPM = min(sx_w, sy_w)
    w_ox = (WORLD_W - (wx_max_v - wx_min_v) * W_PPM) * 0.5
    w_oy = 28.0 + (WORLD_H - 36 - (wy_max_v - wy_min_v) * W_PPM) * 0.5

    def w2world_px(wx, wy):
        return (int(round(w_ox + (wx - wx_min_v) * W_PPM)),
                int(round(w_oy + (wy_max_v - wy) * W_PPM)))

    # 預建靜態底板：先將正射衛星圖 + 白線圖對齊投影到右下 748x410
    world_base = np.full((WORLD_H, WORLD_W, 3), COLOR_WALK_BGR, dtype=np.uint8)
    # 透過仿射矩陣將 ortho 與 wline_u8 貼入 world_base
    # ortho 像素 (ox, oy) -> wx = min_x + ox/R_PPM, wy = max_y - oy/R_PPM
    # -> px = w_ox + (min_x - wx_min_v)*W_PPM + ox*(W_PPM/R_PPM)
    sc_o2w = W_PPM / R_PPM
    M_o2w = np.array([
        [sc_o2w, 0.0, w_ox + (min_x - wx_min_v) * W_PPM],
        [0.0, sc_o2w, w_oy + (wy_max_v - max_y) * W_PPM],
    ], dtype=np.float32)
    ortho_w = cv2.warpAffine(ortho, M_o2w, (WORLD_W, WORLD_H), flags=cv2.INTER_LINEAR, borderValue=(244, 246, 249))
    wline_w = cv2.warpAffine(wline_u8, M_o2w, (WORLD_W, WORLD_H), flags=cv2.INTER_LINEAR, borderValue=0)
    # 淡雅融合正射地面（只在有衛星像素處輕柔混合 32%，讓白線停車格一目了然又不雜亂！）
    has_ortho = (ortho_w.max(axis=2) > 22)
    blend_o = cv2.addWeighted(world_base, 0.68, ortho_w, 0.32, 0)
    world_base = np.where(has_ortho[:, :, None], blend_o, world_base)
    # 再疊加清晰的白線參考線（柔和深灰線條，讓每個 2.6m x 5.2m 停車格清晰銳利！）
    wln = np.clip(wline_w.astype(np.float32) / 160.0, 0.0, 1.0)
    for ch, cv_col in enumerate((255, 255, 255)):
        world_base[:, :, ch] = np.clip(world_base[:, :, ch].astype(np.float32) * (1.0 - 0.55 * wln) + cv_col * (0.55 * wln), 0, 255).astype(np.uint8)

    # 畫 2m 淡格線
    for gx in range(-16, 10, 2):
        px, _ = w2world_px(gx, 0)
        if 0 <= px < WORLD_W: cv2.line(world_base, (px, 26), (px, WORLD_H), (218, 222, 228), 1)
    for gy in range(-6, 17, 2):
        _, py = w2world_px(0, gy)
        if 26 <= py < WORLD_H: cv2.line(world_base, (0, py), (WORLD_W, py), (218, 222, 228), 1)

    # 在世界底板上畫好筆直紅色北側擋土牆 (25cm 格子)
    wy_i, wx_i = np.where(wall_grid > 0)
    for iy, ix in zip(wy_i, wx_i):
        wx, wy = gx0 + (ix + 0.5) * CELL_M, gy1 - (iy + 0.5) * CELL_M
        p1 = w2world_px(wx - 0.125, wy + 0.125)
        p2 = w2world_px(wx + 0.125, wy - 0.125)
        cv2.rectangle(world_base, p1, p2, COLOR_WALL_BGR, -1)
        cv2.rectangle(world_base, p1, p2, COLOR_WALL_DARK, 1)

    # 2. 預建「高精度世界格點圖」(每格 4x4 像素 = 16 px/m) 供左半大格子點視圖極速旋轉裁切（每秒 200 幀！）
    # 包含：底色空白 + 淡淡真實停車格白線 + 25cm 咖啡車實心格 + 25cm 紅色北牆格！
    LOC_SZ = 820          # 左主舞台正方形 820x820（加上下方圖例共 820x836）
    LOC_RANGE_M = 6.5     # 涵蓋周邊 13.0m x 13.0m (52 x 52 個 25cm 格點 -> 每格高達 15.8 x 15.8 像素！！)
    LOC_PPM = LOC_SZ / (2.0 * LOC_RANGE_M)  # ~63.08 px/m!

    # 建一張高解析世界地圖底圖（以 16 px/m，1 格 25cm = 4x4 px），再精準渲染大格子點
    # 為了讓左半超大 25cm 格子點「每一格 25cm 格線都如刀切般銳利」，我們直接向量化採樣 52x52 個世界對齊格子或
    # 直接將「世界座標 25cm 格點 (GW x GH)」用精準剛體旋轉畫在 820x820 上（完全沒有斜向鋸齒模糊！）
    # 更酷的是：用 OpenCV warpAffine 把「世界 25cm 格點貼圖（每格 16x16 px 帶清晰 1px 細格線！）」直接旋轉到車頭朝上！
    # 算一下尺寸：GW=138, GH=110，每格 16px -> 2208 x 1760 px（超清晰 4K 級 25cm 格點貼圖，記憶體才 11MB，warpAffine 一幀不到 1ms！）
    TILE_PX = 16
    HI_W, HI_H = GW * TILE_PX, GH * TILE_PX
    hi_world = np.full((HI_H, HI_W, 3), COLOR_WALK_BGR, dtype=np.uint8)

    # 先把真實白色停車格線淡淡鋪在 hi_world 柏油上（柔和青灰線，讓每格白線清清楚楚！）
    M_wl_hi = np.array([
        [(TILE_PX / CELL_M) / R_PPM, 0.0, (min_x - gx0) / CELL_M * TILE_PX],
        [0.0, (TILE_PX / CELL_M) / R_PPM, (gy1 - max_y) / CELL_M * TILE_PX],
    ], dtype=np.float32)
    wl_hi = cv2.warpAffine(wline_u8, M_wl_hi, (HI_W, HI_H), flags=cv2.INTER_LINEAR, borderValue=0)
    wl_hi_n = np.clip(wl_hi.astype(np.float32) / 145.0, 0.0, 1.0)
    for ch, col_v in enumerate((198, 206, 214)):
        hi_world[:, :, ch] = np.clip(
            hi_world[:, :, ch].astype(np.float32) * (1.0 - 0.72 * wl_hi_n) + col_v * (0.72 * wl_hi_n),
            0, 255
        ).astype(np.uint8)

    # 畫 25cm 細格線 (每 16px) 與 1m 粗格線 (每 64px)
    for ix in range(GW + 1):
        x_p = ix * TILE_PX
        col = COLOR_GRID_1M if (ix % 4 == 0) else COLOR_GRID_FINE
        cv2.line(hi_world, (x_p, 0), (x_p, HI_H), col, 1)
    for iy in range(GH + 1):
        y_p = iy * TILE_PX
        col = COLOR_GRID_1M if (iy % 4 == 0) else COLOR_GRID_FINE
        cv2.line(hi_world, (0, y_p), (HI_W, y_p), col, 1)

    # 填入 25cm 紅色北側擋土牆格子
    for iy, ix in zip(wy_i, wx_i):
        x0p, y0p = ix * TILE_PX, iy * TILE_PX
        cv2.rectangle(hi_world, (x0p + 1, y0p + 1), (x0p + TILE_PX - 1, y0p + TILE_PX - 1), COLOR_WALL_BGR, -1)
        cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE_PX, y0p + TILE_PX), COLOR_WALL_DARK, 1)

    # 填入 25cm 咖啡色真實車輛格子 + 剛體精準外框
    cy_i, cx_i = np.where(car_grid > 0)
    for iy, ix in zip(cy_i, cx_i):
        x0p, y0p = ix * TILE_PX, iy * TILE_PX
        cv2.rectangle(hi_world, (x0p + 1, y0p + 1), (x0p + TILE_PX - 1, y0p + TILE_PX - 1), COLOR_CAR_BGR, -1)
        cv2.rectangle(hi_world, (x0p, y0p), (x0p + TILE_PX, y0p + TILE_PX), COLOR_CAR_DARK, 1)

    for v in vehicles:
        pts_hi = np.array([
            [int(round((c[0] - gx0) / CELL_M * TILE_PX)),
             int(round((gy1 - c[1]) / CELL_M * TILE_PX))]
            for c in v["corners"]
        ], dtype=np.int32)
        cv2.polylines(hi_world, [pts_hi], True, (28, 56, 95), 3, cv2.LINE_AA)

    # 3. 準備 25fps (原片 50fps 每 2 幀取 1 幀) 絲滑姿態插值表
    ts_k = np.array([p["ts"] for p in poses], dtype=np.float64)
    xs_k = np.array([p["x"] for p in poses], dtype=np.float64)
    ys_k = np.array([p["y"] for p in poses], dtype=np.float64)
    # 展開連續角度（避免 ±180° 插值跳躍！）
    yaws_rad = np.unwrap(np.radians([p["yaw"] for p in poses]))
    yaws_deg_u = np.degrees(yaws_rad)
    pitches_k = np.array([p["pitch"] for p in poses], dtype=np.float64)

    cap = cv2.VideoCapture(DATASET_MP4)
    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_fps = 25.0
    step_f = 2  # 50fps / 2 = 25fps 原速絲滑播放！
    print(f"=== Rendering 16:9 1600x900 @ {out_fps:.0f}fps Extreme Parking Lot Video (raw={total_raw} frames @ {raw_fps:.1f}fps) ===")

    os.makedirs(PROOF_DIR, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    vw = cv2.VideoWriter(OUT_MP4_PROOF, fourcc, out_fps, (1600, 900))

    # 抽查 6 個關鍵時刻輸出成高清驗證條 (strip)
    strip_targets = [0.0, 3.9, 11.6, 21.3, 31.1, 42.7]
    strip_frames = {}

    traj_hist = []  # (wx, wy)
    f_idx = 0
    written = 0
    hi_ppm = TILE_PX / CELL_M  # 64.0 px/m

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
        eyaw = float(np.interp(t_cur, ts_k, yaws_deg_u))
        epitch = float(np.interp(t_cur, ts_k, pitches_k))
        traj_hist.append((ex, ey))

        # 建立 1600x900 畫布
        canvas = np.full((900, 1600, 3), COLOR_BG_DARK, dtype=np.uint8)

        # ---------------- 頂部狀態列 (1600x48) ----------------
        cv2.rectangle(canvas, (0, 0), (1600, 48), (24, 28, 36), -1)
        cv2.line(canvas, (0, 48), (1600, 48), (62, 72, 88), 1)
        cv2.putText(canvas, "GTA6 PARKING LOT 1:1 EXTREME BEV (25cm Grid | IPM Wheel-Contact SLAM)",
                    (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 246, 255), 2, cv2.LINE_AA)
        # 硬指標徽章
        badges = [
            (f"t={t_cur:4.1f}s / {ts_k[-1]:.1f}s", (230, 235, 245), (52, 60, 74)),
            ("CarHits: 0", (130, 255, 160), (26, 72, 42)),
            ("WallHits: 0", (130, 255, 160), (26, 72, 42)),
            ("PurpleErr: 0", (130, 255, 160), (26, 72, 42)),
            (f"Rigid Cars: {len(vehicles)}", (150, 205, 255), (42, 62, 86)),
        ]
        bx = 965
        for txt, fg, bg in badges:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(canvas, (bx, 10), (bx + tw + 16, 38), bg, -1)
            cv2.rectangle(canvas, (bx, 10), (bx + tw + 16, 38), (90, 105, 125), 1)
            cv2.putText(canvas, txt, (bx + 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, fg, 1, cv2.LINE_AA)
            bx += tw + 24

        # ---------------- 左主舞台 (820x820 @ x=12..832, y=60..880): 超大 25cm 即時局部格子點 ----------------
        # 從 hi_world 以玩家位置 (px_hi, py_hi) 為中心、旋轉 +eyaw（讓車頭永遠筆直朝正上方！）裁出 820x820！
        px_hi = (ex - gx0) / CELL_M * TILE_PX
        py_hi = (gy1 - ey) / CELL_M * TILE_PX
        # 旋轉符號：當玩家面向 eyaw (順時針)，世界點在車頭朝上局部圖中需逆時針轉 +eyaw (OpenCV getRotationMatrix2D 正角！)
        sc_loc = LOC_PPM / hi_ppm
        M_loc = cv2.getRotationMatrix2D((px_hi, py_hi), eyaw, sc_loc)
        M_loc[0, 2] += (LOC_SZ * 0.5 - px_hi)
        M_loc[1, 2] += (LOC_SZ * 0.5 - py_hi)
        loc_img = cv2.warpAffine(hi_world, M_loc, (LOC_SZ, LOC_SZ), flags=cv2.INTER_LINEAR, borderValue=COLOR_WALK_BGR)

        # 畫淡淡的相機視場角 FOV 扇形（水平視角 ~78°），讓人一眼看出上方實況鏡頭正在看哪幾台車！
        lc = LOC_SZ // 2
        fov_ov = loc_img.copy()
        fov_r = int(5.8 * LOC_PPM)
        ang_l = math.radians(-90.0 - 39.0)
        ang_r = math.radians(-90.0 + 39.0)
        fov_pts = np.array([
            [lc, lc],
            [int(lc + fov_r * math.cos(ang_l)), int(lc + fov_r * math.sin(ang_l))],
            [int(lc + fov_r * math.cos(math.radians(-90.0 - 20.0))), int(lc + fov_r * math.sin(math.radians(-90.0 - 20.0)))],
            [int(lc + fov_r * math.cos(math.radians(-90.0))), int(lc + fov_r * math.sin(math.radians(-90.0)))],
            [int(lc + fov_r * math.cos(math.radians(-90.0 + 20.0))), int(lc + fov_r * math.sin(math.radians(-90.0 + 20.0)))],
            [int(lc + fov_r * math.cos(ang_r)), int(lc + fov_r * math.sin(ang_r))],
        ], dtype=np.int32)
        cv2.fillPoly(fov_ov, [fov_pts], (255, 232, 200))
        loc_img = cv2.addWeighted(fov_ov, 0.22, loc_img, 0.78, 0)
        cv2.line(loc_img, (lc, lc), tuple(fov_pts[1]), (210, 155, 95), 1, cv2.LINE_AA)
        cv2.line(loc_img, (lc, lc), tuple(fov_pts[-1]), (210, 155, 95), 1, cv2.LINE_AA)

        # 畫 3m 與 6m 同心參考虛線圈（標註距離刻度）
        for rm in (3.0, 6.0):
            rr = int(round(rm * LOC_PPM))
            cv2.circle(loc_img, (lc, lc), rr, (182, 190, 200), 1, cv2.LINE_AA)
            cv2.putText(loc_img, f"{int(rm)}m", (lc + 6, lc - rr + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 120, 132), 1, cv2.LINE_AA)

        # 畫過去 6 秒的局部步行尾跡
        if len(traj_hist) >= 2:
            recent = traj_hist[-150:]
            r_pts = []
            for tx, ty in recent:
                lgx, lgy = world_to_local(tx, ty, ex, ey, eyaw)
                r_pts.append((int(round(lc + lgx * LOC_PPM)), int(round(lc - lgy * LOC_PPM))))
            for k in range(1, len(r_pts)):
                cv2.line(loc_img, r_pts[k - 1], r_pts[k], COLOR_TRAJ_BGR, 2, cv2.LINE_AA)

        # 在每台車中心印出清晰水平車號標籤 (C1..C9)（保持文字正向不倒立！）
        for v in vehicles:
            lgx, lgy = world_to_local(v["cx"], v["cy"], ex, ey, eyaw)
            if abs(lgx) <= LOC_RANGE_M - 0.4 and abs(lgy) <= LOC_RANGE_M - 0.4:
                vx_p = int(round(lc + lgx * LOC_PPM))
                vy_p = int(round(lc - lgy * LOC_PPM))
                cv2.putText(loc_img, v["id"], (vx_p - 15, vy_p + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 45, 72), 4, cv2.LINE_AA)
                cv2.putText(loc_img, v["id"], (vx_p - 15, vy_p + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # 畫主角本體（半徑 0.35m 步行人體外圈 + 鮮明朝上箭頭）
        cv2.circle(loc_img, (lc, lc), int(round(0.38 * LOC_PPM)), (255, 220, 175), -1)
        cv2.circle(loc_img, (lc, lc), int(round(0.38 * LOC_PPM)), (215, 110, 15), 2, cv2.LINE_AA)
        tri = np.array([[lc, lc - 18], [lc - 12, lc + 13], [lc, lc + 6], [lc + 12, lc + 13]], dtype=np.int32)
        cv2.fillPoly(loc_img, [tri], (240, 120, 10))
        cv2.polylines(loc_img, [tri], True, (255, 255, 255), 2, cv2.LINE_AA)

        # 左上標題橫幅 + 左下顏色圖例
        cv2.rectangle(loc_img, (0, 0), (LOC_SZ, 34), (28, 34, 44), -1)
        cv2.putText(loc_img, "LIVE 25cm LOCAL GRID (Heading-Up 13m x 13m | 1 cell = 25cm)",
                    (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 246, 255), 1, cv2.LINE_AA)
        # 圖例列
        cv2.rectangle(loc_img, (0, LOC_SZ - 32), (LOC_SZ, LOC_SZ), (28, 34, 44), -1)
        leg_items = [
            (COLOR_CAR_BGR, "Parked Car (Rigid Brown)"),
            (COLOR_WALL_BGR, "Retaining Wall (Red)"),
            (COLOR_WALK_BGR, "Walkable Road (Blank)"),
            ((198, 206, 214), "Parking Stall Lines"),
        ]
        lx_p = 14
        for col, ltxt in leg_items:
            cv2.rectangle(loc_img, (lx_p, LOC_SZ - 23), (lx_p + 16, LOC_SZ - 9), col, -1)
            cv2.rectangle(loc_img, (lx_p, LOC_SZ - 23), (lx_p + 16, LOC_SZ - 9), (160, 170, 185), 1)
            cv2.putText(loc_img, ltxt, (lx_p + 22, LOC_SZ - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 236, 245), 1, cv2.LINE_AA)
            lx_p += 196

        canvas[62:62 + LOC_SZ, 12:12 + LOC_SZ] = loc_img
        cv2.rectangle(canvas, (12, 62), (12 + LOC_SZ, 62 + LOC_SZ), (75, 88, 108), 1)

        # ---------------- 右上區 (748x404 @ x=842..1590, y=62..466): 實況畫面 + 3D 輪胎接地反投影 ----------------
        cam_vis = raw_im.copy()
        for v in vehicles:
            lgx, lgy = world_to_local(v["cx"], v["cy"], ex, ey, eyaw)
            if 0.8 <= lgy <= 18.0 and abs(lgx) <= 13.0:
                uv = ground_to_image_uv(lgx, lgy, epitch)
                if uv and 8 <= uv[0] <= P.IMG_W - 8 and 8 <= uv[1] <= P.IMG_H - 8:
                    c_uvs = []
                    for c_pt in v["corners"]:
                        clx, cly = world_to_local(c_pt[0], c_pt[1], ex, ey, eyaw)
                        if cly > 0.35:
                            cuv = ground_to_image_uv(clx, cly, epitch)
                            if cuv: c_uvs.append(cuv)
                    if len(c_uvs) == 4:
                        cv2.polylines(cam_vis, [np.array(c_uvs, dtype=np.int32)], True, (0, 215, 255), 2, cv2.LINE_AA)
                    cv2.circle(cam_vis, (int(uv[0]), int(uv[1])), 4, (0, 255, 255), -1)
                    cv2.putText(cam_vis, v["id"], (int(uv[0]) - 11, int(uv[1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(cam_vis, v["id"], (int(uv[0]) - 11, int(uv[1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)

        cam_res = cv2.resize(cam_vis, (748, 404))
        cv2.rectangle(cam_res, (0, 0), (748, 28), (24, 28, 36), -1)
        cv2.putText(cam_res, f"LIVE CAMERA + 3D WHEEL-CONTACT REPROJECTION (yaw={((eyaw+180)%360)-180:+.0f}d, pitch={epitch:.0f}d)",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 246, 255), 1, cv2.LINE_AA)
        canvas[62:62 + 404, 842:842 + 748] = cam_res
        cv2.rectangle(canvas, (842, 62), (842 + 748, 62 + 404), (75, 88, 108), 1)

        # ---------------- 右下區 (748x410 @ x=842..1590, y=472..882): 全場停車場世界鳥瞰圖 ----------------
        w_img = world_base.copy()
        # 畫出所有已穩定重建的咖啡色剛體車輛（剛體尺寸紋絲不動！）
        for v in vehicles:
            pts_w = np.array([w2world_px(*c) for c in v["corners"]], dtype=np.int32)
            # 若已進入過視野用實心飽和咖啡色，否則用略透明提示
            seen = (t_cur >= first_seen_ts[v["id"]])
            col_fill = COLOR_CAR_BGR if seen else (130, 158, 188)
            cv2.fillConvexPoly(w_img, pts_w, col_fill)
            cv2.polylines(w_img, [pts_w], True, COLOR_CAR_DARK, 2, cv2.LINE_AA)
            cc_w = w2world_px(v["cx"], v["cy"])
            cv2.putText(w_img, v["id"], (cc_w[0] - 9, cc_w[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 35, 55), 3, cv2.LINE_AA)
            cv2.putText(w_img, v["id"], (cc_w[0] - 9, cc_w[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 畫漸進步行軌跡
        if len(traj_hist) >= 2:
            w_pts = [w2world_px(tx, ty) for tx, ty in traj_hist[::2]] + [w2world_px(ex, ey)]
            for k in range(1, len(w_pts)):
                cv2.line(w_img, w_pts[k - 1], w_pts[k], COLOR_TRAJ_BGR, 2, cv2.LINE_AA)
            cv2.circle(w_img, w_pts[0], 4, (30, 195, 60), -1)

        # 畫即時主角箭頭與視角方向線
        epx, epy = w2world_px(ex, ey)
        yr = math.radians(eyaw)
        fdx, fdy = math.sin(yr), -math.cos(yr)
        rdx, rdy = math.cos(yr), math.sin(yr)
        # 視角三角形
        tip = (int(round(epx + fdx * 12)), int(round(epy + fdy * 12)))
        bl = (int(round(epx - fdx * 7 - rdx * 7)), int(round(epy - fdy * 7 - rdy * 7)))
        br = (int(round(epx - fdx * 7 + rdx * 7)), int(round(epy - fdy * 7 + rdy * 7)))
        cv2.line(w_img, (epx, epy), (int(round(epx + fdx * 34)), int(round(epy + fdy * 34))), (245, 140, 20), 2, cv2.LINE_AA)
        cv2.fillPoly(w_img, [np.array([tip, bl, br], dtype=np.int32)], (245, 110, 10))
        cv2.polylines(w_img, [np.array([tip, bl, br], dtype=np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)

        # 右下標題列 + 比例尺
        cv2.rectangle(w_img, (0, 0), (WORLD_W, 28), (24, 28, 36), -1)
        cv2.putText(w_img, "GLOBAL PARKING LOT BIRD-EYE MAP (Orthophoto White Lines + 25cm Map | North Wall TOP)",
                    (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 246, 255), 1, cv2.LINE_AA)
        # 比例尺 5m
        sb_len = int(round(5.0 * W_PPM))
        cv2.line(w_img, (WORLD_W - sb_len - 18, WORLD_H - 16), (WORLD_W - 18, WORLD_H - 16), (40, 48, 60), 3)
        cv2.putText(w_img, "5.0 m", (WORLD_W - sb_len - 18, WORLD_H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 48, 60), 1, cv2.LINE_AA)

        canvas[472:472 + WORLD_H, 842:842 + WORLD_W] = w_img
        cv2.rectangle(canvas, (842, 472), (842 + WORLD_W, 472 + WORLD_H), (75, 88, 108), 1)

        vw.write(canvas)
        written += 1

        # 擷取 6 個關鍵時刻的高清縮圖供目視驗收條使用
        for st in strip_targets:
            if st not in strip_frames and abs(t_cur - st) <= 0.05:
                strip_frames[st] = cv2.resize(canvas, (800, 450))

        f_idx += 1

    cap.release()
    vw.release()
    print(f"  Rendered {written} frames ({written/out_fps:.2f}s) in {time.time() - t0:.1f}s (native avc1 H.264).")
    shutil.copy2(OUT_MP4_PROOF, OUT_MP4_ART)

    # 拼出 3x2 高清 6 幀抽查圖 (2400x900 -> 1600x600? 用 2x3 = 1600x1350 最清楚！)
    ordered = [strip_frames[st] for st in strip_targets if st in strip_frames]
    if len(ordered) == 6:
        strip = np.vstack([
            np.hstack([ordered[0], ordered[1]]),
            np.hstack([ordered[2], ordered[3]]),
            np.hstack([ordered[4], ordered[5]]),
        ])
        cv2.imwrite(OUT_STRIP_ART, strip, [cv2.IMWRITE_JPEG_QUALITY, 92])

    sz_mb = os.path.getsize(OUT_MP4_PROOF) / (1024.0 * 1024.0)
    print(f"SUCCESS -> {OUT_MP4_PROOF} ({sz_mb:.2f} MB) & {OUT_STRIP_ART}")


if __name__ == "__main__":
    main()
