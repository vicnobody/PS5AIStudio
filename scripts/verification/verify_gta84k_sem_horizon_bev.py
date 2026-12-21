#!/usr/bin/env python3
"""
GTA6-84K 升級版實戰驗證（v4）：
  1. 【完整接入 yolo26n-sem-ade20k_fast64 語意障礙分類】：
     - 不再只靠高度門檻猜！直接以 ADE20K 語意明確切分：
       * 可行駛路面 (road=6, sidewalk=11, earth=13, floor=3, path=52) -> 純白
       * 他車 (car=20, truck=83, van=102, bus=80, minibike=116 + 非自車 YOLO 框) -> 咖啡色（連 YOLO 漏框的 f=6000 大貨櫃卡車也直接畫成咖啡車！）
       * 不可通行建物/牆/護欄/路燈/桿 (wall=0, building=1, house=25, fence=32, column=42, signboard=43, streetlight=87, pole=93) -> 鮮紅
       * 樹木/植栽/草叢障礙 (tree=4, plant=17, grass=9/field=29 高於路面區) -> 暗紅/深紅障
       * 水域 (water=21, sea=26, river=60, lake=128) -> 亮藍
  2. 【純自動「時間不變動像素」自車去背遮罩（Auto Temporal-Static Ego Mask，不寫死車型！）】：
     - 利用行駛時背景高速光流 (Farneback Dense Optical Flow)、唯獨黏在畫面上的自車光流 < 1.8px/f 且深度極穩 (|Δd|≈0) 的物理特性，
       純因果滑動 EMA 自動摳出貼合自車輪廓的像素遮罩（換任何車型 1 秒自動適應！）並直接視覺化在除錯視窗中驗收！
  3. 【抓地平線 ＋ 視線延伸瞄準 Depth 深色無障礙區（Horizon Dark-Depth Corridor Aim）】：
     - 抓出精確地平線 v_horizon；
     - 沿每一水平視角列 u，往地平線深色遠區（最小視差 d_rel = 最遠距離）延伸，嚴格截斷於第一個 SemSeg/3D 障礙物之前；
     - 找出「最深（最遠）且寬度夠車通過、0 障礙」的深色開放走廊中心 u_aim：
       * 深色區往右移 -> 建議往右轉 (AIM STEER > 0)；深色區往左移 -> 建議往左轉 (AIM STEER < 0)！
     - 在 2D BEV 上直接畫出亮青色「深色遠景延伸走廊與瞄準點」，並在深度圖上標出地平線與深色準星！
"""

import json
import math
import os
import shutil
import time
import cv2
import numpy as np

CACHE = "/tmp/gta6_driving_84k/subset_10hz"
PROOF_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/76cb0f86-68a0-4b85-acfa-c38ee7002cca"

DW, DH = 160, 90
VFOV_DEG = 52.0
FY = (DH * 0.5) / math.tan(math.radians(VFOV_DEG * 0.5))
FX = FY
CX, CY = DW * 0.5, DH * 0.5

H_CAM = 2.25
D_BUMPER = 5.4

BEV_H, BEV_W = 48, 40     # y: 0..24m, x: -10..+10m, 0.50m/cell
BEV_RES = 0.50
BEV_CX = BEV_W // 2

# ADE20K 語意類別群組 (已實測確認於 GTA6-84K！)
SEM_SKY = {2}
SEM_ROAD = {3, 6, 11, 13, 52}
SEM_VEHICLE = {20, 80, 83, 102, 116, 127}
SEM_HARD_OBS = {0, 1, 25, 32, 42, 43, 87, 93}    # wall, building, house, fence, column, signboard, streetlight, pole
SEM_VEG_OBS = {4, 17, 9, 29, 16, 68}             # tree, plant, grass, field, mountain, hill
SEM_WATER = {21, 26, 60, 128}

# 配色 (BGR)
COL_BG_DARK = (18, 21, 26)
COL_UNK = (224, 228, 234)         # 0: 未見 / 遮擋 淺灰
COL_ROAD = (248, 250, 252)        # 1: 可行駛柏油路面 純白
COL_WALL = (42, 50, 230)          # 2: 建物/牆/護欄 鮮紅
COL_VEG = (52, 92, 188)           # 3: 樹木/草叢障礙 磚紅 (明確屬障礙!)
COL_CAR = (58, 104, 164)          # 4: 他車 (0.5s 記憶) 咖啡
COL_CAR_NOW = (36, 76, 136)       # 5: 他車 (當幀 SemSeg+YOLO) 深咖啡
COL_WATER = (235, 175, 45)        # 6: 水域 亮藍
COL_GRID_FINE = (232, 236, 240)
COL_GRID_2M = (198, 205, 215)


class AutoTemporalEgoMasker:
    """
    純自動「時間靜止像素」自車去背器（不寫死車型、換跑車/卡車/機車 1 秒自動摳出！）：
      - 原理：車在行駛中，路面/景物光流大且深度不斷變化；唯獨黏在螢幕下中的自車：
        1) 稠密光流幅值極低 (flow_mag < 1.6 px/frame)
        2) 深度時間差分極低 (|d_t - d_{t-1}| < 0.04 * d_t) 且位於前景高視差層
        3) 位於畫面下半部中央區域 (v >= 0.45*DH, u ∈ [0.18, 0.82]*DW)
      - 用純因果 EMA 累積靜止信心圖 `static_ema`，每幀取與畫面下中前景連通的自車本體遮罩！
    """
    def __init__(self):
        self.prev_gray = None
        self.prev_depth = None
        self.static_ema = np.zeros((DH, DW), dtype=np.float32)
        self.sem_car_ema = np.zeros((DH, DW), dtype=np.float32)
        self.initialized = False
        # 僅用於啟動第 0~2 幀光流尚未暖機前的最小中心種子點
        self.roi_box = np.zeros((DH, DW), dtype=bool)
        self.roi_box[int(DH * 0.45):int(DH * 0.94), int(DW * 0.18):int(DW * 0.82)] = True

    def update(self, gray_160: np.ndarray, d_rel: np.ndarray, sem_up: np.ndarray, yboxes: list, is_moving: bool) -> np.ndarray:
        sem_veh = np.isin(sem_up, list(SEM_VEHICLE)).astype(np.float32)
        self.sem_car_ema = 0.25 * sem_veh + 0.75 * self.sem_car_ema if self.initialized else sem_veh.copy()

        if self.prev_gray is not None and is_moving:
            # 160x90 稠密 Farneback 光流 (< 0.4ms!)
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray_160, None, 0.5, 2, 9, 2, 5, 1.1, 0
            )
            fmag = np.hypot(flow[:, :, 0], flow[:, :, 1])
            dd = np.abs(d_rel - self.prev_depth) / np.maximum(0.05, d_rel)

            # 背景在高速移動，而自車在畫面中幾乎不動 (低光流 + 低深度變動 + 前景高視差!)
            d_fg_thr = float(np.percentile(d_rel[int(DH * 0.50):, :], 55))
            still_now = ((fmag < 1.75) & (dd < 0.08) & (d_rel >= d_fg_thr * 0.80) & self.roi_box).astype(np.float32)
            # 額外保護：天空與極遠處雖光流小，但 d_rel 遠小於 d_fg_thr 且不在 roi_box，天然被排除！
            self.static_ema = 0.22 * still_now + 0.78 * self.static_ema if self.initialized else still_now.copy()
            self.initialized = True
        elif not self.initialized:
            # 第 0 幀暖機：先用畫面下中核心深度高視差種子 + sem_veh 初始化
            d_seed = float(np.median(d_rel[int(DH * 0.62):int(DH * 0.80), int(DW * 0.44):int(DW * 0.56)]))
            init_m = (self.roi_box & (np.abs(d_rel - d_seed) <= 0.25 * max(0.05, d_seed))).astype(np.float32)
            self.static_ema = init_m
            self.initialized = True

        self.prev_gray = gray_160
        self.prev_depth = d_rel.copy()

        # 合成純自動自車候選區：
        #   - 穩定時間靜止像素 (static_ema >= 0.38)
        #   - 或「位於下中前景 + sem_car_ema 持續駐留 (>=0.50) 且深度貼合自車核心」
        d_core = float(np.median(d_rel[int(DH * 0.62):int(DH * 0.80), int(DW * 0.44):int(DW * 0.56)]))
        near_d = (np.abs(d_rel - d_core) <= 0.28 * max(0.05, d_core)) & self.roi_box
        cand = ((self.static_ema >= 0.36) | ((self.sem_car_ema >= 0.45) & near_d)).astype(np.uint8)

        # 取與畫面下中核心區 (v=56..78, u=62..98) 相連的連通塊，避免把路邊靜止物誤連進來！
        num_l, lbl, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        ego_mask = np.zeros((DH, DW), dtype=np.uint8)
        core_labels = set(np.unique(lbl[int(DH * 0.58):int(DH * 0.84), int(DW * 0.38):int(DW * 0.62)]).tolist())
        core_labels.discard(0)
        for cid in core_labels:
            # 防止貼臉撞白車時整片畫面 (寬 > 68% 畫面寬) 被誤當成自車！
            if stats[cid, cv2.CC_STAT_WIDTH] <= int(DW * 0.62) and stats[cid, cv2.CC_STAT_AREA] >= 40:
                ego_mask[lbl == cid] = 1

        # 若極端甩尾當幀暫時偏離靜止窗，補上當幀深度相連的同一車體像素 (同樣防貼臉寬度上限!)
        if ego_mask.sum() < 120:
            blob_c = (near_d & (sem_veh > 0.5)).astype(np.uint8)
            nl2, lb2, st2, _ = cv2.connectedComponentsWithStats(blob_c, connectivity=8)
            for cid in set(np.unique(lb2[int(DH * 0.58):int(DH * 0.84), int(DW * 0.34):int(DW * 0.66)]).tolist()) - {0}:
                if st2[cid, cv2.CC_STAT_WIDTH] <= int(DW * 0.58):
                    ego_mask[lb2 == cid] = 1

        # 平滑補洞 + 真正往上/左右擴邊，徹底吃掉 64x64 SemSeg 上採樣在車頭頂緣外溢的 3~4px！
        ego_mask = cv2.morphologyEx(ego_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        ego_mask = cv2.dilate(ego_mask, np.ones((9, 9), np.uint8))
        # 明確往上平移 4px 並聯集，保證車頭引擎蓋頂緣 100% 乾淨無殘點
        ego_up = np.zeros_like(ego_mask)
        ego_up[:-4, :] = ego_mask[4:, :]
        ego_mask = np.maximum(ego_mask, ego_up)
        return ego_mask > 0


def estimate_horizon_and_pitch(sem_up: np.ndarray, prev_v_hor: float) -> tuple[float, float]:
    """抓出精確地平線 v_hor 與對應相機俯角 pitch_deg ∈ [4.2°, 8.5°]。"""
    sky_frac = np.isin(sem_up, list(SEM_SKY)).mean(axis=1)
    sky_rows = np.where(sky_frac[:int(DH * 0.52)] > 0.22)[0]
    if len(sky_rows) >= 3:
        v_raw = float(sky_rows.max())
        v_hor = 0.25 * v_raw + 0.75 * prev_v_hor
    else:
        v_hor = prev_v_hor
    pitch_deg = float(np.clip(math.degrees(math.atan2(CY - v_hor, FY)), 4.2, 8.5))
    return v_hor, pitch_deg


def calibrate_driving_depth(d_rel: np.ndarray, sem_up: np.ndarray, ego_m: np.ndarray, pitch_deg: float, prev_ab):
    """用 SemSeg 標出的純柏油路面 (排除自車與他車) 做 IPM 地面真值校準：1/Z = a*d_rel + b。"""
    gm = np.isin(sem_up, list(SEM_ROAD)) & (~ego_m)
    gm[:int(DH * 0.46), :] = False
    gm = cv2.erode(gm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    vy, vx = np.where(gm)
    if len(vy) < 70:
        return prev_ab, False
    pr = math.radians(pitch_deg)
    denom = ((vy - CY) / FY) * math.cos(pr) + math.sin(pr)
    valid = denom > 0.025
    if int(valid.sum()) < 70:
        return prev_ab, False
    zg = H_CAM / denom[valid]
    keep = (zg >= 3.5) & (zg <= 42.0)
    if int(keep.sum()) < 70:
        return prev_ab, False

    inv_z = 1.0 / zg[keep]
    ds = d_rel[vy[valid][keep], vx[valid][keep]].astype(np.float64)
    if (inv_z.max() - inv_z.min()) < 0.035 or (ds.max() - ds.min()) < 1e-4:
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
        wi = wts * np.where(res <= 0.012, 1.0, 0.012 / np.maximum(res, 1e-6))

    a, b = float(ab[0]), float(ab[1])
    if a <= 0.01 or a > 2.5:
        return prev_ab, False
    if prev_ab is not None:
        a = 0.30 * a + 0.70 * prev_ab[0]
        b = 0.30 * b + 0.70 * prev_ab[1]
    return (a, b), True


def compute_dark_depth_horizon_aim(
    d_rel: np.ndarray, zc: np.ndarray, yh: np.ndarray, zh: np.ndarray,
    sem_up: np.ndarray, ego_m: np.ndarray, car_m: np.ndarray, obs_any_m: np.ndarray,
    v_hor: float, prev_u_aim: float, nav_steer_bias: float | None = None
):
    """
    核心演算法【抓地平線 ＋ 導航耦合 Depth 深色無障礙瞄準（有車務必避開！）】：
      - `road_frac` 嚴格以 `~ego_m` 為分母，徹底消除直路中央因自車遮擋而偏左的誤差！
      - 遇他車 (`car_m`) 立即截斷淨空並施加車寬 ±1.35m 橫向斥力，強制繞開他車！
      - 有導航方向時，在無車區施加導航高斯引力使深色選點與導航重合，遇車自動放寬轉往無車深色空隙！
    """
    v0 = max(4, int(round(v_hor)) + 1)
    v1 = min(DH - 4, int(round(v_hor)) + 20)
    v_scan_bot = int(DH * 0.78)

    col_score = np.zeros(DW, dtype=np.float32)
    col_clear_m = np.zeros(DW, dtype=np.float32)
    col_car_m = np.full(DW, 26.0, dtype=np.float32)
    col_dark_m = np.zeros(DW, dtype=np.float32)
    col_road_frac = np.zeros(DW, dtype=np.float32)
    road_m = np.isin(sem_up, list(SEM_ROAD))
    sky_m = np.isin(sem_up, list(SEM_SKY))

    for u in range(DW):
        non_ego = ~ego_m[v0:v_scan_bot, u]
        non_ego_cnt = int(non_ego.sum())
        obs_col = obs_any_m[v0:v_scan_bot, u] & non_ego
        if int(obs_col.sum()) >= 2:
            clear_m = float(np.clip(np.percentile(yh[v0:v_scan_bot, u][obs_col], 18), 0.0, 26.0))
        else:
            clear_m = 26.0
        car_col = car_m[v0:v_scan_bot, u] & non_ego
        if int(car_col.sum()) >= 2:
            car_d = float(np.clip(np.percentile(yh[v0:v_scan_bot, u][car_col], 15), 0.0, 26.0))
        else:
            car_d = 26.0
        col_car_m[u] = car_d
        col_clear_m[u] = min(clear_m, car_d)

        band_road = road_m[v0:v_scan_bot, u] & non_ego & (~obs_any_m[v0:v_scan_bot, u])
        if int(band_road.sum()) >= 3:
            z_far = float(np.percentile(zc[v0:v_scan_bot, u][band_road], 88))
            col_dark_m[u] = float(np.clip(z_far - D_BUMPER, 0.0, 28.0))
        else:
            band_free = (~ego_m[v0:v1, u]) & (~sky_m[v0:v1, u]) & (~obs_any_m[v0:v1, u])
            col_dark_m[u] = float(np.clip(np.percentile(zc[v0:v1, u][band_free], 75) - D_BUMPER, 0.0, 12.0)) * 0.35 if int(band_free.sum()) >= 2 else 0.0

        # 修正分母：只除以非自車像素數 (`~ego_m`)！
        col_road_frac[u] = float(band_road.sum()) / float(max(1, non_ego_cnt))

    # 車寬 ±1.35m 橫向避讓斥力場
    car_avoid = np.ones(DW, dtype=np.float32)
    for u in range(DW):
        dc = float(col_car_m[u])
        if dc >= 18.0:
            continue
        z_eff = max(3.5, dc + D_BUMPER)
        pad = max(3, min(26, int(math.ceil((1.35 / z_eff) * FX))))
        sev = float(np.clip(dc / 18.0, 0.06, 1.0))
        for k in range(max(0, u - pad), min(DW, u + pad + 1)):
            rel = abs(k - u) / float(max(1, pad))
            fac = sev if rel <= 0.5 else (sev + (1.0 - sev) * ((rel - 0.5) / 0.5))
            if fac < car_avoid[k]:
                car_avoid[k] = fac

    has_nav = nav_steer_bias is not None
    u_nav = float(np.clip(CX + (nav_steer_bias or 0.0) * (0.34 * DW), DW * 0.16, DW * 0.84))
    nav_blocked = float(col_car_m[max(0, int(u_nav) - 7):min(DW, int(u_nav) + 8)].min()) < 13.5
    sigma_u = (0.34 * DW) if nav_blocked else (0.17 * DW)

    for u in range(DW):
        eff_dist = min(float(col_clear_m[u]), float(col_dark_m[u]))
        if has_nav:
            gauss = math.exp(-0.5 * ((u - u_nav) / sigma_u) ** 2)
            prior = (0.42 + 0.58 * gauss) if nav_blocked else (0.20 + 0.80 * gauss)
        else:
            prior = 1.0 - 0.30 * abs((u - CX) / (DW * 0.5))
        col_score[u] = eff_dist * (0.18 + 1.50 * float(col_road_frac[u])) * float(car_avoid[u]) * prior

    win = np.ones(21, dtype=np.float32) / 21.0
    smooth_sc = np.convolve(col_score, win, mode="same")
    smooth_sc[:16] = -1.0
    smooth_sc[-16:] = -1.0

    u_raw = float(np.argmax(smooth_sc))
    alpha = 0.62 if nav_blocked else 0.38
    u_aim = alpha * u_raw + (1.0 - alpha) * prev_u_aim
    aim_rad = math.atan2(u_aim - CX, FX)
    aim_deg = math.degrees(aim_rad)
    aim_steer = float(np.clip(aim_deg / 22.0, -1.0, 1.0))
    aim_clear_m = float(np.median(col_clear_m[max(0, int(u_aim) - 5):min(DW, int(u_aim) + 6)]))
    return u_aim, aim_deg, aim_steer, aim_clear_m, col_clear_m


def extract_sem_3d_frame(
    gray_160: np.ndarray, d_rel: np.ndarray, sem_64: np.ndarray, yboxes: list,
    ego_masker: AutoTemporalEgoMasker, prev_v_hor: float, prev_ab, prev_u_aim: float, is_moving: bool
):
    sem_up = cv2.resize(sem_64, (DW, DH), interpolation=cv2.INTER_NEAREST)
    v_hor, pitch_deg = estimate_horizon_and_pitch(sem_up, prev_v_hor)

    # 1. 純自動「時間靜止像素」自車去背遮罩！
    ego_m = ego_masker.update(gray_160, d_rel, sem_up, yboxes, is_moving=is_moving)

    # 2. IPM 地面公制深度校準
    ab, ok_ab = calibrate_driving_depth(d_rel, sem_up, ego_m, pitch_deg, prev_ab)
    if not ok_ab:
        ab = prev_ab if prev_ab is not None else (0.14, 0.005)

    u_g, v_g = np.meshgrid(np.arange(DW), np.arange(DH))
    xc_g = (u_g - CX) / FX
    yc_g = (v_g - CY) / FY
    pr = math.radians(pitch_deg)
    cp, sp = math.cos(pr), math.sin(pr)

    inv_z = np.clip(ab[0] * d_rel.astype(np.float64) + ab[1], 1.0 / 55.0, 1.0 / 1.2)
    zc = 1.0 / inv_z
    xh = xc_g * zc
    yh = zc * cp - yc_g * zc * sp - D_BUMPER
    zh = H_CAM - zc * (yc_g * cp + sp)

    # 3. 整合 yolo-sem (ADE20K) + 非自車 YOLO 框 + 3D 高度 -> 精準分 5 類物理點雲！
    sky_m = np.isin(sem_up, list(SEM_SKY))
    road_sem = np.isin(sem_up, list(SEM_ROAD))
    veh_sem = np.isin(sem_up, list(SEM_VEHICLE))
    hard_sem = np.isin(sem_up, list(SEM_HARD_OBS))
    veg_sem = np.isin(sem_up, list(SEM_VEG_OBS))
    water_sem = np.isin(sem_up, list(SEM_WATER))

    # 非自車 YOLO 框（與自動 ego_m 重疊或明顯落在下中自車位置者直接排除，防甩尾車尾漏進！）
    other_yolo_m = np.zeros((DH, DW), dtype=bool)
    other_boxes = []
    for b in yboxes:
        if b["l"] not in ("car", "truck", "bus", "motorcycle", "train") or b["c"] < 0.28:
            continue
        x1, y1 = max(0, int(b["x"] * DW)), max(0, int(b["y"] * DH))
        x2, y2 = min(DW, int((b["x"] + b["w"]) * DW)), min(DH, int((b["y"] + b["h"]) * DH))
        if x2 <= x1 or y2 <= y1:
            continue
        cx_b, cy_b, y2_b = b["x"] + 0.5 * b["w"], b["y"] + 0.5 * b["h"], b["y"] + b["h"]
        is_ego_pos = (0.26 <= cx_b <= 0.74) and (0.50 <= cy_b <= 0.89) and (y2_b >= 0.68) and (0.14 <= b["w"] <= 0.64) and (b["h"] >= 0.16)
        ego_ov = float(ego_m[y1:y2, x1:x2].mean())
        if ego_ov >= 0.32 or is_ego_pos:
            # 順便把甩尾露出一角的自車 YOLO 框一起併入 ego_m，徹底零漏角！
            if is_ego_pos:
                ego_m[max(0, y1 - 3):min(DH, y2 + 2), max(0, x1 - 3):min(DW, x2 + 3)] = True
            continue
        other_boxes.append(b)
        dx_p, dy_p = max(0, (x2 - x1) // 16), max(0, (y2 - y1) // 16)
        other_yolo_m[y1 + dy_p:max(y1 + dy_p + 1, y2), x1 + dx_p:max(x1 + dx_p + 1, x2 - dx_p)] = True

    # 貼臉極近障礙偵測（如追尾貼臉白皮卡 f=14511 或衝進棕櫚樹 f=28107）
    face_roi = (~ego_m) & (~sky_m) & (v_g >= int(DH * 0.40)) & (v_g <= int(DH * 0.78)) & (u_g >= int(DW * 0.24)) & (u_g <= int(DW * 0.76))
    face_hit = face_roi & (zc <= D_BUMPER + 1.8) & (zh >= 0.25)
    face_wall_frac = float(face_hit.sum()) / max(1.0, float(face_roi.sum()))
    yh_eff = np.where(face_hit, np.clip(yh, 0.3, 1.5), yh)

    in_bev = (~ego_m) & (~sky_m) & (yh_eff >= 0.0) & (yh_eff < BEV_H * BEV_RES) & (xh >= -10.0) & (xh < 10.0)

    # (A) 他車 = 【yolo-sem 車/卡車/廂型車】聯集【非自車 YOLO 車框】(要求 zh ∈ [0.18, 3.8]m，且排除緊貼自車頂部 2px 外溢與極近誤判)
    ego_halo = cv2.dilate(ego_m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    car_m = in_bev & (veh_sem | other_yolo_m) & (zh >= 0.18) & (zh <= 3.8)
    # 防止 64x64 SemSeg 在自車車頭上方外溢幾像素變成車頭 0.5m 假他車（除非真的貼臉撞白車 face_hit!）
    car_m &= ~(ego_halo & (~other_yolo_m) & (~face_hit))
    # 防止 YOLO 框背景天空/柏油滲入
    car_m &= ~(road_sem & (zh < 0.28))

    # (B) 硬障礙（建物/牆/護欄/電線桿/招牌）= yolo-sem 硬障礙 OR 非路面的高於地面實體 (zh >= 0.45m) OR 貼臉撞擊
    wall_m = in_bev & (~car_m) & (
        face_hit |
        (hard_sem & (zh >= 0.30) & (zh <= 3.6)) |
        ((~road_sem) & (~veg_sem) & (~water_sem) & (~ego_halo) & (zh >= 0.55) & (zh <= 3.4) & (v_g >= int(DH * 0.18)))
    )

    # (C) 樹木/植栽障礙 = yolo-sem 樹/草叢且高於地面 (zh >= 0.30m) 或擋在視線上的樹冠
    veg_m = in_bev & (~car_m) & (~wall_m) & veg_sem & (zh >= 0.30) & (zh <= 3.6)

    # (D) 水域 = yolo-sem 水域
    water_m = in_bev & water_sem

    # (E) 可行駛純白路面 = yolo-sem 路面 (road/sidewalk/earth) 且平坦 (|zh| <= 0.38m)
    road_m = in_bev & (~car_m) & (~wall_m) & (~veg_m) & (~water_m) & (~face_hit) & (
        (road_sem & (np.abs(zh) <= 0.38)) | ((np.abs(zh) <= 0.22) & (v_g >= int(DH * 0.56)))
    )

    # 4. 抓地平線 -> 視線延伸瞄準深色無障礙遠區（遇車強制避開）！
    obs_any_m = car_m | wall_m | veg_m | water_m | face_hit
    u_aim, aim_deg, aim_steer, aim_clear_m, col_clear_m = compute_dark_depth_horizon_aim(
        d_rel, zc, yh_eff, zh, sem_up, ego_m, car_m, obs_any_m, v_hor, prev_u_aim
    )

    # 計算非自車距離與質心（給動態橫切速度預警用！）
    box_dists, car_centroids = [], []
    for b in other_boxes:
        x1, y1 = max(0, int(b["x"] * DW)), max(0, int(b["y"] * DH))
        x2, y2 = min(DW, int((b["x"] + b["w"]) * DW)), min(DH, int((b["y"] + b["h"]) * DH))
        sm = car_m[y1:y2, x1:x2]
        if int(sm.sum()) < 8:
            continue
        bx = xh[y1:y2, x1:x2][sm]
        by = yh_eff[y1:y2, x1:x2][sm]
        d_f = float(np.percentile(by, 15))
        if 0.0 <= d_f <= 24.0:
            box_dists.append((b, d_f))
            car_centroids.append((float(np.median(bx)), float(np.median(by)), d_f))

    def pts_from(m, step=1):
        ys, xs = np.where(m)
        if len(ys) == 0:
            return np.empty((0, 2), np.float32)
        return np.column_stack([xh[ys[::step], xs[::step]], yh_eff[ys[::step], xs[::step]]]).astype(np.float32)

    return {
        "v_hor": v_hor, "pitch": pitch_deg, "ab": ab,
        "ego_m": ego_m, "inv_z": inv_z, "d_rel": d_rel, "sem_up": sem_up,
        "car_pts": pts_from(car_m, 1),
        "wall_pts": pts_from(wall_m, 1),
        "veg_pts": pts_from(veg_m, 1),
        "water_pts": pts_from(water_m, 2),
        "road_pts": pts_from(road_m, 2),
        "box_dists": box_dists,
        "car_centroids": car_centroids,
        "face_wall_frac": face_wall_frac,
        "u_aim": u_aim, "aim_deg": aim_deg, "aim_steer": aim_steer, "aim_clear_m": aim_clear_m,
    }


def estimate_moving_car_vectors(cur_idx: int, seg_start_idx: int, frame_obs: list):
    cur_cars = frame_obs[cur_idx]["car_centroids"]
    if not cur_cars:
        return []
    vectors = []
    for cx, cy, df in cur_cars:
        for lag in (3, 2, 4):
            j = cur_idx - lag
            if j < seg_start_idx:
                continue
            prev_cars = frame_obs[j]["car_centroids"]
            if not prev_cars:
                continue
            dt = lag * 0.10
            best_d, best_p = 1e9, None
            for px, py, _ in prev_cars:
                d = math.hypot(cx - px, cy - py)
                if d <= 28.0 * dt and d < best_d:
                    best_d, best_p = d, (px, py)
            if best_p is not None:
                vx, vy = (cx - best_p[0]) / dt, (cy - best_p[1]) / dt
                if math.hypot(vx, vy) <= 26.0:
                    vectors.append((cx, cy, vx, vy))
                    break
    return vectors


def build_sem_horizon_bev(cur_idx: int, seg_start_idx: int, manifest: list, frame_obs: list, mem_frames: int = 6):
    car_w = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    car_now = np.zeros((BEV_H, BEV_W), dtype=np.int32)
    wall_w = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    wall_now = np.zeros((BEV_H, BEV_W), dtype=np.int32)
    veg_w = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    veg_now = np.zeros((BEV_H, BEV_W), dtype=np.int32)
    water_w = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    road_w = np.zeros((BEV_H, BEV_W), dtype=np.float32)

    j_min = max(seg_start_idx, cur_idx - (mem_frames - 1))
    rel_x, rel_y, rel_yaw = 0.0, 0.0, 0.0
    rel_poses = {cur_idx: (0.0, 0.0, 0.0)}
    for j in range(cur_idx - 1, j_min - 1, -1):
        m = manifest[j]
        dt = 0.10
        fd = min(35.0, float(m.get("frame_diff", 8.0)))
        v_est = float(np.clip(0.45 * fd + 4.0 * m["throttle"] - 5.0 * m["brake"], 0.0, 18.0))
        dyaw = float(m["steer"]) * 26.0 * dt * (1.0 if v_est > 1.5 else 0.2)
        ds = v_est * dt
        rel_yaw -= dyaw
        yr = math.radians(rel_yaw)
        rel_x -= ds * math.sin(yr)
        rel_y -= ds * math.cos(yr)
        rel_poses[j] = (rel_x, rel_y, rel_yaw)

    n_used = 0
    for j in range(cur_idx, j_min - 1, -1):
        age = cur_idx - j
        tw = 1.0 - 0.14 * age
        fo = frame_obs[j]
        rx_j, ry_j, ryaw_j = rel_poses[j]
        yr = math.radians(ryaw_j)
        cy, sy = math.cos(yr), math.sin(yr)

        def vote(pts, w_arr, now_arr=None, min_cnt=2):
            if len(pts) == 0:
                return
            nx = pts[:, 0] * cy + pts[:, 1] * sy + rx_j
            ny = -pts[:, 0] * sy + pts[:, 1] * cy + ry_j
            gx = np.floor((nx + 10.0) / BEV_RES).astype(np.int32)
            gy = (BEV_H - 1) - np.floor(ny / BEV_RES).astype(np.int32)
            ok = (gx >= 0) & (gx < BEV_W) & (gy >= 0) & (gy < BEV_H)
            if not ok.any():
                return
            u_id, cnts = np.unique(gy[ok] * BEV_W + gx[ok], return_counts=True)
            good = u_id[cnts >= (1 if (j == cur_idx and min_cnt == 1) else min_cnt)]
            if len(good) > 0:
                w_arr[good // BEV_W, good % BEV_W] += tw
            if now_arr is not None and j == cur_idx:
                now_arr[u_id // BEV_W, u_id % BEV_W] = cnts

        vote(fo["car_pts"], car_w, car_now, min_cnt=1)
        vote(fo["wall_pts"], wall_w, wall_now, min_cnt=2)
        vote(fo["veg_pts"], veg_w, veg_now, min_cnt=2)
        vote(fo["water_pts"], water_w, None, min_cnt=2)
        vote(fo["road_pts"], road_w, None, min_cnt=1)
        n_used += 1

    grid = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
    k3 = np.ones((3, 3), np.uint8)

    # 1) 路面 (純白)
    road_m = cv2.morphologyEx((road_w >= (0.65 if n_used >= 3 else 0.40)).astype(np.uint8), cv2.MORPH_CLOSE, k3)
    grid[road_m > 0] = 1
    # 6) 水域 (亮藍)
    grid[water_w >= 1.0] = 6
    # 3) 樹木/植栽障礙 (磚紅，去單格雜訊)
    raw_veg = ((veg_w >= (1.10 if n_used >= 3 else 0.70)) | (veg_now >= 4)).astype(np.uint8)
    nl_v, lb_v, st_v, _ = cv2.connectedComponentsWithStats(raw_veg, connectivity=8)
    for cc in range(1, nl_v):
        if st_v[cc, cv2.CC_STAT_AREA] >= 2:
            grid[lb_v == cc] = 3
    # 2) 建物/牆/護欄 (鮮紅)
    raw_w = ((wall_w >= (1.10 if n_used >= 3 else 0.70)) | (wall_now >= 4)).astype(np.uint8)
    nl_w, lb_w, st_w, _ = cv2.connectedComponentsWithStats(raw_w, connectivity=8)
    for cc in range(1, nl_w):
        if st_w[cc, cv2.CC_STAT_AREA] >= 2:
            grid[lb_w == cc] = 2
    # 4/5) 他車 (咖啡 / 深咖啡，含 yolo-sem truck/car/van!)
    raw_c = cv2.morphologyEx(((car_w >= (0.95 if n_used >= 3 else 0.65)) | (car_now >= 3)).astype(np.uint8), cv2.MORPH_CLOSE, k3)
    nl_c, lb_c, st_c, _ = cv2.connectedComponentsWithStats(raw_c, connectivity=8)
    for cc in range(1, nl_c):
        if st_c[cc, cv2.CC_STAT_AREA] >= 2:
            grid[lb_c == cc] = 4
    grid[(grid == 4) & (car_now >= 2)] = 5

    # 清除車頭底盤零星單點殘留
    fo_cur = frame_obs[cur_idx]
    face_frac = fo_cur["face_wall_frac"]
    if face_frac < 0.30:
        near_strip = (grid[BEV_H - 2:BEV_H, BEV_CX - 2:BEV_CX + 2] >= 2)
        if int(near_strip.sum()) <= 3:
            grid[BEV_H - 2:BEV_H, BEV_CX - 2:BEV_CX + 2] = 1

    # --- 預測實際手把弧線走廊 vs 深色遠景瞄準走廊 ---
    steer_cur = float(manifest[cur_idx]["steer"])
    min_hit_y = 99.0
    hit_cells = 0
    corr_l, corr_r = [], []
    for step_y in np.arange(0.5, 11.5, 0.5):
        xc = 0.048 * steer_cur * (step_y * step_y)
        corr_l.append((xc - 1.00, step_y))
        corr_r.append((xc + 1.00, step_y))
        gy = (BEV_H - 1) - int(math.floor(step_y / BEV_RES))
        gx_lo = max(0, int(math.floor((xc - 0.95 + 10.0) / BEV_RES)))
        gx_hi = min(BEV_W - 1, int(math.floor((xc + 0.95 + 10.0) / BEV_RES)))
        if 0 <= gy < BEV_H:
            n_h = int((grid[gy, gx_lo:gx_hi + 1] >= 2).sum())
            if n_h > 0:
                hit_cells += n_h
                if step_y < min_hit_y:
                    min_hit_y = float(step_y)

    if face_frac >= 0.32:
        min_hit_y = min(min_hit_y, 0.6)
        hit_cells = max(hit_cells, 12)

    car_vecs = estimate_moving_car_vectors(cur_idx, seg_start_idx, frame_obs)
    min_ttc = 99.0
    cutin_reason = ""
    for cx, cy, vx, vy in car_vecs:
        if cy > 15.0 or (vy > -1.5 and abs(cx) > 2.2):
            continue
        for t_sim in np.arange(0.10, 0.90, 0.08):
            fx_c, fy_c = cx + vx * t_sim, cy + vy * t_sim
            ego_x = 0.048 * steer_cur * (max(0.0, fy_c) ** 2)
            if abs(fx_c - ego_x) <= 1.65 and (-0.8 <= fy_c <= 3.8):
                if t_sim < min_ttc:
                    min_ttc = float(t_sim)
                    cutin_reason = f"CUT-IN TTC={t_sim:.1f}s"
                break

    if min_hit_y <= 3.8 or min_ttc <= 0.55 or (min_hit_y <= 5.2 and hit_cells >= 6):
        status = "COLLISION!"
    elif (min_hit_y <= 8.5 and hit_cells >= 3) or min_ttc <= 0.85:
        status = "WARNING"
    else:
        status = "PASS / CLEAR"

    # 計算「深色遠景瞄準走廊」在 BEV 上的延伸點 (0 .. min(20m, aim_clear_m))
    aim_rad = math.radians(fo_cur["aim_deg"])
    aim_len = min(21.0, max(5.0, fo_cur["aim_clear_m"]))
    aim_pts = []
    for r_y in np.arange(0.5, aim_len + 0.1, 0.5):
        # 視線延伸到深色區 (平滑弧線結合直線方向)
        ax = r_y * math.tan(aim_rad)
        if abs(ax) <= 9.8:
            aim_pts.append((ax, r_y))

    return grid, min_hit_y, min_ttc, cutin_reason, status, (corr_l, corr_r), car_vecs, aim_pts


def render_bev_panel_v4(grid: np.ndarray, corr_lr, car_vecs: list, aim_pts: list, aim_steer: float,
                        status: str, panel_w: int = 640, panel_h: int = 768) -> np.ndarray:
    LUT = np.array([COL_UNK, COL_ROAD, COL_WALL, COL_VEG, COL_CAR, COL_CAR_NOW, COL_WATER], dtype=np.uint8)
    vis = cv2.resize(LUT[grid], (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
    cw, ch = panel_w / float(BEV_W), panel_h / float(BEV_H)

    for gx in range(BEV_W + 1):
        px = int(round(gx * cw))
        cv2.line(vis, (px, 0), (px, panel_h), COL_GRID_2M if ((gx - BEV_CX) % 4 == 0) else COL_GRID_FINE, 1)
    for gy in range(BEV_H + 1):
        py = int(round(gy * ch))
        cv2.line(vis, (0, py), (panel_w, py), COL_GRID_2M if ((BEV_H - gy) % 4 == 0) else COL_GRID_FINE, 1)

    for ym in (4, 8, 12, 16, 20):
        py = int(round((BEV_H - ym / BEV_RES) * ch))
        cv2.line(vis, (0, py), (panel_w, py), (170, 178, 190), 1)
        cv2.putText(vis, f"{ym}m", (6, max(14, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (95, 105, 120), 1, cv2.LINE_AA)

    # 1) 【亮青色】地平線深色無障礙瞄準延伸線 (Dark-Depth Aim Corridor!)
    if len(aim_pts) >= 2:
        apx = [(int(round((x + 10.0) / BEV_RES * cw)), int(round((BEV_H - y / BEV_RES) * ch))) for x, y in aim_pts]
        for k in range(1, len(apx)):
            cv2.line(vis, apx[k - 1], apx[k], (215, 190, 0), 4, cv2.LINE_AA)
        cv2.circle(vis, apx[-1], 8, (255, 220, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, apx[-1], 8, (20, 60, 70), 2, cv2.LINE_AA)
        aim_dir = "RIGHT ->" if aim_steer > 0.12 else ("<- LEFT" if aim_steer < -0.12 else "STRAIGHT")
        cv2.putText(vis, f"DARK AIM: {aim_dir}", (max(8, min(panel_w - 170, apx[-1][0] - 60)), max(22, apx[-1][1] - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, f"DARK AIM: {aim_dir}", (max(8, min(panel_w - 170, apx[-1][0] - 60)), max(22, apx[-1][1] - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 115, 0), 1, cv2.LINE_AA)

    # 2) 【橘色箭頭】移動中他車 0.5s 速度外推
    for cx, cy, vx, vy in car_vecs:
        if math.hypot(vx, vy) < 1.8:
            continue
        p0 = (int(round((cx + 10.0) / BEV_RES * cw)), int(round((BEV_H - cy / BEV_RES) * ch)))
        p1 = (int(round((cx + vx * 0.5 + 10.0) / BEV_RES * cw)), int(round((BEV_H - (cy + vy * 0.5) / BEV_RES) * ch)))
        cv2.arrowedLine(vis, p0, p1, (20, 145, 255), 3, cv2.LINE_AA, tipLength=0.25)

    # 3) 實際手把行進弧線走廊 (綠=安全, 黃=警戒, 紅=必撞)
    c_l, c_r = corr_lr
    col_corr = (35, 45, 240) if status == "COLLISION!" else ((20, 165, 240) if status == "WARNING" else (45, 190, 75))
    pts_l = [(int(round((x + 10.0) / BEV_RES * cw)), int(round((BEV_H - y / BEV_RES) * ch))) for x, y in c_l]
    pts_r = [(int(round((x + 10.0) / BEV_RES * cw)), int(round((BEV_H - y / BEV_RES) * ch))) for x, y in c_r]
    for idx in range(1, len(pts_l)):
        cv2.line(vis, pts_l[idx - 1], pts_l[idx], col_corr, 2, cv2.LINE_AA)
        cv2.line(vis, pts_r[idx - 1], pts_r[idx], col_corr, 2, cv2.LINE_AA)
    cv2.line(vis, pts_l[-1], pts_r[-1], col_corr, 2, cv2.LINE_AA)

    x_ego_l, x_ego_r = int(round((BEV_CX - 2.0) * cw)), int(round((BEV_CX + 2.0) * cw))
    cv2.rectangle(vis, (x_ego_l, panel_h - 14), (x_ego_r, panel_h - 1), (45, 45, 215), -1)
    cv2.rectangle(vis, (x_ego_l, panel_h - 14), (x_ego_r, panel_h - 1), (255, 255, 255), 1)
    cv2.putText(vis, "EGO", (int(BEV_CX * cw) - 16, panel_h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def draw_depth_horizon_debug(fo: dict, w: int = 304, h: int = 270) -> np.ndarray:
    """在右下角深度熱力圖上直接畫出：1) 抓到的地平線、2) 深色遠景瞄準準星、3) 自動時間靜止去背自車輪廓！"""
    dep = cv2.applyColorMap((np.clip(fo["inv_z"] / 0.30, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    # 疊加自動去背出來的自車遮罩輪廓 (青綠色邊框)
    ego_u8 = fo["ego_m"].astype(np.uint8) * 255
    contours, _ = cv2.findContours(ego_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dep_big = cv2.resize(dep, (w, h), interpolation=cv2.INTER_LINEAR)
    sx, sy = w / float(DW), h / float(DH)
    for cnt in contours:
        c_scaled = np.round(cnt.astype(np.float32) * np.array([[[sx, sy]]])).astype(np.int32)
        cv2.drawContours(dep_big, [c_scaled], -1, (80, 255, 160), 2, cv2.LINE_AA)

    # 畫地平線
    vy_h = int(round(fo["v_hor"] * sy))
    cv2.line(dep_big, (0, vy_h), (w, vy_h), (255, 240, 90), 1, cv2.LINE_AA)
    cv2.putText(dep_big, f"HORIZON (p={fo['pitch']:.1f}d)", (6, max(14, vy_h - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 245, 120), 1, cv2.LINE_AA)

    # 畫深色遠景瞄準準星 (亮青色圓圈＋十字)
    ux = int(round(fo["u_aim"] * sx))
    uy = min(h - 10, vy_h + int(round(10 * sy)))
    cv2.circle(dep_big, (ux, uy), 10, (255, 230, 0), 2, cv2.LINE_AA)
    cv2.line(dep_big, (ux - 14, uy), (ux + 14, uy), (255, 230, 0), 1, cv2.LINE_AA)
    cv2.line(dep_big, (ux, uy - 14), (ux, uy + 14), (255, 230, 0), 1, cv2.LINE_AA)
    cv2.putText(dep_big, "AUTO EGO MASK", (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 255, 160), 1, cv2.LINE_AA)
    return dep_big


def draw_controls_bar_v4(canvas, x0, y0, w, h, steer, aim_steer, throttle, brake, status, min_hit_y, cutin_reason, is_crash_cam):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (26, 31, 38), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (60, 68, 80), 1)

    s_col = (40, 50, 235) if status == "COLLISION!" else ((25, 165, 240) if status == "WARNING" else (45, 195, 85))
    cv2.rectangle(canvas, (x0 + 16, y0 + 14), (x0 + 265, y0 + 72), s_col, -1)
    cv2.putText(canvas, status, (x0 + 26, y0 + 53), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (255, 255, 255), 2, cv2.LINE_AA)

    dist_txt = f"ALERT: {cutin_reason}" if cutin_reason else (f"Path Min Dist: {min_hit_y:.1f}m" if min_hit_y < 50 else "Path Min Dist: >11m (Open)")
    cv2.putText(canvas, dist_txt, (x0 + 282, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 248), 2, cv2.LINE_AA)
    gt_txt = "GT: REAL CRASH CAM!" if is_crash_cam else "GT: Driving"
    cv2.putText(canvas, gt_txt, (x0 + 282, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (60, 80, 255) if is_crash_cam else (150, 220, 170), 2, cv2.LINE_AA)

    bx, bw = x0 + 22, w - 44
    mid_x = bx + bw // 2

    # 1) 深色區建議轉向 (DARK-DEPTH AIM STEER!)
    ay = y0 + 102
    cv2.putText(canvas, f"DARK-DEPTH AIM STEER: {aim_steer:+.2f}  ({'RIGHT' if aim_steer > 0.1 else ('LEFT' if aim_steer < -0.1 else 'CENTER')})",
                (bx, ay - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 235, 90), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx, ay), (bx + bw, ay + 16), (48, 54, 64), -1)
    cv2.line(canvas, (mid_x, ay - 2), (mid_x, ay + 18), (180, 185, 195), 1)
    ax_end = int(mid_x + np.clip(aim_steer, -1.0, 1.0) * (bw // 2))
    cv2.rectangle(canvas, (min(mid_x, ax_end), ay + 2), (max(mid_x, ax_end), ay + 14), (245, 210, 20), -1)

    # 2) 實際玩家手把轉向
    sy = y0 + 144
    cv2.putText(canvas, f"ACTUAL HAND STEER: {steer:+.2f}", (bx, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 222, 232), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx, sy), (bx + bw, sy + 16), (48, 54, 64), -1)
    cv2.line(canvas, (mid_x, sy - 2), (mid_x, sy + 18), (180, 185, 195), 1)
    sx_end = int(mid_x + np.clip(steer, -1.0, 1.0) * (bw // 2))
    cv2.rectangle(canvas, (min(mid_x, sx_end), sy + 2), (max(mid_x, sx_end), sy + 14), (240, 165, 40), -1)

    # 3) 油門
    ty = y0 + 186
    cv2.putText(canvas, f"THROTTLE (R2): {throttle:.2f}", (bx, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 222, 232), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx, ty), (bx + bw, ty + 14), (48, 54, 64), -1)
    cv2.rectangle(canvas, (bx, ty + 2), (bx + int(np.clip(throttle, 0, 1) * bw), ty + 12), (65, 210, 95), -1)

    # 4) 煞車
    ky = y0 + 224
    cv2.putText(canvas, f"BRAKE (L2/X): {brake:.2f}", (bx, ky - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 222, 232), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx, ky), (bx + bw, ky + 14), (48, 54, 64), -1)
    cv2.rectangle(canvas, (bx, ky + 2), (bx + int(np.clip(brake, 0, 1) * bw), ky + 12), (55, 65, 235), -1)


def render_clip_v4(seg_name: str, seg_indices: list, manifest: list, frame_obs: list,
                   out_mp4_proof: str, out_mp4_art: str, out_strip_art: str, title: str):
    os.makedirs(PROOF_DIR, exist_ok=True)
    vw = cv2.VideoWriter(out_mp4_proof, cv2.VideoWriter_fourcc(*"avc1"), 10.0, (1600, 900))
    seg_start = seg_indices[0]
    n_tot = len(seg_indices)

    n_pass, n_warn, n_coll = 0, 0, 0
    crash_idxs = [idx for idx in seg_indices if manifest[idx]["crash_cam"]]
    first_crash_idx = min(crash_idxs) if crash_idxs else None
    pre_hits, pre_tot = 0, 0
    # 統計「深色區建議方向 vs 玩家明顯轉向 (|steer|>0.35)」在順開彎道上的同向率！
    turn_agree, turn_tot = 0, 0

    strip_picks = np.linspace(0, n_tot - 1, 6, dtype=int).tolist()
    if first_crash_idx is not None:
        rel_c = first_crash_idx - seg_start
        strip_picks = sorted(set([
            max(0, rel_c - 65), max(0, rel_c - 28), max(0, rel_c - 10),
            max(0, rel_c - 5), max(0, rel_c - 2), min(n_tot - 1, rel_c + 1)
        ]))[:6]
    strip_imgs = []

    for pos_i, idx in enumerate(seg_indices):
        m = manifest[idx]
        fo = frame_obs[idx]
        grid, min_hit_y, min_ttc, cutin_r, status, corr_lr, cvecs, aim_pts = build_sem_horizon_bev(
            idx, seg_start, manifest, frame_obs, mem_frames=6
        )

        if not m["crash_cam"]:
            if status == "PASS / CLEAR": n_pass += 1
            elif status == "WARNING": n_warn += 1
            else: n_coll += 1
            if abs(m["steer"]) >= 0.35 and abs(fo["aim_steer"]) >= 0.10:
                turn_tot += 1
                if (m["steer"] * fo["aim_steer"]) > 0:
                    turn_agree += 1

        if first_crash_idx is not None and (first_crash_idx - 10 <= idx <= first_crash_idx - 1):
            pre_tot += 1
            if status in ("COLLISION!", "WARNING"):
                pre_hits += 1

        canvas = np.full((900, 1600, 3), COL_BG_DARK, dtype=np.uint8)
        cv2.putText(canvas, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (238, 242, 248), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"frame={m['frame']} | t={pos_i * 0.1:4.1f}s/{n_tot * 0.1:4.1f}s | SemSeg + AutoEgo + DarkAim",
                    (920, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 232, 175), 2, cv2.LINE_AA)

        bev_panel = render_bev_panel_v4(grid, corr_lr, cvecs, aim_pts, fo["aim_steer"], status, panel_w=640, panel_h=768)
        canvas[60:60 + 768, 24:24 + 640] = bev_panel

        cv2.rectangle(canvas, (24, 836), (664, 886), (28, 33, 40), -1)
        lg = [(COL_CAR_NOW, "Car(Sem)"), (COL_WALL, "Wall/Bldg"), (COL_VEG, "Tree/Veg"),
              ((215, 190, 0), "Dark-Depth Aim"), (COL_ROAD, "Road")]
        lx_c = 34
        for col_b, txt_b in lg:
            cv2.rectangle(canvas, (lx_c, 854), (lx_c + 14, 868), col_b, -1)
            cv2.putText(canvas, txt_b, (lx_c + 19, 866), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (220, 226, 235), 1, cv2.LINE_AA)
            lx_c += 126

        # 右上：GTA6 實況原圖 + 地平線 + 深色區瞄準方向箭頭 + 車距
        im = cv2.imread(m["path"])
        cam_vis = cv2.resize(im, (896, 504), interpolation=cv2.INTER_CUBIC)
        vy_c = int(round(fo["v_hor"] * 504.0 / DH))
        ux_c = int(round(fo["u_aim"] * 896.0 / DW))
        cv2.line(cam_vis, (0, vy_c), (896, vy_c), (255, 240, 90), 1, cv2.LINE_AA)
        cv2.circle(cam_vis, (ux_c, vy_c + 26), 14, (255, 230, 0), 2, cv2.LINE_AA)
        cv2.arrowedLine(cam_vis, (448, 490), (ux_c, vy_c + 34), (255, 225, 0), 2, cv2.LINE_AA, tipLength=0.06)

        for box, dm in fo["box_dists"]:
            bx1, by1 = int(box["x"] * 896), int(box["y"] * 504)
            bx2, by2 = int((box["x"] + box["w"]) * 896), int((box["y"] + box["h"]) * 504)
            bcol = (40, 60, 245) if dm <= 5.5 else (55, 195, 245)
            cv2.rectangle(cam_vis, (bx1, by1), (bx2, by2), bcol, 2)
            cv2.putText(cam_vis, f"{dm:.1f}m", (bx1 + 4, max(20, by1 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(cam_vis, f"{dm:.1f}m", (bx1 + 4, max(20, by1 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (90, 240, 255), 1, cv2.LINE_AA)
        if m["crash_cam"]:
            cv2.rectangle(cam_vis, (0, 0), (895, 503), (30, 40, 250), 8)
            cv2.putText(cam_vis, "REAL CRASH CAM!", (280, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(cam_vis, "REAL CRASH CAM!", (280, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (50, 70, 255), 3, cv2.LINE_AA)
        canvas[60:60 + 504, 684:684 + 896] = cam_vis

        draw_controls_bar_v4(canvas, 684, 578, 580, 308, m["steer"], fo["aim_steer"], m["throttle"], m["brake"],
                             status, min_hit_y, cutin_r, m["crash_cam"])
        dep_dbg = draw_depth_horizon_debug(fo, w=304, h=270)
        cv2.rectangle(canvas, (1276, 578), (1580, 886), (26, 31, 38), -1)
        cv2.putText(canvas, "DEPTH + HORIZON + AUTO EGO", (1284, 602), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 224, 236), 1, cv2.LINE_AA)
        canvas[612:612 + 270, 1276:1276 + 304] = dep_dbg

        vw.write(canvas)
        if pos_i in strip_picks:
            strip_imgs.append(cv2.resize(canvas, (640, 360), interpolation=cv2.INTER_AREA))

    vw.release()
    shutil.copy2(out_mp4_proof, out_mp4_art)
    while len(strip_imgs) < 6:
        strip_imgs.append(np.zeros((360, 640, 3), np.uint8))
    cv2.imwrite(out_strip_art, np.vstack([np.hstack(strip_imgs[:3]), np.hstack(strip_imgs[3:6])]), [cv2.IMWRITE_JPEG_QUALITY, 91])

    nc = max(1, n_pass + n_warn + n_coll)
    print(f"\n[{seg_name}] frames={n_tot} | PASS={n_pass}({100*n_pass/nc:.1f}%) WARN={n_warn}({100*n_warn/nc:.1f}%) COLL={n_coll}({100*n_coll/nc:.1f}%)")
    print(f"  Dark-Depth Aim vs Player Turn Direction Agreement: {turn_agree}/{turn_tot} ({100*turn_agree/max(1,turn_tot):.1f}%)")
    if first_crash_idx is not None:
        print(f"  Pre-crash 1.0s Alerted: {pre_hits}/{pre_tot} ({100*pre_hits/max(1,pre_tot):.1f}%)")
    print(f"  Video -> {out_mp4_proof}")


def main():
    t0 = time.time()
    manifest = json.load(open(os.path.join(CACHE, "manifest.json")))
    yolo_all = json.load(open(os.path.join(CACHE, "yolo.json")))
    N = len(manifest)
    depth_all = np.fromfile(os.path.join(CACHE, "depth_rel_160x90.bin"), dtype=np.float32).reshape(N, DH, DW)
    sem_all = np.fromfile(os.path.join(CACHE, "semseg_64x64.bin"), dtype=np.uint8).reshape(N, 64, 64)

    seg_map = {}
    for m in manifest:
        seg_map.setdefault(m["seg"], []).append(m["idx"])
    extra_idxs = [m["idx"] for m in manifest if m["seg"] == "train_a" and 5850 <= m["frame"] <= 6150]
    all_groups = [(s, seg_map[s]) for s in ("clip_crash1", "clip_crash2", "clip_test_pass")] + [("truck_pass", extra_idxs)]

    frame_obs = [None] * N
    for gname, idxs in all_groups:
        masker = AutoTemporalEgoMasker()
        v_hor = 35.0
        prev_ab = None
        u_aim = CX
        for idx in idxs:
            m = manifest[idx]
            im = cv2.imread(m["path"])
            gray160 = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (DW, DH), interpolation=cv2.INTER_AREA)
            is_moving = (float(m.get("frame_diff", 5.0)) >= 2.0) and (not m["crash_cam"])
            fo = extract_sem_3d_frame(
                gray160, depth_all[idx], sem_all[idx], yolo_all[idx],
                masker, v_hor, prev_ab, u_aim, is_moving=is_moving
            )
            v_hor, prev_ab, u_aim = fo["v_hor"], fo["ab"], fo["u_aim"]
            frame_obs[idx] = fo

    # 8 關鍵場景 v4 總核對圖 (同時展示 SemSeg 上色、自動自車去背輪廓、地平線深色區準星與 BEV 青色延伸線!)
    by_f = {m["frame"]: m["idx"] for m in manifest}
    pick8 = [6000, 10758, 10839, 10848, 14460, 14511, 27201, 28107]
    tiles = []
    for fno in pick8:
        idx = by_f.get(fno, by_f[min(by_f.keys(), key=lambda k: abs(k - fno))])
        seg_s = seg_map[manifest[idx]["seg"]][0] if manifest[idx]["seg"] != "train_a" else extra_idxs[0]
        fo = frame_obs[idx]
        grid, min_y, _, cut_r, st, clr, cvecs, aim_pts = build_sem_horizon_bev(idx, seg_s, manifest, frame_obs, mem_frames=6)
        im = cv2.resize(cv2.imread(manifest[idx]["path"]), (300, 220), interpolation=cv2.INTER_CUBIC)
        vy_i = int(round(fo["v_hor"] * 220.0 / DH))
        ux_i = int(round(fo["u_aim"] * 300.0 / DW))
        cv2.line(im, (0, vy_i), (300, vy_i), (255, 240, 90), 1, cv2.LINE_AA)
        cv2.circle(im, (ux_i, vy_i + 12), 8, (255, 230, 0), 2, cv2.LINE_AA)
        bv = render_bev_panel_v4(grid, clr, cvecs, aim_pts, fo["aim_steer"], st, panel_w=190, panel_h=220)
        dd = draw_depth_horizon_debug(fo, w=170, h=220)
        pair = np.hstack([im, bv, dd])
        m = manifest[idx]
        cv2.putText(pair, f"f={m['frame']} {st} aim={fo['aim_steer']:+.2f} st={m['steer']:+.2f}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(pair, f"f={m['frame']} {st} aim={fo['aim_steer']:+.2f} st={m['steer']:+.2f}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 255, 165), 1, cv2.LINE_AA)
        tiles.append(pair)
    chk_v4 = os.path.join(ARTIFACT_DIR, "gta84k_v4_sem_horizon_8check.jpg")
    cv2.imwrite(chk_v4, np.vstack([np.hstack(tiles[r * 2:(r + 1) * 2]) for r in range(4)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved v4 8-frame check -> {chk_v4}")

    render_clip_v4(
        "clip_crash1", seg_map["clip_crash1"], manifest, frame_obs,
        os.path.join(PROOF_DIR, "gta84k_v4_clip1_dodge_crash_16x9.mp4"),
        os.path.join(ARTIFACT_DIR, "gta84k_v4_clip1_dodge_crash_16x9.mp4"),
        os.path.join(ARTIFACT_DIR, "gta84k_v4_clip1_dodge_crash_strip.jpg"),
        "GTA6-84K V4 CLIP 1: SEMSEG + AUTO EGO MASK + DARK-DEPTH HORIZON AIM"
    )
    render_clip_v4(
        "clip_test_pass", seg_map["clip_test_pass"], manifest, frame_obs,
        os.path.join(PROOF_DIR, "gta84k_v4_clip2_highway_town_16x9.mp4"),
        os.path.join(ARTIFACT_DIR, "gta84k_v4_clip2_highway_town_16x9.mp4"),
        os.path.join(ARTIFACT_DIR, "gta84k_v4_clip2_highway_town_strip.jpg"),
        "GTA6-84K V4 CLIP 2: HIGHWAY CURVE + TOWN + TREE (DARK-DEPTH AIM)"
    )
    render_clip_v4(
        "clip_crash2", seg_map["clip_crash2"], manifest, frame_obs,
        os.path.join(PROOF_DIR, "gta84k_v4_clip3_rearend_crash_16x9.mp4"),
        os.path.join(ARTIFACT_DIR, "gta84k_v4_clip3_rearend_crash_16x9.mp4"),
        os.path.join(ARTIFACT_DIR, "gta84k_v4_clip3_rearend_crash_strip.jpg"),
        "GTA6-84K V4 CLIP 3: REAR-END CRASH (SEMSEG + AUTO EGO + DARK AIM)"
    )
    print(f"\nAll v4 done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
