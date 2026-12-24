#!/usr/bin/env python3
"""
GCP V2 (F1: 288x512 Medium 1.25x + UNet 144x256 + 576-Cell Spatial Cross-Attn + S0 路由/反射頭)
清洗版訓練資料打包與自動打標器 (v2 — Exp D 視覺校驗 + Apple Vision 繁中 OCR + 15 幀時序濾波 + 歷史 854x480 稀有素材挖掘)：

三大資料來源整合進 `world_model_v1/gcp_v2_bundle/`：
  1. 原生 640x360 PS5 實機錄影（49 支完整 Episode，38,528 幀，含完整 10D 手把 + S0 `jevRoute`/`aiPredictedAction`）
  2. 歷史挖掘純淨 854x480 無 HUD 稀有片段（精選 30 支，涵蓋真實游泳/水域、全螢幕大地圖、PS5 選單、夜間高速、停車場、衝突低血量，每 2–3 幀採樣補充 ~35,000+ 高清視覺幀；Step 3 策略自動遮蔽零動作！）
  3. 選配 `gta6_driving_84k`（84,681 幀開車資料，GCP Step 1 可設 stride=3 取 28,227 幀）

修正全部 5 大自動標註雜訊（經目視抽檢發現）：
  - is_loading    : 強制要求黑畫面/黑邊 且 Exp D (sky+road) < 0.04（徹底杜絕夜間開車誤判）
  - is_in_vehicle : 結合 Exp D 下半中央車體比例 + 15 幀時序中位濾波（修正 JSONL scene 延遲誤標）
  - is_in_water   : 結合 Apple Vision OCR (`浮上水面`/`潛水`) + Exp D Water 類 + 嚴格排除選單/天空/落網藍屏
  - is_busted     : 新增第 9 遊戲狀態（Apple Vision OCR `落網`/`浪費` + 亮藍全屏校驗）
  - is_wanted     : 嚴格要求左下小地圖同時紅藍閃爍（杜絕室內暖色光/紅車誤判）
  - qte_cls       : 結合 JSONL `jevRoute == 'qte_reflex'` + Apple Vision OCR (`勾門鎖/破窗/複製鑰匙/點火/上車`)
  - risk_05s      : 整個前瞻窗口強制排除選單/地圖/載入（杜絕開暫停選單誤判急煞）
  - S0 監督       : 完整抽出 `s0_route` (6 類) + `s0_act10` (10D `aiPredictedAction`, 20,788 幀有效)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def median_filter(arr: np.ndarray, size: int = 15) -> np.ndarray:
    """Pure-NumPy 1D binary/integer median filter (zero scipy dependency)."""
    pad = size // 2
    p = np.pad(arr, (pad, pad), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(p, size)
    return (np.median(w, axis=1) >= 0.5).astype(arr.dtype)

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
DATASETS_DIR = os.path.join(PS5_ROOT, "datasets")
DATA84_DIR = os.path.join(PS5_ROOT, "data", "gta6_driving_84k")
BUNDLE_DIR = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
EP_LINK_DIR = os.path.join(BUNDLE_DIR, "ps5_episodes")
BONUS_LINK_DIR = os.path.join(BUNDLE_DIR, "bonus_hist_clips")
HIST_INDEX = os.path.join(BUNDLE_DIR, "historical_proofs_index.json")
EXPD_CKPT = os.path.join(PS5_ROOT, "world_model_v1", "checkpoints", "phase15_exp_d_temporal_best.pt")
OCR_BIN = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/scratch/fast_vision_ocr"

os.makedirs(EP_LINK_DIR, exist_ok=True)
os.makedirs(BONUS_LINK_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(PS5_ROOT, "world_model_v1"))
sys.path.insert(0, os.path.join(PS5_ROOT, "world_model_v1", "phase3"))
from models_phase1_5 import UnifiedPhase15Model
from s0_phase3_live_runner import detect_minimap_nav_hint

S0_ROUTE_MAP = {
    "local_general_cv": 0,
    "fast_driving_cv": 1,
    "qte_reflex": 2,
    "ps5_home_nav": 3,
    "combat_action": 4,
    "escalate_cloud": 5,
}
STATE9_NAMES = [
    "is_menu", "is_map", "is_loading", "is_in_vehicle", "is_on_foot",
    "is_in_water", "is_wanted", "is_low_hp", "is_busted",
]


def load_expd_model(device):
    m = UnifiedPhase15Model().to(device).eval()
    ck = torch.load(EXPD_CKPT, map_location=device, weights_only=False)
    sd = ck.get("model", ck.get("state_dict", ck))
    m.load_state_dict(sd, strict=False)
    return m


@torch.no_grad()
def run_expd_batch(model, device, bgr_list, batch_size=128):
    """對一整支影片的影格批次跑 Exp D，回傳每幀的 (sky_frac, road_frac, veh_ego_frac, water_low_frac, person_ego_frac)。"""
    n = len(bgr_list)
    sky = np.zeros(n, dtype=np.float32)
    road = np.zeros(n, dtype=np.float32)
    veh_ego = np.zeros(n, dtype=np.float32)
    water_low = np.zeros(n, dtype=np.float32)
    pers_ego = np.zeros(n, dtype=np.float32)

    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        imgs = [cv2.cvtColor(cv2.resize(bgr_list[k], (256, 144), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for k in range(i, j)]
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().to(device) / 255.0
        out = model(x, run_decoder=False, run_downstream=True)
        cls = out["sem_logits"].argmax(dim=1).cpu().numpy()  # (B, 64, 64)
        # Class IDs: 0:Other, 1:Sky, 2:Road, 3:Vehicle, 4:Wall, 5:Veg, 6:Water, 7:Person
        sky[i:j] = (cls == 1).mean(axis=(1, 2))
        road[i:j] = (cls == 2).mean(axis=(1, 2))
        ego = cls[:, 30:60, 18:46]  # lower-center ego vehicle/character region
        veh_ego[i:j] = (ego == 3).mean(axis=(1, 2))
        pers_ego[i:j] = (ego == 7).mean(axis=(1, 2))
        low = cls[:, 28:60, 14:62]
        water_low[i:j] = (low == 6).mean(axis=(1, 2))
    return sky, road, veh_ego, water_low, pers_ego


def run_ocr_on_frames(frames_dict: dict) -> dict:
    """用 macOS 原生 Apple Vision 繁中+英文 OCR 批次辨識候選幀。frames_dict: {key: bgr_img} -> {key: text}"""
    if not frames_dict or not os.path.exists(OCR_BIN):
        return {}
    out_map = {}
    keys = list(frames_dict.keys())
    with tempfile.TemporaryDirectory() as td:
        paths = []
        path_to_key = {}
        for idx, k in enumerate(keys):
            p = os.path.join(td, f"f_{idx:05d}.jpg")
            cv2.imwrite(p, frames_dict[k], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            paths.append(p)
            path_to_key[p] = k
        # Run in chunks of 160 args
        for s in range(0, len(paths), 160):
            chunk = paths[s : s + 160]
            proc = subprocess.run([OCR_BIN] + chunk, capture_output=True, text=True)
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    out_map[path_to_key[d["path"]]] = d["text"]
                except Exception:
                    pass
    return out_map


def parse_action10(rec: dict, prefix: str = "action", key_fields=("humanKeys", "aiPredictedKeys")) -> np.ndarray:
    a = rec.get(prefix) or [0.0] * 10
    if len(a) < 6:
        a = list(a) + [0.0] * (6 - len(a))
    lx, ly, rx, ry = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    r2, l2 = float(np.clip(a[4], 0.0, 1.0)), float(np.clip(a[5], 0.0, 1.0))
    keys = set()
    for kf in key_fields:
        for k in (rec.get(kf) or []):
            keys.add(str(k).lower())
    bx = 1.0 if ("cross" in keys or (len(a) > 6 and a[6] > 0.5)) else 0.0
    bo = 1.0 if ("circle" in keys or (len(a) > 7 and a[7] > 0.5)) else 0.0
    bs = 1.0 if ("square" in keys or (len(a) > 8 and a[8] > 0.5)) else 0.0
    bt = 1.0 if ("triangle" in keys or (len(a) > 9 and a[9] > 0.5)) else 0.0
    return np.array([lx, ly, rx, ry, r2, l2, bx, bo, bs, bt], dtype=np.float32)


def classify_frame_clean(bgr: np.ndarray, sky_f: float, road_f: float, water_low_f: float, ocr_text: str = ""):
    """清洗後的嚴格單幀狀態判讀（結合 Exp D + Apple Vision OCR）。"""
    h, w = bgr.shape[:2]
    mean_all = float(bgr.mean())
    ocr = ocr_text or ""

    # 1. is_busted (落網 / 浪費 亮藍全屏遮罩)
    mid_all = bgr[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]
    mb, mg, mr = float(mid_all[:, :, 0].mean()), float(mid_all[:, :, 1].mean()), float(mid_all[:, :, 2].mean())
    is_busted = (
        ("落網" in ocr) or ("浪費" in ocr) or ("BUSTED" in ocr.upper()) or ("WASTED" in ocr.upper())
        or ((mb > 115.0) and (mb - mr > 42.0) and (mg - mr > 22.0) and (sky_f + road_f < 0.15))
    )

    # 2. is_loading (徹底排除夜間開車！要求極暗或黑邊 且 沒有天空/道路)
    is_loading = False
    if mean_all < 12.5 and (sky_f + road_f) < 0.04:
        is_loading = True
    else:
        top_s = bgr[0:int(h * 0.05), int(w * 0.15):int(w * 0.85)]
        bot_s = bgr[int(h * 0.95):h, int(w * 0.15):int(w * 0.85)]
        if (
            float(top_s.mean()) < 22.0 and float(bot_s.mean()) < 22.0
            and float(top_s.std()) < 8.0 and float(bot_s.std()) < 8.0
            and (sky_f + road_f) < 0.04
        ):
            is_loading = True

    # 3. is_map (全螢幕大地圖：OCR 關鍵字 OR 中心藍灰/深藍且左側有選單條/無正常天空路面)
    is_map = False
    if any(kw in ocr for kw in ["2D 視角", "新增標記", "設定目的地", "移除目的地", "英里", "圖例"]):
        is_map = True
    else:
        mid_p = bgr[int(h * 0.20):int(h * 0.80), int(w * 0.28):int(w * 0.80)]
        pb, pg, pr = float(mid_p[:, :, 0].mean()), float(mid_p[:, :, 1].mean()), float(mid_p[:, :, 2].mean())
        tb = bgr[0:int(h * 0.07), int(w * 0.25):int(w * 0.75)]
        if (pb - pr > 20.0) and (pb - pg > 10.0) and (float(mid_p.std()) < 42.0) and (float(tb.mean()) < 62.0) and (not is_loading) and (not is_busted):
            is_map = True

    # 4. is_menu (紫紅存讀檔 / 左側深色均勻選單 / OCR 選單字詞 / 大地圖)
    is_menu = is_map
    if not is_menu:
        top_m = bgr[int(h * 0.03):int(h * 0.14), int(w * 0.28):int(w * 0.72)]
        bm, gm, rm = float(top_m[:, :, 0].mean()), float(top_m[:, :, 1].mean()), float(top_m[:, :, 2].mean())
        if (rm - gm > 16.0) and (bm - gm > 14.0) and (rm > 65.0):
            is_menu = True
        left_bot = bgr[int(h * 0.65):int(h * 0.92), int(w * 0.01):int(w * 0.24)]
        if float(left_bot.std()) < 10.5 and float(left_bot.mean()) < 68.0 and (sky_f + road_f) < 0.15:
            is_menu = True
        if any(kw in ocr for kw in ["暫停選單", "載入遊戲", "儲存遊戲", "遊戲設定", "控制器", "返回遊戲", "設定"]):
            is_menu = True

    # 5. is_wanted (嚴格要求左下小地圖同時有紅+藍警星閃爍，杜絕暖色燈/紅車誤判！)
    mm = bgr[int(h * 0.75):int(h * 0.96), int(w * 0.01):int(w * 0.22)]
    b_ch, g_ch, r_ch = mm[:, :, 0].astype(np.int16), mm[:, :, 1].astype(np.int16), mm[:, :, 2].astype(np.int16)
    red_px = float(((r_ch - g_ch > 72) & (r_ch - b_ch > 62) & (r_ch > 150)).mean())
    blu_px = float(((b_ch - r_ch > 72) & (b_ch - g_ch > 45) & (b_ch > 150)).mean())
    is_wanted = (red_px > 0.025 and blu_px > 0.025) and (not is_menu) and (not is_loading)

    # 6. is_low_hp (螢幕外緣明顯鮮紅血暈，排除正常夕陽/紅車)
    b_top = bgr[0:int(h * 0.06), :, :]
    b_bot = bgr[int(h * 0.94):h, :, :]
    r_top = float(((b_top[:, :, 2].astype(np.int16) - b_top[:, :, 1].astype(np.int16) > 60) & (b_top[:, :, 2] > 120)).mean())
    r_bot = float(((b_bot[:, :, 2].astype(np.int16) - b_bot[:, :, 1].astype(np.int16) > 60) & (b_bot[:, :, 2] > 120)).mean())
    is_low_hp = (r_top > 0.22 and r_bot > 0.15) and (not is_menu) and (not is_loading)

    # 7. is_in_water (嚴格真實水域：OCR 游泳提示 OR Exp D 水域比例高，徹底排除天空/選單/落網藍屏！)
    is_water = False
    if (not is_menu) and (not is_map) and (not is_loading) and (not is_busted):
        if any(kw in ocr for kw in ["浮上水面", "潛水", "游泳", "SURFACE", "DIVE"]):
            is_water = True
        elif water_low_f > 0.16 and road_f < 0.08:
            is_water = True

    return is_menu, is_map, is_loading, is_wanted, is_low_hp, is_water, is_busted


def select_bonus_historical_clips():
    """從 545 支純淨無 HUD 的 854x480 歷史錄影中，精選 ~30 支最高價值多樣性與稀有場景片段！"""
    if not os.path.exists(HIST_INDEX):
        return []
    rows = json.load(open(HIST_INDEX))
    # All 854x480 proof_202612*.mp4 were visually verified to have ZERO HUD overlays!
    clean854 = [r for r in rows if r["w"] == 854 and r["h"] == 480 and r["nf"] >= 120]
    by_name = {r["name"]: r for r in clean854}

    chosen = []
    used = set()

    def add_clip(r, tag, stride):
        if r and r["name"] not in used:
            used.add(r["name"])
            chosen.append((r, tag, stride))

    # 1. Eye-verified REAL WATER / SWIMMING / CANAL clips!
    for nm in [
        "proof_20261218_214135.mp4",  # underwater pool swimming!
        "proof_20261218_214041.mp4",  # pool / water entry!
        "proof_20261220_210123.mp4",  # harbor/canal swimming!
        "proof_20261221_054010.mp4",  # shallow swamp/canal water!
    ]:
        add_clip(by_name.get(nm), "water", 2)

    # Additional high-water candidates (excluding pure map/sky clips)
    for r in sorted([x for x in clean854 if 0.40 <= x["water_max"] <= 0.85 and x["map_hits"] == 0 and x["menu_hits"] == 0], key=lambda x: -x["water_max"]):
        if len([c for c in chosen if c[1] == "water"]) >= 8:
            break
        add_clip(r, "water", 3)

    # 2. Eye-verified REAL FULLSCREEN MAP & PS5 PAUSE/SAVE/CONTROLLER MENUS!
    for nm in [
        "proof_20261220_130511.mp4",  # daylight GPS map
        "proof_20261220_234355.mp4",  # zoomed map + left menu
        "proof_20261218_154534.mp4",  # city map
        "proof_20261220_024447.mp4",  # PS5 controller/pause menu
        "proof_20261220_122444.mp4",  # pause/save menu
        "proof_20261220_235752.mp4",  # night map 6.27 miles
        "proof_20261220_140546.mp4",  # menu + gameplay
    ]:
        add_clip(by_name.get(nm), "map_menu", 4)

    # 3. Eye-verified NIGHT / CARJACKING / FIGHTING / LOW-HP / DIVERSE CITY DRIVING & PARKING!
    for nm in [
        "proof_20261220_221808.mp4",  # carjacking / ground fight / low HP
        "proof_20261220_224311.mp4",  # night highway / overpass
        "proof_20261221_035317.mp4",  # night parking lot
        "proof_20261220_155056.mp4",  # ambulance / red sports car
        "proof_20261218_161517.mp4",  # sunny street walking + cars
        "proof_20261218_231902.mp4",  # sunny palms + blue sedan
        "proof_20261219_235955.mp4",  # night alley van
        "proof_20261220_060058.mp4",  # sunny crowded parking lot
        "proof_20261221_051542.mp4",  # parking lot white coupe
    ]:
        add_clip(by_name.get(nm), "diverse_hd", 3)

    # Top up with 8 more medium-sized diverse clean clips across all 4 days (15–35 MB each to keep total bundle compact!)
    for day in ["20261218", "20261219", "20261220", "20261221"]:
        cands = [x for x in clean854 if day in x["name"] and 8.0 <= x["size_mb"] <= 35.0 and x["name"] not in used]
        cands.sort(key=lambda x: -x["nf"])
        for r in cands[:2]:
            add_clip(r, f"day_{day}", 3)

    return chosen


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Pack v2] Loading Exp D vision model on {device}...", flush=True)
    expd = load_expd_model(device)

    # ============================================================
    # PART 1: Clean ALL 49 PS5 Native 640x360 Action-Labeled Episodes + S0
    # ============================================================
    episodes_meta = []
    acc = {k: [] for k in [
        "ep_id", "frame_idx", "ts", "act10", "state9", "qte", "nav", "has_gps",
        "mot", "stuck", "risk05", "split", "human", "s0_route", "s0_act10", "s0_act_valid"
    ]}

    ep_counter = 0
    for name in sorted(os.listdir(DATASETS_DIR)):
        d = os.path.join(DATASETS_DIR, name)
        if not os.path.isdir(d):
            continue
        mp4 = os.path.join(d, "frames.mp4")
        if not os.path.exists(mp4):
            cands = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".mp4")]
            mp4 = cands[0] if cands else None
        jls = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jsonl")]
        if not mp4 or not jls:
            continue

        cap = cv2.VideoCapture(mp4)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if nf < 20 or w < 200:
            cap.release()
            continue

        recs = []
        with open(jls[0]) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except Exception:
                        pass
        n_use = min(nf, len(recs))
        if n_use < 20:
            cap.release()
            continue

        frames_bgr = []
        for _ in range(n_use):
            ok, bgr = cap.read()
            if not ok:
                break
            frames_bgr.append(bgr)
        cap.release()
        n_use = len(frames_bgr)
        if n_use < 20:
            continue

        # Symlink clean episode mp4
        clean_ep_name = f"ep_{ep_counter:03d}_{name.lstrip('.')}.mp4"
        dst_link = os.path.join(EP_LINK_DIR, clean_ep_name)
        if os.path.lexists(dst_link):
            os.remove(dst_link)
        os.symlink(mp4, dst_link)

        # 1. Batch Exp D inference on MPS (super fast!)
        sky_f, road_f, veh_ego_f, water_low_f, pers_ego_f = run_expd_batch(expd, device, frames_bgr, batch_size=128)

        # 2. Targeted Apple Vision OCR on candidate keyframes (qte_reflex, bright blue busted, menu/map, water)
        ocr_cands = {}
        for i in range(0, n_use, 8):
            rec = recs[i]
            jr = str(rec.get("jevRoute", ""))
            bgr = frames_bgr[i]
            mb, mr = float(bgr[:, :, 0].mean()), float(bgr[:, :, 2].mean())
            if (jr in ("qte_reflex", "ps5_home_nav")) or (mb - mr > 22.0) or (water_low_f[i] > 0.12) or (i % 45 == 0):
                ocr_cands[i] = bgr
        ocr_res = run_ocr_on_frames(ocr_cands)

        def get_nearby_ocr(idx: int) -> str:
            # Propagate OCR within +/- 8 frames (~0.5s)
            base = (idx // 8) * 8
            for off in (0, 8, -8):
                if (base + off) in ocr_res and ocr_res[base + off]:
                    return ocr_res[base + off]
            return ""

        ep_act10 = np.zeros((n_use, 10), dtype=np.float32)
        ep_s0_route = np.full((n_use,), -1, dtype=np.int8)
        ep_s0_act10 = np.zeros((n_use, 10), dtype=np.float32)
        ep_s0_valid = np.zeros((n_use,), dtype=np.uint8)
        ep_state9 = np.zeros((n_use, 9), dtype=np.uint8)
        ep_qte = np.zeros((n_use,), dtype=np.uint8)
        ep_nav = np.zeros((n_use,), dtype=np.float32)
        ep_has_gps = np.zeros((n_use,), dtype=np.uint8)
        ep_mot = np.zeros((n_use,), dtype=np.float32)
        ep_stuck = np.zeros((n_use,), dtype=np.uint8)
        ep_ts = np.zeros((n_use,), dtype=np.float32)
        ep_human = np.zeros((n_use,), dtype=np.uint8)
        raw_drv = np.zeros((n_use,), dtype=np.uint8)

        prev_g = None
        mot_ema = 0.0
        for i in range(n_use):
            bgr = frames_bgr[i]
            rec = recs[i]
            act = parse_action10(rec, prefix="action", key_fields=("humanKeys", "aiPredictedKeys"))
            ep_act10[i] = act
            ep_ts[i] = float(rec.get("timestampSec", i / max(1.0, fps)))
            ep_human[i] = 1 if rec.get("humanTakeover", False) else 0

            # S0 supervision from JSONL
            jr = str(rec.get("jevRoute", ""))
            if jr in S0_ROUTE_MAP:
                ep_s0_route[i] = S0_ROUTE_MAP[jr]
            s0a = parse_action10(rec, prefix="aiPredictedAction", key_fields=("aiPredictedKeys",))
            if float(np.abs(s0a).sum()) > 1e-3:
                ep_s0_act10[i] = s0a
                ep_s0_valid[i] = 1

            g = cv2.cvtColor(cv2.resize(bgr, (128, 72)), cv2.COLOR_BGR2GRAY)[12:52, 16:112].astype(np.float32)
            if prev_g is not None:
                mot_ema = 0.55 * mot_ema + 0.45 * float(np.mean(np.abs(g - prev_g)))
            prev_g = g
            ep_mot[i] = mot_ema

            ocr_t = get_nearby_ocr(i)
            is_menu, is_map, is_loading, is_wanted, is_low_hp, is_water, is_busted = classify_frame_clean(
                bgr, float(sky_f[i]), float(road_f[i]), float(water_low_f[i]), ocr_t
            )
            if jr == "ps5_home_nav":
                is_menu = True

            # Visual-verified driving cue (fixes lagging JSONL scene!)
            sc_str = str(rec.get("scene", "")).lower()
            vis_drv = (
                (veh_ego_f[i] > 0.22 and pers_ego_f[i] < 0.08)
                or (jr == "fast_driving_cv" and veh_ego_f[i] > 0.10)
                or (sc_str == "driving" and veh_ego_f[i] > 0.14)
                or (act[4] > 0.35 and mot_ema > 3.5 and veh_ego_f[i] > 0.10)
            )
            if is_menu or is_map or is_loading or is_busted or is_water:
                vis_drv = False
            raw_drv[i] = 1 if vis_drv else 0

            ep_state9[i, 0] = 1 if is_menu else 0
            ep_state9[i, 1] = 1 if is_map else 0
            ep_state9[i, 2] = 1 if is_loading else 0
            ep_state9[i, 5] = 1 if is_water else 0
            ep_state9[i, 6] = 1 if is_wanted else 0
            ep_state9[i, 7] = 1 if is_low_hp else 0
            ep_state9[i, 8] = 1 if is_busted else 0

            # Clean QTE classification using OCR + jevRoute + face buttons
            if is_busted or is_loading:
                ep_qte[i] = 0
            elif is_menu and (act[6] > 0.5 or act[7] > 0.5 or jr == "ps5_home_nav"):
                ep_qte[i] = 3  # menu_confirm
            elif any(kw in ocr_t for kw in ["勾門鎖", "破窗", "複製鑰匙", "點火", "開鎖", "啟動"]) or (jr == "qte_reflex" and not is_menu):
                ep_qte[i] = 2  # lockpick_hotwire / active QTE reflex!
            elif any(kw in ocr_t for kw in ["上車", "進入", "換座位", "駕駛"]) or (act[9] > 0.5 and not is_menu):
                ep_qte[i] = 1  # door_prompt (△ / enter car)
            else:
                ep_qte[i] = 0

            nh = float(detect_minimap_nav_hint(bgr)) if (not is_menu and not is_loading and not is_busted) else 0.0
            ep_nav[i] = nh
            ep_has_gps[i] = 1 if abs(nh) >= 0.02 else 0

        # Apply 15-frame temporal median filter to in_vehicle to kill single-frame glitches!
        smooth_drv = median_filter(raw_drv, size=15) if n_use >= 15 else raw_drv
        for i in range(n_use):
            blocked = (ep_state9[i, 0] == 1 or ep_state9[i, 1] == 1 or ep_state9[i, 2] == 1 or ep_state9[i, 5] == 1 or ep_state9[i, 8] == 1)
            drv = (smooth_drv[i] == 1) and (not blocked)
            ep_state9[i, 3] = 1 if drv else 0
            ep_state9[i, 4] = 1 if ((not drv) and (not blocked)) else 0
            if drv and ep_act10[i, 4] > 0.45 and ep_mot[i] < 1.5:
                ep_stuck[i] = 1

        # Clean 0.5s Pre-Collision Risk (strictly zero out any window touching menu/map/loading/busted!)
        ep_risk05 = np.zeros((n_use,), dtype=np.uint8)
        win = max(4, int(round(0.55 * fps)))
        for i in range(n_use):
            if ep_state9[i, 0] == 1 or ep_state9[i, 1] == 1 or ep_state9[i, 2] == 1 or ep_state9[i, 8] == 1:
                continue
            is_impact = False
            if i >= 2 and ep_mot[i - 2] > 9.0 and ep_mot[i] < 2.2 and ep_state9[i, 3] == 1:
                # Ensure no menu/loading transition caused the motion drop!
                j0 = max(0, i - win)
                window_ui = (ep_state9[j0 : i + 1, 0].any() or ep_state9[j0 : i + 1, 1].any() or ep_state9[j0 : i + 1, 2].any())
                if not window_ui:
                    is_impact = True
            if ep_state9[i, 7] == 1:
                is_impact = True
            if is_impact:
                j0 = max(0, i - win)
                ep_risk05[j0 : i + 1] = 1

        # Episode-level split recorded here (Step 1 also uses episode-level 80/10/10)
        ep_sp = 1 if (ep_counter % 10 == 8) else (2 if (ep_counter % 10 == 9) else 0)
        ep_split = np.full((n_use,), ep_sp, dtype=np.uint8)

        episodes_meta.append({
            "ep_id": ep_counter, "orig_name": name, "bundle_mp4": f"ps5_episodes/{clean_ep_name}",
            "frames": n_use, "fps": round(fps, 2), "width": w, "height": h,
        })
        acc["ep_id"].append(np.full((n_use,), ep_counter, dtype=np.int32))
        acc["frame_idx"].append(np.arange(n_use, dtype=np.int32))
        acc["ts"].append(ep_ts)
        acc["act10"].append(ep_act10)
        acc["state9"].append(ep_state9)
        acc["qte"].append(ep_qte)
        acc["nav"].append(ep_nav)
        acc["has_gps"].append(ep_has_gps)
        acc["mot"].append(ep_mot)
        acc["stuck"].append(ep_stuck)
        acc["risk05"].append(ep_risk05)
        acc["split"].append(ep_split)
        acc["human"].append(ep_human)
        acc["s0_route"].append(ep_s0_route)
        acc["s0_act10"].append(ep_s0_act10)
        acc["s0_act_valid"].append(ep_s0_valid)
        ep_counter += 1

    ps5_arrays = {k: np.concatenate(v) for k, v in acc.items()}
    np.savez_compressed(
        os.path.join(BUNDLE_DIR, "ps5_v2_labels.npz"),
        ep_id=ps5_arrays["ep_id"],
        frame_idx=ps5_arrays["frame_idx"],
        timestamp_sec=ps5_arrays["ts"],
        act10=ps5_arrays["act10"],
        game_state9=ps5_arrays["state9"],
        qte_cls=ps5_arrays["qte"],
        nav_hint=ps5_arrays["nav"],
        has_gps=ps5_arrays["has_gps"],
        motion_ema=ps5_arrays["mot"],
        stuck_flag=ps5_arrays["stuck"],
        risk_05s=ps5_arrays["risk05"],
        split_id=ps5_arrays["split"],
        human_takeover=ps5_arrays["human"],
        s0_route=ps5_arrays["s0_route"],
        s0_act10=ps5_arrays["s0_act10"],
        s0_act_valid=ps5_arrays["s0_act_valid"],
    )
    print(f"[Pack v2] PS5 49 episodes cleaned in {time.time()-t0:.1f}s ({len(ps5_arrays['ep_id']):,} frames)", flush=True)

    # ============================================================
    # PART 2: Curate & Clean Bonus Historical 854x480 Rare-Scene Pool!
    # ============================================================
    chosen_bonus = select_bonus_historical_clips()
    bonus_meta = []
    b_acc = {k: [] for k in ["ep_id", "frame_idx", "ts", "state9", "qte", "nav", "has_gps", "split"]}
    b_counter = 0

    for r, tag, stride in chosen_bonus:
        vp = r["path"]
        cap = cv2.VideoCapture(vp)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        orig_nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sampled_bgr = []
        sampled_fi = []
        for fi in range(orig_nf):
            ok, bgr = cap.read()
            if not ok:
                break
            if fi % stride == 0:
                sampled_bgr.append(bgr)
                sampled_fi.append(fi)
        cap.release()
        ns = len(sampled_bgr)
        if ns < 20:
            continue

        clean_bname = f"bonus_{b_counter:03d}_{tag}_{r['name']}"
        dst_b = os.path.join(BONUS_LINK_DIR, clean_bname)
        if os.path.lexists(dst_b):
            os.remove(dst_b)
        os.symlink(vp, dst_b)

        sky_f, road_f, veh_ego_f, water_low_f, pers_ego_f = run_expd_batch(expd, device, sampled_bgr, batch_size=128)

        # Run Apple Vision OCR every 10th sampled frame (~1.5-2s) to catch swimming/map/menu/busted accurately!
        ocr_cands = {i: sampled_bgr[i] for i in range(0, ns, 10)}
        ocr_res = run_ocr_on_frames(ocr_cands)

        def get_b_ocr(idx: int) -> str:
            base = (idx // 10) * 10
            for off in (0, 10, -10):
                if (base + off) in ocr_res and ocr_res[base + off]:
                    return ocr_res[base + off]
            return ""

        b_state9 = np.zeros((ns, 9), dtype=np.uint8)
        b_qte = np.zeros((ns,), dtype=np.uint8)
        b_nav = np.zeros((ns,), dtype=np.float32)
        b_gps = np.zeros((ns,), dtype=np.uint8)
        raw_drv = np.zeros((ns,), dtype=np.uint8)

        for i in range(ns):
            bgr = sampled_bgr[i]
            ocr_t = get_b_ocr(i)
            is_menu, is_map, is_loading, is_wanted, is_low_hp, is_water, is_busted = classify_frame_clean(
                bgr, float(sky_f[i]), float(road_f[i]), float(water_low_f[i]), ocr_t
            )
            # On known real water clips, also recognize underwater/canal water textures when not menu/map/sky!
            if tag == "water" and (not is_menu) and (not is_map) and (not is_loading) and (not is_busted):
                h, w = bgr.shape[:2]
                low = bgr[int(h * 0.48):int(h * 0.92), int(w * 0.25):int(w * 0.96)]
                lb, lg, lr = low[:, :, 0].astype(np.int16), low[:, :, 1].astype(np.int16), low[:, :, 2].astype(np.int16)
                teal_f = float(((lb > lr + 14) & (lg > lr + 4) & (lb > 45) & (lb < 210)).mean())
                if teal_f > 0.35 and float(low.std()) > 10.0 and float(road_f[i]) < 0.08:
                    is_water = True

            vis_drv = (veh_ego_f[i] > 0.22 and pers_ego_f[i] < 0.08) and (not (is_menu or is_map or is_loading or is_busted or is_water))
            raw_drv[i] = 1 if vis_drv else 0
            b_state9[i, 0] = 1 if is_menu else 0
            b_state9[i, 1] = 1 if is_map else 0
            b_state9[i, 2] = 1 if is_loading else 0
            b_state9[i, 5] = 1 if is_water else 0
            b_state9[i, 6] = 1 if is_wanted else 0
            b_state9[i, 7] = 1 if is_low_hp else 0
            b_state9[i, 8] = 1 if is_busted else 0

            nh = float(detect_minimap_nav_hint(bgr)) if (not is_menu and not is_loading and not is_busted) else 0.0
            b_nav[i] = nh
            b_gps[i] = 1 if abs(nh) >= 0.02 else 0

        sm_drv = median_filter(raw_drv, size=9) if ns >= 9 else raw_drv
        for i in range(ns):
            blocked = (b_state9[i, 0] == 1 or b_state9[i, 1] == 1 or b_state9[i, 2] == 1 or b_state9[i, 5] == 1 or b_state9[i, 8] == 1)
            drv = (sm_drv[i] == 1) and (not blocked)
            b_state9[i, 3] = 1 if drv else 0
            b_state9[i, 4] = 1 if ((not drv) and (not blocked)) else 0

        b_sp = 1 if (b_counter % 10 == 9) else 0  # 90% train, 10% val
        bonus_meta.append({
            "bonus_id": b_counter, "tag": tag, "orig_name": r["name"],
            "bundle_mp4": f"bonus_hist_clips/{clean_bname}",
            "orig_frames": orig_nf, "stride": stride, "sampled_frames": ns,
            "size_mb": r["size_mb"], "fps": round(fps, 2), "width": r["w"], "height": r["h"],
        })
        b_acc["ep_id"].append(np.full((ns,), b_counter, dtype=np.int32))
        b_acc["frame_idx"].append(np.array(sampled_fi, dtype=np.int32))
        b_acc["ts"].append(np.array(sampled_fi, dtype=np.float32) / max(1.0, fps))
        b_acc["state9"].append(b_state9)
        b_acc["qte"].append(b_qte)
        b_acc["nav"].append(b_nav)
        b_acc["has_gps"].append(b_gps)
        b_acc["split"].append(np.full((ns,), b_sp, dtype=np.uint8))
        b_counter += 1

    if bonus_meta:
        b_arr = {k: np.concatenate(v) for k, v in b_acc.items()}
        np.savez_compressed(
            os.path.join(BUNDLE_DIR, "bonus_v2_labels.npz"),
            ep_id=b_arr["ep_id"],
            frame_idx=b_arr["frame_idx"],
            timestamp_sec=b_arr["ts"],
            game_state9=b_arr["state9"],
            qte_cls=b_arr["qte"],
            nav_hint=b_arr["nav"],
            has_gps=b_arr["has_gps"],
            split_id=b_arr["split"],
        )
        n_bonus_frames = int(len(b_arr["ep_id"]))
        bonus_state_counts = {k: int(b_arr["state9"][:, idx].sum()) for idx, k in enumerate(STATE9_NAMES)}
    else:
        n_bonus_frames = 0
        bonus_state_counts = {}

    shutil.copy2(os.path.join(PS5_ROOT, "world_model_v1/phase2/cache/intent_bank_clip512.npz"), os.path.join(BUNDLE_DIR, "intent_bank_clip512.npz"))
    shutil.copy2(os.path.join(PS5_ROOT, "world_model_v1/phase2/cache/intent_bank_meta.json"), os.path.join(BUNDLE_DIR, "intent_bank_meta.json"))
    d84_link = os.path.join(BUNDLE_DIR, "gta6_driving_84k")
    if os.path.lexists(d84_link):
        os.remove(d84_link)
    if os.path.exists(DATA84_DIR):
        os.symlink(DATA84_DIR, d84_link)

    s9 = ps5_arrays["state9"]
    qte = ps5_arrays["qte"]
    s0r = ps5_arrays["s0_route"]
    stats = {
        "total_ps5_episodes": ep_counter,
        "total_ps5_frames_640x360": int(len(ps5_arrays["ep_id"])),
        "total_bonus_hist_clips_854x480": len(bonus_meta),
        "total_bonus_hist_sampled_frames": n_bonus_frames,
        "bonus_hist_size_mb": round(sum(c["size_mb"] for c in bonus_meta), 1),
        "aux_gta6_84k_frames": 84681 if os.path.exists(DATA84_DIR) else 0,
        "combined_total_frames": int(len(ps5_arrays["ep_id"])) + n_bonus_frames + (84681 if os.path.exists(DATA84_DIR) else 0),
        "ps5_game_state9_counts": {k: int(s9[:, idx].sum()) for idx, k in enumerate(STATE9_NAMES)},
        "bonus_game_state9_counts": bonus_state_counts,
        "ps5_qte_counts": {
            "none": int((qte == 0).sum()),
            "door_prompt": int((qte == 1).sum()),
            "lockpick_hotwire": int((qte == 2).sum()),
            "menu_confirm": int((qte == 3).sum()),
        },
        "ps5_s0_route_counts": {k: int((s0r == v).sum()) for k, v in S0_ROUTE_MAP.items()},
        "ps5_s0_act_valid_frames": int(ps5_arrays["s0_act_valid"].sum()),
        "ps5_risk_05s_frames": int(ps5_arrays["risk05"].sum()),
        "ps5_stuck_frames": int(ps5_arrays["stuck"].sum()),
        "ps5_has_gps_frames": int(ps5_arrays["has_gps"].sum()),
        "ps5_human_takeover_frames": int(ps5_arrays["human"].sum()),
        "build_sec": round(time.time() - t0, 1),
    }

    with open(os.path.join(BUNDLE_DIR, "manifest.json"), "w") as f:
        json.dump({"stats": stats, "episodes": episodes_meta, "bonus_clips": bonus_meta}, f, indent=2, ensure_ascii=False)

    print("=== GCP V2 CLEAN DATASET BUNDLE (v2 + S0 + BONUS 854x480) READY ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
