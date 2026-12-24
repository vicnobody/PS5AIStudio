#!/usr/bin/env python3
"""
GCP Step 1: 在 L4/A100 GPU 上以 BF16 高速抽取全量 288x512 影像快取 ＋ 144x256 高解析 4 老師蒸餾標籤！
  - Teacher 1: SegFormer-B0 (nvidia/segformer-b0-finetuned-cityscapes-512-1024) -> 8 類 144x256 SemSeg + Road Center X
  - Teacher 2: DepthAnythingV2-Small (depth-anything/Depth-Anything-V2-Small-hf) -> P5-P95 時序平滑 144x256 Depth
  - Teacher 3: YOLO11n (ultralytics) -> 18x32 CenterNet 偵測熱圖 + Box WH
  - Teacher 4: MobileCLIP-S0 / OpenCLIP -> 512 維開放語意向量
  - 輸出全存為 memmap 檔案至 `./v2_cache/`，供 Step 2 & Step 3 零 IO 瓶頸極速訓練！
"""
import argparse
import json
import os
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models_v2_f1 import IMG_H, IMG_W, SEM_H, SEM_W, DET_H, DET_W, NUM_DET_CLASSES, NUM_GAME_STATES, ACT_DIM

# Map Cityscapes 19 classes -> our 8 unified GTA classes:
# 0:Other, 1:Sky, 2:Road, 3:Vehicle, 4:Wall/Bldg, 5:Vegetation, 6:Water, 7:Person
CITYSCAPES_TO_8 = np.array([
    2,  # 0 road -> Road
    0,  # 1 sidewalk -> Other (keep sidewalk distinct from asphalt road!)
    4,  # 2 building -> Wall/Bldg
    4,  # 3 wall -> Wall/Bldg
    4,  # 4 fence -> Wall/Bldg
    4,  # 5 pole -> Wall/Bldg
    0,  # 6 traffic light -> Other
    0,  # 7 traffic sign -> Other
    5,  # 8 vegetation -> Vegetation
    5,  # 9 terrain -> Vegetation
    1,  # 10 sky -> Sky
    7,  # 11 person -> Person
    7,  # 12 rider -> Person
    3,  # 13 car -> Vehicle
    3,  # 14 truck -> Vehicle
    3,  # 15 bus -> Vehicle
    3,  # 16 train -> Vehicle
    3,  # 17 motorcycle -> Vehicle
    3,  # 18 bicycle -> Vehicle
], dtype=np.uint8)


def extract_frames_memmap(bundle_dir: str, cache_dir: str, include_84k_stride: int = 3):
    """
    將三類訓練資料寫成單一 288x512 RGB uint8 memmap：
      - domain_id=0: 原生 640x360 PS5 Episode（49 支全量，含完整 10D 手把 + S0 路由/反射 + 清洗後 9 狀態 + QTE）
      - domain_id=2: 歷史挖掘純淨 854x480 稀有場景片段（水域/大地圖/選單/夜間/停車場，強化視覺與狀態頭，Step 3 策略自動遮蔽）
      - domain_id=1: 選配 gta6_driving_84k 開車資料（每 stride 幀取 1）
    """
    os.makedirs(cache_dir, exist_ok=True)
    meta_json = json.load(open(os.path.join(bundle_dir, "manifest.json")))
    ps5_lbl = dict(np.load(os.path.join(bundle_dir, "ps5_v2_labels.npz")))
    n_ps5 = len(ps5_lbl["ep_id"])

    # Bonus mined clean 854x480 historical clips (pre-sampled indices stored in bonus_v2_labels.npz if present)
    bonus_npz = os.path.join(bundle_dir, "bonus_v2_labels.npz")
    has_bonus = os.path.exists(bonus_npz) and len(meta_json.get("bonus_clips", [])) > 0
    bonus_lbl = dict(np.load(bonus_npz)) if has_bonus else None
    n_bonus = len(bonus_lbl["ep_id"]) if has_bonus else 0

    # Optional 84K auxiliary driving frames
    d84_dir = os.path.join(bundle_dir, "gta6_driving_84k")
    has_84k = include_84k_stride > 0 and os.path.exists(os.path.join(d84_dir, "video_256x144_v1.mp4"))
    n_84k = 0
    v84_meta = []
    if has_84k:
        import pandas as pd
        df = pd.read_parquet(os.path.join(d84_dir, "actions.parquet"))
        for vname in ["video_256x144_v1.mp4", "video_256x144_v2.mp4"]:
            vp = os.path.join(d84_dir, vname)
            cap = cv2.VideoCapture(vp)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            v84_meta.append((vp, nf))
        n_84k = sum((nf + include_84k_stride - 1) // include_84k_stride for _, nf in v84_meta)
    else:
        df = None

    # Optional OpenMOSS-Team/GTAVI-preview (fetched directly on GCP via gcp_step0_fetch_openmoss.py)
    om_npz = os.path.join(bundle_dir, "openmoss_v2_labels.npz")
    om_man_p = os.path.join(bundle_dir, "openmoss_manifest.json")
    has_om = os.path.exists(om_npz) and os.path.exists(om_man_p)
    om_lbl = dict(np.load(om_npz)) if has_om else None
    om_clips = json.load(open(om_man_p)).get("clips", []) if has_om else []
    n_om = len(om_lbl["ep_id"]) if has_om else 0

    total_n = n_ps5 + n_bonus + n_84k + n_om
    print(f"[Step1] Extracting {total_n:,} frames (PS5={n_ps5:,} + BonusHistHD={n_bonus:,} + Aux84K={n_84k:,} + OpenMOSS={n_om:,}) -> {IMG_H}x{IMG_W} RGB memmap...", flush=True)

    mm_path = os.path.join(cache_dir, "frames_288x512_rgb.u8")
    mm = np.memmap(mm_path, dtype=np.uint8, mode="w+", shape=(total_n, IMG_H, IMG_W, 3))

    # Episode-level 80/10/10 leak-free split for ALL PS5 frames
    n_eps = len(meta_json["episodes"])
    ep_to_split = {}
    for e in meta_json["episodes"]:
        eid = e["ep_id"]
        ep_to_split[eid] = 1 if (eid % 10 == 8) else (2 if (eid % 10 == 9) else 0)

    cursor = 0
    for ep in tqdm(meta_json["episodes"], desc="Decoding PS5 640x360"):
        vp = os.path.join(bundle_dir, ep["bundle_mp4"])
        cap = cv2.VideoCapture(vp)
        nf = ep["frames"]
        for _ in range(nf):
            ok, bgr = cap.read()
            if not ok:
                mm[cursor] = mm[max(0, cursor - 1)]
            else:
                mm[cursor] = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            cursor += 1
        cap.release()

    # Decode bonus clean 854x480 clips at their exact sampled frame indices
    bonus_ep_offset = n_eps
    if has_bonus:
        for bc in tqdm(meta_json["bonus_clips"], desc="Decoding Bonus 854x480 Clean"):
            vp = os.path.join(bundle_dir, bc["bundle_mp4"])
            cap = cv2.VideoCapture(vp)
            stride = int(bc["stride"])
            nf_total = int(bc["orig_frames"])
            nf_keep = int(bc["sampled_frames"])
            kept = 0
            for fi in range(nf_total):
                ok, bgr = cap.read()
                if not ok:
                    break
                if fi % stride == 0 and kept < nf_keep:
                    mm[cursor] = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    cursor += 1
                    kept += 1
            while kept < nf_keep:
                mm[cursor] = mm[max(0, cursor - 1)]
                cursor += 1
                kept += 1
            cap.release()

    # Build unified metadata arrays
    ep_id = np.zeros((total_n,), dtype=np.int32)
    split_id = np.zeros((total_n,), dtype=np.uint8)
    domain_id = np.zeros((total_n,), dtype=np.uint8)  # 0=PS5_HD, 1=GTA6_84K, 2=BONUS_HIST_HD, 3=OPENMOSS_720P
    has_action = np.zeros((total_n,), dtype=np.uint8)
    has_buttons = np.zeros((total_n,), dtype=np.uint8)
    act16 = np.zeros((total_n, ACT_DIM), dtype=np.float32)
    game_state13 = np.zeros((total_n, NUM_GAME_STATES), dtype=np.uint8)
    qte_cls = np.zeros((total_n,), dtype=np.uint8)
    nav_hint = np.zeros((total_n,), dtype=np.float32)
    has_gps = np.zeros((total_n,), dtype=np.uint8)
    risk_05s = np.zeros((total_n,), dtype=np.uint8)
    stuck_flag = np.zeros((total_n,), dtype=np.uint8)
    ts_sec = np.zeros((total_n,), dtype=np.float32)
    s0_route = np.full((total_n,), -1, dtype=np.int8)
    s0_act16 = np.zeros((total_n, ACT_DIM), dtype=np.float32)
    s0_act_valid = np.zeros((total_n,), dtype=np.uint8)

    def _pad_state13(d_obj):
        arr = d_obj["game_state13"] if "game_state13" in d_obj else (d_obj["game_state12"] if "game_state12" in d_obj else d_obj["game_state9"])
        if arr.shape[1] == NUM_GAME_STATES:
            return arr
        out = np.zeros((arr.shape[0], NUM_GAME_STATES), dtype=np.uint8)
        out[:, : arr.shape[1]] = arr
        return out

    ep_id[:n_ps5] = ps5_lbl["ep_id"]
    split_id[:n_ps5] = np.array([ep_to_split[int(e)] for e in ps5_lbl["ep_id"]], dtype=np.uint8)
    domain_id[:n_ps5] = 0
    has_action[:n_ps5] = 1
    has_buttons[:n_ps5] = 1
    act16[:n_ps5] = ps5_lbl["act16"]
    game_state13[:n_ps5] = _pad_state13(ps5_lbl)
    qte_cls[:n_ps5] = ps5_lbl["qte_cls"]
    nav_hint[:n_ps5] = ps5_lbl["nav_hint"]
    has_gps[:n_ps5] = ps5_lbl["has_gps"]
    risk_05s[:n_ps5] = ps5_lbl["risk_05s"]
    stuck_flag[:n_ps5] = ps5_lbl["stuck_flag"]
    ts_sec[:n_ps5] = ps5_lbl["timestamp_sec"]
    s0_route[:n_ps5] = ps5_lbl["s0_route"]
    s0_act16[:n_ps5] = ps5_lbl["s0_act16"]
    s0_act_valid[:n_ps5] = ps5_lbl["s0_act_valid"]

    if has_bonus:
        b0, b1 = n_ps5, n_ps5 + n_bonus
        ep_id[b0:b1] = bonus_lbl["ep_id"] + bonus_ep_offset
        split_id[b0:b1] = bonus_lbl["split_id"]
        domain_id[b0:b1] = 2
        has_action[b0:b1] = 0   # Vision-only! Never inject zero actions into WorldModel policy!
        has_buttons[b0:b1] = 0
        game_state13[b0:b1] = _pad_state13(bonus_lbl)
        qte_cls[b0:b1] = bonus_lbl["qte_cls"]
        nav_hint[b0:b1] = bonus_lbl["nav_hint"]
        has_gps[b0:b1] = bonus_lbl["has_gps"]
        ts_sec[b0:b1] = bonus_lbl["timestamp_sec"]

    if has_84k:
        row_off = 0
        aux_ep = n_eps + len(meta_json.get("bonus_clips", []))
        for vp, nf in v84_meta:
            cap = cv2.VideoCapture(vp)
            for fi in tqdm(range(nf), desc=f"Decoding {os.path.basename(vp)}"):
                ok, bgr = cap.read()
                if fi % include_84k_stride == 0 and cursor < total_n:
                    if ok:
                        mm[cursor] = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
                    ep_id[cursor] = aux_ep
                    split_id[cursor] = 0 if fi < int(nf * 0.85) else (1 if fi < int(nf * 0.92) else 2)
                    domain_id[cursor] = 1
                    has_action[cursor] = 1
                    has_buttons[cursor] = 0  # 84K only has steer/throttle/brake — mask out button loss!
                    ridx = min(len(df) - 1, row_off + fi)
                    r = df.iloc[ridx]
                    steer = float(r.get("steer", r.get("lx", 0.0)))
                    r2 = float(r.get("r2", r.get("throttle", 0.0)))
                    l2 = float(r.get("l2", r.get("brake", 0.0)))
                    act16[cursor, :6] = [steer, 0.0, 0.0, 0.0, np.clip(r2, 0, 1), np.clip(l2, 0, 1)]
                    game_state13[cursor, 3] = 1  # in_vehicle
                    ts_sec[cursor] = fi / 30.0
                    cursor += 1
            cap.release()
            row_off += nf
            aux_ep += 1

    if has_om:
        om_ep_off = n_eps + len(meta_json.get("bonus_clips", [])) + len(v84_meta)
        om0 = cursor
        for oc in tqdm(om_clips, desc="Decoding OpenMOSS GTAVI-preview 720p"):
            vp = os.path.join(bundle_dir, oc["bundle_mp4"])
            cap = cv2.VideoCapture(vp)
            stride = int(oc.get("stride", 2))
            nf_keep = int(oc["sampled_frames"])
            kept = 0
            fi = 0
            while kept < nf_keep:
                ok, bgr = cap.read()
                if not ok:
                    mm[cursor] = mm[max(0, cursor - 1)]
                    cursor += 1
                    kept += 1
                    continue
                if fi % stride == 0:
                    mm[cursor] = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    cursor += 1
                    kept += 1
                fi += 1
            cap.release()
        om1 = om0 + n_om
        ep_id[om0:om1] = om_lbl["ep_id"] + om_ep_off
        split_id[om0:om1] = om_lbl["split_id"]
        domain_id[om0:om1] = 3
        # Vision + GameState13 diversity boost (only enable WorldModel action loss if nonzero actions exist)
        om_has_act = 1 if float(np.abs(om_lbl["act16"]).sum()) > 10.0 else 0
        has_action[om0:om1] = om_has_act
        has_buttons[om0:om1] = om_has_act
        act16[om0:om1] = om_lbl["act16"]
        game_state13[om0:om1] = _pad_state13(om_lbl)
        ts_sec[om0:om1] = om_lbl["timestamp_sec"]

    mm.flush()
    np.savez_compressed(
        os.path.join(cache_dir, "v2_meta.npz"),
        total_n=total_n,
        ep_id=ep_id,
        split_id=split_id,
        domain_id=domain_id,
        has_action=has_action,
        has_buttons=has_buttons,
        act16=act16,
        game_state13=game_state13,
        qte_cls=qte_cls,
        nav_hint=nav_hint,
        has_gps=has_gps,
        risk_05s=risk_05s,
        stuck_flag=stuck_flag,
        ts_sec=ts_sec,
        s0_route=s0_route,
        s0_act16=s0_act16,
        s0_act_valid=s0_act_valid,
    )
    print(f"[Step1] Frame memmap done: {total_n:,} frames -> {mm_path}", flush=True)
    return total_n


@torch.no_grad()
def run_teachers_gpu(cache_dir: str, total_n: int, batch_size: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
    meta = dict(np.load(os.path.join(cache_dir, "v2_meta.npz")))
    ep_id = meta["ep_id"]

    # 1. SegFormer-B0 -> 144x256 SemSeg + Road Center X
    sem_path = os.path.join(cache_dir, "teacher_sem_144x256.u8")
    road_cx_path = os.path.join(cache_dir, "teacher_road_cx.f32")
    if not os.path.exists(sem_path):
        from transformers import SegformerForSemanticSegmentation
        print("[Teacher 1/4] Running SegFormer-B0 -> 144x256 SemSeg + RoadCX...", flush=True)
        seg = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024").to(device).eval()
        lut = torch.from_numpy(CITYSCAPES_TO_8).to(device)
        sem_mm = np.memmap(sem_path, dtype=np.uint8, mode="w+", shape=(total_n, SEM_H, SEM_W))
        road_cx = np.zeros((total_n,), dtype=np.float32)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        for i in tqdm(range(0, total_n, batch_size), desc="SegFormer"):
            j = min(total_n, i + batch_size)
            x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
            x = (x - mean) / std
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = seg(pixel_values=x).logits
            logits = F.interpolate(logits, size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)
            cls8 = lut[logits.argmax(dim=1)].cpu().numpy()
            sem_mm[i:j] = cls8
            # Compute lower-mid asphalt Road centroid X in [-1, 1] (y in 45%..78% avoids ego hood!)
            y0, y1 = int(SEM_H * 0.45), int(SEM_H * 0.78)
            for bi in range(j - i):
                ys, xs = np.where(cls8[bi, y0:y1, :] == 2)
                road_cx[i + bi] = float((xs.mean() / (SEM_W - 1)) * 2.0 - 1.0) if len(xs) > 30 else 0.0
        sem_mm.flush()
        road_cx.astype(np.float32).tofile(road_cx_path)
        del seg
        torch.cuda.empty_cache()

    # 2. DepthAnythingV2-Small -> 144x256 P5-P95 Temporal-Smoothed Depth
    dep_path = os.path.join(cache_dir, "teacher_depth_144x256.f16")
    if not os.path.exists(dep_path):
        from transformers import AutoModelForDepthEstimation
        print("[Teacher 2/4] Running DepthAnythingV2-Small -> 144x256 Depth...", flush=True)
        dep_m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()
        dep_mm = np.memmap(dep_path, dtype=np.float16, mode="w+", shape=(total_n, SEM_H, SEM_W))
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        p5_ema, p95_ema, prev_ep = None, None, -1

        for i in tqdm(range(0, total_n, batch_size), desc="DepthAnythingV2"):
            j = min(total_n, i + batch_size)
            x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
            x = F.interpolate(x, size=(280, 504), mode="bilinear", align_corners=False)  # divisible by 14
            x = (x - mean) / std
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                d = dep_m(pixel_values=x).predicted_depth
            d = F.interpolate(d.unsqueeze(1), size=(SEM_H, SEM_W), mode="bilinear", align_corners=False).squeeze(1).float().cpu().numpy()
            for bi in range(j - i):
                ep = int(ep_id[i + bi])
                p5, p95 = float(np.percentile(d[bi], 5)), float(np.percentile(d[bi], 95))
                if ep != prev_ep or p5_ema is None:
                    p5_ema, p95_ema, prev_ep = p5, p95, ep
                else:
                    p5_ema = 0.85 * p5_ema + 0.15 * p5
                    p95_ema = 0.85 * p95_ema + 0.15 * p95
                norm_d = np.clip((d[bi] - p5_ema) / max(1e-4, p95_ema - p5_ema), 0.0, 1.0)
                dep_mm[i + bi] = norm_d.astype(np.float16)
        dep_mm.flush()
        del dep_m
        torch.cuda.empty_cache()

    # 3. YOLO11n -> 36x64 CenterNet Heatmap (6 cls, Upgrade A 4x density!) + Box WH
    det_hm_path = os.path.join(cache_dir, "teacher_det_hm_36x64.f16")
    det_wh_path = os.path.join(cache_dir, "teacher_det_wh_36x64.f16")
    if not os.path.exists(det_hm_path):
        from ultralytics import YOLO
        print("[Teacher 3/4] Running YOLO11n -> 36x64 CenterNet Targets (4x Upgrade A)...", flush=True)
        yolo = YOLO("yolo11n.pt")
        hm_mm = np.memmap(det_hm_path, dtype=np.float16, mode="w+", shape=(total_n, NUM_DET_CLASSES, DET_H, DET_W))
        wh_mm = np.memmap(det_wh_path, dtype=np.float16, mode="w+", shape=(total_n, 2, DET_H, DET_W))
        VEH_IDS = {2, 3, 5, 7}
        PED_IDS = {0}
        for i in tqdm(range(0, total_n, batch_size), desc="YOLO11n"):
            j = min(total_n, i + batch_size)
            imgs_bgr = [cv2.cvtColor(np.array(frames[k]), cv2.COLOR_RGB2BGR) for k in range(i, j)]
            preds = yolo.predict(imgs_bgr, imgsz=512, conf=0.25, verbose=False, device=0 if device.type == "cuda" else "cpu")
            for bi, res in enumerate(preds):
                hm = np.zeros((NUM_DET_CLASSES, DET_H, DET_W), dtype=np.float32)
                wh = np.zeros((2, DET_H, DET_W), dtype=np.float32)
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxyn = res.boxes.xyxyn.cpu().numpy()
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    for b, c in zip(xyxyn, clss):
                        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                        bw, bh = b[2] - b[0], b[3] - b[1]
                        if cx < 0.24 and cy > 0.68:
                            continue  # mask minimap false positives!
                        t_cls = 0 if c in VEH_IDS else (1 if c in PED_IDS else 2)
                        gx = int(np.clip(cx * DET_W, 0, DET_W - 1))
                        gy = int(np.clip(cy * DET_H, 0, DET_H - 1))
                        hm[t_cls, gy, gx] = 1.0
                        wh[0, gy, gx] = bw
                        wh[1, gy, gx] = bh
                hm_mm[i + bi] = hm.astype(np.float16)
                wh_mm[i + bi] = wh.astype(np.float16)
        hm_mm.flush()
        wh_mm.flush()
        del yolo
        torch.cuda.empty_cache()

    # 4. OpenCLIP / MobileCLIP-S0 -> 512D embeddings
    clip_path = os.path.join(cache_dir, "teacher_clip_512.f16")
    if not os.path.exists(clip_path):
        import open_clip
        print("[Teacher 4/4] Running MobileCLIP-S0 -> 512D Open-Vocab Embeddings...", flush=True)
        model_c, _, _ = open_clip.create_model_and_transforms("MobileCLIP-S1", pretrained="datacompdr")
        model_c = model_c.to(device).eval()
        clip_mm = np.memmap(clip_path, dtype=np.float16, mode="w+", shape=(total_n, 512))
        for i in tqdm(range(0, total_n, batch_size * 2), desc="MobileCLIP-S1"):
            j = min(total_n, i + batch_size * 2)
            x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                emb = F.normalize(model_c.encode_image(x), dim=-1)
            clip_mm[i:j] = emb.float().cpu().numpy().astype(np.float16)
        clip_mm.flush()
        del model_c
        torch.cuda.empty_cache()

    print("[Step1] ALL 4 HIGH-RES TEACHERS EXTRACTED SUCCESSFULLY!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", default=".")
    ap.add_argument("--cache-dir", default="./v2_cache")
    ap.add_argument("--aux-84k-stride", type=int, default=3, help="Stride for 84K driving dataset (0 to disable)")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    meta_p = os.path.join(args.cache_dir, "v2_meta.npz")
    if os.path.exists(meta_p):
        total_n = int(np.load(meta_p)["total_n"])
        print(f"[Step1] Reusing existing frame memmap (total_n={total_n:,})", flush=True)
    else:
        total_n = extract_frames_memmap(args.bundle_dir, args.cache_dir, include_84k_stride=args.aux_84k_stride)
    run_teachers_gpu(args.cache_dir, total_n, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
