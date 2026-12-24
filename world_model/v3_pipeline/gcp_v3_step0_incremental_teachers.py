#!/usr/bin/env python3
"""
V3 Stage 0 — Incremental Teacher Extraction & Unified 125K V3 Cache Builder (`gcp_v3_step0_incremental_teachers.py`):
  - ZERO wasted compute: reuses ALL 97K teachers from `v2_1_teacher_cache_97k/`!
  - Runs 4-Teacher GPU extraction ONLY on the new audited ~28K clean human frames (~7-9 min on L4 24GB!):
      1. ADE20K SegFormer-B2 (`nvidia/segformer-b2-finetuned-ade-512-512`) -> populates Class 6 `Water` (water/sea/river/lake/pool) + Road + Sky + Vehicle + Person!
      2. Depth-Anything-V2-Large-hf (336x588, strict per-frame p2..p98, identical to 97K!)
      3. YOLO11n -> 2D Gaussian CenterNet `hm/wh` + raw top-6 object boxes!
      4. MobileCLIP-S1 (`datacompdr`, 512D)
  - Computes unified `cam_pose [total_n, 3]` (`[pitch_norm, horizon_y, is_topdown]`) from Depth + SemSeg across ALL ~125K frames!
  - Extracts Top-6 object boxes `[total_n, 6, 6]` (`[cx, cy, w, h, cls, conf]`) across ALL ~125K frames (directly from YOLO on new frames, fast peak-decode from cached `det_hm/wh` on 97K) for REAL 32-Slot Ego-Centric Object Memory in Stage 2!
  - Exports `v3_step0_water_campose_audit.jpg` so we visually verify Water masks + Depth + CamPose BEFORE Stage 1 starts!
"""
import argparse
import json
import math
import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

IMG_H, IMG_W = 288, 512
SEM_H, SEM_W = 144, 256
DET_H, DET_W = 36, 64
NUM_DET_CLASSES = 6
NUM_GAME_STATES = 13
ACT_DIM = 16
MAX_OBJ_BOXES = 6

# ADE20K (150 classes) -> our 8 SEM_CLASSES:
# ['0:Other', '1:Sky', '2:Road', '3:Vehicle', '4:Wall/Bldg', '5:Vegetation', '6:Water', '7:Person']
# V3.1 fix: ADE20K class 11 (sidewalk) is EXCLUDED from Road (mapped to 0:Other) so road_cx stays strictly on asphalt!
ADE20K_TO_8 = np.zeros((150,), dtype=np.uint8)
ADE20K_TO_8[2] = 1                                         # sky -> Sky
for c in [6, 52, 54, 91]: ADE20K_TO_8[c] = 2               # road, path, runway, dirt track -> Road (11:sidewalk -> 0:Other!)
for c in [20, 76, 80, 83, 102, 116, 127]: ADE20K_TO_8[c] = 3  # car, boat, bus, truck, van, minibike, bike -> Vehicle
for c in [0, 1, 25, 32, 48, 84]: ADE20K_TO_8[c] = 4        # wall, building, house, fence, skyscraper, tower -> Wall/Bldg
for c in [4, 9, 13, 17, 29, 46, 66]: ADE20K_TO_8[c] = 5    # tree, grass, earth, plant, field, sand, flower -> Vegetation
for c in [21, 26, 60, 109, 113, 128]: ADE20K_TO_8[c] = 6   # water, sea, river, pool, waterfall, lake -> Water!
ADE20K_TO_8[12] = 7                                        # person -> Person


def splat_gaussian_2d(hm_c: np.ndarray, cx: int, cy: int, sigma: float):
    r = max(1, int(math.ceil(3.0 * sigma)))
    H, W = hm_c.shape
    y0, y1 = max(0, cy - r), min(H, cy + r + 1)
    x0, x1 = max(0, cx - r), min(W, cx + r + 1)
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    hm_c[y0:y1, x0:x1] = np.maximum(hm_c[y0:y1, x0:x1], g)


def compute_cam_pose_from_depth_sem(dep_144: np.ndarray, sem_144: np.ndarray):
    """
    Zero-human-label geometric `cam_pose` estimator:
    Returns `[pitch_norm in [-1, 1], horizon_y in [0, 1], is_topdown in {0, 1}]`.
      - pitch_norm < -0.45: top-down 45°+ looking down at ground/water
      - pitch_norm ~  0.00: normal flat forward horizon
      - pitch_norm > +0.45: looking up at sky
    """
    H, W = dep_144.shape
    d = dep_144.astype(np.float32)
    # Row-wise median depth profile (DepthAnythingV2: higher value = closer, lower = farther!)
    row_med = np.median(d, axis=1)  # [144]
    top_d = float(np.median(row_med[: H // 3]))
    bot_d = float(np.median(row_med[2 * H // 3 :]))
    # Depth contrast (bot - top): large positive when flat forward (bottom close, top far sky/horizon);
    # small or negative when top-down (whole screen is near ground/water) or looking straight up at sky!
    depth_contrast = bot_d - top_d

    sky_top25 = float((sem_144[: H // 4] == 1).mean())
    sky_top50 = float((sem_144[: H // 2] == 1).mean())
    sky_all = float((sem_144 == 1).mean())
    ground_all = float(((sem_144 == 2) | (sem_144 == 6) | (sem_144 == 5)).mean())
    ground_top50 = float(((sem_144[: H // 2] == 2) | (sem_144[: H // 2] == 6) | (sem_144[: H // 2] == 5)).mean())
    top_is_near_surface = (top_d >= 0.30)  # excludes distant night sky / gray fog sky where top_d is low

    # Estimate horizon_y: lowest row where sky >= 20% OR steepest depth transition
    sky_rows = (sem_144 == 1).mean(axis=1)
    sky_idx = np.where(sky_rows >= 0.15)[0]
    if len(sky_idx) > 0:
        horizon_y = float(np.clip((sky_idx[-1] + 1) / float(H), 0.02, 0.95))
    else:
        # No sky -> either top-down or indoors; check vertical depth gradient peak
        grad = np.diff(row_med)
        horizon_y = float(np.clip(int(np.argmax(np.abs(grad))) / float(H), 0.02, 0.95))

    # Map horizon_y & sky ratio to smooth pitch_norm in [-1, 1]
    # Normal GTA flat third-person horizon sits around y = 0.36..0.46 -> pitch_norm ~ 0.0
    if sky_all > 0.52 and sky_top50 > 0.72:
        # Looking up at the sky!
        pitch_norm = float(np.clip(0.35 + (sky_all - 0.50) * 1.5, 0.35, 1.0))
        is_topdown = 0.0
    elif (
        sky_top25 < 0.03
        and sky_all < 0.06
        and depth_contrast >= 0.06
        and depth_contrast < 0.28
        and (ground_top50 >= 0.35 or (ground_all >= 0.45 and top_is_near_surface))
    ):
        # True Top-down 45°+ (no sky, near ground/floor/water dominates upper half, positive bot>top depth slope).
        # Explicitly excludes dark night skies, gray fog sky (looking up), garages/ceilings, and overpasses!
        td_strength = np.clip((0.28 - depth_contrast) * 2.2 + 0.35 * ground_top50, 0.40, 1.0)
        pitch_norm = float(-td_strength)
        is_topdown = 1.0
    else:
        # Smooth continuous pitch from horizon_y (0.42 = 0.0; 0.05 = -0.8; 0.80 = +0.8)
        pitch_norm = float(np.clip((horizon_y - 0.42) * 2.0, -0.95, 0.95))
        is_topdown = 1.0 if (
            pitch_norm < -0.52
            and sky_top25 < 0.03
            and sky_all < 0.06
            and depth_contrast >= 0.06
            and (ground_top50 >= 0.35 or (ground_all >= 0.45 and top_is_near_surface))
        ) else 0.0

    return np.array([pitch_norm, horizon_y, is_topdown], dtype=np.float32)


def extract_top6_boxes_from_hm(hm_c: np.ndarray, wh_c: np.ndarray, max_boxes: int = MAX_OBJ_BOXES):
    """Fast CPU extraction of Top-6 object boxes `[cx, cy, w, h, cls, conf]` from cached 36x64 CenterNet heatmaps."""
    # hm_c: [6, 36, 64], wh_c: [2, 36, 64]
    boxes = np.zeros((max_boxes, 6), dtype=np.float32)
    # Exclude lower-left minimap (cx < 0.24 & cy > 0.72 -> x < 15, y > 26)
    hm = hm_c.astype(np.float32).copy()
    hm[:, 26:, :15] = 0.0
    # 3x3 local peak NMS using simple neighbor compare
    cands = []
    for cls_id in range(hm.shape[0]):
        m = hm[cls_id]
        mx = float(m.max())
        if mx < 0.35:
            continue
        ys, xs = np.where(m >= 0.35)
        for y, x in zip(ys, xs):
            v = float(m[y, x])
            y0, y1 = max(0, y - 1), min(DET_H, y + 2)
            x0, x1 = max(0, x - 1), min(DET_W, x + 2)
            if v >= float(m[y0:y1, x0:x1].max()) - 1e-6:
                cands.append((v, cls_id, x, y))
    cands.sort(reverse=True)
    for k, (conf, cls_id, x, y) in enumerate(cands[:max_boxes]):
        boxes[k] = [
            (x + 0.5) / float(DET_W),
            (y + 0.5) / float(DET_H),
            float(np.clip(wh_c[0, y, x], 0.02, 1.0)),
            float(np.clip(wh_c[1, y, x], 0.02, 1.0)),
            float(cls_id),
            conf,
        ]
    return boxes


@torch.no_grad()
def run_incremental_teachers_on_new(new_frames_mm, new_out_dir, n_new, batch_size=48):
    os.makedirs(new_out_dir, exist_ok=True)
    done_flag = os.path.join(new_out_dir, "_teachers_new_done.json")
    if os.path.exists(done_flag):
        print(f"[Stage0] Reusing already-extracted new teachers in {new_out_dir}", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # 1. ADE20K SegFormer-B2 (EXPLICIT WATER CLASS 6!)
    print("[Stage0] 1/4 Running ADE20K SegFormer-B2 (Water-Aware SemSeg) on new frames...", flush=True)
    from transformers import SegformerForSemanticSegmentation
    seg_m = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512").to(device).eval()
    ade_lut = torch.from_numpy(ADE20K_TO_8).to(device)
    sem_mm = np.memmap(os.path.join(new_out_dir, "new_sem_144x256.u8"), dtype=np.uint8, mode="w+", shape=(n_new, SEM_H, SEM_W))
    road_cx = np.zeros((n_new,), dtype=np.float32)
    has_road = np.zeros((n_new,), dtype=np.uint8)
    water_frac = np.zeros((n_new,), dtype=np.float32)

    for i in tqdm(range(0, n_new, batch_size), desc="New ADE20K SegFormer-B2"):
        j = min(n_new, i + batch_size)
        x = torch.from_numpy(np.array(new_frames_mm[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
        xn = (F.interpolate(x, size=(288, 512), mode="bilinear", align_corners=False) - mean) / std
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = seg_m(pixel_values=xn).logits
        logits = F.interpolate(logits.float(), size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)
        pred8 = ade_lut[logits.argmax(dim=1).clamp(0, 149)].cpu().numpy().astype(np.uint8)
        pred8[:, int(SEM_H * 0.68):, :int(SEM_W * 0.24)] = 0  # mask lower-left GTA minimap HUD!
        sem_mm[i:j] = pred8
        for k in range(j - i):
            p = pred8[k]
            water_frac[i + k] = float((p == 6).mean())
            rm = (p[SEM_H // 2 :, :] == 2)
            if rm.sum() >= 60:
                xs = np.where(rm)[1]
                road_cx[i + k] = float((xs.mean() / SEM_W) * 2.0 - 1.0)
                has_road[i + k] = 1
    sem_mm.flush()
    road_cx.tofile(os.path.join(new_out_dir, "new_road_cx.f32"))
    has_road.tofile(os.path.join(new_out_dir, "new_has_road.u8"))
    water_frac.tofile(os.path.join(new_out_dir, "new_water_frac.f32"))
    print(f"[Stage0] ADE20K Water stats: frames with >5% water = {int((water_frac > 0.05).sum()):,} / {n_new:,}", flush=True)
    del seg_m
    torch.cuda.empty_cache()

    # 2. Depth-Anything-V2-Large-hf (per-frame p2..p98, identical to 97K!)
    print("[Stage0] 2/4 Running Depth-Anything-V2-Large-hf on new frames...", flush=True)
    from transformers import AutoModelForDepthEstimation
    dep_m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf").to(device).eval()
    dep_mm = np.memmap(os.path.join(new_out_dir, "new_depth_144x256.f16"), dtype=np.float16, mode="w+", shape=(n_new, SEM_H, SEM_W))
    db = max(12, batch_size // 3)
    for i in tqdm(range(0, n_new, db), desc="New Depth-Anything-V2-Large"):
        j = min(n_new, i + db)
        x = torch.from_numpy(np.array(new_frames_mm[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
        xn = (F.interpolate(x, size=(336, 588), mode="bilinear", align_corners=False) - mean) / std
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            pd_out = dep_m(pixel_values=xn).predicted_depth
        pd_out = F.interpolate(pd_out.unsqueeze(1).float(), size=(SEM_H, SEM_W), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
        for k in range(j - i):
            d = pd_out[k]
            p2, p98 = np.percentile(d, 2), np.percentile(d, 98)
            dep_mm[i + k] = np.clip((d - p2) / max(p98 - p2, 1e-4), 0.0, 1.0).astype(np.float16)
    dep_mm.flush()
    del dep_m
    torch.cuda.empty_cache()

    # 3. YOLO11n -> CenterNet 2D Gaussian hm/wh + raw Top-6 boxes!
    print("[Stage0] 3/4 Running YOLO11n (CenterNet + Top-6 Object Boxes) on new frames...", flush=True)
    from ultralytics import YOLO
    ym = YOLO("yolo11n.pt")
    hm_mm = np.memmap(os.path.join(new_out_dir, "new_det_hm_36x64.f16"), dtype=np.float16, mode="w+", shape=(n_new, NUM_DET_CLASSES, DET_H, DET_W))
    wh_mm = np.memmap(os.path.join(new_out_dir, "new_det_wh_36x64.f16"), dtype=np.float16, mode="w+", shape=(n_new, 2, DET_H, DET_W))
    boxes_mm = np.memmap(os.path.join(new_out_dir, "new_obj_boxes_6x6.f32"), dtype=np.float32, mode="w+", shape=(n_new, MAX_OBJ_BOXES, 6))
    COCO_TO_DET = {2: 0, 5: 0, 7: 0, 3: 0, 8: 0, 0: 1, 9: 2, 11: 2}  # car/bus/truck/moto/boat->0, person->1, traffic light/stop->2
    for i in tqdm(range(0, n_new, 64), desc="New YOLO11n"):
        j = min(n_new, i + 64)
        imgs = [cv2.cvtColor(np.array(new_frames_mm[k]), cv2.COLOR_RGB2BGR) for k in range(i, j)]
        results = ym.predict(imgs, imgsz=512, conf=0.22, verbose=False, device=0 if device.type == "cuda" else "cpu")
        for k, res in enumerate(results):
            hm_f = np.zeros((NUM_DET_CLASSES, DET_H, DET_W), dtype=np.float32)
            wh_f = np.zeros((2, DET_H, DET_W), dtype=np.float32)
            b_list = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                for (cxn, cyn, wn, hn), cl, cf in zip(xywhn, clss, confs):
                    if cl not in COCO_TO_DET:
                        continue
                    if cxn < 0.24 and cyn > 0.72:  # strictly exclude lower-left minimap!
                        continue
                    dc = COCO_TO_DET[cl]
                    gx = int(np.clip(cxn * DET_W, 0, DET_W - 1))
                    gy = int(np.clip(cyn * DET_H, 0, DET_H - 1))
                    sigma = max(1.0, min(3.2, 0.22 * math.sqrt((wn * DET_W) * (hn * DET_H))))
                    splat_gaussian_2d(hm_f[dc], gx, gy, sigma)
                    wh_f[0, gy, gx] = wn
                    wh_f[1, gy, gx] = hn
                    b_list.append((float(cf), float(cxn), float(cyn), float(wn), float(hn), float(dc)))
            hm_mm[i + k] = hm_f.astype(np.float16)
            wh_mm[i + k] = wh_f.astype(np.float16)
            b_list.sort(reverse=True)
            b_arr = np.zeros((MAX_OBJ_BOXES, 6), dtype=np.float32)
            for bi, (cf, cxn, cyn, wn, hn, dc) in enumerate(b_list[:MAX_OBJ_BOXES]):
                b_arr[bi] = [cxn, cyn, wn, hn, dc, cf]
            boxes_mm[i + k] = b_arr
    hm_mm.flush(); wh_mm.flush(); boxes_mm.flush()
    del ym
    torch.cuda.empty_cache()

    # 4. MobileCLIP-S1 (512D)
    print("[Stage0] 4/4 Running MobileCLIP-S1 (512D) on new frames...", flush=True)
    import open_clip
    cm, _, _ = open_clip.create_model_and_transforms("MobileCLIP-S1", pretrained="datacompdr")
    cm = cm.to(device).eval()
    clip_mm = np.memmap(os.path.join(new_out_dir, "new_clip_512.f16"), dtype=np.float16, mode="w+", shape=(n_new, 512))
    for i in tqdm(range(0, n_new, 128), desc="New MobileCLIP-S1"):
        j = min(n_new, i + 128)
        x = torch.from_numpy(np.array(new_frames_mm[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
        x256 = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            emb = F.normalize(cm.encode_image(x256).float(), dim=-1)
        clip_mm[i:j] = emb.cpu().numpy().astype(np.float16)
    clip_mm.flush()
    del cm
    torch.cuda.empty_cache()

    with open(done_flag, "w") as f:
        json.dump({"n_new": n_new, "water_frames_gt5pct": int((water_frac > 0.05).sum())}, f, indent=2)


def build_unified_v3_cache(old_cache_dir, new_pack_dir, new_teacher_dir, unified_dir):
    os.makedirs(unified_dir, exist_ok=True)
    old_meta = dict(np.load(os.path.join(old_cache_dir, "v2_meta.npz")))
    new_meta = dict(np.load(os.path.join(new_pack_dir, "v3_new_demos_meta.npz")))
    n_old = int(old_meta["total_n"])
    n_new = int(new_meta["total_n"])
    total_n = n_old + n_new
    print(f"[Stage0] Merging Old 97K ({n_old:,}) + New Audited ({n_new:,}) -> Unified V3 ({total_n:,} frames)...", flush=True)

    def concat_memmap(old_p, new_p, out_p, dtype, tail_shape):
        mm_out = np.memmap(out_p, dtype=dtype, mode="w+", shape=(total_n,) + tail_shape)
        mm_old = np.memmap(old_p, dtype=dtype, mode="r", shape=(n_old,) + tail_shape)
        mm_new = np.memmap(new_p, dtype=dtype, mode="r", shape=(n_new,) + tail_shape)
        chunk = 4096
        for i in range(0, n_old, chunk):
            j = min(n_old, i + chunk)
            mm_out[i:j] = mm_old[i:j]
        for i in range(0, n_new, chunk):
            j = min(n_new, i + chunk)
            mm_out[n_old + i : n_old + j] = mm_new[i:j]
        mm_out.flush()
        return mm_out

    frames_all = concat_memmap(
        os.path.join(old_cache_dir, "frames_288x512_rgb.u8"),
        os.path.join(new_teacher_dir, "new_frames_288x512_rgb.u8"),
        os.path.join(unified_dir, "frames_288x512_rgb.u8"),
        np.uint8, (IMG_H, IMG_W, 3),
    )
    sem_all = concat_memmap(
        os.path.join(old_cache_dir, "teacher_sem_144x256.u8"),
        os.path.join(new_teacher_dir, "new_sem_144x256.u8"),
        os.path.join(unified_dir, "teacher_sem_144x256.u8"),
        np.uint8, (SEM_H, SEM_W),
    )
    dep_all = concat_memmap(
        os.path.join(old_cache_dir, "teacher_depth_144x256.f16"),
        os.path.join(new_teacher_dir, "new_depth_144x256.f16"),
        os.path.join(unified_dir, "teacher_depth_144x256.f16"),
        np.float16, (SEM_H, SEM_W),
    )
    hm_all = concat_memmap(
        os.path.join(old_cache_dir, "teacher_det_hm_36x64.f16"),
        os.path.join(new_teacher_dir, "new_det_hm_36x64.f16"),
        os.path.join(unified_dir, "teacher_det_hm_36x64.f16"),
        np.float16, (NUM_DET_CLASSES, DET_H, DET_W),
    )
    wh_all = concat_memmap(
        os.path.join(old_cache_dir, "teacher_det_wh_36x64.f16"),
        os.path.join(new_teacher_dir, "new_det_wh_36x64.f16"),
        os.path.join(unified_dir, "teacher_det_wh_36x64.f16"),
        np.float16, (2, DET_H, DET_W),
    )
    concat_memmap(
        os.path.join(old_cache_dir, "teacher_clip_512.f16"),
        os.path.join(new_teacher_dir, "new_clip_512.f16"),
        os.path.join(unified_dir, "teacher_clip_512.f16"),
        np.float16, (512,),
    )

    # Concat road_cx / has_road
    road_cx = np.concatenate([
        np.fromfile(os.path.join(old_cache_dir, "teacher_road_cx.f32"), dtype=np.float32),
        np.fromfile(os.path.join(new_teacher_dir, "new_road_cx.f32"), dtype=np.float32),
    ])
    has_road = np.concatenate([
        np.fromfile(os.path.join(old_cache_dir, "teacher_has_road.u8"), dtype=np.uint8),
        np.fromfile(os.path.join(new_teacher_dir, "new_has_road.u8"), dtype=np.uint8),
    ])
    road_cx.tofile(os.path.join(unified_dir, "teacher_road_cx.f32"))
    has_road.tofile(os.path.join(unified_dir, "teacher_has_road.u8"))
    new_water_frac = np.fromfile(os.path.join(new_teacher_dir, "new_water_frac.f32"), dtype=np.float32)

    # Compute unified `cam_pose [total_n, 3]` AND `obj_boxes [total_n, 6, 6]` across ALL 125K frames!
    print(f"[Stage0] Computing geometric `cam_pose [N, 3]` and Top-6 `obj_boxes [N, 6, 6]` across {total_n:,} frames...", flush=True)
    cam_pose = np.zeros((total_n, 3), dtype=np.float32)
    boxes_all = np.memmap(os.path.join(unified_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="w+", shape=(total_n, MAX_OBJ_BOXES, 6))
    new_boxes_mm = np.memmap(os.path.join(new_teacher_dir, "new_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(n_new, MAX_OBJ_BOXES, 6))

    for i in tqdm(range(total_n), desc="CamPose + ObjBoxes"):
        cam_pose[i] = compute_cam_pose_from_depth_sem(dep_all[i], sem_all[i])
        if i < n_old:
            boxes_all[i] = extract_top6_boxes_from_hm(hm_all[i], wh_all[i])
        else:
            boxes_all[i] = new_boxes_mm[i - n_old]
    boxes_all.flush()

    # Build unified metadata arrays
    ep_id = np.concatenate([old_meta["ep_id"].astype(np.int32), new_meta["ep_id"].astype(np.int32)])
    split_id = np.concatenate([old_meta["split_id"].astype(np.uint8), new_meta["split_id"].astype(np.uint8)])
    # domain_id: 0=old_PS5, 1=84K, 2=Bonus, 3=NEW_20261223_GOLD!
    domain_id = np.concatenate([old_meta["domain_id"].astype(np.uint8), np.full((n_new,), 3, dtype=np.uint8)])
    has_action = np.concatenate([old_meta["has_action"].astype(np.uint8), np.ones((n_new,), dtype=np.uint8)])
    has_buttons = np.concatenate([old_meta["has_buttons"].astype(np.uint8), np.ones((n_new,), dtype=np.uint8)])
    has_risk_lbl = np.concatenate([old_meta["has_risk_lbl"].astype(np.uint8), np.zeros((n_new,), dtype=np.uint8)])
    has_nav_lbl = np.concatenate([old_meta["has_nav_lbl"].astype(np.uint8), np.zeros((n_new,), dtype=np.uint8)])
    has_stuck_lbl = np.concatenate([old_meta["has_stuck_lbl"].astype(np.uint8), np.zeros((n_new,), dtype=np.uint8)])
    act16 = np.concatenate([old_meta["act16"].astype(np.float32), new_meta["act16"].astype(np.float32)], axis=0)
    ts_sec = np.concatenate([old_meta["ts_sec"].astype(np.float32), new_meta["ts_sec"].astype(np.float32)])
    nav_hint = np.concatenate([old_meta["nav_hint"].astype(np.float32), np.zeros((n_new,), dtype=np.float32)])
    has_gps = np.concatenate([old_meta["has_gps"].astype(np.uint8), np.zeros((n_new,), dtype=np.uint8)])
    risk_05s = np.concatenate([old_meta["risk_05s"].astype(np.uint8), np.zeros((n_new,), dtype=np.uint8)])
    stuck_flag = np.concatenate([old_meta["stuck_flag"].astype(np.uint8), np.zeros((n_new,), dtype=np.uint8)])
    s0_route = np.concatenate([old_meta["s0_route"].astype(np.int8), np.full((n_new,), -1, dtype=np.int8)])
    s0_act16 = np.concatenate([old_meta["s0_act16"].astype(np.float32), new_meta["act16"].astype(np.float32)], axis=0)
    s0_act_valid = np.concatenate([old_meta["s0_act_valid"].astype(np.uint8), (new_meta["policy_weight"] > 0.5).astype(np.uint8)])

    # Populate clean GameState-13 for new frames using verified Water + Map/Menu + Vehicle cues!
    new_gs13 = np.zeros((n_new, NUM_GAME_STATES), dtype=np.uint8)
    new_gs13[:, 0] = new_meta["is_menu"]                                                       # is_menu
    new_gs13[:, 1] = new_meta["is_map"]                                                        # is_map
    new_gs13[:, 3] = new_meta["in_veh_hint"]                                                   # is_in_vehicle
    new_gs13[:, 5] = ((new_water_frac > 0.14) & (new_meta["is_water_hint"] == 1)).astype(np.uint8)  # is_in_water!
    new_gs13[:, 4] = ((new_gs13[:, 0] == 0) & (new_gs13[:, 1] == 0) & (new_gs13[:, 3] == 0) & (new_gs13[:, 5] == 0)).astype(np.uint8)
    game_state13 = np.concatenate([old_meta["game_state13"].astype(np.uint8), new_gs13], axis=0)

    new_qte = np.zeros((n_new,), dtype=np.uint8)
    # Triangle press right before entering vehicle -> door_prompt proxy
    new_qte[(new_meta["act16"][:, 9] > 0.5) & (new_meta["in_veh_hint"] == 0)] = 1
    qte_cls = np.concatenate([old_meta["qte_cls"].astype(np.uint8), new_qte])

    # Policy AWR weights & anti-bailout triangle suppression masks
    old_pw = np.where(old_meta["domain_id"] == 0, 1.5, np.where(old_meta["domain_id"] == 1, 0.7, 0.0)).astype(np.float32)
    policy_weight = np.concatenate([old_pw, new_meta["policy_weight"].astype(np.float32)])
    tri_suppress = np.concatenate([np.zeros((n_old,), dtype=np.uint8), new_meta["tri_suppress"].astype(np.uint8)])
    is_cam_pose_clip = np.concatenate([np.zeros((n_old,), dtype=np.uint8), new_meta["is_cam_pose_clip"].astype(np.uint8)])
    is_water_scene = np.concatenate([np.zeros((n_old,), dtype=np.uint8), (new_water_frac > 0.04).astype(np.uint8)])

    np.savez_compressed(
        os.path.join(unified_dir, "v3_meta.npz"),
        total_n=total_n, n_old=n_old, n_new=n_new,
        ep_id=ep_id, split_id=split_id, domain_id=domain_id,
        has_action=has_action, has_buttons=has_buttons,
        has_risk_lbl=has_risk_lbl, has_nav_lbl=has_nav_lbl, has_stuck_lbl=has_stuck_lbl,
        act16=act16, game_state13=game_state13, qte_cls=qte_cls,
        nav_hint=nav_hint, has_gps=has_gps, risk_05s=risk_05s, stuck_flag=stuck_flag,
        ts_sec=ts_sec, s0_route=s0_route, s0_act16=s0_act16, s0_act_valid=s0_act_valid,
        cam_pose=cam_pose, policy_weight=policy_weight, tri_suppress=tri_suppress,
        is_cam_pose_clip=is_cam_pose_clip, is_water_scene=is_water_scene,
    )

    # Save visual audit strip (8 diverse new frames: Water, TopDown CamPose, Night Driving, Crash Recovery)
    sem_colors = np.array([
        [40, 40, 45], [120, 190, 255], [90, 90, 110], [235, 70, 70],
        [150, 130, 110], [60, 175, 80], [0, 220, 245], [250, 215, 50],
    ], dtype=np.uint8)
    picks = []
    # Pick 2 water, 2 cam_pose top-down, 2 driving, 2 crash/night
    w_idx = np.where((is_water_scene == 1))[0]
    c_idx = np.where((is_cam_pose_clip == 1) & (cam_pose[:, 2] > 0.5))[0]
    if len(c_idx) < 2: c_idx = np.where(is_cam_pose_clip == 1)[0]
    d_idx = np.where((domain_id == 3) & (is_water_scene == 0) & (is_cam_pose_clip == 0))[0]
    for arr, k in [(w_idx, 2), (c_idx, 2), (d_idx, 4)]:
        if len(arr) > 0:
            for p in np.linspace(0, len(arr) - 1, min(k, len(arr)), dtype=int):
                picks.append(int(arr[p]))
    if picks:
        rows_img = []
        for idx in picks[:8]:
            rgb = cv2.resize(np.array(frames_all[idx]), (256, 144))
            dep_u8 = np.clip(np.array(dep_all[idx], dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
            dep_c = cv2.cvtColor(cv2.applyColorMap(dep_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            sem_c = sem_colors[np.clip(np.array(sem_all[idx]), 0, 7)]
            strip = np.concatenate([rgb, dep_c, sem_c], axis=1)
            cp = cam_pose[idx]
            wf = float((np.array(sem_all[idx]) == 6).mean())
            cv2.putText(strip, f"idx={idx} pitch={cp[0]:+.2f} hor={cp[1]:.2f} TD={int(cp[2])} water={wf*100:.1f}%",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            rows_img.append(strip)
        grid = np.concatenate(rows_img, axis=0)
        audit_p = os.path.join(unified_dir, "v3_step0_water_campose_audit.jpg")
        cv2.imwrite(audit_p, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"[Stage0] Saved visual audit -> {audit_p}", flush=True)

    print(f"[Stage0] DONE! Unified V3 cache = {total_n:,} frames | topdown={int((cam_pose[:,2]>0.5).sum()):,} | water_scenes={int(is_water_scene.sum()):,}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-cache", required=True)
    ap.add_argument("--new-pack", required=True)
    ap.add_argument("--unified-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    new_teacher_dir = os.path.join(args.unified_dir, "_new_teachers_tmp")
    os.makedirs(new_teacher_dir, exist_ok=True)
    new_meta = dict(np.load(os.path.join(args.new_pack, "v3_new_demos_meta.npz")))
    n_new = int(new_meta["total_n"])

    # Decode new_demos MP4 sequentially into raw uint8 memmap
    new_mm_path = os.path.join(new_teacher_dir, "new_frames_288x512_rgb.u8")
    if not os.path.exists(new_mm_path):
        print(f"[Stage0] Decoding {n_new:,} new frames sequentially from MP4...", flush=True)
        mm = np.memmap(new_mm_path, dtype=np.uint8, mode="w+", shape=(n_new, IMG_H, IMG_W, 3))
        cap = cv2.VideoCapture(os.path.join(args.new_pack, "v3_new_demos_288x512.mp4"))
        last = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        for i in tqdm(range(n_new), desc="Decode new demos"):
            ok, bgr = cap.read()
            if ok and bgr is not None:
                last = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mm[i] = last
        cap.release()
        mm.flush()
    new_frames_mm = np.memmap(new_mm_path, dtype=np.uint8, mode="r", shape=(n_new, IMG_H, IMG_W, 3))

    run_incremental_teachers_on_new(new_frames_mm, new_teacher_dir, n_new, batch_size=args.batch_size)
    build_unified_v3_cache(args.old_cache, args.new_pack, new_teacher_dir, args.unified_dir)


if __name__ == "__main__":
    main()
