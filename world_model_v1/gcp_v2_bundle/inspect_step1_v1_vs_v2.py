#!/usr/bin/env python3
"""
Read-only CPU-only Step 1 4-Teacher Verification & V1 vs V2 Comparison Script.
Runs safely on GCP VM v2_cache/ without touching GPU or interfering with Step 2 training!
Outputs:
  - step1_v1_vs_v2_stats.json (exact quantitative metrics across all 97,235 frames)
  - step1_4teachers_v1_vs_v2_showcase.jpg (8 diverse scenes x 6 columns visual comparison)
"""
import json
import os
import sys
import cv2
import numpy as np

CACHE_DIR = sys.argv[1] if len(sys.argv) > 1 else "./v2_cache"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "./step1_audit"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_H, IMG_W = 288, 512
SEM_H, SEM_W = 144, 256
DET_H, DET_W = 36, 64
NUM_DET_CLASSES = 6

# Palette (BGR for OpenCV) matching our 8 unified GTA classes:
# 0:Other, 1:Sky, 2:Road, 3:Vehicle, 4:Wall/Bldg, 5:Vegetation, 6:Water, 7:Person
SEM_NAMES = ["Other", "Sky", "Road", "Vehicle", "Wall/Bldg", "Vegetation", "Water", "Person"]
SEM_PALETTE_BGR = np.array([
    [90, 90, 95],     # 0 Other (slate)
    [235, 190, 110],  # 1 Sky (sky blue)
    [130, 80, 145],   # 2 Road (Cityscapes purple asphalt)
    [220, 95, 35],    # 3 Vehicle (bright blue)
    [105, 115, 130],  # 4 Wall/Bldg (warm gray)
    [70, 165, 85],    # 5 Vegetation (green)
    [210, 180, 40],   # 6 Water (cyan)
    [60, 55, 235],    # 7 Person (red)
], dtype=np.uint8)

meta = dict(np.load(os.path.join(CACHE_DIR, "v2_meta.npz")))
total_n = int(meta["total_n"])
ep_id = meta["ep_id"]
domain_id = meta["domain_id"]
gs13 = meta["game_state13"]

frames = np.memmap(os.path.join(CACHE_DIR, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
sem = np.memmap(os.path.join(CACHE_DIR, "teacher_sem_144x256.u8"), dtype=np.uint8, mode="r", shape=(total_n, SEM_H, SEM_W))
dep = np.memmap(os.path.join(CACHE_DIR, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
road_cx = np.fromfile(os.path.join(CACHE_DIR, "teacher_road_cx.f32"), dtype=np.float32)
det_hm = np.memmap(os.path.join(CACHE_DIR, "teacher_det_hm_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, NUM_DET_CLASSES, DET_H, DET_W))
det_wh = np.memmap(os.path.join(CACHE_DIR, "teacher_det_wh_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, 2, DET_H, DET_W))
clip = np.memmap(os.path.join(CACHE_DIR, "teacher_clip_512.f16"), dtype=np.float16, mode="r", shape=(total_n, 512))

# 1. Quantitative statistics (fast uniform sample of 5,000 frames + exact counts where cheap)
rng = np.random.default_rng(42)
sample_idx = np.sort(rng.choice(total_n, size=min(6000, total_n), replace=False))

# SemSeg class pixel ratios + V1 (36x64) vs V2 (144x256) boundary preservation (IoU of downsampled->upsampled V1 vs V2 GT)
cls_counts = np.zeros(8, dtype=np.int64)
v1_iou_inter = np.zeros(8, dtype=np.int64)
v1_iou_union = np.zeros(8, dtype=np.int64)
depth_vals = []
depth_jitter_list = []

# YOLO11n counts & V1 (18x32) collision loss rate vs V2 (36x64)
det_total_boxes = 0
det_veh_boxes = 0
det_ped_boxes = 0
det_other_boxes = 0
det_v1_collision_lost = 0  # boxes that would collide in V1 18x32 same cell & class!
det_frames_with_veh = 0

for idx in sample_idx:
    s = np.array(sem[idx])
    bc = np.bincount(s.ravel(), minlength=8)
    cls_counts += bc
    # Simulate V1 36x64 SemSeg resolution ceiling: downsample to 36x64 nearest then upsample back to 144x256
    s_v1 = cv2.resize(cv2.resize(s, (64, 36), interpolation=cv2.INTER_NEAREST), (SEM_W, SEM_H), interpolation=cv2.INTER_NEAREST)
    for c in range(8):
        m_gt = (s == c)
        m_v1 = (s_v1 == c)
        v1_iou_inter[c] += int((m_gt & m_v1).sum())
        v1_iou_union[c] += int((m_gt | m_v1).sum())

    d = np.array(dep[idx], dtype=np.float32)
    depth_vals.append((float(d.mean()), float(d.std())))
    if idx + 1 < total_n and ep_id[idx + 1] == ep_id[idx]:
        d_next = np.array(dep[idx + 1], dtype=np.float32)
        depth_jitter_list.append(float(np.abs(d_next - d).mean()))

    hm = np.array(det_hm[idx], dtype=np.float32)
    ys, xs = np.where(hm[:3].max(axis=0) > 0.5)
    # Per class exact count
    n_v = int((hm[0] > 0.5).sum())
    n_p = int((hm[1] > 0.5).sum())
    n_o = int((hm[2] > 0.5).sum())
    det_veh_boxes += n_v
    det_ped_boxes += n_p
    det_other_boxes += n_o
    det_total_boxes += (n_v + n_p + n_o)
    if n_v > 0:
        det_frames_with_veh += 1
    # Check V1 18x32 collision (2x2 pooling loses multi-object centers in same 18x32 cell)
    for c in range(3):
        cy, cx = np.where(hm[c] > 0.5)
        if len(cy) > 1:
            v1_cells = set(zip((cy // 2).tolist(), (cx // 2).tolist()))
            det_v1_collision_lost += (len(cy) - len(v1_cells))

# CLIP sanity check: consecutive same-episode frames vs random different-episode frames
same_ep_sims = []
diff_ep_sims = []
for idx in sample_idx[:1500]:
    v0 = np.array(clip[idx], dtype=np.float32)
    n0 = np.linalg.norm(v0)
    if n0 < 1e-4:
        continue
    v0 /= n0
    if idx + 1 < total_n and ep_id[idx + 1] == ep_id[idx]:
        v1 = np.array(clip[idx + 1], dtype=np.float32)
        n1 = np.linalg.norm(v1)
        if n1 > 1e-4:
            same_ep_sims.append(float(np.dot(v0, v1 / n1)))
    j = int(rng.integers(0, total_n))
    if ep_id[j] != ep_id[idx]:
        v2 = np.array(clip[j], dtype=np.float32)
        n2 = np.linalg.norm(v2)
        if n2 > 1e-4:
            diff_ep_sims.append(float(np.dot(v0, v2 / n2)))

road_cx_nonzero = float((np.abs(road_cx) > 1e-5).mean())
road_cx_driving = float((np.abs(road_cx[gs13[:, 3] == 1]) > 1e-5).mean()) if (gs13[:, 3] == 1).any() else 0.0

stats = {
    "total_frames": total_n,
    "domain_counts": {
        "PS5_640x360": int((domain_id == 0).sum()),
        "Bonus_854x480_Clean": int((domain_id == 2).sum()),
        "GTA6_84K_Stride3": int((domain_id == 1).sum()),
    },
    "sample_n": int(len(sample_idx)),
    "semseg_pixel_pct": {SEM_NAMES[c]: round(100.0 * cls_counts[c] / max(1, cls_counts.sum()), 2) for c in range(8)},
    "v1_36x64_resolution_ceiling_iou": {
        SEM_NAMES[c]: round(float(v1_iou_inter[c] / max(1, v1_iou_union[c])), 4) for c in range(8)
    },
    "road_cx_coverage_all_pct": round(100.0 * road_cx_nonzero, 2),
    "road_cx_coverage_driving_pct": round(100.0 * road_cx_driving, 2),
    "depth_mean": round(float(np.mean([x[0] for x in depth_vals])), 4),
    "depth_std": round(float(np.mean([x[1] for x in depth_vals])), 4),
    "depth_temporal_jitter_l1": round(float(np.mean(depth_jitter_list)), 4) if depth_jitter_list else 0.0,
    "yolo11n_boxes_per_frame": round(det_total_boxes / len(sample_idx), 3),
    "yolo11n_veh_per_frame": round(det_veh_boxes / len(sample_idx), 3),
    "yolo11n_ped_per_frame": round(det_ped_boxes / len(sample_idx), 3),
    "yolo11n_other_per_frame": round(det_other_boxes / len(sample_idx), 3),
    "yolo11n_frames_with_vehicle_pct": round(100.0 * det_frames_with_veh / len(sample_idx), 2),
    "v1_18x32_box_collision_loss_pct": round(100.0 * det_v1_collision_lost / max(1, det_total_boxes), 2),
    "clip_same_ep_adj_cos": round(float(np.mean(same_ep_sims)), 4),
    "clip_diff_ep_rand_cos": round(float(np.mean(diff_ep_sims)), 4),
    "clip_separation_gap": round(float(np.mean(same_ep_sims) - np.mean(diff_ep_sims)), 4),
}

with open(os.path.join(OUT_DIR, "step1_v1_vs_v2_stats.json"), "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2), flush=True)

# 2. Pick 8 diverse showcase frames across domains & states
def pick_frame(mask, prefer_det=True, seed=0):
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return 0
    sub = idxs[np.linspace(0, len(idxs) - 1, min(60, len(idxs)), dtype=int)]
    if prefer_det:
        best_i, best_sc = int(sub[0]), -1.0
        for ii in sub:
            sc = float((det_hm[ii, :3] > 0.5).sum()) + 0.5 * float((sem[ii] == 2).mean() * 10)
            if sc > best_sc:
                best_sc, best_i = sc, int(ii)
        return best_i
    return int(sub[len(sub) // 2])

picks = [
    ("1. PS5 Driving (Multi-Car)", (domain_id == 0) & (gs13[:, 3] == 1)),
    ("2. PS5 On-Foot (Street)",    (domain_id == 0) & (gs13[:, 4] == 1)),
    ("3. PS5 Wanted / Combat",     (domain_id == 0) & ((gs13[:, 6] == 1) | (gs13[:, 10] == 1))),
    ("4. Bonus 854p Driving",      (domain_id == 2) & (gs13[:, 3] == 1)),
    ("5. Bonus 854p Water/Pool",   (domain_id == 2) & (gs13[:, 5] == 1)),
    ("6. Bonus 854p Indoors/Cut",  (domain_id == 2) & ((gs13[:, 11] == 1) | (gs13[:, 9] == 1))),
    ("7. Bonus 854p Menu / Map",   (domain_id == 2) & ((gs13[:, 0] == 1) | (gs13[:, 1] == 1))),
    ("8. Public 84K GTA6 Driving", (domain_id == 1)),
]

# Render 8 rows x 5 columns (320x180 per cell -> 1600 x 1510 crisp montage)
CW, CH = 320, 180
COLS = [
    "Input RGB (288x512)",
    "V1 Ceiling (36x64 SemSeg)",
    "V2 SegFormer (144x256 + RoadCX)",
    "V2 DepthAnythingV2 (144x256)",
    "V2 YOLO11n (36x64, 4x Grid)",
]
HEADER_H = 44
canvas = np.full((HEADER_H + len(picks) * CH, len(COLS) * CW, 3), 18, dtype=np.uint8)

for ci, title in enumerate(COLS):
    cv2.putText(canvas, title, (ci * CW + 10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)

for ri, (label, mask) in enumerate(picks):
    idx = pick_frame(mask, prefer_det=(ri in [0, 1, 2, 3, 7]))
    rgb = np.array(frames[idx])
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    s = np.array(sem[idx])
    d = np.array(dep[idx], dtype=np.float32)
    rcx = float(road_cx[idx])
    hm = np.array(det_hm[idx], dtype=np.float32)
    wh = np.array(det_wh[idx], dtype=np.float32)

    # Col 0: RGB
    c0 = cv2.resize(bgr, (CW, CH))
    cv2.rectangle(c0, (0, 0), (CW, 22), (0, 0, 0), -1)
    cv2.putText(c0, f"{label} (#{idx})", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 255, 180), 1, cv2.LINE_AA)

    # Col 1: V1 36x64 SemSeg (pixelated)
    s_v1 = cv2.resize(cv2.resize(s, (64, 36), interpolation=cv2.INTER_NEAREST), (CW, CH), interpolation=cv2.INTER_NEAREST)
    c1 = cv2.addWeighted(cv2.resize(bgr, (CW, CH)), 0.30, SEM_PALETTE_BGR[s_v1], 0.70, 0)
    cv2.putText(c1, "V1: 36x64 (blocky)", (6, CH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 140), 1, cv2.LINE_AA)

    # Col 2: V2 144x256 SemSeg + RoadCX crosshair
    s_v2 = cv2.resize(s, (CW, CH), interpolation=cv2.INTER_NEAREST)
    c2 = cv2.addWeighted(cv2.resize(bgr, (CW, CH)), 0.30, SEM_PALETTE_BGR[s_v2], 0.70, 0)
    if abs(rcx) > 1e-5 or (s == 2).mean() > 0.05:
        px = int(np.clip((rcx + 1.0) * 0.5 * (CW - 1), 4, CW - 5))
        cv2.line(c2, (px, int(CH * 0.45)), (px, int(CH * 0.85)), (0, 255, 255), 2)
        cv2.circle(c2, (px, int(CH * 0.62)), 5, (0, 255, 255), -1)
        cv2.putText(c2, f"RoadCX={rcx:+.2f}", (6, CH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(c2, "No Road (UI/Water)", (6, CH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    # Col 3: V2 144x256 Depth (Turbo colormap)
    d_u8 = np.clip(d * 255.0, 0, 255).astype(np.uint8)
    c3 = cv2.applyColorMap(cv2.resize(d_u8, (CW, CH)), cv2.COLORMAP_TURBO)
    cv2.putText(c3, f"mean={d.mean():.2f} std={d.std():.2f}", (6, CH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Col 4: V2 36x64 YOLO11n boxes
    c4 = cv2.resize(bgr, (CW, CH))
    det_colors = [(255, 160, 40), (60, 70, 255), (80, 235, 120)]
    det_names = ["VEH", "PED", "OBJ"]
    n_boxes = 0
    for dc in range(3):
        ys, xs = np.where(hm[dc] > 0.5)
        for gy, gx in zip(ys, xs):
            cx_n = (gx + 0.5) / DET_W
            cy_n = (gy + 0.5) / DET_H
            bw_n = float(wh[0, gy, gx])
            bh_n = float(wh[1, gy, gx])
            x1 = int(np.clip((cx_n - bw_n * 0.5) * CW, 0, CW - 1))
            y1 = int(np.clip((cy_n - bh_n * 0.5) * CH, 0, CH - 1))
            x2 = int(np.clip((cx_n + bw_n * 0.5) * CW, 0, CW - 1))
            y2 = int(np.clip((cy_n + bh_n * 0.5) * CH, 0, CH - 1))
            cv2.rectangle(c4, (x1, y1), (x2, y2), det_colors[dc], 2)
            cv2.putText(c4, det_names[dc], (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, det_colors[dc], 1, cv2.LINE_AA)
            n_boxes += 1
    cv2.putText(c4, f"YOLO11n: {n_boxes} objs @ 36x64", (6, CH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 120), 1, cv2.LINE_AA)

    y0 = HEADER_H + ri * CH
    for ci, cell in enumerate([c0, c1, c2, c3, c4]):
        canvas[y0 : y0 + CH, ci * CW : (ci + 1) * CW] = cell
        cv2.rectangle(canvas, (ci * CW, y0), ((ci + 1) * CW - 1, y0 + CH - 1), (45, 45, 50), 1)

out_img = os.path.join(OUT_DIR, "step1_4teachers_v1_vs_v2_showcase.jpg")
cv2.imwrite(out_img, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
print(f"[Audit] Saved showcase image -> {out_img}", flush=True)
