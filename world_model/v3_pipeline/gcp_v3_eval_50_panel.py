#!/usr/bin/env python3
"""
V3 50-Frame Diverse Unseen Val Evaluation Gallery (`gcp_v3_eval_50_panel.py`):
Safe to run with `--device cpu` (default, 0 MB GPU VRAM!) concurrently while Stage 1 trains on GCP L4,
or with `--device cuda` post-Stage-1.

Selects 50 genuinely diverse, temporally-spaced UNSEEN Val frames (`split_id == 1`, min index gap >= 20,
rejecting near-black/menu/map/duplicate frames) stratified into 5 categories x 10 frames each:
  1. `day_highway_road`     -> `v3_val50_cat1_day.jpg`
  2. `night_driving_theft`  -> `v3_val50_cat2_night.jpg`
  3. `water_canal_boat`     -> `v3_val50_cat3_water.jpg`
  4. `campose_topdown_sky`  -> `v3_val50_cat4_campose.jpg`
  5. `obstacles_crash_peds` -> `v3_val50_cat5_obstacles.jpg`

Each row shows 5 panels:
  `Original (+GT CamPose) | Dec(z_wm) (+PSNR) | Depth Teacher-L | Depth V3 (+PSNR) | SemSeg (+Cyan Water & Pred CamPose)`
with a crisp header banner containing checkpoint epoch, Taipei timestamp (`YYYY-MM-DD HH:MM UTC+8`),
and category PSNR / Depth / Water / CamPose stats, plus `v3_val50_summary.json` (+ GCS upload).
"""
import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W,
    VisionV3_ConvNeXtFemto,
)

SEM_COLORS = np.array([
    [40, 40, 45],     # 0: Other
    [120, 190, 255],  # 1: Sky
    [90, 90, 110],    # 2: Road
    [235, 70, 70],    # 3: Vehicle
    [150, 130, 110],  # 4: Wall/Bldg
    [60, 175, 80],    # 5: Vegetation
    [0, 220, 245],    # 6: Water (Cyan!)
    [250, 215, 50],   # 7: Person
], dtype=np.uint8)

CAT_SPECS = [
    ("cat1_day",       "day_highway_road",     "Cat 1: Day Highway & Road Driving"),
    ("cat2_night",     "night_driving_theft",  "Cat 2: Night & Dusk Driving / Theft"),
    ("cat3_water",     "water_canal_boat",     "Cat 3: Water / Canal / Harbor / Boat"),
    ("cat4_campose",   "campose_topdown_sky",  "Cat 4: CamPose Extremes (TopDown / Sky / Alley)"),
    ("cat5_obstacles", "obstacles_crash_peds", "Cat 5: Close Obstacles / Crash Recovery / Peds"),
]


def taipei_now_str() -> str:
    tz = datetime.timezone(datetime.timedelta(hours=8))
    return datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M UTC+8")


def gcs_upload(local_path: str, gcs_dest: str):
    if not gcs_dest or not os.path.exists(local_path):
        return
    res = subprocess.run(["gcloud", "storage", "cp", "-q", local_path, gcs_dest], check=False)
    if res.returncode != 0:
        subprocess.run(["gsutil", "-q", "cp", local_path, gcs_dest], check=False)


def _frame_thumb_and_stats(rgb_u8: np.ndarray):
    """Returns (mean_luma, std_luma, flat_thumb_f32) for fast near-black & duplicate filtering."""
    small = cv2.resize(rgb_u8, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    return float(luma.mean()), float(luma.std()), small.reshape(-1)


def select_diverse_val50(
    cache_dir: str,
    meta: dict,
    frames_mm,
    sem_mm,
    boxes_mm,
    valid_mask_fn=None,
    per_cat: int = 10,
    min_gap: int = 20,
    split_target: int = 1,
):
    """
    Selects `5 * per_cat` genuinely diverse, temporally-spaced unseen Val frames (`split_id == 1`).
    Shared cleanly by both Stage 1 (`gcp_v3_eval_50_panel.py`) and Stage 3 (`gcp_v3_step3_eval_proofs.py`)!
    """
    split_id = meta["split_id"]
    ep_id = meta["ep_id"]
    domain_id = meta["domain_id"]
    state13 = meta["game_state13"]
    cam_pose = meta["cam_pose"]
    risk05 = meta["risk_05s"]
    is_cp = meta["is_cam_pose_clip"]
    is_wat = meta["is_water_scene"]

    val_all = np.where(split_id == split_target)[0]
    if valid_mask_fn is not None:
        val_all = np.array([int(i) for i in val_all if valid_mask_fn(int(i))], dtype=np.int64)
    if len(val_all) == 0:
        val_all = np.where(split_id >= 0)[0]
        if valid_mask_fn is not None:
            val_all = np.array([int(i) for i in val_all if valid_mask_fn(int(i))], dtype=np.int64)

    # Filter out menus/maps right away
    non_menu = [int(i) for i in val_all if state13[i, 0] == 0 and state13[i, 1] == 0]
    if len(non_menu) >= per_cat * 5:
        val_pool = non_menu
    else:
        val_pool = [int(i) for i in val_all]

    # Adaptive min_gap for tiny synthetic dry-run datasets (<150 frames)
    eff_gap = min_gap if len(val_pool) >= per_cat * 5 * min_gap else max(1, len(val_pool) // max(1, per_cat * 5 + 2))

    # Pre-scan a strided candidate pool (fast on CPU: <= 2,500 frames touched in ~0.8s!)
    # Always include ALL special rare-category frames (water, cam_pose, ep 5007/5017, risk==1)
    special = set()
    for i in val_pool:
        if (
            is_wat[i] == 1
            or is_cp[i] == 1
            or int(ep_id[i]) in (5005, 5007, 5017)
            or cam_pose[i, 2] >= 0.5
            or cam_pose[i, 0] > 0.35
            or cam_pose[i, 0] < -0.45
            or risk05[i] == 1
        ):
            special.add(i)

    stride = max(1, len(val_pool) // 1600)
    cand_set = set(val_pool[::stride]) | special
    cand_list = sorted(cand_set)

    # Inspect lightweight features for candidates
    feats = {}
    for i in cand_list:
        rgb = np.array(frames_mm[i], dtype=np.uint8)
        luma_m, luma_s, thumb = _frame_thumb_and_stats(rgb)
        if luma_m < 12.0 or luma_s < 10.0:
            continue  # reject near-black / blank transition frames
        sem_i = np.array(sem_mm[i], dtype=np.uint8) if sem_mm is not None else None
        w_frac = float((sem_i == 6).mean()) if sem_i is not None else float(is_wat[i])
        road_frac = float((sem_i == 2).mean()) if sem_i is not None else 0.15
        sky_frac = float((sem_i == 1).mean()) if sem_i is not None else 0.15
        b = np.asarray(boxes_mm[i], dtype=np.float32)
        valid_b = [b[r] for r in range(b.shape[0]) if b[r, 5] >= 0.35]
        n_obj = len(valid_b)
        max_area = max([float(r[2] * r[3]) for r in valid_b], default=0.0)
        has_ped = any(int(round(r[4])) == 1 for r in valid_b)
        feats[i] = {
            "ep": int(ep_id[i]),
            "dom": int(domain_id[i]),
            "luma": luma_m,
            "thumb": thumb,
            "w_frac": w_frac,
            "road_frac": road_frac,
            "sky_frac": sky_frac,
            "pitch": float(cam_pose[i, 0]),
            "td": float(cam_pose[i, 2]),
            "is_cp": int(is_cp[i]),
            "is_wat": int(is_wat[i]),
            "in_veh": int(state13[i, 3]),
            "indoors": int(state13[i, 11]),
            "risk": int(risk05[i]),
            "n_obj": n_obj,
            "max_area": max_area,
            "has_ped": has_ped,
        }

    # If filtering was too strict on synthetic frames, relax luma/std filter
    if len(feats) < per_cat * 5:
        for i in val_pool:
            if i in feats:
                continue
            rgb = np.array(frames_mm[i], dtype=np.uint8)
            luma_m, luma_s, thumb = _frame_thumb_and_stats(rgb)
            sem_i = np.array(sem_mm[i], dtype=np.uint8) if sem_mm is not None else None
            w_frac = float((sem_i == 6).mean()) if sem_i is not None else float(is_wat[i])
            b = np.asarray(boxes_mm[i], dtype=np.float32)
            valid_b = [b[r] for r in range(b.shape[0]) if b[r, 5] >= 0.35]
            feats[i] = {
                "ep": int(ep_id[i]), "dom": int(domain_id[i]), "luma": luma_m, "thumb": thumb,
                "w_frac": w_frac, "road_frac": 0.15, "sky_frac": 0.15,
                "pitch": float(cam_pose[i, 0]), "td": float(cam_pose[i, 2]),
                "is_cp": int(is_cp[i]), "is_wat": int(is_wat[i]),
                "in_veh": int(state13[i, 3]), "indoors": int(state13[i, 11]),
                "risk": int(risk05[i]), "n_obj": len(valid_b),
                "max_area": max([float(r[2] * r[3]) for r in valid_b], default=0.0),
                "has_ped": any(int(round(r[4])) == 1 for r in valid_b),
            }

    picked_global = []
    picked_thumbs = []

    def can_pick(idx: int, gap: int, dup_thr: float) -> bool:
        for pi in picked_global:
            if abs(idx - pi) < gap:
                return False
        if dup_thr > 0.0:
            th = feats[idx]["thumb"]
            for pt in picked_thumbs:
                if float(np.abs(th - pt).mean()) < dup_thr:
                    return False
        return True

    def pick_from_ranked(scored_list: list, target_n: int):
        """Episode-round-robin diverse picker from (score, idx) list with gap & duplicate rejection."""
        chosen = []
        picked_set = set(picked_global)
        # Deduplicate scored_list keeping highest score per idx
        best_sc = {}
        for sc, idx in scored_list:
            if idx not in picked_set and (idx not in best_sc or sc > best_sc[idx]):
                best_sc[idx] = sc

        for gap_try, dup_try in [(eff_gap, 9.0), (eff_gap, 4.0), (max(1, eff_gap // 2), 0.0), (1, 0.0)]:
            if len(chosen) >= target_n:
                break
            by_ep = {}
            for idx, sc in sorted(best_sc.items(), key=lambda kv: (-kv[1], kv[0])):
                if idx in picked_set:
                    continue
                by_ep.setdefault(feats[idx]["ep"], []).append((sc, idx))
            ep_order = sorted(by_ep.keys(), key=lambda e: -by_ep[e][0][0])

            progressed = True
            while len(chosen) < target_n and progressed:
                progressed = False
                for ep in ep_order:
                    if len(chosen) >= target_n:
                        break
                    arr = by_ep[ep]
                    while arr:
                        sc, idx = arr.pop(0)
                        if idx not in picked_set and can_pick(idx, gap_try, dup_try):
                            chosen.append(idx)
                            picked_global.append(idx)
                            picked_set.add(idx)
                            picked_thumbs.append(feats[idx]["thumb"])
                            progressed = True
                            break
        return sorted(chosen)

    all_cands = list(feats.keys())

    # Pick rarest categories FIRST so they don't get consumed by broad categories!
    # 3. Water / Canal / Harbor / Boat
    water_scored = []
    for i in all_cands:
        f = feats[i]
        if f["is_wat"] == 1 or f["w_frac"] > 0.03 or f["ep"] == 5005:
            sc = 5.0 * f["w_frac"] + (1.5 if f["is_wat"] == 1 else 0.0) + (1.0 if f["ep"] == 5005 else 0.0)
            water_scored.append((sc, i))
    if len(water_scored) < per_cat:
        water_scored += [(f["w_frac"] - 1.0, i) for i, f in feats.items()]

    # 4. CamPose Extremes (`com_pos_2`, top-down TD=1, sky-up pitch>0.35, indoor/alley)
    campose_scored = []
    for i in all_cands:
        f = feats[i]
        if f["is_cp"] == 1 or f["ep"] == 5007 or f["td"] >= 0.5 or f["pitch"] > 0.35 or f["pitch"] < -0.45 or f["indoors"] == 1:
            sc = (
                (3.0 if f["ep"] == 5007 else 0.0)
                + (2.0 if f["is_cp"] == 1 else 0.0)
                + (1.8 if f["td"] >= 0.5 else 0.0)
                + (1.5 if f["pitch"] > 0.35 else 0.0)
                + abs(f["pitch"])
            )
            campose_scored.append((sc, i))
    if len(campose_scored) < per_cat:
        campose_scored += [(abs(f["pitch"]) - 1.0, i) for i, f in feats.items()]

    # 5. Close Obstacles / Crash Recovery / Pedestrians
    obs_scored = []
    for i in all_cands:
        f = feats[i]
        if f["ep"] == 5017 or f["risk"] == 1 or f["n_obj"] >= 2 or f["max_area"] > 0.05 or f["has_ped"]:
            sc = (
                (2.5 if f["ep"] == 5017 else 0.0)
                + (1.8 if f["risk"] == 1 else 0.0)
                + 0.7 * min(f["n_obj"], 4)
                + 4.0 * min(f["max_area"], 0.25)
                + (1.0 if f["has_ped"] else 0.0)
            )
            obs_scored.append((sc, i))
    if len(obs_scored) < per_cat:
        obs_scored += [(f["n_obj"] + f["max_area"] - 1.0, i) for i, f in feats.items()]

    # 2. Night & Dusk Driving / Theft
    night_scored = []
    for i in all_cands:
        f = feats[i]
        if f["luma"] < 85.0 and f["is_wat"] == 0 and f["is_cp"] == 0:
            sc = (
                (2.0 if f["dom"] == 3 else 0.0)
                + (1.5 if f["ep"] in (5002, 5010) else 0.0)
                + (85.0 - f["luma"]) / 50.0
                + (0.5 if f["in_veh"] == 1 else 0.0)
            )
            night_scored.append((sc, i))
    if len(night_scored) < per_cat:
        night_scored += [((120.0 - f["luma"]) / 120.0 - 1.0, i) for i, f in feats.items()]

    # 1. Day Highway & Road Driving
    day_scored = []
    for i in all_cands:
        f = feats[i]
        if f["luma"] >= 80.0 and f["is_wat"] == 0 and f["is_cp"] == 0:
            sc = (
                (f["luma"] / 120.0)
                + 2.0 * f["road_frac"]
                + 1.0 * f["sky_frac"]
                + (0.8 if f["in_veh"] == 1 else 0.0)
            )
            day_scored.append((sc, i))
    if len(day_scored) < per_cat:
        day_scored += [(f["luma"] / 255.0 - 1.0, i) for i, f in feats.items()]

    selected = {}
    selected["cat3_water"] = pick_from_ranked(water_scored, per_cat)
    selected["cat4_campose"] = pick_from_ranked(campose_scored, per_cat)
    selected["cat5_obstacles"] = pick_from_ranked(obs_scored, per_cat)
    selected["cat2_night"] = pick_from_ranked(night_scored, per_cat)
    selected["cat1_day"] = pick_from_ranked(day_scored, per_cat)

    # Top up any short category from remaining pool so total == 5 * per_cat whenever possible
    for cat_key, _, _ in CAT_SPECS:
        if len(selected[cat_key]) < per_cat:
            rem = [(0.0, i) for i in all_cands if i not in picked_global]
            selected[cat_key] = sorted(selected[cat_key] + pick_from_ranked(rem, per_cat - len(selected[cat_key])))

    return selected


def build_sheet_banner(width: int, title_line: str, stats_line: str, col_titles: list) -> np.ndarray:
    hdr = np.zeros((78, width, 3), dtype=np.uint8)
    hdr[:54] = (18, 24, 34)
    hdr[54:] = (30, 38, 52)
    cv2.putText(hdr, title_line, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, stats_line, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (115, 255, 160), 1, cv2.LINE_AA)
    n_cols = len(col_titles)
    cw = width // n_cols
    for ci, ct in enumerate(col_titles):
        cv2.putText(hdr, ct, (ci * cw + 6, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 232, 248), 1, cv2.LINE_AA)
    return hdr


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--per-cat", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.device == "cpu":
        # Keep CPU footprint gentle so live Stage 1 GPU DataLoaders aren't starved!
        torch.set_num_threads(min(4, os.cpu_count() or 4))
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = dict(np.load(os.path.join(args.cache_dir, "v3_meta.npz")))
    total_n = int(meta["total_n"])
    frames_mm = np.memmap(os.path.join(args.cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
    sem_mm = np.memmap(os.path.join(args.cache_dir, "teacher_sem_144x256.u8"), dtype=np.uint8, mode="r", shape=(total_n, SEM_H, SEM_W))
    dep_mm = np.memmap(os.path.join(args.cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
    boxes_mm = np.memmap(os.path.join(args.cache_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(total_n, 6, 6))

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    state_dict = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    ckpt_ep = ck.get("epoch", "final") if isinstance(ck, dict) else "unknown"
    tag = args.tag if args.tag else (f"ep{ckpt_ep:02d}" if isinstance(ckpt_ep, int) else str(ckpt_ep))

    model = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
    model.load_state_dict(state_dict, strict=True)

    selected = select_diverse_val50(
        args.cache_dir, meta, frames_mm, sem_mm, boxes_mm,
        per_cat=args.per_cat, min_gap=20, split_target=1,
    )
    ts_taipei = taipei_now_str()
    ep_id = meta["ep_id"]
    cam_pose = meta["cam_pose"]

    col_titles = [
        "1. Original (+GT CamPose)",
        "2. Dec(z_wm) (+PSNR)",
        "3. Depth Teacher-L",
        "4. Depth V3 (+PSNR)",
        "5. SemSeg (+Water & Pred CamPose)",
    ]

    all_recon_psnrs, all_dep_psnrs, all_dep_maes, all_dep_d125s, all_cp_errs = [], [], [], [], []
    all_w_inter = all_w_union = 0
    all_td_tp = all_td_fp = all_td_fn = 0
    cat_summaries = {}
    out_files = []

    for cat_key, cat_slug, cat_title in CAT_SPECS:
        idxs = selected[cat_key]
        rows = []
        c_rec, c_dep, c_dmae, c_dd125, c_cp = [], [], [], [], []
        w_inter = w_union = 0
        td_tp = td_fp = td_fn = 0
        frame_records = []

        for idx in idxs:
            rgb_full = np.array(frames_mm[idx], dtype=np.uint8)
            x = torch.from_numpy(rgb_full).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            x144 = F.interpolate(x, size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)
            o = model(x, run_decoder=True)

            rec = o["recon"][0].float().clamp(0.0, 1.0)
            dep_p = o["depth"][0, 0].float().clamp(0.0, 1.0).cpu().numpy()
            dep_g = np.array(dep_mm[idx], dtype=np.float32)
            sem_p = o["sem_logits"][0].argmax(dim=0).cpu().numpy().astype(np.uint8)
            sem_g = np.array(sem_mm[idx], dtype=np.uint8)
            cp_p = o["cam_pose"][0].float().cpu().numpy()
            cp_g = cam_pose[idx].astype(np.float32)

            psnr_r = float(-10.0 * math.log10(max(1e-8, float(((rec - x144[0]) ** 2).mean().item()))))
            psnr_d = float(-10.0 * math.log10(max(1e-8, float(((dep_p - dep_g) ** 2).mean()))))
            dep_mae = float(np.abs(dep_p - dep_g).mean())
            ratio_d = np.maximum((dep_p + 0.05) / (dep_g + 0.05), (dep_g + 0.05) / (dep_p + 0.05))
            dep_d125 = float((ratio_d < 1.25).mean())
            c_rec.append(psnr_r); c_dep.append(psnr_d); c_dmae.append(dep_mae); c_dd125.append(dep_d125)
            all_recon_psnrs.append(psnr_r); all_dep_psnrs.append(psnr_d)
            all_dep_maes.append(dep_mae); all_dep_d125s.append(dep_d125)

            wi = int(((sem_p == 6) & (sem_g == 6)).sum())
            wu = int(((sem_p == 6) | (sem_g == 6)).sum())
            w_inter += wi; w_union += wu
            all_w_inter += wi; all_w_union += wu

            cp_err = abs(float(cp_p[0]) - float(cp_g[0]))
            c_cp.append(cp_err); all_cp_errs.append(cp_err)
            td_prob = 1.0 / (1.0 + math.exp(-float(cp_p[2])))
            td_pr = (td_prob >= 0.5)
            td_tr = (float(cp_g[2]) >= 0.5)
            td_tp += int(td_pr and td_tr); td_fp += int(td_pr and not td_tr); td_fn += int((not td_pr) and td_tr)
            all_td_tp += int(td_pr and td_tr); all_td_fp += int(td_pr and not td_tr); all_td_fn += int((not td_pr) and td_tr)

            orig_u8 = np.ascontiguousarray((x144[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))
            rec_u8 = np.ascontiguousarray((rec.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))
            dgt_c = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(np.clip(dep_g * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))
            dp_c = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(np.clip(dep_p * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))
            sem_c = np.ascontiguousarray(SEM_COLORS[np.clip(sem_p, 0, 7)])

            wf_p = float((sem_p == 6).mean()) * 100.0
            cv2.putText(orig_u8, f"ep={int(ep_id[idx])} #{idx} P={cp_g[0]:+.2f} TD={int(cp_g[2])}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(rec_u8, f"Dec(z_wm) {psnr_r:.2f} dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 130), 1, cv2.LINE_AA)
            cv2.putText(dgt_c, "Depth Teacher-L", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(dp_c, f"Dep {psnr_d:.1f}dB d1.25={dep_d125*100:.0f}%", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 130), 1, cv2.LINE_AA)
            cv2.putText(sem_c, f"P={cp_p[0]:+.2f} TD={td_prob:.2f} W={wf_p:.1f}%", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(np.concatenate([orig_u8, rec_u8, dgt_c, dp_c, sem_c], axis=1))
            frame_records.append({
                "idx": int(idx), "ep_id": int(ep_id[idx]),
                "recon_psnr": round(psnr_r, 2), "depth_psnr": round(psnr_d, 2),
                "depth_mae": round(dep_mae, 4), "depth_delta125": round(dep_d125, 4),
                "gt_pitch": round(float(cp_g[0]), 3), "pred_pitch": round(float(cp_p[0]), 3),
                "pred_td_prob": round(td_prob, 3), "pred_water_pct": round(wf_p, 2),
            })

        w_iou = float(w_inter) / max(1, w_union)
        td_f1 = (2.0 * td_tp) / max(1, 2 * td_tp + td_fp + td_fn)
        r_arr = np.array(c_rec) if c_rec else np.zeros((1,))
        d_arr = np.array(c_dep) if c_dep else np.zeros((1,))
        dmae_m = float(np.mean(c_dmae)) if c_dmae else 0.0
        dd125_m = float(np.mean(c_dd125)) if c_dd125 else 0.0
        cat_stat = {
            "category": cat_slug,
            "n_frames": len(idxs),
            "recon_psnr_mean": round(float(r_arr.mean()), 2),
            "recon_psnr_p10": round(float(np.percentile(r_arr, 10)), 2),
            "recon_psnr_min": round(float(r_arr.min()), 2),
            "depth_psnr_mean": round(float(d_arr.mean()), 2),
            "depth_mae": round(dmae_m, 4),
            "depth_delta125": round(dd125_m, 4),
            "water_iou": round(w_iou, 4),
            "cam_pitch_mae": round(float(np.mean(c_cp)) if c_cp else 0.0, 4),
            "topdown_f1": round(td_f1, 4),
            "frames": frame_records,
        }
        cat_summaries[cat_key] = cat_stat

        if rows:
            grid_body = np.concatenate(rows, axis=0)
            banner = build_sheet_banner(
                grid_body.shape[1],
                f"{cat_title} | VisionV3 ({os.path.basename(args.ckpt)}, {tag}) | {ts_taipei}",
                f"N={len(idxs)} | Recon={cat_stat['recon_psnr_mean']:.2f}dB (p10={cat_stat['recon_psnr_p10']:.2f}) | Depth={cat_stat['depth_psnr_mean']:.2f}dB d1.25={dd125_m*100:.1f}% MAE={dmae_m:.4f} | WaterIoU={w_iou:.3f}",
                col_titles,
            )
            sheet = np.concatenate([banner, grid_body], axis=0)
            out_jpg = os.path.join(args.out_dir, f"v3_val50_{cat_key}.jpg")
            cv2.imwrite(out_jpg, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            out_files.append(out_jpg)

    r_all = np.array(all_recon_psnrs) if all_recon_psnrs else np.zeros((1,))
    d_all = np.array(all_dep_psnrs) if all_dep_psnrs else np.zeros((1,))
    overall_dmae = round(float(np.mean(all_dep_maes)) if all_dep_maes else 0.0, 4)
    overall_dd125 = round(float(np.mean(all_dep_d125s)) if all_dep_d125s else 0.0, 4)
    summary = {
        "updated_taipei": ts_taipei,
        "ckpt": os.path.basename(args.ckpt),
        "epoch": ckpt_ep,
        "tag": tag,
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "total_frames": len(all_recon_psnrs),
        "val_depth_delta125": overall_dd125,
        "val_depth_mae": overall_dmae,
        "overall": {
            "recon_psnr_mean": round(float(r_all.mean()), 2),
            "recon_psnr_p10": round(float(np.percentile(r_all, 10)), 2),
            "recon_psnr_min": round(float(r_all.min()), 2),
            "depth_psnr_mean": round(float(d_all.mean()), 2),
            "val_depth_delta125": overall_dd125,
            "val_depth_mae": overall_dmae,
            "water_iou": round(float(all_w_inter) / max(1, all_w_union), 4),
            "cam_pitch_mae": round(float(np.mean(all_cp_errs)) if all_cp_errs else 0.0, 4),
            "topdown_f1": round((2.0 * all_td_tp) / max(1, 2 * all_td_tp + all_td_fp + all_td_fn), 4),
        },
        "categories": cat_summaries,
    }
    sum_p = os.path.join(args.out_dir, "v3_val50_summary.json")
    with open(sum_p, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[Val50 DONE] ({summary['elapsed_sec']}s on {device}) {ts_taipei} | overall={json.dumps(summary['overall'])}", flush=True)
    if args.gcs_dir:
        base = args.gcs_dir.rstrip("/")
        for fp in out_files:
            gcs_upload(fp, f"{base}/previews/{os.path.basename(fp)}")
        gcs_upload(sum_p, f"{base}/logs/v3_val50_summary.json")


if __name__ == "__main__":
    main()
