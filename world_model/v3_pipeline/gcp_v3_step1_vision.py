#!/usr/bin/env python3
"""
V3 Stage 1 — Unified `VisionV3_ConvNeXtFemto` + NO-SKIP `SharedLatentDecoderV3(z_wm) >= 30 dB`
+ Option 1A Matryoshka Light Semantic Alignment (`z_wm[:, 0:16]`) + `cam_pose` + `Water` SemSeg!

Two-Stage Anti-Interference Training:
  - Stage A (14 Epochs, ~2.2 hr on L4 24GB):
      * Shared `z_wm [64, 18, 32]` -> `SharedLatentDecoderV3(z_wm)` (ZERO `s1` skip!): Saturated PSNR + MSE + L1 + MSGrad -> Targets >= 30.0 dB!
      * Depth (5-Scale DPT vs Depth-Anything-V2-Large): >= 30.0 dB!
      * SemSeg (8 classes, Class 6 Water weighted 2.5x!): fixes zero-water blindness!
      * CenterNet ObjDet + CLIP 512D
      * Option 1A Matryoshka (`λ = 0.05`): ROI-pooled `z_wm[:, 0:16]` aligned to object class + CLIP!
      * NEW `cam_pose [pitch_norm, horizon_y, topdown_logit]`: supervised across all 125K + boosted on `com_pos_1..4`!
      * Exports live visual preview strip (`v3_stage1_preview_epXX.jpg`) every 2 epochs + GCS sync!
  - Stage B (5 Epochs, Stage A FROZEN -> ZERO 30dB/Depth degradation!):
      * GameState-13 (real Water/Map/Menu/Vehicle) + QTE-4 + Nav4 + S0 heads!
"""
import argparse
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W, DET_H, DET_W, WM_H, WM_W,
    NUM_DET_CLASSES, NUM_SEM_CLASSES, NUM_GAME_STATES, NUM_QTE_CLASSES, MATRYOSHKA_DESC_CH,
    VisionV3_ConvNeXtFemto,
)


def ms_grad_loss(pred: torch.Tensor, target: torch.Tensor, scales: int = 3) -> torch.Tensor:
    loss = 0.0
    p, t = pred, target
    for _ in range(scales):
        dx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
        dx_t = t[:, :, :, 1:] - t[:, :, :, :-1]
        dy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
        dy_t = t[:, :, 1:, :] - t[:, :, :-1, :]
        loss = loss + F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)
        p = F.avg_pool2d(p, 2)
        t = F.avg_pool2d(t, 2)
    return loss / float(scales)


def saturated_psnr_recon_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pushes per-frame worst-case PSNR over 30 dB while keeping sharp edges."""
    mse_per = ((pred - target) ** 2).mean(dim=(1, 2, 3))
    sat_log = torch.log10(mse_per + 2.5e-4).mean()  # pushes every frame toward 33+ dB!
    return 30.0 * mse_per.mean() + 5.0 * F.l1_loss(pred, target) + 2.5 * ms_grad_loss(pred, target, 3) + 0.8 * sat_log


def centernet_focal_loss(logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    # Active classes 0..2 (vehicle, person, sign/light)
    p = torch.sigmoid(logits[:, :3]).clamp(1e-4, 1.0 - 1e-4)
    g = gt[:, :3]
    pos_m = (g >= 0.99).float()
    neg_w = torch.pow(1.0 - g, 4.0)
    pos_l = -torch.log(p) * torch.pow(1.0 - p, 2.0) * pos_m
    neg_l = -torch.log(1.0 - p) * torch.pow(p, 2.0) * neg_w * (1.0 - pos_m)
    num_pos = pos_m.sum().clamp_min(1.0)
    return (pos_l.sum() + neg_l.sum()) / num_pos


def polar_stick_loss(pred6: torch.Tensor, gt6: torch.Tensor) -> torch.Tensor:
    l_loss = F.smooth_l1_loss(pred6[:, 0:2], gt6[:, 0:2], beta=0.1)
    r_loss = F.smooth_l1_loss(pred6[:, 2:4], gt6[:, 2:4], beta=0.1)
    t_loss = F.smooth_l1_loss(pred6[:, 4:6], gt6[:, 4:6], beta=0.1)
    return l_loss + r_loss + t_loss


class V3VisionDataset(Dataset):
    def __init__(self, cache_dir: str, split: int = 0, meta_npz: str = ""):
        meta_path = meta_npz if meta_npz else os.path.join(cache_dir, "v3_meta.npz")
        meta = dict(np.load(meta_path, allow_pickle=True))
        total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
        self.meta_path = meta_path
        self.frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        self.sem = np.memmap(os.path.join(cache_dir, "teacher_sem_144x256.u8"), dtype=np.uint8, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.dep = np.memmap(os.path.join(cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.hm = np.memmap(os.path.join(cache_dir, "teacher_det_hm_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, NUM_DET_CLASSES, DET_H, DET_W))
        self.wh = np.memmap(os.path.join(cache_dir, "teacher_det_wh_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, 2, DET_H, DET_W))
        self.clip = np.memmap(os.path.join(cache_dir, "teacher_clip_512.f16"), dtype=np.float16, mode="r", shape=(total_n, 512))
        self.boxes = np.memmap(os.path.join(cache_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(total_n, 6, 6))
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)
        self.has_road = np.fromfile(os.path.join(cache_dir, "teacher_has_road.u8"), dtype=np.uint8)

        self.ep_id = meta["ep_id"]
        self.split_id = meta["split_id"]
        self.domain = meta["domain_id"]
        self.state13 = meta["game_state13"]
        self.qte = meta["qte_cls"]
        self.nav = meta["nav_hint"]
        self.has_gps = meta["has_gps"]
        self.stuck = meta["stuck_flag"]
        self.has_nav_lbl = meta["has_nav_lbl"]
        self.has_stuck_lbl = meta["has_stuck_lbl"]
        self.s0_route = meta["s0_route"]
        self.s0_act16 = meta["s0_act16"]
        self.s0_act_valid = meta["s0_act_valid"]
        self.cam_pose = meta["cam_pose"]
        self.has_cam_pose = meta["has_cam_pose"] if "has_cam_pose" in meta else np.ones((total_n,), dtype=np.uint8)
        self.is_cam_pose_clip = meta["is_cam_pose_clip"]
        self.is_water_scene = meta["is_water_scene"]
        self.in_boat = meta["in_boat"] if "in_boat" in meta else np.zeros((total_n,), dtype=np.uint8)
        drop_mask = meta["drop_frame_mask"] if "drop_frame_mask" in meta else np.zeros((total_n,), dtype=np.uint8)
        self.drop_frame_mask = drop_mask
        self.idxs = np.where((self.split_id == split) & (drop_mask == 0))[0]
        self.split = split

    def make_stageA_weights(self):
        w = np.ones((len(self.idxs),), dtype=np.float64)
        for k, idx in enumerate(self.idxs):
            d = int(self.domain[idx])
            if d == 1: w[k] = 0.55        # 84K public driving
            elif d == 2: w[k] = 0.85      # Bonus clean 854p
            elif d == 3: w[k] = 1.65      # NEW 2026-12-23 clean gold recordings!
            if self.is_water_scene[idx] == 1: w[k] = max(w[k], 1.8)
            if self.is_cam_pose_clip[idx] == 1: w[k] = max(w[k], 2.0)
        return torch.from_numpy(w)

    def make_stageB_weights(self):
        w = np.ones((len(self.idxs),), dtype=np.float64)
        for k, idx in enumerate(self.idxs):
            d = int(self.domain[idx])
            if d == 1: w[k] = 0.15
            elif d == 3: w[k] = 1.80
            if self.state13[idx, 0] == 1 or self.state13[idx, 1] == 1 or self.state13[idx, 2] == 1:
                w[k] = max(w[k], 4.5)
            if self.state13[idx, 5] == 1 or self.in_boat[idx] == 1:
                w[k] = max(w[k], 6.0)  # real in_water / boat!
            if self.qte[idx] > 0: w[k] = max(w[k], 7.0)
            if self.state13[idx, 6] == 1 or self.state13[idx, 8] == 1 or self.state13[idx, 9] == 1: w[k] = max(w[k], 6.0)
        return torch.from_numpy(w)

    def compute_state13_pos_weight(self):
        m = np.isin(self.domain[self.idxs], [0, 2, 3])
        st = self.state13[self.idxs][m]
        pos = np.maximum(st.sum(axis=0), 1.0)
        neg = np.maximum(len(st) - pos, 1.0)
        return torch.from_numpy(np.clip(neg / pos, 1.0, 15.0).astype(np.float32))

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        i = int(self.idxs[k])
        img = torch.from_numpy(np.array(self.frames[i])).permute(2, 0, 1).float() / 255.0
        sem = torch.from_numpy(np.array(self.sem[i], dtype=np.int64))
        dep = torch.from_numpy(np.array(self.dep[i], dtype=np.float32)).unsqueeze(0)
        hm = torch.from_numpy(np.array(self.hm[i], dtype=np.float32))
        wh = torch.from_numpy(np.array(self.wh[i], dtype=np.float32))
        clip = torch.from_numpy(np.array(self.clip[i], dtype=np.float32))
        box0 = torch.from_numpy(np.array(self.boxes[i, 0], dtype=np.float32))  # top-1 object box [cx,cy,w,h,cls,conf]
        cp = torch.from_numpy(self.cam_pose[i].astype(np.float32))
        st13 = torch.from_numpy(self.state13[i].astype(np.float32))
        return {
            "idx": i, "img": img, "sem": sem, "dep": dep, "hm": hm, "wh": wh, "clip": clip,
            "box0": box0, "cam_pose": cp, "has_cam_pose": float(self.has_cam_pose[i]),
            "is_cp_clip": float(self.is_cam_pose_clip[i]),
            "is_water": float(self.is_water_scene[i]), "domain": int(self.domain[i]),
            "state13": st13, "qte": int(self.qte[i]),
            "nav": float(self.nav[i]), "has_gps": float(self.has_gps[i]),
            "road_cx": float(self.road_cx[i]), "has_road": float(self.has_road[i]),
            "stuck": float(self.stuck[i]), "has_nav_lbl": float(self.has_nav_lbl[i]),
            "has_stuck_lbl": float(self.has_stuck_lbl[i]),
            "s0_route": int(self.s0_route[i]),
            "s0_act16": torch.from_numpy(self.s0_act16[i].astype(np.float32)),
            "s0_act_valid": float(self.s0_act_valid[i]),
        }


def extract_matryoshka_roi_desc(z_wm: torch.Tensor, box0: torch.Tensor) -> torch.Tensor:
    """
    Option 1A: Bilinearly sample `z_wm[:, 0:16, :, :]` at each item's top-1 object center (cx, cy),
    falling back to global mean if no object detected (conf < 0.35).
    """
    B = z_wm.shape[0]
    desc_map = z_wm[:, 0:MATRYOSHKA_DESC_CH]  # [B, 16, 18, 32]
    # grid_sample expects coords in [-1, 1]
    gx = (box0[:, 0] * 2.0 - 1.0).view(B, 1, 1, 1)
    gy = (box0[:, 1] * 2.0 - 1.0).view(B, 1, 1, 1)
    grid = torch.cat([gx, gy], dim=-1)  # [B, 1, 1, 2]
    sampled = F.grid_sample(desc_map, grid, mode="bilinear", align_corners=False).view(B, MATRYOSHKA_DESC_CH)
    glob = desc_map.mean(dim=(2, 3))
    has_obj = (box0[:, 5:6] >= 0.35).float()
    return sampled * has_obj + glob * (1.0 - has_obj)


@torch.no_grad()
def evaluate_and_preview(model, val_ds, val_loader, device, out_dir, tag, gcs_dir=None):
    model.eval()
    recon_psnrs, dep_psnrs, dep_3d_psnrs = [], [], []
    water_inter = water_union = 0
    cp_pitch_errs = []
    td_tp = td_fp = td_fn = 0

    for b in val_loader:
        x = b["img"].to(device, non_blocking=True)
        x144 = F.interpolate(x, size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)
        dep_gt = b["dep"].to(device, non_blocking=True)
        sem_gt = b["sem"].to(device, non_blocking=True)
        cp_gt = b["cam_pose"].to(device, non_blocking=True)
        st13 = b["state13"].to(device, non_blocking=True)
        dep_valid = ((st13[:, 0] < 0.5) & (st13[:, 1] < 0.5) & (st13[:, 2] < 0.5))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float16, enabled=(device.type == "cuda")):
            o = model(x, run_decoder=True)
        rec = o["recon"].float().clamp(0.0, 1.0)
        dep = o["depth"].float().clamp(0.0, 1.0)
        mse_r = ((rec - x144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
        mse_d = ((dep - dep_gt) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
        psnr_d_batch = -10.0 * torch.log10(mse_d)
        recon_psnrs.extend((-10.0 * torch.log10(mse_r)).cpu().tolist())
        dep_psnrs.extend(psnr_d_batch.cpu().tolist())
        if dep_valid.any():
            dep_3d_psnrs.extend(psnr_d_batch[dep_valid].cpu().tolist())

        sem_p = o["sem_logits"].argmax(dim=1)
        water_inter += int(((sem_p == 6) & (sem_gt == 6)).sum().item())
        water_union += int(((sem_p == 6) | (sem_gt == 6)).sum().item())

        cp_p = o["cam_pose"].float()
        cp_pitch_errs.extend((cp_p[:, 0] - cp_gt[:, 0]).abs().cpu().tolist())
        td_pred = (torch.sigmoid(cp_p[:, 2]) >= 0.5)
        td_true = (cp_gt[:, 2] >= 0.5)
        td_tp += int((td_pred & td_true).sum().item())
        td_fp += int((td_pred & ~td_true).sum().item())
        td_fn += int((~td_pred & td_true).sum().item())

    r_arr = np.array(recon_psnrs)
    d_arr = np.array(dep_psnrs)
    d3d_arr = np.array(dep_3d_psnrs) if dep_3d_psnrs else d_arr
    water_iou = float(water_inter) / max(1, water_union)
    td_f1 = (2.0 * td_tp) / max(1, 2 * td_tp + td_fp + td_fn)
    metrics = {
        "tag": tag,
        "val_recon_psnr_mean": round(float(r_arr.mean()), 2),
        "val_recon_psnr_p10": round(float(np.percentile(r_arr, 10)), 2),
        "val_recon_psnr_min": round(float(r_arr.min()), 2),
        "val_depth_3d_psnr_mean": round(float(d3d_arr.mean()), 2),
        "val_depth_psnr_mean": round(float(d_arr.mean()), 2),
        "val_water_iou": round(water_iou, 4),
        "val_cam_pitch_mae": round(float(np.mean(cp_pitch_errs)), 4),
        "val_topdown_f1": round(td_f1, 4),
    }

    # Build 8-row live visual QA strip across diverse Val frames (Water, TopDown com_pos_2, Night/Dusk Driving, Crash)
    sem_colors = np.array([
        [40, 40, 45], [120, 190, 255], [90, 90, 110], [235, 70, 70],
        [150, 130, 110], [60, 175, 80], [0, 220, 245], [250, 215, 50],
    ], dtype=np.uint8)
    val_idxs = val_ds.idxs
    w_cand = [k for k, gi in enumerate(val_idxs) if val_ds.is_water_scene[gi] == 1]
    c_cand = [k for k, gi in enumerate(val_idxs) if val_ds.is_cam_pose_clip[gi] == 1]
    n_cand = [k for k, gi in enumerate(val_idxs) if val_ds.domain[gi] == 3 and val_ds.is_water_scene[gi] == 0 and val_ds.is_cam_pose_clip[gi] == 0]
    o_cand = [k for k, gi in enumerate(val_idxs) if val_ds.domain[gi] == 0]
    picks = []
    for arr, cnt in [(w_cand, 2), (c_cand, 2), (n_cand, 2), (o_cand, 2)]:
        if arr:
            for p in np.linspace(0, len(arr) - 1, min(cnt, len(arr)), dtype=int):
                picks.append(arr[p])
    rows = []
    for k in picks[:8]:
        item = val_ds[k]
        x = item["img"].unsqueeze(0).to(device)
        x144 = F.interpolate(x, size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)
        o = model(x, run_decoder=True)
        rec = o["recon"][0].float().clamp(0, 1)
        dep = o["depth"][0, 0].float().clamp(0, 1).cpu().numpy()
        dep_gt = item["dep"][0].numpy()
        psnr_r = float(-10.0 * math.log10(max(1e-8, float(((rec - x144[0]) ** 2).mean().item()))))
        psnr_d = float(-10.0 * math.log10(max(1e-8, float(((dep - dep_gt) ** 2).mean()))))

        orig_u8 = np.ascontiguousarray((x144[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        rec_u8 = np.ascontiguousarray((rec.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        dgt_c = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(np.clip(dep_gt * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))
        dp_c = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(np.clip(dep * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))
        sem_p = o["sem_logits"][0].argmax(dim=0).cpu().numpy()
        sem_c = np.ascontiguousarray(sem_colors[np.clip(sem_p, 0, 7)])

        cp_p = o["cam_pose"][0].float().cpu().numpy()
        cp_g = item["cam_pose"].numpy()
        td_p = 1.0 / (1.0 + math.exp(-float(cp_p[2])))
        cv2.putText(orig_u8, f"GT pitch={cp_g[0]:+.2f} TD={int(cp_g[2])}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(rec_u8, f"Dec(z_wm) {psnr_r:.2f} dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 255, 130), 1, cv2.LINE_AA)
        cv2.putText(dgt_c, "Depth Teacher-L", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(dp_c, f"Depth V3 {psnr_d:.2f} dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 255, 130), 1, cv2.LINE_AA)
        cv2.putText(sem_c, f"Sem+Water P={cp_p[0]:+.2f} TD={td_p:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.concatenate([orig_u8, rec_u8, dgt_c, dp_c, sem_c], axis=1))
    if rows:
        grid = np.concatenate(rows, axis=0)
        preview_p = os.path.join(out_dir, f"v3_stage1_preview_{tag}.jpg")
        cv2.imwrite(preview_p, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 91])
        if gcs_dir:
            subprocess.run(["gsutil", "-q", "cp", preview_p, f"{gcs_dir.rstrip('/')}/previews/"], check=False)

    return metrics


@torch.no_grad()
def evaluate_stage1b(model, val_loader, device):
    """Comprehensive Stage 1-B validation metrics on frozen-backbone downstream heads."""
    model.eval()
    st_preds, st_gts = [], []
    qte_preds, qte_gts = [], []
    gps_errs, gps_p_preds, gps_p_gts = [], [], []
    rcx_errs = []
    s0_act_errs, s0_btn_preds, s0_btn_gts = [], [], []
    s0_rte_ok = s0_rte_n = 0

    for b in val_loader:
        x = b["img"].to(device, non_blocking=True)
        st13 = b["state13"].to(device, non_blocking=True)
        qte = b["qte"].to(device, non_blocking=True)
        dom = b["domain"].to(device, non_blocking=True)
        nav_gt = b["nav"].to(device, non_blocking=True)
        has_gps = b["has_gps"].to(device, non_blocking=True)
        h_nav = b["has_nav_lbl"].to(device, non_blocking=True)
        rcx = b["road_cx"].to(device, non_blocking=True)
        h_rd = b["has_road"].to(device, non_blocking=True)
        s0_act = b["s0_act16"].to(device, non_blocking=True)
        s0_v = b["s0_act_valid"].to(device, non_blocking=True)
        s0_r = b["s0_route"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float16, enabled=(device.type == "cuda")):
            o = model(x, run_decoder=False)

        st_m = ((dom == 0) | (dom == 2) | (dom == 3))
        if st_m.any():
            st_preds.append((torch.sigmoid(o["game_state_logits"].float()[st_m]) >= 0.5).cpu().numpy().astype(np.uint8))
            st_gts.append((st13[st_m] >= 0.5).cpu().numpy().astype(np.uint8))

        q_m = ((dom == 0) | (dom == 3))
        if q_m.any():
            qte_preds.append(o["qte_logits"].float()[q_m].argmax(dim=-1).cpu().numpy())
            qte_gts.append(qte[q_m].cpu().numpy())

        nv = o["nav_aux"].float()
        g_m = (h_nav > 0.5) & (has_gps > 0.5)
        if g_m.any():
            gps_errs.append((torch.tanh(nv[g_m, 0]) - nav_gt[g_m]).abs().cpu().numpy())
        gp_m = (h_nav > 0.5)
        if gp_m.any():
            gps_p_preds.append((torch.sigmoid(nv[gp_m, 1]) >= 0.5).cpu().numpy().astype(np.uint8))
            gps_p_gts.append((has_gps[gp_m] >= 0.5).cpu().numpy().astype(np.uint8))
        rd_m = (h_rd > 0.5)
        if rd_m.any():
            rcx_errs.append((torch.tanh(nv[rd_m, 2]) - rcx[rd_m]).abs().cpu().numpy())

        a_m = (s0_v > 0.5)
        if a_m.any():
            s0_act_errs.append((o["s0_act_cont"].float()[a_m] - s0_act[a_m, :6]).abs().mean(dim=-1).cpu().numpy())
            s0_btn_preds.append((torch.sigmoid(o["s0_act_btn_logits"].float()[a_m]) >= 0.5).cpu().numpy().astype(np.uint8))
            s0_btn_gts.append((s0_act[a_m, 6:16] >= 0.5).cpu().numpy().astype(np.uint8))

        r_m = (s0_r >= 0)
        if r_m.any():
            rp = o["s0_route_logits"].float()[r_m].argmax(dim=-1)
            s0_rte_ok += int((rp == s0_r[r_m]).sum().item())
            s0_rte_n += int(r_m.sum().item())

    def _bin_f1(p_arr, g_arr):
        tp = int(((p_arr == 1) & (g_arr == 1)).sum())
        fp = int(((p_arr == 1) & (g_arr == 0)).sum())
        fn = int(((p_arr == 0) & (g_arr == 1)).sum())
        return float((2.0 * tp) / max(1, 2 * tp + fp + fn))

    if st_preds:
        sp = np.concatenate(st_preds, axis=0)
        sg = np.concatenate(st_gts, axis=0)
        st_micro_f1 = _bin_f1(sp, sg)
        cls_f1s = [_bin_f1(sp[:, c], sg[:, c]) for c in range(NUM_GAME_STATES) if sg[:, c].sum() > 0]
        st_macro_f1 = float(np.mean(cls_f1s)) if cls_f1s else 0.0
        menu_map_f1 = _bin_f1(sp[:, 0:3], sg[:, 0:3]) if sg[:, 0:3].sum() > 0 else 1.0
        in_veh_f1 = _bin_f1(sp[:, 3], sg[:, 3]) if sg[:, 3].sum() > 0 else 0.0
        on_foot_f1 = _bin_f1(sp[:, 4], sg[:, 4]) if sg[:, 4].sum() > 0 else 0.0
        in_water_f1 = _bin_f1(sp[:, 5], sg[:, 5]) if sg[:, 5].sum() > 0 else 0.0
    else:
        st_micro_f1 = st_macro_f1 = menu_map_f1 = in_veh_f1 = on_foot_f1 = in_water_f1 = 0.0

    if qte_preds:
        qp = np.concatenate(qte_preds)
        qg = np.concatenate(qte_gts)
        qte_acc = float((qp == qg).mean())
        q_f1s = [_bin_f1((qp == c).astype(np.uint8), (qg == c).astype(np.uint8)) for c in range(NUM_QTE_CLASSES) if (qg == c).sum() > 0]
        qte_macro_f1 = float(np.mean(q_f1s)) if q_f1s else 0.0
    else:
        qte_acc = qte_macro_f1 = 0.0

    gps_mae = float(np.mean(np.concatenate(gps_errs))) if gps_errs else 0.0
    gps_pres_f1 = _bin_f1(np.concatenate(gps_p_preds), np.concatenate(gps_p_gts)) if gps_p_preds else 0.0
    rcx_mae = float(np.mean(np.concatenate(rcx_errs))) if rcx_errs else 0.0
    s0_act_l1 = float(np.mean(np.concatenate(s0_act_errs))) if s0_act_errs else 0.0
    s0_btn_f1 = _bin_f1(np.concatenate(s0_btn_preds, axis=0), np.concatenate(s0_btn_gts, axis=0)) if s0_btn_preds else 0.0
    s0_rte_acc = float(s0_rte_ok / max(1, s0_rte_n)) if s0_rte_n > 0 else 0.0

    score_b = (
        2.0 * st_macro_f1
        + 1.5 * st_micro_f1
        + 1.5 * in_veh_f1
        + 1.5 * in_water_f1
        + 1.5 * qte_acc
        + 1.0 * qte_macro_f1
        - 2.0 * gps_mae
        - 2.0 * s0_act_l1
        + 0.5 * s0_rte_acc
    )
    return {
        "val_state13_f1": round(st_micro_f1, 4),
        "val_state13_macro_f1": round(st_macro_f1, 4),
        "val_menu_map_f1": round(menu_map_f1, 4),
        "val_in_veh_f1": round(in_veh_f1, 4),
        "val_on_foot_f1": round(on_foot_f1, 4),
        "val_in_water_f1": round(in_water_f1, 4),
        "val_qte_acc": round(qte_acc, 4),
        "val_qte_macro_f1": round(qte_macro_f1, 4),
        "val_gps_mae": round(gps_mae, 4),
        "val_gps_pres_f1": round(gps_pres_f1, 4),
        "val_road_cx_mae": round(rcx_mae, 4),
        "val_s0_act_l1": round(s0_act_l1, 4),
        "val_s0_btn_f1": round(s0_btn_f1, 4),
        "val_s0_route_acc": round(s0_rte_acc, 4),
        "stage1b_score": round(score_b, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--meta-npz", default="", help="Optional override metadata NPZ (default: <cache-dir>/v3_meta.npz)")
    ap.add_argument("--save-prefix", default="vision_v3", help="Checkpoint prefix (e.g. vision_v31 -> vision_v31_best.pt)")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--resume-stageA", default="")
    ap.add_argument("--epochs-a", type=int, default=14)
    ap.add_argument("--epochs-b", type=int, default=5)
    ap.add_argument("--samples-a", type=int, default=48000)
    ap.add_argument("--samples-b", type=int, default=36000)
    ap.add_argument("--val-max-samples", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-b", type=float, default=8e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pretrained", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    tr_ds = V3VisionDataset(args.cache_dir, split=0, meta_npz=args.meta_npz)
    va_ds = V3VisionDataset(args.cache_dir, split=1, meta_npz=args.meta_npz)
    if len(va_ds) == 0:
        print("[V3 Stage1][WARN] Val split empty; falling back to split=0 subset for validation.", flush=True)
        va_ds = tr_ds
    va_sub = torch.utils.data.Subset(va_ds, np.linspace(0, len(va_ds) - 1, min(args.val_max_samples, len(va_ds)), dtype=int).tolist())
    va_loader = DataLoader(va_sub, batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"))
    print(f"[V3 Stage1] meta={tr_ds.meta_path} | train={len(tr_ds):,} | val={len(va_ds):,} (eval_sub={len(va_sub):,}) | save_prefix={args.save_prefix}", flush=True)

    model = VisionV3_ConvNeXtFemto(pretrained=args.pretrained).to(device)
    if args.resume_stageA and os.path.exists(args.resume_stageA):
        ck_res = torch.load(args.resume_stageA, map_location=device, weights_only=False)
        sd_res = ck_res["model"] if isinstance(ck_res, dict) and "model" in ck_res else ck_res
        model.load_state_dict(sd_res, strict=True)
        print(f"[V3 Stage1-A] Warm-started from --resume-stageA: {args.resume_stageA} (ep={ck_res.get('epoch', '?') if isinstance(ck_res, dict) else '?'})", flush=True)
    elif args.resume_stageA:
        raise FileNotFoundError(f"--resume-stageA checkpoint not found: {args.resume_stageA}")

    sem_class_w = torch.tensor([0.7, 1.0, 1.1, 1.3, 1.0, 1.0, 2.2, 1.4], device=device)  # Class 6 Water gently boosted 2.2x
    td_pos_w = torch.tensor([2.5], device=device)
    stageA_best_path = os.path.join(args.out_dir, f"{args.save_prefix}_stageA_best.pt")

    # =========================================================================
    # STAGE A: Pure Vision, SharedLatentDecoderV3(z_wm) >= 30dB, Exact V2.2 30dB Depth, Water, CamPose, Matryoshka 1A
    # =========================================================================
    baseline_stageA_met = None
    if args.epochs_a > 0:
        print(f"[V3 Stage1-A] Training VisionV3 + NO-SKIP SharedLatentDecoderV3 ({args.epochs_a} ep x {args.samples_a:,} samples, lr={args.lr})...", flush=True)
        w_a = tr_ds.make_stageA_weights()
        opt_a = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=args.epochs_a, eta_min=1.5e-5)

        best_score = -1e9
        history = []
        for ep in range(1, args.epochs_a + 1):
            t0 = time.time()
            n_samp_a = min(args.samples_a, len(tr_ds))
            sampler = WeightedRandomSampler(w_a, num_samples=n_samp_a, replacement=True)
            loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=(n_samp_a >= args.batch_size))
            model.train()
            loss_acc = 0.0
            n_steps = 0
            for b in loader:
                x = b["img"].to(device, non_blocking=True)
                sem = b["sem"].to(device, non_blocking=True)
                dep = b["dep"].to(device, non_blocking=True)
                hm = b["hm"].to(device, non_blocking=True)
                wh = b["wh"].to(device, non_blocking=True)
                clip_gt = b["clip"].to(device, non_blocking=True)
                box0 = b["box0"].to(device, non_blocking=True).clone()
                cp_gt = b["cam_pose"].to(device, non_blocking=True)
                st13 = b["state13"].to(device, non_blocking=True)
                cp_boost = (1.0 + 2.5 * b["is_cp_clip"].to(device, non_blocking=True))

                # Anti-Overfitting Augmentation (Stage A Train split==0 ONLY!):
                # 1) 50% Random Horizontal Flip across img, sem, dep, hm, wh, and valid box0 cx!
                B = x.shape[0]
                flip_m = (torch.rand((B,), device=device) < 0.5)
                if flip_m.any():
                    x[flip_m] = torch.flip(x[flip_m], dims=[-1])
                    sem[flip_m] = torch.flip(sem[flip_m], dims=[-1])
                    dep[flip_m] = torch.flip(dep[flip_m], dims=[-1])
                    hm[flip_m] = torch.flip(hm[flip_m], dims=[-1])
                    wh[flip_m] = torch.flip(wh[flip_m], dims=[-1])
                    box_flip = flip_m & (box0[:, 5] >= 0.35)
                    if box_flip.any():
                        box0[box_flip, 0] = 1.0 - box0[box_flip, 0]

                # 2) Mild Brightness/Contrast Jitter BEFORE computing x144 Recon target!
                c_scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.88, 1.12)
                c_shift = torch.empty((B, 1, 1, 1), device=device).uniform_(-0.04, 0.04)
                x = (x * c_scale + c_shift).clamp(0.0, 1.0)
                x144 = F.interpolate(x, size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)

                opt_a.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    o = model(x, run_decoder=True)

                # All losses in FP32 for rock-solid >=30 dB precision!
                k_hard = max(1, B // 4)
                rec = o["recon"].float()
                rec_mse_b = ((rec - x144) ** 2).mean(dim=(1, 2, 3))
                rec_hard_mse = torch.topk(rec_mse_b, k_hard).values.mean()
                l_rec = (
                    25.0 * rec_mse_b.mean()
                    + 30.0 * rec_hard_mse
                    + 5.0 * F.l1_loss(rec, x144)
                    + 2.5 * ms_grad_loss(rec, x144, 3)
                    + 0.5 * (torch.log10(rec_mse_b + 2.5e-4) + 3.6).mean()
                )

                # Exact V2.2 30 dB Depth Loss strictly masked by 3D scenes (exclude menu/map/loading!)
                dep_valid = ((st13[:, 0] < 0.5) & (st13[:, 1] < 0.5) & (st13[:, 2] < 0.5)).float()
                dep_p = o["depth"].float()
                dep_mse_b = ((dep_p - dep) ** 2).mean(dim=(1, 2, 3))
                dep_hard_mse = torch.topk(dep_mse_b * dep_valid, k_hard).values.mean()
                dep_mse_3d = (dep_mse_b * dep_valid).sum() / dep_valid.sum().clamp_min(1.0)
                dep_l1_3d = ((dep_p - dep).abs().mean(dim=(1, 2, 3)) * dep_valid).sum() / dep_valid.sum().clamp_min(1.0)
                dep_w4 = dep_valid.view(-1, 1, 1, 1).clamp_min(0.05)
                l_dep_db = 1.0 * ((torch.log10(dep_mse_b + 2.5e-4) + 3.6) * dep_valid).sum() / dep_valid.sum().clamp_min(1.0)
                l_dep = (
                    70.0 * dep_mse_3d
                    + 85.0 * dep_hard_mse
                    + 14.0 * dep_l1_3d
                    + 7.0 * ms_grad_loss(dep_p * dep_w4, dep * dep_w4, 4)
                    + l_dep_db
                )

                l_sem = 2.2 * F.cross_entropy(o["sem_logits"].float(), sem, weight=sem_class_w)
                l_det = 1.2 * centernet_focal_loss(o["det_hm_logits"].float(), hm)
                pos_m = (hm[:, :3].amax(dim=1, keepdim=True) >= 0.99).float()
                l_wh = 2.0 * (F.l1_loss(o["det_wh"].float(), wh, reduction="none") * pos_m).sum() / pos_m.sum().clamp_min(1.0)
                l_clip = 2.0 * (1.0 - (o["clip"].float() * clip_gt).sum(dim=-1)).mean()

                # Option 1A: Matryoshka light semantic alignment on `z_wm[:, 0:16]` (gentle weight = 0.05!)
                roi_desc16 = extract_matryoshka_roi_desc(o["z_wm"].float(), box0)
                m_cls, m_clip = model.matryoshka_head(roi_desc16)
                has_obj = (box0[:, 5] >= 0.35)
                l_mat_clip = (1.0 - (m_clip * clip_gt).sum(dim=-1)).mean()
                l_mat_cls = F.cross_entropy(m_cls[has_obj], box0[has_obj, 4].long().clamp(0, NUM_DET_CLASSES - 1)) if has_obj.any() else torch.tensor(0.0, device=device)
                l_matryoshka = 0.05 * (l_mat_clip + 0.5 * l_mat_cls)

                # NEW CamPose loss (`pitch_norm`, `horizon_y`, `topdown_logit`) — strictly masked by has_cam_pose & 3D scenes!
                cp_p = o["cam_pose"].float()
                cp_valid = b["has_cam_pose"].to(device, non_blocking=True) * dep_valid
                cp_w = cp_boost * cp_valid
                cp_den = cp_w.sum().clamp_min(1.0)
                l_cp_p = (F.smooth_l1_loss(cp_p[:, 0], cp_gt[:, 0].clamp(-1.0, 1.0), beta=0.1, reduction="none") * cp_w).sum() / cp_den
                l_cp_h = (F.smooth_l1_loss(cp_p[:, 1], cp_gt[:, 1].clamp(0.0, 1.0), beta=0.1, reduction="none") * cp_w).sum() / cp_den
                l_cp_td = (F.binary_cross_entropy_with_logits(cp_p[:, 2], cp_gt[:, 2].clamp(0.0, 1.0), pos_weight=td_pos_w, reduction="none") * cp_w).sum() / cp_den
                l_cam_pose = 1.5 * (l_cp_p + l_cp_h + 0.8 * l_cp_td)

                loss = l_rec + l_dep + l_sem + l_det + l_wh + l_clip + l_matryoshka + l_cam_pose
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_a.step()
                loss_acc += float(loss.item())
                n_steps += 1
            sched_a.step()

            if ep % 2 == 0 or ep == 1 or ep == args.epochs_a:
                met = evaluate_and_preview(model, va_ds, va_loader, device, args.out_dir, f"ep{ep:02d}", args.gcs_dir)
                met["epoch"] = ep
                met["train_loss"] = round(loss_acc / max(1, n_steps), 4)
                met["sec"] = round(time.time() - t0, 1)
                history.append(met)
                print(f"[Stage1-A Ep {ep:02d}/{args.epochs_a}] {json.dumps(met)}", flush=True)
                score = met["val_recon_psnr_mean"] + 1.5 * met["val_depth_3d_psnr_mean"] + 8.0 * met["val_water_iou"] + 5.0 * met["val_topdown_f1"]
                if score > best_score:
                    best_score = score
                    torch.save({"model": model.state_dict(), "epoch": ep, "metrics": met}, stageA_best_path)
                with open(os.path.join(args.out_dir, "stage1_history.json"), "w") as f:
                    json.dump(history, f, indent=2)
                if args.gcs_dir:
                    subprocess.run(["gsutil", "-q", "cp", os.path.join(args.out_dir, "stage1_history.json"), f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)

        # Load best Stage A before Stage B (ONLY when Stage A actually ran!)
        if os.path.exists(stageA_best_path):
            model.load_state_dict(torch.load(stageA_best_path, map_location=device, weights_only=False)["model"], strict=True)
    else:
        print(f"[V3 Stage1-A] Skipped (--epochs-a 0); preserving exact --resume-stageA weights for frozen-backbone Stage 1-B.", flush=True)
        baseline_stageA_met = evaluate_and_preview(model, va_ds, va_loader, device, args.out_dir, "stage1b_baseline", args.gcs_dir)
        print(f"[V3 Stage1-B Baseline (Pre-Finetune Stage-A)] {json.dumps(baseline_stageA_met)}", flush=True)

    # =========================================================================
    # STAGE B: Downstream Heads (State13 + QTE4 + Nav4 + S0) with Stage A FROZEN!
    # =========================================================================
    final_p = os.path.join(args.out_dir, f"{args.save_prefix}_best.pt")
    hist_b_name = "stage1b_v31_history.json" if args.save_prefix == "vision_v31" else f"stage1b_{args.save_prefix}_history.json"
    hist_b_path = os.path.join(args.out_dir, hist_b_name)
    best_b_met = None

    if args.epochs_b > 0:
        print(f"[V3 Stage1-B] Freezing Stage-A Vision/Recon/Depth/Water/CamPose -> training downstream heads ({args.epochs_b} ep x {args.samples_b:,}, lr={args.lr_b})...", flush=True)
        stage_b_prefixes = ("s1_ui_pool.", "game_state_head.", "qte_head.", "nav_road_head.", "s0_route_head.", "s0_act_")
        trainable_b = []
        n_frozen = 0
        for n, p in model.named_parameters():
            if n.startswith(stage_b_prefixes):
                p.requires_grad_(True)
                trainable_b.append(p)
            else:
                p.requires_grad_(False)
                n_frozen += p.numel()
        n_train_b = sum(p.numel() for p in trainable_b)
        print(f"[V3 Stage1-B] Frozen params={n_frozen:,} | Trainable Stage-B params={n_train_b:,}", flush=True)

        w_b = tr_ds.make_stageB_weights()
        st_pos_w = tr_ds.compute_state13_pos_weight().to(device)
        opt_b = torch.optim.AdamW(trainable_b, lr=args.lr_b, weight_decay=1e-3)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=args.epochs_b, eta_min=5e-5)

        best_b_score = -1e9
        history_b = []
        # Baseline Stage 1-B metrics before epoch 1
        pre_b_met = evaluate_stage1b(model, va_loader, device)
        pre_b_met["epoch"] = 0
        pre_b_met["train_loss"] = None
        history_b.append(pre_b_met)
        print(f"[Stage1-B Ep 0/{args.epochs_b} (Pre)] {json.dumps(pre_b_met)}", flush=True)

        for ep in range(1, args.epochs_b + 1):
            t0 = time.time()
            n_samp_b = min(args.samples_b, len(tr_ds))
            sampler = WeightedRandomSampler(w_b, num_samples=n_samp_b, replacement=True)
            loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=(n_samp_b >= args.batch_size))

            # Strictly freeze ALL non-Stage-B modules in eval mode (BN, Dropout, ConvNeXt, Decoder, Depth, Sem, Det, CLIP, CamPose)!
            model.eval()
            for n, m in model.named_modules():
                if n.startswith(stage_b_prefixes):
                    m.train()

            loss_acc, n_steps = 0.0, 0
            for b in loader:
                x = b["img"].to(device, non_blocking=True)
                st13 = b["state13"].to(device, non_blocking=True)
                qte = b["qte"].to(device, non_blocking=True)
                dom = b["domain"].to(device, non_blocking=True)
                s0_act = b["s0_act16"].to(device, non_blocking=True)
                s0_v = b["s0_act_valid"].to(device, non_blocking=True)
                s0_r = b["s0_route"].to(device, non_blocking=True)
                nav_gt = b["nav"].to(device, non_blocking=True)
                has_gps = b["has_gps"].to(device, non_blocking=True)
                rcx = b["road_cx"].to(device, non_blocking=True)
                h_rd = b["has_road"].to(device, non_blocking=True)
                stk = b["stuck"].to(device, non_blocking=True)
                h_nav = b["has_nav_lbl"].to(device, non_blocking=True)
                h_stk = b["has_stuck_lbl"].to(device, non_blocking=True)

                opt_b.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    o = model(x, run_decoder=False)

                st_m = ((dom == 0) | (dom == 2) | (dom == 3)).float().unsqueeze(-1)
                l_st = (F.binary_cross_entropy_with_logits(o["game_state_logits"].float(), st13, pos_weight=st_pos_w, reduction="none") * st_m).sum() / (st_m.sum() * NUM_GAME_STATES).clamp_min(1.0)
                q_m = ((dom == 0) | (dom == 3))
                l_qte = F.cross_entropy(o["qte_logits"].float()[q_m], qte[q_m]) if q_m.any() else torch.tensor(0.0, device=device)

                nv = o["nav_aux"].float()
                l_nav = (F.smooth_l1_loss(torch.tanh(nv[:, 0]), nav_gt, reduction="none") * h_nav * has_gps).sum() / (h_nav * has_gps).sum().clamp_min(1.0)
                l_gps = (F.binary_cross_entropy_with_logits(nv[:, 1], has_gps, reduction="none") * h_nav).sum() / h_nav.sum().clamp_min(1.0)
                l_rcx = (F.smooth_l1_loss(torch.tanh(nv[:, 2]), rcx, reduction="none") * h_rd).sum() / h_rd.sum().clamp_min(1.0)
                l_stk = (F.binary_cross_entropy_with_logits(nv[:, 3], stk, pos_weight=torch.tensor([8.0], device=device), reduction="none") * h_stk).sum() / h_stk.sum().clamp_min(1.0)

                r_m = (s0_r >= 0)
                l_rte = F.cross_entropy(o["s0_route_logits"].float()[r_m], s0_r[r_m], label_smoothing=0.1) if r_m.any() else torch.tensor(0.0, device=device)
                a_m = (s0_v > 0.5)
                l_act = polar_stick_loss(o["s0_act_cont"].float()[a_m], s0_act[a_m, :6]) if a_m.any() else torch.tensor(0.0, device=device)
                l_btn = F.binary_cross_entropy_with_logits(o["s0_act_btn_logits"].float()[a_m], s0_act[a_m, 6:16]) if a_m.any() else torch.tensor(0.0, device=device)

                loss = 1.5 * l_st + 1.2 * l_qte + l_nav + 0.8 * l_gps + l_rcx + l_stk + 0.6 * l_rte + 1.0 * l_act + 0.8 * l_btn
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_b, 2.0)
                opt_b.step()
                loss_acc += float(loss.item()); n_steps += 1
            sched_b.step()

            met_b = evaluate_stage1b(model, va_loader, device)
            met_b["epoch"] = ep
            met_b["train_loss"] = round(loss_acc / max(1, n_steps), 4)
            met_b["sec"] = round(time.time() - t0, 1)
            history_b.append(met_b)
            print(f"[Stage1-B Ep {ep}/{args.epochs_b}] {json.dumps(met_b)}", flush=True)

            if met_b["stage1b_score"] > best_b_score:
                best_b_score = met_b["stage1b_score"]
                best_b_met = dict(met_b)
                torch.save({"model": model.state_dict(), "epoch_b": ep, "stage1b_metrics": best_b_met}, final_p)

            with open(hist_b_path, "w") as f:
                json.dump(history_b, f, indent=2)
            if args.gcs_dir:
                subprocess.run(["gsutil", "-q", "cp", hist_b_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)

        # Reload best Stage 1-B checkpoint before final Stage-A invariance check & save!
        if os.path.exists(final_p):
            model.load_state_dict(torch.load(final_p, map_location=device, weights_only=False)["model"], strict=True)

    # Final verification & save!
    final_met = evaluate_and_preview(model, va_ds, va_loader, device, args.out_dir, "final", args.gcs_dir)
    if baseline_stageA_met is not None:
        final_met["baseline_recon_psnr_mean"] = baseline_stageA_met["val_recon_psnr_mean"]
        final_met["baseline_depth_3d_psnr_mean"] = baseline_stageA_met["val_depth_3d_psnr_mean"]
        final_met["stageA_recon_delta_db"] = round(final_met["val_recon_psnr_mean"] - baseline_stageA_met["val_recon_psnr_mean"], 4)
        final_met["stageA_depth_delta_db"] = round(final_met["val_depth_3d_psnr_mean"] - baseline_stageA_met["val_depth_3d_psnr_mean"], 4)
    torch.save({"model": model.state_dict(), "metrics": final_met, "stage1b_metrics": best_b_met}, final_p)
    print(f"[V3 Stage1 DONE] Saved {final_p} | StageA={json.dumps(final_met)} | Stage1B_best={json.dumps(best_b_met)}", flush=True)
    if args.gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", final_p, f"{args.gcs_dir.rstrip('/')}/checkpoints/"], check=False)
        if os.path.exists(hist_b_path):
            subprocess.run(["gsutil", "-q", "cp", hist_b_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)


if __name__ == "__main__":
    main()
