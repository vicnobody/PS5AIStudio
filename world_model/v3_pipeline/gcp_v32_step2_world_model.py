#!/usr/bin/env python3
"""
V3.2 Stage 2 — Depth-to-Risk + Velocity-Aware World Model Training (`gcp_v32_step2_world_model.py`):
Strictly isolated from V3.1 (`gcp_v3_step2_world_model.py`) so V3.1 artifacts remain 100% reproducible.

Key V3.2 Upgrades over V3.1:
  1. Student `VisionV3.depth` Extraction (`student_depth_cue_v32.npz`, ~2 MB, ~35s on L4):
     Extracts upper-hood 3-band 85th-percentile depth `[uL, uC, uR]` directly from frozen
     `vision_v31_best.pt` (ZERO teacher-student domain gap at CoreML runtime!) + causal
     `dt`-normalized peripheral road-band normal-flow ego speed (`ego_speed_gt` in `[0, 1]`,
     zero manual labels, zero Stage 0/1 retrain). Reuses frozen 8.7G `z_wm_v3_64x18x32.f16`!
  2. `WorldModelV32_EgoMemory_RoPE` (~2.76M deploy params):
     - Continuous-Time `z_vel` (dt-normalized latent velocity) feeding `spatial_kv`.
     - Direct `depth_cue [B, 6] = [uL, uC, uR, duL/dt, duC/dt, duR/dt]` -> `Linear(6,32)+SiLU` ->
       regularized `risk_trunk` (`LayerNorm + Dropout(0.40)` + dedicated `5e-2` AdamW weight decay).
     - Explicit `ego_speed_head [B, 2]` (`[ego_speed_norm, closing_rate_C]`) on `h_now`.
  3. Configurable Tier-2 Crash Weight (`--tier2-risk-w`, default `8.0`, supports `12.0`).
  4. Deterministic Val Subset covering 100% of positive val crash (`risk_05s == 1`) AND positive
     val button frames (`act16[:, 6:16].sum() > 0`) — eliminates 3K subsample variance!
  5. Threshold-Free Button Metrics:
     - `val_btn_prauc` (exact tie-safe Average Precision across ALL frames, replaces brittle `BtnF1 @ 0.5` in `score`!)
     - `val_btn_prauc_macro`, `val_btn_top1_active`, `val_btn_cossim_active`, plus `val_risk_tier2_p50`
       and `val_ego_speed_mae` / `val_closing_rate_mae`.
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
from tqdm import tqdm

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)
_PARENT_BUNDLE = os.path.join(os.path.dirname(V3_DIR), "gcp_v2_bundle")
if os.path.isdir(_PARENT_BUNDLE) and _PARENT_BUNDLE not in sys.path:
    sys.path.insert(0, _PARENT_BUNDLE)

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W, WM_CH, WM_H, WM_W,
    ACT_DIM, INTENT_DIM, NUM_BUTTONS, NUM_DET_CLASSES,
    OBJ_MEM_SLOTS, OBJ_MEM_DIM, NAV_HINT_DIM,
    VisionV3_ConvNeXtFemto,
    compute_continuous_rope,
)
from models_v32 import (
    DEPTH_CUE_DIM,
    WorldModelV32_EgoMemory_RoPE,
    compute_depth_cue_3band_torch,
    assemble_depth_cue_6d,
)
from gcp_v3_step2_world_model import (
    BTN_IDX_SQUARE,
    BTN_IDX_TRIANGLE,
    load_intent_bank,
    pixel_manifold_loss,
    polar_stick_loss_per_sample,
    focal_bce_smooth,
    tie_safe_auroc_np,
    bin_f1_np,
    fit_temperature_1d,
    precompute_episode_kinematics,
    build_ego_memory_slots,
    make_counterfactual_action,
)


def average_precision_np(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact threshold-free Average Precision (PR-AUC), tie-safe via mergesort."""
    y = (np.asarray(labels).reshape(-1) > 0.5).astype(np.int32)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(y.sum())
    if n_pos == 0 or len(y) == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp / ranks
    return float(prec[y_sorted == 1].sum() / n_pos)


def button_active_metrics_np(probs: np.ndarray, labels: np.ndarray) -> tuple:
    """
    On active press frames (`gt.sum(axis=-1) > 0.5`):
      - `top1_acc`: fraction where `argmax(probs)` is a pressed GT button.
      - `cossim`: mean cosine similarity between predicted probability vector and GT binary vector.
    """
    p = np.asarray(probs, dtype=np.float64)
    g = (np.asarray(labels, dtype=np.float64) > 0.5).astype(np.float64)
    act_m = g.sum(axis=-1) > 0.5
    if not np.any(act_m):
        return 0.0, 0.0
    pa = p[act_m]
    ga = g[act_m]
    top1_idx = np.argmax(pa, axis=-1)
    top1_hit = ga[np.arange(len(pa)), top1_idx] > 0.5
    top1_acc = float(top1_hit.mean())
    num = (pa * ga).sum(axis=-1)
    den = np.sqrt((pa * pa).sum(axis=-1) + 1e-8) * np.sqrt((ga * ga).sum(axis=-1) + 1e-8)
    cossim = float(np.mean(num / den))
    return top1_acc, cossim


@torch.no_grad()
def extract_zwm_student_depth_and_decoder(
    cache_dir: str,
    vision_ckpt: str,
    device: torch.device,
    batch_size: int = 96,
    meta_npz: str = "",
    z_cache_path: str = "",
    depth_cue_cache_path: str = "",
):
    """
    1. Reuses frozen `z_wm_v3_64x18x32.f16` if already present (Stage 1-B freezes z_wm -> 0s!).
    2. Extracts **student `VisionV3.depth`** upper-hood 3-band `[uL, uC, uR]` + self-supervised
       `dt`-normalized peripheral road-band normal-flow `ego_speed_gt` into `student_depth_cue_v32.npz`
       (~2 MB, ~35s on L4; cached & reused on re-runs!).
    3. Returns `(z_path, depth_cue_path, shared_decoder)`.
    """
    meta_path = meta_npz if meta_npz else os.path.join(cache_dir, "v3_meta.npz")
    meta = dict(np.load(meta_path, allow_pickle=True))
    total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
    z_path = z_cache_path if z_cache_path else os.path.join(cache_dir, "z_wm_v3_64x18x32.f16")
    dc_path = depth_cue_cache_path if depth_cue_cache_path else os.path.join(cache_dir, "student_depth_cue_v32.npz")
    expected_z_bytes = total_n * WM_CH * WM_H * WM_W * 2

    vis = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
    ck = torch.load(vision_ckpt, map_location=device, weights_only=False)
    state_dict = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    vis.load_state_dict(state_dict, strict=True)
    for p in vis.parameters():
        p.requires_grad_(False)

    need_z = not (os.path.exists(z_path) and os.path.getsize(z_path) == expected_z_bytes)
    need_dc = True
    if os.path.exists(dc_path):
        try:
            dck = np.load(dc_path)
            if int(dck["total_n"]) == total_n and dck["student_u3"].shape == (total_n, 3) and dck["ego_speed_gt"].shape == (total_n,):
                need_dc = False
        except Exception:
            need_dc = True

    if not need_z:
        print(f"[Stage2 V3.2] Reusing frozen z_wm FP16 cache: {z_path} ({total_n:,} frames)", flush=True)
    if not need_dc:
        print(f"[Stage2 V3.2] Reusing student depth+speed cache: {dc_path} ({total_n:,} frames)", flush=True)

    if need_z or need_dc:
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        z_mm = np.memmap(z_path, dtype=np.float16, mode="w+", shape=(total_n, WM_CH, WM_H, WM_W)) if need_z else None
        student_u3 = np.zeros((total_n, 3), dtype=np.float32) if need_dc else None
        raw_flow_px = np.zeros((total_n,), dtype=np.float32) if need_dc else None

        # Precompute grayscale luma weights for GPU normal-flow speed extraction on lower-peripheral road strips
        luma_w = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        prev_gray_last = None  # [1, 72, 128] float32

        desc = "Stage2 V3.2: Extracting student depth + ego-speed" + (" + z_wm" if need_z else "")
        for i in tqdm(range(0, total_n, batch_size), desc=desc):
            j = min(total_n, i + batch_size)
            x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                vo = vis(x, run_decoder=False)
            if need_z:
                z_mm[i:j] = vo["z_wm"].float().cpu().numpy().astype(np.float16)
            if need_dc:
                u3_b = compute_depth_cue_3band_torch(vo["depth"])
                student_u3[i:j] = u3_b.cpu().numpy()

                # Self-supervised road-band normal-flow speed (1/4 res 72x128 -> illumination & texture-contrast invariant!)
                g = F.interpolate((x * luma_w).sum(dim=1, keepdim=True), size=(72, 128), mode="area")[:, 0]  # [B, 72, 128]
                # Lower-left & lower-right road strips: y in [40..62] (55%..86%), x in [6..36] & [92..122] (avoids ego car!)
                g_prev = torch.cat([prev_gray_last if prev_gray_last is not None else g[0:1], g[:-1]], dim=0)
                prev_gray_last = g[-1:].detach()
                dt_im = (g - g_prev).abs()
                gx = torch.zeros_like(g)
                gy = torch.zeros_like(g)
                gx[:, :, 1:-1] = 0.5 * (g[:, :, 2:] - g[:, :, :-2])
                gy[:, 1:-1, :] = 0.5 * (g[:, 2:, :] - g[:, :-2, :])
                grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
                v_norm = (dt_im / (grad_mag + 0.06)).clamp(0.0, 4.0)  # pixels/frame normal flow
                v_l = v_norm[:, 40:62, 6:36].mean(dim=(1, 2))
                v_r = v_norm[:, 40:62, 92:122].mean(dim=(1, 2))
                # Min-biased blend (0.7*min + 0.3*max) suppresses one-sided passing cars & turns
                v_road = 0.70 * torch.minimum(v_l, v_r) + 0.30 * torch.maximum(v_l, v_r)
                raw_flow_px[i:j] = v_road.cpu().numpy()

        if need_z:
            z_mm.flush()
            print(f"[Stage2 V3.2] Extracted {total_n:,} z_wm latents -> {z_path}", flush=True)

        if need_dc:
            # Convert raw pixels/frame into dt-normalized ego_speed_gt in [0, 1] with RX yaw-pan cancellation!
            ep_id = meta["ep_id"]
            sp_id = meta["split_id"]
            ts_sec = meta["ts_sec"].astype(np.float64)
            rx_prev = np.zeros(total_n, dtype=np.float32)
            rx_prev[1:] = np.abs(meta["act16"][:-1, 2].astype(np.float32))

            ego_speed_gt = np.zeros(total_n, dtype=np.float32)
            has_speed_gt = np.zeros(total_n, dtype=np.uint8)
            for k in range(1, total_n):
                if ep_id[k] == ep_id[k - 1] and sp_id[k] == sp_id[k - 1]:
                    dt = float(ts_sec[k] - ts_sec[k - 1])
                    if 0.015 <= dt <= 0.30:
                        v_px_s = float(raw_flow_px[k]) / dt
                        # Subtract camera yaw-pan contribution (~4.5 px/s at full RX on 128px width)
                        v_eff = max(0.0, v_px_s - 4.5 * float(rx_prev[k]))
                        # Smoothly maps 0 px/s -> 0.0, ~12 px/s cruise -> ~0.60, >=30 px/s highway -> ~0.95
                        ego_speed_gt[k] = float(math.tanh(v_eff / 18.0))
                        has_speed_gt[k] = 1

            # 3-frame strictly causal EMA smoothing inside each episode to kill 1-frame compression noise
            for k in range(1, total_n):
                if has_speed_gt[k] == 1 and has_speed_gt[k - 1] == 1 and ep_id[k] == ep_id[k - 1]:
                    ego_speed_gt[k] = 0.55 * ego_speed_gt[k] + 0.45 * ego_speed_gt[k - 1]

            np.savez_compressed(
                dc_path,
                total_n=np.int64(total_n),
                student_u3=student_u3.astype(np.float32),
                ego_speed_gt=ego_speed_gt.astype(np.float32),
                has_speed_gt=has_speed_gt.astype(np.uint8),
            )
            print(
                f"[Stage2 V3.2] Extracted student depth+speed -> {dc_path} | "
                f"uC_med={float(np.median(student_u3[:, 1])):.3f} | "
                f"speed_p50={float(np.median(ego_speed_gt[has_speed_gt == 1])):.3f} "
                f"p90={float(np.percentile(ego_speed_gt[has_speed_gt == 1], 90)):.3f}",
                flush=True,
            )

    shared_decoder = vis.shared_decoder.to(device)
    for p in shared_decoder.parameters():
        p.requires_grad_(False)
    del vis
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return z_path, dc_path, shared_decoder


class V32WorldModelDataset(Dataset):
    """V3.2 Dataset adding student `depth_cue [6]` + self-supervised `ego_speed_gt`."""

    def __init__(
        self,
        cache_dir: str,
        z_path: str,
        depth_cue_path: str,
        bundle_dir: str = "",
        split: int = 0,
        meta_npz: str = "",
    ):
        meta_path = meta_npz if meta_npz else os.path.join(cache_dir, "v3_meta.npz")
        meta = dict(np.load(meta_path, allow_pickle=True))
        total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
        self.meta_path = meta_path
        self.total_n = total_n
        self.split = split

        self.frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        self.z = np.memmap(z_path, dtype=np.float16, mode="r", shape=(total_n, WM_CH, WM_H, WM_W))
        self.dep = np.memmap(os.path.join(cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.boxes = np.memmap(os.path.join(cache_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(total_n, 6, 6))
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)
        self.has_road = np.fromfile(os.path.join(cache_dir, "teacher_has_road.u8"), dtype=np.uint8)

        dc = np.load(depth_cue_path)
        assert int(dc["total_n"]) == total_n, f"student_depth_cue_v32 length mismatch: {int(dc['total_n'])} != {total_n}"
        self.student_u3 = dc["student_u3"].astype(np.float32)
        self.ego_speed_gt = dc["ego_speed_gt"].astype(np.float32)
        self.has_speed_gt = dc["has_speed_gt"].astype(np.uint8)

        self.ep_id = meta["ep_id"]
        self.split_id = meta["split_id"]
        self.domain = meta["domain_id"]
        self.act16 = meta["act16"].astype(np.float32)
        self.nav = meta["nav_hint"].astype(np.float32)
        self.has_gps = meta["has_gps"]
        self.risk05 = meta["risk_05s"]
        self.risk_soft = meta["risk_score_clean"].astype(np.float32) if "risk_score_clean" in meta else meta["risk_05s"].astype(np.float32)
        self.stuck = meta["stuck_flag"]
        self.ts = meta["ts_sec"].astype(np.float32)
        self.state13 = meta["game_state13"]
        self.qte = meta["qte_cls"]
        self.has_action = meta["has_action"]
        self.has_buttons = meta["has_buttons"]
        self.has_risk_lbl = meta["has_risk_lbl"]
        self.has_stuck_lbl = meta["has_stuck_lbl"]
        self.cam_pose = meta["cam_pose"].astype(np.float32)
        self.policy_weight = meta["policy_weight"].astype(np.float32)
        self.tri_suppress = meta["tri_suppress"]
        self.is_cam_pose_clip = meta["is_cam_pose_clip"]
        self.is_water_scene = meta["is_water_scene"]
        self.drop_frame_mask = meta["drop_frame_mask"] if "drop_frame_mask" in meta else np.zeros(total_n, dtype=np.uint8)
        self.in_boat = meta["in_boat"] if "in_boat" in meta else np.zeros(total_n, dtype=np.uint8)
        self.sidewalk_drift = meta["sidewalk_drift"] if "sidewalk_drift" in meta else np.zeros(total_n, dtype=np.uint8)
        self.shadow_div = meta["shadow_div"].astype(np.float32) if "shadow_div" in meta else np.zeros(total_n, dtype=np.float32)

        self.yaw_cum, self.cam_spin_rate, self.ep_start = precompute_episode_kinematics(
            self.ep_id, self.split_id, self.ts, self.act16
        )
        self.intent_keys, self.intent_embs, self.key_to_i = load_intent_bank(bundle_dir, cache_dir, split=split)

        cand = np.where((self.split_id == split) & (self.has_action == 1) & (self.drop_frame_mask == 0))[0]
        self.valid_idx = [
            int(i) for i in cand
            if i >= 15 and i + 6 < total_n
            and self.ep_id[i - 15] == self.ep_id[i] and self.ep_id[i + 6] == self.ep_id[i]
            and self.split_id[i - 15] == split and self.split_id[i + 6] == split
        ]
        if not self.valid_idx:
            self.valid_idx = [
                int(i) for i in cand
                if i >= 8 and i + 2 < total_n
                and self.ep_id[i - 8] == self.ep_id[i] and self.ep_id[i + 2] == self.ep_id[i]
                and self.split_id[i - 8] == split and self.split_id[i + 2] == split
            ]

    def make_awr_sampler_weights(self):
        w = np.ones((len(self.valid_idx),), dtype=np.float64)
        for k, i in enumerate(self.valid_idx):
            pw = float(self.policy_weight[i])
            d = int(self.domain[i])
            if d == 1:
                w[k] = 0.55
            elif d == 3:
                w[k] = max(1.3, min(3.2, 0.8 + 0.65 * pw))
            if self.is_cam_pose_clip[i] == 1:
                w[k] = max(w[k], 3.8)
            if self.tri_suppress[i] == 1:
                w[k] = max(w[k], 2.4)
            if self.has_risk_lbl[i] == 1 and self.risk05[i] == 1:
                w[k] = max(w[k], 2.5)
            if self.has_buttons[i] == 1 and self.act16[i, 6:16].sum() > 0.5:
                w[k] = max(w[k], 1.7)
            if pw <= 0.01 and self.is_cam_pose_clip[i] == 0:
                w[k] = min(w[k], 0.35)
        return torch.from_numpy(w)

    def compute_btn_pos_weight(self):
        idx = np.array(self.valid_idx)
        m = (self.has_buttons[idx] == 1) & (self.policy_weight[idx] > 0.05)
        if not np.any(m):
            return torch.ones((NUM_BUTTONS,), dtype=torch.float32)
        b = (self.act16[idx[m], 6:16] > 0.5).astype(np.float64)
        pos = np.maximum(b.sum(axis=0), 1.0)
        neg = np.maximum(len(b) - pos, 1.0)
        return torch.from_numpy(np.clip(np.sqrt(neg / pos), 1.0, 4.0).astype(np.float32))

    def _exogenous_intent(self, i: int, query_cls: int, rng: np.random.Generator) -> np.ndarray:
        if self.split == 0 and rng.random() < 0.50:
            return np.zeros((INTENT_DIM,), dtype=np.float32)
        if query_cls == 0 and self.state13[i, 3] == 0:
            k = "approach_car"
        elif self.state13[i, 3] == 0:
            k = "walk_explore" if query_cls != 2 else "scan_surroundings"
        elif self.nav[i] < -0.25:
            k = "turn_left"
        elif self.nav[i] > 0.25:
            k = "turn_right"
        else:
            k = "drive_straight"
        return self.intent_embs[self.key_to_i.get(k, 0)].copy()

    def _has_close_vehicle_box(self, i: int) -> bool:
        b = np.asarray(self.boxes[i], dtype=np.float32)
        for r in range(b.shape[0]):
            if b[r, 5] >= 0.35 and int(round(b[r, 4])) == 0:
                if (b[r, 2] * b[r, 3]) > 0.08:
                    return True
        return False

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, k):
        i = self.valid_idx[k]
        rng = np.random.default_rng() if self.split == 0 else np.random.default_rng(1000003 + i)
        ep_s = int(self.ep_start[i])
        max_back = min(15, i - ep_s)

        if self.split == 0:
            u = rng.random()
            if u < 0.35:
                src_idxs = list(range(max(ep_s, i - 7), i + 1))
            elif u < 0.60 and max_back >= 14:
                src_idxs = list(range(i - 14, i + 1, 2))
            else:
                n_keep = int(rng.integers(2, min(9, max_back + 2)))
                if max_back >= n_keep - 1 and n_keep > 1:
                    offsets = sorted(rng.choice(np.arange(1, max_back + 1), size=n_keep - 1, replace=False).tolist())
                    src_idxs = [i - o for o in reversed(offsets)] + [i]
                else:
                    src_idxs = list(range(max(ep_s, i - 7), i + 1))
        else:
            src_idxs = list(range(max(ep_s, i - 7), i + 1))

        pad_n = 8 - len(src_idxs)
        full_idxs = [src_idxs[0]] * pad_n + src_idxs
        vm = np.array([0.0] * pad_n + [1.0] * len(src_idxs), dtype=np.float32)
        z_seq = np.stack([self.z[j] for j in full_idxs]).astype(np.float32)

        mem_info = build_ego_memory_slots(
            i=i, ep_start_i=ep_s, ts_sec=self.ts, yaw_cum=self.yaw_cum,
            boxes_mm=self.boxes, depth_mm=self.dep, z_mm=self.z,
            cam_pose=self.cam_pose, is_train=(self.split == 0), rng=rng,
        )

        if self.split == 0 and mem_info["mask_znow_box"] is not None:
            cx, cy, bw, bh = mem_info["mask_znow_box"]
            x0 = max(0, int((cx - 0.6 * bw) * WM_W))
            x1 = min(WM_W, max(x0 + 2, int((cx + 0.6 * bw) * WM_W)))
            y0 = max(0, int((cy - 0.6 * bh) * WM_H))
            y1 = min(WM_H, max(y0 + 2, int((cy + 0.6 * bh) * WM_H)))
            z_seq[-1, :, y0:y1, x0:x1] = 0.0

        if self.split == 0:
            if rng.random() < 0.60:
                z_seq = z_seq + rng.normal(0.0, 0.06, size=z_seq.shape).astype(np.float32)
            if rng.random() < 0.35:
                scale = rng.uniform(0.94, 1.06, size=(1, WM_CH, 1, 1)).astype(np.float32)
                z_seq = z_seq * scale
            z_seq = np.clip(z_seq, -4.0, 4.0)

        a_hist = np.stack([
            self.act16[j - 1] if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j] and self.split_id[j - 1] == self.split_id[j])
            else np.zeros(ACT_DIM, dtype=np.float32)
            for j in full_idxs
        ]).astype(np.float32) * vm[:, None]

        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)
        if dt_seq[0] <= 1e-4 and pad_n < 7:
            dt_seq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in full_idxs], dtype=np.float32)

        # V3.2 Student Depth Cue [6] = [uL, uC, uR, duL/dt, duC/dt, duR/dt] strictly causal!
        j_prev = full_idxs[-2]
        has_prev_d = bool(vm[-2] > 0.5 and j_prev < i and self.ep_id[j_prev] == self.ep_id[i])
        dt_last_d = float(dt_seq[-2]) if dt_seq[-2] > 1e-4 else 0.04
        depth_cue_clean = assemble_depth_cue_6d(
            self.student_u3[i], self.student_u3[j_prev], dt_last_d, has_prev=has_prev_d
        )
        depth_cue_in = depth_cue_clean.copy()
        if self.split == 0:
            # Light Gaussian jitter + 10% depth-cue dropout on Train so risk_trunk uses BOTH depth & visual cues!
            if rng.random() < 0.10:
                depth_cue_in[:] = 0.0
            else:
                depth_cue_in[:3] = np.clip(depth_cue_in[:3] + rng.normal(0.0, 0.015, size=3), 0.0, 1.0)
                depth_cue_in[3:] = np.clip(depth_cue_in[3:] + rng.normal(0.0, 0.03, size=3), -1.0, 1.0)

        # Self-supervised ego_speed_gt + closing_rate_C target (valid on 3D non-UI scenes with valid dt_last)
        is_3d = (self.state13[i, 0] == 0 and self.state13[i, 1] == 0 and self.state13[i, 2] == 0)
        has_speed_lbl = 1.0 if (is_3d and self.has_speed_gt[i] == 1 and has_prev_d) else 0.0
        ego_speed_gt = float(self.ego_speed_gt[i])
        closing_rate_c_gt = float(depth_cue_clean[4])  # clean un-jittered center closing rate!

        if self.split == 0:
            u_a = rng.random()
            if u_a < 0.35:
                a_hist[:] = 0.0
            elif u_a < 0.55:
                a_hist = np.clip(a_hist + rng.normal(0.0, 0.06, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

        ivec = self._exogenous_intent(i, mem_info["query_cls"], rng)

        nav_raw = float(self.nav[i])
        gps_dx = 0.0 if (self.split == 0 and rng.random() < 0.65) else nav_raw
        cp_pitch = float(self.cam_pose[i, 0])
        if self.split == 0:
            cp_pitch = float(np.clip(cp_pitch + rng.normal(0.0, 0.03), -1.0, 1.0))
        spin_rate = float(self.cam_spin_rate[i])
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav_hint4 = np.array([gps_dx, cp_pitch, spin_rate, loop_alert], dtype=np.float32)

        a_target = self.act16[i].copy()
        a_next = self.act16[i + 1].copy()
        z_next = self.z[i + 1].astype(np.float32)
        z_next2 = self.z[i + 2].astype(np.float32)

        dt_next = float(np.clip(self.ts[i + 1] - self.ts[i], 0.02, 0.35))
        dt_next2 = float(np.clip(self.ts[i + 2] - self.ts[i + 1], 0.02, 0.35))
        if self.ts[i + 1] <= self.ts[i]:
            dt_next = 0.04
        if self.ts[i + 2] <= self.ts[i + 1]:
            dt_next2 = 0.04

        img_now_144 = cv2.resize(np.array(self.frames[i]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next_144 = cv2.resize(np.array(self.frames[i + 1]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next2_144 = cv2.resize(np.array(self.frames[i + 2]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        # V3.2-MH Training-Only Multi-Horizon Targets (+5f ~0.20s, +10f ~0.40s) — strictly same ep_id/split_id & zero dropped frames!
        def _horizon_target(k_step: int):
            j = i + k_step
            ok = (
                j < self.total_n
                and self.ep_id[j] == self.ep_id[i]
                and self.split_id[j] == self.split_id[i]
                and not np.any(self.drop_frame_mask[i : j + 1] == 1)
            )
            if ok:
                dt_k = float(self.ts[j] - self.ts[i])
                if dt_k <= 1e-4 or dt_k > 1.5:
                    dt_k = 0.04 * k_step
                dt_k = float(np.clip(dt_k, 0.04, 1.20))
                a_k = self.act16[i:j].mean(axis=0).astype(np.float32)
                z_k = self.z[j].astype(np.float32)
                img_k = cv2.resize(np.array(self.frames[j]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                return z_k, a_k, dt_k, img_k, 1.0
            return z_next.copy(), a_target.copy(), float(0.04 * k_step), img_next_144.copy(), 0.0

        z_next5, a_exec5, dt_next5, img_next5_144, valid_5 = _horizon_target(5)
        z_next10, a_exec10, dt_next10, img_next10_144, valid_10 = _horizon_target(10)

        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        for ti in range(5):
            fi = min(self.total_n - 1, i + 1 + ti)
            traj_gt[ti, 0] = float(np.clip(self.road_cx[fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        is_on_foot = (self.state13[i, 4] == 1)
        anti_climb = 1.0 if (is_on_foot and self.qte[i] == 0 and self._has_close_vehicle_box(i)) else 0.0

        prev4 = max(ep_s, i - 4)
        prev8 = max(ep_s, i - 8)
        entered_veh = (self.state13[i, 3] == 1 and self.state13[prev8, 3] == 0)
        cam_fixed = (self.is_cam_pose_clip[i] == 1 and abs(float(self.cam_pose[i, 0])) < 0.25 and abs(float(self.cam_pose[prev4, 0])) > 0.45)
        stage_done_gt = 1.0 if (entered_veh or cam_fixed) else 0.0

        return {
            "z_seq": torch.from_numpy(z_seq),
            "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq),
            "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_hint": torch.from_numpy(nav_hint4),
            "nav_raw": torch.tensor([nav_raw], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "dt_next2": torch.tensor([dt_next2], dtype=torch.float32),
            "depth_cue": torch.from_numpy(depth_cue_in),
            "ego_speed_gt": torch.tensor([ego_speed_gt, closing_rate_c_gt], dtype=torch.float32),
            "has_speed_lbl": torch.tensor([has_speed_lbl], dtype=torch.float32),
            "obj_mem_slots": torch.from_numpy(mem_info["obj_mem_slots"]),
            "obj_mem_mask": torch.from_numpy(mem_info["obj_mem_mask"]),
            "mem_bearing_gt": torch.from_numpy(mem_info["mem_bearing_gt"]),
            "mem_hit_gt": torch.tensor([mem_info["mem_hit_gt"]], dtype=torch.float32),
            "mem_is_oof": torch.tensor([mem_info["mem_is_oof"]], dtype=torch.float32),
            "a_target": torch.from_numpy(a_target),
            "a_next": torch.from_numpy(a_next),
            "z_next": torch.from_numpy(z_next),
            "z_next2": torch.from_numpy(z_next2),
            "z_next5": torch.from_numpy(z_next5),
            "z_next10": torch.from_numpy(z_next10),
            "a_exec5": torch.from_numpy(a_exec5),
            "a_exec10": torch.from_numpy(a_exec10),
            "dt_next5": torch.tensor([dt_next5], dtype=torch.float32),
            "dt_next10": torch.tensor([dt_next10], dtype=torch.float32),
            "valid_5": torch.tensor([valid_5], dtype=torch.float32),
            "valid_10": torch.tensor([valid_10], dtype=torch.float32),
            "img_now_144": torch.from_numpy(img_now_144).permute(2, 0, 1),
            "img_next_144": torch.from_numpy(img_next_144).permute(2, 0, 1),
            "img_next2_144": torch.from_numpy(img_next2_144).permute(2, 0, 1),
            "img_next5_144": torch.from_numpy(img_next5_144).permute(2, 0, 1),
            "img_next10_144": torch.from_numpy(img_next10_144).permute(2, 0, 1),
            "risk": torch.tensor([float(self.risk05[i])], dtype=torch.float32),
            "risk_soft": torch.tensor([float(self.risk_soft[i])], dtype=torch.float32),
            "stuck": torch.tensor([float(self.stuck[i])], dtype=torch.float32),
            "has_risk_lbl": torch.tensor([float(self.has_risk_lbl[i])], dtype=torch.float32),
            "has_stuck_lbl": torch.tensor([float(self.has_stuck_lbl[i])], dtype=torch.float32),
            "road_cx": torch.tensor([float(self.road_cx[i])], dtype=torch.float32),
            "has_road": torch.tensor([float(self.has_road[i])], dtype=torch.float32),
            "in_veh": torch.tensor([float(self.state13[i, 3])], dtype=torch.float32),
            "has_buttons": torch.tensor(float(self.has_buttons[i]), dtype=torch.float32),
            "policy_weight": torch.tensor(float(self.policy_weight[i]), dtype=torch.float32),
            "tri_suppress": torch.tensor(float(self.tri_suppress[i]), dtype=torch.float32),
            "anti_climb": torch.tensor(float(anti_climb), dtype=torch.float32),
            "is_cam_pose_clip": torch.tensor(float(self.is_cam_pose_clip[i]), dtype=torch.float32),
            "stage_done_gt": torch.tensor([stage_done_gt], dtype=torch.float32),
            "traj_gt": torch.from_numpy(traj_gt),
        }


def build_deterministic_val_indices(ds_va: V32WorldModelDataset, val_max_samples: int = 3500) -> list:
    """
    V3.2 Deterministic Val Subset (#256, #258):
      - ALWAYS includes 100% of positive val hard-crash frames (`has_risk_lbl == 1 & risk_05s == 1`)
      - ALWAYS includes 100% of positive val button frames (`has_buttons == 1 & pw > 0.05 & btn_sum > 0`)
      - Fills remaining budget up to `val_max_samples` with uniform `np.linspace` over remaining val frames.
    Eliminates subsample variance in `AUC_hard` and `Btn PR-AUC`!
    """
    n_tot = len(ds_va)
    if n_tot <= val_max_samples:
        return list(range(n_tot))

    must_have = []
    other = []
    for k, gi in enumerate(ds_va.valid_idx):
        is_crash = (ds_va.has_risk_lbl[gi] == 1 and ds_va.risk05[gi] == 1)
        is_btn_pos = (ds_va.has_buttons[gi] == 1 and ds_va.policy_weight[gi] > 0.05 and ds_va.act16[gi, 6:16].sum() > 0.5)
        if is_crash or is_btn_pos:
            must_have.append(k)
        else:
            other.append(k)

    rem = max(0, val_max_samples - len(must_have))
    if rem > 0 and other:
        picks = [other[p] for p in np.linspace(0, len(other) - 1, min(rem, len(other)), dtype=int).tolist()]
        sel = sorted(set(must_have + picks))
    else:
        sel = sorted(set(must_have))
    return sel


def compute_v32_wm_loss(
    model: WorldModelV32_EgoMemory_RoPE,
    shared_decoder,
    batch: dict,
    btn_pw: torch.Tensor,
    amp_dtype: torch.dtype,
    device_type: str,
    tier2_risk_w: float = 8.0,
    run_rollout_and_cf: bool = True,
    return_preds: bool = False,
):
    B = batch["z_seq"].shape[0]
    rope_cos, rope_sin = compute_continuous_rope(batch["dt_seq"], head_dim=64)

    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        out = model(
            batch["z_seq"], batch["a_hist"], batch["dt_seq"], rope_cos, rope_sin, batch["vm"],
            batch["ivec"], batch["nav_hint"], batch["dt_next"],
            batch["obj_mem_slots"], batch["obj_mem_mask"],
            depth_cue=batch["depth_cue"],
            a_exec=batch["a_target"],
            return_h_now=True,
        )
        pred_rgb_1 = shared_decoder(out["z_next_pred"])

        # V3.2-MH Training-Only Multi-Horizon (+5f & +10f) via shared `predict_future_z` (0.00 ms runtime ANE!)
        z_now = batch["z_seq"][:, -1]
        z_pred_5 = model.predict_future_z(out["h_now"], z_now, batch["nav_hint"], batch["a_exec5"], batch["dt_next5"])
        z_pred_10 = model.predict_future_z(out["h_now"], z_now, batch["nav_hint"], batch["a_exec10"], batch["dt_next10"])
        # Decode half batch during training (keeps epoch time <= 500s on L4) and full batch during Val!
        b_mh_dec = max(1, B // 2) if model.training else B
        pred_rgb_5 = shared_decoder(z_pred_5[:b_mh_dec])
        pred_rgb_10 = shared_decoder(z_pred_10[:b_mh_dec])

        if run_rollout_and_cf:
            z_seq_2 = torch.cat([batch["z_seq"][:, 1:], out["z_next_pred"].unsqueeze(1)], dim=1)
            a_hist_2 = torch.cat([batch["a_hist"][:, 1:], batch["a_target"].unsqueeze(1)], dim=1)
            dt_seq_2 = torch.cat([(batch["dt_seq"][:, 1:] + batch["dt_next"]).clamp(max=2.0), torch.zeros_like(batch["dt_next"])], dim=1)
            vm_2 = torch.cat([batch["vm"][:, 1:], torch.ones_like(batch["dt_next"])], dim=1)
            rc2, rs2 = compute_continuous_rope(dt_seq_2, head_dim=64)
            out2 = model(
                z_seq_2, a_hist_2, dt_seq_2, rc2, rs2, vm_2,
                batch["ivec"], batch["nav_hint"], batch["dt_next2"],
                batch["obj_mem_slots"], batch["obj_mem_mask"],
                depth_cue=batch["depth_cue"],
                a_exec=batch["a_next"],
            )
            b_half = max(1, B // 2)
            pred_rgb_2 = shared_decoder(out2["z_next_pred"][:b_half])

            a_cf = make_counterfactual_action(batch["a_target"])
            out_cf = model(
                batch["z_seq"], batch["a_hist"], batch["dt_seq"], rope_cos, rope_sin, batch["vm"],
                batch["ivec"], batch["nav_hint"], batch["dt_next"],
                batch["obj_mem_slots"], batch["obj_mem_mask"],
                depth_cue=batch["depth_cue"],
                a_exec=a_cf,
            )
        else:
            out2, pred_rgb_2, out_cf = None, None, None

    # =========================================================================
    # ALL LOSSES COMPUTED IN FP32 OUTSIDE AUTOCAST!
    # =========================================================================
    a_gt = batch["a_target"].float()
    pw = batch["policy_weight"].float().clamp(0.0, 5.0)
    pw_sum = pw.sum().clamp_min(1.0)
    risk_gt = batch["risk"].float()
    rm_lbl = batch["has_risk_lbl"].float()
    sm_lbl = batch["has_stuck_lbl"].float()

    # 1. Offline RL / DAgger-AWR Policy Head (NEVER overwrites human R2/L2!)
    target_cont = a_gt[:, :6]
    act_c = out["act_cont"].float()
    l_stick_l = polar_stick_loss_per_sample(act_c[:, 0:2], target_cont[:, 0:2])
    l_stick_r = polar_stick_loss_per_sample(act_c[:, 2:4], target_cont[:, 2:4])
    l_trig = F.smooth_l1_loss(act_c[:, 4:6], target_cont[:, 4:6], reduction="none").mean(dim=-1)
    cp_ry_boost = batch["is_cam_pose_clip"].float() * (pw > 0.1).float()
    l_ry_extra = F.smooth_l1_loss(act_c[:, 3], target_cont[:, 3], beta=0.08, reduction="none") * cp_ry_boost
    l_act_per = 0.45 * l_stick_l + 0.25 * l_stick_r + 0.30 * l_trig + 0.60 * l_ry_extra
    l_act = (l_act_per * pw).sum() / pw_sum

    act_lv = out["act_logvar"].float()
    sq_err = (act_c.detach() - target_cont).pow(2)
    l_conf = (0.5 * (torch.exp(-act_lv) * sq_err + act_lv).mean(dim=-1) * pw).sum() / pw_sum

    bm = batch["has_buttons"].float() * pw
    bce_btn = focal_bce_smooth(out["act_btn_logits"].float(), a_gt[:, 6:16], pos_weight=btn_pw, gamma=1.5, eps=0.04)
    l_btn = (bce_btn.mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)

    tri_sup = batch["tri_suppress"].float()
    if tri_sup.sum() > 0.5:
        l_tri_sup = (
            F.binary_cross_entropy_with_logits(
                out["act_btn_logits"].float()[:, BTN_IDX_TRIANGLE],
                torch.zeros_like(tri_sup),
                reduction="none",
            ) * tri_sup
        ).sum() / tri_sup.sum().clamp_min(1.0)
    else:
        l_tri_sup = torch.tensor(0.0, device=a_gt.device)

    anti_cl = batch["anti_climb"].float()
    if anti_cl.sum() > 0.5:
        l_anti_climb = (
            F.binary_cross_entropy_with_logits(
                out["act_btn_logits"].float()[:, BTN_IDX_SQUARE],
                torch.zeros_like(anti_cl),
                reduction="none",
            ) * anti_cl
        ).sum() / anti_cl.sum().clamp_min(1.0)
    else:
        l_anti_climb = torch.tensor(0.0, device=a_gt.device)

    # 2. V3.2 Soft-BCE Risk with Configurable Tier-2 Crash Weight (`tier2_risk_w`, default 8.0x)
    risk_soft = batch["risk_soft"].float().clamp(0.0, 1.0)
    risk_bce = F.binary_cross_entropy_with_logits(out["risk_05s_logit"].float(), risk_soft, reduction="none")
    t2_extra = max(0.0, float(tier2_risk_w) - 2.5)
    risk_w = 1.0 + 1.5 * (risk_soft > 0.35).float() + t2_extra * (risk_soft > 0.80).float()
    l_risk = (risk_bce * risk_w * rm_lbl).sum() / rm_lbl.sum().clamp_min(1.0)

    # 2b. V3.2 Self-Supervised Ego Speedometer Loss (`[ego_speed_norm, closing_rate_C]`)
    sp_m = batch["has_speed_lbl"].float()  # [B, 1]
    sp_p = out["ego_speed"].float()        # [B, 2]
    sp_g = batch["ego_speed_gt"].float()   # [B, 2]
    l_sp_v = F.smooth_l1_loss(sp_p[:, 0:1], sp_g[:, 0:1], beta=0.05, reduction="none")
    l_sp_c = F.smooth_l1_loss(sp_p[:, 1:2], sp_g[:, 1:2], beta=0.08, reduction="none")
    l_ego_speed = ((l_sp_v + 0.7 * l_sp_c) * sp_m).sum() / sp_m.sum().clamp_min(1.0)

    l_stuck_raw = focal_bce_smooth(out["stuck_logit"].float(), batch["stuck"].float(), pos_weight=torch.tensor([3.0], device=a_gt.device), gamma=1.5, eps=0.04)
    l_stuck = (l_stuck_raw * sm_lbl).sum() / sm_lbl.sum().clamp_min(1.0)

    traj_m = (batch["in_veh"] * batch["has_road"]).float()
    l_traj = (F.smooth_l1_loss(out["traj5"].float(), batch["traj_gt"].float(), reduction="none").mean(dim=(1, 2)) * traj_m.squeeze(-1)).sum() / traj_m.sum().clamp_min(1.0)

    straight_mask = (
        batch["in_veh"].float() * batch["has_road"].float()
        * (batch["nav_raw"].abs() < 0.15).float()
        * (a_gt[:, 0:1].abs() < 0.25).float()
        * (1.0 - risk_soft * rm_lbl).clamp(0.0, 1.0) * (pw.unsqueeze(-1) > 0.1).float()
    )
    l_road = (((act_c[:, 0:1] - batch["road_cx"].float() * 0.65) ** 2) * straight_mask).sum() / straight_mask.sum().clamp_min(1.0)

    # 3. 32-Slot Ego-Centric Object Memory Retrieval + Stage Done
    mem_hit_gt = batch["mem_hit_gt"].float()
    l_mem_hit = F.binary_cross_entropy_with_logits(out["mem_hit_logit"].float(), mem_hit_gt)
    cos_b = (out["mem_target_bearing"].float() * batch["mem_bearing_gt"].float()).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    oof_w = (1.0 + 0.5 * batch["mem_is_oof"].float()) * mem_hit_gt
    l_mem_ang = ((1.0 - cos_b) * oof_w).sum() / oof_w.sum().clamp_min(1.0)
    l_stage_done = F.binary_cross_entropy_with_logits(out["stage_done_logit"].float(), batch["stage_done_gt"].float())

    # 4. Pixel-Manifold World Dynamics (+1f, +2f rollout, CF margin, AND V3.2-MH +5f / +10f!)
    z_next_p = out["z_next_pred"].float()
    z_next_g = batch["z_next"].float()
    l_dyn_lat = F.smooth_l1_loss(z_next_p, z_next_g, beta=0.1)
    l_dyn_px = pixel_manifold_loss(pred_rgb_1.float(), batch["img_next_144"].float(), mse_w=25.0, l1_w=4.0, grad_w=2.0)

    # Multi-horizon +5f & +10f masked latent + lightweight decoded pixel loss (strictly masked by valid_5 / valid_10!)
    v5 = batch["valid_5"].float().squeeze(-1)   # [B]
    v10 = batch["valid_10"].float().squeeze(-1) # [B]
    l_lat_5 = (F.smooth_l1_loss(z_pred_5.float(), batch["z_next5"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * v5).sum() / v5.sum().clamp_min(1.0)
    l_lat_10 = (F.smooth_l1_loss(z_pred_10.float(), batch["z_next10"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * v10).sum() / v10.sum().clamp_min(1.0)

    v5_d = v5[:b_mh_dec]
    v10_d = v10[:b_mh_dec]
    p5_f, g5_f = pred_rgb_5.float(), batch["img_next5_144"][:b_mh_dec].float()
    p10_f, g10_f = pred_rgb_10.float(), batch["img_next10_144"][:b_mh_dec].float()
    px5_per = 20.0 * ((p5_f - g5_f) ** 2).mean(dim=(1, 2, 3)) + 3.0 * (p5_f - g5_f).abs().mean(dim=(1, 2, 3))
    px10_per = 20.0 * ((p10_f - g10_f) ** 2).mean(dim=(1, 2, 3)) + 3.0 * (p10_f - g10_f).abs().mean(dim=(1, 2, 3))
    l_px_5 = (px5_per * v5_d).sum() / v5_d.sum().clamp_min(1.0)
    l_px_10 = (px10_per * v10_d).sum() / v10_d.sum().clamp_min(1.0)
    l_mh_5 = l_lat_5 + 0.8 * l_px_5
    l_mh_10 = l_lat_10 + 0.8 * l_px_10

    if run_rollout_and_cf and out2 is not None and out_cf is not None:
        z_next2_p = out2["z_next_pred"].float()
        z_next2_g = batch["z_next2"].float()
        l_roll2_lat = F.smooth_l1_loss(z_next2_p, z_next2_g, beta=0.1)
        b_half = pred_rgb_2.shape[0]
        l_roll2_px = pixel_manifold_loss(pred_rgb_2.float(), batch["img_next2_144"][:b_half].float(), mse_w=15.0, l1_w=2.5, grad_w=1.0)

        z_cf_p = out_cf["z_next_pred"].float()
        err_gt = (z_next_p - z_next_g).abs().mean(dim=(1, 2, 3))
        err_cf = (z_cf_p - z_next_g).abs().mean(dim=(1, 2, 3))
        l_cf_margin = F.relu(err_gt + 0.03 - err_cf).mean()
        scene_moved = ((z_next_g - batch["z_seq"][:, -1].float()).abs().mean(dim=(1, 2, 3)) > 0.015).float()
        cf_delta = (z_next_p - z_cf_p).abs().mean(dim=(1, 2, 3))
        l_cf_sep = (F.relu(0.025 - cf_delta) * scene_moved).sum() / scene_moved.sum().clamp_min(1.0)
        cf_win = float((err_gt < err_cf).float().mean().item())
        cf_delta_mean = float(cf_delta.mean().item())
    else:
        l_roll2_lat = torch.tensor(0.0, device=a_gt.device)
        l_roll2_px = torch.tensor(0.0, device=a_gt.device)
        l_cf_margin = torch.tensor(0.0, device=a_gt.device)
        l_cf_sep = torch.tensor(0.0, device=a_gt.device)
        cf_win = 0.0
        cf_delta_mean = 0.0

    loss = (
        2.5 * l_act
        + 0.18 * l_conf
        + 0.9 * l_btn
        + 4.0 * l_tri_sup
        + 3.0 * l_anti_climb
        + 1.3 * l_risk
        + 0.65 * l_ego_speed
        + 0.45 * l_stuck
        + 0.7 * l_traj
        + 0.75 * l_road
        + 1.2 * l_mem_ang
        + 0.8 * l_mem_hit
        + 0.25 * l_stage_done
        + 1.5 * l_dyn_lat
        + 1.2 * l_dyn_px
        + 0.8 * l_roll2_lat
        + 0.6 * l_roll2_px
        + 0.55 * l_mh_5
        + 0.40 * l_mh_10
        + 2.0 * l_cf_margin
        + 0.35 * l_cf_sep
    )

    with torch.no_grad():
        pred_c = pred_rgb_1.float().clamp(0.0, 1.0)
        gt_144 = batch["img_next_144"].float()
        now_144 = batch["img_now_144"].float()
        psnr_pred = float((-10.0 * torch.log10(((pred_c - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())
        psnr_copy = float((-10.0 * torch.log10(((now_144 - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())

    logs = {
        "loss": float(loss.item()),
        "act": float(l_act.item()),
        "btn": float(l_btn.item()),
        "tri_sup": float(l_tri_sup.item()),
        "anti_climb": float(l_anti_climb.item()),
        "risk": float(l_risk.item()),
        "ego_speed": float(l_ego_speed.item()),
        "mem_ang": float(l_mem_ang.item()),
        "mem_hit": float(l_mem_hit.item()),
        "dyn_lat": float(l_dyn_lat.item()),
        "dyn_px": float(l_dyn_px.item()),
        "mh_5": float(l_mh_5.item()),
        "mh_10": float(l_mh_10.item()),
        "roll2": float((l_roll2_lat + l_roll2_px).item()),
        "cf_margin": float(l_cf_margin.item()),
        "cf_win": cf_win,
        "cf_delta": cf_delta_mean,
        "psnr_pred": psnr_pred,
        "psnr_copy": psnr_copy,
    }
    if return_preds:
        return loss, logs, out, pred_rgb_1, pred_rgb_5, pred_rgb_10
    return loss, logs


@torch.no_grad()
def render_stage2_v32_preview(model, shared_decoder, val_ds: V32WorldModelDataset, device, out_dir: str, tag: str, gcs_dir: str = ""):
    model.eval()
    shared_decoder.eval()
    if len(val_ds) == 0:
        return ""
    picks = np.linspace(0, len(val_ds) - 1, min(6, len(val_ds)), dtype=int).tolist()
    rows = []
    for k in picks:
        item = val_ds[k]
        z_seq = item["z_seq"].unsqueeze(0).to(device)
        a_hist = item["a_hist"].unsqueeze(0).to(device)
        dt_seq = item["dt_seq"].unsqueeze(0).to(device)
        vm = item["vm"].unsqueeze(0).to(device)
        ivec = item["ivec"].unsqueeze(0).to(device)
        nav4 = item["nav_hint"].unsqueeze(0).to(device)
        dt_n = item["dt_next"].unsqueeze(0).to(device)
        dc = item["depth_cue"].unsqueeze(0).to(device)
        ms = item["obj_mem_slots"].unsqueeze(0).to(device)
        mm = item["obj_mem_mask"].unsqueeze(0).to(device)
        a_gt = item["a_target"].unsqueeze(0).to(device)
        a_cf = make_counterfactual_action(a_gt)
        rc, rs = compute_continuous_rope(dt_seq, 64)

        o_gt = model(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, depth_cue=dc, a_exec=a_gt)
        o_cf = model(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, depth_cue=dc, a_exec=a_cf)
        rec_gt = shared_decoder(o_gt["z_next_pred"])[0].float().clamp(0, 1)
        rec_cf = shared_decoder(o_cf["z_next_pred"])[0].float().clamp(0, 1)

        now_t = item["img_now_144"].to(device)
        nxt_t = item["img_next_144"].to(device)
        psnr_gt = float(-10.0 * math.log10(max(1e-8, float(((rec_gt - nxt_t) ** 2).mean().item()))))
        psnr_cp = float(-10.0 * math.log10(max(1e-8, float(((now_t - nxt_t) ** 2).mean().item()))))
        cf_diff_t = (rec_gt - rec_cf).abs().mean(dim=0)
        cf_delta = float(cf_diff_t.mean().item())

        p_now = np.ascontiguousarray((now_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        p_nxt = np.ascontiguousarray((nxt_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        p_rec = np.ascontiguousarray((rec_gt.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        p_cf = np.ascontiguousarray((rec_cf.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        diff_u8 = np.clip(cf_diff_t.cpu().numpy() * 8.0 * 255.0, 0, 255).astype(np.uint8)
        p_dif = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))

        r_p = float(o_gt["risk_prob_cal"][0, 0].item())
        r_g = float(item["risk_soft"][0].item())
        sp_p = float(o_gt["ego_speed"][0, 0].item())
        sp_g = float(item["ego_speed_gt"][0].item())
        u_c = float(item["depth_cue"][1].item())

        cv2.putText(p_now, f"I_t | uC={u_c:.2f} Copy={psnr_cp:.1f}dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p_nxt, f"GT I_t+1 | R_gt={r_g:.2f} Sp={sp_g:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p_rec, f"Pred {psnr_gt:.2f}dB ({psnr_gt-psnr_cp:+.2f})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (100, 255, 130), 1, cv2.LINE_AA)
        cv2.putText(p_cf, f"Risk={r_p:.2f} Speed={sp_p:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 220, 100), 1, cv2.LINE_AA)
        cv2.putText(p_dif, f"|GT-CF|={cf_delta:.4f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.concatenate([p_now, p_nxt, p_rec, p_cf, p_dif], axis=1))

    grid = np.concatenate(rows, axis=0)
    preview_p = os.path.join(out_dir, f"v32_stage2_preview_{tag}.jpg")
    cv2.imwrite(preview_p, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 91])
    if gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", preview_p, f"{gcs_dir.rstrip('/')}/previews/"], check=False)
    return preview_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", "--ckpt-dir", dest="out_dir", required=True)
    ap.add_argument("--meta-npz", default="", help="Optional override metadata NPZ (default: <cache-dir>/v3_meta.npz)")
    ap.add_argument("--save-prefix", default="wm_v32", help="Checkpoint prefix (default: wm_v32 -> wm_v32_best.pt)")
    ap.add_argument("--z-cache-path", default="", help="Optional existing z_wm_v3_64x18x32.f16 cache path to reuse")
    ap.add_argument("--depth-cue-cache-path", default="", help="Optional student_depth_cue_v32.npz cache path")
    ap.add_argument("--vision-ckpt", default="")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--val-max-samples", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--extract-batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--risk-dropout", type=float, default=0.40)
    ap.add_argument("--risk-weight-decay", type=float, default=5e-2)
    ap.add_argument("--tier2-risk-w", type=float, default=8.0, help="Loss weight on Tier-2 crash frames (risk_soft > 0.80)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--use-stratified-sampler", action="store_true", help="Use V3.1/V3.2 StratifiedCurriculumBatchSampler")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vision_ckpt = args.vision_ckpt if args.vision_ckpt else os.path.join(args.out_dir, "vision_v31_best.pt")

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # Step 2A: Reuse z_wm cache + extract student VisionV3.depth [uL,uC,uR] & self-supervised ego_speed_gt
    z_path, dc_path, shared_decoder = extract_zwm_student_depth_and_decoder(
        args.cache_dir, vision_ckpt, device,
        batch_size=args.extract_batch_size,
        meta_npz=args.meta_npz,
        z_cache_path=args.z_cache_path,
        depth_cue_cache_path=args.depth_cue_cache_path,
    )

    ds_tr = V32WorldModelDataset(args.cache_dir, z_path, dc_path, bundle_dir=args.bundle_dir, split=0, meta_npz=args.meta_npz)
    ds_va = V32WorldModelDataset(args.cache_dir, z_path, dc_path, bundle_dir=args.bundle_dir, split=1, meta_npz=args.meta_npz)
    if len(ds_va) == 0:
        print("[Stage2 V3.2][WARN] Val split empty; falling back to split=0 subset for validation.", flush=True)
        ds_va = V32WorldModelDataset(args.cache_dir, z_path, dc_path, bundle_dir=args.bundle_dir, split=0, meta_npz=args.meta_npz)

    va_indices = build_deterministic_val_indices(ds_va, val_max_samples=args.val_max_samples)
    ds_va_sub = torch.utils.data.Subset(ds_va, va_indices)
    va_g = np.array([ds_va.valid_idx[k] for k in va_indices], dtype=np.int64)
    va_n_crash = int(((ds_va.has_risk_lbl[va_g] == 1) & (ds_va.risk05[va_g] == 1)).sum())
    va_n_btn = int(((ds_va.has_buttons[va_g] == 1) & (ds_va.policy_weight[va_g] > 0.05) & (ds_va.act16[va_g, 6:16].sum(axis=1) > 0.5)).sum())

    tr_weights = ds_tr.make_awr_sampler_weights()
    btn_pw = ds_tr.compute_btn_pos_weight().to(device)
    dl_va = DataLoader(
        ds_va_sub, batch_size=args.batch_size, shuffle=False,
        num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"),
    )
    # Unbiased uniform Val subset exclusively for post-hoc temperature scaling (avoids 3.4x positive prior shift!)
    va_cal_indices = np.linspace(0, len(ds_va) - 1, min(args.val_max_samples, len(ds_va)), dtype=int).tolist()
    dl_va_cal = DataLoader(
        torch.utils.data.Subset(ds_va, va_cal_indices), batch_size=args.batch_size, shuffle=False,
        num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"),
    )

    model = WorldModelV32_EgoMemory_RoPE(dropout=0.30, risk_dropout=args.risk_dropout).to(device)
    # 3-Group AdamW (#273): strong WD (5e-2) on visual risk path to kill appearance memorization,
    # gentle WD (1e-3) on physical depth_cue skip path so physical depth stays razor-sharp!
    vis_risk_prefixes = ("vis_risk_bottleneck.", "risk_trunk.", "head_risk.")
    depth_skip_prefixes = ("depth_cue_enc.", "head_risk_depth_skip.")
    vis_risk_params = [p for n, p in model.named_parameters() if n.startswith(vis_risk_prefixes)]
    depth_skip_params = [p for n, p in model.named_parameters() if n.startswith(depth_skip_prefixes)]
    base_params = [p for n, p in model.named_parameters() if not n.startswith(vis_risk_prefixes) and not n.startswith(depth_skip_prefixes)]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "weight_decay": 2.5e-2},
            {"params": vis_risk_params, "weight_decay": args.risk_weight_decay},
            {"params": depth_skip_params, "weight_decay": 1e-3},
        ],
        lr=args.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[V3.2 Stage2] WorldModelV32_EgoMemory_RoPE ({n_params:.3f}M) | meta={ds_tr.meta_path} | save_prefix={args.save_prefix} "
        f"| train={len(ds_tr):,} (per_ep={min(args.samples_per_epoch, len(ds_tr)):,}) "
        f"| val={len(ds_va_sub):,} (ALL crash={va_n_crash}, ALL btn_pos={va_n_btn}) "
        f"| tier2_w={args.tier2_risk_w} risk_drop={args.risk_dropout} risk_wd={args.risk_weight_decay}",
        flush=True,
    )

    best_score = -1e9
    best_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_best.pt")
    hist_path = os.path.join(args.out_dir, f"stage2_{args.save_prefix}_history.json" if args.save_prefix != "wm_v32" else "stage2_v32_history.json")
    hist_compat_path = os.path.join(args.out_dir, "stage2_history.json")
    history = []

    strat_sampler = None
    if args.use_stratified_sampler:
        from v31_stratified_sampler import StratifiedCurriculumBatchSampler
        strat_sampler = StratifiedCurriculumBatchSampler(
            dataset=ds_tr,
            batch_size=args.batch_size,
            samples_per_epoch=min(args.samples_per_epoch, max(len(ds_tr), args.batch_size)),
            total_epochs=args.epochs,
        )
        print(f"[V3.2 Stage2] Using StratifiedCurriculumBatchSampler | buckets={strat_sampler.get_bucket_sizes()} | excluded_dropped={strat_sampler.excluded_dropped}", flush=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        n_samp = min(args.samples_per_epoch, len(ds_tr))
        if strat_sampler is not None:
            strat_sampler.set_epoch(ep)
            dl_tr = DataLoader(ds_tr, batch_sampler=strat_sampler, num_workers=args.workers, pin_memory=(device.type == "cuda"))
        else:
            samp = WeightedRandomSampler(tr_weights, num_samples=n_samp, replacement=True)
            dl_tr = DataLoader(
                ds_tr, batch_size=args.batch_size, sampler=samp,
                num_workers=args.workers, pin_memory=(device.type == "cuda"),
                drop_last=(n_samp >= args.batch_size),
            )

        model.train()
        shared_decoder.eval()
        tr_logs = []
        for batch in dl_tr:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, lg = compute_v32_wm_loss(
                model, shared_decoder, b, btn_pw, amp_dtype, device.type,
                tier2_risk_w=args.tier2_risk_w, run_rollout_and_cf=True,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_logs.append(lg)
        sched.step()

        # Deterministic Validation
        model.eval()
        shared_decoder.eval()
        va_logs = []
        r_logits, r_gts, r_softs = [], [], []
        b_logits, b_gts = [], []
        m_logits, m_gts, m_ang_errs = [], [], []
        tri_sup_probs = []
        act_maes = []
        psnr_moving_list = []
        psnr_5f_list, copy_5f_list = [], []
        psnr_10f_list, copy_10f_list = [], []
        sp_v_errs, sp_c_errs = [], []

        with torch.no_grad():
            for batch in dl_va:
                b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                _, lg, out, pred_rgb_1, pred_rgb_5, pred_rgb_10 = compute_v32_wm_loss(
                    model, shared_decoder, b, btn_pw, amp_dtype, device.type,
                    tier2_risk_w=args.tier2_risk_w, run_rollout_and_cf=True, return_preds=True,
                )
                va_logs.append(lg)

                pred_c = pred_rgb_1.float().clamp(0.0, 1.0)
                gt_144 = b["img_next_144"].float()
                now_144 = b["img_now_144"].float()
                psnr_vec = -10.0 * torch.log10(((pred_c - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))
                px_motion = (gt_144 - now_144).abs().mean(dim=(1, 2, 3))
                act_mag = b["a_target"][:, :6].float().abs().max(dim=-1).values
                mov_m = (px_motion > 0.025) | (act_mag > 0.15)
                if mov_m.any():
                    psnr_moving_list.append(psnr_vec[mov_m].cpu().numpy())

                # Multi-horizon +5f and +10f Val PSNR vs Copy-Last-Frame (strictly on valid horizons!)
                v5_m = b["valid_5"].squeeze(-1) > 0.5
                if v5_m.any():
                    p5_c = pred_rgb_5.float().clamp(0.0, 1.0)[v5_m]
                    g5 = b["img_next5_144"].float()[v5_m]
                    n5 = now_144[v5_m]
                    psnr_5f_list.append((-10.0 * torch.log10(((p5_c - g5) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).cpu().numpy())
                    copy_5f_list.append((-10.0 * torch.log10(((n5 - g5) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).cpu().numpy())
                v10_m = b["valid_10"].squeeze(-1) > 0.5
                if v10_m.any():
                    p10_c = pred_rgb_10.float().clamp(0.0, 1.0)[v10_m]
                    g10 = b["img_next10_144"].float()[v10_m]
                    n10 = now_144[v10_m]
                    psnr_10f_list.append((-10.0 * torch.log10(((p10_c - g10) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).cpu().numpy())
                    copy_10f_list.append((-10.0 * torch.log10(((n10 - g10) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).cpu().numpy())

                pm = b["policy_weight"].float() > 0.05
                if pm.any():
                    act_maes.append((out["act_cont"].float()[pm] - b["a_target"][:, :6].float()[pm]).abs().mean(dim=-1).cpu().numpy())

                sp_m = b["has_speed_lbl"].squeeze(-1) > 0.5
                if sp_m.any():
                    sp_p = out["ego_speed"].float()[sp_m]
                    sp_g = b["ego_speed_gt"].float()[sp_m]
                    sp_v_errs.append((sp_p[:, 0] - sp_g[:, 0]).abs().cpu().numpy())
                    sp_c_errs.append((sp_p[:, 1] - sp_g[:, 1]).abs().cpu().numpy())

                rm = b["has_risk_lbl"].squeeze(-1) > 0.5
                if rm.any():
                    r_logits.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                    r_gts.append(b["risk"].squeeze(-1).float()[rm].cpu().numpy())
                    r_softs.append(b["risk_soft"].squeeze(-1).float()[rm].cpu().numpy())
                bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
                if bm.any():
                    b_logits.append(out["act_btn_logits"].float()[bm].cpu().numpy())
                    b_gts.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy())
                m_logits.append(out["mem_hit_logit"].squeeze(-1).float().cpu().numpy())
                m_gts.append(b["mem_hit_gt"].squeeze(-1).float().cpu().numpy())
                pos_m = b["mem_hit_gt"].squeeze(-1) > 0.5
                if pos_m.any():
                    cos_v = (out["mem_target_bearing"].float()[pos_m] * b["mem_bearing_gt"].float()[pos_m]).sum(dim=-1).clamp(-1.0, 1.0)
                    m_ang_errs.append(torch.rad2deg(torch.acos(cos_v)).cpu().numpy())
                ts_m = b["tri_suppress"] > 0.5
                if ts_m.any():
                    tri_sup_probs.append(torch.sigmoid(out["act_btn_logits"].float()[ts_m, BTN_IDX_TRIANGLE]).cpu().numpy())

        vm = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        tm_loss = round(float(np.mean([d["loss"] for d in tr_logs])), 4) if tr_logs else 0.0
        rl = np.concatenate(r_logits) if r_logits else np.zeros((1,))
        rg = np.concatenate(r_gts) if r_gts else np.zeros((1,))
        rs = np.concatenate(r_softs) if r_softs else rg
        rp = 1.0 / (1.0 + np.exp(-np.clip(rl, -20, 20)))
        r_auc = tie_safe_auroc_np(rp, rg)
        r_auc_soft = tie_safe_auroc_np(rp, (rs >= 0.40).astype(np.float32))
        t2_mask = rg > 0.5
        val_risk_tier2_p50 = float(np.median(rp[t2_mask])) if np.any(t2_mask) else 0.0
        if r_logits:
            val_risk_bce = float(F.binary_cross_entropy_with_logits(
                torch.from_numpy(rl.astype(np.float64)),
                torch.from_numpy(np.clip(rs.astype(np.float64), 0.0, 1.0)),
            ).item())
            val_risk_mae = float(np.mean(np.abs(rp - np.clip(rs, 0.0, 1.0))))
        else:
            val_risk_bce = 0.0
            val_risk_mae = 0.0

        val_act_mae = float(np.mean(np.concatenate(act_maes))) if act_maes else 0.0
        val_z_psnr_moving = float(np.mean(np.concatenate(psnr_moving_list))) if psnr_moving_list else vm["psnr_pred"]
        val_psnr_5f = float(np.mean(np.concatenate(psnr_5f_list))) if psnr_5f_list else 0.0
        val_psnr_copy_5f = float(np.mean(np.concatenate(copy_5f_list))) if copy_5f_list else 0.0
        val_psnr_gain_5f = round(val_psnr_5f - val_psnr_copy_5f, 3)
        val_psnr_10f = float(np.mean(np.concatenate(psnr_10f_list))) if psnr_10f_list else 0.0
        val_psnr_copy_10f = float(np.mean(np.concatenate(copy_10f_list))) if copy_10f_list else 0.0
        val_psnr_gain_10f = round(val_psnr_10f - val_psnr_copy_10f, 3)
        val_ego_speed_mae = float(np.mean(np.concatenate(sp_v_errs))) if sp_v_errs else 0.0
        val_closing_rate_mae = float(np.mean(np.concatenate(sp_c_errs))) if sp_c_errs else 0.0

        # Threshold-free Button PR-AUC + Active-frame Top-1 & CosSim (#258)!
        bl = np.concatenate(b_logits, axis=0) if b_logits else np.zeros((1, NUM_BUTTONS))
        bg = np.concatenate(b_gts, axis=0) if b_gts else np.zeros((1, NUM_BUTTONS))
        bp = 1.0 / (1.0 + np.exp(-np.clip(bl, -20, 20)))
        btn_prauc = average_precision_np(bp, bg)
        per_btn_aps = [average_precision_np(bp[:, c], bg[:, c]) for c in range(NUM_BUTTONS) if (bg[:, c] > 0.5).sum() > 0]
        btn_prauc_macro = float(np.mean(per_btn_aps)) if per_btn_aps else 0.0
        btn_top1_active, btn_cossim_active = button_active_metrics_np(bp, bg)
        b_f1, _, _ = bin_f1_np(bp, bg, 0.5)

        ml = np.concatenate(m_logits) if m_logits else np.zeros((1,))
        mg = np.concatenate(m_gts) if m_gts else np.zeros((1,))
        m_auc = tie_safe_auroc_np(1.0 / (1.0 + np.exp(-np.clip(ml, -20, 20))), mg)
        mem_ang_deg = float(np.mean(np.concatenate(m_ang_errs))) if m_ang_errs else 90.0
        tri_arr = np.concatenate(tri_sup_probs) if tri_sup_probs else np.zeros((0,), dtype=np.float32)
        tri_ft = float((tri_arr > 0.5).mean()) if len(tri_arr) > 0 else 0.0
        tri_mean_p = float(tri_arr.mean()) if len(tri_arr) > 0 else 0.0
        psnr_gain = round(vm["psnr_pred"] - vm["psnr_copy"], 3)

        # V3.2-MH Composite Score: multi-horizon gains + threshold-free Btn PR-AUC + Risk AUC/BCE + Speedometer + Memory!
        score = round(
            0.25 * vm["psnr_pred"]
            + 0.15 * val_psnr_gain_5f
            + 0.15 * val_psnr_gain_10f
            + 1.5 * vm["cf_win"]
            + 0.9 * r_auc
            + 0.9 * r_auc_soft
            - 1.2 * val_risk_bce
            + 0.8 * btn_prauc
            + 0.6 * m_auc
            - 0.02 * mem_ang_deg
            - 2.2 * vm["act"]
            - 3.5 * vm["dyn_lat"]
            - 1.0 * val_ego_speed_mae
            - 1.5 * tri_ft,
            4,
        )
        row = {
            "epoch": ep,
            "sec": round(time.time() - t0, 1),
            "train_loss": tm_loss,
            "val": vm,
            "val_z_psnr": vm["psnr_pred"],
            "val_z_psnr_moving": round(val_z_psnr_moving, 3),
            "val_psnr_1f": vm["psnr_pred"],
            "val_psnr_copy_1f": vm["psnr_copy"],
            "val_psnr_gain_1f": psnr_gain,
            "val_psnr_5f": round(val_psnr_5f, 3),
            "val_psnr_copy_5f": round(val_psnr_copy_5f, 3),
            "val_psnr_gain_5f": val_psnr_gain_5f,
            "val_psnr_10f": round(val_psnr_10f, 3),
            "val_psnr_copy_10f": round(val_psnr_copy_10f, 3),
            "val_psnr_gain_10f": val_psnr_gain_10f,
            "val_psnr_pred": vm["psnr_pred"],
            "val_psnr_copy": vm["psnr_copy"],
            "val_psnr_gain": psnr_gain,
            "val_act_mae": round(val_act_mae, 4),
            "val_cf_win": vm["cf_win"],
            "val_cf_delta": vm["cf_delta"],
            "val_risk_bce": round(val_risk_bce, 4),
            "val_risk_mae": round(val_risk_mae, 4),
            "val_risk_auc": round(r_auc, 4),
            "val_risk_auc_soft": round(r_auc_soft, 4),
            "val_risk_tier2_p50": round(val_risk_tier2_p50, 4),
            "val_ego_speed_mae": round(val_ego_speed_mae, 4),
            "val_closing_rate_mae": round(val_closing_rate_mae, 4),
            "val_btn_prauc": round(btn_prauc, 4),
            "val_btn_prauc_macro": round(btn_prauc_macro, 4),
            "val_btn_top1_active": round(btn_top1_active, 4),
            "val_btn_cossim_active": round(btn_cossim_active, 4),
            "val_btn_f1": round(b_f1, 4),
            "val_mem_hit_auroc": round(m_auc, 4),
            "val_mem_ang_err_deg": round(mem_ang_deg, 2),
            "val_tri_sup_leak": round(tri_ft, 4),
            "val_tri_sup_mean_p": round(tri_mean_p, 4),
            "score": score,
        }
        history.append(row)
        print(
            f"[Stage2 V3.2-MH Ep {ep:02d}/{args.epochs}] ({row['sec']}s) tr={tm_loss:.4f} score={score:.3f} | "
            f"PSNR 1f={vm['psnr_pred']:.2f}({psnr_gain:+.2f}) 5f={val_psnr_5f:.2f}({val_psnr_gain_5f:+.2f}) 10f={val_psnr_10f:.2f}({val_psnr_gain_10f:+.2f}) Mov={val_z_psnr_moving:.2f} | "
            f"ActMAE={val_act_mae:.4f} SpMAE={val_ego_speed_mae:.4f} | CF_win={vm['cf_win']*100:.1f}% | "
            f"MemErr={mem_ang_deg:.1f}deg | "
            f"RiskBCE={val_risk_bce:.4f} AUC={r_auc:.3f}/{r_auc_soft:.3f} T2p50={val_risk_tier2_p50:.3f} | "
            f"BtnAP={btn_prauc:.3f} Top1={btn_top1_active:.3f} Cos={btn_cossim_active:.3f} TriLeak={tri_ft*100:.2f}%",
            flush=True,
        )

        if score > best_score:
            best_score = score
            torch.save(
                {
                    "arch": "WorldModelV32_EgoMemory_RoPE",
                    "variant": "v32_mh",
                    "depth_cue_dim": DEPTH_CUE_DIM,
                    "model": model.state_dict(),
                    "epoch": ep,
                    "score": score,
                    "val_metrics": row,
                },
                best_ckpt_path,
            )

        for hp in (hist_path, hist_compat_path):
            with open(hp, "w") as f:
                json.dump(history, f, indent=2)

        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            render_stage2_v32_preview(model, shared_decoder, ds_va, device, args.out_dir, f"ep{ep:02d}", args.gcs_dir)
            if args.gcs_dir:
                subprocess.run(["gsutil", "-q", "cp", hist_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)

    # =========================================================================
    # Post-hoc Validation Temperature Scaling on UNBIASED uniform `dl_va_cal`
    # (`temp_risk` on soft targets, `temp_btn`, `temp_mem` — zero prior shift!)
    # =========================================================================
    ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    r_l, r_g_soft, b_l, b_g, m_l, m_g = [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl_va_cal:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rc, rs = compute_continuous_rope(b["dt_seq"], 64)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                    b["ivec"], b["nav_hint"], b["dt_next"],
                    b["obj_mem_slots"], b["obj_mem_mask"],
                    depth_cue=b["depth_cue"], a_exec=b["a_target"],
                )
            rm = b["has_risk_lbl"].squeeze(-1) > 0.5
            if rm.any():
                r_l.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                r_g_soft.append(b["risk_soft"].squeeze(-1).float()[rm].cpu().numpy())
            bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
            if bm.any():
                b_l.append(out["act_btn_logits"].float()[bm].cpu().numpy().reshape(-1))
                b_g.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy().reshape(-1))
            m_l.append(out["mem_hit_logit"].squeeze(-1).float().cpu().numpy())
            m_g.append(b["mem_hit_gt"].squeeze(-1).float().cpu().numpy())

    tr_t, rn0, rn1 = fit_temperature_1d(np.concatenate(r_l), np.concatenate(r_g_soft), soft=True) if r_l else (1.0, 0.0, 0.0)
    tb_t, bn0, bn1 = fit_temperature_1d(np.concatenate(b_l), np.concatenate(b_g), soft=False) if b_l else (1.0, 0.0, 0.0)
    tm_t, mn0, mn1 = fit_temperature_1d(np.concatenate(m_l), np.concatenate(m_g), soft=False) if m_l else (1.0, 0.0, 0.0)

    model.temp_risk.fill_(tr_t)
    model.temp_btn.fill_(tb_t)
    model.temp_mem.fill_(tm_t)
    ck["model"] = model.state_dict()
    ck["calibration"] = {
        "temp_risk": round(tr_t, 4), "risk_nll_before_after": [round(rn0, 4), round(rn1, 4)],
        "temp_btn": round(tb_t, 4), "btn_nll_before_after": [round(bn0, 4), round(bn1, 4)],
        "temp_mem": round(tm_t, 4), "mem_nll_before_after": [round(mn0, 4), round(mn1, 4)],
    }
    torch.save(ck, best_ckpt_path)
    render_stage2_v32_preview(model, shared_decoder, ds_va, device, args.out_dir, "final", args.gcs_dir)

    print(f"[V3.2 Stage2 DONE] Calibrated & Saved {best_ckpt_path} | best_ep={ck['epoch']} | {json.dumps(ck['calibration'])}", flush=True)
    if args.gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", best_ckpt_path, f"{args.gcs_dir.rstrip('/')}/checkpoints/"], check=False)
        subprocess.run(["gsutil", "-q", "cp", hist_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)


if __name__ == "__main__":
    main()
