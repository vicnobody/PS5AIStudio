#!/usr/bin/env python3
"""
V3 Stage 2 — Pixel-Manifold World Model Training (`gcp_v3_step2_world_model.py`):
Trains `WorldModelV3_EgoMemory_RoPE` (~2.75M deploy, Pure-ANE FP16) on GCP L4 24GB:
  1. Freezes `vision_v3_best.pt` (`VisionV3_ConvNeXtFemto` + `SharedLatentDecoderV3`),
     extracts `z_wm [N, 64, 18, 32]` FP16 memmap (reused if already present).
  2. Strictly causal `a_hist` (`act16[j-1]`), strictly same `ep_id` & `split_id` across
     the entire history/future window, ZERO leakage in `intent_vec` (50% null-intent dropout).
  3. Continuous-Time RoPE (`compute_continuous_rope`): trains with mixed uniform 25Hz/15Hz
     + random drop-frame jitter (`dt in [0.04s, 0.35s]`).
  4. REAL 32-Slot Ego-Centric Object Memory (`obj_mem_slots [B, 32, 32]`, `obj_mem_mask [B, 32]`):
     built dynamically from past 5-10s of `teacher_obj_boxes_6x6` + `teacher_depth_144x256`
     + `z_wm[:, 0:16]`, rotated per step by integrated `RX` yaw (`110 deg/s`), with NMS merge
     (<12 deg & <0.15 depth), plus **50% Out-of-FOV Target Masking Curriculum** supervising
     `mem_target_bearing (sin, cos)` and `mem_hit_prob`.
  5. Pixel-Manifold World Dynamics (`z_next_pred`):
     - Latent SmoothL1 vs `z_{t+1}`
     - Frozen `SharedLatentDecoderV3(z_next_pred)` pixel loss (MSE + L1 + MSGrad vs `I_{t+1}` @ 144x256)
     - 2-Step Autoregressive Rollout Loss (`z_next_pred` + `a_{t+1}` -> `z_{t+2}` + pixel loss)
     - Action-Sensitivity Counterfactual Margin Loss (`L1(z_gt, z_{t+1}) + 0.03 < L1(z_cf, z_{t+1})`)
  6. Offline RL / DAgger-AWR Policy Head:
     - Weighted by `policy_weight` from `v3_meta.npz` (0 on menus/maps, boosted on `com_pos_1/2/4` RY & crash recovery)
     - Expanded `nav_hint [B, 4]`: `[gps_dx, cam_pitch_norm, cam_spin_rate, loop_alert]`
     - Anti-Bailout Triangle Suppression: extra 4.0x BCE forcing `triangle` -> 0 when `tri_suppress == 1`
     - Anti-Climb Truck Bed: extra 3.0x BCE discouraging `square` when `is_on_foot == 1`, close vehicle (`area > 0.08`), `qte == 0`
  7. Post-hoc Val temperature scaling (`temp_risk`, `temp_btn`, `temp_mem`).
  8. Every 2 epochs, exports live preview strip + `stage2_history.json` (and syncs to `--gcs-dir` if set).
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
    OBJ_MEM_SLOTS, OBJ_MEM_DIM, NAV_HINT_DIM, MATRYOSHKA_DESC_CH,
    VisionV3_ConvNeXtFemto, WorldModelV3_EgoMemory_RoPE,
    compute_continuous_rope,
)

# Physical camera constants matching Swift runtime & V3 Tensor Contract
HFOV_DEG = 72.0
HFOV_RAD = math.radians(HFOV_DEG)
HALF_FOV_COS = math.cos(HFOV_RAD * 0.5)   # ~0.8090 (36 deg)
YAW_RATE_RAD = math.radians(110.0)        # ~110 deg/s at full RX deflection
NMS_ANGLE_COS = math.cos(math.radians(12.0))  # 0.97815 (<12 deg NMS merge)
NMS_DEPTH_THR = 0.15

# Button indices inside act_btn_logits [0..9] (matching act16[6..15])
BTN_IDX_SQUARE = 2
BTN_IDX_TRIANGLE = 3


def resolve_intent_bank_path(bundle_dir: str, cache_dir: str) -> str:
    cands = []
    if bundle_dir:
        cands.append(os.path.join(bundle_dir, "intent_bank_clip512.npz"))
    cands.extend([
        os.path.join(cache_dir, "intent_bank_clip512.npz"),
        os.path.join(V3_DIR, "intent_bank_clip512.npz"),
        os.path.join(_PARENT_BUNDLE, "intent_bank_clip512.npz"),
        os.path.join(os.path.dirname(cache_dir), "intent_bank_clip512.npz"),
    ])
    for p in cands:
        if p and os.path.exists(p):
            return p
    return ""


def load_intent_bank(bundle_dir: str, cache_dir: str, split: int = 0):
    p = resolve_intent_bank_path(bundle_dir, cache_dir)
    if p:
        bank = np.load(p)
        keys = [str(k) for k in bank["keys"].tolist()]
        emb_key = "unseen_embs" if (split != 0 and "unseen_embs" in bank.files) else "train_embs"
        embs = bank[emb_key].astype(np.float32)
        norms = np.linalg.norm(embs, axis=-1, keepdims=True)
        embs = embs / np.maximum(norms, 1e-6)
        return keys, embs, {k: idx for idx, k in enumerate(keys)}
    # Deterministic fallback bank if running isolated synthetic test without npz
    keys = [
        "drive_straight", "turn_left", "turn_right", "brake_stop",
        "overtake_avoid", "cruise_highway", "walk_explore", "approach_car",
        "scan_surroundings", "interact_unlock", "combat_evade", "hold_position",
    ]
    rng = np.random.default_rng(12345)
    embs = rng.standard_normal((len(keys), INTENT_DIM)).astype(np.float32)
    embs /= np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-6)
    return keys, embs, {k: idx for idx, k in enumerate(keys)}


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


def pixel_manifold_loss(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, mse_w: float = 25.0, l1_w: float = 4.0, grad_w: float = 2.0) -> torch.Tensor:
    mse_per = ((pred_rgb - gt_rgb) ** 2).mean(dim=(1, 2, 3))
    sat_log = torch.log10(mse_per + 2.5e-4).mean()
    return mse_w * mse_per.mean() + l1_w * F.l1_loss(pred_rgb, gt_rgb) + grad_w * ms_grad_loss(pred_rgb, gt_rgb, 3) + 0.5 * sat_log


def polar_stick_loss_per_sample(pred_xy: torch.Tensor, gt_xy: torch.Tensor) -> torch.Tensor:
    p, g = pred_xy.float(), gt_xy.float()
    l_xy = F.smooth_l1_loss(p, g, reduction="none").mean(dim=-1)
    pm = torch.sqrt((p * p).sum(dim=-1) + 1e-6)
    gm = torch.sqrt((g * g).sum(dim=-1) + 1e-6).clamp(max=1.0)
    l_mag = F.smooth_l1_loss(pm, gm, reduction="none")
    act = (gm > 0.12).float()
    cos = (p * g).sum(dim=-1) / (pm * gm + 1e-5)
    l_ang = (1.0 - cos) * act
    return l_xy + 0.5 * l_mag + 0.35 * l_ang


def focal_bce_smooth(logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor, gamma: float = 1.5, eps: float = 0.04) -> torch.Tensor:
    t = targets * (1.0 - eps) + 0.5 * eps
    bce = F.binary_cross_entropy_with_logits(logits, t, pos_weight=pos_weight, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1.0 - p) * (1.0 - targets)
    return ((1.0 - pt).clamp(0.0, 1.0) ** gamma) * bce


def tie_safe_auroc_np(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = (labels > 0.5).astype(np.int32)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = labels[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[l_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bin_f1_np(probs: np.ndarray, labels: np.ndarray, thr: float = 0.5):
    p = (probs > thr).astype(np.uint8)
    g = (labels > 0.5).astype(np.uint8)
    tp = int(((p == 1) & (g == 1)).sum())
    fp = int(((p == 1) & (g == 0)).sum())
    fn = int(((p == 0) & (g == 1)).sum())
    pr = tp / max(1, tp + fp)
    rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-8, pr + rc)
    return float(f1), float(pr), float(rc)


def fit_temperature_1d(logits: np.ndarray, labels: np.ndarray, soft: bool = False) -> tuple:
    """Grid-search scalar temperature T in [0.35, 4.0] minimizing exact unweighted Val NLL (binary or soft targets)."""
    if len(logits) < 10:
        return 1.0, 0.0, 0.0
    lt = torch.from_numpy(logits.astype(np.float64))
    if soft:
        yt = torch.from_numpy(np.clip(labels.astype(np.float64), 0.0, 1.0))
    else:
        yt = torch.from_numpy((labels > 0.5).astype(np.float64))
    nll0 = float(F.binary_cross_entropy_with_logits(lt, yt).item())
    best_t, best_nll = 1.0, nll0
    for t in np.linspace(0.35, 4.0, 220):
        nll = float(F.binary_cross_entropy_with_logits(lt / float(t), yt).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t, nll0, best_nll


def precompute_episode_kinematics(ep_id: np.ndarray, split_id: np.ndarray, ts_sec: np.ndarray, act16: np.ndarray):
    """
    Strictly causal per-episode kinematics:
      - `yaw_cum[k]`: cumulative camera yaw (radians) integrated from strictly past `act16[k-1, 2]` (RX * 110 deg/s).
      - `cam_spin_rate[k]`: rolling 3.0s causal RX integral normalized to [-1, 1].
      - `ep_start[k]`: first index in the same (ep_id, split_id) run.
    """
    n = len(ep_id)
    yaw_cum = np.zeros((n,), dtype=np.float64)
    rx_int_cum = np.zeros((n,), dtype=np.float64)
    cam_spin_rate = np.zeros((n,), dtype=np.float32)
    ep_start = np.zeros((n,), dtype=np.int32)

    cur_start = 0
    for i in range(n):
        if i == 0 or ep_id[i] != ep_id[i - 1] or split_id[i] != split_id[i - 1]:
            cur_start = i
            yaw_cum[i] = 0.0
            rx_int_cum[i] = 0.0
        else:
            dt = float(np.clip(ts_sec[i] - ts_sec[i - 1], 0.0, 0.5))
            if dt <= 1e-6:
                dt = 0.04  # fallback 25Hz if duplicate timestamp
            rx_prev = float(act16[i - 1, 2])  # strictly causal a[t-1]
            yaw_cum[i] = yaw_cum[i - 1] + rx_prev * dt * YAW_RATE_RAD
            rx_int_cum[i] = rx_int_cum[i - 1] + rx_prev * dt
        ep_start[i] = cur_start

    # Fast two-pointer rolling 3.0s causal RX integral per episode
    j = 0
    for i in range(n):
        s = int(ep_start[i])
        if j < s:
            j = s
        t_cut = float(ts_sec[i]) - 3.0
        while j < i and float(ts_sec[j]) < t_cut:
            j += 1
        rx_3s = rx_int_cum[i] - rx_int_cum[j]
        cam_spin_rate[i] = float(np.clip(rx_3s / 2.0, -1.0, 1.0))

    return yaw_cum, cam_spin_rate, ep_start


def build_ego_memory_slots(
    i: int,
    ep_start_i: int,
    ts_sec: np.ndarray,
    yaw_cum: np.ndarray,
    boxes_mm,
    depth_mm,
    z_mm,
    cam_pose: np.ndarray,
    is_train: bool = True,
    force_oof_curriculum: bool = False,
    rng: np.random.Generator = None,
):
    """
    REAL 32-Slot Ego-Centric Object Memory builder (shared between Stage 2 training & Stage 3 eval!).
    Exact 32-dim slot layout per `V3_WorldModel_Architecture_and_Tensor_Contract.md`:
      [0:6]   class_1hot (6 det classes)
      [6:10]  [sin_az, cos_az, depth_norm, area_norm]
      [10:12] [clamp(age_sec/10.0, 0, 1), det_conf]
      [12:16] [rel_vx, rel_vy, cam_pitch_at_seen, s2_target_class_match]
      [16:32] z_obj_desc (z_wm[j, 0:16, gy, gx])

    Scans past 5-10s (strictly within same ep_id & split_id via `ep_start_i`), rotates every
    historical detection by integrated `RX` yaw (`110 deg/s`), performs NMS merge (<12 deg & <0.15 depth),
    and applies the **50% Out-of-FOV Target Masking Curriculum** to supervise `mem_target_bearing` & `mem_hit_prob`.
    """
    if rng is None:
        rng = np.random.default_rng()

    t_now = float(ts_sec[i])
    yaw_now = float(yaw_cum[i])
    horizon_sec = 10.0

    # Gather keyframes spanning [t_now - 10s, t_now] spaced by >= 0.35s (max 24 keyframes for fast DataLoader)
    kf_rev = [i]
    last_t = t_now
    idx = i - 1
    # Adaptive stride back through episode so 10s takes <= 24 keyframes
    while idx >= ep_start_i and len(kf_rev) < 24:
        tj = float(ts_sec[idx])
        if t_now - tj > horizon_sec:
            break
        if last_t - tj >= 0.35:
            kf_rev.append(idx)
            last_t = tj
        idx -= 1
    keyframes = list(reversed(kf_rev))  # chronological oldest -> newest

    # Active slot records: list of dicts
    active = []
    for j in keyframes:
        age_sec = max(0.0, t_now - float(ts_sec[j]))
        dpsi = yaw_now - float(yaw_cum[j])  # positive dpsi => camera turned RIGHT => object moved LEFT (az' = az - dpsi)
        b_j = np.asarray(boxes_mm[j], dtype=np.float32)  # [6, 6]
        # Only read depth/z_wm for frames that actually have detections!
        valid_rows = [r for r in range(b_j.shape[0]) if b_j[r, 5] >= 0.35 and not (b_j[r, 0] < 0.24 and b_j[r, 1] > 0.72)]
        if not valid_rows:
            continue
        dep_j = depth_mm[j]
        z_j = z_mm[j]
        cp_j = float(cam_pose[j, 0])

        for r in valid_rows[:3]:  # Top-3 detections per keyframe per Tensor Contract
            cx, cy, bw, bh, cls_f, conf = float(b_j[r, 0]), float(b_j[r, 1]), float(b_j[r, 2]), float(b_j[r, 3]), float(b_j[r, 4]), float(b_j[r, 5])
            cls_id = int(np.clip(round(cls_f), 0, NUM_DET_CLASSES - 1))
            az_j = (cx - 0.5) * HFOV_RAD
            az_now = az_j - dpsi
            sin_az = math.sin(az_now)
            cos_az = math.cos(az_now)
            dy = int(np.clip(cy * (SEM_H - 1), 0, SEM_H - 1))
            dx = int(np.clip(cx * (SEM_W - 1), 0, SEM_W - 1))
            d_norm = float(np.clip(dep_j[dy, dx], 0.0, 1.0))
            area_norm = float(np.clip(bw * bh, 0.0, 1.0))
            gy = int(np.clip(cy * (WM_H - 1), 0, WM_H - 1))
            gx = int(np.clip(cx * (WM_W - 1), 0, WM_W - 1))
            desc16 = np.asarray(z_j[:MATRYOSHKA_DESC_CH, gy, gx], dtype=np.float32)

            # NMS Merge (<12 deg angular diff & <0.15 depth diff, same class)
            merged = False
            for sl in active:
                if sl["cls"] == cls_id:
                    cos_diff = sin_az * sl["sin_az"] + cos_az * sl["cos_az"]
                    if cos_diff >= NMS_ANGLE_COS and abs(d_norm - sl["depth"]) < NMS_DEPTH_THR:
                        dt_upd = max(0.1, sl["age"] - age_sec)
                        d_az = math.atan2(sin_az * sl["cos_az"] - cos_az * sl["sin_az"], max(-1.0, min(1.0, cos_diff)))
                        sl["rel_vx"] = float(np.clip(d_az / dt_upd, -1.0, 1.0))
                        sl["rel_vy"] = float(np.clip((d_norm - sl["depth"]) / dt_upd, -1.0, 1.0))
                        sl["sin_az"] = sin_az
                        sl["cos_az"] = cos_az
                        sl["depth"] = d_norm
                        sl["area"] = area_norm
                        sl["age"] = age_sec
                        sl["conf"] = conf
                        sl["pitch"] = cp_j
                        sl["desc16"] = desc16
                        sl["last_box"] = (cx, cy, bw, bh)
                        sl["first_age"] = max(sl["first_age"], age_sec)
                        merged = True
                        break
            if not merged:
                active.append({
                    "cls": cls_id, "sin_az": sin_az, "cos_az": cos_az,
                    "depth": d_norm, "area": area_norm, "age": age_sec, "first_age": age_sec,
                    "conf": conf, "rel_vx": 0.0, "rel_vy": 0.0, "pitch": cp_j,
                    "desc16": desc16, "last_box": (cx, cy, bw, bh),
                })
                if len(active) > OBJ_MEM_SLOTS:
                    active.pop(0)  # FIFO eviction

    # Target selection + 50% Out-of-FOV target masking curriculum
    mem_slots = np.zeros((OBJ_MEM_SLOTS, OBJ_MEM_DIM), dtype=np.float32)
    mem_mask = np.zeros((OBJ_MEM_SLOTS,), dtype=np.float32)
    mem_bearing_gt = np.array([0.0, 1.0], dtype=np.float32)
    mem_hit_gt = 0.0
    mem_is_oof = 0.0
    query_cls = -1
    mask_znow_box = None  # (cx, cy, w, h) to mask in z_seq[-1] during curriculum if target is still in-FOV

    if len(active) > 0:
        # Decide negative sample (~25% during train, or ~15% if no OOF curriculum forced)
        do_negative = (is_train and not force_oof_curriculum and rng.random() < 0.25)
        if do_negative:
            present_classes = {sl["cls"] for sl in active}
            absent_classes = [c for c in range(3) if c not in present_classes]
            if absent_classes:
                query_cls = int(absent_classes[int(rng.integers(0, len(absent_classes)))])
            else:
                query_cls = 3  # absent class
            mem_hit_gt = 0.0
        else:
            # Identify 2-8s historical candidates (prioritizing rotated out-of-FOV: cos_az < HALF_FOV_COS)
            do_oof_curr = force_oof_curriculum or (is_train and rng.random() < 0.50)
            oof_2_8 = [sl for sl in active if (2.0 <= sl["age"] <= 8.0 and sl["cos_az"] < HALF_FOV_COS)]
            oof_any = [sl for sl in active if (sl["age"] >= 0.8 and sl["cos_az"] < HALF_FOV_COS)]
            old_2_8 = [sl for sl in active if (2.0 <= sl["age"] <= 8.0)]
            old_any = [sl for sl in active if sl["age"] >= 1.0]

            target_sl = None
            if do_oof_curr:
                if oof_2_8:
                    target_sl = max(oof_2_8, key=lambda s: s["conf"] * (1.0 - 0.35 * min(1.0, s["age"] / 10.0)))
                    mem_is_oof = 1.0
                elif oof_any:
                    target_sl = max(oof_any, key=lambda s: s["conf"] * (1.0 - 0.35 * min(1.0, s["age"] / 10.0)))
                    mem_is_oof = 1.0
                elif old_2_8:
                    target_sl = max(old_2_8, key=lambda s: s["conf"] * (1.0 - 0.35 * min(1.0, s["age"] / 10.0)))
                    mem_is_oof = 1.0 if target_sl["cos_az"] < HALF_FOV_COS else 0.0
                    if is_train and target_sl["cos_az"] >= HALF_FOV_COS:
                        mask_znow_box = target_sl["last_box"]
                elif old_any:
                    target_sl = max(old_any, key=lambda s: s["conf"] * (1.0 - 0.35 * min(1.0, s["age"] / 10.0)))
                    mem_is_oof = 1.0 if target_sl["cos_az"] < HALF_FOV_COS else 0.0
                    if is_train and target_sl["cos_az"] >= HALF_FOV_COS:
                        mask_znow_box = target_sl["last_box"]

            if target_sl is None:
                # Standard positive: highest-scoring object in memory
                target_sl = max(active, key=lambda s: s["conf"] * (1.0 - 0.35 * min(1.0, s["age"] / 10.0)))
                mem_is_oof = 1.0 if target_sl["cos_az"] < HALF_FOV_COS else 0.0

            query_cls = target_sl["cls"]
            # During out-of-FOV curriculum, ensure target_sl is the top-scoring slot of `query_cls`
            # (mask out fresher <1.5s in-FOV sightings of same class so the query is unambiguous!)
            if do_oof_curr and target_sl["age"] >= 1.5:
                active = [
                    sl for sl in active
                    if (sl is target_sl) or (sl["cls"] != query_cls) or (sl["age"] >= 1.5 and sl["cos_az"] < HALF_FOV_COS)
                ]
            # Re-verify canonical top-scoring matching slot so GT is 100% deterministic from slots!
            matching = [sl for sl in active if sl["cls"] == query_cls]
            if matching:
                best_m = max(matching, key=lambda s: s["conf"] * (1.0 - 0.35 * min(1.0, s["age"] / 10.0)))
                mem_bearing_gt = np.array([best_m["sin_az"], best_m["cos_az"]], dtype=np.float32)
                norm_b = float(np.linalg.norm(mem_bearing_gt))
                if norm_b > 1e-6:
                    mem_bearing_gt /= norm_b
                mem_hit_gt = 1.0
                mem_is_oof = 1.0 if best_m["cos_az"] < HALF_FOV_COS else 0.0
            else:
                mem_hit_gt = 0.0

    # Pack into [32, 32] tensor & [32] mask
    for k, sl in enumerate(active[:OBJ_MEM_SLOTS]):
        mem_mask[k] = 1.0
        mem_slots[k, sl["cls"]] = 1.0
        mem_slots[k, 6] = sl["sin_az"]
        mem_slots[k, 7] = sl["cos_az"]
        mem_slots[k, 8] = sl["depth"]
        mem_slots[k, 9] = sl["area"]
        mem_slots[k, 10] = float(np.clip(sl["age"] / 10.0, 0.0, 1.0))
        mem_slots[k, 11] = sl["conf"]
        mem_slots[k, 12] = sl["rel_vx"]
        mem_slots[k, 13] = sl["rel_vy"]
        mem_slots[k, 14] = sl["pitch"]
        mem_slots[k, 15] = 1.0 if (sl["cls"] == query_cls) else 0.0
        mem_slots[k, 16:32] = sl["desc16"]

    return {
        "obj_mem_slots": mem_slots,
        "obj_mem_mask": mem_mask,
        "mem_bearing_gt": mem_bearing_gt,
        "mem_hit_gt": mem_hit_gt,
        "mem_is_oof": mem_is_oof,
        "query_cls": query_cls,
        "mask_znow_box": mask_znow_box,
        "num_valid_slots": min(len(active), OBJ_MEM_SLOTS),
    }


@torch.no_grad()
def extract_zwm_and_decoder(
    cache_dir: str,
    vision_ckpt: str,
    device: torch.device,
    batch_size: int = 96,
    meta_npz: str = "",
    z_cache_path: str = "",
):
    meta_path = meta_npz if meta_npz else os.path.join(cache_dir, "v3_meta.npz")
    meta = dict(np.load(meta_path, allow_pickle=True))
    total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
    z_path = z_cache_path if z_cache_path else os.path.join(cache_dir, "z_wm_v3_64x18x32.f16")
    expected_bytes = total_n * WM_CH * WM_H * WM_W * 2

    vis = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
    ck = torch.load(vision_ckpt, map_location=device, weights_only=False)
    state_dict = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    vis.load_state_dict(state_dict, strict=True)
    for p in vis.parameters():
        p.requires_grad_(False)

    if os.path.exists(z_path) and os.path.getsize(z_path) == expected_bytes:
        print(f"[Stage2] Reusing existing V3 z_wm FP16 cache: {z_path} ({total_n:,} frames; Stage 1-B freezes z_wm encoder)", flush=True)
    else:
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        z_mm = np.memmap(z_path, dtype=np.float16, mode="w+", shape=(total_n, WM_CH, WM_H, WM_W))
        for i in tqdm(range(0, total_n, batch_size), desc="Stage2: Extracting z_wm [N,64,18,32] FP16"):
            j = min(total_n, i + batch_size)
            x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                zwm = vis(x, run_decoder=False)["z_wm"]
            z_mm[i:j] = zwm.float().cpu().numpy().astype(np.float16)
        z_mm.flush()
        print(f"[Stage2] Extracted {total_n:,} V3 z_wm latents -> {z_path}", flush=True)

    # Keep ONLY the frozen SharedLatentDecoderV3 on GPU to save VRAM!
    shared_decoder = vis.shared_decoder.to(device)
    for p in shared_decoder.parameters():
        p.requires_grad_(False)
    del vis
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return z_path, shared_decoder


class V3WorldModelDataset(Dataset):
    def __init__(self, cache_dir: str, z_path: str, bundle_dir: str = "", split: int = 0, meta_npz: str = ""):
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

        # Strictly causal cumulative yaw + 3s rolling RX spin rate
        self.yaw_cum, self.cam_spin_rate, self.ep_start = precompute_episode_kinematics(
            self.ep_id, self.split_id, self.ts, self.act16
        )
        self.intent_keys, self.intent_embs, self.key_to_i = load_intent_bank(bundle_dir, cache_dir, split=split)

        # Enforce BOTH ep_id AND split_id equality across [i-15 .. i+6] AND exclude RT-05 drop_frame_mask == 1!
        cand = np.where((self.split_id == split) & (self.has_action == 1) & (self.drop_frame_mask == 0))[0]
        self.valid_idx = [
            int(i) for i in cand
            if i >= 15 and i + 6 < total_n
            and self.ep_id[i - 15] == self.ep_id[i] and self.ep_id[i + 6] == self.ep_id[i]
            and self.split_id[i - 15] == split and self.split_id[i + 6] == split
        ]
        # Fallback margin for ultra-tiny synthetic episodes (need at least 8 past + 2 future)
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
                w[k] = max(w[k], 1.8)
            if self.has_buttons[i] == 1 and self.act16[i, 6:16].sum() > 0.5:
                w[k] = max(w[k], 1.7)
            if pw <= 0.01 and self.is_cam_pose_clip[i] == 0:
                w[k] = min(w[k], 0.35)  # still keep some dynamics coverage on menu/water frames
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
        """100% LEAK-FREE exogenous intent: NEVER looks at risk05[i] or act16[i]!"""
        if self.split == 0 and rng.random() < 0.50:
            return np.zeros((INTENT_DIM,), dtype=np.float32)  # 50% null-intent dropout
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
        # Deterministic RNG for validation, fresh randomness for train
        rng = np.random.default_rng() if self.split == 0 else np.random.default_rng(1000003 + i)
        ep_s = int(self.ep_start[i])
        max_back = min(15, i - ep_s)

        # Continuous-Time RoPE variable-FPS / drop-frame sampling
        if self.split == 0:
            u = rng.random()
            if u < 0.35:
                # Uniform 25Hz (stride 1)
                src_idxs = list(range(max(ep_s, i - 7), i + 1))
            elif u < 0.60 and max_back >= 14:
                # Uniform ~12.5-15Hz (stride 2)
                src_idxs = list(range(i - 14, i + 1, 2))
            else:
                # Random drop-frame jitter (dt in [0.04s, 0.35s])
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

        # Build REAL 32-Slot Ego-Centric Object Memory + 50% Out-of-FOV masking curriculum
        mem_info = build_ego_memory_slots(
            i=i, ep_start_i=ep_s, ts_sec=self.ts, yaw_cum=self.yaw_cum,
            boxes_mm=self.boxes, depth_mm=self.dep, z_mm=self.z,
            cam_pose=self.cam_pose, is_train=(self.split == 0), rng=rng,
        )

        # Apply Out-of-FOV curriculum box masking on current frame `z_seq[-1]` if target stayed in-FOV
        if self.split == 0 and mem_info["mask_znow_box"] is not None:
            cx, cy, bw, bh = mem_info["mask_znow_box"]
            x0 = max(0, int((cx - 0.6 * bw) * WM_W))
            x1 = min(WM_W, max(x0 + 2, int((cx + 0.6 * bw) * WM_W)))
            y0 = max(0, int((cy - 0.6 * bh) * WM_H))
            y1 = min(WM_H, max(y0 + 2, int((cy + 0.6 * bh) * WM_H)))
            z_seq[-1, :, y0:y1, x0:x1] = 0.0

        # Gentle anti-memorization augmentation on z_seq (NOT on z_next targets!)
        if self.split == 0:
            if rng.random() < 0.60:
                z_seq = z_seq + rng.normal(0.0, 0.06, size=z_seq.shape).astype(np.float32)
            if rng.random() < 0.35:
                scale = rng.uniform(0.94, 1.06, size=(1, WM_CH, 1, 1)).astype(np.float32)
                z_seq = z_seq * scale
            z_seq = np.clip(z_seq, -4.0, 4.0)

        # STRICTLY CAUSAL past actions `act16[j-1]` (NEVER leaks act16[i]!)
        a_hist = np.stack([
            self.act16[j - 1] if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j] and self.split_id[j - 1] == self.split_id[j])
            else np.zeros(ACT_DIM, dtype=np.float32)
            for j in full_idxs
        ]).astype(np.float32) * vm[:, None]

        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)
        # Ensure non-degenerate dt_seq if timestamps were identical on synthetic/packed clips
        if dt_seq[0] <= 1e-4 and pad_n < 7:
            dt_seq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in full_idxs], dtype=np.float32)

        if self.split == 0:
            # Occasional past-action dropout/jitter so policy reads visual state, never blind auto-copy
            u_a = rng.random()
            if u_a < 0.35:
                a_hist[:] = 0.0
            elif u_a < 0.55:
                a_hist = np.clip(a_hist + rng.normal(0.0, 0.06, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

        ivec = self._exogenous_intent(i, mem_info["query_cls"], rng)

        # Expanded nav_hint [4]: [gps_dx, cam_pitch_norm, cam_spin_rate, loop_alert]
        nav_raw = float(self.nav[i])
        gps_dx = 0.0 if (self.split == 0 and rng.random() < 0.65) else nav_raw
        cp_pitch = float(self.cam_pose[i, 0])
        if self.split == 0:
            cp_pitch = float(np.clip(cp_pitch + rng.normal(0.0, 0.03), -1.0, 1.0))
        spin_rate = float(self.cam_spin_rate[i])
        # Strictly causal loop_alert (ZERO reference to GT self.stuck[i] -> zero target leakage into head_stuck/head_risk!)
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav_hint4 = np.array([gps_dx, cp_pitch, spin_rate, loop_alert], dtype=np.float32)

        # Targets for step t (action) + step t+1 & t+2 (pixel-manifold 2-step rollout!)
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

        # 144x256 RGB targets for Frozen SharedLatentDecoderV3 pixel-manifold loss + copy-last baseline!
        img_now_144 = cv2.resize(np.array(self.frames[i]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next_144 = cv2.resize(np.array(self.frames[i + 1]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next2_144 = cv2.resize(np.array(self.frames[i + 2]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        for ti in range(5):
            fi = min(self.total_n - 1, i + 1 + ti)
            traj_gt[ti, 0] = float(np.clip(self.road_cx[fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        # Anti-Climb Truck Bed mask: is_on_foot==1 & close vehicle box (area > 0.08) & qte==0
        is_on_foot = (self.state13[i, 4] == 1)
        anti_climb = 1.0 if (is_on_foot and self.qte[i] == 0 and self._has_close_vehicle_box(i)) else 0.0

        # Stage-done proxy: cleanly achieved vehicle entry OR camera pitch flattened from top-down/sky
        prev4 = max(ep_s, i - 4)
        prev8 = max(ep_s, i - 8)
        veh_entered = (self.state13[i, 3] == 1 and self.state13[prev4, 3] == 0)
        cam_recovered = (abs(float(self.cam_pose[i, 0])) < 0.25 and abs(float(self.cam_pose[prev8, 0])) > 0.50)
        stage_done_gt = 1.0 if (veh_entered or cam_recovered) else 0.0

        return {
            "idx": i,
            "z_seq": torch.from_numpy(z_seq),
            "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq),
            "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_hint": torch.from_numpy(nav_hint4),
            "nav_raw": torch.tensor([nav_raw], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "dt_next2": torch.tensor([dt_next2], dtype=torch.float32),
            "obj_mem_slots": torch.from_numpy(mem_info["obj_mem_slots"]),
            "obj_mem_mask": torch.from_numpy(mem_info["obj_mem_mask"]),
            "mem_bearing_gt": torch.from_numpy(mem_info["mem_bearing_gt"]),
            "mem_hit_gt": torch.tensor([mem_info["mem_hit_gt"]], dtype=torch.float32),
            "mem_is_oof": torch.tensor([mem_info["mem_is_oof"]], dtype=torch.float32),
            "a_target": torch.from_numpy(a_target),
            "a_next": torch.from_numpy(a_next),
            "z_next": torch.from_numpy(z_next),
            "z_next2": torch.from_numpy(z_next2),
            "img_now_144": torch.from_numpy(img_now_144).permute(2, 0, 1),
            "img_next_144": torch.from_numpy(img_next_144).permute(2, 0, 1),
            "img_next2_144": torch.from_numpy(img_next2_144).permute(2, 0, 1),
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


def make_counterfactual_action(a_gt: torch.Tensor) -> torch.Tensor:
    """
    Build a strongly distinct counterfactual action `a_cf` from `a_gt` for Action-Sensitivity Margin Loss:
      - Flips LX and RX steering/look axes (and injects strong ±0.85 deflection when near-zero)
      - Flips R2 throttle <-> L2 brake so longitudinal dynamics also diverge!
    """
    a_cf = a_gt.clone()
    lx = a_gt[:, 0]
    rx = a_gt[:, 2]
    # Flip LX; if |LX| < 0.25, push strongly to +0.85 / -0.85 alternating by batch index
    alt = torch.where((torch.arange(a_gt.shape[0], device=a_gt.device) % 2) == 0, 0.85, -0.85)
    a_cf[:, 0] = torch.where(lx.abs() >= 0.25, -lx, alt)
    a_cf[:, 2] = torch.where(rx.abs() >= 0.25, -rx, -alt)
    # Zero R2 & apply L2 if accelerating; else apply R2 & release L2
    accel = (a_gt[:, 4] > 0.25)
    a_cf[:, 4] = torch.where(accel, torch.zeros_like(a_gt[:, 4]), torch.full_like(a_gt[:, 4], 0.85))
    a_cf[:, 5] = torch.where(accel, torch.full_like(a_gt[:, 5], 0.75), torch.zeros_like(a_gt[:, 5]))
    return a_cf


def compute_v3_wm_loss(
    model: WorldModelV3_EgoMemory_RoPE,
    shared_decoder,
    batch: dict,
    btn_pw: torch.Tensor,
    amp_dtype: torch.dtype,
    device_type: str,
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
            a_exec=batch["a_target"],
        )
        # Pixel-manifold decoding through FROZEN SharedLatentDecoderV3!
        pred_rgb_1 = shared_decoder(out["z_next_pred"])

        if run_rollout_and_cf:
            # 2-Step Autoregressive Rollout: feed z_next_pred + a_target back in for step t+2!
            z_seq_2 = torch.cat([batch["z_seq"][:, 1:], out["z_next_pred"].unsqueeze(1)], dim=1)
            a_hist_2 = torch.cat([batch["a_hist"][:, 1:], batch["a_target"].unsqueeze(1)], dim=1)
            dt_seq_2 = torch.cat([(batch["dt_seq"][:, 1:] + batch["dt_next"]).clamp(max=2.0), torch.zeros_like(batch["dt_next"])], dim=1)
            vm_2 = torch.cat([batch["vm"][:, 1:], torch.ones_like(batch["dt_next"])], dim=1)
            rc2, rs2 = compute_continuous_rope(dt_seq_2, head_dim=64)
            out2 = model(
                z_seq_2, a_hist_2, dt_seq_2, rc2, rs2, vm_2,
                batch["ivec"], batch["nav_hint"], batch["dt_next2"],
                batch["obj_mem_slots"], batch["obj_mem_mask"],
                a_exec=batch["a_next"],
            )
            b_half = max(1, B // 2)
            pred_rgb_2 = shared_decoder(out2["z_next_pred"][:b_half])

            # Action-Sensitivity Counterfactual Forward with flipped/perturbed action
            a_cf = make_counterfactual_action(batch["a_target"])
            out_cf = model(
                batch["z_seq"], batch["a_hist"], batch["dt_seq"], rope_cos, rope_sin, batch["vm"],
                batch["ivec"], batch["nav_hint"], batch["dt_next"],
                batch["obj_mem_slots"], batch["obj_mem_mask"],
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

    # 1. Offline RL / DAgger-AWR Policy Head (weighted by policy_weight!)
    # V3.1 fix: NEVER overwrite human R2/L2 ground-truth actions with synthetic risk braking!
    target_cont = a_gt[:, :6]

    act_c = out["act_cont"].float()
    l_stick_l = polar_stick_loss_per_sample(act_c[:, 0:2], target_cont[:, 0:2])
    l_stick_r = polar_stick_loss_per_sample(act_c[:, 2:4], target_cont[:, 2:4])
    l_trig = F.smooth_l1_loss(act_c[:, 4:6], target_cont[:, 4:6], reduction="none").mean(dim=-1)
    # Extra RY pitch-recovery emphasis on `com_pos_1/2/4` clips (where pw > 0)
    cp_ry_boost = batch["is_cam_pose_clip"].float() * (pw > 0.1).float()
    l_ry_extra = F.smooth_l1_loss(act_c[:, 3], target_cont[:, 3], beta=0.08, reduction="none") * cp_ry_boost
    l_act_per = 0.45 * l_stick_l + 0.25 * l_stick_r + 0.30 * l_trig + 0.60 * l_ry_extra
    l_act = (l_act_per * pw).sum() / pw_sum

    # Heteroscedastic action confidence (Gaussian NLL weighted by pw)
    act_lv = out["act_logvar"].float()
    sq_err = (act_c.detach() - target_cont).pow(2)
    l_conf = (0.5 * (torch.exp(-act_lv) * sq_err + act_lv).mean(dim=-1) * pw).sum() / pw_sum

    # Per-button Focal BCE (weighted by has_buttons * policy_weight)
    bm = batch["has_buttons"].float() * pw
    bce_btn = focal_bce_smooth(out["act_btn_logits"].float(), a_gt[:, 6:16], pos_weight=btn_pw, gamma=1.5, eps=0.04)
    l_btn = (bce_btn.mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)

    # Anti-Bailout Triangle Suppression (4.0x BCE forcing triangle -> 0 on tri_suppress == 1!)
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

    # Anti-Climb Truck Bed (3.0x BCE discouraging square when is_on_foot & close vehicle & qte == 0!)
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

    # 2. Risk (V3.1 3-tier soft target 0.0 Safe / ~0.5 Evasion / ~0.95 Crash via soft BCE), Stuck, Traj5, Straight-Road Alignment
    risk_soft = batch["risk_soft"].float().clamp(0.0, 1.0) if "risk_soft" in batch else risk_gt
    risk_bce = F.binary_cross_entropy_with_logits(out["risk_05s_logit"].float(), risk_soft, reduction="none")
    risk_w = 1.0 + 1.5 * (risk_soft > 0.35).float() + 1.5 * (risk_soft > 0.80).float()
    l_risk = (risk_bce * risk_w * rm_lbl).sum() / rm_lbl.sum().clamp_min(1.0)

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
    mem_hit_gt = batch["mem_hit_gt"].float()  # [B, 1]
    l_mem_hit = F.binary_cross_entropy_with_logits(out["mem_hit_logit"].float(), mem_hit_gt)
    cos_b = (out["mem_target_bearing"].float() * batch["mem_bearing_gt"].float()).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    # Extra 1.5x weight on out-of-FOV targets to sharpen 360-deg object permanence!
    oof_w = (1.0 + 0.5 * batch["mem_is_oof"].float()) * mem_hit_gt
    l_mem_ang = ((1.0 - cos_b) * oof_w).sum() / oof_w.sum().clamp_min(1.0)
    l_stage_done = F.binary_cross_entropy_with_logits(out["stage_done_logit"].float(), batch["stage_done_gt"].float())

    # 4. Pixel-Manifold World Dynamics (Latent + Frozen Decoder RGB + 2-Step Rollout + Counterfactual Margin!)
    z_next_p = out["z_next_pred"].float()
    z_next_g = batch["z_next"].float()
    l_dyn_lat = F.smooth_l1_loss(z_next_p, z_next_g, beta=0.1)
    l_dyn_px = pixel_manifold_loss(pred_rgb_1.float(), batch["img_next_144"].float(), mse_w=25.0, l1_w=4.0, grad_w=2.0)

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
        # Small action-separation floor where the scene actually changed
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
        "mem_ang": float(l_mem_ang.item()),
        "mem_hit": float(l_mem_hit.item()),
        "dyn_lat": float(l_dyn_lat.item()),
        "dyn_px": float(l_dyn_px.item()),
        "roll2": float((l_roll2_lat + l_roll2_px).item()),
        "cf_margin": float(l_cf_margin.item()),
        "cf_win": cf_win,
        "cf_delta": cf_delta_mean,
        "psnr_pred": psnr_pred,
        "psnr_copy": psnr_copy,
    }
    if return_preds:
        return loss, logs, out, pred_rgb_1
    return loss, logs


@torch.no_grad()
def render_stage2_preview(model, shared_decoder, val_ds: V3WorldModelDataset, device, out_dir: str, tag: str, gcs_dir: str = ""):
    """Generates a 6-row live QA strip: I_t | GT I_{t+1} | Dec(z_next(GT)) | Dec(z_next(CF)) | Diff |GT-CF| + Memory/Policy HUD."""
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
        ms = item["obj_mem_slots"].unsqueeze(0).to(device)
        mm = item["obj_mem_mask"].unsqueeze(0).to(device)
        a_gt = item["a_target"].unsqueeze(0).to(device)
        a_cf = make_counterfactual_action(a_gt)
        rc, rs = compute_continuous_rope(dt_seq, 64)

        o_gt = model(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, a_exec=a_gt)
        o_cf = model(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, a_exec=a_cf)
        rec_gt = shared_decoder(o_gt["z_next_pred"])[0].float().clamp(0, 1)
        rec_cf = shared_decoder(o_cf["z_next_pred"])[0].float().clamp(0, 1)

        now_t = item["img_now_144"].to(device)
        nxt_t = item["img_next_144"].to(device)
        psnr_gt = float(-10.0 * math.log10(max(1e-8, float(((rec_gt - nxt_t) ** 2).mean().item()))))
        psnr_cp = float(-10.0 * math.log10(max(1e-8, float(((now_t - nxt_t) ** 2).mean().item()))))
        cf_diff_t = (rec_gt - rec_cf).abs().mean(dim=0)  # [144, 256]
        cf_delta = float(cf_diff_t.mean().item())

        p_now = np.ascontiguousarray((now_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        p_nxt = np.ascontiguousarray((nxt_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        p_rec = np.ascontiguousarray((rec_gt.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        p_cf = np.ascontiguousarray((rec_cf.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        diff_u8 = np.clip(cf_diff_t.cpu().numpy() * 8.0 * 255.0, 0, 255).astype(np.uint8)
        p_dif = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))

        # Bearing & action diagnostics
        b_p = o_gt["mem_target_bearing"][0].float().cpu().numpy()
        b_g = item["mem_bearing_gt"].numpy()
        ang_err = math.degrees(math.acos(float(np.clip(np.dot(b_p, b_g), -1.0, 1.0))))
        m_hit = float(o_gt["mem_hit_prob"][0, 0].item())
        ry_p = float(o_gt["act_cont"][0, 3].item())
        ry_g = float(a_gt[0, 3].item())

        cv2.putText(p_now, f"I_t | Copy={psnr_cp:.2f}dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p_nxt, f"GT I_t+1 | RY={ry_g:+.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p_rec, f"Pred {psnr_gt:.2f}dB ({psnr_gt-psnr_cp:+.2f})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 130), 1, cv2.LINE_AA)
        cv2.putText(p_cf, f"CF Act | PredRY={ry_p:+.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 100), 1, cv2.LINE_AA)
        cv2.putText(p_dif, f"|GT-CF|={cf_delta:.4f} Mem={ang_err:.0f}d p={m_hit:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.concatenate([p_now, p_nxt, p_rec, p_cf, p_dif], axis=1))

    grid = np.concatenate(rows, axis=0)
    preview_p = os.path.join(out_dir, f"v3_stage2_preview_{tag}.jpg")
    cv2.imwrite(preview_p, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 91])
    if gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", preview_p, f"{gcs_dir.rstrip('/')}/previews/"], check=False)
    return preview_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", "--ckpt-dir", dest="out_dir", required=True)
    ap.add_argument("--meta-npz", default="", help="Optional override metadata NPZ (default: <cache-dir>/v3_meta.npz)")
    ap.add_argument("--save-prefix", default="world_model_v3", help="Checkpoint prefix (e.g. wm_v31 -> wm_v31_best.pt)")
    ap.add_argument("--z-cache-path", default="", help="Optional existing z_wm_v3_64x18x32.f16 cache path to reuse")
    ap.add_argument("--vision-ckpt", default="")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--val-max-samples", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--extract-batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--use-stratified-sampler", action="store_true", help="Use V3.1 StratifiedCurriculumBatchSampler")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vision_ckpt = args.vision_ckpt if args.vision_ckpt else os.path.join(args.out_dir, "vision_v3_best.pt")

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # Step 2A: Extract z_wm FP16 cache & load frozen SharedLatentDecoderV3
    z_path, shared_decoder = extract_zwm_and_decoder(
        args.cache_dir, vision_ckpt, device,
        batch_size=args.extract_batch_size,
        meta_npz=args.meta_npz,
        z_cache_path=args.z_cache_path,
    )

    ds_tr = V3WorldModelDataset(args.cache_dir, z_path, bundle_dir=args.bundle_dir, split=0, meta_npz=args.meta_npz)
    ds_va = V3WorldModelDataset(args.cache_dir, z_path, bundle_dir=args.bundle_dir, split=1, meta_npz=args.meta_npz)
    if len(ds_va) == 0:
        print("[Stage2][WARN] Val split empty; falling back to split=0 subset for validation.", flush=True)
        ds_va = V3WorldModelDataset(args.cache_dir, z_path, bundle_dir=args.bundle_dir, split=0, meta_npz=args.meta_npz)

    va_indices = np.linspace(0, len(ds_va) - 1, min(args.val_max_samples, len(ds_va)), dtype=int).tolist()
    ds_va_sub = torch.utils.data.Subset(ds_va, va_indices)

    tr_weights = ds_tr.make_awr_sampler_weights()
    btn_pw = ds_tr.compute_btn_pos_weight().to(device)
    dl_va = DataLoader(
        ds_va_sub, batch_size=args.batch_size, shuffle=False,
        num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"),
    )

    model = WorldModelV3_EgoMemory_RoPE(dropout=0.30).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[V3 Stage2] WorldModelV3_EgoMemory_RoPE ({n_params:.2f}M) | meta={ds_tr.meta_path} | save_prefix={args.save_prefix} "
        f"| train={len(ds_tr):,} (per_ep={min(args.samples_per_epoch, len(ds_tr)):,}) "
        f"| val={len(ds_va_sub):,} | bs={args.batch_size} | btn_pw={np.round(btn_pw.cpu().numpy(), 2).tolist()}",
        flush=True,
    )

    best_score = -1e9
    best_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_best.pt")
    hist_path = os.path.join(args.out_dir, "stage2_history.json")
    hist_v31_path = os.path.join(args.out_dir, "stage2_v31_history.json") if args.save_prefix == "wm_v31" else ""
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
        print(f"[V3 Stage2] Using StratifiedCurriculumBatchSampler | buckets={strat_sampler.get_bucket_sizes()} | excluded_dropped={strat_sampler.excluded_dropped}", flush=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        n_samp = min(args.samples_per_epoch, len(ds_tr))
        if strat_sampler is not None:
            strat_sampler.set_epoch(ep)
            dl_tr = DataLoader(
                ds_tr, batch_sampler=strat_sampler,
                num_workers=args.workers, pin_memory=(device.type == "cuda"),
            )
        else:
            samp = WeightedRandomSampler(tr_weights, num_samples=n_samp, replacement=True)
            dl_tr = DataLoader(
                ds_tr, batch_size=args.batch_size, sampler=samp,
                num_workers=args.workers, pin_memory=(device.type == "cuda"),
                drop_last=(n_samp >= args.batch_size),
            )

        model.train()
        # SharedLatentDecoderV3 has NO BN/Dropout; `.train()` avoids [0,1] clamp dead-gradient while params remain frozen!
        shared_decoder.train()
        tr_logs = []
        for batch in dl_tr:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, lg = compute_v3_wm_loss(model, shared_decoder, b, btn_pw, amp_dtype, device.type, run_rollout_and_cf=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_logs.append(lg)
        sched.step()

        # Validation
        model.eval()
        shared_decoder.eval()
        va_logs = []
        r_logits, r_gts, r_softs = [], [], []
        b_logits, b_gts = [], []
        m_logits, m_gts, m_ang_errs = [], [], []
        tri_sup_probs = []
        act_maes = []
        psnr_moving_list = []
        with torch.no_grad():
            for batch in dl_va:
                b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                _, lg, out, pred_rgb_1 = compute_v3_wm_loss(
                    model, shared_decoder, b, btn_pw, amp_dtype, device.type,
                    run_rollout_and_cf=True, return_preds=True,
                )
                va_logs.append(lg)

                # Moving-scene PSNR (non-static frames or active controller input)
                pred_c = pred_rgb_1.float().clamp(0.0, 1.0)
                gt_144 = b["img_next_144"].float()
                now_144 = b["img_now_144"].float()
                psnr_vec = -10.0 * torch.log10(((pred_c - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))
                px_motion = (gt_144 - now_144).abs().mean(dim=(1, 2, 3))
                act_mag = b["a_target"][:, :6].float().abs().max(dim=-1).values
                mov_m = (px_motion > 0.025) | (act_mag > 0.15)
                if mov_m.any():
                    psnr_moving_list.append(psnr_vec[mov_m].cpu().numpy())

                # Policy continuous action MAE on valid policy frames
                pm = b["policy_weight"].float() > 0.05
                if pm.any():
                    act_maes.append((out["act_cont"].float()[pm] - b["a_target"][:, :6].float()[pm]).abs().mean(dim=-1).cpu().numpy())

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

        bl = np.concatenate(b_logits) if b_logits else np.zeros((1, NUM_BUTTONS))
        bg = np.concatenate(b_gts) if b_gts else np.zeros((1, NUM_BUTTONS))
        b_f1, _, _ = bin_f1_np(1.0 / (1.0 + np.exp(-np.clip(bl, -20, 20))), bg, 0.5)
        ml = np.concatenate(m_logits) if m_logits else np.zeros((1,))
        mg = np.concatenate(m_gts) if m_gts else np.zeros((1,))
        m_auc = tie_safe_auroc_np(1.0 / (1.0 + np.exp(-np.clip(ml, -20, 20))), mg)
        mem_ang_deg = float(np.mean(np.concatenate(m_ang_errs))) if m_ang_errs else 90.0
        tri_arr = np.concatenate(tri_sup_probs) if tri_sup_probs else np.zeros((0,), dtype=np.float32)
        tri_ft = float((tri_arr > 0.5).mean()) if len(tri_arr) > 0 else 0.0
        tri_mean_p = float(tri_arr.mean()) if len(tri_arr) > 0 else 0.0
        psnr_gain = round(vm["psnr_pred"] - vm["psnr_copy"], 3)

        # Composite generalization score: rewards high Pred PSNR, CF win, low mem angular err, high Risk/Btn/Mem, low act err!
        score = round(
            0.25 * vm["psnr_pred"] + 1.5 * vm["cf_win"] + 0.8 * r_auc + 0.4 * r_auc_soft + 0.5 * b_f1 + 0.6 * m_auc
            - 0.02 * mem_ang_deg - 2.2 * vm["act"] - 3.5 * vm["dyn_lat"] - 1.5 * tri_ft,
            4,
        )
        row = {
            "epoch": ep,
            "sec": round(time.time() - t0, 1),
            "train_loss": tm_loss,
            "val": vm,
            "val_z_psnr": vm["psnr_pred"],
            "val_z_psnr_moving": round(val_z_psnr_moving, 3),
            "val_psnr_pred": vm["psnr_pred"],
            "val_psnr_copy": vm["psnr_copy"],
            "val_psnr_gain": psnr_gain,
            "val_act_mae": round(val_act_mae, 4),
            "val_cf_win": vm["cf_win"],
            "val_cf_delta": vm["cf_delta"],
            "val_risk_bce": round(val_risk_bce, 4),
            "val_risk_mae": round(val_risk_mae, 4),
            "val_risk_auc": round(r_auc, 4),
            "val_risk_auroc": round(r_auc, 4),
            "val_risk_auc_soft": round(r_auc_soft, 4),
            "val_btn_f1": round(b_f1, 4),
            "val_mem_hit_auroc": round(m_auc, 4),
            "val_mem_ang_err_deg": round(mem_ang_deg, 2),
            "val_tri_sup_leak": round(tri_ft, 4),
            "val_tri_sup_false_trig": round(tri_ft, 4),
            "val_tri_sup_mean_p": round(tri_mean_p, 4),
            "score": score,
        }
        history.append(row)
        print(
            f"[Stage2 Ep {ep:02d}/{args.epochs}] ({row['sec']}s) tr={tm_loss:.4f} score={score:.3f} | "
            f"PredPSNR={vm['psnr_pred']:.2f}dB (Mov={val_z_psnr_moving:.2f}, Copy={vm['psnr_copy']:.2f}, {psnr_gain:+.2f}) | "
            f"ActMAE={val_act_mae:.4f} | CF_win={vm['cf_win']*100:.1f}% d={vm['cf_delta']:.4f} | "
            f"MemErr={mem_ang_deg:.1f}deg HitAUC={m_auc:.3f} | "
            f"RiskBCE={val_risk_bce:.4f} MAE={val_risk_mae:.4f} AUC={r_auc:.3f}/{r_auc_soft:.3f} | "
            f"BtnF1={b_f1:.3f} TriLeak={tri_ft*100:.2f}%",
            flush=True,
        )

        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": ep, "score": score, "val_metrics": row}, best_ckpt_path)

        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)
        if hist_v31_path:
            with open(hist_v31_path, "w") as f:
                json.dump(history, f, indent=2)

        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            render_stage2_preview(model, shared_decoder, ds_va, device, args.out_dir, f"ep{ep:02d}", args.gcs_dir)
            if args.gcs_dir:
                subprocess.run(["gsutil", "-q", "cp", hist_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)
                if hist_v31_path:
                    subprocess.run(["gsutil", "-q", "cp", hist_v31_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)

    # =========================================================================
    # Post-hoc Validation Temperature Scaling (`temp_risk`, `temp_btn`, `temp_mem`)
    # =========================================================================
    ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    r_l, r_g_soft, b_l, b_g, m_l, m_g = [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl_va:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rc, rs = compute_continuous_rope(b["dt_seq"], 64)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                    b["ivec"], b["nav_hint"], b["dt_next"],
                    b["obj_mem_slots"], b["obj_mem_mask"], a_exec=b["a_target"],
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
    render_stage2_preview(model, shared_decoder, ds_va, device, args.out_dir, "final", args.gcs_dir)

    print(f"[V3 Stage2 DONE] Calibrated & Saved {best_ckpt_path} | best_ep={ck['epoch']} | {json.dumps(ck['calibration'])}", flush=True)
    if args.gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", best_ckpt_path, f"{args.gcs_dir.rstrip('/')}/checkpoints/"], check=False)
        subprocess.run(["gsutil", "-q", "cp", hist_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)
        if hist_v31_path:
            subprocess.run(["gsutil", "-q", "cp", hist_v31_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)


if __name__ == "__main__":
    main()
