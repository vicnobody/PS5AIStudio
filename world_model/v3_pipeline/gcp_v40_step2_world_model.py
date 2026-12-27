#!/usr/bin/env python3
"""
V4.0 Stage 2 — Scaled (~17M) Closed-Loop Autoregressive Rollout + Opposite-Action IDM/Realism Critic
+ Two-Phase Decoupled Policy/DPO/Skill Trainer + Gate E Evaluator (`gcp_v40_step2_world_model.py`):
====================================================================================================
Strictly additive & isolated from V3.0 / V3.1 / V3.2 / V3.3 (`gcp_v3*_step2_world_model.py` untouched).

All 6 User-Approved V4.0 Upgrades Implemented:
  1. Frozen `VisionV31` (`5.46M`) + Scaled `WorldModelV40_CausalFlow_ActionChunk` (`17.33M` default `"17m"`,
     Pure-ANE FP16 < 2.1 ms B=1, < 3.3 ms B=3) with multi-scale `18x32`+`9x16` U-Nets, optional zero-at-zero
     `audio_feat8` fusion, and exogenous `flowYawRate` auxiliary supervision.
  2. Closed-Loop Autoregressive Action-Conditioned Rollout (`K = 1 -> 2 -> 4 -> 5` curriculum over Ep 1-8)
     + mild Gaussian latent noise (`sigma in [0.02, 0.04]` on input `z_seq` and `0.025` on fed-back `z_hat`)
     supervising EVERY step against real `z_{+k}`, 1-step DIS flow, photometric warp, and decoded RGB
     (strictly masked at `ep_id`, `split_id`, and `drop_frame_mask` boundaries!).
  3. 5-Step Opposite-Action Counterfactual Rollout (`+a` vs `-a`) + 5-Step Horizontal-Mirror Symmetry Pair
     + EMA Inverse-Dynamics Action Discriminator (`D_IDM(z_0, z_{+5}) -> a_hat`, trained on real pairs only,
       held frozen/EMA when supervising the WorldModel)
     + Lightweight Spectral-Norm Patch Realism Critic (`D_real(z_t, z_{t+1}-z_t)` with hinge loss + feature
       matching to prevent GAN mode-collapse or gray-washing!).
  4. Two-Phase Decoupled Schedule (default 16 epochs: Phase A Ep 1-8, Phase B Ep 9-16):
     - Phase A (Ep 1-8): Physics + Autoregressive Rollout + Opposite-Action IDM/Realism Critic +
       Zero-Anchored `ego_speed` + `flowYawRate` + Pure-Exogenous `PhysRisk11` -> checkpoint & FREEZE
       physics/risk trunk at peak `Gate A + Gate E + AUC_hard`!
     - Phase B (Ep 9-16): Freeze physics/risk trunk (`0.000000` drift asserted!) -> `H=4` Action Chunking +
       K6 Action-DPO + `BtnAP` + `32-Slot Memory` + `12-SF Skill Router` + `stage_done_prob`, applying
       `3.5x` sampling weight to the 5 Human Masterclass packs (`is_human_demo == 1`)!
  5. Built-In Gate E Evaluator (`evaluate_gate_e_dream_and_surprise`):
     - Runs 10 closed-loop self-generated steps (`k=1..10`, real actions only, ZERO peeking at real frames!),
       computes `k=1..10` cosine/L1/flow/PSNR + opposite-action divergence curves, renders a 3-column MP4
       (`Real +1..+10f` | `Self-Dream +1..+10f` | `Opposite-Action +1..+10f`), and computes Inference
       Prediction Surprise (`||z_real - z_hat_{+1}||`) on `normal` / `crash_risk` / `stuck` frames!
  6. Zero-Copy Multi-Shard Architecture:
     - Reuses `/home/hsucw/v3_work/v3_cache/` (`125K` RGB + `z_wm` + `student_depth_cue_v32` + `dis_flow_gt_v33`)
       read-only in place alongside the newly packed GCP V4.0 shard (`--extra-shard-dir`) with ZERO 55 GB
       RGB copy and ZERO recomputation of the 125K caches!
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_kwargs):  # type: ignore[misc]
        return it

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)
_PARENT_BUNDLE = os.path.join(os.path.dirname(V3_DIR), "gcp_v2_bundle")
if os.path.isdir(_PARENT_BUNDLE) and _PARENT_BUNDLE not in sys.path:
    sys.path.insert(0, _PARENT_BUNDLE)

# Import `models_v40` FIRST so its lightweight `timm` fallback guard is active before `models_v3` imports
from models_v40 import (
    ACTION_CHUNK_H,
    ACTION_CONT_DIM,
    AUDIO_FEAT_DIM,
    DEFAULT_ARCH_PRESET,
    NUM_SKILLS_12,
    SKILL_NAMES_12,
    V40_ARCH_PRESETS,
    InverseDynamicsDiscriminatorV40,
    SpectralNormLatentPatchCriticV40,
    WorldModelV40_CausalFlow_ActionChunk,
    flip_action_horizontal,
    update_ema_module,
)
from models_v3 import (
    IMG_H,
    IMG_W,
    SEM_H,
    SEM_W,
    WM_CH,
    WM_H,
    WM_W,
    ACT_DIM,
    INTENT_DIM,
    NUM_BUTTONS,
    NUM_DET_CLASSES,
    OBJ_MEM_SLOTS,
    OBJ_MEM_DIM,
    NAV_HINT_DIM,
    MATRYOSHKA_DESC_CH,
    SharedLatentDecoderV3,
    VisionV3_ConvNeXtFemto,
    compute_continuous_rope,
)
from models_v32 import (
    DEPTH_CUE_DIM,
    assemble_depth_cue_6d,
    compute_depth_cue_3band_torch,
)
from models_v33 import (
    PHYS_RISK_DIM,
    make_align_corners_false_grid,
    warp_with_norm_flow,
)
from gcp_v3_step2_world_model import (
    BTN_IDX_SQUARE,
    BTN_IDX_TRIANGLE,
    HALF_FOV_COS,
    HFOV_RAD,
    NMS_ANGLE_COS,
    NMS_DEPTH_THR,
    bin_f1_np,
    build_ego_memory_slots,
    fit_temperature_1d,
    focal_bce_smooth,
    load_intent_bank,
    make_counterfactual_action,
    ms_grad_loss,
    pixel_manifold_loss,
    polar_stick_loss_per_sample,
    precompute_episode_kinematics,
    tie_safe_auroc_np,
)
from gcp_v32_step2_world_model import (
    average_precision_np,
    build_deterministic_val_indices,
    button_active_metrics_np,
)
from gcp_v33_step2_world_model import (
    FLOW_SRC_H,
    FLOW_SRC_W,
    HORIZONS,
    _flow_epe_and_cos,
    dumb_blur_torch,
    extract_dis_flow_cache,
    ssim_batch_torch,
    tv_smooth_loss,
)

DET_H, DET_W = IMG_H // 8, IMG_W // 8
MAX_OBJ_BOXES = 6
MAX_TRAIN_ROLL_K = 5
GATE_E_ROLL_K = 10

DEFAULT_BASE_CACHE_CANDIDATES: Tuple[str, ...] = (
    os.path.expanduser("~/v3_work/v3_cache"),
    "/mnt/disks/nvme/v31_unified_125k",
    "/mnt/disks/data/v31_unified_125k",
    os.path.expanduser("~/v31_unified_125k"),
    os.path.expanduser("~/v40_train_workspace/v31_unified_125k"),
)


class ConcatMemmapView:
    """
    Zero-copy read-only virtual concatenation of 1+ `np.memmap` / `np.ndarray` shards along axis 0.
    Eliminates copying 55+ GB base 125K RGB/teacher caches when combining Base + V4.0 Extra Shards!
    """

    def __init__(self, arrays: Sequence[Any]):
        assert len(arrays) >= 1
        self.arrays = list(arrays)
        self.lengths = [int(a.shape[0]) for a in self.arrays]
        self.offsets: List[int] = [0]
        for ln in self.lengths:
            self.offsets.append(self.offsets[-1] + ln)
        self.total_len = self.offsets[-1]
        self.shape = (self.total_len,) + tuple(self.arrays[0].shape[1:])
        self.dtype = self.arrays[0].dtype

    def __len__(self) -> int:
        return self.total_len

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            first = idx[0]
            rest = idx[1:]
            base = self[first]
            if not rest:
                return base
            return base[rest[0] if len(rest) == 1 else rest]
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i < 0:
                i += self.total_len
            if i < 0 or i >= self.total_len:
                raise IndexError(f"Index {idx} out of range [0, {self.total_len})")
            si = bisect.bisect_right(self.offsets, i) - 1
            return self.arrays[si][i - self.offsets[si]]
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.total_len)
            if step == 1:
                if start >= stop:
                    return np.empty((0,) + self.shape[1:], dtype=self.dtype)
                s0 = bisect.bisect_right(self.offsets, start) - 1
                s1 = bisect.bisect_right(self.offsets, stop - 1) - 1
                if s0 == s1:
                    return self.arrays[s0][start - self.offsets[s0] : stop - self.offsets[s0]]
                parts = []
                for si in range(s0, s1 + 1):
                    a = max(start, self.offsets[si]) - self.offsets[si]
                    b = min(stop, self.offsets[si + 1]) - self.offsets[si]
                    if b > a:
                        parts.append(np.asarray(self.arrays[si][a:b]))
                return np.concatenate(parts, axis=0)
            return np.stack([self[k] for k in range(start, stop, step)], axis=0)
        idx_arr = np.asarray(idx)
        return np.stack([self[int(k)] for k in idx_arr.tolist()], axis=0)


def _find_meta_npz(folder: str, explicit_meta: str = "") -> str:
    if explicit_meta and os.path.isfile(explicit_meta):
        return explicit_meta
    for fn in ("v40_meta.npz", "v31_unified_125k_meta_clean.npz", "v3_meta.npz", "v2_meta.npz"):
        p = os.path.join(folder, fn)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No v40_meta.npz or v3_meta.npz found in {folder}")


def _extract_top6_boxes_fast_np(hm_c: np.ndarray, wh_c: np.ndarray) -> np.ndarray:
    """Decode top-6 `[cx, cy, w, h, cls, conf]` boxes from student `VisionV3` `36x64` CenterNet heatmaps."""
    boxes = np.zeros((MAX_OBJ_BOXES, 6), dtype=np.float32)
    hm = hm_c.astype(np.float32).copy()
    hm[:, 26:, :15] = 0.0  # exclude lower-left minimap
    cands = []
    for cls_id in range(hm.shape[0]):
        m = hm[cls_id]
        if float(m.max()) < 0.35:
            continue
        ys, xs = np.where(m >= 0.35)
        for y, x in zip(ys, xs):
            v = float(m[y, x])
            y0, y1 = max(0, y - 1), min(DET_H, y + 2)
            x0, x1 = max(0, x - 1), min(DET_W, x + 2)
            if v >= float(m[y0:y1, x0:x1].max()) - 1e-6:
                cands.append((v, cls_id, x, y))
    cands.sort(reverse=True)
    for k, (conf, cls_id, x, y) in enumerate(cands[:MAX_OBJ_BOXES]):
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
def extract_v40_caches_and_decoder(
    cache_dir: str,
    vision_ckpt: str,
    device: torch.device,
    batch_size: int = 96,
    meta_npz: str = "",
    z_cache_path: str = "",
    depth_cue_cache_path: str = "",
    allow_synthetic_vision_fallback: bool = False,
) -> Tuple[str, str, nn.Module]:
    """
    1. Reuses frozen `z_wm_v3_64x18x32.f16` + `student_depth_cue_v40.npz` (or legacy `student_depth_cue_v32.npz`)
       + teacher caches if already present (0 compute on pre-cached 125K!).
    2. For newly packed V4.0 shards (`pack_v40_memmap_shard.py`), extracts `z_wm`, `student_u3`,
       `ego_speed_gt` (enforcing `0.0` on `ego_speed_zero_anchor`!), AND auto-populates missing
       `teacher_depth_144x256.f16`, `teacher_obj_boxes_6x6.f32`, `teacher_road_cx.f32`,
       `teacher_has_road.u8` in a SINGLE frozen `VisionV3` pass!
    """
    meta_path = _find_meta_npz(cache_dir, meta_npz)
    meta = dict(np.load(meta_path, allow_pickle=True))
    total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))

    z_path = z_cache_path if z_cache_path else os.path.join(cache_dir, "z_wm_v3_64x18x32.f16")
    dc_path = depth_cue_cache_path
    if not dc_path:
        v40_dc = os.path.join(cache_dir, "student_depth_cue_v40.npz")
        v32_dc = os.path.join(cache_dir, "student_depth_cue_v32.npz")
        dc_path = v40_dc if os.path.exists(v40_dc) else (v32_dc if os.path.exists(v32_dc) else v40_dc)

    dep_path = os.path.join(cache_dir, "teacher_depth_144x256.f16")
    boxes_path = os.path.join(cache_dir, "teacher_obj_boxes_6x6.f32")
    rcx_path = os.path.join(cache_dir, "teacher_road_cx.f32")
    hroad_path = os.path.join(cache_dir, "teacher_has_road.u8")

    expected_z_bytes = total_n * WM_CH * WM_H * WM_W * 2
    expected_dep_bytes = total_n * SEM_H * SEM_W * 2
    expected_box_bytes = total_n * MAX_OBJ_BOXES * 6 * 4

    need_z = not (os.path.exists(z_path) and os.path.getsize(z_path) == expected_z_bytes)
    need_dep = not (os.path.exists(dep_path) and os.path.getsize(dep_path) == expected_dep_bytes)
    need_boxes = not (os.path.exists(boxes_path) and os.path.getsize(boxes_path) == expected_box_bytes)
    need_road = not (
        os.path.exists(rcx_path)
        and os.path.getsize(rcx_path) == total_n * 4
        and os.path.exists(hroad_path)
        and os.path.getsize(hroad_path) == total_n
    )
    need_dc = True
    if os.path.exists(dc_path):
        try:
            dck = np.load(dc_path)
            if int(dck["total_n"]) == total_n and dck["student_u3"].shape == (total_n, 3):
                need_dc = False
        except Exception:
            need_dc = True

    vis = None
    has_vis_ckpt = bool(vision_ckpt and os.path.isfile(vision_ckpt))
    if has_vis_ckpt:
        vis = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
        ck = torch.load(vision_ckpt, map_location=device, weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        vis.load_state_dict(sd, strict=True)
        for p in vis.parameters():
            p.requires_grad_(False)
        shared_decoder = vis.shared_decoder.to(device).eval()
    else:
        if not allow_synthetic_vision_fallback:
            raise FileNotFoundError(
                f"Vision checkpoint not found: {vision_ckpt}. Pass --vision-ckpt <vision_v31_best.pt>."
            )
        shared_decoder = SharedLatentDecoderV3(WM_CH).to(device).eval()
        for p in shared_decoder.parameters():
            p.requires_grad_(False)

    if not (need_z or need_dc or need_dep or need_boxes or need_road):
        print(f"[Stage2 V4.0] Reusing ALL frozen Vision/Depth caches in {cache_dir} ({total_n:,} frames)", flush=True)
    else:
        frames = np.memmap(
            os.path.join(cache_dir, "frames_288x512_rgb.u8"),
            dtype=np.uint8,
            mode="r",
            shape=(total_n, IMG_H, IMG_W, 3),
        )
        z_mm = np.memmap(z_path, dtype=np.float16, mode="w+", shape=(total_n, WM_CH, WM_H, WM_W)) if need_z else None
        dep_mm = np.memmap(dep_path, dtype=np.float16, mode="w+", shape=(total_n, SEM_H, SEM_W)) if need_dep else None
        box_mm = np.memmap(boxes_path, dtype=np.float32, mode="w+", shape=(total_n, MAX_OBJ_BOXES, 6)) if need_boxes else None
        rcx_arr = (
            meta["road_cx_hint"].astype(np.float32).copy()
            if ("road_cx_hint" in meta and len(meta["road_cx_hint"]) == total_n)
            else np.zeros((total_n,), dtype=np.float32)
        )
        hroad_arr = (
            meta["has_road_hint"].astype(np.uint8).copy()
            if ("has_road_hint" in meta and len(meta["has_road_hint"]) == total_n)
            else np.ones((total_n,), dtype=np.uint8)
        )

        student_u3 = np.zeros((total_n, 3), dtype=np.float32) if need_dc else None
        raw_flow_px = np.zeros((total_n,), dtype=np.float32) if need_dc else None
        luma_w = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
        prev_gray_last = None
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        synth_proj = None
        if vis is None:
            g_cpu = torch.Generator(device="cpu")
            g_cpu.manual_seed(20261227)
            synth_proj = (torch.randn(WM_CH, 3, 1, 1, generator=g_cpu) * 0.85).to(device)

        for i in tqdm(range(0, total_n, batch_size), desc=f"Stage2 V4.0: Vision caches ({os.path.basename(cache_dir)})"):
            j = min(total_n, i + batch_size)
            x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
            if vis is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    vo = vis(x, run_decoder=False)
                z_b = vo["z_wm"].float()
                dep_b = vo["depth"].float()[:, 0]
                sem_b = vo["sem_logits"].argmax(dim=1)
                hm_b = torch.sigmoid(vo["det_hm_logits"].float()).cpu().numpy()
                wh_b = vo["det_wh"].float().cpu().numpy()
            else:
                x18 = F.interpolate(x * 2.0 - 1.0, size=(WM_H, WM_W), mode="area")
                z_b = 4.0 * torch.tanh(F.conv2d(x18, synth_proj) * 0.5)
                yy = torch.linspace(0.10, 0.90, SEM_H, device=device).reshape(1, SEM_H, 1).expand(j - i, SEM_H, SEM_W)
                dep_b = (
                    0.7 * yy
                    + 0.3 * F.interpolate(x.mean(dim=1, keepdim=True), size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)[:, 0]
                ).clamp(0.0, 1.0)
                sem_b = None
                hm_b = None
                wh_b = None

            if need_z and z_mm is not None:
                z_mm[i:j] = z_b.cpu().numpy().astype(np.float16)
            if need_dep and dep_mm is not None:
                dep_mm[i:j] = dep_b.cpu().numpy().astype(np.float16)
            if need_boxes and box_mm is not None:
                if hm_b is not None and wh_b is not None:
                    for k in range(j - i):
                        box_mm[i + k] = _extract_top6_boxes_fast_np(hm_b[k], wh_b[k])
                else:
                    box_mm[i:j] = 0.0
            if need_road and sem_b is not None:
                sem_np = sem_b.cpu().numpy()
                sem_np[:, int(SEM_H * 0.68) :, : int(SEM_W * 0.24)] = 0
                for k in range(j - i):
                    rm = sem_np[k, SEM_H // 2 :, :] == 2
                    if rm.sum() >= 60:
                        xs = np.where(rm)[1]
                        rcx_arr[i + k] = float((xs.mean() / SEM_W) * 2.0 - 1.0)
                        hroad_arr[i + k] = 1

            if need_dc and student_u3 is not None and raw_flow_px is not None:
                u3_b = compute_depth_cue_3band_torch(dep_b.unsqueeze(1))
                student_u3[i:j] = u3_b.cpu().numpy()

                g = F.interpolate((x * luma_w).sum(dim=1, keepdim=True), size=(72, 128), mode="area")[:, 0]
                g_prev = torch.cat([prev_gray_last if prev_gray_last is not None else g[0:1], g[:-1]], dim=0)
                prev_gray_last = g[-1:].detach()
                dt_im = (g - g_prev).abs()
                gx = torch.zeros_like(g)
                gy = torch.zeros_like(g)
                gx[:, :, 1:-1] = 0.5 * (g[:, :, 2:] - g[:, :, :-2])
                gy[:, 1:-1, :] = 0.5 * (g[:, 2:, :] - g[:, :-2, :])
                grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
                v_norm = (dt_im / (grad_mag + 0.06)).clamp(0.0, 4.0)
                v_l = v_norm[:, 40:62, 6:36].mean(dim=(1, 2))
                v_r = v_norm[:, 40:62, 92:122].mean(dim=(1, 2))
                v_road = 0.70 * torch.minimum(v_l, v_r) + 0.30 * torch.maximum(v_l, v_r)
                raw_flow_px[i:j] = v_road.cpu().numpy()

        if z_mm is not None:
            z_mm.flush()
        if dep_mm is not None:
            dep_mm.flush()
        if box_mm is not None:
            box_mm.flush()
        if need_road:
            rcx_arr.tofile(rcx_path)
            hroad_arr.tofile(hroad_path)

        if need_dc and student_u3 is not None and raw_flow_px is not None:
            ep_id = meta["ep_id"]
            sp_id = meta["split_id"]
            ts_sec = meta["ts_sec"].astype(np.float64)
            zero_anc = meta["ego_speed_zero_anchor"].astype(np.uint8) if "ego_speed_zero_anchor" in meta else np.zeros((total_n,), dtype=np.uint8)
            rx_prev = np.zeros(total_n, dtype=np.float32)
            rx_prev[1:] = np.abs(meta["act16"][:-1, 2].astype(np.float32))

            ego_speed_gt = np.zeros(total_n, dtype=np.float32)
            has_speed_gt = np.zeros(total_n, dtype=np.uint8)
            for k in range(1, total_n):
                if zero_anc[k] == 1:
                    ego_speed_gt[k] = 0.0
                    has_speed_gt[k] = 1
                elif ep_id[k] == ep_id[k - 1] and sp_id[k] == sp_id[k - 1]:
                    dt = float(ts_sec[k] - ts_sec[k - 1])
                    if 0.012 <= dt <= 0.30:
                        v_px_s = float(raw_flow_px[k]) / dt
                        v_eff = max(0.0, v_px_s - 4.5 * float(rx_prev[k]))
                        ego_speed_gt[k] = float(math.tanh(v_eff / 18.0))
                        has_speed_gt[k] = 1
            if zero_anc[0] == 1:
                ego_speed_gt[0] = 0.0
                has_speed_gt[0] = 1

            for k in range(1, total_n):
                if zero_anc[k] == 1:
                    ego_speed_gt[k] = 0.0
                elif has_speed_gt[k] == 1 and has_speed_gt[k - 1] == 1 and ep_id[k] == ep_id[k - 1] and zero_anc[k - 1] == 0:
                    ego_speed_gt[k] = 0.55 * ego_speed_gt[k] + 0.45 * ego_speed_gt[k - 1]

            np.savez_compressed(
                dc_path,
                total_n=np.int64(total_n),
                student_u3=student_u3.astype(np.float32),
                ego_speed_gt=ego_speed_gt.astype(np.float32),
                has_speed_gt=has_speed_gt.astype(np.uint8),
            )

    del vis
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return z_path, dc_path, shared_decoder


def prepare_shard_descriptors(
    shard_dirs: Sequence[str],
    vision_ckpt: str,
    device: torch.device,
    extract_batch_size: int = 96,
    flow_workers: int = 6,
    explicit_meta_npz: str = "",
    explicit_z_path: str = "",
    explicit_dc_path: str = "",
    explicit_flow_path: str = "",
    allow_synthetic_vision_fallback: bool = False,
) -> Tuple[List[Dict[str, str]], nn.Module]:
    """
    Prepare 1+ shard directories ZERO-COPY in place:
      - Reuses pre-extracted 125K `z_wm`, `student_depth_cue_v32.npz`, and `dis_flow_gt_v33.f16`!
      - Extracts caches ONLY on shards missing them!
    """
    descriptors: List[Dict[str, str]] = []
    shared_decoder: Optional[nn.Module] = None
    single = len(shard_dirs) == 1

    for sd in shard_dirs:
        meta_p = _find_meta_npz(sd, explicit_meta_npz if single else "")
        z_p, dc_p, dec = extract_v40_caches_and_decoder(
            cache_dir=sd,
            vision_ckpt=vision_ckpt,
            device=device,
            batch_size=extract_batch_size,
            meta_npz=meta_p,
            z_cache_path=explicit_z_path if single else "",
            depth_cue_cache_path=explicit_dc_path if single else "",
            allow_synthetic_vision_fallback=allow_synthetic_vision_fallback,
        )
        if shared_decoder is None:
            shared_decoder = dec

        # Reuse existing V3.3 or V4.0 DIS optical flow cache if already present!
        f_cand = explicit_flow_path if (single and explicit_flow_path) else ""
        if not f_cand:
            v40_f = os.path.join(sd, "dis_flow_gt_v40.f16")
            v33_f = os.path.join(sd, "dis_flow_gt_v33.f16")
            if os.path.exists(v40_f) and os.path.exists(os.path.splitext(v40_f)[0] + "_valid.u8"):
                f_cand = v40_f
            elif os.path.exists(v33_f) and os.path.exists(os.path.splitext(v33_f)[0] + "_valid.u8"):
                f_cand = v33_f
            else:
                f_cand = v40_f
        flow_p, flow_val_p = extract_dis_flow_cache(
            sd, meta_npz=meta_p, flow_cache_path=f_cand, num_workers=flow_workers
        )
        descriptors.append({
            "cache_dir": sd,
            "meta_npz": meta_p,
            "z_path": z_p,
            "dc_path": dc_p,
            "flow_path": flow_p,
            "flow_valid_path": flow_val_p,
        })

    assert shared_decoder is not None
    return descriptors, shared_decoder


class V40StratifiedBatchSampler(Sampler):
    """
    V4.0 7-Bucket Stratified Batch Sampler with Dynamic Phase-B `3.5x` Human Masterclass Boost:
      - Bucket 0 (`human_masterclass`): all valid frames from the 5 Human Masterclass packs (`is_human_demo == 1`).
      - Bucket 1 (`v40_sysid_dpo_skill`): AI GOLD / Auto-SysID / K6-DPO / Zero-Speed Anchor frames.
      - Buckets 2..6: `ps5_clean_drive`, `web_84k_drive`, `hard_edge`, `on_foot_qte`, `water_menu_neg`.
    Calling `set_human_weight(3.5)` in Phase B dynamically boosts Human Masterclass sampling odds to exact `3.5x`!
    """

    BUCKET_NAMES = [
        "human_masterclass",
        "v40_sysid_dpo_skill",
        "ps5_clean_drive",
        "web_84k_drive",
        "hard_edge",
        "on_foot_qte",
        "water_menu_neg",
    ]
    BASE_NON_HUMAN_RATIOS = [7.0, 9.0, 6.0, 5.0, 3.0, 2.0]  # sum = 32.0

    def __init__(
        self,
        dataset: "V40WorldModelDataset",
        batch_size: int = 32,
        samples_per_epoch: int = 56000,
        human_weight: float = 1.0,
        seed: int = 42,
    ):
        super().__init__()
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 1
        self.human_weight = float(human_weight)

        v_idx = np.asarray(dataset.valid_idx, dtype=np.int64)
        dom = np.asarray(dataset.domain)
        gs13 = np.asarray(dataset.state13)
        pw = np.asarray(dataset.policy_weight)
        risk = np.asarray(dataset.risk05)
        has_risk = np.asarray(dataset.has_risk_lbl)
        qte = np.asarray(dataset.qte)
        is_cp = np.asarray(dataset.is_cam_pose_clip)
        is_wat = np.asarray(dataset.is_water_scene)
        drop_mask = np.asarray(dataset.drop_frame_mask)
        in_boat = np.asarray(dataset.in_boat)
        sw_drift = np.asarray(dataset.sidewalk_drift)
        sdiv = np.asarray(dataset.shadow_div)
        sp = np.asarray(dataset.split_id)
        zero_anc = np.asarray(dataset.ego_speed_zero_anchor)
        has_k6 = np.asarray(dataset.has_k6_neg)
        is_human = np.asarray(dataset.is_human_demo)

        self.buckets: List[List[int]] = [[] for _ in range(7)]
        for ds_pos, gi in enumerate(v_idx.tolist()):
            if int(drop_mask[gi]) == 1 or int(sp[gi]) == 255:
                continue
            if int(is_human[gi]) == 1:
                self.buckets[0].append(ds_pos)
                continue
            d = int(dom[gi])
            is_v40_special = (d == 4) or (zero_anc[gi] > 0) or (has_k6[gi] > 0)
            ui_or_w = (
                (gs13[gi, 0] > 0)
                or (gs13[gi, 1] > 0)
                or (gs13[gi, 2] > 0)
                or (gs13[gi, 5] > 0)
                or (in_boat[gi] > 0)
                or (is_wat[gi] == 1 and d != 1)
            )
            hard_flag = (
                (is_cp[gi] > 0)
                or (has_risk[gi] > 0 and risk[gi] > 0)
                or (sw_drift[gi] > 0)
                or (float(sdiv[gi]) > 0.25)
                or (float(pw[gi]) >= 2.5)
            )
            if is_v40_special:
                self.buckets[1].append(ds_pos)
            elif ui_or_w:
                self.buckets[6].append(ds_pos)
            elif hard_flag:
                self.buckets[4].append(ds_pos)
            elif (qte[gi] > 0) or (gs13[gi, 4] > 0):
                self.buckets[5].append(ds_pos)
            elif d == 1:
                self.buckets[3].append(ds_pos)
            else:
                self.buckets[2].append(ds_pos)

        self.bucket_arrays = [np.asarray(b, dtype=np.int64) for b in self.buckets]
        non_empty = [a for a in self.bucket_arrays if len(a) > 0]
        self.all_active = np.concatenate(non_empty) if non_empty else np.arange(len(v_idx), dtype=np.int64)
        self.num_batches = max(1, int(samples_per_epoch) // max(1, self.batch_size))
        self.n_human = len(self.bucket_arrays[0])
        self.n_non_human = sum(len(self.bucket_arrays[bi]) for bi in range(1, 7))
        self.quotas: List[int] = [0] * 7
        self.set_human_weight(self.human_weight)

    def set_human_weight(self, weight: float) -> Dict[str, int]:
        """Set exact odds multiplier for Human Masterclass frames (`1.0` in Phase A, `3.5` in Phase B)."""
        self.human_weight = max(0.0, float(weight))
        if self.n_human > 0 and self.n_non_human > 0 and self.human_weight > 0.0:
            p_boost = (self.human_weight * self.n_human) / (self.human_weight * self.n_human + self.n_non_human)
            q_hum = int(round(self.batch_size * min(0.60, p_boost)))
            q_hum = max(1, min(self.batch_size - 1, q_hum))
        elif self.n_human > 0 and self.n_non_human == 0:
            q_hum = self.batch_size
        else:
            q_hum = 0

        rem_bs = self.batch_size - q_hum
        tot_r = sum(self.BASE_NON_HUMAN_RATIOS)
        raw = [(r / tot_r) * rem_bs for r in self.BASE_NON_HUMAN_RATIOS]
        other_counts = [int(math.floor(x)) for x in raw]
        left = rem_bs - sum(other_counts)
        for idx in sorted(range(6), key=lambda i: -(raw[i] - other_counts[i]))[:left]:
            other_counts[idx] += 1
        self.quotas = [q_hum] + other_counts
        return self.get_quotas()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = max(1, int(epoch))

    def get_quotas(self) -> Dict[str, int]:
        return {self.BUCKET_NAMES[i]: int(self.quotas[i]) for i in range(7)}

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 10007 * self.epoch)
        pools = []
        ptrs = []
        for bi in range(7):
            arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
            pools.append(arr[rng.permutation(len(arr))])
            ptrs.append(0)
        for _ in range(self.num_batches):
            batch: List[int] = []
            for bi, q in enumerate(self.quotas):
                if q <= 0:
                    continue
                pool = pools[bi]
                p = ptrs[bi]
                need = q
                while need > 0:
                    avail = len(pool) - p
                    if avail == 0:
                        arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
                        pool = arr[rng.permutation(len(arr))]
                        pools[bi] = pool
                        p = 0
                        avail = len(pool)
                    take = min(need, avail)
                    batch.extend(pool[p : p + take].tolist())
                    p += take
                    need -= take
                ptrs[bi] = p
            rng.shuffle(batch)
            yield batch


def _empty_ego_memory_info() -> Dict[str, Any]:
    return {
        "obj_mem_slots": np.zeros((OBJ_MEM_SLOTS, OBJ_MEM_DIM), dtype=np.float32),
        "obj_mem_mask": np.zeros((OBJ_MEM_SLOTS,), dtype=np.float32),
        "mem_bearing_gt": np.array([0.0, 1.0], dtype=np.float32),
        "mem_hit_gt": 0.0,
        "mem_is_oof": 0.0,
        "query_cls": -1,
        "mask_znow_box": None,
        "num_valid_slots": 0,
    }


def build_ego_memory_slots_fast_ram(
    i: int,
    ep_start_i: int,
    ts_sec: np.ndarray,
    yaw_cum: np.ndarray,
    boxes_arr: np.ndarray,
    student_u3: np.ndarray,
    z_mm,
    cam_pose: np.ndarray,
    is_train: bool = True,
    force_oof_curriculum: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """
    Zero-Disk-Depth 32-Slot Ego-Centric Object Memory Builder (100% faithful to V3 Tensor Contract):
      - Eliminates 24x random seeks per sample into 26 GB `teacher_depth_144x256.f16` on `pd-standard`!
      - Uses in-RAM `boxes_arr` (~50 MB) + in-RAM `student_u3` (VisionV31 L/C/R 3-band depth, ~4 MB)
        + RAM-resident `z_wm` (25.1 GiB hot inside 31.4 GiB RAM page cache!).
    """
    if rng is None:
        rng = np.random.default_rng()

    t_now = float(ts_sec[i])
    yaw_now = float(yaw_cum[i])
    horizon_sec = 10.0

    kf_rev = [i]
    last_t = t_now
    idx = i - 1
    while idx >= ep_start_i and len(kf_rev) < 24:
        tj = float(ts_sec[idx])
        if t_now - tj > horizon_sec:
            break
        if last_t - tj >= 0.35:
            kf_rev.append(idx)
            last_t = tj
        idx -= 1
    keyframes = list(reversed(kf_rev))

    active = []
    for j in keyframes:
        b_j = boxes_arr[j]
        valid_rows = [
            r for r in range(b_j.shape[0])
            if b_j[r, 5] >= 0.35 and not (b_j[r, 0] < 0.24 and b_j[r, 1] > 0.72)
        ]
        if not valid_rows:
            continue
        age_sec = max(0.0, t_now - float(ts_sec[j]))
        dpsi = yaw_now - float(yaw_cum[j])
        u3_j = student_u3[j]
        z_j = z_mm[j]
        cp_j = float(cam_pose[j, 0])

        for r in valid_rows[:3]:
            cx, cy, bw, bh, cls_f, conf = (
                float(b_j[r, 0]),
                float(b_j[r, 1]),
                float(b_j[r, 2]),
                float(b_j[r, 3]),
                float(b_j[r, 4]),
                float(b_j[r, 5]),
            )
            cls_id = int(np.clip(round(cls_f), 0, NUM_DET_CLASSES - 1))
            az_j = (cx - 0.5) * HFOV_RAD
            az_now = az_j - dpsi
            sin_az = math.sin(az_now)
            cos_az = math.cos(az_now)
            band = 0 if cx < 0.375 else (1 if cx < 0.625 else 2)
            d_norm = float(np.clip(u3_j[band], 0.0, 1.0))
            area_norm = float(np.clip(bw * bh, 0.0, 1.0))
            gy = int(np.clip(cy * (WM_H - 1), 0, WM_H - 1))
            gx = int(np.clip(cx * (WM_W - 1), 0, WM_W - 1))
            desc16 = np.asarray(z_j[:MATRYOSHKA_DESC_CH, gy, gx], dtype=np.float32)

            merged = False
            for sl in active:
                if sl["cls"] == cls_id:
                    cos_diff = sin_az * sl["sin_az"] + cos_az * sl["cos_az"]
                    if cos_diff >= NMS_ANGLE_COS and abs(d_norm - sl["depth"]) < NMS_DEPTH_THR:
                        dt_upd = max(0.1, sl["age"] - age_sec)
                        d_az = math.atan2(
                            sin_az * sl["cos_az"] - cos_az * sl["sin_az"],
                            max(-1.0, min(1.0, cos_diff)),
                        )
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
                    "cls": cls_id,
                    "sin_az": sin_az,
                    "cos_az": cos_az,
                    "depth": d_norm,
                    "area": area_norm,
                    "age": age_sec,
                    "first_age": age_sec,
                    "conf": conf,
                    "rel_vx": 0.0,
                    "rel_vy": 0.0,
                    "pitch": cp_j,
                    "desc16": desc16,
                    "last_box": (cx, cy, bw, bh),
                })
                if len(active) > OBJ_MEM_SLOTS:
                    active.pop(0)

    mem_slots = np.zeros((OBJ_MEM_SLOTS, OBJ_MEM_DIM), dtype=np.float32)
    mem_mask = np.zeros((OBJ_MEM_SLOTS,), dtype=np.float32)
    mem_bearing_gt = np.array([0.0, 1.0], dtype=np.float32)
    mem_hit_gt = 0.0
    mem_is_oof = 0.0
    query_cls = -1
    mask_znow_box = None

    if len(active) > 0:
        do_negative = (is_train and not force_oof_curriculum and rng.random() < 0.25)
        if do_negative:
            present_classes = {sl["cls"] for sl in active}
            absent_classes = [c for c in range(3) if c not in present_classes]
            query_cls = int(absent_classes[int(rng.integers(0, len(absent_classes)))]) if absent_classes else 3
            mem_hit_gt = 0.0
        else:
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
                target_sl = max(active, key=lambda s: s["conf"] * (1.0 - 0.35 * min(1.0, s["age"] / 10.0)))
                mem_is_oof = 1.0 if target_sl["cos_az"] < HALF_FOV_COS else 0.0

            query_cls = target_sl["cls"]
            if do_oof_curr and target_sl["age"] >= 1.5:
                active = [
                    sl for sl in active
                    if (sl is target_sl) or (sl["cls"] != query_cls) or (sl["age"] >= 1.5 and sl["cos_az"] < HALF_FOV_COS)
                ]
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


class V40WorldModelDataset(Dataset):
    """
    Zero-copy Multi-Shard V4.0 Dataset providing:
      - 8-frame causal history (`z_seq`, `a_hist`, `dt_seq`, `vm`) with mild Gaussian latent noise `sigma in [0.02, 0.04]`
      - 5-step boundary-masked closed-loop rollout targets (`roll_z_gt`, `roll_act`, `roll_dt`, `roll_flow_gt`,
        `roll_flow_valid`, `roll_valid`, `roll_img_144`) strictly respecting `ep_id`, `split_id`, `drop_frame_mask`!
      - Multi-modal V4.0 signals: `audio_feat8`, `has_audio`, `flow_yaw_rate`, `has_flow_yaw`, `is_human_demo`
      - `a_chunk_gt [4, 6]`, `a_chunk_pw [4]`, `k6_neg_act16`, `ego_speed_zero_anchor`, `skill_id_12`, `stage_done_gt`.
    """

    def __init__(
        self,
        shard_descriptors: Sequence[Dict[str, str]],
        bundle_dir: str = "",
        split: int = 0,
        z_noise_min: float = 0.02,
        z_noise_max: float = 0.04,
        skip_rgb: Optional[bool] = None,
        use_inram_depth_for_mem: bool = True,
    ):
        assert len(shard_descriptors) >= 1
        self.split = int(split)
        self.z_noise_min = float(z_noise_min)
        self.z_noise_max = float(z_noise_max)
        self.shard_descriptors = list(shard_descriptors)
        # RAM-Resident I/O Optimization (`#1237`):
        # - Training (`split == 0`) skips 158 GB `frames_288x512_rgb.u8` reads (GPU decodes 32.2 dB `z_gt` in <1.5 ms!),
        #   keeping all 25.1 GiB `z_wm` + 2.3 GiB `dis_flow` hot inside 31.4 GiB RAM!
        # - Validation (`split == 1`) & Gate E ALWAYS read real `frames_288x512_rgb.u8` ground-truth pixels!
        self.skip_rgb: bool = (self.split == 0) if skip_rgb is None else bool(skip_rgb)
        self.skip_ego_memory: bool = False
        self.skip_future_dynamics: bool = False
        self.active_phase: str = "A"
        self.active_roll_k: int = MAX_TRAIN_ROLL_K
        self.use_inram_depth_for_mem: bool = bool(use_inram_depth_for_mem)

        frames_list, z_list, dep_list, boxes_list = [], [], [], []
        rcx_list, hroad_list, flow_gt_list, flow_val_list = [], [], [], []
        u3_list, sp_gt_list, has_sp_list = [], [], []
        self._evict_file_paths: List[str] = []
        metas: List[Tuple[Dict[str, Any], int]] = []

        for sd in shard_descriptors:
            cdir = sd["cache_dir"]
            meta = dict(np.load(sd["meta_npz"], allow_pickle=True))
            n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
            metas.append((meta, n))

            fr_p = os.path.join(cdir, "frames_288x512_rgb.u8")
            dep_p = os.path.join(cdir, "teacher_depth_144x256.f16")
            self._evict_file_paths.extend([fr_p, dep_p])
            frames_list.append(np.memmap(fr_p, dtype=np.uint8, mode="r", shape=(n, IMG_H, IMG_W, 3)))
            z_list.append(np.memmap(sd["z_path"], dtype=np.float16, mode="r", shape=(n, WM_CH, WM_H, WM_W)))
            dep_list.append(np.memmap(dep_p, dtype=np.float16, mode="r", shape=(n, SEM_H, SEM_W)))
            # Preload compact boxes (~50 MB total across 357K frames) into RAM -> 0 disk seeks!
            boxes_mm = np.memmap(os.path.join(cdir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(n, 6, 6))
            boxes_list.append(np.array(boxes_mm, dtype=np.float32))
            rcx_list.append(np.fromfile(os.path.join(cdir, "teacher_road_cx.f32"), dtype=np.float32)[:n])
            hroad_list.append(np.fromfile(os.path.join(cdir, "teacher_has_road.u8"), dtype=np.uint8)[:n])
            flow_gt_list.append(np.memmap(sd["flow_path"], dtype=np.float16, mode="r", shape=(n, len(HORIZONS), 2, WM_H, WM_W)))
            flow_val_list.append(np.memmap(sd["flow_valid_path"], dtype=np.uint8, mode="r", shape=(n, len(HORIZONS))))

            dc = np.load(sd["dc_path"])
            assert int(dc["total_n"]) == n
            u3_list.append(dc["student_u3"].astype(np.float32))
            sp_gt_list.append(dc["ego_speed_gt"].astype(np.float32))
            has_sp_list.append(dc["has_speed_gt"].astype(np.uint8))

        self.frames = ConcatMemmapView(frames_list)
        self.z = ConcatMemmapView(z_list)
        self.dep = ConcatMemmapView(dep_list)
        self.boxes = np.concatenate(boxes_list, axis=0)
        self.flow_gt = ConcatMemmapView(flow_gt_list)
        self.flow_valid = ConcatMemmapView(flow_val_list)

        self.road_cx = np.concatenate(rcx_list, axis=0)
        self.has_road = np.concatenate(hroad_list, axis=0)
        self.student_u3 = np.concatenate(u3_list, axis=0)
        self.ego_speed_gt = np.concatenate(sp_gt_list, axis=0)
        self.has_speed_gt = np.concatenate(has_sp_list, axis=0)
        self.total_n = len(self.frames)

        # Concatenate metadata with strictly disjoint episode IDs across shards
        ep_parts = []
        ep_offset = 0
        for meta, n in metas:
            ep_a = meta["ep_id"].astype(np.int32)
            if ep_offset > 0:
                ep_a = ep_a + ep_offset
            ep_parts.append(ep_a)
            if n > 0:
                ep_offset = int(ep_a.max()) + 1000
        self.ep_id = np.concatenate(ep_parts, axis=0)

        def _cat_1d(key: str, dtype, default_val=0) -> np.ndarray:
            parts = []
            for meta, n in metas:
                if key in meta and len(meta[key]) == n:
                    parts.append(meta[key].astype(dtype))
                else:
                    parts.append(np.full((n,), default_val, dtype=dtype))
            return np.concatenate(parts, axis=0)

        def _cat_nd(key: str, dtype, tail_shape: Tuple[int, ...], default_val=0) -> np.ndarray:
            parts = []
            for meta, n in metas:
                if key in meta and len(meta[key]) == n:
                    parts.append(meta[key].astype(dtype))
                else:
                    parts.append(np.full((n,) + tail_shape, default_val, dtype=dtype))
            return np.concatenate(parts, axis=0)

        self.split_id = _cat_1d("split_id", np.uint8, 0)
        self.domain = _cat_1d("domain_id", np.uint8, 4)
        self.act16 = _cat_nd("act16", np.float32, (ACT_DIM,), 0.0)
        self.nav = _cat_1d("nav_hint", np.float32, 0.0)
        self.has_gps = _cat_1d("has_gps", np.uint8, 0)
        self.risk05 = _cat_1d("risk_05s", np.uint8, 0)
        self.risk_soft = np.concatenate(
            [
                meta["risk_score_clean"].astype(np.float32) if "risk_score_clean" in meta else meta["risk_05s"].astype(np.float32)
                for meta, _ in metas
            ],
            axis=0,
        )
        self.stuck = _cat_1d("stuck_flag", np.uint8, 0)
        self.ts = _cat_1d("ts_sec", np.float32, 0.0)
        self.state13 = _cat_nd("game_state13", np.uint8, (13,), 0)
        self.qte = _cat_1d("qte_cls", np.uint8, 0)
        self.has_action = _cat_1d("has_action", np.uint8, 1)
        self.has_buttons = _cat_1d("has_buttons", np.uint8, 1)
        self.has_risk_lbl = _cat_1d("has_risk_lbl", np.uint8, 0)
        self.has_stuck_lbl = _cat_1d("has_stuck_lbl", np.uint8, 0)
        self.cam_pose = _cat_nd("cam_pose", np.float32, (3,), 0.0)
        self.policy_weight = _cat_1d("policy_weight", np.float32, 1.0)
        self.tri_suppress = _cat_1d("tri_suppress", np.uint8, 0)
        self.is_cam_pose_clip = _cat_1d("is_cam_pose_clip", np.uint8, 0)
        self.is_water_scene = _cat_1d("is_water_scene", np.uint8, 0)
        self.drop_frame_mask = _cat_1d("drop_frame_mask", np.uint8, 0)
        self.in_boat = _cat_1d("in_boat", np.uint8, 0)
        self.sidewalk_drift = _cat_1d("sidewalk_drift", np.uint8, 0)
        self.shadow_div = _cat_1d("shadow_div", np.float32, 0.0)

        # V4.0 fields (gracefully default on legacy 125K base shard!)
        self.ego_speed_zero_anchor = _cat_1d("ego_speed_zero_anchor", np.uint8, 0)
        self.k6_neg_act16 = _cat_nd("k6_neg_act16", np.float32, (ACT_DIM,), 0.0)
        self.has_k6_neg = _cat_1d("has_k6_neg", np.uint8, 0)
        self.skill_id_12 = _cat_1d("skill_id_12", np.int8, -1)
        self.stage_done_verified = _cat_1d("stage_done_verified", np.float32, 0.0)
        self.has_stage_done_lbl = _cat_1d("has_stage_done_lbl", np.uint8, 0)
        self.audio_feat8 = _cat_nd("audio_feat8", np.float32, (AUDIO_FEAT_DIM,), 0.0)
        self.has_audio = _cat_1d("has_audio", np.uint8, 0)
        self.flow_yaw_rate = _cat_1d("flow_yaw_rate", np.float32, 0.0)
        self.has_flow_yaw = _cat_1d("has_flow_yaw", np.uint8, 0)
        self.is_human_demo = _cat_1d("is_human_demo", np.uint8, 0)

        self.yaw_cum, self.cam_spin_rate, self.ep_start = precompute_episode_kinematics(
            self.ep_id, self.split_id, self.ts, self.act16
        )
        self.intent_keys, self.intent_embs, self.key_to_i = load_intent_bank(
            bundle_dir, shard_descriptors[0]["cache_dir"], split=split
        )

        cand = np.where((self.split_id == split) & (self.has_action == 1) & (self.drop_frame_mask == 0))[0]
        self.valid_idx = [
            int(i)
            for i in cand
            if i >= 15
            and i + 6 < self.total_n
            and self.ep_id[i - 15] == self.ep_id[i]
            and self.ep_id[i + 6] == self.ep_id[i]
            and self.split_id[i - 15] == split
            and self.split_id[i + 6] == split
        ]
        if not self.valid_idx:
            self.valid_idx = [
                int(i)
                for i in cand
                if i >= 7
                and i + 3 < self.total_n
                and self.ep_id[i - 7] == self.ep_id[i]
                and self.ep_id[i + 3] == self.ep_id[i]
                and self.split_id[i - 7] == split
                and self.split_id[i + 3] == split
            ]

    def compute_btn_pos_weight(self) -> torch.Tensor:
        idx = np.asarray(self.valid_idx, dtype=np.int64)
        if len(idx) == 0:
            return torch.ones((NUM_BUTTONS,), dtype=torch.float32)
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
            if b[r, 5] >= 0.35 and int(round(b[r, 4])) == 0 and (b[r, 2] * b[r, 3]) > 0.08:
                return True
        return False

    def _heuristic_skill_id_12(self, i: int) -> int:
        sk = int(self.skill_id_12[i])
        if 0 <= sk < NUM_SKILLS_12:
            return sk
        if float(self.policy_weight[i]) <= 0.05:
            return -1
        if self.state13[i, 1] == 1:
            return 7
        if self.state13[i, 0] == 1:
            return 9
        if self.qte[i] == 1:
            return 2
        if self.qte[i] == 2:
            return 3
        if self.qte[i] == 3:
            return 4
        if self.state13[i, 3] == 1:
            return 0
        if self.state13[i, 4] == 1:
            return 1
        return -1

    def set_phase_mode(self, phase: str, rollout_k: int = MAX_TRAIN_ROLL_K) -> None:
        """
        Phase-aware zero-waste I/O routing (`#1237`):
          - Phase A (`train`): skip 24-seek `build_ego_memory_slots` (0.0 weight in Ph-A!) & skip 158 GB RGB reads!
          - Phase B (`train`): skip 158 GB RGB & future dynamics reads (frozen trunk!), run RAM-resident ego memory!
          - Validation (`split == 1`): ALWAYS reads real RGB + RAM-resident ego memory!
        """
        ph = phase.strip().upper()
        self.active_phase = ph
        self.active_roll_k = max(1, min(int(rollout_k), MAX_TRAIN_ROLL_K))
        if self.split == 0:
            self.skip_rgb = True
            self.skip_ego_memory = (ph == "A")
            self.skip_future_dynamics = (ph == "B")
        else:
            self.skip_rgb = False
            self.skip_ego_memory = False
            self.skip_future_dynamics = False

    def evict_frames_from_page_cache(self) -> None:
        """Tell Linux kernel to drop `frames` & `teacher_depth` from page cache so 25.1 GiB `z_wm` stays RAM-hot!"""
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        for p in self._evict_file_paths:
            if not os.path.isfile(p):
                continue
            try:
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

    def __len__(self) -> int:
        return len(self.valid_idx)

    def __getitem__(self, k: int) -> Dict[str, torch.Tensor]:
        i = self.valid_idx[k]
        rng = np.random.default_rng() if self.split == 0 else np.random.default_rng(1000003 + i)
        ep_s = int(self.ep_start[i])
        max_back = min(15, i - ep_s)

        if self.split == 0:
            u = rng.random()
            if u < 0.45:
                src_idxs = list(range(max(ep_s, i - 7), i + 1))
            elif u < 0.70 and max_back >= 14:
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
        vm = np.array(
            [0.0] * pad_n
            + [0.0 if (j != i and int(self.drop_frame_mask[j]) == 1) else 1.0 for j in src_idxs],
            dtype=np.float32,
        )

        # Single contiguous slice read of `z_wm` covering history + needed future steps (1 read instead of 14!)
        z_lo = int(full_idxs[0])
        z_hi = min(self.total_n - 1, i + (1 if self.skip_future_dynamics else 10))
        z_span = np.asarray(self.z[z_lo : z_hi + 1], dtype=np.float32)
        z_seq = np.stack([z_span[j - z_lo] for j in full_idxs], axis=0)
        z_now_clean = z_span[i - z_lo].copy()

        if self.skip_ego_memory:
            mem_info = _empty_ego_memory_info()
        elif self.use_inram_depth_for_mem:
            mem_info = build_ego_memory_slots_fast_ram(
                i=i,
                ep_start_i=ep_s,
                ts_sec=self.ts,
                yaw_cum=self.yaw_cum,
                boxes_arr=self.boxes,
                student_u3=self.student_u3,
                z_mm=self.z,
                cam_pose=self.cam_pose,
                is_train=(self.split == 0),
                rng=rng,
            )
        else:
            mem_info = build_ego_memory_slots(
                i=i,
                ep_start_i=ep_s,
                ts_sec=self.ts,
                yaw_cum=self.yaw_cum,
                boxes_mm=self.boxes,
                depth_mm=self.dep,
                z_mm=self.z,
                cam_pose=self.cam_pose,
                is_train=(self.split == 0),
                rng=rng,
            )

        if self.split == 0 and mem_info["mask_znow_box"] is not None:
            cx, cy, bw, bh = mem_info["mask_znow_box"]
            x0 = max(0, int((cx - 0.6 * bw) * WM_W))
            x1 = min(WM_W, max(x0 + 2, int((cx + 0.6 * bw) * WM_W)))
            y0 = max(0, int((cy - 0.6 * bh) * WM_H))
            y1 = min(WM_H, max(y0 + 2, int((cy + 0.6 * bh) * WM_H)))
            z_seq[-1, :, y0:y1, x0:x1] = 0.0

        # Mild Gaussian latent noise `sigma in [0.02, 0.04]` on input `z_seq` to cure exposure bias!
        if self.split == 0:
            if rng.random() < 0.75:
                sigma = float(rng.uniform(self.z_noise_min, self.z_noise_max))
                z_seq = z_seq + rng.normal(0.0, sigma, size=z_seq.shape).astype(np.float32)
            if rng.random() < 0.30:
                scale = rng.uniform(0.96, 1.04, size=(1, WM_CH, 1, 1)).astype(np.float32)
                z_seq = z_seq * scale
            z_seq = np.clip(z_seq, -4.0, 4.0)

        a_hist = (
            np.stack([
                self.act16[j - 1]
                if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j] and self.split_id[j - 1] == self.split_id[j])
                else np.zeros(ACT_DIM, dtype=np.float32)
                for j in full_idxs
            ]).astype(np.float32)
            * vm[:, None]
        )

        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)
        if dt_seq[0] <= 1e-4 and pad_n < 7:
            dt_seq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in full_idxs], dtype=np.float32)

        j_prev = full_idxs[-2]
        has_prev_d = bool(vm[-2] > 0.5 and j_prev < i and self.ep_id[j_prev] == self.ep_id[i])
        dt_last_d = float(dt_seq[-2]) if dt_seq[-2] > 1e-4 else 0.04
        depth_cue_clean = assemble_depth_cue_6d(
            self.student_u3[i], self.student_u3[j_prev], dt_last_d, has_prev=has_prev_d
        )
        depth_cue_in = depth_cue_clean.copy()
        if self.split == 0:
            depth_cue_in[:3] = np.clip(depth_cue_in[:3] + rng.normal(0.0, 0.012, size=3), 0.0, 1.0)
            depth_cue_in[3:] = np.clip(depth_cue_in[3:] + rng.normal(0.0, 0.020, size=3), -1.0, 1.0)

        zero_anc = float(self.ego_speed_zero_anchor[i])
        is_3d = self.state13[i, 0] == 0 and self.state13[i, 1] == 0 and self.state13[i, 2] == 0
        has_speed_lbl = 1.0 if (zero_anc > 0.5 or (is_3d and self.has_speed_gt[i] == 1 and has_prev_d)) else 0.0
        ego_speed_gt = 0.0 if zero_anc > 0.5 else float(self.ego_speed_gt[i])
        closing_rate_c_gt = 0.0 if zero_anc > 0.5 else float(depth_cue_clean[4])

        if self.split == 0:
            u_a = rng.random()
            if u_a < 0.20:
                a_hist[:-1] = 0.0
            elif u_a < 0.40:
                a_hist = np.clip(a_hist + rng.normal(0.0, 0.04, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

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

        # V4.0 H=4 Continuous Action Chunk targets (`[4, 6]`) + per-step policy weight (`[4]`)
        # Strictly breaks across `ep_id`, `split_id`, or `drop_frame_mask` boundaries!
        a_chunk_gt = np.zeros((ACTION_CHUNK_H, ACTION_CONT_DIM), dtype=np.float32)
        a_chunk_pw = np.zeros((ACTION_CHUNK_H,), dtype=np.float32)
        for h in range(ACTION_CHUNK_H):
            jh = i + h
            if (
                jh < self.total_n
                and self.ep_id[jh] == self.ep_id[i]
                and self.split_id[jh] == self.split_id[i]
                and self.drop_frame_mask[jh] == 0
            ):
                a_chunk_gt[h] = self.act16[jh, :ACTION_CONT_DIM]
                a_chunk_pw[h] = float(self.policy_weight[jh])
            else:
                break

        # Strictly boundary-masked 5-step Closed-Loop Autoregressive Rollout targets (`s = 0..4` -> `i+1..i+5`)
        roll_z_gt = np.zeros((MAX_TRAIN_ROLL_K, WM_CH, WM_H, WM_W), dtype=np.float32)
        roll_act = np.zeros((MAX_TRAIN_ROLL_K, ACT_DIM), dtype=np.float32)
        roll_dt = np.full((MAX_TRAIN_ROLL_K, 1), 0.04, dtype=np.float32)
        roll_flow_gt = np.zeros((MAX_TRAIN_ROLL_K, 2, WM_H, WM_W), dtype=np.float32)
        roll_flow_valid = np.zeros((MAX_TRAIN_ROLL_K,), dtype=np.float32)
        roll_valid = np.zeros((MAX_TRAIN_ROLL_K,), dtype=np.float32)

        if self.skip_rgb:
            img_now_144_t = torch.zeros((1,), dtype=torch.float32)
            img_next_144_t = torch.zeros((1,), dtype=torch.float32)
            img_next5_144_t = torch.zeros((1,), dtype=torch.float32)
            roll_img_144_t = torch.zeros((1,), dtype=torch.float32)
            has_rgb_gt_val = 0.0
            frames_span = None
        else:
            fr_hi = min(self.total_n, i + MAX_TRAIN_ROLL_K + 1)
            frames_span = np.asarray(self.frames[i:fr_hi], dtype=np.uint8)
            img_now_144 = cv2.resize(frames_span[0], (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            roll_img_144 = np.zeros((MAX_TRAIN_ROLL_K, SEM_H, SEM_W, 3), dtype=np.float32)
            last_valid_img = img_now_144
            has_rgb_gt_val = 1.0

        # Single contiguous flow_gt slice read when dynamics supervision is active
        if not self.skip_future_dynamics:
            fl_hi = min(self.total_n, i + MAX_TRAIN_ROLL_K)
            fl_span = np.asarray(self.flow_gt[i:fl_hi], dtype=np.float32)
            flv_span = np.asarray(self.flow_valid[i:fl_hi], dtype=np.uint8)
        else:
            fl_span = None
            flv_span = None

        chain_ok = True
        last_valid_z = z_now_clean
        for s in range(MAX_TRAIN_ROLL_K):
            j_cur = i + s
            j_nxt = i + s + 1
            if (
                chain_ok
                and j_nxt < self.total_n
                and self.ep_id[j_nxt] == self.ep_id[i]
                and self.split_id[j_nxt] == self.split_id[i]
                and self.drop_frame_mask[j_cur] == 0
                and self.drop_frame_mask[j_nxt] == 0
            ):
                dt_s = float(self.ts[j_nxt] - self.ts[j_cur])
                dt_s = float(np.clip(dt_s, 0.02, 0.35)) if dt_s > 1e-4 else 0.04
                z_s = z_span[j_nxt - z_lo] if j_nxt <= z_hi else last_valid_z
                roll_z_gt[s] = z_s
                roll_act[s] = self.act16[j_cur]
                roll_dt[s, 0] = dt_s
                if fl_span is not None and s < len(fl_span):
                    roll_flow_gt[s] = fl_span[s, 0]
                    roll_flow_valid[s] = float(flv_span[s, 0])
                roll_valid[s] = 1.0
                if not self.skip_rgb and frames_span is not None and (s + 1) < len(frames_span):
                    img_s = cv2.resize(frames_span[s + 1], (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    roll_img_144[s] = img_s
                    last_valid_img = img_s
                last_valid_z = z_s
            else:
                chain_ok = False
                roll_z_gt[s] = last_valid_z
                if not self.skip_rgb:
                    roll_img_144[s] = last_valid_img

        if not self.skip_rgb:
            img_now_144_t = torch.from_numpy(img_now_144).permute(2, 0, 1)
            img_next_144_t = torch.from_numpy(roll_img_144[0]).permute(2, 0, 1)
            img_next5_144_t = torch.from_numpy(roll_img_144[4]).permute(2, 0, 1)
            roll_img_144_t = torch.from_numpy(roll_img_144).permute(0, 3, 1, 2)

        z_next = roll_z_gt[0]
        dt_next = float(roll_dt[0, 0])

        if fl_span is not None and len(fl_span) > 0:
            fl1 = fl_span[0, 0]
            fl5 = fl_span[0, 1]
            fl10 = fl_span[0, 2]
            vf1 = float(flv_span[0, 0]) * float(roll_valid[0])
            vf5 = float(flv_span[0, 1]) * float(roll_valid[4])
            vf10 = float(flv_span[0, 2])
        else:
            fl1 = np.zeros((2, WM_H, WM_W), dtype=np.float32)
            fl5 = np.zeros((2, WM_H, WM_W), dtype=np.float32)
            fl10 = np.zeros((2, WM_H, WM_W), dtype=np.float32)
            vf1, vf5, vf10 = 0.0, 0.0, 0.0

        def _horizon_aux(k_step: int, is_v: float):
            j = i + k_step
            if (not self.skip_future_dynamics) and is_v > 0.5 and j <= z_hi:
                dt_k = float(self.ts[j] - self.ts[i])
                if dt_k <= 1e-4 or dt_k > 1.5:
                    dt_k = 0.04 * k_step
                dt_k = float(np.clip(dt_k, 0.04, 1.20))
                a_k = self.act16[i:j].mean(axis=0).astype(np.float32)
                z_k = z_span[j - z_lo]
                return z_k, a_k, dt_k
            return z_next.copy(), a_target.copy(), float(0.04 * k_step)

        z_next5, a_exec5, dt_next5 = _horizon_aux(5, vf5)
        z_next10, a_exec10, dt_next10 = _horizon_aux(10, vf10)

        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        for ti in range(5):
            fi = min(self.total_n - 1, i + 1 + ti)
            traj_gt[ti, 0] = float(np.clip(self.road_cx[fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        is_on_foot = self.state13[i, 4] == 1
        anti_climb = 1.0 if (is_on_foot and self.qte[i] == 0 and self._has_close_vehicle_box(i)) else 0.0

        if self.has_stage_done_lbl[i] == 1:
            stage_done_gt = float(self.stage_done_verified[i])
        else:
            prev4 = max(ep_s, i - 4)
            prev8 = max(ep_s, i - 8)
            entered_veh = self.state13[i, 3] == 1 and self.state13[prev8, 3] == 0
            cam_fixed = self.is_cam_pose_clip[i] == 1 and abs(float(self.cam_pose[i, 0])) < 0.25 and abs(float(self.cam_pose[prev4, 0])) > 0.45
            stage_done_gt = 1.0 if (entered_veh or cam_fixed) else 0.0

        skill_id = self._heuristic_skill_id_12(i)
        aud8 = self.audio_feat8[i].copy() if self.has_audio[i] == 1 else np.zeros((AUDIO_FEAT_DIM,), dtype=np.float32)
        # Drop audio randomly 25% in training so model never depends exclusively on audio!
        if self.split == 0 and self.has_audio[i] == 1 and rng.random() < 0.25:
            aud8[:] = 0.0

        return {
            "global_idx": torch.tensor(int(i), dtype=torch.long),
            "z_seq": torch.from_numpy(z_seq),
            "z_now_clean": torch.from_numpy(z_now_clean),
            "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq),
            "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_hint": torch.from_numpy(nav_hint4),
            "nav_raw": torch.tensor([nav_raw], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "depth_cue": torch.from_numpy(depth_cue_in),
            "audio_feat8": torch.from_numpy(aud8),
            "has_audio": torch.tensor([float(self.has_audio[i])], dtype=torch.float32),
            "flow_yaw_gt": torch.tensor([float(self.flow_yaw_rate[i])], dtype=torch.float32),
            "has_flow_yaw": torch.tensor([float(self.has_flow_yaw[i])], dtype=torch.float32),
            "is_human_demo": torch.tensor(float(self.is_human_demo[i]), dtype=torch.float32),
            "ego_speed_gt": torch.tensor([ego_speed_gt, closing_rate_c_gt], dtype=torch.float32),
            "has_speed_lbl": torch.tensor([has_speed_lbl], dtype=torch.float32),
            "ego_zero_anchor": torch.tensor([zero_anc], dtype=torch.float32),
            "obj_mem_slots": torch.from_numpy(mem_info["obj_mem_slots"]),
            "obj_mem_mask": torch.from_numpy(mem_info["obj_mem_mask"]),
            "mem_bearing_gt": torch.from_numpy(mem_info["mem_bearing_gt"]),
            "mem_hit_gt": torch.tensor([mem_info["mem_hit_gt"]], dtype=torch.float32),
            "mem_is_oof": torch.tensor([mem_info["mem_is_oof"]], dtype=torch.float32),
            "a_target": torch.from_numpy(a_target),
            "a_next": torch.from_numpy(a_next),
            "a_chunk_gt": torch.from_numpy(a_chunk_gt),
            "a_chunk_pw": torch.from_numpy(a_chunk_pw),
            "k6_neg_act16": torch.from_numpy(self.k6_neg_act16[i].copy()),
            "has_k6_neg": torch.tensor(float(self.has_k6_neg[i]), dtype=torch.float32),
            "skill_id_12": torch.tensor(int(skill_id), dtype=torch.long),
            "z_next": torch.from_numpy(z_next),
            "z_next5": torch.from_numpy(z_next5),
            "z_next10": torch.from_numpy(z_next10),
            "a_exec5": torch.from_numpy(a_exec5),
            "a_exec10": torch.from_numpy(a_exec10),
            "dt_next5": torch.tensor([dt_next5], dtype=torch.float32),
            "dt_next10": torch.tensor([dt_next10], dtype=torch.float32),
            "flow_gt_1f": torch.from_numpy(fl1),
            "flow_gt_5f": torch.from_numpy(fl5),
            "flow_gt_10f": torch.from_numpy(fl10),
            "valid_f1": torch.tensor([vf1], dtype=torch.float32),
            "valid_f5": torch.tensor([vf5], dtype=torch.float32),
            "valid_f10": torch.tensor([vf10], dtype=torch.float32),
            "roll_z_gt": torch.from_numpy(roll_z_gt),
            "roll_act": torch.from_numpy(roll_act),
            "roll_dt": torch.from_numpy(roll_dt),
            "roll_flow_gt": torch.from_numpy(roll_flow_gt),
            "roll_flow_valid": torch.from_numpy(roll_flow_valid),
            "roll_valid": torch.from_numpy(roll_valid),
            "has_rgb_gt": torch.tensor(has_rgb_gt_val, dtype=torch.float32),
            "roll_img_144": roll_img_144_t,
            "img_now_144": img_now_144_t,
            "img_next_144": img_next_144_t,
            "img_next5_144": img_next5_144_t,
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


def get_rollout_curriculum_k(ep: int, phase_a_epochs: int, max_k: int = MAX_TRAIN_ROLL_K) -> int:
    """
    User-Approved Closed-Loop Autoregressive Rollout Curriculum (`K = 1 -> 2 -> 4 -> 5`):
      - Default Phase A (`8` epochs): Ep 1-2 -> `K=1`, Ep 3-4 -> `K=2`, Ep 5-6 -> `K=4`, Ep 7-8 -> `K=5`.
      - Scales cleanly if `--phase-a-epochs` differs (e.g. smoke tests).
    """
    cap = max(1, min(int(max_k), MAX_TRAIN_ROLL_K))
    if phase_a_epochs <= 1:
        return cap
    if phase_a_epochs == 8:
        schedule = (1, 1, 2, 2, 4, 4, 5, 5)
        return min(cap, schedule[min(len(schedule) - 1, max(0, ep - 1))])
    frac = float(ep) / float(phase_a_epochs)
    if frac <= 0.25:
        return min(cap, 1)
    if frac <= 0.50:
        return min(cap, 2)
    if frac <= 0.75:
        return min(cap, 4)
    return cap


def build_opposite_action_sequences(
    roll_act: torch.Tensor,
    training: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct paired 5-step sustained `+a` and opposite `-a` action sequences `[B, 5, 16]`:
      - When real sequence has active steering (`|mean(LX)| >= 0.18`), `+a` = real sequence and
        `-a = flip_action_horizontal(+a)`.
      - When real sequence is nearly straight, synthesizes clean sustained steering probe
        (`LX = +u` vs `LX = -u`, `u in [0.55, 0.95]`, preserving cruise throttle `R2 >= 0.50`) so
        every batch exercises sharp 5-step left-vs-right counterfactual rollouts!
    """
    B, K, D = roll_act.shape
    dev = roll_act.device
    dt = roll_act.dtype
    a_plus = roll_act.clone()
    mean_lx = a_plus[:, :, 0].mean(dim=1).abs()
    straight_m = mean_lx < 0.18
    if bool(straight_m.any().item()):
        n_s = int(straight_m.sum().item())
        if training:
            mag = torch.empty((n_s, 1), device=dev, dtype=dt).uniform_(0.55, 0.95)
            sgn = torch.where(torch.rand((n_s, 1), device=dev) < 0.5, -1.0, 1.0).to(dt)
            lx_probe = (mag * sgn).expand(n_s, K)
        else:
            lx_probe = torch.full((n_s, K), 0.85, device=dev, dtype=dt)
        a_plus[straight_m, :, 0] = lx_probe
        a_plus[straight_m, :, 4] = a_plus[straight_m, :, 4].clamp(min=0.50, max=0.85)
        a_plus[straight_m, :, 5] = 0.0
    a_minus = flip_action_horizontal(a_plus)
    return a_plus, a_minus


def compute_k6_action_dpo_loss(
    act_cont_pred: torch.Tensor,
    act_btn_logits: torch.Tensor,
    a_pos_16: torch.Tensor,
    a_neg_16: torch.Tensor,
    dpo_mask: torch.Tensor,
    beta_dpo: float = 2.5,
    alpha_cont: float = 3.0,
    margin: float = 0.25,
) -> Tuple[torch.Tensor, float]:
    if float(dpo_mask.sum().item()) < 0.5:
        return torch.tensor(0.0, device=act_cont_pred.device), 1.0

    logp_cont_pos = -alpha_cont * (act_cont_pred - a_pos_16[:, :6]).abs().sum(dim=-1)
    logp_cont_neg = -alpha_cont * (act_cont_pred - a_neg_16[:, :6]).abs().sum(dim=-1)
    logp_btn_pos = -F.binary_cross_entropy_with_logits(act_btn_logits, a_pos_16[:, 6:16], reduction="none").sum(dim=-1)
    logp_btn_neg = -F.binary_cross_entropy_with_logits(act_btn_logits, a_neg_16[:, 6:16], reduction="none").sum(dim=-1)

    delta_logp = (logp_cont_pos + logp_btn_pos) - (logp_cont_neg + logp_btn_neg)
    per_sample = F.softplus(-beta_dpo * (delta_logp - margin))
    loss_dpo = (per_sample * dpo_mask).sum() / dpo_mask.sum().clamp_min(1.0)
    win_rate = float(((delta_logp > 0.0).float() * dpo_mask).sum().item() / max(1.0, float(dpo_mask.sum().item())))
    return loss_dpo, win_rate


def step_critics_phase_a(
    d_idm: InverseDynamicsDiscriminatorV40,
    d_idm_ema: InverseDynamicsDiscriminatorV40,
    opt_idm: torch.optim.Optimizer,
    d_real: SpectralNormLatentPatchCriticV40,
    opt_d_real: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    roll_z_fake_det: torch.Tensor,
    roll_valid: torch.Tensor,
    cf_z_plus_det: Optional[torch.Tensor],
    cf_z_minus_det: Optional[torch.Tensor],
    amp_dtype: torch.dtype,
    device_type: str,
    global_step: int,
) -> Dict[str, float]:
    """
    Update training-only critics on REAL pairs vs DETACHED fake rollouts:
      1. `D_IDM(z_0, z_{+5}) -> a_exec5[:6]` trained strictly on REAL valid 5-step transitions,
         then EMA-copied into frozen `d_idm_ema` (`decay -> 0.99`).
      2. `D_real(z_prev, z_curr)` Spectral-Norm Patch Critic trained via Hinge GAN loss on
         real consecutive transitions vs detached closed-loop & opposite-action rollouts!
    """
    z0_real = batch["z_now_clean"].detach()
    z5_real = batch["z_next5"].detach()
    vf5 = batch["valid_f5"].float().squeeze(-1)
    a5_gt = batch["a_exec5"][:, :ACTION_CONT_DIM].float()
    ax_w = torch.tensor([2.2, 0.8, 1.5, 0.8, 1.5, 1.5], device=z0_real.device, dtype=torch.float32)

    # 1. Update online D_IDM on REAL pairs + EMA shadow update
    idm_loss_val = 0.0
    if float(vf5.sum().item()) > 0.5:
        d_idm.train()
        opt_idm.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
            a5_pred = d_idm(z0_real, z5_real)
        per_s = (F.smooth_l1_loss(a5_pred.float(), a5_gt, beta=0.08, reduction="none") * ax_w).mean(dim=-1)
        l_idm = (per_s * vf5).sum() / vf5.sum().clamp_min(1.0)
        l_idm.backward()
        torch.nn.utils.clip_grad_norm_(d_idm.parameters(), 2.0)
        opt_idm.step()
        ema_decay = min(0.99, float(global_step + 1) / float(global_step + 10))
        update_ema_module(d_idm_ema, d_idm, decay=ema_decay)
        idm_loss_val = float(l_idm.item())

    # 2. Update Spectral-Norm Patch Realism Critic `D_real` via Hinge GAN loss
    d_real.train()
    for p in d_real.parameters():
        p.requires_grad_(True)
    opt_d_real.zero_grad(set_to_none=True)

    K = roll_z_fake_det.shape[1]
    real_prev_l, real_curr_l, fake_prev_l, fake_curr_l = [], [], [], []
    roll_z_gt = batch["roll_z_gt"].detach()
    for s in range(K):
        ms = roll_valid[:, s] > 0.5
        if bool(ms.any().item()):
            rp = z0_real[ms] if s == 0 else roll_z_gt[ms, s - 1]
            rc = roll_z_gt[ms, s]
            fp = z0_real[ms] if s == 0 else roll_z_fake_det[ms, s - 1]
            fc = roll_z_fake_det[ms, s]
            real_prev_l.append(rp)
            real_curr_l.append(rc)
            fake_prev_l.append(fp)
            fake_curr_l.append(fc)

    if cf_z_plus_det is not None and cf_z_minus_det is not None:
        b_cf = cf_z_plus_det.shape[0]
        z0_cf = z0_real[:b_cf]
        # Sample steps 0, 2, 4 of opposite-action rollouts as fake pairs so critic guards full 5-step realism
        for s_idx in (0, 2, 4):
            if s_idx < cf_z_plus_det.shape[1]:
                fp_p = z0_cf if s_idx == 0 else cf_z_plus_det[:, s_idx - 1]
                fp_m = z0_cf if s_idx == 0 else cf_z_minus_det[:, s_idx - 1]
                fake_prev_l.extend([fp_p, fp_m])
                fake_curr_l.extend([cf_z_plus_det[:, s_idx], cf_z_minus_det[:, s_idx]])

    d_real_loss_val = 0.0
    if real_prev_l and fake_prev_l:
        rp_cat = torch.cat(real_prev_l, dim=0)
        rc_cat = torch.cat(real_curr_l, dim=0)
        fp_cat = torch.cat(fake_prev_l, dim=0)
        fc_cat = torch.cat(fake_curr_l, dim=0)
        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
            lg_r, _ = d_real(rp_cat, rc_cat)
            lg_f, _ = d_real(fp_cat, fc_cat)
        l_d = F.relu(1.0 - lg_r.float()).mean() + F.relu(1.0 + lg_f.float()).mean()
        l_d.backward()
        torch.nn.utils.clip_grad_norm_(d_real.parameters(), 2.0)
        opt_d_real.step()
        d_real_loss_val = float(l_d.item())

    return {"d_idm_loss": idm_loss_val, "d_real_loss": d_real_loss_val}


def _compute_teacher_forced_targets(
    model: WorldModelV40_CausalFlow_ActionChunk,
    z_seq: torch.Tensor,
    a_hist: torch.Tensor,
    dt_seq: torch.Tensor,
    valid_mask: torch.Tensor,
    roll_z_gt: torch.Tensor,
    roll_act: torch.Tensor,
    roll_dt: torch.Tensor,
    roll_valid: Optional[torch.Tensor],
    steps_k: int,
    amp_dtype: torch.dtype,
    device_type: str,
) -> List[torch.Tensor]:
    """
    Compute detached Teacher-Forced 1-step latent predictions `[z_tf_1, ..., z_tf_{K-1}]`
    strictly from REAL sliding windows (feeding ground-truth `roll_z_gt[:, :s_i]`,
    `roll_act[:, :s_i]`, `roll_dt[:, :s_i]`, and `roll_valid[:, :s_i]`).

    Runs strictly under `model.eval()` + `torch.no_grad()` and restores exact per-module
    `.training` flags in `finally` so ZERO BatchNorm running stats / `num_batches_tracked`
    are polluted and ZERO Dropout noise corrupts the teacher-forced target!
    """
    K = int(steps_k)
    if K < 2:
        return []

    was_tr = model.training
    mod_train_states = [(m, m.training) for m in model.modules()]
    model.eval()
    z_tf_steps: List[torch.Tensor] = []
    try:
        with torch.no_grad():
            z_win = z_seq.detach()
            a_win = a_hist.detach()
            dt_win = dt_seq.detach()
            vm_win = valid_mask.detach()

            for s_i in range(1, K):
                z_push = roll_z_gt[:, s_i - 1].detach().to(dtype=z_win.dtype)
                a_push = roll_act[:, s_i - 1].detach().to(dtype=a_win.dtype)
                dt_push = roll_dt[:, s_i - 1].detach().to(dtype=dt_win.dtype)
                if dt_push.dim() == 1:
                    dt_push = dt_push.unsqueeze(-1)
                if roll_valid is not None:
                    vm_push = roll_valid[:, s_i - 1 : s_i].detach().to(dtype=vm_win.dtype)
                else:
                    vm_push = torch.ones_like(dt_push, dtype=vm_win.dtype)

                z_win = torch.cat([z_win[:, 1:], z_push.unsqueeze(1)], dim=1)
                a_win = torch.cat([a_win[:, 1:], a_push.unsqueeze(1)], dim=1)
                dt_win = torch.cat([(dt_win[:, 1:] + dt_push).clamp(max=2.0), torch.zeros_like(dt_push)], dim=1)
                vm_win = torch.cat([vm_win[:, 1:], vm_push], dim=1)

                a_k = roll_act[:, s_i].detach()
                dt_k = roll_dt[:, s_i].detach()
                if dt_k.dim() == 1:
                    dt_k = dt_k.unsqueeze(-1)

                with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                    rc, rs = compute_continuous_rope(dt_win, head_dim=model.head_dim)
                    h_now, _, _, z_now, z_vel, ego_sp = model.encode_exogenous_temporal(
                        z_win, a_win, dt_win, rc, rs, vm_win, audio_feat8=None
                    )
                    _, z_tf_s, _, _ = model.predict_future_flow_and_z_decomposed(
                        h_now=h_now,
                        z_now=z_now,
                        z_vel=z_vel,
                        a_exec=a_k,
                        dt_next=dt_k,
                        ego_speed=ego_sp,
                    )
                z_tf_steps.append(z_tf_s.detach())
    finally:
        if was_tr:
            model.train()
        for m, st in mod_train_states:
            m.train(st)

    return z_tf_steps


def compute_v40_wm_loss(
    model: WorldModelV40_CausalFlow_ActionChunk,
    shared_decoder: nn.Module,
    batch: Dict[str, torch.Tensor],
    btn_pw: torch.Tensor,
    grid_144: torch.Tensor,
    amp_dtype: torch.dtype,
    device_type: str,
    phase: str = "B",
    rollout_k: int = 1,
    d_idm_ema: Optional[InverseDynamicsDiscriminatorV40] = None,
    d_real: Optional[SpectralNormLatentPatchCriticV40] = None,
    adv_scale: float = 0.0,
    cf_batch_size: int = 8,
    tier2_risk_w: float = 4.0,
    run_rollout_and_cf: bool = True,
    return_preds: bool = False,
):
    B = batch["z_seq"].shape[0]
    dev = batch["z_seq"].device
    rope_cos, rope_sin = compute_continuous_rope(batch["dt_seq"], head_dim=model.head_dim)
    phase_u = phase.strip().upper()
    K = max(1, min(int(rollout_k), MAX_TRAIN_ROLL_K))

    # Track detached rollout tensors for Phase-A critic updates outside generator backward
    roll_z_det_for_critic: Optional[torch.Tensor] = None
    cf_z_plus_det_for_critic: Optional[torch.Tensor] = None
    cf_z_minus_det_for_critic: Optional[torch.Tensor] = None
    fast_phase_b = (phase_u == "B" and not return_preds)

    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        out = model(
            batch["z_seq"],
            batch["a_hist"],
            batch["dt_seq"],
            rope_cos,
            rope_sin,
            batch["vm"],
            batch["ivec"],
            batch["nav_hint"],
            batch["dt_next"],
            batch["obj_mem_slots"],
            batch["obj_mem_mask"],
            depth_cue=batch["depth_cue"],
            a_exec=batch["a_target"],
            audio_feat8=batch["audio_feat8"],
            return_aux=True,
        )
        pred_rgb_1 = None
        flow_5f = flow_10f = z_pred_5 = z_pred_10 = flow_iner_5f = df_act_5f = None
        df_sym_pos = df_sym_neg_flip = df_mirror_pred = None
        ro_real = None
        ro_rgb_steps: List[torch.Tensor] = []
        ro_plus = None
        ro_minus = None
        ro_mirror = None
        a_plus_5 = None
        a_minus_5 = None
        flow_5f_cf = None
        z_pred_5_cf = None

        if not fast_phase_b:
            pred_rgb_1 = shared_decoder(out["z_next_pred"])

            z_now = batch["z_seq"][:, -1]
            ego_sp = out["ego_speed"]
            flow_5f, z_pred_5, flow_iner_5f, df_act_5f = model.predict_future_flow_and_z_decomposed(
                out["h_now"], z_now, out["z_vel"], batch["a_exec5"], batch["dt_next5"], ego_speed=ego_sp
            )
            flow_10f, z_pred_10, _, _ = model.predict_future_flow_and_z_decomposed(
                out["h_now"], z_now, out["z_vel"], batch["a_exec10"], batch["dt_next10"], ego_speed=ego_sp
            )

            # Horizontal-Flip Symmetric Counterfactual Loss (`L_cf_sym`) + 2x Mirror Residual Flow
            z_now_det = z_now.detach()
            z_now_flip = torch.flip(z_now_det, dims=[-1])
            ego_sp_det = ego_sp.detach()
            dt5_use = batch["dt_next5"]

            if model.training:
                lx_mag = torch.empty((B,), device=dev, dtype=z_now.dtype).uniform_(0.55, 1.00)
            else:
                lx_mag = torch.full((B,), 0.85, device=dev, dtype=z_now.dtype)
            a_probe_pos = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
            a_probe_pos[:, 0] = lx_mag
            a_probe_pos[:, 4] = batch["a_exec5"][:, 4].clamp(0.35, 0.85)
            a_probe_neg = flip_action_horizontal(a_probe_pos)

            df_sym_pos = model.delta_flow_action(z_now_det, a_probe_pos, ego_sp_det, dt5_use)
            df_sym_neg_flip = model.delta_flow_action(z_now_flip, a_probe_neg, ego_sp_det, dt5_use)
            df_mirror_pred = model.delta_flow_action(
                z_now_flip, flip_action_horizontal(batch["a_exec5"]), ego_sp_det, dt5_use
            )

            if run_rollout_and_cf and phase_u == "A":
                # Step 0 is already computed cleanly in `out`, and for K >= 2 we slide the window closed-loop!
                if K >= 2:
                    ro_real = model.rollout_closed_loop(
                        z_seq=batch["z_seq"],
                        a_hist=batch["a_hist"],
                        dt_seq=batch["dt_seq"],
                        valid_mask=batch["vm"],
                        act_future_seq=batch["roll_act"][:, :K],
                        dt_future_seq=batch["roll_dt"][:, :K],
                        audio_feat8=batch["audio_feat8"],
                        rollout_noise_std=0.025 if model.training else 0.0,
                    )
                    roll_z_det_for_critic = ro_real["z_preds"].detach()
                    b_dec = max(1, B // 2)
                    for s_i in range(1, K):
                        ro_rgb_steps.append(shared_decoder(ro_real["z_preds"][:b_dec, s_i]))
                else:
                    roll_z_det_for_critic = out["z_next_pred"].detach().unsqueeze(1)

                # 5-Step Opposite-Action Counterfactual Rollout (`+a` vs `-a`) + Mirror Symmetry Pair
                b_cf = min(B, max(2, int(cf_batch_size)))
                a_plus_5, a_minus_5 = build_opposite_action_sequences(batch["roll_act"][:b_cf], training=model.training)
                dt_5_seq = batch["roll_dt"][:b_cf]

                ro_plus = model.rollout_closed_loop(
                    z_seq=batch["z_seq"][:b_cf],
                    a_hist=batch["a_hist"][:b_cf],
                    dt_seq=batch["dt_seq"][:b_cf],
                    valid_mask=batch["vm"][:b_cf],
                    act_future_seq=a_plus_5,
                    dt_future_seq=dt_5_seq,
                    audio_feat8=None,
                    rollout_noise_std=0.0,
                )
                ro_minus = model.rollout_closed_loop(
                    z_seq=batch["z_seq"][:b_cf],
                    a_hist=batch["a_hist"][:b_cf],
                    dt_seq=batch["dt_seq"][:b_cf],
                    valid_mask=batch["vm"][:b_cf],
                    act_future_seq=a_minus_5,
                    dt_future_seq=dt_5_seq,
                    audio_feat8=None,
                    rollout_noise_std=0.0,
                )
                cf_z_plus_det_for_critic = ro_plus["z_preds"].detach()
                cf_z_minus_det_for_critic = ro_minus["z_preds"].detach()

                # Horizontal-mirror 5-step symmetry rollout on subset `b_sym`
                b_sym = min(b_cf, 4)
                ro_mirror = model.rollout_closed_loop(
                    z_seq=torch.flip(batch["z_seq"][:b_sym].detach(), dims=[-1]),
                    a_hist=flip_action_horizontal(batch["a_hist"][:b_sym]),
                    dt_seq=batch["dt_seq"][:b_sym],
                    valid_mask=batch["vm"][:b_sym],
                    act_future_seq=a_minus_5[:b_sym],
                    dt_future_seq=dt_5_seq[:b_sym],
                    audio_feat8=None,
                    rollout_noise_std=0.0,
                )

                a_cf5 = make_counterfactual_action(batch["a_exec5"])
                flow_5f_cf, z_pred_5_cf, _, _ = model.predict_future_flow_and_z_decomposed(
                    out["h_now"], z_now, out["z_vel"], a_cf5, batch["dt_next5"], ego_speed=ego_sp
                )
            elif run_rollout_and_cf:
                # Phase B validation lightweight counterfactual check (physics trunk frozen!)
                a_cf5 = make_counterfactual_action(batch["a_exec5"])
                flow_5f_cf, z_pred_5_cf, _, _ = model.predict_future_flow_and_z_decomposed(
                    out["h_now"], z_now, out["z_vel"], a_cf5, batch["dt_next5"], ego_speed=ego_sp
                )

    # =========================================================================
    # ALL LOSSES COMPUTED IN FP32 OUTSIDE AUTOCAST!
    # =========================================================================
    a_gt = batch["a_target"].float()
    pw = batch["policy_weight"].float().clamp(0.0, 5.0)
    pw_sum = pw.sum().clamp_min(1.0)
    rm_lbl = batch["has_risk_lbl"].float()
    sm_lbl = batch["has_stuck_lbl"].float()

    # 1. H=4 Continuous Action Chunking + Buttons + K6 Action-DPO
    act_chunk_p = out["act_chunk"].float()
    act_chunk_g = batch["a_chunk_gt"].float()
    act_chunk_w = batch["a_chunk_pw"].float().clamp(0.0, 5.0)
    step_decays = (1.0, 0.75, 0.55, 0.40)
    l_act_steps = []
    for h_idx in range(ACTION_CHUNK_H):
        p_h = act_chunk_p[:, h_idx, :]
        g_h = act_chunk_g[:, h_idx, :]
        w_h = act_chunk_w[:, h_idx]
        l_sl = polar_stick_loss_per_sample(p_h[:, 0:2], g_h[:, 0:2])
        l_sr = polar_stick_loss_per_sample(p_h[:, 2:4], g_h[:, 2:4])
        l_tr = F.smooth_l1_loss(p_h[:, 4:6], g_h[:, 4:6], reduction="none").mean(dim=-1)
        cp_ry = batch["is_cam_pose_clip"].float() * (w_h > 0.1).float()
        l_ry = F.smooth_l1_loss(p_h[:, 3], g_h[:, 3], beta=0.08, reduction="none") * cp_ry
        step_loss = ((0.45 * l_sl + 0.25 * l_sr + 0.30 * l_tr + 0.60 * l_ry) * w_h).sum() / w_h.sum().clamp_min(1.0)
        l_act_steps.append(step_decays[h_idx] * step_loss)
    l_act_chunk = sum(l_act_steps) / sum(step_decays)

    act_c = out["act_cont"].float()
    act_lv = out["act_logvar"].float()
    sq_err = (act_c.detach() - a_gt[:, :6]).pow(2)
    l_conf = (0.5 * (torch.exp(-act_lv) * sq_err + act_lv).mean(dim=-1) * pw).sum() / pw_sum

    bm = batch["has_buttons"].float() * pw
    bce_btn = focal_bce_smooth(out["act_btn_logits"].float(), a_gt[:, 6:16], pos_weight=btn_pw, gamma=1.5, eps=0.04)
    l_btn = (bce_btn.mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)

    tri_sup = batch["tri_suppress"].float()
    l_tri_sup = (
        (F.binary_cross_entropy_with_logits(out["act_btn_logits"].float()[:, BTN_IDX_TRIANGLE], torch.zeros_like(tri_sup), reduction="none") * tri_sup).sum()
        / tri_sup.sum().clamp_min(1.0)
        if float(tri_sup.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )
    anti_cl = batch["anti_climb"].float()
    l_anti_climb = (
        (F.binary_cross_entropy_with_logits(out["act_btn_logits"].float()[:, BTN_IDX_SQUARE], torch.zeros_like(anti_cl), reduction="none") * anti_cl).sum()
        / anti_cl.sum().clamp_min(1.0)
        if float(anti_cl.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )

    dpo_m = batch["has_k6_neg"].float() * (pw > 0.05).float()
    l_k6_dpo, dpo_win = compute_k6_action_dpo_loss(
        act_c, out["act_btn_logits"].float(), a_gt, batch["k6_neg_act16"].float(), dpo_m
    )

    # 2. Pure-Physics 11D Risk + Zero-Anchored Speedometer + Flow Yaw Rate Auxiliary Head
    risk_soft = batch["risk_soft"].float().clamp(0.0, 1.0)
    risk_bce = F.binary_cross_entropy_with_logits(out["risk_05s_logit"].float(), risk_soft, reduction="none")
    t2_extra = max(0.0, float(tier2_risk_w) - 2.5)
    risk_w = 1.0 + 1.5 * (risk_soft > 0.35).float() + t2_extra * (risk_soft > 0.80).float()
    l_risk = (risk_bce * risk_w * rm_lbl).sum() / rm_lbl.sum().clamp_min(1.0)

    sp_m = batch["has_speed_lbl"].float()
    sp_p = out["ego_speed"].float()
    sp_g = batch["ego_speed_gt"].float()
    l_ego_speed = (
        (
            F.smooth_l1_loss(sp_p[:, 0:1], sp_g[:, 0:1], beta=0.04, reduction="none")
            + 0.7 * F.smooth_l1_loss(sp_p[:, 1:2], sp_g[:, 1:2], beta=0.06, reduction="none")
        )
        * sp_m
    ).sum() / sp_m.sum().clamp_min(1.0)

    zero_anc_m = batch["ego_zero_anchor"].float()
    l_zero_spd = (
        ((sp_p[:, 0:1].abs() + 0.5 * sp_p[:, 1:2].abs()) * zero_anc_m).sum() / zero_anc_m.sum().clamp_min(1.0)
        if float(zero_anc_m.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )

    yaw_m = batch["has_flow_yaw"].float()
    l_flow_yaw = (
        (F.smooth_l1_loss(out["flow_yaw_rate"].float(), batch["flow_yaw_gt"].float(), beta=0.08, reduction="none") * yaw_m).sum()
        / yaw_m.sum().clamp_min(1.0)
        if float(yaw_m.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )

    # 3. Stuck, Trajectory, Road Center, 32-Slot Memory, 12-SF Skill Router & Calibrated Stage-Done
    l_stuck_raw = focal_bce_smooth(
        out["stuck_logit"].float(),
        batch["stuck"].float(),
        pos_weight=torch.tensor([3.0], device=dev),
        gamma=1.5,
        eps=0.04,
    )
    l_stuck = (l_stuck_raw * sm_lbl).sum() / sm_lbl.sum().clamp_min(1.0)

    traj_m = (batch["in_veh"] * batch["has_road"]).float()
    l_traj = (
        F.smooth_l1_loss(out["traj5"].float(), batch["traj_gt"].float(), reduction="none").mean(dim=(1, 2))
        * traj_m.squeeze(-1)
    ).sum() / traj_m.sum().clamp_min(1.0)

    straight_mask = (
        batch["in_veh"].float()
        * batch["has_road"].float()
        * (batch["nav_raw"].abs() < 0.15).float()
        * (a_gt[:, 0:1].abs() < 0.25).float()
        * (1.0 - risk_soft * rm_lbl).clamp(0.0, 1.0)
        * (pw.unsqueeze(-1) > 0.1).float()
    )
    l_road = (((act_c[:, 0:1] - batch["road_cx"].float() * 0.65) ** 2) * straight_mask).sum() / straight_mask.sum().clamp_min(1.0)

    mem_hit_gt = batch["mem_hit_gt"].float()
    l_mem_hit = F.binary_cross_entropy_with_logits(out["mem_hit_logit"].float(), mem_hit_gt)
    cos_b = (out["mem_target_bearing"].float() * batch["mem_bearing_gt"].float()).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    oof_w = (1.0 + 0.5 * batch["mem_is_oof"].float()) * mem_hit_gt
    l_mem_ang = ((1.0 - cos_b) * oof_w).sum() / oof_w.sum().clamp_min(1.0)

    l_stage_done = F.binary_cross_entropy_with_logits(
        out["stage_done_logit"].float(),
        batch["stage_done_gt"].float(),
        pos_weight=torch.tensor([6.0], device=dev),
    )
    sk_ids = batch["skill_id_12"]
    sk_valid = sk_ids >= 0
    l_skill = (
        F.cross_entropy(out["skill_logits"].float()[sk_valid], sk_ids[sk_valid], label_smoothing=0.05)
        if bool(sk_valid.any().item())
        else torch.tensor(0.0, device=dev)
    )

    # Fast Phase-B Training Return: ENTIRE Physics/Risk trunk is STRICTLY FROZEN (`0.000000` drift!).
    # Skips all zero-weight flow/RGB/decoder/critic computations -> ~3x faster GPU step in Phase B!
    if fast_phase_b:
        loss = (
            2.80 * l_act_chunk
            + 0.18 * l_conf
            + 1.35 * l_k6_dpo
            + 1.00 * l_btn
            + 4.0 * l_tri_sup
            + 3.0 * l_anti_climb
            + 0.45 * l_stuck
            + 0.70 * l_traj
            + 0.75 * l_road
            + 1.20 * l_mem_ang
            + 0.80 * l_mem_hit
            + 0.60 * l_skill
            + 0.50 * l_stage_done
        )
        logs = {
            "loss": float(loss.item()),
            "act_chunk": float(l_act_chunk.item()),
            "k6_dpo": float(l_k6_dpo.item()),
            "dpo_win": dpo_win,
            "btn": float(l_btn.item()),
            "skill": float(l_skill.item()),
            "stage_done": float(l_stage_done.item()),
            "risk": float(l_risk.item()),
            "ego_speed": float(l_ego_speed.item()),
            "zero_spd": float(l_zero_spd.item()),
            "flow_yaw": float(l_flow_yaw.item()),
            "flow_1": 0.0,
            "flow_5": 0.0,
            "flow_10": 0.0,
            "ar_lat": 0.0,
            "ar_flow": 0.0,
            "ar_px": 0.0,
            "ar_tf_e1": 0.0,
            "ar_drift": 0.0,
            "ar_w_pred": 0.0,
            "opp5_sep": 0.0,
            "opp5_lat_div": 0.0,
            "cf5_sym": 0.0,
            "idm_gen": 0.0,
            "idm_acc_sep": 0.0,
            "gan_real": 0.0,
            "gan_fm": 0.0,
            "cf_sym": 0.0,
            "cf_mirror_gt": 0.0,
            "warp_1": 0.0,
            "warp_5": 0.0,
            "dyn_lat": 0.0,
            "cf5_win": 0.0,
            "cf5_flow_delta": 0.0,
            "psnr_pred": 0.0,
            "psnr_copy": 0.0,
        }
        critic_payload = {
            "roll_z_det": None,
            "cf_z_plus_det": None,
            "cf_z_minus_det": None,
        }
        return loss, logs, critic_payload

    # 4. Direct Multi-Horizon Flow + Photometric Warp + Horizontal-Flip Symmetry (`L_cf_sym`)
    f1_p = out["flow_1f"].float()
    f5_p = flow_5f.float()
    f10_p = flow_10f.float()
    vf1 = batch["valid_f1"].float().squeeze(-1)
    vf5 = batch["valid_f5"].float().squeeze(-1)
    vf10 = batch["valid_f10"].float().squeeze(-1)

    l_flow_1 = (F.smooth_l1_loss(f1_p, batch["flow_gt_1f"].float(), beta=0.02, reduction="none").mean(dim=(1, 2, 3)) * vf1).sum() / vf1.sum().clamp_min(1.0)
    l_flow_5 = (F.smooth_l1_loss(f5_p, batch["flow_gt_5f"].float(), beta=0.04, reduction="none").mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0)
    l_flow_10 = (F.smooth_l1_loss(f10_p, batch["flow_gt_10f"].float(), beta=0.06, reduction="none").mean(dim=(1, 2, 3)) * vf10).sum() / vf10.sum().clamp_min(1.0)
    l_flow_tv = tv_smooth_loss(f1_p) + 0.7 * tv_smooth_loss(f5_p) + 0.5 * tv_smooth_loss(f10_p)

    df_pos_f = df_sym_pos.float()
    df_neg_fl_f = df_sym_neg_flip.float()
    l_cf_sym = F.smooth_l1_loss(df_neg_fl_f[:, 0], -torch.flip(df_pos_f[:, 0], dims=[-1]), beta=0.008) + 0.4 * F.smooth_l1_loss(
        df_neg_fl_f[:, 1], torch.flip(df_pos_f[:, 1], dims=[-1]), beta=0.008
    )

    emp_act_res_5 = (batch["flow_gt_5f"].float() - flow_iner_5f.detach().float()).clamp(-1.2, 1.2)
    emp_mirror_5 = torch.stack(
        [-torch.flip(emp_act_res_5[:, 0], dims=[-1]), torch.flip(emp_act_res_5[:, 1], dims=[-1])],
        dim=1,
    )
    l_cf_mirror_gt = (
        F.smooth_l1_loss(df_mirror_pred.float(), emp_mirror_5, beta=0.03, reduction="none").mean(dim=(1, 2, 3)) * vf5
    ).sum() / vf5.sum().clamp_min(1.0)
    l_act_res_5 = (
        F.smooth_l1_loss(df_act_5f.float(), emp_act_res_5, beta=0.03, reduction="none").mean(dim=(1, 2, 3)) * vf5
    ).sum() / vf5.sum().clamp_min(1.0)

    # Zero-Disk-RGB Training Target: when `has_rgb_gt == 0` (RAM-resident Phase A training),
    # decode ground-truth `z_gt` on GPU via frozen 32.2 dB `shared_decoder` (<1.5 ms on L4!)
    # instead of thrashing 158 GB off `pd-standard`! Validation & Gate E ALWAYS use real RGB!
    has_rgb_gt = bool(batch.get("has_rgb_gt", torch.ones((1,), device=dev)).float().mean().item() > 0.5)
    if has_rgb_gt:
        now_144 = batch["img_now_144"].float()
        gt_144 = batch["img_next_144"].float()
        gt5_144 = batch["img_next5_144"].float()
    else:
        with torch.no_grad():
            with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                z_dec_cat = torch.cat([batch["z_now_clean"], batch["z_next"], batch["z_next5"]], dim=0)
                rgb_dec_cat = shared_decoder(z_dec_cat).float().clamp(0.0, 1.0)
            now_144, gt_144, gt5_144 = rgb_dec_cat.chunk(3, dim=0)
    warp_rgb_1 = warp_with_norm_flow(now_144, f1_p, base_grid=grid_144)
    warp_rgb_5 = warp_with_norm_flow(now_144, f5_p, base_grid=grid_144)
    l_warp_1 = ((warp_rgb_1 - gt_144).abs().mean(dim=(1, 2, 3)) * vf1).sum() / vf1.sum().clamp_min(1.0) + 0.4 * ms_grad_loss(
        warp_rgb_1 * vf1.reshape(-1, 1, 1, 1), gt_144 * vf1.reshape(-1, 1, 1, 1), 2
    )
    l_warp_5 = ((warp_rgb_5 - gt5_144).abs().mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0) + 0.3 * ms_grad_loss(
        warp_rgb_5 * vf5.reshape(-1, 1, 1, 1), gt5_144 * vf5.reshape(-1, 1, 1, 1), 2
    )

    z_next_p = out["z_next_pred"].float()
    z_next_g = batch["z_next"].float()
    rv0 = batch["roll_valid"][:, 0].float()
    l_dyn_lat = (F.smooth_l1_loss(z_next_p, z_next_g, beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * rv0).sum() / rv0.sum().clamp_min(1.0)
    rv0_b = rv0 > 0.5
    l_dyn_px = (
        pixel_manifold_loss(pred_rgb_1.float()[rv0_b], gt_144[rv0_b], mse_w=25.0, l1_w=4.0, grad_w=2.0)
        if bool(rv0_b.any().item())
        else torch.tensor(0.0, device=dev)
    )
    l_lat_5 = (F.smooth_l1_loss(z_pred_5.float(), batch["z_next5"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0)
    l_lat_10 = (F.smooth_l1_loss(z_pred_10.float(), batch["z_next10"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * vf10).sum() / vf10.sum().clamp_min(1.0)

    # 5. Multi-Step Closed-Loop Autoregressive Rollout Loss (`k = 2..K`, strictly boundary-masked!)
    #    Uses Teacher-Forced Self-Consistency (`z_tf_s` under `eval()+no_grad()`) + Predictability Weighting
    #    `w_pred = exp(-2.5 * e_1).clamp(0.25, 1.0)` so irreducible spawns/crashes don't blur sharp dynamics!
    l_ar_lat = torch.tensor(0.0, device=dev)
    l_ar_flow = torch.tensor(0.0, device=dev)
    l_ar_px = torch.tensor(0.0, device=dev)
    ar_tf_e1 = 0.0
    ar_drift = 0.0
    ar_w_pred = 0.0
    if ro_real is not None and K >= 2:
        roll_z_gt = batch["roll_z_gt"].float()
        roll_fl_gt = batch["roll_flow_gt"].float()
        roll_fl_v = batch["roll_flow_valid"].float()
        roll_v = batch["roll_valid"].float()
        if has_rgb_gt:
            roll_img_gt = batch["roll_img_144"].float()
        else:
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                    z_rem = batch["roll_z_gt"][:, 1:K].reshape(-1, WM_CH, WM_H, WM_W)
                    dec_rem = shared_decoder(z_rem).float().clamp(0.0, 1.0).reshape(B, K - 1, 3, SEM_H, SEM_W)
                roll_img_gt = torch.cat([gt_144.unsqueeze(1), dec_rem], dim=1)
        b_dec = ro_rgb_steps[0].shape[0] if ro_rgb_steps else max(1, B // 2)

        # Detached Teacher-Forced 1-step targets `[z_tf_1..z_tf_{K-1}]` from REAL sliding windows (0 BN/Dropout pollution!)
        z_tf_steps = _compute_teacher_forced_targets(
            model=model,
            z_seq=batch["z_seq"],
            a_hist=batch["a_hist"],
            dt_seq=batch["dt_seq"],
            valid_mask=batch["vm"],
            roll_z_gt=batch["roll_z_gt"],
            roll_act=batch["roll_act"],
            roll_dt=batch["roll_dt"],
            roll_valid=batch["roll_valid"],
            steps_k=K,
            amp_dtype=amp_dtype,
            device_type=device_type,
        )

        ar_lat_sum, ar_fl_sum, ar_px_sum = [], [], []
        ar_tf_e1_list, ar_drift_list, ar_w_pred_list = [], [], []
        for s_i in range(1, K):
            vm_s = roll_v[:, s_i]
            vm_denom = vm_s.sum().clamp_min(1.0)
            fl_m_s = roll_fl_v[:, s_i]
            zp_s = ro_real["z_preds"][:, s_i].float()
            zg_s = roll_z_gt[:, s_i]
            z_tf_s = z_tf_steps[s_i - 1].float().detach()
            fp_s = ro_real["flows"][:, s_i].float()
            fg_s = roll_fl_gt[:, s_i]

            l1_s = F.smooth_l1_loss(zp_s, zg_s, beta=0.1, reduction="none").mean(dim=(1, 2, 3))
            cos_s = 1.0 - F.cosine_similarity(zp_s.flatten(1), zg_s.flatten(1), dim=1)
            e_1 = (z_tf_s - zg_s).abs().mean(dim=(1, 2, 3)).detach()
            w_pred = torch.exp(-2.5 * e_1).clamp(0.25, 1.0).detach()
            l_ar_gt_s = ((l1_s + 0.35 * cos_s) * w_pred * vm_s).sum() / vm_denom

            l_sc_l1 = F.smooth_l1_loss(zp_s, z_tf_s, beta=0.1, reduction="none").mean(dim=(1, 2, 3))
            l_sc_cos = 1.0 - F.cosine_similarity(zp_s.flatten(1), z_tf_s.flatten(1), dim=1)
            l_ar_sc_s = ((l_sc_l1 + 0.35 * l_sc_cos) * vm_s).sum() / vm_denom
            ar_lat_sum.append(l_ar_gt_s + 0.45 * l_ar_sc_s)

            drift_s = (zp_s.detach() - z_tf_s).abs().mean(dim=(1, 2, 3))
            ar_tf_e1_list.append(float((e_1 * vm_s).sum().item() / float(vm_denom.item())))
            ar_drift_list.append(float((drift_s * vm_s).sum().item() / float(vm_denom.item())))
            ar_w_pred_list.append(float((w_pred * vm_s).sum().item() / float(vm_denom.item())))

            fl_l1 = F.smooth_l1_loss(fp_s, fg_s, beta=0.025, reduction="none").mean(dim=(1, 2, 3))
            w_prev = roll_img_gt[:, s_i - 1]
            w_pred_img = warp_with_norm_flow(w_prev, fp_s, base_grid=grid_144)
            w_l1 = (w_pred_img - roll_img_gt[:, s_i]).abs().mean(dim=(1, 2, 3))
            ar_fl_sum.append(((fl_l1 + 0.12 * w_l1) * fl_m_s).sum() / fl_m_s.sum().clamp_min(1.0))

            if s_i - 1 < len(ro_rgb_steps):
                vm_d_b = vm_s[:b_dec] > 0.5
                if bool(vm_d_b.any().item()):
                    px_s = pixel_manifold_loss(
                        ro_rgb_steps[s_i - 1].float()[vm_d_b],
                        roll_img_gt[:b_dec, s_i][vm_d_b],
                        mse_w=14.0, l1_w=2.5, grad_w=1.0,
                    )
                    ar_px_sum.append(px_s)

        l_ar_lat = sum(ar_lat_sum) / max(1, len(ar_lat_sum))
        l_ar_flow = sum(ar_fl_sum) / max(1, len(ar_fl_sum))
        ar_tf_e1 = float(sum(ar_tf_e1_list) / max(1, len(ar_tf_e1_list)))
        ar_drift = float(sum(ar_drift_list) / max(1, len(ar_drift_list)))
        ar_w_pred = float(sum(ar_w_pred_list) / max(1, len(ar_w_pred_list)))
        if ar_px_sum:
            l_ar_px = sum(ar_px_sum) / len(ar_px_sum)

    # 6. 5-Step Opposite-Action Rollout (`+a` vs `-a`) + Mirror Symmetry + EMA D_IDM + Spectral-Norm D_real!
    l_opp5_sep = torch.tensor(0.0, device=dev)
    l_cf5_mirror_sym = torch.tensor(0.0, device=dev)
    l_idm_gen = torch.tensor(0.0, device=dev)
    l_gan_real = torch.tensor(0.0, device=dev)
    l_gan_fm = torch.tensor(0.0, device=dev)
    opp5_lat_div = 0.0
    idm_acc_sep = 0.0

    if ro_plus is not None and ro_minus is not None and a_plus_5 is not None and a_minus_5 is not None:
        b_cf = ro_plus["z_preds"].shape[0]
        zp5 = ro_plus["z_preds"][:, -1].float()
        zm5 = ro_minus["z_preds"][:, -1].float()
        fp5_seq = ro_plus["flows"].float()
        fm5_seq = ro_minus["flows"].float()

        lat_d = (zp5 - zm5).abs().mean(dim=(1, 2, 3))
        fl_d = (fp5_seq - fm5_seq).abs().mean(dim=(1, 2, 3, 4))
        opp5_lat_div = float(lat_d.mean().item())
        mov_w = torch.where(batch["ego_zero_anchor"][:b_cf].squeeze(-1).float() > 0.5, 0.2, 1.0)
        l_opp5_sep = ((F.relu(0.06 - lat_d) + 2.0 * F.relu(0.03 - fl_d)) * mov_w).sum() / mov_w.sum().clamp_min(1.0)

        if ro_mirror is not None:
            b_sym = ro_mirror["flows"].shape[0]
            fm_u = ro_mirror["flows"][:, :, 0].float()
            fm_v = ro_mirror["flows"][:, :, 1].float()
            l_cf5_mirror_sym = (
                F.smooth_l1_loss(fm_u, -torch.flip(fp5_seq[:b_sym, :, 0], dims=[-1]), beta=0.01)
                + 0.4 * F.smooth_l1_loss(fm_v, torch.flip(fp5_seq[:b_sym, :, 1], dims=[-1]), beta=0.01)
            )

        # Frozen EMA Inverse-Dynamics Discriminator (`D_IDM`) Supervision on 5-step `+a` vs `-a` rollouts!
        if d_idm_ema is not None:
            d_idm_ema.eval()
            z0_cf = batch["z_now_clean"][:b_cf].detach()
            ap_mean = a_plus_5[:, :, :ACTION_CONT_DIM].mean(dim=1).float()
            am_mean = a_minus_5[:, :, :ACTION_CONT_DIM].mean(dim=1).float()
            with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                ah_plus = d_idm_ema(z0_cf, ro_plus["z_preds"][:, -1])
                ah_minus = d_idm_ema(z0_cf, ro_minus["z_preds"][:, -1])
            ax_w = torch.tensor([2.2, 0.6, 1.4, 0.6, 1.4, 1.4], device=dev, dtype=torch.float32)
            ep_p = (F.smooth_l1_loss(ah_plus.float(), ap_mean, beta=0.08, reduction="none") * ax_w).mean(dim=-1)
            ep_m = (F.smooth_l1_loss(ah_minus.float(), am_mean, beta=0.08, reduction="none") * ax_w).mean(dim=-1)
            ep_p_wrong = (F.smooth_l1_loss(ah_plus.float(), am_mean, beta=0.08, reduction="none") * ax_w).mean(dim=-1)
            ep_m_wrong = (F.smooth_l1_loss(ah_minus.float(), ap_mean, beta=0.08, reduction="none") * ax_w).mean(dim=-1)
            l_idm_margin = 0.5 * (F.relu(ep_p + 0.12 - ep_p_wrong).mean() + F.relu(ep_m + 0.12 - ep_m_wrong).mean())
            l_idm_gen = 0.5 * (ep_p.mean() + ep_m.mean()) + l_idm_margin
            idm_acc_sep = float(0.5 * ((ep_p < ep_p_wrong).float().mean().item() + (ep_m < ep_m_wrong).float().mean().item()))

        # Frozen-parameter Spectral-Norm Patch Realism Critic (`D_real`) + Feature Matching!
        if d_real is not None and adv_scale > 0.0:
            prev_req = [p.requires_grad for p in d_real.parameters()]
            try:
                for p in d_real.parameters():
                    p.requires_grad_(False)
                d_real.eval()

                # (a) Realism on 5-step `+a` and `-a` counterfactual dreams (using clean `z_now_clean`!)
                z0_cf = batch["z_now_clean"][:b_cf].detach()
                g_logits_l = []
                for s_idx in (0, 2, 4):
                    p_p = z0_cf if s_idx == 0 else ro_plus["z_preds"][:, s_idx - 1]
                    p_m = z0_cf if s_idx == 0 else ro_minus["z_preds"][:, s_idx - 1]
                    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                        lg_p, _ = d_real(p_p, ro_plus["z_preds"][:, s_idx])
                        lg_m, _ = d_real(p_m, ro_minus["z_preds"][:, s_idx])
                    g_logits_l.extend([lg_p.float(), lg_m.float()])

                # (b) Realism + Feature Matching on real-action rollout steps vs real transitions
                fm_terms = []
                roll_z_gt = batch["roll_z_gt"].detach()
                roll_v = batch["roll_valid"].float()
                for s_i in range(K):
                    ms = roll_v[:b_cf, s_i] > 0.5
                    if not bool(ms.any().item()):
                        continue
                    z_prev_r = z0_cf[ms] if s_i == 0 else roll_z_gt[:b_cf, s_i - 1][ms]
                    z_curr_r = roll_z_gt[:b_cf, s_i][ms]
                    if ro_real is not None:
                        z_prev_f = z0_cf[ms] if s_i == 0 else ro_real["z_preds"][:b_cf, s_i - 1][ms]
                        z_curr_f = ro_real["z_preds"][:b_cf, s_i][ms]
                    else:
                        z_prev_f = z0_cf[ms]
                        z_curr_f = out["z_next_pred"][:b_cf][ms]
                    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                        with torch.no_grad():
                            _, feats_r = d_real(z_prev_r, z_curr_r)
                        lg_f, feats_f = d_real(z_prev_f, z_curr_f)
                    g_logits_l.append(lg_f.float())
                    fm_terms.append(
                        sum(F.l1_loss(ff.float(), fr.float().detach()) for ff, fr in zip(feats_f, feats_r)) / len(feats_f)
                    )

                if g_logits_l:
                    l_gan_real = sum((-lg.mean() for lg in g_logits_l)) / len(g_logits_l)
                if fm_terms:
                    l_gan_fm = sum(fm_terms) / len(fm_terms)
            finally:
                for p, req in zip(d_real.parameters(), prev_req):
                    p.requires_grad_(req)

    # One-shot +5f counterfactual margin (for compatibility with Gate A/V3.3 tracking)
    if flow_5f_cf is not None and z_pred_5_cf is not None:
        z5_g = batch["z_next5"].float()
        err5_gt = (z_pred_5.float() - z5_g).abs().mean(dim=(1, 2, 3))
        err5_cf = (z_pred_5_cf.float() - z5_g).abs().mean(dim=(1, 2, 3))
        l_cf_margin_5 = (F.relu(err5_gt + 0.035 - err5_cf) * vf5).sum() / vf5.sum().clamp_min(1.0)
        scene_moved_5 = (((z5_g - batch["z_seq"][:, -1].float()).abs().mean(dim=(1, 2, 3)) > 0.020).float()) * vf5
        cf5_flow_d_per = (f5_p - flow_5f_cf.float()).abs().mean(dim=(1, 2, 3))
        l_cf_sep_5 = (F.relu(0.025 - cf5_flow_d_per) * scene_moved_5).sum() / scene_moved_5.sum().clamp_min(1.0)
        cf5_win = float(((err5_gt < err5_cf).float() * vf5).sum().item() / max(1.0, float(vf5.sum().item())))
        cf5_flow_delta = float((cf5_flow_d_per * vf5).sum().item() / max(1.0, float(vf5.sum().item())))
    else:
        l_cf_margin_5 = torch.tensor(0.0, device=dev)
        l_cf_sep_5 = torch.tensor(0.0, device=dev)
        cf5_win = 0.0
        cf5_flow_delta = 0.0

    # =========================================================================
    # Two-Phase Decoupled Total Objective
    # =========================================================================
    if phase_u == "A":
        loss = (
            1.85 * l_risk
            + 0.85 * l_ego_speed
            + 2.80 * l_zero_spd
            + 0.65 * l_flow_yaw
            + 24.0 * l_flow_1
            + 16.0 * l_flow_5
            + 10.0 * l_flow_10
            + 8.0 * l_act_res_5
            + 6.0 * l_cf_mirror_gt
            + 6.0 * l_cf_sym
            + 0.20 * l_flow_tv
            + 3.0 * l_warp_1
            + 2.5 * l_warp_5
            + 1.6 * l_dyn_lat
            + 1.0 * l_dyn_px
            + 0.35 * l_lat_5
            + 0.20 * l_lat_10
            + 1.80 * l_ar_lat
            + 14.0 * l_ar_flow
            + 0.85 * l_ar_px
            + 1.10 * l_cf_margin_5
            + 0.45 * l_cf_sep_5
            + 0.85 * l_opp5_sep
            + 4.50 * l_cf5_mirror_sym
            + (0.75 * adv_scale) * l_idm_gen
            + (0.04 * adv_scale) * l_gan_real
            + (0.35 * adv_scale) * l_gan_fm
        )
    else:
        # Phase B: ENTIRE Physics/Risk trunk is STRICTLY FROZEN (`0.000000` drift!).
        # 100% gradient focus on H=4 Action Chunking, K6 Action-DPO, BtnAP, 32-Slot Memory,
        # 12-SF Skill Router, and Stage-Done with `3.5x` Human Masterclass sampling weight!
        loss = (
            2.80 * l_act_chunk
            + 0.18 * l_conf
            + 1.35 * l_k6_dpo
            + 1.00 * l_btn
            + 4.0 * l_tri_sup
            + 3.0 * l_anti_climb
            + 0.45 * l_stuck
            + 0.70 * l_traj
            + 0.75 * l_road
            + 1.20 * l_mem_ang
            + 0.80 * l_mem_hit
            + 0.60 * l_skill
            + 0.50 * l_stage_done
        )

    with torch.no_grad():
        pred_c = pred_rgb_1.float().clamp(0.0, 1.0)
        psnr_pred = float((-10.0 * torch.log10(((pred_c - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())
        psnr_copy = float((-10.0 * torch.log10(((now_144 - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())

    logs = {
        "loss": float(loss.item()),
        "act_chunk": float(l_act_chunk.item()),
        "k6_dpo": float(l_k6_dpo.item()),
        "dpo_win": dpo_win,
        "btn": float(l_btn.item()),
        "skill": float(l_skill.item()),
        "stage_done": float(l_stage_done.item()),
        "risk": float(l_risk.item()),
        "ego_speed": float(l_ego_speed.item()),
        "zero_spd": float(l_zero_spd.item()),
        "flow_yaw": float(l_flow_yaw.item()),
        "flow_1": float(l_flow_1.item()),
        "flow_5": float(l_flow_5.item()),
        "flow_10": float(l_flow_10.item()),
        "ar_lat": float(l_ar_lat.item()),
        "ar_flow": float(l_ar_flow.item()),
        "ar_px": float(l_ar_px.item()),
        "ar_tf_e1": ar_tf_e1,
        "ar_drift": ar_drift,
        "ar_w_pred": ar_w_pred,
        "opp5_sep": float(l_opp5_sep.item()),
        "opp5_lat_div": opp5_lat_div,
        "cf5_sym": float(l_cf5_mirror_sym.item()),
        "idm_gen": float(l_idm_gen.item()),
        "idm_acc_sep": idm_acc_sep,
        "gan_real": float(l_gan_real.item()),
        "gan_fm": float(l_gan_fm.item()),
        "cf_sym": float(l_cf_sym.item()),
        "cf_mirror_gt": float(l_cf_mirror_gt.item()),
        "warp_1": float(l_warp_1.item()),
        "warp_5": float(l_warp_5.item()),
        "dyn_lat": float(l_dyn_lat.item()),
        "cf5_win": cf5_win,
        "cf5_flow_delta": cf5_flow_delta,
        "psnr_pred": psnr_pred,
        "psnr_copy": psnr_copy,
    }
    critic_payload = {
        "roll_z_det": roll_z_det_for_critic,
        "cf_z_plus_det": cf_z_plus_det_for_critic,
        "cf_z_minus_det": cf_z_minus_det_for_critic,
    }
    if return_preds:
        return loss, logs, out, pred_rgb_1, flow_5f, flow_10f, warp_rgb_1, warp_rgb_5, critic_payload
    return loss, logs, critic_payload


@torch.no_grad()
def evaluate_gate_a_counterfactual(
    model: WorldModelV40_CausalFlow_ActionChunk,
    z_now: torch.Tensor,
    z_vel: torch.Tensor,
    h_now: torch.Tensor,
    ego_speed: torch.Tensor,
) -> Dict[str, float]:
    """Evaluate Gate A Counterfactual Steering (`LX=-1` vs `+1` `+5f` flow) & Homogeneous Zero-at-Zero."""
    B = z_now.shape[0]
    dev = z_now.device
    dt5 = torch.full((B, 1), 0.20, device=dev, dtype=z_now.dtype)
    sx, sy = FLOW_SRC_W * 0.5, FLOW_SRC_H * 0.5

    a_left = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_left[:, 0] = -1.0
    a_left[:, 4] = 0.65
    a_right = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_right[:, 0] = 1.0
    a_right[:, 4] = 0.65

    f_iner = model.flow_inertia(h_now, z_now, z_vel, dt5)
    df_l = model.delta_flow_action(z_now, a_left, ego_speed, dt5)
    df_r = model.delta_flow_action(z_now, a_right, ego_speed, dt5)
    f_l = (f_iner + df_l).clamp(-1.35, 1.35)
    f_r = (f_iner + df_r).clamp(-1.35, 1.35)

    du_px = (f_r[:, 0] - f_l[:, 0]).float() * sx
    dv_px = (f_r[:, 1] - f_l[:, 1]).float() * sy
    epe_div_px = torch.sqrt(du_px * du_px + dv_px * dv_px + 1e-12).mean(dim=(1, 2))
    dx_abs_px = du_px.mean(dim=(1, 2)).abs()

    a_pure_l = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_pure_l[:, 0] = -1.0
    a_pure_r = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_pure_r[:, 0] = 1.0
    df_pl = model.delta_flow_action(z_now, a_pure_l, ego_speed, dt5).float()
    df_pr = model.delta_flow_action(z_now, a_pure_r, ego_speed, dt5).float()
    u_l_mean = df_pl[:, 0].mean(dim=(1, 2)) * sx
    u_r_mean = df_pr[:, 0].mean(dim=(1, 2)) * sx
    sign_flip = ((u_l_mean * u_r_mean) < -1e-7).float()

    df_pl_flip = model.delta_flow_action(torch.flip(z_now, dims=[-1]), a_pure_l, ego_speed, dt5).float()
    sym_err_px = (df_pl_flip[:, 0] - (-torch.flip(df_pr[:, 0], dims=[-1]))).abs().mean() * sx

    df_zero = model.delta_flow_action(z_now, torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype), ego_speed, dt5)

    return {
        "epe_div_px_5f": float(epe_div_px.mean().item()),
        "dx_abs_px_5f": float(dx_abs_px.mean().item()),
        "sign_flip_rate": float(sign_flip.mean().item()),
        "sym_err_px": float(sym_err_px.item()),
        "zero_at_zero_max": float(df_zero.abs().max().item()),
    }


@torch.no_grad()
def evaluate_gate_e_dream_and_surprise(
    model: WorldModelV40_CausalFlow_ActionChunk,
    shared_decoder: nn.Module,
    dataset: V40WorldModelDataset,
    device: torch.device,
    amp_dtype: torch.dtype,
    horizon_k: int = GATE_E_ROLL_K,
    max_clips: int = 32,
    render_mp4_path: str = "",
    report_json_path: str = "",
    max_render_clips: int = 4,
) -> Dict[str, Any]:
    """
    Gate E Evaluator (`+10f` Pure Self-Rolled Dream vs Reality vs Opposite-Action + Inference Surprise):
      1. Selects deterministic contiguous 10-step validation windows (`[i..i+10]` strictly inside same
         `ep_id`, `split_id`, `drop_frame_mask == 0`), stratified across normal / turning / crash / stuck.
      2. Runs `horizon_k=10` closed-loop self-generated steps feeding ONLY real actions `a_{0..9}`
         (ZERO peeking at real frames!), plus 10 opposite-action steps from the same starting window!
      3. Outputs `k=1..10` cosine, L1, 1-step flow EPE (px), decoded RGB PSNR, and opposite-action
         divergence curves.
      4. Computes 1-step Inference Prediction Surprise (`||z_real - z_hat_{+1}||_2` & L1) grouped by
         `normal`, `crash_risk`, and `stuck`, plus zero-shot `surprise_crash_auroc`!
      5. When `render_mp4_path` is provided, renders a crisp 3-column visual proof MP4:
         `Real +1..+10f` | `Self-Dream +1..+10f` | `Opposite-Action +1..+10f`!
    """
    model.eval()
    shared_decoder.eval()
    K = max(2, int(horizon_k))
    tot_n = dataset.total_n

    # Find valid contiguous K-step starting anchors strictly inside ep/split boundaries
    cand_norm, cand_crash, cand_stuck = [], [], []
    for i in dataset.valid_idx:
        if i + K >= tot_n:
            continue
        ep0 = dataset.ep_id[i]
        sp0 = dataset.split_id[i]
        if dataset.ep_id[i + K] != ep0 or dataset.split_id[i + K] != sp0:
            continue
        if np.any(dataset.drop_frame_mask[i : i + K + 1] == 1):
            continue
        if int(dataset.risk05[i]) == 1 or float(dataset.risk_soft[i]) >= 0.55:
            cand_crash.append(i)
        elif int(dataset.stuck[i]) == 1:
            cand_stuck.append(i)
        else:
            cand_norm.append(i)

    def _pick_uniform(lst: List[int], quota: int) -> List[int]:
        if not lst or quota <= 0:
            return []
        if len(lst) <= quota:
            return list(lst)
        idxs = np.linspace(0, len(lst) - 1, quota, dtype=int)
        return [lst[j] for j in idxs]

    q_crash = min(len(cand_crash), max(1, max_clips // 4))
    q_stuck = min(len(cand_stuck), max(1, max_clips // 4))
    q_norm = min(len(cand_norm), max(1, max_clips - q_crash - q_stuck))
    selected = _pick_uniform(cand_crash, q_crash) + _pick_uniform(cand_stuck, q_stuck) + _pick_uniform(cand_norm, q_norm)
    if not selected:
        # Fallback to shorter available horizon if mini-dataset is tiny
        for i in dataset.valid_idx[:max_clips]:
            if i + 2 < tot_n and dataset.ep_id[i + 2] == dataset.ep_id[i]:
                selected.append(i)
                K = min(K, int(np.sum(dataset.ep_id[i : min(tot_n, i + K + 1)] == dataset.ep_id[i])) - 1)
    selected = selected[:max_clips]
    if not selected or K < 1:
        return {
            "horizon_k": K,
            "num_clips": 0,
            "cos_curve": [],
            "l1_curve": [],
            "tf_cos_curve": [],
            "tf_l1_curve": [],
            "pure_drift_l1_curve": [],
            "flow_epe_px_curve": [],
            "psnr_curve": [],
            "opp_l1_div_curve": [],
            "opp_flow_dx_px_curve": [],
            "cos_5": 0.0,
            "cos_10": 0.0,
            "l1_5": 0.0,
            "l1_10": 0.0,
            "tf_l1_5": 0.0,
            "tf_l1_10": 0.0,
            "pure_drift_l1_5": 0.0,
            "pure_drift_l1_10": 0.0,
            "drift_ratio_10": 0.0,
            "opp_l1_div_5": 0.0,
            "opp_l1_div_10": 0.0,
            "surprise": {},
            "mp4_path": "",
        }

    cos_steps = [[] for _ in range(K)]
    l1_steps = [[] for _ in range(K)]
    tf_cos_steps = [[] for _ in range(K)]
    tf_l1_steps = [[] for _ in range(K)]
    pure_drift_l1_steps = [[] for _ in range(K)]
    flow_steps = [[] for _ in range(K)]
    psnr_steps = [[] for _ in range(K)]
    opp_l1_steps = [[] for _ in range(K)]
    opp_dx_steps = [[] for _ in range(K)]

    surp_norm_l2, surp_crash_l2, surp_stuck_l2 = [], [], []
    surp_all_l2, surp_all_crash_lbl = [], []

    sx, sy = FLOW_SRC_W * 0.5, FLOW_SRC_H * 0.5
    render_rows: List[Dict[str, Any]] = []

    batch_sz = 16
    for s0 in range(0, len(selected), batch_sz):
        chunk = selected[s0 : s0 + batch_sz]
        B = len(chunk)
        z_seqs, a_hists, dt_seqs, vms, auds = [], [], [], [], []
        act_futs, dt_futs, z_gts, fl_gts, fl_vs = [], [], [], [], []
        imgs_gt_chunk = []

        for i in chunk:
            ep_s = int(dataset.ep_start[i])
            src = list(range(max(ep_s, i - 7), i + 1))
            pad_n = 8 - len(src)
            f_idx = [src[0]] * pad_n + src
            vm = np.array(
                [0.0] * pad_n
                + [0.0 if (j != i and int(dataset.drop_frame_mask[j]) == 1) else 1.0 for j in src],
                dtype=np.float32,
            )
            z_sq = np.stack([dataset.z[j] for j in f_idx]).astype(np.float32)
            a_h = (
                np.stack([
                    dataset.act16[j - 1] if (j > ep_s and dataset.ep_id[j - 1] == dataset.ep_id[j]) else np.zeros(ACT_DIM, dtype=np.float32)
                    for j in f_idx
                ]).astype(np.float32)
                * vm[:, None]
            )
            t0 = float(dataset.ts[i])
            dt_sq = np.array([min(2.0, max(0.0, t0 - float(dataset.ts[j]))) for j in f_idx], dtype=np.float32)
            if dt_sq[0] <= 1e-4 and pad_n < 7:
                dt_sq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in f_idx], dtype=np.float32)
            aud8 = dataset.audio_feat8[i].copy() if dataset.has_audio[i] == 1 else np.zeros((AUDIO_FEAT_DIM,), dtype=np.float32)

            af = np.stack([dataset.act16[i + step] for step in range(K)]).astype(np.float32)
            df = np.array([
                [float(np.clip(dataset.ts[i + step + 1] - dataset.ts[i + step], 0.02, 0.35)) if dataset.ts[i + step + 1] > dataset.ts[i + step] else 0.04]
                for step in range(K)
            ], dtype=np.float32)
            zg = np.stack([dataset.z[i + step + 1] for step in range(K)]).astype(np.float32)
            flg = np.stack([dataset.flow_gt[i + step, 0] for step in range(K)]).astype(np.float32)
            flv = np.array([float(dataset.flow_valid[i + step, 0]) for step in range(K)], dtype=np.float32)
            im_g = np.stack([
                cv2.resize(np.array(dataset.frames[i + step + 1]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                for step in range(K)
            ])  # [K, 144, 256, 3]

            z_seqs.append(z_sq)
            a_hists.append(a_h)
            dt_seqs.append(dt_sq)
            vms.append(vm)
            auds.append(aud8)
            act_futs.append(af)
            dt_futs.append(df)
            z_gts.append(zg)
            fl_gts.append(flg)
            fl_vs.append(flv)
            imgs_gt_chunk.append(im_g)

        z_seq_t = torch.from_numpy(np.stack(z_seqs)).to(device)
        a_hist_t = torch.from_numpy(np.stack(a_hists)).to(device)
        dt_seq_t = torch.from_numpy(np.stack(dt_seqs)).to(device)
        vm_t = torch.from_numpy(np.stack(vms)).to(device)
        aud_t = torch.from_numpy(np.stack(auds)).to(device)
        act_fut_t = torch.from_numpy(np.stack(act_futs)).to(device)
        dt_fut_t = torch.from_numpy(np.stack(dt_futs)).to(device)
        z_gt_t = torch.from_numpy(np.stack(z_gts)).to(device)
        fl_gt_t = torch.from_numpy(np.stack(fl_gts)).to(device)
        fl_v_t = torch.from_numpy(np.stack(fl_vs)).to(device)
        img_gt_t = torch.from_numpy(np.stack(imgs_gt_chunk)).permute(0, 1, 4, 2, 3).to(device)

        # Construct opposite action sequence: flip steering if active, else inject strong opposite steer!
        act_opp_t = flip_action_horizontal(act_fut_t)
        straight_m = act_fut_t[:, :, 0].mean(dim=1).abs() < 0.15
        if bool(straight_m.any().item()):
            act_opp_t[straight_m, :, 0] = -0.85
            act_opp_t[straight_m, :, 4] = act_opp_t[straight_m, :, 4].clamp(min=0.55)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            ro_dream = model.rollout_closed_loop(
                z_seq_t, a_hist_t, dt_seq_t, vm_t, act_fut_t, dt_fut_t, audio_feat8=aud_t, rollout_noise_std=0.0
            )
            ro_opp = model.rollout_closed_loop(
                z_seq_t, a_hist_t, dt_seq_t, vm_t, act_opp_t, dt_fut_t, audio_feat8=aud_t, rollout_noise_std=0.0
            )

        zd = ro_dream["z_preds"].float()
        zo = ro_opp["z_preds"].float()
        fd = ro_dream["flows"].float()
        fo = ro_opp["flows"].float()

        # 3-Way Drift Decomposition: Teacher-Forced 1-step `z_tf[:, step]` from REAL sliding windows
        # (`step = 0` identical to `zd[:, 0]` -> mathematically exact `pure_drift_l1_curve[0] == 0.0`!)
        z_tf_rest = _compute_teacher_forced_targets(
            model=model,
            z_seq=z_seq_t,
            a_hist=a_hist_t,
            dt_seq=dt_seq_t,
            valid_mask=vm_t,
            roll_z_gt=z_gt_t,
            roll_act=act_fut_t,
            roll_dt=dt_fut_t,
            roll_valid=None,
            steps_k=K,
            amp_dtype=amp_dtype,
            device_type=device.type,
        )
        z_tf = torch.stack([zd[:, 0]] + [t.float() for t in z_tf_rest], dim=1)

        # 1-step Inference Prediction Surprise (`||z_real - z_hat_{+1}||_2`)
        diff1 = zd[:, 0] - z_gt_t[:, 0]
        s1_l2 = torch.sqrt((diff1 * diff1).mean(dim=(1, 2, 3)).clamp_min(1e-12)).cpu().numpy()
        for bi, gi in enumerate(chunk):
            sv = float(s1_l2[bi])
            is_cr = (int(dataset.risk05[gi]) == 1) or (float(dataset.risk_soft[gi]) >= 0.55)
            is_st = int(dataset.stuck[gi]) == 1
            surp_all_l2.append(sv)
            surp_all_crash_lbl.append(1.0 if is_cr else 0.0)
            if is_cr:
                surp_crash_l2.append(sv)
            elif is_st:
                surp_stuck_l2.append(sv)
            else:
                surp_norm_l2.append(sv)

        for step in range(K):
            cos_v = F.cosine_similarity(zd[:, step].flatten(1), z_gt_t[:, step].flatten(1), dim=1)
            l1_v = (zd[:, step] - z_gt_t[:, step]).abs().mean(dim=(1, 2, 3))
            tf_cos_v = F.cosine_similarity(z_tf[:, step].flatten(1), z_gt_t[:, step].flatten(1), dim=1)
            tf_l1_v = (z_tf[:, step] - z_gt_t[:, step]).abs().mean(dim=(1, 2, 3))
            pure_drift_v = (zd[:, step] - z_tf[:, step]).abs().mean(dim=(1, 2, 3))
            opp_l1 = (zd[:, step] - zo[:, step]).abs().mean(dim=(1, 2, 3))
            opp_dx = (fd[:, step, 0] - fo[:, step, 0]).abs().mean(dim=(1, 2)) * sx

            cos_steps[step].append(cos_v.cpu().numpy())
            l1_steps[step].append(l1_v.cpu().numpy())
            tf_cos_steps[step].append(tf_cos_v.cpu().numpy())
            tf_l1_steps[step].append(tf_l1_v.cpu().numpy())
            pure_drift_l1_steps[step].append(pure_drift_v.cpu().numpy())
            opp_l1_steps[step].append(opp_l1.cpu().numpy())
            opp_dx_steps[step].append(opp_dx.cpu().numpy())

            vm_f = fl_v_t[:, step] > 0.5
            if bool(vm_f.any().item()):
                du = (fd[vm_f, step, 0] - fl_gt_t[vm_f, step, 0]) * sx
                dv = (fd[vm_f, step, 1] - fl_gt_t[vm_f, step, 1]) * sy
                epe = torch.sqrt(du * du + dv * dv + 1e-12).mean(dim=(1, 2))
                flow_steps[step].append(epe.cpu().numpy())

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                rgb_d = shared_decoder(zd[:, step]).float().clamp(0.0, 1.0)
            mse_s = ((rgb_d - img_gt_t[:, step]) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
            psnr_s = -10.0 * torch.log10(mse_s)
            psnr_steps[step].append(psnr_s.cpu().numpy())

        # Capture visual proof clips for 3-column MP4 (`Real | Self-Dream | Opposite-Action`)
        if render_mp4_path and len(render_rows) < max_render_clips:
            need = max_render_clips - len(render_rows)
            for bi in range(min(B, need)):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    rgb_d_seq = shared_decoder(zd[bi]).float().clamp(0.0, 1.0).cpu().numpy()  # [K, 3, 144, 256]
                    rgb_o_seq = shared_decoder(zo[bi]).float().clamp(0.0, 1.0).cpu().numpy()
                rgb_r_seq = img_gt_t[bi].float().clamp(0.0, 1.0).cpu().numpy()
                cos_b = [
                    float(F.cosine_similarity(zd[bi : bi + 1, st].flatten(1), z_gt_t[bi : bi + 1, st].flatten(1), dim=1).item())
                    for st in range(K)
                ]
                l1_b = [float((zd[bi, st] - z_gt_t[bi, st]).abs().mean().item()) for st in range(K)]
                div_b = [float((zd[bi, st] - zo[bi, st]).abs().mean().item()) for st in range(K)]
                render_rows.append({
                    "global_idx": int(chunk[bi]),
                    "real": rgb_r_seq,
                    "dream": rgb_d_seq,
                    "opp": rgb_o_seq,
                    "cos": cos_b,
                    "l1": l1_b,
                    "div": div_b,
                    "lx_real": act_fut_t[bi, :, 0].cpu().numpy().tolist(),
                    "lx_opp": act_opp_t[bi, :, 0].cpu().numpy().tolist(),
                    "surprise_1f": float(s1_l2[bi]),
                })

    cos_curve = [round(float(np.mean(np.concatenate(v))), 4) if v else 0.0 for v in cos_steps]
    l1_curve = [round(float(np.mean(np.concatenate(v))), 4) if v else 0.0 for v in l1_steps]
    tf_cos_curve = [round(float(np.mean(np.concatenate(v))), 4) if v else 0.0 for v in tf_cos_steps]
    tf_l1_curve = [round(float(np.mean(np.concatenate(v))), 4) if v else 0.0 for v in tf_l1_steps]
    pure_drift_l1_curve = [round(float(np.mean(np.concatenate(v))), 4) if v else 0.0 for v in pure_drift_l1_steps]
    flow_curve = [round(float(np.mean(np.concatenate(v))), 3) if v else 0.0 for v in flow_steps]
    psnr_curve = [round(float(np.mean(np.concatenate(v))), 2) if v else 0.0 for v in psnr_steps]
    opp_l1_curve = [round(float(np.mean(np.concatenate(v))), 4) if v else 0.0 for v in opp_l1_steps]
    opp_dx_curve = [round(float(np.mean(np.concatenate(v))), 3) if v else 0.0 for v in opp_dx_steps]

    norm_mean = float(np.mean(surp_norm_l2)) if surp_norm_l2 else 0.0
    norm_p95 = float(np.percentile(surp_norm_l2, 95)) if surp_norm_l2 else 0.0
    crash_mean = float(np.mean(surp_crash_l2)) if surp_crash_l2 else 0.0
    stuck_mean = float(np.mean(surp_stuck_l2)) if surp_stuck_l2 else 0.0
    surp_auroc = (
        tie_safe_auroc_np(np.asarray(surp_all_l2, dtype=np.float32), np.asarray(surp_all_crash_lbl, dtype=np.float32))
        if (surp_crash_l2 and surp_norm_l2)
        else 0.5
    )

    saved_mp4 = ""
    if render_mp4_path and render_rows:
        os.makedirs(os.path.dirname(os.path.abspath(render_mp4_path)), exist_ok=True)
        pw_w, pw_h = 512, 288
        hdr_h = 44
        canvas_w = pw_w * 3
        canvas_h = pw_h + hdr_h
        raw_mp4 = render_mp4_path + ".raw.mp4"
        wr = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (canvas_w, canvas_h))
        for ci, rr in enumerate(render_rows):
            for st in range(K):
                p_r = cv2.resize((rr["real"][st].transpose(1, 2, 0) * 255.0).astype(np.uint8), (pw_w, pw_h), interpolation=cv2.INTER_LINEAR)
                p_d = cv2.resize((rr["dream"][st].transpose(1, 2, 0) * 255.0).astype(np.uint8), (pw_w, pw_h), interpolation=cv2.INTER_LINEAR)
                p_o = cv2.resize((rr["opp"][st].transpose(1, 2, 0) * 255.0).astype(np.uint8), (pw_w, pw_h), interpolation=cv2.INTER_LINEAR)
                row_rgb = np.concatenate([p_r, p_d, p_o], axis=1)
                frame = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
                frame[:hdr_h, :] = (24, 28, 34)
                frame[hdr_h:, :] = cv2.cvtColor(row_rgb, cv2.COLOR_RGB2BGR)

                cv2.putText(frame, f"Clip {ci+1} | REAL +{st+1:02d}f (LX={rr['lx_real'][st]:+.2f})", (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 245, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"SELF-DREAM +{st+1:02d}f | cos={rr['cos'][st]:.3f} L1={rr['l1'][st]:.3f}", (pw_w + 12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (110, 255, 160), 2, cv2.LINE_AA)
                cv2.putText(frame, f"OPPOSITE-ACT +{st+1:02d}f (LX={rr['lx_opp'][st]:+.2f}) div={rr['div'][st]:.3f}", (pw_w * 2 + 12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120, 210, 255), 2, cv2.LINE_AA)
                # Repeat each dream step 2 frames at 8 FPS (~4 Hz visual inspection cadence)
                wr.write(frame)
                wr.write(frame)
        wr.release()

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            rc_ff = subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", raw_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", render_mp4_path],
                check=False,
            ).returncode
            if rc_ff == 0 and os.path.isfile(render_mp4_path):
                os.remove(raw_mp4)
            else:
                os.replace(raw_mp4, render_mp4_path)
        else:
            os.replace(raw_mp4, render_mp4_path)
        saved_mp4 = render_mp4_path

    idx5 = min(4, K - 1)
    idx10 = K - 1
    tf_l1_5 = tf_l1_curve[idx5]
    tf_l1_10 = tf_l1_curve[idx10]
    pure_drift_l1_5 = pure_drift_l1_curve[idx5]
    pure_drift_l1_10 = pure_drift_l1_curve[idx10]
    drift_ratio_10 = round(float(pure_drift_l1_10 / max(1e-6, tf_l1_10)), 4)
    report = {
        "horizon_k": K,
        "num_clips": len(selected),
        "cos_curve": cos_curve,
        "l1_curve": l1_curve,
        "tf_cos_curve": tf_cos_curve,
        "tf_l1_curve": tf_l1_curve,
        "pure_drift_l1_curve": pure_drift_l1_curve,
        "flow_epe_px_curve": flow_curve,
        "psnr_curve": psnr_curve,
        "opp_l1_div_curve": opp_l1_curve,
        "opp_flow_dx_px_curve": opp_dx_curve,
        "cos_5": cos_curve[idx5],
        "cos_10": cos_curve[idx10],
        "l1_5": l1_curve[idx5],
        "l1_10": l1_curve[idx10],
        "tf_l1_5": tf_l1_5,
        "tf_l1_10": tf_l1_10,
        "pure_drift_l1_5": pure_drift_l1_5,
        "pure_drift_l1_10": pure_drift_l1_10,
        "drift_ratio_10": drift_ratio_10,
        "psnr_5": psnr_curve[idx5],
        "psnr_10": psnr_curve[idx10],
        "opp_l1_div_5": opp_l1_curve[idx5],
        "opp_l1_div_10": opp_l1_curve[idx10],
        "opp_flow_dx_px_5": opp_dx_curve[idx5],
        "surprise": {
            "normal_count": len(surp_norm_l2),
            "crash_count": len(surp_crash_l2),
            "stuck_count": len(surp_stuck_l2),
            "normal_l2_mean": round(norm_mean, 4),
            "normal_l2_p95": round(norm_p95, 4),
            "crash_l2_mean": round(crash_mean, 4),
            "crash_vs_normal_ratio": round(crash_mean / max(1e-6, norm_mean), 3) if surp_crash_l2 else 0.0,
            "stuck_l2_mean": round(stuck_mean, 4),
            "stuck_vs_normal_ratio": round(stuck_mean / max(1e-6, norm_mean), 3) if surp_stuck_l2 else 0.0,
            "surprise_crash_auroc": round(surp_auroc, 4),
        },
        "mp4_path": saved_mp4,
    }
    if report_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_json_path)), exist_ok=True)
        with open(report_json_path, "w") as f:
            json.dump(report, f, indent=2)
    return report


def _snapshot_frozen_phase_a_params(
    model: WorldModelV40_CausalFlow_ActionChunk,
    freeze_action_flow: bool = True,
) -> Dict[str, torch.Tensor]:
    """Snapshot BOTH frozen Phase-A parameters AND BatchNorm buffers (`running_mean/var/num_batches_tracked`)."""
    prefixes = model.phase_a_frozen_in_phase_b_prefixes(freeze_action_flow=freeze_action_flow)
    snap: Dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        if n.startswith(prefixes):
            snap["param:" + n] = p.detach().float().cpu().clone()
    for n, b in model.named_buffers():
        if n.startswith(prefixes):
            snap["buf:" + n] = b.detach().float().cpu().clone()
    return snap


def _max_frozen_param_drift(model: WorldModelV40_CausalFlow_ActionChunk, ref: Dict[str, torch.Tensor]) -> float:
    """Verify 0.000000 drift across BOTH frozen Phase-A parameters AND BatchNorm running buffers."""
    if not ref:
        return 0.0
    mx = 0.0
    for n, p in model.named_parameters():
        k = "param:" + n
        if k in ref:
            d = float((p.detach().float().cpu() - ref[k]).abs().max().item())
            if d > mx:
                mx = d
    for n, b in model.named_buffers():
        k = "buf:" + n
        if k in ref:
            d = float((b.detach().float().cpu() - ref[k]).abs().max().item())
            if d > mx:
                mx = d
    return mx


def _gcs_sync_file(local_path: str, gcs_target: str) -> None:
    if not gcs_target or not os.path.exists(local_path):
        return
    gcloud = shutil.which("gcloud")
    if not gcloud and os.path.isfile("/opt/homebrew/share/google-cloud-sdk/bin/gcloud"):
        gcloud = "/opt/homebrew/share/google-cloud-sdk/bin/gcloud"
    if gcloud:
        subprocess.run([gcloud, "storage", "cp", "--quiet", local_path, gcs_target], check=False)
    elif shutil.which("gsutil"):
        subprocess.run(["gsutil", "-q", "cp", local_path, gcs_target], check=False)


def _evenly_sample_indices(arr: np.ndarray, k: int) -> List[int]:
    if k <= 0 or len(arr) == 0:
        return []
    if len(arr) <= k:
        return [int(x) for x in arr.tolist()]
    pos = np.linspace(0, len(arr) - 1, k, dtype=int)
    return [int(arr[p]) for p in pos]


def _balanced_shard_sample(
    ds_positions: np.ndarray,
    shard_ids: np.ndarray,
    k: int,
    keep_all_small_shard_limit: int = 0,
) -> List[int]:
    """Deterministically sample up to `k` dataset positions balanced across shards (`base_125k` & `shard_232k`)."""
    if k <= 0 or len(ds_positions) == 0:
        return []
    if len(ds_positions) <= k:
        return [int(x) for x in ds_positions.tolist()]
    uniq_s = sorted(np.unique(shard_ids).tolist())
    if len(uniq_s) == 1:
        return _evenly_sample_indices(ds_positions, k)

    by_s = {s: ds_positions[shard_ids == s] for s in uniq_s}
    chosen: List[int] = []
    rem = k
    remaining_shards: List[int] = []
    # Preserve small shards completely when below `keep_all_small_shard_limit` (e.g., all 53 base_125k crashes!)
    for s in uniq_s:
        if keep_all_small_shard_limit > 0 and len(by_s[s]) <= min(keep_all_small_shard_limit, rem):
            chosen.extend([int(x) for x in by_s[s].tolist()])
            rem -= len(by_s[s])
        else:
            remaining_shards.append(s)

    if rem > 0 and remaining_shards:
        # Allocate equal share per remaining shard first, then redistribute unused slots
        quotas = {s: rem // len(remaining_shards) for s in remaining_shards}
        for s in remaining_shards[: rem % len(remaining_shards)]:
            quotas[s] += 1
        leftover = 0
        for s in remaining_shards:
            avail = len(by_s[s])
            if avail < quotas[s]:
                leftover += quotas[s] - avail
                quotas[s] = avail
        if leftover > 0:
            for s in remaining_shards:
                room = len(by_s[s]) - quotas[s]
                if room > 0:
                    add = min(room, leftover)
                    quotas[s] += add
                    leftover -= add
        for s in remaining_shards:
            chosen.extend(_evenly_sample_indices(by_s[s], quotas[s]))

    return chosen[:k]


def build_v40_stratified_val_indices(
    ds_va: V40WorldModelDataset,
    val_max_samples: int = 4500,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    357K-Scale Stratified Deterministic Validation Sampler (`#1271` / `#1273`):
      - Fixes legacy 125K `build_deterministic_val_indices` overflow (which put 4,768 crash+btn frames
        into 3,500 slots -> 0% normal driving negatives!).
      - Strictly caps special buckets (`crash + btn + flow_yaw + zero_anchor <= 49%` of budget) so
        **normal non-crash driving negatives ALWAYS constitute >= 51%** (e.g. at N=4,500:
        `750` crash + `750` btn + `400` flow_yaw + `300` zero_anchor + `2,300` normal driving!),
        balanced across BOTH `base_125k` and `shard_232k`!
    """
    n_tot = len(ds_va)
    budget = min(max(1, int(val_max_samples)), n_tot)
    v_idx = np.asarray(ds_va.valid_idx, dtype=np.int64)
    offsets = ds_va.frames.offsets
    shard_of_pos = np.array([bisect.bisect_right(offsets, int(gi)) - 1 for gi in v_idx], dtype=np.int32)

    is_hard_crash = (ds_va.has_risk_lbl[v_idx] == 1) & (ds_va.risk05[v_idx] > 0)
    is_soft_crash = (ds_va.has_risk_lbl[v_idx] == 1) & (ds_va.risk05[v_idx] == 0) & (ds_va.risk_soft[v_idx] >= 0.45)
    is_crash = is_hard_crash | is_soft_crash
    is_btn = (ds_va.has_buttons[v_idx] == 1) & (ds_va.policy_weight[v_idx] > 0.05) & (ds_va.act16[v_idx, 6:16].max(axis=1) > 0.5)
    is_yaw = ds_va.has_flow_yaw[v_idx] == 1
    is_zero = ds_va.ego_speed_zero_anchor[v_idx] == 1
    is_normal_neg = (~is_crash) & (ds_va.risk05[v_idx] == 0) & (ds_va.risk_soft[v_idx] < 0.35)

    # Target quotas for N=4500: 750 crash (16.7%), 750 btn (16.7%), 400 yaw (8.9%), 300 zero (6.7%) -> 2200 (48.9%)
    # Leaves >= 2,300 (51.1%) strictly for normal non-crash driving negatives!
    max_special = int(math.floor(budget * 0.49))
    q_crash = min(max_special, int(round(budget * (750.0 / 4500.0))))
    q_btn = min(max(0, max_special - q_crash), int(round(budget * (750.0 / 4500.0))))
    q_yaw = min(max(0, max_special - q_crash - q_btn), int(round(budget * (400.0 / 4500.0))))
    q_zero = min(max(0, max_special - q_crash - q_btn - q_yaw), int(round(budget * (300.0 / 4500.0))))

    selected: List[int] = []
    sel_set: set = set()

    def _add_bucket(mask: np.ndarray, quota: int, keep_small: int = 0) -> int:
        if quota <= 0:
            return 0
        cand_pos = np.where(mask)[0]
        if sel_set:
            cand_pos = np.array([p for p in cand_pos.tolist() if p not in sel_set], dtype=np.int64)
        if len(cand_pos) == 0:
            return 0
        picked = _balanced_shard_sample(cand_pos, shard_of_pos[cand_pos], quota, keep_all_small_shard_limit=keep_small)
        for p in picked:
            if p not in sel_set:
                sel_set.add(p)
                selected.append(int(p))
        return len(picked)

    # Prioritize hard `risk05 > 0` crashes first so ALL 53/53 base_125k hard crashes stay preserved!
    n_hard_crash = _add_bucket(is_hard_crash, q_crash, keep_small=150)
    n_soft_crash = _add_bucket(is_soft_crash, max(0, q_crash - n_hard_crash), keep_small=0)
    n_crash = n_hard_crash + n_soft_crash
    n_btn = _add_bucket(is_btn, q_btn, keep_small=300)
    n_yaw = _add_bucket(is_yaw, q_yaw, keep_small=0)
    n_zero = _add_bucket(is_zero, q_zero, keep_small=0)

    # Fill ALL remaining budget with normal non-crash driving negatives (balanced across shards!)
    rem_norm = max(0, budget - len(selected))
    n_norm = _add_bucket(is_normal_neg, rem_norm, keep_small=0)

    # Fallback fill if normal pool was smaller than remaining budget (only on tiny synthetic shards)
    if len(selected) < budget:
        rem_all = np.array([p for p in range(n_tot) if p not in sel_set], dtype=np.int64)
        extra = _balanced_shard_sample(rem_all, shard_of_pos[rem_all], budget - len(selected))
        for p in extra:
            if p not in sel_set:
                sel_set.add(p)
                selected.append(int(p))

    selected.sort()
    sel_arr = np.asarray(selected, dtype=np.int64)
    sel_gi = v_idx[sel_arr]
    tot_normal_in_sel = int(((ds_va.risk05[sel_gi] == 0) & (ds_va.risk_soft[sel_gi] < 0.35)).sum())
    tot_crash_in_sel = int(((ds_va.has_risk_lbl[sel_gi] == 1) & ((ds_va.risk05[sel_gi] > 0) | (ds_va.risk_soft[sel_gi] >= 0.45))).sum())
    tot_yaw_in_sel = int((ds_va.has_flow_yaw[sel_gi] == 1).sum())
    tot_zero_in_sel = int((ds_va.ego_speed_zero_anchor[sel_gi] == 1).sum())
    shard_counts = {int(s): int((shard_of_pos[sel_arr] == s).sum()) for s in sorted(np.unique(shard_of_pos[sel_arr]).tolist())}
    stats = {
        "total": len(selected),
        "crash_bucket": n_crash,
        "btn_bucket": n_btn,
        "yaw_bucket": n_yaw,
        "zero_bucket": n_zero,
        "normal_bucket": n_norm,
        "total_crash_pos": tot_crash_in_sel,
        "total_normal_neg": tot_normal_in_sel,
        "normal_neg_frac": round(float(tot_normal_in_sel) / max(1, len(selected)), 4),
        "total_flow_yaw": tot_yaw_in_sel,
        "total_zero_anchor": tot_zero_in_sel,
        "shard_counts": shard_counts,
    }
    return selected, stats


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)

    # Zero-Copy Multi-Shard Resolution (base 125K + extra V4.0 shard kept in-place, 0 GB RGB duplication!)
    base_dir = args.cache_dir
    if not base_dir and not args.extra_shard_dir:
        for cand in DEFAULT_BASE_CACHE_CANDIDATES:
            if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "frames_288x512_rgb.u8")):
                base_dir = cand
                break

    shard_dirs: List[str] = []
    if base_dir and os.path.isdir(base_dir) and os.path.isfile(os.path.join(base_dir, "frames_288x512_rgb.u8")):
        shard_dirs.append(os.path.abspath(base_dir))
    if args.extra_shard_dir and os.path.isdir(args.extra_shard_dir):
        abs_e = os.path.abspath(args.extra_shard_dir)
        if abs_e not in shard_dirs:
            shard_dirs.append(abs_e)
    if not shard_dirs:
        raise ValueError("Provide --cache-dir <dir> and/or --extra-shard-dir <dir> (or run with --self-test).")

    vision_ckpt = args.vision_ckpt
    if not vision_ckpt:
        for vc in (
            os.path.expanduser("~/v3_work/v3_checkpoints/vision_v31_best.pt"),
            os.path.expanduser("~/v3_work/v31_checkpoints/vision_v31_best.pt"),
            os.path.join(args.out_dir, "vision_v31_best.pt"),
            os.path.expanduser("~/v40_train_workspace/vision_v31_best.pt"),
        ):
            if os.path.isfile(vc):
                vision_ckpt = vc
                break

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        device = torch.device("cuda")
    elif getattr(args, "use_mps", False) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    shard_descs, shared_decoder = prepare_shard_descriptors(
        shard_dirs=shard_dirs,
        vision_ckpt=vision_ckpt,
        device=device,
        extract_batch_size=args.extract_batch_size,
        flow_workers=args.flow_workers,
        explicit_meta_npz=args.meta_npz,
        explicit_z_path=args.z_cache_path,
        explicit_dc_path=args.depth_cue_cache_path,
        explicit_flow_path=args.flow_cache_path,
        allow_synthetic_vision_fallback=args.allow_untrained_vision,
    )

    ds_tr = V40WorldModelDataset(shard_descs, bundle_dir=args.bundle_dir, split=0)
    ds_va = V40WorldModelDataset(shard_descs, bundle_dir=args.bundle_dir, split=1)
    if len(ds_va) == 0:
        print("[Stage2 V4.0][WARN] Val split empty; falling back to split=0 subset for validation.", flush=True)
        ds_va = ds_tr

    # Standalone Gate E evaluation mode (`--eval-gate-e-only --ckpt ...`)
    if getattr(args, "eval_gate_e_only", False):
        assert args.ckpt and os.path.isfile(args.ckpt), "--eval-gate-e-only requires --ckpt <path.pt>"
        ck_e = torch.load(args.ckpt, map_location=device, weights_only=False)
        acfg = ck_e.get("arch_config") or {"arch_preset": ck_e.get("arch_preset", args.arch_preset)}
        m_eval = WorldModelV40_CausalFlow_ActionChunk.from_arch_config(acfg).to(device)
        m_eval.load_state_dict(ck_e.get("model") or ck_e.get("model_state_dict"), strict=True)
        ge = evaluate_gate_e_dream_and_surprise(
            m_eval, shared_decoder, ds_va, device, amp_dtype,
            horizon_k=GATE_E_ROLL_K,
            max_clips=args.gate_e_clips,
            render_mp4_path=os.path.join(args.out_dir, "gate_e_dream_proof.mp4"),
            report_json_path=os.path.join(args.out_dir, "gate_e_report.json"),
            max_render_clips=6,
        )
        print(json.dumps(ge, indent=2))
        return {"gate_e": ge}

    va_indices, va_stats = build_v40_stratified_val_indices(ds_va, val_max_samples=args.val_max_samples)
    print(
        f"[V4.0 Val Stratified] N={va_stats['total']:,} | crash={va_stats['total_crash_pos']} btn_b={va_stats['btn_bucket']} "
        f"flow_yaw={va_stats['total_flow_yaw']} zero_anc={va_stats['total_zero_anchor']} "
        f"normal_neg={va_stats['total_normal_neg']} ({va_stats['normal_neg_frac']*100:.1f}%) | shards={va_stats['shard_counts']}",
        flush=True,
    )
    ds_va_sub = torch.utils.data.Subset(ds_va, va_indices)
    btn_pw = ds_tr.compute_btn_pos_weight().to(device)

    dl_va = DataLoader(ds_va_sub, batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"))
    va_cal_indices = np.linspace(0, len(ds_va) - 1, min(args.val_max_samples, len(ds_va)), dtype=int).tolist()
    dl_va_cal = DataLoader(torch.utils.data.Subset(ds_va, va_cal_indices), batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"))

    sampler = V40StratifiedBatchSampler(
        dataset=ds_tr,
        batch_size=args.batch_size,
        samples_per_epoch=min(args.samples_per_epoch, max(len(ds_tr), args.batch_size)),
        human_weight=1.0,
    )

    model = WorldModelV40_CausalFlow_ActionChunk(arch_preset=args.arch_preset, dropout=0.25).to(device)
    grid_144 = make_align_corners_false_grid(SEM_H, SEM_W, device=device, dtype=torch.float32)

    # Training-Only Critics (`0.00 ms` ANE!): Online + Frozen-EMA D_IDM & Spectral-Norm Patch Critic D_real
    d_idm = InverseDynamicsDiscriminatorV40().to(device)
    d_idm_ema = copy.deepcopy(d_idm).to(device).eval()
    for p in d_idm_ema.parameters():
        p.requires_grad_(False)
    opt_idm = torch.optim.AdamW(d_idm.parameters(), lr=3.0e-4, weight_decay=1e-2)

    d_real = SpectralNormLatentPatchCriticV40().to(device)
    opt_d_real = torch.optim.Adam(d_real.parameters(), lr=1.5e-4, betas=(0.0, 0.9))

    phase_a_epochs = max(0, min(int(args.phase_a_epochs), int(args.epochs)))
    phase_b_epochs = max(0, int(args.epochs) - phase_a_epochs)
    freeze_act_flow_b = not bool(getattr(args, "unfreeze_action_flow_in_phase_b", False))
    risk_lr = float(getattr(args, "risk_lr", 1.5e-3))

    def _build_optimizer(cur_phase_arg: str, n_phase_eps: int):
        split_info = model.set_training_phase(cur_phase_arg, freeze_action_flow_in_phase_b=freeze_act_flow_b)
        risk_ps = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("phys_risk_net.")]
        other_ps = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("phys_risk_net.")]
        groups = []
        if other_ps:
            groups.append({"params": other_ps, "lr": args.lr, "weight_decay": 2.0e-2})
        if risk_ps:
            # Dedicated higher LR for tiny 1,800-param 11D PhysRisk MLP so 24x flow losses cannot starve it!
            groups.append({"params": risk_ps, "lr": risk_lr, "weight_decay": 5.0e-3})
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_phase_eps), eta_min=1.5e-5)
        return optimizer, scheduler, split_info

    phase_a_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_phase_a_physrisk_best.pt")
    best_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_best.pt")
    last_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_last.pt")
    hist_path = os.path.join(args.out_dir, "stage2_v40_history.json")

    best_phase_a_score = -1e9
    best_phase_a_state: Optional[Dict[str, torch.Tensor]] = None
    best_overall_score = -1e9
    history: List[Dict[str, Any]] = []
    frozen_phase_b_ref: Dict[str, torch.Tensor] = {}
    global_step = 0
    critic_step = 0
    critic_warmup_active = max(1, int(args.critic_warmup_steps))

    resume_ckpt = str(getattr(args, "resume_ckpt", "") or "").strip()
    req_start_ep = int(getattr(args, "start_epoch", 0) or 0)
    start_ep = 1
    resumed_critics = False

    if resume_ckpt and os.path.isfile(resume_ckpt):
        ck_r = torch.load(resume_ckpt, map_location=device, weights_only=False)
        sd_r = ck_r.get("model") or ck_r.get("model_state_dict") or ck_r
        model.load_state_dict(sd_r, strict=True)
        ck_ep = int(ck_r.get("epoch", 0))
        start_ep = req_start_ep if req_start_ep > 0 else max(1, ck_ep + 1)
        cur_phase = "A" if start_ep <= phase_a_epochs else "B"
        if cur_phase == "B":
            sampler.set_human_weight(args.phase_b_human_weight)
        opt, sched, ph_info = _build_optimizer(cur_phase, phase_a_epochs if cur_phase == "A" else max(1, phase_b_epochs))
        if cur_phase == "B":
            frozen_phase_b_ref = _snapshot_frozen_phase_a_params(model, freeze_action_flow=freeze_act_flow_b)

        # Restore critics & optimizer state if present (wm_v40_last.pt), else warm-ramp fresh critics cleanly!
        if "d_idm" in ck_r and "d_real" in ck_r:
            d_idm.load_state_dict(ck_r["d_idm"], strict=True)
            d_idm_ema.load_state_dict(ck_r.get("d_idm_ema", ck_r["d_idm"]), strict=True)
            d_real.load_state_dict(ck_r["d_real"], strict=True)
            if "opt_idm" in ck_r:
                opt_idm.load_state_dict(ck_r["opt_idm"])
            if "opt_d_real" in ck_r:
                opt_d_real.load_state_dict(ck_r["opt_d_real"])
            resumed_critics = True

        # Only restore main optimizer if staying in same phase and param-group counts match
        if "opt" in ck_r and ck_r.get("phase") == cur_phase:
            try:
                opt.load_state_dict(ck_r["opt"])
                # Honor requested risk_lr explicitly after resume
                if len(opt.param_groups) >= 2:
                    opt.param_groups[1]["lr"] = risk_lr
                    opt.param_groups[1]["initial_lr"] = risk_lr
            except Exception as exc_o:
                print(f"[V4.0 Resume][WARN] Fresh AdamW moments (group mismatch: {exc_o})", flush=True)

        # Align cosine LR schedule cleanly to `start_ep` (exact PyTorch last_epoch = completed - 1, no double-decay!)
        completed_in_phase = (start_ep - 1) if cur_phase == "A" else max(0, start_ep - 1 - phase_a_epochs)
        if completed_in_phase > 0:
            for gi, g in enumerate(opt.param_groups):
                g["initial_lr"] = risk_lr if (gi == 1 and len(opt.param_groups) >= 2) else args.lr
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt,
                T_max=max(1, phase_a_epochs if cur_phase == "A" else max(1, phase_b_epochs)),
                eta_min=1.5e-5,
                last_epoch=completed_in_phase - 1,
            )

        global_step = int(ck_r.get("global_step", (start_ep - 1) * len(sampler)))
        if resumed_critics:
            critic_step = int(ck_r.get("critic_step", global_step))
        else:
            # Freshly initialized critics -> gentle 500-step ramp so random critics never shock resumed weights!
            critic_step = 0
            critic_warmup_active = min(critic_warmup_active, 500)

        # Preserve prior history rows (< start_ep) from stage2_v40_history.json if present
        if os.path.isfile(hist_path):
            try:
                with open(hist_path, "r") as hf:
                    old_hist = json.load(hf)
                if isinstance(old_hist, list):
                    history = [r for r in old_hist if int(r.get("epoch", 0)) < start_ep]
            except Exception:
                history = []

        # Seed Phase-A fallback state with resumed weights if resuming inside Phase A
        if cur_phase == "A":
            best_phase_a_state = copy.deepcopy(model.state_dict())

        print(
            f"[V4.0 F1 Resume] Loaded {resume_ckpt} (ckpt_ep={ck_ep}) -> resuming at Ep {start_ep}/{args.epochs} "
            f"(Ph-{cur_phase}, critics_restored={resumed_critics}, critic_warmup={critic_warmup_active}, "
            f"risk_lr={risk_lr:.1e}, preserved_hist={len(history)} eps)",
            flush=True,
        )
    else:
        if resume_ckpt:
            raise FileNotFoundError(f"--resume-ckpt not found: {resume_ckpt}")
        cur_phase = "A" if phase_a_epochs > 0 else "B"
        if cur_phase == "B":
            sampler.set_human_weight(args.phase_b_human_weight)
        opt, sched, ph_info = _build_optimizer(cur_phase, phase_a_epochs if cur_phase == "A" else max(1, phase_b_epochs))
        if cur_phase == "B":
            frozen_phase_b_ref = _snapshot_frozen_phase_a_params(model, freeze_action_flow=freeze_act_flow_b)

    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[V4.0 Stage2] WorldModelV40[{args.arch_preset}] ({n_params_m:.3f}M) | shards={len(shard_descs)} total_N={ds_tr.total_n:,} "
        f"| human_tr={sampler.n_human:,} | PhaseA=1..{phase_a_epochs} PhaseB={phase_a_epochs+1}..{args.epochs} "
        f"| start_ep={start_ep} | lr={args.lr:.1e} risk_lr={risk_lr:.1e} | PhB_human_w={args.phase_b_human_weight}x | quotas={sampler.get_quotas()}",
        flush=True,
    )

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.time()
        target_phase = "A" if ep <= phase_a_epochs else "B"
        if target_phase == "B" and cur_phase == "A":
            if best_phase_a_state is not None:
                model.load_state_dict(best_phase_a_state, strict=True)
                print(
                    f"[V4.0 Phase Transition] Loaded peak Phase-A Physics+GateA+GateE+PhysRisk11 ckpt (phys_score={best_phase_a_score:.4f})!",
                    flush=True,
                )
            cur_phase = "B"
            opt, sched, ph_info = _build_optimizer("B", max(1, phase_b_epochs))
            frozen_phase_b_ref = _snapshot_frozen_phase_a_params(model, freeze_action_flow=freeze_act_flow_b)
            ph_b_quotas = sampler.set_human_weight(args.phase_b_human_weight)
            best_overall_score = -1e9
            print(
                f"[V4.0 Phase B Freeze] Frozen physics/risk trunk ({ph_info}) | "
                f"Human Masterclass boosted {args.phase_b_human_weight}x -> quotas={ph_b_quotas}!",
                flush=True,
            )

        cur_roll_k = get_rollout_curriculum_k(ep, phase_a_epochs, max_k=args.rollout_max_k) if cur_phase == "A" else 1
        ds_tr.set_phase_mode(cur_phase, cur_roll_k)
        ds_tr.evict_frames_from_page_cache()
        sampler.set_epoch(ep)
        dl_kwargs: Dict[str, Any] = {"batch_sampler": sampler, "num_workers": args.workers, "pin_memory": (device.type == "cuda")}
        if args.workers > 0:
            dl_kwargs["prefetch_factor"] = 2
        dl_tr = DataLoader(ds_tr, **dl_kwargs)
        total_steps_ep = len(dl_tr)

        model.train()
        if cur_phase == "B":
            model.eval_frozen_phase_b_modules(freeze_action_flow=freeze_act_flow_b)
        shared_decoder.eval()

        tr_logs = []
        d_idm_losses, d_real_losses = [], []
        t_ep_loop = time.time()
        for step_i, batch in enumerate(dl_tr, start=1):
            global_step += 1
            if cur_phase == "A":
                critic_step += 1
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            adv_scale = min(1.0, float(critic_step) / float(max(1, critic_warmup_active))) if cur_phase == "A" else 0.0

            opt.zero_grad(set_to_none=True)
            loss, lg, c_pay = compute_v40_wm_loss(
                model=model,
                shared_decoder=shared_decoder,
                batch=b,
                btn_pw=btn_pw,
                grid_144=grid_144,
                amp_dtype=amp_dtype,
                device_type=device.type,
                phase=cur_phase,
                rollout_k=cur_roll_k,
                d_idm_ema=d_idm_ema if cur_phase == "A" else None,
                d_real=d_real if cur_phase == "A" else None,
                adv_scale=adv_scale,
                cf_batch_size=args.cf_batch_size,
                tier2_risk_w=args.tier2_risk_w,
                run_rollout_and_cf=True,
            )
            assert torch.isfinite(loss), f"Non-finite training loss at ep={ep} phase={cur_phase}: {loss.item()}"
            loss.backward()
            # Separate gradient clipping for tiny 1,800-param `phys_risk_net` so 24x flow grads NEVER starve it!
            other_grad_ps = [
                p for n, p in model.named_parameters()
                if p.requires_grad and p.grad is not None and not n.startswith("phys_risk_net.")
            ]
            risk_grad_ps = [
                p for n, p in model.named_parameters()
                if p.requires_grad and p.grad is not None and n.startswith("phys_risk_net.")
            ]
            if other_grad_ps:
                torch.nn.utils.clip_grad_norm_(other_grad_ps, 1.5)
            if risk_grad_ps:
                torch.nn.utils.clip_grad_norm_(risk_grad_ps, 1.5)
            opt.step()
            tr_logs.append(lg)

            # Phase A: Update online D_IDM (-> EMA) & Spectral-Norm Patch Critic D_real!
            if cur_phase == "A" and c_pay["roll_z_det"] is not None:
                c_res = step_critics_phase_a(
                    d_idm=d_idm,
                    d_idm_ema=d_idm_ema,
                    opt_idm=opt_idm,
                    d_real=d_real,
                    opt_d_real=opt_d_real,
                    batch=b,
                    roll_z_fake_det=c_pay["roll_z_det"],
                    roll_valid=b["roll_valid"],
                    cf_z_plus_det=c_pay["cf_z_plus_det"],
                    cf_z_minus_det=c_pay["cf_z_minus_det"],
                    amp_dtype=amp_dtype,
                    device_type=device.type,
                    global_step=global_step,
                )
                d_idm_losses.append(c_res["d_idm_loss"])
                d_real_losses.append(c_res["d_real_loss"])

            if step_i == 1 or (step_i % 250 == 0) or step_i == total_steps_ep:
                el = max(1e-3, time.time() - t_ep_loop)
                it_s = step_i / el
                eta_m = max(0.0, (total_steps_ep - step_i) / max(1e-4, it_s)) / 60.0
                avg_l = float(np.mean([d["loss"] for d in tr_logs[-50:]]))
                avg_idm = float(np.mean(d_idm_losses[-50:])) if d_idm_losses else 0.0
                avg_dr = float(np.mean(d_real_losses[-50:])) if d_real_losses else 0.0
                ar_sc_str = ""
                if cur_roll_k >= 2:
                    avg_e1 = float(np.mean([d["ar_tf_e1"] for d in tr_logs[-50:]]))
                    avg_drf = float(np.mean([d["ar_drift"] for d in tr_logs[-50:]]))
                    avg_wp = float(np.mean([d["ar_w_pred"] for d in tr_logs[-50:]]))
                    ar_sc_str = f" | ar(e1={avg_e1:.3f} drf={avg_drf:.3f} wp={avg_wp:.2f})"
                print(
                    f"  [Ep {ep:02d}/{args.epochs} | Ph{cur_phase} K={cur_roll_k}] step {step_i}/{total_steps_ep} "
                    f"| loss={avg_l:.3f}{ar_sc_str} | d_idm={avg_idm:.3f} | d_real={avg_dr:.3f} | {it_s:.2f} it/s | eta={eta_m:.1f}m",
                    flush=True,
                )

        sched.step()

        frozen_drift = _max_frozen_param_drift(model, frozen_phase_b_ref) if cur_phase == "B" else 0.0
        assert frozen_drift == 0.0, f"Phase B frozen physics weight drift detected: {frozen_drift:.3e}!"

        # Deterministic Validation + Every-Epoch Gate A + Lightweight Gate E Audit
        model.eval()
        shared_decoder.eval()
        va_logs = []
        r_logits, r_gts, r_softs = [], [], []
        b_logits, b_gts = [], []
        m_logits, m_gts, m_ang_errs = [], [], []
        sk_preds, sk_gts = [], []
        sd_logits, sd_gts = [], []
        tri_sup_probs = []
        act_maes, chunk_maes, sp_v_errs, zero_anc_errs, yaw_errs = [], [], [], [], []
        epe1_l, epe5_l, epe10_l, cos5_l = [], [], [], []
        ssim_w1_l, ssim_c1_l, ssim_w5_l, ssim_c5_l, ssim_b5_l = [], [], [], [], []
        gate_a_records: List[Dict[str, float]] = []

        with torch.no_grad():
            for batch in dl_va:
                b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                _, lg, out, _, flow_5f, flow_10f, warp_1, warp_5, _ = compute_v40_wm_loss(
                    model=model,
                    shared_decoder=shared_decoder,
                    batch=b,
                    btn_pw=btn_pw,
                    grid_144=grid_144,
                    amp_dtype=amp_dtype,
                    device_type=device.type,
                    phase=cur_phase,
                    rollout_k=cur_roll_k,
                    d_idm_ema=d_idm_ema if cur_phase == "A" else None,
                    d_real=d_real if cur_phase == "A" else None,
                    adv_scale=1.0 if cur_phase == "A" else 0.0,
                    cf_batch_size=args.cf_batch_size,
                    tier2_risk_w=args.tier2_risk_w,
                    run_rollout_and_cf=True,
                    return_preds=True,
                )
                va_logs.append(lg)

                gate_a_records.append(
                    evaluate_gate_a_counterfactual(
                        model, z_now=b["z_seq"][:, -1], z_vel=out["z_vel"], h_now=out["h_now"], ego_speed=out["ego_speed"]
                    )
                )

                e1, _, _ = _flow_epe_and_cos(out["flow_1f"], b["flow_gt_1f"], b["valid_f1"])
                e5, _, c5 = _flow_epe_and_cos(flow_5f, b["flow_gt_5f"], b["valid_f5"])
                e10, _, _ = _flow_epe_and_cos(flow_10f, b["flow_gt_10f"], b["valid_f10"])
                if len(e1):
                    epe1_l.append(e1)
                if len(e5):
                    epe5_l.append(e5)
                if len(e10):
                    epe10_l.append(e10)
                if len(c5):
                    cos5_l.append(c5)

                now_144 = b["img_now_144"].float()
                blur_144 = dumb_blur_torch(now_144)
                gt1_144 = b["img_next_144"].float()
                gt5_144 = b["img_next5_144"].float()
                m1 = b["valid_f1"].squeeze(-1) > 0.5
                if m1.any():
                    ssim_w1_l.append(ssim_batch_torch(warp_1.float().clamp(0, 1)[m1], gt1_144[m1]).cpu().numpy())
                    ssim_c1_l.append(ssim_batch_torch(now_144[m1], gt1_144[m1]).cpu().numpy())
                m5 = b["valid_f5"].squeeze(-1) > 0.5
                if m5.any():
                    ssim_w5_l.append(ssim_batch_torch(warp_5.float().clamp(0, 1)[m5], gt5_144[m5]).cpu().numpy())
                    ssim_c5_l.append(ssim_batch_torch(now_144[m5], gt5_144[m5]).cpu().numpy())
                    ssim_b5_l.append(ssim_batch_torch(blur_144[m5], gt5_144[m5]).cpu().numpy())

                pm = b["policy_weight"].float() > 0.05
                if pm.any():
                    act_maes.append((out["act_cont"].float()[pm] - b["a_target"][:, :6].float()[pm]).abs().mean(dim=-1).cpu().numpy())
                cm = b["a_chunk_pw"].float() > 0.05
                if cm.any():
                    chunk_err = (out["act_chunk"].float() - b["a_chunk_gt"].float()).abs().mean(dim=-1)
                    chunk_maes.append(chunk_err[cm].cpu().numpy())

                sp_m = b["has_speed_lbl"].squeeze(-1) > 0.5
                if sp_m.any():
                    sp_v_errs.append((out["ego_speed"].float()[sp_m, 0] - b["ego_speed_gt"].float()[sp_m, 0]).abs().cpu().numpy())
                za_m = b["ego_zero_anchor"].squeeze(-1) > 0.5
                if za_m.any():
                    zero_anc_errs.append(out["ego_speed"].float()[za_m, 0].abs().cpu().numpy())
                yw_m = b["has_flow_yaw"].squeeze(-1) > 0.5
                if yw_m.any():
                    yaw_errs.append((out["flow_yaw_rate"].float()[yw_m, 0] - b["flow_yaw_gt"].float()[yw_m, 0]).abs().cpu().numpy())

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

                sk_m = b["skill_id_12"] >= 0
                if sk_m.any():
                    sk_preds.append(out["skill_logits"].argmax(dim=-1)[sk_m].cpu().numpy())
                    sk_gts.append(b["skill_id_12"][sk_m].cpu().numpy())

                sd_logits.append(out["stage_done_logit"].squeeze(-1).float().cpu().numpy())
                sd_gts.append(b["stage_done_gt"].squeeze(-1).float().cpu().numpy())

                ts_m = b["tri_suppress"] > 0.5
                if ts_m.any():
                    tri_sup_probs.append(torch.sigmoid(out["act_btn_logits"].float()[ts_m, BTN_IDX_TRIANGLE]).cpu().numpy())

        # Fast Gate E closed-loop +10f dream check every epoch (no MP4 during loop; full MP4 after training!)
        gate_e_val = evaluate_gate_e_dream_and_surprise(
            model=model,
            shared_decoder=shared_decoder,
            dataset=ds_va,
            device=device,
            amp_dtype=amp_dtype,
            horizon_k=GATE_E_ROLL_K,
            max_clips=min(args.gate_e_clips, 24),
            render_mp4_path="",
        )
        # Drop validation RGB pages immediately so 25.1 GiB `z_wm` stays RAM-hot across all 16 epochs!
        ds_va.evict_frames_from_page_cache()

        vm = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        tm_loss = round(float(np.mean([d["loss"] for d in tr_logs])), 4) if tr_logs else 0.0

        epe1 = float(np.mean(np.concatenate(epe1_l))) if epe1_l else 0.0
        epe5 = float(np.mean(np.concatenate(epe5_l))) if epe5_l else 0.0
        epe10 = float(np.mean(np.concatenate(epe10_l))) if epe10_l else 0.0
        cos5 = float(np.mean(np.concatenate(cos5_l))) if cos5_l else 0.0
        sw1 = float(np.mean(np.concatenate(ssim_w1_l))) if ssim_w1_l else 0.0
        sc1 = float(np.mean(np.concatenate(ssim_c1_l))) if ssim_c1_l else 0.0
        sw5 = float(np.mean(np.concatenate(ssim_w5_l))) if ssim_w5_l else 0.0
        sc5 = float(np.mean(np.concatenate(ssim_c5_l))) if ssim_c5_l else 0.0
        sb5 = float(np.mean(np.concatenate(ssim_b5_l))) if ssim_b5_l else 0.0

        gate_a_epe = float(np.mean([g["epe_div_px_5f"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_dx = float(np.mean([g["dx_abs_px_5f"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_flip = float(np.mean([g["sign_flip_rate"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_sym = float(np.mean([g["sym_err_px"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_z0 = float(np.max([g["zero_at_zero_max"] for g in gate_a_records])) if gate_a_records else 0.0
        assert gate_a_z0 < 1e-7, f"Gate A zero-at-zero violated: {gate_a_z0:.3e}"

        rl = np.concatenate(r_logits) if r_logits else np.zeros((1,))
        rg = np.concatenate(r_gts) if r_gts else np.zeros((1,))
        rs = np.concatenate(r_softs) if r_softs else rg
        rp = 1.0 / (1.0 + np.exp(-np.clip(rl, -20, 20)))
        r_auc = tie_safe_auroc_np(rp, rg)
        r_auc_soft = tie_safe_auroc_np(rp, (rs >= 0.40).astype(np.float32))
        val_risk_bce = (
            float(
                F.binary_cross_entropy_with_logits(
                    torch.from_numpy(rl.astype(np.float64)),
                    torch.from_numpy(np.clip(rs.astype(np.float64), 0.0, 1.0)),
                ).item()
            )
            if r_logits
            else 0.0
        )

        val_act_mae = float(np.mean(np.concatenate(act_maes))) if act_maes else 0.0
        val_chunk_mae = float(np.mean(np.concatenate(chunk_maes))) if chunk_maes else val_act_mae
        val_ego_speed_mae = float(np.mean(np.concatenate(sp_v_errs))) if sp_v_errs else 0.0
        val_zero_anc_mae = float(np.mean(np.concatenate(zero_anc_errs))) if zero_anc_errs else 0.0
        val_flow_yaw_mae = float(np.mean(np.concatenate(yaw_errs))) if yaw_errs else 0.0

        bl = np.concatenate(b_logits, axis=0) if b_logits else np.zeros((1, NUM_BUTTONS))
        bg = np.concatenate(b_gts, axis=0) if b_gts else np.zeros((1, NUM_BUTTONS))
        bp = 1.0 / (1.0 + np.exp(-np.clip(bl, -20, 20)))
        btn_prauc = average_precision_np(bp, bg)
        btn_top1_active, _ = button_active_metrics_np(bp, bg)

        ml = np.concatenate(m_logits) if m_logits else np.zeros((1,))
        mg = np.concatenate(m_gts) if m_gts else np.zeros((1,))
        m_auc = tie_safe_auroc_np(1.0 / (1.0 + np.exp(-np.clip(ml, -20, 20))), mg)
        mem_ang_deg = float(np.mean(np.concatenate(m_ang_errs))) if m_ang_errs else 90.0

        skill_acc = float((np.concatenate(sk_preds) == np.concatenate(sk_gts)).mean()) if sk_preds else 0.0
        sdl = np.concatenate(sd_logits) if sd_logits else np.zeros((1,))
        sdg = np.concatenate(sd_gts) if sd_gts else np.zeros((1,))
        sdp = 1.0 / (1.0 + np.exp(-np.clip(sdl, -20, 20)))
        stage_done_f1, _, _ = bin_f1_np(sdp, sdg, 0.5)

        tri_arr = np.concatenate(tri_sup_probs) if tri_sup_probs else np.zeros((0,), dtype=np.float32)
        tri_ft = float((tri_arr > 0.5).mean()) if len(tri_arr) > 0 else 0.0

        ssim1_gain = sw1 - sc1
        ssim5_gain = sw5 - max(sc5, sb5)

        # Phase A Selection: Peak Gate A + Gate E (+10f self-rolled dream) + AUC_hard + Speed/Flow!
        phys_score = round(
            0.20 * vm["psnr_pred"]
            + 4.0 * ssim1_gain
            + 6.0 * ssim5_gain
            - 0.35 * epe1
            - 0.25 * epe5
            + 1.0 * cos5
            + 0.45 * min(gate_a_epe, 3.0)
            + 0.65 * gate_a_flip
            + 1.50 * gate_e_val["cos_5"]
            + 1.80 * gate_e_val["cos_10"]
            - 1.20 * gate_e_val["l1_10"]
            + 0.80 * min(gate_e_val["opp_l1_div_5"], 0.5)
            + 1.30 * r_auc
            + 1.20 * r_auc_soft
            - 1.20 * val_risk_bce
            - 1.50 * val_ego_speed_mae
            - 1.50 * val_zero_anc_mae
            - 0.40 * val_flow_yaw_mae,
            4,
        )
        overall_score = round(
            phys_score
            + 0.9 * btn_prauc
            + 0.6 * m_auc
            - 0.02 * mem_ang_deg
            + 0.6 * skill_acc
            + 0.5 * stage_done_f1
            + 0.5 * vm["dpo_win"]
            - 2.6 * val_chunk_mae
            - 1.5 * tri_ft,
            4,
        )

        row = {
            "epoch": ep,
            "phase": cur_phase,
            "rollout_k": cur_roll_k,
            "human_sampler_weight": sampler.human_weight,
            "quotas": sampler.get_quotas(),
            "sec": round(time.time() - t0, 2),
            "train_loss": tm_loss,
            "train_ar_tf_e1": round(float(np.mean([d["ar_tf_e1"] for d in tr_logs])), 4) if tr_logs else 0.0,
            "train_ar_drift": round(float(np.mean([d["ar_drift"] for d in tr_logs])), 4) if tr_logs else 0.0,
            "train_ar_w_pred": round(float(np.mean([d["ar_w_pred"] for d in tr_logs])), 4) if tr_logs else 0.0,
            "train_d_idm_loss": round(float(np.mean(d_idm_losses)), 4) if d_idm_losses else 0.0,
            "train_d_real_loss": round(float(np.mean(d_real_losses)), 4) if d_real_losses else 0.0,
            "frozen_phase_a_drift": frozen_drift,
            "val": vm,
            "val_flow_epe_1f": round(epe1, 3),
            "val_flow_epe_5f": round(epe5, 3),
            "val_flow_epe_10f": round(epe10, 3),
            "val_flow_cos_5f": round(cos5, 4),
            "val_warp_ssim_1f": round(sw1, 4),
            "val_warp_ssim_5f": round(sw5, 4),
            "val_gate_a_epe_px_5f": round(gate_a_epe, 4),
            "val_gate_a_dx_px_5f": round(gate_a_dx, 4),
            "val_gate_a_sign_flip_rate": round(gate_a_flip, 4),
            "val_gate_a_sym_err_px": round(gate_a_sym, 4),
            "val_gate_a_zero_at_zero_max": gate_a_z0,
            "val_gate_e_cos_5": gate_e_val["cos_5"],
            "val_gate_e_cos_10": gate_e_val["cos_10"],
            "val_gate_e_l1_5": gate_e_val["l1_5"],
            "val_gate_e_l1_10": gate_e_val["l1_10"],
            "val_gate_e_tf_l1_5": gate_e_val["tf_l1_5"],
            "val_gate_e_tf_l1_10": gate_e_val["tf_l1_10"],
            "val_gate_e_pure_drift_l1_5": gate_e_val["pure_drift_l1_5"],
            "val_gate_e_pure_drift_l1_10": gate_e_val["pure_drift_l1_10"],
            "val_gate_e_drift_ratio_10": gate_e_val["drift_ratio_10"],
            "val_gate_e_tf_cos_curve": gate_e_val["tf_cos_curve"],
            "val_gate_e_tf_l1_curve": gate_e_val["tf_l1_curve"],
            "val_gate_e_pure_drift_l1_curve": gate_e_val["pure_drift_l1_curve"],
            "val_gate_e_opp_div_5": gate_e_val["opp_l1_div_5"],
            "val_gate_e_surprise_crash_auroc": gate_e_val["surprise"].get("surprise_crash_auroc", 0.5),
            "val_act_mae": round(val_act_mae, 4),
            "val_chunk_mae": round(val_chunk_mae, 4),
            "val_dpo_win": round(vm["dpo_win"], 4),
            "val_ego_speed_mae": round(val_ego_speed_mae, 4),
            "val_zero_speed_anchor_mae": round(val_zero_anc_mae, 4),
            "val_flow_yaw_mae": round(val_flow_yaw_mae, 4),
            "val_risk_bce": round(val_risk_bce, 4),
            "val_risk_auc": round(r_auc, 4),
            "val_risk_auc_soft": round(r_auc_soft, 4),
            "val_btn_prauc": round(btn_prauc, 4),
            "val_btn_top1_active": round(btn_top1_active, 4),
            "val_mem_hit_auroc": round(m_auc, 4),
            "val_mem_ang_err_deg": round(mem_ang_deg, 2),
            "val_skill12_acc": round(skill_acc, 4),
            "val_stage_done_f1": round(stage_done_f1, 4),
            "val_tri_sup_leak": round(tri_ft, 4),
            "phys_score": phys_score,
            "score": overall_score,
        }
        history.append(row)

        print(
            f"[V4.0 Ep {ep:02d}/{args.epochs} Ph-{cur_phase} K={cur_roll_k}] ({row['sec']}s) tr={tm_loss:.3f} "
            f"phys={phys_score:.3f} score={overall_score:.3f} drift={frozen_drift:.1e} | "
            f"GateA(EPE={gate_a_epe:.3f}px flip={gate_a_flip*100:.1f}% z0={gate_a_z0:.1e}) | "
            f"GateE(cos5/10={gate_e_val['cos_5']:.3f}/{gate_e_val['cos_10']:.3f} L1_10={gate_e_val['l1_10']:.3f} "
            f"tfL1_10={gate_e_val['tf_l1_10']:.3f} drift10={gate_e_val['pure_drift_l1_10']:.3f} dr={gate_e_val['drift_ratio_10']:.2f} "
            f"opp5={gate_e_val['opp_l1_div_5']:.3f}) | "
            f"IDM={row['train_d_idm_loss']:.3f} Dreal={row['train_d_real_loss']:.3f} | "
            f"RiskAUC={r_auc:.3f}/{r_auc_soft:.3f} SpMAE={val_ego_speed_mae:.4f} | "
            f"ChunkMAE={val_chunk_mae:.4f} DPO={vm['dpo_win']*100:.1f}% BtnAP={btn_prauc:.3f} Skill12={skill_acc*100:.1f}%",
            flush=True,
        )

        saved_new_phase_a = False
        if cur_phase == "A" and phys_score >= best_phase_a_score:
            best_phase_a_score = phys_score
            best_phase_a_state = copy.deepcopy(model.state_dict())
            saved_new_phase_a = True
            torch.save(
                {
                    "arch": "WorldModelV40_CausalFlow_ActionChunk",
                    "arch_preset": model.arch_preset,
                    "arch_config": model.get_arch_config(),
                    "variant": "v40_phase_a",
                    "epoch": ep,
                    "phase": cur_phase,
                    "phys_score": phys_score,
                    "model": best_phase_a_state,
                    "model_state_dict": best_phase_a_state,
                    "val_metrics": row,
                },
                phase_a_ckpt_path,
            )

        active_sel_score = overall_score if cur_phase == "B" else phys_score
        saved_new_best = False
        if active_sel_score >= best_overall_score:
            best_overall_score = active_sel_score
            sd_now = model.state_dict()
            saved_new_best = True
            torch.save(
                {
                    "arch": "WorldModelV40_CausalFlow_ActionChunk",
                    "arch_preset": model.arch_preset,
                    "arch_config": model.get_arch_config(),
                    "variant": "v40",
                    "depth_cue_dim": DEPTH_CUE_DIM,
                    "phys_risk_dim": PHYS_RISK_DIM,
                    "action_chunk_h": ACTION_CHUNK_H,
                    "num_skills_12": NUM_SKILLS_12,
                    "skill_names_12": list(SKILL_NAMES_12),
                    "model": sd_now,
                    "model_state_dict": sd_now,
                    "epoch": ep,
                    "phase": cur_phase,
                    "score": overall_score,
                    "phys_score": phys_score,
                    "val_metrics": row,
                },
                best_ckpt_path,
            )

        # Always save full resumable `wm_v40_last.pt` (model + critics + optimizers + step counters) each epoch!
        sd_last = model.state_dict()
        torch.save(
            {
                "arch": "WorldModelV40_CausalFlow_ActionChunk",
                "arch_preset": model.arch_preset,
                "arch_config": model.get_arch_config(),
                "variant": "v40_last",
                "epoch": ep,
                "phase": cur_phase,
                "global_step": global_step,
                "critic_step": critic_step,
                "score": overall_score,
                "phys_score": phys_score,
                "model": sd_last,
                "model_state_dict": sd_last,
                "opt": opt.state_dict(),
                "d_idm": d_idm.state_dict(),
                "d_idm_ema": d_idm_ema.state_dict(),
                "d_real": d_real.state_dict(),
                "opt_idm": opt_idm.state_dict(),
                "opt_d_real": opt_d_real.state_dict(),
                "val_metrics": row,
            },
            last_ckpt_path,
        )

        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)
        if args.gcs_dir:
            _gcs_sync_file(hist_path, args.gcs_dir.rstrip("/") + "/stage2_v40_history.json")
            _gcs_sync_file(last_ckpt_path, args.gcs_dir.rstrip("/") + "/" + os.path.basename(last_ckpt_path))
            if saved_new_best and os.path.isfile(best_ckpt_path):
                _gcs_sync_file(best_ckpt_path, args.gcs_dir.rstrip("/") + "/" + os.path.basename(best_ckpt_path))
            if saved_new_phase_a and os.path.isfile(phase_a_ckpt_path):
                _gcs_sync_file(phase_a_ckpt_path, args.gcs_dir.rstrip("/") + "/" + os.path.basename(phase_a_ckpt_path))

    # =========================================================================
    # Post-Hoc Validation Temperature Calibration + Final Gate E + 3-Col MP4 Proof!
    # =========================================================================
    ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    # Calibration never uses RGB — skip frames reads during dl_va_cal, then restore real RGB for Gate E!
    prev_va_skip_rgb = ds_va.skip_rgb
    ds_va.skip_rgb = True
    r_l, r_g_soft, b_l, b_g, m_l, m_g, sd_l, sd_g, sk_l, sk_g = [], [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl_va_cal:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rc, rs = compute_continuous_rope(b["dt_seq"], model.head_dim)
            out = model(
                b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                b["ivec"], b["nav_hint"], b["dt_next"],
                b["obj_mem_slots"], b["obj_mem_mask"],
                depth_cue=b["depth_cue"], a_exec=b["a_target"], audio_feat8=b["audio_feat8"],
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
            sd_l.append(out["stage_done_logit"].squeeze(-1).float().cpu().numpy())
            sd_g.append(b["stage_done_gt"].squeeze(-1).float().cpu().numpy())
            skm = b["skill_id_12"] >= 0
            if skm.any():
                sk_l.append(out["skill_logits"].float()[skm].cpu().numpy())
                sk_g.append(b["skill_id_12"][skm].cpu().numpy())
    ds_va.skip_rgb = prev_va_skip_rgb

    tr_t, rn0, rn1 = fit_temperature_1d(np.concatenate(r_l), np.concatenate(r_g_soft), soft=True) if r_l else (1.0, 0.0, 0.0)
    tb_t, bn0, bn1 = fit_temperature_1d(np.concatenate(b_l), np.concatenate(b_g), soft=False) if b_l else (1.0, 0.0, 0.0)
    tm_t, mn0, mn1 = fit_temperature_1d(np.concatenate(m_l), np.concatenate(m_g), soft=False) if m_l else (1.0, 0.0, 0.0)
    tsd_t, sdn0, sdn1 = fit_temperature_1d(np.concatenate(sd_l), np.concatenate(sd_g), soft=False) if sd_l else (1.0, 0.0, 0.0)
    if sk_l:
        sk_lt = torch.from_numpy(np.concatenate(sk_l, axis=0).astype(np.float32))
        sk_gt = torch.from_numpy(np.concatenate(sk_g, axis=0).astype(np.int64))
        skn0 = float(F.cross_entropy(sk_lt, sk_gt).item())
        tsk_t, skn1 = 1.0, skn0
        for cand_t in np.linspace(0.35, 4.0, 74):
            val_ce = float(F.cross_entropy(sk_lt / float(cand_t), sk_gt).item())
            if val_ce < skn1:
                skn1 = val_ce
                tsk_t = float(cand_t)
    else:
        tsk_t, skn0, skn1 = 1.0, 0.0, 0.0

    model.temp_risk.fill_(tr_t)
    model.temp_btn.fill_(tb_t)
    model.temp_mem.fill_(tm_t)
    model.temp_stage_done.fill_(tsd_t)
    model.temp_skill.fill_(tsk_t)

    gate_e_mp4 = os.path.join(args.out_dir, "gate_e_dream_proof.mp4")
    gate_e_json = os.path.join(args.out_dir, "gate_e_report.json")
    gate_e_final = evaluate_gate_e_dream_and_surprise(
        model=model,
        shared_decoder=shared_decoder,
        dataset=ds_va,
        device=device,
        amp_dtype=amp_dtype,
        horizon_k=GATE_E_ROLL_K,
        max_clips=args.gate_e_clips,
        render_mp4_path=gate_e_mp4,
        report_json_path=gate_e_json,
        max_render_clips=min(6, args.gate_e_clips),
    )

    cal_sd = model.state_dict()
    ck["model"] = cal_sd
    ck["model_state_dict"] = cal_sd
    ck["gate_e"] = gate_e_final
    ck["calibration"] = {
        "temp_risk": round(tr_t, 4),
        "risk_nll_before_after": [round(rn0, 4), round(rn1, 4)],
        "temp_btn": round(tb_t, 4),
        "btn_nll_before_after": [round(bn0, 4), round(bn1, 4)],
        "temp_mem": round(tm_t, 4),
        "mem_nll_before_after": [round(mn0, 4), round(mn1, 4)],
        "temp_stage_done": round(tsd_t, 4),
        "stage_done_nll_before_after": [round(sdn0, 4), round(sdn1, 4)],
        "temp_skill": round(tsk_t, 4),
        "skill_nll_before_after": [round(skn0, 4), round(skn1, 4)],
    }
    torch.save(ck, best_ckpt_path)

    if args.gcs_dir:
        base_g = args.gcs_dir.rstrip("/")
        _gcs_sync_file(best_ckpt_path, f"{base_g}/checkpoints/")
        _gcs_sync_file(phase_a_ckpt_path, f"{base_g}/checkpoints/")
        _gcs_sync_file(hist_path, f"{base_g}/logs/")
        _gcs_sync_file(gate_e_json, f"{base_g}/logs/")
        _gcs_sync_file(gate_e_mp4, f"{base_g}/videos/")

    print(
        f"[V4.0 Stage2 DONE] Saved {best_ckpt_path} | best_ep={ck['epoch']} | "
        f"GateE(cos5/10={gate_e_final['cos_5']:.3f}/{gate_e_final['cos_10']:.3f} mp4={gate_e_final['mp4_path']}) | "
        f"cal={json.dumps(ck['calibration'])}",
        flush=True,
    )
    return {
        "best_ckpt": best_ckpt_path,
        "history": history,
        "calibration": ck["calibration"],
        "gate_e": gate_e_final,
    }


def _build_synthetic_v40_mini_shard(shard_dir: str, n_frames: int = 120, ep_base: int = 9001, with_human: bool = True) -> None:
    """Create a realistic 2-episode (Train + Val) synthetic V4.0 shard exercising ALL V4.0 signals & Gate E (+10f)."""
    os.makedirs(shard_dir, exist_ok=True)
    rng = np.random.default_rng(20261227 + ep_base)
    mm = np.memmap(
        os.path.join(shard_dir, "frames_288x512_rgb.u8"),
        dtype=np.uint8,
        mode="w+",
        shape=(n_frames, IMG_H, IMG_W, 3),
    )

    ep_id = np.zeros((n_frames,), dtype=np.int32)
    split_id = np.zeros((n_frames,), dtype=np.uint8)
    half = n_frames // 2
    ep_id[:half] = ep_base
    ep_id[half:] = ep_base + 1
    split_id[:half] = 0
    split_id[half:] = 1

    ts_sec = np.zeros((n_frames,), dtype=np.float32)
    act16 = np.zeros((n_frames, ACT_DIM), dtype=np.float32)
    k6_neg = np.zeros((n_frames, ACT_DIM), dtype=np.float32)
    has_k6 = np.zeros((n_frames,), dtype=np.uint8)
    pw = np.ones((n_frames,), dtype=np.float32)
    zero_anc = np.zeros((n_frames,), dtype=np.uint8)
    skill_12 = np.zeros((n_frames,), dtype=np.int8)
    stage_done = np.zeros((n_frames,), dtype=np.float32)
    has_sd = np.ones((n_frames,), dtype=np.uint8)
    risk05 = np.zeros((n_frames,), dtype=np.uint8)
    risk_soft = np.zeros((n_frames,), dtype=np.float32)
    stuck_f = np.zeros((n_frames,), dtype=np.uint8)
    gs13 = np.zeros((n_frames, 13), dtype=np.uint8)
    gs13[:, 3] = 1
    aud8 = np.zeros((n_frames, AUDIO_FEAT_DIM), dtype=np.float32)
    has_aud = np.ones((n_frames,), dtype=np.uint8)
    flow_yaw = np.zeros((n_frames,), dtype=np.float32)
    has_yaw = np.ones((n_frames,), dtype=np.uint8)
    is_human = np.zeros((n_frames,), dtype=np.uint8)

    x_offset = 0.0
    for i in range(n_frames):
        loc = i if i < half else (i - half)
        if loc == 0:
            x_offset = 0.0
        ts_sec[i] = loc * 0.04

        is_stationary = loc >= (half - 8)
        is_open_loop_weave = loc < 8
        lx = 0.0 if is_stationary else float(0.85 * math.sin(loc * 0.35))
        r2 = 0.0 if is_stationary else 0.70
        l2 = 0.85 if (half - 16 <= loc < half - 8) else 0.0

        act16[i, 0] = lx
        act16[i, 4] = r2
        act16[i, 5] = l2

        if is_open_loop_weave:
            pw[i] = 0.0
        if is_stationary:
            zero_anc[i] = 1
        if with_human and (18 <= loc < 34):
            is_human[i] = 1

        if not is_open_loop_weave and (loc % 3 == 0):
            has_k6[i] = 1
            k6_neg[i] = act16[i].copy()
            k6_neg[i, 2] = 0.65
            k6_neg[i, 4] = 0.95
            k6_neg[i, 5] = 0.0
            k6_neg[i, 9] = 1.0

        skill_12[i] = int(loc % NUM_SKILLS_12)
        if loc in (16, 17, 36, 37):
            stage_done[i] = 1.0
        if half - 18 <= loc < half - 11:
            risk05[i] = 1
            risk_soft[i] = 0.90
            aud8[i, 2] = 0.85
        else:
            risk_soft[i] = 0.08
        if half - 24 <= loc < half - 18:
            stuck_f[i] = 1

        aud8[i, 0] = 0.45
        aud8[i, 1] = r2 * 0.8
        flow_yaw[i] = float(np.clip(lx * 0.9, -2.0, 2.0))

        if not is_stationary:
            x_offset += lx * 7.5
        img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        img[:115, :] = (135, 165, 210)
        img[115:, :] = (64, 68, 74)
        for pillar in range(8):
            px = int((pillar * 64 - x_offset) % (IMG_W - 20))
            img[95:245, px : px + 16] = (210 - pillar * 12, 165, 90 + pillar * 15)
        img += rng.integers(0, 5, size=img.shape, dtype=np.uint8)
        mm[i] = img

    mm.flush()
    cam_pose = np.zeros((n_frames, 3), dtype=np.float32)
    cam_pose[:, 1] = 0.42

    drop_mask = np.zeros((n_frames,), dtype=np.uint8)
    # Inject a real dropped frame inside train & val episodes to verify strict rollout boundary masking!
    if half > 25:
        drop_mask[24] = 1
        drop_mask[half + 24] = 1

    np.savez_compressed(
        os.path.join(shard_dir, "v40_meta.npz"),
        total_n=np.int64(n_frames),
        n_old=np.int64(0),
        n_new=np.int64(n_frames),
        ep_id=ep_id,
        split_id=split_id,
        domain_id=np.full((n_frames,), 4, dtype=np.uint8),
        ts_sec=ts_sec,
        act16=act16,
        has_action=np.ones((n_frames,), dtype=np.uint8),
        has_buttons=np.ones((n_frames,), dtype=np.uint8),
        has_risk_lbl=np.ones((n_frames,), dtype=np.uint8),
        has_nav_lbl=np.zeros((n_frames,), dtype=np.uint8),
        has_stuck_lbl=np.ones((n_frames,), dtype=np.uint8),
        game_state13=gs13,
        qte_cls=np.zeros((n_frames,), dtype=np.uint8),
        nav_hint=np.zeros((n_frames,), dtype=np.float32),
        has_gps=np.zeros((n_frames,), dtype=np.uint8),
        risk_05s=risk05,
        risk_score_clean=risk_soft,
        stuck_flag=stuck_f,
        cam_pose=cam_pose,
        policy_weight=pw,
        tri_suppress=np.ones((n_frames,), dtype=np.uint8),
        is_cam_pose_clip=np.zeros((n_frames,), dtype=np.uint8),
        is_water_scene=np.zeros((n_frames,), dtype=np.uint8),
        drop_frame_mask=drop_mask,
        ego_speed_zero_anchor=zero_anc,
        k6_neg_act16=k6_neg,
        has_k6_neg=has_k6,
        skill_id_12=skill_12,
        skill_names_12=np.asarray(SKILL_NAMES_12),
        stage_done_verified=stage_done,
        has_stage_done_lbl=has_sd,
        audio_feat8=aud8,
        has_audio=has_aud,
        flow_yaw_rate=flow_yaw,
        has_flow_yaw=has_yaw,
        is_human_demo=is_human,
    )


def run_self_test(arch_preset: str = DEFAULT_ARCH_PRESET) -> Dict[str, Any]:
    """
    End-to-End CPU/PyTorch Smoke Test exercising ALL 6 V4.0 Upgrades:
      - Zero-copy 2-shard concatenation (`base_shard` + `extra_shard`, 0 RGB copy!)
      - Phase A (Ep 1: K=1, Ep 2: K=5 closed-loop autoregressive rollout + 5-step opposite-action +
        EMA D_IDM + Spectral-Norm D_real + audio_feat8 + flowYawRate + PhysRisk11 + Gate A + Gate E!)
      - Phase B (Ep 3: Frozen physics trunk verified `0.000000` drift + `3.5x` Human Masterclass boost +
        H=4 Action Chunking + K6 DPO + 12-SF Skill Router + Stage-Done!)
      - Final Gate E (`+10f` pure self-rolled dream + 3-column MP4 + Prediction Surprise JSON) & calibration!
    """
    t_start = time.time()
    # Verify exact 8-epoch Phase-A curriculum schedule (`K = 1 -> 2 -> 4 -> 5`)
    sched_8 = [get_rollout_curriculum_k(e, 8, max_k=5) for e in range(1, 9)]
    assert sched_8 == [1, 1, 2, 2, 4, 4, 5, 5], f"Unexpected curriculum: {sched_8}"

    with tempfile.TemporaryDirectory(prefix="v40_step2_selftest_") as tmp_dir:
        base_shard = os.path.join(tmp_dir, "base_shard")
        extra_shard = os.path.join(tmp_dir, "extra_shard")
        out_dir = os.path.join(tmp_dir, "out_v40")
        _build_synthetic_v40_mini_shard(base_shard, n_frames=110, ep_base=1001, with_human=False)
        _build_synthetic_v40_mini_shard(extra_shard, n_frames=110, ep_base=9001, with_human=True)

        ns = argparse.Namespace(
            arch_preset=arch_preset,
            cache_dir=base_shard,
            extra_shard_dir=extra_shard,
            out_dir=out_dir,
            meta_npz="",
            save_prefix="wm_v40",
            z_cache_path="",
            depth_cue_cache_path="",
            flow_cache_path="",
            vision_ckpt="",
            bundle_dir="",
            gcs_dir="",
            ckpt="",
            resume_ckpt="",
            start_epoch=0,
            eval_gate_e_only=False,
            epochs=2,
            phase_a_epochs=2,
            rollout_max_k=5,
            cf_batch_size=2,
            critic_warmup_steps=1,
            phase_b_human_weight=3.5,
            unfreeze_action_flow_in_phase_b=False,
            gate_e_clips=6,
            samples_per_epoch=8,
            val_max_samples=16,
            batch_size=4,
            extract_batch_size=32,
            lr=4.0e-4,
            risk_lr=1.5e-3,
            tier2_risk_w=4.0,
            workers=0,
            flow_workers=1,
            use_mps=False,
            allow_untrained_vision=True,
        )
        # Part 1: Run Phase A Ep 1..2 -> saves wm_v40_last.pt + wm_v40_best.pt!
        res_ph_a = run_training(ns)
        last_pt = os.path.join(out_dir, "wm_v40_last.pt")
        assert os.path.isfile(last_pt), "wm_v40_last.pt was not saved!"

        # Part 2: F1 Resume from wm_v40_last.pt -> Phase B Ep 3 (preserving Ep 1..2 history & 0.0 frozen drift!)
        ns_res = copy.deepcopy(ns)
        ns_res.epochs = 3
        ns_res.resume_ckpt = last_pt
        ns_res.start_epoch = 3
        res = run_training(ns_res)
        elapsed = round(time.time() - t_start, 2)

        # Explicitly verify drop_frame_mask boundary masking AND 357K-scale stratified val cap (>=45% normal neg!)
        s_descs, _ = prepare_shard_descriptors(
            [base_shard, extra_shard], "", torch.device("cpu"), extract_batch_size=32, flow_workers=1, allow_synthetic_vision_fallback=True
        )
        ds_chk = V40WorldModelDataset(s_descs, split=0)
        ds_va_chk = V40WorldModelDataset(s_descs, split=1)
        _, va_st = build_v40_stratified_val_indices(ds_va_chk, val_max_samples=16)
        assert va_st["normal_neg_frac"] >= 0.45, f"Stratified val normal_neg_frac too low: {va_st}"
        assert va_st["total_flow_yaw"] > 0, f"Stratified val starved flow_yaw: {va_st}"
        assert va_st["total_zero_anchor"] > 0, f"Stratified val starved zero_anchor: {va_st}"

        # Anchor i=22 has drop_frame_mask[24]==1 -> steps s=0 (22->23) valid, s=1..4 (23->24..) MUST be 0.0!
        pos_22 = ds_chk.valid_idx.index(22)
        item_22 = ds_chk[pos_22]
        assert float(item_22["roll_valid"][0].item()) == 1.0, "Step 0 before drop frame should be valid!"
        assert float(item_22["roll_valid"][1:].sum().item()) == 0.0, f"LEAK across drop_frame_mask! roll_valid={item_22['roll_valid']}"

        hist = res["history"]
        assert len(hist) == 3, f"Expected preserved 3-epoch history after F1 resume, got {len(hist)}"
        assert [h["epoch"] for h in hist] == [1, 2, 3]
        assert [h["phase"] for h in hist] == ["A", "A", "B"]
        assert hist[0]["rollout_k"] == 2 or hist[0]["rollout_k"] == 1
        assert hist[1]["rollout_k"] == 5, f"Expected full K=5 rollout on Ep 2, got {hist[1]['rollout_k']}"
        assert hist[1]["val_flow_yaw_mae"] > 0.0, f"Expected non-zero val_flow_yaw_mae, got {hist[1]['val_flow_yaw_mae']}"
        assert hist[2]["frozen_phase_a_drift"] == 0.0, "Frozen Phase-A physics drifted in Phase B!"
        assert hist[2]["human_sampler_weight"] == 3.5
        assert hist[2]["quotas"]["human_masterclass"] >= hist[0]["quotas"]["human_masterclass"]
        assert hist[2]["val_gate_a_zero_at_zero_max"] < 1e-7

        ge = res["gate_e"]
        assert ge["horizon_k"] == GATE_E_ROLL_K, f"Expected Gate E K=10, got {ge['horizon_k']}"
        assert len(ge["cos_curve"]) == GATE_E_ROLL_K and len(ge["l1_curve"]) == GATE_E_ROLL_K
        assert len(ge["tf_cos_curve"]) == GATE_E_ROLL_K and len(ge["tf_l1_curve"]) == GATE_E_ROLL_K
        assert len(ge["pure_drift_l1_curve"]) == GATE_E_ROLL_K
        assert ge["pure_drift_l1_curve"][0] == 0.0, f"pure_drift_l1_curve[0] must be 0.0, got {ge['pure_drift_l1_curve'][0]}"
        assert hist[1]["train_ar_w_pred"] > 0.0 and hist[1]["val"]["ar_w_pred"] > 0.0, "Expected non-zero ar_w_pred at K=5!"
        assert hist[2]["train_ar_w_pred"] == 0.0 and hist[2]["val"]["ar_w_pred"] == 0.0, "Expected 0.0 ar_w_pred in Phase B K=1!"
        assert os.path.isfile(ge["mp4_path"]) and os.path.getsize(ge["mp4_path"]) > 2000, "Gate E 3-col MP4 missing!"
        assert ge["surprise"]["normal_count"] > 0 and ge["surprise"]["crash_count"] > 0

        for row in hist:
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    assert math.isfinite(float(v)), f"Non-finite metric {k}={v}"
                elif isinstance(v, dict):
                    for kk, vv in v.items():
                        if isinstance(vv, (int, float)):
                            assert math.isfinite(float(vv)), f"Non-finite {k}.{kk}={vv}"

        ck = torch.load(res["best_ckpt"], map_location="cpu", weights_only=False)
        assert "model" in ck and "model_state_dict" in ck and "arch_config" in ck
        for name, tensor in ck["model_state_dict"].items():
            assert torch.isfinite(tensor).all(), f"NaN/Inf in saved checkpoint tensor {name}!"

        summary = {
            "status": "PASS",
            "arch_preset": arch_preset,
            "elapsed_sec": elapsed,
            "curriculum_8ep_verified": sched_8,
            "phases_executed": [h["phase"] for h in hist],
            "rollout_k_executed": [h["rollout_k"] for h in hist],
            "phase_a_human_quota": hist[0]["quotas"]["human_masterclass"],
            "phase_b_human_quota_3p5x": hist[2]["quotas"]["human_masterclass"],
            "phase_b_frozen_phys_drift": hist[2]["frozen_phase_a_drift"],
            "f1_resume_verified": True,
            "stratified_val_stats": va_st,
            "ep2_val_flow_yaw_mae": hist[1]["val_flow_yaw_mae"],
            "drop_frame_rollout_boundary_masked": True,
            "ep2_d_idm_loss": hist[1]["train_d_idm_loss"],
            "ep2_d_real_loss": hist[1]["train_d_real_loss"],
            "gate_a_zero_at_zero_max": hist[2]["val_gate_a_zero_at_zero_max"],
            "gate_e_horizon_k": ge["horizon_k"],
            "gate_e_cos_5_10": [ge["cos_5"], ge["cos_10"]],
            "gate_e_l1_5_10": [ge["l1_5"], ge["l1_10"]],
            "gate_e_tf_l1_5_10": [ge["tf_l1_5"], ge["tf_l1_10"]],
            "gate_e_pure_drift_l1_5_10": [ge["pure_drift_l1_5"], ge["pure_drift_l1_10"]],
            "gate_e_drift_ratio_10": ge["drift_ratio_10"],
            "gate_e_pure_drift_step0": ge["pure_drift_l1_curve"][0],
            "gate_e_opp_l1_div_5": ge["opp_l1_div_5"],
            "gate_e_surprise": ge["surprise"],
            "gate_e_mp4_bytes": os.path.getsize(ge["mp4_path"]),
            "calibration": res["calibration"],
            "zero_nan_inf": True,
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="V4.0 Stage 2 Scaled Two-Phase World Model Trainer + Gate E Evaluator")
    ap.add_argument("--arch-preset", default=DEFAULT_ARCH_PRESET, choices=list(V40_ARCH_PRESETS.keys()))
    ap.add_argument("--cache-dir", default="", help="Base V3.1/V3.3 125K cache dir (reused zero-copy in place!)")
    ap.add_argument("--extra-shard-dir", default="", help="Packed V4.0 shard dir from pack_v40_memmap_shard.py")
    ap.add_argument("--out-dir", "--ckpt-dir", dest="out_dir", default="world_model/v40_trained")
    ap.add_argument("--meta-npz", default="")
    ap.add_argument("--save-prefix", default="wm_v40")
    ap.add_argument("--z-cache-path", default="")
    ap.add_argument("--depth-cue-cache-path", default="")
    ap.add_argument("--flow-cache-path", default="")
    ap.add_argument("--vision-ckpt", default="")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--ckpt", default="", help="Checkpoint path for --eval-gate-e-only")
    ap.add_argument("--resume-ckpt", default="", help="F1 Resume checkpoint path (wm_v40_last.pt / wm_v40_best.pt)")
    ap.add_argument("--start-epoch", type=int, default=0, help="Explicit resume epoch (0=auto ckpt['epoch']+1)")
    ap.add_argument("--eval-gate-e-only", action="store_true", help="Run standalone Gate E +10f dream + 3-col MP4 + surprise eval")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--phase-a-epochs", type=int, default=8)
    ap.add_argument("--rollout-max-k", type=int, default=MAX_TRAIN_ROLL_K)
    ap.add_argument("--cf-batch-size", type=int, default=8)
    ap.add_argument("--critic-warmup-steps", type=int, default=1750)
    ap.add_argument("--phase-b-human-weight", type=float, default=3.5)
    ap.add_argument("--unfreeze-action-flow-in-phase-b", action="store_true")
    ap.add_argument("--gate-e-clips", type=int, default=48)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--val-max-samples", type=int, default=4500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--extract-batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--risk-lr", type=float, default=1.5e-3, help="Dedicated LR for 1,800-param 11D phys_risk_net MLP")
    ap.add_argument("--tier2-risk-w", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--flow-workers", type=int, default=6)
    ap.add_argument("--use-mps", action="store_true")
    ap.add_argument("--allow-untrained-vision", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run full 3-epoch (Ph-A K=1->5 + Ph-B 3.5x Human + Gate E MP4) smoke test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(arch_preset=args.arch_preset)
        return

    run_training(args)


if __name__ == "__main__":
    main()
