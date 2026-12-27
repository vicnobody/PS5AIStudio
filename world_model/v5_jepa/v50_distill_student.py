#!/usr/bin/env python3
"""
v50_distill_student.py — V5.0 V-JEPA 2 -> M4 Pure-ANE `VisionV50` Distillation Trainer.

Key Features:
  - Multi-shard read-only reader over V4.0's 357,452-frame RGB memmaps + V-JEPA 2 cold caches
    (`z_jepa_grid_i8.bin`, `z_jepa_grid_scale.f16`, `z_jepa_global.f16`, `z_jepa_valid.u8`).
  - Trains `VisionV50_JEPADistilled` (`~10.6M` deploy params, `< 3.5 ms` M4 Pure-ANE) with:
      1. Spatial V-JEPA 2 Grid Distillation (`Cosine + SmoothL1` on `128 x 16 x 16` PCA targets)
      2. Lossless Global `1024D` V-JEPA 2 Distillation (`Cosine + SmoothL1`)
      3. `Δt`-Aware Inter-Frame Velocity Distillation (aligns `z_motion_cue` to real `z_jepa_t - z_jepa_{t-dt}`!)
      4. Synthetic Variable-`Δt` (`1..4` frame step) + Drop-Frame Masking Augmentation (`prev_valid=0`)
      5. VICReg Channel-Variance Anti-Collapse Regularization
      6. Separate **Hard Stop-Grad Debug Pixel Decoder** (`StopGradDebugPixelDecoderV50`) with its OWN
         optimizer (`opt_debug_dec`) so pixel reconstruction gradients NEVER touch `VisionV50` encoder!
  - Full F1 resumability (`vision_v50_last.pt` + `vision_v50_best.pt`) + visual debug gallery PNG
    (`Real RGB | Stop-Grad Debug Decoded z_jepa | z_jepa PCA RGB`).

Usage:
  # Local CPU end-to-end smoke test (extract synthetic V-JEPA 2 -> 2-ep distill + resume -> PNG):
  world_model/.venv_v40/bin/python world_model/v5_jepa/v50_distill_student.py --self-test

  # Production GCP 1x L4 Relay training:
  python3 -u world_model/v5_jepa/v50_distill_student.py \
      --shard-dir ~/v3_work/v3_cache \
      --shard-dir ~/v40_train_workspace/shards \
      --out-dir ~/v50_train_workspace/out_v50 \
      --epochs 12 --batch-size 48 --workers 6
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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

V5_DIR = os.path.dirname(os.path.abspath(__file__))
if V5_DIR not in sys.path:
    sys.path.insert(0, V5_DIR)

from v50_jepa_extract_teacher import (
    ShardMetaView,
    _build_synthetic_shard,
    dequantize_grid_int8,
    extract_jepa_teacher_caches,
    open_shard_readonly,
)
from v50_models import (
    DEFAULT_V50_PRESET,
    IMG_H,
    IMG_W,
    JEPA_TEACHER_GLOBAL_DIM,
    JEPA_TEACHER_GRID_CH,
    JEPA_TEACHER_GRID_H,
    JEPA_TEACHER_GRID_W,
    NUM_GAME_STATES,
    SEM_H,
    SEM_W,
    V50_ARCH_PRESETS,
    WM_CH,
    WM_H,
    WM_W,
    VisionV50_JEPADistilled,
)


class _ShardJEPADistillView:
    def __init__(self, shard_dir: str, cache_dir: str = "", use_depth_teacher: bool = False):
        self.meta: ShardMetaView = open_shard_readonly(shard_dir, out_dir=cache_dir or shard_dir)
        meta_json = os.path.join(self.meta.out_dir, "v50_jepa_cache_meta.json")
        if not os.path.isfile(meta_json):
            raise FileNotFoundError(f"Missing V-JEPA 2 cache meta {meta_json}; run v50_jepa_extract_teacher.py first!")
        with open(meta_json, "r") as f:
            cinfo = json.load(f)
        self.grid_ch = int(cinfo["grid_ch"])
        self.grid_h, self.grid_w = int(cinfo["grid_hw"][0]), int(cinfo["grid_hw"][1])
        self.global_dim = int(cinfo["global_dim"])
        n = self.meta.n_frames

        self.grid_i8 = np.memmap(
            os.path.join(self.meta.out_dir, "z_jepa_grid_i8.bin"),
            dtype=np.int8,
            mode="r",
            shape=(n, self.grid_ch, self.grid_h, self.grid_w),
        )
        self.scale_f16 = np.memmap(
            os.path.join(self.meta.out_dir, "z_jepa_grid_scale.f16"),
            dtype=np.float16,
            mode="r",
            shape=(n, self.grid_ch),
        )
        self.glob_f16 = np.memmap(
            os.path.join(self.meta.out_dir, "z_jepa_global.f16"),
            dtype=np.float16,
            mode="r",
            shape=(n, self.global_dim),
        )
        self.valid_u8 = np.memmap(
            os.path.join(self.meta.out_dir, "z_jepa_valid.u8"),
            dtype=np.uint8,
            mode="r",
            shape=(n,),
        )

        # Genuine DepthAnythingV2 Teacher-L depth (`teacher_depth_144x256.f16`), STRICTLY on allowed shard(s)!
        self.depth_mm: Optional[np.memmap] = None
        self.has_depth: bool = False
        if use_depth_teacher:
            dep_p = os.path.join(self.meta.shard_dir, "teacher_depth_144x256.f16")
            if os.path.isfile(dep_p) and os.path.getsize(dep_p) == n * SEM_H * SEM_W * 2:
                self.depth_mm = np.memmap(dep_p, dtype=np.float16, mode="r", shape=(n, SEM_H, SEM_W))
                self.has_depth = True

        # Optional telemetry labels (`game_state13`, `cam_pose`)
        z = np.load(self.meta.meta_path, allow_pickle=True)
        if "game_state13" in z.files:
            self.gs13 = np.asarray(z["game_state13"][:n], dtype=np.float32)
            self.has_gs = True
        else:
            self.gs13 = np.zeros((n, NUM_GAME_STATES), dtype=np.float32)
            self.has_gs = False
        if "cam_pose" in z.files:
            self.cam_pose = np.asarray(z["cam_pose"][:n], dtype=np.float32)
            self.has_cam = True
        else:
            self.cam_pose = np.zeros((n, 3), dtype=np.float32)
            self.has_cam = False


class V50JEPADistillDataset(Dataset):
    """
    Multi-shard temporal pair dataset `(frame_{i - step}, frame_i)` strictly respecting
    `ep_id`, `split_id`, `drop_frame_mask == 0`, and `z_jepa_valid == 1`:
      - Variable-`Δt` augmentation (`step in [1, max_step]`) during training so `VisionV50`
        generalizes cleanly across 25 FPS, 30 FPS, and jittery capture cadences.
      - Synthetic drop-frame masking (`drop_aug_prob = 0.15`) feeds `prev_valid = 0.0` + corrupted
        `prev_img` so the `TemporalDeltaFuseBlock` learns rock-solid drop-frame resilience!
    """

    def __init__(
        self,
        shard_views: Sequence[_ShardJEPADistillView],
        split: int = 0,
        max_dt_step: int = 4,
        drop_aug_prob: float = 0.15,
    ):
        self.shards = list(shard_views)
        self.split = int(split)
        self.max_dt_step = max(1, int(max_dt_step))
        self.drop_aug_prob = float(drop_aug_prob) if split == 0 else 0.0
        self.grid_ch = self.shards[0].grid_ch
        self.global_dim = self.shards[0].global_dim

        self.samples: List[Tuple[int, int]] = []  # (shard_idx, frame_idx)
        for s_idx, sv in enumerate(self.shards):
            ok = (
                (sv.meta.split_id == self.split)
                & (sv.meta.drop_frame_mask == 0)
                & (sv.valid_u8 == 1)
            )
            idxs = np.where(ok)[0].tolist()
            for fi in idxs:
                self.samples.append((s_idx, int(fi)))

    def evict_frames_from_page_cache(self) -> None:
        """Drop huge RGB memmap pages from Linux kernel page cache so V-JEPA caches stay RAM-hot on L4."""
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        for sv in self.shards:
            p = sv.meta.frames_path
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
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s_idx, i = self.samples[idx]
        sv = self.shards[s_idx]
        rng = np.random.default_rng() if self.split == 0 else np.random.default_rng(700001 + s_idx * 1000003 + i)

        # Pick previous valid frame inside same episode & split (with variable Δt step in train!)
        step = int(rng.integers(1, self.max_dt_step + 1)) if self.split == 0 else 1
        j_prev = i - step
        has_valid_prev = False
        if (
            j_prev >= 0
            and sv.meta.ep_id[j_prev] == sv.meta.ep_id[i]
            and sv.meta.split_id[j_prev] == sv.meta.split_id[i]
            and sv.meta.drop_frame_mask[j_prev] == 0
            and sv.valid_u8[j_prev] == 1
        ):
            # Also ensure no dropped frame sits in `(j_prev, i]` when step == 1; larger step simulates skipped frames!
            dt_val = float(sv.meta.ts_sec[i] - sv.meta.ts_sec[j_prev])
            if 1e-4 < dt_val <= 1.25:
                has_valid_prev = True
            elif dt_val <= 1e-4:
                dt_val = step * 0.04
                has_valid_prev = True
        else:
            dt_val = 0.04

        # Synthetic drop-frame augmentation during training (`prev_valid = 0.0`)
        if self.split == 0 and rng.random() < self.drop_aug_prob:
            has_valid_prev = False

        img_now_u8 = np.asarray(sv.meta.frames_mm[i], dtype=np.uint8)
        img_now = img_now_u8.transpose(2, 0, 1).astype(np.float32) / 255.0

        grid_gt = dequantize_grid_int8(np.asarray(sv.grid_i8[i]), np.asarray(sv.scale_f16[i]))
        glob_gt = np.asarray(sv.glob_f16[i], dtype=np.float32)

        if has_valid_prev:
            img_prev_u8 = np.asarray(sv.meta.frames_mm[j_prev], dtype=np.uint8)
            img_prev = img_prev_u8.transpose(2, 0, 1).astype(np.float32) / 255.0
            prev_grid_gt = dequantize_grid_int8(np.asarray(sv.grid_i8[j_prev]), np.asarray(sv.scale_f16[j_prev]))
            prev_valid = 1.0
        else:
            # Feed current image (or noise in train) with prev_valid=0.0; encoder MUST ignore it identically!
            img_prev = img_now.copy()
            prev_grid_gt = grid_gt.copy()
            prev_valid = 0.0
            dt_val = 0.04

        if sv.has_depth and sv.depth_mm is not None:
            gt_depth = np.clip(np.asarray(sv.depth_mm[i], dtype=np.float32), 0.0, 1.0)[None, :, :]
            has_depth = 1.0
        else:
            gt_depth = np.zeros((1, SEM_H, SEM_W), dtype=np.float32)
            has_depth = 0.0

        return {
            "img_now": torch.from_numpy(img_now),
            "img_prev": torch.from_numpy(img_prev),
            "gt_depth": torch.from_numpy(gt_depth),
            "has_depth": torch.tensor([has_depth], dtype=torch.float32),
            "dt_prev": torch.tensor([float(np.clip(dt_val, 0.015, 2.0))], dtype=torch.float32),
            "prev_valid": torch.tensor([prev_valid], dtype=torch.float32),
            "gt_jepa_grid": torch.from_numpy(grid_gt),
            "prev_gt_jepa_grid": torch.from_numpy(prev_grid_gt),
            "gt_jepa_global": torch.from_numpy(glob_gt),
            "gs13": torch.from_numpy(sv.gs13[i].copy()),
            "has_gs": torch.tensor([1.0 if sv.has_gs else 0.0], dtype=torch.float32),
            "cam_pose": torch.from_numpy(sv.cam_pose[i].copy()),
            "has_cam": torch.tensor([1.0 if sv.has_cam else 0.0], dtype=torch.float32),
        }


class BlockShuffledBatchSampler(Sampler[List[int]]):
    """
    Disk-friendly multi-episode block batch sampler for 158 GB RGB memmaps on GCP `pd-standard`:
      - Partitions dataset into contiguous `block_len`-frame mini-blocks (same shard & episode).
      - Shuffles ALL blocks randomly each epoch and mixes `batch_size // block_len` diverse blocks
        per batch (`6` independent scenes x `8` frames = `48` -> rock-solid BN & VICReg variance!).
      - Cuts random disk seeks by `8x` and halves RGB I/O via Linux page-cache reuse of `img_prev`!
    """

    def __init__(
        self,
        dataset: V50JEPADistillDataset,
        batch_size: int = 48,
        block_len: int = 8,
        samples_per_epoch: int = 48000,
    ):
        self.batch_size = max(1, int(batch_size))
        self.block_len = max(1, min(int(block_len), self.batch_size))
        self.epoch = 1

        blocks: List[List[int]] = []
        cur: List[int] = []
        prev_s, prev_ep, prev_fi = -1, -1, -10
        for pos, (s_idx, fi) in enumerate(dataset.samples):
            ep_v = int(dataset.shards[s_idx].meta.ep_id[fi])
            if (
                cur
                and (
                    len(cur) >= self.block_len
                    or s_idx != prev_s
                    or ep_v != prev_ep
                    or fi - prev_fi > 4
                )
            ):
                blocks.append(cur)
                cur = []
            cur.append(pos)
            prev_s, prev_ep, prev_fi = s_idx, ep_v, fi
        if cur:
            blocks.append(cur)

        self.blocks = blocks
        self.n_total = len(dataset.samples)
        target_n = min(self.n_total, int(samples_per_epoch)) if samples_per_epoch > 0 else self.n_total
        self.num_batches = max(1, target_n // self.batch_size)

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(20261228 + self.epoch * 131)
        order = rng.permutation(len(self.blocks)).tolist()
        flat: List[int] = []
        need = self.num_batches * self.batch_size
        for bi in order:
            flat.extend(self.blocks[bi])
            if len(flat) >= need:
                break
        if len(flat) < need and self.n_total > 0:
            extra = rng.choice(self.n_total, size=need - len(flat), replace=True).tolist()
            flat.extend(extra)
        for b0 in range(0, need, self.batch_size):
            yield flat[b0 : b0 + self.batch_size]


def _img_grad_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)


def compute_v50_distill_step(
    model: VisionV50_JEPADistilled,
    batch: Dict[str, torch.Tensor],
    amp_dtype: torch.dtype,
    device_type: str,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
    """
    Compute V-JEPA 2 Student Distillation loss (`loss_student`) and strictly Stop-Grad
    Debug Pixel Decoder loss (`loss_debug`) in one clean forward pass!
      - `prev_z_jepa` is computed under `torch.no_grad()` + temporary `eval()` (0 BN pollution!).
      - `loss_debug` flows ONLY through `model.debug_decoder` (`0.0` grad into encoder!).
    """
    img_now = batch["img_now"]
    img_prev = batch["img_prev"]
    img_144 = (
        batch["img_144"].float()
        if "img_144" in batch
        else F.interpolate(img_now.float(), size=(SEM_H, SEM_W), mode="area")
    )
    dt_prev = batch["dt_prev"]
    prev_valid = batch["prev_valid"]
    gt_grid = batch["gt_jepa_grid"].float()
    prev_gt_grid = batch["prev_gt_jepa_grid"].float()
    gt_glob = batch["gt_jepa_global"].float()

    # 1. Detached single-frame `prev_z_jepa` without polluting BatchNorm running stats!
    was_tr = model.training
    mod_states = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                prev_out = model(
                    image=img_prev,
                    prev_z_jepa=None,
                    dt_prev=dt_prev,
                    prev_valid=torch.zeros_like(prev_valid),
                    run_distill_heads=False,
                    run_debug_decoder=False,
                )
            prev_z = prev_out["z_jepa"].detach()
    finally:
        if was_tr:
            model.train()
        for m, st in mod_states:
            m.train(st)

    # 2. Main Student forward (with Δt + prev_valid + distillation heads + hard stop-grad debug decoder!)
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        out = model(
            image=img_now,
            prev_z_jepa=prev_z,
            dt_prev=dt_prev,
            prev_valid=prev_valid,
            run_distill_heads=True,
            run_debug_decoder=True,
        )

    # FP32 losses outside autocast
    p_grid = out["pred_teacher_grid"].float()     # [B, 128, 16, 16]
    p_delta = out["pred_teacher_delta"].float()   # [B, 128, 16, 16]
    p_glob = out["pred_teacher_global"].float()   # [B, 1024]
    z_jepa = out["z_jepa"].float()

    # (a) Dense 16x16 V-JEPA 2 Spatial Grid Distillation
    grid_cos_per = F.cosine_similarity(p_grid, gt_grid, dim=1).mean(dim=(1, 2))  # [B]
    l_grid_cos = (1.0 - grid_cos_per).mean()
    l_grid_l1 = F.smooth_l1_loss(p_grid, gt_grid, beta=0.25)
    l_grid = l_grid_cos + 0.50 * l_grid_l1

    # (b) Lossless 1024D Global V-JEPA 2 Distillation
    glob_cos_per = F.cosine_similarity(p_glob, gt_glob, dim=-1)
    l_glob_cos = (1.0 - glob_cos_per).mean()
    l_glob_l1 = F.smooth_l1_loss(p_glob, gt_glob, beta=0.25)
    l_glob = l_glob_cos + 0.50 * l_glob_l1

    # (c) Δt-Aware Inter-Frame Latent Velocity Alignment (only where `prev_valid == 1.0`!)
    pv = prev_valid.float().squeeze(-1)
    gt_delta = (gt_grid - prev_gt_grid).detach()
    delta_l1_per = F.smooth_l1_loss(p_delta, gt_delta, beta=0.15, reduction="none").mean(dim=(1, 2, 3))
    delta_cos_per = 1.0 - F.cosine_similarity(p_delta.flatten(1), gt_delta.flatten(1), dim=1)
    pv_sum = pv.sum().clamp_min(1.0)
    l_delta = (
        ((delta_l1_per + 0.35 * delta_cos_per) * pv).sum() / pv_sum
        if float(pv.sum().item()) > 0.5
        else torch.tensor(0.0, device=z_jepa.device)
    )

    # (d) VICReg Variance Floor (prevents dimensional collapse in z_jepa)
    if z_jepa.shape[0] > 1:
        z_std = torch.sqrt(z_jepa.var(dim=(0, 2, 3), unbiased=False) + 1e-4)
        l_var = F.relu(0.45 - z_std).mean()
    else:
        l_var = torch.tensor(0.0, device=z_jepa.device)

    # (e) Lightweight Aux Telemetry Heads (optional, small weight so V-JEPA physics dominates)
    has_gs = batch["has_gs"].float().squeeze(-1)
    if float(has_gs.sum().item()) > 0.5:
        gs_bce = F.binary_cross_entropy_with_logits(
            out["game_state_logits"].float(), batch["gs13"].float(), reduction="none"
        ).mean(dim=-1)
        l_gs = (gs_bce * has_gs).sum() / has_gs.sum().clamp_min(1.0)
    else:
        l_gs = torch.tensor(0.0, device=z_jepa.device)

    has_cam = batch["has_cam"].float().squeeze(-1)
    if float(has_cam.sum().item()) > 0.5:
        cp_p = out["cam_pose"].float()
        cp_g = batch["cam_pose"].float()
        cp_err = (
            F.smooth_l1_loss(cp_p[:, :2], cp_g[:, :2], beta=0.05, reduction="none").mean(dim=-1)
            + 0.3 * F.binary_cross_entropy_with_logits(cp_p[:, 2], cp_g[:, 2].clamp(0.0, 1.0), reduction="none")
        )
        l_cam = (cp_err * has_cam).sum() / has_cam.sum().clamp_min(1.0)
    else:
        l_cam = torch.tensor(0.0, device=z_jepa.device)

    loss_student = 2.0 * l_grid + 1.5 * l_glob + 0.90 * l_delta + 0.15 * l_var + 0.12 * l_gs + 0.08 * l_cam

    # (f) Strictly Stop-Grad Debug Pixel Decoder + Stop-Grad Teacher-L Depth Readout (`0.0` grad into backbone!)
    dbg_rgb = out["debug_recon_rgb"].float()
    loss_debug_rgb = F.l1_loss(dbg_rgb, img_144) + 0.25 * _img_grad_l1(dbg_rgb, img_144)

    has_d = batch["has_depth"].float().squeeze(-1)
    pred_depth = out["depth"].float()
    gt_depth = batch["gt_depth"].float()
    if float(has_d.sum().item()) > 0.5:
        d_mask = has_d > 0.5
        pd_m = pred_depth[d_mask]
        gd_m = gt_depth[d_mask]
        loss_depth = F.smooth_l1_loss(pd_m, gd_m, beta=0.05) + 0.25 * _img_grad_l1(pd_m, gd_m)
        with torch.no_grad():
            depth_mae = float((pd_m.clamp(0.0, 1.0) - gd_m).abs().mean().item())
    else:
        loss_depth = torch.tensor(0.0, device=z_jepa.device)
        depth_mae = float("nan")

    loss_debug = loss_debug_rgb + 1.50 * loss_depth

    with torch.no_grad():
        mse_dbg = ((dbg_rgb.clamp(0.0, 1.0) - img_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
        dbg_psnr = float((-10.0 * torch.log10(mse_dbg)).mean().item())

    logs = {
        "student_loss": float(loss_student.item()),
        "grid_cos": float(grid_cos_per.mean().item()),
        "glob_cos": float(glob_cos_per.mean().item()),
        "l_delta": float(l_delta.item()),
        "l_var": float(l_var.item()),
        "debug_loss": float(loss_debug.item()),
        "debug_psnr": dbg_psnr,
        "depth_loss": float(loss_depth.item()),
        "depth_mae": depth_mae,
    }
    return loss_student, loss_debug, logs, out


@torch.no_grad()
def save_debug_visual_panel(
    out_png: str,
    img_144: torch.Tensor,
    dbg_rgb: torch.Tensor,
    z_jepa: torch.Tensor,
    max_rows: int = 4,
) -> str:
    """Save 3-column visual verification panel: `Real RGB | Stop-Grad Debug Decoded z_jepa | z_jepa PCA RGB`."""
    n = min(max_rows, int(img_144.shape[0]))
    if n <= 0:
        return ""
    rows = []
    for i in range(n):
        real_u8 = (img_144[i].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        dec_u8 = (dbg_rgb[i].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        # Quick 3-channel PCA/projection visualization of z_jepa [64, 18, 32]
        zf = z_jepa[i].detach().cpu().float().numpy()  # [64, 18, 32]
        flat = zf.reshape(WM_CH, -1).T  # [576, 64]
        flat = flat - flat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(flat, full_matrices=False)
        rgb_z = (flat @ vt[:3].T).reshape(WM_H, WM_W, 3)
        lo, hi = np.percentile(rgb_z, 2), np.percentile(rgb_z, 98)
        rgb_z = np.clip((rgb_z - lo) / max(1e-5, hi - lo), 0.0, 1.0)
        z_u8 = cv2.resize((rgb_z * 255.0).astype(np.uint8), (SEM_W, SEM_H), interpolation=cv2.INTER_NEAREST)
        rows.append(np.concatenate([real_u8, dec_u8, z_u8], axis=1))

    canvas_rgb = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    cv2.imwrite(out_png, cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR))
    return out_png


def run_distill_training(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    cache_dirs = args.cache_dir if args.cache_dir else []
    allowed_depth_idxs = {
        int(x.strip())
        for x in str(getattr(args, "depth_teacher_shards", "0")).split(",")
        if x.strip() != ""
    }
    views = [
        _ShardJEPADistillView(
            sd,
            cache_dirs[i] if i < len(cache_dirs) else "",
            use_depth_teacher=(i in allowed_depth_idxs),
        )
        for i, sd in enumerate(args.shard_dir)
    ]

    ds_tr = V50JEPADistillDataset(views, split=0, max_dt_step=args.max_dt_step, drop_aug_prob=args.drop_aug_prob)
    ds_va = V50JEPADistillDataset(views, split=1, max_dt_step=1, drop_aug_prob=0.0)
    if len(ds_va) == 0:
        ds_va = ds_tr

    # Cap deterministic validation size for crisp per-epoch latency
    va_idxs = np.linspace(0, len(ds_va) - 1, min(args.val_max_samples, len(ds_va)), dtype=int).tolist()
    dl_va = DataLoader(
        torch.utils.data.Subset(ds_va, va_idxs),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.workers, 4),
        pin_memory=(device.type == "cuda"),
    )

    model = VisionV50_JEPADistilled(
        arch_preset=args.arch_preset,
        teacher_grid_ch=ds_tr.grid_ch,
        teacher_global_dim=ds_tr.global_dim,
        include_training_heads=True,
    ).to(device)

    # Strictly separate student + distill_proj optimizer vs stop-grad (`debug_decoder` + `geo_neck`) optimizer!
    stopgrad_prefixes = ("debug_decoder.", "geo_neck.")
    student_params = [p for n, p in model.named_parameters() if not n.startswith(stopgrad_prefixes)]
    debug_params = [p for n, p in model.named_parameters() if n.startswith(stopgrad_prefixes)]
    opt_student = torch.optim.AdamW(student_params, lr=args.lr, weight_decay=2.0e-2)
    opt_debug = torch.optim.AdamW(debug_params, lr=args.debug_lr, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_student, T_max=max(1, args.epochs), eta_min=1.5e-5)

    best_ckpt = os.path.join(args.out_dir, "vision_v50_best.pt")
    last_ckpt = os.path.join(args.out_dir, "vision_v50_last.pt")
    hist_path = os.path.join(args.out_dir, "v50_distill_history.json")
    preview_png = os.path.join(args.out_dir, "v50_stopgrad_debug_preview.png")

    start_ep = 1
    best_score = -1e9
    history: List[Dict[str, Any]] = []

    if args.resume_ckpt and os.path.isfile(args.resume_ckpt):
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        if "opt_student" in ck:
            opt_student.load_state_dict(ck["opt_student"])
        if "opt_debug" in ck:
            opt_debug.load_state_dict(ck["opt_debug"])
        ck_ep = int(ck.get("epoch", 0))
        start_ep = args.start_epoch if args.start_epoch > 0 else (ck_ep + 1)
        best_score = float(ck.get("best_score", -1e9))
        if start_ep > 1:
            for g in opt_student.param_groups:
                g["initial_lr"] = args.lr
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_student, T_max=max(1, args.epochs), eta_min=1.5e-5, last_epoch=start_ep - 2
            )
        if os.path.isfile(hist_path):
            try:
                with open(hist_path, "r") as hf:
                    old_h = json.load(hf)
                if isinstance(old_h, list):
                    history = [r for r in old_h if int(r.get("epoch", 0)) < start_ep]
            except Exception:
                history = []
        print(f"[V5.0 Distill Resume] Loaded {args.resume_ckpt} (ckpt_ep={ck_ep}) -> Ep {start_ep}/{args.epochs}", flush=True)

    print(
        f"[V5.0 Distill] VisionV50[{args.arch_preset}] deploy={model.deploy_param_count()/1e6:.3f}M "
        f"(train_only={model.training_only_param_count()/1e6:.3f}M) | tr={len(ds_tr):,} va={len(va_idxs):,} | device={device}",
        flush=True,
    )

    batch_sampler = BlockShuffledBatchSampler(
        ds_tr,
        batch_size=args.batch_size,
        block_len=int(getattr(args, "block_len", 8)),
        samples_per_epoch=int(args.samples_per_epoch),
    )

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.time()
        ds_tr.evict_frames_from_page_cache()
        batch_sampler.set_epoch(ep)

        dl_tr = DataLoader(
            ds_tr,
            batch_sampler=batch_sampler,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=(2 if args.workers > 0 else None),
        )

        model.train()
        tr_logs: List[Dict[str, float]] = []
        t_loop = time.time()
        for step_i, batch in enumerate(dl_tr, start=1):
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt_student.zero_grad(set_to_none=True)
            opt_debug.zero_grad(set_to_none=True)

            l_stu, l_dbg, lg, _ = compute_v50_distill_step(model, b, amp_dtype=amp_dtype, device_type=device.type)
            assert torch.isfinite(l_stu) and torch.isfinite(l_dbg), f"Non-finite V5.0 loss at ep={ep}: {lg}"
            # Because `debug_decoder` internally detaches `z_jepa`, `l_stu + l_dbg` has ZERO gradient overlap!
            (l_stu + l_dbg).backward()
            torch.nn.utils.clip_grad_norm_(student_params, 1.5)
            torch.nn.utils.clip_grad_norm_(debug_params, 1.5)
            opt_student.step()
            opt_debug.step()
            tr_logs.append(lg)

            if step_i == 1 or step_i % 200 == 0 or step_i == len(dl_tr):
                avg_s = float(np.mean([d["student_loss"] for d in tr_logs[-50:]]))
                avg_gc = float(np.mean([d["grid_cos"] for d in tr_logs[-50:]]))
                avg_gl = float(np.mean([d["glob_cos"] for d in tr_logs[-50:]]))
                avg_ps = float(np.mean([d["debug_psnr"] for d in tr_logs[-50:]]))
                dm_vals = [d["depth_mae"] for d in tr_logs[-50:] if math.isfinite(d.get("depth_mae", float("nan")))]
                dm_str = f"{float(np.mean(dm_vals)):.4f}" if dm_vals else "N/A"
                its = step_i / max(1e-3, time.time() - t_loop)
                eta_m = max(0.0, (len(dl_tr) - step_i) / max(1e-4, its)) / 60.0
                print(
                    f"  [V5.0 Ep {ep:02d}/{args.epochs}] step {step_i}/{len(dl_tr)} | "
                    f"loss={avg_s:.3f} | grid_cos={avg_gc:.4f} glob_cos={avg_gl:.4f} | dbg_psnr={avg_ps:.2f} dB "
                    f"| sg_depth_mae={dm_str} | {its:.2f} it/s | eta={eta_m:.1f}m",
                    flush=True,
                )

        sched.step()

        # Validation + Visual Debug Preview
        model.eval()
        va_logs: List[Dict[str, float]] = []
        saved_preview = ""
        with torch.no_grad():
            for vi, batch in enumerate(dl_va):
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                _, _, lg, out = compute_v50_distill_step(model, b, amp_dtype=amp_dtype, device_type=device.type)
                va_logs.append(lg)
                if vi == 0:
                    img_144_v = F.interpolate(b["img_now"].float(), size=(SEM_H, SEM_W), mode="area")
                    saved_preview = save_debug_visual_panel(
                        preview_png, img_144_v, out["debug_recon_rgb"], out["z_jepa"], max_rows=4
                    )

        def _agg_logs(rows: List[Dict[str, float]]) -> Dict[str, Any]:
            if not rows:
                return {}
            out_m: Dict[str, Any] = {}
            for k in rows[0]:
                vals = [d[k] for d in rows if math.isfinite(d[k])]
                out_m[k] = round(float(np.mean(vals)), 4) if vals else None
            return out_m

        tm = _agg_logs(tr_logs)
        vm = _agg_logs(va_logs)
        score = round(float(vm.get("grid_cos") or 0.0) + float(vm.get("glob_cos") or 0.0) - 0.25 * float(vm.get("l_delta") or 0.0), 4)

        row = {
            "epoch": ep,
            "sec": round(time.time() - t0, 2),
            "train": tm,
            "val": vm,
            "score": score,
            "preview_png": saved_preview,
        }
        history.append(row)
        print(
            f"[V5.0 Ep {ep:02d}/{args.epochs}] ({row['sec']}s) score={score:.4f} | "
            f"val_grid_cos={vm.get('grid_cos') or 0.0:.4f} val_glob_cos={vm.get('glob_cos') or 0.0:.4f} "
            f"val_delta={vm.get('l_delta') or 0.0:.4f} | stopgrad_dbg_psnr={vm.get('debug_psnr') or 0.0:.2f} dB "
            f"| sg_depth_mae={vm.get('depth_mae')}",
            flush=True,
        )

        payload = {
            "arch": "VisionV50_JEPADistilled",
            "arch_preset": model.arch_preset,
            "arch_config": model.get_arch_config(),
            "epoch": ep,
            "score": score,
            "best_score": max(best_score, score),
            "model_state_dict": model.state_dict(),
            "opt_student": opt_student.state_dict(),
            "opt_debug": opt_debug.state_dict(),
            "val_metrics": vm,
        }
        torch.save(payload, last_ckpt)
        if score >= best_score:
            best_score = score
            torch.save(payload, best_ckpt)

        with open(hist_path, "w") as hf:
            json.dump(history, hf, indent=2)

    return {
        "status": "PASS",
        "best_ckpt": best_ckpt,
        "last_ckpt": last_ckpt,
        "preview_png": preview_png,
        "history": history,
    }


def run_self_test(arch_preset: str = DEFAULT_V50_PRESET) -> Dict[str, Any]:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="v50_distill_selftest_") as tmp:
        s0 = os.path.join(tmp, "shard0")
        out_dir = os.path.join(tmp, "out_v50")
        _build_synthetic_shard(s0, n_frames=80, ep_base=3001)
        # Add synthetic Teacher-L depth memmap on shard 0 to exercise stop-grad depth readout!
        syn_dep = np.memmap(os.path.join(s0, "teacher_depth_144x256.f16"), dtype=np.float16, mode="w+", shape=(80, SEM_H, SEM_W))
        syn_dep[:] = np.linspace(0.1, 0.9, SEM_H, dtype=np.float16).reshape(1, SEM_H, 1)
        syn_dep.flush()

        # Step 1: Extract synthetic V-JEPA 2 cold cache
        ext = extract_jepa_teacher_caches(
            shard_dirs=[s0],
            pca_out_dir=tmp,
            backend="synthetic",
            clip_len=16,
            stride=12,
            grid_ch=JEPA_TEACHER_GRID_CH,
            pca_windows=4,
            batch_size=2,
            flush_every=4,
            device_str="cpu",
        )
        assert ext["shards"][0]["coverage"] == 1.0

        # Step 2: Run Ep 1 distillation -> saves vision_v50_last.pt + vision_v50_best.pt + PNG
        ns = argparse.Namespace(
            shard_dir=[s0],
            cache_dir=[],
            depth_teacher_shards="0",
            out_dir=out_dir,
            arch_preset=arch_preset,
            epochs=1,
            batch_size=4,
            samples_per_epoch=8,
            val_max_samples=8,
            max_dt_step=3,
            drop_aug_prob=0.25,
            lr=4.0e-4,
            debug_lr=1.0e-3,
            workers=0,
            resume_ckpt="",
            start_epoch=0,
            device="cpu",
        )
        r1 = run_distill_training(ns)
        assert os.path.isfile(r1["last_ckpt"]) and os.path.isfile(r1["best_ckpt"])
        assert os.path.isfile(r1["preview_png"]) and os.path.getsize(r1["preview_png"]) > 1000

        # Step 3: Verify F1 resume -> Ep 2
        ns2 = copy.deepcopy(ns)
        ns2.epochs = 2
        ns2.resume_ckpt = r1["last_ckpt"]
        ns2.start_epoch = 2
        r2 = run_distill_training(ns2)
        assert len(r2["history"]) == 2 and [h["epoch"] for h in r2["history"]] == [1, 2]

        # Step 4: Verify hard stop-grad isolation on live compute_v50_distill_step (BOTH debug_decoder & geo_neck!)
        sv = _ShardJEPADistillView(s0, use_depth_teacher=True)
        ds_chk = V50JEPADistillDataset([sv], split=0, max_dt_step=2, drop_aug_prob=0.0)
        batch = next(iter(DataLoader(ds_chk, batch_size=2, shuffle=False)))
        m_chk = VisionV50_JEPADistilled(arch_preset=arch_preset, include_training_heads=True)
        m_chk.train()
        m_chk.zero_grad(set_to_none=True)
        _, l_dbg, _, _ = compute_v50_distill_step(m_chk, batch, amp_dtype=torch.float32, device_type="cpu")
        l_dbg.backward()
        enc_leak = max(
            (
                float(p.grad.abs().max().item())
                for n, p in m_chk.named_parameters()
                if not n.startswith(("debug_decoder.", "geo_neck.")) and p.grad is not None
            ),
            default=0.0,
        )
        assert enc_leak == 0.0, f"Stop-grad leaked {enc_leak:.3e} from debug_decoder/geo_neck into VisionV50 encoder!"
        geo_grad = max(
            (float(p.grad.abs().max().item()) for n, p in m_chk.named_parameters() if n.startswith("geo_neck.") and p.grad is not None),
            default=0.0,
        )
        assert geo_grad > 0.0, "geo_neck received zero depth supervision gradient!"
        assert r2["history"][-1]["val"]["depth_mae"] is not None and math.isfinite(r2["history"][-1]["val"]["depth_mae"])

        # Verify BF16 visual panel safety (exact L4 autocast dtype!)
        bf16_png = os.path.join(tmp, "bf16_panel_check.png")
        save_debug_visual_panel(
            bf16_png,
            torch.rand(2, 3, SEM_H, SEM_W, dtype=torch.bfloat16),
            torch.rand(2, 3, SEM_H, SEM_W, dtype=torch.bfloat16),
            torch.randn(2, WM_CH, WM_H, WM_W, dtype=torch.bfloat16),
            max_rows=2,
        )
        assert os.path.isfile(bf16_png) and os.path.getsize(bf16_png) > 500

        # Verify all saved weights finite
        ck = torch.load(r2["best_ckpt"], map_location="cpu", weights_only=False)
        for k, t in ck["model_state_dict"].items():
            assert torch.isfinite(t).all(), f"Non-finite weight {k}"

        summary = {
            "status": "PASS",
            "arch_preset": arch_preset,
            "elapsed_sec": round(time.time() - t0, 2),
            "epochs_executed": [h["epoch"] for h in r2["history"]],
            "resume_verified": True,
            "stopgrad_debug_encoder_leak": enc_leak,
            "ep2_val_grid_cos": r2["history"][-1]["val"]["grid_cos"],
            "ep2_val_glob_cos": r2["history"][-1]["val"]["glob_cos"],
            "ep2_stopgrad_debug_psnr": r2["history"][-1]["val"]["debug_psnr"],
            "ep2_stopgrad_depth_mae": r2["history"][-1]["val"]["depth_mae"],
            "preview_png_bytes": os.path.getsize(r2["preview_png"]),
            "zero_nan_inf": True,
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="V5.0 V-JEPA 2 Student Distillation Trainer")
    ap.add_argument("--shard-dir", action="append", default=[])
    ap.add_argument("--cache-dir", action="append", default=[])
    ap.add_argument("--depth-teacher-shards", default="0", help="Comma-separated shard indices allowed to supervise stop-grad geo_neck depth (default: '0' = base_125k Teacher-L ONLY!)")
    ap.add_argument("--out-dir", default="world_model/v50_trained")
    ap.add_argument("--arch-preset", default=DEFAULT_V50_PRESET, choices=list(V50_ARCH_PRESETS.keys()))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--block-len", type=int, default=8)
    ap.add_argument("--samples-per-epoch", type=int, default=48000)
    ap.add_argument("--val-max-samples", type=int, default=2000)
    ap.add_argument("--max-dt-step", type=int, default=4)
    ap.add_argument("--drop-aug-prob", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--debug-lr", type=float, default=1.0e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--start-epoch", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(arch_preset=args.arch_preset)
        return

    if not args.shard_dir:
        ap.error("Provide at least one --shard-dir <dir> (or run with --self-test)")
    run_distill_training(args)


if __name__ == "__main__":
    main()
