#!/usr/bin/env python3
"""
v6 防過擬合泛化強化版 Early-Fusion 16ch 抗掉幀 8 幀駕駛訓練 (train_v6.py)
專為 37 分鐘單人駕駛資料集解決「死背特定街道地標 -> 真正泛化看馬路與車流」設計：
1. 空間隨機微裁切/縮放 (Random Crop 88%~100% + 水平偏移 <= 4%)，徹底打破像素級地標記憶！
2. 上半部地標隨機遮罩 (Landmark Cutout)，逼網路聚焦馬路、車道線與前車，不背大樓與樹！
3. FiLM 殘差口令調變 + 強 Dropout (0.35/0.25) + 強 Weight Decay (0.05) + 溫和 Backbone LR (6e-5)！
4. 完整 Remote Play 掉幀重複模擬 (1..3 幀凍結) + 延遲抖動 + 車尾去偏置色偏增強！
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.models as tv_models

NUM_HIST_FRAMES = 8
NUM_CHUNK_STEPS = 8
NUM_COMMANDS = 4  # 0=LEFT, 1=STRAIGHT, 2=RIGHT, 3=FREE_DRIVE
N_STEER_BINS = 21
N_PEDAL_BINS = 11

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CACHE_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/cache"
CKPT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)


class HLGaussActionHeadV6(nn.Module):
    def __init__(self, in_dim: int, num_chunk: int = NUM_CHUNK_STEPS, drop: float = 0.25):
        super().__init__()
        self.num_chunk = num_chunk
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(256, 160),
            nn.LayerNorm(160),
            nn.GELU(),
        )
        self.steer_logits = nn.Linear(160, num_chunk * N_STEER_BINS)
        self.thr_logits = nn.Linear(160, num_chunk * N_PEDAL_BINS)
        self.brk_logits = nn.Linear(160, num_chunk * N_PEDAL_BINS)
        self.brake_evt = nn.Linear(160, 1)

        self.register_buffer("steer_centers", torch.linspace(-1.0, 1.0, N_STEER_BINS), persistent=False)
        self.register_buffer("pedal_centers", torch.linspace(0.0, 1.0, N_PEDAL_BINS), persistent=False)

    def forward(self, z: torch.Tensor):
        B = z.shape[0]
        h = self.trunk(z)
        ls = self.steer_logits(h).view(B, self.num_chunk, N_STEER_BINS)
        lt = self.thr_logits(h).view(B, self.num_chunk, N_PEDAL_BINS)
        lb = self.brk_logits(h).view(B, self.num_chunk, N_PEDAL_BINS)
        be = self.brake_evt(h).squeeze(-1)

        steer = (torch.softmax(ls, dim=-1) * self.steer_centers).sum(dim=-1)
        thr = (torch.softmax(lt, dim=-1) * self.pedal_centers).sum(dim=-1)
        brk = (torch.softmax(lb, dim=-1) * self.pedal_centers).sum(dim=-1)
        chunk = torch.stack([steer, thr, brk], dim=-1)
        return chunk, be, (ls, lt, lb)


class GeneralizedEF16DrivingNet(nn.Module):
    """抗過擬合 + FiLM 導航調變 + 16ch Early-Fusion 8 幀抗掉幀網路。"""

    def __init__(self, num_chunk: int = NUM_CHUNK_STEPS, pretrained: bool = True):
        super().__init__()
        self.num_chunk = num_chunk
        in_ch = 16

        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet18(weights=weights)

        old_w = backbone.conv1.weight.data
        new_conv = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_w
            mean_w = old_w.mean(dim=1, keepdim=True)
            new_conv.weight[:, 3:10] = mean_w.repeat(1, 7, 1, 1) * (2.5 / 16.0)
            new_conv.weight[:, 10:14] = mean_w.repeat(1, 4, 1, 1) * (2.0 / 16.0)
            new_conv.weight[:, 14:16] = 0.01 * torch.randn_like(new_conv.weight[:, 14:16])
        backbone.conv1 = new_conv

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.l3_reduce = nn.Sequential(
            nn.Conv2d(256, 24, kernel_size=1, bias=False),
            nn.GroupNorm(8, 24),
            nn.GELU(),
        )
        self.l4_reduce = nn.Sequential(
            nn.Conv2d(512, 48, kernel_size=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.spatial_fuse = nn.Sequential(
            nn.Dropout2d(0.15),
            nn.Conv2d(72, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        # 32 * 5 * 8 = 1280 -> 384 (精簡維度抗過擬合！)
        self.vis_proj = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(0.35),
            nn.Linear(32 * 5 * 8, 384),
            nn.LayerNorm(384),
            nn.GELU(),
        )
        self.stale_enc = nn.Sequential(
            nn.Linear(14, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # 純視覺頭 (416 維)
        self.free_head = HLGaussActionHeadV6(416, num_chunk=num_chunk, drop=0.25)

        # FiLM 導航口令調變 + 拼接 (416 + 64 = 480)
        self.cmd_emb = nn.Embedding(NUM_COMMANDS, 64)
        self.cmd_film = nn.Linear(64, 416 * 2)
        self.guided_head = HLGaussActionHeadV6(480, num_chunk=num_chunk, drop=0.25)

        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, 144), torch.linspace(-1.0, 1.0, 256), indexing="ij")
        self.register_buffer("coords_full", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)

    def build_early_fusion_inputs(self, frames_01: torch.Tensor):
        B, T, C, H, W = frames_01.shape
        cur_rgb = (frames_01[:, -1] - self.img_mean) / self.img_std
        gray = 0.299 * frames_01[:, :, 0] + 0.587 * frames_01[:, :, 1] + 0.114 * frames_01[:, :, 2]
        hist_g = (gray[:, :-1] - 0.5) * 2.0

        d_short = ((gray[:, 7] - gray[:, 6]) * 4.5).clamp(-3.0, 3.0).unsqueeze(1)
        d_m1 = ((gray[:, 7] - gray[:, 4]) * 4.0).clamp(-3.0, 3.0).unsqueeze(1)
        d_m2 = ((gray[:, 7] - gray[:, 2]) * 3.5).clamp(-3.0, 3.0).unsqueeze(1)
        d_long = ((gray[:, 7] - gray[:, 0]) * 3.0).clamp(-3.0, 3.0).unsqueeze(1)

        if H == 144 and W == 256:
            coords = self.coords_full.expand(B, -1, -1, -1).to(dtype=frames_01.dtype)
        else:
            coords = F.interpolate(self.coords_full, size=(H, W), mode="bilinear", align_corners=False).expand(B, -1, -1, -1).to(dtype=frames_01.dtype)

        x16 = torch.cat([cur_rgb, hist_g, d_short, d_m1, d_m2, d_long, coords], dim=1)
        adj_diff = ((gray[:, 1:] - gray[:, :-1]).abs().mean(dim=(2, 3)) * 10.0).clamp(0.0, 2.0)
        is_stale = (adj_diff < 0.025).to(frames_01.dtype)
        stale_vec = torch.cat([adj_diff, is_stale], dim=-1)
        return x16, stale_vec

    def forward(self, frames_01: torch.Tensor, cmd: torch.Tensor, return_both: bool = False):
        x16, stale_vec = self.build_early_fusion_inputs(frames_01)
        h = self.stem(x16)
        h = self.layer1(h)
        h = self.layer2(h)
        h3 = self.layer3(h)
        h4 = self.layer4(h3)

        f3 = F.interpolate(self.l3_reduce(h3), size=(5, 8), mode="bilinear", align_corners=False)
        f4 = F.interpolate(self.l4_reduce(h4), size=(5, 8), mode="bilinear", align_corners=False)
        s = self.spatial_fuse(torch.cat([f3, f4], dim=1))
        vis = torch.cat([self.vis_proj(s), self.stale_enc(stale_vec)], dim=-1)  # (B, 416)

        free_chunk, free_brk, free_logits = self.free_head(vis)

        c_emb = self.cmd_emb(cmd)
        gamma, beta = self.cmd_film(c_emb).chunk(2, dim=-1)
        vis_mod = vis * (1.0 + 0.3 * torch.tanh(gamma)) + 0.3 * beta
        guided_chunk, guided_brk, guided_logits = self.guided_head(torch.cat([vis_mod, c_emb], dim=-1))

        if return_both:
            return guided_chunk, guided_brk, guided_logits, free_chunk, free_brk, free_logits

        is_free = (cmd == 3).view(-1, 1, 1)
        out_chunk = torch.where(is_free, free_chunk, guided_chunk)
        out_brk = torch.where(cmd == 3, free_brk, guided_brk)
        return out_chunk, out_brk


class GTA6GenDataset(Dataset):
    def __init__(
        self,
        mm_path: str,
        labels: dict,
        indices: np.ndarray,
        is_train: bool = True,
        aug_strength: float = 1.0,
        force_drop_prob: float = 0.0,
        lat_shift: int = 0,
        force_free: bool = False,
        seed: int = 2026,
    ):
        self.n_total = len(labels["steer"])
        self.mm_path = mm_path
        self._frames = None
        self.steer = labels["steer"]
        self.throttle = labels["throttle"]
        self.brake = labels["brake"]
        self.cmd = labels["cmd"]
        self.hist_offsets = labels["hist_offsets"]
        self.fut_offsets = labels["fut_offsets"]
        self.indices = indices
        self.is_train = is_train
        self.aug_strength = aug_strength
        self.force_drop_prob = force_drop_prob
        self.lat_shift = lat_shift
        self.force_free = force_free
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        t = int(self.indices[i])
        s = self.aug_strength

        if self.is_train:
            jitter = int(self.rng.integers(-2, 0)) if (s > 0.0 and self.rng.random() < 0.35 * s) else 0
            h_idx = t + self.hist_offsets + jitter
            if s > 0.0 and self.rng.random() < (0.65 * s):
                n_drop = int(self.rng.integers(1, 4))
                drop_pos = self.rng.choice(np.arange(1, NUM_HIST_FRAMES), size=n_drop, replace=False)
                drop_pos.sort()
                for p in drop_pos:
                    h_idx[p] = h_idx[p - 1]
        else:
            h_idx = t + self.hist_offsets + self.lat_shift
            if self.force_drop_prob > 0.0:
                local_rng = np.random.default_rng((t * 1315423911 + int(self.force_drop_prob * 1000)) & 0xFFFFFFFF)
                for p in range(1, NUM_HIST_FRAMES):
                    if local_rng.random() < self.force_drop_prob:
                        h_idx[p] = h_idx[p - 1]

        if self._frames is None:
            self._frames = np.memmap(self.mm_path, dtype=np.uint8, mode="r", shape=(self.n_total, 144, 256, 3))
        seq = np.array(self._frames[h_idx], copy=True)

        f_idx = t + self.fut_offsets
        y_steer = self.steer[f_idx].copy()
        y_thr = self.throttle[f_idx].copy()
        y_brk = self.brake[f_idx].copy()
        c = 3 if self.force_free else int(self.cmd[t])

        # 防地標記憶增強 (1) 空間微平移 + Steer 物理補償 (NVIDIA PilotNet 經典抗過擬合神招！)
        # 畫面往右裁 (shift_x > 0 代表車身視覺偏左 -> 稍微加一點正 steer 拉回右邊；反之亦然！)
        if self.is_train and s > 0.0 and self.rng.random() < (0.65 * s):
            dx = int(self.rng.integers(-10, 11))  # ±10px (~4% 寬度)
            dy = int(self.rng.integers(-6, 7))    # ±6px
            if dx != 0 or dy != 0:
                out_seq = np.zeros_like(seq)
                src_x0 = max(0, dx); src_x1 = min(256, 256 + dx)
                dst_x0 = max(0, -dx); dst_x1 = min(256, 256 - dx)
                src_y0 = max(0, dy); src_y1 = min(144, 144 + dy)
                dst_y0 = max(0, -dy); dst_y1 = min(144, 144 - dy)
                out_seq[:, dst_y0:dst_y1, dst_x0:dst_x1, :] = seq[:, src_y0:src_y1, src_x0:src_x1, :]
                seq = out_seq
                # 溫和物理修正：畫面被往左推 (dx>0，代表車頭偏右)，稍微補一點左轉；dx<0 補一點右轉
                y_steer = np.clip(y_steer - (dx / 10.0) * 0.06, -1.0, 1.0)

        # 防地標記憶增強 (2) 上半部地標隨機遮罩 (Random Cutout in upper sky/buildings, 不擋路面！)
        if self.is_train and s > 0.0 and self.rng.random() < (0.55 * s):
            for _ in range(int(self.rng.integers(1, 3))):
                bh = int(self.rng.integers(16, 40))
                bw = int(self.rng.integers(24, 68))
                by = int(self.rng.integers(0, max(1, 74 - bh)))
                bx = int(self.rng.integers(0, 256 - bw))
                fill = int(self.rng.integers(40, 200))
                seq[:, by:by + bh, bx:bx + bw, :] = fill

        # 防過擬合紅皮卡 (3) 車尾區域色偏/灰階擾動
        if self.is_train and s > 0.0 and self.rng.random() < (0.45 * s):
            roi = seq[:, 84:144, 80:176, :]
            mode = int(self.rng.integers(0, 3))
            if mode == 0:
                perm = self.rng.permutation(3)
                seq[:, 84:144, 80:176, :] = roi[..., perm]
            elif mode == 1:
                gray = roi.mean(axis=-1, keepdims=True).astype(np.uint8)
                scale = float(self.rng.uniform(0.65, 1.35))
                seq[:, 84:144, 80:176, :] = np.clip(gray * scale, 0, 255).astype(np.uint8)
            else:
                tint = self.rng.uniform(0.65, 1.35, size=(1, 1, 1, 3)).astype(np.float32)
                seq[:, 84:144, 80:176, :] = np.clip(roi.astype(np.float32) * tint, 0, 255).astype(np.uint8)

        x = torch.from_numpy(seq).permute(0, 3, 1, 2).float().div_(255.0)
        y = torch.from_numpy(np.stack([y_steer, y_thr, y_brk], axis=-1).astype(np.float32))
        return x, torch.tensor(c, dtype=torch.long), y


def apply_gpu_augmentations(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    if strength <= 0.0:
        return x
    B = x.shape[0]
    device = x.device
    bright = 1.0 + (torch.rand((B, 1, 1, 1, 1), device=device) * 0.40 - 0.20) * strength
    contrast = 1.0 + (torch.rand((B, 1, 1, 1, 1), device=device) * 0.36 - 0.18) * strength
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    x = (x - mean) * contrast + mean * bright
    gain = 1.0 + (torch.rand((B, 1, 3, 1, 1), device=device) * 0.22 - 0.11) * strength
    x = x * gain
    mask = (torch.rand((B, 1, 1, 1, 1), device=device) < (0.35 * strength)).float()
    noise = torch.randn_like(x) * 0.020 * mask
    return (x + noise).clamp(0.0, 1.0)


def make_hl_gauss_targets(y: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
    diff = y.unsqueeze(-1) - centers.view(1, 1, -1)
    return torch.softmax(-0.5 * (diff / sigma) ** 2, dim=-1)


def soft_ce(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    return -(target_probs * F.log_softmax(logits, dim=-1)).sum(dim=-1)


def compute_loss_v6(
    pred_chunk: torch.Tensor,
    pred_brk_logit: torch.Tensor,
    logits_tuple: tuple,
    target_chunk: torch.Tensor,
    step_weights: torch.Tensor,
    steer_centers: torch.Tensor,
    pedal_centers: torch.Tensor,
):
    ls, lt, lb = logits_tuple
    p_s, p_t, p_b = pred_chunk[..., 0], pred_chunk[..., 1], pred_chunk[..., 2]
    y_s, y_t, y_b = target_chunk[..., 0], target_chunk[..., 1], target_chunk[..., 2]

    qs = make_hl_gauss_targets(y_s.clamp(-1.0, 1.0), steer_centers, sigma=0.09)
    qt = make_hl_gauss_targets(y_t.clamp(0.0, 1.0), pedal_centers, sigma=0.08)
    qb = make_hl_gauss_targets(y_b.clamp(0.0, 1.0), pedal_centers, sigma=0.08)

    w_s = (1.0 + 0.65 * (y_s.abs() > 0.25).float()) * step_weights
    ce_s = (soft_ce(ls, qs) * w_s).mean()
    mse_s = (((p_s - y_s) ** 2) * w_s).mean()

    w_t = (1.0 + 0.35 * (y_t < 0.20).float()) * step_weights
    ce_t = (soft_ce(lt, qt) * w_t).mean()
    mse_t = (((p_t - y_t) ** 2) * step_weights).mean()

    w_b = (1.0 + 2.40 * (y_b > 0.15).float()) * step_weights
    ce_b = (soft_ce(lb, qb) * w_b).mean()
    mse_b = (((p_b - y_b) ** 2) * w_b).mean()

    y_brk_evt = (y_b[:, :3].max(dim=1).values > 0.15).float()
    bce_brk = F.binary_cross_entropy_with_logits(
        pred_brk_logit,
        y_brk_evt,
        pos_weight=torch.tensor(3.0, device=pred_chunk.device),
    )

    acc = pred_chunk[:, 2:] - 2.0 * pred_chunk[:, 1:-1] + pred_chunk[:, :-2]
    smooth = (acc ** 2).mean()

    total = (
        1.3 * ce_s + 0.65 * ce_t + 1.1 * ce_b
        + 3.2 * mse_s + 1.0 * mse_t + 2.5 * mse_b
        + 0.40 * bce_brk + 0.05 * smooth
    )
    return total


@torch.no_grad()
def evaluate_v6(model, mm_path, labels, eval_indices, device, scenarios, batch_size=64):
    model.eval()
    results = {}
    for sc_name, drop_prob, lat_shift, force_free in scenarios:
        ds = GTA6GenDataset(
            mm_path, labels, eval_indices,
            is_train=False, force_drop_prob=drop_prob, lat_shift=lat_shift, force_free=force_free,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
        ps_l, pt_l, pb_l, pbp_l, cps_l = [], [], [], [], []
        ys_l, yt_l, yb_l, cys_l = [], [], [], []
        for x, cmd, y in loader:
            x = x.to(device, non_blocking=True)
            cmd = cmd.to(device, non_blocking=True)
            pred, brk_logit = model(x, cmd)
            p_np = pred.cpu().numpy()
            y_np = y.numpy()
            ps_l.append(p_np[:, 0, 0]); ys_l.append(y_np[:, 0, 0])
            pt_l.append(p_np[:, 0, 1]); yt_l.append(y_np[:, 0, 1])
            pb_l.append(p_np[:, 0, 2]); yb_l.append(y_np[:, 0, 2])
            pbp_l.append(torch.sigmoid(brk_logit).cpu().numpy())
            cps_l.append(p_np[:, :, 0]); cys_l.append(y_np[:, :, 0])

        ps = np.concatenate(ps_l); ys = np.concatenate(ys_l)
        pt = np.concatenate(pt_l); yt = np.concatenate(yt_l)
        pb = np.concatenate(pb_l); yb = np.concatenate(yb_l)
        pbp = np.concatenate(pbp_l)
        cps = np.concatenate(cps_l, axis=0); cys = np.concatenate(cys_l, axis=0)

        steer_mae = float(np.mean(np.abs(ps - ys)))
        chunk_steer_mae = float(np.mean(np.abs(cps - cys)))
        steer_corr = float(np.corrcoef(ps, ys)[0, 1]) if np.std(ps) > 1e-6 else 0.0
        turn_mask = np.abs(ys) > 0.25
        turn_mae = float(np.mean(np.abs(ps[turn_mask] - ys[turn_mask]))) if np.any(turn_mask) else 0.0
        turn_dir_acc = float(np.mean(np.sign(ps[turn_mask]) == np.sign(ys[turn_mask]))) if np.any(turn_mask) else 0.0

        thr_mae = float(np.mean(np.abs(pt - yt)))
        thr_corr = float(np.corrcoef(pt, yt)[0, 1]) if np.std(pt) > 1e-6 else 0.0
        brk_mae = float(np.mean(np.abs(pb - yb)))
        brk_corr = float(np.corrcoef(pb, yb)[0, 1]) if np.std(pb) > 1e-6 else 0.0

        y_brk_bin = yb > 0.15
        p_brk_bin = (pb > 0.22) | (pbp > 0.55)
        tp = int(np.sum(y_brk_bin & p_brk_bin))
        fp = int(np.sum((~y_brk_bin) & p_brk_bin))
        fn = int(np.sum(y_brk_bin & (~p_brk_bin)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        brk_f1 = 2 * prec * rec / max(1e-6, prec + rec)

        score = steer_corr * 0.45 + turn_dir_acc * 0.25 + brk_f1 * 0.20 + thr_corr * 0.10 - steer_mae * 0.55
        results[sc_name] = {
            "steer_mae": round(steer_mae, 4),
            "chunk_steer_mae": round(chunk_steer_mae, 4),
            "steer_corr": round(steer_corr, 4),
            "pred_std": round(float(np.std(ps)), 4),
            "turn_mae": round(turn_mae, 4),
            "turn_dir_acc": round(turn_dir_acc, 4),
            "thr_mae": round(thr_mae, 4),
            "thr_corr": round(thr_corr, 4),
            "brk_mae": round(brk_mae, 4),
            "brk_corr": round(brk_corr, 4),
            "brk_prec": round(prec, 4),
            "brk_rec": round(rec, 4),
            "brk_f1": round(brk_f1, 4),
            "score": round(score, 4),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-epoch", type=int, default=20000)
    parser.add_argument("--lr-backbone", type=float, default=7.0e-5)
    parser.add_argument("--lr-head", type=float, default=3.2e-4)
    parser.add_argument("--val-stride", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--run-name", type=str, default="v6_gen_ef16_8f")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[train-v6] Device: {device} | run: {args.run_name} | epochs: {args.epochs}", flush=True)

    labels = dict(np.load(os.path.join(CACHE_DIR, "labels_and_splits.npz")))
    mm_path = os.path.join(CACHE_DIR, "frames_144x256_rgb.dat")

    train_idx = labels["train_idx"]
    val_idx = labels["val_idx"][:: args.val_stride]

    st_tr = labels["steer"][train_idx]
    br_tr = labels["brake"][train_idx]
    sample_w = np.ones(len(train_idx), dtype=np.float64)
    sample_w[np.abs(st_tr) > 0.22] = 1.40
    sample_w[np.abs(st_tr) > 0.55] = 1.75
    sample_w[br_tr > 0.15] = 2.20

    model = GeneralizedEF16DrivingNet(pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    batches_per_ep = min(args.samples_per_epoch, len(train_idx)) // args.batch_size
    print(f"[train-v6] Params: {n_params:.2f}M | batches/ep: {batches_per_ep} | val: {len(val_idx)}", flush=True)

    backbone_params = (
        list(model.stem.parameters())
        + list(model.layer1.parameters())
        + list(model.layer2.parameters())
        + list(model.layer3.parameters())
        + list(model.layer4.parameters())
    )
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=5.0e-2,
    )
    total_steps = args.epochs * batches_per_ep
    warmup_steps = min(200, batches_per_ep // 2)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    step_weights = torch.tensor([1.6, 1.35, 1.15, 1.0, 0.9, 0.8, 0.7, 0.6], device=device).view(1, NUM_CHUNK_STEPS)
    steer_centers = torch.linspace(-1.0, 1.0, N_STEER_BINS, device=device)
    pedal_centers = torch.linspace(0.0, 1.0, N_PEDAL_BINS, device=device)

    val_scenarios = [
        ("val_clean", 0.0, 0, False),
        ("val_drop30", 0.30, -1, False),
        ("val_free", 0.0, 0, True),
    ]

    best_score = -1e9
    history = []

    for ep in range(1, args.epochs + 1):
        aug_s = 0.50 if ep == 1 else 1.0
        train_ds = GTA6GenDataset(mm_path, labels, train_idx, is_train=True, aug_strength=aug_s, seed=7000 + ep * 53)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_w),
            num_samples=min(args.samples_per_epoch, len(train_idx)),
            replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, drop_last=True)

        t0 = time.time()
        model.train()
        m_tot, m_g, m_f = 0.0, 0.0, 0.0
        n_b = 0

        for b_idx, (x, cmd, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            cmd = cmd.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x = apply_gpu_augmentations(x, strength=aug_s)

            optimizer.zero_grad(set_to_none=True)
            gp, gb, gl, fp, fb, fl = model(x, cmd, return_both=True)
            loss_g = compute_loss_v6(gp, gb, gl, y, step_weights, steer_centers, pedal_centers)
            loss_f = compute_loss_v6(fp, fb, fl, y, step_weights, steer_centers, pedal_centers)
            loss = loss_g + 1.10 * loss_f

            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            optimizer.step()
            scheduler.step()

            m_tot += float(loss.item()); m_g += float(loss_g.item()); m_f += float(loss_f.item())
            n_b += 1

            if (b_idx + 1) % 150 == 0 or (b_idx + 1) == len(train_loader):
                print(
                    f"  Ep {ep:02d} (aug={aug_s:.2f}) [{b_idx+1:4d}/{len(train_loader)}] "
                    f"tot={m_tot/n_b:.3f} (guided={m_g/n_b:.3f} vis={m_f/n_b:.3f}) "
                    f"lr={scheduler.get_last_lr()[1]:.2e} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        t_val = time.time()
        res = evaluate_v6(model, mm_path, labels, val_idx, device, val_scenarios, batch_size=64)
        m_c, m_d30, m_fr = res["val_clean"], res["val_drop30"], res["val_free"]
        comb_score = 0.40 * m_c["score"] + 0.35 * m_d30["score"] + 0.25 * m_fr["score"]

        print(
            f"[Ep {ep:02d} DONE in {time.time()-t0:.1f}s (3-scn val: {time.time()-t_val:.1f}s)] comb={comb_score:.4f}\n"
            f"  CLEAN : steer_mae={m_c['steer_mae']:.4f} corr={m_c['steer_corr']:.3f} std={m_c['pred_std']:.3f} "
            f"turn_acc={m_c['turn_dir_acc']*100:.1f}% thr_corr={m_c['thr_corr']:.3f} brk_f1={m_c['brk_f1']:.3f} (P={m_c['brk_prec']:.2f} R={m_c['brk_rec']:.2f})\n"
            f"  DROP30: steer_mae={m_d30['steer_mae']:.4f} corr={m_d30['steer_corr']:.3f} turn_acc={m_d30['turn_dir_acc']*100:.1f}% brk_f1={m_d30['brk_f1']:.3f}\n"
            f"  FREE  : steer_mae={m_fr['steer_mae']:.4f} corr={m_fr['steer_corr']:.3f} std={m_fr['pred_std']:.3f} turn_acc={m_fr['turn_dir_acc']*100:.1f}% brk_f1={m_fr['brk_f1']:.3f}",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "aug_strength": aug_s,
            "train": {"tot": round(m_tot / max(1, n_b), 4), "guided": round(m_g / max(1, n_b), 4), "vis_only": round(m_f / max(1, n_b), 4)},
            **res,
            "comb_score": round(comb_score, 4),
        }
        history.append(rec)

        ckpt_data = {
            "epoch": ep,
            "run_name": args.run_name,
            "arch": "GeneralizedEF16DrivingNet",
            "model": model.state_dict(),
            "metrics": rec,
            "hist_offsets": labels["hist_offsets"].tolist(),
            "fut_offsets": labels["fut_offsets"].tolist(),
        }
        torch.save(ckpt_data, os.path.join(CKPT_DIR, f"{args.run_name}_latest.pt"))
        if comb_score > best_score:
            best_score = comb_score
            torch.save(ckpt_data, os.path.join(CKPT_DIR, f"{args.run_name}_best.pt"))
            print(f"  ★ New BEST saved! comb_score={best_score:.4f}", flush=True)

        with open(os.path.join(CKPT_DIR, f"{args.run_name}_history.json"), "w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
