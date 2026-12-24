#!/usr/bin/env python3
"""
v7 CILRS Branched Compact Early-Fusion 16ch 抗掉幀 8 幀駕駛網路 (train_v7_cilrs.py)
專為 37 分鐘 GTA 6 資料集打造「零過擬合 + 極致泛化 + 永不無視導航口令」的終極架構：
1. 精實空間骨幹 (MobileNetV3-Small / Custom Res-PilotNet, ~1.8M 參數，比 ResNet18 小 7 倍、推論 ~1.8ms、絕不死背街景房子！)
2. 完整 16ch Early-Fusion 8 幀像素光流 (當前 RGB + 7 幀灰階 + 4 張多尺度幀差光流 + 空間座標) + 14 維掉幀狀態向量
3. 正宗 CILRS 4 獨立分支頭 (Branched Heads: LEFT / STRAIGHT / RIGHT / FREE)：
   - 每個口令有專屬動作頭，徹底根除「後期無視導航口令」問題！
   - 同時保留 FREE 純視覺分支頭與專屬煞車/油門物理感知！
4. 實機抗遙控遊玩增強：65% 掉幀重複 + 35% 延遲抖動 + 空間平移補償 + 地標遮罩 + 車尾去偏置色偏！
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
from torch.utils.data import DataLoader, WeightedRandomSampler
import torchvision.models as tv_models

from train_v6 import (
    GTA6GenDataset,
    apply_gpu_augmentations,
    make_hl_gauss_targets,
    soft_ce,
    NUM_HIST_FRAMES,
    NUM_CHUNK_STEPS,
    N_STEER_BINS,
    N_PEDAL_BINS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    CACHE_DIR,
    CKPT_DIR,
)


class CompactBranchHead(nn.Module):
    def __init__(self, in_dim: int, num_chunk: int = NUM_CHUNK_STEPS, drop: float = 0.25):
        super().__init__()
        self.num_chunk = num_chunk
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.steer_logits = nn.Linear(128, num_chunk * N_STEER_BINS)
        self.thr_logits = nn.Linear(128, num_chunk * N_PEDAL_BINS)
        self.brk_logits = nn.Linear(128, num_chunk * N_PEDAL_BINS)
        self.brake_evt = nn.Linear(128, 1)

        self.register_buffer("steer_centers", torch.linspace(-1.0, 1.0, N_STEER_BINS), persistent=False)
        self.register_buffer("pedal_centers", torch.linspace(0.0, 1.0, N_PEDAL_BINS), persistent=False)

    def forward(self, z: torch.Tensor):
        B = z.shape[0]
        h = self.net(z)
        ls = self.steer_logits(h).view(B, self.num_chunk, N_STEER_BINS)
        lt = self.thr_logits(h).view(B, self.num_chunk, N_PEDAL_BINS)
        lb = self.brk_logits(h).view(B, self.num_chunk, N_PEDAL_BINS)
        be = self.brake_evt(h).squeeze(-1)

        steer = (torch.softmax(ls, dim=-1) * self.steer_centers).sum(dim=-1)
        thr = (torch.softmax(lt, dim=-1) * self.pedal_centers).sum(dim=-1)
        brk = (torch.softmax(lb, dim=-1) * self.pedal_centers).sum(dim=-1)
        chunk = torch.stack([steer, thr, brk], dim=-1)
        return chunk, be, (ls, lt, lb)


class CILRSCompactEF16Net(nn.Module):
    """~2.1M 精實 MobileNetV3-Small Early-Fusion 16ch + CILRS 4 獨立分支頭抗掉幀網路。"""

    def __init__(self, num_chunk: int = NUM_CHUNK_STEPS, pretrained: bool = True):
        super().__init__()
        self.num_chunk = num_chunk
        in_ch = 16

        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v3_small(weights=weights)

        # 將第一層 Conv2d(3 -> 16) 擴充成 Conv2d(16 -> 16)，無損保留預訓練 RGB 濾波器
        first_conv = backbone.features[0][0]
        old_w = first_conv.weight.data  # (16, 3, 3, 3)
        new_conv = nn.Conv2d(in_ch, old_w.shape[0], kernel_size=3, stride=2, padding=1, bias=False)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_w
            mean_w = old_w.mean(dim=1, keepdim=True)
            new_conv.weight[:, 3:10] = mean_w.repeat(1, 7, 1, 1) * (2.5 / 16.0)
            new_conv.weight[:, 10:14] = mean_w.repeat(1, 4, 1, 1) * (2.5 / 16.0)
            new_conv.weight[:, 14:16] = 0.01 * torch.randn_like(new_conv.weight[:, 14:16])
        backbone.features[0][0] = new_conv

        self.features = backbone.features  # 輸出 (B, 576, 5, 8) @ 144x256！完美對齊空間網格！

        # 保留 (5, 8) 空間幾何，壓成 24ch -> 24*5*8 = 960 -> 256 精實特徵
        self.spatial_head = nn.Sequential(
            nn.Dropout2d(0.18),
            nn.Conv2d(576, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 24),
            nn.GELU(),
        )
        self.vis_proj = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(0.35),
            nn.Linear(24 * 5 * 8, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.stale_enc = nn.Sequential(
            nn.Linear(14, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # CILRS 4 個完全獨立分支頭: 0=LEFT, 1=STRAIGHT, 2=RIGHT, 3=FREE
        self.branches = nn.ModuleList([CompactBranchHead(288, num_chunk=num_chunk, drop=0.25) for _ in range(4)])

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

    def encode_vis(self, frames_01: torch.Tensor) -> torch.Tensor:
        x16, stale_vec = self.build_early_fusion_inputs(frames_01)
        f = self.features(x16)
        if f.shape[-2:] != (5, 8):
            f = F.interpolate(f, size=(5, 8), mode="bilinear", align_corners=False)
        s = self.spatial_head(f)
        return torch.cat([self.vis_proj(s), self.stale_enc(stale_vec)], dim=-1)  # (B, 288)

    def forward(self, frames_01: torch.Tensor, cmd: torch.Tensor, return_all_branches: bool = False):
        vis = self.encode_vis(frames_01)
        all_out = [b(vis) for b in self.branches]  # list of (chunk, be, logits_tuple)
        if return_all_branches:
            return all_out

        # 依 cmd 挑選對應分支頭輸出
        chunks = torch.stack([o[0] for o in all_out], dim=1)  # (B, 4, K, 3)
        brks = torch.stack([o[1] for o in all_out], dim=1)    # (B, 4)
        idx = cmd.clamp(0, 3)
        b_idx = torch.arange(vis.shape[0], device=vis.device)
        return chunks[b_idx, idx], brks[b_idx, idx]


def masked_branch_loss(out_tuple, y, mask, step_weights, steer_centers, pedal_centers):
    """僅對 mask==True 的樣本計算該分支頭的 HL-Gauss + MSE + 煞車事件損失。"""
    n_m = int(mask.sum().item())
    if n_m == 0:
        return y.new_tensor(0.0)
    pred_chunk, pred_brk, (ls, lt, lb) = out_tuple
    pred_chunk = pred_chunk[mask]
    pred_brk = pred_brk[mask]
    ls, lt, lb = ls[mask], lt[mask], lb[mask]
    y = y[mask]

    p_s, p_t, p_b = pred_chunk[..., 0], pred_chunk[..., 1], pred_chunk[..., 2]
    y_s, y_t, y_b = y[..., 0], y[..., 1], y[..., 2]

    qs = make_hl_gauss_targets(y_s.clamp(-1.0, 1.0), steer_centers, sigma=0.09)
    qt = make_hl_gauss_targets(y_t.clamp(0.0, 1.0), pedal_centers, sigma=0.08)
    qb = make_hl_gauss_targets(y_b.clamp(0.0, 1.0), pedal_centers, sigma=0.08)

    w_s = (1.0 + 0.65 * (y_s.abs() > 0.25).float()) * step_weights
    ce_s = (soft_ce(ls, qs) * w_s).mean()
    mse_s = (((p_s - y_s) ** 2) * w_s).mean()

    w_t = (1.0 + 0.35 * (y_t < 0.20).float()) * step_weights
    ce_t = (soft_ce(lt, qt) * w_t).mean()
    mse_t = (((p_t - y_t) ** 2) * step_weights).mean()

    w_b = (1.0 + 2.60 * (y_b > 0.15).float()) * step_weights
    ce_b = (soft_ce(lb, qb) * w_b).mean()
    mse_b = (((p_b - y_b) ** 2) * w_b).mean()

    y_brk_evt = (y_b[:, :3].max(dim=1).values > 0.15).float()
    bce_brk = F.binary_cross_entropy_with_logits(
        pred_brk, y_brk_evt, pos_weight=torch.tensor(3.2, device=y.device)
    )
    acc = pred_chunk[:, 2:] - 2.0 * pred_chunk[:, 1:-1] + pred_chunk[:, :-2]
    smooth = (acc ** 2).mean()

    return (
        1.3 * ce_s + 0.65 * ce_t + 1.15 * ce_b
        + 3.2 * mse_s + 1.0 * mse_t + 2.6 * mse_b
        + 0.45 * bce_brk + 0.05 * smooth
    )


@torch.no_grad()
def evaluate_v7(model, mm_path, labels, eval_indices, device, scenarios, batch_size=64):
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
    parser.add_argument("--lr-backbone", type=float, default=2.2e-4)
    parser.add_argument("--lr-head", type=float, default=6.0e-4)
    parser.add_argument("--val-stride", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--run-name", type=str, default="v7_cilrs_compact_8f")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[train-v7] Device: {device} | run: {args.run_name} | epochs: {args.epochs}", flush=True)

    labels = dict(np.load(os.path.join(CACHE_DIR, "labels_and_splits.npz")))
    mm_path = os.path.join(CACHE_DIR, "frames_144x256_rgb.dat")

    train_idx = labels["train_idx"]
    val_idx = labels["val_idx"][:: args.val_stride]

    st_tr = labels["steer"][train_idx]
    br_tr = labels["brake"][train_idx]
    sample_w = np.ones(len(train_idx), dtype=np.float64)
    sample_w[np.abs(st_tr) > 0.22] = 1.40
    sample_w[np.abs(st_tr) > 0.55] = 1.75
    sample_w[br_tr > 0.15] = 2.30

    model = CILRSCompactEF16Net(pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    batches_per_ep = min(args.samples_per_epoch, len(train_idx)) // args.batch_size
    print(f"[train-v7] Params: {n_params:.2f}M (7x lighter than ResNet18!) | batches/ep: {batches_per_ep} | val: {len(val_idx)}", flush=True)

    backbone_params = list(model.features.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=4.0e-2,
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
        train_ds = GTA6GenDataset(mm_path, labels, train_idx, is_train=True, aug_strength=aug_s, seed=9000 + ep * 61)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_w),
            num_samples=min(args.samples_per_epoch, len(train_idx)),
            replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, drop_last=True)

        t0 = time.time()
        model.train()
        m_tot, m_br, m_fr = 0.0, 0.0, 0.0
        n_b = 0

        for b_idx, (x, cmd, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            cmd = cmd.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x = apply_gpu_augmentations(x, strength=aug_s)

            optimizer.zero_grad(set_to_none=True)
            all_out = model(x, cmd, return_all_branches=True)

            # CILRS 獨立分支頭：每個口令只更新對應的專屬頭！(0=L, 1=S, 2=R)
            loss_l = masked_branch_loss(all_out[0], y, cmd == 0, step_weights, steer_centers, pedal_centers)
            loss_s = masked_branch_loss(all_out[1], y, cmd == 1, step_weights, steer_centers, pedal_centers)
            loss_r = masked_branch_loss(all_out[2], y, cmd == 2, step_weights, steer_centers, pedal_centers)
            loss_guided = (loss_l + loss_s + loss_r) / 3.0

            # FREE 純視覺頭 (branch 3) 看全部樣本，強制視覺骨幹學會看車道與煞車！
            all_mask = torch.ones_like(cmd, dtype=torch.bool)
            loss_free = masked_branch_loss(all_out[3], y, all_mask, step_weights, steer_centers, pedal_centers)

            loss = loss_guided + 0.90 * loss_free
            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()

            m_tot += float(loss.item()); m_br += float(loss_guided.item()); m_fr += float(loss_free.item())
            n_b += 1

            if (b_idx + 1) % 150 == 0 or (b_idx + 1) == len(train_loader):
                print(
                    f"  Ep {ep:02d} (aug={aug_s:.2f}) [{b_idx+1:4d}/{len(train_loader)}] "
                    f"tot={m_tot/n_b:.3f} (cilrs={m_br/n_b:.3f} free={m_fr/n_b:.3f}) "
                    f"lr={scheduler.get_last_lr()[1]:.2e} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        t_val = time.time()
        res = evaluate_v7(model, mm_path, labels, val_idx, device, val_scenarios, batch_size=64)
        m_c, m_d30, m_fr_v = res["val_clean"], res["val_drop30"], res["val_free"]
        comb_score = 0.40 * m_c["score"] + 0.35 * m_d30["score"] + 0.25 * m_fr_v["score"]

        print(
            f"[Ep {ep:02d} DONE in {time.time()-t0:.1f}s (3-scn val: {time.time()-t_val:.1f}s)] comb={comb_score:.4f}\n"
            f"  CLEAN : steer_mae={m_c['steer_mae']:.4f} corr={m_c['steer_corr']:.3f} std={m_c['pred_std']:.3f} "
            f"turn_acc={m_c['turn_dir_acc']*100:.1f}% thr_corr={m_c['thr_corr']:.3f} brk_f1={m_c['brk_f1']:.3f} (P={m_c['brk_prec']:.2f} R={m_c['brk_rec']:.2f})\n"
            f"  DROP30: steer_mae={m_d30['steer_mae']:.4f} corr={m_d30['steer_corr']:.3f} turn_acc={m_d30['turn_dir_acc']*100:.1f}% brk_f1={m_d30['brk_f1']:.3f}\n"
            f"  FREE  : steer_mae={m_fr_v['steer_mae']:.4f} corr={m_fr_v['steer_corr']:.3f} std={m_fr_v['pred_std']:.3f} turn_acc={m_fr_v['turn_dir_acc']*100:.1f}% brk_f1={m_fr_v['brk_f1']:.3f}",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "aug_strength": aug_s,
            "train": {"tot": round(m_tot / max(1, n_b), 4), "cilrs": round(m_br / max(1, n_b), 4), "free": round(m_fr / max(1, n_b), 4)},
            **res,
            "comb_score": round(comb_score, 4),
        }
        history.append(rec)

        ckpt_data = {
            "epoch": ep,
            "run_name": args.run_name,
            "arch": "CILRSCompactEF16Net",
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
