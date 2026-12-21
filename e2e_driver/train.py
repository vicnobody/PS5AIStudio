#!/usr/bin/env python3
"""
M4 MPS 高速 Early-Fusion 16ch 抗掉幀端到端駕駛訓練腳本 (v5)：
- 保持 GTA 6 靠右行駛幾何 (flip=False，大幅提升純視覺車道/避車直覺！)
- 單次 ResNet18 forward -> 速度提升 5 倍！每 epoch 24,000 筆僅 ~75-90s！
- 漸進式 Remote Play 掉幀重複 / 網路延遲抖動 / 車尾色偏去過擬合 / 色彩壓縮增強
- 每輪在獨立全量 Val 上評估 Clean / Drop-25% / Drop-40% / Free-Drive 四大場景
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

from model import (
    EarlyFusionRemotePlayNet,
    NUM_HIST_FRAMES,
    NUM_CHUNK_STEPS,
    N_STEER_BINS,
    N_PEDAL_BINS,
)

CACHE_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/cache"
CKPT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)


class GTA6EarlyFusionDataset(Dataset):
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
            # 1. 遙控網路延遲抖動 (-2..-1 幀)
            jitter = int(self.rng.integers(-2, 0)) if (s > 0.0 and self.rng.random() < 0.35 * s) else 0
            h_idx = t + self.hist_offsets + jitter
            # 2. 遙控掉幀重複模擬 (隨機 1..3 幀凍結成前一張，含最後一幀！)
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

        # 3. 訓練期車尾去偏置色偏增強（避免過擬合紅皮卡，泛化到任何顏色的車！）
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

        f_idx = t + self.fut_offsets
        y_steer = self.steer[f_idx].copy()
        y_thr = self.throttle[f_idx].copy()
        y_brk = self.brake[f_idx].copy()
        c = 3 if self.force_free else int(self.cmd[t])

        x = torch.from_numpy(seq).permute(0, 3, 1, 2).float().div_(255.0)
        y = torch.from_numpy(np.stack([y_steer, y_thr, y_brk], axis=-1).astype(np.float32))
        return x, torch.tensor(c, dtype=torch.long), y


def apply_gpu_augmentations(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    if strength <= 0.0:
        return x
    B = x.shape[0]
    device = x.device
    bright = 1.0 + (torch.rand((B, 1, 1, 1, 1), device=device) * 0.34 - 0.17) * strength
    contrast = 1.0 + (torch.rand((B, 1, 1, 1, 1), device=device) * 0.30 - 0.15) * strength
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    x = (x - mean) * contrast + mean * bright
    gain = 1.0 + (torch.rand((B, 1, 3, 1, 1), device=device) * 0.16 - 0.08) * strength
    x = x * gain
    mask = (torch.rand((B, 1, 1, 1, 1), device=device) < (0.30 * strength)).float()
    noise = torch.randn_like(x) * 0.018 * mask
    return (x + noise).clamp(0.0, 1.0)


def make_hl_gauss_targets(y: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
    diff = y.unsqueeze(-1) - centers.view(1, 1, -1)
    return torch.softmax(-0.5 * (diff / sigma) ** 2, dim=-1)


def soft_ce(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    return -(target_probs * F.log_softmax(logits, dim=-1)).sum(dim=-1)


def compute_hlgauss_head_loss(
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

    qs = make_hl_gauss_targets(y_s.clamp(-1.0, 1.0), steer_centers, sigma=0.085)
    qt = make_hl_gauss_targets(y_t.clamp(0.0, 1.0), pedal_centers, sigma=0.075)
    qb = make_hl_gauss_targets(y_b.clamp(0.0, 1.0), pedal_centers, sigma=0.075)

    w_s = (1.0 + 0.70 * (y_s.abs() > 0.25).float()) * step_weights
    ce_s = (soft_ce(ls, qs) * w_s).mean()
    mse_s = (((p_s - y_s) ** 2) * w_s).mean()

    w_t = (1.0 + 0.35 * (y_t < 0.20).float()) * step_weights
    ce_t = (soft_ce(lt, qt) * w_t).mean()
    mse_t = (((p_t - y_t) ** 2) * step_weights).mean()

    w_b = (1.0 + 2.20 * (y_b > 0.15).float()) * step_weights
    ce_b = (soft_ce(lb, qb) * w_b).mean()
    mse_b = (((p_b - y_b) ** 2) * w_b).mean()

    y_brk_evt = (y_b[:, :3].max(dim=1).values > 0.15).float()
    bce_brk = F.binary_cross_entropy_with_logits(
        pred_brk_logit,
        y_brk_evt,
        pos_weight=torch.tensor(2.8, device=pred_chunk.device),
    )

    acc = pred_chunk[:, 2:] - 2.0 * pred_chunk[:, 1:-1] + pred_chunk[:, :-2]
    smooth = (acc ** 2).mean()

    total = (
        1.4 * ce_s + 0.65 * ce_t + 1.1 * ce_b
        + 3.2 * mse_s + 1.0 * mse_t + 2.4 * mse_b
        + 0.35 * bce_brk + 0.05 * smooth
    )
    return total, float(mse_s.item()), float(mse_t.item()), float(mse_b.item())


@torch.no_grad()
def evaluate_scenarios(
    model: EarlyFusionRemotePlayNet,
    mm_path: str,
    labels: dict,
    eval_indices: np.ndarray,
    device: torch.device,
    scenarios: list,
    batch_size: int = 64,
):
    """對早融網路直接跑多場景全量評估（因單次 forward 極快，每場景僅 ~4 秒！）。"""
    model.eval()
    results = {}
    for sc_name, drop_prob, lat_shift, force_free in scenarios:
        ds = GTA6EarlyFusionDataset(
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
    parser.add_argument("--samples-per-epoch", type=int, default=24000)
    parser.add_argument("--lr-backbone", type=float, default=2.5e-4)
    parser.add_argument("--lr-head", type=float, default=5.5e-4)
    parser.add_argument("--val-stride", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--run-name", type=str, default="v5_ef16_8f")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[train-v5] Device: {device} | run: {args.run_name} | epochs: {args.epochs}", flush=True)

    labels = dict(np.load(os.path.join(CACHE_DIR, "labels_and_splits.npz")))
    mm_path = os.path.join(CACHE_DIR, "frames_144x256_rgb.dat")

    train_idx = labels["train_idx"]
    val_idx = labels["val_idx"][:: args.val_stride]

    st_tr = labels["steer"][train_idx]
    br_tr = labels["brake"][train_idx]
    sample_w = np.ones(len(train_idx), dtype=np.float64)
    sample_w[np.abs(st_tr) > 0.22] = 1.45
    sample_w[np.abs(st_tr) > 0.55] = 1.80
    sample_w[br_tr > 0.15] = 2.10

    model = EarlyFusionRemotePlayNet(pretrained=True).to(device)
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[train-v5] Resumed from {args.resume}", flush=True)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    batches_per_ep = min(args.samples_per_epoch, len(train_idx)) // args.batch_size
    print(f"[train-v5] Params: {n_params:.2f}M | batches/ep: {batches_per_ep} (bs={args.batch_size}) | val: {len(val_idx)}", flush=True)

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
        weight_decay=1.5e-2,
    )
    total_steps = args.epochs * batches_per_ep
    warmup_steps = min(200, batches_per_ep // 2)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    step_weights = torch.tensor([1.6, 1.35, 1.15, 1.0, 0.9, 0.8, 0.7, 0.6], device=device).view(1, NUM_CHUNK_STEPS)
    steer_centers = torch.linspace(-1.0, 1.0, N_STEER_BINS, device=device)
    pedal_centers = torch.linspace(0.0, 1.0, N_PEDAL_BINS, device=device)

    val_scenarios = [
        ("val_clean", 0.0, 0, False),
        ("val_drop25", 0.25, -1, False),
        ("val_drop40", 0.40, -2, False),
        ("val_free", 0.0, 0, True),
    ]

    best_score = -1e9
    history = []

    for ep in range(1, args.epochs + 1):
        # 漸進增強：Ep 1=0.25 快速建立右駕肌肉記憶, Ep 2=0.65, Ep 3+=1.0 全面抗遙控掉幀！
        aug_s = 0.25 if ep == 1 else (0.65 if ep == 2 else 1.0)
        train_ds = GTA6EarlyFusionDataset(mm_path, labels, train_idx, is_train=True, aug_strength=aug_s, seed=2026 + ep * 41)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_w),
            num_samples=min(args.samples_per_epoch, len(train_idx)),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            drop_last=True,
        )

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
            loss_g, _, _, _ = compute_hlgauss_head_loss(gp, gb, gl, y, step_weights, steer_centers, pedal_centers)
            loss_f, _, _, _ = compute_hlgauss_head_loss(fp, fb, fl, y, step_weights, steer_centers, pedal_centers)
            loss = loss_g + 1.20 * loss_f

            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()

            m_tot += float(loss.item())
            m_g += float(loss_g.item())
            m_f += float(loss_f.item())
            n_b += 1

            if (b_idx + 1) % 125 == 0 or (b_idx + 1) == len(train_loader):
                print(
                    f"  Ep {ep:02d} (aug={aug_s:.2f}) [{b_idx+1:4d}/{len(train_loader)}] "
                    f"tot={m_tot/n_b:.3f} (guided={m_g/n_b:.3f} vis={m_f/n_b:.3f}) "
                    f"lr={scheduler.get_last_lr()[1]:.2e} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        t_val = time.time()
        res = evaluate_scenarios(model, mm_path, labels, val_idx, device, val_scenarios, batch_size=64)
        m_c, m_d25, m_d40, m_fr = res["val_clean"], res["val_drop25"], res["val_drop40"], res["val_free"]
        comb_score = 0.35 * m_c["score"] + 0.25 * m_d25["score"] + 0.15 * m_d40["score"] + 0.25 * m_fr["score"]

        print(
            f"[Ep {ep:02d} DONE in {time.time()-t0:.1f}s (4-scn val: {time.time()-t_val:.1f}s)] comb={comb_score:.4f}\n"
            f"  CLEAN : steer_mae={m_c['steer_mae']:.4f} corr={m_c['steer_corr']:.3f} std={m_c['pred_std']:.3f} "
            f"turn_acc={m_c['turn_dir_acc']*100:.1f}% thr_corr={m_c['thr_corr']:.3f} brk_f1={m_c['brk_f1']:.3f} (P={m_c['brk_prec']:.2f} R={m_c['brk_rec']:.2f})\n"
            f"  DROP25: steer_mae={m_d25['steer_mae']:.4f} corr={m_d25['steer_corr']:.3f} turn_acc={m_d25['turn_dir_acc']*100:.1f}% brk_f1={m_d25['brk_f1']:.3f}\n"
            f"  DROP40: steer_mae={m_d40['steer_mae']:.4f} corr={m_d40['steer_corr']:.3f} turn_acc={m_d40['turn_dir_acc']*100:.1f}% brk_f1={m_d40['brk_f1']:.3f}\n"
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
