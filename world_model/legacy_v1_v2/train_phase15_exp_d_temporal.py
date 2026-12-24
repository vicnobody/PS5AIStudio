#!/usr/bin/env python3
"""
Phase 1.5b — Exp D: 時序一致性強化微調 (Temporal Consistency Fine-Tuning)
1. 老師端先消抖：對 teacher_depth_36x64.f32 在每個連續片段內做「運動加權雙邊時序平滑 (window=±3)」，
   消除逐幀 P5-P95 歸一化造成的背景呼吸閃爍，同時保留移動車輛的銳利邊緣。
2. 學生端相鄰幀對微調：從 phase15_exp_c_depth_best.pt 出發，抽嚴格連續的 (x_t, x_{t+dt})
   (dt ∈ {1, 2, 4}，同片段同切分零洩漏，兼練抗掉幀)，對靜止/低光流像素施加：
     - Latent z_t 平滑損失
     - SemSeg Softmax 機率時序一致性損失
     - Depth 輸出時序平滑損失
     - CLIP 向量時序餘弦一致性損失
   保留完整 5 任務監督，微調 6 輪（約 12 分鐘，完全不增加任何推論參數或 ANE 延遲！）。
"""
import argparse
import json
import math
import os
import random
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models_phase1 import ssim_loss, sobel_edge_loss, clip_distill_loss, sem_seg_loss, obj_det_loss
from models_phase1_5 import UnifiedPhase15Model, scale_invariant_grad_depth_loss
from train_phase1 import set_seed, load_gta6_prompt_bank, CACHE_DIR, CKPT_DIR, RPT_DIR
from train_phase1_5_depth import MultiTeacherDepthDataset, evaluate_phase15

SMOOTH_DEPTH_PATH = os.path.join(CACHE_DIR, "teacher_depth_smooth_36x64.f32")


def build_temporal_smooth_depth_cache(force: bool = False) -> dict:
    """用運動加權雙邊時序濾波消除老師深度逐幀 P5-P95 呼吸閃爍，嚴格僅在連續片段內平滑。"""
    meta = dict(np.load(os.path.join(CACHE_DIR, "meta.npz")))
    n_total = int(meta["n_frames"])
    split_id = meta["split_id"]
    source_id = meta["source_id"]

    if os.path.exists(SMOOTH_DEPTH_PATH) and not force and os.path.getsize(SMOOTH_DEPTH_PATH) == n_total * 36 * 64 * 4:
        print(f"[smooth_depth] Reusing existing {SMOOTH_DEPTH_PATH}", flush=True)
        return {"reused": True}

    t0 = time.time()
    mm_rgb = np.memmap(os.path.join(CACHE_DIR, "frames_144x256_rgb.dat"), dtype=np.uint8, mode="r", shape=(n_total, 144, 256, 3))
    mm_dep = np.memmap(os.path.join(CACHE_DIR, "teacher_depth_36x64.f32"), dtype=np.float32, mode="r", shape=(n_total, 36, 64))

    # Downsample RGB to 36x64 (4x4 strided average) for fast motion weights
    rgb_small = np.empty((n_total, 36, 64, 3), dtype=np.float32)
    chunk = 2000
    for s in range(0, n_total, chunk):
        e = min(n_total, s + chunk)
        arr = np.array(mm_rgb[s:e], dtype=np.float32) / 255.0
        rgb_small[s:e] = arr.reshape(e - s, 36, 4, 64, 4, 3).mean(axis=(2, 4))

    dep_raw = np.array(mm_dep, dtype=np.float32)
    dep_out = dep_raw.copy()

    # Find contiguous segments where split_id and source_id stay constant
    raw_diffs = []
    sm_diffs = []
    seg_starts = [0]
    for i in range(1, n_total):
        if split_id[i] != split_id[i - 1] or source_id[i] != source_id[i - 1]:
            seg_starts.append(i)
    seg_starts.append(n_total)

    radius = 3
    sigma_rgb = 0.055
    sigma_t = 2.2
    for s_idx in range(len(seg_starts) - 1):
        a, b = seg_starts[s_idx], seg_starts[s_idx + 1]
        L = b - a
        if L <= 2:
            continue
        seg_r = rgb_small[a:b]  # (L, 36, 64, 3)
        seg_d = dep_raw[a:b]    # (L, 36, 64)
        acc_num = np.zeros_like(seg_d)
        acc_den = np.zeros_like(seg_d)
        for dt in range(-radius, radius + 1):
            wt = math.exp(-0.5 * (dt / sigma_t) ** 2)
            src_lo = max(0, -dt)
            src_hi = min(L, L - dt)
            dst_lo = max(0, dt)
            dst_hi = min(L, L + dt)
            if dst_hi <= dst_lo:
                continue
            if dt == 0:
                w = np.full((dst_hi - dst_lo, 36, 64), wt, dtype=np.float32)
            else:
                rgb_diff = np.abs(seg_r[dst_lo:dst_hi] - seg_r[src_lo:src_hi]).mean(axis=-1)
                w = wt * np.exp(-rgb_diff / sigma_rgb)
            acc_num[dst_lo:dst_hi] += w * seg_d[src_lo:src_hi]
            acc_den[dst_lo:dst_hi] += w
        seg_sm = np.clip(acc_num / np.maximum(acc_den, 1e-6), 0.0, 1.0)
        dep_out[a:b] = seg_sm

        # Measure flicker on static pixels (rgb_diff < 0.04)
        adj_rgb = np.abs(seg_r[1:] - seg_r[:-1]).mean(axis=-1)
        st = adj_rgb < 0.04
        if st.sum() > 100:
            raw_diffs.append(float(np.abs(seg_d[1:] - seg_d[:-1])[st].mean()))
            sm_diffs.append(float(np.abs(seg_sm[1:] - seg_sm[:-1])[st].mean()))

    mm_out = np.memmap(SMOOTH_DEPTH_PATH, dtype=np.float32, mode="w+", shape=(n_total, 36, 64))
    mm_out[:] = dep_out
    mm_out.flush()
    del mm_out

    r_bef = float(np.mean(raw_diffs))
    r_aft = float(np.mean(sm_diffs))
    info = {
        "elapsed_s": round(time.time() - t0, 2),
        "segments": len(seg_starts) - 1,
        "teacher_static_flicker_before": round(r_bef, 5),
        "teacher_static_flicker_after": round(r_aft, 5),
        "reduction_pct": round((1.0 - r_aft / max(1e-8, r_bef)) * 100.0, 1),
    }
    print(f"[smooth_depth] Built {SMOOTH_DEPTH_PATH} in {info['elapsed_s']}s | teacher static depth flicker: {r_bef:.5f} -> {r_aft:.5f} (-{info['reduction_pct']}%)", flush=True)
    return info


class TemporalPairDataset(Dataset):
    """抽樣嚴格同來源、同切分的連續影格對 (i, i + dt)，dt ∈ {1, 2, 4} 模擬正常與掉幀！"""

    def __init__(self, indices: np.ndarray, split_id: np.ndarray, source_id: np.ndarray, n_total: int, seed: int = 42):
        self.n_total = n_total
        idx_set = set(int(x) for x in indices)
        valid_pairs = []
        for i in indices:
            ii = int(i)
            dts = []
            for dt in (1, 2, 4):
                j = ii + dt
                if j in idx_set and split_id[j] == split_id[ii] and source_id[j] == source_id[ii]:
                    dts.append(dt)
            if dts:
                valid_pairs.append((ii, dts))
        self.valid_pairs = valid_pairs
        self.rng = np.random.default_rng(seed)
        self._init = False

    def _open(self):
        self.mm_img = np.memmap(os.path.join(CACHE_DIR, "frames_144x256_rgb.dat"), dtype=np.uint8, mode="r", shape=(self.n_total, 144, 256, 3))
        self.mm_clip = np.memmap(os.path.join(CACHE_DIR, "teacher_clip_512.f32"), dtype=np.float32, mode="r", shape=(self.n_total, 512))
        self.mm_sem = np.memmap(os.path.join(CACHE_DIR, "teacher_sem_64x64.u8"), dtype=np.uint8, mode="r", shape=(self.n_total, 64, 64))
        self.mm_det = np.load(os.path.join(CACHE_DIR, "teacher_det_grid.npy"), mmap_mode="r")
        self.mm_dep = np.memmap(SMOOTH_DEPTH_PATH, dtype=np.float32, mode="r", shape=(self.n_total, 36, 64))
        self._init = True

    def __len__(self):
        return len(self.valid_pairs)

    def _load_one(self, gi: int, flip: bool, b_scale: float, b_shift: float):
        img = np.array(self.mm_img[gi], copy=True)
        clip = np.array(self.mm_clip[gi], copy=True)
        sem64 = np.array(self.mm_sem[gi], copy=True)
        det = np.array(self.mm_det[gi], dtype=np.float32, copy=True)
        dep = np.array(self.mm_dep[gi], dtype=np.float32, copy=True)
        sem = cv2.resize(sem64, (64, 36), interpolation=cv2.INTER_NEAREST)

        if flip:
            img = np.ascontiguousarray(img[:, ::-1, :])
            sem = np.ascontiguousarray(sem[:, ::-1])
            det = np.ascontiguousarray(det[:, :, ::-1])
            dep = np.ascontiguousarray(dep[:, ::-1])

        x_clean = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        x_in = torch.clamp(x_clean * b_scale + b_shift, 0.0, 1.0)
        return (
            x_in,
            x_clean,
            torch.from_numpy(clip).float(),
            torch.from_numpy(sem).long(),
            torch.from_numpy(det).float(),
            torch.from_numpy(dep).unsqueeze(0).float(),
        )

    def __getitem__(self, idx: int):
        if not self._init:
            self._open()
        i, dts = self.valid_pairs[idx]
        # Prefer dt=1 (55%), dt=2 (30%), dt=4 (15%) when available
        if len(dts) == 3:
            dt = int(self.rng.choice([1, 2, 4], p=[0.55, 0.30, 0.15]))
        else:
            dt = int(self.rng.choice(dts))
        j = i + dt

        # Shared photometric augmentation across the pair (realistic same-stream appearance)
        flip = bool(self.rng.random() < 0.5)
        b_scale = float(self.rng.uniform(0.90, 1.10)) if self.rng.random() < 0.4 else 1.0
        b_shift = float(self.rng.uniform(-0.03, 0.03)) if self.rng.random() < 0.4 else 0.0

        # Add tiny independent sensor/compression noise per frame so encoder learns to suppress JPEG/sensor jitter!
        t1 = list(self._load_one(i, flip, b_scale, b_shift))
        t2 = list(self._load_one(j, flip, b_scale, b_shift))
        if self.rng.random() < 0.35:
            t1[0] = torch.clamp(t1[0] + torch.randn_like(t1[0]) * 0.015, 0.0, 1.0)
            t2[0] = torch.clamp(t2[0] + torch.randn_like(t2[0]) * 0.015, 0.0, 1.0)
        return tuple(t1 + t2)


@torch.no_grad()
def measure_val_flicker(model: UnifiedPhase15Model, val_idx: np.ndarray, split_id: np.ndarray, source_id: np.ndarray, n_total: int, device: torch.device) -> dict:
    """在 Val 集連續影格上量測未經後處理的純模型幀間抖動率！"""
    model.eval()
    mm_img = np.memmap(os.path.join(CACHE_DIR, "frames_144x256_rgb.dat"), dtype=np.uint8, mode="r", shape=(n_total, 144, 256, 3))
    z_drifts, sem_flips, dep_flk = [], [], []
    prev_gi = None
    prev_x = prev_z = prev_sem = prev_dep = None
    for gi in val_idx[:600]:
        gi = int(gi)
        rgb = np.array(mm_img[gi], copy=True)
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        out = model(x, run_decoder=False, run_downstream=True)
        z = out["z"]
        sem = out["sem_logits"].argmax(dim=1)
        dep = out["depth"]
        if prev_gi is not None and gi == prev_gi + 1 and source_id[gi] == source_id[prev_gi]:
            diff_36 = F.avg_pool2d((x - prev_x).abs().mean(dim=1, keepdim=True), 4, 4)
            st_36 = diff_36 < 0.04
            diff_9 = F.avg_pool2d(diff_36, 4, 4)
            st_9 = diff_9 < 0.04
            if st_9.sum() > 8:
                z_drifts.append(float(((z - prev_z).abs().mean(dim=1, keepdim=True))[st_9].mean().item()))
            if st_36.sum() > 50:
                sem_flips.append(float((sem != prev_sem).float().unsqueeze(1)[st_36].mean().item()))
                dep_flk.append(float((dep - prev_dep).abs()[st_36].mean().item()))
        prev_gi, prev_x, prev_z, prev_sem, prev_dep = gi, x, z, sem, dep
    return {
        "static_z_drift": round(float(np.mean(z_drifts)), 4),
        "static_sem_flip": round(float(np.mean(sem_flips)), 4),
        "static_dep_flicker": round(float(np.mean(dep_flk)), 5),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-ckpt", type=str, default=os.path.join(CKPT_DIR, "phase15_exp_c_depth_best.pt"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    smooth_info = build_temporal_smooth_depth_cache(force=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = dict(np.load(os.path.join(CACHE_DIR, "meta.npz")))
    n_total = int(meta["n_frames"])
    split_id, source_id = meta["split_id"], meta["source_id"]

    train_ds = TemporalPairDataset(meta["train_idx"], split_id, source_id, n_total, seed=args.seed)
    val_ds = MultiTeacherDepthDataset(meta["val_idx"], n_total, is_train=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=3, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)

    model = UnifiedPhase15Model().to(device)
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    prompt_bank, _ = load_gta6_prompt_bank(device)
    sem_weights = torch.tensor([0.6, 1.0, 1.0, 2.2, 1.1, 0.9, 1.6, 2.6], device=device)

    flk0 = measure_val_flicker(model, meta["val_idx"], split_id, source_id, n_total, device)
    print(f"[ExpD-Temporal] Loaded {os.path.basename(args.init_ckpt)} | Pairs={len(train_ds)} | Initial Val Flicker: {flk0}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(train_loader)
    warmup = min(80, len(train_loader) // 3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup) if s < warmup else 0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    history = []
    best_score = -1e9
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        m_tot, m_tmp, n_b = 0.0, 0.0, 0
        for batch in train_loader:
            x1, y1_rgb, y1_clip, y1_sem, y1_det, y1_dep, x2, y2_rgb, y2_clip, y2_sem, y2_det, y2_dep = [t.to(device) for t in batch]
            optimizer.zero_grad(set_to_none=True)

            o1 = model(x1, run_decoder=True, run_downstream=True)
            o2 = model(x2, run_decoder=True, run_downstream=True)

            # Standard 5-task supervision averaged across the pair
            def task_loss(o, yr, yc, ys, yd, ydep):
                l_rec = 4.5 * F.l1_loss(o["recon"], yr) + 1.5 * ssim_loss(o["recon"], yr) + 1.5 * sobel_edge_loss(o["recon"], yr)
                l_clip = clip_distill_loss(o["clip"], yc)
                l_sem = sem_seg_loss(o["sem_logits"], ys, sem_weights)
                l_det = obj_det_loss(o["det_hm_logits"], o["det_wh"], yd)
                l_dep = scale_invariant_grad_depth_loss(o["depth"], ydep, lam=0.5)
                return l_rec + 2.4 * l_clip + 1.5 * l_sem + 1.25 * l_det + 2.5 * l_dep

            l_sup = 0.5 * (task_loss(o1, y1_rgb, y1_clip, y1_sem, y1_det, y1_dep) + task_loss(o2, y2_rgb, y2_clip, y2_sem, y2_det, y2_dep))

            # Motion-weighted static stability masks (high weight where RGB barely changed!)
            rgb_diff = (y2_rgb - y1_rgb).abs().mean(dim=1, keepdim=True)  # (B, 1, 144, 256)
            w_36 = torch.exp(-F.avg_pool2d(rgb_diff, 4, 4) / 0.045)       # (B, 1, 36, 64)
            w_9 = torch.exp(-F.avg_pool2d(rgb_diff, 16, 16) / 0.045)      # (B, 1, 9, 16)
            frame_sim = torch.exp(-rgb_diff.mean(dim=(1, 2, 3)) / 0.08)   # (B,)

            l_tz = (w_9 * (o2["z"] - o1["z"]).abs()).mean()
            p1_sem = F.softmax(o1["sem_logits"], dim=1)
            p2_sem = F.softmax(o2["sem_logits"], dim=1)
            l_tsem = (w_36 * (p2_sem - p1_sem).abs().sum(dim=1, keepdim=True)).mean()
            l_tdep = (w_36 * (o2["depth"] - o1["depth"]).abs()).mean()
            l_tclip = (frame_sim * (1.0 - (o1["clip"] * o2["clip"]).sum(dim=-1))).mean()
            l_tdet = (w_9 * (torch.sigmoid(o2["det_hm_logits"]) - torch.sigmoid(o1["det_hm_logits"])).abs()).mean()

            l_temp = 0.9 * l_tz + 1.4 * l_tsem + 3.0 * l_tdep + 0.6 * l_tclip + 1.2 * l_tdet
            loss = l_sup + l_temp

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            m_tot += float(loss.item()); m_tmp += float(l_temp.item()); n_b += 1

        val_m = evaluate_phase15(model, val_loader, device, prompt_bank)
        flk = measure_val_flicker(model, meta["val_idx"], split_id, source_id, n_total, device)
        # Balanced score: 5-task accuracy + temporal stability bonus
        stab_score = max(0.0, 1.0 - flk["static_sem_flip"] * 8.0) * 0.5 + max(0.0, 1.0 - flk["static_dep_flicker"] * 40.0) * 0.5
        score = (
            (val_m["psnr"] / 30.0) * 0.16
            + val_m["clip_cos"] * 0.16
            + val_m["sem_miou"] * 0.17
            + val_m["veh_f1"] * 0.17
            + val_m["depth_corr"] * 0.17
            + stab_score * 0.17
        )
        print(
            f"[ExpD-Temp Ep {ep:02d}/{args.epochs} | {time.time()-t0:.1f}s] loss={m_tot/n_b:.3f} (tmp={m_tmp/n_b:.3f}) | "
            f"PSNR={val_m['psnr']:.2f}dB mIoU={val_m['sem_miou']:.3f} VehF1={val_m['veh_f1']:.3f} Depth r={val_m['depth_corr']:.3f} | "
            f"Flicker: z={flk['static_z_drift']:.4f} semFlip={flk['static_sem_flip']*100:.2f}% depL1={flk['static_dep_flicker']:.5f}",
            flush=True,
        )
        rec = {"epoch": ep, "train_loss": round(m_tot / n_b, 4), "train_temp": round(m_tmp / n_b, 4), "val": val_m, "flicker": flk, "score": round(score, 4)}
        history.append(rec)

        ckpt = {"epoch": ep, "mode": "exp_d_temporal", "model": model.state_dict(), "val": val_m, "flicker": flk, "smooth_info": smooth_info}
        torch.save(ckpt, os.path.join(CKPT_DIR, "phase15_exp_d_temporal_latest.pt"))
        if score > best_score:
            best_score = score
            torch.save(ckpt, os.path.join(CKPT_DIR, "phase15_exp_d_temporal_best.pt"))
            print(f"  ★ New BEST ExpD-Temporal saved! score={best_score:.4f}", flush=True)

        with open(os.path.join(RPT_DIR, "history_phase15_exp_d_temporal.json"), "w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
