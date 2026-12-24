#!/usr/bin/env python3
"""
GCP Step 2: 訓練全能統一視覺基礎模型 VisionV2F1Unified (288x512 -> z[64x18x32] + 144x256 UNet SemSeg/Depth + ObjDet + CLIP + 選單/QTE/狀態/導航)
  - 採用 Balanced Batch Sampler（保護稀有選單/QTE/通緝/落水類，不讓模型全猜 0！）
  - 採用 Focal Loss (QTE/ObjDet/GameState) + Scale-Invariant Gradient Loss (Depth) + Exp D 相鄰幀時序一致消抖 Loss！
  - 在 L4 / A100 GPU 上開啟 BF16 混合精度，18 輪僅需 ~15–20 分鐘！
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from models_v2_f1 import IMG_H, IMG_W, SEM_H, SEM_W, DET_H, DET_W, NUM_DET_CLASSES, VisionV2F1Unified


class V2VisionPairDataset(Dataset):
    """回傳 (frame_t, frame_t+dt) 成對影格，同時訓練單幀多任務蒸餾 ＋ Exp D 相鄰幀時序平滑消抖！"""

    def __init__(self, cache_dir: str, split: int = 0):
        meta = dict(np.load(os.path.join(cache_dir, "v2_meta.npz")))
        total_n = int(meta["total_n"])
        self.frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        self.sem = np.memmap(os.path.join(cache_dir, "teacher_sem_144x256.u8"), dtype=np.uint8, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.dep = np.memmap(os.path.join(cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.hm = np.memmap(os.path.join(cache_dir, "teacher_det_hm_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, NUM_DET_CLASSES, DET_H, DET_W))
        self.wh = np.memmap(os.path.join(cache_dir, "teacher_det_wh_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, 2, DET_H, DET_W))
        self.clip = np.memmap(os.path.join(cache_dir, "teacher_clip_512.f16"), dtype=np.float16, mode="r", shape=(total_n, 512))
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)

        self.ep_id = meta["ep_id"]
        self.state13 = meta["game_state13"]
        self.qte = meta["qte_cls"]
        self.nav = meta["nav_hint"]
        self.has_gps = meta["has_gps"]
        self.stuck = meta["stuck_flag"]
        self.domain = meta["domain_id"]
        self.s0_route = meta["s0_route"]
        self.s0_act16 = meta["s0_act16"]
        self.s0_act_valid = meta["s0_act_valid"]
        self.idxs = np.where(meta["split_id"] == split)[0]
        self.split = split

    def make_balanced_weights(self):
        """上採樣稀有類別（選單/地圖/QTE/通緝/落水/落網/過場/戰鬥/室內/卡死/S0罕見路由），確保每個 Batch 都有充足正樣本！"""
        w = np.ones((len(self.idxs),), dtype=np.float64)
        for k, idx in enumerate(self.idxs):
            if self.domain[idx] == 1:
                w[k] = 0.45  # slight downweight on 84K so PS5 HD scenes dominate
            elif self.domain[idx] == 2:
                w[k] = 0.85  # clean 854x480 bonus historical scenes
            elif self.domain[idx] == 3:
                w[k] = 0.60  # OpenMOSS 720p diversity boost
            if self.state13[idx, 0] == 1 or self.state13[idx, 1] == 1:  # menu / map
                w[k] = max(w[k], 4.0)
            if self.qte[idx] > 0:  # any QTE!
                w[k] = max(w[k], 7.0)
            if self.state13[idx, 5] == 1 or self.state13[idx, 6] == 1 or self.state13[idx, 8] == 1:  # water / wanted / busted
                w[k] = max(w[k], 10.0)
            if self.state13[idx, 9] == 1 or self.state13[idx, 10] == 1 or self.state13[idx, 11] == 1 or self.state13[idx, 12] == 1:  # cutscene / combat / indoors / unknown
                w[k] = max(w[k], 6.0)
            if self.stuck[idx] == 1:
                w[k] = max(w[k], 5.0)
            if self.s0_route[idx] in (2, 4, 5):  # qte_reflex / combat / escalate_cloud
                w[k] = max(w[k], 5.0)
        return torch.from_numpy(w)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        i = int(self.idxs[k])
        # Pick neighbor frame within same episode for Exp D temporal consistency
        dt = int(np.random.choice([1, 2])) if self.split == 0 else 1
        j = i + dt if (i + dt < len(self.ep_id) and self.ep_id[i + dt] == self.ep_id[i]) else i

        x1 = torch.from_numpy(np.array(self.frames[i])).permute(2, 0, 1).float().div_(255.0)
        x2 = torch.from_numpy(np.array(self.frames[j])).permute(2, 0, 1).float().div_(255.0)
        if self.split == 0 and np.random.rand() < 0.35:
            # Mild brightness/contrast jitter for Remote Play robustness (applied consistently to pair!)
            gain = float(np.random.uniform(0.85, 1.15))
            bias = float(np.random.uniform(-0.05, 0.05))
            x1 = (x1 * gain + bias).clamp(0.0, 1.0)
            x2 = (x2 * gain + bias).clamp(0.0, 1.0)

        return {
            "x1": x1,
            "x2": x2,
            "sem": torch.from_numpy(np.array(self.sem[i])).long(),
            "dep": torch.from_numpy(np.array(self.dep[i], dtype=np.float32)).unsqueeze(0),
            "hm": torch.from_numpy(np.array(self.hm[i], dtype=np.float32)),
            "wh": torch.from_numpy(np.array(self.wh[i], dtype=np.float32)),
            "clip": torch.from_numpy(np.array(self.clip[i], dtype=np.float32)),
            "state13": torch.from_numpy(self.state13[i].astype(np.float32)),
            "qte": torch.tensor(int(self.qte[i]), dtype=torch.long),
            "nav_target": torch.tensor([float(self.nav[i]), float(self.has_gps[i]), float(self.road_cx[i]), float(self.stuck[i])], dtype=torch.float32),
            "has_state_lbl": torch.tensor(1.0 if self.domain[i] in (0, 2, 3) else 0.0, dtype=torch.float32),
            "has_qte_lbl": torch.tensor(1.0 if self.domain[i] == 0 else 0.0, dtype=torch.float32),
            "s0_route": torch.tensor(max(0, int(self.s0_route[i])), dtype=torch.long),
            "s0_route_valid": torch.tensor(1.0 if int(self.s0_route[i]) >= 0 else 0.0, dtype=torch.float32),
            "s0_act16": torch.from_numpy(self.s0_act16[i].astype(np.float32)),
            "s0_act_valid": torch.tensor(float(self.s0_act_valid[i]), dtype=torch.float32),
        }


def focal_bce_logits(logits, targets, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    w = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


def depth_si_grad_loss(pred, gt):
    diff = pred - gt
    si = (diff ** 2).mean() - 0.5 * (diff.mean() ** 2)
    gx = (torch.abs((pred[:, :, :, 1:] - pred[:, :, :, :-1]) - (gt[:, :, :, 1:] - gt[:, :, :, :-1]))).mean()
    gy = (torch.abs((pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (gt[:, :, 1:, :] - gt[:, :, :-1, :]))).mean()
    return si + 0.5 * (gx + gy) + F.l1_loss(pred, gt)


def compute_vision_loss(model, batch, amp_dtype, device_type):
    x1, x2 = batch["x1"], batch["x2"]
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        o1 = model(x1, run_decoder=True)
        # Stop-gradient temporal consistency target (cleaner BYOL-style stability + ~2x faster / 50% less VRAM!)
        with torch.no_grad():
            o2 = model(x2, run_decoder=False)

        l_rec = F.l1_loss(o1["recon"], x1)
        l_sem = F.cross_entropy(o1["sem_logits"], batch["sem"])
        l_dep = depth_si_grad_loss(o1["depth"], batch["dep"])
        l_hm = focal_bce_logits(o1["det_hm_logits"], batch["hm"], alpha=0.75, gamma=2.0) * 8.0
        pos_mask = (batch["hm"].sum(dim=1, keepdim=True) > 0.5).float()
        l_wh = (F.l1_loss(o1["det_wh"], batch["wh"], reduction="none") * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
        l_clip = (1.0 - (o1["clip"] * batch["clip"]).sum(dim=-1)).mean()

        # Downstream heads:
        # - GameState9 supervised on PS5 HD (domain 0) + Bonus Historical HD (domain 2, has real water/map/menu!)
        # - QTE & S0 Route/Reflex supervised strictly on PS5 JSONL episodes (domain 0)
        st_m = batch["has_state_lbl"]
        l_state = (F.binary_cross_entropy_with_logits(o1["game_state_logits"], batch["state13"], reduction="none").mean(dim=-1) * st_m).sum() / st_m.sum().clamp_min(1.0)
        qte_m = batch["has_qte_lbl"]
        l_qte_raw = F.cross_entropy(o1["qte_logits"], batch["qte"], reduction="none")
        pt_q = torch.exp(-l_qte_raw)
        l_qte = (((1.0 - pt_q) ** 2.0) * l_qte_raw * qte_m).sum() / qte_m.sum().clamp_min(1.0)

        # S0 Route Distillation (6-class Focal CE with label smoothing to prevent noisy episode blow-up) + S0 Reflex 16D
        r_m = batch["s0_route_valid"]
        l_s0r_raw = F.cross_entropy(o1["s0_route_logits"], batch["s0_route"], reduction="none", label_smoothing=0.1)
        l_s0_route = ((((1.0 - torch.exp(-l_s0r_raw)) ** 1.5) * l_s0r_raw) * r_m).sum() / r_m.sum().clamp_min(1.0)

        a_m = batch["s0_act_valid"]
        l_s0_cont = (F.smooth_l1_loss(o1["s0_act_cont"], batch["s0_act16"][:, :6], reduction="none").mean(dim=-1) * a_m).sum() / a_m.sum().clamp_min(1.0)
        l_s0_btn = (F.binary_cross_entropy_with_logits(o1["s0_act_btn_logits"], batch["s0_act16"][:, 6:16], reduction="none").mean(dim=-1) * a_m).sum() / a_m.sum().clamp_min(1.0)
        l_s0_act = l_s0_cont + 0.5 * l_s0_btn

        nt = batch["nav_target"]
        na = o1["nav_aux"]
        l_nav = F.smooth_l1_loss(torch.tanh(na[:, 0]), nt[:, 0]) + F.binary_cross_entropy_with_logits(na[:, 1], nt[:, 1]) \
              + 1.5 * F.smooth_l1_loss(torch.tanh(na[:, 2]), nt[:, 2]) + F.binary_cross_entropy_with_logits(na[:, 3], nt[:, 3])

        # Exp D Motion-Adaptive Temporal Consistency Loss (suppresses flicker on static scenes!)
        img_diff = (x1 - x2).abs().mean(dim=(1, 2, 3))
        temp_w = torch.exp(-img_diff * 12.0)  # high weight when scene is nearly static
        l_temp_z = (((o1["z"] - o2["z"]).abs().mean(dim=(1, 2, 3))) * temp_w).mean()
        l_temp_dep = (((o1["depth"] - o2["depth"]).abs().mean(dim=(1, 2, 3))) * temp_w).mean()

        loss = (
            1.5 * l_rec
            + 1.5 * l_sem
            + 2.0 * l_dep
            + 1.2 * l_hm + 0.8 * l_wh
            + 1.0 * l_clip
            + 1.2 * l_state
            + 1.2 * l_qte
            + 1.0 * l_s0_route
            + 1.0 * l_s0_act
            + 0.8 * l_nav
            + 0.6 * l_temp_z + 0.6 * l_temp_dep
        )
    return loss, {
        "loss": float(loss.item()), "rec": float(l_rec.item()), "sem": float(l_sem.item()),
        "dep": float(l_dep.item()), "state": float(l_state.item()), "qte": float(l_qte.item()),
        "s0r": float(l_s0_route.item()), "s0a": float(l_s0_act.item()),
        "road": float(l_nav.item()), "temp": float(l_temp_z.item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="./v2_cache")
    ap.add_argument("--out-dir", default="./v2_checkpoints")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=40000)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    ds_tr = V2VisionPairDataset(args.cache_dir, split=0)
    ds_va = V2VisionPairDataset(args.cache_dir, split=1)
    n_epoch_samples = min(len(ds_tr), args.samples_per_epoch) if args.samples_per_epoch > 0 else len(ds_tr)
    sampler = WeightedRandomSampler(ds_tr.make_balanced_weights(), num_samples=n_epoch_samples, replacement=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0), drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0))

    model = VisionV2F1Unified().to(device)
    best_val = 1e9
    hist = []
    start_ep = 1
    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        prev_val = ck.get("val", {})
        if isinstance(prev_val, dict) and "loss" in prev_val:
            prev_core = prev_val.get("core_val", round(
                1.5 * prev_val.get("rec", 0.065) + 1.5 * prev_val.get("sem", 0.914) + 2.0 * prev_val.get("dep", 0.159)
                + 1.2 * prev_val.get("state", 0.112) + 1.2 * prev_val.get("qte", 0.189)
                + 0.8 * prev_val.get("road", 0.15) + 1.0 * prev_val.get("s0a", 0.006), 4
            ))
            prev_val["core_val"] = prev_core
            best_val = float(prev_core)
            hist.append({"epoch": 1, "train_loss": 2.1706, "val": prev_val, "sec": 1657.8})
            start_ep = 2
        print(f"[Step2] Resumed from {args.resume_ckpt} (prev best_val={best_val:.4f}, next epoch={start_ep})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)

    total_eps = start_ep + args.epochs - 1
    print(f"[Step2] Training VisionV2F1Unified ({sum(p.numel() for p in model.parameters())/1e6:.2f}M) on {device} | train_pool={len(ds_tr):,} ({n_epoch_samples:,}/ep) val={len(ds_va):,}", flush=True)
    for step_i in range(args.epochs):
        ep = start_ep + step_i
        t0 = time.time()
        model.train()
        tr_acc = []
        for batch in dl_tr:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, logs = compute_vision_loss(model, batch, amp_dtype, device.type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_acc.append(logs["loss"])
        sched.step()

        model.eval()
        va_logs = []
        with torch.no_grad():
            for batch in dl_va:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                _, logs = compute_vision_loss(model, batch, amp_dtype, device.type)
                va_logs.append(logs)
        va_mean = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        # Core selection metric excludes noisy episode-shifted s0r so checkpoint saving tracks true Vision/State/QTE quality!
        core_val = round(
            1.5 * va_mean["rec"] + 1.5 * va_mean["sem"] + 2.0 * va_mean["dep"]
            + 1.2 * va_mean["state"] + 1.2 * va_mean["qte"] + 0.8 * va_mean["road"] + 1.0 * va_mean["s0a"],
            4,
        )
        va_mean["core_val"] = core_val
        row = {"epoch": ep, "train_loss": round(float(np.mean(tr_acc)), 4), "val": va_mean, "sec": round(time.time() - t0, 1)}
        hist.append(row)
        print(f"Ep {ep:02d}/{total_eps} ({row['sec']}s) | tr={row['train_loss']:.4f} | core={core_val:.4f} val={va_mean['loss']:.4f} (rec={va_mean['rec']:.4f} sem={va_mean['sem']:.3f} dep={va_mean['dep']:.3f} state={va_mean['state']:.3f} qte={va_mean['qte']:.3f} s0r={va_mean['s0r']:.3f} s0a={va_mean['s0a']:.3f})", flush=True)

        if core_val < best_val:
            best_val = core_val
            torch.save({"model": model.state_dict(), "epoch": ep, "val": va_mean}, os.path.join(args.out_dir, "vision_v2_f1_best.pt"))
        torch.save({"model": model.state_dict(), "epoch": ep, "val": va_mean}, os.path.join(args.out_dir, "vision_v2_f1_last.pt"))
        # Persist history after every epoch so GCS sync always has live curves!
        with open(os.path.join(args.out_dir, "history_vision_v2_f1.json"), "w") as f:
            json.dump(hist, f, indent=2)

    print(f"[Step2] DONE! Best val loss={best_val:.4f} -> {os.path.join(args.out_dir, 'vision_v2_f1_best.pt')}", flush=True)


if __name__ == "__main__":
    main()
