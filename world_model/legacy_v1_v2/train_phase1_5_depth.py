#!/usr/bin/env python3
"""
Phase 1.5 (Exp C: +Depth) 微調與三方消融評測腳本 (train_phase1_5_depth.py)：
1. 從 Phase 1 Unified 最佳權重 (phase1_unified_best.pt) 掛載 DepthHead，
   以 Scale-Invariant + Multi-Scale Gradient Loss 搭配全部原始多老師損失微調 10 輪 (Exp C: +Depth)！
2. 同時對 Exp A (Baseline Pure Pixel AE) 凍結 Encoder 訓練同樣的 DepthHead (6 輪) 作為嚴格對照組，
   驗證純像素 AE vs Unified vs Unified+Depth 的 3D 空間幾何表徵差距！
"""
import argparse
import json
import math
import os
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models_phase1 import (
    SEM_CLASSES,
    NUM_SEM_CLASSES,
    ssim_loss,
    sobel_edge_loss,
    clip_distill_loss,
    sem_seg_loss,
    obj_det_loss,
)
from models_phase1_5 import UnifiedPhase15Model, scale_invariant_grad_depth_loss
from train_phase1 import (
    set_seed,
    decode_det_boxes,
    box_iou,
    load_gta6_prompt_bank,
    SEM_PALETTE_BGR,
    CACHE_DIR,
    CKPT_DIR,
    RPT_DIR,
)


class MultiTeacherDepthDataset(Dataset):
    def __init__(self, indices: np.ndarray, n_total: int, is_train: bool = True, seed: int = 42):
        self.indices = indices
        self.n_total = n_total
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self.mm_img_path = os.path.join(CACHE_DIR, "frames_144x256_rgb.dat")
        self.mm_clip_path = os.path.join(CACHE_DIR, "teacher_clip_512.f32")
        self.mm_sem_path = os.path.join(CACHE_DIR, "teacher_sem_64x64.u8")
        self.mm_depth_path = os.path.join(CACHE_DIR, "teacher_depth_36x64.f32")
        self.det_grid = np.load(os.path.join(CACHE_DIR, "teacher_det_grid.npy"), mmap_mode="r")
        self._img = None
        self._clip = None
        self._sem = None
        self._depth = None

    def _lazy_open(self):
        if self._img is None:
            self._img = np.memmap(self.mm_img_path, dtype=np.uint8, mode="r", shape=(self.n_total, 144, 256, 3))
            self._clip = np.memmap(self.mm_clip_path, dtype=np.float32, mode="r", shape=(self.n_total, 512))
            self._sem = np.memmap(self.mm_sem_path, dtype=np.uint8, mode="r", shape=(self.n_total, 64, 64))
            self._depth = np.memmap(self.mm_depth_path, dtype=np.float32, mode="r", shape=(self.n_total, 36, 64))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        self._lazy_open()
        idx = int(self.indices[i])
        img = np.array(self._img[idx], copy=True)
        clip_t = np.array(self._clip[idx], copy=True)
        sem64 = np.array(self._sem[idx], copy=True)
        sem36 = cv2.resize(sem64, (64, 36), interpolation=cv2.INTER_NEAREST)
        depth36 = np.array(self._depth[idx], copy=True)  # (36, 64) float32 in [0, 1]
        det = np.array(self.det_grid[idx], dtype=np.float32)

        x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        y_rgb = x.clone()
        if self.is_train and self.rng.random() < 0.55:
            b = float(self.rng.uniform(0.90, 1.10))
            c = float(self.rng.uniform(0.90, 1.10))
            m = x.mean()
            x = ((x - m) * c + m * b).clamp(0.0, 1.0)
            if self.rng.random() < 0.35:
                x = (x + torch.randn_like(x) * 0.012).clamp(0.0, 1.0)

        return (
            x,
            y_rgb,
            torch.from_numpy(clip_t),
            torch.from_numpy(sem36.astype(np.int64)),
            torch.from_numpy(det),
            torch.from_numpy(depth36).unsqueeze(0),  # (1, 36, 64)
        )


@torch.no_grad()
def evaluate_phase15(model: UnifiedPhase15Model, loader: DataLoader, device: torch.device, prompt_bank=None):
    model.eval()
    mse_sum, l1_sum, ssim_sum, n_imgs = 0.0, 0.0, 0.0, 0
    clip_cos_sum, clip_top1_agree, clip_top3_agree = 0.0, 0, 0
    conf_mat = np.zeros((NUM_SEM_CLASSES, NUM_SEM_CLASSES), dtype=np.int64)
    det_tp, det_fp, det_fn = 0, 0, 0
    veh_tp, veh_fp, veh_fn = 0, 0, 0

    depth_l1_sum, depth_sq_sum, depth_corr_sum, depth_tol10_sum = 0.0, 0.0, 0.0, 0.0

    for x, y_rgb, y_clip, y_sem, y_det, y_dep in loader:
        x, y_rgb = x.to(device), y_rgb.to(device)
        y_clip, y_sem, y_det, y_dep = y_clip.to(device), y_sem.to(device), y_det.to(device), y_dep.to(device)

        out = model(x, run_decoder=True, run_downstream=True)
        B = x.shape[0]
        n_imgs += B

        rec = out["recon"]
        mse_sum += float(((rec - y_rgb) ** 2).mean(dim=(1, 2, 3)).sum().item())
        l1_sum += float((rec - y_rgb).abs().mean(dim=(1, 2, 3)).sum().item())
        ssim_sum += float((1.0 - ssim_loss(rec, y_rgb)).item()) * B

        p_clip = out["clip"]
        clip_cos_sum += float((p_clip * y_clip).sum(dim=-1).sum().item())
        if prompt_bank is not None:
            s_t = y_clip @ prompt_bank.t()
            s_p = p_clip @ prompt_bank.t()
            t1 = s_t.argmax(dim=-1)
            p1 = s_p.argmax(dim=-1)
            clip_top1_agree += int((t1 == p1).sum().item())
            p3 = s_p.topk(3, dim=-1).indices
            clip_top3_agree += int((p3 == t1.unsqueeze(-1)).any(dim=-1).sum().item())

        p_sem = out["sem_logits"].argmax(dim=1).cpu().numpy().reshape(-1)
        t_sem = y_sem.cpu().numpy().reshape(-1)
        conf_mat += np.bincount(t_sem * NUM_SEM_CLASSES + p_sem, minlength=NUM_SEM_CLASSES * NUM_SEM_CLASSES).reshape(NUM_SEM_CLASSES, NUM_SEM_CLASSES)

        p_hm = torch.sigmoid(out["det_hm_logits"]).cpu().numpy()
        p_wh = out["det_wh"].cpu().numpy()
        t_det_np = y_det.cpu().numpy()
        for bi in range(B):
            p_boxes = decode_det_boxes(p_hm[bi], p_wh[bi], conf_th=0.35)
            t_boxes = decode_det_boxes(t_det_np[bi, :3], t_det_np[bi, 3:5], conf_th=0.35)
            matched = set()
            for pb in p_boxes:
                best_j, best_iou = -1, 0.0
                for j, tb in enumerate(t_boxes):
                    if j in matched or pb[0] != tb[0]:
                        continue
                    iou = box_iou(pb[1:5], tb[1:5])
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= 0.35:
                    matched.add(best_j)
                    det_tp += 1
                    if pb[0] == 0: veh_tp += 1
                else:
                    det_fp += 1
                    if pb[0] == 0: veh_fp += 1
            for j, tb in enumerate(t_boxes):
                if j not in matched:
                    det_fn += 1
                    if tb[0] == 0: veh_fn += 1

        # 深度評測指標 (AbsErr, RMSE, Per-Image Pearson r, |err|<0.10 準確率)
        p_dep = out["depth"]
        diff = p_dep - y_dep
        depth_l1_sum += float(diff.abs().mean(dim=(1, 2, 3)).sum().item())
        depth_sq_sum += float((diff * diff).mean(dim=(1, 2, 3)).sum().item())
        depth_tol10_sum += float((diff.abs() < 0.10).float().mean(dim=(1, 2, 3)).sum().item())
        pf = p_dep.flatten(1)
        tf = y_dep.flatten(1)
        pf_c = pf - pf.mean(dim=1, keepdim=True)
        tf_c = tf - tf.mean(dim=1, keepdim=True)
        corr_b = (pf_c * tf_c).sum(dim=1) / (pf_c.norm(dim=1) * tf_c.norm(dim=1) + 1e-6)
        depth_corr_sum += float(corr_b.sum().item())

    psnr = 10.0 * math.log10(1.0 / max(1e-8, mse_sum / max(1, n_imgs)))
    ious, valid_ious = {}, []
    for c_i, cname in enumerate(SEM_CLASSES):
        tp = conf_mat[c_i, c_i]
        fp = conf_mat[:, c_i].sum() - tp
        fn = conf_mat[c_i, :].sum() - tp
        denom = tp + fp + fn
        iou = float(tp / denom) if denom > 0 else 0.0
        ious[cname] = round(iou, 4)
        if denom > 50: valid_ious.append(iou)

    det_p = det_tp / max(1, det_tp + det_fp); det_r = det_tp / max(1, det_tp + det_fn)
    veh_p = veh_tp / max(1, veh_tp + veh_fp); veh_r = veh_tp / max(1, veh_tp + veh_fn)

    return {
        "psnr": round(psnr, 2),
        "ssim": round(ssim_sum / max(1, n_imgs), 4),
        "l1": round(l1_sum / max(1, n_imgs), 4),
        "clip_cos": round(clip_cos_sum / max(1, n_imgs), 4),
        "clip_zs_top1": round(clip_top1_agree / max(1, n_imgs), 4),
        "clip_zs_top3": round(clip_top3_agree / max(1, n_imgs), 4),
        "sem_miou": round(float(np.mean(valid_ious)) if valid_ious else 0.0, 4),
        "sem_per_class": ious,
        "det_f1": round(2 * det_p * det_r / max(1e-6, det_p + det_r), 4),
        "veh_f1": round(2 * veh_p * veh_r / max(1e-6, veh_p + veh_r), 4),
        "veh_prec": round(veh_p, 4),
        "veh_rec": round(veh_r, 4),
        "depth_l1": round(depth_l1_sum / max(1, n_imgs), 4),
        "depth_rmse": round(math.sqrt(depth_sq_sum / max(1, n_imgs)), 4),
        "depth_corr": round(depth_corr_sum / max(1, n_imgs), 4),
        "depth_acc10": round(depth_tol10_sum / max(1, n_imgs), 4),
    }


@torch.no_grad()
def save_visual_5col(model: UnifiedPhase15Model, ds: MultiTeacherDepthDataset, device: torch.device, out_path: str, title: str):
    """儲存 4 場景 × 5 欄檢視圖：[原圖 | AE 還原 | 8類語意 | 物件偵測 | 3D 深度預測 vs 老師]。"""
    model.eval()
    picks = [int(len(ds) * p) for p in [0.15, 0.45, 0.78, 0.92]]
    BOX_COLS = {0: (40, 210, 255), 1: (220, 60, 240), 2: (60, 235, 110)}
    BOX_NAMES = {0: "VEH", 1: "PED", 2: "PROP"}
    rows = []
    for idx_i in picks:
        x, y_rgb, _, _, _, y_dep = ds[idx_i]
        out = model(x.unsqueeze(0).to(device), run_decoder=True, run_downstream=True)
        orig = (y_rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
        rec = (out["recon"].squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[:, :, ::-1]
        sem_p = out["sem_logits"].squeeze(0).argmax(dim=0).cpu().numpy()
        sem_vis = cv2.addWeighted(orig, 0.35, cv2.resize(SEM_PALETTE_BGR[sem_p], (256, 144), interpolation=cv2.INTER_NEAREST), 0.65, 0)

        det_vis = orig.copy()
        p_hm = torch.sigmoid(out["det_hm_logits"].squeeze(0)).cpu().numpy()
        p_wh = out["det_wh"].squeeze(0).cpu().numpy()
        for cls_c, x1, y1, x2, y2, sc in decode_det_boxes(p_hm, p_wh, conf_th=0.35):
            pt1, pt2 = (int(x1 * 256), int(y1 * 144)), (int(x2 * 256), int(y2 * 144))
            cv2.rectangle(det_vis, pt1, pt2, BOX_COLS[cls_c], 2)
            cv2.putText(det_vis, f"{BOX_NAMES[cls_c]} {sc:.2f}", (pt1[0], max(12, pt1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, BOX_COLS[cls_c], 1, cv2.LINE_AA)

        # 第 5 欄：左半=老師 DepthAnythingV2，右半=學生 DepthHead 預測（Inferno 色表，亮=近/暗=遠）
        t_d = (y_dep.squeeze(0).numpy() * 255).clip(0, 255).astype(np.uint8)
        p_d = (out["depth"].squeeze(0).squeeze(0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        t_cm = cv2.applyColorMap(cv2.resize(t_d, (256, 144), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
        p_cm = cv2.applyColorMap(cv2.resize(p_d, (256, 144), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
        dep_split = np.hstack([t_cm[:, :128], p_cm[:, 128:]])
        cv2.line(dep_split, (128, 0), (128, 144), (255, 255, 255), 1)
        cv2.putText(dep_split, "GT", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(dep_split, "PRED", (134, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1, cv2.LINE_AA)

        rows.append(np.hstack([orig, rec, sem_vis, det_vis, dep_split]))

    grid = np.vstack(rows)
    header = np.full((34, grid.shape[1], 3), (18, 20, 26), dtype=np.uint8)
    cv2.putText(header, f"{title}  |  [1] Orig   [2] AE Recon   [3] SemSeg   [4] ObjDet   [5] Depth (L:Teacher / R:Ours)",
                (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 250), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, np.vstack([header, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["exp_c_depth", "probe_baseline", "probe_unified"], default="exp_c_depth")
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = dict(np.load(os.path.join(CACHE_DIR, "meta.npz")))
    n_total = int(meta["n_frames"])
    train_ds = MultiTeacherDepthDataset(meta["train_idx"], n_total, is_train=True, seed=args.seed)
    val_ds = MultiTeacherDepthDataset(meta["val_idx"], n_total, is_train=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=3, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)

    model = UnifiedPhase15Model().to(device)
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"[Phase1.5:{args.mode}] Loaded {os.path.basename(args.init_ckpt)} | new DepthHead keys={len(missing)} | DepthHead params={sum(p.numel() for p in model.depth_head.parameters())/1e6:.3f}M", flush=True)

    prompt_bank, _ = load_gta6_prompt_bank(device)
    sem_weights = torch.tensor([0.6, 1.0, 1.0, 2.2, 1.1, 0.9, 1.6, 2.6], device=device)

    history = []
    best_score = -1e9
    run_name = f"phase15_{args.mode}"

    if args.mode == "exp_c_depth":
        # Exp C (+Depth): 聯合微調 Encoder + 全部 5 個頭，保護已收斂表徵並注入 3D 深度幾何！
        depth_ids = {id(p) for p in model.depth_head.parameters()}
        base_params = [p for p in model.parameters() if id(p) not in depth_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": 2.8e-4},
                {"params": list(model.depth_head.parameters()), "lr": 1.6e-3},
            ],
            weight_decay=1e-2,
        )
        total_steps = args.epochs * len(train_loader)
        warmup = min(100, len(train_loader) // 2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: (s + 1) / max(1, warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
        )

        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            m_tot, m_dep, n_b = 0.0, 0.0, 0
            for x, y_rgb, y_clip, y_sem, y_det, y_dep in train_loader:
                x, y_rgb = x.to(device), y_rgb.to(device)
                y_clip, y_sem, y_det, y_dep = y_clip.to(device), y_sem.to(device), y_det.to(device), y_dep.to(device)

                optimizer.zero_grad(set_to_none=True)
                out = model(x, run_decoder=True, run_downstream=True)
                l_rec = 4.5 * F.l1_loss(out["recon"], y_rgb) + 1.5 * ssim_loss(out["recon"], y_rgb) + 1.5 * sobel_edge_loss(out["recon"], y_rgb)
                l_clip = clip_distill_loss(out["clip"], y_clip)
                l_sem = sem_seg_loss(out["sem_logits"], y_sem, sem_weights)
                l_det = obj_det_loss(out["det_hm_logits"], out["det_wh"], y_det)
                l_dep = scale_invariant_grad_depth_loss(out["depth"], y_dep, lam=0.5)
                loss = l_rec + 2.4 * l_clip + 1.5 * l_sem + 1.1 * l_det + 2.5 * l_dep

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                m_tot += float(loss.item()); m_dep += float(l_dep.item()); n_b += 1

            val_m = evaluate_phase15(model, val_loader, device, prompt_bank)
            score = (
                (val_m["psnr"] / 30.0) * 0.20
                + val_m["clip_cos"] * 0.20
                + val_m["sem_miou"] * 0.20
                + val_m["veh_f1"] * 0.20
                + val_m["depth_corr"] * 0.20
            )
            print(
                f"[ExpC+Depth Ep {ep:02d}/{args.epochs} | {time.time()-t0:.1f}s] "
                f"loss={m_tot/n_b:.3f} (dep={m_dep/n_b:.3f}) | PSNR={val_m['psnr']:.2f}dB SSIM={val_m['ssim']:.3f} | "
                f"CLIP={val_m['clip_cos']:.3f} (ZS@1={val_m['clip_zs_top1']*100:.1f}%) | "
                f"mIoU={val_m['sem_miou']:.3f} VehF1={val_m['veh_f1']:.3f} | "
                f"Depth: r={val_m['depth_corr']:.3f} L1={val_m['depth_l1']:.4f} Acc10={val_m['depth_acc10']*100:.1f}%",
                flush=True,
            )
            rec = {"epoch": ep, "train_loss": round(m_tot / n_b, 4), "train_dep": round(m_dep / n_b, 4), "val": val_m, "score": round(score, 4)}
            history.append(rec)

            ckpt = {"epoch": ep, "mode": args.mode, "model": model.state_dict(), "val": val_m}
            torch.save(ckpt, os.path.join(CKPT_DIR, f"{run_name}_latest.pt"))
            if score > best_score:
                best_score = score
                torch.save(ckpt, os.path.join(CKPT_DIR, f"{run_name}_best.pt"))
                print(f"  ★ New BEST ExpC+Depth saved! score={best_score:.4f}", flush=True)

            if ep in [1, 5, args.epochs]:
                save_visual_5col(model, val_ds, device, os.path.join(RPT_DIR, f"vis_{run_name}_ep{ep:02d}.jpg"), f"Exp C (+Depth) Ep {ep:02d}")
            with open(os.path.join(RPT_DIR, f"history_{run_name}.json"), "w") as f:
                json.dump(history, f, indent=2)

    else:
        # 嚴格凍結 Encoder + 原有頭，僅訓練 DepthHead (供 Exp A Baseline 與 Exp B Unified 的深度 Probe 消融對照！)
        for p in model.parameters():
            p.requires_grad = False
        for p in model.depth_head.parameters():
            p.requires_grad = True
        opt_d = torch.optim.AdamW(model.depth_head.parameters(), lr=1.8e-3, weight_decay=1e-2)
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs * len(train_loader), eta_min=1e-4)

        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            model.eval()
            model.depth_head.train()
            m_dep, n_b = 0.0, 0
            for x, _, _, _, _, y_dep in train_loader:
                x, y_dep = x.to(device), y_dep.to(device)
                opt_d.zero_grad(set_to_none=True)
                with torch.no_grad():
                    z = model.encoder(x)
                p_dep = model.depth_head(z)
                l_dep = scale_invariant_grad_depth_loss(p_dep, y_dep, lam=0.5)
                l_dep.backward()
                opt_d.step()
                sched_d.step()
                m_dep += float(l_dep.item()); n_b += 1

            val_m = evaluate_phase15(model, val_loader, device, prompt_bank)
            print(
                f"[{args.mode} Ep {ep:02d}/{args.epochs} | {time.time()-t0:.1f}s] dep_loss={m_dep/n_b:.3f} | "
                f"Depth: r={val_m['depth_corr']:.3f} L1={val_m['depth_l1']:.4f} Acc10={val_m['depth_acc10']*100:.1f}%",
                flush=True,
            )
            history.append({"epoch": ep, "train_dep": round(m_dep / n_b, 4), "val": val_m})
            ckpt = {"epoch": ep, "mode": args.mode, "model": model.state_dict(), "val": val_m}
            torch.save(ckpt, os.path.join(CKPT_DIR, f"{run_name}_best.pt"))

        with open(os.path.join(RPT_DIR, f"history_{run_name}.json"), "w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
