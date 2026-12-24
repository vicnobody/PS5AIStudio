#!/usr/bin/env python3
"""
Phase 1 論文級嚴謹訓練與消融驗證腳本 (train_phase1.py)
支援兩組嚴格對照實驗 (完全相同資料切分、隨機種子、與 <2ms 學生 Encoder)：
  - --mode baseline : Exp A — 純 Pixel Autoencoder (先僅以重建訓練 Encoder+Decoder，再凍結 Encoder 訓練下游 Probe)
  - --mode unified  : Exp B — 多老師統一蒸餾 (Pixel Recon + MobileCLIP-S0 + ADE20K 天空/路面/車/人 + YOLO11n 物件偵測)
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models_phase1 import (
    UnifiedPhase1Model,
    SEM_CLASSES,
    NUM_SEM_CLASSES,
    ssim_loss,
    sobel_edge_loss,
    clip_distill_loss,
    sem_seg_loss,
    obj_det_loss,
)

WM_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1"
CACHE_DIR = os.path.join(WM_DIR, "cache")
CKPT_DIR = os.path.join(WM_DIR, "checkpoints")
RPT_DIR = os.path.join(WM_DIR, "reports")
PROMPTS_JSON = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/models/mobileclip_s0_gta6_prompts.json"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RPT_DIR, exist_ok=True)

# 語意分割 8 類高對比配色 (BGR for OpenCV)
SEM_PALETTE_BGR = np.array([
    [40, 42, 48],     # 0: Other (暗灰)
    [245, 195, 90],   # 1: Sky (亮天藍)
    [135, 135, 145],  # 2: Road (淺柏油灰)
    [45, 110, 210],   # 3: Vehicle (暖橘棕)
    [60, 65, 225],    # 4: Wall/Bldg (紅牆)
    [60, 175, 75],    # 5: Vegetation (綠植)
    [235, 130, 30],   # 6: Water (亮藍水)
    [220, 60, 235],   # 7: Person (亮紫紅)
], dtype=np.uint8)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MultiTeacherDataset(Dataset):
    def __init__(self, indices: np.ndarray, n_total: int, is_train: bool = True, seed: int = 42):
        self.indices = indices
        self.n_total = n_total
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self.mm_img_path = os.path.join(CACHE_DIR, "frames_144x256_rgb.dat")
        self.mm_clip_path = os.path.join(CACHE_DIR, "teacher_clip_512.f32")
        self.mm_sem_path = os.path.join(CACHE_DIR, "teacher_sem_64x64.u8")
        self.det_grid = np.load(os.path.join(CACHE_DIR, "teacher_det_grid.npy"), mmap_mode="r")
        self._img = None
        self._clip = None
        self._sem = None

    def _lazy_open(self):
        if self._img is None:
            self._img = np.memmap(self.mm_img_path, dtype=np.uint8, mode="r", shape=(self.n_total, 144, 256, 3))
            self._clip = np.memmap(self.mm_clip_path, dtype=np.float32, mode="r", shape=(self.n_total, 512))
            self._sem = np.memmap(self.mm_sem_path, dtype=np.uint8, mode="r", shape=(self.n_total, 64, 64))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        self._lazy_open()
        idx = int(self.indices[i])
        img = np.array(self._img[idx], copy=True)  # (144, 256, 3) uint8
        clip_t = np.array(self._clip[idx], copy=True)  # (512,) float32
        sem64 = np.array(self._sem[idx], copy=True)    # (64, 64) uint8
        # 將 64x64 ADE20K 分割圖最近鄰對齊至 36x64 (4x 下採樣自 144x256，嚴格 16:9 無畸變！)
        sem36 = cv2.resize(sem64, (64, 36), interpolation=cv2.INTER_NEAREST)
        det = np.array(self.det_grid[idx], dtype=np.float32)  # (5, 9, 16)

        x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        # 訓練期施加輕度 Remote Play 畫質/亮度擾動（僅改變輸入 x，不改變重建乾淨目標 y_rgb！）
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
        )


def decode_det_boxes(hm_prob: np.ndarray, wh: np.ndarray, conf_th: float = 0.32):
    """從 (3, 9, 16) 熱圖與 (2, 9, 16) 寬高解碼物件框 [(cls, x1, y1, x2, y2, score)]。"""
    boxes = []
    # 簡易 3x3 局部極大值 NMS
    for c in range(3):
        h = hm_prob[c]
        pad = np.pad(h, 1, mode="constant", constant_values=0.0)
        is_peak = (
            (h >= conf_th)
            & (h >= pad[:-2, :-2]) & (h >= pad[:-2, 1:-1]) & (h >= pad[:-2, 2:])
            & (h >= pad[1:-1, :-2]) & (h >= pad[1:-1, 2:])
            & (h >= pad[2:, :-2]) & (h >= pad[2:, 1:-1]) & (h >= pad[2:, 2:])
        )
        ys, xs = np.where(is_peak)
        for gy, gx in zip(ys, xs):
            sc = float(h[gy, gx])
            cx = (gx + 0.5) / 16.0
            cy = (gy + 0.5) / 9.0
            bw = float(np.clip(wh[0, gy, gx], 0.03, 0.95))
            bh = float(np.clip(wh[1, gy, gx], 0.03, 0.95))
            boxes.append((c, max(0.0, cx - 0.5 * bw), max(0.0, cy - 0.5 * bh), min(1.0, cx + 0.5 * bw), min(1.0, cy + 0.5 * bh), sc))
    return boxes


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def load_gta6_prompt_bank(device: torch.device):
    if not os.path.exists(PROMPTS_JSON):
        return None, []
    with open(PROMPTS_JSON) as f:
        d = json.load(f)
    embs, labels = [], []
    for e in d.get("entries", []):
        v = np.array(e["embedding"], dtype=np.float32)
        v = v / max(1e-6, np.linalg.norm(v))
        embs.append(v)
        labels.append(e.get("key", ""))
    return torch.from_numpy(np.stack(embs, axis=0)).to(device), labels


@torch.no_grad()
def evaluate_model(
    model: UnifiedPhase1Model,
    loader: DataLoader,
    device: torch.device,
    prompt_bank: torch.Tensor = None,
    domain_mask: np.ndarray = None,
):
    model.eval()
    mse_sum, l1_sum, ssim_sum, n_imgs = 0.0, 0.0, 0.0, 0
    clip_cos_sum, clip_top1_agree, clip_top3_agree = 0.0, 0, 0

    conf_mat = np.zeros((NUM_SEM_CLASSES, NUM_SEM_CLASSES), dtype=np.int64)
    det_tp, det_fp, det_fn = 0, 0, 0
    veh_tp, veh_fp, veh_fn = 0, 0, 0

    for x, y_rgb, y_clip, y_sem, y_det in loader:
        x = x.to(device, non_blocking=True)
        y_rgb = y_rgb.to(device, non_blocking=True)
        y_clip = y_clip.to(device, non_blocking=True)
        y_sem = y_sem.to(device, non_blocking=True)
        y_det = y_det.to(device, non_blocking=True)

        out = model(x, run_decoder=True, run_downstream=True)
        B = x.shape[0]
        n_imgs += B

        # 1. 重建指標 (PSNR, SSIM, L1)
        rec = out["recon"]
        mse_sum += float(((rec - y_rgb) ** 2).mean(dim=(1, 2, 3)).sum().item())
        l1_sum += float((rec - y_rgb).abs().mean(dim=(1, 2, 3)).sum().item())
        ssim_sum += float((1.0 - ssim_loss(rec, y_rgb)).item()) * B

        # 2. CLIP 對齊 + GTA 6 Zero-Shot 關鍵字一致率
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

        # 3. 語意分割混淆矩陣 (8 類含 Sky/Road/Vehicle/Wall/Person)
        p_sem = out["sem_logits"].argmax(dim=1).cpu().numpy().reshape(-1)
        t_sem = y_sem.cpu().numpy().reshape(-1)
        idx_cm = t_sem * NUM_SEM_CLASSES + p_sem
        conf_mat += np.bincount(idx_cm, minlength=NUM_SEM_CLASSES * NUM_SEM_CLASSES).reshape(NUM_SEM_CLASSES, NUM_SEM_CLASSES)

        # 4. 物件偵測 F1 (在 9x16 潛在網格直接解碼框 vs 老師熱圖解碼框, IoU>=0.35)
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
                    if pb[0] == 0:
                        veh_tp += 1
                else:
                    det_fp += 1
                    if pb[0] == 0:
                        veh_fp += 1
            for j, tb in enumerate(t_boxes):
                if j not in matched:
                    det_fn += 1
                    if tb[0] == 0:
                        veh_fn += 1

    mean_mse = mse_sum / max(1, n_imgs)
    psnr = 10.0 * math.log10(1.0 / max(1e-8, mean_mse))
    ssim_v = ssim_sum / max(1, n_imgs)
    l1_v = l1_sum / max(1, n_imgs)
    clip_cos = clip_cos_sum / max(1, n_imgs)

    # 計算每類 IoU 與 mIoU
    ious = {}
    valid_ious = []
    for c_i, cname in enumerate(SEM_CLASSES):
        tp = conf_mat[c_i, c_i]
        fp = conf_mat[:, c_i].sum() - tp
        fn = conf_mat[c_i, :].sum() - tp
        denom = tp + fp + fn
        iou = float(tp / denom) if denom > 0 else 0.0
        ious[cname] = round(iou, 4)
        if denom > 50:
            valid_ious.append(iou)
    miou = float(np.mean(valid_ious)) if valid_ious else 0.0

    det_p = det_tp / max(1, det_tp + det_fp)
    det_r = det_tp / max(1, det_tp + det_fn)
    det_f1 = 2 * det_p * det_r / max(1e-6, det_p + det_r)

    veh_p = veh_tp / max(1, veh_tp + veh_fp)
    veh_r = veh_tp / max(1, veh_tp + veh_fn)
    veh_f1 = 2 * veh_p * veh_r / max(1e-6, veh_p + veh_r)

    return {
        "psnr": round(psnr, 2),
        "ssim": round(ssim_v, 4),
        "l1": round(l1_v, 4),
        "clip_cos": round(clip_cos, 4),
        "clip_zs_top1": round(clip_top1_agree / max(1, n_imgs), 4),
        "clip_zs_top3": round(clip_top3_agree / max(1, n_imgs), 4),
        "sem_miou": round(miou, 4),
        "sem_per_class": ious,
        "det_f1": round(det_f1, 4),
        "det_prec": round(det_p, 4),
        "det_rec": round(det_r, 4),
        "veh_f1": round(veh_f1, 4),
        "veh_prec": round(veh_p, 4),
        "veh_rec": round(veh_r, 4),
    }


@torch.no_grad()
def save_progress_visual(model: UnifiedPhase1Model, val_ds: MultiTeacherDataset, device: torch.device, out_path: str, title: str):
    """儲存 4 張代表性樣本的 [原圖 | 重建縮圖 | 8類語意分割 | 物件偵測框] 橫條檢視圖。"""
    model.eval()
    # 挑 2 張 84K 開車 + 2 張本地 PS5 多場景 (停車場/步行/偷車)
    picks = [
        int(len(val_ds) * 0.15),
        int(len(val_ds) * 0.45),
        int(len(val_ds) * 0.78),
        int(len(val_ds) * 0.92),
    ]
    rows = []
    BOX_COLS = {0: (40, 210, 255), 1: (220, 60, 240), 2: (60, 235, 110)}
    BOX_NAMES = {0: "VEH", 1: "PED", 2: "PROP"}

    for idx_i in picks:
        x, y_rgb, _, y_sem, _ = val_ds[idx_i]
        out = model(x.unsqueeze(0).to(device), run_decoder=True, run_downstream=True)
        orig = (y_rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
        rec = (out["recon"].squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[:, :, ::-1]
        sem_p = out["sem_logits"].squeeze(0).argmax(dim=0).cpu().numpy()
        sem_vis = cv2.resize(SEM_PALETTE_BGR[sem_p], (256, 144), interpolation=cv2.INTER_NEAREST)
        sem_blend = cv2.addWeighted(orig, 0.35, sem_vis, 0.65, 0)

        det_vis = orig.copy()
        p_hm = torch.sigmoid(out["det_hm_logits"].squeeze(0)).cpu().numpy()
        p_wh = out["det_wh"].squeeze(0).cpu().numpy()
        for cls_c, x1, y1, x2, y2, sc in decode_det_boxes(p_hm, p_wh, conf_th=0.35):
            pt1, pt2 = (int(x1 * 256), int(y1 * 144)), (int(x2 * 256), int(y2 * 144))
            cv2.rectangle(det_vis, pt1, pt2, BOX_COLS[cls_c], 2)
            cv2.putText(det_vis, f"{BOX_NAMES[cls_c]} {sc:.2f}", (pt1[0], max(12, pt1[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, BOX_COLS[cls_c], 1, cv2.LINE_AA)

        row = np.hstack([orig, rec, sem_blend, det_vis])
        rows.append(row)

    grid = np.vstack(rows)
    header = np.full((34, grid.shape[1], 3), (18, 20, 26), dtype=np.uint8)
    cv2.putText(header, f"{title}   |   [1] Original   [2] <2ms AE Recon   [3] SemSeg (Sky/Road/Veh/Wall/Ped)   [4] Latent ObjDet",
                (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 250), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, np.vstack([header, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "unified"], required=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--probe-epochs", type=int, default=8, help="baseline 凍結 Encoder 後訓練下游 Probe 輪數")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = dict(np.load(os.path.join(CACHE_DIR, "meta.npz")))
    n_total = int(meta["n_frames"])
    train_idx = meta["train_idx"]
    val_idx = meta["val_idx"]

    train_ds = MultiTeacherDataset(train_idx, n_total, is_train=True, seed=args.seed)
    val_ds = MultiTeacherDataset(val_idx, n_total, is_train=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=3, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)

    model = UnifiedPhase1Model().to(device)
    enc_params = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    tot_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Phase1:{args.mode}] Device={device} | Encoder={enc_params:.3f}M | Total={tot_params:.3f}M | Train={len(train_idx)} Val={len(val_idx)}", flush=True)

    prompt_bank, _ = load_gta6_prompt_bank(device)
    # 類別權重: Other=0.6, Sky=1.0, Road=1.0, Vehicle=2.2, Wall=1.1, Veg=0.9, Water=1.6, Person=2.6
    sem_weights = torch.tensor([0.6, 1.0, 1.0, 2.2, 1.1, 0.9, 1.6, 2.6], device=device)

    run_name = f"phase1_{args.mode}"
    history = []
    best_score = -1e9

    if args.mode == "unified":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        total_steps = args.epochs * len(train_loader)
        warmup = min(150, len(train_loader) // 2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: (s + 1) / max(1, warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
        )

        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            m_loss = {"tot": 0.0, "rec": 0.0, "clip": 0.0, "sem": 0.0, "det": 0.0}
            n_b = 0
            for x, y_rgb, y_clip, y_sem, y_det in train_loader:
                x, y_rgb = x.to(device), y_rgb.to(device)
                y_clip, y_sem, y_det = y_clip.to(device), y_sem.to(device), y_det.to(device)

                optimizer.zero_grad(set_to_none=True)
                out = model(x, run_decoder=True, run_downstream=True)
                l_rec = 4.5 * F.l1_loss(out["recon"], y_rgb) + 1.5 * ssim_loss(out["recon"], y_rgb) + 1.5 * sobel_edge_loss(out["recon"], y_rgb)
                l_clip = clip_distill_loss(out["clip"], y_clip)
                l_sem = sem_seg_loss(out["sem_logits"], y_sem, sem_weights)
                l_det = obj_det_loss(out["det_hm_logits"], out["det_wh"], y_det)
                loss = l_rec + 2.4 * l_clip + 1.5 * l_sem + 1.1 * l_det

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

                m_loss["tot"] += float(loss.item()); m_loss["rec"] += float(l_rec.item())
                m_loss["clip"] += float(l_clip.item()); m_loss["sem"] += float(l_sem.item())
                m_loss["det"] += float(l_det.item()); n_b += 1

            val_m = evaluate_model(model, val_loader, device, prompt_bank)
            # 論文綜合選模分數 (還原 + CLIP + 語意分割 + 物件偵測四合一均衡)
            score = (val_m["psnr"] / 30.0) * 0.25 + val_m["clip_cos"] * 0.25 + val_m["sem_miou"] * 0.25 + val_m["veh_f1"] * 0.25
            tr_avg = {k: round(v / max(1, n_b), 4) for k, v in m_loss.items()}
            print(
                f"[Unified Ep {ep:02d}/{args.epochs} | {time.time()-t0:.1f}s] "
                f"loss={tr_avg['tot']:.3f} | PSNR={val_m['psnr']:.2f}dB SSIM={val_m['ssim']:.3f} | "
                f"CLIP={val_m['clip_cos']:.3f} (ZS@1={val_m['clip_zs_top1']*100:.1f}%) | "
                f"mIoU={val_m['sem_miou']:.3f} (Sky={val_m['sem_per_class']['Sky']:.3f} Road={val_m['sem_per_class']['Road']:.3f} Veh={val_m['sem_per_class']['Vehicle']:.3f}) | "
                f"VehF1={val_m['veh_f1']:.3f}",
                flush=True,
            )
            rec = {"epoch": ep, "stage": "unified", "train": tr_avg, "val": val_m, "score": round(score, 4)}
            history.append(rec)

            ckpt = {"epoch": ep, "mode": args.mode, "model": model.state_dict(), "val": val_m}
            torch.save(ckpt, os.path.join(CKPT_DIR, f"{run_name}_latest.pt"))
            if score > best_score:
                best_score = score
                torch.save(ckpt, os.path.join(CKPT_DIR, f"{run_name}_best.pt"))
                print(f"  ★ New BEST Unified saved! score={best_score:.4f}", flush=True)

            if ep in [1, 4, 8, 12, args.epochs]:
                save_progress_visual(model, val_ds, device, os.path.join(RPT_DIR, f"vis_{run_name}_ep{ep:02d}.jpg"), f"Unified Ep {ep:02d}")
            with open(os.path.join(RPT_DIR, f"history_{run_name}.json"), "w") as f:
                json.dump(history, f, indent=2)

    else:
        # Exp A (Baseline): Stage 1 僅訓練純 Pixel Autoencoder (Encoder + Decoder)
        ae_params = list(model.encoder.parameters()) + list(model.decoder.parameters())
        opt_ae = torch.optim.AdamW(ae_params, lr=args.lr, weight_decay=1e-2)
        sched_ae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ae, T_max=args.epochs * len(train_loader), eta_min=args.lr * 0.05)

        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            l_sum, n_b = 0.0, 0
            for x, y_rgb, _, _, _ in train_loader:
                x, y_rgb = x.to(device), y_rgb.to(device)
                opt_ae.zero_grad(set_to_none=True)
                out = model(x, run_decoder=True, run_downstream=False)
                loss = 4.5 * F.l1_loss(out["recon"], y_rgb) + 1.5 * ssim_loss(out["recon"], y_rgb) + 1.5 * sobel_edge_loss(out["recon"], y_rgb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ae_params, 2.0)
                opt_ae.step()
                sched_ae.step()
                l_sum += float(loss.item()); n_b += 1

            # 僅印出重建進度
            model.eval()
            mse_s, ssim_s, cnt = 0.0, 0.0, 0
            with torch.no_grad():
                for x, y_rgb, _, _, _ in val_loader:
                    x, y_rgb = x.to(device), y_rgb.to(device)
                    rec = model(x, run_decoder=True, run_downstream=False)["recon"]
                    mse_s += float(((rec - y_rgb) ** 2).mean(dim=(1, 2, 3)).sum().item())
                    ssim_s += float((1.0 - ssim_loss(rec, y_rgb)).item()) * x.shape[0]
                    cnt += x.shape[0]
            psnr = 10.0 * math.log10(1.0 / max(1e-8, mse_s / max(1, cnt)))
            print(f"[Baseline-AE Ep {ep:02d}/{args.epochs} | {time.time()-t0:.1f}s] rec_loss={l_sum/max(1,n_b):.4f} | Val PSNR={psnr:.2f}dB SSIM={ssim_s/max(1,cnt):.4f}", flush=True)
            history.append({"epoch": ep, "stage": "pixel_ae", "train_rec": round(l_sum / max(1, n_b), 4), "val_psnr": round(psnr, 2), "val_ssim": round(ssim_s / max(1, cnt), 4)})

        # Stage 2: 嚴格凍結 Encoder (驗證純像素重建學出的 z_map 到底能不能支援下游 CLIP/SemSeg/YOLO！)
        print("[Baseline] Freezing Encoder and training downstream probes...", flush=True)
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.decoder.parameters():
            p.requires_grad = False
        probe_params = list(model.clip_head.parameters()) + list(model.sem_head.parameters()) + list(model.det_head.parameters())
        opt_p = torch.optim.AdamW(probe_params, lr=1.5e-3, weight_decay=1e-2)
        sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=args.probe_epochs * len(train_loader), eta_min=1e-4)

        for pep in range(1, args.probe_epochs + 1):
            t0 = time.time()
            model.train()
            model.encoder.eval()  # 嚴格保持凍結 Encoder 的 BN stats！
            for x, _, y_clip, y_sem, y_det in train_loader:
                x, y_clip, y_sem, y_det = x.to(device), y_clip.to(device), y_sem.to(device), y_det.to(device)
                opt_p.zero_grad(set_to_none=True)
                with torch.no_grad():
                    z = model.encoder(x)
                p_clip = model.clip_head(z)
                p_sem = model.sem_head(z)
                p_hm, p_wh = model.det_head(z)
                loss = 2.4 * clip_distill_loss(p_clip, y_clip) + 1.5 * sem_seg_loss(p_sem, y_sem, sem_weights) + 1.1 * obj_det_loss(p_hm, p_wh, y_det)
                loss.backward()
                opt_p.step()
                sched_p.step()

            val_m = evaluate_model(model, val_loader, device, prompt_bank)
            print(
                f"[Baseline-Probe {pep:02d}/{args.probe_epochs} | {time.time()-t0:.1f}s] "
                f"PSNR={val_m['psnr']:.2f}dB | CLIP={val_m['clip_cos']:.3f} (ZS@1={val_m['clip_zs_top1']*100:.1f}%) | "
                f"mIoU={val_m['sem_miou']:.3f} (Sky={val_m['sem_per_class']['Sky']:.3f} Veh={val_m['sem_per_class']['Vehicle']:.3f}) | VehF1={val_m['veh_f1']:.3f}",
                flush=True,
            )
            history.append({"epoch": args.epochs + pep, "stage": "frozen_probe", "val": val_m})
            ckpt = {"epoch": args.epochs + pep, "mode": args.mode, "model": model.state_dict(), "val": val_m}
            torch.save(ckpt, os.path.join(CKPT_DIR, f"{run_name}_best.pt"))

        save_progress_visual(model, val_ds, device, os.path.join(RPT_DIR, f"vis_{run_name}_final.jpg"), "Baseline Pure Pixel AE + Frozen Probes")
        with open(os.path.join(RPT_DIR, f"history_{run_name}.json"), "w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
