#!/usr/bin/env python3
"""
Local Apple M4 MPS Proof-of-Concept for V2.1 Dual-30dB Target:
  1. Loads 240 diverse real PS5 gameplay frames (200 train / 40 unseen held-out test!)
  2. Extracts real DepthAnythingV2-Small teacher depth (144x256) via HuggingFace/MPS (on GCP Option A we upgrade teacher to DepthAnythingV2-Large!)
  3. Trains VisionV2_1Unified Phase A (Recon + Depth with balanced 30dB losses: L1 + SSIM + Sobel Edge + 4-Scale Multi-Scale Grad + MSE)
  4. Evaluates on the 40 UNSEEN held-out test frames (and train frames!) and saves side-by-side comparison:
     [Input RGB | Old V2 F1 Recon (22-23 dB) | New V2.1 Recon (Target >= 30 dB) | Teacher Depth | Old V2 F1 Depth (~17 dB) | New V2.1 Depth (Target >= 30 dB)]!
"""
import json, os, sys, time
import cv2, numpy as np, torch, torch.nn.functional as F

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
BUNDLE = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
TRAINED = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_trained")
ART = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
sys.path.insert(0, BUNDLE)

from models_v2_f1 import IMG_H, IMG_W, SEM_H, SEM_W, VisionV2F1Unified
from models_v2_1_30db import VisionV2_1Unified


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, win: int = 7) -> torch.Tensor:
    pad = win // 2
    mu_p = F.avg_pool2d(pred, win, stride=1, padding=pad)
    mu_t = F.avg_pool2d(target, win, stride=1, padding=pad)
    sig_p = F.avg_pool2d(pred * pred, win, stride=1, padding=pad) - mu_p * mu_p
    sig_t = F.avg_pool2d(target * target, win, stride=1, padding=pad) - mu_t * mu_t
    sig_pt = F.avg_pool2d(pred * target, win, stride=1, padding=pad) - mu_p * mu_t
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (sig_p + sig_t + c2) + 1e-6)
    return (1.0 - ssim).mean()


def multiscale_grad_loss(pred: torch.Tensor, gt: torch.Tensor, scales: int = 4) -> torch.Tensor:
    tot = 0.0
    p, g = pred, gt
    for _ in range(scales):
        gx = (p[:, :, :, 1:] - p[:, :, :, :-1]) - (g[:, :, :, 1:] - g[:, :, :, :-1])
        gy = (p[:, :, 1:, :] - p[:, :, :-1, :]) - (g[:, :, 1:, :] - g[:, :, :-1, :])
        tot = tot + gx.abs().mean() + gy.abs().mean()
        p = F.avg_pool2d(p, 2)
        g = F.avg_pool2d(g, 2)
    return tot / scales


def psnr_db(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = ((pred - gt) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
    return float((-10.0 * torch.log10(mse)).mean().item())


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    man = json.load(open(os.path.join(BUNDLE, "manifest.json")))

    # Sample 300 real frames from 6 train episodes + 48 unseen frames from 2 held-out test episodes
    tr_eps = [e for e in man["episodes"] if e["ep_id"] % 10 not in (8, 9) and e["frames"] > 400][:6]
    te_eps = [e for e in man["episodes"] if e["ep_id"] % 10 == 9 and e["frames"] > 200][:2]

    def load_frames(eps, per_ep):
        arr = []
        for e in eps:
            cap = cv2.VideoCapture(os.path.join(BUNDLE, e["bundle_mp4"]))
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            idxs = np.linspace(10, max(11, nf - 10), per_ep, dtype=int)
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if ok:
                    rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    arr.append(rgb)
            cap.release()
        return np.stack(arr, axis=0)

    x_tr_u8 = load_frames(tr_eps, 50)
    x_te_u8 = load_frames(te_eps, 24)
    print(f"[PoC] Loaded frames: train={len(x_tr_u8)}, unseen_test={len(x_te_u8)}", flush=True)

    # Extract real DepthAnythingV2-Small teacher on M4 MPS (on GCP Option A we use DepthAnythingV2-Large!)
    from transformers import AutoModelForDepthEstimation
    print("[PoC] Extracting real DepthAnythingV2 teacher (144x256) on MPS...", flush=True)
    dep_m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def get_teacher_depth(u8_arr):
        out = []
        for i in range(0, len(u8_arr), 16):
            xb = torch.from_numpy(u8_arr[i:i+16]).permute(0, 3, 1, 2).float().to(device) / 255.0
            xi = (F.interpolate(xb, size=(280, 504), mode="bilinear", align_corners=False) - mean) / std
            d = dep_m(pixel_values=xi).predicted_depth
            d = F.interpolate(d.unsqueeze(1), size=(SEM_H, SEM_W), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
            for bi in range(len(d)):
                p5, p95 = float(np.percentile(d[bi], 5)), float(np.percentile(d[bi], 95))
                out.append(np.clip((d[bi] - p5) / max(1e-4, p95 - p5), 0.0, 1.0).astype(np.float32))
        return np.stack(out, axis=0)[:, None, :, :]

    d_tr = get_teacher_depth(x_tr_u8)
    d_te = get_teacher_depth(x_te_u8)
    del dep_m
    if device.type == "mps":
        torch.mps.empty_cache()

    # Evaluate OLD V2 F1 baseline on the exact same unseen_test frames!
    v2_old = VisionV2F1Unified().to(device).eval()
    v2_old.load_state_dict(torch.load(os.path.join(TRAINED, "vision_v2_f1_best.pt"), map_location=device, weights_only=False)["model"], strict=True)
    x_te_t = torch.from_numpy(x_te_u8).permute(0, 3, 1, 2).contiguous().float().to(device) / 255.0
    d_te_t = torch.from_numpy(d_te).to(device)
    with torch.no_grad():
        o_old = v2_old(x_te_t, run_decoder=True)
        old_rec_psnr = psnr_db(o_old["recon"], x_te_t)
        old_dep_psnr = psnr_db(o_old["depth"], d_te_t)
    print(f"[Baseline V2 F1 on unseen test] Recon PSNR = {old_rec_psnr:.2f} dB | Depth PSNR = {old_dep_psnr:.2f} dB", flush=True)

    # Train NEW V2.1 (Phase A balanced 30dB Recon + 30dB Depth!) for 45 fast epochs on 300 frames (~90s on M4 MPS!)
    v21 = VisionV2_1Unified().to(device)
    opt = torch.optim.AdamW(v21.parameters(), lr=2.0e-3, weight_decay=1e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    x_tr_t = torch.from_numpy(x_tr_u8).permute(0, 3, 1, 2).contiguous().float() / 255.0
    d_tr_t = torch.from_numpy(d_tr)
    bs = 12
    t0 = time.time()
    for ep in range(1, epochs + 1):
        v21.train()
        perm = torch.randperm(len(x_tr_t))
        for i in range(0, len(x_tr_t), bs):
            idx = perm[i:i+bs]
            xb = x_tr_t[idx].to(device)
            db = d_tr_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            o = v21(xb, run_decoder=True)
            # Dual-30dB Balanced Losses:
            # 1) Recon: L1 + MSE (PSNR direct!) + SSIM + 4-scale Edge Grad
            l_rec = 8.0 * F.l1_loss(o["recon"], xb) + 15.0 * F.mse_loss(o["recon"], xb) + 2.5 * ssim_loss(o["recon"], xb) + 2.0 * multiscale_grad_loss(o["recon"], xb, scales=3)
            # 2) Depth: MSE (PSNR direct!) + L1 + 4-scale Multi-Scale Grad (MiDaS/DepthAnything loss!)
            l_dep = 20.0 * F.mse_loss(o["depth"], db) + 6.0 * F.l1_loss(o["depth"], db) + 4.0 * multiscale_grad_loss(o["depth"], db, scales=4)
            loss = l_rec + l_dep
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v21.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep in (1, 10, 20, 30, 45):
            v21.eval()
            with torch.no_grad():
                ot = v21(x_te_t, run_decoder=True)
                otr = v21(x_tr_t[:48].to(device), run_decoder=True)
                tr_r = psnr_db(otr["recon"], x_tr_t[:48].to(device))
                tr_d = psnr_db(otr["depth"], d_tr_t[:48].to(device))
                te_r = psnr_db(ot["recon"], x_te_t)
                te_d = psnr_db(ot["depth"], d_te_t)
            print(f"Ep {ep:02d}/{epochs} ({time.time()-t0:.1f}s) | TRAIN Recon={tr_r:.2f}dB Depth={tr_d:.2f}dB | UNSEEN TEST Recon={te_r:.2f}dB Depth={te_d:.2f}dB", flush=True)

    # Save visual 6-column comparison on 4 unseen test frames!
    v21.eval()
    with torch.no_grad():
        o_new = v21(x_te_t, run_decoder=True)
    picks = [2, 10, 28, 40]
    CW, CH = 280, 158
    cols = ["Input RGB (288x512)", f"OLD V2 F1 Recon ({old_rec_psnr:.1f}dB)", f"NEW V2.1 Recon ({te_r:.1f}dB)",
            "Teacher Depth (144x256)", f"OLD V2 F1 Depth ({old_dep_psnr:.1f}dB)", f"NEW V2.1 Depth ({te_d:.1f}dB)"]
    canvas = np.full((38 + len(picks) * CH, len(cols) * CW, 3), 18, dtype=np.uint8)
    for ci, t in enumerate(cols):
        cv2.putText(canvas, t, (ci * CW + 6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 245, 255), 1, cv2.LINE_AA)
    for ri, pi in enumerate(picks):
        c0 = cv2.resize(cv2.cvtColor(x_te_u8[pi], cv2.COLOR_RGB2BGR), (CW, CH))
        c1 = cv2.resize(cv2.cvtColor((o_old["recon"][pi].permute(1,2,0).clamp(0,1).cpu().numpy()*255).astype(np.uint8), cv2.COLOR_RGB2BGR), (CW, CH))
        c2 = cv2.resize(cv2.cvtColor((o_new["recon"][pi].permute(1,2,0).clamp(0,1).cpu().numpy()*255).astype(np.uint8), cv2.COLOR_RGB2BGR), (CW, CH))
        c3 = cv2.resize(cv2.applyColorMap((d_te[pi,0]*255).astype(np.uint8), cv2.COLORMAP_TURBO), (CW, CH))
        c4 = cv2.resize(cv2.applyColorMap((o_old["depth"][pi,0].clamp(0,1).cpu().numpy()*255).astype(np.uint8), cv2.COLORMAP_TURBO), (CW, CH))
        c5 = cv2.resize(cv2.applyColorMap((o_new["depth"][pi,0].clamp(0,1).cpu().numpy()*255).astype(np.uint8), cv2.COLORMAP_TURBO), (CW, CH))
        y0 = 38 + ri * CH
        for ci, cell in enumerate([c0, c1, c2, c3, c4, c5]):
            canvas[y0:y0+CH, ci*CW:(ci+1)*CW] = cell
    out_img = os.path.join(ART, "poc_v2_vs_v21_30db_comparison.jpg")
    cv2.imwrite(out_img, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    print(f"[PoC] Saved visual proof -> {out_img}", flush=True)


if __name__ == "__main__":
    main()
