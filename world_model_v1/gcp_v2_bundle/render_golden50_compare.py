#!/usr/bin/env python3
"""
Render 50-frame Golden Benchmark comparison sheets:
- Mode A (V2 F1 Baseline + Teacher-Large): 7 columns per row:
  [1. Original RGB] | [2. Teacher Depth-Large] | [3. Teacher SegFormer] |
  [4. V2 F1 Recon]  | [5. V2 F1 Depth]         | [6. V2 F1 SemSeg]      | [7. V2 F1 Transformer WMRecon]
- Mode B (with --v21-vision / --v21-wm): 8 columns per row (apples-to-apples on the exact same 50 frames!):
  [1. Original RGB] | [2. Teacher Depth-Large] | [3. V2 F1 Recon] | [4. V2.1 Recon] |
  [5. V2 F1 Depth]  | [6. V2.1 Depth]          | [7. V2 F1 WM]    | [8. V2.1 WM]
Saves 5 crisp 10-row contact sheets + JSON quantitative report.
"""
import argparse, json, os, sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
BUNDLE = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
V2_DIR = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_trained")
PACK_PATH = os.path.join(PS5_ROOT, "world_model_v1", "golden_50_eval_pack.npz")
ART_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
sys.path.insert(0, BUNDLE)

from models_v2_f1 import VisionV2F1Unified, WorldModelV2F1, IMG_H, IMG_W
from models_v2_1_30db import VisionV2_1Unified, WorldModelV2_1

SEM_PAL = np.array([
    [90, 90, 90],    # 0 Other
    [128, 64, 128],  # 1 Sky
    [244, 35, 232],  # 2 Road
    [0, 140, 255],   # 3 Vehicle
    [255, 60, 60],   # 4 Wall/Bldg
    [60, 180, 75],   # 5 Vegetation
    [70, 170, 240],  # 6 Water
    [255, 190, 30],  # 7 Person
], dtype=np.uint8)


def psnr_db(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float32) - target.astype(np.float32)) ** 2))
    return float(-10.0 * np.log10(max(mse, 1e-8)))


def depth_to_rgb(d: np.ndarray) -> np.ndarray:
    u8 = np.clip(np.nan_to_num(d, nan=0.0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def sem_overlay(rgb_288: np.ndarray, sem_144: np.ndarray) -> np.ndarray:
    base = cv2.resize(rgb_288, (256, 144), interpolation=cv2.INTER_AREA)
    col = SEM_PAL[np.clip(sem_144, 0, 7)]
    return cv2.addWeighted(base, 0.45, col, 0.55, 0)


def put_bar(img: np.ndarray, text: str, fg=(255, 255, 0), bg=(15, 18, 24)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 19), bg, -1)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, fg, 1, cv2.LINE_AA)
    return out


def compute_miou(pred: np.ndarray, gt: np.ndarray, num_c: int = 8) -> float:
    ious = []
    for c in range(num_c):
        inter = int(((pred == c) & (gt == c)).sum())
        union = int(((pred == c) | (gt == c)).sum())
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v21-vision", type=str, default="")
    ap.add_argument("--v21-wm", type=str, default="")
    ap.add_argument("--prefix", type=str, default="golden50_v2f1_vs_teacher")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pack = np.load(PACK_PATH, allow_pickle=True)
    N = len(pack["picked_idx"])
    tgt_rgb = pack["tgt_rgb"]            # (50, 288, 512, 3) uint8
    tgt_dep = pack["tgt_dep"].astype(np.float32)  # (50, 144, 256)
    tgt_sem = pack["tgt_sem"]            # (50, 144, 256)
    tgt_risk = pack["tgt_risk"]
    hist_rgb = pack["hist_rgb"]          # (50, 8, 288, 512, 3)
    hist_act = pack["hist_act"]          # (50, 8, 16)
    tags = [str(t) for t in pack["tags"].tolist()]
    idxs = pack["picked_idx"].tolist()

    bank = np.load(os.path.join(BUNDLE, "intent_bank_clip512.npz"))
    keys = [str(k) for k in bank["keys"].tolist()]
    embs = bank["train_embs"].astype(np.float32)
    key_to_i = {k: i for i, k in enumerate(keys)}
    ivec_drive = torch.from_numpy(embs[key_to_i.get("drive_straight", 0)]).unsqueeze(0).to(device)
    ivec_walk = torch.from_numpy(embs[key_to_i.get("walk_explore", 0)]).unsqueeze(0).to(device)

    # Load trained V2 F1 Vision + WorldModel Transformer
    v2_vis = VisionV2F1Unified().to(device).eval()
    v2_vis.load_state_dict(torch.load(os.path.join(V2_DIR, "vision_v2_f1_best.pt"), map_location=device, weights_only=False)["model"], strict=True)
    v2_wm = WorldModelV2F1().to(device).eval()
    v2_wm.load_state_dict(torch.load(os.path.join(V2_DIR, "wm_v2_f1_best.pt"), map_location=device, weights_only=False)["model"], strict=True)

    has_v21 = bool(args.v21_vision and os.path.exists(args.v21_vision))
    has_v21_wm = bool(has_v21 and args.v21_wm and os.path.exists(args.v21_wm))
    v21_vis, v21_wm = None, None
    if has_v21:
        v21_vis = VisionV2_1Unified().to(device).eval()
        ck = torch.load(args.v21_vision, map_location=device, weights_only=False)
        v21_vis.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
    if has_v21_wm:
        v21_wm = WorldModelV2_1().to(device).eval()
        ckw = torch.load(args.v21_wm, map_location=device, weights_only=False)
        v21_wm.load_state_dict(ckw["model"] if "model" in ckw else ckw, strict=True)

    pw, ph = 256, 144
    rows = []
    metrics = {
        "v2_recon_psnr_288": [], "v2_recon_psnr_144": [], "v2_depth_psnr_vs_large": [],
        "v2_sem_miou": [], "v2_wm_psnr_144": [], "v2_risk_pred": [],
        "v21_recon_psnr_144": [], "v21_depth_psnr_vs_large": [],
        "v21_sem_miou": [], "v21_wm_psnr_144": [], "v21_risk_pred": [],
        "per_frame": [],
    }

    with torch.no_grad():
        for k in range(N):
            rgb_np = tgt_rgb[k]
            rgb_144 = cv2.resize(rgb_np, (256, 144), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            x = torch.from_numpy(rgb_np).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

            # --- V2 F1 Vision ---
            vo2 = v2_vis(x, run_decoder=True)
            rec2_288 = vo2["recon"][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            rec2_144 = cv2.resize(rec2_288, (256, 144), interpolation=cv2.INTER_AREA)
            dep2 = vo2["depth"][0, 0].clamp(0, 1).cpu().numpy()
            sem2 = vo2["sem_logits"][0].argmax(dim=0).cpu().numpy()

            p_rec2_288 = psnr_db(rec2_288, rgb_np.astype(np.float32) / 255.0)
            p_rec2_144 = psnr_db(rec2_144, rgb_144)
            p_dep2 = psnr_db(dep2, tgt_dep[k])
            miou2 = compute_miou(sem2, tgt_sem[k])

            # --- V2 F1 WorldModel Transformer (8 prev frames -> predict target frame k) ---
            hx = torch.from_numpy(hist_rgb[k]).permute(0, 3, 1, 2).float().to(device) / 255.0
            h_out2 = v2_vis(hx, run_decoder=False)
            z_seq2 = h_out2["z"].unsqueeze(0)  # (1, 8, C, H, W)
            a_seq = torch.from_numpy(hist_act[k]).float().unsqueeze(0).to(device)
            dt_seq = torch.tensor([[0.066 * (7 - j) for j in range(8)]], dtype=torch.float32, device=device)
            vm = torch.ones((1, 8), dtype=torch.float32, device=device)
            in_veh = bool(pack["tgt_gs"][k, 3] > 0)
            ivec = ivec_drive if in_veh else ivec_walk
            wo2 = v2_wm(z_seq2, a_seq, dt_seq, vm, ivec, torch.zeros((1, 1), device=device), torch.tensor([[0.066]], device=device))
            wm_rec2_288 = v2_vis.decoder(wo2["z_next_pred"])[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            wm_rec2_144 = cv2.resize(wm_rec2_288, (256, 144), interpolation=cv2.INTER_AREA)
            p_wm2 = psnr_db(wm_rec2_144, rgb_144)
            risk2 = float(torch.sigmoid(wo2["risk_05s_logit"][0, 0]).item())

            metrics["v2_recon_psnr_288"].append(p_rec2_288)
            metrics["v2_recon_psnr_144"].append(p_rec2_144)
            metrics["v2_depth_psnr_vs_large"].append(p_dep2)
            metrics["v2_sem_miou"].append(miou2)
            metrics["v2_wm_psnr_144"].append(p_wm2)
            metrics["v2_risk_pred"].append(risk2)

            tag_col = (255, 90, 90) if tgt_risk[k] else (255, 255, 0)
            p_gt = put_bar(cv2.resize(rgb_np, (pw, ph), interpolation=cv2.INTER_AREA), f"#{k+1:02d} {tags[k]} (f{idxs[k]})", fg=tag_col)
            p_tdep = put_bar(depth_to_rgb(tgt_dep[k]), "Teacher Depth-Large (335M)", fg=(255, 220, 140))
            p_tsem = put_bar(sem_overlay(rgb_np, tgt_sem[k]), "Teacher SegFormer-B0", fg=(180, 255, 180))
            p_r2 = put_bar((rec2_144 * 255).astype(np.uint8), f"V2 F1 Recon ({p_rec2_144:.1f} dB)", fg=(140, 220, 255))
            p_d2 = put_bar(depth_to_rgb(dep2), f"V2 F1 Depth ({p_dep2:.1f} dB)", fg=(140, 220, 255))
            p_s2 = put_bar(sem_overlay(rgb_np, sem2), f"V2 F1 SemSeg (mIoU {miou2*100:.0f}%)", fg=(140, 220, 255))
            p_w2 = put_bar((wm_rec2_144 * 255).astype(np.uint8), f"V2 WM Pred ({p_wm2:.1f}dB R={risk2*100:.0f}%)", fg=(255, 170, 120))

            row_rec = {"k": k + 1, "idx": idxs[k], "tag": tags[k], "gt_risk": int(tgt_risk[k]),
                       "v2_recon_144": round(p_rec2_144, 2), "v2_depth_vs_large": round(p_dep2, 2),
                       "v2_sem_miou": round(miou2, 3), "v2_wm_144": round(p_wm2, 2), "v2_risk": round(risk2, 3)}

            if has_v21:
                vo21 = v21_vis(x, run_decoder=True)
                rec21_144 = vo21["recon"][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
                dep21 = vo21["depth"][0, 0].clamp(0, 1).cpu().numpy()
                sem21 = vo21["sem_logits"][0].argmax(dim=0).cpu().numpy()
                p_rec21 = psnr_db(rec21_144, rgb_144)
                p_dep21 = psnr_db(dep21, tgt_dep[k])
                miou21 = compute_miou(sem21, tgt_sem[k])
                metrics["v21_recon_psnr_144"].append(p_rec21)
                metrics["v21_depth_psnr_vs_large"].append(p_dep21)
                metrics["v21_sem_miou"].append(miou21)
                p_r21 = put_bar((rec21_144 * 255).astype(np.uint8), f"V2.2 Recon ({p_rec21:.1f} dB)", fg=(90, 255, 140))
                p_d21 = put_bar(depth_to_rgb(dep21), f"V2.2 Depth ({p_dep21:.1f} dB)", fg=(90, 255, 140))
                if has_v21_wm:
                    h_out21 = v21_vis(hx, run_decoder=False)
                    z_seq21 = h_out21["z_wm"].unsqueeze(0)
                    a_causal = torch.zeros_like(a_seq)
                    a_causal[:, 1:] = a_seq[:, :-1]
                    wo21 = v21_wm(z_seq21, a_causal, dt_seq, vm, ivec, torch.zeros((1, 1), device=device), torch.tensor([[0.066]], device=device))
                    wm_rec21 = v21_vis.wm_decoder(wo21["z_next_pred"])[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
                    wm_rec21_144 = cv2.resize(wm_rec21, (256, 144), interpolation=cv2.INTER_AREA)
                    p_wm21 = psnr_db(wm_rec21_144, rgb_144)
                    risk21 = float((wo21["risk_prob_cal"] if "risk_prob_cal" in wo21 else torch.sigmoid(wo21["risk_05s_logit"]))[0, 0].item())
                    metrics["v21_wm_psnr_144"].append(p_wm21)
                    metrics["v21_risk_pred"].append(risk21)
                    p_w21 = put_bar((wm_rec21_144 * 255).astype(np.uint8), f"V2.2 WM ({p_wm21:.1f}dB R={risk21*100:.0f}%)", fg=(90, 255, 140))
                else:
                    wm_self21 = cv2.resize(vo21["wm_recon"][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy(), (256, 144), interpolation=cv2.INTER_AREA)
                    p_wm21 = psnr_db(wm_self21, rgb_144)
                    p_w21 = put_bar((wm_self21 * 255).astype(np.uint8), f"V2.2 z_wm Recon ({p_wm21:.1f}dB)", fg=(90, 255, 140))
                sep = np.full((ph, 6, 3), (220, 225, 235), dtype=np.uint8)
                # Tightly grouped layout: [GT | V2.0 Recon | V2.1 Recon] || [Teacher Depth | V2.0 Depth | V2.1 Depth] || [V2.0 WM | V2.1 WM]
                rows.append(np.concatenate([p_gt, p_r2, p_r21, sep, p_tdep, p_d2, p_d21, sep, p_w2, p_w21], axis=1))
                row_rec.update({"v21_recon_144": round(p_rec21, 2), "v21_depth_vs_large": round(p_dep21, 2), "v21_sem_miou": round(miou21, 3)})
            else:
                sep = np.full((ph, 6, 3), (220, 225, 235), dtype=np.uint8)
                rows.append(np.concatenate([p_gt, p_r2, sep, p_tdep, p_d2, sep, p_tsem, p_s2, sep, p_w2], axis=1))
            metrics["per_frame"].append(row_rec)

    # Save 5 sheets (10 frames each) with clean top group header banner
    saved = []
    for s in range(5):
        chunk = rows[s * 10 : (s + 1) * 10]
        grid = np.concatenate(chunk, axis=0)
        if has_v21:
            hdr = np.full((28, grid.shape[1], 3), (18, 22, 30), dtype=np.uint8)
            cv2.putText(hdr, "A. RGB RECON:   GT (Original)  |  V2.0 F1  |  V2.2-Final", (16, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 255, 160), 1, cv2.LINE_AA)
            cv2.putText(hdr, "B. DEPTH:   Teacher Large (335M)  |  V2.0 F1  |  V2.2-Final", (3 * pw + 22, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 120), 1, cv2.LINE_AA)
            cv2.putText(hdr, "C. WORLD MODEL:  V2.0  |  V2.2-Final", (6 * pw + 28, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 220, 255), 1, cv2.LINE_AA)
            hdr[:, 3 * pw : 3 * pw + 6] = (220, 225, 235)
            hdr[:, 6 * pw + 6 : 6 * pw + 12] = (220, 225, 235)
            grid = np.concatenate([hdr, grid], axis=0)
        out_p = os.path.join(ART_DIR, f"{args.prefix}_sheet{s+1}_of_5.jpg")
        cv2.imwrite(out_p, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        saved.append(out_p)
        print(f"Saved {out_p} {grid.shape}")

    summary = {
        "n_frames": N,
        "v2_f1": {
            "recon_psnr_144_mean": round(float(np.mean(metrics["v2_recon_psnr_144"])), 2),
            "recon_psnr_144_min": round(float(np.min(metrics["v2_recon_psnr_144"])), 2),
            "recon_psnr_144_max": round(float(np.max(metrics["v2_recon_psnr_144"])), 2),
            "recon_psnr_288_mean": round(float(np.mean(metrics["v2_recon_psnr_288"])), 2),
            "depth_psnr_vs_large_mean": round(float(np.mean(metrics["v2_depth_psnr_vs_large"])), 2),
            "depth_psnr_vs_large_min": round(float(np.min(metrics["v2_depth_psnr_vs_large"])), 2),
            "depth_psnr_vs_large_max": round(float(np.max(metrics["v2_depth_psnr_vs_large"])), 2),
            "sem_miou_mean": round(float(np.mean(metrics["v2_sem_miou"])), 4),
            "wm_transformer_psnr_144_mean": round(float(np.mean(metrics["v2_wm_psnr_144"])), 2),
            "risk05_gt_pos": int(tgt_risk.sum()),
            "risk05_pred_over_05_on_pos": int(((np.array(metrics["v2_risk_pred"]) > 0.5) & (tgt_risk == 1)).sum()),
        },
        "sheets": saved,
    }
    if has_v21:
        summary["v2_1"] = {
            "recon_psnr_144_mean": round(float(np.mean(metrics["v21_recon_psnr_144"])), 2),
            "depth_psnr_vs_large_mean": round(float(np.mean(metrics["v21_depth_psnr_vs_large"])), 2),
            "sem_miou_mean": round(float(np.mean(metrics["v21_sem_miou"])), 4),
        }
        if has_v21_wm:
            summary["v2_1"]["wm_transformer_psnr_144_mean"] = round(float(np.mean(metrics["v21_wm_psnr_144"])), 2)
            summary["v2_1"]["risk05_pred_over_05_on_pos"] = int(((np.array(metrics["v21_risk_pred"]) > 0.5) & (tgt_risk == 1)).sum())

    out_json = os.path.join(ART_DIR, f"{args.prefix}_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
