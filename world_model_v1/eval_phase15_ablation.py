#!/usr/bin/env python3
"""
Phase 1 + 1.5 論文級最終三方消融 Test 集評測 (N=1,918) + 2x3 6 格實測影片渲染器：
對比三組完全同規格 1.07M Encoder：
  - Exp A: Baseline Pure Pixel AE (凍結 Encoder + 下游 Probes)
  - Exp B: Phase 1 Unified Multi-Teacher (Pixel + CLIP + ADE20K + YOLO, 凍結 Depth Probe)
  - Exp C: Phase 1.5 Unified + Depth (從 Exp B 掛 DepthHead 以 SI + Multi-Scale Grad Loss 微調 10 輪)
並渲染 1280x720 H.264 並排視覺驗收影片 (含原圖 / AE 還原 / 8類語意 / 物件框+CLIP / 深度GT vs 學生深度預測)！
"""
import json
import math
import os
import subprocess
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from models_phase1 import ssim_loss
from models_phase1_5 import UnifiedPhase15Model
from train_phase1 import (
    decode_det_boxes,
    load_gta6_prompt_bank,
    SEM_PALETTE_BGR,
    CACHE_DIR,
    CKPT_DIR,
    RPT_DIR,
    PROMPTS_JSON,
)
from train_phase1_5_depth import MultiTeacherDepthDataset, evaluate_phase15

PROOF_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
os.makedirs(PROOF_DIR, exist_ok=True)


def render_6panel_demo(model: UnifiedPhase15Model, device: torch.device, meta: dict, prompt_bank, prompt_keys):
    """渲染 1536x720 (3x2 = 6 格) 15fps H.264 實測影片：
       上排：[1] 原圖 | [2] <0.5ms AE 還原 | [3] 8類語意分割 (天空/路/車/牆/人)
       下排：[4] Latent 物件偵測框 + CLIP | [5] 深度老師 DepthAnythingV2 | [6] 學生 DepthHead 預測
    """
    n_total = int(meta["n_frames"])
    split_id = meta["split_id"]
    domain_id = meta["domain_id"]
    source_id = meta["source_id"]
    with open(os.path.join(CACHE_DIR, "dataset_info.json")) as f:
        src_names = json.load(f)["source_names"]

    mm_img = np.memmap(os.path.join(CACHE_DIR, "frames_144x256_rgb.dat"), dtype=np.uint8, mode="r", shape=(n_total, 144, 256, 3))
    mm_clip = np.memmap(os.path.join(CACHE_DIR, "teacher_clip_512.f32"), dtype=np.float32, mode="r", shape=(n_total, 512))
    mm_dep = np.memmap(os.path.join(CACHE_DIR, "teacher_depth_36x64.f32"), dtype=np.float32, mode="r", shape=(n_total, 36, 64))

    test_84k = np.where((split_id == 2) & (domain_id == 0))[0]
    seg_list = [
        ("Driving 84K (Highway/City)", test_84k[40:115]),
        ("Driving 84K (Traffic/Turns)", test_84k[650:725]),
    ]
    for sid, sname in enumerate(src_names):
        if sid == 0:
            continue
        idxs = np.where((split_id == 2) & (source_id == sid))[0]
        if len(idxs) >= 40 and ("停車場" in sname or "步行" in sname or "偷車" in sname):
            short = "PS5 Parking Lot Walk" if "停車場" in sname else ("PS5 On-Foot Explore" if "步行" in sname else "PS5 Drive & Carjack")
            seg_list.append((short, idxs[: min(75, len(idxs))]))
        if len(seg_list) >= 4:
            break

    proof_mp4 = os.path.join(PROOF_DIR, "phase15_unified_depth_demo.mp4")
    art_mp4 = os.path.join(ARTIFACT_DIR, "phase15_unified_depth_demo.mp4")
    art_strip = os.path.join(ARTIFACT_DIR, "phase15_unified_depth_demo_strip.jpg")

    PW, PH = 512, 320
    writer = cv2.VideoWriter(proof_mp4, cv2.VideoWriter_fourcc(*"avc1"), 15.0, (PW * 3, PH * 2))
    BOX_COLS = {0: (40, 215, 255), 1: (230, 70, 245), 2: (70, 235, 110)}
    BOX_NAMES = {0: "VEH", 1: "PED", 2: "PROP"}

    strip_frames = []
    model.eval()
    with torch.no_grad():
        for seg_title, idxs in seg_list:
            mid = len(idxs) // 2
            for pos, gi in enumerate(idxs):
                rgb = np.array(mm_img[gi], copy=True)
                x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
                out = model(x, run_decoder=True, run_downstream=True)

                rec_t = out["recon"]
                mse = float(((rec_t - x) ** 2).mean().item())
                psnr = 10.0 * math.log10(1.0 / max(1e-8, mse))
                ssim_v = float((1.0 - ssim_loss(rec_t, x)).item())

                orig_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                rec_bgr = cv2.cvtColor((rec_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

                sem_p = out["sem_logits"].squeeze(0).argmax(dim=0).cpu().numpy()
                sem_blend = cv2.addWeighted(orig_bgr, 0.35, cv2.resize(SEM_PALETTE_BGR[sem_p], (256, 144), interpolation=cv2.INTER_NEAREST), 0.65, 0)

                gt_d = np.array(mm_dep[gi], copy=True)
                pr_d = out["depth"].squeeze(0).squeeze(0).cpu().numpy()
                dep_r = float(np.corrcoef(gt_d.reshape(-1), pr_d.reshape(-1))[0, 1]) if np.std(pr_d) > 1e-5 else 0.0
                dep_l1 = float(np.mean(np.abs(gt_d - pr_d)))
                gt_dcm = cv2.applyColorMap((gt_d * 255).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                pr_dcm = cv2.applyColorMap((pr_d * 255).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

                p1 = cv2.resize(orig_bgr, (PW, PH), interpolation=cv2.INTER_LINEAR)
                p2 = cv2.resize(rec_bgr, (PW, PH), interpolation=cv2.INTER_LINEAR)
                p3 = cv2.resize(sem_blend, (PW, PH), interpolation=cv2.INTER_LINEAR)
                p4 = p1.copy()
                p5 = cv2.resize(gt_dcm, (PW, PH), interpolation=cv2.INTER_LINEAR)
                p6 = cv2.resize(pr_dcm, (PW, PH), interpolation=cv2.INTER_LINEAR)

                p_hm = torch.sigmoid(out["det_hm_logits"].squeeze(0)).cpu().numpy()
                p_wh = out["det_wh"].squeeze(0).cpu().numpy()
                boxes = decode_det_boxes(p_hm, p_wh, conf_th=0.35)
                for cls_c, x1, y1, x2, y2, sc in boxes:
                    pt1, pt2 = (int(x1 * PW), int(y1 * PH)), (int(x2 * PW), int(y2 * PH))
                    cv2.rectangle(p4, pt1, pt2, BOX_COLS[cls_c], 2)
                    cv2.rectangle(p4, (pt1[0], max(28, pt1[1] - 16)), (min(PW, pt1[0] + 82), max(28, pt1[1])), (15, 18, 24), -1)
                    cv2.putText(p4, f"{BOX_NAMES[cls_c]} {sc:.2f}", (pt1[0] + 2, max(40, pt1[1] - 3)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.40, BOX_COLS[cls_c], 1, cv2.LINE_AA)

                p_clip = out["clip"]
                t_clip = torch.from_numpy(np.array(mm_clip[gi], copy=True)).unsqueeze(0).to(device)
                cos_sim = float((p_clip * t_clip).sum().item())
                top_txt = ""
                if prompt_bank is not None and len(prompt_keys) > 0:
                    top1 = int((p_clip @ prompt_bank.t()).squeeze(0).argmax().item())
                    top_txt = f"CLIP:{prompt_keys[top1]} ({cos_sim:.2f})"

                for panel, lbl in [
                    (p1, f"[1] Orig Test | {seg_title}"),
                    (p2, f"[2] <0.6ms AE Recon | PSNR:{psnr:.1f}dB SSIM:{ssim_v:.3f}"),
                    (p3, "[3] Latent SemSeg | Sky/Road/Veh/Wall/Ped"),
                    (p4, f"[4] Latent Det ({len(boxes)}) | {top_txt}"),
                    (p5, "[5] Depth Teacher (DepthAnythingV2 P5-P95)"),
                    (p6, f"[6] Student DepthHead | r={dep_r:.3f} L1={dep_l1:.3f}"),
                ]:
                    cv2.rectangle(panel, (0, 0), (PW, 28), (14, 16, 22), -1)
                    cv2.putText(panel, lbl, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (238, 244, 252), 1, cv2.LINE_AA)

                frame = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
                writer.write(frame)
                if pos == mid:
                    strip_frames.append(cv2.resize(frame, (1152, 480), interpolation=cv2.INTER_AREA))

    writer.release()
    subprocess.run(["cp", proof_mp4, art_mp4], check=True)
    if len(strip_frames) >= 2:
        grid = np.vstack(strip_frames[:4])
        cv2.imwrite(art_strip, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"[demo6] Video ready: {proof_mp4}\n[demo6] Strip ready: {art_strip}", flush=True)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = dict(np.load(os.path.join(CACHE_DIR, "meta.npz")))
    n_total = int(meta["n_frames"])
    split_id, domain_id = meta["split_id"], meta["domain_id"]

    loaders = {
        "test_all": DataLoader(MultiTeacherDepthDataset(np.where(split_id == 2)[0], n_total, is_train=False), batch_size=64, shuffle=False, num_workers=2),
        "test_84k_driving": DataLoader(MultiTeacherDepthDataset(np.where((split_id == 2) & (domain_id == 0))[0], n_total, is_train=False), batch_size=64, shuffle=False, num_workers=2),
        "test_ps5_multi": DataLoader(MultiTeacherDepthDataset(np.where((split_id == 2) & (domain_id == 1))[0], n_total, is_train=False), batch_size=64, shuffle=False, num_workers=2),
    }

    prompt_bank, prompt_keys = load_gta6_prompt_bank(device)
    ckpts = {
        "exp_a_baseline": os.path.join(CKPT_DIR, "phase15_probe_baseline_best.pt"),
        "exp_b_unified": os.path.join(CKPT_DIR, "phase15_probe_unified_best.pt"),
        "exp_c_depth": os.path.join(CKPT_DIR, "phase15_exp_c_depth_best.pt"),
    }

    results = {}
    exp_c_model = None
    for name, cpath in ckpts.items():
        if not os.path.exists(cpath):
            print(f"[WARN] Missing {cpath}, skipping {name}")
            continue
        ck = torch.load(cpath, map_location=device, weights_only=False)
        model = UnifiedPhase15Model().to(device)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        results[name] = {}
        for sname, loader in loaders.items():
            m = evaluate_phase15(model, loader, device, prompt_bank)
            results[name][sname] = m
            print(
                f"[{name:14s} | {sname:16s}] PSNR={m['psnr']:.2f}dB SSIM={m['ssim']:.4f} | "
                f"CLIP={m['clip_cos']:.4f} (ZS@1={m['clip_zs_top1']*100:.1f}%) | "
                f"mIoU={m['sem_miou']:.4f} (Sky={m['sem_per_class']['Sky']:.3f} Road={m['sem_per_class']['Road']:.3f} Veh={m['sem_per_class']['Vehicle']:.3f}) | "
                f"VehF1={m['veh_f1']:.4f} | Depth r={m['depth_corr']:.4f} L1={m['depth_l1']:.4f} Acc10={m['depth_acc10']*100:.1f}%",
                flush=True,
            )
        if name == "exp_c_depth":
            exp_c_model = model

    out_json = os.path.join(RPT_DIR, "phase15_3way_ablation_test.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval15] Saved 3-way ablation Test results: {out_json}", flush=True)

    if exp_c_model is not None:
        render_6panel_demo(exp_c_model, device, meta, prompt_bank, prompt_keys)


if __name__ == "__main__":
    main()
