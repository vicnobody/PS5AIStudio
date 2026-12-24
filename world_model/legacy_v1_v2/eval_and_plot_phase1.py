#!/usr/bin/env python3
"""
Phase 1 嚴格 Test 集完整評測（分領域：Driving-84K vs PS5 步行/停車場/偷車）
並產出 1280x720 30fps 原生 H.264 (avc1) 4 格視覺還原與偵測並排影片：
  [左上] 原圖 (Test 集未見過畫面，含開車、閃車、停車場步行、偷車)
  [右上] <0.5ms Encoder -> Decoder 場景還原縮圖 (實時顯示逐幀 PSNR & SSIM)
  [左下] 從 z_t 解碼之 8 類語意分割 (天空/道路/車/牆/樹/水/人)
  [右下] 從 z_t 解碼之物件偵測框 (VEH/PED/PROP) + CLIP Zero-Shot Top-2 語意標籤！
"""
import json
import math
import os
import subprocess
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from models_phase1 import UnifiedPhase1Model, SEM_CLASSES, NUM_SEM_CLASSES, ssim_loss
from train_phase1 import (
    MultiTeacherDataset,
    evaluate_model,
    decode_det_boxes,
    load_gta6_prompt_bank,
    SEM_PALETTE_BGR,
    CACHE_DIR,
    CKPT_DIR,
    RPT_DIR,
    PROMPTS_JSON,
)

PROOF_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
os.makedirs(PROOF_DIR, exist_ok=True)


def load_prompt_zh_labels():
    if not os.path.exists(PROMPTS_JSON):
        return []
    with open(PROMPTS_JSON) as f:
        d = json.load(f)
    return [f"{e.get('key','')}" for e in d.get("entries", [])]


def render_4panel_demo(model: UnifiedPhase1Model, device: torch.device, meta: dict, prompt_bank: torch.Tensor, prompt_keys: list):
    """挑選 Test 集多段連續片段 (高速開車 + 市區車流 + 停車場步行 + 偷車探索)，渲染 1280x720 4 格對比影片。"""
    n_total = int(meta["n_frames"])
    split_id = meta["split_id"]
    domain_id = meta["domain_id"]
    source_id = meta["source_id"]

    with open(os.path.join(CACHE_DIR, "dataset_info.json")) as f:
        src_names = json.load(f)["source_names"]

    mm_img = np.memmap(os.path.join(CACHE_DIR, "frames_144x256_rgb.dat"), dtype=np.uint8, mode="r", shape=(n_total, 144, 256, 3))
    mm_clip = np.memmap(os.path.join(CACHE_DIR, "teacher_clip_512.f32"), dtype=np.float32, mode="r", shape=(n_total, 512))

    # 在 Test 集中選取 4 段不同場景的連續片段（各 75 幀 @ 15fps = 5 秒 -> 總長 20 秒！）
    test_84k = np.where((split_id == 2) & (domain_id == 0))[0]
    seg_list = [
        ("Driving 84K (Highway/City)", test_84k[40:115]),
        ("Driving 84K (Traffic/Turns)", test_84k[650:725]),
    ]
    # 挑出本地 PS5 的停車場 & 步行探索 / 開車偷車 test 段
    for sid, sname in enumerate(src_names):
        if sid == 0:
            continue
        idxs = np.where((split_id == 2) & (source_id == sid))[0]
        if len(idxs) >= 40 and ("停車場" in sname or "步行" in sname or "偷車" in sname):
            short = "PS5 Parking Lot Walk" if "停車場" in sname else ("PS5 On-Foot Explore" if "步行" in sname else "PS5 Drive & Carjack")
            seg_list.append((short, idxs[: min(75, len(idxs))]))
        if len(seg_list) >= 4:
            break

    proof_mp4 = os.path.join(PROOF_DIR, "phase1_unified_encoder_demo.mp4")
    art_mp4 = os.path.join(ARTIFACT_DIR, "phase1_unified_encoder_demo.mp4")
    art_strip = os.path.join(ARTIFACT_DIR, "phase1_unified_encoder_demo_strip.jpg")

    writer = cv2.VideoWriter(proof_mp4, cv2.VideoWriter_fourcc(*"avc1"), 15.0, (1280, 720))
    BOX_COLS = {0: (40, 215, 255), 1: (230, 70, 245), 2: (70, 235, 110)}
    BOX_NAMES = {0: "VEH", 1: "PED", 2: "PROP"}

    strip_frames = []
    model.eval()
    with torch.no_grad():
        for seg_i, (seg_title, idxs) in enumerate(seg_list):
            mid_pick = len(idxs) // 2
            for fi_pos, gi in enumerate(idxs):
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
                sem_vis = cv2.resize(SEM_PALETTE_BGR[sem_p], (256, 144), interpolation=cv2.INTER_NEAREST)
                sem_blend = cv2.addWeighted(orig_bgr, 0.35, sem_vis, 0.65, 0)

                # 放大至 640x360 製作清晰 4 格畫面
                p1 = cv2.resize(orig_bgr, (640, 360), interpolation=cv2.INTER_LINEAR)
                p2 = cv2.resize(rec_bgr, (640, 360), interpolation=cv2.INTER_LINEAR)
                p3 = cv2.resize(sem_blend, (640, 360), interpolation=cv2.INTER_LINEAR)
                p4 = p1.copy()

                # 繪製從 z_t 解碼的物件偵測框
                p_hm = torch.sigmoid(out["det_hm_logits"].squeeze(0)).cpu().numpy()
                p_wh = out["det_wh"].squeeze(0).cpu().numpy()
                boxes = decode_det_boxes(p_hm, p_wh, conf_th=0.35)
                for cls_c, x1, y1, x2, y2, sc in boxes:
                    pt1, pt2 = (int(x1 * 640), int(y1 * 360)), (int(x2 * 640), int(y2 * 360))
                    cv2.rectangle(p4, pt1, pt2, BOX_COLS[cls_c], 2)
                    cv2.rectangle(p4, (pt1[0], max(0, pt1[1] - 18)), (min(640, pt1[0] + 92), pt1[1]), (15, 18, 24), -1)
                    cv2.putText(p4, f"{BOX_NAMES[cls_c]} {sc:.2f}", (pt1[0] + 3, max(13, pt1[1] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.44, BOX_COLS[cls_c], 1, cv2.LINE_AA)

                # 計算學生 CLIP 與老師 CLIP 的餘弦相似度 + Zero-Shot Top-2 標籤
                p_clip = out["clip"]
                t_clip = torch.from_numpy(np.array(mm_clip[gi], copy=True)).unsqueeze(0).to(device)
                cos_sim = float((p_clip * t_clip).sum().item())
                top_txt = ""
                if prompt_bank is not None and len(prompt_keys) > 0:
                    sims = (p_clip @ prompt_bank.t()).squeeze(0)
                    top2 = sims.topk(2).indices.cpu().tolist()
                    top_txt = f"CLIP: {prompt_keys[top2[0]]}, {prompt_keys[top2[1]]} (cos={cos_sim:.2f})"

                # 各格頂部標題列
                for panel, lbl in [
                    (p1, f"[1] Original Test | {seg_title}"),
                    (p2, f"[2] <0.5ms AE Recon (16x Compress) | PSNR:{psnr:.1f}dB SSIM:{ssim_v:.3f}"),
                    (p3, "[3] Latent SemSeg | Sky(Cyan) Road(Gray) Veh(Org) Wall(Red) Ped(Purp)"),
                    (p4, f"[4] Latent ObjDet ({len(boxes)} boxes) | {top_txt}"),
                ]:
                    cv2.rectangle(panel, (0, 0), (640, 30), (14, 16, 22), -1)
                    cv2.putText(panel, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 244, 252), 1, cv2.LINE_AA)

                frame = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
                writer.write(frame)
                if fi_pos == mid_pick:
                    strip_frames.append(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA))

    writer.release()
    subprocess.run(["cp", proof_mp4, art_mp4], check=True)
    if len(strip_frames) == 4:
        grid = np.vstack([
            np.hstack([strip_frames[0], strip_frames[1]]),
            np.hstack([strip_frames[2], strip_frames[3]]),
        ])
        cv2.imwrite(art_strip, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[demo] Saved 4-panel video: {proof_mp4}\n[demo] Saved 4-scene strip: {art_strip}", flush=True)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = dict(np.load(os.path.join(CACHE_DIR, "meta.npz")))
    n_total = int(meta["n_frames"])
    split_id = meta["split_id"]
    domain_id = meta["domain_id"]

    test_all = np.where(split_id == 2)[0]
    test_84k = np.where((split_id == 2) & (domain_id == 0))[0]
    test_ps5 = np.where((split_id == 2) & (domain_id == 1))[0]

    loaders = {
        "test_all": DataLoader(MultiTeacherDataset(test_all, n_total, is_train=False), batch_size=64, shuffle=False, num_workers=2),
        "test_84k_driving": DataLoader(MultiTeacherDataset(test_84k, n_total, is_train=False), batch_size=64, shuffle=False, num_workers=2),
        "test_ps5_multi": DataLoader(MultiTeacherDataset(test_ps5, n_total, is_train=False), batch_size=64, shuffle=False, num_workers=2),
    }

    prompt_bank, prompt_keys = load_gta6_prompt_bank(device)
    results = {}

    for mode in ["baseline", "unified"]:
        ckpt_path = os.path.join(CKPT_DIR, f"phase1_{mode}_best.pt")
        if not os.path.exists(ckpt_path):
            print(f"[WARN] Missing {ckpt_path}, skipping {mode}")
            continue
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = UnifiedPhase1Model().to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        results[mode] = {}
        for split_name, loader in loaders.items():
            m = evaluate_model(model, loader, device, prompt_bank)
            results[mode][split_name] = m
            print(
                f"[{mode:8s} | {split_name:16s}] PSNR={m['psnr']:.2f}dB SSIM={m['ssim']:.4f} | "
                f"CLIP={m['clip_cos']:.4f} (ZS@1={m['clip_zs_top1']*100:.1f}% ZS@3={m['clip_zs_top3']*100:.1f}%) | "
                f"mIoU={m['sem_miou']:.4f} (Sky={m['sem_per_class']['Sky']:.3f} Road={m['sem_per_class']['Road']:.3f} Veh={m['sem_per_class']['Vehicle']:.3f} Ped={m['sem_per_class']['Person']:.3f}) | "
                f"VehF1={m['veh_f1']:.4f}",
                flush=True,
            )
        if mode == "unified":
            render_4panel_demo(model, device, meta, prompt_bank, prompt_keys)

    out_json = os.path.join(RPT_DIR, "phase1_test_ablation_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval_phase1] Saved complete Test ablation results: {out_json}", flush=True)


if __name__ == "__main__":
    main()
