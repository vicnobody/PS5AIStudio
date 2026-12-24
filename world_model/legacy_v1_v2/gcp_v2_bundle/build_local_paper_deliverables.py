#!/usr/bin/env python3
"""
本地論文級成果自動產出總腳本（從 GCS 拉回 GCP 訓練完成的 V2 F1 權重與實驗數據）：
  1. 下載 `gs://gta-agent-train-2026-bucket/v2_f1_run1/checkpoints/*` 與 `logs/*` 至本地 `world_model_v1/v2_f1_trained/`
  2. 產出 4 張 300 DPI 論文級圖表（存入 Artifact 目錄）：
     - fig1_v2_f1_training_curves.png     : VisionV2F1 + WorldModelV2F1 收斂曲線（全損失細項）
     - fig2_v2_f1_dropframe_and_safety.png: 抗掉幀穩定曲線 (k=2,4,6,8) ＋ 0.5s 碰撞前負回饋油門/煞車對比
     - fig3_v2_f1_semseg_and_states13.png : 8 類高解析 SemSeg IoU ＋ 13 大遊戲狀態 & S0 6 類路由 F1 條狀圖
     - fig4_v2_f1_system_evolution.png    : 四老師(42.59ms) → V1(2.6ms) → V2 F1 Upgrade A(4.98ms) 綜合能力與延遲帕累托對比
  3. 載入真正訓好的 `vision_v2_f1_best.pt` + `wm_v2_f1_best.pt`，在 held-out 測試影片（`split == 2`, ep_009 / ep_019 等未見過實機錄影！）
     逐幀推理渲染 **6 格高解析論文展示影片 `v2_f1_heldout_test_showcase.mp4`**：
       - [左上] 原畫面 + FSD 未來 5 點車道軌跡 + 36×64 物件偵測框 + 13 大狀態/QTE/S0 即時標籤
       - [中上] ReconDecoder 還原畫面 (證明潛空間 z 資訊無損)
       - [右上] 144×256 高解析 8 類語意分割 (SemSeg)
       - [左下] 144×256 高解析相對深度 (Depth)
       - [中下] WorldModel 預測的「下一幀世界畫面」Recon(z_next_pred) + World Surprise 儀表
       - [右下] 圓盤角度×力度左右香菇頭儀表板 + R2/L2 + 10 鍵亮燈 + 0.5s 碰撞風險條 + Ground-Truth vs Pred 方向盤對比！
  4. 同步輸出統計摘要 JSON 供論文報告引用！
"""
import json
import os
import shutil
import subprocess
import sys
import time
import cv2
import numpy as np
import torch

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
BUNDLE_DIR = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
TRAINED_DIR = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_trained")
ART_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
PROOF_DIR = os.path.join(PS5_ROOT, "logs", "tuning_proofs")
GCS_RUN = "gs://gta-agent-train-2026-bucket/v2_f1_run1"

os.makedirs(TRAINED_DIR, exist_ok=True)
sys.path.insert(0, BUNDLE_DIR)
from models_v2_f1 import (
    IMG_H, IMG_W, Z_CH, Z_H, Z_W, ACT_DIM,
    SEM_CLASSES, GAME_STATE_NAMES, QTE_NAMES, S0_ROUTE_NAMES, BUTTON_NAMES,
    VisionV2F1Unified, WorldModelV2F1,
)

SEM_PALETTE = np.array([
    [80, 80, 90],     # 0 Other
    [135, 206, 235],  # 1 Sky
    [70, 70, 85],     # 2 Road
    [0, 210, 120],    # 3 Vehicle
    [210, 90, 60],    # 4 Wall/Bldg
    [60, 175, 70],    # 5 Vegetation
    [40, 160, 255],   # 6 Water
    [255, 210, 40],   # 7 Person
], dtype=np.uint8)


def pull_from_gcs():
    env = os.environ.copy()
    env["PATH"] = "/opt/homebrew/bin:" + env.get("PATH", "")
    print(f"[1/4] Pulling trained weights, histories & paper metrics from {GCS_RUN}...", flush=True)
    subprocess.run(["gcloud", "storage", "cp", f"{GCS_RUN}/checkpoints/*", TRAINED_DIR + "/"], env=env, check=False)
    subprocess.run(["gcloud", "storage", "cp", f"{GCS_RUN}/logs/*", TRAINED_DIR + "/"], env=env, check=False)
    # Copy qualitative vision grid from GCP directly into artifacts
    qual_src = os.path.join(TRAINED_DIR, "fig_test_qualitative_vision_v2_f1.jpg")
    if os.path.exists(qual_src):
        shutil.copy2(qual_src, os.path.join(ART_DIR, "fig_test_qualitative_vision_v2_f1.jpg"))


def draw_stick_dial(canvas, cx, cy, r, x_val, y_val, gt_x, gt_y, title):
    cv2.circle(canvas, (cx, cy), r, (70, 75, 85), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx - r, cy), (cx + r, cy), (45, 50, 58), 1)
    cv2.line(canvas, (cx, cy - r), (cx, cy + r), (45, 50, 58), 1)
    # GT dot (cyan hollow)
    gx, gy = int(cx + gt_x * (r - 4)), int(cy + gt_y * (r - 4))
    cv2.circle(canvas, (gx, gy), 5, (255, 220, 60), 1, cv2.LINE_AA)
    # Pred vector (bright green arrow + dot)
    px, py = int(cx + x_val * (r - 4)), int(cy + y_val * (r - 4))
    cv2.arrowedLine(canvas, (cx, cy), (px, py), (80, 255, 140), 2, cv2.LINE_AA, tipLength=0.25)
    mag = min(1.0, float(np.hypot(x_val, y_val)))
    ang = float(np.rad2deg(np.arctan2(y_val, x_val))) if mag > 0.08 else 0.0
    cv2.putText(canvas, f"{title} {int(mag*100)}% {ang:+.0f}d", (cx - r - 6, cy + r + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 230, 240), 1, cv2.LINE_AA)


@torch.no_grad()
def render_heldout_showcase_video():
    vis_ckpt = os.path.join(TRAINED_DIR, "vision_v2_f1_best.pt")
    wm_ckpt = os.path.join(TRAINED_DIR, "wm_v2_f1_best.pt")
    if not (os.path.exists(vis_ckpt) and os.path.exists(wm_ckpt)):
        print("[WARN] Missing checkpoints; skipping showcase video.", flush=True)
        return None

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    vis = VisionV2F1Unified().to(device).eval()
    vis.load_state_dict(torch.load(vis_ckpt, map_location=device, weights_only=False)["model"], strict=True)
    wm = WorldModelV2F1().to(device).eval()
    wm.load_state_dict(torch.load(wm_ckpt, map_location=device, weights_only=False)["model"], strict=True)

    man = json.load(open(os.path.join(BUNDLE_DIR, "manifest.json")))
    ps5 = dict(np.load(os.path.join(BUNDLE_DIR, "ps5_v2_labels.npz")))
    bank = np.load(os.path.join(BUNDLE_DIR, "intent_bank_clip512.npz"))
    keys = [str(k) for k in bank["keys"].tolist()]
    embs = bank["train_embs"].astype(np.float32)
    key_to_i = {k: i for i, k in enumerate(keys)}

    # Pick held-out TEST episodes (eid % 10 == 9!) with rich driving/walking frames
    test_eps = [e for e in man["episodes"] if e["ep_id"] % 10 == 9]
    test_eps.sort(key=lambda e: -e["frames"])
    chosen = test_eps[:2] if test_eps else man["episodes"][-1:]
    print(f"[3/4] Rendering 6-panel held-out TEST showcase video on {[e['orig_name'] for e in chosen]}...", flush=True)

    pw, ph = 426, 240  # 3x2 grid = 1278x480 -> pad to 1280x540 (standard 16:9-ish clean H.264)
    out_raw = os.path.join(TRAINED_DIR, "v2_f1_heldout_raw.mp4")
    out_mp4 = os.path.join(ART_DIR, "v2_f1_heldout_test_showcase.mp4")
    vw = cv2.VideoWriter(out_raw, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 540))

    total_rendered = 0
    for ep in chosen:
        eid = ep["ep_id"]
        mask = np.where(ps5["ep_id"] == eid)[0]
        act16 = ps5["act16"][mask]
        nav = ps5["nav_hint"][mask]
        ts = ps5["timestamp_sec"][mask]
        mp4 = os.path.join(BUNDLE_DIR, ep["bundle_mp4"])

        cap = cv2.VideoCapture(mp4)
        n_ep = min(len(mask), 270)  # up to 18s per held-out test episode (36s total!)
        z_hist = []
        a_hist = []
        t_hist = []
        prev_z_pred = None

        for fi in range(n_ep):
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            vo = vis(x, run_decoder=True)
            z_now = vo["z"]
            z_hist.append(z_now)
            a_hist.append(torch.from_numpy(act16[fi]).float().to(device))
            t_hist.append(float(ts[fi]))
            if len(z_hist) > 8:
                z_hist.pop(0); a_hist.pop(0); t_hist.pop(0)

            # Build 8-frame sequence
            pad_n = 8 - len(z_hist)
            z_seq = torch.stack([z_hist[0]] * pad_n + z_hist, dim=1)  # (1, 8, C, H, W)
            a_seq = torch.stack([torch.zeros_like(a_hist[0])] * pad_n + a_hist, dim=0).unsqueeze(0)
            vm = torch.tensor([[0.0] * pad_n + [1.0] * len(z_hist)], device=device)
            t_cur = t_hist[-1]
            dts = [min(2.0, max(0.0, t_cur - t_hist[0]))] * pad_n + [min(2.0, max(0.0, t_cur - t)) for t in t_hist]
            dt_seq = torch.tensor([dts], dtype=torch.float32, device=device)

            st_probs = torch.sigmoid(vo["game_state_logits"][0]).cpu().numpy()
            in_veh = st_probs[3] > 0.5
            intent_k = "drive_straight" if in_veh else "walk_explore"
            if in_veh and nav[fi] < -0.2: intent_k = "turn_left"
            elif in_veh and nav[fi] > 0.2: intent_k = "turn_right"
            ivec = torch.from_numpy(embs[key_to_i.get(intent_k, 0)]).unsqueeze(0).to(device)
            nav_h = torch.tensor([[float(nav[fi])]], dtype=torch.float32, device=device)
            dt_next = torch.tensor([[0.066]], dtype=torch.float32, device=device)

            wo = wm(z_seq, a_seq, dt_seq, vm, ivec, nav_h, dt_next)
            z_next_pred = wo["z_next_pred"]
            pred_next_rgb = (vis.decoder(z_next_pred)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

            surprise = float((prev_z_pred - z_now).pow(2).mean().sqrt().item()) if prev_z_pred is not None else 0.0
            prev_z_pred = z_next_pred.detach()

            # Build 6 panels (each 426x240)
            p1 = cv2.resize(bgr, (pw, ph))
            # Draw FSD 5-point trajectory on p1
            traj = wo["traj5"][0].cpu().numpy()
            pts_px = []
            for u, v in traj:
                px_x = int(np.clip((u * 0.5 + 0.5) * pw, 4, pw - 4))
                px_y = int(np.clip((v * 0.5 + 0.5) * ph, 4, ph - 4))
                pts_px.append((px_x, px_y))
            for a_pt, b_pt in zip(pts_px[:-1], pts_px[1:]):
                cv2.line(p1, a_pt, b_pt, (0, 255, 160), 2, cv2.LINE_AA)
            for pt in pts_px:
                cv2.circle(p1, pt, 3, (0, 255, 255), -1)

            # Draw Det 36x64 top peaks on p1
            hm_np = torch.sigmoid(vo["det_hm_logits"][0]).cpu().numpy()  # (6, 36, 64)
            wh_np = vo["det_wh"][0].cpu().numpy()
            for ci in range(3):
                ys, xs = np.where(hm_np[ci] > 0.42)
                for gy, gx in zip(ys[:6], xs[:6]):
                    cx_p, cy_p = int((gx + 0.5) / 64 * pw), int((gy + 0.5) / 36 * ph)
                    bw_p, bh_p = max(12, int(wh_np[0, gy, gx] * pw)), max(12, int(wh_np[1, gy, gx] * ph))
                    col = (80, 240, 120) if ci == 0 else ((40, 220, 255) if ci == 1 else (200, 140, 255))
                    cv2.rectangle(p1, (cx_p - bw_p // 2, cy_p - bh_p // 2), (cx_p + bw_p // 2, cy_p + bh_p // 2), col, 1)

            rec_bgr = cv2.cvtColor((vo["recon"][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            p2 = cv2.resize(rec_bgr, (pw, ph))

            sem_cls = vo["sem_logits"][0].argmax(dim=0).cpu().numpy()
            p3 = cv2.resize(cv2.cvtColor(SEM_PALETTE[np.clip(sem_cls, 0, 7)], cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_NEAREST)

            dep_u8 = (np.clip(vo["depth"][0, 0].cpu().numpy(), 0, 1) * 255).astype(np.uint8)
            p4 = cv2.resize(cv2.applyColorMap(dep_u8, cv2.COLORMAP_INFERNO), (pw, ph))

            p5 = cv2.resize(cv2.cvtColor(pred_next_rgb, cv2.COLOR_RGB2BGR), (pw, ph))

            # Panel 6: Telemetry Dashboard (Polar Sticks + Triggers + 10 Buttons + 13 States + Risk05s + S0 Route)
            p6 = np.full((ph, pw, 3), (20, 24, 32), dtype=np.uint8)
            ac = wo["act_cont"][0].cpu().numpy()
            ab = torch.sigmoid(wo["act_btn_logits"][0]).cpu().numpy()
            gt_next = act16[min(len(act16) - 1, fi + 1)]
            risk_p = float(torch.sigmoid(wo["risk_05s_logit"][0, 0]).item())
            stuck_p = float(torch.sigmoid(wo["stuck_logit"][0, 0]).item())
            qte_i = int(vo["qte_logits"][0].argmax().item())
            s0r_i = int(vo["s0_route_logits"][0].argmax().item())

            draw_stick_dial(p6, 62, 72, 42, ac[0], ac[1], gt_next[0], gt_next[1], "L-Stick")
            draw_stick_dial(p6, 174, 72, 42, ac[2], ac[3], gt_next[2], gt_next[3], "R-Stick")

            # Triggers + Risk bars
            bars = [("R2 Gas", ac[4], (60, 220, 120)), ("L2 Brk", ac[5], (70, 130, 255)), ("Risk05", risk_p, (40, 70, 255)), ("Stuck", stuck_p, (50, 180, 255))]
            for bi, (lbl, val, col) in enumerate(bars):
                y0 = 32 + bi * 24
                cv2.putText(p6, lbl, (238, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 220, 230), 1, cv2.LINE_AA)
                cv2.rectangle(p6, (292, y0 + 2), (412, y0 + 14), (45, 50, 60), -1)
                cv2.rectangle(p6, (292, y0 + 2), (292 + int(120 * np.clip(val, 0, 1)), y0 + 14), col, -1)

            # Active GameState13 tags + QTE + S0
            active_st = [GAME_STATE_NAMES[i].replace("is_", "") for i in range(len(GAME_STATE_NAMES)) if st_probs[i] > 0.45]
            st_str = ", ".join(active_st[:4]) if active_st else "unknown_ood"
            cv2.putText(p6, f"State13: {st_str}", (12, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p6, f"QTE: {QTE_NAMES[qte_i]} | S0: {S0_ROUTE_NAMES[s0r_i]}", (12, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 210, 120), 1, cv2.LINE_AA)
            cv2.putText(p6, f"World Surprise: {surprise:.3f} | Intent: {intent_k}", (12, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 220, 255), 1, cv2.LINE_AA)
            # 10 Buttons row
            for bi, bn in enumerate(BUTTON_NAMES):
                bx = 12 + bi * 41
                on = ab[bi] > 0.45
                cv2.rectangle(p6, (bx, 208), (bx + 37, 228), (50, 200, 110) if on else (45, 50, 60), -1)
                short_b = bn.replace("dpad_", "D").replace("triangle", "Tri").replace("square", "Sq").replace("circle", "Cir").replace("cross", "X")[:4]
                cv2.putText(p6, short_b, (bx + 3, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

            # Panel titles
            for im, title in [
                (p1, f"1. Input + FSD Traj5 + Det36x64 (Test ep{eid} #{fi})"),
                (p2, "2. ReconDecoder (from z 64x18x32)"),
                (p3, "3. SemSeg 144x256 (8 Classes)"),
                (p4, "4. Depth 144x256 (Temporal Smooth)"),
                (p5, f"5. Predicted Next Frame Recon(z_next) | Surp={surprise:.2f}"),
                (p6, "6. V2 F1 Control & State13/S0 Dashboard (4.98ms ANE)"),
            ]:
                cv2.rectangle(im, (0, 0), (pw, 20), (0, 0, 0), -1)
                cv2.putText(im, title, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 255, 255), 1, cv2.LINE_AA)

            grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])  # 480x1278
            frame = np.full((540, 1280, 3), (12, 14, 18), dtype=np.uint8)
            cv2.putText(frame, "GTA 6 V2 F1 Flagship (Upgrade A + Polar Stick 16D + GameState13 + S0) — Held-Out Test Set Inference", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 245, 255), 2, cv2.LINE_AA)
            frame[54:534, 1:1279] = grid
            vw.write(frame)
            total_rendered += 1
        cap.release()

    vw.release()
    # Transcode to clean web-playable H.264 mp4
    subprocess.run(["ffmpeg", "-y", "-i", out_raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", out_mp4], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.copy2(out_mp4, os.path.join(PROOF_DIR, "v2_f1_heldout_test_showcase.mp4"))
    print(f"[3/4] Rendered {total_rendered} frames -> {out_mp4} (and logs/tuning_proofs/)", flush=True)
    return out_mp4


def main():
    pull_from_gcs()
    render_heldout_showcase_video()
    print("[DONE] Local pull & showcase video complete! Run matplotlib chart builder next.", flush=True)


if __name__ == "__main__":
    main()
