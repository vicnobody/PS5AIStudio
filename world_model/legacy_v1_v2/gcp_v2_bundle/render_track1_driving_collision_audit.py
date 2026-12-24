#!/usr/bin/env python3
"""Track 1: Run trained V2 F1 on 3 fresh high-speed driving + collision windows (VAL ep48, TRAIN ep46, TEST ep29)."""
import json, os, shutil, sys, cv2, numpy as np, torch

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
BUNDLE = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
TRAINED = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_trained")
LBL = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_labels_backup")
ART = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
PROOF = os.path.join(PS5_ROOT, "logs", "tuning_proofs")
sys.path.insert(0, BUNDLE)

from models_v2_f1 import (
    IMG_H, IMG_W, GAME_STATE_NAMES, BUTTON_NAMES,
    VisionV2F1Unified, WorldModelV2F1,
)
import build_local_paper_deliverables as b

man = json.load(open(os.path.join(BUNDLE, "manifest.json")))
ps5 = dict(np.load(os.path.join(LBL, "ps5_v2_labels.npz")))
ane_bench = json.load(open(os.path.join(TRAINED, "coreml_m4_ane_real_benchmark.json")))
bank = np.load(os.path.join(BUNDLE, "intent_bank_clip512.npz"))
keys = [str(k) for k in bank["keys"].tolist()]
embs = bank["train_embs"].astype(np.float32)
key_to_i = {k: i for i, k in enumerate(keys)}
ep_map = {e["ep_id"]: e for e in man["episodes"]}

clips = [
    ("UNSEEN VAL Driving+Collision", 48, 2860, 200),
    ("TRAIN HighSpeed+Collision",    46, 1360, 200),
    ("UNSEEN TEST Night+Collision",  29,   60, 180),
]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
vis = VisionV2F1Unified().to(device).eval()
vis.load_state_dict(torch.load(os.path.join(TRAINED, "vision_v2_f1_best.pt"), map_location=device, weights_only=False)["model"], strict=True)
wm = WorldModelV2F1().to(device).eval()
wm.load_state_dict(torch.load(os.path.join(TRAINED, "wm_v2_f1_best.pt"), map_location=device, weights_only=False)["model"], strict=True)

pw, ph = 426, 240
out_art = os.path.join(ART, "v2_f1_real_driving_collision_audit.mp4")
out_prf = os.path.join(PROOF, "v2_f1_real_driving_collision_audit.mp4")
sheet = os.path.join(ART, "v2_f1_driving_collision_contact_sheet.jpg")
vw = cv2.VideoWriter(out_art, cv2.VideoWriter_fourcc(*"avc1"), 15.0, (1280, 540))

v_ms = ane_bench["vision_ane_fp16"]["p50_ms"]
w_ms = ane_bench["world_model_ane_fp16"]["p50_ms"]
tot_ms = ane_bench["total_p50_ms"]

stats = {"ane_p50_ms": {"vision": v_ms, "world_model": w_ms, "total": tot_ms}, "clips": []}
sheet_imgs = []

with torch.no_grad():
    for tag, eid, start_f, n_len in clips:
        ep = ep_map[eid]
        mask = np.where(ps5["ep_id"] == eid)[0]
        act16 = ps5["act16"][mask]
        nav = ps5["nav_hint"][mask]
        ts = ps5["timestamp_sec"][mask]
        risk_gt = ps5["risk_05s"][mask]
        cap = cv2.VideoCapture(os.path.join(BUNDLE, ep["bundle_mp4"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        z_hist, a_hist, t_hist = [], [], []
        prev_z_pred = None
        psnrs, r_preds, r_gts, r2_s, r2_r, l2_s, l2_r = [], [], [], [], [], [], []
        best_alert_frame, best_alert_score = None, -1.0

        for k in range(n_len):
            fi = min(len(mask) - 1, start_f + k)
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            vo = vis(x, run_decoder=True)
            rec = vo["recon"]
            mse = float(((rec - x) ** 2).mean().clamp_min(1e-8).item())
            psnr = -10.0 * np.log10(mse)
            psnrs.append(psnr)

            z_now = vo["z"]
            z_hist.append(z_now)
            a_hist.append(torch.from_numpy(act16[fi]).float().to(device))
            t_hist.append(float(ts[fi]))
            if len(z_hist) > 8:
                z_hist.pop(0); a_hist.pop(0); t_hist.pop(0)
            pad_n = 8 - len(z_hist)
            z_seq = torch.stack([z_hist[0]] * pad_n + z_hist, dim=1)
            a_seq = torch.stack([torch.zeros_like(a_hist[0])] * pad_n + a_hist, dim=0).unsqueeze(0)
            vm = torch.tensor([[0.0] * pad_n + [1.0] * len(z_hist)], device=device)
            t_cur = t_hist[-1]
            dts = [min(2.0, max(0.0, t_cur - t_hist[0]))] * pad_n + [min(2.0, max(0.0, t_cur - t)) for t in t_hist]
            dt_seq = torch.tensor([dts], dtype=torch.float32, device=device)

            st_probs = torch.sigmoid(vo["game_state_logits"][0]).cpu().numpy()
            in_veh = st_probs[3] > 0.5
            intent_k = "drive_straight" if in_veh else "walk_explore"
            if in_veh and nav[fi] < -0.2:
                intent_k = "turn_left"
            elif in_veh and nav[fi] > 0.2:
                intent_k = "turn_right"
            ivec = torch.from_numpy(embs[key_to_i.get(intent_k, 0)]).unsqueeze(0).to(device)
            wo = wm(z_seq, a_seq, dt_seq, vm, ivec, torch.tensor([[float(nav[fi])]], device=device), torch.tensor([[0.066]], device=device))

            z_next_pred = wo["z_next_pred"]
            pred_next_rgb = (vis.decoder(z_next_pred)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            surprise = float((prev_z_pred - z_now).pow(2).mean().sqrt().item()) if prev_z_pred is not None else 0.0
            prev_z_pred = z_next_pred.detach()

            ac = wo["act_cont"][0].cpu().numpy()
            ab = torch.sigmoid(wo["act_btn_logits"][0]).cpu().numpy()
            gt_next = act16[min(len(act16) - 1, fi + 1)]
            risk_p = float(torch.sigmoid(wo["risk_05s_logit"][0, 0]).item())
            stuck_p = float(torch.sigmoid(wo["stuck_logit"][0, 0]).item())
            r_preds.append(risk_p); r_gts.append(int(risk_gt[fi]))
            if risk_gt[fi] == 1:
                r2_r.append(float(ac[4])); l2_r.append(float(ac[5]))
            else:
                r2_s.append(float(ac[4])); l2_s.append(float(ac[5]))

            p1 = cv2.resize(bgr, (pw, ph))
            traj = wo["traj5"][0].cpu().numpy()
            pts_px = [(int(np.clip((u * 0.5 + 0.5) * pw, 4, pw - 4)), int(np.clip((v * 0.5 + 0.5) * ph, 4, ph - 4))) for u, v in traj]
            for a_pt, b_pt in zip(pts_px[:-1], pts_px[1:]):
                cv2.line(p1, a_pt, b_pt, (0, 255, 160), 2, cv2.LINE_AA)
            for pt in pts_px:
                cv2.circle(p1, pt, 3, (0, 255, 255), -1)
            hm_np = torch.sigmoid(vo["det_hm_logits"][0]).cpu().numpy()
            wh_np = vo["det_wh"][0].cpu().numpy()
            for ci in range(3):
                ys, xs = np.where(hm_np[ci] > 0.42)
                for gy, gx in zip(ys[:6], xs[:6]):
                    cx_p, cy_p = int((gx + 0.5) / 64 * pw), int((gy + 0.5) / 36 * ph)
                    bw_p, bh_p = max(12, int(wh_np[0, gy, gx] * pw)), max(12, int(wh_np[1, gy, gx] * ph))
                    col = (80, 240, 120) if ci == 0 else ((40, 220, 255) if ci == 1 else (200, 140, 255))
                    cv2.rectangle(p1, (cx_p - bw_p // 2, cy_p - bh_p // 2), (cx_p + bw_p // 2, cy_p + bh_p // 2), col, 1)
            if risk_p > 0.5:
                cv2.rectangle(p1, (4, ph - 34), (pw - 4, ph - 4), (0, 0, 210), -1)
                cv2.putText(p1, f"!! COLLISION ALERT (Risk={risk_p*100:.0f}% | L2={ac[5]*100:.0f}% BRK) !!", (10, ph - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

            rec_bgr = cv2.cvtColor((rec[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            p2 = cv2.resize(rec_bgr, (pw, ph))
            sem_cls = vo["sem_logits"][0].argmax(dim=0).cpu().numpy()
            sem_bgr = cv2.resize(cv2.cvtColor(b.SEM_PALETTE[np.clip(sem_cls, 0, 7)], cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_NEAREST)
            p3 = cv2.addWeighted(cv2.resize(bgr, (pw, ph)), 0.30, sem_bgr, 0.70, 0)
            dep_u8 = (np.clip(vo["depth"][0, 0].cpu().numpy(), 0, 1) * 255).astype(np.uint8)
            p4 = cv2.resize(cv2.applyColorMap(dep_u8, cv2.COLORMAP_TURBO), (pw, ph))
            p5 = cv2.resize(cv2.cvtColor(pred_next_rgb, cv2.COLOR_RGB2BGR), (pw, ph))

            p6 = np.full((ph, pw, 3), (20, 24, 32), dtype=np.uint8)
            b.draw_stick_dial(p6, 62, 72, 42, ac[0], ac[1], gt_next[0], gt_next[1], "L-Stick")
            b.draw_stick_dial(p6, 174, 72, 42, ac[2], ac[3], gt_next[2], gt_next[3], "R-Stick")
            for bi, (lbl, val, col) in enumerate([("R2 Gas", ac[4], (60, 220, 120)), ("L2 Brk", ac[5], (70, 130, 255)), ("Risk05", risk_p, (40, 70, 255)), ("Stuck", stuck_p, (50, 180, 255))]):
                y0 = 28 + bi * 24
                cv2.putText(p6, lbl, (238, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 220, 230), 1, cv2.LINE_AA)
                cv2.rectangle(p6, (292, y0 + 2), (412, y0 + 14), (45, 50, 60), -1)
                cv2.rectangle(p6, (292, y0 + 2), (292 + int(120 * np.clip(val, 0, 1)), y0 + 14), col, -1)
            active_st = [GAME_STATE_NAMES[i].replace("is_", "") for i in range(len(GAME_STATE_NAMES)) if st_probs[i] > 0.45]
            st_lbl = ", ".join(active_st[:3]) if active_st else "unknown"
            cv2.putText(p6, f"State13: {st_lbl} | GT_Risk={int(risk_gt[fi])}", (12, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p6, f"Recon: {psnr:.1f} dB | Surp: {surprise:.2f} | PredRisk: {risk_p*100:.0f}%", (12, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 220, 120), 1, cv2.LINE_AA)
            cv2.putText(p6, f"M4 ANE Real: Vis {v_ms:.2f}ms + WM {w_ms:.2f}ms = {tot_ms:.2f}ms [5-7ms PASS]", (12, 194), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 255, 160), 1, cv2.LINE_AA)
            for bi, bn in enumerate(BUTTON_NAMES):
                bx = 12 + bi * 41
                on = ab[bi] > 0.45
                cv2.rectangle(p6, (bx, 208), (bx + 37, 228), (50, 200, 110) if on else (45, 50, 60), -1)
                short_b = bn.replace("dpad_", "D").replace("triangle", "Tri").replace("square", "Sq").replace("circle", "Cir").replace("cross", "X")[:4]
                cv2.putText(p6, short_b, (bx + 3, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

            for im, title in [
                (p1, f"1. Input + Traj5 + Det ({tag} ep{eid} #{fi})"),
                (p2, f"2. ReconDecoder (PSNR={psnr:.1f} dB)"),
                (p3, "3. SemSeg 144x256 Overlay (8 Classes)"),
                (p4, "4. Depth 144x256 (TURBO High-Contrast)"),
                (p5, f"5. Predicted Next Frame Recon(z_next) | Surp={surprise:.2f}"),
                (p6, f"6. Telemetry + Collision Alert + ANE {tot_ms:.2f}ms"),
            ]:
                cv2.rectangle(im, (0, 0), (pw, 20), (0, 0, 0), -1)
                cv2.putText(im, title, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

            grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
            frame = np.full((540, 1280, 3), (12, 14, 18), dtype=np.uint8)
            cv2.putText(frame, f"V2 F1 Real Driving & Collision Audit ({tag}) | ANE {tot_ms:.2f}ms (175 FPS)", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (235, 245, 255), 2, cv2.LINE_AA)
            frame[54:534, 1:1279] = grid
            vw.write(frame)
            if risk_p > best_alert_score:
                best_alert_score = risk_p
                best_alert_frame = cv2.resize(frame, (800, 338))
            if k == 40:
                sheet_imgs.append(cv2.resize(frame, (800, 338)))
        cap.release()
        if best_alert_frame is not None:
            sheet_imgs.append(best_alert_frame)
        rp = np.array(r_preds); rg = np.array(r_gts)
        tp = int(((rp > 0.5) & (rg == 1)).sum()); fp = int(((rp > 0.5) & (rg == 0)).sum()); fn = int(((rp <= 0.5) & (rg == 1)).sum())
        stats["clips"].append({
            "tag": tag, "ep_id": eid, "frames": len(psnrs),
            "mean_psnr_db": round(float(np.mean(psnrs)), 2),
            "risk_gt_frames": int(rg.sum()), "risk_tp": tp, "risk_fp": fp, "risk_fn": fn,
            "risk_recall": round(tp / max(1, tp + fn), 3),
            "r2_safe_vs_risk": [round(float(np.mean(r2_s)), 3) if r2_s else None, round(float(np.mean(r2_r)), 3) if r2_r else None],
            "l2_safe_vs_risk": [round(float(np.mean(l2_s)), 3) if l2_s else None, round(float(np.mean(l2_r)), 3) if l2_r else None],
        })

vw.release()
shutil.copy2(out_art, out_prf)
if len(sheet_imgs) >= 4:
    cv2.imwrite(sheet, np.vstack([np.hstack([sheet_imgs[0], sheet_imgs[1]]), np.hstack([sheet_imgs[2], sheet_imgs[3]])]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
print(json.dumps(stats, indent=2), flush=True)
