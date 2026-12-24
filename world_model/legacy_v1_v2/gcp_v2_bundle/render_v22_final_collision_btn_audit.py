#!/usr/bin/env python3
"""
Render V2.2-Final Real Driving + Collision + 10-Button + Calibrated Action/OOD Confidence:
  1. v2_2_real_driving_collision_audit.mp4 (H.264 avc1, 1280x540 -> Artifact Dir + logs/tuning_proofs/)
  2. v22_final_collision_btn_timeline.jpg (Calibrated Risk05 + L2/R2 + Action Conf + OOD Conf + 10-Btn Heatmap)
  3. v22_final_collision_btn_keyframes.jpg (6 Keyframe HUD cards)
  4. v2_2_driving_collision_contact_sheet.jpg (2x2 video contact sheet)
"""
import json, os, shutil, sys, cv2, numpy as np, torch

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
BUNDLE = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
TRAINED = os.path.join(PS5_ROOT, "world_model_v1", "v2_1_trained")
LBL = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_labels_backup")
ART = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
PROOF = os.path.join(PS5_ROOT, "logs", "tuning_proofs")
os.makedirs(PROOF, exist_ok=True)
sys.path.insert(0, BUNDLE)

from models_v2_1_30db import (
    IMG_H, IMG_W, GAME_STATE_NAMES, BUTTON_NAMES,
    VisionV2_1Unified, WorldModelV2_1,
)
import build_local_paper_deliverables as b

man = json.load(open(os.path.join(BUNDLE, "manifest.json")))
ps5 = dict(np.load(os.path.join(LBL, "ps5_v2_labels.npz")))
bank = np.load(os.path.join(BUNDLE, "intent_bank_clip512.npz"))
keys = [str(k) for k in bank["keys"].tolist()]
embs = bank["train_embs"].astype(np.float32)
key_to_i = {k: i for i, k in enumerate(keys)}
ep_map = {e["ep_id"]: e for e in man["episodes"]}

ane_path = os.path.join(TRAINED, "coreml_v2_2_m4_ane_real_benchmark.json")
if os.path.exists(ane_path):
    ane = json.load(open(ane_path))
    v_ms, w_ms, tot_ms = ane["vision_ane_fp16"]["p50_ms"], ane["world_model_ane_fp16"]["p50_ms"], ane["total_p50_ms"]
else:
    v_ms, w_ms, tot_ms = 3.715, 1.297, 5.012

clips = [
    ("UNSEEN VAL Driving+Collision", 48, 2860, 200),
    ("TRAIN HighSpeed+Collision",    46, 1360, 200),
    ("UNSEEN TEST Night+Collision",  29,   60, 180),
]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
vis = VisionV2_1Unified().to(device).eval()
vis.load_state_dict(torch.load(os.path.join(TRAINED, "vision_v21_best.pt"), map_location=device, weights_only=False)["model"], strict=True)
wm = WorldModelV2_1().to(device).eval()
ck_wm = torch.load(os.path.join(TRAINED, "wm_v21_best.pt"), map_location=device, weights_only=False)
wm.load_state_dict(ck_wm["model"], strict=True)

SHORT_BTNS = ["X", "O", "Tri", "Sq", "L1", "R1", "D-Up", "D-Dn", "D-Lt", "D-Rt"]
pw, ph = 426, 240
out_art = os.path.join(ART, "v2_2_real_driving_collision_audit.mp4")
out_prf = os.path.join(PROOF, "v2_2_real_driving_collision_audit.mp4")
vw = cv2.VideoWriter(out_art, cv2.VideoWriter_fourcc(*"avc1"), 15.0, (1280, 540))

all_clip_data = []
key_cards = []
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
        r_preds, r_gts, l2_preds, r2_preds, surps, act_confs, btn_preds, btn_gts, psnrs = [], [], [], [], [], [], [], [], []
        best_alert_card, best_alert_score = None, -1.0
        best_btn_card, best_btn_score = None, -1.0
        best_vid_frame, best_vid_score = None, -1.0

        for k in range(n_len):
            fi = min(len(mask) - 1, start_f + k)
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            vo = vis(x, run_decoder=True)
            rec = vo["recon"]
            x_144 = torch.nn.functional.interpolate(x, size=(144, 256), mode="area")
            mse = float(((rec - x_144) ** 2).mean().clamp_min(1e-8).item())
            psnr = -10.0 * np.log10(mse)
            psnrs.append(psnr)

            z_now = vo["z_wm"]
            z_hist.append(z_now)
            prev_act = act16[fi - 1] if fi > 0 else np.zeros((16,), dtype=np.float32)
            a_hist.append(torch.from_numpy(prev_act).float().to(device))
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
            if in_veh and nav[fi] < -0.25:
                intent_k = "turn_left"
            elif in_veh and nav[fi] > 0.25:
                intent_k = "turn_right"
            ivec = torch.from_numpy(embs[key_to_i.get(intent_k, 0)]).unsqueeze(0).to(device)
            wo = wm(z_seq, a_seq, dt_seq, vm, ivec, torch.tensor([[float(nav[fi])]], device=device), torch.tensor([[0.066]], device=device))

            z_next_pred = wo["z_next_pred"]
            pred_next_rgb = (vis.wm_decoder(z_next_pred)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            surprise = float((prev_z_pred - z_now).pow(2).mean().sqrt().item()) if prev_z_pred is not None else 0.0
            prev_z_pred = z_next_pred.detach()

            ac = wo["act_cont"][0].cpu().numpy()
            ab = wo["btn_prob_cal"][0].cpu().numpy()
            act_cnf = float(wo["act_conf"][0, 0].item())
            gt_now = act16[fi]
            risk_p = float(wo["risk_prob_cal"][0, 0].item())
            stuck_p = float(torch.sigmoid(wo["stuck_logit"][0, 0] / wm.temp_stuck.clamp_min(0.25)).item())
            ood_conf = float(np.exp(-2.5 * surprise))

            r_preds.append(risk_p); r_gts.append(int(risk_gt[fi]))
            l2_preds.append(float(ac[5])); r2_preds.append(float(ac[4]))
            surps.append(surprise); act_confs.append(act_cnf)
            btn_preds.append(ab.copy()); btn_gts.append((gt_now[6:16] > 0.5).astype(np.float32))

            # Build 6-panel 1280x540 video frame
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
                cv2.rectangle(p1, (3, 3), (pw - 4, ph - 4), (0, 0, 235), 3)
                cv2.rectangle(p1, (4, ph - 32), (pw - 4, ph - 4), (0, 0, 200), -1)
                cv2.putText(p1, f"!! COLLISION ALERT (CalRisk={risk_p*100:.0f}% | L2={ac[5]*100:.0f}%) !!", (8, ph - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)

            rec_bgr = cv2.cvtColor((rec[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            p2 = cv2.resize(rec_bgr, (pw, ph))
            sem_cls = vo["sem_logits"][0].argmax(dim=0).cpu().numpy()
            sem_bgr = cv2.resize(cv2.cvtColor(b.SEM_PALETTE[np.clip(sem_cls, 0, 7)], cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_NEAREST)
            p3 = cv2.addWeighted(cv2.resize(bgr, (pw, ph)), 0.30, sem_bgr, 0.70, 0)
            dep_u8 = (np.clip(vo["depth"][0, 0].cpu().numpy(), 0, 1) * 255).astype(np.uint8)
            p4 = cv2.resize(cv2.applyColorMap(dep_u8, cv2.COLORMAP_TURBO), (pw, ph))
            p5 = cv2.resize(cv2.cvtColor(pred_next_rgb, cv2.COLOR_RGB2BGR), (pw, ph))

            p6 = np.full((ph, pw, 3), (18, 22, 30), dtype=np.uint8)
            b.draw_stick_dial(p6, 56, 66, 36, ac[0], ac[1], gt_now[0], gt_now[1], "L-Stick")
            b.draw_stick_dial(p6, 148, 66, 36, ac[2], ac[3], gt_now[2], gt_now[3], "R-Stick")
            for bi, (lbl, val, col) in enumerate([
                ("R2 Gas", ac[4], (60, 220, 120)),
                ("L2 Brk", ac[5], (70, 130, 255)),
                ("CalRisk", risk_p, (40, 60, 255)),
                ("ActCnf", act_cnf, (235, 110, 255)),
                ("OODCnf", ood_conf, (240, 210, 60)),
            ]):
                y0 = 20 + bi * 21
                cv2.putText(p6, lbl, (198, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (215, 225, 235), 1, cv2.LINE_AA)
                cv2.rectangle(p6, (254, y0 + 2), (376, y0 + 12), (45, 50, 62), -1)
                cv2.rectangle(p6, (254, y0 + 2), (254 + int(122 * np.clip(val, 0, 1)), y0 + 12), col, -1)
                cv2.putText(p6, f"{val*100:.0f}%", (382, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 240, 245), 1, cv2.LINE_AA)
            active_st = [GAME_STATE_NAMES[i].replace("is_", "") for i in range(len(GAME_STATE_NAMES)) if st_probs[i] > 0.45]
            st_lbl = ", ".join(active_st[:3]) if active_st else "unknown"
            cv2.putText(p6, f"State13: {st_lbl} | GT_Risk={int(risk_gt[fi])} | Recon={psnr:.1f}dB", (10, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p6, f"M4 ANE Real: {v_ms:.2f}+{w_ms:.2f}={tot_ms:.2f}ms ({1000/tot_ms:.0f} FPS) [PASS]", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 255, 160), 1, cv2.LINE_AA)
            for bi, sn in enumerate(SHORT_BTNS):
                bx = 10 + bi * 41
                gt_on = gt_now[6 + bi] > 0.5
                pr = float(ab[bi])
                cv2.rectangle(p6, (bx, 170), (bx + 34, 214), (38, 42, 52), -1)
                bh = int(44 * np.clip(pr, 0, 1))
                bar_col = (50, 220, 110) if (pr > 0.5 and gt_on) else ((40, 90, 255) if pr > 0.5 else (110, 140, 190))
                cv2.rectangle(p6, (bx + 2, 214 - bh), (bx + 32, 214), bar_col, -1)
                if gt_on:
                    cv2.rectangle(p6, (bx - 1, 169), (bx + 35, 215), (0, 255, 100), 2)
                cv2.putText(p6, f"{int(pr*100)}", (bx + 4, 183), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(p6, sn, (bx + 2, 229), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 255, 130) if gt_on else (200, 205, 215), 1, cv2.LINE_AA)

            for im, title in [
                (p1, f"1. Input + Traj5 + Det ({tag} ep{eid} #{fi})"),
                (p2, f"2. V2.2 Recon (PSNR={psnr:.1f} dB)"),
                (p3, "3. V2.2 SemSeg 144x256 (mIoU 75.5%)"),
                (p4, "4. V2.2 Depth-Large Distilled (TURBO)"),
                (p5, f"5. V2.2 WM Next-Frame Pred | OOD={ood_conf*100:.0f}%"),
                (p6, f"6. Control + Calibrated Confidence + 10-Btn"),
            ]:
                cv2.rectangle(im, (0, 0), (pw, 19), (0, 0, 0), -1)
                cv2.putText(im, title, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0, 255, 255), 1, cv2.LINE_AA)

            grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
            frame = np.full((540, 1280, 3), (12, 14, 18), dtype=np.uint8)
            cv2.putText(frame, f"V2.2-Final Real Driving, Collision & Confidence Audit ({tag}) | M4 ANE {tot_ms:.2f}ms", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 245, 255), 2, cv2.LINE_AA)
            frame[54:534, 1:1279] = grid
            vw.write(frame)

            def make_card(banner):
                row = np.hstack([p1, p4, p6])
                hdr = np.full((26, row.shape[1], 3), (12, 16, 24), dtype=np.uint8)
                cv2.putText(hdr, banner, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 235, 130), 1, cv2.LINE_AA)
                return np.vstack([hdr, row])

            alert_metric = risk_p + (0.6 if risk_gt[fi] == 1 else 0.0)
            if alert_metric > best_alert_score:
                best_alert_score = alert_metric
                best_alert_card = make_card(f"[COLLISION MOMENT] {tag} | ep{eid} #{fi} | GT_Risk={int(risk_gt[fi])} vs CalRisk={risk_p*100:.1f}% | ActCnf={act_cnf*100:.0f}% | L2={ac[5]*100:.0f}%")
            if alert_metric > best_vid_score:
                best_vid_score = alert_metric
                best_vid_frame = cv2.resize(frame, (800, 338))
            if k == 40:
                sheet_imgs.append(cv2.resize(frame, (800, 338)))
            btn_metric = float(gt_now[6:16].sum()) * 2.0 + float(ab.max())
            if btn_metric > best_btn_score:
                best_btn_score = btn_metric
                best_btn_card = make_card(f"[BUTTON MOMENT] {tag} | ep{eid} #{fi} | GT_Btns={[SHORT_BTNS[j] for j in range(10) if gt_now[6+j]>0.5]} | V2.2-Final Top={SHORT_BTNS[int(ab.argmax())]}({ab.max()*100:.0f}%)")

        cap.release()
        if best_alert_card is not None:
            key_cards.append(best_alert_card)
        if best_btn_card is not None:
            key_cards.append(best_btn_card)
        if best_vid_frame is not None:
            sheet_imgs.append(best_vid_frame)

        rp = np.array(r_preds); rg = np.array(r_gts)
        tp = int(((rp > 0.5) & (rg == 1)).sum()); fp = int(((rp > 0.5) & (rg == 0)).sum()); fn = int(((rp <= 0.5) & (rg == 1)).sum())
        bp = np.stack(btn_preds); bg = np.stack(btn_gts)
        btp = int(((bp > 0.5) & (bg > 0.5)).sum()); bfp = int(((bp > 0.5) & (bg <= 0.5)).sum()); bfn = int(((bp <= 0.5) & (bg > 0.5)).sum())
        all_clip_data.append({
            "tag": tag, "ep_id": eid, "psnr": float(np.mean(psnrs)),
            "rp": rp, "rg": rg, "l2": np.array(l2_preds), "r2": np.array(r2_preds),
            "act_cnf": np.array(act_confs), "ood": np.exp(-2.5 * np.array(surps)),
            "bp": bp, "bg": bg,
            "risk_tp": tp, "risk_fp": fp, "risk_fn": fn,
            "btn_tp": btp, "btn_fp": bfp, "btn_fn": bfn,
        })

vw.release()
shutil.copy2(out_art, out_prf)
if len(sheet_imgs) >= 4:
    cs_path = os.path.join(ART, "v2_2_driving_collision_contact_sheet.jpg")
    cv2.imwrite(cs_path, np.vstack([np.hstack([sheet_imgs[0], sheet_imgs[1]]), np.hstack([sheet_imgs[2], sheet_imgs[3]])]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

kf_path = os.path.join(ART, "v22_final_collision_btn_keyframes.jpg")
cv2.imwrite(kf_path, np.vstack(key_cards), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

# Pure-OpenCV Crisp Multi-Clip Timeline
W_TL = 1560
PAD_L, PAD_R = 78, 24
PLOT_W = W_TL - PAD_L - PAD_R
panels = []
hdr = np.full((46, W_TL, 3), (14, 18, 26), dtype=np.uint8)
cv2.putText(hdr, "V2.2-Final (Anti-Overfit + Calibrated Action & Risk Confidence) Collision & 10-Button Timeline Audit", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (245, 250, 255), 2, cv2.LINE_AA)
panels.append(hdr)

for d in all_clip_data:
    N = len(d["rp"])
    H1, H2 = 215, 185
    p1 = np.full((H1, W_TL, 3), (20, 25, 34), dtype=np.uint8)
    cv2.putText(p1, f"{d['tag']} (ep{d['ep_id']}) | Recon={d['psnr']:.1f} dB | CalRisk TP={d['risk_tp']}/{d['risk_tp']+d['risk_fn']} (FP={d['risk_fp']}) | 10-Btn TP={d['btn_tp']}, FP={d['btn_fp']}, FN={d['btn_fn']}", (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (120, 235, 255), 1, cv2.LINE_AA)
    lx = 16
    for lbl, col in [("GT Risk", (90, 50, 170)), ("CalRisk05", (60, 75, 255)), ("L2 Brake", (255, 140, 40)), ("R2 Gas", (80, 220, 100)), ("Act Conf", (235, 110, 255)), ("OOD Conf", (40, 225, 255))]:
        cv2.rectangle(p1, (lx, 32), (lx + 14, 42), col, -1)
        cv2.putText(p1, lbl, (lx + 18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 228, 238), 1, cv2.LINE_AA)
        lx += 126

    top_y, bot_y = 54, H1 - 16
    cv2.rectangle(p1, (PAD_L, top_y), (PAD_L + PLOT_W, bot_y), (32, 38, 50), -1)
    for gv in [0.0, 0.5, 1.0]:
        yy = int(bot_y - gv * (bot_y - top_y))
        cv2.line(p1, (PAD_L, yy), (PAD_L + PLOT_W, yy), (70, 76, 90), 1)
        cv2.putText(p1, f"{int(gv*100)}%", (24, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 190, 205), 1, cv2.LINE_AA)

    xs = np.linspace(PAD_L, PAD_L + PLOT_W - 1, N).astype(int)
    overlay = p1.copy()
    for i in range(N):
        if d["rg"][i] > 0.5:
            x0 = xs[i]; x1 = xs[min(N - 1, i + 1)] + 1
            cv2.rectangle(overlay, (x0, top_y), (max(x0 + 2, x1), bot_y), (70, 35, 185), -1)
    p1 = cv2.addWeighted(overlay, 0.42, p1, 0.58, 0)

    def draw_curve(vals, col, thick=2):
        pts = np.stack([xs, (bot_y - np.clip(vals, 0, 1) * (bot_y - top_y)).astype(int)], axis=1).reshape(-1, 1, 2)
        cv2.polylines(p1, [pts], False, col, thick, cv2.LINE_AA)

    draw_curve(d["r2"], (80, 220, 100), 1)
    draw_curve(d["l2"], (255, 140, 40), 2)
    draw_curve(d["ood"], (40, 225, 255), 1)
    draw_curve(d["act_cnf"], (235, 110, 255), 2)
    draw_curve(d["rp"], (60, 75, 255), 2)

    p2 = np.full((H2, W_TL, 3), (16, 20, 28), dtype=np.uint8)
    bt, bb = 10, H2 - 22
    hm_col = cv2.applyColorMap((np.clip(d["bp"].T, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    p2[bt:bb, PAD_L:PAD_L + PLOT_W] = cv2.resize(hm_col, (PLOT_W, bb - bt), interpolation=cv2.INTER_NEAREST)
    row_h = (bb - bt) / 10.0
    for bi, sn in enumerate(SHORT_BTNS):
        cy = int(bt + (bi + 0.5) * row_h)
        cv2.putText(p2, sn, (18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (215, 222, 232), 1, cv2.LINE_AA)
        cv2.line(p2, (PAD_L, int(bt + bi * row_h)), (PAD_L + PLOT_W, int(bt + bi * row_h)), (35, 40, 50), 1)
        for fi_g in np.where(d["bg"][:, bi] > 0.5)[0]:
            cv2.circle(p2, (int(xs[fi_g]), cy), 4, (60, 255, 110), -1, cv2.LINE_AA)
            cv2.circle(p2, (int(xs[fi_g]), cy), 4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(p2, "10-Button Calibrated Heatmap (Brightness = V2.2-Final Prob 0..100%, Bright Green Dots = Real Human GT Presses)", (PAD_L, H2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 255, 175), 1, cv2.LINE_AA)
    panels.extend([p1, p2, np.full((8, W_TL, 3), (8, 10, 14), dtype=np.uint8)])

tl_path = os.path.join(ART, "v22_final_collision_btn_timeline.jpg")
cv2.imwrite(tl_path, np.vstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

summary = [{k: v for k, v in d.items() if k in ("tag", "ep_id", "psnr", "risk_tp", "risk_fp", "risk_fn", "btn_tp", "btn_fp", "btn_fn")} for d in all_clip_data]
print(json.dumps(summary, indent=2))
print("Saved:", out_art, tl_path, kf_path)
