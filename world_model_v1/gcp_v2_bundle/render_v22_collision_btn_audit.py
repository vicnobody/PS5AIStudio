#!/usr/bin/env python3
"""Render V2.2 Collision & 10-Button Timeline + Keyframes Visual Audit (Strictly Causal, pure OpenCV)."""
import json, os, sys, cv2, numpy as np, torch

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
BUNDLE = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
TRAINED = os.path.join(PS5_ROOT, "world_model_v1", "v2_1_trained")
LBL = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_labels_backup")
ART = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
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

clips = [
    ("UNSEEN VAL Driving+Collision", 48, 2860, 200),
    ("TRAIN HighSpeed+Collision",    46, 1360, 200),
    ("UNSEEN TEST Night+Collision",  29,   60, 180),
]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
vis = VisionV2_1Unified().to(device).eval()
vis.load_state_dict(torch.load(os.path.join(TRAINED, "vision_v21_best.pt"), map_location=device, weights_only=False)["model"], strict=True)
wm = WorldModelV2_1().to(device).eval()
wm.load_state_dict(torch.load(os.path.join(TRAINED, "wm_v21_best.pt"), map_location=device, weights_only=False)["model"], strict=True)

SHORT_BTNS = ["X", "O", "Tri", "Sq", "L1", "R1", "D-Up", "D-Dn", "D-Lt", "D-Rt"]
all_clip_data = []
key_cards = []
pw, ph = 426, 240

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
        r_preds, r_gts, l2_preds, r2_preds, surps, btn_preds, btn_gts, psnrs = [], [], [], [], [], [], [], []
        best_alert_card, best_alert_score = None, -1.0
        best_btn_card, best_btn_score = None, -1.0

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
            # STRICTLY CAUSAL past action act16[fi-1]!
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
            surprise = float((prev_z_pred - z_now).pow(2).mean().sqrt().item()) if prev_z_pred is not None else 0.0
            prev_z_pred = z_next_pred.detach()

            ac = wo["act_cont"][0].cpu().numpy()
            ab = torch.sigmoid(wo["act_btn_logits"][0]).cpu().numpy()
            gt_now = act16[fi]
            risk_p = float(torch.sigmoid(wo["risk_05s_logit"][0, 0]).item())
            stuck_p = float(torch.sigmoid(wo["stuck_logit"][0, 0]).item())
            ood_conf = float(np.exp(-2.5 * surprise))

            r_preds.append(risk_p); r_gts.append(int(risk_gt[fi]))
            l2_preds.append(float(ac[5])); r2_preds.append(float(ac[4]))
            surps.append(surprise)
            btn_preds.append(ab.copy()); btn_gts.append((gt_now[6:16] > 0.5).astype(np.float32))

            # Build visual card on interesting moments
            def make_card(banner):
                p1 = cv2.resize(bgr, (pw, ph))
                if risk_p > 0.5:
                    cv2.rectangle(p1, (3, 3), (pw - 4, ph - 4), (0, 0, 235), 4)
                    cv2.rectangle(p1, (4, ph - 32), (pw - 4, ph - 4), (0, 0, 200), -1)
                    cv2.putText(p1, f"COLLISION ALERT! Risk={risk_p*100:.0f}% | L2={ac[5]*100:.0f}%", (10, ph - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
                dep_u8 = (np.clip(vo["depth"][0, 0].cpu().numpy(), 0, 1) * 255).astype(np.uint8)
                p2 = cv2.resize(cv2.applyColorMap(dep_u8, cv2.COLORMAP_TURBO), (pw, ph))
                p3 = np.full((ph, pw, 3), (18, 22, 30), dtype=np.uint8)
                b.draw_stick_dial(p3, 58, 66, 38, ac[0], ac[1], gt_now[0], gt_now[1], "L-Stick")
                b.draw_stick_dial(p3, 156, 66, 38, ac[2], ac[3], gt_now[2], gt_now[3], "R-Stick")
                for bi, (lbl, val, col) in enumerate([
                    ("R2 Gas", ac[4], (60, 220, 120)),
                    ("L2 Brk", ac[5], (70, 130, 255)),
                    ("Risk05", risk_p, (40, 60, 255)),
                    ("OOD Cnf", ood_conf, (240, 210, 60)),
                ]):
                    y0 = 18 + bi * 24
                    cv2.putText(p3, f"{lbl}", (212, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 225, 235), 1, cv2.LINE_AA)
                    cv2.rectangle(p3, (272, y0 + 2), (376, y0 + 14), (45, 50, 62), -1)
                    cv2.rectangle(p3, (272, y0 + 2), (272 + int(104 * np.clip(val, 0, 1)), y0 + 14), col, -1)
                    cv2.putText(p3, f"{val*100:.0f}%", (381, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 240, 245), 1, cv2.LINE_AA)
                cv2.putText(p3, f"GT Risk={int(risk_gt[fi])} | Recon={psnr:.1f}dB | 10-Btn (Green=GT, Bar=V2.2%)", (10, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 240, 255), 1, cv2.LINE_AA)
                # Draw 10-button dual bars (V2.2 prob bar + GT green highlight box)
                for bi, sn in enumerate(SHORT_BTNS):
                    bx = 10 + bi * 41
                    gt_on = gt_now[6 + bi] > 0.5
                    pr = float(ab[bi])
                    # vertical probability bar (y=142..204)
                    cv2.rectangle(p3, (bx, 144), (bx + 34, 206), (38, 42, 52), -1)
                    bh = int(62 * np.clip(pr, 0, 1))
                    bar_col = (50, 220, 110) if (pr > 0.5 and gt_on) else ((40, 90, 255) if pr > 0.5 else (110, 140, 190))
                    cv2.rectangle(p3, (bx + 2, 206 - bh), (bx + 32, 206), bar_col, -1)
                    cv2.line(p3, (bx, 175), (bx + 34, 175), (140, 140, 140), 1)  # 50% threshold
                    if gt_on:
                        cv2.rectangle(p3, (bx - 1, 143), (bx + 35, 207), (0, 255, 100), 2)
                    cv2.putText(p3, f"{int(pr*100)}", (bx + 4, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(p3, sn, (bx + 2, 223), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 255, 130) if gt_on else (200, 205, 215), 1, cv2.LINE_AA)
                row = np.hstack([p1, p2, p3])
                hdr = np.full((26, row.shape[1], 3), (12, 16, 24), dtype=np.uint8)
                cv2.putText(hdr, banner, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 235, 130), 1, cv2.LINE_AA)
                return np.vstack([hdr, row])

            alert_metric = risk_p + (0.6 if risk_gt[fi] == 1 else 0.0)
            if alert_metric > best_alert_score:
                best_alert_score = alert_metric
                best_alert_card = make_card(f"[COLLISION MOMENT] {tag} | ep{eid} #{fi} | GT_Risk={int(risk_gt[fi])} vs V2.2 Risk={risk_p*100:.1f}% | L2={ac[5]*100:.0f}%")
            btn_metric = float(gt_now[6:16].sum()) * 2.0 + float(ab.max())
            if btn_metric > best_btn_score:
                best_btn_score = btn_metric
                best_btn_card = make_card(f"[BUTTON MOMENT] {tag} | ep{eid} #{fi} | GT_Btns={[SHORT_BTNS[j] for j in range(10) if gt_now[6+j]>0.5]} | V2.2 Top={SHORT_BTNS[int(ab.argmax())]}({ab.max()*100:.0f}%)")

        cap.release()
        if best_alert_card is not None:
            key_cards.append(best_alert_card)
        if best_btn_card is not None:
            key_cards.append(best_btn_card)

        rp = np.array(r_preds); rg = np.array(r_gts)
        tp = int(((rp > 0.5) & (rg == 1)).sum()); fp = int(((rp > 0.5) & (rg == 0)).sum()); fn = int(((rp <= 0.5) & (rg == 1)).sum())
        bp = np.stack(btn_preds); bg = np.stack(btn_gts)
        btp = int(((bp > 0.5) & (bg > 0.5)).sum()); bfp = int(((bp > 0.5) & (bg <= 0.5)).sum()); bfn = int(((bp <= 0.5) & (bg > 0.5)).sum())
        all_clip_data.append({
            "tag": tag, "ep_id": eid, "psnr": float(np.mean(psnrs)),
            "rp": rp, "rg": rg, "l2": np.array(l2_preds), "r2": np.array(r2_preds),
            "ood": np.exp(-2.5 * np.array(surps)), "bp": bp, "bg": bg,
            "risk_tp": tp, "risk_fp": fp, "risk_fn": fn,
            "btn_tp": btp, "btn_fp": bfp, "btn_fn": bfn,
        })

# 1. Save Keyframes Contact Sheet
kf_path = os.path.join(ART, "v22_collision_btn_keyframes.jpg")
cv2.imwrite(kf_path, np.vstack(key_cards), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

# 2. Render Pure-OpenCV Crisp Multi-Clip Timeline (Risk05 + L2/R2 + OOD Confidence + 10-Button Heatmap)
W_TL = 1560
PAD_L, PAD_R = 78, 24
PLOT_W = W_TL - PAD_L - PAD_R
panels = []
hdr = np.full((46, W_TL, 3), (14, 18, 26), dtype=np.uint8)
cv2.putText(hdr, "V2.2 (Ep01 WM Baseline) Real Driving Collision Risk, OOD Confidence & 10-Button Timeline Audit", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 250, 255), 2, cv2.LINE_AA)
panels.append(hdr)

for d in all_clip_data:
    N = len(d["rp"])
    H1, H2 = 210, 185
    p1 = np.full((H1, W_TL, 3), (20, 25, 34), dtype=np.uint8)
    cv2.putText(p1, f"{d['tag']} (ep{d['ep_id']}) | Recon={d['psnr']:.1f} dB | Risk TP={d['risk_tp']}/{d['risk_tp']+d['risk_fn']} (FP={d['risk_fp']}) | 10-Btn TP={d['btn_tp']}, FP={d['btn_fp']}, FN={d['btn_fn']}", (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 235, 255), 1, cv2.LINE_AA)
    # Legend
    lx = 16
    for lbl, col in [("GT Risk Area", (90, 50, 170)), ("V2.2 Risk05", (60, 75, 255)), ("L2 Brake", (255, 140, 40)), ("R2 Gas", (80, 220, 100)), ("OOD Conf", (40, 225, 255))]:
        cv2.rectangle(p1, (lx, 32), (lx + 14, 42), col, -1)
        cv2.putText(p1, lbl, (lx + 18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 228, 238), 1, cv2.LINE_AA)
        lx += 132

    top_y, bot_y = 52, H1 - 16
    cv2.rectangle(p1, (PAD_L, top_y), (PAD_L + PLOT_W, bot_y), (32, 38, 50), -1)
    for gv in [0.0, 0.5, 1.0]:
        yy = int(bot_y - gv * (bot_y - top_y))
        cv2.line(p1, (PAD_L, yy), (PAD_L + PLOT_W, yy), (70, 76, 90), 1)
        cv2.putText(p1, f"{int(gv*100)}%", (24, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 190, 205), 1, cv2.LINE_AA)

    xs = np.linspace(PAD_L, PAD_L + PLOT_W - 1, N).astype(int)
    # Shaded GT risk regions
    overlay = p1.copy()
    for i in range(N):
        if d["rg"][i] > 0.5:
            x0 = xs[i]
            x1 = xs[min(N - 1, i + 1)] + 1
            cv2.rectangle(overlay, (x0, top_y), (max(x0 + 2, x1), bot_y), (70, 35, 185), -1)
    p1 = cv2.addWeighted(overlay, 0.42, p1, 0.58, 0)

    def draw_curve(vals, col, thick=2):
        pts = np.stack([xs, (bot_y - np.clip(vals, 0, 1) * (bot_y - top_y)).astype(int)], axis=1).reshape(-1, 1, 2)
        cv2.polylines(p1, [pts], False, col, thick, cv2.LINE_AA)

    draw_curve(d["r2"], (80, 220, 100), 1)
    draw_curve(d["l2"], (255, 140, 40), 2)
    draw_curve(d["ood"], (40, 225, 255), 1)
    draw_curve(d["rp"], (60, 75, 255), 2)

    # Bottom panel: 10-button heatmap + green GT dots
    p2 = np.full((H2, W_TL, 3), (16, 20, 28), dtype=np.uint8)
    bt, bb = 10, H2 - 22
    hm_u8 = (np.clip(d["bp"].T, 0, 1) * 255).astype(np.uint8)
    hm_col = cv2.applyColorMap(hm_u8, cv2.COLORMAP_INFERNO)
    hm_res = cv2.resize(hm_col, (PLOT_W, bb - bt), interpolation=cv2.INTER_NEAREST)
    p2[bt:bb, PAD_L:PAD_L + PLOT_W] = hm_res
    row_h = (bb - bt) / 10.0
    for bi, sn in enumerate(SHORT_BTNS):
        cy = int(bt + (bi + 0.5) * row_h)
        cv2.putText(p2, sn, (18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (215, 222, 232), 1, cv2.LINE_AA)
        cv2.line(p2, (PAD_L, int(bt + bi * row_h)), (PAD_L + PLOT_W, int(bt + bi * row_h)), (35, 40, 50), 1)
        gt_frames = np.where(d["bg"][:, bi] > 0.5)[0]
        for fi_g in gt_frames:
            cv2.circle(p2, (int(xs[fi_g]), cy), 4, (60, 255, 110), -1, cv2.LINE_AA)
            cv2.circle(p2, (int(xs[fi_g]), cy), 4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(p2, "10-Button Heatmap (Brightness = V2.2 Predicted Prob 0..100%, Bright Green Dots = Real Human GT Button Presses)", (PAD_L, H2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 255, 175), 1, cv2.LINE_AA)
    panels.extend([p1, p2, np.full((8, W_TL, 3), (8, 10, 14), dtype=np.uint8)])

tl_path = os.path.join(ART, "v22_collision_btn_timeline.jpg")
cv2.imwrite(tl_path, np.vstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

summary = [{k: v for k, v in d.items() if k in ("tag", "ep_id", "psnr", "risk_tp", "risk_fp", "risk_fn", "btn_tp", "btn_fp", "btn_fn")} for d in all_clip_data]
print(json.dumps(summary, indent=2))
print("Saved:", tl_path, kf_path)
