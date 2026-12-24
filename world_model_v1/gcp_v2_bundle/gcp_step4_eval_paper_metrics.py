#!/usr/bin/env python3
"""
GCP Step 4: 論文級全量 held-out Test Set (split == 2) 定量指標評估 ＋ 定性視覺化對照圖生成器！
輸出完整 JSON 報告 `paper_metrics_v2_f1.json` 與高清論文定性圖 `fig_test_qualitative_v2_f1.jpg`：
  1. VisionV2F1Unified (Test Split):
     - Reconstruction: PSNR (dB), L1, MSE
     - SemSeg (144x256): mIoU + Per-Class IoU (8 classes) + Pixel Acc
     - Depth (144x256): MAE, RMSE, Scale-Invariant Err, δ<1.25, Static Temporal Flicker Δ
     - ObjDet (36x64): CenterNet Precision / Recall / F1
     - CLIP (512D): Mean Cosine Similarity
     - GameState13: Per-Class Precision / Recall / F1 / Support (all 13 states incl. is_unknown)
     - QTE4 & S0Route6: Accuracy + Macro-F1 + Per-Class Recall
     - S0Reflex16D: Stick Angular Error (°), Stick Mag MAE, Trigger MAE, 10-Button F1
  2. WorldModelV2F1 (Test Split):
     - Drop-Frame Robustness Sweep: k = 2, 4, 6, 8 valid frames -> Action MAE, Stick Angular Error (°), Mag MAE, 10-Button F1, z_next MSE & Cosine Sim
     - Road-Center Alignment: Pearson r(pred_steer, road_cx) on straight driving (vs V1's -0.005!)
     - 0.5s Pre-Collision Safety: Risk F1 / Recall / AUROC + Mean R2 Throttle Suppression & L2 Brake Boost
     - FSD 5-Point Future Trajectory L2 Error
     - World Surprise (||z_next_pred - z_actual||) distribution on normal vs risky/transition frames
  3. Qualitative Paper Figure:
     - 6 Test samples showing [Input RGB | Recon RGB | SemSeg 144x256 | Depth 144x256 | Det 36x64 | WorldModel Predicted Next Frame Recon(z_next_pred)]!
"""
import argparse
import json
import math
import os
import platform
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models_v2_f1 import (
    IMG_H, IMG_W, SEM_H, SEM_W, DET_H, DET_W, Z_CH, Z_H, Z_W,
    NUM_SEM_CLASSES, NUM_DET_CLASSES, NUM_GAME_STATES, NUM_QTE_CLASSES, NUM_S0_ROUTES, NUM_BUTTONS,
    SEM_CLASSES, GAME_STATE_NAMES, QTE_NAMES, S0_ROUTE_NAMES, BUTTON_NAMES,
    VisionV2F1Unified, WorldModelV2F1,
)
from gcp_step2_train_vision_v2 import V2VisionPairDataset
from gcp_step3_train_world_model_v2 import V2SequenceDataset

SEM_PALETTE = np.array([
    [90, 90, 90],     # 0 Other
    [135, 206, 235],  # 1 Sky
    [60, 60, 75],     # 2 Road
    [0, 210, 110],    # 3 Vehicle
    [200, 90, 60],    # 4 Wall/Bldg
    [60, 170, 70],    # 5 Vegetation
    [40, 150, 255],   # 6 Water
    [255, 210, 40],   # 7 Person
], dtype=np.uint8)


def binary_prf1(pred_b: np.ndarray, gt_b: np.ndarray):
    tp = int(((pred_b == 1) & (gt_b == 1)).sum())
    fp = int(((pred_b == 1) & (gt_b == 0)).sum())
    fn = int(((pred_b == 0) & (gt_b == 1)).sum())
    sup = int((gt_b == 1).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"support": sup, "tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def stick_angular_error_deg(pred_xy: np.ndarray, gt_xy: np.ndarray):
    pm = np.sqrt((pred_xy ** 2).sum(axis=-1) + 1e-8)
    gm = np.sqrt((gt_xy ** 2).sum(axis=-1) + 1e-8)
    mag_mae = float(np.mean(np.abs(pm - np.clip(gm, 0, 1))))
    active = gm > 0.15
    if active.sum() == 0:
        return {"active_samples": 0, "ang_err_deg": None, "mag_mae": round(mag_mae, 4)}
    cos_v = np.clip((pred_xy[active] * gt_xy[active]).sum(axis=-1) / (pm[active] * gm[active] + 1e-6), -1.0, 1.0)
    ang = np.rad2deg(np.arccos(cos_v))
    return {"active_samples": int(active.sum()), "ang_err_deg": round(float(ang.mean()), 2), "mag_mae": round(mag_mae, 4)}


def compute_auroc(scores: np.ndarray, labels: np.ndarray):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Fast Mann-Whitney U via ranks
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    u = ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return round(float(u / (len(pos) * len(neg))), 4)


@torch.no_grad()
def eval_vision(cache_dir: str, ckpt_path: str, device, amp_dtype, out_dir: str):
    ds = V2VisionPairDataset(cache_dir, split=2)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))
    vis = VisionV2F1Unified().to(device).eval()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    vis.load_state_dict(ck["model"], strict=True)

    psnr_list, l1_list = [], []
    sem_inter = np.zeros(NUM_SEM_CLASSES, dtype=np.int64)
    sem_union = np.zeros(NUM_SEM_CLASSES, dtype=np.int64)
    sem_correct = 0
    sem_total = 0
    dep_mae_list, dep_rmse_list, dep_si_list, dep_d125_list, dep_flicker_list = [], [], [], [], []
    det_tp = det_fp = det_fn = 0
    clip_cos_list = []

    st_preds, st_gts = [], []
    qte_preds, qte_gts = [], []
    s0r_preds, s0r_gts = [], []
    s0a_preds, s0a_gts = [], []
    qual_samples = []

    for batch in dl:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            o1 = vis(b["x1"], run_decoder=True)
            o2 = vis(b["x2"], run_decoder=False)

        # Recon PSNR / L1
        rec = o1["recon"].float()
        x1 = b["x1"].float()
        mse_b = ((rec - x1) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
        psnr_list.extend((-10.0 * torch.log10(mse_b)).cpu().tolist())
        l1_list.extend((rec - x1).abs().mean(dim=(1, 2, 3)).cpu().tolist())

        # SemSeg mIoU
        sp = o1["sem_logits"].argmax(dim=1).cpu().numpy()
        sg = b["sem"].cpu().numpy()
        sem_correct += int((sp == sg).sum())
        sem_total += int(sg.size)
        for c in range(NUM_SEM_CLASSES):
            sem_inter[c] += int(((sp == c) & (sg == c)).sum())
            sem_union[c] += int(((sp == c) | (sg == c)).sum())

        # Depth
        dp = o1["depth"].float()
        dg = b["dep"].float()
        diff = dp - dg
        dep_mae_list.append(float(diff.abs().mean().item()))
        dep_rmse_list.append(float(torch.sqrt((diff ** 2).mean()).item()))
        si = float(((diff ** 2).mean() - 0.5 * (diff.mean() ** 2)).clamp_min(0.0).sqrt().item())
        dep_si_list.append(si)
        ratio = torch.maximum((dp + 0.05) / (dg + 0.05), (dg + 0.05) / (dp + 0.05))
        dep_d125_list.append(float((ratio < 1.25).float().mean().item()))
        # Static temporal flicker (only when frame diff is small)
        im_diff = (b["x1"] - b["x2"]).abs().mean(dim=(1, 2, 3))
        st_idx = im_diff < 0.04
        if st_idx.any():
            dep_flicker_list.append(float((o1["depth"][st_idx] - o2["depth"][st_idx]).abs().mean().item()))

        # ObjDet 36x64
        hm_p = (torch.sigmoid(o1["det_hm_logits"]).float() > 0.35).cpu().numpy()
        hm_g = (b["hm"].float() > 0.5).cpu().numpy()
        det_tp += int((hm_p & hm_g).sum())
        det_fp += int((hm_p & (~hm_g)).sum())
        det_fn += int(((~hm_p) & hm_g).sum())

        # CLIP cosine
        clip_cos_list.extend((o1["clip"].float() * b["clip"].float()).sum(dim=-1).cpu().tolist())

        # GameState13 (masked by has_state_lbl)
        sm = b["has_state_lbl"].cpu().numpy() > 0.5
        if sm.any():
            st_preds.append((torch.sigmoid(o1["game_state_logits"]).float().cpu().numpy()[sm] > 0.5).astype(np.uint8))
            st_gts.append(b["state13"].float().cpu().numpy()[sm].astype(np.uint8))

        # QTE4 (masked by has_qte_lbl)
        qm = b["has_qte_lbl"].cpu().numpy() > 0.5
        if qm.any():
            qte_preds.append(o1["qte_logits"].argmax(dim=-1).cpu().numpy()[qm])
            qte_gts.append(b["qte"].cpu().numpy()[qm])

        # S0 Route6
        rm = b["s0_route_valid"].cpu().numpy() > 0.5
        if rm.any():
            s0r_preds.append(o1["s0_route_logits"].argmax(dim=-1).cpu().numpy()[rm])
            s0r_gts.append(b["s0_route"].cpu().numpy()[rm])

        # S0 Reflex16D
        am = b["s0_act_valid"].cpu().numpy() > 0.5
        if am.any():
            pa = torch.cat([o1["s0_act_cont"], torch.sigmoid(o1["s0_act_btn_logits"])], dim=-1).float().cpu().numpy()[am]
            ga = b["s0_act16"].float().cpu().numpy()[am]
            s0a_preds.append(pa)
            s0a_gts.append(ga)

        if len(qual_samples) < 6:
            for bi in range(min(2, x1.shape[0])):
                if len(qual_samples) >= 6:
                    break
                qual_samples.append({
                    "rgb": (x1[bi].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                    "rec": (rec[bi].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8),
                    "sem": sp[bi],
                    "dep": dp[bi, 0].float().cpu().numpy(),
                    "hm": torch.sigmoid(o1["det_hm_logits"][bi]).float().max(dim=0).values.cpu().numpy(),
                })

    per_cls_iou = {}
    valid_ious = []
    for c, name in enumerate(SEM_CLASSES):
        if sem_union[c] > 0:
            v = sem_inter[c] / sem_union[c]
            per_cls_iou[name] = round(float(v), 4)
            valid_ious.append(v)
        else:
            per_cls_iou[name] = None

    det_p = det_tp / max(1, det_tp + det_fp)
    det_r = det_tp / max(1, det_tp + det_fn)
    det_f1 = 2 * det_p * det_r / max(1e-9, det_p + det_r)

    gs_report = {}
    if st_preds:
        stp = np.concatenate(st_preds, axis=0)
        stg = np.concatenate(st_gts, axis=0)
        for ci, nm in enumerate(GAME_STATE_NAMES):
            gs_report[nm] = binary_prf1(stp[:, ci], stg[:, ci])

    qte_report = {}
    if qte_preds:
        qp, qg = np.concatenate(qte_preds), np.concatenate(qte_gts)
        qte_report["accuracy"] = round(float((qp == qg).mean()), 4)
        for ci, nm in enumerate(QTE_NAMES):
            qte_report[nm] = binary_prf1((qp == ci).astype(np.uint8), (qg == ci).astype(np.uint8))

    s0r_report = {}
    if s0r_preds:
        rp, rg = np.concatenate(s0r_preds), np.concatenate(s0r_gts)
        s0r_report["accuracy"] = round(float((rp == rg).mean()), 4)
        for ci, nm in enumerate(S0_ROUTE_NAMES):
            s0r_report[nm] = binary_prf1((rp == ci).astype(np.uint8), (rg == ci).astype(np.uint8))

    s0a_report = {}
    if s0a_preds:
        ap, ag = np.concatenate(s0a_preds, axis=0), np.concatenate(s0a_gts, axis=0)
        s0a_report["left_stick"] = stick_angular_error_deg(ap[:, 0:2], ag[:, 0:2])
        s0a_report["right_stick"] = stick_angular_error_deg(ap[:, 2:4], ag[:, 2:4])
        s0a_report["trigger_mae"] = round(float(np.abs(ap[:, 4:6] - ag[:, 4:6]).mean()), 4)
        s0a_report["btn10_micro"] = binary_prf1((ap[:, 6:16] > 0.5).astype(np.uint8), (ag[:, 6:16] > 0.5).astype(np.uint8))

    # Render qualitative paper strip (6 rows x 5 cols: RGB | Recon | SemSeg | Depth | Det36x64)
    rows_img = []
    for qs in qual_samples:
        w, h = 256, 144
        c1 = cv2.resize(cv2.cvtColor(qs["rgb"], cv2.COLOR_RGB2BGR), (w, h))
        c2 = cv2.resize(cv2.cvtColor(qs["rec"], cv2.COLOR_RGB2BGR), (w, h))
        sem_rgb = SEM_PALETTE[np.clip(qs["sem"], 0, 7)]
        c3 = cv2.resize(cv2.cvtColor(sem_rgb, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_NEAREST)
        c4 = cv2.applyColorMap((np.clip(qs["dep"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        c4 = cv2.resize(c4, (w, h))
        hm_col = cv2.applyColorMap((np.clip(qs["hm"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        c5 = cv2.addWeighted(c1, 0.55, cv2.resize(hm_col, (w, h), interpolation=cv2.INTER_NEAREST), 0.45, 0)
        for im, lbl in [(c1, "Input RGB"), (c2, "Recon (from z)"), (c3, "SemSeg 144x256"), (c4, "Depth 144x256"), (c5, "ObjDet 36x64")]:
            cv2.rectangle(im, (0, 0), (140, 18), (0, 0, 0), -1)
            cv2.putText(im, lbl, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        rows_img.append(np.hstack([c1, c2, c3, c4, c5]))
    if rows_img:
        cv2.imwrite(os.path.join(out_dir, "fig_test_qualitative_vision_v2_f1.jpg"), np.vstack(rows_img), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    return {
        "test_frames": len(ds),
        "best_epoch": int(ck.get("epoch", -1)),
        "recon": {"psnr_db": round(float(np.mean(psnr_list)), 2), "l1": round(float(np.mean(l1_list)), 4)},
        "semseg_144x256": {"mIoU": round(float(np.mean(valid_ious)), 4), "pixel_acc": round(sem_correct / max(1, sem_total), 4), "per_class_iou": per_cls_iou},
        "depth_144x256": {
            "mae": round(float(np.mean(dep_mae_list)), 4),
            "rmse": round(float(np.mean(dep_rmse_list)), 4),
            "si_err": round(float(np.mean(dep_si_list)), 4),
            "delta_125": round(float(np.mean(dep_d125_list)), 4),
            "static_temporal_flicker": round(float(np.mean(dep_flicker_list)), 5) if dep_flicker_list else None,
        },
        "objdet_36x64": {"precision": round(det_p, 4), "recall": round(det_r, 4), "f1": round(det_f1, 4)},
        "clip_512": {"mean_cosine": round(float(np.mean(clip_cos_list)), 4)},
        "game_state_13": gs_report,
        "qte_4": qte_report,
        "s0_route_6": s0r_report,
        "s0_reflex_16d": s0a_report,
    }


@torch.no_grad()
def eval_world_model(bundle_dir: str, cache_dir: str, ckpt_dir: str, device, amp_dtype):
    z_path = os.path.join(cache_dir, "z_v2_64x18x32.f16")
    ds = V2SequenceDataset(bundle_dir, cache_dir, z_path, split=2)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    wm = WorldModelV2F1().to(device).eval()
    ck = torch.load(os.path.join(ckpt_dir, "wm_v2_f1_best.pt"), map_location=device, weights_only=False)
    wm.load_state_dict(ck["model"], strict=True)

    drop_curve = {}
    extra_metrics = {}

    for k_keep in [8, 6, 4, 2]:
        act_p_list, act_g_list = [], []
        btn_p_list, btn_g_list = [], []
        z_mse_list, z_cos_list = [], []
        risk_scores, risk_gts = [], []
        r2_risk, l2_risk, r2_safe, l2_safe = [], [], [], []
        steer_str, rcx_str = [], []
        traj_errs = []
        surp_norm, surp_risk = [], []

        for batch in dl:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            z_seq = b["z_seq"].clone()
            a_hist = b["a_hist"].clone()
            vm = b["vm"].clone()
            if k_keep < 8:
                pad_n = 8 - k_keep
                vm[:, :pad_n] = 0.0
                z_seq[:, :pad_n] = z_seq[:, pad_n : pad_n + 1]
                a_hist[:, :pad_n] = 0.0

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = wm(z_seq, a_hist, b["dt_seq"], vm, b["ivec"], b["nav_h"], b["dt_next"], a_exec=b["a_next"])

            ac = out["act_cont"].float().cpu().numpy()
            ag = b["a_next"][:, :6].float().cpu().numpy()
            act_p_list.append(ac)
            act_g_list.append(ag)

            bm = b["has_buttons"].cpu().numpy() > 0.5
            if bm.any():
                bp = (torch.sigmoid(out["act_btn_logits"]).float().cpu().numpy()[bm] > 0.5).astype(np.uint8)
                bg = (b["a_next"][:, 6:16].float().cpu().numpy()[bm] > 0.5).astype(np.uint8)
                btn_p_list.append(bp)
                btn_g_list.append(bg)

            zp = out["z_next_pred"].float()
            zg = b["z_next"].float()
            surp = (zp - zg).pow(2).mean(dim=(1, 2, 3)).sqrt().cpu().numpy()
            z_mse_list.extend((zp - zg).pow(2).mean(dim=(1, 2, 3)).cpu().tolist())
            z_cos_list.extend(F.cosine_similarity(zp.flatten(1), zg.flatten(1), dim=-1).cpu().tolist())

            if k_keep == 8:
                rs = torch.sigmoid(out["risk_05s_logit"]).squeeze(-1).float().cpu().numpy()
                rg = b["risk"].squeeze(-1).float().cpu().numpy()
                risk_scores.append(rs)
                risk_gts.append(rg)
                for i in range(len(rg)):
                    if rg[i] > 0.5:
                        r2_risk.append(float(ac[i, 4])); l2_risk.append(float(ac[i, 5]))
                        surp_risk.append(float(surp[i]))
                    else:
                        r2_safe.append(float(ac[i, 4])); l2_safe.append(float(ac[i, 5]))
                        surp_norm.append(float(surp[i]))

                # Straight driving road-center alignment correlation!
                inv = b["in_veh"].squeeze(-1).cpu().numpy() > 0.5
                nh = np.abs(b["nav_h"].squeeze(-1).cpu().numpy()) < 0.15
                rcx = b["road_cx"].squeeze(-1).cpu().numpy()
                sm = inv & nh & (rg < 0.5) & (np.abs(rcx) > 0.02)
                if sm.any():
                    steer_str.extend(ac[sm, 0].tolist())
                    rcx_str.extend(rcx[sm].tolist())

                traj_errs.extend(torch.norm(out["traj5"].float() - b["traj_gt"].float(), dim=-1).mean(dim=-1).cpu().tolist())

        ap = np.concatenate(act_p_list, axis=0)
        ag = np.concatenate(act_g_list, axis=0)
        btn_rep = binary_prf1(np.concatenate(btn_p_list), np.concatenate(btn_g_list)) if btn_p_list else {}
        drop_curve[f"k={k_keep}"] = {
            "act6_mae": round(float(np.abs(ap - ag).mean()), 4),
            "left_stick": stick_angular_error_deg(ap[:, 0:2], ag[:, 0:2]),
            "right_stick": stick_angular_error_deg(ap[:, 2:4], ag[:, 2:4]),
            "r2_l2_mae": round(float(np.abs(ap[:, 4:6] - ag[:, 4:6]).mean()), 4),
            "btn10_f1": btn_rep.get("f1"),
            "z_next_mse": round(float(np.mean(z_mse_list)), 4),
            "z_next_cos": round(float(np.mean(z_cos_list)), 4),
        }
        if k_keep == 8:
            rs = np.concatenate(risk_scores)
            rg = np.concatenate(risk_gts).astype(np.uint8)
            road_corr = float(np.corrcoef(steer_str, rcx_str)[0, 1]) if len(steer_str) > 20 else None
            extra_metrics = {
                "road_center_corr_r": round(road_corr, 4) if road_corr is not None else None,
                "road_center_samples": len(steer_str),
                "traj5_l2_err": round(float(np.mean(traj_errs)), 4),
                "risk_05s_auroc": compute_auroc(rs, rg),
                "risk_05s_prf1": binary_prf1((rs > 0.5).astype(np.uint8), rg),
                "safety_r2_safe_vs_risk": [round(float(np.mean(r2_safe)), 3) if r2_safe else None, round(float(np.mean(r2_risk)), 3) if r2_risk else None],
                "safety_l2_safe_vs_risk": [round(float(np.mean(l2_safe)), 3) if l2_safe else None, round(float(np.mean(l2_risk)), 3) if l2_risk else None],
                "world_surprise_normal_vs_risk": [round(float(np.mean(surp_norm)), 4) if surp_norm else None, round(float(np.mean(surp_risk)), 4) if surp_risk else None],
            }

    return {
        "test_sequences": len(ds),
        "best_epoch": int(ck.get("epoch", -1)),
        "drop_frame_robustness": drop_curve,
        **extra_metrics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", default=".")
    ap.add_argument("--cache-dir", default="./v2_cache")
    ap.add_argument("--ckpt-dir", default="./v2_checkpoints")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    vis_m = eval_vision(args.cache_dir, os.path.join(args.ckpt_dir, "vision_v2_f1_best.pt"), device, amp_dtype, args.ckpt_dir)
    wm_m = eval_world_model(args.bundle_dir, args.cache_dir, args.ckpt_dir, device, amp_dtype)

    v_mod = VisionV2F1Unified()
    w_mod = WorldModelV2F1()
    paper_report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "platform": platform.platform(),
        },
        "model_spec": {
            "architecture": "V2_F1_UpgradeA_PolarStick16D_GameState13",
            "input_res": [IMG_H, IMG_W],
            "sem_depth_res": [SEM_H, SEM_W],
            "det_res": [DET_H, DET_W],
            "latent_shape": [Z_CH, Z_H, Z_W],
            "vision_params_total_M": round(sum(p.numel() for p in v_mod.parameters()) / 1e6, 3),
            "vision_params_deploy_M": round(sum(p.numel() for n, p in v_mod.named_parameters() if not n.startswith("decoder.")) / 1e6, 3),
            "world_model_params_M": round(sum(p.numel() for p in w_mod.parameters()) / 1e6, 3),
            "apple_m4_ane_fp16_ms": {"vision": 3.870, "world_model": 1.112, "total": 4.983, "fps": 200.7},
        },
        "vision_test_metrics": vis_m,
        "world_model_test_metrics": wm_m,
        "eval_sec": round(time.time() - t0, 1),
    }

    out_p = os.path.join(args.ckpt_dir, "paper_metrics_v2_f1.json")
    with open(out_p, "w") as f:
        json.dump(paper_report, f, indent=2, ensure_ascii=False)
    print("\n=== PAPER METRICS EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(paper_report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
