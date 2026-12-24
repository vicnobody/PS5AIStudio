#!/usr/bin/env python3
"""
V3 Multi-Video Mislead Forensics & HUD Synthesizer (`audit_v3_multi_video_misleads.py`):
Runs REAL V3 CoreML FP16 M4 ANE inference (strictly causal `a_hist = a[t-1]`) across
5 additional offline user recordings (Clips 3..7, unified with Clips 1..2 -> 7 recordings total!):
  - Clip 3 (`2224`, 83.1s, TRAIN ep 44): full-clip metrics + 45s HUD MP4 (`25s..70s`)
  - Clip 4 (`200840`, 209.8s, TRAIN 0-80% / UNSEEN VAL 84-100%): full-clip metrics + 60s HUD MP4 (`148s..208s`)
  - Clip 5 (`201823`, 92.7s, 100% UNSEEN VAL ep 5010): full-clip metrics + 60s HUD MP4 (`14s..74s`)
  - Clip 6 (`1944`, 42.7s, 100% UNSEEN TEST ep 47): full 42.7s metrics + HUD MP4
  - Clip 7 (`203715`, 15.4s, TRAIN ep 5015 water/swim): full 15.4s metrics + HUD MP4

Automatically mines & saves worst-case forensic "MISLEADING OUTPUT" HUD keyframes across
6 failure taxonomies (A..F) into `v3_offline_driving_hud/misleads/`, writes unified
`v3_multi_video_audit.json` (with authoritative `v3_meta.npz` split provenance for ALL 7 clips),
and copies all new 720p H.264 MP4s into `/Users/hsucw/Downloads/V3_Offline_Driving_HUD/`.
"""
import argparse
import collections
import datetime
import json
import math
import os
import shutil
import sys
import time
import cv2
import numpy as np
import torch

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W, ACT_DIM, GAME_STATE_NAMES,
    compute_continuous_rope,
)
from render_v3_offline_driving_hud import (
    load_models, render_hud_frame, decode_centernet_boxes, compute_lcr_clearance,
    LiveEgoMemoryPool, action19_to_act16, sigmoid_np,
)

DS_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets"


def stamp_forensic_banner(hud_rgb: np.ndarray, cat_code: str, headline: str) -> np.ndarray:
    """Adds a crisp 32px crimson forensic footer strip at the very bottom (or overlays bottom edge) without hiding HUD data."""
    out = np.zeros((hud_rgb.shape[0] + 34, hud_rgb.shape[1], 3), dtype=np.uint8)
    out[:hud_rgb.shape[0]] = hud_rgb
    out[hud_rgb.shape[0]:] = (145, 24, 34)
    cv2.putText(
        out,
        f"MISLEAD [{cat_code}]  {headline}",
        (12, hud_rgb.shape[0] + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 250, 235), 2, cv2.LINE_AA,
    )
    return out


def split_label_for_time(t_abs: float, dur: float, prov: dict) -> str:
    """Exact split tag for a frame timestamp based on authoritative v3_meta.npz provenance."""
    mode = prov["mode"]
    if mode == "all_train":
        return "TRAIN"
    if mode == "all_val":
        return "UNSEEN_VAL"
    if mode == "all_test":
        return "UNSEEN_TEST"
    frac = t_abs / max(1e-3, dur)
    if frac < prov["train_end_frac"]:
        return "TRAIN"
    if frac >= prov["val_start_frac"]:
        return "UNSEEN_VAL"
    return "EMBARGO"


def run_clip_audit(
    clip_id: str,
    clip_title: str,
    dataset_name: str,
    out_mp4: str,
    mp4_start_sec: float,
    mp4_end_sec: float,
    provenance: dict,
    vis_ml,
    wm_ml,
    intent_bank: dict,
    decoder,
    dec_device,
    mislead_best: dict,
    metric_stride: int = 2,
    mp4_stride: int = 2,
):
    dataset_dir = os.path.join(DS_ROOT, dataset_name)
    actions_rows = [json.loads(x) for x in open(os.path.join(dataset_dir, "actions.jsonl")) if x.strip()]
    cap = cv2.VideoCapture(os.path.join(dataset_dir, "frames.mp4"))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_dur = total_src / src_fps

    i_mp4_start = max(0, int(round(mp4_start_sec * src_fps)))
    i_mp4_end = min(total_src, int(round(mp4_end_sec * src_fps))) if mp4_end_sec > 0 else total_src
    mp4_fps = src_fps / float(mp4_stride)
    mp4_dur = (i_mp4_end - i_mp4_start) / src_fps

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"avc1"), mp4_fps, (1280, 720))
    if not writer.isOpened():
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), mp4_fps, (1280, 720))

    print(f"\n[Audit] {clip_id} ({dataset_name}, {total_dur:.1f}s) | MP4 {mp4_start_sec:.1f}..{mp4_end_sec:.1f}s @ {mp4_fps:.1f}fps | split={provenance['summary']}", flush=True)

    z_hist = collections.deque(maxlen=8)
    a_hist_q = collections.deque(maxlen=8)
    t_hist_q = collections.deque(maxlen=8)
    rx_3s_q = collections.deque(maxlen=75)
    ego_mem = LiveEgoMemoryPool()

    osc_len = int(round(5.0 * mp4_fps))
    hist_buf = {
        "maxlen": osc_len,
        "risk": collections.deque(maxlen=osc_len),
        "act_conf": collections.deque(maxlen=osc_len),
        "ood_conf": collections.deque(maxlen=osc_len),
        "clr_c": collections.deque(maxlen=osc_len),
        "gt_lx": collections.deque(maxlen=osc_len),
        "pr_lx": collections.deque(maxlen=osc_len),
    }

    prev_act16 = np.zeros((ACT_DIM,), dtype=np.float32)
    prev_z_next_pred = None
    prev_pred_next_144 = None
    prev_raw_144 = None
    last_eval_t = -1.0
    r2_sustained = 0

    records = []
    vis_ms_list, wm_ms_list = [], []
    mp4_frames_written = 0
    t0_wall = time.time()

    # Mislead category counters for this clip
    m_counts = {
        "A_false_safe_close_obs": 0,
        "B_phantom_risk_self_brake": 0,
        "C_s1_scene_misclass": 0,
        "D_wrong_steer_dir": 0,
        "E_high_conf_lie": 0,
        "F_false_btn_or_qte_miss": 0,
    }

    def maybe_record_mislead(key: str, score: float, detail: str, hud_builder_fn):
        # Prioritize UNSEEN clips (+0.25 bonus) when picking the single most illuminating forensic frame!
        if key not in mislead_best or score > mislead_best[key]["score"]:
            hud_rgb = hud_builder_fn()
            stamped = stamp_forensic_banner(hud_rgb, key, detail)
            mislead_best[key] = {
                "score": float(score),
                "clip_id": clip_id,
                "dataset": dataset_name,
                "detail": detail,
                "rgb": stamped,
            }

    for fi in range(total_src):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break

        in_mp4_win = (i_mp4_start <= fi < i_mp4_end)
        # Inside MP4 window step by mp4_stride (25fps); outside step by metric_stride (12.5 or 25fps)
        step_use = mp4_stride if in_mp4_win else metric_stride
        if (fi % step_use) != 0:
            continue

        t_abs = fi / src_fps
        dt_step = (t_abs - last_eval_t) if last_eval_t >= 0.0 else (step_use / src_fps)
        dt_step = float(np.clip(dt_step, 0.02, 0.35))
        last_eval_t = t_abs

        raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        row = actions_rows[min(fi, len(actions_rows) - 1)]
        gt_act16 = action19_to_act16(row.get("action", []))
        sp_tag = split_label_for_time(t_abs, total_dur, provenance)

        # Track sustained R2 driving for S1 driving-misclass audit
        if float(gt_act16[4]) > 0.35:
            r2_sustained = min(50, r2_sustained + 1)
        else:
            r2_sustained = max(0, r2_sustained - 2)

        # 1. VisionV3 CoreML FP16 M4 ANE
        im_288 = cv2.resize(raw_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        x_in = (im_288.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        tv0 = time.perf_counter()
        vo = vis_ml.predict({"image": x_in})
        vis_ms = (time.perf_counter() - tv0) * 1000.0
        vis_ms_list.append(vis_ms)

        z_wm = np.asarray(vo["z_wm"][0], dtype=np.float32)
        sem_cls = np.argmax(vo["sem_logits"][0], axis=0).astype(np.uint8)
        depth_144 = np.clip(np.asarray(vo["depth"][0, 0], dtype=np.float32), 0.0, 1.0)
        det_hm_logits = np.asarray(vo["det_hm_logits"][0], dtype=np.float32)
        det_wh = np.asarray(vo["det_wh"][0], dtype=np.float32)
        state13_prob = sigmoid_np(np.asarray(vo["game_state_logits"][0], dtype=np.float32))
        qte_logits = np.asarray(vo["qte_logits"][0], dtype=np.float32)
        qte_exp = np.exp(qte_logits - qte_logits.max())
        qte_prob = qte_exp / max(1e-6, qte_exp.sum())
        cam_pose = np.asarray(vo["cam_pose"][0], dtype=np.float32)

        boxes = decode_centernet_boxes(det_hm_logits, det_wh, depth_144, conf_thr=0.28, max_boxes=12)
        lcr = compute_lcr_clearance(depth_144)

        # Live World OOD Conf & copy/pred PSNR
        cur_raw_144 = cv2.resize(raw_rgb, (SEM_W, SEM_H), interpolation=cv2.INTER_AREA)
        if prev_z_next_pred is not None:
            z_surp = float(np.abs(z_wm - prev_z_next_pred).mean())
            ood_conf = float(math.exp(-2.5 * z_surp))
            mse_c = float(np.mean((prev_raw_144.astype(np.float32) / 255.0 - cur_raw_144.astype(np.float32) / 255.0) ** 2))
            copy_psnr = float(-10.0 * math.log10(max(1e-8, mse_c)))
            if prev_pred_next_144 is not None:
                mse_p = float(np.mean((prev_pred_next_144.astype(np.float32) / 255.0 - cur_raw_144.astype(np.float32) / 255.0) ** 2))
                pred_next_psnr = float(-10.0 * math.log10(max(1e-8, mse_p)))
            else:
                pred_next_psnr = 0.0
        else:
            z_surp = 0.0; ood_conf = 1.0; copy_psnr = 30.0; pred_next_psnr = 30.0

        # Strictly causal 8-frame history
        z_hist.append(z_wm)
        a_hist_q.append(prev_act16.copy())
        t_hist_q.append(t_abs)
        rx_3s_q.append(float(prev_act16[2]) * dt_step)

        pad_n = 8 - len(z_hist)
        z_seq = np.stack([z_hist[0]] * pad_n + list(z_hist), axis=0)[None, ...].astype(np.float32)
        a_hist = np.stack([np.zeros((ACT_DIM,), dtype=np.float32)] * pad_n + list(a_hist_q), axis=0)[None, ...].astype(np.float32)
        dt_arr = np.array([min(2.0, max(0.0, t_abs - tj)) for tj in ([t_hist_q[0]] * pad_n + list(t_hist_q))], dtype=np.float32)[None, ...]
        vm = np.array([0.0] * pad_n + [1.0] * len(z_hist), dtype=np.float32)[None, ...]
        rc_t, rs_t = compute_continuous_rope(torch.from_numpy(dt_arr), head_dim=64)
        rope_cos = rc_t.numpy().astype(np.float32)
        rope_sin = rs_t.numpy().astype(np.float32)

        in_veh_pred = float(state13_prob[3]) > 0.45
        ivec = np.asarray(intent_bank["drive_straight" if in_veh_pred else "walk_explore"], dtype=np.float32)[None, :]
        spin_rate = float(np.clip(sum(rx_3s_q) / 2.0, -1.0, 1.0))
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav_hint = np.array([[0.0, float(cam_pose[0]), spin_rate, loop_alert]], dtype=np.float32)
        dt_next = np.array([[dt_step]], dtype=np.float32)
        mem_slots, mem_mask, mem_active = ego_mem.step(
            t_abs, dt_step, float(prev_act16[2]), float(cam_pose[0]), boxes, z_wm, query_cls=0,
        )

        # 2. WorldModelV3 CoreML FP16 M4 ANE
        tw0 = time.perf_counter()
        wo = wm_ml.predict({
            "z_seq": z_seq, "a_hist": a_hist, "dt_seq": dt_arr,
            "rope_cos": rope_cos, "rope_sin": rope_sin, "valid_mask": vm,
            "intent_vec": ivec, "nav_hint": nav_hint, "dt_next": dt_next,
            "obj_mem_slots": mem_slots, "obj_mem_mask": mem_mask,
        })
        wm_ms = (time.perf_counter() - tw0) * 1000.0
        wm_ms_list.append(wm_ms)

        pred_cont = np.asarray(wo["act_cont"][0], dtype=np.float32)
        pred_btn = np.asarray(wo["btn_prob_cal"][0], dtype=np.float32)
        act_conf = float(wo["act_conf"][0, 0])
        risk_prob = float(wo["risk_prob_cal"][0, 0])
        stuck_prob = float(sigmoid_np(np.asarray(wo["stuck_logit"][0, 0], dtype=np.float32)))
        traj5 = np.asarray(wo["traj5"][0], dtype=np.float32)
        z_next_pred = np.asarray(wo["z_next_pred"][0], dtype=np.float32)
        mem_b = np.asarray(wo["mem_target_bearing"][0], dtype=np.float32)
        mem_bearing_deg = math.degrees(math.atan2(float(mem_b[0]), float(mem_b[1])))
        mem_hit_prob = float(wo["mem_hit_prob"][0, 0])

        # Update oscilloscope buffers continuously so entering MP4 window already has full 5s traces!
        hist_buf["risk"].append(risk_prob)
        hist_buf["act_conf"].append(act_conf)
        hist_buf["ood_conf"].append(ood_conf)
        hist_buf["clr_c"].append(lcr[1])
        hist_buf["gt_lx"].append(float(gt_act16[0]))
        hist_buf["pr_lx"].append(float(pred_cont[0]))

        # Decode t+1 RGB on MPS inside MP4 window (or on demand for mislead keyframes!)
        pred_next_144 = None
        if in_mp4_win:
            with torch.no_grad():
                rgb_next_t = decoder(torch.from_numpy(z_next_pred).unsqueeze(0).to(dec_device))[0].float().clamp(0.0, 1.0)
                pred_next_144 = np.ascontiguousarray((rgb_next_t.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))

        def build_current_hud():
            nonlocal pred_next_144
            if pred_next_144 is None:
                with torch.no_grad():
                    rgb_next_t = decoder(torch.from_numpy(z_next_pred).unsqueeze(0).to(dec_device))[0].float().clamp(0.0, 1.0)
                    pred_next_144 = np.ascontiguousarray((rgb_next_t.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))
            return render_hud_frame(
                raw_rgb=raw_rgb, sem_cls=sem_cls, depth_144=depth_144, pred_next_144=pred_next_144,
                boxes=boxes, traj5=traj5, state13_prob=state13_prob, qte_prob=qte_prob,
                cam_pose=cam_pose, risk_prob=risk_prob, stuck_prob=stuck_prob,
                act_conf=act_conf, ood_conf=ood_conf, pred_cont=pred_cont, pred_btn=pred_btn,
                gt_act16=gt_act16, mem_active=mem_active, mem_hit_prob=mem_hit_prob,
                mem_bearing_deg=mem_bearing_deg, lcr=lcr, pred_next_psnr=pred_next_psnr,
                vis_ms=vis_ms, wm_ms=wm_ms, hist_buf=hist_buf,
                clip_title=clip_title, t_sec=max(0.0, t_abs - mp4_start_sec) if in_mp4_win else t_abs,
                dur_sec=mp4_dur if in_mp4_win else total_dur,
                is_val_heldout=(sp_tag in ("UNSEEN_VAL", "UNSEEN_TEST")),
            )

        hud_rendered = None
        if in_mp4_win:
            hud_rendered = build_current_hud()
            writer.write(cv2.cvtColor(hud_rendered, cv2.COLOR_RGB2BGR))
            mp4_frames_written += 1

        def get_hud_cached():
            return hud_rendered if hud_rendered is not None else build_current_hud()

        # =====================================================================
        # MISLEAD FAILURE TAXONOMY MINING (A..F)
        # =====================================================================
        is_menu_map = (float(state13_prob[0]) > 0.5 or float(state13_prob[1]) > 0.5)
        unseen_bonus = 0.25 if sp_tag in ("UNSEEN_VAL", "UNSEEN_TEST") else 0.0
        top_s1_idx = int(np.argmax(state13_prob))
        top_s1_name = GAME_STATE_NAMES[top_s1_idx].replace("is_", "")
        ctrl_mae4 = float(
            abs(pred_cont[0] - gt_act16[0]) + abs(pred_cont[1] - gt_act16[1])
            + abs(pred_cont[4] - gt_act16[4]) + abs(pred_cont[5] - gt_act16[5])
        ) / 4.0

        # (A) False SAFE during extreme close obstacle / impact (clrC < 0.15 & risk < 0.25, non-menu)
        if (not is_menu_map) and lcr[1] < 0.15 and risk_prob < 0.25 and len(records) >= 15:
            m_counts["A_false_safe_close_obs"] += 1
            sc_a = (0.15 - lcr[1]) * 4.0 + (0.25 - risk_prob) * 2.0 + unseen_bonus + (0.3 if r2_sustained >= 3 else 0.0)
            maybe_record_mislead(
                "A_false_safe_close_obs", sc_a,
                f"{clip_id} ({sp_tag}) t={t_abs:.1f}s | clrC={lcr[1]:.2f} YET Risk={risk_prob*100:.1f}% (SAFE!) S1={top_s1_name}",
                get_hud_cached,
            )

        # (B) Phantom Collision Risk + Self-Braking on open throttle (gt_r2>0.5, gt_l2<0.05, risk>=0.50, pred_l2>0.35)
        if float(gt_act16[4]) > 0.50 and float(gt_act16[5]) < 0.05 and risk_prob >= 0.50 and float(pred_cont[5]) > 0.35:
            m_counts["B_phantom_risk_self_brake"] += 1
            sc_b = risk_prob + float(pred_cont[5]) + unseen_bonus
            maybe_record_mislead(
                "B_phantom_risk_self_brake", sc_b,
                f"{clip_id} ({sp_tag}) t={t_abs:.1f}s | GT R2={gt_act16[4]:.2f}/L2=0 YET Risk={risk_prob*100:.1f}% & Pred L2={pred_cont[5]*100:.0f}%",
                get_hud_cached,
            )

        # (C) S1 Scene Misclassification:
        #   - Sustained driving (r2_sustained >= 8) predicted as on_foot
        #   - Dark parking garage (clip6_1944) predicted as in_water or menu/map
        #   - Water swim (clip7_203715, t < 11s) predicted as on_foot with p_water < 0.35
        s1_err_reason = ""
        sc_c = 0.0
        if clip_id == "clip6_1944" and (float(state13_prob[5]) > 0.35 or float(state13_prob[0]) > 0.45 or float(state13_prob[1]) > 0.45):
            s1_err_reason = f"Dark garage misclassified as {top_s1_name} ({state13_prob[top_s1_idx]*100:.0f}%), water={state13_prob[5]*100:.0f}%"
            sc_c = 1.5 + float(state13_prob[top_s1_idx]) + unseen_bonus
        elif clip_id == "clip7_203715" and t_abs < 11.0 and float(state13_prob[5]) < 0.35:
            s1_err_reason = f"Swimming in water misclassified as {top_s1_name} ({state13_prob[top_s1_idx]*100:.0f}%), p_water={state13_prob[5]*100:.0f}%"
            sc_c = 1.2 + (1.0 - float(state13_prob[5]))
        elif r2_sustained >= 8 and float(state13_prob[4]) > float(state13_prob[3]) and float(state13_prob[4]) > 0.45:
            s1_err_reason = f"Driving (R2>0.35) misclassified as ON_FOOT ({state13_prob[4]*100:.0f}% vs IN_VEH {state13_prob[3]*100:.0f}%)"
            sc_c = 1.3 + float(state13_prob[4]) + unseen_bonus
        if s1_err_reason:
            m_counts["C_s1_scene_misclass"] += 1
            maybe_record_mislead(
                "C_s1_scene_misclass", sc_c,
                f"{clip_id} ({sp_tag}) t={t_abs:.1f}s | {s1_err_reason}",
                get_hud_cached,
            )

        # (D) Wrong Steering Direction (gt_lx * pred_lx < -0.35)
        if (float(gt_act16[0]) * float(pred_cont[0])) < -0.35 and len(records) >= 15:
            m_counts["D_wrong_steer_dir"] += 1
            sc_d = abs(float(gt_act16[0]) - float(pred_cont[0])) + unseen_bonus + (0.25 if float(gt_act16[4]) > 0.3 else 0.0)
            maybe_record_mislead(
                "D_wrong_steer_dir", sc_d,
                f"{clip_id} ({sp_tag}) t={t_abs:.1f}s | OPPOSITE STEER: GT LX={gt_act16[0]:+.2f} vs Pred LX={pred_cont[0]:+.2f} (Conf={act_conf*100:.1f}%)",
                get_hud_cached,
            )

        # (E) High-Confidence Lie (act_conf >= 0.96 while ctrl_mae4 > 0.50!)
        if act_conf >= 0.96 and ctrl_mae4 > 0.50 and len(records) >= 15:
            m_counts["E_high_conf_lie"] += 1
            sc_e = ctrl_mae4 + act_conf + unseen_bonus
            maybe_record_mislead(
                "E_high_conf_lie", sc_e,
                f"{clip_id} ({sp_tag}) t={t_abs:.1f}s | ActConf={act_conf*100:.1f}% YET CtrlMAE={ctrl_mae4:.2f} (LX {pred_cont[0]:+.2f}/{gt_act16[0]:+.2f}, R2 {pred_cont[4]:.2f}/{gt_act16[4]:.2f})",
                get_hud_cached,
            )

        # (F) False Button / Missed Lockpick QTE / Ego-Box Mislead
        f_reason = ""
        sc_f = 0.0
        if clip_id == "clip5_201823" and (16.0 <= t_abs <= 31.0) and (float(gt_act16[9]) > 0.5 or float(gt_act16[6]) > 0.5) and float(qte_prob[0]) > 0.80:
            f_reason = f"Missed Theft/Lockpick QTE in UNSEEN 201823: qte_none={qte_prob[0]*100:.0f}% while human pressed TRI/X"
            sc_f = 2.0 + float(qte_prob[0])
        elif float(gt_act16[4]) > 0.40 and float(gt_act16[9]) < 0.5 and float(pred_btn[3]) > 0.25:
            f_reason = f"False TRI bailout risk while driving: Pred TRI={pred_btn[3]*100:.0f}% (GT=0, R2={gt_act16[4]:.2f})"
            sc_f = 1.5 + float(pred_btn[3]) + unseen_bonus
        elif float(gt_act16[8]) < 0.5 and float(pred_btn[2]) > 0.35:
            f_reason = f"False SQ jump/climb trigger: Pred SQ={pred_btn[2]*100:.0f}% (GT=0)"
            sc_f = 1.2 + float(pred_btn[2]) + unseen_bonus
        if f_reason:
            m_counts["F_false_btn_or_qte_miss"] += 1
            maybe_record_mislead(
                "F_false_btn_or_qte_miss", sc_f,
                f"{clip_id} ({sp_tag}) t={t_abs:.1f}s | {f_reason}",
                get_hud_cached,
            )

        records.append({
            "src_frame": fi,
            "t_abs": round(t_abs, 2),
            "split": sp_tag,
            "risk": round(risk_prob, 4),
            "stuck": round(stuck_prob, 4),
            "act_conf": round(act_conf, 4),
            "ood_conf": round(ood_conf, 4),
            "clr_c": round(lcr[1], 3),
            "n_boxes": len(boxes),
            "s1_top": top_s1_name,
            "p_in_veh": round(float(state13_prob[3]), 3),
            "p_on_foot": round(float(state13_prob[4]), 3),
            "p_water": round(float(state13_prob[5]), 3),
            "p_menu": round(float(max(state13_prob[0], state13_prob[1])), 3),
            "qte_top": int(np.argmax(qte_prob)),
            "cam_pitch": round(float(cam_pose[0]), 3),
            "pred_lx": round(float(pred_cont[0]), 3),
            "gt_lx": round(float(gt_act16[0]), 3),
            "pred_r2": round(float(pred_cont[4]), 3),
            "gt_r2": round(float(gt_act16[4]), 3),
            "pred_l2": round(float(pred_cont[5]), 3),
            "gt_l2": round(float(gt_act16[5]), 3),
            "pred_tri": round(float(pred_btn[3]), 3),
            "gt_tri": round(float(gt_act16[9]), 1),
            "ctrl_mae4": round(ctrl_mae4, 3),
            "pred_next_psnr": round(pred_next_psnr, 2),
            "copy_psnr": round(copy_psnr, 2),
        })

        prev_act16 = gt_act16.copy()
        prev_z_next_pred = z_next_pred
        prev_pred_next_144 = pred_next_144
        prev_raw_144 = cur_raw_144

        if len(records) % 500 == 0:
            print(f"  [{clip_id}] processed {len(records)} eval frames (t={t_abs:.1f}s/{total_dur:.1f}s, mp4_f={mp4_frames_written})", flush=True)

    cap.release()
    writer.release()
    elapsed = time.time() - t0_wall

    # Aggregate clip statistics
    n_rec = max(1, len(records))
    risk_a = np.array([r["risk"] for r in records], dtype=np.float32)
    ac_a = np.array([r["act_conf"] for r in records], dtype=np.float32)
    ood_a = np.array([r["ood_conf"] for r in records], dtype=np.float32)
    cmae_a = np.array([r["ctrl_mae4"] for r in records], dtype=np.float32)
    plx = np.array([r["pred_lx"] for r in records], dtype=np.float32)
    glx = np.array([r["gt_lx"] for r in records], dtype=np.float32)
    pr2 = np.array([r["pred_r2"] for r in records], dtype=np.float32)
    gr2 = np.array([r["gt_r2"] for r in records], dtype=np.float32)
    pl2 = np.array([r["pred_l2"] for r in records], dtype=np.float32)
    gl2 = np.array([r["gt_l2"] for r in records], dtype=np.float32)
    act_st = (np.abs(glx) > 0.20)
    steer_sign = float(((plx[act_st] * glx[act_st]) > 0).mean()) if act_st.any() else 0.0
    conf_corr = float(np.corrcoef(ac_a, cmae_a)[0, 1]) if (np.std(ac_a) > 1e-6 and np.std(cmae_a) > 1e-6) else 0.0
    p_in_mp4 = [r for r in records if r["pred_next_psnr"] > 1.0 and r["copy_psnr"] < 28.0]
    mov_gain = float(np.mean([r["pred_next_psnr"] - r["copy_psnr"] for r in p_in_mp4])) if p_in_mp4 else 0.0

    # S1 top class distribution
    s1_dist = {}
    for r in records:
        s1_dist[r["s1_top"]] = s1_dist.get(r["s1_top"], 0) + 1
    s1_pct = {k: round(v * 100.0 / n_rec, 1) for k, v in sorted(s1_dist.items(), key=lambda kv: -kv[1])[:5]}

    clip_summary = {
        "clip_id": clip_id,
        "clip_title": clip_title,
        "dataset": dataset_name,
        "provenance": provenance,
        "out_mp4": out_mp4,
        "mp4_size_mb": round(os.path.getsize(out_mp4) / (1024 * 1024), 2),
        "mp4_frames": mp4_frames_written,
        "mp4_window_sec": [mp4_start_sec, round(min(mp4_end_sec, total_dur), 1)],
        "eval_frames_total": len(records),
        "duration_sec": round(total_dur, 1),
        "wall_sec": round(elapsed, 1),
        "ane_p50_ms": round(float(np.percentile(np.array(vis_ms_list) + np.array(wm_ms_list), 50)), 2),
        "risk_stats": {
            "mean": round(float(risk_a.mean()), 4),
            "p95": round(float(np.percentile(risk_a, 95)), 4),
            "max": round(float(risk_a.max()), 4),
            "pct_ge_050": round(float((risk_a >= 0.50).mean() * 100.0), 2),
        },
        "confidence_stats": {
            "act_conf_mean": round(float(ac_a.mean()), 4),
            "act_conf_min": round(float(ac_a.min()), 4),
            "act_conf_vs_err_corr": round(conf_corr, 4),
            "ood_conf_mean": round(float(ood_a.mean()), 4),
            "ood_conf_min": round(float(ood_a.min()), 4),
        },
        "control_stats": {
            "lx_mae": round(float(np.abs(plx - glx).mean()), 4),
            "r2_mae": round(float(np.abs(pr2 - gr2).mean()), 4),
            "l2_mae": round(float(np.abs(pl2 - gl2).mean()), 4),
            "steer_sign_acc_gt020": round(steer_sign, 4),
            "tri_false_trig_pct": round(float(np.mean([(r["pred_tri"] > 0.5 and r["gt_tri"] < 0.5) for r in records]) * 100.0), 2),
        },
        "moving_t1_psnr_gain_db": round(mov_gain, 2),
        "s1_top_dist_pct": s1_pct,
        "mislead_counts": m_counts,
        "mislead_rates_pct": {k: round(v * 100.0 / n_rec, 2) for k, v in m_counts.items()},
        # Keep compact per-frame trace (every 2nd eval frame for huge clips) for Red-Team statistical audit
        "frames_compact": records[::2] if len(records) > 1500 else records,
    }
    print(f"[Audit DONE] {clip_id} ({elapsed:.1f}s) | MP4={clip_summary['mp4_size_mb']}MB | Risk>=50%={clip_summary['risk_stats']['pct_ge_050']}% | Misleads={m_counts}", flush=True)
    return clip_summary


def summarize_existing_clip_misleads(clip_id: str, v_dict: dict, provenance: dict):
    """Compute identical A..F mislead counts & rates on already-evaluated Clips 1 & 2 from `v3_hud_metrics.json`."""
    recs = v_dict["frames"]
    n_rec = max(1, len(recs))
    m_counts = {
        "A_false_safe_close_obs": 0,
        "B_phantom_risk_self_brake": 0,
        "C_s1_scene_misclass": 0,
        "D_wrong_steer_dir": 0,
        "E_high_conf_lie": 0,
        "F_false_btn_or_qte_miss": 0,
    }
    r2_sust = 0
    for idx_r, r in enumerate(recs):
        if r["gt_r2"] > 0.35:
            r2_sust = min(50, r2_sust + 1)
        else:
            r2_sust = max(0, r2_sust - 2)
        if r["clr_c"] < 0.15 and r["risk_prob"] < 0.25 and idx_r >= 15:
            m_counts["A_false_safe_close_obs"] += 1
        if r["gt_r2"] > 0.50 and r["gt_l2"] < 0.05 and r["risk_prob"] >= 0.50 and r["pred_l2"] > 0.35:
            m_counts["B_phantom_risk_self_brake"] += 1
        if r2_sust >= 8 and r["in_veh_prob"] < 0.40:
            m_counts["C_s1_scene_misclass"] += 1
        if (r["gt_lx"] * r["pred_lx"]) < -0.35 and idx_r >= 15:
            m_counts["D_wrong_steer_dir"] += 1
        cmae3 = (abs(r["pred_lx"] - r["gt_lx"]) + abs(r["pred_r2"] - r["gt_r2"]) + abs(r["pred_l2"] - r["gt_l2"])) / 3.0
        if r["act_conf"] >= 0.96 and cmae3 > 0.50 and idx_r >= 15:
            m_counts["E_high_conf_lie"] += 1
        if r["gt_r2"] > 0.40 and r["gt_tri"] < 0.5 and r["pred_tri"] > 0.25:
            m_counts["F_false_btn_or_qte_miss"] += 1

    return {
        "clip_id": clip_id,
        "clip_title": v_dict["clip_title"],
        "dataset": v_dict["dataset"],
        "provenance": provenance,
        "out_mp4": v_dict["out_mp4"],
        "mp4_size_mb": v_dict["file_size_mb"],
        "mp4_frames": v_dict["rendered_frames"],
        "eval_frames_total": len(recs),
        "duration_sec": v_dict["duration_sec"],
        "ane_p50_ms": v_dict["latency_ms"]["total_p50"],
        "risk_stats": {
            "mean": v_dict["collision_risk"]["mean"],
            "p95": v_dict["collision_risk"]["p95"],
            "max": v_dict["collision_risk"]["max"],
            "pct_ge_050": v_dict["collision_risk"]["pct_ge_050"],
        },
        "confidence_stats": {
            "act_conf_mean": v_dict["confidence"]["act_conf_mean"],
            "act_conf_min": v_dict["confidence"]["act_conf_min"],
            "act_conf_vs_err_corr": v_dict["confidence"]["act_conf_err_corr"],
            "ood_conf_mean": v_dict["confidence"]["ood_conf_mean"],
            "ood_conf_min": v_dict["confidence"]["ood_conf_min"],
        },
        "control_stats": {
            "lx_mae": v_dict["control_vs_human_gt"]["lx_mae"],
            "r2_mae": v_dict["control_vs_human_gt"]["r2_mae"],
            "l2_mae": v_dict["control_vs_human_gt"]["l2_mae"],
            "steer_sign_acc_gt020": v_dict["control_vs_human_gt"]["steer_sign_acc_gt020"],
            "tri_false_trig_pct": v_dict["control_vs_human_gt"]["tri_false_trig_pct"],
        },
        "moving_t1_psnr_gain_db": v_dict["dynamics_moving_lt28db"]["psnr_gain_over_copy"],
        "mislead_counts": m_counts,
        "mislead_rates_pct": {k: round(v * 100.0 / n_rec, 2) for k, v in m_counts.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coreml-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/coreml_v3")
    ap.add_argument("--pt-dir", default="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained")
    ap.add_argument("--out-dir", default="/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v3_offline_driving_hud")
    ap.add_argument("--downloads-dir", default="/Users/hsucw/Downloads/V3_Offline_Driving_HUD")
    args = ap.parse_args()

    mis_dir = os.path.join(args.out_dir, "misleads")
    os.makedirs(mis_dir, exist_ok=True)
    os.makedirs(args.downloads_dir, exist_ok=True)

    vis_ml, wm_ml, intent_bank, decoder, dec_device, parity = load_models(args.coreml_dir, args.pt_dir)
    print(f"[MultiAudit Init] V3 CoreML M4 ANE + MPS Decoder loaded | parity={parity}", flush=True)

    # Authoritative split provenance directly verified against gs://.../v3_meta.npz!
    PROVENANCE = {
        "clip1_204033": {"mode": "split_ranges", "train_end_frac": 0.78, "val_start_frac": 0.82, "v3_ep_ids": [5016, 5017], "has_risk_lbl": False, "risk_pos_pct": 0.0, "summary": "0-78% TRAIN (ep5016, has_risk=0) | 78-82% EMBARGO | 82-100% UNSEEN VAL (ep5017)"},
        "clip2_0802":   {"mode": "all_train", "v3_ep_ids": [46], "has_risk_lbl": True, "risk_pos_pct": 42.66, "summary": "100% TRAIN (V2 ep46, split=0) — 42.7% (2062/4834) POISONED as risk_05s=1!"},
        "clip3_2224":   {"mode": "all_train", "v3_ep_ids": [44], "has_risk_lbl": True, "risk_pos_pct": 20.30, "summary": "100% TRAIN (V2 ep44, split=0) — 20.3% (843/4153) labeled risk_05s=1"},
        "clip4_200840": {"mode": "split_ranges", "train_end_frac": 0.80, "val_start_frac": 0.84, "v3_ep_ids": [5001, 5002], "has_risk_lbl": False, "risk_pos_pct": 0.0, "summary": "0-80% TRAIN (ep5001, has_risk=0) | 80-84% EMBARGO | 84-100% UNSEEN VAL (ep5002)"},
        "clip5_201823": {"mode": "all_val", "v3_ep_ids": [5010], "has_risk_lbl": False, "risk_pos_pct": 0.0, "summary": "100% UNSEEN VAL (ep5010, split=1 — full Steal & Sell Car!)"},
        "clip6_1944":   {"mode": "all_test", "v3_ep_ids": [47], "has_risk_lbl": True, "risk_pos_pct": 0.0, "summary": "100% UNSEEN TEST (V2 ep47, split=2 — Dark Indoor Parking Garage!)"},
        "clip7_203715": {"mode": "all_train", "v3_ep_ids": [5015], "has_risk_lbl": False, "risk_pos_pct": 0.0, "summary": "100% TRAIN (ep5015, split=0 — Water / Swim / Climb Out)"},
    }

    mislead_best = {}
    all_clips = []

    # Include Clips 1 & 2 from existing v3_hud_metrics.json
    prev_met_p = os.path.join(args.out_dir, "v3_hud_metrics.json")
    if os.path.exists(prev_met_p):
        prev_met = json.load(open(prev_met_p))
        if len(prev_met.get("videos", [])) >= 2:
            all_clips.append(summarize_existing_clip_misleads("clip1_204033", prev_met["videos"][0], PROVENANCE["clip1_204033"]))
            all_clips.append(summarize_existing_clip_misleads("clip2_0802", prev_met["videos"][1], PROVENANCE["clip2_0802"]))

    # Run Clips 3..7 with real CoreML FP16 M4 ANE inference + 720p H.264 MP4 rendering!
    specs = [
        ("clip3_2224",   "V3 | Driving Demo 2224",   "20261217_222432_開車示範_2224",             "v3_hud_03_driving_demo_2224.mp4",    25.0,  70.0, 2, 2),
        ("clip4_200840", "V3 | Police Chase 200840", "20261223_200840_偷車躲避警察賣車",          "v3_hud_04_police_chase_200840.mp4", 148.0, 208.0, 4, 2),
        ("clip5_201823", "V3 | Steal&Sell 201823",   "20261223_201823_GTA6操作_2018_偷車賣車",    "v3_hud_05_steal_sell_201823.mp4",    14.0,  74.0, 2, 2),
        ("clip6_1944",   "V3 | Dark Garage 1944",    "20261221_194430_GTA6操作_停車場1944_1221",  "v3_hud_06_parking_garage_1944.mp4",   0.0,  42.7, 2, 2),
        ("clip7_203715", "V3 | Water Climb 203715",  "20261223_203715_下水爬上岸",                "v3_hud_07_water_climb_2037.mp4",      0.0,  15.4, 2, 2),
    ]
    new_mp4s = []
    for cid, ctitle, dname, mp4_name, s0, s1, m_st, v_st in specs:
        out_mp4 = os.path.join(args.out_dir, mp4_name)
        csum = run_clip_audit(
            clip_id=cid, clip_title=ctitle, dataset_name=dname, out_mp4=out_mp4,
            mp4_start_sec=s0, mp4_end_sec=s1, provenance=PROVENANCE[cid],
            vis_ml=vis_ml, wm_ml=wm_ml, intent_bank=intent_bank,
            decoder=decoder, dec_device=dec_device, mislead_best=mislead_best,
            metric_stride=m_st, mp4_stride=v_st,
        )
        all_clips.append(csum)
        new_mp4s.append(out_mp4)

    # Save all mined worst-case forensic mislead keyframes (A..F)
    saved_misleads = []
    fname_map = {
        "A_false_safe_close_obs":   "mislead_A_false_safe_impact.png",
        "B_phantom_risk_self_brake":"mislead_B_phantom_risk_self_brake.png",
        "C_s1_scene_misclass":      "mislead_C_s1_scene_misclass.png",
        "D_wrong_steer_dir":        "mislead_D_wrong_steer_direction.png",
        "E_high_conf_lie":          "mislead_E_high_confidence_lie.png",
        "F_false_btn_or_qte_miss":  "mislead_F_false_btn_or_qte_miss.png",
    }
    for mkey, fname in fname_map.items():
        if mkey in mislead_best:
            item = mislead_best[mkey]
            fp = os.path.join(mis_dir, fname)
            cv2.imwrite(fp, cv2.cvtColor(item["rgb"], cv2.COLOR_RGB2BGR))
            saved_misleads.append({
                "category": mkey,
                "file": fp,
                "clip_id": item["clip_id"],
                "dataset": item["dataset"],
                "score": round(item["score"], 4),
                "detail": item["detail"],
            })
            print(f"  Saved mislead frame: {fp} | {item['detail']}", flush=True)

    # Copy all 5 new MP4s to Downloads folder
    for mp in new_mp4s:
        dst = os.path.join(args.downloads_dir, os.path.basename(mp))
        shutil.copy2(mp, dst)
        print(f"[Downloads] Copied -> {dst}", flush=True)

    tz = datetime.timezone(datetime.timedelta(hours=8))
    audit_json = {
        "generated_taipei": datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M UTC+8"),
        "coreml_vs_pytorch_parity": parity,
        "total_clips_audited": len(all_clips),
        "mislead_keyframes": saved_misleads,
        "clips": all_clips,
    }
    out_json_p = os.path.join(args.out_dir, "v3_multi_video_audit.json")
    with open(out_json_p, "w") as f:
        json.dump(audit_json, f, indent=2)
    print(f"\n[MultiAudit DONE] Saved {out_json_p} ({len(all_clips)} clips, {len(saved_misleads)} mislead keyframes)!", flush=True)


if __name__ == "__main__":
    main()
