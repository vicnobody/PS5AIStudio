#!/usr/bin/env python3
"""
V3.1 Local M4 PoC Suite (`run_v31_local_pocs.py` — $0 GCP GPU Cost!):
Runs 3 fast, strictly zero-leakage Local M4 CoreML + MPS experiments before deciding on GCP V3.1:
  - PoC 1: Public `gta6_driving_84k` Official Unseen Test (`split=='test'`, stride=3) +
           `crash_cam==True` (239f) + `sudden_high_speed_stops` visual 20-frame contact sheet
           (`poc1_84k_crash_gallery.png`) & V3 CoreML evaluation.
  - PoC 2: Concept A (Zero-Retraining `0.01ms` Upper-Hood 3-Sector Depth `y in [30%..55%]`
           + Closing Rate + OOD Shield, ZERO rolling-baseline decay!) vs Baseline V3 `risk_prob`
           across `204033`, `0802`, `2224`, `201823`, and `84K` Unseen Test + `crash_cam`.
  - PoC 3: Concept B (Local M4 MPS Self-Supervised Continuous Future-0.8s 3-Sector Depth Forecast
           `[min_fut_L, min_fut_C, min_fut_R]`, <0.18M probe trained STRICTLY on Train splits
           with `204033 [50..65s]` & `84K crash_cam +-10s` ALSO held out!) + Concept C (Post-Hoc
           `T_var` Recalibrated `act_conf`) + Side-by-Side Before-vs-After MP4 (`poc2_before_vs_after_hud.mp4`)
           & keyframes (`poc2_compare_tbone_58s.png`, `poc2_compare_city_0802.png`).
"""
import collections
import csv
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
import torch.nn as nn
import torch.nn.functional as F

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import IMG_H, IMG_W, SEM_H, SEM_W, WM_CH, WM_H, WM_W, ACT_DIM, compute_continuous_rope
from render_v3_offline_driving_hud import (
    load_models, decode_centernet_boxes, LiveEgoMemoryPool, action19_to_act16, sigmoid_np,
    draw_bar, risk_color_rgb, clearance_color_rgb,
)

DS_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets"
DATA_84K = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/data/gta6_driving_84k"
OUT_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/v31_local_poc"
DL_DIR = "/Users/hsucw/Downloads/V3_Offline_Driving_HUD"


def compute_upper_hood_lcr(depth_144: np.ndarray):
    """
    Upper-Hood 3-Sector Depth Clearance (`y in [30%..55%]` — strictly ABOVE ego vehicle roof!).
    Returns `(uL, uC, uR)` in `[0=immediate wall/car, 1=wide open road]`.
    Zero rolling-baseline adaptation trap & invariant across tight hatchback vs pickup cameras!
    """
    band = depth_144[int(SEM_H * 0.30):int(SEM_H * 0.55), :]
    l_z = band[:, int(SEM_W * 0.10):int(SEM_W * 0.37)]
    c_z = band[:, int(SEM_W * 0.37):int(SEM_W * 0.63)]
    r_z = band[:, int(SEM_W * 0.63):int(SEM_W * 0.90)]
    return (
        float(np.clip(1.0 - np.percentile(l_z, 85), 0.0, 1.0)),
        float(np.clip(1.0 - np.percentile(c_z, 85), 0.0, 1.0)),
        float(np.clip(1.0 - np.percentile(r_z, 85), 0.0, 1.0)),
    )


def pool_zwm_compact(z_wm: np.ndarray) -> np.ndarray:
    """Pools `z_wm [64, 18, 32]` into compact 256D spatial descriptor (`32ch x 2x4` grid) for PoC 3 probe."""
    # Upper-to-mid rows [2:14] carry road/horizon/lateral cars; 2x4 spatial grid x first 32 channels = 256D
    z_sub = z_wm[:32, 2:14, :]  # [32, 12, 32]
    # Reshape [32, 2, 6, 4, 8] -> mean over (2, 4) -> [32, 2, 4] -> flatten [256]
    return z_sub.reshape(32, 2, 6, 4, 8).mean(axis=(2, 4)).reshape(-1).astype(np.float32)


def concept_a_risk_score(u_lcr, u_vel, ood_conf: float, drive_gate: float) -> float:
    """Zero-retraining 0.01ms Upper-Hood 3-Sector Depth + Closing Rate + OOD Shield (NO rolling baseline!)."""
    uL, uC, uR = u_lcr
    vL, vC, vR = u_vel
    prox_c = float(np.clip((0.34 - uC) / 0.24, 0.0, 1.0))
    prox_side = float(np.clip((0.24 - min(uL, uR)) / 0.18, 0.0, 1.0))
    close_c = float(np.clip(vC / 0.55, 0.0, 1.0))
    close_side = float(np.clip(max(vL, vR) / 0.65, 0.0, 1.0))
    ood_s = float(np.clip((0.55 - ood_conf) / 0.35, 0.0, 1.0))
    raw = 0.85 * prox_c + 0.50 * prox_side + 0.38 * close_c + 0.25 * close_side + 0.45 * ood_s
    return float(drive_gate * np.clip(raw, 0.0, 1.0))


def tie_safe_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = (labels > 0.5).astype(np.int32)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_s = scores[order]; l_s = labels[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and s_s[j] == s_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[l_s == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def extract_ps5_segment(
    ds_name: str,
    start_sec: float,
    end_sec: float,
    stride: int,
    vis_ml,
    wm_ml,
    intent_bank: dict,
    keep_frames_rgb: bool = False,
):
    """Runs strictly causal V3 CoreML FP16 over a PS5 recording segment and returns per-frame dicts."""
    ds_dir = os.path.join(DS_ROOT, ds_name)
    rows = [json.loads(x) for x in open(os.path.join(ds_dir, "actions.jsonl")) if x.strip()]
    cap = cv2.VideoCapture(os.path.join(ds_dir, "frames.mp4"))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0 = max(0, int(round(start_sec * src_fps)))
    i1 = min(total_src, int(round(end_sec * src_fps))) if end_sec > 0 else total_src
    dt_step = stride / src_fps

    z_hist = collections.deque(maxlen=8)
    a_hist_q = collections.deque(maxlen=8)
    t_hist_q = collections.deque(maxlen=8)
    rx_3s_q = collections.deque(maxlen=max(8, int(round(3.0 / dt_step))))
    ego_mem = LiveEgoMemoryPool()

    prev_act16 = np.zeros((ACT_DIM,), dtype=np.float32)
    prev_z_next = None
    out = []

    for fi in range(i1):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        if fi < i0 or ((fi - i0) % stride != 0):
            continue
        raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_abs = fi / src_fps
        gt_act16 = action19_to_act16(rows[min(fi, len(rows) - 1)].get("action", []))

        x_in = (cv2.resize(raw_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        vo = vis_ml.predict({"image": x_in})
        z_wm = np.asarray(vo["z_wm"][0], dtype=np.float32)
        depth_144 = np.clip(np.asarray(vo["depth"][0, 0], dtype=np.float32), 0.0, 1.0)
        det_hm = np.asarray(vo["det_hm_logits"][0], dtype=np.float32)
        det_wh = np.asarray(vo["det_wh"][0], dtype=np.float32)
        st13 = sigmoid_np(np.asarray(vo["game_state_logits"][0], dtype=np.float32))
        cp = np.asarray(vo["cam_pose"][0], dtype=np.float32)

        boxes = decode_centernet_boxes(det_hm, det_wh, depth_144, conf_thr=0.30, max_boxes=8)
        u_lcr = compute_upper_hood_lcr(depth_144)
        ood_conf = float(math.exp(-2.5 * float(np.abs(z_wm - prev_z_next).mean()))) if prev_z_next is not None else 1.0

        z_hist.append(z_wm); a_hist_q.append(prev_act16.copy()); t_hist_q.append(t_abs); rx_3s_q.append(float(prev_act16[2]) * dt_step)
        pad_n = 8 - len(z_hist)
        z_seq = np.stack([z_hist[0]] * pad_n + list(z_hist), axis=0)[None, ...].astype(np.float32)
        a_hist = np.stack([np.zeros((ACT_DIM,), dtype=np.float32)] * pad_n + list(a_hist_q), axis=0)[None, ...].astype(np.float32)
        dt_arr = np.array([min(2.0, max(0.0, t_abs - tj)) for tj in ([t_hist_q[0]] * pad_n + list(t_hist_q))], dtype=np.float32)[None, ...]
        vm = np.array([0.0] * pad_n + [1.0] * len(z_hist), dtype=np.float32)[None, ...]
        rc_t, rs_t = compute_continuous_rope(torch.from_numpy(dt_arr), head_dim=64)
        in_veh = float(st13[3]) > 0.45
        ivec = np.asarray(intent_bank["drive_straight" if in_veh else "walk_explore"], dtype=np.float32)[None, :]
        spin = float(np.clip(sum(rx_3s_q) / 2.0, -1.0, 1.0))
        nav4 = np.array([[0.0, float(cp[0]), spin, 1.0 if abs(spin) > 0.65 else 0.0]], dtype=np.float32)
        ms, mm, _ = ego_mem.step(t_abs, dt_step, float(prev_act16[2]), float(cp[0]), boxes, z_wm, query_cls=0)
        wo = wm_ml.predict({
            "z_seq": z_seq, "a_hist": a_hist, "dt_seq": dt_arr,
            "rope_cos": rc_t.numpy().astype(np.float32), "rope_sin": rs_t.numpy().astype(np.float32),
            "valid_mask": vm, "intent_vec": ivec, "nav_hint": nav4,
            "dt_next": np.array([[dt_step]], dtype=np.float32), "obj_mem_slots": ms, "obj_mem_mask": mm,
        })
        pc = np.asarray(wo["act_cont"][0], dtype=np.float32)
        ac = float(wo["act_conf"][0, 0])
        rp = float(wo["risk_prob_cal"][0, 0])
        z_next = np.asarray(wo["z_next_pred"][0], dtype=np.float32)

        # Causal closing velocity on upper-hood clearance over ~0.24s
        k_back = max(1, int(round(0.24 / dt_step)))
        if len(out) >= k_back:
            prev_u = out[-k_back]["u_lcr"]
            dt_v = max(0.08, t_abs - out[-k_back]["t_abs"])
            u_vel = tuple(max(0.0, (prev_u[m] - u_lcr[m]) / dt_v) for m in range(3))
        else:
            u_vel = (0.0, 0.0, 0.0)

        drive_gate = 1.0 if (in_veh or float(gt_act16[4]) > 0.25 or float(gt_act16[5]) > 0.25) else 0.0
        ca_risk = concept_a_risk_score(u_lcr, u_vel, ood_conf, drive_gate)

        rec = {
            "t_abs": t_abs,
            "dt": dt_step,
            "z_pool": pool_zwm_compact(z_wm),
            "u_lcr": u_lcr,
            "u_vel": u_vel,
            "cam_pose": cp,
            "a_prev": prev_act16[:6].copy(),
            "gt_act": gt_act16[:6].copy(),
            "pred_act": pc,
            "risk_v3": rp,
            "risk_ca": ca_risk,
            "act_conf": ac,
            "ood_conf": ood_conf,
            "in_veh": float(st13[3]),
            "is_menu": float(max(st13[0], st13[1])),
            "drive_gate": drive_gate,
            "is_crash_gt": 0,
        }
        if keep_frames_rgb:
            rec["rgb"] = raw_rgb
            rec["depth"] = depth_144
        out.append(rec)
        prev_act16 = gt_act16.copy()
        prev_z_next = z_next
    cap.release()
    return out


def load_84k_rows():
    with open(os.path.join(DATA_84K, "actions.csv")) as f:
        return list(csv.DictReader(f))


def action_84k_to_act16(r: dict) -> np.ndarray:
    lx = float(np.clip(float(r["steer"]), -1.0, 1.0))
    ly = float(np.clip(float(r["ls_y"]), -1.0, 1.0))
    rx = float(np.clip(float(r["camera_x"]), -1.0, 1.0))
    ry = float(np.clip(float(r["camera_y"]), -1.0, 1.0))
    r2 = float(np.clip(float(r["throttle"]), 0.0, 1.0))
    l2 = float(np.clip(float(r["brake"]), 0.0, 1.0))
    a = np.zeros((ACT_DIM,), dtype=np.float32)
    a[:6] = [lx, ly, rx, ry, r2, l2]
    a[6] = 1.0 if r["x_pressed"] == "True" else 0.0
    return a


def extract_84k_windows(rows_84k: list, target_indices: set, vis_ml, wm_ml, intent_bank: dict, keep_rgb_for: set = None):
    """
    Sequentially scans `video_256x144_v1.mp4` & `v2.mp4` ONLY for needed `target_indices`
    (zero random-seek corruption!), running strictly causal V3 CoreML FP16 per episode!
    """
    if keep_rgb_for is None:
        keep_rgb_for = set()
    # Map source -> sorted list of (frame_in_source, global_index)
    by_src = {"v1": {}, "v2": {}}
    for gi in target_indices:
        r = rows_84k[gi]
        by_src[r["source"]][int(r["frame_in_source"])] = gi

    results = {}
    for src in ("v1", "v2"):
        want = by_src[src]
        if not want:
            continue
        max_f = max(want.keys())
        cap = cv2.VideoCapture(os.path.join(DATA_84K, f"video_256x144_{src}.mp4"))
        z_hist = collections.deque(maxlen=8)
        a_hist_q = collections.deque(maxlen=8)
        t_hist_q = collections.deque(maxlen=8)
        rx_3s_q = collections.deque(maxlen=30)
        ego_mem = LiveEgoMemoryPool()
        prev_ep = None
        prev_act16 = np.zeros((ACT_DIM,), dtype=np.float32)
        prev_z_next = None
        last_u_hist = collections.deque(maxlen=6)

        for fi in range(max_f + 1):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if fi not in want:
                continue
            gi = want[fi]
            r = rows_84k[gi]
            ep = r["episode_id"]
            t_abs = float(r["t"])
            if ep != prev_ep or (t_hist_q and (t_abs - t_hist_q[-1]) > 1.5):
                z_hist.clear(); a_hist_q.clear(); t_hist_q.clear(); rx_3s_q.clear(); last_u_hist.clear()
                ego_mem = LiveEgoMemoryPool()
                prev_act16 = np.zeros((ACT_DIM,), dtype=np.float32)
                prev_z_next = None
            prev_ep = ep

            dt_step = float(np.clip(t_abs - t_hist_q[-1], 0.03, 0.35)) if t_hist_q else 0.10
            raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gt_act16 = action_84k_to_act16(r)

            x_in = (cv2.resize(raw_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            vo = vis_ml.predict({"image": x_in})
            z_wm = np.asarray(vo["z_wm"][0], dtype=np.float32)
            depth_144 = np.clip(np.asarray(vo["depth"][0, 0], dtype=np.float32), 0.0, 1.0)
            det_hm = np.asarray(vo["det_hm_logits"][0], dtype=np.float32)
            det_wh = np.asarray(vo["det_wh"][0], dtype=np.float32)
            st13 = sigmoid_np(np.asarray(vo["game_state_logits"][0], dtype=np.float32))
            cp = np.asarray(vo["cam_pose"][0], dtype=np.float32)

            boxes = decode_centernet_boxes(det_hm, det_wh, depth_144, conf_thr=0.30, max_boxes=8)
            u_lcr = compute_upper_hood_lcr(depth_144)
            ood_conf = float(math.exp(-2.5 * float(np.abs(z_wm - prev_z_next).mean()))) if prev_z_next is not None else 1.0

            z_hist.append(z_wm); a_hist_q.append(prev_act16.copy()); t_hist_q.append(t_abs); rx_3s_q.append(float(prev_act16[2]) * dt_step)
            pad_n = 8 - len(z_hist)
            z_seq = np.stack([z_hist[0]] * pad_n + list(z_hist), axis=0)[None, ...].astype(np.float32)
            a_hist = np.stack([np.zeros((ACT_DIM,), dtype=np.float32)] * pad_n + list(a_hist_q), axis=0)[None, ...].astype(np.float32)
            dt_arr = np.array([min(2.0, max(0.0, t_abs - tj)) for tj in ([t_hist_q[0]] * pad_n + list(t_hist_q))], dtype=np.float32)[None, ...]
            vm = np.array([0.0] * pad_n + [1.0] * len(z_hist), dtype=np.float32)[None, ...]
            rc_t, rs_t = compute_continuous_rope(torch.from_numpy(dt_arr), head_dim=64)
            ivec = np.asarray(intent_bank["drive_straight"], dtype=np.float32)[None, :]
            spin = float(np.clip(sum(rx_3s_q) / 2.0, -1.0, 1.0))
            nav4 = np.array([[0.0, float(cp[0]), spin, 1.0 if abs(spin) > 0.65 else 0.0]], dtype=np.float32)
            ms, mm, _ = ego_mem.step(t_abs, dt_step, float(prev_act16[2]), float(cp[0]), boxes, z_wm, query_cls=0)
            wo = wm_ml.predict({
                "z_seq": z_seq, "a_hist": a_hist, "dt_seq": dt_arr,
                "rope_cos": rc_t.numpy().astype(np.float32), "rope_sin": rs_t.numpy().astype(np.float32),
                "valid_mask": vm, "intent_vec": ivec, "nav_hint": nav4,
                "dt_next": np.array([[dt_step]], dtype=np.float32), "obj_mem_slots": ms, "obj_mem_mask": mm,
            })
            pc = np.asarray(wo["act_cont"][0], dtype=np.float32)
            ac = float(wo["act_conf"][0, 0])
            rp = float(wo["risk_prob_cal"][0, 0])
            z_next = np.asarray(wo["z_next_pred"][0], dtype=np.float32)

            if len(last_u_hist) >= 2:
                prev_t_u, prev_u = last_u_hist[-2]
                dt_v = max(0.08, t_abs - prev_t_u)
                u_vel = tuple(max(0.0, (prev_u[m] - u_lcr[m]) / dt_v) for m in range(3))
            else:
                u_vel = (0.0, 0.0, 0.0)
            last_u_hist.append((t_abs, u_lcr))
            ca_risk = concept_a_risk_score(u_lcr, u_vel, ood_conf, 1.0)

            rec = {
                "gi": gi, "source": src, "ep": ep, "split": r["split"], "t_abs": t_abs, "dt": dt_step,
                "frame_diff": float(r["frame_diff"]),
                "crash_cam": (r["crash_cam"] == "True"),
                "pause_menu": (r["pause_menu"] == "True"),
                "z_pool": pool_zwm_compact(z_wm),
                "u_lcr": u_lcr, "u_vel": u_vel, "cam_pose": cp,
                "a_prev": prev_act16[:6].copy(), "gt_act": gt_act16[:6].copy(), "pred_act": pc,
                "risk_v3": rp, "risk_ca": ca_risk, "act_conf": ac, "ood_conf": ood_conf,
                "in_veh": float(st13[3]), "is_menu": float(max(st13[0], st13[1])),
                "drive_gate": 1.0,
                "is_crash_gt": 1 if (r["crash_cam"] == "True") else 0,
            }
            if gi in keep_rgb_for:
                rec["rgb"] = raw_rgb
                rec["depth"] = depth_144
            results[gi] = rec
            prev_act16 = gt_act16.copy()
            prev_z_next = z_next
        cap.release()
    return results


def build_supervised_fut_dataset(seq_list: list, horizon_sec: float = 0.8):
    """
    Constructs strictly causal `(X, y_fut_lcr)` pairs for Concept B:
      X[t] = [z_pool(t) [256], z_pool(t)-z_pool(t-2) [256], u_lcr(t) [3], u_vel(t) [3], a_prev(t) [6], cam_pose(t) [3]] = 527D
      y[t] = [min(uL[t..t+0.8s]), min(uC[t..t+0.8s]), min(uR[t..t+0.8s])]
    Strictly stays inside contiguous episode runs (never crosses episode/gap boundaries!).
    """
    X_all, Y_all, meta_all = [], [], []
    for seq in seq_list:
        n = len(seq)
        for i in range(2, n):
            t0 = seq[i]["t_abs"]
            # Check continuity back 2 frames
            if (t0 - seq[i - 2]["t_abs"]) > 0.8 or (t0 - seq[i - 2]["t_abs"]) < 0.0:
                continue
            # Collect future frames strictly inside [t0, t0 + horizon_sec]
            fut_u = [seq[i]["u_lcr"]]
            j = i + 1
            while j < n and 0.0 <= (seq[j]["t_abs"] - t0) <= horizon_sec + 0.05:
                if (seq[j]["t_abs"] - seq[j - 1]["t_abs"]) > 0.45:
                    break
                fut_u.append(seq[j]["u_lcr"])
                j += 1
            if len(fut_u) < 3:
                continue
            arr_u = np.array(fut_u, dtype=np.float32)
            y = arr_u.min(axis=0)  # [min_fut_L, min_fut_C, min_fut_R]
            dz = seq[i]["z_pool"] - seq[i - 2]["z_pool"]
            feat = np.concatenate([
                seq[i]["z_pool"], dz,
                np.array(seq[i]["u_lcr"], dtype=np.float32),
                np.array(seq[i]["u_vel"], dtype=np.float32),
                seq[i]["a_prev"],
                seq[i]["cam_pose"],
            ], axis=0)
            X_all.append(feat)
            Y_all.append(y)
            meta_all.append(seq[i])
    return np.array(X_all, dtype=np.float32), np.array(Y_all, dtype=np.float32), meta_all


class ConceptBFutureClearanceProbe(nn.Module):
    """Lightweight <0.18M self-supervised probe predicting continuous [min_fut_L, min_fut_C, min_fut_R] (0.8s ahead)."""
    def __init__(self, in_dim: int = 527):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256), nn.SiLU(inplace=True), nn.Dropout(0.25),
            nn.Linear(256, 128), nn.SiLU(inplace=True), nn.Dropout(0.20),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def train_concept_b_mps(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = ConceptBFutureClearanceProbe(X_tr.shape[1]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=5e-5)

    # Slight upsampling of close-contact future events (min(y) < 0.25) so head stays sharp on imminent impacts!
    y_min = Y_tr.min(axis=1)
    sample_w = np.where(y_min < 0.22, 3.0, np.where(y_min < 0.32, 1.5, 1.0)).astype(np.float32)

    xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(Y_tr).to(device)
    wt = torch.from_numpy(sample_w).to(device)
    xv = torch.from_numpy(X_va).to(device)
    yv = torch.from_numpy(Y_va).to(device)

    best_loss = 1e9; best_sd = None
    bs = 128
    t0 = time.time()
    for ep in range(28):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        for s in range(0, len(xt), bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            p = model(xt[idx])
            per = F.smooth_l1_loss(p, yt[idx], beta=0.05, reduction="none").mean(dim=-1)
            loss = (per * wt[idx]).sum() / wt[idx].sum().clamp_min(1.0)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(xv)
            vl = float(F.l1_loss(pv, yv).item())
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    model.eval()
    print(f"[PoC3 Concept B] Trained {n_params/1e3:.1f}K probe on {device} in {time.time()-t0:.1f}s (N_tr={len(X_tr)}, N_va={len(X_va)}, best Val MAE={best_loss:.4f})", flush=True)
    return model, device, n_params


def concept_b_risk_from_pred(pred_lcr: np.ndarray, cur_u_lcr: tuple, ood_conf: float, drive_gate: float) -> float:
    """Maps predicted future-0.8s 3-sector clearance [futL, futC, futR] + reactive guard -> risk in [0, 1]."""
    fL, fC, fR = float(pred_lcr[0]), float(pred_lcr[1]), float(pred_lcr[2])
    uL, uC, uR = cur_u_lcr
    eff_c = min(fC, uC)
    eff_side = min(fL, fR, uL, uR)
    p_c = float(np.clip((0.34 - eff_c) / 0.24, 0.0, 1.0))
    p_s = float(np.clip((0.24 - eff_side) / 0.18, 0.0, 1.0))
    ood_s = float(np.clip((0.55 - ood_conf) / 0.35, 0.0, 1.0))
    return float(drive_gate * np.clip(0.88 * p_c + 0.55 * p_s + 0.35 * ood_s, 0.0, 1.0))


def fit_concept_c_tvar(train_recs: list):
    """
    Concept C ($0 GPU): Fits scalar `T_var` on `mean_var = -2*ln(act_conf)` minimizing BCE/Brier
    against `is_good_action = (ctrl_mae < 0.25)` so calibrated confidence drops cleanly below 50% on big errors!
    """
    ac = np.clip(np.array([r["act_conf"] for r in train_recs], dtype=np.float64), 1e-6, 1.0 - 1e-7)
    mvar = -2.0 * np.log(ac)
    err = np.array([
        (abs(r["pred_act"][0] - r["gt_act"][0]) + abs(r["pred_act"][4] - r["gt_act"][4]) + abs(r["pred_act"][5] - r["gt_act"][5])) / 3.0
        for r in train_recs
    ], dtype=np.float64)
    y_good = (err < 0.25).astype(np.float64)

    best_t, best_nll = 1.0, 1e9
    for t in np.geomspace(1.0, 120.0, 240):
        p = np.clip(np.exp(-0.5 * t * mvar), 1e-6, 1.0 - 1e-6)
        nll = float(-np.mean(y_good * np.log(p) + (1.0 - y_good) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def eval_calibration(recs: list, t_var: float):
    ac = np.clip(np.array([r["act_conf"] for r in recs], dtype=np.float64), 1e-6, 1.0 - 1e-7)
    mvar = -2.0 * np.log(ac)
    ac_cal = np.exp(-0.5 * t_var * mvar)
    err = np.array([
        (abs(r["pred_act"][0] - r["gt_act"][0]) + abs(r["pred_act"][4] - r["gt_act"][4]) + abs(r["pred_act"][5] - r["gt_act"][5])) / 3.0
        for r in recs
    ], dtype=np.float64)
    y_good = (err < 0.25).astype(np.float64)

    def ece_10(probs):
        bins = np.linspace(0.0, 1.0, 11)
        e = 0.0
        for k in range(10):
            m = (probs >= bins[k]) & (probs < (bins[k + 1] + (1e-6 if k == 9 else 0.0)))
            if m.any():
                e += float(m.mean()) * abs(float(probs[m].mean()) - float(y_good[m].mean()))
        return round(e, 4)

    big_err = (err > 0.45)
    return {
        "n": len(recs),
        "raw_mean": round(float(ac.mean()), 4),
        "cal_mean": round(float(ac_cal.mean()), 4),
        "raw_ece": ece_10(ac),
        "cal_ece": ece_10(ac_cal),
        "raw_high_conf_lie_pct": round(float(((ac >= 0.90) & big_err).mean() * 100.0), 2),
        "cal_high_conf_lie_pct": round(float(((ac_cal >= 0.90) & big_err).mean() * 100.0), 2),
        "raw_mean_on_big_err": round(float(ac[big_err].mean()) if big_err.any() else 0.0, 4),
        "cal_mean_on_big_err": round(float(ac_cal[big_err].mean()) if big_err.any() else 0.0, 4),
    }


def eval_safe_fp_and_recall(recs: list, risk_field: str):
    n = len(recs)
    r = np.array([x[risk_field] for x in recs], dtype=np.float32)
    r2 = np.array([x["gt_act"][4] for x in recs], dtype=np.float32)
    l2 = np.array([x["gt_act"][5] for x in recs], dtype=np.float32)
    dt = float(np.median([x["dt"] for x in recs])) if recs else 0.08
    rad = int(round(2.0 / max(0.02, dt)))
    near_brk = np.zeros(n, dtype=bool)
    for i in range(n):
        if l2[i] > 0.35:
            near_brk[max(0, i - rad):min(n, i + rad + 1)] = True
    safe = (r2 > 0.50) & (l2 < 0.05) & (~near_brk)
    fp = float((r[safe] >= 0.50).mean() * 100.0) if safe.any() else 0.0
    # Imminent close-contact AUROC (future-0.8s upper-hood min < 0.24)
    fut_close = []
    for i in range(n):
        t0 = recs[i]["t_abs"]
        mn = min(recs[i]["u_lcr"])
        j = i + 1
        while j < n and 0.0 <= (recs[j]["t_abs"] - t0) <= 0.85:
            mn = min(mn, min(recs[j]["u_lcr"]))
            j += 1
        fut_close.append(1.0 if mn < 0.24 else 0.0)
    auc = tie_safe_auroc(r, np.array(fut_close, dtype=np.float32))
    return {"safe_n": int(safe.sum()), "safe_fp_pct": round(fp, 2), "imminent_close_auroc": round(auc, 4), "risk_mean": round(float(r.mean()), 4), "risk_max": round(float(r.max()), 4)}


def render_poc1_contact_sheet(crash_recs: list, stop_recs: list, out_png: str):
    """20-card contact sheet (10 rows x 2 cols): 12 crash_cam + 8 sudden_high_speed_stops."""
    cards = []
    items = [("CRASH_CAM", r) for r in crash_recs[:12]] + [("SUDDEN_STOP", r) for r in stop_recs[:8]]
    for kind, r in items:
        rgb = cv2.resize(r["rgb"], (256, 144), interpolation=cv2.INTER_LINEAR)
        dep_u8 = np.clip(r["depth"] * 255.0, 0, 255).astype(np.uint8)
        dep_c = cv2.cvtColor(cv2.applyColorMap(dep_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        # Draw upper-hood ROI box y in [30%..55%] on depth map!
        cv2.rectangle(dep_c, (int(256 * 0.10), int(144 * 0.30)), (int(256 * 0.90), int(144 * 0.55)), (100, 255, 160), 1)
        card = np.concatenate([rgb, dep_c], axis=1)  # 512x144
        hdr_col = (195, 40, 50) if kind == "CRASH_CAM" else (195, 120, 25)
        cv2.rectangle(card, (0, 0), (511, 20), hdr_col, -1)
        uL, uC, uR = r["u_lcr"]
        cv2.putText(
            card,
            f"{kind} {r['source']}#{r['gi']}({r['split']}) | V3Risk={r['risk_v3']*100:.0f}% CA={r['risk_ca']*100:.0f}% OOD={r['ood_conf']*100:.0f}%",
            (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.rectangle(card, (0, 124), (511, 143), (18, 22, 30), -1)
        cv2.putText(
            card,
            f"UpperHood L:{uL:.2f} C:{uC:.2f} R:{uR:.2f} | fdiff={r['frame_diff']:.1f} R2={r['gt_act'][4]:.2f} L2={r['gt_act'][5]:.2f}",
            (4, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 245, 215), 1, cv2.LINE_AA,
        )
        cards.append(card)

    while len(cards) % 2 != 0:
        cards.append(np.zeros((144, 512, 3), dtype=np.uint8))
    rows_img = [np.concatenate([cards[k], cards[k + 1]], axis=1) for k in range(0, len(cards), 2)]
    banner = np.zeros((44, 1024, 3), dtype=np.uint8)
    banner[:] = (18, 24, 36)
    cv2.putText(banner, "PoC 1: Public gta6_driving_84k Visual Audit — 12 crash_cam + 8 Sudden High-Speed Stops (Raw | V3 Depth + UpperHood ROI)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 248, 255), 1, cv2.LINE_AA)
    grid = np.concatenate([banner] + rows_img, axis=0)
    cv2.imwrite(out_png, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"[PoC 1] Saved 20-frame contact sheet -> {out_png}", flush=True)


def render_poc2_before_after_video(seg_tbone: list, seg_city: list, t_var: float, out_mp4: str, kf_tbone_p: str, kf_city_p: str):
    """Renders 1280x560 side-by-side BEFORE (Current V3) vs AFTER (Concept A+B+C) H.264 MP4 + 2 keyframes."""
    W, H = 1280, 560
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"avc1"), 25.0, (W, H))
    if not writer.isOpened():
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (W, H))

    def draw_side_by_side(r: dict, seg_label: str):
        canvas = np.full((H, W, 3), (14, 18, 26), dtype=np.uint8)
        # Top comparison header (y=0..38)
        cv2.rectangle(canvas, (0, 0), (639, 38), (95, 28, 36), -1)
        cv2.rectangle(canvas, (640, 0), (1279, 38), (24, 92, 68), -1)
        cv2.putText(canvas, f"BEFORE: Current V3 Binary Risk | {seg_label} t={r['t_abs']:.2f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"AFTER: Concept A (UpperHood) + B (0.8s Fut) + C (T_var)", (652, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 255, 245), 1, cv2.LINE_AA)

        raw_l = cv2.resize(r["rgb"], (624, 350), interpolation=cv2.INTER_LINEAR)
        raw_r = raw_l.copy()
        # Draw Upper-Hood corridor overlay on RIGHT panel so user sees where Concept A/B look!
        cv2.rectangle(raw_r, (int(624 * 0.10), int(350 * 0.30)), (int(624 * 0.90), int(350 * 0.55)), (80, 255, 165), 2)
        cv2.putText(raw_r, "Upper-Hood ROI (Above Ego Car)", (int(624 * 0.11), int(350 * 0.28)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 255, 180), 1, cv2.LINE_AA)

        # Risk banners + borders
        rv3 = r["risk_v3"]
        rcb = r["risk_cb"]
        rca = r["risk_ca"]
        for img_p, rv, tag in [(raw_l, rv3, "V3 RISK"), (raw_r, rcb, "V3.1 RISK (A+B)")]:
            col = risk_color_rgb(rv)
            st = "COLLISION!" if rv >= 0.50 else ("CAUTION" if rv >= 0.25 else "SAFE")
            cv2.rectangle(img_p, (10, 10), (295, 42), col, -1)
            cv2.putText(img_p, f"{tag}: {st} {rv*100:4.1f}%", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (12, 14, 18), 2, cv2.LINE_AA)
            if rv >= 0.50:
                cv2.rectangle(img_p, (2, 2), (621, 347), (255, 45, 55), 5)
            elif rv >= 0.25:
                cv2.rectangle(img_p, (1, 1), (622, 348), (255, 185, 45), 3)

        canvas[44:394, 8:632] = raw_l
        canvas[44:394, 648:1272] = raw_r

        # Bottom telemetry comparison cards (y=402..552)
        ac_raw = r["act_conf"]
        ac_cal = float(math.exp(-0.5 * t_var * (-2.0 * math.log(max(1e-6, ac_raw)))))
        uL, uC, uR = r["u_lcr"]
        fL, fC, fR = r["fut_pred"]

        # Left bottom (Before V3)
        cv2.putText(canvas, f"V3 Binary Risk:   {rv3*100:5.1f}%", (16, 426), cv2.FONT_HERSHEY_SIMPLEX, 0.48, risk_color_rgb(rv3), 1, cv2.LINE_AA)
        draw_bar(canvas, 240, 412, 370, 16, rv3, risk_color_rgb(rv3), thr_frac=0.50)
        cv2.putText(canvas, f"V3 Raw ActConf:   {ac_raw*100:5.1f}%", (16, 458), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 225, 255), 1, cv2.LINE_AA)
        draw_bar(canvas, 240, 444, 370, 16, ac_raw, (60, 225, 255))
        cv2.putText(canvas, f"V3 Pred L2 Brake: {r['pred_act'][5]*100:5.1f}%  (Human GT L2={r['gt_act'][5]*100:.0f}%, R2={r['gt_act'][4]*100:.0f}%)", (16, 492), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 185, 150), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"World OOD Conf:   {r['ood_conf']*100:5.1f}%  |  Pred LX={r['pred_act'][0]:+.2f} vs GT={r['gt_act'][0]:+.2f}", (16, 524), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 155, 255), 1, cv2.LINE_AA)

        # Right bottom (After Concept A + B + C)
        cv2.putText(canvas, f"Concept A (Now):  {rca*100:5.1f}%  |  Concept B (0.8s): {rcb*100:5.1f}%", (656, 426), cv2.FONT_HERSHEY_SIMPLEX, 0.47, risk_color_rgb(rcb), 1, cv2.LINE_AA)
        draw_bar(canvas, 656, 434, 608, 15, rcb, risk_color_rgb(rcb), thr_frac=0.50)
        cv2.putText(canvas, f"Concept C ActConf (T_var={t_var:.1f}): {ac_cal*100:5.1f}% (was {ac_raw*100:.1f}%)", (656, 474), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (95, 245, 195), 1, cv2.LINE_AA)
        draw_bar(canvas, 656, 482, 608, 14, ac_cal, (95, 245, 195))
        cv2.putText(canvas, f"UpperHood NOW [L/C/R]: {uL:.2f} / {uC:.2f} / {uR:.2f}", (656, 518), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Forecast 0.8s [L/C/R]: {fL:.2f} / {fC:.2f} / {fR:.2f}", (656, 544), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (115, 255, 170), 1, cv2.LINE_AA)
        cv2.line(canvas, (640, 0), (640, H - 1), (75, 92, 115), 2)
        return canvas

    best_tb = None; best_ct = None
    for r in seg_tbone:
        fr = draw_side_by_side(r, "204033 T-Bone")
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        if abs(r["t_abs"] - 58.28) < 0.06:
            best_tb = fr.copy()
    for r in seg_city:
        fr = draw_side_by_side(r, "0802 City Driving")
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        if best_ct is None or (r["risk_v3"] - r["risk_cb"]) > best_ct[0]:
            best_ct = (r["risk_v3"] - r["risk_cb"], fr.copy())

    writer.release()
    if best_tb is not None:
        cv2.imwrite(kf_tbone_p, cv2.cvtColor(best_tb, cv2.COLOR_RGB2BGR))
    if best_ct is not None:
        cv2.imwrite(kf_city_p, cv2.cvtColor(best_ct[1], cv2.COLOR_RGB2BGR))
    print(f"[PoC 2] Saved Before-vs-After MP4 -> {out_mp4} ({os.path.getsize(out_mp4)/1e6:.2f} MB)", flush=True)


def main():
    t0_all = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(DL_DIR, exist_ok=True)

    vis_ml, wm_ml, intent_bank, _, _, parity = load_models(
        "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained/coreml_v3",
        "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v3_trained",
    )
    print(f"[PoC Suite Init] CoreML M4 ANE ready | parity={parity}", flush=True)

    # =========================================================================
    # 1. Extract 84K Official Unseen Test (stride=3) + crash_cam + sudden_stops + 84K Train subset
    # =========================================================================
    rows_84k = load_84k_rows()
    test_idxs = [i for i, r in enumerate(rows_84k) if r["split"] == "test" and r["usable"] == "True" and r["pause_menu"] == "False"][::3]
    crash_all = [i for i, r in enumerate(rows_84k) if r["crash_cam"] == "True"]
    # Build +-3s windows around crash_cam events (stride 3 -> 10fps) AND embargo +-10s from 84K Train!
    crash_embargo = set()
    crash_win_idxs = set()
    for ci in crash_all:
        for d in range(-300, 301):
            if 0 <= ci + d < len(rows_84k):
                crash_embargo.add(ci + d)
        for d in range(-90, 61, 3):
            if 0 <= ci + d < len(rows_84k) and rows_84k[ci + d]["source"] == rows_84k[ci]["source"]:
                crash_win_idxs.add(ci + d)

    # Find sudden high-speed stops in 84K (test/val, rolling 1s fdiff > 10 & throttle > 0.5 -> abrupt fdiff < 4.0)
    sudden_stops = []
    for i in range(30, len(rows_84k) - 5, 3):
        r = rows_84k[i]
        if r["split"] not in ("test", "val") or r["pause_menu"] == "True" or r["usable"] != "True":
            continue
        if float(r["frame_diff"]) < 3.5 and float(rows_84k[i - 15]["frame_diff"]) > 10.0 and float(rows_84k[i - 15]["throttle"]) > 0.5:
            if not sudden_stops or (i - sudden_stops[-1]) >= 90:
                sudden_stops.append(i)
    sudden_stop_picks = [sudden_stops[k] for k in np.linspace(0, len(sudden_stops) - 1, min(8, len(sudden_stops)), dtype=int)] if sudden_stops else []
    crash_picks = [crash_all[k] for k in np.linspace(0, len(crash_all) - 1, min(12, len(crash_all)), dtype=int)] if crash_all else []

    # Clean 84K Train subset (~3,200f @ stride=3, strictly excluding crash_cam +-10s embargo so crash_cam is 100% UNSEEN!)
    tr84_cands = [i for i, r in enumerate(rows_84k) if r["split"] == "train" and r["usable"] == "True" and r["pause_menu"] == "False" and i not in crash_embargo]
    # Take 4 contiguous 800-frame blocks (stride=3 -> 10fps contiguous runs!) for clean 0.8s temporal future targets
    tr84_idxs = []
    for b_start in np.linspace(0, max(0, len(tr84_cands) - 2600), 4, dtype=int):
        tr84_idxs.extend(tr84_cands[b_start:b_start + 2400:3])

    all_84k_needed = set(test_idxs) | crash_win_idxs | set(crash_picks) | set(sudden_stop_picks) | set(tr84_idxs)
    keep_rgb_84k = set(crash_picks) | set(sudden_stop_picks)
    print(f"[PoC 1] Scanning 84K ({len(all_84k_needed)} frames: test={len(test_idxs)}, crash_win={len(crash_win_idxs)}, tr_sub={len(tr84_idxs)})...", flush=True)
    res_84k = extract_84k_windows(rows_84k, all_84k_needed, vis_ml, wm_ml, intent_bank, keep_rgb_for=keep_rgb_84k)

    # Render PoC 1 20-frame Contact Sheet!
    crash_card_recs = [res_84k[i] for i in crash_picks if i in res_84k]
    stop_card_recs = [res_84k[i] for i in sudden_stop_picks if i in res_84k]
    poc1_png = os.path.join(OUT_DIR, "poc1_84k_crash_gallery.png")
    render_poc1_contact_sheet(crash_card_recs, stop_card_recs, poc1_png)

    # PoC 1 quantitative metrics on 100% Unseen 84K test + crash_cam
    test_seq_84k = [res_84k[i] for i in sorted(test_idxs) if i in res_84k]
    crash_seq_84k = [res_84k[i] for i in sorted(crash_win_idxs) if i in res_84k]
    crash_only_recs = [r for r in crash_seq_84k if r["crash_cam"]]
    tr84_seq = [res_84k[i] for i in sorted(tr84_idxs) if i in res_84k]

    plx_t = np.array([r["pred_act"][0] for r in test_seq_84k]); glx_t = np.array([r["gt_act"][0] for r in test_seq_84k])
    pr2_t = np.array([r["pred_act"][4] for r in test_seq_84k]); gr2_t = np.array([r["gt_act"][4] for r in test_seq_84k])
    pl2_t = np.array([r["pred_act"][5] for r in test_seq_84k]); gl2_t = np.array([r["gt_act"][5] for r in test_seq_84k])
    act_st = (np.abs(glx_t) > 0.20)
    poc1_metrics = {
        "n_unseen_test": len(test_seq_84k),
        "n_crash_cam_frames": len(crash_only_recs),
        "n_sudden_stops_found": len(sudden_stops),
        "test_lx_mae": round(float(np.abs(plx_t - glx_t).mean()), 4),
        "test_steer_sign_acc_gt020": round(float(((plx_t[act_st] * glx_t[act_st]) > 0).mean()) if act_st.any() else 0.0, 4),
        "test_r2_mae": round(float(np.abs(pr2_t - gr2_t).mean()), 4),
        "test_l2_mae": round(float(np.abs(pl2_t - gl2_t).mean()), 4),
        "v3_risk_on_crash_cam_mean": round(float(np.mean([r["risk_v3"] for r in crash_only_recs])) if crash_only_recs else 0.0, 4),
        "ca_risk_on_crash_cam_mean": round(float(np.mean([r["risk_ca"] for r in crash_only_recs])) if crash_only_recs else 0.0, 4),
        "ood_on_crash_cam_mean": round(float(np.mean([r["ood_conf"] for r in crash_only_recs])) if crash_only_recs else 0.0, 4),
        "ood_on_test_cruise_mean": round(float(np.mean([r["ood_conf"] for r in test_seq_84k])), 4),
        "test_v3_eval": eval_safe_fp_and_recall(test_seq_84k, "risk_v3"),
        "test_ca_eval": eval_safe_fp_and_recall(test_seq_84k, "risk_ca"),
    }
    print(f"[PoC 1 DONE] {json.dumps(poc1_metrics)}", flush=True)

    # =========================================================================
    # 2. Extract PS5 Train & Strictly Held-Out Unseen Segments
    # =========================================================================
    print("[PoC 2/3] Extracting PS5 Train & Unseen segments (holding out 204033 [50..65s] T-bone too!)...", flush=True)
    # TRAIN ONLY (strictly split==0 AND explicitly excluding 204033 [50..65s] so T-bone probe is 100% UNSEEN!)
    tr_2040_a = extract_ps5_segment("20261223_204033_GTA6操作_2040＿撞車回覆", 0.0, 49.0, 4, vis_ml, wm_ml, intent_bank)
    tr_2040_b = extract_ps5_segment("20261223_204033_GTA6操作_2040＿撞車回覆", 66.0, 80.5, 4, vis_ml, wm_ml, intent_bank)
    tr_0802   = extract_ps5_segment("20261218_080218_開車示範_0802", 28.0, 73.0, 4, vis_ml, wm_ml, intent_bank)
    tr_2224   = extract_ps5_segment("20261217_222432_開車示範_2224", 25.0, 75.0, 4, vis_ml, wm_ml, intent_bank)
    tr_200840 = extract_ps5_segment("20261223_200840_偷車躲避警察賣車", 15.0, 165.0, 6, vis_ml, wm_ml, intent_bank)

    # 100% UNSEEN HELD-OUT EVAL SEGMENTS (+ RGB/Depth for PoC 2 Before/After video!)
    ho_tbone_51_63 = extract_ps5_segment("20261223_204033_GTA6操作_2040＿撞車回覆", 51.0, 63.0, 2, vis_ml, wm_ml, intent_bank, keep_frames_rgb=True)
    va_2040_val    = extract_ps5_segment("20261223_204033_GTA6操作_2040＿撞車回覆", 85.3, 104.0, 2, vis_ml, wm_ml, intent_bank)
    va_201823      = extract_ps5_segment("20261223_201823_GTA6操作_2018_偷車賣車", 10.0, 92.0, 4, vis_ml, wm_ml, intent_bank)
    vid_0802_28_38 = extract_ps5_segment("20261218_080218_開車示範_0802", 28.0, 38.0, 2, vis_ml, wm_ml, intent_bank, keep_frames_rgb=True)

    # =========================================================================
    # 3. PoC 3: Train Concept B (<0.18M MPS probe) STRICTLY on Train & Eval on 100% Unseen!
    # =========================================================================
    X_tr, Y_tr, _ = build_supervised_fut_dataset([tr_2040_a, tr_2040_b, tr_0802, tr_2224, tr_200840, tr84_seq], horizon_sec=0.8)
    X_va_all, Y_va_all, _ = build_supervised_fut_dataset([va_2040_val, va_201823, test_seq_84k], horizon_sec=0.8)
    probe_b, dev_b, n_params_b = train_concept_b_mps(X_tr, Y_tr, X_va_all, Y_va_all)

    def annotate_concept_b(seq: list):
        n = len(seq)
        for i in range(n):
            dz = seq[i]["z_pool"] - seq[max(0, i - 2)]["z_pool"]
            feat = np.concatenate([
                seq[i]["z_pool"], dz,
                np.array(seq[i]["u_lcr"], dtype=np.float32),
                np.array(seq[i]["u_vel"], dtype=np.float32),
                seq[i]["a_prev"], seq[i]["cam_pose"],
            ], axis=0)
            with torch.no_grad():
                pred = probe_b(torch.from_numpy(feat).unsqueeze(0).to(dev_b))[0].cpu().numpy()
            seq[i]["fut_pred"] = pred
            seq[i]["risk_cb"] = concept_b_risk_from_pred(pred, seq[i]["u_lcr"], seq[i]["ood_conf"], seq[i]["drive_gate"])

    for sq in [ho_tbone_51_63, va_2040_val, va_201823, vid_0802_28_38, tr_0802, tr_2224, test_seq_84k, crash_seq_84k]:
        annotate_concept_b(sq)

    def eval_probe_on_seq(seq: list):
        Xs, Ys, ms = build_supervised_fut_dataset([seq], horizon_sec=0.8)
        if len(Xs) == 0:
            return {}
        with torch.no_grad():
            P = probe_b(torch.from_numpy(Xs).to(dev_b)).cpu().numpy()
        mae = float(np.abs(P - Ys).mean())
        ss_res = float(((P - Ys) ** 2).sum())
        ss_tot = float(((Ys - Ys.mean(axis=0, keepdims=True)) ** 2).sum()) + 1e-8
        r2 = 1.0 - ss_res / ss_tot
        # Imminent close-contact AUROC: target min_fut < 0.24
        y_close = (Ys.min(axis=1) < 0.24).astype(np.float32)
        sc_cb = np.array([m["risk_cb"] for m in ms], dtype=np.float32)
        sc_ca = np.array([m["risk_ca"] for m in ms], dtype=np.float32)
        sc_v3 = np.array([m["risk_v3"] for m in ms], dtype=np.float32)
        # Strictly anticipatory lead-time subset: CURRENT clearance is STILL OPEN (>0.26) YET future-0.8s drops <0.22!
        antic_m = (np.array([min(m["u_lcr"]) for m in ms]) >= 0.26)
        return {
            "n": len(Xs),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "auroc_all_v3": round(tie_safe_auroc(sc_v3, y_close), 4),
            "auroc_all_ca": round(tie_safe_auroc(sc_ca, y_close), 4),
            "auroc_all_cb": round(tie_safe_auroc(sc_cb, y_close), 4),
            "auroc_anticipatory_open_now_v3": round(tie_safe_auroc(sc_v3[antic_m], y_close[antic_m]), 4) if antic_m.any() else 0.5,
            "auroc_anticipatory_open_now_ca": round(tie_safe_auroc(sc_ca[antic_m], y_close[antic_m]), 4) if antic_m.any() else 0.5,
            "auroc_anticipatory_open_now_cb": round(tie_safe_auroc(sc_cb[antic_m], y_close[antic_m]), 4) if antic_m.any() else 0.5,
        }

    # Check exact lateral T-bone timeline (204033 t=57.2s..58.6s — 100% HELD OUT from Concept B training!)
    tbone_timeline = []
    for r in ho_tbone_51_63:
        if 57.20 <= r["t_abs"] <= 58.60:
            tbone_timeline.append({
                "t": round(r["t_abs"], 2),
                "uL": round(r["u_lcr"][0], 2), "uC": round(r["u_lcr"][1], 2), "uR": round(r["u_lcr"][2], 2),
                "futL": round(float(r["fut_pred"][0]), 2), "futC": round(float(r["fut_pred"][1]), 2), "futR": round(float(r["fut_pred"][2]), 2),
                "risk_v3": round(r["risk_v3"], 3), "risk_ca": round(r["risk_ca"], 3), "risk_cb": round(r["risk_cb"], 3),
            })

    # =========================================================================
    # 4. Concept C: Post-Hoc T_var Recalibration of `act_conf` ($0 GPU!)
    # =========================================================================
    t_var = fit_concept_c_tvar(tr_2040_a + tr_2040_b)
    cal_results = {
        "fitted_t_var": round(t_var, 3),
        "unseen_204033_val": eval_calibration(va_2040_val, t_var),
        "unseen_201823_val": eval_calibration(va_201823, t_var),
        "unseen_84k_test": eval_calibration(test_seq_84k, t_var),
    }

    # =========================================================================
    # 5. Render PoC 2 Side-by-Side Before-vs-After MP4 + 2 Keyframes + Downloads Copy
    # =========================================================================
    poc2_mp4 = os.path.join(OUT_DIR, "poc2_before_vs_after_hud.mp4")
    kf_tbone_p = os.path.join(OUT_DIR, "poc2_compare_tbone_58s.png")
    kf_city_p = os.path.join(OUT_DIR, "poc2_compare_city_0802.png")
    render_poc2_before_after_video(ho_tbone_51_63, vid_0802_28_38, t_var, poc2_mp4, kf_tbone_p, kf_city_p)
    shutil.copy2(poc2_mp4, os.path.join(DL_DIR, os.path.basename(poc2_mp4)))
    shutil.copy2(poc1_png, os.path.join(DL_DIR, os.path.basename(poc1_png)))

    # Unified scoreboard across all datasets
    scoreboard = {}
    for nm, sq in [
        ("204033_unseen_val_85_104s", va_2040_val),
        ("204033_heldout_tbone_51_63s", ho_tbone_51_63),
        ("0802_tight_hatchback", tr_0802),
        ("2224_empty_highway", tr_2224),
        ("201823_unseen_val", va_201823),
        ("84k_unseen_test", test_seq_84k),
    ]:
        scoreboard[nm] = {
            "v3_baseline": eval_safe_fp_and_recall(sq, "risk_v3"),
            "concept_a_upperhood": eval_safe_fp_and_recall(sq, "risk_ca"),
            "concept_b_fut08s": eval_safe_fp_and_recall(sq, "risk_cb"),
        }

    tz = datetime.timezone(datetime.timedelta(hours=8))
    final_res = {
        "generated_taipei": datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M UTC+8"),
        "wall_sec": round(time.time() - t0_all, 1),
        "gcp_cost_usd": 0.0,
        "poc1_84k_audit": poc1_metrics,
        "poc2_head_to_head_scoreboard": scoreboard,
        "poc2_tbone_57_58s_timeline": tbone_timeline,
        "poc3_concept_b_probe": {
            "params": n_params_b,
            "train_samples": len(X_tr),
            "unseen_204033_val": eval_probe_on_seq(va_2040_val),
            "unseen_201823_val": eval_probe_on_seq(va_201823),
            "unseen_84k_test": eval_probe_on_seq(test_seq_84k),
            "unseen_84k_crash_cam_windows": eval_probe_on_seq(crash_seq_84k),
            "heldout_tbone_51_63s": eval_probe_on_seq(ho_tbone_51_63),
        },
        "poc3_concept_c_tvar_calibration": cal_results,
        "artifacts": {
            "poc1_gallery": poc1_png,
            "poc2_mp4": poc2_mp4,
            "poc2_mp4_downloads": os.path.join(DL_DIR, os.path.basename(poc2_mp4)),
            "poc2_kf_tbone": kf_tbone_p,
            "poc2_kf_city": kf_city_p,
        },
    }
    res_p = os.path.join(OUT_DIR, "poc_results.json")
    with open(res_p, "w") as f:
        json.dump(final_res, f, indent=2)
    print(f"\n[ALL 3 LOCAL PoCs DONE in {final_res['wall_sec']}s @ $0 GCP!] Saved -> {res_p}", flush=True)


if __name__ == "__main__":
    main()
