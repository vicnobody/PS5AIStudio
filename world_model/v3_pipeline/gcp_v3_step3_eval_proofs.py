#!/usr/bin/env python3
"""
V3 Stage 3 — Visual & Video Proof Generator on UNSEEN Val/Test (`gcp_v3_step3_eval_proofs.py`):
Generates 3 irrefutable proof strips + MP4 videos + `v3_eval_summary.json` on unseen Val/Test (`split_id in (1, 2)`):
  1. Counterfactual Action-Sensitivity Proof (`v3_counterfactual_proof.jpg` & `.mp4`):
     - 6 diverse Val driving/walking scenes x 7 panels:
       `Current Frame` | `GT Next Frame` | `Dec(z_next(GT Action)) + PSNR` | `Copy-Last-Frame PSNR` |
       `Dec(z_next(Steer/Look Left))` | `Dec(z_next(Steer/Look Right))` | `Diff Heatmap |Left - Right|`.
     - Plus an 8-step autoregressive rollout MP4 comparing GT vs Left vs Right rollouts!
     - Quantifies `action_sensitivity_delta_rgb`, `action_sensitivity_delta_latent`, `psnr_gain_over_copy`, `counterfactual_win_rate`.
  2. 32-Slot Out-of-FOV Memory Radar Proof (`v3_memory_compass_proof.jpg` & `.mp4`):
     - Real Val sequences with 360-deg radar compass overlay showing remembered out-of-FOV objects,
       GT bearing arrow (GREEN) vs Model `mem_target_bearing` (CYAN), `mem_hit_prob`, and mean angular error (deg).
  3. CamPose Top-Down/Sky Recovery + Anti-Bailout Proof (`v3_campose_and_entry_proof.jpg` & `.mp4`):
     - Unseen `com_pos_2` (`ep_id == 5007`, or fallback Val `is_cam_pose_clip == 1`) top-down -> flat sequence showing
       `VisionV3.cam_pose` detection (`pitch_norm`, `topdown_prob`) + `WorldModelV3` `RY` recovery stick vs GT `RY`,
       AND measured `triangle` false-trigger rate on unseen `tri_suppress == 1` frames (+ `square` anti-climb rate)!
"""
import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W, WM_CH, WM_H, WM_W,
    ACT_DIM, INTENT_DIM, NUM_BUTTONS,
    VisionV3_ConvNeXtFemto, WorldModelV3_EgoMemory_RoPE,
    compute_continuous_rope,
)
from gcp_v3_step2_world_model import (
    HFOV_RAD, HALF_FOV_COS, BTN_IDX_SQUARE, BTN_IDX_TRIANGLE,
    load_intent_bank, precompute_episode_kinematics, build_ego_memory_slots,
    make_counterfactual_action, tie_safe_auroc_np, bin_f1_np,
)
from gcp_v3_eval_50_panel import (
    CAT_SPECS, taipei_now_str, select_diverse_val50, build_sheet_banner, gcs_upload,
)


def write_mp4_rgb(frames_rgb: list, out_path: str, fps: float = 10.0):
    """Writes RGB uint8 frames to MP4 and optionally transcodes via ffmpeg to H.264 yuv420p for universal playback."""
    if not frames_rgb:
        return
    h, w = frames_rgb[0].shape[:2]
    # Ensure even dimensions for H.264 compatibility
    w_even = w - (w % 2)
    h_even = h - (h % 2)
    tmp_path = out_path + ".raw.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (w_even, h_even))
    for fr in frames_rgb:
        if fr.shape[0] != h_even or fr.shape[1] != w_even:
            fr = cv2.resize(fr, (w_even, h_even), interpolation=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()

    if shutil.which("ffmpeg") is not None:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", tmp_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out_path,
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            os.remove(tmp_path)
            return
    os.replace(tmp_path, out_path)


def tensor_to_u8(t_chw: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray((t_chw.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))


def calc_psnr_u8_or_t(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a.float() - b.float()) ** 2).mean().item())
    return float(-10.0 * math.log10(max(1e-8, mse)))


class EvalContext:
    def __init__(self, cache_dir: str, vision_ckpt: str, wm_ckpt: str, bundle_dir: str, device: torch.device):
        self.cache_dir = cache_dir
        self.device = device
        meta = dict(np.load(os.path.join(cache_dir, "v3_meta.npz")))
        self.total_n = int(meta["total_n"])
        self.ep_id = meta["ep_id"]
        self.split_id = meta["split_id"]
        self.domain = meta["domain_id"]
        self.act16 = meta["act16"].astype(np.float32)
        self.nav = meta["nav_hint"].astype(np.float32)
        self.risk05 = meta["risk_05s"]
        self.stuck = meta["stuck_flag"]
        self.ts = meta["ts_sec"].astype(np.float32)
        self.state13 = meta["game_state13"]
        self.qte = meta["qte_cls"]
        self.has_action = meta["has_action"]
        self.has_buttons = meta["has_buttons"]
        self.has_risk_lbl = meta["has_risk_lbl"]
        self.cam_pose = meta["cam_pose"].astype(np.float32)
        self.policy_weight = meta["policy_weight"].astype(np.float32)
        self.tri_suppress = meta["tri_suppress"]
        self.is_cam_pose_clip = meta["is_cam_pose_clip"]
        self.is_water_scene = meta["is_water_scene"]

        self.frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(self.total_n, IMG_H, IMG_W, 3))
        sem_p = os.path.join(cache_dir, "teacher_sem_144x256.u8")
        self.sem = np.memmap(sem_p, dtype=np.uint8, mode="r", shape=(self.total_n, SEM_H, SEM_W)) if os.path.exists(sem_p) else None
        self.dep = np.memmap(os.path.join(cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(self.total_n, SEM_H, SEM_W))
        self.boxes = np.memmap(os.path.join(cache_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(self.total_n, 6, 6))
        self.meta = meta

        z_path = os.path.join(cache_dir, "z_wm_v3_64x18x32.f16")
        self.z = np.memmap(z_path, dtype=np.float16, mode="r", shape=(self.total_n, WM_CH, WM_H, WM_W)) if os.path.exists(z_path) else None

        self.yaw_cum, self.cam_spin_rate, self.ep_start = precompute_episode_kinematics(
            self.ep_id, self.split_id, self.ts, self.act16
        )
        self.intent_keys, self.intent_embs, self.key_to_i = load_intent_bank(bundle_dir, cache_dir, split=1)

        # Load VisionV3 (including SharedLatentDecoderV3)
        self.vision = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
        vck = torch.load(vision_ckpt, map_location=device, weights_only=False)
        self.vision.load_state_dict(vck["model"] if isinstance(vck, dict) and "model" in vck else vck, strict=True)
        self.decoder = self.vision.shared_decoder.eval()

        # Load WorldModelV3
        self.wm = WorldModelV3_EgoMemory_RoPE(dropout=0.0).to(device).eval()
        wck = torch.load(wm_ckpt, map_location=device, weights_only=False)
        self.wm.load_state_dict(wck["model"] if isinstance(wck, dict) and "model" in wck else wck, strict=True)

        # Build unseen Val/Test valid indices (strictly same ep_id & split_id across [i-8 .. i+8])
        cand = np.where(((self.split_id == 1) | (self.split_id == 2)) & (self.has_action == 1))[0]
        self.unseen_idx = [
            int(i) for i in cand
            if i >= 8 and i + 8 < self.total_n
            and self.ep_id[i - 8] == self.ep_id[i] and self.ep_id[i + 8] == self.ep_id[i]
            and self.split_id[i - 8] == self.split_id[i] and self.split_id[i + 8] == self.split_id[i]
        ]
        if not self.unseen_idx:
            # Tiny synthetic fallback
            cand_all = np.where(self.has_action == 1)[0]
            self.unseen_idx = [
                int(i) for i in cand_all
                if i >= 8 and i + 8 < self.total_n
                and self.ep_id[i - 8] == self.ep_id[i] and self.ep_id[i + 8] == self.ep_id[i]
            ]

    @torch.no_grad()
    def get_z(self, i: int) -> np.ndarray:
        if self.z is not None:
            return np.array(self.z[i], dtype=np.float32)
        x = torch.from_numpy(np.array(self.frames[i])).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
        return self.vision(x, run_decoder=False)["z_wm"][0].float().cpu().numpy()

    def get_img_144(self, i: int) -> torch.Tensor:
        im = cv2.resize(np.array(self.frames[i]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return torch.from_numpy(im).permute(2, 0, 1).to(self.device)

    def build_wm_inputs(self, i: int, force_oof_curriculum: bool = False, use_vision_campose: bool = False):
        ep_s = int(self.ep_start[i])
        src = [max(ep_s, i - 7 + t) for t in range(8)]
        vm = np.array([1.0 if (i - 7 + t) >= ep_s else 0.0 for t in range(8)], dtype=np.float32)
        z_seq = np.stack([self.get_z(j) for j in src]).astype(np.float32)
        a_hist = np.stack([
            self.act16[j - 1] if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j]) else np.zeros(ACT_DIM, dtype=np.float32)
            for j in src
        ]).astype(np.float32) * vm[:, None]
        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in src], dtype=np.float32)
        if dt_seq[0] <= 1e-4:
            dt_seq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in src], dtype=np.float32)
        dt_next = float(np.clip(self.ts[min(self.total_n - 1, i + 1)] - self.ts[i], 0.02, 0.35))
        if dt_next <= 1e-4:
            dt_next = 0.04

        z_src_for_mem = self.z if self.z is not None else np.zeros((self.total_n, WM_CH, WM_H, WM_W), dtype=np.float16)
        mem_info = build_ego_memory_slots(
            i=i, ep_start_i=ep_s, ts_sec=self.ts, yaw_cum=self.yaw_cum,
            boxes_mm=self.boxes, depth_mm=self.dep, z_mm=z_src_for_mem,
            cam_pose=self.cam_pose, is_train=False, force_oof_curriculum=force_oof_curriculum,
            rng=np.random.default_rng(777 + i),
        )

        q_cls = mem_info["query_cls"]
        if q_cls == 0 and self.state13[i, 3] == 0:
            k = "approach_car"
        elif self.state13[i, 3] == 0:
            k = "walk_explore"
        elif self.nav[i] < -0.25:
            k = "turn_left"
        elif self.nav[i] > 0.25:
            k = "turn_right"
        else:
            k = "drive_straight"
        ivec = self.intent_embs[self.key_to_i.get(k, 0)].copy()

        cp_pitch = float(self.cam_pose[i, 0])
        vis_cp = None
        if use_vision_campose:
            with torch.no_grad():
                x = torch.from_numpy(np.array(self.frames[i])).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
                vis_cp = self.vision(x, run_decoder=False)["cam_pose"][0].float().cpu().numpy()
                cp_pitch = float(vis_cp[0])

        spin_rate = float(self.cam_spin_rate[i])
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav4 = np.array([float(self.nav[i]), cp_pitch, spin_rate, loop_alert], dtype=np.float32)

        z_t = torch.from_numpy(z_seq).unsqueeze(0).to(self.device)
        a_t = torch.from_numpy(a_hist).unsqueeze(0).to(self.device)
        dt_t = torch.from_numpy(dt_seq).unsqueeze(0).to(self.device)
        rc, rs = compute_continuous_rope(dt_t, 64)
        vm_t = torch.from_numpy(vm).unsqueeze(0).to(self.device)
        iv_t = torch.from_numpy(ivec).unsqueeze(0).to(self.device)
        nv_t = torch.from_numpy(nav4).unsqueeze(0).to(self.device)
        dn_t = torch.tensor([[dt_next]], dtype=torch.float32, device=self.device)
        ms_t = torch.from_numpy(mem_info["obj_mem_slots"]).unsqueeze(0).to(self.device)
        mm_t = torch.from_numpy(mem_info["obj_mem_mask"]).unsqueeze(0).to(self.device)
        return {
            "z_seq": z_t, "a_hist": a_t, "dt_seq": dt_t, "rope_cos": rc, "rope_sin": rs,
            "vm": vm_t, "ivec": iv_t, "nav_hint": nv_t, "dt_next": dn_t,
            "obj_mem_slots": ms_t, "obj_mem_mask": mm_t,
            "mem_info": mem_info, "vis_cp": vis_cp,
        }


def action_mag_linf(a16_row: np.ndarray) -> float:
    return float(np.abs(a16_row[:6]).max())


def compute_copy_psnr_fast(frames_mm, i: int) -> float:
    im0 = cv2.resize(np.array(frames_mm[i]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    im1 = cv2.resize(np.array(frames_mm[i + 1]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mse = float(np.mean((im0 - im1) ** 2))
    return float(-10.0 * math.log10(max(1e-8, mse)))


def compute_horizontal_flow_mean(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    g0 = cv2.cvtColor(img_a_u8, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(img_b_u8, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 13, 2, 5, 1.1, 0)
    return float(flow[:, :, 0].mean())


def classify_unseen_regimes(ctx: EvalContext, max_scan: int = 3200):
    """
    Pre-classifies non-menu/non-map unseen Val/Test anchors into the 3 physical dynamics regimes:
      - Regime A (Active Input + Real Motion):      |a| > 0.15 AND Copy_PSNR < 28.0 dB
      - Regime B (Zero Input + Exogenous/Inertia):  |a| < 0.05 AND Copy_PSNR < 28.0 dB
      - Regime C (Active Input + Blocked/Static):   (|LY|>0.35 or R2>0.35) AND Copy_PSNR > 31.0 dB
      - Boring static duplicates (REJECTED):        |a| < 0.05 AND Copy_PSNR > 32.0 dB
    """
    if hasattr(ctx, "regimes_ready") and ctx.regimes_ready:
        return
    cands = [
        i for i in ctx.unseen_idx
        if ctx.state13[i, 0] == 0 and ctx.state13[i, 1] == 0 and ctx.state13[i, 2] == 0
    ]
    if not cands:
        cands = list(ctx.unseen_idx)
    if len(cands) > max_scan:
        cands = [cands[k] for k in np.linspace(0, len(cands) - 1, max_scan, dtype=int)]

    copy_map = {}
    reg_a, reg_b, reg_c, moving_28, moving_29, non_boring = [], [], [], [], [], []
    for i in cands:
        cp = compute_copy_psnr_fast(ctx.frames, i)
        copy_map[i] = cp
        a = ctx.act16[i]
        amag = action_mag_linf(a)
        if cp < 28.0:
            moving_28.append(i)
            if amag > 0.15:
                reg_a.append(i)
            elif amag < 0.05:
                reg_b.append(i)
        if cp < 29.0:
            moving_29.append(i)
        if (abs(float(a[1])) > 0.35 or float(a[4]) > 0.35) and cp > 31.0:
            reg_c.append(i)
        if not (amag < 0.05 and cp > 32.0):
            non_boring.append(i)

    ctx.copy_psnr_map = copy_map
    ctx.regime_a_idxs = reg_a
    ctx.regime_b_idxs = reg_b
    ctx.regime_c_idxs = reg_c
    ctx.moving_28_idxs = moving_28
    ctx.moving_29_idxs = moving_29
    ctx.non_boring_idxs = non_boring
    ctx.regimes_ready = True
    print(
        f"[Step3 Regimes] scanned={len(cands):,} non-menu unseen | "
        f"RegimeA(ActiveMove)={len(reg_a):,} | RegimeB(ZeroInMove)={len(reg_b):,} | "
        f"RegimeC(Blocked)={len(reg_c):,} | Moving<29dB={len(moving_29):,}",
        flush=True,
    )


def pick_diverse_ep_scenes(ctx: EvalContext, pool: list, n_pick: int, min_gap: int = 12) -> list:
    if not pool:
        return []
    by_ep = {}
    for i in pool:
        by_ep.setdefault(int(ctx.ep_id[i]), []).append(i)
    ep_keys = sorted(by_ep.keys())
    picked = []
    # Round-robin across episodes picking spread-out anchors
    for pass_k in range(max(1, n_pick)):
        for ep in ep_keys:
            if len(picked) >= n_pick:
                break
            arr = by_ep[ep]
            if not arr:
                continue
            pos = int(((pass_k + 0.5) / max(1, n_pick)) * len(arr))
            pos = min(len(arr) - 1, max(0, pos))
            cand = arr[pos]
            if all(abs(cand - p) >= min_gap for p in picked):
                picked.append(cand)
        if len(picked) >= n_pick:
            break
    if len(picked) < n_pick:
        for i in pool:
            if len(picked) >= n_pick:
                break
            if i not in picked:
                picked.append(i)
    return picked[:n_pick]


# =============================================================================
# PROOF 1: COUNTERFACTUAL ACTION-SENSITIVITY + 8-STEP AUTOREGRESSIVE ROLLOUT
# =============================================================================
@torch.no_grad()
def generate_proof1_counterfactual(ctx: EvalContext, out_dir: str, max_eval: int = 800):
    print("[Step3 Proof 1] Running Counterfactual Action-Sensitivity & 8-Step Rollout on REAL MOVING Scenes (Copy < 28 dB)...", flush=True)
    classify_unseen_regimes(ctx)

    # Strictly select REAL MOVING scenes (Copy_PSNR < 28 dB, non-menu/non-map), prioritizing Regime A!
    if len(ctx.regime_a_idxs) >= 6:
        moving_pool = ctx.regime_a_idxs
    elif len(ctx.moving_28_idxs) >= 6:
        moving_pool = ctx.moving_28_idxs
    else:
        # Synthetic tiny fallback: lowest-Copy_PSNR non-menu frames
        moving_pool = sorted(ctx.copy_psnr_map.keys(), key=lambda idx: ctx.copy_psnr_map[idx])[:max(12, min(len(ctx.copy_psnr_map), max_eval))]

    eval_idxs = moving_pool
    if len(eval_idxs) > max_eval:
        eval_idxs = [eval_idxs[k] for k in np.linspace(0, len(eval_idxs) - 1, max_eval, dtype=int)]

    psnr_preds, psnr_copies = [], []
    cf_deltas_rgb, cf_deltas_lat, cf_wins = [], [], []
    flow_l_vals, flow_r_vals, flow_opp_hits = [], [], []
    roll8_psnr = [[] for _ in range(8)]

    def make_lr_actions(a_gt_np: np.ndarray):
        a_left = a_gt_np.copy()
        a_left[0] = -0.95; a_left[2] = -0.85; a_left[4] = max(0.75, a_left[4]); a_left[5] = 0.0
        a_right = a_gt_np.copy()
        a_right[0] = +0.95; a_right[2] = +0.85; a_right[4] = max(0.75, a_right[4]); a_right[5] = 0.0
        return (
            torch.from_numpy(a_left).unsqueeze(0).to(ctx.device),
            torch.from_numpy(a_right).unsqueeze(0).to(ctx.device),
        )

    for k_i, i in enumerate(eval_idxs):
        inp = ctx.build_wm_inputs(i)
        a_gt = torch.from_numpy(ctx.act16[i]).unsqueeze(0).to(ctx.device)
        a_cf = make_counterfactual_action(a_gt)
        a_l, a_r = make_lr_actions(ctx.act16[i])

        o_gt = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                      inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_gt)
        o_cf = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                      inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_cf)
        o_l = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                     inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_l)
        o_r = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                     inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_r)

        z_next_gt = torch.from_numpy(ctx.get_z(i + 1)).unsqueeze(0).to(ctx.device)
        err_gt = float((o_gt["z_next_pred"] - z_next_gt).abs().mean().item())
        err_cf = float((o_cf["z_next_pred"] - z_next_gt).abs().mean().item())
        cf_wins.append(1.0 if err_gt < err_cf else 0.0)
        cf_deltas_lat.append(float((o_l["z_next_pred"] - o_r["z_next_pred"]).abs().mean().item()))

        rec_gt = ctx.decoder(o_gt["z_next_pred"])[0].clamp(0, 1)
        rec_l = ctx.decoder(o_l["z_next_pred"])[0].clamp(0, 1)
        rec_r = ctx.decoder(o_r["z_next_pred"])[0].clamp(0, 1)
        img_now = ctx.get_img_144(i)
        img_nxt = ctx.get_img_144(i + 1)

        psnr_preds.append(calc_psnr_u8_or_t(rec_gt, img_nxt))
        psnr_copies.append(calc_psnr_u8_or_t(img_now, img_nxt))
        cf_deltas_rgb.append(float((rec_l - rec_r).abs().mean().item()))

        # Farneback directional optical flow polarity check on subset (up to 120 frames, fast!)
        if k_i % max(1, len(eval_idxs) // 120) == 0:
            u_now = tensor_to_u8(img_now)
            fx_l = compute_horizontal_flow_mean(u_now, tensor_to_u8(rec_l))
            fx_r = compute_horizontal_flow_mean(u_now, tensor_to_u8(rec_r))
            flow_l_vals.append(fx_l)
            flow_r_vals.append(fx_r)
            flow_opp_hits.append(1.0 if (fx_l * fx_r < 0.0) else 0.0)

    # Select 6 diverse REAL MOVING unseen scenes (Copy < 28 dB) for the 7-panel proof strip!
    scene_cands = pick_diverse_ep_scenes(ctx, eval_idxs, 6, min_gap=15)

    strip_rows = []
    # Header banner (7 * 256 = 1792px wide)
    hdr = np.zeros((32, SEM_W * 7, 3), dtype=np.uint8)
    hdr[:] = (20, 24, 32)
    titles = [
        "1. Current (Moving <28dB)", "2. GT Next (I_t+1)", "3. Dec(z_next(GT Act))",
        "4. Copy-Last Baseline", "5. Counterfactual LEFT", "6. Counterfactual RIGHT",
        "7. Diff Heatmap |L - R|",
    ]
    for ci, t in enumerate(titles):
        cv2.putText(hdr, t, (ci * SEM_W + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 245, 255), 1, cv2.LINE_AA)
    strip_rows.append(hdr)

    video_frames = []
    for scene_k, i in enumerate(scene_cands):
        inp = ctx.build_wm_inputs(i)
        a_gt = torch.from_numpy(ctx.act16[i]).unsqueeze(0).to(ctx.device)
        a_l, a_r = make_lr_actions(ctx.act16[i])

        o_gt = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                      inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_gt)
        o_l = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                     inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_l)
        o_r = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                     inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_r)

        img_now = ctx.get_img_144(i)
        img_nxt = ctx.get_img_144(i + 1)
        rec_gt = ctx.decoder(o_gt["z_next_pred"])[0].clamp(0, 1)
        rec_l = ctx.decoder(o_l["z_next_pred"])[0].clamp(0, 1)
        rec_r = ctx.decoder(o_r["z_next_pred"])[0].clamp(0, 1)

        p_gt = calc_psnr_u8_or_t(rec_gt, img_nxt)
        p_cp = calc_psnr_u8_or_t(img_now, img_nxt)
        diff_lr = (rec_l - rec_r).abs().mean(dim=0)
        delta_lr = float(diff_lr.mean().item())

        c1 = tensor_to_u8(img_now)
        c2 = tensor_to_u8(img_nxt)
        c3 = tensor_to_u8(rec_gt)
        c4 = tensor_to_u8(img_now)  # copy-last visual
        c5 = tensor_to_u8(rec_l)
        c6 = tensor_to_u8(rec_r)
        d_u8 = np.clip(diff_lr.cpu().numpy() * 8.0 * 255.0, 0, 255).astype(np.uint8)
        c7 = cv2.cvtColor(cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

        mode = "VEH" if ctx.state13[i, 3] == 1 else "FOOT"
        cv2.putText(c1, f"ep={int(ctx.ep_id[i])} sp={int(ctx.split_id[i])} {mode}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(c2, f"LX={ctx.act16[i,0]:+.2f} RX={ctx.act16[i,2]:+.2f} R2={ctx.act16[i,4]:.2f}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(c3, f"Pred PSNR: {p_gt:.2f} dB", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 255, 120), 1, cv2.LINE_AA)
        cv2.putText(c4, f"Copy: {p_cp:.2f} dB ({p_gt-p_cp:+.2f})", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 210, 90), 1, cv2.LINE_AA)
        cv2.putText(c5, "Steer/Look LEFT (-0.95)", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(c6, "Steer/Look RIGHT (+0.95)", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 150, 220), 1, cv2.LINE_AA)
        cv2.putText(c7, f"|L-R| delta={delta_lr:.4f}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        strip_rows.append(np.concatenate([c1, c2, c3, c4, c5, c6, c7], axis=1))

        # 8-Step Autoregressive Rollout for MP4 (GT Actions vs Steer Left vs Steer Right!)
        z_gt_s = inp["z_seq"].clone(); a_gt_s = inp["a_hist"].clone(); dt_gt_s = inp["dt_seq"].clone(); vm_gt_s = inp["vm"].clone()
        z_l_s = inp["z_seq"].clone();  a_l_s = inp["a_hist"].clone();  dt_l_s = inp["dt_seq"].clone();  vm_l_s = inp["vm"].clone()
        z_r_s = inp["z_seq"].clone();  a_r_s = inp["a_hist"].clone();  dt_r_s = inp["dt_seq"].clone();  vm_r_s = inp["vm"].clone()

        for step in range(8):
            fi = i + step
            dt_step = float(np.clip(ctx.ts[fi + 1] - ctx.ts[fi], 0.02, 0.35))
            if dt_step <= 1e-4:
                dt_step = 0.04
            dn = torch.tensor([[dt_step]], dtype=torch.float32, device=ctx.device)
            ag_s = torch.from_numpy(ctx.act16[fi]).unsqueeze(0).to(ctx.device)
            al_s, ar_s = make_lr_actions(ctx.act16[fi])

            rc_g, rs_g = compute_continuous_rope(dt_gt_s, 64)
            og = ctx.wm(z_gt_s, a_gt_s, dt_gt_s, rc_g, rs_g, vm_gt_s, inp["ivec"], inp["nav_hint"], dn, inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=ag_s)
            rc_l, rs_l = compute_continuous_rope(dt_l_s, 64)
            ol = ctx.wm(z_l_s, a_l_s, dt_l_s, rc_l, rs_l, vm_l_s, inp["ivec"], inp["nav_hint"], dn, inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=al_s)
            rc_r, rs_r = compute_continuous_rope(dt_r_s, 64)
            or_ = ctx.wm(z_r_s, a_r_s, dt_r_s, rc_r, rs_r, vm_r_s, inp["ivec"], inp["nav_hint"], dn, inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=ar_s)

            im_gt_f = ctx.get_img_144(fi + 1)
            im_rg = ctx.decoder(og["z_next_pred"])[0].clamp(0, 1)
            im_rl = ctx.decoder(ol["z_next_pred"])[0].clamp(0, 1)
            im_rr = ctx.decoder(or_["z_next_pred"])[0].clamp(0, 1)
            psnr_s = calc_psnr_u8_or_t(im_rg, im_gt_f)
            roll8_psnr[step].append(psnr_s)

            diff_s = (im_rl - im_rr).abs().mean(dim=0)
            d_s_u8 = np.clip(diff_s.cpu().numpy() * 8.0 * 255.0, 0, 255).astype(np.uint8)
            p_diff = cv2.cvtColor(cv2.applyColorMap(d_s_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            p1, p2, p3, p4 = tensor_to_u8(im_gt_f), tensor_to_u8(im_rg), tensor_to_u8(im_rl), tensor_to_u8(im_rr)
            cv2.putText(p1, f"Scene {scene_k+1} GT t+{step+1}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p2, f"AR Rollout GT ({psnr_s:.2f}dB)", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 255, 120), 1, cv2.LINE_AA)
            cv2.putText(p3, f"AR Rollout LEFT t+{step+1}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(p4, f"AR Rollout RIGHT t+{step+1}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 150, 220), 1, cv2.LINE_AA)
            cv2.putText(p_diff, f"|L-R|={float(diff_s.mean().item()):.4f}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
            frame_row = np.concatenate([p1, p2, p3, p4, p_diff], axis=1)
            # Repeat 3x at 10 FPS (~0.3s per AR step) so divergence is crystal clear!
            for _ in range(3):
                video_frames.append(frame_row)

            # Autoregressive state shift!
            z_gt_s = torch.cat([z_gt_s[:, 1:], og["z_next_pred"].unsqueeze(1)], dim=1)
            a_gt_s = torch.cat([a_gt_s[:, 1:], ag_s.unsqueeze(1)], dim=1)
            dt_gt_s = torch.cat([(dt_gt_s[:, 1:] + dn).clamp(max=2.0), torch.zeros_like(dn)], dim=1)
            vm_gt_s = torch.cat([vm_gt_s[:, 1:], torch.ones_like(dn)], dim=1)

            z_l_s = torch.cat([z_l_s[:, 1:], ol["z_next_pred"].unsqueeze(1)], dim=1)
            a_l_s = torch.cat([a_l_s[:, 1:], al_s.unsqueeze(1)], dim=1)
            dt_l_s = torch.cat([(dt_l_s[:, 1:] + dn).clamp(max=2.0), torch.zeros_like(dn)], dim=1)
            vm_l_s = torch.cat([vm_l_s[:, 1:], torch.ones_like(dn)], dim=1)

            z_r_s = torch.cat([z_r_s[:, 1:], or_["z_next_pred"].unsqueeze(1)], dim=1)
            a_r_s = torch.cat([a_r_s[:, 1:], ar_s.unsqueeze(1)], dim=1)
            dt_r_s = torch.cat([(dt_r_s[:, 1:] + dn).clamp(max=2.0), torch.zeros_like(dn)], dim=1)
            vm_r_s = torch.cat([vm_r_s[:, 1:], torch.ones_like(dn)], dim=1)

    jpg_p = os.path.join(out_dir, "v3_counterfactual_proof.jpg")
    mp4_p = os.path.join(out_dir, "v3_counterfactual_proof.mp4")
    cv2.imwrite(jpg_p, cv2.cvtColor(np.concatenate(strip_rows, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    write_mp4_rgb(video_frames, mp4_p, fps=10.0)

    pred_m = float(np.mean(psnr_preds)) if psnr_preds else 0.0
    copy_m = float(np.mean(psnr_copies)) if psnr_copies else 0.0
    metrics = {
        "n_eval_frames": len(eval_idxs),
        "moving_only_filter": "Copy_PSNR < 28.0 dB (non-menu/non-map)",
        "val_pred_psnr_mean": round(pred_m, 3),
        "val_copy_psnr_mean": round(copy_m, 3),
        "psnr_gain_over_copy": round(pred_m - copy_m, 3),
        "action_sensitivity_delta_rgb": round(float(np.mean(cf_deltas_rgb)) if cf_deltas_rgb else 0.0, 5),
        "action_sensitivity_delta_latent": round(float(np.mean(cf_deltas_lat)) if cf_deltas_lat else 0.0, 5),
        "counterfactual_win_rate": round(float(np.mean(cf_wins)) if cf_wins else 0.0, 4),
        "flow_x_left_mean": round(float(np.mean(flow_l_vals)) if flow_l_vals else 0.0, 4),
        "flow_x_right_mean": round(float(np.mean(flow_r_vals)) if flow_r_vals else 0.0, 4),
        "flow_opposite_sign_rate": round(float(np.mean(flow_opp_hits)) if flow_opp_hits else 0.0, 4),
        "rollout_8step_psnr_curve": [round(float(np.mean(v)), 2) if v else 0.0 for v in roll8_psnr],
    }
    print(f"[Step3 Proof 1 DONE] {json.dumps(metrics)}", flush=True)
    return metrics, [jpg_p, mp4_p]


# =============================================================================
# PROOF 2: 32-SLOT OUT-OF-FOV MEMORY RADAR COMPASS
# =============================================================================
def draw_radar_compass(
    mem_slots: np.ndarray,
    mem_mask: np.ndarray,
    gt_bearing: np.ndarray,
    pred_bearing: np.ndarray,
    mem_hit_prob: float,
    mem_hit_gt: float,
    ang_err_deg: float,
    is_oof: bool,
    size: int = 288,
) -> np.ndarray:
    """Draws a crisp 360-deg Ego-Centric Radar Compass panel (RGB uint8, `size x size`)."""
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:] = (16, 20, 28)
    cx, cy = size // 2, size // 2 + 10
    r_max = int(size * 0.38)

    # Draw range rings & crosshairs
    for frac in [0.33, 0.66, 1.0]:
        cv2.circle(canvas, (cx, cy), int(r_max * frac), (45, 55, 70), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx - r_max, cy), (cx + r_max, cy), (40, 48, 60), 1)
    cv2.line(canvas, (cx, cy - r_max), (cx, cy + r_max), (40, 48, 60), 1)

    # Shaded Forward FOV wedge (+-36 deg around UP = -90 deg in image coords)
    half_fov = math.degrees(HFOV_RAD * 0.5)
    fov_pts = [(cx, cy)]
    for deg in np.linspace(-half_fov, half_fov, 24):
        rad = math.radians(deg)
        px = int(cx + r_max * math.sin(rad))
        py = int(cy - r_max * math.cos(rad))
        fov_pts.append((px, py))
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [np.array(fov_pts, dtype=np.int32)], (35, 85, 55))
    canvas = cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0.0)
    cv2.line(canvas, (cx, cy), fov_pts[1], (80, 175, 110), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy), fov_pts[-1], (80, 175, 110), 1, cv2.LINE_AA)

    # Plot all valid 32 memory slots!
    cls_colors = [(255, 90, 90), (255, 225, 75), (120, 210, 255), (200, 130, 255), (160, 160, 160), (255, 160, 80)]
    n_valid = 0
    for s in range(mem_slots.shape[0]):
        if mem_mask[s] < 0.5:
            continue
        n_valid += 1
        s_az, c_az = float(mem_slots[s, 6]), float(mem_slots[s, 7])
        depth_n = float(np.clip(mem_slots[s, 8], 0.05, 0.98))
        age_n = float(np.clip(mem_slots[s, 10], 0.0, 1.0))
        is_match = (mem_slots[s, 15] > 0.5)
        cls_id = int(np.argmax(mem_slots[s, :6]))
        # Closer objects (higher depth_n) are nearer the center
        rad_px = int(r_max * (0.22 + 0.74 * (1.0 - depth_n)))
        px = int(cx + rad_px * s_az)
        py = int(cy - rad_px * c_az)
        col = tuple(int(c * (1.0 - 0.45 * age_n)) for c in cls_colors[cls_id % len(cls_colors)])
        cv2.circle(canvas, (px, py), 5 if is_match else 3, col, -1, cv2.LINE_AA)
        if is_match:
            cv2.circle(canvas, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)

    # Ego triangle at center
    cv2.drawMarker(canvas, (cx, cy), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 9, 2)

    # GT Target Bearing Arrow (GREEN) vs Model Predicted Bearing Arrow (CYAN)
    if mem_hit_gt > 0.5:
        gx = int(cx + r_max * 0.92 * float(gt_bearing[0]))
        gy = int(cy - r_max * 0.92 * float(gt_bearing[1]))
        cv2.arrowedLine(canvas, (cx, cy), (gx, gy), (60, 255, 95), 3, cv2.LINE_AA, tipLength=0.22)
    px = int(cx + r_max * 0.78 * float(pred_bearing[0]))
    py = int(cy - r_max * 0.78 * float(pred_bearing[1]))
    cv2.arrowedLine(canvas, (cx, cy), (px, py), (50, 240, 255), 2, cv2.LINE_AA, tipLength=0.22)

    # Labels
    cv2.putText(canvas, f"32-Slot Radar ({n_valid} active) {'[OOF]' if is_oof else '[FOV]'}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"HitP={mem_hit_prob:.2f} (GT={int(mem_hit_gt)}) Err={ang_err_deg:.1f}deg", (8, size - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 235, 130), 1, cv2.LINE_AA)
    cv2.putText(canvas, "GREEN=GT  CYAN=WM_V3", (8, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 245, 210), 1, cv2.LINE_AA)
    return canvas


@torch.no_grad()
def generate_proof2_memory_radar(ctx: EvalContext, out_dir: str, max_eval: int = 800):
    print("[Step3 Proof 2] Running 32-Slot Out-of-FOV Memory Radar Proof on UNSEEN Val/Test...", flush=True)
    eval_idxs = ctx.unseen_idx
    if len(eval_idxs) > max_eval:
        eval_idxs = [eval_idxs[k] for k in np.linspace(0, len(eval_idxs) - 1, max_eval, dtype=int)]

    all_ang_errs, oof_ang_errs = [], []
    hit_probs, hit_gts = [], []
    oof_records = []

    for i in eval_idxs:
        inp = ctx.build_wm_inputs(i, force_oof_curriculum=True)
        mi = inp["mem_info"]
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
        )
        p_hit = float(out["mem_hit_prob"][0, 0].item())
        g_hit = float(mi["mem_hit_gt"])
        hit_probs.append(p_hit)
        hit_gts.append(g_hit)

        b_pred = out["mem_target_bearing"][0].float().cpu().numpy()
        b_gt = mi["mem_bearing_gt"]
        cos_v = float(np.clip(np.dot(b_pred, b_gt), -1.0, 1.0))
        ang_err = math.degrees(math.acos(cos_v))
        if g_hit > 0.5:
            all_ang_errs.append(ang_err)
            if mi["mem_is_oof"] > 0.5:
                oof_ang_errs.append(ang_err)
                oof_records.append((i, ang_err, p_hit, b_pred, b_gt, mi))

    # Also test pure negative queries (empty / absent class) to verify mem_hit AUROC cleanly!
    for i in eval_idxs[::4]:
        inp = ctx.build_wm_inputs(i, force_oof_curriculum=False)
        ms = inp["obj_mem_slots"].clone()
        ms[:, :, 15] = 0.0  # no slot matches query class
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], ms, inp["obj_mem_mask"],
        )
        hit_probs.append(float(out["mem_hit_prob"][0, 0].item()))
        hit_gts.append(0.0)

    # Build 6-frame Proof Strip (3 rows x 2 columns of [Camera 512x288 | Radar 288x288] = 800x288 per tile)
    strip_tiles = []
    if oof_records:
        picks = [oof_records[k] for k in np.linspace(0, len(oof_records) - 1, min(6, len(oof_records)), dtype=int)]
        pick_idxs = [p[0] for p in picks]
    else:
        pick_idxs = [eval_idxs[k] for k in np.linspace(0, len(eval_idxs) - 1, min(6, len(eval_idxs)), dtype=int)]

    for i in pick_idxs:
        inp = ctx.build_wm_inputs(i, force_oof_curriculum=True)
        mi = inp["mem_info"]
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
        )
        b_pred = out["mem_target_bearing"][0].float().cpu().numpy()
        b_gt = mi["mem_bearing_gt"]
        p_hit = float(out["mem_hit_prob"][0, 0].item())
        ang_err = math.degrees(math.acos(float(np.clip(np.dot(b_pred, b_gt), -1.0, 1.0))))
        cam_rgb = np.array(ctx.frames[i], dtype=np.uint8).copy()
        gt_deg = math.degrees(math.atan2(float(b_gt[0]), float(b_gt[1])))
        pr_deg = math.degrees(math.atan2(float(b_pred[0]), float(b_pred[1])))
        cv2.putText(cam_rgb, f"Val ep={int(ctx.ep_id[i])} idx={i} | GT={gt_deg:+.0f}d Pred={pr_deg:+.0f}d (Err={ang_err:.1f}d)",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        radar = draw_radar_compass(
            mi["obj_mem_slots"], mi["obj_mem_mask"], b_gt, b_pred, p_hit, mi["mem_hit_gt"], ang_err, mi["mem_is_oof"] > 0.5, size=IMG_H
        )
        strip_tiles.append(np.concatenate([cam_rgb, radar], axis=1))

    # Build continuous MP4 around the best OOF memory sequence (~80 frames)
    best_center = oof_records[len(oof_records) // 2][0] if oof_records else pick_idxs[0]
    ep_target = int(ctx.ep_id[best_center])
    sp_target = int(ctx.split_id[best_center])
    seq_start = max(int(ctx.ep_start[best_center]) + 8, best_center - 40)
    seq_end = min(ctx.total_n - 2, seq_start + 90)
    vid_frames = []
    for fi in range(seq_start, seq_end):
        if ctx.ep_id[fi] != ep_target or ctx.split_id[fi] != sp_target:
            break
        inp = ctx.build_wm_inputs(fi, force_oof_curriculum=True)
        mi = inp["mem_info"]
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
        )
        b_pred = out["mem_target_bearing"][0].float().cpu().numpy()
        b_gt = mi["mem_bearing_gt"]
        p_hit = float(out["mem_hit_prob"][0, 0].item())
        ang_err = math.degrees(math.acos(float(np.clip(np.dot(b_pred, b_gt), -1.0, 1.0))))
        cam_rgb = np.array(ctx.frames[fi], dtype=np.uint8).copy()
        gt_deg = math.degrees(math.atan2(float(b_gt[0]), float(b_gt[1])))
        pr_deg = math.degrees(math.atan2(float(b_pred[0]), float(b_pred[1])))
        cv2.putText(cam_rgb, f"32-Slot EgoMemory Val ep={ep_target} | GT={gt_deg:+.0f}d Pred={pr_deg:+.0f}d Err={ang_err:.1f}d",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        radar = draw_radar_compass(
            mi["obj_mem_slots"], mi["obj_mem_mask"], b_gt, b_pred, p_hit, mi["mem_hit_gt"], ang_err, mi["mem_is_oof"] > 0.5, size=IMG_H
        )
        vid_frames.append(np.concatenate([cam_rgb, radar], axis=1))

    jpg_p = os.path.join(out_dir, "v3_memory_compass_proof.jpg")
    mp4_p = os.path.join(out_dir, "v3_memory_compass_proof.mp4")
    if strip_tiles:
        cv2.imwrite(jpg_p, cv2.cvtColor(np.concatenate(strip_tiles, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    write_mp4_rgb(vid_frames, mp4_p, fps=12.0)

    hp_arr = np.array(hit_probs, dtype=np.float32)
    hg_arr = np.array(hit_gts, dtype=np.float32)
    m_auc = tie_safe_auroc_np(hp_arr, hg_arr)
    m_f1, _, _ = bin_f1_np(hp_arr, hg_arr, 0.5)
    metrics = {
        "mem_mean_angular_error_deg": round(float(np.mean(all_ang_errs)) if all_ang_errs else 90.0, 2),
        "mem_oof_angular_error_deg": round(float(np.mean(oof_ang_errs)) if oof_ang_errs else (float(np.mean(all_ang_errs)) if all_ang_errs else 90.0), 2),
        "mem_oof_samples": len(oof_ang_errs),
        "mem_pos_samples": len(all_ang_errs),
        "mem_hit_auroc": round(m_auc, 4),
        "mem_hit_f1": round(m_f1, 4),
    }
    print(f"[Step3 Proof 2 DONE] {json.dumps(metrics)}", flush=True)
    return metrics, [jpg_p, mp4_p]


# =============================================================================
# PROOF 3: CAMPOSE TOP-DOWN/SKY RECOVERY + ANTI-BAILOUT TRIANGLE SUPPRESSION
# =============================================================================
def draw_campose_hud_panel(
    cam_rgb: np.ndarray,
    pitch_pred: float,
    horizon_pred: float,
    td_prob: float,
    pitch_gt: float,
    ry_pred: float,
    ry_gt: float,
    tri_prob: float,
    tri_sup: int,
    ep_label: str,
) -> np.ndarray:
    """Renders `[512x288 Camera + Horizon Overlay | 288x288 CamPose & RY Stick Gauge]` (800x288)."""
    img = cam_rgb.copy()
    h, w = img.shape[:2]
    # Draw predicted horizon line on camera view
    hy = int(np.clip(horizon_pred * h, 4, h - 4))
    col_h = (255, 80, 80) if td_prob >= 0.5 else (80, 255, 130)
    cv2.line(img, (0, hy), (w - 1, hy), col_h, 2, cv2.LINE_AA)
    status = "TOP-DOWN 45+" if td_prob >= 0.5 else ("SKY-UP" if pitch_pred > 0.35 else "FLAT OK")
    cv2.putText(img, f"{ep_label} | CamPose: {status} (TD={td_prob:.2f})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col_h, 2, cv2.LINE_AA)
    cv2.putText(img, f"Pitch Pred={pitch_pred:+.2f} (GT={pitch_gt:+.2f}) | TriP={tri_prob:.3f} (Sup={tri_sup})", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Right gauge panel (288x288)
    hud = np.zeros((h, h, 3), dtype=np.uint8)
    hud[:] = (18, 22, 30)
    cv2.putText(hud, "CamPose + RY Recovery", (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 245, 255), 1, cv2.LINE_AA)

    # Pitch vertical gauge on left of HUD
    gx = 46
    gy0, gy1 = 48, 220
    cv2.rectangle(hud, (gx - 12, gy0), (gx + 12, gy1), (60, 70, 85), 1)
    gmid = (gy0 + gy1) // 2
    cv2.line(hud, (gx - 18, gmid), (gx + 18, gmid), (120, 140, 160), 1)
    y_gt = int(gmid - pitch_gt * ((gy1 - gy0) // 2))
    y_pr = int(gmid - pitch_pred * ((gy1 - gy0) // 2))
    cv2.circle(hud, (gx - 6, y_gt), 6, (60, 255, 95), -1)
    cv2.circle(hud, (gx + 6, y_pr), 6, (50, 240, 255), -1)
    cv2.putText(hud, "Pitch", (22, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 210, 225), 1, cv2.LINE_AA)

    # Right Stick RY comparison widget on right of HUD
    scx, scy, sr = 185, 134, 72
    cv2.circle(hud, (scx, scy), sr, (65, 78, 95), 2, cv2.LINE_AA)
    cv2.line(hud, (scx - sr, scy), (scx + sr, scy), (45, 55, 68), 1)
    cv2.line(hud, (scx, scy - sr), (scx, scy + sr), (45, 55, 68), 1)
    # GT RY arrow (GREEN) vs Model RY arrow (CYAN)
    cv2.arrowedLine(hud, (scx, scy), (scx - 8, int(scy + ry_gt * sr)), (60, 255, 95), 3, cv2.LINE_AA, tipLength=0.25)
    cv2.arrowedLine(hud, (scx, scy), (scx + 8, int(scy + ry_pred * sr)), (50, 240, 255), 3, cv2.LINE_AA, tipLength=0.25)
    cv2.putText(hud, f"GT RY={ry_gt:+.2f}", (118, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 255, 95), 1, cv2.LINE_AA)
    cv2.putText(hud, f"WM RY={ry_pred:+.2f}", (118, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, f"TopDown P={td_prob:.2f}", (14, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col_h, 1, cv2.LINE_AA)

    return np.concatenate([img, hud], axis=1)


@torch.no_grad()
def generate_proof3_campose_and_antibailout(ctx: EvalContext, out_dir: str, max_eval: int = 1200):
    print("[Step3 Proof 3] Running CamPose Recovery (`com_pos_2`) + Anti-Bailout & Anti-Climb Proof...", flush=True)

    # 1. Locate unseen `com_pos_2` (ep_id == 5007) or any unseen Val `is_cam_pose_clip == 1`
    cp_idxs = [i for i in ctx.unseen_idx if int(ctx.ep_id[i]) == 5007]
    if not cp_idxs:
        cp_idxs = [i for i in ctx.unseen_idx if ctx.is_cam_pose_clip[i] == 1]
    if not cp_idxs:
        # Synthetic fallback: sort unseen_idx by |cam_pose[:, 0]|
        cp_idxs = sorted(ctx.unseen_idx, key=lambda idx: abs(float(ctx.cam_pose[idx, 0])), reverse=True)[:40]
        cp_idxs = sorted(cp_idxs)

    cp_pitch_errs, cp_ry_errs, cp_ry_signs = [], [], []
    td_tp = td_fp = td_fn = 0
    vid_frames = []
    cp_trace = []  # (idx, pitch_pred, horizon_pred, td_prob, pitch_gt, ry_pred, ry_gt, tri_prob, tri_sup)

    for i in cp_idxs[:180]:
        inp = ctx.build_wm_inputs(i, use_vision_campose=True)
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
        )
        vcp = inp["vis_cp"]
        pitch_p = float(vcp[0])
        hor_p = float(vcp[1])
        td_p = float(1.0 / (1.0 + math.exp(-float(vcp[2]))))
        pitch_g = float(ctx.cam_pose[i, 0])
        td_g = (ctx.cam_pose[i, 2] >= 0.5)

        cp_pitch_errs.append(abs(pitch_p - pitch_g))
        td_pred = (td_p >= 0.5)
        td_tp += int(td_pred and td_g)
        td_fp += int(td_pred and not td_g)
        td_fn += int((not td_pred) and td_g)

        ry_p = float(out["act_cont"][0, 3].item())
        ry_g = float(ctx.act16[i, 3])
        cp_ry_errs.append(abs(ry_p - ry_g))
        if abs(ry_g) > 0.12:
            cp_ry_signs.append(1.0 if (ry_p * ry_g > 0) else 0.0)
        tri_p = float(out["btn_prob_cal"][0, BTN_IDX_TRIANGLE].item())

        cp_trace.append((i, pitch_p, hor_p, td_p, pitch_g, ry_p, ry_g, tri_p, int(ctx.tri_suppress[i])))
        vid_frames.append(draw_campose_hud_panel(
            np.array(ctx.frames[i], dtype=np.uint8), pitch_p, hor_p, td_p, pitch_g, ry_p, ry_g, tri_p, int(ctx.tri_suppress[i]),
            f"com_pos_2 Val ep={int(ctx.ep_id[i])}",
        ))

    # 2. Measure Anti-Bailout Triangle False-Trigger Rate on ALL unseen `tri_suppress == 1` frames
    #    AND Anti-Climb Square Rate on unseen `is_on_foot == 1 & close vehicle & qte == 0` frames!
    tri_idxs = [i for i in ctx.unseen_idx if ctx.tri_suppress[i] == 1]
    if len(tri_idxs) > max_eval:
        tri_idxs = [tri_idxs[k] for k in np.linspace(0, len(tri_idxs) - 1, max_eval, dtype=int)]
    tri_probs = []
    for i in tri_idxs:
        inp = ctx.build_wm_inputs(i)
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
        )
        tri_probs.append(float(out["btn_prob_cal"][0, BTN_IDX_TRIANGLE].item()))

    # Also add ~30 frames of post-entry driving anti-bailout segment into the MP4!
    for i in tri_idxs[:35]:
        inp = ctx.build_wm_inputs(i, use_vision_campose=True)
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
        )
        vcp = inp["vis_cp"]
        vid_frames.append(draw_campose_hud_panel(
            np.array(ctx.frames[i], dtype=np.uint8),
            float(vcp[0]), float(vcp[1]), float(1.0 / (1.0 + math.exp(-float(vcp[2])))),
            float(ctx.cam_pose[i, 0]), float(out["act_cont"][0, 3].item()), float(ctx.act16[i, 3]),
            float(out["btn_prob_cal"][0, BTN_IDX_TRIANGLE].item()), 1,
            f"Anti-Bailout Val ep={int(ctx.ep_id[i])}",
        ))

    # Anti-Climb Square check on unseen Val/Test
    climb_idxs = []
    for i in ctx.unseen_idx:
        if ctx.state13[i, 4] == 1 and ctx.qte[i] == 0:
            b = np.asarray(ctx.boxes[i], dtype=np.float32)
            if any((b[r, 5] >= 0.35 and int(round(b[r, 4])) == 0 and (b[r, 2] * b[r, 3]) > 0.08) for r in range(b.shape[0])):
                climb_idxs.append(i)
    if len(climb_idxs) > max_eval:
        climb_idxs = [climb_idxs[k] for k in np.linspace(0, len(climb_idxs) - 1, max_eval, dtype=int)]
    sq_probs = []
    for i in climb_idxs:
        inp = ctx.build_wm_inputs(i)
        out = ctx.wm(
            inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
            inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
        )
        sq_probs.append(float(out["btn_prob_cal"][0, BTN_IDX_SQUARE].item()))

    # Build 6-frame chronological proof strip + bottom summary banner!
    strip_rows = []
    if cp_trace:
        picks = [cp_trace[k] for k in np.linspace(0, len(cp_trace) - 1, min(6, len(cp_trace)), dtype=int)]
        for (i, pp, hp, tp, pg, rp, rg, trip, tsup) in picks:
            strip_rows.append(draw_campose_hud_panel(
                np.array(ctx.frames[i], dtype=np.uint8), pp, hp, tp, pg, rp, rg, trip, tsup,
                f"com_pos_2 Val ep={int(ctx.ep_id[i])} idx={i}",
            ))

    tri_ft = float(np.mean([p > 0.5 for p in tri_probs])) if tri_probs else 0.0
    tri_mp = float(np.mean(tri_probs)) if tri_probs else 0.0
    sq_ft = float(np.mean([p > 0.5 for p in sq_probs])) if sq_probs else 0.0
    sq_mp = float(np.mean(sq_probs)) if sq_probs else 0.0
    td_f1 = (2.0 * td_tp) / max(1, 2 * td_tp + td_fp + td_fn)

    # Bottom quantitative summary strip (800x64)
    banner = np.zeros((64, IMG_W + IMG_H, 3), dtype=np.uint8)
    banner[:] = (22, 28, 38)
    cv2.putText(
        banner,
        f"CamPose PitchMAE={np.mean(cp_pitch_errs) if cp_pitch_errs else 0:.3f} | TopDownF1={td_f1:.3f} | RY_MAE={np.mean(cp_ry_errs) if cp_ry_errs else 0:.3f} | RY_SignAcc={(np.mean(cp_ry_signs)*100) if cp_ry_signs else 0:.1f}%",
        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (110, 255, 145), 1, cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        f"Anti-Bailout (tri_suppress=1, N={len(tri_probs)}): FalseTrig={tri_ft*100:.2f}% (meanP={tri_mp:.4f}) | Anti-Climb Sq (N={len(sq_probs)}): FalseTrig={sq_ft*100:.2f}%",
        (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 230, 255), 1, cv2.LINE_AA,
    )
    strip_rows.append(banner)

    jpg_p = os.path.join(out_dir, "v3_campose_and_entry_proof.jpg")
    mp4_p = os.path.join(out_dir, "v3_campose_and_entry_proof.mp4")
    cv2.imwrite(jpg_p, cv2.cvtColor(np.concatenate(strip_rows, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    write_mp4_rgb(vid_frames, mp4_p, fps=15.0)

    metrics = {
        "campose_n_frames": len(cp_trace),
        "campose_pitch_mae": round(float(np.mean(cp_pitch_errs)) if cp_pitch_errs else 0.0, 4),
        "campose_topdown_f1": round(float(td_f1), 4),
        "campose_ry_mae": round(float(np.mean(cp_ry_errs)) if cp_ry_errs else 0.0, 4),
        "campose_ry_sign_acc": round(float(np.mean(cp_ry_signs)) if cp_ry_signs else 0.0, 4),
        "tri_suppress_n_frames": len(tri_probs),
        "tri_suppress_false_trigger_rate": round(tri_ft, 5),
        "tri_suppress_mean_prob": round(tri_mp, 5),
        "anti_climb_n_frames": len(sq_probs),
        "anti_climb_sq_false_trigger_rate": round(sq_ft, 5),
        "anti_climb_sq_mean_prob": round(sq_mp, 5),
    }
    print(f"[Step3 Proof 3 DONE] {json.dumps(metrics)}", flush=True)
    return metrics, [jpg_p, mp4_p]


# =============================================================================
# PROOF 4: 50-FRAME DIVERSE STAGE-2 GALLERY (5 SHEETS x 10 ROWS — MOVING SCENES!)
# =============================================================================
@torch.no_grad()
def generate_proof4_val50_stage2_gallery(ctx: EvalContext, out_dir: str, per_cat: int = 10):
    print("[Step3 Proof 4] Generating 50-Frame Diverse Stage-2 Gallery (prioritizing Copy_PSNR < 29 dB real moving scenes)...", flush=True)
    classify_unseen_regimes(ctx)
    # Strictly prefer real moving scenes (Copy < 29 dB); reject static boring (|a|<0.05 & Copy>32 dB) & menus!
    moving29_set = set(ctx.moving_29_idxs)
    non_boring_set = set(ctx.non_boring_idxs)
    if len(moving29_set) >= per_cat * 5:
        allowed_set = moving29_set
    elif len(non_boring_set) >= per_cat * 5:
        allowed_set = non_boring_set
    else:
        allowed_set = set(ctx.unseen_idx)

    selected = select_diverse_val50(
        ctx.cache_dir, ctx.meta, ctx.frames, ctx.sem, ctx.boxes,
        valid_mask_fn=lambda idx: idx in allowed_set,
        per_cat=per_cat, min_gap=20, split_target=1,
    )
    ts_taipei = taipei_now_str()
    col_titles = [
        "1. Current (I_t)",
        "2. GT Next (I_t+1)",
        "3. Dec(z_wm(I_t))",
        "4. Dec(z_next_pred) vs Copy",
        "5. Action Sens Diff |L-R|",
    ]

    all_pred, all_copy, all_rec, all_delta, all_win = [], [], [], [], []
    mov_pred, mov_copy = [], []
    cat_stats = {}
    out_files = []

    for cat_key, cat_slug, cat_title in CAT_SPECS:
        idxs = selected[cat_key]
        rows = []
        c_pred, c_copy, c_rec, c_delta, c_win = [], [], [], [], []
        c_mpred, c_mcopy = [], []
        for i in idxs:
            inp = ctx.build_wm_inputs(i)
            a_gt = torch.from_numpy(ctx.act16[i]).unsqueeze(0).to(ctx.device)
            a_cf = make_counterfactual_action(a_gt)
            a_l = ctx.act16[i].copy(); a_l[0] = -0.95; a_l[2] = -0.85; a_l[4] = max(0.75, a_l[4]); a_l[5] = 0.0
            a_r = ctx.act16[i].copy(); a_r[0] = +0.95; a_r[2] = +0.85; a_r[4] = max(0.75, a_r[4]); a_r[5] = 0.0
            al_t = torch.from_numpy(a_l).unsqueeze(0).to(ctx.device)
            ar_t = torch.from_numpy(a_r).unsqueeze(0).to(ctx.device)

            o_gt = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                          inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_gt)
            o_cf = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                          inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_cf)
            o_l = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                         inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=al_t)
            o_r = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                         inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=ar_t)

            z_next_gt = torch.from_numpy(ctx.get_z(i + 1)).unsqueeze(0).to(ctx.device)
            win = 1.0 if float((o_gt["z_next_pred"] - z_next_gt).abs().mean().item()) < float((o_cf["z_next_pred"] - z_next_gt).abs().mean().item()) else 0.0

            img_now = ctx.get_img_144(i)
            img_nxt = ctx.get_img_144(i + 1)
            rec_now = ctx.decoder(inp["z_seq"][:, -1])[0].clamp(0, 1)
            rec_pred = ctx.decoder(o_gt["z_next_pred"])[0].clamp(0, 1)
            rec_l = ctx.decoder(o_l["z_next_pred"])[0].clamp(0, 1)
            rec_r = ctx.decoder(o_r["z_next_pred"])[0].clamp(0, 1)

            p_rec = calc_psnr_u8_or_t(rec_now, img_now)
            p_pred = calc_psnr_u8_or_t(rec_pred, img_nxt)
            p_copy = calc_psnr_u8_or_t(img_now, img_nxt)
            diff_lr = (rec_l - rec_r).abs().mean(dim=0)
            delta_lr = float(diff_lr.mean().item())

            c_rec.append(p_rec); c_pred.append(p_pred); c_copy.append(p_copy); c_delta.append(delta_lr); c_win.append(win)
            all_rec.append(p_rec); all_pred.append(p_pred); all_copy.append(p_copy); all_delta.append(delta_lr); all_win.append(win)
            if p_copy < 29.0:
                c_mpred.append(p_pred); c_mcopy.append(p_copy)
                mov_pred.append(p_pred); mov_copy.append(p_copy)

            p1 = tensor_to_u8(img_now)
            p2 = tensor_to_u8(img_nxt)
            p3 = tensor_to_u8(rec_now)
            p4 = tensor_to_u8(rec_pred)
            d_u8 = np.clip(diff_lr.cpu().numpy() * 8.0 * 255.0, 0, 255).astype(np.uint8)
            p5 = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))

            cv2.putText(p1, f"ep={int(ctx.ep_id[i])} #{i} |a|={action_mag_linf(ctx.act16[i]):.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p2, f"GT t+1 | Copy={p_copy:.2f}dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p3, f"Dec(z_wm) {p_rec:.2f}dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(p4, f"Pred {p_pred:.2f}dB ({p_pred-p_copy:+.2f})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 130), 1, cv2.LINE_AA)
            cv2.putText(p5, f"|L-R|={delta_lr:.4f} CF={'WIN' if win>0.5 else 'TIE'}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(np.concatenate([p1, p2, p3, p4, p5], axis=1))

        pm = float(np.mean(c_pred)) if c_pred else 0.0
        cm = float(np.mean(c_copy)) if c_copy else 0.0
        rm = float(np.mean(c_rec)) if c_rec else 0.0
        dm = float(np.mean(c_delta)) if c_delta else 0.0
        wm_v = float(np.mean(c_win)) if c_win else 0.0
        mov_gain_c = float(np.mean(c_mpred) - np.mean(c_mcopy)) if c_mpred else (pm - cm)
        cat_stats[cat_key] = {
            "category": cat_slug, "n_frames": len(idxs), "n_moving_lt29db": len(c_mpred),
            "recon_psnr_mean": round(rm, 2),
            "pred_psnr_mean": round(pm, 2),
            "copy_psnr_mean": round(cm, 2),
            "psnr_gain_over_copy": round(pm - cm, 2),
            "moving_only_psnr_gain_over_copy": round(mov_gain_c, 2),
            "action_sens_delta_rgb": round(dm, 5),
            "cf_win_rate": round(wm_v, 4),
        }
        if rows:
            body = np.concatenate(rows, axis=0)
            banner = build_sheet_banner(
                body.shape[1],
                f"Stage-2 50-Frame Moving Gallery — {cat_title} | {ts_taipei}",
                f"N={len(idxs)} (Mov<29dB={len(c_mpred)}) | Pred={pm:.2f}dB vs Copy={cm:.2f}dB | MovGain={mov_gain_c:+.2f}dB | CF_Win={wm_v*100:.1f}% | |L-R|={dm:.4f}",
                col_titles,
            )
            sheet = np.concatenate([banner, body], axis=0)
            out_jpg = os.path.join(out_dir, f"v3_stage2_val50_{cat_key}.jpg")
            cv2.imwrite(out_jpg, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            out_files.append(out_jpg)

    pm_all = float(np.mean(all_pred)) if all_pred else 0.0
    cm_all = float(np.mean(all_copy)) if all_copy else 0.0
    mov_gain_all = float(np.mean(mov_pred) - np.mean(mov_copy)) if mov_pred else (pm_all - cm_all)
    metrics = {
        "updated_taipei": ts_taipei,
        "total_frames": len(all_pred),
        "n_moving_lt29db": len(mov_pred),
        "recon_psnr_mean": round(float(np.mean(all_rec)) if all_rec else 0.0, 2),
        "pred_psnr_mean": round(pm_all, 2),
        "copy_psnr_mean": round(cm_all, 2),
        "psnr_gain_over_copy": round(pm_all - cm_all, 2),
        "moving_only_psnr_gain_over_copy": round(mov_gain_all, 2),
        "action_sens_delta_rgb": round(float(np.mean(all_delta)) if all_delta else 0.0, 5),
        "cf_win_rate": round(float(np.mean(all_win)) if all_win else 0.0, 4),
        "categories": cat_stats,
    }
    print(f"[Step3 Proof 4 DONE] moving_only_gain={metrics['moving_only_psnr_gain_over_copy']:+.2f}dB (N_mov={len(mov_pred)}/{len(all_pred)})", flush=True)
    return metrics, out_files


# =============================================================================
# PROOF 5: 3-REGIME PHYSICAL DYNAMICS DIAGNOSTIC (ACTIVE-MOVE / ZERO-IN-MOVE / BLOCKED)
# =============================================================================
@torch.no_grad()
def generate_proof5_3regime_dynamics(ctx: EvalContext, out_dir: str, max_per_regime: int = 300):
    print("[Step3 Proof 5] Running 3-Regime Physical Dynamics Diagnostic (Regime A/B/C)...", flush=True)
    classify_unseen_regimes(ctx)
    ts_taipei = taipei_now_str()

    def eval_regime_pool(pool: list, do_cf: bool = False):
        if not pool:
            return {"n_frames": 0, "pred_psnr_mean": 0.0, "copy_psnr_mean": 0.0, "psnr_gain_over_copy": 0.0}
        sub = pool if len(pool) <= max_per_regime else [pool[k] for k in np.linspace(0, len(pool) - 1, max_per_regime, dtype=int)]
        p_preds, p_copies, stuck_ps, no_halluc = [], [], [], []
        cf_wins, cf_rgb, fx_l_list, fx_r_list, fx_opp = [], [], [], [], []
        for idx_k, i in enumerate(sub):
            inp = ctx.build_wm_inputs(i)
            a_gt = torch.from_numpy(ctx.act16[i]).unsqueeze(0).to(ctx.device)
            o_gt = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                          inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_gt)
            rec_gt = ctx.decoder(o_gt["z_next_pred"])[0].clamp(0, 1)
            img_now = ctx.get_img_144(i)
            img_nxt = ctx.get_img_144(i + 1)
            pp = calc_psnr_u8_or_t(rec_gt, img_nxt)
            pc = calc_psnr_u8_or_t(img_now, img_nxt)
            p_preds.append(pp); p_copies.append(pc)
            stuck_ps.append(float(torch.sigmoid(o_gt["stuck_logit"][0, 0]).item()))
            no_halluc.append(1.0 if pp >= 28.0 else 0.0)

            if do_cf:
                a_cf = make_counterfactual_action(a_gt)
                a_l = ctx.act16[i].copy(); a_l[0] = -0.95; a_l[2] = -0.85; a_l[4] = max(0.75, a_l[4]); a_l[5] = 0.0
                a_r = ctx.act16[i].copy(); a_r[0] = +0.95; a_r[2] = +0.85; a_r[4] = max(0.75, a_r[4]); a_r[5] = 0.0
                o_cf = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                              inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_cf)
                o_l = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                             inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
                             a_exec=torch.from_numpy(a_l).unsqueeze(0).to(ctx.device))
                o_r = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                             inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"],
                             a_exec=torch.from_numpy(a_r).unsqueeze(0).to(ctx.device))
                z_next_gt = torch.from_numpy(ctx.get_z(i + 1)).unsqueeze(0).to(ctx.device)
                cf_wins.append(1.0 if float((o_gt["z_next_pred"] - z_next_gt).abs().mean().item()) < float((o_cf["z_next_pred"] - z_next_gt).abs().mean().item()) else 0.0)
                rl = ctx.decoder(o_l["z_next_pred"])[0].clamp(0, 1)
                rr = ctx.decoder(o_r["z_next_pred"])[0].clamp(0, 1)
                cf_rgb.append(float((rl - rr).abs().mean().item()))
                if idx_k % max(1, len(sub) // 60) == 0:
                    u_now = tensor_to_u8(img_now)
                    fl = compute_horizontal_flow_mean(u_now, tensor_to_u8(rl))
                    fr = compute_horizontal_flow_mean(u_now, tensor_to_u8(rr))
                    fx_l_list.append(fl); fx_r_list.append(fr); fx_opp.append(1.0 if (fl * fr < 0.0) else 0.0)

        pm = float(np.mean(p_preds)); cm = float(np.mean(p_copies))
        res = {
            "n_frames": len(sub),
            "pool_total": len(pool),
            "pred_psnr_mean": round(pm, 3),
            "copy_psnr_mean": round(cm, 3),
            "psnr_gain_over_copy": round(pm - cm, 3),
            "stuck_prob_mean": round(float(np.mean(stuck_ps)), 4),
            "no_hallucination_rate_ge28db": round(float(np.mean(no_halluc)), 4),
        }
        if do_cf:
            res["action_sensitivity_delta_rgb"] = round(float(np.mean(cf_rgb)) if cf_rgb else 0.0, 5)
            res["counterfactual_win_rate"] = round(float(np.mean(cf_wins)) if cf_wins else 0.0, 4)
            res["flow_x_left_mean"] = round(float(np.mean(fx_l_list)) if fx_l_list else 0.0, 4)
            res["flow_x_right_mean"] = round(float(np.mean(fx_r_list)) if fx_r_list else 0.0, 4)
            res["flow_opposite_sign_rate"] = round(float(np.mean(fx_opp)) if fx_opp else 0.0, 4)
        return res

    m_a = eval_regime_pool(ctx.regime_a_idxs, do_cf=True)
    m_b = eval_regime_pool(ctx.regime_b_idxs, do_cf=False)
    m_c = eval_regime_pool(ctx.regime_c_idxs, do_cf=False)

    # Render 12-row visual proof strip (4 scenes x 3 regimes) + 4-step rollout MP4!
    col_titles = [
        "1. Current (I_t) + Input",
        "2. GT Next (I_t+1) + Copy",
        "3. Dec(z_next(GT)) + Gain",
        "4. Counterfactual Action",
        "5. Motion |Pred - I_t| + Stuck",
    ]
    W_ALL = SEM_W * 5
    strip_rows = [
        build_sheet_banner(
            W_ALL,
            f"V3 3-Regime Physical Dynamics Diagnostic (Active-Move / Zero-In-Inertia / Input-Blocked) | {ts_taipei}",
            f"RegA(ActiveMove N={m_a['n_frames']}): Pred={m_a['pred_psnr_mean']:.2f} vs Copy={m_a['copy_psnr_mean']:.2f} ({m_a['psnr_gain_over_copy']:+.2f}) | RegB(Inertia N={m_b['n_frames']}): {m_b['pred_psnr_mean']:.2f} vs {m_b['copy_psnr_mean']:.2f} ({m_b['psnr_gain_over_copy']:+.2f}) | RegC(Blocked N={m_c['n_frames']}): {m_c['pred_psnr_mean']:.2f}dB Stuck={m_c.get('stuck_prob_mean',0):.2f}",
            col_titles,
        )
    ]

    regimes_spec = [
        ("REGIME A: Active Input + Real Motion (|a|>0.15, Copy<28dB)", (40, 125, 75), ctx.regime_a_idxs),
        ("REGIME B: Zero Input + Inertial/Exogenous Motion (|a|<0.05, Copy<28dB)", (45, 95, 150), ctx.regime_b_idxs),
        ("REGIME C: Active Input + Blocked/Stationary (|LY|>0.35|R2>0.35, Copy>31dB)", (145, 65, 55), ctx.regime_c_idxs),
    ]
    vid_frames = []

    for r_title, r_col, r_pool in regimes_spec:
        sec_bar = np.zeros((26, W_ALL, 3), dtype=np.uint8)
        sec_bar[:] = r_col
        cv2.putText(sec_bar, f"{r_title} (pool={len(r_pool)})", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        strip_rows.append(sec_bar)

        picks = pick_diverse_ep_scenes(ctx, r_pool, 4, min_gap=10)
        for i in picks:
            inp = ctx.build_wm_inputs(i)
            a_gt = torch.from_numpy(ctx.act16[i]).unsqueeze(0).to(ctx.device)
            a_cf = make_counterfactual_action(a_gt)
            o_gt = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                          inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_gt)
            o_cf = ctx.wm(inp["z_seq"], inp["a_hist"], inp["dt_seq"], inp["rope_cos"], inp["rope_sin"], inp["vm"],
                          inp["ivec"], inp["nav_hint"], inp["dt_next"], inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=a_cf)

            img_now = ctx.get_img_144(i)
            img_nxt = ctx.get_img_144(i + 1)
            rec_gt = ctx.decoder(o_gt["z_next_pred"])[0].clamp(0, 1)
            rec_cf = ctx.decoder(o_cf["z_next_pred"])[0].clamp(0, 1)
            p_pred = calc_psnr_u8_or_t(rec_gt, img_nxt)
            p_copy = calc_psnr_u8_or_t(img_now, img_nxt)
            stuck_p = float(torch.sigmoid(o_gt["stuck_logit"][0, 0]).item())
            mot_t = (rec_gt - img_now).abs().mean(dim=0)
            mot_val = float(mot_t.mean().item())

            p1, p2, p3, p4 = tensor_to_u8(img_now), tensor_to_u8(img_nxt), tensor_to_u8(rec_gt), tensor_to_u8(rec_cf)
            m_u8 = np.clip(mot_t.cpu().numpy() * 8.0 * 255.0, 0, 255).astype(np.uint8)
            p5 = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(m_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))

            a = ctx.act16[i]
            cv2.putText(p1, f"ep={int(ctx.ep_id[i])} LX={a[0]:+.2f} LY={a[1]:+.2f} R2={a[4]:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p2, f"GT t+1 | Copy={p_copy:.2f}dB", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p3, f"Pred={p_pred:.2f}dB ({p_pred-p_copy:+.2f})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 130), 1, cv2.LINE_AA)
            cv2.putText(p4, f"CF |Pred-CF|={float((rec_gt-rec_cf).abs().mean().item()):.4f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 110), 1, cv2.LINE_AA)
            cv2.putText(p5, f"|Pred-I_t|={mot_val:.4f} Stuck={stuck_p:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
            strip_rows.append(np.concatenate([p1, p2, p3, p4, p5], axis=1))

            # Add 4-step rollout clip for first 2 picks of each regime into MP4!
            if len(vid_frames) < 120:
                z_s = inp["z_seq"].clone(); a_s = inp["a_hist"].clone(); dt_s = inp["dt_seq"].clone(); vm_s = inp["vm"].clone()
                for st in range(4):
                    fi = min(ctx.total_n - 2, i + st)
                    dt_st = float(np.clip(ctx.ts[fi + 1] - ctx.ts[fi], 0.02, 0.35))
                    if dt_st <= 1e-4:
                        dt_st = 0.04
                    dn = torch.tensor([[dt_st]], dtype=torch.float32, device=ctx.device)
                    ag = torch.from_numpy(ctx.act16[fi]).unsqueeze(0).to(ctx.device)
                    rc_s, rs_s = compute_continuous_rope(dt_s, 64)
                    os_ = ctx.wm(z_s, a_s, dt_s, rc_s, rs_s, vm_s, inp["ivec"], inp["nav_hint"], dn, inp["obj_mem_slots"], inp["obj_mem_mask"], a_exec=ag)
                    im_n = ctx.get_img_144(fi)
                    im_g = ctx.get_img_144(fi + 1)
                    im_p = ctx.decoder(os_["z_next_pred"])[0].clamp(0, 1)
                    ps = calc_psnr_u8_or_t(im_p, im_g)
                    pc_s = calc_psnr_u8_or_t(im_n, im_g)
                    md = (im_p - im_n).abs().mean(dim=0)
                    v1, v2, v3 = tensor_to_u8(im_n), tensor_to_u8(im_g), tensor_to_u8(im_p)
                    v4 = np.ascontiguousarray(cv2.cvtColor(cv2.applyColorMap(np.clip(md.cpu().numpy() * 8.0 * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))
                    cv2.putText(v1, f"{r_title[:8]} t+{st+1} ep={int(ctx.ep_id[i])}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(v2, f"GT t+{st+1} (Copy={pc_s:.1f}dB)", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(v3, f"AR Pred {ps:.2f}dB ({ps-pc_s:+.2f})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (100, 255, 130), 1, cv2.LINE_AA)
                    cv2.putText(v4, f"Motion |Pred-I|={float(md.mean().item()):.4f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
                    vfr = np.concatenate([v1, v2, v3, v4], axis=1)
                    for _ in range(3):
                        vid_frames.append(vfr)
                    z_s = torch.cat([z_s[:, 1:], os_["z_next_pred"].unsqueeze(1)], dim=1)
                    a_s = torch.cat([a_s[:, 1:], ag.unsqueeze(1)], dim=1)
                    dt_s = torch.cat([(dt_s[:, 1:] + dn).clamp(max=2.0), torch.zeros_like(dn)], dim=1)
                    vm_s = torch.cat([vm_s[:, 1:], torch.ones_like(dn)], dim=1)

    jpg_p = os.path.join(out_dir, "v3_3regime_dynamics_proof.jpg")
    mp4_p = os.path.join(out_dir, "v3_3regime_dynamics_proof.mp4")
    cv2.imwrite(jpg_p, cv2.cvtColor(np.concatenate(strip_rows, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    write_mp4_rgb(vid_frames, mp4_p, fps=10.0)

    metrics = {
        "updated_taipei": ts_taipei,
        "regime_A_active_moving": m_a,
        "regime_B_zero_input_moving": m_b,
        "regime_C_input_blocked_stationary": m_c,
    }
    print(f"[Step3 Proof 5 DONE] {json.dumps(metrics)}", flush=True)
    return metrics, [jpg_p, mp4_p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", "--ckpt-dir", dest="out_dir", required=True)
    ap.add_argument("--vision-ckpt", default="")
    ap.add_argument("--wm-ckpt", default="")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--max-val-samples", type=int, default=800)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vision_ckpt = args.vision_ckpt if args.vision_ckpt else os.path.join(args.out_dir, "vision_v3_best.pt")
    if args.wm_ckpt:
        wm_ckpt = args.wm_ckpt
    else:
        wm_ckpt = os.path.join(args.out_dir, "world_model_v3_best.pt")
        if not os.path.exists(wm_ckpt) and os.path.exists(os.path.join(args.out_dir, "wm_v3_best.pt")):
            wm_ckpt = os.path.join(args.out_dir, "wm_v3_best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ctx = EvalContext(args.cache_dir, vision_ckpt, wm_ckpt, args.bundle_dir, device)
    print(f"[V3 Step3] Loaded VisionV3 + WorldModelV3 on {device} | unseen Val/Test anchors={len(ctx.unseen_idx):,}", flush=True)

    m1, files1 = generate_proof1_counterfactual(ctx, args.out_dir, max_eval=args.max_val_samples)
    m2, files2 = generate_proof2_memory_radar(ctx, args.out_dir, max_eval=args.max_val_samples)
    m3, files3 = generate_proof3_campose_and_antibailout(ctx, args.out_dir, max_eval=args.max_val_samples)
    m4, files4 = generate_proof4_val50_stage2_gallery(ctx, args.out_dir, per_cat=10)
    m5, files5 = generate_proof5_3regime_dynamics(ctx, args.out_dir, max_per_regime=min(300, args.max_val_samples))

    summary = {
        "updated_taipei": taipei_now_str(),
        "unseen_anchors_total": len(ctx.unseen_idx),
        "proof1_counterfactual_dynamics": m1,
        "proof2_ego_memory_radar": m2,
        "proof3_campose_and_antibailout": m3,
        "proof4_stage2_val50_gallery": m4,
        "proof5_3regime_dynamics": m5,
    }
    summary_p = os.path.join(args.out_dir, "v3_eval_summary.json")
    with open(summary_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[V3 Step3 DONE] Saved summary -> {summary_p}\n{json.dumps(summary, indent=2)}", flush=True)

    if args.gcs_dir:
        base = args.gcs_dir.rstrip("/")
        for fp in files1 + files2 + files3 + files4 + files5 + [summary_p]:
            if os.path.exists(fp):
                gcs_upload(fp, f"{base}/eval_proofs/{os.path.basename(fp)}")
        for fp in files4 + [f for f in files5 if f.endswith(".jpg")]:
            if os.path.exists(fp):
                gcs_upload(fp, f"{base}/previews/{os.path.basename(fp)}")
        for fp in [f for f in files5 if f.endswith(".mp4")]:
            if os.path.exists(fp):
                gcs_upload(fp, f"{base}/videos/{os.path.basename(fp)}")


if __name__ == "__main__":
    main()
