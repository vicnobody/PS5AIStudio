#!/usr/bin/env python3
"""
V4.0 Stage 2 — Two-Phase Decoupled Causal-Flow + ActionChunk + K6-DPO World Model Trainer
(`gcp_v40_step2_world_model.py`):
=========================================================================================
Strictly additive & isolated from V3.0 / V3.1 / V3.2 / V3.3 (`gcp_v3*_step2_world_model.py` untouched).

Core V4.0 Training Innovations:
  1. Two-Phase Decoupled Schedule (`--phase-a-epochs`, default `5` of `14`):
     - **Phase A (Ep 1..`phase_a_epochs`) — Pure Physics & Causal Dynamics Identification**:
       Trains `flow_inertia` + `delta_flow_action` + `ego_speed_head` (with stationary zero-speed anchor L1
       loss `L_zero_spd`) + `11D PhysRisk` (`phys_risk_net`) + exogenous causal `temporal` trunk, with ZERO
       imitation policy gradient interference. Checkpoints peak Phase-A Physics/Risk weights.
     - **Phase B (Ep `phase_a_epochs+1`..`epochs`) — Zero-Drift Policy, DPO, Memory & 12-SF Skill Convergence**:
       Reloads peak Phase-A physics weights and STRICTLY FREEZES `PhysRisk11` + `ego_speed_head` + `flow_inertia`
       (+ exogenous `temporal` feeding them) in `.eval()` mode (`0.000000` drift!), while converging:
         * `H=4` Continuous Action Chunking (`act_chunk [B, 4, 6]`, respecting `policy_weight == 0.0` on open-loop weave!)
         * `K6 Action-DPO Margin Loss` (`L_k6_dpo` suppressing unsafe neural stick/button proposals vs SF/K6 safe actions)
         * `BtnAP` + `4x Triangle Anti-Bailout` + `3x Anti-Climb`
         * `32-Slot Ego-Centric Object Memory` (`mem_target_bearing` + `mem_hit_prob`)
         * `12-SF Hierarchical Skill Router` (`skill_logits [B, 12]`) + Calibrated `stage_done_prob`
         * Continued refinement of `delta_flow_action` under `L_cf_sym` + `2x` mirror residual flow supervision!
  2. Horizontal-Flip Symmetric Counterfactual Loss (`L_cf_sym`) & Every-Epoch Gate A Audit:
     - Enforces `delta_flow_x(flip_x(z_now), -LX) == -flip_x(delta_flow_x(z_now, +LX))` (and even symmetry on `y`),
       plus `2x` empirical horizontal-mirror residual supervision on `(flow_gt_5f - flow_inertia_5f.detach())`.
     - Evaluates Gate A (`LX = -1 vs +1` `+5f` flow EPE pixel divergence on `72x128`, signed dx shift, sign-flip
       pass rate, mirror symmetry error, and `< 1e-7` zero-at-zero invariant) every validation epoch!
  3. Seamless Base 125K + `--extra-shard-dir` Packing & Zero-Missing-Teacher Auto-Extraction:
     - Accepts `--extra-shard-dir` (matching `run_v40_gcp_remote.sh launch_train`), `--cache-dir`, or both.
     - Saves both `"model"` and `"model_state_dict"` in `wm_v40_best.pt` for 100% compatibility with
       `export_v40_coreml.py` AND V3.x offline HUD/eval scripts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_kwargs):  # type: ignore[misc]
        return it

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)
_PARENT_BUNDLE = os.path.join(os.path.dirname(V3_DIR), "gcp_v2_bundle")
if os.path.isdir(_PARENT_BUNDLE) and _PARENT_BUNDLE not in sys.path:
    sys.path.insert(0, _PARENT_BUNDLE)

# Import `models_v40` FIRST so its lightweight `timm` fallback guard is active before `models_v3` imports
from models_v40 import (
    ACTION_CHUNK_H,
    ACTION_CONT_DIM,
    NUM_SKILLS_12,
    SKILL_NAMES_12,
    WorldModelV40_CausalFlow_ActionChunk,
    flip_action_horizontal,
)
from models_v3 import (
    IMG_H,
    IMG_W,
    SEM_H,
    SEM_W,
    WM_CH,
    WM_H,
    WM_W,
    ACT_DIM,
    INTENT_DIM,
    NUM_BUTTONS,
    NUM_DET_CLASSES,
    OBJ_MEM_SLOTS,
    OBJ_MEM_DIM,
    NAV_HINT_DIM,
    SharedLatentDecoderV3,
    VisionV3_ConvNeXtFemto,
    compute_continuous_rope,
)
from models_v32 import (
    DEPTH_CUE_DIM,
    assemble_depth_cue_6d,
    compute_depth_cue_3band_torch,
)
from models_v33 import (
    PHYS_RISK_DIM,
    make_align_corners_false_grid,
    warp_with_norm_flow,
)
from gcp_v3_step2_world_model import (
    BTN_IDX_SQUARE,
    BTN_IDX_TRIANGLE,
    bin_f1_np,
    build_ego_memory_slots,
    fit_temperature_1d,
    focal_bce_smooth,
    load_intent_bank,
    make_counterfactual_action,
    ms_grad_loss,
    pixel_manifold_loss,
    polar_stick_loss_per_sample,
    precompute_episode_kinematics,
    tie_safe_auroc_np,
)
from gcp_v32_step2_world_model import (
    average_precision_np,
    build_deterministic_val_indices,
    button_active_metrics_np,
)
from gcp_v33_step2_world_model import (
    FLOW_SRC_H,
    FLOW_SRC_W,
    HORIZONS,
    _flow_epe_and_cos,
    dumb_blur_torch,
    extract_dis_flow_cache,
    ssim_batch_torch,
    tv_smooth_loss,
)

DET_H, DET_W = IMG_H // 8, IMG_W // 8
MAX_OBJ_BOXES = 6

DEFAULT_BASE_CACHE_CANDIDATES: Tuple[str, ...] = (
    "/mnt/disks/nvme/v31_unified_125k",
    "/mnt/disks/data/v31_unified_125k",
    os.path.expanduser("~/v31_unified_125k"),
    os.path.expanduser("~/v40_train_workspace/v31_unified_125k"),
)


def _find_meta_npz(folder: str, explicit_meta: str = "") -> str:
    if explicit_meta and os.path.isfile(explicit_meta):
        return explicit_meta
    for fn in ("v40_meta.npz", "v3_meta.npz", "v2_meta.npz"):
        p = os.path.join(folder, fn)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No v40_meta.npz or v3_meta.npz found in {folder}")


def _extract_top6_boxes_fast_np(hm_c: np.ndarray, wh_c: np.ndarray) -> np.ndarray:
    """Decode top-6 `[cx, cy, w, h, cls, conf]` boxes from student `VisionV3` `36x64` CenterNet heatmaps."""
    boxes = np.zeros((MAX_OBJ_BOXES, 6), dtype=np.float32)
    hm = hm_c.astype(np.float32).copy()
    hm[:, 26:, :15] = 0.0  # exclude lower-left minimap
    cands = []
    for cls_id in range(hm.shape[0]):
        m = hm[cls_id]
        if float(m.max()) < 0.35:
            continue
        ys, xs = np.where(m >= 0.35)
        for y, x in zip(ys, xs):
            v = float(m[y, x])
            y0, y1 = max(0, y - 1), min(DET_H, y + 2)
            x0, x1 = max(0, x - 1), min(DET_W, x + 2)
            if v >= float(m[y0:y1, x0:x1].max()) - 1e-6:
                cands.append((v, cls_id, x, y))
    cands.sort(reverse=True)
    for k, (conf, cls_id, x, y) in enumerate(cands[:MAX_OBJ_BOXES]):
        boxes[k] = [
            (x + 0.5) / float(DET_W),
            (y + 0.5) / float(DET_H),
            float(np.clip(wh_c[0, y, x], 0.02, 1.0)),
            float(np.clip(wh_c[1, y, x], 0.02, 1.0)),
            float(cls_id),
            conf,
        ]
    return boxes


@torch.no_grad()
def extract_v40_caches_and_decoder(
    cache_dir: str,
    vision_ckpt: str,
    device: torch.device,
    batch_size: int = 96,
    meta_npz: str = "",
    z_cache_path: str = "",
    depth_cue_cache_path: str = "",
    allow_synthetic_vision_fallback: bool = False,
) -> Tuple[str, str, nn.Module]:
    """
    1. Reuses frozen `z_wm_v3_64x18x32.f16` + `student_depth_cue_v40.npz` + teacher caches if already present.
    2. For newly packed V4.0 shards (`pack_v40_memmap_shard.py`) that only contain `frames_288x512_rgb.u8`
       + `v40_meta.npz`, extracts `z_wm`, `student_u3`, `ego_speed_gt` (enforcing `0.0` on `ego_speed_zero_anchor`!),
       AND auto-populates missing `teacher_depth_144x256.f16`, `teacher_obj_boxes_6x6.f32`,
       `teacher_road_cx.f32`, `teacher_has_road.u8` in a SINGLE frozen `VisionV3` pass!
    """
    meta_path = _find_meta_npz(cache_dir, meta_npz)
    meta = dict(np.load(meta_path, allow_pickle=True))
    total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))

    z_path = z_cache_path if z_cache_path else os.path.join(cache_dir, "z_wm_v3_64x18x32.f16")
    dc_path = depth_cue_cache_path if depth_cue_cache_path else os.path.join(cache_dir, "student_depth_cue_v40.npz")
    dep_path = os.path.join(cache_dir, "teacher_depth_144x256.f16")
    boxes_path = os.path.join(cache_dir, "teacher_obj_boxes_6x6.f32")
    rcx_path = os.path.join(cache_dir, "teacher_road_cx.f32")
    hroad_path = os.path.join(cache_dir, "teacher_has_road.u8")

    expected_z_bytes = total_n * WM_CH * WM_H * WM_W * 2
    expected_dep_bytes = total_n * SEM_H * SEM_W * 2
    expected_box_bytes = total_n * MAX_OBJ_BOXES * 6 * 4

    need_z = not (os.path.exists(z_path) and os.path.getsize(z_path) == expected_z_bytes)
    need_dep = not (os.path.exists(dep_path) and os.path.getsize(dep_path) == expected_dep_bytes)
    need_boxes = not (os.path.exists(boxes_path) and os.path.getsize(boxes_path) == expected_box_bytes)
    need_road = not (
        os.path.exists(rcx_path)
        and os.path.getsize(rcx_path) == total_n * 4
        and os.path.exists(hroad_path)
        and os.path.getsize(hroad_path) == total_n
    )
    need_dc = True
    if os.path.exists(dc_path):
        try:
            dck = np.load(dc_path)
            if int(dck["total_n"]) == total_n and dck["student_u3"].shape == (total_n, 3):
                need_dc = False
        except Exception:
            need_dc = True

    vis = None
    has_vis_ckpt = bool(vision_ckpt and os.path.isfile(vision_ckpt))
    if has_vis_ckpt:
        vis = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
        ck = torch.load(vision_ckpt, map_location=device, weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        vis.load_state_dict(sd, strict=True)
        for p in vis.parameters():
            p.requires_grad_(False)
        shared_decoder = vis.shared_decoder.to(device).eval()
    else:
        if not allow_synthetic_vision_fallback:
            raise FileNotFoundError(
                f"Vision checkpoint not found: {vision_ckpt}. Pass --vision-ckpt <vision_v31_best.pt>."
            )
        shared_decoder = SharedLatentDecoderV3(WM_CH).to(device).eval()
        for p in shared_decoder.parameters():
            p.requires_grad_(False)

    if need_z or need_dc or need_dep or need_boxes or need_road:
        frames = np.memmap(
            os.path.join(cache_dir, "frames_288x512_rgb.u8"),
            dtype=np.uint8,
            mode="r",
            shape=(total_n, IMG_H, IMG_W, 3),
        )
        z_mm = np.memmap(z_path, dtype=np.float16, mode="w+", shape=(total_n, WM_CH, WM_H, WM_W)) if need_z else None
        dep_mm = np.memmap(dep_path, dtype=np.float16, mode="w+", shape=(total_n, SEM_H, SEM_W)) if need_dep else None
        box_mm = np.memmap(boxes_path, dtype=np.float32, mode="w+", shape=(total_n, MAX_OBJ_BOXES, 6)) if need_boxes else None
        rcx_arr = meta["road_cx_hint"].astype(np.float32).copy() if ("road_cx_hint" in meta and len(meta["road_cx_hint"]) == total_n) else np.zeros((total_n,), dtype=np.float32)
        hroad_arr = meta["has_road_hint"].astype(np.uint8).copy() if ("has_road_hint" in meta and len(meta["has_road_hint"]) == total_n) else np.ones((total_n,), dtype=np.uint8)

        student_u3 = np.zeros((total_n, 3), dtype=np.float32) if need_dc else None
        raw_flow_px = np.zeros((total_n,), dtype=np.float32) if need_dc else None
        luma_w = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
        prev_gray_last = None
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        # Deterministic synthetic 3->64 projection only used in offline `--self-test` without `vision_v31_best.pt`
        synth_proj = None
        if vis is None:
            g_cpu = torch.Generator(device="cpu")
            g_cpu.manual_seed(20261225)
            synth_proj = (torch.randn(WM_CH, 3, 1, 1, generator=g_cpu) * 0.85).to(device)

        for i in tqdm(range(0, total_n, batch_size), desc="Stage2 V4.0: Extracting Vision caches"):
            j = min(total_n, i + batch_size)
            x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
            if vis is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    vo = vis(x, run_decoder=False)
                z_b = vo["z_wm"].float()
                dep_b = vo["depth"].float()[:, 0]  # [B, 144, 256]
                sem_b = vo["sem_logits"].argmax(dim=1)  # [B, 144, 256]
                hm_b = torch.sigmoid(vo["det_hm_logits"].float()).cpu().numpy()
                wh_b = vo["det_wh"].float().cpu().numpy()
            else:
                x18 = F.interpolate(x * 2.0 - 1.0, size=(WM_H, WM_W), mode="area")
                z_b = (4.0 * torch.tanh(F.conv2d(x18, synth_proj) * 0.5))
                # Vertical gradient inverse depth prior for synthetic smoke test
                yy = torch.linspace(0.10, 0.90, SEM_H, device=device).reshape(1, SEM_H, 1).expand(j - i, SEM_H, SEM_W)
                dep_b = (0.7 * yy + 0.3 * F.interpolate(x.mean(dim=1, keepdim=True), size=(SEM_H, SEM_W), mode="bilinear", align_corners=False)[:, 0]).clamp(0.0, 1.0)
                sem_b = None
                hm_b = None
                wh_b = None

            if need_z and z_mm is not None:
                z_mm[i:j] = z_b.cpu().numpy().astype(np.float16)
            if need_dep and dep_mm is not None:
                dep_mm[i:j] = dep_b.cpu().numpy().astype(np.float16)
            if need_boxes and box_mm is not None:
                if hm_b is not None and wh_b is not None:
                    for k in range(j - i):
                        box_mm[i + k] = _extract_top6_boxes_fast_np(hm_b[k], wh_b[k])
                else:
                    box_mm[i:j] = 0.0
            if need_road and sem_b is not None:
                sem_np = sem_b.cpu().numpy()
                sem_np[:, int(SEM_H * 0.68) :, : int(SEM_W * 0.24)] = 0
                for k in range(j - i):
                    rm = sem_np[k, SEM_H // 2 :, :] == 2
                    if rm.sum() >= 60:
                        xs = np.where(rm)[1]
                        rcx_arr[i + k] = float((xs.mean() / SEM_W) * 2.0 - 1.0)
                        hroad_arr[i + k] = 1

            if need_dc and student_u3 is not None and raw_flow_px is not None:
                u3_b = compute_depth_cue_3band_torch(dep_b.unsqueeze(1))
                student_u3[i:j] = u3_b.cpu().numpy()

                g = F.interpolate((x * luma_w).sum(dim=1, keepdim=True), size=(72, 128), mode="area")[:, 0]
                g_prev = torch.cat([prev_gray_last if prev_gray_last is not None else g[0:1], g[:-1]], dim=0)
                prev_gray_last = g[-1:].detach()
                dt_im = (g - g_prev).abs()
                gx = torch.zeros_like(g)
                gy = torch.zeros_like(g)
                gx[:, :, 1:-1] = 0.5 * (g[:, :, 2:] - g[:, :, :-2])
                gy[:, 1:-1, :] = 0.5 * (g[:, 2:, :] - g[:, :-2, :])
                grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
                v_norm = (dt_im / (grad_mag + 0.06)).clamp(0.0, 4.0)
                v_l = v_norm[:, 40:62, 6:36].mean(dim=(1, 2))
                v_r = v_norm[:, 40:62, 92:122].mean(dim=(1, 2))
                v_road = 0.70 * torch.minimum(v_l, v_r) + 0.30 * torch.maximum(v_l, v_r)
                raw_flow_px[i:j] = v_road.cpu().numpy()

        if z_mm is not None:
            z_mm.flush()
        if dep_mm is not None:
            dep_mm.flush()
        if box_mm is not None:
            box_mm.flush()
        if need_road:
            rcx_arr.tofile(rcx_path)
            hroad_arr.tofile(hroad_path)

        if need_dc and student_u3 is not None and raw_flow_px is not None:
            ep_id = meta["ep_id"]
            sp_id = meta["split_id"]
            ts_sec = meta["ts_sec"].astype(np.float64)
            zero_anc = meta["ego_speed_zero_anchor"].astype(np.uint8) if "ego_speed_zero_anchor" in meta else np.zeros((total_n,), dtype=np.uint8)
            rx_prev = np.zeros(total_n, dtype=np.float32)
            rx_prev[1:] = np.abs(meta["act16"][:-1, 2].astype(np.float32))

            ego_speed_gt = np.zeros(total_n, dtype=np.float32)
            has_speed_gt = np.zeros(total_n, dtype=np.uint8)
            for k in range(1, total_n):
                if zero_anc[k] == 1:
                    ego_speed_gt[k] = 0.0
                    has_speed_gt[k] = 1
                elif ep_id[k] == ep_id[k - 1] and sp_id[k] == sp_id[k - 1]:
                    dt = float(ts_sec[k] - ts_sec[k - 1])
                    if 0.012 <= dt <= 0.30:
                        v_px_s = float(raw_flow_px[k]) / dt
                        v_eff = max(0.0, v_px_s - 4.5 * float(rx_prev[k]))
                        ego_speed_gt[k] = float(math.tanh(v_eff / 18.0))
                        has_speed_gt[k] = 1
            if zero_anc[0] == 1:
                ego_speed_gt[0] = 0.0
                has_speed_gt[0] = 1

            for k in range(1, total_n):
                if zero_anc[k] == 1:
                    ego_speed_gt[k] = 0.0
                elif has_speed_gt[k] == 1 and has_speed_gt[k - 1] == 1 and ep_id[k] == ep_id[k - 1] and zero_anc[k - 1] == 0:
                    ego_speed_gt[k] = 0.55 * ego_speed_gt[k] + 0.45 * ego_speed_gt[k - 1]

            np.savez_compressed(
                dc_path,
                total_n=np.int64(total_n),
                student_u3=student_u3.astype(np.float32),
                ego_speed_gt=ego_speed_gt.astype(np.float32),
                has_speed_gt=has_speed_gt.astype(np.uint8),
            )

    del vis
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return z_path, dc_path, shared_decoder


def merge_base_and_extra_shards(base_dir: str, extra_dir: str, merged_dir: str) -> Tuple[str, str]:
    """
    Concatenate base 125K cache (`base_dir`) + newly packed V4.0 shard (`extra_dir`) into `merged_dir`
    when BOTH are present. Reuses already-merged directory if frame counts match!
    """
    base_meta_p = _find_meta_npz(base_dir)
    extra_meta_p = _find_meta_npz(extra_dir)
    bm = dict(np.load(base_meta_p, allow_pickle=True))
    em = dict(np.load(extra_meta_p, allow_pickle=True))
    n_b = int(bm["total_n"]) if "total_n" in bm else len(bm["ep_id"])
    n_e = int(em["total_n"]) if "total_n" in em else len(em["ep_id"])
    tot = n_b + n_e

    os.makedirs(merged_dir, exist_ok=True)
    merged_meta_p = os.path.join(merged_dir, "v40_meta.npz")
    merged_rgb_p = os.path.join(merged_dir, "frames_288x512_rgb.u8")
    if (
        os.path.isfile(merged_meta_p)
        and os.path.isfile(merged_rgb_p)
        and os.path.getsize(merged_rgb_p) == tot * IMG_H * IMG_W * 3
    ):
        m_chk = np.load(merged_meta_p, allow_pickle=True)
        if int(m_chk["total_n"]) == tot:
            print(f"[Stage2 V4.0] Reusing merged V4.0 dataset cache: {merged_dir} ({tot:,} frames)", flush=True)
            return merged_dir, merged_meta_p

    print(f"[Stage2 V4.0] Merging Base ({n_b:,}) + Extra V4.0 Shards ({n_e:,}) -> {tot:,} frames in {merged_dir}", flush=True)
    mm_out = np.memmap(merged_rgb_p, dtype=np.uint8, mode="w+", shape=(tot, IMG_H, IMG_W, 3))
    mm_b = np.memmap(os.path.join(base_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(n_b, IMG_H, IMG_W, 3))
    mm_e = np.memmap(os.path.join(extra_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(n_e, IMG_H, IMG_W, 3))
    for i in range(0, n_b, 2048):
        j = min(n_b, i + 2048)
        mm_out[i:j] = mm_b[i:j]
    for i in range(0, n_e, 2048):
        j = min(n_e, i + 2048)
        mm_out[n_b + i : n_b + j] = mm_e[i:j]
    mm_out.flush()

    # Ensure disjoint episode IDs
    max_base_ep = int(bm["ep_id"].max()) if n_b > 0 else 0
    extra_ep = em["ep_id"].astype(np.int32)
    if int(extra_ep.min()) <= max_base_ep:
        extra_ep = extra_ep + (max_base_ep + 1000)

    def _cat_1d(key: str, dtype, default_val=0):
        a = bm[key].astype(dtype) if key in bm else np.full((n_b,), default_val, dtype=dtype)
        b = em[key].astype(dtype) if key in em else np.full((n_e,), default_val, dtype=dtype)
        return np.concatenate([a, b], axis=0)

    def _cat_nd(key: str, dtype, tail_shape: Tuple[int, ...], default_val=0):
        a = bm[key].astype(dtype) if key in bm else np.full((n_b,) + tail_shape, default_val, dtype=dtype)
        b = em[key].astype(dtype) if key in em else np.full((n_e,) + tail_shape, default_val, dtype=dtype)
        return np.concatenate([a, b], axis=0)

    np.savez_compressed(
        merged_meta_p,
        total_n=np.int64(tot),
        n_old=np.int64(n_b),
        n_new=np.int64(n_e),
        ep_id=np.concatenate([bm["ep_id"].astype(np.int32), extra_ep], axis=0),
        split_id=_cat_1d("split_id", np.uint8, 0),
        domain_id=_cat_1d("domain_id", np.uint8, 4),
        ts_sec=_cat_1d("ts_sec", np.float32, 0.0),
        act16=_cat_nd("act16", np.float32, (16,), 0.0),
        has_action=_cat_1d("has_action", np.uint8, 1),
        has_buttons=_cat_1d("has_buttons", np.uint8, 1),
        has_risk_lbl=_cat_1d("has_risk_lbl", np.uint8, 0),
        has_nav_lbl=_cat_1d("has_nav_lbl", np.uint8, 0),
        has_stuck_lbl=_cat_1d("has_stuck_lbl", np.uint8, 0),
        game_state13=_cat_nd("game_state13", np.uint8, (13,), 0),
        qte_cls=_cat_1d("qte_cls", np.uint8, 0),
        nav_hint=_cat_1d("nav_hint", np.float32, 0.0),
        has_gps=_cat_1d("has_gps", np.uint8, 0),
        risk_05s=_cat_1d("risk_05s", np.uint8, 0),
        risk_score_clean=_cat_1d("risk_score_clean", np.float32, 0.0),
        stuck_flag=_cat_1d("stuck_flag", np.uint8, 0),
        cam_pose=_cat_nd("cam_pose", np.float32, (3,), 0.0),
        policy_weight=_cat_1d("policy_weight", np.float32, 1.0),
        tri_suppress=_cat_1d("tri_suppress", np.uint8, 0),
        is_cam_pose_clip=_cat_1d("is_cam_pose_clip", np.uint8, 0),
        is_water_scene=_cat_1d("is_water_scene", np.uint8, 0),
        drop_frame_mask=_cat_1d("drop_frame_mask", np.uint8, 0),
        in_boat=_cat_1d("in_boat", np.uint8, 0),
        sidewalk_drift=_cat_1d("sidewalk_drift", np.uint8, 0),
        shadow_div=_cat_1d("shadow_div", np.float32, 0.0),
        ego_speed_zero_anchor=_cat_1d("ego_speed_zero_anchor", np.uint8, 0),
        k6_neg_act16=_cat_nd("k6_neg_act16", np.float32, (16,), 0.0),
        has_k6_neg=_cat_1d("has_k6_neg", np.uint8, 0),
        skill_id_12=_cat_1d("skill_id_12", np.int8, -1),
        skill_names_12=np.asarray(SKILL_NAMES_12),
        stage_done_verified=_cat_1d("stage_done_verified", np.float32, 0.0),
        has_stage_done_lbl=_cat_1d("has_stage_done_lbl", np.uint8, 0),
    )
    return merged_dir, merged_meta_p


class V40StratifiedBatchSampler(Sampler):
    """
    V4.0 6-Bucket Stratified Batch Sampler:
    Extends V3.3's gentle flat stratification (`hard_edge` capped at ~15.6%) with dedicated quota
    for V4.0 Auto-SysID / K6-DPO / Zero-Speed Anchor / Skill-Transition frames (`domain_id == 4` or V4.0 tags),
    ensuring every batch exercises counterfactual steering, zero-speed anchors, and K6 DPO!
    """

    BUCKET_NAMES = [
        "v40_sysid_dpo_skill",
        "ps5_clean_drive",
        "web_84k_drive",
        "hard_edge",
        "on_foot_qte",
        "water_menu_neg",
    ]

    def __init__(self, dataset: "V40WorldModelDataset", batch_size: int = 32, samples_per_epoch: int = 56000, seed: int = 42):
        super().__init__()
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 1

        v_idx = np.asarray(dataset.valid_idx, dtype=np.int64)
        dom = np.asarray(dataset.domain)
        gs13 = np.asarray(dataset.state13)
        pw = np.asarray(dataset.policy_weight)
        risk = np.asarray(dataset.risk05)
        has_risk = np.asarray(dataset.has_risk_lbl)
        qte = np.asarray(dataset.qte)
        is_cp = np.asarray(dataset.is_cam_pose_clip)
        is_wat = np.asarray(dataset.is_water_scene)
        drop_mask = np.asarray(dataset.drop_frame_mask)
        in_boat = np.asarray(dataset.in_boat)
        sw_drift = np.asarray(dataset.sidewalk_drift)
        sdiv = np.asarray(dataset.shadow_div)
        sp = np.asarray(dataset.split_id)
        zero_anc = np.asarray(dataset.ego_speed_zero_anchor)
        has_k6 = np.asarray(dataset.has_k6_neg)

        self.buckets: List[List[int]] = [[] for _ in range(6)]
        for ds_pos, gi in enumerate(v_idx.tolist()):
            if int(drop_mask[gi]) == 1 or int(sp[gi]) == 255:
                continue
            d = int(dom[gi])
            is_v40_special = (d == 4) or (zero_anc[gi] > 0) or (has_k6[gi] > 0)
            ui_or_w = (
                (gs13[gi, 0] > 0)
                or (gs13[gi, 1] > 0)
                or (gs13[gi, 2] > 0)
                or (gs13[gi, 5] > 0)
                or (in_boat[gi] > 0)
                or (is_wat[gi] == 1 and d != 1)
            )
            hard_flag = (
                (is_cp[gi] > 0)
                or (has_risk[gi] > 0 and risk[gi] > 0)
                or (sw_drift[gi] > 0)
                or (float(sdiv[gi]) > 0.25)
                or (float(pw[gi]) >= 2.5)
            )
            if is_v40_special:
                self.buckets[0].append(ds_pos)
            elif ui_or_w:
                self.buckets[5].append(ds_pos)
            elif hard_flag:
                self.buckets[3].append(ds_pos)
            elif (qte[gi] > 0) or (gs13[gi, 4] > 0):
                self.buckets[4].append(ds_pos)
            elif d == 1:
                self.buckets[2].append(ds_pos)
            else:
                self.buckets[1].append(ds_pos)

        self.bucket_arrays = [np.asarray(b, dtype=np.int64) for b in self.buckets]
        non_empty = [a for a in self.bucket_arrays if len(a) > 0]
        self.all_active = np.concatenate(non_empty) if non_empty else np.arange(len(v_idx), dtype=np.int64)
        self.num_batches = max(1, int(samples_per_epoch) // max(1, self.batch_size))

        ratios = [7.0 / 32.0, 9.0 / 32.0, 6.0 / 32.0, 5.0 / 32.0, 3.0 / 32.0, 2.0 / 32.0]
        raw = [r * self.batch_size for r in ratios]
        counts = [int(math.floor(x)) for x in raw]
        rem = self.batch_size - sum(counts)
        for idx in sorted(range(6), key=lambda i: -(raw[i] - counts[i]))[:rem]:
            counts[idx] += 1
        self.quotas = counts

    def set_epoch(self, epoch: int) -> None:
        self.epoch = max(1, int(epoch))

    def get_quotas(self) -> Dict[str, int]:
        return {self.BUCKET_NAMES[i]: int(self.quotas[i]) for i in range(6)}

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 10007 * self.epoch)
        pools = []
        ptrs = []
        for bi in range(6):
            arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
            pools.append(arr[rng.permutation(len(arr))])
            ptrs.append(0)
        for _ in range(self.num_batches):
            batch: List[int] = []
            for bi, q in enumerate(self.quotas):
                if q <= 0:
                    continue
                pool = pools[bi]
                p = ptrs[bi]
                need = q
                while need > 0:
                    avail = len(pool) - p
                    if avail == 0:
                        arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
                        pool = arr[rng.permutation(len(arr))]
                        pools[bi] = pool
                        p = 0
                        avail = len(pool)
                    take = min(need, avail)
                    batch.extend(pool[p : p + take].tolist())
                    p += take
                    need -= take
                ptrs[bi] = p
            rng.shuffle(batch)
            yield batch


class V40WorldModelDataset(Dataset):
    """
    V4.0 Dataset extending V3.3 (`depth_cue`, `ego_speed_gt`, DIS backward flow `1f/5f/10f`) with:
      - `a_chunk_gt [4, 6]` + `a_chunk_pw [4]` (respecting `policy_weight == 0.0` on every open-loop weave step!)
      - `ego_speed_zero_anchor` (`1` on verified dead-stop curb anchors)
      - `k6_neg_act16 [16]` + `has_k6_neg` (for K6 Action-DPO preference loss)
      - `skill_id_12` (`0..11`, or `-1` if unlabeled) + `stage_done_gt` (using `stage_done_verified` when present!)
    """

    def __init__(
        self,
        cache_dir: str,
        z_path: str,
        depth_cue_path: str,
        flow_gt_path: str,
        flow_valid_path: str,
        bundle_dir: str = "",
        split: int = 0,
        meta_npz: str = "",
    ):
        meta_path = _find_meta_npz(cache_dir, meta_npz)
        meta = dict(np.load(meta_path, allow_pickle=True))
        total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
        self.meta_path = meta_path
        self.total_n = total_n
        self.split = split

        self.frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        self.z = np.memmap(z_path, dtype=np.float16, mode="r", shape=(total_n, WM_CH, WM_H, WM_W))
        self.dep = np.memmap(os.path.join(cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.boxes = np.memmap(os.path.join(cache_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(total_n, 6, 6))
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)
        self.has_road = np.fromfile(os.path.join(cache_dir, "teacher_has_road.u8"), dtype=np.uint8)

        self.flow_gt = np.memmap(flow_gt_path, dtype=np.float16, mode="r", shape=(total_n, len(HORIZONS), 2, WM_H, WM_W))
        self.flow_valid = np.memmap(flow_valid_path, dtype=np.uint8, mode="r", shape=(total_n, len(HORIZONS)))

        dc = np.load(depth_cue_path)
        assert int(dc["total_n"]) == total_n
        self.student_u3 = dc["student_u3"].astype(np.float32)
        self.ego_speed_gt = dc["ego_speed_gt"].astype(np.float32)
        self.has_speed_gt = dc["has_speed_gt"].astype(np.uint8)

        self.ep_id = meta["ep_id"]
        self.split_id = meta["split_id"]
        self.domain = meta["domain_id"]
        self.act16 = meta["act16"].astype(np.float32)
        self.nav = meta["nav_hint"].astype(np.float32)
        self.has_gps = meta["has_gps"]
        self.risk05 = meta["risk_05s"]
        self.risk_soft = meta["risk_score_clean"].astype(np.float32) if "risk_score_clean" in meta else meta["risk_05s"].astype(np.float32)
        self.stuck = meta["stuck_flag"]
        self.ts = meta["ts_sec"].astype(np.float32)
        self.state13 = meta["game_state13"]
        self.qte = meta["qte_cls"]
        self.has_action = meta["has_action"]
        self.has_buttons = meta["has_buttons"]
        self.has_risk_lbl = meta["has_risk_lbl"]
        self.has_stuck_lbl = meta["has_stuck_lbl"]
        self.cam_pose = meta["cam_pose"].astype(np.float32)
        self.policy_weight = meta["policy_weight"].astype(np.float32)
        self.tri_suppress = meta["tri_suppress"]
        self.is_cam_pose_clip = meta["is_cam_pose_clip"]
        self.is_water_scene = meta["is_water_scene"]
        self.drop_frame_mask = meta["drop_frame_mask"] if "drop_frame_mask" in meta else np.zeros(total_n, dtype=np.uint8)
        self.in_boat = meta["in_boat"] if "in_boat" in meta else np.zeros(total_n, dtype=np.uint8)
        self.sidewalk_drift = meta["sidewalk_drift"] if "sidewalk_drift" in meta else np.zeros(total_n, dtype=np.uint8)
        self.shadow_div = meta["shadow_div"].astype(np.float32) if "shadow_div" in meta else np.zeros(total_n, dtype=np.float32)

        # V4.0 arrays (gracefully default to zeros/-1 when loading legacy V3.1/V3.3 base `v3_meta.npz` directly!)
        self.ego_speed_zero_anchor = meta["ego_speed_zero_anchor"].astype(np.uint8) if "ego_speed_zero_anchor" in meta else np.zeros(total_n, dtype=np.uint8)
        self.k6_neg_act16 = meta["k6_neg_act16"].astype(np.float32) if "k6_neg_act16" in meta else np.zeros((total_n, ACT_DIM), dtype=np.float32)
        self.has_k6_neg = meta["has_k6_neg"].astype(np.uint8) if "has_k6_neg" in meta else np.zeros(total_n, dtype=np.uint8)
        self.skill_id_12 = meta["skill_id_12"].astype(np.int8) if "skill_id_12" in meta else np.full((total_n,), -1, dtype=np.int8)
        self.stage_done_verified = meta["stage_done_verified"].astype(np.float32) if "stage_done_verified" in meta else None
        self.has_stage_done_lbl = meta["has_stage_done_lbl"].astype(np.uint8) if "has_stage_done_lbl" in meta else None

        self.yaw_cum, self.cam_spin_rate, self.ep_start = precompute_episode_kinematics(
            self.ep_id, self.split_id, self.ts, self.act16
        )
        self.intent_keys, self.intent_embs, self.key_to_i = load_intent_bank(bundle_dir, cache_dir, split=split)

        cand = np.where((self.split_id == split) & (self.has_action == 1) & (self.drop_frame_mask == 0))[0]
        self.valid_idx = [
            int(i)
            for i in cand
            if i >= 15
            and i + 6 < total_n
            and self.ep_id[i - 15] == self.ep_id[i]
            and self.ep_id[i + 6] == self.ep_id[i]
            and self.split_id[i - 15] == split
            and self.split_id[i + 6] == split
        ]
        if not self.valid_idx:
            self.valid_idx = [
                int(i)
                for i in cand
                if i >= 7
                and i + 3 < total_n
                and self.ep_id[i - 7] == self.ep_id[i]
                and self.ep_id[i + 3] == self.ep_id[i]
                and self.split_id[i - 7] == split
                and self.split_id[i + 3] == split
            ]

    def compute_btn_pos_weight(self) -> torch.Tensor:
        idx = np.asarray(self.valid_idx, dtype=np.int64)
        if len(idx) == 0:
            return torch.ones((NUM_BUTTONS,), dtype=torch.float32)
        m = (self.has_buttons[idx] == 1) & (self.policy_weight[idx] > 0.05)
        if not np.any(m):
            return torch.ones((NUM_BUTTONS,), dtype=torch.float32)
        b = (self.act16[idx[m], 6:16] > 0.5).astype(np.float64)
        pos = np.maximum(b.sum(axis=0), 1.0)
        neg = np.maximum(len(b) - pos, 1.0)
        return torch.from_numpy(np.clip(np.sqrt(neg / pos), 1.0, 4.0).astype(np.float32))

    def _exogenous_intent(self, i: int, query_cls: int, rng: np.random.Generator) -> np.ndarray:
        if self.split == 0 and rng.random() < 0.50:
            return np.zeros((INTENT_DIM,), dtype=np.float32)
        if query_cls == 0 and self.state13[i, 3] == 0:
            k = "approach_car"
        elif self.state13[i, 3] == 0:
            k = "walk_explore" if query_cls != 2 else "scan_surroundings"
        elif self.nav[i] < -0.25:
            k = "turn_left"
        elif self.nav[i] > 0.25:
            k = "turn_right"
        else:
            k = "drive_straight"
        return self.intent_embs[self.key_to_i.get(k, 0)].copy()

    def _has_close_vehicle_box(self, i: int) -> bool:
        b = np.asarray(self.boxes[i], dtype=np.float32)
        for r in range(b.shape[0]):
            if b[r, 5] >= 0.35 and int(round(b[r, 4])) == 0 and (b[r, 2] * b[r, 3]) > 0.08:
                return True
        return False

    def _heuristic_skill_id_12(self, i: int) -> int:
        """Fallback skill routing label for base 125K frames where `skill_id_12 == -1`."""
        sk = int(self.skill_id_12[i])
        if 0 <= sk < NUM_SKILLS_12:
            return sk
        if float(self.policy_weight[i]) <= 0.05:
            return -1
        if self.state13[i, 1] == 1:
            return 7  # set_paynspray_waypoint
        if self.state13[i, 0] == 1:
            return 9  # sell_car_menu
        if self.qte[i] == 1:
            return 2  # steal_car / door_prompt
        if self.qte[i] == 2:
            return 3  # qte_lockpick
        if self.qte[i] == 3:
            return 4  # qte_mash_square
        if self.state13[i, 3] == 1:
            return 0  # opt_a_driving_shield
        if self.state13[i, 4] == 1:
            return 1  # lock_and_approach_target
        return -1

    def __len__(self) -> int:
        return len(self.valid_idx)

    def __getitem__(self, k: int) -> Dict[str, torch.Tensor]:
        i = self.valid_idx[k]
        rng = np.random.default_rng() if self.split == 0 else np.random.default_rng(1000003 + i)
        ep_s = int(self.ep_start[i])
        max_back = min(15, i - ep_s)

        if self.split == 0:
            u = rng.random()
            if u < 0.35:
                src_idxs = list(range(max(ep_s, i - 7), i + 1))
            elif u < 0.60 and max_back >= 14:
                src_idxs = list(range(i - 14, i + 1, 2))
            else:
                n_keep = int(rng.integers(2, min(9, max_back + 2)))
                if max_back >= n_keep - 1 and n_keep > 1:
                    offsets = sorted(rng.choice(np.arange(1, max_back + 1), size=n_keep - 1, replace=False).tolist())
                    src_idxs = [i - o for o in reversed(offsets)] + [i]
                else:
                    src_idxs = list(range(max(ep_s, i - 7), i + 1))
        else:
            src_idxs = list(range(max(ep_s, i - 7), i + 1))

        pad_n = 8 - len(src_idxs)
        full_idxs = [src_idxs[0]] * pad_n + src_idxs
        vm = np.array([0.0] * pad_n + [1.0] * len(src_idxs), dtype=np.float32)
        z_seq = np.stack([self.z[j] for j in full_idxs]).astype(np.float32)

        mem_info = build_ego_memory_slots(
            i=i,
            ep_start_i=ep_s,
            ts_sec=self.ts,
            yaw_cum=self.yaw_cum,
            boxes_mm=self.boxes,
            depth_mm=self.dep,
            z_mm=self.z,
            cam_pose=self.cam_pose,
            is_train=(self.split == 0),
            rng=rng,
        )

        if self.split == 0 and mem_info["mask_znow_box"] is not None:
            cx, cy, bw, bh = mem_info["mask_znow_box"]
            x0 = max(0, int((cx - 0.6 * bw) * WM_W))
            x1 = min(WM_W, max(x0 + 2, int((cx + 0.6 * bw) * WM_W)))
            y0 = max(0, int((cy - 0.6 * bh) * WM_H))
            y1 = min(WM_H, max(y0 + 2, int((cy + 0.6 * bh) * WM_H)))
            z_seq[-1, :, y0:y1, x0:x1] = 0.0

        if self.split == 0:
            if rng.random() < 0.60:
                z_seq = z_seq + rng.normal(0.0, 0.05, size=z_seq.shape).astype(np.float32)
            if rng.random() < 0.35:
                scale = rng.uniform(0.95, 1.05, size=(1, WM_CH, 1, 1)).astype(np.float32)
                z_seq = z_seq * scale
            z_seq = np.clip(z_seq, -4.0, 4.0)

        a_hist = (
            np.stack([
                self.act16[j - 1]
                if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j] and self.split_id[j - 1] == self.split_id[j])
                else np.zeros(ACT_DIM, dtype=np.float32)
                for j in full_idxs
            ]).astype(np.float32)
            * vm[:, None]
        )

        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)
        if dt_seq[0] <= 1e-4 and pad_n < 7:
            dt_seq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in full_idxs], dtype=np.float32)

        j_prev = full_idxs[-2]
        has_prev_d = bool(vm[-2] > 0.5 and j_prev < i and self.ep_id[j_prev] == self.ep_id[i])
        dt_last_d = float(dt_seq[-2]) if dt_seq[-2] > 1e-4 else 0.04
        depth_cue_clean = assemble_depth_cue_6d(
            self.student_u3[i], self.student_u3[j_prev], dt_last_d, has_prev=has_prev_d
        )
        depth_cue_in = depth_cue_clean.copy()
        if self.split == 0:
            depth_cue_in[:3] = np.clip(depth_cue_in[:3] + rng.normal(0.0, 0.012, size=3), 0.0, 1.0)
            depth_cue_in[3:] = np.clip(depth_cue_in[3:] + rng.normal(0.0, 0.020, size=3), -1.0, 1.0)

        zero_anc = float(self.ego_speed_zero_anchor[i])
        is_3d = self.state13[i, 0] == 0 and self.state13[i, 1] == 0 and self.state13[i, 2] == 0
        has_speed_lbl = 1.0 if (zero_anc > 0.5 or (is_3d and self.has_speed_gt[i] == 1 and has_prev_d)) else 0.0
        ego_speed_gt = 0.0 if zero_anc > 0.5 else float(self.ego_speed_gt[i])
        closing_rate_c_gt = 0.0 if zero_anc > 0.5 else float(depth_cue_clean[4])

        if self.split == 0:
            u_a = rng.random()
            if u_a < 0.25:
                a_hist[:-1] = 0.0
            elif u_a < 0.45:
                a_hist = np.clip(a_hist + rng.normal(0.0, 0.05, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

        ivec = self._exogenous_intent(i, mem_info["query_cls"], rng)
        nav_raw = float(self.nav[i])
        gps_dx = 0.0 if (self.split == 0 and rng.random() < 0.65) else nav_raw
        cp_pitch = float(self.cam_pose[i, 0])
        if self.split == 0:
            cp_pitch = float(np.clip(cp_pitch + rng.normal(0.0, 0.03), -1.0, 1.0))
        spin_rate = float(self.cam_spin_rate[i])
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav_hint4 = np.array([gps_dx, cp_pitch, spin_rate, loop_alert], dtype=np.float32)

        a_target = self.act16[i].copy()
        a_next = self.act16[i + 1].copy()

        # V4.0 H=4 Continuous Action Chunk targets (`[4, 6]`) + per-step policy weight (`[4]`)
        # Strictly zeros out policy supervision on any future step `i+h` that enters open-loop weave or episode boundary!
        a_chunk_gt = np.zeros((ACTION_CHUNK_H, ACTION_CONT_DIM), dtype=np.float32)
        a_chunk_pw = np.zeros((ACTION_CHUNK_H,), dtype=np.float32)
        for h in range(ACTION_CHUNK_H):
            jh = i + h
            if (
                jh < self.total_n
                and self.ep_id[jh] == self.ep_id[i]
                and self.split_id[jh] == self.split_id[i]
                and self.drop_frame_mask[jh] == 0
            ):
                a_chunk_gt[h] = self.act16[jh, :ACTION_CONT_DIM]
                a_chunk_pw[h] = float(self.policy_weight[jh])

        z_next = self.z[i + 1].astype(np.float32)
        z_next2 = self.z[i + 2].astype(np.float32)
        dt_next = float(np.clip(self.ts[i + 1] - self.ts[i], 0.02, 0.35)) if self.ts[i + 1] > self.ts[i] else 0.04
        dt_next2 = float(np.clip(self.ts[i + 2] - self.ts[i + 1], 0.02, 0.35)) if self.ts[i + 2] > self.ts[i + 1] else 0.04

        img_now_144 = cv2.resize(np.array(self.frames[i]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next_144 = cv2.resize(np.array(self.frames[i + 1]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next2_144 = cv2.resize(np.array(self.frames[i + 2]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        fl1 = np.array(self.flow_gt[i, 0], dtype=np.float32)
        fl5 = np.array(self.flow_gt[i, 1], dtype=np.float32)
        fl10 = np.array(self.flow_gt[i, 2], dtype=np.float32)
        vf1 = float(self.flow_valid[i, 0])
        vf5 = float(self.flow_valid[i, 1])
        vf10 = float(self.flow_valid[i, 2])

        def _horizon_aux(k_step: int, is_v: float, need_img: bool):
            j = i + k_step
            if is_v > 0.5 and j < self.total_n:
                dt_k = float(self.ts[j] - self.ts[i])
                if dt_k <= 1e-4 or dt_k > 1.5:
                    dt_k = 0.04 * k_step
                dt_k = float(np.clip(dt_k, 0.04, 1.20))
                a_k = self.act16[i:j].mean(axis=0).astype(np.float32)
                z_k = self.z[j].astype(np.float32)
                img_k = (
                    cv2.resize(np.array(self.frames[j]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    if need_img
                    else None
                )
                return z_k, a_k, dt_k, img_k
            return z_next.copy(), a_target.copy(), float(0.04 * k_step), (img_next_144.copy() if need_img else None)

        z_next5, a_exec5, dt_next5, img_next5_144 = _horizon_aux(5, vf5, need_img=True)
        z_next10, a_exec10, dt_next10, _ = _horizon_aux(10, vf10, need_img=False)

        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        for ti in range(5):
            fi = min(self.total_n - 1, i + 1 + ti)
            traj_gt[ti, 0] = float(np.clip(self.road_cx[fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        is_on_foot = self.state13[i, 4] == 1
        anti_climb = 1.0 if (is_on_foot and self.qte[i] == 0 and self._has_close_vehicle_box(i)) else 0.0

        if self.stage_done_verified is not None and self.has_stage_done_lbl is not None and self.has_stage_done_lbl[i] == 1:
            stage_done_gt = float(self.stage_done_verified[i])
        else:
            prev4 = max(ep_s, i - 4)
            prev8 = max(ep_s, i - 8)
            entered_veh = self.state13[i, 3] == 1 and self.state13[prev8, 3] == 0
            cam_fixed = self.is_cam_pose_clip[i] == 1 and abs(float(self.cam_pose[i, 0])) < 0.25 and abs(float(self.cam_pose[prev4, 0])) > 0.45
            stage_done_gt = 1.0 if (entered_veh or cam_fixed) else 0.0

        skill_id = self._heuristic_skill_id_12(i)

        return {
            "z_seq": torch.from_numpy(z_seq),
            "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq),
            "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_hint": torch.from_numpy(nav_hint4),
            "nav_raw": torch.tensor([nav_raw], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "dt_next2": torch.tensor([dt_next2], dtype=torch.float32),
            "depth_cue": torch.from_numpy(depth_cue_in),
            "ego_speed_gt": torch.tensor([ego_speed_gt, closing_rate_c_gt], dtype=torch.float32),
            "has_speed_lbl": torch.tensor([has_speed_lbl], dtype=torch.float32),
            "ego_zero_anchor": torch.tensor([zero_anc], dtype=torch.float32),
            "obj_mem_slots": torch.from_numpy(mem_info["obj_mem_slots"]),
            "obj_mem_mask": torch.from_numpy(mem_info["obj_mem_mask"]),
            "mem_bearing_gt": torch.from_numpy(mem_info["mem_bearing_gt"]),
            "mem_hit_gt": torch.tensor([mem_info["mem_hit_gt"]], dtype=torch.float32),
            "mem_is_oof": torch.tensor([mem_info["mem_is_oof"]], dtype=torch.float32),
            "a_target": torch.from_numpy(a_target),
            "a_next": torch.from_numpy(a_next),
            "a_chunk_gt": torch.from_numpy(a_chunk_gt),
            "a_chunk_pw": torch.from_numpy(a_chunk_pw),
            "k6_neg_act16": torch.from_numpy(self.k6_neg_act16[i].copy()),
            "has_k6_neg": torch.tensor(float(self.has_k6_neg[i]), dtype=torch.float32),
            "skill_id_12": torch.tensor(int(skill_id), dtype=torch.long),
            "z_next": torch.from_numpy(z_next),
            "z_next2": torch.from_numpy(z_next2),
            "z_next5": torch.from_numpy(z_next5),
            "z_next10": torch.from_numpy(z_next10),
            "a_exec5": torch.from_numpy(a_exec5),
            "a_exec10": torch.from_numpy(a_exec10),
            "dt_next5": torch.tensor([dt_next5], dtype=torch.float32),
            "dt_next10": torch.tensor([dt_next10], dtype=torch.float32),
            "flow_gt_1f": torch.from_numpy(fl1),
            "flow_gt_5f": torch.from_numpy(fl5),
            "flow_gt_10f": torch.from_numpy(fl10),
            "valid_f1": torch.tensor([vf1], dtype=torch.float32),
            "valid_f5": torch.tensor([vf5], dtype=torch.float32),
            "valid_f10": torch.tensor([vf10], dtype=torch.float32),
            "img_now_144": torch.from_numpy(img_now_144).permute(2, 0, 1),
            "img_next_144": torch.from_numpy(img_next_144).permute(2, 0, 1),
            "img_next2_144": torch.from_numpy(img_next2_144).permute(2, 0, 1),
            "img_next5_144": torch.from_numpy(img_next5_144).permute(2, 0, 1),
            "risk": torch.tensor([float(self.risk05[i])], dtype=torch.float32),
            "risk_soft": torch.tensor([float(self.risk_soft[i])], dtype=torch.float32),
            "stuck": torch.tensor([float(self.stuck[i])], dtype=torch.float32),
            "has_risk_lbl": torch.tensor([float(self.has_risk_lbl[i])], dtype=torch.float32),
            "has_stuck_lbl": torch.tensor([float(self.has_stuck_lbl[i])], dtype=torch.float32),
            "road_cx": torch.tensor([float(self.road_cx[i])], dtype=torch.float32),
            "has_road": torch.tensor([float(self.has_road[i])], dtype=torch.float32),
            "in_veh": torch.tensor([float(self.state13[i, 3])], dtype=torch.float32),
            "has_buttons": torch.tensor(float(self.has_buttons[i]), dtype=torch.float32),
            "policy_weight": torch.tensor(float(self.policy_weight[i]), dtype=torch.float32),
            "tri_suppress": torch.tensor(float(self.tri_suppress[i]), dtype=torch.float32),
            "anti_climb": torch.tensor(float(anti_climb), dtype=torch.float32),
            "is_cam_pose_clip": torch.tensor(float(self.is_cam_pose_clip[i]), dtype=torch.float32),
            "stage_done_gt": torch.tensor([stage_done_gt], dtype=torch.float32),
            "traj_gt": torch.from_numpy(traj_gt),
        }


def compute_k6_action_dpo_loss(
    act_cont_pred: torch.Tensor,
    act_btn_logits: torch.Tensor,
    a_pos_16: torch.Tensor,
    a_neg_16: torch.Tensor,
    dpo_mask: torch.Tensor,
    beta_dpo: float = 2.5,
    alpha_cont: float = 3.0,
    margin: float = 0.25,
) -> Tuple[torch.Tensor, float]:
    """
    K6 Action-DPO Preference Margin Loss:
      `L_DPO = -log sigma(beta * (log pi(a^+ | s) - log pi(a^- | s) - margin))`
    Combines continuous 6-axis Laplace log-likelihood (`-alpha_cont * ||a_hat - a||_1`)
    with 10-button Bernoulli log-likelihood (`-BCE_with_logits(btn_logits, a_btn)`),
    pushing policy probability sharply away from K6-violating raw neural proposals `a^-`!
    """
    if float(dpo_mask.sum().item()) < 0.5:
        return torch.tensor(0.0, device=act_cont_pred.device), 1.0

    logp_cont_pos = -alpha_cont * (act_cont_pred - a_pos_16[:, :6]).abs().sum(dim=-1)
    logp_cont_neg = -alpha_cont * (act_cont_pred - a_neg_16[:, :6]).abs().sum(dim=-1)

    logp_btn_pos = -F.binary_cross_entropy_with_logits(act_btn_logits, a_pos_16[:, 6:16], reduction="none").sum(dim=-1)
    logp_btn_neg = -F.binary_cross_entropy_with_logits(act_btn_logits, a_neg_16[:, 6:16], reduction="none").sum(dim=-1)

    delta_logp = (logp_cont_pos + logp_btn_pos) - (logp_cont_neg + logp_btn_neg)
    per_sample = F.softplus(-beta_dpo * (delta_logp - margin))
    loss_dpo = (per_sample * dpo_mask).sum() / dpo_mask.sum().clamp_min(1.0)
    win_rate = float(((delta_logp > 0.0).float() * dpo_mask).sum().item() / max(1.0, float(dpo_mask.sum().item())))
    return loss_dpo, win_rate


def compute_v40_wm_loss(
    model: WorldModelV40_CausalFlow_ActionChunk,
    shared_decoder: nn.Module,
    batch: Dict[str, torch.Tensor],
    btn_pw: torch.Tensor,
    grid_144: torch.Tensor,
    amp_dtype: torch.dtype,
    device_type: str,
    phase: str = "B",
    tier2_risk_w: float = 4.0,
    run_rollout_and_cf: bool = True,
    return_preds: bool = False,
):
    B = batch["z_seq"].shape[0]
    dev = batch["z_seq"].device
    rope_cos, rope_sin = compute_continuous_rope(batch["dt_seq"], head_dim=64)

    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        out = model(
            batch["z_seq"],
            batch["a_hist"],
            batch["dt_seq"],
            rope_cos,
            rope_sin,
            batch["vm"],
            batch["ivec"],
            batch["nav_hint"],
            batch["dt_next"],
            batch["obj_mem_slots"],
            batch["obj_mem_mask"],
            depth_cue=batch["depth_cue"],
            a_exec=batch["a_target"],
            return_aux=True,
        )
        pred_rgb_1 = shared_decoder(out["z_next_pred"])

        z_now = batch["z_seq"][:, -1]
        ego_sp = out["ego_speed"]
        flow_5f, z_pred_5, flow_iner_5f, df_act_5f = model.predict_future_flow_and_z_decomposed(
            out["h_now"], z_now, out["z_vel"], batch["a_exec5"], batch["dt_next5"], ego_speed=ego_sp
        )
        flow_10f, z_pred_10, _, _ = model.predict_future_flow_and_z_decomposed(
            out["h_now"], z_now, out["z_vel"], batch["a_exec10"], batch["dt_next10"], ego_speed=ego_sp
        )

        # V4.0 Horizontal-Flip Symmetric Counterfactual Loss (`L_cf_sym`) + 2x Mirror Residual Flow
        z_now_det = z_now.detach()
        z_now_flip = torch.flip(z_now_det, dims=[-1])
        ego_sp_det = ego_sp.detach()
        dt5_use = batch["dt_next5"]

        if model.training:
            lx_mag = torch.empty((B,), device=dev, dtype=z_now.dtype).uniform_(0.55, 1.00)
        else:
            lx_mag = torch.full((B,), 0.85, device=dev, dtype=z_now.dtype)
        a_probe_pos = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
        a_probe_pos[:, 0] = lx_mag
        a_probe_pos[:, 4] = batch["a_exec5"][:, 4].clamp(0.35, 0.85)
        a_probe_neg = flip_action_horizontal(a_probe_pos)  # LX = -lx_mag, same R2

        df_sym_pos = model.delta_flow_action(z_now_det, a_probe_pos, ego_sp_det, dt5_use)
        df_sym_neg_flip = model.delta_flow_action(z_now_flip, a_probe_neg, ego_sp_det, dt5_use)

        # 2x Empirical Mirror Action-Residual Flow on flipped scene `flip_x(z_now)`
        df_mirror_pred = model.delta_flow_action(
            z_now_flip, flip_action_horizontal(batch["a_exec5"]), ego_sp_det, dt5_use
        )

        if run_rollout_and_cf:
            z_seq_2 = torch.cat([batch["z_seq"][:, 1:], out["z_next_pred"].unsqueeze(1)], dim=1)
            a_hist_2 = torch.cat([batch["a_hist"][:, 1:], batch["a_target"].unsqueeze(1)], dim=1)
            dt_seq_2 = torch.cat(
                [(batch["dt_seq"][:, 1:] + batch["dt_next"]).clamp(max=2.0), torch.zeros_like(batch["dt_next"])],
                dim=1,
            )
            vm_2 = torch.cat([batch["vm"][:, 1:], torch.ones_like(batch["dt_next"])], dim=1)
            rc2, rs2 = compute_continuous_rope(dt_seq_2, head_dim=64)
            out2 = model(
                z_seq_2,
                a_hist_2,
                dt_seq_2,
                rc2,
                rs2,
                vm_2,
                batch["ivec"],
                batch["nav_hint"],
                batch["dt_next2"],
                batch["obj_mem_slots"],
                batch["obj_mem_mask"],
                depth_cue=batch["depth_cue"],
                a_exec=batch["a_next"],
            )
            b_half = max(1, B // 2)
            pred_rgb_2 = shared_decoder(out2["z_next_pred"][:b_half])

            a_cf5 = make_counterfactual_action(batch["a_exec5"])
            flow_5f_cf, z_pred_5_cf, _, _ = model.predict_future_flow_and_z_decomposed(
                out["h_now"], z_now, out["z_vel"], a_cf5, batch["dt_next5"], ego_speed=ego_sp
            )
        else:
            out2, pred_rgb_2, flow_5f_cf, z_pred_5_cf = None, None, None, None

    # =========================================================================
    # ALL LOSSES COMPUTED IN FP32 OUTSIDE AUTOCAST!
    # =========================================================================
    a_gt = batch["a_target"].float()
    pw = batch["policy_weight"].float().clamp(0.0, 5.0)
    pw_sum = pw.sum().clamp_min(1.0)
    rm_lbl = batch["has_risk_lbl"].float()
    sm_lbl = batch["has_stuck_lbl"].float()

    # 1. H=4 Continuous Action Chunking Loss (`act_chunk [B, 4, 6]`, respecting `a_chunk_pw == 0` on open-loop weave!)
    act_chunk_p = out["act_chunk"].float()
    act_chunk_g = batch["a_chunk_gt"].float()
    act_chunk_w = batch["a_chunk_pw"].float().clamp(0.0, 5.0)
    step_decays = (1.0, 0.75, 0.55, 0.40)
    l_act_steps = []
    for h_idx in range(ACTION_CHUNK_H):
        p_h = act_chunk_p[:, h_idx, :]
        g_h = act_chunk_g[:, h_idx, :]
        w_h = act_chunk_w[:, h_idx]
        l_sl = polar_stick_loss_per_sample(p_h[:, 0:2], g_h[:, 0:2])
        l_sr = polar_stick_loss_per_sample(p_h[:, 2:4], g_h[:, 2:4])
        l_tr = F.smooth_l1_loss(p_h[:, 4:6], g_h[:, 4:6], reduction="none").mean(dim=-1)
        cp_ry = batch["is_cam_pose_clip"].float() * (w_h > 0.1).float()
        l_ry = F.smooth_l1_loss(p_h[:, 3], g_h[:, 3], beta=0.08, reduction="none") * cp_ry
        step_loss = ((0.45 * l_sl + 0.25 * l_sr + 0.30 * l_tr + 0.60 * l_ry) * w_h).sum() / w_h.sum().clamp_min(1.0)
        l_act_steps.append(step_decays[h_idx] * step_loss)
    l_act_chunk = sum(l_act_steps) / sum(step_decays)

    act_c = out["act_cont"].float()
    act_lv = out["act_logvar"].float()
    sq_err = (act_c.detach() - a_gt[:, :6]).pow(2)
    l_conf = (0.5 * (torch.exp(-act_lv) * sq_err + act_lv).mean(dim=-1) * pw).sum() / pw_sum

    bm = batch["has_buttons"].float() * pw
    bce_btn = focal_bce_smooth(out["act_btn_logits"].float(), a_gt[:, 6:16], pos_weight=btn_pw, gamma=1.5, eps=0.04)
    l_btn = (bce_btn.mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)

    tri_sup = batch["tri_suppress"].float()
    l_tri_sup = (
        (
            F.binary_cross_entropy_with_logits(
                out["act_btn_logits"].float()[:, BTN_IDX_TRIANGLE], torch.zeros_like(tri_sup), reduction="none"
            )
            * tri_sup
        ).sum()
        / tri_sup.sum().clamp_min(1.0)
        if float(tri_sup.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )
    anti_cl = batch["anti_climb"].float()
    l_anti_climb = (
        (
            F.binary_cross_entropy_with_logits(
                out["act_btn_logits"].float()[:, BTN_IDX_SQUARE], torch.zeros_like(anti_cl), reduction="none"
            )
            * anti_cl
        ).sum()
        / anti_cl.sum().clamp_min(1.0)
        if float(anti_cl.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )

    # 1b. K6 Action-DPO Preference Margin Loss
    dpo_m = batch["has_k6_neg"].float() * (pw > 0.05).float()
    l_k6_dpo, dpo_win = compute_k6_action_dpo_loss(
        act_c, out["act_btn_logits"].float(), a_gt, batch["k6_neg_act16"].float(), dpo_m
    )

    # 2. Pure-Physics 11D Risk + Speedometer + Stationary Zero-Speed Anchor L1 Loss
    risk_soft = batch["risk_soft"].float().clamp(0.0, 1.0)
    risk_bce = F.binary_cross_entropy_with_logits(out["risk_05s_logit"].float(), risk_soft, reduction="none")
    t2_extra = max(0.0, float(tier2_risk_w) - 2.5)
    risk_w = 1.0 + 1.5 * (risk_soft > 0.35).float() + t2_extra * (risk_soft > 0.80).float()
    l_risk = (risk_bce * risk_w * rm_lbl).sum() / rm_lbl.sum().clamp_min(1.0)

    sp_m = batch["has_speed_lbl"].float()
    sp_p = out["ego_speed"].float()
    sp_g = batch["ego_speed_gt"].float()
    l_ego_speed = (
        (
            F.smooth_l1_loss(sp_p[:, 0:1], sp_g[:, 0:1], beta=0.04, reduction="none")
            + 0.7 * F.smooth_l1_loss(sp_p[:, 1:2], sp_g[:, 1:2], beta=0.06, reduction="none")
        )
        * sp_m
    ).sum() / sp_m.sum().clamp_min(1.0)

    zero_anc_m = batch["ego_zero_anchor"].float()
    l_zero_spd = (
        ((sp_p[:, 0:1].abs() + 0.5 * sp_p[:, 1:2].abs()) * zero_anc_m).sum() / zero_anc_m.sum().clamp_min(1.0)
        if float(zero_anc_m.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )

    # 3. Stuck, Trajectory, Road Center, 32-Slot Memory, 12-SF Skill Router & Calibrated Stage-Done
    l_stuck_raw = focal_bce_smooth(
        out["stuck_logit"].float(),
        batch["stuck"].float(),
        pos_weight=torch.tensor([3.0], device=dev),
        gamma=1.5,
        eps=0.04,
    )
    l_stuck = (l_stuck_raw * sm_lbl).sum() / sm_lbl.sum().clamp_min(1.0)

    traj_m = (batch["in_veh"] * batch["has_road"]).float()
    l_traj = (
        F.smooth_l1_loss(out["traj5"].float(), batch["traj_gt"].float(), reduction="none").mean(dim=(1, 2))
        * traj_m.squeeze(-1)
    ).sum() / traj_m.sum().clamp_min(1.0)

    straight_mask = (
        batch["in_veh"].float()
        * batch["has_road"].float()
        * (batch["nav_raw"].abs() < 0.15).float()
        * (a_gt[:, 0:1].abs() < 0.25).float()
        * (1.0 - risk_soft * rm_lbl).clamp(0.0, 1.0)
        * (pw.unsqueeze(-1) > 0.1).float()
    )
    l_road = (((act_c[:, 0:1] - batch["road_cx"].float() * 0.65) ** 2) * straight_mask).sum() / straight_mask.sum().clamp_min(1.0)

    mem_hit_gt = batch["mem_hit_gt"].float()
    l_mem_hit = F.binary_cross_entropy_with_logits(out["mem_hit_logit"].float(), mem_hit_gt)
    cos_b = (out["mem_target_bearing"].float() * batch["mem_bearing_gt"].float()).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    oof_w = (1.0 + 0.5 * batch["mem_is_oof"].float()) * mem_hit_gt
    l_mem_ang = ((1.0 - cos_b) * oof_w).sum() / oof_w.sum().clamp_min(1.0)

    l_stage_done = F.binary_cross_entropy_with_logits(out["stage_done_logit"].float(), batch["stage_done_gt"].float())

    sk_ids = batch["skill_id_12"]
    sk_valid = sk_ids >= 0
    if bool(sk_valid.any().item()):
        l_skill = F.cross_entropy(out["skill_logits"].float()[sk_valid], sk_ids[sk_valid], label_smoothing=0.05)
    else:
        l_skill = torch.tensor(0.0, device=dev)

    # 4. Homogeneous Action-Causal Decomposed Optical Flow + Photometric Warp + Horizontal-Flip Symmetry (`L_cf_sym`)
    f1_p = out["flow_1f"].float()
    f5_p = flow_5f.float()
    f10_p = flow_10f.float()
    vf1 = batch["valid_f1"].float().squeeze(-1)
    vf5 = batch["valid_f5"].float().squeeze(-1)
    vf10 = batch["valid_f10"].float().squeeze(-1)

    l_flow_1 = (F.smooth_l1_loss(f1_p, batch["flow_gt_1f"].float(), beta=0.02, reduction="none").mean(dim=(1, 2, 3)) * vf1).sum() / vf1.sum().clamp_min(1.0)
    l_flow_5 = (F.smooth_l1_loss(f5_p, batch["flow_gt_5f"].float(), beta=0.04, reduction="none").mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0)
    l_flow_10 = (F.smooth_l1_loss(f10_p, batch["flow_gt_10f"].float(), beta=0.06, reduction="none").mean(dim=(1, 2, 3)) * vf10).sum() / vf10.sum().clamp_min(1.0)
    l_flow_tv = tv_smooth_loss(f1_p) + 0.7 * tv_smooth_loss(f5_p) + 0.5 * tv_smooth_loss(f10_p)

    # Horizontal-Flip Symmetric Counterfactual Loss (`L_cf_sym`):
    # `delta_flow_x(flip_x(z_now), -LX) == -flip_x(delta_flow_x(z_now, +LX))` & `delta_flow_y == +flip_x(delta_flow_y)`
    df_pos_f = df_sym_pos.float()
    df_neg_fl_f = df_sym_neg_flip.float()
    target_sym_u = -torch.flip(df_pos_f[:, 0], dims=[-1])
    target_sym_v = torch.flip(df_pos_f[:, 1], dims=[-1])
    l_cf_sym = F.smooth_l1_loss(df_neg_fl_f[:, 0], target_sym_u, beta=0.008) + 0.4 * F.smooth_l1_loss(
        df_neg_fl_f[:, 1], target_sym_v, beta=0.008
    )

    # 2x Empirical Mirror Action-Residual Flow Loss on `(flow_gt_5f - flow_inertia_5f.detach())`
    emp_act_res_5 = (batch["flow_gt_5f"].float() - flow_iner_5f.detach().float()).clamp(-1.2, 1.2)
    emp_mirror_5 = torch.stack(
        [-torch.flip(emp_act_res_5[:, 0], dims=[-1]), torch.flip(emp_act_res_5[:, 1], dims=[-1])],
        dim=1,
    )
    l_cf_mirror_gt = (
        F.smooth_l1_loss(df_mirror_pred.float(), emp_mirror_5, beta=0.03, reduction="none").mean(dim=(1, 2, 3)) * vf5
    ).sum() / vf5.sum().clamp_min(1.0)
    # Direct empirical action-residual supervision on unflipped `(z_now, a_exec5)` so `delta_flow_action` fits residual cleanly
    l_act_res_5 = (
        F.smooth_l1_loss(df_act_5f.float(), emp_act_res_5, beta=0.03, reduction="none").mean(dim=(1, 2, 3)) * vf5
    ).sum() / vf5.sum().clamp_min(1.0)

    now_144 = batch["img_now_144"].float()
    gt_144 = batch["img_next_144"].float()
    gt5_144 = batch["img_next5_144"].float()
    warp_rgb_1 = warp_with_norm_flow(now_144, f1_p, base_grid=grid_144)
    warp_rgb_5 = warp_with_norm_flow(now_144, f5_p, base_grid=grid_144)
    l_warp_1 = ((warp_rgb_1 - gt_144).abs().mean(dim=(1, 2, 3)) * vf1).sum() / vf1.sum().clamp_min(1.0) + 0.4 * ms_grad_loss(warp_rgb_1, gt_144, 2)
    l_warp_5 = ((warp_rgb_5 - gt5_144).abs().mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0) + 0.3 * ms_grad_loss(
        warp_rgb_5 * vf5.reshape(-1, 1, 1, 1), gt5_144 * vf5.reshape(-1, 1, 1, 1), 2
    )

    z_next_p = out["z_next_pred"].float()
    z_next_g = batch["z_next"].float()
    l_dyn_lat = F.smooth_l1_loss(z_next_p, z_next_g, beta=0.1)
    l_dyn_px = pixel_manifold_loss(pred_rgb_1.float(), gt_144, mse_w=25.0, l1_w=4.0, grad_w=2.0)
    l_lat_5 = (F.smooth_l1_loss(z_pred_5.float(), batch["z_next5"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0)
    l_lat_10 = (F.smooth_l1_loss(z_pred_10.float(), batch["z_next10"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * vf10).sum() / vf10.sum().clamp_min(1.0)

    if run_rollout_and_cf and out2 is not None and z_pred_5_cf is not None and flow_5f_cf is not None:
        l_roll2_lat = F.smooth_l1_loss(out2["z_next_pred"].float(), batch["z_next2"].float(), beta=0.1)
        b_half = pred_rgb_2.shape[0]
        l_roll2_px = pixel_manifold_loss(pred_rgb_2.float(), batch["img_next2_144"][:b_half].float(), mse_w=15.0, l1_w=2.5, grad_w=1.0)

        z5_g = batch["z_next5"].float()
        err5_gt = (z_pred_5.float() - z5_g).abs().mean(dim=(1, 2, 3))
        err5_cf = (z_pred_5_cf.float() - z5_g).abs().mean(dim=(1, 2, 3))
        l_cf_margin_5 = (F.relu(err5_gt + 0.035 - err5_cf) * vf5).sum() / vf5.sum().clamp_min(1.0)
        scene_moved_5 = (((z5_g - batch["z_seq"][:, -1].float()).abs().mean(dim=(1, 2, 3)) > 0.020).float()) * vf5
        cf5_flow_d_per = (f5_p - flow_5f_cf.float()).abs().mean(dim=(1, 2, 3))
        l_cf_sep_5 = (F.relu(0.025 - cf5_flow_d_per) * scene_moved_5).sum() / scene_moved_5.sum().clamp_min(1.0)
        cf5_win = float(((err5_gt < err5_cf).float() * vf5).sum().item() / max(1.0, float(vf5.sum().item())))
        cf5_flow_delta = float((cf5_flow_d_per * vf5).sum().item() / max(1.0, float(vf5.sum().item())))
    else:
        l_roll2_lat = torch.tensor(0.0, device=dev)
        l_roll2_px = torch.tensor(0.0, device=dev)
        l_cf_margin_5 = torch.tensor(0.0, device=dev)
        l_cf_sep_5 = torch.tensor(0.0, device=dev)
        cf5_win = 0.0
        cf5_flow_delta = 0.0

    # =========================================================================
    # Two-Phase Decoupled Total Objective
    # =========================================================================
    if phase.upper() == "A":
        # Phase A: Pure Physics, Causal Decomposed Flow, Zero-Speed Anchored Speedometer, and 11D PhysRisk!
        loss = (
            1.80 * l_risk
            + 0.85 * l_ego_speed
            + 2.80 * l_zero_spd
            + 24.0 * l_flow_1
            + 16.0 * l_flow_5
            + 10.0 * l_flow_10
            + 8.0 * l_act_res_5
            + 6.0 * l_cf_mirror_gt
            + 6.0 * l_cf_sym
            + 0.20 * l_flow_tv
            + 3.0 * l_warp_1
            + 2.5 * l_warp_5
            + 1.5 * l_dyn_lat
            + 1.0 * l_dyn_px
            + 0.35 * l_lat_5
            + 0.20 * l_lat_10
            + 0.7 * l_roll2_lat
            + 0.5 * l_roll2_px
            + 1.10 * l_cf_margin_5
            + 0.45 * l_cf_sep_5
        )
    else:
        # Phase B: `PhysRisk11 + ego_speed + flow_inertia` are STRICTLY FROZEN!
        # Full-precision Policy (`act_chunk`), `K6 Action-DPO`, `BtnAP`, `32-Slot Memory`,
        # `12-SF Skill Router`, `stage_done`, and `delta_flow_action` (`L_cf_sym` + mirror residual)!
        loss = (
            2.60 * l_act_chunk
            + 0.18 * l_conf
            + 1.25 * l_k6_dpo
            + 0.95 * l_btn
            + 4.0 * l_tri_sup
            + 3.0 * l_anti_climb
            + 0.45 * l_stuck
            + 0.70 * l_traj
            + 0.75 * l_road
            + 1.20 * l_mem_ang
            + 0.80 * l_mem_hit
            + 0.55 * l_skill
            + 0.45 * l_stage_done
            + 10.0 * l_flow_5
            + 8.0 * l_act_res_5
            + 6.0 * l_cf_mirror_gt
            + 6.0 * l_cf_sym
            + 1.5 * l_warp_5
            + 1.0 * l_dyn_lat
            + 1.00 * l_cf_margin_5
            + 0.40 * l_cf_sep_5
        )

    with torch.no_grad():
        pred_c = pred_rgb_1.float().clamp(0.0, 1.0)
        psnr_pred = float((-10.0 * torch.log10(((pred_c - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())
        psnr_copy = float((-10.0 * torch.log10(((now_144 - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())

    logs = {
        "loss": float(loss.item()),
        "act_chunk": float(l_act_chunk.item()),
        "k6_dpo": float(l_k6_dpo.item()),
        "dpo_win": dpo_win,
        "btn": float(l_btn.item()),
        "skill": float(l_skill.item()),
        "stage_done": float(l_stage_done.item()),
        "risk": float(l_risk.item()),
        "ego_speed": float(l_ego_speed.item()),
        "zero_spd": float(l_zero_spd.item()),
        "flow_1": float(l_flow_1.item()),
        "flow_5": float(l_flow_5.item()),
        "flow_10": float(l_flow_10.item()),
        "cf_sym": float(l_cf_sym.item()),
        "cf_mirror_gt": float(l_cf_mirror_gt.item()),
        "warp_1": float(l_warp_1.item()),
        "warp_5": float(l_warp_5.item()),
        "dyn_lat": float(l_dyn_lat.item()),
        "cf5_win": cf5_win,
        "cf5_flow_delta": cf5_flow_delta,
        "psnr_pred": psnr_pred,
        "psnr_copy": psnr_copy,
    }
    if return_preds:
        return loss, logs, out, pred_rgb_1, flow_5f, flow_10f, warp_rgb_1, warp_rgb_5
    return loss, logs


@torch.no_grad()
def evaluate_gate_a_counterfactual(
    model: WorldModelV40_CausalFlow_ActionChunk,
    z_now: torch.Tensor,
    z_vel: torch.Tensor,
    h_now: torch.Tensor,
    ego_speed: torch.Tensor,
) -> Dict[str, float]:
    """
    Evaluate Gate A Counterfactual Steering & Homogeneous Zero-at-Zero on frozen visual history:
      - Compares `+5f` (`dt = 0.20s`) flow under `LX = -1.0 (R2=0.65)` vs `LX = +1.0 (R2=0.65)`
        in `72x128` pixel units (directly comparable to V3.3's `0.236 px` baseline!).
      - Computes pure-steering (`LX = -1 vs +1, R2=0`) sign-flip pass rate on `delta_flow_action_x`.
      - Measures horizontal mirror anti-symmetry error in pixels & `delta_flow_action(a=0)` max abs!
    """
    B = z_now.shape[0]
    dev = z_now.device
    dt5 = torch.full((B, 1), 0.20, device=dev, dtype=z_now.dtype)
    sx, sy = FLOW_SRC_W * 0.5, FLOW_SRC_H * 0.5

    # 1. Driving steering divergence (`LX=-1` vs `LX=+1` at cruise `R2=0.65`)
    a_left = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_left[:, 0] = -1.0
    a_left[:, 4] = 0.65
    a_right = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_right[:, 0] = 1.0
    a_right[:, 4] = 0.65

    f_iner = model.flow_inertia(h_now, z_now, z_vel, dt5)
    df_l = model.delta_flow_action(z_now, a_left, ego_speed, dt5)
    df_r = model.delta_flow_action(z_now, a_right, ego_speed, dt5)
    f_l = (f_iner + df_l).clamp(-1.35, 1.35)
    f_r = (f_iner + df_r).clamp(-1.35, 1.35)

    du_px = (f_r[:, 0] - f_l[:, 0]).float() * sx
    dv_px = (f_r[:, 1] - f_l[:, 1]).float() * sy
    epe_div_px = torch.sqrt(du_px * du_px + dv_px * dv_px + 1e-12).mean(dim=(1, 2))
    dx_abs_px = du_px.mean(dim=(1, 2)).abs()

    # 2. Pure-steering sign-flip rate & mirror anti-symmetry error
    a_pure_l = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_pure_l[:, 0] = -1.0
    a_pure_r = torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype)
    a_pure_r[:, 0] = 1.0
    df_pl = model.delta_flow_action(z_now, a_pure_l, ego_speed, dt5).float()
    df_pr = model.delta_flow_action(z_now, a_pure_r, ego_speed, dt5).float()
    u_l_mean = df_pl[:, 0].mean(dim=(1, 2)) * sx
    u_r_mean = df_pr[:, 0].mean(dim=(1, 2)) * sx
    sign_flip = ((u_l_mean * u_r_mean) < -1e-7).float()

    df_pl_flip = model.delta_flow_action(torch.flip(z_now, dims=[-1]), a_pure_l, ego_speed, dt5).float()
    sym_err_px = (df_pl_flip[:, 0] - (-torch.flip(df_pr[:, 0], dims=[-1]))).abs().mean() * sx

    # 3. Homogeneous zero-at-zero check
    df_zero = model.delta_flow_action(z_now, torch.zeros((B, ACT_DIM), device=dev, dtype=z_now.dtype), ego_speed, dt5)

    return {
        "epe_div_px_5f": float(epe_div_px.mean().item()),
        "dx_abs_px_5f": float(dx_abs_px.mean().item()),
        "sign_flip_rate": float(sign_flip.mean().item()),
        "sym_err_px": float(sym_err_px.item()),
        "zero_at_zero_max": float(df_zero.abs().max().item()),
    }


def _snapshot_frozen_phase_a_params(model: WorldModelV40_CausalFlow_ActionChunk) -> Dict[str, torch.Tensor]:
    prefixes = model.phase_a_frozen_in_phase_b_prefixes()
    return {
        n: p.detach().float().cpu().clone()
        for n, p in model.named_parameters()
        if n.startswith(prefixes)
    }


def _max_frozen_param_drift(model: WorldModelV40_CausalFlow_ActionChunk, ref: Dict[str, torch.Tensor]) -> float:
    if not ref:
        return 0.0
    mx = 0.0
    for n, p in model.named_parameters():
        if n in ref:
            d = float((p.detach().float().cpu() - ref[n]).abs().max().item())
            if d > mx:
                mx = d
    return mx


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)

    # Resolve dataset cache directory (supports `--cache-dir`, `--extra-shard-dir`, or automatic merge of both!)
    base_dir = args.cache_dir
    if not base_dir:
        for cand in DEFAULT_BASE_CACHE_CANDIDATES:
            if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "frames_288x512_rgb.u8")):
                base_dir = cand
                break

    if base_dir and args.extra_shard_dir and os.path.abspath(base_dir) != os.path.abspath(args.extra_shard_dir):
        merged_cache_dir = os.path.join(args.out_dir, "_merged_v40_cache")
        active_cache_dir, active_meta_npz = merge_base_and_extra_shards(base_dir, args.extra_shard_dir, merged_cache_dir)
    elif args.extra_shard_dir:
        active_cache_dir = args.extra_shard_dir
        active_meta_npz = _find_meta_npz(active_cache_dir, args.meta_npz)
    elif base_dir:
        active_cache_dir = base_dir
        active_meta_npz = _find_meta_npz(active_cache_dir, args.meta_npz)
    else:
        raise ValueError("Provide --cache-dir <dir> and/or --extra-shard-dir <dir> (or run with --self-test).")

    vision_ckpt = args.vision_ckpt
    if not vision_ckpt:
        for vc in (
            os.path.join(args.out_dir, "vision_v31_best.pt"),
            os.path.join(active_cache_dir, "vision_v31_best.pt"),
            os.path.expanduser("~/v40_train_workspace/vision_v31_best.pt"),
            os.path.expanduser("~/v31_trained/vision_v31_best.pt"),
        ):
            if os.path.isfile(vc):
                vision_ckpt = vc
                break

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        device = torch.device("cuda")
    elif getattr(args, "use_mps", False) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    z_path, dc_path, shared_decoder = extract_v40_caches_and_decoder(
        cache_dir=active_cache_dir,
        vision_ckpt=vision_ckpt,
        device=device,
        batch_size=args.extract_batch_size,
        meta_npz=active_meta_npz,
        z_cache_path=args.z_cache_path,
        depth_cue_cache_path=args.depth_cue_cache_path,
        allow_synthetic_vision_fallback=args.allow_untrained_vision,
    )
    flow_path, flow_valid_path = extract_dis_flow_cache(
        active_cache_dir,
        meta_npz=active_meta_npz,
        flow_cache_path=args.flow_cache_path if args.flow_cache_path else os.path.join(active_cache_dir, "dis_flow_gt_v40.f16"),
        num_workers=args.flow_workers,
    )

    ds_tr = V40WorldModelDataset(
        active_cache_dir, z_path, dc_path, flow_path, flow_valid_path,
        bundle_dir=args.bundle_dir, split=0, meta_npz=active_meta_npz,
    )
    ds_va = V40WorldModelDataset(
        active_cache_dir, z_path, dc_path, flow_path, flow_valid_path,
        bundle_dir=args.bundle_dir, split=1, meta_npz=active_meta_npz,
    )
    if len(ds_va) == 0:
        print("[Stage2 V4.0][WARN] Val split empty; falling back to split=0 subset for validation.", flush=True)
        ds_va = ds_tr

    va_indices = build_deterministic_val_indices(ds_va, val_max_samples=args.val_max_samples)
    ds_va_sub = torch.utils.data.Subset(ds_va, va_indices)
    btn_pw = ds_tr.compute_btn_pos_weight().to(device)

    dl_va = DataLoader(ds_va_sub, batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"))
    va_cal_indices = np.linspace(0, len(ds_va) - 1, min(args.val_max_samples, len(ds_va)), dtype=int).tolist()
    dl_va_cal = DataLoader(torch.utils.data.Subset(ds_va, va_cal_indices), batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"))

    sampler = V40StratifiedBatchSampler(
        dataset=ds_tr,
        batch_size=args.batch_size,
        samples_per_epoch=min(args.samples_per_epoch, max(len(ds_tr), args.batch_size)),
    )

    model = WorldModelV40_CausalFlow_ActionChunk(dropout=0.30).to(device)
    grid_144 = make_align_corners_false_grid(SEM_H, SEM_W, device=device, dtype=torch.float32)

    phase_a_epochs = max(0, min(int(args.phase_a_epochs), int(args.epochs)))
    phase_b_epochs = max(0, int(args.epochs) - phase_a_epochs)

    def _build_optimizer(cur_phase: str, n_phase_eps: int):
        split_info = model.set_training_phase(cur_phase)
        risk_ps = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("phys_risk_net.")]
        other_ps = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("phys_risk_net.")]
        groups = []
        if other_ps:
            groups.append({"params": other_ps, "weight_decay": 2.0e-2})
        if risk_ps:
            groups.append({"params": risk_ps, "weight_decay": 5.0e-3})
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_phase_eps), eta_min=1.5e-5)
        return optimizer, scheduler, split_info

    cur_phase = "A" if phase_a_epochs > 0 else "B"
    opt, sched, ph_info = _build_optimizer(cur_phase, phase_a_epochs if cur_phase == "A" else max(1, phase_b_epochs))

    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[V4.0 Stage2] WorldModelV40_CausalFlow_ActionChunk ({n_params_m:.3f}M) | "
        f"PhaseA=1..{phase_a_epochs} PhaseB={phase_a_epochs+1}..{args.epochs} | "
        f"init_phase={cur_phase} ({ph_info}) | train={len(ds_tr):,} val={len(ds_va_sub):,} | quotas={sampler.get_quotas()}",
        flush=True,
    )

    best_phase_a_score = -1e9
    best_phase_a_state: Optional[Dict[str, torch.Tensor]] = None
    phase_a_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_phase_a_physrisk_best.pt")

    best_overall_score = -1e9
    best_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_best.pt")
    hist_path = os.path.join(args.out_dir, "stage2_v40_history.json")
    history: List[Dict[str, Any]] = []
    frozen_phase_b_ref: Dict[str, torch.Tensor] = {}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        target_phase = "A" if ep <= phase_a_epochs else "B"
        if target_phase == "B" and cur_phase == "A":
            # Transition Phase A -> Phase B: Restore peak Phase-A PhysRisk/Speed/Inertia weights & FREEZE them!
            if best_phase_a_state is not None:
                model.load_state_dict(best_phase_a_state, strict=True)
                print(f"[V4.0 Phase Transition] Loaded peak Phase-A Physics/PhysRisk11 checkpoint (score={best_phase_a_score:.4f})!", flush=True)
            cur_phase = "B"
            opt, sched, ph_info = _build_optimizer("B", max(1, phase_b_epochs))
            frozen_phase_b_ref = _snapshot_frozen_phase_a_params(model)
            best_overall_score = -1e9  # Select final best checkpoint from converged Phase-B policy+physics epochs!
            print(f"[V4.0 Phase B Freeze] Frozen PhysRisk11 + ego_speed + flow_inertia ({ph_info})!", flush=True)

        sampler.set_epoch(ep)
        dl_tr = DataLoader(ds_tr, batch_sampler=sampler, num_workers=args.workers, pin_memory=(device.type == "cuda"))

        model.train()
        if cur_phase == "B":
            model.eval_frozen_phase_b_modules()
        shared_decoder.eval()

        tr_logs = []
        for batch in dl_tr:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, lg = compute_v40_wm_loss(
                model,
                shared_decoder,
                b,
                btn_pw,
                grid_144,
                amp_dtype,
                device.type,
                phase=cur_phase,
                tier2_risk_w=args.tier2_risk_w,
                run_rollout_and_cf=True,
            )
            assert torch.isfinite(loss), f"Non-finite training loss at ep={ep} phase={cur_phase}: {loss.item()}"
            loss.backward()
            trainable_ps = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            torch.nn.utils.clip_grad_norm_(trainable_ps, 1.5)
            opt.step()
            tr_logs.append(lg)
        sched.step()

        frozen_drift = _max_frozen_param_drift(model, frozen_phase_b_ref) if cur_phase == "B" else 0.0
        assert frozen_drift == 0.0, f"Phase B frozen physics weight drift detected: {frozen_drift:.3e}!"

        # Deterministic Validation + Every-Epoch Gate A Counterfactual Audit
        model.eval()
        shared_decoder.eval()
        va_logs = []
        r_logits, r_gts, r_softs = [], [], []
        b_logits, b_gts = [], []
        m_logits, m_gts, m_ang_errs = [], [], []
        sk_preds, sk_gts = [], []
        sd_logits, sd_gts = [], []
        tri_sup_probs = []
        act_maes, chunk_maes, sp_v_errs, zero_anc_errs = [], [], [], []
        epe1_l, epe5_l, epe10_l, cos5_l = [], [], [], []
        ssim_w1_l, ssim_c1_l, ssim_w5_l, ssim_c5_l, ssim_b5_l = [], [], [], [], []
        gate_a_records: List[Dict[str, float]] = []

        with torch.no_grad():
            for batch in dl_va:
                b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                _, lg, out, _, flow_5f, flow_10f, warp_1, warp_5 = compute_v40_wm_loss(
                    model,
                    shared_decoder,
                    b,
                    btn_pw,
                    grid_144,
                    amp_dtype,
                    device.type,
                    phase=cur_phase,
                    tier2_risk_w=args.tier2_risk_w,
                    run_rollout_and_cf=True,
                    return_preds=True,
                )
                va_logs.append(lg)

                gate_a_records.append(
                    evaluate_gate_a_counterfactual(
                        model,
                        z_now=b["z_seq"][:, -1],
                        z_vel=out["z_vel"],
                        h_now=out["h_now"],
                        ego_speed=out["ego_speed"],
                    )
                )

                e1, _, _ = _flow_epe_and_cos(out["flow_1f"], b["flow_gt_1f"], b["valid_f1"])
                e5, _, c5 = _flow_epe_and_cos(flow_5f, b["flow_gt_5f"], b["valid_f5"])
                e10, _, _ = _flow_epe_and_cos(flow_10f, b["flow_gt_10f"], b["valid_f10"])
                if len(e1):
                    epe1_l.append(e1)
                if len(e5):
                    epe5_l.append(e5)
                if len(e10):
                    epe10_l.append(e10)
                if len(c5):
                    cos5_l.append(c5)

                now_144 = b["img_now_144"].float()
                blur_144 = dumb_blur_torch(now_144)
                gt1_144 = b["img_next_144"].float()
                gt5_144 = b["img_next5_144"].float()
                m1 = b["valid_f1"].squeeze(-1) > 0.5
                if m1.any():
                    ssim_w1_l.append(ssim_batch_torch(warp_1.float().clamp(0, 1)[m1], gt1_144[m1]).cpu().numpy())
                    ssim_c1_l.append(ssim_batch_torch(now_144[m1], gt1_144[m1]).cpu().numpy())
                m5 = b["valid_f5"].squeeze(-1) > 0.5
                if m5.any():
                    ssim_w5_l.append(ssim_batch_torch(warp_5.float().clamp(0, 1)[m5], gt5_144[m5]).cpu().numpy())
                    ssim_c5_l.append(ssim_batch_torch(now_144[m5], gt5_144[m5]).cpu().numpy())
                    ssim_b5_l.append(ssim_batch_torch(blur_144[m5], gt5_144[m5]).cpu().numpy())

                pm = b["policy_weight"].float() > 0.05
                if pm.any():
                    act_maes.append((out["act_cont"].float()[pm] - b["a_target"][:, :6].float()[pm]).abs().mean(dim=-1).cpu().numpy())
                cm = b["a_chunk_pw"].float() > 0.05
                if cm.any():
                    chunk_err = (out["act_chunk"].float() - b["a_chunk_gt"].float()).abs().mean(dim=-1)
                    chunk_maes.append(chunk_err[cm].cpu().numpy())

                sp_m = b["has_speed_lbl"].squeeze(-1) > 0.5
                if sp_m.any():
                    sp_v_errs.append((out["ego_speed"].float()[sp_m, 0] - b["ego_speed_gt"].float()[sp_m, 0]).abs().cpu().numpy())
                za_m = b["ego_zero_anchor"].squeeze(-1) > 0.5
                if za_m.any():
                    zero_anc_errs.append(out["ego_speed"].float()[za_m, 0].abs().cpu().numpy())

                rm = b["has_risk_lbl"].squeeze(-1) > 0.5
                if rm.any():
                    r_logits.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                    r_gts.append(b["risk"].squeeze(-1).float()[rm].cpu().numpy())
                    r_softs.append(b["risk_soft"].squeeze(-1).float()[rm].cpu().numpy())

                bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
                if bm.any():
                    b_logits.append(out["act_btn_logits"].float()[bm].cpu().numpy())
                    b_gts.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy())

                m_logits.append(out["mem_hit_logit"].squeeze(-1).float().cpu().numpy())
                m_gts.append(b["mem_hit_gt"].squeeze(-1).float().cpu().numpy())
                pos_m = b["mem_hit_gt"].squeeze(-1) > 0.5
                if pos_m.any():
                    cos_v = (out["mem_target_bearing"].float()[pos_m] * b["mem_bearing_gt"].float()[pos_m]).sum(dim=-1).clamp(-1.0, 1.0)
                    m_ang_errs.append(torch.rad2deg(torch.acos(cos_v)).cpu().numpy())

                sk_m = b["skill_id_12"] >= 0
                if sk_m.any():
                    sk_preds.append(out["skill_logits"].argmax(dim=-1)[sk_m].cpu().numpy())
                    sk_gts.append(b["skill_id_12"][sk_m].cpu().numpy())

                sd_logits.append(out["stage_done_logit"].squeeze(-1).float().cpu().numpy())
                sd_gts.append(b["stage_done_gt"].squeeze(-1).float().cpu().numpy())

                ts_m = b["tri_suppress"] > 0.5
                if ts_m.any():
                    tri_sup_probs.append(torch.sigmoid(out["act_btn_logits"].float()[ts_m, BTN_IDX_TRIANGLE]).cpu().numpy())

        vm = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        tm_loss = round(float(np.mean([d["loss"] for d in tr_logs])), 4) if tr_logs else 0.0

        epe1 = float(np.mean(np.concatenate(epe1_l))) if epe1_l else 0.0
        epe5 = float(np.mean(np.concatenate(epe5_l))) if epe5_l else 0.0
        epe10 = float(np.mean(np.concatenate(epe10_l))) if epe10_l else 0.0
        cos5 = float(np.mean(np.concatenate(cos5_l))) if cos5_l else 0.0
        sw1 = float(np.mean(np.concatenate(ssim_w1_l))) if ssim_w1_l else 0.0
        sc1 = float(np.mean(np.concatenate(ssim_c1_l))) if ssim_c1_l else 0.0
        sw5 = float(np.mean(np.concatenate(ssim_w5_l))) if ssim_w5_l else 0.0
        sc5 = float(np.mean(np.concatenate(ssim_c5_l))) if ssim_c5_l else 0.0
        sb5 = float(np.mean(np.concatenate(ssim_b5_l))) if ssim_b5_l else 0.0

        gate_a_epe = float(np.mean([g["epe_div_px_5f"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_dx = float(np.mean([g["dx_abs_px_5f"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_flip = float(np.mean([g["sign_flip_rate"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_sym = float(np.mean([g["sym_err_px"] for g in gate_a_records])) if gate_a_records else 0.0
        gate_a_z0 = float(np.max([g["zero_at_zero_max"] for g in gate_a_records])) if gate_a_records else 0.0
        assert gate_a_z0 < 1e-7, f"Gate A zero-at-zero violated: {gate_a_z0:.3e}"

        rl = np.concatenate(r_logits) if r_logits else np.zeros((1,))
        rg = np.concatenate(r_gts) if r_gts else np.zeros((1,))
        rs = np.concatenate(r_softs) if r_softs else rg
        rp = 1.0 / (1.0 + np.exp(-np.clip(rl, -20, 20)))
        r_auc = tie_safe_auroc_np(rp, rg)
        r_auc_soft = tie_safe_auroc_np(rp, (rs >= 0.40).astype(np.float32))
        val_risk_bce = (
            float(
                F.binary_cross_entropy_with_logits(
                    torch.from_numpy(rl.astype(np.float64)),
                    torch.from_numpy(np.clip(rs.astype(np.float64), 0.0, 1.0)),
                ).item()
            )
            if r_logits
            else 0.0
        )

        val_act_mae = float(np.mean(np.concatenate(act_maes))) if act_maes else 0.0
        val_chunk_mae = float(np.mean(np.concatenate(chunk_maes))) if chunk_maes else val_act_mae
        val_ego_speed_mae = float(np.mean(np.concatenate(sp_v_errs))) if sp_v_errs else 0.0
        val_zero_anc_mae = float(np.mean(np.concatenate(zero_anc_errs))) if zero_anc_errs else 0.0

        bl = np.concatenate(b_logits, axis=0) if b_logits else np.zeros((1, NUM_BUTTONS))
        bg = np.concatenate(b_gts, axis=0) if b_gts else np.zeros((1, NUM_BUTTONS))
        bp = 1.0 / (1.0 + np.exp(-np.clip(bl, -20, 20)))
        btn_prauc = average_precision_np(bp, bg)
        btn_top1_active, _ = button_active_metrics_np(bp, bg)

        ml = np.concatenate(m_logits) if m_logits else np.zeros((1,))
        mg = np.concatenate(m_gts) if m_gts else np.zeros((1,))
        m_auc = tie_safe_auroc_np(1.0 / (1.0 + np.exp(-np.clip(ml, -20, 20))), mg)
        mem_ang_deg = float(np.mean(np.concatenate(m_ang_errs))) if m_ang_errs else 90.0

        skill_acc = float((np.concatenate(sk_preds) == np.concatenate(sk_gts)).mean()) if sk_preds else 0.0
        sdl = np.concatenate(sd_logits) if sd_logits else np.zeros((1,))
        sdg = np.concatenate(sd_gts) if sd_gts else np.zeros((1,))
        sdp = 1.0 / (1.0 + np.exp(-np.clip(sdl, -20, 20)))
        stage_done_f1, _, _ = bin_f1_np(sdp, sdg, 0.5)

        tri_arr = np.concatenate(tri_sup_probs) if tri_sup_probs else np.zeros((0,), dtype=np.float32)
        tri_ft = float((tri_arr > 0.5).mean()) if len(tri_arr) > 0 else 0.0

        ssim1_gain = sw1 - sc1
        ssim5_gain = sw5 - max(sc5, sb5)

        phys_score = round(
            0.20 * vm["psnr_pred"]
            + 4.0 * ssim1_gain
            + 6.0 * ssim5_gain
            - 0.35 * epe1
            - 0.25 * epe5
            + 1.0 * cos5
            + 0.4 * min(gate_a_epe, 3.0)
            + 0.6 * gate_a_flip
            + 1.2 * r_auc
            + 1.2 * r_auc_soft
            - 1.2 * val_risk_bce
            - 1.5 * val_ego_speed_mae
            - 1.5 * val_zero_anc_mae,
            4,
        )
        overall_score = round(
            phys_score
            + 0.9 * btn_prauc
            + 0.6 * m_auc
            - 0.02 * mem_ang_deg
            + 0.5 * skill_acc
            + 0.4 * stage_done_f1
            + 0.4 * vm["dpo_win"]
            - 2.5 * val_chunk_mae
            - 1.5 * tri_ft,
            4,
        )

        row = {
            "epoch": ep,
            "phase": cur_phase,
            "sec": round(time.time() - t0, 2),
            "train_loss": tm_loss,
            "frozen_phase_a_drift": frozen_drift,
            "val": vm,
            "val_flow_epe_1f": round(epe1, 3),
            "val_flow_epe_5f": round(epe5, 3),
            "val_flow_epe_10f": round(epe10, 3),
            "val_flow_cos_5f": round(cos5, 4),
            "val_warp_ssim_1f": round(sw1, 4),
            "val_warp_ssim_5f": round(sw5, 4),
            "val_gate_a_epe_px_5f": round(gate_a_epe, 4),
            "val_gate_a_dx_px_5f": round(gate_a_dx, 4),
            "val_gate_a_sign_flip_rate": round(gate_a_flip, 4),
            "val_gate_a_sym_err_px": round(gate_a_sym, 4),
            "val_gate_a_zero_at_zero_max": gate_a_z0,
            "val_act_mae": round(val_act_mae, 4),
            "val_chunk_mae": round(val_chunk_mae, 4),
            "val_dpo_win": round(vm["dpo_win"], 4),
            "val_ego_speed_mae": round(val_ego_speed_mae, 4),
            "val_zero_speed_anchor_mae": round(val_zero_anc_mae, 4),
            "val_risk_bce": round(val_risk_bce, 4),
            "val_risk_auc": round(r_auc, 4),
            "val_risk_auc_soft": round(r_auc_soft, 4),
            "val_btn_prauc": round(btn_prauc, 4),
            "val_btn_top1_active": round(btn_top1_active, 4),
            "val_mem_hit_auroc": round(m_auc, 4),
            "val_mem_ang_err_deg": round(mem_ang_deg, 2),
            "val_skill12_acc": round(skill_acc, 4),
            "val_stage_done_f1": round(stage_done_f1, 4),
            "val_tri_sup_leak": round(tri_ft, 4),
            "phys_score": phys_score,
            "score": overall_score,
        }
        history.append(row)

        print(
            f"[Stage2 V4.0 Ep {ep:02d}/{args.epochs} Ph-{cur_phase}] ({row['sec']}s) tr={tm_loss:.3f} "
            f"phys={phys_score:.3f} score={overall_score:.3f} drift={frozen_drift:.1e} | "
            f"GateA(5f_EPE={gate_a_epe:.3f}px dx={gate_a_dx:.3f}px flip={gate_a_flip*100:.1f}% sym={gate_a_sym:.3f}px z0={gate_a_z0:.1e}) | "
            f"EPE1/5={epe1:.2f}/{epe5:.2f}px | SpMAE={val_ego_speed_mae:.4f} ZeroAnc={val_zero_anc_mae:.4f} | "
            f"PhysRisk11 BCE={val_risk_bce:.4f} AUC={r_auc:.3f}/{r_auc_soft:.3f} | "
            f"ChunkMAE={val_chunk_mae:.4f} DPO={vm['dpo_win']*100:.1f}% BtnAP={btn_prauc:.3f} Skill12={skill_acc*100:.1f}%",
            flush=True,
        )

        if cur_phase == "A" and phys_score >= best_phase_a_score:
            best_phase_a_score = phys_score
            best_phase_a_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "arch": "WorldModelV40_CausalFlow_ActionChunk",
                    "variant": "v40_phase_a",
                    "epoch": ep,
                    "phys_score": phys_score,
                    "model": best_phase_a_state,
                    "model_state_dict": best_phase_a_state,
                    "val_metrics": row,
                },
                phase_a_ckpt_path,
            )

        active_sel_score = overall_score if cur_phase == "B" else phys_score
        if active_sel_score >= best_overall_score:
            best_overall_score = active_sel_score
            sd_now = model.state_dict()
            torch.save(
                {
                    "arch": "WorldModelV40_CausalFlow_ActionChunk",
                    "variant": "v40",
                    "depth_cue_dim": DEPTH_CUE_DIM,
                    "phys_risk_dim": PHYS_RISK_DIM,
                    "action_chunk_h": ACTION_CHUNK_H,
                    "num_skills_12": NUM_SKILLS_12,
                    "skill_names_12": list(SKILL_NAMES_12),
                    "model": sd_now,
                    "model_state_dict": sd_now,
                    "epoch": ep,
                    "phase": cur_phase,
                    "score": overall_score,
                    "phys_score": phys_score,
                    "val_metrics": row,
                },
                best_ckpt_path,
            )

        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)

    # =========================================================================
    # Post-Hoc Validation Temperature Calibration (`temp_risk, temp_btn, temp_mem, temp_stage_done`)
    # =========================================================================
    ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    r_l, r_g_soft, b_l, b_g, m_l, m_g, sd_l, sd_g = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl_va_cal:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rc, rs = compute_continuous_rope(b["dt_seq"], 64)
            out = model(
                b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                b["ivec"], b["nav_hint"], b["dt_next"],
                b["obj_mem_slots"], b["obj_mem_mask"],
                depth_cue=b["depth_cue"], a_exec=b["a_target"],
            )
            rm = b["has_risk_lbl"].squeeze(-1) > 0.5
            if rm.any():
                r_l.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                r_g_soft.append(b["risk_soft"].squeeze(-1).float()[rm].cpu().numpy())
            bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
            if bm.any():
                b_l.append(out["act_btn_logits"].float()[bm].cpu().numpy().reshape(-1))
                b_g.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy().reshape(-1))
            m_l.append(out["mem_hit_logit"].squeeze(-1).float().cpu().numpy())
            m_g.append(b["mem_hit_gt"].squeeze(-1).float().cpu().numpy())
            sd_l.append(out["stage_done_logit"].squeeze(-1).float().cpu().numpy())
            sd_g.append(b["stage_done_gt"].squeeze(-1).float().cpu().numpy())

    tr_t, rn0, rn1 = fit_temperature_1d(np.concatenate(r_l), np.concatenate(r_g_soft), soft=True) if r_l else (1.0, 0.0, 0.0)
    tb_t, bn0, bn1 = fit_temperature_1d(np.concatenate(b_l), np.concatenate(b_g), soft=False) if b_l else (1.0, 0.0, 0.0)
    tm_t, mn0, mn1 = fit_temperature_1d(np.concatenate(m_l), np.concatenate(m_g), soft=False) if m_l else (1.0, 0.0, 0.0)
    tsd_t, sdn0, sdn1 = fit_temperature_1d(np.concatenate(sd_l), np.concatenate(sd_g), soft=False) if sd_l else (1.0, 0.0, 0.0)

    model.temp_risk.fill_(tr_t)
    model.temp_btn.fill_(tb_t)
    model.temp_mem.fill_(tm_t)
    model.temp_stage_done.fill_(tsd_t)

    cal_sd = model.state_dict()
    ck["model"] = cal_sd
    ck["model_state_dict"] = cal_sd
    ck["calibration"] = {
        "temp_risk": round(tr_t, 4),
        "risk_nll_before_after": [round(rn0, 4), round(rn1, 4)],
        "temp_btn": round(tb_t, 4),
        "btn_nll_before_after": [round(bn0, 4), round(bn1, 4)],
        "temp_mem": round(tm_t, 4),
        "mem_nll_before_after": [round(mn0, 4), round(mn1, 4)],
        "temp_stage_done": round(tsd_t, 4),
        "stage_done_nll_before_after": [round(sdn0, 4), round(sdn1, 4)],
    }
    torch.save(ck, best_ckpt_path)

    if args.gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", best_ckpt_path, f"{args.gcs_dir.rstrip('/')}/checkpoints/"], check=False)
        subprocess.run(["gsutil", "-q", "cp", hist_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)

    print(f"[V4.0 Stage2 DONE] Saved {best_ckpt_path} | best_ep={ck['epoch']} | cal={json.dumps(ck['calibration'])}", flush=True)
    return {"best_ckpt": best_ckpt_path, "history": history, "calibration": ck["calibration"]}


def _build_synthetic_v40_mini_shard(shard_dir: str, n_frames: int = 72) -> None:
    """Create a realistic 2-episode (Train + Val) synthetic V4.0 shard with S-curve flow, K6 DPO, zero-speed & risk."""
    os.makedirs(shard_dir, exist_ok=True)
    rng = np.random.default_rng(20261225)
    mm = np.memmap(
        os.path.join(shard_dir, "frames_288x512_rgb.u8"),
        dtype=np.uint8,
        mode="w+",
        shape=(n_frames, IMG_H, IMG_W, 3),
    )

    ep_id = np.zeros((n_frames,), dtype=np.int32)
    split_id = np.zeros((n_frames,), dtype=np.uint8)
    half = n_frames // 2
    ep_id[:half] = 9001
    ep_id[half:] = 9002
    split_id[:half] = 0  # Train
    split_id[half:] = 1  # Val

    ts_sec = np.zeros((n_frames,), dtype=np.float32)
    act16 = np.zeros((n_frames, ACT_DIM), dtype=np.float32)
    k6_neg = np.zeros((n_frames, ACT_DIM), dtype=np.float32)
    has_k6 = np.zeros((n_frames,), dtype=np.uint8)
    pw = np.ones((n_frames,), dtype=np.float32)
    zero_anc = np.zeros((n_frames,), dtype=np.uint8)
    skill_12 = np.zeros((n_frames,), dtype=np.int8)
    stage_done = np.zeros((n_frames,), dtype=np.float32)
    has_sd = np.ones((n_frames,), dtype=np.uint8)
    risk05 = np.zeros((n_frames,), dtype=np.uint8)
    risk_soft = np.zeros((n_frames,), dtype=np.float32)
    gs13 = np.zeros((n_frames, 13), dtype=np.uint8)
    gs13[:, 3] = 1  # in_vehicle

    x_offset = 0.0
    for i in range(n_frames):
        loc = i if i < half else (i - half)
        if loc == 0:
            x_offset = 0.0
        ts_sec[i] = loc * 0.04

        is_stationary = loc >= (half - 7)
        is_open_loop_weave = loc < 10
        lx = 0.0 if is_stationary else float(0.85 * math.sin(loc * 0.45))
        r2 = 0.0 if is_stationary else 0.70
        l2 = 0.85 if (half - 12 <= loc < half - 7) else 0.0

        act16[i, 0] = lx
        act16[i, 4] = r2
        act16[i, 5] = l2

        if is_open_loop_weave:
            pw[i] = 0.0  # Open-loop SysID weave -> strictly 0 policy weight!
        if is_stationary:
            zero_anc[i] = 1

        # K6 contrastive negative (unsafe triangle bailout + opposite RX spin + full throttle during brake)
        if not is_open_loop_weave and (loc % 3 == 0):
            has_k6[i] = 1
            k6_neg[i] = act16[i].copy()
            k6_neg[i, 2] = 0.65
            k6_neg[i, 4] = 0.95
            k6_neg[i, 5] = 0.0
            k6_neg[i, 9] = 1.0  # illegal triangle press!

        skill_12[i] = int(loc % NUM_SKILLS_12)
        if loc in (14, 15, 28, 29):
            stage_done[i] = 1.0
        if half - 13 <= loc < half - 7:
            risk05[i] = 1
            risk_soft[i] = 0.90
        else:
            risk_soft[i] = 0.08

        # Render textured driving frame whose horizontal shift causally follows `lx` so DIS optical flow is sharp!
        if not is_stationary:
            x_offset += lx * 7.5
        img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        img[:115, :] = (135, 165, 210)
        img[115:, :] = (64, 68, 74)
        for pillar in range(8):
            px = int((pillar * 64 - x_offset) % (IMG_W - 20))
            img[95:245, px : px + 16] = (210 - pillar * 12, 165, 90 + pillar * 15)
        img += rng.integers(0, 5, size=img.shape, dtype=np.uint8)
        mm[i] = img

    mm.flush()
    cam_pose = np.zeros((n_frames, 3), dtype=np.float32)
    cam_pose[:, 1] = 0.42

    np.savez_compressed(
        os.path.join(shard_dir, "v40_meta.npz"),
        total_n=np.int64(n_frames),
        n_old=np.int64(0),
        n_new=np.int64(n_frames),
        ep_id=ep_id,
        split_id=split_id,
        domain_id=np.full((n_frames,), 4, dtype=np.uint8),
        ts_sec=ts_sec,
        act16=act16,
        has_action=np.ones((n_frames,), dtype=np.uint8),
        has_buttons=np.ones((n_frames,), dtype=np.uint8),
        has_risk_lbl=np.ones((n_frames,), dtype=np.uint8),
        has_nav_lbl=np.zeros((n_frames,), dtype=np.uint8),
        has_stuck_lbl=np.ones((n_frames,), dtype=np.uint8),
        game_state13=gs13,
        qte_cls=np.zeros((n_frames,), dtype=np.uint8),
        nav_hint=np.zeros((n_frames,), dtype=np.float32),
        has_gps=np.zeros((n_frames,), dtype=np.uint8),
        risk_05s=risk05,
        risk_score_clean=risk_soft,
        stuck_flag=np.zeros((n_frames,), dtype=np.uint8),
        cam_pose=cam_pose,
        policy_weight=pw,
        tri_suppress=np.ones((n_frames,), dtype=np.uint8),
        is_cam_pose_clip=np.zeros((n_frames,), dtype=np.uint8),
        is_water_scene=np.zeros((n_frames,), dtype=np.uint8),
        drop_frame_mask=np.zeros((n_frames,), dtype=np.uint8),
        ego_speed_zero_anchor=zero_anc,
        k6_neg_act16=k6_neg,
        has_k6_neg=has_k6,
        skill_id_12=skill_12,
        skill_names_12=np.asarray(SKILL_NAMES_12),
        stage_done_verified=stage_done,
        has_stage_done_lbl=has_sd,
    )


def run_self_test() -> Dict[str, Any]:
    """
    2-Epoch (Phase A Ep 1 + Phase B Ep 2) End-to-End Synthetic Mini-Shard Smoke Test (`< 25s` on CPU/MPS):
      - Builds synthetic V4.0 shard (`frames_288x512_rgb.u8` + `v40_meta.npz`)
      - Extracts caches + real DIS backward optical flow (`1f/5f/10f`)
      - Trains Phase A (Ep 1), checkpoints peak `PhysRisk11`, transitions to Phase B (Ep 2),
        verifies `0.000000` frozen physics parameter drift, runs Gate A counterfactual steering audit,
        performs post-hoc temperature calibration, and verifies saved `wm_v40_best.pt` has 0 NaNs!
    """
    t_start = time.time()
    with tempfile.TemporaryDirectory(prefix="v40_step2_selftest_") as tmp_dir:
        shard_dir = os.path.join(tmp_dir, "mini_shard")
        out_dir = os.path.join(tmp_dir, "out_v40")
        _build_synthetic_v40_mini_shard(shard_dir, n_frames=72)

        ns = argparse.Namespace(
            cache_dir="",
            extra_shard_dir=shard_dir,
            out_dir=out_dir,
            meta_npz="",
            save_prefix="wm_v40",
            z_cache_path="",
            depth_cue_cache_path="",
            flow_cache_path="",
            vision_ckpt="",
            bundle_dir="",
            gcs_dir="",
            epochs=2,
            phase_a_epochs=1,
            samples_per_epoch=32,
            val_max_samples=32,
            batch_size=8,
            extract_batch_size=24,
            lr=4.0e-4,
            tier2_risk_w=4.0,
            workers=0,
            flow_workers=1,
            use_mps=False,
            allow_untrained_vision=True,
        )
        res = run_training(ns)
        elapsed = round(time.time() - t_start, 2)
        assert elapsed < 25.0, f"Self-test exceeded 25s budget: {elapsed}s!"

        hist = res["history"]
        assert len(hist) == 2
        assert hist[0]["phase"] == "A" and hist[1]["phase"] == "B"
        assert hist[1]["frozen_phase_a_drift"] == 0.0, "Frozen Phase-A physics drifted in Phase B!"
        assert hist[1]["val_gate_a_zero_at_zero_max"] < 1e-7

        for row in hist:
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    assert math.isfinite(float(v)), f"Non-finite metric {k}={v}"
                elif isinstance(v, dict):
                    for kk, vv in v.items():
                        assert math.isfinite(float(vv)), f"Non-finite val.{kk}={vv}"

        ck = torch.load(res["best_ckpt"], map_location="cpu", weights_only=False)
        assert "model" in ck and "model_state_dict" in ck
        for name, tensor in ck["model_state_dict"].items():
            assert torch.isfinite(tensor).all(), f"NaN/Inf in saved checkpoint tensor {name}!"

        summary = {
            "status": "PASS",
            "elapsed_sec": elapsed,
            "under_25s_budget": bool(elapsed < 25.0),
            "phases_executed": [h["phase"] for h in hist],
            "phase_b_frozen_phys_drift": hist[1]["frozen_phase_a_drift"],
            "ep1_gate_a_epe_px_5f": hist[0]["val_gate_a_epe_px_5f"],
            "ep2_gate_a_epe_px_5f": hist[1]["val_gate_a_epe_px_5f"],
            "ep2_gate_a_sign_flip_rate": hist[1]["val_gate_a_sign_flip_rate"],
            "ep2_gate_a_zero_at_zero_max": hist[1]["val_gate_a_zero_at_zero_max"],
            "calibration": res["calibration"],
            "zero_nan_inf": True,
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="V4.0 Stage 2 Two-Phase Decoupled World Model Trainer")
    ap.add_argument("--cache-dir", default="", help="Base V3.1/V3.3 125K cache dir (auto-detected if omitted)")
    ap.add_argument("--extra-shard-dir", default="", help="Packed V4.0 shard dir from pack_v40_memmap_shard.py")
    ap.add_argument("--out-dir", "--ckpt-dir", dest="out_dir", default="world_model/v40_trained")
    ap.add_argument("--meta-npz", default="")
    ap.add_argument("--save-prefix", default="wm_v40")
    ap.add_argument("--z-cache-path", default="")
    ap.add_argument("--depth-cue-cache-path", default="")
    ap.add_argument("--flow-cache-path", default="")
    ap.add_argument("--vision-ckpt", default="")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--phase-a-epochs", type=int, default=5)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--val-max-samples", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--extract-batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--tier2-risk-w", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--flow-workers", type=int, default=6)
    ap.add_argument("--use-mps", action="store_true")
    ap.add_argument("--allow-untrained-vision", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run 2-epoch (Phase A + Phase B) end-to-end smoke test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_training(args)


if __name__ == "__main__":
    main()
