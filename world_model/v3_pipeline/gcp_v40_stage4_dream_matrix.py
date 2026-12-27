#!/usr/bin/env python3
"""
gcp_v40_stage4_dream_matrix.py — Stage 4 Multi-Horizon Cross-Dream Matrix & 5-Column Gate E MP4 Evaluator.

Strictly zero-interference standalone evaluator (supports `--device cpu` with `0 MB` GPU VRAM or
`--device cuda` after Ep 8 / Ep 16 completion!) implementing Vic's full multi-step cross-dream comparison:

  1. **Same-Target Cross-Dream Matrix (`v40_stage4_cross_dream_matrix.jpg` + `v40_stage4_cross_dream_stats.json`)**:
     For `N=128` diverse unseen validation target frames `f_T` (`split_id == 1`, contiguous non-dropped
     `[T-17 .. T]` across straight, high-yaw turns, obstacles/risk, human masterclass, night/dusk),
     rolls out 4 different horizons ALL landing on the **EXACT SAME target frame `f_T`**:
       - `Real`  : Ground-truth frame `f_T` (`z_gt(T)`, RGB `frames[T]`)
       - `1f-TF` : 1-Step Teacher-Forced `y_T`         (real `[T-8..T-1]`,  `K=1`)
       - `2f-AR` : 2-Step AR Dream       `y_{T-1->T}`  (real `[T-9..T-2]`,  `K=2`)
       - `5f-AR` : 5-Step AR Dream       `y_{T-4..T}`  (real `[T-12..T-5]`, `K=5`)
       - `10f-AR`: 10-Step AR Dream      `y_{T-9..T}`  (real `[T-17..T-10]`,`K=10`)
     Computes the complete **5×5 Pairwise Comparison Matrix** (`Latent L1`, `Latent Cosine`, `RGB L1`,
     and `Decoded RGB PSNR`) across all pairs (`|y_k - y_1step|`, `|y_10 - y_5|`, `|y_k - Real|`, etc.),
     and renders a high-resolution 10-row × 6-column comparison sheet (`3072 px` wide):
       `1. Real f_T | 2. 1-Step TF | 3. 2-Step AR | 4. 5-Step AR | 5. 10-Step AR | 6. Pure Drift |10f-AR - 1f-TF|`

  2. **Upgraded 5-Column Step-by-Step Gate E MP4 (`gate_e_dream_5col_proof.mp4`, 6 unseen clips, `k = +1..+10`)**:
       `1. Real f_{t+k} | 2. 1-Step TF y_{t+k} | 3. Pure AR Dream y_{t+1..t+k} | 4. Pure Drift |AR - TF| | 5. Opposite-Action Dream`
     with per-step HUD overlays (`tfL1`, `pureDrift`, `arCos`, `oppDiv`, `LX_real vs LX_opp`) and exact
     mathematical identity `k=+1 pureDrift === 0.0`!

Usage:
  world_model/.venv_v40/bin/python world_model/v3_pipeline/gcp_v40_stage4_dream_matrix.py --self-test
  python3 world_model/v3_pipeline/gcp_v40_stage4_dream_matrix.py \
      --base-shard ~/v3_work/v3_cache \
      --extra-shard ~/v40_train_workspace/shards \
      --vision-ckpt ~/v3_work/v31_checkpoints/vision_v31_best.pt \
      --wm-ckpt ~/v40_train_workspace/out_v40/wm_v40_best.pt \
      --out-dir ~/v40_train_workspace/out_v40/stage4_ep08_dream_matrix \
      --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guarantee 0 MB GPU VRAM before torch initializes CUDA whenever `--device cpu` is requested!
if "--device" in sys.argv:
    try:
        _di = sys.argv.index("--device")
        if _di + 1 < len(sys.argv) and sys.argv[_di + 1].strip().lower() == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
    except Exception:
        pass
elif "--self-test" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    ACT_DIM,
    IMG_H,
    IMG_W,
    SEM_H,
    SEM_W,
    WM_CH,
    WM_H,
    WM_W,
    SharedLatentDecoderV3,
    VisionV3_ConvNeXtFemto,
    compute_continuous_rope,
)
from models_v40 import (
    AUDIO_FEAT_DIM,
    DEFAULT_ARCH_PRESET,
    WorldModelV40_CausalFlow_ActionChunk,
    flip_action_horizontal,
)

HORIZON_LABELS: Tuple[str, ...] = ("Real", "1f-TF", "2f-AR", "5f-AR", "10f-AR")
HORIZON_STEPS: Tuple[int, ...] = (1, 2, 5, 10)
DIFF_SCALE_MAX = 0.25


def _find_meta_npz(folder: str) -> str:
    for fn in ("v40_meta.npz", "v31_unified_125k_meta_clean.npz", "v31_unified_125k_meta.npz", "v3_meta.npz", "meta.npz"):
        p = os.path.join(folder, fn)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No metadata NPZ found in {folder}")


class Stage4ShardReader:
    """Read-only shard handle over RGB, frozen `z_wm`, and V4.0 metadata."""

    def __init__(self, name: str, shard_dir: str):
        self.name = name
        self.shard_dir = os.path.abspath(os.path.expanduser(shard_dir))
        self.meta_path = _find_meta_npz(self.shard_dir)
        raw = np.load(self.meta_path, allow_pickle=True)
        self.n = int(raw["total_n"]) if "total_n" in raw.files else int(len(raw["ep_id"]))

        self.ep_id = np.asarray(raw["ep_id"][: self.n], dtype=np.int64)
        self.split_id = np.asarray(raw["split_id"][: self.n], dtype=np.uint8) if "split_id" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.ts_sec = np.asarray(raw["ts_sec"][: self.n], dtype=np.float32) if "ts_sec" in raw.files else (np.arange(self.n, dtype=np.float32) * 0.04)
        self.act16 = np.asarray(raw["act16"][: self.n], dtype=np.float32) if "act16" in raw.files else np.zeros((self.n, ACT_DIM), dtype=np.float32)
        self.drop_mask = (np.asarray(raw["drop_frame_mask"][: self.n]) != 0).astype(np.uint8) if "drop_frame_mask" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.is_human = (np.asarray(raw["is_human_demo"][: self.n]) != 0).astype(np.uint8) if "is_human_demo" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.risk05 = (np.asarray(raw["risk_05s"][: self.n]) != 0).astype(np.uint8) if "risk_05s" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.flow_yaw = np.asarray(raw["flow_yaw_rate"][: self.n], dtype=np.float32) if "flow_yaw_rate" in raw.files else np.zeros((self.n,), dtype=np.float32)
        self.audio_feat8 = np.asarray(raw["audio_feat8"][: self.n], dtype=np.float32) if "audio_feat8" in raw.files else np.zeros((self.n, AUDIO_FEAT_DIM), dtype=np.float32)
        self.has_audio = (np.asarray(raw["has_audio"][: self.n]) != 0).astype(np.uint8) if "has_audio" in raw.files else np.zeros((self.n,), dtype=np.uint8)

        # Compute per-frame episode start index
        self.ep_start = np.zeros((self.n,), dtype=np.int64)
        cur_s = 0
        for i in range(self.n):
            if i > 0 and (self.ep_id[i] != self.ep_id[i - 1] or self.split_id[i] != self.split_id[i - 1]):
                cur_s = i
            self.ep_start[i] = cur_s

        fr_p = os.path.join(self.shard_dir, "frames_288x512_rgb.u8")
        if not os.path.isfile(fr_p):
            raise FileNotFoundError(f"Missing RGB memmap: {fr_p}")
        self.frames = np.memmap(fr_p, dtype=np.uint8, mode="r", shape=(self.n, IMG_H, IMG_W, 3))

        z_p = os.path.join(self.shard_dir, "z_wm_v3_64x18x32.f16")
        if not os.path.isfile(z_p):
            raise FileNotFoundError(f"Missing latent cache: {z_p}")
        self.z = np.memmap(z_p, dtype=np.float16, mode="r", shape=(self.n, WM_CH, WM_H, WM_W))

    def is_clean_span(self, lo: int, hi: int, split: int = 1) -> bool:
        """True iff ALL frames in `[lo .. hi]` (inclusive) share one `ep_id`, `split_id == split`, and zero drops."""
        if lo < 0 or hi >= self.n or lo > hi:
            return False
        if not bool(np.all(self.split_id[lo : hi + 1] == split)):
            return False
        if not bool(np.all(self.ep_id[lo : hi + 1] == self.ep_id[lo])):
            return False
        if np.any(self.drop_mask[lo : hi + 1] != 0):
            return False
        return True

    def build_rollout_inputs(self, anchor: int, k_steps: int) -> Dict[str, np.ndarray]:
        """
        Build exact 8-frame causal history window ending at `anchor` + `k_steps` future actions/dts
        landing on `anchor + k_steps`. Matches `evaluate_gate_e_dream_and_surprise` bit-for-bit!
        """
        ep_s = int(self.ep_start[anchor])
        src = list(range(max(ep_s, anchor - 7), anchor + 1))
        pad_n = 8 - len(src)
        f_idx = [src[0]] * pad_n + src
        vm = np.array(
            [0.0] * pad_n + [0.0 if (j != anchor and int(self.drop_mask[j]) == 1) else 1.0 for j in src],
            dtype=np.float32,
        )
        z_seq = np.stack([np.asarray(self.z[j], dtype=np.float32) for j in f_idx], axis=0)
        a_hist = (
            np.stack([
                self.act16[j - 1] if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j]) else np.zeros(ACT_DIM, dtype=np.float32)
                for j in f_idx
            ], axis=0).astype(np.float32)
            * vm[:, None]
        )
        t0 = float(self.ts_sec[anchor])
        dt_seq = np.array([min(2.0, max(0.0, t0 - float(self.ts_sec[j]))) for j in f_idx], dtype=np.float32)
        if dt_seq[0] <= 1e-4 and pad_n < 7:
            dt_seq = np.array([min(2.0, max(0.0, (anchor - j) * 0.04)) for j in f_idx], dtype=np.float32)
        aud8 = self.audio_feat8[anchor].copy() if self.has_audio[anchor] == 1 else np.zeros((AUDIO_FEAT_DIM,), dtype=np.float32)

        act_fut = np.stack([self.act16[anchor + s] for s in range(k_steps)], axis=0).astype(np.float32)
        dt_fut = np.array([
            [float(np.clip(self.ts_sec[anchor + s + 1] - self.ts_sec[anchor + s], 0.02, 0.35))
             if self.ts_sec[anchor + s + 1] > self.ts_sec[anchor + s] else 0.04]
            for s in range(k_steps)
        ], dtype=np.float32)
        return {
            "z_seq": z_seq,
            "a_hist": a_hist,
            "dt_seq": dt_seq,
            "vm": vm,
            "audio_feat8": aud8,
            "act_fut": act_fut,
            "dt_fut": dt_fut,
        }


def _classify_target_bucket(sh: Stage4ShardReader, t_idx: int) -> str:
    if sh.is_human[t_idx] != 0:
        return "human_masterclass"
    if sh.risk05[t_idx] != 0:
        return "obstacles_risk"
    if abs(float(sh.act16[t_idx - 1, 0])) >= 0.35 or abs(float(sh.flow_yaw[t_idx - 1])) >= 0.30:
        return "turns_high_yaw"
    # Tiny 8-row brightness probe (~12 KB) for night/dusk vs daytime straight
    probe = sh.frames[t_idx, 16:176:20, ::8, :]
    return "night_dusk" if (float(np.mean(probe)) / 255.0) < 0.36 else "straight_day"


def select_diverse_target_frames(
    shards: Sequence[Stage4ShardReader],
    n_total: int = 128,
    split: int = 1,
    min_spacing: int = 12,
) -> List[Tuple[int, int, str]]:
    """
    Select `n_total` diverse unseen validation target frames `f_T` strictly satisfying
    `is_clean_span(T - 17, T, split)` across 5 buckets:
    `straight_day`, `turns_high_yaw`, `obstacles_risk`, `human_masterclass`, `night_dusk`.
    """
    buckets: Dict[str, List[Tuple[int, int]]] = {
        "straight_day": [],
        "turns_high_yaw": [],
        "obstacles_risk": [],
        "human_masterclass": [],
        "night_dusk": [],
    }
    for si, sh in enumerate(shards):
        cand_t = np.where((sh.split_id == split) & (sh.drop_mask == 0))[0]
        cand_t = cand_t[cand_t >= 17]
        if len(cand_t) == 0:
            continue
        # Subsample candidate scan cleanly to avoid heavy probe I/O on 357K
        if len(cand_t) > 5000:
            cand_t = cand_t[np.linspace(0, len(cand_t) - 1, 5000, dtype=int)]
        last_taken = -999
        for t in cand_t.tolist():
            if t - last_taken < min_spacing:
                continue
            if not sh.is_clean_span(t - 17, t, split=split):
                continue
            b = _classify_target_bucket(sh, t)
            buckets[b].append((si, t))
            last_taken = t

    b_names = list(buckets.keys())
    per_bucket_picks: Dict[str, List[Tuple[int, int]]] = {}
    quota = max(1, (n_total + len(b_names) - 1) // len(b_names))

    for bn in b_names:
        lst = buckets[bn]
        if not lst:
            per_bucket_picks[bn] = []
            continue
        if len(lst) <= quota:
            per_bucket_picks[bn] = list(lst)
        else:
            idxs = np.linspace(0, len(lst) - 1, quota, dtype=int).tolist()
            per_bucket_picks[bn] = [lst[j] for j in idxs]

    # Round-robin interleave across ALL 5 buckets so any prefix `selected[:6]` covers every bucket!
    selected: List[Tuple[int, int, str]] = []
    seen = set()
    cursors = {bn: 0 for bn in b_names}
    while len(selected) < n_total:
        progressed = False
        for bn in b_names:
            c = cursors[bn]
            if c < len(per_bucket_picks[bn]) and len(selected) < n_total:
                si, t = per_bucket_picks[bn][c]
                cursors[bn] = c + 1
                if (si, t) not in seen:
                    seen.add((si, t))
                    selected.append((si, t, bn))
                progressed = True
        if not progressed:
            break

    # Top up to `n_total` round-robin across remaining unseen candidates if any bucket was small
    if len(selected) < n_total:
        rem_by_b = {bn: [(si, t) for (si, t) in buckets[bn] if (si, t) not in seen] for bn in b_names}
        r_cur = {bn: 0 for bn in b_names}
        while len(selected) < n_total:
            progressed = False
            for bn in b_names:
                c = r_cur[bn]
                if c < len(rem_by_b[bn]) and len(selected) < n_total:
                    si, t = rem_by_b[bn][c]
                    r_cur[bn] = c + 1
                    if (si, t) not in seen:
                        seen.add((si, t))
                        selected.append((si, t, bn))
                    progressed = True
            if not progressed:
                break

    return selected[:n_total]


def _make_turbo_diff_tile(rgb_a: np.ndarray, rgb_b: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Amplified `|rgb_a - rgb_b|` (`0..DIFF_SCALE_MAX`) TURBO heatmap with mini colorbar on right edge."""
    err = np.mean(np.abs(rgb_a.astype(np.float32) - rgb_b.astype(np.float32)), axis=2)  # [H, W] in [0,1]
    norm = np.clip(err / DIFF_SCALE_MAX, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(cv2.resize(u8, (out_w, out_h), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Crisp 10px right colorbar (`0.00` bottom -> `0.25` top)
    cb_vals = np.linspace(255, 0, out_h, dtype=np.uint8)[:, None]
    cb_rgb = cv2.cvtColor(cv2.applyColorMap(np.repeat(cb_vals, 10, axis=1), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[:, -12:-2, :] = cb_rgb
    return rgb


def _overlay_header(rgb: np.ndarray, text: str, color: Tuple[int, int, int] = (235, 248, 255), font_scale: float = 0.50) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (18, 22, 28), thickness=-1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
    return out


def _compute_teacher_forced_10_steps(
    model: WorldModelV40_CausalFlow_ActionChunk,
    z_seq_t: torch.Tensor,
    a_hist_t: torch.Tensor,
    dt_seq_t: torch.Tensor,
    vm_t: torch.Tensor,
    z_gt_t: torch.Tensor,
    act_fut_t: torch.Tensor,
    dt_fut_t: torch.Tensor,
    z_step0_from_dream: torch.Tensor,
    amp_dtype: torch.dtype,
    device_type: str,
) -> torch.Tensor:
    """
    Compute step-by-step 1-Step Teacher-Forced `z_tf[:, 0..K-1]` where:
      - `step = 0`: identical to `z_step0_from_dream` (`pureDrift === 0.0` exact mathematical identity!)
      - `step = 1..K-1`: feeds REAL `z_gt_t[:, step - 1]`, `act_fut_t[:, step - 1]`, `dt_fut_t[:, step - 1]`!
    """
    K = int(act_fut_t.shape[1])
    z_list = [z_step0_from_dream.float()]
    z_win = z_seq_t
    a_win = a_hist_t
    dt_win = dt_seq_t
    vm_win = vm_t

    for s_i in range(1, K):
        z_push = z_gt_t[:, s_i - 1].to(dtype=z_win.dtype)
        a_push = act_fut_t[:, s_i - 1].to(dtype=a_win.dtype)
        dt_push = dt_fut_t[:, s_i - 1].to(dtype=dt_win.dtype)
        if dt_push.dim() == 1:
            dt_push = dt_push.unsqueeze(-1)
        z_win = torch.cat([z_win[:, 1:], z_push.unsqueeze(1)], dim=1)
        a_win = torch.cat([a_win[:, 1:], a_push.unsqueeze(1)], dim=1)
        dt_win = torch.cat([(dt_win[:, 1:] + dt_push).clamp(max=2.0), torch.zeros_like(dt_push)], dim=1)
        vm_win = torch.cat([vm_win[:, 1:], torch.ones_like(dt_push)], dim=1)

        a_k = act_fut_t[:, s_i]
        dt_k = dt_fut_t[:, s_i]
        if dt_k.dim() == 1:
            dt_k = dt_k.unsqueeze(-1)

        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
            rc, rs = compute_continuous_rope(dt_win, head_dim=model.head_dim)
            h_now, _, _, z_now, z_vel, ego_sp = model.encode_exogenous_temporal(
                z_win, a_win, dt_win, rc, rs, vm_win, audio_feat8=None
            )
            _, z_tf_s, _, _ = model.predict_future_flow_and_z_decomposed(
                h_now=h_now, z_now=z_now, z_vel=z_vel, a_exec=a_k, dt_next=dt_k, ego_speed=ego_sp
            )
        z_list.append(z_tf_s.float())

    return torch.stack(z_list, dim=1)


@torch.no_grad()
def evaluate_cross_dream_matrix(
    model: WorldModelV40_CausalFlow_ActionChunk,
    shared_decoder: nn.Module,
    shards: Sequence[Stage4ShardReader],
    out_dir: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_sequences: int = 128,
    num_visual_rows: int = 10,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """
    Deliverable 1: Same-Target Cross-Dream Matrix (`{Real, 1f-TF, 2f-AR, 5f-AR, 10f-AR}`)
    averaged across `num_sequences` unseen validation sequences + high-res 6-column comparison JPG!
    """
    model.eval()
    shared_decoder.eval()
    os.makedirs(out_dir, exist_ok=True)

    selected = select_diverse_target_frames(shards, n_total=num_sequences, split=1)
    assert len(selected) > 0, "No valid unseen 18-frame contiguous validation spans found!"

    # Pick `num_visual_rows` stratified visual rows across available buckets
    vis_idxs: List[int] = []
    by_b: Dict[str, List[int]] = {}
    for pos, (_, _, bn) in enumerate(selected):
        by_b.setdefault(bn, []).append(pos)
    while len(vis_idxs) < min(num_visual_rows, len(selected)):
        progressed = False
        for bn in sorted(by_b.keys()):
            if by_b[bn] and len(vis_idxs) < num_visual_rows:
                vis_idxs.append(by_b[bn].pop(0))
                progressed = True
        if not progressed:
            break
    vis_set = set(vis_idxs)

    # Accumulators for 5x5 symmetric pairwise matrices: indices 0..4 = (Real, 1f-TF, 2f-AR, 5f-AR, 10f-AR)
    M = len(HORIZON_LABELS)
    sum_lat_l1 = np.zeros((M, M), dtype=np.float64)
    sum_lat_cos = np.zeros((M, M), dtype=np.float64)
    sum_rgb_l1 = np.zeros((M, M), dtype=np.float64)
    sum_rgb_psnr = np.zeros((M, M), dtype=np.float64)
    count_n = 0

    visual_rows: List[Dict[str, Any]] = []

    for b0 in range(0, len(selected), batch_size):
        chunk = selected[b0 : b0 + batch_size]
        B = len(chunk)

        # Ground truth `Real f_T`
        z_gt_list, rgb_real_144_list, rgb_real_full_list = [], [], []
        for si, t_idx, _ in chunk:
            sh = shards[si]
            z_gt_list.append(np.asarray(sh.z[t_idx], dtype=np.float32))
            fr_u8 = np.asarray(sh.frames[t_idx], dtype=np.uint8)
            rgb_real_full_list.append(fr_u8)
            rgb_real_144_list.append(cv2.resize(fr_u8, (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)

        z_real = torch.from_numpy(np.stack(z_gt_list, axis=0)).to(device)  # [B, 64, 18, 32]
        rgb_real_144 = torch.from_numpy(np.stack(rgb_real_144_list, axis=0)).permute(0, 3, 1, 2).to(device)  # [B, 3, 144, 256]

        # Roll out horizons K in (1, 2, 5, 10) all landing on exact target `t_idx`!
        z_by_m: List[torch.Tensor] = [z_real]
        rgb_by_m: List[torch.Tensor] = [rgb_real_144]

        for k_h in HORIZON_STEPS:
            z_sqs, a_hs, dt_sqs, vms, auds, a_fs, dt_fs = [], [], [], [], [], [], []
            for si, t_idx, _ in chunk:
                inp = shards[si].build_rollout_inputs(anchor=t_idx - k_h, k_steps=k_h)
                z_sqs.append(inp["z_seq"])
                a_hs.append(inp["a_hist"])
                dt_sqs.append(inp["dt_seq"])
                vms.append(inp["vm"])
                auds.append(inp["audio_feat8"])
                a_fs.append(inp["act_fut"])
                dt_fs.append(inp["dt_fut"])

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                ro = model.rollout_closed_loop(
                    z_seq=torch.from_numpy(np.stack(z_sqs)).to(device),
                    a_hist=torch.from_numpy(np.stack(a_hs)).to(device),
                    dt_seq=torch.from_numpy(np.stack(dt_sqs)).to(device),
                    valid_mask=torch.from_numpy(np.stack(vms)).to(device),
                    act_future_seq=torch.from_numpy(np.stack(a_fs)).to(device),
                    dt_future_seq=torch.from_numpy(np.stack(dt_fs)).to(device),
                    audio_feat8=torch.from_numpy(np.stack(auds)).to(device),
                    rollout_noise_std=0.0,
                )
                z_land = ro["z_preds"][:, -1]  # [B, 64, 18, 32] landing on exact frame T!
                rgb_land = shared_decoder(z_land).float().clamp(0.0, 1.0)
            z_by_m.append(z_land.float())
            rgb_by_m.append(rgb_land)

        # Accumulate exact 5x5 pairwise matrices
        for i in range(M):
            for j in range(i, M):
                if i == j:
                    sum_lat_cos[i, i] += float(B)
                    continue
                l1_ij = float((z_by_m[i] - z_by_m[j]).abs().mean(dim=(1, 2, 3)).sum().item())
                cos_ij = float(F.cosine_similarity(z_by_m[i].flatten(1), z_by_m[j].flatten(1), dim=1).sum().item())
                rl1_ij = float((rgb_by_m[i] - rgb_by_m[j]).abs().mean(dim=(1, 2, 3)).sum().item())
                per_mse = ((rgb_by_m[i] - rgb_by_m[j]) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
                rpsnr_ij = float((-10.0 * torch.log10(per_mse)).sum().item())
                sum_lat_l1[i, j] += l1_ij; sum_lat_l1[j, i] += l1_ij
                sum_lat_cos[i, j] += cos_ij; sum_lat_cos[j, i] += cos_ij
                sum_rgb_l1[i, j] += rl1_ij; sum_rgb_l1[j, i] += rl1_ij
                sum_rgb_psnr[i, j] += rpsnr_ij; sum_rgb_psnr[j, i] += rpsnr_ij
        count_n += B

        # Capture visual proof rows for high-res 6-column comparison sheet
        for bi in range(B):
            gpos = b0 + bi
            if gpos not in vis_set:
                continue
            si, t_idx, bname = chunk[bi]
            imgs_m = [rgb_by_m[m][bi].detach().cpu().permute(1, 2, 0).numpy() for m in range(M)]
            # Per-row metrics vs Real and vs 1f-TF
            l1_vs_real = [float((z_by_m[m][bi] - z_by_m[0][bi]).abs().mean().item()) for m in range(M)]
            cos_vs_real = [float(F.cosine_similarity(z_by_m[m][bi : bi + 1].flatten(1), z_by_m[0][bi : bi + 1].flatten(1), dim=1).item()) for m in range(M)]
            drift_10_vs_1 = float((z_by_m[4][bi] - z_by_m[1][bi]).abs().mean().item())
            drift_10_vs_5 = float((z_by_m[4][bi] - z_by_m[3][bi]).abs().mean().item())
            visual_rows.append({
                "shard": shards[si].name,
                "target_idx": int(t_idx),
                "bucket": bname,
                "real_full": rgb_real_full_list[bi],
                "imgs_144": imgs_m,
                "l1_vs_real": l1_vs_real,
                "cos_vs_real": cos_vs_real,
                "drift_10_vs_1": drift_10_vs_1,
                "drift_10_vs_5": drift_10_vs_5,
            })

    mat_lat_l1 = (sum_lat_l1 / max(1, count_n))
    mat_lat_cos = (sum_lat_cos / max(1, count_n))
    mat_rgb_l1 = (sum_rgb_l1 / max(1, count_n))
    mat_rgb_psnr_arr = (sum_rgb_psnr / max(1, count_n))

    mat_psnr: List[List[Optional[float]]] = []
    for i in range(M):
        row_p: List[Optional[float]] = []
        for j in range(M):
            if i == j:
                row_p.append(None)
            else:
                row_p.append(round(float(mat_rgb_psnr_arr[i, j]), 2))
        mat_psnr.append(row_p)

    lat_l1_list = [[round(float(mat_lat_l1[i, j]), 4) for j in range(M)] for i in range(M)]
    lat_cos_list = [[round(float(mat_lat_cos[i, j]), 4) for j in range(M)] for i in range(M)]
    rgb_l1_list = [[round(float(mat_rgb_l1[i, j]), 4) for j in range(M)] for i in range(M)]

    # Render `v40_stage4_cross_dream_matrix.jpg` (6 columns x N rows, 512x288 native tiles!)
    tile_w, tile_h = IMG_W, IMG_H
    banner_h = 112
    canvas_w = tile_w * 6
    canvas_rows: List[np.ndarray] = []

    banner = np.full((banner_h, canvas_w, 3), (18, 22, 28), dtype=np.uint8)
    cv2.putText(
        banner,
        f"WorldModel V4.0 Stage 4 Same-Target Cross-Dream Matrix (N={count_n} unseen val seqs, showing {len(visual_rows)} diverse targets)",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (235, 248, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        f"vs Real f_T (Lat L1 / Cos):  1f-TF={lat_l1_list[0][1]:.4f}/{lat_cos_list[0][1]:.3f}  |  "
        f"2f-AR={lat_l1_list[0][2]:.4f}/{lat_cos_list[0][2]:.3f}  |  "
        f"5f-AR={lat_l1_list[0][3]:.4f}/{lat_cos_list[0][3]:.3f}  |  "
        f"10f-AR={lat_l1_list[0][4]:.4f}/{lat_cos_list[0][4]:.3f}",
        (16, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (135, 255, 175),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        f"Pure Snowball Drift (Lat L1):  |2f-1f|={lat_l1_list[1][2]:.4f}  |  |5f-1f|={lat_l1_list[1][3]:.4f}  |  "
        f"|10f-1f|={lat_l1_list[1][4]:.4f}  |  |10f-5f|={lat_l1_list[3][4]:.4f}  |  "
        f"DriftRatio_10={lat_l1_list[1][4]/max(1e-6, lat_l1_list[0][1]):.2f}x",
        (16, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (120, 215, 255),
        2,
        cv2.LINE_AA,
    )
    canvas_rows.append(banner)

    for vr in visual_rows:
        t1 = _overlay_header(vr["real_full"], f"1. REAL f_T [{vr['bucket']} | {vr['shard']}:{vr['target_idx']}]")
        t2 = _overlay_header(
            cv2.resize((vr["imgs_144"][1] * 255.0).astype(np.uint8), (tile_w, tile_h), interpolation=cv2.INTER_LINEAR),
            f"2. 1-Step TF (y_T) | L1={vr['l1_vs_real'][1]:.3f} cos={vr['cos_vs_real'][1]:.3f}",
            color=(140, 255, 170),
        )
        t3 = _overlay_header(
            cv2.resize((vr["imgs_144"][2] * 255.0).astype(np.uint8), (tile_w, tile_h), interpolation=cv2.INTER_LINEAR),
            f"3. 2-Step AR | L1={vr['l1_vs_real'][2]:.3f} cos={vr['cos_vs_real'][2]:.3f}",
            color=(170, 245, 210),
        )
        t4 = _overlay_header(
            cv2.resize((vr["imgs_144"][3] * 255.0).astype(np.uint8), (tile_w, tile_h), interpolation=cv2.INTER_LINEAR),
            f"4. 5-Step AR | L1={vr['l1_vs_real'][3]:.3f} cos={vr['cos_vs_real'][3]:.3f}",
            color=(255, 230, 140),
        )
        t5 = _overlay_header(
            cv2.resize((vr["imgs_144"][4] * 255.0).astype(np.uint8), (tile_w, tile_h), interpolation=cv2.INTER_LINEAR),
            f"5. 10-Step AR | L1={vr['l1_vs_real'][4]:.3f} cos={vr['cos_vs_real'][4]:.3f}",
            color=(255, 185, 130),
        )
        t6 = _overlay_header(
            _make_turbo_diff_tile(vr["imgs_144"][4], vr["imgs_144"][1], tile_w, tile_h),
            f"6. Pure Drift |10f-1f|={vr['drift_10_vs_1']:.3f} |10f-5f|={vr['drift_10_vs_5']:.3f}",
            color=(125, 215, 255),
        )
        canvas_rows.append(np.concatenate([t1, t2, t3, t4, t5, t6], axis=1))

    jpg_path = os.path.join(out_dir, "v40_stage4_cross_dream_matrix.jpg")
    canvas_rgb = np.concatenate(canvas_rows, axis=0)
    cv2.imwrite(jpg_path, cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    stats = {
        "labels": list(HORIZON_LABELS),
        "num_sequences": int(count_n),
        "num_visual_rows": len(visual_rows),
        "pairwise_latent_l1": lat_l1_list,
        "pairwise_latent_cos": lat_cos_list,
        "pairwise_rgb_l1": rgb_l1_list,
        "pairwise_rgb_psnr_db": mat_psnr,
        "key_cross_step_diffs": {
            "real_vs_1f_tf_l1": lat_l1_list[0][1],
            "real_vs_2f_ar_l1": lat_l1_list[0][2],
            "real_vs_5f_ar_l1": lat_l1_list[0][3],
            "real_vs_10f_ar_l1": lat_l1_list[0][4],
            "pure_drift_2f_vs_1f_l1": lat_l1_list[1][2],
            "pure_drift_5f_vs_1f_l1": lat_l1_list[1][3],
            "pure_drift_10f_vs_1f_l1": lat_l1_list[1][4],
            "cross_horizon_10f_vs_5f_l1": lat_l1_list[3][4],
            "drift_ratio_10": round(float(lat_l1_list[1][4] / max(1e-6, lat_l1_list[0][1])), 4),
        },
        "matrix_jpg_path": jpg_path,
    }
    stats_path = os.path.join(out_dir, "v40_stage4_cross_dream_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    stats["stats_json_path"] = stats_path
    return stats


@torch.no_grad()
def render_gate_e_5col_mp4(
    model: WorldModelV40_CausalFlow_ActionChunk,
    shared_decoder: nn.Module,
    shards: Sequence[Stage4ShardReader],
    out_dir: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_clips: int = 6,
    horizon_k: int = 10,
) -> Dict[str, Any]:
    """
    Deliverable 2: Upgraded 5-Column Step-by-Step Gate E MP4 (`gate_e_dream_5col_proof.mp4`, `k = +1..+10`):
      `1. Real f_{t+k} | 2. 1-Step TF y_{t+k} | 3. Pure AR Dream y_{t+1..t+k} | 4. Pure Drift |AR - TF| | 5. Opposite-Action Dream`
    Guarantees exact mathematical identity `k=+1 pureDrift === 0.0`!
    """
    model.eval()
    shared_decoder.eval()
    os.makedirs(out_dir, exist_ok=True)
    K = max(2, int(horizon_k))

    # Reuse diverse unseen targets: anchor `t_0 = target_T - K` has `[t_0-7 .. t_0+K]` guaranteed clean!
    targets = select_diverse_target_frames(shards, n_total=max(num_clips * 2, 12), split=1)
    clips_sel = [(si, t_idx - K, bn) for (si, t_idx, bn) in targets[:num_clips]]
    assert len(clips_sel) > 0, "No valid unseen clips for 5-column Gate E MP4!"

    z_sqs, a_hs, dt_sqs, vms, auds, a_fs, dt_fs, z_gts, rgb_gts = [], [], [], [], [], [], [], [], []
    for si, t0, _ in clips_sel:
        sh = shards[si]
        inp = sh.build_rollout_inputs(anchor=t0, k_steps=K)
        z_sqs.append(inp["z_seq"])
        a_hs.append(inp["a_hist"])
        dt_sqs.append(inp["dt_seq"])
        vms.append(inp["vm"])
        auds.append(inp["audio_feat8"])
        a_fs.append(inp["act_fut"])
        dt_fs.append(inp["dt_fut"])
        z_gts.append(np.stack([np.asarray(sh.z[t0 + s + 1], dtype=np.float32) for s in range(K)], axis=0))
        rgb_gts.append(
            np.stack([
                cv2.resize(np.asarray(sh.frames[t0 + s + 1], dtype=np.uint8), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                for s in range(K)
            ], axis=0)
        )

    z_seq_t = torch.from_numpy(np.stack(z_sqs)).to(device)
    a_hist_t = torch.from_numpy(np.stack(a_hs)).to(device)
    dt_seq_t = torch.from_numpy(np.stack(dt_sqs)).to(device)
    vm_t = torch.from_numpy(np.stack(vms)).to(device)
    aud_t = torch.from_numpy(np.stack(auds)).to(device)
    act_fut_t = torch.from_numpy(np.stack(a_fs)).to(device)
    dt_fut_t = torch.from_numpy(np.stack(dt_fs)).to(device)
    z_gt_t = torch.from_numpy(np.stack(z_gts)).to(device)

    act_opp_t = flip_action_horizontal(act_fut_t)
    straight_m = act_fut_t[:, :, 0].mean(dim=1).abs() < 0.15
    if bool(straight_m.any().item()):
        act_opp_t[straight_m, :, 0] = -0.85
        act_opp_t[straight_m, :, 4] = act_opp_t[straight_m, :, 4].clamp(min=0.55)

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        ro_dream = model.rollout_closed_loop(z_seq_t, a_hist_t, dt_seq_t, vm_t, act_fut_t, dt_fut_t, audio_feat8=aud_t, rollout_noise_std=0.0)
        ro_opp = model.rollout_closed_loop(z_seq_t, a_hist_t, dt_seq_t, vm_t, act_opp_t, dt_fut_t, audio_feat8=aud_t, rollout_noise_std=0.0)

    zd = ro_dream["z_preds"].float()  # [B, K, 64, 18, 32]
    zo = ro_opp["z_preds"].float()
    ztf = _compute_teacher_forced_10_steps(
        model, z_seq_t, a_hist_t, dt_seq_t, vm_t, z_gt_t, act_fut_t, dt_fut_t, zd[:, 0], amp_dtype=amp_dtype, device_type=device.type
    )

    B = len(clips_sel)
    tf_l1_curve = [round(float((ztf[:, s] - z_gt_t[:, s]).abs().mean().item()), 4) for s in range(K)]
    pure_drift_curve = [round(float((zd[:, s] - ztf[:, s]).abs().mean().item()), 4) for s in range(K)]
    ar_cos_curve = [round(float(F.cosine_similarity(zd[:, s].flatten(1), z_gt_t[:, s].flatten(1), dim=1).mean().item()), 4) for s in range(K)]
    opp_div_curve = [round(float((zd[:, s] - zo[:, s]).abs().mean().item()), 4) for s in range(K)]
    assert pure_drift_curve[0] == 0.0, f"k=1 pureDrift must be 0.0, got {pure_drift_curve[0]}"

    # Render crisp 5-column MP4 (`384x216` per panel -> `1920 x 264` clean 1080p-width H.264!)
    pw_w, pw_h = 384, 216
    hdr_h = 48
    canvas_w = pw_w * 5
    canvas_h = pw_h + hdr_h
    mp4_path = os.path.join(out_dir, "gate_e_dream_5col_proof.mp4")
    raw_mp4 = mp4_path + ".raw.mp4"
    wr = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (canvas_w, canvas_h))

    for bi, (si, t0, bname) in enumerate(clips_sel):
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            dec_tf = shared_decoder(ztf[bi]).float().clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy()
            dec_ar = shared_decoder(zd[bi]).float().clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy()
            dec_op = shared_decoder(zo[bi]).float().clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy()
        real_seq = rgb_gts[bi]  # [K, 144, 256, 3]

        for st in range(K):
            tf_l1_s = float((ztf[bi, st] - z_gt_t[bi, st]).abs().mean().item())
            pdrift_s = float((zd[bi, st] - ztf[bi, st]).abs().mean().item())
            ar_cos_s = float(F.cosine_similarity(zd[bi : bi + 1, st].flatten(1), z_gt_t[bi : bi + 1, st].flatten(1), dim=1).item())
            opp_d_s = float((zd[bi, st] - zo[bi, st]).abs().mean().item())
            lx_r = float(act_fut_t[bi, st, 0].item())
            lx_o = float(act_opp_t[bi, st, 0].item())

            p1 = cv2.resize((real_seq[st] * 255.0).astype(np.uint8), (pw_w, pw_h), interpolation=cv2.INTER_LINEAR)
            p2 = cv2.resize((dec_tf[st] * 255.0).astype(np.uint8), (pw_w, pw_h), interpolation=cv2.INTER_LINEAR)
            p3 = cv2.resize((dec_ar[st] * 255.0).astype(np.uint8), (pw_w, pw_h), interpolation=cv2.INTER_LINEAR)
            p4 = _make_turbo_diff_tile(dec_ar[st], dec_tf[st], pw_w, pw_h)
            p5 = cv2.resize((dec_op[st] * 255.0).astype(np.uint8), (pw_w, pw_h), interpolation=cv2.INTER_LINEAR)

            frame = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
            frame[:hdr_h, :] = (20, 24, 30)
            frame[hdr_h:, :] = cv2.cvtColor(np.concatenate([p1, p2, p3, p4, p5], axis=1), cv2.COLOR_RGB2BGR)

            fs = 0.50
            cv2.putText(frame, f"1. REAL +{st+1:02d}f ({bname}) LX={lx_r:+.2f}", (8, 31), cv2.FONT_HERSHEY_SIMPLEX, fs, (235, 248, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"2. 1-Step TF +{st+1:02d}f | tfL1={tf_l1_s:.3f}", (pw_w + 8, 31), cv2.FONT_HERSHEY_SIMPLEX, fs, (130, 255, 165), 1, cv2.LINE_AA)
            cv2.putText(frame, f"3. Pure AR +{st+1:02d}f | arCos={ar_cos_s:.3f}", (pw_w * 2 + 8, 31), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 230, 140), 1, cv2.LINE_AA)
            cv2.putText(frame, f"4. Pure Drift |AR-TF|={pdrift_s:.3f}", (pw_w * 3 + 8, 31), cv2.FONT_HERSHEY_SIMPLEX, fs, (125, 215, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"5. Opp-Act LX={lx_o:+.2f} | oppDiv={opp_d_s:.3f}", (pw_w * 4 + 8, 31), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 175, 210), 1, cv2.LINE_AA)

            wr.write(frame)
            wr.write(frame)
    wr.release()

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        rc = subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", raw_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4_path],
            check=False,
        ).returncode
        if rc == 0 and os.path.isfile(mp4_path):
            os.remove(raw_mp4)
        else:
            os.replace(raw_mp4, mp4_path)
    else:
        os.replace(raw_mp4, mp4_path)

    return {
        "mp4_path": mp4_path,
        "mp4_bytes": os.path.getsize(mp4_path),
        "num_clips": B,
        "horizon_k": K,
        "tf_l1_curve": tf_l1_curve,
        "pure_drift_l1_curve": pure_drift_curve,
        "ar_cos_curve": ar_cos_curve,
        "opp_div_curve": opp_div_curve,
    }


def _build_synthetic_stage4_shard(shard_dir: str, n_frames: int = 80) -> None:
    os.makedirs(shard_dir, exist_ok=True)
    rng = np.random.default_rng(20261227)
    mm_fr = np.memmap(os.path.join(shard_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="w+", shape=(n_frames, IMG_H, IMG_W, 3))
    mm_z = np.memmap(os.path.join(shard_dir, "z_wm_v3_64x18x32.f16"), dtype=np.float16, mode="w+", shape=(n_frames, WM_CH, WM_H, WM_W))

    ep_id = np.ones((n_frames,), dtype=np.int32)
    split_id = np.ones((n_frames,), dtype=np.uint8)
    ts_sec = np.arange(n_frames, dtype=np.float32) * 0.04
    act16 = np.zeros((n_frames, ACT_DIM), dtype=np.float32)
    drop_mask = np.zeros((n_frames,), dtype=np.uint8)
    is_human = np.zeros((n_frames,), dtype=np.uint8)
    risk05 = np.zeros((n_frames,), dtype=np.uint8)
    flow_yaw = np.zeros((n_frames,), dtype=np.float32)
    aud8 = np.zeros((n_frames, AUDIO_FEAT_DIM), dtype=np.float32)
    has_aud = np.ones((n_frames,), dtype=np.uint8)

    for i in range(n_frames):
        act16[i, 0] = float(0.75 * math.sin(i * 0.25))
        act16[i, 4] = 0.65
        flow_yaw[i] = act16[i, 0] * 0.8
        if 30 <= i < 45:
            is_human[i] = 1
        if 50 <= i < 65:
            risk05[i] = 1
        img = np.full((IMG_H, IMG_W, 3), 130 if i < 60 else 45, dtype=np.uint8)
        px = int((i * 8) % (IMG_W - 40))
        img[90:230, px : px + 32] = (220, 145, 70)
        mm_fr[i] = img
        mm_z[i] = (rng.standard_normal((WM_CH, WM_H, WM_W)) * 0.6).astype(np.float16)

    mm_fr.flush(); mm_z.flush()
    np.savez_compressed(
        os.path.join(shard_dir, "v40_meta.npz"),
        total_n=np.int64(n_frames),
        ep_id=ep_id,
        split_id=split_id,
        ts_sec=ts_sec,
        act16=act16,
        drop_frame_mask=drop_mask,
        is_human_demo=is_human,
        risk_05s=risk05,
        flow_yaw_rate=flow_yaw,
        audio_feat8=aud8,
        has_audio=has_aud,
    )


def run_self_test() -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(20261227)
    with tempfile.TemporaryDirectory(prefix="v40_stage4_matrix_test_") as tmp:
        sh_dir = os.path.join(tmp, "shard")
        out_dir = os.path.join(tmp, "out")
        _build_synthetic_stage4_shard(sh_dir, n_frames=90)

        sh = Stage4ShardReader("syn_val", sh_dir)
        wm = WorldModelV40_CausalFlow_ActionChunk(arch_preset=DEFAULT_ARCH_PRESET).eval()
        dec = SharedLatentDecoderV3(WM_CH).eval()

        m_stats = evaluate_cross_dream_matrix(
            model=wm,
            shared_decoder=dec,
            shards=[sh],
            out_dir=out_dir,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            num_sequences=6,
            num_visual_rows=3,
            batch_size=3,
        )
        mp4_res = render_gate_e_5col_mp4(
            model=wm,
            shared_decoder=dec,
            shards=[sh],
            out_dir=out_dir,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            num_clips=2,
            horizon_k=10,
        )

        # Strict assertions on 5x5 matrix symmetry, zero diagonal, k=1 pureDrift == 0.0, JPG & MP4 existence!
        L1 = np.asarray(m_stats["pairwise_latent_l1"], dtype=np.float64)
        COS = np.asarray(m_stats["pairwise_latent_cos"], dtype=np.float64)
        RL1 = np.asarray(m_stats["pairwise_rgb_l1"], dtype=np.float64)
        assert L1.shape == (5, 5) and COS.shape == (5, 5) and RL1.shape == (5, 5)
        assert np.allclose(L1, L1.T, atol=1e-6) and np.allclose(np.diag(L1), 0.0, atol=1e-9), f"Bad L1 matrix: {L1}"
        assert np.allclose(RL1, RL1.T, atol=1e-6) and np.allclose(np.diag(RL1), 0.0, atol=1e-9), f"Bad RGB L1 matrix: {RL1}"
        assert np.allclose(COS, COS.T, atol=1e-6) and np.allclose(np.diag(COS), 1.0, atol=1e-6), f"Bad COS matrix: {COS}"
        assert mp4_res["pure_drift_l1_curve"][0] == 0.0, f"k=1 pureDrift != 0.0: {mp4_res['pure_drift_l1_curve']}"
        assert mp4_res["pure_drift_l1_curve"][-1] > 0.0, f"Expected positive step-10 drift: {mp4_res['pure_drift_l1_curve']}"
        assert os.path.isfile(m_stats["matrix_jpg_path"]) and os.path.getsize(m_stats["matrix_jpg_path"]) > 5000
        assert os.path.isfile(m_stats["stats_json_path"])
        assert os.path.isfile(mp4_res["mp4_path"]) and mp4_res["mp4_bytes"] > 5000

        summary = {
            "status": "PASS",
            "elapsed_sec": round(time.time() - t0, 2),
            "matrix_shape": list(L1.shape),
            "matrix_symmetric_zero_diag": True,
            "key_cross_step_diffs": m_stats["key_cross_step_diffs"],
            "matrix_jpg_bytes": os.path.getsize(m_stats["matrix_jpg_path"]),
            "mp4_5col_bytes": mp4_res["mp4_bytes"],
            "mp4_k1_pure_drift": mp4_res["pure_drift_l1_curve"][0],
            "mp4_k10_pure_drift": mp4_res["pure_drift_l1_curve"][-1],
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="WorldModel V4.0 Stage 4 Cross-Dream Matrix & 5-Col Gate E MP4")
    ap.add_argument("--base-shard", default="", help="Base 125K cache dir")
    ap.add_argument("--extra-shard", default="", help="Extra 232K V4.0 shard dir")
    ap.add_argument("--vision-ckpt", default="", help="Frozen VisionV31 checkpoint (for SharedLatentDecoderV3)")
    ap.add_argument("--wm-ckpt", default="", help="Trained WorldModelV40 checkpoint (wm_v40_best.pt / phase_a_best)")
    ap.add_argument("--out-dir", default="world_model/v40_trained/stage4_dream_matrix")
    ap.add_argument("--num-sequences", type=int, default=128)
    ap.add_argument("--num-visual-rows", type=int, default=10)
    ap.add_argument("--mp4-clips", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    shards: List[Stage4ShardReader] = []
    if args.base_shard:
        shards.append(Stage4ShardReader("base_125k", args.base_shard))
    if args.extra_shard:
        shards.append(Stage4ShardReader("shard_232k", args.extra_shard))
    if not shards:
        ap.error("Provide --base-shard and/or --extra-shard (or run with --self-test)")

    ck_w = torch.load(args.wm_ckpt, map_location=dev, weights_only=False)
    acfg = ck_w.get("arch_config") or {"arch_preset": ck_w.get("arch_preset", DEFAULT_ARCH_PRESET)}
    wm = WorldModelV40_CausalFlow_ActionChunk.from_arch_config(acfg).to(dev)
    wm.load_state_dict(ck_w.get("model") or ck_w.get("model_state_dict") or ck_w, strict=True)
    wm.eval()

    vis = VisionV3_ConvNeXtFemto(pretrained=False)
    ck_v = torch.load(args.vision_ckpt, map_location="cpu", weights_only=False)
    vis.load_state_dict(ck_v.get("model") or ck_v.get("model_state_dict") or ck_v, strict=False)
    dec = vis.shared_decoder.to(dev).eval()

    m_stats = evaluate_cross_dream_matrix(
        model=wm,
        shared_decoder=dec,
        shards=shards,
        out_dir=args.out_dir,
        device=dev,
        amp_dtype=amp_dtype,
        num_sequences=args.num_sequences,
        num_visual_rows=args.num_visual_rows,
        batch_size=args.batch_size,
    )
    mp4_res = render_gate_e_5col_mp4(
        model=wm,
        shared_decoder=dec,
        shards=shards,
        out_dir=args.out_dir,
        device=dev,
        amp_dtype=amp_dtype,
        num_clips=args.mp4_clips,
        horizon_k=10,
    )
    out = {"status": "PASS", "cross_dream_matrix": m_stats, "gate_e_5col_mp4": mp4_res}
    with open(os.path.join(args.out_dir, "stage4_dream_matrix_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
