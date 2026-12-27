#!/usr/bin/env python3
"""
WorldModel V4.0 — 50-Frame Native-Resolution Visual Audit Gallery (`gcp_v40_eval_50_panel.py`):
==============================================================================================
Generates the signature 5-sheet, 50-frame native-resolution (`512x288` per tile, `2560x2976` per sheet)
stitched visual audit gallery (`1. Image | 2. Input | 3. Golden | 4. Output | 5. Diff`) on strictly
UNSEEN validation frames (`split_id == 1`) spanning BOTH the reused `125K` Val cache AND the new `232K`
V4.0 shard (including Human Masterclass + real `flowYawRate` + `audio_feat8`!).

Two Unified Modes on the EXACT SAME Locked 50-Frame Manifest (`v40_val50_manifest.json`):
  - `--mode stage2a_baseline`:
      Runs live during Stage 2A caching (`--device cpu`, `0 MB` GPU VRAM, `< 30 MB` RGB disk I/O!).
      * On `base_125k` frames (genuine `DepthAnythingV2 Teacher-L` + `DIS Flow GT` on disk):
          Col 3 = DepthAnythingV2 Teacher-L (INFERNO) + DIS Flow GT HSV inset
          Col 4 = Frozen `VisionV31` Student Depth (INFERNO) + `WM_V33 Dec(z_hat+5)` / `Dec(z_wm)` inset
          Col 5 = `|Teacher-L - VisionV31|` amplified error heatmap (`TURBO`, `0..0.25` + colorbar)
      * On `shard_232k` frames (Human Masterclass & V4.0 `flowYawRate` — NO DepthAnythingV2 Teacher-L on disk;
        NEVER cheats by comparing `VisionV31` depth against itself!):
          Col 3 = Genuine Ground-Truth Future RGB (`Real t+5f`) + `VisionV31` Depth reference inset
          Col 4 = Pre-V4.0 Baseline `WM_V33` `Dec(z_hat+5)` + Pred Flow HSV inset (or `Dec(z_wm)` if no `wm_v33`)
          Col 5 = `|Real_t+5 - WM_V33_Pred|` amplified error heatmap (`TURBO`, `0..0.25` + colorbar)
  - `--mode v40_worldmodel`:
      Evaluates trained `WorldModelV40` (`--wm-ckpt wm_v40_best.pt`) at Ep 1 / Ep 8 / Ep 16 on the exact
      same 50 unseen validation frames using pure 5-step closed-loop autoregressive rollout (`+5f`) +
      5-step opposite-action (`-a`) counterfactual divergence + 1-step Prediction Surprise `||z_real - z_hat_{+1}||`!

Safety & Resource Guarantees:
  - `--device cpu` sets `CUDA_VISIBLE_DEVICES=""` BEFORE torch CUDA init -> guaranteed `0 MB` GPU VRAM!
  - Metadata-only candidate filtering + tiny 8-row sky/mid brightness probes (`~1.5 MB`) + exact 50-frame reads
    -> total RGB disk I/O strictly `< 30 MB` (zero contention with live L4 training on `pd-standard`!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guarantee 0 MB GPU VRAM before torch touches CUDA whenever `--device cpu` is requested!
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models_v3 import (
    ACT_DIM,
    IMG_H,
    IMG_W,
    INTENT_DIM,
    NAV_HINT_DIM,
    OBJ_MEM_DIM,
    OBJ_MEM_SLOTS,
    SEM_H,
    SEM_W,
    WM_CH,
    WM_H,
    WM_W,
    SharedLatentDecoderV3,
    VisionV3_ConvNeXtFemto,
    compute_continuous_rope,
)
from models_v32 import DEPTH_CUE_DIM, assemble_depth_cue_6d, compute_depth_cue_3band_np
from models_v33 import WorldModelV33_FlowWarp_PhysRisk
from models_v40 import (
    AUDIO_FEAT_DIM,
    DEFAULT_ARCH_PRESET,
    WorldModelV40_CausalFlow_ActionChunk,
    flip_action_horizontal,
)

TILE_W = IMG_W  # 512 native
TILE_H = IMG_H  # 288 native
NUM_COLS = 5
ROWS_PER_SHEET = 10
BANNER_H = 96
SHEET_W = TILE_W * NUM_COLS  # 2560
SHEET_H = BANNER_H + TILE_H * ROWS_PER_SHEET  # 2976
DIFF_SCALE_MAX = 0.25

CATEGORIES: List[Tuple[str, str]] = [
    ("cat1_day_highway", "Cat 1: Daytime Road & Highway Driving (Unseen Val)"),
    ("cat2_night_driving", "Cat 2: Night & Dusk Driving / Theft (Unseen Val)"),
    ("cat3_human_masterclass", "Cat 3: Human Masterclass 232K V4.0 Shard (Unseen Val)"),
    ("cat4_turns_intersections", "Cat 4: High-Yaw Turns, Intersections & flowYawRate (Unseen Val)"),
    ("cat5_obstacles_water_surv", "Cat 5: Close Obstacles, Risk, Water, CamPose & Survival (Unseen Val)"),
]


def _find_meta_npz(folder: str) -> str:
    for fn in ("v40_meta.npz", "v31_unified_125k_meta_clean.npz", "v3_meta.npz", "v2_meta.npz"):
        p = os.path.join(folder, fn)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No meta npz found in {folder}")


class IOTrackedShard:
    """Lightweight read-only view of one memmap shard with strict RGB byte-read accounting."""

    def __init__(self, shard_name: str, cache_dir: str, has_real_depth_teacher: bool):
        self.name = shard_name
        self.cache_dir = os.path.abspath(cache_dir)
        self.has_real_depth_teacher = bool(has_real_depth_teacher)
        self.meta_path = _find_meta_npz(self.cache_dir)
        self.meta = dict(np.load(self.meta_path, allow_pickle=True))
        self.total_n = int(self.meta["total_n"]) if "total_n" in self.meta else int(len(self.meta["ep_id"]))

        self.frames_path = os.path.join(self.cache_dir, "frames_288x512_rgb.u8")
        if not os.path.isfile(self.frames_path):
            raise FileNotFoundError(f"Missing RGB memmap: {self.frames_path}")
        self.frames_mm = np.memmap(
            self.frames_path, dtype=np.uint8, mode="r", shape=(self.total_n, IMG_H, IMG_W, 3)
        )
        self.rgb_bytes_read = 0
        self.rgb_full_reads = 0
        self.rgb_probe_reads = 0

        # Optional memmaps (never crash if still extracting on live shard!)
        self.dep_mm: Optional[np.memmap] = None
        dep_p = os.path.join(self.cache_dir, "teacher_depth_144x256.f16")
        if self.has_real_depth_teacher and os.path.isfile(dep_p) and os.path.getsize(dep_p) == self.total_n * SEM_H * SEM_W * 2:
            self.dep_mm = np.memmap(dep_p, dtype=np.float16, mode="r", shape=(self.total_n, SEM_H, SEM_W))

        self.z_mm: Optional[np.memmap] = None
        z_p = os.path.join(self.cache_dir, "z_wm_v3_64x18x32.f16")
        if os.path.isfile(z_p) and os.path.getsize(z_p) == self.total_n * WM_CH * WM_H * WM_W * 2:
            self.z_mm = np.memmap(z_p, dtype=np.float16, mode="r", shape=(self.total_n, WM_CH, WM_H, WM_W))

        self.flow_mm: Optional[np.memmap] = None
        self.flow_val_mm: Optional[np.memmap] = None
        for fn in ("dis_flow_gt_v40.f16", "dis_flow_gt_v33.f16"):
            fp = os.path.join(self.cache_dir, fn)
            fvp = os.path.splitext(fp)[0] + "_valid.u8"
            if (
                os.path.isfile(fp)
                and os.path.isfile(fvp)
                and os.path.getsize(fp) == self.total_n * 3 * 2 * WM_H * WM_W * 2
                and os.path.getsize(fvp) == self.total_n * 3
            ):
                self.flow_mm = np.memmap(fp, dtype=np.float16, mode="r", shape=(self.total_n, 3, 2, WM_H, WM_W))
                self.flow_val_mm = np.memmap(fvp, dtype=np.uint8, mode="r", shape=(self.total_n, 3))
                break

        self.student_u3: Optional[np.ndarray] = None
        for dc_fn in ("student_depth_cue_v40.npz", "student_depth_cue_v32.npz"):
            dcp = os.path.join(self.cache_dir, dc_fn)
            if os.path.isfile(dcp):
                try:
                    dc = np.load(dcp)
                    if int(dc["total_n"]) == self.total_n and dc["student_u3"].shape == (self.total_n, 3):
                        self.student_u3 = dc["student_u3"].astype(np.float32)
                        break
                except Exception:
                    pass

        # Metadata arrays with safe defaults
        n = self.total_n
        self.ep_id = self.meta["ep_id"].astype(np.int32)
        self.split_id = self.meta["split_id"].astype(np.uint8)
        self.ts_sec = self.meta["ts_sec"].astype(np.float32) if "ts_sec" in self.meta else np.arange(n, dtype=np.float32) * 0.04
        self.act16 = self.meta["act16"].astype(np.float32) if "act16" in self.meta else np.zeros((n, ACT_DIM), dtype=np.float32)
        self.gs13 = self.meta["game_state13"].astype(np.uint8) if "game_state13" in self.meta else np.zeros((n, 13), dtype=np.uint8)
        self.drop_mask = self.meta["drop_frame_mask"].astype(np.uint8) if "drop_frame_mask" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.risk05 = self.meta["risk_05s"].astype(np.uint8) if "risk_05s" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.risk_soft = self.meta["risk_score_clean"].astype(np.float32) if "risk_score_clean" in self.meta else self.risk05.astype(np.float32)
        self.water = self.meta["is_water_scene"].astype(np.uint8) if "is_water_scene" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.cam_pose_clip = self.meta["is_cam_pose_clip"].astype(np.uint8) if "is_cam_pose_clip" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.cam_pose = self.meta["cam_pose"].astype(np.float32) if "cam_pose" in self.meta else np.zeros((n, 3), dtype=np.float32)
        self.nav_hint = self.meta["nav_hint"].astype(np.float32) if "nav_hint" in self.meta else np.zeros((n,), dtype=np.float32)
        self.stuck = self.meta["stuck_flag"].astype(np.uint8) if "stuck_flag" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.is_human = self.meta["is_human_demo"].astype(np.uint8) if "is_human_demo" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.has_audio = self.meta["has_audio"].astype(np.uint8) if "has_audio" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.audio_feat8 = (
            self.meta["audio_feat8"].astype(np.float32)
            if "audio_feat8" in self.meta
            else np.zeros((n, AUDIO_FEAT_DIM), dtype=np.float32)
        )
        self.has_flow_yaw = self.meta["has_flow_yaw"].astype(np.uint8) if "has_flow_yaw" in self.meta else np.zeros((n,), dtype=np.uint8)
        self.flow_yaw_rate = self.meta["flow_yaw_rate"].astype(np.float32) if "flow_yaw_rate" in self.meta else np.zeros((n,), dtype=np.float32)
        self.night_lift = self.meta["night_lift_blend"].astype(np.float32) if "night_lift_blend" in self.meta else np.zeros((n,), dtype=np.float32)

        # Precompute episode start index for each frame (O(N) fast pass)
        self.ep_start = np.zeros((n,), dtype=np.int32)
        cur_s = 0
        for i in range(n):
            if i > 0 and (self.ep_id[i] != self.ep_id[i - 1] or self.split_id[i] != self.split_id[i - 1]):
                cur_s = i
            self.ep_start[i] = cur_s

        # Cache decoded/read RGB frames in RAM so each frame index is read from disk AT MOST ONCE!
        self._rgb_cache: Dict[int, np.ndarray] = {}

    def probe_brightness(self, idx: int) -> Dict[str, float]:
        """
        Ultra-low I/O probe (~12 KB = 2 x 4-row strips instead of 442 KB full frame)
        to classify Day vs Night and reject black/loading/fade frames!
        """
        if idx in self._rgb_cache:
            rgb = self._rgb_cache[idx]
            sky = rgb[24:28, :, :]
            mid = rgb[156:160, :, :]
        else:
            sky = np.array(self.frames_mm[idx, 24:28, :, :], dtype=np.uint8)
            mid = np.array(self.frames_mm[idx, 156:160, :, :], dtype=np.uint8)
            self.rgb_bytes_read += int(sky.nbytes + mid.nbytes)
            self.rgb_probe_reads += 1
        sky_l = 0.299 * sky[:, :, 0] + 0.587 * sky[:, :, 1] + 0.114 * sky[:, :, 2]
        mid_l = 0.299 * mid[:, :, 0] + 0.587 * mid[:, :, 1] + 0.114 * mid[:, :, 2]
        both = np.concatenate([sky_l.reshape(-1), mid_l.reshape(-1)])
        return {
            "sky_mean": float(sky_l.mean()),
            "mid_mean": float(mid_l.mean()),
            "mean": float(both.mean()),
            "std": float(both.std()),
            "p95": float(np.percentile(both, 95)),
            "dark_frac": float((both < 22.0).mean()),
        }

    def read_rgb(self, idx: int) -> np.ndarray:
        idx = int(idx)
        if idx not in self._rgb_cache:
            arr = np.array(self.frames_mm[idx], dtype=np.uint8)
            self._rgb_cache[idx] = arr
            self.rgb_bytes_read += int(arr.nbytes)
            self.rgb_full_reads += 1
        return self._rgb_cache[idx]

    def has_valid_cached_z(self, idx: int) -> bool:
        if self.z_mm is None:
            return False
        z = np.asarray(self.z_mm[idx], dtype=np.float32)
        return bool(np.isfinite(z).all() and float(np.abs(z).max()) > 1e-4)

    def read_cached_z(self, idx: int) -> Optional[np.ndarray]:
        if self.z_mm is None:
            return None
        z = np.asarray(self.z_mm[idx], dtype=np.float32)
        if np.isfinite(z).all() and float(np.abs(z).max()) > 1e-4:
            return z
        return None

    def valid_val_mask(self, horizon: int = 5, max_idx: Optional[int] = None) -> np.ndarray:
        """Strictly unseen split_id == 1, non-menu/map/loading, valid 8-frame history AND +5f future!"""
        n = self.total_n
        idx = np.arange(n, dtype=np.int32)
        ok = (self.split_id == 1) & (self.drop_mask == 0)
        # Reject menu (0), map (1), loading (2), cutscene (9)
        ok &= (self.gs13[:, 0] == 0) & (self.gs13[:, 1] == 0) & (self.gs13[:, 2] == 0) & (self.gs13[:, 9] == 0)
        if max_idx is not None:
            ok &= idx <= int(max_idx)
        ok &= (idx >= 7) & (idx + horizon < n)

        # Vectorized ep_id & split_id & drop_mask continuity over [i-7 .. i+horizon]
        i_prev7 = np.clip(idx - 7, 0, n - 1)
        i_fut = np.clip(idx + horizon, 0, n - 1)
        ok &= (self.ep_id[i_prev7] == self.ep_id) & (self.split_id[i_prev7] == 1)
        ok &= (self.ep_id[i_fut] == self.ep_id) & (self.split_id[i_fut] == 1)
        for s in range(1, horizon + 1):
            ok &= self.drop_mask[np.clip(idx + s, 0, n - 1)] == 0
        return ok


def _select_spaced_from_pool(
    shard: IOTrackedShard,
    cand_indices: np.ndarray,
    need: int,
    used_set: set,
    min_gap: int = 45,
    probe_filter=None,
    max_probes: int = 36,
) -> List[Dict[str, Any]]:
    """
    Pick up to `need` genuinely diverse, non-black frames spread evenly across unique episodes
    with bounded low-I/O brightness probes (`<= max_probes` x 12 KB).
    """
    if len(cand_indices) == 0 or need <= 0:
        return []

    # Group candidates by episode so we maximize episode diversity first!
    ep_groups: Dict[int, np.ndarray] = {}
    eps = shard.ep_id[cand_indices]
    for e in np.unique(eps):
        ep_groups[int(e)] = cand_indices[eps == e]
    ep_keys = sorted(ep_groups.keys())

    # Round-robin pick evenly-spaced anchor positions from each episode up to `max_probes`
    ordered_cands: List[int] = []
    per_ep_quota = max(2, int(math.ceil(max_probes / max(1, len(ep_keys)))))
    per_ep_lists: List[List[int]] = []
    for ek in ep_keys:
        arr = ep_groups[ek]
        k_take = min(len(arr), per_ep_quota)
        pos = np.linspace(0, len(arr) - 1, k_take, dtype=int)
        per_ep_lists.append([int(arr[p]) for p in pos])

    max_len = max((len(lst) for lst in per_ep_lists), default=0)
    for r in range(max_len):
        for lst in per_ep_lists:
            if r < len(lst):
                ordered_cands.append(lst[r])
                if len(ordered_cands) >= max_probes:
                    break
        if len(ordered_cands) >= max_probes:
            break

    picked: List[Dict[str, Any]] = []
    picked_idxs: List[int] = []

    def _too_close(idx_c: int) -> bool:
        if (shard.name, idx_c) in used_set:
            return True
        for prev in picked_idxs:
            if shard.ep_id[prev] == shard.ep_id[idx_c] and abs(prev - idx_c) < min_gap:
                return True
        return False

    for idx_c in ordered_cands:
        if len(picked) >= need:
            break
        if _too_close(idx_c):
            continue
        # Ensure z_wm cache is already written around [idx-7 .. idx+5] so 0 extra history RGB fallback reads occur!
        if shard.z_mm is not None:
            if not (shard.has_valid_cached_z(idx_c) and shard.has_valid_cached_z(max(0, idx_c - 7)) and shard.has_valid_cached_z(idx_c + 5)):
                continue
        st = shard.probe_brightness(idx_c)
        # Strict non-black / non-flat guard
        if st["mean"] < 14.0 or st["std"] < 11.0 or st["p95"] < 30.0:
            continue
        if probe_filter is not None and not probe_filter(st, idx_c):
            continue
        picked.append({"shard": shard.name, "idx": int(idx_c), "ep_id": int(shard.ep_id[idx_c]), "probe": st})
        picked_idxs.append(idx_c)
        used_set.add((shard.name, idx_c))
    return picked


def select_val50_manifest(
    base_shard: IOTrackedShard,
    extra_shard: Optional[IOTrackedShard],
    max_extra_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build deterministic 50-frame stratified Val manifest (`5 categories x 10 unseen split_id==1 frames`):
      - Cat 1 (`cat1_day_highway`): 10 daytime driving frames (`base_125k` -> genuine DepthAnythingV2 Teacher-L!)
      - Cat 2 (`cat2_night_driving`): 10 night/dusk driving frames (`base_125k`, fallback `shard_232k`)
      - Cat 3 (`cat3_human_masterclass`): 10 Human Masterclass frames (`shard_232k` `is_human_demo==1`!)
      - Cat 4 (`cat4_turns_intersections`): 5 `base_125k` sharp turns + 5 `shard_232k` real `flowYawRate` turns!
      - Cat 5 (`cat5_obstacles_water_surv`): 10 close-obstacle / high-risk / water / camPose / survival frames (`base_125k`)
    """
    used: set = set()
    base_ok = base_shard.valid_val_mask(horizon=5)
    extra_ok = extra_shard.valid_val_mask(horizon=5, max_idx=max_extra_idx) if extra_shard is not None else None

    cats_out: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _ in CATEGORIES}

    # --- Cat 1: Daytime Road & Highway Driving (prefer base_125k in_vehicle with bright sky/mid) ---
    c1_pool = np.where(base_ok & (base_shard.gs13[:, 3] == 1))[0]
    if len(c1_pool) < 10:
        c1_pool = np.where(base_ok)[0]
    p1 = _select_spaced_from_pool(
        base_shard,
        c1_pool,
        need=10,
        used_set=used,
        min_gap=55,
        probe_filter=lambda st, _i: st["sky_mean"] >= 105.0 and st["mid_mean"] >= 72.0,
        max_probes=48,
    )
    if len(p1) < 10:
        p1 += _select_spaced_from_pool(
            base_shard,
            c1_pool,
            need=10 - len(p1),
            used_set=used,
            min_gap=35,
            probe_filter=lambda st, _i: st["mean"] >= 82.0,
            max_probes=32,
        )
    if len(p1) < 10:
        p1 += _select_spaced_from_pool(base_shard, c1_pool, need=10 - len(p1), used_set=used, min_gap=15, max_probes=24)
    cats_out["cat1_day_highway"] = p1[:10]

    # --- Cat 2: Night & Dusk Driving / Theft (prefer base_125k dark sky + crisp headlights/neon) ---
    c2_pool = np.where(base_ok & ((base_shard.gs13[:, 3] == 1) | (base_shard.gs13[:, 4] == 1)))[0]
    if len(c2_pool) < 10:
        c2_pool = np.where(base_ok)[0]
    p2 = _select_spaced_from_pool(
        base_shard,
        c2_pool,
        need=10,
        used_set=used,
        min_gap=45,
        probe_filter=lambda st, _i: st["sky_mean"] <= 80.0 and st["mid_mean"] <= 82.0 and st["p95"] >= 42.0,
        max_probes=56,
    )
    if len(p2) < 10 and extra_shard is not None and extra_ok is not None:
        # Use metadata `night_lift_blend > 0.10` on shard_232k (zero extra RGB probing wasted!)
        e2_pool = np.where(extra_ok & (extra_shard.is_human == 0) & (extra_shard.night_lift > 0.10))[0]
        if len(e2_pool) == 0:
            e2_pool = np.where(extra_ok & (extra_shard.is_human == 0))[0]
        p2 += _select_spaced_from_pool(
            extra_shard,
            e2_pool,
            need=10 - len(p2),
            used_set=used,
            min_gap=45,
            probe_filter=lambda st, _i: st["sky_mean"] <= 82.0 and st["mid_mean"] <= 85.0,
            max_probes=30,
        )
    if len(p2) < 10:
        p2 += _select_spaced_from_pool(
            base_shard,
            c2_pool,
            need=10 - len(p2),
            used_set=used,
            min_gap=20,
            probe_filter=lambda st, _i: st["mean"] <= 95.0,
            max_probes=24,
        )
    if len(p2) < 10:
        p2 += _select_spaced_from_pool(base_shard, np.where(base_ok)[0], need=10 - len(p2), used_set=used, min_gap=10, max_probes=24)
    cats_out["cat2_night_driving"] = p2[:10]

    # --- Cat 3: Human Masterclass (strictly unseen Val `is_human_demo == 1` on shard_232k!) ---
    p3: List[Dict[str, Any]] = []
    if extra_shard is not None and extra_ok is not None:
        h_pool = np.where(extra_ok & (extra_shard.is_human == 1))[0]
        if len(h_pool) > 0:
            # Spread widely across the full unseen Human Val session (~400f apart -> distinct scenes!)
            gap_h = max(12, len(h_pool) // 13)
            p3 = _select_spaced_from_pool(
                extra_shard, h_pool, need=10, used_set=used, min_gap=gap_h, max_probes=28
            )
        if len(p3) < 10:
            p3 += _select_spaced_from_pool(
                extra_shard, np.where(extra_ok)[0], need=10 - len(p3), used_set=used, min_gap=30, max_probes=20
            )
    if len(p3) < 10:
        p3 += _select_spaced_from_pool(
            base_shard, np.where(base_ok)[0], need=10 - len(p3), used_set=used, min_gap=15, max_probes=20
        )
    cats_out["cat3_human_masterclass"] = p3[:10]

    # --- Cat 4: High-Yaw Turns, Intersections & flowYawRate (5 base_125k + 5 shard_232k flowYawRate!) ---
    p4: List[Dict[str, Any]] = []
    b4_pool = np.where(
        base_ok
        & (base_shard.gs13[:, 3] == 1)
        & ((np.abs(base_shard.act16[:, 0]) >= 0.40) | (np.abs(base_shard.act16[:, 2]) >= 0.35))
    )[0]
    if len(b4_pool) < 5:
        b4_pool = np.where(base_ok & (np.abs(base_shard.act16[:, 0]) >= 0.20))[0]
    want_base_4 = 5 if (extra_shard is not None and extra_ok is not None) else 10
    p4 += _select_spaced_from_pool(base_shard, b4_pool, need=want_base_4, used_set=used, min_gap=45, max_probes=24)

    if extra_shard is not None and extra_ok is not None and len(p4) < 10:
        e4_pool = np.where(
            extra_ok
            & (extra_shard.is_human == 0)
            & (extra_shard.has_flow_yaw == 1)
            & (np.abs(extra_shard.flow_yaw_rate) >= 0.22)
        )[0]
        if len(e4_pool) < 5:
            e4_pool = np.where(extra_ok & (extra_shard.is_human == 0) & (np.abs(extra_shard.act16[:, 0]) >= 0.40))[0]
        p4 += _select_spaced_from_pool(
            extra_shard, e4_pool, need=10 - len(p4), used_set=used, min_gap=45, max_probes=24
        )
    if len(p4) < 10:
        p4 += _select_spaced_from_pool(
            base_shard, np.where(base_ok)[0], need=10 - len(p4), used_set=used, min_gap=15, max_probes=24
        )
    cats_out["cat4_turns_intersections"] = p4[:10]

    # --- Cat 5: Close Obstacles / High Risk / Water / CamPose / On-Foot Survival ---
    p5: List[Dict[str, Any]] = []
    # Sub-quotas on base_125k: 3 high-risk/obstacle, 3 water, 2 cam_pose, 2 on_foot survival
    sub_pools = [
        (base_shard, np.where(base_ok & ((base_shard.risk05 > 0) | (base_shard.risk_soft >= 0.45)))[0], 3, 25),
        (base_shard, np.where(base_ok & ((base_shard.water > 0) | (base_shard.gs13[:, 5] > 0)))[0], 3, 25),
        (base_shard, np.where(base_ok & (base_shard.cam_pose_clip > 0))[0], 2, 25),
        (base_shard, np.where(base_ok & (base_shard.gs13[:, 4] > 0))[0], 2, 35),
    ]
    for sh, pl, q, mg in sub_pools:
        if len(p5) >= 10:
            break
        p5 += _select_spaced_from_pool(sh, pl, need=min(q, 10 - len(p5)), used_set=used, min_gap=mg, max_probes=16)

    if len(p5) < 10 and extra_shard is not None and extra_ok is not None:
        e5_pool = np.where(extra_ok & ((extra_shard.risk05 > 0) | (extra_shard.water > 0) | (extra_shard.stuck > 0)))[0]
        p5 += _select_spaced_from_pool(
            extra_shard, e5_pool, need=10 - len(p5), used_set=used, min_gap=35, max_probes=20
        )
    if len(p5) < 10:
        p5 += _select_spaced_from_pool(
            base_shard, np.where(base_ok)[0], need=10 - len(p5), used_set=used, min_gap=12, max_probes=20
        )
    cats_out["cat5_obstacles_water_surv"] = p5[:10]

    # Final safety fallback if any tiny synthetic shard had fewer than 10 per category
    all_shards = [base_shard] + ([extra_shard] if extra_shard is not None else [])
    for ck, _ in CATEGORIES:
        if len(cats_out[ck]) < ROWS_PER_SHEET:
            for sh in all_shards:
                ok_m = sh.valid_val_mask(horizon=5, max_idx=(max_extra_idx if sh is extra_shard else None))
                rem = _select_spaced_from_pool(
                    sh, np.where(ok_m)[0], need=ROWS_PER_SHEET - len(cats_out[ck]), used_set=used, min_gap=1, max_probes=30
                )
                cats_out[ck].extend(rem)
                if len(cats_out[ck]) >= ROWS_PER_SHEET:
                    break

    total_sel = sum(len(v) for v in cats_out.values())
    return {
        "schema": "v40_val50_manifest_v1",
        "total_selected": total_sel,
        "categories": cats_out,
    }


def flow_to_hsv_bgr(flow_2x18x32: np.ndarray, out_w: int, out_h: int, max_px: float = 16.0) -> np.ndarray:
    """Render normalized backward flow `[2, H, W]` as crisp OpenCV HSV colorwheel BGR image."""
    u = flow_2x18x32[0].astype(np.float32) * (SEM_W * 0.5)
    v = flow_2x18x32[1].astype(np.float32) * (SEM_H * 0.5)
    mag, ang = cv2.cartToPolar(u, v, angleInDegrees=True)
    hsv = np.zeros((flow_2x18x32.shape[1], flow_2x18x32.shape[2], 3), dtype=np.uint8)
    hsv[:, :, 0] = np.clip(ang * 0.5, 0.0, 179.0).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.clip((mag / max(1e-3, max_px)) * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def depth_to_inferno_bgr(dep_hw: np.ndarray, out_w: int = TILE_W, out_h: int = TILE_H) -> np.ndarray:
    d_u8 = np.clip(dep_hw.astype(np.float32) * 255.0, 0.0, 255.0).astype(np.uint8)
    cm = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
    return cv2.resize(cm, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def err_to_turbo_bgr(abs_err_hw: np.ndarray, scale_max: float = DIFF_SCALE_MAX, out_w: int = TILE_W, out_h: int = TILE_H) -> np.ndarray:
    e_u8 = np.clip((abs_err_hw.astype(np.float32) / max(1e-6, scale_max)) * 255.0, 0.0, 255.0).astype(np.uint8)
    cm = cv2.applyColorMap(e_u8, cv2.COLORMAP_TURBO)
    return cv2.resize(cm, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def _draw_pill(
    img_bgr: np.ndarray,
    text: str,
    x: int,
    y: int,
    fg: Tuple[int, int, int] = (245, 248, 255),
    bg: Tuple[int, int, int] = (14, 18, 24),
    alpha: float = 0.76,
    scale: float = 0.45,
    thickness: int = 1,
) -> None:
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    pad_x, pad_y = 6, 4
    x0 = max(0, x)
    y0 = max(0, y - th - pad_y)
    x1 = min(img_bgr.shape[1], x0 + tw + 2 * pad_x)
    y1 = min(img_bgr.shape[0], y + bl + pad_y)
    if x1 > x0 and y1 > y0:
        roi = img_bgr[y0:y1, x0:x1]
        overlay = np.empty_like(roi)
        overlay[:, :] = bg
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)
    cv2.putText(img_bgr, text, (x0 + pad_x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thickness, cv2.LINE_AA)


def _paste_inset(
    dst_bgr: np.ndarray,
    inset_bgr: np.ndarray,
    label: str,
    corner: str = "tr",
    border_bgr: Tuple[int, int, int] = (230, 238, 250),
) -> None:
    ih, iw = inset_bgr.shape[:2]
    H, W = dst_bgr.shape[:2]
    m = 6
    if corner == "tr":
        x0, y0 = W - iw - m, m
    elif corner == "tl":
        x0, y0 = m, m + 22
    elif corner == "br":
        x0, y0 = W - iw - m, H - ih - 32
    else:
        x0, y0 = m, H - ih - 32
    x0 = max(2, min(W - iw - 2, x0))
    y0 = max(2, min(H - ih - 2, y0))
    dst_bgr[y0 : y0 + ih, x0 : x0 + iw] = inset_bgr
    cv2.rectangle(dst_bgr, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), border_bgr, 1, cv2.LINE_AA)
    _draw_pill(dst_bgr, label, x0 + 2, y0 + 13, fg=(255, 255, 255), bg=(10, 12, 18), alpha=0.80, scale=0.36, thickness=1)


def _draw_colorbar_turbo(img_bgr: np.ndarray, scale_max: float = DIFF_SCALE_MAX) -> None:
    H, W = img_bgr.shape[:2]
    bar_w = 12
    bar_h = 160
    x0 = W - bar_w - 8
    y0 = 42
    grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    bar = cv2.applyColorMap(np.repeat(grad, bar_w, axis=1), cv2.COLORMAP_TURBO)
    img_bgr[y0 : y0 + bar_h, x0 : x0 + bar_w] = bar
    cv2.rectangle(img_bgr, (x0 - 1, y0 - 1), (x0 + bar_w, y0 + bar_h), (240, 240, 240), 1)
    _draw_pill(img_bgr, f"{scale_max:.2f}", x0 - 38, y0 + 10, scale=0.34, alpha=0.78)
    _draw_pill(img_bgr, f"{scale_max * 0.5:.2f}", x0 - 38, y0 + bar_h // 2 + 4, scale=0.34, alpha=0.78)
    _draw_pill(img_bgr, "0.00", x0 - 38, y0 + bar_h, scale=0.34, alpha=0.78)


def _render_input_tile(
    rgb_u8: np.ndarray,
    dec_z_rgb_u8: np.ndarray,
    recon_psnr: float,
    act16: np.ndarray,
    has_flow_yaw: int,
    flow_yaw_rate: float,
    has_audio: int,
    audio_feat8: np.ndarray,
) -> np.ndarray:
    """Col 2 (`2. Input`): Exact model input RGB + `Dec(z_wm)` corner inset + action/yaw/audio HUD bar."""
    tile = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    # Subtle 18x32 latent grid tick marks on outer 4px border (zero occlusion of scene!)
    for gx in range(1, WM_W):
        x = int(round(gx * TILE_W / WM_W))
        cv2.line(tile, (x, 0), (x, 4), (100, 210, 255), 1)
    for gy in range(1, WM_H):
        y = int(round(gy * TILE_H / WM_H))
        cv2.line(tile, (0, y), (4, y), (100, 210, 255), 1)

    # Top-right Dec(z_wm) pixel-manifold inset
    inset = cv2.resize(cv2.cvtColor(dec_z_rgb_u8, cv2.COLOR_RGB2BGR), (144, 81), interpolation=cv2.INTER_LINEAR)
    _paste_inset(tile, inset, f"Dec(z_wm) {recon_psnr:.1f}dB", corner="tr", border_bgr=(90, 235, 255))

    # Bottom 38px semi-transparent telemetry HUD bar
    bar_h = 38
    roi = tile[TILE_H - bar_h :, :]
    dark = np.full_like(roi, (14, 18, 24))
    cv2.addWeighted(dark, 0.82, roi, 0.18, 0.0, roi)

    lx, ly, rx, ry, r2, l2 = [float(act16[k]) for k in range(6)]
    txt1 = f"a=[LX:{lx:+.2f} LY:{ly:+.2f} R2:{r2:.2f} L2:{l2:.2f}]"
    cv2.putText(tile, txt1, (8, TILE_H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 242, 255), 1, cv2.LINE_AA)

    yaw_txt = f"flowYaw:{flow_yaw_rate:+.2f}" if has_flow_yaw else "flowYaw:N/A"
    yaw_col = (110, 255, 165) if has_flow_yaw else (150, 155, 165)
    cv2.putText(tile, yaw_txt, (8, TILE_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, yaw_col, 1, cv2.LINE_AA)

    # Steering gauge bar
    gx0, gy0, gw = 160, TILE_H - 12, 84
    cv2.rectangle(tile, (gx0, gy0), (gx0 + gw, gy0 + 6), (65, 72, 84), -1)
    mid_x = gx0 + gw // 2
    st_x = int(np.clip(mid_x + lx * (gw // 2), gx0, gx0 + gw))
    cv2.rectangle(tile, (min(mid_x, st_x), gy0), (max(mid_x, st_x), gy0 + 6), (80, 220, 255), -1)
    cv2.line(tile, (mid_x, gy0 - 1), (mid_x, gy0 + 7), (240, 240, 240), 1)

    # Audio 8D equalizer bars on bottom-right
    ax0 = TILE_W - 116
    cv2.putText(
        tile,
        "AUD8" if has_audio else "AUD0",
        (ax0 - 42, TILE_H - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (95, 230, 255) if has_audio else (120, 125, 135),
        1,
        cv2.LINE_AA,
    )
    for bi in range(AUDIO_FEAT_DIM):
        val = float(np.clip(abs(audio_feat8[bi]), 0.0, 1.0)) if has_audio else 0.0
        bh = max(2, int(round(val * 24)))
        bx = ax0 + bi * 13
        by1 = TILE_H - 6
        col = (60, 195, 255) if (has_audio and bi != 2) else ((60, 105, 255) if has_audio else (65, 70, 78))
        cv2.rectangle(tile, (bx, by1 - 24), (bx + 9, by1), (36, 40, 48), -1)
        cv2.rectangle(tile, (bx, by1 - bh), (bx + 9, by1), col, -1)
    return tile


def _compute_psnr_np(a_01: np.ndarray, b_01: np.ndarray) -> float:
    mse = float(np.mean((a_01.astype(np.float32) - b_01.astype(np.float32)) ** 2))
    return float(-10.0 * math.log10(max(mse, 1e-8)))


def _compute_depth_metrics(gt_01: np.ndarray, pred_01: np.ndarray) -> Tuple[float, float]:
    g = np.clip(gt_01.astype(np.float32), 1e-3, 1.0)
    p = np.clip(pred_01.astype(np.float32), 1e-3, 1.0)
    mae = float(np.mean(np.abs(g - p)))
    ratio = np.maximum(g / p, p / g)
    d125 = float(np.mean(ratio < 1.25) * 100.0)
    return mae, d125


def _build_history_inputs(
    shard: IOTrackedShard,
    idx: int,
    vis: Optional[VisionV3_ConvNeXtFemto],
    device: torch.device,
    allow_live_z_fallback: bool = True,
) -> Dict[str, Any]:
    """Build 8-frame causal history (`z_seq`, `a_hist`, `dt_seq`, `vm`, `depth_cue`, `nav_hint`, `aud8`, `+5f` actions)."""
    ep_s = int(shard.ep_start[idx])
    src_idxs = list(range(max(ep_s, idx - 7), idx + 1))
    pad_n = 8 - len(src_idxs)
    full_idxs = [src_idxs[0]] * pad_n + src_idxs
    vm = np.array(
        [0.0] * pad_n + [0.0 if (j != idx and int(shard.drop_mask[j]) == 1) else 1.0 for j in src_idxs],
        dtype=np.float32,
    )

    # Read cached `z_wm` if valid on disk; fallback to live Vision encode only if uncached (never crashes!).
    z_list: List[np.ndarray] = []
    z_cache_local: Dict[int, np.ndarray] = {}
    for j in full_idxs:
        if j not in z_cache_local:
            zc = shard.read_cached_z(j)
            if zc is None and allow_live_z_fallback and vis is not None:
                rgb_j = shard.read_rgb(j)
                xj = torch.from_numpy(rgb_j).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                with torch.no_grad():
                    zc = vis(xj, run_decoder=False)["z_wm"][0].float().cpu().numpy()
            if zc is None:
                zc = np.zeros((WM_CH, WM_H, WM_W), dtype=np.float32)
            z_cache_local[j] = zc
        z_list.append(z_cache_local[j])
    z_seq = np.stack(z_list, axis=0).astype(np.float32)  # [8, 64, 18, 32]

    a_hist = (
        np.stack([
            shard.act16[j - 1]
            if (j > ep_s and shard.ep_id[j - 1] == shard.ep_id[j] and shard.split_id[j - 1] == shard.split_id[j])
            else np.zeros((ACT_DIM,), dtype=np.float32)
            for j in full_idxs
        ]).astype(np.float32)
        * vm[:, None]
    )

    t_now = float(shard.ts_sec[idx])
    dt_seq = np.array([min(2.0, max(0.0, t_now - float(shard.ts_sec[j]))) for j in full_idxs], dtype=np.float32)
    if dt_seq[0] <= 1e-4 and pad_n < 7:
        dt_seq = np.array([min(2.0, max(0.0, (idx - j) * 0.04)) for j in full_idxs], dtype=np.float32)

    # 5-step future action & dt sequences
    act_fut = np.zeros((5, ACT_DIM), dtype=np.float32)
    dt_fut = np.full((5, 1), 0.04, dtype=np.float32)
    for s in range(5):
        jc = idx + s
        jn = idx + s + 1
        act_fut[s] = shard.act16[jc]
        dts = float(shard.ts_sec[jn] - shard.ts_sec[jc])
        dt_fut[s, 0] = float(np.clip(dts, 0.02, 0.35)) if dts > 1e-4 else 0.04

    dt_5f = float(shard.ts_sec[idx + 5] - shard.ts_sec[idx])
    dt_5f = float(np.clip(dt_5f, 0.04, 1.20)) if 1e-4 < dt_5f <= 1.5 else 0.20
    act_5f_mean = shard.act16[idx : idx + 5].mean(axis=0).astype(np.float32)

    nav4 = np.array([float(shard.nav_hint[idx]), float(shard.cam_pose[idx, 0]), 0.0, 0.0], dtype=np.float32)
    aud8 = shard.audio_feat8[idx].copy() if int(shard.has_audio[idx]) == 1 else np.zeros((AUDIO_FEAT_DIM,), dtype=np.float32)

    # Real z_{t+1} and z_{t+5} for Surprise & Cos5 evaluation
    z_gt_1 = shard.read_cached_z(idx + 1)
    z_gt_5 = shard.read_cached_z(idx + 5)

    return {
        "full_idxs": full_idxs,
        "z_seq": z_seq,
        "a_hist": a_hist,
        "dt_seq": dt_seq,
        "vm": vm,
        "act_fut": act_fut,
        "dt_fut": dt_fut,
        "dt_5f": dt_5f,
        "act_5f_mean": act_5f_mean,
        "nav4": nav4,
        "aud8": aud8,
        "z_gt_1": z_gt_1,
        "z_gt_5": z_gt_5,
    }


@torch.no_grad()
def run_eval_50_panel(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(args.cpu_threads)))

    base_shard = IOTrackedShard("base_125k", args.cache_dir, has_real_depth_teacher=True)
    extra_shard: Optional[IOTrackedShard] = None
    if args.extra_shard_dir and os.path.isdir(args.extra_shard_dir):
        extra_shard = IOTrackedShard("shard_232k", args.extra_shard_dir, has_real_depth_teacher=False)
    shards_by_name: Dict[str, IOTrackedShard] = {base_shard.name: base_shard}
    if extra_shard is not None:
        shards_by_name[extra_shard.name] = extra_shard

    # Load or create locked 50-frame manifest
    manifest_path = args.manifest if (args.manifest and os.path.isfile(args.manifest)) else os.path.join(args.out_dir, "v40_val50_manifest.json")
    if args.manifest and os.path.isfile(args.manifest):
        with open(args.manifest, "r") as f:
            manifest = json.load(f)
    else:
        manifest = select_val50_manifest(base_shard, extra_shard, max_extra_idx=args.max_extra_idx)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    # Load frozen VisionV31 (+ SharedLatentDecoderV3)
    vis: Optional[VisionV3_ConvNeXtFemto] = None
    shared_decoder: nn.Module
    if args.vision_ckpt and os.path.isfile(args.vision_ckpt):
        vis = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
        ck_v = torch.load(args.vision_ckpt, map_location=device, weights_only=False)
        sd_v = ck_v["model"] if isinstance(ck_v, dict) and "model" in ck_v else ck_v
        vis.load_state_dict(sd_v, strict=True)
        shared_decoder = vis.shared_decoder.to(device).eval()
    else:
        if not args.allow_untrained_vision:
            raise FileNotFoundError(f"Vision checkpoint not found: {args.vision_ckpt}")
        vis = VisionV3_ConvNeXtFemto(pretrained=False).to(device).eval()
        shared_decoder = vis.shared_decoder.to(device).eval()

    # Load optional Pre-V4.0 WM_V33 (stage2a_baseline) OR trained WorldModelV40 (v40_worldmodel)
    wm_v33: Optional[WorldModelV33_FlowWarp_PhysRisk] = None
    wm_v40: Optional[WorldModelV40_CausalFlow_ActionChunk] = None
    wm_label = "none"

    if args.mode == "stage2a_baseline":
        if args.v33_wm_ckpt and os.path.isfile(args.v33_wm_ckpt):
            wm_v33 = WorldModelV33_FlowWarp_PhysRisk().to(device).eval()
            ck33 = torch.load(args.v33_wm_ckpt, map_location=device, weights_only=False)
            sd33 = ck33["model"] if isinstance(ck33, dict) and "model" in ck33 else ck33
            wm_v33.load_state_dict(sd33, strict=True)
            wm_label = f"wm_v33_best (ep={ck33.get('epoch', '?')})"
    elif args.mode == "v40_worldmodel":
        if args.wm_ckpt and os.path.isfile(args.wm_ckpt):
            ck40 = torch.load(args.wm_ckpt, map_location=device, weights_only=False)
            acfg = ck40.get("arch_config") or {"arch_preset": ck40.get("arch_preset", DEFAULT_ARCH_PRESET)}
            wm_v40 = WorldModelV40_CausalFlow_ActionChunk.from_arch_config(acfg).to(device).eval()
            wm_v40.load_state_dict(ck40.get("model") or ck40.get("model_state_dict"), strict=True)
            wm_label = f"wm_v40[{acfg.get('arch_preset', '?')}] (ep={ck40.get('epoch', '?')})"
        elif args.allow_untrained_vision:
            wm_v40 = WorldModelV40_CausalFlow_ActionChunk(arch_preset=DEFAULT_ARCH_PRESET).to(device).eval()
            wm_label = f"wm_v40[{DEFAULT_ARCH_PRESET}] (untrained_selftest)"
        else:
            raise FileNotFoundError(f"--mode v40_worldmodel requires --wm-ckpt <path.pt>, got: {args.wm_ckpt}")

    all_frame_records: List[Dict[str, Any]] = []
    sheet_paths: Dict[str, str] = {}
    cat_summaries: Dict[str, Dict[str, Any]] = {}

    for cat_idx, (cat_key, cat_title) in enumerate(CATEGORIES, start=1):
        items = manifest["categories"].get(cat_key, [])
        if len(items) != ROWS_PER_SHEET:
            raise RuntimeError(f"Category {cat_key} expected {ROWS_PER_SHEET} frames, got {len(items)}")

        canvas = np.zeros((SHEET_H, SHEET_W, 3), dtype=np.uint8)
        canvas[:BANNER_H, :] = (18, 22, 30)

        cat_depth_maes: List[float] = []
        cat_depth_d125s: List[float] = []
        cat_recon_psnrs: List[float] = []
        cat_cos5s: List[float] = []
        cat_surp1s: List[float] = []
        cat_rgb_l1s: List[float] = []
        cat_flow_epes: List[float] = []
        cat_opp_divs: List[float] = []

        for row_i, entry in enumerate(items):
            sh = shards_by_name[entry["shard"]]
            idx = int(entry["idx"])
            assert int(sh.split_id[idx]) == 1, f"LEAK: selected frame {sh.name}[{idx}] has split_id={sh.split_id[idx]} != 1!"

            rgb_u8 = sh.read_rgb(idx)
            rgb_144_01 = cv2.resize(rgb_u8, (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

            # Run frozen VisionV31 on native RGB (512x288)
            x_t = torch.from_numpy(rgb_u8).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            vo = vis(x_t, run_decoder=True)
            z_now_t = vo["z_wm"].float()  # [1, 64, 18, 32]
            pred_dep_144 = vo["depth"][0, 0].float().cpu().numpy().clip(0.0, 1.0)  # [144, 256]
            dec_now_01 = vo["recon"][0].float().cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0)  # [144, 256, 3]
            dec_now_u8 = (dec_now_01 * 255.0).round().astype(np.uint8)
            recon_psnr = _compute_psnr_np(rgb_144_01, dec_now_01)
            cat_recon_psnrs.append(recon_psnr)

            # Build history & run WM_V33 (stage2a_baseline) or WM_V40 (v40_worldmodel)
            hist = _build_history_inputs(sh, idx, vis, device, allow_live_z_fallback=True)
            z_seq_np = hist["z_seq"].copy()
            z_seq_np[-1] = z_now_t[0].cpu().numpy()

            z_gt_1_np = hist["z_gt_1"]
            z_gt_5_np = hist["z_gt_5"]
            # If future RGB is needed (shard_232k baseline or v40_worldmodel mode), read exact `idx+5` frame
            need_fut_rgb = (args.mode == "v40_worldmodel") or (not sh.has_real_depth_teacher)
            rgb_fut5_u8 = sh.read_rgb(idx + 5) if need_fut_rgb else None
            rgb_fut5_144_01 = (
                cv2.resize(rgb_fut5_u8, (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                if rgb_fut5_u8 is not None
                else None
            )
            if z_gt_5_np is None and rgb_fut5_u8 is not None:
                xf5 = torch.from_numpy(rgb_fut5_u8).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                z_gt_5_np = vis(xf5, run_decoder=False)["z_wm"][0].float().cpu().numpy()

            # Compute WM prediction (`+1f` surprise & `+5f` dream/flow)
            z_pred_1_np: Optional[np.ndarray] = None
            z_pred_5_np: Optional[np.ndarray] = None
            flow_pred_5_np: Optional[np.ndarray] = None
            dec_pred_5_01: Optional[np.ndarray] = None
            dec_opp_5_u8: Optional[np.ndarray] = None
            opp_div_5: Optional[float] = None

            z_seq_t = torch.from_numpy(z_seq_np).unsqueeze(0).to(device)
            a_hist_t = torch.from_numpy(hist["a_hist"]).unsqueeze(0).to(device)
            dt_seq_t = torch.from_numpy(hist["dt_seq"]).unsqueeze(0).to(device)
            vm_t = torch.from_numpy(hist["vm"]).unsqueeze(0).to(device)
            nav4_t = torch.from_numpy(hist["nav4"]).unsqueeze(0).to(device)
            aud8_t = torch.from_numpy(hist["aud8"]).unsqueeze(0).to(device)
            act_fut_t = torch.from_numpy(hist["act_fut"]).unsqueeze(0).to(device)
            dt_fut_t = torch.from_numpy(hist["dt_fut"]).unsqueeze(0).to(device)

            if args.mode == "v40_worldmodel" and wm_v40 is not None:
                ro = wm_v40.rollout_closed_loop(
                    z_seq_t, a_hist_t, dt_seq_t, vm_t, act_fut_t, dt_fut_t, audio_feat8=aud8_t, rollout_noise_std=0.0
                )
                act_opp_t = flip_action_horizontal(act_fut_t)
                if float(act_fut_t[:, :, 0].mean().abs().item()) < 0.15:
                    act_opp_t[:, :, 0] = -0.85
                    act_opp_t[:, :, 4] = act_opp_t[:, :, 4].clamp(min=0.55)
                ro_opp = wm_v40.rollout_closed_loop(
                    z_seq_t, a_hist_t, dt_seq_t, vm_t, act_opp_t, dt_fut_t, audio_feat8=aud8_t, rollout_noise_std=0.0
                )
                z_pred_1_np = ro["z_preds"][0, 0].float().cpu().numpy()
                z_pred_5_t = ro["z_preds"][0, 4:5].float()
                z_pred_5_np = z_pred_5_t[0].cpu().numpy()
                flow_pred_5_np = ro["flows"][0, 4].float().cpu().numpy()
                dec_pred_5_01 = shared_decoder(z_pred_5_t)[0].float().cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0)
                z_opp_5_t = ro_opp["z_preds"][0, 4:5].float()
                dec_opp_5_u8 = (
                    (shared_decoder(z_opp_5_t)[0].float().cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0) * 255.0)
                    .round()
                    .astype(np.uint8)
                )
                opp_div_5 = float((z_pred_5_t - z_opp_5_t).abs().mean().item())
                cat_opp_divs.append(opp_div_5)
            elif wm_v33 is not None:
                rc, rs = compute_continuous_rope(dt_seq_t, head_dim=64)
                intent_z = torch.zeros((1, INTENT_DIM), device=device, dtype=torch.float32)
                mem_s = torch.zeros((1, OBJ_MEM_SLOTS, OBJ_MEM_DIM), device=device, dtype=torch.float32)
                mem_m = torch.zeros((1, OBJ_MEM_SLOTS), device=device, dtype=torch.float32)
                if sh.student_u3 is not None:
                    j_prev = hist["full_idxs"][-2]
                    u3_now = sh.student_u3[idx]
                    u3_prev = sh.student_u3[j_prev]
                    dc6 = assemble_depth_cue_6d(u3_now, u3_prev, float(hist["dt_seq"][-2]) or 0.04, has_prev=(hist["vm"][-2] > 0.5))
                else:
                    u3_now = compute_depth_cue_3band_np(pred_dep_144)
                    dc6 = assemble_depth_cue_6d(u3_now, u3_now, 0.04, has_prev=False)
                dc6_t = torch.from_numpy(dc6).unsqueeze(0).to(device)
                a1_t = act_fut_t[:, 0, :]
                dt1_t = dt_fut_t[:, 0, :]
                out33 = wm_v33(
                    z_seq_t, a_hist_t, dt_seq_t, rc, rs, vm_t, intent_z, nav4_t, dt1_t, mem_s, mem_m,
                    depth_cue=dc6_t, a_exec=a1_t, return_aux=True,
                )
                z_pred_1_np = out33["z_next_pred"][0].float().cpu().numpy()
                a5_t = torch.from_numpy(hist["act_5f_mean"]).unsqueeze(0).to(device)
                dt5_t = torch.tensor([[hist["dt_5f"]]], device=device, dtype=torch.float32)
                fl5_t, zp5_t = wm_v33.predict_future_flow_and_z(
                    out33["h_now"], z_seq_t[:, -1], out33["z_vel"], nav4_t, a5_t, dt5_t
                )
                z_pred_5_np = zp5_t[0].float().cpu().numpy()
                flow_pred_5_np = fl5_t[0].float().cpu().numpy()
                dec_pred_5_01 = shared_decoder(zp5_t.float())[0].float().cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0)

            # Quantitative dynamics metrics (Cos5, Surprise 1f, Flow EPE)
            cos5: Optional[float] = None
            surp1: Optional[float] = None
            flow_epe_px: Optional[float] = None
            if z_pred_5_np is not None and z_gt_5_np is not None:
                a_f = z_pred_5_np.reshape(-1)
                b_f = z_gt_5_np.reshape(-1)
                cos5 = float(np.dot(a_f, b_f) / (np.linalg.norm(a_f) * np.linalg.norm(b_f) + 1e-8))
                cat_cos5s.append(cos5)
            if z_pred_1_np is not None and z_gt_1_np is not None:
                diff1 = z_pred_1_np - z_gt_1_np
                surp1 = float(math.sqrt(float(np.mean(diff1 * diff1)) + 1e-12))
                cat_surp1s.append(surp1)

            has_dis_gt = bool(sh.flow_mm is not None and sh.flow_val_mm is not None and int(sh.flow_val_mm[idx, 1]) == 1)
            dis_flow_5_gt = np.asarray(sh.flow_mm[idx, 1], dtype=np.float32) if has_dis_gt else None
            if has_dis_gt and dis_flow_5_gt is not None and flow_pred_5_np is not None:
                du = (flow_pred_5_np[0] - dis_flow_5_gt[0]) * (SEM_W * 0.5)
                dv = (flow_pred_5_np[1] - dis_flow_5_gt[1]) * (SEM_H * 0.5)
                flow_epe_px = float(np.mean(np.sqrt(du * du + dv * dv + 1e-12)))
                cat_flow_epes.append(flow_epe_px)

            # ==================== RENDER THE 5 NATIVE 512x288 COLUMNS ====================
            # Col 1: 1. Image (Native 512x288 RGB)
            col1 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            src_tag = "HUMAN" if int(sh.is_human[idx]) == 1 else "AI"
            tag_bg = (18, 72, 42) if src_tag == "HUMAN" else (24, 34, 52)
            _draw_pill(
                col1,
                f"#{row_i + 1:02d} | {sh.name} ep={int(sh.ep_id[idx])} idx={idx} | {src_tag} VAL",
                8,
                22,
                fg=(245, 250, 255),
                bg=tag_bg,
                alpha=0.82,
                scale=0.43,
            )

            # Col 2: 2. Input (Normalized input + Dec(z_wm) inset + Action/Yaw/Audio HUD)
            col2 = _render_input_tile(
                rgb_u8=rgb_u8,
                dec_z_rgb_u8=dec_now_u8,
                recon_psnr=recon_psnr,
                act16=sh.act16[idx],
                has_flow_yaw=int(sh.has_flow_yaw[idx]),
                flow_yaw_rate=float(sh.flow_yaw_rate[idx]),
                has_audio=int(sh.has_audio[idx]),
                audio_feat8=sh.audio_feat8[idx],
            )

            # Col 3, 4, 5 depend honestly on mode & genuine Teacher availability (ZERO self-comparison!)
            row_eval_type = ""
            depth_mae: Optional[float] = None
            depth_d125: Optional[float] = None
            rgb_l1: Optional[float] = None

            if args.mode == "stage2a_baseline" and sh.has_real_depth_teacher and sh.dep_mm is not None:
                # Genuine DepthAnythingV2 Teacher-L vs Frozen VisionV31 Student Depth!
                row_eval_type = "teacher_l_depth"
                gt_dep_144 = np.asarray(sh.dep_mm[idx], dtype=np.float32).clip(0.0, 1.0)
                depth_mae, depth_d125 = _compute_depth_metrics(gt_dep_144, pred_dep_144)
                cat_depth_maes.append(depth_mae)
                cat_depth_d125s.append(depth_d125)
                gt_u3 = compute_depth_cue_3band_np(gt_dep_144)

                # Col 3: Golden = DepthAnythingV2 Teacher-L (INFERNO) + DIS Flow GT HSV inset
                col3 = depth_to_inferno_bgr(gt_dep_144)
                if has_dis_gt and dis_flow_5_gt is not None:
                    fl_ins = flow_to_hsv_bgr(dis_flow_5_gt, 144, 81)
                    _paste_inset(col3, fl_ins, "DIS Flow +5f GT", corner="tr", border_bgr=(90, 255, 160))
                _draw_pill(
                    col3,
                    f"Teacher-L Depth | uL={gt_u3[0]:.2f} uC={gt_u3[1]:.2f} uR={gt_u3[2]:.2f}",
                    8,
                    TILE_H - 10,
                    fg=(255, 240, 190),
                    scale=0.41,
                )

                # Col 4: Output = Frozen VisionV31 Depth (INFERNO) + WM_V33 +5f inset (or Dec(z_wm))
                col4 = depth_to_inferno_bgr(pred_dep_144)
                if dec_pred_5_01 is not None:
                    w_ins = cv2.resize(
                        cv2.cvtColor((dec_pred_5_01 * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR),
                        (144, 81),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    lbl_w = f"V3.3 +5f cos={cos5:.2f}" if cos5 is not None else "V3.3 +5f"
                    _paste_inset(col4, w_ins, lbl_w, corner="tr", border_bgr=(110, 225, 255))
                _draw_pill(
                    col4,
                    f"VisionV31 Depth | Recon PSNR={recon_psnr:.1f}dB",
                    8,
                    TILE_H - 10,
                    fg=(175, 245, 255),
                    scale=0.41,
                )

                # Col 5: Diff = |Teacher-L - VisionV31| TURBO (0..0.25) + colorbar + metrics
                abs_err = np.abs(gt_dep_144 - pred_dep_144)
                col5 = err_to_turbo_bgr(abs_err, scale_max=DIFF_SCALE_MAX)
                _draw_colorbar_turbo(col5, scale_max=DIFF_SCALE_MAX)
                m_str = f"MAE={depth_mae:.3f} d<1.25={depth_d125:.1f}% PSNR={recon_psnr:.1f}dB"
                if cos5 is not None:
                    m_str += f" C5={cos5:.2f}"
                _draw_pill(col5, m_str, 8, TILE_H - 10, fg=(255, 255, 255), bg=(10, 14, 22), alpha=0.84, scale=0.39)
            else:
                # Genuine Future RGB (+5f) vs WorldModel Prediction (WM_V33 baseline on shard_232k OR WM_V40!)
                assert rgb_fut5_u8 is not None and rgb_fut5_144_01 is not None
                row_eval_type = "v40_rollout_5f" if args.mode == "v40_worldmodel" else "v33_baseline_5f"

                # Col 3: Golden = Real Future RGB_{t+5} + DIS Flow GT (or VisionV31 Depth ref inset)
                col3 = cv2.cvtColor(rgb_fut5_u8, cv2.COLOR_RGB2BGR)
                if has_dis_gt and dis_flow_5_gt is not None:
                    fl_ins = flow_to_hsv_bgr(dis_flow_5_gt, 144, 81)
                    _paste_inset(col3, fl_ins, "DIS Flow +5f GT", corner="tr", border_bgr=(90, 255, 160))
                else:
                    dep_ins = depth_to_inferno_bgr(pred_dep_144, out_w=144, out_h=81)
                    _paste_inset(col3, dep_ins, "VisionV31 Depth", corner="tr", border_bgr=(255, 195, 95))
                _draw_pill(
                    col3,
                    f"GT Real Future +5f (dt={hist['dt_5f']:.2f}s)",
                    8,
                    TILE_H - 10,
                    fg=(165, 255, 195),
                    scale=0.41,
                )

                # Col 4: Output = Predicted Dec(z_hat_{+5}) + Pred Flow HSV inset (+ Opp-Act inset in V4.0!)
                pred_rgb_144 = dec_pred_5_01 if dec_pred_5_01 is not None else dec_now_01
                col4 = cv2.resize(
                    cv2.cvtColor((pred_rgb_144 * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR),
                    (TILE_W, TILE_H),
                    interpolation=cv2.INTER_CUBIC,
                )
                if flow_pred_5_np is not None:
                    pfl_ins = flow_to_hsv_bgr(flow_pred_5_np, 144, 81)
                    _paste_inset(col4, pfl_ins, "Pred Flow +5f", corner="tr", border_bgr=(110, 225, 255))
                if dec_opp_5_u8 is not None and opp_div_5 is not None:
                    opp_ins = cv2.resize(cv2.cvtColor(dec_opp_5_u8, cv2.COLOR_RGB2BGR), (128, 72), interpolation=cv2.INTER_LINEAR)
                    _paste_inset(col4, opp_ins, f"Opp -a div={opp_div_5:.2f}", corner="tl", border_bgr=(255, 175, 90))
                out_tag = "V4.0 Self-Dream +5f" if args.mode == "v40_worldmodel" else "Pre-V4.0 WM_V33 +5f"
                _draw_pill(col4, f"{out_tag} | PSNR={recon_psnr:.1f}dB", 8, TILE_H - 10, fg=(175, 245, 255), scale=0.41)

                # Col 5: Diff = |Real_{t+5} - Pred_{t+5}| mean channel abs error TURBO (0..0.25) + colorbar
                abs_err = np.mean(np.abs(rgb_fut5_144_01 - pred_rgb_144), axis=2)  # [144, 256]
                rgb_l1 = float(np.mean(abs_err))
                cat_rgb_l1s.append(rgb_l1)
                col5 = err_to_turbo_bgr(abs_err, scale_max=DIFF_SCALE_MAX)
                _draw_colorbar_turbo(col5, scale_max=DIFF_SCALE_MAX)
                parts = [f"L1={rgb_l1:.3f}"]
                if cos5 is not None:
                    parts.append(f"Cos5={cos5:.3f}")
                if surp1 is not None:
                    parts.append(f"Surp={surp1:.2f}")
                if flow_epe_px is not None:
                    parts.append(f"EPE={flow_epe_px:.1f}px")
                elif opp_div_5 is not None:
                    parts.append(f"Opp={opp_div_5:.2f}")
                else:
                    parts.append(f"PSNR={recon_psnr:.1f}dB")
                _draw_pill(col5, " ".join(parts), 8, TILE_H - 10, fg=(255, 255, 255), bg=(10, 14, 22), alpha=0.84, scale=0.39)

            # Stitch 5 native 512x288 tiles into row `row_i`
            y0 = BANNER_H + row_i * TILE_H
            for ci, tile in enumerate((col1, col2, col3, col4, col5)):
                x0 = ci * TILE_W
                canvas[y0 : y0 + TILE_H, x0 : x0 + TILE_W] = tile
                cv2.rectangle(canvas, (x0, y0), (x0 + TILE_W - 1, y0 + TILE_H - 1), (42, 48, 60), 1)

            all_frame_records.append({
                "category": cat_key,
                "row": row_i + 1,
                "shard": sh.name,
                "idx": idx,
                "ep_id": int(sh.ep_id[idx]),
                "split_id": int(sh.split_id[idx]),
                "is_human_demo": int(sh.is_human[idx]),
                "has_flow_yaw": int(sh.has_flow_yaw[idx]),
                "flow_yaw_rate": round(float(sh.flow_yaw_rate[idx]), 4),
                "has_audio": int(sh.has_audio[idx]),
                "eval_type": row_eval_type,
                "recon_psnr_db": round(recon_psnr, 2),
                "depth_mae": round(depth_mae, 4) if depth_mae is not None else None,
                "depth_d125_pct": round(depth_d125, 2) if depth_d125 is not None else None,
                "rgb_l1_5f": round(rgb_l1, 4) if rgb_l1 is not None else None,
                "cos_5f": round(cos5, 4) if cos5 is not None else None,
                "surprise_1f_l2": round(surp1, 4) if surp1 is not None else None,
                "flow_epe_5f_px": round(flow_epe_px, 3) if flow_epe_px is not None else None,
                "opp_div_5f": round(opp_div_5, 4) if opp_div_5 is not None else None,
            })

        # ==================== TOP BANNER (96 px) ====================
        cv2.putText(
            canvas,
            f"V4.0 VAL-50 NATIVE-RES AUDIT ({SHEET_W}x{SHEET_H}) | {cat_title}",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (238, 245, 255),
            2,
            cv2.LINE_AA,
        )
        stat_bits = [f"Mode: {args.mode}", f"WM: {wm_label}", f"Recon PSNR={np.mean(cat_recon_psnrs):.2f}dB"]
        if cat_depth_maes:
            stat_bits.append(f"Teacher-L Depth MAE={np.mean(cat_depth_maes):.4f} (d<1.25={np.mean(cat_depth_d125s):.1f}%)")
        if cat_rgb_l1s:
            stat_bits.append(f"+5f RGB L1={np.mean(cat_rgb_l1s):.4f}")
        if cat_cos5s:
            stat_bits.append(f"+5f Cos={np.mean(cat_cos5s):.3f}")
        if cat_surp1s:
            stat_bits.append(f"Surp1={np.mean(cat_surp1s):.3f}")
        if cat_flow_epes:
            stat_bits.append(f"FlowEPE5={np.mean(cat_flow_epes):.2f}px")
        if cat_opp_divs:
            stat_bits.append(f"OppDiv5={np.mean(cat_opp_divs):.3f}")
        cv2.putText(
            canvas,
            "  |  ".join(stat_bits),
            (18, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (145, 225, 255),
            1,
            cv2.LINE_AA,
        )

        # Column header strip (`y=66..95`)
        canvas[66:BANNER_H, :] = (28, 34, 46)
        cv2.line(canvas, (0, 66), (SHEET_W, 66), (70, 82, 104), 1)
        col_headers = [
            "1. IMAGE (Native 512x288 RGB)",
            "2. INPUT (Model Tensor + Action/Yaw/Audio HUD)",
            "3. GOLDEN (Teacher-L Depth+DIS / Real +5f GT)" if args.mode == "stage2a_baseline" else "3. GOLDEN (Real +5f RGB + DIS Flow GT)",
            "4. OUTPUT (VisionV31 Depth / WM_V33 +5f)" if args.mode == "stage2a_baseline" else "4. OUTPUT (V4.0 Dream +5f + Pred Flow + Opp -a)",
            "5. DIFF (|Golden - Output| TURBO 0..0.25 + Metrics)",
        ]
        for ci, ch_txt in enumerate(col_headers):
            cx = ci * TILE_W
            cv2.line(canvas, (cx, 66), (cx, BANNER_H), (70, 82, 104), 1)
            cv2.putText(canvas, ch_txt, (cx + 12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (245, 248, 255), 1, cv2.LINE_AA)

        out_jpg = os.path.join(args.out_dir, f"v40_val50_{cat_key}.jpg")
        cv2.imwrite(out_jpg, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
        sheet_paths[cat_key] = out_jpg

        cat_summaries[cat_key] = {
            "title": cat_title,
            "sheet_path": out_jpg,
            "sheet_shape": [SHEET_H, SHEET_W, 3],
            "file_bytes": os.path.getsize(out_jpg),
            "num_frames": len(items),
            "mean_recon_psnr_db": round(float(np.mean(cat_recon_psnrs)), 2),
            "mean_depth_mae": round(float(np.mean(cat_depth_maes)), 4) if cat_depth_maes else None,
            "mean_depth_d125_pct": round(float(np.mean(cat_depth_d125s)), 2) if cat_depth_d125s else None,
            "mean_rgb_l1_5f": round(float(np.mean(cat_rgb_l1s)), 4) if cat_rgb_l1s else None,
            "mean_cos_5f": round(float(np.mean(cat_cos5s)), 4) if cat_cos5s else None,
            "mean_surprise_1f_l2": round(float(np.mean(cat_surp1s)), 4) if cat_surp1s else None,
            "mean_flow_epe_5f_px": round(float(np.mean(cat_flow_epes)), 3) if cat_flow_epes else None,
            "mean_opp_div_5f": round(float(np.mean(cat_opp_divs)), 4) if cat_opp_divs else None,
        }

    total_rgb_bytes = sum(sh.rgb_bytes_read for sh in shards_by_name.values())
    total_rgb_mb = total_rgb_bytes / (1024.0 * 1024.0)
    unique_pairs = {(r["shard"], r["idx"]) for r in all_frame_records}
    all_val_only = all(r["split_id"] == 1 for r in all_frame_records)

    all_d_mae = [r["depth_mae"] for r in all_frame_records if r["depth_mae"] is not None]
    all_d_125 = [r["depth_d125_pct"] for r in all_frame_records if r["depth_d125_pct"] is not None]
    all_psnr = [r["recon_psnr_db"] for r in all_frame_records]
    all_cos5 = [r["cos_5f"] for r in all_frame_records if r["cos_5f"] is not None]
    all_surp1 = [r["surprise_1f_l2"] for r in all_frame_records if r["surprise_1f_l2"] is not None]
    all_rl1 = [r["rgb_l1_5f"] for r in all_frame_records if r["rgb_l1_5f"] is not None]
    all_epe = [r["flow_epe_5f_px"] for r in all_frame_records if r["flow_epe_5f_px"] is not None]
    all_opp = [r["opp_div_5f"] for r in all_frame_records if r["opp_div_5f"] is not None]

    summary = {
        "schema": "v40_val50_summary_v1",
        "mode": args.mode,
        "device": str(device),
        "gpu_vram_mb": 0.0 if device.type == "cpu" else round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2),
        "wm_label": wm_label,
        "elapsed_sec": round(time.time() - t0, 2),
        "tile_resolution": [TILE_W, TILE_H],
        "sheet_resolution": [SHEET_W, SHEET_H],
        "total_frames": len(all_frame_records),
        "unique_frames": len(unique_pairs),
        "all_split_id_eq_1": all_val_only,
        "human_frames_count": sum(r["is_human_demo"] for r in all_frame_records),
        "flow_yaw_labeled_count": sum(r["has_flow_yaw"] for r in all_frame_records),
        "audio_labeled_count": sum(r["has_audio"] for r in all_frame_records),
        "rgb_disk_io_bytes": int(total_rgb_bytes),
        "rgb_disk_io_mb": round(total_rgb_mb, 2),
        "per_shard_rgb_io": {
            n: {
                "mb": round(sh.rgb_bytes_read / (1024.0 * 1024.0), 2),
                "full_reads": sh.rgb_full_reads,
                "probe_reads": sh.rgb_probe_reads,
            }
            for n, sh in shards_by_name.items()
        },
        "overall_metrics": {
            "mean_recon_psnr_db": round(float(np.mean(all_psnr)), 2),
            "depth_teacher_frames": len(all_d_mae),
            "mean_depth_mae": round(float(np.mean(all_d_mae)), 4) if all_d_mae else None,
            "mean_depth_d125_pct": round(float(np.mean(all_d_125)), 2) if all_d_125 else None,
            "mean_rgb_l1_5f": round(float(np.mean(all_rl1)), 4) if all_rl1 else None,
            "mean_cos_5f": round(float(np.mean(all_cos5)), 4) if all_cos5 else None,
            "mean_surprise_1f_l2": round(float(np.mean(all_surp1)), 4) if all_surp1 else None,
            "mean_flow_epe_5f_px": round(float(np.mean(all_epe)), 3) if all_epe else None,
            "mean_opp_div_5f": round(float(np.mean(all_opp)), 4) if all_opp else None,
        },
        "categories": cat_summaries,
        "manifest_path": manifest_path,
        "frames": all_frame_records,
    }

    summary_path = os.path.join(args.out_dir, "v40_val50_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=2), flush=True)
    return summary


def _make_synthetic_shard(folder: str, n: int, ep_base: int, is_base: bool) -> None:
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(ep_base)
    mm = np.memmap(os.path.join(folder, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="w+", shape=(n, IMG_H, IMG_W, 3))
    ep_id = np.zeros((n,), dtype=np.int32)
    split_id = np.ones((n,), dtype=np.uint8)
    gs13 = np.zeros((n, 13), dtype=np.uint8)
    act16 = np.zeros((n, ACT_DIM), dtype=np.float32)
    risk05 = np.zeros((n,), dtype=np.uint8)
    water = np.zeros((n,), dtype=np.uint8)
    cam_clip = np.zeros((n,), dtype=np.uint8)
    is_human = np.zeros((n,), dtype=np.uint8)
    has_audio = np.zeros((n,), dtype=np.uint8)
    audio8 = np.zeros((n, AUDIO_FEAT_DIM), dtype=np.float32)
    has_yaw = np.zeros((n,), dtype=np.uint8)
    yaw_rate = np.zeros((n,), dtype=np.float32)

    eps = 4
    per_ep = n // eps
    for i in range(n):
        e = min(eps - 1, i // per_ep)
        loc = i - e * per_ep
        ep_id[i] = ep_base + e
        is_night = (e == 1)
        gs13[i, 3] = 1 if e != 3 else 0
        gs13[i, 4] = 1 if e == 3 else 0
        act16[i, 0] = 0.65 * math.sin(loc * 0.25)
        act16[i, 4] = 0.7
        if e == 2:
            risk05[i] = 1 if (loc % 3 == 0) else 0
            water[i] = 1 if (loc % 3 == 1) else 0
            cam_clip[i] = 1 if (loc % 3 == 2) else 0
        if not is_base:
            is_human[i] = 1 if e < 2 else 0
            has_audio[i] = 1
            audio8[i] = np.clip(rng.uniform(0.1, 0.85, size=AUDIO_FEAT_DIM), 0.0, 1.0)
            has_yaw[i] = 1 if e >= 2 else 0
            yaw_rate[i] = float(0.6 * math.cos(loc * 0.2))

        img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        if is_night:
            img[:120, :] = (22, 26, 44)
            img[120:, :] = (36, 40, 48)
            img[130:170, (loc * 7) % 440 : (loc * 7) % 440 + 48] = (235, 220, 150)
        else:
            img[:120, :] = (145, 185, 230)
            img[120:, :] = (92, 96, 102)
            img[110:210, (loc * 9) % 420 : (loc * 9) % 420 + 60] = (195, 110, 85)
        img = np.clip(img.astype(np.int16) + rng.integers(-8, 9, size=img.shape), 0, 255).astype(np.uint8)
        mm[i] = img
    mm.flush()

    if is_base:
        dep_mm = np.memmap(os.path.join(folder, "teacher_depth_144x256.f16"), dtype=np.float16, mode="w+", shape=(n, SEM_H, SEM_W))
        yy = np.linspace(0.08, 0.92, SEM_H, dtype=np.float32).reshape(1, SEM_H, 1)
        dep_mm[:] = np.broadcast_to(yy, (n, SEM_H, SEM_W)).astype(np.float16)
        dep_mm.flush()

        fl_mm = np.memmap(os.path.join(folder, "dis_flow_gt_v33.f16"), dtype=np.float16, mode="w+", shape=(n, 3, 2, WM_H, WM_W))
        fl_mm[:, :, 0] = 0.04
        fl_mm[:, :, 1] = -0.02
        fl_mm.flush()
        fv_mm = np.memmap(os.path.join(folder, "dis_flow_gt_v33_valid.u8"), dtype=np.uint8, mode="w+", shape=(n, 3))
        fv_mm[:] = 1
        fv_mm.flush()

    z_mm = np.memmap(os.path.join(folder, "z_wm_v3_64x18x32.f16"), dtype=np.float16, mode="w+", shape=(n, WM_CH, WM_H, WM_W))
    z_mm[:] = rng.normal(0.0, 0.5, size=(n, WM_CH, WM_H, WM_W)).astype(np.float16)
    z_mm.flush()

    np.savez_compressed(
        os.path.join(folder, "v40_meta.npz"),
        total_n=np.int64(n),
        ep_id=ep_id,
        split_id=split_id,
        ts_sec=np.arange(n, dtype=np.float32) * 0.04,
        act16=act16,
        game_state13=gs13,
        drop_frame_mask=np.zeros((n,), dtype=np.uint8),
        risk_05s=risk05,
        risk_score_clean=risk05.astype(np.float32),
        is_water_scene=water,
        is_cam_pose_clip=cam_clip,
        cam_pose=np.zeros((n, 3), dtype=np.float32),
        nav_hint=np.zeros((n,), dtype=np.float32),
        stuck_flag=np.zeros((n,), dtype=np.uint8),
        is_human_demo=is_human,
        has_audio=has_audio,
        audio_feat8=audio8,
        has_flow_yaw=has_yaw,
        flow_yaw_rate=yaw_rate,
    )


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="v40_val50_selftest_") as td:
        bdir = os.path.join(td, "base")
        edir = os.path.join(td, "extra")
        out_a = os.path.join(td, "out_stage2a")
        out_b = os.path.join(td, "out_v40")
        _make_synthetic_shard(bdir, n=120, ep_base=10, is_base=True)
        _make_synthetic_shard(edir, n=120, ep_base=90, is_base=False)

        # Save a tiny synthetic WM_V33 checkpoint to verify pre-V4.0 baseline path too
        v33_p = os.path.join(td, "wm_v33_synth.pt")
        torch.save({"epoch": 2, "model": WorldModelV33_FlowWarp_PhysRisk().state_dict()}, v33_p)

        ns_a = argparse.Namespace(
            mode="stage2a_baseline",
            cache_dir=bdir,
            extra_shard_dir=edir,
            vision_ckpt="",
            v33_wm_ckpt=v33_p,
            wm_ckpt="",
            manifest="",
            out_dir=out_a,
            device="cpu",
            cpu_threads=2,
            max_extra_idx=None,
            jpeg_quality=95,
            allow_untrained_vision=True,
        )
        res_a = run_eval_50_panel(ns_a)
        assert res_a["total_frames"] == 50 and res_a["unique_frames"] == 50
        assert res_a["all_split_id_eq_1"] is True
        assert res_a["gpu_vram_mb"] == 0.0
        assert res_a["rgb_disk_io_mb"] < 35.0
        assert res_a["overall_metrics"]["mean_depth_mae"] is not None and res_a["overall_metrics"]["mean_depth_mae"] > 0.001
        for ck, _ in CATEGORIES:
            im = cv2.imread(res_a["categories"][ck]["sheet_path"])
            assert im is not None and im.shape == (SHEET_H, SHEET_W, 3), f"Bad sheet shape for {ck}: {None if im is None else im.shape}"

        # Now run Mode B (`v40_worldmodel`) reusing exact locked manifest!
        ns_b = argparse.Namespace(
            mode="v40_worldmodel",
            cache_dir=bdir,
            extra_shard_dir=edir,
            vision_ckpt="",
            v33_wm_ckpt="",
            wm_ckpt="",
            manifest=res_a["manifest_path"],
            out_dir=out_b,
            device="cpu",
            cpu_threads=2,
            max_extra_idx=None,
            jpeg_quality=95,
            allow_untrained_vision=True,
        )
        res_b = run_eval_50_panel(ns_b)
        assert res_b["total_frames"] == 50 and res_b["unique_frames"] == 50
        assert res_b["overall_metrics"]["mean_opp_div_5f"] is not None
        for ck, _ in CATEGORIES:
            im = cv2.imread(res_b["categories"][ck]["sheet_path"])
            assert im is not None and im.shape == (SHEET_H, SHEET_W, 3)

        print(
            json.dumps(
                {
                    "status": "PASS",
                    "stage2a_rgb_io_mb": res_a["rgb_disk_io_mb"],
                    "stage2a_sheet_shape": [SHEET_H, SHEET_W, 3],
                    "stage2a_human_frames": res_a["human_frames_count"],
                    "v40_mode_rgb_io_mb": res_b["rgb_disk_io_mb"],
                    "v40_mode_opp_div_5f": res_b["overall_metrics"]["mean_opp_div_5f"],
                },
                indent=2,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="V4.0 50-Frame Native-Res (512x288 / 2560x2976) Visual Audit Gallery")
    ap.add_argument("--mode", default="stage2a_baseline", choices=["stage2a_baseline", "v40_worldmodel"])
    ap.add_argument("--cache-dir", default="/home/hsucw/v3_work/v3_cache")
    ap.add_argument("--extra-shard-dir", default="/home/hsucw/v40_train_workspace/shards")
    ap.add_argument("--vision-ckpt", default="/home/hsucw/v3_work/v31_checkpoints/vision_v31_best.pt")
    ap.add_argument("--v33-wm-ckpt", default="/home/hsucw/v3_work/v33_checkpoints/wm_v33_best.pt")
    ap.add_argument("--wm-ckpt", default="", help="Trained WorldModelV40 checkpoint for --mode v40_worldmodel")
    ap.add_argument("--manifest", default="", help="Optional locked v40_val50_manifest.json to reuse exact 50 frames")
    ap.add_argument("--out-dir", default="/home/hsucw/v40_train_workspace/out_v40/previews_stage2a")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--max-extra-idx", type=int, default=None, help="Optional cap on extra shard index (for live Stage 2A extraction)")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--allow-untrained-vision", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    run_eval_50_panel(args)


if __name__ == "__main__":
    main()
