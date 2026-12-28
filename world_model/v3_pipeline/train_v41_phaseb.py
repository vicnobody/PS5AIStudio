#!/usr/bin/env python3
"""
train_v41_phaseb.py — WorldModel V4.1 Phase-B Fast Frozen-Physics Trainer (`~18-24 min` on 1x L4):
==================================================================================================
Strictly additive over V4.0 (`models_v40.py` / `gcp_v40_step2_world_model.py` untouched).

Key V4.1 Phase-B Upgrades:
  1. **Zero-Drift Frozen V4.0 Phase-A Backbone (`0.000000` drift asserted EVERY epoch!)**:
     - Loads frozen Phase-A Ep 8 weights (`wm_v40_phase_a_physrisk_best.pt`) with 100% parameter +
       BatchNorm buffer parity, warm-starts shape-compatible Phase-B heads from `wm_v40_best.pt`
       (smart-initializing `head_pedal` from `0.5*(r2 - l2)`), locks all 200 Phase-A params + 66 BN
       buffers in `.eval()` mode, and NEVER touches `temp_risk`.
  2. **Zero-RGB / Zero-Depth / Zero-Flow Multi-Shard RAM-Resident Dataset**:
     - Merges `base_125k` (`125K`) + `shard_232k` (`232K`) + `v41_delta40` (`~47K` streaming shard with
       `0 GB` RGB on disk!) + read-only `*_v41_aux.npz` backfills (`nav_cond8`, `is_sell_run`, `is_dagger_v40`).
     - Reads ONLY `z_wm` (OS page-cached), in-RAM `boxes`, in-RAM `student_u3`, and compact metadata ->
       eliminates all 158 GB RGB & 26 GB depth seeks!
  3. **9-Bucket Stratified Sampler**:
     - Bucket 0: `human_masterclass` (`4.5x` odds boost via `--human-weight 4.5`)
     - Bucket 1: `sell_runs_6of6` (ALL 6/6 Sell Runs: SELL #1/#2 + SELL #3/#4/#5/#6)
     - Bucket 2: `nav_sharp_turns_dagger` (`nav_valid==1` sharp corners + DAgger turn-braking/corrections)
     - Buckets 3..8: `v40_sysid_dpo_skill`, `ps5_clean_drive`, `web_84k_drive`, `hard_edge`,
       `on_foot_qte`, `water_menu_neg`.
  4. **Single-Axis `pedal in [-1, +1]` + 8D `nav_cond` Policy Losses**:
     - `pedal_gt = clamp(r2 - l2, -1, 1)` across step-0, `H=4` chunk, temporal smoothness, 5D logvar,
       and K6 Action-DPO (`a_hist` stays 16D for frozen Phase-A!).
     - `1.8x` active braking weight + `1.6x` sharp-nav corner steer weight; `l_road` masked strictly to
       straight/no-turn frames so road centering NEVER fights `90 deg` urban turns!
     - `20%` `nav_cond8` training dropout (simultaneously zeroing `nav_hint[0]`) to prevent domain shortcut.
  5. **Held-Out Counterfactual Nav-Sensitivity Gate (`evaluate_counterfactual_nav_gate`)**:
     - Verifies `nav_left` vs `nav_right` vs `nav_straight` vs `nav_sharp_90` vs `nav_off` on identical
       held-out `z_seq`, asserting `r2_l2_simultaneous_count === 0` (`0.0000%`) and `nav_zero_at_zero === 0.0`!
  6. **BF16-Safe NumPy Exports**: Every `.numpy()` call uses `.detach().float().cpu().numpy()`.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)
_PARENT_BUNDLE = os.path.join(os.path.dirname(V3_DIR), "gcp_v2_bundle")
if os.path.isdir(_PARENT_BUNDLE) and _PARENT_BUNDLE not in sys.path:
    sys.path.insert(0, _PARENT_BUNDLE)

# Import `models_v40` first so lightweight `timm` fallback is registered cleanly
from models_v40 import (
    ACTION_CHUNK_H,
    ACTION_CONT_DIM,
    AUDIO_FEAT_DIM,
    DEFAULT_ARCH_PRESET,
    NUM_SKILLS_12,
    SKILL_NAMES_12,
    V40_ARCH_PRESETS,
    WorldModelV40_CausalFlow_ActionChunk,
)
from models_v41 import (
    ACTION_CONT_DIM_V41,
    NAV_COND_DIM,
    WorldModelV41_NavCond_SinglePedal,
    act5_to_act6_torch,
    act6_to_act5_target_torch,
    flip_nav_cond8_lr,
)
from models_v3 import (
    ACT_DIM,
    INTENT_DIM,
    NAV_HINT_DIM,
    NUM_BUTTONS,
    OBJ_MEM_DIM,
    OBJ_MEM_SLOTS,
    WM_CH,
    WM_H,
    WM_W,
    compute_continuous_rope,
)
from models_v32 import DEPTH_CUE_DIM, assemble_depth_cue_6d
from gcp_v3_step2_world_model import (
    BTN_IDX_SQUARE,
    BTN_IDX_TRIANGLE,
    bin_f1_np,
    fit_temperature_1d,
    focal_bce_smooth,
    load_intent_bank,
    polar_stick_loss_per_sample,
    precompute_episode_kinematics,
    tie_safe_auroc_np,
)
from gcp_v32_step2_world_model import average_precision_np, button_active_metrics_np
from gcp_v40_step2_world_model import (
    ConcatMemmapView,
    _balanced_shard_sample,
    _find_meta_npz,
    _gcs_sync_file,
    _max_frozen_param_drift,
    _snapshot_frozen_phase_a_params,
    build_ego_memory_slots_fast_ram,
)
from extract_v41_delta40 import _reconstruct_partial_nav_cond8_from_meta


def _find_depth_cue_npz(shard_dir: str) -> str:
    for fn in ("student_depth_cue_v40.npz", "student_depth_cue_v32.npz"):
        p = os.path.join(shard_dir, fn)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No student_depth_cue_v40.npz or student_depth_cue_v32.npz found in {shard_dir}")


def _parse_shard_spec(spec: str) -> Tuple[str, str]:
    """Parse `--shard <dir>` or `--shard <dir>::<aux_npz>`."""
    if "::" in spec:
        sdir, aux = spec.split("::", 1)
        return os.path.abspath(os.path.expanduser(sdir.strip())), os.path.abspath(os.path.expanduser(aux.strip()))
    return os.path.abspath(os.path.expanduser(spec.strip())), ""


class V41PhaseBDataset(Dataset):
    """
    Zero-RGB / Zero-Depth / Zero-Flow Multi-Shard RAM-Resident Dataset for V4.1 Phase-B:
      - Loads `z_wm_v3_64x18x32.f16` (read-only mmap), in-RAM `teacher_obj_boxes_6x6.f32`,
        in-RAM `teacher_road_cx/has_road`, `student_depth_cue_*.npz`, `v40_meta.npz` / `v3_meta.npz`,
        and optional standalone `*_v41_aux.npz` (`nav_cond8`, `is_sell_run`, `is_dagger_v40`).
      - Never opens `frames_288x512_rgb.u8`, `teacher_depth_144x256.f16`, or `dis_flow_gt_*.f16`!
    """

    def __init__(
        self,
        shard_specs: Sequence[Tuple[str, str]],
        bundle_dir: str = "",
        split: int = 0,
        z_noise_min: float = 0.015,
        z_noise_max: float = 0.035,
        nav_dropout_p: float = 0.20,
    ):
        assert len(shard_specs) >= 1, "Provide at least 1 shard spec!"
        self.split = int(split)
        self.z_noise_min = float(z_noise_min)
        self.z_noise_max = float(z_noise_max)
        self.nav_dropout_p = float(nav_dropout_p)
        self.shard_specs = list(shard_specs)

        z_list, boxes_list, rcx_list, hroad_list = [], [], [], []
        u3_list, sp_gt_list, has_sp_list = [], [], []
        nav8_list, sell_list, dagger_list, shard_id_list = [], [], [], []
        metas: List[Tuple[Dict[str, Any], int]] = []
        self._evict_file_paths: List[str] = []

        for s_idx, (cdir, aux_npz) in enumerate(shard_specs):
            meta_p = _find_meta_npz(cdir)
            meta = dict(np.load(meta_p, allow_pickle=True))
            n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
            metas.append((meta, n))

            # Evict unused RGB/depth files if present in legacy shards so 30 GiB `z_wm` stays RAM-hot!
            for heavy in ("frames_288x512_rgb.u8", "teacher_depth_144x256.f16", "dis_flow_gt_v40.f16", "dis_flow_gt_v33.f16"):
                hp = os.path.join(cdir, heavy)
                if os.path.isfile(hp):
                    self._evict_file_paths.append(hp)

            z_p = os.path.join(cdir, "z_wm_v3_64x18x32.f16")
            if not os.path.isfile(z_p):
                raise FileNotFoundError(f"Missing frozen z_wm cache: {z_p}")
            z_list.append(np.memmap(z_p, dtype=np.float16, mode="r", shape=(n, WM_CH, WM_H, WM_W)))

            boxes_p = os.path.join(cdir, "teacher_obj_boxes_6x6.f32")
            if os.path.isfile(boxes_p):
                boxes_mm = np.memmap(boxes_p, dtype=np.float32, mode="r", shape=(n, 6, 6))
                boxes_list.append(np.array(boxes_mm, dtype=np.float32))
            else:
                boxes_list.append(np.zeros((n, 6, 6), dtype=np.float32))

            rcx_p = os.path.join(cdir, "teacher_road_cx.f32")
            hroad_p = os.path.join(cdir, "teacher_has_road.u8")
            rcx_list.append(np.fromfile(rcx_p, dtype=np.float32)[:n] if os.path.isfile(rcx_p) else np.zeros((n,), dtype=np.float32))
            hroad_list.append(np.fromfile(hroad_p, dtype=np.uint8)[:n] if os.path.isfile(hroad_p) else np.zeros((n,), dtype=np.uint8))

            dc_p = _find_depth_cue_npz(cdir)
            dc = np.load(dc_p)
            assert int(dc["total_n"]) == n, f"Depth cue total_n mismatch in {dc_p}: {dc['total_n']} vs {n}"
            u3_list.append(dc["student_u3"].astype(np.float32))
            sp_gt_list.append(dc["ego_speed_gt"].astype(np.float32))
            has_sp_list.append(dc["has_speed_gt"].astype(np.uint8))

            # Load V4.1 aux fields (`nav_cond8`, `is_sell_run`, `is_dagger_v40`) cleanly with priority:
            # 1) explicit `aux_npz` (`*_v41_aux.npz`), 2) native inside `v40_meta.npz`, 3) partial meta reconstruction!
            aux_doc: Optional[Dict[str, Any]] = None
            if aux_npz and os.path.isfile(aux_npz):
                aux_doc = dict(np.load(aux_npz, allow_pickle=True))
                assert int(aux_doc["total_n"]) == n, f"Aux npz total_n mismatch in {aux_npz}: {aux_doc['total_n']} vs {n}"

            if aux_doc is not None and "nav_cond8" in aux_doc:
                nav8_s = aux_doc["nav_cond8"].astype(np.float32).copy()
            elif "nav_cond8" in meta and len(meta["nav_cond8"]) == n:
                nav8_s = meta["nav_cond8"].astype(np.float32).copy()
            else:
                nav8_s = _reconstruct_partial_nav_cond8_from_meta(meta, n)

            if aux_doc is not None and "is_sell_run" in aux_doc:
                sell_s = aux_doc["is_sell_run"].astype(np.uint8)
            elif "is_sell_run" in meta and len(meta["is_sell_run"]) == n:
                sell_s = meta["is_sell_run"].astype(np.uint8)
            else:
                sell_s = np.zeros((n,), dtype=np.uint8)

            if aux_doc is not None and "is_dagger_v40" in aux_doc:
                dag_s = aux_doc["is_dagger_v40"].astype(np.uint8)
            elif "is_dagger_v40" in meta and len(meta["is_dagger_v40"]) == n:
                dag_s = meta["is_dagger_v40"].astype(np.uint8)
            else:
                dag_s = np.zeros((n,), dtype=np.uint8)

            # Enforce strict nav_valid==0 & is_human_demo==1 zero-masking on every row!
            is_h_s = (
                meta["is_human_demo"].astype(np.uint8)
                if ("is_human_demo" in meta and len(meta["is_human_demo"]) == n)
                else np.zeros((n,), dtype=np.uint8)
            )
            nav8_s[(nav8_s[:, 0] < 0.5) | (is_h_s == 1)] = 0.0
            nav8_list.append(nav8_s)
            sell_list.append(sell_s)
            dagger_list.append(dag_s)
            shard_id_list.append(np.full((n,), s_idx, dtype=np.int32))

        self.z = ConcatMemmapView(z_list)
        self.boxes = np.concatenate(boxes_list, axis=0)
        self.road_cx = np.concatenate(rcx_list, axis=0)
        self.has_road = np.concatenate(hroad_list, axis=0)
        self.student_u3 = np.concatenate(u3_list, axis=0)
        self.ego_speed_gt = np.concatenate(sp_gt_list, axis=0)
        self.has_speed_gt = np.concatenate(has_sp_list, axis=0)
        self.nav_cond8 = np.concatenate(nav8_list, axis=0)
        self.is_sell_run = np.concatenate(sell_list, axis=0)
        self.is_dagger_v40 = np.concatenate(dagger_list, axis=0)
        self.shard_id = np.concatenate(shard_id_list, axis=0)
        self.total_n = len(self.z)

        # Concatenate metadata with strictly disjoint episode IDs across shards
        ep_parts = []
        ep_offset = 0
        for meta, n in metas:
            ep_a = meta["ep_id"].astype(np.int32)
            if ep_offset > 0:
                ep_a = ep_a + ep_offset
            ep_parts.append(ep_a)
            if n > 0:
                ep_offset = int(ep_a.max()) + 1000
        self.ep_id = np.concatenate(ep_parts, axis=0)

        def _cat_1d(key: str, dtype, default_val=0) -> np.ndarray:
            parts = []
            for meta, n in metas:
                if key in meta and len(meta[key]) == n:
                    parts.append(meta[key].astype(dtype))
                else:
                    parts.append(np.full((n,), default_val, dtype=dtype))
            return np.concatenate(parts, axis=0)

        def _cat_nd(key: str, dtype, tail_shape: Tuple[int, ...], default_val=0) -> np.ndarray:
            parts = []
            for meta, n in metas:
                if key in meta and len(meta[key]) == n:
                    parts.append(meta[key].astype(dtype))
                else:
                    parts.append(np.full((n,) + tail_shape, default_val, dtype=dtype))
            return np.concatenate(parts, axis=0)

        self.split_id = _cat_1d("split_id", np.uint8, 0)
        self.domain = _cat_1d("domain_id", np.uint8, 4)
        self.act16 = _cat_nd("act16", np.float32, (ACT_DIM,), 0.0)
        self.nav = _cat_1d("nav_hint", np.float32, 0.0)
        self.has_gps = _cat_1d("has_gps", np.uint8, 0)
        self.risk05 = _cat_1d("risk_05s", np.uint8, 0)
        self.risk_soft = np.concatenate(
            [
                meta["risk_score_clean"].astype(np.float32) if "risk_score_clean" in meta else meta["risk_05s"].astype(np.float32)
                for meta, _ in metas
            ],
            axis=0,
        )
        self.stuck = _cat_1d("stuck_flag", np.uint8, 0)
        self.ts = _cat_1d("ts_sec", np.float32, 0.0)
        self.state13 = _cat_nd("game_state13", np.uint8, (13,), 0)
        self.qte = _cat_1d("qte_cls", np.uint8, 0)
        self.has_action = _cat_1d("has_action", np.uint8, 1)
        self.has_buttons = _cat_1d("has_buttons", np.uint8, 1)
        self.has_risk_lbl = _cat_1d("has_risk_lbl", np.uint8, 0)
        self.has_stuck_lbl = _cat_1d("has_stuck_lbl", np.uint8, 0)
        self.cam_pose = _cat_nd("cam_pose", np.float32, (3,), 0.0)
        self.policy_weight = _cat_1d("policy_weight", np.float32, 1.0)
        self.tri_suppress = _cat_1d("tri_suppress", np.uint8, 0)
        self.is_cam_pose_clip = _cat_1d("is_cam_pose_clip", np.uint8, 0)
        self.is_water_scene = _cat_1d("is_water_scene", np.uint8, 0)
        self.drop_frame_mask = _cat_1d("drop_frame_mask", np.uint8, 0)
        self.in_boat = _cat_1d("in_boat", np.uint8, 0)
        self.sidewalk_drift = _cat_1d("sidewalk_drift", np.uint8, 0)
        self.shadow_div = _cat_1d("shadow_div", np.float32, 0.0)
        self.ego_speed_zero_anchor = _cat_1d("ego_speed_zero_anchor", np.uint8, 0)
        self.k6_neg_act16 = _cat_nd("k6_neg_act16", np.float32, (ACT_DIM,), 0.0)
        self.has_k6_neg = _cat_1d("has_k6_neg", np.uint8, 0)
        self.skill_id_12 = _cat_1d("skill_id_12", np.int8, -1)
        self.stage_done_verified = _cat_1d("stage_done_verified", np.float32, 0.0)
        self.has_stage_done_lbl = _cat_1d("has_stage_done_lbl", np.uint8, 0)
        self.audio_feat8 = _cat_nd("audio_feat8", np.float32, (AUDIO_FEAT_DIM,), 0.0)
        self.has_audio = _cat_1d("has_audio", np.uint8, 0)
        self.is_human_demo = _cat_1d("is_human_demo", np.uint8, 0)

        self.pedal_gt = np.clip(self.act16[:, 4] - self.act16[:, 5], -1.0, 1.0).astype(np.float32)

        self.yaw_cum, self.cam_spin_rate, self.ep_start = precompute_episode_kinematics(
            self.ep_id, self.split_id, self.ts, self.act16
        )
        self.intent_keys, self.intent_embs, self.key_to_i = load_intent_bank(
            bundle_dir, shard_specs[0][0], split=split
        )

        cand = np.where((self.split_id == split) & (self.has_action == 1) & (self.drop_frame_mask == 0))[0]
        self.valid_idx = [
            int(i)
            for i in cand
            if i >= 15
            and i + 4 < self.total_n
            and self.ep_id[i - 15] == self.ep_id[i]
            and self.ep_id[i + 4] == self.ep_id[i]
            and self.split_id[i - 15] == split
            and self.split_id[i + 4] == split
        ]
        if not self.valid_idx:
            self.valid_idx = [
                int(i)
                for i in cand
                if i >= 7
                and i + 3 < self.total_n
                and self.ep_id[i - 7] == self.ep_id[i]
                and self.ep_id[i + 3] == self.ep_id[i]
                and self.split_id[i - 7] == split
                and self.split_id[i + 3] == split
            ]

    def evict_heavy_files_from_page_cache(self) -> None:
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        for p in self._evict_file_paths:
            if not os.path.isfile(p):
                continue
            try:
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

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

    def _exogenous_intent(self, i: int, query_cls: int, nav_steer_eff: float, rng: np.random.Generator) -> np.ndarray:
        if self.split == 0 and rng.random() < 0.50:
            return np.zeros((INTENT_DIM,), dtype=np.float32)
        if query_cls == 0 and self.state13[i, 3] == 0:
            k = "approach_car"
        elif self.state13[i, 3] == 0:
            k = "walk_explore" if query_cls != 2 else "scan_surroundings"
        elif nav_steer_eff < -0.25:
            k = "turn_left"
        elif nav_steer_eff > 0.25:
            k = "turn_right"
        else:
            k = "drive_straight"
        return self.intent_embs[self.key_to_i.get(k, 0)].copy()

    def _has_close_vehicle_box(self, i: int) -> bool:
        b = self.boxes[i]
        for r in range(b.shape[0]):
            if b[r, 5] >= 0.35 and int(round(b[r, 4])) == 0 and (b[r, 2] * b[r, 3]) > 0.08:
                return True
        return False

    def _heuristic_skill_id_12(self, i: int) -> int:
        sk = int(self.skill_id_12[i])
        if 0 <= sk < NUM_SKILLS_12:
            return sk
        if float(self.policy_weight[i]) <= 0.05:
            return -1
        if self.state13[i, 1] == 1:
            return 7
        if self.state13[i, 0] == 1:
            return 9
        if self.qte[i] == 1:
            return 2
        if self.qte[i] == 2:
            return 3
        if self.qte[i] == 3:
            return 4
        if self.state13[i, 3] == 1:
            return 0
        if self.state13[i, 4] == 1:
            return 1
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
            if u < 0.50:
                src_idxs = list(range(max(ep_s, i - 7), i + 1))
            elif u < 0.75 and max_back >= 14:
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
        vm = np.array(
            [0.0] * pad_n
            + [0.0 if (j != i and int(self.drop_frame_mask[j]) == 1) else 1.0 for j in src_idxs],
            dtype=np.float32,
        )

        # Single contiguous slice read of `z_wm` covering history only (zero future dynamics reads!)
        z_lo = int(full_idxs[0])
        z_span = np.asarray(self.z[z_lo : i + 1], dtype=np.float32)
        z_seq = np.stack([z_span[j - z_lo] for j in full_idxs], axis=0)

        mem_info = build_ego_memory_slots_fast_ram(
            i=i,
            ep_start_i=ep_s,
            ts_sec=self.ts,
            yaw_cum=self.yaw_cum,
            boxes_arr=self.boxes,
            student_u3=self.student_u3,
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
            if rng.random() < 0.65:
                sigma = float(rng.uniform(self.z_noise_min, self.z_noise_max))
                z_seq = z_seq + rng.normal(0.0, sigma, size=z_seq.shape).astype(np.float32)
            z_seq = np.clip(z_seq, -4.0, 4.0)

        # `a_hist` stays strictly 16D matching frozen Phase-A causal temporal encoder!
        a_hist = (
            np.stack([
                self.act16[j - 1]
                if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j] and self.split_id[j - 1] == self.split_id[j])
                else np.zeros(ACT_DIM, dtype=np.float32)
                for j in full_idxs
            ]).astype(np.float32)
            * vm[:, None]
        )
        if self.split == 0:
            u_a = rng.random()
            if u_a < 0.18:
                a_hist[:-1] = 0.0
            elif u_a < 0.35:
                a_hist = np.clip(a_hist + rng.normal(0.0, 0.035, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)
        if dt_seq[0] <= 1e-4 and pad_n < 7:
            dt_seq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in full_idxs], dtype=np.float32)

        j_prev = full_idxs[-2]
        has_prev_d = bool(vm[-2] > 0.5 and j_prev < i and self.ep_id[j_prev] == self.ep_id[i])
        dt_last_d = float(dt_seq[-2]) if dt_seq[-2] > 1e-4 else 0.04
        depth_cue_in = assemble_depth_cue_6d(
            self.student_u3[i], self.student_u3[j_prev], dt_last_d, has_prev=has_prev_d
        )

        # 8D `nav_cond` with exact Zero-at-Zero + 20% training dropout (synchronously zeroing `nav_hint[0]`!)
        nav_cond_clean = self.nav_cond8[i].copy()
        if nav_cond_clean[0] < 0.5 or self.is_human_demo[i] == 1:
            nav_cond_clean[:] = 0.0
        nav_cond_in = nav_cond_clean.copy()
        nav_dropped = False
        if self.split == 0 and nav_cond_in[0] > 0.5:
            if rng.random() < self.nav_dropout_p:
                nav_cond_in[:] = 0.0
                nav_dropped = True
            else:
                # Mild GPS estimator jitter so policy is robust to live Swift minimap tracker noise
                nav_cond_in[1] = float(np.clip(nav_cond_in[1] + rng.normal(0.0, 0.025), 0.25, 1.0))
                nav_cond_in[2] = float(np.clip(nav_cond_in[2] + rng.normal(0.0, 0.025), -1.0, 1.0))
                nav_cond_in[3] = float(np.clip(nav_cond_in[3] + rng.normal(0.0, 0.025), -1.0, 1.0))
                nav_cond_in[4] = float(np.clip(nav_cond_in[4] + rng.normal(0.0, 0.025), -1.0, 1.0))
                nav_cond_in[5] = float(np.clip(nav_cond_in[5] + rng.normal(0.0, 0.020), 0.0, 1.0))
                nav_cond_in[6] = float(np.clip(nav_cond_in[6] + rng.normal(0.0, 0.025), -1.0, 1.0))
                nav_cond_in[7] = float(np.clip(nav_cond_in[7] + rng.normal(0.0, 0.015), 0.0, 1.0))

        # Keep `nav_hint4[0]` consistent with `nav_cond_in` (live Swift feeds `minimapNavSteer` to BOTH!)
        nav_raw = float(nav_cond_clean[2]) if nav_cond_clean[0] > 0.5 else float(self.nav[i])
        if nav_cond_in[0] > 0.5:
            gps_dx = float(nav_cond_in[2])
        elif nav_dropped or self.is_human_demo[i] == 1:
            gps_dx = 0.0
        else:
            gps_dx = 0.0 if (self.split == 0 and rng.random() < 0.65) else float(self.nav[i])

        cp_pitch = float(self.cam_pose[i, 0])
        if self.split == 0:
            cp_pitch = float(np.clip(cp_pitch + rng.normal(0.0, 0.03), -1.0, 1.0))
        spin_rate = float(self.cam_spin_rate[i])
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav_hint4 = np.array([gps_dx, cp_pitch, spin_rate, loop_alert], dtype=np.float32)

        ivec = self._exogenous_intent(i, mem_info["query_cls"], gps_dx, rng)

        a_target = self.act16[i].copy()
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
            else:
                break

        dt_next = 0.04
        if i + 1 < self.total_n and self.ep_id[i + 1] == self.ep_id[i]:
            d1 = float(self.ts[i + 1] - self.ts[i])
            if d1 > 1e-4:
                dt_next = float(np.clip(d1, 0.02, 0.35))

        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        last_valid_fi = i
        for ti in range(5):
            cand_fi = i + 1 + ti
            if (
                cand_fi < self.total_n
                and self.ep_id[cand_fi] == self.ep_id[i]
                and self.split_id[cand_fi] == self.split_id[i]
            ):
                last_valid_fi = cand_fi
            traj_gt[ti, 0] = float(np.clip(self.road_cx[last_valid_fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        is_on_foot = self.state13[i, 4] == 1
        anti_climb = 1.0 if (is_on_foot and self.qte[i] == 0 and self._has_close_vehicle_box(i)) else 0.0

        if self.has_stage_done_lbl[i] == 1:
            stage_done_gt = float(self.stage_done_verified[i])
        else:
            prev4 = max(ep_s, i - 4)
            prev8 = max(ep_s, i - 8)
            entered_veh = self.state13[i, 3] == 1 and self.state13[prev8, 3] == 0
            cam_fixed = (
                self.is_cam_pose_clip[i] == 1
                and abs(float(self.cam_pose[i, 0])) < 0.25
                and abs(float(self.cam_pose[prev4, 0])) > 0.45
            )
            stage_done_gt = 1.0 if (entered_veh or cam_fixed) else 0.0

        skill_id = self._heuristic_skill_id_12(i)
        aud8 = self.audio_feat8[i].copy() if self.has_audio[i] == 1 else np.zeros((AUDIO_FEAT_DIM,), dtype=np.float32)
        if self.split == 0 and self.has_audio[i] == 1 and rng.random() < 0.25:
            aud8[:] = 0.0

        return {
            "global_idx": torch.tensor(int(i), dtype=torch.long),
            "shard_id": torch.tensor(int(self.shard_id[i]), dtype=torch.long),
            "z_seq": torch.from_numpy(z_seq),
            "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq),
            "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_hint": torch.from_numpy(nav_hint4),
            "nav_cond": torch.from_numpy(nav_cond_in),
            "nav_cond_clean": torch.from_numpy(nav_cond_clean),
            "nav_raw": torch.tensor([nav_raw], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "depth_cue": torch.from_numpy(depth_cue_in),
            "audio_feat8": torch.from_numpy(aud8),
            "is_human_demo": torch.tensor(float(self.is_human_demo[i]), dtype=torch.float32),
            "is_sell_run": torch.tensor(float(self.is_sell_run[i]), dtype=torch.float32),
            "is_dagger_v40": torch.tensor(float(self.is_dagger_v40[i]), dtype=torch.float32),
            "obj_mem_slots": torch.from_numpy(mem_info["obj_mem_slots"]),
            "obj_mem_mask": torch.from_numpy(mem_info["obj_mem_mask"]),
            "mem_bearing_gt": torch.from_numpy(mem_info["mem_bearing_gt"]),
            "mem_hit_gt": torch.tensor([mem_info["mem_hit_gt"]], dtype=torch.float32),
            "mem_is_oof": torch.tensor([mem_info["mem_is_oof"]], dtype=torch.float32),
            "a_target": torch.from_numpy(a_target),
            "a_chunk_gt": torch.from_numpy(a_chunk_gt),
            "a_chunk_pw": torch.from_numpy(a_chunk_pw),
            "k6_neg_act16": torch.from_numpy(self.k6_neg_act16[i].copy()),
            "has_k6_neg": torch.tensor(float(self.has_k6_neg[i]), dtype=torch.float32),
            "skill_id_12": torch.tensor(int(skill_id), dtype=torch.long),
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


class V41PhaseBStratifiedSampler(Sampler):
    """
    V4.1 9-Bucket Stratified Batch Sampler:
      0. `human_masterclass`     : `is_human_demo == 1` (`4.5x` odds boost!)
      1. `sell_runs_6of6`        : ALL 6/6 Sell Runs (`is_sell_run == 1`)
      2. `nav_sharp_turns_dagger`: `nav_valid == 1` sharp corners (`|nav_steer|>=0.25 | |near|>=0.28 |
                                   turn_ahead>=0.35 | |turn_deg|>=0.25`) OR `delta40` braking/K6 corrections
      3. `v40_sysid_dpo_skill`   : V4.0/delta40 clean GPS cruise, SysID, K6-DPO, zero-anchor
      4. `ps5_clean_drive`       : PS5 clean driving
      5. `web_84k_drive`         : Web 84K driving
      6. `hard_edge`             : Crash / cam-pose / sidewalk-drift / high-pw recovery
      7. `on_foot_qte`           : On-foot & QTE frames
      8. `water_menu_neg`        : Water / UI / menu negatives
    """

    BUCKET_NAMES = [
        "human_masterclass",
        "sell_runs_6of6",
        "nav_sharp_turns_dagger",
        "v40_sysid_dpo_skill",
        "ps5_clean_drive",
        "web_84k_drive",
        "hard_edge",
        "on_foot_qte",
        "water_menu_neg",
    ]
    # Non-human ratios sum = 36.0 -> at BS=48 with q_hum=12, quotas = [12, 4, 10, 6, 6, 4, 3, 2, 1]!
    BASE_NON_HUMAN_RATIOS = [4.0, 10.0, 6.0, 6.0, 4.0, 3.0, 2.0, 1.0]

    def __init__(
        self,
        dataset: V41PhaseBDataset,
        batch_size: int = 48,
        samples_per_epoch: int = 56000,
        human_weight: float = 4.5,
        seed: int = 20261228,
    ):
        super().__init__()
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 1
        self.human_weight = float(human_weight)

        v_idx = np.asarray(dataset.valid_idx, dtype=np.int64)
        dom = dataset.domain
        gs13 = dataset.state13
        pw = dataset.policy_weight
        risk = dataset.risk05
        has_risk = dataset.has_risk_lbl
        qte = dataset.qte
        is_cp = dataset.is_cam_pose_clip
        is_wat = dataset.is_water_scene
        drop_mask = dataset.drop_frame_mask
        in_boat = dataset.in_boat
        sw_drift = dataset.sidewalk_drift
        sdiv = dataset.shadow_div
        sp = dataset.split_id
        zero_anc = dataset.ego_speed_zero_anchor
        has_k6 = dataset.has_k6_neg
        is_human = dataset.is_human_demo
        is_sell = dataset.is_sell_run
        is_dag = dataset.is_dagger_v40
        nav8 = dataset.nav_cond8
        pedal = dataset.pedal_gt

        self.buckets: List[List[int]] = [[] for _ in range(9)]
        for ds_pos, gi in enumerate(v_idx.tolist()):
            if int(drop_mask[gi]) == 1 or int(sp[gi]) == 255:
                continue
            if int(is_human[gi]) == 1:
                self.buckets[0].append(ds_pos)
                continue
            if int(is_sell[gi]) == 1:
                self.buckets[1].append(ds_pos)
                continue

            nv = nav8[gi]
            is_sharp_nav = (nv[0] > 0.5) and (
                abs(float(nv[2])) >= 0.25
                or abs(float(nv[3])) >= 0.28
                or float(nv[5]) >= 0.35
                or abs(float(nv[6])) >= 0.25
            )
            is_dag_active = (int(is_dag[gi]) == 1) and (nv[0] > 0.5) and (
                float(pedal[gi]) < -0.05 or int(has_k6[gi]) > 0
            )
            if (is_sharp_nav or is_dag_active) and float(pw[gi]) > 0.05:
                self.buckets[2].append(ds_pos)
                continue

            d = int(dom[gi])
            ui_or_w = (
                (gs13[gi, 0] > 0)
                or (gs13[gi, 1] > 0)
                or (gs13[gi, 2] > 0)
                or (gs13[gi, 5] > 0)
                or (in_boat[gi] > 0)
                or (is_wat[gi] == 1 and d != 1)
            )
            is_v40_special = (d == 4) or (zero_anc[gi] > 0) or (has_k6[gi] > 0) or (int(is_dag[gi]) == 1)
            hard_flag = (
                (is_cp[gi] > 0)
                or (has_risk[gi] > 0 and risk[gi] > 0)
                or (sw_drift[gi] > 0)
                or (float(sdiv[gi]) > 0.25)
                or (float(pw[gi]) >= 2.5)
            )
            if ui_or_w:
                self.buckets[8].append(ds_pos)
            elif is_v40_special:
                self.buckets[3].append(ds_pos)
            elif hard_flag:
                self.buckets[6].append(ds_pos)
            elif (qte[gi] > 0) or (gs13[gi, 4] > 0):
                self.buckets[7].append(ds_pos)
            elif d == 1:
                self.buckets[5].append(ds_pos)
            else:
                self.buckets[4].append(ds_pos)

        self.bucket_arrays = [np.asarray(b, dtype=np.int64) for b in self.buckets]
        non_empty = [a for a in self.bucket_arrays if len(a) > 0]
        self.all_active = np.concatenate(non_empty) if non_empty else np.arange(len(v_idx), dtype=np.int64)
        self.num_batches = max(1, int(samples_per_epoch) // max(1, self.batch_size))
        self.n_human = len(self.bucket_arrays[0])
        self.n_non_human = sum(len(self.bucket_arrays[bi]) for bi in range(1, 9))
        self.quotas: List[int] = [0] * 9
        self.set_human_weight(self.human_weight)

    def set_human_weight(self, weight: float) -> Dict[str, int]:
        self.human_weight = max(0.0, float(weight))
        if self.n_human > 0 and self.n_non_human > 0 and self.human_weight > 0.0:
            p_boost = (self.human_weight * self.n_human) / (self.human_weight * self.n_human + self.n_non_human)
            q_hum = int(round(self.batch_size * min(0.45, p_boost)))
            q_hum = max(1, min(self.batch_size - 1, q_hum))
        elif self.n_human > 0 and self.n_non_human == 0:
            q_hum = self.batch_size
        else:
            q_hum = 0

        rem_bs = self.batch_size - q_hum
        tot_r = sum(self.BASE_NON_HUMAN_RATIOS)
        raw = [(r / tot_r) * rem_bs for r in self.BASE_NON_HUMAN_RATIOS]
        other_counts = [int(math.floor(x)) for x in raw]
        left = rem_bs - sum(other_counts)
        for idx in sorted(range(8), key=lambda i: -(raw[i] - other_counts[i]))[:left]:
            other_counts[idx] += 1
        self.quotas = [q_hum] + other_counts
        return self.get_quotas()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = max(1, int(epoch))

    def get_quotas(self) -> Dict[str, int]:
        return {self.BUCKET_NAMES[i]: int(self.quotas[i]) for i in range(9)}

    def get_bucket_sizes(self) -> Dict[str, int]:
        return {self.BUCKET_NAMES[i]: int(len(self.bucket_arrays[i])) for i in range(9)}

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 10007 * self.epoch)
        pools, ptrs = [], []
        for bi in range(9):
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


def compute_v41_k6_action_dpo_loss(
    act_cont5_pred: torch.Tensor,
    act_btn_logits: torch.Tensor,
    a_pos_16: torch.Tensor,
    a_neg_16: torch.Tensor,
    dpo_mask: torch.Tensor,
    beta_dpo: float = 2.5,
    alpha_cont: float = 3.0,
    margin: float = 0.25,
) -> Tuple[torch.Tensor, float]:
    """
    V4.1 Single-Axis Pedal K6 Action-DPO Loss (`#1706` Invariant #4):
      Evaluates continuous preference in 5D `[lx, ly, rx, ry, pedal]` with `pedal = clamp(r2 - l2, -1, 1)`
      (giving `1.5x` weight to pedal axis so braking-vs-throttle preference has crisp gradient across `[-1, +1]`).
    """
    if float(dpo_mask.sum().item()) < 0.5:
        return torch.tensor(0.0, device=act_cont5_pred.device), 1.0

    a_pos5 = act6_to_act5_target_torch(a_pos_16[:, :6])
    a_neg5 = act6_to_act5_target_torch(a_neg_16[:, :6])
    ax_w = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.5], device=act_cont5_pred.device, dtype=act_cont5_pred.dtype)

    logp_cont_pos = -alpha_cont * ((act_cont5_pred - a_pos5).abs() * ax_w).sum(dim=-1)
    logp_cont_neg = -alpha_cont * ((act_cont5_pred - a_neg5).abs() * ax_w).sum(dim=-1)
    logp_btn_pos = -F.binary_cross_entropy_with_logits(act_btn_logits, a_pos_16[:, 6:16], reduction="none").sum(dim=-1)
    logp_btn_neg = -F.binary_cross_entropy_with_logits(act_btn_logits, a_neg_16[:, 6:16], reduction="none").sum(dim=-1)

    delta_logp = (logp_cont_pos + logp_btn_pos) - (logp_cont_neg + logp_btn_neg)
    per_sample = F.softplus(-beta_dpo * (delta_logp - margin))
    loss_dpo = (per_sample * dpo_mask).sum() / dpo_mask.sum().clamp_min(1.0)
    win_rate = float(((delta_logp > 0.0).float() * dpo_mask).sum().item() / max(1.0, float(dpo_mask.sum().item())))
    return loss_dpo, win_rate


def compute_v41_phaseb_loss(
    model: WorldModelV41_NavCond_SinglePedal,
    batch: Dict[str, torch.Tensor],
    btn_pw: torch.Tensor,
    amp_dtype: torch.dtype,
    device_type: str,
    return_preds: bool = False,
):
    dev = batch["z_seq"].device
    rope_cos, rope_sin = compute_continuous_rope(batch["dt_seq"], head_dim=model.head_dim)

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
            audio_feat8=batch["audio_feat8"],
            nav_cond=batch["nav_cond"],
            return_aux=False,
        )

    # All losses computed strictly in FP32 outside autocast!
    a_gt = batch["a_target"].float()
    a_gt5 = act6_to_act5_target_torch(a_gt[:, :6])
    pw = batch["policy_weight"].float().clamp(0.0, 5.0)
    pw_sum = pw.sum().clamp_min(1.0)
    rm_lbl = batch["has_risk_lbl"].float()
    sm_lbl = batch["has_stuck_lbl"].float()
    nav_c = batch["nav_cond"].float()
    nav_valid = (nav_c[:, 0] > 0.5).float()
    is_sharp_nav = nav_valid * (
        (nav_c[:, 2].abs() >= 0.30)
        | (nav_c[:, 3].abs() >= 0.30)
        | (nav_c[:, 5] >= 0.40)
        | (nav_c[:, 6].abs() >= 0.30)
    ).float()

    # 1. H=4 Single-Axis Pedal Action Chunking + Sharp-Turn & Braking Boost + Temporal Smoothness
    act_chunk_p = out["act_chunk"].float()                              # [B, 4, 5]
    act_chunk_g5 = act6_to_act5_target_torch(batch["a_chunk_gt"].float())  # [B, 4, 5]
    act_chunk_w = batch["a_chunk_pw"].float().clamp(0.0, 5.0)
    step_decays = (1.0, 0.75, 0.55, 0.40)
    steer_w = 1.0 + 0.60 * is_sharp_nav

    l_act_steps = []
    for h_idx in range(ACTION_CHUNK_H):
        p_h = act_chunk_p[:, h_idx, :]
        g_h = act_chunk_g5[:, h_idx, :]
        w_h = act_chunk_w[:, h_idx]

        l_sl = polar_stick_loss_per_sample(p_h[:, 0:2], g_h[:, 0:2]) * steer_w
        l_sr = polar_stick_loss_per_sample(p_h[:, 2:4], g_h[:, 2:4])
        pedal_gt_h = g_h[:, 4]
        brake_w = 1.0 + 0.80 * (pedal_gt_h < -0.05).float() + 0.50 * (is_sharp_nav * (pedal_gt_h < 0.35).float())
        l_pedal = F.smooth_l1_loss(p_h[:, 4], pedal_gt_h, beta=0.06, reduction="none") * brake_w
        cp_ry = batch["is_cam_pose_clip"].float() * (w_h > 0.1).float()
        l_ry = F.smooth_l1_loss(p_h[:, 3], g_h[:, 3], beta=0.08, reduction="none") * cp_ry
        step_loss = ((0.48 * l_sl + 0.22 * l_sr + 0.38 * l_pedal + 0.60 * l_ry) * w_h).sum() / w_h.sum().clamp_min(1.0)
        l_act_steps.append(step_decays[h_idx] * step_loss)
    l_act_chunk = sum(l_act_steps) / sum(step_decays)

    # Chunk delta-smoothness matching GT temporal velocity `(a_{h+1} - a_h)`
    dp = act_chunk_p[:, 1:, :] - act_chunk_p[:, :-1, :]
    dg = act_chunk_g5[:, 1:, :] - act_chunk_g5[:, :-1, :]
    sm_w = ((act_chunk_w[:, 1:] > 0.05) & (act_chunk_w[:, :-1] > 0.05)).float() * torch.minimum(
        act_chunk_w[:, 1:], act_chunk_w[:, :-1]
    )
    l_chunk_smooth = (
        (F.smooth_l1_loss(dp, dg, beta=0.05, reduction="none").mean(dim=-1) * sm_w).sum() / sm_w.sum().clamp_min(1.0)
    )

    # 2. 5D Action Confidence LogVar + Buttons + Suppressors + K6 Action-DPO
    act_c = out["act_cont"].float()
    act_lv = out["act_logvar"].float()
    sq_err = (act_c.detach() - a_gt5).pow(2)
    l_conf = (0.5 * (torch.exp(-act_lv) * sq_err + act_lv).mean(dim=-1) * pw).sum() / pw_sum

    bm = batch["has_buttons"].float() * pw
    bce_btn = focal_bce_smooth(out["act_btn_logits"].float(), a_gt[:, 6:16], pos_weight=btn_pw, gamma=1.5, eps=0.04)
    l_btn = (bce_btn.mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)

    tri_sup = batch["tri_suppress"].float()
    l_tri_sup = (
        (F.binary_cross_entropy_with_logits(out["act_btn_logits"].float()[:, BTN_IDX_TRIANGLE], torch.zeros_like(tri_sup), reduction="none") * tri_sup).sum()
        / tri_sup.sum().clamp_min(1.0)
        if float(tri_sup.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )
    anti_cl = batch["anti_climb"].float()
    l_anti_climb = (
        (F.binary_cross_entropy_with_logits(out["act_btn_logits"].float()[:, BTN_IDX_SQUARE], torch.zeros_like(anti_cl), reduction="none") * anti_cl).sum()
        / anti_cl.sum().clamp_min(1.0)
        if float(anti_cl.sum().item()) > 0.5
        else torch.tensor(0.0, device=dev)
    )

    dpo_m = batch["has_k6_neg"].float() * (pw > 0.05).float()
    l_k6_dpo, dpo_win = compute_v41_k6_action_dpo_loss(
        act_c, out["act_btn_logits"].float(), a_gt, batch["k6_neg_act16"].float(), dpo_m
    )

    # 3. Stuck, Trajectory, Straight-Only Road Center, 32-Slot Memory, 12-SF Skill Router & Stage-Done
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

    # Strictly mask road-center regularizer OFF whenever `nav_cond` signals a turn (`90 deg` corners!)
    nav_straight_ok = (
        (nav_c[:, 0] < 0.5)
        | (
            (nav_c[:, 2].abs() < 0.15)
            & (nav_c[:, 3].abs() < 0.15)
            & (nav_c[:, 5] < 0.25)
            & (nav_c[:, 6].abs() < 0.20)
        )
    ).float().unsqueeze(-1)
    risk_soft = batch["risk_soft"].float().clamp(0.0, 1.0)
    straight_mask = (
        batch["in_veh"].float()
        * batch["has_road"].float()
        * nav_straight_ok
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

    l_stage_done = F.binary_cross_entropy_with_logits(
        out["stage_done_logit"].float(),
        batch["stage_done_gt"].float(),
        pos_weight=torch.tensor([6.0], device=dev),
    )
    sk_ids = batch["skill_id_12"]
    sk_valid = sk_ids >= 0
    l_skill = (
        F.cross_entropy(out["skill_logits"].float()[sk_valid], sk_ids[sk_valid], label_smoothing=0.05)
        if bool(sk_valid.any().item())
        else torch.tensor(0.0, device=dev)
    )

    loss = (
        2.90 * l_act_chunk
        + 0.40 * l_chunk_smooth
        + 0.18 * l_conf
        + 1.35 * l_k6_dpo
        + 1.00 * l_btn
        + 4.0 * l_tri_sup
        + 3.0 * l_anti_climb
        + 0.45 * l_stuck
        + 0.70 * l_traj
        + 0.75 * l_road
        + 1.20 * l_mem_ang
        + 0.80 * l_mem_hit
        + 0.60 * l_skill
        + 0.50 * l_stage_done
    )

    logs = {
        "loss": float(loss.item()),
        "act_chunk": float(l_act_chunk.item()),
        "chunk_smooth": float(l_chunk_smooth.item()),
        "k6_dpo": float(l_k6_dpo.item()),
        "dpo_win": float(dpo_win),
        "btn": float(l_btn.item()),
        "road": float(l_road.item()),
        "skill": float(l_skill.item()),
        "stage_done": float(l_stage_done.item()),
    }
    if return_preds:
        return loss, logs, out
    return loss, logs


@torch.no_grad()
def evaluate_counterfactual_nav_gate(
    model: WorldModelV41_NavCond_SinglePedal,
    ds_va: V41PhaseBDataset,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_samples: int = 512,
    batch_size: int = 48,
    report_json_path: str = "",
) -> Dict[str, Any]:
    """
    Held-out Counterfactual Nav-Sensitivity Gate:
      Runs the EXACT SAME held-out driving `z_seq` windows under 5 controlled `nav_cond` probes:
        - `nav_off`       : [0, 0, 0, 0, 0, 0, 0, 0]
        - `nav_straight`  : [1, 1, 0, 0, 0, 0, 0, 0]
        - `nav_left`      : [1, 1, -0.80, -0.85, -0.60, 0.80, -0.75, 0.0]
        - `nav_right`     : flip_nav_cond8_lr(nav_left) = [1, 1, +0.80, +0.85, +0.60, 0.80, +0.75, 0.0]
        - `nav_sharp_90`  : [1, 1, +0.90, +0.95, +0.85, 0.95, +1.00, 0.0]
      Also probes `nav_cond` ALONE (holding `nav_hint[:, 0] == 0.0` fixed!) and asserts:
        - `r2_l2_simultaneous_count === 0` (`0.0000%` simultaneous R2+L2!)
        - `nav_zero_at_zero_max === 0.0` (exact FP32 zero-at-zero for `None` vs `zeros` vs dirty `nav_valid==0`!)
    """
    model.eval()
    v_idx = np.asarray(ds_va.valid_idx, dtype=np.int64)
    in_veh_pos = np.where((ds_va.state13[v_idx, 3] == 1) & (ds_va.policy_weight[v_idx] > 0.05))[0]
    if len(in_veh_pos) == 0:
        in_veh_pos = np.arange(len(ds_va), dtype=np.int64)
    pick = _balanced_shard_sample(in_veh_pos, ds_va.shard_id[v_idx[in_veh_pos]], min(max_samples, len(in_veh_pos)))
    if not pick:
        return {"num_samples": 0, "r2_l2_simultaneous_count": 0, "nav_zero_at_zero_max": 0.0}

    dl_cf = DataLoader(torch.utils.data.Subset(ds_va, pick), batch_size=batch_size, shuffle=False, num_workers=0)

    lx_off_l, lx_str_l, lx_left_l, lx_right_l, lx_left_only_l, lx_right_only_l = [], [], [], [], [], []
    ped_str_l, ped_sharp_l = [], []
    r2l2_simul_cnt = 0
    total_chunk_preds = 0
    nav_zero_max = 0.0

    for b_idx, batch in enumerate(dl_cf):
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        B = b["z_seq"].shape[0]
        rc, rs = compute_continuous_rope(b["dt_seq"], model.head_dim)
        # Neutralize intent_vec so we measure PURE `nav_cond` (+ synced `nav_hint[0]`) steering causality!
        ivec_zero = torch.zeros_like(b["ivec"])

        nav_off = torch.zeros((B, NAV_COND_DIM), device=device, dtype=torch.float32)
        nav_dirty_off = torch.tensor([[0.0, 1.0, -0.9, 0.8, -0.7, 0.9, -0.8, 0.5]], device=device, dtype=torch.float32).expand(B, -1)
        nav_str = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32).expand(B, -1)
        nav_l = torch.tensor([[1.0, 1.0, -0.80, -0.85, -0.60, 0.80, -0.75, 0.0]], device=device, dtype=torch.float32).expand(B, -1)
        nav_r = flip_nav_cond8_lr(nav_l)
        nav_90 = torch.tensor([[1.0, 1.0, 0.90, 0.95, 0.85, 0.95, 1.00, 0.0]], device=device, dtype=torch.float32).expand(B, -1)

        def _run_probe(nc: Optional[torch.Tensor], sync_nav_hint: bool = True) -> Dict[str, torch.Tensor]:
            nh = b["nav_hint"].clone()
            nh[:, 0] = nc[:, 2] if (sync_nav_hint and nc is not None and float(nc[0, 0].item()) > 0.5) else 0.0
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                return model(
                    b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                    ivec_zero, nh, b["dt_next"], b["obj_mem_slots"], b["obj_mem_mask"],
                    depth_cue=b["depth_cue"], a_exec=b["a_target"], audio_feat8=b["audio_feat8"],
                    nav_cond=nc,
                )

        o_off = _run_probe(nav_off, sync_nav_hint=True)
        o_str = _run_probe(nav_str, sync_nav_hint=True)
        o_l = _run_probe(nav_l, sync_nav_hint=True)
        o_r = _run_probe(nav_r, sync_nav_hint=True)
        o_90 = _run_probe(nav_90, sync_nav_hint=True)
        # Isolated `nav_cond`-only probe (`nav_hint[:, 0] === 0.0` fixed!)
        o_l_only = _run_probe(nav_l, sync_nav_hint=False)
        o_r_only = _run_probe(nav_r, sync_nav_hint=False)

        if b_idx == 0:
            # Strict FP32 Zero-at-Zero parity check (`None` vs `zeros` vs dirty `nav_valid==0`)
            nh0 = b["nav_hint"].clone()
            nh0[:, 0] = 0.0
            fp_none = model(
                b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                ivec_zero, nh0, b["dt_next"], b["obj_mem_slots"], b["obj_mem_mask"],
                depth_cue=b["depth_cue"], a_exec=b["a_target"], audio_feat8=b["audio_feat8"], nav_cond=None,
            )
            fp_zero = model(
                b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                ivec_zero, nh0, b["dt_next"], b["obj_mem_slots"], b["obj_mem_mask"],
                depth_cue=b["depth_cue"], a_exec=b["a_target"], audio_feat8=b["audio_feat8"], nav_cond=nav_off,
            )
            fp_dirty = model(
                b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                ivec_zero, nh0, b["dt_next"], b["obj_mem_slots"], b["obj_mem_mask"],
                depth_cue=b["depth_cue"], a_exec=b["a_target"], audio_feat8=b["audio_feat8"], nav_cond=nav_dirty_off,
            )
            d1 = float((fp_none["act_chunk"].float() - fp_zero["act_chunk"].float()).abs().max().item())
            d2 = float((fp_none["act_chunk"].float() - fp_dirty["act_chunk"].float()).abs().max().item())
            nav_zero_max = max(nav_zero_max, d1, d2)

        for oo in (o_off, o_str, o_l, o_r, o_90):
            a6 = act5_to_act6_torch(oo["act_chunk"].float())
            simul = (a6[..., 4] > 1e-6) & (a6[..., 5] > 1e-6)
            r2l2_simul_cnt += int(simul.sum().item())
            total_chunk_preds += int(a6[..., 4].numel())

        lx_off_l.append(o_off["act_cont"][:, 0].detach().float().cpu().numpy())
        lx_str_l.append(o_str["act_cont"][:, 0].detach().float().cpu().numpy())
        lx_left_l.append(o_l["act_cont"][:, 0].detach().float().cpu().numpy())
        lx_right_l.append(o_r["act_cont"][:, 0].detach().float().cpu().numpy())
        lx_left_only_l.append(o_l_only["act_cont"][:, 0].detach().float().cpu().numpy())
        lx_right_only_l.append(o_r_only["act_cont"][:, 0].detach().float().cpu().numpy())
        ped_str_l.append(o_str["act_cont"][:, 4].detach().float().cpu().numpy())
        ped_sharp_l.append(o_90["act_cont"][:, 4].detach().float().cpu().numpy())

    lx_off = np.concatenate(lx_off_l)
    lx_str = np.concatenate(lx_str_l)
    lx_left = np.concatenate(lx_left_l)
    lx_right = np.concatenate(lx_right_l)
    lx_l_only = np.concatenate(lx_left_only_l)
    lx_r_only = np.concatenate(lx_right_only_l)
    ped_str = np.concatenate(ped_str_l)
    ped_sharp = np.concatenate(ped_sharp_l)

    assert r2l2_simul_cnt == 0, f"Single-axis pedal invariant violated: {r2l2_simul_cnt}/{total_chunk_preds}!"
    assert nav_zero_max == 0.0, f"Zero-at-Zero nav_cond invariant violated: {nav_zero_max:.3e}!"

    report = {
        "num_samples": int(len(lx_left)),
        "mean_lx_off": round(float(np.mean(lx_off)), 4),
        "mean_lx_straight": round(float(np.mean(lx_str)), 4),
        "mean_lx_left": round(float(np.mean(lx_left)), 4),
        "mean_lx_right": round(float(np.mean(lx_right)), 4),
        "delta_lx_right_minus_left": round(float(np.mean(lx_right - lx_left)), 4),
        "nav_cond_only_delta_lx": round(float(np.mean(lx_r_only - lx_l_only)), 4),
        "sign_flip_rate": round(float(np.mean((lx_right - lx_left) > 0.05)), 4),
        "strict_opp_sign_rate": round(float(np.mean((lx_left < 0.0) & (lx_right > 0.0))), 4),
        "mean_pedal_straight": round(float(np.mean(ped_str)), 4),
        "mean_pedal_sharp_90": round(float(np.mean(ped_sharp)), 4),
        "turn_brake_delta": round(float(np.mean(ped_sharp - ped_str)), 4),
        "r2_l2_simultaneous_count": int(r2l2_simul_cnt),
        "r2_l2_simultaneous_rate": 0.0,
        "total_chunk_steps_checked": int(total_chunk_preds),
        "nav_zero_at_zero_max": float(nav_zero_max),
    }
    if report_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_json_path)), exist_ok=True)
        with open(report_json_path, "w") as f:
            json.dump(report, f, indent=2)
    return report


def build_v41_stratified_val_indices(
    ds_va: V41PhaseBDataset,
    val_max_samples: int = 4500,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Stratified deterministic validation set balanced across sharp GPS turns, active braking,
    buttons, Human Masterclass, crash risk (for frozen Phase-A parity audit), and normal driving!
    """
    n_tot = len(ds_va)
    budget = min(max(1, int(val_max_samples)), n_tot)
    v_idx = np.asarray(ds_va.valid_idx, dtype=np.int64)
    shard_of_pos = ds_va.shard_id[v_idx]

    nv = ds_va.nav_cond8[v_idx]
    is_sharp_nav = (nv[:, 0] > 0.5) & (
        (np.abs(nv[:, 2]) >= 0.25) | (np.abs(nv[:, 3]) >= 0.28) | (nv[:, 5] >= 0.35) | (np.abs(nv[:, 6]) >= 0.25)
    )
    is_brake = (ds_va.policy_weight[v_idx] > 0.05) & (ds_va.pedal_gt[v_idx] < -0.05)
    is_human = ds_va.is_human_demo[v_idx] == 1
    is_btn = (ds_va.has_buttons[v_idx] == 1) & (ds_va.policy_weight[v_idx] > 0.05) & (ds_va.act16[v_idx, 6:16].max(axis=1) > 0.5)
    is_crash = (ds_va.has_risk_lbl[v_idx] == 1) & ((ds_va.risk05[v_idx] > 0) | (ds_va.risk_soft[v_idx] >= 0.45))

    q_sharp = int(round(budget * 0.22))
    q_brake = int(round(budget * 0.14))
    q_human = int(round(budget * 0.14))
    q_btn = int(round(budget * 0.12))
    q_crash = int(round(budget * 0.12))

    selected: List[int] = []
    sel_set: set = set()

    def _add(mask: np.ndarray, quota: int) -> int:
        if quota <= 0:
            return 0
        cand = np.where(mask)[0]
        if sel_set:
            cand = np.array([p for p in cand.tolist() if p not in sel_set], dtype=np.int64)
        if len(cand) == 0:
            return 0
        picked = _balanced_shard_sample(cand, shard_of_pos[cand], quota)
        for p in picked:
            if p not in sel_set:
                sel_set.add(p)
                selected.append(int(p))
        return len(picked)

    n_sharp = _add(is_sharp_nav, q_sharp)
    n_brake = _add(is_brake, q_brake)
    n_human = _add(is_human, q_human)
    n_btn = _add(is_btn, q_btn)
    n_crash = _add(is_crash, q_crash)
    rem = max(0, budget - len(selected))
    if rem > 0:
        rem_all = np.array([p for p in range(n_tot) if p not in sel_set], dtype=np.int64)
        for p in _balanced_shard_sample(rem_all, shard_of_pos[rem_all], rem):
            if p not in sel_set:
                sel_set.add(p)
                selected.append(int(p))

    selected.sort()
    sel_arr = np.asarray(selected, dtype=np.int64)
    shard_counts = {int(s): int((shard_of_pos[sel_arr] == s).sum()) for s in sorted(np.unique(shard_of_pos[sel_arr]).tolist())}
    stats = {
        "total": len(selected),
        "sharp_nav_bucket": n_sharp,
        "brake_bucket": n_brake,
        "human_bucket": n_human,
        "btn_bucket": n_btn,
        "crash_bucket": n_crash,
        "shard_counts": shard_counts,
    }
    return selected, stats


def run_v41_phaseb_training(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    shard_specs = [_parse_shard_spec(s) for s in args.shard]
    if not shard_specs:
        raise ValueError("Provide at least one --shard <dir> or --shard <dir>::<aux_npz>!")

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        device = torch.device("cuda")
    elif getattr(args, "use_mps", False) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    ds_tr = V41PhaseBDataset(shard_specs, bundle_dir=args.bundle_dir, split=0, nav_dropout_p=args.nav_dropout_p)
    ds_va = V41PhaseBDataset(shard_specs, bundle_dir=args.bundle_dir, split=1, nav_dropout_p=0.0)
    if len(ds_va) == 0:
        print("[V4.1 PhaseB][WARN] Val split empty; falling back to split=0 subset.", flush=True)
        ds_va = ds_tr

    va_indices, va_stats = build_v41_stratified_val_indices(ds_va, val_max_samples=args.val_max_samples)
    print(f"[V4.1 Val Stratified] {json.dumps(va_stats)}", flush=True)
    dl_va = DataLoader(
        torch.utils.data.Subset(ds_va, va_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.workers, 4),
        pin_memory=(device.type == "cuda"),
    )
    va_cal_indices = np.linspace(0, len(ds_va) - 1, min(args.val_max_samples, len(ds_va)), dtype=int).tolist()
    dl_va_cal = DataLoader(
        torch.utils.data.Subset(ds_va, va_cal_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.workers, 4),
        pin_memory=(device.type == "cuda"),
    )
    btn_pw = ds_tr.compute_btn_pos_weight().to(device)

    sampler = V41PhaseBStratifiedSampler(
        dataset=ds_tr,
        batch_size=args.batch_size,
        samples_per_epoch=min(args.samples_per_epoch, max(len(ds_tr), args.batch_size)),
        human_weight=args.human_weight,
    )

    # Instantiate V4.1 and load frozen V4.0 Phase-A + optional V4.0 Phase-B warmstart!
    model = WorldModelV41_NavCond_SinglePedal(arch_preset=args.arch_preset, dropout=0.25)
    load_info: Dict[str, Any] = {}
    if args.phase_a_ckpt:
        assert os.path.isfile(args.phase_a_ckpt), f"--phase-a-ckpt not found: {args.phase_a_ckpt}"
        load_info = model.load_from_v40_checkpoints(
            phase_a_ckpt=args.phase_a_ckpt,
            warmstart_phase_b_ckpt=args.warmstart_phase_b_ckpt or "",
            freeze_action_flow=True,
        )
        print(f"[V4.1 Warmstart] {json.dumps(load_info)}", flush=True)
    model = model.to(device)

    split_info = model.set_training_phase("B", freeze_action_flow_in_phase_b=True)
    frozen_phase_a_ref = _snapshot_frozen_phase_a_params(model, freeze_action_flow=True)
    temp_risk_ref = float(model.temp_risk.detach().float().cpu().item())

    # Slightly higher LR (`2.0x`) for newly added `nav_*_enc` & `head_pedal` so 8D nav conditioning wakes up fast!
    new_v41_prefixes = ("nav_ctrl_enc.", "nav_act_enc.", "nav_step_enc.", "nav_skill_enc.", "head_pedal.")
    new_ps = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(new_v41_prefixes)]
    base_ps = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(new_v41_prefixes)]
    param_groups = []
    if base_ps:
        param_groups.append({"params": base_ps, "lr": args.lr, "weight_decay": 2.0e-2})
    if new_ps:
        param_groups.append({"params": new_ps, "lr": args.lr * 2.0, "weight_decay": 1.0e-2})
    opt = torch.optim.AdamW(param_groups, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1.5e-5)

    best_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_best.pt")
    last_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_last.pt")
    hist_path = os.path.join(args.out_dir, "stage2_v41_history.json")
    nav_cf_json = os.path.join(args.out_dir, "v41_nav_counterfactual_report.json")

    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[V4.1 PhaseB] WorldModelV41[{args.arch_preset}] ({n_params_m:.3f}M) | shards={len(shard_specs)} "
        f"total_N={ds_tr.total_n:,} valid_tr={len(ds_tr):,} valid_va={len(ds_va):,} | "
        f"split_info={split_info} | bucket_sizes={sampler.get_bucket_sizes()} | quotas={sampler.get_quotas()}",
        flush=True,
    )

    best_score = -1e9
    history: List[Dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        ds_tr.evict_heavy_files_from_page_cache()
        sampler.set_epoch(ep)
        dl_kwargs: Dict[str, Any] = {
            "batch_sampler": sampler,
            "num_workers": args.workers,
            "pin_memory": (device.type == "cuda"),
        }
        if args.workers > 0:
            dl_kwargs["prefetch_factor"] = 2
        dl_tr = DataLoader(ds_tr, **dl_kwargs)
        total_steps = len(dl_tr)

        model.train()
        model.eval_frozen_phase_b_modules(freeze_action_flow=True)

        tr_logs = []
        t_loop = time.time()
        for step_i, batch in enumerate(dl_tr, start=1):
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, lg = compute_v41_phaseb_loss(model, b, btn_pw, amp_dtype, device.type, return_preds=False)
            assert torch.isfinite(loss), f"Non-finite V4.1 training loss at ep={ep} step={step_i}: {loss.item()}"
            loss.backward()
            grad_ps = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            if grad_ps:
                torch.nn.utils.clip_grad_norm_(grad_ps, 1.5)
            opt.step()
            tr_logs.append(lg)

            if step_i == 1 or (step_i % 250 == 0) or step_i == total_steps:
                el = max(1e-3, time.time() - t_loop)
                it_s = step_i / el
                eta_m = max(0.0, (total_steps - step_i) / max(1e-4, it_s)) / 60.0
                avg_l = float(np.mean([d["loss"] for d in tr_logs[-50:]]))
                avg_ac = float(np.mean([d["act_chunk"] for d in tr_logs[-50:]]))
                avg_sm = float(np.mean([d["chunk_smooth"] for d in tr_logs[-50:]]))
                print(
                    f"  [V4.1 Ep {ep:02d}/{args.epochs}] step {step_i}/{total_steps} | "
                    f"loss={avg_l:.3f} chunk={avg_ac:.3f} sm={avg_sm:.3f} | {it_s:.2f} it/s | eta={eta_m:.1f}m",
                    flush=True,
                )

        sched.step()

        # Hard Frozen Phase-A Zero-Drift Assertion EVERY epoch!
        frozen_drift = _max_frozen_param_drift(model, frozen_phase_a_ref)
        assert frozen_drift == 0.0, f"V4.1 Phase-B frozen Phase-A drift detected: {frozen_drift:.3e}!"

        # Deterministic Validation
        model.eval()
        va_logs = []
        act_maes, chunk_maes, pedal_maes, brake_maes, sharp_lx_maes, human_chunk_maes = [], [], [], [], [], []
        r_logits, r_gts, r_softs = [], [], []
        b_logits, b_gts = [], []
        m_logits, m_gts, m_ang_errs = [], [], []
        sk_preds, sk_gts = [], []
        sd_logits, sd_gts = [], []
        tri_sup_probs = []
        val_r2l2_simul = 0

        with torch.no_grad():
            for batch in dl_va:
                b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                _, lg, out = compute_v41_phaseb_loss(model, b, btn_pw, amp_dtype, device.type, return_preds=True)
                va_logs.append(lg)

                a_gt5 = act6_to_act5_target_torch(b["a_target"][:, :6].float())
                c_gt5 = act6_to_act5_target_torch(b["a_chunk_gt"].float())
                ac_p = out["act_cont"].float()
                ch_p = out["act_chunk"].float()
                a6_chk = act5_to_act6_torch(ch_p)
                val_r2l2_simul += int(((a6_chk[..., 4] > 1e-6) & (a6_chk[..., 5] > 1e-6)).sum().item())

                pm = b["policy_weight"].float() > 0.05
                if pm.any():
                    act_maes.append((ac_p[pm] - a_gt5[pm]).abs().mean(dim=-1).detach().float().cpu().numpy())
                    pedal_maes.append((ac_p[pm, 4] - a_gt5[pm, 4]).abs().detach().float().cpu().numpy())
                brk_m = pm & (a_gt5[:, 4] < -0.05)
                if brk_m.any():
                    brake_maes.append((ac_p[brk_m, 4] - a_gt5[brk_m, 4]).abs().detach().float().cpu().numpy())

                nv = b["nav_cond"].float()
                sh_m = pm & (nv[:, 0] > 0.5) & (
                    (nv[:, 2].abs() >= 0.25) | (nv[:, 3].abs() >= 0.28) | (nv[:, 5] >= 0.35) | (nv[:, 6].abs() >= 0.25)
                )
                if sh_m.any():
                    sharp_lx_maes.append((ac_p[sh_m, 0] - a_gt5[sh_m, 0]).abs().detach().float().cpu().numpy())

                cm = b["a_chunk_pw"].float() > 0.05
                if cm.any():
                    ch_err = (ch_p - c_gt5).abs().mean(dim=-1)
                    chunk_maes.append(ch_err[cm].detach().float().cpu().numpy())
                    hm = cm & (b["is_human_demo"].unsqueeze(-1) > 0.5)
                    if hm.any():
                        human_chunk_maes.append(ch_err[hm].detach().float().cpu().numpy())

                rm = b["has_risk_lbl"].squeeze(-1) > 0.5
                if rm.any():
                    r_logits.append(out["risk_05s_logit"].squeeze(-1)[rm].detach().float().cpu().numpy())
                    r_gts.append(b["risk"].squeeze(-1)[rm].detach().float().cpu().numpy())
                    r_softs.append(b["risk_soft"].squeeze(-1)[rm].detach().float().cpu().numpy())

                bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
                if bm.any():
                    b_logits.append(out["act_btn_logits"][bm].detach().float().cpu().numpy())
                    b_gts.append(b["a_target"][:, 6:16][bm].detach().float().cpu().numpy())

                m_logits.append(out["mem_hit_logit"].squeeze(-1).detach().float().cpu().numpy())
                m_gts.append(b["mem_hit_gt"].squeeze(-1).detach().float().cpu().numpy())
                pos_m = b["mem_hit_gt"].squeeze(-1) > 0.5
                if pos_m.any():
                    cos_v = (out["mem_target_bearing"].float()[pos_m] * b["mem_bearing_gt"].float()[pos_m]).sum(dim=-1).clamp(-1.0, 1.0)
                    m_ang_errs.append(torch.rad2deg(torch.acos(cos_v)).detach().float().cpu().numpy())

                sk_m = b["skill_id_12"] >= 0
                if sk_m.any():
                    sk_preds.append(out["skill_logits"].argmax(dim=-1)[sk_m].detach().cpu().numpy())
                    sk_gts.append(b["skill_id_12"][sk_m].detach().cpu().numpy())

                sd_logits.append(out["stage_done_logit"].squeeze(-1).detach().float().cpu().numpy())
                sd_gts.append(b["stage_done_gt"].squeeze(-1).detach().float().cpu().numpy())

                ts_m = b["tri_suppress"] > 0.5
                if ts_m.any():
                    tri_sup_probs.append(torch.sigmoid(out["act_btn_logits"].float()[ts_m, BTN_IDX_TRIANGLE]).detach().float().cpu().numpy())

        assert val_r2l2_simul == 0, f"Simultaneous R2+L2 detected in val: {val_r2l2_simul}"

        nav_cf = evaluate_counterfactual_nav_gate(
            model=model,
            ds_va=ds_va,
            device=device,
            amp_dtype=amp_dtype,
            max_samples=args.nav_cf_samples,
            batch_size=args.batch_size,
        )

        vm = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        tm_loss = round(float(np.mean([d["loss"] for d in tr_logs])), 4) if tr_logs else 0.0

        val_act_mae = float(np.mean(np.concatenate(act_maes))) if act_maes else 0.0
        val_chunk_mae = float(np.mean(np.concatenate(chunk_maes))) if chunk_maes else val_act_mae
        val_pedal_mae = float(np.mean(np.concatenate(pedal_maes))) if pedal_maes else 0.0
        val_brake_mae = float(np.mean(np.concatenate(brake_maes))) if brake_maes else val_pedal_mae
        val_sharp_lx_mae = float(np.mean(np.concatenate(sharp_lx_maes))) if sharp_lx_maes else val_act_mae
        val_human_chunk_mae = float(np.mean(np.concatenate(human_chunk_maes))) if human_chunk_maes else val_chunk_mae

        rl = np.concatenate(r_logits) if r_logits else np.zeros((1,))
        rg = np.concatenate(r_gts) if r_gts else np.zeros((1,))
        rs = np.concatenate(r_softs) if r_softs else rg
        rp = 1.0 / (1.0 + np.exp(-np.clip(rl, -20, 20)))
        r_auc = tie_safe_auroc_np(rp, rg)
        r_auc_soft = tie_safe_auroc_np(rp, (rs >= 0.40).astype(np.float32))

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

        v41_score = round(
            -2.80 * val_chunk_mae
            - 1.80 * val_sharp_lx_mae
            - 1.20 * val_brake_mae
            - 1.00 * val_human_chunk_mae
            + 0.90 * btn_prauc
            + 0.60 * m_auc
            - 0.02 * mem_ang_deg
            + 0.60 * skill_acc
            + 0.50 * stage_done_f1
            + 0.50 * vm["dpo_win"]
            + 0.80 * min(max(nav_cf.get("delta_lx_right_minus_left", 0.0), -0.5), 1.0)
            + 0.40 * nav_cf.get("sign_flip_rate", 0.0)
            - 1.50 * tri_ft,
            4,
        )

        row = {
            "epoch": ep,
            "sec": round(time.time() - t0, 2),
            "train_loss": tm_loss,
            "frozen_phase_a_drift": frozen_drift,
            "val": vm,
            "val_act_mae_5d": round(val_act_mae, 4),
            "val_chunk_mae_5d": round(val_chunk_mae, 4),
            "val_pedal_mae": round(val_pedal_mae, 4),
            "val_pedal_brake_mae": round(val_brake_mae, 4),
            "val_sharp_nav_lx_mae": round(val_sharp_lx_mae, 4),
            "val_human_chunk_mae": round(val_human_chunk_mae, 4),
            "val_dpo_win": round(vm["dpo_win"], 4),
            "val_btn_prauc": round(btn_prauc, 4),
            "val_btn_top1_active": round(btn_top1_active, 4),
            "val_mem_hit_auroc": round(m_auc, 4),
            "val_mem_ang_err_deg": round(mem_ang_deg, 2),
            "val_skill12_acc": round(skill_acc, 4),
            "val_stage_done_f1": round(stage_done_f1, 4),
            "val_tri_sup_leak": round(tri_ft, 4),
            "val_frozen_risk_auc": round(r_auc, 4),
            "val_frozen_risk_auc_soft": round(r_auc_soft, 4),
            "val_r2_l2_simul_count": int(val_r2l2_simul),
            "nav_cf": nav_cf,
            "score": v41_score,
        }
        history.append(row)

        print(
            f"[V4.1 Ep {ep:02d}/{args.epochs}] ({row['sec']}s) tr={tm_loss:.3f} score={v41_score:.4f} "
            f"drift={frozen_drift:.1e} | ChunkMAE={val_chunk_mae:.4f} SharpLX={val_sharp_lx_mae:.4f} "
            f"BrkMAE={val_brake_mae:.4f} HumMAE={val_human_chunk_mae:.4f} | "
            f"NavCF(dLX={nav_cf.get('delta_lx_right_minus_left', 0):+.3f} only={nav_cf.get('nav_cond_only_delta_lx', 0):+.3f} "
            f"flip={nav_cf.get('sign_flip_rate', 0)*100:.1f}% brkD={nav_cf.get('turn_brake_delta', 0):+.3f} r2l2=0) | "
            f"DPO={vm['dpo_win']*100:.1f}% BtnAP={btn_prauc:.3f} Skill12={skill_acc*100:.1f}% FrozRiskAUC={r_auc:.3f}",
            flush=True,
        )

        saved_new_best = False
        if v41_score >= best_score:
            best_score = v41_score
            saved_new_best = True
            sd_now = model.state_dict()
            torch.save(
                {
                    "arch": "WorldModelV41_NavCond_SinglePedal",
                    "arch_preset": model.arch_preset,
                    "arch_config": model.get_arch_config(),
                    "variant": "v41",
                    "nav_cond_dim": NAV_COND_DIM,
                    "action_cont_dim": ACTION_CONT_DIM_V41,
                    "single_axis_pedal": True,
                    "action_chunk_h": ACTION_CHUNK_H,
                    "num_skills_12": NUM_SKILLS_12,
                    "skill_names_12": list(SKILL_NAMES_12),
                    "model": sd_now,
                    "model_state_dict": sd_now,
                    "epoch": ep,
                    "score": v41_score,
                    "val_metrics": row,
                    "warmstart_info": load_info,
                },
                best_ckpt_path,
            )

        sd_last = model.state_dict()
        torch.save(
            {
                "arch": "WorldModelV41_NavCond_SinglePedal",
                "arch_preset": model.arch_preset,
                "arch_config": model.get_arch_config(),
                "variant": "v41_last",
                "epoch": ep,
                "score": v41_score,
                "model": sd_last,
                "model_state_dict": sd_last,
                "opt": opt.state_dict(),
                "val_metrics": row,
            },
            last_ckpt_path,
        )
        with open(hist_path, "w") as hf:
            json.dump(history, hf, indent=2)
        if args.gcs_dir:
            base_g = args.gcs_dir.rstrip("/")
            _gcs_sync_file(hist_path, f"{base_g}/stage2_v41_history.json")
            _gcs_sync_file(last_ckpt_path, f"{base_g}/{os.path.basename(last_ckpt_path)}")
            if saved_new_best and os.path.isfile(best_ckpt_path):
                _gcs_sync_file(best_ckpt_path, f"{base_g}/{os.path.basename(best_ckpt_path)}")

    # =========================================================================
    # Post-Hoc Phase-B Temperature Calibration (KEEP FROZEN `temp_risk` UNTOUCHED!)
    # =========================================================================
    ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    b_l, b_g, m_l, m_g, sd_l, sd_g, sk_l, sk_g = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl_va_cal:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rc, rs = compute_continuous_rope(b["dt_seq"], model.head_dim)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                    b["ivec"], b["nav_hint"], b["dt_next"], b["obj_mem_slots"], b["obj_mem_mask"],
                    depth_cue=b["depth_cue"], a_exec=b["a_target"], audio_feat8=b["audio_feat8"],
                    nav_cond=b["nav_cond"],
                )
            bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
            if bm.any():
                b_l.append(out["act_btn_logits"][bm].detach().float().cpu().numpy().reshape(-1))
                b_g.append(b["a_target"][:, 6:16][bm].detach().float().cpu().numpy().reshape(-1))
            m_l.append(out["mem_hit_logit"].squeeze(-1).detach().float().cpu().numpy())
            m_g.append(b["mem_hit_gt"].squeeze(-1).detach().float().cpu().numpy())
            sd_l.append(out["stage_done_logit"].squeeze(-1).detach().float().cpu().numpy())
            sd_g.append(b["stage_done_gt"].squeeze(-1).detach().float().cpu().numpy())
            skm = b["skill_id_12"] >= 0
            if skm.any():
                sk_l.append(out["skill_logits"][skm].detach().float().cpu().numpy())
                sk_g.append(b["skill_id_12"][skm].detach().cpu().numpy())

    tb_t, bn0, bn1 = fit_temperature_1d(np.concatenate(b_l), np.concatenate(b_g), soft=False) if b_l else (1.0, 0.0, 0.0)
    tm_t, mn0, mn1 = fit_temperature_1d(np.concatenate(m_l), np.concatenate(m_g), soft=False) if m_l else (1.0, 0.0, 0.0)
    tsd_t, sdn0, sdn1 = fit_temperature_1d(np.concatenate(sd_l), np.concatenate(sd_g), soft=False) if sd_l else (1.0, 0.0, 0.0)
    if sk_l:
        sk_lt = torch.from_numpy(np.concatenate(sk_l, axis=0).astype(np.float32))
        sk_gt = torch.from_numpy(np.concatenate(sk_g, axis=0).astype(np.int64))
        skn0 = float(F.cross_entropy(sk_lt, sk_gt).item())
        tsk_t, skn1 = 1.0, skn0
        for cand_t in np.linspace(0.35, 4.0, 74):
            val_ce = float(F.cross_entropy(sk_lt / float(cand_t), sk_gt).item())
            if val_ce < skn1:
                skn1 = val_ce
                tsk_t = float(cand_t)
    else:
        tsk_t, skn0, skn1 = 1.0, 0.0, 0.0

    # STRICTLY preserve frozen Phase-A `temp_risk`!
    assert abs(float(model.temp_risk.detach().float().cpu().item()) - temp_risk_ref) == 0.0
    model.temp_btn.fill_(tb_t)
    model.temp_mem.fill_(tm_t)
    model.temp_stage_done.fill_(tsd_t)
    model.temp_skill.fill_(tsk_t)

    # Final frozen drift check + final Counterfactual Nav Gate report!
    final_drift = _max_frozen_param_drift(model, frozen_phase_a_ref)
    assert final_drift == 0.0, f"Final frozen Phase-A drift != 0.0: {final_drift:.3e}"
    nav_cf_final = evaluate_counterfactual_nav_gate(
        model=model,
        ds_va=ds_va,
        device=device,
        amp_dtype=amp_dtype,
        max_samples=args.nav_cf_samples,
        batch_size=args.batch_size,
        report_json_path=nav_cf_json,
    )

    cal_sd = model.state_dict()
    ck["model"] = cal_sd
    ck["model_state_dict"] = cal_sd
    ck["frozen_phase_a_drift"] = final_drift
    ck["nav_cf_final"] = nav_cf_final
    ck["calibration"] = {
        "temp_risk_frozen": round(temp_risk_ref, 4),
        "temp_btn": round(tb_t, 4),
        "btn_nll_before_after": [round(bn0, 4), round(bn1, 4)],
        "temp_mem": round(tm_t, 4),
        "mem_nll_before_after": [round(mn0, 4), round(mn1, 4)],
        "temp_stage_done": round(tsd_t, 4),
        "stage_done_nll_before_after": [round(sdn0, 4), round(sdn1, 4)],
        "temp_skill": round(tsk_t, 4),
        "skill_nll_before_after": [round(skn0, 4), round(skn1, 4)],
    }
    torch.save(ck, best_ckpt_path)

    if args.gcs_dir:
        base_g = args.gcs_dir.rstrip("/")
        _gcs_sync_file(best_ckpt_path, f"{base_g}/checkpoints/")
        _gcs_sync_file(hist_path, f"{base_g}/logs/")
        _gcs_sync_file(nav_cf_json, f"{base_g}/logs/")

    print(
        f"[V4.1 PhaseB DONE] Saved {best_ckpt_path} | best_ep={ck['epoch']} | drift={final_drift:.1e} | "
        f"NavCF={json.dumps(nav_cf_final)} | cal={json.dumps(ck['calibration'])}",
        flush=True,
    )
    return {
        "best_ckpt": best_ckpt_path,
        "history": history,
        "calibration": ck["calibration"],
        "nav_cf_final": nav_cf_final,
        "frozen_phase_a_drift": final_drift,
    }


def _build_synthetic_zero_rgb_v41_shard(
    shard_dir: str,
    n_frames: int = 80,
    ep_base: int = 1000,
    with_human: bool = False,
    with_native_nav8: bool = True,
    with_sell: bool = False,
) -> None:
    """Create a synthetic ZERO-RGB shard exercising all V4.1 Phase-B tensors & nav-correlated steering/braking."""
    os.makedirs(shard_dir, exist_ok=True)
    rng = np.random.default_rng(20261228 + ep_base)

    # Zero-RGB: write ONLY `z_wm`, `boxes`, `road_cx`, `has_road`, `student_depth_cue_v40.npz`, `v40_meta.npz`!
    z_mm = np.memmap(os.path.join(shard_dir, "z_wm_v3_64x18x32.f16"), dtype=np.float16, mode="w+", shape=(n_frames, WM_CH, WM_H, WM_W))
    z_mm[:] = rng.normal(0.0, 0.4, size=(n_frames, WM_CH, WM_H, WM_W)).astype(np.float16)
    z_mm.flush()

    boxes_mm = np.memmap(os.path.join(shard_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="w+", shape=(n_frames, 6, 6))
    boxes_mm[:] = 0.0
    boxes_mm[:, 0] = np.array([0.52, 0.55, 0.14, 0.16, 0.0, 0.85], dtype=np.float32)
    boxes_mm.flush()

    np.zeros((n_frames,), dtype=np.float32).tofile(os.path.join(shard_dir, "teacher_road_cx.f32"))
    np.ones((n_frames,), dtype=np.uint8).tofile(os.path.join(shard_dir, "teacher_has_road.u8"))

    np.savez_compressed(
        os.path.join(shard_dir, "student_depth_cue_v40.npz"),
        total_n=np.int64(n_frames),
        student_u3=np.full((n_frames, 3), 0.35, dtype=np.float32),
        ego_speed_gt=np.full((n_frames,), 0.45, dtype=np.float32),
        has_speed_gt=np.ones((n_frames,), dtype=np.uint8),
    )

    half = n_frames // 2
    ep_id = np.where(np.arange(n_frames) < half, ep_base, ep_base + 1).astype(np.int32)
    split_id = np.where(np.arange(n_frames) < half, 0, 1).astype(np.uint8)
    ts_sec = np.array([(i if i < half else i - half) * 0.04 for i in range(n_frames)], dtype=np.float32)

    act16 = np.zeros((n_frames, ACT_DIM), dtype=np.float32)
    k6_neg = np.zeros((n_frames, ACT_DIM), dtype=np.float32)
    has_k6 = np.zeros((n_frames,), dtype=np.uint8)
    nav_cond8 = np.zeros((n_frames, NAV_COND_DIM), dtype=np.float32)
    nav_hint = np.zeros((n_frames,), dtype=np.float32)
    has_gps = np.zeros((n_frames,), dtype=np.uint8)
    is_human = np.zeros((n_frames,), dtype=np.uint8)
    is_sell = np.full((n_frames,), 1 if with_sell else 0, dtype=np.uint8)
    is_dagger = np.full((n_frames,), 1 if with_native_nav8 else 0, dtype=np.uint8)
    gs13 = np.zeros((n_frames, 13), dtype=np.uint8)
    gs13[:, 3] = 1
    risk05 = np.zeros((n_frames,), dtype=np.uint8)
    risk_soft = np.full((n_frames,), 0.08, dtype=np.float32)
    skill12 = np.zeros((n_frames,), dtype=np.int8)
    stage_done = np.zeros((n_frames,), dtype=np.float32)

    for i in range(n_frames):
        loc = i if i < half else i - half
        if with_human and (10 <= loc < 24):
            is_human[i] = 1
            act16[i, 0] = 0.05 * math.sin(loc * 0.2)
            act16[i, 4] = 0.65
            continue
        # Alternate crisp LEFT and RIGHT 90-degree turns with turn braking (`l2 > 0`)!
        if (loc // 8) % 2 == 0:
            steer = -0.75
            brake = True if (loc % 8) < 3 else False
        else:
            steer = +0.75
            brake = True if (loc % 8) < 3 else False
        act16[i, 0] = steer
        act16[i, 4] = 0.0 if brake else 0.72
        act16[i, 5] = 0.65 if brake else 0.0
        nav_hint[i] = steer
        has_gps[i] = 1
        nav_cond8[i] = np.array(
            [1.0, 0.95, steer, steer, steer * 0.7, 0.85 if brake else 0.30, steer * 0.9, 0.25],
            dtype=np.float32,
        )
        if loc % 4 == 0:
            has_k6[i] = 1
            k6_neg[i] = act16[i].copy()
            k6_neg[i, 0] = -steer
            k6_neg[i, 4] = 0.95
            k6_neg[i, 5] = 0.0
            k6_neg[i, 9] = 1.0
        if loc in (20, 21):
            risk05[i] = 1
            risk_soft[i] = 0.90
        if loc == 18:
            stage_done[i] = 1.0
        skill12[i] = int(loc % NUM_SKILLS_12)

    meta_kw: Dict[str, Any] = dict(
        total_n=np.int64(n_frames),
        ep_id=ep_id,
        split_id=split_id,
        domain_id=np.full((n_frames,), 4, dtype=np.uint8),
        ts_sec=ts_sec,
        act16=act16,
        has_action=np.ones((n_frames,), dtype=np.uint8),
        has_buttons=np.ones((n_frames,), dtype=np.uint8),
        has_risk_lbl=np.ones((n_frames,), dtype=np.uint8),
        has_nav_lbl=has_gps,
        has_stuck_lbl=np.ones((n_frames,), dtype=np.uint8),
        game_state13=gs13,
        qte_cls=np.zeros((n_frames,), dtype=np.uint8),
        nav_hint=nav_hint,
        has_gps=has_gps,
        risk_05s=risk05,
        risk_score_clean=risk_soft,
        stuck_flag=np.zeros((n_frames,), dtype=np.uint8),
        cam_pose=np.zeros((n_frames, 3), dtype=np.float32),
        policy_weight=np.ones((n_frames,), dtype=np.float32),
        tri_suppress=np.ones((n_frames,), dtype=np.uint8),
        is_cam_pose_clip=np.zeros((n_frames,), dtype=np.uint8),
        is_water_scene=np.zeros((n_frames,), dtype=np.uint8),
        drop_frame_mask=np.zeros((n_frames,), dtype=np.uint8),
        ego_speed_zero_anchor=np.zeros((n_frames,), dtype=np.uint8),
        k6_neg_act16=k6_neg,
        has_k6_neg=has_k6,
        skill_id_12=skill12,
        stage_done_verified=stage_done,
        has_stage_done_lbl=np.ones((n_frames,), dtype=np.uint8),
        audio_feat8=np.zeros((n_frames, AUDIO_FEAT_DIM), dtype=np.float32),
        has_audio=np.zeros((n_frames,), dtype=np.uint8),
        is_human_demo=is_human,
    )
    if with_native_nav8:
        meta_kw["nav_cond8"] = nav_cond8
        meta_kw["is_sell_run"] = is_sell
        meta_kw["is_dagger_v40"] = is_dagger
    np.savez_compressed(os.path.join(shard_dir, "v40_meta.npz"), **meta_kw)


def run_self_test(arch_preset: str = DEFAULT_ARCH_PRESET) -> Dict[str, Any]:
    from export_v41_coreml import load_v41_model

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="v41_phaseb_selftest_") as tmp:
        sh_legacy = os.path.join(tmp, "legacy_shard")
        sh_delta = os.path.join(tmp, "delta40_shard")
        out_dir = os.path.join(tmp, "out_v41")
        _build_synthetic_zero_rgb_v41_shard(sh_legacy, n_frames=80, ep_base=1000, with_human=True, with_native_nav8=False, with_sell=False)
        _build_synthetic_zero_rgb_v41_shard(sh_delta, n_frames=80, ep_base=9000, with_human=False, with_native_nav8=True, with_sell=True)

        # Save standalone `legacy_v41_aux.npz` to verify read-only aux backfill merge!
        aux_p = os.path.join(tmp, "legacy_v41_aux.npz")
        leg_meta = dict(np.load(os.path.join(sh_legacy, "v40_meta.npz")))
        nav8_bf = _reconstruct_partial_nav_cond8_from_meta(leg_meta, 80)
        np.savez_compressed(
            aux_p,
            total_n=np.int64(80),
            nav_cond8=nav8_bf,
            is_sell_run=np.zeros((80,), dtype=np.uint8),
            is_dagger_v40=np.zeros((80,), dtype=np.uint8),
        )

        # Save a mock V4.0 Phase-A checkpoint (uncalibrated temp_risk=1.0) + V4.0 Phase-B warmstart (calibrated 0.7167!)
        v40_m = WorldModelV40_CausalFlow_ActionChunk(arch_preset=arch_preset).eval()
        v40_m.temp_risk.fill_(1.0)
        pa_ckpt = os.path.join(tmp, "wm_v40_phase_a_physrisk_best.pt")
        pb_ckpt = os.path.join(tmp, "wm_v40_best.pt")
        torch.save({"model": v40_m.state_dict(), "arch_config": v40_m.get_arch_config()}, pa_ckpt)
        v40_m.temp_risk.fill_(0.7167)
        torch.save({"model": v40_m.state_dict(), "arch_config": v40_m.get_arch_config()}, pb_ckpt)

        ns = argparse.Namespace(
            shard=[f"{sh_legacy}::{aux_p}", sh_delta],
            phase_a_ckpt=pa_ckpt,
            warmstart_phase_b_ckpt=pb_ckpt,
            out_dir=out_dir,
            bundle_dir="",
            gcs_dir="",
            arch_preset=arch_preset,
            save_prefix="wm_v41",
            epochs=2,
            samples_per_epoch=24,
            val_max_samples=32,
            nav_cf_samples=24,
            batch_size=8,
            lr=5.0e-4,
            human_weight=4.5,
            nav_dropout_p=0.20,
            workers=0,
            use_mps=False,
        )
        res = run_v41_phaseb_training(ns)
        assert res["frozen_phase_a_drift"] == 0.0
        assert res["nav_cf_final"]["r2_l2_simultaneous_count"] == 0
        assert res["nav_cf_final"]["nav_zero_at_zero_max"] == 0.0
        assert abs(res["calibration"]["temp_risk_frozen"] - 0.7167) < 1e-4

        # Verify saved `wm_v41_best.pt` loads cleanly into `export_v41_coreml.load_v41_model`!
        m_rel, cls_name = load_v41_model(res["best_ckpt"], arch_preset=arch_preset)
        assert abs(float(m_rel.temp_risk.item()) - 0.7167) < 1e-4
        for name, t in m_rel.state_dict().items():
            assert torch.isfinite(t).all(), f"Non-finite saved tensor: {name}"

        summary = {
            "status": "PASS",
            "elapsed_sec": round(time.time() - t0, 2),
            "reloaded_class": cls_name,
            "epochs_run": len(res["history"]),
            "frozen_phase_a_drift": res["frozen_phase_a_drift"],
            "temp_risk_frozen": res["calibration"]["temp_risk_frozen"],
            "nav_cf_final": res["nav_cf_final"],
            "ep2_score": res["history"][-1]["score"],
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="WorldModel V4.1 Phase-B Frozen-Physics NavCond+SinglePedal Trainer")
    ap.add_argument("--shard", action="append", default=[], help="Shard dir or `<dir>::<aux_npz>` (repeatable)")
    ap.add_argument("--phase-a-ckpt", default="", help="Frozen V4.0 Phase-A Ep 8 checkpoint (wm_v40_phase_a_physrisk_best.pt)")
    ap.add_argument("--warmstart-phase-b-ckpt", default="", help="Optional V4.0 Phase-B warmstart (wm_v40_best.pt)")
    ap.add_argument("--out-dir", default="world_model/v41_trained")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--arch-preset", default=DEFAULT_ARCH_PRESET, choices=list(V40_ARCH_PRESETS.keys()))
    ap.add_argument("--save-prefix", default="wm_v41")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--val-max-samples", type=int, default=4500)
    ap.add_argument("--nav-cf-samples", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--human-weight", type=float, default=4.5)
    ap.add_argument("--nav-dropout-p", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--use-mps", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(arch_preset=args.arch_preset)
        return

    run_v41_phaseb_training(args)


if __name__ == "__main__":
    main()
