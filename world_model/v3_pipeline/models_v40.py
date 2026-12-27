#!/usr/bin/env python3
"""
GTA 6 V4.0 World Model Architecture (`models_v40.py`):
`WorldModelV40_CausalFlow_ActionChunk` — Strictly additive & isolated from V3.0 / V3.1 / V3.2 / V3.3
(`models_v3.py`, `models_v32.py`, `models_v33.py` remain 100% untouched).

Core V4.0 Architectural Innovations (Scaled ~17M Default Preset, Pure-ANE FP16 < 2.1 ms B=1, < 3.3 ms B=3):
  1. Scaled Exogenous Causal RoPE Backbone + Multi-Scale `18x32` + `9x16` Spatial Dynamics U-Net:
     - Configurable presets (`"3m"`, `"12m"`, `"17m"` [default], `"24m"`), keeping `head_dim == 64`
       so Continuous-Time RoPE `[B, 8, 32]` remains 100% drop-in compatible with V3.3 / Swift.
     - Multi-scale `18x32` + `9x16` U-Net bottlenecks in ALL THREE physics dynamics paths:
         (a) `flow_inertia(h_now, z_now, z_vel, dt_k)` — strictly action-blind (`d/d(a_exec) === 0`),
         (b) `delta_flow_action(z_now.detach(), a_exec, ego_speed.detach(), dt_k)` — strictly bias-free
             homogeneous multiplicative gating over `K` learned multi-scale spatial kinematic basis fields
             so `delta_flow_action(..., a_exec=0) === 0.0` identically (`< 1e-7` FP32 & exact `0.0` FP16/ANE!),
         (c) `warp_res(z_warped, flow_2d)` — multi-scale `18x32` + `9x16` disocclusion residual refiner
             (tightly bounded by `0.35 * tanh(...)`) for crisp multi-step closed-loop autoregressive dreams!
  2. Optional Zero-at-Zero `audio_feat8` Fusion + Exogenous `flowYawRate` Auxiliary Head:
     - Bias-free `audio_enc` (`audio_feat8 == 0` or `None` => exact `0.0` residual, zero shift on silent clips!).
     - Exogenous `flow_yaw_head` predicts `flow_yaw_rate [B, 1]` in `(-2, 2)` from `(h_now, flow_1f_stats)`.
  3. `H=4` Continuous Action Chunking (`act_chunk [B, 4, 6]`, `act_cont = act_chunk[:, 0]`) +
     `12-SF Skill Router` (`skill_logits [B, 12]`) + Calibrated `stage_done_prob [B, 1]`.
  4. Pure-Physics Locked 11D Exogenous `phys_risk_net` (`[depth_cue(6), ego_speed(2), flow_div_3band(3)]`)
     + Clean Two-Phase Decoupling (`set_training_phase("A" | "B")`) guaranteeing `0.000000` physics drift!
  5. Training-Only (0.00 ms ANE) Closed-Loop Rollout Critics:
     - `InverseDynamicsDiscriminatorV40` (`D_IDM(z_0, z_{+5}) -> a_hat_5f [B, 6]`) with EMA helper.
     - `SpectralNormLatentPatchCriticV40` (`D_real(z_t, z_{t+1} - z_t) -> patch logits + features`)
       using `spectral_norm` for collapse-free realistic + action-distinguishable 5-step rollouts!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

# Allow importing `models_v40` even in lightweight PyTorch envs without `timm` when `VisionV3` isn't instantiated
try:
    import timm as _timm_check  # noqa: F401
except ImportError:
    _stub = types.ModuleType("timm")
    def _missing_timm(*_a, **_kw):
        raise ImportError("timm is required to instantiate VisionV3_ConvNeXtFemto (use world_model/.venv_v40/bin/python)")
    _stub.create_model = _missing_timm  # type: ignore[attr-defined]
    sys.modules["timm"] = _stub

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
    MATRYOSHKA_DESC_CH,
    UnitDiskStickHeadFP16,
    CausalRoPETemporalBlock,
    FiLMDWSepResBlock2D,
    VisionV3_ConvNeXtFemto,
    compute_continuous_rope,
)
from models_v32 import (
    DEPTH_CUE_DIM,
    compute_depth_cue_3band_np,
    compute_depth_cue_3band_torch,
    assemble_depth_cue_6d,
)
from models_v33 import (
    PHYS_RISK_DIM,
    FLOW_ROI_Y0,
    FLOW_ROI_Y1,
    FLOW_BANDS_X,
    make_align_corners_false_grid,
    warp_with_norm_flow,
    compute_flow_looming_3band,
)

ACTION_CHUNK_H = 4
ACTION_CONT_DIM = 6
ACTION_FLOW_BASIS_K = 16
NUM_SKILLS_12 = 12
AUDIO_FEAT_DIM = 8

# Canonical V4.0 Architecture Presets (all keep `d_model // n_heads == 64` for 100% V3/Swift RoPE parity!)
V40_ARCH_PRESETS: Dict[str, Dict[str, Any]] = {
    "3m": {
        "d_model": 256,
        "d_mem": 128,
        "n_heads": 4,
        "n_layers": 3,
        "inertia_ch": 64,
        "inertia_blocks_n": 3,
        "use_unet_9x16": False,
        "unet_bn_ch": 96,
        "sp_delta_ch": 48,
        "k_basis": 8,
        "delta_use_unet_9x16": False,
        "warp_res_ch": 64,
        "warp_use_unet_9x16": False,
        "kv_mid_ch": 128,
        "trunk_hid": 224,
        "chunk_hid": 96,
        "skill_hid": 128,
        "z_vis_ch": 48,
    },
    "12m": {
        "d_model": 384,
        "d_mem": 192,
        "n_heads": 6,
        "n_layers": 6,
        "inertia_ch": 128,
        "inertia_blocks_n": 4,
        "use_unet_9x16": True,
        "unet_bn_ch": 192,
        "sp_delta_ch": 96,
        "k_basis": 12,
        "delta_use_unet_9x16": True,
        "warp_res_ch": 112,
        "warp_use_unet_9x16": True,
        "kv_mid_ch": 192,
        "trunk_hid": 384,
        "chunk_hid": 128,
        "skill_hid": 160,
        "z_vis_ch": 64,
    },
    # Default V4.0 Production Sweet Spot (~17.33M params, Pure-ANE FP16 < 2.1 ms B=1, < 3.3 ms B=3!)
    "17m": {
        "d_model": 448,
        "d_mem": 224,
        "n_heads": 7,
        "n_layers": 6,
        "inertia_ch": 160,
        "inertia_blocks_n": 4,
        "use_unet_9x16": True,
        "unet_bn_ch": 224,
        "sp_delta_ch": 112,
        "k_basis": 16,
        "delta_use_unet_9x16": True,
        "warp_res_ch": 128,
        "warp_use_unet_9x16": True,
        "kv_mid_ch": 224,
        "trunk_hid": 448,
        "chunk_hid": 128,
        "skill_hid": 192,
        "z_vis_ch": 64,
    },
    "24m": {
        "d_model": 512,
        "d_mem": 256,
        "n_heads": 8,
        "n_layers": 8,
        "inertia_ch": 192,
        "inertia_blocks_n": 4,
        "use_unet_9x16": True,
        "unet_bn_ch": 288,
        "sp_delta_ch": 128,
        "k_basis": 16,
        "delta_use_unet_9x16": True,
        "warp_res_ch": 160,
        "warp_use_unet_9x16": True,
        "kv_mid_ch": 256,
        "trunk_hid": 512,
        "chunk_hid": 128,
        "skill_hid": 192,
        "z_vis_ch": 64,
    },
}
DEFAULT_ARCH_PRESET = "17m"

# Canonical 12 Live SFs in `config/fsm/*.js` (0..11; -1 reserved for unlabeled frames in metadata)
SKILL_NAMES_12: Tuple[str, ...] = (
    "opt_a_driving_shield",      # 0: 3-in-1 Corridor Driving SF & Option-A Safety Shield (incl. opt_a_toggle_shield)
    "lock_and_approach_target",  # 1: 3-Phase Closed-Loop On-Foot Target Lock & Door Approach
    "steal_car",                 # 2: Car Entry / Door Prompt Triangle & Vehicle Theft Sub-Orchestrator
    "qte_lockpick",              # 3: 6-Step (R) Lockpick / Ignition Ring QTE
    "qte_mash_square",           # 4: Break-Window / Square-Mash QTE
    "switch_seat",               # 5: Passenger-to-Driver Seat Switch D-Pad QTE
    "k3_hotwire",                # 6: K3 Vehicle Ignition / Circle-Mash + Sweep Hotwire QTE
    "set_paynspray_waypoint",    # 7: Order-Independent Pause-Map Pay 'n' Spray GPS Waypoint Macro
    "navigate_menu_atlas",       # 8: Dynamic Multi-Slot Visual Menu Atlas Navigator
    "sell_car_menu",             # 9: Pay 'n' Spray Sell Confirmation Menu Navigator
    "qte_prompt_guard",          # 10: Generic CV Interactive Prompt Guard
    "steal_and_sell_car",        # 11: Top-Level Mission Orchestrator (`main_loop` / `steal_and_sell_car`)
)

SKILL_NAME_TO_ID_12: Dict[str, int] = {name: idx for idx, name in enumerate(SKILL_NAMES_12)}

_SKILL_ALIASES_12: Dict[str, int] = {
    **SKILL_NAME_TO_ID_12,
    "opt_a_toggle_shield": 0,
    "corridor_sf_drive": 0,
    "sysid_pack_a_nearmiss_brake_swerve": 0,
    "sysid_pack_b_scurve_accel": 0,
    "sysid_pack_c_curb_parallel": 0,
    "driving": 0,
    "acquire_target": 1,
    "approach_flank": 1,
    "dock_at_door": 1,
    "move_to_car": 1,
    "scan_for_car": 1,
    "door_prompt_triangle": 2,
    "steal_hold_tri": 2,
    "steal_wake_cam": 2,
    "qte_hold_tri": 2,
    "lockpick": 3,
    "steal_break_window": 4,
    "mash_square": 4,
    "qte_mash_circle": 6,
    "hotwire": 6,
    "map_waypoint": 7,
    "paynspray_waypoint": 7,
    "menu_visual_atlas": 8,
    "sell_menu": 9,
    "prompt_guard": 10,
    "main_loop": 11,
}


def resolve_skill_id_12(skill_or_tag: str, call_stack=None, stage: str = "") -> int:
    """
    Deterministically map an active Minimal-FSM `callStack`, skill name, or `fsmTag`
    onto `0..11` (`SKILL_NAMES_12`), returning `-1` when no skill label is identifiable.
    """
    if isinstance(call_stack, (list, tuple)):
        for node in reversed(call_stack):
            key = str(node or "").strip().lower()
            if key in _SKILL_ALIASES_12 and key not in ("main_loop", "steal_and_sell_car"):
                return _SKILL_ALIASES_12[key]

    raw = str(skill_or_tag or "").strip().lower()
    if raw.startswith("pos:") or raw.startswith("neg:"):
        raw = raw[4:]
    if raw in _SKILL_ALIASES_12:
        return _SKILL_ALIASES_12[raw]

    for sub, idx in (
        ("switch_seat", 5),
        ("lockpick", 3),
        ("hotwire", 6),
        ("mash_square", 4),
        ("break_window", 4),
        ("paynspray", 7),
        ("waypoint", 7),
        ("menu_atlas", 8),
        ("navigate_menu", 8),
        ("sell_car_menu", 9),
        ("sell_menu", 9),
        ("lock_and_approach", 1),
        ("lock_acquire", 1),
        ("lock_approach", 1),
        ("lock_dock", 1),
        ("door_prompt", 2),
        ("steal_hold_tri", 2),
        ("steal_wake_cam", 2),
        ("prompt_guard", 10),
        ("corridor_sf", 0),
        ("opt_a_", 0),
        ("upper_hood_", 0),
        ("ego_stuck_rev", 0),
    ):
        if sub in raw:
            return idx

    st = str(stage or "").strip().lower()
    if st in _SKILL_ALIASES_12:
        return _SKILL_ALIASES_12[st]

    if isinstance(call_stack, (list, tuple)):
        for node in reversed(call_stack):
            key = str(node or "").strip().lower()
            if key in _SKILL_ALIASES_12:
                return _SKILL_ALIASES_12[key]
    return -1


def flip_action_horizontal(a_exec: torch.Tensor) -> torch.Tensor:
    """
    Mirror a 6D or 16D DualSense action vector (2D `[B, D]` or 3D `[B, K, D]`) across screen x-axis:
      `LX -> -LX` (idx 0), `RX -> -RX` (idx 2), and if 16D buttons are present,
      swap `R1 <-> L1` (idx 10 <-> 11) and `dpad_left <-> dpad_right` (idx 14 <-> 15).
    """
    a_flip = a_exec.clone()
    a_flip[..., 0] = -a_exec[..., 0]
    if a_exec.shape[-1] >= 3:
        a_flip[..., 2] = -a_exec[..., 2]
    if a_exec.shape[-1] >= 16:
        a_flip[..., 10] = a_exec[..., 11]
        a_flip[..., 11] = a_exec[..., 10]
        a_flip[..., 14] = a_exec[..., 15]
        a_flip[..., 15] = a_exec[..., 14]
    return a_flip


class ZeroAtZeroAudioEncoder(nn.Module):
    """
    Strictly zero-at-zero optional 8D acoustic cue encoder (`[rmsDb, engineRpm, crashImpact,
    scrape, tireScreech, siren, horn, npcYell]`).
    Mathematical invariant: `forward(zeros) === 0.0` identically in FP32 and FP16/ANE so frames
    without audio telemetry experience ZERO distribution shift!
    """

    def __init__(self, in_dim: int = AUDIO_FEAT_DIM, out_dim: int = 512, hid_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hid_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hid_dim, hid_dim, bias=True),
        )
        self.fc2 = nn.Linear(hid_dim, out_dim, bias=False)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.08)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)

    def forward(self, audio_feat8: torch.Tensor) -> torch.Tensor:
        h = self.fc1(audio_feat8)  # exact 0.0 when audio_feat8 == 0
        g = 1.0 + 0.5 * torch.tanh(self.gate(audio_feat8))
        return self.fc2(h * g)  # exact 0.0 when audio_feat8 == 0


class MultiScaleWarpResidualRefiner(nn.Module):
    """
    Multi-scale `18x32` + `9x16` U-Net disocclusion residual refiner for `z_next_pred`.
    Refines `z_warped` cleanly after `F.grid_sample`, bounded strictly by `0.35 * tanh(...)`
    so bilinear optical-flow warping MUST carry primary scene motion (zero MSE blur cheating!).
    100% static Pure-ANE FP16 ops.
    """

    def __init__(self, wm_ch: int = WM_CH, hid_ch: int = 128, use_unet_9x16: bool = True):
        super().__init__()
        self.use_unet_9x16 = bool(use_unet_9x16)
        self.in_block = nn.Sequential(
            nn.Conv2d(wm_ch + 2, hid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hid_ch),
            nn.SiLU(),
        )
        if self.use_unet_9x16:
            bn_ch = int(hid_ch * 1.5)
            self.down_9x16 = nn.Sequential(
                nn.Conv2d(hid_ch, bn_ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(bn_ch),
                nn.SiLU(),
                nn.Conv2d(bn_ch, bn_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(bn_ch),
                nn.SiLU(),
            )
            self.up_fuse = nn.Sequential(
                nn.Conv2d(hid_ch + bn_ch, hid_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(hid_ch),
                nn.SiLU(),
            )
        else:
            self.down_9x16 = None
            self.up_fuse = None

        self.out_conv = nn.Conv2d(hid_ch, wm_ch, kernel_size=3 if self.use_unet_9x16 else 1, padding=1 if self.use_unet_9x16 else 0, bias=True)
        nn.init.zeros_(self.out_conv.bias)
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=0.01)

    def forward(self, z_warped: torch.Tensor, flow_2d: torch.Tensor) -> torch.Tensor:
        h = self.in_block(torch.cat([z_warped, flow_2d], dim=1))
        if self.use_unet_9x16 and self.down_9x16 is not None and self.up_fuse is not None:
            bn = self.down_9x16(h)
            bn_up = F.interpolate(bn, size=(WM_H, WM_W), mode="bilinear", align_corners=False)
            h = h + 0.5 * self.up_fuse(torch.cat([h, bn_up], dim=1))
        return 0.35 * torch.tanh(self.out_conv(h))


class HomogeneousActionDeltaFlowHead(nn.Module):
    """
    Bias-Free Multi-Scale (`18x32` + `9x16`) Homogeneous Action-Causal Optical Flow Head:
      `delta_flow_action(z_now_det, a_exec, ego_speed_det, dt_k) -> [B, 2, 18, 32]`

    Mathematical Guarantee:
      1. Spatial branch builds `K` bounded 2D kinematic basis flow fields `B_fields [B, 2, K, 18, 32]`
         from `(z_now.detach(), coord_grid, ego_speed.detach(), dt_k)` using a multi-scale `18x32` + `9x16`
         U-Net — 100% independent of `a_exec`.
      2. Action drive branch computes:
           `g_lin = W1 @ a_ctrl`                     (STRICTLY `bias=False`, exact 0 at `a_ctrl = 0`!)
           `gate  = 1.0 + 0.5 * tanh(MLP([a_ctrl, ego_speed_det, dt_k]))`
           `coeff = W2 @ (g_lin * gate)`             (STRICTLY `bias=False`, exact 0 at `a_ctrl = 0`!)
      3. `delta_flow = max_act_disp(dt_k) * sum_k(B_fields[:, :, k] * coeff[:, k])`
         => When `a_exec == 0`, `g_lin === 0` -> `coeff === 0` -> `delta_flow === 0.0` identically
            (0.00000000 in FP32, FP16, TorchScript, and CoreML Pure-ANE — zero LUT zero-offset!),
            while maintaining non-zero first-order gradient `d(delta_flow)/d(a_exec)|_{a=0} != 0` from Step 0!
    """

    def __init__(
        self,
        wm_ch: int = WM_CH,
        sp_ch: int = 112,
        act_dim: int = ACT_DIM,
        k_basis: int = ACTION_FLOW_BASIS_K,
        use_unet_9x16: bool = True,
    ):
        super().__init__()
        self.wm_ch = wm_ch
        self.sp_ch = sp_ch
        self.act_dim = act_dim
        self.k_basis = k_basis
        self.use_unet_9x16 = bool(use_unet_9x16)

        self.spatial_stem = nn.Sequential(
            nn.Conv2d(wm_ch + 2, sp_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(sp_ch),
            nn.SiLU(),
            nn.Conv2d(sp_ch, sp_ch, kernel_size=3, padding=1, groups=sp_ch, bias=False),
            nn.Conv2d(sp_ch, sp_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(sp_ch),
            nn.SiLU(),
        )
        if self.use_unet_9x16:
            bn_ch = int(sp_ch * 1.5)
            self.sp_unet_down = nn.Sequential(
                nn.Conv2d(sp_ch, bn_ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(bn_ch),
                nn.SiLU(),
                nn.Conv2d(bn_ch, bn_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(bn_ch),
                nn.SiLU(),
            )
            self.sp_unet_up = nn.Sequential(
                nn.Conv2d(sp_ch + bn_ch, sp_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(sp_ch),
                nn.SiLU(),
            )
        else:
            self.sp_unet_down = None
            self.sp_unet_up = None

        self.spdt_film = nn.Sequential(
            nn.Linear(4, sp_ch),
            nn.SiLU(),
            nn.Linear(sp_ch, sp_ch * 2),
        )
        self.basis_out = nn.Conv2d(sp_ch, 2 * k_basis, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.basis_out.bias)
        nn.init.normal_(self.basis_out.weight, mean=0.0, std=0.025)

        act_hid = 64 if sp_ch >= 96 else 32
        self.act_lin1 = nn.Linear(act_dim, act_hid, bias=False)
        self.act_mod = nn.Sequential(
            nn.Linear(act_dim + 4, act_hid, bias=True),
            nn.SiLU(),
            nn.Linear(act_hid, act_hid, bias=True),
        )
        self.act_lin2 = nn.Linear(act_hid, k_basis, bias=False)
        nn.init.normal_(self.act_lin1.weight, mean=0.0, std=0.12)
        nn.init.normal_(self.act_lin2.weight, mean=0.0, std=0.12)

    def forward(
        self,
        z_now_det: torch.Tensor,
        coord_grid: torch.Tensor,
        a_exec: torch.Tensor,
        ego_speed_det: torch.Tensor,
        dt_k: torch.Tensor,
    ) -> torch.Tensor:
        B = z_now_det.shape[0]
        if not torch.jit.is_tracing() and a_exec.shape[-1] < self.act_dim:
            pad = torch.zeros(
                (B, self.act_dim - a_exec.shape[-1]),
                device=a_exec.device,
                dtype=a_exec.dtype,
            )
            a_full = torch.cat([a_exec, pad], dim=-1)
        else:
            a_full = a_exec[:, : self.act_dim]

        dt_c = dt_k.clamp(0.01, 1.20)
        sp_dt = torch.cat([ego_speed_det, dt_c, dt_c * dt_c], dim=-1)  # [B, 4]

        coords = coord_grid.expand(B, -1, -1, -1)
        h_sp = self.spatial_stem(torch.cat([z_now_det, coords], dim=1))
        if self.use_unet_9x16 and self.sp_unet_down is not None and self.sp_unet_up is not None:
            bn = self.sp_unet_down(h_sp)
            bn_up = F.interpolate(bn, size=(WM_H, WM_W), mode="bilinear", align_corners=False)
            h_sp = h_sp + 0.5 * self.sp_unet_up(torch.cat([h_sp, bn_up], dim=1))

        gamma_s, beta_s = self.spdt_film(sp_dt).chunk(2, dim=-1)
        h_sp = F.silu(
            h_sp * (1.0 + 0.35 * torch.tanh(gamma_s.reshape(B, self.sp_ch, 1, 1)))
            + 0.35 * beta_s.reshape(B, self.sp_ch, 1, 1)
        )

        basis_learned = torch.tanh(self.basis_out(h_sp)).reshape(B, 2, self.k_basis, WM_H, WM_W)

        # Homogeneous zero-at-zero action drive `[B, K]`
        g_lin = self.act_lin1(a_full)  # exact 0.0 when a_full == 0
        g_gate = 1.0 + 0.50 * torch.tanh(self.act_mod(torch.cat([a_full, sp_dt], dim=-1)))
        coeff = self.act_lin2(g_lin * g_gate)  # exact 0.0 when a_full == 0

        max_act_disp = (0.13 + 1.45 * dt_c).clamp(0.13, 1.05).reshape(B, 1, 1, 1)
        raw_df = (basis_learned * coeff.reshape(B, 1, self.k_basis, 1, 1)).sum(dim=2)
        return max_act_disp * raw_df


class WorldModelV40_CausalFlow_ActionChunk(nn.Module):
    """
    V4.0 Scaled World Model (Default `"17m"` preset ≈ `~17.5M` deploy params, 100% Pure-ANE FP16 static graph):
      - Scaled Causal RoPE Temporal Backbone (`d_model=512, L=6, H=8`, `head_dim=64`).
      - Multi-Scale `18x32` + `9x16` Spatial Dynamics U-Net for `flow_inertia`, `delta_flow_action`, and `warp_res`.
      - Exact Homogeneous Zero-at-Zero Action-Causal Optical Flow Decomposition (`delta_flow(a=0) === 0.0`).
      - Optional Zero-at-Zero `audio_feat8` Fusion + Exogenous `flowYawRate` Auxiliary Head.
      - `H=4` Continuous Action Chunking (`act_chunk [B, 4, 6]`, `act_cont = act_chunk[:, 0]`).
      - `12-SF Skill Router` (`skill_logits [B, 12]`) + Calibrated `stage_done_prob [B, 1]`.
      - Pure-Physics Locked 11D Exogenous `phys_risk_net` (`[depth_cue(6), ego_speed(2), flow_div_3band(3)]`).
      - Decoupled Exogenous Physics Backbone + Control Adapter for zero-drift Two-Phase training.
    """

    def __init__(
        self,
        arch_preset: str = DEFAULT_ARCH_PRESET,
        d_model: Optional[int] = None,
        d_mem: Optional[int] = None,
        n_heads: Optional[int] = None,
        n_layers: Optional[int] = None,
        inertia_ch: Optional[int] = None,
        inertia_blocks_n: Optional[int] = None,
        use_unet_9x16: Optional[bool] = None,
        unet_bn_ch: Optional[int] = None,
        sp_delta_ch: Optional[int] = None,
        k_basis: Optional[int] = None,
        delta_use_unet_9x16: Optional[bool] = None,
        warp_res_ch: Optional[int] = None,
        warp_use_unet_9x16: Optional[bool] = None,
        kv_mid_ch: Optional[int] = None,
        trunk_hid: Optional[int] = None,
        chunk_hid: Optional[int] = None,
        skill_hid: Optional[int] = None,
        z_vis_ch: Optional[int] = None,
        chunk_h: int = ACTION_CHUNK_H,
        num_skills: int = NUM_SKILLS_12,
        dropout: float = 0.25,
    ):
        super().__init__()
        if arch_preset not in V40_ARCH_PRESETS:
            raise ValueError(f"Unknown arch_preset={arch_preset!r}; expected one of {tuple(V40_ARCH_PRESETS.keys())}")
        cfg = dict(V40_ARCH_PRESETS[arch_preset])
        overrides = {
            "d_model": d_model,
            "d_mem": d_mem,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "inertia_ch": inertia_ch,
            "inertia_blocks_n": inertia_blocks_n,
            "use_unet_9x16": use_unet_9x16,
            "unet_bn_ch": unet_bn_ch,
            "sp_delta_ch": sp_delta_ch,
            "k_basis": k_basis,
            "delta_use_unet_9x16": delta_use_unet_9x16,
            "warp_res_ch": warp_res_ch,
            "warp_use_unet_9x16": warp_use_unet_9x16,
            "kv_mid_ch": kv_mid_ch,
            "trunk_hid": trunk_hid,
            "chunk_hid": chunk_hid,
            "skill_hid": skill_hid,
            "z_vis_ch": z_vis_ch,
        }
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

        self.arch_preset = arch_preset
        self.d_model = int(cfg["d_model"])
        self.d_mem = int(cfg["d_mem"])
        self.n_heads = int(cfg["n_heads"])
        self.n_layers = int(cfg["n_layers"])
        assert self.d_model % self.n_heads == 0, f"d_model={self.d_model} not divisible by n_heads={self.n_heads}"
        self.head_dim = self.d_model // self.n_heads
        self.inertia_ch = int(cfg["inertia_ch"])
        self.inertia_blocks_n = int(cfg["inertia_blocks_n"])
        self.use_unet_9x16 = bool(cfg["use_unet_9x16"])
        self.unet_bn_ch = int(cfg["unet_bn_ch"])
        self.sp_delta_ch = int(cfg["sp_delta_ch"])
        self.k_basis = int(cfg["k_basis"])
        self.delta_use_unet_9x16 = bool(cfg["delta_use_unet_9x16"])
        self.warp_res_ch = int(cfg["warp_res_ch"])
        self.warp_use_unet_9x16 = bool(cfg["warp_use_unet_9x16"])
        self.kv_mid_ch = int(cfg["kv_mid_ch"])
        self.trunk_hid = int(cfg["trunk_hid"])
        self.chunk_hid = int(cfg["chunk_hid"])
        self.skill_hid = int(cfg["skill_hid"])
        self.z_vis_ch = int(cfg["z_vis_ch"])
        self.chunk_h = int(chunk_h)
        self.num_skills = int(num_skills)
        self.dropout = float(dropout)

        self.register_buffer("dt_freqs", torch.tensor([1.0, 3.0, 8.0, 20.0]) * math.pi, persistent=True)
        causal = torch.triu(torch.full((8, 8), -1e4), diagonal=1)
        self.register_buffer("causal_bias", causal.reshape(1, 1, 8, 8), persistent=True)
        self.register_buffer("base_grid", make_align_corners_false_grid(WM_H, WM_W), persistent=True)

        # Post-hoc validation calibration temperatures
        self.register_buffer("temp_risk", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_btn", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_mem", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_stage_done", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_skill", torch.tensor([1.0], dtype=torch.float32), persistent=True)

        # ---------------------------------------------------------------------
        # Phase-A Exogenous Physics & Causal Temporal Backbone
        # (Unconditioned by planner `intent_vec` / `nav_hint` so freezing Phase-A
        #  keeps `h_now`, `ego_speed`, `flow_yaw_rate`, `flow_inertia`,
        #  `delta_flow_action`, `warp_res`, and `PhysRisk11` 100% drift-free!)
        # ---------------------------------------------------------------------
        self.z_vis = nn.Sequential(
            nn.Conv2d(WM_CH, WM_CH, 3, padding=1, groups=WM_CH, bias=False),
            nn.Conv2d(WM_CH, self.z_vis_ch, 1, bias=False),
            nn.BatchNorm2d(self.z_vis_ch),
            nn.SiLU(),
        )
        self.vis_proj = nn.Linear(self.z_vis_ch * 12, self.d_model)
        self.act_proj = nn.Linear(ACT_DIM, 64)
        self.dt_proj = nn.Linear(8, 32)
        self.tok_fuse = nn.Sequential(
            nn.Linear(self.d_model + 64 + 32, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Optional zero-at-zero acoustic feature fusion (`audio_feat8 [B, 8]` -> `[B, d_model]`)
        self.audio_enc = ZeroAtZeroAudioEncoder(AUDIO_FEAT_DIM, self.d_model, hid_dim=64)

        self.temporal = nn.ModuleList(
            [CausalRoPETemporalBlock(self.d_model, self.n_heads, dropout) for _ in range(self.n_layers)]
        )

        # Explicit Ego Speedometer Head strictly on exogenous `h_now` -> [ego_speed_norm in (0,1), closing_rate_C in (-1,1)]
        self.ego_speed_head = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        nn.init.constant_(self.ego_speed_head[-1].bias, 0.0)

        # Exogenous Flow Yaw Rate Auxiliary Head (`[h_now, flow_1f_stats(4)]` -> `flow_yaw_rate` in `(-2, 2)`)
        self.flow_yaw_head = nn.Sequential(
            nn.Linear(self.d_model + 4, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.flow_yaw_head[-1].bias)

        # Coordinate grid `[1, 2, 18, 32]`
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, WM_H), torch.linspace(-1, 1, WM_W), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=True)

        # V4.0 Action-Blind Multi-Scale Inertia Optical Flow Branch (`18x32` + `9x16` U-Net)
        # NEVER sees `a_exec`!
        self.inertia_in = nn.Sequential(
            nn.Conv2d(WM_CH * 2 + 2, self.inertia_ch, 1, bias=False),
            nn.BatchNorm2d(self.inertia_ch),
            nn.SiLU(),
        )
        cond_mid = max(144, self.inertia_ch * 2)
        self.inertia_cond = nn.Sequential(
            nn.Linear(self.d_model + 1, cond_mid),
            nn.SiLU(),
            nn.Linear(cond_mid, self.inertia_ch * 2 * self.inertia_blocks_n),
        )
        self.inertia_blocks = nn.ModuleList([FiLMDWSepResBlock2D(self.inertia_ch) for _ in range(self.inertia_blocks_n)])
        if self.use_unet_9x16:
            self.inertia_unet_down = nn.Sequential(
                nn.Conv2d(self.inertia_ch, self.unet_bn_ch, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(self.unet_bn_ch),
                nn.SiLU(),
                nn.Conv2d(self.unet_bn_ch, self.unet_bn_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(self.unet_bn_ch),
                nn.SiLU(),
            )
            self.inertia_unet_up = nn.Sequential(
                nn.Conv2d(self.unet_bn_ch + self.inertia_ch, self.inertia_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(self.inertia_ch),
                nn.SiLU(),
            )
        else:
            self.inertia_unet_down = None
            self.inertia_unet_up = None

        flow_mid = 64 if self.inertia_ch >= 128 else 32
        self.inertia_flow_out = nn.Sequential(
            nn.Conv2d(self.inertia_ch, flow_mid, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(flow_mid, 2, 3, padding=1),
        )
        nn.init.zeros_(self.inertia_flow_out[-1].bias)
        nn.init.normal_(self.inertia_flow_out[-1].weight, mean=0.0, std=0.01)

        # V4.0 Homogeneous Zero-at-Zero Multi-Scale Action-Causal Flow Branch
        self.action_delta_flow = HomogeneousActionDeltaFlowHead(
            wm_ch=WM_CH,
            sp_ch=self.sp_delta_ch,
            act_dim=ACT_DIM,
            k_basis=self.k_basis,
            use_unet_9x16=self.delta_use_unet_9x16,
        )

        # Multi-Scale Bounded Disocclusion Residual Refiner after bilinear `grid_sample` warp
        self.warp_res = MultiScaleWarpResidualRefiner(
            wm_ch=WM_CH,
            hid_ch=self.warp_res_ch,
            use_unet_9x16=self.warp_use_unet_9x16,
        )

        # V3.3/V4.0 PURE-PHYSICS LOCKED 11D EXOGENOUS RISK HEAD (ZERO visual texture & ZERO a_last shortcut!)
        # Input: [depth_cue(6), ego_speed.detach()(2), flow_div_3band.detach()(3)] = 11 scalars
        self.phys_risk_net = nn.Sequential(
            nn.Linear(PHYS_RISK_DIM, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(48, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(24, 1),
        )

        # ---------------------------------------------------------------------
        # Phase-B Control, Memory, H=4 Action Chunking & 12-SF Skill Router
        # ---------------------------------------------------------------------
        self.intent_proj = nn.Sequential(nn.Linear(INTENT_DIM, 128), nn.SiLU())
        ctrl_mid = min(self.trunk_hid, 384)
        self.ctrl_adapter = nn.Sequential(
            nn.Linear(self.d_model * 3 + 128 + NAV_HINT_DIM, ctrl_mid),
            nn.LayerNorm(ctrl_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ctrl_mid, self.d_model),
        )
        nn.init.zeros_(self.ctrl_adapter[-1].bias)
        nn.init.normal_(self.ctrl_adapter[-1].weight, mean=0.0, std=0.02)

        self.spatial_kv = nn.Sequential(
            nn.Conv2d(WM_CH * 2 + 2, self.kv_mid_ch, 1, bias=False),
            nn.BatchNorm2d(self.kv_mid_ch),
            nn.SiLU(),
            nn.Conv2d(self.kv_mid_ch, self.kv_mid_ch, 3, padding=1, groups=self.kv_mid_ch, bias=False),
            nn.Conv2d(self.kv_mid_ch, self.d_model, 1, bias=False),
            nn.BatchNorm2d(self.d_model),
            nn.SiLU(),
        )
        self.q_act = nn.Linear(self.d_model, self.d_model)
        self.q_stuck = nn.Linear(self.d_model, self.d_model)

        # 32-Slot Ego-Centric Object Memory Cross-Attention
        self.mem_kv = nn.Sequential(
            nn.Linear(OBJ_MEM_DIM, self.d_mem),
            nn.LayerNorm(self.d_mem),
            nn.SiLU(),
            nn.Linear(self.d_mem, self.d_mem * 2),
        )
        self.q_mem = nn.Linear(self.d_model + 128, self.d_mem)

        # Control Trunk + H=4 Continuous Action Chunking (`act_chunk [B, 4, 6]`)
        head_drop = max(dropout, 0.25)
        self.act_trunk = nn.Sequential(
            nn.Linear(self.d_model * 2 + self.d_mem + NAV_HINT_DIM, self.trunk_hid),
            nn.LayerNorm(self.trunk_hid),
            nn.SiLU(),
            nn.Dropout(head_drop),
        )
        self.chunk_step_proj = nn.Linear(self.trunk_hid, self.chunk_h * self.chunk_hid)
        self.chunk_step_emb = nn.Parameter(torch.randn(1, self.chunk_h, self.chunk_hid) * 0.02)
        self.head_sticks = UnitDiskStickHeadFP16(self.chunk_hid)
        self.head_triggers = nn.Linear(self.chunk_hid, 2)

        self.head_buttons = nn.Linear(self.trunk_hid, NUM_BUTTONS)
        self.head_act_logvar = nn.Linear(self.trunk_hid, ACTION_CONT_DIM)
        nn.init.constant_(self.head_act_logvar.bias, -2.0)

        # Separate Stuck, Trajectory, and 32-Slot Memory Retrieval Heads
        self.stuck_head = nn.Sequential(
            nn.Linear(self.d_model * 2, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )
        self.head_traj = nn.Sequential(nn.Linear(self.d_model * 2, 160), nn.SiLU(), nn.Linear(160, 10))
        self.mem_out_trunk = nn.Sequential(nn.Linear(self.d_mem + 128, 128), nn.SiLU())
        self.head_mem_bearing = nn.Linear(128, 2)
        self.head_mem_hit = nn.Linear(128, 1)

        # V4.0 12-SF Hierarchical Skill Router + Calibrated Stage-Done Head
        self.skill_trunk = nn.Sequential(
            nn.Linear(self.d_model * 2 + self.d_mem + 128 + NAV_HINT_DIM, self.skill_hid),
            nn.LayerNorm(self.skill_hid),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.head_skill = nn.Linear(self.skill_hid, self.num_skills)
        self.head_stage_done = nn.Linear(self.skill_hid, 1)

    def get_arch_config(self) -> Dict[str, Any]:
        return {
            "arch_preset": self.arch_preset,
            "d_model": self.d_model,
            "d_mem": self.d_mem,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "inertia_ch": self.inertia_ch,
            "inertia_blocks_n": self.inertia_blocks_n,
            "use_unet_9x16": self.use_unet_9x16,
            "unet_bn_ch": self.unet_bn_ch,
            "sp_delta_ch": self.sp_delta_ch,
            "k_basis": self.k_basis,
            "delta_use_unet_9x16": self.delta_use_unet_9x16,
            "warp_res_ch": self.warp_res_ch,
            "warp_use_unet_9x16": self.warp_use_unet_9x16,
            "kv_mid_ch": self.kv_mid_ch,
            "trunk_hid": self.trunk_hid,
            "chunk_hid": self.chunk_hid,
            "skill_hid": self.skill_hid,
            "z_vis_ch": self.z_vis_ch,
            "chunk_h": self.chunk_h,
            "num_skills": self.num_skills,
            "dropout": self.dropout,
        }

    @classmethod
    def from_arch_config(cls, cfg: Dict[str, Any]) -> "WorldModelV40_CausalFlow_ActionChunk":
        valid_keys = {
            "arch_preset", "d_model", "d_mem", "n_heads", "n_layers",
            "inertia_ch", "inertia_blocks_n", "use_unet_9x16", "unet_bn_ch",
            "sp_delta_ch", "k_basis", "delta_use_unet_9x16",
            "warp_res_ch", "warp_use_unet_9x16", "kv_mid_ch",
            "trunk_hid", "chunk_hid", "skill_hid", "z_vis_ch",
            "chunk_h", "num_skills", "dropout",
        }
        kw = {k: v for k, v in cfg.items() if k in valid_keys}
        return cls(**kw)

    # -------------------------------------------------------------------------
    # Explicit Decomposed Physics Sub-Modules
    # -------------------------------------------------------------------------

    def encode_exogenous_temporal(
        self,
        z_seq: torch.Tensor,
        a_hist: torch.Tensor,
        dt_seq: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        valid_mask: torch.Tensor,
        audio_feat8: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pure exogenous causal temporal encoder used by both `forward()` and closed-loop
        autoregressive rollout (`rollout_closed_loop`) without running Phase-B policy heads.
        """
        B, T, _, _, _ = z_seq.shape
        vf = self.z_vis(z_seq.reshape(-1, WM_CH, WM_H, WM_W))
        vp = F.interpolate(vf, size=(3, 4), mode="bilinear", align_corners=False).reshape(B, T, -1)
        vt = self.vis_proj(vp)

        at = self.act_proj(a_hist)
        ang = dt_seq.unsqueeze(-1) * self.dt_freqs.reshape(1, 1, 4)
        dt_emb = self.dt_proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))
        tok = self.tok_fuse(torch.cat([vt, at, dt_emb], dim=-1))

        key_bias = (1.0 - valid_mask).reshape(B, 1, 1, T) * (-1e4)
        attn_bias = self.causal_bias[:, :, :T, :T] + key_bias
        h_seq = tok
        for blk in self.temporal:
            h_seq = blk(h_seq, attn_bias, rope_cos, rope_sin)
        h_now = h_seq[:, -1, :]
        h_prev = h_seq[:, -2, :]
        w_valid = valid_mask.unsqueeze(-1)
        h_mean = (h_seq * w_valid).sum(dim=1) / w_valid.sum(dim=1).clamp_min(1.0)

        if audio_feat8 is not None:
            h_now = h_now + self.audio_enc(audio_feat8)

        # Continuous-Time Latent Velocity (`z_vel`): dt-normalized to 25Hz nominal scale (FP16/ANE-safe)
        z_now = z_seq[:, -1]
        z_prev = z_seq[:, -2]
        dt_last = dt_seq[:, -2].clamp(0.015, 0.25).reshape(B, 1, 1, 1)
        z_vel = ((z_now - z_prev) * (0.04 / dt_last)) * valid_mask[:, -2].reshape(B, 1, 1, 1)
        z_vel = z_vel.clamp(-6.0, 6.0)

        ego_speed = self.compute_ego_speed(h_now)
        return h_now, h_prev, h_mean, z_now, z_vel, ego_speed

    def compute_ego_speed(self, h_now: torch.Tensor) -> torch.Tensor:
        sp_raw = self.ego_speed_head(h_now)
        return torch.cat([torch.sigmoid(sp_raw[:, 0:1]), torch.tanh(sp_raw[:, 1:2])], dim=-1)

    def compute_flow_yaw_rate(self, h_now: torch.Tensor, flow_1f: torch.Tensor) -> torch.Tensor:
        """
        Predict auxiliary `flowYawRate [B, 1]` in `(-2, 2)` from exogenous `h_now` +
        4 compact static optical-flow horizontal/shear moments (100% Pure-ANE ops!).
        """
        u = flow_1f[:, 0, :, :]  # [B, 18, 32]
        v = flow_1f[:, 1, :, :]
        u_mean = u.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
        v_mean = v.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
        u_lr = (u[:, :, : WM_W // 2].mean(dim=(1, 2)) - u[:, :, WM_W // 2 :].mean(dim=(1, 2))).unsqueeze(-1)
        u_tb = (u[:, : WM_H // 2, :].mean(dim=(1, 2)) - u[:, WM_H // 2 :, :].mean(dim=(1, 2))).unsqueeze(-1)
        f_stat = torch.cat([u_mean, v_mean, u_lr, u_tb], dim=-1)
        return 2.0 * torch.tanh(self.flow_yaw_head(torch.cat([h_now, f_stat], dim=-1)))

    def flow_inertia(
        self,
        h_now: torch.Tensor,
        z_now: torch.Tensor,
        z_vel: torch.Tensor,
        dt_k: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pure visual-kinematic coasting optical flow `[B, 2, 18, 32]` via multi-scale `18x32` + `9x16` U-Net.
        STRICT INVARIANT: NEVER sees `a_exec` (`d(flow_inertia)/d(a_exec) === 0`).
        """
        B = z_now.shape[0]
        dt_c = dt_k.clamp(0.01, 1.20)
        coords = self.coord_grid.expand(B, -1, -1, -1)
        dz = self.inertia_in(torch.cat([z_now, z_vel, coords], dim=1))
        films = self.inertia_cond(torch.cat([h_now, dt_c], dim=-1)).chunk(2 * self.inertia_blocks_n, dim=-1)
        for idx, blk in enumerate(self.inertia_blocks):
            g = films[2 * idx].reshape(B, self.inertia_ch, 1, 1)
            b = films[2 * idx + 1].reshape(B, self.inertia_ch, 1, 1)
            dz = blk(dz, g, b)
        if self.use_unet_9x16 and self.inertia_unet_down is not None and self.inertia_unet_up is not None:
            bn = self.inertia_unet_down(dz)
            bn_up = F.interpolate(bn, size=(WM_H, WM_W), mode="bilinear", align_corners=False)
            dz = dz + 0.5 * self.inertia_unet_up(torch.cat([dz, bn_up], dim=1))
        max_disp = (0.20 + 1.15 * dt_c).clamp(0.20, 1.15).reshape(B, 1, 1, 1)
        return max_disp * torch.tanh(self.inertia_flow_out(dz))

    def delta_flow_action(
        self,
        z_now_det: torch.Tensor,
        a_exec: torch.Tensor,
        ego_speed_det: torch.Tensor,
        dt_k: torch.Tensor,
    ) -> torch.Tensor:
        """
        Bias-free homogeneous action-caused optical flow residual `[B, 2, 18, 32]`.
        STRICT INVARIANT: `delta_flow_action(..., a_exec=0) === 0.0` (`< 1e-7` FP32 / exact `0.0` FP16).
        """
        return self.action_delta_flow(z_now_det, self.coord_grid, a_exec, ego_speed_det, dt_k)

    def predict_future_flow_and_z_decomposed(
        self,
        h_now: torch.Tensor,
        z_now: torch.Tensor,
        z_vel: torch.Tensor,
        a_exec: torch.Tensor,
        dt_next: torch.Tensor,
        ego_speed: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full causal decomposition for horizon `dt_next [B, 1]`:
          `flow_k = flow_inertia(h_now, z_now, z_vel, dt_next) + delta_flow_action(z_now.detach(), a_exec, ego_speed.detach(), dt_next)`
        Returns `(flow_2d, z_pred, f_iner, df_act)`.
        """
        if ego_speed is None:
            ego_speed = self.compute_ego_speed(h_now)
        f_iner = self.flow_inertia(h_now, z_now, z_vel, dt_next)
        df_act = self.delta_flow_action(z_now.detach(), a_exec, ego_speed.detach(), dt_next)
        flow_2d = (f_iner + df_act).clamp(-1.35, 1.35)
        grid = (self.base_grid + flow_2d.permute(0, 2, 3, 1)).clamp(-1.0, 1.0)
        z_warped = F.grid_sample(z_now, grid, mode="bilinear", padding_mode="border", align_corners=False)
        res = self.warp_res(z_warped, flow_2d)
        z_pred = (z_warped + res).clamp(-4.0, 4.0)
        return flow_2d, z_pred, f_iner, df_act

    def predict_future_flow_and_z(
        self,
        h_now: torch.Tensor,
        z_now: torch.Tensor,
        z_vel: torch.Tensor,
        nav_hint: torch.Tensor,
        a_exec: torch.Tensor,
        dt_next: torch.Tensor,
        ego_speed: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Drop-in V3.3-compatible `(flow_2d, z_pred)` caller signature (`nav_hint` unused by physics!)."""
        flow_2d, z_pred, _, _ = self.predict_future_flow_and_z_decomposed(
            h_now=h_now,
            z_now=z_now,
            z_vel=z_vel,
            a_exec=a_exec,
            dt_next=dt_next,
            ego_speed=ego_speed,
        )
        return flow_2d, z_pred

    def rollout_closed_loop(
        self,
        z_seq: torch.Tensor,
        a_hist: torch.Tensor,
        dt_seq: torch.Tensor,
        valid_mask: torch.Tensor,
        act_future_seq: torch.Tensor,
        dt_future_seq: torch.Tensor,
        audio_feat8: Optional[torch.Tensor] = None,
        rollout_noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        True Sliding-Window Closed-Loop Autoregressive Action-Conditioned Rollout for `K` steps:
          - Step 0: `[z_{-7..0}]` + `a_0` -> `ẑ_{+1}`
          - Step 1: `[z_{-6..0}, ẑ_{+1}]` + `a_1` -> `ẑ_{+2}`
          - ... up to `K = act_future_seq.shape[1]` (ZERO peeking at future real frames!).
        Optionally injects mild Gaussian latent noise (`rollout_noise_std`) on fed-back `ẑ_{+k}`
        during training to cure exposure bias while preserving gradient flow!
        """
        K = int(act_future_seq.shape[1])
        z_win = z_seq
        a_win = a_hist
        dt_win = dt_seq
        vm_win = valid_mask

        z_preds: List[torch.Tensor] = []
        flows: List[torch.Tensor] = []
        flow_iners: List[torch.Tensor] = []
        delta_flows: List[torch.Tensor] = []
        ego_speeds: List[torch.Tensor] = []
        flow_yaws: List[torch.Tensor] = []

        for step in range(K):
            rc, rs = compute_continuous_rope(dt_win, head_dim=self.head_dim)
            step_audio = audio_feat8 if step == 0 else None
            h_now, _, _, z_now, z_vel, ego_sp = self.encode_exogenous_temporal(
                z_win, a_win, dt_win, rc, rs, vm_win, audio_feat8=step_audio
            )
            a_k = act_future_seq[:, step]
            dt_k = dt_future_seq[:, step]
            if dt_k.dim() == 1:
                dt_k = dt_k.unsqueeze(-1)

            fl_k, z_hat_k, fi_k, df_k = self.predict_future_flow_and_z_decomposed(
                h_now=h_now,
                z_now=z_now,
                z_vel=z_vel,
                a_exec=a_k,
                dt_next=dt_k,
                ego_speed=ego_sp,
            )
            yaw_k = self.compute_flow_yaw_rate(h_now, fl_k)

            z_preds.append(z_hat_k)
            flows.append(fl_k)
            flow_iners.append(fi_k)
            delta_flows.append(df_k)
            ego_speeds.append(ego_sp)
            flow_yaws.append(yaw_k)

            if step + 1 < K:
                z_feed = z_hat_k
                if self.training and rollout_noise_std > 0.0:
                    z_feed = (z_feed + torch.randn_like(z_feed) * rollout_noise_std).clamp(-4.0, 4.0)
                z_win = torch.cat([z_win[:, 1:], z_feed.unsqueeze(1)], dim=1)
                a_win = torch.cat([a_win[:, 1:], a_k.unsqueeze(1)], dim=1)
                dt_win = torch.cat([(dt_win[:, 1:] + dt_k).clamp(max=2.0), torch.zeros_like(dt_k)], dim=1)
                vm_win = torch.cat([vm_win[:, 1:], torch.ones_like(dt_k)], dim=1)

        return {
            "z_preds": torch.stack(z_preds, dim=1),          # [B, K, 64, 18, 32]
            "flows": torch.stack(flows, dim=1),              # [B, K, 2, 18, 32]
            "flow_iners": torch.stack(flow_iners, dim=1),    # [B, K, 2, 18, 32]
            "delta_flows": torch.stack(delta_flows, dim=1),  # [B, K, 2, 18, 32]
            "ego_speeds": torch.stack(ego_speeds, dim=1),    # [B, K, 2]
            "flow_yaws": torch.stack(flow_yaws, dim=1),      # [B, K, 1]
        }

    # -------------------------------------------------------------------------
    # Phase-A / Phase-B Parameter Group Helpers for Two-Phase Decoupled Trainer
    # -------------------------------------------------------------------------

    @staticmethod
    def phase_a_frozen_in_phase_b_prefixes(freeze_action_flow: bool = True) -> Tuple[str, ...]:
        """
        Prefixes of modules trained in Phase A and strictly frozen in Phase B so
        `PhysRisk11`, `ego_speed`, `flow_yaw_rate`, `flow_inertia` (and by default
        `action_delta_flow` + `warp_res` -> Gate A & Gate E!) experience 0.000000 drift!
        """
        base = (
            "z_vis.",
            "vis_proj.",
            "act_proj.",
            "dt_proj.",
            "audio_enc.",
            "tok_fuse.",
            "temporal.",
            "ego_speed_head.",
            "flow_yaw_head.",
            "inertia_in.",
            "inertia_cond.",
            "inertia_blocks.",
            "inertia_unet_down.",
            "inertia_unet_up.",
            "inertia_flow_out.",
            "phys_risk_net.",
        )
        if freeze_action_flow:
            return base + ("action_delta_flow.", "warp_res.")
        return base

    def set_training_phase(self, phase: str, freeze_action_flow_in_phase_b: bool = True) -> Dict[str, int]:
        """
        Configure parameter `requires_grad` and BatchNorm/Dropout eval locking for:
          - `phase == "A"`: trains causal dynamics (`temporal`, `flow_inertia`, `delta_flow_action`,
            `warp_res`), `audio_enc`, `ego_speed_head`, `flow_yaw_head`, and `phys_risk_net` (`11D PhysRisk`).
          - `phase == "B"`: freezes the entire Phase-A physics/risk trunk in `.eval()` mode (`0.000000` drift!),
            while training Policy (`act_chunk`), `K6 Action-DPO`, `BtnAP`, `32-Slot Memory`,
            `12-SF Skill Router`, and `stage_done_prob`!
        """
        p_norm = phase.strip().upper()
        assert p_norm in ("A", "B", "ALL"), f"Unknown phase: {phase}"
        self._freeze_action_flow_in_phase_b = bool(freeze_action_flow_in_phase_b)

        phase_a_all = self.phase_a_frozen_in_phase_b_prefixes(freeze_action_flow=True)
        if p_norm == "A":
            for n, p in self.named_parameters():
                p.requires_grad_(n.startswith(phase_a_all))
        elif p_norm == "B":
            frozen_b = self.phase_a_frozen_in_phase_b_prefixes(freeze_action_flow=freeze_action_flow_in_phase_b)
            for n, p in self.named_parameters():
                p.requires_grad_(not n.startswith(frozen_b))
            self.eval_frozen_phase_b_modules(freeze_action_flow=freeze_action_flow_in_phase_b)
        else:
            for p in self.parameters():
                p.requires_grad_(True)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable_params": int(trainable), "frozen_params": int(frozen)}

    def eval_frozen_phase_b_modules(self, freeze_action_flow: Optional[bool] = None) -> None:
        """Keep frozen Phase-A modules in `.eval()` mode during `model.train()` in Phase B (0 BN/Dropout drift!)."""
        if freeze_action_flow is None:
            freeze_action_flow = getattr(self, "_freeze_action_flow_in_phase_b", True)
        mods = [
            self.z_vis,
            self.vis_proj,
            self.act_proj,
            self.dt_proj,
            self.audio_enc,
            self.tok_fuse,
            self.temporal,
            self.ego_speed_head,
            self.flow_yaw_head,
            self.inertia_in,
            self.inertia_cond,
            self.inertia_blocks,
            self.inertia_unet_down,
            self.inertia_unet_up,
            self.inertia_flow_out,
            self.phys_risk_net,
        ]
        if freeze_action_flow:
            mods.extend([self.action_delta_flow, self.warp_res])
        for mod in mods:
            if mod is not None:
                mod.eval()

    # -------------------------------------------------------------------------
    # Main Pure-ANE Static Forward Pass
    # -------------------------------------------------------------------------

    def forward(
        self,
        z_seq: torch.Tensor,
        a_hist: torch.Tensor,
        dt_seq: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        valid_mask: torch.Tensor,
        intent_vec: torch.Tensor,
        nav_hint: torch.Tensor,
        dt_next: torch.Tensor,
        obj_mem_slots: torch.Tensor,
        obj_mem_mask: torch.Tensor,
        depth_cue: Optional[torch.Tensor] = None,
        a_exec: Optional[torch.Tensor] = None,
        audio_feat8: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = z_seq.shape[0]
        if depth_cue is None:
            depth_cue = torch.zeros((B, DEPTH_CUE_DIM), device=z_seq.device, dtype=z_seq.dtype)

        # 1. Exogenous causal temporal encoder (+ optional zero-at-zero audio_feat8 fusion)
        h_now, h_prev, h_mean, z_now, z_vel, ego_speed = self.encode_exogenous_temporal(
            z_seq, a_hist, dt_seq, rope_cos, rope_sin, valid_mask, audio_feat8=audio_feat8
        )

        # 2. Control & Memory Conditioning via Phase-B Adapter
        ip = self.intent_proj(intent_vec)
        h_ctrl = h_now + self.ctrl_adapter(torch.cat([h_now, h_prev, h_mean, ip, nav_hint], dim=-1))

        coords = self.coord_grid.expand(B, -1, -1, -1)
        kv_map = self.spatial_kv(torch.cat([z_now, z_vel, coords], dim=1)).flatten(2).transpose(1, 2)

        scale = self.d_model ** -0.5
        qa = self.q_act(h_ctrl).unsqueeze(1)
        ctx_act = torch.matmul(F.softmax(torch.matmul(qa, kv_map.transpose(-2, -1)) * scale, dim=-1), kv_map).squeeze(1)

        qs = self.q_stuck(h_ctrl).unsqueeze(1)
        ctx_stuck = torch.matmul(F.softmax(torch.matmul(qs, kv_map.transpose(-2, -1)) * scale, dim=-1), kv_map).squeeze(1)

        # 32-Slot Ego-Centric Object Memory Cross-Attention
        mk, mv = self.mem_kv(obj_mem_slots).chunk(2, dim=-1)
        qm = self.q_mem(torch.cat([h_ctrl, ip], dim=-1)).unsqueeze(1)
        mem_bias = (1.0 - obj_mem_mask).unsqueeze(1) * (-1e4)
        mem_logits = torch.matmul(qm, mk.transpose(-2, -1)) * (self.d_mem ** -0.5) + mem_bias
        any_mem = obj_mem_mask.amax(dim=-1, keepdim=True)
        ctx_mem = torch.matmul(F.softmax(mem_logits, dim=-1), mv).squeeze(1) * any_mem

        # 3. H=4 Continuous Action Chunking + Buttons + Uncertainty
        ha = self.act_trunk(torch.cat([h_ctrl, ctx_act, ctx_mem, nav_hint], dim=-1))
        h_steps = F.silu(self.chunk_step_proj(ha).reshape(B, self.chunk_h, self.chunk_hid) + self.chunk_step_emb)
        h_steps_flat = h_steps.reshape(-1, self.chunk_hid)
        act_chunk = torch.cat(
            [self.head_sticks(h_steps_flat), torch.sigmoid(self.head_triggers(h_steps_flat))],
            dim=-1,
        ).reshape(B, self.chunk_h, ACTION_CONT_DIM)
        act_cont = act_chunk[:, 0, :]  # [B, 6] 100% V3.3 backward-compatible step-0 action!

        act_btn_logits = self.head_buttons(ha)
        act_logvar = self.head_act_logvar(ha).clamp(-4.5, 1.5)
        act_conf = torch.exp(-0.5 * torch.exp(act_logvar).mean(dim=-1, keepdim=True))
        btn_prob_cal = torch.sigmoid(act_btn_logits / self.temp_btn.clamp_min(0.25))
        traj5 = torch.tanh(self.head_traj(torch.cat([h_ctrl, ctx_act], dim=-1))).reshape(B, 5, 2)

        # 4. Homogeneous Action-Causal Optical Flow Decomposition (+1f) + Flow Yaw Rate
        a_use = a_exec if a_exec is not None else torch.cat([act_cont, btn_prob_cal], dim=-1)
        flow_1f, z_next_pred, flow_iner_1f, delta_flow_1f = self.predict_future_flow_and_z_decomposed(
            h_now=h_now,
            z_now=z_now,
            z_vel=z_vel,
            a_exec=a_use,
            dt_next=dt_next,
            ego_speed=ego_speed,
        )
        flow_yaw_rate = self.compute_flow_yaw_rate(h_now, flow_1f)

        # 5. Pure-Physics Locked 11D Exogenous Risk Head (ZERO visual-texture & ZERO a_last shortcut!)
        flow_div_3 = compute_flow_looming_3band(flow_1f)
        phys_feat_11 = torch.cat([depth_cue, ego_speed.detach(), flow_div_3.detach()], dim=-1)
        risk_05s_logit = self.phys_risk_net(phys_feat_11)
        risk_prob_cal = torch.sigmoid(risk_05s_logit / self.temp_risk.clamp_min(0.25))
        stuck_logit = self.stuck_head(torch.cat([h_ctrl, ctx_stuck], dim=-1))

        # 6. Memory Retrieval + 12-SF Hierarchical Skill Router + Calibrated Stage-Done
        hm = self.mem_out_trunk(torch.cat([ctx_mem, ip], dim=-1))
        raw_b = self.head_mem_bearing(hm)
        mem_target_bearing = raw_b / torch.sqrt((raw_b * raw_b).sum(dim=-1, keepdim=True) + 1e-3)
        mem_hit_logit = self.head_mem_hit(hm)
        mem_hit_prob = torch.sigmoid(mem_hit_logit / self.temp_mem.clamp_min(0.25)) * any_mem

        hs = self.skill_trunk(torch.cat([h_ctrl, ctx_act, ctx_mem, ip, nav_hint], dim=-1))
        skill_logits = self.head_skill(hs)
        skill_probs = F.softmax(skill_logits / self.temp_skill.clamp_min(0.25), dim=-1)
        stage_done_logit = self.head_stage_done(hs)
        stage_done_prob = torch.sigmoid(stage_done_logit / self.temp_stage_done.clamp_min(0.25))

        out = {
            "act_cont": act_cont,
            "act_chunk": act_chunk,
            "act_logvar": act_logvar,
            "act_conf": act_conf,
            "act_btn_logits": act_btn_logits,
            "btn_prob_cal": btn_prob_cal,
            "risk_05s_logit": risk_05s_logit,
            "risk_prob_cal": risk_prob_cal,
            "stuck_logit": stuck_logit,
            "traj5": traj5,
            "z_next_pred": z_next_pred,
            "flow_1f": flow_1f,
            "mem_target_bearing": mem_target_bearing,
            "mem_hit_logit": mem_hit_logit,
            "mem_hit_prob": mem_hit_prob,
            "stage_done_logit": stage_done_logit,
            "stage_done_prob": stage_done_prob,
            "skill_logits": skill_logits,
            "skill_probs": skill_probs,
            "ego_speed": ego_speed,
            "flow_yaw_rate": flow_yaw_rate,
        }
        if return_aux:
            out["h_now"] = h_now
            out["h_ctrl"] = h_ctrl
            out["z_vel"] = z_vel
            out["flow_div_3"] = flow_div_3
            out["flow_inertia_1f"] = flow_iner_1f
            out["delta_flow_1f"] = delta_flow_1f
        return out


# =============================================================================
# Training-Only V4.0 Rollout Critics (0.00 ms ANE — NEVER exported to CoreML!)
# =============================================================================


class InverseDynamicsDiscriminatorV40(nn.Module):
    """
    Training-Only EMA Inverse-Dynamics Action Discriminator (`D_IDM(z_0, z_{+5}) -> a_hat [B, 6]`):
      - Trained exclusively on REAL `(z_0, z_{+5})` transitions to infer the 5-step average continuous
        control action `[LX, LY, RX, RY, R2, L2]`.
      - An EMA shadow copy (`d_idm_ema`) is held FROZEN when supervising WorldModel 5-step `+a` vs `-a`
        counterfactual rollouts, preventing GAN co-adaptation and forcing crisp action distinguishability!
    """

    def __init__(self, wm_ch: int = WM_CH, act_cont_dim: int = ACTION_CONT_DIM, base_ch: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(wm_ch * 3, base_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, stride=2, padding=1, bias=False),  # 9x16
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, base_ch + 64, kernel_size=3, stride=2, padding=1, bias=False),  # 5x8
            nn.GroupNorm(8, base_ch + 64),
            nn.SiLU(),
        )
        feat_ch = base_ch + 64
        # Global + Left/Right horizontal half pooling captures yaw/steering asymmetry cleanly!
        self.head = nn.Sequential(
            nn.Linear(feat_ch * 3, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, act_cont_dim),
        )

    def forward(self, z_0: torch.Tensor, z_future: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z_0, z_future, z_future - z_0], dim=1)
        h = self.net(x)  # [B, C, 5, 8]
        g_all = h.mean(dim=(2, 3))
        g_left = h[:, :, :, :4].mean(dim=(2, 3))
        g_right = h[:, :, :, 4:].mean(dim=(2, 3))
        raw = self.head(torch.cat([g_all, g_left, g_right], dim=-1))
        sticks = torch.tanh(raw[:, :4])
        triggers = torch.sigmoid(raw[:, 4:6])
        return torch.cat([sticks, triggers], dim=-1)


@torch.no_grad()
def update_ema_module(ema_module: nn.Module, src_module: nn.Module, decay: float = 0.99) -> None:
    """In-place exponential moving average update for `D_IDM` shadow critic."""
    d = float(max(0.0, min(0.9999, decay)))
    for p_ema, p_src in zip(ema_module.parameters(), src_module.parameters()):
        p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)
    for b_ema, b_src in zip(ema_module.buffers(), src_module.buffers()):
        b_ema.data.copy_(b_src.data)


class SpectralNormLatentPatchCriticV40(nn.Module):
    """
    Training-Only Lightweight Spectral-Norm Patch Realism Critic (`D_real(z_t, z_{t+1} - z_t)`):
      - Evaluates realism of latent state transitions `[z_t, z_{t+1} - z_t]` (`128 x 18 x 32`)
        at `5 x 8` spatial patch resolution using `spectral_norm` on every Conv2d layer.
      - Returns `(patch_logits [B, 1, 5, 8], intermediate_feats)` so hinge adversarial realism loss
        pairs with feature-matching regularization (preventing GAN mode-collapse & gray-washing!).
    """

    def __init__(self, wm_ch: int = WM_CH, base_ch: int = 128):
        super().__init__()
        self.c1 = spectral_norm(nn.Conv2d(wm_ch * 2, base_ch, kernel_size=3, stride=1, padding=1))
        self.c2 = spectral_norm(nn.Conv2d(base_ch, int(base_ch * 1.5), kernel_size=3, stride=2, padding=1))      # 9x16
        self.c3 = spectral_norm(nn.Conv2d(int(base_ch * 1.5), base_ch * 2, kernel_size=3, stride=2, padding=1))  # 5x8
        self.c4 = spectral_norm(nn.Conv2d(base_ch * 2, 1, kernel_size=3, stride=1, padding=1))                   # 5x8
        self.act = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, z_prev: torch.Tensor, z_curr: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = torch.cat([z_curr, z_curr - z_prev], dim=1)
        f1 = self.act(self.c1(x))
        f2 = self.act(self.c2(f1))
        f3 = self.act(self.c3(f2))
        logits = self.c4(f3)
        return logits, [f1, f2, f3]


class WorldModelV40DeployWrapper(nn.Module):
    """
    CoreML / TorchScript static deploy wrapper matching `export_v40_coreml.py` 1-to-1:
      - Standard 12 static FP16 inputs (`z_seq`..`depth_cue`) for 100% V3.3 Swift compatibility,
        or 13 inputs (`+ audio_feat8`) when `include_audio=True`.
      - 15 static FP16 outputs: 12 V3.3 drop-in outputs + `act_chunk [B, 4, 6]` + `skill_logits [B, 12]`
        + `flow_yaw_rate [B, 1]`.
    """

    def __init__(self, m: WorldModelV40_CausalFlow_ActionChunk, include_audio: bool = False):
        super().__init__()
        self.m = m
        self.include_audio = bool(include_audio)

    def forward(
        self,
        z_seq: torch.Tensor,
        a_hist: torch.Tensor,
        dt_seq: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        valid_mask: torch.Tensor,
        intent_vec: torch.Tensor,
        nav_hint: torch.Tensor,
        dt_next: torch.Tensor,
        obj_mem_slots: torch.Tensor,
        obj_mem_mask: torch.Tensor,
        depth_cue: torch.Tensor,
        audio_feat8: Optional[torch.Tensor] = None,
    ):
        o = self.m(
            z_seq,
            a_hist,
            dt_seq,
            rope_cos,
            rope_sin,
            valid_mask,
            intent_vec,
            nav_hint,
            dt_next,
            obj_mem_slots,
            obj_mem_mask,
            depth_cue=depth_cue,
            a_exec=None,
            audio_feat8=audio_feat8 if self.include_audio else None,
            return_aux=False,
        )
        return (
            o["act_cont"],
            o["act_conf"],
            o["btn_prob_cal"],
            o["risk_prob_cal"],
            o["stuck_logit"],
            o["traj5"],
            o["z_next_pred"],
            o["mem_target_bearing"],
            o["mem_hit_prob"],
            o["stage_done_prob"],
            o["ego_speed"],
            o["flow_1f"],
            o["act_chunk"],
            o["skill_logits"],
            o["flow_yaw_rate"],
        )


def run_self_test(arch_preset: str = DEFAULT_ARCH_PRESET) -> Dict[str, object]:
    torch.manual_seed(20261227)
    wm = WorldModelV40_CausalFlow_ActionChunk(arch_preset=arch_preset)
    n_params = sum(p.numel() for p in wm.parameters())
    if arch_preset == "17m":
        assert 15_000_000 <= n_params <= 20_000_000, f"Default 17m preset out of 15M-20M spec: {n_params:,}"

    # Verify all presets instantiate cleanly
    preset_counts = {
        k: int(sum(p.numel() for p in WorldModelV40_CausalFlow_ActionChunk(arch_preset=k).parameters()))
        for k in V40_ARCH_PRESETS
    }

    # (a) Verify Homogeneous Zero-at-Zero (`delta_flow_action(..., a_exec=0) == 0` in FP32 AND exact 0.0 in FP16!)
    B = 3
    z_now = torch.randn(B, WM_CH, WM_H, WM_W)
    ego_sp = torch.tensor([[0.0, 0.0], [0.45, 0.02], [0.85, -0.10]], dtype=torch.float32)
    dt_5 = torch.full((B, 1), 0.20, dtype=torch.float32)

    a_zero = torch.zeros(B, ACT_DIM, dtype=torch.float32, requires_grad=True)
    df_zero = wm.delta_flow_action(z_now, a_zero, ego_sp, dt_5)
    max_zero_err = float(df_zero.abs().max().item())
    assert max_zero_err < 1e-7, f"Homogeneous zero-at-zero violated! max |df(a=0)| = {max_zero_err:.3e}"

    # FP16 exact zero-at-zero check
    wm_fp16 = copy.deepcopy(wm).eval().half()
    with torch.no_grad():
        df_zero_fp16 = wm_fp16.delta_flow_action(z_now.half(), torch.zeros(B, ACT_DIM).half(), ego_sp.half(), dt_5.half())
        max_zero_err_fp16 = float(df_zero_fp16.float().abs().max().item())
    assert max_zero_err_fp16 == 0.0, f"FP16 exact zero-at-zero violated! max |df_fp16(a=0)| = {max_zero_err_fp16:.3e}"

    # Verify non-zero Step-0 Jacobian wrt `a_exec` at `a_exec = 0`
    grad_a0 = torch.autograd.grad((df_zero * torch.randn_like(df_zero)).sum(), a_zero)[0]
    grad_a0_norm = float(grad_a0.abs().mean().item())
    assert grad_a0_norm > 1e-6, f"Dead Jacobian at a_exec=0! mean |d(df)/da| = {grad_a0_norm:.3e}"

    # Verify non-zero response when `LX = +1` vs `LX = -1`
    a_pos_lx = torch.zeros(B, ACT_DIM)
    a_pos_lx[:, 0] = 1.0
    a_neg_lx = torch.zeros(B, ACT_DIM)
    a_neg_lx[:, 0] = -1.0
    df_pos = wm.delta_flow_action(z_now, a_pos_lx, ego_sp, dt_5)
    df_neg = wm.delta_flow_action(z_now, a_neg_lx, ego_sp, dt_5)
    steer_diff = float((df_pos - df_neg).abs().mean().item())
    assert steer_diff > 1e-5, "delta_flow_action unresponsive to LX=+1 vs -1!"

    # (b) Verify `flow_1f === flow_inertia` at `a_exec = 0`, Pure-Physics 11D Risk Lock, audio zero-invariance & flow_yaw_rate
    z_seq = torch.randn(B, 8, WM_CH, WM_H, WM_W, requires_grad=True)
    a_hist = torch.zeros(B, 8, ACT_DIM)
    dt_seq = torch.linspace(0.28, 0.0, 8).unsqueeze(0).expand(B, -1).contiguous()
    rc, rs = compute_continuous_rope(dt_seq, wm.head_dim)
    vm = torch.ones(B, 8)
    ivec = F.normalize(torch.randn(B, INTENT_DIM), dim=-1)
    nav4 = torch.zeros(B, NAV_HINT_DIM)
    dt_n = torch.full((B, 1), 0.04)
    ms = torch.randn(B, OBJ_MEM_SLOTS, OBJ_MEM_DIM)
    mm = torch.ones(B, OBJ_MEM_SLOTS)
    dc = torch.rand(B, DEPTH_CUE_DIM, requires_grad=True)

    wm.eval()
    out_a0 = wm(
        z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm,
        depth_cue=dc, a_exec=torch.zeros(B, ACT_DIM), audio_feat8=None, return_aux=True,
    )
    iner_diff = float((out_a0["flow_1f"] - out_a0["flow_inertia_1f"]).abs().max().item())
    assert iner_diff < 1e-7, f"flow_1f(a=0) != flow_inertia_1f! diff={iner_diff:.3e}"

    # Audio zero-at-zero invariance & active audio responsiveness
    with torch.no_grad():
        aud_enc_zero = float(wm.audio_enc(torch.zeros(B, AUDIO_FEAT_DIM)).abs().max().item())
        assert aud_enc_zero == 0.0, f"audio_enc(0) != 0.0: {aud_enc_zero:.3e}!"
        out_none_ng = wm(
            z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm,
            depth_cue=dc, a_exec=torch.zeros(B, ACT_DIM), audio_feat8=None, return_aux=True,
        )
        out_aud0 = wm(
            z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm,
            depth_cue=dc, a_exec=torch.zeros(B, ACT_DIM), audio_feat8=torch.zeros(B, AUDIO_FEAT_DIM), return_aux=True,
        )
        aud_zero_diff = float((out_aud0["h_now"] - out_none_ng["h_now"]).abs().max().item())
        assert aud_zero_diff < 1e-7, f"audio_feat8=0 shifted h_now by {aud_zero_diff:.3e}!"
        out_aud1 = wm(
            z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm,
            depth_cue=dc, a_exec=torch.zeros(B, ACT_DIM), audio_feat8=torch.rand(B, AUDIO_FEAT_DIM), return_aux=True,
        )
        aud_active_diff = float((out_aud1["h_now"] - out_none_ng["h_now"]).abs().mean().item())
        assert aud_active_diff > 1e-5, "audio_enc unresponsive to non-zero audio_feat8!"

    # Pure-Physics 11D Risk Lock (ZERO visual texture gradient into `risk_05s_logit`!)
    g_z = torch.autograd.grad(out_a0["risk_05s_logit"].sum(), z_seq, allow_unused=True)[0]
    g_dc = torch.autograd.grad(out_a0["risk_05s_logit"].sum(), dc, retain_graph=True)[0]
    assert g_z is None or g_z.abs().sum().item() == 0.0, "LEAK: visual z_seq gradient reached 11D phys_risk_net!"
    assert g_dc is not None and g_dc.abs().sum().item() > 0.0, "depth_cue gradient missing from phys_risk_net!"

    # Verify tensor shapes & backward compatibility contract
    assert out_a0["act_chunk"].shape == (B, ACTION_CHUNK_H, ACTION_CONT_DIM)
    assert out_a0["act_cont"].shape == (B, ACTION_CONT_DIM)
    assert torch.allclose(out_a0["act_cont"], out_a0["act_chunk"][:, 0, :], atol=0.0)
    assert out_a0["skill_logits"].shape == (B, NUM_SKILLS_12)
    assert out_a0["flow_yaw_rate"].shape == (B, 1)
    assert float(out_a0["flow_yaw_rate"].abs().max().item()) <= 2.0

    # (c) Verify closed-loop rollout (K=5 with grad) + Training-only D_IDM (EMA) + D_real (Spectral Norm)
    wm.train()
    act_fut = torch.randn(B, 5, ACT_DIM).clamp(-1.0, 1.0)
    dt_fut = torch.full((B, 5, 1), 0.04)
    ro = wm.rollout_closed_loop(
        z_seq.detach(), a_hist, dt_seq, vm, act_fut, dt_fut, rollout_noise_std=0.02
    )
    assert ro["z_preds"].shape == (B, 5, WM_CH, WM_H, WM_W)
    assert ro["flows"].shape == (B, 5, 2, WM_H, WM_W)
    assert ro["flow_yaws"].shape == (B, 5, 1)

    d_idm = InverseDynamicsDiscriminatorV40()
    d_idm_ema = copy.deepcopy(d_idm).eval()
    for p in d_idm_ema.parameters():
        p.requires_grad_(False)
    a_hat = d_idm(z_now, ro["z_preds"][:, -1].detach())
    assert a_hat.shape == (B, ACTION_CONT_DIM) and torch.isfinite(a_hat).all()
    update_ema_module(d_idm_ema, d_idm, decay=0.99)

    d_real = SpectralNormLatentPatchCriticV40()
    p_logits, p_feats = d_real(z_now, ro["z_preds"][:, 0])
    assert p_logits.shape[0] == B and p_logits.shape[1] == 1 and len(p_feats) == 3
    (ro["z_preds"].mean() + p_logits.mean()).backward()
    wm.zero_grad(set_to_none=True)

    # (d) Verify Phase-A / Phase-B freeze helper
    p_a = wm.set_training_phase("A")
    p_b = wm.set_training_phase("B", freeze_action_flow_in_phase_b=True)
    assert p_a["trainable_params"] > 0 and p_b["trainable_params"] > 0 and p_b["frozen_params"] == p_a["trainable_params"]
    wm.set_training_phase("ALL")
    wm.eval()

    # (e) Verify `torch.jit.trace` on `WorldModelV40DeployWrapper` for BOTH B=1 AND B=3 (15 outputs!)
    wrap = WorldModelV40DeployWrapper(wm, include_audio=False).eval()
    trace_diffs = {}
    for b_sz in (1, 3):
        ex = (
            z_seq[:b_sz].detach(),
            a_hist[:b_sz],
            dt_seq[:b_sz],
            rc[:b_sz],
            rs[:b_sz],
            vm[:b_sz],
            ivec[:b_sz],
            nav4[:b_sz],
            dt_n[:b_sz],
            ms[:b_sz],
            mm[:b_sz],
            dc[:b_sz].detach(),
        )
        with torch.no_grad():
            eager_outs = wrap(*ex)
            traced = torch.jit.trace(wrap, ex, check_trace=True)
            traced_outs = traced(*ex)
        assert len(eager_outs) == 15
        mx_d = max(float((a - b).abs().max().item()) for a, b in zip(eager_outs, traced_outs))
        assert mx_d < 1e-6, f"TorchScript B={b_sz} trace mismatch: {mx_d:.3e}"
        for idx, t in enumerate(traced_outs):
            assert torch.isfinite(t).all(), f"Non-finite output #{idx} in B={b_sz} traced wrapper!"
        trace_diffs[f"B{b_sz}"] = mx_d

    report = {
        "status": "PASS",
        "arch": "WorldModelV40_CausalFlow_ActionChunk",
        "arch_preset": arch_preset,
        "params_count": int(n_params),
        "params_millions": round(n_params / 1e6, 4),
        "preset_param_counts_M": {k: round(v / 1e6, 3) for k, v in preset_counts.items()},
        "delta_flow_zero_at_zero_fp32": max_zero_err,
        "delta_flow_zero_at_zero_fp16": max_zero_err_fp16,
        "delta_flow_step0_jacobian_mean": round(grad_a0_norm, 6),
        "flow_1f_minus_inertia_at_zero_max_abs": iner_diff,
        "audio_zero_invariance_max_abs": aud_zero_diff,
        "audio_active_delta_mean": round(aud_active_diff, 6),
        "pure_physics_11d_risk_visual_grad": 0.0,
        "d_idm_params": int(sum(p.numel() for p in d_idm.parameters())),
        "d_real_params": int(sum(p.numel() for p in d_real.parameters())),
        "phase_a_split": p_a,
        "phase_b_split": p_b,
        "jit_trace_outputs": 15,
        "jit_trace_max_diff": trace_diffs,
        "act_chunk_shape": list(traced_outs[12].shape),
        "skill_logits_shape": list(traced_outs[13].shape),
        "flow_yaw_rate_shape": list(traced_outs[14].shape),
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="GTA 6 V4.0 Scaled World Model Architecture (`models_v40.py`)")
    ap.add_argument("--arch-preset", default=DEFAULT_ARCH_PRESET, choices=list(V40_ARCH_PRESETS.keys()))
    ap.add_argument("--self-test", action="store_true", help="Run V4.0 causal-flow, critics, rollout & JIT trace tests")
    args = ap.parse_args()
    if args.self_test:
        run_self_test(arch_preset=args.arch_preset)
    else:
        wm = WorldModelV40_CausalFlow_ActionChunk(arch_preset=args.arch_preset)
        n_p = sum(p.numel() for p in wm.parameters())
        print(f"WorldModelV40_CausalFlow_ActionChunk[{args.arch_preset}]: {n_p / 1e6:.4f}M ({n_p:,} params) | Run with --self-test to verify.")


if __name__ == "__main__":
    main()
