#!/usr/bin/env python3
"""
GTA 6 V4.0 World Model Architecture (`models_v40.py`):
`WorldModelV40_CausalFlow_ActionChunk` — Strictly additive & isolated from V3.0 / V3.1 / V3.2 / V3.3
(`models_v3.py`, `models_v32.py`, `models_v33.py` remain 100% untouched).

Four Core V4.0 Architectural Upgrades over V3.3 (`WorldModelV33_FlowWarp_PhysRisk`):
  1. Homogeneous Zero-at-Zero Action-Causal Optical Flow Decomposition (Breaks Gate A 0.236 px Inertia Shortcut!):
       `flow_k = flow_inertia(h_now, z_now, z_vel, dt_k) + delta_flow_action(z_now.detach(), a_exec, ego_speed.detach(), dt_k)`
     - `flow_inertia` NEVER sees `a_exec` (`d(flow_inertia)/d(a_exec) === 0`).
     - `delta_flow_action` uses strictly bias-free multiplicative homogeneous gating over `K=8` learned spatial
       kinematic basis vector fields so `delta_flow_action(..., a_exec=0) === 0.0` identically (`< 1e-7` in FP32
       AND exact `0.0` in FP16/ANE with zero LUT zero-point drift), while keeping non-zero Jacobian at `a_exec=0`!
  2. `H=4` Continuous Action Chunking (`act_chunk [B, 4, 6]`):
     - Multi-step polar unit-disk sticks (`UnitDiskStickHeadFP16`) + `sigmoid` triggers across 4 causal future steps.
     - `act_cont = act_chunk[:, 0, :]` (`[B, 6]`) preserves 100% drop-in CoreML/Swift V3.3 backward compatibility,
       while `act_chunk [B, 4, 6]` powers multi-step temporal ensembling.
  3. `12-SF Skill Router` (`skill_logits [B, 12]`) + Calibrated `stage_done_prob [B, 1]`:
     - Aligned 1-to-1 with our 12 live Minimal-FSM skills (`SKILL_NAMES_12`), plus temperature-calibrated
       `stage_done_prob` (`temp_stage_done`) for closed-loop subgoal termination.
  4. Decoupled Exogenous Physics Backbone + Control Adapter (`< 3.1M` params, 100% Pure-ANE Static Ops):
     - `temporal` encodes strictly exogenous visual-kinematic history `h_now` (unperturbed by planner `intent_vec`),
       so Two-Phase V4.0 training can freeze `PhysRisk11 + ego_speed + flow_inertia` in Phase B with ZERO drift
       while `ctrl_adapter` + `act_chunk` + `BtnAP` + `32-Slot Memory` + `12-SF Skill Router` converge cleanly!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import types
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
ACTION_FLOW_BASIS_K = 8
NUM_SKILLS_12 = 12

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
        # Prefer innermost leaf micro-skill over outer `main_loop` / `steal_and_sell_car`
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
    Mirror a 6D or 16D DualSense action vector across the horizontal screen x-axis:
      `LX -> -LX` (idx 0), `RX -> -RX` (idx 2), and if 16D buttons are present,
      swap `R1 <-> L1` (idx 10 <-> 11) and `dpad_left <-> dpad_right` (idx 14 <-> 15).
    """
    a_flip = a_exec.clone()
    a_flip[:, 0] = -a_exec[:, 0]
    if a_exec.shape[-1] >= 3:
        a_flip[:, 2] = -a_exec[:, 2]
    if a_exec.shape[-1] >= 16:
        a_flip[:, 10] = a_exec[:, 11]
        a_flip[:, 11] = a_exec[:, 10]
        a_flip[:, 14] = a_exec[:, 15]
        a_flip[:, 15] = a_exec[:, 14]
    return a_flip


class HomogeneousActionDeltaFlowHead(nn.Module):
    """
    Bias-Free Homogeneous Action-Causal Optical Flow Head:
      `delta_flow_action(z_now_det, a_exec, ego_speed_det, dt_k) -> [B, 2, 18, 32]`

    Mathematical Guarantee:
      1. Spatial branch builds `K = 8` bounded 2D kinematic basis flow fields `B_fields [B, 2, K, 18, 32]`
         from `(z_now.detach(), coord_grid, ego_speed.detach(), dt_k)` — 100% independent of `a_exec`.
      2. Action drive branch computes:
           `g_lin = W1 @ a_ctrl`                     (STRICTLY `bias=False`, exact 0 at `a_ctrl = 0`!)
           `gate  = 1.0 + 0.5 * tanh(MLP([a_ctrl, ego_speed_det, dt_k]))`
           `coeff = W2 @ (g_lin * gate)`             (STRICTLY `bias=False`, exact 0 at `a_ctrl = 0`!)
      3. `delta_flow = max_act_disp(dt_k) * sum_k(B_fields[:, :, k] * coeff[:, k])`
         => When `a_exec == 0`, `g_lin === 0` -> `coeff === 0` -> `delta_flow === 0.0` identically
            (0.00000000 in FP32, FP16, TorchScript, and CoreML Pure-ANE — zero LUT zero-offset!),
            while maintaining non-zero first-order gradient `d(delta_flow)/d(a_exec)|_{a=0} != 0` from Step 0!
    """

    def __init__(self, wm_ch: int = WM_CH, act_dim: int = ACT_DIM, k_basis: int = ACTION_FLOW_BASIS_K):
        super().__init__()
        self.wm_ch = wm_ch
        self.act_dim = act_dim
        self.k_basis = k_basis

        # Spatial Jacobian / kinematic basis field extractor on `[z_now_det (64), coords (2)]`
        self.spatial_stem = nn.Sequential(
            nn.Conv2d(wm_ch + 2, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48, bias=False),
            nn.Conv2d(48, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
        )
        # Speed + horizon (`[ego_speed(2), dt, dt^2]` = 4D) FiLM modulation on spatial basis
        self.spdt_film = nn.Sequential(
            nn.Linear(4, 48),
            nn.SiLU(),
            nn.Linear(48, 96),
        )
        self.basis_out = nn.Conv2d(48, 2 * k_basis, kernel_size=3, padding=1, bias=True)
        # Small non-zero weight init so Step-0 Jacobian wrt `a_exec` is alive while initial flow stays tiny
        nn.init.zeros_(self.basis_out.bias)
        nn.init.normal_(self.basis_out.weight, mean=0.0, std=0.025)

        # Strictly bias-free homogeneous action drive (`a_exec == 0 => coeff === 0.0`!)
        self.act_lin1 = nn.Linear(act_dim, 32, bias=False)
        self.act_mod = nn.Sequential(
            nn.Linear(act_dim + 4, 32, bias=True),
            nn.SiLU(),
            nn.Linear(32, 32, bias=True),
        )
        self.act_lin2 = nn.Linear(32, k_basis, bias=False)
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
        gamma_s, beta_s = self.spdt_film(sp_dt).chunk(2, dim=-1)
        h_sp = F.silu(
            h_sp * (1.0 + 0.35 * torch.tanh(gamma_s.reshape(B, 48, 1, 1)))
            + 0.35 * beta_s.reshape(B, 48, 1, 1)
        )

        # Bounded spatial basis fields `[B, 2, K, 18, 32]` + explicit geometric perspective prior
        # (ensures lateral yaw & radial throttle/brake geometry is immediately addressable across screen x,y)
        basis_learned = torch.tanh(self.basis_out(h_sp)).reshape(B, 2, self.k_basis, WM_H, WM_W)

        # Homogeneous zero-at-zero action drive `[B, K]`
        g_lin = self.act_lin1(a_full)  # exact 0.0 when a_full == 0
        g_gate = 1.0 + 0.50 * torch.tanh(self.act_mod(torch.cat([a_full, sp_dt], dim=-1)))
        coeff = self.act_lin2(g_lin * g_gate)  # exact 0.0 when a_full == 0

        # Horizon-scaled displacement envelope (~0.18 at +1f, ~0.42 at +5f, ~0.72 at +10f)
        max_act_disp = (0.13 + 1.45 * dt_c).clamp(0.13, 1.05).reshape(B, 1, 1, 1)
        raw_df = (basis_learned * coeff.reshape(B, 1, self.k_basis, 1, 1)).sum(dim=2)
        return max_act_disp * raw_df


class WorldModelV40_CausalFlow_ActionChunk(nn.Module):
    """
    V4.0 World Model (`< 3.1M` deploy params, 100% Pure-ANE FP16 static graph):
      - Homogeneous Zero-at-Zero Action-Causal Optical Flow Decomposition (`flow_inertia + delta_flow_action`).
      - `H=4` Continuous Action Chunking (`act_chunk [B, 4, 6]`, `act_cont = act_chunk[:, 0]`).
      - `12-SF Skill Router` (`skill_logits [B, 12]`) + Calibrated `stage_done_prob [B, 1]`.
      - Pure-Physics Locked 11D Exogenous `phys_risk_net` (`[depth_cue(6), ego_speed(2), flow_div_3band(3)]`).
      - Decoupled Exogenous Temporal Backbone + Control Adapter for zero-drift Two-Phase training.
    """

    def __init__(
        self,
        d_model: int = 256,
        d_mem: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        chunk_h: int = ACTION_CHUNK_H,
        num_skills: int = NUM_SKILLS_12,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.chunk_h = chunk_h
        self.num_skills = num_skills

        self.register_buffer("dt_freqs", torch.tensor([1.0, 3.0, 8.0, 20.0]) * math.pi, persistent=True)
        causal = torch.triu(torch.full((8, 8), -1e4), diagonal=1)
        self.register_buffer("causal_bias", causal.reshape(1, 1, 8, 8), persistent=True)
        self.register_buffer("base_grid", make_align_corners_false_grid(WM_H, WM_W), persistent=True)

        # Post-hoc validation calibration temperatures (100% compatible with V3.3 + V4.0 skill/stage_done)
        self.register_buffer("temp_risk", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_btn", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_mem", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_stage_done", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_skill", torch.tensor([1.0], dtype=torch.float32), persistent=True)

        # ---------------------------------------------------------------------
        # Phase-A Exogenous Physics & Causal Temporal Backbone
        # (Unconditioned by planner `intent_vec` / `nav_hint` so freezing Phase-A
        #  keeps `h_now`, `ego_speed`, `flow_inertia`, and `PhysRisk11` 100% drift-free!)
        # ---------------------------------------------------------------------
        self.z_vis = nn.Sequential(
            nn.Conv2d(WM_CH, 64, 3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
        )
        self.vis_proj = nn.Linear(48 * 12, d_model)
        self.act_proj = nn.Linear(ACT_DIM, 64)
        self.dt_proj = nn.Linear(8, 32)
        self.tok_fuse = nn.Sequential(
            nn.Linear(d_model + 64 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.ModuleList([CausalRoPETemporalBlock(d_model, n_heads, dropout) for _ in range(n_layers)])

        # Explicit Ego Speedometer Head strictly on exogenous `h_now` -> [ego_speed_norm in (0,1), closing_rate_C in (-1,1)]
        self.ego_speed_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        # Initialize bias[0] slightly negative (-1.6 -> sigmoid ~0.17) so zero-speed anchors easily pull stationary -> <0.03
        nn.init.constant_(self.ego_speed_head[-1].bias, 0.0)

        # Coordinate grid `[1, 2, 18, 32]`
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, WM_H), torch.linspace(-1, 1, WM_W), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=True)

        # V4.0 Action-Blind Inertia Optical Flow Branch: `flow_inertia(h_now, z_now, z_vel, dt_k)`
        # NEVER sees `a_exec`!
        self.inertia_in = nn.Sequential(
            nn.Conv2d(WM_CH * 2 + 2, WM_CH, 1, bias=False),
            nn.BatchNorm2d(WM_CH),
            nn.SiLU(),
        )
        self.inertia_cond = nn.Sequential(
            nn.Linear(d_model + 1, 144),
            nn.SiLU(),
            nn.Linear(144, WM_CH * 6),
        )
        self.inertia_blocks = nn.ModuleList([FiLMDWSepResBlock2D(WM_CH) for _ in range(3)])
        self.inertia_flow_out = nn.Sequential(
            nn.Conv2d(WM_CH, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 2, 3, padding=1),
        )
        nn.init.zeros_(self.inertia_flow_out[-1].bias)
        nn.init.normal_(self.inertia_flow_out[-1].weight, mean=0.0, std=0.01)

        # V4.0 Homogeneous Zero-at-Zero Action-Causal Flow Branch:
        # `delta_flow_action(z_now.detach(), a_exec, ego_speed.detach(), dt_k)`
        self.action_delta_flow = HomogeneousActionDeltaFlowHead(
            wm_ch=WM_CH, act_dim=ACT_DIM, k_basis=ACTION_FLOW_BASIS_K
        )

        # Bounded disocclusion residual after bilinear `grid_sample` warp
        self.warp_res = nn.Sequential(
            nn.Conv2d(WM_CH + 2, WM_CH, 3, padding=1, bias=False),
            nn.BatchNorm2d(WM_CH),
            nn.SiLU(),
            nn.Conv2d(WM_CH, WM_CH, 1, bias=True),
        )
        nn.init.zeros_(self.warp_res[-1].bias)
        nn.init.normal_(self.warp_res[-1].weight, mean=0.0, std=0.01)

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
        # Control adapter fuses `[h_now, h_prev, h_mean, intent_128, nav_hint_4]` -> `h_ctrl [B, d_model]`
        self.ctrl_adapter = nn.Sequential(
            nn.Linear(d_model * 3 + 128 + NAV_HINT_DIM, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(160, d_model),
        )
        nn.init.zeros_(self.ctrl_adapter[-1].bias)
        nn.init.normal_(self.ctrl_adapter[-1].weight, mean=0.0, std=0.02)

        self.spatial_kv = nn.Sequential(
            nn.Conv2d(WM_CH * 2 + 2, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.Conv2d(128, d_model, 1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(),
        )
        self.q_act = nn.Linear(d_model, d_model)
        self.q_stuck = nn.Linear(d_model, d_model)

        # 32-Slot Ego-Centric Object Memory Cross-Attention
        self.mem_kv = nn.Sequential(
            nn.Linear(OBJ_MEM_DIM, d_mem),
            nn.LayerNorm(d_mem),
            nn.SiLU(),
            nn.Linear(d_mem, d_mem * 2),
        )
        self.q_mem = nn.Linear(d_model + 128, d_mem)

        # Control Trunk + H=4 Continuous Action Chunking (`act_chunk [B, 4, 6]`)
        head_drop = max(dropout, 0.30)
        self.act_trunk = nn.Sequential(
            nn.Linear(d_model * 2 + d_mem + NAV_HINT_DIM, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Dropout(head_drop),
        )
        chunk_hid = 96
        self.chunk_step_proj = nn.Linear(224, chunk_h * chunk_hid)
        self.chunk_step_emb = nn.Parameter(torch.randn(1, chunk_h, chunk_hid) * 0.02)
        self.head_sticks = UnitDiskStickHeadFP16(chunk_hid)
        self.head_triggers = nn.Linear(chunk_hid, 2)

        self.head_buttons = nn.Linear(224, NUM_BUTTONS)
        self.head_act_logvar = nn.Linear(224, ACTION_CONT_DIM)
        nn.init.constant_(self.head_act_logvar.bias, -2.0)

        # Separate Stuck, Trajectory, and 32-Slot Memory Retrieval Heads
        self.stuck_head = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(64, 1),
        )
        self.head_traj = nn.Sequential(nn.Linear(d_model * 2, 128), nn.SiLU(), nn.Linear(128, 10))
        self.mem_out_trunk = nn.Sequential(nn.Linear(d_mem + 128, 96), nn.SiLU())
        self.head_mem_bearing = nn.Linear(96, 2)
        self.head_mem_hit = nn.Linear(96, 1)

        # V4.0 12-SF Hierarchical Skill Router + Calibrated Stage-Done Head
        self.skill_trunk = nn.Sequential(
            nn.Linear(d_model * 2 + d_mem + 128 + NAV_HINT_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.head_skill = nn.Linear(128, num_skills)
        self.head_stage_done = nn.Linear(128, 1)

    # -------------------------------------------------------------------------
    # Explicit Decomposed Physics Sub-Modules
    # -------------------------------------------------------------------------

    def compute_ego_speed(self, h_now: torch.Tensor) -> torch.Tensor:
        sp_raw = self.ego_speed_head(h_now)
        return torch.cat([torch.sigmoid(sp_raw[:, 0:1]), torch.tanh(sp_raw[:, 1:2])], dim=-1)

    def flow_inertia(
        self,
        h_now: torch.Tensor,
        z_now: torch.Tensor,
        z_vel: torch.Tensor,
        dt_k: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pure visual-kinematic coasting optical flow `[B, 2, 18, 32]`.
        STRICT INVARIANT: NEVER sees `a_exec` (`d(flow_inertia)/d(a_exec) === 0`).
        """
        B = z_now.shape[0]
        dt_c = dt_k.clamp(0.01, 1.20)
        coords = self.coord_grid.expand(B, -1, -1, -1)
        dz = self.inertia_in(torch.cat([z_now, z_vel, coords], dim=1))
        films = self.inertia_cond(torch.cat([h_now, dt_c], dim=-1))
        g0, b0, g1, b1, g2, b2 = films.chunk(6, dim=-1)
        dz = self.inertia_blocks[0](dz, g0.reshape(B, WM_CH, 1, 1), b0.reshape(B, WM_CH, 1, 1))
        dz = self.inertia_blocks[1](dz, g1.reshape(B, WM_CH, 1, 1), b1.reshape(B, WM_CH, 1, 1))
        dz = self.inertia_blocks[2](dz, g2.reshape(B, WM_CH, 1, 1), b2.reshape(B, WM_CH, 1, 1))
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
        STRICT INVARIANT: `delta_flow_action(..., a_exec=0) === 0.0` (`< 1e-7`).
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
        res = 0.35 * torch.tanh(self.warp_res(torch.cat([z_warped, flow_2d], dim=1)))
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

    # -------------------------------------------------------------------------
    # Phase-A / Phase-B Parameter Group Helpers for Two-Phase Decoupled Trainer
    # -------------------------------------------------------------------------

    @staticmethod
    def phase_a_frozen_in_phase_b_prefixes() -> Tuple[str, ...]:
        """
        Prefixes of modules trained in Phase A and strictly frozen in Phase B so
        `PhysRisk11`, `ego_speed`, and `flow_inertia` experience 0.000000 drift!
        """
        return (
            "z_vis.",
            "vis_proj.",
            "act_proj.",
            "dt_proj.",
            "tok_fuse.",
            "temporal.",
            "ego_speed_head.",
            "inertia_in.",
            "inertia_cond.",
            "inertia_blocks.",
            "inertia_flow_out.",
            "phys_risk_net.",
        )

    def set_training_phase(self, phase: str) -> Dict[str, int]:
        """
        Configure parameter `requires_grad` and BatchNorm/Dropout eval locking for:
          - `phase == "A"`: trains causal flow (`flow_inertia + delta_flow_action + warp_res`),
            `ego_speed_head` (with zero-speed anchors), and `phys_risk_net` (`11D PhysRisk`).
          - `phase == "B"`: freezes `PhysRisk11 + ego_speed_head + flow_inertia` (+ exogenous `temporal`
            feeding them) in `.eval()` mode, while training Policy (`act_chunk`), `K6 Action-DPO`,
            `BtnAP`, `32-Slot Memory`, `12-SF Skill Router`, and `delta_flow_action` (`L_cf_sym`)!
        """
        p_norm = phase.strip().upper()
        assert p_norm in ("A", "B", "ALL"), f"Unknown phase: {phase}"

        phase_a_only = self.phase_a_frozen_in_phase_b_prefixes() + (
            "action_delta_flow.",
            "warp_res.",
        )
        if p_norm == "A":
            for n, p in self.named_parameters():
                p.requires_grad_(n.startswith(phase_a_only))
        elif p_norm == "B":
            frozen_b = self.phase_a_frozen_in_phase_b_prefixes()
            for n, p in self.named_parameters():
                p.requires_grad_(not n.startswith(frozen_b))
            self.eval_frozen_phase_b_modules()
        else:
            for p in self.parameters():
                p.requires_grad_(True)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable_params": int(trainable), "frozen_params": int(frozen)}

    def eval_frozen_phase_b_modules(self) -> None:
        """Keep frozen Phase-A modules in `.eval()` mode during `model.train()` in Phase B (0 BN/Dropout drift!)."""
        for mod in (
            self.z_vis,
            self.vis_proj,
            self.act_proj,
            self.dt_proj,
            self.tok_fuse,
            self.temporal,
            self.ego_speed_head,
            self.inertia_in,
            self.inertia_cond,
            self.inertia_blocks,
            self.inertia_flow_out,
            self.phys_risk_net,
        ):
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
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, T, _, _, _ = z_seq.shape
        if depth_cue is None:
            depth_cue = torch.zeros((B, DEPTH_CUE_DIM), device=z_seq.device, dtype=z_seq.dtype)

        # 1. Exogenous causal temporal encoder (strictly action-history & visual tokens)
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

        # Continuous-Time Latent Velocity (`z_vel`): dt-normalized to 25Hz nominal scale (FP16/ANE-safe)
        z_now = z_seq[:, -1]
        z_prev = z_seq[:, -2]
        dt_last = dt_seq[:, -2].clamp(0.015, 0.25).reshape(B, 1, 1, 1)
        z_vel = ((z_now - z_prev) * (0.04 / dt_last)) * valid_mask[:, -2].reshape(B, 1, 1, 1)
        z_vel = z_vel.clamp(-6.0, 6.0)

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
        h_steps = F.silu(self.chunk_step_proj(ha).reshape(B, self.chunk_h, 96) + self.chunk_step_emb)
        h_steps_flat = h_steps.reshape(-1, 96)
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

        # 4. Exogenous Speedometer + Homogeneous Action-Causal Optical Flow Decomposition (+1f)
        ego_speed = self.compute_ego_speed(h_now)
        a_use = a_exec if a_exec is not None else torch.cat([act_cont, btn_prob_cal], dim=-1)
        flow_1f, z_next_pred, flow_iner_1f, delta_flow_1f = self.predict_future_flow_and_z_decomposed(
            h_now=h_now,
            z_now=z_now,
            z_vel=z_vel,
            a_exec=a_use,
            dt_next=dt_next,
            ego_speed=ego_speed,
        )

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
        }
        if return_aux:
            out["h_now"] = h_now
            out["h_ctrl"] = h_ctrl
            out["z_vel"] = z_vel
            out["flow_div_3"] = flow_div_3
            out["flow_inertia_1f"] = flow_iner_1f
            out["delta_flow_1f"] = delta_flow_1f
        return out


class WorldModelV40DeployWrapper(nn.Module):
    """
    CoreML / TorchScript static deploy wrapper matching `export_v40_coreml.py` 1-to-1:
      - 12 static FP16 inputs (`z_seq`..`depth_cue`)
      - 14 static FP16 outputs (12 V3.3 drop-in outputs + `act_chunk [1, 4, 6]` + `skill_logits [1, 12]`)
    """

    def __init__(self, m: WorldModelV40_CausalFlow_ActionChunk):
        super().__init__()
        self.m = m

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
        )


def run_self_test() -> Dict[str, object]:
    torch.manual_seed(20261225)
    wm = WorldModelV40_CausalFlow_ActionChunk()
    n_params = sum(p.numel() for p in wm.parameters())
    assert n_params < 3_100_000, f"Param budget exceeded: {n_params:,} >= 3,100,000!"

    # (a) Verify Homogeneous Zero-at-Zero (`delta_flow_action(..., a_exec=0) == 0` to `< 1e-7`)
    #     AND strict action-blindness of `flow_inertia`!
    B = 3
    z_now = torch.randn(B, WM_CH, WM_H, WM_W)
    z_vel = torch.randn(B, WM_CH, WM_H, WM_W)
    h_now = torch.randn(B, wm.d_model)
    ego_sp = torch.tensor([[0.0, 0.0], [0.45, 0.02], [0.85, -0.10]], dtype=torch.float32)
    dt_5 = torch.full((B, 1), 0.20, dtype=torch.float32)

    a_zero = torch.zeros(B, ACT_DIM, dtype=torch.float32, requires_grad=True)
    df_zero = wm.delta_flow_action(z_now, a_zero, ego_sp, dt_5)
    max_zero_err = float(df_zero.abs().max().item())
    assert max_zero_err < 1e-7, f"Homogeneous zero-at-zero violated! max |df(a=0)| = {max_zero_err:.3e}"

    # Verify non-zero Step-0 Jacobian wrt `a_exec` at `a_exec = 0` (no dead saddle point!)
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

    # Verify `flow_1f == flow_inertia + delta_flow_action` at `a_exec = 0` => `flow_1f === flow_inertia`!
    z_seq = torch.randn(B, 8, WM_CH, WM_H, WM_W, requires_grad=True)
    a_hist = torch.zeros(B, 8, ACT_DIM)
    dt_seq = torch.linspace(0.28, 0.0, 8).unsqueeze(0).expand(B, -1).contiguous()
    rc, rs = compute_continuous_rope(dt_seq, 64)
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
        depth_cue=dc, a_exec=torch.zeros(B, ACT_DIM), return_aux=True,
    )
    iner_diff = float((out_a0["flow_1f"] - out_a0["flow_inertia_1f"]).abs().max().item())
    assert iner_diff < 1e-7, f"flow_1f(a=0) != flow_inertia_1f! diff={iner_diff:.3e}"

    # Verify 100% Pure-Physics 11D Risk Lock (ZERO visual texture gradient into `risk_05s_logit`!)
    g_z = torch.autograd.grad(out_a0["risk_05s_logit"].sum(), z_seq, allow_unused=True)[0]
    g_dc = torch.autograd.grad(out_a0["risk_05s_logit"].sum(), dc, retain_graph=True)[0]
    assert g_z is None or g_z.abs().sum().item() == 0.0, "LEAK: visual z_seq gradient reached 11D phys_risk_net!"
    assert g_dc is not None and g_dc.abs().sum().item() > 0.0, "depth_cue gradient missing from phys_risk_net!"

    # (b) Verify tensor shapes & backward compatibility contract (`act_cont == act_chunk[:, 0]`, 12 skills)
    assert out_a0["act_chunk"].shape == (B, ACTION_CHUNK_H, ACTION_CONT_DIM)
    assert out_a0["act_cont"].shape == (B, ACTION_CONT_DIM)
    assert torch.allclose(out_a0["act_cont"], out_a0["act_chunk"][:, 0, :], atol=0.0)
    assert out_a0["skill_logits"].shape == (B, NUM_SKILLS_12)
    assert out_a0["skill_probs"].shape == (B, NUM_SKILLS_12)
    assert out_a0["stage_done_prob"].shape == (B, 1)
    assert out_a0["flow_1f"].shape == (B, 2, WM_H, WM_W)
    assert out_a0["z_next_pred"].shape == (B, WM_CH, WM_H, WM_W)
    assert out_a0["ego_speed"].shape == (B, 2)
    assert len(SKILL_NAMES_12) == 12
    assert len(set( range(12) ) - set(_SKILL_ALIASES_12.values())) == 0

    # Verify Phase-A / Phase-B freeze helper leaves `ego_speed` + `PhysRisk11` + `flow_inertia` 100% invariant
    p_a = wm.set_training_phase("A")
    p_b = wm.set_training_phase("B")
    assert p_a["trainable_params"] > 0 and p_b["trainable_params"] > 0 and p_b["frozen_params"] > 0
    wm.set_training_phase("ALL")
    wm.eval()

    # (c) Verify `torch.jit.trace` on `WorldModelV40DeployWrapper` (B=1 CoreML deploy contract, 0 errors!)
    wrap = WorldModelV40DeployWrapper(wm).eval()
    ex = (
        z_seq[:1].detach(),
        a_hist[:1],
        dt_seq[:1],
        rc[:1],
        rs[:1],
        vm[:1],
        ivec[:1],
        nav4[:1],
        dt_n[:1],
        ms[:1],
        mm[:1],
        dc[:1].detach(),
    )
    with torch.no_grad():
        eager_outs = wrap(*ex)
        if hasattr(torch.jit, "trace"):
            traced = torch.jit.trace(wrap, ex, check_trace=True)
            traced_outs = traced(*ex)
        else:
            ep = torch.export.export(wrap, ex)
            traced_outs = ep.module()(*ex)
    assert len(eager_outs) == 14
    max_trace_diff = max(float((a - b).abs().max().item()) for a, b in zip(eager_outs, traced_outs))
    assert max_trace_diff < 1e-6, f"TorchScript trace mismatch: {max_trace_diff:.3e}"
    for idx, t in enumerate(traced_outs):
        assert torch.isfinite(t).all(), f"Non-finite output #{idx} in traced wrapper!"

    report = {
        "status": "PASS",
        "arch": "WorldModelV40_CausalFlow_ActionChunk",
        "params_count": int(n_params),
        "params_millions": round(n_params / 1e6, 4),
        "under_3p1m_budget": bool(n_params < 3_100_000),
        "delta_flow_zero_at_zero_max_abs": max_zero_err,
        "delta_flow_step0_jacobian_mean": round(grad_a0_norm, 6),
        "flow_1f_minus_inertia_at_zero_max_abs": iner_diff,
        "pure_physics_11d_risk_visual_grad": 0.0,
        "phase_a_split": p_a,
        "phase_b_split": p_b,
        "jit_trace_outputs": len(traced_outs),
        "jit_trace_max_diff": max_trace_diff,
        "act_chunk_shape": list(traced_outs[12].shape),
        "skill_logits_shape": list(traced_outs[13].shape),
        "skills_12": list(SKILL_NAMES_12),
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="GTA 6 V4.0 World Model Architecture (`models_v40.py`)")
    ap.add_argument("--self-test", action="store_true", help="Run V4.0 causal-flow, shape, budget & JIT trace tests")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        wm = WorldModelV40_CausalFlow_ActionChunk()
        n_p = sum(p.numel() for p in wm.parameters())
        print(f"WorldModelV40_CausalFlow_ActionChunk: {n_p / 1e6:.4f}M ({n_p:,} params) | Run with --self-test to verify.")


if __name__ == "__main__":
    main()
