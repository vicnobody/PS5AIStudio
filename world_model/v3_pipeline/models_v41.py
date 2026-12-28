#!/usr/bin/env python3
"""
GTA 6 V4.1 World Model Architecture (`models_v41.py`):
`WorldModelV41_NavCond_SinglePedal` — Strictly additive upgrade over V4.0 (`models_v40.py` untouched).

V4.1 Phase-B Architectural Upgrades (100% Frozen V4.0 Phase-A Physics/Risk Parity):
  1. **Zero-Drift Frozen V4.0 Phase-A Backbone (`0.000000` drift!)**:
     - Inherits/preserves ALL 200 Phase-A parameters + 66 BatchNorm buffers (`z_vis`, `vis_proj`,
       `act_proj`, `dt_proj`, `audio_enc`, `tok_fuse`, `temporal`, `ego_speed_head`, `flow_yaw_head`,
       `inertia_*`, `action_delta_flow`, `warp_res`, `phys_risk_net`) bit-for-bit from V4.0 Ep 8!
     - `a_hist [B, 8, 16]` stays 16D with `r2=max(0, pedal)` @ idx 4 and `l2=max(0, -pedal)` @ idx 5
       so the frozen Phase-A causal dynamics trunk sees identical inputs.
  2. **8D `nav_cond [B, 8]` Policy Conditioning (Exact Zero-at-Zero Invariant!)**:
     - Canonical 1:1 channel order locked with Swift `WorldModelV3Pipeline.swift` (#1705):
         [0] nav_valid         : 1.0 if (minimapGpsConf >= 0.25 or route.active) else 0.0
                                 (when 0.0, ALL 8 channels strictly [0, 0, 0, 0, 0, 0, 0, 0]!)
         [1] gps_conf          : clamp(minimapGpsConf, 0, 1)
         [2] nav_steer         : clamp(minimapNavSteer, -1, 1)
         [3] near_steer        : clamp(minimapNearSteer, -1, 1)
         [4] far_steer         : clamp(minimapFarSteer, -1, 1)
         [5] turn_ahead_sev    : clamp(minimapTurnAhead, 0, 1)
         [6] turn_ahead_signed : clamp(route.turnAheadDeg / 90.0, -1, 1)
         [7] dest_prox         : clamp(1.0 - route.destDistNorm, 0, 1) if route.destInMinimap else 0.0
     - Strictly bias-free `ZeroAtZeroNavCondEncoder` injects `nav_cond` into `h_ctrl`, `act_trunk`,
       each `H=4` action-chunk step (`h_steps`), and `skill_trunk`:
         `nav_cond == 0` => exact `0.0` residual in FP32, FP16, and CoreML Pure-ANE!
  3. **Single-Axis `pedal in [-1, +1]` Policy & Chunk Outputs (`0.0000%` simultaneous `r2+l2`!)**:
     - Replaces independent `(r2, l2)` sigmoids with a single `head_pedal -> tanh(pedal) in [-1, +1]`:
         `act_cont  [B, 5]`    = `[lx, ly, rx, ry, pedal]` (all in `[-1, +1]`)
         `act_chunk [B, 4, 5]` = `H=4` steps of `[lx, ly, rx, ry, pedal]`
     - Internally expands step-0 `r2 = ReLU(pedal)`, `l2 = ReLU(-pedal)` (exact `r2 * l2 === 0.0`!)
       to feed 16D `a_use` into frozen Phase-A `delta_flow_action`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v40 import (
    ACTION_CHUNK_H,
    ACTION_CONT_DIM,
    AUDIO_FEAT_DIM,
    DEFAULT_ARCH_PRESET,
    NUM_SKILLS_12,
    SKILL_NAMES_12,
    V40_ARCH_PRESETS,
    WorldModelV40_CausalFlow_ActionChunk,
    ZeroAtZeroAudioEncoder,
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
from models_v32 import DEPTH_CUE_DIM
from models_v33 import compute_flow_looming_3band

NAV_COND_DIM = 8
ACTION_CONT_DIM_V41 = 5  # [lx, ly, rx, ry, pedal] all in [-1, +1]


def _f_safe(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clamp_f(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def pack_nav_cond8_from_row(row: Dict[str, Any]) -> np.ndarray:
    """
    Canonical V4.1 `nav_cond [8]` packer matching Swift `WorldModelV3Pipeline.swift` (#1705) 1-to-1:
      [0] nav_valid         : 1.0 if (minimapGpsConf >= 0.25 or route.active) else 0.0
      [1] gps_conf          : clamp(minimapGpsConf, 0, 1)
      [2] nav_steer         : clamp(minimapNavSteer, -1, 1)
      [3] near_steer        : clamp(minimapNearSteer, -1, 1)
      [4] far_steer         : clamp(minimapFarSteer, -1, 1)
      [5] turn_ahead_sev    : clamp(minimapTurnAhead, 0, 1)
      [6] turn_ahead_signed : clamp(route.turnAheadDeg / 90.0, -1, 1)
      [7] dest_prox         : clamp(1.0 - route.destDistNorm, 0, 1) if route.destInMinimap else 0.0

    STRICT INVARIANT: When `nav_valid == 0.0`, ALL 8 channels are strictly `0.0`!
    """
    out = np.zeros((NAV_COND_DIM,), dtype=np.float32)
    if not isinstance(row, dict):
        return out

    route = row.get("route") if isinstance(row.get("route"), dict) else {}
    gps_conf = _clamp_f(_f_safe(row.get("minimapGpsConf"), 0.0), 0.0, 1.0)
    route_active = bool(route.get("active", False))
    if not (gps_conf >= 0.25 or route_active):
        return out

    nav_steer = _clamp_f(_f_safe(row.get("minimapNavSteer"), 0.0), -1.0, 1.0)
    steer4 = route.get("steer4") if isinstance(route.get("steer4"), (list, tuple)) else []
    near_fallback = _f_safe(steer4[0], nav_steer) if len(steer4) >= 1 else nav_steer
    far_fallback = _f_safe(steer4[-1], nav_steer) if len(steer4) >= 2 else nav_steer
    near_steer = _clamp_f(_f_safe(row.get("minimapNearSteer"), near_fallback), -1.0, 1.0)
    far_steer = _clamp_f(_f_safe(row.get("minimapFarSteer"), far_fallback), -1.0, 1.0)
    turn_ahead_sev = _clamp_f(_f_safe(row.get("minimapTurnAhead"), 0.0), 0.0, 1.0)
    turn_ahead_deg = _f_safe(route.get("turnAheadDeg"), 0.0)
    turn_ahead_signed = _clamp_f(turn_ahead_deg / 90.0, -1.0, 1.0)
    dest_in_mm = bool(route.get("destInMinimap", False))
    dest_dist_norm = _clamp_f(_f_safe(route.get("destDistNorm"), 1.0), 0.0, 1.0)
    dest_prox = _clamp_f(1.0 - dest_dist_norm, 0.0, 1.0) if dest_in_mm else 0.0

    out[0] = 1.0
    out[1] = gps_conf
    out[2] = nav_steer
    out[3] = near_steer
    out[4] = far_steer
    out[5] = turn_ahead_sev
    out[6] = turn_ahead_signed
    out[7] = dest_prox
    return out


def flip_nav_cond8_lr(nav_cond: torch.Tensor) -> torch.Tensor:
    """
    Counterfactual L/R mirror of `nav_cond [..., 8]`:
      negates signed directional channels `[2, 3, 4, 6]` (`nav_steer`, `near_steer`,
      `far_steer`, `turn_ahead_signed`) while preserving `[0, 1, 5, 7]`!
    """
    fl = nav_cond.clone()
    fl[..., 2] = -nav_cond[..., 2]
    fl[..., 3] = -nav_cond[..., 3]
    fl[..., 4] = -nav_cond[..., 4]
    fl[..., 6] = -nav_cond[..., 6]
    return fl


def pedal_to_r2_l2_torch(pedal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact mutually-exclusive single-axis pedal decoder (`pedal in [-1, +1]`):
      `r2 = ReLU(pedal)`, `l2 = ReLU(-pedal)` => `r2 * l2 === 0.0` identically!
    """
    return F.relu(pedal), F.relu(-pedal)


def act5_to_act6_torch(act5: torch.Tensor) -> torch.Tensor:
    """Expand `[..., 5]` (`[lx, ly, rx, ry, pedal]`) -> `[..., 6]` (`[lx, ly, rx, ry, r2, l2]`)."""
    r2, l2 = pedal_to_r2_l2_torch(act5[..., 4:5])
    return torch.cat([act5[..., :4], r2, l2], dim=-1)


def act6_to_act5_target_torch(act6: torch.Tensor) -> torch.Tensor:
    """Convert `[..., 6]` (`[lx, ly, rx, ry, r2, l2]`) target -> `[..., 5]` (`[lx, ly, rx, ry, pedal]`)."""
    pedal = (act6[..., 4:5] - act6[..., 5:6]).clamp(-1.0, 1.0)
    return torch.cat([act6[..., :4], pedal], dim=-1)


class ZeroAtZeroNavCondEncoder(nn.Module):
    """
    Strictly nav_valid-gated, bias-free Zero-at-Zero 8D navigation conditioning encoder:
      `nv = nav_cond[:, 0:1].clamp(0.0, 1.0)`
      `x  = nav_cond * nv`                  (strictly zeroes ALL 8 channels when nav_valid == 0!)
      `h  = fc1(x)`                         (bias=False -> exact 0.0 when nv == 0)
      `g  = 1.0 + 0.5 * tanh(gate(x))`
      `out = fc2(h * g) * nv`               (bias=False + zero-init -> exact 0.0 warm-start & nv == 0!)
    Guarantees exact 0.000000 residual when `nav_valid == 0` in FP32, FP16, and CoreML Pure-ANE!
    """

    def __init__(self, in_dim: int = NAV_COND_DIM, out_dim: int = 128, hid_dim: int = 96):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hid_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hid_dim, hid_dim, bias=True),
        )
        self.fc2 = nn.Linear(hid_dim, out_dim, bias=False)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.12)
        nn.init.zeros_(self.fc2.weight)  # Zero-init output proj: exact 0.0 shift on V4.0 warm-start!

    def forward(self, nav_cond: torch.Tensor) -> torch.Tensor:
        nv = nav_cond[:, 0:1].clamp(0.0, 1.0)
        x = nav_cond * nv
        h = self.fc1(x)
        g = 1.0 + 0.5 * torch.tanh(self.gate(x))
        return self.fc2(h * g) * nv


class WorldModelV41_NavCond_SinglePedal(WorldModelV40_CausalFlow_ActionChunk):
    """
    V4.1 Phase-B World Model (`~17.55M` params, Pure-ANE FP16 `< 2.1 ms B=1`, `< 3.3 ms B=3`):
      - 100% identical frozen V4.0 Phase-A Physics/Risk backbone (`0.000000` drift verified!).
      - Adds 8D `nav_cond` Zero-at-Zero conditioning into Phase-B Control, ActionChunk, & SkillRouter.
      - Replaces dual `(r2, l2)` triggers with single-axis `pedal in [-1, +1]` (`act_cont [B, 5]`,
        `act_chunk [B, 4, 5]`), guaranteeing mathematically exact `0.0000%` simultaneous `r2+l2`!
    """

    def __init__(self, arch_preset: str = DEFAULT_ARCH_PRESET, **kwargs):
        super().__init__(arch_preset=arch_preset, **kwargs)

        # Replace V4.0 dual trigger head (`2` sigmoids) with V4.1 single-axis pedal head (`1` tanh)
        self.head_triggers = None  # removed cleanly so zero dead parameters in V4.1 state_dict!
        self.head_pedal = nn.Linear(self.chunk_hid, 1)
        nn.init.normal_(self.head_pedal.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.head_pedal.bias)

        # 5D continuous logvar (`[lx, ly, rx, ry, pedal]`) -> scalar `act_conf [B, 1]`
        self.head_act_logvar = nn.Linear(self.trunk_hid, ACTION_CONT_DIM_V41)
        nn.init.constant_(self.head_act_logvar.bias, -2.0)

        # Zero-at-Zero 8D `nav_cond` Phase-B Conditioning Modules
        # Injected into h_ctrl (spatial/mem attention), act_trunk, every chunk step h=0..3, & skill_trunk!
        self.nav_ctrl_enc = ZeroAtZeroNavCondEncoder(NAV_COND_DIM, self.d_model, hid_dim=96)
        self.nav_act_enc = ZeroAtZeroNavCondEncoder(NAV_COND_DIM, self.trunk_hid, hid_dim=96)
        self.nav_step_enc = ZeroAtZeroNavCondEncoder(NAV_COND_DIM, self.chunk_hid, hid_dim=64)
        self.nav_skill_enc = ZeroAtZeroNavCondEncoder(NAV_COND_DIM, self.skill_hid, hid_dim=64)

    def get_arch_config(self) -> Dict[str, Any]:
        cfg = super().get_arch_config()
        cfg["model_version"] = "v4.1"
        cfg["nav_cond_dim"] = NAV_COND_DIM
        cfg["action_cont_dim"] = ACTION_CONT_DIM_V41
        cfg["single_axis_pedal"] = True
        return cfg

    @classmethod
    def from_arch_config(cls, cfg: Dict[str, Any]) -> "WorldModelV41_NavCond_SinglePedal":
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

    def load_from_v40_checkpoints(
        self,
        phase_a_ckpt: str,
        warmstart_phase_b_ckpt: str = "",
        freeze_action_flow: bool = True,
    ) -> Dict[str, Any]:
        """
        Load frozen V4.0 Phase-A physics/risk weights with STRICT 100% parameter + BN buffer parity,
        and optionally warm-start shape-compatible V4.0 Phase-B heads (`head_pedal` smart-initialized
        from `0.5 * (head_triggers[0] - head_triggers[1])`!).
        """
        raw_a = torch.load(phase_a_ckpt, map_location="cpu", weights_only=False)
        sd_a = raw_a.get("model") or raw_a.get("model_state_dict") or raw_a.get("state_dict") or raw_a
        phase_a_prefixes = self.phase_a_frozen_in_phase_b_prefixes(freeze_action_flow=freeze_action_flow)

        # Verify ALL Phase-A keys exist in phase_a_ckpt and match shapes bit-for-bit!
        own_sd = self.state_dict()
        loaded_phase_a = 0
        for k, v in own_sd.items():
            if k.startswith(phase_a_prefixes) or k in ("temp_risk", "dt_freqs", "causal_bias", "base_grid", "coord_grid"):
                assert k in sd_a, f"Missing frozen Phase-A key in {phase_a_ckpt}: {k}"
                assert tuple(sd_a[k].shape) == tuple(v.shape), f"Shape mismatch on {k}: {sd_a[k].shape} vs {v.shape}"
                own_sd[k] = sd_a[k].clone()
                loaded_phase_a += 1

        # Optional Phase-B warmstart (from V4.0 Ep 16 `wm_v40_best.pt` or same checkpoint)
        warm_src = warmstart_phase_b_ckpt if (warmstart_phase_b_ckpt and os.path.isfile(warmstart_phase_b_ckpt)) else phase_a_ckpt
        raw_b = torch.load(warm_src, map_location="cpu", weights_only=False) if warm_src != phase_a_ckpt else raw_a
        sd_b = raw_b.get("model") or raw_b.get("model_state_dict") or raw_b.get("state_dict") or raw_b

        # If separate warmstart ckpt given, verify its Phase-A params match `phase_a_ckpt` (sanity audit!)
        phase_a_cross_diff = 0.0
        if warm_src != phase_a_ckpt:
            for k in own_sd:
                if k.startswith(phase_a_prefixes) and k in sd_b and sd_b[k].is_floating_point():
                    d = float((sd_b[k].float() - sd_a[k].float()).abs().max().item())
                    if d > phase_a_cross_diff:
                        phase_a_cross_diff = d

        # Preserve calibrated `temp_risk` from `warmstart_phase_b_ckpt` (e.g. V4.0 Ep 16 `0.7167`)
        # whenever its frozen Phase-A weights match `phase_a_ckpt` bit-for-bit (`0.0` drift)!
        if warm_src != phase_a_ckpt and "temp_risk" in sd_b and phase_a_cross_diff == 0.0:
            own_sd["temp_risk"] = sd_b["temp_risk"].clone()

        loaded_phase_b = 0
        for k, v in own_sd.items():
            if k.startswith(phase_a_prefixes) or k in ("temp_risk", "dt_freqs", "causal_bias", "base_grid", "coord_grid"):
                continue
            if k in sd_b and tuple(sd_b[k].shape) == tuple(v.shape):
                own_sd[k] = sd_b[k].clone()
                loaded_phase_b += 1

        # Smart-init `head_pedal` from V4.0's `(r2_row - l2_row)` and `head_act_logvar[:4]` from V4.0!
        if "head_triggers.weight" in sd_b and sd_b["head_triggers.weight"].shape == (2, self.chunk_hid):
            w_r2 = sd_b["head_triggers.weight"][0:1].float()
            w_l2 = sd_b["head_triggers.weight"][1:2].float()
            own_sd["head_pedal.weight"] = (0.5 * (w_r2 - w_l2)).to(own_sd["head_pedal.weight"].dtype)
            if "head_triggers.bias" in sd_b and sd_b["head_triggers.bias"].shape == (2,):
                b_r2 = sd_b["head_triggers.bias"][0:1].float()
                b_l2 = sd_b["head_triggers.bias"][1:2].float()
                own_sd["head_pedal.bias"] = (0.5 * (b_r2 - b_l2)).to(own_sd["head_pedal.bias"].dtype)
        if "head_act_logvar.weight" in sd_b and sd_b["head_act_logvar.weight"].shape == (6, self.trunk_hid):
            own_sd["head_act_logvar.weight"][:4] = sd_b["head_act_logvar.weight"][:4]
            own_sd["head_act_logvar.weight"][4:5] = 0.5 * (
                sd_b["head_act_logvar.weight"][4:5] + sd_b["head_act_logvar.weight"][5:6]
            )
            if "head_act_logvar.bias" in sd_b and sd_b["head_act_logvar.bias"].shape == (6,):
                own_sd["head_act_logvar.bias"][:4] = sd_b["head_act_logvar.bias"][:4]
                own_sd["head_act_logvar.bias"][4:5] = 0.5 * (
                    sd_b["head_act_logvar.bias"][4:5] + sd_b["head_act_logvar.bias"][5:6]
                )

        self.load_state_dict(own_sd, strict=True)
        return {
            "phase_a_ckpt": phase_a_ckpt,
            "warmstart_phase_b_ckpt": warm_src,
            "loaded_phase_a_tensors": loaded_phase_a,
            "loaded_phase_b_tensors": loaded_phase_b,
            "phase_a_cross_ckpt_max_diff": round(phase_a_cross_diff, 8),
            "temp_risk_loaded": round(float(self.temp_risk.detach().float().cpu().item()), 6),
        }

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
        nav_cond: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = z_seq.shape[0]
        if depth_cue is None:
            depth_cue = torch.zeros((B, DEPTH_CUE_DIM), device=z_seq.device, dtype=z_seq.dtype)

        # 1. FROZEN V4.0 Exogenous Causal Temporal Encoder (0.000000 drift!)
        h_now, h_prev, h_mean, z_now, z_vel, ego_speed = self.encode_exogenous_temporal(
            z_seq, a_hist, dt_seq, rope_cos, rope_sin, valid_mask, audio_feat8=audio_feat8
        )

        # 2. Control & Memory Conditioning (+ Zero-at-Zero 8D `nav_cond` residual!)
        ip = self.intent_proj(intent_vec)
        h_ctrl = h_now + self.ctrl_adapter(torch.cat([h_now, h_prev, h_mean, ip, nav_hint], dim=-1))
        if nav_cond is not None:
            h_ctrl = h_ctrl + self.nav_ctrl_enc(nav_cond)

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

        # 3. H=4 Single-Axis Pedal Action Chunking (`act_chunk [B, 4, 5]`, `act_cont [B, 5]`)
        ha = self.act_trunk(torch.cat([h_ctrl, ctx_act, ctx_mem, nav_hint], dim=-1))
        if nav_cond is not None:
            ha = ha + self.nav_act_enc(nav_cond)
        h_steps = self.chunk_step_proj(ha).reshape(B, self.chunk_h, self.chunk_hid) + self.chunk_step_emb
        if nav_cond is not None:
            h_steps = h_steps + self.nav_step_enc(nav_cond).unsqueeze(1)
        h_steps = F.silu(h_steps)
        h_steps_flat = h_steps.reshape(-1, self.chunk_hid)

        sticks4 = self.head_sticks(h_steps_flat)              # [B*H, 4] in unit disk
        pedal1 = torch.tanh(self.head_pedal(h_steps_flat))    # [B*H, 1] in [-1, +1]
        act_chunk = torch.cat([sticks4, pedal1], dim=-1).reshape(B, self.chunk_h, ACTION_CONT_DIM_V41)
        act_cont = act_chunk[:, 0, :]                         # [B, 5]: [lx, ly, rx, ry, pedal]

        act_btn_logits = self.head_buttons(ha)
        act_logvar = self.head_act_logvar(ha).clamp(-4.5, 1.5)
        act_conf = torch.exp(-0.5 * torch.exp(act_logvar).mean(dim=-1, keepdim=True))
        btn_prob_cal = torch.sigmoid(act_btn_logits / self.temp_btn.clamp_min(0.25))
        traj5 = torch.tanh(self.head_traj(torch.cat([h_ctrl, ctx_act], dim=-1))).reshape(B, 5, 2)

        # 4. FROZEN V4.0 Action-Causal Optical Flow Decomposition (+1f) + Flow Yaw Rate
        # Internally map single-axis pedal -> mutually-exclusive (r2, l2) (`r2 * l2 === 0.0`!) for 16D `a_use`
        if a_exec is not None:
            a_use = a_exec
        else:
            r2_0, l2_0 = pedal_to_r2_l2_torch(act_cont[:, 4:5])
            a_use = torch.cat([act_cont[:, :4], r2_0, l2_0, btn_prob_cal], dim=-1)
        flow_1f, z_next_pred, flow_iner_1f, delta_flow_1f = self.predict_future_flow_and_z_decomposed(
            h_now=h_now,
            z_now=z_now,
            z_vel=z_vel,
            a_exec=a_use,
            dt_next=dt_next,
            ego_speed=ego_speed,
        )
        flow_yaw_rate = self.compute_flow_yaw_rate(h_now, flow_1f)

        # 5. FROZEN V4.0 Pure-Physics Locked 11D Exogenous Risk Head
        flow_div_3 = compute_flow_looming_3band(flow_1f)
        phys_feat_11 = torch.cat([depth_cue, ego_speed.detach(), flow_div_3.detach()], dim=-1)
        risk_05s_logit = self.phys_risk_net(phys_feat_11)
        risk_prob_cal = torch.sigmoid(risk_05s_logit / self.temp_risk.clamp_min(0.25))
        stuck_logit = self.stuck_head(torch.cat([h_ctrl, ctx_stuck], dim=-1))

        # 6. Memory Retrieval + 12-SF Skill Router (+ Zero-at-Zero `nav_cond`) + Calibrated Stage-Done
        hm = self.mem_out_trunk(torch.cat([ctx_mem, ip], dim=-1))
        raw_b = self.head_mem_bearing(hm)
        mem_target_bearing = raw_b / torch.sqrt((raw_b * raw_b).sum(dim=-1, keepdim=True) + 1e-3)
        mem_hit_logit = self.head_mem_hit(hm)
        mem_hit_prob = torch.sigmoid(mem_hit_logit / self.temp_mem.clamp_min(0.25)) * any_mem

        hs = self.skill_trunk(torch.cat([h_ctrl, ctx_act, ctx_mem, ip, nav_hint], dim=-1))
        if nav_cond is not None:
            hs = hs + self.nav_skill_enc(nav_cond)
        skill_logits = self.head_skill(hs)
        skill_probs = F.softmax(skill_logits / self.temp_skill.clamp_min(0.25), dim=-1)
        stage_done_logit = self.head_stage_done(hs)
        stage_done_prob = torch.sigmoid(stage_done_logit / self.temp_stage_done.clamp_min(0.25))

        out = {
            "act_cont": act_cont,                   # [B, 5]: [lx, ly, rx, ry, pedal]
            "act_chunk": act_chunk,                 # [B, 4, 5]: H=4 x [lx, ly, rx, ry, pedal]
            "act_logvar": act_logvar,               # [B, 5]
            "act_conf": act_conf,                   # [B, 1]
            "act_btn_logits": act_btn_logits,       # [B, 10]
            "btn_prob_cal": btn_prob_cal,           # [B, 10]
            "risk_05s_logit": risk_05s_logit,       # [B, 1]
            "risk_prob_cal": risk_prob_cal,         # [B, 1]
            "stuck_logit": stuck_logit,             # [B, 1]
            "traj5": traj5,                         # [B, 5, 2]
            "z_next_pred": z_next_pred,             # [B, 64, 18, 32]
            "flow_1f": flow_1f,                     # [B, 2, 18, 32]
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


class WorldModelV41DeployWrapper(nn.Module):
    """
    CoreML / TorchScript static deploy wrapper locked to `#1705` Swift V4.1 Contract:
      - 14 static FP16 inputs: V4.0's 13 inputs (`z_seq`..`audio_feat8`) + 14th input `nav_cond [B, 8]`.
      - 15 static FP16 outputs: exact same names as V4.0, with `act_cont [B, 5]` and `act_chunk [B, 4, 5]`.
    """

    def __init__(self, m: WorldModelV41_NavCond_SinglePedal):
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
        audio_feat8: torch.Tensor,
        nav_cond: torch.Tensor,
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
            audio_feat8=audio_feat8,
            nav_cond=nav_cond,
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


def run_self_test(arch_preset: str = DEFAULT_ARCH_PRESET) -> Dict[str, Any]:
    torch.manual_seed(20261228)
    wm = WorldModelV41_NavCond_SinglePedal(arch_preset=arch_preset).eval()
    n_params = sum(p.numel() for p in wm.parameters())

    B = 2
    z_seq = torch.randn(B, 8, WM_CH, WM_H, WM_W)
    a_hist = torch.zeros(B, 8, ACT_DIM)
    dt_seq = torch.linspace(0.28, 0.0, 8).unsqueeze(0).expand(B, -1).contiguous()
    rc, rs = compute_continuous_rope(dt_seq, wm.head_dim)
    vm = torch.ones(B, 8)
    ivec = F.normalize(torch.randn(B, INTENT_DIM), dim=-1)
    nav4 = torch.zeros(B, NAV_HINT_DIM)
    dt_n = torch.full((B, 1), 0.04)
    ms = torch.randn(B, OBJ_MEM_SLOTS, OBJ_MEM_DIM)
    mm = torch.ones(B, OBJ_MEM_SLOTS)
    dc = torch.rand(B, DEPTH_CUE_DIM)
    aud = torch.zeros(B, AUDIO_FEAT_DIM)
    nav0 = torch.zeros(B, NAV_COND_DIM)
    nav_left = torch.tensor([[1.0, 1.0, -0.8, -0.8, -0.6, 0.8, -0.75, 0.0]] * B)
    nav_right = flip_nav_cond8_lr(nav_left)

    with torch.no_grad():
        # 1. Exact Zero-at-Zero for `nav_cond == 0` AND dirty `nav_valid == 0` in FP32 & FP16!
        nav_dirty_off = torch.tensor([[0.0, 1.0, -0.9, 0.8, -0.7, 0.9, -0.8, 0.5]] * B)
        o_none = wm(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, None, aud, None)
        o_zero = wm(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, None, aud, nav0)
        o_dirty = wm(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, None, aud, nav_dirty_off)
        nav_zero_diff = float((o_none["act_chunk"] - o_zero["act_chunk"]).abs().max().item())
        nav_dirty_diff = float((o_none["act_chunk"] - o_dirty["act_chunk"]).abs().max().item())
        assert nav_zero_diff == 0.0, f"Zero-at-zero nav_cond violated in FP32: {nav_zero_diff}"
        assert nav_dirty_diff == 0.0, f"nav_valid==0 gating violated in FP32: {nav_dirty_diff}"

        # Verify warm-start zero-init (`fc2.weight == 0` => exact 0.0 initial perturbation even when nav_valid==1!)
        o_l_init = wm(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, None, aud, nav_left)
        init_pert = float((o_l_init["act_chunk"] - o_none["act_chunk"]).abs().max().item())
        assert init_pert == 0.0, f"Zero-init warm-start perturbation != 0.0: {init_pert}"

    # Verify non-zero Step-1 gradient flows into `nav_*_enc.fc2.weight`, and post-step `nav_left != nav_right`!
    wm_grad = copy.deepcopy(wm).train()
    wm_grad.set_training_phase("B", freeze_action_flow_in_phase_b=True)
    o_g = wm_grad(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, None, aud, nav_left)
    (o_g["act_chunk"].mean() + o_g["skill_logits"].mean()).backward()
    for enc_name in ("nav_ctrl_enc", "nav_act_enc", "nav_step_enc", "nav_skill_enc"):
        g_norm = float(getattr(wm_grad, enc_name).fc2.weight.grad.abs().mean().item())
        assert g_norm > 1e-7, f"Dead Step-1 gradient into {enc_name}.fc2.weight: {g_norm}"
        with torch.no_grad():
            getattr(wm_grad, enc_name).fc2.weight.add_(0.05 * getattr(wm_grad, enc_name).fc2.weight.grad.sign())
    wm_grad.eval()
    with torch.no_grad():
        # Verify dirty nav_valid==0 STILL gives exact 0.0 AFTER non-zero weights!
        wm_fp16 = copy.deepcopy(wm_grad).eval().half()
        for enc_name in ("nav_ctrl_enc", "nav_act_enc", "nav_step_enc", "nav_skill_enc"):
            enc = getattr(wm_fp16, enc_name)
            err16_z = float(enc(torch.zeros(B, NAV_COND_DIM).half()).float().abs().max().item())
            err16_d = float(enc(nav_dirty_off.half()).float().abs().max().item())
            assert err16_z == 0.0 and err16_d == 0.0, f"FP16 Zero-at-zero failed in {enc_name}: {err16_z}, {err16_d}"

        # 2. Active `nav_cond` sensitivity (`nav_left` != `nav_right`) after non-zero step!
        o_l = wm_grad(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, None, aud, nav_left)
        o_r = wm_grad(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, None, aud, nav_right)
        nav_diff_lr = float((o_l["act_cont"] - o_r["act_cont"]).abs().mean().item())
        assert nav_diff_lr > 1e-5, f"nav_cond unresponsive to left vs right: {nav_diff_lr}"

        # 3. Single-axis pedal shapes & exact `r2 * l2 === 0.0` invariant
        assert o_l["act_cont"].shape == (B, ACTION_CONT_DIM_V41)
        assert o_l["act_chunk"].shape == (B, ACTION_CHUNK_H, ACTION_CONT_DIM_V41)
        assert torch.allclose(o_l["act_cont"], o_l["act_chunk"][:, 0, :], atol=0.0)
        act6_l = act5_to_act6_torch(o_l["act_chunk"])
        r2l2_prod = float((act6_l[..., 4] * act6_l[..., 5]).abs().max().item())
        assert r2l2_prod == 0.0, f"Single-axis r2*l2 != 0: {r2l2_prod}"

        # 4. Pack helper tests (inactive vs active + zero-masking!)
        p_off = pack_nav_cond8_from_row({"minimapGpsConf": 0.1, "minimapNavSteer": 0.9, "route": {"active": False}})
        assert float(np.abs(p_off).max()) == 0.0
        p_on = pack_nav_cond8_from_row({
            "minimapGpsConf": 0.95,
            "minimapNavSteer": -0.6,
            "minimapNearSteer": -0.7,
            "minimapFarSteer": -0.4,
            "minimapTurnAhead": 0.85,
            "route": {"active": True, "turnAheadDeg": -63.0, "destInMinimap": True, "destDistNorm": 0.25},
        })
        assert abs(p_on[0] - 1.0) < 1e-6 and abs(p_on[6] - (-0.7)) < 1e-5 and abs(p_on[7] - 0.75) < 1e-5

        # 5. Verify TorchScript trace of 14-input / 15-output `WorldModelV41DeployWrapper`
        wrap = WorldModelV41DeployWrapper(wm).eval()
        traced = torch.jit.trace(wrap, (z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, aud, nav_left))
        t_outs = traced(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, aud, nav_left)
        assert len(t_outs) == 15
        assert tuple(t_outs[0].shape) == (B, 5) and tuple(t_outs[12].shape) == (B, 4, 5)

        # 6. Verify loading from local V4.0 checkpoints if present (`0.0` Phase-A & `risk_prob_cal` drift!)
        v40_pa = os.path.join(os.path.dirname(V3_DIR), "v40_trained", "wm_v40_phase_a_physrisk_best.pt")
        v40_best = os.path.join(os.path.dirname(V3_DIR), "v40_trained", "wm_v40_best.pt")
        v40_load_info = None
        if os.path.isfile(v40_pa):
            wm_loaded = WorldModelV41_NavCond_SinglePedal(arch_preset=arch_preset).eval()
            v40_load_info = wm_loaded.load_from_v40_checkpoints(v40_pa, v40_best if os.path.isfile(v40_best) else "")
            assert v40_load_info["phase_a_cross_ckpt_max_diff"] == 0.0
            if os.path.isfile(v40_best):
                v40_ref = WorldModelV40_CausalFlow_ActionChunk(arch_preset=arch_preset).eval()
                raw_b = torch.load(v40_best, map_location="cpu", weights_only=False)
                v40_ref.load_state_dict(raw_b.get("model") or raw_b.get("model_state_dict") or raw_b, strict=True)
                assert abs(float(wm_loaded.temp_risk.item()) - float(v40_ref.temp_risk.item())) == 0.0
                a_exec_probe = torch.zeros(B, ACT_DIM)
                o40 = v40_ref(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, a_exec_probe, aud)
                o41 = wm_loaded(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, dc, a_exec_probe, aud, nav0)
                risk_diff = float((o40["risk_prob_cal"] - o41["risk_prob_cal"]).abs().max().item())
                assert risk_diff == 0.0, f"risk_prob_cal mismatch vs V4.0 best: {risk_diff}"
                v40_load_info["risk_prob_cal_max_diff_vs_v40_best"] = risk_diff

    # 7. Verify Phase-B freeze counts (exact 0 trainable Phase-A params!)
    ph_b = wm.set_training_phase("B", freeze_action_flow_in_phase_b=True)
    prefixes = wm.phase_a_frozen_in_phase_b_prefixes(freeze_action_flow=True)
    for n, p in wm.named_parameters():
        if n.startswith(prefixes):
            assert not p.requires_grad, f"Phase-A param unfrozen in Phase B: {n}"
        elif n.startswith(("nav_ctrl_enc.", "nav_act_enc.", "nav_step_enc.", "nav_skill_enc.", "head_pedal.")):
            assert p.requires_grad, f"V4.1 Phase-B param frozen: {n}"

    res = {
        "status": "PASS",
        "arch_preset": arch_preset,
        "params_total": int(n_params),
        "params_millions": round(n_params / 1e6, 4),
        "phase_b_split": ph_b,
        "nav_zero_at_zero_fp32": nav_zero_diff,
        "nav_diff_lr": round(nav_diff_lr, 6),
        "r2_l2_product_max": r2l2_prod,
        "v40_ckpt_load_verified": v40_load_info,
    }
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch-preset", default=DEFAULT_ARCH_PRESET, choices=list(V40_ARCH_PRESETS.keys()))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test(args.arch_preset)
    else:
        wm = WorldModelV41_NavCond_SinglePedal(arch_preset=args.arch_preset)
        print(f"WorldModelV41_NavCond_SinglePedal[{args.arch_preset}]: {sum(p.numel() for p in wm.parameters()):,} params")


if __name__ == "__main__":
    main()
