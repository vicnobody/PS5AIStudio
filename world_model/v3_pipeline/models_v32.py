#!/usr/bin/env python3
"""
GTA 6 V3.2 World Model Architecture (`models_v32.py`):
Strictly isolated from `models_v3.py` so V3.0 / V3.1 checkpoints & CoreML exports remain 100% intact.

V3.2 Upgrades over V3.1 (`WorldModelV3_EgoMemory_RoPE`):
  1. Continuous-Time Latent Velocity (`z_vel`):
       `z_vel = ((z_now - z_prev) * (0.04 / dt_last.clamp(0.015, 0.25))).clamp(-6.0, 6.0) * valid_mask[:, -2]`
     Normalizes visual motion by wall-clock `dt` (25Hz nominal scale, FP16/ANE-safe), eliminating FPS/drop-frame
     speed ambiguity before spatial cross-attention (`spatial_kv`).
  2. Depth-to-Risk Direct Wiring (`depth_cue [B, 6]`):
       `[uL, uC, uR, duL/dt, duC/dt, duR/dt]`
     Upper-hood `[30%..55%]` 85th-percentile inverse depth across 3 horizontal bands (Left/Center/Right)
     extracted from **student `VisionV3.depth`** (zero teacher-student domain gap at CoreML runtime!)
     plus causal normalized closing rates `du/dt` in `[-1, 1]`.
     Encoded via `Linear(6, 32) + SiLU` and concatenated directly into `risk_trunk` with `LayerNorm(128)`
     and stronger `Dropout(0.40)` to eliminate V3.1 appearance memorization.
  3. Explicit Speedometer Head (`ego_speed [B, 2]`):
       `[ego_speed_norm in (0, 1), closing_rate_C in (-1, 1)]`
     Attached directly to `h_now` (~8K params, +0.00 ms ANE) so `h_now` explicitly disentangles ego forward
     speed (braking distance ~ v^2, speed-scaled steering gain) and exposes `obs.egoSpeed` to Swift/JS FSM.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W, WM_CH, WM_H, WM_W,
    ACT_DIM, INTENT_DIM, NUM_BUTTONS, NUM_DET_CLASSES,
    OBJ_MEM_SLOTS, OBJ_MEM_DIM, NAV_HINT_DIM, MATRYOSHKA_DESC_CH,
    UnitDiskStickHeadFP16,
    CausalRoPETemporalBlock,
    FiLMDWSepResBlock2D,
    VisionV3_ConvNeXtFemto,
    compute_continuous_rope,
)

DEPTH_CUE_DIM = 6  # [uL, uC, uR, duL/dt, duC/dt, duR/dt]
# Upper-hood ROI on 144x256 depth map (strictly identical across Python training & Swift CPU runtime!)
DEPTH_ROI_Y0 = int(round(0.30 * SEM_H))  # 43
DEPTH_ROI_Y1 = int(round(0.55 * SEM_H))  # 79
DEPTH_BANDS_X = (
    (int(round(0.15 * SEM_W)), int(round(0.38 * SEM_W))),  # Left:   [38..97]
    (int(round(0.38 * SEM_W)), int(round(0.62 * SEM_W))),  # Center: [97..159]
    (int(round(0.62 * SEM_W)), int(round(0.85 * SEM_W))),  # Right:  [159..218]
)
DEPTH_RATE_NORM = 3.0  # normalizes du/dt (inv-depth units/sec) into [-1, 1]


def compute_depth_cue_3band_np(dep_144: np.ndarray) -> np.ndarray:
    """
    Canonical CPU/NumPy extraction of upper-hood 3-band 85th-percentile inverse depth `[uL, uC, uR]`
    from a single `[144, 256]` (or `[1, 144, 256]`) student `VisionV3.depth` map.
    """
    d = np.asarray(dep_144, dtype=np.float32)
    if d.ndim == 3:
        d = d[0]
    roi = d[DEPTH_ROI_Y0:DEPTH_ROI_Y1, :]
    out = np.empty((3,), dtype=np.float32)
    for bi, (x0, x1) in enumerate(DEPTH_BANDS_X):
        out[bi] = float(np.clip(np.percentile(roi[:, x0:x1], 85.0), 0.0, 1.0))
    return out


@torch.no_grad()
def compute_depth_cue_3band_torch(dep_batch: torch.Tensor) -> torch.Tensor:
    """
    Vectorized GPU/PyTorch extraction of upper-hood 3-band 85th-percentile inverse depth `[B, 3]`
    from a batch `[B, 1, 144, 256]` (or `[B, 144, 256]`) of student `VisionV3.depth`.
    Matches `compute_depth_cue_3band_np` to <1e-4.
    """
    d = dep_batch.float()
    if d.ndim == 4:
        d = d[:, 0]
    roi = d[:, DEPTH_ROI_Y0:DEPTH_ROI_Y1, :]
    cols = []
    for x0, x1 in DEPTH_BANDS_X:
        patch = roi[:, :, x0:x1].reshape(d.shape[0], -1)
        cols.append(torch.quantile(patch, 0.85, dim=-1).clamp(0.0, 1.0))
    return torch.stack(cols, dim=-1)


def assemble_depth_cue_6d(u_now: np.ndarray, u_prev: np.ndarray, dt_last: float, has_prev: bool = True) -> np.ndarray:
    """
    Canonical 6D `depth_cue` assembly matching Swift runtime:
      `[uL, uC, uR, duL/dt_norm, duC/dt_norm, duR/dt_norm]`
    where `du/dt_norm = clip((u_now - u_prev) / clamp(dt_last, 0.015, 0.35), -3, 3) / 3`.
    """
    un = np.clip(np.asarray(u_now, dtype=np.float32), 0.0, 1.0)
    if has_prev:
        up = np.clip(np.asarray(u_prev, dtype=np.float32), 0.0, 1.0)
        dt = float(np.clip(dt_last, 0.015, 0.35))
        du = np.clip((un - up) / dt, -DEPTH_RATE_NORM, DEPTH_RATE_NORM) / DEPTH_RATE_NORM
    else:
        du = np.zeros((3,), dtype=np.float32)
    return np.concatenate([un, du], axis=0).astype(np.float32)


class WorldModelV32_EgoMemory_RoPE(nn.Module):
    """
    V3.2 World Model (~2.76M deploy params, Pure-ANE FP16 <= 1.85 ms):
    Upgrades over V3.1 (`WorldModelV3_EgoMemory_RoPE`):
      - `z_vel`: dt-normalized continuous-time latent velocity feeding `spatial_kv`.
      - `depth_cue [B, 6]`: direct upper-hood depth + closing-rate pathway into regularized `risk_trunk`.
      - `ego_speed [B, 2]`: explicit `[ego_speed_norm, closing_rate_C]` head on `h_now`.
    """
    def __init__(
        self,
        d_model: int = 256,
        d_mem: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.30,
        risk_dropout: float = 0.40,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.register_buffer("dt_freqs", torch.tensor([1.0, 3.0, 8.0, 20.0]) * math.pi, persistent=True)
        causal = torch.triu(torch.full((8, 8), -1e4), diagonal=1)
        self.register_buffer("causal_bias", causal.view(1, 1, 8, 8), persistent=True)
        self.register_buffer("temp_risk", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_btn", torch.tensor([1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("temp_mem", torch.tensor([1.0], dtype=torch.float32), persistent=True)

        # Per-frame visual tokenizer
        self.z_vis = nn.Sequential(
            nn.Conv2d(WM_CH, 64, 3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 48, 1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
        )
        self.vis_proj = nn.Linear(48 * 12, d_model)
        self.act_proj = nn.Linear(ACT_DIM, 64)
        self.dt_proj = nn.Linear(8, 32)
        self.tok_fuse = nn.Sequential(
            nn.Linear(d_model + 64 + 32, d_model), nn.LayerNorm(d_model), nn.SiLU(inplace=True), nn.Dropout(dropout),
        )

        # Intent + 4D Nav/CamPose FiLM conditioning
        self.intent_proj = nn.Sequential(nn.Linear(INTENT_DIM, 128), nn.SiLU(inplace=True))
        self.cond_net = nn.Sequential(nn.Linear(128 + NAV_HINT_DIM, 128), nn.SiLU(inplace=True), nn.Linear(128, d_model * 2))

        # 3x Continuous-Time RoPE Causal Temporal Transformer
        self.temporal = nn.ModuleList([CausalRoPETemporalBlock(d_model, n_heads, dropout) for _ in range(n_layers)])

        # 576-cell Spatial + Continuous-Time Velocity (`z_vel`) Cross-Attention
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, WM_H), torch.linspace(-1, 1, WM_W), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=True)
        self.spatial_kv = nn.Sequential(
            nn.Conv2d(WM_CH * 2 + 2, 128, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.Conv2d(128, d_model, 1, bias=False), nn.BatchNorm2d(d_model), nn.SiLU(inplace=True),
        )
        self.q_act = nn.Linear(d_model, d_model)
        self.q_risk = nn.Linear(d_model, d_model)

        # 32-Slot Ego-Centric Object Memory Cross-Attention
        self.mem_kv = nn.Sequential(
            nn.Linear(OBJ_MEM_DIM, d_mem), nn.LayerNorm(d_mem), nn.SiLU(inplace=True),
            nn.Linear(d_mem, d_mem * 2),
        )
        self.q_mem = nn.Linear(d_model + 128, d_mem)

        # Control Trunk
        head_drop = max(dropout, 0.30)
        self.act_trunk = nn.Sequential(
            nn.Linear(d_model * 2 + d_mem + NAV_HINT_DIM, 224), nn.SiLU(inplace=True), nn.Dropout(head_drop),
        )
        self.head_sticks = UnitDiskStickHeadFP16(224)
        self.head_triggers = nn.Linear(224, 2)
        self.head_buttons = nn.Linear(224, NUM_BUTTONS)
        self.head_act_logvar = nn.Linear(224, 6)
        nn.init.constant_(self.head_act_logvar.bias, -2.0)

        # V3.2-MH Depth-to-Risk Direct Residual Skip + 64D Visual Bottleneck (2:1 vs 16:1!)
        # Prevents high-dim 512D visual features from drowning out physical depth_cue [6]
        self.depth_cue_enc = nn.Sequential(
            nn.Linear(DEPTH_CUE_DIM, 32),
            nn.SiLU(inplace=True),
        )
        r_drop = max(risk_dropout, 0.40)
        vis_r_drop = max(risk_dropout, 0.45)
        self.vis_risk_bottleneck = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(vis_r_drop),
        )
        self.risk_trunk = nn.Sequential(
            nn.Linear(64 + 32, 96),
            nn.LayerNorm(96),
            nn.SiLU(inplace=True),
            nn.Dropout(r_drop),
        )
        self.head_risk = nn.Linear(96, 1)
        self.head_risk_depth_skip = nn.Linear(32, 1)
        self.head_stuck = nn.Linear(96, 1)

        # V3.2 Explicit Ego Speedometer Head on `h_now` (forces `h_now` to disentangle ego speed & closing rate!)
        self.ego_speed_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 2),
        )

        # Trajectory + Memory Bearing + Stage Done Heads
        self.head_traj = nn.Sequential(nn.Linear(d_model * 2, 128), nn.SiLU(inplace=True), nn.Linear(128, 10))
        self.mem_out_trunk = nn.Sequential(nn.Linear(d_mem + 128, 96), nn.SiLU(inplace=True))
        self.head_mem_bearing = nn.Linear(96, 2)
        self.head_mem_hit = nn.Linear(96, 1)
        self.head_stage_done = nn.Sequential(nn.Linear(d_model + d_mem + 128, 96), nn.SiLU(inplace=True), nn.Linear(96, 1))

        # 3x FiLM Residual Dynamics CNN (`z_next_pred`)
        self.dyn_cond = nn.Sequential(
            nn.Linear(d_model + ACT_DIM + 1 + NAV_HINT_DIM, 160), nn.SiLU(inplace=True),
            nn.Linear(160, WM_CH * 6),
        )
        self.dyn_blocks = nn.ModuleList([FiLMDWSepResBlock2D(WM_CH) for _ in range(3)])
        self.dyn_out = nn.Conv2d(WM_CH, WM_CH, 1, bias=True)

    def predict_future_z(
        self,
        h_now: torch.Tensor,
        z_now: torch.Tensor,
        nav_hint: torch.Tensor,
        a_exec: torch.Tensor,
        dt_next: torch.Tensor,
    ) -> torch.Tensor:
        """
        Continuous-time FiLM Residual Dynamics head predicting `z(t + dt_next)` in `(-4, 4)`.
        Called once for `+1f` inside `forward()` (deploy CoreML path) and reused training-only
        for `+5f` (~0.20s) and `+10f` (~0.40s) multi-horizon supervision at 0.00 ms ANE cost!
        """
        B = z_now.shape[0]
        films = self.dyn_cond(torch.cat([h_now, a_exec, dt_next, nav_hint], dim=-1))
        g0, b0, g1, b1, g2, b2 = films.chunk(6, dim=-1)
        dz = z_now
        dz = self.dyn_blocks[0](dz, g0.view(B, WM_CH, 1, 1), b0.view(B, WM_CH, 1, 1))
        dz = self.dyn_blocks[1](dz, g1.view(B, WM_CH, 1, 1), b1.view(B, WM_CH, 1, 1))
        dz = self.dyn_blocks[2](dz, g2.view(B, WM_CH, 1, 1), b2.view(B, WM_CH, 1, 1))
        return 4.0 * torch.tanh((z_now + self.dyn_out(dz)) * 0.25)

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
        depth_cue: torch.Tensor = None,
        a_exec: torch.Tensor = None,
        return_h_now: bool = False,
    ):
        B, T, C, H, W = z_seq.shape
        if depth_cue is None:
            depth_cue = torch.zeros((B, DEPTH_CUE_DIM), device=z_seq.device, dtype=z_seq.dtype)

        vf = self.z_vis(z_seq.reshape(-1, WM_CH, WM_H, WM_W))
        vp = F.interpolate(vf, size=(3, 4), mode="bilinear", align_corners=False).reshape(B, T, -1)
        vt = self.vis_proj(vp)

        at = self.act_proj(a_hist)
        ang = dt_seq.unsqueeze(-1) * self.dt_freqs.view(1, 1, 4)
        dt_emb = self.dt_proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))
        tok = self.tok_fuse(torch.cat([vt, at, dt_emb], dim=-1))

        ip = self.intent_proj(intent_vec)  # [B, 128]
        gamma_beta = self.cond_net(torch.cat([ip, nav_hint], dim=-1))
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        tok = tok * (1.0 + 0.3 * torch.tanh(gamma.unsqueeze(1))) + 0.3 * beta.unsqueeze(1)

        key_bias = (1.0 - valid_mask).view(B, 1, 1, T) * (-1e4)
        attn_bias = self.causal_bias[:, :, :T, :T] + key_bias
        h_seq = tok
        for blk in self.temporal:
            h_seq = blk(h_seq, attn_bias, rope_cos, rope_sin)
        h_now = h_seq[:, -1, :]

        # V3.2 Continuous-Time Latent Velocity (`z_vel`): dt-normalized to 25Hz nominal scale (FP16/ANE-safe)
        z_now = z_seq[:, -1]
        z_prev = z_seq[:, -2]
        dt_last = dt_seq[:, -2].clamp(0.015, 0.25).view(B, 1, 1, 1)
        z_vel = ((z_now - z_prev) * (0.04 / dt_last)) * valid_mask[:, -2].view(B, 1, 1, 1)
        z_vel = z_vel.clamp(-6.0, 6.0)

        coords = self.coord_grid.expand(B, -1, -1, -1)
        kv_map = self.spatial_kv(torch.cat([z_now, z_vel, coords], dim=1)).flatten(2).transpose(1, 2)

        scale = self.d_model ** -0.5
        qa = self.q_act(h_now).unsqueeze(1)
        ctx_act = torch.matmul(F.softmax(torch.matmul(qa, kv_map.transpose(-2, -1)) * scale, dim=-1), kv_map).squeeze(1)

        qr = self.q_risk(h_now).unsqueeze(1)
        ctx_risk = torch.matmul(F.softmax(torch.matmul(qr, kv_map.transpose(-2, -1)) * scale, dim=-1), kv_map).squeeze(1)

        # 32-Slot Ego-Centric Object Memory Cross-Attention
        mk, mv = self.mem_kv(obj_mem_slots).chunk(2, dim=-1)
        qm = self.q_mem(torch.cat([h_now, ip], dim=-1)).unsqueeze(1)
        mem_bias = (1.0 - obj_mem_mask).unsqueeze(1) * (-1e4)
        mem_logits = torch.matmul(qm, mk.transpose(-2, -1)) * (self.d_mem ** -0.5) + mem_bias
        any_mem = obj_mem_mask.amax(dim=-1, keepdim=True)
        ctx_mem = torch.matmul(F.softmax(mem_logits, dim=-1), mv).squeeze(1) * any_mem

        # Control outputs
        ha = self.act_trunk(torch.cat([h_now, ctx_act, ctx_mem, nav_hint], dim=-1))
        act_cont = torch.cat([self.head_sticks(ha), torch.sigmoid(self.head_triggers(ha))], dim=-1)
        act_btn_logits = self.head_buttons(ha)
        act_logvar = self.head_act_logvar(ha).clamp(-4.5, 1.5)
        act_conf = torch.exp(-0.5 * torch.exp(act_logvar).mean(dim=-1, keepdim=True))

        # V3.2-MH Depth-to-Risk Residual Skip + 64D Visual Bottleneck (2:1 ratio)
        d_emb = self.depth_cue_enc(depth_cue)  # [B, 32]
        vis_r64 = self.vis_risk_bottleneck(torch.cat([h_now, ctx_risk], dim=-1))  # [B, 64]
        hr = self.risk_trunk(torch.cat([vis_r64, d_emb], dim=-1))  # [B, 96]
        risk_05s_logit = self.head_risk(hr) + self.head_risk_depth_skip(d_emb)
        stuck_logit = self.head_stuck(hr)
        risk_prob_cal = torch.sigmoid(risk_05s_logit / self.temp_risk.clamp_min(0.25))
        btn_prob_cal = torch.sigmoid(act_btn_logits / self.temp_btn.clamp_min(0.25))
        traj5 = torch.tanh(self.head_traj(torch.cat([h_now, ctx_act], dim=-1))).view(B, 5, 2)

        # V3.2 Explicit Ego Speedometer Head on `h_now` -> [ego_speed_norm in (0,1), closing_rate_C in (-1,1)]
        sp_raw = self.ego_speed_head(h_now)
        ego_speed = torch.cat([
            torch.sigmoid(sp_raw[:, 0:1]),
            torch.tanh(sp_raw[:, 1:2]),
        ], dim=-1)

        # Memory retrieval & Stage-Done outputs
        hm = self.mem_out_trunk(torch.cat([ctx_mem, ip], dim=-1))
        raw_b = self.head_mem_bearing(hm)
        mem_target_bearing = raw_b / torch.sqrt((raw_b * raw_b).sum(dim=-1, keepdim=True) + 1e-3)
        mem_hit_logit = self.head_mem_hit(hm)
        mem_hit_prob = torch.sigmoid(mem_hit_logit / self.temp_mem.clamp_min(0.25)) * any_mem
        stage_done_logit = self.head_stage_done(torch.cat([h_now, ctx_mem, ip], dim=-1))
        stage_done_prob = torch.sigmoid(stage_done_logit)

        # 3x FiLM Residual Dynamics CNN -> z_next_pred (+1f) in (-4, 4)
        a_use = a_exec if a_exec is not None else torch.cat([act_cont, btn_prob_cal], dim=-1)
        z_next_pred = self.predict_future_z(h_now, z_now, nav_hint, a_use, dt_next)

        out = {
            "act_cont": act_cont,
            "act_logvar": act_logvar,
            "act_conf": act_conf,
            "act_btn_logits": act_btn_logits,
            "btn_prob_cal": btn_prob_cal,
            "risk_05s_logit": risk_05s_logit,
            "risk_prob_cal": risk_prob_cal,
            "stuck_logit": stuck_logit,
            "traj5": traj5,
            "z_next_pred": z_next_pred,
            "mem_target_bearing": mem_target_bearing,
            "mem_hit_logit": mem_hit_logit,
            "mem_hit_prob": mem_hit_prob,
            "stage_done_logit": stage_done_logit,
            "stage_done_prob": stage_done_prob,
            "ego_speed": ego_speed,
        }
        if return_h_now:
            out["h_now"] = h_now
        return out


if __name__ == "__main__":
    wm = WorldModelV32_EgoMemory_RoPE()
    n_p = sum(p.numel() for p in wm.parameters())
    print(f"WorldModelV32_EgoMemory_RoPE params: {n_p/1e6:.4f}M ({n_p:,})")
    z_seq = torch.randn(2, 8, WM_CH, WM_H, WM_W)
    a_hist = torch.zeros(2, 8, ACT_DIM)
    dt_seq = torch.linspace(0.5, 0.0, 8).unsqueeze(0).expand(2, -1)
    rc, rs = compute_continuous_rope(dt_seq, 64)
    vm = torch.ones(2, 8)
    ivec = F.normalize(torch.randn(2, INTENT_DIM), dim=-1)
    nav4 = torch.zeros(2, NAV_HINT_DIM)
    dt_n = torch.full((2, 1), 0.066)
    mem_s = torch.randn(2, OBJ_MEM_SLOTS, OBJ_MEM_DIM)
    mem_m = torch.ones(2, OBJ_MEM_SLOTS)
    dcue = torch.rand(2, DEPTH_CUE_DIM)
    out = wm(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, mem_s, mem_m, depth_cue=dcue)
    assert out["ego_speed"].shape == (2, 2)
    assert (out["ego_speed"][:, 0] >= 0.0).all() and (out["ego_speed"][:, 0] <= 1.0).all()
    assert (out["ego_speed"][:, 1] >= -1.0).all() and (out["ego_speed"][:, 1] <= 1.0).all()
    (out["risk_05s_logit"].mean() + out["ego_speed"].mean() + out["z_next_pred"].mean()).backward()
    print("models_v32.py self-test PASS! outputs:", sorted(out.keys()))
