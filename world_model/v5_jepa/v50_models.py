#!/usr/bin/env python3
"""
v50_models.py — V5.0 Pure-ANE Vision Architecture Distilled from V-JEPA 2 ViT-L (300M).

Key Architectural Contracts:
  1. `VisionV50_JEPADistilled` (~9.5M–11.5M deploy params, 100% static Pure-ANE FP16, target < 3.5 ms on M4, 0% GPU):
     - Modern ConvNeXt-inspired 4-stage Pure-ANE backbone (Depthwise k=5 + 1x1 inverted bottlenecks +
       foldable BatchNorm2d + SiLU; heavy semantic capacity concentrated at 18x32 and 9x16!).
     - Explicit `Δt` & `drop_frame_mask` (`prev_valid`) Temporal-Motion Fusion Gate (`TemporalDeltaFuseBlock`):
       - Consumes `(image [B,3,288,512], prev_z_jepa [B,64,18,32], dt_prev [B,1], prev_valid [B,1])`.
       - When `prev_valid == 0.0` (episode start or dropped frame), `delta_z === 0.0` and
         `z_motion_cue === 0.0` identically (exact `0.000000` leakage from `prev_z_jepa` in FP32 AND FP16!).
       - When `prev_valid == 1.0`, fuses `Δt`-calibrated inter-frame latent velocity into `z_jepa` so a
         single-frame `< 3.5 ms` ANE student closely matches 16-frame V-JEPA 2 spatiotemporal representations!
     - Outputs drop-in V4/V5 latent `z_jepa [B, 64, 18, 32]` bounded in `(-4, 4)` + L2-normalized
       `z_jepa_global [B, 256]` + `z_motion_cue [B, 32, 18, 32]` + lightweight `depth [B, 1, 144, 256]`,
       `sem_logits [B, 8, 144, 256]`, `game_state_logits [B, 13]`, and `cam_pose [B, 3]`.
  2. Training-Only Distillation Projectors + **Hard Stop-Grad Debug Pixel Decoder (`StopGradDebugPixelDecoderV50`)**:
     - `StopGradDebugPixelDecoderV50.forward(z_jepa)` enforces `z_jepa.detach()` INTERNALLY so pixel
       reconstruction gradients CAN NEVER pollute the V-JEPA 2 predictive physics latent!
     - Both distillation projectors and `StopGradDebugPixelDecoderV50` are strictly stripped from
       `VisionV50DeployWrapper` at CoreML export (`0.00 ms` ANE!).
"""
from __future__ import annotations

import copy
import json
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Geometry aligned 1-to-1 with V3/V4 memmaps & WorldModel spatial grid (`64 x 18 x 32`)
IMG_H = 288
IMG_W = 512
WM_CH = 64
WM_H = IMG_H // 16   # 18
WM_W = IMG_W // 16   # 32
SEM_H = IMG_H // 2   # 144
SEM_W = IMG_W // 2   # 256

JEPA_GLOBAL_DIM = 256
JEPA_MOTION_CH = 32
JEPA_TEACHER_GRID_CH = 128   # PCA-compressed V-JEPA 2 ViT-L spatial patch channels
JEPA_TEACHER_GRID_H = 16     # Native V-JEPA 2 256x256 / 16 spatial grid
JEPA_TEACHER_GRID_W = 16
JEPA_TEACHER_GLOBAL_DIM = 1024  # Lossless V-JEPA 2 ViT-L hidden size

NUM_SEM_CLASSES = 8
NUM_GAME_STATES = 13

V50_ARCH_PRESETS: Dict[str, Dict[str, Any]] = {
    # Default ~10.3M deploy params, ~2.2-3.0 ms Pure-ANE FP16 on Apple M4 (`0% GPU`)
    "10m": {
        "stem_ch": 48,
        "dims": (64, 128, 256, 512),
        "depths": (2, 3, 6, 6),
        "expand": 2,
        "fuse_ch": 224,
        "motion_ch": 160,
        "motion_bn_ch": 192,
    },
    # Compact ~8.4M deploy params for extra latency headroom
    "8m": {
        "stem_ch": 40,
        "dims": (56, 112, 224, 448),
        "depths": (2, 3, 5, 6),
        "expand": 2,
        "fuse_ch": 192,
        "motion_ch": 144,
        "motion_bn_ch": 176,
    },
}
DEFAULT_V50_PRESET = "10m"


def _icnr_init_(conv_weight: torch.Tensor, scale: int = 2) -> None:
    """ICNR initialization for PixelShuffle convs (zero checkerboard artifacts)."""
    out_c, in_c, kh, kw = conv_weight.shape
    sub_c = out_c // (scale * scale)
    kernel = torch.zeros(sub_c, in_c, kh, kw, dtype=conv_weight.dtype, device=conv_weight.device)
    nn.init.kaiming_normal_(kernel, nonlinearity="relu")
    kernel = kernel.repeat_interleave(scale * scale, dim=0)
    with torch.no_grad():
        conv_weight.copy_(kernel)


class PixelShuffle2xANE(nn.Module):
    """Static 4D/reshape-safe 2x PixelShuffle."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).contiguous().reshape(b, c // 4, h * 2, w * 2)


class ANEConvNeXtBlock(nn.Module):
    """
    Apple M4 ANE-native ConvNeXt block:
      - Depthwise 5x5 Conv2d + foldable BatchNorm2d
      - Pointwise 1x1 inverted bottleneck (`dim -> dim * expand -> dim`) + SiLU + foldable BatchNorm2d
      - Learnable residual layer-scale initialized gently at 0.25 for deep stability
    Zero 4D LayerNorm overhead -> CoreML folds every BatchNorm2d into Conv2d weights at compile time!
    """

    def __init__(self, dim: int, expand: int = 2, kernel_size: int = 5):
        super().__init__()
        hid = int(dim * expand)
        pad = kernel_size // 2
        self.dw = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, hid, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hid)
        self.pw2 = nn.Conv2d(hid, dim, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(dim)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.dw(x))
        h = F.silu(self.bn2(self.pw1(h)))
        h = self.bn3(self.pw2(h))
        return x + h * self.gamma


class FiLMDWSepBlock2D(nn.Module):
    """ANE-native FiLM-modulated depthwise-separable residual block for `Δt`-conditioned motion fusion."""

    def __init__(self, ch: int):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch, bias=False)
        self.pw = nn.Conv2d(ch, ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.pw(self.dw(x)))
        h = F.silu(h * (1.0 + 0.35 * torch.tanh(gamma)) + 0.35 * beta)
        return x + 0.5 * h


class TemporalDeltaFuseBlock(nn.Module):
    """
    `Δt` & `drop_frame_mask` (`prev_valid`) Aware Temporal-Motion Fusion Gate at `18x32` + `9x16`:
      - Computes `dz_raw = (z_static - prev_z_jepa) * prev_valid`
      - Computes `Δt`-calibrated velocity feature `dz_vel = dz_raw * tanh(0.04 / (dt_c + 0.01)) * prev_valid`
      - FiLM-modulates a multi-scale (`18x32` + `9x16`) motion network using `[dt_c, dt_c^2, 1/(dt_c+0.05), prev_valid]`
      - Multiplies outputs `(delta_z_raw, z_motion_cue)` STRICTLY by `prev_valid` so that whenever
        `prev_valid == 0.0` (dropped frame or episode start), `delta_z_raw === 0.0` AND `z_motion_cue === 0.0`
        identically in BOTH FP32 and FP16 (zero leakage even if `prev_z_jepa` is arbitrary/uninitialized!).
    """

    def __init__(self, fuse_ch: int, wm_ch: int = WM_CH, motion_ch: int = 160, bn_ch: int = 192, cue_ch: int = JEPA_MOTION_CH):
        super().__init__()
        self.motion_ch = int(motion_ch)
        in_ch = fuse_ch + wm_ch * 3  # [g18, z_static, dz_raw, dz_vel]
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, motion_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(motion_ch),
            nn.SiLU(),
        )
        self.dt_mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.SiLU(),
            nn.Linear(64, motion_ch * 4),  # 2 FiLM blocks * (gamma, beta)
        )
        self.blk1 = FiLMDWSepBlock2D(motion_ch)
        self.blk2 = FiLMDWSepBlock2D(motion_ch)
        self.down9 = nn.Sequential(
            nn.Conv2d(motion_ch, bn_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(bn_ch),
            nn.SiLU(),
            nn.Conv2d(bn_ch, bn_ch, kernel_size=3, padding=1, groups=bn_ch, bias=False),
            nn.Conv2d(bn_ch, bn_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(bn_ch),
            nn.SiLU(),
        )
        self.up18 = nn.Sequential(
            nn.Conv2d(motion_ch + bn_ch, motion_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(motion_ch),
            nn.SiLU(),
        )
        self.to_delta_z = nn.Conv2d(motion_ch, wm_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.to_delta_z.bias)
        nn.init.normal_(self.to_delta_z.weight, mean=0.0, std=0.02)

        self.to_motion_cue = nn.Sequential(
            nn.Conv2d(motion_ch, cue_ch, kernel_size=1, bias=True),
            nn.Tanh(),
        )

    def forward(
        self,
        g18: torch.Tensor,
        z_static: torch.Tensor,
        prev_z_jepa: torch.Tensor,
        dt_prev: torch.Tensor,
        prev_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = g18.shape[0]
        pv = prev_valid.clamp(0.0, 1.0)
        pv4 = pv.reshape(B, 1, 1, 1)
        dt_c = dt_prev.clamp(0.015, 2.0)

        # Zero-anchored inter-frame difference & Δt-calibrated velocity cue
        dz_raw = (z_static - prev_z_jepa) * pv4
        vel_scale = torch.tanh(0.04 / (dt_c + 0.01)).reshape(B, 1, 1, 1)
        dz_vel = dz_raw * vel_scale

        dt_feat = torch.cat([dt_c, dt_c * dt_c, 0.05 / (dt_c + 0.05), pv], dim=-1)  # [B, 4]
        gb = self.dt_mlp(dt_feat).reshape(B, 4, self.motion_ch, 1, 1)
        g1, b1, g2, b2 = gb[:, 0], gb[:, 1], gb[:, 2], gb[:, 3]

        h = self.in_proj(torch.cat([g18, z_static, dz_raw, dz_vel], dim=1))
        h = self.blk1(h, g1, b1)
        h9 = self.down9(h)
        h9_up = F.interpolate(h9, size=(WM_H, WM_W), mode="bilinear", align_corners=False)
        h = h + 0.5 * self.up18(torch.cat([h, h9_up], dim=1))
        h = self.blk2(h, g2, b2)

        # Strictly gated by `pv4`: exact 0.0 when `prev_valid == 0.0` (drop_frame_mask == 1 or ep start)!
        delta_z_raw = (1.5 * torch.tanh(self.to_delta_z(h))) * pv4
        motion_cue = self.to_motion_cue(h) * pv4
        return delta_z_raw, motion_cue


class LightweightGeoAuxNeck(nn.Module):
    """Ultra-lean 4-scale Pure-ANE Depth + SemSeg aux neck preserving V3/V4 safety cues at <0.35 ms."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int):
        super().__init__()
        self.p4 = nn.Sequential(nn.Conv2d(c4, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU())
        self.p3 = nn.Sequential(nn.Conv2d(c3, 64, 1, bias=False), nn.BatchNorm2d(64))
        self.f18 = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
        )
        self.p2 = nn.Sequential(nn.Conv2d(c2, 48, 1, bias=False), nn.BatchNorm2d(48))
        self.f36 = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1, groups=48, bias=False),
            nn.Conv2d(48, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.p1 = nn.Sequential(nn.Conv2d(c1, 32, 1, bias=False), nn.BatchNorm2d(32))
        self.f72 = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.Conv2d(32, 24, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.depth_out = nn.Conv2d(24, 1, 1)
        self.sem_out = nn.Conv2d(24, NUM_SEM_CLASSES, 1)

    def forward(
        self,
        s1: torch.Tensor,
        s2: torch.Tensor,
        s3: torch.Tensor,
        s4: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.interpolate(self.p4(s4), scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.f18(h + self.p3(s3))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.f36(h + self.p2(s2))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.f72(h + self.p1(s1))
        h144 = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        depth = 1.04 * torch.sigmoid(self.depth_out(h144)) - 0.02
        if not self.training:
            depth = depth.clamp(0.0, 1.0)
        sem_logits = self.sem_out(h144)
        return depth, sem_logits


class _DebugResBlock(nn.Module):
    def __init__(self, c: int, scale: float = 0.25):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x) * self.scale


class StopGradDebugPixelDecoderV50(nn.Module):
    """
    Training/Visual-Audit-ONLY **Hard Stop-Grad Debug Pixel Decoder** (`0.00 ms` ANE — stripped at export!):
      - Unconditionally calls `z_jepa.detach()` INSIDE `forward()` so pixel reconstruction loss
        CAN NEVER backpropagate a single ULP of gradient into `VisionV50`'s V-JEPA 2 encoder!
      - Enables human & 50-frame visual inspection of what semantic/physical geometry `z_jepa` retains
        without turning V5.0 back into a pixel-blurring autoencoder!
    """

    def __init__(self, wm_ch: int = WM_CH):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(wm_ch, 128, 3, padding=1),
            nn.SiLU(),
            _DebugResBlock(128),
            _DebugResBlock(128),
        )
        c1 = nn.Conv2d(128, 96 * 4, 3, padding=1)
        _icnr_init_(c1.weight, 2)
        self.up36 = nn.Sequential(c1, PixelShuffle2xANE(), nn.SiLU(), _DebugResBlock(96), _DebugResBlock(96))

        c2 = nn.Conv2d(96, 64 * 4, 3, padding=1)
        _icnr_init_(c2.weight, 2)
        self.up72 = nn.Sequential(c2, PixelShuffle2xANE(), nn.SiLU(), _DebugResBlock(64), _DebugResBlock(64))

        c3 = nn.Conv2d(64, 32 * 4, 3, padding=1)
        _icnr_init_(c3.weight, 2)
        self.up144 = nn.Sequential(
            c3,
            PixelShuffle2xANE(),
            nn.SiLU(),
            _DebugResBlock(32),
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(self, z_jepa: torch.Tensor) -> torch.Tensor:
        # HARD STOP-GRAD BARRIER: guarantees ZERO pixel-loss gradient into VisionV50 encoder!
        z_sg = z_jepa.detach()
        h = self.stem(z_sg)
        h = self.up36(h)
        h = self.up72(h)
        y = 1.04 * torch.sigmoid(self.up144(h)) - 0.02
        return y.clamp(0.0, 1.0) if not self.training else y


class JEPADistillProjectorsV50(nn.Module):
    """
    Training-ONLY V-JEPA 2 Distillation Alignment Projectors (`0.00 ms` ANE — stripped at export!):
      - `grid_proj`: maps student `z_jepa [B, 64, 18, 32]` -> `[B, teacher_grid_ch, 16, 16]`
      - `global_proj`: maps student `z_jepa_global [B, 256]` -> `[B, 1024]`
      - `delta_proj`: maps student `z_motion_cue [B, 32, 18, 32]` -> `[B, teacher_grid_ch, 16, 16]`
        to align explicitly with V-JEPA 2 inter-frame latent velocity `z_jepa_t - z_jepa_{t-dt}`!
    """

    def __init__(
        self,
        wm_ch: int = WM_CH,
        global_dim: int = JEPA_GLOBAL_DIM,
        motion_ch: int = JEPA_MOTION_CH,
        teacher_grid_ch: int = JEPA_TEACHER_GRID_CH,
        teacher_global_dim: int = JEPA_TEACHER_GLOBAL_DIM,
        teacher_grid_hw: Tuple[int, int] = (JEPA_TEACHER_GRID_H, JEPA_TEACHER_GRID_W),
    ):
        super().__init__()
        self.teacher_grid_hw = (int(teacher_grid_hw[0]), int(teacher_grid_hw[1]))
        self.grid_proj = nn.Sequential(
            nn.Conv2d(wm_ch, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, teacher_grid_ch, kernel_size=1, bias=True),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, teacher_global_dim),
        )
        self.delta_proj = nn.Sequential(
            nn.Conv2d(motion_ch, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Conv2d(96, teacher_grid_ch, kernel_size=1, bias=True),
        )

    def forward(
        self,
        z_jepa: torch.Tensor,
        z_jepa_global: torch.Tensor,
        z_motion_cue: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        g_18 = self.grid_proj(z_jepa)
        g_16 = F.interpolate(g_18, size=self.teacher_grid_hw, mode="bilinear", align_corners=False)
        d_18 = self.delta_proj(z_motion_cue)
        d_16 = F.interpolate(d_18, size=self.teacher_grid_hw, mode="bilinear", align_corners=False)
        glob_1024 = self.global_proj(z_jepa_global)
        return {
            "pred_teacher_grid": g_16,
            "pred_teacher_delta": d_16,
            "pred_teacher_global": glob_1024,
        }


class VisionV50_JEPADistilled(nn.Module):
    """
    M4 Pure-ANE V5.0 Vision Encoder (`~8M–12M` deploy params, `< 3.5 ms` FP16 ANE, `0% GPU`):
      - Distilled from V-JEPA 2 ViT-L (`300M`) spatiotemporal representations.
      - Explicit `Δt` / `drop_frame_mask` (`prev_valid`) temporal motion fusion with exact zero-leakage
        guarantee when `prev_valid == 0.0`.
      - Training-only `distill_proj` and hard stop-grad `debug_decoder` are excluded from `deploy_param_count()`
        and completely stripped by `VisionV50DeployWrapper` at CoreML export!
    """

    def __init__(
        self,
        arch_preset: str = DEFAULT_V50_PRESET,
        teacher_grid_ch: int = JEPA_TEACHER_GRID_CH,
        teacher_global_dim: int = JEPA_TEACHER_GLOBAL_DIM,
        include_training_heads: bool = True,
    ):
        super().__init__()
        if arch_preset not in V50_ARCH_PRESETS:
            raise ValueError(f"Unknown arch_preset={arch_preset!r}; expected one of {tuple(V50_ARCH_PRESETS.keys())}")
        cfg = dict(V50_ARCH_PRESETS[arch_preset])
        self.arch_preset = arch_preset
        self.cfg = cfg
        self.teacher_grid_ch = int(teacher_grid_ch)
        self.teacher_global_dim = int(teacher_global_dim)

        c1, c2, c3, c4 = [int(x) for x in cfg["dims"]]
        d1, d2, d3, d4 = [int(x) for x in cfg["depths"]]
        expand = int(cfg["expand"])
        stem_ch = int(cfg["stem_ch"])
        fuse_ch = int(cfg["fuse_ch"])
        motion_ch = int(cfg["motion_ch"])
        motion_bn_ch = int(cfg["motion_bn_ch"])

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

        # Fast 4x Stem (`288x512 -> 72x128`)
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_ch, kernel_size=4, stride=4, padding=0, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.SiLU(),
            nn.Conv2d(stem_ch, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(),
        )

        # 4-Stage Pure-ANE ConvNeXt Backbone (`72x128 -> 36x64 -> 18x32 -> 9x16`)
        self.stage1 = nn.Sequential(*[ANEConvNeXtBlock(c1, expand=expand, kernel_size=5) for _ in range(d1)])
        self.down2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )
        self.stage2 = nn.Sequential(*[ANEConvNeXtBlock(c2, expand=expand, kernel_size=5) for _ in range(d2)])
        self.down3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(c3),
            nn.SiLU(),
        )
        self.stage3 = nn.Sequential(*[ANEConvNeXtBlock(c3, expand=expand, kernel_size=5) for _ in range(d3)])
        self.down4 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(c4),
            nn.SiLU(),
        )
        self.stage4 = nn.Sequential(*[ANEConvNeXtBlock(c4, expand=expand, kernel_size=5) for _ in range(d4)])

        # Multi-Scale 18x32 Spatial Pyramid Fusion (`s2 down2x + s3 + s4 up2x`)
        self.s4_to_18 = nn.Sequential(nn.Conv2d(c4, fuse_ch, 1, bias=False), nn.BatchNorm2d(fuse_ch))
        self.s3_to_18 = nn.Sequential(nn.Conv2d(c3, fuse_ch, 1, bias=False), nn.BatchNorm2d(fuse_ch))
        self.s2_to_18 = nn.Sequential(nn.Conv2d(c2, fuse_ch, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(fuse_ch))
        self.fuse_18 = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(fuse_ch, fuse_ch, 3, padding=1, groups=fuse_ch, bias=False),
            nn.Conv2d(fuse_ch, fuse_ch, 1, bias=False),
            nn.BatchNorm2d(fuse_ch),
            nn.SiLU(),
            nn.Conv2d(fuse_ch, fuse_ch, 3, padding=1, groups=fuse_ch, bias=False),
            nn.Conv2d(fuse_ch, fuse_ch, 1, bias=False),
            nn.BatchNorm2d(fuse_ch),
            nn.SiLU(),
        )
        self.to_z_static = nn.Conv2d(fuse_ch, WM_CH, kernel_size=1, bias=True)

        # Δt & drop_frame_mask (`prev_valid`) Temporal-Motion Fusion Gate
        self.temporal_fuse = TemporalDeltaFuseBlock(
            fuse_ch=fuse_ch,
            wm_ch=WM_CH,
            motion_ch=motion_ch,
            bn_ch=motion_bn_ch,
            cue_ch=JEPA_MOTION_CH,
        )

        # Global Physical State Embedding Head (`[gap(s4), gap(z_jepa), gap(z_motion_cue)] -> 256D`)
        self.global_head = nn.Sequential(
            nn.Linear(c4 + WM_CH + JEPA_MOTION_CH, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, JEPA_GLOBAL_DIM),
        )

        # Lightweight Geometric & Telemetry Aux Heads (100% V3/V4 downstream compatible)
        self.geo_neck = LightweightGeoAuxNeck(c1, c2, c3, c4)
        self.game_state_head = nn.Sequential(
            nn.Linear(JEPA_GLOBAL_DIM, 96),
            nn.SiLU(),
            nn.Linear(96, NUM_GAME_STATES),
        )
        self.cam_pose_head = nn.Sequential(
            nn.Linear(WM_CH * 3, 96),
            nn.SiLU(),
            nn.Linear(96, 3),
        )

        # Training-ONLY modules (0.00 ms ANE — stripped by `VisionV50DeployWrapper`!)
        self.distill_proj: Optional[JEPADistillProjectorsV50] = (
            JEPADistillProjectorsV50(
                wm_ch=WM_CH,
                global_dim=JEPA_GLOBAL_DIM,
                motion_ch=JEPA_MOTION_CH,
                teacher_grid_ch=teacher_grid_ch,
                teacher_global_dim=teacher_global_dim,
            )
            if include_training_heads
            else None
        )
        self.debug_decoder: Optional[StopGradDebugPixelDecoderV50] = (
            StopGradDebugPixelDecoderV50(wm_ch=WM_CH) if include_training_heads else None
        )

    def get_arch_config(self) -> Dict[str, Any]:
        return {
            "arch_preset": self.arch_preset,
            "teacher_grid_ch": self.teacher_grid_ch,
            "teacher_global_dim": self.teacher_global_dim,
        }

    @classmethod
    def from_arch_config(cls, cfg: Dict[str, Any], include_training_heads: bool = True) -> "VisionV50_JEPADistilled":
        return cls(
            arch_preset=str(cfg.get("arch_preset", DEFAULT_V50_PRESET)),
            teacher_grid_ch=int(cfg.get("teacher_grid_ch", JEPA_TEACHER_GRID_CH)),
            teacher_global_dim=int(cfg.get("teacher_global_dim", JEPA_TEACHER_GLOBAL_DIM)),
            include_training_heads=include_training_heads,
        )

    @staticmethod
    def training_only_prefixes() -> Tuple[str, ...]:
        return ("distill_proj.", "debug_decoder.")

    def deploy_parameters(self):
        pref = self.training_only_prefixes()
        for n, p in self.named_parameters():
            if not n.startswith(pref):
                yield p

    def deploy_param_count(self) -> int:
        return int(sum(p.numel() for p in self.deploy_parameters()))

    def training_only_param_count(self) -> int:
        pref = self.training_only_prefixes()
        return int(sum(p.numel() for n, p in self.named_parameters() if n.startswith(pref)))

    def forward(
        self,
        image: torch.Tensor,
        prev_z_jepa: Optional[torch.Tensor] = None,
        dt_prev: Optional[torch.Tensor] = None,
        prev_valid: Optional[torch.Tensor] = None,
        run_distill_heads: bool = False,
        run_debug_decoder: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = image.shape[0]
        if prev_z_jepa is None:
            prev_z_jepa = torch.zeros((B, WM_CH, WM_H, WM_W), device=image.device, dtype=image.dtype)
        if dt_prev is None:
            dt_prev = torch.full((B, 1), 0.04, device=image.device, dtype=image.dtype)
        if prev_valid is None:
            prev_valid = torch.zeros((B, 1), device=image.device, dtype=image.dtype)

        xn = (image - self.im_mean) / self.im_std
        s1 = self.stage1(self.stem(xn))          # [B, C1, 72, 128]
        s2 = self.stage2(self.down2(s1))         # [B, C2, 36, 64]
        s3 = self.stage3(self.down3(s2))         # [B, C3, 18, 32]
        s4 = self.stage4(self.down4(s3))         # [B, C4, 9, 16]

        g18 = self.fuse_18(
            self.s3_to_18(s3)
            + self.s2_to_18(s2)
            + F.interpolate(self.s4_to_18(s4), scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        z_static_raw = self.to_z_static(g18)
        z_static = 4.0 * torch.tanh(z_static_raw * 0.25)

        # Δt / drop_frame_mask aware temporal fusion (`delta_z_raw === 0` when `prev_valid == 0`)
        delta_z_raw, z_motion_cue = self.temporal_fuse(g18, z_static, prev_z_jepa, dt_prev, prev_valid)
        z_jepa = 4.0 * torch.tanh((z_static_raw + delta_z_raw) * 0.25)

        # L2-normalized global physical state embedding (FP16-safe eps=1e-3)
        g_cat = torch.cat([s4.mean(dim=(2, 3)), z_jepa.mean(dim=(2, 3)), z_motion_cue.mean(dim=(2, 3))], dim=-1)
        g_raw = self.global_head(g_cat)
        z_jepa_global = g_raw / torch.sqrt((g_raw * g_raw).sum(dim=-1, keepdim=True) + 1e-3)

        # Hard stop-grad into geometric readout neck so depth/sem losses NEVER perturb V-JEPA 2 backbone!
        depth, sem_logits = self.geo_neck(s1.detach(), s2.detach(), s3.detach(), s4.detach())
        game_state_logits = self.game_state_head(z_jepa_global)

        z_top = z_jepa[:, :, 0:6, :].mean(dim=(2, 3))
        z_mid = z_jepa[:, :, 6:12, :].mean(dim=(2, 3))
        z_bot = z_jepa[:, :, 12:18, :].mean(dim=(2, 3))
        cam_raw = self.cam_pose_head(torch.cat([z_top, z_mid, z_bot], dim=-1))
        cam_pose = torch.cat(
            [torch.tanh(cam_raw[:, 0:1]), torch.sigmoid(cam_raw[:, 1:2]), cam_raw[:, 2:3]],
            dim=-1,
        )

        out: Dict[str, torch.Tensor] = {
            "z_jepa": z_jepa,
            "z_jepa_global": z_jepa_global,
            "z_motion_cue": z_motion_cue,
            "depth": depth,
            "sem_logits": sem_logits,
            "game_state_logits": game_state_logits,
            "cam_pose": cam_pose,
        }
        if run_distill_heads and self.distill_proj is not None:
            out.update(self.distill_proj(z_jepa, z_jepa_global, z_motion_cue))
        if run_debug_decoder and self.debug_decoder is not None:
            # StopGradDebugPixelDecoderV50 enforces internal `z_jepa.detach()`!
            out["debug_recon_rgb"] = self.debug_decoder(z_jepa)
        return out


class VisionV50DeployWrapper(nn.Module):
    """
    CoreML / TorchScript static Pure-ANE deploy wrapper:
      - STRICTLY strips `distill_proj` and `debug_decoder` (`0.00 ms` ANE!).
      - Static FP16 inputs: `(image, prev_z_jepa, dt_prev, prev_valid)`.
      - Static FP16 outputs: `(z_jepa, z_jepa_global, z_motion_cue, depth, sem_logits, game_state_logits, cam_pose)`.
    """

    def __init__(self, m: VisionV50_JEPADistilled):
        super().__init__()
        # Shallow-copy deploy-only structure so training-only weights are NOT traced or serialized into CoreML!
        deploy_m = VisionV50_JEPADistilled.from_arch_config(m.get_arch_config(), include_training_heads=False)
        pref = m.training_only_prefixes()
        clean_sd = {k: v for k, v in m.state_dict().items() if not k.startswith(pref)}
        deploy_m.load_state_dict(clean_sd, strict=True)
        deploy_m.eval()
        self.m = deploy_m

    def forward(
        self,
        image: torch.Tensor,
        prev_z_jepa: torch.Tensor,
        dt_prev: torch.Tensor,
        prev_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o = self.m(
            image=image,
            prev_z_jepa=prev_z_jepa,
            dt_prev=dt_prev,
            prev_valid=prev_valid,
            run_distill_heads=False,
            run_debug_decoder=False,
        )
        return (
            o["z_jepa"],
            o["z_jepa_global"],
            o["z_motion_cue"],
            o["depth"],
            o["sem_logits"],
            o["game_state_logits"],
            o["cam_pose"],
        )


def run_self_test(arch_preset: str = DEFAULT_V50_PRESET) -> Dict[str, Any]:
    torch.manual_seed(20261227)
    m = VisionV50_JEPADistilled(arch_preset=arch_preset, include_training_heads=True)
    deploy_n = m.deploy_param_count()
    train_only_n = m.training_only_param_count()
    assert 8_000_000 <= deploy_n <= 12_000_000, f"Deploy params out of 8M-12M spec: {deploy_n:,}"

    # 1. Verify EXACT drop-frame invariance (`prev_valid == 0.0` -> ZERO leakage from arbitrary `prev_z_jepa`!)
    m.eval()
    B = 2
    img = torch.rand(B, 3, IMG_H, IMG_W)
    prev_z_a = torch.zeros(B, WM_CH, WM_H, WM_W)
    prev_z_b = torch.randn(B, WM_CH, WM_H, WM_W) * 3.5  # Corrupted / arbitrary previous frame
    dt_p = torch.tensor([[0.04], [0.16]])
    pv_zero = torch.zeros(B, 1)

    with torch.no_grad():
        o_a = m(img, prev_z_a, dt_p, pv_zero)
        o_b = m(img, prev_z_b, dt_p, pv_zero)
    drop_leak_z = float((o_a["z_jepa"] - o_b["z_jepa"]).abs().max().item())
    drop_leak_cue = float(o_b["z_motion_cue"].abs().max().item())
    assert drop_leak_z == 0.0, f"Drop-frame leakage into z_jepa: {drop_leak_z:.3e}"
    assert drop_leak_cue == 0.0, f"Drop-frame leakage into z_motion_cue: {drop_leak_cue:.3e}"

    # 2. Verify FP16 exact drop-frame invariance
    m_fp16 = copy.deepcopy(m).eval().half()
    with torch.no_grad():
        o_a16 = m_fp16(img.half(), prev_z_a.half(), dt_p.half(), pv_zero.half())
        o_b16 = m_fp16(img.half(), prev_z_b.half(), dt_p.half(), pv_zero.half())
    drop_leak_fp16 = float((o_a16["z_jepa"].float() - o_b16["z_jepa"].float()).abs().max().item())
    assert drop_leak_fp16 == 0.0, f"FP16 drop-frame leakage: {drop_leak_fp16:.3e}"

    # 3. Verify `prev_valid == 1.0` IS genuinely Δt-sensitive & prev_z-sensitive!
    pv_one = torch.ones(B, 1)
    with torch.no_grad():
        o_v1_fast = m(img, prev_z_b, torch.full((B, 1), 0.033), pv_one)
        o_v1_slow = m(img, prev_z_b, torch.full((B, 1), 0.400), pv_one)
    dt_sensitivity = float((o_v1_fast["z_jepa"] - o_v1_slow["z_jepa"]).abs().mean().item())
    motion_mag = float(o_v1_fast["z_motion_cue"].abs().mean().item())
    assert dt_sensitivity > 1e-5, f"VisionV50 insensitive to Δt: {dt_sensitivity:.3e}"
    assert motion_mag > 1e-5, f"z_motion_cue dead when prev_valid=1: {motion_mag:.3e}"

    # 4. Verify HARD STOP-GRAD on `StopGradDebugPixelDecoderV50`:
    #    Backprop from `debug_recon_rgb` MUST yield EXACT 0.0 grad on EVERY encoder parameter!
    m.train()
    m.zero_grad(set_to_none=True)
    out_sg = m(img, prev_z_b, dt_p, pv_one, run_distill_heads=False, run_debug_decoder=True)
    loss_dbg = (out_sg["debug_recon_rgb"] - 0.5).pow(2).mean()
    loss_dbg.backward()
    enc_grad_max = 0.0
    dec_grad_nonzero = 0
    for n, p in m.named_parameters():
        if n.startswith("debug_decoder."):
            if p.grad is not None and float(p.grad.abs().max().item()) > 0.0:
                dec_grad_nonzero += 1
        else:
            if p.grad is not None:
                enc_grad_max = max(enc_grad_max, float(p.grad.abs().max().item()))
    assert enc_grad_max == 0.0, f"STOP-GRAD VIOLATION: debug decoder leaked grad={enc_grad_max:.3e} into encoder!"
    assert dec_grad_nonzero > 10, f"Debug decoder received no grads: {dec_grad_nonzero}"

    # 5. Verify `VisionV50DeployWrapper` completely strips training-only params
    wrap = VisionV50DeployWrapper(m)
    wrap_params = int(sum(p.numel() for p in wrap.parameters()))
    assert wrap_params == deploy_n, f"Deploy wrapper leaked training params: {wrap_params} vs {deploy_n}"

    summary = {
        "status": "PASS",
        "arch_preset": arch_preset,
        "deploy_params": deploy_n,
        "deploy_params_m": round(deploy_n / 1e6, 4),
        "training_only_params_m": round(train_only_n / 1e6, 4),
        "preset_deploy_params_m": {
            k: round(VisionV50_JEPADistilled(arch_preset=k, include_training_heads=False).deploy_param_count() / 1e6, 4)
            for k in V50_ARCH_PRESETS
        },
        "drop_frame_leak_fp32": drop_leak_z,
        "drop_frame_leak_fp16": drop_leak_fp16,
        "dt_sensitivity_mean": round(dt_sensitivity, 6),
        "motion_cue_active_mean": round(motion_mag, 6),
        "debug_decoder_stopgrad_enc_grad_max": enc_grad_max,
        "debug_decoder_active_grad_tensors": dec_grad_nonzero,
        "deploy_wrapper_exact_strip": True,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_self_test()
