#!/usr/bin/env python3
"""
Phase 1.5 (Exp C: +Depth) 架構擴充：
在 Phase 1 的 UnifiedPhase1Model 上無縫掛載超輕量 DepthHead (僅 ~0.036M 參數, <0.12ms ANE)，
以 Scale-Invariant Loss + Multi-Scale Gradient Loss 蒸餾 DepthAnythingV2SmallF16 P5-P95 36x64 深度圖！
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_phase1 import UnifiedPhase1Model, LATENT_CH


class DepthHead(nn.Module):
    """從 z_map (48, 9, 16) 超輕量解碼 36x64 P5-P95 歸一化深度圖 (0..1)。"""

    def __init__(self, latent_ch: int = LATENT_CH):
        super().__init__()
        self.up1 = nn.Sequential(
            nn.Conv2d(latent_ch, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.out_depth = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, z_map: torch.Tensor) -> torch.Tensor:
        h = F.interpolate(z_map, scale_factor=2.0, mode="bilinear", align_corners=False)  # 18x32
        h = self.up1(h)
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)      # 36x64
        h = self.up2(h)
        return torch.sigmoid(self.out_depth(h))  # (B, 1, 36, 64) in [0, 1]


class UnifiedPhase15Model(UnifiedPhase1Model):
    """繼承 Phase 1 完整模型（可直接 strict=False 載入 phase1_unified_best.pt）並掛載 DepthHead。"""

    def __init__(self, latent_ch: int = LATENT_CH):
        super().__init__(latent_ch=latent_ch)
        self.depth_head = DepthHead(latent_ch=latent_ch)

    def forward(self, x01: torch.Tensor, run_decoder: bool = True, run_downstream: bool = True):
        out = super().forward(x01, run_decoder=run_decoder, run_downstream=run_downstream)
        if run_downstream:
            out["depth"] = self.depth_head(out["z"])
        return out


def scale_invariant_grad_depth_loss(pred: torch.Tensor, target: torch.Tensor, lam: float = 0.5) -> torch.Tensor:
    """
    Scale-Invariant Loss + Multi-Scale Spatial Gradient Loss + L1 Anchor：
    - pred, target: (B, 1, 36, 64) in [0, 1]
    - Scale-Invariant (SI): mean(r^2) - lam * (mean(r))^2，允許全局微幅尺度偏移但嚴格鎖死場景相對深度結構
    - Multi-Scale Gradient: 36x64 與 18x32 雙尺度水平/垂直深度梯度 L1，確保車身、柱子與地面交界銳利清晰！
    """
    r = pred - target  # (B, 1, H, W)
    # Per-image Scale-Invariant variance
    mean_r2 = (r * r).mean(dim=(1, 2, 3))
    mean_r = r.mean(dim=(1, 2, 3))
    si_loss = torch.sqrt((mean_r2 - lam * (mean_r * mean_r)).clamp(min=1e-6)).mean()

    # L1 錨定 P5-P95 歸一化值域
    l1_loss = r.abs().mean()

    # Multi-scale spatial gradient matching (scale 1: 36x64, scale 2: 18x32)
    def grad_l1(p, t):
        dx = ((p[:, :, :, 1:] - p[:, :, :, :-1]) - (t[:, :, :, 1:] - t[:, :, :, :-1])).abs().mean()
        dy = ((p[:, :, 1:, :] - p[:, :, :-1, :]) - (t[:, :, 1:, :] - t[:, :, :-1, :])).abs().mean()
        return dx + dy

    g1 = grad_l1(pred, target)
    p2 = F.avg_pool2d(pred, 2)
    t2 = F.avg_pool2d(target, 2)
    g2 = grad_l1(p2, t2)

    return 1.0 * si_loss + 0.6 * l1_loss + 1.2 * (g1 + 0.5 * g2)
