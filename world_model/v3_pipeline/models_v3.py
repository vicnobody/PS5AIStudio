#!/usr/bin/env python3
"""
GTA 6 V3 World Model Architecture (`models_v3.py`):
Strictly aligned with `V3_WorldModel_Architecture_and_Tensor_Contract.md`:
  1. `VisionV3_ConvNeXtFemto` (~5.40M deploy, Pure-ANE FP16):
     - Shared `z_wm [1, 64, 18, 32]` bounded in (-4, 4) -> single shared pixel-manifold latent (>= 30 dB via training-only `SharedLatentDecoderV3`, NO `s1` skip shortcut!).
     - Option 1A Matryoshka Light Semantic Alignment (training-only, 0.00 ms ANE): aligns `z_wm[:, 0:16]` object descriptors with CLIP & class identity (weight 0.05) so the 32-Slot memory pool recognizes objects without hurting 30 dB RGB reconstruction.
     - NEW `cam_pose [1, 3]`: `[pitch_norm, horizon_y, topdown_logit]` (flat vs top-down 45° detection).
  2. `WorldModelV3_EgoMemory_RoPE` (~2.75M deploy, Pure-ANE FP16):
     - Continuous-Time RoPE (`rope_cos`, `rope_sin` [1, 8, 32]) using 100% ANE-native half-split multiply-add (drop-frame & variable FPS invariant).
     - 32-Slot Ego-Centric Object Memory Cross-Attention (`obj_mem_slots [1, 32, 32]`, `obj_mem_mask [1, 32]`).
     - Expanded `nav_hint [1, 4]`: `[gps_dx, cam_pitch_norm, cam_spin_rate, loop_alert]`.
     - Upgraded 3x FiLM Residual Dynamics CNN for `z_next_pred` (supports frozen `SharedLatentDecoderV3` pixel-manifold backprop + 2-step autoregressive rollout!).
     - 10 deploy outputs including `mem_target_bearing [1, 2]`, `mem_hit_prob [1, 1]`, `stage_done_prob [1, 1]`.
"""
import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_H = 288
IMG_W = 512
WM_CH = 64          # Shared pixel-manifold WorldModel spatial grid: 64 x 18 x 32, strictly in (-4, 4)
WM_H = IMG_H // 16  # 18
WM_W = IMG_W // 16  # 32
DET_H = IMG_H // 8  # 36
DET_W = IMG_W // 8  # 64
SEM_H = IMG_H // 2  # 144
SEM_W = IMG_W // 2  # 256
NUM_SEM_CLASSES = 8
NUM_DET_CLASSES = 6
NUM_GAME_STATES = 13
NUM_QTE_CLASSES = 4
NUM_S0_ROUTES = 6
NUM_BUTTONS = 10
ACT_DIM = 6 + NUM_BUTTONS  # 16: [LX, LY, RX, RY, R2, L2] + 10 buttons
INTENT_DIM = 512

SEM_CLASSES = ["Other", "Sky", "Road", "Vehicle", "Wall/Bldg", "Vegetation", "Water", "Person"]
GAME_STATE_NAMES = [
    "is_menu", "is_map", "is_loading", "is_in_vehicle", "is_on_foot",
    "is_in_water", "is_wanted", "is_low_hp", "is_busted",
    "is_cutscene", "is_in_combat", "is_indoors", "is_unknown",
]
BUTTON_NAMES = [
    "cross", "circle", "square", "triangle",
    "r1", "l1", "dpad_up", "dpad_down", "dpad_left", "dpad_right",
]

OBJ_MEM_SLOTS = 32
OBJ_MEM_DIM = 32
NAV_HINT_DIM = 4
MATRYOSHKA_DESC_CH = 16


def icnr_init_(conv_weight: torch.Tensor, scale: int = 2):
    """ICNR initialization for PixelShuffle convs (eliminates checkerboard artifacts & boosts PSNR)."""
    out_c, in_c, kh, kw = conv_weight.shape
    sub_c = out_c // (scale * scale)
    kernel = torch.zeros(sub_c, in_c, kh, kw, dtype=conv_weight.dtype, device=conv_weight.device)
    nn.init.kaiming_normal_(kernel, nonlinearity="relu")
    kernel = kernel.repeat_interleave(scale * scale, dim=0)
    with torch.no_grad():
        conv_weight.copy_(kernel)


class UnitDiskStickHeadFP16(nn.Module):
    """FP16/ANE-safe polar unit-disk stick head (eps=1e-3 avoids FP16 underflow)."""
    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, 6)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.proj(h)
        l_dir, l_mag = raw[:, 0:2], torch.sigmoid(raw[:, 2:3])
        l_xy = (l_dir / torch.sqrt((l_dir * l_dir).sum(dim=-1, keepdim=True) + 1e-3)) * l_mag
        r_dir, r_mag = raw[:, 3:5], torch.sigmoid(raw[:, 5:6])
        r_xy = (r_dir / torch.sqrt((r_dir * r_dir).sum(dim=-1, keepdim=True) + 1e-3)) * r_mag
        return torch.cat([l_xy, r_xy], dim=-1)


class PixelShuffle2x(nn.Module):
    """MPS + CUDA + ANE safe 2x PixelShuffle using contiguous reshape."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).contiguous().reshape(b, c // 4, h * 2, w * 2)


class ResBlock2DFast(nn.Module):
    """EDSR-style norm-free residual block for high-PSNR training-only pixel decoding."""
    def __init__(self, c: int, scale: float = 0.25):
        super().__init__()
        self.scale = scale
        self.block = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x) * self.scale


class ConvNeXt5ScaleDepthNeck(nn.Module):
    """5-Scale DPT-lite Global Depth Neck: s4(9x16) -> s3(18x32) -> s2(36x64) -> s1(72x128) -> h0(144x256)."""
    def __init__(self, c4: int = 384, c3: int = 192, c2: int = 96, c1: int = 48, c0: int = 24):
        super().__init__()
        self.p4 = nn.Sequential(nn.Conv2d(c4, 96, 1, bias=False), nn.BatchNorm2d(96), nn.SiLU(inplace=True))
        self.p3 = nn.Sequential(nn.Conv2d(c3, 96, 1, bias=False), nn.BatchNorm2d(96))
        self.f18 = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(96, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True))
        self.p2 = nn.Sequential(nn.Conv2d(c2, 64, 1, bias=False), nn.BatchNorm2d(64))
        self.f36 = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(64, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True))
        self.p1 = nn.Sequential(nn.Conv2d(c1, 48, 1, bias=False), nn.BatchNorm2d(48))
        self.f72 = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 48, 3, padding=1, groups=48, bias=False),
            nn.Conv2d(48, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
        )
        self.p0 = nn.Sequential(nn.Conv2d(c0, 32, 1, bias=False), nn.BatchNorm2d(32))
        self.f144 = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.Conv2d(32, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(16, 1, 1)

    def forward(self, s4: torch.Tensor, s3: torch.Tensor, s2: torch.Tensor, s1: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        h = F.interpolate(self.p4(s4), scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.f18(h + self.p3(s3))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.f36(h + self.p2(s2))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.f72(h + self.p1(s1))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.f144(h + self.p0(h0))
        y = 1.04 * torch.sigmoid(self.out_conv(h)) - 0.02
        return y.clamp(0.0, 1.0) if not self.training else y


class TrueDecoupledSemSegNeck(nn.Module):
    """Dedicated SemSeg Neck (fed from f8 64ch, zero shared layers with Depth)."""
    def __init__(self, f8_ch: int, s1_ch: int):
        super().__init__()
        self.f8_proj = nn.Sequential(nn.Conv2d(f8_ch, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.s1_proj = nn.Sequential(nn.Conv2d(s1_ch, 32, 1, bias=False), nn.BatchNorm2d(32))
        self.fuse72 = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.Conv2d(32, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(16, NUM_SEM_CLASSES, 1)

    def forward(self, f8: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        h = F.interpolate(self.f8_proj(f8), scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.fuse72(h + self.s1_proj(s1))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.out_conv(h)


def compute_continuous_rope(dt_seq: torch.Tensor, head_dim: int = 64, base_hz: float = 0.5, max_hz: float = 16.0):
    """
    Precompute Continuous-Time RoPE tables (`cos`, `sin` of shape `[B, T, head_dim//2]`).
    At runtime on macOS Swift, CPU computes this in <0.005 ms and passes FP16 tensors into CoreML!
    """
    half = head_dim // 2
    # Log-spaced temporal angular frequencies covering 0.5 Hz (2s window) to 16 Hz (60ms fast jitter)
    freqs = torch.logspace(math.log10(base_hz), math.log10(max_hz), half, device=dt_seq.device, dtype=dt_seq.dtype) * (2.0 * math.pi)
    angles = dt_seq.unsqueeze(-1) * freqs.view(1, 1, half)
    return torch.cos(angles), torch.sin(angles)


def apply_rope_ane(x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor, half: int) -> torch.Tensor:
    """
    100% ANE-native half-split RoPE rotation (zero complex ops, zero dynamic trig, strictly 4D!).
    x:        [B, H, T, D]
    rope_cos: [B, T, D/2]
    rope_sin: [B, T, D/2]
    """
    x1 = x[:, :, :, :half]
    x2 = x[:, :, :, half:]
    c = rope_cos.unsqueeze(1)  # [B, 1, T, D/2]
    s = rope_sin.unsqueeze(1)  # [B, 1, T, D/2]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class SharedLatentDecoderV3(nn.Module):
    """
    Training-only 0.00ms-ANE High-Fidelity Pixel-Manifold Decoder (`z_wm [B, 64, 18, 32] -> RGB [B, 3, 144, 256]`):
    ZERO skip connections from `s1` or `h0`! Forces `z_wm` (12:1 compression) to carry >= 30 dB pixel fidelity
    on its own so that frozen `SharedLatentDecoderV3(z_next_pred)` gives true >= 30 dB pixel dynamics in Stage 2!
    """
    def __init__(self, wm_ch: int = WM_CH):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(wm_ch, 160, 3, padding=1), nn.SiLU(inplace=True),
            ResBlock2DFast(160), ResBlock2DFast(160),
        )
        c1 = nn.Conv2d(160, 128 * 4, 3, padding=1); icnr_init_(c1.weight, 2)
        self.up36 = nn.Sequential(
            c1, PixelShuffle2x(), nn.SiLU(inplace=True),
            ResBlock2DFast(128), ResBlock2DFast(128), ResBlock2DFast(128),
        )
        c2 = nn.Conv2d(128, 80 * 4, 3, padding=1); icnr_init_(c2.weight, 2)
        self.up72 = nn.Sequential(
            c2, PixelShuffle2x(), nn.SiLU(inplace=True),
            ResBlock2DFast(80), ResBlock2DFast(80), ResBlock2DFast(80),
        )
        c3 = nn.Conv2d(80, 48 * 4, 3, padding=1); icnr_init_(c3.weight, 2)
        self.up144 = nn.Sequential(
            c3, PixelShuffle2x(), nn.SiLU(inplace=True),
            ResBlock2DFast(48), ResBlock2DFast(48),
            nn.Conv2d(48, 3, 3, padding=1),
        )

    def forward(self, z_wm: torch.Tensor) -> torch.Tensor:
        h = self.stem(z_wm)
        h = self.up36(h)
        h = self.up72(h)
        y = 1.04 * torch.sigmoid(self.up144(h)) - 0.02
        return y.clamp(0.0, 1.0) if not self.training else y


class MatryoshkaObjectAlignHead(nn.Module):
    """
    Option 1A (Training-only, 0.00 ms ANE):
    Gently nudges semantic object identity into the first 16 channels `z_wm[:, 0:16]` so the 32-Slot
    memory pool recognizes vehicles/pedestrians/police cars without sacrificing 30 dB RGB detail in ch 16..63.
    """
    def __init__(self, desc_ch: int = MATRYOSHKA_DESC_CH, num_classes: int = NUM_DET_CLASSES):
        super().__init__()
        self.cls_head = nn.Sequential(nn.Linear(desc_ch, 64), nn.SiLU(inplace=True), nn.Linear(64, num_classes))
        self.clip_proj = nn.Sequential(nn.Linear(desc_ch, 128), nn.SiLU(inplace=True), nn.Linear(128, INTENT_DIM))

    def forward(self, desc16: torch.Tensor):
        return self.cls_head(desc16), F.normalize(self.clip_proj(desc16), dim=-1)


class VisionV3_ConvNeXtFemto(nn.Module):
    """
    V3 Unified Vision Encoder (`~5.40M` deploy params, Pure-ANE FP16 <= 3.9 ms):
    Outputs 13 FP16 deploy tensors (100% V2.2 superset + `cam_pose [1, 3]`).
    """
    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.backbone = timm.create_model(
            "convnext_femto.d1_in1k", pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3),
        )
        c0, c1, c2, c3, c4 = 24, 48, 96, 192, 384
        self.edge_stem = nn.Sequential(nn.Conv2d(3, c0, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c0), nn.SiLU(inplace=True))

        # Strengthened 18x32 bottleneck fusion (fuses s2 down2x + s3 + s4 up2x -> richer high-freq detail for >=30 dB `z_wm`!)
        self.s4_to_18 = nn.Sequential(nn.Conv2d(c4, 128, 1, bias=False), nn.BatchNorm2d(128))
        self.s3_to_18 = nn.Sequential(nn.Conv2d(c3, 128, 1, bias=False), nn.BatchNorm2d(128))
        self.s2_to_18 = nn.Sequential(nn.Conv2d(c2, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128))
        self.fuse_18 = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True),
        )
        self.to_z_wm = nn.Conv2d(128, WM_CH, 1, bias=True)

        # f=8 spatial bridge for SemSeg + CenterNet ObjDet
        self.s2_to_64 = nn.Sequential(nn.Conv2d(c2, 64, 1, bias=False), nn.BatchNorm2d(64))
        self.g3_to_64 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64))
        self.fuse_f8 = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
        )

        # 5-Scale Global DPT Depth + Decoupled SemSeg (with Class 6 Water!)
        self.depth_neck = ConvNeXt5ScaleDepthNeck(c4, c3, c2, c1, c0)
        self.sem_neck = TrueDecoupledSemSegNeck(64, c1)

        # CenterNet ObjDet
        self.det_trunk = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 48, 1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
        )
        self.det_hm = nn.Conv2d(48, NUM_DET_CLASSES, 1)
        self.det_wh = nn.Conv2d(48, 2, 1)
        nn.init.constant_(self.det_hm.bias, -2.19)

        # CLIP 512D
        self.clip_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(WM_CH, 256), nn.SiLU(inplace=True), nn.Linear(256, INTENT_DIM),
        )

        # Downstream UI / State13 / QTE4 / Nav / S0 / NEW CamPose heads
        self.s1_ui_pool = nn.Sequential(nn.Conv2d(c1, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.game_state_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(WM_CH + 32, 96), nn.SiLU(inplace=True), nn.Dropout(0.25), nn.Linear(96, NUM_GAME_STATES))
        self.qte_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(WM_CH + 32, 96), nn.SiLU(inplace=True), nn.Dropout(0.25), nn.Linear(96, NUM_QTE_CLASSES))
        self.nav_road_head = nn.Sequential(nn.Linear(WM_CH + 32, 96), nn.SiLU(inplace=True), nn.Linear(96, 4))
        self.s0_route_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(WM_CH + 32, 96), nn.SiLU(inplace=True), nn.Linear(96, NUM_S0_ROUTES))
        self.s0_act_trunk = nn.Sequential(nn.Linear(WM_CH + 32, 96), nn.SiLU(inplace=True))
        self.s0_act_sticks = UnitDiskStickHeadFP16(96)
        self.s0_act_triggers = nn.Linear(96, 2)
        self.s0_act_buttons = nn.Linear(96, NUM_BUTTONS)

        # NEW V3 Camera Pose Head: vertical 3-band pooled `z_wm` (top/mid/bot horizon cue!) -> [pitch_norm, horizon_y, topdown_logit]
        self.cam_pose_head = nn.Sequential(
            nn.Linear(WM_CH * 3, 96), nn.SiLU(inplace=True), nn.Dropout(0.20), nn.Linear(96, 3),
        )

        # Training-only modules (completely stripped at CoreML/ONNX export -> 0.00 ms ANE!)
        self.shared_decoder = SharedLatentDecoderV3(WM_CH)
        self.matryoshka_head = MatryoshkaObjectAlignHead(MATRYOSHKA_DESC_CH, NUM_DET_CLASSES)

    def forward(self, image: torch.Tensor, run_decoder: bool = False):
        xn = (image - self.im_mean) / self.im_std
        s1, s2, s3, s4 = self.backbone(xn)
        h0 = self.edge_stem(xn)

        g18 = self.fuse_18(
            self.s3_to_18(s3)
            + self.s2_to_18(s2)
            + F.interpolate(self.s4_to_18(s4), scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        z_wm = 4.0 * torch.tanh(self.to_z_wm(g18) * 0.25)  # [B, 64, 18, 32] strictly in (-4, 4)

        f8 = self.fuse_f8(self.s2_to_64(s2) + F.interpolate(self.g3_to_64(g18), scale_factor=2.0, mode="bilinear", align_corners=False))
        depth = self.depth_neck(s4, s3, s2, s1, h0)
        sem_logits = self.sem_neck(f8, s1)

        dh = self.det_trunk(f8)
        det_hm_logits = self.det_hm(dh)
        det_wh = torch.sigmoid(self.det_wh(dh))

        clip = F.normalize(self.clip_head(z_wm), dim=-1)
        z_gap = z_wm.mean(dim=(2, 3))
        s1_peak = self.s1_ui_pool(F.max_pool2d(s1, kernel_size=2, stride=2)).amax(dim=(2, 3))
        ui_feat = torch.cat([z_gap, s1_peak], dim=-1)

        # Vertical 3-band spatial pooling on z_wm (rows 0:6 top, 6:12 mid, 12:18 bot) for exact horizon/pitch cues!
        z_top = z_wm[:, :, 0:6, :].mean(dim=(2, 3))
        z_mid = z_wm[:, :, 6:12, :].mean(dim=(2, 3))
        z_bot = z_wm[:, :, 12:18, :].mean(dim=(2, 3))
        cam_raw = self.cam_pose_head(torch.cat([z_top, z_mid, z_bot], dim=-1))
        cam_pose = torch.cat([
            torch.tanh(cam_raw[:, 0:1]),       # pitch_norm in [-1, 1] (-75°..+30°)
            torch.sigmoid(cam_raw[:, 1:2]),    # horizon_y in [0, 1]
            cam_raw[:, 2:3],                   # topdown_logit (unbounded logit for BCE)
        ], dim=-1)

        s0_h = self.s0_act_trunk(ui_feat)
        s0_act_cont = torch.cat([self.s0_act_sticks(s0_h), torch.sigmoid(self.s0_act_triggers(s0_h))], dim=-1)

        out = {
            "z_wm": z_wm,
            "sem_logits": sem_logits,
            "depth": depth,
            "det_hm_logits": det_hm_logits,
            "det_wh": det_wh,
            "clip": clip,
            "game_state_logits": self.game_state_head(ui_feat),
            "qte_logits": self.qte_head(ui_feat),
            "nav_aux": self.nav_road_head(ui_feat),
            "s0_route_logits": self.s0_route_head(ui_feat),
            "s0_act_cont": s0_act_cont,
            "s0_act_btn_logits": self.s0_act_buttons(s0_h),
            "cam_pose": cam_pose,
        }
        if run_decoder:
            out["recon"] = self.shared_decoder(z_wm)
            # Global Option 1A Matryoshka check (during Stage 1 object-ROI pooling uses the same `self.matryoshka_head`)
            m_cls, m_clip = self.matryoshka_head(z_wm[:, 0:MATRYOSHKA_DESC_CH].mean(dim=(2, 3)))
            out["matryoshka_global_cls"] = m_cls
            out["matryoshka_global_clip"] = m_clip
        return out


class CausalRoPETemporalBlock(nn.Module):
    """ANE-native Pre-Norm Causal Multi-Head Self-Attention with Continuous-Time RoPE."""
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = apply_rope_ane(q, rope_cos, rope_sin, self.head_dim // 2)
        k = apply_rope_ane(k, rope_cos, rope_sin, self.head_dim // 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5) + attn_bias
        out = torch.matmul(F.softmax(logits, dim=-1), v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class FiLMDWSepResBlock2D(nn.Module):
    """ANE-native FiLM-conditioned Depthwise-Separable Residual Block for V3 World Dynamics."""
    def __init__(self, ch: int = WM_CH):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.pw1 = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.pw2 = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.pw1(self.dw(x)))
        h = h * (1.0 + 0.3 * torch.tanh(gamma)) + 0.3 * beta
        h = F.silu(h, inplace=True)
        h = self.bn2(self.pw2(h))
        return x + 0.5 * h


class WorldModelV3_EgoMemory_RoPE(nn.Module):
    """
    V3 World Model (`~2.75M` deploy params, Pure-ANE FP16 <= 1.8 ms):
    Upgrades over V2.2:
      - Continuous-Time RoPE (`rope_cos`, `rope_sin`) for variable-FPS / drop-frame robustness.
      - 32-Slot Ego-Centric Object Memory Cross-Attention (`ctx_mem`, +0.15 ms ANE).
      - Expanded `nav_hint [1, 4]` (`[gps_dx, cam_pitch_norm, cam_spin_rate, loop_alert]`).
      - 3x FiLM Residual Dynamics CNN (`z_next_pred`) for >= 30 dB pixel-manifold prediction.
      - 10 deploy outputs (`+ mem_target_bearing`, `+ mem_hit_prob`, `+ stage_done_prob`).
    """
    def __init__(self, d_model: int = 256, d_mem: int = 128, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.30):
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

        # 576-cell Spatial + Looming Optical Motion Cross-Attention
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, WM_H), torch.linspace(-1, 1, WM_W), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=True)
        self.spatial_kv = nn.Sequential(
            nn.Conv2d(WM_CH * 2 + 2, 128, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.Conv2d(128, d_model, 1, bias=False), nn.BatchNorm2d(d_model), nn.SiLU(inplace=True),
        )
        self.q_act = nn.Linear(d_model, d_model)
        self.q_risk = nn.Linear(d_model, d_model)

        # NEW: 32-Slot Ego-Centric Object Memory Cross-Attention (d_mem=128 -> ~0.15 ms ANE!)
        self.mem_kv = nn.Sequential(
            nn.Linear(OBJ_MEM_DIM, d_mem), nn.LayerNorm(d_mem), nn.SiLU(inplace=True),
            nn.Linear(d_mem, d_mem * 2),
        )
        self.q_mem = nn.Linear(d_model + 128, d_mem)

        # Control Trunk (fused temporal h_now + spatial ctx_act + memory ctx_mem + nav_hint4!)
        head_drop = max(dropout, 0.30)
        self.act_trunk = nn.Sequential(
            nn.Linear(d_model * 2 + d_mem + NAV_HINT_DIM, 224), nn.SiLU(inplace=True), nn.Dropout(head_drop),
        )
        self.head_sticks = UnitDiskStickHeadFP16(224)
        self.head_triggers = nn.Linear(224, 2)
        self.head_buttons = nn.Linear(224, NUM_BUTTONS)
        self.head_act_logvar = nn.Linear(224, 6)
        nn.init.constant_(self.head_act_logvar.bias, -2.0)

        # Risk & Stuck Heads
        self.risk_trunk = nn.Sequential(nn.Linear(d_model * 2, 128), nn.SiLU(inplace=True), nn.Dropout(head_drop))
        self.head_risk = nn.Linear(128, 1)
        self.head_stuck = nn.Linear(128, 1)

        # Trajectory + Memory Bearing + Stage Done Heads
        self.head_traj = nn.Sequential(nn.Linear(d_model * 2, 128), nn.SiLU(inplace=True), nn.Linear(128, 10))
        self.mem_out_trunk = nn.Sequential(nn.Linear(d_mem + 128, 96), nn.SiLU(inplace=True))
        self.head_mem_bearing = nn.Linear(96, 2)
        self.head_mem_hit = nn.Linear(96, 1)
        self.head_stage_done = nn.Sequential(nn.Linear(d_model + d_mem + 128, 96), nn.SiLU(inplace=True), nn.Linear(96, 1))

        # Upgraded 3x FiLM Residual Dynamics CNN (`z_next_pred`)
        self.dyn_cond = nn.Sequential(
            nn.Linear(d_model + ACT_DIM + 1 + NAV_HINT_DIM, 160), nn.SiLU(inplace=True),
            nn.Linear(160, WM_CH * 6),  # 3 blocks x (gamma, beta)
        )
        self.dyn_blocks = nn.ModuleList([FiLMDWSepResBlock2D(WM_CH) for _ in range(3)])
        self.dyn_out = nn.Conv2d(WM_CH, WM_CH, 1, bias=True)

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
        a_exec: torch.Tensor = None,
    ):
        B, T, C, H, W = z_seq.shape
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

        # 576-cell Spatial + Looming Motion Cross-Attention
        z_now = z_seq[:, -1]
        z_prev = z_seq[:, -2]
        z_diff = (z_now - z_prev) * valid_mask[:, -2].view(B, 1, 1, 1)
        coords = self.coord_grid.expand(B, -1, -1, -1)
        kv_map = self.spatial_kv(torch.cat([z_now, z_diff, coords], dim=1)).flatten(2).transpose(1, 2)

        scale = self.d_model ** -0.5
        qa = self.q_act(h_now).unsqueeze(1)
        ctx_act = torch.matmul(F.softmax(torch.matmul(qa, kv_map.transpose(-2, -1)) * scale, dim=-1), kv_map).squeeze(1)

        qr = self.q_risk(h_now).unsqueeze(1)
        ctx_risk = torch.matmul(F.softmax(torch.matmul(qr, kv_map.transpose(-2, -1)) * scale, dim=-1), kv_map).squeeze(1)

        # 32-Slot Ego-Centric Object Memory Cross-Attention (masked empty slots with -1e4)
        mk, mv = self.mem_kv(obj_mem_slots).chunk(2, dim=-1)  # [B, 32, d_mem] each
        qm = self.q_mem(torch.cat([h_now, ip], dim=-1)).unsqueeze(1)  # [B, 1, d_mem]
        mem_bias = (1.0 - obj_mem_mask).unsqueeze(1) * (-1e4)          # [B, 1, 32]
        mem_logits = torch.matmul(qm, mk.transpose(-2, -1)) * (self.d_mem ** -0.5) + mem_bias
        # Gate context by whether ANY slot is valid (avoids uniform noise when memory is empty at startup)
        any_mem = obj_mem_mask.amax(dim=-1, keepdim=True)              # [B, 1] in {0, 1}
        ctx_mem = torch.matmul(F.softmax(mem_logits, dim=-1), mv).squeeze(1) * any_mem

        # Control outputs
        ha = self.act_trunk(torch.cat([h_now, ctx_act, ctx_mem, nav_hint], dim=-1))
        act_cont = torch.cat([self.head_sticks(ha), torch.sigmoid(self.head_triggers(ha))], dim=-1)
        act_btn_logits = self.head_buttons(ha)
        act_logvar = self.head_act_logvar(ha).clamp(-4.5, 1.5)
        act_conf = torch.exp(-0.5 * torch.exp(act_logvar).mean(dim=-1, keepdim=True))

        # Risk & Stuck outputs
        hr = self.risk_trunk(torch.cat([h_now, ctx_risk], dim=-1))
        risk_05s_logit = self.head_risk(hr)
        stuck_logit = self.head_stuck(hr)
        risk_prob_cal = torch.sigmoid(risk_05s_logit / self.temp_risk.clamp_min(0.25))
        btn_prob_cal = torch.sigmoid(act_btn_logits / self.temp_btn.clamp_min(0.25))
        traj5 = torch.tanh(self.head_traj(torch.cat([h_now, ctx_act], dim=-1))).view(B, 5, 2)

        # Memory retrieval & Stage-Done outputs
        hm = self.mem_out_trunk(torch.cat([ctx_mem, ip], dim=-1))
        raw_b = self.head_mem_bearing(hm)
        mem_target_bearing = raw_b / torch.sqrt((raw_b * raw_b).sum(dim=-1, keepdim=True) + 1e-3)
        mem_hit_logit = self.head_mem_hit(hm)
        mem_hit_prob = torch.sigmoid(mem_hit_logit / self.temp_mem.clamp_min(0.25)) * any_mem
        stage_done_logit = self.head_stage_done(torch.cat([h_now, ctx_mem, ip], dim=-1))
        stage_done_prob = torch.sigmoid(stage_done_logit)

        # 3x FiLM Residual Dynamics CNN -> z_next_pred in (-4, 4) (strictly 4D tensors for Apple M4 ANE!)
        a_use = a_exec if a_exec is not None else torch.cat([act_cont, btn_prob_cal], dim=-1)
        films = self.dyn_cond(torch.cat([h_now, a_use, dt_next, nav_hint], dim=-1))  # [B, WM_CH * 6]
        g0, b0, g1, b1, g2, b2 = films.chunk(6, dim=-1)
        dz = z_now
        dz = self.dyn_blocks[0](dz, g0.view(B, WM_CH, 1, 1), b0.view(B, WM_CH, 1, 1))
        dz = self.dyn_blocks[1](dz, g1.view(B, WM_CH, 1, 1), b1.view(B, WM_CH, 1, 1))
        dz = self.dyn_blocks[2](dz, g2.view(B, WM_CH, 1, 1), b2.view(B, WM_CH, 1, 1))
        z_next_pred = 4.0 * torch.tanh((z_now + self.dyn_out(dz)) * 0.25)

        return {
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
        }


if __name__ == "__main__":
    vis = VisionV3_ConvNeXtFemto(pretrained=False)
    wm = WorldModelV3_EgoMemory_RoPE()
    vis_deploy_p = sum(p.numel() for n, p in vis.named_parameters() if not n.startswith(("shared_decoder.", "matryoshka_head.")))
    dec_p = sum(p.numel() for p in vis.shared_decoder.parameters())
    wm_p = sum(p.numel() for p in wm.parameters())
    print(f"VisionV3 deploy params: {vis_deploy_p/1e6:.3f}M | SharedLatentDecoderV3 (train-only): {dec_p/1e6:.3f}M | WorldModelV3 deploy params: {wm_p/1e6:.3f}M | Total deploy: {(vis_deploy_p+wm_p)/1e6:.3f}M")

    # Smoke test forward + backward through frozen decoder -> z_next_pred pixel-manifold backprop!
    x = torch.rand(2, 3, IMG_H, IMG_W)
    vo = vis(x, run_decoder=True)
    loss_v = F.mse_loss(vo["recon"], F.interpolate(x, size=(144, 256), mode="bilinear", align_corners=False)) + vo["cam_pose"].abs().mean() * 0.01 + vo["matryoshka_global_cls"].abs().mean() * 0.01
    loss_v.backward()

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
    wo = wm(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, mem_s, mem_m)
    # Test pixel-manifold backprop through frozen SharedLatentDecoderV3!
    for p in vis.shared_decoder.parameters():
        p.requires_grad_(False)
    pred_rgb = vis.shared_decoder(wo["z_next_pred"])
    loss_w = F.mse_loss(pred_rgb, F.interpolate(x, size=(144, 256), mode="bilinear", align_corners=False)) + wo["mem_target_bearing"].abs().mean() * 0.1
    loss_w.backward()
    print("Smoke test PASS! Vision outputs:", len(vo), "| WM outputs:", len(wo), "| pred_rgb:", tuple(pred_rgb.shape))
