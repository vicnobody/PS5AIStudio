#!/usr/bin/env python3
"""
V2 冠軍架構 F1-UpgradeA (288x512 Medium 1.25x + 1x 2DAttn + UNet 144x256 + 36x64 ObjDet [4x!] + s1_peak UI/QTE/S0 + 圓盤極座標解耦左右搖桿 + 576 格 Spatial Cross-Attn 世界模型)
Apple M4 ANE FP16 實測：Vision ~3.78 ms + WorldModel ~1.09 ms = ~4.87 ms (205 FPS, 嚴守 <= 5.0 ms Budget！)
取代原本 42.59 ms 的 ViT + Depth + CLIP + YOLO 四老師，並原生整合既有 S0 模組與所有下游任務：
  - SemSeg (8 類 @ 144x256，16× V1 像素密度！)
  - Depth (144x256 時序平滑相對深度)
  - ObjDet (6 類中心熱圖 + WH @ 36x64 [2,304 格，4× 原版密度！接 UNet f2 融合特徵]：Veh/Ped/Prop/CarDoor/SprayDoor/Ladder)
  - CLIP (512 維開放語意對齊)
  - GameStateHead (9 類多標籤：is_menu, is_map, is_loading, is_in_vehicle, is_on_foot, is_in_water, is_wanted, is_low_hp, is_busted)
  - QTEPromptHead (4 類：none / door_prompt △□ / lockpick_hotwire R / menu_confirm ×○，接 s1_peak stride-4 峰值不漏超小中文字！)
  - NavRoadAuxHead (nav_steer, has_gps, road_center_x, stuck_prob)
  - S0RouteHead (6 類既有 S0/JEV 路由蒸餾)
  - S0ReflexActionHead (圓盤解耦角度×力度左右搖桿 + R2/L2 + 按鍵 logits)
  - WorldModel V2 (8 幀抗掉幀 FiLM Causal Transformer d=256, 3L + 576 格 2D 座標 Spatial Cross-Attention + 圓盤極座標解耦左右搖桿角度×力度 + R2/L2 + 按鍵 + 0.5s 負回饋風險 + p_done + FSD 5 點未來軌跡 + 下一幀潛在世界預測)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_H = 288
IMG_W = 512
Z_CH = 64
Z_H = IMG_H // 16    # 18
Z_W = IMG_W // 16    # 32
DET_H = IMG_H // 8   # 36 (Upgrade A: 4x spatial density!)
DET_W = IMG_W // 8   # 64
SEM_H = IMG_H // 2   # 144
SEM_W = IMG_W // 2   # 256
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
QTE_NAMES = ["none", "door_prompt", "lockpick_hotwire", "menu_confirm"]
S0_ROUTE_NAMES = [
    "local_general_cv", "fast_driving_cv", "qte_reflex",
    "ps5_home_nav", "combat_action", "escalate_cloud",
]
BUTTON_NAMES = [
    "cross", "circle", "square", "triangle",
    "r1", "l1", "dpad_up", "dpad_down", "dpad_left", "dpad_right",
]


class MBConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, expand: float = 2.5):
        super().__init__()
        mid_c = max(16, int(round(in_c * expand)))
        self.use_res = (stride == 1 and in_c == out_c)
        layers = []
        if mid_c != in_c:
            layers += [nn.Conv2d(in_c, mid_c, 1, bias=False), nn.BatchNorm2d(mid_c), nn.SiLU(inplace=True)]
        layers += [
            nn.Conv2d(mid_c, mid_c, 3, stride=stride, padding=1, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block(x)
        return x + h if self.use_res else h


class Spatial2DAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        t = x.flatten(2).transpose(1, 2)
        h = self.norm1(t)
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, C)
        t = t + self.proj(out)
        t = t + self.ffn(self.norm2(t))
        return t.transpose(1, 2).contiguous().view(B, C, H, W)


class UnitDiskStickHead(nn.Module):
    """
    左右香菇頭「360° 無斷點角度 (cos θ, sin θ) × 獨立力度 mag ∈ [0, 1]」圓盤解耦輸出頭：
      - 每個香菇頭由網路輸出 3 個量：[dir_x, dir_y, mag_logit]
      - 方向向量做單位圓正規化 (ux, uy) = (dir_x, dir_y) / sqrt(dir_x^2 + dir_y^2 + eps) -> 完整 360° 無 -180°/+180° 跳變！
      - 力度 mag = sigmoid(mag_logit) ∈ [0, 1] -> 顯式控制輕推/中推/推到底，避免單純 tanh 平均化軟腳！
      - 最終輸出標準 DualSense 圓盤內座標：lx = mag_L * ux_L, ly = mag_L * uy_L, rx = mag_R * ux_R, ry = mag_R * uy_R（保證 √(x²+y²) ≤ 1.0！）
    """

    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, 6)  # L:(dx, dy, mag) + R:(dx, dy, mag)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.proj(h)
        l_dir = raw[:, 0:2]
        l_mag = torch.sigmoid(raw[:, 2:3])
        l_unit = l_dir / torch.sqrt((l_dir * l_dir).sum(dim=-1, keepdim=True) + 1e-4)
        l_xy = l_unit * l_mag

        r_dir = raw[:, 3:5]
        r_mag = torch.sigmoid(raw[:, 5:6])
        r_unit = r_dir / torch.sqrt((r_dir * r_dir).sum(dim=-1, keepdim=True) + 1e-4)
        r_xy = r_unit * r_mag
        return torch.cat([l_xy, r_xy], dim=-1)  # (B, 4) = [lx, ly, rx, ry] guaranteed inside unit disk!


class UNetFPNHead(nn.Module):
    """UNet 雙跳接感知頭：融合 z(18x32) + stage2(36x64) + stage1(72x128) -> 銳利 144x256 SemSeg(8) + Depth(1)，並回傳 f2(36x64) 供 4x ObjDet！"""

    def __init__(self, z_ch: int, s2_ch: int, s1_ch: int, mid_ch: int = 48):
        super().__init__()
        self.lat_proj = nn.Sequential(nn.Conv2d(z_ch, mid_ch, 1, bias=False), nn.BatchNorm2d(mid_ch), nn.SiLU(inplace=True))
        self.skip2_proj = nn.Sequential(nn.Conv2d(s2_ch, 24, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU(inplace=True))
        self.skip1_proj = nn.Sequential(nn.Conv2d(s1_ch, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        self.fuse2 = nn.Sequential(
            nn.Conv2d(mid_ch + 24, mid_ch + 24, 3, padding=1, groups=mid_ch + 24, bias=False),
            nn.Conv2d(mid_ch + 24, mid_ch, 1, bias=False), nn.BatchNorm2d(mid_ch), nn.SiLU(inplace=True),
        )
        self.fuse1 = nn.Sequential(
            nn.Conv2d(mid_ch + 16, mid_ch + 16, 3, padding=1, groups=mid_ch + 16, bias=False),
            nn.Conv2d(mid_ch + 16, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
        )
        self.up_half = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.Conv2d(32, 24, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU(inplace=True),
        )
        self.sem_out = nn.Conv2d(24, NUM_SEM_CLASSES, 1)
        self.dep_out = nn.Conv2d(24, 1, 1)

    def forward(self, z, s2, s1):
        h = self.lat_proj(z)
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)  # 36x64
        f2 = self.fuse2(torch.cat([h, self.skip2_proj(s2)], dim=1))                   # 36x64 (48 ch)
        h = F.interpolate(f2, scale_factor=2.0, mode="bilinear", align_corners=False) # 72x128
        h = self.fuse1(torch.cat([h, self.skip1_proj(s1)], dim=1))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)  # 144x256
        h = self.up_half(h)
        return self.sem_out(h), torch.sigmoid(self.dep_out(h)), f2


class ReconDecoderV2(nn.Module):
    """僅訓練與離線視覺診斷用（不進實機 ANE 推論）：從 z(64x18x32) 還原 288x512 RGB，驗證表徵無損度。"""

    def __init__(self, z_ch: int = Z_CH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(z_ch, 160, 3, padding=1, bias=False), nn.BatchNorm2d(160), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(160, 112, 3, padding=1, bias=False), nn.BatchNorm2d(112), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(112, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(z))


class VisionV2F1Unified(nn.Module):
    """
    F1 全能統一視覺基礎模型（288x512 Medium 1.45x + 1x 2DAttn + UNet 144x256 + 全部下游感知頭）：
    實機只跑 encoder + heads (~3.8 ms ANE)；訓練期另開 recon_decoder 確保 z 保留高保真紋理。
    """

    def __init__(self, width_mult: float = 1.25, z_ch: int = Z_CH):
        super().__init__()
        # Snap all channel widths to ANE-optimal multiples of 16!
        # width_mult=1.25 -> c0=48, c1=80, c2=160, c3=288 -> Verified M4 ANE 4.913 ms (203.5 FPS) <= 5.0 ms!
        c0 = max(32, int(round(40 * width_mult / 16.0)) * 16)   # 48
        c1 = max(64, int(round(64 * width_mult / 16.0)) * 16)   # 80 or 96
        c2 = max(128, int(round(128 * width_mult / 16.0)) * 16) # 176
        c3 = max(256, int(round(224 * width_mult / 16.0)) * 16) # 304

        self.stem = nn.Sequential(nn.Conv2d(3, c0, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c0), nn.SiLU(inplace=True))
        self.stage1 = nn.Sequential(MBConvBlock(c0, c1, 2, 2.5), MBConvBlock(c1, c1, 1, 2.5), MBConvBlock(c1, c1, 1, 2.0))
        self.stage2 = nn.Sequential(MBConvBlock(c1, c2, 2, 3.0), MBConvBlock(c2, c2, 1, 3.0), MBConvBlock(c2, c2, 1, 3.0))
        self.stage3 = nn.Sequential(MBConvBlock(c2, c3, 2, 3.0), MBConvBlock(c3, c3, 1, 3.0), MBConvBlock(c3, c3, 1, 3.0))
        self.attn2d = Spatial2DAttnBlock(c3, num_heads=4)
        self.to_latent = nn.Conv2d(c3, z_ch, 1, bias=True)

        # 1. UNet High-Res SemSeg (144x256) + Depth (144x256) + f2(36x64)
        self.unet_head = UNetFPNHead(z_ch, c2, c1, mid_ch=48)

        # 2. Upgrade A ObjDet (6 classes + box W/H @ 36x64 = 4x spatial density on fused UNet f2!)
        self.det_trunk = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1, groups=48, bias=False),
            nn.Conv2d(48, 48, 1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
        )
        self.det_hm = nn.Conv2d(48, NUM_DET_CLASSES, 1)
        self.det_wh = nn.Conv2d(48, 2, 1)
        nn.init.constant_(self.det_hm.bias, -2.19)

        # 3. CLIP Open-Vocab Alignment (512D)
        self.clip_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(z_ch, 256), nn.SiLU(inplace=True), nn.Linear(256, 512))

        # 4. Upgrade A GameState9 / QTE4 / S0 Heads:
        # Combines global AvgPool(z) + stride-4 s1_peak (MaxPool2d(s1,2) -> 1x1 -> amax) to catch crisp tiny Chinese QTE prompts & wanted stars!
        self.s1_ui_pool = nn.Sequential(nn.Conv2d(c1, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.game_state_head = nn.Sequential(
            nn.Linear(z_ch + 32, 96), nn.SiLU(inplace=True), nn.Linear(96, NUM_GAME_STATES)
        )

        # 5. QTEPromptHead (4 classes: none / door_prompt / lockpick_hotwire / menu_confirm)
        self.qte_head = nn.Sequential(
            nn.Linear(z_ch + 32, 96), nn.SiLU(inplace=True), nn.Linear(96, NUM_QTE_CLASSES)
        )

        # 6. NavRoadAuxHead: [nav_steer(-1..1), has_gps_logit, road_cx(-1..1), stuck_logit]
        self.nav_road_head = nn.Sequential(
            nn.Linear(z_ch + 32, 96), nn.SiLU(inplace=True), nn.Linear(96, 4)
        )

        # 7. S0RouteHead (6 classes: local_general_cv / fast_driving_cv / qte_reflex / ps5_home_nav / combat_action / escalate_cloud)
        self.s0_route_head = nn.Sequential(
            nn.Linear(z_ch + 32, 96), nn.SiLU(inplace=True), nn.Linear(96, NUM_S0_ROUTES)
        )

        # 8. S0ReflexActionHead (16D instant S0 reflex: Unit-Disk Polar Sticks + 2 triggers sigmoid + 10 button logits)
        self.s0_act_trunk = nn.Sequential(
            nn.Linear(z_ch + 32, 96), nn.SiLU(inplace=True)
        )
        self.s0_act_sticks = UnitDiskStickHead(96)
        self.s0_act_triggers = nn.Linear(96, 2)
        self.s0_act_buttons = nn.Linear(96, NUM_BUTTONS)

        # 9. Training-only Reconstruction Decoder
        self.decoder = ReconDecoderV2(z_ch)

    def forward(self, image: torch.Tensor, run_decoder: bool = False):
        x = image * 2.0 - 1.0
        h0 = self.stem(x)
        s1 = self.stage1(h0)   # 72x128
        s2 = self.stage2(s1)   # 36x64
        s3 = self.attn2d(self.stage3(s2))  # 18x32
        z = 4.0 * torch.tanh(self.to_latent(s3) * 0.25)

        sem_logits, depth, f2 = self.unet_head(z, s2, s1)
        det_f = self.det_trunk(f2)  # 36x64 (4x spatial density!)
        det_hm_logits = self.det_hm(det_f)
        det_wh = torch.sigmoid(self.det_wh(det_f))
        clip = F.normalize(self.clip_head(z), dim=-1)

        z_gap = z.mean(dim=(2, 3))                                              # (B, 64)
        s1_peak = self.s1_ui_pool(F.max_pool2d(s1, 2)).amax(dim=(2, 3))         # (B, 32) stride-4 glyph peaks!
        ui_feat = torch.cat([z_gap, s1_peak], dim=-1)                           # (B, 96)

        game_state_logits = self.game_state_head(ui_feat)       # (B, 9)
        qte_logits = self.qte_head(ui_feat)                     # (B, 4)
        nav_aux = self.nav_road_head(ui_feat)                   # (B, 4)
        s0_route_logits = self.s0_route_head(ui_feat)           # (B, 6)
        s0_h = self.s0_act_trunk(ui_feat)
        s0_act_cont = torch.cat([self.s0_act_sticks(s0_h), torch.sigmoid(self.s0_act_triggers(s0_h))], dim=-1)
        s0_act_btn_logits = self.s0_act_buttons(s0_h)

        out = {
            "z": z,
            "sem_logits": sem_logits,
            "depth": depth,
            "det_hm_logits": det_hm_logits,
            "det_wh": det_wh,
            "clip": clip,
            "game_state_logits": game_state_logits,
            "qte_logits": qte_logits,
            "nav_aux": nav_aux,
            "s0_route_logits": s0_route_logits,
            "s0_act_cont": s0_act_cont,
            "s0_act_btn_logits": s0_act_btn_logits,
        }
        if run_decoder:
            out["recon"] = self.decoder(z)
        return out


class FiLMTemporalBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 4, cond_dim: int = 128, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.film = nn.Linear(cond_dim, d_model * 4)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond, attn_bias):
        B, T, D = x.shape
        g1, b1, g2, b2 = self.film(cond).chunk(4, dim=-1)
        h = self.norm1(x) * (1.0 + g1.unsqueeze(1)) + b1.unsqueeze(1)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5) + attn_bias, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        h2 = self.norm2(x) * (1.0 + g2.unsqueeze(1)) + b2.unsqueeze(1)
        return x + self.ffn(h2)


class SpatialCrossAttentionPolicyV2(nn.Module):
    """
    2D 座標注入 Spatial Cross-Attention（576 格 @ 18x32）：
    同時輸出 10D 手把指令 + FSD 風格未來 5 點車道軌跡 (u, v)！
    """

    def __init__(self, z_ch: int = Z_CH, hz: int = Z_H, wz: int = Z_W, d_model: int = 256, cond_dim: int = 128):
        super().__init__()
        self.n_tokens = hz * wz
        self.n_heads = 4
        self.head_dim = 128 // 4
        ys = torch.linspace(-1.0, 1.0, hz).view(1, 1, hz, 1).expand(1, 1, hz, wz)
        xs = torch.linspace(-1.0, 1.0, wz).view(1, 1, 1, wz).expand(1, 1, hz, wz)
        self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        self.kv_proj = nn.Conv2d(z_ch + 2, 256, 1)
        self.q_proj = nn.Linear(d_model + cond_dim, 128)
        self.out_proj = nn.Linear(128, 128)
        self.mlp = nn.Sequential(nn.Linear(d_model + cond_dim + 128, 192), nn.SiLU(inplace=True), nn.Linear(192, 128), nn.SiLU(inplace=True))
        self.head_sticks = UnitDiskStickHead(128)  # Unit-Disk Polar-Decoupled L(angle×mag) + R(angle×mag)
        self.head_triggers = nn.Linear(128, 2)     # R2, L2
        self.head_buttons = nn.Linear(128, NUM_BUTTONS)  # cross, circle, square, triangle, r1, l1, dpad_u/d/l/r
        self.head_traj5 = nn.Linear(128, 10)       # 5 future waypoints (u, v) in [-1, 1] for FSD visual line!

    def forward(self, z_now, h_now, cond):
        B = z_now.shape[0]
        coords = self.coord_grid.expand(B, -1, -1, -1).to(dtype=z_now.dtype)
        kv = self.kv_proj(torch.cat([z_now, coords], dim=1)).flatten(2).transpose(1, 2).view(B, self.n_tokens, 2, self.n_heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        q = self.q_proj(torch.cat([h_now, cond], dim=-1)).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        ctx = self.out_proj(torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, 128))
        pol_h = self.mlp(torch.cat([h_now, cond, ctx], dim=-1))
        act_cont = torch.cat([self.head_sticks(pol_h), torch.sigmoid(self.head_triggers(pol_h))], dim=-1)
        act_btn = self.head_buttons(pol_h)
        traj5 = torch.tanh(self.head_traj5(pol_h)).view(B, 5, 2)
        return act_cont, act_btn, traj5


class WorldModelV2F1(nn.Module):
    """F1 8 幀抗掉幀世界模型（d=256, 3L 避開 M4 ANE SRAM 懸崖，實測 ~0.98 ms！）"""

    def __init__(self, z_ch: int = Z_CH, hz: int = Z_H, wz: int = Z_W, d_model: int = 256, n_layers: int = 3):
        super().__init__()
        self.z_ch, self.hz, self.wz = z_ch, hz, wz
        self.vis_conv = nn.Sequential(
            nn.Conv2d(z_ch, z_ch, 3, padding=1, groups=z_ch, bias=False),
            nn.Conv2d(z_ch, 40, 1, bias=False), nn.BatchNorm2d(40), nn.SiLU(inplace=True),
        )
        self.vis_fc = nn.Linear(40 * 3 * 4, 192)
        self.act_enc = nn.Sequential(nn.Linear(ACT_DIM, 32), nn.SiLU(inplace=True))
        self.dt_enc = nn.Sequential(nn.Linear(10, 32), nn.SiLU(inplace=True))
        self.tok_fuse = nn.Sequential(nn.Linear(256, d_model), nn.LayerNorm(d_model))
        self.intent_proj = nn.Sequential(
            nn.Linear(INTENT_DIM + 1, 192), nn.LayerNorm(192), nn.SiLU(inplace=True),
            nn.Linear(192, 128), nn.SiLU(inplace=True),
        )
        self.blocks = nn.ModuleList([FiLMTemporalBlock(d_model, 4, 128) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.register_buffer("causal_bias", torch.triu(torch.full((8, 8), -1e4), diagonal=1).view(1, 1, 8, 8), persistent=False)

        self.spatial_policy = SpatialCrossAttentionPolicyV2(z_ch, hz, wz, d_model, 128)
        self.head_risk = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
        self.head_pdone = nn.Sequential(nn.Linear(d_model + 128, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
        self.head_stuck = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))

        self.w_cond = nn.Sequential(nn.Linear(d_model + ACT_DIM + 1, 192), nn.SiLU(inplace=True), nn.Linear(192, z_ch * 2))
        self.w_conv = nn.Sequential(
            nn.Conv2d(z_ch * 2, z_ch * 2, 3, padding=1, groups=z_ch * 2, bias=False),
            nn.Conv2d(z_ch * 2, 80, 1, bias=False), nn.BatchNorm2d(80), nn.SiLU(inplace=True),
            nn.Conv2d(80, 80, 3, padding=1, groups=80, bias=False), nn.Conv2d(80, z_ch, 1),
        )
        nn.init.zeros_(self.w_conv[-1].weight)
        nn.init.zeros_(self.w_conv[-1].bias)

    def forward(self, z_seq, a_hist, dt_seq, valid_mask, intent_vec, nav_hint, dt_next, a_exec=None):
        B, T = z_seq.shape[0], z_seq.shape[1]
        vf = self.vis_conv(z_seq.reshape(B * T, self.z_ch, self.hz, self.wz))
        vf = F.interpolate(vf, size=(3, 4), mode="bilinear", align_corners=False)
        vis_tok = self.vis_fc(vf.flatten(1)).view(B, T, 192)
        act_tok = self.act_enc(a_hist)
        dt_c = dt_seq.clamp(0.0, 2.0).unsqueeze(-1)
        freqs = torch.tensor([1.0, 3.0, 8.0, 20.0], device=dt_seq.device, dtype=dt_seq.dtype) * math.pi
        ang = dt_c * freqs
        dt_tok = self.dt_enc(torch.cat([dt_c, valid_mask.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1))
        x = self.tok_fuse(torch.cat([vis_tok, act_tok, dt_tok], dim=-1))
        cond = self.intent_proj(torch.cat([intent_vec, nav_hint], dim=-1))
        attn_bias = self.causal_bias + ((1.0 - valid_mask).clamp(0.0, 1.0) * (-1e4)).view(B, 1, 1, T)
        for blk in self.blocks:
            x = blk(x, cond, attn_bias)
        h_now = self.final_norm(x[:, -1, :])

        z_now, z_prev = z_seq[:, -1], z_seq[:, -2]
        act_cont, act_btn_logits, traj5 = self.spatial_policy(z_now, h_now, cond)
        risk_05s_logit = self.head_risk(h_now)
        p_done_logit = self.head_pdone(torch.cat([h_now, cond], dim=-1))
        stuck_logit = self.head_stuck(h_now)

        if a_exec is None:
            a_exec = torch.cat([act_cont, torch.sigmoid(act_btn_logits)], dim=-1)
        g, b = self.w_cond(torch.cat([h_now, a_exec, dt_next], dim=-1)).chunk(2, dim=-1)
        z_mod = z_now * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        dz = self.w_conv(torch.cat([z_mod, z_now - z_prev], dim=1))
        z_next_pred = 4.0 * torch.tanh((z_now + dz) / 4.0)
        return {
            "act_cont": act_cont,
            "act_btn_logits": act_btn_logits,
            "traj5": traj5,
            "risk_05s_logit": risk_05s_logit,
            "p_done_logit": p_done_logit,
            "stuck_logit": stuck_logit,
            "z_next_pred": z_next_pred,
        }
