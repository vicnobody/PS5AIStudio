#!/usr/bin/env python3
"""
V2.1 Option A Step 2 — TWO-STAGE VisionV2_1Unified Training (Dual >=30 dB Recon & Depth + Zero Task Interference!):
  - Stage A (Pure Vision & Geometry, 12 Epochs x 44k samples/ep, uniform domain-balanced sampling):
      * Recon (144x256 via DualScaleReconDecoder144): 30*MSE + 5*L1 + 2*MSGrad -> Targets >= 30.0 dB!
      * Depth (144x256 vs DepthAnythingV2-Large): 30*MSE + 5*L1 + 3*MSGrad(4 scales) -> Targets >= 30.0 dB!
      * SemSeg (144x256): 2.0*CE (decoupled neck!)
      * ObjDet (36x64): True CenterNet Penalty-Reduced Focal Loss normalized by num_pos on active classes 0..2 + WH L1!
      * CLIP (512D): 2.0*(1 - cos)
      * WMRecon (64x18x32 -> 288x512 on detached z_wm) + Temporal Consistency ONLY on z_wm (never blurs Recon/Depth!)
      * Auto-exports live visual validation strip (`val_preview_epXX.jpg`) every 2 epochs for human/agent eye-QA!
  - Stage B (Downstream Heads, 5 Epochs x 36k balanced samples/ep, Stage-A backbone & Depth/Sem/Recon FROZEN!):
      * Trains GameState13 (per-class pos_weight Focal BCE + Dropout 0.30), QTE4 (has_qte_lbl Focal CE),
        NavRoad4 (strictly masked by has_nav_lbl / has_road / has_stuck_lbl!), S0Route6 (label_smoothing=0.1),
        and S0Reflex16D (FP32 polar_stick_loss + weighted 10-button BCE)!
      * ZERO degradation of Stage A's >= 30 dB Recon & >= 30 dB Depth!
"""
import argparse, json, os, time, cv2, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from models_v2_1_30db import (
    IMG_H, IMG_W, SEM_H, SEM_W, DET_H, DET_W, NUM_DET_CLASSES, NUM_SEM_CLASSES, NUM_GAME_STATES,
    VisionV2_1Unified,
)


class V21VisionPairDataset(Dataset):
    def __init__(self, cache_dir: str, split: int = 0):
        meta = dict(np.load(os.path.join(cache_dir, "v2_meta.npz")))
        total_n = int(meta["total_n"])
        self.frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        self.sem = np.memmap(os.path.join(cache_dir, "teacher_sem_144x256.u8"), dtype=np.uint8, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.dep = np.memmap(os.path.join(cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.hm = np.memmap(os.path.join(cache_dir, "teacher_det_hm_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, NUM_DET_CLASSES, DET_H, DET_W))
        self.wh = np.memmap(os.path.join(cache_dir, "teacher_det_wh_36x64.f16"), dtype=np.float16, mode="r", shape=(total_n, 2, DET_H, DET_W))
        self.clip = np.memmap(os.path.join(cache_dir, "teacher_clip_512.f16"), dtype=np.float16, mode="r", shape=(total_n, 512))
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)
        self.has_road = np.fromfile(os.path.join(cache_dir, "teacher_has_road.u8"), dtype=np.uint8)

        self.ep_id = meta["ep_id"]
        self.split_id = meta["split_id"]
        self.domain = meta["domain_id"]
        self.state13 = meta["game_state13"]
        self.qte = meta["qte_cls"]
        self.nav = meta["nav_hint"]
        self.has_gps = meta["has_gps"]
        self.stuck = meta["stuck_flag"]
        self.has_nav_lbl = meta["has_nav_lbl"]
        self.has_stuck_lbl = meta["has_stuck_lbl"]
        self.s0_route = meta["s0_route"]
        self.s0_act16 = meta["s0_act16"]
        self.s0_act_valid = meta["s0_act_valid"]
        self.idxs = np.where(self.split_id == split)[0]
        self.split = split

    def make_stageA_weights(self):
        """Clean domain-balanced weights for Stage A (NO 10x menu oversampling that hurts Recon/Depth!)."""
        w = np.ones((len(self.idxs),), dtype=np.float64)
        for k, idx in enumerate(self.idxs):
            if self.domain[idx] == 1: w[k] = 0.65
            elif self.domain[idx] == 2: w[k] = 0.90
        return torch.from_numpy(w)

    def make_stageB_weights(self):
        """Rare-state / QTE / S0 balanced weights strictly for Stage B frozen-backbone heads!"""
        w = np.ones((len(self.idxs),), dtype=np.float64)
        for k, idx in enumerate(self.idxs):
            if self.domain[idx] == 1: w[k] = 0.15  # mostly PS5 + Bonus for State13/QTE/S0!
            if self.state13[idx, 0] == 1 or self.state13[idx, 1] == 1: w[k] = max(w[k], 4.0)
            if self.domain[idx] == 0 and self.qte[idx] > 0: w[k] = max(w[k], 8.0)  # QA fix: only oversample domain 0 QTE!
            if self.state13[idx, 5] == 1 or self.state13[idx, 6] == 1 or self.state13[idx, 8] == 1: w[k] = max(w[k], 10.0)
            if self.state13[idx, 9] == 1 or self.state13[idx, 10] == 1 or self.state13[idx, 11] == 1: w[k] = max(w[k], 7.0)
            if self.has_stuck_lbl[idx] == 1 and self.stuck[idx] == 1: w[k] = max(w[k], 6.0)
        return torch.from_numpy(w)

    def compute_state13_pos_weight(self):
        m = np.isin(self.domain[self.idxs], [0, 2])
        st = self.state13[self.idxs][m]
        pos = np.maximum(st.sum(axis=0), 1.0)
        neg = np.maximum(len(st) - pos, 1.0)
        return torch.from_numpy(np.clip(neg / pos, 1.0, 15.0).astype(np.float32))

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        i = int(self.idxs[k])
        dt = int(np.random.choice([1, 2])) if self.split == 0 else 1
        # QA FIX: enforce BOTH ep_id AND split_id match (zero split-boundary leakage!)
        j = i + dt if (i + dt < len(self.ep_id) and self.ep_id[i + dt] == self.ep_id[i] and self.split_id[i + dt] == self.split_id[i]) else i

        x1 = torch.from_numpy(np.array(self.frames[i])).permute(2, 0, 1).contiguous().float().div_(255.0)
        x2 = torch.from_numpy(np.array(self.frames[j])).permute(2, 0, 1).contiguous().float().div_(255.0)
        if self.split == 0 and np.random.rand() < 0.20:
            gain = float(np.random.uniform(0.90, 1.10))
            bias = float(np.random.uniform(-0.03, 0.03))
            x1 = (x1 * gain + bias).clamp(0.0, 1.0)
            x2 = (x2 * gain + bias).clamp(0.0, 1.0)

        return {
            "x1": x1, "x2": x2,
            "sem": torch.from_numpy(np.array(self.sem[i])).long(),
            "dep": torch.from_numpy(np.array(self.dep[i], dtype=np.float32)).unsqueeze(0),
            "hm": torch.from_numpy(np.array(self.hm[i], dtype=np.float32)),
            "wh": torch.from_numpy(np.array(self.wh[i], dtype=np.float32)),
            "clip": torch.from_numpy(np.array(self.clip[i], dtype=np.float32)),
            "state13": torch.from_numpy(self.state13[i].astype(np.float32)),
            "qte": torch.tensor(int(self.qte[i]), dtype=torch.long),
            "nav_target": torch.tensor([float(self.nav[i]), float(self.has_gps[i]), float(self.road_cx[i]), float(self.stuck[i])], dtype=torch.float32),
            "has_state_lbl": torch.tensor(1.0 if self.domain[i] in (0, 2) else 0.0, dtype=torch.float32),
            "has_qte_lbl": torch.tensor(1.0 if self.domain[i] == 0 else 0.0, dtype=torch.float32),
            "has_nav_lbl": torch.tensor(float(self.has_nav_lbl[i]), dtype=torch.float32),
            "has_road": torch.tensor(float(self.has_road[i]), dtype=torch.float32),
            "has_stuck_lbl": torch.tensor(float(self.has_stuck_lbl[i]), dtype=torch.float32),
            "s0_route": torch.tensor(max(0, int(self.s0_route[i])), dtype=torch.long),
            "s0_route_valid": torch.tensor(1.0 if int(self.s0_route[i]) >= 0 else 0.0, dtype=torch.float32),
            "s0_act16": torch.from_numpy(self.s0_act16[i].astype(np.float32)),
            "s0_act_valid": torch.tensor(float(self.s0_act_valid[i]), dtype=torch.float32),
        }


def ms_grad_loss(pred: torch.Tensor, gt: torch.Tensor, scales: int = 4) -> torch.Tensor:
    tot = 0.0
    p, g = pred, gt
    for _ in range(scales):
        tot = tot + ((p[:, :, :, 1:] - p[:, :, :, :-1]) - (g[:, :, :, 1:] - g[:, :, :, :-1])).abs().mean() \
                  + ((p[:, :, 1:, :] - p[:, :, :-1, :]) - (g[:, :, 1:, :] - g[:, :, :-1, :])).abs().mean()
        p = F.avg_pool2d(p, 2); g = F.avg_pool2d(g, 2)
    return tot / scales


def centernet_focal_loss(logits: torch.Tensor, gt_hm: torch.Tensor) -> torch.Tensor:
    """True CenterNet penalty-reduced focal loss on active classes 0..2, normalized by num_pos!"""
    logits = logits[:, :3].float()
    gt = gt_hm[:, :3].float()
    pred = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos_inds = (gt >= 0.99).float()
    neg_inds = (gt < 0.99).float()
    neg_weights = torch.pow(1.0 - gt, 4.0)
    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_inds
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_inds
    num_pos = pos_inds.sum().clamp_min(1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def polar_stick_loss_fp32(pred_xy: torch.Tensor, gt_xy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p, g, m = pred_xy.float(), gt_xy.float(), mask.float()
    l_xy = (F.smooth_l1_loss(p, g, reduction="none").mean(dim=-1) * m).sum() / m.sum().clamp_min(1.0)
    pm = torch.sqrt((p * p).sum(dim=-1) + 1e-6)
    gm = torch.sqrt((g * g).sum(dim=-1) + 1e-6).clamp(max=1.0)
    l_mag = (F.smooth_l1_loss(pm, gm, reduction="none") * m).sum() / m.sum().clamp_min(1.0)
    act = (gm > 0.12).float() * m
    cos = (p * g).sum(dim=-1) / (pm * gm + 1e-5)
    l_ang = ((1.0 - cos) * act).sum() / act.sum().clamp_min(1.0)
    return l_xy + 0.5 * l_mag + 0.35 * l_ang


def compute_stageA_loss(model, batch, amp_dtype, device_type):
    x1, x2 = batch["x1"], batch["x2"]
    x144 = F.interpolate(x1, size=(SEM_H, SEM_W), mode="area")
    half_b = max(1, x1.shape[0] // 2)
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        o1 = model(x1, run_decoder=True)
        with torch.no_grad():
            o2 = model(x2[:half_b], run_decoder=False)
    # Compute all geometric & PSNR losses in FP32 for exact precision!
    rec = o1["recon"].float()
    dep = o1["depth"].float()
    x144_f = x144.float()
    gt_d = batch["dep"].float()
    wm_rec = o1["wm_recon"].float()

    # Mask out flat 2D Menus (state13[:,0]) & Full 2D Maps (state13[:,1]) from Depth supervision!
    # DepthAnythingV2-Large hallucinates arbitrary gradients on 2D UI menus/maps; masking prevents tail-loss poisoning!
    st = batch["state13"].float()
    is_ui_2d = ((st[:, 0] > 0.5) | (st[:, 1] > 0.5)) & (batch["has_state_lbl"] > 0.5)
    dep_valid = (~is_ui_2d).float()  # (B,) 1.0 on real 3D scenes, 0.0 on 2D menus/maps

    # Per-frame MSE + Log-PSNR + Hardest-25% Tail Penalty (forces EVERY frame >= 30 dB!)
    rec_mse_b = ((rec - x144_f) ** 2).mean(dim=(1, 2, 3))
    dep_mse_b = ((dep - gt_d) ** 2).mean(dim=(1, 2, 3))
    k_hard = max(1, rec_mse_b.shape[0] // 4)
    rec_hard_mse = torch.topk(rec_mse_b, k_hard).values.mean()

    # Masked 3D-scene depth losses (mean + hardest-25% of 3D scenes + per-frame Log-PSNR + L1 + 4-scale Grad)
    dep_valid_sum = dep_valid.sum().clamp_min(1.0)
    dep_mse_3d = (dep_mse_b * dep_valid).sum() / dep_valid_sum
    dep_mse_for_topk = dep_mse_b * dep_valid  # 0 on 2D UI so topk ONLY picks hardest real 3D scenes!
    dep_hard_mse = torch.topk(dep_mse_for_topk, k_hard).values.mean()
    dep_l1_b = (dep - gt_d).abs().mean(dim=(1, 2, 3))
    dep_l1_3d = (dep_l1_b * dep_valid).sum() / dep_valid_sum
    # Soft 0.05 weight on UI frames only to keep output bounded, 1.0 on 3D frames
    dep_w4 = dep_valid.view(-1, 1, 1, 1).clamp_min(0.05)

    # Safe shifted log10(mse + 2.5e-4) saturates cleanly above ~36 dB -> ZERO gradient explosion at 40+ dB!
    l_rec_db = 0.35 * (torch.log10(rec_mse_b + 2.5e-4) + 3.6).mean()
    l_dep_db = 1.00 * ((torch.log10(dep_mse_b + 2.5e-4) + 3.6) * dep_valid).sum() / dep_valid_sum

    l_rec = 25.0 * rec_mse_b.mean() + 30.0 * rec_hard_mse + 5.0 * F.l1_loss(rec, x144_f) + 2.5 * ms_grad_loss(rec, x144_f, 3) + l_rec_db
    l_dep = 70.0 * dep_mse_3d + 85.0 * dep_hard_mse + 14.0 * dep_l1_3d + 7.0 * ms_grad_loss(dep * dep_w4, gt_d * dep_w4, 4) + l_dep_db
    l_sem = 2.0 * F.cross_entropy(o1["sem_logits"].float(), batch["sem"])
    l_hm = 0.6 * centernet_focal_loss(o1["det_hm_logits"], batch["hm"])
    pos_m = (batch["hm"][:, :3].max(dim=1, keepdim=True).values >= 0.99).float()
    l_wh = 1.0 * ((F.l1_loss(o1["det_wh"].float(), batch["wh"].float(), reduction="none") * pos_m).sum() / pos_m.sum().clamp_min(1.0))
    l_clip = 2.0 * (1.0 - (o1["clip"].float() * batch["clip"].float()).sum(dim=-1)).mean()
    # Un-detached z_wm Recon @ 144x256 -> forces z_wm (64x18x32) to stay sharp ~25+ dB for WorldModel!
    l_wm_rec = 12.0 * F.mse_loss(wm_rec, x144_f) + 2.5 * F.l1_loss(wm_rec, x144_f)

    # Temporal consistency ONLY on z_wm (half-batch -> 2x faster forward!)
    im_diff = (x1[:half_b] - x2[:half_b]).abs().mean(dim=(1, 2, 3))
    tw = torch.exp(-im_diff * 12.0)
    l_temp = 0.25 * ((o1["z_wm"][:half_b].float() - o2["z_wm"].float()).abs().mean(dim=(1, 2, 3)) * tw).mean()

    loss = l_rec + l_dep + l_sem + l_hm + l_wh + l_clip + l_wm_rec + l_temp
    rec_mse_pf = ((rec.clamp(0, 1) - x144_f) ** 2).mean(dim=(1, 2, 3)).detach().cpu().numpy()
    dep_mse_pf = ((dep.clamp(0, 1) - gt_d) ** 2).mean(dim=(1, 2, 3)).detach().cpu().numpy()
    wm_mse_pf = ((wm_rec.clamp(0, 1) - x144_f) ** 2).mean(dim=(1, 2, 3)).detach().cpu().numpy()
    dep_valid_np = dep_valid.detach().cpu().numpy()
    return loss, {
        "loss": float(loss.item()), "rec_mse": float(rec_mse_pf.mean()), "dep_mse": float(dep_mse_pf.mean()),
        "rec_mse_pf": rec_mse_pf, "dep_mse_pf": dep_mse_pf, "wm_mse_pf": wm_mse_pf, "dep_valid_pf": dep_valid_np,
        "sem": float(l_sem.item()), "hm": float(l_hm.item()), "clip": float(l_clip.item()),
    }, o1


def compute_stageB_loss(model, batch, pos_w_state, amp_dtype, device_type):
    x1 = batch["x1"]
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        o1 = model(x1, run_decoder=False)

    st_m = batch["has_state_lbl"]
    bce_st = F.binary_cross_entropy_with_logits(o1["game_state_logits"].float(), batch["state13"].float(), pos_weight=pos_w_state, reduction="none")
    l_state = (bce_st.mean(dim=-1) * st_m).sum() / st_m.sum().clamp_min(1.0)

    qte_m = batch["has_qte_lbl"]
    l_q_raw = F.cross_entropy(o1["qte_logits"].float(), batch["qte"], reduction="none")
    l_qte = ((((1.0 - torch.exp(-l_q_raw)) ** 2.0) * l_q_raw) * qte_m).sum() / qte_m.sum().clamp_min(1.0)

    r_m = batch["s0_route_valid"]
    l_sr = F.cross_entropy(o1["s0_route_logits"].float(), batch["s0_route"], reduction="none", label_smoothing=0.1)
    l_s0r = (l_sr * r_m).sum() / r_m.sum().clamp_min(1.0)

    a_m = batch["s0_act_valid"]
    l_s0a = polar_stick_loss_fp32(o1["s0_act_cont"][:, 0:2], batch["s0_act16"][:, 0:2], a_m) \
          + 0.5 * polar_stick_loss_fp32(o1["s0_act_cont"][:, 2:4], batch["s0_act16"][:, 2:4], a_m) \
          + (F.smooth_l1_loss(o1["s0_act_cont"][:, 4:6].float(), batch["s0_act16"][:, 4:6].float(), reduction="none").mean(dim=-1) * a_m).sum() / a_m.sum().clamp_min(1.0) \
          + 0.5 * (F.binary_cross_entropy_with_logits(o1["s0_act_btn_logits"].float(), batch["s0_act16"][:, 6:16].float(), reduction="none").mean(dim=-1) * a_m).sum() / a_m.sum().clamp_min(1.0)

    nt, na = batch["nav_target"].float(), o1["nav_aux"].float()
    nm, rm, stm = batch["has_nav_lbl"], batch["has_road"], batch["has_stuck_lbl"]
    l_nav = ((F.smooth_l1_loss(torch.tanh(na[:, 0]), nt[:, 0], reduction="none") + F.binary_cross_entropy_with_logits(na[:, 1], nt[:, 1], reduction="none")) * nm).sum() / nm.sum().clamp_min(1.0) \
          + 1.5 * (F.smooth_l1_loss(torch.tanh(na[:, 2]), nt[:, 2], reduction="none") * rm).sum() / rm.sum().clamp_min(1.0) \
          + (F.binary_cross_entropy_with_logits(na[:, 3], nt[:, 3], pos_weight=torch.tensor(8.0, device=na.device), reduction="none") * stm).sum() / stm.sum().clamp_min(1.0)

    loss = 1.5 * l_state + 1.5 * l_qte + 0.6 * l_s0r + 1.0 * l_s0a + 1.0 * l_nav
    return loss, {"loss": float(loss.item()), "state": float(l_state.item()), "qte": float(l_qte.item()), "s0r": float(l_s0r.item()), "nav": float(l_nav.item())}


@torch.no_grad()
def save_val_visual_strip(model, ds_va, device, amp_dtype, out_path, rec_db, dep_db, worst_idxs=None):
    """Saves 6-scene visual validation strip (4 diverse + 2 WORST-PSNR hard frames) with per-frame dB overlays!"""
    PAL = np.array([[80,80,90],[235,190,110],[130,80,145],[220,95,35],[105,115,130],[70,165,85],[210,180,40],[60,55,235]], dtype=np.uint8)
    picks = [(int(i), f"Val#{int(i)}") for i in np.linspace(10, len(ds_va) - 10, 4, dtype=int)]
    if worst_idxs:
        for wi in worst_idxs[:2]:
            picks.append((int(wi), f"HARD#{int(wi)}"))
    CW, CH = 280, 158
    cols = ["Input 144x256", f"V2.1 Recon (Avg {rec_db:.1f}dB)", "5x Recon Error", "Teacher Depth-Large", f"V2.1 Depth (Avg {dep_db:.1f}dB)", "V2.1 SemSeg 144x256"]
    canvas = np.full((34 + len(picks) * CH, len(cols) * CW, 3), 18, dtype=np.uint8)
    for ci, t in enumerate(cols): cv2.putText(canvas, t, (ci * CW + 6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (235, 245, 255), 1, cv2.LINE_AA)
    model.eval()
    for ri, (idx, tag) in enumerate(picks):
        item = ds_va[int(idx)]
        x = item["x1"].unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            o = model(x, run_decoder=True)
        x144 = F.interpolate(x, size=(SEM_H, SEM_W), mode="area")[0].permute(1, 2, 0).cpu().numpy()
        rec = o["recon"][0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        gt_d = item["dep"][0].numpy()
        pr_d = o["depth"][0, 0].float().clamp(0, 1).cpu().numpy()
        sem = o["sem_logits"][0].argmax(dim=0).cpu().numpy()
        r_db = float(-10.0 * np.log10(max(1e-8, float(np.mean((rec - x144) ** 2)))))
        d_db = float(-10.0 * np.log10(max(1e-8, float(np.mean((pr_d - gt_d) ** 2)))))
        err_rgb = np.clip(np.abs(rec - x144) * 5.0, 0.0, 1.0)
        c0 = cv2.resize(cv2.cvtColor((x144 * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (CW, CH))
        c1 = cv2.resize(cv2.cvtColor((rec * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (CW, CH))
        c2 = cv2.resize(cv2.applyColorMap((err_rgb.mean(axis=2) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), (CW, CH))
        c3 = cv2.resize(cv2.applyColorMap((gt_d * 255).astype(np.uint8), cv2.COLORMAP_TURBO), (CW, CH))
        c4 = cv2.resize(cv2.applyColorMap((pr_d * 255).astype(np.uint8), cv2.COLORMAP_TURBO), (CW, CH))
        c5 = cv2.addWeighted(c0, 0.30, cv2.resize(PAL[sem], (CW, CH), interpolation=cv2.INTER_NEAREST), 0.70, 0)
        cv2.putText(c0, tag, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(c1, f"{r_db:.1f} dB", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 255, 120) if r_db >= 30.0 else (80, 120, 255), 1, cv2.LINE_AA)
        cv2.putText(c4, f"{d_db:.1f} dB", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 255, 120) if d_db >= 30.0 else (80, 120, 255), 1, cv2.LINE_AA)
        y0 = 34 + ri * CH
        for ci, cell in enumerate([c0, c1, c2, c3, c4, c5]): canvas[y0:y0+CH, ci*CW:(ci+1)*CW] = cell
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="./v21_cache")
    ap.add_argument("--out-dir", default="./v21_checkpoints")
    ap.add_argument("--stageA-epochs", type=int, default=12)
    ap.add_argument("--stageB-epochs", type=int, default=5)
    ap.add_argument("--stageA-samples", type=int, default=44000)
    ap.add_argument("--stageB-samples", type=int, default=36000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume-stageA", type=str, default="")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    ds_tr = V21VisionPairDataset(args.cache_dir, split=0)
    ds_va = V21VisionPairDataset(args.cache_dir, split=1)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0))

    model = VisionV2_1Unified(pretrained=(not bool(args.resume_stageA))).to(device)
    best_scoreA = -1e9
    histA = []
    resumed = False
    if args.resume_stageA and os.path.exists(args.resume_stageA):
        ck0 = torch.load(args.resume_stageA, map_location=device, weights_only=False)
        model.load_state_dict(ck0["model"], strict=True)
        best_scoreA = float(ck0.get("metrics", {}).get("scoreA", -1e9))
        resumed = True
        print(f"[Step2 V2.2 RESUME] Loaded clean Ep {ck0.get('epoch')} ({args.resume_stageA}) | best_scoreA={best_scoreA:.2f} | metrics={ck0.get('metrics')}", flush=True)
    print(f"[Step2 V2.2 ConvNeXt-Femto Pretrained] Deploy params={sum(p.numel() for n,p in model.named_parameters() if not n.startswith(('decoder.','wm_decoder.')))/1e6:.2f}M | Total={sum(p.numel() for p in model.parameters())/1e6:.2f}M | train={len(ds_tr):,} val={len(ds_va):,}", flush=True)

    # ===== STAGE A: PURE VISION & GEOMETRY (PRETRAINED CONVNEXT-FEMTO + SAFE BOUNDED LOG-PSNR!) =====
    stageA_epochs = args.stageA_epochs
    samp_A = WeightedRandomSampler(ds_tr.make_stageA_weights(), num_samples=min(len(ds_tr), args.stageA_samples), replacement=True)
    dl_trA = DataLoader(ds_tr, batch_size=args.batch_size, sampler=samp_A, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0), drop_last=True)
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    lr_scale = 0.55 if resumed else 1.0
    lr_head = 1.4e-3 * lr_scale * ((args.batch_size / 48.0) ** 0.5)
    lr_bb = 3.8e-4 * lr_scale * ((args.batch_size / 48.0) ** 0.5)
    optA = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_bb, "weight_decay": 1e-2},
        {"params": hd_params, "lr": lr_head, "weight_decay": 1e-4},
    ])
    schA = torch.optim.lr_scheduler.CosineAnnealingLR(optA, T_max=stageA_epochs, eta_min=2e-5)

    global_step = 0
    warmup_steps = 150 if resumed else 300
    for ep in range(1, stageA_epochs + 1):
        t0 = time.time()
        model.train()
        tr_l = []
        for batch in dl_trA:
            global_step += 1
            if global_step <= warmup_steps:
                w_scale = 0.15 + 0.85 * (global_step / warmup_steps)
                optA.param_groups[0]["lr"] = lr_bb * w_scale
                optA.param_groups[1]["lr"] = lr_head * w_scale
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optA.zero_grad(set_to_none=True)
            loss, lg, _ = compute_stageA_loss(model, b, amp_dtype, device.type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optA.step()
            tr_l.append(lg["loss"])
        schA.step()

        model.eval()
        va_rec_pf, va_dep_pf, va_wm_pf, va_dv_pf, va_l, va_clip = [], [], [], [], [], []
        inter = np.zeros(NUM_SEM_CLASSES, dtype=np.int64); union = np.zeros(NUM_SEM_CLASSES, dtype=np.int64)
        with torch.no_grad():
            for batch in dl_va:
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                _, lg, o1 = compute_stageA_loss(model, b, amp_dtype, device.type)
                va_l.append(lg["loss"]); va_rec_pf.append(lg["rec_mse_pf"]); va_dep_pf.append(lg["dep_mse_pf"])
                va_wm_pf.append(lg["wm_mse_pf"]); va_dv_pf.append(lg["dep_valid_pf"])
                va_clip.append(1.0 - lg["clip"] / 2.0)
                sp = o1["sem_logits"].argmax(dim=1).cpu().numpy(); sg = batch["sem"].numpy()
                for c in range(NUM_SEM_CLASSES):
                    inter[c] += int(((sp == c) & (sg == c)).sum()); union[c] += int(((sp == c) | (sg == c)).sum())
        rec_mse_all = np.concatenate(va_rec_pf)
        dep_mse_all = np.concatenate(va_dep_pf)
        wm_mse_all = np.concatenate(va_wm_pf)
        dv_all = np.concatenate(va_dv_pf) > 0.5
        rec_psnr_all = -10.0 * np.log10(np.maximum(rec_mse_all, 1e-8))
        dep_psnr_all = -10.0 * np.log10(np.maximum(dep_mse_all, 1e-8))
        dep_mse_3d = dep_mse_all[dv_all] if dv_all.any() else dep_mse_all
        dep_psnr_3d = dep_psnr_all[dv_all] if dv_all.any() else dep_psnr_all
        rec_db = round(float(-10.0 * np.log10(max(1e-8, float(rec_mse_all.mean())))), 2)
        dep_db = round(float(-10.0 * np.log10(max(1e-8, float(dep_mse_3d.mean())))), 2)
        dep_all_db = round(float(-10.0 * np.log10(max(1e-8, float(dep_mse_all.mean())))), 2)
        wm_db = round(float(-10.0 * np.log10(max(1e-8, float(wm_mse_all.mean())))), 2)
        rec_p10 = round(float(np.percentile(rec_psnr_all, 10)), 2)
        rec_min = round(float(rec_psnr_all.min()), 2)
        rec_pct30 = round(float((rec_psnr_all >= 30.0).mean() * 100.0), 1)
        dep_p10 = round(float(np.percentile(dep_psnr_3d, 10)), 2)
        dep_min = round(float(dep_psnr_3d.min()), 2)
        dep_pct30 = round(float((dep_psnr_3d >= 30.0).mean() * 100.0), 1)
        worst_idxs = np.argsort(rec_psnr_all)[:2].tolist()
        miou = round(float(np.mean([inter[c] / union[c] for c in range(NUM_SEM_CLASSES) if union[c] > 0])), 4)
        clip_c = round(float(np.mean(va_clip)), 4)
        scoreA = rec_db + 1.5 * dep_db + 0.5 * (rec_p10 + dep_p10) + 0.3 * wm_db + 25.0 * miou
        row = {
            "stage": "A", "epoch": ep, "sec": round(time.time() - t0, 1), "train_loss": round(float(np.mean(tr_l)), 4),
            "val_loss": round(float(np.mean(va_l)), 4),
            "val_recon_psnr_db": rec_db, "val_recon_p10_db": rec_p10, "val_recon_min_db": rec_min, "val_recon_pct30": rec_pct30,
            "val_depth_psnr_db": dep_db, "val_depth_all_psnr_db": dep_all_db, "val_depth_p10_db": dep_p10, "val_depth_min_db": dep_min, "val_depth_pct30": dep_pct30,
            "val_wm_recon_psnr_db": wm_db, "val_sem_mIoU": miou, "val_clip_cos": clip_c, "scoreA": round(scoreA, 3),
        }
        histA.append(row)
        print(f"[StageA Ep {ep:02d}/{stageA_epochs} ({row['sec']}s)] tr={row['train_loss']:.3f} val={row['val_loss']:.3f} | Recon={rec_db:.2f}dB (p10={rec_p10:.1f} min={rec_min:.1f} >=30:{rec_pct30:.0f}%) | Depth3D={dep_db:.2f}dB (p10={dep_p10:.1f} >=30:{dep_pct30:.0f}% all={dep_all_db:.1f}) | WMRec={wm_db:.1f}dB | Sem={miou*100:.1f}% | CLIP={clip_c:.3f}", flush=True)
        if scoreA > best_scoreA:
            best_scoreA = scoreA
            torch.save({"model": model.state_dict(), "epoch": ep, "metrics": row}, os.path.join(args.out_dir, "vision_v21_stageA_best.pt"))
        if ep in (1, 2, 4, 6, 8, 10, 12, stageA_epochs):
            save_val_visual_strip(model, ds_va, device, amp_dtype, os.path.join(args.out_dir, f"val_preview_stageA_ep{ep:02d}.jpg"), rec_db, dep_db, worst_idxs=worst_idxs)
        with open(os.path.join(args.out_dir, "history_vision_v21.json"), "w") as f:
            json.dump({"stageA": histA}, f, indent=2)

    # ===== STAGE B: FROZEN BACKBONE DOWNSTREAM HEADS (ZERO CORRUPTION OF >=30 dB RECON & DEPTH!) =====
    ckA = torch.load(os.path.join(args.out_dir, "vision_v21_stageA_best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckA["model"], strict=True)
    print(f"\n[StageB] Loaded best StageA (Ep {ckA['epoch']} | Recon={ckA['metrics']['val_recon_psnr_db']}dB Depth={ckA['metrics']['val_depth_psnr_db']}dB). Freezing visual backbone...", flush=True)

    stageB_prefixes = ("s1_ui_pool.", "game_state_head.", "qte_head.", "nav_road_head.", "s0_route_head.", "s0_act_")
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith(stageB_prefixes)
    trainable_B = [p for p in model.parameters() if p.requires_grad]
    print(f"[StageB] Trainable head params = {sum(p.numel() for p in trainable_B)/1e3:.1f}K (backbone 100% frozen!)", flush=True)

    samp_B = WeightedRandomSampler(ds_tr.make_stageB_weights(), num_samples=min(len(ds_tr), args.stageB_samples), replacement=True)
    dl_trB = DataLoader(ds_tr, batch_size=args.batch_size, sampler=samp_B, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0), drop_last=True)
    pos_w_state = ds_tr.compute_state13_pos_weight().to(device)
    optB = torch.optim.AdamW(trainable_B, lr=1.5e-3, weight_decay=5e-3)
    schB = torch.optim.lr_scheduler.CosineAnnealingLR(optB, T_max=args.stageB_epochs, eta_min=1e-4)

    best_valB = 1e9
    histB = []
    for ep in range(1, args.stageB_epochs + 1):
        t0 = time.time()
        model.eval()  # Keep frozen backbone BatchNorm stats LOCKED so StageA Recon/Depth NEVER shift!
        for nm, mod in model.named_modules():
            if nm.startswith(stageB_prefixes):
                mod.train()
        tr_l = []
        for batch in dl_trB:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optB.zero_grad(set_to_none=True)
            loss, lg = compute_stageB_loss(model, b, pos_w_state, amp_dtype, device.type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_B, 2.0)
            optB.step()
            tr_l.append(lg["loss"])
        schB.step()

        model.eval()
        va_logs = []
        with torch.no_grad():
            for batch in dl_va:
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                _, lg = compute_stageB_loss(model, b, pos_w_state, amp_dtype, device.type)
                va_logs.append(lg)
        vm = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        row = {"stage": "B", "epoch": ep, "sec": round(time.time() - t0, 1), "train_loss": round(float(np.mean(tr_l)), 4), "val": vm}
        histB.append(row)
        print(f"[StageB Ep {ep:02d}/{args.stageB_epochs} ({row['sec']}s)] tr={row['train_loss']:.4f} | val={vm['loss']:.4f} (state={vm['state']:.3f} qte={vm['qte']:.3f} s0r={vm['s0r']:.3f} nav={vm['nav']:.3f})", flush=True)
        if vm["loss"] < best_valB:
            best_valB = vm["loss"]
            torch.save({"model": model.state_dict(), "stageA_metrics": ckA["metrics"], "stageB_epoch": ep, "stageB_val": vm}, os.path.join(args.out_dir, "vision_v21_best.pt"))

    with open(os.path.join(args.out_dir, "history_vision_v21.json"), "w") as f:
        json.dump({"stageA": histA, "stageB": histB}, f, indent=2)
    print(f"[Step2 V2.1] DONE! Best combined model -> {os.path.join(args.out_dir, 'vision_v21_best.pt')}", flush=True)


if __name__ == "__main__":
    main()
