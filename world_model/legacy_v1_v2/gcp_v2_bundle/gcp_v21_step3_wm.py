#!/usr/bin/env python3
"""
V2.1 Option A Step 3 — 100% LEAK-FREE Causal `WorldModelV2_1` Training (ALL QA Auditor Fixes Applied!):
  1. ZERO leakage in `intent_vec`: NEVER reads `risk05[i]` or instantaneous `act16[i]`! Uses ONLY exogenous `nav_hint` / high-level mode + 50% null-intent dropout!
  2. STRICTLY CAUSAL `a_hist`: `[act16[j-1] for j in full_idxs]` (zeroed at episode start) predicting `a_target = act16[i]` (matches real live runtime!).
  3. Enforces BOTH `ep_id` AND `split_id` equality across the entire sequence window (zero split-boundary crossings!).
  4. Visually-Grounded `WorldModelV2_1`: `head_risk` & `head_stuck` see 576-cell Spatial Cross-Attn + Looming Optical Motion (`z_now - z_prev`)!
  5. Strict domain masking: `l_risk` & `l_stuck` masked by `has_risk_lbl (domain==0)`; `l_btn` weighted by per-button `pos_weight (1..15)` + `has_buttons`; `straight_mask` uses UNMASKED `nav_raw` & `has_road` & `|a_gt[0]| < 0.25`; `l_traj` masked by `in_veh * has_road`!
  6. Balanced sampler (upsamples PS5 collision-risk & button-active sequences) + Dropout 0.25 + Weight Decay 1e-2 + FP32 losses outside autocast!
"""
import argparse, json, os, time, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
from models_v2_1_30db import IMG_H, IMG_W, WM_CH, WM_H, WM_W, ACT_DIM, VisionV2_1Unified, WorldModelV2_1


@torch.no_grad()
def extract_zwm_latents(cache_dir: str, vision_ckpt: str, batch_size: int = 96):
    z_path = os.path.join(cache_dir, "z_wm_v21_64x18x32.f16")
    meta = dict(np.load(os.path.join(cache_dir, "v2_meta.npz")))
    total_n = int(meta["total_n"])
    if os.path.exists(z_path):
        print(f"[Step3] Reusing existing z_wm cache: {z_path}", flush=True)
        return z_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
    vis = VisionV2_1Unified().to(device).eval()
    vis.load_state_dict(torch.load(vision_ckpt, map_location=device, weights_only=False)["model"], strict=True)
    z_mm = np.memmap(z_path, dtype=np.float16, mode="w+", shape=(total_n, WM_CH, WM_H, WM_W))
    for i in tqdm(range(0, total_n, batch_size), desc="Extracting bounded z_wm (64x18x32)"):
        j = min(total_n, i + batch_size)
        x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            zwm = vis(x, run_decoder=False)["z_wm"]
        z_mm[i:j] = zwm.float().cpu().numpy().astype(np.float16)
    z_mm.flush()
    print(f"[Step3] Extracted {total_n:,} bounded z_wm latents -> {z_path}", flush=True)
    return z_path


class V21CausalSequenceDataset(Dataset):
    def __init__(self, bundle_dir: str, cache_dir: str, z_path: str, split: int = 0):
        meta = dict(np.load(os.path.join(cache_dir, "v2_meta.npz")))
        total_n = int(meta["total_n"])
        self.z = np.memmap(z_path, dtype=np.float16, mode="r", shape=(total_n, WM_CH, WM_H, WM_W))
        self.ep_id = meta["ep_id"]
        self.split_id = meta["split_id"]
        self.act16 = meta["act16"]
        self.nav = meta["nav_hint"]
        self.risk05 = meta["risk_05s"]
        self.stuck = meta["stuck_flag"]
        self.ts = meta["ts_sec"]
        self.state13 = meta["game_state13"]
        self.has_action = meta["has_action"]
        self.has_buttons = meta["has_buttons"]
        self.has_risk_lbl = meta["has_risk_lbl"]
        self.has_stuck_lbl = meta["has_stuck_lbl"]
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)
        self.has_road = np.fromfile(os.path.join(cache_dir, "teacher_has_road.u8"), dtype=np.uint8)

        bank = np.load(os.path.join(bundle_dir, "intent_bank_clip512.npz"))
        self.intent_keys = [str(k) for k in bank["keys"].tolist()]
        self.intent_embs = bank["train_embs"].astype(np.float32)
        self.key_to_i = {k: i for i, k in enumerate(self.intent_keys)}

        # QA FIX: enforce BOTH ep_id AND split_id across [i-13 .. i+6]!
        cand = np.where((self.split_id == split) & (self.has_action == 1))[0]
        self.valid_idx = [
            int(i) for i in cand
            if i >= 13 and i + 6 < total_n
            and self.ep_id[i - 13] == self.ep_id[i] and self.ep_id[i + 6] == self.ep_id[i]
            and self.split_id[i - 13] == split and self.split_id[i + 6] == split
        ]
        self.split = split

    def make_balanced_weights(self):
        # V2.2-Final Anti-Overfitting Fix: Gentle 1.8x sampling (eliminates 17.5x-60x double-upweighting FP explosion!)
        w = np.ones((len(self.valid_idx),), dtype=np.float64)
        for k, i in enumerate(self.valid_idx):
            if self.has_risk_lbl[i] == 0:
                w[k] = 0.70
            if self.has_risk_lbl[i] == 1 and self.risk05[i] == 1:
                w[k] = 1.80
            if self.has_buttons[i] == 1 and self.act16[i, 6:16].sum() > 0.5:
                w[k] = max(w[k], 1.80)
        return torch.from_numpy(w)

    def compute_btn_pos_weight(self):
        idx = np.array(self.valid_idx)
        m = (self.has_buttons[idx] == 1)
        b = (self.act16[idx[m], 6:16] > 0.5).astype(np.float64)
        pos = np.maximum(b.sum(axis=0), 1.0)
        neg = np.maximum(len(b) - pos, 1.0)
        # Sqrt-damped & capped at 4.0 (was 15.0 -> caused FP=1,342!)
        return torch.from_numpy(np.clip(np.sqrt(neg / pos), 1.0, 4.0).astype(np.float32))

    def _exogenous_intent(self, i: int) -> np.ndarray:
        """100% LEAK-FREE exogenous intent: NEVER looks at risk05[i] or act16[i]!"""
        if self.split == 0 and np.random.rand() < 0.50:
            return np.zeros((self.intent_embs.shape[1],), dtype=np.float32)  # 50% null-intent dropout!
        if self.state13[i, 3] == 0:
            k = "walk_explore"
        elif self.nav[i] < -0.25:
            k = "turn_left"
        elif self.nav[i] > 0.25:
            k = "turn_right"
        else:
            k = "drive_straight"
        return self.intent_embs[self.key_to_i.get(k, 0)]

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, k):
        i = self.valid_idx[k]
        if self.split == 0 and np.random.rand() < 0.55:
            n_keep = int(np.random.randint(2, 9))
            offsets = sorted(np.random.choice(np.arange(1, 13), size=n_keep - 1, replace=False).tolist())
            src_idxs = [i - o for o in reversed(offsets)] + [i]
        else:
            src_idxs = list(range(i - 7, i + 1))

        pad_n = 8 - len(src_idxs)
        full_idxs = [src_idxs[0]] * pad_n + src_idxs
        vm = np.array([0.0] * pad_n + [1.0] * len(src_idxs), dtype=np.float32)

        z_seq = np.stack([self.z[j] for j in full_idxs]).astype(np.float32)
        if self.split == 0:
            # Anti-memorization z_wm feature augmentation (noise + channel jitter + random 2D spatial cutout)
            if np.random.rand() < 0.75:
                z_seq = z_seq + np.random.normal(0.0, 0.10, size=z_seq.shape).astype(np.float32)
            if np.random.rand() < 0.50:
                scale = np.random.uniform(0.90, 1.10, size=(1, WM_CH, 1, 1)).astype(np.float32)
                z_seq = z_seq * scale
            if np.random.rand() < 0.30:
                ch = int(np.random.randint(3, 7))
                cw = int(np.random.randint(4, 9))
                y0 = int(np.random.randint(0, WM_H - ch))
                x0 = int(np.random.randint(0, WM_W - cw))
                z_seq[:, :, y0:y0 + ch, x0:x0 + cw] = 0.0
            z_seq = np.clip(z_seq, -4.0, 4.0)
        # QA FIX: STRICTLY CAUSAL past actions `act16[j-1]` (NEVER leaks act16[i] into input!)
        a_hist = np.stack([self.act16[j - 1] if (j > 0 and self.ep_id[j - 1] == self.ep_id[j]) else np.zeros(ACT_DIM, dtype=np.float32) for j in full_idxs]).astype(np.float32) * vm[:, None]
        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)

        if self.split == 0:
            if np.random.rand() < 0.45:
                a_hist[:] = 0.0
            elif np.random.rand() < 0.25:
                a_hist = np.clip(a_hist + np.random.normal(0, 0.08, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

        ivec = self._exogenous_intent(i)
        nav_raw = float(self.nav[i])
        nav_h = 0.0 if (self.split == 0 and np.random.rand() < 0.70) else nav_raw

        # Target action AT current frame `i` (causally predicted from z_0..i and a_0..i-1!) + z_next = z[i+1]
        a_target = self.act16[i].astype(np.float32)
        z_next = self.z[i + 1].astype(np.float32)
        dt_next = min(0.5, max(0.02, float(self.ts[i + 1] - self.ts[i])))

        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        for ti in range(5):
            fi = min(len(self.road_cx) - 1, i + 1 + ti)
            traj_gt[ti, 0] = float(np.clip(self.road_cx[fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        return {
            "z_seq": torch.from_numpy(z_seq), "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq), "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_h": torch.tensor([nav_h], dtype=torch.float32),
            "nav_raw": torch.tensor([nav_raw], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "a_target": torch.from_numpy(a_target), "z_next": torch.from_numpy(z_next),
            "risk": torch.tensor([float(self.risk05[i])], dtype=torch.float32),
            "stuck": torch.tensor([float(self.stuck[i])], dtype=torch.float32),
            "has_risk_lbl": torch.tensor([float(self.has_risk_lbl[i])], dtype=torch.float32),
            "has_stuck_lbl": torch.tensor([float(self.has_stuck_lbl[i])], dtype=torch.float32),
            "road_cx": torch.tensor([float(self.road_cx[i])], dtype=torch.float32),
            "has_road": torch.tensor([float(self.has_road[i])], dtype=torch.float32),
            "in_veh": torch.tensor([float(self.state13[i, 3])], dtype=torch.float32),
            "has_buttons": torch.tensor(float(self.has_buttons[i]), dtype=torch.float32),
            "traj_gt": torch.from_numpy(traj_gt),
        }


def polar_stick_loss_fp32(pred_xy: torch.Tensor, gt_xy: torch.Tensor) -> torch.Tensor:
    p, g = pred_xy.float(), gt_xy.float()
    l_xy = F.smooth_l1_loss(p, g)
    pm = torch.sqrt((p * p).sum(dim=-1) + 1e-6)
    gm = torch.sqrt((g * g).sum(dim=-1) + 1e-6).clamp(max=1.0)
    l_mag = F.smooth_l1_loss(pm, gm)
    act = (gm > 0.12).float()
    cos = (p * g).sum(dim=-1) / (pm * gm + 1e-5)
    l_ang = ((1.0 - cos) * act).sum() / act.sum().clamp_min(1.0)
    return l_xy + 0.5 * l_mag + 0.35 * l_ang


def focal_bce_smooth(logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor, gamma: float = 1.5, eps: float = 0.04) -> torch.Tensor:
    t = targets * (1.0 - eps) + 0.5 * eps
    bce = F.binary_cross_entropy_with_logits(logits, t, pos_weight=pos_weight, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1.0 - p) * (1.0 - targets)
    return ((1.0 - pt).clamp(0.0, 1.0) ** gamma) * bce


def tie_safe_auroc_np(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = (labels > 0.5).astype(np.int32)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = labels[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[l_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bin_f1_np(probs: np.ndarray, labels: np.ndarray, thr: float = 0.5):
    p = (probs > thr).astype(np.uint8)
    g = (labels > 0.5).astype(np.uint8)
    tp = int(((p == 1) & (g == 1)).sum())
    fp = int(((p == 1) & (g == 0)).sum())
    fn = int(((p == 0) & (g == 1)).sum())
    pr = tp / max(1, tp + fp)
    rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-8, pr + rc)
    return float(f1), float(pr), float(rc)


def fit_temperature_1d(logits: np.ndarray, labels: np.ndarray) -> tuple:
    """Grid-search scalar temperature T in [0.35, 4.0] minimizing exact unweighted Val NLL."""
    if len(logits) < 10:
        return 1.0, 0.0, 0.0
    lt = torch.from_numpy(logits.astype(np.float64))
    yt = torch.from_numpy((labels > 0.5).astype(np.float64))
    nll0 = float(F.binary_cross_entropy_with_logits(lt, yt).item())
    best_t, best_nll = 1.0, nll0
    for t in np.linspace(0.35, 4.0, 220):
        nll = float(F.binary_cross_entropy_with_logits(lt / float(t), yt).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t, nll0, best_nll


def compute_wm_loss(model, batch, btn_pw, amp_dtype, device_type, return_preds: bool = False):
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        out = model(
            batch["z_seq"], batch["a_hist"], batch["dt_seq"], batch["vm"],
            batch["ivec"], batch["nav_h"], batch["dt_next"], a_exec=batch["a_target"]
        )
    # ALL losses computed in FP32 outside autocast!
    a_gt = batch["a_target"].float()
    risk_gt = batch["risk"].float()
    rm_lbl = batch["has_risk_lbl"].float()
    sm_lbl = batch["has_stuck_lbl"].float()

    # 0.5s Pre-Collision Negative Feedback ONLY where risk label is valid (domain==0)!
    eff_risk = risk_gt * rm_lbl
    target_cont = a_gt[:, :6].clone()
    target_cont[:, 4:5] = target_cont[:, 4:5] * (1.0 - 0.85 * eff_risk)
    target_cont[:, 5:6] = torch.maximum(target_cont[:, 5:6], 0.80 * eff_risk)

    act_c = out["act_cont"].float()
    l_act = 0.45 * polar_stick_loss_fp32(act_c[:, 0:2], target_cont[:, 0:2]) \
          + 0.25 * polar_stick_loss_fp32(act_c[:, 2:4], target_cont[:, 2:4]) \
          + 0.30 * F.smooth_l1_loss(act_c[:, 4:6], target_cont[:, 4:6])

    # Heteroscedastic Action Confidence (Gaussian NLL on 6-DoF control error!)
    act_lv = out["act_logvar"].float()
    sq_err = (act_c.detach() - target_cont).pow(2)
    l_conf = (0.5 * (torch.exp(-act_lv) * sq_err + act_lv)).mean()

    # Focal + Smoothed Per-button BCE masked by has_buttons (capped pos_weight <= 4.0!)
    bm = batch["has_buttons"].float()
    bce_btn = focal_bce_smooth(out["act_btn_logits"].float(), a_gt[:, 6:16], pos_weight=btn_pw, gamma=1.5, eps=0.04)
    l_btn = (bce_btn.mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)

    # Focal + Smoothed STRICTLY MASKED Risk & Stuck losses (balanced pos_weight 2.0 / 3.0!)
    l_risk_raw = focal_bce_smooth(out["risk_05s_logit"].float(), risk_gt, pos_weight=torch.tensor([2.0], device=a_gt.device), gamma=1.5, eps=0.04)
    l_risk = (l_risk_raw * rm_lbl).sum() / rm_lbl.sum().clamp_min(1.0)

    l_stuck_raw = focal_bce_smooth(out["stuck_logit"].float(), batch["stuck"].float(), pos_weight=torch.tensor([3.0], device=a_gt.device), gamma=1.5, eps=0.04)
    l_stuck = (l_stuck_raw * sm_lbl).sum() / sm_lbl.sum().clamp_min(1.0)

    l_world = F.smooth_l1_loss(out["z_next_pred"].float(), batch["z_next"].float())

    # Masked Traj5 & Boosted Unmasked-nav Straight-Road Alignment!
    traj_m = (batch["in_veh"] * batch["has_road"]).float()
    l_traj = (F.smooth_l1_loss(out["traj5"].float(), batch["traj_gt"].float(), reduction="none").mean(dim=(1, 2)) * traj_m.squeeze(-1)).sum() / traj_m.sum().clamp_min(1.0)

    straight_mask = batch["in_veh"].float() * batch["has_road"].float() * (batch["nav_raw"].abs() < 0.15).float() * (a_gt[:, 0:1].abs() < 0.25).float() * (1.0 - eff_risk)
    l_road = (((act_c[:, 0:1] - batch["road_cx"].float() * 0.65) ** 2) * straight_mask).sum() / straight_mask.sum().clamp_min(1.0)

    loss = 2.5 * l_act + 0.18 * l_conf + 0.9 * l_btn + 1.4 * l_risk + 0.5 * l_stuck + 1.2 * l_world + 0.8 * l_traj + 0.85 * l_road
    logs = {
        "loss": float(loss.item()), "act": float(l_act.item()), "conf": float(l_conf.item()), "btn": float(l_btn.item()),
        "risk": float(l_risk.item()), "world": float(l_world.item()), "traj": float(l_traj.item()), "road": float(l_road.item()),
    }
    if return_preds:
        return loss, logs, out
    return loss, logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", default=".")
    ap.add_argument("--cache-dir", default="./v21_cache")
    ap.add_argument("--ckpt-dir", default="./v21_checkpoints")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    z_path = extract_zwm_latents(args.cache_dir, os.path.join(args.ckpt_dir, "vision_v21_best.pt"))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    ds_tr = V21CausalSequenceDataset(args.bundle_dir, args.cache_dir, z_path, split=0)
    ds_va = V21CausalSequenceDataset(args.bundle_dir, args.cache_dir, z_path, split=1)
    samp = WeightedRandomSampler(ds_tr.make_balanced_weights(), num_samples=len(ds_tr), replacement=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, sampler=samp, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0), drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0))
    btn_pw = ds_tr.compute_btn_pos_weight().to(device)

    model = WorldModelV2_1(dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)

    best_score = -1e9
    hist = []
    print(f"[Step3 V2.2-Final] Anti-Overfitting + Calibrated Confidence WorldModel ({sum(p.numel() for p in model.parameters())/1e6:.2f}M) | train={len(ds_tr):,} val={len(ds_va):,} | btn_pw={np.round(btn_pw.cpu().numpy(), 2).tolist()}", flush=True)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_l = []
        for batch in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, lg = compute_wm_loss(model, b, btn_pw, amp_dtype, device.type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_l.append(lg["loss"])
        sched.step()

        model.eval()
        va_logs = []
        r_logits, r_gts, b_logits, b_gts, confs, a_errs = [], [], [], [], [], []
        with torch.no_grad():
            for batch in dl_va:
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                _, lg, out = compute_wm_loss(model, b, btn_pw, amp_dtype, device.type, return_preds=True)
                va_logs.append(lg)
                rm = b["has_risk_lbl"].squeeze(-1) > 0.5
                if rm.any():
                    r_logits.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                    r_gts.append(b["risk"].squeeze(-1).float()[rm].cpu().numpy())
                bm = b["has_buttons"] > 0.5
                if bm.any():
                    b_logits.append(out["act_btn_logits"].float()[bm].cpu().numpy())
                    b_gts.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy())
                confs.append(out["act_conf"].squeeze(-1).float().cpu().numpy())
                a_errs.append((out["act_cont"].float() - b["a_target"][:, :6].float()).abs().mean(dim=-1).cpu().numpy())

        vm = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        rl = np.concatenate(r_logits) if r_logits else np.zeros((1,))
        rg = np.concatenate(r_gts) if r_gts else np.zeros((1,))
        rp = 1.0 / (1.0 + np.exp(-np.clip(rl, -20, 20)))
        r_auc = tie_safe_auroc_np(rp, rg)
        r_f1, r_pr, r_rc = bin_f1_np(rp, rg, 0.5)
        bl = np.concatenate(b_logits) if b_logits else np.zeros((1, 10))
        bg = np.concatenate(b_gts) if b_gts else np.zeros((1, 10))
        bp = 1.0 / (1.0 + np.exp(-np.clip(bl, -20, 20)))
        b_f1, b_pr, b_rc = bin_f1_np(bp, bg, 0.5)
        cf = np.concatenate(confs); ae = np.concatenate(a_errs)
        conf_corr = float(np.corrcoef(cf, ae)[0, 1]) if (np.std(cf) > 1e-6 and np.std(ae) > 1e-6) else 0.0

        # Composite generalization score (HIGHER IS BETTER — never gets stuck at Ep01 due to raw BCE!)
        score = round(r_auc + 0.45 * r_f1 + 0.45 * b_f1 - 2.5 * vm["act"] - 6.0 * vm["world"], 4)
        row = {
            "epoch": ep, "sec": round(time.time() - t0, 1), "train_loss": round(float(np.mean(tr_l)), 4),
            "val": vm, "val_risk_auroc": round(r_auc, 4), "val_risk_f1": round(r_f1, 4), "val_risk_pr": round(r_pr, 4), "val_risk_rc": round(r_rc, 4),
            "val_btn_f1": round(b_f1, 4), "val_btn_pr": round(b_pr, 4), "val_btn_rc": round(b_rc, 4),
            "val_act_conf_err_corr": round(conf_corr, 4), "score": score,
        }
        hist.append(row)
        print(
            f"Ep {ep:02d}/{args.epochs} ({row['sec']}s) | tr={row['train_loss']:.4f} | score={score:.4f} | "
            f"Risk AUC={r_auc:.4f} F1={r_f1:.3f}(P={r_pr:.2f}/R={r_rc:.2f}) | Btn F1={b_f1:.3f}(P={b_pr:.2f}/R={b_rc:.2f}) | "
            f"act={vm['act']:.4f} world={vm['world']:.4f} road={vm['road']:.4f} conf_r={conf_corr:+.3f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": ep, "val": vm, "score": score, "val_metrics": row}, os.path.join(args.ckpt_dir, "wm_v21_best.pt"))
        with open(os.path.join(args.ckpt_dir, "history_wm_v21.json"), "w") as f:
            json.dump(hist, f, indent=2)

    # Post-hoc Validation Temperature Scaling on best checkpoint (exact calibrated Confidence Score!)
    ck = torch.load(os.path.join(args.ckpt_dir, "wm_v21_best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    r_l, r_g, b_l, b_g, s_l, s_g = [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl_va:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(b["z_seq"], b["a_hist"], b["dt_seq"], b["vm"], b["ivec"], b["nav_h"], b["dt_next"], a_exec=b["a_target"])
            rm = b["has_risk_lbl"].squeeze(-1) > 0.5
            if rm.any():
                r_l.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                r_g.append(b["risk"].squeeze(-1).float()[rm].cpu().numpy())
            bm = b["has_buttons"] > 0.5
            if bm.any():
                b_l.append(out["act_btn_logits"].float()[bm].cpu().numpy().reshape(-1))
                b_g.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy().reshape(-1))
            sm = b["has_stuck_lbl"].squeeze(-1) > 0.5
            if sm.any():
                s_l.append(out["stuck_logit"].squeeze(-1).float()[sm].cpu().numpy())
                s_g.append(b["stuck"].squeeze(-1).float()[sm].cpu().numpy())
    tr_t, rn0, rn1 = fit_temperature_1d(np.concatenate(r_l), np.concatenate(r_g)) if r_l else (1.0, 0.0, 0.0)
    tb_t, bn0, bn1 = fit_temperature_1d(np.concatenate(b_l), np.concatenate(b_g)) if b_l else (1.0, 0.0, 0.0)
    ts_t, sn0, sn1 = fit_temperature_1d(np.concatenate(s_l), np.concatenate(s_g)) if s_l else (1.0, 0.0, 0.0)
    model.temp_risk.fill_(tr_t)
    model.temp_btn.fill_(tb_t)
    model.temp_stuck.fill_(ts_t)
    ck["model"] = model.state_dict()
    ck["calibration"] = {
        "temp_risk": round(tr_t, 4), "risk_nll_before_after": [round(rn0, 4), round(rn1, 4)],
        "temp_btn": round(tb_t, 4), "btn_nll_before_after": [round(bn0, 4), round(bn1, 4)],
        "temp_stuck": round(ts_t, 4), "stuck_nll_before_after": [round(sn0, 4), round(sn1, 4)],
    }
    torch.save(ck, os.path.join(args.ckpt_dir, "wm_v21_best.pt"))
    print(f"[Step3 V2.2-Final] CALIBRATED & SAVED! best_ep={ck['epoch']} score={best_score:.4f} | {ck['calibration']}", flush=True)


if __name__ == "__main__":
    main()
