#!/usr/bin/env python3
"""
GCP Step 3: 凍結最佳 VisionV2F1Unified 抽出全量 z(64x18x32) 潛在序列，訓練 WorldModelV2F1！
  - 核心升級：
      1. 576 格 2D 座標注入 Spatial Cross-Attention（讓方向盤直接盯著高解析柏油路中心！）
      2. 45% a_hist Dropout + 25% jitter + 75% nav_hint 遮蔽（承襲 P2-Exp C+ 100% 純語言轉向遵從！）
      3. Road-Center Alignment Loss（強迫模型在無轉彎導航時，方向盤對齊 SegFormer 柏油路質心 road_cx！）
      4. 0.5 秒碰撞前負回饋風險頭 + 卡牆偵測頭 + FSD 未來 5 點軌跡預測頭！
      5. 極端掉幀訓練（每筆樣本隨機保留 2~8 幀，抗 Remote Play 掉幀！）
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models_v2_f1 import IMG_H, IMG_W, Z_CH, Z_H, Z_W, VisionV2F1Unified, WorldModelV2F1


@torch.no_grad()
def extract_v2_latents(cache_dir: str, vision_ckpt: str, batch_size: int = 96):
    z_path = os.path.join(cache_dir, "z_v2_64x18x32.f16")
    meta = dict(np.load(os.path.join(cache_dir, "v2_meta.npz")))
    total_n = int(meta["total_n"])
    if os.path.exists(z_path):
        print(f"[Step3] Reusing existing z_v2 latent cache: {z_path}", flush=True)
        return z_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
    vis = VisionV2F1Unified().to(device).eval()
    vis.load_state_dict(torch.load(vision_ckpt, map_location=device, weights_only=False)["model"], strict=True)

    z_mm = np.memmap(z_path, dtype=np.float16, mode="w+", shape=(total_n, Z_CH, Z_H, Z_W))
    for i in tqdm(range(0, total_n, batch_size), desc="Extracting VisionV2 z(64x18x32)"):
        j = min(total_n, i + batch_size)
        x = torch.from_numpy(np.array(frames[i:j])).permute(0, 3, 1, 2).float().to(device) / 255.0
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            z = vis(x, run_decoder=False)["z"]
        z_mm[i:j] = z.float().cpu().numpy().astype(np.float16)
    z_mm.flush()
    print(f"[Step3] Extracted {total_n:,} V2 latents -> {z_path}", flush=True)
    return z_path


class V2SequenceDataset(Dataset):
    def __init__(self, bundle_dir: str, cache_dir: str, z_path: str, split: int = 0):
        meta = dict(np.load(os.path.join(cache_dir, "v2_meta.npz")))
        total_n = int(meta["total_n"])
        self.z = np.memmap(z_path, dtype=np.float16, mode="r", shape=(total_n, Z_CH, Z_H, Z_W))
        self.ep_id = meta["ep_id"]
        self.act16 = meta["act16"]
        self.nav = meta["nav_hint"]
        self.risk05 = meta["risk_05s"]
        self.stuck = meta["stuck_flag"]
        self.ts = meta["ts_sec"]
        self.state13 = meta["game_state13"]
        self.has_action = meta["has_action"]
        self.has_buttons = meta["has_buttons"] if "has_buttons" in meta else (meta["domain_id"] != 1).astype(np.uint8)
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)

        bank = np.load(os.path.join(bundle_dir, "intent_bank_clip512.npz"))
        self.intent_keys = [str(k) for k in bank["keys"].tolist()]
        self.intent_embs = bank["train_embs"].astype(np.float32)
        self.key_to_i = {k: i for i, k in enumerate(self.intent_keys)}

        # Valid target centers: MUST have real gamepad actions (has_action==1, excludes vision-only bonus clips!),
        # and at least 8 frames behind and 1 frame ahead in the same episode!
        cand = np.where((meta["split_id"] == split) & (self.has_action == 1))[0]
        self.valid_idx = [int(i) for i in cand if i >= 12 and i + 6 < total_n and self.ep_id[i - 12] == self.ep_id[i] and self.ep_id[i + 6] == self.ep_id[i]]
        self.split = split

    def _infer_intent_idx(self, i: int) -> int:
        if self.state13[i, 3] == 0:
            return self.key_to_i.get("walk_explore", 0)
        if self.risk05[i] == 1 or self.act16[i, 5] > 0.45:
            return self.key_to_i.get("brake_stop", 0)
        lx = float(self.act16[i, 0])
        if lx < -0.22:
            return self.key_to_i.get("turn_left", 0)
        if lx > 0.22:
            return self.key_to_i.get("turn_right", 0)
        return self.key_to_i.get("drive_straight", 0)

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, k):
        i = self.valid_idx[k]
        # Random drop-tolerant sampling of 2..8 frames during training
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
        a_hist = np.stack([self.act16[j] for j in full_idxs]).astype(np.float32) * vm[:, None]
        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)

        # P2-Exp C+ anti-shortcut dropout on action history & nav_hint!
        if self.split == 0:
            if np.random.rand() < 0.45:
                a_hist[:] = 0.0
            elif np.random.rand() < 0.25:
                a_hist = np.clip(a_hist + np.random.normal(0, 0.08, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

        ii = self._infer_intent_idx(i)
        ivec = self.intent_embs[ii]
        nav_h = float(self.nav[i])
        if self.split == 0 and np.random.rand() < 0.75:
            nav_h = 0.0

        # Target next action + next latent + FSD 5-point future lateral trajectory proxy
        a_next = self.act16[i + 1].astype(np.float32)
        z_next = self.z[i + 1].astype(np.float32)
        dt_next = min(0.5, max(0.02, float(self.ts[i + 1] - self.ts[i])))
        # Build 5 future waypoint targets (u_k = future road_cx / integrated steer, v_k = receding y in 0.80 -> 0.48)
        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        for ti in range(5):
            fi = min(len(self.road_cx) - 1, i + 1 + ti)
            traj_gt[ti, 0] = float(np.clip(self.road_cx[fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        return {
            "z_seq": torch.from_numpy(z_seq),
            "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq),
            "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_h": torch.tensor([nav_h], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "a_next": torch.from_numpy(a_next),
            "z_next": torch.from_numpy(z_next),
            "risk": torch.tensor([float(self.risk05[i])], dtype=torch.float32),
            "stuck": torch.tensor([float(self.stuck[i])], dtype=torch.float32),
            "road_cx": torch.tensor([float(self.road_cx[i])], dtype=torch.float32),
            "in_veh": torch.tensor([float(self.state13[i, 3])], dtype=torch.float32),
            "has_buttons": torch.tensor(float(self.has_buttons[i + 1]), dtype=torch.float32),
            "traj_gt": torch.from_numpy(traj_gt),
        }


def polar_stick_loss(pred_xy: torch.Tensor, gt_xy: torch.Tensor) -> torch.Tensor:
    """
    左右香菇頭「顯式角度 (cosine) ＋ 顯式力度 (magnitude) ＋ 座標 (SmoothL1)」聯合損失：
    防止單純座標回歸把角度拉向 (0,0) 軟腳，確保微推與斜向滿推的角度和力度都極精準！
    """
    l_xy = F.smooth_l1_loss(pred_xy, gt_xy)
    p_mag = torch.sqrt((pred_xy * pred_xy).sum(dim=-1) + 1e-6)
    g_mag = torch.sqrt((gt_xy * gt_xy).sum(dim=-1) + 1e-6).clamp(max=1.0)
    l_mag = F.smooth_l1_loss(p_mag, g_mag)
    # Cosine direction loss ONLY when ground-truth stick is actively pushed (mag > 0.12)
    active = (g_mag > 0.12).float()
    cos_sim = (pred_xy * gt_xy).sum(dim=-1) / (p_mag * g_mag + 1e-5)
    l_ang = ((1.0 - cos_sim) * active).sum() / active.sum().clamp_min(1.0)
    return l_xy + 0.5 * l_mag + 0.35 * l_ang


def compute_wm_loss(model, batch, amp_dtype, device_type):
    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        out = model(
            batch["z_seq"], batch["a_hist"], batch["dt_seq"], batch["vm"],
            batch["ivec"], batch["nav_h"], batch["dt_next"], a_exec=batch["a_next"]
        )
        a_gt = batch["a_next"]
        risk_gt = batch["risk"]

        # 0.5s Pre-Collision Negative Feedback: suppress R2 throttle & boost L2 brake when risk=1!
        target_cont = a_gt[:, :6].clone()
        target_cont[:, 4:5] = target_cont[:, 4:5] * (1.0 - 0.85 * risk_gt)
        target_cont[:, 5:6] = torch.maximum(target_cont[:, 5:6], 0.80 * risk_gt)

        l_lstick = polar_stick_loss(out["act_cont"][:, 0:2], target_cont[:, 0:2])
        l_rstick = polar_stick_loss(out["act_cont"][:, 2:4], target_cont[:, 2:4])
        l_trig = F.smooth_l1_loss(out["act_cont"][:, 4:6], target_cont[:, 4:6])
        l_act = 0.45 * l_lstick + 0.25 * l_rstick + 0.30 * l_trig
        # Mask button loss by has_buttons so 84K driving-only frames (0 buttons) NEVER suppress PS5/OpenMOSS button presses!
        bm = batch["has_buttons"]
        l_btn = (F.binary_cross_entropy_with_logits(out["act_btn_logits"], a_gt[:, 6:16], reduction="none").mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)
        l_risk = F.binary_cross_entropy_with_logits(out["risk_05s_logit"], risk_gt, pos_weight=torch.tensor([6.0], device=risk_gt.device))
        l_stuck = F.binary_cross_entropy_with_logits(out["stuck_logit"], batch["stuck"], pos_weight=torch.tensor([10.0], device=risk_gt.device))
        l_world = F.smooth_l1_loss(out["z_next_pred"], batch["z_next"])
        l_traj = F.smooth_l1_loss(out["traj5"], batch["traj_gt"])

        # Explicit Road-Centering Alignment Auxiliary Loss when driving straight without strong nav turn!
        straight_mask = batch["in_veh"] * (batch["nav_h"].abs() < 0.15).float() * (1.0 - risk_gt)
        l_road_align = (((out["act_cont"][:, 0:1] - batch["road_cx"] * 0.65) ** 2) * straight_mask).sum() / straight_mask.sum().clamp_min(1.0)

        loss = 2.5 * l_act + 0.6 * l_btn + 1.0 * l_risk + 0.6 * l_stuck + 1.2 * l_world + 0.8 * l_traj + 0.45 * l_road_align
    return loss, {
        "loss": float(loss.item()), "act": float(l_act.item()), "risk": float(l_risk.item()),
        "world": float(l_world.item()), "traj": float(l_traj.item()), "road": float(l_road_align.item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", default=".")
    ap.add_argument("--cache-dir", default="./v2_cache")
    ap.add_argument("--ckpt-dir", default="./v2_checkpoints")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    z_path = extract_v2_latents(args.cache_dir, os.path.join(args.ckpt_dir, "vision_v2_f1_best.pt"))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    ds_tr = V2SequenceDataset(args.bundle_dir, args.cache_dir, z_path, split=0)
    ds_va = V2SequenceDataset(args.bundle_dir, args.cache_dir, z_path, split=1)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0), drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0))

    model = WorldModelV2F1().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)

    best_val = 1e9
    hist = []
    print(f"[Step3] Training WorldModelV2F1 ({sum(p.numel() for p in model.parameters())/1e6:.2f}M) on {device} | train={len(ds_tr):,} val={len(ds_va):,}", flush=True)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_l = []
        for batch in dl_tr:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, logs = compute_wm_loss(model, batch, amp_dtype, device.type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_l.append(logs["loss"])
        sched.step()

        model.eval()
        va_logs = []
        with torch.no_grad():
            for batch in dl_va:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                _, logs = compute_wm_loss(model, batch, amp_dtype, device.type)
                va_logs.append(logs)
        va_m = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        row = {"epoch": ep, "train_loss": round(float(np.mean(tr_l)), 4), "val": va_m, "sec": round(time.time() - t0, 1)}
        hist.append(row)
        print(f"Ep {ep:02d}/{args.epochs} ({row['sec']}s) | tr={row['train_loss']:.4f} | val={va_m['loss']:.4f} (act={va_m['act']:.4f} risk={va_m['risk']:.3f} world={va_m['world']:.4f} traj={va_m['traj']:.4f} road={va_m['road']:.4f})", flush=True)

        if va_m["loss"] < best_val:
            best_val = va_m["loss"]
            torch.save({"model": model.state_dict(), "epoch": ep, "val": va_m}, os.path.join(args.ckpt_dir, "wm_v2_f1_best.pt"))

    with open(os.path.join(args.ckpt_dir, "history_wm_v2_f1.json"), "w") as f:
        json.dump(hist, f, indent=2)
    print(f"[Step3] DONE! Best val loss={best_val:.4f} -> {os.path.join(args.ckpt_dir, 'wm_v2_f1_best.pt')}", flush=True)


if __name__ == "__main__":
    main()
