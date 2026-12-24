#!/usr/bin/env python3
"""
V3.3 Stage 2 — Optical Flow-Warp Dynamics + Pure-Physics 17D Risk Training (`gcp_v33_step2_world_model.py`):
Strictly isolated from V3.0 / V3.1 / V3.2 scripts (zero edits to earlier pipelines).

Key V3.3 Upgrades:
  1. Multi-Core Ground-Truth Backward DIS Optical Flow Cache (`dis_flow_gt_v33.f16` + `dis_flow_valid_v33.u8`):
     - Extracts backward optical flow `dis.calc(gray_{t+k}, gray_t)` on 72x128 grayscale for `k in {1, 5, 10}`
       strictly within same `(ep_id, split_id)` and zero `drop_frame_mask == 1` across `[t..t+k]`.
     - Stored in resolution-invariant `align_corners=False` normalized grid coordinates (`[-1, 1]`) at `[2, 18, 32]`
       so `warp_with_norm_flow(img_t, flow_gt)` reconstructs `img_{t+k}` sharply!
  2. Explicit Flow-Warp Multi-Horizon Supervision (`+1f, +5f, +10f` — ZERO blur cheating!):
     - Direct optical flow SmoothL1 + TV smoothness vs DIS GT at `+1f`, `+5f`, `+10f`.
     - Sharp photometric warp loss (`L1 + MSGrad` on `warp(img_t, flow_pred)` vs `img_{t+k}`) at `+1f` and `+5f`
       (NO pure MSE pixel blur on `+10f`!).
     - Latent SmoothL1 (`+1f, +5f, +10f`) + frozen `SharedLatentDecoderV3` `+1f` pixel loss + 2-step rollout +
       Action-Sensitivity Counterfactual Margin Loss (on BOTH `z_next_pred` AND `flow_1f`!).
  3. Pure-Physics Locked 17D `risk_head` (`[depth_cue(6), ego_speed(2), flow_div_3band(3), a_last(6)]`):
     - ZERO high-dim visual branch -> 100% immune to memorizing 15 training wrecks.
     - Gentle flat `hard_edge` sampling (`5/32` across ALL 14 epochs — NO Ep 5 spike!) + `--tier2-risk-w 4.0`.
  4. Uncheatable Val Metrics + Unbiased Calibration:
     - `val_flow_epe_1f / 5f / 10f` (px on 72x128), `val_flow_cos_1f / 5f / 10f`,
       `val_warp_ssim_1f / 5f` vs BOTH `Copy-Last` AND `Dumb-Blur(x_t)`, `val_accel_corr`,
       `val_risk_auc / auc_soft / tier2_p50 / bce`, `val_ego_speed_mae`, `val_btn_prauc / top1 / cossim`, `val_tri_sup_leak`.
     - Positive-complete deterministic Val (`53/53` crash, `267/267` btn) for checkpoint selection +
       separate unbiased uniform `dl_va_cal` for post-hoc `fit_temperature_1d` (`temp_risk, temp_btn, temp_mem`).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)
_PARENT_BUNDLE = os.path.join(os.path.dirname(V3_DIR), "gcp_v2_bundle")
if os.path.isdir(_PARENT_BUNDLE) and _PARENT_BUNDLE not in sys.path:
    sys.path.insert(0, _PARENT_BUNDLE)

from models_v3 import (
    IMG_H, IMG_W, SEM_H, SEM_W, WM_CH, WM_H, WM_W,
    ACT_DIM, INTENT_DIM, NUM_BUTTONS, NUM_DET_CLASSES,
    OBJ_MEM_SLOTS, OBJ_MEM_DIM, NAV_HINT_DIM,
    compute_continuous_rope,
)
from models_v32 import (
    DEPTH_CUE_DIM,
    assemble_depth_cue_6d,
)
from models_v33 import (
    PHYS_RISK_DIM,
    WorldModelV33_FlowWarp_PhysRisk,
    make_align_corners_false_grid,
    warp_with_norm_flow,
)
from gcp_v3_step2_world_model import (
    BTN_IDX_SQUARE,
    BTN_IDX_TRIANGLE,
    load_intent_bank,
    ms_grad_loss,
    pixel_manifold_loss,
    polar_stick_loss_per_sample,
    focal_bce_smooth,
    tie_safe_auroc_np,
    bin_f1_np,
    fit_temperature_1d,
    precompute_episode_kinematics,
    build_ego_memory_slots,
    make_counterfactual_action,
)
from gcp_v32_step2_world_model import (
    average_precision_np,
    button_active_metrics_np,
    extract_zwm_student_depth_and_decoder,
    build_deterministic_val_indices,
)

FLOW_SRC_H, FLOW_SRC_W = 72, 128
HORIZONS = (1, 5, 10)


def _dis_worker_chunk(args_tuple):
    """Multiprocessing worker computing backward DIS optical flow on a contiguous frame chunk `[s, e)`."""
    frames_path, total_n, s, e, ep_id, split_id, drop_mask = args_tuple
    frames = np.memmap(frames_path, dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    max_k = max(HORIZONS)
    end_read = min(total_n, e + max_k)
    n_read = end_read - s

    # Pre-downsample grayscale 72x128 once for this chunk + lookahead tail
    grays = np.empty((n_read, FLOW_SRC_H, FLOW_SRC_W), dtype=np.uint8)
    for off in range(n_read):
        rgb = np.array(frames[s + off])
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        grays[off] = cv2.resize(g, (FLOW_SRC_W, FLOW_SRC_H), interpolation=cv2.INTER_AREA)

    n_out = e - s
    out_flow = np.zeros((n_out, len(HORIZONS), 2, WM_H, WM_W), dtype=np.float16)
    out_valid = np.zeros((n_out, len(HORIZONS)), dtype=np.uint8)
    scale_x = 2.0 / float(FLOW_SRC_W)
    scale_y = 2.0 / float(FLOW_SRC_H)

    for loc in range(n_out):
        gi = s + loc
        if drop_mask[gi] == 1:
            continue
        g_src = grays[loc]
        for hi, k in enumerate(HORIZONS):
            gj = gi + k
            if gj >= total_n:
                continue
            if ep_id[gj] != ep_id[gi] or split_id[gj] != split_id[gi]:
                continue
            if np.any(drop_mask[gi : gj + 1] == 1):
                continue
            # Backward flow: calc(target=gray_{t+k}, source=gray_t) -> I_{t+k}(x,y) ~= I_t(x+u, y+v)
            fl = dis.calc(grays[loc + k], g_src, None)  # [72, 128, 2] float32
            u_n = cv2.resize(fl[..., 0] * scale_x, (WM_W, WM_H), interpolation=cv2.INTER_AREA)
            v_n = cv2.resize(fl[..., 1] * scale_y, (WM_W, WM_H), interpolation=cv2.INTER_AREA)
            out_flow[loc, hi, 0] = np.clip(u_n, -1.5, 1.5).astype(np.float16)
            out_flow[loc, hi, 1] = np.clip(v_n, -1.5, 1.5).astype(np.float16)
            out_valid[loc, hi] = 1

    return s, e, out_flow, out_valid


def extract_dis_flow_cache(
    cache_dir: str,
    meta_npz: str = "",
    flow_cache_path: str = "",
    num_workers: int = 6,
):
    """
    Extract (or reuse) backward DIS optical flow ground truth for horizons `k in {1, 5, 10}`:
      - `dis_flow_gt_v33.f16`: shape `[total_n, 3, 2, 18, 32]` FP16 (normalized grid units `[-1.5, 1.5]`)
      - `dis_flow_valid_v33.u8`: shape `[total_n, 3]` uint8 (`1` iff same ep/split & zero dropped frames across `[t..t+k]`)
    """
    meta_path = meta_npz if meta_npz else os.path.join(cache_dir, "v3_meta.npz")
    meta = dict(np.load(meta_path, allow_pickle=True))
    total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
    f_path = flow_cache_path if flow_cache_path else os.path.join(cache_dir, "dis_flow_gt_v33.f16")
    v_path = os.path.splitext(f_path)[0] + "_valid.u8"

    expected_f_bytes = total_n * len(HORIZONS) * 2 * WM_H * WM_W * 2
    expected_v_bytes = total_n * len(HORIZONS)
    if (
        os.path.exists(f_path) and os.path.getsize(f_path) == expected_f_bytes
        and os.path.exists(v_path) and os.path.getsize(v_path) == expected_v_bytes
    ):
        print(f"[Stage2 V3.3] Reusing existing DIS optical flow GT cache: {f_path} ({total_n:,} frames)", flush=True)
        return f_path, v_path

    frames_path = os.path.join(cache_dir, "frames_288x512_rgb.u8")
    ep_id = meta["ep_id"].astype(np.int32)
    split_id = meta["split_id"].astype(np.uint8)
    drop_mask = meta["drop_frame_mask"].astype(np.uint8) if "drop_frame_mask" in meta else np.zeros(total_n, dtype=np.uint8)

    f_mm = np.memmap(f_path, dtype=np.float16, mode="w+", shape=(total_n, len(HORIZONS), 2, WM_H, WM_W))
    v_mm = np.memmap(v_path, dtype=np.uint8, mode="w+", shape=(total_n, len(HORIZONS)))

    t0 = time.time()
    n_workers = max(1, min(int(num_workers), 8)) if total_n >= 2000 else 1
    chunk_sz = max(256, min(4096, (total_n + n_workers * 4 - 1) // (n_workers * 4)))
    tasks = [
        (frames_path, total_n, s, min(total_n, s + chunk_sz), ep_id, split_id, drop_mask)
        for s in range(0, total_n, chunk_sz)
    ]

    if n_workers == 1:
        for tk in tqdm(tasks, desc="Stage2 V3.3: Extracting DIS backward flow (1f/5f/10f)"):
            s, e, fl, va = _dis_worker_chunk(tk)
            f_mm[s:e] = fl
            v_mm[s:e] = va
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for s, e, fl, va in tqdm(ex.map(_dis_worker_chunk, tasks), total=len(tasks), desc=f"Stage2 V3.3: DIS flow ({n_workers} CPUs)"):
                f_mm[s:e] = fl
                v_mm[s:e] = va

    f_mm.flush()
    v_mm.flush()
    v_counts = [int(v_mm[:, hi].sum()) for hi in range(len(HORIZONS))]
    print(f"[Stage2 V3.3] Extracted DIS optical flow ({time.time() - t0:.1f}s) -> {f_path} | valid(1f/5f/10f)={v_counts}", flush=True)
    return f_path, v_path


def tv_smooth_loss(flow: torch.Tensor) -> torch.Tensor:
    dx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
    dy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean()
    return dx + dy


def ssim_batch_torch(x: torch.Tensor, y: torch.Tensor, win: int = 7) -> torch.Tensor:
    """Fast differentiable-free/eval-grade per-sample SSIM `[B]` on `[0, 1]` RGB images `[B, 3, H, W]`."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = win // 2
    mu_x = F.avg_pool2d(x, win, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, win, stride=1, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = (F.avg_pool2d(x * x, win, stride=1, padding=pad) - mu_x2).clamp_min(0.0)
    sig_y2 = (F.avg_pool2d(y * y, win, stride=1, padding=pad) - mu_y2).clamp_min(0.0)
    sig_xy = F.avg_pool2d(x * y, win, stride=1, padding=pad) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return (num / den.clamp_min(1e-8)).mean(dim=(1, 2, 3))


def dumb_blur_torch(x: torch.Tensor) -> torch.Tensor:
    """Strong spatial Gaussian-like blur baseline (`#280`) to expose any MSE blur-cheating."""
    y = F.avg_pool2d(x, kernel_size=15, stride=1, padding=7)
    return F.avg_pool2d(y, kernel_size=15, stride=1, padding=7)


class FlatStratifiedBatchSampler(Sampler):
    """
    V3.3 Gentle Flat Stratified Batch Sampler (#283):
    Keeps `hard_edge` FLAT at ~15.6% (`5/32` for bs=32) across ALL 14 epochs (NO Ep 5 jump to 30-35%!),
    preserving `ActMAE < 0.070` AND preventing risk memorization of the ~15 training wrecks.
    Strictly excludes `drop_frame_mask == 1` & embargo `split_id == 255`.
    """
    BUCKET_NAMES = ["ps5_clean_drive", "web_84k_drive", "hard_edge", "on_foot_qte", "water_menu_neg"]

    def __init__(self, dataset, batch_size: int = 32, samples_per_epoch: int = 56000, seed: int = 42):
        super().__init__()
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 1

        v_idx = np.asarray(dataset.valid_idx, dtype=np.int64)
        dom = np.asarray(dataset.domain)
        gs13 = np.asarray(dataset.state13)
        pw = np.asarray(dataset.policy_weight)
        risk = np.asarray(dataset.risk05)
        has_risk = np.asarray(dataset.has_risk_lbl)
        qte = np.asarray(dataset.qte)
        is_cp = np.asarray(dataset.is_cam_pose_clip)
        is_wat = np.asarray(dataset.is_water_scene)
        drop_mask = np.asarray(dataset.drop_frame_mask)
        in_boat = np.asarray(dataset.in_boat)
        sw_drift = np.asarray(dataset.sidewalk_drift)
        sdiv = np.asarray(dataset.shadow_div)
        sp = np.asarray(dataset.split_id)

        self.buckets = [[] for _ in range(5)]
        self.excluded_dropped = 0
        for ds_pos, gi in enumerate(v_idx.tolist()):
            if int(drop_mask[gi]) == 1 or int(sp[gi]) == 255:
                self.excluded_dropped += 1
                continue
            d = int(dom[gi])
            ui_or_w = (gs13[gi, 0] > 0) or (gs13[gi, 1] > 0) or (gs13[gi, 2] > 0) or (gs13[gi, 5] > 0) or (in_boat[gi] > 0) or (is_wat[gi] == 1 and d != 1)
            hard_flag = (is_cp[gi] > 0) or (has_risk[gi] > 0 and risk[gi] > 0) or (sw_drift[gi] > 0) or (float(sdiv[gi]) > 0.25) or (float(pw[gi]) >= 2.5)
            if ui_or_w:
                self.buckets[4].append(ds_pos)
            elif hard_flag:
                self.buckets[2].append(ds_pos)
            elif (qte[gi] > 0) or (gs13[gi, 4] > 0):
                self.buckets[3].append(ds_pos)
            elif d == 1:
                self.buckets[1].append(ds_pos)
            else:
                self.buckets[0].append(ds_pos)

        self.bucket_arrays = [np.asarray(b, dtype=np.int64) for b in self.buckets]
        self.all_active = np.concatenate([a for a in self.bucket_arrays if len(a) > 0])
        self.num_batches = max(1, int(samples_per_epoch) // self.batch_size)

        # Gentle FLAT ratios: [40.6%, 25.0%, 15.6% (5/32!), 9.4%, 9.4%] across ALL epochs!
        ratios = [13.0 / 32.0, 8.0 / 32.0, 5.0 / 32.0, 3.0 / 32.0, 3.0 / 32.0]
        raw = [r * self.batch_size for r in ratios]
        counts = [int(math.floor(x)) for x in raw]
        rem = self.batch_size - sum(counts)
        for idx in sorted(range(5), key=lambda i: -(raw[i] - counts[i]))[:rem]:
            counts[idx] += 1
        self.quotas = counts

    def set_epoch(self, epoch: int):
        self.epoch = max(1, int(epoch))

    def get_bucket_sizes(self):
        return {self.BUCKET_NAMES[i]: int(len(self.bucket_arrays[i])) for i in range(5)}

    def get_quotas(self):
        return {self.BUCKET_NAMES[i]: int(self.quotas[i]) for i in range(5)}

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 10007 * self.epoch)
        pools = []
        ptrs = []
        for bi in range(5):
            arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
            pools.append(arr[rng.permutation(len(arr))])
            ptrs.append(0)
        for _ in range(self.num_batches):
            batch = []
            for bi, q in enumerate(self.quotas):
                if q <= 0:
                    continue
                pool = pools[bi]
                p = ptrs[bi]
                need = q
                while need > 0:
                    avail = len(pool) - p
                    if avail == 0:
                        arr = self.bucket_arrays[bi] if len(self.bucket_arrays[bi]) > 0 else self.all_active
                        pool = arr[rng.permutation(len(arr))]
                        pools[bi] = pool
                        p = 0
                        avail = len(pool)
                    take = min(need, avail)
                    batch.extend(pool[p : p + take].tolist())
                    p += take
                    need -= take
                ptrs[bi] = p
            rng.shuffle(batch)
            yield batch


class V33WorldModelDataset(Dataset):
    """V3.3 Dataset combining student `depth_cue [6]`, `ego_speed_gt`, and DIS backward optical flow `(1f/5f/10f)`."""

    def __init__(
        self,
        cache_dir: str,
        z_path: str,
        depth_cue_path: str,
        flow_gt_path: str,
        flow_valid_path: str,
        bundle_dir: str = "",
        split: int = 0,
        meta_npz: str = "",
    ):
        meta_path = meta_npz if meta_npz else os.path.join(cache_dir, "v3_meta.npz")
        meta = dict(np.load(meta_path, allow_pickle=True))
        total_n = int(meta["total_n"]) if "total_n" in meta else int(len(meta["ep_id"]))
        self.meta_path = meta_path
        self.total_n = total_n
        self.split = split

        self.frames = np.memmap(os.path.join(cache_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="r", shape=(total_n, IMG_H, IMG_W, 3))
        self.z = np.memmap(z_path, dtype=np.float16, mode="r", shape=(total_n, WM_CH, WM_H, WM_W))
        self.dep = np.memmap(os.path.join(cache_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="r", shape=(total_n, SEM_H, SEM_W))
        self.boxes = np.memmap(os.path.join(cache_dir, "teacher_obj_boxes_6x6.f32"), dtype=np.float32, mode="r", shape=(total_n, 6, 6))
        self.road_cx = np.fromfile(os.path.join(cache_dir, "teacher_road_cx.f32"), dtype=np.float32)
        self.has_road = np.fromfile(os.path.join(cache_dir, "teacher_has_road.u8"), dtype=np.uint8)

        self.flow_gt = np.memmap(flow_gt_path, dtype=np.float16, mode="r", shape=(total_n, len(HORIZONS), 2, WM_H, WM_W))
        self.flow_valid = np.memmap(flow_valid_path, dtype=np.uint8, mode="r", shape=(total_n, len(HORIZONS)))

        dc = np.load(depth_cue_path)
        assert int(dc["total_n"]) == total_n
        self.student_u3 = dc["student_u3"].astype(np.float32)
        self.ego_speed_gt = dc["ego_speed_gt"].astype(np.float32)
        self.has_speed_gt = dc["has_speed_gt"].astype(np.uint8)

        self.ep_id = meta["ep_id"]
        self.split_id = meta["split_id"]
        self.domain = meta["domain_id"]
        self.act16 = meta["act16"].astype(np.float32)
        self.nav = meta["nav_hint"].astype(np.float32)
        self.has_gps = meta["has_gps"]
        self.risk05 = meta["risk_05s"]
        self.risk_soft = meta["risk_score_clean"].astype(np.float32) if "risk_score_clean" in meta else meta["risk_05s"].astype(np.float32)
        self.stuck = meta["stuck_flag"]
        self.ts = meta["ts_sec"].astype(np.float32)
        self.state13 = meta["game_state13"]
        self.qte = meta["qte_cls"]
        self.has_action = meta["has_action"]
        self.has_buttons = meta["has_buttons"]
        self.has_risk_lbl = meta["has_risk_lbl"]
        self.has_stuck_lbl = meta["has_stuck_lbl"]
        self.cam_pose = meta["cam_pose"].astype(np.float32)
        self.policy_weight = meta["policy_weight"].astype(np.float32)
        self.tri_suppress = meta["tri_suppress"]
        self.is_cam_pose_clip = meta["is_cam_pose_clip"]
        self.is_water_scene = meta["is_water_scene"]
        self.drop_frame_mask = meta["drop_frame_mask"] if "drop_frame_mask" in meta else np.zeros(total_n, dtype=np.uint8)
        self.in_boat = meta["in_boat"] if "in_boat" in meta else np.zeros(total_n, dtype=np.uint8)
        self.sidewalk_drift = meta["sidewalk_drift"] if "sidewalk_drift" in meta else np.zeros(total_n, dtype=np.uint8)
        self.shadow_div = meta["shadow_div"].astype(np.float32) if "shadow_div" in meta else np.zeros(total_n, dtype=np.float32)

        self.yaw_cum, self.cam_spin_rate, self.ep_start = precompute_episode_kinematics(
            self.ep_id, self.split_id, self.ts, self.act16
        )
        self.intent_keys, self.intent_embs, self.key_to_i = load_intent_bank(bundle_dir, cache_dir, split=split)

        cand = np.where((self.split_id == split) & (self.has_action == 1) & (self.drop_frame_mask == 0))[0]
        self.valid_idx = [
            int(i) for i in cand
            if i >= 15 and i + 6 < total_n
            and self.ep_id[i - 15] == self.ep_id[i] and self.ep_id[i + 6] == self.ep_id[i]
            and self.split_id[i - 15] == split and self.split_id[i + 6] == split
        ]
        if not self.valid_idx:
            self.valid_idx = [
                int(i) for i in cand
                if i >= 8 and i + 2 < total_n
                and self.ep_id[i - 8] == self.ep_id[i] and self.ep_id[i + 2] == self.ep_id[i]
                and self.split_id[i - 8] == split and self.split_id[i + 2] == split
            ]

    def compute_btn_pos_weight(self):
        idx = np.array(self.valid_idx)
        m = (self.has_buttons[idx] == 1) & (self.policy_weight[idx] > 0.05)
        if not np.any(m):
            return torch.ones((NUM_BUTTONS,), dtype=torch.float32)
        b = (self.act16[idx[m], 6:16] > 0.5).astype(np.float64)
        pos = np.maximum(b.sum(axis=0), 1.0)
        neg = np.maximum(len(b) - pos, 1.0)
        return torch.from_numpy(np.clip(np.sqrt(neg / pos), 1.0, 4.0).astype(np.float32))

    def _exogenous_intent(self, i: int, query_cls: int, rng: np.random.Generator) -> np.ndarray:
        if self.split == 0 and rng.random() < 0.50:
            return np.zeros((INTENT_DIM,), dtype=np.float32)
        if query_cls == 0 and self.state13[i, 3] == 0:
            k = "approach_car"
        elif self.state13[i, 3] == 0:
            k = "walk_explore" if query_cls != 2 else "scan_surroundings"
        elif self.nav[i] < -0.25:
            k = "turn_left"
        elif self.nav[i] > 0.25:
            k = "turn_right"
        else:
            k = "drive_straight"
        return self.intent_embs[self.key_to_i.get(k, 0)].copy()

    def _has_close_vehicle_box(self, i: int) -> bool:
        b = np.asarray(self.boxes[i], dtype=np.float32)
        for r in range(b.shape[0]):
            if b[r, 5] >= 0.35 and int(round(b[r, 4])) == 0:
                if (b[r, 2] * b[r, 3]) > 0.08:
                    return True
        return False

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, k):
        i = self.valid_idx[k]
        rng = np.random.default_rng() if self.split == 0 else np.random.default_rng(1000003 + i)
        ep_s = int(self.ep_start[i])
        max_back = min(15, i - ep_s)

        if self.split == 0:
            u = rng.random()
            if u < 0.35:
                src_idxs = list(range(max(ep_s, i - 7), i + 1))
            elif u < 0.60 and max_back >= 14:
                src_idxs = list(range(i - 14, i + 1, 2))
            else:
                n_keep = int(rng.integers(2, min(9, max_back + 2)))
                if max_back >= n_keep - 1 and n_keep > 1:
                    offsets = sorted(rng.choice(np.arange(1, max_back + 1), size=n_keep - 1, replace=False).tolist())
                    src_idxs = [i - o for o in reversed(offsets)] + [i]
                else:
                    src_idxs = list(range(max(ep_s, i - 7), i + 1))
        else:
            src_idxs = list(range(max(ep_s, i - 7), i + 1))

        pad_n = 8 - len(src_idxs)
        full_idxs = [src_idxs[0]] * pad_n + src_idxs
        vm = np.array([0.0] * pad_n + [1.0] * len(src_idxs), dtype=np.float32)
        z_seq = np.stack([self.z[j] for j in full_idxs]).astype(np.float32)

        mem_info = build_ego_memory_slots(
            i=i, ep_start_i=ep_s, ts_sec=self.ts, yaw_cum=self.yaw_cum,
            boxes_mm=self.boxes, depth_mm=self.dep, z_mm=self.z,
            cam_pose=self.cam_pose, is_train=(self.split == 0), rng=rng,
        )

        if self.split == 0 and mem_info["mask_znow_box"] is not None:
            cx, cy, bw, bh = mem_info["mask_znow_box"]
            x0 = max(0, int((cx - 0.6 * bw) * WM_W))
            x1 = min(WM_W, max(x0 + 2, int((cx + 0.6 * bw) * WM_W)))
            y0 = max(0, int((cy - 0.6 * bh) * WM_H))
            y1 = min(WM_H, max(y0 + 2, int((cy + 0.6 * bh) * WM_H)))
            z_seq[-1, :, y0:y1, x0:x1] = 0.0

        if self.split == 0:
            if rng.random() < 0.60:
                z_seq = z_seq + rng.normal(0.0, 0.06, size=z_seq.shape).astype(np.float32)
            if rng.random() < 0.35:
                scale = rng.uniform(0.94, 1.06, size=(1, WM_CH, 1, 1)).astype(np.float32)
                z_seq = z_seq * scale
            z_seq = np.clip(z_seq, -4.0, 4.0)

        a_hist = np.stack([
            self.act16[j - 1] if (j > ep_s and self.ep_id[j - 1] == self.ep_id[j] and self.split_id[j - 1] == self.split_id[j])
            else np.zeros(ACT_DIM, dtype=np.float32)
            for j in full_idxs
        ]).astype(np.float32) * vm[:, None]

        t_now = float(self.ts[i])
        dt_seq = np.array([min(2.0, max(0.0, t_now - float(self.ts[j]))) for j in full_idxs], dtype=np.float32)
        if dt_seq[0] <= 1e-4 and pad_n < 7:
            dt_seq = np.array([min(2.0, max(0.0, (i - j) * 0.04)) for j in full_idxs], dtype=np.float32)

        j_prev = full_idxs[-2]
        has_prev_d = bool(vm[-2] > 0.5 and j_prev < i and self.ep_id[j_prev] == self.ep_id[i])
        dt_last_d = float(dt_seq[-2]) if dt_seq[-2] > 1e-4 else 0.04
        depth_cue_clean = assemble_depth_cue_6d(
            self.student_u3[i], self.student_u3[j_prev], dt_last_d, has_prev=has_prev_d
        )
        depth_cue_in = depth_cue_clean.copy()
        if self.split == 0:
            # Gentle physical sensor jitter on Train (NEVER zero out completely since phys_risk_net relies purely on physics!)
            depth_cue_in[:3] = np.clip(depth_cue_in[:3] + rng.normal(0.0, 0.012, size=3), 0.0, 1.0)
            depth_cue_in[3:] = np.clip(depth_cue_in[3:] + rng.normal(0.0, 0.020, size=3), -1.0, 1.0)

        is_3d = (self.state13[i, 0] == 0 and self.state13[i, 1] == 0 and self.state13[i, 2] == 0)
        has_speed_lbl = 1.0 if (is_3d and self.has_speed_gt[i] == 1 and has_prev_d) else 0.0
        ego_speed_gt = float(self.ego_speed_gt[i])
        closing_rate_c_gt = float(depth_cue_clean[4])

        if self.split == 0:
            u_a = rng.random()
            if u_a < 0.25:
                # Keep a_hist[:-1] zeroed for policy regularization while preserving causal a_hist[-1] half the time
                a_hist[:-1] = 0.0
            elif u_a < 0.45:
                a_hist = np.clip(a_hist + rng.normal(0.0, 0.05, size=a_hist.shape).astype(np.float32), -1.0, 1.0)

        ivec = self._exogenous_intent(i, mem_info["query_cls"], rng)

        nav_raw = float(self.nav[i])
        gps_dx = 0.0 if (self.split == 0 and rng.random() < 0.65) else nav_raw
        cp_pitch = float(self.cam_pose[i, 0])
        if self.split == 0:
            cp_pitch = float(np.clip(cp_pitch + rng.normal(0.0, 0.03), -1.0, 1.0))
        spin_rate = float(self.cam_spin_rate[i])
        loop_alert = 1.0 if abs(spin_rate) > 0.65 else 0.0
        nav_hint4 = np.array([gps_dx, cp_pitch, spin_rate, loop_alert], dtype=np.float32)

        a_target = self.act16[i].copy()
        a_next = self.act16[i + 1].copy()
        z_next = self.z[i + 1].astype(np.float32)
        z_next2 = self.z[i + 2].astype(np.float32)

        dt_next = float(np.clip(self.ts[i + 1] - self.ts[i], 0.02, 0.35))
        dt_next2 = float(np.clip(self.ts[i + 2] - self.ts[i + 1], 0.02, 0.35))
        if self.ts[i + 1] <= self.ts[i]:
            dt_next = 0.04
        if self.ts[i + 2] <= self.ts[i + 1]:
            dt_next2 = 0.04

        img_now_144 = cv2.resize(np.array(self.frames[i]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next_144 = cv2.resize(np.array(self.frames[i + 1]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        img_next2_144 = cv2.resize(np.array(self.frames[i + 2]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        # DIS Optical Flow GT (1f / 5f / 10f) + Multi-Horizon Causal Latent/Action/RGB Targets
        fl1 = np.array(self.flow_gt[i, 0], dtype=np.float32)
        fl5 = np.array(self.flow_gt[i, 1], dtype=np.float32)
        fl10 = np.array(self.flow_gt[i, 2], dtype=np.float32)
        vf1 = float(self.flow_valid[i, 0])
        vf5 = float(self.flow_valid[i, 1])
        vf10 = float(self.flow_valid[i, 2])

        def _horizon_aux(k_step: int, is_v: float, need_img: bool):
            j = i + k_step
            if is_v > 0.5 and j < self.total_n:
                dt_k = float(self.ts[j] - self.ts[i])
                if dt_k <= 1e-4 or dt_k > 1.5:
                    dt_k = 0.04 * k_step
                dt_k = float(np.clip(dt_k, 0.04, 1.20))
                a_k = self.act16[i:j].mean(axis=0).astype(np.float32)
                z_k = self.z[j].astype(np.float32)
                img_k = cv2.resize(np.array(self.frames[j]), (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 if need_img else None
                return z_k, a_k, dt_k, img_k
            return z_next.copy(), a_target.copy(), float(0.04 * k_step), (img_next_144.copy() if need_img else None)

        z_next5, a_exec5, dt_next5, img_next5_144 = _horizon_aux(5, vf5, need_img=True)
        z_next10, a_exec10, dt_next10, _ = _horizon_aux(10, vf10, need_img=False)

        traj_gt = np.zeros((5, 2), dtype=np.float32)
        ys_ref = [0.78, 0.70, 0.62, 0.55, 0.48]
        for ti in range(5):
            fi = min(self.total_n - 1, i + 1 + ti)
            traj_gt[ti, 0] = float(np.clip(self.road_cx[fi], -1.0, 1.0))
            traj_gt[ti, 1] = ys_ref[ti] * 2.0 - 1.0

        is_on_foot = (self.state13[i, 4] == 1)
        anti_climb = 1.0 if (is_on_foot and self.qte[i] == 0 and self._has_close_vehicle_box(i)) else 0.0

        prev4 = max(ep_s, i - 4)
        prev8 = max(ep_s, i - 8)
        entered_veh = (self.state13[i, 3] == 1 and self.state13[prev8, 3] == 0)
        cam_fixed = (self.is_cam_pose_clip[i] == 1 and abs(float(self.cam_pose[i, 0])) < 0.25 and abs(float(self.cam_pose[prev4, 0])) > 0.45)
        stage_done_gt = 1.0 if (entered_veh or cam_fixed) else 0.0

        return {
            "z_seq": torch.from_numpy(z_seq),
            "a_hist": torch.from_numpy(a_hist),
            "dt_seq": torch.from_numpy(dt_seq),
            "vm": torch.from_numpy(vm),
            "ivec": torch.from_numpy(ivec),
            "nav_hint": torch.from_numpy(nav_hint4),
            "nav_raw": torch.tensor([nav_raw], dtype=torch.float32),
            "dt_next": torch.tensor([dt_next], dtype=torch.float32),
            "dt_next2": torch.tensor([dt_next2], dtype=torch.float32),
            "depth_cue": torch.from_numpy(depth_cue_in),
            "ego_speed_gt": torch.tensor([ego_speed_gt, closing_rate_c_gt], dtype=torch.float32),
            "has_speed_lbl": torch.tensor([has_speed_lbl], dtype=torch.float32),
            "obj_mem_slots": torch.from_numpy(mem_info["obj_mem_slots"]),
            "obj_mem_mask": torch.from_numpy(mem_info["obj_mem_mask"]),
            "mem_bearing_gt": torch.from_numpy(mem_info["mem_bearing_gt"]),
            "mem_hit_gt": torch.tensor([mem_info["mem_hit_gt"]], dtype=torch.float32),
            "mem_is_oof": torch.tensor([mem_info["mem_is_oof"]], dtype=torch.float32),
            "a_target": torch.from_numpy(a_target),
            "a_next": torch.from_numpy(a_next),
            "z_next": torch.from_numpy(z_next),
            "z_next2": torch.from_numpy(z_next2),
            "z_next5": torch.from_numpy(z_next5),
            "z_next10": torch.from_numpy(z_next10),
            "a_exec5": torch.from_numpy(a_exec5),
            "a_exec10": torch.from_numpy(a_exec10),
            "dt_next5": torch.tensor([dt_next5], dtype=torch.float32),
            "dt_next10": torch.tensor([dt_next10], dtype=torch.float32),
            "flow_gt_1f": torch.from_numpy(fl1),
            "flow_gt_5f": torch.from_numpy(fl5),
            "flow_gt_10f": torch.from_numpy(fl10),
            "valid_f1": torch.tensor([vf1], dtype=torch.float32),
            "valid_f5": torch.tensor([vf5], dtype=torch.float32),
            "valid_f10": torch.tensor([vf10], dtype=torch.float32),
            "img_now_144": torch.from_numpy(img_now_144).permute(2, 0, 1),
            "img_next_144": torch.from_numpy(img_next_144).permute(2, 0, 1),
            "img_next2_144": torch.from_numpy(img_next2_144).permute(2, 0, 1),
            "img_next5_144": torch.from_numpy(img_next5_144).permute(2, 0, 1),
            "risk": torch.tensor([float(self.risk05[i])], dtype=torch.float32),
            "risk_soft": torch.tensor([float(self.risk_soft[i])], dtype=torch.float32),
            "stuck": torch.tensor([float(self.stuck[i])], dtype=torch.float32),
            "has_risk_lbl": torch.tensor([float(self.has_risk_lbl[i])], dtype=torch.float32),
            "has_stuck_lbl": torch.tensor([float(self.has_stuck_lbl[i])], dtype=torch.float32),
            "road_cx": torch.tensor([float(self.road_cx[i])], dtype=torch.float32),
            "has_road": torch.tensor([float(self.has_road[i])], dtype=torch.float32),
            "in_veh": torch.tensor([float(self.state13[i, 3])], dtype=torch.float32),
            "has_buttons": torch.tensor(float(self.has_buttons[i]), dtype=torch.float32),
            "policy_weight": torch.tensor(float(self.policy_weight[i]), dtype=torch.float32),
            "tri_suppress": torch.tensor(float(self.tri_suppress[i]), dtype=torch.float32),
            "anti_climb": torch.tensor(float(anti_climb), dtype=torch.float32),
            "is_cam_pose_clip": torch.tensor(float(self.is_cam_pose_clip[i]), dtype=torch.float32),
            "stage_done_gt": torch.tensor([stage_done_gt], dtype=torch.float32),
            "traj_gt": torch.from_numpy(traj_gt),
        }


def compute_v33_wm_loss(
    model: WorldModelV33_FlowWarp_PhysRisk,
    shared_decoder,
    batch: dict,
    btn_pw: torch.Tensor,
    grid_144: torch.Tensor,
    amp_dtype: torch.dtype,
    device_type: str,
    tier2_risk_w: float = 4.0,
    run_rollout_and_cf: bool = True,
    return_preds: bool = False,
):
    B = batch["z_seq"].shape[0]
    rope_cos, rope_sin = compute_continuous_rope(batch["dt_seq"], head_dim=64)

    with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        out = model(
            batch["z_seq"], batch["a_hist"], batch["dt_seq"], rope_cos, rope_sin, batch["vm"],
            batch["ivec"], batch["nav_hint"], batch["dt_next"],
            batch["obj_mem_slots"], batch["obj_mem_mask"],
            depth_cue=batch["depth_cue"],
            a_exec=batch["a_target"],
            return_aux=True,
        )
        pred_rgb_1 = shared_decoder(out["z_next_pred"])

        # Training-only +5f and +10f explicit optical flow + warp predictions (0.00 ms runtime ANE!)
        z_now = batch["z_seq"][:, -1]
        flow_5f, z_pred_5 = model.predict_future_flow_and_z(
            out["h_now"], z_now, out["z_vel"], batch["nav_hint"], batch["a_exec5"], batch["dt_next5"]
        )
        flow_10f, z_pred_10 = model.predict_future_flow_and_z(
            out["h_now"], z_now, out["z_vel"], batch["nav_hint"], batch["a_exec10"], batch["dt_next10"]
        )

        if run_rollout_and_cf:
            z_seq_2 = torch.cat([batch["z_seq"][:, 1:], out["z_next_pred"].unsqueeze(1)], dim=1)
            a_hist_2 = torch.cat([batch["a_hist"][:, 1:], batch["a_target"].unsqueeze(1)], dim=1)
            dt_seq_2 = torch.cat([(batch["dt_seq"][:, 1:] + batch["dt_next"]).clamp(max=2.0), torch.zeros_like(batch["dt_next"])], dim=1)
            vm_2 = torch.cat([batch["vm"][:, 1:], torch.ones_like(batch["dt_next"])], dim=1)
            rc2, rs2 = compute_continuous_rope(dt_seq_2, head_dim=64)
            out2 = model(
                z_seq_2, a_hist_2, dt_seq_2, rc2, rs2, vm_2,
                batch["ivec"], batch["nav_hint"], batch["dt_next2"],
                batch["obj_mem_slots"], batch["obj_mem_mask"],
                depth_cue=batch["depth_cue"],
                a_exec=batch["a_next"],
            )
            b_half = max(1, B // 2)
            pred_rgb_2 = shared_decoder(out2["z_next_pred"][:b_half])

            a_cf = make_counterfactual_action(batch["a_target"])
            out_cf = model(
                batch["z_seq"], batch["a_hist"], batch["dt_seq"], rope_cos, rope_sin, batch["vm"],
                batch["ivec"], batch["nav_hint"], batch["dt_next"],
                batch["obj_mem_slots"], batch["obj_mem_mask"],
                depth_cue=batch["depth_cue"],
                a_exec=a_cf,
            )
            # Primary Model-Based RL Counterfactual at +5f (~170ms, where steering/throttle/brake genuinely move the car!)
            a_cf5 = make_counterfactual_action(batch["a_exec5"])
            flow_5f_cf, z_pred_5_cf = model.predict_future_flow_and_z(
                out["h_now"], z_now, out["z_vel"], batch["nav_hint"], a_cf5, batch["dt_next5"]
            )
        else:
            out2, pred_rgb_2, out_cf, flow_5f_cf, z_pred_5_cf = None, None, None, None, None

    # =========================================================================
    # ALL LOSSES COMPUTED IN FP32 OUTSIDE AUTOCAST!
    # =========================================================================
    a_gt = batch["a_target"].float()
    pw = batch["policy_weight"].float().clamp(0.0, 5.0)
    pw_sum = pw.sum().clamp_min(1.0)
    rm_lbl = batch["has_risk_lbl"].float()
    sm_lbl = batch["has_stuck_lbl"].float()

    # 1. Policy Head
    target_cont = a_gt[:, :6]
    act_c = out["act_cont"].float()
    l_stick_l = polar_stick_loss_per_sample(act_c[:, 0:2], target_cont[:, 0:2])
    l_stick_r = polar_stick_loss_per_sample(act_c[:, 2:4], target_cont[:, 2:4])
    l_trig = F.smooth_l1_loss(act_c[:, 4:6], target_cont[:, 4:6], reduction="none").mean(dim=-1)
    cp_ry_boost = batch["is_cam_pose_clip"].float() * (pw > 0.1).float()
    l_ry_extra = F.smooth_l1_loss(act_c[:, 3], target_cont[:, 3], beta=0.08, reduction="none") * cp_ry_boost
    l_act = ((0.45 * l_stick_l + 0.25 * l_stick_r + 0.30 * l_trig + 0.60 * l_ry_extra) * pw).sum() / pw_sum

    act_lv = out["act_logvar"].float()
    sq_err = (act_c.detach() - target_cont).pow(2)
    l_conf = (0.5 * (torch.exp(-act_lv) * sq_err + act_lv).mean(dim=-1) * pw).sum() / pw_sum

    bm = batch["has_buttons"].float() * pw
    bce_btn = focal_bce_smooth(out["act_btn_logits"].float(), a_gt[:, 6:16], pos_weight=btn_pw, gamma=1.5, eps=0.04)
    l_btn = (bce_btn.mean(dim=-1) * bm).sum() / bm.sum().clamp_min(1.0)

    tri_sup = batch["tri_suppress"].float()
    l_tri_sup = (
        (F.binary_cross_entropy_with_logits(out["act_btn_logits"].float()[:, BTN_IDX_TRIANGLE], torch.zeros_like(tri_sup), reduction="none") * tri_sup).sum() / tri_sup.sum().clamp_min(1.0)
        if tri_sup.sum() > 0.5 else torch.tensor(0.0, device=a_gt.device)
    )
    anti_cl = batch["anti_climb"].float()
    l_anti_climb = (
        (F.binary_cross_entropy_with_logits(out["act_btn_logits"].float()[:, BTN_IDX_SQUARE], torch.zeros_like(anti_cl), reduction="none") * anti_cl).sum() / anti_cl.sum().clamp_min(1.0)
        if anti_cl.sum() > 0.5 else torch.tensor(0.0, device=a_gt.device)
    )

    # 2. Pure-Physics 17D Risk Loss (soft-BCE with gentle Tier-2 weight default 4.0x)
    risk_soft = batch["risk_soft"].float().clamp(0.0, 1.0)
    risk_bce = F.binary_cross_entropy_with_logits(out["risk_05s_logit"].float(), risk_soft, reduction="none")
    t2_extra = max(0.0, float(tier2_risk_w) - 2.5)
    risk_w = 1.0 + 1.5 * (risk_soft > 0.35).float() + t2_extra * (risk_soft > 0.80).float()
    l_risk = (risk_bce * risk_w * rm_lbl).sum() / rm_lbl.sum().clamp_min(1.0)

    # 2b. Ego Speedometer Loss
    sp_m = batch["has_speed_lbl"].float()
    sp_p = out["ego_speed"].float()
    sp_g = batch["ego_speed_gt"].float()
    l_ego_speed = ((F.smooth_l1_loss(sp_p[:, 0:1], sp_g[:, 0:1], beta=0.05, reduction="none") + 0.7 * F.smooth_l1_loss(sp_p[:, 1:2], sp_g[:, 1:2], beta=0.08, reduction="none")) * sp_m).sum() / sp_m.sum().clamp_min(1.0)

    l_stuck_raw = focal_bce_smooth(out["stuck_logit"].float(), batch["stuck"].float(), pos_weight=torch.tensor([3.0], device=a_gt.device), gamma=1.5, eps=0.04)
    l_stuck = (l_stuck_raw * sm_lbl).sum() / sm_lbl.sum().clamp_min(1.0)

    traj_m = (batch["in_veh"] * batch["has_road"]).float()
    l_traj = (F.smooth_l1_loss(out["traj5"].float(), batch["traj_gt"].float(), reduction="none").mean(dim=(1, 2)) * traj_m.squeeze(-1)).sum() / traj_m.sum().clamp_min(1.0)
    straight_mask = (
        batch["in_veh"].float() * batch["has_road"].float()
        * (batch["nav_raw"].abs() < 0.15).float()
        * (a_gt[:, 0:1].abs() < 0.25).float()
        * (1.0 - risk_soft * rm_lbl).clamp(0.0, 1.0) * (pw.unsqueeze(-1) > 0.1).float()
    )
    l_road = (((act_c[:, 0:1] - batch["road_cx"].float() * 0.65) ** 2) * straight_mask).sum() / straight_mask.sum().clamp_min(1.0)

    # 3. 32-Slot Ego-Centric Object Memory + Stage Done
    mem_hit_gt = batch["mem_hit_gt"].float()
    l_mem_hit = F.binary_cross_entropy_with_logits(out["mem_hit_logit"].float(), mem_hit_gt)
    cos_b = (out["mem_target_bearing"].float() * batch["mem_bearing_gt"].float()).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    oof_w = (1.0 + 0.5 * batch["mem_is_oof"].float()) * mem_hit_gt
    l_mem_ang = ((1.0 - cos_b) * oof_w).sum() / oof_w.sum().clamp_min(1.0)
    l_stage_done = F.binary_cross_entropy_with_logits(out["stage_done_logit"].float(), batch["stage_done_gt"].float())

    # 4. V3.3 Explicit Optical Flow-Warp Dynamics (Zero Blur Cheating!)
    f1_p = out["flow_1f"].float()
    f5_p = flow_5f.float()
    f10_p = flow_10f.float()
    vf1 = batch["valid_f1"].float().squeeze(-1)
    vf5 = batch["valid_f5"].float().squeeze(-1)
    vf10 = batch["valid_f10"].float().squeeze(-1)

    l_flow_1 = (F.smooth_l1_loss(f1_p, batch["flow_gt_1f"].float(), beta=0.02, reduction="none").mean(dim=(1, 2, 3)) * vf1).sum() / vf1.sum().clamp_min(1.0)
    l_flow_5 = (F.smooth_l1_loss(f5_p, batch["flow_gt_5f"].float(), beta=0.04, reduction="none").mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0)
    l_flow_10 = (F.smooth_l1_loss(f10_p, batch["flow_gt_10f"].float(), beta=0.06, reduction="none").mean(dim=(1, 2, 3)) * vf10).sum() / vf10.sum().clamp_min(1.0)
    l_flow_tv = tv_smooth_loss(f1_p) + 0.7 * tv_smooth_loss(f5_p) + 0.5 * tv_smooth_loss(f10_p)

    # Sharp photometric warp loss on +1f and +5f (L1 + MSGrad on sharp warped input RGB — NO +10f MSE blur!)
    now_144 = batch["img_now_144"].float()
    gt_144 = batch["img_next_144"].float()
    gt5_144 = batch["img_next5_144"].float()
    warp_rgb_1 = warp_with_norm_flow(now_144, f1_p, base_grid=grid_144)
    warp_rgb_5 = warp_with_norm_flow(now_144, f5_p, base_grid=grid_144)
    l_warp_1 = ((warp_rgb_1 - gt_144).abs().mean(dim=(1, 2, 3)) * vf1).sum() / vf1.sum().clamp_min(1.0) + 0.4 * ms_grad_loss(warp_rgb_1, gt_144, 2)
    l_warp_5 = ((warp_rgb_5 - gt5_144).abs().mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0) + 0.3 * ms_grad_loss(warp_rgb_5 * vf5.view(-1, 1, 1, 1), gt5_144 * vf5.view(-1, 1, 1, 1), 2)

    # Latent SmoothL1 (+1f, +5f, +10f) + Frozen Decoder +1f RGB + 2-Step Rollout + Counterfactual Margin
    z_next_p = out["z_next_pred"].float()
    z_next_g = batch["z_next"].float()
    l_dyn_lat = F.smooth_l1_loss(z_next_p, z_next_g, beta=0.1)
    l_dyn_px = pixel_manifold_loss(pred_rgb_1.float(), gt_144, mse_w=25.0, l1_w=4.0, grad_w=2.0)
    l_lat_5 = (F.smooth_l1_loss(z_pred_5.float(), batch["z_next5"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * vf5).sum() / vf5.sum().clamp_min(1.0)
    l_lat_10 = (F.smooth_l1_loss(z_pred_10.float(), batch["z_next10"].float(), beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * vf10).sum() / vf10.sum().clamp_min(1.0)

    if run_rollout_and_cf and out2 is not None and out_cf is not None and z_pred_5_cf is not None:
        z_next2_p = out2["z_next_pred"].float()
        z_next2_g = batch["z_next2"].float()
        l_roll2_lat = F.smooth_l1_loss(z_next2_p, z_next2_g, beta=0.1)
        b_half = pred_rgb_2.shape[0]
        l_roll2_px = pixel_manifold_loss(pred_rgb_2.float(), batch["img_next2_144"][:b_half].float(), mse_w=15.0, l1_w=2.5, grad_w=1.0)

        # Gentle +1f CF (33ms: keeps subtle action responsiveness WITHOUT overpowering 1f optical flow!)
        z_cf_p = out_cf["z_next_pred"].float()
        f1_cf = out_cf["flow_1f"].float()
        err_gt = (z_next_p - z_next_g).abs().mean(dim=(1, 2, 3))
        err_cf = (z_cf_p - z_next_g).abs().mean(dim=(1, 2, 3))
        l_cf_margin_1 = F.relu(err_gt + 0.012 - err_cf).mean()
        scene_moved = ((z_next_g - batch["z_seq"][:, -1].float()).abs().mean(dim=(1, 2, 3)) > 0.015).float()
        cf_delta = (z_next_p - z_cf_p).abs().mean(dim=(1, 2, 3))
        l_cf_sep_1 = (F.relu(0.012 - cf_delta) * scene_moved).sum() / scene_moved.sum().clamp_min(1.0)
        cf_win = float((err_gt < err_cf).float().mean().item())
        cf_delta_mean = float(cf_delta.mean().item())
        cf_flow_delta = float((f1_p - f1_cf).abs().mean().item())

        # Primary +5f Model-Based RL Counterfactual (~170ms: where steering/throttle/brake genuinely curve trajectory!)
        z5_g = batch["z_next5"].float()
        z5_p = z_pred_5.float()
        z5_cf = z_pred_5_cf.float()
        f5_cf = flow_5f_cf.float()
        err5_gt = (z5_p - z5_g).abs().mean(dim=(1, 2, 3))
        err5_cf = (z5_cf - z5_g).abs().mean(dim=(1, 2, 3))
        l_cf_margin_5 = (F.relu(err5_gt + 0.035 - err5_cf) * vf5).sum() / vf5.sum().clamp_min(1.0)
        scene_moved_5 = (((z5_g - batch["z_seq"][:, -1].float()).abs().mean(dim=(1, 2, 3)) > 0.025).float()) * vf5
        cf5_flow_d_per = (f5_p - f5_cf).abs().mean(dim=(1, 2, 3))
        l_cf_sep_5 = (F.relu(0.020 - cf5_flow_d_per) * scene_moved_5).sum() / scene_moved_5.sum().clamp_min(1.0)
        cf5_win = float(((err5_gt < err5_cf).float() * vf5).sum().item() / max(1.0, float(vf5.sum().item())))
        cf5_flow_delta = float((cf5_flow_d_per * vf5).sum().item() / max(1.0, float(vf5.sum().item())))
    else:
        l_roll2_lat = torch.tensor(0.0, device=a_gt.device)
        l_roll2_px = torch.tensor(0.0, device=a_gt.device)
        l_cf_margin_1 = torch.tensor(0.0, device=a_gt.device)
        l_cf_sep_1 = torch.tensor(0.0, device=a_gt.device)
        l_cf_margin_5 = torch.tensor(0.0, device=a_gt.device)
        l_cf_sep_5 = torch.tensor(0.0, device=a_gt.device)
        cf_win = 0.0
        cf_delta_mean = 0.0
        cf_flow_delta = 0.0
        cf5_win = 0.0
        cf5_flow_delta = 0.0

    loss = (
        2.5 * l_act
        + 0.18 * l_conf
        + 0.9 * l_btn
        + 4.0 * l_tri_sup
        + 3.0 * l_anti_climb
        + 1.5 * l_risk
        + 0.65 * l_ego_speed
        + 0.45 * l_stuck
        + 0.7 * l_traj
        + 0.75 * l_road
        + 1.2 * l_mem_ang
        + 0.8 * l_mem_hit
        + 0.25 * l_stage_done
        + 24.0 * l_flow_1
        + 16.0 * l_flow_5
        + 10.0 * l_flow_10
        + 0.20 * l_flow_tv
        + 3.0 * l_warp_1
        + 2.5 * l_warp_5
        + 1.5 * l_dyn_lat
        + 1.0 * l_dyn_px
        + 0.35 * l_lat_5
        + 0.20 * l_lat_10
        + 0.7 * l_roll2_lat
        + 0.5 * l_roll2_px
        + 0.40 * l_cf_margin_1
        + 0.15 * l_cf_sep_1
        + 1.00 * l_cf_margin_5
        + 0.35 * l_cf_sep_5
    )

    with torch.no_grad():
        pred_c = pred_rgb_1.float().clamp(0.0, 1.0)
        psnr_pred = float((-10.0 * torch.log10(((pred_c - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())
        psnr_copy = float((-10.0 * torch.log10(((now_144 - gt_144) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-8))).mean().item())

    logs = {
        "loss": float(loss.item()),
        "act": float(l_act.item()),
        "btn": float(l_btn.item()),
        "risk": float(l_risk.item()),
        "ego_speed": float(l_ego_speed.item()),
        "flow_1": float(l_flow_1.item()),
        "flow_5": float(l_flow_5.item()),
        "flow_10": float(l_flow_10.item()),
        "warp_1": float(l_warp_1.item()),
        "warp_5": float(l_warp_5.item()),
        "dyn_lat": float(l_dyn_lat.item()),
        "cf_win": cf_win,
        "cf_delta": cf_delta_mean,
        "cf_flow_delta": cf_flow_delta,
        "cf5_win": cf5_win,
        "cf5_flow_delta": cf5_flow_delta,
        "psnr_pred": psnr_pred,
        "psnr_copy": psnr_copy,
    }
    if return_preds:
        return loss, logs, out, pred_rgb_1, flow_5f, flow_10f, warp_rgb_1, warp_rgb_5
    return loss, logs


@torch.no_grad()
def render_stage2_v33_preview(model, shared_decoder, val_ds: V33WorldModelDataset, grid_144: torch.Tensor, device, out_dir: str, tag: str, gcs_dir: str = ""):
    """Live 6-row visual QA strip: I_t | Warp+1f | GT+1f | Warp+5f | GT+5f | Flow+5f HSV."""
    model.eval()
    shared_decoder.eval()
    if len(val_ds) == 0:
        return ""
    picks = np.linspace(0, len(val_ds) - 1, min(6, len(val_ds)), dtype=int).tolist()
    rows = []
    for k in picks:
        item = val_ds[k]
        z_seq = item["z_seq"].unsqueeze(0).to(device)
        a_hist = item["a_hist"].unsqueeze(0).to(device)
        dt_seq = item["dt_seq"].unsqueeze(0).to(device)
        vm = item["vm"].unsqueeze(0).to(device)
        ivec = item["ivec"].unsqueeze(0).to(device)
        nav4 = item["nav_hint"].unsqueeze(0).to(device)
        dt_n = item["dt_next"].unsqueeze(0).to(device)
        dc = item["depth_cue"].unsqueeze(0).to(device)
        ms = item["obj_mem_slots"].unsqueeze(0).to(device)
        mm = item["obj_mem_mask"].unsqueeze(0).to(device)
        a_gt = item["a_target"].unsqueeze(0).to(device)
        a_ex5 = item["a_exec5"].unsqueeze(0).to(device)
        dt5 = item["dt_next5"].unsqueeze(0).to(device)
        rc, rs = compute_continuous_rope(dt_seq, 64)

        o = model(z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, ms, mm, depth_cue=dc, a_exec=a_gt, return_aux=True)
        f5, _ = model.predict_future_flow_and_z(o["h_now"], z_seq[:, -1], o["z_vel"], nav4, a_ex5, dt5)

        now_t = item["img_now_144"].unsqueeze(0).to(device)
        gt1_t = item["img_next_144"].unsqueeze(0).to(device)
        gt5_t = item["img_next5_144"].unsqueeze(0).to(device)
        w1 = warp_with_norm_flow(now_t, o["flow_1f"].float(), base_grid=grid_144)[0].clamp(0, 1)
        w5 = warp_with_norm_flow(now_t, f5.float(), base_grid=grid_144)[0].clamp(0, 1)
        ssim_w5 = float(ssim_batch_torch(w5.unsqueeze(0), gt5_t).item())
        ssim_c5 = float(ssim_batch_torch(now_t, gt5_t).item())

        # Visualize 5f optical flow magnitude + angle as HSV -> RGB
        f5_np = f5[0].float().cpu().numpy()
        u_px = cv2.resize(f5_np[0] * (SEM_W * 0.5), (SEM_W, SEM_H), interpolation=cv2.INTER_LINEAR)
        v_px = cv2.resize(f5_np[1] * (SEM_H * 0.5), (SEM_W, SEM_H), interpolation=cv2.INTER_LINEAR)
        mag, ang = cv2.cartToPolar(u_px, v_px)
        hsv = np.zeros((SEM_H, SEM_W, 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(mag * 18.0, 0, 255).astype(np.uint8)
        fl_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        def _u8(t):
            return np.ascontiguousarray((t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

        p_now, p_w1, p_g1, p_w5, p_g5 = _u8(now_t[0]), _u8(w1), _u8(gt1_t[0]), _u8(w5), _u8(gt5_t[0])
        r_p = float(o["risk_prob_cal"][0, 0].item())
        r_g = float(item["risk_soft"][0].item())
        sp_p = float(o["ego_speed"][0, 0].item())
        cv2.putText(p_now, f"I_t | R={r_p:.2f}(gt={r_g:.2f}) Sp={sp_p:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p_w1, "Warp +1f", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 255, 130), 1, cv2.LINE_AA)
        cv2.putText(p_g1, "GT +1f", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p_w5, f"Warp+5f SSIM={ssim_w5:.3f}({ssim_w5-ssim_c5:+.3f})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 255, 130), 1, cv2.LINE_AA)
        cv2.putText(p_g5, f"GT +5f (Copy={ssim_c5:.3f})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(fl_rgb, "Flow +5f (HSV)", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.concatenate([p_now, p_w1, p_g1, p_w5, p_g5, fl_rgb], axis=1))

    grid = np.concatenate(rows, axis=0)
    preview_p = os.path.join(out_dir, f"v33_stage2_preview_{tag}.jpg")
    cv2.imwrite(preview_p, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 91])
    if gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", preview_p, f"{gcs_dir.rstrip('/')}/previews/"], check=False)
    return preview_p


def _flow_epe_and_cos(pred_norm: torch.Tensor, gt_norm: torch.Tensor, valid: torch.Tensor):
    """Compute pixel EPE (on 72x128 grid) and direction cosine similarity (on moving cells |gt| > 0.5 px)."""
    m = valid.squeeze(-1) > 0.5
    if not m.any():
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    p = pred_norm.float()[m]
    g = gt_norm.float()[m]
    sx, sy = FLOW_SRC_W * 0.5, FLOW_SRC_H * 0.5
    px = torch.stack([p[:, 0] * sx, p[:, 1] * sy], dim=1)
    gx = torch.stack([g[:, 0] * sx, g[:, 1] * sy], dim=1)
    epe = torch.sqrt(((px - gx) ** 2).sum(dim=1) + 1e-8).mean(dim=(1, 2)).cpu().numpy()
    zero_epe = torch.sqrt((gx ** 2).sum(dim=1) + 1e-8).mean(dim=(1, 2)).cpu().numpy()
    g_mag = torch.sqrt((gx ** 2).sum(dim=1) + 1e-8)
    p_mag = torch.sqrt((px ** 2).sum(dim=1) + 1e-8)
    mov = g_mag > 0.5
    if mov.any():
        cos = ((px * gx).sum(dim=1) / (p_mag * g_mag + 1e-6))[mov].cpu().numpy()
    else:
        cos = np.zeros((0,), dtype=np.float32)
    return epe, zero_epe, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", "--ckpt-dir", dest="out_dir", required=True)
    ap.add_argument("--meta-npz", default="")
    ap.add_argument("--save-prefix", default="wm_v33")
    ap.add_argument("--z-cache-path", default="")
    ap.add_argument("--depth-cue-cache-path", default="")
    ap.add_argument("--flow-cache-path", default="")
    ap.add_argument("--vision-ckpt", default="")
    ap.add_argument("--bundle-dir", default="")
    ap.add_argument("--gcs-dir", default="")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--val-max-samples", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--extract-batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--tier2-risk-w", type=float, default=4.0, help="Gentle Tier-2 crash weight (default 4.0)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--flow-workers", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vision_ckpt = args.vision_ckpt if args.vision_ckpt else os.path.join(args.out_dir, "vision_v31_best.pt")

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # Step 2A: Reuse z_wm & student_depth_cue_v32 + extract DIS backward optical flow (1f/5f/10f)
    z_path, dc_path, shared_decoder = extract_zwm_student_depth_and_decoder(
        args.cache_dir, vision_ckpt, device,
        batch_size=args.extract_batch_size,
        meta_npz=args.meta_npz,
        z_cache_path=args.z_cache_path,
        depth_cue_cache_path=args.depth_cue_cache_path,
    )
    flow_path, flow_valid_path = extract_dis_flow_cache(
        args.cache_dir, meta_npz=args.meta_npz, flow_cache_path=args.flow_cache_path, num_workers=args.flow_workers
    )

    ds_tr = V33WorldModelDataset(args.cache_dir, z_path, dc_path, flow_path, flow_valid_path, bundle_dir=args.bundle_dir, split=0, meta_npz=args.meta_npz)
    ds_va = V33WorldModelDataset(args.cache_dir, z_path, dc_path, flow_path, flow_valid_path, bundle_dir=args.bundle_dir, split=1, meta_npz=args.meta_npz)
    if len(ds_va) == 0:
        print("[Stage2 V3.3][WARN] Val split empty; falling back to split=0 subset for validation.", flush=True)
        ds_va = ds_tr

    va_indices = build_deterministic_val_indices(ds_va, val_max_samples=args.val_max_samples)
    ds_va_sub = torch.utils.data.Subset(ds_va, va_indices)
    va_g = np.array([ds_va.valid_idx[k] for k in va_indices], dtype=np.int64)
    va_n_crash = int(((ds_va.has_risk_lbl[va_g] == 1) & (ds_va.risk05[va_g] == 1)).sum())
    va_n_btn = int(((ds_va.has_buttons[va_g] == 1) & (ds_va.policy_weight[va_g] > 0.05) & (ds_va.act16[va_g, 6:16].sum(axis=1) > 0.5)).sum())

    btn_pw = ds_tr.compute_btn_pos_weight().to(device)
    dl_va = DataLoader(ds_va_sub, batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"))
    va_cal_indices = np.linspace(0, len(ds_va) - 1, min(args.val_max_samples, len(ds_va)), dtype=int).tolist()
    dl_va_cal = DataLoader(torch.utils.data.Subset(ds_va, va_cal_indices), batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 4), pin_memory=(device.type == "cuda"))

    flat_sampler = FlatStratifiedBatchSampler(
        dataset=ds_tr,
        batch_size=args.batch_size,
        samples_per_epoch=min(args.samples_per_epoch, max(len(ds_tr), args.batch_size)),
    )

    model = WorldModelV33_FlowWarp_PhysRisk(dropout=0.30).to(device)
    grid_144 = make_align_corners_false_grid(SEM_H, SEM_W, device=device, dtype=torch.float32)

    phys_risk_params = [p for n, p in model.named_parameters() if n.startswith("phys_risk_net.")]
    base_params = [p for n, p in model.named_parameters() if not n.startswith("phys_risk_net.")]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "weight_decay": 2.5e-2},
            {"params": phys_risk_params, "weight_decay": 5e-3},
        ],
        lr=args.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_risk_p = sum(p.numel() for p in phys_risk_params)
    print(
        f"[V3.3 Stage2] WorldModelV33_FlowWarp_PhysRisk ({n_params:.3f}M | phys_risk={n_risk_p:,} params) | "
        f"train={len(ds_tr):,} | val={len(ds_va_sub):,} (ALL crash={va_n_crash}, ALL btn_pos={va_n_btn}) | "
        f"flat_quotas={flat_sampler.get_quotas()} | tier2_w={args.tier2_risk_w}",
        flush=True,
    )

    best_score = -1e9
    best_ckpt_path = os.path.join(args.out_dir, f"{args.save_prefix}_best.pt")
    hist_path = os.path.join(args.out_dir, "stage2_v33_history.json" if args.save_prefix == "wm_v33" else f"stage2_{args.save_prefix}_history.json")
    hist_compat_path = os.path.join(args.out_dir, "stage2_history.json")
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        flat_sampler.set_epoch(ep)
        dl_tr = DataLoader(ds_tr, batch_sampler=flat_sampler, num_workers=args.workers, pin_memory=(device.type == "cuda"))

        model.train()
        shared_decoder.eval()
        tr_logs = []
        for batch in dl_tr:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss, lg = compute_v33_wm_loss(
                model, shared_decoder, b, btn_pw, grid_144, amp_dtype, device.type,
                tier2_risk_w=args.tier2_risk_w, run_rollout_and_cf=True,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_logs.append(lg)
        sched.step()

        # Deterministic Validation
        model.eval()
        shared_decoder.eval()
        va_logs = []
        r_logits, r_gts, r_softs = [], [], []
        b_logits, b_gts = [], []
        m_logits, m_gts, m_ang_errs = [], [], []
        tri_sup_probs = []
        act_maes, sp_v_errs, sp_c_errs = [], [], []
        epe1_l, epe5_l, epe10_l, z5_l, z10_l = [], [], [], [], []
        cos1_l, cos5_l, cos10_l = [], [], []
        ssim_w1_l, ssim_c1_l, ssim_b1_l = [], [], []
        ssim_w5_l, ssim_c5_l, ssim_b5_l = [], [], []
        acc_pred_l, acc_gt_l = [], []

        with torch.no_grad():
            for batch in dl_va:
                b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                _, lg, out, pred_rgb_1, flow_5f, flow_10f, warp_1, warp_5 = compute_v33_wm_loss(
                    model, shared_decoder, b, btn_pw, grid_144, amp_dtype, device.type,
                    tier2_risk_w=args.tier2_risk_w, run_rollout_and_cf=True, return_preds=True,
                )
                va_logs.append(lg)

                # Flow EPE & Cosine similarity (1f / 5f / 10f)
                e1, _, c1 = _flow_epe_and_cos(out["flow_1f"], b["flow_gt_1f"], b["valid_f1"])
                e5, z5, c5 = _flow_epe_and_cos(flow_5f, b["flow_gt_5f"], b["valid_f5"])
                e10, z10, c10 = _flow_epe_and_cos(flow_10f, b["flow_gt_10f"], b["valid_f10"])
                if len(e1): epe1_l.append(e1)
                if len(e5): epe5_l.append(e5); z5_l.append(z5)
                if len(e10): epe10_l.append(e10); z10_l.append(z10)
                if len(c1): cos1_l.append(c1)
                if len(c5): cos5_l.append(c5)
                if len(c10): cos10_l.append(c10)

                # Acceleration / inertia correlation: (flow_5f/dt5 - flow_1f/dt1) vs GT!
                am = (b["valid_f1"].squeeze(-1) > 0.5) & (b["valid_f5"].squeeze(-1) > 0.5)
                if am.any():
                    dt1 = b["dt_next"][am].float().clamp(0.02, 0.35).view(-1, 1, 1, 1)
                    dt5 = b["dt_next5"][am].float().clamp(0.08, 1.20).view(-1, 1, 1, 1)
                    ap_v = (flow_5f.float()[am] / dt5 - out["flow_1f"].float()[am] / dt1).mean(dim=(2, 3))
                    ag_v = (b["flow_gt_5f"].float()[am] / dt5 - b["flow_gt_1f"].float()[am] / dt1).mean(dim=(2, 3))
                    acc_pred_l.append(ap_v.cpu().numpy().reshape(-1))
                    acc_gt_l.append(ag_v.cpu().numpy().reshape(-1))

                # Uncheatable SSIM vs Copy-Last AND Dumb-Blur(x_t) at +1f and +5f!
                now_144 = b["img_now_144"].float()
                blur_144 = dumb_blur_torch(now_144)
                gt1_144 = b["img_next_144"].float()
                gt5_144 = b["img_next5_144"].float()
                m1 = b["valid_f1"].squeeze(-1) > 0.5
                if m1.any():
                    ssim_w1_l.append(ssim_batch_torch(warp_1.float().clamp(0, 1)[m1], gt1_144[m1]).cpu().numpy())
                    ssim_c1_l.append(ssim_batch_torch(now_144[m1], gt1_144[m1]).cpu().numpy())
                    ssim_b1_l.append(ssim_batch_torch(blur_144[m1], gt1_144[m1]).cpu().numpy())
                m5 = b["valid_f5"].squeeze(-1) > 0.5
                if m5.any():
                    ssim_w5_l.append(ssim_batch_torch(warp_5.float().clamp(0, 1)[m5], gt5_144[m5]).cpu().numpy())
                    ssim_c5_l.append(ssim_batch_torch(now_144[m5], gt5_144[m5]).cpu().numpy())
                    ssim_b5_l.append(ssim_batch_torch(blur_144[m5], gt5_144[m5]).cpu().numpy())

                pm = b["policy_weight"].float() > 0.05
                if pm.any():
                    act_maes.append((out["act_cont"].float()[pm] - b["a_target"][:, :6].float()[pm]).abs().mean(dim=-1).cpu().numpy())
                sp_m = b["has_speed_lbl"].squeeze(-1) > 0.5
                if sp_m.any():
                    sp_p = out["ego_speed"].float()[sp_m]
                    sp_g = b["ego_speed_gt"].float()[sp_m]
                    sp_v_errs.append((sp_p[:, 0] - sp_g[:, 0]).abs().cpu().numpy())
                    sp_c_errs.append((sp_p[:, 1] - sp_g[:, 1]).abs().cpu().numpy())
                rm = b["has_risk_lbl"].squeeze(-1) > 0.5
                if rm.any():
                    r_logits.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                    r_gts.append(b["risk"].squeeze(-1).float()[rm].cpu().numpy())
                    r_softs.append(b["risk_soft"].squeeze(-1).float()[rm].cpu().numpy())
                bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
                if bm.any():
                    b_logits.append(out["act_btn_logits"].float()[bm].cpu().numpy())
                    b_gts.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy())
                m_logits.append(out["mem_hit_logit"].squeeze(-1).float().cpu().numpy())
                m_gts.append(b["mem_hit_gt"].squeeze(-1).float().cpu().numpy())
                pos_m = b["mem_hit_gt"].squeeze(-1) > 0.5
                if pos_m.any():
                    cos_v = (out["mem_target_bearing"].float()[pos_m] * b["mem_bearing_gt"].float()[pos_m]).sum(dim=-1).clamp(-1.0, 1.0)
                    m_ang_errs.append(torch.rad2deg(torch.acos(cos_v)).cpu().numpy())
                ts_m = b["tri_suppress"] > 0.5
                if ts_m.any():
                    tri_sup_probs.append(torch.sigmoid(out["act_btn_logits"].float()[ts_m, BTN_IDX_TRIANGLE]).cpu().numpy())

        vm = {k: round(float(np.mean([d[k] for d in va_logs])), 4) for k in va_logs[0]}
        tm_loss = round(float(np.mean([d["loss"] for d in tr_logs])), 4) if tr_logs else 0.0

        epe1 = float(np.mean(np.concatenate(epe1_l))) if epe1_l else 0.0
        epe5 = float(np.mean(np.concatenate(epe5_l))) if epe5_l else 0.0
        epe10 = float(np.mean(np.concatenate(epe10_l))) if epe10_l else 0.0
        zepe5 = float(np.mean(np.concatenate(z5_l))) if z5_l else 0.0
        zepe10 = float(np.mean(np.concatenate(z10_l))) if z10_l else 0.0
        cos1 = float(np.mean(np.concatenate(cos1_l))) if cos1_l else 0.0
        cos5 = float(np.mean(np.concatenate(cos5_l))) if cos5_l else 0.0
        cos10 = float(np.mean(np.concatenate(cos10_l))) if cos10_l else 0.0

        sw1 = float(np.mean(np.concatenate(ssim_w1_l))) if ssim_w1_l else 0.0
        sc1 = float(np.mean(np.concatenate(ssim_c1_l))) if ssim_c1_l else 0.0
        sb1 = float(np.mean(np.concatenate(ssim_b1_l))) if ssim_b1_l else 0.0
        sw5 = float(np.mean(np.concatenate(ssim_w5_l))) if ssim_w5_l else 0.0
        sc5 = float(np.mean(np.concatenate(ssim_c5_l))) if ssim_c5_l else 0.0
        sb5 = float(np.mean(np.concatenate(ssim_b5_l))) if ssim_b5_l else 0.0

        if acc_pred_l:
            ap_all = np.concatenate(acc_pred_l)
            ag_all = np.concatenate(acc_gt_l)
            if np.std(ap_all) > 1e-6 and np.std(ag_all) > 1e-6:
                accel_corr = float(np.corrcoef(ap_all, ag_all)[0, 1])
            else:
                accel_corr = 0.0
        else:
            accel_corr = 0.0

        rl = np.concatenate(r_logits) if r_logits else np.zeros((1,))
        rg = np.concatenate(r_gts) if r_gts else np.zeros((1,))
        rs = np.concatenate(r_softs) if r_softs else rg
        rp = 1.0 / (1.0 + np.exp(-np.clip(rl, -20, 20)))
        r_auc = tie_safe_auroc_np(rp, rg)
        r_auc_soft = tie_safe_auroc_np(rp, (rs >= 0.40).astype(np.float32))
        t2_mask = rg > 0.5
        val_risk_tier2_p50 = float(np.median(rp[t2_mask])) if np.any(t2_mask) else 0.0
        if r_logits:
            val_risk_bce = float(F.binary_cross_entropy_with_logits(
                torch.from_numpy(rl.astype(np.float64)),
                torch.from_numpy(np.clip(rs.astype(np.float64), 0.0, 1.0)),
            ).item())
            val_risk_mae = float(np.mean(np.abs(rp - np.clip(rs, 0.0, 1.0))))
        else:
            val_risk_bce = val_risk_mae = 0.0

        val_act_mae = float(np.mean(np.concatenate(act_maes))) if act_maes else 0.0
        val_ego_speed_mae = float(np.mean(np.concatenate(sp_v_errs))) if sp_v_errs else 0.0
        val_closing_rate_mae = float(np.mean(np.concatenate(sp_c_errs))) if sp_c_errs else 0.0

        bl = np.concatenate(b_logits, axis=0) if b_logits else np.zeros((1, NUM_BUTTONS))
        bg = np.concatenate(b_gts, axis=0) if b_gts else np.zeros((1, NUM_BUTTONS))
        bp = 1.0 / (1.0 + np.exp(-np.clip(bl, -20, 20)))
        btn_prauc = average_precision_np(bp, bg)
        per_btn_aps = [average_precision_np(bp[:, c], bg[:, c]) for c in range(NUM_BUTTONS) if (bg[:, c] > 0.5).sum() > 0]
        btn_prauc_macro = float(np.mean(per_btn_aps)) if per_btn_aps else 0.0
        btn_top1_active, btn_cossim_active = button_active_metrics_np(bp, bg)
        b_f1, _, _ = bin_f1_np(bp, bg, 0.5)

        ml = np.concatenate(m_logits) if m_logits else np.zeros((1,))
        mg = np.concatenate(m_gts) if m_gts else np.zeros((1,))
        m_auc = tie_safe_auroc_np(1.0 / (1.0 + np.exp(-np.clip(ml, -20, 20))), mg)
        mem_ang_deg = float(np.mean(np.concatenate(m_ang_errs))) if m_ang_errs else 90.0
        tri_arr = np.concatenate(tri_sup_probs) if tri_sup_probs else np.zeros((0,), dtype=np.float32)
        tri_ft = float((tri_arr > 0.5).mean()) if len(tri_arr) > 0 else 0.0
        tri_mean_p = float(tri_arr.mean()) if len(tri_arr) > 0 else 0.0

        # V3.3 Uncheatable Composite Score (#296): requires WarpSSIM1 > Copy-Last, WarpSSIM5 > max(Copy, Blur),
        # caps CF bonus at 0.85 so blowing up CF can never override flow/warp physics!
        ssim1_gain = sw1 - sc1
        ssim5_gain = sw5 - max(sc5, sb5)
        score = round(
            0.20 * vm["psnr_pred"]
            + 4.0 * ssim1_gain
            + 6.0 * ssim5_gain
            - 0.35 * epe1
            - 0.25 * epe5
            + 1.0 * cos5
            + 0.6 * accel_corr
            + 0.5 * min(vm["cf_win"], 0.85)
            + 0.5 * min(vm["cf5_win"], 0.85)
            + 1.0 * r_auc
            + 1.0 * r_auc_soft
            - 1.2 * val_risk_bce
            + 0.9 * btn_prauc
            + 0.6 * m_auc
            - 0.02 * mem_ang_deg
            - 2.5 * val_act_mae
            - 1.2 * val_ego_speed_mae
            - 1.5 * tri_ft,
            4,
        )
        row = {
            "epoch": ep,
            "sec": round(time.time() - t0, 1),
            "train_loss": tm_loss,
            "val": vm,
            "val_z_psnr": vm["psnr_pred"],
            "val_flow_epe_1f": round(epe1, 3),
            "val_flow_epe_5f": round(epe5, 3),
            "val_flow_epe_10f": round(epe10, 3),
            "val_flow_zero_epe_5f": round(zepe5, 3),
            "val_flow_zero_epe_10f": round(zepe10, 3),
            "val_flow_cos_1f": round(cos1, 4),
            "val_flow_cos_5f": round(cos5, 4),
            "val_flow_cos_10f": round(cos10, 4),
            "val_warp_ssim_1f": round(sw1, 4),
            "val_copy_ssim_1f": round(sc1, 4),
            "val_blur_ssim_1f": round(sb1, 4),
            "val_warp_ssim_5f": round(sw5, 4),
            "val_copy_ssim_5f": round(sc5, 4),
            "val_blur_ssim_5f": round(sb5, 4),
            "val_accel_corr": round(accel_corr, 4),
            "val_cf_win": vm["cf_win"],
            "val_cf_flow_delta": vm["cf_flow_delta"],
            "val_cf5_win": vm["cf5_win"],
            "val_cf5_flow_delta": vm["cf5_flow_delta"],
            "val_act_mae": round(val_act_mae, 4),
            "val_ego_speed_mae": round(val_ego_speed_mae, 4),
            "val_closing_rate_mae": round(val_closing_rate_mae, 4),
            "val_risk_bce": round(val_risk_bce, 4),
            "val_risk_mae": round(val_risk_mae, 4),
            "val_risk_auc": round(r_auc, 4),
            "val_risk_auc_soft": round(r_auc_soft, 4),
            "val_risk_tier2_p50": round(val_risk_tier2_p50, 4),
            "val_btn_prauc": round(btn_prauc, 4),
            "val_btn_prauc_macro": round(btn_prauc_macro, 4),
            "val_btn_top1_active": round(btn_top1_active, 4),
            "val_btn_cossim_active": round(btn_cossim_active, 4),
            "val_btn_f1": round(b_f1, 4),
            "val_mem_hit_auroc": round(m_auc, 4),
            "val_mem_ang_err_deg": round(mem_ang_deg, 2),
            "val_tri_sup_leak": round(tri_ft, 4),
            "val_tri_sup_mean_p": round(tri_mean_p, 4),
            "score": score,
        }
        history.append(row)
        print(
            f"[Stage2 V3.3 Ep {ep:02d}/{args.epochs}] ({row['sec']}s) tr={tm_loss:.3f} score={score:.3f} | "
            f"EPE 1/5/10={epe1:.2f}/{epe5:.2f}/{epe10:.2f}px (Zero5={zepe5:.2f}) Cos5={cos5:.3f} AccR={accel_corr:.3f} | "
            f"WSSIM 1f={sw1:.3f}({sw1-sc1:+.3f}) 5f={sw5:.3f}(Cp={sc5:.3f},Bl={sb5:.3f}) | "
            f"CF1={vm['cf_win']*100:.1f}%(d={vm['cf_flow_delta']:.4f}) CF5={vm['cf5_win']*100:.1f}%(d={vm['cf5_flow_delta']:.4f}) | "
            f"ActMAE={val_act_mae:.4f} SpMAE={val_ego_speed_mae:.4f} | "
            f"PhysRisk11 BCE={val_risk_bce:.4f} AUC={r_auc:.3f}/{r_auc_soft:.3f} T2p50={val_risk_tier2_p50:.3f} | "
            f"BtnAP={btn_prauc:.3f} Mem={mem_ang_deg:.1f}deg TriLeak={tri_ft*100:.2f}%",
            flush=True,
        )

        if score > best_score:
            best_score = score
            torch.save(
                {
                    "arch": "WorldModelV33_FlowWarp_PhysRisk",
                    "variant": "v33",
                    "depth_cue_dim": DEPTH_CUE_DIM,
                    "phys_risk_dim": PHYS_RISK_DIM,
                    "model": model.state_dict(),
                    "epoch": ep,
                    "score": score,
                    "val_metrics": row,
                },
                best_ckpt_path,
            )

        for hp in (hist_path, hist_compat_path):
            with open(hp, "w") as f:
                json.dump(history, f, indent=2)

        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            render_stage2_v33_preview(model, shared_decoder, ds_va, grid_144, device, args.out_dir, f"ep{ep:02d}", args.gcs_dir)
            if args.gcs_dir:
                subprocess.run(["gsutil", "-q", "cp", hist_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)

    # =========================================================================
    # Post-hoc Validation Temperature Scaling on UNBIASED uniform `dl_va_cal`
    # =========================================================================
    ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    r_l, r_g_soft, b_l, b_g, m_l, m_g = [], [], [], [], [], []
    with torch.no_grad():
        for batch in dl_va_cal:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rc, rs = compute_continuous_rope(b["dt_seq"], 64)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    b["z_seq"], b["a_hist"], b["dt_seq"], rc, rs, b["vm"],
                    b["ivec"], b["nav_hint"], b["dt_next"],
                    b["obj_mem_slots"], b["obj_mem_mask"],
                    depth_cue=b["depth_cue"], a_exec=b["a_target"],
                )
            rm = b["has_risk_lbl"].squeeze(-1) > 0.5
            if rm.any():
                r_l.append(out["risk_05s_logit"].squeeze(-1).float()[rm].cpu().numpy())
                r_g_soft.append(b["risk_soft"].squeeze(-1).float()[rm].cpu().numpy())
            bm = (b["has_buttons"] > 0.5) & (b["policy_weight"] > 0.05)
            if bm.any():
                b_l.append(out["act_btn_logits"].float()[bm].cpu().numpy().reshape(-1))
                b_g.append(b["a_target"][:, 6:16].float()[bm].cpu().numpy().reshape(-1))
            m_l.append(out["mem_hit_logit"].squeeze(-1).float().cpu().numpy())
            m_g.append(b["mem_hit_gt"].squeeze(-1).float().cpu().numpy())

    tr_t, rn0, rn1 = fit_temperature_1d(np.concatenate(r_l), np.concatenate(r_g_soft), soft=True) if r_l else (1.0, 0.0, 0.0)
    tb_t, bn0, bn1 = fit_temperature_1d(np.concatenate(b_l), np.concatenate(b_g), soft=False) if b_l else (1.0, 0.0, 0.0)
    tm_t, mn0, mn1 = fit_temperature_1d(np.concatenate(m_l), np.concatenate(m_g), soft=False) if m_l else (1.0, 0.0, 0.0)

    model.temp_risk.fill_(tr_t)
    model.temp_btn.fill_(tb_t)
    model.temp_mem.fill_(tm_t)
    ck["model"] = model.state_dict()
    ck["calibration"] = {
        "temp_risk": round(tr_t, 4), "risk_nll_before_after": [round(rn0, 4), round(rn1, 4)],
        "temp_btn": round(tb_t, 4), "btn_nll_before_after": [round(bn0, 4), round(bn1, 4)],
        "temp_mem": round(tm_t, 4), "mem_nll_before_after": [round(mn0, 4), round(mn1, 4)],
    }
    torch.save(ck, best_ckpt_path)
    render_stage2_v33_preview(model, shared_decoder, ds_va, grid_144, device, args.out_dir, "final", args.gcs_dir)

    print(f"[V3.3 Stage2 DONE] Calibrated & Saved {best_ckpt_path} | best_ep={ck['epoch']} | {json.dumps(ck['calibration'])}", flush=True)
    if args.gcs_dir:
        subprocess.run(["gsutil", "-q", "cp", best_ckpt_path, f"{args.gcs_dir.rstrip('/')}/checkpoints/"], check=False)
        subprocess.run(["gsutil", "-q", "cp", hist_path, f"{args.gcs_dir.rstrip('/')}/logs/"], check=False)


if __name__ == "__main__":
    main()
