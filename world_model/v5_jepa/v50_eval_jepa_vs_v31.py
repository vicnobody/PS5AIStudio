#!/usr/bin/env python3
"""
v50_eval_jepa_vs_v31.py — V5.0 JEPA Stage 1+2 Go/No-Go Gate & Paper-Grade Comparison Evaluator.

Compares distilled `VisionV50_JEPADistilled` (10.59M, 1.86 ms M4 Pure-ANE) apples-to-apples against
frozen `VisionV31` (`VisionV3_ConvNeXtFemto`, 5.46M) across ALL 5 held-out dataset categories:
  1. `day_highway`
  2. `night_driving`
  3. `human_masterclass`
  4. `turns_intersections`
  5. `obstacles_water_surv`

Across ALL 4 Scientific Benchmark Axes:
  1. **Decoder PSNR / SNR & SSIM + Full-Res (`512x288` tiles) Visual Comparison Sheets**
     (`Real RGB | VisionV31 Recon | VisionV50 Stop-Grad Recon | VisionV31 Depth | VisionV50 Depth | z_jepa PCA`).
  2. **Depth MAE & `δ < 1.25`** strictly against genuine `DepthAnythingV2 Teacher-L` (`teacher_depth_144x256.f16`).
  3. **Dynamic Predictive Linear Probe (`z_t -> future +5f optical flow / object motion`)**:
     Closed-form Ridge probe fit strictly on `split=0` and evaluated on held-out `split=1` (`EPE px`, `R²`, `mag r`).
  4. **Occlusion & Photometric Constancy Probe**:
     Central `25%` spatial occlusion resilience (stateful `VisionV50` with `prev_z_jepa` vs stateless `VisionV31`)
     + dusk/headlight photometric brightness constancy (`0.72x` / `1.25x`).

Produces:
  - Standalone Markdown report: `<out-dir>/v50_jepa_vs_v31_benchmark_report.md`
  - Machine-readable Hard Go/No-Go verdict: `<out-dir>/v50_go_nogo_gate.json` (`GO_STAGE3` vs `HALT_SAVE_COMPUTE`)
  - 5 Full-Resolution Visual Comparison Sheets: `<out-dir>/sheet_<category>.png`

Usage:
  world_model/.venv_v40/bin/python world_model/v5_jepa/v50_eval_jepa_vs_v31.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

if "--device" in sys.argv:
    try:
        _di = sys.argv.index("--device")
        if _di + 1 < len(sys.argv) and sys.argv[_di + 1].strip().lower() == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
    except Exception:
        pass
elif "--self-test" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V5_DIR = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.abspath(os.path.join(V5_DIR, "..", "v3_pipeline"))
V3_DIR_VM = os.path.expanduser("~/v40_train_workspace/v3_pipeline")
for _p in (V5_DIR, V3_DIR, V3_DIR_VM):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from models_v3 import (
    IMG_H,
    IMG_W,
    SEM_H,
    SEM_W,
    WM_CH,
    WM_H,
    WM_W,
    VisionV3_ConvNeXtFemto,
)
from v50_jepa_extract_teacher import discover_meta_npz
from v50_models import DEFAULT_V50_PRESET, VisionV50_JEPADistilled

BENCH_CATEGORIES: List[Tuple[str, str]] = [
    ("day_highway", "Daytime Road & Highway Driving"),
    ("night_driving", "Night & Dusk Driving / Theft"),
    ("human_masterclass", "Human Masterclass Demonstrations"),
    ("turns_intersections", "High-Yaw Turns & Intersections"),
    ("obstacles_water_surv", "Close Obstacles, Risk, Water & Survival"),
]

# Map locked `v40_val50_manifest.json` category keys cleanly onto our 5 benchmark categories
MANIFEST_KEY_MAP: Dict[str, str] = {
    "cat1_day_highway": "day_highway",
    "cat2_night_driving": "night_driving",
    "cat3_human_masterclass": "human_masterclass",
    "cat4_turns_intersections": "turns_intersections",
    "cat5_obstacles_water_surv": "obstacles_water_surv",
    "day_highway": "day_highway",
    "night_driving": "night_driving",
    "human_masterclass": "human_masterclass",
    "turns_intersections": "turns_intersections",
    "obstacles_water_surv": "obstacles_water_surv",
}

FLOW_SRC_W = float(IMG_W)
FLOW_SRC_H = float(IMG_H)


class BenchmarkShardView:
    """Read-only shard reader supporting RGB, Teacher-L depth, DIS +5f flow, and V4.0 metadata."""

    def __init__(self, name: str, shard_dir: str, has_real_depth_teacher: bool = True):
        self.name = name
        self.shard_dir = os.path.abspath(os.path.expanduser(shard_dir))
        self.meta_path = discover_meta_npz(self.shard_dir)
        raw = np.load(self.meta_path, allow_pickle=True)
        self.n = int(raw["total_n"]) if "total_n" in raw.files else int(len(raw["ep_id"]))

        self.ep_id = np.asarray(raw["ep_id"][: self.n], dtype=np.int64)
        self.split_id = np.asarray(raw["split_id"][: self.n], dtype=np.uint8) if "split_id" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.ts_sec = np.asarray(raw["ts_sec"][: self.n], dtype=np.float32) if "ts_sec" in raw.files else (np.arange(self.n, dtype=np.float32) * 0.04)
        self.drop_mask = (np.asarray(raw["drop_frame_mask"][: self.n]) != 0).astype(np.uint8) if "drop_frame_mask" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.is_human = (np.asarray(raw["is_human_demo"][: self.n]) != 0).astype(np.uint8) if "is_human_demo" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.risk05 = (np.asarray(raw["risk_05s"][: self.n]) != 0).astype(np.uint8) if "risk_05s" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.is_water = (np.asarray(raw["is_water_scene"][: self.n]) != 0).astype(np.uint8) if "is_water_scene" in raw.files else np.zeros((self.n,), dtype=np.uint8)
        self.act16 = np.asarray(raw["act16"][: self.n], dtype=np.float32) if "act16" in raw.files else np.zeros((self.n, 16), dtype=np.float32)
        self.flow_yaw = np.asarray(raw["flow_yaw_rate"][: self.n], dtype=np.float32) if "flow_yaw_rate" in raw.files else np.zeros((self.n,), dtype=np.float32)

        fr_p = os.path.join(self.shard_dir, "frames_288x512_rgb.u8")
        self.frames = np.memmap(fr_p, dtype=np.uint8, mode="r", shape=(self.n, IMG_H, IMG_W, 3))

        self.dep_mm: Optional[np.memmap] = None
        dep_p = os.path.join(self.shard_dir, "teacher_depth_144x256.f16")
        if has_real_depth_teacher and os.path.isfile(dep_p) and os.path.getsize(dep_p) == self.n * SEM_H * SEM_W * 2:
            self.dep_mm = np.memmap(dep_p, dtype=np.float16, mode="r", shape=(self.n, SEM_H, SEM_W))

        self.flow_mm: Optional[np.memmap] = None
        self.flow_val_mm: Optional[np.memmap] = None
        for fn in ("dis_flow_gt_v40.f16", "dis_flow_gt_v33.f16"):
            fp = os.path.join(self.shard_dir, fn)
            fvp = os.path.splitext(fp)[0] + "_valid.u8"
            if (
                os.path.isfile(fp)
                and os.path.isfile(fvp)
                and os.path.getsize(fp) == self.n * 3 * 2 * WM_H * WM_W * 2
                and os.path.getsize(fvp) == self.n * 3
            ):
                self.flow_mm = np.memmap(fp, dtype=np.float16, mode="r", shape=(self.n, 3, 2, WM_H, WM_W))
                self.flow_val_mm = np.memmap(fvp, dtype=np.uint8, mode="r", shape=(self.n, 3))
                break

    def prev_valid_index(self, i: int) -> Tuple[int, float, float]:
        """Return `(prev_idx, dt_prev, prev_valid)` strictly within same ep/split & non-dropped."""
        j = i - 1
        if (
            j >= 0
            and self.ep_id[j] == self.ep_id[i]
            and self.split_id[j] == self.split_id[i]
            and self.drop_mask[j] == 0
        ):
            dt = float(self.ts_sec[i] - self.ts_sec[j])
            dt = float(np.clip(dt, 0.015, 1.0)) if dt > 1e-4 else 0.04
            return j, dt, 1.0
        return i, 0.04, 0.0


def _compute_ssim_np(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> float:
    """Standard single-scale SSIM in [0, 1] on float32 [H, W, 3] images in [0, 1]."""
    p = pred_hwc.astype(np.float64)
    g = gt_hwc.astype(np.float64)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_p = cv2.GaussianBlur(p, (7, 7), 1.5)
    mu_g = cv2.GaussianBlur(g, (7, 7), 1.5)
    s_pp = cv2.GaussianBlur(p * p, (7, 7), 1.5) - mu_p * mu_p
    s_gg = cv2.GaussianBlur(g * g, (7, 7), 1.5) - mu_g * mu_g
    s_pg = cv2.GaussianBlur(p * g, (7, 7), 1.5) - mu_p * mu_g
    num = (2.0 * mu_p * mu_g + c1) * (2.0 * s_pg + c2)
    den = (mu_p * mu_p + mu_g * mu_g + c1) * (s_pp + s_gg + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _compute_psnr_snr(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> Tuple[float, float]:
    diff = pred_hwc.astype(np.float64) - gt_hwc.astype(np.float64)
    mse = max(1e-10, float(np.mean(diff * diff)))
    psnr = float(-10.0 * math.log10(mse))
    sig_var = max(1e-8, float(np.var(gt_hwc.astype(np.float64))))
    snr = float(10.0 * math.log10(sig_var / mse))
    return psnr, snr


def _compute_depth_metrics(pred_hw: np.ndarray, gt_hw: np.ndarray) -> Tuple[float, float]:
    p = np.clip(pred_hw.astype(np.float64), 1e-3, 1.0)
    g = np.clip(gt_hw.astype(np.float64), 1e-3, 1.0)
    mae = float(np.mean(np.abs(p - g)))
    ratio = np.maximum(p / g, g / p)
    delta125 = float(np.mean(ratio < 1.25))
    return mae, delta125


def classify_frame_category(sh: BenchmarkShardView, idx: int) -> str:
    """Deterministic 5-category routing matching V4.0 Val50 audit buckets."""
    if sh.is_human[idx] != 0:
        return "human_masterclass"
    if sh.risk05[idx] != 0 or sh.is_water[idx] != 0:
        return "obstacles_water_surv"
    if abs(float(sh.act16[idx, 0])) >= 0.35 or abs(float(sh.flow_yaw[idx])) >= 0.30:
        return "turns_intersections"
    # Fast 8-row sky/mid luminance probe (~12 KB) to separate daytime highway vs night/dusk
    probe_rows = sh.frames[idx, 16:176:20, ::8, :]
    luma = float(np.mean(probe_rows)) / 255.0
    return "night_driving" if luma < 0.36 else "day_highway"


def select_stratified_frames(
    shards: Sequence[BenchmarkShardView],
    split: int,
    per_category: int,
    manifest_path: str = "",
) -> Dict[str, List[Tuple[int, int]]]:
    """Select stratified `(shard_idx, frame_idx)` lists for all 5 categories."""
    by_cat: Dict[str, List[Tuple[int, int]]] = {k: [] for k, _ in BENCH_CATEGORIES}

    if split == 1 and manifest_path and os.path.isfile(manifest_path):
        with open(manifest_path, "r") as f:
            man = json.load(f)
        shard_by_name = {sh.name: si for si, sh in enumerate(shards)}
        entries = man.get("frames") or man.get("selected") or []
        for row in entries:
            ck = MANIFEST_KEY_MAP.get(str(row.get("category", "")), "")
            sn = str(row.get("shard", row.get("shard_name", "")))
            fi = int(row.get("idx", row.get("frame_idx", -1)))
            if ck in by_cat and sn in shard_by_name and 0 <= fi < shards[shard_by_name[sn]].n:
                by_cat[ck].append((shard_by_name[sn], fi))
        if all(len(v) > 0 for v in by_cat.values()):
            return {k: v[:per_category] for k, v in by_cat.items()}

    # Auto-stratify deterministically across shards without heavy RGB reads
    cands: Dict[str, List[Tuple[int, int]]] = {k: [] for k, _ in BENCH_CATEGORIES}
    for si, sh in enumerate(shards):
        valid = np.where((sh.split_id == split) & (sh.drop_mask == 0))[0]
        if len(valid) == 0:
            continue
        # Subsample candidate scan evenly to at most 4,000 probes/shard -> <50 MB I/O even on 357K!
        if len(valid) > 4000:
            valid = valid[np.linspace(0, len(valid) - 1, 4000, dtype=int)]
        for fi in valid.tolist():
            cat = classify_frame_category(sh, fi)
            cands[cat].append((si, fi))

    # Backfill empty categories from largest pool only in tiny synthetic test shards
    all_pool = [x for lst in cands.values() for x in lst]
    for ck, _ in BENCH_CATEGORIES:
        pool = cands[ck] if cands[ck] else all_pool
        if not pool:
            continue
        if len(pool) <= per_category:
            by_cat[ck] = list(pool)
        else:
            picks = np.linspace(0, len(pool) - 1, per_category, dtype=int).tolist()
            by_cat[ck] = [pool[p] for p in picks]
    return by_cat


def _latent_to_pca_rgb(z_chw: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    c, h, w = z_chw.shape
    flat = z_chw.reshape(c, -1).T.astype(np.float32)
    flat = flat - flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    proj = (flat @ vt[:3].T).reshape(h, w, 3)
    lo, hi = np.percentile(proj, 2), np.percentile(proj, 98)
    proj = np.clip((proj - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    return cv2.resize((proj * 255.0).astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST)


def _depth_to_inferno_rgb(dep_hw: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    u8 = np.clip(dep_hw * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(cv2.resize(u8, (out_w, out_h), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _annotate_tile(rgb: np.ndarray, label: str, color: Tuple[int, int, int] = (235, 248, 255)) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (18, 22, 28), thickness=-1)
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)
    return out


def _fit_ridge_probe(X_tr: np.ndarray, Y_tr: np.ndarray, lam: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Ridge linear probe `(X -> Y)` with bias (`float64` numerically exact)."""
    x_mean = X_tr.mean(axis=0, keepdims=True).astype(np.float64)
    y_mean = Y_tr.mean(axis=0, keepdims=True).astype(np.float64)
    Xc = X_tr.astype(np.float64) - x_mean
    Yc = Y_tr.astype(np.float64) - y_mean
    D = Xc.shape[1]
    A = (Xc.T @ Xc) + lam * np.eye(D, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)  # [D, K]
    return W, x_mean, y_mean


def _eval_ridge_flow_probe(
    W: np.ndarray,
    x_mean: np.ndarray,
    y_mean: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
) -> Dict[str, float]:
    pred = (X_va.astype(np.float64) - x_mean) @ W + y_mean  # [N, 2*9*16]
    gt = Y_va.astype(np.float64)
    ss_res = float(np.sum((pred - gt) ** 2))
    ss_tot = float(np.sum((gt - gt.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    r2 = 1.0 - (ss_res / ss_tot)

    N = gt.shape[0]
    p_uv = pred.reshape(N, 2, 9, 16)
    g_uv = gt.reshape(N, 2, 9, 16)
    du = (p_uv[:, 0] - g_uv[:, 0]) * (FLOW_SRC_W * 0.5)
    dv = (p_uv[:, 1] - g_uv[:, 1]) * (FLOW_SRC_H * 0.5)
    epe_px = float(np.mean(np.sqrt(du * du + dv * dv + 1e-12)))

    p_mag = np.sqrt((p_uv[:, 0] * FLOW_SRC_W * 0.5) ** 2 + (p_uv[:, 1] * FLOW_SRC_H * 0.5) ** 2).mean(axis=(1, 2))
    g_mag = np.sqrt((g_uv[:, 0] * FLOW_SRC_W * 0.5) ** 2 + (g_uv[:, 1] * FLOW_SRC_H * 0.5) ** 2).mean(axis=(1, 2))
    if np.std(p_mag) > 1e-6 and np.std(g_mag) > 1e-6:
        mag_r = float(np.corrcoef(p_mag, g_mag)[0, 1])
    else:
        mag_r = 0.0
    return {"r2": round(r2, 4), "epe_px": round(epe_px, 3), "mag_pearson_r": round(mag_r, 4)}


def _pool_z_for_probe(z_bchw: torch.Tensor) -> np.ndarray:
    """Fair spatial pooling `64 x 18 x 32 -> 64 x 3 x 4` (768D) identical for BOTH V31 & V50!"""
    p = F.adaptive_avg_pool2d(z_bchw.float(), (3, 4)).flatten(1)
    return p.detach().cpu().numpy().astype(np.float32)


def _apply_center_occlusion(img_t: torch.Tensor) -> torch.Tensor:
    """Mask central 25% of frame (`y in [72..216], x in [128..384]`) simulating foreground occlusion."""
    occ = img_t.clone()
    h0, h1 = IMG_H // 4, (3 * IMG_H) // 4
    w0, w1 = IMG_W // 4, (3 * IMG_W) // 4
    occ[:, :, h0:h1, w0:w1] = 0.5
    return occ


def _apply_photometric_shift(img_t: torch.Tensor, scale: float) -> torch.Tensor:
    """Simulate dusk / headlight brightness shift while preserving physical scene geometry."""
    return (img_t * float(scale)).clamp(0.0, 1.0)


@torch.no_grad()
def evaluate_v50_vs_v31(
    shards: Sequence[BenchmarkShardView],
    vis_v31: VisionV3_ConvNeXtFemto,
    vis_v50: VisionV50_JEPADistilled,
    out_dir: str,
    device: torch.device,
    manifest_path: str = "",
    visual_per_cat: int = 10,
    probe_train_per_cat: int = 160,
    probe_val_per_cat: int = 80,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    vis_v31.eval().to(device)
    vis_v50.eval().to(device)

    vis_sel = select_stratified_frames(shards, split=1, per_category=visual_per_cat, manifest_path=manifest_path)
    probe_tr_sel = select_stratified_frames(shards, split=0, per_category=probe_train_per_cat)
    probe_va_sel = select_stratified_frames(shards, split=1, per_category=probe_val_per_cat)

    def _run_pair(sh: BenchmarkShardView, idx: int, img_override: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        j_prev, dt_p, pv = sh.prev_valid_index(idx)
        rgb_u8 = np.asarray(sh.frames[idx], dtype=np.uint8)
        prev_u8 = np.asarray(sh.frames[j_prev], dtype=np.uint8)
        img_t = img_override if img_override is not None else torch.from_numpy(rgb_u8.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
        prev_t = torch.from_numpy(prev_u8.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
        dt_t = torch.tensor([[dt_p]], dtype=torch.float32, device=device)
        pv_t = torch.tensor([[pv]], dtype=torch.float32, device=device)

        o31 = vis_v31(img_t, run_decoder=True)
        prev50 = vis_v50(prev_t, prev_z_jepa=None, dt_prev=dt_t, prev_valid=torch.zeros_like(pv_t))
        o50 = vis_v50(
            img_t,
            prev_z_jepa=prev50["z_jepa"],
            dt_prev=dt_t,
            prev_valid=pv_t,
            run_distill_heads=False,
            run_debug_decoder=True,
        )
        return {"rgb_u8": rgb_u8, "img_t": img_t, "o31": o31, "o50": o50}

    # =========================================================================
    # Axes 1 & 2: Visual Fidelity (PSNR/SNR/SSIM + Full-Res Sheets) & Depth MAE
    # =========================================================================
    cat_metrics: Dict[str, Dict[str, Any]] = {}
    sheet_paths: Dict[str, str] = {}

    all_v31_psnr, all_v31_snr, all_v31_ssim = [], [], []
    all_v50_psnr, all_v50_snr, all_v50_ssim = [], [], []
    all_v31_dmae, all_v31_d125, all_v50_dmae, all_v50_d125 = [], [], [], []
    all_v31_occ, all_v50_occ, all_v31_pho, all_v50_pho = [], [], [], []

    for cat_key, cat_title in BENCH_CATEGORIES:
        picks = vis_sel.get(cat_key, [])
        c_v31_psnr, c_v31_snr, c_v31_ssim = [], [], []
        c_v50_psnr, c_v50_snr, c_v50_ssim = [], [], []
        c_v31_dmae, c_v31_d125, c_v50_dmae, c_v50_d125 = [], [], [], []
        c_v31_occ, c_v50_occ, c_v31_pho, c_v50_pho = [], [], [], []
        sheet_rows: List[np.ndarray] = []

        for si, fi in picks:
            sh = shards[si]
            res = _run_pair(sh, fi)
            rgb_u8 = res["rgb_u8"]
            img_t = res["img_t"]
            o31, o50 = res["o31"], res["o50"]

            gt_144 = cv2.resize(rgb_u8, (SEM_W, SEM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            rec31 = o31["recon"][0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            rec50 = o50["debug_recon_rgb"][0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()

            p31, s31 = _compute_psnr_snr(rec31, gt_144)
            ss31 = _compute_ssim_np(rec31, gt_144)
            p50, s50 = _compute_psnr_snr(rec50, gt_144)
            ss50 = _compute_ssim_np(rec50, gt_144)

            c_v31_psnr.append(p31); c_v31_snr.append(s31); c_v31_ssim.append(ss31)
            c_v50_psnr.append(p50); c_v50_snr.append(s50); c_v50_ssim.append(ss50)

            dep31 = o31["depth"][0, 0].detach().cpu().clamp(0, 1).numpy()
            dep50 = o50["depth"][0, 0].detach().cpu().clamp(0, 1).numpy()
            d31_str = "no-gt"
            d50_str = "no-gt"
            if sh.dep_mm is not None:
                gt_dep = np.asarray(sh.dep_mm[fi], dtype=np.float32)
                m31, d1_31 = _compute_depth_metrics(dep31, gt_dep)
                m50, d1_50 = _compute_depth_metrics(dep50, gt_dep)
                c_v31_dmae.append(m31); c_v31_d125.append(d1_31)
                c_v50_dmae.append(m50); c_v50_d125.append(d1_50)
                d31_str = f"MAE={m31:.3f}"
                d50_str = f"MAE={m50:.3f}"

            # Axis 4: Spatial Occlusion & Photometric Constancy on the exact same frames!
            occ_t = _apply_center_occlusion(img_t)
            res_occ = _run_pair(sh, fi, img_override=occ_t)
            c31_occ = float(F.cosine_similarity(o31["z_wm"].flatten(1), res_occ["o31"]["z_wm"].flatten(1), dim=1).item())
            c50_occ = float(F.cosine_similarity(o50["z_jepa"].flatten(1), res_occ["o50"]["z_jepa"].flatten(1), dim=1).item())
            c_v31_occ.append(c31_occ)
            c_v50_occ.append(c50_occ)

            pho_dark = _run_pair(sh, fi, img_override=_apply_photometric_shift(img_t, 0.72))
            pho_bright = _run_pair(sh, fi, img_override=_apply_photometric_shift(img_t, 1.25))
            c31_ph = 0.5 * (
                float(F.cosine_similarity(o31["z_wm"].flatten(1), pho_dark["o31"]["z_wm"].flatten(1), dim=1).item())
                + float(F.cosine_similarity(o31["z_wm"].flatten(1), pho_bright["o31"]["z_wm"].flatten(1), dim=1).item())
            )
            c50_ph = 0.5 * (
                float(F.cosine_similarity(o50["z_jepa"].flatten(1), pho_dark["o50"]["z_jepa"].flatten(1), dim=1).item())
                + float(F.cosine_similarity(o50["z_jepa"].flatten(1), pho_bright["o50"]["z_jepa"].flatten(1), dim=1).item())
            )
            c_v31_pho.append(c31_ph)
            c_v50_pho.append(c50_ph)

            # Build full-res 6-column comparison row (`512x288` native per tile -> `3072` px wide!)
            t1 = _annotate_tile(rgb_u8, f"REAL [{sh.name}:{fi}]")
            t2 = _annotate_tile(
                cv2.resize((rec31 * 255.0).astype(np.uint8), (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR),
                f"V31 Recon | {p31:.2f}dB SSIM={ss31:.3f}",
            )
            t3 = _annotate_tile(
                cv2.resize((rec50 * 255.0).astype(np.uint8), (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR),
                f"V50 StopGrad | {p50:.2f}dB SSIM={ss50:.3f}",
                color=(130, 255, 180),
            )
            t4 = _annotate_tile(_depth_to_inferno_rgb(dep31, IMG_W, IMG_H), f"V31 Depth ({d31_str})")
            t5 = _annotate_tile(_depth_to_inferno_rgb(dep50, IMG_W, IMG_H), f"V50 Depth ({d50_str})", color=(130, 255, 180))
            t6 = _annotate_tile(
                _latent_to_pca_rgb(o50["z_jepa"][0].detach().cpu().numpy(), IMG_W, IMG_H),
                f"V50 z_jepa PCA | occ={c50_occ:.3f} vs {c31_occ:.3f}",
                color=(150, 220, 255),
            )
            sheet_rows.append(np.concatenate([t1, t2, t3, t4, t5, t6], axis=1))

        if sheet_rows:
            banner = np.full((64, IMG_W * 6, 3), (20, 24, 30), dtype=np.uint8)
            cv2.putText(
                banner,
                f"V5.0 JEPA vs VisionV31 | {cat_title} ({len(sheet_rows)} unseen val frames)",
                (16, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.05,
                (235, 248, 255),
                2,
                cv2.LINE_AA,
            )
            canvas = np.concatenate([banner] + sheet_rows, axis=0)
            sp = os.path.join(out_dir, f"sheet_{cat_key}.png")
            cv2.imwrite(sp, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            sheet_paths[cat_key] = sp

        all_v31_psnr.extend(c_v31_psnr); all_v31_snr.extend(c_v31_snr); all_v31_ssim.extend(c_v31_ssim)
        all_v50_psnr.extend(c_v50_psnr); all_v50_snr.extend(c_v50_snr); all_v50_ssim.extend(c_v50_ssim)
        all_v31_dmae.extend(c_v31_dmae); all_v31_d125.extend(c_v31_d125)
        all_v50_dmae.extend(c_v50_dmae); all_v50_d125.extend(c_v50_d125)
        all_v31_occ.extend(c_v31_occ); all_v50_occ.extend(c_v50_occ)
        all_v31_pho.extend(c_v31_pho); all_v50_pho.extend(c_v50_pho)

        def _m(lst: List[float], digits: int = 4) -> Optional[float]:
            return round(float(np.mean(lst)), digits) if lst else None

        cat_metrics[cat_key] = {
            "title": cat_title,
            "n_visual": len(picks),
            "n_depth_gt": len(c_v31_dmae),
            "v31_psnr": _m(c_v31_psnr, 2),
            "v31_snr": _m(c_v31_snr, 2),
            "v31_ssim": _m(c_v31_ssim, 4),
            "v50_psnr": _m(c_v50_psnr, 2),
            "v50_snr": _m(c_v50_snr, 2),
            "v50_ssim": _m(c_v50_ssim, 4),
            "v31_depth_mae": _m(c_v31_dmae, 4),
            "v31_depth_d125": _m(c_v31_d125, 4),
            "v50_depth_mae": _m(c_v50_dmae, 4),
            "v50_depth_d125": _m(c_v50_d125, 4),
            "v31_occl_cos": _m(c_v31_occ, 4),
            "v50_occl_cos": _m(c_v50_occ, 4),
            "v31_photo_cos": _m(c_v31_pho, 4),
            "v50_photo_cos": _m(c_v50_pho, 4),
        }

    # =========================================================================
    # Axis 3: Dynamic Predictive Linear Probe (`z_t -> future +5f DIS Flow`)
    # =========================================================================
    def _collect_flow_probe_xy(sel_map: Dict[str, List[Tuple[int, int]]], occluded: bool = False):
        x31_l, x50_l, y_l, cats_l = [], [], [], []
        for ck, pairs in sel_map.items():
            for si, fi in pairs:
                sh = shards[si]
                if sh.flow_mm is None or sh.flow_val_mm is None or int(sh.flow_val_mm[fi, 1]) == 0:
                    continue
                img_ov = None
                if occluded:
                    rgb_u8 = np.asarray(sh.frames[fi], dtype=np.uint8)
                    img_ov = _apply_center_occlusion(
                        torch.from_numpy(rgb_u8.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
                    )
                res = _run_pair(sh, fi, img_override=img_ov)
                x31_l.append(_pool_z_for_probe(res["o31"]["z_wm"])[0])
                x50_l.append(_pool_z_for_probe(res["o50"]["z_jepa"])[0])
                fl5 = torch.from_numpy(np.asarray(sh.flow_mm[fi, 1], dtype=np.float32)).unsqueeze(0)  # [1, 2, 18, 32]
                fl5_9x16 = F.avg_pool2d(fl5, kernel_size=2, stride=2).flatten().numpy()  # [288]
                y_l.append(fl5_9x16)
                cats_l.append(ck)
        if not y_l:
            return None, None, None, []
        return np.stack(x31_l, axis=0), np.stack(x50_l, axis=0), np.stack(y_l, axis=0), cats_l

    X31_tr, X50_tr, Y_tr, _ = _collect_flow_probe_xy(probe_tr_sel, occluded=False)
    X31_va, X50_va, Y_va, cats_va = _collect_flow_probe_xy(probe_va_sel, occluded=False)
    X31_va_occ, X50_va_occ, Y_va_occ, _ = _collect_flow_probe_xy(probe_va_sel, occluded=True)

    probe_summary: Dict[str, Any] = {"available": False}
    if X31_tr is not None and X31_va is not None and len(Y_tr) >= 8 and len(Y_va) >= 4:
        w31, xm31, ym31 = _fit_ridge_probe(X31_tr, Y_tr, lam=10.0)
        w50, xm50, ym50 = _fit_ridge_probe(X50_tr, Y_tr, lam=10.0)
        ev31 = _eval_ridge_flow_probe(w31, xm31, ym31, X31_va, Y_va)
        ev50 = _eval_ridge_flow_probe(w50, xm50, ym50, X50_va, Y_va)
        ev31_occ = _eval_ridge_flow_probe(w31, xm31, ym31, X31_va_occ, Y_va_occ) if X31_va_occ is not None else ev31
        ev50_occ = _eval_ridge_flow_probe(w50, xm50, ym50, X50_va_occ, Y_va_occ) if X50_va_occ is not None else ev50

        per_cat_probe = {}
        cats_arr = np.asarray(cats_va)
        for ck, _ in BENCH_CATEGORIES:
            m = cats_arr == ck
            if int(m.sum()) >= 2:
                per_cat_probe[ck] = {
                    "n": int(m.sum()),
                    "v31": _eval_ridge_flow_probe(w31, xm31, ym31, X31_va[m], Y_va[m]),
                    "v50": _eval_ridge_flow_probe(w50, xm50, ym50, X50_va[m], Y_va[m]),
                }
        probe_summary = {
            "available": True,
            "n_train": int(len(Y_tr)),
            "n_val": int(len(Y_va)),
            "v31_clean": ev31,
            "v50_clean": ev50,
            "v31_occluded": ev31_occ,
            "v50_occluded": ev50_occ,
            "per_category": per_cat_probe,
        }

    def _mean_safe(lst: List[float], digits: int = 4) -> Optional[float]:
        return round(float(np.mean(lst)), digits) if lst else None

    overall = {
        "v31_psnr": _mean_safe(all_v31_psnr, 2),
        "v31_snr": _mean_safe(all_v31_snr, 2),
        "v31_ssim": _mean_safe(all_v31_ssim, 4),
        "v50_psnr": _mean_safe(all_v50_psnr, 2),
        "v50_snr": _mean_safe(all_v50_snr, 2),
        "v50_ssim": _mean_safe(all_v50_ssim, 4),
        "v31_depth_mae": _mean_safe(all_v31_dmae, 4),
        "v31_depth_d125": _mean_safe(all_v31_d125, 4),
        "v50_depth_mae": _mean_safe(all_v50_dmae, 4),
        "v50_depth_d125": _mean_safe(all_v50_d125, 4),
        "v31_occl_cos": _mean_safe(all_v31_occ, 4),
        "v50_occl_cos": _mean_safe(all_v50_occ, 4),
        "v31_photo_cos": _mean_safe(all_v31_pho, 4),
        "v50_photo_cos": _mean_safe(all_v50_pho, 4),
    }

    # =========================================================================
    # Hard Stage-3 Go/No-Go Gate (`GO_STAGE3` vs `HALT_SAVE_COMPUTE`)
    # =========================================================================
    gate_reasons: List[str] = []
    gate1_pred_win = False
    if probe_summary.get("available"):
        epe31 = probe_summary["v31_clean"]["epe_px"]
        epe50 = probe_summary["v50_clean"]["epe_px"]
        r2_31 = probe_summary["v31_clean"]["r2"]
        r2_50 = probe_summary["v50_clean"]["r2"]
        gate1_pred_win = (epe50 < epe31) and (r2_50 >= r2_31 + 0.02)
        if not gate1_pred_win:
            gate_reasons.append(f"Gate1_PredictiveFlow_FAIL (V50 EPE={epe50:.3f}px/R2={r2_50:.4f} vs V31 {epe31:.3f}px/{r2_31:.4f})")
    else:
        gate_reasons.append("Gate1_PredictiveFlow_UNAVAILABLE (missing DIS +5f flow GT)")

    occ31 = overall["v31_occl_cos"] or 0.0
    occ50 = overall["v50_occl_cos"] or 0.0
    pho31 = overall["v31_photo_cos"] or 0.0
    pho50 = overall["v50_photo_cos"] or 0.0
    gate2_inv_win = (occ50 >= occ31 + 0.03) or (pho50 >= pho31 + 0.02)
    if not gate2_inv_win:
        gate_reasons.append(f"Gate2_OcclusionConstancy_FAIL (V50 occ={occ50:.4f}/pho={pho50:.4f} vs V31 {occ31:.4f}/{pho31:.4f})")

    psnr50 = overall["v50_psnr"] or 0.0
    dmae31 = overall["v31_depth_mae"]
    dmae50 = overall["v50_depth_mae"]
    depth_ok = True if (dmae31 is None or dmae50 is None) else (dmae50 <= max(0.075, dmae31 + 0.025))
    gate3_no_reg = (psnr50 >= 22.0) and depth_ok
    if not gate3_no_reg:
        gate_reasons.append(f"Gate3_VisualDepthFloor_FAIL (V50 dbgPSNR={psnr50:.2f}dB [min 22.0], depthMAE={dmae50} vs V31={dmae31})")

    advance_to_stage3 = bool(gate1_pred_win and gate2_inv_win and gate3_no_reg)
    gate_verdict = {
        "decision": "GO_STAGE3" if advance_to_stage3 else "HALT_SAVE_COMPUTE",
        "advance_to_stage3": advance_to_stage3,
        "gate1_predictive_flow_win": gate1_pred_win,
        "gate2_occlusion_constancy_win": gate2_inv_win,
        "gate3_visual_depth_floor_pass": gate3_no_reg,
        "failing_reasons": gate_reasons,
    }

    report_data = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vision_v50_deploy_params_m": round(vis_v50.deploy_param_count() / 1e6, 4),
        "vision_v31_params_m": round(sum(p.numel() for p in vis_v31.parameters()) / 1e6, 4),
        "overall": overall,
        "dynamic_flow_probe": probe_summary,
        "per_category": cat_metrics,
        "go_nogo_gate": gate_verdict,
        "visual_sheets": sheet_paths,
    }

    gate_json_path = os.path.join(out_dir, "v50_go_nogo_gate.json")
    with open(gate_json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    # Render Standalone Paper-Grade Markdown Report
    md_path = os.path.join(out_dir, "v50_jepa_vs_v31_benchmark_report.md")
    _write_markdown_report(md_path, report_data)
    report_data["report_md_path"] = md_path
    report_data["gate_json_path"] = gate_json_path
    return report_data


def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    return f"{v}{suffix}"


def _write_markdown_report(md_path: str, data: Dict[str, Any]) -> None:
    ov = data["overall"]
    pr = data["dynamic_flow_probe"]
    gv = data["go_nogo_gate"]

    lines: List[str] = [
        "# V5.0 JEPA (`VisionV50_JEPADistilled`) vs `VisionV31` — Stage 1+2 Benchmark & Stage-3 Go/No-Go Report",
        "",
        f"- **Generated (UTC)**: `{data['generated_utc']}`",
        f"- **Models**: `VisionV50_JEPADistilled` (`{data['vision_v50_deploy_params_m']:.3f}M` deploy, stateful `Δt`/drop-aware, Stop-Grad Debug Decoder stripped at export) vs `VisionV31` (`{data['vision_v31_params_m']:.3f}M` total, pixel-manifold autoencoder)",
        f"- **Hard Stage-3 Gate Verdict**: **`{gv['decision']}`** (`advance_to_stage3 = {gv['advance_to_stage3']}`)",
        "",
        "## 1. Hard Go/No-Go Gate Summary",
        "| Gate | Criterion | Status |",
        "|---|---|---|",
        f"| Gate 1 (Predictive Physics) | `V50` beats `V31` on held-out `+5f` Flow Linear Probe (`EPE < V31` & `R² >= V31 + 0.02`) | **{'PASS' if gv['gate1_predictive_flow_win'] else 'FAIL'}** |",
        f"| Gate 2 (Occlusion / Constancy) | `V50` beats `V31` on 25% spatial occlusion (`+0.03 cos`) or photometric constancy (`+0.02 cos`) | **{'PASS' if gv['gate2_occlusion_constancy_win'] else 'FAIL'}** |",
        f"| Gate 3 (Visual & Depth Floor) | `V50` Stop-Grad Debug PSNR `>= 22.0 dB` & Depth MAE competitive | **{'PASS' if gv['gate3_visual_depth_floor_pass'] else 'FAIL'}** |",
        "",
    ]
    if gv["failing_reasons"]:
        lines.append("**Failing / Blocking Notes**:")
        for r in gv["failing_reasons"]:
            lines.append(f"- {r}")
        lines.append("")

    lines.extend([
        "## 2. Overall 4-Axis Benchmark (`VisionV31` vs `VisionV50_JEPA`)",
        "| Metric | VisionV31 | VisionV50_JEPA |",
        "|---|---|---|",
        f"| Decoder PSNR / SNR (dB) | `{_fmt(ov['v31_psnr'])} / {_fmt(ov['v31_snr'])}` | `{_fmt(ov['v50_psnr'])} / {_fmt(ov['v50_snr'])}` *(Stop-Grad Debug)* |",
        f"| Decoder SSIM | `{_fmt(ov['v31_ssim'])}` | `{_fmt(ov['v50_ssim'])}` |",
        f"| Teacher-L Depth MAE / `δ<1.25` | `{_fmt(ov['v31_depth_mae'])} / {_fmt(ov['v31_depth_d125'])}` | `{_fmt(ov['v50_depth_mae'])} / {_fmt(ov['v50_depth_d125'])}` |",
        f"| 25% Spatial Occlusion Stability (`cos`) | `{_fmt(ov['v31_occl_cos'])}` | `{_fmt(ov['v50_occl_cos'])}` |",
        f"| Photometric Constancy (`0.72x`/`1.25x` `cos`) | `{_fmt(ov['v31_photo_cos'])}` | `{_fmt(ov['v50_photo_cos'])}` |",
    ])
    if pr.get("available"):
        lines.extend([
            f"| Dynamic `+5f` Flow Probe Clean (`EPE px` / `R²` / `mag r`) | `{pr['v31_clean']['epe_px']}px / {pr['v31_clean']['r2']} / {pr['v31_clean']['mag_pearson_r']}` | `{pr['v50_clean']['epe_px']}px / {pr['v50_clean']['r2']} / {pr['v50_clean']['mag_pearson_r']}` |",
            f"| Dynamic `+5f` Flow Probe Occluded (`EPE px` / `R²`) | `{pr['v31_occluded']['epe_px']}px / {pr['v31_occluded']['r2']}` | `{pr['v50_occluded']['epe_px']}px / {pr['v50_occluded']['r2']}` |",
        ])
    lines.append("")

    lines.extend([
        "## 3. Per-Category Breakdown (All 5 Held-Out Dataset Categories)",
        "| Category | N | V31 PSNR/SSIM | V50 StopGrad PSNR/SSIM | V31 Depth MAE | V50 Depth MAE | V31 Occl cos | V50 Occl cos | V31 Photo cos | V50 Photo cos |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ])
    for ck, _ in BENCH_CATEGORIES:
        cm = data["per_category"][ck]
        lines.append(
            f"| `{ck}` | {cm['n_visual']} | `{_fmt(cm['v31_psnr'])} / {_fmt(cm['v31_ssim'])}` | "
            f"`{_fmt(cm['v50_psnr'])} / {_fmt(cm['v50_ssim'])}` | `{_fmt(cm['v31_depth_mae'])}` | "
            f"`{_fmt(cm['v50_depth_mae'])}` | `{_fmt(cm['v31_occl_cos'])}` | `{_fmt(cm['v50_occl_cos'])}` | "
            f"`{_fmt(cm['v31_photo_cos'])}` | `{_fmt(cm['v50_photo_cos'])}` |"
        )
    lines.append("")

    lines.append("## 4. Full-Resolution (`512x288` Tile) Visual Comparison Sheets")
    for ck, sp in data["visual_sheets"].items():
        lines.append(f"- **`{ck}`**: `{sp}`")

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _build_synthetic_bench_shard(shard_dir: str, n_frames: int = 80) -> None:
    os.makedirs(shard_dir, exist_ok=True)
    rng = np.random.default_rng(20261227)
    mm = np.memmap(os.path.join(shard_dir, "frames_288x512_rgb.u8"), dtype=np.uint8, mode="w+", shape=(n_frames, IMG_H, IMG_W, 3))
    dep = np.memmap(os.path.join(shard_dir, "teacher_depth_144x256.f16"), dtype=np.float16, mode="w+", shape=(n_frames, SEM_H, SEM_W))
    fl = np.memmap(os.path.join(shard_dir, "dis_flow_gt_v40.f16"), dtype=np.float16, mode="w+", shape=(n_frames, 3, 2, WM_H, WM_W))
    flv = np.memmap(os.path.join(shard_dir, "dis_flow_gt_v40_valid.u8"), dtype=np.uint8, mode="w+", shape=(n_frames, 3))

    half = n_frames // 2
    ep_id = np.array([1] * half + [2] * (n_frames - half), dtype=np.int32)
    split_id = np.array([0] * half + [1] * (n_frames - half), dtype=np.uint8)
    ts_sec = np.array([(i if i < half else i - half) * 0.04 for i in range(n_frames)], dtype=np.float32)
    drop_mask = np.zeros((n_frames,), dtype=np.uint8)
    is_human = np.zeros((n_frames,), dtype=np.uint8)
    risk05 = np.zeros((n_frames,), dtype=np.uint8)
    is_water = np.zeros((n_frames,), dtype=np.uint8)
    act16 = np.zeros((n_frames, 16), dtype=np.float32)
    flow_yaw = np.zeros((n_frames,), dtype=np.float32)

    for i in range(n_frames):
        loc = i if i < half else (i - half)
        bucket = loc % 5
        base_lum = 45 if bucket == 1 else 145
        if bucket == 2:
            is_human[i] = 1
        elif bucket == 3:
            act16[i, 0] = 0.75
            flow_yaw[i] = 0.60
        elif bucket == 4:
            risk05[i] = 1

        img = np.full((IMG_H, IMG_W, 3), base_lum, dtype=np.uint8)
        px = int((loc * 9) % (IMG_W - 40))
        img[80:220, px : px + 32] = (210, 140, 80)
        img += rng.integers(0, 6, size=img.shape, dtype=np.uint8)
        mm[i] = img
        dep[i] = np.linspace(0.1, 0.9, SEM_H, dtype=np.float16)[:, None]
        fl[i, :, 0] = float(0.05 * (1.0 + act16[i, 0]))
        fl[i, :, 1] = 0.02
        flv[i] = 1

    mm.flush(); dep.flush(); fl.flush(); flv.flush()
    np.savez_compressed(
        os.path.join(shard_dir, "v40_meta.npz"),
        total_n=np.int64(n_frames),
        ep_id=ep_id,
        split_id=split_id,
        ts_sec=ts_sec,
        drop_frame_mask=drop_mask,
        is_human_demo=is_human,
        risk_05s=risk05,
        is_water_scene=is_water,
        act16=act16,
        flow_yaw_rate=flow_yaw,
    )


def run_self_test() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="v50_bench_selftest_") as tmp:
        sh_dir = os.path.join(tmp, "shard")
        out_dir = os.path.join(tmp, "report")
        _build_synthetic_bench_shard(sh_dir, n_frames=60)
        sh = BenchmarkShardView("syn_shard", sh_dir, has_real_depth_teacher=True)
        v31 = VisionV3_ConvNeXtFemto(pretrained=False)
        v50 = VisionV50_JEPADistilled(arch_preset=DEFAULT_V50_PRESET, include_training_heads=True)
        res = evaluate_v50_vs_v31(
            shards=[sh],
            vis_v31=v31,
            vis_v50=v50,
            out_dir=out_dir,
            device=torch.device("cpu"),
            visual_per_cat=2,
            probe_train_per_cat=4,
            probe_val_per_cat=3,
        )
        assert os.path.isfile(res["report_md_path"]) and os.path.getsize(res["report_md_path"]) > 500
        assert os.path.isfile(res["gate_json_path"])
        assert len(res["visual_sheets"]) == 5
        for ck, sp in res["visual_sheets"].items():
            assert os.path.isfile(sp) and os.path.getsize(sp) > 1000, f"Missing sheet {ck}"
        assert res["dynamic_flow_probe"]["available"] is True
        assert res["go_nogo_gate"]["decision"] in ("GO_STAGE3", "HALT_SAVE_COMPUTE")
        summary = {
            "status": "PASS",
            "categories_evaluated": len(res["per_category"]),
            "visual_sheets_generated": len(res["visual_sheets"]),
            "report_md_bytes": os.path.getsize(res["report_md_path"]),
            "flow_probe_n_train_val": [res["dynamic_flow_probe"]["n_train"], res["dynamic_flow_probe"]["n_val"]],
            "go_nogo_decision": res["go_nogo_gate"]["decision"],
            "overall": res["overall"],
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="V5.0 JEPA vs VisionV31 4-Axis Benchmark & Stage-3 Go/No-Go Gate")
    ap.add_argument("--base-shard", default="", help="Base 125K shard dir (has Teacher-L depth)")
    ap.add_argument("--extra-shard", default="", help="Extra 232K V4.0 shard dir")
    ap.add_argument("--v31-ckpt", default="")
    ap.add_argument("--v50-ckpt", default="")
    ap.add_argument("--manifest", default="", help="Optional locked v40_val50_manifest.json")
    ap.add_argument("--out-dir", default="world_model/v50_trained/benchmark_v50_vs_v31")
    ap.add_argument("--visual-per-cat", type=int, default=10)
    ap.add_argument("--probe-train-per-cat", type=int, default=240)
    ap.add_argument("--probe-val-per-cat", type=int, default=120)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    shards: List[BenchmarkShardView] = []
    if args.base_shard:
        shards.append(BenchmarkShardView("base_125k", args.base_shard, has_real_depth_teacher=True))
    if args.extra_shard:
        shards.append(BenchmarkShardView("shard_232k", args.extra_shard, has_real_depth_teacher=False))
    if not shards:
        ap.error("Provide --base-shard and/or --extra-shard (or run with --self-test)")

    v31 = VisionV3_ConvNeXtFemto(pretrained=False)
    if args.v31_ckpt and os.path.isfile(args.v31_ckpt):
        ck31 = torch.load(args.v31_ckpt, map_location="cpu", weights_only=False)
        sd31 = ck31.get("model") or ck31.get("model_state_dict") or ck31
        v31.load_state_dict(sd31, strict=False)

    ck50 = torch.load(args.v50_ckpt, map_location="cpu", weights_only=False)
    acfg50 = ck50.get("arch_config") or {"arch_preset": ck50.get("arch_preset", DEFAULT_V50_PRESET)}
    v50 = VisionV50_JEPADistilled.from_arch_config(acfg50, include_training_heads=True)
    v50.load_state_dict(ck50.get("model_state_dict") or ck50.get("model") or ck50, strict=True)

    res = evaluate_v50_vs_v31(
        shards=shards,
        vis_v31=v31,
        vis_v50=v50,
        out_dir=args.out_dir,
        device=dev,
        manifest_path=args.manifest,
        visual_per_cat=args.visual_per_cat,
        probe_train_per_cat=args.probe_train_per_cat,
        probe_val_per_cat=args.probe_val_per_cat,
    )
    print(json.dumps({"decision": res["go_nogo_gate"]["decision"], "report": res["report_md_path"], "gate": res["go_nogo_gate"]}, indent=2))


if __name__ == "__main__":
    main()
