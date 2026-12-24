#!/usr/bin/env python3
"""
PS5 AI Studio — Lightweight Static QTE Feature Signature Extractor & Matcher
===========================================================================
Offline screenshot-to-signature tool for the Dynamic FSM (`JavaScriptCore` + Swift
`V3CPUProbeEngine`). Given a positive QTE frame (e.g. Blocker #4 dark garage `(R)`
lockpick ring) and optional negative frames (e.g. Blocker #2 median, Blocker #3
wall corner), extracts a compact (~1.5 KB) static JSON signature that can be
embedded directly into `.fsm.js` scripts and matched at 60Hz (<0.3 ms CPU, 0% GPU)
via `ctx.cv.matchFeature(roi, FEATURE_SIG)`.

Supports `numpy` + `PIL` (vectorized fast path) with an automatic bit-equivalent
pure-`PIL` + stdlib fallback when `numpy` is unavailable.

Usage:
    python3 extract_feature_sig.py
    python3 extract_feature_sig.py --pos frame.jpg --neg neg1.jpg neg2.jpg \\
        --roi 0.35 0.35 0.65 0.65 --id lockpick_r_ring_v1 --out sig.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageEnhance

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


DEFAULT_HANDOFF_DIR = Path(
    "/home/antigravity/ps5_ai_studio_handoff/09_Live_Audit_and_Handoff_20261224"
)
DEFAULT_POS_IMAGE = (
    DEFAULT_HANDOFF_DIR / "20261224_0740_garage_door_r_stick_lockpick_qte_missed.jpg"
)
DEFAULT_NEG_IMAGES = [
    DEFAULT_HANDOFF_DIR / "20261224_0732_low_concrete_median_near_depth_barrier.jpg",
    DEFAULT_HANDOFF_DIR / "20261224_073539_wall_corner_false_water_and_stuck_clip.jpg",
]
DEFAULT_ROI = [0.35, 0.35, 0.65, 0.65]


def _load_roi_data(
    image: Image.Image, roi: Sequence[float]
) -> Dict[str, Any]:
    """Crop normalized ROI [x0, y0, x1, y1] and precompute RGB + BT.601 luminance."""
    im = image.convert("RGB")
    w, h = im.size
    x0 = max(0, min(w - 1, int(round(roi[0] * w))))
    y0 = max(0, min(h - 1, int(round(roi[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(roi[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(roi[3] * h))))
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = crop.size

    if HAS_NUMPY:
        arr = np.asarray(crop, dtype=np.float32)  # [ch, cw, 3]
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]
        luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        return {
            "w": w,
            "h": h,
            "x0": x0,
            "y0": y0,
            "cw": cw,
            "ch": ch,
            "rgb_np": arr,
            "luma_np": luma,
        }

    # Pure PIL + stdlib fallback
    raw = (
        list(crop.get_flattened_data())
        if hasattr(crop, "get_flattened_data")
        else list(crop.getdata())
    )
    luma_list = [(0.299 * r + 0.587 * g + 0.114 * b) / 255.0 for (r, g, b) in raw]
    return {
        "w": w,
        "h": h,
        "x0": x0,
        "y0": y0,
        "cw": cw,
        "ch": ch,
        "rgb_list": raw,
        "luma_list": luma_list,
    }


def _compute_radial_stats(
    data: Dict[str, Any],
    cx: int,
    cy: int,
    r_core: float,
    r_mid: float,
    r_outer: float,
    bright_threshold: float,
    chroma_cfg: Dict[str, float],
    outer_weight: float = 0.60,
    mid_weight: float = 0.40,
) -> Tuple[float, float, float, float, float, float]:
    """Compute 3-ring radial means, bright core ratio, pink/red halo chroma ratio, and radialContrast."""
    cw, ch = data["cw"], data["ch"]
    r_out_i = int(math.ceil(r_outer))
    min_luma = chroma_cfg["minLuma"]
    min_rg = chroma_cfg["minRG"]
    min_bg = chroma_cfg["minBG"]
    hot_luma = chroma_cfg["hotRedMinLuma"]
    hot_r = chroma_cfg["hotRedMinR"]
    hot_rg = chroma_cfg["hotRedMinRG"]

    if HAS_NUMPY:
        y0 = max(0, cy - r_out_i)
        y1 = min(ch, cy + r_out_i + 1)
        x0 = max(0, cx - r_out_i)
        x1 = min(cw, cx + r_out_i + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.hypot(xx - cx, yy - cy)
        sub_l = data["luma_np"][y0:y1, x0:x1]
        sub_rgb = data["rgb_np"][y0:y1, x0:x1]

        m_core = dist <= r_core
        m_mid = (dist > r_core) & (dist <= r_mid)
        m_out = (dist > r_mid) & (dist <= r_outer)

        core_vals = sub_l[m_core]
        mid_vals = sub_l[m_mid]
        out_vals = sub_l[m_out]

        mean_in = float(core_vals.mean()) if core_vals.size else 0.0
        mean_mid = float(mid_vals.mean()) if mid_vals.size else 0.0
        mean_out = float(out_vals.mean()) if out_vals.size else 0.0
        bright_ratio = (
            float((core_vals >= bright_threshold).mean()) if core_vals.size else 0.0
        )

        if mid_vals.size:
            rr = sub_rgb[:, :, 0][m_mid]
            gg = sub_rgb[:, :, 1][m_mid]
            bb = sub_rgb[:, :, 2][m_mid]
            is_pink = (mid_vals >= min_luma) & ((rr - gg) >= min_rg) & ((bb - gg) >= min_bg)
            is_red = (mid_vals >= hot_luma) & (rr >= hot_r) & ((rr - gg) >= hot_rg)
            chroma_ratio = float((is_pink | is_red).mean())
        else:
            chroma_ratio = 0.0
    else:
        rgb_list = data["rgb_list"]
        luma_list = data["luma_list"]
        inner_sum = mid_sum = outer_sum = 0.0
        inner_cnt = mid_cnt = outer_cnt = 0
        bright_cnt = chroma_cnt = 0

        for dy in range(-r_out_i, r_out_i + 1):
            y = cy + dy
            if y < 0 or y >= ch:
                continue
            row_off = y * cw
            for dx in range(-r_out_i, r_out_i + 1):
                x = cx + dx
                if x < 0 or x >= cw:
                    continue
                dist = math.hypot(dx, dy)
                if dist > r_outer:
                    continue
                idx = row_off + x
                l = luma_list[idx]
                if dist <= r_core:
                    inner_sum += l
                    inner_cnt += 1
                    if l >= bright_threshold:
                        bright_cnt += 1
                elif dist <= r_mid:
                    mid_sum += l
                    mid_cnt += 1
                    r, g, b = rgb_list[idx]
                    is_pink = (l >= min_luma) and ((r - g) >= min_rg) and ((b - g) >= min_bg)
                    is_red = (l >= hot_luma) and (r >= hot_r) and ((r - g) >= hot_rg)
                    if is_pink or is_red:
                        chroma_cnt += 1
                else:
                    outer_sum += l
                    outer_cnt += 1

        mean_in = inner_sum / inner_cnt if inner_cnt else 0.0
        mean_mid = mid_sum / mid_cnt if mid_cnt else 0.0
        mean_out = outer_sum / outer_cnt if outer_cnt else 0.0
        bright_ratio = bright_cnt / inner_cnt if inner_cnt else 0.0
        chroma_ratio = chroma_cnt / mid_cnt if mid_cnt else 0.0

    radial_contrast = outer_weight * max(0.0, mean_in - mean_out) + mid_weight * max(
        0.0, mean_in - mean_mid
    )
    return mean_in, mean_mid, mean_out, bright_ratio, chroma_ratio, radial_contrast


def _extract_normalized_patch(
    data: Dict[str, Any], cx: int, cy: int, half_size: float, patch_size: int = 12
) -> List[float]:
    """Sample a `patch_size x patch_size` luminance grid around `(cx, cy)` normalized to zero-mean unit-std."""
    cw, ch = data["cw"], data["ch"]
    vals: List[float] = []
    if HAS_NUMPY:
        luma_np = data["luma_np"]
        for py in range(patch_size):
            fy = (py + 0.5) / patch_size * 2.0 - 1.0
            sy = max(0, min(ch - 1, int(round(cy + fy * half_size))))
            for px in range(patch_size):
                fx = (px + 0.5) / patch_size * 2.0 - 1.0
                sx = max(0, min(cw - 1, int(round(cx + fx * half_size))))
                vals.append(float(luma_np[sy, sx]))
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std())
        if std < 1e-4:
            return [0.0] * (patch_size * patch_size)
        return [round(float((v - mean) / std), 4) for v in arr]

    luma_list = data["luma_list"]
    for py in range(patch_size):
        fy = (py + 0.5) / patch_size * 2.0 - 1.0
        sy = max(0, min(ch - 1, int(round(cy + fy * half_size))))
        row_off = sy * cw
        for px in range(patch_size):
            fx = (px + 0.5) / patch_size * 2.0 - 1.0
            sx = max(0, min(cw - 1, int(round(cx + fx * half_size))))
            vals.append(luma_list[row_off + sx])
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = math.sqrt(var)
    if std < 1e-4:
        return [0.0] * (patch_size * patch_size)
    return [round((v - mean) / std, 4) for v in vals]


def _patch_ncc(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Normalized Cross-Correlation between two zero-mean unit-std patches."""
    if not p1 or len(p1) != len(p2):
        return 0.0
    if HAS_NUMPY:
        return float(np.dot(p1, p2) / len(p1))
    return sum(a * b for a, b in zip(p1, p2)) / len(p1)


def extract_feature_signature(
    image: Image.Image,
    roi: Sequence[float] = DEFAULT_ROI,
    sig_id: str = "lockpick_r_ring_v1",
    source_frame: str = "",
    patch_size: int = 12,
    bright_core_threshold: float = 0.72,
    r_core_frac_h: float = 0.020,
    r_mid_frac_h: float = 0.050,
    r_outer_frac_h: float = 0.080,
) -> Dict[str, Any]:
    """Locate the strongest compact bright-core + pink/red-halo ring in `roi` and emit a static JSON signature."""
    data = _load_roi_data(image, roi)
    h, w = data["h"], data["w"]
    cw, ch = data["cw"], data["ch"]
    r_core = r_core_frac_h * h
    r_mid = r_mid_frac_h * h
    r_outer = r_outer_frac_h * h
    margin = max(2, int(math.ceil(r_mid)))

    chroma_cfg = {
        "minLuma": 0.30,
        "minRG": 9.0,
        "minBG": -4.0,
        "hotRedMinLuma": 0.25,
        "hotRedMinR": 135.0,
        "hotRedMinRG": 24.0,
        "targetRatio": 0.20,
    }

    best_cand = -1.0
    best_xy = (cw // 2, ch // 2)
    best_stats = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    for cy in range(margin, max(margin + 1, ch - margin), 2):
        for cx in range(margin, max(margin + 1, cw - margin), 2):
            st = _compute_radial_stats(
                data,
                cx,
                cy,
                r_core,
                r_mid,
                r_outer,
                bright_core_threshold,
                chroma_cfg,
            )
            _, _, _, br, cr, rc = st
            cand = 0.40 * br + 0.40 * rc + 0.20 * min(1.0, cr / chroma_cfg["targetRatio"])
            if cand > best_cand:
                best_cand = cand
                best_xy = (cx, cy)
                best_stats = st

    px, py = best_xy
    mean_in, mean_mid, mean_out, br, cr, rc = best_stats
    patch_luma = _extract_normalized_patch(data, px, py, r_outer, patch_size=patch_size)

    return {
        "id": sig_id,
        "version": 1,
        "sourceFrame": source_frame,
        "defaultRoi": [round(float(v), 4) for v in roi],
        "peakNorm": [
            round((data["x0"] + px) / w, 4),
            round((data["y0"] + py) / h, 4),
        ],
        "brightCoreThreshold": bright_core_threshold,
        "brightCoreTarget": 0.50,
        "chromaTint": {
            "minLuma": chroma_cfg["minLuma"],
            "minRG": chroma_cfg["minRG"],
            "minBG": chroma_cfg["minBG"],
            "hotRedMinLuma": chroma_cfg["hotRedMinLuma"],
            "hotRedMinR": chroma_cfg["hotRedMinR"],
            "hotRedMinRG": chroma_cfg["hotRedMinRG"],
            "targetRatio": chroma_cfg["targetRatio"],
            "refRatio": round(cr, 4),
        },
        "radialContrast": {
            "rCoreFracH": r_core_frac_h,
            "rMidFracH": r_mid_frac_h,
            "rOuterFracH": r_outer_frac_h,
            "outerWeight": 0.60,
            "midWeight": 0.40,
            "targetContrast": 0.42,
            "refInnerLuma": round(mean_in, 4),
            "refMidLuma": round(mean_mid, 4),
            "refOuterLuma": round(mean_out, 4),
            "refContrast": round(rc, 4),
        },
        "patchSize": patch_size,
        "patchLuma": patch_luma,
        "weights": {
            "brightCore": 0.20,
            "chromaTint": 0.25,
            "radialContrast": 0.25,
            "patchNCC": 0.30,
        },
        "gateBase": 0.35,
        "weakThreshold": 0.58,
        "matchThreshold": 0.68,
        "lockThreshold": 0.80,
    }


def match_feature(
    image: Image.Image,
    roi: Sequence[float],
    sig: Dict[str, Any],
    stride: int = 2,
) -> Dict[str, Any]:
    """Reference implementation matching Swift `V3CPUProbeEngine.matchFeature(roi, sig)`."""
    t0 = time.perf_counter()
    data = _load_roi_data(image, roi)
    h, w = data["h"], data["w"]
    cw, ch = data["cw"], data["ch"]

    rc_cfg = sig["radialContrast"]
    ch_cfg = sig["chromaTint"]
    wt = sig["weights"]
    r_core = rc_cfg["rCoreFracH"] * h
    r_mid = rc_cfg["rMidFracH"] * h
    r_outer = rc_cfg["rOuterFracH"] * h
    margin = max(2, int(math.ceil(r_mid)))
    patch_size = int(sig["patchSize"])
    ref_patch = sig["patchLuma"]
    bright_th = float(sig["brightCoreThreshold"])
    bright_target = float(sig.get("brightCoreTarget", 0.50))
    chroma_target = float(ch_cfg["targetRatio"])
    radial_target = float(rc_cfg["targetContrast"])
    gate_base = float(sig.get("gateBase", 0.35))
    match_th = float(sig.get("matchThreshold", 0.68))

    best = {
        "score": 0.0,
        "matched": False,
        "brightCoreRatio": 0.0,
        "chromaRatio": 0.0,
        "radialContrast": 0.0,
        "patchNCC": 0.0,
        "peakX": 0.5,
        "peakY": 0.5,
    }

    for cy in range(margin, max(margin + 1, ch - margin), stride):
        for cx in range(margin, max(margin + 1, cw - margin), stride):
            _, _, _, br, cr, rc = _compute_radial_stats(
                data,
                cx,
                cy,
                r_core,
                r_mid,
                r_outer,
                bright_th,
                ch_cfg,
                outer_weight=float(rc_cfg.get("outerWeight", 0.60)),
                mid_weight=float(rc_cfg.get("midWeight", 0.40)),
            )
            patch = _extract_normalized_patch(data, cx, cy, r_outer, patch_size=patch_size)
            pn = max(0.0, _patch_ncc(patch, ref_patch))

            s_core = min(1.0, br / max(1e-6, bright_target))
            s_chroma = min(1.0, cr / max(1e-6, chroma_target))
            s_radial = min(1.0, rc / max(1e-6, radial_target))
            s_patch = pn

            raw = (
                wt["brightCore"] * s_core
                + wt["chromaTint"] * s_chroma
                + wt["radialContrast"] * s_radial
                + wt["patchNCC"] * s_patch
            )
            gate = math.sqrt(max(0.0, s_core * s_radial))
            score = raw * (gate_base + (1.0 - gate_base) * gate)

            if score > best["score"]:
                best = {
                    "score": round(score, 4),
                    "matched": score >= match_th,
                    "brightCoreRatio": round(br, 4),
                    "chromaRatio": round(cr, 4),
                    "radialContrast": round(rc, 4),
                    "patchNCC": round(pn, 4),
                    "peakX": round((data["x0"] + cx) / w, 4),
                    "peakY": round((data["y0"] + cy) / h, 4),
                }

    best["computeMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return best


def _run_stress_variants(pos_img: Image.Image, roi: Sequence[float], sig: Dict[str, Any]) -> Dict[str, float]:
    """Verify robustness under darker garage lighting and small camera translation."""
    results: Dict[str, float] = {}
    dark_img = ImageEnhance.Brightness(pos_img).enhance(0.82)
    results["pos_dark_0.82x"] = match_feature(dark_img, roi, sig)["score"]

    bright_img = ImageEnhance.Brightness(pos_img).enhance(1.15)
    results["pos_bright_1.15x"] = match_feature(bright_img, roi, sig)["score"]

    # Shift image by (+12px, -8px) to confirm translation invariance inside ROI
    shifted = Image.new("RGB", pos_img.size, (10, 10, 10))
    shifted.paste(pos_img, (12, -8))
    results["pos_shifted_+12_-8px"] = match_feature(shifted, roi, sig)["score"]
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract and benchmark a static QTE feature signature for PS5 AI Studio Dynamic FSM."
    )
    parser.add_argument("--pos", type=Path, default=DEFAULT_POS_IMAGE, help="Positive QTE screenshot")
    parser.add_argument(
        "--neg",
        type=Path,
        nargs="*",
        default=DEFAULT_NEG_IMAGES,
        help="Negative screenshots for separation validation",
    )
    parser.add_argument(
        "--roi",
        type=float,
        nargs=4,
        default=DEFAULT_ROI,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Normalized ROI [x0, y0, x1, y1]",
    )
    parser.add_argument("--id", default="lockpick_r_ring_v1", help="Signature identifier")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--print-json", action="store_true", help="Print full compact JSON signature")
    args = parser.parse_args()

    if not args.pos.exists():
        print(f"[ERROR] Positive image not found: {args.pos}", file=sys.stderr)
        return 1

    pos_img = Image.open(args.pos)
    sig = extract_feature_signature(
        pos_img,
        roi=args.roi,
        sig_id=args.id,
        source_frame=args.pos.name,
    )

    pos_res = match_feature(pos_img, args.roi, sig)
    neg_results: Dict[str, Dict[str, Any]] = {}
    for neg_path in args.neg:
        if not neg_path.exists():
            print(f"[WARN] Negative image not found: {neg_path}", file=sys.stderr)
            continue
        neg_results[neg_path.name] = match_feature(Image.open(neg_path), args.roi, sig)

    stress = _run_stress_variants(pos_img, args.roi, sig)
    max_neg = max((r["score"] for r in neg_results.values()), default=0.0)
    margin = round(pos_res["score"] - max_neg, 4)

    sig["benchmarks"] = {
        "positive": {args.pos.name: pos_res["score"]},
        "negatives": {k: v["score"] for k, v in neg_results.items()},
        "stressVariants": stress,
        "separationMargin": margin,
    }

    backend = f"numpy {np.__version__}" if HAS_NUMPY else "PIL+stdlib fallback"
    print(f"=== PS5 AI Studio QTE Feature Signature Extractor ({backend}) ===")
    print(f"Signature ID : {sig['id']}  |  ROI: {sig['defaultRoi']}  |  PeakNorm: {sig['peakNorm']}")
    print(
        f"Thresholds   : weak={sig['weakThreshold']}  match={sig['matchThreshold']}  lock={sig['lockThreshold']}"
    )
    print("\n--- Live Frame Benchmark ---")
    print(
        f"  [POS] {args.pos.name:58s} score={pos_res['score']:.4f} matched={str(pos_res['matched']):5s} "
        f"(core={pos_res['brightCoreRatio']:.3f} chroma={pos_res['chromaRatio']:.3f} "
        f"radC={pos_res['radialContrast']:.3f} ncc={pos_res['patchNCC']:.3f})"
    )
    for name, res in neg_results.items():
        print(
            f"  [NEG] {name:58s} score={res['score']:.4f} matched={str(res['matched']):5s} "
            f"(core={res['brightCoreRatio']:.3f} chroma={res['chromaRatio']:.3f} "
            f"radC={res['radialContrast']:.3f} ncc={res['patchNCC']:.3f})"
        )
    print("\n--- Robustness Perturbations (POS) ---")
    for label, sc in stress.items():
        print(f"  [VAR] {label:58s} score={sc:.4f} matched={str(sc >= sig['matchThreshold']):5s}")
    print(f"\nSeparation Margin (POS - max NEG): +{margin:.4f}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sig, indent=2), encoding="utf-8")
        print(f"\nSaved static JSON signature ({args.out.stat().st_size} bytes) -> {args.out}")

    if args.print_json:
        print("\n--- Compact Static Signature JSON ---")
        print(json.dumps(sig, separators=(",", ":")))

    # Sanity assertion: positive must match, all negatives must NOT match, margin >= 0.35
    if not pos_res["matched"] or any(r["matched"] for r in neg_results.values()) or margin < 0.35:
        print("[FAIL] Insufficient separation between positive and negative examples!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
