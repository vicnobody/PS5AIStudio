#!/usr/bin/env python3
"""
Phase 1 + Phase 1.5 (Exp A vs Exp B vs Exp C +Depth) 論文級高清圖表繪製器 (matplotlib 3.9.4)
產出 3 張專業無裁切 180 DPI 圖表存於 Artifact 目錄：
  1. fig1_phase1_training_curves.png  : Exp B (24 ep) + Exp C (+Depth 10 ep) 完整連續收斂曲線
  2. fig2_phase15_3way_ablation.png   : Test 集三方消融對比 (Exp A Pure AE vs Exp B Unified vs Exp C +Depth) + 跨領域泛化
  3. fig3_phase15_ane_latency.png     : M4 ANE 實機硬體壓測 (4 獨立老師 vs 統一 Encoder + 4 下游全頭)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RPT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/reports"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.28


def plot_training_curves():
    p_b = os.path.join(RPT_DIR, "history_phase1_unified.json")
    p_c = os.path.join(RPT_DIR, "history_phase15_exp_c_depth.json")
    if not os.path.exists(p_b):
        return
    hb = json.load(open(p_b))
    hc = json.load(open(p_c)) if os.path.exists(p_c) else []

    eps_b = [x["epoch"] for x in hb]
    eps_c = [eps_b[-1] + x["epoch"] for x in hc] if hc else []

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4), dpi=180)
    fig.suptitle("Phase 1 & 1.5 Training Trajectories (Val Set N=1,830): Exp B (Unified) -> Exp C (+Depth Fine-Tune)", fontsize=13.5, fontweight="bold")

    # 1. PSNR & SSIM
    ax = axes[0, 0]
    ax.plot(eps_b, [x["val"]["psnr"] for x in hb], "o-", color="#2563EB", lw=2.0, label="Exp B PSNR (dB)")
    if hc:
        ax.plot(eps_c, [x["val"]["psnr"] for x in hc], "o-", color="#1D4ED8", lw=2.4, label="Exp C (+Depth) PSNR (dB)")
        ax.axvline(eps_b[-1] + 0.5, color="#64748B", ls=":", lw=1.4)
    ax.set_title("1. Scene Reconstruction (PSNR & SSIM)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("PSNR (dB)", color="#2563EB")
    ax2 = ax.twinx()
    ax2.plot(eps_b + eps_c, [x["val"]["ssim"] for x in hb] + [x["val"]["ssim"] for x in hc], "s--", color="#059669", lw=1.8, label="Val SSIM")
    ax2.set_ylabel("SSIM", color="#059669"); ax2.grid(False)
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8.5)

    # 2. CLIP Distillation
    ax = axes[0, 1]
    ax.plot(eps_b + eps_c, [x["val"]["clip_cos"] for x in hb] + [x["val"]["clip_cos"] for x in hc], "o-", color="#7C3AED", lw=2.0, label="CLIP Cosine Sim")
    if hc:
        ax.axvline(eps_b[-1] + 0.5, color="#64748B", ls=":", lw=1.4)
    ax.set_title("2. Open-Vocabulary CLIP Distillation")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cosine Sim", color="#7C3AED")
    ax2 = ax.twinx()
    ax2.plot(eps_b + eps_c, [x["val"]["clip_zs_top1"] * 100 for x in hb] + [x["val"]["clip_zs_top1"] * 100 for x in hc], "^--", color="#D97706", lw=1.8, label="GTA6 Zero-Shot Top-1 (%)")
    ax2.set_ylabel("Zero-Shot Agree (%)", color="#D97706"); ax2.grid(False)
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8.5)

    # 3. SemSeg & ObjDet
    ax = axes[1, 0]
    all_e = eps_b + eps_c
    all_v = [x["val"] for x in hb] + [x["val"] for x in hc]
    ax.plot(all_e, [v["sem_per_class"]["Sky"] * 100 for v in all_v], "--", color="#0284C7", lw=1.8, label="Sky IoU (%)")
    ax.plot(all_e, [v["sem_per_class"]["Road"] * 100 for v in all_v], "--", color="#6B7280", lw=1.8, label="Road IoU (%)")
    ax.plot(all_e, [v["sem_per_class"]["Vehicle"] * 100 for v in all_v], "-", color="#EA580C", lw=2.0, label="Vehicle IoU (%)")
    ax.plot(all_e, [v["veh_f1"] * 100 for v in all_v], "D-", color="#DC2626", lw=1.9, markersize=4, label="ObjDet Veh F1 (%)")
    if hc:
        ax.axvline(eps_b[-1] + 0.5, color="#64748B", ls=":", lw=1.4)
    ax.set_title("3. Semantic Parsing & Latent Vehicle Detection")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score (%)")
    ax.legend(loc="lower right", fontsize=8.5)

    # 4. Phase 1.5 Depth Learning Curve
    ax = axes[1, 1]
    if hc:
        ce = [x["epoch"] for x in hc]
        ax.plot(ce, [x["val"]["depth_corr"] * 100 for x in hc], "o-", color="#0D9488", lw=2.3, label="Depth Pearson r (x100)")
        ax.plot(ce, [x["val"]["depth_acc10"] * 100 for x in hc], "s--", color="#4F46E5", lw=2.0, label="Depth Acc |err|<0.10 (%)")
        ax.set_title("4. Phase 1.5 Depth Distillation (Scale-Invariant + Grad Loss)")
        ax.set_xlabel("Phase 1.5 Fine-Tune Epoch"); ax.set_ylabel("Score (%)")
        ax2 = ax.twinx()
        ax2.plot(ce, [x["val"]["depth_l1"] for x in hc], "^:", color="#E11D48", lw=1.9, label="Depth L1 Err (lower=better)")
        ax2.set_ylabel("L1 Error", color="#E11D48"); ax2.grid(False)
        l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8.5)
    else:
        ax.plot(eps_b, [x["val"]["veh_f1"] * 100 for x in hb], "D-", color="#DC2626", lw=2.2, label="Vehicle Detection F1 (%)")
        ax.set_title("4. Anchor-Free Object Detection from Latent z_t")
        ax.set_xlabel("Epoch"); ax.set_ylabel("F1 (%)"); ax.legend(loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(ARTIFACT_DIR, "fig1_phase1_training_curves.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved:", out)


def plot_3way_ablation():
    p_res = os.path.join(RPT_DIR, "phase15_3way_ablation_test.json")
    if not os.path.exists(p_res):
        return
    res = json.load(open(p_res))
    if not all(k in res for k in ["exp_a_baseline", "exp_b_unified", "exp_c_depth"]):
        return

    a = res["exp_a_baseline"]["test_all"]
    b = res["exp_b_unified"]["test_all"]
    c = res["exp_c_depth"]["test_all"]
    c84 = res["exp_c_depth"]["test_84k_driving"]
    cps = res["exp_c_depth"]["test_ps5_multi"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=180)
    fig.suptitle("Phase 1 & 1.5 Three-Way Ablation on Unseen Test Set (N=1,918): Same 1.07M Encoder", fontsize=13.5, fontweight="bold")

    metrics = [
        ("SSIM\n(x100)", a["ssim"] * 100, b["ssim"] * 100, c["ssim"] * 100),
        ("CLIP Cos\n(x100)", a["clip_cos"] * 100, b["clip_cos"] * 100, c["clip_cos"] * 100),
        ("CLIP ZS\nTop-1%", a["clip_zs_top1"] * 100, b["clip_zs_top1"] * 100, c["clip_zs_top1"] * 100),
        ("8-Cls\nmIoU%", a["sem_miou"] * 100, b["sem_miou"] * 100, c["sem_miou"] * 100),
        ("Vehicle\nIoU%", a["sem_per_class"]["Vehicle"] * 100, b["sem_per_class"]["Vehicle"] * 100, c["sem_per_class"]["Vehicle"] * 100),
        ("ObjDet\nVeh F1%", a["veh_f1"] * 100, b["veh_f1"] * 100, c["veh_f1"] * 100),
        ("Depth r\n(x100)", a["depth_corr"] * 100, b["depth_corr"] * 100, c["depth_corr"] * 100),
        ("Depth\nAcc10%", a["depth_acc10"] * 100, b["depth_acc10"] * 100, c["depth_acc10"] * 100),
    ]
    x = np.arange(len(metrics))
    w = 0.26
    ax = axes[0]
    r1 = ax.bar(x - w, [m[1] for m in metrics], w, label=f"Exp A: Pure Pixel AE ({a['psnr']:.1f}dB)", color="#94A3B8")
    r2 = ax.bar(x,     [m[2] for m in metrics], w, label=f"Exp B: Unified Ph1 ({b['psnr']:.1f}dB)", color="#3B82F6")
    r3 = ax.bar(x + w, [m[3] for m in metrics], w, label=f"Exp C: +Depth Ph1.5 ({c['psnr']:.1f}dB)", color="#0D9488")
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in metrics], fontsize=8.0)
    ax.set_ylim(0, 128); ax.set_ylabel("Score (%)")
    ax.set_title("A. Exp A (Pixel AE) vs Exp B (Unified) vs Exp C (+Depth)")
    ax.legend(loc="upper center", ncol=1, fontsize=7.8, framealpha=0.95)
    for bars in [r1, r2, r3]:
        for bar in bars:
            hv = bar.get_height()
            ax.annotate(f"{hv:.1f}", xy=(bar.get_x() + bar.get_width() / 2, hv), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=6.5, rotation=90)

    # Right: Exp C (+Depth) Cross-Domain Generalization
    ax = axes[1]
    dom = [
        ("PSNR\n(dB x3)", c84["psnr"] * 3, cps["psnr"] * 3, f"{c84['psnr']:.1f}dB", f"{cps['psnr']:.1f}dB"),
        ("CLIP Cos\n(x100)", c84["clip_cos"] * 100, cps["clip_cos"] * 100, f"{c84['clip_cos']*100:.1f}", f"{cps['clip_cos']*100:.1f}"),
        ("Sky IoU\n(%)", c84["sem_per_class"]["Sky"] * 100, cps["sem_per_class"]["Sky"] * 100, f"{c84['sem_per_class']['Sky']*100:.1f}", f"{cps['sem_per_class']['Sky']*100:.1f}"),
        ("Veh IoU\n(%)", c84["sem_per_class"]["Vehicle"] * 100, cps["sem_per_class"]["Vehicle"] * 100, f"{c84['sem_per_class']['Vehicle']*100:.1f}", f"{cps['sem_per_class']['Vehicle']*100:.1f}"),
        ("Veh Det\nF1 (%)", c84["veh_f1"] * 100, cps["veh_f1"] * 100, f"{c84['veh_f1']*100:.1f}", f"{cps['veh_f1']*100:.1f}"),
        ("Depth r\n(x100)", c84["depth_corr"] * 100, cps["depth_corr"] * 100, f"{c84['depth_corr']*100:.1f}", f"{cps['depth_corr']*100:.1f}"),
        ("Depth\nAcc10%", c84["depth_acc10"] * 100, cps["depth_acc10"] * 100, f"{c84['depth_acc10']*100:.1f}", f"{cps['depth_acc10']*100:.1f}"),
    ]
    x2 = np.arange(len(dom))
    w2 = 0.35
    b1 = ax.bar(x2 - w2 / 2, [m[1] for m in dom], w2, label="GTA6-84K Driving Test (N=1,359)", color="#0EA5E9")
    b2 = ax.bar(x2 + w2 / 2, [m[2] for m in dom], w2, label="PS5 Multi-Scene Walk/Parking (N=559)", color="#F97316")
    ax.set_xticks(x2); ax.set_xticklabels([m[0] for m in dom], fontsize=8.0)
    ax.set_ylim(0, 124); ax.set_ylabel("Score")
    ax.set_title("B. Exp C (+Depth) Cross-Domain Generalization")
    ax.legend(loc="upper center", ncol=1, fontsize=8.2, framealpha=0.95)
    for bar, m in zip(b1, dom):
        ax.annotate(m[3], xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0)
    for bar, m in zip(b2, dom):
        ax.annotate(m[4], xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(ARTIFACT_DIR, "fig2_phase15_3way_ablation.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved:", out)


def plot_latency():
    p_lat = os.path.join(RPT_DIR, "ane_latency_benchmark.json")
    if not os.path.exists(p_lat):
        return
    lat = json.load(open(p_lat))
    t4_sum = lat["teacher_clip_ms"] + lat["teacher_sem_ms"] + lat["teacher_yolo_ms"] + lat["teacher_depth_ms"]

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=180)
    labels = [
        "4 Separate Teachers\n(CLIP+ADE20K+YOLO+DepthV2)",
        "User Target Budget\n(<2.0 ms Encoder Goal)",
        "Exp C (+Depth): Encoder\n+ CLIP + Sem + Det + Depth",
        "Exp B (Phase 1): Encoder\n+ CLIP + SemSeg + ObjDet",
        "Unified Encoder Only\n(RGB -> Latent z_t)",
    ]
    vals = [
        t4_sum,
        2.0,
        lat["student_exp_c_p50_ms"],
        lat["student_exp_b_p50_ms"],
        lat["student_enc_p50_ms"],
    ]
    cols = ["#EF4444", "#F59E0B", "#0D9488", "#2563EB", "#10B981"]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=cols, height=0.55)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.2)
    ax.invert_yaxis()
    ax.axvline(2.0, color="#F59E0B", linestyle="--", lw=1.5, zorder=1)
    ax.set_xlabel("Single-Frame Inference Latency on Apple M4 ANE FP16 (ms, lower is better)")
    ax.set_title(f"M4 ANE Hardware Latency: Exp C (+Depth 4-Head) Achieves {t4_sum/lat['student_exp_c_p50_ms']:.1f}x Speedup", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.36)
    for bar, v in zip(bars, vals):
        fps = 1000.0 / max(0.01, v)
        txt_x = max(v + max(vals) * 0.018, 2.55) if v < 2.0 else v + max(vals) * 0.018
        ax.text(txt_x, bar.get_y() + bar.get_height() / 2, f"{v:.3f} ms  ({fps:,.0f} FPS)",
                va="center", fontsize=9.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85), zorder=5)
    plt.tight_layout()
    out = os.path.join(ARTIFACT_DIR, "fig3_phase15_ane_latency.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    plot_training_curves()
    plot_3way_ablation()
    plot_latency()
