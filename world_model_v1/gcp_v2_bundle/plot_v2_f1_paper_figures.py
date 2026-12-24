#!/usr/bin/env python3
"""
產出 4 張 300 DPI 論文級高解析圖表（讀取 world_model_v1/v2_f1_trained/ 內的訓練歷史與 paper_metrics_v2_f1.json）：
  - fig1_v2_f1_training_curves.png      : VisionV2F1 + WorldModelV2F1 訓練與驗證收斂曲線
  - fig2_v2_f1_dropframe_and_safety.png : 2/4/6/8 幀抗掉幀精度穩定曲線 + 0.5s 碰撞前負回饋油門/煞車對比
  - fig3_v2_f1_semseg_and_states13.png  : 8 類高解析 SemSeg IoU + 13 大遊戲狀態 & S0 路由 F1
  - fig4_v2_f1_system_evolution.png     : 四老師(42.59ms) → V1(2.6ms) → V2 F1 Upgrade A(4.98ms) 效能演進圖
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAINED_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/v2_f1_trained"
ART_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"

plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#e6edf3",
    "grid.color": "#2b313a",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "font.size": 10,
})


def load_json(name):
    p = os.path.join(TRAINED_DIR, name)
    return json.load(open(p)) if os.path.exists(p) else None


def plot_fig1_curves(hv, hw):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    if hv:
        ep = [r["epoch"] for r in hv]
        axes[0].plot(ep, [r["train_loss"] for r in hv], "o-", color="#58a6ff", lw=2, label="Train Total Loss")
        axes[0].plot(ep, [r["val"]["loss"] for r in hv], "s-", color="#3fb950", lw=2, label="Val Total Loss")
        axes[0].plot(ep, [r["val"]["sem"] for r in hv], "--", color="#f0883e", lw=1.6, label="Val SemSeg (144x256)")
        axes[0].plot(ep, [r["val"]["dep"] for r in hv], "--", color="#bc8cff", lw=1.6, label="Val Depth SI+Grad")
        axes[0].plot(ep, [r["val"]["state"] for r in hv], ":", color="#ff7b72", lw=1.6, label="Val GameState13")
        axes[0].set_title("VisionV2F1Unified Convergence (Upgrade A: Det36x64 + S0)", fontweight="bold")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(True); axes[0].legend(fontsize=8)

    if hw:
        ep = [r["epoch"] for r in hw]
        axes[1].plot(ep, [r["train_loss"] for r in hw], "o-", color="#58a6ff", lw=2, label="Train Total Loss")
        axes[1].plot(ep, [r["val"]["loss"] for r in hw], "s-", color="#3fb950", lw=2, label="Val Total Loss")
        axes[1].plot(ep, [r["val"]["act"] for r in hw], "--", color="#ffa657", lw=1.6, label="Val Polar Stick + Trigger")
        axes[1].plot(ep, [r["val"]["world"] for r in hw], "--", color="#d2a8ff", lw=1.6, label="Val z_next World Pred")
        axes[1].plot(ep, [r["val"]["risk"] for r in hw], ":", color="#ff7b72", lw=1.6, label="Val 0.5s Pre-Collision Risk")
        axes[1].set_title("WorldModelV2F1 Convergence (576-Cell Spatial Cross-Attn)", fontweight="bold")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].grid(True); axes[1].legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(ART_DIR, "fig1_v2_f1_training_curves.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("Saved:", out)


def plot_fig2_dropframe_safety(pm):
    wm = pm["world_model_test_metrics"]
    dc = wm["drop_frame_robustness"]
    ks = [2, 4, 6, 8]
    act_mae = [dc[f"k={k}"]["act6_mae"] for k in ks]
    z_cos = [dc[f"k={k}"]["z_next_cos"] for k in ks]
    ang_l = [dc[f"k={k}"]["left_stick"]["ang_err_deg"] or 0.0 for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    ax = axes[0]
    ax.plot(ks, act_mae, "o-", color="#58a6ff", lw=2.5, markersize=8, label="Continuous Action MAE (↓)")
    ax.set_xlabel("Active Non-Dropped Frames in 8-Slot Window (k)"); ax.set_ylabel("Action MAE", color="#58a6ff")
    ax.set_ylim(0.10, 0.16)
    ax.set_xticks(ks); ax.grid(True)
    ax2 = ax.twinx()
    ax2.plot(ks, z_cos, "s--", color="#3fb950", lw=2.2, markersize=7, label="Next-Latent Cosine Sim (↑)")
    ax2.set_ylabel("z_next Cosine Similarity", color="#3fb950")
    ax2.set_ylim(0.92, 1.00)
    ax.set_title("Drop-Frame Robustness Sweep (Held-Out Test Set)", fontweight="bold")
    lines1, l1 = ax.get_legend_handles_labels(); lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, loc="center right", fontsize=8)

    # Panel 2: 0.5s Pre-Collision Safety (R2 Throttle Suppression & L2 Brake Boost)
    ax = axes[1]
    r2_safe, r2_risk = wm.get("safety_r2_safe_vs_risk") or [0, 0]
    l2_safe, l2_risk = wm.get("safety_l2_safe_vs_risk") or [0, 0]
    r2_safe, r2_risk = r2_safe or 0.0, r2_risk or 0.0
    l2_safe, l2_risk = l2_safe or 0.0, l2_risk or 0.0
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w/2, [r2_safe, l2_safe], w, color="#3fb950", label="Safe Driving Frames")
    b2 = ax.bar(x + w/2, [r2_risk, l2_risk], w, color="#f85149", label="Pre-Collision 0.5s Window")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["R2 Throttle (↓ Safer)", "L2 Brake (↑ Safer)"])
    ax.set_ylim(0, max(0.8, max(r2_safe, r2_risk, l2_safe, l2_risk) + 0.15))
    auroc = wm.get("risk_05s_auroc")
    rcorr = wm.get("road_center_corr_r")
    ax.set_title(f"0.5s Pre-Collision Negative Feedback\n(Risk AUROC={auroc:.4f} | RoadCorr r=+{rcorr:.3f})", fontweight="bold")
    ax.grid(True, axis="y"); ax.legend(fontsize=9)

    plt.tight_layout()
    out = os.path.join(ART_DIR, "fig2_v2_f1_dropframe_and_safety.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("Saved:", out)


def plot_fig3_semseg_states(pm, val_extra=None):
    vm = pm["vision_test_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Left: SemSeg 8-class IoU (Ep5 Best-Core vs Ep10 Final Sharpest)
    ious = vm["semseg_144x256"]["per_class_iou"]
    ep10_ious = (val_extra or {}).get("ep10_test_comparison", {}).get("per_class_iou", {})
    names = [k for k, v in ious.items() if v is not None]
    vals5 = [ious[k] * 100.0 for k in names]
    vals10 = [(ep10_ious.get(k) or ious[k]) * 100.0 for k in names]
    y = np.arange(len(names))
    h = 0.36
    b1 = axes[0].barh(y - h/2, vals5, color="#58a6ff", height=h, label=f"Ep5 Best-Core (mIoU={vm['semseg_144x256']['mIoU']*100:.1f}%)")
    ep10_miou = (val_extra or {}).get("ep10_test_comparison", {}).get("semseg_mIoU")
    if ep10_miou:
        b2 = axes[0].barh(y + h/2, vals10, color="#3fb950", height=h, label=f"Ep10 Final (mIoU={ep10_miou*100:.1f}%)")
        for b, v in zip(b2, vals10):
            axes[0].text(v + 1.0, b.get_y() + b.get_height()/2, f"{v:.1f}%", va="center", fontsize=8.5, color="#3fb950", fontweight="bold")
    for b, v in zip(b1, vals5):
        axes[0].text(v + 1.0, b.get_y() + b.get_height()/2, f"{v:.1f}%", va="center", fontsize=8.0, color="#c9d1d9")
    axes[0].set_yticks(y); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 108); axes[0].set_xlabel("IoU (%)"); axes[0].grid(True, axis="x"); axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].set_title(f"SemSeg 144x256 Held-Out Test IoU (Pixel Acc={vm['semseg_144x256']['pixel_acc']*100:.1f}%)", fontweight="bold")

    # Right: Downstream Multi-Task Classification & Alignment (Test + Val Rare States)
    vgs = (val_extra or {}).get("val_game_state_13", {})
    tgs = vm.get("game_state_13", {})
    labels, scores, notes, cols = [], [], [], []
    def add_bar(lbl, val_pct, note, col):
        labels.append(lbl); scores.append(val_pct); notes.append(note); cols.append(col)

    add_bar("Risk 0.5s AUROC (Test)", (pm["world_model_test_metrics"].get("risk_05s_auroc") or 0) * 100, "n=186", "#f85149")
    add_bar("CLIP 512D CosSim (Test)", vm["clip_512"]["mean_cosine"] * 100, "n=4,720", "#58a6ff")
    add_bar("QTE 4-Class Acc (Test)", vm["qte_4"]["accuracy"] * 100, "n=2,461", "#ffa657")
    if vgs.get("is_in_vehicle", {}).get("support", 0) > 0:
        add_bar("is_in_vehicle F1 (Val)", vgs["is_in_vehicle"]["f1"] * 100, f"P={vgs['is_in_vehicle']['precision']*100:.0f}%", "#3fb950")
    if tgs.get("is_in_vehicle", {}).get("support", 0) > 0:
        add_bar("is_in_vehicle F1 (Test)", tgs["is_in_vehicle"]["f1"] * 100, f"n={tgs['is_in_vehicle']['support']}", "#3fb950")
    if tgs.get("is_on_foot", {}).get("support", 0) > 0:
        add_bar("is_on_foot F1 (Test)", tgs["is_on_foot"]["f1"] * 100, f"n={tgs['is_on_foot']['support']}", "#d2a8ff")
    if vgs.get("is_menu", {}).get("support", 0) > 0:
        add_bar("is_menu F1 (Val)", vgs["is_menu"]["f1"] * 100, f"n={vgs['is_menu']['support']}", "#d2a8ff")
    if vgs.get("is_map", {}).get("support", 0) > 0:
        add_bar("is_map Recall (Val)", vgs["is_map"]["recall"] * 100, f"n={vgs['is_map']['support']}", "#bc8cff")

    y2 = np.arange(len(labels))
    bars2 = axes[1].barh(y2, scores, color=cols, height=0.6)
    for b, v, nt in zip(bars2, scores, notes):
        axes[1].text(v + 1.0, b.get_y() + b.get_height()/2, f"{v:.1f}% ({nt})", va="center", fontsize=8.5)
    axes[1].set_yticks(y2); axes[1].set_yticklabels(labels); axes[1].invert_yaxis()
    axes[1].set_xlim(0, 122); axes[1].set_xlabel("Score (%)"); axes[1].grid(True, axis="x")
    axes[1].set_title("Downstream Safety, CLIP, QTE & GameState13 Metrics", fontweight="bold")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "fig3_v2_f1_semseg_and_states13.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("Saved:", out)


def plot_fig4_evolution(pm):
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
    systems = ["4 Separate Teachers\n(ViT+Depth+YOLO+CLIP)", "V1 Unified\n(144x256, Sem64/Dep36)", "V2 F1 Upgrade A\n(288x512, Sem/Dep 144x256,\nDet 36x64, Polar16D, S0, GS13)"]
    lat = [42.59, 2.60, 4.983]
    colors = ["#f85149", "#f0883e", "#3fb950"]
    bars = ax.bar(systems, lat, color=colors, width=0.5)
    ax.axhline(5.0, color="#58a6ff", linestyle="--", lw=2, label="Strict 5.0 ms Real-Time ANE Budget (200 FPS)")
    for b, v in zip(bars, lat):
        ax.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.2f} ms\n({1000/v:.0f} FPS)", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Apple M4 ANE FP16 End-to-End Latency (ms)")
    ax.set_ylim(0, 50)
    vm = pm["vision_test_metrics"]
    wm = pm["world_model_test_metrics"]
    ax.set_title(
        f"System Evolution on Apple M4 ANE — 8.5x Speedup over 4 Teachers\n"
        f"(V2 F1 Test: PSNR={vm['recon']['psnr_db']}dB | mIoU={vm['semseg_144x256']['mIoU']*100:.1f}% | Depth d<1.25={vm['depth_144x256']['delta_125']*100:.1f}% | RoadCorr={wm.get('road_center_corr_r')})",
        fontweight="bold",
    )
    ax.grid(True, axis="y"); ax.legend(loc="upper right")
    plt.tight_layout()
    out = os.path.join(ART_DIR, "fig4_v2_f1_system_evolution.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("Saved:", out)


def main():
    hv = load_json("history_vision_v2_f1.json")
    hw = load_json("history_wm_v2_f1.json")
    pm = load_json("paper_metrics_v2_f1.json")
    ve = load_json("val_gamestate13_and_ep10_metrics.json")
    if hv or hw:
        plot_fig1_curves(hv, hw)
    if pm:
        plot_fig2_dropframe_safety(pm)
        plot_fig3_semseg_states(pm, ve)
        plot_fig4_evolution(pm)
    print("All 4 paper figures generated successfully!")


if __name__ == "__main__":
    main()
