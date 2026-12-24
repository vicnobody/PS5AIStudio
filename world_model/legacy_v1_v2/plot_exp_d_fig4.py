#!/usr/bin/env python3
"""Plot publication-grade Fig 4: Exp D Temporal Consistency & 5-Condition Stress Robustness."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RPT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1/reports"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"

plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})


def main():
    d = json.load(open(os.path.join(RPT_DIR, "exp_d_temporal_stress_report.json")))
    m = d["main_ablation"]
    s = d["stress_suite"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.suptitle("Exp D Temporal Consistency Upgrade & 5-Condition PS5 Remote Play Stress Suite (Test N=1,918)",
                 fontsize=12.5, fontweight="bold")

    # Left: Temporal Flicker Reduction (Normalized relative to Exp C Raw = 100%, lower is better)
    ax = axes[0]
    c, dr, ds = m["exp_c_raw"], m["exp_d_raw"], m["exp_d_stabilized"]
    keys = [
        ("Static Latent\nDrift (L1)", "static_z_drift", "{:.3f}"),
        ("SemSeg Static\nFlip Rate (%)", "static_sem_flip_pct", "{:.2f}%"),
        ("Depth Static\nFlicker (L1)", "static_dep_flicker", "{:.4f}"),
        ("Vehicle Box\nCount Jitter", "veh_box_jitter", "{:.3f}"),
    ]
    x = np.arange(len(keys))
    w = 0.26
    vc = [100.0 for _ in keys]
    vdr = [100.0 * dr[k] / max(1e-8, c[k]) for _, k, _ in keys]
    vds = [100.0 * ds[k] / max(1e-8, c[k]) for _, k, _ in keys]

    b1 = ax.bar(x - w, vc, w, label="Exp C Raw (Baseline = 100%)", color="#94A3B8")
    b2 = ax.bar(x, vdr, w, label="Exp D Temporal-Trained (Raw)", color="#3B82F6")
    b3 = ax.bar(x + w, vds, w, label="Exp D + Motion-Adaptive Stabilizer", color="#10B981")
    ax.axhline(100.0, color="#64748B", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(x); ax.set_xticklabels([t for t, _, _ in keys], fontsize=8.5)
    ymax_a = max(128.0, max(vc + vdr + vds) * 1.25)
    ax.set_ylim(0, ymax_a)
    ax.set_ylabel("Relative Temporal Flicker (%, Lower = More Stable)")
    ax.set_title("A. Frame-to-Frame Flicker Reduction (Lower is Better)")
    ax.legend(loc="upper center", ncol=1, fontsize=8.0, framealpha=0.95)
    for bars, src in [(b1, c), (b2, dr), (b3, ds)]:
        for bar, (_, k, fmt) in zip(bars, keys):
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%\n({fmt.format(src[k])})",
                        xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=6.6)

    # Right: 5-Condition Perturbation Robustness (Depth r * 100 & SemSeg Static Flip %)
    ax = axes[1]
    conds = [
        ("Clean\nBaseline", "clean"),
        ("JPEG Q25\nCompress", "jpeg_q25"),
        ("Motion Blur\n(7px Turn)", "motion_blur7"),
        ("Low-Light\n(Gamma 1.65)", "low_light"),
        ("33% Frame\nDrop", "frame_drop_33pct"),
    ]
    x2 = np.arange(len(conds))
    w2 = 0.34
    fl_c = [s[k]["exp_c_raw"]["static_sem_flip_pct"] for _, k in conds]
    fl_d = [s[k]["exp_d_stabilized"]["static_sem_flip_pct"] for _, k in conds]
    r1 = ax.bar(x2 - w2 / 2, fl_c, w2, label="Exp C Raw — SemSeg Flip % (Lower Better)", color="#F97316")
    r2 = ax.bar(x2 + w2 / 2, fl_d, w2, label="Exp D+Stab — SemSeg Flip % (Lower Better)", color="#0D9488")
    ax.set_xticks(x2); ax.set_xticklabels([t for t, _ in conds], fontsize=8.2)
    ymax = max(max(fl_c), max(fl_d)) * 1.42
    ax.set_ylim(0, max(10.0, ymax))
    ax.set_ylabel("Static SemSeg Flip Rate (%, Lower is Better)")
    ax.set_title("B. 5-Condition PS5 Remote Play Stress Robustness")
    ax.legend(loc="upper center", fontsize=8.0, framealpha=0.95)
    for bar, (_, k) in zip(r1, conds):
        dr_v = s[k]["exp_c_raw"]["depth_r"]
        ax.annotate(f"{bar.get_height():.1f}%\n(r={dr_v:.2f})", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.8)
    for bar, (_, k) in zip(r2, conds):
        dr_v = s[k]["exp_d_stabilized"]["depth_r"]
        ax.annotate(f"{bar.get_height():.1f}%\n(r={dr_v:.2f})", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(ARTIFACT_DIR, "fig4_exp_d_temporal_and_stress.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved:", out, flush=True)


if __name__ == "__main__":
    main()
