#!/usr/bin/env python3
"""
終極離線評測與 2x2 AI vs 真人手把對比影片生成器：
- 支援單模型 (v6 ResNet18 / v7 MobileNetV3-Small CILRS) 與 雙骨幹異質集成 (v6 + v7 Ensemble)
- 在完全未見過的 Test 集 (8,151 幀 = 4.5 分鐘 GTA 6 實機駕駛) 上執行 5 場景全量壓測：
  Clean 30fps / RemotePlay Drop-15%+1f / Drop-25%+1f / Drop-40%+2f / Pure-Vision Free-Drive
- 實測 M4 MPS 單幀 Ring-Buffer 延遲 (p50/p95/FPS) 與 Temporal Ensembling 抖動抑制
- 產出 1280x720 30fps H.264 (avc1) 2x2 高難度對比影片 + 4 時刻抽查拼圖
"""
import argparse
import json
import os
import subprocess
import time
import cv2
import numpy as np
import torch
import torch.nn as nn

from model import EarlyFusionRemotePlayNet, NUM_HIST_FRAMES, NUM_CHUNK_STEPS
from train import evaluate_scenarios
from train_v6 import GeneralizedEF16DrivingNet
from train_v7_cilrs import CILRSCompactEF16Net

CACHE_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/cache"
OUT_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/e2e_driver/reports"
PROOF_DIR = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs"
ARTIFACT_DIR = "/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PROOF_DIR, exist_ok=True)

CMD_NAMES = {0: "LEFT", 1: "STRAIGHT", 2: "RIGHT", 3: "FREE"}
CMD_COLORS = {0: (0, 210, 255), 1: (120, 235, 130), 2: (255, 180, 60), 3: (200, 160, 255)}


def load_single_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "EarlyFusionRemotePlayNet")
    if arch == "CILRSCompactEF16Net":
        m = CILRSCompactEF16Net(pretrained=False).to(device)
    elif arch == "GeneralizedEF16DrivingNet":
        m = GeneralizedEF16DrivingNet(pretrained=False).to(device)
    else:
        m = EarlyFusionRemotePlayNet(pretrained=False).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m, ckpt


class EnsembleDrivingNet(nn.Module):
    """異質雙骨幹集成：融合 ResNet18 (FiLM) 與 MobileNetV3-Small (CILRS 4 分支頭)，大幅降低預測方差與抗過擬合。"""

    def __init__(self, models: list, weights: list):
        super().__init__()
        self.models = nn.ModuleList(models)
        w = np.array(weights, dtype=np.float32)
        self.weights = (w / w.sum()).tolist()

    def forward(self, frames_01: torch.Tensor, cmd: torch.Tensor):
        c_acc = None
        b_acc = None
        for m, w in zip(self.models, self.weights):
            ch, brk = m(frames_01, cmd)
            c_acc = ch * w if c_acc is None else c_acc + ch * w
            b_acc = brk * w if b_acc is None else b_acc + brk * w
        return c_acc, b_acc


class StreamingRingBufferDriver:
    def __init__(self, model: nn.Module, device: torch.device, hist_offsets: np.ndarray):
        self.model = model
        self.device = device
        self.hist_offsets = hist_offsets
        self.max_back = int(-hist_offsets[0])
        self.reset()

    def reset(self):
        self.frame_buf = []
        self.chunk_history = []

    @torch.no_grad()
    def step(self, rgb_u8: np.ndarray, cmd_id: int, use_ensembling: bool = True):
        t0 = time.perf_counter()
        is_dup = False
        if len(self.frame_buf) > 0:
            d_last = float(np.mean(np.abs(rgb_u8[::8, ::8].astype(np.float32) - self.frame_buf[-1][::8, ::8].astype(np.float32))) / 25.5)
            is_dup = d_last < 0.025

        self.frame_buf.append(rgb_u8)
        if len(self.frame_buf) > self.max_back + 4:
            self.frame_buf.pop(0)

        cur = len(self.frame_buf) - 1
        picks = [max(0, cur + int(o)) for o in self.hist_offsets]
        seq = np.stack([self.frame_buf[p] for p in picks], axis=0)

        x = torch.from_numpy(seq).permute(0, 3, 1, 2).unsqueeze(0).float().div_(255.0).to(self.device)
        ct = torch.tensor([cmd_id], dtype=torch.long, device=self.device)
        chunk, brk_logit = self.model(x, ct)
        chunk_np = chunk.squeeze(0).cpu().numpy()
        brk_prob = float(torch.sigmoid(brk_logit).item())

        self.chunk_history.append(chunk_np)
        if len(self.chunk_history) > 9:
            self.chunk_history.pop(0)

        if use_ensembling:
            weights = [0.55, 0.25, 0.13, 0.07]
            acc = np.zeros(3, dtype=np.float32)
            w_sum = 0.0
            for k, w in enumerate(weights):
                age = k * 2
                if len(self.chunk_history) > age and k < NUM_CHUNK_STEPS:
                    acc += w * self.chunk_history[-(age + 1)][k]
                    w_sum += w
            out = acc / max(1e-6, w_sum)
        else:
            out = chunk_np[0]

        if self.device.type == "mps":
            torch.mps.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return float(out[0]), float(out[1]), float(out[2]), chunk_np, brk_prob, is_dup, ms


def pick_4_diverse_test_clips(labels: dict, clip_len: int = 540):
    test_idx = labels["test_idx"]
    steer = labels["steer"]
    brake = labels["brake"]
    ep = labels["episode_id"]

    cands = []
    idx_set = set(int(x) for x in test_idx)
    for s in test_idx[::90]:
        s = int(s)
        e = s + clip_len
        if e - 1 not in idx_set or ep[s] != ep[e - 1]:
            continue
        seg_s = steer[s:e]
        seg_b = brake[s:e]
        turn_score = float(np.mean(np.abs(seg_s) > 0.25)) + float(np.std(seg_s))
        brk_score = float(np.mean(seg_b > 0.15)) * 4.0 + float(np.mean(np.abs(seg_s) > 0.20))
        cands.append((s, turn_score, brk_score))

    chosen, used = [], []
    overlaps = lambda s: any(abs(s - u) < clip_len * 0.85 for u in used)

    for c in sorted(cands, key=lambda x: -x[1]):
        if not overlaps(c[0]):
            chosen.append(("1) Test Sharp Turns (Clean 30fps)", c[0], 0.0, False))
            used.append(c[0]); break
    for c in sorted(cands, key=lambda x: -x[2]):
        if not overlaps(c[0]):
            chosen.append(("2) Test Heavy Braking & Traffic (Clean)", c[0], 0.0, False))
            used.append(c[0]); break
    for c in sorted(cands, key=lambda x: -(x[1] + x[2])):
        if not overlaps(c[0]):
            chosen.append(("3) RemotePlay Stress: 30% Frame Drop!", c[0], 0.30, False))
            used.append(c[0]); break
    for c in sorted(cands, key=lambda x: -x[1]):
        if not overlaps(c[0]):
            chosen.append(("4) Pure Vision Free-Drive (No Cmd)", c[0], 0.0, True))
            used.append(c[0]); break
    return chosen


def draw_panel(rgb, title, cmd_id, gt_s, gt_t, gt_b, ai_s, ai_t, ai_b, chunk, is_dropped, err_ema):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    panel = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_LINEAR)

    cv2.rectangle(panel, (0, 0), (640, 36), (14, 16, 22), -1)
    cv2.putText(panel, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 244, 250), 1, cv2.LINE_AA)

    cname, ccol = CMD_NAMES[cmd_id], CMD_COLORS[cmd_id]
    cv2.rectangle(panel, (430, 6), (528, 30), (32, 36, 48), -1)
    cv2.rectangle(panel, (430, 6), (528, 30), ccol, 1)
    cv2.putText(panel, f"CMD:{cname}", (436, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, ccol, 1, cv2.LINE_AA)

    if is_dropped:
        cv2.rectangle(panel, (536, 6), (632, 30), (30, 30, 210), -1)
        cv2.putText(panel, "DROP FRAME", (542, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(panel, f"MAE:{err_ema:.2f}", (542, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 220, 190), 1, cv2.LINE_AA)

    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 258), (640, 360), (12, 14, 20), -1)
    cv2.addWeighted(overlay, 0.72, panel, 0.28, 0, panel)

    cx_arc, cy_arc = 92, 344
    cv2.line(panel, (cx_arc, 272), (cx_arc, 348), (60, 65, 75), 1)
    pts = [(cx_arc, cy_arc)]
    x_cur = float(cx_arc)
    for k in range(NUM_CHUNK_STEPS):
        x_cur += float(chunk[k, 0]) * 11.0
        pts.append((int(np.clip(x_cur, 16, 168)), int(cy_arc - (k + 1) * 9.0)))
    for i in range(len(pts) - 1):
        cv2.line(panel, pts[i], pts[i + 1], (255, 215, 0), 2, cv2.LINE_AA)
    cv2.putText(panel, "AI 0.5s Arc", (42, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 90), 1, cv2.LINE_AA)

    scx, hw = 340, 135
    cv2.putText(panel, f"HUMAN STR {gt_s:+.2f}", (195, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 240, 130), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (scx - hw, 292), (scx + hw, 308), (35, 40, 48), -1)
    cv2.line(panel, (scx, 290), (scx, 310), (190, 190, 190), 1)
    gx = int(scx + np.clip(gt_s, -1.0, 1.0) * (hw - 4))
    cv2.rectangle(panel, (min(scx, gx), 294), (max(scx, gx), 306), (70, 225, 95), -1)

    cv2.putText(panel, f"AI    STR {ai_s:+.2f}", (195, 326), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 70), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (scx - hw, 332), (scx + hw, 348), (35, 40, 48), -1)
    cv2.line(panel, (scx, 330), (scx, 350), (190, 190, 190), 1)
    ax = int(scx + np.clip(ai_s, -1.0, 1.0) * (hw - 4))
    cv2.rectangle(panel, (min(scx, ax), 334), (max(scx, ax), 346), (255, 200, 40), -1)

    for lbl, val, bx, col in [
        ("H-R2", gt_t, 502, (70, 220, 90)),
        ("A-R2", ai_t, 534, (255, 210, 60)),
        ("H-L2", gt_b, 574, (60, 80, 245)),
        ("A-L2", ai_b, 606, (180, 90, 255)),
    ]:
        cv2.rectangle(panel, (bx, 278), (bx + 22, 340), (35, 40, 48), -1)
        bh = int(np.clip(val, 0.0, 1.0) * 60)
        if bh > 0:
            cv2.rectangle(panel, (bx + 2, 340 - bh), (bx + 20, 340), col, -1)
        cv2.putText(panel, lbl, (bx - 3, 354), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=[])
    parser.add_argument("--tag", type=str, default="ensemble_v6v7_8f")
    parser.add_argument("--clip-sec", type=int, default=18)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    labels = dict(np.load(os.path.join(CACHE_DIR, "labels_and_splits.npz")))
    mm_path = os.path.join(CACHE_DIR, "frames_144x256_rgb.dat")
    mm = np.memmap(mm_path, dtype=np.uint8, mode="r", shape=(len(labels["steer"]), 144, 256, 3))

    models, ckpts = [], []
    for p in args.ckpts:
        m, ck = load_single_model(p, device)
        models.append(m); ckpts.append(ck)
        print(f"[eval] Loaded {os.path.basename(p)} (arch={ck.get('arch')}, ep={ck.get('epoch')})", flush=True)

    test_idx = labels["test_idx"]
    test_scenarios = [
        ("test_clean", 0.0, 0, False),
        ("test_drop15_lat1", 0.15, -1, False),
        ("test_drop25_lat1", 0.25, -1, False),
        ("test_drop40_lat2", 0.40, -2, False),
        ("test_free_drive", 0.0, 0, True),
    ]

    # 先比較各單體模型與集成模型在全量 8,151 幀 Test 集上的表現！
    all_model_results = {}
    if len(models) > 1:
        w = args.weights if len(args.weights) == len(models) else [1.0] * len(models)
        ens_model = EnsembleDrivingNet(models, w).to(device)
        ens_model.eval()
        for m, ck in zip(models, ckpts):
            name = ck.get("run_name", "single")
            t0 = time.time()
            r = evaluate_scenarios(m, mm_path, labels, test_idx, device, [("test_clean", 0.0, 0, False), ("test_drop30", 0.30, -1, False), ("test_free_drive", 0.0, 0, True)], batch_size=64)
            all_model_results[name] = r
            print(f"[PK Single: {name}] ({time.time()-t0:.1f}s) CLEAN corr={r['test_clean']['steer_corr']:.3f} acc={r['test_clean']['turn_dir_acc']*100:.1f}% | DROP30 corr={r['test_drop30']['steer_corr']:.3f} | FREE corr={r['test_free_drive']['steer_corr']:.3f}", flush=True)
        active_model = ens_model
    else:
        active_model = models[0]

    t0 = time.time()
    test_res = evaluate_scenarios(active_model, mm_path, labels, test_idx, device, test_scenarios, batch_size=64)
    print(f"\n[eval] FULL 8,151-frame Test ({args.tag}) 5-scenario eval done in {time.time()-t0:.1f}s:", flush=True)
    for k, v in test_res.items():
        print(
            f"  {k:18s}: steer_mae={v['steer_mae']:.4f} chunk_mae={v['chunk_steer_mae']:.4f} "
            f"corr={v['steer_corr']:.3f} turn_acc={v['turn_dir_acc']*100:.1f}% "
            f"thr_corr={v['thr_corr']:.3f} brk_f1={v['brk_f1']:.3f} (P={v['brk_prec']:.2f} R={v['brk_rec']:.2f})",
            flush=True,
        )

    # 2. M4 MPS 單幀 Ring-Buffer 延遲 + Temporal Ensembling 平滑度實測
    driver = StreamingRingBufferDriver(active_model, device, labels["hist_offsets"])
    bench_start = int(test_idx[100])
    lat_ms, raw_s, ens_s, gt_s_arr = [], [], [], []
    for k in range(20):
        driver.step(np.array(mm[bench_start + k]), int(labels["cmd"][bench_start + k]), True)
    driver.reset()
    for k in range(400):
        fi = bench_start + k
        se, _, _, ch, _, _, ms = driver.step(np.array(mm[fi]), int(labels["cmd"][fi]), True)
        lat_ms.append(ms); raw_s.append(float(ch[0, 0])); ens_s.append(se); gt_s_arr.append(float(labels["steer"][fi]))

    raw_s = np.array(raw_s[30:]); ens_s = np.array(ens_s[30:]); gt_s_arr = np.array(gt_s_arr[30:])
    latency_stats = {
        "p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
        "mean_ms": round(float(np.mean(lat_ms)), 2),
        "max_fps": round(1000.0 / max(0.1, float(np.mean(lat_ms))), 1),
        "raw_steer_mae": round(float(np.mean(np.abs(raw_s - gt_s_arr))), 4),
        "ens_steer_mae": round(float(np.mean(np.abs(ens_s - gt_s_arr))), 4),
        "raw_jerk": round(float(np.mean(np.abs(np.diff(raw_s)))), 4),
        "ens_jerk": round(float(np.mean(np.abs(np.diff(ens_s)))), 4),
        "human_jerk": round(float(np.mean(np.abs(np.diff(gt_s_arr)))), 4),
    }
    print(f"[eval] Ring-Buffer Latency & Smoothing: {latency_stats}", flush=True)

    # 3. 渲染 2x2 高難度 Test 集對比影片
    clip_len = args.clip_sec * 30
    clips = pick_4_diverse_test_clips(labels, clip_len=clip_len)
    drivers = [StreamingRingBufferDriver(active_model, device, labels["hist_offsets"]) for _ in range(4)]
    err_emas = [0.0] * 4
    last_rgbs = [None] * 4
    rngs = [np.random.default_rng(777 + i) for i in range(4)]

    for i, (_, s_idx, _, free_mode) in enumerate(clips):
        for pre in range(max(0, s_idx - 28), s_idx):
            c_id = 3 if free_mode else int(labels["cmd"][pre])
            drivers[i].step(np.array(mm[pre]), c_id, True)
            last_rgbs[i] = np.array(mm[pre])

    final_mp4_name = f"e2e_offline_eval_{args.tag}.mp4"
    proof_mp4 = os.path.join(PROOF_DIR, final_mp4_name)
    art_mp4 = os.path.join(ARTIFACT_DIR, final_mp4_name)
    art_strip = os.path.join(ARTIFACT_DIR, f"e2e_offline_eval_{args.tag}_strip.jpg")

    writer = cv2.VideoWriter(proof_mp4, cv2.VideoWriter_fourcc(*"avc1"), 30.0, (1280, 720))
    strip_picks = {int(clip_len * p) for p in [0.15, 0.40, 0.65, 0.88]}
    strip_frames = []

    for f in range(clip_len):
        panels = []
        for i, (title, s_idx, drop_p, free_mode) in enumerate(clips):
            fi = s_idx + f
            dropped = False
            if drop_p > 0.0 and rngs[i].random() < drop_p and last_rgbs[i] is not None:
                rgb = last_rgbs[i]
                dropped = True
            else:
                rgb = np.array(mm[fi])
                last_rgbs[i] = rgb

            c_id = 3 if free_mode else int(labels["cmd"][fi])
            ai_s, ai_t, ai_b, ch, _, _, _ = drivers[i].step(rgb, c_id, True)
            gt_s = float(labels["steer"][fi])
            gt_t = float(labels["throttle"][fi])
            gt_b = float(labels["brake"][fi])
            err_emas[i] = 0.92 * err_emas[i] + 0.08 * abs(ai_s - gt_s)
            panels.append(draw_panel(rgb, title, c_id, gt_s, gt_t, gt_b, ai_s, ai_t, ai_b, ch, dropped, err_emas[i]))

        frame = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
        writer.write(frame)
        if f in strip_picks:
            strip_frames.append(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA))

    writer.release()
    subprocess.run(["cp", proof_mp4, art_mp4], check=True)

    if len(strip_frames) == 4:
        strip_grid = np.vstack([
            np.hstack([strip_frames[0], strip_frames[1]]),
            np.hstack([strip_frames[2], strip_frames[3]]),
        ])
        cv2.imwrite(art_strip, strip_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    summary = {
        "ckpts": args.ckpts,
        "tag": args.tag,
        "single_model_pk": all_model_results,
        "test_metrics": test_res,
        "latency_and_smoothing": latency_stats,
        "clips": [{"title": c[0], "start_idx": int(c[1]), "drop_prob": c[2], "free_mode": c[3]} for c in clips],
        "proof_mp4": proof_mp4,
        "artifact_mp4": art_mp4,
        "artifact_strip": art_strip,
    }
    report_json = os.path.join(OUT_DIR, f"eval_summary_{args.tag}.json")
    with open(report_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] Summary: {report_json}\n[eval] Video  : {proof_mp4}\n[eval] Strip  : {art_strip}", flush=True)


if __name__ == "__main__":
    main()
