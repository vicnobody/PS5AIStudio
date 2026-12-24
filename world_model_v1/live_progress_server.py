#!/usr/bin/env python3
"""
Lightweight read-only live progress dashboard for World Model Phase 1 & 1.5.
Serves real-time auto-updating HTML progress bars & metrics on http://127.0.0.1:8789.
Does not modify any existing PS5AIStudio modules.
"""
import http.server
import json
import os
import re
import socketserver
import time
from pathlib import Path

WM = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1")
TASK_DIR = Path("/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/.system_generated/tasks")
PROOF_MP4 = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/logs/tuning_proofs/phase15_unified_depth_demo.mp4")
REPORT_MD = Path("/Users/hsucw/.gemini/antigravity/brain/2cc22245-1d8b-47a8-ae6f-68f0367b8fa0/Phase1與1_5統一2ms多老師編碼器論文研究報告.md")
PORT = 8789


def read_text_safe(p: Path) -> str:
    try:
        return p.read_text(errors="ignore")
    except Exception:
        return ""


def collect_status() -> dict:
    # Stage 1: Dataset & 4 Teachers
    s1_files = [
        WM / "cache/frames_144x256_rgb.dat",
        WM / "cache/teacher_clip_512.f32",
        WM / "cache/teacher_sem_64x64.u8",
        WM / "cache/teacher_det_grid.npy",
        WM / "cache/teacher_depth_36x64.f32",
    ]
    s1_done = sum(1 for f in s1_files if f.exists())
    s1_pct = round(100.0 * s1_done / len(s1_files), 1)

    # Stage 2: ANE <2ms Arch & Bench
    s2_pct = 100.0 if (WM / "ane_bench").exists() else 0.0

    # Read task-22522 log for Exp B & Exp A
    t22522 = read_text_safe(TASK_DIR / "task-22522.log")

    # Stage 3: Exp B (24 epochs)
    uni_eps = re.findall(r"\[Unified Ep (\d+)/(\d+)", t22522)
    exp_b_cur = int(uni_eps[-1][0]) if uni_eps else 0
    exp_b_tot = int(uni_eps[-1][1]) if uni_eps else 24
    if (WM / "reports/history_phase1_unified.json").exists():
        try:
            h = json.loads((WM / "reports/history_phase1_unified.json").read_text())
            exp_b_cur = max(exp_b_cur, len(h))
        except Exception:
            pass
    s3_pct = min(100.0, round(100.0 * exp_b_cur / max(1, exp_b_tot), 1))
    s3_detail = f"Ep {exp_b_cur}/{exp_b_tot} (BEST Ep15 score=0.7312)" if exp_b_cur >= exp_b_tot else f"Ep {exp_b_cur}/{exp_b_tot}"

    # Stage 4: Exp A (18 AE + 8 Probe = 26 steps, weighted ~85% AE, 15% Probe)
    ae_eps = re.findall(r"\[Baseline-AE Ep (\d+)/(\d+)[^\n]*", t22522)
    pr_eps = re.findall(r"\[Baseline-Probe (?:Ep )?(\d+)/(\d+)[^\n]*", t22522)
    ae_cur = int(ae_eps[-1][0]) if ae_eps else 0
    ae_tot = int(ae_eps[-1][1]) if ae_eps else 18
    pr_cur = int(pr_eps[-1][0]) if pr_eps else 0
    pr_tot = int(pr_eps[-1][1]) if pr_eps else 8
    exp_a_done = (WM / "checkpoints/phase1_baseline_best.pt").exists() and pr_cur >= pr_tot
    if (WM / "reports/history_phase1_baseline.json").exists():
        exp_a_done = True
        ae_cur, pr_cur = ae_tot, pr_tot
    s4_pct = 100.0 if exp_a_done else round(85.0 * (ae_cur / max(1, ae_tot)) + 15.0 * (pr_cur / max(1, pr_tot)), 1)
    if exp_a_done:
        s4_detail = "AE 18/18 + Probes 8/8 已完成"
    elif "Freezing Encoder" in t22522 or pr_cur > 0:
        s4_detail = f"AE 18/18 完成 ▶ 凍結 Probes Ep {pr_cur}/{pr_tot}"
    elif ae_cur > 0:
        last_ae_line = [l for l in t22522.splitlines() if "[Baseline-AE Ep" in l][-1]
        m_psnr = re.search(r"PSNR=([0-9.]+dB)\s+SSIM=([0-9.]+)", last_ae_line)
        extra = f" (Val {m_psnr.group(1)}, SSIM {m_psnr.group(2)})" if m_psnr else ""
        s4_detail = f"▶ 純像素 AE Ep {ae_cur}/{ae_tot}{extra}"
    else:
        s4_detail = "排隊等待 Exp B 完成"

    # Stage 5: Phase 1.5 (Exp C 10 ep + Probe Unified 6 ep + Probe Baseline 6 ep)
    p15_log = read_text_safe(WM / "reports/phase15_live.log")
    # Also scan any task logs that mention train_phase1_5_depth
    if not p15_log:
        for lf in sorted(TASK_DIR.glob("task-*.log")):
            txt = read_text_safe(lf)
            if "[Phase1.5:" in txt:
                p15_log += "\n" + txt
    c_eps = re.findall(r"\[ExpC\+Depth Ep (\d+)/(\d+)", p15_log)
    pu_eps = re.findall(r"\[probe_unified Ep (\d+)/(\d+)", p15_log)
    pb_eps = re.findall(r"\[probe_baseline Ep (\d+)/(\d+)", p15_log)
    c_cur = int(c_eps[-1][0]) if c_eps else 0
    pu_cur = int(pu_eps[-1][0]) if pu_eps else 0
    pb_cur = int(pb_eps[-1][0]) if pb_eps else 0
    if (WM / "reports/history_phase15_exp_c_depth.json").exists():
        try:
            c_cur = max(c_cur, len(json.loads((WM / "reports/history_phase15_exp_c_depth.json").read_text())))
        except Exception:
            pass
    if (WM / "reports/history_phase15_probe_unified.json").exists():
        try:
            pu_cur = max(pu_cur, len(json.loads((WM / "reports/history_phase15_probe_unified.json").read_text())))
        except Exception:
            pass
    if (WM / "reports/history_phase15_probe_baseline.json").exists():
        try:
            pb_cur = max(pb_cur, len(json.loads((WM / "reports/history_phase15_probe_baseline.json").read_text())))
        except Exception:
            pass
    # Weights inside stage 5: Exp C (10 ep, ~65%), probe_unified (6 ep, ~17.5%), probe_baseline (6 ep, ~17.5%)
    s5_pct = round(min(100.0, 65.0 * min(c_cur, 10) / 10.0 + 17.5 * min(pu_cur, 6) / 6.0 + 17.5 * min(pb_cur, 6) / 6.0), 1)
    if s5_pct >= 100.0:
        s5_detail = "Exp C 10/10 + A/B 深度 Probe 各 6/6 全數完成"
    elif pb_cur > 0 or pu_cur >= 6:
        s5_detail = f"Exp C 10/10 ✓ | Exp B DepthProbe 6/6 ✓ ▶ Exp A DepthProbe {pb_cur}/6"
    elif pu_cur > 0 or c_cur >= 10:
        s5_detail = f"Exp C 10/10 ✓ ▶ Exp B DepthProbe {pu_cur}/6"
    elif c_cur > 0 or "[Phase1.5:exp_c_depth]" in p15_log:
        s5_detail = f"▶ Exp C (+DepthHead) 微調 Ep {c_cur}/10"
    else:
        s5_detail = "排隊中（Exp A 結束即自動啟動）"

    # Stage 6: Eval + ANE 4-Head + Video + Report
    s6_checks = [
        (WM / "reports/phase15_3way_ablation_test.json").exists(),
        PROOF_MP4.exists(),
        (WM / "reports/ane_latency_benchmark.json").exists() and "exp_c" in read_text_safe(WM / "reports/ane_latency_benchmark.json").lower(),
        REPORT_MD.exists(),
    ]
    s6_pct = round(100.0 * sum(s6_checks) / len(s6_checks), 1)
    s6_labels = ["Test三方消融", "6格實測影片", "4頭ANE壓測", "論文級報告"]
    s6_done_names = [lbl for lbl, ok in zip(s6_labels, s6_checks) if ok]
    s6_detail = "全數交付完成 ✓" if s6_pct >= 100 else (f"已完成: {', '.join(s6_done_names)}" if s6_done_names else "待 Phase 1.5 完成後執行")

    # Weighted total progress (by real runtime minutes: 15, 10, 72, 52, 28, 5 = 182 min)
    weights = [15, 10, 72, 52, 28, 5]
    pcts = [s1_pct, s2_pct, s3_pct, s4_pct, s5_pct, s6_pct]
    total_pct = round(sum(w * p for w, p in zip(weights, pcts)) / sum(weights), 1)
    rem_min = round(sum(w * (1.0 - p / 100.0) for w, p in zip(weights, pcts)), 1)

    # Recent log tail
    recent_src = p15_log if p15_log.strip() else t22522
    tail_lines = [l for l in recent_src.splitlines() if l.strip()][-8:]

    stages = [
        {"name": "1. 資料集與 4 老師快取", "pct": s1_pct, "detail": f"17,971 幀 + CLIP/SemSeg/YOLO/Depth ({s1_done}/5 檔案)", "status": "done" if s1_pct >= 100 else "active"},
        {"name": "2. 2ms ANE 架構驗證", "pct": s2_pct, "detail": "Encoder 0.441ms / 3頭 0.516ms (1,938 FPS)", "status": "done" if s2_pct >= 100 else "active"},
        {"name": "3. Exp B（Unified 24 輪）", "pct": s3_pct, "detail": s3_detail, "status": "done" if s3_pct >= 100 else ("active" if s3_pct > 0 else "pending")},
        {"name": "4. Exp A（Baseline AE + Probes）", "pct": s4_pct, "detail": s4_detail, "status": "done" if s4_pct >= 100 else ("active" if s3_pct >= 100 else "pending")},
        {"name": "5. Phase 1.5 Exp C（+Depth 微調）", "pct": s5_pct, "detail": s5_detail, "status": "done" if s5_pct >= 100 else ("active" if s4_pct >= 100 else "pending")},
        {"name": "6. Test 消融 ＋ 4 頭 ANE ＋ 影片與報告", "pct": s6_pct, "detail": s6_detail, "status": "done" if s6_pct >= 100 else ("active" if s5_pct >= 100 else "pending")},
    ]

    return {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_pct": total_pct,
        "rem_min": rem_min,
        "stages": stages,
        "tail": tail_lines,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PS5AIStudio World Model Phase 1 & 1.5 即時進度</title>
<style>
  :root { --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff; --green: #3fb950; --amber: #d29922; }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 24px; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang TC", sans-serif; }
  .wrap { max-width: 860px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 22px; font-weight: 700; }
  .live-pill { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--green); background: rgba(63,185,80,0.12); padding: 4px 10px; border-radius: 999px; border: 1px solid rgba(63,185,80,0.35); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); animation: pulse 1.6s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.35; transform: scale(0.8); } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 16px; }
  .big-row { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; }
  .big-pct { font-size: 36px; font-weight: 800; color: var(--accent); letter-spacing: -0.5px; }
  .eta { font-size: 14px; color: var(--muted); }
  .bar-bg { width: 100%; height: 16px; background: #21262d; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #1f6feb, #58a6ff, #3fb950); background-size: 200% 100%; animation: shimmer 2.5s linear infinite; transition: width 0.6s ease; }
  @keyframes shimmer { 0% { background-position: 100% 0; } 100% { background-position: -100% 0; } }
  .stage { padding: 12px 0; border-bottom: 1px solid #21262d; }
  .stage:last-child { border-bottom: none; }
  .stage-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; gap: 12px; }
  .stage-name { font-weight: 600; font-size: 15px; }
  .stage-pct { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; color: var(--accent); min-width: 52px; text-align: right; }
  .stage-detail { font-size: 13px; color: var(--muted); margin-bottom: 6px; }
  .mini-bg { width: 100%; height: 8px; background: #21262d; border-radius: 999px; overflow: hidden; }
  .mini-fill { height: 100%; border-radius: 999px; transition: width 0.6s ease; }
  .done .mini-fill { background: var(--green); }
  .active .mini-fill { background: linear-gradient(90deg, #1f6feb, #58a6ff); animation: shimmer 2s linear infinite; background-size: 200% 100%; }
  .pending .mini-fill { background: #30363d; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 999px; margin-left: 8px; font-weight: 600; }
  .badge-done { background: rgba(63,185,80,0.16); color: var(--green); }
  .badge-active { background: rgba(88,166,255,0.18); color: var(--accent); }
  .badge-pending { background: rgba(139,148,158,0.14); color: var(--muted); }
  pre { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.5; color: #c9d1d9; overflow-x: auto; white-space: pre-wrap; word-break: break-all; }
  .ts { font-size: 12px; color: var(--muted); margin-top: 8px; text-align: right; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>World Model Phase 1 & 1.5 訓練即時監控</h1>
    <div class="live-pill"><span class="dot"></span>每 2 秒自動更新</div>
  </div>
  <div class="card">
    <div class="big-row">
      <div class="big-pct" id="totalPct">--%</div>
      <div class="eta" id="etaText">計算中...</div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="totalBar" style="width:0%"></div></div>
    <div class="ts" id="updatedAt">更新時間：--</div>
  </div>
  <div class="card" id="stagesCard"></div>
  <div class="card">
    <div style="font-size:13px;font-weight:600;margin-bottom:8px;color:#8b949e;">最新訓練日誌（即時串流）</div>
    <pre id="logTail">讀取中...</pre>
  </div>
</div>
<script>
const badgeMap = { done: ['已完成', 'badge-done'], active: ['執行中', 'badge-active'], pending: ['排隊中', 'badge-pending'] };
async function refresh() {
  try {
    const r = await fetch('/api/status?_=' + Date.now());
    const d = await r.json();
    document.getElementById('totalPct').textContent = d.total_pct.toFixed(1) + '%';
    document.getElementById('totalBar').style.width = d.total_pct + '%';
    document.getElementById('etaText').textContent = d.rem_min <= 0.5 ? '已全數交付完成！' : ('預估剩餘約 ' + Math.ceil(d.rem_min) + ' 分鐘');
    document.getElementById('updatedAt').textContent = '最後更新：' + d.updated_at;
    const sc = document.getElementById('stagesCard');
    sc.innerHTML = d.stages.map(s => {
      const [bt, bc] = badgeMap[s.status] || ['等待', 'badge-pending'];
      return `<div class="stage ${s.status}">
        <div class="stage-top">
          <div class="stage-name">${s.name}<span class="badge ${bc}">${bt}</span></div>
          <div class="stage-pct">${s.pct.toFixed(0)}%</div>
        </div>
        <div class="stage-detail">${s.detail}</div>
        <div class="mini-bg"><div class="mini-fill" style="width:${s.pct}%"></div></div>
      </div>`;
    }).join('');
    document.getElementById('logTail').textContent = d.tail.join('\\n') || '等待日誌輸出...';
  } catch (e) {
    document.getElementById('etaText').textContent = '連線重試中...';
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            payload = json.dumps(collect_status(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("0.0.0.0", PORT), Handler) as httpd:
        print(f"[live_progress_server] Serving on http://0.0.0.0:{PORT}", flush=True)
        httpd.serve_forever()
