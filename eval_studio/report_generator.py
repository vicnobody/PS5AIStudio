"""
Interactive Visual HTML Causal Debug Dashboard + Markdown Engineering Diagnosis Generator.

Produces:
1. `logs/causal_eval_report.html` — Dark-mode visual debugger with:
   - Before vs After Optimization KPI cards & SVG convergence curve
   - Per-video scorecards (recorded PS5 datasets + YouTube reference videos)
   - Root-cause failure bucket histogram
   - 4-frame causal strips [t-1 | t | t+1 | t+H] comparing strictly causal predictions vs actual outcomes
2. `logs/causal_eval_report.md` — Concise engineering report with prioritized next fixes.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import html
from pathlib import Path

from .causal_predictor import ABSTRACT_EVENTS_ZH
from .hindsight_oracle import StepAuditResult
from .optimizer import OptimizationResult
from .video_features import VideoEpisodeData


def _render_svg_curve(history: list[dict]) -> str:
    if len(history) < 2:
        return ""
    w, h = 680, 140
    pad_l, pad_r, pad_t, pad_b = 42, 16, 16, 26
    vals = [float(p["composite"]) for p in history]
    lo = max(0.0, min(vals) - 2.0)
    hi = min(100.0, max(vals) + 2.0)
    span = max(1.0, hi - lo)
    pts = []
    for idx, v in enumerate(vals):
        x = pad_l + (idx / max(1, len(vals) - 1)) * (w - pad_l - pad_r)
        y = h - pad_b - ((v - lo) / span) * (h - pad_t - pad_b)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    return f"""
    <svg viewBox="0 0 {w} {h}" style="width:100%;max-width:{w}px;height:{h}px;background:#0b1120;border-radius:10px;border:1px solid #1e293b">
      <line x1="{pad_l}" y1="{pad_t}" x2="{w-pad_r}" y2="{pad_t}" stroke="#1e293b" stroke-dasharray="3,3"/>
      <line x1="{pad_l}" y1="{h-pad_b}" x2="{w-pad_r}" y2="{h-pad_b}" stroke="#334155"/>
      <text x="6" y="{pad_t+4}" fill="#94a3b8" font-size="10">{hi:.1f}</text>
      <text x="6" y="{h-pad_b+4}" fill="#94a3b8" font-size="10">{lo:.1f}</text>
      <polyline fill="none" stroke="#22d3ee" stroke-width="2.5" points="{poly}"/>
      <text x="{pad_l}" y="{h-6}" fill="#94a3b8" font-size="10">Round 0 (Baseline: {vals[0]:.2f})</text>
      <text x="{w-190}" y="{h-6}" fill="#4ade80" font-size="10" font-weight="bold">Round {len(vals)-1} (Best: {vals[-1]:.2f})</text>
    </svg>
    """


def _build_frame_lookup(episodes: list[VideoEpisodeData]) -> dict[tuple[str, int], str]:
    out: dict[tuple[str, int], str] = {}
    for ep in episodes:
        for f in ep.frames:
            out[(ep.video_id, f.step_idx)] = f.thumb_b64
    return out


def generate_reports(
    episodes: list[VideoEpisodeData],
    opt: OptimizationResult,
    html_out: Path,
    md_out: Path,
    horizon_steps: int = 3,
) -> None:
    html_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)

    base = opt.baseline
    best = opt.best
    delta = best.overall_composite - base.overall_composite
    thumbs = _build_frame_lookup(episodes)

    # Aggregate failure buckets across all episodes (post-optimization)
    total_buckets: Counter[str] = Counter()
    all_steps: list[StepAuditResult] = []
    for ep_res in best.episodes:
        for k, v in ep_res.failure_bucket_counts.items():
            total_buckets[k] += v
        all_steps.extend(ep_res.steps)

    # Pick top 18 most informative cases (12 worst failures + 6 high-score successes) for 4-frame strip inspection
    failures = sorted([s for s in all_steps if s.failure_buckets], key=lambda s: s.composite_score)[:14]
    successes = sorted([s for s in all_steps if not s.failure_buckets], key=lambda s: -s.composite_score)[:6]
    featured = failures + successes

    # --- 1. Markdown Engineering Diagnosis ---
    md: list[str] = [
        f"# 🔬 PS5 AI Studio — 離線因果預測與持續優化報告\n",
        f"- 產生時間：`{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- 評測影片數：`{len(episodes)}`（總評測步數：`{len(all_steps)}` 步，預測視界：`t+1` & `t+{horizon_steps}`）",
        f"- 自動優化結果：**`{base.overall_composite:.2f}` → `{best.overall_composite:.2f}`（`{delta:+.2f}` 分）** | 是否升級寫入 `s0_swift_model.json`：**`{'✅ 已升級' if opt.promoted else '⏸️ 維持原版'}`**\n",
        "## 1. 核心指標對照（優化前 vs 優化後）\n",
        "| 指標 | Baseline | Optimized | 變化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 綜合因果評分 (Composite) | {base.overall_composite:.2f} | **{best.overall_composite:.2f}** | {best.overall_composite - base.overall_composite:+.2f} |",
        f"| 模式分類準確率 (Mode Acc) | {base.avg_mode_acc:.1f}% | **{best.avg_mode_acc:.1f}%** | {best.avg_mode_acc - base.avg_mode_acc:+.1f}% |",
        f"| 動作擬合度 (Action Fidelity) | {base.avg_action_score:.1f}% | **{best.avg_action_score:.1f}%** | {best.avg_action_score - base.avg_action_score:+.1f}% |",
        f"| 短期物理轉移 (`t→t+1`) | {base.avg_t1_acc:.1f}% | **{best.avg_t1_acc:.1f}%** | {best.avg_t1_acc - base.avg_t1_acc:+.1f}% |",
        f"| 抽象因果事件 (`t→t+{horizon_steps}`) | {base.avg_causal_event_acc:.1f}% | **{best.avg_causal_event_acc:.1f}%** | {best.avg_causal_event_acc - base.avg_causal_event_acc:+.1f}% |",
        f"| 開車誤煞率 (False Brake) | {base.avg_false_brake_rate:.1f}% | **{best.avg_false_brake_rate:.1f}%** | {best.avg_false_brake_rate - base.avg_false_brake_rate:+.1f}% |",
        f"| 步行誤判開車率 (False Driving) | {base.avg_false_driving_rate:.1f}% | **{best.avg_false_driving_rate:.1f}%** | {best.avg_false_driving_rate - base.avg_false_driving_rate:+.1f}% |\n",
        "## 2. 各影片成績單\n",
        "| 影片 / 訓練集 | 類型 | 含人類手把 | 步數 | 綜合分 | 模式準確 | 動作擬合 | `t+1` 轉移 | `t+H` 因果 | 誤煞率 |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in best.episodes:
        md.append(
            f"| `{e.video_id}` | {e.category_hint} | {'✅' if e.has_human_actions else '—'} | {e.evaluated_steps} | "
            f"**{e.avg_composite_score:.1f}** | {e.avg_mode_acc:.1f}% | {e.avg_action_score:.1f}% | "
            f"{e.avg_t1_acc:.1f}% | {e.avg_causal_event_acc:.1f}% | {e.false_brake_rate:.1f}% |"
        )
    md.append("")

    if total_buckets:
        md.append("## 3. 剩餘最高頻失敗根因（Failure Buckets）\n")
        for tag, cnt in total_buckets.most_common(8):
            md.append(f"- `{tag}`：**{cnt} 次**")
        md.append("")

    if opt.changed_params:
        md.append("## 4. 本次自動調優變更參數\n")
        for k, (v0, v1) in list(opt.changed_params.items())[:16]:
            md.append(f"- `{k}`：`{v0}` → **`{v1}`**")
        md.append("")

    md_out.write_text("\n".join(md), encoding="utf-8")

    # --- 2. Interactive Dark-Mode HTML Visual Debug Dashboard ---
    ep_rows_html = []
    for e in best.episodes:
        ep_rows_html.append(
            f"<tr><td><code>{html.escape(e.video_id)}</code></td>"
            f"<td>{html.escape(e.category_hint)}</td>"
            f"<td>{'✅' if e.has_human_actions else '🌐 影片'}</td>"
            f"<td>{e.evaluated_steps}</td>"
            f"<td style='color:#22d3ee;font-weight:700'>{e.avg_composite_score:.1f}</td>"
            f"<td>{e.avg_mode_acc:.1f}%</td>"
            f"<td>{e.avg_action_score:.1f}%</td>"
            f"<td>{e.avg_t1_acc:.1f}%</td>"
            f"<td>{e.avg_causal_event_acc:.1f}%</td>"
            f"<td style='color:{'#f87171' if e.false_brake_rate > 15 else '#4ade80'}'>{e.false_brake_rate:.1f}%</td></tr>"
        )

    bucket_bars = []
    max_b = max(total_buckets.values(), default=1)
    for tag, cnt in total_buckets.most_common(10):
        pct = int(cnt / max_b * 100)
        bucket_bars.append(
            f"<div class='bar-row'><span class='bar-lbl'>{html.escape(tag)}</span>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{pct}%'></div></div>"
            f"<span class='bar-cnt'>{cnt}</span></div>"
        )

    case_cards = []
    for s in featured:
        p = s.prediction
        is_fail = len(s.failure_buckets) > 0
        t_prev = thumbs.get((s.video_id, max(0, s.step_idx - 1)), "")
        t_curr = thumbs.get((s.video_id, s.step_idx), "")
        t_next = thumbs.get((s.video_id, s.step_idx + 1), "")
        t_fut = thumbs.get((s.video_id, s.step_idx + horizon_steps), t_next)

        def img_tag(b64: str, label: str, accent: str) -> str:
            if not b64:
                return f"<div class='thumb empty'>{label}</div>"
            return (
                f"<div class='thumb-wrap'><span class='thumb-lbl' style='background:{accent}'>{label}</span>"
                f"<img src='data:image/jpeg;base64,{b64}'/></div>"
            )

        pred_ev_zh = ABSTRACT_EVENTS_ZH.get(p.pred_abstract_event, p.pred_abstract_event)
        act_ev_zh = ABSTRACT_EVENTS_ZH.get(s.actual_abstract_event_tH, s.actual_abstract_event_tH)
        tags_html = "".join(f"<span class='tag fail'>{html.escape(t)}</span>" for t in s.failure_buckets) or "<span class='tag ok'>✅ 推論吻合</span>"

        case_cards.append(f"""
        <div class="case-card {'is-fail' if is_fail else 'is-ok'}" data-status="{'fail' if is_fail else 'ok'}" data-video="{html.escape(s.video_id)}">
          <div class="case-head">
            <span><b>{html.escape(s.video_id)}</b> • t = {s.timestamp_sec:.1f}s (step #{s.step_idx})</span>
            <span>綜合分: <b style="color:{'#4ade80' if s.composite_score >= 75 else ('#facc15' if s.composite_score >= 50 else '#f87171')}">{s.composite_score:.1f}</b></span>
          </div>
          <div class="strip">
            {img_tag(t_prev, 't-1 歷史', '#475569')}
            {img_tag(t_curr, 't 決策當下', '#0891b2')}
            {img_tag(t_next, 't+1 實際', '#7c3aed')}
            {img_tag(t_fut, f't+{horizon_steps} 結果', '#059669')}
          </div>
          <div class="causal-grid">
            <div class="box pred">
              <div class="box-t">🔮 嚴格因果預測（僅看 ≤ t）</div>
              <div><b>模式/主角：</b>{html.escape(p.pred_mode)} ({html.escape(p.protagonist_visible)}) • <b>動作：</b>steer={p.pred_steer:+.2f} R2={p.pred_throttle:.2f} L2={p.pred_brake:.2f}</div>
              <div><b>t→t+1 預測：</b>轉向={p.pred_turn_t1} • 動態={p.pred_motion_t1}</div>
              <div><b>t→t+{horizon_steps} 抽象事件：</b>{html.escape(pred_ev_zh)}</div>
              <div class="sub"><b>前因：</b>{html.escape(p.cause_zh)}</div>
              <div class="sub"><b>預期後果：</b>{html.escape(p.effect_zh)}</div>
            </div>
            <div class="box actual">
              <div class="box-t">✅ 回顧實況驗證（實際 t+1..t+{horizon_steps}）</div>
              <div><b>實際模式：</b>{html.escape(s.actual_mode)} (mode={s.mode_score:.1f}, action={s.action_score:.2f})</div>
              <div><b>t→t+1 實況：</b>轉向={s.actual_turn_t1} • 動態={s.actual_motion_t1} (t1={s.t1_transition_score:.2f})</div>
              <div><b>t→t+{horizon_steps} 實際事件：</b>{html.escape(act_ev_zh)} (causal={s.causal_event_score:.2f})</div>
              <div class="sub"><b>實況摘要：</b>{html.escape(s.actual_outcome_zh)}</div>
              <div class="tags">{tags_html}</div>
            </div>
          </div>
        </div>
        """)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"/>
<title>PS5 AI Studio — 離線因果預測 & 持續優化 Debug 面板</title>
<style>
  body {{ background:#060b16; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text',sans-serif; margin:0; padding:20px; }}
  h1,h2 {{ margin:0 0 12px 0; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px; margin:14px 0 18px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:12px; }}
  .kpi .lbl {{ font-size:11px; color:#94a3b8; }}
  .kpi .val {{ font-size:22px; font-weight:800; color:#22d3ee; margin-top:4px; }}
  .kpi .diff {{ font-size:11px; color:#4ade80; margin-top:2px; }}
  .panel {{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:16px; margin-bottom:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; font-weight:700; }}
  .bar-row {{ display:flex; align-items:center; gap:10px; margin:6px 0; font-size:12px; }}
  .bar-lbl {{ width:280px; color:#cbd5e1; font-family:ui-monospace,monospace; font-size:11px; }}
  .bar-track {{ flex:1; height:10px; background:#1e293b; border-radius:99px; overflow:hidden; }}
  .bar-fill {{ height:100%; background:linear-gradient(90deg,#f97316,#ef4444); }}
  .bar-cnt {{ width:36px; text-align:right; color:#fb923c; font-weight:700; }}
  .filters {{ display:flex; gap:8px; margin-bottom:12px; flex-wrap:wrap; }}
  .filters button {{ background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:7px; padding:6px 12px; cursor:pointer; font-size:12px; font-weight:600; }}
  .filters button.active {{ background:#0891b2; border-color:#22d3ee; }}
  .case-card {{ background:#0b1222; border:1px solid #1e293b; border-radius:10px; padding:12px; margin-bottom:12px; }}
  .case-card.is-fail {{ border-left:4px solid #f87171; }}
  .case-card.is-ok {{ border-left:4px solid #4ade80; }}
  .case-head {{ display:flex; justify-content:space-between; font-size:12.5px; margin-bottom:8px; }}
  .strip {{ display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-bottom:10px; }}
  .thumb-wrap {{ position:relative; border-radius:6px; overflow:hidden; border:1px solid #334155; }}
  .thumb-wrap img {{ width:100%; display:block; aspect-ratio:16/9; object-fit:cover; }}
  .thumb-lbl {{ position:absolute; top:4px; left:4px; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; color:#fff; }}
  .causal-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; font-size:12px; }}
  .box {{ background:#111c33; border-radius:8px; padding:10px; border:1px solid #1e293b; line-height:1.5; }}
  .box-t {{ font-weight:800; margin-bottom:4px; color:#38bdf8; }}
  .box.actual .box-t {{ color:#4ade80; }}
  .sub {{ color:#cbd5e1; font-size:11.5px; }}
  .tags {{ margin-top:6px; display:flex; gap:5px; flex-wrap:wrap; }}
  .tag {{ font-size:10.5px; padding:2px 7px; border-radius:99px; font-family:ui-monospace,monospace; }}
  .tag.fail {{ background:rgba(248,113,113,0.18); color:#fca5a5; border:1px solid rgba(248,113,113,0.4); }}
  .tag.ok {{ background:rgba(74,222,128,0.18); color:#86efac; border:1px solid rgba(74,222,128,0.4); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>🔬 PS5 AI Studio — 離線因果預測 (t-k..t → t+1 / t+{horizon_steps}) & 持續優化 Debug 面板</h1>
  <div style="color:#94a3b8;font-size:12px">產生時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} • 影片數：{len(episodes)} • 總樣本步數：{len(all_steps)} • 參數狀態：{'✅ 已自動升級 s0_swift_model.json' if opt.promoted else '⏸️ 維持基準'}</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">綜合因果評分</div><div class="val">{best.overall_composite:.2f}</div><div class="diff">Baseline {base.overall_composite:.2f} ({delta:+.2f})</div></div>
    <div class="kpi"><div class="lbl">模式分類準確率</div><div class="val">{best.avg_mode_acc:.1f}%</div><div class="diff">{best.avg_mode_acc - base.avg_mode_acc:+.1f}%</div></div>
    <div class="kpi"><div class="lbl">動作擬合度</div><div class="val">{best.avg_action_score:.1f}%</div><div class="diff">{best.avg_action_score - base.avg_action_score:+.1f}%</div></div>
    <div class="kpi"><div class="lbl">短期轉移 (t→t+1)</div><div class="val">{best.avg_t1_acc:.1f}%</div><div class="diff">{best.avg_t1_acc - base.avg_t1_acc:+.1f}%</div></div>
    <div class="kpi"><div class="lbl">抽象因果 (t→t+{horizon_steps})</div><div class="val">{best.avg_causal_event_acc:.1f}%</div><div class="diff">{best.avg_causal_event_acc - base.avg_causal_event_acc:+.1f}%</div></div>
    <div class="kpi"><div class="lbl">開車誤煞率</div><div class="val" style="color:{'#4ade80' if best.avg_false_brake_rate < 12 else '#f87171'}">{best.avg_false_brake_rate:.1f}%</div><div class="diff">{best.avg_false_brake_rate - base.avg_false_brake_rate:+.1f}%</div></div>
  </div>

  <div class="panel">
    <h2>📈 持續優化收斂曲線（{len(opt.history)-1} 輪迭代）</h2>
    {_render_svg_curve(opt.history)}
  </div>

  <div class="panel">
    <h2>🎬 各錄影與網路影片成績單</h2>
    <table>
      <thead><tr><th>影片 / 訓練集</th><th>類型</th><th>標註</th><th>步數</th><th>綜合分</th><th>模式</th><th>動作</th><th>t+1轉移</th><th>t+H因果</th><th>誤煞率</th></tr></thead>
      <tbody>{''.join(ep_rows_html)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>🧩 失敗根因分佈（Failure Buckets）</h2>
    {''.join(bucket_bars) if bucket_bars else '<div style="color:#4ade80">🎉 無高頻失敗桶！</div>'}
  </div>

  <div class="panel">
    <h2>🎞️ 四幀時序因果審計（t-1 歷史 | t 預測 | t+1 實況 | t+{horizon_steps} 結果）</h2>
    <div class="filters">
      <button class="active" onclick="filterCases('all', this)">全部 ({len(featured)})</button>
      <button onclick="filterCases('fail', this)">僅看失敗案例 ({len(failures)})</button>
      <button onclick="filterCases('ok', this)">僅看成功推論 ({len(successes)})</button>
    </div>
    <div id="cases">{''.join(case_cards)}</div>
  </div>
</div>
<script>
function filterCases(mode, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.case-card').forEach(c => {{
    if (mode === 'all') c.style.display = 'block';
    else c.style.display = (c.dataset.status === mode) ? 'block' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    html_out.write_text(html_doc, encoding="utf-8")
