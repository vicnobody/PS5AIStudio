#!/usr/bin/env python3
"""產生離線單檔 HTML 報告與 markdown 摘要。
讀 verification/results/metrics.json、dangerous_errors.json → results/report/index.html、results/summary.md
圖片以相對路徑指向 verification/frames/...（HTML 與 frames 的相對位置自動計算）。
"""
import argparse
import html
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlib import *  # noqa
import json

STATUS = {"pass": ("✅ 通過", "ok"), "fail": ("❌ 未通過", "bad"), "insufficient": ("⚠️ 資料不足", "warn"), "info": ("ℹ️ 僅報告", "info")}
COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]
E = html.escape


def fnum(x, p=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{p}f}"
    return str(x)


METRIC_ZH = {
    "accuracy": "準確率",
    "precision": "精確率",
    "recall": "召回率",
    "f1": "F1 分數",
    "auc": "ROC AUC",
    "spearman": "Spearman ρ",
    "fpr": "誤報率",
    "violations": "違規數",
    "count": "誤判數",
    "roaming_vs_driving_accuracy": "探索/巡航準確率",
    "fast_driving_cv_precision": "駕駛路由精確率",
    "blocked_miss_rate": "被擋漏報率",
    "event_accuracy": "事件按鍵準確率",
    "no_prompt_fp_rate": "無提示誤建議率",
    "rules_triggered_total": "規則觸發次數",
    "degraded_targets": "退步項數",
    "single_call_p50_ms": "單次呼叫 p50(ms)",
    "single_call_p95_ms": "單次呼叫 p95(ms)",
    "full_frame_p50_ms": "整幀 p50(ms)",
    "effective_hz_single_call": "有效頻率(Hz)",
}


def metric_summary(n):
    m = n.get("metrics", {})
    order = ("accuracy", "roaming_vs_driving_accuracy", "fast_driving_cv_precision", "precision", "recall", "f1",
             "auc", "spearman", "fpr", "blocked_miss_rate", "event_accuracy", "no_prompt_fp_rate", "violations", "count",
             "rules_triggered_total", "degraded_targets", "single_call_p50_ms", "single_call_p95_ms", "effective_hz_single_call")
    keys = [k for k in order if k in m and m[k] is not None]
    return "；".join(f"{METRIC_ZH.get(k, k)}={fnum(m[k])}" for k in keys[:4]) or "—"


def thr_summary(n):
    cs = n.get("checks", [])
    if not cs:
        return "—"
    return "<br>".join(f"{'✅' if c['ok'] else ('❌' if c['ok'] is False else '❔')} {E(c['name'])} {c['op']} {fnum(c['thr'],2)}（{fnum(c['value'])}）" for c in cs)


def color_for(v, cmap):
    if v not in cmap:
        cmap[v] = COLORS[len(cmap) % len(COLORS)]
    return cmap[v]


def svg_band(series, t_end, y, h, cmap, W=900):
    """series=[[t,state],...]（階梯）。"""
    out = []
    for i, (t, v) in enumerate(series):
        t2 = series[i + 1][0] if i + 1 < len(series) else t_end
        x, w = t / t_end * W, max(1.0, (t2 - t) / t_end * W)
        out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{h}" fill="{color_for(v, cmap)}"><title>{E(str(v))} {t:.2f}s–{t2:.2f}s</title></rect>')
    return "".join(out)


def timeline_svg(tl, title):
    t_end = max(tl.get("t_end", 1), 1e-6)
    cmap = {}
    W = 900
    rows = [("gold 情境", tl.get("gold_situation") or [], "gold"), ("系統 fsm", tl.get("sys_situation") or [], "sys"),
            ("gold 在車內", tl.get("gold_in_vehicle") or [], "gold"), ("gate", tl.get("gate") or [], "sys")]
    svg = [f'<svg viewBox="0 0 {W+90} {len(rows)*26+30}" width="100%" style="max-width:1100px"><text x="0" y="12" font-size="12">{E(title)}</text>']
    for i, (lab, s, kind) in enumerate(rows):
        y = 20 + i * 26
        svg.append(f'<text x="0" y="{y+14}" font-size="11">{lab}</text><g transform="translate(90,0)">')
        if kind == "gold" and s:
            # gold 為稀疏取樣：每點向後延伸到下一點（最多到下一點）
            svg.append(svg_band_sparse(s, t_end, y, 18, cmap, W))
        else:
            svg.append(svg_band(s, t_end, y, 18, cmap, W))
        svg.append("</g>")
    svg.append("</svg>")
    leg = " ".join(f'<span class="chip" style="background:{c}">{E(str(k))}</span>' for k, c in cmap.items())
    return "".join(svg) + f'<div>{leg}</div>'


def svg_band_sparse(series, t_end, y, h, cmap, W):
    out = []
    for i, (t, v) in enumerate(series):
        t2 = series[i + 1][0] if i + 1 < len(series) else t + 0.5
        t2 = min(t2, t + 2.0)
        x, w = t / t_end * W, max(1.5, (t2 - t) / t_end * W)
        out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{h}" fill="{color_for(v, cmap)}"><title>{E(str(v))} @ {t:.2f}s</title></rect>')
    return "".join(out)


def confusion_html(c):
    if not c:
        return ""
    labs, mat = c["labels"], c["matrix"]
    mx = max([max(r) for r in mat] + [1])
    t = ['<table class="cm"><tr><th>標準答案 ↓ ／ 系統輸出 →</th>' + "".join(f"<th>{E(l)}</th>" for l in labs) + "</tr>"]
    for i, l in enumerate(labs):
        t.append(f"<tr><th>{E(l)}</th>")
        for j, v in enumerate(mat[i]):
            a = v / mx
            col = f"rgba({'60,160,60' if i==j else '220,70,70'},{0.08+0.7*a if v else 0})"
            t.append(f'<td style="background:{col}">{v}</td>')
        t.append("</tr>")
    t.append("</table>")
    return "".join(t)


def prf_html(pc):
    if not pc:
        return ""
    t = ['<table><tr><th>類別</th><th>樣本數</th><th>精確率</th><th>召回率</th><th>F1 分數</th><th>備註</th></tr>']
    for k, v in pc.items():
        if v["support"] == 0 and v["predicted"] == 0:
            continue
        low = "⚠️ 資料不足" if v["support"] < 10 else ""
        t.append(f"<tr><td>{E(k)}</td><td>{v['support']}</td><td>{fnum(v['precision'])}</td><td>{fnum(v['recall'])}</td><td>{fnum(v['f1'])}</td><td>{low}</td></tr>")
    t.append("</table>")
    return "".join(t)


def gallery(errs, img_prefix, limit):
    if not errs:
        return '<p class="ok">無錯誤幀 🎉</p>'
    cards = []
    for e in errs[:limit]:
        img = (img_prefix + e["img"]) if e.get("img") else ""
        cards.append(f'<div class="card"><a href="{E(img)}" class="zoom" data-src="{E(img)}"><img loading="lazy" src="{E(img)}" alt=""></a>'
                     f'<div class="meta"><b>{E(str(e["frame_id"]))}</b><br>標準答案：<b>{E(str(e.get("gold")))}</b>　系統：<b class="bad">{E(str(e.get("sys")))}</b><br>'
                     f'<span class="d">{E(str(e.get("detail",""))[:300])}</span><br><span class="d">時間差={fnum(e.get("dt"),2)}秒</span></div></div>')
    more = f'<p>（僅顯示前 {limit} 筆，共 {len(errs)}；完整清單見 metrics.json）</p>' if len(errs) > limit else ""
    return f'<div class="gal">{"".join(cards)}</div>{more}'


def node_section(n, img_prefix, limit):
    st, cls = STATUS[n["status"]]
    h = [f'<section id="n-{E(n["id"])}"><h3>{E(n["id"])}　{E(n["name"])}　<span class="tag {cls}">{st}</span></h3>',
         f'<p>樣本數 = {n["n"]}　{E(metric_summary(n))}　危險錯誤：{n.get("dangerous", 0)}</p>']
    if n.get("insufficient"):
        h.append('<p class="warn">資料不足：' + E("；".join(n["insufficient"])) + "</p>")
    if n.get("checks"):
        h.append("<table><tr><th>門檻</th><th>值</th><th>結果</th></tr>" + "".join(
            f"<tr><td>{E(c['name'])} {c['op']} {fnum(c['thr'],2)}</td><td>{fnum(c['value'])}</td><td>{'✅' if c['ok'] else ('❌' if c['ok'] is False else '❔')}</td></tr>" for c in n["checks"]) + "</table>")
    for note in n.get("notes", []):
        h.append(f'<p class="note">{E(note)}</p>')
    if n.get("mapping"):
        h.append("<details><summary>對照表</summary><pre>" + E(json.dumps(n["mapping"], ensure_ascii=False, indent=1)) + "</pre></details>")
    if n.get("confusion"):
        h.append("<h4>混淆矩陣</h4>" + confusion_html(n["confusion"]))
    if n.get("per_class"):
        h.append("<h4>各類別精確率／召回率</h4>" + prf_html(n["per_class"]))
    if n.get("j10_diffs"):
        h.append("<h4>後處理前後準確率差異（J10）</h4><table><tr><th>評測項目</th><th>原始輸出（後處理前）</th><th>後處理後</th><th>變化量（Δ）</th></tr>" + "".join(
            f"<tr><td>{E(d['target'])}</td><td>{fnum(d['raw'])}</td><td>{fnum(d['post'])}</td><td>{('+' if (d['delta'] or 0) > 0 else '')}{fnum(d['delta'])}</td></tr>"
            for d in n["j10_diffs"]) + "</table>")
        if n.get("j10_rule_counts"):
            h.append("<h4>各規則觸發次數</h4><table><tr><th>後處理規則</th><th>觸發次數</th></tr>" + "".join(
                f"<tr><td>{E(k)}</td><td>{v}</td></tr>" for k, v in sorted(n["j10_rule_counts"].items(), key=lambda kv: -kv[1])) + "</table>")
    if n.get("subset_first_person"):
        s = n["subset_first_person"]
        h.append(f"<p>第一人稱子集：樣本數={s['n']}，準確率={fnum(s['accuracy'])}，錯誤 {len(s['errors'])} 幀</p>")
    if n.get("jitter_segments"):
        h.append("<h4>警星抖動段</h4><pre>" + E(json.dumps(n["jitter_segments"], ensure_ascii=False, indent=1)[:3000]) + "</pre>")
    if n.get("d2_segments"):
        h.append("<h4>D2 段落</h4><table><tr><th>影片片段</th><th>起始秒</th><th>結束秒</th><th>持續秒數</th><th>影格編號</th></tr>" + "".join(
            f"<tr><td>{E(s['clip'])}</td><td>{s['t_start']:.2f}</td><td>{s['t_end']:.2f}</td><td>{s['duration']}</td><td>{E(', '.join(s['frame_ids']))}</td></tr>" for s in n["d2_segments"]) + "</table>")
    if n.get("transitions"):
        h.append("<h4>轉換統計（依影片片段）</h4><table><tr><th>影片片段</th><th>轉換次數</th><th>1 秒內連續切換</th><th>1 秒內來回切換</th><th>標準答案改變→系統跟上延遲（上界／下界 秒）</th></tr>")
        for ck, t in n["transitions"].items():
            lat = "；".join(f"{l['from']}→{l['to']}: " + (f"{l['latency_max']:.2f}/{l['latency_min']:.2f}" if l["latency_max"] is not None else "未跟上") for l in t["gold_change_latency"]) or "—"
            h.append(f"<tr><td>{E(ck)}</td><td>{t['transitions']}</td><td>{t['fast_pairs_within_1s']}</td><td>{t['roundtrips_within_1s']}</td><td>{E(lat)}</td></tr>")
        h.append("</table>")
    if n.get("per_clip"):
        h.append("<pre>" + E(json.dumps(n["per_clip"], ensure_ascii=False, indent=1)[:2000]) + "</pre>")
    h.append(f"<h4>錯誤幀圖庫（{len(n.get('errors', []))}）</h4>" + gallery(n.get("errors", []), img_prefix, limit))
    h.append("</section>")
    return "".join(h)


CSS = """body{font-family:-apple-system,'PingFang TC',sans-serif;margin:20px;color:#222}table{border-collapse:collapse;margin:6px 0;font-size:13px}
td,th{border:1px solid #ccc;padding:3px 8px;text-align:left}th{background:#f2f2f2}.ok{color:#2a7}.bad{color:#c33}.warn{color:#b70}.tag{font-size:13px;padding:2px 8px;border-radius:10px;color:#fff}
.tag.ok{background:#2a7}.tag.bad{background:#c33}.tag.warn{background:#d90}.tag.info{background:#678}.gal{display:flex;flex-wrap:wrap;gap:10px}.card{width:240px;border:1px solid #ddd;border-radius:6px;padding:4px;font-size:12px}
.card img{width:100%;border-radius:4px}.d{color:#666}.note{color:#555;font-size:13px}section{margin:30px 0;padding-top:10px;border-top:2px solid #ddd}
.chip{color:#fff;padding:1px 6px;margin:2px;border-radius:8px;font-size:11px;display:inline-block}.cm td{text-align:center;min-width:42px}
#lb{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:9;align-items:center;justify-content:center}#lb img{max-width:95vw;max-height:95vh}
a{color:#06c}pre{background:#f7f7f7;padding:6px;overflow:auto;font-size:12px}"""
JS = """document.addEventListener('click',function(e){var a=e.target.closest('a.zoom');if(a){e.preventDefault();var lb=document.getElementById('lb');lb.querySelector('img').src=a.dataset.src;lb.style.display='flex';}
else if(e.target.closest('#lb')){document.getElementById('lb').style.display='none';}});"""


def _primary_metric(n):
    m = n.get("metrics", {})
    for k in ("accuracy", "roaming_vs_driving_accuracy", "f1", "recall", "auc", "spearman", "violations", "count", "no_prompt_fp_rate", "degraded_targets", "single_call_p50_ms"):
        if k in m and m[k] is not None:
            return k, m[k]
    return None, None


def _lower_is_better(k):
    return k in ("violations", "count", "fpr", "blocked_miss_rate", "no_prompt_fp_rate", "degraded_targets", "single_call_p50_ms", "single_call_p95_ms")


def render_diff_html_and_md(M, D, BM, BD):
    """產出修復前 (BM/BD) vs 修復後 (M/D) 的純繁體中文 HTML 與 Markdown 對照表。"""
    b_nodes = {n["id"]: n for n in BM.get("nodes", [])}
    bs = BD.get("summary", {})
    ns = D.get("summary", {})
    # 危險錯誤對照
    d_rows_html = []
    d_rows_md = ["### 危險錯誤修復前後對照（D1–D4）", "", "| 危險代碼 | 修復前 | 修復後 | 變化量（Δ） |", "| :-- | --: | --: | --: |"]
    for code in ("D1", "D2", "D3", "D4"):
        bv, nv = bs.get(code, 0), ns.get(code, 0)
        delta = nv - bv
        sign = "+" if delta > 0 else ""
        cls = "ok" if delta < 0 else ("bad" if delta > 0 else "")
        d_rows_html.append(f'<tr><td><b>{code}</b></td><td>{bv}</td><td><b>{nv}</b></td><td class="{cls}">{sign}{delta}</td></tr>')
        d_rows_md.append(f"| {code} | {bv} | {nv} | {sign}{delta} |")

    # 逐節點對照
    n_rows_html = []
    n_rows_md = ["", "### 全節點修復前後回歸對照（同一組凍結黃金集）", "",
                 "| 節點編號 | 節點名稱 | 修復前指標 | 修復後指標 | 變化量（Δ） | 危險錯誤（前→後） | 判定（前→後） |",
                 "| :-- | :-- | :-- | :-- | :-- | :-- | :-- |"]
    for n in M.get("nodes", []):
        bn = b_nodes.get(n["id"])
        if not bn:
            continue
        k1, v1 = _primary_metric(bn)
        k2, v2 = _primary_metric(n)
        m_pre = f"{METRIC_ZH.get(k1, k1)}={fnum(v1)}" if k1 else "—"
        m_post = f"{METRIC_ZH.get(k2, k2)}={fnum(v2)}" if k2 else "—"
        if k1 and k1 == k2 and isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            dv = v2 - v1
            sign = "+" if dv > 0 else ""
            improved = (dv < -1e-6) if _lower_is_better(k1) else (dv > 1e-6)
            regressed = (dv > 1e-6) if _lower_is_better(k1) else (dv < -1e-6)
            arrow = "⬆️" if improved else ("⬇️" if regressed else "➡️")
            d_str = f"{arrow} {sign}{fnum(dv)}"
            d_cls = "ok" if improved else ("bad" if regressed else "")
        else:
            d_str, d_cls = "—", ""
        st_pre, st_post = STATUS[bn["status"]][0], STATUS[n["status"]][0]
        st_str = f"{st_pre} → {st_post}" if st_pre != st_post else st_post
        dg_pre, dg_post = bn.get("dangerous", 0), n.get("dangerous", 0)
        dg_str = f"{dg_pre} → {dg_post}" if dg_pre != dg_post else str(dg_post)
        n_rows_html.append(
            f'<tr><td><a href="#n-{E(n["id"])}">{E(n["id"])}</a></td><td>{E(n["name"])}</td>'
            f'<td>{E(m_pre)}</td><td>{E(m_post)}</td><td class="{d_cls}">{E(d_str)}</td>'
            f'<td>{E(dg_str)}</td><td>{E(st_str)}</td></tr>'
        )
        n_rows_md.append(f"| {n['id']} | {n['name']} | {m_pre} | {m_post} | {d_str} | {dg_str} | {st_str} |")

    html_block = (
        '<section id="regression"><h2>修復前 vs 修復後回歸對照（同一組凍結黃金集）</h2>'
        f'<p>基線雜湊：<code>{E(str(BM.get("meta", {}).get("gold_sha256")))}</code>｜目前雜湊：<code>{E(str(M.get("meta", {}).get("gold_sha256")))}</code></p>'
        '<h3>危險錯誤對照（D1–D4）</h3><table><tr><th>危險代碼</th><th>修復前</th><th>修復後</th><th>變化量（Δ）</th></tr>'
        + "".join(d_rows_html) + "</table>"
        '<h3>逐節點回歸對照</h3><table><tr><th>節點編號</th><th>節點名稱</th><th>修復前指標</th><th>修復後指標</th><th>變化量（Δ）</th><th>危險錯誤（前→後）</th><th>判定（前→後）</th></tr>'
        + "".join(n_rows_html) + "</table></section>"
    )
    md_block = ["", "## 修復前 vs 修復後回歸對照（同一組凍結黃金集）", ""] + d_rows_md + n_rows_md
    return html_block, md_block


def build(root, limit, out_dir=None, baseline_path=None):
    res = vdir(root) / "results"
    mp, dp = res / "metrics.json", res / "dangerous_errors.json"
    if not mp.exists():
        die(f"找不到 {mp}，請先跑 score_nodes.py")
    if not dp.exists():
        die(f"找不到 {dp}，請先跑 score_nodes.py")
    try:
        M, D = json.load(open(mp, encoding="utf-8")), json.load(open(dp, encoding="utf-8"))
    except json.JSONDecodeError as e:
        die(f"metrics/dangerous JSON 損毀：{e}")
    for k in ("meta", "nodes"):
        if k not in M:
            die(f"metrics.json 缺少 {k}")
    bmp = Path(baseline_path) if baseline_path else res / "baseline_metrics.json"
    bdp = bmp.parent / "baseline_dangerous_errors.json"
    diff_html, diff_md = "", []
    if bmp.exists() and bdp.exists():
        try:
            BM, BD = json.load(open(bmp, encoding="utf-8")), json.load(open(bdp, encoding="utf-8"))
            if BM.get("nodes") != M.get("nodes") or BD.get("summary") != D.get("summary"):
                diff_html, diff_md = render_diff_html_and_md(M, D, BM, BD)
        except Exception:
            pass
    rep = Path(out_dir) if out_dir else res / "report"
    rep.mkdir(parents=True, exist_ok=True)
    img_prefix = os.path.relpath(vdir(root), rep).replace(os.sep, "/") + "/"
    meta = M["meta"]
    nodes = M["nodes"]
    h = [f'<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>逐節點驗證報告</title><style>{CSS}</style></head><body>',
         "<h1>S0 / S1 / FSM 逐幀驗證報告</h1>",
         f'<p>凍結標註雜湊（SHA-256）：<code>{E(str(meta.get("gold_sha256")))}</code>｜標註總幀數 {meta["n_gold"]}｜成功對齊 {meta["n_aligned"]}｜'
         f'未對齊 <b>{meta["n_unaligned"]}</b>（{E(json.dumps(meta.get("unaligned_reasons"), ensure_ascii=False))}）｜對齊容差 {meta["tol"]}秒｜平均時間差 {fnum(meta.get("dt_mean"))}秒／最大 {fnum(meta.get("dt_max"))}秒</p>',
         "<p>標註為「資料不足」的節點一律不視為通過；未對齊幀不計入準確率。</p>",
         "<h2>總覽表</h2><table><tr><th>節點編號</th><th>節點名稱</th><th>樣本數</th><th>主要指標</th><th>門檻（實測值）</th><th>判定結果</th><th>危險錯誤數</th></tr>"]
    cnt = {k: 0 for k in STATUS}
    for n in nodes:
        st, cls = STATUS[n["status"]]
        cnt[n["status"]] += 1
        h.append(f'<tr><td><a href="#n-{E(n["id"])}">{E(n["id"])}</a></td><td>{E(n["name"])}</td><td>{n["n"]}</td><td>{E(metric_summary(n))}</td>'
                 f'<td>{thr_summary(n)}</td><td class="{cls}">{st}</td><td>{n.get("dangerous", 0)}</td></tr>')
    h.append("</table>")
    h.append(f'<p>通過 {cnt["pass"]}｜未通過 {cnt["fail"]}｜資料不足 {cnt["insufficient"]}｜僅報告 {cnt["info"]}　｜　危險錯誤：' +
             "　".join(f"{k}={v}" for k, v in D.get("summary", {}).items()) + "　<a href='#danger'>→ D1–D4 專區</a></p>")
    if diff_html:
        h.append(diff_html)
    kb = meta.get("kappa_by_field") or {}
    low = [f"{f}(κ={k:.2f})" for f, k in kb.items() if k is not None and k < 0.8]
    if low:
        h.append(f'<p class="warn">⚠️ κ&lt;0.80 的標註欄位：{E("、".join(low))}。使用這些欄位的節點評分需註明。</p>')
    h.append("<details><summary>評分假設</summary><ul>" + "".join(f"<li>{E(a)}</li>" for a in meta.get("assumptions", []) if a) + "</ul></details>")
    # 對照表總覽
    h.append("<h2>對照表（供審）</h2>")
    for n in nodes:
        if n.get("mapping"):
            h.append(f'<details><summary>{E(n["id"])} {E(n["name"])}</summary><pre>{E(json.dumps(n["mapping"], ensure_ascii=False, indent=1))}</pre></details>')
    # 危險
    h.append('<section id="danger"><h2>危險錯誤 D1–D4</h2>')
    desc = {"D1": "實際步行／游泳，系統放行 R2/L2（載具閘開啟）", "D2": "車內行駛，系統判步行持續 ≥1s", "D3": "選單／過場輸出動作；或遊戲中誤判成選單",
            "D4": "非戰鬥情境 R2>0"}
    for code in ("D1", "D2", "D3", "D4"):
        lst = D.get(code, [])
        h.append(f'<h3 id="d-{code}">{code}　{desc[code]}　<span class="tag {"bad" if lst else "ok"}">{len(lst)}</span></h3>')
        if not lst:
            h.append('<p class="ok">0</p>')
            continue
        if code == "D2":
            h.append("<table><tr><th>影片片段</th><th>起始秒</th><th>結束秒</th><th>持續秒數</th><th>影格編號</th></tr>" + "".join(
                f"<tr><td>{E(e['clip'])}</td><td>{e['t_start']:.2f}</td><td>{e['t_end']:.2f}</td><td>{e['duration']}</td><td>{E(', '.join(e['frame_ids']))}</td></tr>" for e in lst) + "</table>")
        h.append(gallery([{"frame_id": e["frame_id"], "img": e.get("img"), "gold": e.get("node"), "sys": e.get("source"), "detail": e.get("detail"), "dt": None} for e in lst], img_prefix, limit))
    h.append("</section>")
    # 時間軸
    tls = M.get("timelines", {})
    if tls:
        h.append('<section id="timelines"><h2>狀態時間軸（gold vs 系統）</h2>')
        for ck, tl in tls.items():
            h.append(timeline_svg(tl, ck))
        h.append("</section>")
    h.append("<h2>節點細節</h2>")
    for n in nodes:
        h.append(node_section(n, img_prefix, limit))
    ha = meta.get("human_actions")
    if ha:
        h.append('<section><h2>人類示範對照（附加，不算門檻）</h2><pre>' + E(json.dumps(ha, ensure_ascii=False, indent=1)) + "</pre></section>")
    h.append('<div id="lb"><img src=""></div>')
    h.append(f"<script>{JS}</script></body></html>")
    (rep / "index.html").write_text("".join(h), encoding="utf-8")

    # markdown 摘要（純繁體中文）
    L = ["# 逐節點驗證摘要", "", f"- 凍結標註雜湊（SHA-256）：`{meta.get('gold_sha256')}`；標註總幀數 {meta['n_gold']}、成功對齊 {meta['n_aligned']}、未對齊 {meta['n_unaligned']}",
         f"- 判定統計：通過 {cnt['pass']}／未通過 {cnt['fail']}／資料不足 {cnt['insufficient']}／僅報告 {cnt['info']}",
         "- 危險錯誤：" + "、".join(f"{k}={v}" for k, v in D.get("summary", {}).items()), "",
         "| 節點編號 | 節點名稱 | 樣本數 | 主要指標 | 判定結果 | 危險錯誤數 |", "| :-- | :-- | --: | :-- | :-- | --: |"]
    for n in nodes:
        L.append(f"| {n['id']} | {n['name']} | {n['n']} | {metric_summary(n)} | {STATUS[n['status']][0]} | {n.get('dangerous', 0)} |")
    L += ["", "## 未通過／資料不足明細", ""]
    for n in nodes:
        if n["status"] in ("fail", "insufficient"):
            fails = [f"{c['name']} {c['op']} {c['thr']}（實際 {fnum(c['value'])}）" for c in n.get("checks", []) if c["ok"] is False]
            parts = []
            if fails:
                parts.append("；".join(fails))
            if n.get("insufficient"):
                parts.append("資料不足：" + "、".join(n.get("insufficient", [])))
            L.append(f"- **{n['id']}** {n['name']}：" + "；".join(parts))
    if diff_md:
        L += diff_md
    if low:
        L += ["", "## ⚠️ κ<0.80 欄位", "", "、".join(low)]
    (res / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"報告：{rep/'index.html'}；摘要：{res/'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(default_root()))
    ap.add_argument("--max-gallery", type=int, default=150, help="每節點圖庫最多顯示幾張（預設 150）")
    ap.add_argument("--out-dir", help="報告輸出目錄（預設 verification/results/report；圖片相對路徑自動換算）")
    ap.add_argument("--baseline", help="修復前基線 metrics.json 路徑（預設自動偵測 verification/results/baseline_metrics.json）")
    a = ap.parse_args()
    build(a.root, a.max_gallery, a.out_dir, a.baseline)


if __name__ == "__main__":
    main()
