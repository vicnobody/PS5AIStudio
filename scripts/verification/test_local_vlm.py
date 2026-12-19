#!/usr/bin/env python3
"""Standalone Local VLM Pure-Caption Benchmark against Frozen 576-Frame Gold Labels.

Samples 40 stratified frames (on_foot, driving day/night, menu, cutscene, center prompts),
calls ONLY http://127.0.0.1:8787/v1/local_meta (pure_caption=True), measures latency p50/p95,
scores scene_state against frozen labels_gold.jsonl, and builds a 3x4 visual sample sheet
so a strong vision model or human can inspect pure descriptions directly (zero self-grading).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
MANIFEST = ROOT / "verification" / "manifest.jsonl"
GOLD = ROOT / "verification" / "labels" / "labels_gold.jsonl"
OUT_JSONL = ROOT / "verification" / "results" / "vlm_standalone.jsonl"
OUT_MD = ROOT / "verification" / "results" / "vlm_standalone_report.md"
OUT_SHEET = ROOT / "verification" / "results" / "vlm_sample_sheet.jpg"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def gold_expected_scene_state(g: Dict[str, Any]) -> str:
    mode = str(g.get("mode", ""))
    prompt = str(g.get("prompt", "none"))
    if mode == "qte" or g.get("qte_visible") is True or (prompt not in ("none", "unsure", "")):
        return "interact_prompt"
    if mode == "menu":
        return "menu"
    if mode == "cutscene":
        return "cutscene"
    if mode == "driving" or g.get("in_vehicle") is True:
        return "driving"
    return "on_foot"


def select_stratified(gold_rows: List[Dict[str, Any]], manifest_map: Dict[str, Dict[str, Any]], total: int = 40) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for g in gold_rows:
        fid = g["frame_id"]
        if fid not in manifest_map:
            continue
        exp = gold_expected_scene_state(g)
        tod = str(g.get("time_of_day", "day"))
        key = f"{exp}_{tod}" if exp in ("driving", "on_foot") else exp
        buckets[key].append(g)

    quotas = [
        ("interact_prompt", 6),
        ("menu", 6),
        ("cutscene", 5),
        ("driving_night", 6),
        ("driving_day", 6),
        ("on_foot_night", 5),
        ("on_foot_day", 6),
    ]
    picked: List[Dict[str, Any]] = []
    seen = set()
    for bkey, q in quotas:
        items = buckets.get(bkey, [])
        if not items:
            continue
        step = max(1, len(items) // max(1, q))
        for item in items[::step][:q]:
            if item["frame_id"] not in seen:
                picked.append(item)
                seen.add(item["frame_id"])

    # Fill remaining up to total
    if len(picked) < total:
        for g in gold_rows:
            fid = g["frame_id"]
            if fid in manifest_map and fid not in seen:
                picked.append(g)
                seen.add(fid)
                if len(picked) >= total:
                    break
    return picked[:total]


def encode_384_jpg(img_path: Path) -> str:
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((384, 384), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_local_vlm(url: str, img_b64: str, max_tokens: int = 90) -> Dict[str, Any]:
    payload = json.dumps({
        "image_b64": img_b64,
        "pure_caption": True,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return data


def build_sample_sheet(records: List[Dict[str, Any]], manifest_map: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    # Pick 9 diverse samples (mix of right & wrong & different states)
    chosen = records[:9]
    if len(records) > 9:
        step = max(1, len(records) // 9)
        chosen = records[::step][:9]

    cols, rows = 3, 3
    cell_w, cell_h = 420, 310
    img_h = 220
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (12, 16, 26))
    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 13)
        font_sm = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 11)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    for idx, rec in enumerate(chosen):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        m = manifest_map[rec["frame_id"]]
        img_path = ROOT / "verification" / m["img"]
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((cell_w - 8, img_h - 4), Image.Resampling.BILINEAR)
            sheet.paste(im, (x0 + 4, y0 + 4))
        except Exception:
            pass
        ok = rec["match"]
        tag_color = (74, 222, 128) if ok else (248, 113, 113)
        header = f"{'OK' if ok else 'DIFF'} | GT:{rec['gold_state']} -> VLM:{rec['pred_state']} ({int(rec['latency_ms'])}ms)"
        draw.text((x0 + 8, y0 + img_h + 4), header, fill=tag_color, font=font)
        obs = rec["observation"].replace("\n", " ")
        # Wrap observation into 2 lines
        line1 = obs[:30]
        line2 = obs[30:62]
        draw.text((x0 + 8, y0 + img_h + 24), line1, fill=(226, 232, 240), font=font_sm)
        if line2:
            draw.text((x0 + 8, y0 + img_h + 42), line2, fill=(203, 213, 225), font=font_sm)
        draw.text((x0 + 8, y0 + img_h + 62), f"prompt={rec['center_prompt']} | {rec['frame_id'][:28]}", fill=(148, 163, 184), font=font_sm)
        draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=(45, 58, 84), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--url", default="http://127.0.0.1:8787/v1/local_meta")
    args = ap.parse_args()

    manifest_map = {r["frame_id"]: r for r in load_jsonl(MANIFEST)}
    gold_rows = load_jsonl(GOLD)
    selected = select_stratified(gold_rows, manifest_map, total=args.count)

    records: List[Dict[str, Any]] = []
    latencies: List[float] = []
    by_gold = Counter()
    by_gold_ok = Counter()
    confusion = Counter()

    for i, g in enumerate(selected, 1):
        fid = g["frame_id"]
        m = manifest_map[fid]
        img_path = ROOT / "verification" / m["img"]
        b64 = encode_384_jpg(img_path)
        res = call_local_vlm(args.url, b64)
        pred_state = str(res.get("scene_state") or res.get("activity") or "unknown")
        gold_state = gold_expected_scene_state(g)
        # Allow interact_prompt vs on_foot/driving soft match only tracked separately; strict match first
        strict_match = (pred_state == gold_state)
        lat = float(res.get("latency_ms") or res.get("wall_ms") or 0.0)
        if not res.get("cache_hit"):
            latencies.append(lat)
        by_gold[gold_state] += 1
        if strict_match:
            by_gold_ok[gold_state] += 1
        confusion[(gold_state, pred_state)] += 1

        rec = {
            "frame_id": fid,
            "gold_state": gold_state,
            "pred_state": pred_state,
            "center_prompt": str(res.get("center_prompt") or "none"),
            "match": strict_match,
            "latency_ms": round(lat, 1),
            "observation": str(res.get("observation") or ""),
            "microGoal": str(res.get("microGoal") or ""),
            "handlingAdvice": str(res.get("handlingAdvice") or ""),
            "model_id": str(res.get("model_id") or ""),
        }
        records.append(rec)
        print(f"[{i:02d}/{len(selected)}] {'✅' if strict_match else '❌'} GT={gold_state:<15} VLM={pred_state:<15} {lat:6.0f}ms | {rec['observation'][:42]}", flush=True)

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    build_sample_sheet(records, manifest_map, OUT_SHEET)

    total_n = len(records)
    total_ok = sum(1 for r in records if r["match"])
    acc = (total_ok / total_n * 100.0) if total_n else 0.0
    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted) if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
    mean_lat = statistics.mean(lat_sorted) if lat_sorted else 0.0
    non_empty_micro = sum(1 for r in records if r["microGoal"] or r["handlingAdvice"])

    lines = [
        "# 本地 VLM（純看圖描述模式）獨立基準測試報告",
        "",
        f"- 測試樣本數：**{total_n} 幀**（自凍結黃金集 `labels_gold.jsonl` 分層抽樣，384px 純原圖、無 goal 污染）",
        f"- 推論延遲：平均 **{mean_lat:.0f} ms** ｜ **p50 = {p50:.0f} ms** ｜ **p95 = {p95:.0f} ms**（舊版 512px+7鍵約 2746 ms）",
        f"- `scene_state` 嚴格準確率：**{total_ok}/{total_n} ({acc:.1f}%)**",
        f"- 幻覺微目標／多餘建議殘留數：**{non_empty_micro} / {total_n}**（應為 0）",
        f"- 抽樣拼圖：`verification/results/vlm_sample_sheet.jpg`",
        "",
        "## 各類別準確率",
        "| 黃金類別 | 正確 / 總數 | 準確率 |",
        "| :-- | --: | --: |",
    ]
    for k in ("on_foot", "driving", "interact_prompt", "menu", "cutscene"):
        n = by_gold[k]
        ok = by_gold_ok[k]
        pct = (ok / n * 100.0) if n else 0.0
        lines.append(f"| `{k}` | {ok} / {n} | {pct:.1f}% |")

    lines += ["", "## 抽樣純描述文字（前 15 幀）", "| 幀 ID | 黃金 | VLM | 延遲 | 純畫面描述 |", "| :-- | :-- | :-- | --: | :-- |"]
    for r in records[:15]:
        mark = "✅" if r["match"] else "❌"
        lines.append(f"| `{r['frame_id']}` | `{r['gold_state']}` | {mark} `{r['pred_state']}` | {r['latency_ms']:.0f}ms | {r['observation']} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nDONE: acc={acc:.1f}% ({total_ok}/{total_n}) p50={p50:.0f}ms p95={p95:.0f}ms -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
