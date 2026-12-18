#!/usr/bin/env python3
"""
Offline Gameplay Video & Training Dataset Evaluator for PS5 AI Studio.

Supports two modes:
1. Dataset episode analysis (directory containing `actions.jsonl` & `frames.mp4`):
   - Summarizes recorded human actions vs AI shadow predictions (`shadowMatchScore`, `shadowDivergenceTags`).
   - Optionally re-runs sampled frames through local Jev (`d1-omni-600M`) & Local VLM (`Qwen2.5-VL-3B`).
2. Standalone video analysis (`.mp4` / `.mov`, including user recordings or downloaded clips):
   - Extracts frames every `--interval` seconds (via `ffmpeg` or `cv2`), builds the 4-in-1 Local VLM tactical sheet,
     queries `http://127.0.0.1:8787/v1/decisions` and `/v1/local_meta`, and writes a Markdown report.

Usage:
  python3 scripts/replay_video_eval.py datasets/20261217_222432_開車示範_2224
  python3 scripts/replay_video_eval.py /path/to/gameplay.mp4 --interval 2.0 --max-frames 12 --run-vlm
"""

import argparse
import base64
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
from PIL import Image, ImageDraw


SERVER_BASE = "http://127.0.0.1:8787"


def post_json(url: str, payload: dict, timeout: float = 35.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_vlm_tactical_sheet(curr: Image.Image, prev: Image.Image | None) -> bytes:
    """Replicates VisionPreprocessor.makeLocalVLMTacticalSheet (768x540, purple banner + 3 zoomed tiles)."""
    curr_rgb = curr.convert("RGB")
    w, h = curr_rgb.size
    canvas_w, canvas_h = 768, 540
    banner_h = 16
    main_h = 384
    tile_h = canvas_h - banner_h - main_h - 8  # 132
    tile_w = (canvas_w - 16) // 3              # 250

    sheet = Image.new("RGB", (canvas_w, canvas_h), (15, 13, 28))
    draw = ImageDraw.Draw(sheet)

    # Top purple banner
    draw.rectangle([0, 0, canvas_w, banner_h], fill=(143, 61, 224))

    # Main gameplay view
    sheet.paste(curr_rgb.resize((canvas_w, main_h), Image.Resampling.BILINEAR), (0, banner_h))

    y0 = banner_h + main_h + 4
    # Bottom-Left: Minimap (x: 1%..24%, y: 72%..98%)
    mm = curr_rgb.crop((int(w * 0.01), int(h * 0.72), int(w * 0.24), int(h * 0.98)))
    sheet.paste(mm.resize((tile_w, tile_h), Image.Resampling.BILINEAR), (4, y0))
    draw.rectangle([4, y0, 4 + tile_w, y0 + tile_h], outline=(38, 217, 242), width=3)

    # Bottom-Center: Top-Right HUD (x: 72%..99%, y: 1%..22%)
    hud = curr_rgb.crop((int(w * 0.72), int(h * 0.01), int(w * 0.99), int(h * 0.22)))
    sheet.paste(hud.resize((tile_w, tile_h), Image.Resampling.BILINEAR), (8 + tile_w, y0))
    draw.rectangle([8 + tile_w, y0, 8 + tile_w * 2, y0 + tile_h], outline=(250, 209, 56), width=3)

    # Bottom-Right: Previous frame (T-Ns)
    prev_img = (prev.convert("RGB") if prev is not None else curr_rgb)
    sheet.paste(prev_img.resize((tile_w, tile_h), Image.Resampling.BILINEAR), (12 + tile_w * 2, y0))
    draw.rectangle([12 + tile_w * 2, y0, 12 + tile_w * 3, y0 + tile_h], outline=(199, 92, 245), width=3)

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def extract_frames_ffmpeg(video_path: Path, interval_sec: float, max_frames: int) -> list[tuple[float, Image.Image]]:
    frames: list[tuple[float, Image.Image]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        out_pattern = str(Path(tmpdir) / "frame_%04d.jpg")
        fps_expr = f"fps=1/{max(0.25, interval_sec)}"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", fps_expr,
            "-frames:v", str(max_frames),
            out_pattern,
        ]
        subprocess.run(cmd, check=True)
        for idx, p in enumerate(sorted(Path(tmpdir).glob("frame_*.jpg"))):
            img = Image.open(p).copy()
            frames.append((idx * interval_sec, img))
    return frames


def analyze_actions_jsonl(actions_path: Path) -> dict:
    total = 0
    human_active = 0
    shadow_scores: list[float] = []
    div_counter: Counter[str] = Counter()
    human_key_counter: Counter[str] = Counter()
    ai_key_counter: Counter[str] = Counter()
    route_counter: Counter[str] = Counter()

    with actions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            total += 1
            if row.get("humanTakeover"):
                human_active += 1
            for k in (row.get("humanKeys") or []):
                human_key_counter[k] += 1
            for k in (row.get("aiPredictedKeys") or []):
                ai_key_counter[k] += 1
            if row.get("shadowMatchScore") is not None:
                shadow_scores.append(float(row["shadowMatchScore"]))
            for tag in (row.get("shadowDivergenceTags") or []):
                div_counter[tag] += 1
            if row.get("jevRoute"):
                route_counter[row["jevRoute"]] += 1

    avg_match = (sum(shadow_scores) / len(shadow_scores) * 100.0) if shadow_scores else None
    return {
        "total_frames": total,
        "human_active_frames": human_active,
        "shadow_scored_frames": len(shadow_scores),
        "avg_match_pct": round(avg_match, 1) if avg_match is not None else None,
        "top_divergences": div_counter.most_common(8),
        "top_human_keys": human_key_counter.most_common(8),
        "top_ai_keys": ai_key_counter.most_common(8),
        "jev_routes": route_counter.most_common(6),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze PS5 gameplay videos & training datasets.")
    parser.add_argument("target", help="Path to dataset episode folder OR .mp4/.mov video file")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between sampled frames")
    parser.add_argument("--max-frames", type=int, default=10, help="Max frames to evaluate on local server")
    parser.add_argument("--run-jev", action="store_true", help="Query local d1-omni /v1/decisions on sampled frames")
    parser.add_argument("--run-vlm", action="store_true", help="Query local Qwen2.5-VL /v1/local_meta on sampled frames")
    parser.add_argument("--vlm-model", default="mlx-community/Qwen2.5-VL-3B-Instruct-6bit")
    parser.add_argument("--out", default="", help="Optional output Markdown report path")
    args = parser.parse_args()

    target = Path(args.target).expanduser().resolve()
    if not target.exists():
        print(f"Error: target not found: {target}", file=sys.stderr)
        sys.exit(1)

    lines: list[str] = [f"# 🎬 PS5 AI Studio 離線影片／訓練集分析報告\n", f"- 目標：`{target}`\n"]

    video_path = target / "frames.mp4" if target.is_dir() else target
    actions_path = target / "actions.jsonl" if target.is_dir() else None

    if actions_path and actions_path.exists():
        stats = analyze_actions_jsonl(actions_path)
        lines.append("## 1. 人類按鍵 vs AI 影子預測統計（`actions.jsonl`）\n")
        lines.append(f"- 總幀數：`{stats['total_frames']}`（人類操作幀：`{stats['human_active_frames']}`）")
        if stats["avg_match_pct"] is not None:
            lines.append(f"- **AI 影子預測平均一致率：`{stats['avg_match_pct']}%`**（樣本數：`{stats['shadow_scored_frames']}`）")
        else:
            lines.append("- 此錄影尚未包含影子預測欄位（屬舊版錄製）")
        if stats["top_divergences"]:
            lines.append("- **最高頻分歧標籤**：" + "、".join(f"`{k}` ×{v}" for k, v in stats["top_divergences"]))
        if stats["top_human_keys"]:
            lines.append("- **人類常用按鍵**：" + "、".join(f"`{k}` ×{v}" for k, v in stats["top_human_keys"]))
        if stats["top_ai_keys"]:
            lines.append("- **AI 預測常用按鍵**：" + "、".join(f"`{k}` ×{v}" for k, v in stats["top_ai_keys"]))
        if stats["jev_routes"]:
            lines.append("- **Jev 路由分佈**：" + "、".join(f"`{k}` ×{v}" for k, v in stats["jev_routes"]))
        lines.append("")

    if (args.run_jev or args.run_vlm) and video_path.exists():
        lines.append(f"## 2. 抽幀模型推論（每 {args.interval}s 抽幀，最多 {args.max_frames} 幀）\n")
        frames = extract_frames_ffmpeg(video_path, args.interval, args.max_frames)
        prev_img: Image.Image | None = None
        for ts, img in frames:
            lines.append(f"### t = {ts:.1f}s")
            if args.run_jev:
                buf = io.BytesIO()
                img.convert("RGB").resize((512, 288)).save(buf, format="JPEG", quality=60)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                try:
                    resp = post_json(
                        f"{SERVER_BASE}/v1/decisions",
                        {
                            "fast_mode": False,
                            "input": [
                                {"type": "text", "text": "Analyze GTA 6 gameplay frame."},
                                {"type": "image", "data": b64, "mime_type": "image/jpeg"},
                            ],
                            "questions": {
                                "route": {
                                    "type": "choice",
                                    "instructions": "Select branch",
                                    "criteria": {
                                        "fast_driving_cv": "driving a vehicle",
                                        "local_general_cv": "on foot walking/exploring",
                                        "qte_reflex": "QTE button prompt visible",
                                        "escalate_cloud": "stuck or complex puzzle",
                                    },
                                },
                                "activity": {
                                    "type": "choice",
                                    "instructions": "Current situation",
                                    "criteria": {
                                        "roaming": "roaming",
                                        "driving": "driving",
                                        "combat": "combat",
                                        "fleeing": "fleeing police",
                                        "menu": "menu",
                                    },
                                },
                            },
                        },
                    )
                    ans = resp.get("answers", {})
                    r = ans.get("route", {}).get("choice", "?")
                    a = ans.get("activity", {}).get("choice", "?")
                    ms = resp.get("local_latency_ms", 0)
                    lines.append(f"- **Jev (`d1-omni`)** `{ms}ms`：route=`{r}` | activity=`{a}`")
                except Exception as e:
                    lines.append(f"- **Jev 呼叫失敗**：`{e}`")

            if args.run_vlm:
                sheet_bytes = build_vlm_tactical_sheet(img, prev_img)
                b64 = base64.b64encode(sheet_bytes).decode("ascii")
                try:
                    vresp = post_json(
                        f"{SERVER_BASE}/v1/local_meta",
                        {
                            "image_b64": b64,
                            "model_id": args.vlm_model,
                            "long_term_goal": "離線影片分析",
                            "short_term_goal": "觀察畫面、狀態與建議動作",
                            "max_tokens": 150,
                        },
                    )
                    lines.append(
                        f"- **Local VLM (`{args.vlm_model.split('/')[-1]}`)** `{vresp.get('latency_ms', 0)}ms`："
                        f"[{vresp.get('activity', '?')}] {vresp.get('observation', '')} → 微目標：`{vresp.get('microGoal', '')}`"
                    )
                except Exception as e:
                    lines.append(f"- **Local VLM 呼叫失敗**：`{e}`")
            prev_img = img
            lines.append("")

    report = "\n".join(lines)
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Saved report to {out_path}")
    else:
        print(report)


if __name__ == "__main__":
    main()
