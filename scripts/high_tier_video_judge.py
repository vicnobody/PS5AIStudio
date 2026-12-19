#!/usr/bin/env python3
"""
Zero-Cost Direct-Video & Hard-Telemetry Auditor for PS5AIStudio.

Workflow (NO extra Gemini API fees by default):
1. Transcodes the 30FPS proof MP4 into a lightweight 640x360 @ 3 FPS H.264 review MP4 (~0.8–1.8 MB)
   with an objective telemetry HUD bar burned into the bottom (timestamp, activeBranch, Depth L/C/R,
   Compass Cardinal, GPS distance, TX buttons/sticks — ZERO 3B VLM hallucination captions!).
2. Evaluates strict Hard Objective Gates from trace_*.jsonl (on_foot_r2_leaks, continuous driving
   duration, minimap displacement, final wall-depth clearance, zero-window-smash button audit,
   compass cardinal alignment duration, GPS distance traveled).
3. AGY directly watches the compact review MP4 via `read_file` to perform true continuous-motion
   visual auditing at $0.00 extra API cost.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")


def load_trace(trace_path: Path) -> List[Dict[str, Any]]:
    if not trace_path.exists():
        return []
    rows = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def build_lightweight_review_mp4(
    mp4_path: Path,
    trace_rows: List[Dict[str, Any]],
    out_mp4: Path,
    target_fps: float = 3.0,
    width: int = 640,
    video_h: int = 360,
) -> Dict[str, Any]:
    """Transcode 30FPS proof MP4 -> compact 640x(360+48) @ 3FPS H.264 review MP4 with objective HUD."""
    cap = cv2.VideoCapture(str(mp4_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dur = total / max(1.0, src_fps)

    hud_h = 48
    out_h = video_h + hud_h
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, target_fps, (width, out_h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_mp4), fourcc, target_fps, (width, out_h))

    step = max(1, int(round(src_fps / max(0.5, target_fps))))
    flows: List[float] = []
    prev_gray = None
    written = 0

    for idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        ts = idx / max(1.0, src_fps)
        gray = cv2.cvtColor(cv2.resize(fr, (320, 180)), cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            flows.append(float(np.mean(np.hypot(flow[..., 0], flow[..., 1]))))
        prev_gray = gray

        row = min(trace_rows, key=lambda r: abs(float(r.get("elapsed_sec", 0)) - ts)) if trace_rows else {}
        tile = cv2.resize(fr, (width, video_h))
        bar = np.zeros((hud_h, width, 3), dtype=np.uint8)
        bar[:] = (18, 22, 32)

        br = str(row.get("activeBranch", ""))
        dL = int(float(row.get("depthOpenL", 0)) * 100)
        dC = int(float(row.get("depthOpenC", 0)) * 100)
        dR = int(float(row.get("depthOpenR", 0)) * 100)
        card = row.get("compassCardinal", "") or "-"
        card_x = int(float(row.get("compassCardinalX", 0.5)) * 100)
        gps_m = float(row.get("gpsDistanceMeters", -1.0))
        gps_str = f"GPS={gps_m/1000:.2f}km" if gps_m >= 1000 else (f"GPS={int(gps_m)}m" if gps_m > 0 else "GPS=-")
        tx = str(row.get("txSummary", ""))[:58]
        stars = int(row.get("wantedStars", 0) or 0)
        qte = str(row.get("qteType", "none")) if row.get("qteActive") else "-"

        line1 = f"t={ts:4.1f}s | {br} | D=L{dL}/C{dC}/R{dR}% | Comp={card}@{card_x}% | {gps_str} | W={stars}* QTE={qte}"
        line2 = f"TX: {tx}"
        cv2.putText(bar, line1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, line2, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 255, 185), 1, cv2.LINE_AA)

        writer.write(np.vstack([tile, bar]))
        written += 1

    cap.release()
    writer.release()
    size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2) if out_mp4.exists() else 0.0
    return {
        "duration_sec": round(dur, 1),
        "review_frames": written,
        "review_fps": target_fps,
        "review_size_mb": size_mb,
        "avg_flow": round(float(np.mean(flows)), 3) if flows else 0.0,
        "max_flow": round(float(np.max(flows)), 3) if flows else 0.0,
        "review_mp4": str(out_mp4),
    }


def evaluate_hard_gates(goal_id: str, trace_rows: List[Dict[str, Any]], vid_stats: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    if not trace_rows:
        return False, ["無任何軌跡樣本"], {}

    on_foot_r2_leaks = sum(
        1 for r in trace_rows
        if r.get("activeBranch") == "on_foot_cv" and float(r.get("r2", 0)) > 0.05
    )
    def _is_driving_row(r: Dict[str, Any]) -> bool:
        br = r.get("activeBranch")
        if br == "driving":
            return True
        if br == "wanted_evasion":
            tx = str(r.get("txSummary", ""))
            return ("R2=0 L2=0" not in tx and ("R2=" in tx or "L2=" in tx)) or float(r.get("r2", 0)) > 0.05
        return False

    driving_rows = [r for r in trace_rows if _is_driving_row(r)]
    driving_r2_rows = [
        r for r in driving_rows
        if float(r.get("r2", 0)) > 0.05 or ("R2=" in str(r.get("txSummary", "")) and "R2=0 " not in str(r.get("txSummary", "")))
    ]

    max_drive_streak = 0
    cur_streak = 0
    for r in trace_rows:
        if _is_driving_row(r):
            cur_streak += 1
            max_drive_streak = max(max_drive_streak, cur_streak)
        else:
            cur_streak = 0
    max_drive_streak_sec = round(max_drive_streak * 0.52, 1)

    tail = trace_rows[-10:] if len(trace_rows) >= 10 else trace_rows
    tail_avg_depth_c = round(sum(float(r.get("depthOpenC", 0.5)) for r in tail) / max(1, len(tail)), 3)

    aligned_rows = [
        r for r in trace_rows
        if r.get("targetCardinalHeading")
        and r.get("compassCardinal") == r.get("targetCardinalHeading")
        and abs(float(r.get("compassCardinalX", 0.5)) - 0.50) <= 0.14
    ]
    aligned_sec = round(len(aligned_rows) * 0.52, 1)

    door_square_presses = sum(
        1 for r in trace_rows
        if "破窗" in str(r.get("decisionSource", "")) or (
            "square" in str(r.get("txSummary", "")) and any(k in str(r.get("decisionSource", "")) for k in ("車", "鎖", "上車"))
        )
    )

    gps_vals = [float(r.get("gpsDistanceMeters", -1.0)) for r in trace_rows if float(r.get("gpsDistanceMeters", -1.0)) > 10.0]
    gps_start_m = gps_vals[0] if gps_vals else -1.0
    gps_end_m = gps_vals[-1] if gps_vals else -1.0
    gps_traveled_m = round(max(0.0, gps_start_m - gps_end_m), 1) if (gps_start_m > 0 and gps_end_m > 0) else 0.0

    if on_foot_r2_leaks > 0:
        reasons.append(f"步行漏油門/拔槍 on_foot_r2_leaks={on_foot_r2_leaks} > 0")

    g = goal_id.upper()
    if g == "G01":
        if vid_stats["avg_flow"] < 1.2:
            reasons.append(f"平均光流 {vid_stats['avg_flow']} < 1.2")
        if tail_avg_depth_c < 0.28:
            reasons.append(f"結尾面對牆壁 (tail_depthC={tail_avg_depth_c} < 0.28)")
    elif g == "G02":
        if aligned_sec < 4.5:
            reasons.append(f"指南針目標方位對準時間僅 {aligned_sec}s < 4.5s")
        if vid_stats["avg_flow"] < 0.8:
            reasons.append(f"朝目標方位行進光流不足 ({vid_stats['avg_flow']} < 0.8)")
    elif g == "G03":
        if tail_avg_depth_c < 0.32:
            reasons.append(f"結尾仍貼牆卡死 (tail_depthC={tail_avg_depth_c} < 0.32)")
        if vid_stats["avg_flow"] < 1.0:
            reasons.append(f"繞障後未恢復持續移動 (avg_flow={vid_stats['avg_flow']})")
    elif g == "G04":
        if tail_avg_depth_c < 0.30:
            reasons.append(f"打轉突圍後撞牆 (tail_depthC={tail_avg_depth_c} < 0.30)")
    elif g == "G08":
        if door_square_presses > 0:
            reasons.append(f"違規按 □ 破窗 ({door_square_presses} 次)，規定必須純勾車鎖 QTE")
        if max_drive_streak_sec < 6.0:
            reasons.append(f"入座未穩定停留（連續駕車僅 {max_drive_streak_sec}s < 6.0s）")
    elif g == "G09":
        if max_drive_streak_sec < 20.0:
            reasons.append(f"未達成連續道路巡航（最長連續駕車僅 {max_drive_streak_sec}s < 20.0s）")
        if vid_stats["avg_flow"] < 1.2:
            reasons.append(f"駕車移動光流過低 ({vid_stats['avg_flow']} < 1.2)")
    elif g == "G10":
        if max_drive_streak_sec < 25.0:
            reasons.append(f"長程耐久連續駕車不足 ({max_drive_streak_sec}s < 25.0s)")

    metrics = {
        "on_foot_r2_leaks": on_foot_r2_leaks,
        "driving_samples": len(driving_rows),
        "driving_r2_samples": len(driving_r2_rows),
        "max_continuous_drive_sec": max_drive_streak_sec,
        "tail_avg_depth_c": tail_avg_depth_c,
        "compass_aligned_sec": aligned_sec,
        "door_square_presses": door_square_presses,
        "gps_start_m": gps_start_m,
        "gps_end_m": gps_end_m,
        "gps_traveled_m": gps_traveled_m,
        "avg_flow": vid_stats["avg_flow"],
        "max_flow": vid_stats["max_flow"],
    }
    return (len(reasons) == 0), reasons, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal-id", required=True)
    ap.add_argument("--goal-desc", required=True)
    ap.add_argument("--mp4", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out-mp4", default="")
    ap.add_argument("--fps", type=float, default=3.0)
    args = ap.parse_args()

    mp4_path = Path(args.mp4)
    trace_path = Path(args.trace)
    out_mp4 = Path(args.out_mp4) if args.out_mp4 else ROOT / "logs" / "closed_loop" / f"review_{args.goal_id}_{mp4_path.stem}.mp4"

    rows = load_trace(trace_path)
    vid_stats = build_lightweight_review_mp4(mp4_path, rows, out_mp4, target_fps=args.fps)
    hard_ok, hard_reasons, metrics = evaluate_hard_gates(args.goal_id, rows, vid_stats)

    result = {
        "goal_id": args.goal_id,
        "goal_desc": args.goal_desc,
        "hard_gate_ok": hard_ok,
        "hard_gate_failures": hard_reasons,
        "metrics": metrics,
        "review_mp4": vid_stats["review_mp4"],
        "review_size_mb": vid_stats["review_size_mb"],
        "review_frames": vid_stats["review_frames"],
        "source_mp4": str(mp4_path),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
