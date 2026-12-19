#!/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/policy_studio/.venv/bin/python
"""
Offline Regression Suite for 3-Way Multi-Modal Proof Verifier (YOLO11n + Optical Flow + VLM)
and direct Stage-2 VLM Visual Judge (/v1/verify_proof).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import requests
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import verify_proof_video as vpv

PROJECT_ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
PROOF_DIR = PROJECT_ROOT / "logs" / "tuning_proofs"

LEVEL_META: Dict[str, Tuple[str, str]] = {
    "L0a": (
        "[L0a] 僅用左搖桿 L 往前走 5 步，驗證基本位移無卡頓（目標 < 3.5s）。",
        "4 格畫面背景與地面必須明顯往前推進，主角在步行前進且未原地卡死。",
    ),
    "L0b": (
        "[L0b] 僅用左搖桿 L 往前走 10 步並微調避開側邊障礙（目標 < 6.0s）。",
        "4 格畫面主角持續往前行走一段距離，背景明顯移動且未卡牆。",
    ),
    "L1a": (
        "[L1a] 僅用右搖桿 R 水平慢速掃描，把畫面中一輛車對準中央（目標 < 6.0s）。",
        "結尾(右下)畫面中必須清楚出現至少一輛可搭乘的汽車／休旅車／貨車在畫面中央附近。",
    ),
    "L1b": (
        "[L1b] 用 L+R 雙搖桿鎖定目標車輛並走近停在車門旁（目標 < 10.0s）。",
        "結尾(右下)畫面主角必須已經走到一輛車的旁邊近距離位置。",
    ),
    "L2a": (
        "[L2a] 走到車旁按 △ 並真的坐進駕駛座（視覺裁判須確認主角已在車內）。",
        "結尾(右下)畫面主角必須已經坐在車內駕駛視角，畫面中不可再看到主角站在車外！",
    ),
    "L2b": (
        "[L2b] 坐進車內後穩定保持 3 秒不誤跳車、安全閘維持載具放行。",
        "4 格畫面全程維持在車內駕駛視角，結尾主角仍在車內沒有下車。",
    ),
    "L3a": (
        "[L3a] 在車內輕踩 R2 油門平順直線前進 3 秒，背景明顯流動。",
        "結尾主角在車內且 4 格道路背景有明顯向前行駛移動，不是停在原地或站在車外。",
    ),
    "L3b": (
        "[L3b] 車內無碰撞平順駕駛 5 秒，遇前車自動 L2 減速（禁 R1 開槍）。",
        "主角在車內持續向前駕駛 5 秒，道路背景大幅前進且未撞車或下車。",
    ),
    "L4": (
        "[L4] 依小地圖綠／青色 GPS 導航線穩定行駛 8 秒。",
        "主角在車內依導航線持續行駛，背景明顯前進且未下車。",
    ),
    "L5": (
        "[L5] 步行衝刺（L3）＋繞障翻越（□）連續前進 10 秒。",
        "主角步行奔跑前進，4 格背景明顯大幅移動且未卡死在牆邊。",
    ),
}


@dataclass(frozen=True)
class RegressionCase:
    filename: str
    level: str
    expected_pass: bool
    label: str


GROUND_TRUTH_CASES: List[RegressionCase] = [
    # MUST PASS
    RegressionCase("proof_20261218_170831.mp4", "L0a", True, "L0a genuine walk 5 steps"),
    RegressionCase("proof_20261218_172141.mp4", "L0b", True, "L0b genuine walk 10 steps"),
    RegressionCase("proof_20261218_172017.mp4", "L2b", True, "L2b genuine stay in car 3s"),
    RegressionCase("proof_20261218_175847.mp4", "L1b", True, "L1b genuine approach car"),
    RegressionCase("proof_20261218_183457.mp4", "L2a", True, "L2a genuine enter black convertible (side-view + R hotwire)"),
    RegressionCase("proof_20261218_203358.mp4", "L3a", True, "L3a genuine night pickup drive (avoided sedan+bus)"),
    RegressionCase("proof_20261218_204211.mp4", "L3b", True, "L3b genuine 4-lane night boulevard drive (moving 89%)"),
    # MUST REJECT
    RegressionCase("proof_20261218_155301.mp4", "L2a", False, "fake L2 standing outside tour bus"),
    RegressionCase("proof_20261218_160425.mp4", "L3a", False, "fake L3 exited SUV"),
    RegressionCase("proof_20261218_173618.mp4", "L1b", False, "fake L1b dumpster"),
]


def make_contact_sheet_jpeg(video_path: Path, tile_w: int = 427, tile_h: int = 240, quality: int = 78) -> bytes:
    """Extract 4 chronological frames (5%, 35%, 68%, 95%) into an 854x480 2x2 JPEG."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fracs = (0.05, 0.35, 0.68, 0.95)
        frames: List[Image.Image] = []

        if total_frames > 1:
            for f in fracs:
                idx = max(0, min(total_frames - 1, int(round((total_frames - 1) * f))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(rgb))
        if len(frames) < 4:
            # Sequential fallback for variable-framerate / unindexed MP4s
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_bgr = []
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                all_bgr.append(bgr)
            if not all_bgr:
                raise RuntimeError(f"No readable frames in video: {video_path}")
            frames = []
            n = len(all_bgr)
            for f in fracs:
                idx = max(0, min(n - 1, int(round((n - 1) * f))))
                rgb = cv2.cvtColor(all_bgr[idx], cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
    finally:
        cap.release()

    while len(frames) < 4:
        frames.append(frames[-1])

    canvas = Image.new("RGB", (tile_w * 2, tile_h * 2), (13, 18, 28))
    positions = [(0, 0), (tile_w, 0), (0, tile_h), (tile_w, tile_h)]
    for img, (x, y) in zip(frames[:4], positions):
        resized = img.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        canvas.paste(resized, (x, y))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def verify_case(
    case: RegressionCase,
    endpoint_base: str,
    save_sheets_dir: Optional[Path] = None,
    timeout_sec: float = 35.0,
) -> dict:
    video_path = PROOF_DIR / case.filename
    if not video_path.exists():
        return {
            "filename": case.filename,
            "level": case.level,
            "label": case.label,
            "expected_pass": case.expected_pass,
            "actual_pass": None,
            "match": False,
            "confidence": 0.0,
            "latency_ms": 0.0,
            "observed_end_state": "",
            "reason_zh": f"MISSING FILE: {video_path}",
            "error": "file_not_found",
        }

    jpeg_bytes = make_contact_sheet_jpeg(video_path)
    if save_sheets_dir is not None:
        save_sheets_dir.mkdir(parents=True, exist_ok=True)
        out_jpg = save_sheets_dir / f"{video_path.stem}_{case.level}.jpg"
        out_jpg.write_bytes(jpeg_bytes)

    mission_goal, pass_criteria = LEVEL_META.get(case.level, (f"[{case.level}]", ""))
    payload = {
        "image_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
        "level": case.level,
        "mission_goal": mission_goal,
        "pass_criteria": pass_criteria,
    }

    url = f"{endpoint_base.rstrip('/')}/v1/verify_proof"
    last_err = ""
    for attempt in range(3):
        if attempt > 0:
            time.sleep(1.5)
        try:
            resp = requests.post(url, json=payload, timeout=timeout_sec)
            if 200 <= resp.status_code < 300:
                data = resp.json()
                actual_pass = bool(data.get("passed", False))
                return {
                    "filename": case.filename,
                    "level": case.level,
                    "label": case.label,
                    "expected_pass": case.expected_pass,
                    "actual_pass": actual_pass,
                    "match": (actual_pass == case.expected_pass),
                    "confidence": float(data.get("confidence", 0.0)),
                    "latency_ms": float(data.get("latency_ms", 0.0)),
                    "observed_end_state": str(data.get("observed_end_state", "")),
                    "reason_zh": str(data.get("reason_zh", "")),
                    "error": "",
                }
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code not in (503,) and resp.status_code < 500:
                break
        except Exception as exc:
            last_err = str(exc)

    return {
        "filename": case.filename,
        "level": case.level,
        "label": case.label,
        "expected_pass": case.expected_pass,
        "actual_pass": None,
        "match": False,
        "confidence": 0.0,
        "latency_ms": 0.0,
        "observed_end_state": "",
        "reason_zh": f"REQUEST ERROR: {last_err}",
        "error": last_err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline regression evaluator for 3-Way Proof Verifier & /v1/verify_proof")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8787", help="local_d1 server base URL")
    ap.add_argument("--mode", choices=("3way", "vlm"), default="3way", help="Evaluation mode (default: 3way)")
    ap.add_argument("--skip-vlm", action="store_true", help="In 3way mode, skip VLM HTTP call")
    ap.add_argument("--save-sheets", type=Path, default=None, help="Optional dir to save 2x2 JPEGs (vlm mode)")
    ap.add_argument("--json", action="store_true", help="Print JSON summary at the end")
    args = ap.parse_args()

    # Quick health check (unless skip-vlm)
    if not args.skip_vlm:
        try:
            h = requests.get(f"{args.endpoint.rstrip('/')}/health", timeout=5)
            h.raise_for_status()
            hjson = h.json()
            print(
                f"[health] status={hjson.get('status')} meta_model={hjson.get('meta_model')} "
                f"endpoint={args.endpoint} mode={args.mode}"
            )
        except Exception as exc:
            print(f"[ERROR] local_d1 health check failed at {args.endpoint}: {exc}", file=sys.stderr)
            return 2

    results: List[dict] = []
    for case in GROUND_TRUTH_CASES:
        if args.mode == "3way":
            t0 = time.perf_counter()
            v = vpv.verify_video(
                mp4_path=PROOF_DIR / case.filename,
                level=case.level,
                endpoint=args.endpoint,
                skip_vlm=args.skip_vlm,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            actual_pass = bool(v.get("passed", False))
            res = {
                "filename": case.filename,
                "level": case.level,
                "label": case.label,
                "expected_pass": case.expected_pass,
                "actual_pass": actual_pass,
                "match": (actual_pass == case.expected_pass),
                "confidence": float(v.get("confidence", 0.0)),
                "latency_ms": lat_ms,
                "observed_end_state": str(v.get("observed_end_state", "")),
                "reason_zh": str(v.get("reason_zh", "")),
                "yolo_ok": bool(v.get("yolo_ok", False)),
                "flow_ok": bool(v.get("flow_ok", False)),
                "vlm_ok": bool(v.get("vlm_ok", False)),
                "annotated_image_filename": str(v.get("annotated_image_filename", "")),
            }
        else:
            res = verify_case(case, args.endpoint, save_sheets_dir=args.save_sheets)
        results.append(res)
        exp_str = "PASS" if res["expected_pass"] else "REJECT"
        act_str = "ERR" if res["actual_pass"] is None else ("PASS" if res["actual_pass"] else "REJECT")
        ok_mark = "OK" if res["match"] else "FAIL"
        extra = ""
        if args.mode == "3way":
            extra = (
                f" [Y={'OK' if res['yolo_ok'] else 'NO'} "
                f"F={'OK' if res['flow_ok'] else 'NO'} "
                f"V={'OK' if res['vlm_ok'] else 'NO'}]"
            )
        print(
            f"[{ok_mark:4s}] {res['filename']} ({res['level']:3s}) "
            f"exp={exp_str:6s} got={act_str:6s} conf={res['confidence']:.2f} "
            f"lat={res['latency_ms']:6.0f}ms{extra} | {res['label']}"
        )
        print(f"       reason:   {res['reason_zh']}")

    total = len(results)
    matched = sum(1 for r in results if r["match"])
    pos_cases = [r for r in results if r["expected_pass"]]
    neg_cases = [r for r in results if not r["expected_pass"]]
    pos_ok = sum(1 for r in pos_cases if r["match"])
    neg_ok = sum(1 for r in neg_cases if r["match"])

    print(f"\n=== Offline Regression Summary ({args.mode}) ===")
    print(f"Overall Accuracy : {matched}/{total} ({(matched / max(1, total)) * 100:.1f}%)")
    print(f"MUST-PASS Recall : {pos_ok}/{len(pos_cases)}")
    print(f"MUST-REJECT Spec : {neg_ok}/{len(neg_cases)}")

    if args.json:
        print("\n" + json.dumps({
            "mode": args.mode,
            "overall_matched": matched,
            "overall_total": total,
            "pos_matched": pos_ok,
            "pos_total": len(pos_cases),
            "neg_matched": neg_ok,
            "neg_total": len(neg_cases),
            "results": results,
        }, ensure_ascii=False, indent=2))

    return 0 if matched == total else 1


if __name__ == "__main__":
    sys.exit(main())
