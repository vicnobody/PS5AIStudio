#!/usr/bin/env python3
"""Pure offline, 100% deterministic unit test suite for SpinInPlaceDetector & Driving/Survival FSM (S1-S7).

Compiles and links directly against production Swift sources without modifying Sources/ or touching PS5 hardware:
  - Sources/PS5GeminiAgent/Native/SpinInPlaceDetector.swift
  - Sources/PS5GeminiAgent/Native/UnifiedS0FSMController.swift
  - Sources/PS5GeminiAgent/Native/VisionPreprocessor.swift
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
SWIFT_ARCH = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "TwoLayerIntentArchitecture.swift"
SWIFT_SPIN = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "SpinInPlaceDetector.swift"
SWIFT_UNIFIED = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "UnifiedS0FSMController.swift"
SWIFT_VISION = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "VisionPreprocessor.swift"
SWIFT_RUNNER = Path(__file__).resolve().parent / "SpinAndDrivingTestRunner.swift"


def run_swift_suite() -> List[Dict[str, Any]]:
    for src in (SWIFT_SPIN, SWIFT_UNIFIED, SWIFT_VISION, SWIFT_RUNNER):
        if not src.exists():
            raise FileNotFoundError(f"Missing Swift source: {src}")

    with tempfile.TemporaryDirectory(prefix="spin_and_driving_tests_") as tmpdir:
        bin_path = Path(tmpdir) / "SpinAndDrivingTestRunner"
        compile_cmd = [
            "swiftc",
            "-Onone",
            str(SWIFT_ARCH),
            str(SWIFT_SPIN),
            str(SWIFT_UNIFIED),
            str(SWIFT_VISION),
            str(SWIFT_RUNNER),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            return [
                {
                    "id": "SWIFT_BUILD",
                    "group": "S1-S7",
                    "title": "編譯 Swift 單元測試執行檔（連結 SpinInPlaceDetector + UnifiedS0FSMController + VisionPreprocessor）",
                    "passed": False,
                    "detail": f"swiftc 失敗 (rc={comp.returncode}): {(comp.stderr or comp.stdout).strip()[:600]}",
                }
            ]

        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        try:
            parsed = json.loads(run.stdout)
            if not isinstance(parsed, list):
                raise ValueError("Swift runner output is not a JSON list")
            return parsed
        except Exception as exc:
            return [
                {
                    "id": "SWIFT_RUN",
                    "group": "S1-S7",
                    "title": "執行 SpinAndDrivingTestRunner",
                    "passed": False,
                    "detail": f"解析輸出失敗 ({exc}) rc={run.returncode} stdout={run.stdout[:300]!r} stderr={run.stderr[:300]!r}",
                }
            ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline deterministic unit tests for SpinInPlaceDetector & Driving/Survival FSM (S1-S7)")
    parser.add_argument("--json", action="store_true", help="Output raw JSON results")
    args = parser.parse_args()

    results = run_swift_suite()
    passed_cnt = sum(1 for r in results if r["passed"])
    total_cnt = len(results)

    if args.json:
        print(
            json.dumps(
                {
                    "passed": passed_cnt,
                    "total": total_cnt,
                    "all_passed": passed_cnt == total_cnt,
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print("=" * 78)
        print("PS5AIStudio 純離線確定性單元測試報告（S1–S7 原地打轉／生存逃離／安全駕車）")
        print("=" * 78)
        for r in results:
            tag = "PASS" if r["passed"] else "FAIL"
            mark = "✅" if r["passed"] else "❌"
            print(f"{mark} [{tag}] {r['id']} ({r['group']}) {r['title']}")
            print(f"    細節：{r['detail']}")
        print("-" * 78)
        overall = "ALL PASS" if passed_cnt == total_cnt else "FAILED"
        print(f"總計：{passed_cnt} / {total_cnt} 通過（{overall}）")
        print("=" * 78)

    return 0 if passed_cnt == total_cnt else 1


if __name__ == "__main__":
    raise SystemExit(main())
