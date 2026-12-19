#!/usr/bin/env python3
"""Pure offline, 100% deterministic unit test suite for U1-U4.

Verifies without touching PS5 hardware or modifying Sources/:
  - U1: LockpickPrecisionController (Swift, compiled directly from VisionPreprocessor.swift)
  - U2: UnifiedS0FSMController climb-or-detour obstacle FSM (Swift, compiled directly from UnifiedS0FSMController.swift)
  - U3: UnifiedS0FSMController wanted evasion on-foot & driving (Swift, compiled directly from UnifiedS0FSMController.swift)
  - U4: local_d1/server.py _parse_pure_caption_json (Python, imported directly from local_d1/server.py)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SWIFT_ARCH = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "TwoLayerIntentArchitecture.swift"
SWIFT_UNIFIED = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "UnifiedS0FSMController.swift"
SWIFT_SPIN = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "SpinInPlaceDetector.swift"
SWIFT_VISION = ROOT / "Sources" / "PS5GeminiAgent" / "Native" / "VisionPreprocessor.swift"
SWIFT_RUNNER = Path(__file__).resolve().parent / "UnifiedS0FSMTestRunner.swift"
LOCAL_D1_VENV_PYTHON = ROOT / "local_d1" / ".venv" / "bin" / "python"


def _ensure_venv_if_needed() -> None:
    """Re-exec with local_d1/.venv/bin/python when current interpreter cannot import local_d1.server."""
    if os.environ.get("_UNIT_TESTER_REEXEC") == "1":
        return
    try:
        sys.path.insert(0, str(ROOT))
        import local_d1.server  # noqa: F401
    except Exception:
        if LOCAL_D1_VENV_PYTHON.exists() and Path(sys.executable).absolute() != LOCAL_D1_VENV_PYTHON.absolute():
            env = dict(os.environ)
            env["_UNIT_TESTER_REEXEC"] = "1"
            os.execve(str(LOCAL_D1_VENV_PYTHON), [str(LOCAL_D1_VENV_PYTHON), *sys.argv], env)
        raise


def run_swift_units() -> List[Dict[str, Any]]:
    """Compile and run UnifiedS0FSMTestRunner.swift directly against Sources/ Swift files."""
    for src in (SWIFT_UNIFIED, SWIFT_SPIN, SWIFT_VISION, SWIFT_RUNNER):
        if not src.exists():
            raise FileNotFoundError(f"Missing Swift source: {src}")

    with tempfile.TemporaryDirectory(prefix="unified_s0_fsm_tests_") as tmpdir:
        bin_path = Path(tmpdir) / "UnifiedS0FSMTestRunner"
        compile_cmd = [
            "swiftc",
            "-Onone",
            str(SWIFT_ARCH),
            str(SWIFT_UNIFIED),
            str(SWIFT_SPIN),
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
                    "group": "U1-U3",
                    "title": "編譯 Swift 單元測試執行檔（連結 UnifiedS0FSMController.swift + VisionPreprocessor.swift）",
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
                    "group": "U1-U3",
                    "title": "執行 Swift 單元測試執行檔",
                    "passed": False,
                    "detail": f"解析輸出失敗 ({exc}) rc={run.returncode} stdout={run.stdout[:300]!r} stderr={run.stderr[:300]!r}",
                }
            ]


def run_u4_python_units() -> List[Dict[str, Any]]:
    """Directly import and test _parse_pure_caption_json from local_d1/server.py."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from local_d1.server import _parse_pure_caption_json

    results: List[Dict[str, Any]] = []

    def run_case(cid: str, title: str, fn: Callable[[], Tuple[bool, str]]) -> None:
        ok, detail = fn()
        results.append(
            {
                "id": cid,
                "group": "U4",
                "title": title,
                "passed": ok,
                "detail": detail,
            }
        )

    def test_u4_1_gun_reticle_downgrade() -> Tuple[bool, str]:
        cases = [
            (
                "interact_prompt 誤標",
                json.dumps(
                    {
                        "observation": "主角站在紅磚人行道上手持手槍瞄準前方，畫面中央出現白色準心。",
                        "scene_state": "interact_prompt",
                        "center_prompt": "lockpick",
                    },
                    ensure_ascii=False,
                ),
            ),
            (
                "on_foot 誤帶 lockpick",
                json.dumps(
                    {
                        "observation": "角色在紅磚牆邊持手槍，中央只有準心沒有鎖環。",
                        "scene_state": "on_foot",
                        "center_prompt": "lockpick",
                    },
                    ensure_ascii=False,
                ),
            ),
            (
                "含 <think> 與 ```json 包裝",
                "<think>中心有小圓點</think>\n```json\n"
                + json.dumps(
                    {
                        "observation": "街角紅磚地面前主角舉著手槍，準心停在畫面正中央。",
                        "scene_state": "interact_prompt",
                        "center_prompt": "lockpick",
                    },
                    ensure_ascii=False,
                )
                + "\n```",
            ),
        ]
        failures: List[str] = []
        for label, raw in cases:
            out = _parse_pure_caption_json(raw)
            if not (
                out["scene_state"] == "on_foot"
                and out["center_prompt"] == "none"
                and out["targetBranch"] == "onFootCV"
                and out["activity"] == "roaming"
            ):
                failures.append(f"{label} -> {out}")
        if not failures:
            return (
                True,
                "3 組持槍紅磚準心誤帶 lockpick 測試全數降級為 scene_state='on_foot', center_prompt='none', targetBranch='onFootCV'",
            )
        return (False, "失敗：" + "; ".join(failures))

    def test_u4_2_fullscreen_map_keeps_menu() -> Tuple[bool, str]:
        cases = [
            (
                "純全螢幕地圖",
                json.dumps(
                    {
                        "observation": "目前畫面為遊戲全螢幕地圖介面，可移動游標設定導航點。",
                        "scene_state": "menu",
                        "center_prompt": "none",
                    },
                    ensure_ascii=False,
                ),
            ),
            (
                "含街道字眼的全螢幕地圖",
                json.dumps(
                    {
                        "observation": "這是全螢幕地圖畫面，顯示城市街道網格、停車場圖示與路線標記。",
                        "scene_state": "menu",
                        "center_prompt": "none",
                    },
                    ensure_ascii=False,
                ),
            ),
        ]
        failures: List[str] = []
        for label, raw in cases:
            out = _parse_pure_caption_json(raw)
            if not (
                out["scene_state"] == "menu"
                and out["center_prompt"] == "none"
                and out["targetBranch"] == "menuOCR"
                and out["activity"] == "menu"
            ):
                failures.append(f"{label} -> {out}")

        # Bonus self-consistency check: 3D street scene without menu keywords erroneously tagged menu -> on_foot
        false_menu_raw = json.dumps(
            {
                "observation": "主角站在街道旁的人行道上，左下角有小地圖，前方是停車場。",
                "scene_state": "menu",
                "center_prompt": "none",
            },
            ensure_ascii=False,
        )
        false_menu_out = _parse_pure_caption_json(false_menu_raw)
        if false_menu_out["scene_state"] != "on_foot":
            failures.append(f"假 menu 保護未觸發 -> {false_menu_out}")

        if not failures:
            return (
                True,
                "2 組全螢幕地圖文字（含同時出現「街道」字眼）皆保持 scene_state='menu', targetBranch='menuOCR'；純 3D 街道誤標 menu 亦正確修正為 on_foot",
            )
        return (False, "失敗：" + "; ".join(failures))

    def test_u4_3_true_lockpick_preserved() -> Tuple[bool, str]:
        cases = [
            (
                "標準真撬鎖環（含鎖芯與紅光）",
                json.dumps(
                    {
                        "observation": "畫面中央顯示車門鎖芯撬鎖環，鎖芯亮起強烈紅光，提示旋轉右搖桿解鎖。",
                        "scene_state": "interact_prompt",
                        "center_prompt": "lockpick",
                    },
                    ensure_ascii=False,
                ),
            ),
            (
                "背景帶紅磚街道但含鎖芯紅光",
                json.dumps(
                    {
                        "observation": "背景為街道與紅磚牆，畫面中央特寫鎖芯並閃爍紅光進行撬鎖。",
                        "scene_state": "interact_prompt",
                        "center_prompt": "lockpick",
                    },
                    ensure_ascii=False,
                ),
            ),
        ]
        failures: List[str] = []
        for label, raw in cases:
            out = _parse_pure_caption_json(raw)
            if not (
                out["scene_state"] == "interact_prompt"
                and out["center_prompt"] == "lockpick"
                and out["targetBranch"] == "qteReflex"
                and out["activity"] == "objective"
            ):
                failures.append(f"{label} -> {out}")
        if not failures:
            return (
                True,
                "2 組真撬鎖環文字（含「鎖芯」「紅光」，包含背景提及街道紅磚情境）皆保持 scene_state='interact_prompt', center_prompt='lockpick', targetBranch='qteReflex'",
            )
        return (False, "失敗：" + "; ".join(failures))

    run_case(
        "U4.1",
        "_parse_pure_caption_json 持槍紅磚準心誤帶 lockpick 自動降級為 on_foot + none",
        test_u4_1_gun_reticle_downgrade,
    )
    run_case(
        "U4.2",
        "_parse_pure_caption_json 全螢幕地圖文字保持 scene_state='menu'",
        test_u4_2_fullscreen_map_keeps_menu,
    )
    run_case(
        "U4.3",
        "_parse_pure_caption_json 真撬鎖環文字（含「鎖芯」「紅光」）保持 interact_prompt + lockpick",
        test_u4_3_true_lockpick_preserved,
    )
    return results


def main() -> int:
    _ensure_venv_if_needed()

    parser = argparse.ArgumentParser(description="Offline deterministic unit tests for U1-U4")
    parser.add_argument("--json", action="store_true", help="Output raw JSON results")
    args = parser.parse_args()

    all_results: List[Dict[str, Any]] = []
    all_results.extend(run_swift_units())
    all_results.extend(run_u4_python_units())

    passed_cnt = sum(1 for r in all_results if r["passed"])
    total_cnt = len(all_results)

    if args.json:
        print(
            json.dumps(
                {
                    "passed": passed_cnt,
                    "total": total_cnt,
                    "all_passed": passed_cnt == total_cnt,
                    "results": all_results,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print("=" * 76)
        print("PS5AIStudio 純離線確定性單元測試報告（U1–U4）")
        print("=" * 76)
        for r in all_results:
            tag = "PASS" if r["passed"] else "FAIL"
            mark = "✅" if r["passed"] else "❌"
            print(f"{mark} [{tag}] {r['id']} ({r['group']}) {r['title']}")
            print(f"    細節：{r['detail']}")
        print("-" * 76)
        overall = "ALL PASS" if passed_cnt == total_cnt else "FAILED"
        print(f"總計：{passed_cnt} / {total_cnt} 通過（{overall}）")
        print("=" * 76)

    return 0 if passed_cnt == total_cnt else 1


if __name__ == "__main__":
    raise SystemExit(main())
