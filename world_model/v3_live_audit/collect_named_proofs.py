#!/usr/bin/env python3
"""
PS5 AI Studio — Named MP4 Proof Collector (`YYYYMMDD_HHMM_<meaning>.mp4`)
==========================================================================
Collects verified native Swift clips from `world_model/v3_live_audit/clips_native/`
into `world_model/v3_live_audit/proofs_named/` using the user-requested timestamp
naming convention: `YYYYMMDD_HHMM_<meaning>.mp4` (hardlinked when on the same
filesystem to avoid duplicating disk space, with automatic `shutil.copy2` fallback).

Also ensures a sibling `YYYYMMDD_HHMM_<meaning>.mp4` exists next to `clip.mp4`
inside each source folder, and writes `proofs_named/index.json`.

Usage:
  python3 world_model/v3_live_audit/collect_named_proofs.py --self-test
  python3 world_model/v3_live_audit/collect_named_proofs.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
DEFAULT_CLIPS_DIR = PROJECT_ROOT / "world_model" / "v3_live_audit" / "clips_native"
DEFAULT_OUT_DIR = PROJECT_ROOT / "world_model" / "v3_live_audit" / "proofs_named"

# Curated verified audited proof clips -> crisp human-readable <meaning> slugs
CURATED_MEANINGS: Dict[str, Tuple[str, str]] = {
    "20261224_192415_step1_native_recorder_smoke": ("step1_native_0hud_recorder_smoke", "PASS (#20)"),
    "20261224_214020_step2_steal_coupe_patched_native": ("step2_daylight_lockpick_steal_vstr", "PASS (#40)"),
    "20261224_224535_step3_opt_a_toggle_ab_native_ON_pos": ("step3_samesave_slot2_opt_a_ON", "PASS (#53)"),
    "20261224_224628_step3_opt_a_toggle_ab_native_OFF_neg": ("step3_samesave_slot2_opt_a_OFF", "PASS (#53)"),
    "20261224_231611_step3_verified_moving_ON_pos": ("step3_moving_drive_30fps_opt_a_ON", "PASS (#61)"),
    "20261224_231624_step3_verified_moving_OFF_neg": ("step3_moving_drive_30fps_opt_a_OFF", "PASS (#61)"),
    "20261224_232537_step4_e2e_blacksuv_steal_and_drive_30fps": ("step4_pure_red_lockpick_black_suv_30fps", "PASS (#68)"),
    "20261224_234432_step4_white_pfister_steal_and_sell_full20s_30fps": ("step4_full20s_moving_drive_30fps", "PASS (#70)"),
    "20261224_235736_trial04_gwagon_steal_and_drive_patched84": ("trial04_gwagon_breakwindow_randy_rk_ignition_drive", "HIGH+++ (#86)"),
    "20261225_000615_trial05_night_street_patched87_steal_and_sell": ("trial05_night_scan_carjack_rangerover", "HIGH (#90)"),
    "20261225_002544_trial09a_white_sedan_break_window_and_ignition": ("trial09a_white_sedan_breakwindow_inplace_ignition_drive", "HIGH+++ (#104)"),
}


def build_named_mp4_name(folder_name: str, meaning_override: str = "") -> str:
    m = re.match(r"^(\d{8})_(\d{4})\d{2}_(.+)$", folder_name)
    if m:
        stamp = f"{m.group(1)}_{m.group(2)}"
        raw = meaning_override.strip() or m.group(3)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        raw = meaning_override.strip() or folder_name or "clip"
    meaning = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw).strip("_")[:64] or "clip"
    return f"{stamp}_{meaning}.mp4"


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def collect_named_proofs(
    clips_dir: Path = DEFAULT_CLIPS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    include_all: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []

    if clips_dir.exists():
        for cdir in sorted(p for p in clips_dir.iterdir() if p.is_dir()):
            src_mp4 = cdir / "clip.mp4"
            if not src_mp4.exists():
                continue
            curated = CURATED_MEANINGS.get(cdir.name)
            if not curated and not include_all:
                # Also auto-include any new Pay 'n' Spray / sell_car proof clip automatically!
                lower_name = cdir.name.lower()
                if not any(tok in lower_name for tok in ("sell", "paynspray", "pns", "randy", "rk", "trial1")):
                    continue
                meaning, verdict = "", "live_recorded"
            else:
                meaning, verdict = curated if curated else ("", "live_recorded")

            named_file = build_named_mp4_name(cdir.name, meaning_override=meaning)
            dst_proof = out_dir / named_file
            _link_or_copy(src_mp4, dst_proof)
            # Also ensure sibling named MP4 next to clip.mp4
            _link_or_copy(src_mp4, cdir / named_file)

            meta_path = cdir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            entries.append({
                "namedFile": named_file,
                "proofPath": str(dst_proof),
                "sourceClipId": cdir.name,
                "sourceMp4": str(src_mp4),
                "verdict": verdict,
                "fps": int(meta.get("fps", 0) or 0),
                "frameCount": int(meta.get("frameCount", 0) or 0),
                "durationSec": float(meta.get("durationSec", 0.0) or 0.0),
                "divergenceFrames": int(meta.get("divergenceFrames", 0) or 0),
            })

    index = {
        "ok": True,
        "namingConvention": "YYYYMMDD_HHMM_<meaning>.mp4",
        "proofsDir": str(out_dir),
        "count": len(entries),
        "proofs": entries,
        "updatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return index


def run_self_test() -> int:
    assert build_named_mp4_name("20261225_002544_trial09a_white_sedan_break_window_and_ignition") == (
        "20261225_0025_trial09a_white_sedan_break_window_and_ignition.mp4"
    )
    assert build_named_mp4_name("20261224_231611_step3_verified_moving_ON_pos", "step3_moving_drive_30fps_opt_a_ON") == (
        "20261224_2316_step3_moving_drive_30fps_opt_a_ON.mp4"
    )
    with tempfile.TemporaryDirectory(prefix="v3_proofs_named_test_") as tmp:
        t = Path(tmp)
        cdir = t / "clips_native" / "20261225_002544_trial09a_white_sedan_break_window_and_ignition"
        cdir.mkdir(parents=True)
        (cdir / "clip.mp4").write_bytes(b"mp4-bytes")
        (cdir / "meta.json").write_text(json.dumps({"fps": 30, "frameCount": 540, "durationSec": 18.0}), encoding="utf-8")
        res = collect_named_proofs(clips_dir=t / "clips_native", out_dir=t / "proofs_named")
        assert res["ok"] is True and res["count"] == 1
        expected = "20261225_0025_trial09a_white_sedan_breakwindow_inplace_ignition_drive.mp4"
        assert res["proofs"][0]["namedFile"] == expected
        assert (t / "proofs_named" / expected).exists()
        assert (cdir / expected).exists()
    print("COLLECT_NAMED_PROOFS_SELF_TEST_PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect verified MP4 proofs as YYYYMMDD_HHMM_<meaning>.mp4")
    ap.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--all", action="store_true", help="Include every clip in clips_native/")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    res = collect_named_proofs(clips_dir=args.clips_dir, out_dir=args.out_dir, include_all=args.all)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
