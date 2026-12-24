#!/usr/bin/env python3
"""
PS5 AI Studio — Native Clip Hard-Example & Training Patch Exporter (v3.2 / de0591a-aligned)
===========================================================================================
Scans `world_model/v3_live_audit/clips_native/*/telemetry.jsonl` (+ sibling `meta.json`
and `clip.mp4`) and packages high-value live frames into a next-round training patch
aligned with `origin/main` commit `de0591a`:

Categories:
  - Category A (`dagger_divergence`)  : `divergenceDetected == True` and `fsmTag` starts with `pos:`
                                        (JS rule corrected raw V3 neural output).
  - Category B (`s1_flicker_anomaly`) : brief `on_foot` flicker sandwiched between `in_vehicle`
                                        segments at low motion (e.g. stationary in-car S1 drop).
  - Category C (`qte_live_samples`)   : `lockpick_*`, `steal_break_window*`, `steal_k3_hotwire`,
                                        `qte_mash_*`, `qte_hold_*` QTE frames.
  - Category D (`neg_shadow_baseline`): `neg:*` frames from A/B OFF / shadow runs for paired
                                        positive/negative mining.

Emits:
  - `<output-dir>/next_round_hard_examples.jsonl` (with `de0591a` fields: `qte_cls_hint`,
    `s0_act16_ml`, `s0_act16_fsm`, `drop_frame_mask: 0`; strictly `verified: false`).
  - `<output-dir>/export_summary.json`
  - Optional `<output-dir>/frames/<category>/*.jpg` when `--extract-jpegs` is passed.

NOTE: Never modifies `world_model/v3_hard_examples/labels.jsonl`.

Examples:
  python3 world_model/v3_live_audit/export_hard_examples.py --self-test
  python3 world_model/v3_live_audit/export_hard_examples.py \
      --output-dir world_model/v3_live_audit/training_export_v32_patch
  python3 world_model/v3_live_audit/export_hard_examples.py \
      --output-dir world_model/v3_live_audit/training_export_v32_patch --extract-jpegs
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
DEFAULT_CLIPS_NATIVE_DIR = PROJECT_ROOT / "world_model" / "v3_live_audit" / "clips_native"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "world_model" / "v3_live_audit" / "training_export_v32_patch"
DEFAULT_EXCLUDE_FILE = PROJECT_ROOT / "world_model" / "v3_live_audit" / "training_exclude_clips.json"

# Exact de0591a / gcp_v31_clean_125k_labels.py canonical 16-dim act16 button channel map:
# [0:lx, 1:ly, 2:rx, 3:ry, 4:r2, 5:l2,
#  6:cross, 7:circle, 8:square, 9:triangle,
#  10:r1, 11:l1, 12:dpad_up, 13:dpad_down, 14:dpad_left, 15:dpad_right]
ACT16_BUTTON_INDEX: Dict[str, int] = {
    "cross": 6,
    "x": 6,
    "circle": 7,
    "o": 7,
    "square": 8,
    "triangle": 9,
    "r1": 10,
    "l1": 11,
    "dpad_up": 12,
    "up": 12,
    "dpad_down": 13,
    "down": 13,
    "dpad_left": 14,
    "left": 14,
    "dpad_right": 15,
    "right": 15,
}

# Exact de0591a QTE class IDs (matches render_v3_offline_driving_hud.py QTE_NAMES):
# 0: none, 1: door, 2: hotwire, 3: confirm
QTE_CLASS_NAMES = ["none", "door", "hotwire", "confirm"]

CATEGORY_DAGGER = "dagger_divergence"
CATEGORY_S1_FLICKER = "s1_flicker_anomaly"
CATEGORY_QTE = "qte_live_samples"
CATEGORY_NEG_SHADOW = "neg_shadow_baseline"
ALL_CATEGORIES = [
    CATEGORY_DAGGER,
    CATEGORY_S1_FLICKER,
    CATEGORY_QTE,
    CATEGORY_NEG_SHADOW,
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def resolve_named_mp4(clip_dir: Path, meta: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """
    Resolve `YYYYMMDD_HHMM_<meaning>.mp4` filename and sibling path inside `clip_dir`.
    Reuses any existing sibling `YYYYMMDD_HHMM_*.mp4` if present, otherwise builds the
    canonical `YYYYMMDD_HHMM_<meaning>.mp4` name and creates a hardlink (or copy) if `clip.mp4` exists.
    Returns `(named_mp4_name, named_mp4_path)` (path is "" when `clip.mp4` is absent).
    """
    existing = sorted(
        p for p in clip_dir.glob("*.mp4")
        if re.match(r"^\d{8}_\d{4}_.+\.mp4$", p.name)
    )
    if existing:
        return existing[0].name, str(existing[0])

    folder_name = clip_dir.name
    label = str((meta or {}).get("label") or "").strip()
    m = re.match(r"^(\d{8})_(\d{4})\d{2}_(.+)$", folder_name)
    if m:
        stamp = f"{m.group(1)}_{m.group(2)}"
        raw_meaning = label or m.group(3)
    else:
        created_iso = str((meta or {}).get("createdAtISO") or "")
        digits = re.sub(r"[^0-9]", "", created_iso)
        stamp = f"{digits[:8]}_{digits[8:12]}" if len(digits) >= 12 else datetime.now().strftime("%Y%m%d_%H%M")
        raw_meaning = label or folder_name or "clip"
    meaning = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw_meaning).strip("_")[:64] or "clip"
    named_name = f"{stamp}_{meaning}.mp4"

    raw_mp4 = clip_dir / "clip.mp4"
    if not raw_mp4.exists() or not raw_mp4.is_file():
        return named_name, ""
    dst = clip_dir / named_name
    if not dst.exists():
        try:
            os.link(raw_mp4, dst)
        except OSError:
            shutil.copy2(raw_mp4, dst)
    return named_name, str(dst)


def action_snapshot_to_act16(act: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    """Convert native V3ClipActionSnapshot dict into canonical de0591a 16-float s0_act16 vector."""
    if not isinstance(act, dict):
        return None
    vec = [0.0] * 16
    vec[0] = round(_clamp(float(act.get("lx", 0.0) or 0.0), -1.0, 1.0), 4)
    vec[1] = round(_clamp(float(act.get("ly", 0.0) or 0.0), -1.0, 1.0), 4)
    vec[2] = round(_clamp(float(act.get("rx", 0.0) or 0.0), -1.0, 1.0), 4)
    vec[3] = round(_clamp(float(act.get("ry", 0.0) or 0.0), -1.0, 1.0), 4)
    vec[4] = round(_clamp(float(act.get("r2", 0.0) or 0.0), 0.0, 1.0), 4)
    vec[5] = round(_clamp(float(act.get("l2", 0.0) or 0.0), 0.0, 1.0), 4)
    buttons = act.get("buttons") or []
    if isinstance(buttons, list):
        for btn in buttons:
            key = str(btn).strip().lower()
            idx = ACT16_BUTTON_INDEX.get(key)
            if idx is not None:
                vec[idx] = 1.0
    return vec


def strip_tag_prefix(tag: str) -> str:
    t = str(tag or "").strip()
    if t.startswith("pos:"):
        return t[4:]
    if t.startswith("neg:"):
        return t[4:]
    return t


def is_qte_tag(fsm_tag: str) -> bool:
    clean = strip_tag_prefix(fsm_tag)
    if not clean:
        return False
    return (
        clean.startswith("lockpick_")
        or clean.startswith("steal_break_window")
        or clean.startswith("steal_cancel_lockpick")
        or clean == "steal_k3_hotwire"
        or clean == "hotwire_k3"
        or clean.startswith("qte_mash_")
        or clean.startswith("qte_hold_")
    )


def infer_qte_cls_hint(fsm_tag: str) -> int:
    """
    Map FSM tag to de0591a unified `qte_cls` integer hint:
      0 = none, 1 = door (lockpick / break window / QTE prompt), 2 = hotwire, 3 = confirm (menu).
    """
    clean = strip_tag_prefix(fsm_tag)
    if not clean:
        return 0
    if "hotwire" in clean:
        return 2
    if (
        clean.startswith("lockpick_")
        or clean.startswith("steal_break_window")
        or clean.startswith("steal_cancel_lockpick")
        or clean.startswith("steal_hold_tri")
        or clean.startswith("qte_mash_")
        or clean.startswith("qte_hold_")
    ):
        return 1
    if clean.startswith("sell_menu_confirm") or clean.startswith("sell_menu_nav"):
        return 3
    return 0


def detect_s1_flicker_indices(
    rows: List[Dict[str, Any]],
    max_run_sec: float = 6.0,
    max_mean_motion: float = 2.5,
) -> Set[int]:
    """
    Identify indices of brief `on_foot` runs strictly sandwiched between `in_vehicle` segments
    while vehicle is stationary/low-motion (e.g. `20261224_214020` f=191..230).
    """
    n = len(rows)
    flicker: Set[int] = set()
    i = 0
    while i < n:
        if str(rows[i].get("s1State", "")) != "on_foot":
            i += 1
            continue
        start = i
        while i < n and str(rows[i].get("s1State", "")) == "on_foot":
            i += 1
        end = i  # exclusive

        has_in_veh_before = start > 0 and str(rows[start - 1].get("s1State", "")) == "in_vehicle"
        has_in_veh_after = end < n and str(rows[end].get("s1State", "")) == "in_vehicle"
        if not (has_in_veh_before and has_in_veh_after):
            continue

        t_start = float(rows[start].get("tSec", 0.0) or 0.0)
        t_end = float(rows[end - 1].get("tSec", t_start) or t_start)
        run_sec = max(0.0, t_end - t_start)
        motions = [float(rows[k].get("motionEma", 0.0) or 0.0) for k in range(start, end)]
        mean_motion = sum(motions) / max(1, len(motions))

        if run_sec <= max_run_sec and mean_motion <= max_mean_motion:
            for k in range(start, end):
                flicker.add(k)
    return flicker


def load_clip_telemetry(clip_dir: Path) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    tel_path = clip_dir / "telemetry.jsonl"
    if not tel_path.exists():
        return None, []
    meta_path = clip_dir / "meta.json"
    meta: Optional[Dict[str, Any]] = None
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None

    rows: List[Dict[str, Any]] = []
    for line in tel_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return meta, rows


def classify_clip_rows(
    clip_dir: Path,
    meta: Optional[Dict[str, Any]],
    rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    clip_id = clip_dir.name
    mp4_path = clip_dir / "clip.mp4"
    named_mp4_name, named_mp4_path = resolve_named_mp4(clip_dir, meta)
    tel_path = clip_dir / "telemetry.jsonl"
    sample_mode = str((meta or {}).get("sampleMode", "audit"))
    fps = int((meta or {}).get("fps", 0) or 0)

    has_any_in_vehicle = any(str(r.get("s1State", "")) == "in_vehicle" for r in rows)
    flicker_indices = detect_s1_flicker_indices(rows)
    exported: List[Dict[str, Any]] = []
    skipped_on_foot_only = 0

    for idx, row in enumerate(rows):
        fsm_tag = str(row.get("fsmTag", "") or "")
        divergence = bool(row.get("divergenceDetected", False))
        s1_state = str(row.get("s1State", "unknown") or "unknown")
        clean_tag = strip_tag_prefix(fsm_tag)

        matched: List[str] = []
        if idx in flicker_indices:
            matched.append(CATEGORY_S1_FLICKER)
        if is_qte_tag(fsm_tag):
            # Hygiene (Trial #1): do NOT pollute positive QTE/hotwire datasets with air-stealing
            # on 100% on_foot sidewalk clips (where s1 never reached in_vehicle and no real lockpick ring matched).
            is_air_steal_qte = (not has_any_in_vehicle) and (
                clean_tag in ("steal_k3_hotwire", "hotwire_k3", "lockpick_wait_ring")
                or clean_tag.startswith("steal_break_window")
            )
            if is_air_steal_qte:
                skipped_on_foot_only += 1
            else:
                matched.append(CATEGORY_QTE)
        if divergence and fsm_tag.startswith("pos:"):
            # Hygiene (Trial #1): exclude 100% on_foot-only clips from Category A DAgger positives
            if has_any_in_vehicle:
                matched.append(CATEGORY_DAGGER)
            else:
                skipped_on_foot_only += 1
        if fsm_tag.startswith("neg:"):
            matched.append(CATEGORY_NEG_SHADOW)

        if not matched:
            continue

        # Primary category priority:
        # 1) s1_flicker_anomaly (highest perception bug priority)
        # 2) qte_live_samples (dedicated QTE bucket including pos:steal_k3_hotwire)
        # 3) dagger_divergence (pos:* driving/policy corrections)
        # 4) neg_shadow_baseline (neg:* paired baseline frames)
        primary = matched[0]
        ml_act = row.get("mlAct") if isinstance(row.get("mlAct"), dict) else {}
        fsm_act = row.get("fsmAction") if isinstance(row.get("fsmAction"), dict) else None
        applied_act = row.get("appliedAction") if isinstance(row.get("appliedAction"), dict) else None

        rec: Dict[str, Any] = {
            "clipId": clip_id,
            "clipDir": str(clip_dir),
            "mp4Path": str(mp4_path) if mp4_path.exists() else str((meta or {}).get("clipPath", "")),
            "namedMp4Name": named_mp4_name,
            "namedMp4Path": named_mp4_path,
            "telemetryPath": str(tel_path),
            "sampleMode": sample_mode,
            "fps": fps,
            "frameIdx": int(row.get("frameIdx", idx)),
            "tSec": float(row.get("tSec", 0.0) or 0.0),
            "s1State": s1_state,
            "motionEma": float(row.get("motionEma", 0.0) or 0.0),
            "upperHoodLCR": row.get("upperHoodLCR") or [],
            "rawFrameDiff": float(row.get("rawFrameDiff", 0.0) or 0.0),
            "actConf": float(row.get("actConf", 1.0) if row.get("actConf") is not None else 1.0),
            "rawActConf": float(row.get("rawActConf", 1.0) if row.get("rawActConf") is not None else 1.0),
            "oodConf": float(row.get("oodConf", 1.0) if row.get("oodConf") is not None else 1.0),
            "rawNeuralRiskProb": float(row.get("rawNeuralRiskProb", 0.0) or 0.0),
            "fsmActive": bool(row.get("fsmActive", False)),
            "fsmDryRun": bool(row.get("fsmDryRun", False)),
            "fsmTag": fsm_tag,
            "mlAct": ml_act,
            "fsmAction": fsm_act,
            "appliedAction": applied_act,
            "divergenceDetected": divergence,
            "sampleCategory": primary,
            "matchedCategories": matched,
            # de0591a-compatible training hint fields
            "qte_cls_hint": infer_qte_cls_hint(fsm_tag),
            "qte_cls_name": QTE_CLASS_NAMES[infer_qte_cls_hint(fsm_tag)],
            "s0_act16_ml": action_snapshot_to_act16(ml_act),
            "s0_act16_fsm": action_snapshot_to_act16(fsm_act),
            "drop_frame_mask": 0,
            "groundTruthS1Hint": "in_vehicle" if primary == CATEGORY_S1_FLICKER else None,
            "verified": False,
            "reviewStatus": "pending_review",
            "jpegPath": None,
        }
        exported.append(rec)

    return exported, skipped_on_foot_only


def extract_representative_jpegs(
    records: List[Dict[str, Any]],
    output_dir: Path,
    max_per_category: int = 12,
) -> int:
    """Use ffmpeg to extract evenly spaced representative keyframes per category into <output-dir>/frames/."""
    by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ALL_CATEGORIES}
    for r in records:
        cat = r["sampleCategory"]
        if cat in by_cat and r.get("mp4Path") and Path(r["mp4Path"]).exists():
            by_cat[cat].append(r)

    extracted = 0
    for cat, items in by_cat.items():
        if not items:
            continue
        limit = max(1, int(max_per_category))
        if len(items) <= limit:
            chosen = items
        else:
            step = (len(items) - 1) / float(limit - 1)
            chosen = [items[int(round(k * step))] for k in range(limit)]

        cat_dir = output_dir / "frames" / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        for rec in chosen:
            mp4 = Path(rec["mp4Path"])
            t_sec = max(0.0, float(rec["tSec"]))
            out_jpg = cat_dir / f"{rec['clipId']}_f{int(rec['frameIdx']):04d}.jpg"
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-ss", f"{t_sec:.3f}",
                    "-i", str(mp4),
                    "-frames:v", "1",
                    "-q:v", "2",
                    str(out_jpg),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 0:
                rec["jpegPath"] = str(out_jpg.relative_to(output_dir))
                extracted += 1
    return extracted


def load_excluded_clip_ids(exclude_file: Optional[Path] = DEFAULT_EXCLUDE_FILE) -> Dict[str, str]:
    """Load audited poisoned/quarantined clip IDs (e.g. anti-theft self-driving EV clips) -> reason."""
    if exclude_file is None or not exclude_file.exists():
        return {}
    try:
        raw = json.loads(exclude_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[str, str] = {}
    if isinstance(raw, dict):
        items = raw.get("excludedClips")
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and entry.get("clipId"):
                    out[str(entry["clipId"])] = str(entry.get("reason") or "excluded")
                elif isinstance(entry, str) and entry.strip():
                    out[entry.strip()] = "excluded"
        elif isinstance(items, dict):
            for k, v in items.items():
                out[str(k)] = str(v)
    return out


def export_hard_examples(
    clips_dir: Path = DEFAULT_CLIPS_NATIVE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    extract_jpegs: bool = False,
    max_jpegs_per_category: int = 12,
    exclude_file: Optional[Path] = DEFAULT_EXCLUDE_FILE,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_dirs = sorted(
        p for p in clips_dir.iterdir() if p.is_dir() and (p / "telemetry.jsonl").exists()
    ) if clips_dir.exists() else []
    excluded_map = load_excluded_clip_ids(exclude_file)

    all_records: List[Dict[str, Any]] = []
    category_counts: Dict[str, int] = {c: 0 for c in ALL_CATEGORIES}
    matched_category_counts: Dict[str, int] = {c: 0 for c in ALL_CATEGORIES}
    clip_summaries: List[Dict[str, Any]] = []
    excluded_clips_skipped: List[Dict[str, str]] = []
    total_frames_scanned = 0
    total_skipped_on_foot_only = 0

    for cdir in clip_dirs:
        meta, rows = load_clip_telemetry(cdir)
        excl_reason = excluded_map.get(cdir.name) or (
            str((meta or {}).get("excludeReason") or "meta.excludeFromTraining")
            if (meta or {}).get("excludeFromTraining")
            else ""
        )
        if excl_reason:
            excluded_clips_skipped.append({"clipId": cdir.name, "reason": excl_reason})
            continue
        total_frames_scanned += len(rows)
        exported, skipped_air = classify_clip_rows(cdir, meta, rows)
        total_skipped_on_foot_only += skipped_air

        per_clip_cats: Dict[str, int] = {c: 0 for c in ALL_CATEGORIES}
        for rec in exported:
            primary = rec["sampleCategory"]
            category_counts[primary] = category_counts.get(primary, 0) + 1
            per_clip_cats[primary] = per_clip_cats.get(primary, 0) + 1
            for m in rec["matchedCategories"]:
                matched_category_counts[m] = matched_category_counts.get(m, 0) + 1
        all_records.extend(exported)

        named_mp4_name, named_mp4_path = resolve_named_mp4(cdir, meta)
        clip_summaries.append({
            "clipId": cdir.name,
            "namedMp4Name": named_mp4_name,
            "namedMp4Path": named_mp4_path,
            "framesScanned": len(rows),
            "framesExported": len(exported),
            "fps": int((meta or {}).get("fps", 0) or 0),
            "sampleMode": str((meta or {}).get("sampleMode", "audit")),
            "categoryCounts": per_clip_cats,
        })

    jpegs_extracted = 0
    if extract_jpegs and all_records:
        jpegs_extracted = extract_representative_jpegs(
            all_records,
            output_dir=output_dir,
            max_per_category=max_jpegs_per_category,
        )

    jsonl_path = output_dir / "next_round_hard_examples.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary: Dict[str, Any] = {
        "ok": True,
        "schemaVersion": "v32_patch_de0591a",
        "sourceClipsDir": str(clips_dir),
        "outputDir": str(output_dir),
        "jsonlPath": str(jsonl_path),
        "clipsScanned": len(clip_dirs) - len(excluded_clips_skipped),
        "excludedClipsSkipped": excluded_clips_skipped,
        "totalFramesScanned": total_frames_scanned,
        "totalFramesExported": len(all_records),
        "skippedOnFootOnlyPositives": total_skipped_on_foot_only,
        "categoryCounts": category_counts,
        "matchedCategoryCounts": matched_category_counts,
        "jpegsExtracted": jpegs_extracted,
        "clips": clip_summaries,
        "createdAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    summary_path = output_dir / "export_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary["summaryPath"] = str(summary_path)
    return summary


def run_self_test() -> int:
    # 1. Verify act16 channel mapping matches de0591a canonical 16-dim order
    act_vec = action_snapshot_to_act16({
        "lx": -0.5, "ly": -0.65, "rx": 0.38, "ry": 0.1, "r2": 0.75, "l2": 0.25,
        "buttons": ["cross", "circle", "square", "triangle", "r1", "l1", "dpad_up", "dpad_down", "dpad_left", "dpad_right"],
    })
    assert act_vec is not None and len(act_vec) == 16
    assert act_vec[:6] == [-0.5, -0.65, 0.38, 0.1, 0.75, 0.25]
    assert act_vec[6:] == [1.0] * 10
    assert action_snapshot_to_act16(None) is None

    # 2. Verify QTE class hints
    assert infer_qte_cls_hint("lockpick_sweep") == 1
    assert infer_qte_cls_hint("steal_break_window") == 1
    assert infer_qte_cls_hint("pos:steal_k3_hotwire") == 2
    assert infer_qte_cls_hint("pos:sell_menu_confirm") == 3
    assert infer_qte_cls_hint("pos:upper_hood_brake") == 0

    # 3. End-to-end synthetic clips_native export covering all 4 categories (A/B/C/D)
    with tempfile.TemporaryDirectory(prefix="v32_hard_export_selftest_") as tmp:
        tmp_path = Path(tmp)
        clips_root = tmp_path / "clips_native"
        out_root = tmp_path / "export_out"

        # Clip 1: QTE + in_vehicle + sandwiched S1 on_foot flicker + dagger_divergence
        c1 = clips_root / "20261224_220000_synth_pos"
        c1.mkdir(parents=True)
        rows1 = [
            # f=0: QTE lockpick_sweep (Category C)
            {
                "frameIdx": 0, "tSec": 0.0, "s1State": "on_foot", "motionEma": 0.3,
                "upperHoodLCR": [0.7, 0.7, 0.7], "rawFrameDiff": 1.2,
                "actConf": 0.8, "rawActConf": 0.8, "oodConf": 0.9, "rawNeuralRiskProb": 0.05,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "lockpick_sweep",
                "fsmAction": {"lx": 0, "ly": 0, "rx": 1.0, "ry": 0.0, "r2": 0, "l2": 0, "buttons": [], "tag": "lockpick_sweep"},
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 1.0, "ry": 0.0, "r2": 0, "l2": 0, "buttons": [], "tag": "lockpick_sweep"},
                "divergenceDetected": True,
            },
            # f=1: QTE steal_break_window (Category C)
            {
                "frameIdx": 1, "tSec": 0.1, "s1State": "on_foot", "motionEma": 0.4,
                "upperHoodLCR": [0.7, 0.7, 0.7], "rawFrameDiff": 1.5,
                "actConf": 0.8, "rawActConf": 0.8, "oodConf": 0.9, "rawNeuralRiskProb": 0.05,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "steal_break_window",
                "fsmAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": ["square"], "tag": "steal_break_window"},
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": ["square"], "tag": "steal_break_window"},
                "divergenceDetected": True,
            },
            # f=2: QTE pos:steal_k3_hotwire (Category C, also matched dagger_divergence)
            {
                "frameIdx": 2, "tSec": 0.2, "s1State": "on_foot", "motionEma": 0.5,
                "upperHoodLCR": [0.7, 0.7, 0.7], "rawFrameDiff": 1.5,
                "actConf": 0.8, "rawActConf": 0.8, "oodConf": 0.9, "rawNeuralRiskProb": 0.05,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "pos:steal_k3_hotwire",
                "fsmAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.75, "l2": 0, "buttons": ["circle"], "tag": "pos:steal_k3_hotwire"},
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.75, "l2": 0, "buttons": ["circle"], "tag": "pos:steal_k3_hotwire"},
                "divergenceDetected": True,
            },
            # f=3: in_vehicle + DAgger divergence pos:upper_hood_brake (Category A)
            {
                "frameIdx": 3, "tSec": 0.3, "s1State": "in_vehicle", "motionEma": 4.2,
                "upperHoodLCR": [0.2, 0.12, 0.7], "rawFrameDiff": 7.5,
                "actConf": 0.85, "rawActConf": 0.85, "oodConf": 0.8, "rawNeuralRiskProb": 0.72,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "pos:upper_hood_brake",
                "fsmAction": {"lx": 0.72, "ly": 0, "rx": 0, "ry": 0, "r2": 0.0, "l2": 0.84, "buttons": [], "tag": "pos:upper_hood_brake"},
                "mlAct": {"lx": 0.0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.70, "l2": 0.0, "buttons": [], "tag": "neural"},
                "appliedAction": {"lx": 0.72, "ly": 0, "rx": 0, "ry": 0, "r2": 0.0, "l2": 0.84, "buttons": [], "tag": "pos:upper_hood_brake"},
                "divergenceDetected": True,
            },
            # f=4, f=5: brief low-motion on_foot flicker sandwiched between in_vehicle (Category B)
            {
                "frameIdx": 4, "tSec": 0.4, "s1State": "on_foot", "motionEma": 0.2,
                "upperHoodLCR": [0.6, 0.6, 0.6], "rawFrameDiff": 0.5,
                "actConf": 0.6, "rawActConf": 0.6, "oodConf": 0.8, "rawNeuralRiskProb": 0.02,
                "fsmActive": False, "fsmDryRun": False, "fsmTag": "",
                "fsmAction": None,
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "divergenceDetected": False,
            },
            {
                "frameIdx": 5, "tSec": 0.5, "s1State": "on_foot", "motionEma": 0.3,
                "upperHoodLCR": [0.6, 0.6, 0.6], "rawFrameDiff": 0.5,
                "actConf": 0.6, "rawActConf": 0.6, "oodConf": 0.8, "rawNeuralRiskProb": 0.02,
                "fsmActive": False, "fsmDryRun": False, "fsmTag": "",
                "fsmAction": None,
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "divergenceDetected": False,
            },
            # f=6: back to in_vehicle (normal passthrough, not exported)
            {
                "frameIdx": 6, "tSec": 0.6, "s1State": "in_vehicle", "motionEma": 2.0,
                "upperHoodLCR": [0.8, 0.8, 0.8], "rawFrameDiff": 2.0,
                "actConf": 0.9, "rawActConf": 0.9, "oodConf": 0.9, "rawNeuralRiskProb": 0.01,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "neural_passthrough",
                "fsmAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.5, "l2": 0, "buttons": [], "tag": "neural_passthrough"},
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.5, "l2": 0, "buttons": [], "tag": "neural"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.5, "l2": 0, "buttons": [], "tag": "neural_passthrough"},
                "divergenceDetected": False,
            },
        ]
        (c1 / "clip.mp4").write_bytes(b"synth-mp4-c1")
        (c1 / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows1) + "\n", encoding="utf-8")
        (c1 / "meta.json").write_text(json.dumps({"ok": True, "fps": 10, "sampleMode": "positive"}), encoding="utf-8")

        # Clip 2: Negative shadow baseline (Category D)
        c2 = clips_root / "20261224_220100_synth_neg"
        c2.mkdir(parents=True)
        rows2 = [
            {
                "frameIdx": k, "tSec": round(k * 0.1, 3), "s1State": "in_vehicle", "motionEma": 3.0,
                "upperHoodLCR": [0.7, 0.7, 0.7], "rawFrameDiff": 3.0,
                "actConf": 0.9, "rawActConf": 0.9, "oodConf": 0.85, "rawNeuralRiskProb": 0.04,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "neg:neural_passthrough",
                "fsmAction": {"lx": 0.1, "ly": 0, "rx": 0, "ry": 0, "r2": 0.6, "l2": 0, "buttons": [], "tag": "neg:neural_passthrough"},
                "mlAct": {"lx": 0.1, "ly": 0, "rx": 0, "ry": 0, "r2": 0.6, "l2": 0, "buttons": [], "tag": "neural"},
                "appliedAction": {"lx": 0.1, "ly": 0, "rx": 0, "ry": 0, "r2": 0.6, "l2": 0, "buttons": [], "tag": "neg:neural_passthrough"},
                "divergenceDetected": False,
            }
            for k in range(2)
        ]
        (c2 / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8")
        (c2 / "meta.json").write_text(json.dumps({"ok": True, "fps": 10, "sampleMode": "negative"}), encoding="utf-8")

        # Clip 3: 100% on_foot air-steal clip (must be EXCLUDED from Category A DAgger & air QTE!)
        c3 = clips_root / "20261224_220200_synth_onfoot_air_steal"
        c3.mkdir(parents=True)
        rows3 = [
            {
                "frameIdx": 0, "tSec": 0.0, "s1State": "on_foot", "motionEma": 0.2,
                "upperHoodLCR": [0.3, 0.2, 0.3], "rawFrameDiff": 0.5,
                "actConf": 0.5, "rawActConf": 0.5, "oodConf": 0.4, "rawNeuralRiskProb": 0.0,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "pos:steal_k3_hotwire",
                "fsmAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.75, "l2": 0, "buttons": ["circle"], "tag": "pos:steal_k3_hotwire"},
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0, "l2": 0, "buttons": [], "tag": "IDLE"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.75, "l2": 0, "buttons": ["circle"], "tag": "pos:steal_k3_hotwire"},
                "divergenceDetected": True,
            },
            {
                "frameIdx": 1, "tSec": 0.1, "s1State": "on_foot", "motionEma": 0.2,
                "upperHoodLCR": [0.3, 0.2, 0.3], "rawFrameDiff": 0.5,
                "actConf": 0.5, "rawActConf": 0.5, "oodConf": 0.4, "rawNeuralRiskProb": 0.0,
                "fsmActive": True, "fsmDryRun": False, "fsmTag": "pos:ood_caution",
                "fsmAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.2, "l2": 0, "buttons": [], "tag": "pos:ood_caution"},
                "mlAct": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.5, "l2": 0, "buttons": [], "tag": "IDLE"},
                "appliedAction": {"lx": 0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.2, "l2": 0, "buttons": [], "tag": "pos:ood_caution"},
                "divergenceDetected": True,
            },
        ]
        (c3 / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows3) + "\n", encoding="utf-8")
        (c3 / "meta.json").write_text(json.dumps({"ok": True, "fps": 10, "sampleMode": "positive"}), encoding="utf-8")

        # Clip 4: Quarantined poisoned clip (anti-theft self-driving EV) — MUST be excluded!
        c4 = clips_root / "20261225_012652_synth_ev_trap"
        c4.mkdir(parents=True)
        (c4 / "telemetry.jsonl").write_text(json.dumps(rows1[3]) + "\n", encoding="utf-8")
        (c4 / "meta.json").write_text(json.dumps({"ok": True, "fps": 30, "sampleMode": "positive"}), encoding="utf-8")
        excl_json = tmp_path / "training_exclude_clips.json"
        excl_json.write_text(
            json.dumps({"excludedClips": [{"clipId": c4.name, "reason": "anti_theft_ev_disabled_controls"}]}),
            encoding="utf-8",
        )

        summary = export_hard_examples(
            clips_dir=clips_root,
            output_dir=out_root,
            extract_jpegs=False,
            exclude_file=excl_json,
        )
        assert summary["ok"] is True
        assert summary["clipsScanned"] == 3
        assert len(summary["excludedClipsSkipped"]) == 1 and summary["excludedClipsSkipped"][0]["clipId"] == c4.name
        assert summary["totalFramesScanned"] == 11
        assert summary["totalFramesExported"] == 8
        assert summary["skippedOnFootOnlyPositives"] >= 2
        assert summary["categoryCounts"] == {
            CATEGORY_DAGGER: 1,
            CATEGORY_S1_FLICKER: 2,
            CATEGORY_QTE: 3,
            CATEGORY_NEG_SHADOW: 2,
        }, f"unexpected categoryCounts: {summary['categoryCounts']}"

        exported_rows = [
            json.loads(line)
            for line in (out_root / "next_round_hard_examples.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(exported_rows) == 8
        for er in exported_rows:
            assert er["drop_frame_mask"] == 0
            assert er["verified"] is False
            assert len(er["s0_act16_ml"]) == 16
        flickers = [r for r in exported_rows if r["sampleCategory"] == CATEGORY_S1_FLICKER]
        assert [r["frameIdx"] for r in flickers] == [4, 5]
        assert all(r["groundTruthS1Hint"] == "in_vehicle" for r in flickers)
        hotwire = [r for r in exported_rows if r["fsmTag"] == "pos:steal_k3_hotwire"][0]
        assert hotwire["qte_cls_hint"] == 2 and hotwire["s0_act16_fsm"][7] == 1.0 and hotwire["s0_act16_fsm"][4] == 0.75
        assert hotwire["namedMp4Name"] == "20261224_2200_synth_pos.mp4"
        assert hotwire["namedMp4Path"] and Path(hotwire["namedMp4Path"]).exists()
        assert summary["clips"][0]["namedMp4Name"] == "20261224_2200_synth_pos.mp4"

    print("EXPORT_HARD_EXAMPLES_SELF_TEST_PASSED (4 categories A/B/C/D + de0591a act16/qte_cls/drop_frame_mask + YYYYMMDD_HHMM_<meaning>.mp4 verified)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Export live native clips into v3.2/de0591a hard-example training patch")
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_NATIVE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--exclude-file", type=Path, default=DEFAULT_EXCLUDE_FILE)
    parser.add_argument("--extract-jpegs", action="store_true", help="Dump representative keyframes via ffmpeg into <output-dir>/frames/")
    parser.add_argument("--max-jpegs-per-category", type=int, default=12)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    summary = export_hard_examples(
        clips_dir=args.clips_dir,
        output_dir=args.output_dir,
        extract_jpegs=args.extract_jpegs,
        max_jpegs_per_category=args.max_jpegs_per_category,
        exclude_file=args.exclude_file,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
