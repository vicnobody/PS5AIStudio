#!/usr/bin/env python3
"""
GCP V4.0 Streaming Dataset Fetcher + Remote Memmap Packer (`gcp_v40_prepare_data.py`):
======================================================================================
Keeps Mac mini SSD (`~40 GB` free) 100% safe by staging ONLY compressed MP4+JSONL
(`~4.5 GB`) to `gs://gta-agent-train-2026-bucket/v40_raw_staging/` and unpacking the
large RGB memmap shards (`~60-95 GB` at 25 Hz) DIRECTLY on the GCP L4 VM (`gta-v3-l4-run1`,
`180 GB` free SSD) via `pack_v40_memmap_shard.py`!

Safety Guarantees:
  1. Hard Mac SSD Safety Guard: refuses to run `pack` on `darwin` unless
     `--allow-local-pack-override` is explicitly supplied, AND always verifies `df` free GB.
  2. Strict Zero-Junk Allow-List: ONLY ingests:
       - Eligible AI GOLD clips from `sprint_dataset_manifest.json` (`bucket in trainingBuckets`
         AND `trainingEligible == True` AND `isZeroHudClean != False`), AND
       - The 5 Human Masterclass packs (`20261227_*` from `human_masterclass_20261227_manifest.json`
         or `gs://gta-agent-train-2026-bucket/v40_raw_staging/human_masterclass_20261227/`).
     STRICTLY EXCLUDES `.NO_TRAIN_EVIDENCE`, `evidence_before_fix/`, `hud_review/`,
     `contact_sheets/`, and `quarantine_dead_waste/`.
  3. Zero-Copy Compatibility with Cloud 125K Base Cache:
     Preserves `/home/hsucw/v3_work/v3_cache/` (`125,403` frames + pre-extracted `z_wm` & DIS flow)
     read-only in place and packs ONLY the new V4.0 Sprint GOLD + 5 Human Masterclass shards
     into `--shard-out-dir` (`~/v40_train_workspace/shards`).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

V3_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = V3_DIR.parents[1]
if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

DEFAULT_SPRINT_MANIFEST = (
    REPO_ROOT / "world_model" / "v3_live_audit" / "v40_sprint_dataset" / "sprint_dataset_manifest.json"
)
DEFAULT_HUMAN_MANIFEST = (
    REPO_ROOT / "world_model" / "v3_live_audit" / "v40_sprint_dataset" / "human_masterclass_20261227_manifest.json"
)
DEFAULT_GCS_STAGING_URI = "gs://gta-agent-train-2026-bucket/v40_raw_staging"
DEFAULT_GCS_BUCKET = "gs://gta-agent-train-2026-bucket"
DEFAULT_BASE_125K_CANDIDATES = (
    pathlib.Path.home() / "v3_work" / "v3_cache",
    pathlib.Path("/mnt/disks/nvme/v31_unified_125k"),
    pathlib.Path("/mnt/disks/data/v31_unified_125k"),
    pathlib.Path.home() / "v31_unified_125k",
)
DEFAULT_VISION_CKPT_CANDIDATES = (
    pathlib.Path.home() / "v3_work" / "v3_checkpoints" / "vision_v31_best.pt",
    pathlib.Path.home() / "v3_work" / "v31_checkpoints" / "vision_v31_best.pt",
    pathlib.Path.home() / "v40_train_workspace" / "vision_v31_best.pt",
)
DEFAULT_GCS_VISION_CKPTS = (
    "gs://gta-agent-train-2026-bucket/v31_run1/checkpoints/vision_v31_best.pt",
    "gs://gta-agent-train-2026-bucket/v3_run1/checkpoints/vision_v31_best.pt",
    "gs://gta-agent-train-2026-bucket/v3_run1/checkpoints/vision_v3_best.pt",
)

FORBIDDEN_RE = re.compile(
    r"(?:^|/)(evidence_before_fix|hud_review|contact_sheets|quarantine_dead_waste|quarantine)(?:/|$)",
    re.IGNORECASE,
)
DEFAULT_TRAINING_BUCKETS = (
    "gold_sell_runs",
    "gold_survival_recoveries",
    "gold_corridor_and_nearmiss",
)


def find_gcloud_bin() -> Optional[str]:
    for cand in (
        shutil.which("gcloud"),
        "/opt/homebrew/share/google-cloud-sdk/bin/gcloud",
        "/usr/local/share/google-cloud-sdk/bin/gcloud",
        "/usr/bin/gcloud",
        str(pathlib.Path.home() / "google-cloud-sdk" / "bin" / "gcloud"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def get_free_gb(path: pathlib.Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    return round(usage.free / 1e9, 2)


def is_forbidden_path(p: pathlib.Path) -> Optional[str]:
    posix = p.as_posix()
    m = FORBIDDEN_RE.search(posix)
    if m:
        return f"forbidden_bucket:{m.group(1)}"
    cur = p if p.is_dir() else p.parent
    for _ in range(6):
        if (cur / ".NO_TRAIN_EVIDENCE").exists():
            return f"sentinel_NO_TRAIN_EVIDENCE:{cur.name}"
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def parse_eligible_manifests(
    sprint_manifest: pathlib.Path,
    human_manifest: pathlib.Path,
) -> Dict[str, Any]:
    """
    Strictly audit `sprint_dataset_manifest.json` + `human_masterclass_20261227_manifest.json`
    returning ONLY clean `0%-HUD` training-eligible AI GOLD clips and the 5 Human Masterclass packs.
    """
    gold_items: List[Dict[str, Any]] = []
    excluded_counts: Dict[str, int] = {}
    gold_total_bytes = 0
    gold_total_frames_30fps = 0
    gold_total_sec = 0.0

    if sprint_manifest.is_file():
        doc = json.loads(sprint_manifest.read_text(encoding="utf-8"))
        allowed_buckets = set(doc.get("trainingBuckets") or DEFAULT_TRAINING_BUCKETS)
        for clip in doc.get("clips") or []:
            bucket = str(clip.get("bucket") or "")
            rel_p = str(clip.get("relPath") or clip.get("namedFile") or "")
            if bucket not in allowed_buckets or FORBIDDEN_RE.search(f"/{bucket}/{rel_p}"):
                key = f"bucket:{bucket or 'unknown'}"
                excluded_counts[key] = excluded_counts.get(key, 0) + 1
                continue
            if clip.get("trainingEligible") is not True:
                excluded_counts["trainingEligible_false"] = excluded_counts.get("trainingEligible_false", 0) + 1
                continue
            if clip.get("isZeroHudClean") is False:
                excluded_counts["hud_violation"] = excluded_counts.get("hud_violation", 0) + 1
                continue

            mp4_bytes = int(clip.get("driveVerifiedSizeBytes") or 0)
            act_bytes = int(clip.get("actionsDriveVerifiedSizeBytes") or 0)
            dur_s = float(clip.get("retainedDurationSec") or clip.get("durationSec") or 0.0)
            nb_f = int(clip.get("nbFrames") or round(dur_s * 30.0))
            gold_total_bytes += mp4_bytes + act_bytes
            gold_total_frames_30fps += nb_f
            gold_total_sec += dur_s
            gold_items.append({
                "epoch": clip.get("epoch"),
                "bucket": bucket,
                "namedFile": str(clip.get("namedFile") or clip.get("fileName") or ""),
                "relPath": rel_p,
                "localAbsPath": str(clip.get("absPath") or ""),
                "retainedOnDisk": bool(clip.get("retainedOnDisk", False)),
                "mp4DriveFileId": str(clip.get("driveFileId") or ""),
                "mp4SizeBytes": mp4_bytes,
                "actionsRelPath": str(clip.get("actionsRelPath") or ""),
                "actionsDriveFileId": str(clip.get("actionsDriveFileId") or ""),
                "actionsSizeBytes": act_bytes,
                "durationSec": round(dur_s, 2),
                "nbFrames": nb_f,
            })

    human_items: List[Dict[str, Any]] = []
    human_total_bytes = 0
    if human_manifest.is_file():
        hdoc = json.loads(human_manifest.read_text(encoding="utf-8"))
        for pk in hdoc.get("packs") or []:
            files = pk.get("files") or {}
            pk_bytes = sum(int(fobj.get("sizeBytes") or 0) for fobj in files.values())
            human_total_bytes += pk_bytes
            human_items.append({
                "index": pk.get("index"),
                "name": str(pk.get("name") or ""),
                "folderId": str(pk.get("folderId") or ""),
                "files": files,
                "totalBytes": pk_bytes,
            })

    # Project 25 Hz packed RGB memmap bytes (`288x512x3 = 442,368 bytes/frame`)
    est_gold_frames_25hz = int(round(gold_total_sec * 25.0)) if gold_total_sec > 0 else int(gold_total_frames_30fps * 25.0 / 30.0)
    # 5 Human packs total ~1,400s @ 25Hz ≈ 35K frames (~15.5 GB RGB)
    est_human_frames_25hz = 38_000 if human_items else 0
    bytes_per_frame = 288 * 512 * 3
    est_packed_rgb_gb = round(((est_gold_frames_25hz + est_human_frames_25hz) * bytes_per_frame) / 1e9, 2)

    return {
        "aiGoldCount": len(gold_items),
        "aiGoldCompressedGb": round(gold_total_bytes / 1e9, 3),
        "aiGoldTotalSec": round(gold_total_sec, 1),
        "humanPackCount": len(human_items),
        "humanCompressedGb": round(human_total_bytes / 1e9, 3),
        "totalCompressedGb": round((gold_total_bytes + human_total_bytes) / 1e9, 3),
        "projectedPackedFrames25Hz": est_gold_frames_25hz + est_human_frames_25hz,
        "projectedPackedRgbGb": est_packed_rgb_gb,
        "excludedSummary": excluded_counts,
        "aiGoldItems": gold_items,
        "humanItems": human_items,
    }


def _run_gcs_sync_down(gcs_src: str, local_dst: pathlib.Path, project: str = "gta-agent-train-2026") -> None:
    local_dst.mkdir(parents=True, exist_ok=True)
    gcloud = find_gcloud_bin()
    gsutil = shutil.which("gsutil")
    if gcloud:
        cmd = [gcloud, "storage", "rsync", "--recursive", f"--project={project}", gcs_src.rstrip("/"), str(local_dst)]
        print(f"[V4.0 Prepare] Running: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0:
            return
        # Fallback to `gcloud storage cp -r` if rsync fails on empty/flat prefixes
        cmd_cp = [gcloud, "storage", "cp", "--recursive", f"--project={project}", f"{gcs_src.rstrip('/')}/*", str(local_dst)]
        print(f"[V4.0 Prepare] Fallback cp: {' '.join(cmd_cp)}", flush=True)
        subprocess.run(cmd_cp, check=True)
        return
    if gsutil:
        cmd = [gsutil, "-m", "rsync", "-r", gcs_src.rstrip("/"), str(local_dst)]
        print(f"[V4.0 Prepare] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        return
    raise RuntimeError("Neither `gcloud` nor `gsutil` found in PATH to fetch from GCS!")


def audit_staged_directory(raw_root: pathlib.Path) -> Dict[str, Any]:
    """
    Walk `raw_root` and verify ZERO forbidden files (`.NO_TRAIN_EVIDENCE`, `evidence_before_fix/`,
    `hud_review/`, `quarantine*`) entered the staged corpus, and count valid MP4 + companion telemetry pairs!
    """
    valid_mp4s: List[str] = []
    missing_telemetry: List[str] = []
    forbidden_hits: List[Dict[str, str]] = []
    total_bytes = 0

    for p in sorted(raw_root.rglob("*.mp4")):
        reason = is_forbidden_path(p)
        if reason is not None:
            forbidden_hits.append({"path": str(p), "reason": reason})
            continue
        has_telem = (
            p.with_suffix(".actions.jsonl").is_file()
            or p.with_suffix(".telemetry.jsonl").is_file()
            or (p.parent / "actions.jsonl").is_file()
            or (p.parent / "telemetry.jsonl").is_file()
        )
        if not has_telem:
            missing_telemetry.append(str(p))
            continue
        valid_mp4s.append(str(p))
        total_bytes += p.stat().st_size

    return {
        "rawRoot": str(raw_root),
        "validMp4WithTelemetryCount": len(valid_mp4s),
        "missingTelemetryCount": len(missing_telemetry),
        "missingTelemetrySample": missing_telemetry[:10],
        "forbiddenViolationsCount": len(forbidden_hits),
        "forbiddenViolations": forbidden_hits,
        "validMp4CompressedGb": round(total_bytes / 1e9, 3),
    }


def ensure_vision_ckpt_on_vm(
    target_path: pathlib.Path,
    project: str = "gta-agent-train-2026",
) -> Optional[pathlib.Path]:
    for cand in (target_path,) + DEFAULT_VISION_CKPT_CANDIDATES:
        if cand.is_file() and cand.stat().st_size > 1_000_000:
            print(f"[V4.0 Prepare] Found existing frozen VisionV31 ckpt: {cand}", flush=True)
            return cand
    gcloud = find_gcloud_bin()
    gsutil = shutil.which("gsutil")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    for uri in DEFAULT_GCS_VISION_CKPTS:
        cmd = (
            [gcloud, "storage", "cp", f"--project={project}", uri, str(target_path)]
            if gcloud
            else ([gsutil, "cp", uri, str(target_path)] if gsutil else None)
        )
        if cmd is None:
            break
        res = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and target_path.is_file() and target_path.stat().st_size > 1_000_000:
            print(f"[V4.0 Prepare] Downloaded frozen VisionV31 ckpt from {uri} -> {target_path}", flush=True)
            return target_path
    return None


def fetch_drive_file_cli(file_id: str, out_path: pathlib.Path) -> bool:
    gdrive_bin = shutil.which("gdrive")
    if not gdrive_bin:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [gdrive_bin, "readonly", "download", file_id, "--out", str(out_path)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0


def cmd_plan(args: argparse.Namespace) -> Dict[str, Any]:
    plan = parse_eligible_manifests(args.sprint_manifest, args.human_manifest)
    free_gb = get_free_gb(args.shard_out_dir)
    base_found = next((str(c) for c in DEFAULT_BASE_125K_CANDIDATES if (c / "frames_288x512_rgb.u8").is_file()), "")
    vis_found = next((str(c) for c in DEFAULT_VISION_CKPT_CANDIDATES if c.is_file()), "")

    summary = {
        "mode": "plan",
        "platform": sys.platform,
        "isMacOs": sys.platform == "darwin",
        "macSsdGuardWillBlockLocalPack": (sys.platform == "darwin" and not args.allow_local_pack_override),
        "freeDiskGb": free_gb,
        "gcsStagingUri": args.gcs_staging_uri,
        "base125kFound": base_found,
        "visionCkptFound": vis_found,
        "aiGoldCount": plan["aiGoldCount"],
        "aiGoldCompressedGb": plan["aiGoldCompressedGb"],
        "aiGoldTotalSec": plan["aiGoldTotalSec"],
        "humanPackCount": plan["humanPackCount"],
        "humanCompressedGb": plan["humanCompressedGb"],
        "totalCompressedGb": plan["totalCompressedGb"],
        "projectedPackedFrames25Hz": plan["projectedPackedFrames25Hz"],
        "projectedPackedRgbGb": plan["projectedPackedRgbGb"],
        "excludedSummary": plan["excludedSummary"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_fetch_gcs(args: argparse.Namespace) -> Dict[str, Any]:
    free_gb = get_free_gb(args.raw_dir)
    if free_gb < args.min_free_gb:
        raise RuntimeError(
            f"Refusing GCS fetch: free disk {free_gb:.1f} GB < --min-free-gb {args.min_free_gb:.1f} GB!"
        )
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    _run_gcs_sync_down(args.gcs_staging_uri, args.raw_dir, project=args.gcp_project)

    # Remove any accidental forbidden directories if ever encountered
    audit = audit_staged_directory(args.raw_dir)
    if audit["forbiddenViolationsCount"] > 0:
        raise RuntimeError(
            f"Zero-Junk Gate FAILED: found forbidden training files in {args.raw_dir}: "
            f"{audit['forbiddenViolations'][:5]}"
        )
    print(json.dumps({"mode": "fetch-gcs", **audit}, indent=2, ensure_ascii=False))
    return audit


def cmd_fetch_drive(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Manifest-driven Google Drive fallback fetcher (downloads ONLY verified AI GOLD + 5 Human packs).
    Supports `--stream-to-gcs gs://...` which uploads each clip and deletes the local temp file
    immediately so Mac mini SSD usage never exceeds ~0.5 GB!
    """
    plan = parse_eligible_manifests(args.sprint_manifest, args.human_manifest)
    gcloud = find_gcloud_bin()
    stream_gcs = args.stream_to_gcs.rstrip("/") if args.stream_to_gcs else ""
    if stream_gcs and not gcloud:
        raise RuntimeError("--stream-to-gcs requires `gcloud` CLI!")

    downloaded = 0
    skipped = 0
    failed: List[str] = []

    def _handle_pair(local_mp4: pathlib.Path, mp4_id: str, mp4_sz: int, local_act: pathlib.Path, act_id: str, act_sz: int, gcs_sub: str) -> None:
        nonlocal downloaded, skipped
        if not stream_gcs and local_mp4.is_file() and local_act.is_file():
            if (mp4_sz <= 0 or local_mp4.stat().st_size == mp4_sz) and (act_sz <= 0 or local_act.stat().st_size == act_sz):
                skipped += 1
                return
        ok1 = local_mp4.is_file() and (mp4_sz <= 0 or local_mp4.stat().st_size == mp4_sz)
        if not ok1 and mp4_id:
            ok1 = fetch_drive_file_cli(mp4_id, local_mp4)
        ok2 = local_act.is_file() and (act_sz <= 0 or local_act.stat().st_size == act_sz)
        if not ok2 and act_id:
            ok2 = fetch_drive_file_cli(act_id, local_act)
        if not (ok1 and ok2):
            failed.append(local_mp4.name)
            return
        downloaded += 1
        if stream_gcs and gcloud:
            subprocess.run(
                [gcloud, "storage", "cp", f"--project={args.gcp_project}", "--quiet", str(local_mp4), str(local_act), f"{stream_gcs}/{gcs_sub}/"],
                check=True,
            )
            local_mp4.unlink(missing_ok=True)
            local_act.unlink(missing_ok=True)

    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="v40_drive_stream_")) if stream_gcs else args.raw_dir
    try:
        ai_dir = work_dir / "ai_gold"
        for item in plan["aiGoldItems"]:
            bn = pathlib.Path(item["namedFile"]).name
            act_bn = pathlib.Path(item["actionsRelPath"]).name if item["actionsRelPath"] else pathlib.Path(bn).with_suffix(".actions.jsonl").name
            _handle_pair(
                ai_dir / bn, item["mp4DriveFileId"], item["mp4SizeBytes"],
                ai_dir / act_bn, item["actionsDriveFileId"], item["actionsSizeBytes"],
                "ai_gold",
            )
        h_dir = work_dir / "human_masterclass_20261227"
        for pk in plan["humanItems"]:
            pk_dir = h_dir / pk["name"]
            files = pk["files"]
            for fn, fobj in files.items():
                dst = pk_dir / fn
                fid = str(fobj.get("fileId") or "")
                fsz = int(fobj.get("sizeBytes") or 0)
                if dst.is_file() and (fsz <= 0 or dst.stat().st_size == fsz):
                    continue
                if fid and fetch_drive_file_cli(fid, dst):
                    if stream_gcs and gcloud:
                        subprocess.run(
                            [gcloud, "storage", "cp", f"--project={args.gcp_project}", "--quiet", str(dst), f"{stream_gcs}/human_masterclass_20261227/{pk['name']}/{fn}"],
                            check=True,
                        )
                        dst.unlink(missing_ok=True)
    finally:
        if stream_gcs:
            shutil.rmtree(work_dir, ignore_errors=True)

    rep = {
        "mode": "fetch-drive",
        "streamToGcs": stream_gcs,
        "downloadedPairs": downloaded,
        "skippedVerifiedPairs": skipped,
        "failedCount": len(failed),
        "failedSample": failed[:10],
    }
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return rep


def cmd_pack(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Pack staged compressed MP4+JSONL directly on the GCP L4 VM (`180 GB` free SSD!) using
    `pack_v40_memmap_shard.py`. Strictly refuses to run on macOS without explicit override!
    """
    if sys.platform == "darwin" and not args.allow_local_pack_override:
        raise RuntimeError(
            "MAC SSD SAFETY GUARD: Refusing to unpack 60-95 GB V4.0 RGB memmaps on macOS (`darwin`)! "
            "Run `gcp_v40_prepare_data.py pack` on the GCP L4 VM (`gta-v3-l4-run1`, 180 GB free SSD), "
            "or pass `--allow-local-pack-override` strictly for tiny synthetic tests."
        )

    t0 = time.time()
    if args.gcs_staging_uri and not args.skip_gcs_fetch:
        cmd_fetch_gcs(args)

    free_gb = get_free_gb(args.shard_out_dir)
    if free_gb < args.min_free_gb:
        raise RuntimeError(
            f"Insufficient free SSD space for packing: {free_gb:.1f} GB < --min-free-gb {args.min_free_gb:.1f} GB!"
        )

    audit = audit_staged_directory(args.raw_dir)
    if audit["forbiddenViolationsCount"] > 0:
        raise RuntimeError(f"Zero-Junk Gate FAILED before packing: {audit['forbiddenViolations'][:5]}")
    if audit["validMp4WithTelemetryCount"] == 0:
        raise RuntimeError(f"No valid MP4+telemetry pairs found in {args.raw_dir}!")

    # Symlink sorted Human Masterclass packs into `Pack_Human/ep_01..ep_NN` under `--packs-root`
    # so `pack_v40_memmap_shard.py` assigns Priority `(0, -100.0)` strictly BEFORE `ai_gold` `(0, -95.0)`!
    # Guarantees all 5 Human packs are packed FIRST (`ord=0..4`, Pack #5 28.7Kf always in `train`, Pack #2 in `val`)
    # and can NEVER be truncated by `--max-gb` or shifted by skipped AI clips!
    human_src = args.raw_dir / "human_masterclass_20261227"
    ai_src = args.raw_dir / "ai_gold"
    prio0_packs_root = args.raw_dir / "_prio0_human_packs"
    if prio0_packs_root.exists():
        shutil.rmtree(prio0_packs_root)
    extra_dirs: List[pathlib.Path] = []
    human_symlink_count = 0
    if human_src.is_dir():
        pack_human_dir = prio0_packs_root / "Pack_Human"
        pack_human_dir.mkdir(parents=True, exist_ok=True)
        h_subdirs = sorted([d for d in human_src.iterdir() if d.is_dir() and any(d.glob("*.mp4"))])
        for idx_h, h_sub in enumerate(h_subdirs, start=1):
            link_dst = pack_human_dir / f"ep_{idx_h:02d}_{h_sub.name}"
            os.symlink(str(h_sub.resolve()), str(link_dst))
            human_symlink_count += 1
    if ai_src.is_dir():
        extra_dirs.append(ai_src)
    if human_symlink_count == 0 and not extra_dirs:
        extra_dirs.append(args.raw_dir)

    packer_py = V3_DIR / "pack_v40_memmap_shard.py"
    args.shard_out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(packer_py),
        "--packs-only",
        "--packs-root", str(prio0_packs_root if human_symlink_count > 0 else (args.raw_dir / "_no_legacy_packs")),
        "--target-fps", str(args.target_fps),
        "--max-gb", str(args.max_gb),
        "--workers", str(args.workers),
        "--out-dir", str(args.shard_out_dir),
    ]
    for ed in extra_dirs:
        cmd.extend(["--extra-clip-dir", str(ed)])

    print(f"[V4.0 Prepare] Packing V4.0 memmap shard on VM: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    summary_p = args.shard_out_dir / "pack_v40_summary.json"
    pack_sum = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}

    vis_path = None
    if args.ensure_vision_ckpt:
        vis_path = ensure_vision_ckpt_on_vm(
            args.shard_out_dir.parent / "vision_v31_best.pt",
            project=args.gcp_project,
        )

    base_found = next((str(c) for c in DEFAULT_BASE_125K_CANDIDATES if (c / "frames_288x512_rgb.u8").is_file()), "")
    report = {
        "mode": "pack",
        "elapsedSec": round(time.time() - t0, 2),
        "rawAudit": audit,
        "shardOutDir": str(args.shard_out_dir),
        "totalFrames": pack_sum.get("totalFrames", 0),
        "humanDemoFrames": pack_sum.get("humanDemoFrames", 0),
        "audioLabeledFrames": pack_sum.get("audioLabeledFrames", 0),
        "flowYawLabeledFrames": pack_sum.get("flowYawLabeledFrames", 0),
        "framesGbDecimal": pack_sum.get("framesGbDecimal", 0.0),
        "freeDiskGbAfter": get_free_gb(args.shard_out_dir),
        "base125kDetected": base_found,
        "visionCkptPath": str(vis_path) if vis_path else "",
    }
    (args.shard_out_dir / "prepare_data_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def run_self_test() -> Dict[str, Any]:
    """
    Offline synthetic self-test verifying:
      1. Real repo `sprint_dataset_manifest.json` + `human_masterclass_20261227_manifest.json` audit (`plan`),
      2. Strict exclusion of `.NO_TRAIN_EVIDENCE`, `evidence_before_fix/`, and `hud_review/`,
      3. Mac SSD Safety Guard refusal when `--allow-local-pack-override` is NOT set on `darwin`,
      4. Synthetic end-to-end `pack` producing `frames_288x512_rgb.u8` + `v40_meta.npz` (`is_human_demo`, `audio_feat8`, `flow_yaw_rate`).
    """
    import cv2
    import numpy as np

    plan = parse_eligible_manifests(DEFAULT_SPRINT_MANIFEST, DEFAULT_HUMAN_MANIFEST)
    assert plan["aiGoldCount"] >= 160, f"Expected >= 160 AI GOLD clips in manifest, got {plan['aiGoldCount']}"
    assert plan["humanPackCount"] == 5, f"Expected 5 Human Masterclass packs, got {plan['humanPackCount']}"
    for it in plan["aiGoldItems"]:
        assert it["bucket"] in DEFAULT_TRAINING_BUCKETS, f"Non-training bucket leaked: {it['bucket']}"
        assert not FORBIDDEN_RE.search(f"/{it['bucket']}/{it['relPath']}")

    with tempfile.TemporaryDirectory(prefix="v40_prepare_selftest_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        raw_dir = tmp / "raw"
        out_dir = tmp / "shards"

        # 1. Verify Mac SSD safety guard refuses on macOS without override
        mac_guard_triggered = False
        if sys.platform == "darwin":
            try:
                ns_blk = argparse.Namespace(
                    raw_dir=raw_dir, shard_out_dir=out_dir, gcs_staging_uri="",
                    skip_gcs_fetch=True, allow_local_pack_override=False,
                    min_free_gb=1.0, max_gb=0.2, workers=1, target_fps=25.0,
                    ensure_vision_ckpt=False, gcp_project="gta-agent-train-2026",
                )
                cmd_pack(ns_blk)
            except RuntimeError as exc:
                mac_guard_triggered = "MAC SSD SAFETY GUARD" in str(exc)
            assert mac_guard_triggered, "Mac SSD safety guard failed to block darwin pack!"

        # 2. Verify Zero-Junk forbidden detector catches `.NO_TRAIN_EVIDENCE` & `hud_review/`
        bad_ev = raw_dir / "evidence_before_fix" / "bad.mp4"
        bad_ev.parent.mkdir(parents=True, exist_ok=True)
        bad_ev.write_bytes(b"fake")
        (raw_dir / "evidence_before_fix" / ".NO_TRAIN_EVIDENCE").write_text("DO NOT TRAIN\n", encoding="utf-8")
        bad_hud = raw_dir / "hud_review" / "hud.mp4"
        bad_hud.parent.mkdir(parents=True, exist_ok=True)
        bad_hud.write_bytes(b"fake")
        bad_audit = audit_staged_directory(raw_dir)
        assert bad_audit["forbiddenViolationsCount"] == 2, f"Expected 2 forbidden hits, got {bad_audit}"
        shutil.rmtree(raw_dir)

        # 3. Synthetic clean staged corpus: 1 Human Masterclass + 1 AI GOLD clip (distinct visual content!)
        def _mk_mp4(p: pathlib.Path, n_f: int = 30, bg_val: int = 80, bar_bgr: Tuple[int, int, int] = (220, 180, 60)):
            p.parent.mkdir(parents=True, exist_ok=True)
            wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (512, 288))
            for k in range(n_f):
                img = np.full((288, 512, 3), bg_val, dtype=np.uint8)
                x0 = (k * 10) % 440
                img[120:220, x0 : x0 + 48] = bar_bgr
                wr.write(img)
            wr.release()

        h_pack = raw_dir / "human_masterclass_20261227" / "20261227_094414_test_human"
        _mk_mp4(h_pack / "frames.mp4", 30, bg_val=72, bar_bgr=(60, 210, 230))
        h_rows = [
            {
                "frameIndex": k,
                "timestampSec": round(k / 30.0, 4),
                "monotonicNs": 1_000_000_000 + int(k * 1e9 / 30.0),
                "humanTakeover": True,
                "jevActivity": "manual",
                "action": [0.25, 0.0, 0.0, 0.0, 0.75, 0.0] + [0.0] * 13,
            }
            for k in range(30)
        ]
        (h_pack / "actions.jsonl").write_text("\n".join(json.dumps(r) for r in h_rows) + "\n", encoding="utf-8")
        (h_pack / "meta.json").write_text(json.dumps({"category": "in_vehicle", "zeroHud": True}), encoding="utf-8")

        ai_mp4 = raw_dir / "ai_gold" / "20261227_1200_epoch165_test_gold.mp4"
        _mk_mp4(ai_mp4, 30, bg_val=95, bar_bgr=(220, 140, 50))
        ai_rows = [
            {
                "tSec": round(k / 30.0, 4),
                "action": {"lx": -0.35, "ly": 0.0, "rx": 0.0, "ry": 0.0, "r2": 0.65, "l2": 0.0, "buttons": []},
                "obs": {
                    "s1State": "in_vehicle",
                    "fsmTag": "pos:corridor_sf_drive",
                    "motionEma": 2.5,
                    "rawFrameDiff": 5.0,
                    "flowYawRate": 0.42,
                    "audio": {"active": True, "rmsDb": -22.0, "engineRpm": 0.65, "crashImpact": 0.0},
                },
            }
            for k in range(30)
        ]
        ai_mp4.with_suffix(".actions.jsonl").write_text("\n".join(json.dumps(r) for r in ai_rows) + "\n", encoding="utf-8")

        ns_pack = argparse.Namespace(
            raw_dir=raw_dir,
            shard_out_dir=out_dir,
            gcs_staging_uri="",
            skip_gcs_fetch=True,
            allow_local_pack_override=True,
            min_free_gb=0.5,
            max_gb=0.25,
            workers=1,
            target_fps=25.0,
            ensure_vision_ckpt=False,
            gcp_project="gta-agent-train-2026",
        )
        pack_rep = cmd_pack(ns_pack)
        assert pack_rep["totalFrames"] >= 40, f"Unexpected packed frame count: {pack_rep}"
        assert pack_rep["humanDemoFrames"] >= 20, f"Human demo frames missing: {pack_rep}"
        assert pack_rep["audioLabeledFrames"] >= 20, f"Audio labeled frames missing: {pack_rep}"
        assert pack_rep["flowYawLabeledFrames"] >= 20, f"FlowYaw labeled frames missing: {pack_rep}"
        # Verify Human Masterclass packed strictly BEFORE AI GOLD (Priority 0 `-100.0` vs `-95.0`)!
        psum = json.loads((out_dir / "pack_v40_summary.json").read_text(encoding="utf-8"))
        eps = psum.get("episodes") or []
        assert len(eps) == 2 and eps[0]["kind"] == "human_pack:Pack_Human", f"Human pack did NOT pack first! episodes={eps}"
        assert eps[0]["split_id"] == 0, f"Human pack #1 (ord=0) should be split_id=0 (train), got {eps[0]}"

    report = {
        "status": "PASS",
        "realManifestAudit": {
            "aiGoldCount": plan["aiGoldCount"],
            "aiGoldCompressedGb": plan["aiGoldCompressedGb"],
            "humanPackCount": plan["humanPackCount"],
            "humanCompressedGb": plan["humanCompressedGb"],
            "projectedPackedRgbGb": plan["projectedPackedRgbGb"],
            "excludedSummary": plan["excludedSummary"],
        },
        "macSsdGuardVerified": mac_guard_triggered if sys.platform == "darwin" else "non-darwin",
        "forbiddenZeroJunkGateVerified": True,
        "syntheticPackVerified": {
            "totalFrames": pack_rep["totalFrames"],
            "humanDemoFrames": pack_rep["humanDemoFrames"],
            "audioLabeledFrames": pack_rep["audioLabeledFrames"],
            "flowYawLabeledFrames": pack_rep["flowYawLabeledFrames"],
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="GCP V4.0 Streaming Dataset Fetcher + Remote Memmap Packer")
    ap.add_argument("command", nargs="?", default="plan", choices=["plan", "fetch-gcs", "fetch-drive", "pack"])
    ap.add_argument("--sprint-manifest", type=pathlib.Path, default=DEFAULT_SPRINT_MANIFEST)
    ap.add_argument("--human-manifest", type=pathlib.Path, default=DEFAULT_HUMAN_MANIFEST)
    ap.add_argument("--gcs-staging-uri", default=DEFAULT_GCS_STAGING_URI)
    ap.add_argument("--gcp-project", default="gta-agent-train-2026")
    ap.add_argument("--raw-dir", type=pathlib.Path, default=pathlib.Path.home() / "v40_train_workspace" / "raw_staging")
    ap.add_argument("--shard-out-dir", type=pathlib.Path, default=pathlib.Path.home() / "v40_train_workspace" / "shards")
    ap.add_argument("--stream-to-gcs", default="", help="For fetch-drive: stream each batch directly to GCS & delete local temp")
    ap.add_argument("--skip-gcs-fetch", action="store_true", help="For pack: reuse already-downloaded --raw-dir")
    ap.add_argument("--target-fps", type=float, default=25.0)
    ap.add_argument("--max-gb", type=float, default=115.0, help="GCP L4 VM disk cap for unpacked RGB shards (default 115 GB)")
    ap.add_argument("--workers", type=int, default=6, help="CPU workers for remote ffmpeg/pack on g2-standard-8")
    ap.add_argument("--min-free-gb", type=float, default=35.0, help="Minimum required free SSD GB before fetch/pack")
    ap.add_argument("--ensure-vision-ckpt", action="store_true", help="Also verify/fetch frozen vision_v31_best.pt from GCS")
    ap.add_argument("--allow-local-pack-override", action="store_true", help="Override Mac SSD safety guard (for tiny tests ONLY)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.command == "plan":
        cmd_plan(args)
    elif args.command == "fetch-gcs":
        cmd_fetch_gcs(args)
    elif args.command == "fetch-drive":
        cmd_fetch_drive(args)
    elif args.command == "pack":
        cmd_pack(args)


if __name__ == "__main__":
    main()
