"""Convert recorded PS5 AI Studio video episodes (frames.mp4 + actions.jsonl + meta.json)
into a fast, aligned SceneState + 19-dim DualSense replay & transition dataset for
System 0 Program Distillation and closed-loop dynamics simulation.

Usage:
  python -m policy_studio.eval.video_to_dataset \
      --datasets-dir /Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/datasets \
      --out-dir policy_studio/data
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from policy_studio.extractors.minimap_state import MinimapStateExtractor

DEFAULT_DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"
DEFAULT_LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "data"


def discover_episodes(datasets_dir: Path) -> list[Path]:
    """Find all committed (non-staging) episodes with frames.mp4 and actions.jsonl."""
    if not datasets_dir.exists():
        return []
    episodes: list[Path] = []
    for sub in sorted(datasets_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        if (sub / "frames.mp4").exists() and (sub / "actions.jsonl").exists():
            episodes.append(sub)
    return episodes


def extract_episode(
    ep_dir: Path,
    episode_id: int,
    extractor: MinimapStateExtractor,
    stride: int = 1,
    max_frames: int = 0,
) -> dict[str, Any]:
    """Decode frames.mp4 and align with actions.jsonl to produce (s_t, a_t, s_{t+1}) arrays."""
    meta_path = ep_dir / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    category = str(meta.get("category", "driving"))
    title = str(meta.get("title", ep_dir.name))
    fps = float(meta.get("fps", 30.0) or 30.0)
    dt = max(1.0 / 60.0, stride / fps)

    actions_by_idx: dict[int, dict[str, Any]] = {}
    with open(ep_dir / "actions.jsonl", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                idx = int(row.get("frameIndex", len(actions_by_idx)))
                actions_by_idx[idx] = row
            except json.JSONDecodeError:
                continue

    cap = cv2.VideoCapture(str(ep_dir / "frames.mp4"))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {ep_dir / 'frames.mp4'}")

    extractor.reset()
    feats: list[np.ndarray] = []
    acts: list[np.ndarray] = []
    human_flags: list[bool] = []
    stuck_secs: list[float] = []
    scenes: list[str] = []

    frame_idx = 0
    extracted = 0
    t0 = time.perf_counter()

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            row = actions_by_idx.get(frame_idx)
            if row is not None:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                st = extractor.extract(frame_rgb, dt=dt)
                raw_act = row.get("action", [0.0] * 19)
                act_vec = np.zeros(19, dtype=np.float32)
                n_copy = min(19, len(raw_act))
                act_vec[:n_copy] = [float(x) for x in raw_act[:n_copy]]

                feats.append(st.to_extended_feature_vector())
                acts.append(act_vec)
                human_flags.append(bool(row.get("humanTakeover", False)))
                stuck_secs.append(float(extractor.stuck_seconds))
                scenes.append(str(row.get("scene", category)))
                extracted += 1
                if max_frames > 0 and extracted >= max_frames:
                    break
        frame_idx += 1

    cap.release()
    elapsed = time.perf_counter() - t0

    if len(feats) < 2:
        return {
            "meta": {"id": episode_id, "name": ep_dir.name, "title": title, "category": category, "frames": 0},
            "features": np.zeros((0, 18), dtype=np.float32),
            "next_features": np.zeros((0, 18), dtype=np.float32),
            "actions": np.zeros((0, 19), dtype=np.float32),
            "human_mask": np.zeros((0,), dtype=bool),
            "stuck_s": np.zeros((0,), dtype=np.float32),
            "episode_ids": np.zeros((0,), dtype=np.int32),
            "categories": np.array([], dtype="<U16"),
        }

    feat_arr = np.stack(feats, axis=0)
    act_arr = np.stack(acts, axis=0)
    human_arr = np.array(human_flags, dtype=bool)
    stuck_arr = np.array(stuck_secs, dtype=np.float32)

    # Align transitions (s_t, a_t) -> s_{t+1}
    n = feat_arr.shape[0] - 1
    return {
        "meta": {
            "id": episode_id,
            "name": ep_dir.name,
            "title": title,
            "category": category,
            "frames": n,
            "human_frames": int(human_arr[:-1].sum()),
            "extract_sec": round(elapsed, 2),
            "ms_per_frame": round((elapsed * 1000.0) / max(1, n), 3),
        },
        "features": feat_arr[:-1],
        "next_features": feat_arr[1:],
        "actions": act_arr[:-1],
        "human_mask": human_arr[:-1],
        "stuck_s": stuck_arr[:-1],
        "episode_ids": np.full((n,), episode_id, dtype=np.int32),
        "categories": np.full((n,), category, dtype="<U16"),
    }


DEFAULT_VERIFIED_ON_FOOT_TRACES = ("decision_trace_20261218_080324.jsonl",)


def discover_on_foot_traces(
    logs_dir: Path | None,
    trace_names: tuple[str, ...] | None = DEFAULT_VERIFIED_ON_FOOT_TRACES,
) -> list[Path]:
    """Find verified decision_trace_*.jsonl logs that contain verified on_foot frames."""
    if logs_dir is None or not logs_dir.exists():
        return []
    if trace_names:
        explicit = [logs_dir / name for name in trace_names if (logs_dir / name).is_file()]
        if explicit:
            return explicit
    traces: list[Path] = []
    for p in sorted(logs_dir.glob("decision_trace_*.jsonl")):
        if p.is_file():
            traces.append(p)
    return traces


def _trace_action_to_vec(row: dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Convert trace humanAction/aiAction dict into a 19-dim DualSense vector."""
    human_act = row.get("humanAction") if isinstance(row.get("humanAction"), dict) else {}
    ai_act = row.get("aiAction") if isinstance(row.get("aiAction"), dict) else {}
    is_human = bool(human_act.get("active", False))
    src = human_act if is_human else ai_act
    act_vec = np.zeros(19, dtype=np.float32)
    # Stick axes may be raw int16 [-32768..32767] or normalized [-1..1]
    def _norm_stick(val: Any) -> float:
        v = float(val or 0.0)
        if abs(v) > 1.5:
            v = v / 32767.0
        return float(np.clip(v, -1.0, 1.0))

    act_vec[0] = _norm_stick(src.get("lx", 0.0))
    act_vec[1] = _norm_stick(src.get("ly", 0.0))
    act_vec[2] = _norm_stick(src.get("rx", 0.0))
    act_vec[3] = _norm_stick(src.get("ry", 0.0))
    # For verified on_foot frames, R2 and L2 are strictly 0.0
    act_vec[4] = 0.0
    act_vec[5] = 0.0
    return act_vec, is_human


def extract_on_foot_trace(
    trace_path: Path,
    episode_id: int,
    extractor: MinimapStateExtractor,
    max_frames: int = 0,
) -> dict[str, Any]:
    """Ingest verified on_foot frames (cvMode=='on_foot' & activeBranch=='on_foot_cv') from a decision trace."""
    extractor.reset()
    feats: list[np.ndarray] = []
    acts: list[np.ndarray] = []
    human_flags: list[bool] = []
    stuck_secs: list[float] = []
    prev_epoch: float | None = None
    t0 = time.perf_counter()

    with open(trace_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("cvMode") != "on_foot" or row.get("activeBranch") != "on_foot_cv":
                continue
            img_path_str = row.get("frameImagePath")
            if not img_path_str:
                continue
            img_path = Path(img_path_str)
            if not img_path.exists():
                continue
            frame_bgr = cv2.imread(str(img_path))
            if frame_bgr is None or frame_bgr.size == 0:
                continue

            epoch = float(row.get("epochSec", 0.0) or 0.0)
            if prev_epoch is not None and epoch > prev_epoch:
                dt = float(np.clip(epoch - prev_epoch, 1.0 / 60.0, 1.0))
            else:
                dt = 0.5
            prev_epoch = epoch

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            st = extractor.extract(frame_rgb, dt=dt)
            act_vec, is_human = _trace_action_to_vec(row)

            feats.append(st.to_extended_feature_vector())
            acts.append(act_vec)
            human_flags.append(is_human)
            stuck_secs.append(float(extractor.stuck_seconds))
            if max_frames > 0 and len(feats) >= max_frames:
                break

    elapsed = time.perf_counter() - t0
    if len(feats) < 2:
        return {
            "meta": {"id": episode_id, "name": trace_path.name, "title": f"trace:{trace_path.stem}", "category": "on_foot", "frames": 0},
            "features": np.zeros((0, 18), dtype=np.float32),
            "next_features": np.zeros((0, 18), dtype=np.float32),
            "actions": np.zeros((0, 19), dtype=np.float32),
            "human_mask": np.zeros((0,), dtype=bool),
            "stuck_s": np.zeros((0,), dtype=np.float32),
            "episode_ids": np.zeros((0,), dtype=np.int32),
            "categories": np.array([], dtype="<U16"),
        }

    feat_arr = np.stack(feats, axis=0)
    act_arr = np.stack(acts, axis=0)
    human_arr = np.array(human_flags, dtype=bool)
    stuck_arr = np.array(stuck_secs, dtype=np.float32)
    n = feat_arr.shape[0] - 1

    return {
        "meta": {
            "id": episode_id,
            "name": trace_path.name,
            "title": f"on_foot_trace:{trace_path.stem}",
            "category": "on_foot",
            "frames": n,
            "human_frames": int(human_arr[:-1].sum()),
            "extract_sec": round(elapsed, 2),
            "ms_per_frame": round((elapsed * 1000.0) / max(1, n), 3),
        },
        "features": feat_arr[:-1],
        "next_features": feat_arr[1:],
        "actions": act_arr[:-1],
        "human_mask": human_arr[:-1],
        "stuck_s": stuck_arr[:-1],
        "episode_ids": np.full((n,), episode_id, dtype=np.int32),
        "categories": np.full((n,), "on_foot", dtype="<U16"),
    }


def build_video_dataset(
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    stride: int = 1,
    max_frames_per_ep: int = 0,
    logs_dir: Path | None = DEFAULT_LOGS_DIR,
) -> dict[str, Any]:
    """Extract all recorded episodes + verified on_foot trace frames into a single fast .npz dataset + summary JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = discover_episodes(datasets_dir)
    extractor = MinimapStateExtractor()

    chunks: list[dict[str, Any]] = []
    ep_metas: list[dict[str, Any]] = []
    next_ep_id = 0
    for ep_dir in episodes:
        chunk = extract_episode(ep_dir, episode_id=next_ep_id, extractor=extractor, stride=stride, max_frames=max_frames_per_ep)
        ep_metas.append(chunk["meta"])
        if chunk["features"].shape[0] > 0:
            chunks.append(chunk)
        next_ep_id += 1

    for trace_path in discover_on_foot_traces(logs_dir):
        chunk = extract_on_foot_trace(trace_path, episode_id=next_ep_id, extractor=extractor, max_frames=max_frames_per_ep)
        if chunk["features"].shape[0] > 0:
            ep_metas.append(chunk["meta"])
            chunks.append(chunk)
            next_ep_id += 1

    if not chunks:
        summary = {"total_transitions": 0, "episodes": ep_metas, "npz_path": ""}
        (out_dir / "video_replay_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    features = np.concatenate([c["features"] for c in chunks], axis=0)
    next_features = np.concatenate([c["next_features"] for c in chunks], axis=0)
    actions = np.concatenate([c["actions"] for c in chunks], axis=0)
    human_mask = np.concatenate([c["human_mask"] for c in chunks], axis=0)
    stuck_s = np.concatenate([c["stuck_s"] for c in chunks], axis=0)
    episode_ids = np.concatenate([c["episode_ids"] for c in chunks], axis=0)
    categories = np.concatenate([c["categories"] for c in chunks], axis=0)

    npz_path = out_dir / "video_replay_dataset.npz"
    np.savez_compressed(
        npz_path,
        features=features,
        next_features=next_features,
        actions=actions,
        human_mask=human_mask,
        stuck_s=stuck_s,
        episode_ids=episode_ids,
        categories=categories,
    )

    summary = {
        "total_transitions": int(features.shape[0]),
        "human_transitions": int(human_mask.sum()),
        "feature_dim": int(features.shape[1]),
        "action_dim": int(actions.shape[1]),
        "stride": stride,
        "npz_path": str(npz_path),
        "episodes": ep_metas,
    }
    (out_dir / "video_replay_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build System 0 replay & dynamics dataset from recorded MP4 videos.")
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    summary = build_video_dataset(
        datasets_dir=args.datasets_dir,
        out_dir=args.out_dir,
        stride=args.stride,
        max_frames_per_ep=args.max_frames,
        logs_dir=args.logs_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
