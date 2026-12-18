#!/usr/bin/env python3
"""Offline Replay Evaluation Harness (`replay_eval.py`).

Evaluates one or more PolicyBackends (built-in names or `.py` candidate paths)
on recorded PS5AIStudio `datasets/` episodes (with Remote Play latency alignment d),
or on a deterministic synthetic GTA 6 minimap benchmark (`--synthetic`).

Reports per-backend:
  - composite_score (lower is better; weighted MAE + sharp-turn penalty + jerk)
  - mae_steer, mae_throttle, mae_brake
  - sharp_turn_mae (frames where |human_steer| >= 0.45)
  - jerk (mean |delta steer| per tick)
  - p99_ms (99th percentile CPU inference latency in ms)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from policy_studio.extractors.minimap_state import MinimapStateExtractor
from policy_studio.policies.base import ActionStep, ObsPacket, PolicyBackend, SceneState
from policy_studio.policies.registry import PolicyRegistry, load_policy_from_file


@dataclass
class EvalSample:
    frame_rgb: np.ndarray | None
    state: SceneState
    target: ActionStep
    prev_stuck_s: float = 0.0


@dataclass
class EvalMetrics:
    backend: str
    samples: int
    composite_score: float
    mae_steer: float
    mae_throttle: float
    mae_brake: float
    sharp_turn_mae: float
    jerk: float
    p99_ms: float
    passed_latency_gate: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_recorded_episodes(
    datasets_dir: Path,
    latency_frames_d: int = 3,
    max_frames: int = 0,
) -> list[list[EvalSample]]:
    """Load PS5AIStudio Training Mode episodes (`datasets/<ts>_<title>/`)."""
    extractor = MinimapStateExtractor()
    episodes: list[list[EvalSample]] = []
    if not datasets_dir.exists():
        return episodes

    ep_dirs = sorted(
        p for p in datasets_dir.iterdir()
        if p.is_dir() and (p / "frames.mp4").exists() and (p / "actions.jsonl").exists()
    )
    total = 0
    for ep_dir in ep_dirs:
        extractor.reset()
        actions_raw = [
            json.loads(line)
            for line in (ep_dir / "actions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cap = cv2.VideoCapture(str(ep_dir / "frames.mp4"))
        frames: list[np.ndarray] = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()

        d = max(0, latency_frames_d)
        n = min(len(frames), len(actions_raw)) - d
        if n <= 5:
            continue

        ep_samples: list[EvalSample] = []
        for i in range(n):
            rgb = frames[i]
            act_row = actions_raw[i + d]
            # Support both 19-dim list `action` or named fields `left_x`, `r2`, `l2`
            if "action" in act_row and isinstance(act_row["action"], list):
                target = ActionStep.from_dualsense_19dim(act_row["action"])
            else:
                lx = float(act_row.get("left_x", act_row.get("lx", 0.0)))
                if abs(lx) > 1.5:
                    lx /= 32767.0
                r2 = float(act_row.get("r2_state", act_row.get("r2", 0.0)))
                if r2 > 1.5:
                    r2 /= 255.0
                l2 = float(act_row.get("l2_state", act_row.get("l2", 0.0)))
                if l2 > 1.5:
                    l2 /= 255.0
                target = ActionStep(steer=lx, throttle=r2, brake=l2).clamped()

            st = extractor.extract(rgb, dt=1.0 / 30.0)
            ep_samples.append(
                EvalSample(
                    frame_rgb=rgb,
                    state=st,
                    target=target,
                    prev_stuck_s=extractor.stuck_seconds,
                )
            )
            total += 1
            if max_frames > 0 and total >= max_frames:
                break
        episodes.append(ep_samples)
        if max_frames > 0 and total >= max_frames:
            break
    return episodes


def build_synthetic_benchmark(num_steps: int = 300) -> list[list[EvalSample]]:
    """Deterministic Vice City synthetic benchmark (straight, S-curves, hairpin, obstacle, stuck)."""
    samples: list[EvalSample] = []
    for i in range(num_steps):
        t = i / 30.0
        # Piecewise road geometry: straight -> sweeping S-turn -> sharp hairpin -> obstacle brake
        if i < 60:
            dx_n, dx_m, dx_f = 0.02 * math.sin(t * 2.0), 0.03 * math.sin(t * 2.0), 0.04 * math.sin(t * 2.0)
            block = 0.08
            motion = 0.08
        elif i < 160:
            dx_n = 0.35 * math.sin((i - 60) * 0.08)
            dx_m = 0.45 * math.sin((i - 60) * 0.08 + 0.3)
            dx_f = 0.55 * math.sin((i - 60) * 0.08 + 0.6)
            block = 0.15
            motion = 0.065
        elif i < 230:
            # Sharp right hairpin
            phase = min(1.0, (i - 160) / 25.0)
            dx_n = 0.55 * phase
            dx_m = 0.78 * phase
            dx_f = 0.92 * phase
            block = 0.20
            motion = 0.045
        else:
            # Approaching stopped traffic ahead
            dx_n, dx_m, dx_f = 0.0, 0.0, 0.0
            block = min(0.95, 0.25 + (i - 230) * 0.02)
            motion = max(0.005, 0.05 - (i - 230) * 0.001)

        heading = math.atan2(dx_f - dx_n, 0.55)
        st = SceneState(
            route_dx=(dx_n, dx_m, dx_f),
            route_heading_err=heading,
            has_active_route=True,
            route_confidence=1.0,
            wanted_alert=False,
            motion_energy=motion,
            front_block_score=block,
        )

        # Reference expert driving behavior
        curv = abs(dx_f - dx_n)
        exp_steer = float(np.clip(0.95 * (0.5 * dx_n + 0.35 * dx_m + 0.15 * dx_f) + 0.38 * math.sin(heading), -1.0, 1.0))
        exp_throttle = float(np.clip(0.76 - 0.60 * max(curv, abs(exp_steer)), 0.18, 0.80))
        exp_brake = 0.0
        if curv > 0.68 or abs(exp_steer) > 0.72:
            exp_throttle *= 0.30
            exp_brake = 0.45
        if block > 0.62:
            exp_throttle = 0.0
            exp_brake = min(0.90, (block - 0.50) * 1.8)

        samples.append(
            EvalSample(
                frame_rgb=None,
                state=st,
                target=ActionStep(steer=exp_steer, throttle=exp_throttle, brake=exp_brake),
                prev_stuck_s=0.0,
            )
        )
    return [samples]


def evaluate_backend(
    backend: PolicyBackend,
    episodes: list[list[EvalSample]],
    latency_budget_ms: float = 2.0,
) -> EvalMetrics:
    steer_errs: list[float] = []
    throt_errs: list[float] = []
    brake_errs: list[float] = []
    sharp_errs: list[float] = []
    jerks: list[float] = []
    latencies_ms: list[float] = []

    seq = 0
    for ep in episodes:
        backend.reset()
        prev_steer = 0.0
        for sample in ep:
            seq += 1
            obs = ObsPacket(
                seq=seq,
                monotonic_ns=seq * 33_333_333,
                frame_rgb=sample.frame_rgb,
                state=sample.state,
                prev_stuck_s=sample.prev_stuck_s,
            )
            t0 = time.perf_counter()
            steps = backend.infer(obs)
            ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(ms)

            pred = steps[0].clamped() if steps else ActionStep()
            se = abs(pred.steer - sample.target.steer)
            te = abs(pred.throttle - sample.target.throttle)
            be = abs(pred.brake - sample.target.brake)

            steer_errs.append(se)
            throt_errs.append(te)
            brake_errs.append(be)
            if abs(sample.target.steer) >= 0.45:
                sharp_errs.append(se)

            jerks.append(abs(pred.steer - prev_steer))
            prev_steer = pred.steer

    mae_s = float(np.mean(steer_errs)) if steer_errs else 0.0
    mae_t = float(np.mean(throt_errs)) if throt_errs else 0.0
    mae_b = float(np.mean(brake_errs)) if brake_errs else 0.0
    sharp = float(np.mean(sharp_errs)) if sharp_errs else mae_s
    jerk = float(np.mean(jerks)) if jerks else 0.0
    p99 = float(np.percentile(latencies_ms, 99)) if latencies_ms else 0.0

    # Composite objective: emphasize steering + sharp turns + throttle/brake + smoothness
    composite = 0.40 * mae_s + 0.25 * sharp + 0.15 * mae_t + 0.12 * mae_b + 0.08 * jerk

    return EvalMetrics(
        backend=backend.name,
        samples=len(steer_errs),
        composite_score=round(composite, 5),
        mae_steer=round(mae_s, 5),
        mae_throttle=round(mae_t, 5),
        mae_brake=round(mae_b, 5),
        sharp_turn_mae=round(sharp, 5),
        jerk=round(jerk, 5),
        p99_ms=round(p99, 4),
        passed_latency_gate=(p99 <= latency_budget_ms),
    )


def resolve_backend(spec: str, registry: PolicyRegistry) -> PolicyBackend:
    p = Path(spec)
    if p.suffix == ".py" and p.exists():
        b = load_policy_from_file(p)
        b.name = p.stem
        return b
    return registry.get(spec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Replay Evaluation Harness for PolicyStudio")
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "datasets",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["s0_handcraft", "s0_distilled", "s0_hybrid_residual"],
        help="Backend names or .py candidate file paths to compare",
    )
    parser.add_argument("--latency-frames", type=int, default=3)
    parser.add_argument("--latency-budget-ms", type=float, default=2.0)
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic GTA 6 benchmark")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of ASCII table")
    args = parser.parse_args()

    episodes = [] if args.synthetic else load_recorded_episodes(args.datasets_dir, args.latency_frames)
    source_label = f"datasets ({len(episodes)} episodes)"
    if not episodes:
        episodes = build_synthetic_benchmark()
        source_label = "synthetic GTA6 benchmark (300 ticks)"

    registry = PolicyRegistry()
    results: list[EvalMetrics] = []
    for spec in args.backends:
        backend = resolve_backend(spec, registry)
        results.append(evaluate_backend(backend, episodes, latency_budget_ms=args.latency_budget_ms))

    results.sort(key=lambda r: r.composite_score)

    if args.json:
        print(json.dumps({"source": source_label, "results": [r.to_dict() for r in results]}, indent=2))
        return

    print(f"\n=== PolicyStudio Offline Replay Eval [{source_label}] ===")
    header = f"{'Rank':<5} {'Backend':<22} {'Score':>8} {'SteerMAE':>9} {'SharpMAE':>9} {'ThrotMAE':>9} {'BrakeMAE':>9} {'Jerk':>8} {'P99ms':>8} {'Gate':>6}"
    print(header)
    print("-" * len(header))
    for idx, r in enumerate(results, start=1):
        gate = "PASS" if r.passed_latency_gate else "SLOW"
        print(
            f"{idx:<5} {r.backend:<22} {r.composite_score:>8.4f} {r.mae_steer:>9.4f} "
            f"{r.sharp_turn_mae:>9.4f} {r.mae_throttle:>9.4f} {r.mae_brake:>9.4f} "
            f"{r.jerk:>8.4f} {r.p99_ms:>8.3f} {gate:>6}"
        )


if __name__ == "__main__":
    main()
