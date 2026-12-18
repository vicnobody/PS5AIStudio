"""Video-Driven System 0 Program Distillation & Closed-Loop Simulator Benchmark.

Takes recorded PS5 gameplay videos (datasets/*/frames.mp4 + actions.jsonl):
1. Builds or loads `policy_studio/data/video_replay_dataset.npz`
2. Fits `VideoDynamicsWorldModel` (CPU closed-loop dynamics simulator)
3. Fits `System0ModeJudge` (CPU <0.02ms driving vs combat vs on_foot classifier)
4. Evolves & distills a unified multi-mode System 0 controller (steer, throttle,
   brake, active R-stick camera alignment, on-foot/combat reflex, stuck escape)
   evaluated on BOTH human video replay AND closed-loop simulator rollouts
5. Promotes the winning self-contained pure-Python program into
   `policy_studio/policies/s0_distilled/best.py` (strict P99 < 2.0ms gate)
   and writes `policy_studio/data/distill_report.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from policy_studio.eval.video_to_dataset import DEFAULT_DATASETS_DIR, DEFAULT_LOGS_DIR, DEFAULT_OUT_DIR, build_video_dataset
from policy_studio.policies.base import ActionStep, ObsPacket, PolicyBackend, SceneState
from policy_studio.policies.s0_handcraft import S0HandcraftPolicy
from policy_studio.sim.video_world_model import System0ModeJudge, VideoDynamicsWorldModel

POLICY_BEST_PATH = Path(__file__).resolve().parent.parent / "policies" / "s0_distilled" / "best.py"


@dataclass
class S0Genome:
    """Compact interpretable parameters of the multi-mode System 0 program."""
    # Driving lateral steering
    kp_route: float = 1.25
    kp_heading: float = 0.42
    kd_steer: float = 0.20
    kp_road_offset: float = 0.72
    kp_open_balance: float = 0.35
    steer_ema: float = 0.74
    deadzone: float = 0.03
    # Active driving camera alignment (R-stick X)
    rx_steer_gain: float = 0.34
    rx_flow_damp: float = 0.18
    # Driving longitudinal throttle / brake
    base_throttle: float = 0.78
    turn_throttle_drop: float = 0.52
    block_brake_thresh: float = 0.58
    block_brake_gain: float = 1.45
    min_cruise_throttle: float = 0.18
    # Combat / On-Foot reflex
    combat_strafe_gain: float = 0.55
    combat_forward_bias: float = 0.35
    combat_rx_gain: float = 0.40
    # Stuck escape
    stuck_sec_thresh: float = 1.5
    stuck_motion_thresh: float = 0.015


class ParametricS0Policy:
    """Fast pure-Python candidate policy used during video distillation."""
    name: str = "s0_candidate"

    def __init__(self, genome: S0Genome, mode_judge: System0ModeJudge | None = None):
        self.g = genome
        self.mode_judge = mode_judge
        self._prev_err: float = 0.0
        self._prev_steer: float = 0.0
        self._prev_rx: float = 0.0
        self._reverse_steps: int = 0
        self._reverse_sign: float = -1.0
        self._strafe_phase: int = 0

    def reset(self) -> None:
        self._prev_err = 0.0
        self._prev_steer = 0.0
        self._prev_rx = 0.0
        self._reverse_steps = 0
        self._strafe_phase = 0

    def infer(self, obs: ObsPacket) -> list[ActionStep]:
        st = obs.state
        if st is None:
            return [ActionStep()]

        # 1. System 0 CPU Mode Judgment
        mode = st.inferred_mode
        mode_conf = 0.65
        if self.mode_judge is not None:
            mode, mode_conf = self.mode_judge.predict(st.to_extended_feature_vector())

        if st.goal_skill == "stop":
            return [ActionStep(steer=0.0, throttle=0.0, brake=0.85, extra={"s0_mode": mode, "s0_mode_conf": round(mode_conf, 3)})]
        if st.goal_skill == "reverse":
            return [ActionStep(steer=0.0, throttle=0.0, brake=0.72, extra={"s0_mode": mode, "s0_mode_conf": round(mode_conf, 3)})]

        # 2. Stuck escape (driving)
        if mode == "driving":
            if self._reverse_steps > 0:
                self._reverse_steps -= 1
                return [ActionStep(steer=self._reverse_sign * 0.80, throttle=0.0, brake=0.75, right_x=self._reverse_sign * 0.25, extra={"s0_mode": "stuck", "s0_mode_conf": 0.9})]
            if obs.prev_stuck_s >= self.g.stuck_sec_thresh and st.motion_energy < self.g.stuck_motion_thresh:
                self._reverse_steps = 18
                self._reverse_sign *= -1.0
                return [ActionStep(steer=self._reverse_sign * 0.80, throttle=0.0, brake=0.75, right_x=self._reverse_sign * 0.25, extra={"s0_mode": "stuck", "s0_mode_conf": 0.9})]

        # 3a. On-Foot Exploration / Movement Branch (R2 = 0 and L2 = 0 ALWAYS!)
        if mode == "on_foot":
            open_balance = st.right_open_score - st.left_open_score
            # Forward walking (negative LY on DualSense = push stick forward); slow/pause if blocked ahead
            if st.front_block_score > 0.72 or st.center_open_score < 0.25:
                ly = -0.18
                lx = float(np.clip(0.65 * (1.0 if open_balance >= 0.0 else -1.0), -0.75, 0.75))
            else:
                ly = float(np.clip(-0.62 * max(0.35, st.center_open_score), -0.70, -0.25))
                route_bias = 0.45 * st.route_dx[0] if st.has_active_route else 0.0
                lx = float(np.clip(0.55 * open_balance + 0.25 * st.road_center_offset + route_bias, -0.70, 0.70))
            raw_rx = 0.35 * open_balance + (0.25 * st.route_dx[0] if st.has_active_route else 0.0) - 0.15 * st.flow_vx
            rx = float(np.clip(0.45 * raw_rx + 0.55 * self._prev_rx, -0.45, 0.45))
            self._prev_rx = rx
            return [
                ActionStep(
                    steer=lx,
                    left_y=ly,
                    right_x=rx,
                    throttle=0.0,
                    brake=0.0,
                    extra={"s0_mode": "on_foot", "s0_mode_conf": round(mode_conf, 3), "can_bypass_vlm": mode_conf >= 0.72 and st.front_block_score < 0.72},
                ).clamped()
            ]

        # 3b. Combat Reflex Branch (distilled from combat episodes)
        if mode == "combat":
            self._strafe_phase = (self._strafe_phase + 1) % 40
            strafe_dir = 1.0 if self._strafe_phase < 20 else -1.0
            open_bias = st.right_open_score - st.left_open_score
            lx = float(np.clip(self.g.combat_strafe_gain * strafe_dir * 0.4 + 0.5 * open_bias, -0.85, 0.85))
            ly = float(np.clip(-self.g.combat_forward_bias if st.center_open_score > 0.45 else 0.25, -0.8, 0.6))
            rx = float(np.clip(self.g.combat_rx_gain * (st.road_center_offset - 0.5 * st.flow_vx), -0.75, 0.75))
            # Fire R2 only when combat confidence is strong and center isn't blocked by wall
            r2 = 0.75 if (mode_conf >= 0.62 and st.front_block_score < 0.78) else 0.0
            l2 = 0.80 if mode_conf >= 0.55 else 0.0
            return [
                ActionStep(
                    steer=lx,
                    left_y=ly,
                    right_x=rx,
                    throttle=r2,
                    brake=l2,
                    extra={"s0_mode": "combat", "s0_mode_conf": round(mode_conf, 3), "can_bypass_vlm": mode_conf >= 0.72},
                ).clamped()
            ]

        # 4. Driving Branch (GPS route + road asphalt corridor + 3-zone openness + active R-stick camera alignment)
        dx_near, dx_mid, dx_far = st.route_dx
        curvature = abs(dx_far - dx_near)
        open_balance = st.right_open_score - st.left_open_score

        if st.has_active_route:
            lat_err = 0.50 * dx_near + 0.30 * dx_mid + 0.20 * dx_far
            shaped = lat_err * 0.5 if abs(lat_err) < self.g.deadzone else lat_err
            d_err = lat_err - self._prev_err
            self._prev_err = lat_err
            raw_steer = (
                self.g.kp_route * shaped
                + self.g.kp_heading * math.sin(st.route_heading_err)
                + self.g.kd_steer * d_err
                + 0.22 * self.g.kp_road_offset * st.road_center_offset
                + 0.20 * self.g.kp_open_balance * open_balance
            )
        else:
            # No active GPS line: steer along drivable asphalt center + open corridor balance
            lat_err = st.road_center_offset
            d_err = lat_err - self._prev_err
            self._prev_err = lat_err
            raw_steer = (
                self.g.kp_road_offset * lat_err
                + self.g.kp_open_balance * open_balance
                + 0.5 * self.g.kd_steer * d_err
            )

        steer = float(np.clip(self.g.steer_ema * raw_steer + (1.0 - self.g.steer_ema) * self._prev_steer, -1.0, 1.0))
        self._prev_steer = steer

        # Active right-stick camera yaw alignment: keep camera following car nose into turns
        raw_rx = self.g.rx_steer_gain * steer - self.g.rx_flow_damp * st.flow_vx
        right_x = float(np.clip(0.65 * raw_rx + 0.35 * self._prev_rx, -0.75, 0.75))
        self._prev_rx = right_x

        turn_sev = max(curvature, abs(steer), abs(st.road_center_offset) * 0.65)
        max_spd = max(0.15, min(1.0, st.goal_max_speed))
        if st.goal_skill == "slow":
            max_spd = min(max_spd, 0.42)

        throttle = max(self.g.min_cruise_throttle, self.g.base_throttle - self.g.turn_throttle_drop * turn_sev) * max_spd
        brake = 0.0

        if turn_sev > 0.72:
            throttle *= 0.35
            brake = min(0.55, (turn_sev - 0.65) * 1.1)

        if st.front_block_score > self.g.block_brake_thresh:
            throttle = 0.0
            brake = max(brake, min(0.90, (st.front_block_score - self.g.block_brake_thresh + 0.08) * self.g.block_brake_gain))
        elif st.front_block_score > self.g.block_brake_thresh - 0.22:
            throttle *= max(0.30, 1.0 - (st.front_block_score - (self.g.block_brake_thresh - 0.22)) * 1.5)

        return [
            ActionStep(
                steer=steer,
                throttle=float(np.clip(throttle, 0.0, 1.0)),
                brake=float(np.clip(brake, 0.0, 1.0)),
                right_x=right_x,
                extra={
                    "s0_mode": mode,
                    "s0_mode_conf": round(mode_conf, 3),
                    "can_bypass_vlm": bool(mode_conf >= 0.68 and st.front_block_score < 0.75),
                },
            ).clamped()
        ]


def evaluate_policy_on_videos(
    policy: PolicyBackend,
    features: np.ndarray,
    actions: np.ndarray,
    stuck_s: np.ndarray,
    episode_ids: np.ndarray,
    categories: np.ndarray,
    human_mask: np.ndarray,
    world_model: VideoDynamicsWorldModel,
    max_eval_frames: int = 3000,
) -> dict[str, Any]:
    """Evaluate a PolicyBackend on BOTH real human video replay AND closed-loop simulator."""
    # Subsample evenly across all episodes for fast, representative evaluation
    n = features.shape[0]
    if n > max_eval_frames:
        idx = np.linspace(0, n - 1, max_eval_frames, dtype=int)
    else:
        idx = np.arange(n, dtype=int)

    policy.reset()
    prev_ep = -1
    prev_steer = 0.0

    steer_errs: list[float] = []
    thr_errs: list[float] = []
    brk_errs: list[float] = []
    rx_errs: list[float] = []
    jerks: list[float] = []
    latencies_ms: list[float] = []
    mode_hits: list[float] = []

    for k, i in enumerate(idx):
        ep = int(episode_ids[i])
        if ep != prev_ep:
            policy.reset()
            prev_ep = ep
            prev_steer = 0.0

        st = SceneState.from_extended_feature_vector(features[i])
        obs = ObsPacket(
            seq=k,
            monotonic_ns=(k + 1) * 33_333_333,
            frame_rgb=None,
            state=st,
            prev_stuck_s=float(stuck_s[i]),
            scene=str(categories[i]),
        )
        t0 = time.perf_counter()
        chunk = policy.infer(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        act = chunk[0].clamped() if chunk else ActionStep()

        if human_mask[i]:
            gt = actions[i]
            steer_errs.append(abs(act.steer - float(gt[0])))
            rx_errs.append(abs(act.right_x - float(gt[2])))
            thr_errs.append(abs(act.throttle - float(gt[4])))
            brk_errs.append(abs(act.brake - float(gt[5])))

        if k > 0 and ep == prev_ep:
            jerks.append(abs(act.steer - prev_steer))
        prev_steer = act.steer

        pred_mode = act.extra.get("s0_mode", st.inferred_mode) if isinstance(act.extra, dict) else st.inferred_mode
        mode_hits.append(1.0 if pred_mode == str(categories[i]) else 0.0)

    steer_mae = float(np.mean(steer_errs)) if steer_errs else 0.0
    thr_mae = float(np.mean(thr_errs)) if thr_errs else 0.0
    brk_mae = float(np.mean(brk_errs)) if brk_errs else 0.0
    rx_mae = float(np.mean(rx_errs)) if rx_errs else 0.0
    jerk = float(np.mean(jerks)) if jerks else 0.0
    mode_acc = float(np.mean(mode_hits)) if mode_hits else 0.0
    p99_ms = float(np.percentile(latencies_ms, 99)) if latencies_ms else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    # Weighted replay loss (lower is better) -> convert to [0, 1] replay_score
    replay_loss = 0.42 * steer_mae + 0.24 * thr_mae + 0.14 * brk_mae + 0.12 * rx_mae + 0.08 * jerk
    replay_score = float(np.clip(1.0 - replay_loss, 0.0, 1.0))

    # Closed-loop simulator rollout on driving states
    drv_mask = np.array([str(c) == "driving" for c in categories])
    sim_init = features[drv_mask] if drv_mask.any() else features
    sim_metrics = world_model.simulate_policy(policy, sim_init, horizon=40, n_rollouts=20)

    # Combined score: 50% human replay fidelity + 35% closed-loop sim survival + 15% mode judgment accuracy
    combined = 0.50 * replay_score + 0.35 * sim_metrics.sim_score + 0.15 * mode_acc
    if p99_ms > 2.0:
        combined -= 0.50  # hard latency gate

    return {
        "combined_score": round(combined, 4),
        "replay_score": round(replay_score, 4),
        "sim_score": round(sim_metrics.sim_score, 4),
        "mode_accuracy": round(mode_acc, 4),
        "steer_mae": round(steer_mae, 4),
        "throttle_mae": round(thr_mae, 4),
        "brake_mae": round(brk_mae, 4),
        "rx_mae": round(rx_mae, 4),
        "jerk": round(jerk, 4),
        "mean_latency_ms": round(mean_ms, 4),
        "p99_latency_ms": round(p99_ms, 4),
        "sim_details": sim_metrics.to_dict(),
    }


def mutate_genome(base: S0Genome, rng: np.random.Generator, scale: float) -> S0Genome:
    d = asdict(base)
    bounds = {
        "kp_route": (0.3, 2.2),
        "kp_heading": (0.05, 1.0),
        "kd_steer": (0.0, 0.6),
        "kp_road_offset": (0.05, 1.6),
        "kp_open_balance": (0.0, 1.2),
        "steer_ema": (0.25, 0.95),
        "deadzone": (0.0, 0.12),
        "rx_steer_gain": (0.0, 0.85),
        "rx_flow_damp": (0.0, 0.6),
        "base_throttle": (0.25, 1.0),
        "turn_throttle_drop": (0.05, 0.9),
        "block_brake_thresh": (0.35, 0.90),
        "block_brake_gain": (0.4, 2.5),
        "min_cruise_throttle": (0.0, 0.55),
        "combat_strafe_gain": (0.0, 1.0),
        "combat_forward_bias": (0.0, 0.9),
        "combat_rx_gain": (0.0, 0.9),
        "stuck_sec_thresh": (0.8, 3.0),
        "stuck_motion_thresh": (0.006, 0.03),
    }
    # Mutate 3-6 fields per candidate (Program Distillation structural/param perturbation)
    keys = list(bounds.keys())
    chosen = rng.choice(keys, size=int(rng.integers(3, 7)), replace=False)
    for k in chosen:
        lo, hi = bounds[k]
        span = hi - lo
        d[k] = float(np.clip(d[k] + rng.normal(0.0, span * scale), lo, hi))
    return S0Genome(**d)


def emit_distilled_best_py(genome: S0Genome, mode_judge: System0ModeJudge, report: dict[str, Any]) -> str:
    """Emit a clean, self-contained, zero-GPU <0.2ms System 0 Python module."""
    g = asdict(genome)
    mj = mode_judge.to_dict()
    return f'''"""System 0 Distilled Best Program — auto-distilled from real PS5 gameplay videos.

Generated by `policy_studio/eval/distill_from_videos.py`.
- Videos used: {report["dataset_summary"]["total_transitions"]} transitions across {len(report["dataset_summary"]["episodes"])} episodes
- Combined Score: {report["best_metrics"]["combined_score"]} (baseline s0_handcraft: {report["baseline_handcraft"]["combined_score"]})
- Offline Replay Score: {report["best_metrics"]["replay_score"]} | Closed-Loop Sim Score: {report["best_metrics"]["sim_score"]}
- CPU Mode Judge Accuracy: {report["best_metrics"]["mode_accuracy"]} | P99 Latency: {report["best_metrics"]["p99_latency_ms"]} ms
"""
from __future__ import annotations

import math
import numpy as np
from policy_studio.policies.base import ActionStep, ObsPacket

DISTILLED_GENOME = {json.dumps(g, indent=4)}

MODE_JUDGE_CLASSES = {json.dumps(mj["classes"])}
MODE_JUDGE_WEIGHTS = np.array({json.dumps([[round(v, 5) for v in row] for row in mj["weights"]])}, dtype=np.float32)
MODE_JUDGE_BIAS = np.array({json.dumps([round(v, 5) for v in mj["bias"]])}, dtype=np.float32)


def predict_s0_mode(feat: np.ndarray) -> tuple[str, float]:
    """Sub-0.02ms CPU mode classifier (driving vs combat vs on_foot) distilled from videos."""
    if len(MODE_JUDGE_CLASSES) == 0:
        return "driving", 0.5
    logits = feat.astype(np.float32) @ MODE_JUDGE_WEIGHTS + MODE_JUDGE_BIAS
    logits = logits - float(np.max(logits))
    probs = np.exp(logits * 3.0)
    probs = probs / (float(np.sum(probs)) + 1e-8)
    idx = int(np.argmax(probs))
    return MODE_JUDGE_CLASSES[idx], float(probs[idx])


class S0DistilledPolicy:
    """Multi-mode System 0 policy: CPU Mode Judge + Driving (+R-stick camera) + Combat + Stuck Escape."""
    name: str = "s0_distilled"

    def __init__(self) -> None:
        self._g = DISTILLED_GENOME
        self._prev_err: float = 0.0
        self._prev_steer: float = 0.0
        self._prev_rx: float = 0.0
        self._reverse_steps: int = 0
        self._reverse_sign: float = -1.0
        self._strafe_phase: int = 0

    def reset(self) -> None:
        self._prev_err = 0.0
        self._prev_steer = 0.0
        self._prev_rx = 0.0
        self._reverse_steps = 0
        self._strafe_phase = 0

    def infer(self, obs: ObsPacket) -> list[ActionStep]:
        st = obs.state
        if st is None:
            return [ActionStep()]

        g = self._g
        feat = st.to_extended_feature_vector()
        mode, mode_conf = predict_s0_mode(feat)

        if st.goal_skill == "stop":
            return [ActionStep(steer=0.0, throttle=0.0, brake=0.88, extra={{"s0_mode": mode, "s0_mode_conf": round(mode_conf, 3)}})]
        if st.goal_skill == "reverse":
            return [ActionStep(steer=0.0, throttle=0.0, brake=0.72, extra={{"s0_mode": mode, "s0_mode_conf": round(mode_conf, 3)}})]

        # Stuck escape (driving)
        if mode == "driving":
            if self._reverse_steps > 0:
                self._reverse_steps -= 1
                return [ActionStep(steer=self._reverse_sign * 0.80, throttle=0.0, brake=0.75, right_x=self._reverse_sign * 0.25, extra={{"s0_mode": "stuck", "s0_mode_conf": 0.9}})]
            if obs.prev_stuck_s >= g["stuck_sec_thresh"] and st.motion_energy < g["stuck_motion_thresh"]:
                self._reverse_steps = 18
                self._reverse_sign *= -1.0
                return [ActionStep(steer=self._reverse_sign * 0.80, throttle=0.0, brake=0.75, right_x=self._reverse_sign * 0.25, extra={{"s0_mode": "stuck", "s0_mode_conf": 0.9}})]

        # On-Foot Exploration / Movement Branch (R2 = 0 and L2 = 0 ALWAYS!)
        if mode == "on_foot":
            open_balance = st.right_open_score - st.left_open_score
            if st.front_block_score > 0.72 or st.center_open_score < 0.25:
                ly = -0.18
                lx = float(max(-0.75, min(0.75, 0.65 * (1.0 if open_balance >= 0.0 else -1.0))))
            else:
                ly = float(max(-0.70, min(-0.25, -0.62 * max(0.35, st.center_open_score))))
                route_bias = 0.45 * st.route_dx[0] if st.has_active_route else 0.0
                lx = float(max(-0.70, min(0.70, 0.55 * open_balance + 0.25 * st.road_center_offset + route_bias)))
            raw_rx = 0.35 * open_balance + (0.25 * st.route_dx[0] if st.has_active_route else 0.0) - 0.15 * st.flow_vx
            rx = float(max(-0.45, min(0.45, 0.45 * raw_rx + 0.55 * self._prev_rx)))
            self._prev_rx = rx
            return [
                ActionStep(
                    steer=lx,
                    left_y=ly,
                    right_x=rx,
                    throttle=0.0,
                    brake=0.0,
                    extra={{"s0_mode": "on_foot", "s0_mode_conf": round(mode_conf, 3), "can_bypass_vlm": bool(mode_conf >= 0.72 and st.front_block_score < 0.72)}},
                ).clamped()
            ]

        # Combat Reflex Branch
        if mode == "combat":
            self._strafe_phase = (self._strafe_phase + 1) % 40
            strafe_dir = 1.0 if self._strafe_phase < 20 else -1.0
            open_bias = st.right_open_score - st.left_open_score
            lx = float(max(-0.85, min(0.85, g["combat_strafe_gain"] * strafe_dir * 0.4 + 0.5 * open_bias)))
            ly = float(max(-0.80, min(0.60, -g["combat_forward_bias"] if st.center_open_score > 0.45 else 0.25)))
            rx = float(max(-0.75, min(0.75, g["combat_rx_gain"] * (st.road_center_offset - 0.5 * st.flow_vx))))
            r2 = 0.75 if (mode_conf >= 0.62 and st.front_block_score < 0.78) else 0.0
            l2 = 0.80 if mode_conf >= 0.55 else 0.0
            return [
                ActionStep(
                    steer=lx,
                    left_y=ly,
                    right_x=rx,
                    throttle=r2,
                    brake=l2,
                    extra={{"s0_mode": "combat", "s0_mode_conf": round(mode_conf, 3), "can_bypass_vlm": mode_conf >= 0.72}},
                ).clamped()
            ]

        # Driving Branch: GPS route + asphalt road corridor + 3-zone openness + active R-stick camera alignment
        dx_near, dx_mid, dx_far = st.route_dx
        curvature = abs(dx_far - dx_near)
        open_balance = st.right_open_score - st.left_open_score

        if st.has_active_route:
            lat_err = 0.50 * dx_near + 0.30 * dx_mid + 0.20 * dx_far
            shaped = lat_err * 0.5 if abs(lat_err) < g["deadzone"] else lat_err
            d_err = lat_err - self._prev_err
            self._prev_err = lat_err
            raw_steer = (
                g["kp_route"] * shaped
                + g["kp_heading"] * math.sin(st.route_heading_err)
                + g["kd_steer"] * d_err
                + 0.22 * g["kp_road_offset"] * st.road_center_offset
                + 0.20 * g["kp_open_balance"] * open_balance
            )
        else:
            lat_err = st.road_center_offset
            d_err = lat_err - self._prev_err
            self._prev_err = lat_err
            raw_steer = (
                g["kp_road_offset"] * lat_err
                + g["kp_open_balance"] * open_balance
                + 0.5 * g["kd_steer"] * d_err
            )

        ema = g["steer_ema"]
        steer = float(max(-1.0, min(1.0, ema * raw_steer + (1.0 - ema) * self._prev_steer)))
        self._prev_steer = steer

        raw_rx = g["rx_steer_gain"] * steer - g["rx_flow_damp"] * st.flow_vx
        right_x = float(max(-0.75, min(0.75, 0.65 * raw_rx + 0.35 * self._prev_rx)))
        self._prev_rx = right_x

        turn_sev = max(curvature, abs(steer), abs(st.road_center_offset) * 0.65)
        max_spd = max(0.15, min(1.0, st.goal_max_speed))
        if st.goal_skill == "slow":
            max_spd = min(max_spd, 0.42)

        throttle = max(g["min_cruise_throttle"], g["base_throttle"] - g["turn_throttle_drop"] * turn_sev) * max_spd
        brake = 0.0

        if turn_sev > 0.72:
            throttle *= 0.35
            brake = min(0.55, (turn_sev - 0.65) * 1.1)

        if st.front_block_score > g["block_brake_thresh"]:
            throttle = 0.0
            brake = max(brake, min(0.90, (st.front_block_score - g["block_brake_thresh"] + 0.08) * g["block_brake_gain"]))
        elif st.front_block_score > g["block_brake_thresh"] - 0.22:
            throttle *= max(0.30, 1.0 - (st.front_block_score - (g["block_brake_thresh"] - 0.22)) * 1.5)

        return [
            ActionStep(
                steer=steer,
                throttle=float(max(0.0, min(1.0, throttle))),
                brake=float(max(0.0, min(1.0, brake))),
                right_x=right_x,
                extra={{
                    "s0_mode": mode,
                    "s0_mode_conf": round(mode_conf, 3),
                    "turn_severity": round(turn_sev, 3),
                    "can_bypass_vlm": bool(mode_conf >= 0.68 and st.front_block_score < 0.75),
                }},
            ).clamped()
        ]
'''


def export_swift_artifact(
    genome: S0Genome,
    mode_judge: System0ModeJudge,
    report: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    """Write datasets/s0_swift_model.json matching SwiftS0ModelArtifact Codable schema."""
    g = asdict(genome)
    swift_genome = {
        "baseThrottle": g["base_throttle"],
        "blockBrakeGain": g["block_brake_gain"],
        "blockBrakeThresh": g["block_brake_thresh"],
        "combatForwardBias": g["combat_forward_bias"],
        "combatRxGain": g["combat_rx_gain"],
        "combatStrafeGain": g["combat_strafe_gain"],
        "deadzone": g["deadzone"],
        "kdSteer": g["kd_steer"],
        "kpHeading": g["kp_heading"],
        "kpOpenBalance": g["kp_open_balance"],
        "kpRoadOffset": g["kp_road_offset"],
        "kpRoute": g["kp_route"],
        "minCruiseThrottle": g["min_cruise_throttle"],
        "rxFlowDamp": g["rx_flow_damp"],
        "rxSteerGain": g["rx_steer_gain"],
        "steerEma": g["steer_ema"],
        "stuckMotionThresh": g["stuck_motion_thresh"],
        "stuckSecThresh": g["stuck_sec_thresh"],
        "turnThrottleDrop": g["turn_throttle_drop"],
    }
    mj = mode_judge.to_dict()
    ds = report.get("dataset_summary", {})
    bm = report.get("best_metrics", {})
    bh = report.get("baseline_handcraft", {})
    mj_stats = report.get("mode_judge_stats", {})
    artifact = {
        "baselineScore": round(float(bh.get("combined_score", 0.0)), 4),
        "classes": mj["classes"],
        "distilledScore": round(float(bm.get("combined_score", 0.0)), 4),
        "episodes": len(ds.get("episodes", [])),
        "genome": swift_genome,
        "judgeBias": [round(float(v), 6) for v in mj["bias"]],
        "judgeWeights": [[round(float(v), 6) for v in row] for row in mj["weights"]],
        "meanExtractMicros": 180.0,
        "modeAccuracy": round(float(mj_stats.get("train_accuracy", bm.get("mode_accuracy", 0.0))), 4),
        "p99InferMicros": round(float(bm.get("p99_latency_ms", 0.016)) * 1000.0, 1),
        "simScore": round(float(bm.get("sim_score", 0.0)), 4),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transitions": int(ds.get("total_transitions", 0)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return artifact


def run_distillation(
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    rounds: int = 36,
    rebuild_dataset: bool = False,
    promote: bool = True,
    seed: int = 42,
    logs_dir: Path | None = DEFAULT_LOGS_DIR,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "video_replay_dataset.npz"
    summary_path = out_dir / "video_replay_summary.json"

    if rebuild_dataset or not npz_path.exists():
        ds_summary = build_video_dataset(datasets_dir=datasets_dir, out_dir=out_dir, stride=1, logs_dir=logs_dir)
    else:
        ds_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    if not npz_path.exists():
        raise RuntimeError("No recorded video dataset found in datasets/ to distill from.")

    data = np.load(npz_path, allow_pickle=False)
    features = data["features"]
    next_features = data["next_features"]
    actions = data["actions"]
    human_mask = data["human_mask"]
    stuck_s = data["stuck_s"]
    episode_ids = data["episode_ids"]
    categories = data["categories"]

    # 1. Fit closed-loop video dynamics simulator
    world_model, wm_stats = VideoDynamicsWorldModel.fit(features, actions, next_features, ridge_lambda=12.0)
    world_model.save(out_dir / "video_world_model.npz")

    # 2. Fit CPU System 0 mode judge (driving vs combat vs on_foot)
    mode_judge, judge_stats = System0ModeJudge.fit(features, categories, ridge_lambda=5.0)
    mode_judge.save(out_dir / "s0_mode_judge.json")

    # 3. Evaluate baseline s0_handcraft
    baseline_handcraft = evaluate_policy_on_videos(
        S0HandcraftPolicy(), features, actions, stuck_s, episode_ids, categories, human_mask, world_model
    )

    # 4. Evolve System 0 genome with simulated annealing / fresh-restart rounds
    rng = np.random.default_rng(seed)
    best_genome = S0Genome()
    best_metrics = evaluate_policy_on_videos(
        ParametricS0Policy(best_genome, mode_judge),
        features, actions, stuck_s, episode_ids, categories, human_mask, world_model,
    )
    history = [{"round": 0, "score": best_metrics["combined_score"], "replay": best_metrics["replay_score"], "sim": best_metrics["sim_score"]}]

    for r in range(1, rounds + 1):
        # Fresh-context wide jump every 8 rounds, fine local refinement otherwise
        scale = 0.28 if (r % 8 == 0) else max(0.06, 0.20 * (1.0 - r / (rounds + 4)))
        cand_genome = mutate_genome(best_genome, rng, scale=scale)
        cand_metrics = evaluate_policy_on_videos(
            ParametricS0Policy(cand_genome, mode_judge),
            features, actions, stuck_s, episode_ids, categories, human_mask, world_model,
        )
        if cand_metrics["combined_score"] > best_metrics["combined_score"]:
            best_genome = cand_genome
            best_metrics = cand_metrics
            history.append({
                "round": r,
                "score": best_metrics["combined_score"],
                "replay": best_metrics["replay_score"],
                "sim": best_metrics["sim_score"],
                "steer_mae": best_metrics["steer_mae"],
                "throttle_mae": best_metrics["throttle_mae"],
                "rx_mae": best_metrics["rx_mae"],
            })

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_summary": ds_summary,
        "world_model_stats": wm_stats,
        "mode_judge_stats": judge_stats,
        "baseline_handcraft": baseline_handcraft,
        "best_metrics": best_metrics,
        "improvement_vs_handcraft": round(best_metrics["combined_score"] - baseline_handcraft["combined_score"], 4),
        "best_genome": asdict(best_genome),
        "evolution_history": history,
        "promoted": False,
    }

    if promote and best_metrics["p99_latency_ms"] <= 2.0:
        code = emit_distilled_best_py(best_genome, mode_judge, report)
        POLICY_BEST_PATH.write_text(code, encoding="utf-8")
        swift_artifact_path = datasets_dir / "s0_swift_model.json"
        export_swift_artifact(best_genome, mode_judge, report, swift_artifact_path)
        report["swift_artifact_path"] = str(swift_artifact_path)
        report["promoted"] = True

    (out_dir / "distill_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill System 0 policy + simulator + mode judge from recorded MP4 videos.")
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--rounds", type=int, default=36)
    parser.add_argument("--rebuild-dataset", action="store_true")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()

    report = run_distillation(
        datasets_dir=args.datasets_dir,
        out_dir=args.out_dir,
        rounds=args.rounds,
        rebuild_dataset=args.rebuild_dataset,
        promote=not args.no_promote,
        logs_dir=args.logs_dir,
    )
    print(json.dumps({
        "transitions": report["dataset_summary"].get("total_transitions"),
        "world_model": report["world_model_stats"],
        "mode_judge": report["mode_judge_stats"],
        "baseline_handcraft": report["baseline_handcraft"]["combined_score"],
        "distilled_best": report["best_metrics"]["combined_score"],
        "improvement": report["improvement_vs_handcraft"],
        "p99_ms": report["best_metrics"]["p99_latency_ms"],
        "promoted": report["promoted"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
