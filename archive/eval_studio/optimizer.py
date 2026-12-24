"""
Continuous Causal Debug-Optimization Engine & Persistent Experiment Ledger.

Optimizes both:
1. The live `s0_swift_model.json` 19-param `genome` (used directly at 60Hz by `SwiftSystem0Engine.swift`)
2. The `causalThresholds` (mode-veto, turn anticipation, obstacle braking, combat escalation)

Uses multi-round adaptive coordinate + evolutionary perturbation with strict regression gating
and persists every run to `eval_studio/experiments_ledger.jsonl`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .causal_predictor import CausalThresholds, CausalWorldPredictor
from .hindsight_oracle import EpisodeEvalSummary, _infer_actual_mode, evaluate_episode
from .video_features import VideoEpisodeData


# Safe physical bounds for genome parameters so optimized values stay physically sound on PS5
GENOME_BOUNDS: dict[str, tuple[float, float]] = {
    "baseThrottle": (0.65, 1.0),
    "minCruiseThrottle": (0.20, 0.65),
    "turnThrottleDrop": (0.15, 0.75),
    "blockBrakeThresh": (0.58, 0.94),
    "blockBrakeGain": (0.15, 0.85),
    "kpRoute": (0.45, 1.45),
    "kpHeading": (0.04, 0.40),
    "kdSteer": (0.01, 0.25),
    "kpRoadOffset": (0.20, 0.95),
    "kpOpenBalance": (0.05, 0.45),
    "steerEma": (0.18, 0.65),
    "deadzone": (0.02, 0.10),
    "stuckSecThresh": (1.5, 4.5),
    "combatForwardBias": (0.0, 0.30),
    "combatStrafeGain": (0.02, 0.40),
}

CAUSAL_BOUNDS: dict[str, tuple[float, float]] = {
    "ego_car_min_score": (0.38, 0.72),
    "standing_veto_margin": (0.02, 0.22),
    "sharp_turn_dx_thresh": (0.14, 0.42),
    "turn_flow_thresh": (0.08, 0.28),
    "obstacle_avoid_thresh": (0.56, 0.90),
    "menu_static_thresh": (0.72, 0.94),
    "combat_cue_thresh": (0.18, 0.50),
    "accel_throttle_thresh": (0.42, 0.82),
    "brake_decel_thresh": (0.12, 0.45),
}


@dataclass
class SuiteEvalResult:
    overall_composite: float
    avg_mode_acc: float
    avg_action_score: float
    avg_t1_acc: float
    avg_causal_event_acc: float
    avg_false_brake_rate: float
    avg_false_driving_rate: float
    episodes: list[EpisodeEvalSummary]


@dataclass
class OptimizationResult:
    baseline: SuiteEvalResult
    best: SuiteEvalResult
    best_artifact: dict[str, Any]
    best_thresholds: CausalThresholds
    promoted: bool
    history: list[dict[str, Any]]
    changed_params: dict[str, tuple[float, float]]


def evaluate_suite(
    episodes: list[VideoEpisodeData],
    artifact: dict[str, Any],
    thresholds: CausalThresholds,
    horizon_steps: int = 3,
) -> SuiteEvalResult:
    predictor = CausalWorldPredictor(artifact, thresholds)
    ep_summaries: list[EpisodeEvalSummary] = []
    for ep in episodes:
        preds = predictor.predict_sequence(ep.frames)
        ep_summaries.append(evaluate_episode(ep, preds, horizon_steps=horizon_steps))

    n = max(1, len(ep_summaries))
    # Weight human-labeled PS5 recordings slightly higher (1.35x) than unlabeled web videos
    weights = [1.35 if e.has_human_actions else 1.0 for e in ep_summaries]
    w_sum = sum(weights) or 1.0

    def wavg(getter) -> float:
        return round(sum(getter(e) * w for e, w in zip(ep_summaries, weights)) / w_sum, 2)

    return SuiteEvalResult(
        overall_composite=wavg(lambda e: e.avg_composite_score),
        avg_mode_acc=wavg(lambda e: e.avg_mode_acc),
        avg_action_score=wavg(lambda e: e.avg_action_score),
        avg_t1_acc=wavg(lambda e: e.avg_t1_acc),
        avg_causal_event_acc=wavg(lambda e: e.avg_causal_event_acc),
        avg_false_brake_rate=round(sum(e.false_brake_rate for e in ep_summaries) / n, 1),
        avg_false_driving_rate=round(sum(e.false_driving_on_foot_rate for e in ep_summaries) / n, 1),
        episodes=ep_summaries,
    )


def _objective_score(res: SuiteEvalResult) -> float:
    """Scalar optimization objective with strict penalties for false braking and false driving."""
    return (
        res.overall_composite
        - res.avg_false_brake_rate * 0.25
        - res.avg_false_driving_rate * 0.35
    )


def _fit_mode_judge_l2(
    episodes: list[VideoEpisodeData],
    classes: list[str],
    l2_reg: float = 0.35,
    on_foot_boost: float = 1.0,
) -> tuple[list[list[float]], list[float]]:
    """
    Fits an L2-regularized 18x3 multinomial logistic regression Mode Judge (`judgeWeights`, `judgeBias`)
    directly compatible with `SwiftSystem0Engine.swift`!
    """
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    xs: list[list[float]] = []
    ys: list[int] = []
    ws: list[float] = []

    for ep in episodes:
        ep_w = 1.4 if ep.has_human_actions else 1.0
        for f in ep.frames:
            m = _infer_actual_mode(f, ep.category_hint)
            if m in cls_to_idx:
                xs.append(f.to_18d_vector())
                ys.append(cls_to_idx[m])
                ws.append(ep_w)

    if len(xs) < 12 or len(set(ys)) < 2:
        return [[0.0] * len(classes) for _ in range(18)], [0.0] * len(classes)

    X = np.asarray(xs, dtype=np.float64)       # (N, 18)
    y = np.asarray(ys, dtype=np.int64)         # (N,)
    sample_w = np.asarray(ws, dtype=np.float64)
    n_cls = len(classes)
    # Inverse class-frequency balancing so minority classes (combat / on_foot) are never drowned out
    cls_counts = np.bincount(y, minlength=n_cls).astype(np.float64)
    cls_weights = np.where(cls_counts > 0, len(y) / (n_cls * np.maximum(1.0, cls_counts)), 1.0)
    if "on_foot" in cls_to_idx:
        cls_weights[cls_to_idx["on_foot"]] *= on_foot_boost
    w_vec = sample_w * cls_weights[y]
    w_vec /= np.mean(w_vec)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        W = params[: 18 * n_cls].reshape(18, n_cls)
        b = params[18 * n_cls :]
        logits = X @ W + b
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        nll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-9, 1.0))
        loss = float(np.mean(w_vec * nll) + 0.5 * l2_reg * np.sum(W * W))

        diff = probs
        diff[np.arange(len(y)), y] -= 1.0
        diff *= (w_vec[:, None] / len(y))
        grad_W = X.T @ diff + l2_reg * W
        grad_b = np.sum(diff, axis=0)
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    init_p = np.zeros(18 * n_cls + n_cls, dtype=np.float64)
    res = minimize(loss_and_grad, init_p, jac=True, method="L-BFGS-B", options={"maxiter": 180})
    W_opt = np.clip(res.x[: 18 * n_cls].reshape(18, n_cls), -8.0, 8.0)
    b_opt = np.clip(res.x[18 * n_cls :], -5.0, 5.0)
    return (
        [[round(float(v), 6) for v in row] for row in W_opt],
        [round(float(v), 6) for v in b_opt],
    )


def optimize_causal_policy(
    episodes: list[VideoEpisodeData],
    base_artifact: dict[str, Any],
    rounds: int = 50,
    horizon_steps: int = 3,
    seed: int = 42,
    ledger_path: Path | None = None,
) -> OptimizationResult:
    rng = random.Random(seed)
    base_th = CausalThresholds.from_dict(base_artifact.get("causalThresholds"))
    baseline_res = evaluate_suite(episodes, base_artifact, base_th, horizon_steps=horizon_steps)

    best_artifact = copy.deepcopy(base_artifact)
    best_th = copy.deepcopy(base_th)
    best_res = baseline_res
    best_obj = _objective_score(baseline_res)

    # Stage 1: Re-calibrate 18x3 Mode Judge (L2-regularized multinomial logistic regression
    # with precision-weighted on_foot protection) and accept if it improves multi-video objective!
    if rounds > 0:
        classes = list(best_artifact.get("classes", ["combat", "driving", "on_foot"]))
        for l2_try in (0.03, 0.08, 0.25):
            for foot_boost in (1.0, 1.35, 1.75):
                cand_art = copy.deepcopy(best_artifact)
                w_fit, b_fit = _fit_mode_judge_l2(episodes, classes, l2_reg=l2_try, on_foot_boost=foot_boost)
                cand_art["judgeWeights"] = w_fit
                cand_art["judgeBias"] = b_fit
                cand_res = evaluate_suite(episodes, cand_art, best_th, horizon_steps=horizon_steps)
                cand_obj = _objective_score(cand_res)
                if cand_obj > best_obj + 0.05 and cand_res.avg_false_driving_rate <= baseline_res.avg_false_driving_rate + 3.0:
                    best_artifact = cand_art
                    best_res = cand_res
                    best_obj = cand_obj

    history: list[dict[str, Any]] = [
        {
            "round": 0,
            "composite": baseline_res.overall_composite,
            "mode_acc": baseline_res.avg_mode_acc,
            "action_score": baseline_res.avg_action_score,
            "t1_acc": baseline_res.avg_t1_acc,
            "causal_acc": baseline_res.avg_causal_event_acc,
            "false_brake": baseline_res.avg_false_brake_rate,
            "false_driving": baseline_res.avg_false_driving_rate,
            "objective": round(best_obj, 3),
            "accepted": True,
        }
    ]

    genome_keys = [k for k in GENOME_BOUNDS if k in best_artifact.get("genome", {})]
    causal_keys = list(CAUSAL_BOUNDS.keys())

    for r in range(1, rounds + 1):
        # Anneal perturbation radius over rounds for coarse-to-fine search
        scale = 0.22 * (0.40 + 0.60 * (1.0 - r / max(1, rounds)))
        cand_art = copy.deepcopy(best_artifact)
        cand_th = copy.deepcopy(best_th)

        # Mutate 2-3 genome params and 1-2 causal threshold params
        for gk in rng.sample(genome_keys, k=min(len(genome_keys), rng.choice([1, 2, 3]))):
            lo, hi = GENOME_BOUNDS[gk]
            cur = float(cand_art["genome"][gk])
            step = (hi - lo) * scale * rng.gauss(0.0, 0.7)
            cand_art["genome"][gk] = max(lo, min(hi, cur + step))

        for ck in rng.sample(causal_keys, k=min(len(causal_keys), rng.choice([1, 2]))):
            lo, hi = CAUSAL_BOUNDS[ck]
            cur = float(getattr(cand_th, ck))
            step = (hi - lo) * scale * rng.gauss(0.0, 0.7)
            setattr(cand_th, ck, max(lo, min(hi, cur + step)))

        cand_res = evaluate_suite(episodes, cand_art, cand_th, horizon_steps=horizon_steps)
        cand_obj = _objective_score(cand_res)

        accepted = (
            cand_obj > best_obj + 0.02
            and cand_res.avg_false_driving_rate <= baseline_res.avg_false_driving_rate + 1.0
        )
        if accepted:
            best_artifact = cand_art
            best_th = cand_th
            best_res = cand_res
            best_obj = cand_obj

        history.append(
            {
                "round": r,
                "composite": best_res.overall_composite,
                "cand_composite": cand_res.overall_composite,
                "mode_acc": best_res.avg_mode_acc,
                "action_score": best_res.avg_action_score,
                "t1_acc": best_res.avg_t1_acc,
                "causal_acc": best_res.avg_causal_event_acc,
                "false_brake": best_res.avg_false_brake_rate,
                "false_driving": best_res.avg_false_driving_rate,
                "objective": round(best_obj, 3),
                "accepted": accepted,
            }
        )

    promoted = best_obj > _objective_score(baseline_res) + 0.05
    if promoted:
        best_artifact["causalThresholds"] = best_th.to_dict()
        best_artifact["causalBaselineScore"] = baseline_res.overall_composite
        best_artifact["causalOptimizedScore"] = best_res.overall_composite
        best_artifact["causalOptimizedAtISO"] = datetime.now(timezone.utc).isoformat()

    changed: dict[str, tuple[float, float]] = {}
    for gk in genome_keys:
        v0 = float(base_artifact["genome"][gk])
        v1 = float(best_artifact["genome"][gk])
        if abs(v1 - v0) > 1e-4:
            changed[f"genome.{gk}"] = (round(v0, 4), round(v1, 4))
    for ck in causal_keys:
        v0 = float(getattr(base_th, ck))
        v1 = float(getattr(best_th, ck))
        if abs(v1 - v0) > 1e-4:
            changed[f"causal.{ck}"] = (round(v0, 4), round(v1, 4))

    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "episodes": [e.video_id for e in episodes],
            "rounds": rounds,
            "baseline_composite": baseline_res.overall_composite,
            "best_composite": best_res.overall_composite,
            "delta": round(best_res.overall_composite - baseline_res.overall_composite, 2),
            "baseline_false_brake": baseline_res.avg_false_brake_rate,
            "best_false_brake": best_res.avg_false_brake_rate,
            "baseline_false_driving": baseline_res.avg_false_driving_rate,
            "best_false_driving": best_res.avg_false_driving_rate,
            "promoted": promoted,
            "changed_param_count": len(changed),
        }
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return OptimizationResult(
        baseline=baseline_res,
        best=best_res,
        best_artifact=best_artifact,
        best_thresholds=best_th,
        promoted=promoted,
        history=history,
        changed_params=changed,
    )
