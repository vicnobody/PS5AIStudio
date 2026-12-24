"""
Hindsight Causal Verifier (Look-Ahead Oracle at t+1 & t+H).

Inspects ACTUAL future frames (t+1 .. t+H) and actual human DualSense inputs (when available)
to objectively grade:
1. Immediate Mode Accuracy (t)
2. Action Fidelity (Steer / Throttle / Brake + False-Brake & False-R2 penalties)
3. Short-Horizon Transition Accuracy (t -> t+1 turn & motion direction)
4. Abstract Causal Event Accuracy (t -> t+H cause-effect outcome)
And classifies every mistake into actionable Root-Cause Failure Buckets!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .causal_predictor import CausalPrediction
from .video_features import FrameStepFeatures, VideoEpisodeData


@dataclass
class StepAuditResult:
    """Verified hindsight audit for a single timestamp t."""
    video_id: str
    step_idx: int
    timestamp_sec: float
    prediction: CausalPrediction

    # Ground-truth observations from actual t, t+1, and t+H
    actual_mode: str
    actual_turn_t1: str
    actual_motion_t1: str
    actual_abstract_event_tH: str
    actual_outcome_zh: str

    # Sub-scores [0.0 .. 1.0]
    mode_score: float
    action_score: float
    t1_transition_score: float
    causal_event_score: float
    composite_score: float       # 0.0 .. 100.0
    failure_buckets: list[str] = field(default_factory=list)


@dataclass
class EpisodeEvalSummary:
    video_id: str
    category_hint: str
    has_human_actions: bool
    evaluated_steps: int
    avg_composite_score: float
    avg_mode_acc: float
    avg_action_score: float
    avg_t1_acc: float
    avg_causal_event_acc: float
    false_brake_rate: float
    false_driving_on_foot_rate: float
    failure_bucket_counts: dict[str, int]
    steps: list[StepAuditResult] = field(default_factory=list)


def _infer_actual_mode(f: FrameStepFeatures, category_hint: str) -> str:
    """Derives objective ground-truth mode from user episode category + visual/controller evidence."""
    if f.menu_ui_score >= 0.86 and f.motion_energy < 0.010:
        return "menu"
    # Trust the user's explicit episode category (recorded datasets may contain stale buggy scene_label)
    if category_hint == "combat":
        return "combat"
    if category_hint == "driving":
        return "driving"
    if category_hint == "on_foot":
        return "on_foot"
    # Mixed open-world / YouTube video ground-truth heuristic
    if f.combat_cue_score >= 0.32:
        return "combat"
    if f.ego_vehicle_score >= 0.56 and f.protagonist_standing_score < f.ego_vehicle_score:
        return "driving"
    if f.has_active_route and f.motion_energy >= 0.04 and f.ego_vehicle_score >= 0.45:
        return "driving"
    return "on_foot"


def _infer_actual_turn_t1(curr: FrameStepFeatures, nxt: FrameStepFeatures) -> str:
    """Ground-truth turn direction between t and t+1 from human LX or real optical flow yaw."""
    if curr.human_action is not None and curr.human_action.human_takeover:
        lx = curr.human_action.lx
        if lx <= -0.20:
            return "left"
        if lx >= 0.20:
            return "right"
        return "straight"
    # Optical flow: turning right causes world background to flow LEFT (flow_vx < 0) or vice versa;
    # use magnitude & consistent yaw sign from t+1 flow_vx
    yaw = nxt.flow_vx
    if yaw <= -0.14:
        return "right"
    if yaw >= 0.14:
        return "left"
    return "straight"


def _infer_actual_motion_t1(curr: FrameStepFeatures, nxt: FrameStepFeatures) -> str:
    """Ground-truth longitudinal motion change between t and t+1."""
    if curr.human_action is not None and curr.human_action.human_takeover:
        if curr.human_action.l2 >= 0.25:
            return "decelerate_or_stop"
        if curr.human_action.r2 >= 0.45:
            return "accelerate"
        return "cruise"
    delta_m = nxt.motion_energy - curr.motion_energy
    if nxt.motion_energy < 0.015 or delta_m <= -0.025:
        return "decelerate_or_stop"
    if delta_m >= 0.018 or nxt.forward_expansion >= 0.15:
        return "accelerate"
    return "cruise"


def _infer_actual_abstract_event_tH(
    curr: FrameStepFeatures,
    future_window: list[FrameStepFeatures],
    actual_mode: str,
    category_hint: str,
) -> tuple[str, str]:
    """Determines what abstract gameplay event ACTUALLY materialized across t+1 .. t+H."""
    if not future_window:
        return "lane_cruise", "無後續幀"

    avg_m = sum(x.motion_energy for x in future_window) / len(future_window)
    max_block = max(x.front_block_score for x in future_window)
    max_wanted = max(x.wanted_stars_raw for x in future_window)
    any_wanted = any(x.wanted_alert for x in future_window) or max_wanted >= 1
    max_combat = max(x.combat_cue_score for x in future_window)
    max_yaw = max(abs(x.flow_vx) for x in future_window)
    max_human_lx = max(
        (abs(x.human_action.lx) for x in future_window if x.human_action is not None),
        default=0.0,
    )
    max_human_l2 = max(
        (x.human_action.l2 for x in future_window if x.human_action is not None),
        default=0.0,
    )

    if actual_mode == "menu" or (avg_m < 0.010 and future_window[0].menu_ui_score >= 0.84):
        return "menu_or_static_pause", f"後續畫面靜止/選單 (avg_motion={avg_m:.3f})"
    if actual_mode == "combat" or max_combat >= 0.35:
        return "combat_firefight", f"後續持續交火/戰鬥 (combat={max_combat:.2f}, ★{max_wanted})"
    if any_wanted:
        return "police_pursuit", f"後續出現通緝追逐 (★{max_wanted})"
    if actual_mode == "on_foot":
        return "on_foot_navigation", f"後續維持步行移動 (avg_motion={avg_m:.3f})"
    if avg_m < 0.014 and curr.motion_energy < 0.016:
        return "stuck_recovery", f"後續持續卡死/停滯 (avg_motion={avg_m:.3f})"
    if max_human_l2 >= 0.35 or (max_block >= 0.72 and avg_m < curr.motion_energy * 0.75):
        return "obstacle_or_traffic_avoidance", f"後續減速避障 (max_block={max_block:.2f}, L2={max_human_l2:.2f})"
    if max_human_lx >= 0.38 or max_yaw >= 0.24:
        return "sharp_turn_maneuver", f"後續明顯轉向過彎 (flow_yaw={max_yaw:.2f}, human_lx={max_human_lx:.2f})"
    return "lane_cruise", f"後續穩定巡航前進 (avg_motion={avg_m:.3f})"


# Partial credit matrix for closely related abstract events
_EVENT_SIMILARITY: dict[tuple[str, str], float] = {
    ("lane_cruise", "sharp_turn_maneuver"): 0.45,
    ("sharp_turn_maneuver", "lane_cruise"): 0.45,
    ("obstacle_or_traffic_avoidance", "sharp_turn_maneuver"): 0.55,
    ("sharp_turn_maneuver", "obstacle_or_traffic_avoidance"): 0.55,
    ("obstacle_or_traffic_avoidance", "stuck_recovery"): 0.60,
    ("stuck_recovery", "obstacle_or_traffic_avoidance"): 0.60,
    ("combat_firefight", "police_pursuit"): 0.65,
    ("police_pursuit", "combat_firefight"): 0.65,
    ("police_pursuit", "lane_cruise"): 0.40,
}


def evaluate_episode(
    episode: VideoEpisodeData,
    predictions: list[CausalPrediction],
    horizon_steps: int = 3,
) -> EpisodeEvalSummary:
    """Grades every prediction at t against actual t+1 and t+H outcomes."""
    frames = episode.frames
    n = min(len(frames), len(predictions))
    audits: list[StepAuditResult] = []
    bucket_counter: Counter[str] = Counter()

    false_brake_cnt = 0
    driving_steps = 0
    false_driving_cnt = 0
    on_foot_steps = 0

    for i in range(max(0, n - 1)):
        curr = frames[i]
        nxt = frames[i + 1]
        future_win = frames[i + 1 : min(n, i + 1 + horizon_steps)]
        pred = predictions[i]

        actual_mode = _infer_actual_mode(curr, episode.category_hint)
        actual_turn = _infer_actual_turn_t1(curr, nxt)
        actual_motion = _infer_actual_motion_t1(curr, nxt)
        actual_event, actual_outcome_zh = _infer_actual_abstract_event_tH(
            curr, future_win, actual_mode, episode.category_hint
        )

        failures: list[str] = []

        # 1. Mode accuracy
        mode_score = 1.0 if pred.pred_mode == actual_mode else 0.0
        if actual_mode == "on_foot":
            on_foot_steps += 1
            if pred.pred_mode == "driving":
                false_driving_cnt += 1
                failures.append("false_driving_while_on_foot")
        elif actual_mode == "combat" and pred.pred_mode != "combat":
            failures.append("missed_combat_mode")
        elif actual_mode == "driving":
            driving_steps += 1
            if pred.pred_mode != "driving":
                failures.append("missed_driving_mode")

        # 2. Action fidelity
        if curr.human_action is not None and curr.human_action.human_takeover:
            h = curr.human_action
            steer_err = abs(pred.pred_steer - h.lx)
            r2_err = abs(pred.pred_throttle - h.r2)
            l2_err = abs(pred.pred_brake - h.l2)
            action_score = max(0.0, 1.0 - (steer_err * 0.40 + r2_err * 0.32 + l2_err * 0.38))

            if actual_mode == "driving" and pred.pred_brake >= 0.25 and h.l2 < 0.10 and h.r2 >= 0.30:
                false_brake_cnt += 1
                failures.append("false_braking_on_open_road")
                action_score = max(0.0, action_score - 0.25)
            if actual_mode == "on_foot" and pred.pred_throttle >= 0.20:
                failures.append("false_r2_on_foot")
                action_score = max(0.0, action_score - 0.30)
            if (pred.pred_steer > 0.25 and h.lx < -0.25) or (pred.pred_steer < -0.25 and h.lx > 0.25):
                failures.append("steer_opposite_to_human")
        else:
            # Unlabeled web video: grade action consistency with actual t+1 visual turn & motion
            turn_ok = 1.0 if pred.pred_turn_t1 == actual_turn else (0.45 if "straight" in (pred.pred_turn_t1, actual_turn) else 0.0)
            motion_ok = 1.0 if pred.pred_motion_t1 == actual_motion else (0.5 if "cruise" in (pred.pred_motion_t1, actual_motion) else 0.1)
            action_score = 0.55 * turn_ok + 0.45 * motion_ok
            if actual_mode == "driving" and pred.pred_brake >= 0.30 and actual_motion == "accelerate":
                false_brake_cnt += 1
                failures.append("false_braking_on_open_road")

        # 3. Short-horizon t+1 transition accuracy
        turn_match = 1.0 if pred.pred_turn_t1 == actual_turn else (0.4 if "straight" in (pred.pred_turn_t1, actual_turn) else 0.0)
        motion_match = 1.0 if pred.pred_motion_t1 == actual_motion else (0.45 if "cruise" in (pred.pred_motion_t1, actual_motion) else 0.0)
        t1_score = 0.50 * turn_match + 0.50 * motion_match
        if turn_match == 0.0:
            failures.append("t1_turn_opposite")
        if motion_match == 0.0:
            failures.append("t1_motion_opposite")

        # 4. Abstract causal event t+H accuracy
        if pred.pred_abstract_event == actual_event:
            causal_score = 1.0
        else:
            causal_score = _EVENT_SIMILARITY.get((pred.pred_abstract_event, actual_event), 0.0)
            if causal_score < 0.5:
                failures.append(f"causal_miss:{pred.pred_abstract_event}->{actual_event}")

        composite = (
            mode_score * 0.28
            + action_score * 0.30
            + t1_score * 0.20
            + causal_score * 0.22
        ) * 100.0

        for tag in failures:
            bucket_counter[tag] += 1

        audits.append(
            StepAuditResult(
                video_id=episode.video_id,
                step_idx=curr.step_idx,
                timestamp_sec=curr.timestamp_sec,
                prediction=pred,
                actual_mode=actual_mode,
                actual_turn_t1=actual_turn,
                actual_motion_t1=actual_motion,
                actual_abstract_event_tH=actual_event,
                actual_outcome_zh=actual_outcome_zh,
                mode_score=round(mode_score, 3),
                action_score=round(action_score, 3),
                t1_transition_score=round(t1_score, 3),
                causal_event_score=round(causal_score, 3),
                composite_score=round(composite, 1),
                failure_buckets=failures,
            )
        )

    cnt = max(1, len(audits))
    return EpisodeEvalSummary(
        video_id=episode.video_id,
        category_hint=episode.category_hint,
        has_human_actions=episode.has_human_actions,
        evaluated_steps=len(audits),
        avg_composite_score=round(sum(a.composite_score for a in audits) / cnt, 2),
        avg_mode_acc=round(sum(a.mode_score for a in audits) / cnt * 100.0, 1),
        avg_action_score=round(sum(a.action_score for a in audits) / cnt * 100.0, 1),
        avg_t1_acc=round(sum(a.t1_transition_score for a in audits) / cnt * 100.0, 1),
        avg_causal_event_acc=round(sum(a.causal_event_score for a in audits) / cnt * 100.0, 1),
        false_brake_rate=round(false_brake_cnt / max(1, driving_steps) * 100.0, 1),
        false_driving_on_foot_rate=round(false_driving_cnt / max(1, on_foot_steps) * 100.0, 1),
        failure_bucket_counts=dict(bucket_counter.most_common(10)),
        steps=audits,
    )
