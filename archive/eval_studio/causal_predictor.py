"""
Strict Causal World-Model Predictor (t-k .. t -> Decision(t) + Transition(t+1) + Abstract Event(t+H)).

NEVER peeks at any frame > t.
Uses the exact `s0_swift_model.json` genome + linear mode judge weights (plus tunable causal
thresholds) so every improvement discovered offline transfers directly back into `PS5 AI Studio.app`!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from .video_features import FrameStepFeatures


ABSTRACT_EVENTS_ZH: dict[str, str] = {
    "lane_cruise": "🛣️ 穩定車道巡航",
    "sharp_turn_maneuver": "↪️ 彎道／路口轉向",
    "obstacle_or_traffic_avoidance": "⚠️ 閃避車流／減速避障",
    "stuck_recovery": "🔄 卡死／低速脫困",
    "on_foot_navigation": "🚶 步行探索／跟隨導航",
    "combat_firefight": "🔫 槍戰／交火應對",
    "police_pursuit": "🚨 通緝逃逸／警匪追逐",
    "menu_or_static_pause": "📺 選單／地圖／過場靜止",
}


@dataclass
class CausalThresholds:
    """Tunable causal prediction & mode-veto thresholds jointly optimized with S0 genome."""
    ego_car_min_score: float = 0.52
    standing_veto_margin: float = 0.08
    sharp_turn_dx_thresh: float = 0.24
    turn_flow_thresh: float = 0.14
    obstacle_avoid_thresh: float = 0.68
    menu_static_thresh: float = 0.82
    combat_cue_thresh: float = 0.28
    accel_throttle_thresh: float = 0.62
    brake_decel_thresh: float = 0.20

    def to_dict(self) -> dict[str, float]:
        return {
            "ego_car_min_score": round(self.ego_car_min_score, 4),
            "standing_veto_margin": round(self.standing_veto_margin, 4),
            "sharp_turn_dx_thresh": round(self.sharp_turn_dx_thresh, 4),
            "turn_flow_thresh": round(self.turn_flow_thresh, 4),
            "obstacle_avoid_thresh": round(self.obstacle_avoid_thresh, 4),
            "menu_static_thresh": round(self.menu_static_thresh, 4),
            "combat_cue_thresh": round(self.combat_cue_thresh, 4),
            "accel_throttle_thresh": round(self.accel_throttle_thresh, 4),
            "brake_decel_thresh": round(self.brake_decel_thresh, 4),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "CausalThresholds":
        if not d:
            return cls()
        obj = cls()
        for k in obj.__dataclass_fields__:
            if k in d:
                setattr(obj, k, float(d[k]))
        return obj


@dataclass
class CausalPrediction:
    """Strict causal prediction made at timestamp t using only frames <= t."""
    step_idx: int
    timestamp_sec: float

    # 1. Immediate state & action (t)
    protagonist_visible: str       # "on_foot_visible" | "inside_vehicle" | "not_visible_menu"
    pred_mode: str                 # "driving" | "on_foot" | "combat" | "menu"
    mode_confidence: float
    pred_steer: float              # [-1, 1]
    pred_throttle: float           # [0, 1]
    pred_brake: float              # [0, 1]
    pred_left_y: float             # [-1, 1]

    # 2. Short-horizon physical transition (t -> t+1)
    pred_turn_t1: str              # "left" | "straight" | "right"
    pred_motion_t1: str            # "accelerate" | "cruise" | "decelerate_or_stop"
    pred_collision_risk_t1: bool

    # 3. Abstract causal event & cause-effect chain (t -> t+H)
    pred_abstract_event: str
    cause_zh: str
    effect_zh: str
    confidence: float


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


class CausalWorldPredictor:
    """
    Executes the exact Swift System 0 genome + linear mode judge + multi-frame causal forecaster
    strictly sequentially over frames `0..N-1` (zero future leakage!).
    """

    def __init__(self, artifact: dict[str, Any], causal_thresholds: CausalThresholds | None = None):
        self.artifact = artifact
        self.genome: dict[str, float] = {k: float(v) for k, v in artifact.get("genome", {}).items()}
        self.classes: list[str] = list(artifact.get("classes", ["combat", "driving", "on_foot"]))
        self.judge_bias: list[float] = [float(x) for x in artifact.get("judgeBias", [0.0, 0.0, 0.0])]
        self.judge_weights: list[list[float]] = [
            [float(w) for w in row] for row in artifact.get("judgeWeights", [])
        ]
        self.th = causal_thresholds or CausalThresholds.from_dict(artifact.get("causalThresholds"))

    def _predict_mode_linear(self, feat: FrameStepFeatures) -> tuple[str, float]:
        vec = feat.to_18d_vector()
        n_cls = len(self.classes)
        logits = list(self.judge_bias[:n_cls])
        for i in range(min(len(vec), len(self.judge_weights))):
            row = self.judge_weights[i]
            vi = vec[i]
            for c in range(min(n_cls, len(row))):
                logits[c] += vi * row[c]
        probs = _softmax(logits)
        best_c = max(range(n_cls), key=lambda c: probs[c])
        return self.classes[best_c], probs[best_c]

    def predict_sequence(self, frames: list[FrameStepFeatures]) -> list[CausalPrediction]:
        preds: list[CausalPrediction] = []
        ema_steer = 0.0
        prev_err = 0.0
        mode_history: list[str] = []

        g = self.genome
        kp_route = g.get("kpRoute", 0.96)
        kp_heading = g.get("kpHeading", 0.12)
        kd_steer = g.get("kdSteer", 0.08)
        kp_road = g.get("kpRoadOffset", 0.62)
        kp_open = g.get("kpOpenBalance", 0.18)
        steer_ema_alpha = _clamp(g.get("steerEma", 0.35), 0.05, 0.95)
        deadzone = g.get("deadzone", 0.04)
        base_thr = g.get("baseThrottle", 0.95)
        min_cruise = g.get("minCruiseThrottle", 0.30)
        turn_drop = g.get("turnThrottleDrop", 0.50)
        blk_thresh = g.get("blockBrakeThresh", 0.72)
        blk_gain = g.get("blockBrakeGain", 0.60)
        stuck_sec_th = g.get("stuckSecThresh", 2.5)

        for i, f in enumerate(frames):
            hist = frames[max(0, i - 2) : i + 1]
            # Temporal trends from t-2 .. t ONLY (strictly causal)
            prev_f = hist[-2] if len(hist) >= 2 else f
            motion_trend = f.motion_energy - prev_f.motion_energy
            block_trend = f.front_block_score - prev_f.front_block_score
            avg_motion = sum(x.motion_energy for x in hist) / len(hist)

            # 1. Root Gate: Protagonist visible & mode classification
            raw_mode, raw_conf = self._predict_mode_linear(f)
            mode = raw_mode
            conf = raw_conf

            if f.menu_ui_score >= self.th.menu_static_thresh and avg_motion < 0.012:
                mode = "menu"
                protagonist_visible = "not_visible_menu"
                conf = max(0.75, f.menu_ui_score)
            elif f.combat_cue_score >= self.th.combat_cue_thresh or (
                f.wanted_stars_raw >= 1 and f.ego_vehicle_score < self.th.ego_car_min_score
            ):
                mode = "combat"
                protagonist_visible = "on_foot_visible"
                conf = max(conf, 0.70)
            elif (
                f.protagonist_standing_score > f.ego_vehicle_score + self.th.standing_veto_margin
                and f.ego_vehicle_score < self.th.ego_car_min_score
                and not (f.has_active_route and avg_motion >= 0.045)
            ):
                # Standing-Protagonist Driving Veto (does not override clear high-speed GPS driving!)
                mode = "on_foot" if mode == "driving" else mode
                protagonist_visible = "on_foot_visible"
            elif f.ego_vehicle_score >= self.th.ego_car_min_score:
                if mode == "on_foot" and f.has_active_route and avg_motion > 0.03:
                    mode = "driving"
                protagonist_visible = "inside_vehicle" if mode == "driving" else "on_foot_visible"

            # 3-frame strictly causal mode smoothing (uses ONLY t-2, t-1, t -> eliminates 1-frame flicker!)
            mode_history.append(mode)
            if len(mode_history) > 3:
                mode_history.pop(0)
            if len(mode_history) == 3 and mode_history[0] == mode_history[1] and mode_history[2] != mode_history[0]:
                mode = mode_history[0]
                protagonist_visible = "not_visible_menu" if mode == "menu" else ("inside_vehicle" if mode == "driving" else "on_foot_visible")
            else:
                protagonist_visible = "inside_vehicle" if mode == "driving" else "on_foot_visible"

            # 3-frame strictly causal mode smoothing (uses ONLY t-2, t-1, t -> eliminates 1-frame flicker!)
            mode_history.append(mode)
            if len(mode_history) > 3:
                mode_history.pop(0)
            if len(mode_history) == 3 and mode_history[0] == mode_history[1] and mode_history[2] != mode_history[0]:
                mode = mode_history[0]
                protagonist_visible = "not_visible_menu" if mode == "menu" else ("inside_vehicle" if mode == "driving" else "on_foot_visible")

            # 2. Immediate Action Prediction (t) using exact S0 genome math
            steer = 0.0
            throttle = 0.0
            brake = 0.0
            left_y = 0.0

            if mode == "driving":
                if f.has_active_route:
                    err = f.route_dx_near * 0.60 + f.route_dx_mid * 0.30 + f.route_dx_far * 0.10
                    d_err = err - prev_err
                    prev_err = err
                    raw_s = kp_route * err + kp_heading * (f.route_heading_err / math.pi) + kd_steer * d_err
                    raw_s += kp_open * (f.right_open - f.left_open) * 0.35
                else:
                    raw_s = kp_road * f.road_center_offset + kp_open * (f.right_open - f.left_open)
                    prev_err *= 0.8

                ema_steer = ema_steer * (1.0 - steer_ema_alpha) + _clamp(raw_s, -1.0, 1.0) * steer_ema_alpha
                steer = 0.0 if abs(ema_steer) < deadzone else _clamp(ema_steer, -1.0, 1.0)

                abs_s = abs(steer)
                throttle = _clamp(base_thr - abs_s * turn_drop, min_cruise, 1.0)
                if f.front_block_score >= blk_thresh:
                    excess = (f.front_block_score - blk_thresh) / max(0.05, 1.0 - blk_thresh)
                    brake = _clamp(excess * blk_gain, 0.0, 0.85)
                    throttle = max(0.0, throttle * (1.0 - brake * 1.15))
                if f.stuck_seconds >= stuck_sec_th:
                    throttle = 0.0
                    brake = 0.75
                    steer = -0.75 if f.left_open >= f.right_open else 0.75
            elif mode == "on_foot":
                if f.has_active_route:
                    steer = _clamp(f.route_dx_near * 0.75, -0.85, 0.85)
                else:
                    steer = _clamp((f.right_open - f.left_open) * 0.60, -0.75, 0.75)
                left_y = -0.85 if f.front_block_score < 0.75 else -0.25
                throttle = 0.0
                brake = 0.0
            elif mode == "combat":
                steer = _clamp(g.get("combatStrafeGain", 0.15) * (f.right_open - f.left_open), -0.5, 0.5)
                left_y = -_clamp(g.get("combatForwardBias", 0.10), 0.0, 0.5)
                throttle = 0.55 if f.combat_cue_score >= 0.35 else 0.0
                brake = 0.70 if f.combat_cue_score >= 0.25 else 0.0
            else:
                # menu
                steer = throttle = brake = left_y = 0.0

            # 3. Short-Horizon Physical Transition (t -> t+1)
            combined_turn = steer * 0.65 + f.flow_vx * 0.35
            if combined_turn <= -self.th.turn_flow_thresh:
                pred_turn_t1 = "left"
            elif combined_turn >= self.th.turn_flow_thresh:
                pred_turn_t1 = "right"
            else:
                pred_turn_t1 = "straight"

            pred_collision_risk_t1 = (
                f.front_block_score >= self.th.obstacle_avoid_thresh
                or (f.front_block_score >= 0.55 and block_trend > 0.12)
            )

            if mode == "menu" or brake >= self.th.brake_decel_thresh or pred_collision_risk_t1:
                pred_motion_t1 = "decelerate_or_stop"
            elif throttle >= self.th.accel_throttle_thresh and motion_trend >= -0.02:
                pred_motion_t1 = "accelerate"
            else:
                pred_motion_t1 = "cruise"

            # 4. Abstract Causal Event & Cause -> Effect Chain (t -> t+H)
            route_curve = abs(f.route_dx_far - f.route_dx_near) + abs(f.route_dx_mid)
            if mode == "menu":
                event = "menu_or_static_pause"
                cause_zh = f"畫面靜止 (motion={f.motion_energy:.3f}) 且 UI 平面度高 ({f.menu_ui_score:.2f})"
                effect_zh = "接下來進入選單／地圖或過場，應暫停油門與方向盤"
            elif mode == "combat":
                event = "combat_firefight"
                cause_zh = f"偵測交火／紅邊或通緝戰鬥特徵 (combat={f.combat_cue_score:.2f}, ★{f.wanted_stars_raw})"
                effect_zh = "未來數秒維持舉槍瞄準／找掩體交火，不可切回開車"
            elif f.wanted_alert or f.wanted_stars_raw >= 1:
                event = "police_pursuit"
                cause_zh = f"偵測通緝星數 (★{f.wanted_stars_raw}) 或警車紅藍閃光"
                effect_zh = "將進入高速逃逸或轉進巷道甩警"
            elif mode == "on_foot":
                event = "on_foot_navigation"
                nav_hint = f"沿綠色/青色導航 ({f.route_dx_near:+.2f})" if f.has_active_route else "依開闊路線探索"
                cause_zh = f"站立主角可見 (ego={f.ego_vehicle_score:.2f})，處於步行模式"
                effect_zh = f"接下來將{nav_hint}前進並鎖定 R2/L2 防誤開槍"
            elif f.stuck_seconds >= stuck_sec_th:
                event = "stuck_recovery"
                cause_zh = f"連續低動態卡死 {f.stuck_seconds:.1f}s (motion={f.motion_energy:.3f})"
                effect_zh = "需倒車擺頭脫困後再恢復巡航"
            elif pred_collision_risk_t1:
                event = "obstacle_or_traffic_avoidance"
                avoid_dir = "向左" if f.left_open >= f.right_open else "向右"
                cause_zh = f"前方阻擋升高 (block={f.front_block_score:.2f}, Δ={block_trend:+.2f})"
                effect_zh = f"預計未來 1–3 秒減速並{avoid_dir}微閃避開前車／障礙"
            elif (f.has_active_route and route_curve >= self.th.sharp_turn_dx_thresh) or abs(steer) >= 0.42:
                event = "sharp_turn_maneuver"
                turn_dir = "左轉" if (f.route_dx_far if f.has_active_route else steer) < 0 else "右轉"
                cause_zh = f"前方路線彎度大 (curve={route_curve:.2f}, steer={steer:+.2f})"
                effect_zh = f"預計接下來 1–3 秒執行{turn_dir}過彎並自動控速防外拋"
            else:
                event = "lane_cruise"
                cause_zh = f"前方車道開闊 (center={f.center_open:.2f}) 且車身穩定"
                effect_zh = "將持續沿主車道順暢巡航前進"

            preds.append(
                CausalPrediction(
                    step_idx=f.step_idx,
                    timestamp_sec=f.timestamp_sec,
                    protagonist_visible=protagonist_visible,
                    pred_mode=mode,
                    mode_confidence=round(conf, 3),
                    pred_steer=round(steer, 3),
                    pred_throttle=round(throttle, 3),
                    pred_brake=round(brake, 3),
                    pred_left_y=round(left_y, 3),
                    pred_turn_t1=pred_turn_t1,
                    pred_motion_t1=pred_motion_t1,
                    pred_collision_risk_t1=pred_collision_risk_t1,
                    pred_abstract_event=event,
                    cause_zh=cause_zh,
                    effect_zh=effect_zh,
                    confidence=round(_clamp(conf, 0.1, 0.99), 3),
                )
            )
        return preds
