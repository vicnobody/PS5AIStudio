"""Video-Derived Lightweight World Model & System 0 Mode Judge.

Learns directly from recorded PS5 gameplay videos (video_replay_dataset.npz):
1. Closed-Loop Dynamics Simulator:
   Predicts delta(SceneState_{t+1}) = f(SceneState_t, Action_t) via regularized
   ridge regression on CPU (~0.02ms/step), enabling offline multi-step closed-loop
   rollouts of System 0 policies without needing PS5 connected!
2. Linear-Softmax Situation / Mode Judge:
   Classifies gameplay mode (driving vs combat vs on_foot) directly from the
   18-dim SceneState in <0.02ms on CPU, replacing slow VLM/LLM mode checks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from policy_studio.policies.base import ActionStep, ObsPacket, PolicyBackend, SceneState

ACTION_CONT_INDICES = [0, 1, 2, 3, 4, 5]  # lx(steer), ly, rx, ry, r2(throttle), l2(brake)
FEATURE_BOUNDS_LO = np.array(
    [-1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
    dtype=np.float32,
)
FEATURE_BOUNDS_HI = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)


@dataclass
class SimRolloutMetrics:
    episodes_simulated: int
    horizon: int
    mean_lane_error: float
    collision_rate: float
    stuck_rate: float
    mean_speed_proxy: float
    mean_jerk: float
    camera_align_corr: float
    sim_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "episodes_simulated": self.episodes_simulated,
            "horizon": self.horizon,
            "mean_lane_error": round(self.mean_lane_error, 4),
            "collision_rate": round(self.collision_rate, 4),
            "stuck_rate": round(self.stuck_rate, 4),
            "mean_speed_proxy": round(self.mean_speed_proxy, 4),
            "mean_jerk": round(self.mean_jerk, 4),
            "camera_align_corr": round(self.camera_align_corr, 4),
            "sim_score": round(self.sim_score, 4),
        }


class VideoDynamicsWorldModel:
    """Fast pure-numpy ridge-regression dynamics simulator trained from MP4 transitions."""

    def __init__(self, weights: np.ndarray, bias: np.ndarray, residual_std: np.ndarray):
        self.weights = weights.astype(np.float32)          # (D_in, 18)
        self.bias = bias.astype(np.float32)                # (18,)
        self.residual_std = residual_std.astype(np.float32)  # (18,)

    @staticmethod
    def _build_design(features: np.ndarray, actions_6: np.ndarray) -> np.ndarray:
        """Build [s_t, a_t, s_t * a_steer, a_throttle * (1 - front_block)] interaction features."""
        steer = actions_6[:, 0:1]
        throttle = actions_6[:, 4:5]
        brake = actions_6[:, 5:6]
        block = features[:, 8:9]
        inter = np.concatenate(
            [
                steer * features[:, 0:1],         # steer x near_dx
                steer * features[:, 10:11],       # steer x road_center_offset
                throttle * (1.0 - block),         # free forward acceleration
                brake * features[:, 7:8],         # braking deceleration
            ],
            axis=1,
        )
        return np.concatenate([features, actions_6, inter], axis=1).astype(np.float32)

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        actions: np.ndarray,
        next_features: np.ndarray,
        ridge_lambda: float = 12.0,
    ) -> tuple["VideoDynamicsWorldModel", dict[str, float]]:
        actions_6 = actions[:, ACTION_CONT_INDICES].astype(np.float32)
        x = cls._build_design(features.astype(np.float32), actions_6)
        y = (next_features - features).astype(np.float32)

        ones = np.ones((x.shape[0], 1), dtype=np.float32)
        x_aug = np.concatenate([x, ones], axis=1)
        d = x_aug.shape[1]
        reg = np.eye(d, dtype=np.float32) * ridge_lambda
        reg[-1, -1] = 1e-4  # don't regularize bias

        w_aug = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
        weights = w_aug[:-1, :]
        bias = w_aug[-1, :]

        pred_delta = x @ weights + bias
        err = y - pred_delta
        rmse = float(np.sqrt(np.mean(err ** 2)))
        r2_num = float(np.sum(err ** 2))
        r2_den = float(np.sum((y - y.mean(axis=0)) ** 2)) + 1e-8
        r2 = 1.0 - r2_num / r2_den
        res_std = np.std(err, axis=0)

        model = cls(weights=weights, bias=bias, residual_std=res_std)
        return model, {"delta_rmse": round(rmse, 5), "delta_r2": round(r2, 4), "samples": int(x.shape[0])}

    def step(self, state_vec: np.ndarray, action: ActionStep) -> np.ndarray:
        """Advance 18-dim SceneState by one tick under the learned video dynamics."""
        a6 = np.array(
            [[action.steer, action.left_y, action.right_x, action.right_y, action.throttle, action.brake]],
            dtype=np.float32,
        )
        s = state_vec.reshape(1, -1).astype(np.float32)
        x = self._build_design(s, a6)
        delta = (x @ self.weights + self.bias)[0]
        # Damp extreme deltas for multi-step rollout stability
        delta = np.clip(delta, -0.25, 0.25)
        nxt = s[0] + delta
        # Preserve binary route presence unless road completely vanishes
        nxt[4] = s[0, 4]
        nxt[9] = s[0, 9]
        return np.clip(nxt, FEATURE_BOUNDS_LO, FEATURE_BOUNDS_HI)

    def simulate_policy(
        self,
        policy: PolicyBackend,
        init_features: np.ndarray,
        horizon: int = 45,
        n_rollouts: int = 24,
    ) -> SimRolloutMetrics:
        """Closed-loop multi-step rollout of any PolicyBackend inside the video world model."""
        if init_features.shape[0] == 0:
            return SimRolloutMetrics(0, horizon, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        idxs = np.linspace(0, init_features.shape[0] - 1, min(n_rollouts, init_features.shape[0]), dtype=int)
        lane_errs: list[float] = []
        collisions = 0
        stucks = 0
        speeds: list[float] = []
        jerks: list[float] = []
        steer_rx_pairs: list[tuple[float, float]] = []
        total_steps = 0

        for ep_i, start_idx in enumerate(idxs):
            policy.reset()
            s = init_features[start_idx].copy()
            prev_act = ActionStep()
            stuck_s = 0.0

            for t in range(horizon):
                st_obj = SceneState.from_extended_feature_vector(s)
                obs = ObsPacket(
                    seq=ep_i * horizon + t,
                    monotonic_ns=(t + 1) * 33_333_333,
                    frame_rgb=None,
                    state=st_obj,
                    prev_stuck_s=stuck_s,
                    scene=st_obj.inferred_mode,
                )
                chunk = policy.infer(obs)
                act = chunk[0].clamped() if chunk else ActionStep()

                # Metrics on current state & action
                lane_err = abs(st_obj.route_dx[0]) if st_obj.has_active_route else abs(st_obj.road_center_offset)
                lane_errs.append(lane_err)
                if st_obj.front_block_score > 0.70:
                    collisions += 1
                if st_obj.motion_energy < 0.014:
                    stucks += 1
                    stuck_s += 1.0 / 30.0
                else:
                    stuck_s = max(0.0, stuck_s - 0.05)
                speeds.append(st_obj.motion_energy)
                if t > 0:
                    jerk = abs(act.steer - prev_act.steer) + 0.5 * abs(act.throttle - prev_act.throttle)
                    jerks.append(jerk)
                if abs(act.steer) > 0.15:
                    steer_rx_pairs.append((act.steer, act.right_x))
                prev_act = act
                total_steps += 1

                s = self.step(s, act)

        mean_lane = float(np.mean(lane_errs)) if lane_errs else 0.0
        col_rate = collisions / max(1, total_steps)
        stuck_rate = stucks / max(1, total_steps)
        mean_spd = float(np.mean(speeds)) if speeds else 0.0
        mean_jerk = float(np.mean(jerks)) if jerks else 0.0
        if len(steer_rx_pairs) >= 4:
            st_arr = np.array([p[0] for p in steer_rx_pairs])
            rx_arr = np.array([p[1] for p in steer_rx_pairs])
            if np.std(rx_arr) > 1e-4 and np.std(st_arr) > 1e-4:
                cam_corr = float(np.corrcoef(st_arr, rx_arr)[0, 1])
            else:
                cam_corr = 0.0
        else:
            cam_corr = 0.0

        # Higher is better [0, 1]
        sim_score = float(
            np.clip(
                1.0
                - 0.70 * mean_lane
                - 0.90 * col_rate
                - 0.50 * stuck_rate
                - 0.25 * mean_jerk
                + 0.08 * max(0.0, cam_corr),
                0.0,
                1.0,
            )
        )
        return SimRolloutMetrics(
            episodes_simulated=len(idxs),
            horizon=horizon,
            mean_lane_error=mean_lane,
            collision_rate=col_rate,
            stuck_rate=stuck_rate,
            mean_speed_proxy=mean_spd,
            mean_jerk=mean_jerk,
            camera_align_corr=cam_corr,
            sim_score=sim_score,
        )

    def save(self, path: Path) -> None:
        np.savez_compressed(path, weights=self.weights, bias=self.bias, residual_std=self.residual_std)

    @classmethod
    def load(cls, path: Path) -> "VideoDynamicsWorldModel":
        d = np.load(path)
        return cls(weights=d["weights"], bias=d["bias"], residual_std=d["residual_std"])


class System0ModeJudge:
    """Pure-CPU (<0.02ms) multi-class ridge classifier distilled from recorded videos
    to classify driving vs combat vs on_foot without calling an LLM/VLM."""

    def __init__(self, classes: list[str], weights: np.ndarray, bias: np.ndarray):
        self.classes = classes
        self.weights = weights.astype(np.float32)  # (18, C)
        self.bias = bias.astype(np.float32)        # (C,)

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        categories: np.ndarray,
        ridge_lambda: float = 5.0,
        class_balance_power: float = 0.90,
        steps: int = 1500,
    ) -> tuple["System0ModeJudge", dict[str, Any]]:
        classes = sorted({str(c) for c in categories})
        if len(classes) < 2:
            c = classes or ["driving"]
            return cls(c, np.zeros((features.shape[1], len(c)), dtype=np.float32), np.zeros((len(c),), dtype=np.float32)), {
                "classes": c,
                "train_accuracy": 1.0,
            }

        c_to_i = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([c_to_i[str(cat)] for cat in categories], dtype=np.int64)
        n, fdim = features.shape
        c_cnt = len(classes)

        x_raw = features.astype(np.float64)
        mu = x_raw.mean(axis=0)
        sd = x_raw.std(axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        x_norm = (x_raw - mu) / sd

        # Class-balanced weighting so minority classes (combat, on_foot) are not drowned out by driving
        counts = np.bincount(y_idx, minlength=c_cnt).astype(np.float64) + 1.0
        cw = (n / (c_cnt * counts)) ** class_balance_power
        sw = cw[y_idx]
        sw = sw / (sw.mean() + 1e-12)

        y_oh = np.eye(c_cnt, dtype=np.float64)[y_idx]
        w = np.zeros((fdim, c_cnt), dtype=np.float64)
        b = np.zeros((c_cnt,), dtype=np.float64)
        mw = np.zeros_like(w)
        vw = np.zeros_like(w)
        mb = np.zeros_like(b)
        vb = np.zeros_like(b)
        l2 = max(1e-5, float(ridge_lambda) * 2e-5)
        lr = 0.05

        for t in range(1, steps + 1):
            logits = x_norm @ w + b
            logits -= logits.max(axis=1, keepdims=True)
            exps = np.exp(logits)
            probs = exps / (exps.sum(axis=1, keepdims=True) + 1e-12)
            diff = (probs - y_oh) * sw[:, None] / float(n)
            gw = x_norm.T @ diff + l2 * w
            gb = diff.sum(axis=0)
            mw = 0.9 * mw + 0.1 * gw
            vw = 0.999 * vw + 0.001 * (gw * gw)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * (gb * gb)
            w -= lr * (mw / (1.0 - 0.9 ** t)) / (np.sqrt(vw / (1.0 - 0.999 ** t)) + 1e-8)
            b -= lr * (mb / (1.0 - 0.9 ** t)) / (np.sqrt(vb / (1.0 - 0.999 ** t)) + 1e-8)

        # Fold feature standardization and temperature factor (predict uses logits * 3.0) back into raw linear weights
        w_raw = (w / sd[:, None]) / 3.0
        b_raw = (b - (mu / sd) @ w) / 3.0

        judge = cls(classes=classes, weights=w_raw.astype(np.float32), bias=b_raw.astype(np.float32))
        preds = [judge.predict(f)[0] for f in features.astype(np.float32)]
        acc = float(np.mean([p == str(c) for p, c in zip(preds, categories)]))
        per_class = {}
        for c in classes:
            mask = [str(cat) == c for cat in categories]
            per_class[c] = round(float(np.mean([p == c for p, m in zip(preds, mask) if m])), 4)
        return judge, {"classes": classes, "train_accuracy": round(acc, 4), "per_class_accuracy": per_class}

    def predict(self, feat: np.ndarray) -> tuple[str, float]:
        logits = feat.astype(np.float32) @ self.weights + self.bias
        logits = logits - np.max(logits)
        probs = np.exp(logits * 3.0)
        probs = probs / (np.sum(probs) + 1e-8)
        best = int(np.argmax(probs))
        return self.classes[best], float(probs[best])

    def to_dict(self) -> dict[str, Any]:
        return {
            "classes": self.classes,
            "weights": self.weights.tolist(),
            "bias": self.bias.tolist(),
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "System0ModeJudge":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            classes=list(d["classes"]),
            weights=np.array(d["weights"], dtype=np.float32),
            bias=np.array(d["bias"], dtype=np.float32),
        )
