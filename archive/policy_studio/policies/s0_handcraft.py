"""System 0 Handcrafted Baseline: Pure Pursuit + Cornering Speed Cap + Stuck Recovery.

Runs in <0.1ms on CPU, zero training required, completely interpretable,
and serves as both the initial baseline and the SafetyArbiter fallback policy.
"""
from __future__ import annotations

import math
from policy_studio.policies.base import ActionStep, ObsPacket


class S0HandcraftPolicy:
    name: str = "s0_handcraft"

    def __init__(
        self,
        k_near: float = 0.85,
        k_mid: float = 0.55,
        k_far: float = 0.25,
        k_heading: float = 0.45,
        k_d: float = 0.18,
        base_throttle: float = 0.72,
        min_corner_throttle: float = 0.28,
        stuck_trigger_s: float = 1.6,
        reverse_duration_steps: int = 24,  # ~0.8s @ 30Hz
    ):
        self.k_near = k_near
        self.k_mid = k_mid
        self.k_far = k_far
        self.k_heading = k_heading
        self.k_d = k_d
        self.base_throttle = base_throttle
        self.min_corner_throttle = min_corner_throttle
        self.stuck_trigger_s = stuck_trigger_s
        self.reverse_duration_steps = reverse_duration_steps

        self._prev_err: float = 0.0
        self._reverse_steps_left: int = 0
        self._reverse_steer_sign: float = -1.0

    def reset(self) -> None:
        self._prev_err = 0.0
        self._reverse_steps_left = 0

    def infer(self, obs: ObsPacket) -> list[ActionStep]:
        st = obs.state
        if st is None:
            return [ActionStep(steer=0.0, throttle=0.0, brake=0.0)]

        # 0. High-level S2 skill overrides
        if st.goal_skill == "stop":
            return [ActionStep(steer=0.0, throttle=0.0, brake=0.85)]
        if st.goal_skill == "reverse":
            return [ActionStep(steer=0.0, throttle=0.0, brake=0.70)]

        # 1. Stuck reverse-and-turn recovery state machine
        if self._reverse_steps_left > 0:
            self._reverse_steps_left -= 1
            return [
                ActionStep(
                    steer=self._reverse_steer_sign * 0.85,
                    throttle=0.0,
                    brake=0.75,
                    extra={"mode": "unstuck_reverse"},
                )
            ]

        if obs.prev_stuck_s >= self.stuck_trigger_s and st.motion_energy < 0.018:
            self._reverse_steps_left = self.reverse_duration_steps
            self._reverse_steer_sign *= -1.0
            return [
                ActionStep(
                    steer=self._reverse_steer_sign * 0.85,
                    throttle=0.0,
                    brake=0.75,
                    extra={"mode": "unstuck_trigger"},
                )
            ]

        # 2. Pure Pursuit + Stanley heading blend over 3 minimap lookahead bands
        dx_near, dx_mid, dx_far = st.route_dx
        if st.has_active_route:
            lateral_err = (
                self.k_near * dx_near
                + self.k_mid * dx_mid
                + self.k_far * dx_far
            ) / (self.k_near + self.k_mid + self.k_far)
            heading_term = self.k_heading * math.sin(st.route_heading_err)
            d_err = lateral_err - self._prev_err
            self._prev_err = lateral_err
            raw_steer = 1.35 * lateral_err + heading_term + self.k_d * d_err
        else:
            # Gentle straight cruise when route temporarily disappears
            raw_steer = 0.0
            self._prev_err *= 0.8

        steer = float(max(-1.0, min(1.0, raw_steer)))

        # 3. Curvature-aware speed control + forward obstacle braking
        curvature = abs(dx_far - dx_near) + 0.5 * abs(dx_mid)
        corner_factor = max(0.0, min(1.0, 1.0 - 0.85 * curvature))
        max_spd = max(0.15, min(1.0, st.goal_max_speed))
        if st.goal_skill == "slow":
            max_spd = min(max_spd, 0.45)

        target_throttle = (
            self.min_corner_throttle
            + (self.base_throttle - self.min_corner_throttle) * corner_factor
        ) * max_spd

        brake = 0.0
        # Anticipatory braking on sharp turns
        if curvature > 0.72 and abs(steer) > 0.55:
            target_throttle *= 0.35
            brake = min(0.55, (curvature - 0.65) * 0.9)

        # Forward corridor obstacle braking
        if st.front_block_score > 0.65:
            target_throttle = 0.0
            brake = max(brake, min(0.85, (st.front_block_score - 0.55) * 1.8))
        elif st.front_block_score > 0.40:
            target_throttle *= (1.0 - 0.6 * (st.front_block_score - 0.40) / 0.25)

        return [
            ActionStep(
                steer=steer,
                throttle=float(max(0.0, min(1.0, target_throttle))),
                brake=float(max(0.0, min(1.0, brake))),
                extra={"curvature": round(curvature, 3)},
            ).clamped()
        ]
