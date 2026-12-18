"""Independent SafetyArbiter & Shadow Mode runner sitting outside all PolicyBackends.

Guarantees three invariants across hot-swaps and backend failures:
1. Transition Blend (0.25s linear cross-fade) + Slew-Rate Limiter: switching backends
   mid-corner never snaps the steering wheel.
2. Stale / Exception / NaN Fallback: if the active backend stalls (>stale_timeout_ms),
   throws, or produces non-finite values, immediately falls back to `s0_handcraft`.
3. Hard Safety Override: Kill Switch & human intervention always force neutral output.
4. Shadow Mode: runs a secondary backend in parallel on the exact same ObsPacket without
   touching controller outputs, tracking MAE divergence, Jerk, and P99 latency.
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from policy_studio.policies.base import ActionStep, ObsPacket, PolicyBackend


@dataclass
class ShadowStats:
    shadow_name: str | None = None
    samples: int = 0
    mae_steer: float = 0.0
    mae_throttle: float = 0.0
    mae_brake: float = 0.0
    shadow_jerk: float = 0.0
    active_jerk: float = 0.0
    shadow_p99_ms: float = 0.0
    active_p99_ms: float = 0.0
    last_shadow_action: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shadow_backend": self.shadow_name or "off",
            "samples": self.samples,
            "mae_steer": round(self.mae_steer, 4),
            "mae_throttle": round(self.mae_throttle, 4),
            "mae_brake": round(self.mae_brake, 4),
            "shadow_jerk": round(self.shadow_jerk, 4),
            "active_jerk": round(self.active_jerk, 4),
            "shadow_p99_ms": round(self.shadow_p99_ms, 3),
            "active_p99_ms": round(self.active_p99_ms, 3),
            "last_shadow_action": self.last_shadow_action,
        }


@dataclass
class ArbiterDecision:
    action: ActionStep
    active_backend: str
    effective_backend: str
    used_fallback: bool
    fallback_reason: str | None
    blending_progress: float  # 1.0 when settled, <1.0 during hot-swap crossfade
    latency_ms: float
    shadow_stats: ShadowStats


class SafetyArbiter:
    def __init__(
        self,
        active_backend: PolicyBackend,
        fallback_backend: PolicyBackend,
        shadow_backend: PolicyBackend | None = None,
        fps: float = 30.0,
        blend_duration_s: float = 0.25,
        stale_timeout_ms: float = 80.0,
        max_steer_rate_per_step: float = 0.45,
        max_throttle_rate_per_step: float = 0.50,
        max_brake_rate_per_step: float = 0.60,
        ema_alpha: float = 0.65,
    ):
        self.active = active_backend
        self.fallback = fallback_backend
        self.shadow = shadow_backend

        self.fps = max(1.0, fps)
        self.blend_steps = max(1, int(round(blend_duration_s * self.fps)))
        self.stale_timeout_ms = stale_timeout_ms
        self.max_steer_rate = max_steer_rate_per_step
        self.max_throttle_rate = max_throttle_rate_per_step
        self.max_brake_rate = max_brake_rate_per_step
        self.ema_alpha = max(0.05, min(1.0, ema_alpha))

        self.kill_switch: bool = False
        self._last_output = ActionStep()
        self._blend_from = ActionStep()
        self._blend_step_idx: int = self.blend_steps  # settled

        self._active_chunk: collections.deque[ActionStep] = collections.deque()
        self._shadow_chunk: collections.deque[ActionStep] = collections.deque()

        # Rolling shadow & active telemetry (last 300 ticks = 10s @ 30Hz)
        self._win = 300
        self._err_steer: collections.deque[float] = collections.deque(maxlen=self._win)
        self._err_throttle: collections.deque[float] = collections.deque(maxlen=self._win)
        self._err_brake: collections.deque[float] = collections.deque(maxlen=self._win)
        self._active_lat: collections.deque[float] = collections.deque(maxlen=self._win)
        self._shadow_lat: collections.deque[float] = collections.deque(maxlen=self._win)
        self._active_jerks: collections.deque[float] = collections.deque(maxlen=self._win)
        self._shadow_jerks: collections.deque[float] = collections.deque(maxlen=self._win)
        self._prev_shadow_steer: float = 0.0
        self._prev_active_steer: float = 0.0
        self._shadow_samples: int = 0
        self._last_shadow_action: dict[str, float] = {}

    def reset(self) -> None:
        self.active.reset()
        self.fallback.reset()
        if self.shadow is not None:
            self.shadow.reset()
        self._active_chunk.clear()
        self._shadow_chunk.clear()
        self._last_output = ActionStep()
        self._blend_from = ActionStep()
        self._blend_step_idx = self.blend_steps

    def set_kill_switch(self, enabled: bool) -> None:
        self.kill_switch = enabled
        if enabled:
            self._last_output = ActionStep()
            self._active_chunk.clear()

    def switch_active(self, new_backend: PolicyBackend) -> None:
        """Hot-swap the active backend with a smooth linear crossfade from current output."""
        if new_backend.name == self.active.name:
            return
        self._blend_from = self._last_output
        self._blend_step_idx = 0
        self.active = new_backend
        self.active.reset()
        self._active_chunk.clear()

    def set_shadow(self, shadow_backend: PolicyBackend | None) -> None:
        self.shadow = shadow_backend
        if self.shadow is not None:
            self.shadow.reset()
        self._shadow_chunk.clear()
        self._err_steer.clear()
        self._err_throttle.clear()
        self._err_brake.clear()
        self._shadow_lat.clear()
        self._shadow_jerks.clear()
        self._shadow_samples = 0
        self._prev_shadow_steer = 0.0
        self._last_shadow_action = {}

    @staticmethod
    def _is_valid_step(step: ActionStep) -> bool:
        return (
            math.isfinite(step.steer)
            and math.isfinite(step.throttle)
            and math.isfinite(step.brake)
        )

    @staticmethod
    def _slew(prev: float, target: float, max_delta: float) -> float:
        delta = target - prev
        if delta > max_delta:
            return prev + max_delta
        if delta < -max_delta:
            return prev - max_delta
        return target

    def _infer_one(self, backend: PolicyBackend, chunk_q: collections.deque[ActionStep], obs: ObsPacket) -> tuple[ActionStep, float]:
        t0 = time.perf_counter()
        if not chunk_q:
            steps = backend.infer(obs)
            if not steps:
                raise ValueError(f"{backend.name} returned empty ActionChunk")
            for s in steps:
                chunk_q.append(s)
        step = chunk_q.popleft()
        ms = (time.perf_counter() - t0) * 1000.0
        return step, ms

    def step(self, obs: ObsPacket, human_intervention: bool = False) -> ArbiterDecision:
        # 1. Hard safety override: Kill Switch or human takeover
        if self.kill_switch or human_intervention:
            self._last_output = ActionStep()
            self._active_chunk.clear()
            return ArbiterDecision(
                action=ActionStep(),
                active_backend=self.active.name,
                effective_backend="neutral_override",
                used_fallback=False,
                fallback_reason="kill_switch" if self.kill_switch else "human_intervention",
                blending_progress=1.0,
                latency_ms=0.0,
                shadow_stats=self.get_shadow_stats(),
            )

        # 2. Run active backend with stale/NaN/exception fallback to s0_handcraft
        used_fallback = False
        fallback_reason: str | None = None
        effective_name = self.active.name

        try:
            raw_step, active_ms = self._infer_one(self.active, self._active_chunk, obs)
            if not self._is_valid_step(raw_step):
                raise ValueError("non-finite action output (NaN/Inf)")
            if active_ms > self.stale_timeout_ms:
                fallback_reason = f"stale_latency({active_ms:.1f}ms>{self.stale_timeout_ms:.0f}ms)"
                used_fallback = True
        except Exception as exc:
            active_ms = 0.0
            used_fallback = True
            fallback_reason = str(exc)

        if used_fallback:
            self._active_chunk.clear()
            fb_q: collections.deque[ActionStep] = collections.deque()
            raw_step, fb_ms = self._infer_one(self.fallback, fb_q, obs)
            active_ms = max(active_ms, fb_ms)
            effective_name = f"{self.fallback.name} (fallback)"

        raw_step = raw_step.clamped()
        self._active_lat.append(active_ms)

        # 3. Hot-swap transition blend
        if self._blend_step_idx < self.blend_steps:
            self._blend_step_idx += 1
            alpha = self._blend_step_idx / float(self.blend_steps)
            blended = ActionStep(
                steer=self._blend_from.steer * (1.0 - alpha) + raw_step.steer * alpha,
                throttle=self._blend_from.throttle * (1.0 - alpha) + raw_step.throttle * alpha,
                brake=self._blend_from.brake * (1.0 - alpha) + raw_step.brake * alpha,
                buttons=raw_step.buttons,
                left_y=raw_step.left_y,
                right_x=raw_step.right_x,
                right_y=raw_step.right_y,
                extra=raw_step.extra,
            )
            blend_progress = alpha
        else:
            blended = raw_step
            blend_progress = 1.0

        # 4. EMA smoothing + Slew-rate limiter
        ema_steer = self._last_output.steer * (1.0 - self.ema_alpha) + blended.steer * self.ema_alpha
        ema_throttle = self._last_output.throttle * (1.0 - self.ema_alpha) + blended.throttle * self.ema_alpha
        ema_brake = self._last_output.brake * (1.0 - self.ema_alpha) + blended.brake * self.ema_alpha

        final_action = ActionStep(
            steer=self._slew(self._last_output.steer, ema_steer, self.max_steer_rate),
            throttle=self._slew(self._last_output.throttle, ema_throttle, self.max_throttle_rate),
            brake=self._slew(self._last_output.brake, ema_brake, self.max_brake_rate),
            buttons=blended.buttons,
            left_y=blended.left_y,
            right_x=blended.right_x,
            right_y=blended.right_y,
            extra=blended.extra,
        ).clamped()

        self._active_jerks.append(abs(final_action.steer - self._prev_active_steer))
        self._prev_active_steer = final_action.steer
        self._last_output = final_action

        # 5. Shadow Mode (parallel non-actuating evaluation)
        if self.shadow is not None:
            try:
                sh_step, sh_ms = self._infer_one(self.shadow, self._shadow_chunk, obs)
                if self._is_valid_step(sh_step):
                    sh_step = sh_step.clamped()
                    self._shadow_lat.append(sh_ms)
                    self._err_steer.append(abs(sh_step.steer - final_action.steer))
                    self._err_throttle.append(abs(sh_step.throttle - final_action.throttle))
                    self._err_brake.append(abs(sh_step.brake - final_action.brake))
                    self._shadow_jerks.append(abs(sh_step.steer - self._prev_shadow_steer))
                    self._prev_shadow_steer = sh_step.steer
                    self._shadow_samples += 1
                    self._last_shadow_action = {
                        "steer": round(sh_step.steer, 3),
                        "throttle": round(sh_step.throttle, 3),
                        "brake": round(sh_step.brake, 3),
                    }
            except Exception:
                # Shadow backend failures never impact live control
                self._shadow_chunk.clear()

        return ArbiterDecision(
            action=final_action,
            active_backend=self.active.name,
            effective_backend=effective_name,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            blending_progress=blend_progress,
            latency_ms=active_ms,
            shadow_stats=self.get_shadow_stats(),
        )

    def get_shadow_stats(self) -> ShadowStats:
        def _mean(q: collections.deque[float]) -> float:
            return float(np.mean(q)) if q else 0.0

        def _p99(q: collections.deque[float]) -> float:
            return float(np.percentile(q, 99)) if q else 0.0

        return ShadowStats(
            shadow_name=self.shadow.name if self.shadow is not None else None,
            samples=self._shadow_samples,
            mae_steer=_mean(self._err_steer),
            mae_throttle=_mean(self._err_throttle),
            mae_brake=_mean(self._err_brake),
            shadow_jerk=_mean(self._shadow_jerks),
            active_jerk=_mean(self._active_jerks),
            shadow_p99_ms=_p99(self._shadow_lat),
            active_p99_ms=_p99(self._active_lat),
            last_shadow_action=dict(self._last_shadow_action),
        )
