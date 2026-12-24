"""Unified PolicyBackend contract: ObsPacket -> list[ActionStep]."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(slots=True)
class SceneState:
    """Compact structured state extracted from raw game pixels by StateExtractor."""
    route_dx: tuple[float, float, float] = (0.0, 0.0, 0.0)  # Near/Mid/Far minimap GPS lateral offset [-1, 1]
    route_heading_err: float = 0.0                          # Route tangent heading angle error [-pi, pi]
    has_active_route: bool = False                          # True if magenta/cyan-blue/yellow GPS line detected
    route_confidence: float = 0.0                           # [0.0, 1.0] fraction of valid lookahead bands
    wanted_alert: bool = False                              # Red+Blue flashing police alert on minimap/HUD
    motion_energy: float = 0.0                              # Frame-diff / optical-flow motion intensity [0, 1]
    front_block_score: float = 0.0                          # Forward corridor obstacle/clutter score [0, 1]
    goal_skill: str = "follow"                              # Optional S2 directive: follow | stop | slow | reverse
    goal_max_speed: float = 1.0                             # Optional S2 throttle ceiling [0.0, 1.0]
    # Extended CPU-only (<1.5ms) visual features for video-distilled System 0 judgment, control & simulation
    road_center_offset: float = 0.0                         # Drivable asphalt corridor lateral offset [-1, 1]
    left_open_score: float = 0.5                            # Forward-left corridor openness [0, 1]
    center_open_score: float = 0.5                          # Forward-center corridor openness [0, 1]
    right_open_score: float = 0.5                           # Forward-right corridor openness [0, 1]
    ego_vehicle_score: float = 0.0                          # Bottom-center player vehicle silhouette score [0, 1]
    combat_cue_score: float = 0.0                           # Reticle / red damage / combat chaos score [0, 1]
    flow_vx: float = 0.0                                    # Coarse horizontal visual pan velocity [-1, 1]
    flow_div: float = 0.0                                   # Coarse forward radial motion proxy [0, 1]
    inferred_mode: str = "driving"                          # System 0 mode judge: driving | on_foot | combat | stuck

    def to_feature_vector(self) -> np.ndarray:
        """10-dim normalized float32 feature vector for legacy tiny MLP / hybrid policies."""
        return np.array(
            [
                self.route_dx[0],
                self.route_dx[1],
                self.route_dx[2],
                self.route_heading_err / np.pi,
                1.0 if self.has_active_route else 0.0,
                self.route_confidence,
                1.0 if self.wanted_alert else 0.0,
                self.motion_energy,
                self.front_block_score,
                self.goal_max_speed,
            ],
            dtype=np.float32,
        )

    def to_extended_feature_vector(self) -> np.ndarray:
        """18-dim normalized float32 feature vector for video-distilled System 0 & dynamics simulator."""
        return np.array(
            [
                self.route_dx[0],
                self.route_dx[1],
                self.route_dx[2],
                self.route_heading_err / np.pi,
                1.0 if self.has_active_route else 0.0,
                self.route_confidence,
                1.0 if self.wanted_alert else 0.0,
                self.motion_energy,
                self.front_block_score,
                self.goal_max_speed,
                self.road_center_offset,
                self.left_open_score,
                self.center_open_score,
                self.right_open_score,
                self.ego_vehicle_score,
                self.combat_cue_score,
                self.flow_vx,
                self.flow_div,
            ],
            dtype=np.float32,
        )

    @classmethod
    def from_extended_feature_vector(cls, vec: np.ndarray, goal_skill: str = "follow") -> "SceneState":
        v = [float(x) for x in vec]
        def g(i: int, default: float = 0.0) -> float:
            return v[i] if i < len(v) else default
        ego = g(14)
        combat = g(15)
        motion = max(0.0, min(1.0, g(7)))
        if combat >= 0.42:
            mode = "combat"
        elif ego >= 0.36 or g(4) >= 0.5:
            mode = "driving"
        else:
            mode = "on_foot"
        return cls(
            route_dx=(g(0), g(1), g(2)),
            route_heading_err=g(3) * np.pi,
            has_active_route=g(4) >= 0.5,
            route_confidence=max(0.0, min(1.0, g(5))),
            wanted_alert=g(6) >= 0.5,
            motion_energy=motion,
            front_block_score=max(0.0, min(1.0, g(8))),
            goal_skill=goal_skill,
            goal_max_speed=max(0.1, min(1.0, g(9, 1.0))),
            road_center_offset=max(-1.0, min(1.0, g(10))),
            left_open_score=max(0.0, min(1.0, g(11, 0.5))),
            center_open_score=max(0.0, min(1.0, g(12, 0.5))),
            right_open_score=max(0.0, min(1.0, g(13, 0.5))),
            ego_vehicle_score=max(0.0, min(1.0, ego)),
            combat_cue_score=max(0.0, min(1.0, combat)),
            flow_vx=max(-1.0, min(1.0, g(16))),
            flow_div=max(0.0, min(1.0, g(17))),
            inferred_mode=mode,
        )

    def to_dict(self) -> dict:
        return {
            "route_dx": [round(x, 4) for x in self.route_dx],
            "route_heading_err": round(self.route_heading_err, 4),
            "has_active_route": self.has_active_route,
            "route_confidence": round(self.route_confidence, 4),
            "wanted_alert": self.wanted_alert,
            "motion_energy": round(self.motion_energy, 4),
            "front_block_score": round(self.front_block_score, 4),
            "goal_skill": self.goal_skill,
            "goal_max_speed": round(self.goal_max_speed, 3),
            "road_center_offset": round(self.road_center_offset, 4),
            "left_open_score": round(self.left_open_score, 3),
            "center_open_score": round(self.center_open_score, 3),
            "right_open_score": round(self.right_open_score, 3),
            "ego_vehicle_score": round(self.ego_vehicle_score, 3),
            "combat_cue_score": round(self.combat_cue_score, 3),
            "flow_vx": round(self.flow_vx, 4),
            "flow_div": round(self.flow_div, 4),
            "inferred_mode": self.inferred_mode,
        }


@dataclass(slots=True)
class ObsPacket:
    """Single observation tick fed into any PolicyBackend."""
    seq: int
    monotonic_ns: int
    frame_rgb: np.ndarray | None
    state: SceneState | None
    prev_stuck_s: float = 0.0
    scene: str = "driving"


@dataclass(slots=True)
class ActionStep:
    """Normalized continuous driving/DualSense action."""
    steer: float = 0.0       # [-1.0, 1.0] -> Left Stick X
    throttle: float = 0.0    # [0.0, 1.0]  -> R2
    brake: float = 0.0       # [0.0, 1.0]  -> L2
    buttons: int = 0         # Bitmask matching CLibChiaki CB_BTN_*
    left_y: float = 0.0      # [-1.0, 1.0] -> Left Stick Y
    right_x: float = 0.0     # [-1.0, 1.0] -> Right Stick X
    right_y: float = 0.0     # [-1.0, 1.0] -> Right Stick Y
    extra: dict = field(default_factory=dict)

    def clamped(self) -> "ActionStep":
        def _clean(val: float, lo: float, hi: float) -> float:
            if not np.isfinite(val):
                return 0.0
            return float(max(lo, min(hi, val)))

        return ActionStep(
            steer=_clean(self.steer, -1.0, 1.0),
            throttle=_clean(self.throttle, 0.0, 1.0),
            brake=_clean(self.brake, 0.0, 1.0),
            buttons=int(self.buttons),
            left_y=_clean(self.left_y, -1.0, 1.0),
            right_x=_clean(self.right_x, -1.0, 1.0),
            right_y=_clean(self.right_y, -1.0, 1.0),
            extra=self.extra,
        )

    def to_dualsense_19dim(self) -> list[float]:
        """Convert to PS5AIStudio's 19-dim ACT/DualSense vector format.

        Indices:
          0: left_x (steer), 1: left_y, 2: right_x, 3: right_y,
          4: r2_throttle, 5: l2_brake,
          6..18: 13 buttons (cross, circle, square, triangle, l1, r1, l3, r3,
                 dpad_up, dpad_down, dpad_left, dpad_right, options)
        """
        c = self.clamped()
        btn_bits = [
            0,   # cross
            1,   # circle
            2,   # square
            3,   # triangle
            8,   # l1
            9,   # r1
            10,  # l3
            11,  # r3
            6,   # dpad_up
            7,   # dpad_down
            4,   # dpad_left
            5,   # dpad_right
            12,  # options
        ]
        btns = [1.0 if (c.buttons & (1 << bit)) else 0.0 for bit in btn_bits]
        return [c.steer, c.left_y, c.right_x, c.right_y, c.throttle, c.brake] + btns

    @classmethod
    def from_dualsense_19dim(cls, vec: list[float] | np.ndarray) -> "ActionStep":
        v = [float(x) for x in vec]
        def g(i: int) -> float:
            return v[i] if i < len(v) else 0.0

        btn_bits = [0, 1, 2, 3, 8, 9, 10, 11, 6, 7, 4, 5, 12]
        mask = 0
        for idx, bit in enumerate(btn_bits):
            if g(6 + idx) >= 0.5:
                mask |= (1 << bit)
        return cls(
            steer=g(0),
            left_y=g(1),
            right_x=g(2),
            right_y=g(3),
            throttle=g(4),
            brake=g(5),
            buttons=mask,
        ).clamped()


@runtime_checkable
class PolicyBackend(Protocol):
    """Hot-swappable policy interface for System 0, Hybrid, and System 1 backends."""
    name: str

    def reset(self) -> None:
        ...

    def infer(self, obs: ObsPacket) -> list[ActionStep]:
        """Return 1..K ActionSteps (single-step System 0 returns a 1-element list)."""
        ...
