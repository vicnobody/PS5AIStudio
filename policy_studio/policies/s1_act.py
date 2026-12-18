"""System 1 LeRobot ACT Backend Wrapper (`s1_act`).

Loads a trained LeRobot ACTPolicy checkpoint on Apple Silicon MPS / CPU if
available. If `lerobot` or the checkpoint directory is not present, raises a
clear RuntimeError during `infer` so `SafetyArbiter` can seamlessly fall back
to `s0_handcraft`.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from policy_studio.policies.base import ActionStep, ObsPacket


class S1ACTPolicy:
    name: str = "s1_act"

    def __init__(self, checkpoint_path: str | Path | None = None):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._policy = None
        self._preprocessor = None
        self._postprocessor = None
        self._device = None
        self._load_error: str | None = None
        self._try_load()

    @property
    def is_available(self) -> bool:
        return self._policy is not None

    @property
    def status_message(self) -> str:
        if self._policy is not None:
            return f"loaded ({self._device}): {self.checkpoint_path}"
        return self._load_error or "not loaded"

    def _try_load(self) -> None:
        if not self.checkpoint_path or not self.checkpoint_path.exists():
            self._load_error = f"ACT checkpoint not found at {self.checkpoint_path}"
            return
        try:
            import torch
            from lerobot.policies.act.modeling_act import ACTPolicy
            from lerobot.processor import PolicyProcessorPipeline

            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            policy = ACTPolicy.from_pretrained(str(self.checkpoint_path))
            policy.to(device)
            policy.eval()
            policy.reset()
            pre = PolicyProcessorPipeline.from_pretrained(
                str(self.checkpoint_path), config_filename="policy_preprocessor.json"
            )
            post = PolicyProcessorPipeline.from_pretrained(
                str(self.checkpoint_path), config_filename="policy_postprocessor.json"
            )
            self._policy = policy
            self._preprocessor = pre
            self._postprocessor = post
            self._device = device
            self._load_error = None
        except Exception as exc:
            self._policy = None
            self._load_error = f"s1_act unavailable: {exc}"

    def reset(self) -> None:
        if self._policy is not None:
            self._policy.reset()

    def infer(self, obs: ObsPacket) -> list[ActionStep]:
        if self._policy is None:
            raise RuntimeError(self._load_error or "s1_act checkpoint is not loaded")
        if obs.frame_rgb is None:
            raise RuntimeError("s1_act requires frame_rgb")

        import cv2
        import torch

        rgb = obs.frame_rgb
        if rgb.shape[0] != 256 or rgb.shape[1] != 256:
            rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)

        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        speed_proxy = obs.state.motion_energy if obs.state is not None else 0.05
        scene = obs.scene
        state_vec = torch.tensor(
            [
                float(speed_proxy),
                1.0 if scene == "driving" else 0.0,
                1.0 if scene == "on_foot" else 0.0,
                1.0 if scene == "cracking" else 0.0,
                1.0 if scene == "flying" else 0.0,
                1.0 if scene == "combat" else 0.0,
            ],
            dtype=torch.float32,
        )

        with torch.inference_mode():
            batch = self._preprocessor(
                {
                    "observation.images.main": img_tensor,
                    "observation.state": state_vec,
                }
            )
            act_tensor = self._policy.select_action(batch)
            out = self._postprocessor({"action": act_tensor})
            action_np = out["action"].squeeze(0).detach().cpu().numpy()

        step = ActionStep.from_dualsense_19dim(action_np)
        # Lock Right Stick camera during driving so GTA vehicle camera stays behind the car hood
        if obs.scene == "driving":
            step.right_x = 0.0
            step.right_y = 0.0
            step.buttons &= ~((1 << 11) | (1 << 8))  # Strip R3 (look-behind) & L1 (weapon wheel)
        return [step]
