"""GTA 6 Classic Minimap + Forward Corridor StateExtractor.

Extracts a compact `SceneState` in <1.5ms on CPU from an RGB frame:
- Bottom-left Classic Always-On minimap GPS route line (magenta / cyan-blue / yellow)
  sampled across 3 lookahead bands -> route_dx = (near, mid, far) and route_heading_err.
- Police wanted alert detection (red + blue flashing pixels on minimap / HUD).
- Motion energy via downsampled frame-to-frame difference (for stuck detection).
- Forward corridor obstacle/blockage score via edge/texture density + sudden center expansion.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from policy_studio.policies.base import SceneState

DEFAULT_ROI_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "gta6_roi.yaml"


class MinimapStateExtractor:
    """Fast, deterministic pixel -> SceneState perception layer."""

    def __init__(self, roi_config_path: str | Path | None = None):
        cfg_path = Path(roi_config_path) if roi_config_path else DEFAULT_ROI_CONFIG
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)

        self._prev_gray_small: np.ndarray | None = None
        self._prev_fwd_gray: np.ndarray | None = None
        self._stuck_seconds: float = 0.0

    def reset(self) -> None:
        self._prev_gray_small = None
        self._prev_fwd_gray = None
        self._stuck_seconds = 0.0

    @property
    def stuck_seconds(self) -> float:
        return self._stuck_seconds

    @staticmethod
    def _crop_norm(img: np.ndarray, box: list[float]) -> np.ndarray:
        h, w = img.shape[:2]
        x1 = max(0, min(w - 1, int(round(box[0] * w))))
        y1 = max(0, min(h - 1, int(round(box[1] * h))))
        x2 = max(x1 + 1, min(w, int(round(box[2] * w))))
        y2 = max(y1 + 1, min(h, int(round(box[3] * h))))
        return img[y1:y2, x1:x2]

    @staticmethod
    def _in_range(hsv: np.ndarray, spec: dict[str, list[int]]) -> np.ndarray:
        lo = np.array(spec["lower"], dtype=np.uint8)
        hi = np.array(spec["upper"], dtype=np.uint8)
        return cv2.inRange(hsv, lo, hi)

    def extract(
        self,
        frame_rgb: np.ndarray,
        dt: float = 1.0 / 30.0,
        goal_skill: str = "follow",
        goal_max_speed: float = 1.0,
    ) -> SceneState:
        if frame_rgb is None or frame_rgb.size == 0:
            return SceneState(goal_skill=goal_skill, goal_max_speed=goal_max_speed)

        roi = self.cfg["roi"]
        hsv_cfg = self.cfg["hsv_thresholds"]
        th = self.cfg["thresholds"]

        # 1. Minimap GPS route extraction (3 lookahead bands)
        mm_rgb = self._crop_norm(frame_rgb, roi["minimap"])
        mm_hsv = cv2.cvtColor(mm_rgb, cv2.COLOR_RGB2HSV)

        mask_magenta = self._in_range(mm_hsv, hsv_cfg["route_magenta"])
        mask_cyan = self._in_range(mm_hsv, hsv_cfg["route_cyan_blue"])
        mask_yellow = self._in_range(mm_hsv, hsv_cfg["route_yellow"])

        # Prefer mission magenta if present, otherwise cyan/blue or yellow GPS line
        magenta_cnt = int(cv2.countNonZero(mask_magenta))
        cyan_cnt = int(cv2.countNonZero(mask_cyan))
        yellow_cnt = int(cv2.countNonZero(mask_yellow))
        min_px = int(th.get("min_route_pixels_per_band", 4))

        if magenta_cnt >= min_px * 2:
            route_mask = mask_magenta
        elif cyan_cnt >= min_px * 2:
            route_mask = mask_cyan
        elif yellow_cnt >= min_px * 2:
            route_mask = mask_yellow
        else:
            route_mask = cv2.bitwise_or(cv2.bitwise_or(mask_magenta, mask_cyan), mask_yellow)

        mm_h, mm_w = route_mask.shape[:2]
        anchor_x = float(roi["minimap_player_anchor"][0]) * mm_w
        half_w = max(1.0, mm_w * 0.5)

        bands: list[list[float]] = roi["minimap_bands"]
        band_dx: list[float] = []
        band_y_centers: list[float] = []
        valid_bands = 0

        for y_top_f, y_bot_f in bands:
            y1 = max(0, min(mm_h - 1, int(round(y_top_f * mm_h))))
            y2 = max(y1 + 1, min(mm_h, int(round(y_bot_f * mm_h))))
            strip = route_mask[y1:y2, :]
            ys, xs = np.nonzero(strip)
            if xs.size >= min_px:
                mean_x = float(np.median(xs))
                dx = float(np.clip((mean_x - anchor_x) / half_w, -1.0, 1.0))
                band_dx.append(dx)
                band_y_centers.append(0.5 * (y_top_f + y_bot_f))
                valid_bands += 1
            else:
                band_dx.append(float("nan"))
                band_y_centers.append(0.5 * (y_top_f + y_bot_f))

        has_route = valid_bands > 0
        route_conf = valid_bands / max(1, len(bands))

        # Fill missing bands from nearest valid band so downstream controllers always get finite numbers
        if has_route:
            valid_vals = [(i, v) for i, v in enumerate(band_dx) if math.isfinite(v)]
            filled_dx = []
            for i, v in enumerate(band_dx):
                if math.isfinite(v):
                    filled_dx.append(v)
                else:
                    nearest = min(valid_vals, key=lambda pair: abs(pair[0] - i))[1]
                    filled_dx.append(nearest)
        else:
            filled_dx = [0.0, 0.0, 0.0]

        while len(filled_dx) < 3:
            filled_dx.append(filled_dx[-1] if filled_dx else 0.0)
        route_dx = (filled_dx[0], filled_dx[1], filled_dx[2])

        # Route heading error: tangent angle from near band to far band
        if valid_bands >= 2:
            # dy is positive going upward (ahead of player)
            dy = max(0.05, band_y_centers[0] - band_y_centers[2])
            heading_err = float(math.atan2(route_dx[2] - route_dx[0], dy * 1.5))
        elif has_route:
            heading_err = float(math.atan2(route_dx[0], 0.5))
        else:
            heading_err = 0.0

        # 2. Wanted / Police alert (red + blue simultaneous presence in minimap or HUD indicator)
        red_mask = cv2.bitwise_or(
            self._in_range(mm_hsv, hsv_cfg["police_red_low"]),
            self._in_range(mm_hsv, hsv_cfg["police_red_high"]),
        )
        blue_mask = self._in_range(mm_hsv, hsv_cfg["police_blue"])
        mm_area = float(max(1, mm_h * mm_w))
        red_ratio = cv2.countNonZero(red_mask) / mm_area
        blue_ratio = cv2.countNonZero(blue_mask) / mm_area
        police_th = float(th.get("police_min_ratio", 0.015))
        wanted_alert = (red_ratio >= police_th) and (blue_ratio >= police_th)

        # 3. Motion energy (64x36 grayscale frame-diff) & stuck timer
        gray_small = cv2.cvtColor(
            cv2.resize(frame_rgb, (64, 36), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        if self._prev_gray_small is not None:
            diff = cv2.absdiff(gray_small, self._prev_gray_small)
            motion_energy = float(np.mean(diff) / 255.0)
        else:
            motion_energy = 0.05
        self._prev_gray_small = gray_small

        stuck_th = float(th.get("stuck_motion_threshold", 0.015))
        if motion_energy < stuck_th:
            self._stuck_seconds += max(0.0, dt)
        else:
            self._stuck_seconds = max(0.0, self._stuck_seconds - dt * 2.5)

        # 4. Forward corridor obstacle / blockage heuristic
        # Combines center vertical-edge clutter (vehicles/walls ahead) + low lower-road openness
        fwd_rgb = self._crop_norm(frame_rgb, roi["forward_road"])
        fwd_gray = cv2.cvtColor(
            cv2.resize(fwd_rgb, (64, 48), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        edges = cv2.Canny(fwd_gray, 70, 160)
        # Focus on the center 50% horizontal lane directly ahead of the vehicle
        center_edges = edges[12:42, 16:48]
        edge_density = float(np.mean(center_edges > 0))

        # Sudden foreground expansion (approaching vehicle/wall) via forward diff
        fwd_diff_score = 0.0
        if self._prev_fwd_gray is not None:
            fwd_diff = float(np.mean(cv2.absdiff(fwd_gray[12:42, 16:48], self._prev_fwd_gray[12:42, 16:48])) / 255.0)
            fwd_diff_score = min(1.0, fwd_diff * 4.0)
        self._prev_fwd_gray = fwd_gray

        # Normalize edge density (open asphalt is ~0.04-0.10, close car/wall is ~0.22-0.45+)
        raw_block = max(0.0, (edge_density - 0.11) / 0.24) * 0.75 + fwd_diff_score * 0.25
        front_block_score = float(np.clip(raw_block, 0.0, 1.0))

        # 5. Extended <0.5ms CPU features for System 0 road-keeping, mode judgment & dynamics simulation
        # 5a. 3-zone forward corridor openness (left / center / right) from inverse edge density
        left_edges = float(np.mean(edges[10:42, 0:21] > 0))
        mid_edges = float(np.mean(edges[10:42, 21:43] > 0))
        right_edges = float(np.mean(edges[10:42, 43:64] > 0))
        left_open_score = float(np.clip(1.0 - max(0.0, (left_edges - 0.06) / 0.30), 0.0, 1.0))
        center_open_score = float(np.clip(1.0 - max(0.0, (mid_edges - 0.06) / 0.30), 0.0, 1.0))
        right_open_score = float(np.clip(1.0 - max(0.0, (right_edges - 0.06) / 0.30), 0.0, 1.0))

        # 5b. Drivable asphalt corridor lateral center offset (low-saturation road pixels in forward band)
        fwd_small = cv2.resize(fwd_rgb, (48, 32), interpolation=cv2.INTER_AREA)
        fwd_hsv = cv2.cvtColor(fwd_small, cv2.COLOR_RGB2HSV)
        road_mask = (fwd_hsv[10:30, :, 1] < 72) & (fwd_hsv[10:30, :, 2] > 28) & (fwd_hsv[10:30, :, 2] < 175)
        col_weights = road_mask.mean(axis=0)
        total_w = float(col_weights.sum())
        if total_w > 0.25:
            xs_norm = np.linspace(-1.0, 1.0, col_weights.shape[0], dtype=np.float32)
            road_center_offset = float(np.clip(np.dot(col_weights, xs_norm) / total_w, -1.0, 1.0))
        else:
            # Fallback to openness balance (steer toward more open side)
            road_center_offset = float(np.clip((right_open_score - left_open_score) * 0.85, -1.0, 1.0))

        # 5c. Ego-vehicle presence score (lower-center horizontal symmetry + asphalt flanking)
        h_f, w_f = frame_rgb.shape[:2]
        bot_rgb = frame_rgb[int(h_f * 0.62) : int(h_f * 0.92), int(w_f * 0.28) : int(w_f * 0.72)]
        bot_gray = cv2.cvtColor(
            cv2.resize(bot_rgb, (32, 16), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        ).astype(np.float32)
        sym_diff = float(np.mean(np.abs(bot_gray - bot_gray[:, ::-1])) / 255.0)
        symmetry = float(np.clip(1.0 - sym_diff * 3.2, 0.0, 1.0))
        asphalt_ratio = float(np.mean(road_mask))
        ego_vehicle_score = float(np.clip(0.55 * symmetry + 0.45 * min(1.0, asphalt_ratio * 1.8), 0.0, 1.0))

        # 5d. Combat cue score (red damage border + center reticle contrast)
        border_top = frame_rgb[: max(2, int(h_f * 0.06)), :, :]
        r_dom = (border_top[:, :, 0].astype(np.float32) - 0.5 * (border_top[:, :, 1].astype(np.float32) + border_top[:, :, 2].astype(np.float32))) / 255.0
        red_vignette = float(np.clip(np.mean(r_dom > 0.22) * 4.0, 0.0, 1.0))
        combat_cue_score = float(np.clip(red_vignette * 0.7 + (0.3 if wanted_alert else 0.0), 0.0, 1.0))

        # 5e. Coarse horizontal pan flow_vx & forward motion proxy flow_div
        flow_vx = 0.0
        flow_div = float(np.clip(motion_energy * 8.0, 0.0, 1.0))
        if hasattr(self, "_prev_pan_strip") and self._prev_pan_strip is not None:
            curr_strip = gray_small[8:26, :].astype(np.float32)
            prev_strip = self._prev_pan_strip
            best_shift = 0
            best_err = 1e9
            for shift in (-3, -2, -1, 0, 1, 2, 3):
                if shift == 0:
                    err = float(np.mean(np.abs(curr_strip - prev_strip)))
                elif shift > 0:
                    err = float(np.mean(np.abs(curr_strip[:, shift:] - prev_strip[:, :-shift])))
                else:
                    err = float(np.mean(np.abs(curr_strip[:, :shift] - prev_strip[:, -shift:])))
                if err < best_err:
                    best_err = err
                    best_shift = shift
            flow_vx = float(best_shift / 3.0)
        self._prev_pan_strip = gray_small[8:26, :].astype(np.float32)

        # 5f. System 0 CPU mode judgment
        if combat_cue_score >= 0.42:
            inferred_mode = "combat"
        elif self._stuck_seconds >= 1.8 and motion_energy < stuck_th:
            inferred_mode = "stuck"
        elif ego_vehicle_score >= 0.38 or has_route or flow_div >= 0.35:
            inferred_mode = "driving"
        else:
            inferred_mode = "on_foot"

        return SceneState(
            route_dx=route_dx,
            route_heading_err=heading_err,
            has_active_route=has_route,
            route_confidence=route_conf,
            wanted_alert=wanted_alert,
            motion_energy=motion_energy,
            front_block_score=front_block_score,
            goal_skill=goal_skill,
            goal_max_speed=goal_max_speed,
            road_center_offset=road_center_offset,
            left_open_score=left_open_score,
            center_open_score=center_open_score,
            right_open_score=right_open_score,
            ego_vehicle_score=ego_vehicle_score,
            combat_cue_score=combat_cue_score,
            flow_vx=flow_vx,
            flow_div=flow_div,
            inferred_mode=inferred_mode,
        )
