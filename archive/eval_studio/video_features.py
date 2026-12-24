"""
Video Frame Loader & 18-dim SwiftSceneState + Causal Visual Feature Extractor.

Mirrors `SwiftSystem0Engine.swift` 1-to-1 (so optimized genomes load directly into
`PS5 AI Studio.app` at 60Hz!) while also extracting extended causal signals:
- Real optical flow lateral yaw & forward expansion (for t -> t+1 turn/accel ground truth)
- Green / Cyan / Yellow / Purple GTA 6 minimap GPS route bands
- Ego-vehicle symmetry & lower-center occupancy vs standing-protagonist vertical silhouette
- Top-right 6-slot wanted stars + police flash
- Optional alignment with `actions.jsonl` (human DualSense 19-dim vector + recorded AI shadow prediction)
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class HumanActionSample:
    """Aligned human DualSense action (and optional recorded AI shadow prediction) at time t."""
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    r2: float = 0.0
    l2: float = 0.0
    human_takeover: bool = False
    scene_label: str = ""
    human_keys: list[str] = field(default_factory=list)
    recorded_ai_keys: list[str] = field(default_factory=list)
    recorded_shadow_score: float | None = None


@dataclass
class FrameStepFeatures:
    """All visual features and optional human ground-truth at a single sampled timestamp t."""
    video_id: str
    step_idx: int
    timestamp_sec: float
    # 18-dim SwiftSceneState vector (identical order to SwiftSystem0Engine.toFeatureVector())
    route_dx_near: float = 0.0
    route_dx_mid: float = 0.0
    route_dx_far: float = 0.0
    route_heading_err: float = 0.0
    has_active_route: bool = False
    route_confidence: float = 0.0
    wanted_alert: bool = False
    motion_energy: float = 0.05
    front_block_score: float = 0.0
    goal_max_speed: float = 1.0
    road_center_offset: float = 0.0
    left_open: float = 0.5
    center_open: float = 0.5
    right_open: float = 0.5
    ego_vehicle_score: float = 0.0
    combat_cue_score: float = 0.0
    flow_vx: float = 0.0
    flow_div: float = 0.0
    stuck_seconds: float = 0.0

    # Extended causal & HUD signals (for abstract event prediction + hindsight oracle)
    wanted_stars_raw: int = 0
    menu_ui_score: float = 0.0          # Flat high-contrast UI / dark overlay / static screen
    protagonist_standing_score: float = 0.0
    forward_expansion: float = 0.0      # Optical flow radial divergence (>0 moving forward, <0 reversing)
    luma_mean: float = 0.5
    sat_mean: float = 0.2
    thumb_b64: str = ""                 # Compact 240x135 JPEG base64 for HTML visual debug report
    human_action: HumanActionSample | None = None

    def to_18d_vector(self) -> list[float]:
        return [
            self.route_dx_near,
            self.route_dx_mid,
            self.route_dx_far,
            self.route_heading_err / math.pi,
            1.0 if self.has_active_route else 0.0,
            self.route_confidence,
            1.0 if self.wanted_alert else 0.0,
            self.motion_energy,
            self.front_block_score,
            self.goal_max_speed,
            self.road_center_offset,
            self.left_open,
            self.center_open,
            self.right_open,
            self.ego_vehicle_score,
            self.combat_cue_score,
            self.flow_vx,
            self.flow_div,
        ]


@dataclass
class VideoEpisodeData:
    """Loaded video episode with sequential FrameStepFeatures and metadata."""
    video_id: str
    source_path: str
    category_hint: str      # "driving" | "combat" | "on_foot" | "mixed_open_world" | "controls_guide"
    fps_source: float
    duration_sec: float
    sample_interval_sec: float
    has_human_actions: bool
    frames: list[FrameStepFeatures] = field(default_factory=list)


def _encode_thumb_b64(bgr: np.ndarray, width: int = 240, height: int = 135, quality: int = 68) -> str:
    small = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _infer_category_hint(path: Path) -> str:
    name = path.name.lower()
    if "戰鬥" in name or "combat" in name:
        return "combat"
    if "開車" in name or "driv" in name:
        return "driving"
    if "步行" in name or "foot" in name:
        return "on_foot"
    if "qjqaw1inq30" in name:
        return "controls_guide"
    return "mixed_open_world"


def _load_actions_by_time(actions_path: Path) -> list[tuple[float, HumanActionSample]]:
    if not actions_path.exists():
        return []
    samples: list[tuple[float, HumanActionSample]] = []
    with actions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            ts = float(row.get("timestampSec", 0.0))
            vec = row.get("action") or [0.0] * 19
            if len(vec) < 6:
                vec = list(vec) + [0.0] * (6 - len(vec))
            sample = HumanActionSample(
                lx=float(vec[0]),
                ly=float(vec[1]),
                rx=float(vec[2]),
                ry=float(vec[3]),
                r2=float(vec[4]),
                l2=float(vec[5]),
                human_takeover=bool(row.get("humanTakeover", False)),
                scene_label=str(row.get("scene", "")),
                human_keys=list(row.get("humanKeys") or []),
                recorded_ai_keys=list(row.get("aiPredictedKeys") or []),
                recorded_shadow_score=(
                    float(row["shadowMatchScore"])
                    if row.get("shadowMatchScore") is not None
                    else None
                ),
            )
            samples.append((ts, sample))
    return samples


def _lookup_human_action(
    actions: list[tuple[float, HumanActionSample]], target_ts: float
) -> HumanActionSample | None:
    if not actions:
        return None
    # Binary search closest timestamp within 0.25s
    lo, hi = 0, len(actions) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if actions[mid][0] < target_ts:
            lo = mid + 1
        else:
            hi = mid
    best_idx = lo
    if best_idx > 0 and abs(actions[best_idx - 1][0] - target_ts) < abs(actions[best_idx][0] - target_ts):
        best_idx -= 1
    ts, sample = actions[best_idx]
    if abs(ts - target_ts) > 0.35:
        return None
    return sample


def extract_frame_features(
    bgr: np.ndarray,
    prev_gray_small: np.ndarray | None,
    dt: float,
    prev_stuck_sec: float,
    video_id: str,
    step_idx: int,
    timestamp_sec: float,
    include_thumb: bool = True,
) -> tuple[FrameStepFeatures, np.ndarray]:
    """Extracts 18-dim SwiftSceneState + extended causal features from a BGR frame."""
    h, w = bgr.shape[:2]
    gray_small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)

    # 1. Motion energy & optical flow (horizontal yaw + radial expansion)
    motion_energy = 0.05
    flow_vx = 0.0
    forward_expansion = 0.0
    if prev_gray_small is not None:
        diff = np.abs(gray_small.astype(np.float32) - prev_gray_small.astype(np.float32)) / 255.0
        motion_energy = float(np.mean(diff))
        if motion_energy >= 0.008:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray_small, gray_small, None, 0.5, 2, 9, 2, 5, 1.1, 0
            )
            # Mid road band (y: 25%..72%)
            mid_flow = flow[9:26, 6:58]
            flow_vx = float(np.clip(np.mean(mid_flow[..., 0]) / 2.5, -1.0, 1.0))
            # Forward expansion: left side flows left (vx<0), right side flows right (vx>0)
            left_vx = float(np.mean(mid_flow[:, :22, 0]))
            right_vx = float(np.mean(mid_flow[:, -22:, 0]))
            forward_expansion = float(np.clip((right_vx - left_vx) / 3.0, -1.0, 1.0))

    stuck_sec = (prev_stuck_sec + max(0.0, dt)) if motion_energy < 0.015 else max(0.0, prev_stuck_sec - dt * 2.0)
    flow_div = min(1.0, motion_energy * 8.0)

    # 2. Bottom-left Classic Minimap GPS Route (Green / Cyan / Yellow / Purple)
    mm = bgr[int(h * 0.805):int(h * 0.975), int(w * 0.015):int(w * 0.180)]
    route_dx_near = 0.0
    route_dx_mid = 0.0
    route_dx_far = 0.0
    route_heading_err = 0.0
    has_active_route = False
    route_conf = 0.0
    wanted_alert = False

    if mm.size > 0:
        mm_small = cv2.resize(mm, (48, 36), interpolation=cv2.INTER_AREA)
        b_c = mm_small[:, :, 0].astype(np.int16)
        g_c = mm_small[:, :, 1].astype(np.int16)
        r_c = mm_small[:, :, 2].astype(np.int16)

        is_green_cyan = (g_c > 155) & (r_c < 155) & ((g_c - r_c) > 45) & ((g_c - b_c) > -55)
        is_cyan_blue = (b_c > 155) & (g_c > 110) & (r_c < 115) & ((b_c - r_c) > 50)
        is_magenta = (r_c > 155) & (b_c > 140) & (g_c < 110) & ((r_c - g_c) > 55)
        is_yellow = (r_c > 185) & (g_c > 165) & (b_c < 95) & ((r_c - b_c) > 95)
        gps_mask = is_green_cyan | is_cyan_blue | is_magenta | is_yellow

        # 3 lookahead bands ahead of player dot (row 0 = far top, row 26 = player car)
        bands = [(19, 27), (12, 19), (4, 12)]  # near, mid, far
        band_dx = []
        total_hits = 0
        for y0, y1 in bands:
            ys, xs = np.where(gps_mask[y0:y1, 2:46])
            cnt = len(xs)
            total_hits += cnt
            if cnt >= 2:
                norm_x = (float(np.mean(xs + 2)) - 23.5) / 23.5
                band_dx.append(float(np.clip(norm_x, -1.0, 1.0)))
            else:
                band_dx.append(None)

        if total_hits >= 4:
            has_active_route = True
            route_conf = min(1.0, total_hits / 45.0)
            valid = [v for v in band_dx if v is not None]
            fallback = valid[0] if valid else 0.0
            route_dx_near = band_dx[0] if band_dx[0] is not None else fallback
            route_dx_mid = band_dx[1] if band_dx[1] is not None else route_dx_near
            route_dx_far = band_dx[2] if band_dx[2] is not None else route_dx_mid
            route_heading_err = float(math.atan2(route_dx_far - route_dx_near, 0.65))

        red_hits = int(np.sum((r_c > 175) & (g_c < 75) & (b_c < 75)))
        blue_hits = int(np.sum((b_c > 175) & (r_c < 80) & (g_c < 130)))
        wanted_alert = (red_hits >= 4 and blue_hits >= 4)

    # 3. Forward road openness (L / C / R edge density) + road center offset
    road_band = gray_small[14:26, :]  # y: 39%..72%
    gx = np.abs(np.diff(road_band.astype(np.float32), axis=1))
    l_clutter = float(np.mean(gx[:, :21])) / 45.0
    c_clutter = float(np.mean(gx[:, 21:42])) / 45.0
    r_clutter = float(np.mean(gx[:, 42:])) / 45.0
    left_open = float(np.clip(1.0 - l_clutter, 0.0, 1.0))
    center_open = float(np.clip(1.0 - c_clutter, 0.0, 1.0))
    right_open = float(np.clip(1.0 - r_clutter, 0.0, 1.0))
    front_block_score = float(np.clip(1.0 - center_open, 0.0, 1.0))
    road_center_offset = float(np.clip((right_open - left_open) * 0.8, -1.0, 1.0))

    # 4. Ego-vehicle lower-center horizontal symmetry & dark/metallic body vs standing protagonist
    #    In GTA 6 3rd-person driving, player car fills x: 38%..62%, y: 55%..88% with strong L-R symmetry!
    ego_roi = gray_small[20:32, 24:40].astype(np.float32)  # 12x16
    ego_mirror = np.fliplr(ego_roi)
    sym_err = float(np.mean(np.abs(ego_roi - ego_mirror))) / 255.0
    ego_grad_h = float(np.mean(np.abs(np.diff(ego_roi, axis=0)))) / 40.0
    # Vehicles have high horizontal symmetry (low sym_err) + strong horizontal bumper/window edges
    ego_vehicle_score = float(np.clip((1.0 - sym_err * 3.8) * 0.65 + min(1.0, ego_grad_h) * 0.35, 0.0, 1.0))

    # Standing protagonist silhouette: narrow vertical column in center (x: 42%..58%, y: 34%..82%)
    # with contrasting flanks on left & right
    center_col = gray_small[12:30, 27:37].astype(np.float32)
    flank_l = gray_small[12:30, 18:26].astype(np.float32)
    flank_r = gray_small[12:30, 38:46].astype(np.float32)
    flank_contrast = abs(float(np.mean(center_col)) - 0.5 * (float(np.mean(flank_l)) + float(np.mean(flank_r)))) / 90.0
    # Lower symmetry than a car rear + strong vertical silhouette
    protagonist_standing_score = float(np.clip(flank_contrast * 0.65 + (sym_err * 2.2) * 0.35, 0.0, 1.0))

    # 5. Combat cues: center aiming reticle / muzzle flash / red damage border / low-sat combat tint
    hsv_small = cv2.cvtColor(cv2.resize(bgr, (64, 36)), cv2.COLOR_BGR2HSV)
    luma_mean = float(np.mean(gray_small)) / 255.0
    sat_mean = float(np.mean(hsv_small[:, :, 1])) / 255.0
    # Border red vignette
    border_r = bgr[:, :, 2].astype(np.int16)
    border_g = bgr[:, :, 1].astype(np.int16)
    border_b = bgr[:, :, 0].astype(np.int16)
    red_mask = (border_r > 165) & ((border_r - border_g) > 65) & ((border_r - border_b) > 65)
    red_border_ratio = float(
        np.mean(red_mask[: max(2, h // 18), :]) + np.mean(red_mask[-max(2, h // 18) :, :])
    ) * 0.5
    combat_cue_score = float(np.clip(red_border_ratio * 8.0 + (0.35 if wanted_alert else 0.0), 0.0, 1.0))

    # 6. Top-Right 6-slot wanted stars (mirrors H264HardwareDecoder calibrated slots)
    star_slots_x = [0.880, 0.899, 0.918, 0.937, 0.956, 0.975]
    star_y = int(round(0.041 * h))
    rx = max(1, int(round(0.0022 * w)))
    ry = max(1, int(round(0.0038 * h)))
    ox = max(rx + 2, int(round(0.0063 * w)))
    oy = max(ry + 2, int(round(0.0112 * h)))
    wanted_stars = 0
    for sx in reversed(star_slots_x):
        cx = int(round(sx * w))
        if cx - ox < 0 or cx + ox >= w or star_y - oy < 0 or star_y + oy >= h:
            break
        core = bgr[star_y - ry : star_y + ry + 1, cx - rx : cx + rx + 1]
        core_luma = (core[:, :, 0].astype(np.float32) + 2.0 * core[:, :, 1] + core[:, :, 2]) * 0.25
        c_mean = float(np.mean(core_luma))
        c_max = float(np.max(core_luma))
        ring_pts = [
            bgr[star_y - oy, cx], bgr[star_y + oy, cx],
            bgr[star_y, cx - ox], bgr[star_y, cx + ox],
        ]
        r_mean = float(np.mean([(int(p[0]) + 2 * int(p[1]) + int(p[2])) * 0.25 for p in ring_pts]))
        if c_max >= 115 and c_mean >= 105 and (c_mean - r_mean) >= 42.0:
            wanted_stars += 1
        else:
            break
    if wanted_stars >= 1:
        wanted_alert = True

    # 7. Menu / Map / Static UI score
    # Menus have very low motion AND either dark background or uniform flat panels
    flat_ratio = float(np.mean(gx < 3.0))
    menu_ui_score = float(np.clip((1.0 - min(1.0, motion_energy * 25.0)) * 0.65 + flat_ratio * 0.35, 0.0, 1.0))

    feat = FrameStepFeatures(
        video_id=video_id,
        step_idx=step_idx,
        timestamp_sec=round(timestamp_sec, 2),
        route_dx_near=round(route_dx_near, 4),
        route_dx_mid=round(route_dx_mid, 4),
        route_dx_far=round(route_dx_far, 4),
        route_heading_err=round(route_heading_err, 4),
        has_active_route=has_active_route,
        route_confidence=round(route_conf, 4),
        wanted_alert=wanted_alert,
        motion_energy=round(motion_energy, 5),
        front_block_score=round(front_block_score, 4),
        goal_max_speed=1.0,
        road_center_offset=round(road_center_offset, 4),
        left_open=round(left_open, 4),
        center_open=round(center_open, 4),
        right_open=round(right_open, 4),
        ego_vehicle_score=round(ego_vehicle_score, 4),
        combat_cue_score=round(combat_cue_score, 4),
        flow_vx=round(flow_vx, 4),
        flow_div=round(flow_div, 4),
        stuck_seconds=round(stuck_sec, 2),
        wanted_stars_raw=wanted_stars,
        menu_ui_score=round(menu_ui_score, 4),
        protagonist_standing_score=round(protagonist_standing_score, 4),
        forward_expansion=round(forward_expansion, 4),
        luma_mean=round(luma_mean, 4),
        sat_mean=round(sat_mean, 4),
        thumb_b64=_encode_thumb_b64(bgr) if include_thumb else "",
    )
    return feat, gray_small


def load_video_episode(
    target: Path,
    sample_interval_sec: float = 1.0,
    max_frames: int = 120,
    include_thumbs: bool = True,
) -> VideoEpisodeData:
    """Loads a dataset folder or standalone .mp4/.mov into sequential FrameStepFeatures."""
    if target.is_dir():
        video_path = target / "frames.mp4"
        actions_path = target / "actions.jsonl"
        video_id = target.name
    else:
        video_path = target
        actions_path = target.parent / "actions.jsonl"
        video_id = target.stem

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video with OpenCV: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0

    # Keep sample interval physically causal (<= 1.5s/step) so t+1 is ~1.5s and t+H is ~4.5s.
    # For very long videos (> max_frames * 1.5s), sample a representative contiguous driving/exploring window.
    eff_interval = min(1.5, max(0.5, sample_interval_sec))
    start_t = 0.0
    if duration > max_frames * eff_interval * 1.3:
        # Start 45s in (past intro/title cards) for a crisp dense causal sequence
        start_t = min(45.0, max(0.0, duration - max_frames * eff_interval))

    actions = _load_actions_by_time(actions_path) if target.is_dir() else []

    frames: list[FrameStepFeatures] = []
    prev_gray: np.ndarray | None = None
    prev_stuck = 0.0
    t = start_t
    step_idx = 0

    while step_idx < max_frames and (duration <= 0 or t < duration - 0.1):
        frame_no = int(round(t * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        feat, prev_gray = extract_frame_features(
            bgr=bgr,
            prev_gray_small=prev_gray,
            dt=eff_interval,
            prev_stuck_sec=prev_stuck,
            video_id=video_id,
            step_idx=step_idx,
            timestamp_sec=t,
            include_thumb=include_thumbs,
        )
        prev_stuck = feat.stuck_seconds
        if actions:
            feat.human_action = _lookup_human_action(actions, t)
        frames.append(feat)
        step_idx += 1
        t += eff_interval

    cap.release()
    return VideoEpisodeData(
        video_id=video_id,
        source_path=str(video_path),
        category_hint=_infer_category_hint(target),
        fps_source=round(fps, 2),
        duration_sec=round(duration, 2),
        sample_interval_sec=round(eff_interval, 2),
        has_human_actions=len(actions) > 0,
        frames=frames,
    )
