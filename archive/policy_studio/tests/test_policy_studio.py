"""Unit & integration tests for PS5AIStudio Policy Studio."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

from policy_studio.eval.replay_eval import build_synthetic_benchmark, evaluate_backend
from policy_studio.extractors.minimap_state import MinimapStateExtractor
from policy_studio.policies.base import ActionStep, ObsPacket, SceneState
from policy_studio.policies.registry import PolicyRegistry
from policy_studio.policies.s0_distilled.best import S0DistilledPolicy
from policy_studio.policies.s0_handcraft import S0HandcraftPolicy
from policy_studio.policies.s0_hybrid_residual import S0HybridResidualPolicy
from policy_studio.safety.arbiter import SafetyArbiter


def _make_gta6_frame(route_x_frac: float = 0.75, color_rgb: tuple[int, int, int] = (230, 30, 210), wanted: bool = False) -> np.ndarray:
    """Create a synthetic 256x256 RGB frame with a Classic bottom-left minimap GPS route."""
    img = np.full((256, 256, 3), 40, dtype=np.uint8)
    # Minimap region roughly x=[4..50], y=[184..247]
    mm_x1, mm_y1, mm_x2, mm_y2 = 4, 184, 50, 247
    img[mm_y1:mm_y2, mm_x1:mm_x2] = (30, 35, 42)
    # Draw vertical GPS line at route_x_frac inside minimap
    rx = int(mm_x1 + route_x_frac * (mm_x2 - mm_x1))
    cv2.line(img, (rx, mm_y1 + 6), (rx, mm_y2 - 14), color_rgb, thickness=3)
    if wanted:
        # Flashing red + blue police search zones inside minimap
        img[mm_y1 + 2 : mm_y1 + 12, mm_x1 + 2 : mm_x1 + 16] = (255, 10, 10)
        img[mm_y1 + 2 : mm_y1 + 12, mm_x1 + 18 : mm_x1 + 32] = (10, 60, 255)
    return img


def test_minimap_extractor_magenta_and_cyan_and_wanted():
    ext = MinimapStateExtractor()
    # Magenta route on the right -> positive route_dx
    right_frame = _make_gta6_frame(route_x_frac=0.80, color_rgb=(235, 25, 220), wanted=False)
    st_r = ext.extract(right_frame)
    assert st_r.has_active_route is True
    assert st_r.route_dx[0] > 0.25
    assert st_r.wanted_alert is False

    # Cyan-blue route on the left + police wanted alert
    left_frame = _make_gta6_frame(route_x_frac=0.20, color_rgb=(20, 200, 255), wanted=True)
    st_l = ext.extract(left_frame)
    assert st_l.has_active_route is True
    assert st_l.route_dx[0] < -0.25
    assert st_l.wanted_alert is True


def test_arbiter_hot_swap_blend_and_fallback_and_shadow():
    class ConstantBackend:
        def __init__(self, name: str, steer: float):
            self.name = name
            self.steer = steer

        def reset(self) -> None:
            pass

        def infer(self, obs: ObsPacket) -> list[ActionStep]:
            return [ActionStep(steer=self.steer, throttle=0.5, brake=0.0)]

    class BrokenBackend:
        name = "broken"

        def reset(self) -> None:
            pass

        def infer(self, obs: ObsPacket) -> list[ActionStep]:
            return [ActionStep(steer=float("nan"), throttle=0.5, brake=0.0)]

    fallback = S0HandcraftPolicy()
    arbiter = SafetyArbiter(
        active_backend=ConstantBackend("left_pol", -0.8),
        fallback_backend=fallback,
        shadow_backend=ConstantBackend("right_shadow", 0.4),
        fps=30.0,
        blend_duration_s=0.2,  # 6 steps
        ema_alpha=1.0,
        max_steer_rate_per_step=1.0,
    )
    obs = ObsPacket(seq=1, monotonic_ns=1, frame_rgb=None, state=SceneState(route_dx=(0.2, 0.2, 0.2), has_active_route=True))
    d1 = arbiter.step(obs)
    assert abs(d1.action.steer - (-0.8)) < 1e-3
    assert d1.shadow_stats.samples == 1
    assert d1.shadow_stats.mae_steer > 1.0

    # Hot-swap to +0.8: first tick must blend smoothly instead of snapping to +0.8
    arbiter.switch_active(ConstantBackend("right_pol", 0.8))
    d2 = arbiter.step(obs)
    assert d2.blending_progress < 1.0
    assert -0.8 < d2.action.steer < 0.0

    # Broken/NaN backend must fall back to s0_handcraft cleanly
    arbiter.switch_active(BrokenBackend())
    d3 = arbiter.step(obs)
    assert d3.used_fallback is True
    assert "s0_handcraft" in d3.effective_backend

    # Human intervention / kill switch must output neutral
    d4 = arbiter.step(obs, human_intervention=True)
    assert d4.action.steer == 0.0 and d4.action.throttle == 0.0 and d4.action.brake == 0.0


def test_replay_eval_beats_latency_budget():
    episodes = build_synthetic_benchmark(num_steps=120)
    for backend in [S0HandcraftPolicy(), S0DistilledPolicy(), S0HybridResidualPolicy()]:
        metrics = evaluate_backend(backend, episodes, latency_budget_ms=2.0)
        assert metrics.samples == 120
        assert metrics.passed_latency_gate is True
        assert metrics.composite_score < 0.25


def test_fastapi_server_endpoints():
    from policy_studio.server import (
        KillSwitchRequest,
        StepRequest,
        SwitchBackendRequest,
        act_step,
        health,
        list_backends,
        reset_runtime,
        set_kill_switch,
        shadow_stats,
        switch_backend,
    )

    h = health()
    assert h["ready"] is True
    assert h["server"] == "policy_studio"

    b = list_backends()
    names = [x["name"] for x in b["backends"]]
    assert "s0_handcraft" in names and "s0_distilled" in names and "s0_hybrid_residual" in names

    sw = switch_backend(SwitchBackendRequest(active_backend="s0_distilled", shadow_backend="s0_handcraft"))
    assert sw["active_backend"] == "s0_distilled"
    assert sw["shadow_backend"] == "s0_handcraft"

    frame = _make_gta6_frame(route_x_frac=0.78)
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    res = act_step(StepRequest(image_b64=b64, speed_proxy=0.05, scene="driving"))
    assert len(res["action"]) == 19
    assert res["active_backend"] == "s0_distilled"
    assert res["scene_state"]["has_active_route"] is True
    assert res["shadow"]["samples"] >= 1

    st = shadow_stats()
    assert st["shadow_backend"] == "s0_handcraft"

    ks = set_kill_switch(KillSwitchRequest(enabled=True))
    assert ks["kill_switch"] is True
    res_ks = act_step(StepRequest(image_b64=b64))
    assert res_ks["action"][0] == 0.0 and res_ks["action"][4] == 0.0
    set_kill_switch(KillSwitchRequest(enabled=False))


def test_video_world_model_and_mode_judge():
    from policy_studio.sim.video_world_model import System0ModeJudge, VideoDynamicsWorldModel

    rng = np.random.default_rng(7)
    n = 120
    feats = rng.uniform(0.0, 0.4, size=(n, 18)).astype(np.float32)
    # Create separable driving vs combat synthetic clusters
    feats[:60, 14] = 0.85   # high ego_vehicle_score
    feats[:60, 15] = 0.05   # low combat_cue_score
    feats[60:, 14] = 0.10
    feats[60:, 15] = 0.80
    cats = np.array(["driving"] * 60 + ["combat"] * 60)

    judge, jstats = System0ModeJudge.fit(feats, cats)
    assert jstats["train_accuracy"] >= 0.95
    pred_drv, conf_drv = judge.predict(feats[0])
    pred_cmb, conf_cmb = judge.predict(feats[70])
    assert pred_drv == "driving" and conf_drv > 0.6
    assert pred_cmb == "combat" and conf_cmb > 0.6

    acts = rng.uniform(-0.5, 0.5, size=(n, 19)).astype(np.float32)
    nxt = np.clip(feats + 0.02 * rng.normal(size=feats.shape).astype(np.float32), -1.0, 1.0)
    wm, wstats = VideoDynamicsWorldModel.fit(feats, acts, nxt)
    assert wstats["samples"] == n
    sim = wm.simulate_policy(S0DistilledPolicy(), feats[:60], horizon=20, n_rollouts=6)
    assert sim.episodes_simulated == 6
    assert 0.0 <= sim.sim_score <= 1.0


def test_s0_distilled_outputs_rx_and_server_report():
    from policy_studio.server import (
        KillSwitchRequest,
        StepRequest,
        act_step,
        get_s0_distill_report,
        reset_runtime,
        set_kill_switch,
    )

    set_kill_switch(KillSwitchRequest(enabled=False))
    frame = _make_gta6_frame(route_x_frac=0.80)
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    res = act_step(StepRequest(image_b64=b64, speed_proxy=0.1, scene="driving"))
    assert "s0_mode" in res and "s0_mode_conf" in res and "can_bypass_vlm" in res
    assert res["scene_state"]["road_center_offset"] is not None

    rep = get_s0_distill_report()
    assert rep["ready"] is True
    assert rep["report"]["promoted"] is True
    set_kill_switch(KillSwitchRequest(enabled=False))
    reset_runtime()


def test_3class_s0_distilled_on_foot_safety_and_swift_artifact():
    import json
    from pathlib import Path
    from policy_studio.policies.s0_distilled.best import MODE_JUDGE_CLASSES, S0DistilledPolicy

    assert set(MODE_JUDGE_CLASSES) == {"combat", "driving", "on_foot"}

    # Construct a clear on_foot feature state (no active route, low front_block, low combat_cue, positive motion/road offset)
    st = SceneState(
        has_active_route=False,
        route_confidence=0.0,
        motion_energy=0.06,
        front_block_score=0.10,
        road_center_offset=0.25,
        left_open_score=0.60,
        center_open_score=0.75,
        right_open_score=0.80,
        ego_vehicle_score=0.20,
        combat_cue_score=0.0,
        flow_div=0.45,
    )
    pol = S0DistilledPolicy()
    out = pol.infer(ObsPacket(seq=1, monotonic_ns=1, frame_rgb=None, state=st, scene="on_foot"))[0]
    assert out.extra["s0_mode"] == "on_foot"
    assert out.throttle == 0.0
    assert out.brake == 0.0
    assert out.left_y < 0.0

    swift_art_path = Path(__file__).resolve().parent.parent.parent / "datasets" / "s0_swift_model.json"
    assert swift_art_path.exists()
    art = json.loads(swift_art_path.read_text(encoding="utf-8"))
    assert art["classes"] == ["combat", "driving", "on_foot"]
    assert len(art["judgeWeights"]) == 18
    assert all(len(row) == 3 for row in art["judgeWeights"])
    assert len(art["judgeBias"]) == 3
    assert art["modeAccuracy"] >= 0.92
