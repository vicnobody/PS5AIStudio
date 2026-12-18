#!/usr/bin/env python3
"""PS5AIStudio Pluggable Policy Studio Server (http://127.0.0.1:8788).

Drop-in compatible with Swift `ACTPolicyClient` (`/health`, `/v1/reset`, `/v1/act_step`),
plus hot-swap & Shadow Mode endpoints:
  GET  /v1/backends
  POST /v1/backend/switch
  POST /v1/backend/reload_distilled
  POST /v1/kill_switch
  GET  /v1/shadow/stats
"""
from __future__ import annotations

import base64
import io
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from policy_studio.extractors.minimap_state import MinimapStateExtractor
from policy_studio.policies.base import ObsPacket
from policy_studio.policies.registry import PolicyRegistry
from policy_studio.safety.arbiter import SafetyArbiter

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "runtime.yaml"


def _load_runtime_cfg() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class PolicyRuntime:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.extractor = MinimapStateExtractor()
        self.registry = PolicyRegistry(cfg)

        active_name = os.environ.get("POLICY_BACKEND", cfg.get("active_backend", "s0_handcraft"))
        fallback_name = cfg.get("fallback_backend", "s0_handcraft")
        shadow_name = os.environ.get("SHADOW_BACKEND", cfg.get("shadow_backend"))
        if shadow_name in (None, "", "off", "none"):
            shadow_backend = None
        else:
            shadow_backend = self.registry.get(shadow_name)

        arb_cfg = cfg.get("arbiter", {})
        self.arbiter = SafetyArbiter(
            active_backend=self.registry.get(active_name),
            fallback_backend=self.registry.get(fallback_name),
            shadow_backend=shadow_backend,
            fps=float(arb_cfg.get("fps", 30.0)),
            blend_duration_s=float(arb_cfg.get("blend_duration_s", 0.25)),
            stale_timeout_ms=float(arb_cfg.get("stale_timeout_ms", 80.0)),
            max_steer_rate_per_step=float(arb_cfg.get("max_steer_rate_per_step", 0.45)),
            max_throttle_rate_per_step=float(arb_cfg.get("max_throttle_rate_per_step", 0.50)),
            max_brake_rate_per_step=float(arb_cfg.get("max_brake_rate_per_step", 0.60)),
            ema_alpha=float(arb_cfg.get("ema_alpha", 0.65)),
        )
        self.seq = 0
        self.last_ts = time.perf_counter()
        self.total_calls = 0
        self.avg_ms = 0.0


_cfg = _load_runtime_cfg()
_rt = PolicyRuntime(_cfg)

app = FastAPI(title="PS5AIStudio Pluggable Policy Studio Server")


class StepRequest(BaseModel):
    image_b64: str
    speed_proxy: float = 0.05
    scene: str = "driving"
    goal_skill: str = "follow"
    goal_max_speed: float = 1.0
    human_intervention: bool = False


class SwitchBackendRequest(BaseModel):
    active_backend: str | None = None
    shadow_backend: str | None = None  # "off" or "" disables shadow mode


class KillSwitchRequest(BaseModel):
    enabled: bool


@app.get("/health")
def health() -> dict[str, Any]:
    with _rt.lock:
        return {
            "status": "ok",
            "ready": True,
            "server": "policy_studio",
            "active_backend": _rt.arbiter.active.name,
            "shadow_backend": _rt.arbiter.shadow.name if _rt.arbiter.shadow else "off",
            "fallback_backend": _rt.arbiter.fallback.name,
            "kill_switch": _rt.arbiter.kill_switch,
            "total_calls": _rt.total_calls,
            "avg_ms": round(_rt.avg_ms, 3),
        }


@app.get("/v1/backends")
def list_backends() -> dict[str, Any]:
    with _rt.lock:
        return {
            "active_backend": _rt.arbiter.active.name,
            "shadow_backend": _rt.arbiter.shadow.name if _rt.arbiter.shadow else "off",
            "fallback_backend": _rt.arbiter.fallback.name,
            "kill_switch": _rt.arbiter.kill_switch,
            "backends": _rt.registry.list_backends(),
        }


@app.post("/v1/backend/switch")
def switch_backend(req: SwitchBackendRequest) -> dict[str, Any]:
    with _rt.lock:
        try:
            if req.active_backend:
                new_active = _rt.registry.get(req.active_backend)
                _rt.arbiter.switch_active(new_active)
            if req.shadow_backend is not None:
                if req.shadow_backend in ("", "off", "none"):
                    _rt.arbiter.set_shadow(None)
                else:
                    new_shadow = _rt.registry.get(req.shadow_backend)
                    _rt.arbiter.set_shadow(new_shadow)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        return {
            "status": "switched",
            "active_backend": _rt.arbiter.active.name,
            "shadow_backend": _rt.arbiter.shadow.name if _rt.arbiter.shadow else "off",
        }


@app.post("/v1/backend/reload_distilled")
def reload_distilled() -> dict[str, Any]:
    with _rt.lock:
        _rt.registry.reload_distilled()
        if _rt.arbiter.active.name == "s0_distilled":
            _rt.arbiter.switch_active(_rt.registry.get("s0_distilled"))
        if _rt.arbiter.shadow and _rt.arbiter.shadow.name == "s0_distilled":
            _rt.arbiter.set_shadow(_rt.registry.get("s0_distilled"))
        return {"status": "reloaded", "backend": "s0_distilled"}


@app.post("/v1/kill_switch")
def set_kill_switch(req: KillSwitchRequest) -> dict[str, Any]:
    with _rt.lock:
        _rt.arbiter.set_kill_switch(req.enabled)
        return {"kill_switch": _rt.arbiter.kill_switch}


@app.get("/v1/shadow/stats")
def shadow_stats() -> dict[str, Any]:
    with _rt.lock:
        return _rt.arbiter.get_shadow_stats().to_dict()


@app.post("/v1/reset")
def reset_runtime() -> dict[str, Any]:
    with _rt.lock:
        _rt.extractor.reset()
        _rt.arbiter.reset()
        _rt.seq = 0
        return {"status": "reset", "active_backend": _rt.arbiter.active.name}


@app.post("/v1/act_step")
def act_step(req: StepRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        raw_bytes = base64.b64decode(req.image_b64)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        frame_rgb = np.asarray(img, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}")

    with _rt.lock:
        now = time.perf_counter()
        dt = max(0.005, min(0.25, now - _rt.last_ts))
        _rt.last_ts = now
        _rt.seq += 1

        state = _rt.extractor.extract(
            frame_rgb,
            dt=dt,
            goal_skill=req.goal_skill,
            goal_max_speed=req.goal_max_speed,
        )
        obs = ObsPacket(
            seq=_rt.seq,
            monotonic_ns=time.monotonic_ns(),
            frame_rgb=frame_rgb,
            state=state,
            prev_stuck_s=_rt.extractor.stuck_seconds,
            scene=req.scene,
        )
        decision = _rt.arbiter.step(obs, human_intervention=req.human_intervention)
        total_ms = (time.perf_counter() - t0) * 1000.0
        _rt.total_calls += 1
        _rt.avg_ms = (_rt.avg_ms * (_rt.total_calls - 1) + total_ms) / _rt.total_calls

        extra = decision.action.extra if isinstance(decision.action.extra, dict) else {}
        return {
            "action": decision.action.to_dualsense_19dim(),
            "latency_ms": round(total_ms, 3),
            "active_backend": decision.active_backend,
            "effective_backend": decision.effective_backend,
            "used_fallback": decision.used_fallback,
            "fallback_reason": decision.fallback_reason,
            "blending_progress": round(decision.blending_progress, 3),
            "s0_mode": extra.get("s0_mode", state.inferred_mode),
            "s0_mode_conf": extra.get("s0_mode_conf", 0.5),
            "can_bypass_vlm": bool(extra.get("can_bypass_vlm", False)),
            "scene_state": state.to_dict(),
            "shadow": decision.shadow_stats.to_dict(),
        }


@app.get("/v1/s0/report")
def get_s0_distill_report() -> dict[str, Any]:
    report_path = Path(__file__).resolve().parent / "data" / "distill_report.json"
    if not report_path.exists():
        return {"ready": False, "message": "No System 0 distillation report generated yet."}
    import json
    return {"ready": True, "report": json.loads(report_path.read_text(encoding="utf-8"))}


@app.post("/v1/s0/distill_from_videos")
def distill_s0_from_videos(rounds: int = 32, rebuild_dataset: bool = True) -> dict[str, Any]:
    """Extract features from datasets/*/frames.mp4, train world model + mode judge,
    evolve System 0 policy, promote to s0_distilled/best.py, and hot-reload."""
    from policy_studio.eval.distill_from_videos import run_distillation

    try:
        report = run_distillation(rounds=max(8, min(rounds, 120)), rebuild_dataset=rebuild_dataset, promote=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"System 0 distillation failed: {exc}")

    reloaded = False
    with _rt.lock:
        if _rt.arbiter.active.name == "s0_distilled":
            _rt.arbiter.switch_active(create_backend("s0_distilled"))
            reloaded = True
        if _rt.arbiter.shadow is not None and _rt.arbiter.shadow.name == "s0_distilled":
            _rt.arbiter.set_shadow(create_backend("s0_distilled"))
            reloaded = True

    return {
        "status": "ok",
        "reloaded_live": reloaded,
        "transitions": report["dataset_summary"].get("total_transitions", 0),
        "baseline_handcraft": report["baseline_handcraft"]["combined_score"],
        "distilled_best": report["best_metrics"]["combined_score"],
        "improvement": report["improvement_vs_handcraft"],
        "mode_judge_accuracy": report["mode_judge_stats"].get("train_accuracy", 0.0),
        "p99_ms": report["best_metrics"]["p99_latency_ms"],
        "promoted": report["promoted"],
    }


def main() -> None:
    host = os.environ.get("POLICY_HOST", _cfg.get("host", "127.0.0.1"))
    port = int(os.environ.get("POLICY_PORT", _cfg.get("port", 8788)))
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
