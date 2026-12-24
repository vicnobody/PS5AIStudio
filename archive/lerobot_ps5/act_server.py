#!/usr/bin/env python3
"""
Ultra-fast local LeRobot ACT (Action Chunking with Transformers) 30Hz Inference Server
running on Apple Silicon MPS (`http://127.0.0.1:8788`).

Endpoints:
  GET  /health         -> model readiness & avg latency
  POST /v1/reset       -> reset ACT internal action queue (call at episode start / takeover release)
  POST /v1/act_step    -> takes 256x256 JPEG (or base64) + 6-dim skill state -> returns 19-dim DualSense action!
"""
import base64
import io
import os
import threading
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor import PolicyProcessorPipeline

DEFAULT_MODEL_PATH = os.environ.get(
    "ACT_MODEL_PATH",
    "/Users/hsucw/.gemini/antigravity/scratch/PS5GeminiAgent/outputs/act_ps5_v1/checkpoints/last/pretrained_model",
)
HOST = os.environ.get("ACT_HOST", "127.0.0.1")
PORT = int(os.environ.get("ACT_PORT", "8788"))

app = FastAPI(title="Local LeRobot ACT 30Hz PS5 Policy Server (Apple M4 MPS)")

_lock = threading.Lock()
_policy: ACTPolicy | None = None
_preprocessor = None
_postprocessor = None
_device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
_total_calls = 0
_avg_ms = 0.0
_loaded_path = ""


class ActStepRequest(BaseModel):
    image_b64: str
    speed_proxy: float = 0.05
    scene: str = "driving"  # driving | on_foot | cracking | flying | combat | general


def _load_policy():
    global _policy, _preprocessor, _postprocessor, _loaded_path
    path = Path(DEFAULT_MODEL_PATH)
    if not path.exists():
        raise RuntimeError(f"ACT checkpoint not found at {path}")
    print(f"[act_server] Loading ACTPolicy + Pre/Post Processors from {path} onto {_device}...", flush=True)
    t0 = time.perf_counter()
    policy = ACTPolicy.from_pretrained(str(path))
    policy.to(_device)
    policy.eval()
    policy.reset()

    pre = PolicyProcessorPipeline.from_pretrained(str(path), config_filename="policy_preprocessor.json")
    post = PolicyProcessorPipeline.from_pretrained(str(path), config_filename="policy_postprocessor.json")

    _policy = policy
    _preprocessor = pre
    _postprocessor = post
    _loaded_path = str(path)

    # Warmup Metal shaders
    dummy_img = torch.zeros((3, 256, 256), dtype=torch.float32)
    dummy_state = torch.tensor([0.05, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    with torch.inference_mode():
        batch = _preprocessor({
            "observation.images.main": dummy_img,
            "observation.state": dummy_state,
        })
        act = policy.select_action(batch)
        _ = _postprocessor({"action": act})
    policy.reset()
    print(f"[act_server] Ready on {_device} in {(time.perf_counter()-t0)*1000:.1f}ms!", flush=True)


@app.on_event("startup")
def on_startup():
    _load_policy()


@app.get("/health")
def health():
    return {
        "status": "ok" if _policy is not None else "loading",
        "ready": _policy is not None,
        "device": str(_device),
        "model_path": _loaded_path,
        "total_calls": _total_calls,
        "avg_latency_ms": round(_avg_ms, 2),
    }


@app.post("/v1/reset")
def reset_policy():
    if _policy is not None:
        with _lock:
            _policy.reset()
    return {"ok": True}


@app.post("/v1/act_step")
def act_step(req: ActStepRequest):
    global _total_calls, _avg_ms
    if _policy is None:
        raise HTTPException(status_code=503, detail="ACT policy not loaded")

    t0 = time.perf_counter()
    raw = base64.b64decode(req.image_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.size != (256, 256):
        img = img.resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(arr).permute(2, 0, 1)

    cat = req.scene
    state_vec = [
        float(req.speed_proxy),
        1.0 if cat == "driving" else 0.0,
        1.0 if cat == "on_foot" else 0.0,
        1.0 if cat in ("cracking", "cracking_minigame") else 0.0,
        1.0 if cat == "flying" else 0.0,
        1.0 if cat == "combat" else 0.0,
    ]
    state_tensor = torch.tensor(state_vec, dtype=torch.float32)

    with _lock:
        with torch.inference_mode():
            batch = _preprocessor({
                "observation.images.main": img_tensor,
                "observation.state": state_tensor,
            })
            act = _policy.select_action(batch)
            unnorm = _postprocessor({"action": act})["action"]
    act_list: List[float] = unnorm.squeeze(0).detach().cpu().tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _total_calls += 1
    _avg_ms = (_avg_ms * (_total_calls - 1) + elapsed_ms) / _total_calls

    return {
        "action": act_list,
        "latency_ms": round(elapsed_ms, 2),
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
