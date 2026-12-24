#!/usr/bin/env python3
"""
Export the ACTUAL GCP-trained V2 F1 weights (`vision_v2_f1_best.pt` + `wm_v2_f1_best.pt`)
to Apple M4 ANE CoreML FP16 `.mlpackage` & compiled `.mlmodelc` inside `world_model_v1/v2_f1_trained/coreml_v2_f1/`
(zero overwrite of V1 production models!) and run a real 250-iteration Apple M4 ANE latency benchmark!
"""
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct

PS5_ROOT = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
BUNDLE_DIR = os.path.join(PS5_ROOT, "world_model_v1", "gcp_v2_bundle")
TRAINED_DIR = os.path.join(PS5_ROOT, "world_model_v1", "v2_f1_trained")
OUT_DIR = os.path.join(TRAINED_DIR, "coreml_v2_f1")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, BUNDLE_DIR)

from models_v2_f1 import IMG_H, IMG_W, Z_CH, Z_H, Z_W, ACT_DIM, INTENT_DIM, VisionV2F1Unified, WorldModelV2F1


class VisionDeployWrapper(nn.Module):
    """Inference-only wrapper (drops training-only ReconDecoderV2) returning flat tuple for CoreML ANE."""
    def __init__(self, m: VisionV2F1Unified):
        super().__init__()
        self.m = m

    def forward(self, image: torch.Tensor):
        o = self.m(image, run_decoder=False)
        return (
            o["z"],
            o["sem_logits"],
            o["depth"],
            o["det_hm_logits"],
            o["det_wh"],
            o["clip"],
            o["game_state_logits"],
            o["qte_logits"],
            o["nav_aux"],
            o["s0_route_logits"],
            o["s0_act_cont"],
            o["s0_act_btn_logits"],
        )


class WorldModelDeployWrapper(nn.Module):
    def __init__(self, m: WorldModelV2F1):
        super().__init__()
        self.m = m

    def forward(self, z_seq, a_hist, dt_seq, valid_mask, intent_vec, nav_hint, dt_next):
        o = self.m(z_seq, a_hist, dt_seq, valid_mask, intent_vec, nav_hint, dt_next, a_exec=None)
        return (
            o["act_cont"],
            o["act_btn_logits"],
            o["risk_05s_logit"],
            o["stuck_logit"],
            o["p_done_logit"],
            o["traj5"],
            o["z_next_pred"],
        )


def compile_mlpackage(pkg_path: str, out_dir: str) -> str:
    cmd = ["xcrun", "coremlcompiler", "compile", pkg_path, out_dir]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return os.path.join(out_dir, os.path.basename(pkg_path).replace(".mlpackage", ".mlmodelc"))


def bench_mlmodel(mlmodel, sample_dict, warmup: int = 30, iters: int = 250):
    for _ in range(warmup):
        _ = mlmodel.predict(sample_dict)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = mlmodel.predict(sample_dict)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
    }


def main():
    print("[CoreML] Loading ACTUAL GCP-trained V2 F1 weights...", flush=True)
    vis = VisionV2F1Unified().eval()
    vis.load_state_dict(torch.load(os.path.join(TRAINED_DIR, "vision_v2_f1_best.pt"), map_location="cpu", weights_only=False)["model"], strict=True)
    wm = WorldModelV2F1().eval()
    wm.load_state_dict(torch.load(os.path.join(TRAINED_DIR, "wm_v2_f1_best.pt"), map_location="cpu", weights_only=False)["model"], strict=True)

    # 1. Convert VisionV2F1Unified (deploy)
    vis_wrap = VisionDeployWrapper(vis).eval()
    x_img = torch.randn(1, 3, IMG_H, IMG_W)
    with torch.no_grad():
        tr_vis = torch.jit.trace(vis_wrap, (x_img,))
    vis_pkg = os.path.join(OUT_DIR, "VisionV2F1Unified.mlpackage")
    if os.path.exists(vis_pkg):
        shutil.rmtree(vis_pkg)
    vis_ml = ct.convert(
        tr_vis,
        inputs=[ct.TensorType(name="image", shape=x_img.shape, dtype=np.float16)],
        outputs=[
            ct.TensorType(name=n, dtype=np.float16)
            for n in ["z", "sem_logits", "depth", "det_hm_logits", "det_wh", "clip", "game_state_logits", "qte_logits", "nav_aux", "s0_route_logits", "s0_act_cont", "s0_act_btn_logits"]
        ],
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    vis_ml.save(vis_pkg)
    vis_c = compile_mlpackage(vis_pkg, OUT_DIR)
    print(f"[CoreML] Compiled Vision -> {vis_c}", flush=True)

    # 2. Convert WorldModelV2F1
    wm_wrap = WorldModelDeployWrapper(wm).eval()
    z_seq = torch.randn(1, 8, Z_CH, Z_H, Z_W)
    a_hist = torch.zeros(1, 8, ACT_DIM)
    dt_seq = torch.linspace(0.5, 0.0, 8).unsqueeze(0)
    vm = torch.ones(1, 8)
    ivec = torch.randn(1, INTENT_DIM)
    nav_h = torch.zeros(1, 1)
    dt_n = torch.full((1, 1), 0.066)
    with torch.no_grad():
        tr_wm = torch.jit.trace(wm_wrap, (z_seq, a_hist, dt_seq, vm, ivec, nav_h, dt_n))
    wm_pkg = os.path.join(OUT_DIR, "WorldModelV2F1.mlpackage")
    if os.path.exists(wm_pkg):
        shutil.rmtree(wm_pkg)
    wm_ml = ct.convert(
        tr_wm,
        inputs=[
            ct.TensorType(name="z_seq", shape=z_seq.shape, dtype=np.float16),
            ct.TensorType(name="a_hist", shape=a_hist.shape, dtype=np.float16),
            ct.TensorType(name="dt_seq", shape=dt_seq.shape, dtype=np.float16),
            ct.TensorType(name="valid_mask", shape=vm.shape, dtype=np.float16),
            ct.TensorType(name="intent_vec", shape=ivec.shape, dtype=np.float16),
            ct.TensorType(name="nav_hint", shape=nav_h.shape, dtype=np.float16),
            ct.TensorType(name="dt_next", shape=dt_n.shape, dtype=np.float16),
        ],
        outputs=[
            ct.TensorType(name=n, dtype=np.float16)
            for n in ["act_cont", "act_btn_logits", "risk_05s_logit", "stuck_logit", "p_done_logit", "traj5", "z_next_pred"]
        ],
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    wm_ml.save(wm_pkg)
    wm_c = compile_mlpackage(wm_pkg, OUT_DIR)
    print(f"[CoreML] Compiled WorldModel -> {wm_c}", flush=True)

    # 3. Real 250-iter Apple M4 ANE benchmark
    print("[CoreML] Running real 250-iteration Apple M4 ANE FP16 benchmark...", flush=True)
    vis_b = bench_mlmodel(vis_ml, {"image": x_img.numpy().astype(np.float16)})
    wm_b = bench_mlmodel(wm_ml, {
        "z_seq": z_seq.numpy().astype(np.float16),
        "a_hist": a_hist.numpy().astype(np.float16),
        "dt_seq": dt_seq.numpy().astype(np.float16),
        "valid_mask": vm.numpy().astype(np.float16),
        "intent_vec": ivec.numpy().astype(np.float16),
        "nav_hint": nav_h.numpy().astype(np.float16),
        "dt_next": dt_n.numpy().astype(np.float16),
    })
    total_mean = round(vis_b["mean_ms"] + wm_b["mean_ms"], 3)
    total_p50 = round(vis_b["p50_ms"] + wm_b["p50_ms"], 3)
    res = {
        "vision_ane_fp16": vis_b,
        "world_model_ane_fp16": wm_b,
        "total_mean_ms": total_mean,
        "total_p50_ms": total_p50,
        "fps_mean": round(1000.0 / total_mean, 1),
        "budget_5ms_pass": total_mean <= 5.0,
        "artifacts": {"vision_mlmodelc": vis_c, "world_model_mlmodelc": wm_c},
    }
    out_j = os.path.join(TRAINED_DIR, "coreml_m4_ane_real_benchmark.json")
    with open(out_j, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
