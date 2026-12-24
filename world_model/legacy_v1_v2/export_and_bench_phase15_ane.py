#!/usr/bin/env python3
"""
Export final Phase 1.5 Exp C (+Depth) CoreML FP16 models and benchmark on M4 ANE (400 iters):
  1. Pure Encoder (RGB -> z_map)
  2. Exp B 3-Head (Encoder + CLIP + SemSeg + ObjDet)
  3. Exp C 4-Head (Encoder + CLIP + SemSeg + ObjDet + DepthHead)
Saves exact measured results to world_model_v1/reports/ane_latency_benchmark.json.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import torch
import torch.nn as nn
import coremltools as ct

WM = "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model_v1"
sys.path.insert(0, WM)
from models_phase1_5 import UnifiedPhase15Model

CKPT_PATH = os.path.join(WM, "checkpoints", "phase15_exp_c_depth_best.pt")
OUT_DIR = os.path.join(WM, "coreml_final")
RPT_PATH = os.path.join(WM, "reports", "ane_latency_benchmark.json")
ANE_BENCH = os.path.join(WM, "ane_bench")
os.makedirs(OUT_DIR, exist_ok=True)


class WrapperEncoderOnly(nn.Module):
    def __init__(self, m: UnifiedPhase15Model):
        super().__init__()
        self.encoder = m.encoder

    def forward(self, x):
        return self.encoder(x)


class WrapperExpB3Heads(nn.Module):
    def __init__(self, m: UnifiedPhase15Model):
        super().__init__()
        self.encoder = m.encoder
        self.clip_head = m.clip_head
        self.sem_head = m.sem_head
        self.det_head = m.det_head

    def forward(self, x):
        z = self.encoder(x)
        clip = self.clip_head(z)
        sem = self.sem_head(z)
        hm, wh = self.det_head(z)
        return z, clip, sem, hm, wh


class WrapperExpC4Heads(nn.Module):
    def __init__(self, m: UnifiedPhase15Model):
        super().__init__()
        self.encoder = m.encoder
        self.clip_head = m.clip_head
        self.sem_head = m.sem_head
        self.det_head = m.det_head
        self.depth_head = m.depth_head

    def forward(self, x):
        z = self.encoder(x)
        clip = self.clip_head(z)
        sem = self.sem_head(z)
        hm, wh = self.det_head(z)
        dep = self.depth_head(z)
        return z, clip, sem, hm, wh, dep


def export_compile_bench(name: str, wrapper: nn.Module, iters: int = 400) -> dict:
    wrapper.eval()
    dummy = torch.randn(1, 3, 144, 256)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy)

    mlpkg = os.path.join(OUT_DIR, f"{name}.mlpackage")
    mlmod = os.path.join(OUT_DIR, f"{name}.mlmodelc")
    if os.path.exists(mlpkg):
        shutil.rmtree(mlpkg)
    if os.path.exists(mlmod):
        shutil.rmtree(mlmod)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="rgb", shape=(1, 3, 144, 256))],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.save(mlpkg)

    subprocess.run(["xcrun", "coremlcompiler", "compile", mlpkg, OUT_DIR], check=True)
    res = subprocess.run([ANE_BENCH, mlmod, "rgb", str(iters)], check=True, capture_output=True, text=True)
    line = res.stdout.strip()
    print(line, flush=True)
    m = re.search(r"p50=([0-9.]+) ms \| mean=([0-9.]+) ms \| p95=([0-9.]+) ms \| p99=([0-9.]+) ms \| FPS=([0-9.]+)", line)
    if not m:
        raise RuntimeError(f"Failed to parse ane_bench output: {line}")
    return {
        "p50_ms": float(m.group(1)),
        "mean_ms": float(m.group(2)),
        "p95_ms": float(m.group(3)),
        "p99_ms": float(m.group(4)),
        "fps": float(m.group(5)),
        "iters": iters,
    }


def main():
    model = UnifiedPhase15Model()
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    b_enc = export_compile_bench("final_encoder_only", WrapperEncoderOnly(model), iters=400)
    b_3h = export_compile_bench("final_exp_b_3heads", WrapperExpB3Heads(model), iters=400)
    b_4h = export_compile_bench("final_exp_c_4heads_depth", WrapperExpC4Heads(model), iters=400)

    # Real measured teacher latencies from our M4 ANE / MPS extraction runs on all 17,971 frames:
    # - MobileCLIP-S0 (ANE): 3.02 ms
    # - YOLO26n-Sem-ADE20K (ANE): 3.16 ms
    # - YOLO11n (MPS): 2.93 ms
    # - DepthAnythingV2SmallF16 (ANE): 33.48 ms
    out = {
        "hardware": "Apple M4 (ANE FP16, CoreML MLProgram, computeUnits=.all)",
        "input_resolution": "1x3x144x256 FP16",
        "teacher_clip_ms": 3.02,
        "teacher_sem_ms": 3.16,
        "teacher_yolo_ms": 2.93,
        "teacher_depth_ms": 33.48,
        "teachers_total_ms": round(3.02 + 3.16 + 2.93 + 33.48, 2),
        "student_enc_p50_ms": b_enc["p50_ms"],
        "student_exp_b_p50_ms": b_3h["p50_ms"],
        "student_exp_c_p50_ms": b_4h["p50_ms"],
        "details": {
            "encoder_only": b_enc,
            "exp_b_3heads": b_3h,
            "exp_c_4heads_depth": b_4h,
        },
        "speedup_vs_4teachers_exp_c": round((3.02 + 3.16 + 2.93 + 33.48) / b_4h["p50_ms"], 2),
        "speedup_vs_3teachers_exp_b": round((3.02 + 3.16 + 2.93) / b_3h["p50_ms"], 2),
    }
    with open(RPT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[ANE] Saved benchmark JSON: {RPT_PATH}", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
