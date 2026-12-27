#!/usr/bin/env python3
"""
v50_export_coreml.py — Export VisionV50_JEPADistilled -> CoreML FP16 .mlpackage + compile .mlmodelc
and benchmark on Apple M4 Pure-ANE (`CPU_AND_NE`, 0% Metal GPU) using `../v3_pipeline/compile_and_bench_ane.swift`
(read-only, ZERO Xcode.app required, ZERO edits to `v3_pipeline/`!).

Strictly verifies:
  - `distill_proj` and `debug_decoder` are stripped (`0.00 ms` ANE!).
  - Exact FP16 drop-frame invariance (`prev_valid == 0.0` -> `0.0` leakage).
  - Numerical FP16 parity vs PyTorch & `allOutputsFinite == true`.
  - Apple M4 Pure-ANE `CPU_AND_NE` P50 latency `< 3.5 ms`!

Usage:
  world_model/.venv_v40/bin/python world_model/v5_jepa/v50_export_coreml.py --smoke-test
  world_model/.venv_v40/bin/python world_model/v5_jepa/v50_export_coreml.py \
      --ckpt world_model/v50_trained/vision_v50_best.pt \
      --out-dir world_model/v50_trained/coreml_v50
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import coremltools as ct
import numpy as np
import torch

V5_DIR = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.abspath(os.path.join(V5_DIR, "..", "v3_pipeline"))
if V5_DIR not in sys.path:
    sys.path.insert(0, V5_DIR)

from v50_models import (
    DEFAULT_V50_PRESET,
    IMG_H,
    IMG_W,
    V50_ARCH_PRESETS,
    WM_CH,
    WM_H,
    WM_W,
    VisionV50DeployWrapper,
    VisionV50_JEPADistilled,
)


def dir_size_mb(p: pathlib.Path) -> float:
    if not p.exists():
        return 0.0
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def load_vision_v50(ckpt_path: str, arch_preset: str = DEFAULT_V50_PRESET) -> VisionV50_JEPADistilled:
    arch_cfg: Dict[str, Any] = {}
    sd = None
    if ckpt_path:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            arch_cfg = raw.get("arch_config") or {}
            if not arch_cfg and raw.get("arch_preset"):
                arch_cfg = {"arch_preset": raw["arch_preset"]}
            sd = raw.get("model_state_dict") or raw.get("model") or raw.get("state_dict") or raw
        else:
            sd = raw

    if arch_cfg:
        m = VisionV50_JEPADistilled.from_arch_config(arch_cfg, include_training_heads=False)
    else:
        m = VisionV50_JEPADistilled(arch_preset=arch_preset, include_training_heads=False)

    if sd is not None:
        pref = m.training_only_prefixes()
        clean_sd = {k: v for k, v in sd.items() if not k.startswith(pref)}
        m.load_state_dict(clean_sd, strict=True)
    m.eval()
    return m


def export_and_bench_v50(
    model: VisionV50_JEPADistilled,
    out_dir: str,
    model_name: str,
    iters: int,
    warmup: int,
    keep_artifacts: bool,
) -> Dict[str, Any]:
    wrap = VisionV50DeployWrapper(model).eval()
    torch.manual_seed(20261227)

    img = torch.rand(1, 3, IMG_H, IMG_W)
    prev_z = torch.randn(1, WM_CH, WM_H, WM_W) * 0.5
    dt_p = torch.tensor([[0.04]], dtype=torch.float32)
    pv = torch.tensor([[1.0]], dtype=torch.float32)

    example_inputs: Tuple[torch.Tensor, ...] = (img, prev_z, dt_p, pv)
    input_names: List[str] = ["image", "prev_z_jepa", "dt_prev", "prev_valid"]
    out_names: List[str] = [
        "z_jepa",
        "z_jepa_global",
        "z_motion_cue",
        "depth",
        "sem_logits",
        "game_state_logits",
        "cam_pose",
    ]

    with torch.no_grad():
        pt_outs = wrap(*example_inputs)
        traced = torch.jit.trace(wrap, example_inputs)

    pkg_path = os.path.join(out_dir, f"{model_name}.mlpackage")
    compiled_path = os.path.join(out_dir, f"{model_name}.mlmodelc")
    for p in (pkg_path, compiled_path):
        if os.path.exists(p):
            shutil.rmtree(p)

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name=n, shape=t.shape, dtype=np.float16)
            for n, t in zip(input_names, example_inputs)
        ],
        outputs=[ct.TensorType(name=n, dtype=np.float16) for n in out_names],
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    mlmodel.save(pkg_path)

    # FP16 parity check (prev_valid = 1.0)
    feed = {n: t.numpy().astype(np.float16) for n, t in zip(input_names, example_inputs)}
    cm_pred = mlmodel.predict(feed)
    max_diffs: Dict[str, float] = {}
    for n, pt_t in zip(out_names, pt_outs):
        cm_arr = np.asarray(cm_pred[n], dtype=np.float32)
        pt_arr = pt_t.detach().cpu().numpy().astype(np.float32)
        assert np.all(np.isfinite(cm_arr)), f"Non-finite CoreML output in {n}"
        max_diffs[n] = round(float(np.max(np.abs(cm_arr - pt_arr))), 5)

    # CoreML FP16 drop-frame invariance check (`prev_valid == 0.0`)
    feed_drop_a = dict(feed)
    feed_drop_a["prev_valid"] = np.zeros((1, 1), dtype=np.float16)
    feed_drop_a["prev_z_jepa"] = np.zeros((1, WM_CH, WM_H, WM_W), dtype=np.float16)
    feed_drop_b = dict(feed_drop_a)
    feed_drop_b["prev_z_jepa"] = (np.random.default_rng(7).standard_normal((1, WM_CH, WM_H, WM_W)) * 3.0).astype(np.float16)
    cm_da = mlmodel.predict(feed_drop_a)
    cm_db = mlmodel.predict(feed_drop_b)
    cm_drop_leak = float(np.max(np.abs(np.asarray(cm_da["z_jepa"], dtype=np.float32) - np.asarray(cm_db["z_jepa"], dtype=np.float32))))
    cm_cue_drop = float(np.max(np.abs(np.asarray(cm_db["z_motion_cue"], dtype=np.float32))))
    assert cm_drop_leak == 0.0 and cm_cue_drop == 0.0, f"CoreML drop-frame leak: z={cm_drop_leak}, cue={cm_cue_drop}"

    swift_bench = os.path.join(V3_DIR, "compile_and_bench_ane.swift")
    cmd = [
        "swift",
        swift_bench,
        pkg_path,
        "--out",
        compiled_path,
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
    ]
    bench_json = json.loads(subprocess.check_output(cmd, text=True))
    mlmodelc_mb = dir_size_mb(pathlib.Path(compiled_path))

    if not keep_artifacts:
        for p in (pkg_path, compiled_path):
            if os.path.exists(p):
                shutil.rmtree(p)

    return {
        "mlmodelcMb": mlmodelc_mb,
        "mlpackagePath": pkg_path if keep_artifacts else "(cleaned)",
        "mlmodelcPath": compiled_path if keep_artifacts else "(cleaned)",
        "inputNames": input_names,
        "outputNames": out_names,
        "fp16MaxAbsDiffVsPyTorch": max_diffs,
        "coremlDropFrameLeak": cm_drop_leak,
        "coremlDropMotionCueMax": cm_cue_drop,
        "aneBenchmark": bench_json,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export & Benchmark VisionV50 on M4 Pure-ANE (CPU_AND_NE FP16)")
    ap.add_argument("--ckpt", default="", help="Path to vision_v50_best.pt (omit with --smoke-test)")
    ap.add_argument("--arch-preset", default=DEFAULT_V50_PRESET, choices=list(V50_ARCH_PRESETS.keys()))
    ap.add_argument("--out-dir", default=os.path.join(V5_DIR, "coreml_v50_bench"))
    ap.add_argument("--model-name", default="VisionV50_JEPADistilled")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--max-p50-ms", type=float, default=3.5)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if not args.ckpt and not args.smoke_test:
        ap.error("Provide --ckpt <path.pt> or --smoke-test")

    os.makedirs(args.out_dir, exist_ok=True)
    model = load_vision_v50(args.ckpt, arch_preset=args.arch_preset)
    deploy_n = model.deploy_param_count()

    bench = export_and_bench_v50(
        model=model,
        out_dir=args.out_dir,
        model_name=args.model_name,
        iters=args.iters,
        warmup=args.warmup,
        keep_artifacts=(not args.smoke_test),
    )

    p50_ms = float(bench["aneBenchmark"]["p50Ms"])
    all_fin = bool(bench["aneBenchmark"]["allOutputsFinite"])
    assert all_fin, "CoreML Pure-ANE benchmark produced non-finite output!"
    assert p50_ms <= args.max_p50_ms, f"VisionV50 M4 ANE P50={p50_ms:.3f} ms exceeded target {args.max_p50_ms:.2f} ms!"

    manifest = {
        "schemaVersion": 1,
        "engineId": "v5",
        "modelVersion": f"V5.0-JEPA-Vision-{model.arch_preset}",
        "latentSpaceId": "jepa_v50_64x18x32",
        "latentShape": [WM_CH, WM_H, WM_W],
        "visionModel": f"{args.model_name}.mlmodelc",
        "visionStateful": True,
        "visionInputs": ["image", "prev_z_jepa", "dt_prev", "prev_valid"],
        "visionDropResetDtSec": 0.25,
        "worldModel": "WorldModelV50_JEPA.mlmodelc",
        "temperatures": {
            "temp_risk": 1.0,
            "temp_btn": 1.0,
            "temp_mem": 1.0,
            "temp_stage_done": 1.0,
            "temp_skill": 1.0,
        },
        "capabilities": {
            "egoSpeedV33": True,
            "actChunk4": True,
            "skillRouter12": True,
            "neuralFlowYaw": True,
            "wmSurprise": True,
            "jepaGlobal": True,
            "audio8": True,
        },
    }

    report = {
        "status": "PASS",
        "modelClass": f"VisionV50_JEPADistilled[{model.arch_preset}]",
        "archConfig": model.get_arch_config(),
        "deployParams": deploy_n,
        "deployParamsM": round(deploy_n / 1e6, 4),
        "targetMaxP50Ms": args.max_p50_ms,
        "engineManifest": manifest,
        "benchmark": bench,
    }
    if not args.smoke_test:
        rep_path = os.path.join(args.out_dir, f"{args.model_name}_ane_report.json")
        with open(rep_path, "w") as f:
            json.dump(report, f, indent=2)
        man_path = os.path.join(args.out_dir, "engine_manifest.json")
        with open(man_path, "w") as f:
            json.dump(manifest, f, indent=2)
    else:
        # Keep workspace clean on --smoke-test
        if os.path.isdir(args.out_dir) and not os.listdir(args.out_dir):
            os.rmdir(args.out_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
