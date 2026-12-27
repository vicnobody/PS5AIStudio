#!/usr/bin/env python3
"""
export_v40_coreml.py — Export Scaled WorldModelV40 (.pt or smoke test) -> CoreML FP16 .mlpackage
and compile -> .mlmodelc + benchmark on Apple M4 Pure-ANE (`CPU_AND_NE`, 0% Metal GPU) for BOTH
`B=1` (single-step inference) AND `B=3` (3-branch MPC rollout) using `compile_and_bench_ane.swift`
(ZERO Xcode.app required!).

Usage:
  world_model/.venv_v40/bin/python world_model/v3_pipeline/export_v40_coreml.py --smoke-test
  world_model/.venv_v40/bin/python world_model/v3_pipeline/export_v40_coreml.py \
      --ckpt world_model/v40_trained/wm_v40_best.pt \
      --out-dir world_model/v40_trained/coreml_v40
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

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    WM_CH,
    WM_H,
    WM_W,
    ACT_DIM,
    INTENT_DIM,
    OBJ_MEM_SLOTS,
    OBJ_MEM_DIM,
    NAV_HINT_DIM,
    compute_continuous_rope,
)
from models_v32 import DEPTH_CUE_DIM
from models_v40 import (
    AUDIO_FEAT_DIM,
    DEFAULT_ARCH_PRESET,
    V40_ARCH_PRESETS,
    WorldModelV40_CausalFlow_ActionChunk,
    WorldModelV40DeployWrapper,
)


def dir_size_mb(p: pathlib.Path) -> float:
    if not p.exists():
        return 0.0
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def load_model(ckpt_path: str, arch_preset: str = DEFAULT_ARCH_PRESET) -> Tuple[WorldModelV40_CausalFlow_ActionChunk, str]:
    arch_cfg: Dict[str, Any] = {}
    sd = None
    if ckpt_path:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            arch_cfg = raw.get("arch_config") or {}
            if not arch_cfg and raw.get("arch_preset"):
                arch_cfg = {"arch_preset": raw["arch_preset"]}
            sd = raw.get("model_state_dict") or raw.get("state_dict") or raw.get("model") or raw
        else:
            sd = raw

    if arch_cfg:
        m = WorldModelV40_CausalFlow_ActionChunk.from_arch_config(arch_cfg)
    else:
        m = WorldModelV40_CausalFlow_ActionChunk(arch_preset=arch_preset)

    if sd is not None:
        m.load_state_dict(sd, strict=True)
    m.eval()
    return m, f"WorldModelV40_CausalFlow_ActionChunk[{m.arch_preset}]"


def export_and_bench_batch(
    wm: WorldModelV40_CausalFlow_ActionChunk,
    out_dir: str,
    model_name: str,
    batch_sz: int,
    iters: int,
    warmup: int,
    include_audio: bool,
    keep_artifacts: bool,
) -> Dict[str, Any]:
    wrap = WorldModelV40DeployWrapper(wm, include_audio=include_audio).eval()
    torch.manual_seed(20261227 + batch_sz)

    z_seq = torch.randn(batch_sz, 8, WM_CH, WM_H, WM_W)
    a_hist = torch.zeros(batch_sz, 8, ACT_DIM)
    dt_seq = torch.linspace(0.25, 0.0, 8).unsqueeze(0).expand(batch_sz, -1).contiguous()
    rc, rs = compute_continuous_rope(dt_seq, wm.head_dim)
    vm = torch.ones(batch_sz, 8)
    ivec = torch.randn(batch_sz, INTENT_DIM)
    nav4 = torch.zeros(batch_sz, NAV_HINT_DIM)
    dt_n = torch.full((batch_sz, 1), 0.033)
    mem_s = torch.randn(batch_sz, OBJ_MEM_SLOTS, OBJ_MEM_DIM)
    mem_m = torch.ones(batch_sz, OBJ_MEM_SLOTS)
    dc6 = torch.tensor([[0.25, 0.30, 0.25, 0.0, 0.05, 0.0]], dtype=torch.float32).expand(batch_sz, -1).contiguous()

    example_inputs: Tuple[torch.Tensor, ...] = (
        z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, mem_s, mem_m, dc6
    )
    input_names: List[str] = [
        "z_seq", "a_hist", "dt_seq", "rope_cos", "rope_sin", "valid_mask",
        "intent_vec", "nav_hint", "dt_next", "obj_mem_slots", "obj_mem_mask", "depth_cue",
    ]
    if include_audio:
        aud8 = torch.zeros(batch_sz, AUDIO_FEAT_DIM)
        example_inputs = example_inputs + (aud8,)
        input_names.append("audio_feat8")

    out_names = [
        "act_cont", "act_conf", "btn_prob_cal", "risk_prob_cal",
        "stuck_logit", "traj5", "z_next_pred",
        "mem_target_bearing", "mem_hit_prob", "stage_done_prob",
        "ego_speed", "flow_1f", "act_chunk", "skill_logits", "flow_yaw_rate",
    ]

    with torch.no_grad():
        pt_outs = wrap(*example_inputs)
        traced = torch.jit.trace(wrap, example_inputs)

    suffix = "" if batch_sz == 1 else f"_B{batch_sz}"
    pkg_path = os.path.join(out_dir, f"{model_name}{suffix}.mlpackage")
    compiled_path = os.path.join(out_dir, f"{model_name}{suffix}.mlmodelc")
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

    # Numerical FP16 parity check
    feed = {n: t.numpy().astype(np.float16) for n, t in zip(input_names, example_inputs)}
    cm_pred = mlmodel.predict(feed)
    max_diffs: Dict[str, float] = {}
    for n, pt_t in zip(out_names, pt_outs):
        cm_arr = np.asarray(cm_pred[n], dtype=np.float32)
        pt_arr = pt_t.detach().cpu().numpy().astype(np.float32)
        assert np.all(np.isfinite(cm_arr)), f"Non-finite CoreML output in {n} (B={batch_sz})"
        max_diffs[n] = round(float(np.max(np.abs(cm_arr - pt_arr))), 5)

    swift_bench = os.path.join(V3_DIR, "compile_and_bench_ane.swift")
    cmd = [
        "swift", swift_bench, pkg_path,
        "--out", compiled_path,
        "--iters", str(iters),
        "--warmup", str(warmup),
    ]
    bench_json = json.loads(subprocess.check_output(cmd, text=True))
    mlmodelc_mb = dir_size_mb(pathlib.Path(compiled_path))

    if not keep_artifacts:
        for p in (pkg_path, compiled_path):
            if os.path.exists(p):
                shutil.rmtree(p)

    return {
        "batch": batch_sz,
        "mlmodelcMb": mlmodelc_mb,
        "mlpackagePath": pkg_path if keep_artifacts else "(cleaned)",
        "mlmodelcPath": compiled_path if keep_artifacts else "(cleaned)",
        "inputNames": input_names,
        "outputNames": out_names,
        "fp16MaxAbsDiffVsPyTorch": max_diffs,
        "aneBenchmark": bench_json,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="Path to wm_v40_best.pt (omit with --smoke-test)")
    ap.add_argument("--arch-preset", default=DEFAULT_ARCH_PRESET, choices=list(V40_ARCH_PRESETS.keys()))
    ap.add_argument("--out-dir", default=os.path.join(V3_DIR, "coreml_v40_bench"))
    ap.add_argument("--model-name", default="WorldModelV40_CausalFlow_ActionChunk")
    ap.add_argument("--batch-sizes", default="1,3", help="Comma-separated static batch sizes to benchmark (default: 1,3)")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--max-p50-ms-b1", type=float, default=2.5)
    ap.add_argument("--max-p50-ms-b3", type=float, default=3.8)
    ap.add_argument("--with-audio", dest="with_audio", action="store_true", default=True, help="Include 13th FP16 input `audio_feat8 [B, 8]` (DEFAULT: True!)")
    ap.add_argument("--no-audio", dest="with_audio", action="store_false", help="Omit `audio_feat8` for legacy 12-input export")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if not args.ckpt and not args.smoke_test:
        ap.error("Provide --ckpt <path.pt> or --smoke-test")

    os.makedirs(args.out_dir, exist_ok=True)
    wm, cls_name = load_model(args.ckpt, arch_preset=args.arch_preset)

    # Verify FP16 exact zero-at-zero invariant before CoreML export
    wm_fp16 = copy.deepcopy(wm).eval().half()
    with torch.no_grad():
        df_z0_fp16 = wm_fp16.delta_flow_action(
            torch.randn(1, WM_CH, WM_H, WM_W).half(),
            torch.zeros(1, ACT_DIM).half(),
            torch.tensor([[0.5, 0.0]]).half(),
            torch.tensor([[0.20]]).half(),
        )
        zero_at_zero_fp16 = float(df_z0_fp16.float().abs().max().item())
    assert zero_at_zero_fp16 == 0.0, f"FP16 delta_flow_action(a=0) != 0.0: {zero_at_zero_fp16}"

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    benchmarks: Dict[str, Any] = {}
    for b_sz in batch_sizes:
        keep_art = not args.smoke_test
        benchmarks[f"B{b_sz}"] = export_and_bench_batch(
            wm=wm,
            out_dir=args.out_dir,
            model_name=args.model_name,
            batch_sz=b_sz,
            iters=args.iters,
            warmup=args.warmup,
            include_audio=args.with_audio,
            keep_artifacts=keep_art,
        )

    temps = {
        "temp_risk": round(float(wm.temp_risk.detach().cpu().item()), 4),
        "temp_btn": round(float(wm.temp_btn.detach().cpu().item()), 4),
        "temp_mem": round(float(wm.temp_mem.detach().cpu().item()), 4),
        "temp_stage_done": round(float(wm.temp_stage_done.detach().cpu().item()), 4),
        "temp_skill": round(float(wm.temp_skill.detach().cpu().item()), 4),
    }
    engine_manifest = {
        "schemaVersion": 1,
        "engineId": "v4",
        "modelVersion": "V4.0-CausalFlow-ActionChunk",
        "latentSpaceId": "vis_v31_64x18x32",
        "latentShape": [WM_CH, WM_H, WM_W],
        "visionModel": "VisionV31_ConvNeXtFemto.mlmodelc",
        "visionStateful": False,
        "worldModel": f"{args.model_name}.mlmodelc",
        "worldModelB3": f"{args.model_name}_B3.mlmodelc" if (3 in batch_sizes) else "",
        "temperatures": temps,
        "calibration": temps,
        "capabilities": {
            "egoSpeedV33": True,
            "actChunk4": True,
            "skillRouter12": True,
            "neuralFlowYaw": True,
            "wmSurprise": True,
            "jepaGlobal": False,
            "audio8": bool(args.with_audio),
        },
    }

    report = {
        "modelClass": cls_name,
        "archConfig": wm.get_arch_config(),
        "paramsCount": int(sum(p.numel() for p in wm.parameters())),
        "paramsMillions": round(sum(p.numel() for p in wm.parameters()) / 1e6, 4),
        "deltaFlowZeroAtZeroFp16": zero_at_zero_fp16,
        "includeAudioInput": bool(args.with_audio),
        "engineManifest": engine_manifest,
        "benchmarks": benchmarks,
    }
    rep_path = os.path.join(args.out_dir, f"{args.model_name}_ane_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    if not args.smoke_test:
        for man_name in ("engine_manifest.json", "v40_manifest.json"):
            with open(os.path.join(args.out_dir, man_name), "w") as mf:
                json.dump(engine_manifest, mf, indent=2)
    print(json.dumps(report, indent=2))

    for b_key, b_res in benchmarks.items():
        bj = b_res["aneBenchmark"]
        assert bj["allOutputsFinite"], f"ANE benchmark {b_key} detected NaN/Inf!"
        if b_res["batch"] == 1:
            assert bj["p50Ms"] <= args.max_p50_ms_b1, f"B=1 ANE P50 {bj['p50Ms']}ms > {args.max_p50_ms_b1}ms!"
        elif b_res["batch"] == 3:
            assert bj["p50Ms"] <= args.max_p50_ms_b3, f"B=3 ANE P50 {bj['p50Ms']}ms > {args.max_p50_ms_b3}ms!"


if __name__ == "__main__":
    main()
