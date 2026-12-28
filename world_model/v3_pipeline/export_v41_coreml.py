#!/usr/bin/env python3
"""
export_v41_coreml.py — Export WorldModelV41_NavCond_SinglePedal (.pt or --smoke-test) -> CoreML FP16 `.mlpackage`
(works on BOTH GCP Linux AND macOS!) + on macOS M4 compile -> `.mlmodelc` & benchmark Pure-ANE (`CPU_AND_NE`,
0% Metal GPU) for BOTH `B=1` and `B=3` using `compile_and_bench_ane.swift`, emitting `engine_manifest.json`
locked to the `#1705` V4.1 CoreML I/O Tensor Contract!

V4.1 CoreML Contract (`#1705`):
  - 14 FP16 inputs: V4.0's 13 inputs (`z_seq`..`audio_feat8`) + 14th input `nav_cond [B, 8]`.
  - 15 FP16 outputs: identical names to V4.0, with `act_cont [B, 5]` (`[lx,ly,rx,ry,pedal]`)
    and `act_chunk [B, 4, 5]` (mathematically `0.0000%` simultaneous `r2+l2`!).
  - Bundle dir: `world_model/v41_trained/coreml_v41/` (`V41WorldModel.mlmodelc`, `V41WorldModel_B3.mlmodelc`,
    `engine_manifest.json` with `"capabilities": {..., "navCond8": true, "singleAxisPedal": true}`).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    ACT_DIM,
    INTENT_DIM,
    NAV_HINT_DIM,
    OBJ_MEM_DIM,
    OBJ_MEM_SLOTS,
    WM_CH,
    WM_H,
    WM_W,
    compute_continuous_rope,
)
from models_v32 import DEPTH_CUE_DIM
from models_v40 import AUDIO_FEAT_DIM, DEFAULT_ARCH_PRESET, V40_ARCH_PRESETS
from models_v41 import (
    NAV_COND_DIM,
    WorldModelV41DeployWrapper,
    WorldModelV41_NavCond_SinglePedal,
    act5_to_act6_torch,
)


def dir_size_mb(p: pathlib.Path) -> float:
    if not p.exists():
        return 0.0
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def load_v41_model(
    ckpt_path: str,
    arch_preset: str = DEFAULT_ARCH_PRESET,
) -> Tuple[WorldModelV41_NavCond_SinglePedal, str]:
    arch_cfg: Dict[str, Any] = {}
    sd = None
    if ckpt_path:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            arch_cfg = raw.get("arch_config") or {}
            if not arch_cfg and raw.get("arch_preset"):
                arch_cfg = {"arch_preset": raw["arch_preset"]}
            sd = raw.get("model") or raw.get("model_state_dict") or raw.get("state_dict") or raw
        else:
            sd = raw

    if arch_cfg:
        m = WorldModelV41_NavCond_SinglePedal.from_arch_config(arch_cfg)
    else:
        m = WorldModelV41_NavCond_SinglePedal(arch_preset=arch_preset)

    if sd is not None:
        m.load_state_dict(sd, strict=True)
    m.eval()
    return m, f"WorldModelV41_NavCond_SinglePedal[{m.arch_preset}]"


def export_and_bench_batch(
    wm: WorldModelV41_NavCond_SinglePedal,
    out_dir: str,
    model_name: str,
    batch_sz: int,
    iters: int,
    warmup: int,
    keep_artifacts: bool,
    skip_ane_bench: bool,
) -> Dict[str, Any]:
    import coremltools as ct

    wrap = WorldModelV41DeployWrapper(wm).eval()
    torch.manual_seed(20261228 + batch_sz)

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
    aud8 = torch.zeros(batch_sz, AUDIO_FEAT_DIM)
    nav8 = torch.tensor([[1.0, 0.9, -0.5, -0.6, -0.3, 0.6, -0.5, 0.2]], dtype=torch.float32).expand(batch_sz, -1).contiguous()

    example_inputs: Tuple[torch.Tensor, ...] = (
        z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, mem_s, mem_m, dc6, aud8, nav8
    )
    input_names: List[str] = [
        "z_seq", "a_hist", "dt_seq", "rope_cos", "rope_sin", "valid_mask",
        "intent_vec", "nav_hint", "dt_next", "obj_mem_slots", "obj_mem_mask",
        "depth_cue", "audio_feat8", "nav_cond",
    ]
    out_names: List[str] = [
        "act_cont", "act_conf", "btn_prob_cal", "risk_prob_cal",
        "stuck_logit", "traj5", "z_next_pred",
        "mem_target_bearing", "mem_hit_prob", "stage_done_prob",
        "ego_speed", "flow_1f", "act_chunk", "skill_logits", "flow_yaw_rate",
    ]

    with torch.no_grad():
        pt_outs = wrap(*example_inputs)
        traced = torch.jit.trace(wrap, example_inputs)

    assert tuple(pt_outs[0].shape) == (batch_sz, 5), f"Expected act_cont [B,5], got {pt_outs[0].shape}"
    assert tuple(pt_outs[12].shape) == (batch_sz, 4, 5), f"Expected act_chunk [B,4,5], got {pt_outs[12].shape}"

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
    mlpkg_mb = dir_size_mb(pathlib.Path(pkg_path))

    max_diffs: Dict[str, float] = {}
    bench_json: Dict[str, Any] = {}
    mlmodelc_mb = 0.0
    is_macos = platform.system() == "Darwin"

    if is_macos:
        feed = {n: t.detach().float().cpu().numpy().astype(np.float16) for n, t in zip(input_names, example_inputs)}
        cm_pred = mlmodel.predict(feed)
        for n, pt_t in zip(out_names, pt_outs):
            cm_arr = np.asarray(cm_pred[n], dtype=np.float32)
            pt_arr = pt_t.detach().float().cpu().numpy().astype(np.float32)
            assert np.all(np.isfinite(cm_arr)), f"Non-finite CoreML output in {n} (B={batch_sz})"
            max_diffs[n] = round(float(np.max(np.abs(cm_arr - pt_arr))), 5)
        assert cm_pred["act_cont"].shape == (batch_sz, 5)
        assert cm_pred["act_chunk"].shape == (batch_sz, 4, 5)

        if not skip_ane_bench:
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
        "mlpackageMb": mlpkg_mb,
        "mlmodelcMb": mlmodelc_mb,
        "mlpackagePath": pkg_path if keep_artifacts else "(cleaned)",
        "mlmodelcPath": compiled_path if (keep_artifacts and os.path.exists(compiled_path)) else "(skipped_or_cleaned)",
        "inputNames": input_names,
        "outputNames": out_names,
        "fp16MaxAbsDiffVsPyTorch": max_diffs,
        "aneBenchmark": bench_json,
    }


def export_v41_bundle(
    ckpt_path: str,
    out_dir: str,
    arch_preset: str = DEFAULT_ARCH_PRESET,
    model_name: str = "V41WorldModel",
    batch_sizes: Tuple[int, ...] = (1, 3),
    iters: int = 150,
    warmup: int = 30,
    max_p50_ms_b1: float = 2.5,
    max_p50_ms_b3: float = 3.8,
    smoke_test: bool = False,
    skip_ane_bench: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    wm, cls_name = load_v41_model(ckpt_path, arch_preset=arch_preset)

    # Pre-export FP16 mathematical invariant checks
    wm_fp16 = copy.deepcopy(wm).eval().half()
    with torch.no_grad():
        df_z0_fp16 = wm_fp16.delta_flow_action(
            torch.randn(1, WM_CH, WM_H, WM_W).half(),
            torch.zeros(1, ACT_DIM).half(),
            torch.tensor([[0.5, 0.0]]).half(),
            torch.tensor([[0.20]]).half(),
        )
        zero_at_zero_fp16 = float(df_z0_fp16.float().abs().max().item())
        nav_dirty_off_fp16 = torch.tensor([[0.0, 1.0, -0.9, 0.8, -0.7, 0.9, -0.8, 0.5]], dtype=torch.float16)
        nav_zero_fp16 = max(
            max(
                float(getattr(wm_fp16, k)(torch.zeros(1, NAV_COND_DIM).half()).float().abs().max().item()),
                float(getattr(wm_fp16, k)(nav_dirty_off_fp16).float().abs().max().item()),
            )
            for k in ("nav_ctrl_enc", "nav_act_enc", "nav_step_enc", "nav_skill_enc")
        )
        rand_pedal = torch.linspace(-1.0, 1.0, 101).reshape(101, 1)
        rand_act5 = torch.cat([torch.zeros(101, 4), rand_pedal], dim=-1)
        rand_act6 = act5_to_act6_torch(rand_act5)
        r2l2_max = float((rand_act6[:, 4] * rand_act6[:, 5]).abs().max().item())

    assert zero_at_zero_fp16 == 0.0, f"FP16 delta_flow_action(a=0) != 0.0: {zero_at_zero_fp16}"
    assert nav_zero_fp16 == 0.0, f"FP16 nav_cond(0) != 0.0: {nav_zero_fp16}"
    assert r2l2_max == 0.0, f"Single-axis pedal r2*l2 != 0.0: {r2l2_max}"

    benchmarks: Dict[str, Any] = {}
    for b_sz in batch_sizes:
        benchmarks[f"B{b_sz}"] = export_and_bench_batch(
            wm=wm,
            out_dir=out_dir,
            model_name=model_name,
            batch_sz=b_sz,
            iters=iters,
            warmup=warmup,
            keep_artifacts=not smoke_test,
            skip_ane_bench=skip_ane_bench,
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
        "modelVersion": "V4.1-NavCond-SinglePedal",
        "latentSpaceId": "vis_v31_64x18x32",
        "latentShape": [WM_CH, WM_H, WM_W],
        "visionModel": "VisionV31_ConvNeXtFemto.mlmodelc",
        "visionStateful": False,
        "worldModel": f"{model_name}.mlmodelc",
        "worldModelB3": f"{model_name}_B3.mlmodelc" if (3 in batch_sizes) else "",
        "temperatures": temps,
        "calibration": temps,
        "capabilities": {
            "egoSpeedV33": True,
            "actChunk4": True,
            "skillRouter12": True,
            "neuralFlowYaw": True,
            "wmSurprise": True,
            "jepaGlobal": False,
            "audio8": True,
            "navCond8": True,
            "singleAxisPedal": True,
        },
    }

    report = {
        "modelClass": cls_name,
        "archConfig": wm.get_arch_config(),
        "paramsCount": int(sum(p.numel() for p in wm.parameters())),
        "paramsMillions": round(sum(p.numel() for p in wm.parameters()) / 1e6, 4),
        "deltaFlowZeroAtZeroFp16": zero_at_zero_fp16,
        "navCondZeroAtZeroFp16": nav_zero_fp16,
        "singleAxisPedalR2L2Max": r2l2_max,
        "engineManifest": engine_manifest,
        "benchmarks": benchmarks,
    }
    rep_path = os.path.join(out_dir, f"{model_name}_ane_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    if not smoke_test:
        for man_name in ("engine_manifest.json", "v41_manifest.json"):
            with open(os.path.join(out_dir, man_name), "w") as mf:
                json.dump(engine_manifest, mf, indent=2)
    print(json.dumps(report, indent=2))

    if platform.system() == "Darwin" and not skip_ane_bench:
        for b_key, b_res in benchmarks.items():
            bj = b_res["aneBenchmark"]
            assert bj and bj["allOutputsFinite"], f"ANE benchmark {b_key} detected NaN/Inf!"
            if b_res["batch"] == 1:
                assert bj["p50Ms"] <= max_p50_ms_b1, f"B=1 ANE P50 {bj['p50Ms']}ms > {max_p50_ms_b1}ms!"
            elif b_res["batch"] == 3:
                assert bj["p50Ms"] <= max_p50_ms_b3, f"B=3 ANE P50 {bj['p50Ms']}ms > {max_p50_ms_b3}ms!"
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="Path to wm_v41_best.pt (omit with --smoke-test)")
    ap.add_argument("--arch-preset", default=DEFAULT_ARCH_PRESET, choices=list(V40_ARCH_PRESETS.keys()))
    ap.add_argument("--out-dir", default=os.path.join(V3_DIR, "coreml_v41_bench"))
    ap.add_argument("--model-name", default="V41WorldModel")
    ap.add_argument("--batch-sizes", default="1,3")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--max-p50-ms-b1", type=float, default=2.5)
    ap.add_argument("--max-p50-ms-b3", type=float, default=3.8)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--skip-ane-bench", action="store_true")
    args = ap.parse_args()

    if not args.ckpt and not args.smoke_test:
        ap.error("Provide --ckpt <path.pt> or --smoke-test")

    batch_sizes = tuple(int(x.strip()) for x in args.batch_sizes.split(",") if x.strip())
    export_v41_bundle(
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        arch_preset=args.arch_preset,
        model_name=args.model_name,
        batch_sizes=batch_sizes,
        iters=args.iters,
        warmup=args.warmup,
        max_p50_ms_b1=args.max_p50_ms_b1,
        max_p50_ms_b3=args.max_p50_ms_b3,
        smoke_test=args.smoke_test,
        skip_ane_bench=args.skip_ane_bench,
    )


if __name__ == "__main__":
    main()
