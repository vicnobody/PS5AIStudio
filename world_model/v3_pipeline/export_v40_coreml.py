#!/usr/bin/env python3
"""
export_v40_coreml.py — Export WorldModelV40 (.pt or uninitialized smoke test) -> CoreML FP16 .mlpackage
and compile -> .mlmodelc + benchmark on Apple M4 Pure-ANE (`CPU_AND_NE`, 0% Metal GPU) using
`compile_and_bench_ane.swift` (ZERO Xcode.app required!).

Usage:
  world_model/.venv_v40/bin/python world_model/v3_pipeline/export_v40_coreml.py --smoke-test
  world_model/.venv_v40/bin/python world_model/v3_pipeline/export_v40_coreml.py \
      --ckpt world_model/v40_trained/wm_v40_best.pt \
      --out-dir world_model/v40_trained/coreml_v40
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from models_v3 import (
    WM_CH, WM_H, WM_W, ACT_DIM, INTENT_DIM,
    OBJ_MEM_SLOTS, OBJ_MEM_DIM, NAV_HINT_DIM,
    compute_continuous_rope,
)
from models_v32 import DEPTH_CUE_DIM


class WorldModelV40DeployWrapper(nn.Module):
    """
    Traces WorldModelV40 (or V3.3 fallback during pre-flight smoke test) with strictly fixed
    ANE-friendly static tensor inputs & outputs:
      - Preserves all 12 V3.3 outputs (`act_cont`..`flow_1f`) for 100% Swift backward compatibility!
      - Appends V4.0 outputs (`act_chunk [1, 4, 6]`, `skill_logits [1, 12]`) when present on model.
    """
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m
        self.has_v40_heads = False

    def forward(
        self,
        z_seq, a_hist, dt_seq, rope_cos, rope_sin, valid_mask,
        intent_vec, nav_hint, dt_next, obj_mem_slots, obj_mem_mask, depth_cue,
    ):
        o = self.m(
            z_seq, a_hist, dt_seq, rope_cos, rope_sin, valid_mask,
            intent_vec, nav_hint, dt_next, obj_mem_slots, obj_mem_mask,
            depth_cue=depth_cue, a_exec=None,
        )
        base_outs = (
            o["act_cont"],
            o["act_conf"],
            o["btn_prob_cal"],
            o["risk_prob_cal"],
            o["stuck_logit"],
            o["traj5"],
            o["z_next_pred"],
            o["mem_target_bearing"],
            o["mem_hit_prob"],
            o["stage_done_prob"],
            o["ego_speed"],
            o["flow_1f"],
        )
        if "act_chunk" in o and "skill_logits" in o:
            return base_outs + (o["act_chunk"], o["skill_logits"])
        return base_outs


def load_model(ckpt_path: str):
    try:
        from models_v40 import WorldModelV40_CausalFlow_ActionChunk
        m = WorldModelV40_CausalFlow_ActionChunk()
        model_cls_name = "WorldModelV40_CausalFlow_ActionChunk"
    except ImportError:
        from models_v33 import WorldModelV33_FlowWarp_PhysRisk
        m = WorldModelV33_FlowWarp_PhysRisk()
        model_cls_name = "WorldModelV33_FlowWarp_PhysRisk (pre-flight fallback)"

    if ckpt_path:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict") or raw.get("state_dict") or raw
        m.load_state_dict(sd, strict=True)
    m.eval()
    return m, model_cls_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="Path to wm_v40_best.pt (omit with --smoke-test)")
    ap.add_argument("--out-dir", default=os.path.join(V3_DIR, "coreml_v40_bench"))
    ap.add_argument("--model-name", default="WorldModelV40_CausalFlow_ActionChunk")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--max-p50-ms", type=float, default=3.5)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if not args.ckpt and not args.smoke_test:
        ap.error("Provide --ckpt <path.pt> or --smoke-test")

    os.makedirs(args.out_dir, exist_ok=True)
    wm, cls_name = load_model(args.ckpt)
    wrap = WorldModelV40DeployWrapper(wm).eval()

    z_seq = torch.randn(1, 8, WM_CH, WM_H, WM_W)
    a_hist = torch.zeros(1, 8, ACT_DIM)
    dt_seq = torch.linspace(0.25, 0.0, 8).unsqueeze(0)
    rc, rs = compute_continuous_rope(dt_seq, 64)
    vm = torch.ones(1, 8)
    ivec = torch.randn(1, INTENT_DIM)
    nav4 = torch.zeros(1, NAV_HINT_DIM)
    dt_n = torch.full((1, 1), 0.033)
    mem_s = torch.randn(1, OBJ_MEM_SLOTS, OBJ_MEM_DIM)
    mem_m = torch.ones(1, OBJ_MEM_SLOTS)
    dc6 = torch.tensor([[0.25, 0.30, 0.25, 0.0, 0.05, 0.0]], dtype=torch.float32)

    example_inputs = (z_seq, a_hist, dt_seq, rc, rs, vm, ivec, nav4, dt_n, mem_s, mem_m, dc6)
    input_names = [
        "z_seq", "a_hist", "dt_seq", "rope_cos", "rope_sin", "valid_mask",
        "intent_vec", "nav_hint", "dt_next", "obj_mem_slots", "obj_mem_mask", "depth_cue",
    ]
    with torch.no_grad():
        pt_outs = wrap(*example_inputs)
        traced = torch.jit.trace(wrap, example_inputs)

    out_names = [
        "act_cont", "act_conf", "btn_prob_cal", "risk_prob_cal",
        "stuck_logit", "traj5", "z_next_pred",
        "mem_target_bearing", "mem_hit_prob", "stage_done_prob",
        "ego_speed", "flow_1f",
    ]
    if len(pt_outs) == 14:
        out_names += ["act_chunk", "skill_logits"]

    pkg_path = os.path.join(args.out_dir, f"{args.model_name}.mlpackage")
    compiled_path = os.path.join(args.out_dir, f"{args.model_name}.mlmodelc")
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
    max_diffs = {}
    for n, pt_t in zip(out_names, pt_outs):
        cm_arr = np.asarray(cm_pred[n], dtype=np.float32)
        pt_arr = pt_t.detach().cpu().numpy().astype(np.float32)
        assert np.all(np.isfinite(cm_arr)), f"Non-finite CoreML output in {n}"
        max_diffs[n] = round(float(np.max(np.abs(cm_arr - pt_arr))), 5)

    # Compile .mlpackage -> .mlmodelc & benchmark on Pure-ANE via zero-Xcode Swift CoreML.framework
    swift_bench = os.path.join(V3_DIR, "compile_and_bench_ane.swift")
    cmd = ["swift", swift_bench, pkg_path, "--out", compiled_path, "--iters", str(args.iters)]
    bench_json = json.loads(subprocess.check_output(cmd, text=True))

    report = {
        "modelClass": cls_name,
        "paramsCount": int(sum(p.numel() for p in wm.parameters())),
        "mlpackagePath": pkg_path,
        "mlmodelcPath": compiled_path,
        "outputNames": out_names,
        "fp16MaxAbsDiffVsPyTorch": max_diffs,
        "aneBenchmark": bench_json,
    }
    rep_path = os.path.join(args.out_dir, f"{args.model_name}_ane_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    assert bench_json["allOutputsFinite"], "ANE benchmark detected NaN/Inf!"
    assert bench_json["p50Ms"] <= args.max_p50_ms, f"ANE P50 {bench_json['p50Ms']}ms > {args.max_p50_ms}ms!"


if __name__ == "__main__":
    main()
