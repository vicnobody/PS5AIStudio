#!/usr/bin/env python3
"""Minimal PDMetaHarness (`distill_loop.py`) for System 0 Program Distillation.

Implements the fresh-context restart loop from Program Distillation (arXiv:2611.19461):
1. Evaluate current `policies/s0_distilled/best.py` with `replay_eval`.
2. In each iteration, start a FRESH LLM context (Gemini API) with ONLY:
   - current `best.py` source code
   - latest error breakdown (SteerMAE, SharpTurnMAE, ThrottleMAE, BrakeMAE, Jerk, P99ms)
   - explicit constraint: keep class `S0DistilledPolicy(PolicyBackend)` pure Python/math, <2ms P99.
3. Save candidate to `policies/s0_distilled/candidates/cand_XXX.py`.
4. Gate candidate with `replay_eval` (must beat current best composite_score AND pass <2ms latency gate).
5. Promote winner to `policies/s0_distilled/best.py` and optionally notify live server `/v1/backend/reload_distilled`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import urllib.request
from pathlib import Path

from policy_studio.eval.replay_eval import (
    EvalMetrics,
    build_synthetic_benchmark,
    evaluate_backend,
    load_recorded_episodes,
)
from policy_studio.policies.registry import load_policy_from_file

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BEST_PATH = REPO_ROOT / "policy_studio" / "policies" / "s0_distilled" / "best.py"
CANDIDATES_DIR = REPO_ROOT / "policy_studio" / "policies" / "s0_distilled" / "candidates"


def _load_gemini_key() -> str | None:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _call_gemini_fresh_context(
    api_key: str,
    model: str,
    best_code: str,
    metrics: EvalMetrics,
    iteration: int,
) -> str:
    prompt = f"""You are a System 2 Program Distillation engineer optimizing a pure-Python System 0 driving controller for GTA 6 on PS5 (30 FPS).

Current best `S0DistilledPolicy` metrics on offline replay evaluation:
- composite_score (LOWER is better): {metrics.composite_score:.5f}
- mae_steer: {metrics.mae_steer:.5f}
- sharp_turn_mae: {metrics.sharp_turn_mae:.5f}
- mae_throttle: {metrics.mae_throttle:.5f}
- mae_brake: {metrics.mae_brake:.5f}
- jerk (smoothness): {metrics.jerk:.5f}
- p99_ms (MUST stay <= 2.0ms): {metrics.p99_ms:.4f}

Iteration #{iteration}: Make ONE focused structural or mathematical improvement (e.g., better lookahead curvature anticipation, deadzone shaping, brake-entry threshold, derivative damping, or obstacle braking curve) to reduce `composite_score` while keeping `p99_ms <= 2.0`.

Rules:
1. Keep exact class name `S0DistilledPolicy`, attribute `name: str = "s0_distilled"`, methods `reset(self)` and `infer(self, obs: ObsPacket) -> list[ActionStep]`.
2. Only import Python standard library (`math`, etc.) and `policy_studio.policies.base` (`ActionStep`, `ObsPacket`).
3. Output ONLY a single valid Python code block (```python ... ```), no extra prose.

Current `best.py`:
```python
{best_code}
```
"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.75},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _notify_server_reload(server_url: str) -> None:
    try:
        req = urllib.request.Request(f"{server_url.rstrip('/')}/v1/backend/reload_distilled", method="POST")
        with urllib.request.urlopen(req, timeout=2):
            pass
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="System 0 Program Distillation Loop (Fresh-Context Restart)")
    parser.add_argument("--datasets-dir", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--latency-budget-ms", type=float, default=2.0)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8788")
    args = parser.parse_args()

    api_key = _load_gemini_key()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found in environment or .env")

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    episodes = [] if args.synthetic else load_recorded_episodes(args.datasets_dir)
    if not episodes:
        print("[distill_loop] No recorded episodes found; using synthetic GTA 6 benchmark.")
        episodes = build_synthetic_benchmark()

    best_policy = load_policy_from_file(BEST_PATH, "S0DistilledPolicy")
    best_metrics = evaluate_backend(best_policy, episodes, latency_budget_ms=args.latency_budget_ms)
    print(f"[distill_loop] Initial best.py -> score={best_metrics.composite_score:.5f} (steer={best_metrics.mae_steer:.4f}, sharp={best_metrics.sharp_turn_mae:.4f}, p99={best_metrics.p99_ms:.3f}ms)")

    for it in range(1, args.iterations + 1):
        best_code = BEST_PATH.read_text(encoding="utf-8")
        cand_path = CANDIDATES_DIR / f"cand_{it:03d}.py"
        try:
            cand_code = _call_gemini_fresh_context(api_key, args.model, best_code, best_metrics, it)
            cand_path.write_text(cand_code + "\n", encoding="utf-8")
            cand_policy = load_policy_from_file(cand_path, "S0DistilledPolicy")
            cand_metrics = evaluate_backend(cand_policy, episodes, latency_budget_ms=args.latency_budget_ms)
        except Exception as exc:
            print(f"[distill_loop] iter {it:02d}: FAILED ({exc})")
            continue

        improved = cand_metrics.passed_latency_gate and (cand_metrics.composite_score < best_metrics.composite_score)
        tag = "PROMOTED" if improved else "rejected"
        print(
            f"[distill_loop] iter {it:02d}: {tag:<8} score={cand_metrics.composite_score:.5f} "
            f"(best={best_metrics.composite_score:.5f}, sharp={cand_metrics.sharp_turn_mae:.4f}, p99={cand_metrics.p99_ms:.3f}ms)"
        )
        if improved:
            shutil.copy2(cand_path, BEST_PATH)
            best_metrics = cand_metrics
            _notify_server_reload(args.server_url)

    print(f"[distill_loop] Done! Final best score={best_metrics.composite_score:.5f} at {BEST_PATH}")


if __name__ == "__main__":
    main()
