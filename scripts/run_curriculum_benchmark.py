#!/usr/bin/env python3
"""
Live PS5 Curriculum Runner & Proof Auditor for PS5 AI Studio.
Runs a specified level (L0..L9) via http://127.0.0.1:8766 API, waits for pass/timeout,
records proof video & telemetry, and syncs verified results into logs/ai_tuning_roadmap.json.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8766"
PROJECT_ROOT = Path("/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio")
ROADMAP_PATH = PROJECT_ROOT / "logs/ai_tuning_roadmap.json"
FAILURE_BUNDLES_DIR = PROJECT_ROOT / "logs/failure_bundles"
FAILURE_BUNDLE_RE = re.compile(r"(?:logs/failure_bundles/)?(fail_\d{8}_\d{6}_[A-Za-z0-9_]+\.(?:json|jpg))")
MAX_ALLOWED_RETRIES = 1


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def update_roadmap(level: str, passed: bool, elapsed: float, summary: str, proof: str):
    if not ROADMAP_PATH.exists():
        return
    try:
        rm = json.loads(ROADMAP_PATH.read_text(encoding="utf-8"))
        for task in rm.get("tasks", []):
            if task.get("level") == level:
                if passed:
                    prev = task.get("bestTimeSec")
                    if prev is None or elapsed < float(prev):
                        task["bestTimeSec"] = round(elapsed, 1)
                    target = float(task.get("targetTimeSec", 999))
                    task["status"] = "passed" if elapsed <= target else "in_progress"
                else:
                    if task.get("status") != "passed":
                        task["status"] = "failed"
                task["lastResult"] = summary
                if proof:
                    task["lastProofVideo"] = proof
        ROADMAP_PATH.write_text(json.dumps(rm, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"[warn] roadmap sync error: {e}", file=sys.stderr)


def extract_failure_bundles(summary: str, tn: dict, latest_hist: dict) -> list[str]:
    found: list[str] = []
    sources = [
        summary or "",
        str(latest_hist.get("resultSummary") or ""),
        str(tn.get("lastFailureBundlePath") or ""),
        str(tn.get("currentObservation") or ""),
    ]
    for src in sources:
        for m in FAILURE_BUNDLE_RE.finditer(src):
            fname = m.group(1)
            full_path = str(FAILURE_BUNDLES_DIR / fname)
            if full_path not in found:
                found.append(full_path)
            # Also include sibling .jpg / .json if it exists on disk
            stem = Path(fname).stem
            for ext in (".json", ".jpg"):
                sib = FAILURE_BUNDLES_DIR / f"{stem}{ext}"
                if sib.exists() and str(sib) not in found:
                    found.append(str(sib))
    return found


def run_level(level: str, custom_timeout: int | None = None):
    # Ensure AI stopped before switching
    post_json("/api/action", {"action": "stop_ai"})
    time.sleep(0.6)

    # Check connection & live mode
    st = get_json("/api/status")
    if not st.get("connected"):
        print("PS5 not connected, triggering connect...")
        post_json("/api/action", {"action": "connect"})
        for _ in range(15):
            time.sleep(1.0)
            st = get_json("/api/status")
            if st.get("connected"):
                break
    if not st.get("connected"):
        print("ERROR: PS5 could not connect.")
        sys.exit(2)

    if not st.get("liveControl"):
        post_json("/api/action", {"action": "toggle_live"})
        time.sleep(0.3)

    # Select level
    post_json("/api/action", {"action": "select_curriculum", "level": level})
    if custom_timeout is not None:
        post_json("/api/action", {"action": "set_timeout", "seconds": float(custom_timeout)})
    time.sleep(0.4)

    # Start AI (auto starts stopwatch + proof recording)
    res = post_json("/api/action", {"action": "start_ai"})
    if not res.get("ok", True):
        print("ERROR starting AI:", res)
        sys.exit(3)

    print(f"=== Running {level} ===")
    start_wall = time.time()
    passed = False
    failed = False
    last_status = ""
    final_elapsed = 0.0

    while True:
        time.sleep(0.5)
        st = get_json("/api/status")
        cur = st.get("tuningCurriculum", {})
        s1 = st.get("tree", {}).get("s1", {})
        s4 = st.get("tree", {}).get("s4", {})
        s5 = st.get("tree", {}).get("s5", {})

        elapsed = float(cur.get("elapsedSec", 0.0))
        timeout = float(cur.get("timeoutSec", 30.0))
        pct = int(cur.get("progressPct", 0))
        status_txt = str(cur.get("status", ""))
        last_status = status_txt
        final_elapsed = elapsed

        print(
            f"  t={elapsed:4.1f}s/{timeout:.0f}s pct={pct:3d}% "
            f"br={s4.get('activeBranch')} L=({s5.get('lx')},{s5.get('ly')}) R=({s5.get('rx')}) "
            f"R2={s5.get('r2')} L2={s5.get('l2')} keys={s5.get('keys')} "
            f"depth=({s1.get('depthL')}/{s1.get('depthC')}/{s1.get('depthR')}) yolo={s1.get('yoloCount')}"
        )

        if "⏳" in status_txt or "✅" in status_txt or pct >= 100:
            passed = True
            break
        if "❌" in status_txt:
            failed = True
            break
        if (time.time() - start_wall) > (timeout + 4.0):
            failed = True
            break

    # Stop AI & wait for proof video finalization + Stage-2 Independent VLM Visual Judge verdict!
    post_json("/api/action", {"action": "stop_ai"})
    time.sleep(2.0)

    tn = get_json("/api/tuning")
    if passed:
        print("  Waiting for Stage-2 Independent VLM Visual Judge verdict...")
        for _ in range(36):  # up to 18s
            time.sleep(0.5)
            tn = get_json("/api/tuning")
            hist = tn.get("history", [])
            if hist:
                top_st = hist[0].get("status", "")
                if top_st != "待視覺審核":
                    last_status = hist[0].get("resultSummary", last_status)
                    passed = (top_st in ("視覺審核通過", "已驗證改善", "達標成功"))
                    print(f"  VLM Judge verdict: [{top_st}] {last_status}")
                    break

    proof = tn.get("currentProofVideo", "")
    hist = tn.get("history", [])
    latest_hist = hist[0] if hist else {}
    if latest_hist.get("proofVideo"):
        proof = latest_hist["proofVideo"]
    if not passed and latest_hist.get("resultSummary"):
        hist_summary = str(latest_hist.get("resultSummary") or "")
        if hist_summary and hist_summary not in last_status:
            last_status = hist_summary

    bundles = extract_failure_bundles(last_status, tn, latest_hist)

    print(f"=== Result {level}: {'PASS' if passed else 'FAIL'} | t={final_elapsed:.1f}s | proof={proof} ===")
    print(f"    Status: {last_status}")
    if bundles:
        for bpath in bundles:
            print(f"    Failure Bundle: {bpath}")
    update_roadmap(level, passed, final_elapsed, last_status, proof)
    return passed, final_elapsed, proof, bundles


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("level", help="L0..L9")
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument(
        "--max-retries",
        type=int,
        default=MAX_ALLOWED_RETRIES,
        help="Maximum retries on failure (strictly capped at 1 per S2 Critic policy; use 0 for single attempt).",
    )
    args = ap.parse_args()

    max_retries = args.max_retries
    if max_retries < 0:
        max_retries = 0
    if max_retries > MAX_ALLOWED_RETRIES:
        print(
            f"[GUARD] --max-retries={max_retries} exceeds strict limit ({MAX_ALLOWED_RETRIES}); "
            f"clamping to {MAX_ALLOWED_RETRIES} to prevent blind retry loops.",
            file=sys.stderr,
        )
        max_retries = MAX_ALLOWED_RETRIES

    ok = False
    last_proof = ""
    last_bundles: list[str] = []
    total_attempts = 1 + max_retries
    for attempt in range(1, total_attempts + 1):
        if attempt > 1:
            print(f"\n=== Retry {attempt - 1}/{max_retries} for {args.level} ===")
            time.sleep(1.0)
        ok, _, last_proof, last_bundles = run_level(args.level, args.timeout)
        if ok:
            break

    if not ok:
        print(
            f"[STOP] {args.level} failed after {total_attempts} attempt(s) (max-retries={max_retries}). "
            f"Do NOT retry blindly — hand off proof={last_proof} and Failure Bundle(s)={last_bundles} to @s2-critic."
        )
    sys.exit(0 if ok else 1)
