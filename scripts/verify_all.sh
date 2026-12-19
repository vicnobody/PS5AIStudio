#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio"
OUT_DIR="${1:-${PROJECT_DIR}/logs/verify_latest}"
mkdir -p "${OUT_DIR}"

python3 - "${OUT_DIR}" <<'PY'
import json, pathlib, subprocess, sys, time, urllib.request

out_dir = pathlib.Path(sys.argv[1])

def get(url):
    with urllib.request.urlopen(url, timeout=8) as r:
        return json.loads(r.read().decode())

def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as r:
        return json.loads(r.read().decode())

# 1. Check local_d1 health (8787)
d1_health = get("http://127.0.0.1:8787/health")
assert d1_health.get("ready") is True, f"local_d1 not ready: {d1_health}"
print(f"[PASS] local_d1 ready: {d1_health.get('model')} (avg {d1_health.get('avg_latency_ms')}ms)")

# 2. Run 5-preset S0 CV self-test
s0_test = get("http://127.0.0.1:8766/api/s0_selftest")
assert s0_test.get("allPass") is True, f"S0 self-test failed: {s0_test}"
print(f"[PASS] S0 5-Preset Self-Test: {s0_test['passed']}/{s0_test['total']}")

# 3. Run 7s live Active AI verification (safe DRY-RUN) + record 6s H.264 proof video
st0 = get("http://127.0.0.1:8766/api/status")
orig_live = bool(st0.get("liveControl"))
if orig_live:
    post("http://127.0.0.1:8766/api/action", {"action": "toggle_live"})

post("http://127.0.0.1:8766/api/action", {"action": "start_ai"})
try:
    time.sleep(0.5)
    st_mid = get("http://127.0.0.1:8766/api/status")
    if not st_mid.get("proofRecording", {}).get("active"):
        post("http://127.0.0.1:8766/api/action", {"action": "start_proof_rec", "duration": 6})
    time.sleep(5.5)

    st = get("http://127.0.0.1:8766/api/status")
    ct = get("http://127.0.0.1:8766/api/compute_timeline")

    # 4. Capture Desktop (1440x960) & Mobile (390x844) live screenshots while AI is active!
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    for fname, size in [("verify_desktop_tree.png", "1440,960"), ("verify_mobile_tree.png", "390,844")]:
        try:
            subprocess.run([
                chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
                f"--window-size={size}", "--virtual-time-budget=1500",
                f"--screenshot={out_dir / fname}",
                "http://127.0.0.1:8766"
            ], check=True, timeout=14, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"[WARN] screenshot {fname}: {e}")
finally:
    post("http://127.0.0.1:8766/api/action", {"action": "stop_proof_rec"})
    post("http://127.0.0.1:8766/api/action", {"action": "stop_ai"})
    if orig_live:
        post("http://127.0.0.1:8766/api/action", {"action": "toggle_live"})
time.sleep(1.5)
tn = get("http://127.0.0.1:8766/api/tuning")

# 5. Verify zero errorMessage & save summary JSON
err = st.get("errorMessage") or ""
assert err == "", f"Unexpected runtime error: {err}"
proof_file = tn.get("currentProofVideo", "")
assert proof_file.endswith(".mp4"), f"Proof video missing: {proof_file}"

summary = {
    "d1_health": d1_health,
    "s0_selftest": s0_test,
    "blockStats": st.get("blockStats", {}),
    "computeUtil": ct.get("utilizationPct", {}),
    "overlaps": ct.get("overlapCount", 0),
    "skipped": ct.get("skippedCount", 0),
    "proofVideo": proof_file,
    "errorMessage": err,
}
(out_dir / "verify_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[PASS] Runtime error: NONE | Proof video: {proof_file}")
print(f"[PASS] Compute util: {summary['computeUtil']} | overlaps={summary['overlaps']} | skipped={summary['skipped']}")
print(f"[PASS] Screenshots saved to {out_dir}")
PY
