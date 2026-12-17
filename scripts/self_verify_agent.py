#!/usr/bin/env python3
"""
Autonomous Self-Verification & Continuous Telemetry Collector for PS5 Gemini Studio.
Continuously polls http://127.0.0.1:8765 (/api/status, /api/logs, /api/frame.jpg),
can optionally trigger remote control actions (/api/action), saves timestamped JSONL logs
+ sample frames into verify_logs/<session>/, and prints an automated PASS/FAIL health report!

Usage:
  python3 scripts/self_verify_agent.py --url http://127.0.0.1:8765 --duration 15
  python3 scripts/self_verify_agent.py --url http://192.168.50.174:8765 --duration 30 --test-cloud-escalation
"""
import argparse
import json
import os
import time
import urllib.request
from collections import Counter


def fetch_json(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_action(base_url: str, payload: dict, timeout: float = 3.0):
    req = urllib.request.Request(
        f"{base_url}/api/action",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="PS5 Gemini Studio Self-Verification Harness")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Base URL of PS5 Gemini Studio LAN server")
    parser.add_argument("--duration", type=float, default=15.0, help="Monitoring duration in seconds")
    parser.add_argument("--interval", type=float, default=0.5, help="Polling interval in seconds")
    parser.add_argument("--test-cloud-escalation", action="store_true", help="Trigger 1 single-shot cloud escalation test")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    session_id = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(os.path.dirname(__file__), "..", "verify_logs", session_id)
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    trace_path = os.path.join(out_dir, "trace.jsonl")

    print(f"[self_verify] Connecting to {base_url} for {args.duration:.1f}s -> {out_dir}")
    if args.test_cloud_escalation:
        print("[self_verify] Triggering 1 single-shot cloud escalation test...")
        post_action(base_url, {"action": "escalate_cloud", "reason": "self_verify_agent automated check"})

    start = time.time()
    tick = 0
    video_fps_samples = []
    jev_ms_samples = []
    routes = Counter()
    errors = []

    with open(trace_path, "w", encoding="utf-8") as fh:
        while time.time() - start < args.duration:
            t0 = time.time()
            try:
                status = fetch_json(f"{base_url}/api/status")
                logs = fetch_json(f"{base_url}/api/logs")
                record = {"tick": tick, "ts": time.time(), "status": status, "logs": logs}
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()

                v_fps = status.get("videoFPS", 0)
                if v_fps > 0:
                    video_fps_samples.append(v_fps)
                jev_ms = status.get("slowLatencyMs", 0)
                if jev_ms > 0:
                    jev_ms_samples.append(jev_ms)
                routes[status.get("activeRoute", "unknown")] += 1
                err = status.get("errorMessage") or ""
                if err:
                    errors.append(err)

                if tick % 4 == 0:
                    try:
                        with urllib.request.urlopen(f"{base_url}/api/frame.jpg", timeout=2.0) as fr:
                            img_bytes = fr.read()
                            if len(img_bytes) > 500:
                                with open(os.path.join(frames_dir, f"frame_{tick:04d}.jpg"), "wb") as img_f:
                                    img_f.write(img_bytes)
                    except Exception:
                        pass

                print(
                    f"  tick={tick:03d} route={status.get('activeRoute')} "
                    f"video={v_fps}fps jev={jev_ms}ms ({status.get('localJevHealth')}) "
                    f"cloud_esc={status.get('cloudEscalationCount')} err={'YES' if err else 'no'}"
                )
            except Exception as exc:
                errors.append(f"poll_error: {exc}")
                print(f"  tick={tick:03d} POLL ERROR: {exc}")

            tick += 1
            elapsed = time.time() - t0
            if elapsed < args.interval:
                time.sleep(args.interval - elapsed)

    avg_video_fps = round(sum(video_fps_samples) / len(video_fps_samples), 1) if video_fps_samples else 0.0
    avg_jev_ms = round(sum(jev_ms_samples) / len(jev_ms_samples), 1) if jev_ms_samples else 0.0
    summary = {
        "session_id": session_id,
        "ticks": tick,
        "avg_video_fps": avg_video_fps,
        "avg_local_jev_ms": avg_jev_ms,
        "route_distribution": dict(routes),
        "error_count": len(errors),
        "unique_errors": sorted(set(errors))[:10],
        "checks": {
            "video_smooth_ge_45fps": avg_video_fps >= 45.0,
            "local_jev_fast_lt_300ms": (avg_jev_ms > 0 and avg_jev_ms < 300.0),
            "zero_errors": len(errors) == 0,
        },
    }
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)

    print("\n=== SELF-VERIFICATION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved trace: {trace_path}")


if __name__ == "__main__":
    main()
