#!/usr/bin/env python3
"""PS5 Sandbox FIFO Lease Broker (stdlib-only CLI + importable module).

Coordinates time-shared exclusive access to the live PS5 sandbox across swarm
agents using atomic ``fcntl.flock`` locking on ``ps5_sandbox_lease.lock`` and
atomic temp-file replacement on ``ps5_sandbox_lease.json``.

CLI usage:
  python3 world_model/v3_live_audit/ps5_lease_broker.py acquire --agent <name> --purpose "<what>" --ttl 120 --wait-timeout 600
  python3 world_model/v3_live_audit/ps5_lease_broker.py renew   --agent <name> --ttl 90
  python3 world_model/v3_live_audit/ps5_lease_broker.py release --agent <name> --summary "<outcome>"
  python3 world_model/v3_live_audit/ps5_lease_broker.py status  --json
  python3 world_model/v3_live_audit/ps5_lease_broker.py --self-test
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import errno
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DEFAULT_STATE_PATH = HERE / "ps5_sandbox_lease.json"
DEFAULT_LOCK_PATH = HERE / "ps5_sandbox_lease.lock"
DEFAULT_API_BASE = "http://127.0.0.1:8766"

MAX_HISTORY_ENTRIES = 50
FIRST_BOOT_MAX_WAIT_SEC = 75.0
DEAD_WAITER_STALE_SEC = 15.0


def _iso_utc(epoch: float) -> str:
    return (
        dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _pid_is_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return True
    try:
        os.kill(int(pid), 0)
        return True
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        # EPERM means the process exists under another UID.
        return True


def _http_json_request(
    url: str,
    method: str = "GET",
    body: Optional[bytes] = None,
    timeout: float = 1.8,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    headers = {"Accept": "application/json"}
    if method.upper() == "POST":
        if body is None:
            body = b"{}"
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = {"raw": raw[:200]}
            return True, parsed, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        return False, None, f"HTTPError {exc.code}"
    except Exception as exc:  # noqa: BLE001
        return False, None, f"{type(exc).__name__}: {exc}"


class PS5LeaseBroker:
    """Atomic file-locked FIFO lease broker for PS5 sandbox controller time-sharing."""

    def __init__(
        self,
        state_path: Path | str = DEFAULT_STATE_PATH,
        lock_path: Path | str = DEFAULT_LOCK_PATH,
        api_base: str = DEFAULT_API_BASE,
        enable_http_reset: bool = True,
        enable_boot_probe: bool = True,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
        boot_status_probe: Optional[Callable[[], Tuple[bool, bool, str]]] = None,
        reset_callback: Optional[Callable[[], Dict[str, Any]]] = None,
        first_boot_max_wait_sec: float = FIRST_BOOT_MAX_WAIT_SEC,
    ) -> None:
        self.state_path = Path(state_path)
        self.lock_path = Path(lock_path)
        self.api_base = api_base.rstrip("/")
        self.enable_http_reset = enable_http_reset
        self.enable_boot_probe = enable_boot_probe
        self._clock = clock
        self._sleep = sleeper
        self._boot_status_probe = boot_status_probe
        self._reset_callback = reset_callback
        self.first_boot_max_wait_sec = float(first_boot_max_wait_sec)

    # ------------------------------------------------------------------
    # Low-level atomic lock & JSON persistence
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)

    def _default_state(self, now: float) -> Dict[str, Any]:
        iso_now = _iso_utc(now)
        return {
            "schemaVersion": 1,
            "brokerStartedAt": iso_now,
            "brokerStartedAtEpoch": round(now, 3),
            "updatedAt": iso_now,
            "updatedAtEpoch": round(now, 3),
            "activeLease": None,
            "queue": [],
            "history": [],
            "bootGuard": {
                "active": False,
                "preexistingRunCleared": not self.enable_boot_probe,
                "aiRunning": False,
                "recording": False,
                "startedAtEpoch": None,
                "waitedSec": 0.0,
                "maxWaitSec": self.first_boot_max_wait_sec,
                "note": "",
            },
            "stats": {
                "totalSessions": 0,
                "expiredSessions": 0,
                "completedActiveSec": 0.0,
                "currentActiveSec": 0.0,
                "totalActiveSec": 0.0,
                "brokerUptimeSec": 0.0,
                "sandboxUtilizationPct": 0.0,
            },
        }

    def _load_state_unlocked(self, now: float) -> Dict[str, Any]:
        if not self.state_path.exists():
            return self._default_state(now)
        try:
            raw = self.state_path.read_text(encoding="utf-8")
            if not raw.strip():
                return self._default_state(now)
            data = json.loads(raw)
            if not isinstance(data, dict):
                return self._default_state(now)
        except Exception:  # noqa: BLE001
            return self._default_state(now)

        # Ensure required top-level containers exist even if an older file existed.
        base = self._default_state(now)
        for key, default_val in base.items():
            if key not in data:
                data[key] = default_val
        if not isinstance(data.get("queue"), list):
            data["queue"] = []
        if not isinstance(data.get("history"), list):
            data["history"] = []
        if not isinstance(data.get("stats"), dict):
            data["stats"] = base["stats"]
        else:
            for s_key, s_val in base["stats"].items():
                data["stats"].setdefault(s_key, s_val)
        if not isinstance(data.get("bootGuard"), dict):
            data["bootGuard"] = base["bootGuard"]
        else:
            for b_key, b_val in base["bootGuard"].items():
                data["bootGuard"].setdefault(b_key, b_val)
        return data

    def _save_state_unlocked(self, state: Dict[str, Any], now: float) -> None:
        self._refresh_derived_fields_unlocked(state, now)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ps5_sandbox_lease_",
            suffix=".tmp",
            dir=str(self.state_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_fp:
                tmp_fp.write(payload)
                tmp_fp.flush()
                os.fsync(tmp_fp.fileno())
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, self.state_path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    # ------------------------------------------------------------------
    # PS5 :8766 inspection & neutral-controller reset
    # ------------------------------------------------------------------

    def _probe_live_8766_busy(self) -> Tuple[bool, bool, str]:
        """Return (ai_running, clip_recording, diagnostic_note)."""
        if self._boot_status_probe is not None:
            return self._boot_status_probe()
        if not self.enable_boot_probe:
            return False, False, "boot_probe_disabled"

        ai_running = False
        recording = False
        notes: List[str] = []

        ok_s, status_doc, msg_s = _http_json_request(
            f"{self.api_base}/api/v3/status", method="GET", timeout=1.5
        )
        if ok_s and isinstance(status_doc, dict):
            ai_running = bool(status_doc.get("aiRunning", False))
            recording = recording or bool(status_doc.get("recording", False))
            notes.append(f"v3_status(aiRunning={ai_running})")
        else:
            notes.append(f"v3_status({msg_s})")

        ok_c, clip_doc, msg_c = _http_json_request(
            f"{self.api_base}/api/v3/clip/status", method="GET", timeout=1.5
        )
        if ok_c and isinstance(clip_doc, dict):
            clip_rec = bool(clip_doc.get("recording", False))
            recording = recording or clip_rec
            notes.append(f"clip_status(recording={clip_rec})")
        else:
            notes.append(f"clip_status({msg_c})")

        ok_f, fsm_doc, msg_f = _http_json_request(
            f"{self.api_base}/api/v3/fsm/status", method="GET", timeout=1.5
        )
        if ok_f and isinstance(fsm_doc, dict):
            skill_active = bool(fsm_doc.get("skillRunActive", False))
            ai_running = ai_running or skill_active
            notes.append(f"fsm_status(skillRunActive={skill_active})")

        return ai_running, recording, "; ".join(notes)

    def _reset_ps5_controller_state(self) -> Dict[str, Any]:
        """Call POST /api/stop and POST /api/control/release for clean handoff."""
        if self._reset_callback is not None:
            return self._reset_callback()
        if not self.enable_http_reset:
            return {"skipped": True, "reason": "http_reset_disabled"}

        ok_stop, _, msg_stop = _http_json_request(
            f"{self.api_base}/api/stop", method="POST", body=b"{}", timeout=2.0
        )
        ok_rel, _, msg_rel = _http_json_request(
            f"{self.api_base}/api/control/release",
            method="POST",
            body=b"{}",
            timeout=2.0,
        )
        return {
            "stop": {"ok": ok_stop, "detail": msg_stop},
            "controlRelease": {"ok": ok_rel, "detail": msg_rel},
        }

    # ------------------------------------------------------------------
    # State maintenance: expiration, dead-waiter pruning, utilization %
    # ------------------------------------------------------------------

    def _reclaim_expired_lease_if_needed_unlocked(
        self, state: Dict[str, Any], now: float
    ) -> Optional[Dict[str, Any]]:
        active = state.get("activeLease")
        if not isinstance(active, dict):
            return None

        expires_epoch = float(active.get("expiresAtEpoch", 0.0))
        if now < expires_epoch:
            return None

        started_epoch = float(active.get("acquiredAtEpoch", expires_epoch))
        ended_epoch = max(started_epoch, expires_epoch)
        duration_sec = round(max(0.0, ended_epoch - started_epoch), 3)

        # Ensure neutral controller state before handing baton to next queued agent.
        reset_info = self._reset_ps5_controller_state()

        session_entry = {
            "agent": active.get("agent", "unknown"),
            "purpose": active.get("purpose", ""),
            "summary": "TTL_EXPIRED (auto-reclaimed by broker)",
            "expired": True,
            "durationSec": duration_sec,
            "startedAt": active.get("acquiredAt") or _iso_utc(started_epoch),
            "endedAt": _iso_utc(ended_epoch),
            "startedAtEpoch": round(started_epoch, 3),
            "endedAtEpoch": round(ended_epoch, 3),
        }
        state["history"].append(session_entry)
        if len(state["history"]) > MAX_HISTORY_ENTRIES:
            state["history"] = state["history"][-MAX_HISTORY_ENTRIES:]

        stats = state["stats"]
        stats["totalSessions"] = int(stats.get("totalSessions", 0)) + 1
        stats["expiredSessions"] = int(stats.get("expiredSessions", 0)) + 1
        stats["completedActiveSec"] = round(
            float(stats.get("completedActiveSec", 0.0)) + duration_sec, 3
        )
        state["activeLease"] = None
        session_entry["resetHttp"] = reset_info
        return session_entry

    def _prune_dead_waiters_unlocked(self, state: Dict[str, Any], now: float) -> None:
        cleaned: List[Dict[str, Any]] = []
        for item in state.get("queue", []):
            if not isinstance(item, dict):
                continue
            check_pid = bool(item.get("checkPid", False))
            pid = item.get("pid")
            last_hb = float(
                item.get("lastHeartbeatEpoch", item.get("enqueuedAtEpoch", now))
            )
            if check_pid and pid and not _pid_is_alive(int(pid)):
                continue
            if check_pid and (now - last_hb) > DEAD_WAITER_STALE_SEC and pid and not _pid_is_alive(int(pid)):
                continue
            cleaned.append(item)
        state["queue"] = cleaned

    def _refresh_derived_fields_unlocked(
        self, state: Dict[str, Any], now: float
    ) -> None:
        state["updatedAt"] = _iso_utc(now)
        state["updatedAtEpoch"] = round(now, 3)

        active = state.get("activeLease")
        current_active_sec = 0.0
        if isinstance(active, dict):
            acq_epoch = float(active.get("acquiredAtEpoch", now))
            exp_epoch = float(active.get("expiresAtEpoch", now))
            effective_now = min(now, exp_epoch)
            current_active_sec = max(0.0, effective_now - acq_epoch)
            active["remainingSec"] = round(max(0.0, exp_epoch - now), 2)
            active["elapsedSec"] = round(max(0.0, now - acq_epoch), 2)

        for idx, entry in enumerate(state.get("queue", [])):
            if isinstance(entry, dict):
                enq_epoch = float(entry.get("enqueuedAtEpoch", now))
                entry["position"] = idx + 1
                entry["waitingSec"] = round(max(0.0, now - enq_epoch), 2)

        started_epoch = float(state.get("brokerStartedAtEpoch", now))
        uptime_sec = max(0.0, now - started_epoch)
        completed_sec = float(state["stats"].get("completedActiveSec", 0.0))
        total_active_sec = completed_sec + current_active_sec
        if uptime_sec > 1e-6:
            util_pct = min(100.0, max(0.0, (total_active_sec / uptime_sec) * 100.0))
        else:
            util_pct = 100.0 if total_active_sec > 0 else 0.0

        state["stats"]["completedActiveSec"] = round(completed_sec, 3)
        state["stats"]["currentActiveSec"] = round(current_active_sec, 3)
        state["stats"]["totalActiveSec"] = round(total_active_sec, 3)
        state["stats"]["brokerUptimeSec"] = round(uptime_sec, 3)
        state["stats"]["sandboxUtilizationPct"] = round(util_pct, 2)

    def _check_first_boot_guard_unlocked(
        self, state: Dict[str, Any], requesting_agent: str, now: float
    ) -> bool:
        """Return True if lease grant must wait for an in-progress pre-boot run."""
        boot_guard = state["bootGuard"]
        if boot_guard.get("preexistingRunCleared", False):
            boot_guard["active"] = False
            return False

        # Only applies on first boot before any registered lease session has run.
        if (
            state.get("activeLease") is not None
            or int(state["stats"].get("totalSessions", 0)) > 0
            or requesting_agent == "live-sf-pilot"
        ):
            boot_guard["preexistingRunCleared"] = True
            boot_guard["active"] = False
            return False

        ai_running, recording, note = self._probe_live_8766_busy()
        boot_guard["aiRunning"] = ai_running
        boot_guard["recording"] = recording
        boot_guard["note"] = note

        if not ai_running and not recording:
            boot_guard["preexistingRunCleared"] = True
            boot_guard["active"] = False
            boot_guard["waitedSec"] = (
                round(max(0.0, now - float(boot_guard["startedAtEpoch"])), 2)
                if boot_guard.get("startedAtEpoch") is not None
                else 0.0
            )
            return False

        if boot_guard.get("startedAtEpoch") is None:
            boot_guard["startedAtEpoch"] = round(now, 3)
            boot_guard["startedAt"] = _iso_utc(now)

        waited = max(0.0, now - float(boot_guard["startedAtEpoch"]))
        boot_guard["waitedSec"] = round(waited, 2)
        boot_guard["maxWaitSec"] = self.first_boot_max_wait_sec

        if waited >= self.first_boot_max_wait_sec:
            boot_guard["preexistingRunCleared"] = True
            boot_guard["active"] = False
            boot_guard["note"] = (
                f"{note}; cap_reached({self.first_boot_max_wait_sec}s)"
            )
            return False

        boot_guard["active"] = True
        boot_guard["holderHint"] = "live-sf-pilot (pre-boot active run)"
        return True

    # ------------------------------------------------------------------
    # Public Broker Operations
    # ------------------------------------------------------------------

    def init_state(self) -> Dict[str, Any]:
        """Initialize ps5_sandbox_lease.json atomically if missing, or refresh it."""
        with self._locked():
            now = self._clock()
            state = self._load_state_unlocked(now)
            self._reclaim_expired_lease_if_needed_unlocked(state, now)
            self._prune_dead_waiters_unlocked(state, now)
            self._save_state_unlocked(state, now)
            return self._format_status_payload(state)

    def acquire(
        self,
        agent: str,
        purpose: str,
        ttl: float = 120.0,
        wait_timeout: float = 600.0,
        poll_interval: float = 0.4,
        check_pid: bool = True,
    ) -> Dict[str, Any]:
        """Register agent in FIFO queue immediately and block until lease is granted."""
        agent = agent.strip()
        if not agent:
            raise ValueError("agent name must be non-empty")
        ttl = float(ttl)
        if ttl <= 0:
            raise ValueError("ttl must be > 0")
        wait_timeout = max(0.0, float(wait_timeout))
        poll_interval = max(0.02, float(poll_interval))

        pid = os.getpid()
        wait_started = self._clock()
        enqueued_epoch = wait_started
        granted = False

        try:
            while True:
                with self._locked():
                    now = self._clock()
                    state = self._load_state_unlocked(now)
                    self._reclaim_expired_lease_if_needed_unlocked(state, now)
                    self._prune_dead_waiters_unlocked(state, now)

                    active = state.get("activeLease")
                    # Re-entrant acquire by current active holder refreshes TTL & purpose.
                    if isinstance(active, dict) and active.get("agent") == agent:
                        exp_epoch = now + ttl
                        active["purpose"] = purpose or active.get("purpose", "")
                        active["ttlSec"] = round(ttl, 3)
                        active["expiresAtEpoch"] = round(exp_epoch, 3)
                        active["expiresAt"] = _iso_utc(exp_epoch)
                        active["renewCount"] = int(active.get("renewCount", 0)) + 1
                        active["pid"] = pid
                        state["queue"] = [
                            q for q in state["queue"] if q.get("agent") != agent
                        ]
                        self._save_state_unlocked(state, now)
                        granted = True
                        return {
                            "ok": True,
                            "action": "acquire",
                            "reentered": True,
                            "agent": agent,
                            "purpose": active["purpose"],
                            "acquiredAt": active["acquiredAt"],
                            "expiresAt": active["expiresAt"],
                            "ttlSec": active["ttlSec"],
                            "waitedSec": round(max(0.0, now - wait_started), 3),
                            "activeLease": dict(active),
                        }

                    # Ensure agent is registered in FIFO queue immediately.
                    existing_q: Optional[Dict[str, Any]] = None
                    for item in state["queue"]:
                        if item.get("agent") == agent:
                            existing_q = item
                            break
                    if existing_q is None:
                        enqueued_epoch = now
                        existing_q = {
                            "agent": agent,
                            "purpose": purpose,
                            "requestedTtlSec": round(ttl, 3),
                            "enqueuedAt": _iso_utc(now),
                            "enqueuedAtEpoch": round(now, 3),
                            "lastHeartbeatEpoch": round(now, 3),
                            "pid": pid,
                            "checkPid": check_pid,
                        }
                        state["queue"].append(existing_q)
                    else:
                        enqueued_epoch = float(existing_q.get("enqueuedAtEpoch", now))
                        existing_q["purpose"] = purpose
                        existing_q["requestedTtlSec"] = round(ttl, 3)
                        existing_q["lastHeartbeatEpoch"] = round(now, 3)
                        existing_q["pid"] = pid
                        existing_q["checkPid"] = check_pid

                    is_head = (
                        len(state["queue"]) > 0
                        and state["queue"][0].get("agent") == agent
                    )
                    can_grant = is_head and state.get("activeLease") is None
                    if can_grant:
                        must_wait_boot = self._check_first_boot_guard_unlocked(
                            state, agent, now
                        )
                        if must_wait_boot:
                            can_grant = False

                    if can_grant:
                        state["queue"].pop(0)
                        exp_epoch = now + ttl
                        waited_sec = round(max(0.0, now - enqueued_epoch), 3)
                        lease_obj = {
                            "agent": agent,
                            "purpose": purpose,
                            "acquiredAt": _iso_utc(now),
                            "expiresAt": _iso_utc(exp_epoch),
                            "ttlSec": round(ttl, 3),
                            "acquiredAtEpoch": round(now, 3),
                            "expiresAtEpoch": round(exp_epoch, 3),
                            "remainingSec": round(ttl, 2),
                            "elapsedSec": 0.0,
                            "waitedSec": waited_sec,
                            "renewCount": 0,
                            "pid": pid,
                        }
                        state["activeLease"] = lease_obj
                        self._save_state_unlocked(state, now)
                        granted = True
                        return {
                            "ok": True,
                            "action": "acquire",
                            "agent": agent,
                            "purpose": purpose,
                            "acquiredAt": lease_obj["acquiredAt"],
                            "expiresAt": lease_obj["expiresAt"],
                            "ttlSec": lease_obj["ttlSec"],
                            "waitedSec": waited_sec,
                            "queueRemaining": len(state["queue"]),
                            "activeLease": dict(lease_obj),
                        }

                    # Persist updated queue registration / heartbeats so UI & status see us waiting!
                    self._save_state_unlocked(state, now)

                    if (now - wait_started) >= wait_timeout:
                        state["queue"] = [
                            q for q in state["queue"] if q.get("agent") != agent
                        ]
                        self._save_state_unlocked(state, now)
                        current_holder = (
                            state["activeLease"].get("agent")
                            if isinstance(state.get("activeLease"), dict)
                            else None
                        )
                        return {
                            "ok": False,
                            "action": "acquire",
                            "error": "wait_timeout",
                            "agent": agent,
                            "waitedSec": round(max(0.0, now - wait_started), 3),
                            "currentHolder": current_holder,
                            "bootGuardActive": bool(
                                state["bootGuard"].get("active", False)
                            ),
                        }

                remaining_budget = max(
                    0.01, wait_timeout - (self._clock() - wait_started)
                )
                self._sleep(min(poll_interval, remaining_budget))
        finally:
            if not granted:
                with contextlib.suppress(Exception):
                    with self._locked():
                        now = self._clock()
                        state = self._load_state_unlocked(now)
                        before = len(state["queue"])
                        state["queue"] = [
                            q for q in state["queue"] if q.get("agent") != agent
                        ]
                        if len(state["queue"]) != before:
                            self._save_state_unlocked(state, now)

    def renew(self, agent: str, ttl: float = 90.0) -> Dict[str, Any]:
        """Extend TTL of an active lease held by ``agent``."""
        agent = agent.strip()
        if ttl <= 0:
            raise ValueError("ttl must be > 0")

        with self._locked():
            now = self._clock()
            state = self._load_state_unlocked(now)
            self._reclaim_expired_lease_if_needed_unlocked(state, now)
            self._prune_dead_waiters_unlocked(state, now)

            active = state.get("activeLease")
            if not isinstance(active, dict) or active.get("agent") != agent:
                current_holder = (
                    active.get("agent") if isinstance(active, dict) else None
                )
                self._save_state_unlocked(state, now)
                return {
                    "ok": False,
                    "action": "renew",
                    "error": "not_lease_holder",
                    "agent": agent,
                    "currentHolder": current_holder,
                }

            exp_epoch = now + float(ttl)
            active["ttlSec"] = round(float(ttl), 3)
            active["expiresAtEpoch"] = round(exp_epoch, 3)
            active["expiresAt"] = _iso_utc(exp_epoch)
            active["renewCount"] = int(active.get("renewCount", 0)) + 1
            self._save_state_unlocked(state, now)
            return {
                "ok": True,
                "action": "renew",
                "agent": agent,
                "expiresAt": active["expiresAt"],
                "ttlSec": active["ttlSec"],
                "renewCount": active["renewCount"],
                "activeLease": dict(active),
            }

    def release(self, agent: str, summary: str = "") -> Dict[str, Any]:
        """Release active lease, stop/neutralize PS5 controller, and hand baton to queue."""
        agent = agent.strip()
        clean_summary = (summary or "completed").strip()

        with self._locked():
            now = self._clock()
            state = self._load_state_unlocked(now)
            reclaimed = self._reclaim_expired_lease_if_needed_unlocked(state, now)
            self._prune_dead_waiters_unlocked(state, now)

            active = state.get("activeLease")
            if isinstance(active, dict) and active.get("agent") == agent:
                # Reset PS5 controller BEFORE clearing activeLease & releasing lock so
                # the next waiting agent receives a guaranteed stopped, neutral controller.
                reset_info = self._reset_ps5_controller_state()
                end_now = self._clock()
                started_epoch = float(active.get("acquiredAtEpoch", end_now))
                duration_sec = round(max(0.0, end_now - started_epoch), 3)

                history_entry = {
                    "agent": agent,
                    "purpose": active.get("purpose", ""),
                    "summary": clean_summary,
                    "expired": False,
                    "durationSec": duration_sec,
                    "startedAt": active.get("acquiredAt") or _iso_utc(started_epoch),
                    "endedAt": _iso_utc(end_now),
                    "startedAtEpoch": round(started_epoch, 3),
                    "endedAtEpoch": round(end_now, 3),
                }
                state["history"].append(history_entry)
                if len(state["history"]) > MAX_HISTORY_ENTRIES:
                    state["history"] = state["history"][-MAX_HISTORY_ENTRIES:]

                stats = state["stats"]
                stats["totalSessions"] = int(stats.get("totalSessions", 0)) + 1
                stats["completedActiveSec"] = round(
                    float(stats.get("completedActiveSec", 0.0)) + duration_sec, 3
                )
                state["activeLease"] = None
                self._save_state_unlocked(state, end_now)

                next_agent = (
                    state["queue"][0].get("agent") if state["queue"] else None
                )
                return {
                    "ok": True,
                    "action": "release",
                    "agent": agent,
                    "summary": clean_summary,
                    "durationSec": duration_sec,
                    "nextQueuedAgent": next_agent,
                    "sandboxUtilizationPct": state["stats"]["sandboxUtilizationPct"],
                    "resetHttp": reset_info,
                }

            # If the agent's lease just auto-expired right before release, acknowledge gracefully.
            if reclaimed is not None and reclaimed.get("agent") == agent:
                reclaimed["summary"] = f"{clean_summary} (released after TTL expiry)"
                self._save_state_unlocked(state, now)
                next_agent = (
                    state["queue"][0].get("agent") if state["queue"] else None
                )
                return {
                    "ok": True,
                    "action": "release",
                    "expiredBeforeRelease": True,
                    "agent": agent,
                    "summary": reclaimed["summary"],
                    "durationSec": reclaimed["durationSec"],
                    "nextQueuedAgent": next_agent,
                    "sandboxUtilizationPct": state["stats"]["sandboxUtilizationPct"],
                }

            # If agent was only waiting in queue, remove it cleanly without touching :8766.
            before_q = len(state["queue"])
            state["queue"] = [
                q for q in state["queue"] if q.get("agent") != agent
            ]
            if len(state["queue"]) != before_q:
                self._save_state_unlocked(state, now)
                return {
                    "ok": True,
                    "action": "dequeue",
                    "agent": agent,
                    "summary": clean_summary,
                }

            current_holder = (
                active.get("agent") if isinstance(active, dict) else None
            )
            self._save_state_unlocked(state, now)
            return {
                "ok": False,
                "action": "release",
                "error": "not_lease_holder",
                "agent": agent,
                "currentHolder": current_holder,
            }

    def status(self) -> Dict[str, Any]:
        """Refresh expirations & utilization metrics and return current broker status."""
        with self._locked():
            now = self._clock()
            state = self._load_state_unlocked(now)
            self._reclaim_expired_lease_if_needed_unlocked(state, now)
            self._prune_dead_waiters_unlocked(state, now)
            self._save_state_unlocked(state, now)
            return self._format_status_payload(state)

    @staticmethod
    def _format_status_payload(state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "activeLease": state.get("activeLease"),
            "queue": state.get("queue", []),
            "history": state.get("history", []),
            "stats": state.get("stats", {}),
            "bootGuard": state.get("bootGuard", {}),
            "brokerStartedAt": state.get("brokerStartedAt"),
            "updatedAt": state.get("updatedAt"),
        }

    @contextlib.contextmanager
    def lease(
        self,
        agent: str,
        purpose: str,
        ttl: float = 120.0,
        wait_timeout: float = 600.0,
        summary: str = "completed",
    ) -> Iterator[Dict[str, Any]]:
        res = self.acquire(
            agent=agent, purpose=purpose, ttl=ttl, wait_timeout=wait_timeout
        )
        if not res.get("ok"):
            raise TimeoutError(
                f"Failed to acquire PS5 lease for {agent}: {json.dumps(res)}"
            )
        holder_box = {"summary": summary}
        try:
            yield holder_box
        finally:
            self.release(agent=agent, summary=str(holder_box.get("summary", summary)))


# ----------------------------------------------------------------------
# Module-level convenience wrappers
# ----------------------------------------------------------------------


def acquire_lease(
    agent: str,
    purpose: str,
    ttl: float = 120.0,
    wait_timeout: float = 600.0,
    **broker_kwargs: Any,
) -> Dict[str, Any]:
    return PS5LeaseBroker(**broker_kwargs).acquire(
        agent=agent, purpose=purpose, ttl=ttl, wait_timeout=wait_timeout
    )


def renew_lease(
    agent: str, ttl: float = 90.0, **broker_kwargs: Any
) -> Dict[str, Any]:
    return PS5LeaseBroker(**broker_kwargs).renew(agent=agent, ttl=ttl)


def release_lease(
    agent: str, summary: str = "", **broker_kwargs: Any
) -> Dict[str, Any]:
    return PS5LeaseBroker(**broker_kwargs).release(agent=agent, summary=summary)


def get_lease_status(**broker_kwargs: Any) -> Dict[str, Any]:
    return PS5LeaseBroker(**broker_kwargs).status()


@contextlib.contextmanager
def ps5_lease(
    agent: str,
    purpose: str,
    ttl: float = 120.0,
    wait_timeout: float = 600.0,
    summary: str = "completed",
    **broker_kwargs: Any,
) -> Iterator[Dict[str, Any]]:
    broker = PS5LeaseBroker(**broker_kwargs)
    with broker.lease(
        agent=agent,
        purpose=purpose,
        ttl=ttl,
        wait_timeout=wait_timeout,
        summary=summary,
    ) as box:
        yield box


# ----------------------------------------------------------------------
# Self-Test Suite (--self-test)
# ----------------------------------------------------------------------


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ps5_lease_selftest_") as tmpdir:
        tmp = Path(tmpdir)

        # --------------------------------------------------------------
        # 1. FIFO ordering across 3 simulated concurrent agents + renew
        # --------------------------------------------------------------
        reset_calls: List[float] = []

        def fake_reset() -> Dict[str, Any]:
            reset_calls.append(time.time())
            return {
                "stop": {"ok": True, "detail": "mock_200"},
                "controlRelease": {"ok": True, "detail": "mock_200"},
            }

        fifo_broker = PS5LeaseBroker(
            state_path=tmp / "fifo_lease.json",
            lock_path=tmp / "fifo_lease.lock",
            enable_http_reset=False,
            enable_boot_probe=False,
            reset_callback=fake_reset,
        )

        r1 = fifo_broker.acquire("agent-alpha", "Menu atlas scan", ttl=30.0)
        assert r1["ok"] is True and r1["agent"] == "agent-alpha", r1

        grant_order: List[str] = []
        grant_lock = threading.Lock()
        errors: List[str] = []

        def waiter_worker(name: str, purpose: str) -> None:
            try:
                res = fifo_broker.acquire(
                    name, purpose, ttl=30.0, wait_timeout=5.0, poll_interval=0.03
                )
                if not res.get("ok"):
                    errors.append(f"{name} failed acquire: {res}")
                    return
                with grant_lock:
                    grant_order.append(name)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name} exception: {exc}")

        t_beta = threading.Thread(
            target=waiter_worker, args=("agent-beta", "Target lock approach")
        )
        t_beta.start()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            st = fifo_broker.status()
            if [q["agent"] for q in st["queue"]] == ["agent-beta"]:
                break
            time.sleep(0.02)
        assert [q["agent"] for q in fifo_broker.status()["queue"]] == [
            "agent-beta"
        ], "agent-beta did not appear at head of queue"

        t_gamma = threading.Thread(
            target=waiter_worker, args=("agent-gamma", "Minimap sync calibration")
        )
        t_gamma.start()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            st = fifo_broker.status()
            if [q["agent"] for q in st["queue"]] == ["agent-beta", "agent-gamma"]:
                break
            time.sleep(0.02)
        st_mid = fifo_broker.status()
        assert [q["agent"] for q in st_mid["queue"]] == [
            "agent-beta",
            "agent-gamma",
        ], st_mid["queue"]
        assert [q["position"] for q in st_mid["queue"]] == [1, 2], st_mid["queue"]

        # Test heartbeat renew by active holder
        ren = fifo_broker.renew("agent-alpha", ttl=60.0)
        assert ren["ok"] is True and ren["renewCount"] == 1 and ren["ttlSec"] == 60.0
        bad_ren = fifo_broker.renew("agent-beta", ttl=60.0)
        assert bad_ren["ok"] is False and bad_ren["error"] == "not_lease_holder"

        # Release alpha -> beta must receive lease first!
        rel_a = fifo_broker.release("agent-alpha", summary="captured 14 menu icons")
        assert rel_a["ok"] is True and rel_a["nextQueuedAgent"] == "agent-beta", rel_a
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with grant_lock:
                if "agent-beta" in grant_order:
                    break
            time.sleep(0.02)
        st_after_a = fifo_broker.status()
        assert (
            st_after_a["activeLease"] is not None
            and st_after_a["activeLease"]["agent"] == "agent-beta"
        ), st_after_a
        assert [q["agent"] for q in st_after_a["queue"]] == ["agent-gamma"]

        # Release beta -> gamma must receive lease next!
        rel_b = fifo_broker.release("agent-beta", summary="docked at vehicle door")
        assert rel_b["ok"] is True, rel_b
        t_beta.join(timeout=2.0)
        t_gamma.join(timeout=2.0)
        assert not errors, errors
        assert grant_order == ["agent-beta", "agent-gamma"], grant_order

        rel_c = fifo_broker.release("agent-gamma", summary="calibrated cyan GPS lag")
        assert rel_c["ok"] is True, rel_c
        assert len(reset_calls) == 3, f"expected 3 controller resets, got {len(reset_calls)}"

        st_done = fifo_broker.status()
        assert st_done["activeLease"] is None
        assert st_done["queue"] == []
        assert [h["agent"] for h in st_done["history"]] == [
            "agent-alpha",
            "agent-beta",
            "agent-gamma",
        ]

        # --------------------------------------------------------------
        # 2. TTL auto-expiration of a crashed holder
        # --------------------------------------------------------------
        ttl_broker = PS5LeaseBroker(
            state_path=tmp / "ttl_lease.json",
            lock_path=tmp / "ttl_lease.lock",
            enable_http_reset=False,
            enable_boot_probe=False,
            reset_callback=fake_reset,
        )
        crashed = ttl_broker.acquire("crashed-holder", "Simulated crash", ttl=0.18)
        assert crashed["ok"] is True
        rescuer = ttl_broker.acquire(
            "rescuer-agent",
            "Takeover after crash",
            ttl=15.0,
            wait_timeout=2.5,
            poll_interval=0.04,
        )
        assert rescuer["ok"] is True and rescuer["agent"] == "rescuer-agent", rescuer
        st_ttl = ttl_broker.status()
        assert len(st_ttl["history"]) == 1
        assert st_ttl["history"][0]["agent"] == "crashed-holder"
        assert st_ttl["history"][0]["expired"] is True
        assert st_ttl["stats"]["expiredSessions"] == 1
        ttl_broker.release("rescuer-agent", summary="recovered cleanly")

        # --------------------------------------------------------------
        # 3. First-boot unregistered live-sf-pilot run protection
        # --------------------------------------------------------------
        probe_seq = [
            (True, True, "mock_ai_and_clip_busy"),
            (False, True, "mock_clip_finishing"),
            (False, False, "mock_idle"),
        ]
        probe_idx = {"i": 0}

        def mock_boot_probe() -> Tuple[bool, bool, str]:
            idx = min(probe_idx["i"], len(probe_seq) - 1)
            probe_idx["i"] += 1
            return probe_seq[idx]

        boot_broker = PS5LeaseBroker(
            state_path=tmp / "boot_lease.json",
            lock_path=tmp / "boot_lease.lock",
            enable_http_reset=False,
            enable_boot_probe=True,
            boot_status_probe=mock_boot_probe,
        )
        boot_acq = boot_broker.acquire(
            "menu-atlas",
            "Wait for pre-boot live-sf-pilot",
            ttl=20.0,
            wait_timeout=2.0,
            poll_interval=0.04,
        )
        assert boot_acq["ok"] is True and probe_idx["i"] >= 3, (boot_acq, probe_idx)
        boot_broker.release("menu-atlas", summary="boot guard verified")

        # --------------------------------------------------------------
        # 4. Exact sandboxUtilizationPct math & CLI JSON schema check
        # --------------------------------------------------------------
        sim_now = {"t": 1000.0}
        math_state_file = tmp / "math_lease.json"
        math_lock_file = tmp / "math_lease.lock"
        math_broker = PS5LeaseBroker(
            state_path=math_state_file,
            lock_path=math_lock_file,
            enable_http_reset=False,
            enable_boot_probe=False,
            clock=lambda: sim_now["t"],
            sleeper=lambda dt_sec: sim_now.__setitem__("t", sim_now["t"] + dt_sec),
        )
        math_broker.init_state()  # t = 1000.0
        sim_now["t"] = 1002.0
        math_broker.acquire("a1", "play 4s", ttl=30.0)
        sim_now["t"] = 1006.0
        math_broker.release("a1", summary="4s done")  # 4.0s active / 6.0s uptime
        sim_now["t"] = 1007.0
        math_broker.acquire("a2", "play 3s", ttl=30.0)
        sim_now["t"] = 1010.0
        math_broker.release("a2", summary="3s done")  # 7.0s active / 10.0s uptime = 70%

        st_math = math_broker.status()
        assert st_math["stats"]["totalSessions"] == 2, st_math["stats"]
        assert abs(st_math["stats"]["totalActiveSec"] - 7.0) < 1e-6, st_math["stats"]
        assert (
            abs(st_math["stats"]["sandboxUtilizationPct"] - 70.0) < 1e-6
        ), st_math["stats"]

        # Verify CLI subprocess `status --json` schema and exit code 0.
        cli_proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--state-file",
                str(math_state_file),
                "--lock-file",
                str(math_lock_file),
                "--no-http",
                "status",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_proc.returncode == 0, cli_proc.stderr
        cli_json = json.loads(cli_proc.stdout)
        for req_key in ("activeLease", "queue", "history", "stats"):
            assert req_key in cli_json, f"missing top-level key {req_key}"
        for stat_key in ("totalSessions", "totalActiveSec", "sandboxUtilizationPct"):
            assert stat_key in cli_json["stats"], f"missing stats.{stat_key}"

    print(
        json.dumps(
            {
                "ok": True,
                "selfTest": "PASS",
                "checks": [
                    "fifo_3_agents_concurrent_order",
                    "heartbeat_renew_validation",
                    "ttl_auto_expiration_reclaim",
                    "first_boot_8766_active_run_guard",
                    "sandbox_utilization_pct_math_70pct",
                    "cli_status_json_schema",
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


# ----------------------------------------------------------------------
# CLI Entrypoint
# ----------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PS5 Sandbox FIFO Lease Broker (fcntl.flock + JSON state)."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run isolated self-tests (FIFO, TTL expiry, utilization %%, JSON schema).",
    )
    parser.add_argument(
        "--state-file",
        default=str(DEFAULT_STATE_PATH),
        help="Path to ps5_sandbox_lease.json",
    )
    parser.add_argument(
        "--lock-file",
        default=str(DEFAULT_LOCK_PATH),
        help="Path to ps5_sandbox_lease.lock",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help="Base URL of Native PS5 AI Studio server (:8766)",
    )
    parser.add_argument(
        "--no-http",
        action="store_true",
        help="Disable :8766 HTTP status probe and controller stop/release calls.",
    )

    sub = parser.add_subparsers(dest="command")

    p_init = sub.add_parser("init", help="Initialize ps5_sandbox_lease.json safely.")
    p_init.add_argument("--json", action="store_true", help="Output JSON.")

    p_acq = sub.add_parser(
        "acquire", help="Register in FIFO queue and block until PS5 lease is granted."
    )
    p_acq.add_argument("--agent", required=True, help="Swarm agent roster name.")
    p_acq.add_argument(
        "--purpose", required=True, help="Short description of PS5 task."
    )
    p_acq.add_argument(
        "--ttl",
        type=float,
        default=120.0,
        help="Lease time-to-live in seconds (default: 120).",
    )
    p_acq.add_argument(
        "--wait-timeout",
        type=float,
        default=600.0,
        help="Max seconds to wait in FIFO queue (default: 600).",
    )

    p_ren = sub.add_parser("renew", help="Renew / heartbeat an active PS5 lease.")
    p_ren.add_argument("--agent", required=True, help="Current lease holder name.")
    p_ren.add_argument(
        "--ttl",
        type=float,
        default=90.0,
        help="New TTL from now in seconds (default: 90).",
    )

    p_rel = sub.add_parser(
        "release",
        help="Stop/neutralize PS5 controller and hand lease baton to next queued agent.",
    )
    p_rel.add_argument("--agent", required=True, help="Current lease holder name.")
    p_rel.add_argument(
        "--summary",
        default="completed",
        help="Outcome summary recorded in lease history.",
    )

    p_st = sub.add_parser("status", help="Inspect active lease, FIFO queue & stats.")
    p_st.add_argument("--json", action="store_true", help="Print full JSON status.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    def _handle_term(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _handle_term)

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.command:
        parser.print_help()
        return 1

    broker = PS5LeaseBroker(
        state_path=args.state_file,
        lock_path=args.lock_file,
        api_base=args.api_base,
        enable_http_reset=not args.no_http,
        enable_boot_probe=not args.no_http,
    )

    if args.command == "init":
        payload = broker.init_state()
        print(json.dumps(payload, ensure_ascii=False, indent=2 if args.json else None))
        return 0

    if args.command == "acquire":
        res = broker.acquire(
            agent=args.agent,
            purpose=args.purpose,
            ttl=args.ttl,
            wait_timeout=args.wait_timeout,
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.command == "renew":
        res = broker.renew(agent=args.agent, ttl=args.ttl)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.command == "release":
        res = broker.release(agent=args.agent, summary=args.summary)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.command == "status":
        payload = broker.status()
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            active = payload.get("activeLease")
            holder_str = (
                f"{active['agent']} ({active['purpose']}, rem={active.get('remainingSec', 0)}s)"
                if isinstance(active, dict)
                else "NONE (idle)"
            )
            q_names = " -> ".join(q["agent"] for q in payload.get("queue", [])) or "empty"
            stats = payload.get("stats", {})
            print(
                f"Active: {holder_str} | Queue: [{q_names}] | "
                f"Sessions: {stats.get('totalSessions', 0)} | "
                f"Utilization: {stats.get('sandboxUtilizationPct', 0.0)}%"
            )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
