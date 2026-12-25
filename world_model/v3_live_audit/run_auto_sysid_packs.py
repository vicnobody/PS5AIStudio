#!/usr/bin/env python3
"""
run_auto_sysid_packs.py — Automated System-ID & Counterfactual Exploration Pack Runner (V3.4 / V4.0)
====================================================================================================
Autonomously drives, records, labels, and extracts visual verification contact sheets for all three
specialized 0%-HUD 60 FPS data packs on live PS5 (:8766):
  1. `Pack_B_Steer_Accel_Flow`   (`sysid_pack_b_scurve_accel`)
  2. `Pack_A_NearMiss_Crash`     (`sysid_pack_a_nearmiss_brake_swerve`: brake / swerve / coast_bumper_tap)
  3. `Pack_C_Night_Sidewalk_Sell`(`sysid_pack_c_curb_parallel` + shaded/night street + Pay 'n' Spray GPS drive)

Strict Safety & Scientific Invariants:
  - PS5 Lease Queue Only: NEVER calls `:8766` mutating endpoints without an active lease held by
    `sysid-pack-pilot` in `ps5_lease_broker.py`. Supports `acquire`, `renew`, `release`, and
    clean inter-batch lease yield if teammates are waiting in queue.
  - Save Slot Iron Law: ONLY read-only loads AI Load Slots `2..6` via
    `POST /api/v3/fixture/load_ai_slot` (`{"slot": 2..6}`). NEVER saves or touches Slot 1 or 7..13.
  - 100% 0%-HUD Native 60 FPS Video + Exact Frame-Aligned Monotonic `actions.jsonl`:
    Copies native H.264 `clip.mp4` directly (zero re-encoding) into
    `v33_field_test_20261225/human_packs/<PackName>/ep_<NN>_<YYYYMMDD_HHMM>_<meaning>/video.mp4`
    + `<YYYYMMDD_HHMM>_<meaning>.mp4` symlink, `actions.jsonl`, and `meta.json`.
  - Policy-Weight Decoupling:
    `policyWeight: 0.0` during deliberate open-loop S-curve weaves (`Pack_B`) & deliberate hazard
    approach / hands-off coasting (`Pack_A` pre-maneuver & coast_nearmiss_tap) so BC policy is
    never poisoned, while `policyWeight: 1.0` on evasive brake/swerve recovery, stationary
    zero-speed anchors (`egoSpeedZeroAnchor: true`), and `Pack_C` curb-parallel corridor driving.
  - Zero Dead-Wall Marathons: Immediately cuts if `stuck > 5s`, unwanted `rawFrameDiff > 35`,
    `unexpected menu > 5s`, or `in_water > 2s`.
  - Visual Developer Loop: Extracts a crisp `3x2` 6-panel contact sheet (`sysid_visual_checks/`)
    via `ffmpeg` after every episode for direct visual verification before accepting into dataset.
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import http.server
import json
import math
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
FSM_DIR = PROJECT_ROOT / "config" / "fsm"
FIELD_TEST_DIR = SCRIPT_DIR / "v33_field_test_20261225"
DEFAULT_HUMAN_PACKS_DIR = FIELD_TEST_DIR / "human_packs"
DEFAULT_VISUAL_CHECKS_DIR = FIELD_TEST_DIR / "sysid_visual_checks"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ps5_lease_broker import DEFAULT_LOCK_PATH, DEFAULT_STATE_PATH, PS5LeaseBroker  # noqa: E402

AGENT_NAME = "sysid-pack-pilot"
ALLOWED_AI_SLOTS = (2, 3, 4, 5, 6)

PACK_A = "Pack_A_NearMiss_Crash"
PACK_B = "Pack_B_Steer_Accel_Flow"
PACK_C = "Pack_C_Night_Sidewalk_Sell"
VALID_PACKS = (PACK_A, PACK_B, PACK_C)

BASE_FSM_BUNDLE = [
    "rule_toggles.js",
    "menu_visual_atlas.js",
    "qte_lockpick.js",
    "qte_mash_square.js",
    "qte_prompt_guard.js",
    "qte_switch_seat.js",
    "opt_a_driving_shield.js",
    "opt_a_toggle_shield.js",
    "steal_car.js",
    "steal_and_sell_car.js",
    "skill_lock_and_approach.js",
    "skill_sysid_packs.js",
]


# ---------------------------------------------------------------------------
# Strict Numeric, Sanitization & Scientific Tag Policy Classifier
# ---------------------------------------------------------------------------


def utc_iso_from_epoch(epoch: float) -> str:
    return (
        dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def local_hhmm_now() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M")


def sanitize_slug(text: str, max_len: int = 56) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(text or "").strip()).strip("_")
    return s[:max_len] or "ep"


def finite_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def sanitize_json(obj: Any) -> Any:
    """Guarantee `json.dumps(..., allow_nan=False)` succeeds with 0 NaN/Inf."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def write_strict_json(path: Path, doc: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json(doc)
    raw = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(raw, encoding="utf-8")


def normalize_action_dict(act: Any) -> Dict[str, Any]:
    src = act if isinstance(act, dict) else {}
    btns_raw = src.get("buttons") if isinstance(src.get("buttons"), list) else []
    buttons = [str(b).strip().lower() for b in btns_raw if str(b).strip()]
    return {
        "lx": round(clamp(finite_float(src.get("lx"), 0.0), -1.0, 1.0), 4),
        "ly": round(clamp(finite_float(src.get("ly"), 0.0), -1.0, 1.0), 4),
        "rx": round(clamp(finite_float(src.get("rx"), 0.0), -1.0, 1.0), 4),
        "ry": round(clamp(finite_float(src.get("ry"), 0.0), -1.0, 1.0), 4),
        "r2": round(clamp(finite_float(src.get("r2"), 0.0), 0.0, 1.0), 4),
        "l2": round(clamp(finite_float(src.get("l2"), 0.0), 0.0, 1.0), 4),
        "buttons": buttons,
    }


def extract_clean_fsm_tag(raw_tag: str) -> str:
    """Extract clean skill tag (e.g. `pos:sysid_b_scurve_left`) even from composite appliedAction tags."""
    s = str(raw_tag or "").strip()
    if "•" in s:
        s = s.split("•")[-1].strip()
    if "[K6:" in s:
        s = s.split("[K6:")[0].strip()
    return s


def classify_sysid_tag_policy(
    raw_tag: str,
    s1_state: str,
    motion_ema: float,
    action: Dict[str, Any],
    pack_name: str,
) -> Dict[str, Any]:
    """
    Exact Python mirror of `classifySysIdTagPolicy` in `config/fsm/skill_sysid_packs.js`:
      - Open-loop S-curve weave / accel / coast (`Pack_B`) & deliberate hazard approach / coast (`Pack_A`)
        -> `isOpenLoopExcitation: True, policyWeight: 0.0, egoSpeedZeroAnchor: False`
      - Map / Pause menu frames -> `isOpenLoopExcitation: False, policyWeight: 0.0, egoSpeedZeroAnchor: False`
      - Stationary zero-speed anchors -> `isOpenLoopExcitation: False, policyWeight: 1.0, egoSpeedZeroAnchor: True`
      - Clean evasive brake/swerve recovery & `Pack_C` curb-parallel driving -> `policyWeight: 1.0`
    """
    clean = extract_clean_fsm_tag(raw_tag)
    clean_low = re.sub(r"^(pos|neg):", "", clean).strip().lower()
    s1 = str(s1_state or "in_vehicle").strip().lower()
    mot = finite_float(motion_ema, 0.0)
    r2 = finite_float(action.get("r2"), 0.0)

    if s1 in ("menu", "map", "in_menu", "in_map") or any(
        k in clean_low for k in ("paynspray", "map_waypoint", "set_waypoint", "navigate_menu", "sell_menu")
    ):
        return {
            "isOpenLoopExcitation": False,
            "policyWeight": 0.0,
            "egoSpeedZeroAnchor": False,
        }

    if "zero_anchor" in clean_low:
        is_still = (s1 == "in_vehicle") and (mot < 0.38) and (r2 < 0.05)
        return {
            "isOpenLoopExcitation": False,
            "policyWeight": 1.0,
            "egoSpeedZeroAnchor": bool(is_still),
        }

    if (
        clean_low.startswith("sysid_b_scurve_")
        or clean_low in (
            "sysid_b_full_accel",
            "sysid_b_pure_coast",
            "sysid_a_seek_target",
            "sysid_a_approach_hazard",
            "sysid_a_coast_nearmiss_tap",
        )
    ):
        return {
            "isOpenLoopExcitation": True,
            "policyWeight": 0.0,
            "egoSpeedZeroAnchor": False,
        }

    # Additional opportunistic zero-speed anchor detection when parked completely still in vehicle
    is_auto_zero = (
        s1 == "in_vehicle"
        and mot < 0.22
        and r2 < 0.02
        and finite_float(action.get("l2"), 0.0) < 0.05
        and abs(finite_float(action.get("lx"), 0.0)) < 0.05
        and pack_name in (PACK_A, PACK_B, PACK_C)
        and "brake" not in clean_low
        and "swerve" not in clean_low
    )
    return {
        "isOpenLoopExcitation": False,
        "policyWeight": 1.0,
        "egoSpeedZeroAnchor": bool(is_auto_zero),
    }


def validate_ai_slot_strict(slot: int) -> int:
    """Save Slot Iron Law: strictly allow read-only AI slots 2..6 ONLY."""
    if isinstance(slot, bool) or not isinstance(slot, int) or slot not in ALLOWED_AI_SLOTS:
        raise PermissionError(
            f"SAVE SLOT IRON LAW VIOLATION: slot={slot!r} is forbidden! "
            f"Only AI Load Slots {ALLOWED_AI_SLOTS} are allowed (Slot 1 autosave and Slots 7..13 user saves protected)."
        )
    return slot


# ---------------------------------------------------------------------------
# Lease-Guarded `:8766` HTTP Client
# ---------------------------------------------------------------------------


class LeaseGuardedPS5Client:
    """
    Wraps all `:8766` HTTP calls with a mandatory live check against `PS5LeaseBroker`
    so mutating endpoints (`POST`) can NEVER fire unless `sysid-pack-pilot` holds the lease.
    """

    def __init__(
        self,
        base_url: str,
        broker: PS5LeaseBroker,
        agent: str = AGENT_NAME,
        auto_renew_below_sec: float = 95.0,
        renew_ttl_sec: float = 240.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.broker = broker
        self.agent = agent
        self.auto_renew_below_sec = float(auto_renew_below_sec)
        self.renew_ttl_sec = float(renew_ttl_sec)

    def assert_holds_lease(self, auto_renew: bool = True) -> Dict[str, Any]:
        st = self.broker.status()
        active = st.get("activeLease")
        if not isinstance(active, dict) or active.get("agent") != self.agent:
            holder = active.get("agent") if isinstance(active, dict) else None
            raise PermissionError(
                f"PS5 LEASE VIOLATION: '{self.agent}' does NOT hold the PS5 sandbox lease "
                f"(current holder={holder!r}). Acquire via ps5_lease_broker.py first!"
            )
        rem = finite_float(active.get("remainingSec"), 0.0)
        if rem <= 0.0:
            raise PermissionError(f"PS5 LEASE EXPIRED for '{self.agent}' (remainingSec={rem}).")
        queue_non_empty = any(
            isinstance(q, dict) and q.get("agent") != self.agent for q in (st.get("queue") or [])
        )
        renew_count = int(active.get("renewCount", 0) or 0)
        can_renew = (not queue_non_empty) or (renew_count < 1)
        if auto_renew and can_renew and rem < self.auto_renew_below_sec:
            ren = self.broker.renew(self.agent, ttl=min(self.renew_ttl_sec, 120.0 if queue_non_empty else 240.0))
            if ren.get("ok") and isinstance(ren.get("activeLease"), dict):
                return ren["activeLease"]
        return active

    def has_waiting_teammates(self) -> List[str]:
        st = self.broker.status()
        q = st.get("queue") or []
        return [
            str(item.get("agent"))
            for item in q
            if isinstance(item, dict) and item.get("agent") and item.get("agent") != self.agent
        ]

    def get_json(self, path: str, timeout: float = 5.0) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.base_url + path,
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def get_bytes(self, path: str, timeout: float = 5.0) -> bytes:
        req = urllib.request.Request(self.base_url + path, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def post_json(
        self,
        path: str,
        payload: Dict[str, Any],
        timeout: float = 15.0,
        require_lease: bool = True,
    ) -> Dict[str, Any]:
        if require_lease:
            self.assert_holds_lease(auto_renew=True)
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}

    def stop_all_clean(self) -> None:
        self.assert_holds_lease(auto_renew=False)
        for p, body in (
            ("/api/action", {"action": "stop_ai"}),
            ("/api/v3/fsm/stop", {}),
            ("/api/control/release", {}),
        ):
            try:
                self.post_json(p, body, timeout=4.0, require_lease=False)
            except Exception:
                pass

    def load_fsm_bundle(self, entry_skill: str = "main_loop", active: bool = False) -> Dict[str, Any]:
        self.assert_holds_lease(auto_renew=True)
        ov_path = FSM_DIR / "fsm_node_overrides.json"
        if ov_path.exists():
            try:
                ov_doc = json.loads(ov_path.read_text(encoding="utf-8"))
                self.post_json("/api/v3/fsm/overrides", ov_doc, timeout=6.0)
            except Exception:
                pass

        existing_scripts = [s for s in BASE_FSM_BUNDLE if (FSM_DIR / s).exists()]
        res = self.post_json(
            "/api/v3/fsm/load",
            {
                "scriptPaths": existing_scripts,
                "entrySkill": entry_skill,
                "active": bool(active),
                "dryRun": False,
            },
            timeout=10.0,
        )
        if not res.get("ok"):
            raise RuntimeError(f"Failed to load FSM bundle ({existing_scripts}): {res}")
        self.post_json(
            "/api/v3/config",
            {
                "vlmAssistEnabled": False,
                "legacyRuleBasedEnabled": False,
            },
            timeout=6.0,
        )
        return res


# ---------------------------------------------------------------------------
# Frame Inspection, Slot Loading (Slots 2..6 ONLY) & Video Contact Sheets
# ---------------------------------------------------------------------------


def compute_jpeg_mean_luma(jpg_bytes: bytes) -> float:
    """Use ffmpeg 64x36 grayscale pipe to compute mean brightness (0..255) with 0 external pip deps."""
    try:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "mjpeg",
                "-i",
                "pipe:0",
                "-vf",
                "scale=64:36",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ],
            input=jpg_bytes,
            timeout=5.0,
        )
        if not raw:
            return 0.0
        return sum(raw) / float(len(raw))
    except Exception:
        return 0.0


def snap_live_frame_and_obs(client: LeaseGuardedPS5Client, out_jpg: Path) -> Dict[str, Any]:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    jpg = client.get_bytes("/api/frame.jpg", timeout=5.0)
    out_jpg.write_bytes(jpg)
    st = client.get_json("/api/v3/status", timeout=5.0)
    fsm = client.get_json("/api/v3/fsm/status", timeout=5.0)
    luma = compute_jpeg_mean_luma(jpg)
    v3t = st.get("v3Telemetry") if isinstance(st.get("v3Telemetry"), dict) else {}
    return {
        "framePath": str(out_jpg),
        "meanLuma": round(luma, 2),
        "s1State": str(st.get("s1State") or "unknown"),
        "aiRunning": bool(st.get("aiRunning", False)),
        "motionEma": round(finite_float(st.get("motionEma"), 0.0), 4),
        "egoSpeed": round(finite_float(st.get("egoSpeed", v3t.get("egoSpeed")), 0.0), 4),
        "upperHoodLCR": st.get("upperHoodLCR") or [0.85, 0.85, 0.85],
        "corridorDepth9": st.get("corridorDepth9") or v3t.get("corridorDepth9"),
        "corridorRoad9": st.get("corridorRoad9") or v3t.get("corridorRoad9"),
        "roadFrac": round(finite_float(st.get("roadFrac", v3t.get("roadFrac")), 0.0), 4),
        "roadCenterX": round(finite_float(st.get("roadCenterX", v3t.get("roadCenterX")), 0.0), 4),
        "nearestVeh": st.get("nearestVeh") or st.get("nearestVehicle"),
        "vehFrac": round(finite_float(st.get("vehFrac"), 0.0), 4),
        "gpsDetected": bool(st.get("gpsDetected", False)),
        "minimapGpsConf": round(finite_float(st.get("minimapGpsConf"), 0.0), 4),
        "fsmLastTag": str(fsm.get("lastTag") or ""),
    }


def _decode_gray320(jpg_bytes: bytes) -> bytes:
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "mjpeg",
            "-i",
            "pipe:0",
            "-vf",
            "scale=320:180",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        input=jpg_bytes,
        timeout=5.0,
    )


def _is_pause_or_load_screen_gray320(g: bytes) -> bool:
    if len(g) < 320 * 180:
        return False
    pause_ys = (40, 52, 63, 75, 86, 98)
    load_ys = (34, 45, 55, 66, 76, 87)
    is_pause = g[145 * 320 + 45] < 55 and max(g[y * 320 + 55] for y in pause_ys) > 190
    is_load = (
        g[145 * 320 + 45] >= 60
        and max(g[y * 320 + 80] for y in load_ys) > 220
        and min(g[y * 320 + 80] for y in load_ys) > 65
    )
    return bool(is_pause or is_load)


def load_ai_slot_and_wait_spawn(
    client: LeaseGuardedPS5Client,
    slot: int,
    visual_dir: Path,
    settle_timeout_sec: float = 46.0,
    mock_fast: bool = False,
) -> Dict[str, Any]:
    """
    Strictly read-only loads AI Slot `2..6` via `POST /api/v3/fixture/load_ai_slot` (`{"slot": slot}`).
    First ensures any open Map/Pause overlay is backed out to 3D gameplay with `circle` (never `cross`!),
    invokes `/api/v3/fixture/load_ai_slot`, waits through GTA VI's black loading transition until 3D
    gameplay spawns, and captures `slot_<slot>_spawn.jpg`.
    """
    valid_slot = validate_ai_slot_strict(slot)
    client.assert_holds_lease(auto_renew=True)
    client.stop_all_clean()
    visual_dir.mkdir(parents=True, exist_ok=True)

    if not mock_fast:
        # Ensure clean 3D gameplay AND reset Pause Menu sticky row to Row 0 (`地圖`) so
        # `/api/v3/fixture/load_ai_slot`'s single `dpad_down` ALWAYS lands on Row 1 (`遊戲`)
        # and NEVER steps onto Row 2 (`線上 Online`)!
        pause_ys = (40, 52, 63, 75, 86, 98)
        for _ in range(4):
            st = client.get_json("/api/v3/status", timeout=5.0)
            jpg = client.get_bytes("/api/frame.jpg", timeout=5.0)
            g = _decode_gray320(jpg)
            s1 = str(st.get("s1State") or "unknown")
            if s1 in ("in_vehicle", "on_foot") and not _is_pause_or_load_screen_gray320(g):
                break
            client.post_json(
                "/api/control",
                {"steps": [{"buttons": ["circle"], "duration": 0.16}, {"duration": 1.05}]},
                timeout=5.0,
            )
            time.sleep(1.25)

        # Open Pause Menu briefly, align highlight to Row 0 (`地圖`), and close back to 3D gameplay
        client.post_json(
            "/api/control",
            {"steps": [{"buttons": ["options"], "duration": 0.18}, {"duration": 1.45}]},
            timeout=5.0,
        )
        time.sleep(1.75)
        for _ in range(8):
            g_p = _decode_gray320(client.get_bytes("/api/frame.jpg", timeout=5.0))
            vals = [sum(g_p[y * 320 + x] for x in range(54, 64)) // 10 for y in pause_ys]
            best_idx = max(range(len(vals)), key=lambda i: vals[i])
            if vals[best_idx] < 165 or best_idx == 0:
                break
            client.post_json(
                "/api/control",
                {"steps": [{"buttons": ["dpad_up"], "duration": 0.05}, {"duration": 0.45}]},
                timeout=5.0,
            )
            time.sleep(0.75)
        client.post_json(
            "/api/control",
            {"steps": [{"buttons": ["circle"], "duration": 0.18}, {"duration": 1.20}]},
            timeout=5.0,
        )
        time.sleep(1.45)

    if mock_fast:
        api_res = client.post_json("/api/v3/fixture/load_ai_slot", {"slot": valid_slot}, timeout=10.0)
        if not api_res.get("ok"):
            raise RuntimeError(f"/api/v3/fixture/load_ai_slot rejected slot {valid_slot}: {api_res}")
        spawn_jpg = visual_dir / f"slot_{valid_slot}_spawn.jpg"
        snap = snap_live_frame_and_obs(client, spawn_jpg)
        return {"ok": True, "slot": valid_slot, "loadApiResponse": api_res, "spawn": snap}

    # On live PS5, `/api/v3/fixture/load_ai_slot`'s fixed 2.00s wait before `dpad_down` can be
    # swallowed during GTA VI's 2.65s `載入遊戲` fade-in (leaving cursor on Row 1!). Use 100%
    # closed-loop visual row verification (`target_idx = valid_slot - 1 in 1..5`, NEVER Row 0
    # `儲存遊戲`, NEVER Slot 1, and NEVER Slots 7..13!) so Slot 2 (`26/12/24 22:44` in-vehicle
    # Blue Dinka) and Slots 3..6 load deterministically every single time!
    _closed_loop_load_ai_slot_fallback(client, valid_slot, visual_dir)
    api_res = {"ok": True, "slot": valid_slot, "mode": "closed_loop_verified_slots_2_to_6_only", "neverSaves": True}

    spawn_jpg = visual_dir / f"slot_{valid_slot}_{local_hhmm_now()}_spawn.jpg"
    snap = snap_live_frame_and_obs(client, spawn_jpg)
    return {"ok": True, "slot": valid_slot, "loadApiResponse": api_res, "spawn": snap}


def _closed_loop_load_ai_slot_fallback(
    client: LeaseGuardedPS5Client,
    slot: int,
    visual_dir: Path,
) -> None:
    """
    Visual closed-loop fallback when Pause Menu remembered a non-zero tab row.
    Strictly asserts Row 0 (`儲存遊戲`) is DARK (< 90) and Row 1 (`載入遊戲`) is BRIGHT (> 180)
    before entering Load Game, and only selects `slot in 2..6`.
    """
    valid_slot = validate_ai_slot_strict(slot)

    def tap(btn: str, dur: float = 0.04, wait_after: float = 0.90) -> None:
        client.post_json(
            "/api/control",
            {"steps": [{"buttons": [btn], "duration": max(0.04, dur)}, {"duration": 0.40}]},
            timeout=6.0,
        )
        time.sleep(0.45 + wait_after)

    load_ys = [34, 45, 55, 66, 76, 87]
    pause_ys = [40, 52, 63, 75, 86, 98]
    g0 = _decode_gray320(client.get_bytes("/api/frame.jpg", timeout=5.0))
    already_in_load = (
        g0[145 * 320 + 45] >= 60
        and max(g0[y * 320 + 80] for y in load_ys) > 220
        and min(g0[y * 320 + 80] for y in load_ys) > 65
    )
    if not already_in_load:
        for _ in range(5):
            g = _decode_gray320(client.get_bytes("/api/frame.jpg", timeout=5.0))
            if g[145 * 320 + 45] < 55 and max(g[y * 320 + 55] for y in pause_ys) > 190:
                break
            tap("circle", 0.16, 0.95)
        g = _decode_gray320(client.get_bytes("/api/frame.jpg", timeout=5.0))
        if g[145 * 320 + 45] >= 55 or max(g[y * 320 + 55] for y in pause_ys) < 190:
            tap("options", 0.18, 2.0)

        for _ in range(12):
            g = _decode_gray320(client.get_bytes("/api/frame.jpg", timeout=5.0))
            vals = [sum(g[y * 320 + x] for x in range(54, 64)) // 10 for y in pause_ys]
            best_idx = max(range(len(vals)), key=lambda i: vals[i])
            if vals[best_idx] < 170:
                tap("options", 0.18, 2.0)
                continue
            if best_idx == 1:
                break
            tap("dpad_up" if best_idx > 1 else "dpad_down", 0.04, 0.85)
        else:
            raise RuntimeError("Closed-loop fallback could not align Pause Menu to Row 1 (遊戲)")

        tap("cross", 0.18, 1.9)
        game_ys = [40, 50, 60]
        for _ in range(10):
            g = _decode_gray320(client.get_bytes("/api/frame.jpg", timeout=5.0))
            vals = [sum(g[y * 320 + x] for x in range(56, 66)) // 10 for y in game_ys]
            best_idx = max(range(len(vals)), key=lambda i: vals[i])
            if best_idx == 1:
                v0 = sum(g[40 * 320 + x] for x in range(56, 66)) // 10
                v1 = sum(g[50 * 320 + x] for x in range(56, 66)) // 10
                if v0 < 95 and v1 > 175:
                    break
            tap("dpad_down" if best_idx == 0 else "dpad_up", 0.04, 0.85)
        else:
            raise RuntimeError("Closed-loop fallback could not align Game submenu to Row 1 (載入遊戲)")

        g_verify = _decode_gray320(client.get_bytes("/api/frame.jpg", timeout=5.0))
        v0 = sum(g_verify[40 * 320 + x] for x in range(56, 66)) // 10
        v1 = sum(g_verify[50 * 320 + x] for x in range(56, 66)) // 10
        if not (v0 < 95 and v1 > 175):
            raise PermissionError(f"SAFETY ABORT: Not on 載入遊戲 (v0={v0}, v1={v1})!")
        tap("cross", 0.18, 2.6)

    target_idx = valid_slot - 1
    for _ in range(14):
        jpg = client.get_bytes("/api/frame.jpg", timeout=5.0)
        g = _decode_gray320(jpg)
        vals = [g[y * 320 + 80] for y in load_ys]
        best_idx = max(range(len(vals)), key=lambda i: vals[i])
        if best_idx == target_idx and vals[best_idx] > 180:
            (visual_dir / f"slot_{valid_slot}_pre_confirm.jpg").write_bytes(jpg)
            break
        tap("dpad_down" if best_idx < target_idx else "dpad_up", 0.04, 1.0)
    else:
        raise RuntimeError(f"Closed-loop fallback could not align Load List to Slot {valid_slot}")

    tap("cross", 0.18, 2.2)
    tap("cross", 0.18, 31.0)


def probe_mp4(mp4_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration,size",
        "-of",
        "json",
        str(mp4_path),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=15.0)
    doc = json.loads(out or "{}")
    st = (doc.get("streams") or [{}])[0]
    fmt = doc.get("format") or {}
    dur = finite_float(fmt.get("duration"), 0.0)
    nb = int(finite_float(st.get("nb_frames"), 0))
    if nb <= 0 and dur > 0:
        # Count packets if container omitted nb_frames
        out2 = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_packets",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "json",
                str(mp4_path),
            ],
            text=True,
            timeout=15.0,
        )
        nb = int(finite_float(((json.loads(out2 or "{}").get("streams") or [{}])[0]).get("nb_read_packets"), 0))
    real_fps = (nb / dur) if dur > 0 else 0.0
    return {
        "width": int(finite_float(st.get("width"), 0)),
        "height": int(finite_float(st.get("height"), 0)),
        "codecName": str(st.get("codecName") or st.get("codec_name") or "h264"),
        "durationSec": round(dur, 4),
        "nbFrames": nb,
        "realFps": round(real_fps, 2),
        "sizeBytes": int(finite_float(fmt.get("size"), mp4_path.stat().st_size if mp4_path.exists() else 0)),
    }


def extract_3x2_contact_sheet(mp4_path: Path, duration_sec: float, out_jpg: Path) -> Path:
    """
    Extract 6 evenly spaced keyframes (`10%, 26%, 42%, 58%, 74%, 90%`) from `mp4_path` and stitch
    a crisp `3x2` contact sheet (`1920x720`) into `sysid_visual_checks/` for developer visual review!
    """
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(duration_sec))
    fracs = (0.08, 0.25, 0.42, 0.58, 0.75, 0.92)
    with tempfile.TemporaryDirectory(prefix="sysid_3x2_") as tmp_s:
        tmp_d = Path(tmp_s)
        tile_paths: List[Path] = []
        for idx, frac in enumerate(fracs):
            ts = max(0.05, min(dur - 0.08, dur * frac))
            tp = tmp_d / f"tile_{idx}.jpg"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(mp4_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=640:360",
                    "-q:v",
                    "3",
                    str(tp),
                ],
                check=True,
                timeout=15.0,
            )
            tile_paths.append(tp)

        # Combine 6 tiles into 3x2 grid via ffmpeg xstack
        inputs: List[str] = []
        for tp in tile_paths:
            inputs.extend(["-i", str(tp)])
        filter_str = (
            "[0:v][1:v][2:v]hstack=inputs=3[top];"
            "[3:v][4:v][5:v]hstack=inputs=3[bot];"
            "[top][bot]vstack=inputs=2[v]"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                *inputs,
                "-filter_complex",
                filter_str,
                "-map",
                "[v]",
                "-q:v",
                "3",
                str(out_jpg),
            ],
            check=True,
            timeout=20.0,
        )
    return out_jpg


# ---------------------------------------------------------------------------
# Episode Recorder & 1-to-1 Frame-Aligned `actions.jsonl` Builder
# ---------------------------------------------------------------------------


def build_frame_aligned_actions_jsonl(
    native_telemetry_path: Optional[Path],
    polled_samples: Sequence[Dict[str, Any]],
    pack_name: str,
    episode_id: str,
    clip_start_epoch: float,
    clip_start_mono_ns: int,
    out_actions_path: Path,
) -> Dict[str, Any]:
    """
    Fuse 1-to-1 per-frame native `V3LiveClipRecorder` `telemetry.jsonl` (`frameIdx: 0..N-1`) with
    rich `10 Hz` `/api/v3/status` + `/api/v3/fsm/status` observations (`egoSpeed`, `corridorDepth9`,
    `corridorRoad9`, `gpsDetected`, `fsmCallStack`, `guardFlags`), producing strictly monotonic
    `actions.jsonl` with exact `policyWeight` (`0.0` vs `1.0`) and `egoSpeedZeroAnchor`.
    """
    native_rows: List[Dict[str, Any]] = []
    if native_telemetry_path and native_telemetry_path.exists():
        for line in native_telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    native_rows.append(obj)
            except json.JSONDecodeError:
                continue

    poll_times = [finite_float(p.get("tSec"), 0.0) for p in polled_samples]

    def nearest_poll(t_sec: float) -> Dict[str, Any]:
        if not polled_samples:
            return {}
        pos = bisect.bisect_left(poll_times, t_sec)
        if pos <= 0:
            return polled_samples[0]
        if pos >= len(polled_samples):
            return polled_samples[-1]
        before = polled_samples[pos - 1]
        after = polled_samples[pos]
        if abs(t_sec - poll_times[pos - 1]) <= abs(poll_times[pos] - t_sec):
            return before
        return after

    source_iter: Sequence[Dict[str, Any]] = native_rows if native_rows else polled_samples
    out_actions_path.parent.mkdir(parents=True, exist_ok=True)

    prev_mono_ns = clip_start_mono_ns - 1
    w0_count = 0
    w1_count = 0
    zero_anchor_count = 0
    open_loop_count = 0
    written = 0

    with out_actions_path.open("w", encoding="utf-8") as fh:
        for idx, src in enumerate(source_iter):
            t_sec = max(0.0, finite_float(src.get("tSec"), idx / 60.0))
            poll = nearest_poll(t_sec) if native_rows else src

            mono_ns = clip_start_mono_ns + int(round(t_sec * 1e9))
            if mono_ns <= prev_mono_ns:
                mono_ns = prev_mono_ns + 1_000_000  # +1ms strict monotonicity guard
            prev_mono_ns = mono_ns
            ts_epoch = round(clip_start_epoch + t_sec, 6)

            act_src = (
                src.get("fsmAction")
                if isinstance(src.get("fsmAction"), dict)
                else (
                    src.get("appliedAction")
                    if isinstance(src.get("appliedAction"), dict)
                    else (
                        src.get("action")
                        if isinstance(src.get("action"), dict)
                        else poll.get("lastAction")
                    )
                )
            )
            action = normalize_action_dict(act_src)

            raw_tag = str(
                src.get("fsmTag")
                or (src.get("appliedAction") or {}).get("tag")
                or poll.get("fsmLastTag")
                or ""
            )
            clean_tag = extract_clean_fsm_tag(raw_tag)
            s1_state = str(src.get("s1State") or poll.get("s1State") or "in_vehicle")
            motion_ema = finite_float(src.get("motionEma", poll.get("motionEma")), 0.0)
            raw_diff = finite_float(src.get("rawFrameDiff", poll.get("rawFrameDiff")), 0.0)
            hood = src.get("upperHoodLCR") if isinstance(src.get("upperHoodLCR"), list) else (poll.get("upperHoodLCR") or [0.85, 0.85, 0.85])
            hood3 = [round(clamp(finite_float(x, 0.85), 0.0, 1.0), 4) for x in (list(hood) + [0.85, 0.85, 0.85])[:3]]

            pol_labels = classify_sysid_tag_policy(
                raw_tag=clean_tag,
                s1_state=s1_state,
                motion_ema=motion_ema,
                action=action,
                pack_name=pack_name,
            )

            pw = float(pol_labels["policyWeight"])
            is_open = bool(pol_labels["isOpenLoopExcitation"])
            is_zero = bool(pol_labels["egoSpeedZeroAnchor"])

            if pw <= 0.0:
                w0_count += 1
            else:
                w1_count += 1
            if is_open:
                open_loop_count += 1
            if is_zero:
                zero_anchor_count += 1

            ml_act = normalize_action_dict(src.get("mlAct") if isinstance(src.get("mlAct"), dict) else poll.get("mlAct"))
            obs_dict = {
                "s1State": s1_state,
                "motionEma": round(motion_ema, 4),
                "rawFrameDiff": round(raw_diff, 4),
                "egoSpeed": round(finite_float(poll.get("egoSpeed"), 0.0), 6),
                "closingRateC": round(finite_float(poll.get("closingRateC"), 0.0), 6),
                "upperHoodLCR": hood3,
                "corridorDepth9": poll.get("corridorDepth9"),
                "corridorRoad9": poll.get("corridorRoad9"),
                "roadFrac": round(finite_float(poll.get("roadFrac"), 0.0), 4),
                "roadCenterX": round(finite_float(poll.get("roadCenterX"), 0.0), 4),
                "nearestVeh": poll.get("nearestVeh"),
                "vehFrac": round(finite_float(poll.get("vehFrac"), 0.0), 4),
                "lowerCenterVehFrac": round(finite_float(poll.get("lowerCenterVehFrac"), 0.0), 4),
                "gpsDetected": bool(poll.get("gpsDetected", False)),
                "minimapGpsConf": round(finite_float(poll.get("minimapGpsConf"), 0.0), 4),
                "minimapNavSteer": round(finite_float(poll.get("minimapNavSteer"), 0.0), 4),
                "actConf": round(finite_float(src.get("actConf", poll.get("actConf")), 0.0), 4),
                "rawActConf": round(finite_float(src.get("rawActConf", poll.get("rawActConf")), 0.0), 4),
                "oodConf": round(finite_float(src.get("oodConf", poll.get("oodConf")), 0.0), 4),
                "rawNeuralRiskProb": round(finite_float(src.get("rawNeuralRiskProb", poll.get("rawNeuralRiskProb")), 0.0), 6),
                "mlAct": ml_act,
                "fsmLastTag": clean_tag,
                "fsmCallStack": poll.get("fsmCallStack") or [],
                "guardFlags": poll.get("guardFlags") or {},
            }

            row = {
                "frameIdx": int(src.get("frameIdx", idx)),
                "monotonicNs": int(mono_ns),
                "ts": ts_epoch,
                "tSec": round(t_sec, 4),
                "wallTimeIso": utc_iso_from_epoch(ts_epoch),
                "pack": pack_name,
                "episodeId": episode_id,
                "action": action,
                "isHumanOverride": False,
                "isAutoSysId": True,
                "isOpenLoopExcitation": is_open,
                "policyWeight": pw,
                "egoSpeedZeroAnchor": is_zero,
                "s1State": s1_state,
                "fsmTag": clean_tag,
                "zeroHud": True,
                "obs": obs_dict,
            }
            clean_row = sanitize_json(row)
            fh.write(json.dumps(clean_row, ensure_ascii=False, allow_nan=False) + "\n")
            written += 1

    return {
        "actionsCount": written,
        "openLoopFrames": open_loop_count,
        "policyWeightZeroFrames": w0_count,
        "policyWeightOneFrames": w1_count,
        "egoSpeedZeroAnchorFrames": zero_anchor_count,
    }


def next_episode_number(pack_dir: Path) -> int:
    if not pack_dir.exists():
        return 1
    nums: List[int] = []
    for p in pack_dir.iterdir():
        if p.is_dir():
            m = re.match(r"^ep_(\d+)_", p.name)
            if m:
                nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1


def record_single_episode(
    client: LeaseGuardedPS5Client,
    pack_name: str,
    meaning: str,
    scenario_type: str,
    skill_name: str,
    skill_cfg: Dict[str, Any],
    timeout_sec: float,
    slot_used: int,
    human_packs_dir: Path = DEFAULT_HUMAN_PACKS_DIR,
    visual_checks_dir: Path = DEFAULT_VISUAL_CHECKS_DIR,
    with_paynspray_waypoint: bool = False,
    ep_num_override: Optional[int] = None,
    poll_hz: float = 10.0,
    skip_preflight: bool = False,
) -> Dict[str, Any]:
    """
    Execute & record ONE 100% 0%-HUD 60 FPS episode under active PS5 lease, enforce 5s dead-wall /
    crash-cut / menu circuit-breakers, write `video.mp4` + timestamped symlink + `actions.jsonl` +
    `meta.json`, and extract a `3x2` visual inspection contact sheet.
    """
    if pack_name not in VALID_PACKS:
        raise ValueError(f"Invalid pack_name={pack_name!r}, must be one of {VALID_PACKS}")
    validate_ai_slot_strict(slot_used)
    client.assert_holds_lease(auto_renew=True)

    pack_dir = human_packs_dir / pack_name
    pack_dir.mkdir(parents=True, exist_ok=True)
    visual_checks_dir.mkdir(parents=True, exist_ok=True)

    ep_num = ep_num_override if ep_num_override is not None else next_episode_number(pack_dir)
    stamp_hhmm = local_hhmm_now()
    clean_meaning = sanitize_slug(meaning, max_len=52)
    episode_id = f"ep_{ep_num:02d}_{stamp_hhmm}_{clean_meaning}"
    ep_dir = pack_dir / episode_id
    if ep_dir.exists():
        stamp_hhmm = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        episode_id = f"ep_{ep_num:02d}_{stamp_hhmm}_{clean_meaning}"
        ep_dir = pack_dir / episode_id

    client.stop_all_clean()
    client.load_fsm_bundle(entry_skill="main_loop", active=False)
    # Hard Pre-Flight In-Vehicle Verification Gate:
    # Wake live V3 frame decoder (/api/frame.jpg) and pulse 0.85s raw R2 (/api/control) when s1State
    # is stale so V3Perception updates s1State="in_vehicle" BEFORE static_guards.js K6 evaluates frame 0!
    try:
        client.get_bytes("/api/frame.jpg", timeout=4.0)
        time.sleep(0.15)
        client.get_bytes("/api/frame.jpg", timeout=4.0)
    except Exception:
        pass
    st_chk0 = client.get_json("/api/v3/status", timeout=4.0)
    in_veh_ok = bool(skip_preflight) or (str(st_chk0.get("s1State") or "") == "in_vehicle")
    if not in_veh_ok:
        peak_mot = 0.0
        peak_road = finite_float(st_chk0.get("roadFrac"), 0.0)
        try:
            client.post_json(
                "/api/control",
                {"steps": [{"r2": 0.48, "lx": 0.0, "duration": 0.85}, {"l2": 0.85, "duration": 0.45}, {"duration": 0.30}]},
                timeout=5.0,
            )
            for _ in range(8):
                time.sleep(0.20)
                try:
                    client.get_bytes("/api/frame.jpg", timeout=3.0)
                except Exception:
                    pass
                st_p = client.get_json("/api/v3/status", timeout=4.0)
                s1_p = str(st_p.get("s1State") or "")
                if s1_p == "in_vehicle":
                    in_veh_ok = True
                peak_mot = max(peak_mot, finite_float(st_p.get("motionEma"), 0.0))
                peak_road = max(peak_road, finite_float(st_p.get("roadFrac"), 0.0))
            client.load_fsm_bundle(entry_skill="main_loop", active=False)
        except Exception:
            pass
    if not in_veh_ok:
        return {
            "ok": False,
            "accepted": False,
            "discardReason": "preflight_not_in_vehicle",
            "pack": pack_name,
            "episodeId": episode_id,
            "slotUsed": slot_used,
            "needsVehicleBoarding": True,
        }

    total_clip_budget = min(115.0, float(timeout_sec) + (24.0 if with_paynspray_waypoint else 4.0))
    clip_start_epoch = time.time()
    clip_start_mono_ns = time.monotonic_ns()
    rec_res = client.post_json(
        "/api/v3/clip/record",
        {
            "durationSec": total_clip_budget,
            "fps": 60,
            "label": episode_id[:56],
            "sampleMode": "auto_sysid_pack",
            "stepMode": False,
        },
        timeout=10.0,
    )
    if not rec_res.get("ok"):
        raise RuntimeError(f"Failed to start 60 FPS clip recorder: {rec_res}")

    expected_native_clip = str(rec_res.get("clipPath") or "")
    expected_native_tel = str(rec_res.get("telemetryPath") or "")

    polled_samples: List[Dict[str, Any]] = []
    wp_result: Optional[Dict[str, Any]] = None
    cb_abort_reason: Optional[str] = None
    skill_summary: Dict[str, Any] = {}
    poll_dt = 1.0 / max(2.0, float(poll_hz))
    t0_mono = time.monotonic()

    def sample_status_once(phase_name: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        now_t = max(0.0, time.monotonic() - t0_mono)
        st = client.get_json("/api/v3/status", timeout=4.0)
        fsm = client.get_json("/api/v3/fsm/status", timeout=4.0)
        v3t = st.get("v3Telemetry") if isinstance(st.get("v3Telemetry"), dict) else {}
        mfsm = st.get("minimalFSM") if isinstance(st.get("minimalFSM"), dict) else {}
        last_act = mfsm.get("lastAction") if isinstance(mfsm.get("lastAction"), dict) else (fsm.get("lastAction") or {})
        rec = {
            "phase": phase_name,
            "tSec": round(now_t, 4),
            "s1State": str(st.get("s1State") or "unknown"),
            "motionEma": finite_float(st.get("motionEma"), 0.0),
            "rawFrameDiff": finite_float(st.get("rawFrameDiff"), 0.0),
            "egoSpeed": finite_float(st.get("egoSpeed", v3t.get("egoSpeed")), 0.0),
            "closingRateC": finite_float(st.get("closingRateC", v3t.get("closingRateC")), 0.0),
            "upperHoodLCR": st.get("upperHoodLCR") or [0.85, 0.85, 0.85],
            "corridorDepth9": st.get("corridorDepth9") or v3t.get("corridorDepth9"),
            "corridorRoad9": st.get("corridorRoad9") or v3t.get("corridorRoad9"),
            "roadFrac": finite_float(st.get("roadFrac", v3t.get("roadFrac")), 0.0),
            "roadCenterX": finite_float(st.get("roadCenterX", v3t.get("roadCenterX")), 0.0),
            "nearestVeh": st.get("nearestVeh") or st.get("nearestVehicle"),
            "vehFrac": finite_float(st.get("vehFrac"), 0.0),
            "lowerCenterVehFrac": finite_float(st.get("lowerCenterVehFrac"), 0.0),
            "gpsDetected": bool(st.get("gpsDetected", False)),
            "minimapGpsConf": finite_float(st.get("minimapGpsConf"), 0.0),
            "minimapNavSteer": finite_float(st.get("minimapNavSteer", st.get("navSteerAux")), 0.0),
            "actConf": finite_float(st.get("actConf"), 0.0),
            "rawActConf": finite_float(st.get("rawActConf"), 0.0),
            "oodConf": finite_float(st.get("oodConf"), 0.0),
            "rawNeuralRiskProb": finite_float(st.get("rawNeuralRiskProb"), 0.0),
            "mlAct": st.get("mlAct") or {},
            "lastAction": last_act,
            "fsmLastTag": str(fsm.get("lastTag") or mfsm.get("lastTag") or ""),
            "fsmCallStack": fsm.get("activeCallStack") or mfsm.get("activeCallStack") or [],
            "guardFlags": fsm.get("guardFlags") or mfsm.get("guardFlags") or {},
        }
        polled_samples.append(rec)
        return st, fsm, rec

    try:
        # Optional Phase A for Pack C Pay 'n' Spray waypoint + GPS corridor drive
        if with_paynspray_waypoint:
            wp_evt = threading.Event()
            wp_box: Dict[str, Any] = {}

            def _run_wp() -> None:
                try:
                    wp_box["res"] = client.post_json(
                        "/api/v3/fsm/run_skill",
                        {
                            "skill": "set_paynspray_waypoint",
                            "cfg": {"force": True},
                            "timeoutSec": 22.0,
                            "wait": True,
                        },
                        timeout=28.0,
                    )
                except Exception as exc:
                    wp_box["res"] = {"ok": False, "error": str(exc)}
                wp_evt.set()

            th = threading.Thread(target=_run_wp, daemon=True)
            th.start()
            while not wp_evt.is_set():
                try:
                    sample_status_once("waypoint")
                except Exception:
                    pass
                wp_evt.wait(0.25)
            wp_result = wp_box.get("res") or {}
            # Re-load bundle inactive before Phase B skill launch
            client.load_fsm_bundle(entry_skill="main_loop", active=False)

        # Launch main excitation / driving SF asynchronously (`wait: False`) so Python monitors 5s circuit-breakers
        allow_tap_diff = (
            pack_name == PACK_A
            and str(skill_cfg.get("maneuver", "")).lower() in ("coast_bumper_tap", "coast", "tap")
        )
        start_skill_res = client.post_json(
            "/api/v3/fsm/run_skill",
            {
                "skill": skill_name,
                "cfg": skill_cfg,
                "timeoutSec": float(timeout_sec),
                "wait": False,
            },
            timeout=10.0,
        )
        if not start_skill_res.get("ok"):
            raise RuntimeError(f"Failed to start skill '{skill_name}': {start_skill_res}")

        stuck_sec = 0.0
        menu_sec = 0.0
        water_sec = 0.0
        combat_sec = 0.0
        prev_check_mono = time.monotonic()
        skill_deadline = prev_check_mono + float(timeout_sec) + 3.0

        while time.monotonic() < skill_deadline:
            loop_t0 = time.monotonic()
            dt_step = max(0.01, loop_t0 - prev_check_mono)
            prev_check_mono = loop_t0
            client.assert_holds_lease(auto_renew=True)

            st, fsm, rec = sample_status_once("drive")
            skill_active = bool(fsm.get("skillRunActive", False))
            task_done = bool(fsm.get("taskDone", False))

            s1 = rec["s1State"]
            mot = rec["motionEma"]
            fdiff = rec["rawFrameDiff"]
            act_now = normalize_action_dict(rec["lastAction"])
            tag_now = rec["fsmLastTag"]

            # Strict Zero Dead-Wall Marathon Circuit Breakers (< 5.0s!)
            hood_now = rec.get("upperHoodLCR") or [0.85, 0.85, 0.85]
            front_u_now = finite_float(hood_now[1] if len(hood_now) >= 2 else 0.85, 0.85)
            is_real_crash_cut = (fdiff > 72.0 and rec["tSec"] > 1.0) or (
                fdiff > 35.0 and rec["tSec"] > 2.0 and (front_u_now < 0.30 or mot < 0.55)
            )
            if not allow_tap_diff and is_real_crash_cut:
                cb_abort_reason = f"crash_camera_cut(rawFrameDiff={fdiff:.1f},frontU={front_u_now:.2f},mot={mot:.2f})"
                break
            if allow_tap_diff and is_real_crash_cut and "coast_nearmiss_tap" not in tag_now and "post_tap" not in tag_now:
                cb_abort_reason = f"premature_crash_cut(rawFrameDiff={fdiff:.1f})"
                break

            if (s1 == "in_combat" and rec["roadFrac"] < 0.15) or s1 in ("busted", "wasted"):
                combat_sec += dt_step
                if combat_sec >= 3.0:
                    cb_abort_reason = f"unexpected_{s1}({combat_sec:.1f}s)"
                    break
            else:
                combat_sec = 0.0

            if s1 == "in_water" or finite_float(st.get("waterFrac"), 0.0) > 0.35:
                water_sec += dt_step
                if water_sec >= 2.0:
                    cb_abort_reason = f"in_water({water_sec:.1f}s)"
                    break
            else:
                water_sec = 0.0

            if s1 in ("menu", "map", "in_menu", "in_map"):
                menu_sec += dt_step
                if menu_sec >= 5.0:
                    cb_abort_reason = f"unexpected_menu({menu_sec:.1f}s>5s)"
                    break
            else:
                menu_sec = 0.0

            if (
                act_now["r2"] >= 0.32
                and act_now["l2"] < 0.15
                and (mot < 0.35 or front_u_now < 0.19)
                and "zero_anchor" not in tag_now
            ):
                stuck_sec += dt_step
                if stuck_sec >= 4.5:
                    cb_abort_reason = f"stuck_dead_wall({stuck_sec:.1f}s,mot={mot:.2f},frontU={front_u_now:.2f})"
                    break
            else:
                stuck_sec = 0.0

            if not skill_active or task_done:
                skill_summary = fsm.get("lastSkillRunSummary") or {
                    "lastReturnValue": fsm.get("lastReturnValue"),
                    "taskDone": task_done,
                }
                break

            rem_sleep = poll_dt - (time.monotonic() - loop_t0)
            if rem_sleep > 0:
                time.sleep(rem_sleep)
    finally:
        client.stop_all_clean()
        try:
            client.post_json("/api/v3/clip/stop", {}, timeout=6.0, require_lease=False)
        except Exception:
            pass

    # Wait for native 60 FPS MP4 + telemetry.jsonl to finalize cleanly
    final_clip_path = expected_native_clip
    final_tel_path = expected_native_tel
    for _ in range(40):
        try:
            cst = client.get_json("/api/v3/clip/status", timeout=4.0)
            if not cst.get("recording") and not cst.get("finalizing"):
                if cst.get("lastClipPath"):
                    final_clip_path = str(cst["lastClipPath"])
                if cst.get("lastTelemetryPath"):
                    final_tel_path = str(cst["lastTelemetryPath"])
                break
        except Exception:
            pass
        time.sleep(0.25)

    native_mp4 = Path(final_clip_path) if final_clip_path else Path("")
    if not native_mp4.is_file():
        raise RuntimeError(f"Native clip MP4 missing after finalize: {final_clip_path!r}")
    native_tel = Path(final_tel_path) if final_tel_path else (native_mp4.parent / "telemetry.jsonl")

    # Check if skill itself returned an abort reason (e.g. `ok: false` inside JS)
    last_ret_str = str(
        (skill_summary.get("lastReturnValue") if isinstance(skill_summary, dict) else "") or ""
    )
    bad_ret_tokens = (
        "stuck_gt_5s",
        "crash_camera_cut",
        "unexpected_menu",
        "in_water_abort",
        "unexpected_on_foot",
        "unexpected_in_combat",
        "unexpected_busted",
        "unexpected_wasted",
    )
    if cb_abort_reason is None and any(tok in last_ret_str for tok in bad_ret_tokens):
        cb_abort_reason = f"skill_self_abort:{last_ret_str}"

    # If circuit-breaker tripped, DO NOT pollute `human_packs/` — extract debug contact sheet & report discard!
    if cb_abort_reason is not None:
        discard_info = probe_mp4(native_mp4)
        discard_sheet = visual_checks_dir / f"DISCARDED_{episode_id}_3x2.jpg"
        with_sheet = ""
        try:
            extract_3x2_contact_sheet(native_mp4, max(1.0, discard_info["durationSec"]), discard_sheet)
            with_sheet = str(discard_sheet)
        except Exception:
            pass
        return {
            "ok": False,
            "accepted": False,
            "discardReason": cb_abort_reason,
            "pack": pack_name,
            "episodeId": episode_id,
            "slotUsed": slot_used,
            "media": discard_info,
            "contactSheet3x2": with_sheet,
            "needsSlotReload": True,
        }

    # Episode passed live safety guards -> populate clean `human_packs/<PackName>/<episode_id>/`
    ep_dir.mkdir(parents=True, exist_ok=True)
    video_mp4 = ep_dir / "video.mp4"
    shutil.copy2(native_mp4, video_mp4)

    named_mp4 = ep_dir / f"{stamp_hhmm}_{clean_meaning}.mp4"
    if named_mp4.exists() or named_mp4.is_symlink():
        named_mp4.unlink()
    os.symlink("video.mp4", named_mp4)

    media_info = probe_mp4(video_mp4)
    actions_path = ep_dir / "actions.jsonl"
    act_stats = build_frame_aligned_actions_jsonl(
        native_telemetry_path=native_tel if native_tel.is_file() else None,
        polled_samples=polled_samples,
        pack_name=pack_name,
        episode_id=episode_id,
        clip_start_epoch=clip_start_epoch,
        clip_start_mono_ns=clip_start_mono_ns,
        out_actions_path=actions_path,
    )

    contact_sheet = visual_checks_dir / f"{pack_name}__{episode_id}_3x2.jpg"
    extract_3x2_contact_sheet(video_mp4, max(1.0, media_info["durationSec"]), contact_sheet)

    meta_doc = {
        "schemaVersion": "v3.4-v4.0-auto-sysid-pack-v1",
        "zeroHud": True,
        "hudOverlay": False,
        "isZeroHudClean": True,
        "deadWallMarathon": False,
        "isAutoSysId": True,
        "isHumanOverride": False,
        "pack": pack_name,
        "episodeId": episode_id,
        "meaning": clean_meaning,
        "scenarioType": scenario_type,
        "skill": skill_name,
        "skillCfg": skill_cfg,
        "withPaynsprayWaypoint": bool(with_paynspray_waypoint),
        "waypointResult": wp_result,
        "slotUsed": int(slot_used),
        "startTs": round(clip_start_epoch, 6),
        "recordedAtUtc": utc_iso_from_epoch(clip_start_epoch),
        "durationSec": media_info["durationSec"],
        "nbFrames": media_info["nbFrames"],
        "realFps": media_info["realFps"],
        "width": media_info["width"],
        "height": media_info["height"],
        "videoPath": str(video_mp4),
        "namedVideoPath": str(named_mp4),
        "nativeSourceClipPath": str(native_mp4),
        "actionsPath": str(actions_path),
        "contactSheet3x2Path": str(contact_sheet),
        **act_stats,
        "skillReturnValue": last_ret_str or "task_done",
        "outcome": "clean_recorded_pending_visual_audit",
    }
    write_strict_json(ep_dir / "meta.json", meta_doc)
    return {
        "ok": True,
        "accepted": True,
        "pack": pack_name,
        "episodeId": episode_id,
        "episodeDir": str(ep_dir),
        "videoPath": str(video_mp4),
        "namedVideoPath": str(named_mp4),
        "actionsPath": str(actions_path),
        "metaPath": str(ep_dir / "meta.json"),
        "contactSheet3x2": str(contact_sheet),
        "media": media_info,
        "actionStats": act_stats,
        "skillReturnValue": last_ret_str or "task_done",
    }


def align_vehicle_on_open_road(
    client: LeaseGuardedPS5Client,
    drive_sec: float,
    visual_dir: Path,
    label: str = "pre_align",
    skip_preflight: bool = False,
) -> Dict[str, Any]:
    """
    Pre-position the vehicle out from under trees / parking-curb spawn onto an open paved street
    using closed-loop `sysid_pack_c_curb_parallel` (unrecorded pre-positioning), brake to standstill,
    and snap a fresh `/api/frame.jpg` so the developer verifies an open avenue before recording!
    """
    client.assert_holds_lease(auto_renew=True)
    client.stop_all_clean()
    client.load_fsm_bundle(entry_skill="main_loop", active=False)
    st_chk0 = client.get_json("/api/v3/status", timeout=4.0)
    in_veh_ok = bool(skip_preflight) or (str(st_chk0.get("s1State") or "") == "in_vehicle")
    if not in_veh_ok:
        peak_mot = 0.0
        peak_road = finite_float(st_chk0.get("roadFrac"), 0.0)
        try:
            client.post_json(
                "/api/v3/fsm/run_skill",
                {
                    "skill": "sysid_pack_c_curb_parallel",
                    "cfg": {"durationSec": 1.6, "cruiseR2": 0.48, "endWithZeroAnchor": False},
                    "timeoutSec": 2.6,
                    "wait": False,
                },
                timeout=5.0,
            )
            for _ in range(8):
                time.sleep(0.20)
                st_p = client.get_json("/api/v3/status", timeout=4.0)
                s1_p = str(st_p.get("s1State") or "")
                if s1_p == "in_vehicle":
                    in_veh_ok = True
                peak_mot = max(peak_mot, finite_float(st_p.get("motionEma"), 0.0))
                peak_road = max(peak_road, finite_float(st_p.get("roadFrac"), 0.0))
            client.stop_all_clean()
            client.post_json(
                "/api/control",
                {"steps": [{"l2": 0.85, "duration": 0.40}, {"duration": 0.35}]},
                timeout=4.0,
            )
            time.sleep(0.80)
            client.load_fsm_bundle(entry_skill="main_loop", active=False)
            if peak_mot >= 2.0 and peak_road >= 0.16:
                in_veh_ok = True
        except Exception:
            pass
    if not in_veh_ok:
        return {
            "ok": False,
            "accepted": False,
            "discardReason": "preflight_not_in_vehicle",
            "needsVehicleBoarding": True,
        }
    res = client.post_json(
        "/api/v3/fsm/run_skill",
        {
            "skill": "sysid_pack_c_curb_parallel",
            "cfg": {
                "durationSec": float(drive_sec),
                "curbSide": "right",
                "cruiseR2": 0.52,
                "curbBiasOffset": 0.06,
                "endWithZeroAnchor": True,
                "zeroAnchorSec": 1.6,
            },
            "timeoutSec": float(drive_sec) + 4.0,
            "wait": True,
        },
        timeout=float(drive_sec) + 12.0,
    )
    client.stop_all_clean()
    out_jpg = visual_dir / f"{sanitize_slug(label)}_{local_hhmm_now()}.jpg"
    snap = snap_live_frame_and_obs(client, out_jpg)
    return {"ok": True, "alignRun": res, "postAlignSnap": snap}


def ensure_in_vehicle_via_steal_if_needed(
    client: LeaseGuardedPS5Client,
    visual_dir: Path,
    timeout_sec: float = 28.0,
) -> Dict[str, Any]:
    """If an AI slot (e.g. Slot 3/4/5/6) starts on_foot beside a car, run `steal_car` / approach once."""
    client.assert_holds_lease(auto_renew=True)
    st = client.get_json("/api/v3/status", timeout=5.0)
    if str(st.get("s1State") or "") == "in_vehicle":
        snap = snap_live_frame_and_obs(client, visual_dir / f"already_in_vehicle_{local_hhmm_now()}.jpg")
        return {"ok": True, "alreadyInVehicle": True, "snap": snap}

    client.load_fsm_bundle(entry_skill="main_loop", active=False)
    qte_cls = int(finite_float(st.get("qteCls"), 0))
    if qte_cls != 1:
        client.post_json(
            "/api/v3/fsm/run_skill",
            {"skill": "lock_and_approach_target", "cfg": {"timeoutSec": 14.0}, "timeoutSec": 15.0, "wait": True},
            timeout=20.0,
        )
    steal_res = client.post_json(
        "/api/v3/fsm/run_skill",
        {"skill": "steal_car", "cfg": {}, "timeoutSec": float(timeout_sec), "wait": True},
        timeout=float(timeout_sec) + 8.0,
    )
    client.stop_all_clean()
    snap = snap_live_frame_and_obs(client, visual_dir / f"post_steal_{local_hhmm_now()}.jpg")
    return {"ok": snap["s1State"] == "in_vehicle", "stealResult": steal_res, "snap": snap}


# ---------------------------------------------------------------------------
# Built-in Offline `--self-test` (Zero Live `:8766` Calls!)
# ---------------------------------------------------------------------------


def _make_synth_mp4(path: Path, duration_sec: float = 2.0, fps: int = 60) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 320, 180
    n_frames = int(round(duration_sec * fps))
    frames = []
    for i in range(n_frames):
        buf = bytearray(w * h)
        for y in range(h):
            off = y * w
            v = ((y * 5 + i * 9) & 0xFF)
            buf[off : off + w] = bytes([v]) * w
        frames.append(bytes(buf))
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=b"".join(frames),
        check=True,
        timeout=20.0,
    )
    return n_frames


def run_self_test() -> int:
    # 1. Verify JS syntax & existing 66/66 FSM test suite remain 100% PASS
    subprocess.run(["node", "--check", str(FSM_DIR / "skill_sysid_packs.js")], check=True, timeout=10.0)
    subprocess.run(["node", str(FSM_DIR / "verify_all_fsm_rules.mjs")], check=True, stdout=subprocess.DEVNULL, timeout=20.0)

    # 2. Verify Save Slot Iron Law rejects Slot 1, 0, 7, 13
    for bad_slot in (0, 1, 7, 8, 13, -1, True):
        try:
            validate_ai_slot_strict(bad_slot)  # type: ignore[arg-type]
            raise AssertionError(f"Expected PermissionError for forbidden slot {bad_slot!r}")
        except PermissionError:
            pass
    for ok_slot in (2, 3, 4, 5, 6):
        assert validate_ai_slot_strict(ok_slot) == ok_slot

    # 3. Spin up isolated mock `:8766` server + isolated `PS5LeaseBroker`
    with tempfile.TemporaryDirectory(prefix="auto_sysid_selftest_") as tmp_s:
        tmp = Path(tmp_s)
        broker = PS5LeaseBroker(
            state_path=tmp / "lease.json",
            lock_path=tmp / "lease.lock",
            enable_http_reset=False,
            enable_boot_probe=False,
        )
        broker.init_state()

        native_dir = tmp / "clips_native" / "mock_clip_01"
        native_mp4 = native_dir / "clip.mp4"
        n_frames = _make_synth_mp4(native_mp4, duration_sec=2.0, fps=60)
        native_tel = native_dir / "telemetry.jsonl"
        sample_jpeg = tmp / "mock_frame.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(native_mp4), "-frames:v", "1", str(sample_jpeg)],
            check=True,
            timeout=10.0,
        )
        jpg_bytes = sample_jpeg.read_bytes()

        # Populate realistic 120-frame native telemetry spanning open-loop weave -> brake -> zero-anchor
        tel_lines: List[str] = []
        for fi in range(n_frames):
            t_s = round(fi / 60.0, 4)
            if fi < 40:
                tag = "pos:sysid_b_scurve_left"
                act = {"lx": -0.85, "ly": 0, "rx": 0, "ry": 0, "r2": 0.54, "l2": 0, "buttons": [], "tag": tag}
                mot = 5.2
            elif fi < 70:
                tag = "pos:sysid_b_pure_coast"
                act = {"lx": 0.0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.0, "l2": 0, "buttons": [], "tag": tag}
                mot = 3.4
            elif fi < 90:
                tag = "pos:sysid_b_full_brake"
                act = {"lx": 0.0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.0, "l2": 1.0, "buttons": [], "tag": tag}
                mot = 1.1
            else:
                tag = "pos:sysid_b_zero_anchor"
                act = {"lx": 0.0, "ly": 0, "rx": 0, "ry": 0, "r2": 0.0, "l2": 0.0, "buttons": [], "tag": tag}
                mot = 0.04
            tel_lines.append(
                json.dumps(
                    {
                        "frameIdx": fi,
                        "tSec": t_s,
                        "s1State": "in_vehicle",
                        "motionEma": mot,
                        "rawFrameDiff": 2.4,
                        "upperHoodLCR": [0.78, 0.82, 0.79],
                        "actConf": 0.85,
                        "rawActConf": 0.88,
                        "oodConf": 0.90,
                        "rawNeuralRiskProb": 0.06,
                        "fsmActive": True,
                        "fsmDryRun": False,
                        "fsmTag": tag,
                        "fsmAction": act,
                        "appliedAction": act,
                        "mlAct": {"lx": 0.02, "ly": 0, "rx": 0, "ry": 0, "r2": 0.50, "l2": 0, "buttons": [], "tag": "NONE"},
                        "divergenceDetected": True,
                    }
                )
            )
        native_tel.write_text("\n".join(tel_lines) + "\n", encoding="utf-8")

        mock_state = {"skillPolls": 0, "recording": False}

        class MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _json(self, doc: Dict[str, Any], code: int = 200) -> None:
                body = json.dumps(doc).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/frame.jpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg_bytes)))
                    self.end_headers()
                    self.wfile.write(jpg_bytes)
                    return
                if self.path == "/api/v3/status":
                    self._json(
                        {
                            "ok": True,
                            "s1State": "in_vehicle",
                            "aiRunning": mock_state["skillPolls"] < 2,
                            "motionEma": 4.2,
                            "rawFrameDiff": 2.5,
                            "egoSpeed": 0.34,
                            "upperHoodLCR": [0.78, 0.81, 0.77],
                            "corridorDepth9": [0.7, 0.75, 0.8, 0.85, 0.88, 0.85, 0.8, 0.75, 0.7],
                            "corridorRoad9": [0.2, 0.5, 0.8, 0.95, 0.98, 0.95, 0.8, 0.5, 0.2],
                            "gpsDetected": True,
                            "minimapGpsConf": 0.42,
                        }
                    )
                    return
                if self.path == "/api/v3/fsm/status":
                    mock_state["skillPolls"] += 1
                    done = mock_state["skillPolls"] >= 2
                    self._json(
                        {
                            "ok": True,
                            "skillRunActive": not done,
                            "taskDone": done,
                            "lastTag": "pos:sysid_b_scurve_left",
                            "lastReturnValue": "sysid_pack_b_complete",
                            "activeCallStack": ["sysid_pack_b_scurve_accel"],
                        }
                    )
                    return
                if self.path == "/api/v3/clip/status":
                    self._json(
                        {
                            "ok": True,
                            "recording": False,
                            "finalizing": False,
                            "lastClipPath": str(native_mp4),
                            "lastTelemetryPath": str(native_tel),
                        }
                    )
                    return
                self._json({"ok": False}, 404)

            def do_POST(self) -> None:  # noqa: N802
                ln = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(ln).decode("utf-8") if ln > 0 else "{}"
                body = json.loads(raw or "{}")
                if self.path == "/api/v3/fixture/load_ai_slot":
                    s = int(body.get("slot", 0))
                    if s not in ALLOWED_AI_SLOTS:
                        self._json({"ok": False, "error": "protected_slot"}, 403)
                        return
                    self._json({"ok": True, "slot": s, "totalDurationSec": 0.05})
                    return
                if self.path == "/api/v3/clip/record":
                    mock_state["recording"] = True
                    self._json(
                        {
                            "ok": True,
                            "recording": True,
                            "clipPath": str(native_mp4),
                            "telemetryPath": str(native_tel),
                        }
                    )
                    return
                if self.path == "/api/v3/fsm/run_skill":
                    mock_state["skillPolls"] = 0
                    self._json({"ok": True, "running": True})
                    return
                self._json({"ok": True})

        class ReusableTCPServer(socketserver.TCPServer):
            allow_reuse_address = True

        srv = ReusableTCPServer(("127.0.0.1", 0), MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        try:
            client = LeaseGuardedPS5Client(f"http://127.0.0.1:{port}", broker=broker, agent=AGENT_NAME)

            # Verify lease guard blocks unleased mutation!
            try:
                client.load_fsm_bundle()
                raise AssertionError("Expected PermissionError when calling :8766 without lease!")
            except PermissionError:
                pass

            acq = broker.acquire(agent=AGENT_NAME, purpose="self-test", ttl=120.0, wait_timeout=5.0)
            assert acq["ok"] is True

            load_res = load_ai_slot_and_wait_spawn(client, slot=2, visual_dir=tmp / "vis", mock_fast=True)
            assert load_res["ok"] is True and load_res["slot"] == 2

            hp_dir = tmp / "human_packs"
            vis_dir = tmp / "vis"
            ep_res = record_single_episode(
                client=client,
                pack_name=PACK_B,
                meaning="selftest_scurve_accel_coast_brake_zero",
                scenario_type="scurve_left_right_accel_coast_brake_zero",
                skill_name="sysid_pack_b_scurve_accel",
                skill_cfg={"sequences": 1},
                timeout_sec=5.0,
                slot_used=2,
                human_packs_dir=hp_dir,
                visual_checks_dir=vis_dir,
                poll_hz=20.0,
            )
            assert ep_res["ok"] is True and ep_res["accepted"] is True
            assert Path(ep_res["videoPath"]).is_file()
            assert Path(ep_res["namedVideoPath"]).is_symlink()
            assert Path(ep_res["contactSheet3x2"]).is_file()

            rows = [json.loads(line) for line in Path(ep_res["actionsPath"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(rows) == n_frames, f"Expected {n_frames} frame-aligned rows, got {len(rows)}"
            prev_ns = -1
            for r in rows:
                assert r["monotonicNs"] > prev_ns
                prev_ns = r["monotonicNs"]
                assert r["isHumanOverride"] is False
                assert r["isAutoSysId"] is True

            # Frames 0..69 (scurve + coast) MUST have policyWeight == 0.0
            assert all(r["policyWeight"] == 0.0 and r["isOpenLoopExcitation"] is True for r in rows[:70])
            # Frames 70..89 (full brake) MUST have policyWeight == 1.0, egoSpeedZeroAnchor == False
            assert all(r["policyWeight"] == 1.0 and r["egoSpeedZeroAnchor"] is False for r in rows[70:90])
            # Frames 90..119 (zero anchor) MUST have policyWeight == 1.0, egoSpeedZeroAnchor == True
            assert all(r["policyWeight"] == 1.0 and r["egoSpeedZeroAnchor"] is True for r in rows[90:])

            meta = json.loads(Path(ep_res["metaPath"]).read_text(encoding="utf-8"))
            assert meta["zeroHud"] is True and meta["slotUsed"] == 2 and meta["pack"] == PACK_B

            rel = broker.release(agent=AGENT_NAME, summary="self-test complete")
            assert rel["ok"] is True
        finally:
            srv.shutdown()
            srv.server_close()

    print(
        json.dumps(
            {
                "ok": True,
                "selfTest": "PASS",
                "verifiedInvariants": [
                    "skill_sysid_packs_js_syntax_and_66_fsm_rules",
                    "ps5_lease_broker_mandatory_guard",
                    "save_slot_iron_law_2_to_6_only",
                    "frame_aligned_monotonic_actions_jsonl",
                    "policy_weight_decoupling_0_vs_1_and_zero_speed_anchor",
                    "ffmpeg_3x2_visual_contact_sheet",
                ],
            },
            indent=2,
        )
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Automated V3.4/V4.0 System-ID & Counterfactual Pack Runner")
    ap.add_argument("--self-test", action="store_true", help="Run offline mock verification (0 PS5 calls)")
    ap.add_argument("--base", default="http://127.0.0.1:8766", help="PS5 AI Studio V3 API base URL")
    ap.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--human-packs-dir", type=Path, default=DEFAULT_HUMAN_PACKS_DIR)
    ap.add_argument("--visual-checks-dir", type=Path, default=DEFAULT_VISUAL_CHECKS_DIR)

    sub = ap.add_subparsers(dest="cmd")

    p_snap = sub.add_parser("snap", help="Capture live /api/frame.jpg + V3 corridor/vehicle obs")
    p_snap.add_argument("--label", default="inspect")

    p_load = sub.add_parser("load-slot", help="Read-only load AI Slot 2..6 and wait for 3D spawn")
    p_load.add_argument("--slot", type=int, required=True, choices=ALLOWED_AI_SLOTS)
    p_load.add_argument("--timeout-sec", type=float, default=46.0)

    p_align = sub.add_parser("align", help="Pre-align car onto open road corridor before recording")
    p_align.add_argument("--drive-sec", type=float, default=5.5)
    p_align.add_argument("--label", default="pre_align")
    p_align.add_argument("--skip-preflight", action="store_true")

    p_steal = sub.add_parser("ensure-vehicle", help="Board nearby vehicle via steal_car if on_foot")
    p_steal.add_argument("--timeout-sec", type=float, default=28.0)

    p_rec = sub.add_parser("record-episode", help="Record & label 1 clean 60 FPS episode + 3x2 contact sheet")
    p_rec.add_argument("--pack", required=True, choices=VALID_PACKS)
    p_rec.add_argument("--meaning", required=True)
    p_rec.add_argument("--scenario-type", required=True)
    p_rec.add_argument("--skill", required=True)
    p_rec.add_argument("--cfg-json", default="{}")
    p_rec.add_argument("--timeout-sec", type=float, default=34.0)
    p_rec.add_argument("--slot-used", type=int, required=True, choices=ALLOWED_AI_SLOTS)
    p_rec.add_argument("--ep-num", type=int, default=None)
    p_rec.add_argument("--with-paynspray-waypoint", action="store_true")
    p_rec.add_argument("--skip-preflight", action="store_true")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.cmd:
        ap.print_help()
        return 1

    broker = PS5LeaseBroker(
        state_path=args.state_path,
        lock_path=args.lock_path,
        api_base=args.base,
    )
    client = LeaseGuardedPS5Client(base_url=args.base, broker=broker, agent=AGENT_NAME)

    if args.cmd == "snap":
        client.assert_holds_lease(auto_renew=True)
        out_jpg = args.visual_checks_dir / f"{sanitize_slug(args.label)}_{local_hhmm_now()}.jpg"
        res = snap_live_frame_and_obs(client, out_jpg)
        print(json.dumps(sanitize_json(res), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "load-slot":
        res = load_ai_slot_and_wait_spawn(
            client=client,
            slot=args.slot,
            visual_dir=args.visual_checks_dir,
            settle_timeout_sec=args.timeout_sec,
        )
        print(json.dumps(sanitize_json(res), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "align":
        res = align_vehicle_on_open_road(
            client=client,
            drive_sec=args.drive_sec,
            visual_dir=args.visual_checks_dir,
            label=args.label,
            skip_preflight=bool(args.skip_preflight),
        )
        print(json.dumps(sanitize_json(res), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "ensure-vehicle":
        res = ensure_in_vehicle_via_steal_if_needed(
            client=client,
            visual_dir=args.visual_checks_dir,
            timeout_sec=args.timeout_sec,
        )
        print(json.dumps(sanitize_json(res), indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 2

    if args.cmd == "record-episode":
        cfg = json.loads(args.cfg_json or "{}")
        if not isinstance(cfg, dict):
            raise ValueError("--cfg-json must decode to a JSON object")
        res = record_single_episode(
            client=client,
            pack_name=args.pack,
            meaning=args.meaning,
            scenario_type=args.scenario_type,
            skill_name=args.skill,
            skill_cfg=cfg,
            timeout_sec=args.timeout_sec,
            slot_used=args.slot_used,
            human_packs_dir=args.human_packs_dir,
            visual_checks_dir=args.visual_checks_dir,
            with_paynspray_waypoint=bool(args.with_paynspray_waypoint),
            ep_num_override=args.ep_num,
            skip_preflight=bool(args.skip_preflight),
        )
        print(json.dumps(sanitize_json(res), indent=2, ensure_ascii=False))
        return 0 if res.get("accepted") else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
